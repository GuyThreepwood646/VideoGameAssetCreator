"""Picture work for the clean-up, done on the idle graphics card while the 3D model is built.

The clean-up sharpens the drawn pictures and makes their evened-light copies on a card before it paints them on the
model (srcproject.run_stage). Both depend on the pictures alone, so the 3D step starts them on a second card (`start`)
and the results are kept by the pictures' content (<library>/.cache/pictures). The clean-up reads the same cache: a
missing or half-made result is simply made there, as before; a result can never be stale, since its name holds the
bytes it was made from and the code and model that made it.

The work never gets in the way of anyone's job: the card is only lent when idle (JobQueue.lend), is asked back the
moment work waits for it, and every graph checks that before it is sent."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from PIL import Image

from .db import Job, Version, session_factory
from .stages.base import StageContext

log = logging.getLogger("vgac.warm")

CACHE_LIMIT_BYTES = 3 * 1024**3
ASK_SECONDS = 15.0       # how often a busy second card is asked for again while the build runs
WAIT_SECONDS = 900.0     # the longest the clean-up waits for work that is under way
# The files whose change makes an evened-light copy a different one.
_COPY_CODE = ("unshaded.py", "evenlight.py", "evenfinish.py", "lipmarks.py", "graphs/evenlight.py", "graphs/birefnet.py")

_running: dict[str, "Warm"] = {}   # by 3D version id


# --- the cache ---------------------------------------------------------------------------------------------------

def root(sc: Any) -> Path | None:
    library_path = getattr(getattr(sc, "settings", None), "library_path", None)
    return None if library_path is None else Path(library_path) / ".cache" / "pictures"


def digest(*parts: Any) -> str:
    h = hashlib.sha256()
    for part in parts:
        data = part.read_bytes() if isinstance(part, Path) else str(part).encode()
        h.update(len(data).to_bytes(8, "little"))
        h.update(data)
    return h.hexdigest()


def own_files() -> str:
    """The person's own model files in place of the publisher's (ComfyClient._adapt_names): part of every key."""
    from . import models_setup

    try:
        return repr(models_setup.current_alias_table())
    except Exception:  # noqa: BLE001  (a broken choice file: the engine takes none of them either)
        return ""


def upscaled_path(sc: Any, picture: Path, model: str, width: int, height: int) -> Path | None:
    """Where the upscaler's picture of `picture` at this model and size is kept."""
    from .stages.concept import upscale_graph

    base = root(sc)
    if base is None:
        return None
    graph = json.dumps(upscale_graph("picture", model, width, height, "up"), sort_keys=True)
    return base / f"up_{digest(picture, graph, own_files())}.png"


def good(path: Path) -> bool:
    """A kept picture that still reads, marked as used; a damaged one is dropped so it is made again."""
    if not path.is_file():
        return False
    try:
        with Image.open(path) as im:
            im.load()
        os.utime(path)
        return True
    except Exception:  # noqa: BLE001
        log.warning("dropping the damaged %s", path.name)
        path.unlink(missing_ok=True)
        return False


def keep(src: Path, dest: Path | None) -> None:
    """Put a copy of `src` in the cache; a cache that cannot be written is only a cache that is not used."""
    if dest is None:
        return
    part = dest.with_name(f"{dest.name}.{uuid.uuid4().hex}.part")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, part)
        os.replace(part, dest)
    except OSError:
        log.warning("could not keep %s", dest.name, exc_info=True)
        part.unlink(missing_ok=True)


async def copies(sc: Any, files: dict[str, Path | None], reference: Path, work: Path) -> tuple[dict[str, Path] | None, dict]:
    """unshaded.copies, kept by the pictures' content. Only a complete set is kept."""
    from . import unshaded

    base = root(sc)
    if base is None:
        return await unshaded.copies(sc, files, reference, work)
    t0 = time.monotonic()
    present = sorted((n, Path(p)) for n, p in files.items() if p is not None and Path(p).is_file())
    here = Path(__file__).parent
    polish = getattr(sc, "_cutout_polish_on", None)
    key = await asyncio.to_thread(digest, *[here / f for f in _COPY_CODE], own_files(), bool(polish and polish()),
                                  Path(reference), *[x for pair in present for x in pair])
    folder = base / f"even_{key}"
    record_file = folder / "record.json"
    try:
        record = json.loads(record_file.read_text(encoding="utf-8"))
        out = {n: folder / f"{n}.png" for n, _ in present}
        if all(good(p) for p in out.values()):
            os.utime(folder)
            if record.get("cut_out"):
                sc.use_model("birefnet")
            sc.use_model("qwen_edit")
            sc.use_model("marigold_albedo")
            record.update(cached=True, seconds=dict(card=0.0, all=round(time.monotonic() - t0, 1)))
            return out, record
    except (OSError, ValueError):
        pass
    made, record = await unshaded.copies(sc, files, reference, work)
    if made is not None:
        for name, path in made.items():
            keep(Path(path), folder / f"{name}.png")
        record["cut_out"] = any(_opaque(p) for _, p in present)
        try:
            record_file.write_text(json.dumps(record), encoding="utf-8")   # last: the set is whole
        except OSError:
            log.warning("could not keep the evened-light copies", exc_info=True)
        prune(base)
    return made, record


def _opaque(picture: Path) -> bool:
    with Image.open(picture) as im:
        return "A" not in im.getbands() or im.getchannel("A").getextrema()[0] > 250


def prune(base: Path, limit: int = CACHE_LIMIT_BYTES) -> None:
    """Drop the longest unused entries over `limit` bytes."""
    try:
        entries = []
        for p in base.iterdir():
            size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size
            entries.append((p.stat().st_mtime, size, p))
        total = sum(e[1] for e in entries)
        for _, size, p in sorted(entries):
            if total <= limit:
                break
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
            total -= size
    except OSError:
        log.debug("could not prune %s", base, exc_info=True)


# --- the early work ----------------------------------------------------------------------------------------------

class _Context(StageContext):
    """The 3D version as the clean-up will see it, drawing on the lent card. It records nothing on the version."""

    def __init__(self, ctx: Any, db: Any, version: Version, work: Path, job_id: str, lease: Any) -> None:
        super().__init__(ctx, db, version)
        self.dir = work
        self.job_id = job_id
        self.lease = lease

    def stage_version(self, stage: str) -> Version | None:
        return self.version if stage == "mesh" else super().stage_version(stage)

    def check(self) -> None:
        """Stop before the next graph when the card is wanted back or the build did not come through."""
        from .jobs import JobCancelled

        if self.lease.revoked:
            raise JobCancelled()
        with session_factory()() as db:
            job = db.get(Job, self.job_id)
            if job is None or job.status not in ("running", "done"):
                raise JobCancelled()

    async def stage_input(self, path: Path | str, name: str, instance: str | None = None) -> str:
        self.check()
        return await super().stage_input(path, name, instance)

    def set_params(self, **values: Any) -> None:
        pass

    def set_metrics(self, **values: Any) -> None:
        pass

    def register(self, key: str, path: Any) -> None:
        pass

    def use_model(self, *args: Any, **kwargs: Any) -> None:
        pass

    def note_card(self, instance: str) -> None:
        pass


class Warm:
    def __init__(self) -> None:
        self.task: asyncio.Task | None = None
        self.drawing = False


def start(sc: StageContext) -> None:
    """Called by the 3D step once its input picture is known. Never fails the build."""
    from . import srcproject

    try:
        ask = getattr(sc.ctx, "borrow_apart", None)
        if ask is None or not srcproject.on({}, sc.asset.category) or root(sc) is None:
            return
        before = _running.get(sc.version.id)
        if before is not None and before.task is not None and not before.task.done():
            return  # a second try of the same build: the work is under way
        state = Warm()
        _running[sc.version.id] = state
        state.task = asyncio.create_task(_run(state, ask, sc.ctx, sc.version.id), name=f"vgac-warm-{sc.version.id[:8]}")
    except Exception:  # noqa: BLE001  (the clean-up makes them itself)
        log.warning("the early picture work could not be started", exc_info=True)


async def _run(state: Warm, ask: Any, mesh_ctx: Any, version_id: str) -> None:
    from .comfy import JOB_PROMPTS
    from .jobs import JobCancelled, JobContext, free_ram_gb

    job_id = mesh_ctx.job_id
    lease = None
    t0 = time.monotonic()
    try:
        while lease is None:
            with session_factory()() as db:
                job = db.get(Job, job_id)
                if job is None or job.status != "running":
                    return
            if free_ram_gb() >= mesh_ctx.settings.min_free_ram_gb:
                lease, why = await ask()
            if lease is None:
                await asyncio.sleep(ASK_SECONDS)
        state.drawing = True
        prompts: list = []
        JOB_PROMPTS.set(prompts)   # this task's own: a stop of the build withdraws none of them by mistake
        # The lent card is the only one this context knows: no helper can fall back to the card that is building.
        ctx = JobContext(job_id=job_id, instance=lease.instance, payload={}, settings=mesh_ctx.settings,
                         clients={lease.instance: mesh_ctx.clients[lease.instance]}, _progress_cb=lambda f, m: None,
                         prompts=prompts)
        with session_factory()() as db:
            version = db.get(Version, version_id)
            if version is None:
                return
            work = Path(mesh_ctx.settings.library_path) / ".cache" / "warm_work" / version_id
            work.mkdir(parents=True, exist_ok=True)
            try:
                await _pictures(_Context(ctx, db, version, work, job_id, lease), lease.instance, work)
                log.info("early picture work for %s done in %.0f s on %s", version_id[:8], time.monotonic() - t0,
                         lease.instance)
            finally:
                shutil.rmtree(work, ignore_errors=True)
    except JobCancelled:
        log.info("early picture work for %s stopped: the card was wanted or the build stopped", version_id[:8])
    except Exception:  # noqa: BLE001  (the clean-up makes what is missing)
        log.warning("early picture work for %s failed", version_id[:8], exc_info=True)
    finally:
        if lease is not None:
            await lease.end()
        if _running.get(version_id) is state:
            del _running[version_id]


async def _pictures(sc: Any, inst: str, work: Path) -> None:
    """Sharpen the pictures the paint will use, make their evened-light copies and sharpen those, one graph at a time."""
    from . import srcproject, unshaded

    picture = sc.file("input")
    if picture is None:
        return
    source, front = srcproject.original_pictures(sc, Path(picture))
    drawn = {"picture": Path(picture), "source": source, "front": front, **srcproject._turn_pictures(sc, {})}

    async def sharpen(files: dict[str, Any]) -> None:
        for key, path in files.items():
            if path is not None and srcproject.needs_upscale(path):
                await srcproject._upscale_on(sc, {key: path}, work, {"upscaled": [], "model": None}, time.time(), inst,
                                             None, fallback=False)

    await sharpen(drawn)
    reference = sc.lineage_file("cutout", ("concept",))
    if not (sc.category or {}).get(unshaded.KEY) or reference is None:
        return
    made, _ = await copies(sc, drawn, Path(reference), work / "even")
    if made is not None:
        await sharpen({k: made.get(k) for k in drawn})


async def wait(sc: Any) -> float:
    """The clean-up's side: let early work that is drawing finish (the seconds waited), and stop work still waiting
    for a card. 0.0 when there is none."""
    try:
        mesh = sc.stage_version("mesh")
        state = _running.get(mesh.id) if mesh is not None else None
    except Exception:  # noqa: BLE001
        return 0.0
    if state is None or state.task is None:
        return 0.0
    if not state.drawing:
        state.task.cancel()
        return 0.0
    t0 = time.monotonic()
    while not state.task.done() and time.monotonic() - t0 < WAIT_SECONDS:
        sc.progress(None, f"Waiting for the pictures being sharpened, {int(time.monotonic() - t0)} s")
        await asyncio.wait({state.task}, timeout=2.0)
    return round(time.monotonic() - t0, 1)
