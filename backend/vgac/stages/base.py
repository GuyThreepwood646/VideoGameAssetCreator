"""StageContext: everything a stage operation needs, plus shared helpers (ComfyUI runs, Blender, lineage files)."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import shutil
from pathlib import Path
from typing import Any, Iterator

from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import library, redo, reference
from ..comfy import ComfyClient, ComfyError, ComfyStalled, time_limit_for
from ..db import Asset, Project, Version
from ..graphs.birefnet import cutout_graph
from ..imaging import alpha_bbox, polish_cutout, white_composite
from ..jobs import JobContext, stalled_message
from ..tools import run_blender, run_unity


log = logging.getLogger("vgac.stages")


def _lineage_entry(v: Version) -> dict[str, Any]:
    return {"stage": v.stage, "version_id": v.id, "params": redo.used(v), "files": v.files}


def manifest_provenance(sc: "StageContext") -> dict[str, Any]:
    """What an export manifest records about where the asset came from, in one lineage walk: models (every model used
    along the lineage, then by this run, by id), seeds (per stage, plus the turnaround's per-view seeds) and lineage
    (concept first)."""
    models: dict[str, dict[str, Any]] = {}
    seeds: dict[str, Any] = {}
    chain = list(reversed(list(sc.iter_lineage())))
    for v in chain:
        if any(isinstance(m, dict) and m.get("role") == "moves" for m in v.metrics.get("models") or []):
            # A rig version lists every source of its moves ("Add a move"): a newer one replaces an older list.
            models = {k: m for k, m in models.items() if m.get("role") != "moves"}
        for m in v.metrics.get("models") or []:
            models[m.get("id", m.get("name"))] = m
        if redo.used(v).get("seed") is not None:
            seeds[v.stage] = redo.used(v).get("seed")
        if v.stage == "turnaround":
            seeds["turnaround_views"] = {k: info.get("seed") for k, info in (v.metrics.get("views") or {}).items()}
    for m in sc.models_used.values():
        models[m.get("id", m.get("name"))] = m
    return {"models": models, "seeds": seeds, "lineage": [_lineage_entry(v) for v in chain]}


def random_seed() -> int:
    return random.randint(1, 2**31 - 1)


def slug(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return s or "asset"


class StageContext:
    def __init__(self, ctx: JobContext, db: Session, version: Version) -> None:
        self.ctx = ctx
        self.db = db
        self.version = version
        self.asset: Asset = db.get(Asset, version.asset_id)
        self.project: Project = db.get(Project, self.asset.project_id)
        self.settings = ctx.settings
        self.category = reference.category(self.asset.category)
        self.style = reference.style(self.asset.style_preset) if self.asset.style_preset in {s["id"] for s in reference.styles()} else {"id": self.asset.style_preset, "model": "zturbo", "prompt_block": ""}
        self.platform = self.asset.platform_target or self.project.platform_target
        self.budget = reference.budget(self.asset.category, self.platform)
        self.dir: Path = library.version_dir(self.asset, version, self.settings)
        self.models_used: dict[str, dict[str, Any]] = {}

    # --- progress and persistence ------------------------------------------------

    def progress(self, fraction: float | None = None, message: str | None = None) -> None:
        self.ctx.progress(fraction, message)
        self.ctx.check_cancelled()

    def save(self) -> None:
        self.db.add(self.version)
        self.db.commit()

    def _fresh(self) -> None:
        """Read the version's file list and metrics as they are stored now before changing them. Another job (the
        early picture sharpening during the 3D build) writes to the same row through its own session; saving this
        context's older copy of the whole list would drop what it added (WP-82). Nothing is lost here: every change
        made through this context is saved at once, so there is nothing unsaved to discard."""
        try:
            if not self.db.is_modified(self.version, include_collections=False):
                self.db.refresh(self.version, ["files_json", "metrics_json"])
        except Exception:  # noqa: BLE001  (a row that is not stored yet: keep the copy in hand)
            pass

    def register(self, key: str, path: Path | str) -> str:
        self._fresh()
        rel = library.register_file(self.version, key, path, self.settings)
        self.save()
        return rel

    def publish(self) -> None:
        """Tell the open pages this version changed (its files, so a picture made mid-step shows at once)."""
        from ..db import version_to_dict
        from ..events import bus

        bus.publish_threadsafe({"type": "version", "version": version_to_dict(self.version)})

    def set_metrics(self, **values: Any) -> None:
        self._fresh()
        library.update_metrics(self.version, **values)
        self.save()

    def set_params(self, **values: Any) -> None:
        """Record what the step used. A setting of the step (or a companion of one) goes to `resolved` and never
        creates or changes a choice in `params`; anything else is a record of the request (redo.py). A version made
        before `resolved` existed keeps everything in `params`."""
        p = self.version.params
        r = getattr(self.version, "resolved", None)
        worked = redo.worked_names(self.version.stage) if r is not None else set()
        for key, value in values.items():
            if key in worked:
                r[key] = value
            else:
                p[key] = value
        self.version.params = p
        if r is not None:
            self.version.resolved = r
        self.save()



    def use_model(self, model_id: str) -> None:
        self.models_used[model_id] = reference.model_record(model_id)
        self.set_metrics(models=list(self.models_used.values()))

    @property
    def params(self) -> dict[str, Any]:
        return self.version.params

    @property
    def parent(self) -> Version | None:
        if not self.version.parent_version_id:
            return None
        return self.db.get(Version, self.version.parent_version_id)

    def selected_version(self, stage: str) -> Version | None:
        # With Make it move off, a rig kept on this asset earlier is never an input: export builds on the kept Clean up
        # version (pipeline.skipped_stages), and the rig stays only in the version history.
        if stage == "rig" and not self.asset.make_it_move:
            return None
        return self.db.scalar(select(Version).where(Version.asset_id == self.asset.id, Version.stage == stage, Version.selected == True))  # noqa: E712

    def iter_lineage(self, include_self: bool = True) -> Iterator[Version]:
        """This version (unless include_self is False), then its parent, grandparent and so on up to the concept.
        The one lineage walk (CODE-AUDIT D9); a parent loop in the data ends the walk instead of hanging it."""
        v: Version | None = self.version if include_self else self.parent
        seen: set[str] = set()
        while v is not None and v.id not in seen:
            yield v
            seen.add(v.id)
            v = self.db.get(Version, v.parent_version_id) if v.parent_version_id else None

    def stage_version(self, stage: str) -> Version | None:
        """The version of `stage` in this version's lineage, else the selected one for the asset."""
        for v in self.iter_lineage(include_self=False):
            if v.stage == stage:
                return v
        return self.selected_version(stage)

    def lineage_file(self, key: str, stages: tuple[str, ...] | None = None) -> Path | None:
        """File `key` of an earlier step. Only the nearest version of each named stage is asked: the one in this
        version's lineage, else (a stage the lineage has none of) the kept one, as stage_version. A key that version
        lacks means the step made none, so nothing is taken from its own parent or from another branch. With several
        stages, those in the lineage are asked first, nearest first. A caller that needs more writes it out."""
        wanted = stages or reference.STAGE_ORDER
        nearest: dict[str, Version] = {}
        for v in self.iter_lineage(include_self=False):
            if v.stage in wanted:
                nearest.setdefault(v.stage, v)
        for v in [*nearest.values(), *(self.selected_version(s) for s in wanted if s not in nearest)]:
            if v is not None:
                p = library.version_file(v, key, self.settings)
                if p is not None:
                    return p
        return None

    def file(self, key: str) -> Path | None:
        return library.version_file(self.version, key, self.settings)

    def lineage(self) -> list[dict[str, Any]]:
        """The lineage from the concept down to this version, as the manifest records it."""
        return [_lineage_entry(v) for v in reversed(list(self.iter_lineage()))]

    # --- ComfyUI --------------------------------------------------------------

    def client(self, instance: str | None = None) -> ComfyClient:
        name = instance or self.ctx.instance
        c = self.ctx.clients.get(name)
        if c is None:
            raise RuntimeError(f"no ComfyUI client for instance {name!r}")
        return c

    def prefix(self, tag: str = "") -> str:
        p = f"vgac/{self.asset.id[:8]}/{self.version.stage}/{self.version.id[:8]}"
        return f"{p}/{tag}" if tag else p

    async def comfy(self, graph: dict[str, Any], instance: str | None = None, poll: float = 1.0, message: str = "",
                    base: float = 0.0, span: float = 1.0, timeout: float | None = None) -> dict[str, Any]:
        """Queue a graph and wait, reporting elapsed time as the job message. `timeout` (seconds, counted from when the
        prompt leaves the engine's queue) can only shorten the limit; a call that stalls under one withdraws its own prompt,
        so a hung prompt does not keep the card from the next job."""
        client = self.client(instance)
        self.note_card(client.name)
        self.progress(base, f"{message or 'running'} on instance {client.name}")

        def on_poll(elapsed: float) -> None:
            self.ctx.progress(None, f"{message or 'running'} on instance {client.name}: {int(elapsed)} s")
            self.ctx.check_cancelled()

        limit = time_limit_for(graph, self.settings.job_timeout_seconds)
        if timeout is not None:
            limit = timeout if limit is None else min(limit, timeout)
        try:
            return await client.run(graph, poll_seconds=poll, timeout=limit, on_poll=on_poll)
        except ComfyStalled as e:
            if timeout is not None:
                mine = [pid for c, pid in self.ctx.prompts if c is client]
                if mine:
                    await client.withdraw(mine[-1])
            step = message or "this step"
            raise ComfyError(stalled_message(client.name, step, limit, self.settings)) from e
        finally:
            # The card's part is over; what follows (the pictures painted onto the model, saving) runs on this computer,
            # and the label said "on instance b" for ten minutes after the draws were done.
            self.progress(base + span, f"{message}: finished, now working on the result on this computer" if message else None)

    def note_card(self, instance: str) -> None:
        """A graph is going to this card: remember it, in the order cards were first used (record_cards)."""
        used = self.__dict__.setdefault("_cards_used", [])
        if instance not in used:
            used.append(instance)

    def record_cards(self) -> None:
        """Write metrics.cards = [{instance, gpu}] for every card this run drew on (none: no card was used), and the
        plain note a same-seed repeat carries when its card was not available (payload seed_card_note). Never fails a job."""
        try:
            from ..jobs import gpu_name

            used = list(self.__dict__.get("_cards_used") or [])
            values: dict[str, Any] = {}
            if used:
                values["cards"] = [{"instance": n, "gpu": gpu_name(n, self.settings)} for n in used]
            note = (self.ctx.payload or {}).get("seed_card_note")
            if note:
                values["seed_card_note"] = note
            if values:
                self.set_metrics(**values)
        except Exception:  # noqa: BLE001  (a record never fails a job)
            log.exception("could not record the cards used")

    async def stage_input(self, path: Path | str, name: str, instance: str | None = None) -> str:
        return await self.client(instance).stage_input(path, name)

    async def download_image(self, entry: dict[str, Any], node: str, dest: Path, instance: str | None = None) -> Path:
        imgs = ComfyClient.images_of(entry, node)
        if not imgs:
            raise ComfyError(f"node {node!r} produced no image; outputs: {json.dumps(entry.get('outputs', {}))[:800]}")
        return await self.client(instance).download_output(imgs[0], dest)

    async def download_mesh(self, entry: dict[str, Any], dest: Path, instance: str | None = None) -> Path:
        items = ComfyClient.files_of(entry, "3d") or ComfyClient.files_of(entry, "result") or ComfyClient.files_of(entry, "files")
        if not items:
            raise ComfyError(f"no 3d output found; outputs: {json.dumps(entry.get('outputs', {}))[:800]}")
        return await self.client(instance).download_output(items[0], dest)

    async def cutout(self, image_path: Path, name: str, instance: str | None = None, base: float = 0.0, span: float = 0.1) -> dict[str, Path]:
        """BiRefNet cutout of a local image: writes <name>.png (RGBA) and <name>_white.png next to it. Runs on the image
        card the job runs on (concept and turnaround jobs run on an image card, which may be the one that took over
        while the usual card is off), else the one Settings.stage_instances gives the concept stage."""
        if instance is None:
            instance = self.ctx.instance if self.ctx.instance in self.ctx.clients else self.settings.stage_instances["concept"]
        src_name = await self.stage_input(image_path, f"vgac_{self.version.id[:8]}_{name}_src.png", instance)
        entry = await self.comfy(cutout_graph(src_name, self.prefix(name)), instance=instance, message=f"cutout {name}", base=base, span=span)
        dest = self.dir / f"{name}.png"
        await self.download_image(entry, "save", dest, instance)
        return await self.finish_cutout(dest, source=image_path)

    def _cutout_polish_on(self) -> bool:
        """The concept step's "cutout_polish" trial setting (off by default), read from this version or its concept."""
        if (self.params or {}).get("cutout_polish") is True:
            return True
        if self.version.stage == "concept":
            return False
        try:
            cv = self.stage_version("concept")
        except Exception:  # noqa: BLE001
            return False
        return bool(cv is not None and (cv.params or {}).get("cutout_polish") is True)

    async def finish_cutout(self, dest: Path, source: Path | None = None) -> dict[str, Path]:
        """Polish the cut-out when the trial setting is on (restore non-backdrop interior holes and bleed edge RGB), then write the white copy and
        measure the outline numbers of a cut-out already written to `dest` (by cutout(), or downloaded from a graph
        that holds the cut-out nodes itself)."""
        # Pure image work off the event loop; the session stays on this side.
        polished = await asyncio.to_thread(polish_cutout, dest, source) if self._cutout_polish_on() else None
        white = await asyncio.to_thread(white_composite, dest)
        stats = await asyncio.to_thread(alpha_bbox, dest)
        if polished is not None:
            stats = {**stats, "polish": polished}
        if getattr(self.asset, "category", None) == "quadruped":
            try:
                from .. import leg_check
                lm, probs = await asyncio.to_thread(leg_check.check_cutout, dest)
                stats = {**stats, "leg_check": {
                    "subject": lm.get("subject"),
                    "open_under_body": lm.get("open_under_body"),
                    "problems": probs,
                }}
            except Exception:  # noqa: BLE001
                pass
        self.use_model("birefnet")
        return {"cutout": dest, "white": white, "stats": stats}

    # --- host tools ---------------------------------------------------------------

    async def blender(self, script: str, args: list[Any], log_name: str | None = None, timeout: float = 3600) -> str:
        self.ctx.check_cancelled()
        log_path = self.dir / (log_name or f"{Path(script).stem}.log")
        return await asyncio.to_thread(run_blender, self.settings, script, args, log_path, timeout, self.ctx.register_process)

    async def unity(self, method: str, args: dict[str, Any], flags: list[str], log_name: str, timeout: float = 3600,
                    project_path: Path | str | None = None) -> str:
        self.ctx.check_cancelled()
        return await asyncio.to_thread(run_unity, self.settings, method, args, flags, self.dir / log_name, timeout, self.ctx.register_process, project_path)

    def copy_in(self, src: Path | str, name: str) -> Path:
        dest = self.dir / name
        shutil.copy2(src, dest)
        return dest
