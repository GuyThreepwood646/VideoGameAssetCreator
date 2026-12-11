"""Which parts of the picture give off light (the glow map's light test), asked of the installed picture editor.

The step 1 picture is drawn twice at night and twice with its lights off, on one card. A pixel gives off light when it stays
bright at night and goes dark with the lights off, in both pairs: pale paint is bright in the picture and dark in both
drawings. A picture where that is a small part of the object is drawn a third time and must agree. A building's other
sides are shown the same way: the finished model from four corners, at night, with the lit parts of the picture beside it.

Everything here only answers; vgac/glow.py decides what becomes of it. No card, a busy card, no editor model, or a drawing that fails
or takes too long raises (the glow map is then made without it); a Stop raises through to the job.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import face, imaging, srcproject

SIDE = 1024
NIGHT_V = 0.35          # bright at night from this V (0..1)
PICTURE_V = 0.55        # and at least this bright in the picture
OFF_DARK = 0.35         # dark with the lights off: V under this share of the picture's, after the whole drawing's own change
OFF_CHROMA = 0.25       # or its colour gone by this much (max - min of the channels) ...
OFF_CHROMA_V = 0.75     # ... while V is under this share
FLOOR = 0.005           # share of the object: less lit than this is an unlit picture
THIRD = 0.02            # share of the object: up to this a third drawing must agree
BLUR = 1.5
BACK = 200              # the grey a cut-out is laid on
CORNERS = (45.0, 135.0, 225.0, 315.0)
CORNER_TILT = 20.0
CORNER_WIDTH = 0.95     # of the model's diagonal
SHEET_BACK = 0.75
SHEET_V = 0.35          # a part of the sheet gives off light from this V
GHOST = 0.002           # share of the sheet lit off the object from which the drawing is not used
BUSY_SECONDS = 600      # how long the step waits for a busy card
BUSY_ASK = 5.0          # how often the queue is asked for it meanwhile ...
BUSY_TICK = 0.25        # ... and how often a Stop is looked for
ALIGNED = 0.06          # mean colour difference up to which the step 1 picture is the cut-out with its background

NIGHT = ("Turn this into the same picture at pitch-dark moonless night with no outside light. Keep every shape in exactly the same place. "
         "Only the parts that already give off their own light in the picture (lit lamps, neon, lit windows, flames, screens, glowing parts) "
         "stay bright in the same colours; every painted, pale or sunlit surface becomes almost black. Plain black background. Do not add any new light.")
OFF = ("The same picture with all electric lights, lamps, neon, flames and lit windows switched off: every part that gives off light is now "
       "dark and unlit. Keep the daylight, the colours, the shapes and everything else exactly the same.")
SHEET = ("Turn Picture 1 into pitch-dark night. Keep every shape in exactly the same place, all four views. Picture 2 shows the same object from "
         "one side at night with its lights on. In Picture 1 only the parts of the kinds that are bright in Picture 2 shine, in the same colours, "
         "on every side of the object; everything else is almost black. Do not add any other light. Plain black background.")


class NoAnswer(RuntimeError):
    """The light test could not run. `why`: "no_card", "busy" or "failed" (a drawing), which another try can change."""

    def __init__(self, why: str, message: str):
        super().__init__(message)
        self.why = why


def why_not(e: Exception) -> str:
    """What kept the light test from running: NoAnswer's own word, "no_editor" when the engine does not have the drawing model
    or its nodes, "failed" for any other error of a drawing, else "other"."""
    from .comfy import ComfyError

    if isinstance(e, NoAnswer):
        return e.why
    if isinstance(e, ComfyError):
        said = f"{e} {e.node_errors}".lower()
        missing = any(w in said for w in ("value_not_in_list", "not in list", "missing_node_type", "does not exist", "not found"))
        return "no_editor" if missing else "failed"
    import httpx

    return "failed" if isinstance(e, httpx.HTTPError) else "other"


def _v(x: np.ndarray) -> np.ndarray:
    return x.max(axis=-1)


def _chroma(x: np.ndarray) -> np.ndarray:
    return x.max(axis=-1) - x.min(axis=-1)


def _soft(x: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), BLUR)


def read(path: Path | str) -> np.ndarray:
    """A picture as floats 0..1, SIDE x SIDE x 3."""
    import cv2
    from PIL import Image

    with Image.open(path) as im:
        return cv2.resize(np.asarray(im.convert("RGB")), (SIDE, SIDE)).astype(np.float32) / 255


def stage_picture(picture: Path, cutout: Path, dest: Path) -> tuple[np.ndarray, np.ndarray]:
    """The picture the editor is given, written to dest: `picture` at SIDE, centred on grey, and the object's mask from the
    cut-out's alpha laid out the same way. -> (the picture as floats, the mask)."""
    from PIL import Image

    def square(im: Any, back: tuple[int, int, int, int]) -> Any:
        im = im.copy()
        im.thumbnail((SIDE, SIDE))
        sq = Image.new("RGBA", (SIDE, SIDE), back)
        sq.paste(im, ((SIDE - im.width) // 2, (SIDE - im.height) // 2), im if back[3] else None)
        return sq

    with Image.open(cutout) as c, Image.open(picture) as p:
        cut, pic = c.convert("RGBA"), p.convert("RGBA")
    same = cut.size == pic.size
    if same:
        inside = np.asarray(cut)[..., 3] > 250
        gap = np.abs(np.asarray(cut, np.float32)[..., :3] - np.asarray(pic, np.float32)[..., :3])[inside]
        same = bool(gap.size) and float(gap.mean()) / 255 <= ALIGNED
    if not same:
        pic = cut   # another picture or framing: the cut-out is what the views were fitted from
    out = square(pic, (BACK, BACK, BACK, 255)).convert("RGB")
    out.save(dest)
    obj = np.asarray(square(cut, (0, 0, 0, 0)))[..., 3] > 127
    return np.asarray(out, np.float32) / 255, obj


def lit_once(picture: np.ndarray, night: np.ndarray, off: np.ndarray, obj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One night drawing and one lights-off drawing -> (the pixels that give off light, the pixels bright at night).
    The lights-off drawing is first set to the picture's own brightness (the object's median change)."""
    a, b, c = _soft(picture), _soft(night), _soft(off)
    va = np.maximum(_v(a), 0.05)
    med = float(np.clip(np.median((_v(c) / va)[obj]), 0.2, 1.0)) if obj.any() else 1.0
    c = np.minimum(c / med, 1.0)
    ratio = _v(c) / va
    bright = (_v(b) >= NIGHT_V) & obj
    dark = (ratio <= OFF_DARK) | ((_chroma(a) - _chroma(c) >= OFF_CHROMA) & (ratio <= OFF_CHROMA_V))
    return bright & (_v(a) >= PICTURE_V) & dark, bright


def agreed(tests: list[np.ndarray]) -> np.ndarray:
    """The pixels every drawing calls lit, specks removed."""
    import cv2

    return cv2.morphologyEx(np.logical_and.reduce(tests).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0


def share(mask: np.ndarray, obj: np.ndarray) -> float:
    return float(mask.sum()) / max(int(obj.sum()), 1)


async def _draw(sc: Any, card: str, lease: Any, pictures: list[Path], words: str, seed: int, name: str, dest: Path) -> np.ndarray:
    """One edit on `card`. Stop, and running out of time, take the prompt off the card."""
    from .comfy import ComfyClient, ComfyError
    from .graphs.qwen_edit import edit_graph

    if getattr(lease, "revoked", False):
        raise NoAnswer("busy", f"the card was taken back: {lease.revoked_reason}")
    client = sc.client(card)
    names = [await client.stage_input(p, f"vgac_{sc.version.id[:8]}_{name}_{i}.png") for i, p in enumerate(pictures)]
    graph = edit_graph(names[0], words, seed, sc.prefix(name), reference_name=names[1] if len(names) > 1 else None)
    sc.note_card(card)
    sc.ctx.check_cancelled()
    pid = await client.queue_prompt(graph)

    def on_poll(elapsed: float) -> None:
        sc.ctx.progress(None, f"Looking for the lit parts: {int(elapsed)} s")
        sc.ctx.check_cancelled()

    try:
        entry = await client.wait(pid, poll_seconds=0.5, timeout=sc.settings.job_timeout_seconds, on_poll=on_poll)
    except BaseException:
        await client.withdraw(pid)
        raise
    imgs = ComfyClient.images_of(entry, "save")
    if not imgs:
        raise ComfyError("the drawing gave no picture")
    await client.download_output(imgs[0], dest)
    return await asyncio.to_thread(read, dest)


async def take_card(sc: Any) -> tuple[str, Any]:
    """(a card that draws pictures and answers, the queue's lease on it). Raises when there is none, or when all stay busy for
    BUSY_SECONDS; a Stop ends the wait. A step that cannot ask the queue gets the card without a lease, as the face
    close-ups do."""
    import inspect

    from .stages import face_detail

    wait = getattr(getattr(sc, "ctx", None), "wait_card", None)
    if wait is not None:
        # The queue hands over the first of these cards to come free, ahead of its own queue (jobs.wait_for_card).
        live = [c for c in face_detail.image_instances(sc) if (await sc.client(c).vram_summary()).get("reachable")]
        if not live:
            raise NoAnswer("no_card", "no card that draws pictures answers")

        def tick(seconds: float) -> None:
            sc.ctx.progress(None, f"Looking for the lit parts: waiting for a free graphics card, {int(seconds)} s "
                                  f"(at most {BUSY_SECONDS // 60} min)")
            sc.ctx.check_cancelled()

        lease, why = await wait(kind=face_detail.LEND_KIND, cards=live, step="glow map", timeout=BUSY_SECONDS, on_tick=tick)
        if lease is None:
            raise NoAnswer("busy", f"the card stayed busy: {why}")
        return lease.instance, lease
    borrow = getattr(getattr(sc, "ctx", None), "borrow", None)
    can = borrow is not None and "only" in inspect.signature(borrow).parameters
    t0 = time.monotonic()
    while True:
        why, busy = "no card that draws pictures", False
        for card in face_detail.image_instances(sc):
            if not (await sc.client(card).vram_summary()).get("reachable"):
                why = why if busy else f"the graphics engine on {card} does not answer"
                continue
            if not can:
                return card, None
            lease, refused = await borrow(kind=face_detail.LEND_KIND, only=card, step="glow map", claimed=True)
            if lease is not None:
                return card, lease
            why, busy = f"the card stayed busy: {refused}", True
        if not busy or time.monotonic() - t0 >= BUSY_SECONDS:
            raise NoAnswer("busy" if busy else "no_card", why)
        ask_at = time.monotonic() + BUSY_ASK
        while time.monotonic() < ask_at:
            waited = int(time.monotonic() - t0)
            sc.ctx.progress(None, f"Looking for the lit parts: waiting for a free graphics card, {waited} s (at most {BUSY_SECONDS // 60} min)")
            sc.ctx.check_cancelled()
            await asyncio.sleep(BUSY_TICK)


async def ask(sc: Any, picture: Path, cutout: Path, glb: Path, base: Path, work: Path) -> dict[str, Any]:
    """look, and with lit parts the sheet of the building's other sides, on one card held for the whole of it."""
    import zlib

    card, lease = await take_card(sc)
    try:
        # the picture and the version: a Resume draws the same, a redo draws anew
        seed = zlib.crc32(Path(cutout).read_bytes() + str(sc.version.id).encode()) & 0x7FFFFFFF
        seen = await look(sc, card, lease, picture, cutout, seed, Path(work))
        if not seen["unlit"]:
            def load() -> tuple[Any, np.ndarray]:
                return face.load_mesh(glb), imaging.read_map(base)

            mesh, colour = await asyncio.to_thread(load)
            seen["sheet"], seen["record"]["sheet"] = await sheet(sc, seen, mesh, np.asarray(colour, np.float64)[..., :3], Path(work))
        return seen
    finally:
        if lease is not None:
            await lease.end()


async def look(sc: Any, card: str, lease: Any, picture: Path, cutout: Path, seed: int, work: Path) -> dict[str, Any]:
    """The picture's lit parts: {picture, obj, lit, bright (at night, in any drawing), unlit, card, record}."""
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    src = work / "picture.png"
    pic, obj = await asyncio.to_thread(stage_picture, Path(picture), Path(cutout), src)
    if not obj.any():
        raise RuntimeError("the cut-out is empty")
    tests: list[np.ndarray] = []
    brights: list[np.ndarray] = []

    async def pair(k: int) -> None:
        night = await _draw(sc, card, lease, [src], NIGHT, seed + k, f"glow_night_{k}", work / f"night_{k}.png")
        off = await _draw(sc, card, lease, [src], OFF, seed + k, f"glow_off_{k}", work / f"off_{k}.png")
        t, b = await asyncio.to_thread(lit_once, pic, night, off, obj)
        tests.append(t)
        brights.append(b)

    await pair(0)
    await pair(1)
    lit = agreed(tests)
    first = share(lit, obj)
    if FLOOR <= first < THIRD:
        await pair(2)
        lit = agreed(tests)
    s = share(lit, obj)
    unlit = s < FLOOR
    if unlit:
        lit = np.zeros_like(lit)
    return {"picture": pic, "obj": obj, "lit": lit, "bright": np.logical_or.reduce(brights), "unlit": unlit, "card": card, "lease": lease,
            "record": {"drawings": 2 * len(tests), "lit_share": round(s, 4), "lit_share_first_two": round(first, 4), "unlit": unlit,
                       "seed": seed, "card": card, "draw_seconds": round(time.time() - t0, 1)}}


# --- a building's other sides -----------------------------------------------------------------------------------------


def corner_cameras(mesh: dict[str, np.ndarray]) -> list[Any]:
    lo, hi = mesh["verts"].min(0), mesh["verts"].max(0)
    width = float(np.linalg.norm(hi - lo)) * CORNER_WIDTH
    return [face.Camera((lo + hi) / 2, yaw, width, SIDE // 2, CORNER_TILT) for yaw in CORNERS]


def corner_sheet(mesh: dict[str, np.ndarray], base: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[Any]]:
    """The model from four corners, two by two, shaded a little by which way it faces. -> (sheet, object mask, rasters)."""
    h = SIDE // 2
    sheet, obj, rasters = np.full((SIDE, SIDE, 3), SHEET_BACK), np.zeros((SIDE, SIDE), bool), []
    for k, cam in enumerate(corner_cameras(mesh)):
        ras = srcproject.Raster(mesh, cam)
        im = srcproject.render_colour(ras, base, SHEET_BACK)
        im[ras.mask] *= (0.7 + 0.3 * np.clip(ras.cos[ras.mask], 0.0, 1.0))[:, None]
        y, x = (k // 2) * h, (k % 2) * h
        sheet[y:y + h, x:x + h], obj[y:y + h, x:x + h] = im, ras.mask
        rasters.append(ras)
    return np.clip(sheet, 0.0, 1.0), obj, rasters


def ghost_share(night: np.ndarray, obj: np.ndarray) -> float:
    """Share of the sheet that is lit where there is no object (grown by a few pixels)."""
    import cv2

    near = cv2.dilate(obj.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0
    return float(((_v(night) >= SHEET_V) & ~near).mean())


async def sheet(sc: Any, seen: dict[str, Any], mesh: dict[str, np.ndarray], base: np.ndarray,
                work: Path) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """The four corners drawn at night. -> ({night, rasters} or None, record). A drawing lit on its background is made once
    more, and then not used."""
    import cv2
    from PIL import Image

    t0 = time.time()
    day, obj, rasters = await asyncio.to_thread(corner_sheet, mesh, base)
    a, b = work / "corners.png", work / "lit.png"
    soft = cv2.GaussianBlur(cv2.dilate(seen["lit"].astype(np.float32), np.ones((5, 5))), (0, 0), 1)
    Image.fromarray((day * 255).astype(np.uint8)).save(a)
    Image.fromarray((np.clip(seen["picture"] * soft[..., None], 0, 1) * 255).astype(np.uint8)).save(b)
    rec: dict[str, Any] = {"drawings": 0, "ghost": []}
    for k in range(2):
        night = await _draw(sc, seen["card"], seen["lease"], [a, b], SHEET, seen["record"]["seed"] + k, f"glow_sheet_{k}",
                            work / f"sheet_{k}.png")
        g = ghost_share(night, obj)
        rec["drawings"] += 1
        rec["ghost"].append(round(g, 5))
        if g < GHOST:
            return {"night": night, "rasters": rasters}, {**rec, "used": True, "seconds": round(time.time() - t0, 1)}
    return None, {**rec, "used": False, "seconds": round(time.time() - t0, 1)}
