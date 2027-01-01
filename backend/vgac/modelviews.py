"""Redrawing views of a built model and laying them on its texture.

The model is rendered in flat colour from a camera, the edit model redraws that render (with the head of the step 1
picture as a second picture), the redraw is checked against its own render (outline and the offset of detail inside it),
and each texel then takes its colour mostly from the view that sees it most squarely. No step calls this yet.

The pieces, in the order a caller uses them:
    figure_camera / head_camera      where to look from (the head from its frame, headframe.py)
    render_view                      the guide: the model's own colour from that camera
    head_picture                     Picture 2: the head of the step 1 picture
    redraw / redraw_checked          the card job, with a second seed when the check fails
    check_redraw                     does the redraw sit on the model
    cutout                           which pixels of the redraw may be painted
    steel_mask, keep_detail          what is kept of a redraw: its detail on the guide's broad tone
    Laydown, head_region, facing     the redraws laid straight on the texture, limited to a region (head_region: headframe.py)

Images are float RGB arrays in 0..1. Millimetres are on a figure of FIGURE_HEIGHT_M. Everything here except the two
redraw functions is processor work; a step runs it in a thread (asyncio.to_thread).
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes

from . import face, srcproject as sp
from .comfy import ComfyClient, ComfyError
from .graphs.qwen_edit import compose_graph
from .headframe import HeadFrame, head_frame, head_region  # noqa: F401  (head_frame, head_region: for callers)

SIZE = 1024                     # side of a guide and of its redraw, in pixels; the checks and pixel constants are for it
HIRES_PARAM = "hires_redraws"   # clean-up option: redraw at the sizes below
HIRES_BODY_SIZE = 1536
HIRES_HEAD_SIZE = 1328
GREY = 0.82                     # the background of a guide
FIGURE_HEIGHT_M = 1.7           # the figure height millimetres are read on
MIN_OUTLINE = 0.95
MAX_OFFSET_MM = 2.5
SEEDS = (11, 12)
TILE = 64                       # side of the square in which detail offset is read
MIN_TILES = 3                   # fewer readable squares than this and there is no detail offset to judge
DETAIL_FINE_CM = 1.0            # detail kept from a redraw up to this size
DETAIL_WIDE_CM = 4.5
STEEL_LIMIT_L = 8.0             # how far a redraw's broad shading may move steel from the guide's lightness

# --- prompts ---------------------------------------------------------------------------------------------------------

_MATTE = " Matte, evenly lit surfaces: no reflections, no highlights, no shine, no glare."

# A whole-figure view, Picture 2 the head of the step 1 picture.
BODY_PROMPT = (
    "Picture 1 is a rough 3D render of a character. Redraw Picture 1 as a clean, sharp, finished picture of the same character, "
    "in the same style and level of detail as Picture 2. Keep exactly the pose, the body outline, the camera angle, the framing, "
    "the size and the colours of Picture 1: do not move, turn, add or remove anything. Use Picture 2 only to know the character's "
    "face and materials. Plain light grey background, soft even light, no cast shadows." + _MATTE)

# One picture only: the back view, and views from above or below.
BODY_ONE_PROMPT = (
    "Picture 1 is a rough 3D render of a character. Redraw Picture 1 as a clean, sharp, finished picture of the same character. "
    "Keep exactly the pose, the body outline, the camera angle, the framing, the size and the colours of Picture 1: do not move, "
    "turn, add or remove anything. Plain light grey background, soft even light, no cast shadows." + _MATTE)


def head_prompt(kind: str, hair: str = "", where: str = "") -> str:
    """The prompt of a head close-up. kind: "face" (Picture 2 the head picture), "side" (the same, seen from a side) or
    "back" (one picture, no face). hair is a sentence about the hair, so every view draws it alike ("The hair is ...,
    the same colour all over, smooth, with fine strands."); where ends the back view's first sentence
    (", seen from directly behind")."""
    if kind == "face":
        return ("Picture 1 is a rough 3D render of a character's head. Redraw Picture 1 as a clean, sharp, finished picture of the same person as in "
                "Picture 2. Keep exactly the head's outline, the camera angle, the framing, the size and the position of the eyes, nose and mouth of "
                "Picture 1: do not move or turn anything. The face, skin and hair are those of Picture 2. Plain light grey background, soft even light.")
    hair = f"{hair.strip()} " if hair.strip() else ""
    if kind == "side":
        return ("Picture 1 is a rough 3D render of a character's head and shoulders seen from the side. Redraw Picture 1 as a clean, sharp, finished "
                "picture of the same person as in Picture 2, seen from that same side. Keep exactly the head's outline, the camera angle, the framing "
                "and the size of Picture 1: do not move or turn anything. " + hair + "Plain light grey background, soft even light.")
    if kind == "back":
        return (f"Picture 1 is a rough 3D render of the back of a character's head and shoulders{where}. Redraw Picture 1 as a clean, sharp, finished picture "
                "of the same thing. Keep exactly the head's outline, the camera angle, the framing, the size and the colours of Picture 1: do not move, "
                "turn, add or remove anything, and do not draw a face. " + hair + "Plain light grey background, soft even light.")
    raise ValueError(f"unknown head view kind {kind!r}")


# --- cameras and renders ---------------------------------------------------------------------------------------------


def wants_hires(sc: Any) -> bool:
    """Whether this clean-up asked for the larger redraws."""
    from . import redo  # noqa: PLC0415

    v = getattr(sc, "version", None)
    if v is None:
        return False
    if hasattr(v, "stage"):
        params = redo.used(v)
    else:
        params = {**(getattr(v, "params", None) or {}), **(getattr(v, "resolved", None) or {})}
    return params.get(HIRES_PARAM) is True


def px(at_base: int, size: int) -> int:
    """A pixel constant made for SIZE, at a picture of side size. Only larger pictures scale it."""
    return int(round(at_base * max(size, SIZE) / SIZE))


def figure_camera(mesh: dict[str, np.ndarray], yaw: float, tilt: float = 0.0, size: int = SIZE) -> face.Camera:
    """The painter's whole-figure camera. yaw 0 is the front and positive turns to the character's left; positive tilt
    looks down."""
    centre, scale = sp.model_frame(mesh)
    return sp._camera(centre, yaw, scale, size, tilt=tilt)


def head_camera(frame: HeadFrame | None, yaw: float, tilt: float = 0.0, size: int = SIZE, above_eyes: float = -1.1,
                across: float = 9.5) -> face.Camera | None:
    """A close-up of the head and shoulders, aimed on the skull's centre line above_eyes eye spacings from eye height and
    across eye spacings wide. yaw turns as figure_camera's does (frame.yaw_deg looks the face straight on). None without
    a frame (no eyes known)."""
    if frame is None:
        return None
    target = np.array([frame.centre[0], frame.eye_y + above_eyes * frame.spacing, frame.centre[1]])
    return sp._camera(target, yaw, across * frame.spacing, size, tilt=tilt)


def mm_per_px(camera: face.Camera, mesh: dict[str, np.ndarray]) -> float:
    return camera.scale / camera.size * 1000.0 * FIGURE_HEIGHT_M / float(np.ptp(mesh["verts"][:, 1]))


@dataclass
class Render:
    camera: face.Camera
    raster: sp.Raster
    image: np.ndarray           # the guide, on grey
    mm_per_px: float

    @property
    def mask(self) -> np.ndarray:
        return self.raster.mask


def render_view(mesh: dict[str, np.ndarray], texture: np.ndarray, camera: face.Camera) -> Render:
    """The model in flat colour (no light) from the camera: what the edit model redraws."""
    raster = sp.Raster(mesh, camera)
    return Render(camera, raster, sp.render_colour(raster, texture, bg=GREY), mm_per_px(camera, mesh))


def head_picture(cutout: Image.Image) -> np.ndarray:
    """Picture 2: the head of the step 1 cut-out on the guide's grey."""
    cut = np.asarray(cutout.convert("RGBA"), dtype=np.float64) / 255.0
    ys, xs = np.nonzero(cut[..., 3] > 0.5)
    if not len(ys):
        raise ValueError("the cut-out is empty")
    top, height = int(ys.min()), int(ys.max() - ys.min())
    cx, half = int(np.median(xs[ys <= top + 0.07 * height])), int(0.13 * height)
    head = cut[max(0, top - int(0.02 * height)):top + 2 * half, max(0, cx - half):cx + half]
    return head[..., :3] * head[..., 3:] + GREY * (1 - head[..., 3:])


# --- the redraw's outline --------------------------------------------------------------------------------------------


def redraw_mask(picture: np.ndarray, guide_mask: np.ndarray) -> np.ndarray:
    """The subject of a redraw. The background colour is read where the guide shows background (a close-up's corners can
    be subject), specks are dropped, and a hole the guide says is subject is filled: a pale surface near the background's
    grey would otherwise read as background."""
    import cv2  # noqa: PLC0415

    n = guide_mask.shape[0]
    around = px(8, n) * 2 + 1
    away = ~cv2.dilate(guide_mask.astype(np.uint8), np.ones((around, around), np.uint8)).astype(bool)
    bg = np.median(picture[away], 0) if away.sum() > 400 * (max(n, SIZE) / SIZE) ** 2 else np.full(3, GREY)
    m = (np.abs(picture - bg).max(2) > 0.06).astype(np.uint8)
    speck = px(2, n) * 2 + 1
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((speck, speck), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        keep = [i for i in range(1, n) if stats[i, 4] > 0.03 * stats[1:, 4].max()]
        m = np.isin(labels, keep)
    m = m.astype(bool)
    return m | (binary_fill_holes(m) & guide_mask)


def cutout(picture: np.ndarray, guide_mask: np.ndarray, core_px: int = 6) -> np.ndarray:
    """Where a redraw may be painted: inside the guide's outline, where the redraw shows the subject or the guide is
    core_px or more inside its own outline."""
    return (redraw_mask(picture, guide_mask) | face.erode(guide_mask, px(core_px, guide_mask.shape[0]))) & guide_mask


# --- the check -------------------------------------------------------------------------------------------------------


def at_check_size(picture: np.ndarray) -> np.ndarray:
    """A picture or mask brought to SIZE, where the outline and offset tests read it; one already that small is kept."""
    import cv2  # noqa: PLC0415

    if picture.shape[0] <= SIZE:
        return picture
    mask = picture.dtype == bool
    out = cv2.resize(picture.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return out > 0.5 if mask else out.astype(np.float64)


def _edges(picture: np.ndarray) -> np.ndarray:
    import cv2  # noqa: PLC0415

    g = cv2.cvtColor((np.clip(picture, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def detail_offsets(guide: np.ndarray, picture: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, int]:
    """How far the picture's detail sits from the guide's, in pixels, per square lying inside the mask; and how many
    squares of the guide have detail to read at all."""
    import cv2  # noqa: PLC0415

    ga, gb = _edges(guide), _edges(picture)
    window = cv2.createHanningWindow((TILE, TILE), cv2.CV_32F)
    out, detailed = [], 0
    h, w = mask.shape
    for y in range(0, h - TILE, TILE // 2):
        for x in range(0, w - TILE, TILE // 2):
            if mask[y:y + TILE, x:x + TILE].mean() < 0.98:
                continue
            ta, tb = ga[y:y + TILE, x:x + TILE], gb[y:y + TILE, x:x + TILE]
            if ta.std() < 4:
                continue
            detailed += 1
            if tb.std() < 4:
                continue
            (dx, dy), response = cv2.phaseCorrelate(ta, tb, window)
            if response > 0.05:
                out.append(np.hypot(dx, dy))
    return np.array(out), detailed


def check_redraw(guide: np.ndarray, picture: np.ndarray, guide_mask: np.ndarray, mm: float) -> dict[str, Any]:
    """{outline, offset_mm, offset_p90_mm, tiles, ok}. Passes when the outlines overlap by MIN_OUTLINE and the detail
    sits within MAX_OFFSET_MM (the median over the squares). With no detail in the guide the outline alone decides; a
    guide with detail whose redraw cannot be matched to it fails. Read at SIZE whatever the pictures' side."""
    mm *= max(guide_mask.shape[0], SIZE) / SIZE
    guide, picture, guide_mask = at_check_size(guide), at_check_size(picture), at_check_size(guide_mask)
    outline = round(sp.iou(redraw_mask(picture, guide_mask), guide_mask), 4)
    off, detailed = detail_offsets(guide, picture, guide_mask)
    offset = p90 = None
    if len(off) >= MIN_TILES:
        offset = round(float(np.median(off)) * mm, 2)
        p90 = round(float(np.percentile(off, 90)) * mm, 2)
        placed = offset <= MAX_OFFSET_MM
    else:
        placed = detailed < MIN_TILES
    return {"outline": outline, "offset_mm": offset, "offset_p90_mm": p90, "tiles": int(len(off)),
            "ok": bool(outline >= MIN_OUTLINE and placed)}


# --- the card job ----------------------------------------------------------------------------------------------------


async def _stage_head(client: Any, head_png: Path, staged: str) -> str:
    """Stage head_png once per (client, base_url/input_dir, path, mtime_ns, size) to avoid redundant uploads."""
    try:
        st = head_png.stat()
    except OSError:
        return await client.stage_input(head_png, f"{staged}_head.png")
    base_url = getattr(client, "base_url", None)
    input_dir = getattr(client, "input_dir", None)
    key = (base_url, str(input_dir) if input_dir is not None else None, str(head_png.resolve()), st.st_mtime_ns, st.st_size)
    cache: dict[tuple[Any, ...], str] | None = getattr(client, "_head_png_cache", None)
    if cache is None:
        cache = {}
        try:
            setattr(client, "_head_png_cache", cache)
        except AttributeError:
            cache = None
    if cache is not None and key in cache:
        cached = cache[key]
        if input_dir is None or (Path(input_dir) / cached).is_file():
            return cached
    name = await client.stage_input(head_png, f"{staged}_head.png")
    if cache is not None:
        cache[key] = name
    return name


async def redraw(client: ComfyClient, guide_png: Path, dest: Path, *, prompt: str, seed: int, prefix: str,
                 staged: str, head_png: Path | None = None, size: int = SIZE, timeout: float | None = None,
                 on_poll: Callable[[float], None] | None = None) -> Path:
    """One Qwen-Image-Edit redraw of the guide, with head_png as Picture 2 when given, written to dest. staged names the
    input files and must be unique to the asset version and view; prefix is the engine's output name. A stop (on_poll
    raising) or a time-out takes this prompt, and no other, off the card."""
    names = [await client.stage_input(guide_png, f"{staged}_guide.png")]
    if head_png is not None:
        names.append(await _stage_head(client, head_png, staged))
    prompt_id = await client.queue_prompt(compose_graph(names, prompt, seed, prefix, size, size, zero_negative=True,
                                                        ref_size=size))
    try:
        entry = await client.wait(prompt_id, poll_seconds=1.0, timeout=timeout, on_poll=on_poll)
    except BaseException:
        await client.withdraw(prompt_id)
        raise
    images = ComfyClient.images_of(entry, "save")
    if not images:
        raise ComfyError("the redraw produced no picture")
    return await client.download_output(images[0], dest)


async def redraw_checked(client: ComfyClient, render: Render, folder: Path, name: str, *, prompt: str, prefix: str,
                         staged: str, head_png: Path | None = None, seeds: tuple[int, ...] = SEEDS,
                         timeout: float | None = None,
                         on_poll: Callable[[float], None] | None = None) -> tuple[np.ndarray | None, list[dict[str, Any]]]:
    """Redraw a render, seed by seed, until one passes check_redraw. Returns that redraw at the guide's size (None when
    no seed passed, so the model keeps its own look there) and one record per try: {seed, seconds, and check_redraw's
    keys}. Writes guide_<name>.png and redraw_<name>_s<seed>.png into folder."""
    size = render.camera.size
    guide_png = folder / f"guide_{name}.png"
    await asyncio.to_thread(face.save_rgb, render.image, guide_png)
    tries: list[dict[str, Any]] = []
    for seed in seeds:
        started = time.monotonic()
        path = await redraw(client, guide_png, folder / f"redraw_{name}_s{seed}.png", prompt=prompt, seed=seed,
                            prefix=f"{prefix}/{name}_s{seed}", staged=f"{staged}_{name}", head_png=head_png, size=size,
                            timeout=timeout, on_poll=on_poll)
        seconds = round(time.monotonic() - started, 1)
        picture = await asyncio.to_thread(face.read_rgb, path, size)
        result = await asyncio.to_thread(check_redraw, render.image, picture, render.mask, render.mm_per_px)
        tries.append({"seed": seed, "seconds": seconds, **result})
        if result["ok"]:
            return picture, tries
    return None, tries


# --- what is kept of a redraw ----------------------------------------------------------------------------------------


def _lab(rgb: np.ndarray) -> np.ndarray:
    import cv2  # noqa: PLC0415

    return cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB).astype(np.float64)


def steel_mask(guide: np.ndarray, metal_render: np.ndarray) -> np.ndarray:
    """Bare steel in a guide: metal, grey and not near black. metal_render is the metallic map seen from the same camera
    (sp.render_colour(render.raster, metallic, bg=0.0)[..., 0])."""
    g = _lab(guide)
    return (metal_render > 0.5) & (np.hypot(g[..., 1], g[..., 2]) < 9.0) & (g[..., 0] > 18.0)


def detail_sigma(cm: float, mm: float) -> float:
    """The blur, in pixels, under which detail up to about cm across survives keep_detail."""
    return cm * 10.0 / mm


def keep_detail(guide: np.ndarray, picture: np.ndarray, sigma: float, steel: np.ndarray | None = None,
                mask: np.ndarray | None = None) -> np.ndarray:
    """The guide's broad tone with the redraw's detail, so a highlight, a shadow or a paler material drawn broadly cannot
    reach the texture. On steel the redraw's broad lightness passes, within STEEL_LIMIT_L of the guide's, so plates read
    as shaped metal. Outside mask the guide is returned."""
    import cv2  # noqa: PLC0415

    def low(x: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(x.astype(np.float32), (0, 0), sigma).astype(np.float64)

    lg, lp = _lab(guide), _lab(picture)
    g_low, p_low = low(lg), low(lp)
    broad = g_low.copy()
    if steel is not None:
        soft = np.clip(low(steel.astype(np.float64)), 0, 1)
        shade = np.clip(p_low[..., 0], g_low[..., 0] - STEEL_LIMIT_L, g_low[..., 0] + STEEL_LIMIT_L)
        broad[..., 0] = g_low[..., 0] * (1 - soft) + shade * soft
    out = cv2.cvtColor((broad + lp - p_low).astype(np.float32), cv2.COLOR_LAB2RGB)
    out = np.clip(out, 0, 1).astype(np.float64)
    return out if mask is None else np.where(mask[..., None], out, guide)


# --- laying the views on the texture ---------------------------------------------------------------------------------


def facing(normals: np.ndarray, up: bool = True) -> np.ndarray:
    """Per texel: 1 where the surface faces up (or down with up=False), 0 where it stands upright."""
    return face.smoothstep(0.30, 0.60, normals[:, 1] if up else -normals[:, 1])


class Laydown:
    """Redrawn views projected straight onto the texture, each from its own camera. A texel takes each view's colour with
    the weight cosine-to-the-camera to the power `power`, so the view that sees it most squarely wins. Views can be added
    one at a time and applied after each, so the next view is rendered from a model that shows the earlier ones.

    atlas is srcproject.Atlas(mesh, texture side): idx (texel numbers), pos and nrm per texel."""

    def __init__(self, atlas: Any, power: float = 8.0, cos_min: float = 0.25, edge_px: int = 2):
        self.atlas, self.power, self.cos_min, self.edge_px = atlas, power, cos_min, edge_px
        self.acc = np.zeros((len(atlas.idx), 3))
        self.wsum = np.zeros(len(atlas.idx))

    def add(self, render: Render, picture: np.ndarray, mask: np.ndarray | None = None,
            soften: Callable[[np.ndarray], np.ndarray] | None = None, power: float | None = None) -> float:
        """Project one view (mask: the pixels that may paint, see cutout). soften, given the view's weight per texel,
        returns a factor per texel that scales it (headbake fades a view out where it stops seeing); power replaces the
        cosine's power for this view. Returns the share of texels it sees."""
        power = self.power if power is None else power
        cam, n = render.camera, render.camera.size
        if picture.shape[:2] != (n, n):
            raise ValueError(f"the picture is {picture.shape[:2]}, its camera draws {n} pixels")
        a = self.atlas
        z = render.raster.z
        inside = face.erode(render.mask if mask is None else mask, self.edge_px)
        flat = picture.reshape(n * n, -1)

        def weigh(s: slice) -> np.ndarray:
            # texel by texel, so the texels are worked by chunks on several threads (srcproject.by_chunks): the same numbers
            pos, nrm = a.pos[s], a.nrm[s]
            p, depth = cam.project(pos)
            xi, yi = np.clip(p[:, 0].astype(int), 0, n - 1), np.clip(p[:, 1].astype(int), 0, n - 1)
            cos = cam.cos_to_camera(nrm, pos)
            tol = 2.5 * (cam.scale / n) / np.maximum(np.abs(cos), 0.15)
            seen = ((p[:, 0] >= 0) & (p[:, 0] < n) & (p[:, 1] >= 0) & (p[:, 1] < n)
                    & (depth <= z[yi, xi] + tol) & (cos > self.cos_min))
            w = np.where(seen & inside[yi, xi], np.clip(cos, 0, 1) ** power, 0.0)
            return np.column_stack([w, p[:, 0], p[:, 1]])

        def lay(s: slice, w: np.ndarray, px: np.ndarray, py: np.ndarray) -> None:
            k = np.flatnonzero(w > 0)
            if len(k):
                idx = k + (s.start or 0)  # each chunk adds to its own texels only
                self.acc[idx] += sp._sample_at(flat, n, n, px[k], py[k]) * w[k, None]
                self.wsum[idx] += w[k]

        def part(s: slice) -> np.ndarray:
            wp = weigh(s)
            lay(s, wp[:, 0], wp[:, 1], wp[:, 2])
            return wp[:, 0]

        def soft_part(s: slice) -> np.ndarray:
            lay(s, w[s], wp[s, 1], wp[s, 2])
            return w[s]

        with sp.chunked():
            if soften is None:
                w = sp.by_chunks(part, len(a.idx))
            else:                               # the whole view's weights first, for soften to read
                wp = sp.by_chunks(weigh, len(a.idx))
                w = wp[:, 0] * soften(wp[:, 0])
                sp.by_chunks(soft_part, len(a.idx))
        return float((w > 0.05).mean())

    def apply(self, base: np.ndarray, region: np.ndarray | None = None,
              full_at: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
        """(texture, cover per texel). region (per texel, 0..1) limits where the views reach; a texel whose summed weight
        is under full_at fades back to base, and one no view sees keeps base."""
        cover = np.clip(self.wsum / full_at, 0, 1)
        if region is not None:
            cover = cover * region
        flat = base.reshape(-1, 3).copy()
        colour = self.acc / np.maximum(self.wsum, 1e-12)[:, None]
        flat[self.atlas.idx] = flat[self.atlas.idx] * (1 - cover[:, None]) + colour * cover[:, None]
        return flat.reshape(base.shape), cover
