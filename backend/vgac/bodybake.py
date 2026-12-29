"""The body texture taken from the built model: materials from redraws of the model, fine detail from the pictures.

On for humanoids unless the clean-up option body_from_model is turned off. It runs after the painter, and leaves the head alone.

    A    the painter's result: the pictures' detail, and their misfits
    1    the builder's own colour, toned towards the front picture region by region (tone_by_region)
    2    six level views of the model redrawn (modelviews), front first, then the three-quarters, then the sides and back
    B    those redraws laid straight on the toned colour: the model's layout, the right material, no ornament
    3    combine: colour at COMBINE_SPLIT_CM and broader from B; finer detail from A where A shows the same material as B
         and reproduces the model's lines, from B elsewhere

The head (headframe.head_region) keeps A. Card work is the six redraws; everything else is processor work, run in a thread.

UNTESTED ON A CARD: the whole step.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import face, facemarks, headframe, heavywork, imaging, modelviews, srcproject as sp

log = logging.getLogger(__name__)

PARAM = "body_from_model"

# --- tone ------------------------------------------------------------------------------------------------------------
GROUPS = 12                     # colour groups of the builder's colour
CELL_M, REACH_M = 0.08, 0.12    # cell size and reach of a cell's move, on a figure of modelviews.FIGURE_HEIGHT_M
MIN_SEEN = 120                  # texels a group or a cell needs from the front picture
MAX_MOVE = 30.0                 # Lab
MAX_MOVE_SURE = 55.0            # where the picture agrees with itself over a whole cell
SURE_SHARE, SURE_WITHIN = 0.55, 12.0    # a cell moves only if this share of its moves lie this close to their middle (Lab)
PRIOR = 0.15                    # weight of the group's overall move against the nearby cells'
STEEL_KEEP = 0.45
TONE_SEED = 11
SEEN_COS = 0.6                  # the front picture's colour counts where it looks this squarely

# --- redraws ---------------------------------------------------------------------------------------------------------
# (name, turn from the face's direction, prompt), in the order drawn; the views of one group are drawn from the same
# texture, the next group from a texture that also shows them.
VIEW_GROUPS = ((("front", 0.0),), (("quarter", 45.0), ("quarter2", -45.0)),
               (("left", 90.0), ("right", -90.0), ("back", 180.0)))
ONE_PICTURE_VIEWS = ("back",)
FRONT_NAMES = ("source", "front", "picture")
FRONT_WITHIN_DEG = 25.0

# --- combine ---------------------------------------------------------------------------------------------------------
COMBINE_SPLIT_CM = 1.5
COMBINE_SIZE = 1536
TRUST_SIZE = 1024               # the trust tests read renders of this size; their pixel constants are for it
COMBINE_COS_MIN = 0.3
COMBINE_VIEWS = [(float(y), 0.0) for y in range(0, 360, 30)] + [(45.0, 35.0), (-45.0, 35.0), (135.0, 35.0), (-135.0, 35.0),
                                                              (0.0, -30.0), (180.0, -30.0)]
LO, HI, WIN, REACH = 2.5, 10.0, 12.0, 12.0      # pixels at TRUST_SIZE: about 0.5, 1.9, 2.2 and 2.2 cm
U0, U1 = 0.55, 0.85             # share of B's structure A fails to reproduce: trust starts to fall, is gone
MAT_PX, MAT0, MAT1 = 8.0, 14.0, 24.0    # colours compared at about 1.5 cm; Lab difference where trust falls, is gone
MAT_L = 0.4                     # lightness counts less than colour, so a drawn highlight is not another material


def _lab(rgb: np.ndarray) -> np.ndarray:
    import cv2  # noqa: PLC0415

    return cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB).astype(np.float64)


def _rgb(lab: np.ndarray) -> np.ndarray:
    import cv2  # noqa: PLC0415

    return np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1).astype(np.float64)


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    import cv2  # noqa: PLC0415

    return cv2.GaussianBlur(x.astype(np.float32), (0, 0), sigma).astype(np.float64)


# --- 1: tone ---------------------------------------------------------------------------------------------------------


def wanted(params: dict[str, Any], category: str) -> bool:
    """Whether a clean-up runs this step: a humanoid, unless the option is turned off (a clean-up with no settings runs it)."""
    return category == "humanoid" and params.get(PARAM) is not False


def guard(centre: np.ndarray, move: np.ndarray, cap: float = MAX_MOVE) -> np.ndarray:
    """A coloured group keeps its hue and strength unless the move makes it stronger in the same hue; every move is capped."""
    c0 = math.hypot(centre[1], centre[2])
    c1 = np.hypot(centre[1] + move[..., 1], centre[2] + move[..., 2])
    turn = np.abs(np.angle(np.exp(1j * (np.arctan2(centre[2] + move[..., 2], centre[1] + move[..., 1])
                                        - math.atan2(centre[2], centre[1])))))
    weak = (c0 > 8.0) & ((c1 < c0) | (turn > math.radians(40)))
    out = move.copy()
    out[weak] = np.stack([np.clip(move[weak][:, 0], -12, 12), np.zeros(weak.sum()), np.zeros(weak.sum())], 1)
    size = np.linalg.norm(out, axis=-1, keepdims=True)
    return out * np.minimum(1.0, cap / np.maximum(size, 1e-6))


def _spread(pos: np.ndarray, cells: np.ndarray, vals: np.ndarray, wts: np.ndarray, reach: float, prior: np.ndarray,
            chunk: int = 40000) -> np.ndarray:
    """For each point the reach-weighted mean of the cells' values, mixed with prior."""
    out = np.empty((len(pos), vals.shape[1]))
    for i in range(0, len(pos), chunk):
        d2 = ((pos[i:i + chunk, None, :] - cells[None]) ** 2).sum(-1)
        w = np.exp(-d2 / (2 * reach ** 2)) * wts[None]
        out[i:i + chunk] = (w @ vals + PRIOR * prior[None]) / (w.sum(1, keepdims=True) + PRIOR)
    return out


def tone_by_region(pos: np.ndarray, built_lab: np.ndarray, paint_lab: np.ndarray, seen: np.ndarray,
                   metal: np.ndarray, head: np.ndarray, height: float) -> tuple[np.ndarray, dict[str, Any]]:
    """The builder's colour (built_lab, per texel) moved towards the pictures' paint (paint_lab, read where seen), per
    colour group and per cell of the model, so one colour in two places can move differently. A cell moves only where
    SURE_SHARE of its moves agree within SURE_WITHIN. The head (head, 1 on it) is left alone and bare steel is evened.
    height: the model's height in its own units. Returns (the toned colour per texel, a record)."""
    import cv2  # noqa: PLC0415

    unit = height / modelviews.FIGURE_HEIGHT_M
    cell, reach = CELL_M * unit, REACH_M * unit
    n = len(pos)
    if int(seen.sum()) < max(GROUPS, MIN_SEEN):
        return built_lab, {"applied": False, "why": "the front picture sees too little of the model"}
    cv2.setRNGSeed(TONE_SEED)
    _, _, centres = cv2.kmeans(built_lab[seen].astype(np.float32), GROUPS, None,
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.2), 4, cv2.KMEANS_PP_CENTERS)
    group = np.argmin(np.stack([((built_lab - c) ** 2).sum(-1) for c in centres], 1), 1)
    at = np.floor((pos - pos.min(0)) / cell).astype(np.int64)
    key = at[:, 0] * 1_000_000 + at[:, 1] * 1_000 + at[:, 2]
    move = np.zeros((n, 3))
    moved_cells = 0
    for k in range(GROUPS):
        gk = group == k
        sk = gk & seen
        if sk.sum() < MIN_SEEN:
            continue
        diff, p = paint_lab[sk] - built_lab[sk], pos[sk]
        overall = guard(centres[k], np.median(diff, 0)[None])[0]
        keys, inv, cnt = np.unique(key[sk], return_inverse=True, return_counts=True)
        vals, cents, wts = [], [], []
        for j in np.nonzero(cnt >= MIN_SEEN)[0]:
            s = inv == j
            med = np.median(diff[s], 0)
            if (np.linalg.norm(diff[s] - med, axis=1) < SURE_WITHIN).mean() < SURE_SHARE:
                continue    # the picture shows several things over this cell: no local move from it
            vals.append(med)
            cents.append(p[s].mean(0))
            wts.append(math.sqrt(cnt[j]))
        if vals:
            moved_cells += len(vals)
            vals_ = guard(centres[k], np.array(vals), MAX_MOVE_SURE)
            move[gk] = _spread(pos[gk], np.array(cents), vals_, np.array(wts), reach, overall)
        else:
            move[gk] = overall
    move *= (1.0 - head)[:, None]
    out = built_lab + move
    steel = (metal > 0.5) & (np.hypot(built_lab[:, 1], built_lab[:, 2]) < 7.0) & (built_lab[:, 0] > 18.0) & (head < 0.01)
    if steel.sum() > 1000:
        _, inv, cnt = np.unique(key[steel], return_inverse=True, return_counts=True)
        light = out[steel, 0]
        med = np.array([np.median(light[inv == j]) for j in range(len(cnt))])
        cen = np.array([pos[steel][inv == j].mean(0) for j in range(len(cnt))])
        field = _spread(pos[steel], cen, med[:, None], np.sqrt(cnt), reach * 0.8, np.array([np.median(light)]))[:, 0]
        out[steel, 0] = field + STEEL_KEEP * (light - field)
    return out, {"applied": True, "cells": moved_cells, "steel_texels": int(steel.sum())}


def front_paint(atlas: Any, views: list[Any], images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The colour the front pictures give each texel and whether one sees it squarely: (rgb (n,3), seen (n,))."""
    rgb = np.zeros((len(atlas.idx), 3))
    seen = np.zeros(len(atlas.idx), dtype=bool)
    for name in FRONT_NAMES:
        for v, img in zip(views, images):
            if v.name != name:
                continue
            p = sp.project_view(atlas, v)
            cos = v.cam.cos_to_camera(atlas.nrm, atlas.pos)
            new = (p["w"] > 0.02) & (cos[p["sel"]] > SEEN_COS) & ~seen[p["sel"]]
            sel = p["sel"][new]
            rgb[sel] = sp._sample(img, p["sp"][new, 0], p["sp"][new, 1])
            seen[sel] = True
    return rgb, seen


# --- 2: the redraws --------------------------------------------------------------------------------------------------


def front_camera(mesh: dict[str, np.ndarray], views: list[Any], head_yaw: float) -> face.Camera:
    """The front picture's own camera as the painter placed it, at the redraw's size; else a level camera on the face."""
    for name in FRONT_NAMES:
        for v in views:
            if v.name == name and abs((v.cam.yaw_deg - head_yaw + 180.0) % 360.0 - 180.0) <= FRONT_WITHIN_DEG:
                return dataclasses.replace(v.cam, size=modelviews.SIZE)
    return modelviews.figure_camera(mesh, head_yaw)


def view_cameras(mesh: dict[str, np.ndarray], views: list[Any], head_yaw: float) -> list[list[tuple[str, face.Camera]]]:
    """The six redraw cameras in the order they are drawn, by group."""
    return [[(name, front_camera(mesh, views, head_yaw) if name == "front" else
              modelviews.figure_camera(mesh, head_yaw + turn)) for name, turn in group] for group in VIEW_GROUPS]


def head_frame_of(mesh: dict[str, np.ndarray], views: list[Any]) -> headframe.HeadFrame | None:
    """The head's frame from the eyes of the painter's placed front head picture; None when they are not known."""
    head_v = next((v for v in views if v.name == sp.HEAD_VIEW), None)
    if head_v is None:
        return None
    return headframe.head_frame(sp.eyes_on_mesh(mesh, head_v), head_v.cam.yaw_deg)


@dataclass
class Redraw:
    """A redraw that passed its check, as it is laid: its camera's render, its kept detail and the pixels that may paint."""
    render: modelviews.Render
    picture: np.ndarray
    mask: np.ndarray


def keep(render: modelviews.Render, redrawn: np.ndarray, metal_map: np.ndarray) -> Redraw:
    """A checked redraw, its cut-out's holes filled and its detail up to DETAIL_WIDE_CM kept on the guide's broad tone."""
    steel = modelviews.steel_mask(render.image, sp.render_colour(render.raster, metal_map, bg=0.0)[..., 0])
    img = modelviews.keep_detail(render.image, redrawn, modelviews.detail_sigma(modelviews.DETAIL_WIDE_CM, render.mm_per_px), steel)
    return Redraw(render, img, modelviews.cutout(redrawn, render.mask))


def lay(atlas: Any, base: np.ndarray, redraws: list[Redraw], head: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """B: the redraws laid straight on base, off the head (head: per texel, 1 on it). Returns (texture, cover)."""
    down = modelviews.Laydown(atlas)
    for r in redraws:
        down.add(r.render, r.picture, r.mask)
    return down.apply(base, region=1.0 - head)


# --- 3: combine ------------------------------------------------------------------------------------------------------


def _bands(img: np.ndarray) -> np.ndarray:
    lab = _lab(img)
    c = np.dstack([lab[..., 1], lab[..., 2], 0.5 * lab[..., 0]])
    return _blur(c, LO) - _blur(c, HI)


def distrust(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Where A does not reproduce the structure B has (B follows the model's lines), 0..1 on a render."""
    ca, cb = _bands(a), _bands(b)
    m = mask.astype(np.float64)
    eaa, ebb, eab = _blur((ca ** 2).sum(2) * m, WIN), _blur((cb ** 2).sum(2) * m, WIN), _blur((ca * cb).sum(2) * m, WIN)
    k = np.clip(eab / (eaa + 1e-6), 0, 2)
    rest = cb - k[..., None] * ca
    unexplained = np.clip(_blur((rest ** 2).sum(2) * m, WIN) / (ebb + 1e-6), 0, 1)
    e = ebb[mask]
    strong = face.smoothstep(float(np.percentile(e, 55)), float(np.percentile(e, 85)), ebb)
    return np.clip(_blur(face.smoothstep(U0, U1, unexplained) * strong, REACH) * 2.2, 0, 1) * m


def wrong_material(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Where A shows a different material from the one the model has, 0..1 on a render."""
    la, lb = _blur(_lab(a), MAT_PX), _blur(_lab(b), MAT_PX)
    diff = np.sqrt((la[..., 1] - lb[..., 1]) ** 2 + (la[..., 2] - lb[..., 2]) ** 2 + (MAT_L * (la[..., 0] - lb[..., 0])) ** 2)
    return np.clip(_blur(face.smoothstep(MAT0, MAT1, diff), 4.0) * 1.5, 0, 1) * mask


def split_combine(a: np.ndarray, b: np.ndarray, trust: np.ndarray, sigma: float) -> np.ndarray:
    """One render: colour broader than sigma pixels from b, finer detail from a where trust is 1 and from b where it is 0."""
    la, lb = _lab(a), _lab(b)
    low_a, low_b = _blur(la, sigma), _blur(lb, sigma)
    t = trust[..., None]
    return _rgb(low_b + t * (la - low_a) + (1 - t) * (lb - low_b))


def combine(mesh: dict[str, np.ndarray], atlas: Any, a: np.ndarray, b: np.ndarray,
            head: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Materials from b, detail from a where a can be trusted, seen from COMBINE_VIEWS and laid straight on b; the head
    keeps a. a and b are textures of the same size, head per texel (1 on it)."""
    centre, scale = sp.model_frame(mesh)
    down = modelviews.Laydown(atlas, cos_min=COMBINE_COS_MIN, edge_px=3)
    trusted = np.zeros(len(atlas.idx))
    seen = np.zeros(len(atlas.idx))
    for yaw, tilt in COMBINE_VIEWS:
        r1 = sp.Raster(mesh, sp._camera(centre, yaw, scale, TRUST_SIZE, tilt=tilt))
        a1, b1 = sp.render_colour(r1, a, bg=modelviews.GREY), sp.render_colour(r1, b, bg=modelviews.GREY)
        trust1 = (1 - distrust(a1, b1, r1.mask)) * (1 - wrong_material(a1, b1, r1.mask))
        cam = sp._camera(centre, yaw, scale, COMBINE_SIZE, tilt=tilt)
        ras = sp.Raster(mesh, cam)
        trust = np.asarray(Image.fromarray(trust1.astype(np.float32), "F").resize((COMBINE_SIZE, COMBINE_SIZE), Image.BILINEAR),
                           dtype=np.float64)
        ra, rb = sp.render_colour(ras, a, bg=modelviews.GREY), sp.render_colour(ras, b, bg=modelviews.GREY)
        mm = modelviews.mm_per_px(cam, mesh)
        img = split_combine(ra, rb, trust, modelviews.detail_sigma(COMBINE_SPLIT_CM, mm))
        view = modelviews.Render(cam, ras, ra, mm)
        before = down.wsum.copy()
        down.add(view, img)
        w = down.wsum - before
        p, _ = cam.project(atlas.pos)
        trusted += sp._sample(np.dstack([trust] * 3), p[:, 0], p[:, 1])[:, 0] * w
        seen += w
    out, cover = down.apply(b)
    flat = out.reshape(-1, 3).copy()
    flat[atlas.idx] = flat[atlas.idx] * (1 - head[:, None]) + a.reshape(-1, 3)[atlas.idx] * head[:, None]
    share = trusted / np.maximum(seen, 1e-6)
    return flat.reshape(out.shape), {"covered": round(float((cover > 0.5).mean()), 4),
                                     "picture_detail_share": round(float((share > 0.5).mean()), 4)}


def _head_of(frame: headframe.HeadFrame, atlas: Any) -> np.ndarray:
    return headframe.head_region(frame, atlas.pos)


# --- the step --------------------------------------------------------------------------------------------------------


@dataclass
class Body:
    """What the step made, kept to lay it again when the texture is laid out anew (again)."""
    redraws: list[Redraw]
    frame: headframe.HeadFrame


def _skip(sc: Any, why: str, **more: Any) -> None:
    sc.set_metrics(**{PARAM: {"applied": False, "why": why, **more}})


async def run(sc: Any, glb: Path, current: dict[str, Path], built: dict[str, Path], kept: dict[str, Any],
              head_yaw: float) -> dict[str, Path]:
    """The step inside the clean-up. current: the maps after the painter (A in current["base_color"]); built: the maps as
    they were before it (the builder's own colour, on the same layout); kept: the painter's fitted views. Returns the
    maps, with the base colour replaced when it applies, and keeps what it needs to lay it again in kept["body"].
    Never fails the clean-up; a stop still stops it."""
    from .jobs import JobCancelled  # noqa: PLC0415

    try:
        return await _run(sc, glb, current, built, kept, head_yaw)
    except (JobCancelled, asyncio.CancelledError):
        raise
    except Exception as e:  # noqa: BLE001  (the colour stays the painter's)
        log.exception("the body from the model failed")
        _skip(sc, f"failed: {str(e)[:200]}")
        return current


async def _run(sc: Any, glb: Path, current: dict[str, Path], built: dict[str, Path], kept: dict[str, Any],
               head_yaw: float) -> dict[str, Path]:
    from .stages import face_detail  # noqa: PLC0415

    started = time.monotonic()
    a_path, built_path, metal_path = current.get("base_color"), built.get("base_color"), current.get("metallic")
    cutout = sp.pass_picture(sc)
    if not kept.get("views") or a_path is None or built_path is None or cutout is None:
        _skip(sc, "no painted pictures or no colour of the model to work from")
        return current
    out_dir = sc.dir / "bodybake"
    out_dir.mkdir(parents=True, exist_ok=True)

    def prepare() -> dict[str, Any] | str:
        mesh = face.load_mesh(glb)
        if mesh is None:
            return "the model has no texture layout"
        frame = head_frame_of(mesh, kept["views"])
        if frame is None:
            return "the eyes of the front head picture are not known, so the head cannot be told apart"
        a = face.read_rgb(a_path)
        base = face.read_rgb(built_path, a.shape[0])
        metal_map = face.read_rgb(metal_path, a.shape[0]) if metal_path is not None else np.zeros_like(a)
        atlas = sp.Atlas(mesh, a.shape[0])
        head = _head_of(frame, atlas)
        paint, seen = front_paint(atlas, kept["views"], kept["images"])
        built_lab = _lab(base).reshape(-1, 3)[atlas.idx]
        toned_lab, tone = tone_by_region(atlas.pos, built_lab, _lab(paint[None])[0], seen,
                                         metal_map.reshape(-1, 3)[atlas.idx, 0], head, float(np.ptp(mesh["verts"][:, 1])))
        flat = base.reshape(-1, 3).copy()
        flat[atlas.idx] = _rgb(toned_lab[None])[0]
        with Image.open(cutout) as im:
            head_pic = modelviews.head_picture(im)
        head_png = out_dir / "head_picture.png"
        face.save_rgb(head_pic, head_png)
        return {"mesh": mesh, "frame": frame, "a": a, "atlas": atlas, "head": head, "toned": flat.reshape(base.shape),
                "metal": metal_map, "tone": tone, "head_png": head_png,
                "cameras": view_cameras(mesh, kept["views"], head_yaw)}

    sc.progress(None, "Toning the model's colour")
    # The eyes of the head picture are found as the painter found them (its finders are only set while it runs).
    local, card_marks = facemarks.use_local(), None
    try:
        marks_on = face_detail.image_instance(sc)
        if marks_on is not None:
            found_on = sc.client(marks_on)
            card_marks = facemarks.use(getattr(found_on, "base_url", None), getattr(found_on, "input_dir", None))
        s = await heavywork.to_thread(prepare)
    finally:
        facemarks.done(card_marks)
        facemarks.done_local(local)
    if isinstance(s, str):
        _skip(sc, s)
        return current
    mesh, atlas, head = s["mesh"], s["atlas"], s["head"]

    inst, lease = await face_detail.hold_card(sc, "redraw the body", "Redrawing the model: waiting for a free graphics card")
    if inst is None:
        _skip(sc, "no card to draw on")
        return current
    client = sc.client(inst)
    redraws: list[Redraw] = []
    views: dict[str, Any] = {}
    card = 0.0
    try:
        for group in s["cameras"]:
            def renders(group_: list[tuple[str, face.Camera]] = group) -> list[tuple[str, modelviews.Render]]:
                work = lay(atlas, s["toned"], redraws, head)[0]
                return [(name, modelviews.render_view(mesh, work, cam)) for name, cam in group_]

            for name, render in await heavywork.to_thread(renders):
                sc.ctx.check_cancelled()
                sc.progress(None, f"Redrawing the model, {name}")
                two = name not in ONE_PICTURE_VIEWS
                picture, tries = await modelviews.redraw_checked(
                    client, render, out_dir, name, prompt=modelviews.BODY_PROMPT if two else modelviews.BODY_ONE_PROMPT,
                    prefix=sc.prefix("body"), staged=f"vgac_{sc.version.id[:8]}_body",
                    head_png=s["head_png"] if two else None, on_poll=lambda _s: sc.ctx.check_cancelled())
                card += sum(t["seconds"] for t in tries)
                views[name] = {"tries": tries, "used": picture is not None}
                if picture is not None:
                    redraws.append(await heavywork.to_thread(keep, render, picture, s["metal"]))
    finally:
        if lease is not None:
            await lease.end()
    sc.use_model("qwen_edit")
    sc.use_model("qwen_lightning_lora")
    if not redraws:
        _skip(sc, "no redraw passed its check", views=views)
        return current

    sc.progress(None, "Putting the redraws on the model")

    def finish() -> tuple[Path, dict[str, Any]]:
        b, cover = lay(atlas, s["toned"], redraws, head)
        face.save_rgb(b, out_dir / "from_redraws.png")
        face.save_rgb(s["toned"], out_dir / "toned.png")
        tex, info = combine(mesh, atlas, s["a"], b, head)
        path = face.save_rgb(tex, out_dir / "base_color.png")
        return path, {"redraw_share": round(float((cover > 0.5).mean()), 4), **info}

    path, info = await heavywork.to_thread(finish)
    await asyncio.to_thread(imaging.glb_replace_images, glb, base_color=path)
    sc.register("base_color", path)
    kept["body"] = Body(redraws, s["frame"])
    sc.set_metrics(**{PARAM: {"applied": True, "views": views, "tone": s["tone"], **info, "card_seconds": round(card, 1),
                              "seconds": round(time.monotonic() - started, 1)}})
    return {**current, "base_color": path}


async def again(glb: Path, baked: Path, painted: Path, body: Body) -> None:
    """After the texture was laid out anew and the pictures painted onto it: the same redraws laid on the baked body
    (baked) and combined with that paint, written over painted and into the model. Processor work only."""

    def work() -> None:
        mesh = face.load_mesh(glb)
        a = face.read_rgb(painted)
        base = face.read_rgb(baked, a.shape[0])
        atlas = sp.Atlas(mesh, a.shape[0])
        head = _head_of(body.frame, atlas)
        b = lay(atlas, base, body.redraws, head)[0]
        face.save_rgb(combine(mesh, atlas, a, b, head)[0], painted)

    await heavywork.to_thread(work)
    await asyncio.to_thread(imaging.glb_replace_images, glb, base_color=painted)
