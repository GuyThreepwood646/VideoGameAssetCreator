"""The body texture taken from the built model: materials from redraws of the model, fine detail from the pictures.

On for humanoids unless the clean-up option body_from_model is turned off. It runs after the painter, and leaves the head alone.

    A    the painter's result: the pictures' detail, and their misfits
    1    the builder's own colour, toned towards the front picture region by region (tone_by_region)
    2    six level views of the model redrawn (modelviews), front first, then the three-quarters, then the sides and back
    B    those redraws laid straight on the toned colour: the model's layout, the right material, no ornament
    3    combine: colour at COMBINE_SPLIT_CM and broader from B; finer detail from A where A shows the same material as B
         and reproduces the model's lines, from B elsewhere

The head (headframe.head_region) keeps A. Card work is the six redraws; everything else is processor work, run in a thread.

Two cards (_draw_views): the views of one group, and each round of UP_DOWN_ROUNDS, are drawn from the same texture, so
when the queue lends a second card that is idle with nothing waiting (in the app's queue or its engine's own) they are
drawn on both at once, the card borrowed again for each view so a person's job waits at most for one view's redraw
(both its seeds when the first fails the check). What
is kept of each redraw is worked out while the cards draw the next ones; the redraws are laid in the fixed view order,
so the result is the same on one card or two (up to the cards' own noise).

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
from scipy.ndimage import label
from scipy.spatial import cKDTree

from . import face, facemarks, headframe, heavywork, imaging, modelviews, redo, srcproject as sp

log = logging.getLogger(__name__)

PARAM = "body_from_model"
UP_DOWN_PARAM = "body_up_down_views"

# --- tone ------------------------------------------------------------------------------------------------------------
GROUPS = 12                     # colour groups of the builder's colour
# A texel's share in each colour group falls off with how much farther that group's centre is than the nearest one
# (Lab): texels between two groups take a blend of both moves, not all of one, which speckled trims and seams (PL-435)
GROUP_SOFT = 6.0
GROUP_SHARE_MIN = 0.01          # smaller shares are dropped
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
UP_DOWN_TILT_DEG = 50.0
UP_DOWN_VIEWS = (
    ("above_front", 0.0, UP_DOWN_TILT_DEG, True),
    ("above_back", 180.0, UP_DOWN_TILT_DEG, True),
    ("below_front", 0.0, -UP_DOWN_TILT_DEG, False),
    ("below_back", 180.0, -UP_DOWN_TILT_DEG, False),
)
# Drawn in two rounds of two, each from the texture with the rounds before it laid on: the two views of a round look at
# opposite sides of the figure (front from above with back from below), so neither would have shown the other's paint.
UP_DOWN_ROUNDS = (("above_front", "below_back"), ("above_back", "below_front"))
LENT_STEP = "redraw the body"   # the second card's step name, shown in the card's queue
UP_DOWN_POWER = 4.0
UP_DOWN_COS_MIN = 0.35
UP_DOWN_EDGE_PX = 2
UP_DOWN_FULL_AT = 0.05

# --- combine ---------------------------------------------------------------------------------------------------------
COMBINE_SPLIT_CM = 1.5
COMBINE_SIZE = 1536
TRUST_SIZE = 1024               # the trust tests read renders of this size; their pixel constants are for it
COMBINE_COS_MIN = 0.3
VIEWS_AHEAD = 3                 # combine's views rendered and tested ahead on threads (each holds a few renders)
COMBINE_VIEWS = [(float(y), 0.0) for y in range(0, 360, 30)] + [(45.0, 35.0), (-45.0, 35.0), (135.0, 35.0), (-135.0, 35.0),
                                                              (0.0, -30.0), (180.0, -30.0)]
LO, HI, WIN, REACH = 2.5, 10.0, 12.0, 12.0      # pixels at TRUST_SIZE: about 0.5, 1.9, 2.2 and 2.2 cm
U0, U1 = 0.55, 0.85             # share of B's structure A fails to reproduce: trust starts to fall, is gone
MAT_PX, MAT0, MAT1 = 8.0, 14.0, 24.0    # colours compared at about 1.5 cm; Lab difference where trust falls, is gone
MAT_L = 0.4                     # lightness counts less than colour, so a drawn highlight is not another material
VIEW_HIT_COS = 0.4              # minimum view-facing cosine for multi-view counts
DARK_L0, DARK_L1 = 24.0, 34.0   # A lightness where dark-cloth hold is full, gone
DARK_C0, DARK_C1 = 15.0, 24.0   # A chroma where dark-cloth hold is full, gone
DARK_BL0, DARK_BL1 = 42.0, 52.0 # B lightness cap so dark bleeds do not pull bright cloth or metal
DARK_KEEP = 0.92                # broad colour share held to A on trusted dark cloth
REGION_CELL_M = 0.02            # 3D voxel size on a modelviews.FIGURE_HEIGHT_M figure
REGION_MIN_SHARE = 0.015        # minimum share of off-head body texels for a whole-region override
REGION_MIN_SPAN_M = 0.08        # minimum middle 3D extent on a FIGURE_HEIGHT_M figure (rules out narrow strips)
REGION_SPREAD_MAX = 14.0        # maximum internal Lab spread of A inside an overridden region
REGION_VIEW_AGREE = 14.0        # maximum Lab distance of any view's median A colour from the region mean
REGION_VIEW_DEG = 25.0          # minimum angular spread across agreeing views
REGION_SIM0, REGION_SIM1 = 16.0, 26.0   # A Lab distance where region growth stays full, fades
REGION_GROW_MAX = 24.0          # A Lab distance limit for 3D connected growth from the seed component
REGION_REACH_M = 0.025          # 3D feather reach outside the grown region on a FIGURE_HEIGHT_M figure


def _lab(rgb: np.ndarray) -> np.ndarray:
    import cv2  # noqa: PLC0415

    return cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB).astype(np.float64)


def _rgb(lab: np.ndarray) -> np.ndarray:
    import cv2  # noqa: PLC0415

    return np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1).astype(np.float64)


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    import cv2  # noqa: PLC0415

    return cv2.GaussianBlur(x.astype(np.float32), (0, 0), sigma).astype(np.float64)


def _lab_texels(tex: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract valid atlas texels from `tex` and convert only those texels to Lab."""
    rgb = tex.reshape(-1, 3)[idx]
    lab = _lab(rgb[None])[0] if len(idx) else np.empty((0, 3), dtype=np.float64)
    return rgb, lab


def _render_scalar(ras: sp.Raster, tex: np.ndarray) -> np.ndarray:
    """Render a 1-channel (H, W) texture onto `ras` with background 0.0."""
    img = np.zeros(ras.mask.shape, dtype=np.float64)
    if np.any(ras.mask):
        uv = ras.uv[ras.mask] * tex.shape[0]
        img[ras.mask] = sp._sample(tex, uv[:, 0], uv[:, 1])[:, 0]
    return img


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
    """For each point the reach-weighted mean of the cells' values, mixed with prior. The chunks of points are worked on
    srcproject's shared threads, each with the arithmetic of one chunk (the same numbers as one at a time)."""
    out = np.empty((len(pos), vals.shape[1]))
    k = 2 * reach ** 2

    def one(i: int) -> None:
        p = pos[i:i + chunk]
        w = (p[:, None, 0] - cells[None, :, 0]) ** 2   # the squared distance summed axis by axis: the bytes of .sum(-1)
        w += (p[:, None, 1] - cells[None, :, 1]) ** 2
        w += (p[:, None, 2] - cells[None, :, 2]) ** 2
        np.negative(w, out=w)
        w /= k
        np.exp(w, out=w)
        w *= wts[None]
        out[i:i + chunk] = (w @ vals + PRIOR * prior[None]) / (w.sum(1, keepdims=True) + PRIOR)

    with sp.chunked():
        sp.each_leaf(one, range(0, len(pos), chunk), 0)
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
    # float32 and in place: a 4096 atlas has about 10 million texels
    share = np.empty((n, GROUPS), np.float32)
    lab32 = built_lab.astype(np.float32)
    for k, c in enumerate(centres):
        share[:, k] = np.sqrt(((lab32 - c) ** 2).sum(-1))
    del lab32
    group = np.argmin(share, 1)
    share -= share.min(1, keepdims=True)
    share /= GROUP_SOFT
    np.square(share, out=share)
    np.negative(share, out=share)
    np.exp(share, out=share)
    share[share < GROUP_SHARE_MIN] = 0.0
    share[:, np.bincount(group, minlength=GROUPS) == 0] = 0.0   # a repeated centre that no texel is nearest to
    # a group skipped below (too little of it seen) keeps its share with no move, so its texels stay nearly unmoved
    share /= share.sum(1, keepdims=True)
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
        # the move is read from the group's own texels and given to every texel with a share in the group
        on = share[:, k] > 0
        if vals:
            moved_cells += len(vals)
            vals_ = guard(centres[k], np.array(vals), MAX_MOVE_SURE)
            move[on] += share[on, k, None] * _spread(pos[on], np.array(cents), vals_, np.array(wts), reach, overall)
        else:
            move[on] += share[on, k, None] * overall
    move *= (1.0 - head)[:, None]
    out = built_lab + move
    steel = (metal > 0.5) & (np.hypot(built_lab[:, 1], built_lab[:, 2]) < 7.0) & (built_lab[:, 0] > 18.0) & (head < 0.01)
    if steel.sum() > 1000:
        _, inv, cnt = np.unique(key[steel], return_inverse=True, return_counts=True)
        light = out[steel, 0]
        # each cell's texels in their own order (a stable sort), so the medians and means are those of light[inv == j]
        order = np.argsort(inv, kind="stable")
        ends = np.cumsum(cnt)[:-1]
        by_light, by_pos = np.split(light[order], ends), np.split(pos[steel][order], ends)
        med = np.array([np.median(x) for x in by_light])
        cen = np.array([np.ascontiguousarray(x).mean(0) for x in by_pos])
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


def front_camera(mesh: dict[str, np.ndarray], views: list[Any], head_yaw: float,
                 size: int = modelviews.SIZE) -> face.Camera:
    """The front picture's own camera as the painter placed it, at the redraw's size; else a level camera on the face."""
    for name in FRONT_NAMES:
        for v in views:
            if v.name == name and abs((v.cam.yaw_deg - head_yaw + 180.0) % 360.0 - 180.0) <= FRONT_WITHIN_DEG:
                return dataclasses.replace(v.cam, size=size)
    return modelviews.figure_camera(mesh, head_yaw, size=size)


def up_down_wanted(sc: Any) -> bool:
    """Whether views from above and below run inside body_from_model (on unless body_up_down_views is False)."""
    v = getattr(sc, "version", None)
    if v is None:
        return True
    if hasattr(v, "stage"):
        params = redo.used(v)
    else:
        params = {**(getattr(v, "params", None) or {}), **(getattr(v, "resolved", None) or {})}
    return params.get(UP_DOWN_PARAM) is not False


def view_cameras(mesh: dict[str, np.ndarray], views: list[Any], head_yaw: float,
                 size: int = modelviews.SIZE) -> list[list[tuple[str, face.Camera]]]:
    """The six redraw cameras in the order they are drawn, by group."""
    return [[(name, front_camera(mesh, views, head_yaw, size) if name == "front" else
              modelviews.figure_camera(mesh, head_yaw + turn, size=size)) for name, turn in group] for group in VIEW_GROUPS]


def up_down_cameras(mesh: dict[str, np.ndarray], head_yaw: float,
                    size: int = modelviews.SIZE) -> list[tuple[str, face.Camera, bool]]:
    """The four 50-degree tilted cameras (above-front, above-back, below-front, below-back) with is_up flag."""
    return [(name, modelviews.figure_camera(mesh, head_yaw + turn, tilt=tilt, size=size), is_up)
            for name, turn, tilt, is_up in UP_DOWN_VIEWS]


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


def keep(render: modelviews.Render, redrawn: np.ndarray, metal_map: np.ndarray,
         detail_cm: float = modelviews.DETAIL_WIDE_CM) -> Redraw:
    """A checked redraw, its cut-out's holes filled and its detail up to detail_cm kept on the guide's broad tone."""
    steel = modelviews.steel_mask(render.image, sp.render_colour(render.raster, metal_map, bg=0.0)[..., 0])
    img = modelviews.keep_detail(render.image, redrawn, modelviews.detail_sigma(detail_cm, render.mm_per_px), steel)
    return Redraw(render, img, modelviews.cutout(redrawn, render.mask))


def _edge_px(at_base: int, redraws: list[Redraw]) -> int:
    """Laydown's edge margin at the redraws' own size."""
    return modelviews.px(at_base, redraws[0].render.camera.size) if redraws else at_base


def lay(atlas: Any, base: np.ndarray, redraws: list[Redraw], head: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """B: the redraws laid straight on base, off the head (head: per texel, 1 on it). Returns (texture, cover)."""
    down = modelviews.Laydown(atlas, edge_px=_edge_px(2, redraws))
    for r in redraws:
        down.add(r.render, r.picture, r.mask)
    return down.apply(base, region=1.0 - head)


def lay_up_down(atlas: Any, base: np.ndarray, up_redraws: list[Redraw], down_redraws: list[Redraw],
                head: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lay above views onto up-facing off-head texels and below views onto down-facing off-head texels."""
    work = base
    off_head = 1.0 - head
    covs: list[np.ndarray] = []
    for views_side, is_up in ((up_redraws, True), (down_redraws, False)):
        if views_side:
            down = modelviews.Laydown(atlas, power=UP_DOWN_POWER, cos_min=UP_DOWN_COS_MIN,
                                      edge_px=_edge_px(UP_DOWN_EDGE_PX, views_side))
            for r in views_side:
                down.add(r.render, r.picture, r.mask)
            work, cov = down.apply(work, region=modelviews.facing(atlas.nrm, up=is_up) * off_head, full_at=UP_DOWN_FULL_AT)
        else:
            cov = np.zeros(len(atlas.idx))
        covs.append(cov)
    return work, covs[0], covs[1]


def _covered_share(cov: np.ndarray, region_mask: np.ndarray) -> float:
    return round(float((cov[region_mask] > 0.5).mean()), 4) if int(region_mask.sum()) else 0.0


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


def _ahead(fn: Any, items: list[Any], n: int = VIEWS_AHEAD) -> Any:
    """fn(x) for each of items, in order, with up to n of them made ahead on threads (inside srcproject.chunked). The views'
    renders and image tests are independent; what each adds to the texture is still added one view at a time, in order.
    Not for a caller on srcproject's pool: these threads spread their lookups onto that pool."""
    from collections import deque  # noqa: PLC0415
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
    from itertools import islice  # noqa: PLC0415

    with ThreadPoolExecutor(max_workers=n) as pool:
        work = sp.chunked()(fn)
        todo = iter(items)
        running = deque(pool.submit(work, x) for x in islice(todo, n))
        try:
            while running:
                got = running.popleft().result()
                for x in islice(todo, 1):
                    running.append(pool.submit(work, x))
                yield got
                del got
        finally:
            for f in running:
                f.cancel()


def _gather_trust(mesh: dict[str, np.ndarray], atlas: Any, a: np.ndarray, b: np.ndarray,
                  centre: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]], list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    """Per-view fit and material evidence at TRUST_SIZE, projected onto atlas texels."""
    n_tex = len(atlas.idx)
    sz = TRUST_SIZE
    dis_sum = np.zeros(n_tex)
    wmat_sum = np.zeros(n_tex)
    w_sum = np.zeros(n_tex)
    view_hits = np.zeros(n_tex, dtype=np.int32)
    view_samples: list[tuple[np.ndarray, np.ndarray]] = []
    view_dirs: list[np.ndarray] = []
    trust_maps: list[tuple[np.ndarray, np.ndarray]] = []
    def look(view: tuple[float, float]) -> tuple[face.Camera, sp.Raster, np.ndarray, np.ndarray, np.ndarray]:
        cam1 = sp._camera(centre, view[0], scale, sz, tilt=view[1])
        r1 = sp.Raster(mesh, cam1, with_cos=False)  # only its mask, depth and texture places are read
        a1, b1 = sp.render_colour(r1, a, bg=modelviews.GREY), sp.render_colour(r1, b, bg=modelviews.GREY)
        return cam1, r1, a1, distrust(a1, b1, r1.mask), wrong_material(a1, b1, r1.mask)

    for cam1, r1, a1, dis1, wmat1 in _ahead(look, COMBINE_VIEWS):
        trust_maps.append((np.round(np.clip(dis1, 0, 1) * 255).astype(np.uint8),
                           np.round(np.clip(wmat1, 0, 1) * 255).astype(np.uint8)))
        inside = face.erode(r1.mask, 2)
        dw = np.stack([dis1, wmat1], axis=-1).reshape(sz * sz, 2)

        def part(s: slice, cam1: face.Camera = cam1, r1: sp.Raster = r1, a1: np.ndarray = a1, inside: np.ndarray = inside,
                 dw: np.ndarray = dw) -> np.ndarray:
            # texel by texel, so the texels are worked by chunks on several threads (srcproject.by_chunks): the same
            # numbers. Returns per texel: hit, then its colour in a1 (0 where not hit).
            pos = atlas.pos[s]
            p, depth = cam1.project(pos)
            xi = np.clip(p[:, 0].astype(int), 0, sz - 1)
            yi = np.clip(p[:, 1].astype(int), 0, sz - 1)
            cos = cam1.cos_to_camera(atlas.nrm[s], pos)
            tol = 2.5 * (cam1.scale / sz) / np.maximum(np.abs(cos), 0.15)
            seen1 = ((p[:, 0] >= 0) & (p[:, 0] < sz) & (p[:, 1] >= 0) & (p[:, 1] < sz)
                     & (depth <= r1.z[yi, xi] + tol) & (cos > COMBINE_COS_MIN))
            vis = seen1 & inside[yi, xi]
            w1 = np.where(vis, np.clip(cos, 0, 1) ** 8.0, 0.0)
            nz = np.flatnonzero(w1 > 0)
            if len(nz):
                w_nz = w1[nz]
                samp = sp._sample_at(dw, sz, sz, p[nz, 0], p[nz, 1])
                at = nz + (s.start or 0)  # each chunk adds to its own texels only
                dis_sum[at] += samp[:, 0] * w_nz
                wmat_sum[at] += samp[:, 1] * w_nz
                w_sum[at] += w_nz
            hit = vis & (cos > VIEW_HIT_COS)
            out = np.zeros((len(hit), 4), dtype=np.int16)
            out[:, 0] = hit
            out[hit, 1:] = np.round(np.clip(a1[yi[hit], xi[hit]], 0, 1) * 255).astype(np.uint8)
            return out

        with sp.chunked():
            got = sp.by_chunks(part, n_tex)
        hit = got[:, 0].astype(bool)
        view_hits += hit.astype(np.int32)
        view_samples.append((hit, got[hit, 1:].astype(np.uint8)))
        del got
        view_dirs.append(cam1.basis[2])
    dis_tex = dis_sum / np.maximum(w_sum, 1e-6)
    wmat_tex = wmat_sum / np.maximum(w_sum, 1e-6)
    return dis_tex, wmat_tex, w_sum, view_hits, view_samples, view_dirs, trust_maps


def _dark_cloth_hold(la_tex: np.ndarray, lb_tex: np.ndarray, dis_tex: np.ndarray, wmat_tex: np.ndarray,
                     off: np.ndarray, view_hits: np.ndarray) -> np.ndarray:
    """Hold weight (0..DARK_KEEP) keeping trusted dark cloth close to A's broad colour so B's redraw drift and
    adjacent boundary haze do not shift neutral darks toward navy or pale tones."""
    ca_tex = np.hypot(la_tex[:, 1], la_tex[:, 2])
    dark_a = (1.0 - face.smoothstep(DARK_L0, DARK_L1, la_tex[:, 0])) * (1.0 - face.smoothstep(DARK_C0, DARK_C1, ca_tex))
    not_bright_b = 1.0 - face.smoothstep(DARK_BL0, DARK_BL1, lb_tex[:, 0])
    trusted_line = 1.0 - face.smoothstep(0.15, 0.45, dis_tex)
    same_mat = 1.0 - face.smoothstep(0.35, 0.65, wmat_tex)
    multi = 1.0 if len(COMBINE_VIEWS) < 2 else (view_hits >= 2).astype(np.float64)
    return DARK_KEEP * dark_a * not_bright_b * trusted_line * same_mat * multi * off


def _agreeing_views(in_r: np.ndarray, cnt: int, view_samples: list[tuple[np.ndarray, np.ndarray]],
                    view_dirs: list[np.ndarray]) -> bool:
    """Whether at least two separated camera directions see this component with consistent median Lab colour in A."""
    min_px = max(30, int(0.05 * cnt))
    v_meds, v_dirs = [], []
    for (hit, rgb_u8), vdir in zip(view_samples, view_dirs):
        sel = in_r[hit]
        if int(sel.sum()) < min_px:
            continue
        rgb = rgb_u8[sel].astype(np.float64) / 255.0
        v_meds.append(np.median(_lab(rgb[None])[0], axis=0))
        v_dirs.append(vdir)
    if len(v_meds) < 2:
        return False
    cos_sep = math.cos(math.radians(REGION_VIEW_DEG))
    separated = any(float(np.dot(v_dirs[i], v_dirs[j])) < cos_sep
                    for i in range(len(v_dirs)) for j in range(i + 1, len(v_dirs)))
    if not separated:
        return False
    v_mean = np.mean(v_meds, axis=0)
    return max(float(np.linalg.norm(vm - v_mean)) for vm in v_meds) <= REGION_VIEW_AGREE


def _region_override(mesh: dict[str, np.ndarray], atlas: Any, la_tex: np.ndarray, dis_tex: np.ndarray,
                     wmat_tex: np.ndarray, w_sum: np.ndarray, view_hits: np.ndarray,
                     view_samples: list[tuple[np.ndarray, np.ndarray]], view_dirs: list[np.ndarray],
                     off: np.ndarray) -> np.ndarray:
    """Smooth override weight (0..1) where A passes the lines test over a whole connected 3D region and multiple
    views consistently agree on a different material from B. Narrow strips and mixed misfits stay 0."""
    n_tex = len(atlas.idx)
    region_hold = np.zeros(n_tex)
    if len(COMBINE_VIEWS) < 2 or not n_tex:
        return region_hold
    min_texels = max(100, int(REGION_MIN_SHARE * max(int(off.sum()), 1)))
    seed_mask = off & (w_sum > 0.05) & (view_hits >= 2) & (dis_tex < 0.25) & (wmat_tex > 0.35)
    if int(seed_mask.sum()) < min_texels:
        return region_hold
    unit = max(float(np.ptp(mesh["verts"][:, 1])), 1e-3) / modelviews.FIGURE_HEIGHT_M
    vox = max(REGION_CELL_M * unit, 2.0 * float(getattr(atlas, "pitch_m", 0.0)))
    cell = np.floor((atlas.pos - atlas.pos.min(0)) / vox).astype(np.int64)
    grid = np.zeros(cell.max(0) + 1, dtype=bool)
    grid[tuple(cell[seed_mask].T)] = True
    lbl, _ = label(grid, structure=np.ones((3, 3, 3)))
    comp = lbl[tuple(cell[seed_mask].T)]
    idx_s = np.flatnonzero(seed_mask)
    order = np.argsort(comp)
    uniq, starts, counts = np.unique(comp[order], return_index=True, return_counts=True)
    for c, st, cnt in zip(uniq, starts, counts):
        if c == 0 or cnt < min_texels:
            continue
        r = idx_s[order[st:st + cnt]]
        if np.sort(np.ptp(atlas.pos[r], axis=0))[1] / unit < REGION_MIN_SPAN_M:
            continue
        if float(np.median(dis_tex[r])) > 0.20:
            continue
        med_a = np.median(la_tex[r], axis=0)
        if float(np.median(np.linalg.norm(la_tex[r] - med_a, axis=1))) > REGION_SPREAD_MAX:
            continue
        in_r = np.zeros(n_tex, dtype=bool)
        in_r[r] = True
        if not _agreeing_views(in_r, int(cnt), view_samples, view_dirs):
            continue
        # Grow across 3D-connected texels sharing A's colour, then feather smoothly to avoid mottling.
        da_reg = np.linalg.norm(la_tex - med_a, axis=1)
        trusted_reg = 1.0 - face.smoothstep(0.45, 0.75, dis_tex)
        sim_a = (1.0 - face.smoothstep(REGION_SIM0, REGION_SIM1, da_reg)) * trusted_reg * off
        grow_mask = ((da_reg <= REGION_GROW_MAX) & (dis_tex < 0.60) & off) | in_r
        g_grid = np.zeros(cell.max(0) + 1, dtype=bool)
        g_grid[tuple(cell[grow_mask].T)] = True
        s_grid = np.zeros(cell.max(0) + 1, dtype=bool)
        s_grid[tuple(cell[r].T)] = True
        g_lbl, _ = label(g_grid, structure=np.ones((3, 3, 3)))
        seed_labels = np.unique(g_lbl[s_grid])
        seed_labels = seed_labels[seed_labels > 0]
        in_grown = np.isin(g_lbl[tuple(cell.T)], seed_labels) & grow_mask
        region_hold[in_grown] = np.maximum(region_hold[in_grown], trusted_reg[in_grown])
        core_pts = atlas.pos[in_grown]
        cand_mask = off & ~in_grown & (sim_a > 0.01)
        if int(cand_mask.sum()) and len(core_pts):
            dist_m, _ = cKDTree(core_pts).query(atlas.pos[cand_mask])
            reach = max(REGION_REACH_M * unit, 2.0 * float(getattr(atlas, "pitch_m", 0.0)))
            spatial = 1.0 - face.smoothstep(0.0, reach, dist_m)
            region_hold[cand_mask] = np.maximum(region_hold[cand_mask], spatial * sim_a[cand_mask])
    return region_hold


def combine(mesh: dict[str, np.ndarray], atlas: Any, a: np.ndarray, b: np.ndarray,
            head: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Materials from b, detail from a where a can be trusted, seen from COMBINE_VIEWS and laid straight on b; the head
    keeps a. Trusted dark cloth and unanimous multi-view regions where a passes the lines test hold broad colour to a.
    a and b are textures of the same size, head per texel (1 on it)."""
    centre, scale = sp.model_frame(mesh)
    dis_tex, wmat_tex, w_sum, view_hits, view_samples, view_dirs, trust_maps = _gather_trust(mesh, atlas, a, b, centre, scale)
    a_tex, la_tex = _lab_texels(a, atlas.idx)
    _, lb_tex = _lab_texels(b, atlas.idx)
    off = head < 0.5
    dark_hold = _dark_cloth_hold(la_tex, lb_tex, dis_tex, wmat_tex, off, view_hits)
    region_hold = _region_override(mesh, atlas, la_tex, dis_tex, wmat_tex, w_sum, view_hits, view_samples, view_dirs, off)
    hold_tex = np.clip(np.maximum(dark_hold, region_hold), 0.0, 1.0)
    if np.any(getattr(atlas, "is_gut", False)):
        hold_tex[atlas.is_gut] = hold_tex[atlas.src[atlas.is_gut]]
        region_hold[atlas.is_gut] = region_hold[atlas.src[atlas.is_gut]]
    b_held = b
    if np.any(hold_tex > 1e-4):
        b_held_lab = lb_tex * (1.0 - hold_tex[:, None]) + la_tex * hold_tex[:, None]
        flat_b = b.reshape(-1, 3).copy()
        flat_b[atlas.idx] = _rgb(b_held_lab[None])[0]
        b_held = flat_b.reshape(b.shape)
    has_reg = bool(np.any(region_hold > 1e-4))
    reg_tex = None
    if has_reg:
        reg_tex = np.zeros(b.shape[:2], dtype=np.float64)
        reg_tex.ravel()[atlas.idx] = region_hold

    down = modelviews.Laydown(atlas, cos_min=COMBINE_COS_MIN, edge_px=3)
    trusted = np.zeros(len(atlas.idx))
    seen = np.zeros(len(atlas.idx))
    def look(job: tuple[tuple[float, float], tuple[np.ndarray, np.ndarray]]) -> tuple[face.Camera, np.ndarray, np.ndarray, modelviews.Render]:
        (yaw, tilt), (dis_u8, wmat_u8) = job
        cam = sp._camera(centre, yaw, scale, COMBINE_SIZE, tilt=tilt)
        ras = sp.Raster(mesh, cam, with_cos=False)  # only its mask, depth and texture places are read
        dis1 = dis_u8.astype(np.float32) / 255.0
        wmat1 = wmat_u8.astype(np.float32) / 255.0
        dis_c = np.asarray(Image.fromarray(dis1, "F").resize((COMBINE_SIZE, COMBINE_SIZE), Image.BILINEAR), dtype=np.float64)
        wmat_c = np.asarray(Image.fromarray(wmat1, "F").resize((COMBINE_SIZE, COMBINE_SIZE), Image.BILINEAR), dtype=np.float64)
        ra, rb = sp.render_colour(ras, a, bg=modelviews.GREY), sp.render_colour(ras, b_held, bg=modelviews.GREY)
        if has_reg and reg_tex is not None:
            wmat_c = wmat_c * (1.0 - _render_scalar(ras, reg_tex))
        trust = (1.0 - dis_c) * (1.0 - wmat_c)
        mm = modelviews.mm_per_px(cam, mesh)
        img = split_combine(ra, rb, trust, modelviews.detail_sigma(COMBINE_SPLIT_CM, mm))
        return cam, trust, img, modelviews.Render(cam, ras, ra, mm)

    for cam, trust, img, view in _ahead(look, list(zip(COMBINE_VIEWS, trust_maps))):
        before = down.wsum.copy()
        down.add(view, img)
        w = down.wsum - before
        nz = w > 0
        if np.any(nz):
            pos_nz = atlas.pos[nz]
            with sp.chunked():
                p_nz = sp.by_chunks(lambda s, pos_nz=pos_nz, cam=cam: cam.project(pos_nz[s])[0], len(pos_nz))
                w_nz = w[nz]
                trusted[nz] += sp._sample(trust, p_nz[:, 0], p_nz[:, 1])[:, 0] * w_nz
            seen[nz] += w_nz
    out, cover = down.apply(b_held)
    flat = out.reshape(-1, 3).copy()
    flat[atlas.idx] = flat[atlas.idx] * (1 - head[:, None]) + a_tex * head[:, None]
    share = trusted / np.maximum(seen, 1e-6)
    return flat.reshape(out.shape), {"covered": round(float((cover > 0.5).mean()), 4),
                                     "picture_detail_share": round(float((share > 0.5).mean()), 4),
                                     "dark_held_share": round(float((dark_hold > 0.25).mean()), 4),
                                     "region_override_share": round(float((region_hold > 0.25).mean()), 4)}


def _head_of(frame: headframe.HeadFrame, atlas: Any) -> np.ndarray:
    return headframe.head_region(frame, atlas.pos)


# --- the step --------------------------------------------------------------------------------------------------------


@dataclass
class Body:
    """What the step made, kept to lay it again when the texture is laid out anew (again)."""
    redraws: list[Redraw]
    frame: headframe.HeadFrame
    up_redraws: list[Redraw] = dataclasses.field(default_factory=list)
    down_redraws: list[Redraw] = dataclasses.field(default_factory=list)


async def _second_card(sc: Any, home: str) -> tuple[Any, str]:
    """(a lease on another card for one redraw, "") or (None, why not). The queue lends only a card that is idle with
    nothing waiting for it (jobs.JobQueue.lend); a card whose engine has anyone's prompt running or waiting is handed
    straight back, so work the person started in the engine itself is never held up either."""
    from .stages import face_detail  # noqa: PLC0415

    lease, why = await face_detail.borrow_card(sc, home, step=LENT_STEP)
    if lease is None:
        return None, why
    try:
        q = await lease.client.queue_state()
        busy = bool(q.get("queue_running") or q.get("queue_pending"))
    except Exception:  # noqa: BLE001  (no answer: do not draw there)
        busy = True
    except BaseException:   # a stop while asking: the card goes back at once
        await lease.end()
        raise
    if busy:
        await lease.end()
        return None, f"the {lease.gpu} has other work in its engine"
    return lease, ""


async def _draw_views(sc: Any, home: str, client: Any, todo: list[tuple[str, modelviews.Render]], draw: Any,
                      keep_one: Any, second: dict[str, Any]) -> dict[str, tuple[np.ndarray | None, list[dict[str, Any]],
                                                                               Redraw | None, str | None]]:
    """Draw the renders in todo (independent of each other): on `client`, the card `home`, one after another, and with
    two or more, on a second card at the same time while one can be borrowed (_second_card, asked again before each
    view it takes). draw(client, name, render) -> (picture or None, tries); keep_one(render, picture) -> Redraw runs in
    a thread while the cards draw on. Anything but a stop going wrong on the second card (taken back, its engine gone,
    an engine error) hands the card back and the view is drawn on the home card. Returns, per name: (picture, tries,
    the kept Redraw or None, the second card's name or None). second["note"] keeps the last reason the second card
    was not used or gave a view back."""
    from .jobs import JobCancelled, is_engine_lost  # noqa: PLC0415

    pending = list(todo)
    drawn: dict[str, tuple[np.ndarray | None, list[dict[str, Any]], str | None]] = {}
    keeps: dict[str, asyncio.Future] = {}
    lent_drawing = False

    def done(name: str, render: modelviews.Render, picture: np.ndarray | None, tries: list[dict[str, Any]],
             gpu: str | None) -> None:
        drawn[name] = (picture, tries, gpu)
        if picture is not None:
            keeps[name] = asyncio.ensure_future(heavywork.to_thread(keep_one, render, picture))

    async def at_home() -> None:
        while pending:
            name, render = pending.pop(0)
            picture, tries = await draw(client, name, render)
            done(name, render, picture, tries, None)

    async def lent() -> None:
        nonlocal lent_drawing
        while pending:
            lease, why = await _second_card(sc, home)
            if lease is None:
                second["note"] = why
                return
            if not pending:
                await lease.end()
                return
            name, render = pending.pop(0)
            lent_drawing = True
            try:
                picture, tries = await draw(lease.client, name, render)
            except BaseException as e:
                # Our prompt, if any is left on that card, is taken off it whatever happened.
                await lease.end(interrupt=True)
                if isinstance(e, (JobCancelled, asyncio.CancelledError)):
                    raise
                gone = (lease.revoked_reason
                        or (f"the graphics engine on {lease.gpu} stopped answering" if is_engine_lost(e)
                            else f"the {lease.gpu} failed ({str(e)[:100]})"))
                log.warning("body redraw %s on %s: %s; drawing it on the job's card", name, lease.gpu, gone)
                second["note"] = f"{gone}, so {name} was drawn on the job's card"
                pending.insert(0, (name, render))
                return
            finally:
                lent_drawing = False
            await lease.end()
            done(name, render, picture, tries, lease.gpu)

    home_task = asyncio.ensure_future(at_home())
    tasks = [home_task]
    if len(pending) >= 2:
        tasks.append(asyncio.ensure_future(lent()))
    try:
        running = set(tasks)
        while running:
            finished, running = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
            for t in finished:
                t.result()      # raises what the task raised
            if home_task.done() and running and not lent_drawing and not pending:
                # Everything is drawn: a borrow still under way is not waited for (its lease is handed back).
                for t in running:
                    t.cancel()
                await asyncio.gather(*running, return_exceptions=True)
                running = set()
        if pending:     # the second card gave a view back after the home card had finished
            await at_home()
        kept = {name: await f for name, f in keeps.items()}
    except BaseException:
        rest = [*tasks, *keeps.values()]
        for t in rest:
            t.cancel()
        # Wait for them, so each one's prompt is off its card and its lease handed back before this returns.
        await asyncio.gather(*rest, return_exceptions=True)
        raise
    return {name: (picture, tries, kept.get(name), gpu) for name, (picture, tries, gpu) in drawn.items()}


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

    size = modelviews.HIRES_BODY_SIZE if modelviews.wants_hires(sc) else modelviews.SIZE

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
        _, built_lab = _lab_texels(base, atlas.idx)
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
                "cameras": view_cameras(mesh, kept["views"], head_yaw, size)}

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
    up_redraws: list[Redraw] = []
    down_redraws: list[Redraw] = []
    views: dict[str, Any] = {}
    up_down_views: dict[str, Any] = {}
    up_down_ran = up_down_wanted(sc)
    up_down_seconds = 0.0
    card = 0.0
    off_head = 1.0 - head
    level_down: modelviews.Laydown | None = modelviews.Laydown(atlas, edge_px=modelviews.px(2, size))
    level_dirty = False
    b_level = s["toned"]
    b = s["toned"]
    cover = np.zeros(len(atlas.idx))
    up_cov = np.zeros(len(atlas.idx))
    down_cov = np.zeros(len(atlas.idx))
    second: dict[str, Any] = {}

    def record(name: str, tries: list[dict[str, Any]], picture: Any, gpu: str | None) -> dict[str, Any]:
        nonlocal card
        card += sum(t["seconds"] for t in tries)   # card time over both cards: more than the wall time with two
        if gpu:
            second.setdefault("views", []).append(name)
        return {"tries": tries, "used": picture is not None, **({"card": gpu} if gpu else {})}

    async def draw_level(client_: Any, name: str, render: modelviews.Render) -> tuple[np.ndarray | None, list]:
        sc.ctx.check_cancelled()
        sc.progress(None, f"Redrawing the model, {name}")
        two = name not in ONE_PICTURE_VIEWS
        return await modelviews.redraw_checked(
            client_, render, out_dir, name, prompt=modelviews.BODY_PROMPT if two else modelviews.BODY_ONE_PROMPT,
            prefix=sc.prefix("body"), staged=f"vgac_{sc.version.id[:8]}_body",
            head_png=s["head_png"] if two else None, on_poll=lambda _s: sc.ctx.check_cancelled())

    async def draw_up_down(client_: Any, name: str, render: modelviews.Render) -> tuple[np.ndarray | None, list]:
        sc.ctx.check_cancelled()
        sc.progress(None, f"Redrawing the model, {name}")
        return await modelviews.redraw_checked(
            client_, render, out_dir, name, prompt=modelviews.BODY_ONE_PROMPT,
            prefix=sc.prefix("body"), staged=f"vgac_{sc.version.id[:8]}_body",
            head_png=None, on_poll=lambda _s: sc.ctx.check_cancelled())

    try:
        for group in s["cameras"]:
            def renders(group_: list[tuple[str, face.Camera]] = group) -> list[tuple[str, modelviews.Render]]:
                nonlocal b_level, cover, level_dirty
                if level_dirty and level_down is not None:
                    b_level, cover = level_down.apply(s["toned"], region=off_head)
                    level_dirty = False
                return [(name, modelviews.render_view(mesh, b_level, cam)) for name, cam in group_]

            todo = await heavywork.to_thread(renders)
            got = await _draw_views(sc, inst, client, todo, draw_level,
                                    lambda r, p: keep(r, p, s["metal"]), second)
            added = []
            for name, _ in todo:
                picture, tries, red, gpu = got[name]
                views[name] = record(name, tries, picture, gpu)
                if red is not None:
                    redraws.append(red)
                    added.append(red)
            if added:
                def add_level(reds: list[Redraw] = added) -> None:
                    for red in reds:
                        level_down.add(red.render, red.picture, red.mask)

                await heavywork.to_thread(add_level)
                level_dirty = True

        if redraws:
            if level_dirty:
                b_level, cover = await heavywork.to_thread(level_down.apply, s["toned"], off_head)
                level_dirty = False
            b = b_level
        level_down = None

        if redraws and up_down_ran:
            up_down_started = time.monotonic()
            up_acc = modelviews.Laydown(atlas, power=UP_DOWN_POWER, cos_min=UP_DOWN_COS_MIN,
                                        edge_px=modelviews.px(UP_DOWN_EDGE_PX, size))
            down_acc = modelviews.Laydown(atlas, power=UP_DOWN_POWER, cos_min=UP_DOWN_COS_MIN,
                                          edge_px=modelviews.px(UP_DOWN_EDGE_PX, size))
            up_mask = modelviews.facing(atlas.nrm, up=True) * off_head
            down_mask = modelviews.facing(atlas.nrm, up=False) * off_head
            cams = {name: (cam, is_up) for name, cam, is_up in up_down_cameras(mesh, head_yaw, size)}
            for round_ in UP_DOWN_ROUNDS:
                def renders_ud(names: tuple[str, ...] = round_, base: np.ndarray = b) -> list[tuple[str, modelviews.Render]]:
                    return [(name, modelviews.render_view(mesh, base, cams[name][0])) for name in names]

                todo = await heavywork.to_thread(renders_ud)
                got = await _draw_views(sc, inst, client, todo, draw_up_down,
                                        lambda r, p: keep(r, p, s["metal"], modelviews.DETAIL_FINE_CM), second)
                added_ud: list[tuple[Redraw, bool]] = []
                for name, _ in todo:
                    picture, tries, red, gpu = got[name]
                    up_down_views[name] = record(name, tries, picture, gpu)
                    if red is not None:
                        is_up = cams[name][1]
                        (up_redraws if is_up else down_redraws).append(red)
                        added_ud.append((red, is_up))
                if not added_ud:
                    continue

                def lay_round(reds: list[tuple[Redraw, bool]] = added_ud) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                    for red, is_up in reds:
                        (up_acc if is_up else down_acc).add(red.render, red.picture, red.mask)
                    work, ucov = (up_acc.apply(b_level, region=up_mask, full_at=UP_DOWN_FULL_AT) if up_redraws
                                  else (b_level, np.zeros(len(atlas.idx))))
                    if down_redraws:
                        work, dcov = down_acc.apply(work, region=down_mask, full_at=UP_DOWN_FULL_AT)
                    else:
                        dcov = np.zeros(len(atlas.idx))
                    return work, ucov, dcov

                b, up_cov, down_cov = await heavywork.to_thread(lay_round)
            del up_acc, down_acc
            up_down_seconds = round(time.monotonic() - up_down_started, 1)
        b_level = None  # release before combine()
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
        up_region = (modelviews.facing(atlas.nrm, up=True) * off_head) > 0.5
        down_region = (modelviews.facing(atlas.nrm, up=False) * off_head) > 0.5
        views_passed = len(up_redraws) + len(down_redraws)
        up_down_info: dict[str, Any] = {
            "applied": views_passed > 0,
            "views_passed": views_passed,
            "up_covered": _covered_share(up_cov, up_region),
            "down_covered": _covered_share(down_cov, down_region),
            "seconds": up_down_seconds,
        }
        if up_down_ran:
            up_down_info["views"] = up_down_views
        else:
            up_down_info["why"] = "turned off"
        face.save_rgb(b, out_dir / "from_redraws.png")
        face.save_rgb(s["toned"], out_dir / "toned.png")
        tex, info = combine(mesh, atlas, s["a"], b, head)
        path = face.save_rgb(tex, out_dir / "base_color.png")
        total_cover = np.maximum(cover, np.maximum(up_cov, down_cov))
        return path, {"redraw_share": round(float((total_cover > 0.5).mean()), 4), "up_down": up_down_info, **info}

    path, info = await heavywork.to_thread(finish)
    await asyncio.to_thread(imaging.glb_replace_images, glb, base_color=path)
    sc.register("base_color", path)
    kept["body"] = Body(redraws, s["frame"], up_redraws, down_redraws)
    sc.set_metrics(**{PARAM: {"applied": True, "views": views, "tone": s["tone"], **info, "redraw_size": size,
                              "card_seconds": round(card, 1),
                              "second_card": {"views": second.get("views", []), "note": second.get("note", "")},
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
        if body.up_redraws or body.down_redraws:
            b = lay_up_down(atlas, b, body.up_redraws, body.down_redraws, head)[0]
        face.save_rgb(combine(mesh, atlas, a, b, head)[0], painted)

    await heavywork.to_thread(work)
    await asyncio.to_thread(imaging.glb_replace_images, glb, base_color=painted)
