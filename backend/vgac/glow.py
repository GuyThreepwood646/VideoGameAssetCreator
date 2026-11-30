"""Glow map (emission): the lit parts of the picture (neon signs, lit windows, lamps, flames, screens, glowing magic) carried
onto the texture where they land, for the categories with emission_map (buildings, vehicles, props).

The texture model predicts a de-lit base colour, so a lit sign comes out dull. The picture still shows it bright, so
the picture's own bright and saturated pixels are projected onto the model by the views the picture paint already
fitted (`srcproject.compose` over the kept views, the same fit and the same blend, on a black texture) and written as
`emission.png` beside the other maps. Nothing is fitted again. Where the picture paint is off (a vehicle, a prop with moving
parts) the views are fitted for the glow alone (srcproject.fit_for_glow) and the base colour is never changed.

For vehicles and objects the finder looks at the picture while the views are fitted (finder_on_picture, started by the
prep stage) and its result is read into each view fitted from that picture through the fit's own sampling (early_gains);
their glow is composed without the colour matching between views (glow_compose), which is for the base colour and costs
about a minute on a black map, and without the finishing when nothing glows. Buildings keep the finder on every fitted view and the full compose.

A picture shows a lamp from one side. The finder's lights (not signs or windows, which are flat) therefore glow all round
their part: the glow is carried along the surface into the texels no view saw, as far as the base colour stays the
lamp's own (spread_lights). Not on buildings: what the light prompts find there is mostly lit windows, and the carry would
light the wall round them.
"""
from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import face, imaging, srcproject
from .srcproject import Atlas

# A sign is a lit panel (bright and saturated, a neon hue) that carries letters. Warm surfaces (cardboard boxes, roof edges,
# an awning, window glass, orange panels) do not glow: they cannot be told from a lit window by colour or shape.
V_LOW, V_HIGH = 0.65, 0.85
S_LOW, S_HIGH = 0.35, 0.55
LETTER_V = 0.70                # a letter is at least this bright (it is pale or white: low saturation, which is why a
                               # saturation rule alone leaves every letter black)
WARM_HUE = (12.0, 75.0)        # degrees: orange to yellow-green; neon colours (pink, magenta, blue, cyan, green) lie outside
CLOSE = 0.015                  # share of the longer side: bridges the gaps letters leave in a panel
MIN_LETTERS = 0.02             # a panel is a sign only when this share of it is letters
FINDER_SIDE = 1024               # the longer side the finder sees
MAX_LETTER_AREA = 0.004        # share of the picture: the largest hole in a panel that still counts as a letter
PANEL_GAIN = 0.6               # the panel glows less than its letters
# Colour rule only: when more than this share of the painted texels would glow, the picture is colourful all over, not lit in
# places: no map. A map from the item finder's named parts is not held to it.
MAX_SHARE = 0.25
# A map with fewer glowing texels than this share is empty (noise).
MIN_SHARE = 0.0005
GLOW_AT = 0.2
# A light's glow carried round its part (spread_lights): steps of SPREAD_CELL of the model's longest side along the surface,
# up to SPREAD_STEPS of them, into texels no view saw whose base colour is within SPREAD_TOL (Lab, lightness at half weight)
# of the glowing texels' base colour next to them.
SPREAD_CELL = 0.01
SPREAD_STEPS = 12
SPREAD_TOL = 12.0
SPREAD_HOLE = 0.6       # a texel no view saw, of another colour, glows when this share of the surface round it glows


def mask_picture(img: np.ndarray, alpha: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """(H, W, 3) floats 0..1 -> (the picture's glowing pixels in their own colour, the rest black; record). Letters of a sign
    glow fully, the lit panel behind them at PANEL_GAIN. `alpha` (H, W) keeps the background out."""
    import cv2

    img = np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0)
    h, w = img.shape[:2]
    v = img.max(axis=-1)
    s = (v - img.min(axis=-1)) / np.maximum(v, 1e-6)
    inside = np.ones((h, w), bool) if alpha is None else np.asarray(alpha) > 0.5
    lit = np.clip((v - V_LOW) / (V_HIGH - V_LOW), 0.0, 1.0) * np.clip((s - S_LOW) / (S_HIGH - S_LOW), 0.0, 1.0)
    panel0 = (lit > 0.2) & inside
    k = max(3, int(round(CLOSE * max(h, w))) | 1)
    closed = cv2.morphologyEx(panel0.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    hue = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 0]
    out = np.zeros_like(img)
    signs, letters_px = 0, 0
    pale = (v >= LETTER_V) & inside
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 12:
            continue
        comp = lab == i
        filled = cv2.morphologyEx(comp.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
        ys, xs = np.nonzero(comp)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        crop = comp[y0:y1, x0:x1].astype(np.uint8)
        holes = cv2.floodFill(np.pad(1 - crop, 1).astype(np.uint8).copy(), None, (0, 0), 0)[1]
        holes = holes[1:-1, 1:-1].astype(np.uint8)   # holes of the panel: where its letters are
        hn, hl, hs, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
        small = np.zeros(hn, bool)
        small[1:] = hs[1:, cv2.CC_STAT_AREA] <= MAX_LETTER_AREA * h * w   # a ring round a wall is not a letter
        holes = small[hl]
        area = np.zeros((h, w), bool)
        area[y0:y1, x0:x1] = holes | crop.astype(bool)
        letters = area & pale & ~panel0
        m_hue = float(np.median(hue[comp & panel0])) if (comp & panel0).any() else 0.0
        warm = WARM_HUE[0] <= m_hue <= WARM_HUE[1]
        share = float(letters.sum()) / max(int(area.sum()), 1)
        if warm or share < MIN_LETTERS:
            continue
        signs += 1
        letters_px += int(letters.sum())
        out[comp & panel0] = img[comp & panel0] * (lit[comp & panel0] * PANEL_GAIN)[:, None]
        out[letters] = img[letters]
    return out, {"signs": signs, "letter_share": round(letters_px / max(int(inside.sum()), 1), 4)}


def finder_gains(settings: Any, kept: dict[str, Any], work: Path,
                 windows: bool = True) -> tuple[list[np.ndarray] | None, list[np.ndarray] | None, dict[str, Any]]:
    """With the item finder installed (item_suggest.installed: Grounding DINO tiny and SAM 2.1 small, both Apache-2.0, in their own
    Python), the parts the pictures show lit are named by text prompts (neon signs, neon figures, lit windows when `windows`,
    lamps, flames, screens, energy and magic) and only those glow (finder_worker.py, glow mode): one gain picture per fitted
    view, and the part of it that comes from lights. -> (gains, lights, record), or (None, None, record) when the finder is
    not installed or fails, and the caller uses the no-download rule (mask_picture)."""
    from . import item_suggest

    if not item_suggest.installed(settings):
        return None, None, {"method": "colour rule", "finder": "not installed"}
    shapes = [np.asarray(im).shape[:2] for im in kept["images"]]
    t0 = time.time()
    err = _run_finder(settings, kept["images"], Path(work), windows)
    if err:
        return None, None, {"method": "colour rule", "finder": err}
    gains = [_load_gain(Path(work) / f"view_{i}_gain.npy", h, w) for i, (h, w) in enumerate(shapes)]
    lights = [_load_gain(Path(work) / f"view_{i}_light.npy", h, w) for i, (h, w) in enumerate(shapes)]
    return gains, lights, {"method": "finder", "finder_seconds": round(time.time() - t0, 1),
                           "detected": json.loads((Path(work) / "glow_report.json").read_text())}


def _run_finder(settings: Any, images: list[np.ndarray], work: Path, windows: bool) -> str | None:
    """finder_worker.py glow on the pictures (floats 0..1), saved into work as view_<i>.png. -> None, or why it failed."""
    import subprocess

    from PIL import Image

    from . import item_suggest

    work.mkdir(parents=True, exist_ok=True)
    for i, im in enumerate(images):
        pic = Image.fromarray((np.clip(np.asarray(im), 0.0, 1.0) * 255).astype(np.uint8), "RGB")
        pic.thumbnail((FINDER_SIDE, FINDER_SIDE), Image.LANCZOS)
        pic.save(work / f"view_{i}.png")
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}   # two cores, not all
    r = subprocess.run([str(item_suggest.finder_python(settings)), str(Path(__file__).with_name("finder_worker.py")), "glow", str(work),
                        str(len(images)), str(item_suggest.finder_models(settings))] + ([] if windows else ["nowindows"]),
                       capture_output=True, text=True, timeout=1800, env=env)
    if r.returncode != 0 or "FINDER_OK" not in r.stdout:
        return "failed: " + (r.stderr or r.stdout)[-160:].strip()
    return None


def _load_gain(path: Path, h: int, w: int) -> np.ndarray:
    from PIL import Image

    g = np.load(path)
    if g.shape != (h, w):
        g = np.asarray(Image.fromarray(g, "F").resize((w, h), Image.BILINEAR))
    return g


def finder_on_pictures(settings: Any, pictures: dict[str, Path], work: Path) -> tuple[dict[str, tuple[Any, Any]] | None, dict[str, Any]]:
    """The finder on the pictures the views will be fitted from ({view name: file}), each prepared as the fit prepares it
    (srcproject.prepare_picture: padded to a square), in one run, for a vehicle or an object: no lit windows or neon figures.
    Runs while the views are fitted. -> ({view name: (gain, lights)} on the prepared squares, record), or (None, record)."""
    names = list(pictures)
    t0 = time.time()
    err = _run_finder(settings, [srcproject.prepare_picture(pictures[n])[0] for n in names], Path(work), windows=False)
    if err:
        return None, {"method": "colour rule", "finder": err}
    w = Path(work)
    found = {n: (np.load(w / f"view_{i}_gain.npy"), np.load(w / f"view_{i}_light.npy")) for i, n in enumerate(names)}
    return found, {"method": "finder", "finder_on": names, "finder_seconds": round(time.time() - t0, 1),
                   "detected": json.loads((w / "glow_report.json").read_text())}


def early_gains(kept: dict[str, Any], found: dict[str, tuple[Any, Any]], rec: dict[str, Any]
                ) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]] | None:
    """finder_on_pictures' results read into each fitted view that shows one of those pictures, through the fit's own
    sampling (View.pic_uv): the same pixels the aligned picture was read from. Other views add no glow. None when no fitted
    view shows one of them (the caller then runs the finder on the fitted views)."""
    roles = kept.get("roles") or {}
    gains, lights, hit = [], [], False
    for v, im in zip(kept["views"], kept["images"]):
        shape = np.asarray(im).shape[:2]
        uv = getattr(v, "pic_uv", None)
        role = roles.get(v.name, v.name)
        if role in found and uv is not None:
            g, lt = found[role]
            h, w = g.shape
            pick = lambda a: srcproject._sample(np.asarray(a, np.float32)[..., None], uv[0] * w, uv[1] * h)[..., 0]  # noqa: E731
            gains.append(pick(g))
            lights.append(pick(lt))
            hit = True
        else:
            gains.append(np.zeros(shape, np.float32))
            lights.append(np.zeros(shape, np.float32))
    return (gains, lights, rec) if hit else None


def glow_compose(atlas: Atlas, views: list[Any], images: list[np.ndarray], n_primary: int) -> dict[str, Any]:
    """The views' glow on this layout: projected and blended as the picture paint blends them (srcproject.project_view,
    srcproject.blend) and finished as it finishes (srcproject.finish, on black: the glow carried a little way into the gaps
    no view filled), without its colour matching between the views (for the base colour). When nothing glows the finishing
    is skipped: only the border texels from their island, grown into the gutter. -> {projs, paint, alpha, base_color}."""
    from concurrent.futures import ThreadPoolExecutor

    atlas.zone = None
    with ThreadPoolExecutor(max_workers=srcproject.WORKERS) as pool:
        projs = list(pool.map(lambda v: srcproject.project_view(atlas, v), views))
    heads = [v.name.startswith(srcproject.HEAD_VIEW) for v in views]
    paint, alpha, _ = srcproject.blend(atlas, projs, images, n_primary, heads)
    T = atlas.T
    if int(((paint.max(axis=-1) > GLOW_AT) & (alpha > 0.5)).sum()) >= 20:
        return {"projs": projs, "paint": paint, "alpha": alpha,
                "base_color": srcproject.finish(atlas, np.zeros((T, T, 3)), paint, alpha)}
    if atlas.is_gut.any():   # a border texel the views do not reach takes its island neighbour's
        need = atlas.is_gut & (alpha < 0.5) & (alpha[atlas.src] >= 0.5)
        paint[need], alpha[need] = paint[atlas.src[need]], alpha[atlas.src[need]]
    flat = np.zeros((T * T, 3))
    flat[atlas.idx] = np.clip(paint * alpha[:, None], 0.0, 1.0)
    return {"projs": projs, "paint": paint, "alpha": alpha,
            "base_color": imaging.dilate(flat.reshape(T, T, 3), atlas.cover_ext, imaging.dilation_px(T))}


def spread_lights(atlas: Atlas, glow: np.ndarray, seeds: np.ndarray, seen: np.ndarray, base: np.ndarray) -> np.ndarray:
    """A light's glow carried round its part. glow (N, 3) per texel of atlas.idx; seeds (N) the texels a light glows on;
    seen (N) the texels a view painted (they keep what the picture shows); base (N, 3) the base colour. Step by step along
    the surface (SPREAD_CELL of the model's longest side, SPREAD_STEPS steps), a texel no view saw takes the mean glow of the
    glowing texels round it when its base colour is within SPREAD_TOL of theirs: the back of a lantern is the lantern's
    colour, the post it hangs from is not. -> the texels added (N bool); glow is filled in place."""
    added = np.zeros_like(seeds)
    if seeds.sum() < 20:
        return added
    cell = SPREAD_CELL * float((atlas.pos.max(0) - atlas.pos.min(0)).max())
    # only the texels the steps can reach: those within one block (SPREAD_STEPS cells) of a block holding a seed
    reach = cell * SPREAD_STEPS
    blk = np.floor((atlas.pos - atlas.pos.min(0)) / reach).astype(np.int64)
    dims = blk.max(0) + 3
    occ = np.zeros(tuple(int(d) for d in dims), dtype=bool)
    occ[tuple((blk[seeds] + 1).T)] = True
    near = np.zeros_like(occ)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                near |= np.roll(occ, (dx, dy, dz), axis=(0, 1, 2))
    sub = np.flatnonzero(near[tuple((blk + 1).T)])
    part = type("Part", (), {"pos": atlas.pos[sub]})()
    lit, seen_s, g = seeds[sub].copy(), seen[sub], glow[sub]
    lab = face.to_lab(np.clip(base[sub], 0.0, 1.0)[None])[0]
    wl = np.array([0.5, 1.0, 1.0])
    for _ in range(SPREAD_STEPS):
        wt = lit.astype(np.float64)
        mg, w = srcproject._smooth_mean(part, np.where(lit[:, None], g, 0.0), wt, cell, 1)
        ml, _ = srcproject._smooth_mean(part, np.where(lit[:, None], lab, 0.0), wt, cell, 1)
        new = ~lit & ~seen_s & (w > 0.5) & (np.linalg.norm((lab - ml) * wl, axis=1) < SPREAD_TOL)
        if not new.any():
            break
        g[new] = mg[new]
        lit |= new
        added[sub[new]] = True
    if added.any():   # specks of another colour (marks in the base colour) inside the glowing part glow with it
        mg, w = srcproject._smooth_mean(part, np.where(lit[:, None], g, 0.0), lit.astype(np.float64), cell, 1)
        _, wall = srcproject._smooth_mean(part, np.zeros((sub.size, 3)), np.ones(sub.size), cell, 1)
        new = ~lit & ~seen_s & (w > SPREAD_HOLE * wall)
        g[new] = mg[new]
        added[sub[new]] = True
    glow[sub] = g
    return added


def emission_map(mesh: dict[str, np.ndarray], kept: dict[str, Any], size: int,
                 gains: list[np.ndarray] | None = None, lights: list[np.ndarray] | None = None,
                 base: np.ndarray | None = None) -> tuple[np.ndarray | None, dict[str, Any]]:
    """The glow texture (size x size x 3, floats 0..1) for the model's current layout from the fitted views `kept`
    (srcproject.paint's keep), or None with the reason in the record. lights (the finder's lights, per view) with base (the
    base colour, size x size x 3) carry a light's glow round its part (spread_lights)."""
    if not kept or not kept.get("views"):
        return None, {"made": False, "reason": "no fitted picture views"}
    atlas = Atlas(mesh, size)
    if atlas.shared > srcproject.MAX_SHARED:
        return None, {"made": False, "reason": "mirrored layout"}
    images, signs = [], 0
    for i, (v, im) in enumerate(zip(kept["views"], kept["images"])):
        if gains is not None:   # the finder named the lit parts: they glow in the picture's own colour
            images.append(np.clip(np.asarray(im), 0.0, 1.0) * np.asarray(gains[i])[..., None])
            continue
        al = getattr(v, "alpha_img", None)
        m, r = mask_picture(im, al if al is not None and np.shape(al)[:2] == np.shape(im)[:2] else None)
        images.append(m)
        signs = max(signs, r["signs"])
    if kept.get("category") == "environment":
        c = srcproject.compose(atlas, kept["views"], images, kept["n_primary"], np.zeros((size, size, 3)), kept.get("zone"))
    else:
        c = glow_compose(atlas, kept["views"], images, kept["n_primary"])
    em, alpha = c["base_color"], c["alpha"] > 0.5
    spread, t0 = 0, time.time()
    if kept.get("category") != "environment" and lights is not None and base is not None and any(np.asarray(g).max() > 0 for g in lights):
        heads = [v.name.startswith(srcproject.HEAD_VIEW) for v in kept["views"]]
        limgs = [np.clip(np.asarray(im), 0.0, 1.0) * np.asarray(g)[..., None] for im, g in zip(kept["images"], lights)]
        lpaint, lalpha, _ = srcproject.blend(atlas, c["projs"], limgs, kept["n_primary"], heads)
        seeds = (lalpha > 0.5) & (lpaint.max(axis=-1) > GLOW_AT)
        flat = em.reshape(-1, 3).copy()
        glow_n = flat[atlas.idx].copy()
        added = spread_lights(atlas, glow_n, seeds, alpha, np.asarray(base, dtype=np.float64).reshape(-1, 3)[atlas.idx])
        if added.any():
            flat[atlas.idx[added]] = glow_n[added]
            em = imaging.dilate(flat.reshape(size, size, 3), atlas.cover_ext, imaging.dilation_px(size))
            alpha = alpha | added
        spread = int((added & ~atlas.is_gut).sum())
    own = ~atlas.is_gut
    painted = max(int((alpha & own).sum()), 1)
    glow = em.max(axis=-1) > GLOW_AT
    share = float(((em.reshape(-1, 3)[atlas.idx].max(axis=-1) > GLOW_AT) & own & alpha).sum()) / painted
    rec = {"made": True, "glow_share": round(share, 4), "size": size, "signs": signs, "spread_texels": spread,
           "spread_seconds": round(time.time() - t0, 1)}
    if gains is None and share > MAX_SHARE:   # the guard is for the colour rule; the finder named the lit parts
        return None, {**rec, "made": False, "reason": "bright and saturated over most of the picture"}
    if share < MIN_SHARE or not glow.any():
        return None, {**rec, "made": False, "reason": "nothing bright and saturated enough"}
    return np.clip(em, 0.0, 1.0), rec


def write_emission(glb: Any, kept: dict[str, Any], size: int, out_png: Any, gains: list[np.ndarray] | None = None,
                   lights: list[np.ndarray] | None = None, base: np.ndarray | None = None) -> tuple[Any, dict[str, Any]]:
    """emission_map for a model file; writes out_png when there is a glow. -> (path or None, record).

    Each view's depths are taken again from the model as it is now: the clean-up may have moved the surface since the
    pictures were fitted (a flattened sign, vgac/signface.py), and old depths would hide the moved part from every view."""
    mesh = face.load_mesh(glb)
    if mesh is None:
        return None, {"made": False, "reason": "the model has no texture layout"}
    if kept and kept.get("views"):
        views = [copy.copy(v) for v in kept["views"]]
        for v in views:
            v.raster = srcproject.Raster(mesh, v.cam)
        kept = {**kept, "views": views}
    em, rec = emission_map(mesh, kept, size, gains, lights, base)
    if em is None:
        return None, rec
    return face.save_rgb(em, out_png), rec


def carry(parent_png: Any, out_png: Any, painted: np.ndarray | None = None) -> Any:
    """Touch-up painting keeps the glow of the clean-up it was made from: the parent's emission.png copied, with the texels
    the person painted (`painted`, a boolean mask at the picture's size) set to no glow. Returns out_png, or None when the
    parent has none."""
    from PIL import Image

    if not parent_png or not Path(parent_png).is_file():
        return None
    with Image.open(parent_png) as im:
        arr = np.array(im.convert("RGB"))
    if painted is not None:
        m = np.asarray(painted, dtype=bool)
        if m.shape != arr.shape[:2]:
            m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((arr.shape[1], arr.shape[0]), Image.NEAREST)) > 127
        arr[m] = 0
    Image.fromarray(arr, "RGB").save(out_png)
    return Path(out_png)
