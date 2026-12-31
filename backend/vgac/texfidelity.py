"""Texture fidelity: how closely a textured model matches the picture it was built from (CPU only, numpy and Pillow).

docs/TEXTURE-FIDELITY-PLAN.md lane A. The model is drawn with its base colour only (no light, no shading, the colour
the texture holds, which is what the Standard view transform shows) from the front orthographic camera, using the same
rasteriser the face pass uses (face.py), so the render and the face pass agree. The picture's cut-out is then fitted to
the render by silhouette (scale and shift), and inside the overlap of both silhouettes, with a few pixels of border
left out, it reports:

- ssim: structural similarity of the lightness (1 is identical);
- delta_e: mean colour difference in Lab after a low-pass, so it measures tone and hue and not a pixel of
  misregistration (about 2 is barely visible, 10 is a clearly different colour);
- sharpness_ratio: Laplacian variance of the render over that of the picture at the same scale (1 is as sharp as the
  picture, 0.5 is clearly softer). A texture smaller than the picture cannot hold the picture's fine detail, so this
  raw ratio is low for any texture of a small atlas (a 512 px atlas on a low-poly model tops out near 0.04);
- density_sharpness_ratio: the same measure against the picture blurred to the texture's own texel size, capped at 1.
  1 means the texture keeps all the detail its size can hold; the check uses this one;
- real_detail_db: the base colour against itself shrunk to half and blown back up, inside the UV islands (lower means
  more real detail in the atlas);
- view_sharpness: face.sharpness on 8 orthographic renders around the model. Only the front is compared with a picture; the other seven stand alone.

The fit camera: every turn level, then tilts 15 and 30 when that does not line up, then tilts up
to 90 and an 85 and 50 mm lens. A fit only those wider cameras reach also needs the model's inner edges to agree with
the picture's (posesearch's edge term, EDGE_MIN), since from above one box's outline fits another box's picture.

What it cannot see: the back and the sides (the picture shows one side), anything hidden behind a limb in the picture,
the normal, metal and roughness maps, and lighting. A picture that is itself shaded is compared as shaded.

Also here: fidelity_checks(), two report-only quality checks (severity warn, so they never block a run):
texture_sharp and texture_colour_matches_picture; and speckle_check(), texture_speckle (warn): stray hues inside small
areas of the colour texture (a rainbow speckle), measured on the texture alone.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import face, glbparts

YAWS = [0, 45, 90, 135, 180, 225, 270, 315]
VIEW_SIZE = 1024
WORK = 512            # size the silhouette fit runs at
BORDER_PX = 4         # pixels left out inside the overlap edge
LOWPASS_FRAC = 0.02   # colour low-pass sigma, as a share of the frame
ALPHA_OPAQUE = 128
FRONT_IOU_OK = 0.85  # a model whose front already fits the picture this well is not turned
IOU_FIT_MIN = 0.80    # below this the render and the picture do not line up well enough to trust the numbers
# Camera heights (degrees looking down) tried when the level camera does not fit: most step 1 pictures look down on the
# subject a little.
FIT_TILTS = (15.0, 30.0)
# Wider cameras tried only when those still do not fit: steeper tilts for pictures drawn from nearly overhead, on the
# grid turn nearest the best turn so far and on the turn opposite it (45 degree grid, so a 15 degree side step does not
# move the opposite turn off the grid), and an 85 and a 50 mm lens on the best of them. 35 and 24 mm (with the eye kept
# outside the model) found no fit that 85 and 50 mm miss, so they are not searched.
WIDE_TILTS = (60.0, 75.0, 90.0)
WIDE_LENSES = (85.0, 50.0)
# A fit only a wider camera reaches counts only when the model's inner edges agree with the picture's (posesearch's edge
# term at that pose): seen from above, the outline of one boxy subject fits the picture of another, while their inner
# edges do not agree. The limit sits between the edge agreement of such wrong fits and that of true fits.
EDGE_MIN = 0.33
WIDE_EDGE_TRIES = 3   # the best wider fits whose edges are checked, best outline first

# Report-only limits for the two checks (set from the bake-off baseline, docs/TEXTURE-FIDELITY-PLAN.md).
SHARP_RATIO_MIN = 0.5
DELTA_E_MAX = 12.0
# texture_speckle (PL-129, PL-435): the atlas cut into blocks one hundredth of its side wide; only blocks that are nearly
# all covered by UV islands and have enough saturated texels count. Two numbers over those blocks:
# - hue scatter: the mean of each block's hue circular variance (0 one hue, 1 hues all round). Rainbow store 0.043,
#   planted speckle 0.07 and up, clean builds 0.0 to 0.015 (PL-129).
# - stray hues: per block, its two main hues (two-means on the hue circle) and the share of its saturated texels more
#   than SPECKLE_STRAY_DEG from both; the mean per 10,000.
# Hue scatter alone scores two colours meeting at a crisp edge (blue cloth against gold trim) as high as speckle: the
# painted knights reached 0.026 to 0.084 with clean trims, and stray hues 0.0 to 0.6. So the check fails only when both
# are over: scatter over SPECKLE_MAX and stray hues at least SPECKLE_STRAY_MIN. Of the 17 recent clean-ups over the
# scatter limit, the 12 that pass this way were all clean by eye (stray 2.1 at most); the rainbow store (13.3), an
# iridescent fossil (8.2), a patchy fur throw (3.0), confetti moss (82), a rubble mosaic (10.4) and a patchy oak (3.6)
# still fail (bakeoff/pl435).
SPECKLE_BLOCK = 0.01
SPECKLE_CHROMA = 20.0   # Lab chroma a texel needs to count towards a block's hue
SPECKLE_SHARE = 0.3     # share of a block's texels that must be that saturated for the block to count
SPECKLE_COVER = 0.9     # share of a block that UV islands must cover
SPECKLE_STRAY_DEG = 45.0
SPECKLE_ROUNDS = 8      # two-means rounds per block
SPECKLE_MAX = 0.025     # hue scatter
SPECKLE_STRAY_MIN = 2.5     # stray texels per 10,000 saturated texels


# --- shared atlas and view measures ---------------------------------------------------------------------------


def uv_cover(mesh: dict[str, np.ndarray], size: int) -> np.ndarray:
    """Boolean (size, size) mask of the texels the UV islands cover."""
    ras = face.rasterise(face.uv_pixels(mesh["uv"], size), np.zeros(len(mesh["uv"])), mesh["faces"], size)
    return ras["tri"] >= 0


def real_detail_db(tex: np.ndarray, cover: np.ndarray) -> float:
    """PSNR of tex against itself shrunk to half and blown back up (bicubic), inside cover; lower = more real detail."""
    t = tex.shape[0]
    im = Image.fromarray(face.to_uint8(tex))
    back = np.asarray(im.resize((t // 2, t // 2), Image.BICUBIC).resize((t, t), Image.BICUBIC), dtype=np.float64) / 255.0
    m = face.erode(cover, 3)
    err = ((tex - back) ** 2)[m].mean()
    return round(float(10 * math.log10(1.0 / max(err, 1e-12))), 2)


def view_sharpness(mesh: dict[str, np.ndarray], tex: np.ndarray, size: int = VIEW_SIZE, yaws: list[int] | None = None) -> list[dict[str, Any]]:
    """Eight orthographic renders of the base colour, cameras framed on the model's own bounds so builds of one subject
    compare. [{yaw, image, mask, sharpness}]."""
    v = mesh["verts"]
    lo, hi = v.min(0), v.max(0)
    centre = (lo + hi) / 2
    scale = float(max(hi[1] - lo[1], np.hypot(hi[0] - lo[0], hi[2] - lo[2]))) * 1.06
    out = []
    for yaw in (YAWS if yaws is None else yaws):
        r = face.render_view(mesh, tex, face.Camera(target=centre, yaw_deg=yaw, scale=scale, size=size), background=0.5)
        out.append({"yaw": yaw, "image": r["image"], "mask": r["mask"], "sharpness": face.sharpness(r["image"], r["mask"])})
    return out


def hue_speckle(tex: np.ndarray, cover: np.ndarray) -> float:
    """Mean hue circular variance over the atlas's small blocks (see SPECKLE_BLOCK); 0.0 when no block counts (a grey or
    unsaturated atlas has no hue to scatter)."""
    size = tex.shape[0]
    b = max(4, int(round(size * SPECKLE_BLOCK)))
    n = size // b
    if n < 1:
        return 0.0
    lab = face.to_lab(tex[:n * b, :n * b])
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    hue = np.arctan2(lab[..., 2], lab[..., 1])
    sat = (chroma > SPECKLE_CHROMA).astype(np.float64)

    def tiles(a: np.ndarray) -> np.ndarray:
        return a.reshape(n, b, n, b).sum(axis=(1, 3))

    count = tiles(sat)
    covered = tiles(cover[:n * b, :n * b].astype(np.float64)) / (b * b)
    ok = (covered >= SPECKLE_COVER) & (count >= SPECKLE_SHARE * b * b)
    if not ok.any():
        return 0.0
    resultant = np.hypot(tiles(sat * np.cos(hue)), tiles(sat * np.sin(hue))) / np.maximum(count, 1.0)
    return float((1.0 - resultant[ok]).mean())



def stray_hues(tex: np.ndarray, cover: np.ndarray) -> float:
    """Mean stray-hue share over the atlas's small blocks, per 10,000 (see SPECKLE_BLOCK); 0.0 when no block counts (a
    grey or unsaturated atlas has no hue to scatter)."""
    size = tex.shape[0]
    b = max(4, int(round(size * SPECKLE_BLOCK)))
    n = size // b
    if n < 1:
        return 0.0
    lab = face.to_lab(tex[:n * b, :n * b])
    sat = np.hypot(lab[..., 1], lab[..., 2]) > SPECKLE_CHROMA
    hue = np.arctan2(lab[..., 2], lab[..., 1])

    def blocks(a: np.ndarray) -> np.ndarray:
        return a.reshape(n, b, n, b).transpose(0, 2, 1, 3).reshape(n * n, b * b)

    w = blocks(sat).astype(np.float64)
    covered = blocks(cover[:n * b, :n * b]).mean(1)
    ok = (covered >= SPECKLE_COVER) & (w.sum(1) >= SPECKLE_SHARE * b * b)
    if not ok.any():
        return 0.0
    w, h = w[ok], blocks(hue)[ok]
    vx, vy = np.cos(h), np.sin(h)

    def unit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = np.maximum(np.hypot(x, y), 1e-9)
        return x / r, y / r

    # first centre: the block's mean hue; second: its saturated texel farthest from that
    c1x, c1y = unit((w * vx).sum(1), (w * vy).sum(1))
    far = np.argmin(np.where(w > 0, vx * c1x[:, None] + vy * c1y[:, None], np.inf), 1)
    rows = np.arange(len(w))
    c2x, c2y = vx[rows, far], vy[rows, far]
    for _ in range(SPECKLE_ROUNDS):
        d1 = vx * c1x[:, None] + vy * c1y[:, None]
        d2 = vx * c2x[:, None] + vy * c2y[:, None]
        w1 = w * (d1 >= d2)
        w2 = w - w1
        c1x, c1y = unit((w1 * vx).sum(1), (w1 * vy).sum(1))
        c2x, c2y = unit((w2 * vx).sum(1), (w2 * vy).sum(1))
        empty = w2.sum(1) == 0
        c2x[empty], c2y[empty] = -c1x[empty], -c1y[empty]
    near = math.cos(math.radians(SPECKLE_STRAY_DEG))
    d1 = vx * c1x[:, None] + vy * c1y[:, None]
    d2 = vx * c2x[:, None] + vy * c2y[:, None]
    stray = (w * ((d1 < near) & (d2 < near))).sum(1) / w.sum(1)
    return float(stray.mean() * 10_000)


def speckle_measure(glb: Path | str, base_color: Path | str | None = None) -> dict[str, Any]:
    """{"hue_scatter": float, "stray_hues": float} for a textured GLB's base colour map, or {"error": ...}. CPU only; no picture is needed.
    Never raises: a measure must never break a stage."""
    try:
        mesh = face.load_mesh(glb)
        if mesh is None:
            return {"error": "the model has no texture layout"}
        tex = load_texture(glb, base_color)
        if tex is None:
            return {"error": "the model has no base colour"}
        cover = face.erode(uv_cover(mesh, tex.shape[0]), 3)
        return {"hue_scatter": round(hue_speckle(tex, cover), 4), "stray_hues": round(stray_hues(tex, cover), 2)}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:200]}


def speckle_check(measure: dict[str, Any] | None) -> dict[str, Any]:
    """texture_speckle (warn) from speckle_measure(); "not measured" (never silently missing) when the measure failed."""
    from . import quality

    what = "whether the colour texture is speckled"
    if not measure or measure.get("hue_scatter") is None or measure.get("stray_hues") is None:
        return quality.not_measured("texture_speckle", what, "the colour texture could not be read")
    v, stray = float(measure["hue_scatter"]), float(measure["stray_hues"])
    return quality.check("texture_speckle", v <= SPECKLE_MAX or stray < SPECKLE_STRAY_MIN, v, SPECKLE_MAX,
                         vars={"stray": stray, "stray_min": SPECKLE_STRAY_MIN, "edges_only": v > SPECKLE_MAX})


# --- inputs -------------------------------------------------------------------------------------------------


def load_picture(src: Path | str | np.ndarray | Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """The source picture as (rgb float 0..1 (h,w,3), mask bool (h,w)). A picture with a cut-out uses its alpha (128 or
    more). One without (the 3D step's input is a figure on black) takes everything brighter than 10 of 255, holes
    filled."""
    if isinstance(src, np.ndarray):
        arr = src
        if arr.dtype != np.uint8:
            arr = face.to_uint8(arr)
        im = Image.fromarray(arr)
    elif isinstance(src, Image.Image):
        im = src
    else:
        im = Image.open(src)
    rgba = np.asarray(im.convert("RGBA"))
    alpha = rgba[..., 3]
    rgb = rgba[..., :3].astype(np.float64) / 255.0
    if alpha.min() < 255 and (alpha < ALPHA_OPAQUE).mean() > 0.005:
        mask = alpha >= ALPHA_OPAQUE
    else:
        mask = face.fill_holes(rgba[..., :3].max(axis=2) > 10)
    return rgb, mask


def load_texture(glb: Path | str, base_color: Path | str | None = None) -> np.ndarray | None:
    """The base colour map: base_color if given, else the image in the GLB's material."""
    if base_color:
        return face.read_rgb(base_color)
    scene = face.load_body(glb)
    mat = getattr(getattr(scene, "visual", None), "material", None)
    img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    if img is None:
        return None
    return np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0


# --- fit ----------------------------------------------------------------------------------------------------


def _pad_square(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    s = max(h, w)
    pad = [((s - h) // 2, s - h - (s - h) // 2), ((s - w) // 2, s - w - (s - w) // 2)] + [(0, 0)] * (a.ndim - 2)
    return np.pad(a, pad)


def _affine(s: float, tx: float, ty: float, size: int) -> tuple[float, ...]:
    """PIL affine data (output -> input) for: scale s about the frame centre, then shift (tx, ty) output pixels."""
    c = size / 2.0
    return (1 / s, 0, c - (c + tx) / s, 0, 1 / s, c - (c + ty) / s)


def _warp(im: Image.Image, size: int, s: float, tx: float, ty: float, resample: int) -> Image.Image:
    return im.transform((size, size), Image.AFFINE, _affine(s, tx, ty, size), resample)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def fit_silhouette(pic_mask: np.ndarray, render_mask: np.ndarray) -> dict[str, float]:
    """Scale and shift (in render-frame pixels, about the frame centre) that bring the picture's silhouette onto the
    render's: start from the centroids and areas, then a coordinate search on the silhouette IoU at WORK px. Returns
    {scale, tx, ty, iou} with iou measured at full size."""
    size = render_mask.shape[0]
    k = WORK / size
    mim = Image.fromarray((pic_mask * 255).astype(np.uint8))
    rm = np.asarray(Image.fromarray((render_mask * 255).astype(np.uint8)).resize((WORK, WORK), Image.BILINEAR)) >= 128
    pm = np.asarray(mim.resize((WORK, WORK), Image.BILINEAR))
    if rm.sum() < 20 or (pm >= 128).sum() < 20:
        return {"scale": 1.0, "tx": 0.0, "ty": 0.0, "iou": 0.0}
    pim = Image.fromarray(pm)
    ys, xs = np.nonzero(pm >= 128)
    ry, rx = np.nonzero(rm)
    s = math.sqrt(rm.sum() / (pm >= 128).sum())
    c = WORK / 2.0
    tx = (rx.mean() - c) - (xs.mean() - c) * s
    ty = (ry.mean() - c) - (ys.mean() - c) * s

    def score(s_: float, tx_: float, ty_: float) -> float:
        return _iou(np.asarray(_warp(pim, WORK, s_, tx_, ty_, Image.BILINEAR)) >= 128, rm)

    best = score(s, tx, ty)
    step_s, step_t = 0.04, 6.0
    while step_s > 0.002:
        improved = True
        while improved:
            improved = False
            for ds, dx, dy in ((step_s, 0, 0), (-step_s, 0, 0), (0, step_t, 0), (0, -step_t, 0), (0, 0, step_t), (0, 0, -step_t)):
                cand = (s * (1 + ds), tx + dx, ty + dy)
                v = score(*cand)
                if v > best + 1e-5:
                    best, s, tx, ty, improved = v, cand[0], cand[1], cand[2], True
        step_s, step_t = step_s / 2, step_t / 2
    tx, ty = tx / k, ty / k
    full = np.asarray(_warp(Image.fromarray((_pad_to(pic_mask, size) * 255).astype(np.uint8)), size, s, tx, ty, Image.BILINEAR)) >= 128
    return {"scale": float(s), "tx": float(tx), "ty": float(ty), "iou": _iou(full, render_mask)}


def _pad_to(mask: np.ndarray, size: int) -> np.ndarray:
    m = _pad_square(mask)
    if m.shape[0] != size:
        m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)) >= 128
    return m


def _frame_camera(mesh: dict[str, np.ndarray], yaw: float, pic_extent_px: float, size: int, tilt: float = 0.0,
                  lens: float | None = None) -> face.Camera:
    """A camera whose render has the figure about as many pixels across as the picture does, so the picture is hardly
    resampled and sharpness compares at one scale. lens None is orthographic; a focal length (mm) a pinhole camera
    standing back by the distance that frames the scale (the eye is kept outside the model: at least 1.2 times its radius from the centre)."""
    v = mesh["verts"]
    lo, hi = v.min(0), v.max(0)
    centre = (lo + hi) / 2
    cam0 = face.Camera(target=centre, yaw_deg=yaw, scale=float(np.linalg.norm(hi - lo)) * 1.5, size=size, tilt_deg=tilt, lens_mm=lens)
    p, _ = cam0.project(v)
    ext = float(max(np.ptp(p[:, 0]), np.ptp(p[:, 1])))
    scale = cam0.scale * ext / max(pic_extent_px, 1.0)
    # never let the figure leave the frame
    scale = max(scale, cam0.scale * ext / (size * 0.96))
    if lens is not None:
        # a pinhole stands back at scale * lens / 36 (face.Camera.distance): at least 1.2 times the model's radius from
        # its centre, so the eye is never inside the model (a short lens at a figure-filling scale put it inside)
        radius = float(np.linalg.norm(hi - lo)) / 2.0
        scale = max(scale, (1.2 * radius) * 36.0 / float(lens))
    return face.Camera(target=centre, yaw_deg=yaw, scale=scale, size=size, tilt_deg=tilt, lens_mm=lens)


# --- the measures --------------------------------------------------------------------------------------------


def _ssim(a: np.ndarray, b: np.ndarray, region: np.ndarray, sigma: float = 1.5) -> float:
    """Mean structural similarity of two lightness images (0..1) over region (Gaussian window, standard constants)."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_a, mu_b = face.blur(a, sigma), face.blur(b, sigma)
    saa = face.blur(a * a, sigma) - mu_a * mu_a
    sbb = face.blur(b * b, sigma) - mu_b * mu_b
    sab = face.blur(a * b, sigma) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    return float(m[region].mean())


def laplacian_variance(img: np.ndarray, region: np.ndarray) -> float:
    """Variance of the 4-neighbour Laplacian of the lightness (0..1) inside region."""
    lum = face.luminance(img)
    p = np.pad(lum, 1, mode="edge")
    lap = 4 * lum - p[:-2, 1:-1] - p[2:, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:]
    return float(lap[region].var())


def compare(render: np.ndarray, render_mask: np.ndarray, pic: np.ndarray, pic_mask: np.ndarray, border: int = BORDER_PX) -> dict[str, Any]:
    """The picture-against-render measures over the overlap of both silhouettes, border pixels in. Both images are
    (S,S,3) floats 0..1 in one frame."""
    overlap = face.erode(render_mask & pic_mask, border)
    size = render.shape[0]
    out: dict[str, Any] = {"overlap_px": int(overlap.sum()), "overlap_share": round(float(overlap.sum() / max(render_mask.sum(), 1)), 3)}
    if overlap.sum() < 200:
        out.update({"ssim": None, "delta_e": None, "delta_l": None, "sharpness_ratio": None})
        return out
    out["ssim"] = round(_ssim(face.luminance(render), face.luminance(pic), overlap), 4)
    sigma = LOWPASS_FRAC * size
    a = face.masked_blur(face.to_lab(render), overlap, sigma)
    b = face.masked_blur(face.to_lab(pic), overlap, sigma)
    d = a - b
    out["delta_e"] = round(float(np.sqrt((d ** 2).sum(axis=2))[overlap].mean()), 2)
    out["delta_l"] = round(float(d[..., 0][overlap].mean()), 2)          # negative: the render is darker than the picture
    out["delta_chroma"] = round(float(np.hypot(d[..., 1], d[..., 2])[overlap].mean()), 2)
    vp = laplacian_variance(pic, overlap)
    vr = laplacian_variance(render, overlap)
    out["sharpness_ratio"] = round(vr / vp, 3) if vp > 1e-12 else None
    return out


def texels_per_metre(mesh: dict[str, np.ndarray], tex: np.ndarray, cover: np.ndarray | None = None) -> float:
    """Texels per metre of model surface: the atlas's covered texels over the model's surface area, square-rooted (the
    texel side of an evenly spread atlas). cover: uv_cover(mesh, tex.shape[0]), when the caller has it."""
    v, f = mesh["verts"], mesh["faces"]
    tri = v[f]
    area = float(0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum())
    cover = uv_cover(mesh, tex.shape[0]) if cover is None else cover
    return float((cover.sum() / max(area, 1e-12)) ** 0.5)


def density_sharpness(render: np.ndarray, render_mask: np.ndarray, pic: np.ndarray, pic_mask: np.ndarray,
                      px_per_metre: float, texel_m: float, border: int = BORDER_PX) -> float | None:
    """The render's Laplacian variance over that of the picture blurred to the texture's texel size (a box filter one texel
    wide, then back up), inside the overlap of both silhouettes; capped at 1. A texture that keeps every detail its size
    allows scores 1; a copy blurred further than the texels scores less. Sharper than the texel grid is not softness,
    so it is not rewarded beyond 1. None when there is no overlap or the reference has no detail."""
    overlap = face.erode(render_mask & pic_mask, border)
    if overlap.sum() < 200:
        return None
    k = max(1.0, px_per_metre / max(texel_m, 1e-12))
    size = pic.shape[0]
    small = max(8, int(round(size / k)))
    box = Image.fromarray(face.to_uint8(pic)).resize((small, small), Image.BOX)
    ref = np.asarray(box.resize((size, size), Image.BICUBIC), dtype=np.float64) / 255.0
    vref = laplacian_variance(ref, overlap)
    if vref <= 1e-12:
        return None
    return round(min(1.0, laplacian_variance(render, overlap) / vref), 3)


# --- the score ----------------------------------------------------------------------------------------------


def _picture_camera(mesh: dict[str, np.ndarray], pic_mask: np.ndarray, yaw: float, size: int, tilt: float, lens: float | None) -> face.Camera:
    ys, xs = np.nonzero(pic_mask)
    extent = float(max(np.ptp(xs), np.ptp(ys)) + 1) * size / max(pic_mask.shape[:2])
    return _frame_camera(mesh, yaw, extent, size, tilt, lens)


def _turn_fit(mesh: dict[str, np.ndarray], pic_mask: np.ndarray, yaw: float, size: int, tilt: float, lens: float | None) -> dict[str, Any]:
    """How well a turn's outline fits the picture's, without drawing the turn: the part of _front_candidate the search
    decides by, and its fit."""
    from . import srcproject

    cam = _picture_camera(mesh, pic_mask, yaw, size, tilt, lens)
    fit = fit_silhouette(_pad_to(_pad_square(pic_mask), size), srcproject.outline(mesh, cam))
    return {"yaw": yaw, "tilt": tilt, "lens": lens, "silhouette_iou": round(fit["iou"], 4), "fit": fit}


def _front_candidate(mesh: dict[str, np.ndarray], tex: np.ndarray, pic: np.ndarray, pic_mask: np.ndarray, yaw: float, size: int,
                     want_images: bool, tilt: float = 0.0, lens: float | None = None, texel_m: float | None = None,
                     fit: dict[str, float] | None = None) -> dict[str, Any]:
    """Every measure of one turn. fit: the turn's own silhouette fit when _turn_fit has made it."""
    cam = _picture_camera(mesh, pic_mask, yaw, size, tilt, lens)
    r = face.render_view(mesh, tex, cam, background=0.5)
    pic_sq = _pad_square(pic)
    mask_sq = _pad_square(pic_mask)
    if fit is None:
        fit = fit_silhouette(_pad_to(mask_sq, size), r["mask"])
    img = Image.fromarray(face.to_uint8(pic_sq)).resize((size, size), Image.LANCZOS) if pic_sq.shape[0] != size else Image.fromarray(face.to_uint8(pic_sq))
    warped = np.asarray(_warp(img, size, fit["scale"], fit["tx"], fit["ty"], Image.BICUBIC), dtype=np.float64) / 255.0
    wmask = np.asarray(_warp(Image.fromarray((_pad_to(mask_sq, size) * 255).astype(np.uint8)), size, fit["scale"], fit["tx"], fit["ty"], Image.BILINEAR)) >= 128
    # Both sides at 8 bits, as a texture or a picture on disk is: float rendering would show less quantisation noise than the picture.
    r["image"] = face.to_uint8(r["image"]).astype(np.float64) / 255.0
    m = compare(r["image"], r["mask"], warped, wmask)
    if texel_m:
        m["density_sharpness_ratio"] = density_sharpness(r["image"], r["mask"], warped, wmask, size / cam.scale, texel_m)
    res = {"yaw": yaw, "tilt": tilt, "lens": lens, "silhouette_iou": round(fit["iou"], 4), "fit_scale": round(fit["scale"], 3), "fit_shift_px": [round(fit["tx"], 1), round(fit["ty"], 1)], **m}
    if want_images:
        res["_images"] = {"render": r["image"], "picture": warped, "render_mask": r["mask"], "picture_mask": wmask}
    return res


def score(glb: Path | str, picture: Path | str | np.ndarray | Image.Image, base_color: Path | str | None = None,
          yaw: float | str = "auto", views: bool = True, size: int = VIEW_SIZE, keep_images: bool = False,
          eye_base: Path | str | None = None) -> dict[str, Any]:
    """The fidelity of a textured GLB against its picture. yaw "auto" keeps the front camera when its silhouette fits the picture and otherwise
    searches the turns for the best silhouette fit (a three-quarter picture, a model not turned yet); a number fixes it. Returns the numbers (see the module text) plus the atlas and eight-view measures when views is true; with
    keep_images the render and the fitted picture come back under "_images" for a contact sheet. eye_base: the eyes'
    own picture, when they have one; the renders draw them, the texture measures stay the body's."""
    mesh = face.load_mesh(glb)
    if mesh is None:
        return {"error": "the model has no texture layout"}
    tex = load_texture(glb, base_color)
    if tex is None:
        return {"error": "the model has no base colour"}
    pic, pic_mask = load_picture(picture)
    if pic_mask.sum() < 100:
        return {"error": "the picture has no cut-out to compare against"}
    tried: dict[tuple[float, float, float | None], dict[str, Any]] = {}
    cover = uv_cover(mesh, tex.shape[0])  # read twice below: drawn once
    texel_m = texels_per_metre(mesh, tex, cover)
    seen, shown = glbparts.whole_model(glb, mesh, tex, eye_base)

    def run(y: float, t: float = 0.0, lens: float | None = None) -> dict[str, Any]:
        k = (float(y) % 360, float(t), lens)
        if k not in tried:
            # the first turn is most often the answer, so it is drawn at once
            tried[k] = (_turn_fit(seen, pic_mask, k[0], size, k[1], lens) if tried else
                        _front_candidate(seen, shown, pic, pic_mask, k[0], size, keep_images, k[1], lens, texel_m))
        return tried[k]

    def best_iou() -> float:
        return max(r["silhouette_iou"] for r in tried.values())

    if yaw != "auto":
        run(float(yaw))
    else:
        # A model that already faces the camera the way the picture does (what prep makes) is taken as it is. Otherwise
        # the eight 45 degree turns, then 15 degree steps around the best (a three-quarter picture sits between them).
        if run(0)["silhouette_iou"] < FRONT_IOU_OK:
            for y in range(45, 360, 45):
                run(y)
            top = max(tried.values(), key=lambda r: r["silhouette_iou"])["yaw"]
            for dy in (-30, -15, 15, 30):
                run(top + dy)
        if best_iou() < IOU_FIT_MIN:
            # the level camera does not line up: a picture drawn from above. The two best turns at each camera height,
            # then 15 degree steps around the best of those (a level fit that already lines up is never re-searched)
            level = sorted(tried.values(), key=lambda r: -r["silhouette_iou"])
            tops = [level[0]["yaw"]] + [r["yaw"] for r in level[1:] if _yaw_apart(r["yaw"], level[0]["yaw"]) >= 45][:1]
            for t in FIT_TILTS:
                for y in tops:
                    run(y, t)
            b = max(tried.values(), key=lambda r: r["silhouette_iou"])
            if b["tilt"]:
                for dy in (-15, 15):
                    run(b["yaw"] + dy, b["tilt"])
        if best_iou() < IOU_FIT_MIN:
            # still no fit: a picture drawn from nearly overhead or with a near camera. Steeper tilts on the 45 degree grid
            # turn nearest the best turn so far and on the turn opposite it (from overhead the front and back views differ
            # mainly in which end is at the top, and the level search does not tell them apart), then the two lenses on the
            # best steep pose, then 15 degree steps around the best.
            best_so_far = max(tried.values(), key=lambda r: r["silhouette_iou"])["yaw"]
            anchor = round(best_so_far / 45.0) * 45.0 % 360
            for t in WIDE_TILTS:
                for y in (anchor, (anchor + 180) % 360):
                    run(y, t)
            steep = [r for r in tried.values() if float(r.get("tilt") or 0.0) >= WIDE_TILTS[0] and r.get("lens") is None]
            if steep:
                s_best = max(steep, key=lambda r: r["silhouette_iou"])
                for lens in WIDE_LENSES:
                    run(s_best["yaw"], s_best["tilt"], lens)
            b = max(tried.values(), key=lambda r: r["silhouette_iou"])
            if _is_wide(b):
                for dy in (-15, 15):
                    run(b["yaw"] + dy, b["tilt"], b["lens"])
    refused: dict[str, Any] | None = None
    pool_from = [r for r in tried.values() if not _is_wide(r)]
    wide_fits = sorted((r for r in tried.values() if _is_wide(r) and r["silhouette_iou"] >= IOU_FIT_MIN),
                       key=lambda r: -r["silhouette_iou"])[:WIDE_EDGE_TRIES]
    if wide_fits:
        target = _edge_target(pic, pic_mask)
        for r in wide_fits:
            r["edge_term"] = round(_edge_term(seen, shown, target, r), 4)
            if r["edge_term"] >= EDGE_MIN:
                pool_from.append(r)
            elif refused is None:
                refused = {k: r[k] for k in ("yaw", "tilt", "lens", "silhouette_iou", "edge_term")}
        if any(_is_wide(r) for r in pool_from):
            refused = None
    top_iou = max(r["silhouette_iou"] for r in pool_from)
    # A boxy or round subject fits the silhouette at several turns: among the turns that fit about equally well, the one
    # whose low-pass colour agrees best with the picture wins. Of the further turns only those are drawn.
    pool = []
    for r in pool_from:
        if r["silhouette_iou"] >= top_iou - 0.03:
            c = r if "fit" not in r else _front_candidate(
                seen, shown, pic, pic_mask, r["yaw"], size, keep_images, r["tilt"], r["lens"], texel_m, r["fit"])
            pool.append({**c, "edge_term": r["edge_term"]} if "edge_term" in r else c)
    best = min(pool, key=lambda r: (r["delta_e"] if r.get("delta_e") is not None else 1e9))
    best["fit_ok"] = best["silhouette_iou"] >= IOU_FIT_MIN
    if refused:
        best["wide_fit_refused"] = refused
    out: dict[str, Any] = {k: v for k, v in best.items() if k != "_images"}
    out["triangles"] = int(len(mesh["faces"]))
    out["texture_px"] = int(tex.shape[0])
    out["atlas_used"] = round(float(cover.mean()), 3)
    out["real_detail_db"] = real_detail_db(tex, cover)
    out["brightness"] = round(float(face.luminance(tex)[cover].mean()), 4)
    if views:
        vs = view_sharpness(seen, shown)
        out["view_sharpness"] = {str(v["yaw"]): v["sharpness"] for v in vs}
        out["mean_sharpness"] = round(float(np.mean([v["sharpness"] for v in vs])), 3)
    if keep_images and "_images" in best:
        out["_images"] = best["_images"]
    return out


def _is_wide(r: dict[str, Any]) -> bool:
    """Whether a candidate needed a wider camera than the level, 15 and 30 degree orthographic ones."""
    return r.get("lens") is not None or float(r.get("tilt") or 0.0) > max(FIT_TILTS)


def _edge_target(pic: np.ndarray, pic_mask: np.ndarray) -> Any:
    from . import posesearch

    return posesearch.target(_pad_square(pic_mask).astype(np.float64), posesearch.REFINE_N, _pad_square(pic))


def _edge_term(mesh: dict[str, np.ndarray], tex: np.ndarray, target: Any, r: dict[str, Any]) -> float:
    """posesearch's inner-edge term (model creases and colour edges against the picture's edges, 0..1) at a candidate's
    turn, tilt and lens, on posesearch's own framing (bounds centre, 1.2 x the bounds diagonal)."""
    from . import posesearch

    v = mesh["verts"]
    lo, hi = v.min(0), v.max(0)
    p = posesearch.score_pose(mesh, target, (lo + hi) / 2, float(np.linalg.norm(hi - lo)) * 1.2,
                              (float(r["yaw"]), float(r["tilt"]), r.get("lens")), tex)
    return float(p.terms.get("edge", 0.0))


def _yaw_apart(a: float, b: float) -> float:
    d = abs(float(a) - float(b)) % 360
    return min(d, 360 - d)


# --- whether step 2 redrew the picture ------------------------------------------------------------------------

# The step 1 picture's outline against step 2's drawn front, each cropped to its figure and scaled to one height: below
# this, step 2 redrew the subject (a changed pose or a changed view), and a model built from the redrawn views is
# compared with the built-from picture when the step 1 picture does not line up.
REDRAWN_IOU = 0.85
OUTLINE_N = 128


def _outline(path: Path | str) -> np.ndarray | None:
    a = np.asarray(Image.open(path).convert("RGBA"))[..., 3] > ALPHA_OPAQUE
    ys, xs = np.nonzero(a)
    if len(xs) < 20:
        return None
    c = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    w = min(2 * OUTLINE_N, max(1, int(round(c.shape[1] * OUTLINE_N / c.shape[0]))))
    r = np.asarray(Image.fromarray((c * 255).astype(np.uint8)).resize((w, OUTLINE_N), Image.BILINEAR)) >= 128
    out = np.zeros((OUTLINE_N, 2 * OUTLINE_N), bool)
    x0 = (2 * OUTLINE_N - w) // 2
    out[:, x0:x0 + w] = r
    return out


def outline_overlap(a: Path | str, b: Path | str) -> float | None:
    """IoU of two cut-outs' outlines, each cropped to its figure, scaled to one height and centred (scale and shift free).
    None when either has no cut-out."""
    oa, ob = _outline(a), _outline(b)
    return None if oa is None or ob is None else round(_iou(oa, ob), 4)


# --- report-only quality checks --------------------------------------------------------------------------------


def fidelity_checks(result: dict[str, Any]) -> list[dict[str, Any]]:
    """texture_sharp and texture_colour_matches_picture from a score() result. When the render did not line up with the
    picture (silhouette IoU under IOU_FIT_MIN), has no overlap, or could not be made, a wrong fit would blame the
    texture for a misregistration, so neither number is judged; both checks come back as "not measured"
    (quality.not_measured) with the reason, never silently missing. Both are severity warn, so they are shown and never
    block a run."""
    from . import quality

    names = (("texture_sharp", "how sharp the colour texture is"),
             ("texture_colour_matches_picture", "whether the colours match the picture"))
    if result.get("error") or not result.get("fit_ok"):
        iou = result.get("silhouette_iou")
        refused = result.get("wide_fit_refused") if not result.get("error") else None
        if result.get("error"):
            why = "the model could not be drawn from the picture's side to compare with it"
        elif refused:
            why = (f"the model's outline lined up with the picture only from a steep or close camera, and the shapes inside "
                   f"it did not match the picture's (edge agreement {float(refused['edge_term']):.2f}, it needs "
                   f"{EDGE_MIN:.2f}), so it may be a different subject or side, and any difference would be the fit's "
                   f"fault, not the texture's")
        else:
            why = ("the model drawn from the picture's side did not line up with the picture"
                   + (f" (outline overlap {float(iou):.2f}, it needs {IOU_FIT_MIN:.2f})" if iou is not None else "")
                   + ", so any difference would be the fit's fault, not the texture's")
        return [quality.not_measured(i, what, why) for i, what in names]
    out: list[dict[str, Any]] = []
    ratio = result.get("density_sharpness_ratio")
    if "density_sharpness_ratio" not in result:
        # measured before the texture's texel size was taken into account: not judged, never judged on the raw ratio
        out.append(quality.not_measured(names[0][0], names[0][1], "this build was measured before the texture's size was counted; build the 3D model again"))
    elif ratio is not None:
        out.append(quality.check("texture_sharp", ratio >= SHARP_RATIO_MIN, ratio, SHARP_RATIO_MIN,
                                 vars={"ssim": result.get("ssim"), "iou": result.get("silhouette_iou"),
                                       "raw_sharpness_ratio": result.get("sharpness_ratio")}))
    else:
        out.append(quality.not_measured(names[0][0], names[0][1], "the picture and the model had no overlap to compare"))
    de = result.get("delta_e")
    if de is not None:
        out.append(quality.check("texture_colour_matches_picture", de <= DELTA_E_MAX, de, DELTA_E_MAX,
                                 vars={"delta_l": result.get("delta_l"), "delta_chroma": result.get("delta_chroma")}))
    else:
        out.append(quality.not_measured(names[1][0], names[1][1], "the picture and the model had no overlap to compare"))
    return out


STAGE_KEYS = ("yaw", "tilt", "lens", "edge_term", "wide_fit_refused", "silhouette_iou", "fit_ok", "ssim", "delta_e", "delta_l", "delta_chroma", "sharpness_ratio",
              "density_sharpness_ratio")


def measure_for_stage(glb: Path | str, picture: Path | str, base_color: Path | str | None = None,
                      eye_base: Path | str | None = None) -> dict[str, Any]:
    """The few numbers a stage keeps in its metrics (texture_fidelity) and builds the two report-only checks from;
    {"error": ...} when nothing could be measured. Never raises."""
    try:
        r = score(glb, picture, base_color, views=False, eye_base=eye_base)
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:200]}
    if r.get("error"):
        return {"error": r["error"]}
    return {k: r.get(k) for k in STAGE_KEYS}
