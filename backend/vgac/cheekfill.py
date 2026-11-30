"""The cheek surface no picture painted, filled with the painted skin around it and its shading.

The head views leave a strip of a cheek unpainted where no view sees it squarely (beside a lock of hair): it keeps the 3D
step's colour, which shows as a patch of another tone. The fill is measured on the layout the picture paint last ran on
and added to the base colour after every other pass has run, so no other pass sees it or reads it:

- zone: what the head picture's camera knows of the face (its outline, its cheeks, the model's hair and skin colour),
  found by MediaPipe's landmarks on the face region's own render;
- measure: the share of the cheeks no picture painted and how far its colour is from the painted cheek's; from MIN_GAP
  and LOOKS_APART up, the change to make per texel;
- apply: that change on the final base colour, less where the face pass painted.

Only texels the head picture sees inside the face outline change, and never the model's hair or glasses.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from . import face, imaging, lipmarks

MIN_GAP = 0.05    # the share of the cheeks left unpainted from which it is filled
LOOKS_APART = 8.0  # and the Lab distance (lightness half) between its middle colour and the painted cheek's: a gap of the
#                    cheek's own colour does not show, and is left as it is
HAIR_APART = 12.0  # Lab distance (lightness half) under which hair and skin colour cannot be told apart
FEATHER = 0.05    # of the face's width: how softly the fill ends inside the face outline
COS_SEEN = 0.1    # a texel counts as cheek only when the head picture sees it better than this
MIN_SKIN = 200    # painted skin texels needed to carry a colour from
LAB_W = np.array([0.5, 1.0, 1.0])
FACE_WEIGHT_FILE = "face_weight.png"  # written by the face pass into its folder: where it painted


def zone(view: dict[str, Any], info: dict[str, Any]) -> dict[str, Any]:
    """In the face region's picture (view, info of face.find_face): "oval", the face outline feathered inward, "cheeks",
    the cheeks, and "colours", the model's hair and skin colours (Lab) when they differ enough to tell apart. Nothing
    without landmarks round the nose."""
    lp = lipmarks.find(view["image"])
    if lp is None or not lp.get("outline"):
        return {}
    size = view["image"].shape[0]
    drawn = Image.new("L", (size, size), 0)
    ImageDraw.Draw(drawn).polygon(lp["outline"], fill=1)
    oval = np.asarray(drawn, dtype=np.float64)
    nx, ny = info["nose"]
    if not oval[ny, nx]:
        return {}
    soft = face.blur(oval, max(2.0, FEATHER * float(info["width_px"])))
    cheeks = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(cheeks)
    for ring in lp["cheeks"]:
        draw.polygon(ring, fill=1)
    out: dict[str, Any] = {"oval": np.clip(soft * 2.0 - 1.0, 0.0, 1.0) * info["region"],
                           "cheeks": np.asarray(cheeks, dtype=np.float64)}
    hair = face.hair_colour_above(face.to_lab(view["image"]), view["mask"], info["region"], info["nose"], info["box"])
    skin = np.array(info["skin"], dtype=np.float64)
    if hair is not None and np.linalg.norm((hair - skin) * LAB_W) >= HAIR_APART:
        out["colours"] = (hair, skin)
    return out


def measure(atlas: Any, tex: np.ndarray, composed: dict[str, Any]) -> dict[str, Any]:
    """On one layout, after srcproject.compose (composed) painted into tex: {gap_share, gap_apart, reason, delta}.
    gap_share is the share of the cheeks (as the head picture sees them, hair left out) no picture painted, gap_apart
    the Lab distance between the middle colour there and the painted cheek's; from MIN_GAP and LOOKS_APART, delta is the
    (T,T,3) change to the base colour that fills them, else None with the reason."""
    out: dict[str, Any] = {"gap_share": None, "gap_apart": None, "reason": None, "delta": None}
    zt = composed.get("zone")
    if not zt or "cheek" not in zt:
        return {**out, "reason": "no_face_landmarks"}
    if not zt["head_painted"].any():
        return {**out, "reason": "no_head_fit"}
    T = atlas.T
    paint, alpha, keep = composed["paint"], composed["alpha"], zt["keep"]
    weight = zt["cheek"] * ~atlas.is_gut * ~keep
    if weight.sum() <= 0:
        return {**out, "reason": "no_cheek"}
    out["gap_share"] = round(float(weight[alpha < 0.5].sum() / weight.sum()), 4)
    if out["gap_share"] < MIN_GAP:
        return {**out, "reason": "small_gap"}
    kept = tex.reshape(-1, 3)[atlas.idx]
    now = composed["base_color"].reshape(-1, 3)[atlas.idx]
    unpainted, painted = (weight > 0) & (alpha < 0.5), (weight > 0) & (alpha > 0.95)
    if not painted.any():
        return {**out, "reason": "no_painted_cheek"}
    middle = [np.median(face.to_lab(now[at][None])[0], axis=0) for at in (unpainted, painted)]
    out["gap_apart"] = round(float(np.linalg.norm((middle[0] - middle[1]) * LAB_W)), 1)
    if out["gap_apart"] < LOOKS_APART:
        return {**out, "reason": "looks_the_same"}
    # where to fill: inside the face outline, not hair or glasses, and not where finish already filled
    done = zt.get("fill", zt["face"]) * ~keep
    gap = zt["face"] * zt["oval"] * ~keep * ~atlas.is_gut * (1.0 - done) * (alpha < 1.0)
    if "under" in zt:
        gap = gap * (1.0 - zt["under"])
    colours = zt.get("colours")
    if colours is not None:  # nor where the model's colour is nearer its hair's than its skin's (hair left unmarked)
        at = np.flatnonzero(gap > 0)
        lab = face.to_lab(kept[at][None])[0]
        d_hair, d_skin = (np.linalg.norm((lab - np.asarray(c)) * LAB_W, axis=1) for c in colours)
        gap[at[d_hair < d_skin]] = 0.0
    skin = (alpha > 0.5) & ~atlas.is_gut & (zt["face"] > 0.5) & ~keep
    if skin.sum() < MIN_SKIN or not (gap > 0).any():
        return {**out, "reason": "no_painted_skin"}
    from . import srcproject  # srcproject imports this module

    # only skin of the face's own colour is carried in, so hair painted next to the gap does not spread into it
    lab = face.to_lab(paint[skin][None])[0]
    near = np.linalg.norm((lab - np.median(lab, axis=0)) * LAB_W, axis=1) < srcproject.SKIN_TOL
    skin[np.flatnonzero(skin)[~near]] = False
    # only the places to fill and the skin carried into them take part: shaded_fill's grids span what it is given
    at = np.flatnonzero((gap > 0) | skin)
    near_field, near_reach = srcproject.shaded_fill(SimpleNamespace(pos=atlas.pos[at]), paint[at], skin[at])
    field, took = np.zeros_like(paint), np.zeros_like(alpha)
    field[at], took[at] = near_field, gap[at] * (near_reach > 0.05)
    filled = field * (1.0 - alpha[:, None]) + paint * alpha[:, None]
    delta = np.zeros((T * T, 3), dtype=np.float32)
    delta[atlas.idx] = (filled - now) * took[:, None]
    delta[atlas.idx[atlas.is_gut]] = 0.0
    delta = imaging.dilate(delta.reshape(T, T, 3), atlas.cover, imaging.dilation_px(T))  # the margin follows its island
    return {**out, "delta": delta}


def apply(base_color: Path, delta: np.ndarray, face_weight: Path | None, out_png: Path) -> int:
    """base_color with the change `delta` added, less where the face pass painted (face_weight: its 8-bit weight map),
    written to out_png. Returns how many texels changed (0: nothing written)."""
    img = face.read_rgb(base_color)
    T = img.shape[0]
    d = delta
    if d.shape[0] != T:  # a base colour enlarged for the face pass: texel for texel, so nothing spreads past its texels
        pick = np.minimum((np.arange(T) * d.shape[0]) // T, d.shape[0] - 1)
        d = d[pick][:, pick]
    if face_weight is not None and Path(face_weight).is_file():
        w = np.asarray(Image.open(face_weight).convert("L").resize((T, T), Image.NEAREST), dtype=np.float64) / 255.0
        d = d * (1.0 - w)[..., None]
    new = np.clip(img + d, 0.0, 1.0)
    changed = int((face.to_uint8(new) != face.to_uint8(img)).any(axis=2).sum())
    if changed:
        face.save_rgb(new, out_png)
    return changed
