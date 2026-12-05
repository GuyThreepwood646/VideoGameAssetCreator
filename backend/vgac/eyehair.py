"""Hair growing from the skin by the eyes: a raised lock beside or over an eye whose hair colour does not reach the scalp.

The 3D builder can grow a lock of hair out of the temple or brow surface rather than from the hair mass. When the picture
paint gives the skin round its root the face's colour, the lock reads as hair sprouting from the skin. On the finished
model, in the picture paint's head view (srcproject.face_zone): hair-coloured pixels (nearer the hair colour than the
skin, Lab with lightness counted half, as face.hair_and_skin) that stand in front of the face (srcproject.proud_of_face),
within REACH eye gaps of either eye. A connected piece of them counts when its hair colour is not joined (8-connected in
the picture) to the scalp, it has an edge of its own (a depth step of STEP_M per pixel on or next to it: sculpted brows and
the nose are smooth) and it reaches below the brows. The value is the area of the counted pieces over the eye gap squared.

measure() reads a finished build; check() turns the record into the warn check. Never raises: no face, no eyes or no hair
colour gives None, and the check is then not made.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import face

CHECK = "hair_grows_from_skin"
PERSON_M = 1.8  # lengths are read on the model scaled to this height
REACH = 0.6  # eye gaps round each eye
SCALP_BAND = 0.15  # the scalp: the top of the head's rows down this share of the way to the nose tip
STEP_M = 0.002  # a depth jump per pixel that is the edge of a piece standing in front (face_detail.EYE_COVER_STEP_M)
BROW_SHARE = 0.1  # eye gaps above the eyes: a counted piece reaches below this line
LIMIT = 0.005  # area over the eye gap squared: a few pixels pass, a whole lock cut from the hair does not


def lone_hair(view: dict[str, Any], info: dict[str, Any], hair_lab: Any, eyes: Any, proud: np.ndarray) -> dict[str, Any]:
    """The measure on one head view. view: face.render_view's result; info: face.find_face's (skin, nose); hair_lab: the
    hair colour; eyes: the two eye points in the view; proud: srcproject.proud_of_face for the view.
    -> {value, pixels, pieces, gap_px, mask (S,S) bool}."""
    import cv2  # noqa: PLC0415

    mask = view["mask"]
    eyes = np.asarray(eyes, dtype=np.float64)[:2]
    gap = float(np.linalg.norm(eyes[1] - eyes[0]))
    lab = face.to_lab(np.clip(view["image"], 0.0, 1.0))
    k = np.array([0.5, 1.0, 1.0])
    hairc = mask & (np.linalg.norm((lab - np.asarray(hair_lab, dtype=np.float64)) * k, axis=-1)
                    < np.linalg.norm((lab - np.asarray(info["skin"], dtype=np.float64)) * k, axis=-1))
    S = mask.shape[0]
    Y, X = np.mgrid[0:S, 0:S]
    near = np.min(np.stack([np.hypot(X - e[0], Y - e[1]) for e in eyes]), axis=0) < REACH * gap
    rows = np.nonzero(mask.any(axis=1))[0]
    top = int(rows.min()) if len(rows) else 0
    scalp = mask & (Y < top + SCALP_BAND * (float(info["nose"][1]) - top))
    _, lbl = cv2.connectedComponents(hairc.astype(np.uint8), connectivity=8)
    ids = np.unique(lbl[scalp & hairc])
    joined = np.isin(lbl, ids[ids > 0])
    z = np.where(mask, view["raster"]["z"], np.nan)
    step = np.zeros(mask.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        step[:, :-1] |= np.abs(np.diff(z, axis=1)) >= STEP_M
        step[:-1, :] |= np.abs(np.diff(z, axis=0)) >= STEP_M
    edge = face.dilate_mask(step, 2)
    brow_line = float(np.min(eyes[:, 1])) - BROW_SHARE * gap
    lone = hairc & proud & near & ~joined
    n, pl = cv2.connectedComponents(lone.astype(np.uint8), connectivity=8)
    out = np.zeros(mask.shape, dtype=bool)
    pieces = 0
    for i in range(1, n):
        piece = pl == i
        if (piece & edge).any() and (Y[piece] > brow_line).any():
            out |= piece
            pieces += 1
    px = int(out.sum())
    return {"value": round(px / max(gap, 1.0) ** 2, 4), "pixels": px, "pieces": pieces, "gap_px": round(gap, 1), "mask": out}


def measure(glb: Path | str, texture: Path | str, head_yaw: float = 0.0) -> dict[str, Any] | None:
    """lone_hair() on a finished model and its base colour, seen from where its face looks (head_yaw, the face pass's).
    -> {value, pixels, pieces, gap_px, yaw}, or None when the face, its eyes or a hair colour is not found."""
    from . import facemarks, glbparts, srcproject  # noqa: PLC0415

    tok = facemarks.use_local()
    try:
        picture = face.read_rgb(texture)
        doc = glbparts.read(glb)
        ps = glbparts.parts(doc)
        if len(ps) > 1:
            # several parts: one model, each material's own colours (texture is the first material's)
            first = 0 if any(q["material"] == 0 for q in ps) else ps[0]["material"]
            whole = glbparts.model(doc, ps, {first: picture} if first is not None else None)
            mesh, picture = whole["mesh"], whole["picture"]
        else:
            mesh = face.load_mesh(glb)
        if mesh is None:
            return None
        v = mesh["verts"]
        lo, hi = v.min(axis=0), v.max(axis=0)
        if hi[1] - lo[1] <= 0:
            return None
        mesh = {**mesh, "verts": (v - np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])) * (PERSON_M / (hi[1] - lo[1]))}
        zone = srcproject.face_zone(mesh, picture, float(head_yaw))
        if not zone.get("found"):
            return None
        view, info = zone["view"], zone["info"]
        seg = face.hair_and_skin(view["image"], view["image"], info, view["mask"])
        if seg.get("hair_lab") is None:
            return None
        marks = facemarks.points(view["image"])
        if not marks or len(marks.get("eyes") or []) < 2:
            return None
        rec = lone_hair(view, info, seg["hair_lab"], marks["eyes"], srcproject.proud_of_face(view, zone["cam"]))
        rec.pop("mask")
        return {**rec, "yaw": round(float(head_yaw), 1)}
    except Exception:  # noqa: BLE001  (a metric, never a reason to fail a stage)
        return None
    finally:
        facemarks.done_local(tok)


def check(record: dict[str, Any] | None) -> list[dict[str, Any]]:
    """hair_grows_from_skin (warn) from measure()'s record; nothing when the head was not measured."""
    from . import quality  # noqa: PLC0415

    value = (record or {}).get("value")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return []
    return [quality.check(CHECK, float(value) <= LIMIT, round(float(value), 4), LIMIT, vars={"pieces": int(record.get("pieces") or 0)})]
