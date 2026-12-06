"""The face after the finished-model even-light pass (vgac/evenfinish.py): did the pass soften or recolour it?

The face pass (stages/face_detail.py) reads the face's sharpness and its match to the picture before the pass runs, so a face
the pass softens or tints went unseen. measure() looks at the same face region, in the same head view, on the base colour just
before the pass and on the one it made, and records:

  sharp_ratio  the face's fine detail after over before (face.sharpness); 1.0 unchanged, under 1 softer
  shift        how far the face's average colour moved, in Lab with lightness counted half (as face.hair_and_skin), so an
               even-out of the light is not counted as a recolour but a change of hue or saturation is
  match        face.feature_match of the face after against before (1 the same features, 0 none of them)

check() turns the record into the warn check face_after_light. Both are read on the model's own picture of the face, the colour
the face pass left, so "against the picture" is the picture the face was painted from. Never raises: no face found gives None
and no check.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import face

CHECK = "face_after_light"
SHARP_MIN = 0.85   # the face's fine detail after the pass over before; softer than this fails
SHIFT_MAX = 6.0    # Lab distance (lightness counted half) the face's average colour may move
MATCH_MIN = 0.75   # features after against before
LIGHT_WEIGHT = 0.5  # lightness counts half in the colour distance


def _lab(img: np.ndarray) -> np.ndarray:
    import cv2  # noqa: PLC0415

    return cv2.cvtColor(np.clip(img, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2LAB).astype(np.float64)


def shift_of(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """The Lab distance between the average colours of two pictures inside mask (lightness counted LIGHT_WEIGHT)."""
    if int(mask.sum()) < 50:
        return 0.0
    d = _lab(a)[mask].mean(axis=0) - _lab(b)[mask].mean(axis=0)
    return float(np.sqrt((LIGHT_WEIGHT * d[0]) ** 2 + d[1] ** 2 + d[2] ** 2))


def compare(before: np.ndarray, after: np.ndarray, region: np.ndarray) -> dict[str, Any]:
    """The three measures on two renders of one head view and the face region. -> {sharp_ratio, shift, match}."""
    sb, sa = face.sharpness(before, region), face.sharpness(after, region)
    inner = face.erode(region, 4)
    inner = inner if int(inner.sum()) >= 50 else region
    return {"sharp_ratio": round(sa / sb, 3) if sb > 0 else None, "shift": round(shift_of(after, before, inner), 2),
            "match": round(float(face.feature_match(after, before, region)), 3)}


def measure(glb: Path | str, before: Path | str, after: Path | str, head_yaw: float = 0.0) -> dict[str, Any] | None:
    """compare() on a model's face seen from where it looks (head_yaw, the face pass's), with the base colour before the pass
    and after it. -> {sharp_ratio, shift, match, yaw}, or None when the face is not found."""
    from . import facemarks, glbparts, srcproject  # noqa: PLC0415

    tok = facemarks.use_local()
    try:
        pic_b, pic_a = face.read_rgb(before), face.read_rgb(after)
        if pic_b.shape != pic_a.shape:
            return None
        doc = glbparts.read(glb)
        ps = glbparts.parts(doc)
        if len(ps) > 1:
            first = 0 if any(q["material"] == 0 for q in ps) else ps[0]["material"]
            whole_b = glbparts.model(doc, ps, {first: pic_b} if first is not None else None)
            whole_a = glbparts.model(doc, ps, {first: pic_a} if first is not None else None)
            mesh, pic_b, pic_a = whole_b["mesh"], whole_b["picture"], whole_a["picture"]
        else:
            mesh = face.load_mesh(glb)
        if mesh is None:
            return None
        zone = srcproject.face_zone(mesh, pic_b, float(head_yaw))
        if not zone.get("found"):
            return None
        view_a = face.render_view(mesh, pic_a, zone["cam"])
        rec = compare(zone["view"]["image"], view_a["image"], zone["info"]["region"])
        return {**rec, "yaw": round(float(head_yaw), 1)}
    except Exception:  # noqa: BLE001  (a metric, never a reason to fail a stage)
        return None
    finally:
        facemarks.done_local(tok)


def verdict(record: dict[str, Any] | None) -> str | None:
    """Why the face failed: "softer", "recoloured" or "features", else None. Nothing without a measured record."""
    if not record or record.get("sharp_ratio") is None:
        return None
    if float(record["sharp_ratio"]) < SHARP_MIN:
        return "softer"
    if float(record.get("shift") or 0.0) > SHIFT_MAX:
        return "recoloured"
    if float(record.get("match") if record.get("match") is not None else 1.0) < MATCH_MIN:
        return "features"
    return None


def check(record: dict[str, Any] | None) -> list[dict[str, Any]]:
    """face_after_light (warn) from measure()'s record; nothing when the face was not measured around the pass."""
    from . import quality  # noqa: PLC0415

    why = verdict(record)
    if not record or record.get("sharp_ratio") is None:
        return []
    value, limit = {"softer": (record["sharp_ratio"], SHARP_MIN), "recoloured": (record["shift"], SHIFT_MAX),
                    "features": (record["match"], MATCH_MIN)}.get(why or "", (record["sharp_ratio"], SHARP_MIN))
    return [quality.check(CHECK, why is None, round(float(value), 3), limit, vars={"reason": why})]
