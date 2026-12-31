"""Lip points: both mouth corners, the middle of the upper and the lower lip and the inner opening, found on a face
picture, for measuring how far the model's mouth is from the picture's.

facemarks.py asks the ComfyUI MediaPipe nodes, but those return masks only (MediaPipeFaceLandmarker's outputs are
FACE_LANDMARKS and BOUNDING_BOX, which no node turns into numbers; the lips come out as a mask, and the face pass reduces
it to a centroid). So the points come from the `mediapipe` Python package (Apache-2.0, CPU) and its face landmarker
model, kept in the project at runtime/models/face_landmarker.task (or the path in VGAC_FACE_LANDMARKER). Without the
package or the model, find() returns None.

Points are dicts of pixel coordinates (x right, y down): left and right (the corners, left = smaller x), upper and
lower (the outer lips' middle, top of the upper and bottom of the lower), inner_upper and inner_lower (the lips'
inner edges in the middle), opening_px (their gap, 0 when closed), line_y (the lip line, between the inner edges), eye_mid
and eye_px (the eyes' middle and distance), face_w (the face contour's width), outline (the face contour's points in
order), cheeks (the corners of four patches of cheek) and how.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

# indices of MediaPipe's 478-point face mesh
CORNER_A, CORNER_B = 61, 291
UPPER_OUTER, LOWER_OUTER = 0, 17
UPPER_INNER, LOWER_INNER = 13, 14
EYE_A = (33, 133)  # outer and inner corner of one eye
EYE_B = (362, 263)
FACE_A, FACE_B = 234, 454
FACE_OUTLINE = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,  # round the face,
                152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)     # from the brow
CHEEKS = ((116, 117, 118, 119, 100, 142, 203, 206, 207, 187, 123), (345, 346, 347, 348, 329, 371, 423, 426, 427, 411, 352),
          (123, 187, 207, 216, 212, 202, 210, 169, 135, 138, 215, 177, 147),   # upper, then lower, on each side
          (352, 411, 427, 436, 432, 422, 430, 394, 364, 367, 435, 401, 376))

MODEL_NAME = "face_landmarker.task"
RETRY_SECONDS = 60.0  # after a failed load, try again this long after; a failure is never kept for the process's life
log = logging.getLogger(__name__)
_landmarker: Any = None
_failed_at: float | None = None
_last_error: str | None = None
_lock = threading.Lock()  # one load at a time, and one detect at a time (the landmarker is shared across job threads)


def model_path() -> Path:
    env = os.environ.get("VGAC_FACE_LANDMARKER")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "runtime" / "models" / MODEL_NAME


# --- pure functions -------------------------------------------------------------------------------------------


def from_mesh_points(P: np.ndarray) -> dict[str, Any]:
    """Lip points from a face mesh's pixel coordinates P (>= 468, 2) (MediaPipe's numbering)."""
    P = np.asarray(P, dtype=np.float64)
    a, b = P[CORNER_A], P[CORNER_B]
    left, right = (a, b) if a[0] <= b[0] else (b, a)
    iu, il = P[UPPER_INNER], P[LOWER_INNER]
    eye_a = P[list(EYE_A)].mean(axis=0)
    eye_b = P[list(EYE_B)].mean(axis=0)
    ea, eb = sorted([eye_a, eye_b], key=lambda p: p[0])
    return {
        "left": _pt(left), "right": _pt(right), "upper": _pt(P[UPPER_OUTER]), "lower": _pt(P[LOWER_OUTER]),
        "inner_upper": _pt(iu), "inner_lower": _pt(il), "opening_px": float(max(0.0, il[1] - iu[1])),
        "line_y": float((iu[1] + il[1]) / 2), "eye_mid": _pt((ea + eb) / 2), "eye_px": float(np.linalg.norm(eb - ea)),
        "face_w": float(np.linalg.norm(P[FACE_B] - P[FACE_A])), "how": "mediapipe",
        "eyes": [_pt(ea), _pt(eb)], "mouth": _pt([(left[0] + right[0]) / 2, (P[UPPER_OUTER][1] + P[LOWER_OUTER][1]) / 2]),
        "outline": [_pt(P[i]) for i in FACE_OUTLINE], "cheeks": [_around(P[list(ring)]) for ring in CHEEKS],
    }


def _around(pts: np.ndarray) -> list[tuple[float, float]]:
    """pts in order of their angle round their middle (a simple polygon of them)."""
    c = pts.mean(axis=0)
    return [_pt(p) for p in pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]]


def _pt(p: Any) -> tuple[float, float]:
    return (float(p[0]), float(p[1]))


def width_px(lp: dict[str, Any]) -> float:
    return float(abs(lp["right"][0] - lp["left"][0]))


# --- MediaPipe ------------------------------------------------------------------------------------------------


def available() -> bool:
    return _get_landmarker() is not None


def _get_landmarker() -> Any:
    """The shared MediaPipe face landmarker, or None (package or model missing, or the load failed). A failed load is
    logged with its reason and tried again after RETRY_SECONDS, so one bad moment does not take the processor finder
    away for the life of the backend."""
    global _landmarker, _failed_at, _last_error
    with _lock:
        if _landmarker is not None:
            return _landmarker
        if _failed_at is not None and time.monotonic() - _failed_at < RETRY_SECONDS:
            return None
        path = model_path()
        try:
            from mediapipe.tasks import python as mpt
            from mediapipe.tasks.python import vision

            opts = vision.FaceLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_buffer=path.read_bytes()),
                running_mode=vision.RunningMode.IMAGE, num_faces=1,
                min_face_detection_confidence=0.2, min_face_presence_confidence=0.2, min_tracking_confidence=0.2)
            _landmarker = vision.FaceLandmarker.create_from_options(opts)
            _failed_at, _last_error = None, None
        except Exception as exc:  # noqa: BLE001  (package or model missing, or a failed load: callers fall back)
            _landmarker, _failed_at = None, time.monotonic()
            _last_error = f"{type(exc).__name__}: {exc}"[:300]
            log.warning("face landmarker did not load from %s: %s", path, _last_error)
        return _landmarker


def last_error() -> str | None:
    """Why the last load of the face landmarker failed, or None."""
    return _last_error


def find(img: np.ndarray) -> dict[str, Any] | None:
    """Lip points of the one face in img ((H, W, 3) floats 0..1 or uint8), or None (no package, no model, no face)."""
    lm = _get_landmarker()
    if lm is None:
        return None
    import mediapipe as mp

    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    arr = np.ascontiguousarray(arr[..., :3])
    with _lock:
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=arr))
    if not res.face_landmarks:
        return None
    h, w = arr.shape[:2]
    P = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]])
    return from_mesh_points(P)
