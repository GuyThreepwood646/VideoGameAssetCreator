"""Where a character's head is, found from the eyes and not from the top of the mesh.

Long hair or a ponytail drags a centre taken from the head's points backwards, and a circle drawn round it then leaves
the face out. The two eyes do not move with the hair: the skull's centre line stands BACK eye spacings behind the middle
of them, and every size here is in eye spacings (about 6.3 cm on an adult).

    head_frame      from the two eye points on the mesh and the face's direction
    head_radial     per surface point, 1 near the skull's centre line and 0 away from it, at any height
    head_region     per surface point, 1 on the head and 0 off it
Each returns None when the eyes are not known; nothing is guessed from the mesh.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import face

BACK = 1.35                 # skull centre line behind the middle of the eyes
RADIUS_IN, RADIUS_OUT = 2.2, 2.9
BELOW_IN, BELOW_OUT = 2.2, 2.7      # below eye height: on the head down to here, off it from here


@dataclass
class HeadFrame:
    centre: np.ndarray      # (x, z) of the vertical skull centre line
    eye_y: float
    spacing: float          # between the eyes
    yaw_deg: float          # the way the face looks, as face.Camera turns (0: +Z)


def head_frame(eyes: np.ndarray | None, yaw_deg: float) -> HeadFrame | None:
    """eyes: the two eye points on the mesh (2, 3), for instance read off the painter's placed front head picture;
    yaw_deg: that picture's camera turn."""
    if eyes is None:
        return None
    eyes = np.asarray(eyes, dtype=np.float64)
    if eyes.shape != (2, 3) or not np.isfinite(eyes).all():
        return None
    spacing = float(np.linalg.norm(eyes[0] - eyes[1]))
    if spacing <= 0:
        return None
    a = np.radians(yaw_deg)
    mid = eyes.mean(0)
    centre = mid - np.array([np.sin(a), 0.0, np.cos(a)]) * BACK * spacing
    return HeadFrame(centre=centre[[0, 2]], eye_y=float(mid[1]), spacing=spacing, yaw_deg=float(yaw_deg))


def head_radial(frame: HeadFrame | None, pos: np.ndarray) -> np.ndarray | None:
    """Per point (..., 3): 1 within the head's distance of the centre line, sideways and in depth, fading out. Height is
    not looked at."""
    if frame is None:
        return None
    r = np.hypot(pos[..., 0] - frame.centre[0], pos[..., 2] - frame.centre[1])
    return 1.0 - face.smoothstep(RADIUS_IN * frame.spacing, RADIUS_OUT * frame.spacing, r)


def head_region(frame: HeadFrame | None, pos: np.ndarray) -> np.ndarray | None:
    """Per point (..., 3): head_radial, fading out below the jaw. "All but the head" is 1 minus this."""
    if frame is None:
        return None
    s = frame.spacing
    return head_radial(frame, pos) * face.smoothstep(frame.eye_y - BELOW_OUT * s, frame.eye_y - BELOW_IN * s, pos[..., 1])
