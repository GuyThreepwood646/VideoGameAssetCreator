"""lipmarks: the pure functions (lip points from a mesh)."""
from __future__ import annotations

import numpy as np

from vgac import lipmarks


def mesh_points() -> np.ndarray:
    P = np.zeros((478, 2))
    P[lipmarks.CORNER_A] = (300, 500)  # the picture's left (smaller x)
    P[lipmarks.CORNER_B] = (400, 504)
    P[lipmarks.UPPER_OUTER] = (350, 485)
    P[lipmarks.LOWER_OUTER] = (350, 525)
    P[lipmarks.UPPER_INNER] = (350, 498)
    P[lipmarks.LOWER_INNER] = (350, 510)
    P[33], P[133], P[362], P[263] = (250, 300), (290, 302), (410, 302), (450, 300)
    P[lipmarks.FACE_A], P[lipmarks.FACE_B] = (200, 400), (500, 400)
    return P


def test_from_mesh_points_orders_corners_and_measures_the_opening():
    lp = lipmarks.from_mesh_points(mesh_points())
    assert lp["left"] == (300.0, 500.0) and lp["right"] == (400.0, 504.0)
    assert lp["opening_px"] == 12.0 and lp["line_y"] == 504.0
    assert lipmarks.width_px(lp) == 100.0 and lp["face_w"] == 300.0
    assert abs(lp["eye_mid"][0] - 350.0) < 1e-9
    P = mesh_points()
    P[lipmarks.CORNER_A], P[lipmarks.CORNER_B] = P[lipmarks.CORNER_B].copy(), P[lipmarks.CORNER_A].copy()
    assert lipmarks.from_mesh_points(P)["left"] == (300.0, 500.0)  # whichever index is which, left is left
    P[lipmarks.LOWER_INNER] = (350, 490)  # lips pressed past each other: no negative opening
    assert lipmarks.from_mesh_points(P)["opening_px"] == 0.0
