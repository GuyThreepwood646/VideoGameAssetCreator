"""Unit tests for P1.1: seeding srcproject / posesearch with metrics.camera_fov_deg."""

from __future__ import annotations

import math

import numpy as np

from vgac import face, posesearch


def test_lens_from_fov_matches_face_camera_distance():
    for fov_deg in (20.0, 35.0, 50.0, 65.0):
        lens = posesearch.lens_from_fov(fov_deg)
        assert lens is not None and lens > 0
        cam = face.Camera(target=np.zeros(3), yaw_deg=0.0, scale=2.0, size=256, lens_mm=lens)
        # Recompute horizontal FOV from Camera.distance and scale: tan(half_fov) = (scale / 2) / distance
        recovered_fov = math.degrees(2.0 * math.atan((cam.scale / 2.0) / cam.distance))
        assert abs(recovered_fov - fov_deg) < 0.05


def test_lens_from_fov_known_values_and_guards():
    assert posesearch.lens_from_fov(20.0) == 102.08
    assert posesearch.lens_from_fov(None) is None
    assert posesearch.lens_from_fov(0.0) is None
    assert posesearch.lens_from_fov(-10.0) is None
    assert posesearch.lens_from_fov(175.0) is None
    assert posesearch.lens_from_fov(float("nan")) is None
    assert posesearch.lens_from_fov(float("inf")) is None
    assert posesearch.lens_from_fov("bad") is None  # type: ignore[arg-type]


def test_seeded_lenses_tries_the_build_lens_first_and_keeps_the_usual_ones():
    assert posesearch.seeded_lenses(20.0) == [102.08, None, 85.0, 50.0, 35.0]
    assert posesearch.seeded_lenses(None) is None
    assert posesearch.seeded_lenses(0.0) is None


def test_camera_seed_is_an_off_by_default_trial():
    from vgac import reference

    assert reference.validate_params("prep", {}, "humanoid").get("camera_seed") is not True
