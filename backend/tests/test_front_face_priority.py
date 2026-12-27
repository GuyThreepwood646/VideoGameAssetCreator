"""Unit tests for P1.3: front-weighted face painting (FACE_FRONT_PRIORITY)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from vgac import reference, srcproject


def _dummy_atlas(n: int, face_w: np.ndarray) -> SimpleNamespace:
    return SimpleNamespace(idx=np.arange(n), zone={"face": face_w})


def test_front_head_dominates_inside_face_zone_but_hands_over_outside():
    # 4 texels: 0 and 1 are inside the face zone (w=1.0), 2 and 3 are outside (ears/temples, w=0.0).
    # Front head view has moderate grazing weight 0.20 on all 4 texels (above FACE_FRONT_PRIORITY=0.15, below FRONT_PRIORITY=0.40).
    # Three-quarter head view has strong weight 0.90 on all 4 texels.
    n = 4
    atlas = _dummy_atlas(n, np.array([1.0, 1.0, 0.0, 0.0]))
    sp_coords = np.full((n, 2), 1.5, dtype=np.float64)
    projs = [
        {"sel": np.arange(n), "w": np.full(n, 0.20)},
        {"sel": np.arange(n), "w": np.full(n, 0.90)},
    ]
    front_img = np.full((4, 4, 3), [1.0, 0.0, 0.0], dtype=np.float64)  # red
    side_img = np.full((4, 4, 3), [0.0, 0.0, 1.0], dtype=np.float64)   # blue

    # With front_face_priority=True:
    # - Inside face zone (0, 1): 0.20 / 0.15 >= 1.0 -> side view is completely suppressed (pure front red)
    # - Outside face zone (2, 3): 0.20 / 0.40 = 0.5 -> side view keeps 0.45 weight and dominates (mostly blue)
    paint_on, _, dom_on = srcproject.blend(
        atlas, [{"sel": p["sel"], "w": p["w"], "sp": sp_coords} for p in projs],
        [front_img, side_img], n_primary=2, heads=[True, True], front_face_priority=True,
    )
    assert dom_on[0] == 0 and dom_on[1] == 0
    assert paint_on[0, 0] > 0.99 and paint_on[0, 2] < 0.01
    assert dom_on[2] == 1 and dom_on[3] == 1
    assert paint_on[2, 2] > 0.7

    # With front_face_priority=False (legacy behaviour):
    # - Even inside face zone (0, 1), threshold stays 0.40 so side view bleeds in and dominates
    paint_off, _, dom_off = srcproject.blend(
        atlas, [{"sel": p["sel"], "w": p["w"], "sp": sp_coords} for p in projs],
        [front_img, side_img], n_primary=2, heads=[True, True], front_face_priority=False,
    )
    assert dom_off[0] == 1 and dom_off[1] == 1
    assert paint_off[0, 2] > 0.7


def test_front_face_priority_knob_schema_is_humanoid_only():
    v_hum = reference.validate_params("prep", {"front_face_priority": False}, "humanoid")
    assert v_hum["front_face_priority"] is False
    v_prop = reference.validate_params("prep", {"front_face_priority": False}, "prop_rigid")
    assert "front_face_priority" not in v_prop


def test_face_priority_reads_the_key_zone_texels_writes():
    # zone_texels names the feathered face weight "face"; blend must read that key or the setting does nothing.
    import inspect

    from vgac import srcproject

    assert 'out = {"face":' in inspect.getsource(srcproject.zone_texels)
    assert 'zt_.get("face")' in inspect.getsource(srcproject.blend)


def test_face_priority_is_off_by_default():
    v = reference.validate_params("prep", {}, "humanoid")
    assert v.get("front_face_priority") is not True
