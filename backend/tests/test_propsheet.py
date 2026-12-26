"""Unit tests for P2.6 Prop Sheets (vgac.propsheet & vgac.blender.split_props)."""

from __future__ import annotations

import numpy as np

from vgac import propsheet
from vgac.blender import split_props


def test_build_sheet_prompt():
    p = propsheet.build_sheet_prompt("medieval tavern barrels, crates and lanterns")
    assert p.startswith("medieval tavern barrels, crates and lanterns.")
    assert "3x3 grid of nine separate objects" in p


def test_group_parts_regroups_lids_drops_crumbs_and_blocks_speck_welding():
    # Two large props separated in X, plus a lid touching prop 0, a crumb in space, and a tiny speck bridging both
    boxes = [
        ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),    # 0: large prop A (400 faces)
        ((0.1, 0.0, 1.01), (0.9, 1.0, 1.2)),   # 1: lid on prop A (50 faces)
        ((2.0, 0.0, 0.0), (3.0, 1.0, 1.0)),    # 2: large prop B (400 faces)
        ((5.0, 0.0, 5.0), (5.05, 0.05, 5.05)), # 3: isolated crumb (2 faces < 1%)
        ((0.95, 0.0, 0.4), (2.05, 0.1, 0.5)),  # 4: tiny speck bridging A & B (3 faces < 1%)
    ]
    faces = [400, 50, 400, 2, 3]
    groups = split_props.group_parts(boxes, faces, margin=0.05)
    # Must stay 2 separate props (speck joins only one prop, never welds A and B; crumb dropped)
    assert len(groups) == 2
    assert 0 in groups[0] and 1 in groups[0]
    assert 2 in groups[1]
    assert all(3 not in g for g in groups)


def test_reading_order_top_to_bottom_left_to_right():
    # 2x2 grid in Blender (x, z) where left is -X (left_is_plus_x=False)
    centres = [(1.0, 0.0), (-1.0, 2.0), (1.0, 2.0), (-1.0, 0.0)]
    heights = [1.0, 1.0, 1.0, 1.0]
    order = split_props.reading_order(centres, heights, left_is_plus_x=False)
    assert order == [1, 2, 3, 0]


def test_best_tilt_and_best_yaw_recover_rotations():
    # Unit cube tilted by +25 deg about X
    rng = np.random.default_rng(7)
    pts = rng.uniform(-0.5, 0.5, size=(1000, 3))
    tilted = pts @ split_props.tilt_matrix(25.0, 0.0).T
    tx, ty = split_props.best_tilt(tilted)
    assert abs(tx - (-25.0)) <= 1.0
    assert abs(ty) <= 1.0

    # Square rotated by 30 deg in XY -> best_yaw should shrink footprint by >15%
    xy = split_props.rotate_xy(pts[:, :2], 30.0)
    yaw, gain = split_props.best_yaw(xy)
    assert gain > split_props.YAW_THRESHOLD
    assert abs(abs(yaw) - 30.0) <= 1.5

    # Round disc -> gain stays below threshold (not rotated)
    angles = np.linspace(0, 2 * np.pi, 500, endpoint=False)
    disc = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    _, disc_gain = split_props.best_yaw(disc)
    assert disc_gain < split_props.YAW_THRESHOLD


def test_prop_names_avoids_collisions():
    assert split_props.prop_names(3, ["prop_02"]) == ["prop_02", "prop_03", "prop_04"]
    assert split_props.prop_names(3, ["barrel", "crate"]) == ["barrel", "crate", "prop_03"]
