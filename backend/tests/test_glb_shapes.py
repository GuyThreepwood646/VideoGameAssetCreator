# Ported from AssetFurnace (image-to-3dlab), https://github.com/Bingeljell/image-to-3dlab, Apache-2.0; changed for VGAC.
"""Shape keys written into a GLB (vgac/softbody/glb_shapes.py)."""
from __future__ import annotations

import numpy as np
import pytest
from soft_fixtures import animated_glb

from vgac.glb_compress import parse_glb
from vgac.softbody import glb_shapes as gs


def _shaped(glb: bytes | None = None) -> tuple[bytes, np.ndarray, np.ndarray]:
    glb = glb or animated_glb()
    count = len(gs.skinned_mesh(*parse_glb(glb)).points)
    shapes = np.zeros((2, count, 3))
    shapes[0, 3:9, 1] = 0.1
    shapes[1, count - 2, 0] = -0.2
    strengths = np.stack([np.linspace(0, 1, 30), np.linspace(1, 0, 30)], axis=1)
    return gs.add_shapes(glb, ["a", "b"], shapes, [(np.arange(30) / 30, strengths)]), shapes, strengths


def _targets(glb: bytes) -> np.ndarray:
    document, binary = parse_glb(glb)
    parts = [[gs.read_accessor(document, binary, t["POSITION"]) for t in p["targets"]]
             for m in document["meshes"] for p in m["primitives"]]
    return np.concatenate([np.array(p) for p in parts], axis=1)


def _weights_track(glb: bytes) -> np.ndarray:
    document, binary = parse_glb(glb)
    animation = document["animations"][0]
    channel = next(c for c in animation["channels"] if c["target"]["path"] == "weights")
    assert "skin" in document["nodes"][channel["target"]["node"]]
    return gs.read_accessor(document, binary, animation["samplers"][channel["sampler"]]["output"])[:, 0]


@pytest.mark.parametrize("parts", [1, 3])
def test_bends_and_strengths_come_back_as_written(parts):
    out, shapes, strengths = _shaped(animated_glb(parts=parts))
    np.testing.assert_allclose(_targets(out), shapes, atol=1e-7)
    np.testing.assert_allclose(_weights_track(out), strengths.ravel(), atol=1e-6)
    assert gs.shape_names(parse_glb(out)[0]) == ["soft_a", "soft_b"]


def test_the_move_and_the_mesh_are_untouched():
    glb = animated_glb()
    before, old = parse_glb(glb)
    after, new = parse_glb(_shaped(glb)[0])
    assert new[:len(old)] == old
    assert after["nodes"] == before["nodes"] and after["skins"] == before["skins"]
    assert after["accessors"][:len(before["accessors"])] == before["accessors"]
    assert after["animations"][0]["channels"][:1] == before["animations"][0]["channels"]


def test_only_points_that_move_are_stored():
    document, _ = parse_glb(_shaped()[0])
    kept = [document["accessors"][t["POSITION"]]["sparse"]["count"]
            for t in document["meshes"][0]["primitives"][0]["targets"]]
    assert kept == [6, 1]


def test_no_shapes_gives_the_same_bytes():
    glb = animated_glb()
    assert gs.add_shapes(glb, [], np.zeros((0, 0, 3)), []) == glb


def test_strengths_outside_0_to_1_are_refused():
    glb = animated_glb()
    count = len(gs.skinned_mesh(*parse_glb(glb)).points)
    for bad in (-0.1, 1.1, np.nan):
        with pytest.raises(ValueError, match=r"0\.\.1"):
            gs.add_shapes(glb, ["a"], np.zeros((1, count, 3)), [(np.arange(3), np.full((3, 1), bad))])


def test_a_file_with_shape_keys_is_refused():
    with pytest.raises(ValueError, match="already has shape keys"):
        _shaped(_shaped()[0])


def test_push_and_pull_keep_the_signed_movement():
    rng = np.random.default_rng(1)
    shapes, strength = rng.normal(size=(3, 5, 3)), rng.uniform(-1, 1, (7, 3))
    both, (split,) = gs.push_and_pull(shapes, [strength])
    assert split.min() >= 0 and split.max() <= 1
    np.testing.assert_allclose(np.tensordot(split, both, 1), np.tensordot(strength, shapes, 1))


def test_a_model_without_a_skeleton_says_so():
    document, binary = parse_glb(animated_glb())
    del document["nodes"][1]["skin"]
    with pytest.raises(ValueError, match="rig it first"):
        gs.skinned_mesh(document, binary)
