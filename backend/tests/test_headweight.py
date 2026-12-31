"""The hands part of the weighted decimation: blender/headweight.py's hand zones (with a stand-in for bpy), the option that
turns it on and the measures Clean up records."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from vgac import headtris, reference
from vgac.stages import mesh as mesh_stage
from vgac.stages import prep as prep_stage

HEADWEIGHT = Path(__file__).resolve().parents[1] / "vgac" / "blender" / "headweight.py"


@pytest.fixture()
def headweight(monkeypatch):
    monkeypatch.setitem(sys.modules, "bpy", types.ModuleType("bpy"))
    spec = importlib.util.spec_from_file_location("headweight_under_test", HEADWEIGHT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def box(x, z, sx, sz):
    """The corners of a box in Blender's axes: x sideways, y depth, z up."""
    return [(x + i * sx / 2, j * 0.05, z + k * sz / 2) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]


def figure():
    """A 1.8 m person with the arms out to the sides: torso, head, legs, arms and hands."""
    v = box(0, 1.1, 0.4, 0.7) + box(0, 1.7, 0.2, 0.2) + box(-0.1, 0.4, 0.12, 0.8) + box(0.1, 0.4, 0.12, 0.8)
    for side in (1, -1):
        v += box(side * 0.55, 1.4, 0.7, 0.1) + box(side * 1.14, 1.4, 0.2, 0.1)
    return np.array(v, dtype=float)


class Verts(list):
    def foreach_get(self, name, out):
        out[:] = np.array([c for p in self for c in p.co])


def test_a_hand_zone_is_found_at_the_end_of_each_arm(headweight):
    v = figure()
    obj = types.SimpleNamespace(data=types.SimpleNamespace(vertices=Verts(types.SimpleNamespace(co=p) for p in v)))
    zones = headweight.hand_zones(obj)
    assert len(zones) == 2
    hit = headweight.in_hands(v, zones)
    assert hit.any() and (np.abs(v[hit][:, 0]) > 0.9).all() and (v[hit][:, 2] > 1.0).all()
    assert set(np.sign(v[hit][:, 0])) == {-1.0, 1.0}


def test_the_hands_part_is_on_unless_turned_off():
    assert headtris.hands_on({}) and headtris.hands_on(None)
    assert not headtris.hands_on({"hand_triangles": False})
    assert headtris.HAND_GAIN >= 2.0
    # room for the finer model has to be large enough for the hands to get twice an even decimation's share
    assert headtris.HEAD_ROOM > 2.0


def test_clean_up_metrics_carry_the_hands():
    head = {"weighted": True, "reason": None}
    m = prep_stage.head_metrics({"head_weighted": True, "head_triangles": 3200, "head_triangles_even": 1800,
                                 "hand_triangles_final": 2100, "hand_triangles_even": 1200, "hand_triangles_source": 3000}, head)
    assert m["hand_triangles"] == 2100 and m["hand_triangles_even"] == 1200 and m["hand_triangles_source"] == 3000
    assert "hand_triangles" not in prep_stage.head_metrics({"head_weighted": True, "head_triangles": 3200}, head)


def test_the_hand_options_are_humanoid_parameters():
    by = {s: {p["name"]: p for p in params} for s, params in reference.STAGE_SCHEMAS.items()}
    assert by["mesh"]["hand_edit"]["categories"] == ["humanoid"] and by["prep"]["hand_triangles"]["default"] is True
    prompt = mesh_stage.edit_prompt(mesh_stage.HAND_EDIT)
    assert "hands" in mesh_stage.HAND_EDIT and prompt.endswith("white background.")
