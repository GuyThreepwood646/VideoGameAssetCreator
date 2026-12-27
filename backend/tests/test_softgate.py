"""Which soft spots are applied by default, and the bake at the end of step 5 (vgac/softgate.py)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from soft_fixtures import HEIGHT, animated_glb

from vgac import reference, softexport, softgate
from vgac.glb_compress import parse_glb

SPOT = {"name": "hat", "at": [0, HEIGHT, 0], "size": 0.2, "softness": 0.6, "kind": "hanging"}
CLOTH = {"allowed": ["belly", "chest", "seat", "hair", "hat tip", "tail"], "body_is_metal": False, "wears_armour": False,
         "description": "a baker", "library_hair": False, "stiff_points": [], "height": 1.8}


def _decide(name: str, seen: dict, **over) -> str | None:
    return softgate.decide({"name": name, "at": [0, 1, 0], "size": 0.1}, seen, **{**CLOTH, **over})


def test_cloth_and_skin_stay_metal_goes():
    assert _decide("belly", {"metal": 0.1, "on_body_part": 1.0}) is None
    assert "metal" in _decide("belly", {"metal": 0.9, "on_body_part": 1.0})
    assert _decide("belly", {"metal": 0.3}) is None
    assert "armour" in _decide("belly", {"metal": 0.3}, wears_armour=True)
    assert "metal" in _decide("belly", {}, body_is_metal=True)


def test_a_spot_off_its_body_part_and_a_category_without_it_are_left_off():
    assert "part of the body" in _decide("chest", {"on_body_part": 0.1})
    assert "kind of asset" in _decide("belly", {}, allowed=[])


def test_hair_and_hat_need_evidence():
    assert "no hair" in _decide("hair", {"hair_points": 0})
    assert _decide("hair", {"hair_points": 30}) is None
    assert _decide("hair", {}, library_hair=True) is None
    assert "hat" in _decide("hat tip", {})
    assert _decide("hat tip", {}, description="a wizard in a tall hat") is None
    assert _decide("hat tip", {}, description="a knight in a helmet") is not None


def test_a_stiff_part_stops_a_spot():
    assert "stiff" in _decide("belly", {}, stiff_points=[[0, 1.05, 0]])


def test_only_humanoids_have_default_spots():
    assert reference.category("humanoid")["soft_spots"]
    for other in ("quadruped", "winged", "multileg", "serpent", "prop_rigid"):
        assert not reference.category(other).get("soft_spots")


@pytest.fixture
def anim(tmp_path):
    path = tmp_path / "anim.glb"
    path.write_bytes(animated_glb())
    return path


def _run(anim, **asset):
    a = SimpleNamespace(**{"soft_motion": None, **asset})
    return softgate.run(None, None, a, {"soft_spots": ["belly"]}, None, anim)


def test_a_persons_saved_spots_are_baked_as_saved(anim):
    softgate.write(anim, [{**SPOT, "applied": True}, {**SPOT, "name": "off", "applied": False}], "person")
    record = _run(anim)
    assert record["applied"] and record["applied_spots"] == 1
    assert softgate.soft_glb_of(anim).is_file()
    assert softgate.read_sidecar(anim)["source"] == "person"


def test_switching_off_removes_the_copy(anim):
    softgate.write(anim, [SPOT], "person")
    assert _run(anim)["applied"]
    record = _run(anim, soft_motion=False)
    assert not record["applied"] and not softgate.soft_glb_of(anim).exists()


def test_a_failed_bake_is_recorded_and_leaves_no_copy(anim):
    softgate.write(anim, [{**SPOT, "at": [9, 9, 9]}], "person")
    record = _run(anim)
    assert not record["applied"] and "not on the model" in record["error"]
    assert not softgate.soft_glb_of(anim).exists()


def test_a_sidecar_saved_before_the_source_field_is_the_persons(anim):
    softgate.sidecar_of(anim).write_text(json.dumps({"schema_version": 1, "spots": [SPOT]}))
    assert softgate.read_sidecar(anim)["source"] == "person"


@pytest.mark.parametrize(("switch", "expected"), [(None, "anim_soft.glb"), (False, "anim.glb")])
def test_export_takes_the_soft_copy(anim, switch, expected):
    from vgac.stages import export

    softgate.soft_glb_of(anim).write_bytes(b"x")
    sc = SimpleNamespace(asset=SimpleNamespace(soft_motion=switch),
                         lineage_file=lambda key, stages: anim if key == "anim_glb" else None)
    path, src_key = export._input_glb(sc)
    assert path.name == expected and src_key == "rig.anim_glb"


def test_a_refused_bake_keeps_the_copy_that_was_there(anim):
    softgate.bake(anim, [SPOT])
    before = softgate.soft_glb_of(anim).read_bytes()
    with pytest.raises(ValueError):
        softgate.bake(anim, [SPOT, SPOT])
    assert softgate.soft_glb_of(anim).read_bytes() == before
    assert sorted(p.name for p in anim.parent.iterdir()) == ["anim.glb", "anim_soft.glb"]


def test_the_sidecar_keeps_the_preset(anim):
    softgate.write(anim, [SPOT], "person", "bouncy")
    assert softgate.read_sidecar(anim)["preset"] == "bouncy"


def test_curves_are_written_back_clip_by_clip(anim):
    softgate.bake(anim, [SPOT])
    soft = softgate.soft_glb_of(anim)
    curves = softexport.read_curves(soft)
    assert curves["shapes"] and curves["clips"] and max(curves["clips"][0]["weights"]) > 0
    packed = anim.with_name("packed.glb")
    packed.write_bytes(soft.read_bytes())
    wrong = {**curves, "clips": [{**c, "weights": [0.0] * len(c["weights"])} for c in curves["clips"]]}
    assert softexport.write_into(packed, wrong) == len(curves["clips"])
    assert max(softexport.read_curves(packed)["clips"][0]["weights"]) == 0
    softexport.write_into(packed, curves)
    again = softexport.read_curves(packed)
    assert again["clips"][0]["weights"] == pytest.approx(curves["clips"][0]["weights"], abs=1e-4)
    document, _ = parse_glb(packed.read_bytes())
    assert sum(c["target"]["path"] == "weights" for c in document["animations"][0]["channels"]) == 1
