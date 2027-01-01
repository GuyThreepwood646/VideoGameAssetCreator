"""Which soft spots are applied by default, and the bake at the end of step 5 (vgac/softgate.py)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from soft_fixtures import HEIGHT, animated_glb

from vgac import reference, soft_tissue, softexport, softgate
from vgac.glb_compress import build_glb, parse_glb
from vgac.softbody import glb_shapes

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


def test_a_side_of_the_chest_counts_as_the_chest():
    assert _decide("chest (L)", {"on_body_part": 1.0}) is None
    assert "part of the body" in _decide("chest (R)", {"on_body_part": 0.1})


def _torso(bumps: list[tuple[float, ...]]) -> np.ndarray:
    """A flat-fronted torso slab 1.8 high, with a round bump for each (x, depth[, height]), at 1.33 m unless given."""
    x, y = np.meshgrid(np.arange(-0.2, 0.2001, 0.005), np.arange(0, 1.8001, 0.005))
    z = np.full_like(x, 0.1)
    for at, depth, *high in bumps:
        z += depth * np.exp(-((x - at) ** 2 + (y - (high[0] if high else 1.33)) ** 2) / (2 * 0.035 ** 2))
    front = np.stack([x, y, z], -1).reshape(-1, 3)
    return np.vstack([front, front * [1, 1, -1] + [0, 0, 0]])


def _chest_spots(bumps: list[tuple[float, ...]]) -> list[dict]:
    pts = _torso(bumps)
    t = pts[:, 1] / 1.8
    return [spot for _, spot in soft_tissue._breasts(pts, t, 0.0, 0.0, 1.8)]


def test_each_breast_gets_its_own_spot_on_its_tip():
    left, right = _chest_spots([(0.11, 0.045), (-0.11, 0.045)])
    assert (left["name"], right["name"]) == ("chest (L)", "chest (R)")
    assert left["at"][0] == pytest.approx(0.11, abs=0.006) and right["at"][0] == pytest.approx(-0.11, abs=0.006)
    assert left["at"][1] == pytest.approx(1.33, abs=0.01)
    assert left["size"] * 1.8 < 0.11          # stops short of the breastbone, so the two never overlap


@pytest.mark.parametrize("bumps", [[], [(0.11, 0.015), (-0.11, 0.015)], [(0.11, 0.06)], [(0.11, 0.06), (-0.05, 0.06)],
                                   [(0.11, 0.05, 1.25), (-0.11, 0.05, 1.38)]],
                         ids=["flat", "shallow", "one side", "lopsided", "different heights"])
def test_a_flat_shallow_or_one_sided_chest_gets_none(bumps):
    assert _chest_spots(bumps) == []


def test_a_full_list_keeps_both_breasts_or_neither(monkeypatch, tmp_path):
    """When only one breast would make the cut, the pair displaces the weakest other spot instead."""
    others = [(1.0 - i / 100, {"name": f"other {i}"}) for i in range(6)]
    pair = [(0.975, {"name": "chest (L)"}), (0.5, {"name": "chest (R)"})]
    monkeypatch.setattr(soft_tissue, "_breasts", lambda *a: others + pair)
    glb = tmp_path / "m.glb"
    glb.write_bytes(animated_glb())
    names = [s["name"] for s in soft_tissue.suggest_spots(glb)]
    assert len(names) == 6 and {"chest (L)", "chest (R)"} <= set(names) and "other 0" in names


def test_hair_and_hat_need_evidence():
    assert "no hair" in _decide("hair", {"hair_points": 0})
    assert _decide("hair", {"hair_points": 30}) is None
    assert _decide("hair", {}, library_hair=True) is None
    assert "hat" in _decide("hat tip", {})
    assert _decide("hat tip", {}, description="a wizard in a tall hat") is None
    assert _decide("hat tip", {}, description="a knight in a helmet") is not None


# What Evidence.at read on the swimwear woman's V3 rig (library asset cbe83334, rig 1ab8cef7): the hair lies on Spine1 and
# Spine2, behind the head, and is close in colour to the hair on the crown.
SWIM_SEEN = {"on_body_part": 0.0, "on_back": 0.88, "behind_head": True, "metal": 0.36, "hair_colour_gap": 5.0}
SWIM = ("A realistic adult woman for a video game, full-body front T-pose in a two-piece bikini, long loose wavy auburn hair "
        "falling down her back behind the shoulders")


def test_long_hair_on_the_back_is_kept_when_its_colour_matches_the_crown():
    assert _decide("hair", SWIM_SEEN, description=SWIM) is None
    assert _decide("hair", {**SWIM_SEEN, "hair_colour_gap": 8.9}, description="a ranger with long wavy auburn hair down past her shoulders") is None


def test_a_bare_back_gets_no_hair_spot():
    assert "no hair" in _decide("hair", SWIM_SEEN, description="a woman in a two-piece bikini, bare feet")
    assert "no hair" in _decide("hair", SWIM_SEEN, description="a bald monk in a robe")


@pytest.mark.parametrize("description", ["a ranger in a green cloak with long brown hair", "an elf with long hair and a hooded cape"])
def test_a_cape_over_long_hair_must_match_the_hairs_colour(description):
    gap = softgate.HAIR_COLOUR_MAX
    assert "does not match" in _decide("hair", {**SWIM_SEEN, "hair_colour_gap": gap + 5}, description=description)
    assert _decide("hair", {**SWIM_SEEN, "hair_colour_gap": gap - 5}, description=description) is None
    assert "could not be compared" in _decide("hair", {k: v for k, v in SWIM_SEEN.items() if k != "hair_colour_gap"}, description=description)


def test_hair_on_the_back_must_hang_behind_the_head():
    assert "behind the head" in _decide("hair", {**SWIM_SEEN, "behind_head": False}, description=SWIM)


def test_a_hair_spot_on_the_head_keeps_its_old_rule_without_the_colour_test():
    assert _decide("hair", {"on_body_part": 1.0, "on_back": 0.0, "hair_points": 30}, description="a wizard in robes") is None
    assert "part of the body" in _decide("hair", {"on_body_part": 0.0, "on_back": 0.1, "hair_points": 30}, description="a baker")


def test_a_word_that_is_absent_does_not_count():
    for text in ("a ranger in a hooded-less tunic", "a hoodless ranger", "a knight with no hat", "a mage without a cloak", "hairless"):
        assert not softgate.says(softgate.HAT, text) and not softgate.says(softgate.CAPE, text), text
    assert softgate.says(softgate.HAT, "a wizard in a tall hat") and softgate.says(softgate.CAPE, "a hooded cloak")
    assert _decide("hat tip", {}, description="a ranger in a hooded-less tunic") is not None
    assert softgate.says(softgate.LONG_HAIR, "long auburn hair") and not softgate.says(softgate.LONG_HAIR, "no long hair, bald")


def test_words_alone_and_an_unnamed_rig_need_the_colour_to_match():
    on_head = {"on_body_part": 1.0, "on_back": 0.0}
    assert "could not be compared" in _decide("hair", on_head, description="a girl with long hair")
    assert _decide("hair", {**on_head, "hair_colour_gap": 3.0}, description="a girl with long hair") is None
    assert "does not match" in _decide("hair", {**on_head, "hair_colour_gap": 28.0}, description="a girl with long hair")
    assert "could not be compared" in _decide("hair", {}, description="a ranger with long hair")        # no bone names
    assert _decide("hair", {"hair_colour_gap": 3.0}, description="a ranger with long hair") is None


def test_the_long_hair_and_cape_words():
    for words in ("long hair", "long wavy auburn hair", "hair down to her waist", "braided hair", "a ponytail", "hair past her shoulders"):
        assert softgate.LONG_HAIR.search(words), words
    for words in ("short hair", "a bald man", "a baker in an apron", "a long sword and a hat", "a long sword, short hair",
                  "a long coat with grey hair", "gold braid on the uniform", "hair tied to the back"):
        assert not softgate.LONG_HAIR.search(words), words
    assert softgate.CAPE.search("a hooded cloak") and not softgate.CAPE.search("a baker")


def _body(back: float, hair: float = 0.0, bun: bool = False) -> np.ndarray:
    """A 1.8 m slab body whose back is `back` (share of height) behind its centre, with `hair` more behind the upper
    back (y 1.22 to 1.55) and, with `bun`, a 60-point knot on the head at y 1.60."""
    x, y = np.meshgrid(np.linspace(-0.2, 0.2, 41), np.linspace(0, 1.8, 181))
    rear = np.where((y > 1.22) & (y < 1.55), -(back + hair) * 1.8, -back * 1.8)
    body = np.stack([x, y, rear], -1).reshape(-1, 3)
    pts = [body, body * [1, 1, 0] + [0, 0, back * 1.8]]
    if bun:
        a = np.linspace(0, 2 * np.pi, 60)
        pts.append(np.stack([0.03 * np.cos(a), 1.60 + 0.03 * np.sin(a), np.full(60, -0.19)], -1))
    return np.vstack(pts)


def _suggested(monkeypatch, tmp_path, pts: np.ndarray) -> dict:
    monkeypatch.setattr(soft_tissue, "parse_glb", lambda data: (None, None))
    monkeypatch.setattr(soft_tissue, "_extract_positions", lambda doc, binary: pts)
    glb = tmp_path / "m.glb"
    glb.write_bytes(b"x")
    return {s["name"]: s for s in soft_tissue.suggest_spots(glb)}


def test_the_suggestion_finds_hair_lying_on_the_back_and_not_a_plain_back(monkeypatch, tmp_path):
    assert "hair" not in _suggested(monkeypatch, tmp_path, _body(0.07))          # the deepest bare back measured
    assert "hair" in _suggested(monkeypatch, tmp_path, _body(0.07, hair=0.01))   # the ranger's hair, 0.075


def test_a_bun_keeps_its_spot_on_the_head_when_the_back_is_deep_too(monkeypatch, tmp_path):
    spots = _suggested(monkeypatch, tmp_path, _body(0.07, hair=0.01, bun=True))
    assert spots["hair"]["at"][1] > 1.55


def _evidence(lab: np.ndarray, normals: np.ndarray, centres: np.ndarray) -> softgate.Evidence:
    """An Evidence of a synthetic head (Head bone points over y 1.5 to 1.8) and triangles at `centres`, box = unit."""
    from scipy.spatial import cKDTree

    ev = softgate.Evidence.__new__(softgate.Evidence)
    ev.mid, ev.scale = np.zeros(3), 1.0
    rng = np.random.default_rng(0)
    ev.head = np.c_[rng.uniform(-0.08, 0.08, 400), rng.uniform(1.5, 1.8, 400), rng.uniform(-0.09, 0.09, 400)]
    ev.centres, ev.lab, ev.tnorm, ev.area = cKDTree(centres), lab, normals, np.ones(len(centres))
    return ev


def test_the_colour_gap_reads_the_surface_at_the_spot_not_what_lies_behind_it():
    rng = np.random.default_rng(1)
    head = np.c_[rng.uniform(-0.05, 0.05, 300), rng.uniform(1.5, 1.8, 300), rng.uniform(-0.09, 0.0, 300)]
    back = np.c_[rng.uniform(-0.05, 0.05, 200), rng.uniform(1.3, 1.5, 200), np.full(200, -0.1)]
    under = back + [0, 0, 0.03]                                                     # hair under a cape: same place, facing alike
    far = back * [1, 1, -1] + [0, 0, 0.0]                                           # the front of the body
    brown, green = [25.0, 15.0, 15.0], [35.0, -20.0, 20.0]
    centres = np.vstack([head, back, under, far])
    lab = np.array([brown] * 300 + [green] * 200 + [brown] * 200 + [green] * 200)
    normals = np.array([[0, 0, -1.0]] * 300 + [[0, 0, -1.0]] * 200 + [[0, 0, -1.0]] * 200 + [[0, 0, 1.0]] * 200)
    ev = _evidence(lab, normals, centres)
    here = np.array([0.0, 1.4, -0.1])
    assert ev.hair_colour_gap(here, 0.08) > softgate.HAIR_COLOUR_MAX          # the cape on top is what shows
    lab[300:500] = brown
    assert ev.hair_colour_gap(here, 0.08) < 1.0
    assert ev.hair_colour_gap(np.array([0.0, 1.4, 0.3]), 0.08) is None        # nothing there
    assert ev.behind_head(np.array([0.0, 1.4, -0.2])) and not ev.behind_head(np.array([0.0, 1.4, 0.2]))
    assert not ev.behind_head(np.array([0.3, 1.4, -0.2]))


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


def test_written_curves_start_when_the_packed_move_does(anim):
    """A packed clip may start after 0 (Blender strips start at frame 1): the soft curve must not lead the body."""
    softgate.bake(anim, [SPOT])
    curves = softexport.read_curves(softgate.soft_glb_of(anim))
    document, binary = parse_glb(softgate.soft_glb_of(anim).read_bytes())
    data = bytearray(binary)
    moves = document["animations"][0]
    inputs = {moves["samplers"][c["sampler"]]["input"] for c in moves["channels"] if c["target"]["path"] != "weights"}
    for index in inputs:
        accessor = document["accessors"][index]
        start = document["bufferViews"][accessor["bufferView"]].get("byteOffset", 0) + accessor.get("byteOffset", 0)
        keys = np.frombuffer(data, "<f4", accessor["count"], start)
        keys += 0.5
    packed = anim.with_name("packed.glb")
    packed.write_bytes(build_glb(document, bytes(data)))
    assert softexport.write_into(packed, curves) == 1
    document, binary = parse_glb(packed.read_bytes())
    moves = document["animations"][0]
    soft = next(c for c in moves["channels"] if c["target"]["path"] == "weights")
    times = glb_shapes.read_accessor(document, binary, moves["samplers"][soft["sampler"]]["input"])[:, 0]
    assert times[0] == pytest.approx(0.5) and times[-1] == pytest.approx(0.5 + curves["clips"][0]["times"][-1])


def test_a_suggested_spot_the_solver_refuses_is_left_off_and_the_rest_baked(anim):
    spots = [{**SPOT, "applied": True}, {**SPOT, "name": "gone", "at": [9, 9, 9], "applied": True}]
    record = softgate.bake(anim, spots, drop_refused=True)
    assert record["applied"] and record["spots"] == 1
    assert spots[1]["applied"] is False and "not on the model" in spots[1]["reason"]


def test_a_persons_spot_the_solver_refuses_is_left_off_and_the_list_saved(anim, monkeypatch):
    spots = [{**SPOT, "applied": True}, {**SPOT, "name": "gone", "at": [9, 9, 9], "applied": True}]
    saved = _put(monkeypatch, anim, spots=spots)
    assert saved["baked"] and saved["left_off"] == ["gone"]
    kept = softgate.read_sidecar(anim)
    assert kept["source"] == "person" and [s["name"] for s in kept["spots"]] == ["hat", "gone"]
    assert kept["spots"][1]["applied"] is False and "not on the model" in kept["spots"][1]["reason"]


def test_a_repeating_move_named_in_the_clip_sidecar_is_baked_as_a_loop(anim):
    from vgac import soft_tissue

    anim.with_name("anim_clips.json").write_text('{"clips": [{"name": "move", "loop": true}, {"name": "jump"}]}')
    assert soft_tissue.looping_clips(anim) == {"move"}
    assert soft_tissue.looping_clips(anim.with_name("none.glb")) == set()


def _put(monkeypatch, anim, soft_motion=None, **body):
    from vgac import main

    version = SimpleNamespace(asset=SimpleNamespace(soft_motion=soft_motion, category="humanoid"))
    monkeypatch.setattr(main, "_soft_glb_source", lambda db, vid: (version, anim))
    return main.save_version_soft_spots("v", main.SoftSpotsSaveIn(**body), db=SimpleNamespace(commit=lambda: None))


@pytest.mark.parametrize("switch", [None, False])
def test_a_preset_sent_alone_is_kept_and_the_list_stays_suggested(anim, monkeypatch, switch):
    softgate.write(anim, [{**SPOT, "applied": True}], "auto")
    _put(monkeypatch, anim, switch, preset="bouncy")
    saved = softgate.read_sidecar(anim)
    assert (saved["preset"], saved["source"]) == ("bouncy", "auto")


def test_switching_on_after_a_rig_with_it_off_suggests_and_bakes(anim, monkeypatch):
    monkeypatch.setattr(softgate, "evaluate", lambda *a: [{**SPOT, "applied": True}])
    assert _put(monkeypatch, anim, False, enabled=True)["baked"]
    assert softgate.read_sidecar(anim)["source"] == "auto"


def test_switching_on_without_a_move_keeps_the_switch_and_says_why(anim, monkeypatch):
    from vgac import main

    def refuse(*a):
        raise main.HTTPException(400, "this model has no move yet: animate it first")

    monkeypatch.setattr(softgate, "evaluate", lambda *a: [{**SPOT, "applied": True}])
    monkeypatch.setattr(main, "_bake_soft", refuse)
    saved = _put(monkeypatch, anim, False, enabled=True)
    assert saved["enabled"] and not saved["baked"] and "animate it first" in saved["reason"]
    assert softgate.read_sidecar(anim)["source"] == "auto"


def test_a_saved_empty_list_is_not_suggested_over(anim, monkeypatch):
    from vgac import main

    monkeypatch.setattr(softgate, "evaluate", lambda *a: pytest.fail("suggested over a saved list"))
    monkeypatch.setattr(main, "_soft_glb_source", lambda db, vid: (None, anim))
    softgate.write(anim, [{**SPOT, "applied": True}], "person")
    record = main.add_version_soft_motion("v", main.SoftMotionIn(spots=[], auto_suggest=True), db=None)
    assert not record["applied"] and softgate.read_sidecar(anim)["spots"] == []
