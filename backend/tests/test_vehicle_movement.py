"""A vehicle's "How does it move?": the words each answer adds to the step 1 prompt, the moving parts and hover it
starts with, the reading of the description when it is not answered, and changing the answer later."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from vgac import declared_parts as dp
from vgac import reference
from vgac.stages import concept

WHEELS = [{"name": "wheels", "kind": "spin"}]
BOB = {"bob_z": 0.3}
ROCK = {"bob_z": 0.3, "tilt": 0.3}
# answer: (a phrase of the step 1 sentence, the terms kept out, the starting parts, the starting hover)
EXPECTED = {
    "wheels": ("wheels are clearly visible", "", WHEELS, None),
    "tracks": ("caterpillar tracks", "rubber tyres", [], None),
    "hover": ("hover pads", "wheels, tyres, caterpillar tracks, mechanical legs", [], BOB),
    "jets": ("exhaust nozzles glowing", "", [], None),
    "legs": ("jointed mechanical legs", "wheels, tyres, caterpillar tracks", [], None),
    "rails": ("railway wheels", "rubber tyres", WHEELS, None),
    "water": ("watercraft", "wheels, tyres, caterpillar tracks", [], ROCK),
    "wings": ("wings are spread", "", [], None),
    "rotors": ("propellers or rotors", "", [], BOB),
    "none": ("", "", [], None),
}


def _sc(prompt="a red machine", movement=None, name="machine", parts=()):
    return SimpleNamespace(project=SimpleNamespace(style_lock={}),
                           asset=SimpleNamespace(prompt=prompt, name=name, parts=list(parts), category="vehicle",
                                                 movement=movement, equipment=None, held_item=None),
                           style=reference.style("cel"), category=reference.category("vehicle"))


def test_every_answer_has_a_row_here():
    assert tuple(EXPECTED) == dp.MOVEMENTS


@pytest.mark.parametrize("answer", dp.MOVEMENTS)
def test_each_answer_words_the_picture_and_sets_the_defaults(answer):
    phrase, avoid, parts, hover = EXPECTED[answer]
    add, kept_out = dp.movement_prompt(reference.category("vehicle"), [answer])
    assert (phrase in add) if phrase else add == ""
    assert kept_out == avoid
    # the sentences only say what to draw: a picture model with no negative prompt would draw a thing it is told to omit
    assert not set(add.lower().replace(",", " ").replace(".", " ").split()) & {"no", "without", "not"}
    prompt = concept.build_prompt(_sc(movement=[answer]), {})
    assert add in prompt
    assert dp.item_defaults("vehicle", "machine", "a red machine", ["wheels"], [answer]) == parts
    assert dp.default_hover("vehicle", "machine", "a red machine", [answer]) == hover


def test_only_a_vehicle_clear_of_the_ground_is_asked_to_float():
    assert "floats still a short way above" in concept.build_prompt(_sc(movement=["hover"]), {})
    assert "floats still" in concept.build_prompt(_sc(movement=["hover", "jets"]), {})
    for answer in (["wheels"], ["hover", "wheels"], ["water"], ["wings"]):
        assert "sits at rest" in concept.build_prompt(_sc(movement=answer), {}), answer


def test_two_answers_add_both_and_never_keep_out_what_is_ticked():
    add, avoid = dp.movement_prompt(reference.category("vehicle"), ["wheels", "water"])
    assert "Its wheels" in add and "watercraft" in add
    assert avoid == "caterpillar tracks"
    assert dp.movement_prompt(reference.category("vehicle"), ["wheels", "rails"])[1] == ""


@pytest.mark.parametrize("name, prompt, expected", [
    ("Noodle Cart", "a hovering noodle cart with no wheels", ["hover"]),
    ("Buggy", "a scrapyard buggy with mismatched wheels and a roll cage", ["wheels"]),
    ("Tank", "a green battle tank", ["tracks"]),
    ("Hauler", "a fuel tank truck", ["wheels"]),
    ("Car", "a jet black car", ["wheels"]),
    ("Car", "a rocket car", ["wheels", "jets"]),
    ("Car", "a car with a cracked wing mirror", ["wheels"]),
    ("Craft", "a space ship", ["jets"]),
    ("Noodle Cart", "a sled without any wheels", []),
    ("Boat", "a boat floating on the water", ["water"]),
    ("Walker", "a mech on two legs", ["legs"]),
    ("Engine", "an old steam train", ["rails"]),
    ("Fighter", "a plane with swept wings and two thrusters", ["jets", "wings"]),
    ("Sled", "a sled without any wheels", []),
    ("Thing", "a red machine", []),
])
def test_an_unanswered_question_is_read_from_the_words(name, prompt, expected):
    assert dp.guess_movement(name, prompt) == expected


def test_words_that_say_nothing_leave_the_wheels_default_and_add_no_picture_words():
    assert dp.item_defaults("vehicle", "Thing", "a red machine", ["wheels"]) == [
        {"name": "wheels", "kind": "spin", "from": "category"}]
    assert dp.movement_prompt(reference.category("vehicle"), dp.guess_movement("Thing", "a red machine")) == ("", "")
    assert dp.item_defaults("vehicle", "Sled", "a sled with no wheels", ["wheels"]) == []


def test_a_named_door_comes_beside_the_wheels_and_goes_with_does_not_move():
    prompt = "a delivery van with a sliding door"
    assert dp.item_defaults("vehicle", "Van", prompt, ["wheels"]) == WHEELS + [{"name": "door", "kind": "hinge"}]
    assert dp.item_defaults("vehicle", "Van", prompt, ["wheels"], ["none"]) == []


def test_the_answer_wins_over_the_words():
    assert dp.item_defaults("vehicle", "Cart", "a cart", ["wheels"], ["hover"]) == []
    assert dp.item_defaults("vehicle", "Pod", "a pod with no wheels", ["wheels"], ["wheels"]) == WHEELS
    assert dp.default_hover("vehicle", "Pod", "a floating pod", ["wheels"]) is None


def test_other_categories_keep_reading_their_words():
    assert dp.item_defaults("prop_rigid", "Wheelbarrow", "", []) == [{"name": "wheel", "kind": "spin"}]
    assert dp.movement_in_force("prop_rigid", None, "boat", "a boat") == []
    with pytest.raises(dp.PartError, match="vehicles only"):
        dp.clean_movement(["wheels"], "prop_rigid")


def test_the_answer_is_cleaned_and_does_not_move_stands_alone():
    assert dp.clean_movement(["wings", "jets", "wings"], "vehicle") == ["jets", "wings"]
    assert dp.clean_movement([], "vehicle") is None
    for bad in (["none", "wheels"], ["teleport"]):
        with pytest.raises(dp.PartError):
            dp.clean_movement(bad, "vehicle")


@pytest.mark.parametrize("model, kept_out", [("zbase", True), ("zturbo", False)])
def test_keep_out_terms_reach_only_a_painter_with_a_negative_prompt(model, kept_out):
    add_negative = bool(reference.models()[model].get("negative"))
    assert add_negative == kept_out


# --- the endpoints ---------------------------------------------------------------------------------------------------


@pytest.fixture
def api(settings):
    from vgac.db import Project, session_factory
    from vgac.main import app

    with TestClient(app) as client:
        with session_factory()() as db:
            p = Project(name="p", platform_target="pc_mid")
            db.add(p)
            db.commit()
            pid = p.id
        yield client, pid


def _make(client, pid, **more):
    body = {"name": "Cart", "category": "vehicle", "style_preset": "cel", "prompt": "a noodle cart",
            "different_look": True, **more}
    return client.post(f"/api/projects/{pid}/assets", json=body)


def _hover(asset):
    """The motions that are on (speed, which is always set, left out)."""
    return {k: v for k, v in (asset["hover"] or {}).items() if v and k != "speed"}


def test_the_answer_is_stored_and_changing_it_moves_the_parts_and_the_hover(api):
    client, pid = api
    a = _make(client, pid, movement=["hover"]).json()
    assert (a["movement"], a["movement_set"], a["parts"], _hover(a)) == (["hover"], True, [], BOB)
    put = lambda body: client.put(f"/api/assets/{a['id']}", json=body).json()
    b = put({"movement": ["wheels"]})
    assert (b["parts"], b["hover"]) == (WHEELS, None)
    c = put({"movement": ["water"]})
    assert (c["parts"], _hover(c), c["make_it_move"]) == ([], ROCK, True)
    put({"parts": [{"name": "hatch", "kind": "hinge"}]})
    d = put({"movement": ["none"]})
    assert (d["parts"], d["hover"]) == ([], None)
    e = put({"movement": []})  # not answered again: read from "a noodle cart"
    assert (e["movement"], e["movement_set"], e["parts"]) == (["wheels"], False, WHEELS)


def test_a_tuned_hover_and_typed_parts_survive_a_new_answer(api):
    client, pid = api
    tuned = {"bob_x": 0.0, "bob_z": 0.8, "bob_y": 0.0, "tilt": 0.0, "circle": False, "speed": 0.5}
    a = _make(client, pid, movement=["hover"], hover=tuned, parts=[{"name": "hatch", "kind": "hinge"}]).json()
    b = client.put(f"/api/assets/{a['id']}", json={"movement": ["hover", "wheels"]}).json()
    assert b["hover"] == tuned
    assert b["parts"] == [{"name": "hatch", "kind": "hinge"}, {"name": "wheels", "kind": "spin"}]


def test_an_unanswered_vehicle_is_read_and_a_bad_answer_is_refused(api):
    client, pid = api
    a = _make(client, pid, prompt="a hovering noodle cart with no wheels").json()
    assert (a["movement"], a["movement_set"], a["parts"], _hover(a)) == (["hover"], False, [], BOB)
    assert _make(client, pid, movement=["none", "wheels"]).status_code == 400
    assert _make(client, pid, category="prop_rigid", movement=["wheels"]).status_code == 400
