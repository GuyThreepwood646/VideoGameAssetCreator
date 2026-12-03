"""The combine instruction's words by kind of asset (vgac/compose.py): a person's are pinned byte for byte, anything
else is asked for as one whole thing of its category's noun with no word of a person, and the clothes and hair check
(stages/concept.compose_check) runs for people only."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from own_images_helpers import b64, cut, figure
from test_own_images_api import _asset, _project, client, engine, wait_job  # noqa: F401  (fixtures)
from vgac import compose, reference

GOLDEN = json.loads((Path(__file__).parent / "data" / "compose_person_goldens.json").read_text(encoding="utf-8"))
CREATURES = {"quadruped": "creature", "winged": "flying creature", "multileg": "creature", "serpent": "creature"}
THINGS = {"vehicle": "vehicle", "prop_rigid": "prop", "prop_articulated": "prop", "environment": "scenery piece",
          "foliage": "plant", "material": "material"}
OTHERS = {**CREATURES, **THINGS}
PERSON_WORDS = re.compile(r"\b(person|people|character|hair|clothes|full-body)\b", re.I)
EVERY_ROLE = [{"role": r} for r in ("character", "face", "body", "outfit", "other")]  # more than three: a sheet too


def _prompt(category: str, roles=EVERY_ROLE) -> str:
    return compose.compose_prompt(roles, compose.plan_inputs(roles), "Look words.", reference.category(category))


def _no_person(text: str) -> None:
    found = PERSON_WORDS.findall(text)
    assert not found, f"words of a person: {found}"


def test_every_category_is_covered_and_only_the_humanoid_is_a_person():
    ids = {c["id"] for c in reference.categories()}
    assert ids == {"humanoid", *OTHERS}
    assert [i for i in sorted(ids) if compose.is_person(reference.category(i))] == ["humanoid"]


@pytest.mark.parametrize("name", sorted(GOLDEN["prompts"]))
def test_a_persons_prompt_is_unchanged(name):
    roles = GOLDEN["roles"][name]
    assert _prompt("humanoid", roles).encode() == GOLDEN["prompts"][name].encode()


@pytest.mark.parametrize("category", sorted(OTHERS))
def test_anything_else_is_one_whole_thing_of_its_noun(category):
    noun = OTHERS[category]
    face = "the face and the head" if category in CREATURES else "the front"
    assert _prompt(category) == (
        f"Draw one new picture of one whole {noun} that combines these pictures. "
        f"Take the whole {noun}, except what the other pictures replace from Picture 1. "
        f"Take {face} from Picture 2. "
        "Picture 3 is a sheet of 3 pictures side by side. Take from it: picture 1 on it, from the left: the body: its "
        "build, height and proportions; picture 2 on it, from the left: the outer parts, fittings and gear; picture 3 "
        "on it, from the left: the details it shows. "
        f"It is the same one {noun} throughout. Keep its shape, colours, surfaces and markings exactly as the pictures "
        "show them. Do not copy the pictures' backgrounds, poses, lighting or camera angles; the next sentences only "
        "set how it is drawn and posed. Look words. Plain light grey background with nothing else in the picture.")
    _no_person(_prompt(category))


def test_the_persons_own_note_stays_as_typed():
    roles = [{"role": "outfit", "note": "red canvas cover."}, {"role": "unknown"}]
    text = _prompt("vehicle", roles)
    assert "the outer parts, fittings and gear (red canvas cover)" in text and "the details it shows" in text


# --- planted faults: each puts a person's words back and must be caught ------------------------------------------------


def test_plant_the_person_sentence_back_for_a_vehicle_is_caught(monkeypatch):
    monkeypatch.setattr(compose, "is_person", lambda category: True)
    with pytest.raises(AssertionError, match="words of a person"):
        _no_person(_prompt("vehicle"))


def test_plant_hair_words_for_a_thing_is_caught(monkeypatch):
    monkeypatch.setitem(compose.OTHER_ROLE_WORDS, "face", compose.ROLE_WORDS["face"])
    with pytest.raises(AssertionError, match="hair"):
        _no_person(_prompt("prop_rigid"))


# --- through the job --------------------------------------------------------------------------------------------------


def _combine(client, engine, category: str) -> dict:  # noqa: F811
    pictures = [{"role": r, "image": b64(cut(figure("a")) if r == "face" else figure("a"))} for r in ("body", "outfit")]
    a = _asset(client, _project(client)["id"], category=category, prompt="a red one", features=pictures)
    started = a["compose"]
    assert wait_job(client, started["job"]["id"])["status"] == "done"
    v = client.get(f"/api/versions/{started['version']['id']}").json()
    graph = [c for c in engine["comfy"] if c["message"].startswith("combining")][-1]["graph"]
    assert graph["pos"]["inputs"]["prompt"] == v["params"]["prompt"]
    return v


def _checks(v: dict) -> set[str]:
    return {c["name"] for c in v["metrics"]["checks"]}


def test_a_persons_combine_keeps_its_words_and_its_clothes_and_hair_check(client, engine):  # noqa: F811
    v = _combine(client, engine, "humanoid")
    assert v["params"]["prompt"].startswith("Draw one new full-body picture of a single character")
    assert "Keep the hair (its colour, length and style) and the clothes" in v["params"]["prompt"]
    assert "compose_match" in _checks(v)


@pytest.mark.parametrize("category", ["vehicle", "prop_rigid", "quadruped"])
def test_a_combine_of_anything_else_asks_for_no_person_and_is_not_checked_for_one(client, engine, category):  # noqa: F811
    v = _combine(client, engine, category)
    assert v["params"]["prompt"].startswith(f"Draw one new picture of one whole {OTHERS[category]} that combines")
    assert "single character" not in v["params"]["prompt"] and "Keep the hair" not in v["params"]["prompt"]
    assert "compose_match" not in _checks(v)


def test_plant_the_check_back_for_a_thing_is_caught(client, engine, monkeypatch):  # noqa: F811
    monkeypatch.setattr(compose, "is_person", lambda category: True)
    assert "compose_match" in _checks(_combine(client, engine, "vehicle"))
