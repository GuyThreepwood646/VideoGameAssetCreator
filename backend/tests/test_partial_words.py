"""The words of a step 1 picture drawn from the person's one picture (vgac/partial.py): the noun line, the own words,
the prompt in order, the head rule, the answers that are refused, the category keys and how much of a person a picture
shows. No card, no job."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import yaml
from fastapi import HTTPException

from vgac import compose, guidance, partial, people, reference

DATA = Path(__file__).resolve().parent / "data"
CATEGORIES = Path(__file__).resolve().parents[1] / "vgac" / "data" / "categories"


@pytest.fixture(autouse=True)
def _no_user_addons(monkeypatch):
    monkeypatch.setattr(reference, "_user_addons", lambda: {})


def ctx(category, look, prompt="", movement=None, equipment=None, held_item=None):
    style = next(s for s in reference.styles() if s["id"] == look)
    lock = next(p["style_lock"] for p in reference.style_presets() if p["id"] == look)
    asset = NS(prompt=prompt, name="", category=category, style_preset=look, parts=[], held_item=held_item, items=[],
               movement=movement, face_matters=None, equipment=equipment, id="x")
    return NS(asset=asset, project=NS(style_lock=lock), style=style, category={**reference.category(category), "id": category},
              platform="pc_mid")


def part(what="", details=""):
    return {"shows": "part", "drawing": False, "what": what, "details": details}


def whole(details):
    return {"shows": "whole", "drawing": False, "what": "", "details": details}


def say(sc, build, **answers):
    """The prompt the drawing sends, from these answers, with the person's own words as compose.start stores them."""
    words = partial.own_words(sc.asset, build)
    guide = 2 if sc.category["id"] == "humanoid" and build["shows"] == "part" else None
    return partial.prompt(sc, {"answers": {"build": build, **answers}}, words, guide)


# --- G1: the noun line and the own words --------------------------------------------------------------------------------

NOUNS = [  # typed, the noun with its article, the own words sent when the line is left as it was read
    ("a red sports car", "a red sports car", ""),
    ("the front of a red sports car", "a red sports car", ""),
    ("The front half of my car", "a car", ""),
    ("half of my car. Make it blue", "a car", "Make it blue."),
    ("a dog's head", "a dog", ""),
    ("Mr. Whippy ice cream van", "a Mr. Whippy ice cream van", ""),
    ("My old Ford pickup", "an old Ford pickup", ""),
    ("two crossed swords", "two crossed swords", ""),
    ("sunglasses", "sunglasses", ""),
    ("a pair of boots", "a pair of boots", ""),
    ("the Eiffel Tower", "the Eiffel Tower", ""),
    ("unicorn plush", "a unicorn plush", ""),
    ("umbrella", "an umbrella", ""),
    ("a 1967 Ford Mustang 2.0 coupe, deep blue", "a 1967 Ford Mustang 2.0 coupe", "a 1967 Ford Mustang 2.0 coupe, deep blue."),
    ("left side of a truck", "a truck", ""),
    ("a close-up of the left half of a noodle cart", "a noodle cart", ""),
    ("the cab of a truck", "a truck", ""),
    ("head of a dragon", "a dragon", ""),
    ("bus", "a bus", ""),
    ("An orange delivery truck with a crane, three roof lights. It has rust.", "an orange delivery truck",
     "an orange delivery truck with a crane, three roof lights. It has rust."),
    ("one corner of a house", "a house", ""),
    ("a top hat", "a top hat", ""),
    ("a half-timbered house", "a half-timbered house", ""),
    ("a picture of my dog", "a dog", ""),
    ("a hover truck", "a hover truck", ""),
    ("a forest ranger: a hooded cloak", "a forest ranger", "a forest ranger: a hooded cloak."),
    ("", "", ""),
    ("A truck.", "a truck", ""),
    ("half a car", "a car", ""),
    ("half a red sports car", "a red sports car", ""),
    ("a photo of half a car", "a car", ""),
    ("half an orange", "an orange", ""),
    ("front view of a car", "a car", ""),
    ("the upper body of a robot", "a robot", ""),
    ("A 4x4. Blue.", "a 4x4", "Blue."),
    ("A Model 5. Blue.", "a Model 5", "Blue."),
    ("a blue sports car", "a blue sports car", ""),
    ("red car front", "a red car front", ""),
    ("a car cut in half", "a car cut in half", ""),
    ("The picture shows the front of a truck", "the picture shows the front of a truck", ""),
    ("my son's bike", "a son's bike", ""),
]


@pytest.mark.parametrize("typed,want,words", NOUNS)
def test_noun_is_read_once_and_the_same_again(typed, want, words):
    got = partial.noun(typed)[0]
    assert got == want
    assert partial.noun(got)[0] == want  # a fixed point: the line read again gives the same noun and article
    assert partial.thing_words(typed, got) == words


def test_noun_line_list_is_complete():
    assert len(NOUNS) == 41


def test_the_line_sends_its_noun_with_the_article_and_an_edited_line_wins():
    def what(typed):
        return partial.clean("vehicle", "painted", {"shows": "part"}, typed)["what"]

    with _offered("vehicle", "part"):
        assert partial.THING_PART.format(a_what=what("a pair of boots"), what="x").startswith("Picture 1 shows only part of a pair of boots.")
        assert what("the Eiffel Tower") == "the Eiffel Tower"
        assert what("a 1967 Ford Mustang 2.0 coupe, deep blue") == "a 1967 Ford Mustang 2.0 coupe"
        # The line edited to "a red car": the typed tail stays with the new noun.
        assert partial.thing_words("red car front, two doors", "a red car") == "a red car, two doors."
        long = "a " + "very " * 40 + "long car"
        built = partial.clean("vehicle", "painted", {"shows": "part", "what": long}, "")
        assert len(built["what"]) == partial.WHAT_MAX


# --- G2: golden prompts, as the confirm card run sent them ----------------------------------------------------------------

GOLDEN = json.loads((DATA / "partial_goldens.json").read_text(encoding="utf8"))


def test_golden_prompts_match_the_confirm_run():
    rows = {
        "person, part, painted": say(ctx("humanoid", "painted", "A woman in a mustard yellow knit sweater, dark blue jeans and white sneakers"), part()),
        "robot, part, realistic": say(ctx("humanoid", "realistic_pbr", "A robot with a white and orange body, black ribbed joints and flat orange feet"), part()),
        "pickup, part": say(ctx("vehicle", "painted", "a red pickup truck with a black roll bar"), part("a red pickup truck")),
        "hover car, part, pads shown": say(ctx("vehicle", "painted", "a hover car", ["hover"]), part("a hover car"), movement=["hover"]),
        "noun with a colour": say(ctx("vehicle", "painted", "a blue sports car"), part("a blue sports car")),
        "person, whole, change": say(ctx("humanoid", "realistic_pbr"), whole("He now wears a black leather jacket and dark blue jeans.")),
    }
    assert rows == GOLDEN


def test_person_part_order_and_one_head_sentence():
    text = say(ctx("humanoid", "painted", "A man in a green flannel shirt"), part())
    assert text.startswith(partial.PERSON_PART.format(copy=partial.COPY))
    assert "head to feet" in text and "head to shoes" not in text
    order = [text.index(s) for s in (partial.LIGHT_PERSON, partial.STYLED, partial.DONT_PERSON, partial.GUIDE.format(n=2))]
    assert order == sorted(order) and text.endswith(partial.GUIDE.format(n=2))
    assert "{" not in text
    look = ctx("humanoid", "painted").style["prompt_block"].strip()
    lock = partial.reference.step1_lock(ctx("humanoid", "painted").project.style_lock, "painted").get("prompt_block")
    assert (lock or look).strip() in text  # the look words are there


def test_realistic_people_get_no_style_sentence():
    assert partial.STYLED not in say(ctx("humanoid", "realistic_pbr", "A man"), part())


def test_follow_only_when_something_follows_and_that_only_with_a_colour():
    plain = say(ctx("vehicle", "painted", "a truck"), part("a truck"))
    assert partial.FOLLOW not in plain and "It is a truck." not in plain
    asked = say(ctx("vehicle", "painted", "a truck"), part("a truck", "It has a roof rack."))
    assert partial.FOLLOW in asked and asked.index(partial.FOLLOW) < asked.index("It has a roof rack.")
    coloured = say(ctx("vehicle", "painted", "a blue sports car"), part("a blue sports car"))
    assert "It is a blue sports car." in coloured and coloured.index(partial.FOLLOW) < coloured.index("It is a blue sports car.")
    assert not partial.coloured("a sports car") and partial.coloured("a Grey van")


def test_whole_picture_sends_change_alone_with_the_rules():
    sc = ctx("prop_rigid", "painted")
    sc.project = NS(style_lock={**sc.project.style_lock, "rules": [{"scope": "all", "add": "Everything is weathered"}]})
    text = say(sc, whole("It has a roof rack."))
    assert text == ("Change this picture: It has a roof rack. Everything else stays exactly the same: the same shape, parts, "
                    "colours, view, size and position, plain light grey background. Everything is weathered.")
    assert compose.HOVER[:20] not in text and partial.LIGHT_THING not in text


def test_held_item_block_takes_the_place_of_the_pose_block():
    sc = ctx("vehicle", "painted", "a truck", held_item={"type": "sword", "label": "sword"})
    text = say(sc, part("a truck"))
    assert sc.category["pose_block"] not in text


# --- G5: movement of a part ----------------------------------------------------------------------------------------------


def test_movement_of_a_part():
    sc = ctx("vehicle", "painted", "a truck")
    cat = sc.category
    floating = cat["pose_block_floating"]
    nothing = say(sc, part("a truck"))
    assert partial.SHOWN not in nothing and floating not in nothing and cat["pose_block"] in nothing
    shown = say(ctx("vehicle", "painted", "a truck", ["hover"]), part("a truck"), movement=["hover"])
    assert partial.SHOWN in shown and floating in shown and shown.count(partial.SHOWN) == 1
    assert cat["movement"]["hover"]["add"] not in shown  # the category's own hover sentence is for painted pictures only
    with_wheels = say(ctx("vehicle", "painted", "a truck"), part("a truck"), movement=["wheels", "hover"])
    assert partial.SHOWN not in with_wheels and cat["pose_block"] in with_wheels
    assert cat["movement"]["wheels"]["add"] in with_wheels
    named = say(ctx("vehicle", "painted", "a hover truck"), part("a hover truck"))
    assert floating in named and partial.SHOWN not in named
    still = say(ctx("vehicle", "painted", "a truck"), part("a truck"), movement=["none"])
    assert partial.FOLLOW not in still
    assert "now a hover" not in shown + named + nothing  # the pads edit is never part of this route


# --- G6: the head rule ---------------------------------------------------------------------------------------------------

OUTFITS = ["A woman in a mustard yellow knit sweater, dark blue jeans and white sneakers",
           "a ranger with a hooded green cloak and a longbow",
           "A knight holding his helmet under his arm",
           "A pilot without a helmet"]


@pytest.mark.parametrize("words", OUTFITS)
def test_a_face_that_shows_gets_the_face_sentence(words):
    assert partial.head_shown(words, None)


@pytest.mark.parametrize("words,face", [("a helmeted knight", None), ("a robot", None), ("A woman in a red coat", False)])
def test_a_hidden_head_gets_no_face_sentence(words, face):
    assert not partial.head_shown(words, face)
    sc = ctx("humanoid", "painted", words)
    text = partial.prompt(sc, {"answers": {"build": part(), "face_matters": face}}, words, 2)
    face_line = (sc.style.get("face") or {}).get("sentence") or ""
    assert not face_line or " ".join(face_line.split()) not in text
    assert partial.COPY in text


def test_details_never_decide_the_head():
    assert partial.head_shown("A woman", None)  # a helmet asked for in the details does not change the head rule


def test_no_keep_clothes_sentence_is_ever_sent():
    for words in ("", "A man in a red coat"):
        text = say(ctx("humanoid", "painted", words), part(details="They wear brown leather boots."))
        assert "outfit matches" not in text


# --- G8: items set aside -------------------------------------------------------------------------------------------------


def _aside(prompt, types):
    return NS(prompt=prompt, category="humanoid", equipment={"choice": "separate", "set_aside": [{"type": t} for t in types]})


def test_held_items_set_aside_leave_the_words():
    assert partial.person_words(_aside("a ranger with a sword at his hip and a green cloak", ["sword"])) == "a ranger with a green cloak"
    assert partial.person_words(_aside("A knight holding a sword and a shield", ["sword", "shield"])) == "A knight"


@pytest.mark.parametrize("words", ["A man in a baseball cap, jeans and a white shirt",
                                   "A soldier in a helmet, olive jacket and combat boots",
                                   "A woman. They wear a red cap, leather jacket, a messenger bag and boots.",
                                   "A sword-wielding knight in red", "a sword"])
def test_worn_items_and_odd_cuts_keep_the_words_whole(words):
    types = ["cap", "helmet", "bag", "sword", "hat"]
    assert partial.person_words(_aside(words, types)) == words


def test_worn_items_set_aside_stay_in_the_words():
    assert partial.person_words(_aside("A ranger with a green cloak and a backpack", ["backpack"])) == \
        "A ranger with a green cloak and a backpack"
    assert partial.person_words(_aside("A guard with a spear and a helmet", ["spear", "helmet"])) == "A guard with a helmet"


def test_no_items_no_change():
    assert partial.person_words(NS(prompt="A man", category="humanoid", equipment=None)) == "A man"


# --- answers refused --------------------------------------------------------------------------------------------------


class _offered:
    """Fill a category's look lists for one test (the shipped lists are empty)."""

    def __init__(self, category, *answers, looks=("painted",)):
        self.category, self.answers, self.looks = category, answers, looks

    def __enter__(self):
        self.c = reference.category(self.category)
        self.saved = dict(self.c.get("complete") or {})
        self.c["complete"] = {**self.saved, **{a: list(self.looks) for a in self.answers}}

    def __exit__(self, *exc):
        self.c["complete"] = self.saved


def _refused(category, look, raw, words=""):
    with pytest.raises(HTTPException) as e:
        partial.clean(category, look, raw, words)
    assert e.value.status_code == 400
    return e.value.detail


def test_clean_answers_and_refusals():
    assert partial.clean("vehicle", "painted", None, "") is None
    assert partial.clean("vehicle", "painted", {"shows": "whole"}, "") is None  # nothing asked: today's route
    assert partial.clean("vehicle", "painted", {"shows": "whole", "details": "  "}, "") is None
    assert _refused("vehicle", "painted", {"shows": "part"}) == guidance.PARTIAL_NOT_PART.format(look="Painted")
    assert _refused("humanoid", "painted", {"shows": "whole", "details": "Blue."}) == guidance.PARTIAL_NOT_CHANGE.format(look="Painted")
    assert _refused("vehicle", "painted", {"shows": "part", "gear": "replace"}) == guidance.PARTIAL_UNKNOWN
    assert _refused("vehicle", "painted", {"shows": "part", "choices": {}}) == guidance.PARTIAL_UNKNOWN
    assert _refused("material", "painted", {"shows": "part"}) == guidance.PARTIAL_MATERIAL
    with _offered("vehicle", "part"):
        assert _refused("vehicle", "cel", {"shows": "part", "drawing": True}) == guidance.PARTIAL_NOT_DRAWING.format(look=partial._look_label("cel"))
        assert partial.clean("vehicle", "painted", {"shows": "part", "drawing": True, "what": "a car"}, "")["drawing"] is True
        assert _refused("vehicle", "painted", {"shows": "part"}) == guidance.PARTIAL_NO_NOUN
        assert _refused("vehicle", "painted", {"shows": "part", "what": "a car", "details": "x" * 401}) == guidance.PARTIAL_DETAILS_LONG
        assert _refused("vehicle", "cel", {"shows": "part", "what": "a car"}) == guidance.PARTIAL_NOT_PART.format(look=partial._look_label("cel"))
        assert partial.clean("vehicle", "painted", {"shows": "part"}, "the front of a red car") == part("a red car")
        # A whole vehicle changed in words is not offered, also with Painted in its part list.
        assert _refused("vehicle", "painted", {"shows": "whole", "details": "Blue."}) == guidance.PARTIAL_NOT_CHANGE.format(look="Painted")
    with _offered("humanoid", "change"):
        assert partial.clean("humanoid", "painted", {"shows": "whole", "details": "Blue."}, "") == whole("Blue.")
    with _offered("humanoid", "part"):
        assert partial.clean("humanoid", "painted", {"shows": "part", "what": "ignored"}, "a man") == part()


def test_look_names_in_refusals_are_plain():
    assert "{" not in guidance.PARTIAL_NOT_PART.format(look=partial._look_label("realistic_pbr"))
    assert partial._look_label("realistic_pbr") != "realistic_pbr"


# --- G26: the category keys ----------------------------------------------------------------------------------------------

NEGATIVE = re.compile(r"(?i)\b(no|not|without|never|cannot)\b|Picture 1")


def _complete_keys():
    for path in sorted(CATEGORIES.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf8"))
        if data.get("complete"):
            yield path.stem, data["complete"]


# The looks each answer ships with; every other list is empty.
SHIPPED = {("vehicle", "drawing"): ["painted"], ("prop_rigid", "part"): ["painted"],
           ("environment", "part"): ["painted"]}


def test_shipped_lists_are_the_won_looks_and_chips_say_what_is_added():
    looks = {s["id"] for s in reference.styles()}
    found = dict(_complete_keys())
    assert set(found) == {"humanoid", "vehicle", "quadruped", "winged", "multileg", "serpent", "prop_articulated", "foliage",
                          "prop_rigid", "environment"}
    for cid, comp in found.items():
        for answer in partial.ANSWERS:
            assert comp.get(answer, []) == SHIPPED.get((cid, answer), []), f"{cid} {answer}"
        labels = [c["label"] for c in comp["chips"]]
        assert len(labels) == len(set(labels))
        for chip in comp["chips"]:
            assert set(chip) == {"label", "text"} and chip["text"].endswith(".")
            assert not NEGATIVE.search(chip["text"]), chip["text"]
            assert "hover" not in chip["text"].lower()
        assert set(comp) <= {"part", "change", "drawing", "size", "guide", "chips", "drawing_guide", "view_lead", "demos",
                             "look_demos"}
        assert not comp.get("demos") and not comp.get("look_demos")  # each demo ships only after its own trial
    assert found["humanoid"]["size"] == [1024, 1216] and found["humanoid"]["guide"] == "skeleton"
    assert found["vehicle"]["size"] == [1024, 1024] and "guide" not in found["vehicle"]
    assert "change" not in found["vehicle"]  # lost its trial: never offered


def test_only_the_won_looks_are_offered_as_shipped():
    for cid in ("humanoid", "vehicle", "prop_rigid", "environment", "foliage"):
        for look in (s["id"] for s in reference.styles()):
            for answer in partial.ANSWERS:
                assert partial.offered(cid, look, answer) == (look in SHIPPED.get((cid, answer), [])), (cid, look, answer)
    assert partial.public(reference.category("material")) is None
    assert partial.public(reference.category("prop_rigid"))["part"] == ["painted"]
    assert partial.public(reference.category("vehicle"))["drawing"] == ["painted"]
    assert partial.public(reference.category("vehicle"))["part"] == []


def test_hover_edit_words_are_not_in_the_movement_sentences():
    vehicle = yaml.safe_load((CATEGORIES / "vehicle.yaml").read_text(encoding="utf8"))
    assert "built without wheels" not in json.dumps(vehicle.get("movement"))


# --- G27: how much of a person the picture shows ---------------------------------------------------------------------


def _person(seen: set[int], outside: set[int] = frozenset()):
    lm = [[0.5, 0.5, 0.9 if i in seen else 0.1] for i in range(33)]
    for i in outside:
        lm[i] = [1.3, 0.5, 0.9]
    return {"box": [0, 0, 1, 1], "score": 0.9, "landmarks": lm}


@pytest.mark.parametrize("seen,want", [
    (set(range(11)), "face"),
    (set(range(13)), "chest"),
    (set(range(13)) | {23, 24}, "thighs"),
    (set(range(13)) | {23, 24, 25, 26}, "knees"),
    (set(range(33)), "whole"),
])
def test_people_shows(seen, want):
    assert people.shows(_person(seen)) == want


def test_people_shows_counts_only_points_inside_the_picture():
    assert people.shows(_person(set(range(33)), outside={23})) == "chest"
    assert people.shows(None) is None


def test_people_endpoint_answers_shows_and_not_the_landmarks(monkeypatch, settings):
    from fastapi.testclient import TestClient
    from PIL import Image

    from own_images_helpers import b64
    from vgac.main import app

    monkeypatch.setattr(people, "find", lambda img: {"status": "ok", "people": [_person(set(range(13)))]})
    with TestClient(app) as c:
        r = c.post("/api/people", json={"image": b64(Image.new("RGB", (64, 64), (200, 200, 200)))}).json()
    assert r["shows"] == "chest"
    assert "landmarks" not in json.dumps(r)
    assert set(r["people"][0]) == {"box", "score"}
