"""Drawings, the further categories' keys and demo pictures (vgac/partial.py, graphs/qwen_edit.understood_graph): the
answers a drawing takes, its words, the stick figure switch, the view words switch, which demo pictures go along and
how they are wired. No card, no job; the jobs are in test_partial_jobs.py."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import yaml
from fastapi import HTTPException

from vgac import guidance, partial, reference
from vgac.graphs import qwen_edit as Q

CATEGORIES = Path(__file__).resolve().parents[1] / "vgac" / "data" / "categories"
FURTHER = ("quadruped", "winged", "multileg", "serpent", "prop_articulated", "foliage", "prop_rigid", "environment")
PERSON_WORDS = ("person", "people", "man", "woman", "rider", "driver", "wearer", "hand", "hands", "child", "he", "she", "they")


@pytest.fixture(autouse=True)
def _no_user_addons(monkeypatch):
    monkeypatch.setattr(reference, "_user_addons", lambda: {})


def ctx(category, look="painted", prompt=""):
    style = next(s for s in reference.styles() if s["id"] == look)
    lock = next(p["style_lock"] for p in reference.style_presets() if p["id"] == look)
    asset = NS(prompt=prompt, name="", category=category, style_preset=look, parts=[], held_item=None, items=[],
               movement=None, face_matters=None, equipment=None, id="x")
    return NS(asset=asset, project=NS(style_lock=lock), style=style, category={**reference.category(category), "id": category},
              platform="pc_mid")


class _keys:
    """Set keys of a category's `complete` for one test (the shipped lists are empty, the tables absent)."""

    def __init__(self, category, **keys):
        self.category, self.keys = category, keys

    def __enter__(self):
        self.c = reference.category(self.category)
        self.saved = dict(self.c.get("complete") or {})
        self.c["complete"] = {**self.saved, **self.keys}
        return self

    def __exit__(self, *exc):
        self.c["complete"] = self.saved


def _refused(category, look, raw, words=""):
    with pytest.raises(HTTPException) as e:
        partial.clean(category, look, raw, words)
    assert e.value.status_code == 400
    return e.value.detail


def say(sc, build, guide=None, demos_sent=0, **answers):
    words = partial.own_words(sc.asset, build)
    return partial.prompt(sc, {"answers": {"build": build, **answers}}, words, guide, demos_sent)


def drawing(shows="whole", what="", details=""):
    return {"shows": shows, "drawing": True, "what": what, "details": details}


# --- P2: the answers of a drawing --------------------------------------------------------------------------------------


def test_a_drawing_is_refused_until_its_look_is_listed():
    no = guidance.PARTIAL_NOT_DRAWING.format(look="Painted")
    assert _refused("humanoid", "painted", {"shows": "whole", "drawing": True}) == no
    with _keys("humanoid", part=["painted"]):  # a part list alone does not offer drawings
        assert _refused("humanoid", "painted", {"shows": "part", "drawing": True}) == no
    with _keys("humanoid", drawing=["painted"]):
        assert partial.clean("humanoid", "painted", {"shows": "whole", "drawing": True}, "a knight") == drawing()
        # a part that is a drawing needs both lists
        assert _refused("humanoid", "painted", {"shows": "part", "drawing": True}) == guidance.PARTIAL_NOT_PART.format(look="Painted")
        assert _refused("humanoid", "cel", {"shows": "whole", "drawing": True}) == guidance.PARTIAL_NOT_DRAWING.format(look=partial._look_label("cel"))
    with _keys("humanoid", drawing=["painted"], part=["painted"]):
        assert partial.clean("humanoid", "painted", {"shows": "part", "drawing": True}, "") == drawing("part")


def test_a_drawing_of_a_thing_needs_its_noun_and_is_always_asked():
    with _keys("vehicle", drawing=["painted"]):
        assert _refused("vehicle", "painted", {"shows": "whole", "drawing": True}) == guidance.PARTIAL_NO_NOUN
        got = partial.clean("vehicle", "painted", {"shows": "whole", "drawing": True}, "a sketch of a red bus")
        assert got == drawing(what="a red bus")
    assert partial.asked(drawing()) and partial.drawn_anew(drawing())
    assert not partial.drawn_anew({"shows": "whole", "drawing": False, "details": "x"})


def test_drawing_leads_are_exact_and_take_the_place_of_the_part_lead():
    person = say(ctx("humanoid", "painted", "A knight in red armour"), drawing())
    assert person.startswith(partial.PERSON_DRAWING_WHOLE.format(copy=partial.COPY))
    assert partial.PERSON_PART.split(".")[0] not in person
    person_part = say(ctx("humanoid", "painted", "A knight"), drawing("part"))
    assert person_part.startswith(partial.PERSON_DRAWING_PART.format(copy=partial.COPY))
    bus = say(ctx("vehicle", "painted", "a red bus"), drawing(what="a red bus"))
    assert bus.startswith(partial.THING_DRAWING_WHOLE.format(a_what="a red bus", what="red bus"))
    bus_part = say(ctx("vehicle", "painted", "a red bus"), drawing("part", what="a red bus"))
    assert bus_part.startswith(partial.THING_DRAWING_PART.format(a_what="a red bus", what="red bus"))
    # everything after the lead is the part's: the same light, what not to copy and look words
    plain = say(ctx("vehicle", "painted", "a red bus"), {"shows": "part", "drawing": False, "what": "a red bus", "details": ""})
    assert bus_part.split(partial.THING_DRAWING_PART.format(a_what="a red bus", what="red bus"))[1] == \
        plain.split(partial.THING_PART.format(a_what="a red bus", what="red bus"))[1]


def test_drawing_leads_are_the_designs_words():
    assert partial.PERSON_DRAWING_WHOLE.startswith("Picture 1 is a drawing of a character.")
    assert "finished and fully coloured" in partial.PERSON_DRAWING_PART
    assert partial.THING_DRAWING_WHOLE.endswith("Where the drawing has colours, keep them.")
    assert partial.THING_DRAWING_PART.endswith("invent the missing parts so that they match it.")


def test_stop_sentence_of_a_drawing():
    v = NS(metrics={"drawn": {"shows": "whole", "drawing": True}})
    assert partial.stop_reason(v) == guidance.STOP_DRAWING
    assert partial.stop_reason(NS(metrics={"drawn": {"shows": "part", "drawing": False}})) == guidance.STOP_PART
    assert partial.stop_reason(NS(metrics={"drawn": {"shows": "whole", "drawing": False}})) == guidance.STOP_CHANGE


def test_stick_figure_for_a_drawing_only_where_switched_on():
    assert partial.guide_for("humanoid", {"shows": "part", "drawing": False})
    assert not partial.guide_for("humanoid", drawing())
    assert not partial.guide_for("humanoid", drawing("part"))
    assert not partial.guide_for("humanoid", {"shows": "whole", "drawing": False, "details": "x"})
    assert not partial.guide_for("vehicle", drawing())
    with _keys("humanoid", drawing_guide=True):
        assert partial.guide_for("humanoid", drawing()) and partial.guide_for("humanoid", drawing("part"))
    with _keys("vehicle", drawing_guide=True):
        assert not partial.guide_for("vehicle", drawing())  # never in a category without the stick figure


# --- P3: the further categories' keys ------------------------------------------------------------------------------------


SHIPPED = {("prop_rigid", "part"): ["painted"], ("environment", "part"): ["painted"]}  # the further categories' looks that ship


def test_further_categories_ship_their_keys_with_their_canvas_and_chips():
    for cid in FURTHER:
        comp = yaml.safe_load((CATEGORIES / f"{cid}.yaml").read_text(encoding="utf8"))["complete"]
        for answer in partial.ANSWERS:
            assert comp[answer] == SHIPPED.get((cid, answer), []), f"{cid} {answer}"
            assert partial.offered(cid, "painted", answer) == bool(SHIPPED.get((cid, answer)))
        assert partial.size(cid) == ((1216, 1024) if cid == "winged" else (1024, 1024))
        assert not partial.guided(cid)
        pub = partial.public(reference.category(cid))
        assert pub is not None and pub["part"] == SHIPPED.get((cid, "part"), []) and pub["chips"]
        for chip in comp["chips"]:
            words = set(chip["text"].lower().rstrip(".").replace(",", "").split())
            assert not words & set(PERSON_WORDS), f"{cid} chip names a person: {chip['text']}"
            assert chip["text"].endswith(".")
        if not SHIPPED.get((cid, "part")):
            assert _refused(cid, "painted", {"shows": "part", "what": "a thing"}) == guidance.PARTIAL_NOT_PART.format(look="Painted")
        assert _refused(cid, "cel", {"shows": "part", "what": "a thing"}) == guidance.PARTIAL_NOT_PART.format(look=partial._look_label("cel"))


def test_view_words_switch():
    words = "the corner of a stone cottage"
    build = {"shows": "part", "drawing": False, "what": "a stone cottage", "details": ""}
    own = reference.category("environment")["view_lead"]
    assert say(ctx("environment", "painted", words), build).startswith(own)  # as shipped: the category's own
    with _keys("environment", view_lead=""):
        text = say(ctx("environment", "painted", words), build)
        assert own not in text and text.startswith("Picture 1 shows only part of a stone cottage.")
    with _keys("prop_rigid", view_lead="Seen from the front."):
        text = say(ctx("prop_rigid", "painted", "half a lantern"), {**build, "what": "a lantern"})
        assert text.startswith("Seen from the front. Picture 1") and reference.category("prop_rigid")["view_lead"] not in text


# --- H3: demo pictures ---------------------------------------------------------------------------------------------------

TRACKS = {"picture": "demo_tracks.png", "shows": "caterpillar tracks on a vehicle"}
SKIS = {"picture": "demo_skis.png", "shows": "skis on a vehicle", "words": ["ski", "skis"]}
RETRO = {"picture": "demo_look_retro64.png", "shows": "pictures in this art style"}
CAR = {"shows": "part", "drawing": False, "what": "a red car", "details": ""}


def test_no_demo_while_the_tables_are_empty():
    for movement in (None, ["tracks"], ["legs"], ["jets"]):
        assert partial.demos("vehicle", "painted", CAR, movement) == []
    assert partial.demos("vehicle", "painted", {**CAR, "details": "It runs on skis."}, None) == []


def test_demos_by_answer_by_word_and_by_look():
    with _keys("vehicle", demos={"tracks": TRACKS, "skis": SKIS}, look_demos={"retro64": RETRO}):
        assert partial.demos("vehicle", "painted", CAR, ["tracks"]) == [{"picture": "demo_tracks.png", "shows": TRACKS["shows"]}]
        assert partial.demos("vehicle", "painted", CAR, ["wheels"]) == []
        assert [d["picture"] for d in partial.demos("vehicle", "painted", {**CAR, "details": "It runs on two skis."}, None)] == ["demo_skis.png"]
        assert partial.demos("vehicle", "painted", {**CAR, "details": "A skier sticker."}, None) == []  # whole words only
        assert [d["picture"] for d in partial.demos("vehicle", "retro64", CAR, ["tracks"])] == ["demo_tracks.png", "demo_look_retro64.png"]
        # a whole picture that is edited gets none: it draws nothing new
        assert partial.demos("vehicle", "painted", {"shows": "whole", "drawing": False, "what": "", "details": "x"}, ["tracks"]) == []


def test_demo_sentences_are_numbered_after_the_pictures_and_only_for_those_sent():
    sc = ctx("vehicle", "retro64", "a red car")
    with _keys("vehicle", demos={"tracks": TRACKS}, look_demos={"retro64": RETRO}):
        none_sent = say(sc, CAR, movement=["tracks"])
        assert "only shows what" not in none_sent
        two = say(sc, CAR, demos_sent=2, movement=["tracks"])
        assert two.endswith(partial.DEMO.format(n=2, shows=TRACKS["shows"]) + " " + partial.DEMO.format(n=3, shows=RETRO["shows"]))
        one = say(sc, CAR, demos_sent=1, movement=["tracks"])
        assert one.endswith(partial.DEMO.format(n=2, shows=TRACKS["shows"]))
        assert one == none_sent + " " + partial.DEMO.format(n=2, shows=TRACKS["shows"])
    with _keys("humanoid", look_demos={"painted": RETRO}):
        text = say(ctx("humanoid", "painted", "A knight"), {"shows": "part", "drawing": False, "what": "", "details": ""}, guide=2, demos_sent=1)
        assert text.endswith(partial.GUIDE.format(n=2) + " " + partial.DEMO.format(n=3, shows=RETRO["shows"]))


def _refs(g, enc):
    """The pictures encoded as reference latents for one text encoder, in order, followed back from the sampler."""
    out, node = [], g[f"{enc}r"]["inputs"]["conditioning"][0]
    while g[node]["class_type"] == "ReferenceLatent":
        out.append(g[g[node]["inputs"]["latent"][0]]["inputs"]["pixels"][0])
        node = g[node]["inputs"]["conditioning"][0]
    assert node == enc
    return out[::-1]


def test_a_demo_is_understood_and_never_drawn_from():
    g = Q.understood_graph(["pic.png"], ["demo.png"], "p", 7, "x", 1024, 1024)
    assert "vae" not in g["pos"]["inputs"]  # no picture adds a latent of its own
    assert g["pos"]["inputs"]["image2"] == ["sc2", 0]  # the demo is seen by the text side
    assert _refs(g, "pos") == ["sc"]  # only the person's picture is drawn from
    assert g["negr"] == {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["posr", 0]}}
    assert g["img2"]["inputs"]["image"] == "demo.png"
    # the same wiring as the hover pads edit's meaning_graph
    m = Q.meaning_graph("pic.png", "demo.png", "p", 7, "x", 1024, 1024)
    assert {k: v["class_type"] for k, v in m.items() if k != "rl_pos"} == \
        {k: v["class_type"] for k, v in g.items() if k != "rl1_pos"}


def test_a_stick_figure_stays_drawn_from_beside_a_demo():
    g = Q.understood_graph(["pic.png", "guide.png"], ["demo.png"], "p", 7, "x", 1024, 1216)
    assert _refs(g, "pos") == ["sc", "sc2"]
    assert g["pos"]["inputs"]["image3"] == ["sc3", 0]
    assert g["negr"]["class_type"] == "ConditioningZeroOut"
    assert g["lat"]["inputs"]["width"] == 1024 and g["lat"]["inputs"]["height"] == 1216


def test_graphs_without_a_demo_are_unchanged():
    # compose_graph is what a part sends with no demo; it must keep the encoder's own latents
    g = Q.compose_graph(["pic.png", "guide.png"], "p", 7, "x", 1024, 1216)
    assert g["pos"]["inputs"]["vae"] == ["vae", 0] and not any(v["class_type"] == "ReferenceLatent" for v in g.values())
