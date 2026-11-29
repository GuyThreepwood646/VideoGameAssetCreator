"""Project rules (style_lock.rules): an add line joins the step 1 picture prompt, an avoid line joins the negative prompt
of a picture model that takes one. A rule is for all assets or for one asset category."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from test_api import client, fake_execute  # noqa: F401  (fixtures)

from vgac import reference
from vgac.stages import concept


def _sc(category="vehicle", rules=None):
    lock = {"rules": rules or []}
    return SimpleNamespace(project=SimpleNamespace(style_lock=lock),
                           asset=SimpleNamespace(prompt="a red cart", parts=[], category=category, equipment=None, held_item=None),
                           style=reference.style("cel"), category=reference.category(category))


WHEELS = {"scope": "vehicle", "add": "smooth hubless wheels", "avoid": "tires"}
ALL_RULE = {"scope": "all", "add": "a bright sun", "avoid": "watermark"}


def test_an_add_line_for_the_asset_type_is_in_the_prompt():
    assert "smooth hubless wheels." in concept.build_prompt(_sc("vehicle", [WHEELS]), {})


def test_an_add_line_for_another_type_is_not_in_the_prompt():
    assert "smooth hubless wheels" not in concept.build_prompt(_sc("prop_rigid", [WHEELS]), {})


def test_an_all_assets_rule_reaches_every_type():
    assert "a bright sun." in concept.build_prompt(_sc("prop_rigid", [ALL_RULE]), {})
    assert "a bright sun." in concept.build_prompt(_sc("vehicle", [ALL_RULE]), {})


def test_the_rule_sits_after_the_style_words_and_before_the_hair_and_face_sentences():
    sc = _sc("vehicle", [WHEELS])
    sc.project.style_lock["prompt_block"] = "hand-painted fantasy"
    p = concept.build_prompt(sc, {})
    assert p.index("hand-painted fantasy") < p.index("smooth hubless wheels.")


def test_no_rules_leave_the_prompt_as_before():
    assert concept.build_prompt(_sc("vehicle", []), {}) == concept.build_prompt(_sc("vehicle"), {})


def test_the_avoid_line_reaches_a_picture_model_that_takes_a_negative_prompt():
    assert concept.negative_terms(_sc("vehicle", [WHEELS]), "zbase", "text") == "text, tires"


def test_the_avoid_line_is_not_sent_to_a_model_without_a_negative_prompt():
    # Z-Image Turbo (zturbo) has negative: false in models.yaml, so the wish is written as an add line instead.
    assert concept.negative_terms(_sc("vehicle", [WHEELS]), "zturbo", "text") == "text"
    assert concept.negative_terms(_sc("vehicle", [WHEELS]), "zturbo", None) is None


def test_an_avoid_line_for_another_type_is_not_in_the_negative_prompt():
    assert concept.negative_terms(_sc("prop_rigid", [WHEELS]), "zbase", None) is None


def test_the_negative_is_unchanged_with_no_rules():
    assert concept.negative_terms(_sc("vehicle", []), "zbase", "text") == "text"


def test_a_rule_with_no_lines_is_dropped_and_the_text_is_cleaned(client):
    lock = {"model": "zturbo", "rules": [
        {"scope": "vehicle", "add": "  smooth   hubless wheels ", "avoid": " tires "},
        {"scope": "all", "add": "", "avoid": ""},
    ]}
    p = client.post("/api/projects", json={"name": "R", "style_lock": lock}).json()
    assert p["style_lock"]["rules"] == [{"scope": "vehicle", "add": "smooth hubless wheels", "avoid": "tires"}]


def test_a_rule_for_an_unknown_asset_type_is_refused(client):
    lock = {"model": "zturbo", "rules": [{"scope": "dragon_pet", "add": "wings", "avoid": ""}]}
    r = client.post("/api/projects", json={"name": "R", "style_lock": lock})
    assert r.status_code == 400 and "dragon_pet" in r.json()["detail"]


def test_rules_survive_a_save_of_the_look(client):
    p = client.post("/api/projects", json={"name": "R", "style_lock": {"model": "zturbo"}}).json()
    lock = {"model": "zturbo", "rules": [{"scope": "all", "add": "soft light", "avoid": ""}]}
    saved = client.put(f"/api/projects/{p['id']}", json={"style_lock": lock}).json()
    assert saved["style_lock"]["rules"] == [{"scope": "all", "add": "soft light", "avoid": ""}]
    again = client.get(f"/api/projects/{p['id']}").json()
    assert again["style_lock"]["rules"] == saved["style_lock"]["rules"]
