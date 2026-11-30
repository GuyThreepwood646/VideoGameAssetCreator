"""When the person chose another look for one asset, step 1's words, painter, add-ons, palette and avoid list come from
that look and the project's rules still apply; the project's own painter choice is used by assets of its look."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from vgac import reference
from vgac.stages import concept

from test_api import client, fake_execute  # noqa: F401  (fixtures)

LOOKS = {p["id"]: p["style_lock"] for p in reference.style_presets()}
RULE = {"scope": "all", "add": "A brass badge on the chest", "avoid": "capes"}
OWN_WORDS = "Painted in the colours of an old travel poster."
OWN_PALETTE = ["#ff00ff"]


def _sc(project_look: str, asset_look: str, platform: str = "pc_mid", **lock):
    stored = {**LOOKS[project_look], "rules": [RULE], **lock}
    return SimpleNamespace(project=SimpleNamespace(style_lock=stored), platform=platform,
                           asset=SimpleNamespace(prompt="a lighthouse keeper", parts=[], category="humanoid", equipment=None,
                                                 held_item=None, style_preset=asset_look),
                           style=reference.style(asset_look), category=reference.category("humanoid"))


def _palette(sc, colours) -> str:
    return concept.palette_sentence(colours, sc.style.get("palette_wording"))


@pytest.mark.parametrize("asset_look", sorted(LOOKS))
@pytest.mark.parametrize("project_look", sorted(LOOKS))
def test_every_look_in_every_project_look(project_look, asset_look):
    # The project's look was edited by hand: its own words and palette, which only its own look's assets take.
    sc = _sc(project_look, asset_look, prompt_block=OWN_WORDS, palette=OWN_PALETTE, negative="fog")
    prompt = concept.build_prompt(sc, {})
    lock = concept.look_lock(sc)
    own = LOOKS[asset_look]
    if asset_look == project_look:
        words, palette, negative = OWN_WORDS, OWN_PALETTE, "fog"
    else:
        words, palette, negative = own["prompt_block"].strip(), own["palette"], own["negative"]
        assert OWN_WORDS not in prompt and LOOKS[project_look]["prompt_block"].strip() not in prompt
        assert concept.resolve_model(sc, {}) == reference.style(asset_look)["model"]
    assert words in prompt
    assert _palette(sc, palette) in prompt
    assert lock.get("negative") == negative
    assert lock["rules"] == [RULE] and "A brass badge on the chest." in prompt
    assert concept.negative_terms(sc, "zbase", lock.get("negative")).endswith("capes")


def test_a_custom_project_look_with_no_look_named_keeps_its_words():
    sc = _sc("painted", "cel", preset=None, prompt_block=OWN_WORDS)
    assert OWN_WORDS in concept.build_prompt(sc, {})


def test_the_projects_painter_is_used_by_its_own_looks_assets_only():
    assert concept.resolve_model(_sc("painted", "painted", model="chroma"), {}) == "chroma"
    assert concept.resolve_model(_sc("painted", "cel", model="chroma"), {}) == reference.style("cel")["model"]
    assert concept.resolve_model(_sc("painted", "painted", model="chroma"), {"model": "klein"}) == "klein"  # chosen for the asset
    assert concept.resolve_model(_sc("painted", "painted", platform="high"), {}) == "zbase"  # the suggestion for it
    assert concept.resolve_model(_sc("painted", "painted"), {}) == "zturbo"


def test_the_suggestion_names_the_projects_painter(client):  # noqa: F811
    p = client.post("/api/projects", json={"name": "P", "style_lock": {**LOOKS["painted"], "model": "chroma"}}).json()
    ask = {"category": "humanoid", "platform": "pc_mid", "project_id": p["id"]}
    assert client.get("/api/suggest", params={**ask, "style": "painted"}).json()["model"] == "chroma"
    assert client.get("/api/suggest", params={**ask, "style": "cel"}).json()["model"] == reference.style("cel")["model"]
    a = client.post(f"/api/projects/{p['id']}/assets", json={"name": "keeper", "category": "humanoid", "style_preset": "painted",
                                                          "prompt": "a lighthouse keeper"}).json()
    assert a["concept_model"] is None  # nobody picked one for the asset, so the project's applies at step 1
