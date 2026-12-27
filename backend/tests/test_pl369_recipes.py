"""PL-369: four checks only. The three existing platforms resolve exactly as they did at master 8ed3b06; Max detail never
turns its 0 target into 20000; Retro 64 and Low-poly keep their caps there; surface_calm runs before the bake only
where the platform has no limit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pl369_capture import canonical, capture, digest

from vgac import reference
from vgac.stages import mesh, prep

HASHES = Path(__file__).resolve().parent / "data" / "pl369_master_hashes.json"


def test_three_platforms_are_identical_to_master_per_row():
    """Recomputes every look x category x old platform and compares one SHA-256 per row with the master capture
    (commit 8ed3b06, in the fixture). On a mismatch the failure names the row and prints its fresh canonical JSON."""
    golden = json.loads(HASHES.read_text(encoding="utf-8"))
    assert golden["commit"] == "8ed3b06"
    fresh = capture()
    assert set(fresh) == set(golden["hashes"])
    for key in sorted(fresh):
        if digest(fresh[key]) != golden["hashes"][key]:
            pytest.fail(f"{key} differs from master 8ed3b06. Fresh JSON:\n{canonical(fresh[key])}")


def test_max_detail_target_is_zero_on_every_path_never_20000():
    unlimited = reference.budget("humanoid", "max_detail")
    assert unlimited == {"triangles": 0, "texture": 4096, "unlimited": True}
    assert mesh.default_target_faces(0, unlimited=True) == 0
    for cat in ["humanoid", "vehicle", "prop_rigid", "quadruped", "environment"]:
        budget = reference.budget(cat, "max_detail")
        for look in [s["id"] for s in reference.styles()]:
            rec = reference.recipe(look, cat, "max_detail", strict=False)
            assert mesh.resolve_targets(rec, {}, budget, cat)["target_faces"] != 20000, (look, cat)
            # a redo re-resolves a recipe-sourced target through recipe_target_faces with the same rule
            assert mesh.recipe_target_faces(rec, budget["triangles"], unlimited=True) != 20000, (look, cat)
    rec = reference.recipe("realistic_pbr", "humanoid", "max_detail")
    stored = {"target_faces": 0, "target_faces_source": "recipe"}
    assert mesh.resolve_targets(rec, stored, reference.budget("humanoid", "max_detail"), "humanoid")["target_faces"] == 0


def test_retro64_and_lowpoly_keep_their_caps_on_max_detail():
    unlimited = reference.budget("humanoid", "max_detail")
    retro = reference.recipe("retro64", "humanoid", "max_detail")
    assert retro["mesh"]["triangles"] == 3000
    assert mesh.resolve_targets(retro, {}, unlimited, "humanoid")["target_faces"] == 2940
    lowpoly = reference.recipe("lowpoly_flat", "humanoid", "max_detail")
    assert prep.prep_triangle_limit(lowpoly, {}, unlimited) == {"limit": 1500, "source": "recipe"}


def test_surface_calm_runs_before_the_bake_only_without_a_limit():
    """The pre-bake order is chosen by a zero prep limit alone: Max detail with no look cap smooths before the bake,
    while the high platform (limit 60000) keeps the post-bake order, so a ticked setting there does not change."""
    rec = reference.recipe("realistic_pbr", "humanoid", "max_detail")
    assert prep.prep_triangle_limit(rec, {}, reference.budget("humanoid", "max_detail"))["limit"] == 0
    assert prep._switch({}, "surface_calm", "max_detail", "humanoid") is True
    assert prep._switch({"surface_calm": False}, "surface_calm", "max_detail", "humanoid") is False
    high = reference.recipe("realistic_pbr", "humanoid", "high")
    assert prep.prep_triangle_limit(high, {}, reference.budget("humanoid", "high"))["limit"] == 60000
    assert prep._switch({"surface_calm": True}, "surface_calm", "high", "humanoid") is True
