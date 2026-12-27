"""Unit tests for P1.2: FLUX.2 Klein 4B + palms-down character prompt recipe."""

from __future__ import annotations

from types import SimpleNamespace

from vgac import reference
from vgac.stages import concept


def _sc(prompt: str = "A weathered medieval knight in steel plate armour", style_id: str = "realistic_pbr"):
    return SimpleNamespace(
        asset=SimpleNamespace(prompt=prompt, category="humanoid", style_preset=style_id, parts=[], held_item=None,
                              equipment=None, movement=None, name="Knight"),
        project=SimpleNamespace(style_lock=None, rules=None),
        category=reference.category("humanoid"),
        style=reference.style(style_id),
    )


def test_pose_recipe_standard_vs_palms_down():
    sc = _sc()
    std_prompt, std_view = concept.prompt_and_view(sc, {})
    pd_prompt, pd_view = concept.prompt_and_view(sc, {"pose_recipe": "palms_down"})

    assert std_view == "front"
    assert pd_view == "front"
    assert "backs of the hands turned toward the camera" in std_prompt
    assert "palms facing down" in pd_prompt
    assert "clearly defined eyes with visible eyelids" in pd_prompt


def test_klein_4b_and_pose_recipe_validate_cleanly():
    validated = reference.validate_params("concept", {"model": "klein", "pose_recipe": "palms_down"}, "humanoid")
    assert validated["model"] == "klein"
    assert validated["pose_recipe"] == "palms_down"

    # Non-humanoid categories drop humanoid-only pose_recipe
    prop_validated = reference.validate_params("concept", {"model": "klein", "pose_recipe": "palms_down"}, "prop_rigid")
    assert "pose_recipe" not in prop_validated

    # Verify klein stays strictly on Apache-2.0 4B (never 9B)
    klein = reference.concept_model("klein")
    assert klein["licence"] == "Apache-2.0"
    assert klein["version"] == "4B"
    assert klein["default_steps"] == 4
