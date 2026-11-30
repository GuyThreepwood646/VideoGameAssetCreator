"""Try again sends a version's stored settings back to the step. What a step itself records must pass the setting check."""

from __future__ import annotations

import pytest

from vgac import reference

CATEGORIES = [c["id"] for c in reference.categories()]


def stored(category: str) -> dict[tuple[str, str], list]:
    """The list-valued settings as the steps record them for this kind of asset."""
    c = reference.category(category)
    return {("turnaround", "views"): list(c.get("views") or []),
            ("rig", "moves"): list(c.get("clips") or []),
            ("export", "lods"): list(c.get("lod_ratios") or [0.5, 0.25]),
            ("export", "formats"): ["fbx", "glb"]}


@pytest.mark.parametrize("stage,name", [("turnaround", "views"), ("rig", "moves"), ("export", "lods"), ("export", "formats")])
def test_a_list_a_step_recorded_is_accepted_again(stage, name):
    for category in CATEGORIES:
        value = stored(category)[(stage, name)]
        if value:
            assert name in reference.validate_params(stage, {name: value}, category) or category not in _applies(stage, name)


def _applies(stage: str, name: str) -> list[str]:
    entry = next(p for p in reference.STAGE_SCHEMAS[stage] if p["name"] == name)
    return entry.get("categories") or CATEGORIES


def test_recorded_lod_ratios_stay_the_same_ratios():
    from vgac.stages.export import parse_lods

    out = reference.validate_params("export", {"lods": [0.5, 0.25, 0.1]}, "humanoid")
    assert parse_lods(out["lods"]) == [0.5, 0.25, 0.1]


def test_recorded_move_names_are_kept_as_they_are():
    clips = ["idle", "walk", "turn_left", "turn_right"]
    assert reference.validate_params("rig", {"moves": clips}, "humanoid")["moves"] == clips


@pytest.mark.parametrize("stage,params", [("export", {"lods": [True]}), ("export", {"lods": ["half"]}),
                                          ("export", {"formats": ["obj"]}), ("rig", {"moves": ["moonwalk"]})])
def test_other_values_are_still_refused(stage, params):
    with pytest.raises(ValueError):
        reference.validate_params(stage, params, "humanoid")
