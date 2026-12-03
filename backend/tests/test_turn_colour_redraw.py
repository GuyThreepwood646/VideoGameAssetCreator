"""Step 2's redraw of a failing view (stages/turnaround.py colour_redraw_skipped): a non-humanoid view that fails only
the colour check, far from the front view's colours, keeps its first drawing; everything else is drawn again. Fake
engine, real view checks with the measured numbers set by the test; no ComfyUI, no database."""

from __future__ import annotations

import asyncio

import pytest

from vgac import imaging
from vgac.stages import turnaround

from test_stage_offloop import FakeDB, FakeSC, _lineage, _rgba

VIEWS = ["front", "left"]


@pytest.fixture
def draws(monkeypatch):
    """A fake _generate_view; returns the list of views drawn, one entry per drawing."""
    monkeypatch.setattr(turnaround.library, "version_file", lambda v, key, settings: v.image if key == "image" else None)
    drawn: list[str] = []

    async def fake_generate(sc, src_name, view, seed, lora_strength, extra, base, span, name=None, instance=None, loras=None, **kw):
        drawn.append(view)
        raw = _rgba(sc.dir / f"{view}_raw.png")
        # The side view is shorter than the front when the test asks for a failing height too.
        cut = _rgba(sc.dir / f"{view}.png", box=(16, 40, 48, 56) if view == "left" and sc.short_side else (16, 8, 48, 56))
        return {"raw": raw, "cutout": cut, "white": imaging.white_composite(cut), "stats": None}

    monkeypatch.setattr(turnaround, "_generate_view", fake_generate)
    return drawn


def run(tmp_path, monkeypatch, category, distance, short_side=False, params=None):
    monkeypatch.setattr(turnaround, "histogram_distance", lambda a, b: distance)
    concept, ta, new = _lineage(tmp_path)
    sc = FakeSC(tmp_path, new, FakeDB(concept, ta, new))
    new.params = dict(params or {})
    sc.asset.category = category
    sc.short_side = short_side
    asyncio.run(asyncio.wait_for(turnaround._run_views(sc, list(VIEWS), dict(params or {"seed": 100}), concept), 60))
    return sc


def failed(info):
    return [c["name"] for c in info["checks"] if not c["passed"]]


@pytest.mark.parametrize("category", ["prop_rigid", "vehicle"])
@pytest.mark.parametrize("distance", [0.4501, 0.46, 0.9])
def test_a_non_humanoid_far_off_in_colour_only_keeps_the_first_drawing(tmp_path, monkeypatch, draws, category, distance):
    sc = run(tmp_path, monkeypatch, category, distance)
    assert draws == ["front", "left"]
    info = sc.metrics["views"]["left"]
    assert info["rerolls"] == 0 and info["seed"] == 101
    assert info["redraw_skipped"] == "colour"
    # the check is still on the version for the person to see
    assert failed(info) == ["hist_dist"] and info["hist_dist"] == distance
    assert not info["passed"] and info["flagged"]
    assert sc.metrics["flagged_views"] == ["left"] and sc.metrics["consistency_ok"] is False
    assert "redraw_skipped" not in sc.metrics["views"]["front"]


def assert_redrawn(sc, draws):
    assert draws == ["front", "left", "left"]
    info = sc.metrics["views"]["left"]
    assert info["rerolls"] == 1 and info["flagged"]
    assert "redraw_skipped" not in info


def test_a_humanoid_is_drawn_again(tmp_path, monkeypatch, draws):
    sc = run(tmp_path, monkeypatch, "humanoid", 0.9, params={"seed": 100, "side_agree": False})   # colour the only failure
    assert failed(sc.metrics["views"]["left"]) == ["hist_dist"]
    assert_redrawn(sc, draws)


def test_an_unknown_category_is_drawn_again(tmp_path, monkeypatch, draws):
    assert_redrawn(run(tmp_path, monkeypatch, None, 0.9), draws)


@pytest.mark.parametrize("distance", [0.36, 0.40, 0.45])
def test_a_colour_failure_at_or_below_the_bar_is_drawn_again(tmp_path, monkeypatch, draws, distance):
    sc = run(tmp_path, monkeypatch, "prop_rigid", distance)
    assert failed(sc.metrics["views"]["left"]) == ["hist_dist"]
    assert_redrawn(sc, draws)


def test_colour_with_another_failure_is_drawn_again(tmp_path, monkeypatch, draws):
    sc = run(tmp_path, monkeypatch, "prop_rigid", 0.9, short_side=True)
    assert failed(sc.metrics["views"]["left"]) == ["height_ratio", "hist_dist"]
    assert_redrawn(sc, draws)


def test_another_failure_alone_is_drawn_again(tmp_path, monkeypatch, draws):
    sc = run(tmp_path, monkeypatch, "prop_rigid", 0.1, short_side=True)
    assert failed(sc.metrics["views"]["left"]) == ["height_ratio"]
    assert_redrawn(sc, draws)


def test_a_passing_view_carries_no_mark(tmp_path, monkeypatch, draws):
    sc = run(tmp_path, monkeypatch, "prop_rigid", 0.1)
    assert draws == ["front", "left"]
    assert sc.metrics["views"]["left"]["passed"] and "redraw_skipped" not in sc.metrics["views"]["left"]


def test_with_redraws_off_nothing_is_marked_as_skipped(tmp_path, monkeypatch, draws):
    sc = run(tmp_path, monkeypatch, "prop_rigid", 0.9, params={"seed": 100, "auto_reroll": False})
    assert draws == ["front", "left"]
    info = sc.metrics["views"]["left"]
    assert info["flagged"] and "redraw_skipped" not in info
