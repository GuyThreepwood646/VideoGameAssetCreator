"""Unit tests for build_views modes ('all_sides', 'front_back', 'single')."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from vgac import pipeline, reference
from vgac.stages import mesh, turnaround


def test_skipped_stages_and_previous_stage_for_build_views():
    assert "turnaround" not in pipeline.skipped_stages("humanoid", True, None)
    assert "turnaround" not in pipeline.skipped_stages("humanoid", True, "all_sides")
    assert "turnaround" not in pipeline.skipped_stages("humanoid", True, "front_back")
    assert "turnaround" in pipeline.skipped_stages("humanoid", True, "single")

    assert pipeline.previous_stage("humanoid", "mesh", True, "all_sides") == "turnaround"
    assert pipeline.previous_stage("humanoid", "mesh", True, "front_back") == "turnaround"
    assert pipeline.previous_stage("humanoid", "mesh", True, "single") == "concept"
    assert pipeline.previous_stage("prop_rigid", "export", False, "single") == "prep"


def test_default_builder_respects_single_and_front_back():
    hum_cat = reference.category("humanoid")

    sc_single = SimpleNamespace(asset=SimpleNamespace(category="humanoid", build_views="single", hair=None), category=hum_cat)
    b, note = mesh.default_builder(sc_single, {})
    assert b == mesh.DEFAULT_BUILDER
    assert note and "Single view" in note

    sc_fb = SimpleNamespace(asset=SimpleNamespace(category="humanoid", build_views="front_back", hair=None), category=hum_cat)
    b2, note2 = mesh.default_builder(sc_fb, {})
    assert b2 == mesh.DEFAULT_BUILDER
    assert note2 and "Front + Back" in note2

    # Explicit builder override still wins
    b3, note3 = mesh.default_builder(sc_fb, {"builder": "pixal3d"})
    assert b3 == "pixal3d"
    assert note3 is None


def test_turnaround_run_uses_front_and_back_only_in_front_back_mode(monkeypatch):
    captured: dict = {}

    async def fake_run_views(sc, views, params, parent, supplied=None):
        captured["views"] = list(views)

    monkeypatch.setattr(turnaround, "_run_views", fake_run_views)
    monkeypatch.setattr(turnaround, "supplied_files", lambda sc: {})
    monkeypatch.setattr(turnaround, "_bald_on", lambda sc, params: False)

    sc = SimpleNamespace(
        asset=SimpleNamespace(category="humanoid", build_views="front_back"),
        category=reference.category("humanoid"),
        parent=None,
    )
    asyncio.run(turnaround.run(sc, {}))
    assert captured["views"] == ["front", "back"]

    # Explicit params.views still overrides
    asyncio.run(turnaround.run(sc, {"views": ["front", "left", "back"]}))
    assert captured["views"] == ["front", "left", "back"]
