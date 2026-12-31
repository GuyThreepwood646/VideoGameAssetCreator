"""Autopilot automatically builds a bald + own-hair companion when head_bake skips due to hair over the face."""

from __future__ import annotations

import asyncio
from typing import Any

from test_handwork import Made  # noqa: F401
from vgac import autopilot, headbake, pipeline
from vgac.db import Asset, Version, session_factory

PASS_METRICS: dict[str, Any] = {"gate_ok": True, "checks_passed": 3, "checks": []}
SHORT_HAIR = {"hair_detail": {"find": {"reach": 0.15}}}
LONG_HAIR = {"hair_detail": {"find": {"reach": 0.305}}}  # the PL-434 swimwear woman: hair down to mid-back
OVER_FACE = {"head_bake": {"applied": False, "reason": headbake.HAIR_OVER_FACE}}


class ScriptedStages:
    """Stand-in for pipeline.run_stage that records every call and applies scripted stage outcomes."""

    def __init__(self, handler) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def __call__(self, db, a, stage, count=1, params=None, parent_version_id=None, **_):
        parent = None
        if stage != "concept":
            if parent_version_id:
                parent = db.get(Version, parent_version_id)
            else:
                prev = pipeline.previous_stage(a.category, stage, a.make_it_move, a.build_views)
                parent = pipeline.selected(db, a.id, prev)
        p = dict(params or {})
        v = pipeline.new_version(db, a, stage, parent, p)
        status, metrics, error = self.handler(stage, p, parent, len(self.calls))
        v.status = status
        v.metrics = {**PASS_METRICS, **metrics}
        v.error = error
        db.commit()
        self.calls.append({
            "stage": stage,
            "id": v.id,
            "parent_id": v.parent_version_id,
            "params": p,
        })
        return [{"version": {"id": v.id}, "job": {"id": f"job-{len(self.calls)}"}}]


async def _no_wait(_version_ids):
    return None


def _run_autopilot(settings, monkeypatch, handler, stage_params=None):
    m = Made(settings, category="humanoid")
    stages = ScriptedStages(handler)
    monkeypatch.setattr(pipeline, "run_stage", stages)
    monkeypatch.setattr(autopilot, "_wait", _no_wait)
    monkeypatch.setattr(autopilot, "active_queue", lambda: None)
    autopilot._set(m.aid, status="running", until_stage="export", stop_on="block", stage_params=stage_params)
    asyncio.run(autopilot._run(m.aid))
    with session_factory()() as db:
        state = autopilot.get_state(db.get(Asset, m.aid))
        kept_prep = pipeline.selected(db, m.aid, "prep")
        kept_prep_id = kept_prep.id if kept_prep is not None else None
        rig_v = pipeline.selected(db, m.aid, "rig")
        rig_parent_id = rig_v.parent_version_id if rig_v is not None else None
    return stages, state, kept_prep_id, rig_parent_id


def test_hair_over_face_skip_triggers_bald_companion_and_forwards_to_rig_and_export(settings, monkeypatch):
    def handler(stage, params, parent, idx):
        if stage == "prep" and not params.get("own_hair_source_prep"):
            return "done", {**OVER_FACE, **SHORT_HAIR}, None
        if stage == "prep" and params.get("own_hair_source_prep"):
            return "done", {"head_bake": {"applied": True}, "own_hair": {"ran": True, "reach_kept": 0.95}}, None
        return "done", {}, None

    stages, state, kept_prep_id, rig_parent_id = _run_autopilot(
        settings,
        monkeypatch,
        handler,
        stage_params={"turnaround": {"seed": 77}, "mesh": {"seed": 88}},
    )
    assert state["status"] == "done"
    assert state["stages_done"] == ["concept", "turnaround", "mesh", "prep", "rig", "export"]
    assert [c["stage"] for c in stages.calls] == [
        "concept", "turnaround", "mesh", "prep", "turnaround", "mesh", "prep", "rig", "export",
    ]
    concept_call, _, haired_mesh_call, haired_prep_call, bald_turn_call, bald_mesh_call, bald_prep_call, rig_call, _ = stages.calls
    assert bald_turn_call["parent_id"] == concept_call["id"]
    assert bald_turn_call["params"].get("hair_source") == "library"
    assert bald_turn_call["params"].get("seed") == 77
    assert bald_mesh_call["parent_id"] == bald_turn_call["id"]
    assert bald_mesh_call["params"].get("hair_source") == "library"
    assert bald_mesh_call["params"].get("seed") == 88
    assert bald_prep_call["parent_id"] == bald_mesh_call["id"]
    assert bald_prep_call["params"].get("own_hair_piece") is True
    assert bald_prep_call["params"].get("own_hair_source_prep") == haired_prep_call["id"]
    assert bald_prep_call["params"].get("own_hair_source_mesh") == haired_mesh_call["id"]
    assert kept_prep_id == bald_prep_call["id"]
    assert rig_call["parent_id"] == bald_prep_call["id"]
    assert rig_parent_id == bald_prep_call["id"]


def test_head_bake_applied_humanoid_takes_zero_extra_builds(settings, monkeypatch):
    def handler(stage, _params, _parent, _idx):
        if stage == "prep":
            return "done", {"head_bake": {"applied": True}}, None
        return "done", {}, None

    stages, state, kept_prep_id, rig_parent_id = _run_autopilot(settings, monkeypatch, handler)
    assert state["status"] == "done"
    assert [c["stage"] for c in stages.calls] == ["concept", "turnaround", "mesh", "prep", "rig", "export"]
    assert kept_prep_id == stages.calls[3]["id"]
    assert rig_parent_id == stages.calls[3]["id"]


def test_own_hair_piece_false_suppresses_companion_route(settings, monkeypatch):
    def handler(stage, _params, _parent, _idx):
        if stage == "prep":
            return "done", {"head_bake": {"applied": False, "reason": headbake.HAIR_OVER_FACE}}, None
        return "done", {}, None

    stages, state, kept_prep_id, rig_parent_id = _run_autopilot(
        settings,
        monkeypatch,
        handler,
        stage_params={"prep": {"own_hair_piece": False}},
    )
    assert state["status"] == "done"
    assert [c["stage"] for c in stages.calls] == ["concept", "turnaround", "mesh", "prep", "rig", "export"]
    assert kept_prep_id == stages.calls[3]["id"]
    assert rig_parent_id == stages.calls[3]["id"]


def test_companion_failure_falls_back_cleanly_without_looping(settings, monkeypatch):
    def handler(stage, params, _parent, _idx):
        if stage == "prep" and not params.get("own_hair_source_prep"):
            return "done", {**OVER_FACE, **SHORT_HAIR}, None
        if stage == "prep" and params.get("own_hair_source_prep"):
            return "done", {"own_hair": {"ran": False, "reason": "error"}}, None
        return "done", {}, None

    stages, state, kept_prep_id, rig_parent_id = _run_autopilot(settings, monkeypatch, handler)
    assert state["status"] == "done"
    assert [c["stage"] for c in stages.calls] == [
        "concept", "turnaround", "mesh", "prep", "turnaround", "mesh", "prep", "rig", "export",
    ]
    haired_prep_id = stages.calls[3]["id"]
    assert kept_prep_id == haired_prep_id
    assert rig_parent_id == haired_prep_id


def _haired_only(stages, state, kept_prep_id, rig_parent_id):
    assert state["status"] == "done"
    assert [c["stage"] for c in stages.calls] == ["concept", "turnaround", "mesh", "prep", "rig", "export"]
    assert kept_prep_id == stages.calls[3]["id"]
    assert rig_parent_id == stages.calls[3]["id"]


def test_long_hair_keeps_built_hair_without_companion(settings, monkeypatch):
    def handler(stage, _params, _parent, _idx):
        if stage == "prep":
            return "done", {**OVER_FACE, **LONG_HAIR}, None
        return "done", {}, None

    _haired_only(*_run_autopilot(settings, monkeypatch, handler))


def test_unmeasured_hair_length_keeps_built_hair_without_companion(settings, monkeypatch):
    def handler(stage, _params, _parent, _idx):
        if stage == "prep":
            return "done", {**OVER_FACE, "hair_detail": {"find": {"found": False, "reason": "no_face"}}}, None
        return "done", {}, None

    _haired_only(*_run_autopilot(settings, monkeypatch, handler))


def test_companion_without_baked_face_keeps_haired_clean_up(settings, monkeypatch):
    def handler(stage, params, _parent, _idx):
        if stage == "prep" and not params.get("own_hair_source_prep"):
            return "done", {**OVER_FACE, **SHORT_HAIR}, None
        if stage == "prep":
            return "done", {"head_bake": {"applied": False, "reason": headbake.HAIR_OVER_FACE}, "own_hair": {"ran": True}}, None
        return "done", {}, None

    stages, state, kept_prep_id, rig_parent_id = _run_autopilot(settings, monkeypatch, handler)
    assert [c["stage"] for c in stages.calls][4:7] == ["turnaround", "mesh", "prep"]
    assert kept_prep_id == stages.calls[3]["id"]
    assert rig_parent_id == stages.calls[3]["id"]


def test_companion_whose_piece_lost_the_hair_length_keeps_haired_clean_up(settings, monkeypatch):
    def handler(stage, params, _parent, _idx):
        if stage == "prep" and not params.get("own_hair_source_prep"):
            return "done", {**OVER_FACE, **SHORT_HAIR}, None
        if stage == "prep":
            return "done", {"head_bake": {"applied": True}, "own_hair": {"ran": True, "reach_kept": 0.51}}, None
        return "done", {}, None

    stages, _state, kept_prep_id, rig_parent_id = _run_autopilot(settings, monkeypatch, handler)
    assert len(stages.calls) == 9
    assert kept_prep_id == stages.calls[3]["id"]
    assert rig_parent_id == stages.calls[3]["id"]


def test_reach_limit_is_inclusive():
    from types import SimpleNamespace

    at = SimpleNamespace(metrics={"hair_detail": {"find": {"reach": autopilot.OWN_HAIR_REACH_MAX}}})
    assert autopilot._hair_reach(at) <= autopilot.OWN_HAIR_REACH_MAX


def test_piece_reach_matches_the_finder_measure():
    import numpy as np
    from vgac import ownhair

    body = np.array([[0.0, 0.0, 0.0], [0.0, 1.8, 0.0]])
    hair = np.array([[0.0, y, 0.0] for y in np.linspace(1.26, 1.8, 51)])
    tris = np.array([[i, i, i] for i in range(51)])
    assert abs(ownhair.piece_reach(hair, tris, body) - 0.3) < 0.01
    assert ownhair.piece_reach(hair, np.zeros((0, 3), dtype=int), body) is None


def test_own_hair_reach_records_the_kept_share(tmp_path, monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from vgac import face
    from vgac.stages import prep

    hair = np.array([[0.0, y, 0.0] for y in np.linspace(1.35, 1.8, 46)], dtype=np.float32)
    npz = tmp_path / "hair_mesh.npz"
    np.savez(npz, verts=hair, tris=np.array([[i, i, i] for i in range(46)], dtype=np.int32))
    monkeypatch.setattr(face, "load_mesh", lambda _p: {"verts": np.array([[0.0, 0.0, 0.0], [0.0, 1.8, 0.0]])})
    haired = SimpleNamespace(metrics={"hair_detail": {"find": {"reach": 0.3}}})
    sc = SimpleNamespace(db=SimpleNamespace(get=lambda _cls, vid: haired if vid == "hp" else None))
    out = prep.own_hair_reach(sc, {"hair_mesh": npz}, tmp_path / "body.glb", {"haired_prep_id": "hp"})
    assert abs(out["reach"] - 0.25) < 0.01
    assert out["haired_reach"] == 0.3
    assert abs(out["reach_kept"] - 0.833) < 0.02
    assert prep.own_hair_reach(sc, {}, tmp_path / "body.glb", {"haired_prep_id": "hp"}) == {}
