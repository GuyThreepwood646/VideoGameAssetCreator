"""Step 1 of an automatic run draws one picture; a second (new seed) only when the first fails a check autopilot refuses.
At most two step 1 pictures per run; the better one is kept by the same rule as before."""

from __future__ import annotations

import asyncio

from test_handwork import Made  # noqa: F401  (helper: an asset with a settings fixture)
from vgac import autopilot, pipeline
from vgac.db import Asset, session_factory

PASS = {"gate_ok": True, "checks_passed": 3, "checks": []}
FAIL = {"gate_ok": False, "checks_passed": 2,
        "checks": [{"name": "one_subject", "passed": False, "severity": "block", "help": "Two subjects in the picture."}]}


class Draws:
    """Stands in for pipeline.run_stage: each call makes one concept version with the next scripted outcome, a metrics
    dict (finished) or the string "error" (the draw failed)."""

    def __init__(self, outcomes: list) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[tuple[int, int | None]] = []
        self.ids: list[str] = []

    def __call__(self, db, a, stage, count=1, params=None, **_):
        self.calls.append((count, (params or {}).get("seed")))
        v = pipeline.new_version(db, a, stage, None, {})
        outcome = self.outcomes.pop(0)
        if outcome == "error":
            v.status, v.metrics, v.error = "error", {}, "the model failed"
        else:
            v.status, v.metrics = "done", outcome
        db.commit()
        self.ids.append(v.id)
        return [{"version": {"id": v.id}, "job": {"id": "job"}}]


async def _no_wait(version_ids):
    return None


def _run_step_one(settings, monkeypatch, metrics: list[dict]):
    m = Made(settings)
    draws = Draws(metrics)
    monkeypatch.setattr(pipeline, "run_stage", draws)
    monkeypatch.setattr(autopilot, "_wait", _no_wait)
    monkeypatch.setattr(autopilot, "active_queue", lambda: None)
    autopilot._set(m.aid, status="running", until_stage="concept", stop_on="block", stage_params={"concept": {"seed": 100}})
    asyncio.run(autopilot._run(m.aid))
    with session_factory()() as db:
        state = autopilot.get_state(db.get(Asset, m.aid))
        kept = pipeline.selected(db, m.aid, "concept")
        kept_id = kept.id if kept is not None else None
    return draws, state, kept_id


def test_a_picture_that_passes_is_the_only_draw(settings, monkeypatch):
    draws, state, kept_id = _run_step_one(settings, monkeypatch, [PASS])
    assert draws.calls == [(1, 100)]
    assert state["status"] == "done" and kept_id == draws.ids[0]


def test_a_refused_picture_gets_one_redraw_with_a_new_seed_and_the_better_one_is_kept(settings, monkeypatch):
    draws, state, kept_id = _run_step_one(settings, monkeypatch, [FAIL, PASS])
    assert draws.calls == [(1, 100), (1, 101)]
    assert state["status"] == "done" and kept_id == draws.ids[1]


def test_when_the_redraw_also_fails_the_run_pauses_as_before_and_draws_no_third(settings, monkeypatch):
    draws, state, _ = _run_step_one(settings, monkeypatch, [FAIL, FAIL])
    assert draws.calls == [(1, 100), (1, 101)]
    assert state["status"] == "paused" and state["reason"] == "Two subjects in the picture."
    assert state["version_id"] == draws.ids[1]  # equal on every rank: the newer one is the one shown, as before


def test_an_errored_first_picture_gets_one_redraw_and_the_redraw_is_kept(settings, monkeypatch):
    draws, state, kept_id = _run_step_one(settings, monkeypatch, ["error", PASS])
    assert draws.calls == [(1, 100), (1, 101)]
    assert state["status"] == "done" and kept_id == draws.ids[1]


def test_both_pictures_errored_is_an_error_with_no_third_draw(settings, monkeypatch):
    draws, state, _ = _run_step_one(settings, monkeypatch, ["error", "error"])
    assert draws.calls == [(1, 100), (1, 101)]
    assert state["status"] == "error" and state["reason"].startswith("The step failed")
