"""Deleting an asset or a project while work is going on (PL-290).

A delete never removes files a step is still writing. Without `stop` a busy asset is refused with the list of its
busy steps; with `stop` its work is stopped first, the delete waits a limited time for running steps to end, and then
checks again under the queue's lock before anything is removed."""

from __future__ import annotations

import time
from typing import Any, Callable

from sqlalchemy import select
from sqlalchemy.orm import Session

from . import assetlock, autopilot, guidance
from .db import Asset, Job, Version, session_factory
from .jobs import active_queue, parse_kind
from .reference import STAGE_ORDER

BUSY = ("queued", "running")
WAIT_LIMIT = 30.0   # seconds a delete with stop waits for running steps to end
POLL = 0.25


class Busy(Exception):
    """Work is still going on; `payload` is the 409 body (message, busy list, still_stopping)."""

    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__(payload["message"])
        self.payload = payload


def _stage_of(db: Session, job: Job) -> str | None:
    v = db.get(Version, job.version_id) if job.version_id else None
    if v is not None:
        return v.stage
    stage = parse_kind(job.kind)[0] if job.kind else None
    return stage if stage in STAGE_ORDER else None


def busy_steps(db: Session, asset_ids: list[str]) -> list[dict[str, Any]]:
    """One entry per busy asset: {asset_id, asset_name, category, steps: [{stage, status}]}. The pages name a step from
    their own step names (stage and category), so no label is sent. A step is busy while a job
    or a version of it is queued or running; the autopilot counts while it is running, because it starts the next
    step by itself."""
    out: list[dict[str, Any]] = []
    for aid in asset_ids:
        a = db.get(Asset, aid)
        if a is None:
            continue
        steps: dict[tuple[str | None, str], dict[str, Any]] = {}
        for j in db.scalars(select(Job).where(Job.asset_id == aid, Job.status.in_(BUSY))).all():
            stage = _stage_of(db, j)
            steps[(stage, j.status)] = {"stage": stage, "status": j.status}
        for v in db.scalars(select(Version).where(Version.asset_id == aid, Version.status.in_(BUSY))).all():
            steps.setdefault((v.stage, v.status), {"stage": v.stage, "status": v.status})
        if autopilot.get_state(a).get("status") == "running":
            steps[(None, "autopilot")] = {"stage": None, "status": "autopilot"}
        if steps:
            order = {s: i for i, s in enumerate(STAGE_ORDER)}
            out.append({"asset_id": aid, "asset_name": a.name, "category": a.category,
                        "steps": sorted(steps.values(), key=lambda s: (order.get(s["stage"] or "", 99), s["status"]))})
    return out


def stop_now(asset_ids: list[str]) -> list[str]:
    """Stop the autopilot and every queued or running job of these assets. Runs on the event loop thread, like the
    Stop button. Returns the version ids that were stopped."""
    q = active_queue()
    stopped: list[str] = []
    for aid in asset_ids:
        with session_factory()() as db:
            a = db.get(Asset, aid)
            running = a is not None and autopilot.get_state(a).get("status") == "running"
        if running:
            autopilot.stop(aid)
        if q is not None:
            stopped += q.stop_asset(aid, None)
    return stopped


def _refusal(busy: list[dict[str, Any]], what: str, still_stopping: bool) -> Busy:
    message = guidance.DELETE_STILL_STOPPING if still_stopping else (guidance.DELETE_BUSY_PROJECT if what == "project" else guidance.DELETE_BUSY_ASSET)
    return Busy({"message": message, "busy": busy, "still_stopping": still_stopping})


def refuse_if_busy(asset_ids: list[str], what: str) -> None:
    with session_factory()() as db:
        busy = busy_steps(db, asset_ids)
    if busy:
        raise _refusal(busy, what, False)


def wait_until_idle(asset_ids: list[str], limit: float = WAIT_LIMIT, poll: float = POLL) -> bool:
    """True once nothing of these assets is queued or running; False when the limit passes first."""
    end = time.monotonic() + limit
    while True:
        with session_factory()() as db:
            if not busy_steps(db, asset_ids):
                return True
        if time.monotonic() >= end:
            return False
        time.sleep(poll)


def delete_when_idle(asset_ids: list[str], what: str, remove: Callable[[Session], None]) -> None:
    """Under the queue's lock: check again that nothing is busy, then run `remove` (which deletes the rows and
    commits). Queueing takes the same lock and refuses an asset that is gone, so nothing slips in between."""
    with assetlock.lock:
        with session_factory()() as db:
            busy = busy_steps(db, asset_ids)
            if busy:
                raise _refusal(busy, what, True)
            remove(db)
