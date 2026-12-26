"""Pipeline rules shared by the HTTP API and the autopilot (docs/CODE-AUDIT.md H1).

Plain functions over a Session: which version is kept, creating a version (the first of a stage is kept
automatically), submitting its job to the instance that runs the stage, and starting a stage run with the right
parent. They raise PipelineError subclasses; main.py maps them to HTTP responses with the same status codes and
messages the endpoints always used.
"""

from __future__ import annotations

import shutil
from typing import Any

from sqlalchemy import select as sql_select
from sqlalchemy.orm import Session

from . import firstrun, guidance, handwork, library, lora_defaults, redo, reference
from .db import SET_ASIDE_ERROR, Asset, Job, Version, is_stopped, job_to_dict, version_to_dict
from .events import bus
from . import jobs
from .jobs import JobQueue, active_queue, job_kind
from .reference import STAGE_ORDER


class PipelineError(Exception):
    """A request the pipeline cannot carry out. `status` is the HTTP status main.py answers with."""

    status = 400

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class BadRequest(PipelineError):
    status = 400


class NotFound(PipelineError):
    status = 404


class Conflict(PipelineError):
    status = 409


class Unavailable(PipelineError):
    status = 503


def queue() -> JobQueue:
    q = active_queue()
    if q is None:
        raise Unavailable("job queue not running")
    return q


def validate_params(stage: str, params: dict[str, Any] | None, category: str | None = None) -> dict[str, Any]:
    """Adjust knobs checked against the stage schema (BadRequest on a bad value). With a category, knobs that do
    not apply to it are dropped."""
    try:
        return reference.validate_params(stage, params, category)
    except ValueError as e:
        raise BadRequest(str(e)) from None


def get_version(db: Session, vid: str) -> Version:
    v = db.get(Version, vid)
    if v is None:
        raise NotFound("version not found")
    return v


def selected(db: Session, asset_id: str, stage: str) -> Version | None:
    """The kept version of a stage, if any."""
    return db.scalar(sql_select(Version).where(Version.asset_id == asset_id, Version.stage == stage, Version.selected == True))  # noqa: E712


def select(db: Session, v: Version) -> None:
    """Keep `v`; its siblings in the stage are unkept. A finished step 1 picture drawn from the person's picture brings
    the answers it was drawn with onto the asset the first time it, or an edit of it, is kept (compose.apply)."""
    for sib in db.scalars(sql_select(Version).where(Version.asset_id == v.asset_id, Version.stage == v.stage)).all():
        sib.selected = sib.id == v.id
    db.commit()
    if v.stage == "concept" and v.status == "done":
        from . import compose

        a = db.get(Asset, v.asset_id)
        if a is not None:
            compose.apply(db, a, v)


def supersede(db: Session, a: Asset, new: Version) -> str | None:
    """A new step 1 picture takes over: it is kept; the old kept one is rejected unless it is a drawing or was made
    without a job (a variant's copy), which stay done and unkept so Keep brings them back; every later step is set
    aside. Returns the old kept version's id."""
    from . import compose

    old = selected(db, a.id, "concept")
    for sib in db.scalars(sql_select(Version).where(Version.asset_id == a.id, Version.stage == "concept")).all():
        sib.selected = sib.id == new.id
    if old is not None and old.id != new.id and old.status == "done" and not compose.drawn(old) and old.job_id:
        old.status = "rejected"
    db.commit()
    set_aside(db, a, [s for s in STAGE_ORDER if s != "concept"])
    if old is not None and old.id != new.id:
        bus.publish_threadsafe({"type": "version", "version": version_to_dict(old)})
    return old.id if old is not None and old.id != new.id else None


def set_aside(db: Session, a: Asset, stages: list[str]) -> list[Version]:
    """Take the results of these steps out of the build and leave them in the history: a finished version becomes
    rejected, a stopped one gets SET_ASIDE_ERROR so Resume never brings it back, and a queued or running one is
    rejected with SET_ASIDE_ERROR and its job cancelled, so nothing built on the old result finishes and is kept.
    Nothing in these steps stays kept. Returns the versions that changed."""
    changed: list[Version] = []
    cancel: list[str] = []
    for v in a.versions:
        if v.stage not in stages:
            continue
        if v.status in ("queued", "running"):
            if v.job_id:
                cancel.append(v.job_id)
            v.status, v.error = "rejected", SET_ASIDE_ERROR
        elif v.status == "done":
            v.status = "rejected"
        elif is_stopped(v):
            v.error = SET_ASIDE_ERROR
        elif not v.selected:
            continue
        v.selected = False
        changed.append(v)
    db.commit()
    for v in changed:
        bus.publish_threadsafe({"type": "version", "version": version_to_dict(v)})
    q = active_queue()
    if q is not None:
        for job_id in cancel:
            q.cancel(job_id)
    return changed


def new_version(db: Session, asset: Asset, stage: str, parent: Version | None, params: dict[str, Any],
                resolved: dict[str, Any] | None = {}) -> Version:  # noqa: B006  (never changed here)
    """A queued version whose `params` are what was chosen and asked for; the step records what it works out in
    `resolved` (redo.py). `resolved` is passed for a copy of another version, and is None for a copy of one made before
    `resolved` existed. The first version of a stage is kept automatically so the next stage has a parent."""
    # Your LoRAs that start on for this kind of asset (lora_defaults.py), in every LoRA setting the version does not have.
    merged = lora_defaults.fill(stage, asset.category, dict(params or {}))
    v = Version(asset_id=asset.id, stage=stage, parent_version_id=parent.id if parent else None, status="queued")
    v.params = merged
    v.resolved = None if resolved is None else dict(resolved)
    db.add(v)
    db.commit()
    db.refresh(v)
    if selected(db, asset.id, stage) is None:
        v.selected = True
        db.commit()
    return v


def submit(db: Session, asset: Asset, v: Version, op: str, payload: dict[str, Any]) -> Job:
    """Queue the job for `v` on the instance that runs its stage, or on the card that takes over while that one is
    turned off (jobs.route). When no card that is on can run it, the job waits on the preferred card with a
    "Waiting for ... to be turned back on" message and the version stays queued."""
    q = queue()
    kind = job_kind(v.stage, op, asset.category)
    pin = jobs.seed_pin(db, v, q.settings)
    instance, message = q.place(v.stage, asset.category, payload.get("params"), pin=pin)
    if pin:
        # A repeat of a seed goes back to the card that made it; when that card is not available the job runs elsewhere
        # and the version says so in plain words.
        payload = {**payload, **({"card_pin": pin} if instance == pin else {"seed_card_note": guidance.SEED_OTHER_CARD})}
    if v.stage == "rig" and message is not None and not jobs.configured_card_can("rig", q.settings):
        # No configured card can rig at all, so waiting would never end: fail now. Cards that are only off still
        # queue the rig, as every other step does.
        text = guidance.NO_RIG_CARD
        v.status, v.error = "error", text
        db.commit()
        raise Conflict(text)
    found = firstrun.blockers(q.settings, v.stage, asset.category, instance, q.supervisor, disabled=q.disabled)
    if found:
        text = firstrun.sentence(found)
        v.status, v.error = "error", text
        db.commit()
        raise Conflict(text)
    if op in ("run", "adjust", "refine") and isinstance(payload.get("params"), dict):
        # The LoRA settings the version was given (new_version, with the defaults) reach the job as well.
        own = v.params or {}
        knobs = lora_defaults.lora_knobs(v.stage, asset.category) + (["edit_addons"] if op == "refine" else [])
        lora = {k: own[k] for knob in knobs for k in (knob, lora_defaults.by_default_key(knob)) if k in own and k not in payload["params"]}
        if lora:
            payload = {**payload, "params": {**payload["params"], **lora}}
    body = {"version_id": v.id, "op": op, **payload}
    job = q.submit(instance, kind, asset.id, v.id, body, message=message)
    db.refresh(v)
    return job


def skipped_stages(category: str, make_it_move: bool = True, build_views: str | None = None) -> set[str]:
    """The steps a run of an asset does not make: the category's own `skips` (material skips turnaround), the turnaround
    step when `build_views == "single"`, and the rig step (Make it move) when the asset has it turned off
    (db.Asset.make_it_move)."""
    skips = set(reference.category(category).get("skips") or [])
    if build_views == "single":
        skips.add("turnaround")
    if not make_it_move:
        skips.add("rig")
    return skips


def previous_stage(category: str, stage: str, make_it_move: bool = True, build_views: str | None = None) -> str:
    """The stage a run of `stage` builds on: the one before it, walking back only over the stages `skipped_stages`
    names. Never called for the first stage."""
    skips = skipped_stages(category, make_it_move, build_views)
    idx = STAGE_ORDER.index(stage) - 1
    while idx > 0 and STAGE_ORDER[idx] in skips:
        idx -= 1
    return STAGE_ORDER[idx]


FRESH_ATTEMPT = "fresh_attempt"  # the same marker stages/rig.py reads; kept out of stored settings


def run_stage(db: Session, a: Asset, stage: str, count: int = 1, params: dict[str, Any] | None = None,
              parent_version_id: str | None = None, prepare: Any = None, repeats: Version | None = None) -> list[dict[str, Any]]:
    """Start `count` versions of a stage (more than one only for concept). Returns [{job, version}] as dicts.
    `prepare(version)`, when given, runs after each version exists and before its job is queued (the API writes the
    person's own view pictures into the version folder there)."""
    if stage not in STAGE_ORDER:
        raise BadRequest(f"unknown stage {stage!r}; stages: {list(STAGE_ORDER)}")
    count = count if stage == "concept" else 1
    parent: Version | None = None
    if stage != "concept":
        if parent_version_id:
            parent = get_version(db, parent_version_id)
            if parent.asset_id != a.id:
                raise BadRequest("parent version belongs to another asset")
        else:
            # The parent is the kept version of the previous stage, walking back only over stages this asset skips,
            # never over a stage the person simply has not finished.
            prev = previous_stage(a.category, stage, a.make_it_move, a.build_views)
            parent = selected(db, a.id, prev)
            if parent is None:
                raise Conflict(f"no selected {prev} version to build on")
        if parent.status != "done":
            raise Conflict(f"parent version is {parent.status}, not done")
    q = queue()
    found = firstrun.blockers(q.settings, stage, a.category, None, q.supervisor, disabled=q.disabled)
    if found:
        raise Conflict(firstrun.sentence(found))
    # "Try again" on a rig asks for a fresh rig (stages/rig.py FRESH_ATTEMPT): the marker goes to the job only, never onto
    # the version's settings, so a later Adjust does not inherit it.
    fresh = bool(params) and bool(params.get(FRESH_ATTEMPT))
    if params:
        params = {k: v for k, v in params.items() if k != FRESH_ATTEMPT}
    base_params = redo.mark_own(stage, validate_params(stage, params, a.category))
    # Hand work on the version this one replaces (handwork.py); what the request sends wins.
    hand, hand_files = handwork.carried(db, a, stage, parent, base_params, repeats)
    base_params = {**base_params, **hand}
    if repeats is not None and stage == "rig":
        base_params["again_of"] = repeats.id  # the placed points are that version's too (stages/rig.py parts_owner)
    versions, jobs = [], []
    for i in range(count):
        p = dict(base_params)
        if count > 1 and p.get("seed") is not None:
            p["seed"] = int(p["seed"]) + i
        v = new_version(db, a, stage, parent, p)
        if hand_files:
            folder = library.version_dir(a, v, q.settings)
            library.register_files(v, {key: shutil.copy2(path, folder / path.name) for key, path in hand_files.items()}, q.settings)
            db.commit()
        if prepare is not None:
            prepare(v)
        job = submit(db, a, v, "run", {"params": {**p, FRESH_ATTEMPT: True} if fresh else p})
        versions.append(v)
        jobs.append(job)
    return [{"job": job_to_dict(j), "version": version_to_dict(v)} for j, v in zip(jobs, versions)]
