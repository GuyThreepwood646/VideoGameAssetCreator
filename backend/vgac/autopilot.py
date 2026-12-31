"""Autopilot: run every stage of an asset in order, keep results that pass, pause only when a human is needed.

Rules (decision D11): concept makes one picture; only when that picture fails a check autopilot refuses (the same test
that picks the kept version at every other step) is one more made, with a new seed, and the better of the two kept by the
automated metrics. A run never makes more than two step 1 pictures. Every other stage makes one.
A version is kept when it finished and has no failed check of severity "block" (stop_on="block"), no failed check at
all (stop_on="warn"), or always (stop_on="never"). A stage that already has finished versions but none kept (the
user paused, fixed, or rejected) is re-evaluated instead of re-run. State lives on Asset.autopilot_json and every
change is pushed on the websocket bus as {"type": "autopilot", "asset_id", "autopilot"}.

A Fix is the person's decision: its result is what the later steps are built on. The version the Fix adjusts (or
redraws) is set aside, the Fix's result is judged on its own (kept when it passes, paused on as usual when it fails a
check it cannot accept), and it is never re-ranked against the older versions of its step. When the Fix's build fails
(an error, not a failed check), the version kept before it is kept again and the reason says so.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from sqlalchemy import select

from . import change_words, check_tiers, compose, guidance, headbake, meshgeom, partial, pipeline, quality, redo
from .db import SET_ASIDE_ERROR, STOPPED_ERROR, Asset, Version, _iso, is_stopped, job_to_dict, session_factory, utcnow, version_to_dict
from .events import bus
from .jobs import active_queue
from . import reference
from .reference import STAGE_ORDER

log = logging.getLogger(__name__)

_tasks: dict[str, asyncio.Task] = {}
POLL_SECONDS = 3.0


def default_state(until_stage: str = "export", stop_on: str = "block") -> dict[str, Any]:
    return {"status": "idle", "stage": None, "job_id": None, "version_id": None, "reason": None, "stop_on": stop_on,
            "until_stage": until_stage, "started_at": None, "updated_at": _iso(utcnow()), "stages_done": [],
            "stopped_by_user": False}


def get_state(a: Asset) -> dict[str, Any]:
    return a.autopilot or default_state()


def _set(aid: str, **fields: Any) -> dict[str, Any]:
    with session_factory()() as db:
        a = db.get(Asset, aid)
        state = get_state(a)
        state.update(fields)
        state["updated_at"] = _iso(utcnow())
        a.autopilot = state
        db.commit()
    bus.publish_threadsafe({"type": "autopilot", "asset_id": aid, "autopilot": state})
    return state


def _failed_checks(v: Version) -> list[dict[str, Any]]:
    return [c for c in (v.metrics.get("checks") or []) if not c.get("passed") and c.get("name") not in quality.NOTE_CHECKS]


def _passes(v: Version, stop_on: str) -> tuple[bool, str | None]:
    failed = _failed_checks(v)
    if stop_on == "never" or not failed:
        return True, None
    blocking = [c for c in failed if c.get("severity") == "block"]
    if stop_on == "warn" or blocking:
        c = (blocking or failed)[0]
        return False, c.get("help") or f"check {c.get('name')} failed: {c.get('message')}"
    return True, None


# Faults that are not "block" checks (that severity would show them as problems that break the asset, and the pages treat
# it as serious) but that the person should look at before the automatic run builds on them. Autopilot stops once after
# the step that raised one, under "Stop for serious problems" (stop_on "block"); "warn" already stops on any failed check
# and "never" never stops. The person carries on with Resume, or by hand from the step: a stop is a question, and the
# version is judged again on Resume without this list. Each entry: stage, check name, a test of the failed check, and
# the sentence a person reads (what was noticed, what it may mean, what they can do).
FACING_STOP_REASON = (
    "The two ways of working out which way the character faces disagree by about {value} degrees: the outline of the "
    "drawn views says one thing and where the feet point says another. The character may be facing the wrong way. "
    "Look at the clean-up step (step 4) and its facing check, and turn the character with its fix if it is wrong; or press "
    "\"Continue anyway\" to carry on as it is.")
FACING_OFF_STOP_REASON = (
    "The model may face the wrong way: the outline of the drawn views puts its front about {value} degrees from where it "
    "was left, and the app was not sure enough to turn it. Look at the clean-up step (step 4) and its facing check, and "
    "turn the model with its fix if it is side-on or backwards; or press \"Continue anyway\" to carry on as it is.")
FACING_UNSURE_STOP_REASON = (
    "The app could not tell the character's front from its back: its outline looks almost the same both ways round, and "
    "nothing else settled it. It kept the side the 3D step built as the front. Look at the clean-up step (step 4) and its "
    "facing check; if the face is on the back, turn it round with the check's fix; or press \"Continue anyway\" to carry on as it is.")


def _facing_stop_reason(c: dict[str, Any]) -> str:
    if (c.get("vars") or {}).get("off"):
        return FACING_OFF_STOP_REASON.format(value=f"{c.get('value'):g}" if isinstance(c.get("value"), (int, float)) else c.get("value"))
    if (c.get("vars") or {}).get("unsure"):
        return FACING_UNSURE_STOP_REASON
    value, limit = c.get("value"), c.get("limit")
    return FACING_STOP_REASON.format(value=f"{value:g}" if isinstance(value, (int, float)) else value,
                                     limit=f"{limit:g}" if isinstance(limit, (int, float)) else limit)


FACE_HELD_STOP_REASON = (
    "The face was left as it was, not painted from the picture, because the picture could not be lined up with the "
    "model's face well enough (fit {value} of 1, needs {limit}). The character may be left with a blurry or less "
    "accurate face. Painting it again will not change this. Look at the clean-up step (step 4); building the 3D model "
    "again can give a face the picture fits, or use a clearer picture of the face looking straight at the camera; or "
    "press \"Continue anyway\" to carry on as it is.")
BODY_MARKS_STOP_REASON = (
    "Please check the marks on the body before the 3D steps: the app is not sure where some joints are. Look at Mark the "
    "body in the side views step (step 2), drag any mark that is wrong, remove one whose joint you cannot see, or press These look right, then press \"Continue anyway\".")
POSE_STOP_ASK_TAIL = (
    " Autopilot never redraws the pose on its own, because a redraw can change your character.")
POSE_STOP_OFFER = (
    " \"Open the pose, then redraw the side views (Pose for 3D first)\" has step 2 redraw the pose (it checks the redraw and keeps your own picture if "
    "the character changed), or \"Continue anyway\" builds from the picture as it is. Whichever you pick is remembered, so "
    "it is not asked again for this picture.")
POSE_STOP_NO_OFFER = (
    " No pose redraw is offered for this picture. \"Continue anyway\" builds from the picture as it is, and this is not "
    "asked again for this picture.")


def _pose_stop_reason(c: dict[str, Any]) -> str:
    """What the picture's pose will do to the 3D model and the skeleton, from the pose_for_3d check's own sentence."""
    v = c.get("vars") or {}
    words = " ".join(str(v.get("words") or "").split()) or "The pose will join parts of the 3D model."
    return ("Before the 3D steps: the pose in this picture is likely to cost the skeleton later. " + words
            + " That shows up in the rig as arms or thighs grown into the body and missing finger bones."
            + POSE_STOP_ASK_TAIL + (POSE_STOP_OFFER if v.get("offer") else POSE_STOP_NO_OFFER))


# Entry: stage, check name, a test of the failed check, and the sentence (a format string over value and limit, or a
# function of the check). The step 1 pose check asks once per picture; see ASK_ON_EXISTING.
STOP_AND_ASK: tuple[tuple[str, str, Any, Any], ...] = (
    # only when both tests had an answer and they disagreed; "not measured" (the toes were not found) is a note on the card
    ("prep", "facing_tests", lambda c: (c.get("vars") or {}).get("measured") is not False, _facing_stop_reason),
    ("prep", "face_matches_picture", lambda c: (c.get("vars") or {}).get("reason") == "poor_fit", FACE_HELD_STOP_REASON),
    # a pose that was measured and fails; "not measured" (the cut-out could not be read) is a note on the card
    ("concept", "pose_for_3d", lambda c: (c.get("vars") or {}).get("measured") is not False, _pose_stop_reason),
    # unsure marks on the body: only when the stop is on (bodymarks.STOP_WHEN_UNSURE or the version's body_marks_stop)
    ("turnaround", "body_marks", lambda c: (c.get("vars") or {}).get("stop") is True, BODY_MARKS_STOP_REASON),
)
# Steps whose finished version is also asked about when it already exists when the autopilot reaches it (a picture the
# person added themselves). Each version is asked once: its id goes into the autopilot state's "asked", so Resume, or a
# later run on the same asset, judges it as it is and carries on.
ASK_ON_EXISTING = frozenset({"concept"})


def attention_reason(v: Version, stop_on: str) -> str | None:
    """The plain sentence(s) for a finished version that fails a STOP_AND_ASK check, or None. Only for stop_on "block":
    "warn" has stopped on any failed check already and "never" never stops. A step 1 picture drawn from the person's
    picture is the exception: it always stops once (unless "never"), with its own sentence alone; its failed checks are
    listed on the card with their own fixes."""
    if stop_on != "never" and v.stage == "concept" and compose.completed(v):
        return partial.stop_reason(v)
    if stop_on != "block":
        return None
    # A failed check the app shows as "likely to show in the game" stops the autopilot after its step (honest Ready: the
    # check's own sentence, first). A check that was not measured is a note, never a stop (check_tiers.is_problem), and the
    # named STOP_AND_ASK checks keep their own wording and step.
    named = {name for _, name, _, _ in STOP_AND_ASK}
    likely: list[str] = []
    for c in _failed_checks(v):
        if c.get("name") in named or not check_tiers.is_problem(c) or check_tiers.tier_of(c) != "likely":
            continue
        # A torn model on a route that rebuilds (buildings, D23) was already built again; what is left only warns.
        if c.get("name") == "model_whole" and (c.get("vars") or {}).get("route") in meshgeom.REBUILD_ROUTES:
            continue
        sentence = str(c.get("help") or c.get("message") or c.get("name") or "").strip()
        if sentence and sentence not in likely:
            likely.append(sentence)
    out: list[str] = []
    for stage, name, test, text in STOP_AND_ASK:
        if v.stage != stage:
            continue
        for c in _failed_checks(v):
            if c.get("name") == name and test(c):
                value, limit = c.get("value"), c.get("limit")
                if callable(text):
                    out.append(text(c))
                    break
                out.append(text.format(value=f"{value:g}" if isinstance(value, (int, float)) else value,
                                       limit=f"{limit:g}" if isinstance(limit, (int, float)) else limit))
                break
    if likely:
        likely.append("Look at this step's checks; press \"Continue anyway\" to carry on as it is.")
    return " ".join([*likely, *out]) or None


def _list_with(state: dict[str, Any], key: str, vid: str) -> list[str]:
    return [*[x for x in (state.get(key) or []) if x != vid], vid]


def _asked_with(state: dict[str, Any], vid: str) -> list[str]:
    return _list_with(state, "asked", vid)


def show_drawn(aid: str, old_id: str | None, new_id: str) -> None:
    """A new step 1 picture took over from the person's picture (compose.after_drawing): the old one is asked about again
    if it is ever kept again. A build that is paused or failed, at any step, moves its card to the new picture; one that
    runs reads the state again after its wait and finds the new picture kept."""
    with session_factory()() as db:
        a = db.get(Asset, aid)
        new = db.get(Version, new_id)
        if a is None or new is None:
            return
        state = get_state(a)
        asked = [x for x in (state.get("asked") or []) if x != old_id]
        fields: dict[str, Any] = {"asked": asked}
        if state.get("status") in ("paused", "error"):
            done = compose.completed(new)
            fields.update(status="paused", stage="concept", version_id=new.id, job_id=None, stopped_by_user=False,
                          stages_done=[], reason=partial.stop_reason(new) if done else guidance.AS_IT_IS_REASON)
            if done:
                fields["asked"] = [*asked, new.id]
    _set(aid, **fields)


REDRAW_PAUSE_REASON = "Step 2 redrew your character for 3D (open hands, standing pose). Check the redraw before the 3D build."


def redraw_pause_reason(v: Version, stop_on: str) -> str | None:
    """Pose for 3D first redraws the step 1 picture and every later view starts from the redraw, so Autopilot stops once
    after step 2 for the person to look at it (UI-47). "Never stop for checks" skips this; so does a step 2 without a redraw."""
    if stop_on == "never" or v.stage != "turnaround":
        return None
    if redo.used(v).get("pose_ready") and (v.files or {}).get("pose_ready_picture"):
        return REDRAW_PAUSE_REASON
    return None


def _rank(v: Version) -> tuple[int, int, float, float]:
    """Gate passed, then checks passed, then silhouette match, then newest (so a fix beats its predecessor on a tie)."""
    m = v.metrics or {}
    ts = v.created_at.timestamp() if v.created_at else 0.0
    return (1 if m.get("gate_ok", not _failed_checks(v)) else 0, int(m.get("checks_passed") or 0), float(m.get("silhouette_iou") or 0.0), ts)


def start(aid: str, until_stage: str = "export", stop_on: str = "block", fix: dict[str, Any] | None = None,
          from_stage: str | None = None, stage_params: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """fix = {"stage", "params"}: before continuing, run that stage once more (as an adjust of its kept version when
    there is one) with those params; later stages are unkept so they are rebuilt from the fixed result.
    from_stage: go back to that step. It is made again, built on what is kept in the step before it, and every step
    after it is rebuilt; the results they had are set aside (still in the history). The person's own picture or 3D
    model is kept and the run starts after it (redo_from).
    stage_params = {stage: params}: the settings the person chose for a step's first build; used whenever this run
    starts that step afresh (never for a fix or a resume). None (not given) keeps the settings stored by an earlier
    start, so Resume and going back to an earlier step keep them; a given dict replaces them ({} clears them)."""
    if from_stage is not None and from_stage not in STAGE_ORDER:
        raise ValueError(f"unknown stage {from_stage!r}")
    if until_stage not in STAGE_ORDER:
        raise ValueError(f"unknown stage {until_stage!r}")
    if stop_on not in ("block", "warn", "never"):
        raise ValueError("stop_on must be block, warn or never")
    if stage_params and any(k not in STAGE_ORDER or not isinstance(v, dict) for k, v in stage_params.items()):
        raise ValueError("stage_params must map stage ids to settings")
    if fix and fix.get("stage") not in STAGE_ORDER:
        raise ValueError("fix.stage must be a stage id")
    if fix and fix.get("op") not in (None, "refine"):
        raise ValueError("fix.op must be refine when given")
    if fix and fix.get("op") == "refine" and not (isinstance(fix.get("instruction"), str) and 0 < len(fix["instruction"]) <= 2000):
        raise ValueError("a refine fix needs an instruction")
    if fix and fix.get("op") == "refine" and fix.get("stage") in change_words.NEVER_READ:
        raise ValueError(change_words.NOTHING_WOULD_CHANGE + change_words.INSTEAD[fix["stage"]])
    t = _tasks.get(aid)
    if t is not None and not t.done():
        return _set(aid)
    # Not given: the stored settings stay (Resume, going back to a step). Given with a step to go back to: they replace
    # that step's, and the other steps keep theirs. Given for a new run: they replace all of them.
    chosen: dict[str, Any] = {}
    if stage_params is not None:
        with session_factory()() as db:
            stored = get_state(db.get(Asset, aid)).get("stage_params")
        chosen = {"stage_params": merged_stage_params(stored, stage_params, from_stage)}
    state = _set(aid, status="running", reason=None, stop_on=stop_on, until_stage=until_stage, started_at=_iso(utcnow()),
                 pending_fix=fix or None, pending_from=from_stage, stopped_by_user=False, note=None, **chosen)
    _tasks[aid] = asyncio.get_running_loop().create_task(_run(aid))
    return state


def merged_stage_params(stored: dict | None, given: dict | None, from_stage: str | None) -> dict | None:
    if not from_stage:
        return given or None
    # The step gone back to takes exactly what was sent, so sending none for it means the usual settings.
    return {**{k: v for k, v in (stored or {}).items() if k != from_stage}, **(given or {})} or None


# The steps a newer clean-up leaves behind: they were made from an earlier one.
AFTER_CLEAN_UP = ("rig", "export")


def stale(db: Any, v: Version) -> bool:
    """A kept skeleton or export made before the kept clean-up and from another one (painted or reshaped since)."""
    if v.stage not in AFTER_CLEAN_UP:
        return False
    kept = pipeline.selected(db, v.asset_id, "prep")
    if kept is None or kept.created_at <= v.created_at:
        return False
    seen: set[str] = set()
    p: Version | None = v
    while p is not None and p.stage != "prep" and p.id not in seen:
        seen.add(p.id)
        p = db.get(Version, p.parent_version_id) if p.parent_version_id else None
    return p is not None and p.id != kept.id


def resume_all() -> int:
    """After a restart, pick every autopilot up where it was: its state says running but no task exists. _run
    re-evaluates from the database, so nothing is duplicated. Returns the number resumed."""
    with session_factory()() as db:
        ids = [a.id for a in db.scalars(select(Asset)).all() if (a.autopilot or {}).get("status") == "running"]
    n = 0
    for aid in ids:
        t = _tasks.get(aid)
        if t is not None and not t.done():
            continue
        _set(aid, reason=None)
        _tasks[aid] = asyncio.get_running_loop().create_task(_run(aid))
        n += 1
    if n:
        log.info("autopilot resumed for %d asset(s) after restart", n)
    return n


STOPPED_REASON = "You stopped it. Everything made so far is kept. Press Resume to carry on from this step."


def stop(aid: str) -> dict[str, Any]:
    """Stop the autopilot now. The caller also stops the step in progress (JobQueue.stop_asset); Resume starts the
    autopilot again and that step runs once more with the same settings."""
    t = _tasks.get(aid)
    if t is not None and not t.done():
        t.cancel()
    return _set(aid, status="paused", reason=STOPPED_REASON, stopped_by_user=True, job_id=None)


def steer_by_hand(aid: str) -> dict[str, Any]:
    """"Steer by hand instead": the autopilot is put away for this asset (idle), so the page stops offering to resume
    it. A running autopilot is left alone (Stop comes first). Nothing made is touched."""
    t = _tasks.get(aid)
    if t is not None and not t.done():
        return _set(aid)
    return _set(aid, status="idle", reason=None, stopped_by_user=False, job_id=None, pending_fix=None, pending_from=None,
                note=None, by_hand=True)


def _set_aside_among(version_ids: list[str]) -> bool:
    """True when none of these versions finished and one was set aside while the build waited (a step the person
    changed under it): the loop looks at what is kept now and makes the step again, instead of ending as failed."""
    with session_factory()() as db:
        vs = [db.get(Version, vid) for vid in version_ids]
        return (not any(v is not None and v.status == "done" for v in vs)
                and any(v is not None and v.status == "rejected" and v.error == SET_ASIDE_ERROR for v in vs))


def _stopped_among(version_ids: list[str]) -> bool:
    """True when the person stopped one of these versions (the job log's Stop while the autopilot was waiting)."""
    with session_factory()() as db:
        return any(v is not None and is_stopped(v) for v in (db.get(Version, vid) for vid in version_ids))


async def _wait(version_ids: list[str]) -> None:
    """Block until every version has finished (done, error or rejected)."""
    while True:
        await asyncio.sleep(POLL_SECONDS)
        with session_factory()() as db:
            vs = [db.get(Version, vid) for vid in version_ids]
            if all(v is None or v.status in ("done", "error", "rejected") for v in vs):
                return


FIX_FAILED_REASON = ("The fix could not be made ({error}), so the result kept before it is used again and the later "
                     "steps are built on that.")


def _settle_fix(aid: str, vid: str, fallback: str | None, stop_on: str) -> bool:
    """After a Fix's version finished: keep it when it passes (it is never re-ranked against older versions); pause on
    it when it fails a check it cannot accept; when it errored, keep the version kept before again (said in the
    reason). Returns False when the autopilot paused or stopped."""
    with session_factory()() as db:
        v = db.get(Version, vid)
        if v is not None and v.status == "done":
            ok, reason = _passes(v, stop_on)
            if not ok:
                _set(aid, status="paused", stage=v.stage, version_id=v.id, job_id=None, reason=reason)
                return False
            ask = attention_reason(v, stop_on)
            if ask:
                _set(aid, status="paused", stage=v.stage, version_id=v.id, job_id=None, reason=ask,
                     asked=_asked_with(get_state(db.get(Asset, aid)), v.id))
                return False
            pipeline.select(db, v)
            _set(aid, stage=v.stage, version_id=v.id, job_id=None)
            return True
        err = (v.error if v is not None else None) or "the step failed"
        old = db.get(Version, fallback) if fallback else None
        if old is None:
            _set(aid, status="error", stage=v.stage if v is not None else None, job_id=None,
                 reason=f"The step failed: {str(err)[:300]}")
            return False
        old.status = "done"
        db.commit()
        pipeline.select(db, old)
        bus.publish_threadsafe({"type": "version", "version": version_to_dict(old)})
        note = FIX_FAILED_REASON.format(error=str(err)[:200])
        _set(aid, stage=old.stage, version_id=old.id, job_id=None, reason=note, note=note)
        return True


# Step 1 pictures that came from the person, not from the description (stages/concept.py, compose.py).
OWN_PICTURES = ("upload", "upload_edit", "compose", "compose_edit")


def _current(a: Asset, stage: str) -> Version | None:
    """The kept finished version of a stage, else the newest finished one."""
    done = [v for v in a.versions if v.stage == stage and v.status == "done"]
    return next((v for v in done if v.selected), done[-1] if done else None)


def _own_picture(a: Asset, v: Version) -> bool:
    """"Upscale it" marks a painted picture as an edited upload too, so what it was made bigger from decides."""
    by_id = {x.id: x for x in a.versions}
    seen: set[str] = set()
    while (origin := by_id.get((v.params or {}).get("upscaled_from"))) is not None and origin.id not in seen:
        seen.add(origin.id)
        v = origin
    return (v.params or {}).get("source") in OWN_PICTURES


def _redraw_failed(aid: str, version_ids: list[str]) -> bool:
    """After waiting for a step 1 drawing: when a redraw that was to replace the kept picture failed, pause at the kept
    one and say so, so the build never carries on by itself as if nothing had been asked. True when it paused."""
    with session_factory()() as db:
        vs = [db.get(Version, vid) for vid in version_ids]
        failed = next((v for v in vs if v is not None and v.status == "error" and compose.mark(v).get("replaces")), None)
        kept = pipeline.selected(db, aid, "concept") if failed is not None else None
        if failed is None or kept is None or kept.status != "done":
            return False
        reason = f"{guidance.REDRAW_FAILED} {failed.error or ''}".strip()
        kept_id = kept.id
    _set(aid, status="paused", stage="concept", version_id=kept_id, job_id=None, reason=reason)
    return True


def _refused(vid: str, stop_on: str) -> bool:
    """True when this step 1 picture failed: it errored, or it finished and fails a check autopilot refuses at this
    stop_on (the test _passes). A picture stopped or set aside is rejected, not errored, so it is not a failure here."""
    with session_factory()() as db:
        v = db.get(Version, vid)
        if v is None:
            return False
        return v.status == "error" or (v.status == "done" and not _passes(v, stop_on)[0])


def _draw_again(aid: str, params: dict[str, Any], stages_done: list[str]) -> str | None:
    """The run's second step 1 picture: the same settings with the next seed (a fixed seed moves on by one). Returns its
    version id, or None when it could not start (the autopilot is then in error)."""
    with session_factory()() as db:
        a = db.get(Asset, aid)
        if params.get("seed") is not None:
            params = {**params, "seed": int(params["seed"]) + 1}
        try:
            pairs = pipeline.run_stage(db, a, "concept", params=params)
        except Exception as e:  # noqa: BLE001
            _set(aid, status="error", stage="concept", reason=f"Could not start the step: {e}", stages_done=stages_done)
            return None
    _set(aid, status="running", stage="concept", job_id=pairs[0]["job"]["id"], version_id=pairs[0]["version"]["id"],
         stages_done=stages_done)
    return pairs[0]["version"]["id"]


def _ancestor(db: Any, v: Version | None, stage: str) -> Version | None:
    """Walk parent_version_id from `v` to find the nearest ancestor in `stage`, or None."""
    seen: set[str] = set()
    cur = v
    while cur is not None and cur.id not in seen:
        seen.add(cur.id)
        if cur.stage == stage:
            return cur
        cur = db.get(Version, cur.parent_version_id) if cur.parent_version_id else None
    return None


# The own-hair piece is split off the haired build, and hair lying on the back and chest cannot be split off: on long
# hair the piece came out cut at the chin, a smooth shell with holes (PL-434). The companion runs only when the hair
# finder measured the hair ending by the shoulders (hair.py: the shoulder line is 0.18 of the height from the top).
OWN_HAIR_REACH_MAX = 0.2
# The companion is kept only when its piece keeps this share of the haired build's hair length (own_hair.reach_kept).
OWN_HAIR_KEPT_MIN = 0.85


def _hair_reach(v: Version) -> float | None:
    """How far down the hair reaches as a share of the height from the top (hair_detail's finder), or None."""
    reach = (((v.metrics or {}).get("hair_detail") or {}).get("find") or {}).get("reach")
    return float(reach) if isinstance(reach, (int, float)) else None


def _needs_own_hair_companion(db: Any, a: Asset, v: Version, state: dict[str, Any]) -> tuple[bool, Version | None, Version | None]:
    """True when a finished humanoid clean-up should automatically build a bald + own-hair companion:
    own_hair_piece is not turned off, this build is not already bald/own-hair, head_bake skipped specifically
    because hair hangs over the face, the hair was measured ending by the shoulders, and this version has not
    already triggered a companion in this run."""
    if a.category != "humanoid" or v.stage != "prep" or v.status != "done":
        return False, None, None
    prep_settings = (state.get("stage_params") or {}).get("prep") or {}
    if prep_settings.get("own_hair_piece") is False or (v.params or {}).get("own_hair_piece") is False:
        return False, None, None
    if v.id in (state.get("own_hair_attempted") or []):
        return False, None, None
    hb = (v.metrics or {}).get("head_bake") or {}
    if hb.get("applied") is True or hb.get("reason") != headbake.HAIR_OVER_FACE:
        return False, None, None
    reach = _hair_reach(v)
    if reach is None or reach > OWN_HAIR_REACH_MAX:
        return False, None, None
    m = v.metrics or {}
    if (m.get("own_hair") or {}).get("ran") is True or (m.get("hair_library") or {}).get("attached") is True:
        return False, None, None
    vp = v.params or {}
    if redo.used(v).get("hair_source") == "library" or vp.get("own_hair_source_prep") or vp.get("own_hair_source_mesh"):
        return False, None, None
    haired_mesh = _ancestor(db, v, "mesh") or pipeline.selected(db, a.id, "mesh")
    if haired_mesh is not None and (
        redo.used(haired_mesh).get("hair_source") == "library" or (haired_mesh.params or {}).get("source") == "upload"
    ):
        return False, None, None
    if "turnaround" in pipeline.skipped_stages(a.category, a.make_it_move, a.build_views):
        return False, None, None
    concept_v = pipeline.selected(db, a.id, "concept") or _ancestor(db, v, "concept")
    if concept_v is None or concept_v.status != "done":
        return False, None, None
    return True, concept_v, haired_mesh


def _companion_args(db: Any, a: Asset, v: Version, state: dict[str, Any]) -> tuple[str, str, str | None] | None:
    if v.stage != "prep":
        return None
    run_comp, c_v, hm_v = _needs_own_hair_companion(db, a, v, state)
    if not run_comp or c_v is None:
        return None
    return v.id, c_v.id, hm_v.id if hm_v is not None else None


async def _run_companion_step(aid: str, stage: str, params: dict[str, Any], parent_id: str,
                              stages_done: list[str]) -> tuple[str, str | None]:
    """Start one companion stage, wait for it, and return ('ok'|'failed'|'paused'|'set_aside', version_id)."""
    with session_factory()() as db:
        a = db.get(Asset, aid)
        pairs = pipeline.run_stage(db, a, stage, params=params, parent_version_id=parent_id)
    vid = pairs[0]["version"]["id"]
    _set(aid, status="running", stage=stage, job_id=pairs[0]["job"]["id"], version_id=vid, stages_done=stages_done)
    await _wait([vid])
    if _set_aside_among([vid]):
        return "set_aside", None
    if _stopped_among([vid]):
        _set(aid, status="paused", stage=stage, job_id=None, reason=STOPPED_REASON, stopped_by_user=True)
        return "paused", None
    with session_factory()() as db:
        v = db.get(Version, vid)
        if v is None or v.status != "done":
            return "failed", vid
    return "ok", vid


async def _run_own_hair_companion(aid: str, haired_prep_id: str, concept_id: str, haired_mesh_id: str | None,
                                  stop_on: str, stages_done: list[str]) -> tuple[str, str]:
    """Build bald turnaround -> bald mesh -> own-hair prep from the same concept, promoting it if own_hair ran, the
    face close-up was baked onto the head (what the companion is for) and the piece kept the hair's length, or falling
    back cleanly to `haired_prep_id`."""
    with session_factory()() as db:
        a = db.get(Asset, aid)
        hp = db.get(Version, haired_prep_id)
        if hp is not None:
            pipeline.select(db, hp)
        state = get_state(a)
        stage_params = dict(state.get("stage_params") or {})
        attempted = _list_with(state, "own_hair_attempted", haired_prep_id)
    _set(aid, own_hair_attempted=attempted)

    try:
        turn_params = {**dict(stage_params.get("turnaround") or {}), "hair_source": "library", "bald_views": True}
        status, turn_vid = await _run_companion_step(aid, "turnaround", turn_params, concept_id, stages_done)
        if status in ("paused", "set_aside"):
            return status, haired_prep_id
        if status == "ok" and turn_vid is not None:
            mesh_params = {**dict(stage_params.get("mesh") or {}), "hair_source": "library"}
            status, mesh_vid = await _run_companion_step(aid, "mesh", mesh_params, turn_vid, stages_done)
            if status in ("paused", "set_aside"):
                return status, haired_prep_id
            if status == "ok" and mesh_vid is not None:
                prep_params = dict(stage_params.get("prep") or {})
                prep_params["own_hair_piece"] = True
                prep_params["own_hair_source_prep"] = haired_prep_id
                if haired_mesh_id:
                    prep_params["own_hair_source_mesh"] = haired_mesh_id
                status, prep_vid = await _run_companion_step(aid, "prep", prep_params, mesh_vid, stages_done)
                if status in ("paused", "set_aside"):
                    return status, haired_prep_id
                if status == "ok" and prep_vid is not None:
                    with session_factory()() as db:
                        bp = db.get(Version, prep_vid)
                        if (bp is not None and bp.status == "done"
                                and ((bp.metrics or {}).get("own_hair") or {}).get("ran") is True
                                and ((bp.metrics or {}).get("head_bake") or {}).get("applied") is True
                                and float(((bp.metrics or {}).get("own_hair") or {}).get("reach_kept") or 0.0) >= OWN_HAIR_KEPT_MIN
                                and _passes(bp, stop_on)[0]):
                            pipeline.select(db, bp)
                            return "ok", bp.id
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001  (companion failure always falls back cleanly to the haired clean-up)
        log.exception("own-hair companion failed for %s (%s); falling back to haired prep", aid, haired_prep_id)

    with session_factory()() as db:
        hp = db.get(Version, haired_prep_id)
        if hp is not None:
            pipeline.select(db, hp)
    return "ok", haired_prep_id


def redo_from(a: Asset, stage: str) -> tuple[str, Version | None]:
    """Where "this step and every step after it" really starts, and the version of the person's own that it keeps:
    a 3D model they brought is not built again (nor the pictures made of it), and their own picture is not painted
    over from the description. frontend/src/pipeline/startOver.ts redoStart says the same on the page."""
    order = [s for s in STAGE_ORDER if s not in pipeline.skipped_stages(a.category, a.make_it_move, a.build_views)]
    model = _current(a, "mesh")
    if model is not None and (model.params or {}).get("source") == "upload" and STAGE_ORDER.index(stage) <= STAGE_ORDER.index("mesh"):
        return order[order.index("mesh") + 1], model
    picture = _current(a, "concept")
    if stage == "concept" and picture is not None and _own_picture(a, picture):
        return order[1], picture
    return stage, None


async def _run(aid: str) -> None:
    try:
        while True:
            with session_factory()() as db:
                a = db.get(Asset, aid)
                state = get_state(a)
                until = state.get("until_stage", "export")
                stop_on = state.get("stop_on", "block")
                # Going back to an earlier step: its results and every later step's are set aside, so the normal
                # loop below makes them again from what is kept before that step.
                frm = state.get("pending_from")
                if frm:
                    frm, own = redo_from(a, frm)
                    if own is not None and not own.selected:
                        pipeline.select(db, own)
                    made_again = STAGE_ORDER[STAGE_ORDER.index(frm):]
                    pipeline.set_aside(db, a, made_again)
                    _set(aid, pending_from=None, stage=frm, version_id=None, job_id=None,
                         stages_done=[s for s in state.get("stages_done", []) if s not in made_again])
                    continue
                # A requested fix: re-run its stage with the params (adjust of the kept version when one exists),
                # unkeep everything after it, then let the normal loop pick the result up.
                fix = state.get("pending_fix")
                if fix:
                    fstage = fix["stage"]
                    # A fix at a later step ("Open the pose, then redraw the side views (Pose for 3D first)" from a paused step 1) builds on the
                    # version the autopilot paused on: choosing it is keeping that version.
                    pv = db.get(Version, state["version_id"]) if state.get("version_id") else None
                    if (pv is not None and pv.asset_id == aid and pv.status == "done" and pv.stage in STAGE_ORDER
                            and STAGE_ORDER.index(pv.stage) < STAGE_ORDER.index(fstage)
                            and pipeline.selected(db, aid, pv.stage) is None):
                        pipeline.select(db, pv)
                    kept = pipeline.selected(db, aid, fstage)
                    later = STAGE_ORDER[STAGE_ORDER.index(fstage) + 1:]
                    # Everything built on the old result is superseded: mark it rejected so it is rebuilt, not re-kept.
                    pipeline.set_aside(db, a, later)
                    # A redraw fix ("Redraw it ready for 3D") is a refine of the result the autopilot paused on.
                    base = kept if kept is not None and kept.status == "done" else None
                    if base is None and fix.get("op") == "refine" and state.get("version_id"):
                        cand = db.get(Version, state["version_id"])
                        if cand is not None and cand.asset_id == aid and cand.stage == fstage and cand.status == "done":
                            base = cand
                    # What the Fix replaces: set aside below, so the Fix's result is judged on its own; kept again only
                    # when the Fix fails to build.
                    replaced = base if fix.get("op") == "refine" else (kept if kept is not None and kept.status == "done" else None)
                    fallback = kept.id if kept is not None and kept.status == "done" else None
                    if fix.get("op") == "refine" and base is not None:
                        inherited = {k: val for k, val in redo.carried(db, base, "tune")[0].items() if k != "reference_experimental"}
                        v = pipeline.new_version(db, a, fstage, base, {**inherited, **(fix.get("params") or {})})
                        job = pipeline.submit(db, a, v, "refine", {"instruction": fix["instruction"], "view": None, "mask_png": None,
                                                                    "params": fix.get("params") or {}})
                        pairs = [{"job": job_to_dict(job), "version": version_to_dict(v)}]
                    elif kept is not None and kept.status == "done":
                        v = pipeline.new_version(db, a, fstage, kept, {**redo.carried(db, kept, "tune")[0], **(fix.get("params") or {})})
                        job = pipeline.submit(db, a, v, "adjust", {"params": fix.get("params") or {}})
                        pairs = [{"job": job_to_dict(job), "version": version_to_dict(v)}]
                    else:
                        pairs = pipeline.run_stage(db, a, fstage, count=1, params=fix.get("params") or {})
                    for v in a.versions:
                        if v.stage == fstage:
                            v.selected = False
                    if replaced is not None and replaced.status == "done":
                        replaced.status = "rejected"
                    db.commit()
                    target = fstage
                    version_ids = [pair["version"]["id"] for pair in pairs]
                    _set(aid, status="running", stage=target, job_id=pairs[0]["job"]["id"], version_id=version_ids[0], pending_fix=None)
                    await _wait(version_ids)
                    if _set_aside_among(version_ids):
                        continue
                    if _stopped_among(version_ids):
                        _set(aid, status="paused", stage=target, job_id=None, reason=STOPPED_REASON, stopped_by_user=True)
                        return
                    if not _settle_fix(aid, version_ids[0], fallback, stop_on):
                        return
                    continue
                stages_done: list[str] = []
                target: str | None = None
                # Steps the asset skips (material skips turnaround; a solid object or building skips Make it move unless
                # the person turned it on) are never run, kept or asked about.
                skips = pipeline.skipped_stages(a.category, a.make_it_move, a.build_views)
                for s in STAGE_ORDER:
                    if s in skips:
                        if s == until:
                            break
                        continue
                    sel = pipeline.selected(db, aid, s)
                    if s == "concept" and compose.redrawing(a) is not None:
                        sel = None  # a drawing on its way replaces it: wait for it, never build on the old picture
                    if sel is not None and sel.status == "done" and stale(db, sel):
                        # Made from a clean-up since replaced: made again from the kept one. It stays kept until the new
                        # one is, so a failure, a stop or a restart loses nothing.
                        told = (f"{reference.STAGE_NAMES[s]['plain']}: made again because the clean-up changed after it. The earlier "
                                "version stays in the history.")
                        note = get_state(db.get(Asset, aid)).get("note")
                        if told not in (note or ""):
                            _set(aid, note=f"{note} {told}" if note else told)
                        sel = None
                    if sel is not None and sel.status == "done":
                        if s == "concept":
                            # A redraw the person stopped and then carried on past is history: Resume never brings it back.
                            stopped = [v for v in a.versions if v.stage == "concept" and is_stopped(v)]
                            if stopped and compose.mark(max(stopped, key=lambda v: v.created_at)).get("replaces"):
                                q = active_queue()
                                if q is not None:
                                    q.dismiss_stopped(aid, "concept")
                        # A kept picture (the person's own, or one made by hand) is asked about once too.
                        ask = attention_reason(sel, stop_on) if s in ASK_ON_EXISTING and sel.id not in (state.get("asked") or []) else None
                        if ask:
                            _set(aid, status="paused", stage=s, version_id=sel.id, job_id=None, reason=ask,
                                 stages_done=stages_done, asked=_asked_with(state, sel.id))
                            return
                        stages_done.append(s)
                        if s == until:
                            break
                        continue
                    target = s
                    break
                if target is None:
                    _set(aid, status="done", stage=None, job_id=None, reason=state.get("note"), stages_done=stages_done)
                    # Items set aside from a character are made after it, then put on it (vgac/items.py).
                    try:
                        from . import items

                        items.after_autopilot(aid)
                    except Exception:  # noqa: BLE001  (the character is done either way)
                        log.exception("items after the autopilot of %s", aid)
                    return
                # Versions already queued or running in this stage are waited for, never duplicated.
                inflight = [v for v in a.versions if v.stage == target and v.status in ("queued", "running")]
                if inflight:
                    version_ids = [v.id for v in inflight]
                    _set(aid, status="running", stage=target, job_id=inflight[0].job_id, version_id=inflight[0].id, stages_done=stages_done)
                    await _wait(version_ids)
                    if target == "concept" and _redraw_failed(aid, version_ids):
                        return
                    if _stopped_among(version_ids):
                        _set(aid, status="paused", stage=target, job_id=None, reason=STOPPED_REASON, stopped_by_user=True)
                        return
                    continue
                # Existing finished versions in this stage (after a pause) are judged instead of re-run.
                comp_args = None
                finished = [v for v in a.versions if v.stage == target and v.status == "done" and not stale(db, v)]
                if finished:
                    best = sorted(finished, key=_rank, reverse=True)[0]
                    ok, reason = _passes(best, stop_on)
                    if not ok and target in ASK_ON_EXISTING and compose.completed(best) and best.id not in (state.get("asked") or []):
                        _set(aid, status="paused", stage=target, version_id=best.id, job_id=None,
                             reason=attention_reason(best, stop_on), stages_done=stages_done, asked=_asked_with(state, best.id))
                        return
                    if ok:
                        # A picture the person added is asked about once (the pose), then carried on with as it is.
                        ask = attention_reason(best, stop_on) if target in ASK_ON_EXISTING and best.id not in (state.get("asked") or []) else None
                        if ask:
                            _set(aid, status="paused", stage=target, version_id=best.id, job_id=None, reason=ask,
                                 stages_done=stages_done, asked=_asked_with(state, best.id))
                            return
                        comp_args = _companion_args(db, a, best, state)
                        if comp_args is None:
                            pipeline.select(db, best)
                            _set(aid, stage=target, version_id=best.id, stages_done=stages_done)
                            continue
                    else:
                        _set(aid, status="paused", stage=target, version_id=best.id, job_id=None, reason=reason, stages_done=stages_done)
                        return
                if comp_args is not None:
                    outcome, chosen_id = await _run_own_hair_companion(aid, *comp_args, stop_on, stages_done)
                    if outcome == "paused":
                        return
                    if outcome == "set_aside":
                        continue
                    _set(aid, stage="prep", version_id=chosen_id, job_id=None, stages_done=stages_done)
                    continue
                # A step the person stopped earlier is resumed (same settings) instead of started a second time.
                q = active_queue()
                if q is not None and q.resume_asset(aid, target):
                    continue
                # The person's own picture could not be prepared: stop and say so, never paint something else instead.
                # Only the newest picture counts, and one that was stopped or set aside is no picture at all: an old
                # failed upload that was replaced since does not stop the build.
                if target == "concept":
                    pictures = [v for v in a.versions if v.stage == "concept"]
                    newest = next((v for v in reversed(pictures)
                                   if not (v.status == "rejected" and v.error in (STOPPED_ERROR, SET_ASIDE_ERROR))), None)
                    if newest is not None and newest.status == "error" and (newest.params or {}).get("source") == "upload":
                        _set(aid, status="error", stage=target, version_id=newest.id, job_id=None, stages_done=stages_done,
                             reason="We could not prepare your picture. Add it again, or reject that version to have a picture "
                                    "painted from the description instead.")
                        return
                    # A drawing from the person's picture that failed, or a first one that was only stopped and set aside,
                    # is never followed by pictures painted from the words.
                    broken = newest if newest is not None and newest.status == "error" and compose.completed(newest) else None
                    if newest is None and pictures and compose.completed(pictures[-1]):
                        broken = pictures[-1]
                    if broken is not None:
                        _set(aid, status="error", stage=target, version_id=broken.id, job_id=None, stages_done=stages_done,
                             reason=guidance.DRAWN_BROKEN)
                        return
                # Run the stage (one picture; concept may draw a second after this one is judged, see _draw_again).
                stage_settings = dict((state.get("stage_params") or {}).get(target) or {})
                try:
                    pairs = pipeline.run_stage(db, a, target, params=stage_settings)
                except Exception as e:  # noqa: BLE001
                    _set(aid, status="error", stage=target, reason=f"Could not start the step: {e}", stages_done=stages_done)
                    return
                version_ids = [p["version"]["id"] for p in pairs]
                _set(aid, status="running", stage=target, job_id=pairs[0]["job"]["id"], version_id=version_ids[0], stages_done=stages_done)
            await _wait(version_ids)
            if target == "concept" and len(version_ids) == 1 and _refused(version_ids[0], stop_on):
                again = _draw_again(aid, stage_settings, stages_done)
                if again is None:
                    return
                version_ids.append(again)
                await _wait(version_ids)
            with session_factory()() as db:
                vs = [db.get(Version, vid) for vid in version_ids]
                done = [v for v in vs if v.status == "done"]
                if not done and any(v is not None and v.status == "rejected" and v.error == SET_ASIDE_ERROR for v in vs):
                    continue
                if not done and any(v is not None and is_stopped(v) for v in vs):
                    _set(aid, status="paused", stage=target, job_id=None, reason=STOPPED_REASON, stopped_by_user=True)
                    return
                if not done:
                    err = next((v.error for v in vs if v.error), None) or "the step failed"
                    _set(aid, status="error", stage=target, reason=f"The step failed: {str(err)[:300]}")
                    return
                best = sorted(done, key=_rank, reverse=True)[0]
                ok, reason = _passes(best, stop_on)
                if not ok:
                    _set(aid, status="paused", stage=target, version_id=best.id, job_id=None, reason=reason)
                    return
                comp_args = _companion_args(db, a, best, get_state(a))
                if comp_args is None:
                    redraw = redraw_pause_reason(best, stop_on) or attention_reason(best, stop_on)
                    if redraw:
                        if target in ASK_ON_EXISTING:
                            pipeline.select(db, best)  # the picture the question is about is the one Resume carries on with
                        _set(aid, status="paused", stage=target, version_id=best.id, job_id=None, reason=redraw,
                             asked=_asked_with(get_state(db.get(Asset, aid)), best.id))
                        return
                    pipeline.select(db, best)
                    _set(aid, stage=target, version_id=best.id, job_id=None)
            if comp_args is not None:
                outcome, chosen_id = await _run_own_hair_companion(aid, *comp_args, stop_on, stages_done)
                if outcome == "paused":
                    return
                if outcome == "set_aside":
                    continue
                with session_factory()() as db:
                    chosen = db.get(Version, chosen_id)
                    redraw = (redraw_pause_reason(chosen, stop_on) or attention_reason(chosen, stop_on)) if chosen is not None else None
                    if redraw:
                        _set(aid, status="paused", stage="prep", version_id=chosen_id, job_id=None, reason=redraw,
                             asked=_asked_with(get_state(db.get(Asset, aid)), chosen_id))
                        return
                    if chosen is not None:
                        pipeline.select(db, chosen)
                _set(aid, stage="prep", version_id=chosen_id, job_id=None)
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001
        log.exception("autopilot %s crashed", aid)
        _set(aid, status="error", reason=f"Autopilot stopped unexpectedly: {e}")
