"""In-process job queue: one asyncio worker per instance (a, b, host), job rows as the queue.

A worker loops over queued jobs for its instance, waits while free system RAM is below min_free_ram_gb, runs the
stage operation named by the job kind ("<stage>.<run|refine|adjust>", or "material.<stage>.<op>" for the tileable
material category), and records status, progress, message and timing in the job table. One job per instance at a
time, never two. Job and version changes are pushed to the websocket bus. Nothing is held only in memory, so a
restart resumes queued jobs (running jobs from a crashed server are re-queued at start).

Graphics cards can be turned off in the app, and each card can be limited to some kinds of work (prefs.json, see
prefs.py). route() picks the card for a job: the preferred one from the stage tables unless it is off or not allowed
that kind of work, else the first card that is on, allowed, and capable (Settings.instance_capabilities), else
nothing, in which case the job waits on the preferred card with a "Waiting for ..." message. JobQueue.configure
moves queued jobs (and, when a card is turned off, its running job) to where route() sends them.

Default card and sharing (prefs.json default_instance, share_when_busy; System page, "Graphics cards"): with a default
card, every new job whose step that card can run goes there first, instead of the step's usual card (a rig that
skips rigging goes to the host and needs no card). With sharing on, a card with nothing to do takes the oldest waiting job from a card that
is busy, when it can run that step and is allowed to (JobQueue.take_shared). A job is never split across cards, and a
running job never moves for sharing.

Lending a card to a running step (step 2 on both cards; docs/AFTER-TEST-CHANGES.md D2 items 17 and 19): a running
job may borrow a second card for part of its work (JobQueue.lend). The card is lent only when it is on, allowed that
kind of work, idle, has nothing waiting (on it, or, with sharing on, anywhere it would take over), its engine already
answers and has the memory the work needs. While lent, the card's worker picks nothing and sharing gives it nothing;
the job hands it back when it ends, fails or is stopped (Lease.end), and the worker hands back anything left over
when the job finishes. Turning the lent card off takes it back from the job (Lease.revoked), and so does a waiting
step the lent card would otherwise run (JobQueue.recall_lent; step 2 only, and only with enough free RAM to start that
step): the job finishes the picture it is drawing there and draws the rest on its own card. The host lane borrows
too (item 20b: the clean-up's face pass draws a second close-up at once): its job runs on no card, so it names the
kind of work the card must be allowed (`kind`, pictures) and the card already drawing its first close-up (`avoid`).
The face pass also takes the card it draws its first close-up on as a lease (`only`, no memory audit: it draws there
in any case), so the queue does not start other work on that card or lend it while the close-ups are drawn.

On-demand start (instances.py): before a job runs on a card the backend can start (engine settings or a start
script), the worker calls Supervisor.ensure_running. While the instance starts the job stays queued with "Starting the graphics engine on
<gpu> (about a minute)"; if the start fails the card counts as unavailable (like a card that is off) until Try again
or the card is turned off and on, so the job moves to another card that can run it or waits with the reason. A card
that is off is never started, and host jobs never start anything. An instance the backend started is stopped when its
card is turned off, and after stop_when_idle_minutes without work (prefs.json; 0 = never).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import psutil
from sqlalchemy import func, select

from . import assetlock, cardlog, cardmem, comfy_inputs, estimates, gpuwatch, model_choices, prefs, redo
from .comfy import JOB_PROMPTS, JOB_STOPPED, ComfyClient, withdraw_job_prompts
from .config import Settings, get_settings
from .db import SET_ASIDE_ERROR, STOPPED_ERROR, Asset, Job, Version, is_stopped, job_to_dict, session_factory, utcnow, version_to_dict
from .events import bus
from . import instances as instances_mod
from .instances import NotOwned, StartAborted, StartFailed, Supervisor
from .reference import STAGE_ORDER

log = logging.getLogger("vgac.jobs")
MESSAGE_THROTTLE_SECONDS = 5.0
RAM_RELEASE_MIN_SECONDS = 60.0  # at most this often an idle engine is asked to give back its cached models
WAIT_PREFIX = "Waiting for "  # the start of the message note_waits writes on a queued job
IDLE_CHECK_SECONDS = 15.0  # how often the queue checks for idle engines to stop and engines that went away
# A card with no running, lent or queued work for this long has its engine unload its models (unload_idle), so the
# card's memory is free for other programs. Long enough that the next step of a build, queued as the last one ends,
# still finds the models loaded. While a clean-up is running or waiting the models stay, since it comes back to the
# card after minutes of processor work, as long as the app can see another program asking for the card (gpuwatch).
IDLE_UNLOAD_SECONDS = 60.0
# Releasing a card for another program (JobQueue._release_for): how long an idle engine has to give the memory back
# after it is asked to unload, and after it is asked to drop its RAM cache too, before the next step.
RELEASE_ESCALATE_SECONDS = 15.0
RELEASE_STOP_SECONDS = 60.0
RELEASE_GIVE_UP_SECONDS = 3600.0
RELEASE_UNANSWERED_SECONDS = 600.0  # how long in a row the engine or the counters may stay silent
STARTING_PREFIX = "Starting the graphics engine on "
START_FAILED_PREFIX = "Could not start the graphics engine on "

GB = 1024**3
MB = 1024**2
HOST = "host"
JUDGE = "judge"  # the routing name of the local vision judge (any stage's "<stage>.judge" job)
# The order capabilities are listed in (GET /api/gpus can_run) and their plain names for the per-card note.
CAPABILITY_ORDER = ("concept", "turnaround", "mesh", "rig", "material", JUDGE)
CAPABILITY_PLAIN = {"concept": "making pictures", "turnaround": "drawing all sides", "mesh": "building 3D models",
                    "rig": "rigging", "material": "making materials", JUDGE: "judging pictures"}


def client_output_dir(inst: Any) -> Path | None:
    """The folder a card's client reads SkinToken's rigged GLB from: the instance's own output_dir, else the engine's
    (the folder the app starts ComfyUI with). Without it the rig step cannot place the file, and the rig fails."""
    if inst.output_dir is not None:
        return inst.output_dir
    return inst.engine.output_dir if inst.engine is not None else None


def instance_for(stage: str, category: str, settings: Settings | None = None) -> str:
    """Which instance runs `stage` (Settings.stage_instances, or material_stage_instances for the material category)."""
    settings = settings or get_settings()
    table = settings.material_stage_instances if category == "material" else settings.stage_instances
    return table[stage]


def preferred_instance(stage: str, category: str, settings: Settings | None = None) -> str:
    """The instance a stage (or "judge") runs on when every card is on."""
    settings = settings or get_settings()
    if stage == JUDGE:
        return settings.judge_instance
    return instance_for(stage, category, settings)


def capability_for(stage: str, category: str) -> str:
    """The capability a card needs to run `stage`: the stage itself, "material" for every step of the material
    category, "judge" for the local judge."""
    if stage == JUDGE:
        return JUDGE
    if category == "material":
        return "material"
    return stage


def capabilities(instance: str, settings: Settings | None = None) -> list[str]:
    """What a ComfyUI instance can run (Settings.instance_capabilities). An instance missing from that table can run
    what the stage tables and judge_instance give it. The host is not a card and has none."""
    settings = settings or get_settings()
    if instance == HOST or instance not in settings.instances:
        return []
    caps = settings.instance_capabilities.get(instance)
    if caps is None:
        derived = {s for s, i in settings.stage_instances.items() if i == instance}
        if any(i == instance for i in settings.material_stage_instances.values()):
            derived.add("material")
        if settings.judge_instance == instance:
            derived.add(JUDGE)
        caps = list(derived)
    known = [c for c in CAPABILITY_ORDER if c in caps]
    return known + sorted(set(caps) - set(CAPABILITY_ORDER))


# "What this card may do" (Advanced, per card): the four kinds of work the person can allow or forbid, and the
# capabilities each covers. Stored as prefs.json allowed_kinds {instance: [kind, ...]}; every kind is allowed by default.
KIND_GROUPS: dict[str, tuple[str, ...]] = {
    "pictures": ("concept", "turnaround", "material"),
    "model": ("mesh",),
    "rigging": ("rig",),
    "review": (JUDGE,),
}
KIND_PLAIN = {"pictures": "pictures", "model": "3D models", "rigging": "rigging", "review": "reviews"}


def kind_group(capability: str) -> str | None:
    """The allowed-kinds group a capability belongs to (concept -> pictures), or None for one outside them."""
    for group, caps in KIND_GROUPS.items():
        if capability in caps:
            return group
    return None


def kind_allowed(instance: str, capability: str, allowed_kinds: dict[str, Any] | None) -> bool:
    """Whether the person allows `instance` to do work needing `capability`. No table, or no entry for the
    instance, means everything is allowed."""
    if not allowed_kinds or instance not in allowed_kinds:
        return True
    group = kind_group(capability)
    return group is None or group in set(allowed_kinds[instance])


def possible_kinds(instance: str, settings: Settings | None = None) -> list[str]:
    """The kinds the config lets this card do at all (some capability of the group is in instance_capabilities)."""
    caps = set(capabilities(instance, settings))
    return [g for g, members in KIND_GROUPS.items() if caps & set(members)]


def effective_capabilities(instance: str, settings: Settings | None = None, allowed_kinds: dict[str, Any] | None = None) -> list[str]:
    """instance_capabilities intersected with the kinds the person allows on this card."""
    return [c for c in capabilities(instance, settings) if kind_allowed(instance, c, allowed_kinds)]


def route(stage: str, category: str, settings: Settings | None = None, disabled: Any = (),
          allowed_kinds: dict[str, Any] | None = None, default: str | None = None,
          params: dict[str, Any] | None = None, load: dict[str, tuple[int, int] | None] | None = None,
          pin: str | None = None) -> str | None:
    """Where a job for `stage` (or "judge") goes while the cards in `disabled` are turned off and each card may do
    only its `allowed_kinds`: the preferred instance unless it is off or not allowed that kind of work, else the
    first card that is on, allowed, and can run it (instance_capabilities), else None (nothing can take it now).
    Host stages always run on the host, and so does a rig step that will skip rigging (rig.rig_skips, from `params`):
    it needs no card. `default`: the person's default card, tried first for every step it can run.
    `load`: per card, (work other senders hold in its engine, this app's own unfinished jobs on it), or None when
    unknown. When the chosen card holds other senders' work and another card that could run the step has strictly
    less in all, the step goes to that card (spread_by_load). Unknown readings and ties keep the choice.
    `pin`: the card that made the version whose seed this job repeats (pipeline.seed_pin). When that card is on, allowed
    and capable it wins over the default card and the load spread, whatever other work it holds; otherwise the usual
    choice is made (the caller says in plain words that another card gives another result from the same seed).
    """
    from .stages.rig import rig_skips  # late: the stage module loads the graph and image code

    settings = settings or get_settings()
    preferred = preferred_instance(stage, category, settings)
    if preferred == HOST or (stage == "rig" and rig_skips(category, params)):
        return HOST
    off = set(disabled or ())
    need = capability_for(stage, category)

    def can(name: str) -> bool:
        return name not in off and kind_allowed(name, need, allowed_kinds) and need in capabilities(name, settings)

    if pin and pin in settings.instances and can(pin):
        return pin
    chosen: str | None = None
    if default and default in settings.instances and can(default):
        chosen = default
    elif preferred in settings.instances and can(preferred):
        chosen = preferred
    else:
        chosen = next((n for n in settings.instances if n != preferred and can(n)), None)
    if chosen is not None and load and stage != "mesh":
        chosen = spread_by_load(chosen, [n for n in settings.instances if can(n)], load)
    return chosen


def version_card(db: Any, v: Any, settings: Settings | None = None) -> str | None:
    """The one card a finished version was made on, or None when it is not known to be exactly one. Read from
    metrics.cards (every card its step drew on); a version older than that record falls back to the finished job's
    Job.result.cards, counting only the cards the job itself ran on (role own) and none when a second card was lent
    or drawn on. Only a configured card counts (not the host)."""
    settings = settings or get_settings()
    cards = (v.metrics or {}).get("cards")
    if isinstance(cards, list) and cards:
        names = {c.get("instance") for c in cards if isinstance(c, dict)}
        names.discard(None)
        one = next(iter(names)) if len(names) == 1 else None
        return one if one in settings.instances else None
    job = db.get(Job, v.job_id) if getattr(v, "job_id", None) else None
    res = job.result if job is not None and isinstance(job.result, dict) else {}
    entries = [c for c in res.get(cardlog.CARDS) or [] if isinstance(c, dict) and c.get("role") in (cardlog.OWN, cardlog.LENT, cardlog.DREW)]
    names = {c.get("card") for c in entries}
    if len(names) != 1 or any(c.get("role") != cardlog.OWN for c in entries) or res.get(cardlog.LENT_KEY):
        return None
    one = next(iter(names))
    return one if one in settings.instances else None


_SEED_KEYS = ("seed", "first_seed")


def _same_input(a: Any, b: Any) -> bool:
    """Whether two versions of one step were built from the same input, so the same seed can repeat the result: the
    same parent version, and with no parent at all the same settings apart from the seed."""
    if a.parent_version_id != b.parent_version_id:
        return False
    if a.parent_version_id is not None:
        return True
    strip = lambda p: {k: x for k, x in (p or {}).items() if k not in _SEED_KEYS}  # noqa: E731
    return strip(redo.used(a)) == strip(redo.used(b))


def seed_pin(db: Any, v: Any, settings: Settings | None = None) -> str | None:
    """The card a job for `v` goes back to because it repeats a seed: the card that made the version being repeated.
    The version being repeated is `v`'s parent when that is a finished version of the same step with the same seed
    (redo, adjust and refine of it); otherwise, with no such parent, the latest finished version of the same asset and
    step with the same seed and the same input (same parent version; no parent: same settings). None for a new seed, a version never made on one known card, or a step with no seed."""
    seed = redo.used(v).get("seed")
    if seed is None:
        return None
    parent = db.get(Version, v.parent_version_id) if getattr(v, "parent_version_id", None) else None
    if parent is not None and parent.stage == v.stage:
        source = parent if parent.status == "done" and redo.used(parent).get("seed") == seed else None
    else:
        rows = db.scalars(select(Version).where(Version.asset_id == v.asset_id, Version.stage == v.stage,
                                                Version.id != v.id, Version.status == "done")
                          .order_by(Version.created_at.desc())).all()
        source = next((r for r in rows if redo.used(r).get("seed") == seed and _same_input(r, v)), None)
    return version_card(db, source, settings) if source is not None else None


def card_pinned(job: Any) -> bool:
    """A queued job a same-seed repeat sent back to the card that made the version (payload `card_pin`): sharing and the
    default card leave it where it is. A card turned off still hands its queued jobs on."""
    try:
        return bool((job.payload or {}).get("card_pin")) and (job.payload or {}).get("card_pin") == job.instance
    except Exception:  # noqa: BLE001
        return False


def spread_by_load(chosen: str, candidates: list[str], load: dict[str, tuple[int, int] | None]) -> str:
    """`chosen`, unless its engine holds work another sender put there and another candidate has strictly less waiting
    work in all (that work running and pending, plus this app's unfinished jobs placed there); then the candidate with
    the least (the first listed on a tie). No reading for a card, or no other work on `chosen`: unchanged. The mesh
    step never comes here: it stays on the card the stage table names."""
    mine = load.get(chosen)
    if mine is None or mine[0] <= 0:
        return chosen
    best, best_total = chosen, mine[0] + mine[1]
    for n in candidates:
        got = load.get(n)
        if n == chosen or got is None:
            continue
        if got[0] + got[1] < best_total:
            best, best_total = n, got[0] + got[1]
    return best


# Soonest finish (JobQueue.soonest): a new job goes to the card that should finish it first, counting what each card
# still has to do (its running job's time left, its queued jobs, other senders' prompts) plus this job's own time on
# that card, from that card's history (the cards are not equally fast). The person's default card, or the step's usual
# one, keeps the job unless another card beats it by this much, so a small difference in estimates moves nothing.
SOONER_MARGIN_SECONDS = 60.0
SOONER_MARGIN_SHARE = 0.15
FOREIGN_PROMPT_SECONDS = 120.0  # a guess for one prompt another sender put on a card: its length is not known
LENT_LEFT_SECONDS = 90.0        # a card lent or held for another job's pictures: about this long until it is back
UNKNOWN_JOB_SECONDS = 120.0     # a job kind with no history and no stated estimate


def able_cards(stage: str, category: str, settings: Settings, disabled: Any = (),
               allowed_kinds: dict[str, Any] | None = None) -> list[str]:
    """The cards that may run `stage` now, in the order the config lists them: on, allowed that kind of work by the
    person, and capable (the same test route() makes). Empty for host steps."""
    if preferred_instance(stage, category, settings) == HOST:
        return []
    off = set(disabled or ())
    need = capability_for(stage, category)
    return [n for n in settings.instances
            if n not in off and kind_allowed(n, need, allowed_kinds) and need in capabilities(n, settings)]


def configured_card_can(capability: str, settings: Settings | None = None) -> bool:
    """Whether any configured graphics card can run `capability` (instance_capabilities), whether it is on or off."""
    settings = settings or get_settings()
    return any(capability in capabilities(n, settings) for n in settings.instances)


def kind_capability(kind: str) -> tuple[str, str]:
    """(routing stage, capability) of an existing job's kind ("<stage>.<op>" or "material.<stage>.<op>")."""
    stage, op, is_material = parse_kind(kind)
    category = "material" if is_material else ""
    rstage = JUDGE if op == "judge" else stage
    return rstage, capability_for(rstage, category)


def route_kind(kind: str, settings: Settings | None = None, disabled: Any = (),
               allowed_kinds: dict[str, Any] | None = None, default: str | None = None) -> str | None:
    """route() for an existing job, from its kind."""
    stage, op, is_material = parse_kind(kind)
    return route(JUDGE if op == "judge" else stage, "material" if is_material else "", settings, disabled, allowed_kinds,
                 default)


def gpu_name(instance: str, settings: Settings | None = None) -> str:
    """The card's name for messages ("RTX 3080"), from the instance's gpu in the config."""
    settings = settings or get_settings()
    inst = settings.instances.get(instance)
    return (inst.gpu if inst is not None and inst.gpu else "") or f"graphics card {instance}"


def waiting_message(instance: str, settings: Settings | None = None) -> str:
    return f"Waiting for {gpu_name(instance, settings)} to be turned back on"


def not_allowed_message(capability: str) -> str:
    group = kind_group(capability)
    return f"Waiting for a graphics card that is allowed to do {KIND_PLAIN.get(group or '', capability)}"


def shared_message(source: str, target: str, settings: Settings | None = None) -> str:
    return f"Moved to {gpu_name(target, settings)} while {gpu_name(source, settings)} is busy"


def default_moved_message(target: str, settings: Settings | None = None) -> str:
    return f"Moved to {gpu_name(target, settings)}, the default card"


def moved_message(source: str, target: str, settings: Settings | None = None) -> str:
    return f"Moved to {gpu_name(target, settings)} while {gpu_name(source, settings)} is off"


def ram_message(free: float, needed: float) -> str:
    return f"{WAIT_PREFIX}free memory on this computer: {free:.1f} GB free, {needed:g} GB needed"


def starting_message(instance: str, settings: Settings | None = None) -> str:
    return f"{STARTING_PREFIX}{gpu_name(instance, settings)} (about a minute)"


def start_failed_message(instance: str, reason: str, settings: Settings | None = None) -> str:
    return (f"{START_FAILED_PREFIX}{gpu_name(instance, settings)}: {reason}. It will try again when you press Try again "
            f"or turn the card off and on.")


def start_moved_message(source: str, target: str, settings: Settings | None = None) -> str:
    return f"Moved to {gpu_name(target, settings)}: could not start the graphics engine on {gpu_name(source, settings)}"


# The sentence for an engine the backend did not start: it is never stopped by the app.
OWNER_NOTE = "Started outside the app; the app leaves it running."


def kind_notes(instance: str, settings: Settings | None = None) -> dict[str, str]:
    """For each kind this card's config cannot do, a plain sentence naming where it runs, such as
    {"rigging": "Rigging only runs on the RTX 3080's instance."}"""
    settings = settings or get_settings()
    mine = set(possible_kinds(instance, settings))
    out = {}
    for group in KIND_GROUPS:
        if group in mine:
            continue
        where = [gpu_name(n, settings) for n in settings.instances if n != instance and group in possible_kinds(n, settings)]
        plain = KIND_PLAIN[group]
        if where:
            verb = "runs" if group == "rigging" else "run"
            out[group] = f"{plain[0].upper()}{plain[1:]} only {verb} on the {' or the '.join(where)}'s instance."
        else:
            out[group] = f"No graphics card here can do {plain}."
    return out


def gpu_note(instance: str, settings: Settings | None = None) -> str:
    """A plain sentence on what only this card can do, such as "Rigging only runs on this card." """
    settings = settings or get_settings()
    others = [n for n in settings.instances if n != instance]
    other_caps: set[str] = set()
    for n in others:
        other_caps.update(capabilities(n, settings))
    only = [c for c in capabilities(instance, settings) if c not in other_caps]
    if not others:
        return "This is the only graphics card, so turning it off pauses every picture and 3D step."
    if not only:
        return ("The other card can take over everything this card does." if len(others) == 1
                else "The other cards can take over everything this card does.")
    words = [CAPABILITY_PLAIN.get(c, c) for c in only]
    text = words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]
    return f"{text[0].upper()}{text[1:]} only {'runs' if len(only) == 1 else 'run'} on this card."


def check_stage_instances(settings: Settings) -> None:
    """Every stage maps to a configured instance (or the host), for both tables and the judge. Raises ValueError."""
    known = set(settings.instances) | {HOST}
    for label, table in (("stage_instances", settings.stage_instances), ("material_stage_instances", settings.material_stage_instances)):
        missing = [s for s in STAGE_ORDER if s not in table]
        if missing:
            raise ValueError(f"config {label} has no instance for stage(s) {missing}")
        bad = {s: i for s, i in table.items() if i not in known}
        if bad:
            raise ValueError(f"config {label} names unknown instance(s) {bad}; known: {sorted(known)}")
    if settings.judge_instance not in settings.instances:
        raise ValueError(f"config judge_instance {settings.judge_instance!r} is not a ComfyUI instance; known: {sorted(settings.instances)}")


def job_kind(stage: str, op: str, category: str) -> str:
    if category == "material":
        return f"material.{stage}.{op}"
    return f"{stage}.{op}"


def parse_kind(kind: str) -> tuple[str, str, bool]:
    """-> (stage, op, is_material)"""
    parts = kind.split(".")
    if parts[0] == "material" and len(parts) == 3:
        return parts[1], parts[2], True
    if len(parts) == 2:
        return parts[0], parts[1], False
    raise ValueError(f"bad job kind {kind!r}")


ENGINE_RETRY_KEY = "engine_retries"  # in the job payload: times the job went back to queued after an engine crash
MAX_ENGINE_RETRIES = 1
ENGINE_RETRY_MESSAGE = "The graphics engine stopped; starting it again and retrying once"


def _connection_classes() -> tuple[type[BaseException], ...]:
    import httpx

    return (httpx.NetworkError, httpx.RemoteProtocolError, httpx.TimeoutException, ConnectionError)


def is_engine_lost(err: BaseException) -> bool:
    """Whether a job failed because its ComfyUI went away (connection refused or reset, the instance stopped
    answering), looking through the exception's causes. A workflow error ComfyUI reported (ComfyError, including its
    own "timed out after" job time limit) is not, and neither is anything else."""
    from .comfy import ComfyError

    classes = _connection_classes()
    seen: set[int] = set()
    e: BaseException | None = err
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, ComfyError):
            return False
        if isinstance(e, classes):
            return True
        e = e.__cause__ or e.__context__
    return False


def stalled_message(instance: str, step: str, limit: float | None, settings: Settings | None = None) -> str:
    """The plain message for a step whose ComfyUI work made no result within its time limit. The app never restarts
    ComfyUI itself: the person restarts the card's ComfyUI and runs the step again."""
    if limit is None:
        wait_text = "in the time allowed"
    elif limit < 120:
        wait_text = f"within {int(limit)} seconds"
    else:
        wait_text = f"within {int(-(-limit // 60))} minutes"
    return (f"{gpu_name(instance, settings)} did not finish {step} {wait_text}. Its graphics engine may be hung. "
            "The app has not restarted it. Restart ComfyUI for that card, then run this step again.")


def engine_lost_message(instance: str, settings: Settings | None = None) -> str:
    inst = (settings or get_settings()).instances.get(instance)
    if inst is not None and inst.engine is None and inst.start_script is None:
        return (f"The graphics engine on {gpu_name(instance, settings)} stopped answering, and the app does not know where "
                "ComfyUI is, so it cannot start it again. Press Find or use my ComfyUI on the System page, then run "
                "the step again.")
    return (f"The graphics engine on {gpu_name(instance, settings)} stopped twice while working on this step. Check that "
            f"it starts (the System page shows it), then run the step again.")


def free_ram_gb() -> float:
    return psutil.virtual_memory().available / GB


# The random seeds a Resume carries from the stopped run: the step's own, and the face detail pass's sharpening redraw
# and close-up (stages/face_detail.py picked_seed), so a resumed clean-up draws the same pictures.
RESUME_SEEDS = ("seed", "face_seed", "face_closeup_seed", "face_closeup_seed_2", "bald_seed")


class JobCancelled(Exception):
    pass


# Lending a card (JobQueue.lend). The memory a card must have for drawing: what its engine could use if it unloaded
# its own models (free memory plus what its own models hold), so a card that still holds the drawing model from the
# last step counts as having room. The 10 GB card had 8.8 GB free at start in the test (the desktop and drivers hold
# the rest); the drawing model runs on it by loading in parts. Not measured below that: a guess with margin.
LEND_MIN_ROOM_GB = 7.0
# How often the queue reads each card's own ComfyUI queue for work other senders put there, and how old a reading may
# be before it counts as unknown (place() then makes the choice it made before).
LOAD_POLL_SECONDS = 5.0
LOAD_STALE_SECONDS = 15.0
STEP2_PREFIX = "turnaround."  # step 2's jobs, which borrow a card for their whole run
# A card short of memory whose engine is idle is asked to let go of its models, then measured again (lend). On
# ComfyUI 0.45 with DynamicVRAM the models an idle engine keeps loaded are not in its torch_vram figures, so
# engine_room_gb() cannot count them as room (live check 2026-11-13: an idle 3060 holding the drawing model read 3.1
# GB). Seconds to wait after /free before measuring again.
LEND_FREE_SETTLE_SECONDS = 2.0
# A host step that draws on a card (the clean-up's sharpening, face close-ups, finish passes) waits for one of the cards
# it may use to be free, then holds it (JobQueue.wait_for_card). Its work is short, so a waiting host step gets the
# next card that frees up ahead of the card's own queue. After this long it draws on its first card anyway, as before,
# so a clean-up never stalls behind a long run of builds.
HOST_CARD_WAIT_SECONDS = 900.0
CARD_WAIT_TICK_SECONDS = 5.0  # how often a waiting step's progress line is refreshed and a Stop is noticed


@dataclass
class CardWaiter:
    """A running job waiting for one of `cards` to be free (JobQueue.wait_for_card); resolved with the Lease."""
    job_id: str
    borrower: str
    kind: str
    step: str
    cards: list[str]
    future: "asyncio.Future[Lease]"


def engine_room_gb(summary: dict[str, Any] | None) -> float | None:
    """GB the engine could use on its card: free memory plus the memory its own models hold (torch_vram_total minus
    torch_vram_free). None when the answer has no device figures."""
    devs = (summary or {}).get("devices") or []
    if not devs:
        return None
    d = devs[0] or {}
    free, ttotal, tfree = d.get("vram_free"), d.get("torch_vram_total"), d.get("torch_vram_free")
    if not isinstance(free, (int, float)):
        return None
    held = (ttotal - tfree) if isinstance(ttotal, (int, float)) and isinstance(tfree, (int, float)) else 0
    return (free + max(0, held)) / GB


# A card with less free memory than this, after a 3D build, is freed before the next one (free_before_build). A guess
# with margin: the build's own models take most of a 10 to 12 GB card, so a card under 2 GB free has no room to draw.
NEARLY_FULL_FREE_GB = 2.0


async def free_before_build(client: Any, kind: str, previous: str | None) -> bool:
    """Unload the models an earlier step left loaded on a card before a 3D model build (mesh.*) starts on it. A build
    moved here from a busy card can start while the card still holds the models of the step before, which leaves too
    little memory for the build. A 3D build after another 3D build on the same card is freed only when the card is
    nearly full (under NEARLY_FULL_FREE_GB free), because its own models are the ones still loaded and reloading them
    would only slow back-to-back builds. Only when the engine has no prompt running or waiting, so another sender's
    work is never disturbed.
    Returns whether the engine was asked to let go (False for other kinds, a previous 3D build on a card with room, a
    busy engine or an unreachable one)."""
    if parse_kind(kind)[0] != "mesh":
        return False
    after_build = previous is not None and parse_kind(previous)[0] == "mesh"
    try:
        q = await client.queue_state()
    except Exception:  # noqa: BLE001  (no answer: leave the card as it is)
        return False
    if q is None or q.get("queue_running") or q.get("queue_pending"):
        return False
    if after_build and not await _nearly_full(client):
        return False
    return bool(await client.free())


async def _nearly_full(client: Any) -> bool:
    """Whether the card has under NEARLY_FULL_FREE_GB of memory free now (False when the card cannot say)."""
    try:
        summary = await client.vram_summary()
    except Exception:  # noqa: BLE001  (no figures: the card is treated as having room)
        return False
    devs = (summary or {}).get("devices") or []
    free = (devs[0] or {}).get("vram_free") if devs else None
    return isinstance(free, (int, float)) and free / GB < NEARLY_FULL_FREE_GB


@dataclass
class Lease:
    """A card lent to a running job (JobQueue.lend). `revoked` is set when the person turns the card off or forbids
    the work on it: the job stops using it and draws the rest on its own card."""
    instance: str
    job_id: str
    client: ComfyClient
    gpu: str
    _give_back: Callable[["Lease"], None]
    revoked: bool = False
    revoked_reason: str = ""
    ended: bool = False
    # What the queue did to lend it, in plain words ("" when nothing special), e.g. the engine let go of its models.
    note: str = ""
    granted_at: float = 0.0  # time.monotonic() when it was lent; the borrowing job records how long it kept it
    kind: str = ""  # the kind of work the card was lent for (the record's kind)
    step: str = ""  # the step of the job that asked ("face redraw", "turnaround side"), for the record
    claimed: bool = False  # held for the job's first close-up, not lent: recorded as drawn, not as a second card
    started: str = ""  # the wall-clock start, for the record
    borrower: str = ""  # the card (or the host) whose job holds the lease

    async def end(self, interrupt: bool = False) -> None:
        """Hand the card back. interrupt: withdraw this job's own prompts from the card first (the job was stopped), so
        the next job on the card does not wait behind them. Never another job's prompt. Safe to call twice."""
        if self.ended:
            return
        if interrupt:
            mine = [(c, p) for c, p in (JOB_PROMPTS.get() or []) if c is self.client]
            try:
                await asyncio.wait_for(withdraw_job_prompts(mine), timeout=6.0)
            except BaseException:  # noqa: BLE001  (never keep the card because the withdrawal failed)
                pass
        self.give_back()

    def give_back(self) -> None:
        if not self.ended:
            self.ended = True
            self._give_back(self)


def kill_process(proc: subprocess.Popen) -> None:
    """End the process and the processes it started (a finder or the CoACD child may start its own)."""
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception as e:  # noqa: BLE001
            log.debug("could not end the process tree: %s", e)
    try:
        proc.kill()
    except Exception as e:  # noqa: BLE001
        log.debug("could not kill child process: %s", e)


@dataclass
class JobContext:
    job_id: str
    instance: str
    payload: dict[str, Any]
    settings: Settings
    clients: dict[str, ComfyClient]
    _progress_cb: Callable[[float, str], None]
    processes: list[subprocess.Popen] = field(default_factory=list)
    cancelled: bool = False
    # Set when the card this job runs on is turned off: the job goes back to queued on `reroute_to` (or stays parked
    # on this instance when it is None) with `reroute_message`, instead of ending cancelled.
    rerouted: bool = False
    reroute_to: str | None = None
    reroute_message: str = ""
    # Borrow a second card for part of this job (JobQueue.lend): awaited with nothing, or with kind= (the work the
    # card must be allowed, default this job's kind), avoid= (a card not to lend, the one the job already draws on)
    # and only= (that card and no other); returns (Lease or None, the plain reason when None). None: this job cannot
    # borrow (tests).
    borrow: Callable[..., Awaitable[tuple["Lease | None", str]]] | None = None
    # Wait for one of several cards to be free and hold it (JobQueue.wait_for_card): awaited with kind=, cards= (in
    # order of preference), step=, timeout= and on_tick= (called with the seconds waited); returns (Lease or None, why).
    # None: this job cannot wait for a card (tests).
    wait_card: Callable[..., Awaitable[tuple["Lease | None", str]]] | None = None
    # Borrow a second card for work beside the job (vgac/warm.py), which gives the lease back itself.
    borrow_apart: Callable[[], Awaitable[tuple["Lease | None", str]]] | None = None
    # The prompts this job has sent to the cards, (client, prompt_id): a stop withdraws these (comfy.withdraw_job_prompts).
    prompts: list[tuple[ComfyClient, str]] = field(default_factory=list)

    @property
    def client(self) -> ComfyClient | None:
        return self.clients.get(self.instance)

    def progress(self, fraction: float | None = None, message: str | None = None) -> None:
        self._progress_cb(fraction if fraction is not None else -1.0, message or "")

    def register_process(self, proc: subprocess.Popen) -> None:
        self.processes.append(proc)
        if self.cancelled or self.rerouted:   # the Stop came before the process was registered: nothing else will kill it
            kill_process(proc)

    def check_cancelled(self) -> None:
        if self.cancelled or self.rerouted:
            raise JobCancelled()


# Called with (kind, version_id, asset_id) after a job of a step finished without error and was not put back to queued
# (WP-69: a finished rig may queue the suggested worn item). Each hook is run in its own try: a failing hook is logged.
FINISHED_HOOKS: list[Callable[[str, str | None, str | None], None]] = []


def _publish_job(job: Job) -> None:
    bus.publish_threadsafe({"type": "job", "job": job_to_dict(job)})


def _publish_version(version: Version) -> None:
    bus.publish_threadsafe({"type": "version", "version": version_to_dict(version)})


HOST_QUICK = "quick"  # InstanceWorker.lane of the host's second worker, for exports only
HOST_MAIN = "main"    # the host's first worker once a quick one exists: it takes everything except exports


RIG_PASS_LIMIT = 2  # rig jobs that may go ahead of one waiting long job on a card, then the long job goes
# Quick jobs that may go ahead of one waiting long job, in all. A first picture or a picture check takes seconds and a
# rig a minute or two, against several minutes for side views and 8 to 12 for a 3D build, so a few going first cost
# the long job little and save each of them a long wait; the limit keeps a steady stream from holding it back for good.
QUICK_PASS_LIMIT = 6


def is_quick(kind: str) -> bool:
    """A job kind that takes seconds to a couple of minutes on a card: step 1 pictures (made, changed or adjusted),
    the local picture judge, and rigging."""
    stage, op, _ = parse_kind(kind)
    return stage in ("concept", "rig") or op == "judge"


def _card_pick(db: Any, rows: list[Any], passed: dict[str, int]) -> tuple[str | None, str | None]:
    """(job to start, the longer job it goes ahead of or None) among a card's queued jobs `rows` (oldest first, already
    limited to what the card may run). First come, first served, except that a quick job (is_quick: a step 1 picture,
    a picture check, a rig) goes ahead of the long jobs queued before it, unless an earlier job of its own asset is
    still queued or running (it depends on that), at most RIG_PASS_LIMIT rigs and QUICK_PASS_LIMIT quick jobs in all
    ahead of the same waiting job. Quick jobs keep their own order. A running job is never interrupted: the quick job
    starts when the card is next free."""
    if not rows:
        return None, None
    head = rows[0]
    if is_quick(head.kind) or passed.get(head.id, 0) >= QUICK_PASS_LIMIT:
        return head.id, None
    rigs = passed.get(("rig", head.id), 0)
    for r in rows[1:]:
        if not is_quick(r.kind) or (r.kind.startswith("rig.") and rigs >= RIG_PASS_LIMIT):
            continue
        earlier = db.scalar(select(func.count()).select_from(Job).where(
            Job.asset_id == r.asset_id, Job.id != r.id, Job.status.in_(("queued", "running")),
            Job.created_at < r.created_at)) if r.asset_id is not None else 0
        if not earlier:
            return r.id, head.id
    return head.id, None


def _host_next(db: Any, lane: str = "") -> str | None:
    """The host lane's next job. First come, first served, except that an export (about 35 s of work) goes ahead of the
    clean-ups and other long jobs waiting before it (in the realistic test one waited 10 minutes behind a clean-up),
    unless something it depends on is still to do: an export waits (and is skipped) while any other job of the same asset that was
    created before it is queued or running, on any card (its clean-up, its rig). Exports among themselves stay in
    order.

    `lane`: "" one worker takes everything (the rule above). "quick": the host's second worker, exports only, so an
    export does not wait for the clean-up another asset has running (in round 4 one waited 24 minutes behind it).
    "main": the first worker once the quick one exists, everything except exports."""
    rows = db.execute(select(Job.id, Job.kind, Job.asset_id, Job.created_at).where(Job.instance == HOST, Job.status == "queued")
                      .order_by(Job.created_at, Job.id).limit(500)).all()
    if not rows:
        return None
    def blocked(r: Any) -> bool:
        return r.kind.startswith("export.") and r.asset_id is not None and bool(db.scalar(
            select(func.count()).select_from(Job).where(
                Job.asset_id == r.asset_id, Job.id != r.id, Job.status.in_(("queued", "running")),
                Job.created_at < r.created_at, ~Job.kind.startswith("export."))))

    exports = [r for r in rows if r.kind.startswith("export.")]
    if lane != HOST_MAIN:
        for r in exports:
            if not blocked(r):
                return r.id
    if lane == HOST_QUICK:
        return None
    # No export can go: the oldest job that is not a (blocked) export. A blocked export waits for its asset's job.
    # With several clean-up workers a second job of an asset whose job is already running on the host waits for it.
    busy = {a for (a,) in db.execute(select(Job.asset_id).where(Job.instance == HOST, Job.status == "running"))
            if a is not None} if lane == HOST_MAIN else set()
    return next((r.id for r in rows if not r.kind.startswith("export.") and r.asset_id not in busy), None)


@dataclass
class InstanceWorker:
    name: str
    settings: Settings
    clients: dict[str, ComfyClient]
    # The host only: "" takes every host job, HOST_MAIN everything but exports, HOST_QUICK only exports (_host_next).
    lane: str = ""
    paused: bool = False
    # Turned off in the app (Graphics cards): picks no job. Separate from `paused` (POST /api/queue/{i}/pause).
    disabled: bool = False
    current_job_id: str | None = None
    # The kind of the last job this worker started (None before the first): a 3D build after a 3D build keeps its models.
    last_kind: str | None = None
    current_ctx: JobContext | None = None
    # Called with the target instance after a running job was put back to queued because this card was turned off.
    on_rerouted: Callable[[str], None] | None = None
    # Whether the person allows this card the work a job kind needs (Advanced, "What this card may do"). A job of a
    # kind it may not do stays queued here, parked, and the worker passes over it. None: everything is allowed.
    allows: Callable[[str], bool] | None = None
    # Advanced, "Free memory after each step": ComfyClient.free() after every finished job.
    free_after_job: bool = False
    # On-demand start: awaited with the job id before a job runs; False means "not now" (the instance is not up, the
    # job was parked or moved). None: nothing to prepare (the host).
    prepare: Callable[[str], Awaitable[bool]] | None = None
    # True while this card's engine could not be started: the worker picks nothing until Try again.
    blocked: Callable[[], bool] | None = None
    # Sharing (prefs share_when_busy): with nothing queued here, called to take a waiting job from a busy card;
    # returns the job id now on this card, or None.
    share: Callable[[], str | None] | None = None
    # The job this card is lent to (JobQueue.lend): while set the worker picks nothing.
    lent_to: str | None = None
    # Rig jobs started ahead of a waiting long job, by the long job's id (_card_pick), and the pass picked last.
    _passed: dict[Any, int] = field(default_factory=dict)
    _pass_note: tuple[str, str] | None = None
    # Awaited when the worker holds a job because free RAM is under the floor: lets idle engines give back the models
    # they keep cached (JobQueue.release_cached_ram).
    ram_short: Callable[[], Awaitable[None]] | None = None
    # Lending: called with (this card or the host, job id, kind of work, card to avoid) to borrow another card for a
    # running job; and with the job id when the job ends, to hand back anything it still holds.
    lend: Callable[..., Awaitable[tuple["Lease | None", str]]] | None = None
    after_job: Callable[[str], None] | None = None
    # While this card is lent: takes it back when a waiting step needs it (JobQueue.recall_lent).
    recall: Callable[[], None] | None = None
    # Between jobs: hands this card to a step waiting for one (JobQueue.handoff); True when it did.
    handoff: Callable[[], bool] | None = None
    # Waiting for a free card and holding it (JobQueue.wait_for_card), for the jobs this worker runs.
    wait_card: Callable[..., Awaitable[tuple["Lease | None", str]]] | None = None
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    _task: asyncio.Task | None = None
    _job_task: asyncio.Task | None = None
    _loop: asyncio.AbstractEventLoop | None = None

    def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.create_task(self._run(), name=f"vgac-worker-{self.name}")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    def _allowed(self, kind: str) -> bool:
        try:
            return self.allows is None or self.allows(kind)
        except ValueError:
            return True  # a bad kind fails in _execute with its own error

    def _next_queued(self) -> str | None:
        with session_factory()() as db:
            if self.name == HOST:
                return _host_next(db, self.lane)
            rows = db.execute(select(Job.id, Job.kind, Job.asset_id, Job.created_at)
                              .where(Job.instance == self.name, Job.status == "queued")
                              .order_by(Job.created_at, Job.id).limit(500)).all()
            if self.allows is not None:
                rows = [r for r in rows if self._allowed(r.kind)]
            ids = {r.id for r in rows}
            for k in [k for k in self._passed if (k[1] if isinstance(k, tuple) else k) not in ids]:
                del self._passed[k]
            pick, ahead_of = _card_pick(db, rows, self._passed)
            self._pass_note = (pick, ahead_of) if ahead_of else None
            return pick

    async def _run(self) -> None:
        log.info("worker %s started", self.name)
        while True:
            try:
                if self.lent_to is not None and self.recall is not None:
                    self.recall()
                if self.paused or self.disabled or self.lent_to is not None or (self.blocked is not None and self.blocked()):
                    await self._sleep(2.0)
                    continue
                if self.handoff is not None and self.handoff():
                    continue  # lent to a waiting step: the loop above sleeps until it is handed back
                job_id = self._next_queued()
                if job_id is None and self.share is not None:
                    job_id = self.share()
                if job_id is None:
                    await self._sleep(2.0)
                    continue
                free = free_ram_gb()
                if free < self.settings.min_free_ram_gb:
                    log.info("worker %s holding job %s: free RAM %.1f GB < %.1f GB", self.name, job_id, free, self.settings.min_free_ram_gb)
                    self._say_queued(job_id, ram_message(free, self.settings.min_free_ram_gb))
                    if self.ram_short is not None:
                        try:
                            await self.ram_short()
                        except Exception:  # noqa: BLE001
                            log.debug("worker %s: releasing cached RAM failed", self.name, exc_info=True)
                    await self._sleep(5.0)
                    continue
                if self.prepare is not None and not await self.prepare(job_id):
                    await self._sleep(1.0)
                    continue
                self._job_task = asyncio.create_task(self._execute(job_id), name=f"vgac-job-{job_id[:8]}")
                try:
                    await self._job_task
                except asyncio.CancelledError:
                    me = asyncio.current_task()
                    if me is not None and me.cancelling():
                        raise
                finally:
                    self._job_task = None
                me = asyncio.current_task()
                if me is not None and me.cancelling():
                    raise asyncio.CancelledError()  # the stop() cancel arrived while the job was swallowing its own
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("worker %s loop error", self.name)
                await self._sleep(5.0)

    def _say_queued(self, job_id: str, message: str) -> None:
        """Write why a queued job is held, in its message."""
        with session_factory()() as db:
            job = db.get(Job, job_id)
            if job is None or job.status != "queued" or job.message == message:
                return
            job.message = message
            db.commit()
            db.refresh(job)
            _publish_job(job)

    async def _sleep(self, seconds: float) -> None:
        self.wake.clear()
        try:
            await asyncio.wait_for(self.wake.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass

    def cancel_current(self, job_id: str) -> bool:
        """Cancel the running job. Safe to call from a request thread: the task cancel and the ComfyUI
        interrupt are scheduled on the worker's loop."""
        def mark(ctx: JobContext) -> None:
            ctx.cancelled = True

        return self._stop_current(job_id, mark)

    def reroute_current(self, job_id: str, target: str | None, message: str) -> bool:
        """Stop the running job because this card was turned off, and put it back to queued on `target` (None: it
        stays parked here) instead of cancelling it. Same mechanics as cancel_current."""
        def mark(ctx: JobContext) -> None:
            ctx.rerouted = True
            ctx.reroute_to = target
            ctx.reroute_message = message

        return self._stop_current(job_id, mark)

    def _stop_current(self, job_id: str, mark: Callable[[JobContext], None]) -> bool:
        if self.current_job_id != job_id:
            return False
        ctx = self.current_ctx
        if ctx is not None:
            mark(ctx)
            for p in list(ctx.processes):
                kill_process(p)
        task = self._job_task
        # Only this job's own prompts are withdrawn (interrupt only when one of them runs). A card-wide interrupt here
        # would also cut short another client's prompt on the same card.
        sent = list(ctx.prompts) if ctx is not None else []

        def _do() -> None:
            if task is not None and not task.done():
                task.cancel()
            if sent:
                asyncio.ensure_future(withdraw_job_prompts(sent))

        loop = self._loop
        if loop is None or loop.is_closed():
            return False
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            _do()
        else:
            loop.call_soon_threadsafe(_do)
        return True

    async def _execute(self, job_id: str) -> None:
        from . import stages  # late import: stages import this module for JobContext

        Session = session_factory()
        with Session() as db:
            job = db.get(Job, job_id)
            # The job may have moved to another card, or this card been turned off, since the worker picked it.
            if (job is None or job.status != "queued" or job.instance != self.name or self.disabled
                    or self.lent_to is not None or not self._allowed(job.kind)):
                return
            job.status = "running"
            job.started_at = utcnow()
            job.message = "starting"
            cardlog.start_own(job)
            if self._pass_note is not None and self._pass_note[0] == job_id:
                # a quick job started ahead of a longer one that was waiting: count it against that one's limits
                ahead = self._pass_note[1]
                self._passed[ahead] = self._passed.get(ahead, 0) + 1
                if job.kind.startswith("rig."):
                    self._passed[("rig", ahead)] = self._passed.get(("rig", ahead), 0) + 1
                self._pass_note = None
            db.commit()
            kind = job.kind
            payload = job.payload
            version_id = job.version_id
            asset_id = job.asset_id
            _publish_job(job)
            is_judge = parse_kind(kind)[1] == "judge"
            if version_id and not is_judge:
                v = db.get(Version, version_id)
                if v is not None and v.status == "rejected":
                    # Rejected while queued: nothing to build.
                    job.status = "cancelled"
                    job.error = job.message = "cancelled"
                    job.finished_at = utcnow()
                    db.commit()
                    _publish_job(job)
                    return
                if v is not None:
                    v.status = "running"
                    db.commit()
                    _publish_version(v)

        self.current_job_id = job_id
        own_files = model_choices.start_tracking()  # which of the person's own model files this job's graphs end up using
        log.info("worker %s running job %s (%s)", self.name, job_id, kind)
        client = self.clients.get(self.name)
        if client is not None:
            await free_before_build(client, kind, self.last_kind)  # a 3D build after another step starts clean
        self.last_kind = kind
        last: dict[str, Any] = {"fraction": -1.0, "message": "", "at": 0.0}
        # A clean-up's own phases say little about the time (the sharpening is a minute, the projection ten), so its
        # progress follows the clock against the expected time instead: the time left only ever falls.
        timed = await asyncio.to_thread(estimates.job_times, kind, asset_id) if kind.startswith("prep.") else None
        started = time.monotonic()

        def progress(fraction: float, message: str) -> None:
            # A fraction change always goes out; a message-only change (the elapsed-seconds counter) at most every
            # MESSAGE_THROTTLE_SECONDS, so a long job does not commit, log and broadcast once per poll. A message held
            # back is sent by the ticker below, so the last label is never left stale.
            now = time.monotonic()
            if timed is not None:
                expected, stage_expected = timed
                left = estimates.seconds_left(expected, now - started)
                fraction = max(last["fraction"], min(0.97, max(0.0, 1.0 - left / stage_expected)))
            fraction_changed = fraction >= 0 and abs(fraction - last["fraction"]) >= 0.005
            message_changed = bool(message) and message != last["message"]
            if not fraction_changed and (not message_changed or now - last["at"] < MESSAGE_THROTTLE_SECONDS):
                if message_changed:
                    last["pending"] = message
                return
            last.pop("pending", None)
            with Session() as db2:
                j = db2.get(Job, job_id)
                if j is None:
                    return
                if fraction_changed:
                    j.progress = max(0.0, min(1.0, fraction))
                    last["fraction"] = fraction
                if message_changed:
                    j.message = message
                    last["message"] = message
                last["at"] = now
                db2.commit()
                log.log(logging.INFO if fraction_changed else logging.DEBUG, "job %s: %.0f%% %s", job_id[:8], j.progress * 100, j.message)
                _publish_job(j)

        # Every prompt this job sends to a card is recorded here (comfy.JOB_PROMPTS), so a stop can withdraw them.
        prompts: list[tuple[ComfyClient, str]] = []
        JOB_PROMPTS.set(prompts)  # this task's own context: it ends with the job
        ctx = JobContext(job_id=job_id, instance=self.name, payload=payload, settings=self.settings, clients=self.clients,
                         _progress_cb=progress, prompts=prompts)
        JOB_STOPPED.set(lambda: ctx.cancelled or ctx.rerouted)
        if self.lend is not None:
            lend, here, job_kind = self.lend, self.name, kind

            def borrow(kind: str | None = None, avoid: str | None = None,
                       only: str | None = None, step: str = "", claimed: bool = False) -> Awaitable[tuple[Lease | None, str]]:
                return lend(here, job_id, kind or job_kind, avoid, only, step=step, claimed=claimed)

            ctx.borrow = borrow

            def borrow_apart() -> Awaitable[tuple[Lease | None, str]]:
                # For work that runs beside the job and may outlive it (vgac/warm.py): the lease is not the job's, so
                # its end does not hand the card back while the work still draws on it.
                return lend(here, f"warm:{job_id}", "turnaround.run", step="early picture work")

            ctx.borrow_apart = borrow_apart
        if self.wait_card is not None:
            wait_card, here_w = self.wait_card, self.name

            def wait(kind: str, cards: list[str], step: str = "", timeout: float = HOST_CARD_WAIT_SECONDS,
                     on_tick: Callable[[float], None] | None = None) -> Awaitable[tuple[Lease | None, str]]:
                return wait_card(here_w, job_id, kind, cards, step=step, timeout=timeout, on_tick=on_tick)

            ctx.wait_card = wait
        self.current_ctx = ctx

        async def tick() -> None:
            while True:
                await asyncio.sleep(MESSAGE_THROTTLE_SECONDS)
                try:
                    progress(-1.0, last.pop("pending", ""))
                except Exception:  # noqa: BLE001
                    log.debug("job %s: progress tick failed", job_id[:8], exc_info=True)

        ticker = asyncio.create_task(tick(), name=f"vgac-tick-{job_id[:8]}")
        error: str | None = None
        cancelled = False
        requeued = False
        rerouted = False
        engine_retry = False  # the engine went away mid-job: back to queued once, the start-on-demand path restarts it
        try:
            await stages.execute(ctx, kind, payload)
        except JobCancelled:
            if ctx.rerouted and not ctx.cancelled:
                rerouted = True
                error = "rerouted"
            else:
                cancelled = True
                error = "cancelled"
        except asyncio.CancelledError:
            if ctx.cancelled:
                cancelled = True
                error = "cancelled"
            elif ctx.rerouted:
                # The card was turned off in the app: back to queued, on the card that takes over.
                rerouted = True
                error = "rerouted"
            else:
                # Not the user: the server is shutting down. Put the job back so a restart resumes it.
                requeued = True
                error = "re-queued after restart"
        except Exception as e:
            if ctx.rerouted and not ctx.cancelled:
                # Killing its child processes or interrupting ComfyUI made the stage fail first; it still moves.
                rerouted = True
                error = "rerouted"
            elif self.name in self.settings.instances and is_engine_lost(e) and not ctx.cancelled:
                technical = f"{type(e).__name__}: {e}"
                if int(payload.get(ENGINE_RETRY_KEY) or 0) < MAX_ENGINE_RETRIES:
                    engine_retry = True
                    error = ENGINE_RETRY_MESSAGE
                    log.warning("job %s: the graphics engine on %s went away (%s); re-queued once", job_id[:8], self.name,
                                technical)
                else:
                    error = f"{engine_lost_message(self.name, self.settings)}\n{technical}"
                    log.error("job %s failed: the graphics engine on %s went away again (%s)", job_id, self.name, technical)
            else:
                error = f"{type(e).__name__}: {e}" + model_choices.used_message(own_files)  # a bad pick is never a mystery
                log.error("job %s failed: %s\n%s", job_id, e, traceback.format_exc()[-4000:])
        finally:
            ticker.cancel()
            if self.after_job is not None:
                try:
                    self.after_job(job_id)  # any card still lent to this job goes back now
                except Exception:  # noqa: BLE001
                    log.exception("worker %s: handing back the cards lent to job %s", self.name, job_id)
            self.current_job_id = None
            self.current_ctx = None
            target = self.name
            with Session() as db:
                job = db.get(Job, job_id)
                if job is not None:
                    job.finished_at = utcnow()
                    cardlog.end_own(job)
                    if engine_retry:
                        job.status = "queued"
                        job.started_at = None
                        job.finished_at = None
                        job.progress = 0.0
                        job.message = ENGINE_RETRY_MESSAGE
                        job.payload = {**job.payload, ENGINE_RETRY_KEY: int(job.payload.get(ENGINE_RETRY_KEY) or 0) + 1}
                    elif requeued or rerouted:
                        job.status = "queued"
                        job.started_at = None
                        job.finished_at = None
                        job.progress = 0.0
                        job.message = error
                        if rerouted:
                            target = ctx.reroute_to or self.name
                            if target != job.instance:
                                cardlog.add_move(job, job.instance, target, ctx.reroute_message)
                            job.instance = target
                            job.message = ctx.reroute_message
                            log.info("job %s re-queued on %s: %s", job_id[:8], target, job.message)
                    elif error is None:
                        job.status = "done"
                        job.progress = 1.0
                        job.message = "done"
                    elif cancelled:
                        job.status = "cancelled"
                        job.error = error
                        job.message = "cancelled"
                    else:
                        job.status = "error"
                        job.error = error
                        job.message = error.splitlines()[0][:200]
                    db.commit()
                    _publish_job(job)
                    if error is None and not requeued and not rerouted and not is_judge:
                        for hook in FINISHED_HOOKS:
                            try:
                                hook(job.kind, job.version_id, job.asset_id)
                            except Exception:  # noqa: BLE001 - a hook never fails the job that finished
                                log.warning("job hook failed for %s", job.kind, exc_info=True)
                    if job.version_id:
                        v = db.get(Version, job.version_id)
                        if v is not None:
                            if is_judge:
                                if error is not None and not rerouted:
                                    m = v.metrics
                                    m["judge_error"] = error
                                    v.metrics = m
                            elif v.status == "rejected":
                                pass  # the person rejected it while it ran; the files are kept, the verdict stands
                            elif requeued or rerouted or engine_retry:
                                v.status = "queued"
                            elif error is None:
                                v.status = "done"
                            elif cancelled:
                                v.status = "rejected"
                                v.error = STOPPED_ERROR
                                v.selected = False  # a stopped version is not kept
                            else:
                                v.status = "error"
                                v.error = error
                                v.selected = False  # a failed version is not kept
                            db.commit()
                            _publish_version(v)
        if not requeued:
            # The inputs this job copied into ComfyUI's input folder go now (and any left by older runs).
            await asyncio.to_thread(comfy_inputs.sweep_now, self.settings.comfy_input_dir)
        if rerouted and self.on_rerouted is not None:
            try:
                self.on_rerouted(target)
            except Exception:  # noqa: BLE001
                log.exception("worker %s: after re-routing job %s", self.name, job_id)
        if requeued:
            raise asyncio.CancelledError()
        if engine_retry:
            # The next pick asks the engine afresh (prepare -> Supervisor.ensure_running starts it when it is down).
            client = self.clients.get(self.name)
            if client is not None and hasattr(client, "forget_cache"):
                client.forget_cache()
            return
        if self.free_after_job and not rerouted:
            client = self.clients.get(self.name)
            if client is not None:
                log.info("worker %s: freeing the card's memory after job %s", self.name, job_id[:8])
                await client.free()  # never raises; the card may be down


_active: "JobQueue | None" = None


def active_queue() -> "JobQueue | None":
    """The running queue (set by JobQueue.start, cleared by stop), so the API and autopilot share one."""
    return _active


class JobQueue:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.workers: dict[str, InstanceWorker] = {}
        # The host's second worker (exports only), started with the others; None before start(). `extra`: further
        # workers for long host jobs, only with host_cleanup_workers above 1.
        self.quick: InstanceWorker | None = None
        self.extra: list[InstanceWorker] = []
        self.clients: dict[str, ComfyClient] = {}
        # Graphics cards turned off in the app (prefs.json disabled_instances). Never contains the host.
        self.disabled: set[str] = set()
        # Per card, the kinds of work the person allows (prefs.json allowed_kinds; every kind by default).
        self.allowed_kinds: dict[str, set[str]] = {n: set(KIND_GROUPS) for n in self.settings.instances}
        # Per card, free its memory after every finished job (prefs.json free_after_job; off by default).
        self.free_after_job: dict[str, bool] = {n: False for n in self.settings.instances}
        # Per card, start its engine with the picture models kept in memory between graphs (prefs.json
        # keep_models_loaded; on by default). Read when the app starts the engine.
        self.keep_loaded: dict[str, bool] = {n: True for n in self.settings.instances}
        self._ram_released_at = -1e9
        # unload_idle: per card, time.monotonic() since when it has had no work, and the cards already unloaded since
        # their last work.
        self._idle_since: dict[str, float] = {}
        self._unloaded: set[str] = set()
        # Other programs taking card memory (_watch_loop): the rule's state per card, what each engine held at the
        # last sample (no entry: that card cannot be watched now), and the releases under way.
        self._sampler: Any = None
        self._watch_task: asyncio.Task | None = None
        self.watches: dict[str, gpuwatch.CardWatch] = {}
        self._engine_bytes: dict[str, int] = {}
        self._releases: dict[str, asyncio.Task] = {}
        self._engine_pids: dict[str, set[int]] = {}   # the engines as last seen
        self._owed: dict[str, str] = {}   # cards asked for while a job was on them: who, released again when it leaves
        self._buses: dict[str, str] = {}
        # Per card, minutes without work before an engine the app started is shut down (prefs.json; 0 = never).
        self.stop_when_idle_minutes: dict[str, int] = {n: 0 for n in self.settings.instances}
        # The card work goes to first (prefs.json default_instance; None: each step's usual card), and whether an idle
        # card takes waiting work from a busy one (share_when_busy).
        self.default_instance: str | None = None
        self.share_when_busy: bool = False
        self.supervisor: Supervisor | None = None
        # Cards lent to running jobs, by card (lend).
        self.leases: dict[str, Lease] = {}
        # Running jobs waiting for a free card, oldest first (wait_for_card); a card's worker serves them between jobs.
        self.card_waiters: list[CardWaiter] = []
        self._idle_task: asyncio.Task | None = None
        self._locate_task: asyncio.Task | None = None
        # Work other senders hold in each card's engine: card -> (count, time.monotonic() of the reading). A card whose
        # last read failed has no entry.
        self.foreign: dict[str, tuple[int, float]] = {}
        self._load_task: asyncio.Task | None = None

    def _requeue_orphans(self) -> None:
        """Jobs left 'running' by a crashed server go back to queued."""
        with session_factory()() as db:
            for j in db.scalars(select(Job).where(Job.status == "running")).all():
                j.status = "queued"
                j.message = "re-queued after restart"
            for v in db.scalars(select(Version).where(Version.status == "running")).all():
                v.status = "queued"
            db.commit()

    async def start(self) -> None:
        global _active
        try:
            check_stage_instances(self.settings)
        except ValueError as e:
            # Not fatal: jobs for the stages it names fail at submit with "unknown instance", as before.
            log.warning("%s", e)
        bus.bind()
        self._requeue_orphans()
        # Leftover inputs from earlier runs and deleted projects (only the app's own "vgac_" files).
        await asyncio.to_thread(comfy_inputs.sweep_now, self.settings.comfy_input_dir)
        for name, inst in self.settings.instances.items():
            self.clients[name] = ComfyClient(inst.url, name=name, input_dir=self.settings.comfy_input_dir, output_dir=client_output_dir(inst))
        self.supervisor = Supervisor(self.settings, self.clients, on_change=lambda _n: self.publish_gpus())
        self.supervisor.busy = self.card_in_use
        self.supervisor.keep_loaded = lambda n: self.keep_loaded.get(n, True)
        self.supervisor.off = lambda n: n in self.disabled
        # Cards turned off (and kinds of work forbidden) before the restart stay so, applied before any worker can
        # pick a job; queued jobs parked on them move now where another card can take them.
        self._load_prefs()
        # The host runs two jobs at most: the clean-up and the like on its main worker, an export on a second one, so
        # a short job does not wait behind another asset's clean-up. Each still takes the free-memory check first.
        self.quick = InstanceWorker(name=HOST, settings=self.settings, clients=self.clients, lane=HOST_QUICK,
                                    on_rerouted=self._after_reroute, lend=self.lend, after_job=self.end_leases,
                                    wait_card=self.wait_for_card)
        self.extra = [InstanceWorker(name=HOST, settings=self.settings, clients=self.clients, lane=HOST_MAIN,
                                     on_rerouted=self._after_reroute, lend=self.lend, after_job=self.end_leases,
                                     wait_card=self.wait_for_card)
                      for _ in range(max(1, self.settings.host_cleanup_workers) - 1)]
        for name in list(self.settings.instances) + [HOST]:
            gpu = name in self.settings.instances
            self.workers[name] = InstanceWorker(
                name=name, settings=self.settings, clients=self.clients, disabled=name in self.disabled,
                lane=HOST_MAIN if name == HOST else "",
                on_rerouted=self._after_reroute, allows=(lambda kind, n=name: self.kind_allowed_here(n, kind)) if gpu else None,
                free_after_job=self.free_after_job.get(name, False),
                prepare=(lambda job_id, n=name: self._prepare(n, job_id)) if gpu else None,
                blocked=(lambda n=name: self._start_failed(n)) if gpu else None,
                share=(lambda n=name: self.take_shared(n)) if gpu else None,
                recall=(lambda n=name: self.recall_lent(n)) if gpu else None,
                handoff=(lambda n=name: self.handoff(n)) if gpu else None, wait_card=self.wait_for_card,
                lend=self.lend, after_job=self.end_leases, ram_short=self.release_cached_ram)
        if self.disabled or any(k != set(KIND_GROUPS) for k in self.allowed_kinds.values()):
            log.info("graphics cards turned off in the app: %s; allowed kinds: %s", sorted(self.disabled),
                     {n: sorted(k) for n, k in self.allowed_kinds.items()})
        self._rebalance()
        for w in self.workers.values():
            w.start()
        for w in self.host_helpers():
            w.start()
        self._idle_task = asyncio.create_task(self._idle_loop(), name="vgac-engine-idle")
        if any(i.discover is not None for i in self.settings.instances.values()):
            self._locate_task = asyncio.create_task(self._locate_all(), name="vgac-engine-locate")
        self._load_task = asyncio.create_task(self._load_loop(), name="vgac-card-load")
        self._sampler = await asyncio.to_thread(gpuwatch.opener)
        if self._sampler is not None:
            self._watch_task = asyncio.create_task(self._watch_loop(), name="vgac-card-watch")
        _active = self

    async def poll_foreign_once(self) -> None:
        """Read every card's engine queue once, all cards at the same time, each within FOREIGN_READ_SECONDS. A card
        that does not answer in time or at all loses its reading. Reads only; never touches an engine's queue."""
        async def one(name: str) -> None:
            client = self.clients.get(name)
            try:
                if client is None or name in self.disabled:
                    raise LookupError(name)
                self.foreign[name] = (await client.foreign_count(), time.monotonic())
            except Exception:  # noqa: BLE001 - any failure means "unknown", never a stopped job
                self.foreign.pop(name, None)
        await asyncio.gather(*(one(n) for n in list(self.settings.instances)))

    async def _load_loop(self) -> None:
        while True:
            try:
                await self.poll_foreign_once()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                log.debug("card load poll failed", exc_info=True)
            await asyncio.sleep(LOAD_POLL_SECONDS)

    def card_load(self) -> dict[str, tuple[int, int] | None]:
        """Per card: (work other senders hold in its engine, this app's unfinished jobs placed on it), or None when
        no fresh reading of the engine exists."""
        now = time.monotonic()
        out: dict[str, tuple[int, int] | None] = {}
        with session_factory()() as db:
            for name in self.settings.instances:
                got = self.foreign.get(name)
                if got is None or now - got[1] > LOAD_STALE_SECONDS:
                    out[name] = None
                    continue
                own = db.scalar(select(func.count()).select_from(Job).where(
                    Job.instance == name, Job.status.in_(("queued", "running")))) or 0
                out[name] = (got[0], int(own))
        return out

    async def _locate_all(self) -> None:
        """At start: find each card that has `discover` (its ComfyUI may be on another port), read-only."""
        sup = self.supervisor
        if sup is None:
            return
        for name, inst in self.settings.instances.items():
            if inst.discover is None or name in self.disabled:
                continue
            try:
                await sup.locate(name, force=True)
            except Exception:  # noqa: BLE001
                log.exception("graphics card %s: could not look for its engine", name)
        self.publish_gpus()

    async def stop(self) -> None:
        global _active
        if self._locate_task is not None and not self._locate_task.done():
            self._locate_task.cancel()
            try:
                await self._locate_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self._locate_task = None
        if self._load_task is not None:
            self._load_task.cancel()
            try:
                await self._load_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._load_task = None
        self.foreign.clear()
        for task in [t for t in (self._watch_task, *self._releases.values()) if t is not None]:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self._watch_task = None
        self._releases.clear()
        self._engine_bytes.clear()
        if self._idle_task is not None:
            self._idle_task.cancel()
            try:
                await self._idle_task
            except asyncio.CancelledError:
                pass
            self._idle_task = None
        for w in self.workers.values():
            await w.stop()
        for w in self.host_helpers():
            await w.stop()
        if self.supervisor is not None:
            await self.supervisor.close()
        self.workers.clear()
        for c in self.clients.values():
            await c.aclose()
        if _active is self:
            _active = None

    def instances(self) -> list[str]:
        return list(self.settings.instances) + [HOST]

    def place(self, stage: str, category: str, params: dict[str, Any] | None = None,
              pin: str | None = None) -> tuple[str, str | None]:
        """Where a new job for `stage` (or "judge") goes now: (instance, None) from route(), or, when no card that is
        on can run it, (the preferred instance, the waiting message): the job waits there until that card is back.
        `params`: the step's params (a rig step that will skip rigging goes to the host, see route()).
        `pin`: the card a same-seed job goes back to (route()); it is also the answer when it can run the step, with no
        look at the card load."""
        from . import firstrun

        off = self.unavailable() | firstrun.unusable_cards(self.settings, self.supervisor)
        target = route(stage, category, self.settings, off, self.allowed_kinds, self.default_instance, params, pin=pin)
        if target is not None and pin and target == pin:
            return target, None
        if target is not None:
            load: dict[str, tuple[int, int] | None] = {}
            try:
                load = self.card_load()
                spread = route(stage, category, self.settings, off, self.allowed_kinds, self.default_instance, params, load)
            except Exception:  # noqa: BLE001 - a reading problem never stops a job
                log.debug("card load not used", exc_info=True)
                spread = target
            if spread is not None and spread != target and target in self.settings.instances:
                log.info("%s step sent to card %s instead of %s: %s holds other work (%s other, %s of ours), %s has %s and %s",
                         stage, spread, target, target, load[target][0], load[target][1],  # type: ignore[index]
                         spread, load[spread][0], load[spread][1])  # type: ignore[index]
                target = spread
            if target in self.settings.instances and stage != JUDGE:
                try:
                    cards = able_cards(stage, category, self.settings, off, self.allowed_kinds)
                    target = self.soonest(target, cards, stage, category, params)
                except Exception:  # noqa: BLE001 - an estimate problem never stops a job
                    log.debug("soonest-finish choice not used", exc_info=True)
            return target, None
        preferred = preferred_instance(stage, category, self.settings)
        return preferred, self._park_message(preferred, capability_for(stage, category))

    def soonest(self, chosen: str, cards: list[str], stage: str, category: str,
                params: dict[str, Any] | None = None) -> str:
        """The card in `cards` that should finish a new `stage` job first (see SOONER_MARGIN_SECONDS); `chosen` (the
        default card, the step's usual card or the load spread's pick) unless another beats it by the margin. Only
        cards in `cards` are considered, which route()'s own tests produced, so cards that are off or not allowed the
        work are never chosen, and with one card there is nothing to choose."""
        if chosen not in cards or len(cards) < 2:
            return chosen
        # A card whose engine gave no fresh answer may be down: it is not moved to (once any card has been read).
        now = time.monotonic()
        if self.foreign:
            cards = [n for n in cards if n == chosen
                     or (n in self.foreign and now - self.foreign[n][1] <= LOAD_STALE_SECONDS)]
            if len(cards) < 2:
                return chosen
        kind = f"material.{stage}.run" if category == "material" else f"{stage}.run"
        with session_factory()() as db:
            finish = {n: self.backlog_seconds(db, n) + self._run_seconds(db, kind, category or None, n, {}) for n in cards}
        best = min(cards, key=lambda n: (finish[n], n != chosen))
        gain = finish[chosen] - finish[best]
        if best == chosen or gain < max(SOONER_MARGIN_SECONDS, SOONER_MARGIN_SHARE * finish[chosen]):
            return chosen
        log.info("%s step sent to card %s instead of %s: expected to finish in %.0f s there against %.0f s",
                 stage, best, chosen, finish[best], finish[chosen])
        return best

    def _run_seconds(self, db: Any, kind: str, category: str | None, card: str, cache: dict[Any, float]) -> float:
        key = (kind, category, card)
        if key not in cache:
            cache[key] = estimates.card_seconds(db, kind, category, card) or UNKNOWN_JOB_SECONDS
        return cache[key]

    def backlog_seconds(self, db: Any, card: str) -> float:
        """Seconds of work card `card` has before a new job would start there: its running job's time left, its
        queued jobs, a lent or held card's time until it is back, and other senders' prompts on its engine."""
        cache: dict[Any, float] = {}
        cats = {}
        total = 0.0
        rows = db.execute(select(Job.id, Job.kind, Job.status, Job.started_at, Job.asset_id).where(
            Job.instance == card, Job.status.in_(("queued", "running")))).all()
        for r in rows:
            if r.asset_id not in cats:
                a = db.get(Asset, r.asset_id) if r.asset_id else None
                cats[r.asset_id] = a.category if a is not None else None
            expected = self._run_seconds(db, r.kind, cats[r.asset_id], card, cache)
            if r.status == "running" and r.started_at is not None:
                elapsed = max(0.0, (utcnow() - r.started_at).total_seconds())
                total += estimates.seconds_left(expected, elapsed)
            else:
                total += expected
        if card in self.leases:
            total += LENT_LEFT_SECONDS
        got = self.foreign.get(card)
        if got is not None and time.monotonic() - got[1] <= LOAD_STALE_SECONDS:
            total += got[0] * FOREIGN_PROMPT_SECONDS
        return total

    def _park_message(self, instance: str, capability: str) -> str:
        if instance in self.disabled:
            return waiting_message(instance, self.settings)
        if self._start_failed(instance):
            return start_failed_message(instance, self.supervisor.last_error(instance), self.settings)  # type: ignore[union-attr]
        return not_allowed_message(capability)

    def _start_failed(self, instance: str) -> bool:
        return self.supervisor is not None and self.supervisor.state(instance) == "failed"

    def unavailable(self) -> set[str]:
        """Cards no job may be routed to now: turned off, or their engine could not be started."""
        return set(self.disabled) | (self.supervisor.failed() if self.supervisor is not None else set())

    def submit(self, instance: str, kind: str, asset_id: str | None, version_id: str | None, payload: dict[str, Any],
               message: str | None = None) -> Job:
        if instance not in self.instances():
            raise ValueError(f"unknown instance {instance!r}; known: {self.instances()}")
        parse_kind(kind)
        with assetlock.lock, session_factory()() as db:   # the lock a delete takes: no job for an asset that is going
            if not assetlock.asset_exists(db, asset_id):
                from . import guidance  # late: guidance loads the data files
                from .pipeline import Conflict  # late: pipeline imports this module

                raise Conflict(guidance.ASSET_GONE)
            job = Job(instance=instance, kind=kind, asset_id=asset_id, version_id=version_id, status="queued",
                      payload_json=json.dumps(payload or {}), message=message or "")
            cardlog.planned(job)
            db.add(job)
            db.flush()  # the id comes from the column default, so it exists only after the flush
            if version_id:
                v = db.get(Version, version_id)
                if v is not None:
                    v.job_id = job.id
            db.commit()
            db.refresh(job)
        _publish_job(job)
        self.wake(instance)
        try:
            self.note_waits()
        except Exception:  # noqa: BLE001
            log.debug("could not note the waits", exc_info=True)
        return job

    def wake(self, instance: str) -> None:
        w = self.workers.get(instance)
        if w:
            w.wake.set()
        if instance == HOST:
            for h in self.host_helpers():
                h.wake.set()

    def host_helpers(self) -> list[InstanceWorker]:
        """The host's workers besides the main one: the export worker, then any further clean-up workers."""
        return ([self.quick] if self.quick is not None else []) + list(self.extra)

    def note_waits(self) -> None:
        """Say in each waiting job's message what it waits for and for about how long: "Waiting for another
        character's clean-up, about 9 minutes; then about 15 minutes to run". Only jobs that have no message of their
        own (empty, "queued" or an earlier note) are written, and only when the text changes."""
        names = {"prep": "clean-up", "export": "export", "rig": "skeleton step", "mesh": "3D model build",
                 "turnaround": "side-views step", "concept": "concept picture"}
        now = utcnow().replace(tzinfo=None)
        changed: list[Job] = []
        with session_factory()() as db:
            queued = db.scalars(select(Job).where(Job.status == "queued").order_by(Job.created_at, Job.id)).all()
            if not queued:
                return
            cats: dict[str | None, str | None] = {}
            expect_cache: dict[tuple[str, str | None], float] = {}

            def expect(j: Job) -> float:
                if j.asset_id not in cats:
                    a = db.get(Asset, j.asset_id) if j.asset_id else None
                    cats[j.asset_id] = a.category if a is not None else None
                key = (j.kind, cats[j.asset_id])
                if key not in expect_cache:
                    expect_cache[key] = estimates.expected_seconds(db, j.kind, cats[j.asset_id],
                                                                   lent=estimates.second_card_free(self)) or 120.0
                return expect_cache[key]

            ahead: dict[tuple[str, str], tuple[float, Job]] = {}
            for j in queued:
                quick = j.instance == HOST and self.quick is not None and j.kind.startswith("export.")
                lane = (j.instance, HOST_QUICK if quick else (HOST_MAIN if j.instance == HOST else ""))
                w = self.quick if quick else self.workers.get(j.instance)
                cur_id = (w.current_job_id or w.lent_to) if w is not None else None
                if cur_id and lane[1] == HOST_MAIN and any(h.lane == HOST_MAIN and not h.current_job_id for h in self.extra):
                    cur_id = None  # another clean-up worker is free: this job starts at once
                if not cur_id:
                    continue  # nothing runs on this lane: the job is not waiting for another one
                if lane not in ahead:
                    cur = db.get(Job, cur_id)
                    if cur is None:
                        continue
                    since = (cur.started_at or now).replace(tzinfo=None)
                    ahead[lane] = (estimates.seconds_left(expect(cur), max(0.0, (now - since).total_seconds())), cur)
                wait, cur = ahead[lane]
                run = expect(j)
                ahead[lane] = (wait + run, cur)
                if j.message and j.message != "queued" and not j.message.startswith(WAIT_PREFIX):
                    continue
                whose = "this character's" if cur.asset_id == j.asset_id and j.asset_id else "another character's"
                noun = names.get(cur.kind.split(".")[0] if not cur.kind.startswith("material.") else cur.kind.split(".")[1], "step")
                text = (f"{WAIT_PREFIX}{whose} {noun}, {estimates.minutes_text(wait)}; "
                        f"then {estimates.minutes_text(run)} to run")
                if j.message != text:
                    j.message = text
                    changed.append(j)
            if changed:
                db.commit()
                for j in changed:
                    _publish_job(j)

    def cancel(self, job_id: str) -> Job | None:
        with session_factory()() as db:
            job = db.get(Job, job_id)
            if job is None:
                return None
            if job.status == "queued":
                job.status = "cancelled"
                job.error = "cancelled"
                job.message = "cancelled"
                job.finished_at = utcnow()
                if job.version_id and parse_kind(job.kind)[1] != "judge":
                    v = db.get(Version, job.version_id)
                    if v is not None and v.status in ("queued", "running"):
                        v.status = "rejected"
                        v.error = STOPPED_ERROR
                        v.selected = False  # a stopped version is not kept
                        db.commit()
                        _publish_version(v)
                db.commit()
                _publish_job(job)
                return job
            if job.status == "running":
                w = self.workers.get(job.instance)
                if job.instance == HOST:
                    w = next((h for h in self.host_helpers() if h.current_job_id == job.id), w)
                if w is not None:
                    w.cancel_current(job.id)
                job.message = "cancelling"
                db.commit()
                _publish_job(job)
                return job
            return job

    # ---- Stop and Resume (the buttons on every step) ----

    def stop_asset(self, asset_id: str, stage: str | None = None) -> list[str]:
        """Stop every queued or running job of the asset now (only one stage's when `stage` is given). Returns the
        ids of the versions that were stopped; a running one becomes "stopped" a moment later, when its job unwinds."""
        with session_factory()() as db:
            jobs = db.scalars(select(Job).where(Job.asset_id == asset_id, Job.status.in_(("queued", "running")))).all()
            picked: list[tuple[str, str | None]] = []
            for j in jobs:
                v = db.get(Version, j.version_id) if j.version_id else None
                if stage and (v is None or v.stage != stage):
                    continue
                picked.append((j.id, v.id if v is not None and parse_kind(j.kind)[1] != "judge" else None))
        for job_id, _ in picked:
            self.cancel(job_id)
        return [vid for _, vid in picked if vid]

    @staticmethod
    def stopped_versions(db: Any, asset_id: str, stage: str) -> list[Version]:
        """The versions a Resume would bring back: the stopped ones at the end of the stage's list, so a stop that
        was followed by a fresh run is history, not something to resume."""
        vs = db.scalars(select(Version).where(Version.asset_id == asset_id, Version.stage == stage)
                        .order_by(Version.created_at, Version.id)).all()
        out: list[Version] = []
        for v in reversed(vs):
            if not is_stopped(v):
                break
            out.append(v)
        return list(reversed(out))

    def resume_asset(self, asset_id: str, stage: str | None = None) -> list[dict[str, Any]]:
        """Put the stopped versions back in the queue: the same job, the same settings, from the start of the step.
        Returns the versions as dicts. Routed like a new job, so a card turned off since then is respected."""
        from .reference import STAGE_ORDER  # late: reference loads the data files

        resumed: list[dict[str, Any]] = []
        woken: set[str] = set()
        with session_factory()() as db:
            a = db.get(Asset, asset_id)
            if a is None:
                return []
            for s in ([stage] if stage else list(STAGE_ORDER)):
                for v in self.stopped_versions(db, asset_id, s):
                    job = db.get(Job, v.job_id) if v.job_id else None
                    if job is None or job.status != "cancelled" or parse_kind(job.kind)[1] == "judge":
                        continue
                    from . import guidance  # late: guidance loads the data files

                    pin = seed_pin(db, v, self.settings)
                    instance, message = self.place(v.stage, a.category, (job.payload or {}).get("params"), pin=pin)
                    # The same settings includes the random seeds the stopped run had already picked (the step's own,
                    # and the face detail pass's two picture jobs in the clean-up step).
                    payload = dict(job.payload or {})
                    payload.pop("card_pin", None)
                    payload.pop("seed_card_note", None)
                    if pin:
                        payload.update({"card_pin": pin} if instance == pin else {"seed_card_note": guidance.SEED_OTHER_CARD})
                    job.payload = payload
                    for key in RESUME_SEEDS:
                        seed = redo.used(v).get(key)
                        if seed is not None and isinstance(payload.get("params"), dict) and payload["params"].get(key) is None:
                            payload["params"] = {**payload["params"], key: seed}
                            job.payload = payload
                    job.status = "queued"
                    if job.instance != instance:
                        cardlog.add_move(job, job.instance, instance, "back in the queue after a stop")
                    job.instance = instance
                    job.error = None
                    job.message = message or "back in the queue after a stop"
                    job.progress = 0.0
                    job.started_at = None
                    job.finished_at = None
                    v.status = "queued"
                    v.error = None
                    if db.scalar(select(Version.id).where(Version.asset_id == asset_id, Version.stage == v.stage,
                                                          Version.selected == True)) is None:  # noqa: E712
                        v.selected = True  # the step has no kept version: this one is kept again
                    db.commit()
                    _publish_job(job)
                    _publish_version(v)
                    resumed.append(version_to_dict(v))
                    woken.add(instance)
        for instance in woken:
            self.wake(instance)
        return resumed

    def dismiss_stopped(self, asset_id: str, stage: str) -> int:
        """Set the stopped versions of a stage aside: they stay in the history but are no longer offered for Resume."""
        with session_factory()() as db:
            vs = self.stopped_versions(db, asset_id, stage)
            for v in vs:
                v.error = SET_ASIDE_ERROR
                v.selected = False
            db.commit()
            for v in vs:
                _publish_version(v)
            return len(vs)

    def set_paused(self, instance: str, paused: bool) -> None:
        w = self.workers[instance]
        w.paused = paused
        w.wake.set()
        if instance == HOST:
            for h in self.host_helpers():
                h.paused = paused
                h.wake.set()

    # --- graphics cards on and off ------------------------------------------------------------------------------

    def is_enabled(self, instance: str) -> bool:
        return instance not in self.disabled

    def kind_allowed_here(self, instance: str, kind: str) -> bool:
        """Whether a job of `kind` may run on `instance` now, as far as the person's allowed kinds go."""
        return kind_allowed(instance, kind_capability(kind)[1], self.allowed_kinds)

    def _runnable_here(self, instance: str, kind: str) -> bool:
        if instance == HOST or instance not in self.settings.instances:
            return True
        return instance not in self.disabled and not self._start_failed(instance) and self.kind_allowed_here(instance, kind)

    def configure(self, instance: str, enabled: bool | None = None, allowed_kinds: list[str] | set[str] | None = None,
                  free_after_job: bool | None = None, stop_when_idle_minutes: int | None = None,
                  keep_loaded: bool | None = None) -> None:
        """Change a card's settings (PUT /api/gpus/{instance}); fields left None stay. Unticking a kind moves the
        queued jobs of that kind as turning the card off does (a running job of that kind finishes first). Call it
        on the queue's loop. Raises KeyError for an unknown card, ValueError for an unknown kind."""
        if instance not in self.settings.instances:
            raise KeyError(instance)
        if allowed_kinds is not None:
            unknown = set(allowed_kinds) - set(KIND_GROUPS)
            if unknown:
                raise ValueError(f"unknown kind(s) {sorted(unknown)}; kinds: {list(KIND_GROUPS)}")
        if stop_when_idle_minutes is not None and not 0 <= int(stop_when_idle_minutes) <= 24 * 60:
            raise ValueError("stop_when_idle_minutes must be between 0 (never) and 1440 (a day)")
        w = self.workers.get(instance)
        turned_off = enabled is False and instance not in self.disabled
        if enabled is not None:
            if enabled:
                self.disabled.discard(instance)
            else:
                self.disabled.add(instance)
            if w is not None:
                w.disabled = not enabled
            if self.supervisor is not None:
                # Turning the card off and on is one of the two ways to try a failed start again.
                self.supervisor.clear_failed(instance)
                if not enabled:
                    self.supervisor.abort_start(instance)
        if stop_when_idle_minutes is not None:
            self.stop_when_idle_minutes[instance] = int(stop_when_idle_minutes)
            if self.supervisor is not None:
                self.supervisor.touch(instance)  # the countdown starts now
        if allowed_kinds is not None:
            self.allowed_kinds[instance] = set(allowed_kinds)
        if free_after_job is not None:
            self.free_after_job[instance] = bool(free_after_job)
            if w is not None:
                w.free_after_job = bool(free_after_job)
        if keep_loaded is not None:
            self.keep_loaded[instance] = bool(keep_loaded)
        self._save_prefs()
        self._rebalance()
        if turned_off and w is not None and w.current_job_id is not None:
            running = w.current_job_id
            with session_factory()() as db:
                job = db.get(Job, running)
                kind = job.kind if job is not None else None
            try:
                target = route_kind(kind, self.settings, self.unavailable(), self.allowed_kinds,
                                    self.default_instance) if kind else None
            except (KeyError, ValueError):
                target = None
            message = moved_message(instance, target, self.settings) if target else waiting_message(instance, self.settings)
            w.reroute_current(running, target, message)
        lease = self.leases.get(instance)
        if lease is not None and (instance in self.disabled or not self.kind_allowed_here(instance, "turnaround.run")):
            lease.revoked = True
            lease.revoked_reason = (f"{gpu_name(instance, self.settings)} was turned off" if instance in self.disabled
                                    else f"{gpu_name(instance, self.settings)} is no longer allowed to draw pictures")
            log.info("graphics card %s: taken back from job %s (%s)", instance, lease.job_id[:8], lease.revoked_reason)
        if turned_off:
            self._release(instance)
        self.wake(instance)
        if enabled is not None:
            log.info("graphics card %s (%s) turned %s", instance, gpu_name(instance, self.settings), "on" if enabled else "off")
        if allowed_kinds is not None or free_after_job is not None or stop_when_idle_minutes is not None:
            log.info("graphics card %s: allowed kinds %s, free after each job %s, stop when idle after %s min", instance,
                     sorted(self.allowed_kinds[instance]), self.free_after_job[instance],
                     self.stop_when_idle_minutes[instance])
        self.publish_gpus()

    async def release_cached_ram(self) -> None:
        """Free RAM is under the floor and a job waits for it: each engine that is idle (no job, not lent, nothing in
        its own queue) and keeps its models cached for the next draw (keep_loaded) is asked to let them go, at most
        once a minute. So keeping the models never holds back a clean-up or the 3D model step."""
        now = time.monotonic()
        if now - self._ram_released_at < RAM_RELEASE_MIN_SECONDS:
            return
        self._ram_released_at = now
        for name, client in list(self.clients.items()):
            if not self.keep_loaded.get(name, True) or self.card_in_use(name):
                continue
            try:
                q = await client.queue_state()
            except Exception:  # noqa: BLE001
                continue
            if q is None or q.get("queue_running") or q.get("queue_pending"):
                continue
            if await client.free():
                log.info("free RAM is short: the idle engine on %s let go of the models it kept cached", name)

    async def unload_idle(self, now: float | None = None) -> list[str]:
        """Each card that is on and has had no running, lent or queued job for IDLE_UNLOAD_SECONDS has its engine
        unload its models and free its memory, once until it has work again, so other programs can use the card.
        An engine running or holding prompts of another sender is left alone (tried again on the next check), and so
        is one that does not answer. Returns the cards unloaded."""
        now = time.monotonic() if now is None else now
        st = self.status()
        done = []
        cleanup = self._cleanup_waiting()
        for name, client in list(self.clients.items()):
            s = st.get(name, {})
            busy = (self.card_in_use(name) or s.get("current_job_id") or s.get("lent_to")
                    or int(s.get("queued", 0)) > 0
                    or (cleanup and self._keeps_for_cleanup(name))
                    or (self.supervisor is not None and self.supervisor.starting(name)))
            if busy or name in self.disabled:
                self._idle_since.pop(name, None)
                self._unloaded.discard(name)  # a card turned off is freed then (_release)
                continue
            since = self._idle_since.setdefault(name, now)
            if name in self._unloaded or now - since < IDLE_UNLOAD_SECONDS:
                continue
            try:
                q = await client.queue_state()
            except Exception:  # noqa: BLE001  (the engine is down or not started: nothing loaded to free)
                continue
            if not q or q.get("queue_running") or q.get("queue_pending"):
                continue
            # A card given up during a clean-up keeps the models in RAM for its return.
            if await (client.free(keep_ram=True) if cleanup and self.wanted_elsewhere(name) else client.free()):
                self._unloaded.add(name)
                done.append(name)
                log.info("graphics card %s: no work for %d s; its engine unloaded its models", name, now - since)
        return done

    def _cleanup_waiting(self) -> bool:
        """A host job that draws on the cards from time to time is running or queued."""
        with session_factory()() as db:
            return bool(db.scalar(select(func.count()).select_from(Job).where(
                Job.instance == HOST, Job.status.in_(("queued", "running")), Job.kind.startswith("prep."))))

    def _keeps_for_cleanup(self, name: str) -> bool:
        """Keep this card's models through a clean-up: the person wants them kept, the clean-up may draw there, and the
        card is watched, with no other program waiting for it. Never kept when it cannot be watched."""
        return (self.keep_loaded.get(name, True) and self._can_take(name, "turnaround.run")
                and name in self._engine_bytes and not self.wanted_elsewhere(name))

    # --- giving a card to another program ----------------------------------------------------------------------------

    def wanted_elsewhere(self, name: str) -> bool:
        watch = self.watches.get(name)
        return watch is not None and bool(watch.wanted)

    async def _watched_cards(self) -> dict[str, tuple[str, int]]:
        """{card: (PCI slot, engine port)} for the cards that are on and can be told apart."""
        out = {}
        for name, client in list(self.clients.items()):
            port = instances_mod.port_of(getattr(client, "base_url", None) or self.settings.instances[name].url)
            if name in self.disabled or port is None:
                continue
            if name not in self._buses:
                summary = await client.cached_vram_summary(30.0)
                card = cardmem.card_of(self.settings, name, summary, await asyncio.to_thread(cardmem.read))
                if card is None:
                    continue
                self._buses[name] = card.bus_id
            out[name] = (self._buses[name], port)
        return out

    def _sample(self, cards: dict[str, tuple[str, int]]) -> dict[str, tuple[int, list[tuple[int, str, int]]]]:
        """{card: (bytes its engine holds, who has just asked for it)}. Blocking: run in a thread."""
        sampler = self._sampler
        engines = {name: sampler.engine_pids(port) for name, (_, port) in cards.items()}
        memory = sampler.memory()
        out = {}
        for name, (bus, _) in cards.items():
            luid = sampler.luid(bus)
            if luid is None or not engines[name]:
                self.watches.pop(name, None)   # not seen: start afresh when it is
                continue
            self._engine_pids[name] = engines[name]
            usage = memory.get(luid, {})
            asked = self.watches.setdefault(name, gpuwatch.CardWatch()).see(usage, engines[name], sampler.outsider)
            out[name] = (sum(usage.get(p, 0) for p in engines[name]), asked)
        return out

    async def watch_once(self) -> None:
        seen = await asyncio.to_thread(self._sample, await self._watched_cards())
        self._engine_bytes = {name: held for name, (held, _) in seen.items()}
        for name in set(self.watches) - set(seen):
            del self.watches[name]
        for name, (held, asked) in seen.items():
            if not asked:
                self._release_owed(name, held)
                continue
            who = ", ".join(f"{program} (pid {pid}, {grown / GB:.1f} GB more)" for pid, program, grown in asked)
            lease = self.leases.get(name)
            if lease is not None and lease.job_id.startswith("warm:") and not lease.revoked:
                lease.revoked = True
                lease.revoked_reason = f"another program is using {gpu_name(name, self.settings)}"
            log.info("graphics card %s: %s wants the card; releasing its %.1f GB", name, who, held / GB)
            self._start_release(name, who)

    def _start_release(self, name: str, who: str) -> None:
        task = self._releases.get(name)
        if task is not None and not task.done():
            log.info("graphics card %s: asked for again; the release starts over", name)
            task.cancel()
        if self.card_in_use(name):
            self._owed[name] = who   # its job may load the models again before it leaves
        self._releases[name] = asyncio.create_task(self._release_for(name, who), name=f"vgac-release-{name}")

    def _release_owed(self, name: str, held: int) -> None:
        """A job has left a card another program still wants, with models on it again: let them go now."""
        task = self._releases.get(name)
        if name not in self._owed or self.card_in_use(name) or (task is not None and not task.done()):
            return
        who = self._owed.pop(name)
        if self.wanted_elsewhere(name) and held >= gpuwatch.HOLDING_BYTES:
            log.info("graphics card %s: the job left it; releasing its %.1f GB for %s", name, held / GB, who)
            self._start_release(name, who)

    def _engine_gone(self, name: str) -> bool:
        """The engine seen on this card no longer exists. A slow engine is not gone."""
        pids = self._engine_pids.get(name)
        return bool(pids) and not any(psutil.pid_exists(pid) for pid in pids)

    async def _release_for(self, name: str, who: str) -> None:
        """Get the engine's memory off the card for another program: unload its models (the RAM cache stays, so they
        come back fast), then drop the cache too, then stop an engine the app started. ComfyUI acts on the request
        after the graph it is running, before the next one, so nothing is interrupted. An engine too busy to answer
        is asked again for as long as its process exists, and nothing is stopped while it or its memory is unseen.
        Every way out is logged."""
        client = self.clients[name]
        async def running_now() -> tuple[set[str], bool] | None:
            try:
                q = await client.queue_state()
            except Exception:  # noqa: BLE001  (slow or gone: told apart by its process)
                return None
            return {entry[1] for entry in q.get("queue_running") or []}, bool(q.get("queue_pending"))

        t0 = time.monotonic()
        before = await running_now()
        first = before[0] if before else set()   # the graph that has to finish first
        asked = await client.free(keep_ram=True)
        if not asked:
            log.warning("graphics card %s: its engine did not take the request to unload; asking again, for %s", name, who)
        step, idle_since, silent_since = 1, None, None
        while time.monotonic() - t0 < RELEASE_GIVE_UP_SECONDS:
            await asyncio.sleep(gpuwatch.SAMPLE_SECONDS)
            held = self._engine_bytes.get(name)
            if self._engine_gone(name):
                log.info("graphics card %s: its engine is gone, and its memory with it, for %s", name, who)
                return
            if held is not None and held < gpuwatch.HOLDING_BYTES:
                log.info("graphics card %s: released in %.1f s (step %d), %.1f GB still held, for %s", name,
                         time.monotonic() - t0, step, held / GB, who)
                return
            asked = asked or await client.free(keep_ram=True)
            state = await running_now()
            now = time.monotonic()
            if held is None or state is None or not asked:
                idle_since = None
                silent_since = now if silent_since is None else silent_since
                if now - silent_since >= RELEASE_UNANSWERED_SECONDS:
                    log.warning("graphics card %s: gave up freeing it for %s: %s", name, who,
                                "its memory cannot be read" if held is None else "its engine does not answer")
                    return
                continue
            silent_since = None
            running, pending = state
            if before is None and not first:
                first = running   # not seen at the start: the unload is taken after the first graph seen
            if first and running and not running & first:
                log.info("graphics card %s: released between graphs after %.1f s, for %s", name, now - t0, who)
                return
            if running or pending:
                idle_since = None
                continue
            idle_since = now if idle_since is None else idle_since
            if step == 1 and now - idle_since >= RELEASE_ESCALATE_SECONDS:
                log.info("graphics card %s: still holding %.1f GB; dropping its RAM cache too", name, held / GB)
                if await client.free():
                    step = 2
                idle_since = now   # a refused request is repeated after the same wait
            elif step == 2 and now - idle_since >= RELEASE_STOP_SECONDS:
                sup = self.supervisor
                if sup is not None and sup.owned(name) and not self.card_in_use(name):
                    log.warning("graphics card %s: stopping the engine the app started to free the card for %s", name, who)
                    sup.stop(name)
                else:
                    log.warning("graphics card %s: could not free the card for %s; %.1f GB still held", name, who,
                                held / GB)
                return
        log.warning("graphics card %s: gave up waiting to free the card for %s", name, who)

    async def _watch_loop(self) -> None:
        failed = False
        while True:
            await asyncio.sleep(gpuwatch.SAMPLE_SECONDS)
            try:
                await self.watch_once()
                failed = False
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                self._engine_bytes = {}   # blind: idle cards unload after a minute again
                self.watches.clear()
                if not failed:
                    log.exception("watching the graphics cards failed")
                failed = True

    def keep_loaded_info(self, name: str) -> dict[str, Any]:
        """For the card's row: how the "keep the picture models loaded" setting reaches this engine.
        keep_loaded_how: "app" (the app starts it with --cache-ram), "unsupported" (its ComfyUI has no such flag) or
        "none" (the app cannot start this engine). keep_loaded_flag: the flag to put in the launch arguments of an
        engine started outside the app (ComfyUI Desktop). keep_loaded_applied: the running engine has it."""
        inst = self.settings.instances.get(name)
        if inst is None or inst.engine is None:
            return {"keep_loaded_how": "none", "keep_loaded_flag": "", "keep_loaded_applied": None}
        args = instances_mod.cache_ram_args(self.settings, Path(inst.engine.comfy_dir))
        client = self.clients.get(name)
        argv = client.last_argv() if client is not None and hasattr(client, "last_argv") else None
        return {"keep_loaded_how": "app" if args else "unsupported", "keep_loaded_flag": " ".join(args),
                "keep_loaded_applied": (instances_mod.CACHE_RAM_FLAG in argv) if argv is not None else None}

    def _load_prefs(self) -> None:
        p = prefs.load(self.settings)
        self.disabled = {n for n in p["disabled_instances"] if n in self.settings.instances}
        for n, kinds in p["allowed_kinds"].items():
            if n in self.settings.instances:
                self.allowed_kinds[n] = {k for k in kinds if k in KIND_GROUPS}
        for n, flag in p["free_after_job"].items():
            if n in self.settings.instances:
                self.free_after_job[n] = bool(flag)
        for n, flag in p["keep_models_loaded"].items():
            if n in self.settings.instances:
                self.keep_loaded[n] = bool(flag)
        for n, minutes in p["stop_when_idle_minutes"].items():
            if n in self.settings.instances:
                self.stop_when_idle_minutes[n] = int(minutes)
        d = p.get("default_instance")
        self.default_instance = d if d in self.settings.instances else None
        self.share_when_busy = bool(p.get("share_when_busy", False))

    def _save_prefs(self) -> None:
        try:
            prefs.update(self.settings, disabled_instances=sorted(self.disabled),
                         allowed_kinds={n: [k for k in KIND_GROUPS if k in ks] for n, ks in self.allowed_kinds.items()},
                         free_after_job=dict(self.free_after_job), keep_models_loaded=dict(self.keep_loaded),
                         stop_when_idle_minutes=dict(self.stop_when_idle_minutes),
                         default_instance=self.default_instance, share_when_busy=self.share_when_busy)
        except OSError as e:
            log.error("could not save the graphics card settings to %s: %s", prefs.prefs_path(self.settings), e)

    def _rebalance(self) -> None:
        """Every queued job on a card that may not run it now (turned off, or that kind of work not allowed there)
        moves to the card route() gives; the rest stay parked with the waiting message. Parked jobs that can run
        where they are again lose that message. Publishes the changed jobs and wakes the cards concerned."""
        changed: list[Job] = []
        wake: set[str] = set()
        gpus = sorted(self.settings.instances)
        unavailable = self.unavailable()
        with session_factory()() as db:
            rows = db.scalars(select(Job).where(Job.status == "queued", Job.instance.in_(gpus))
                              .order_by(Job.created_at, Job.id)).all()
            for j in rows:
                try:
                    runnable = self._runnable_here(j.instance, j.kind)
                    _, cap = kind_capability(j.kind)
                    target = None if runnable else route_kind(j.kind, self.settings, unavailable, self.allowed_kinds,
                                                              self.default_instance)
                except (KeyError, ValueError):
                    continue  # a bad kind fails in the worker with its own error
                if runnable:
                    if (j.message or "").startswith(("Waiting for ", START_FAILED_PREFIX)):
                        j.message = "queued"
                        changed.append(j)
                        wake.add(j.instance)
                elif target is not None and target != j.instance:
                    if j.instance in self.disabled:
                        message = moved_message(j.instance, target, self.settings)
                    elif self._start_failed(j.instance):
                        message = start_moved_message(j.instance, target, self.settings)
                    else:
                        message = (f"Moved to {gpu_name(target, self.settings)}: {gpu_name(j.instance, self.settings)} "
                                   f"may not do {KIND_PLAIN.get(kind_group(cap) or '', cap)}")
                    cardlog.add_move(j, j.instance, target, message)
                    j.instance = target
                    j.message = message
                    changed.append(j)
                    wake.add(target)
                else:
                    message = self._park_message(j.instance, cap)
                    if j.message != message:
                        j.message = message
                        changed.append(j)
            db.commit()
            for j in changed:
                db.refresh(j)
                _publish_job(j)
        for t in wake:
            self.wake(t)

    def set_sharing(self, default_instance: Any = ..., share_when_busy: bool | None = None) -> None:
        """The cards' shared settings (PUT /api/gpus): the default card (a card name, or None for each step's usual
        card) and whether an idle card takes waiting work from a busy one. Arguments left out stay. A new default
        moves the queued jobs it can run to it (running jobs finish where they are). Raises KeyError for an unknown
        card. Call it on the queue's loop."""
        if default_instance is not ...:
            if default_instance is not None and default_instance not in self.settings.instances:
                raise KeyError(default_instance)
            changed = default_instance != self.default_instance
            self.default_instance = default_instance
            if changed and default_instance is not None:
                self._move_to_default()
        if share_when_busy is not None:
            self.share_when_busy = bool(share_when_busy)
        self._save_prefs()
        self._rebalance()
        for n in self.settings.instances:
            self.wake(n)
        log.info("graphics cards: default %s, share when busy %s", self.default_instance or "each step's usual card",
                 self.share_when_busy)
        self.publish_gpus()

    def _move_to_default(self) -> None:
        """Queued jobs the default card can run move to it."""
        target = self.default_instance
        if target is None or not self._card_takes(target):
            return
        changed: list[Job] = []
        with session_factory()() as db:
            rows = db.scalars(select(Job).where(Job.status == "queued", Job.instance.in_(sorted(self.settings.instances)),
                                                Job.instance != target)).all()
            for j in rows:
                if self._can_take(target, j.kind) and not card_pinned(j):
                    cardlog.add_move(j, j.instance, target, "the default card")
                    j.instance = target
                    j.message = default_moved_message(target, self.settings)
                    changed.append(j)
            db.commit()
            for j in changed:
                db.refresh(j)
                _publish_job(j)

    def card_in_use(self, instance: str) -> bool:
        """A job runs on the card, or the card is lent: its engine's address is never changed meanwhile."""
        w = self.workers.get(instance)
        return instance in self.leases or (w is not None and (w.current_job_id is not None or w.lent_to is not None))

    def _card_takes(self, instance: str) -> bool:
        """Whether a card may be given work now: on, its engine not failed, its queue not paused."""
        w = self.workers.get(instance)
        return (instance not in self.disabled and not self._start_failed(instance)
                and not (w is not None and (w.paused or w.lent_to is not None)))

    def _can_take(self, instance: str, kind: str) -> bool:
        """Whether `instance` can run a job of `kind` and is allowed to (capabilities and the person's kinds)."""
        try:
            _, cap = kind_capability(kind)
        except (KeyError, ValueError):
            return False
        return cap in capabilities(instance, self.settings) and self.kind_allowed_here(instance, kind)

    def take_shared(self, instance: str) -> str | None:
        """Sharing: `instance` has nothing queued. The oldest queued job on a card that is busy now (running a job),
        which `instance` can run and may do, moves here. Returns its id, or None (sharing off, nothing to take)."""
        if not self.share_when_busy or not self._card_takes(instance):
            return None
        busy = [n for n, w in self.workers.items() if n in self.settings.instances and n != instance
                and (w.current_job_id is not None or w.lent_to is not None)]
        if not busy:
            return None
        with session_factory()() as db:
            rows = db.scalars(select(Job).where(Job.status == "queued", Job.instance.in_(busy))
                              .order_by(Job.created_at, Job.id).limit(200)).all()
            for j in rows:
                if not self._can_take(instance, j.kind) or card_pinned(j):
                    continue
                source = j.instance
                cardlog.add_move(j, source, instance, "sharing: the card it was queued on is busy")
                j.instance = instance
                j.message = shared_message(source, instance, self.settings)
                db.commit()
                db.refresh(j)
                _publish_job(j)
                log.info("job %s moved from %s to %s while %s is busy", j.id, source, instance, source)
                self.publish_gpus()
                return j.id
        return None

    # --- lending a card to a running job ----------------------------------------------------------------------------

    def _lend_refusal(self, name: str, kind: str) -> str | None:
        """Why `name` cannot be lent now for a job of `kind` (a plain sentence), or None. No awaits: the caller decides
        and marks the card lent in one step on the queue's loop."""
        gpu = gpu_name(name, self.settings)
        w = self.workers.get(name)
        if name in self.disabled:
            return f"{gpu} is turned off"
        if self._start_failed(name):
            return f"the graphics engine on {gpu} could not be started"
        if w is None or w.paused:
            return f"the queue of {gpu} is paused"
        if not self._can_take(name, kind):
            return f"{gpu} is not allowed to draw pictures"
        if w.current_job_id is not None:
            return f"{gpu} is busy with another step"
        if w.lent_to is not None or name in self.leases:
            return f"{gpu} is already helping another step"
        if self.supervisor is not None and self.supervisor.starting(name):
            return f"the graphics engine on {gpu} is starting"
        with session_factory()() as db:
            if db.scalar(select(func.count()).select_from(Job).where(Job.instance == name, Job.status == "queued")):
                return f"{gpu} has work waiting"
            if self.share_when_busy:
                # With sharing on, this card would take over waiting work from busy cards: that work goes first.
                others = [n for n in self.settings.instances if n != name]
                rows = db.execute(select(Job.kind).where(Job.status == "queued", Job.instance.in_(others)).limit(200)).all()
                if any(self._can_take(name, r.kind) for r in rows):
                    return f"work is waiting that {gpu} would take over"
        return None

    async def lend(self, borrower: str, job_id: str, kind: str, avoid: str | None = None,
                   only: str | None = None, step: str = "", claimed: bool = False) -> tuple[Lease | None, str]:
        """Lend a second card to the running job `job_id` (on card `borrower`, or the host, needing `kind` of work), when
        one is free: on, allowed the work, idle, nothing waiting it would take, its engine already answering (never
        started for this: a start and a first model load take longer than they save) and LEND_MIN_ROOM_GB of memory
        for the engine. `avoid`: a card not to lend (the host job already draws on it). `only`: that card or none, and
        no memory audit (the host job draws there whether lent or not; the lease only keeps other work off it).
        Returns (Lease, "") or (None, the plain reason why not, for the step's record)."""
        others = [n for n in self.settings.instances if n != borrower and n != avoid]
        if only is not None:
            others = [n for n in others if n == only]
            if not others:
                return None, f"{gpu_name(only, self.settings)} cannot be taken for this step"
        if not others:
            if len(self.settings.instances) <= 1:
                return None, "this computer has one graphics card"
            return None, f"the only other card, {gpu_name(avoid, self.settings)}, is already drawing for this step"
        if borrower == HOST:
            # A step that borrows for its whole run (step 2) gains more from a card than the host's short borrow
            # (two face close-ups, a minute or two): while one waits to start, the host borrows nothing.
            with session_factory()() as db:
                if db.scalar(select(func.count()).select_from(Job).where(
                        Job.status == "queued", Job.kind.startswith(STEP2_PREFIX))):
                    return None, "the side views of another character are waiting and may need the second card"
        reasons: list[str] = []
        for name in others:
            note = ""
            why = self._lend_refusal(name, kind)
            if why is None and job_id.startswith("warm:") and self.wanted_elsewhere(name):
                why = f"another program is using {gpu_name(name, self.settings)}"   # optional work never competes
            if why is None:
                client = self.clients.get(name)
                summary = await client.cached_vram_summary(5.0) if client is not None else None
                gpu = gpu_name(name, self.settings)
                room, source = await self._card_room(name, summary)
                said = "" if source == "card" else " (as its engine reports it; the card's own figure could not be read)"
                if not (summary and summary.get("reachable")):
                    why = f"the graphics engine on {gpu} is not running"
                elif only is None and room is not None and room < LEND_MIN_ROOM_GB:
                    own = cardmem.own_gb(summary)
                    if source == "card" and own is not None and own < cardmem.OWN_RECLAIMABLE_MIN_GB:
                        # The engine holds next to nothing: unloading cannot help, another program holds the memory.
                        after, freed = None, False
                    else:
                        after, freed = await self._room_after_freeing(name, kind, client)
                    if after is not None and after >= LEND_MIN_ROOM_GB:
                        note = (f"{gpu} let go of the models it was keeping loaded, so it had the memory to help "
                                f"({room:.1f} GB before, {after:.1f} GB after)")
                        why = self._lend_refusal(name, kind)
                    else:
                        now = after if after is not None else room
                        why = f"{gpu} has {now:.1f} GB of memory for drawing, {LEND_MIN_ROOM_GB:.0f} GB are needed{said}"
                        if freed:
                            why += " (even after it let go of its own models: another program holds the rest)"
                        elif source == "card" and after is None and own is not None and own < cardmem.OWN_RECLAIMABLE_MIN_GB:
                            why += " (another program is using the card)"
                else:
                    # The answer took a moment: look again, then mark it lent with no await in between.
                    why = self._lend_refusal(name, kind)
            if why is None and job_id.startswith("warm:") and self.wanted_elsewhere(name):
                why = f"another program is using {gpu_name(name, self.settings)}"   # asked for while we looked
            if why is not None:
                reasons.append(why)
                continue
            w = self.workers[name]
            lease = Lease(instance=name, job_id=job_id, client=self.clients[name], gpu=gpu_name(name, self.settings),
                          _give_back=self._give_back, kind=kind, step=step, claimed=claimed, borrower=borrower)
            lease.note = note
            lease.granted_at = time.monotonic()
            lease.started = cardlog.utcnow().isoformat()
            w.lent_to = job_id
            self.leases[name] = lease
            if note:
                log.info("graphics card %s: %s", name, note)
                self._note_running_job(job_id, note)
            if self.supervisor is not None:
                self.supervisor.touch(name)
            log.info("graphics card %s lent to job %s on %s (%s)", name, job_id[:8], borrower, kind)
            self.publish_gpus()
            return lease, ""
        return None, "; ".join(reasons)

    # --- a step waiting for a free card ------------------------------------------------------------------------------

    def _hold_refusal(self, name: str, kind: str) -> str | None:
        """Why `name` cannot be held now for a waiting step of `kind`, or None. Like _lend_refusal, but work queued on
        the card or elsewhere does not count: the waiting step goes ahead of it (its work is short), between jobs."""
        gpu = gpu_name(name, self.settings)
        w = self.workers.get(name)
        if name not in self.settings.instances:
            return f"{name} is not a graphics card"
        if name in self.disabled:
            return f"{gpu} is turned off"
        if self._start_failed(name):
            return f"the graphics engine on {gpu} could not be started"
        if w is None or w.paused:
            return f"the queue of {gpu} is paused"
        if not self._can_take(name, kind):
            return f"{gpu} is not allowed to draw pictures"
        if w.current_job_id is not None:
            return f"{gpu} is busy with another step"
        if w.lent_to is not None or name in self.leases:
            return f"{gpu} is already helping another step"
        if self.supervisor is not None and self.supervisor.starting(name):
            return f"the graphics engine on {gpu} is starting"
        return None

    def _hold(self, name: str, waiter: CardWaiter) -> Lease:
        """Mark `name` held by the waiting job and return the lease (no awaits: callers check and hold in one step)."""
        w = self.workers[name]
        lease = Lease(instance=name, job_id=waiter.job_id, client=self.clients[name], gpu=gpu_name(name, self.settings),
                      _give_back=self._give_back, kind=waiter.kind, step=waiter.step, claimed=True,
                      borrower=waiter.borrower)
        lease.granted_at = time.monotonic()
        lease.started = cardlog.utcnow().isoformat()
        w.lent_to = waiter.job_id
        self.leases[name] = lease
        if self.supervisor is not None:
            self.supervisor.touch(name)
        log.info("graphics card %s held for job %s on %s (%s)", name, waiter.job_id[:8], waiter.borrower,
                 waiter.step or waiter.kind)
        self.publish_gpus()
        return lease

    def handoff(self, name: str) -> bool:
        """Called by card `name`'s worker between jobs: the oldest step waiting for a card it may use gets this one.
        True when the card was handed over."""
        for waiter in list(self.card_waiters):
            if waiter.future.done():
                self.card_waiters.remove(waiter)
                continue
            if name in waiter.cards and self._hold_refusal(name, waiter.kind) is None:
                self.card_waiters.remove(waiter)
                waiter.future.set_result(self._hold(name, waiter))
                return True
        return False

    async def wait_for_card(self, borrower: str, job_id: str, kind: str, cards: list[str], step: str = "",
                            timeout: float = HOST_CARD_WAIT_SECONDS,
                            on_tick: Callable[[float], None] | None = None) -> tuple[Lease | None, str]:
        """Hold one of `cards` (in order of preference) for the running job `job_id`: the first that is free now, else
        the first to come free (its worker hands it over between jobs, ahead of its own queue). Only cards that are on,
        not failed, not paused and allowed `kind` of work are ever held, so the person's card settings apply as they
        do to routing. (None, why) after `timeout` seconds or when no card in `cards` can be used at all.
        `on_tick(seconds waited)` runs every CARD_WAIT_TICK_SECONDS; it may raise (a Stop) to end the wait."""
        usable = [n for n in cards if n in self.settings.instances and n not in self.disabled
                  and not self._start_failed(n) and self._can_take(n, kind)]
        if not usable:
            return None, "no graphics card that may do this work is on"
        waiter = CardWaiter(job_id=job_id, borrower=borrower, kind=kind, step=step, cards=usable,
                            future=asyncio.get_running_loop().create_future())
        for name in usable:
            if self._hold_refusal(name, kind) is None:
                return self._hold(name, waiter), ""
        self.card_waiters.append(waiter)
        for name in usable:
            self.wake(name)
        t0 = time.monotonic()
        try:
            while True:
                left = timeout - (time.monotonic() - t0)
                if left <= 0 or waiter.future.done():
                    break
                try:
                    await asyncio.wait_for(asyncio.shield(waiter.future), min(CARD_WAIT_TICK_SECONDS, left))
                except asyncio.TimeoutError:
                    if on_tick is not None:
                        on_tick(time.monotonic() - t0)
        except BaseException:
            # A Stop (or any error) while waiting: a card handed over at that moment goes straight back.
            self._drop_waiter(waiter, give_back=True)
            raise
        self._drop_waiter(waiter, give_back=False)
        if waiter.future.done() and not waiter.future.cancelled():
            return waiter.future.result(), ""
        return None, "every card it may use stayed busy"

    def _drop_waiter(self, waiter: CardWaiter, give_back: bool) -> None:
        if waiter in self.card_waiters:
            self.card_waiters.remove(waiter)
        if not waiter.future.done():
            waiter.future.cancel()
        elif give_back and not waiter.future.cancelled():
            waiter.future.result().give_back()

    def recall_lent(self, name: str) -> None:
        """Take a lent card back from step 2 when a waiting step would run on it: one queued on it, or, with sharing
        on, one it would take from a busy card. The borrowing job hands it back after the picture it is drawing there.
        The host's short loans and claims stay. Under the free RAM floor nothing is taken back, since the waiting
        step could not start."""
        lease, w = self.leases.get(name), self.workers.get(name)
        if lease is None or lease.revoked or lease.claimed or lease.borrower == HOST:
            return
        if w is None or w.paused or name in self.disabled or free_ram_gb() < self.settings.min_free_ram_gb:
            return
        # Early picture work (vgac/warm.py) also gives way to a step that is waiting for any card it could use.
        if lease.job_id.startswith("warm:") and any(name in c.cards and not c.future.done() for c in self.card_waiters):
            lease.revoked = True
            lease.revoked_reason = f"{gpu_name(name, self.settings)} was needed for a waiting step"
            log.info("graphics card %s: taken back from the early picture work", name)
            return
        busy = [n for n, other in self.workers.items() if n in self.settings.instances and n != name
                and (other.current_job_id is not None or other.lent_to is not None)] if self.share_when_busy else []
        with session_factory()() as db:
            rows = db.scalars(select(Job).where(Job.status == "queued", Job.instance.in_([name, *busy]))).all()
            if not any(self._can_take(name, j.kind) and (j.instance == name or not card_pinned(j)) for j in rows):
                return
        lease.revoked = True
        lease.revoked_reason = f"{gpu_name(name, self.settings)} was needed for a waiting step"
        log.info("graphics card %s: taken back from job %s (%s)", name, lease.job_id[:8], lease.revoked_reason)

    async def _room_after_freeing(self, name: str, kind: str, client: Any) -> tuple[float | None, bool]:
        """(GB of room measured again, whether the engine was asked to let go of its models). Only an engine with
        nothing running or waiting in its own queue (anyone's work, not only the app's) on a card still free to lend
        is asked; otherwise (None, False) and nothing is changed. The 7 GB floor is not changed by this."""
        try:
            q = await client.queue_state()
        except Exception:  # noqa: BLE001  (no answer: do not touch it)
            return None, False
        if q.get("queue_running") or q.get("queue_pending"):
            return None, False
        if self._lend_refusal(name, kind) is not None or not await client.free():
            return None, False
        await asyncio.sleep(LEND_FREE_SETTLE_SECONDS)
        try:
            fresh = await client.vram_summary()
        except Exception:  # noqa: BLE001
            return None, True
        if not (fresh and fresh.get("reachable")):
            return None, True
        return (await self._card_room(name, fresh, fresh_read=True))[0], True

    async def _card_room(self, name: str, summary: dict[str, Any] | None,
                         fresh_read: bool = False) -> tuple[float | None, str]:
        """(GB the engine on `name` could use now, "card" or "engine"): the driver's free memory of its card (every
        process counted, cardmem), else the engine's own figure (engine_room_gb, which under DynamicVRAM sees only
        its own process)."""
        try:
            cards = await asyncio.to_thread(cardmem.read, 0.0 if fresh_read else cardmem.CACHE_SECONDS)
        except Exception:  # noqa: BLE001
            cards = None
        card = cardmem.card_of(self.settings, name, summary, cards)
        if card is None:
            return engine_room_gb(summary), "engine"
        return cardmem.room(summary, card)

    def _note_running_job(self, job_id: str, text: str) -> None:
        """Show `text` as the running job's message (it is replaced by the job's next progress words)."""
        with session_factory()() as db:
            job = db.get(Job, job_id)
            if job is None or job.status != "running":
                return
            job.message = text
            db.commit()
            db.refresh(job)
            _publish_job(job)

    def _give_back(self, lease: Lease) -> None:
        if self.leases.get(lease.instance) is lease:
            del self.leases[lease.instance]
        w = self.workers.get(lease.instance)
        if w is not None and w.lent_to == lease.job_id:
            w.lent_to = None
        if self.supervisor is not None:
            self.supervisor.touch(lease.instance)
        log.info("graphics card %s handed back by job %s", lease.instance, lease.job_id[:8])
        self._record_lent(lease)
        self.wake(lease.instance)
        self.publish_gpus()

    def _record_lent(self, lease: Lease) -> None:
        """Write on the job that used the card (cardlog): the card, the kind of work, the step and the times, in its
        "cards" list; a loan also goes to "lent" (card and seconds), which the estimates read as a second card."""
        if not lease.granted_at:
            return
        seconds = round(time.monotonic() - lease.granted_at, 1)
        try:
            with session_factory()() as db:
                job = db.get(Job, lease.job_id)
                if job is None:
                    return
                cardlog.add_use(job, card=lease.instance, role=cardlog.DREW if lease.claimed else cardlog.LENT,
                                kind=lease.kind, step=lease.step, started_at=lease.started, seconds=seconds)
                db.commit()
        except Exception:  # noqa: BLE001
            log.debug("could not record the card use on job %s", lease.job_id[:8], exc_info=True)

    def end_leases(self, job_id: str) -> None:
        """Hand back every card still lent to `job_id` (the job ended; the step normally does this itself)."""
        for lease in [le for le in self.leases.values() if le.job_id == job_id]:
            if not lease.ended:
                log.warning("graphics card %s was still lent to job %s when it ended; handed back", lease.instance,
                            job_id[:8])
            lease.give_back()

    def _after_reroute(self, target: str) -> None:
        self.wake(target)
        self.publish_gpus()

    # --- starting and stopping the graphics engines (instances.py) ------------------------------------------------

    def _set_job_message(self, job_id: str, instance: str, message: str) -> None:
        with session_factory()() as db:
            job = db.get(Job, job_id)
            if job is None or job.status != "queued" or job.instance != instance or job.message == message:
                return
            job.message = message
            db.commit()
            db.refresh(job)
            _publish_job(job)

    async def _prepare(self, instance: str, job_id: str) -> bool:
        """Before a job runs on `instance`: make sure its ComfyUI answers, starting it when it has a start script.
        True: run the job now. False: not now (the start failed and the job was moved or parked, or the card was
        turned off while it started)."""
        sup = self.supervisor
        if sup is None or instance == HOST or not sup.can_start(instance):
            return True
        if instance in self.disabled:
            return False  # a card that is off is never started
        sup.touch(instance)
        if not sup.starting(instance) and await sup.answers(instance):
            if sup.state(instance) != "running":
                sup.mark_running(instance)
            return True
        if instance in self.disabled:  # turned off while the question above was asked
            return False
        self._set_job_message(job_id, instance, starting_message(instance, self.settings))
        try:
            await sup.ensure_running(instance)
        except StartAborted:
            return False
        except StartFailed as e:
            log.warning("graphics card %s: could not start its engine: %s", instance, e)
            self._rebalance()  # moves its queued jobs to another card that can run them, or parks them with the reason
            self.publish_gpus()
            return False
        if instance in self.disabled:
            return False
        sup.touch(instance)
        return True

    def start_engine(self, instance: str) -> None:
        """The card's Start / Try again button: forget a failed start and start the engine now, in the background.
        Raises KeyError for an unknown card, ValueError (with a plain message) when it cannot be started."""
        if instance not in self.settings.instances:
            raise KeyError(instance)
        sup = self.supervisor
        gpu = gpu_name(instance, self.settings)
        if sup is None:
            raise ValueError("The app is not ready yet; try again in a moment.")
        if instance in self.disabled:
            raise ValueError(f"{gpu} is turned off. Turn it on first; the app never starts a card that is off.")
        if not sup.can_start(instance):
            raise ValueError(f"The app does not know where ComfyUI for {gpu} is, so it cannot start it. On the System page, "
                             "in the setup card, give its ComfyUI folder.")
        sup.clear_failed(instance)
        sup.touch(instance)
        self._rebalance()  # jobs parked by the failed start may run here again
        self.wake(instance)

        async def _go() -> None:
            try:
                await sup.ensure_running(instance)
            except StartAborted:
                pass
            except StartFailed as e:
                log.warning("graphics card %s: could not start its engine: %s", instance, e)
                self._rebalance()
            self.publish_gpus()

        asyncio.ensure_future(_go())
        self.publish_gpus()

    def stop_engine(self, instance: str) -> None:
        """The card's Stop button: stop the engine the backend started. Raises KeyError for an unknown card,
        ValueError (plain message) for an engine the backend did not start or one busy with a step."""
        if instance not in self.settings.instances:
            raise KeyError(instance)
        sup = self.supervisor
        gpu = gpu_name(instance, self.settings)
        if sup is not None and sup.starting(instance) and not sup.owned(instance):
            sup.abort_start(instance)  # nothing launched yet: the start ends without launching
            self.publish_gpus()
            return
        if sup is None or not sup.owned(instance):
            raise ValueError(f"The graphics engine on {gpu} was not started by the app, so the app will not stop it. "
                             f"{OWNER_NOTE}")
        w = self.workers.get(instance)
        if w is not None and (w.current_job_id is not None or w.lent_to is not None):
            raise ValueError(f"{gpu} is busy with a step. Wait for it to finish, or turn the card off to hand the step "
                             f"to another card.")
        try:
            sup.stop(instance)
        except NotOwned:
            raise ValueError(f"The graphics engine on {gpu} was not started by the app, so the app will not stop it.")
        self.publish_gpus()

    def idle_check(self) -> list[str]:
        """Stop every engine the backend started whose card has had no running or queued job for its
        stop_when_idle_minutes (0 = never). Returns the cards stopped."""
        sup = self.supervisor
        if sup is None:
            return []
        st = self.status()
        stopped = []
        for name in self.settings.instances:
            s = st.get(name, {})
            if s.get("current_job_id") or s.get("lent_to") or int(s.get("queued", 0)) > 0 or sup.starting(name):
                sup.touch(name)
                continue
            minutes = self.stop_when_idle_minutes.get(name, 0)
            if minutes <= 0 or not sup.owned(name):
                continue
            if sup.idle_seconds(name) >= minutes * 60:
                log.info("graphics card %s: no work for %s minutes; stopping the engine the app started", name, minutes)
                try:
                    sup.stop(name)
                    stopped.append(name)
                except Exception:  # noqa: BLE001
                    log.exception("graphics card %s: could not stop its idle engine", name)
        return stopped

    async def refresh_engines(self) -> None:
        """Notice an engine that came up or went away on its own (one cached /system_stats per card), so the card's
        state, and the "gpus" event, follow it. An engine that comes up after a failed start clears the failure.
        Also reads the cards' own memory figures (cardmem, in a thread) for the panels."""
        try:
            await asyncio.to_thread(cardmem.read)
        except Exception:  # noqa: BLE001
            pass
        sup = self.supervisor
        if sup is None:
            return
        for name, client in self.clients.items():
            if sup.starting(name) or name in self.disabled:
                continue
            try:
                if self.settings.instances[name].discover is not None:
                    up = await sup.answers(name)  # only its own card counts; finds it on another port (locate)
                else:
                    summary = await client.cached_vram_summary(5.0)
                    up = bool(summary and summary.get("reachable"))
            except Exception:  # noqa: BLE001
                continue
            was = sup.state(name)
            if up and was != "running":
                sup.mark_running(name)
                if was == "failed":
                    self._rebalance()
                    self.wake(name)
            elif not up and was == "running":
                sup.mark_stopped(name)

    async def _idle_loop(self) -> None:
        while True:
            await asyncio.sleep(IDLE_CHECK_SECONDS)
            try:
                await self.refresh_engines()
                self.idle_check()
                await self.unload_idle()
                self.note_waits()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                log.exception("engine idle check failed")

    def engine_state(self, instance: str, reachable: bool) -> str:
        """running | starting | stopped | failed | off, for GET /api/gpus."""
        if instance in self.disabled:
            return "off"
        sup = self.supervisor
        if sup is None:
            return "running" if reachable else "stopped"
        if sup.starting(instance) or sup.state(instance) == "starting":
            return "starting"
        if reachable:
            return "running"
        if sup.state(instance) == "failed":
            return "failed"
        return "stopped"

    def _release(self, instance: str) -> None:
        """Ask the card's ComfyUI to unload its models and free its memory, then stop its engine if the backend
        started it (never one it did not start), on the queue's loop. Errors are ignored."""
        client = self.clients.get(instance)
        w = self.workers.get(instance)
        loop = w._loop if w is not None else None
        if client is None or loop is None or loop.is_closed():
            return

        async def _free_and_stop() -> None:
            await client.free()
            sup = self.supervisor
            if sup is not None and instance in self.disabled and sup.owned(instance):
                log.info("graphics card %s turned off: stopping the engine the app started", instance)
                try:
                    sup.stop(instance)
                except Exception:  # noqa: BLE001
                    log.exception("graphics card %s: could not stop its engine", instance)

        def _do() -> None:
            asyncio.ensure_future(_free_and_stop())

        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            _do()
        else:
            loop.call_soon_threadsafe(_do)

    def gpus(self, summaries: dict[str, dict[str, Any]] | None = None,
             cards: list[cardmem.Card] | None = None) -> list[dict[str, Any]]:
        """One entry per graphics card for GET /api/gpus and the "gpus" event. `summaries` are vram_summary() answers
        by instance; without them the last cached answer is used (no request)."""
        from . import hardware_setup  # late import: hardware_setup reaches back here

        st = self.status()
        # A card lent to another card's job shows that job as its current one.
        current_ids = [st[n]["current_job_id"] or st[n].get("lent_to") for n in self.settings.instances
                       if n in st and (st[n]["current_job_id"] or st[n].get("lent_to"))]
        current: dict[str, dict[str, Any]] = {}
        if current_ids:
            from .db import Asset

            with session_factory()() as db:
                for j in db.scalars(select(Job).where(Job.id.in_(current_ids))).all():
                    a = db.get(Asset, j.asset_id) if j.asset_id else None
                    stage, op, is_material = parse_kind(j.kind)
                    current[j.id] = {"id": j.id, "kind": j.kind, "stage": stage, "op": op, "material": is_material,
                                     "asset_id": j.asset_id, "asset_name": a.name if a is not None else None,
                                     "progress": float(j.progress or 0.0), "message": j.message or ""}
        out = []
        for name, inst in self.settings.instances.items():
            client = self.clients.get(name)
            summary = (summaries or {}).get(name) if summaries is not None else (client.last_vram_summary() if client else None)
            reachable = bool(summary and summary.get("reachable"))
            sup = self.supervisor
            # A ComfyUI that answers from another card is not this card's engine (instances.Supervisor.locate).
            setup_problem = sup.conflict(name) if sup is not None else ""
            if reachable and inst.discover is not None and (setup_problem or (sup is not None and not sup.identity_ok(name, summary))):
                reachable = False
            s = st.get(name, {})
            cur = s.get("current_job_id") or s.get("lent_to")
            allowed = self.allowed_kinds.get(name, set(KIND_GROUPS))
            possible = possible_kinds(name, self.settings)
            entry: dict[str, Any] = {
                "instance": name, "gpu": inst.gpu, "enabled": self.is_enabled(name),
                # The address in use: the configured one, or where the card was found (found_by_card).
                "url": sup.current_url(name) if sup is not None else inst.url,
                "found_by_card": bool(sup is not None and name in sup.found),
                "setup_problem": setup_problem,
                "reachable": reachable, "current_job_id": cur, "current_job": current.get(cur) if cur else None,
                "queued": int(s.get("queued", 0)),
                "can_run": effective_capabilities(name, self.settings, self.allowed_kinds),
                "note": gpu_note(name, self.settings),
                "allowed_kinds": [k for k in KIND_GROUPS if k in allowed],
                "possible_kinds": possible,
                "effective_kinds": [k for k in possible if k in allowed],
                "kind_notes": kind_notes(name, self.settings),
                "free_after_job": self.free_after_job.get(name, False),
                "keep_loaded": self.keep_loaded.get(name, True), **self.keep_loaded_info(name),
                "is_default": self.default_instance == name,
                "share_when_busy": self.share_when_busy,
                # No working NVIDIA card on this computer, and no engine answering that would prove otherwise.
                "no_card": not reachable and hardware_setup.card_missing(),
            }
            state = self.engine_state(name, reachable)
            owned = bool(sup is not None and sup.owned(name))
            can_start = bool(sup is not None and sup.can_start(name))
            entry.update({
                "state": state, "owned": owned, "can_start": can_start,
                "stop_when_idle_minutes": self.stop_when_idle_minutes.get(name, 0),
                "last_error": (sup.last_error(name) if sup is not None and state == "failed" else "") or "",
            })
            if reachable and not owned and can_start:
                entry["note"] = f"{entry['note']} {OWNER_NOTE}"
            if reachable:
                dev = (summary.get("devices") or [{}])[0] or {}
                total, free = dev.get("vram_total"), dev.get("vram_free")
                card = cardmem.card_of(self.settings, name, summary, cards if cards is not None else cardmem.last())
                memory = cardmem.describe(card, summary)
                if card is not None:
                    total, free = card.total_gb * GB, card.free_gb * GB
                entry["vram_total_mb"] = round(total / MB) if isinstance(total, (int, float)) else None
                entry["vram_free_mb"] = round(free / MB) if isinstance(free, (int, float)) else None
                # Where the figures come from ("card": the driver, every program; "engine": the engine's own view),
                # and whether something other than the app is using the card now.
                entry["memory"] = memory
                entry["busy_outside"] = cardmem.outside_use(summary, card, bool(cur))
            out.append(entry)
        return out

    def publish_gpus(self) -> None:
        try:
            bus.publish_threadsafe({"type": "gpus", "gpus": self.gpus()})
        except Exception:  # noqa: BLE001
            log.exception("could not publish the graphics card state")

    def status(self) -> dict[str, Any]:
        """Per worker: paused, current job, queued count and the next job in the order the worker picks (one query)."""
        ranked = select(
            Job.instance, Job.id,
            func.row_number().over(partition_by=Job.instance, order_by=(Job.created_at, Job.id)).label("rn"),
            func.count().over(partition_by=Job.instance).label("n"),
        ).where(Job.status == "queued").subquery()
        busy_ids = [i for w in self.workers.values() for i in (w.current_job_id, w.lent_to) if i]
        quick_id = self.quick.current_job_id if self.quick is not None else None
        helper_ids = [h.current_job_id for h in self.host_helpers() if h.current_job_id]
        busy_ids.extend(helper_ids)
        with session_factory()() as db:
            heads = {row.instance: (row.id, int(row.n)) for row in db.execute(select(ranked.c.instance, ranked.c.id, ranked.c.n).where(ranked.c.rn == 1))}
            kinds = dict(db.execute(select(Job.id, Job.kind).where(Job.id.in_(busy_ids))).all()) if busy_ids else {}
        out = {}
        for name, w in self.workers.items():
            next_id, n = heads.get(name, (None, 0))
            # current_kind / lent_kind: what the card is drawing, or what it is lent to (the borrowing job's kind).
            out[name] = {"paused": w.paused, "enabled": not w.disabled, "current_job_id": w.current_job_id, "queued": n,
                         "next_job_id": next_id, "lent_to": w.lent_to,
                         "current_kind": kinds.get(w.current_job_id), "lent_kind": kinds.get(w.lent_to),
                         "in_use": self.card_in_use(name)}
        if HOST in out:
            out[HOST]["quick_job_id"] = quick_id  # the export running beside the host's main job, if any
            out[HOST]["helper_job_ids"] = helper_ids  # every job running on the host besides the main worker's
        return out
