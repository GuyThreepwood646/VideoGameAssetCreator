#!/usr/bin/env python3
"""cardq: wait for a free ComfyUI card, claim it, run one command, release it.

Usage:
  python tools/cardq.py run --card A|B|any --session NAME --minutes N [--quiet] -- COMMAND ...
  python tools/cardq.py run --app-job ultra-detail|pixal3d-native|other --session NAME --minutes N -- COMMAND ...
  python tools/cardq.py status
  python tools/cardq.py watch [--interval SECONDS] [--once]

run:
  Waits (polling every 15 s) until the chosen card has nothing running or
  pending in its ComfyUI /queue (A is port 8188, B is 8189), no other cardq
  lock holds it, and the app on 8765 has no running or queued job on it.
  "any" takes whichever card frees first; --quiet waits for both cards and
  holds both while the command runs.
  A card switched off in the app (enabled false, or state off) is
  not waited for: "any" uses the other card, and when no card can be used (or
  --card names an off card, or --quiet is given with one off) it prints why
  and exits 75 without running the command. A cleanly stopped engine (state
  stopped) counts as free with an empty queue: its port is not answering,
  and the app starts that engine itself when a job arrives. It then takes a lock file under
  bakeoff/cards/locks/, appends a claim line to bakeoff/cards/claims.jsonl,
  waits while free memory is under 12 GB, runs the command with stdout and
  stderr passed through, and releases the lock. If that card's queue is empty
  afterwards it POSTs /free {"unload_models": true, "free_memory": true} once.
  The exit code is the command's. The command line is recorded in the claim
  note (cardq does not know the prompt id).

Which flag to use: --card A|B|any and --quiet are for a script that drives a
ComfyUI card itself (a scratch backend, a direct runner). A job sent to the app
on 8765 is routed by the app, and the app's own queue does not read these locks,
so a lock only tells other cardq callers which card is busy. Lock the card the
app will really use:
  --app-job ultra-detail    Ultra Detail sculpt: the app's mesh stage card (A by
                            default, Settings.stage_instances["mesh"]). Locks A only.
  --app-job pixal3d-native  native Pixal3D: the same mesh stage card. Locks A only.
  --app-job other           any other app job, which the app may place on either
                            card. Waits for a free card and takes no lock.
The app's Ultra Detail step falls back to another card with 11 GB or more when
the mesh card is busy; cardq does not model that fallback.

watch:
  Checks every 5 minutes (--interval SECONDS; --once runs one check). A card is
  flagged when a live lock holds it, its ComfyUI queue is empty, no app job runs or
  waits on it, and another cardq caller is waiting for it, and this has lasted 15
  minutes. Each flag is appended once to bakeoff/cards/stalls.log and printed, with
  the holder's session and pid. It never stops, unlocks or interrupts anything.
  Waiting callers are listed as small files under bakeoff/cards/waiting/ (one per
  pid, removed when the wait ends).

Rules it keeps:
  - After 30 minutes of waiting it prints a line and keeps waiting.
  - It never calls /interrupt and never deletes queue items.
  - A lock whose process is gone (checked by pid) is reclaimed with a log line.
  - The app on 8765 is only ever read (GET).
  - A card that is off in the app (GET /api/gpus: enabled false or state off)
    is never waited for. A stopped engine is free, not off; a failed engine
    is still waited for, as before.

status:
  Prints each card's queue counts, the lock holder, and the app's running and
  queued jobs per card. Read-only.

The lock and claim files live in the main checkout's bakeoff/cards/ (found
through git, so worktrees share them); set CARDQ_ROOT to a folder to use its
bakeoff/cards/ instead.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

CARDS = {"A": 8188, "B": 8189}
APP_URL = "http://127.0.0.1:8765"
POLL_SECONDS = 15
LONG_WAIT_SECONDS = 30 * 60
MIN_FREE_GB = 12.0
EXIT_CARD_UNAVAILABLE = 75  # EX_TEMPFAIL: no card could be used; the command did not run
# Ultra Detail and native Pixal3D run on the app's mesh stage card: stage_instances["mesh"], "a" in config.py
# (the same card A as ComfyUI on 8188).
APP_MESH_CARD = "A"
APP_JOB_CARDS = {"ultra-detail": APP_MESH_CARD, "pixal3d-native": APP_MESH_CARD}
WATCH_SECONDS = 5 * 60
STALL_SECONDS = 15 * 60


def log(msg):
    print(f"[cardq {datetime.now():%H:%M:%S}] {msg}", flush=True)


# ---- environment seams (replaced in tests) --------------------------------

def http_json(url, method="GET", body=None, timeout=10):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw) if raw else None


def pid_alive(pid):
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def free_memory_gb():
    if os.name == "nt":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        ms = MS()
        ms.dwLength = ctypes.sizeof(ms)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return ms.ullAvailPhys / 2**30
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30


def sleep(seconds):
    time.sleep(seconds)


def now():
    return datetime.now()


# ---- paths ----------------------------------------------------------------

def cards_dir():
    root = os.environ.get("CARDQ_ROOT")
    if root:
        return Path(root) / "bakeoff" / "cards"
    here = Path(__file__).resolve().parent
    try:
        out = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=here,
                             capture_output=True, text=True, check=True).stdout.strip()
        common = Path(out)
        if not common.is_absolute():
            common = (here / common).resolve()
        return common.parent / "bakeoff" / "cards"
    except Exception:
        return here.parent / "bakeoff" / "cards"


def lock_path(card):
    return cards_dir() / "locks" / f"{card}.lock"


def claims_path():
    return cards_dir() / "claims.jsonl"


def stalls_path():
    return cards_dir() / "stalls.log"


def waiting_dir():
    return cards_dir() / "waiting"


def write_waiter(pid, session, wanted):
    """Record that a cardq caller is waiting for these cards, so the watcher can tell an idle lock from a free one."""
    d = waiting_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{pid}.json").write_text(json.dumps({"pid": pid, "session": session, "wanted": wanted,
                                               "since": now().isoformat(timespec="seconds")}))


def remove_waiter(pid):
    try:
        (waiting_dir() / f"{pid}.json").unlink()
    except FileNotFoundError:
        pass


def live_waiters():
    """Waiting callers whose process is still alive; entries of dead processes are removed."""
    out = []
    d = waiting_dir()
    if not d.exists():
        return out
    for p in d.glob("*.json"):
        try:
            w = json.loads(p.read_text())
        except (ValueError, OSError):
            continue
        if pid_alive(w.get("pid", -1)):
            out.append(w)
        else:
            try:
                p.unlink()
            except OSError:
                pass
    return out


# ---- locks ----------------------------------------------------------------

def read_lock(card):
    try:
        return json.loads(lock_path(card).read_text())
    except FileNotFoundError:
        return None
    except (ValueError, OSError):
        return {"pid": -1, "session": "?"}


LOCK_REMOVE_TRIES = 5
LOCK_REMOVE_BACKOFF_SECONDS = 2


def remove_lock_file(card):
    """Delete the card's lock file. On Windows another process can hold it open or be replacing it, which raises
    PermissionError; retry with a short back-off. Returns False when it is still there after the last try."""
    for attempt in range(LOCK_REMOVE_TRIES):
        try:
            lock_path(card).unlink()
            return True
        except FileNotFoundError:
            return True
        except PermissionError:
            if attempt + 1 < LOCK_REMOVE_TRIES:
                sleep(LOCK_REMOVE_BACKOFF_SECONDS)
    return False


def live_lock(card):
    """Return the lock holder if its process is alive; reclaim a stale lock. When the stale file cannot be removed
    yet, return it as the holder so the card counts as busy and the poll loop tries again."""
    info = read_lock(card)
    if info is None:
        return None
    if info.get("pid", -1) > 0 and pid_alive(info["pid"]):
        return info
    log(f"reclaiming stale lock on card {card} (session {info.get('session')}, pid {info.get('pid')} gone)")
    if remove_lock_file(card):
        return None
    log(f"lock file on card {card} is still held by another process; will look again")
    return info


def take_lock(card, session, command):
    p = lock_path(card)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except (FileExistsError, PermissionError):
        return False  # a lock file exists or is being replaced: treat the card as taken for this poll
    with os.fdopen(fd, "w") as f:
        json.dump({"pid": os.getpid(), "session": session, "command": command,
                   "since": now().isoformat(timespec="seconds")}, f)
    return True


def release_lock(card):
    info = read_lock(card)
    if info and info.get("pid") == os.getpid():
        if not remove_lock_file(card):
            log(f"could not remove lock file on card {card}; it will be reclaimed as stale")


# ---- card state -----------------------------------------------------------

def queue_counts(card):
    """(running, pending) from ComfyUI, or None when it cannot be reached."""
    try:
        q = http_json(f"http://127.0.0.1:{CARDS[card]}/queue")
    except Exception:
        return None
    return len(q.get("queue_running", [])), len(q.get("queue_pending", []))


def app_jobs():
    """{card letter: {"running": n, "queued": n}}; zeros when the app is unreachable."""
    out = {c: {"running": 0, "queued": 0} for c in CARDS}
    for status in ("running", "queued"):
        try:
            jobs = http_json(f"{APP_URL}/api/jobs?status={status}") or []
        except Exception:
            return out
        for j in jobs:
            c = str(j.get("instance", "")).upper()
            if c in out:
                out[c][status] += 1
    return out


class CardUnavailable(Exception):
    """A card switched off or stopped in the app: nothing to wait for."""


def app_gpus():
    """{card letter: GET /api/gpus entry} from the app, or None when the app cannot be read."""
    try:
        data = http_json(f"{APP_URL}/api/gpus") or []
    except Exception:
        return None
    return {str(g.get("instance", "")).upper(): g for g in data}


def card_off_reason(card, gpus):
    """Why the app says the card is switched off, or None. Only enabled false or state off counts: a stopped
    engine is not off (the app starts it when a job comes). None too when the app is unreachable."""
    if not gpus or card not in gpus:
        return None
    g = gpus[card]
    if g.get("enabled") is False or g.get("state") == "off":
        return f"card {card} is switched off in the app"
    return None


def card_stopped(card, gpus):
    """True when the app says the card's engine is cleanly stopped (not started, not failed)."""
    return bool(gpus) and card in gpus and gpus[card].get("state") == "stopped"


def card_busy_reason(card, jobs, gpus=None):
    """Why the card is not free, or None when it is. A cleanly stopped engine has an empty queue: its port is not
    answering, so there is nothing to wait for."""
    counts = queue_counts(card)
    if counts is None and card_stopped(card, gpus):
        counts = (0, 0)
    if counts is None:
        return f"card {card} ComfyUI not reachable"
    if counts != (0, 0):
        return f"card {card} queue has {counts[0]} running, {counts[1]} pending"
    holder = live_lock(card)
    if holder:
        return f"card {card} locked by {holder.get('session')} (pid {holder.get('pid')})"
    if jobs[card]["running"] or jobs[card]["queued"]:
        return (f"app has {jobs[card]['running']} running, {jobs[card]['queued']} queued "
                f"job(s) on card {card}")
    return None


# ---- run ------------------------------------------------------------------

def acquire(wanted, mode, session, command, lock=True):
    """Wait until the cards are free and locked; return the cards held. Raises CardUnavailable when a card that
    must be used (all of them, or every card in "any") is off or stopped in the app. With lock=False the wait is
    the same but nothing is locked and nothing is returned (an app job the app places itself)."""
    write_waiter(os.getpid(), session, list(wanted))
    try:
        return _wait_for_cards(wanted, mode, session, command, lock)
    finally:
        remove_waiter(os.getpid())


def _wait_for_cards(wanted, mode, session, command, lock):
    start = now()
    next_notice = LONG_WAIT_SECONDS
    last = None
    while True:
        gpus = app_gpus()
        offs = {c: card_off_reason(c, gpus) for c in wanted}
        off = [offs[c] for c in wanted if offs[c]]
        usable = [c for c in wanted if not offs[c]]
        if mode == "all" and off:
            raise CardUnavailable("; ".join(off))
        if mode == "any" and not usable:
            raise CardUnavailable("; ".join(off))
        jobs = app_jobs()
        reasons = {c: card_busy_reason(c, jobs, gpus) for c in usable}
        free = [c for c in usable if reasons[c] is None]
        target = None
        if mode == "all" and len(free) == len(wanted):
            target = list(wanted)
        elif mode == "any" and free:
            target = [free[0]]
        if target and not lock:
            return []
        if target:
            held = []
            for c in target:
                if take_lock(c, session, command):
                    held.append(c)
            if len(held) == len(target):
                return held
            for c in held:
                release_lock(c)
        text = "; ".join(r for r in reasons.values() if r) or "lock race, retrying"
        waited = (now() - start).total_seconds()
        if text != last:
            log(f"waiting: {text}")
            last = text
        if waited >= next_notice:
            log(f"still waiting after {int(waited // 60)} minutes ({text}); not interrupting anything")
            next_notice += LONG_WAIT_SECONDS
        sleep(POLL_SECONDS)


def wait_for_memory():
    announced = False
    while True:
        gb = free_memory_gb()
        if gb >= MIN_FREE_GB:
            return
        if not announced:
            log(f"free memory {gb:.1f} GB is under {MIN_FREE_GB:.0f} GB; waiting")
            announced = True
        sleep(POLL_SECONDS)


def append_claim(card, session, minutes, command):
    line = {"time": now().isoformat(timespec="seconds"), "session": session,
            "card": CARDS[card], "asset": "-", "prompt_id": "-",
            "expected_min": minutes, "note": "cardq run: " + " ".join(command)}
    p = claims_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")


def free_if_empty(card):
    counts = queue_counts(card)
    if counts is None:
        return  # engine not answering (stopped): nothing loaded to free
    if counts != (0, 0):
        log(f"card {card} queue not empty; leaving models loaded")
        return
    try:
        http_json(f"http://127.0.0.1:{CARDS[card]}/free", "POST",
                  {"unload_models": True, "free_memory": True})
        log(f"freed card {card} models and memory")
    except Exception as e:
        log(f"/free on card {card} failed: {e}")


def cmd_run(args):
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        log("no command given after --")
        return 2
    if args.app_job:
        if args.quiet:
            log("--app-job and --quiet cannot be combined")
            return 2
        if args.app_job == "other":
            wanted, mode, lock = list(CARDS), "any", False
        else:
            wanted, mode, lock = [APP_JOB_CARDS[args.app_job]], "all", True
    elif args.quiet:
        wanted, mode, lock = list(CARDS), "all", True
    elif args.card.upper() == "ANY":
        wanted, mode, lock = list(CARDS), "any", True
    else:
        wanted, mode, lock = [args.card.upper()], "all", True
    try:
        held = acquire(wanted, mode, args.session, command, lock=lock)
    except CardUnavailable as e:
        log(f"not run: {e}. Switch the card on in the app (or start its engine), or use --card any "
            "to take the other card.")
        return EXIT_CARD_UNAVAILABLE
    if not lock:
        log("app job: no card lock taken; the app places it on a card of its own queue")
    try:
        for c in held:
            append_claim(c, args.session, args.minutes, command)
            log(f"holding card {c} for {args.session}")
        wait_for_memory()
        rc = subprocess.run(command).returncode
    finally:
        for c in held:
            release_lock(c)
    for c in held:
        free_if_empty(c)
    return rc


def watch_pass(state, at):
    """One check of every card. A card is flagged once when its lock is held by a live process, its ComfyUI queue
    is empty, no app job runs or waits on it, and another cardq caller is waiting for it, and this has lasted
    STALL_SECONDS. state keeps "since" (idle start per card) and "flagged" between passes. Returns the new flags.
    Nothing is stopped, unlocked or interrupted."""
    gpus = app_gpus()
    jobs = app_jobs()
    waiters = live_waiters()
    flags = []
    for c in CARDS:
        info = read_lock(c) or {}
        holder_alive = info.get("pid", -1) > 0 and pid_alive(info["pid"])
        counts = queue_counts(c)
        if counts is None and card_stopped(c, gpus):
            counts = (0, 0)
        idle = holder_alive and counts == (0, 0) and not (jobs[c]["running"] or jobs[c]["queued"])
        others = [w for w in waiters if c in w.get("wanted", []) and w.get("pid") != info.get("pid")]
        if not (idle and others):
            state["since"].pop(c, None)
            state["flagged"].discard(c)
            continue
        state["since"].setdefault(c, at)
        idle_s = (at - state["since"][c]).total_seconds()
        if idle_s < STALL_SECONDS or c in state["flagged"]:
            continue
        state["flagged"].add(c)
        waiting = ", ".join(f"{w.get('session')} (pid {w.get('pid')})" for w in others)
        line = (f"{at:%Y-%m-%d %H:%M:%S} card {c} (port {CARDS[c]}) locked by {info.get('session')} "
                f"(pid {info.get('pid')}) for {int(idle_s // 60)} min with an empty queue and no app job; "
                f"waiting: {waiting}")
        flags.append(line)
        p = stalls_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        log(f"STALL {line}")
    return flags


def cmd_watch(args):
    state = {"since": {}, "flagged": set()}
    while True:
        watch_pass(state, now())
        if args.once:
            return 0
        sleep(args.interval)


def cmd_status(_args):
    jobs = app_jobs()
    gpus = app_gpus()
    for c, port in CARDS.items():
        counts = queue_counts(c)
        q = "not reachable" if counts is None else f"{counts[0]} running, {counts[1]} pending"
        info = read_lock(c)
        if info is None:
            lock = "none"
        else:
            alive = info.get("pid", -1) > 0 and pid_alive(info["pid"])
            lock = f"{info.get('session')} pid {info.get('pid')} ({'alive' if alive else 'stale'})"
        j = jobs[c]
        g = (gpus or {}).get(c)
        app_state = "app unreachable" if gpus is None else (
            f"app state {g.get('state', '?')}, enabled {g.get('enabled', '?')}" if g else "not in the app")
        print(f"card {c} (port {port}): queue {q}; lock {lock}; "
              f"app jobs {j['running']} running, {j['queued']} queued; {app_state}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cardq")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    which = r.add_mutually_exclusive_group(required=True)
    which.add_argument("--card", choices=["A", "B", "any", "a", "b", "ANY"])
    which.add_argument("--app-job", choices=["ultra-detail", "pixal3d-native", "other"])
    r.add_argument("--session", required=True)
    r.add_argument("--minutes", type=float, required=True)
    r.add_argument("--quiet", action="store_true")
    r.add_argument("command", nargs=argparse.REMAINDER)
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("status")
    s.set_defaults(fn=cmd_status)
    w = sub.add_parser("watch")
    w.add_argument("--interval", type=float, default=WATCH_SECONDS)
    w.add_argument("--once", action="store_true")
    w.set_defaults(fn=cmd_watch)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
