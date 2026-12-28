"""Unit tests for tools/cardq.py with HTTP, process and memory checks stubbed.

Run: python -m unittest tools.test_cardq  (from the repo root)
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardq  # noqa: E402


class FakeWorld:
    """Stub for http_json: per-card queues, app jobs, recorded POSTs."""

    def __init__(self):
        self.queue = {8188: ([], []), 8189: ([], [])}
        self.jobs = {"running": [], "queued": []}
        self.posts = []
        self.down = set()
        self.gpus = []  # GET /api/gpus entries: {"instance", "enabled", "state"}

    def __call__(self, url, method="GET", body=None, timeout=10):
        if method == "POST":
            self.posts.append((url, body))
            return None
        if "/api/jobs" in url:
            return list(self.jobs[url.split("status=")[1]])
        if url.endswith("/api/gpus"):
            return list(self.gpus)
        port = int(url.split(":")[2].split("/")[0])
        if port in self.down:
            raise OSError("down")
        run, pend = self.queue[port]
        return {"queue_running": run, "queue_pending": pend}


class CardqTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = mock.patch.dict(os.environ, {"CARDQ_ROOT": self.tmp.name})
        env.start()
        self.addCleanup(env.stop)
        self.world = FakeWorld()
        self.alive = set()
        self.sleeps = []
        self.mem = [64.0]
        patches = [
            mock.patch.object(cardq, "http_json", self.world),
            mock.patch.object(cardq, "pid_alive", lambda pid: pid in self.alive),
            mock.patch.object(cardq, "sleep", self._sleep),
            mock.patch.object(cardq, "free_memory_gb", lambda: self.mem[0]),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.on_sleep = None

    def _sleep(self, seconds):
        self.sleeps.append(seconds)
        if len(self.sleeps) > 50:
            raise AssertionError("waited too long")
        if self.on_sleep:
            self.on_sleep(len(self.sleeps))

    def run_cli(self, *argv):
        return cardq.main(["run", "--session", "t", "--minutes", "5", *argv])

    def claims(self):
        p = cardq.claims_path()
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    def test_free_card_runs_claims_locks_and_frees(self):
        seen = {}

        def fake_run(cmd):
            seen["lock"] = cardq.read_lock("A")
            return SimpleNamespace(returncode=3)

        with mock.patch.object(cardq.subprocess, "run", fake_run):
            rc = self.run_cli("--card", "A", "--", "echo", "hi")
        self.assertEqual(rc, 3)
        self.assertEqual(seen["lock"]["pid"], os.getpid())
        self.assertIsNone(cardq.read_lock("A"))
        claim = self.claims()[0]
        self.assertEqual((claim["session"], claim["card"], claim["expected_min"]), ("t", 8188, 5.0))
        self.assertIn("echo hi", claim["note"])
        self.assertEqual(self.world.posts,
                         [("http://127.0.0.1:8188/free", {"unload_models": True, "free_memory": True})])

    def test_waits_while_card_queue_busy(self):
        self.world.queue[8188] = ([["x"]], [])

        def clear(n):
            if n == 3:
                self.world.queue[8188] = ([], [])

        self.on_sleep = clear
        with mock.patch.object(cardq.subprocess, "run", lambda c: SimpleNamespace(returncode=0)):
            self.run_cli("--card", "A", "--", "x")
        self.assertEqual(len(self.sleeps), 3)
        self.assertTrue(all(s >= 15 for s in self.sleeps))

    def test_waits_on_app_job_for_that_card_only(self):
        self.world.jobs["running"] = [{"instance": "a"}]
        self.assertIsNotNone(cardq.card_busy_reason("A", cardq.app_jobs()))
        self.assertIsNone(cardq.card_busy_reason("B", cardq.app_jobs()))
        self.world.jobs = {"running": [], "queued": [{"instance": "b"}]}
        self.assertIsNotNone(cardq.card_busy_reason("B", cardq.app_jobs()))

    def test_any_takes_whichever_frees(self):
        self.world.queue[8188] = ([["x"]], [])
        with mock.patch.object(cardq.subprocess, "run", lambda c: SimpleNamespace(returncode=0)):
            self.run_cli("--card", "any", "--", "x")
        self.assertEqual(self.claims()[0]["card"], 8189)
        self.assertEqual(self.sleeps, [])

    def test_quiet_holds_both_and_waits_for_both(self):
        self.world.queue[8189] = ([], [["p"]])

        def clear(n):
            self.world.queue[8189] = ([], [])

        self.on_sleep = clear
        held = {}

        def fake_run(cmd):
            held["A"], held["B"] = cardq.read_lock("A"), cardq.read_lock("B")
            return SimpleNamespace(returncode=0)

        with mock.patch.object(cardq.subprocess, "run", fake_run):
            self.run_cli("--card", "A", "--quiet", "--", "x")
        self.assertTrue(held["A"] and held["B"])
        self.assertEqual(len(self.claims()), 2)
        self.assertEqual(len(self.sleeps), 1)

    def test_live_lock_blocks_stale_lock_is_reclaimed(self):
        cardq.take_lock("A", "other", ["x"])
        info = cardq.read_lock("A")
        self.alive = {info["pid"]}
        self.assertIn("locked by other", cardq.card_busy_reason("A", cardq.app_jobs()))
        self.alive = set()
        self.assertIsNone(cardq.card_busy_reason("A", cardq.app_jobs()))
        self.assertIsNone(cardq.read_lock("A"))

    def test_no_free_when_queue_not_empty_after_run(self):
        def fake_run(cmd):
            self.world.queue[8188] = ([], [["other"]])
            return SimpleNamespace(returncode=0)

        with mock.patch.object(cardq.subprocess, "run", fake_run):
            self.run_cli("--card", "A", "--", "x")
        self.assertEqual(self.world.posts, [])

    def test_waits_for_memory(self):
        self.mem[0] = 8.0

        def more(n):
            self.mem[0] = 20.0

        self.on_sleep = more
        with mock.patch.object(cardq.subprocess, "run", lambda c: SimpleNamespace(returncode=0)):
            self.run_cli("--card", "B", "--", "x")
        self.assertEqual(len(self.sleeps), 1)

    def test_long_wait_prints_and_keeps_waiting(self):
        self.world.queue[8188] = ([["x"]], [])
        clock = [cardq.now()]

        def fake_now():
            return clock[0]

        def tick(n):
            clock[0] = clock[0] + __import__("datetime").timedelta(minutes=20)
            if n == 4:
                self.world.queue[8188] = ([], [])

        self.on_sleep = tick
        with mock.patch.object(cardq, "now", fake_now), \
                mock.patch.object(cardq.subprocess, "run", lambda c: SimpleNamespace(returncode=0)), \
                mock.patch.object(cardq, "log") as lg:
            self.run_cli("--card", "A", "--", "x")
        self.assertTrue(any("still waiting" in c.args[0] for c in lg.call_args_list))
        self.assertEqual(self.world.posts and len(self.world.posts), 1)

    def test_never_interrupts(self):
        self.world.queue[8188] = ([["x"]], [])
        self.on_sleep = lambda n: self.world.queue.__setitem__(8188, ([], [])) if n == 2 else None
        with mock.patch.object(cardq.subprocess, "run", lambda c: SimpleNamespace(returncode=0)):
            self.run_cli("--card", "A", "--", "x")
        self.assertFalse(any("interrupt" in u or "queue" in u for u, _ in self.world.posts))

    def set_card(self, letter, enabled=True, state="running"):
        self.world.gpus = [g for g in self.world.gpus if g["instance"] != letter]
        self.world.gpus.append({"instance": letter, "enabled": enabled, "state": state})

    def test_card_switched_off_in_app_is_not_waited_for(self):
        self.set_card("A", enabled=False, state="off")
        self.world.queue[8188] = ([["x"]], [])  # its queue can never drain: a hang before this change
        ran = []
        with mock.patch.object(cardq.subprocess, "run", lambda c: ran.append(c) or SimpleNamespace(returncode=0)):
            rc = self.run_cli("--card", "A", "--", "x")
        self.assertEqual(rc, cardq.EXIT_CARD_UNAVAILABLE)
        self.assertEqual(ran, [])
        self.assertEqual(self.sleeps, [])
        self.assertIsNone(cardq.read_lock("A"))
        self.assertEqual(self.claims(), [])

    def test_stopped_engine_is_free_and_runs_without_waiting(self):
        self.set_card("A", enabled=True, state="stopped")
        self.world.down.add(8188)  # its port is not answering: the engine is stopped
        with mock.patch.object(cardq.subprocess, "run", lambda c: SimpleNamespace(returncode=0)):
            rc = self.run_cli("--card", "A", "--", "x")
        self.assertEqual(rc, 0)
        self.assertEqual(self.claims()[0]["card"], 8188)
        self.assertEqual(self.sleeps, [])
        self.assertEqual(self.world.posts, [])  # nothing to free on a stopped engine

    def test_stopped_engine_is_not_refused_with_quiet(self):
        self.set_card("A", enabled=True, state="stopped")
        self.world.down.add(8188)
        with mock.patch.object(cardq.subprocess, "run", lambda c: SimpleNamespace(returncode=0)):
            rc = self.run_cli("--card", "A", "--quiet", "--", "x")
        self.assertEqual(rc, 0)
        self.assertEqual(self.sleeps, [])

    def test_stopped_engine_still_waits_for_a_live_lock(self):
        self.set_card("A", enabled=True, state="stopped")
        self.world.down.add(8188)
        cardq.take_lock("A", "other", ["x"])
        self.alive = {cardq.read_lock("A")["pid"]}
        self.assertIn("locked by other", cardq.card_busy_reason("A", cardq.app_jobs(), cardq.app_gpus()))

    def test_off_card_with_stopped_other_runs_on_the_other(self):
        self.set_card("A", enabled=False, state="off")
        self.set_card("B", enabled=True, state="stopped")
        self.world.down.add(8189)
        with mock.patch.object(cardq.subprocess, "run", lambda c: SimpleNamespace(returncode=0)):
            rc = self.run_cli("--card", "any", "--", "x")
        self.assertEqual(rc, 0)
        self.assertEqual(self.claims()[0]["card"], 8189)
        self.assertEqual(self.sleeps, [])

    def test_any_with_every_card_off_exits_without_waiting(self):
        self.set_card("A", enabled=False, state="off")
        self.set_card("B", enabled=True, state="off")
        with mock.patch.object(cardq.subprocess, "run", lambda c: self.fail("must not run")):
            rc = self.run_cli("--card", "any", "--", "x")
        self.assertEqual(rc, cardq.EXIT_CARD_UNAVAILABLE)
        self.assertEqual(self.sleeps, [])

    def test_quiet_with_one_card_off_exits_without_waiting(self):
        self.set_card("B", enabled=False, state="off")
        with mock.patch.object(cardq.subprocess, "run", lambda c: self.fail("must not run")):
            rc = self.run_cli("--card", "A", "--quiet", "--", "x")
        self.assertEqual(rc, cardq.EXIT_CARD_UNAVAILABLE)
        self.assertEqual(self.sleeps, [])

    def test_card_that_failed_is_still_waited_for(self):
        self.set_card("A", enabled=True, state="failed")
        self.world.queue[8188] = ([["x"]], [])

        def clear(n):
            self.world.queue[8188] = ([], [])

        self.on_sleep = clear
        with mock.patch.object(cardq.subprocess, "run", lambda c: SimpleNamespace(returncode=0)):
            rc = self.run_cli("--card", "A", "--", "x")
        self.assertEqual(rc, 0)
        self.assertEqual(len(self.sleeps), 1)

    def test_app_unreachable_keeps_the_old_wait(self):
        with mock.patch.object(cardq, "app_gpus", lambda: None):
            self.world.queue[8188] = ([["x"]], [])

            def clear(n):
                self.world.queue[8188] = ([], [])

            self.on_sleep = clear
            with mock.patch.object(cardq.subprocess, "run", lambda c: SimpleNamespace(returncode=0)):
                rc = self.run_cli("--card", "A", "--", "x")
        self.assertEqual(rc, 0)
        self.assertEqual(len(self.sleeps), 1)

    def test_status_is_read_only(self):
        with mock.patch("builtins.print") as pr:
            self.assertEqual(cardq.main(["status"]), 0)
        self.assertEqual(pr.call_count, 2)
        self.assertEqual(self.world.posts, [])

    def test_ultra_detail_app_job_locks_card_a_only(self):
        held = {}

        def fake_run(cmd):
            held["A"], held["B"] = cardq.read_lock("A"), cardq.read_lock("B")
            return SimpleNamespace(returncode=0)

        with mock.patch.object(cardq.subprocess, "run", fake_run):
            rc = self.run_cli("--app-job", "ultra-detail", "--", "x")
        self.assertEqual(rc, 0)
        self.assertEqual(held["A"]["pid"], os.getpid())
        self.assertIsNone(held["B"])
        self.assertEqual([c["card"] for c in self.claims()], [8188])

    def test_watch_flags_idle_lock_while_another_caller_waits(self):
        cardq.take_lock("B", "holder", ["x"])
        holder_pid = cardq.read_lock("B")["pid"]
        cardq.write_waiter(4242, "waiter", ["B"])
        self.alive = {holder_pid, 4242}
        state = {"since": {}, "flagged": set()}
        t0 = datetime(2026, 12, 28, 3, 0)
        self.assertEqual(cardq.watch_pass(state, t0), [])
        self.assertEqual(cardq.watch_pass(state, t0 + timedelta(minutes=10)), [])
        flags = cardq.watch_pass(state, t0 + timedelta(minutes=15))
        self.assertEqual(len(flags), 1)
        self.assertIn("card B", flags[0])
        self.assertIn(f"locked by holder (pid {holder_pid})", flags[0])
        self.assertEqual(cardq.watch_pass(state, t0 + timedelta(minutes=20)), [])  # logged once
        logged = cardq.stalls_path().read_text().splitlines()
        self.assertEqual(len(logged), 1)
        self.assertIn("locked by holder", logged[0])
        self.assertTrue(cardq.read_lock("B"))  # the watcher stops nothing and unlocks nothing


if __name__ == "__main__":
    unittest.main()
