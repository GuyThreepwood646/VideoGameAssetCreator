"""cardq lock handling when another process holds the lock file (PermissionError on Windows).

Uses a fake lock file in a temporary CARDQ_ROOT; the live bakeoff/cards locks are never touched.

Run: python -m unittest tools.test_cardq_reclaim  (from the repo root)
"""
import errno
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardq  # noqa: E402


class StaleLockReclaimTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = mock.patch.dict(os.environ, {"CARDQ_ROOT": self.tmp.name})
        env.start()
        self.addCleanup(env.stop)
        self.sleeps = []
        for p in [
            mock.patch.object(cardq, "sleep", self.sleeps.append),
            mock.patch.object(cardq, "pid_alive", lambda pid: False),  # the holder is gone
        ]:
            p.start()
            self.addCleanup(p.stop)
        self.lock = cardq.lock_path("A")
        self.lock.parent.mkdir(parents=True, exist_ok=True)
        self.lock.write_text(json.dumps({"pid": 4242, "session": "dead-session", "command": [], "since": "x"}))
        self.real_unlink = Path.unlink

    def failing_unlink(self, times):
        """Patch Path.unlink so removing the lock file raises PermissionError the first `times` calls."""
        calls = {"n": 0}

        def fake(path, *args, **kwargs):
            if Path(path) == self.lock and calls["n"] < times:
                calls["n"] += 1
                raise PermissionError(errno.EACCES, "lock file held by another process", str(path))
            return self.real_unlink(path, *args, **kwargs)

        return mock.patch.object(Path, "unlink", fake)

    def test_reclaim_retries_past_permission_error(self):
        with self.failing_unlink(times=2):
            self.assertIsNone(cardq.live_lock("A"))
        self.assertFalse(self.lock.exists())
        self.assertEqual(len(self.sleeps), 2)  # back-off between the retries

    def test_persistent_permission_error_reports_busy_without_raising(self):
        with self.failing_unlink(times=10_000):
            holder = cardq.live_lock("A")
        self.assertIsNotNone(holder)  # treated as busy; the poll loop looks again
        self.assertTrue(self.lock.exists())

    def test_take_lock_permission_error_is_a_busy_result(self):
        with mock.patch.object(cardq.os, "open", side_effect=PermissionError(errno.EACCES, "held")):
            self.assertFalse(cardq.take_lock("A", "me", ["x"]))

    def test_release_permission_error_does_not_raise(self):
        self.lock.unlink()
        self.assertTrue(cardq.take_lock("A", "me", ["x"]))  # lock now holds this process's pid
        with self.failing_unlink(times=10_000):
            cardq.release_lock("A")  # must not crash cardq.cmd_run's cleanup


if __name__ == "__main__":
    unittest.main()
