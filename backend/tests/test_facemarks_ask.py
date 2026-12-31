"""The card face-landmark request (facemarks.ask): a timeout or a failed run is asked again, a real answer is kept,
and the certificate check is left on for https only.

Found 2026-12-01 in the performance audit: a single card timeout was cached as "no face" for the life of the backend,
and every picture paid for a certificate check against a plain http card.
"""

from __future__ import annotations

import io
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from PIL import Image

from vgac import comfy, facemarks


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    # The answer cache and the "card did not answer" notes are module state; every test starts without them.
    monkeypatch.setattr(facemarks, "_cache", {})
    monkeypatch.setattr(facemarks, "_down", {})


class _Resp:
    def __init__(self, body=None, content=b"", status_code=200):
        self.status_code = status_code
        self._body = body
        self.content = content

    def raise_for_status(self):
        return None

    def json(self):
        return self._body


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("L", (4, 4), 0).save(buf, format="PNG")
    return buf.getvalue()


def _fake_httpx(monkeypatch, history_for, made, posts):
    """A stand-in for httpx: POST /prompt returns an id, GET /history answers what history_for(n) says."""

    class FakeClient:
        def __init__(self, **kw):
            made.append(kw)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, json=None, timeout=None):
            if url != "/prompt":
                return _Resp({})
            posts.append(url)
            return _Resp({"prompt_id": f"p{len(posts)}"})

        def get(self, url, params=None):
            if url.startswith("/history/"):
                return _Resp(history_for(len(posts)))
            if url == "/queue":
                return _Resp({"queue_running": [], "queue_pending": []})
            return _Resp(content=_png())

    monkeypatch.setattr(facemarks, "httpx", SimpleNamespace(Client=FakeClient))


def _img():
    return np.zeros((8, 8, 4), dtype=np.float64)


def test_a_timeout_is_not_kept_as_no_face_for_the_picture(monkeypatch, tmp_path):
    monkeypatch.setattr(facemarks, "TIMEOUT_S", -1.0)  # the card never answers in time
    clock = _clock(monkeypatch, 1000.0)
    made, posts = [], []
    _fake_httpx(monkeypatch, lambda n: {}, made, posts)  # history stays empty
    assert facemarks.ask(_img(), "http://127.0.0.1:8188", str(tmp_path)) is None
    clock["t"] += facemarks.DOWN_SECONDS + 1.0  # the card is due to be asked again
    assert facemarks.ask(_img(), "http://127.0.0.1:8188", str(tmp_path)) is None
    assert len(posts) == 2  # the same picture went to the card again, not kept as no face
    assert not list(tmp_path.glob("vgac_marks_*.png"))  # the picture sent is removed either way


def test_a_card_answer_with_no_face_is_kept(monkeypatch, tmp_path):
    monkeypatch.setattr(facemarks, "_cache", {})
    monkeypatch.setattr(facemarks, "from_masks", lambda *masks: None)  # the card ran and found no face

    def done(n):
        out = {"status": {"status_str": "success"}, "outputs": {k: {"images": [{"filename": "m.png"}]} for k in ("pa", "pb", "pc")}}
        return {f"p{n}": out}

    made, posts = [], []
    _fake_httpx(monkeypatch, done, made, posts)
    assert facemarks.ask(_img(), "http://127.0.0.1:8188", str(tmp_path)) is None
    assert facemarks.ask(_img(), "http://127.0.0.1:8188", str(tmp_path)) is None
    assert len(posts) == 1  # a real answer is not asked again


def test_certificates_are_checked_only_for_https(monkeypatch, tmp_path):
    monkeypatch.setattr(facemarks, "_cache", {})
    monkeypatch.setattr(facemarks, "TIMEOUT_S", -1.0)
    made, posts = [], []
    _fake_httpx(monkeypatch, lambda n: {}, made, posts)
    facemarks.ask(_img(), "http://127.0.0.1:8188", str(tmp_path))
    facemarks.ask(_img(), "https://card.example:8443", str(tmp_path))
    assert [kw["verify"] for kw in made] == [False, True]


def _clock(monkeypatch, start: float) -> dict:
    clock = {"t": start}
    monkeypatch.setattr(facemarks.time, "monotonic", lambda: clock["t"])
    return clock


def test_a_card_that_did_not_answer_is_skipped_for_five_minutes(monkeypatch, tmp_path):
    monkeypatch.setattr(facemarks, "_cache", {})
    monkeypatch.setattr(facemarks, "_down", {})
    monkeypatch.setattr(facemarks, "TIMEOUT_S", -1.0)
    clock = _clock(monkeypatch, 1000.0)
    made, posts = [], []
    _fake_httpx(monkeypatch, lambda n: {}, made, posts)
    base = "http://127.0.0.1:8188"
    assert facemarks.ask(_img(), base, str(tmp_path)) is None  # the first picture waits for the card and times out
    other = _img()
    other[0, 0, 0] = 0.5  # a different picture
    clock["t"] += 299.0
    assert facemarks.ask(other, base, str(tmp_path)) is None
    assert len(posts) == 1  # inside five minutes the card is not asked at all


def test_the_card_is_asked_again_after_five_minutes(monkeypatch, tmp_path):
    monkeypatch.setattr(facemarks, "_cache", {})
    monkeypatch.setattr(facemarks, "_down", {})
    monkeypatch.setattr(facemarks, "TIMEOUT_S", -1.0)
    clock = _clock(monkeypatch, 1000.0)
    made, posts = [], []
    _fake_httpx(monkeypatch, lambda n: {}, made, posts)
    base = "http://127.0.0.1:8188"
    facemarks.ask(_img(), base, str(tmp_path))
    clock["t"] += facemarks.DOWN_SECONDS + 1.0
    other = _img()
    other[0, 0, 0] = 0.5
    facemarks.ask(other, base, str(tmp_path))
    assert len(posts) == 2  # after five minutes the card is asked again


class _Card:
    """A fake ComfyUI on a clock: our prompt waits `queued` seconds in the queue, then runs for `run` seconds."""

    def __init__(self, monkeypatch, tmp_path, queued=0.0, run=1.0):
        self.queued, self.run, self.dir = queued, run, tmp_path
        self.clock = {"t": 1000.0}
        self.calls = []  # (path, json, our input files then on disk)
        self.names = []
        self.pid = None
        self.deleted = False
        self.silent = False
        self.dead_after_submit = False
        self.lose_reply = False
        self.failed = False
        self.stalls = 0
        self.old = False  # a ComfyUI without /api/jobs cancel
        monkeypatch.setattr(facemarks.time, "monotonic", lambda: self.clock["t"])
        monkeypatch.setattr(facemarks.time, "sleep", lambda s: self.clock.__setitem__("t", self.clock["t"] + 10.0))
        monkeypatch.setattr(facemarks, "from_masks", lambda *m: {"eyes": [(1, 1), (2, 1)], "mouth": (1, 2)})
        monkeypatch.setattr(facemarks, "httpx",
                            SimpleNamespace(Client=lambda **kw: self, ReadTimeout=httpx.ReadTimeout))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def _age(self):
        return self.clock["t"] - self.sent

    def _queue(self):
        pending = running = []
        if not self.deleted and self._age() < self.queued:
            pending = [[1, self.pid, {}]]
        elif not self.deleted and self._age() < self.queued + self.run:
            running = [[0, self.pid, {}]]
        return {"queue_running": running, "queue_pending": pending}

    def post(self, url, json=None, timeout=None):
        self.calls.append((url, json, list(self.dir.glob("vgac_marks_*.png"))))
        if url == "/prompt":
            self.pid, self.sent, self.deleted = json["prompt_id"], self.clock["t"], False
            self.names.append(json["prompt"]["i"]["inputs"]["image"])
            if self.lose_reply:
                raise httpx.ReadTimeout("no reply")
            return _Resp({"prompt_id": self.pid})
        if self.dead_after_submit or self.silent:
            raise httpx.ConnectError("gone")
        if url.endswith("/cancel"):
            if self.old:
                return _Resp({}, status_code=404)
            self.deleted = True
        if url == "/queue" and self._age() < self.queued:
            self.deleted = True
        return _Resp({})

    def get(self, url, params=None):
        if url == "/view":
            return _Resp(content=_png())
        if self.dead_after_submit:
            raise httpx.ConnectError("gone")
        if self.silent or self.stalls > 0:
            self.stalls -= 1
            self.clock["t"] += 15.0
            raise httpx.ReadTimeout("busy")
        if url == "/queue":
            return _Resp(self._queue())
        if self.deleted or self._age() < self.queued + self.run:
            return _Resp({})
        out = {"status": {"status_str": "error" if self.failed else "success"},
               "outputs": {k: {"images": [{"filename": "m.png"}]} for k in ("pa", "pb", "pc")}}
        return _Resp({self.pid: out})

    def paths(self):
        return [c[0] for c in self.calls]


BASE = "http://127.0.0.1:8188"


def test_a_wait_in_a_busy_queue_does_not_count_as_run_time(monkeypatch, tmp_path):
    card = _Card(monkeypatch, tmp_path, queued=300.0)
    assert facemarks.ask(_img(), BASE, str(tmp_path)) is not None
    assert card.paths() == ["/prompt"] and not facemarks._down
    assert card.pid in comfy.SENT_IDS
    assert not list(tmp_path.iterdir())


def test_past_the_queue_cap_the_prompt_is_deleted_first_and_the_card_is_not_down(monkeypatch, tmp_path):
    card = _Card(monkeypatch, tmp_path, queued=10_000.0)
    assert facemarks.ask(_img(), BASE, str(tmp_path)) is None
    assert card.paths() == ["/prompt", f"/api/jobs/{card.pid}/cancel"]
    assert len(card.calls[1][2]) == 1  # cancelled while its picture was still there
    assert not facemarks._down and not list(tmp_path.iterdir())


def test_a_run_over_its_limit_is_interrupted_and_marks_the_card_down(monkeypatch, tmp_path):
    card = _Card(monkeypatch, tmp_path, queued=100.0, run=10_000.0)
    assert facemarks.ask(_img(), BASE, str(tmp_path)) is None
    assert card.paths() == ["/prompt", f"/api/jobs/{card.pid}/cancel"]
    assert len(card.calls[1][2]) == 1
    assert BASE in facemarks._down and not list(tmp_path.iterdir())


def test_a_silent_card_is_down_and_its_picture_is_left_for_the_sweep(monkeypatch, tmp_path):
    card = _Card(monkeypatch, tmp_path)
    card.silent = True
    kept = []
    monkeypatch.setattr(facemarks.comfy_inputs, "remember", lambda data_dir, name: kept.append(name))
    assert facemarks.ask(_img(), BASE, str(tmp_path)) is None
    assert BASE in facemarks._down
    # The cancel gets no answer either, so the card may still hold the prompt.
    assert kept == card.names and [p.name for p in tmp_path.iterdir()] == card.names


def test_a_card_that_dies_is_down(monkeypatch, tmp_path):
    card = _Card(monkeypatch, tmp_path)
    card.dead_after_submit = True
    monkeypatch.setattr(facemarks.comfy_inputs, "remember", lambda data_dir, name: None)
    assert facemarks.ask(_img(), BASE, str(tmp_path)) is None
    assert BASE in facemarks._down


def test_each_call_sends_its_own_input_file(monkeypatch, tmp_path):
    card = _Card(monkeypatch, tmp_path, queued=10_000.0)
    facemarks.ask(_img(), BASE, str(tmp_path))
    facemarks.ask(_img(), BASE, str(tmp_path))
    assert len(set(card.names)) == 2


def test_a_short_silence_from_a_busy_card_is_waited_out(monkeypatch, tmp_path):
    card = _Card(monkeypatch, tmp_path)
    card.stalls = 2
    assert facemarks.ask(_img(), BASE, str(tmp_path)) is not None
    assert not facemarks._down


def test_a_failed_run_marks_the_card_down(monkeypatch, tmp_path):
    card = _Card(monkeypatch, tmp_path)
    card.failed = True
    assert facemarks.ask(_img(), BASE, str(tmp_path)) is None
    assert BASE in facemarks._down


def test_a_lost_submit_reply_still_cancels_the_prompt(monkeypatch, tmp_path):
    card = _Card(monkeypatch, tmp_path)
    card.lose_reply = True
    assert facemarks.ask(_img(), BASE, str(tmp_path)) is None
    assert card.paths() == ["/prompt", f"/api/jobs/{card.pid}/cancel"] and not list(tmp_path.iterdir())


def test_the_queue_wait_is_shared_by_the_pictures_of_one_pass(monkeypatch, tmp_path):
    card = _Card(monkeypatch, tmp_path, queued=10_000.0)
    token = facemarks.use(BASE, tmp_path)
    try:
        for _ in range(5):
            assert facemarks.ask(_img(), *facemarks._card.get()) is None
    finally:
        facemarks.done(token)
    assert card.clock["t"] - 1000.0 < facemarks.QUEUE_CAP_S + 4 * facemarks.QUEUE_MIN_S + 100.0
    assert len(card.names) == 5 and not facemarks._down


def test_a_stopped_job_stops_waiting_and_sends_nothing_more(monkeypatch, tmp_path):
    card = _Card(monkeypatch, tmp_path, queued=10_000.0)
    token = comfy.JOB_STOPPED.set(lambda: card.clock["t"] > 1020.0)
    try:
        assert facemarks.ask(_img(), BASE, str(tmp_path)) is None
        assert facemarks.ask(_img(), BASE, str(tmp_path)) is None
    finally:
        comfy.JOB_STOPPED.reset(token)
    assert card.paths() == ["/prompt", f"/api/jobs/{card.pid}/cancel"]
    assert card.clock["t"] < 1100.0 and not facemarks._down and not list(tmp_path.iterdir())


@pytest.mark.parametrize("queued, run, then", [(10_000.0, 1.0, ["/queue"]), (0.0, 10_000.0, ["/queue", "/interrupt"])])
def test_an_older_comfyui_is_interrupted_only_for_our_running_prompt(monkeypatch, tmp_path, queued, run, then):
    card = _Card(monkeypatch, tmp_path, queued=queued, run=run)
    card.old = True
    assert facemarks.ask(_img(), BASE, str(tmp_path)) is None
    assert card.paths() == ["/prompt", f"/api/jobs/{card.pid}/cancel", *then]
    assert card.calls[2][1] == {"delete": [card.pid]}
    if "/interrupt" in then:
        assert card.calls[3][1] == {"prompt_id": card.pid}
