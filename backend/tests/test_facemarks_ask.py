"""The card face-landmark request (facemarks.ask): a timeout or a failed run is asked again, a real answer is kept,
and the certificate check is left on for https only.

Found 2026-12-01 in the performance audit: a single card timeout was cached as "no face" for the life of the backend,
and every picture paid for a certificate check against a plain http card.
"""

from __future__ import annotations

import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from vgac import facemarks


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    # The answer cache and the "card did not answer" notes are module state; every test starts without them.
    monkeypatch.setattr(facemarks, "_cache", {})
    monkeypatch.setattr(facemarks, "_down", {})


class _Resp:
    def __init__(self, body=None, content=b""):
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

        def post(self, url, json):
            posts.append(url)
            return _Resp({"prompt_id": f"p{len(posts)}"})

        def get(self, url, params=None):
            if url.startswith("/history/"):
                return _Resp(history_for(len(posts)))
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
