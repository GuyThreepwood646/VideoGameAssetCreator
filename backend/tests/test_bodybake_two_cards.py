"""The body redraws on two cards at once (bodybake._draw_views): same result as one card, a busy second card is not
used, and a view the second card cannot finish is drawn on the job's card."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from vgac import bodybake, face, headframe, modelviews
from vgac.comfy import ComfyError
from vgac.stages import face_detail

from tests.test_bodybake import _setup
from tests.test_bodybake_updown import _three_panel_mesh

HOME, OTHER = object(), object()


class _Lease:
    def __init__(self, queue=None):
        self.client = SimpleNamespace(queue_state=self._queue)
        self.gpu, self.instance = "RTX 3080", "second"
        self.revoked, self.revoked_reason, self.ended, self.interrupted = False, "", False, False
        self._q = queue or {"queue_running": [], "queue_pending": []}

    async def _queue(self):
        return self._q

    async def end(self, interrupt=False):
        self.ended, self.interrupted = True, self.interrupted or interrupt


def _run(tmp_path, monkeypatch, sub, leases, fail_on_second=None, fail_at_home=None):
    """One clean-up body step on the three-panel figure. leases: what each borrow returns (None: no card).
    Returns (the redraws' texture, metrics, draws as (name, on the second card), the most drawn at once)."""
    (tmp_path / sub).mkdir()
    frame = headframe.HeadFrame(centre=np.array([0.0, 0.0]), eye_y=5.0, spacing=0.06, yaw_deg=0.0)
    sc, maps, kept = _setup(tmp_path / sub, monkeypatch, frame)
    mesh = _three_panel_mesh()
    monkeypatch.setattr(face, "load_mesh", lambda glb: mesh)
    kept["views"] = [SimpleNamespace(name="other")]
    monkeypatch.setattr(bodybake, "front_paint", lambda at, v, im: (np.zeros((len(at.idx), 3)), np.zeros(len(at.idx), bool)))
    monkeypatch.setattr(face_detail, "hold_card", lambda s, step, msg: asyncio.sleep(0, result=("home", None)))
    monkeypatch.setattr(bodybake.imaging, "glb_replace_images", lambda *a, **kw: None)
    sc.client = lambda inst: HOME
    given = list(leases)

    async def borrow(kind=None, avoid=None, only=None, step="", claimed=False):
        assert avoid == "home" and step == bodybake.LENT_STEP
        lease = given.pop(0) if given else None
        return (lease, "") if lease is not None else (None, "no card free")

    sc.ctx.borrow = borrow
    draws, now = [], {"n": 0, "max": 0}

    async def redraw(client, render, folder, name, **kw):
        lent = client is not HOME
        draws.append((name, lent))
        now["n"] += 1
        now["max"] = max(now["max"], now["n"])
        try:
            if not lent and fail_at_home is not None and name == fail_at_home:
                await asyncio.sleep(0.02)   # fails while the second card is still drawing
                raise ComfyError("the redraw produced no picture")
            await asyncio.sleep(0.05)
            if lent and fail_on_second is not None:
                fail_on_second(client)
            colour = (0.8, 0.3, 0.2) if "above" in name else (0.2, 0.4, 0.7) if "below" in name else (0.2, 0.7, 0.4)
            return np.where(render.mask[..., None], colour, render.image), [{"seed": 11, "seconds": 0.5, "ok": True}]
        finally:
            now["n"] -= 1

    monkeypatch.setattr(modelviews, "redraw_checked", redraw)
    saved = {}
    orig = face.save_rgb

    def spy(arr, path):
        saved[path.name] = arr.copy()
        return orig(arr, path)

    monkeypatch.setattr(face, "save_rgb", spy)
    asyncio.run(asyncio.wait_for(bodybake.run(sc, tmp_path / sub / "m.glb", maps, maps, kept, 0.0), 120))
    return saved.get("from_redraws.png"), sc.metrics["body_from_model"], draws, now["max"], kept.get("body")


def test_two_cards_draw_at_once_and_give_the_one_card_result(tmp_path, monkeypatch):
    one, m1, d1, max1, _ = _run(tmp_path, monkeypatch, "one", [])
    leases = [_Lease() for _ in range(10)]
    two, m2, d2, max2, body = _run(tmp_path, monkeypatch, "two", leases)
    assert m1["applied"] and m2["applied"]
    assert max1 == 1 and max2 == 2
    assert sorted(n for n, _ in d1) == sorted(n for n, _ in d2)
    lent = [n for n, on in d2 if on]
    assert lent and "front" not in lent                     # a group of one view is never split
    assert m2["second_card"]["views"] == lent and m1["second_card"]["views"] == []
    views = {**m2["views"], **m2["up_down"]["views"]}
    assert all(views[n]["card"] == "RTX 3080" for n in lent) and not any("card" in views[n] for n, on in d2 if not on)
    used = [lease for lease in leases if lease.ended]
    assert used and not any(lease.interrupted for lease in used)
    assert np.array_equal(one, two)
    assert len(body.redraws) == 6 and len(body.up_redraws) == 2 and len(body.down_redraws) == 2


def test_a_second_card_with_work_in_its_engine_is_handed_back(tmp_path, monkeypatch):
    busy = [_Lease({"queue_running": [["someone"]], "queue_pending": []}) for _ in range(10)]
    _, m, draws, most, _ = _run(tmp_path, monkeypatch, "busy", busy)
    assert most == 1 and not any(on for _, on in draws)
    assert "other work in its engine" in m["second_card"]["note"]
    used = [lease for lease in busy if lease.ended]
    assert used and all(not lease.interrupted for lease in used)


@pytest.mark.parametrize("how", ["engine lost", "taken back", "engine error"])
def test_a_view_the_second_card_cannot_finish_is_drawn_on_the_jobs_card(tmp_path, monkeypatch, how):
    leases = [_Lease() for _ in range(10)]

    def fail(client):
        lease = next(lease for lease in leases if lease.client is client)
        if how == "taken back":
            lease.revoked, lease.revoked_reason = True, "RTX 3080 was turned off"
            raise RuntimeError("stopped")
        if how == "engine error":
            raise ComfyError("out of memory")
        raise ConnectionRefusedError("gone")

    one, *_ = _run(tmp_path, monkeypatch, "ref", [])
    two, m, draws, _, _ = _run(tmp_path, monkeypatch, "fail", leases, fail_on_second=fail)
    assert m["applied"] and m["second_card"]["views"] == []
    assert "was drawn on the job's card" in m["second_card"]["note"]
    home = sorted(n for n, on in draws if not on)
    assert home == sorted(["front", "quarter", "quarter2", "left", "right", "back",
                           "above_front", "below_back", "above_back", "below_front"])
    assert np.array_equal(one, two)


def test_a_home_card_error_takes_the_second_cards_prompt_off_and_hands_it_back(tmp_path, monkeypatch):
    leases = [_Lease() for _ in range(10)]
    _, m, draws, _, _ = _run(tmp_path, monkeypatch, "homefail", leases, fail_at_home="quarter")
    assert m["applied"] is False and "failed" in m["why"]
    assert ("quarter2", True) in draws
    used = [lease for lease in leases if lease.ended or lease is leases[0]]
    assert all(lease.ended for lease in used) and any(lease.interrupted for lease in used)


def test_a_stop_while_the_second_cards_engine_is_asked_hands_it_back(monkeypatch):
    lease = _Lease()

    async def slow():
        await asyncio.sleep(10)

    lease.client = SimpleNamespace(queue_state=slow)
    monkeypatch.setattr(face_detail, "borrow_card", lambda sc, home, step: asyncio.sleep(0, result=(lease, "")))

    async def go():
        t = asyncio.ensure_future(bodybake._second_card(SimpleNamespace(), "home"))
        await asyncio.sleep(0.05)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t

    asyncio.run(asyncio.wait_for(go(), 30))
    assert lease.ended
