"""PL-425: a drawn close-up refused because the image editor drew it in its own framing is lined up with the painted crop
and checked again; plain photographic close-ups have their own feature bar."""

from __future__ import annotations

from PIL import Image

from vgac.stages import face_detail as fd
from test_face_retry import _fake_source, _guard, _run
from test_face_sharper import _SC, stubbed  # noqa: F401


def _m(**k):
    base = {"feature_move": 0.01, "likeness": 0.95, "feature_score_min": 0.82, "skin_texture": 12.0, "eye_colour_shift": 1.0,
            "skin_shift": 2.0, "hair_shift": 2.0, "hair_tone_shift": 2.0, "fit_residual": None}
    return {**base, **k}


def test_the_photo_feature_bar_applies_to_plain_photographic_close_ups_only():
    assert fd.closeup_verdict(_m(), photo=True) is None
    assert fd.closeup_verdict(_m(feature_score_min=0.79), photo=True) == "features"
    assert fd.closeup_verdict(_m(), photo=False) == "features"  # painted and cartoon keep 0.85
    assert fd.closeup_verdict(_m(likeness=0.95), photo=True, guided=True) == "features"  # guided keeps 0.85


def test_a_lined_up_check_replaces_the_first_only_when_it_is_better():
    first = {"ok": False, "reason": "likeness", "likeness": 0.05, "feature_score_min": 0.3}
    assert fd.lined_up_better(first, {"ok": True, "likeness": 0.93, "feature_score_min": 0.86})
    assert fd.lined_up_better(first, {"ok": False, "reason": "likeness", "likeness": 0.88, "feature_score_min": 0.8})
    assert not fd.lined_up_better(first, {"ok": False, "likeness": 0.0, "feature_score_min": 0.2})
    assert not fd.lined_up_better(first, None)
    # a failing line-up never turns a refusal a new seed could cure into one it could not: the retries still happen
    assert not fd.lined_up_better(first, {"ok": False, "reason": "skin_colour", "likeness": 0.95, "feature_score_min": 0.9})
    assert not fd.lined_up_better(first, {"ok": False, "reason": "moved", "likeness": 0.95, "feature_score_min": 0.9})
    assert not fd.lined_up_better({"ok": True, "likeness": 0.97, "feature_score_min": 0.9}, {"ok": False, "likeness": 0.99})


def test_a_refused_draw_is_lined_up_and_used_when_that_passes(tmp_path, stubbed, monkeypatch):  # noqa: F811
    calls, glb, maps = stubbed
    _fake_source(monkeypatch)
    monkeypatch.setattr(fd, "closeup_guard", lambda *a: _guard("likeness", 0.04))
    lined_from = []

    def line_up(glb_, base, crop, drawn, dest, *a):
        lined_from.append(drawn.name)
        Image.new("RGB", (8, 8)).save(dest)
        return {**_guard(None, 0.95), "lined_up": {"score": 0.9, "scale": 0.81}}

    monkeypatch.setattr(fd, "line_up_drawn", line_up)
    res = _run(_SC(tmp_path, 2048), glb, maps)
    cu = res["metrics"]["face_detail"]["closeup"]
    assert cu["used"] and cu["draws"] == 1 and cu["file"] == "painted_head_closeup_framed.png"
    assert cu["tries"][0]["lined_up"] == {"score": 0.9, "scale": 0.81}
    assert lined_from == ["painted_head_closeup.png"]  # no margin in the faked draw: the drawn picture itself


def test_colour_refusals_are_not_lined_up_and_a_failing_line_up_never_fails_the_pass(tmp_path, stubbed, monkeypatch):  # noqa: F811
    calls, glb, maps = stubbed
    _fake_source(monkeypatch)
    seen = []
    monkeypatch.setattr(fd, "line_up_drawn", lambda *a: seen.append(a) or None)
    monkeypatch.setattr(fd, "closeup_guard", lambda *a: _guard("skin_colour", 0.97))
    _run(_SC(tmp_path, 2048), glb, maps)
    assert seen == []

    def broken(*a):
        raise ValueError("cannot frame")

    monkeypatch.setattr(fd, "line_up_drawn", broken)
    monkeypatch.setattr(fd, "closeup_guard", lambda *a: _guard("likeness", 0.1))
    (tmp_path / "b").mkdir()
    res = _run(_SC(tmp_path / "b", 2048), glb, maps)
    assert res["metrics"]["face_detail"]["closeup"]["used"] is False
