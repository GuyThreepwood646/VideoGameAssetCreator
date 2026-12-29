"""The head-and-front painter limits (clean-up option head_front_limits, srcproject.limit_head_front)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from vgac import face, reference, srcproject


def _view(name: str, zone: np.ndarray | None = None) -> SimpleNamespace:
    return SimpleNamespace(name=name, cam=None, cos_cut=srcproject.COS_CUT, zone_img=zone)


def test_head_front_limits_knob_is_humanoid_only_and_on_by_default():
    knob = next(p for p in reference.STAGE_SCHEMAS["prep"] if p["name"] == "head_front_limits")
    assert knob["default"] is True
    v_hum = reference.validate_params("prep", {"head_front_limits": False}, "humanoid")
    assert v_hum["head_front_limits"] is False
    on = reference.validate_params("prep", {"head_front_limits": True}, "humanoid")
    assert on["head_front_limits"] is True
    v_prop = reference.validate_params("prep", {"head_front_limits": True}, "prop_rigid")
    assert "head_front_limits" not in v_prop


def test_front_pictures_cut_at_55_degrees_and_other_views_keep_their_cut(monkeypatch):
    views = [_view("front"), _view("picture"), _view("source"), _view("back"), _view(srcproject.HEAD_VIEW)]
    srcproject.limit_head_front(views, {"verts": np.zeros((1, 3)), "faces": np.zeros((0, 3), int)}, head_limit=False)
    cut = math.cos(math.radians(55.0))
    assert views[0].cos_cut == pytest.approx(cut)
    assert views[1].cos_cut == pytest.approx(cut)
    assert views[2].cos_cut == pytest.approx(cut)
    assert views[3].cos_cut == srcproject.COS_CUT
    assert views[4].cos_cut == srcproject.COS_CUT


# Eyes 0.064 apart at height 1.6, seen from the front (headframe places the skull's centre line behind them).
EYES = np.array([[-0.032, 1.6, 0.10], [0.032, 1.6, 0.10]])
S_EYE = 0.064


def _fake_head(monkeypatch, pos):
    """A 1 x 4 row of texels for painting, and a 9 x 9 raster for the eyes, which sit at pixels (2, 4) and (6, 4)."""
    eyes_pos = np.zeros((9, 9, 3))
    eyes_pos[:, :5] = EYES[0]
    eyes_pos[:, 5:] = EYES[1]
    monkeypatch.setattr(srcproject, "head_points", lambda img: np.array([[2.0, 4.0], [6.0, 4.0], [4.0, 6.0]]))
    monkeypatch.setattr(face, "view_raster", lambda mesh, cam: {"tri": np.zeros((9, 9), int), "cam": cam})
    calls = []
    monkeypatch.setattr(face, "interpolate",
                        lambda verts, faces, ras: (calls.append(1), eyes_pos if len(calls) == 1 else pos)[1])


def _head_view(name):
    v = _view(name, np.ones((1, 4)))
    v.cam, v.pic_aligned = SimpleNamespace(yaw_deg=0.0), None
    return v


MESH = {"verts": np.zeros((1, 3)), "faces": np.zeros((0, 3), int)}


def test_every_head_picture_is_held_to_the_head(monkeypatch):
    cz = 0.10 - 1.35 * S_EYE
    pos = np.array([[[0.0, 1.6, cz], [0.0, 1.6, cz + 1.8 * S_EYE], [3.5 * S_EYE, 1.6, cz], [0.0, 1.3, cz]]])  # the last is far lower, on the axis
    _fake_head(monkeypatch, pos)
    head, quarter = _head_view(srcproject.HEAD_VIEW), _head_view(f"{srcproject.HEAD_VIEW}_quarter")
    record = srcproject.limit_head_front([head, quarter], MESH, front_limit=False)
    assert record["applied"] and record["eye_spacing_m"] == pytest.approx(S_EYE)
    for v in (head, quarter):
        assert v.zone_img[0] == pytest.approx([1.0, 1.0, 0.0, 1.0])


def test_without_eyes_the_head_pictures_are_left_and_the_record_says_why(monkeypatch):
    head = _head_view(srcproject.HEAD_VIEW)
    monkeypatch.setattr(srcproject, "head_points", lambda img: None)
    record = srcproject.limit_head_front([head], MESH, front_limit=False)
    assert record["applied"] is False and "eyes" in record["why"]
    assert (head.zone_img == 1.0).all()
    quarter = _head_view(f"{srcproject.HEAD_VIEW}_quarter")
    record = srcproject.limit_head_front([quarter], MESH, front_limit=False)
    assert record["applied"] is False
    assert (quarter.zone_img == 1.0).all()


def test_apply_files_passes_the_option_on_to_paint(monkeypatch, tmp_path):
    from pathlib import Path

    seen = {}

    def spy_paint(mesh, tex, picture, turnaround=None, **kw):
        seen.update(kw)
        return {"applied": False, "base_color": tex, "reason": "spy", "metrics": {}}

    monkeypatch.setattr(face, "load_mesh", lambda glb: {"verts": np.zeros((1, 3)), "faces": np.zeros((0, 3), int)})
    monkeypatch.setattr(face, "read_rgb", lambda p: np.zeros((4, 4, 3)))
    monkeypatch.setattr(srcproject, "paint", spy_paint)
    base = tmp_path / "base.png"
    srcproject.apply_files("m.glb", base, "pic.png", None, tmp_path / "out.png", head_front_limits=True)
    assert seen["head_front_limits"] is True
    srcproject.apply_files("m.glb", base, "pic.png", None, tmp_path / "out.png")
    assert seen["head_front_limits"] is False


def test_the_clean_up_stage_reads_the_option_from_its_params():
    import inspect

    src = inspect.getsource(srcproject)
    assert 'head_front_limits=(params.get("head_front_limits") is not False' in src


def test_paint_calls_the_limits_only_when_the_option_is_on(monkeypatch):
    from tests.test_srcproject import model, picture, soft_base, SIZE

    calls = []
    real = srcproject.limit_head_front
    monkeypatch.setattr(srcproject, "limit_head_front", lambda views, mesh, **kw: (calls.append(kw), real(views, mesh, **kw)))
    srcproject.paint(model(), soft_base(), picture(), mode="off", size=SIZE, picture_yaws=[0.0])
    assert calls == []
    srcproject.paint(model(), soft_base(), picture(), mode="off", size=SIZE, picture_yaws=[0.0], head_front_limits=True)
    both = {"head_limit": True, "front_limit": True}
    assert calls == [both]
    srcproject.paint(model(), soft_base(), picture(), mode="off", size=SIZE, picture_yaws=[0.0], front_limit=True)
    assert calls == [both, {"head_limit": False, "front_limit": True}]


def test_the_front_limit_alone_leaves_the_head_pictures_as_they_were(monkeypatch):
    monkeypatch.setattr(srcproject, "head_points", lambda img: pytest.fail("the eyes are not looked for"))
    head_view, front = _head_view(srcproject.HEAD_VIEW), _view("front")
    assert srcproject.limit_head_front([head_view, front], MESH, head_limit=False) is None
    assert (head_view.zone_img == 1.0).all()
    assert front.cos_cut == pytest.approx(math.cos(math.radians(55.0)))


def test_the_head_limit_alone_leaves_the_front_pictures_as_they_were(monkeypatch):
    monkeypatch.setattr(srcproject, "head_points", lambda img: None)
    front = _view("front")
    srcproject.limit_head_front([front, _head_view(srcproject.HEAD_VIEW)], MESH, front_limit=False)
    assert front.cos_cut == srcproject.COS_CUT
