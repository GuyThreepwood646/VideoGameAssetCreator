"""Targeted tests for X4 (W14: views from above and below) in vgac/bodybake.py."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_bodybake import _setup
from vgac import bodybake, face, headframe, modelviews, srcproject


def _three_panel_mesh() -> dict[str, np.ndarray]:
    """Three disjoint quads in distinct UV regions: top (+Y up), bottom (-Y down), and front (+Z level)."""
    def quad(pts: list[list[float]], u0: float, v0: float, du: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        verts = np.array(pts, dtype=np.float64)
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        uv = np.array([[u0, v0], [u0 + du, v0], [u0 + du, v0 + du], [u0, v0 + du]], dtype=np.float64)
        return verts, faces, uv

    parts = [
        quad([[-0.4, 0.4, -0.4], [-0.4, 0.4, 0.4], [0.4, 0.4, 0.4], [0.4, 0.4, -0.4]], 0.05, 0.60),   # up-facing (+Y)
        quad([[-0.4, -0.4, -0.4], [0.4, -0.4, -0.4], [0.4, -0.4, 0.4], [-0.4, -0.4, 0.4]], 0.35, 0.60),  # down-facing (-Y)
        quad([[-0.4, -0.2, 0.4], [0.4, -0.2, 0.4], [0.4, 0.2, 0.4], [-0.4, 0.2, 0.4]], 0.65, 0.60),   # level (+Z)
    ]
    verts = np.concatenate([p[0] for p in parts])
    faces = np.concatenate([p[1] + sum(len(q[0]) for q in parts[:i]) for i, p in enumerate(parts)])
    uv = np.concatenate([p[2] for p in parts])
    return {"verts": verts, "faces": faces, "uv": uv, "vnormals": face.smooth_normals(verts, faces)}


def _up_down_renders(mesh: dict[str, np.ndarray], size: int = 128) -> tuple[srcproject.Atlas, list[bodybake.Redraw], list[bodybake.Redraw]]:
    atlas = srcproject.Atlas(mesh, size)
    base = np.full((size, size, 3), 0.25)
    up_redraws, down_redraws = [], []
    for name, cam, is_up in bodybake.up_down_cameras(mesh, 0.0):
        cam_small = face.Camera(cam.target, cam.yaw_deg, cam.scale, size, cam.tilt_deg, cam.lens_mm)
        render = modelviews.render_view(mesh, base, cam_small)
        pic = np.tile([0.85, 0.20, 0.20] if is_up else [0.20, 0.45, 0.90], (size, size, 1))
        red = bodybake.Redraw(render, pic, render.mask)
        (up_redraws if is_up else down_redraws).append(red)
    return atlas, up_redraws, down_redraws


def test_up_facing_texels_receive_above_views_only():
    mesh = _three_panel_mesh()
    atlas, up_redraws, down_redraws = _up_down_renders(mesh)
    base = np.full((128, 128, 3), 0.25)
    head = np.zeros(len(atlas.idx))

    out, up_cov, down_cov = bodybake.lay_up_down(atlas, base, up_redraws, down_redraws, head)
    tex = out.reshape(-1, 3)[atlas.idx]
    up_mask = (atlas.nrm[:, 1] > 0.9) & ~atlas.is_gut
    up_core = up_mask & (np.abs(atlas.pos[:, 0]) < 0.30) & (np.abs(atlas.pos[:, 2]) < 0.30)
    down_mask = (atlas.nrm[:, 1] < -0.9) & ~atlas.is_gut
    down_core = down_mask & (np.abs(atlas.pos[:, 0]) < 0.30) & (np.abs(atlas.pos[:, 2]) < 0.30)

    assert (up_cov[up_core] > 0.9).all()
    assert (down_cov[up_mask] == 0.0).all()
    assert tex[up_core].mean(0) == pytest.approx([0.85, 0.20, 0.20], abs=0.02)
    assert tex[down_core].mean(0) == pytest.approx([0.20, 0.45, 0.90], abs=0.02)


def test_down_facing_texels_receive_below_views_only():
    mesh = _three_panel_mesh()
    atlas, up_redraws, down_redraws = _up_down_renders(mesh)
    base = np.full((128, 128, 3), 0.25)
    head = np.zeros(len(atlas.idx))

    # Passing only below views leaves up-facing texels untouched while painting down-facing texels.
    out, up_cov, down_cov = bodybake.lay_up_down(atlas, base, [], down_redraws, head)
    tex = out.reshape(-1, 3)[atlas.idx]
    up_mask = (atlas.nrm[:, 1] > 0.9) & ~atlas.is_gut
    down_core = (atlas.nrm[:, 1] < -0.9) & ~atlas.is_gut & (np.abs(atlas.pos[:, 0]) < 0.30) & (np.abs(atlas.pos[:, 2]) < 0.30)

    assert (up_cov == 0.0).all()
    assert (down_cov[down_core] > 0.9).all()
    assert (down_cov[up_mask] == 0.0).all()
    assert tex[up_mask] == pytest.approx(0.25, abs=1e-6)
    assert tex[down_core].mean(0) == pytest.approx([0.20, 0.45, 0.90], abs=0.02)
    assert np.all(up_redraws[0].render.camera.tilt_deg == 50.0)


def test_head_region_and_level_only_texels_stay_untouched():
    mesh = _three_panel_mesh()
    atlas, up_redraws, down_redraws = _up_down_renders(mesh)
    base = np.full((128, 128, 3), 0.25)
    # Mark right half of the up-facing quad as head.
    head = ((atlas.nrm[:, 1] > 0.9) & (atlas.pos[:, 0] > 0.05)).astype(np.float64)

    out, up_cov, down_cov = bodybake.lay_up_down(atlas, base, up_redraws, down_redraws, head)
    tex = out.reshape(-1, 3)[atlas.idx]
    level_mask = (np.abs(atlas.nrm[:, 1]) < 0.1) & ~atlas.is_gut
    head_up_mask = (head > 0.5) & ~atlas.is_gut
    body_up_mask = (atlas.nrm[:, 1] > 0.9) & (atlas.pos[:, 0] < -0.05) & ~atlas.is_gut

    assert (up_cov[level_mask] == 0.0).all() and (down_cov[level_mask] == 0.0).all()
    assert tex[level_mask] == pytest.approx(0.25, abs=1e-6)
    assert (up_cov[head_up_mask] == 0.0).all()
    assert tex[head_up_mask] == pytest.approx(0.25, abs=1e-6)
    assert tex[body_up_mask].mean(0) == pytest.approx([0.85, 0.20, 0.20], abs=0.02)


def test_body_up_down_views_runs_by_default_and_skips_when_disabled(tmp_path, monkeypatch):
    mesh = _three_panel_mesh()
    frame = headframe.HeadFrame(centre=np.array([0.0, 0.0]), eye_y=5.0, spacing=0.06, yaw_deg=0.0)
    (tmp_path / "on").mkdir(parents=True, exist_ok=True)
    sc_on, maps_on, kept_on = _setup(tmp_path / "on", monkeypatch, frame)
    monkeypatch.setattr(face, "load_mesh", lambda glb: mesh)
    monkeypatch.setattr(bodybake, "front_paint", lambda atlas, views, images: (np.zeros((len(atlas.idx), 3)), np.zeros(len(atlas.idx), bool)))
    monkeypatch.setattr(bodybake.imaging, "glb_replace_images", lambda *a, **kw: None)

    async def hold(s, step, message):
        return "card", None

    monkeypatch.setattr("vgac.stages.face_detail.hold_card", hold)

    asked_on = []

    async def redraw_on(client, render, folder, name, *, prompt, head_png, **kw):
        asked_on.append((name, render.camera.yaw_deg, render.camera.tilt_deg, head_png is not None))
        if name == "below_back":
            return None, [{"seed": 11, "seconds": 1.0, "ok": False}, {"seed": 12, "seconds": 1.0, "ok": False}]
        return render.image, [{"seed": 11, "seconds": 1.0, "ok": True}]

    kept_on["views"] = [SimpleNamespace(name="other")]
    monkeypatch.setattr(modelviews, "redraw_checked", redraw_on)
    asyncio.run(bodybake.run(sc_on, tmp_path / "on" / "m.glb", maps_on, maps_on, kept_on, 0.0))

    assert [(n, t, h) for n, _, t, h in asked_on[-4:]] == [
        ("above_front", 50.0, False),
        ("below_back", -50.0, False),
        ("above_back", 50.0, False),
        ("below_front", -50.0, False),
    ]
    ud = sc_on.metrics["body_from_model"]["up_down"]
    assert ud["applied"] is True and ud["views_passed"] == 3
    assert ud["up_covered"] > 0.8 and ud["down_covered"] > 0.4
    assert len(kept_on["body"].up_redraws) == 2 and len(kept_on["body"].down_redraws) == 1

    # again() replays stored up/down redraws cleanly after relayout.
    replayed = tmp_path / "on" / "painted.png"
    face.save_rgb(np.full((128, 128, 3), 0.25), replayed)
    asyncio.run(bodybake.again(tmp_path / "on" / "m.glb", maps_on["base_color"], replayed, kept_on["body"]))
    assert replayed.is_file()

    # body_up_down_views=False skips cleanly without extra redraws.
    (tmp_path / "off").mkdir(parents=True, exist_ok=True)
    sc_off, maps_off, kept_off = _setup(tmp_path / "off", monkeypatch, frame)
    sc_off.version.params = {"body_up_down_views": False}
    kept_off["views"] = [SimpleNamespace(name="other")]
    asked_off = []

    async def redraw_off(client, render, folder, name, **kw):
        asked_off.append(name)
        return render.image, [{"seed": 11, "seconds": 1.0, "ok": True}]

    monkeypatch.setattr(modelviews, "redraw_checked", redraw_off)
    asyncio.run(bodybake.run(sc_off, tmp_path / "off" / "m.glb", maps_off, maps_off, kept_off, 0.0))

    assert len(asked_off) == 6
    ud_off = sc_off.metrics["body_from_model"]["up_down"]
    assert ud_off["applied"] is False and ud_off["views_passed"] == 0 and ud_off["why"] == "turned off"
    assert kept_off["body"].up_redraws == [] and kept_off["body"].down_redraws == []
