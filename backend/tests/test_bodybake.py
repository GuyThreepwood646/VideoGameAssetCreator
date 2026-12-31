"""The body texture from the built model (clean-up option body_from_model, vgac/bodybake.py), on small made-up arrays."""

from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from tests.test_srcproject import model, soft_base
from vgac import bodybake, face, facemarks, guidance, headframe, modelviews, reference, srcproject
from vgac.stages import face_detail, prep


def test_a_humanoid_clean_up_with_no_settings_runs_the_step():
    assert bodybake.wanted({}, "humanoid") and reference.stage_defaults("prep")["body_from_model"] is True
    assert not bodybake.wanted({"body_from_model": False}, "humanoid") and not bodybake.wanted({}, "prop_rigid")


def test_option_is_humanoid_only_and_explained():
    assert reference.validate_params("prep", {"body_from_model": False}, "humanoid")["body_from_model"] is False
    assert reference.validate_params("prep", {"body_from_model": True}, "humanoid")["body_from_model"] is True
    assert "body_from_model" not in reference.validate_params("prep", {"body_from_model": True}, "prop_rigid")
    assert "body_from_model" in inspect.getsource(guidance)


def test_the_step_runs_after_the_painter_and_before_the_face_pass_only_when_asked():
    src = inspect.getsource(prep._prep)
    assert src.index("srcproject.run_stage") < src.index("bodybake.run(") < src.index("headbake.run(") < src.index("face_detail.run(")
    assert src.index("bodybake.again(") < src.index("headbake.keep_head(")   # the head bake's paint goes on last
    assert "bodybake.wanted(params, sc.asset.category)" in src


# --- tone ------------------------------------------------------------------------------------------------------------


def _two_cells():
    """One colour of grey in two places 1 m apart. The picture is 20 lighter all over the first; over the second half
    of it is 25 darker and half 5 lighter, so it agrees on nothing there."""
    n = 300
    pos = np.zeros((2 * n, 3))
    pos[n:, 0] = 1.0
    built = np.tile([50.0, 0.0, 0.0], (2 * n, 1))
    paint = built.copy()
    paint[:n, 0] += 20
    paint[n:n + n // 2, 0] -= 25
    paint[n + n // 2:, 0] += 5
    return pos, built, paint, np.ones(2 * n, bool), np.zeros(2 * n), np.zeros(2 * n), 1.7


def test_a_cell_moves_only_where_the_picture_agrees_with_itself(monkeypatch):
    out, info = bodybake.tone_by_region(*_two_cells())
    move = out[:, 0] - 50
    assert info["applied"] and info["cells"] == 1
    assert move[:300].mean() == pytest.approx(20, abs=1)
    assert move[300:].mean() == pytest.approx(12.5, abs=1)          # the colour's overall move, not this cell's own
    monkeypatch.setattr(bodybake, "SURE_SHARE", 0.0)                # without the guard the mixed cell takes its middle
    assert (bodybake.tone_by_region(*_two_cells())[0][300:, 0] - 50).mean() == pytest.approx(-10, abs=1)


def test_the_head_keeps_the_builders_colour():
    pos, built, paint, seen, metal, head, height = _two_cells()
    head[:300] = 1.0
    out, _ = bodybake.tone_by_region(pos, built, paint, seen, metal, head, height)
    assert out[:300] == pytest.approx(built[:300])
    assert np.abs(out[300:] - built[300:]).max() > 1


def test_too_little_seen_leaves_the_colour():
    pos, built, paint, seen, metal, head, height = _two_cells()
    out, info = bodybake.tone_by_region(pos, built, paint, np.zeros_like(seen), metal, head, height)
    assert not info["applied"] and out is built



def test_texels_between_colour_groups_blend_their_moves(monkeypatch):
    """A smooth run of greys whose picture asks for a smoothly growing lift: each colour group moves by its own amount,
    and texels near a border between groups take a blend, so the toned run has no steps (hard groups speckled trims)."""
    n = 6000
    t = np.linspace(0.0, 1.0, n)
    pos = np.zeros((n, 3))
    built = np.stack([30 + 40 * t, np.zeros(n), np.zeros(n)], 1)
    paint = built + np.stack([20 * t, np.zeros(n), np.zeros(n)], 1)
    args = (pos, built, paint, np.ones(n, bool), np.zeros(n), np.zeros(n), 1.7)

    def worst_step() -> float:
        return float(np.abs(np.diff(bodybake.tone_by_region(*args)[0][:, 0])).max())

    soft = worst_step()
    monkeypatch.setattr(bodybake, "GROUP_SOFT", 1e-6)      # every texel all in its nearest group
    assert soft < 0.5 * worst_step()

# --- laying on the texture -------------------------------------------------------------------------------------------


def _flat_row():
    """16 texels on a plane facing the camera, one view of them all in white."""
    pos = np.stack([np.linspace(-0.4, 0.4, 16), np.zeros(16), np.zeros(16)], 1)
    atlas = SimpleNamespace(idx=np.arange(16), pos=pos, nrm=np.tile([0.0, 0.0, 1.0], (16, 1)))
    cam = face.Camera(target=np.zeros(3), yaw_deg=0.0, scale=1.0, size=64)
    mask = np.ones((64, 64), bool)
    render = modelviews.Render(cam, SimpleNamespace(z=np.full((64, 64), 1e9), mask=mask), np.zeros((64, 64, 3)), 1.0)
    return atlas, [bodybake.Redraw(render, np.ones((64, 64, 3)), mask)]


def test_the_redraws_are_laid_everywhere_but_the_head():
    atlas, redraws = _flat_row()
    base = np.zeros((4, 4, 3))
    head = np.repeat([1.0, 0.0], 8)
    out = bodybake.lay(atlas, base, redraws, head)[0].reshape(-1, 3)
    assert (out[:8] == 0).all() and out[8:] == pytest.approx(1.0)
    assert bodybake.lay(atlas, base, redraws, np.zeros(16))[0] == pytest.approx(1.0)     # no head: all painted


# --- the combine -----------------------------------------------------------------------------------------------------


def _materials():
    """A: red with fine stripes. B: flat blue."""
    x = np.arange(128)
    stripes = 0.15 * np.sign(np.sin(x * np.pi / 3))
    a = np.clip(np.tile([0.6, 0.2, 0.2], (128, 128, 1)) + stripes[None, :, None], 0, 1)
    b = np.tile([0.2, 0.3, 0.7], (128, 128, 1))
    return a, b


def test_material_comes_from_b_and_detail_from_a_only_where_trusted():
    a, b = _materials()
    trust = np.zeros((128, 128))
    trust[:, :64] = 1.0
    out = bodybake.split_combine(a, b, trust, sigma=8.0)
    mid = out[20:108]
    assert mid[:, 20:44].mean((0, 1)) == pytest.approx(b[0, 0], abs=0.08)        # B's colour, not A's red
    assert mid[:, 84:108].mean((0, 1)) == pytest.approx(b[0, 0], abs=0.02)
    assert mid[:, 20:44].std(1).mean() > 0.1                                     # A's stripes where trusted
    assert mid[:, 84:108].std(1).mean() < 0.01                                   # none where not
    assert bodybake.split_combine(a, b, np.ones_like(trust), sigma=8.0)[20:108, 84:108].std(1).mean() > 0.1


def test_another_material_is_not_trusted_and_the_same_one_is():
    a, b = _materials()
    mask = np.ones((128, 128), bool)
    assert bodybake.wrong_material(a, b, mask).mean() > 0.9
    assert bodybake.wrong_material(b, b, mask).mean() < 0.01


def test_lines_b_has_and_a_lacks_are_not_trusted():
    b = np.full((256, 256, 3), 0.5)
    b[:, 124:132] = 0.1
    mask = np.ones((256, 256), bool)
    flat = np.full((256, 256, 3), 0.5)
    assert bodybake.distrust(flat, b, mask)[128, 128] > 0.9
    assert bodybake.distrust(b, b, mask)[128, 128] < 0.1


def test_the_combine_leaves_the_head_with_a(monkeypatch):
    monkeypatch.setattr(bodybake, "COMBINE_VIEWS", [(0.0, 0.0)])
    monkeypatch.setattr(bodybake, "COMBINE_SIZE", 256)
    monkeypatch.setattr(bodybake, "TRUST_SIZE", 256)
    mesh = model()
    T = soft_base().shape[0]
    atlas = srcproject.Atlas(mesh, T)
    a = np.full((T, T, 3), 0.8)
    b = np.full((T, T, 3), 0.2)
    head = (atlas.pos[:, 1] > 0).astype(float)
    out = bodybake.combine(mesh, atlas, a, b, head)[0].reshape(-1, 3)[atlas.idx]
    assert out[head == 1] == pytest.approx(0.8, abs=0.01)
    assert out[head == 0] == pytest.approx(0.2, abs=0.02)


# --- the step --------------------------------------------------------------------------------------------------------


class _Sc:
    def __init__(self, tmp_path):
        self.dir, self.metrics, self.files = tmp_path, {}, {}
        self.version = SimpleNamespace(id="abcdef1234")
        self.ctx = SimpleNamespace(check_cancelled=lambda: None)

    def set_metrics(self, **kw):
        self.metrics.update(kw)

    def register(self, key, path):
        self.files[key] = path

    def progress(self, *a):
        pass

    def client(self, inst):
        return object()

    def prefix(self, key):
        return key

    def use_model(self, name):
        pass


def _setup(tmp_path, monkeypatch, frame):
    sc = _Sc(tmp_path)
    cut = tmp_path / "cut.png"
    Image.new("RGBA", (64, 64), (200, 100, 50, 255)).save(cut)
    tex = tmp_path / "tex.png"
    face.save_rgb(soft_base(), tex)
    monkeypatch.setattr(srcproject, "pass_picture", lambda s: cut)
    monkeypatch.setattr(face, "load_mesh", lambda glb: model())
    def head_of(mesh, views):
        assert facemarks.active(), "the eyes are looked for without a face finder"
        return frame

    monkeypatch.setattr(bodybake, "head_frame_of", head_of)
    monkeypatch.setattr(face_detail, "image_instance", lambda s: None)
    monkeypatch.setattr(bodybake, "COMBINE_VIEWS", [(0.0, 0.0)])
    monkeypatch.setattr(bodybake, "COMBINE_SIZE", 256)
    monkeypatch.setattr(bodybake, "TRUST_SIZE", 256)
    monkeypatch.setattr(modelviews, "SIZE", 256)
    return sc, {"base_color": tex}, {"views": [object()], "images": [None]}


def test_without_the_head_the_step_leaves_the_paint_and_says_why(tmp_path, monkeypatch):
    sc, maps, kept = _setup(tmp_path, monkeypatch, None)
    out = asyncio.run(bodybake.run(sc, tmp_path / "m.glb", maps, maps, {**kept, "views": [1]}, 0.0))
    assert out is maps and sc.metrics["body_from_model"]["applied"] is False and "head" in sc.metrics["body_from_model"]["why"]


def test_six_views_are_redrawn_in_order_and_the_result_is_registered(tmp_path, monkeypatch):
    frame = headframe.HeadFrame(centre=np.array([0.0, 0.0]), eye_y=5.0, spacing=0.06, yaw_deg=0.0)   # far above the quad
    sc, maps, kept = _setup(tmp_path, monkeypatch, frame)
    sc.version.params = {"body_up_down_views": False}
    kept["views"] = [SimpleNamespace(name="other")]
    monkeypatch.setattr(bodybake, "front_paint", lambda atlas, views, images: (np.zeros((len(atlas.idx), 3)), np.zeros(len(atlas.idx), bool)))
    asked = []

    async def hold(s, step, message):
        return "card", None

    async def redraw(client, render, folder, name, *, prompt, head_png, **kw):
        asked.append((name, render.camera.yaw_deg, head_png is not None))
        return render.image, [{"seed": 11, "seconds": 1.0, "ok": True}]

    async def swap(*a, **kw):
        return None

    monkeypatch.setattr(face_detail, "hold_card", hold)
    monkeypatch.setattr(modelviews, "redraw_checked", redraw)
    monkeypatch.setattr(bodybake.imaging, "glb_replace_images", lambda *a, **kw: None)
    out = asyncio.run(bodybake.run(sc, tmp_path / "m.glb", maps, maps, kept, 0.0))
    assert sc.metrics["body_from_model"]["applied"], sc.metrics["body_from_model"]
    assert asked == [("front", 0.0, True), ("quarter", 45.0, True), ("quarter2", -45.0, True), ("left", 90.0, True),
                     ("right", -90.0, True), ("back", 180.0, False)]
    assert out["base_color"] == sc.files["base_color"] and out["base_color"] != maps["base_color"]
    assert sc.metrics["body_from_model"]["card_seconds"] == 6.0 and len(kept["body"].redraws) == 6


def test_combine_by_chunks_gives_the_bytes_of_one_whole_call(monkeypatch):
    monkeypatch.setattr(bodybake, "COMBINE_VIEWS", [(-35.0, 0.0), (0.0, 0.0), (35.0, 10.0)])
    monkeypatch.setattr(bodybake, "COMBINE_SIZE", 128)
    monkeypatch.setattr(bodybake, "TRUST_SIZE", 96)
    mesh = model()
    size = 128
    atlas = srcproject.Atlas(mesh, size)
    rng = np.random.default_rng(4)
    a, b = rng.random((size, size, 3)), rng.random((size, size, 3))
    head = (atlas.pos[:, 1] > 0.35).astype(np.float64)

    def run(chunk):
        monkeypatch.setattr(srcproject, "CHUNK", chunk)
        return bodybake.combine(mesh, atlas, a, b, head)

    whole, parts = run(1 << 30), run(53)
    assert whole[0].tobytes() == parts[0].tobytes() and whole[1] == parts[1]


def test_combine_and_incremental_laydown_match_reference(tmp_path, monkeypatch):
    # 1. combine(): pre-indexed Lab, w>0 sampling, and 1-channel region render match full-array reference.
    monkeypatch.setattr(bodybake, "COMBINE_VIEWS", [(-35.0, 0.0), (0.0, 0.0), (35.0, 0.0)])
    monkeypatch.setattr(bodybake, "COMBINE_SIZE", 128)
    monkeypatch.setattr(bodybake, "TRUST_SIZE", 128)
    mesh = model()
    size = 128
    atlas = srcproject.Atlas(mesh, size)
    x, y = atlas.pos[:, 0], atlas.pos[:, 1]
    head = (y > 0.35).astype(np.float64)
    a = np.tile([0.65, 0.50, 0.42], (size, size, 1))
    b = np.tile([0.65, 0.50, 0.42], (size, size, 1))
    a.reshape(-1, 3)[atlas.idx[(x < 0.0) & (y <= 0.35)]] = [0.06, 0.06, 0.06]
    b.reshape(-1, 3)[atlas.idx[(x < 0.0) & (y <= 0.35)]] = [0.06, 0.08, 0.18]
    a.reshape(-1, 3)[atlas.idx[(x >= 0.0) & (y > 0.0) & (y <= 0.35)]] = [0.09, 0.05, 0.03]
    b.reshape(-1, 3)[atlas.idx[(x >= 0.0) & (y > 0.0) & (y <= 0.35)]] = [0.60, 0.50, 0.22]

    out, info = bodybake.combine(mesh, atlas, a, b, head)
    assert info["dark_held_share"] > 0.0 and info["region_override_share"] > 0.0

    # Unoptimized reference for _gather_trust + combine using full-image Lab and 3-channel sampling.
    centre, scale = srcproject.model_frame(mesh)
    n_tex = len(atlas.idx)
    dis_sum, wmat_sum, w_sum = np.zeros(n_tex), np.zeros(n_tex), np.zeros(n_tex)
    view_hits = np.zeros(n_tex, dtype=np.int32)
    view_samples, view_dirs, trust_maps = [], [], []
    for yaw, tilt in bodybake.COMBINE_VIEWS:
        cam1 = srcproject._camera(centre, yaw, scale, bodybake.TRUST_SIZE, tilt=tilt)
        r1 = srcproject.Raster(mesh, cam1)
        a1, b1 = srcproject.render_colour(r1, a, bg=modelviews.GREY), srcproject.render_colour(r1, b, bg=modelviews.GREY)
        dis1, wmat1 = bodybake.distrust(a1, b1, r1.mask), bodybake.wrong_material(a1, b1, r1.mask)
        trust_maps.append((np.round(np.clip(dis1, 0, 1) * 255).astype(np.uint8),
                           np.round(np.clip(wmat1, 0, 1) * 255).astype(np.uint8)))
        p, depth = cam1.project(atlas.pos)
        xi = np.clip(p[:, 0].astype(int), 0, bodybake.TRUST_SIZE - 1)
        yi = np.clip(p[:, 1].astype(int), 0, bodybake.TRUST_SIZE - 1)
        cos = cam1.cos_to_camera(atlas.nrm, atlas.pos)
        tol = 2.5 * (cam1.scale / bodybake.TRUST_SIZE) / np.maximum(np.abs(cos), 0.15)
        seen1 = ((p[:, 0] >= 0) & (p[:, 0] < bodybake.TRUST_SIZE) & (p[:, 1] >= 0) & (p[:, 1] < bodybake.TRUST_SIZE)
                 & (depth <= r1.z[yi, xi] + tol) & (cos > bodybake.COMBINE_COS_MIN))
        inside = face.erode(r1.mask, 2)
        w1 = np.where(seen1 & inside[yi, xi], np.clip(cos, 0, 1) ** 8.0, 0.0)
        samp = srcproject._sample(np.dstack([dis1, wmat1, np.zeros_like(dis1)]), p[:, 0], p[:, 1])
        dis_sum += samp[:, 0] * w1
        wmat_sum += samp[:, 1] * w1
        w_sum += w1
        hit = seen1 & inside[yi, xi] & (cos > bodybake.VIEW_HIT_COS)
        view_hits += hit.astype(np.int32)
        view_samples.append((hit, np.round(np.clip(a1[yi[hit], xi[hit]], 0, 1) * 255).astype(np.uint8)))
        view_dirs.append(cam1.basis[2])
    dis_tex = dis_sum / np.maximum(w_sum, 1e-6)
    wmat_tex = wmat_sum / np.maximum(w_sum, 1e-6)
    la_ref = bodybake._lab(a).reshape(-1, 3)[atlas.idx]
    lb_ref = bodybake._lab(b).reshape(-1, 3)[atlas.idx]
    off = head < 0.5
    dark_h = bodybake._dark_cloth_hold(la_ref, lb_ref, dis_tex, wmat_tex, off, view_hits)
    reg_h = bodybake._region_override(mesh, atlas, la_ref, dis_tex, wmat_tex, w_sum, view_hits, view_samples, view_dirs, off)
    hold_h = np.clip(np.maximum(dark_h, reg_h), 0.0, 1.0)
    if np.any(atlas.is_gut):
        hold_h[atlas.is_gut] = hold_h[atlas.src[atlas.is_gut]]
        reg_h[atlas.is_gut] = reg_h[atlas.src[atlas.is_gut]]
    flat_b = b.reshape(-1, 3).copy()
    flat_b[atlas.idx] = bodybake._rgb((lb_ref * (1.0 - hold_h[:, None]) + la_ref * hold_h[:, None])[None])[0]
    b_held = flat_b.reshape(b.shape)
    reg_tex = np.zeros(b.shape[:2], dtype=np.float64)
    reg_tex.ravel()[atlas.idx] = reg_h
    down = modelviews.Laydown(atlas, cos_min=bodybake.COMBINE_COS_MIN, edge_px=3)
    trusted, seen_w = np.zeros(n_tex), np.zeros(n_tex)
    for (yaw, tilt), (dis_u8, wmat_u8) in zip(bodybake.COMBINE_VIEWS, trust_maps):
        cam = srcproject._camera(centre, yaw, scale, bodybake.COMBINE_SIZE, tilt=tilt)
        ras = srcproject.Raster(mesh, cam)
        dis_c = np.asarray(Image.fromarray(dis_u8.astype(np.float32) / 255.0, "F").resize((bodybake.COMBINE_SIZE, bodybake.COMBINE_SIZE), Image.BILINEAR), dtype=np.float64)
        wmat_c = np.asarray(Image.fromarray(wmat_u8.astype(np.float32) / 255.0, "F").resize((bodybake.COMBINE_SIZE, bodybake.COMBINE_SIZE), Image.BILINEAR), dtype=np.float64)
        ra, rb = srcproject.render_colour(ras, a, bg=modelviews.GREY), srcproject.render_colour(ras, b_held, bg=modelviews.GREY)
        wmat_c = wmat_c * (1.0 - srcproject.render_colour(ras, np.dstack([reg_tex] * 3), bg=0.0)[..., 0])
        trust = (1.0 - dis_c) * (1.0 - wmat_c)
        mm = modelviews.mm_per_px(cam, mesh)
        img = bodybake.split_combine(ra, rb, trust, modelviews.detail_sigma(bodybake.COMBINE_SPLIT_CM, mm))
        before = down.wsum.copy()
        down.add(modelviews.Render(cam, ras, ra, mm), img)
        w = down.wsum - before
        p, _ = cam.project(atlas.pos)
        trusted += srcproject._sample(np.dstack([trust] * 3), p[:, 0], p[:, 1])[:, 0] * w
        seen_w += w
    ref_out, ref_cov = down.apply(b_held)
    ref_flat = ref_out.reshape(-1, 3).copy()
    ref_flat[atlas.idx] = ref_flat[atlas.idx] * (1 - head[:, None]) + a.reshape(-1, 3)[atlas.idx] * head[:, None]
    ref_out = ref_flat.reshape(ref_out.shape)
    assert np.allclose(out, ref_out, atol=1e-5)
    assert info["picture_detail_share"] == round(float(((trusted / np.maximum(seen_w, 1e-6)) > 0.5).mean()), 4)
    assert info["covered"] == round(float((ref_cov > 0.5).mean()), 4)

    # 2. Incremental Laydown in _run() (level + up/down) matches full lay() + lay_up_down().
    from tests.test_bodybake_updown import _three_panel_mesh

    frame = headframe.HeadFrame(centre=np.array([0.0, 0.0]), eye_y=5.0, spacing=0.06, yaw_deg=0.0)
    sc, maps, kept = _setup(tmp_path, monkeypatch, frame)
    panel_mesh = _three_panel_mesh()
    monkeypatch.setattr(face, "load_mesh", lambda glb: panel_mesh)
    kept["views"] = [SimpleNamespace(name="other")]
    monkeypatch.setattr(bodybake, "front_paint", lambda at, v, im: (np.zeros((len(at.idx), 3)), np.zeros(len(at.idx), bool)))
    monkeypatch.setattr(face_detail, "hold_card", lambda s, step, msg: asyncio.sleep(0, result=("card", None)))
    monkeypatch.setattr(bodybake.imaging, "glb_replace_images", lambda *a, **kw: None)

    async def redraw(client, render, folder, name, **kw):
        tint = np.where(render.mask[..., None], (0.8, 0.3, 0.2) if "above" in name else (0.2, 0.7, 0.4), render.image)
        return tint, [{"seed": 11, "seconds": 0.5, "ok": True}]

    monkeypatch.setattr(modelviews, "redraw_checked", redraw)
    saved: dict[str, np.ndarray] = {}
    orig_save = face.save_rgb

    def spy_save(arr, path):
        saved[path.name] = arr.copy()
        return orig_save(arr, path)

    monkeypatch.setattr(face, "save_rgb", spy_save)
    asyncio.run(bodybake.run(sc, tmp_path / "m.glb", maps, maps, kept, 0.0))

    panel_atlas = srcproject.Atlas(panel_mesh, saved["toned.png"].shape[0])
    panel_head = bodybake._head_of(frame, panel_atlas)
    ref_lvl = bodybake.lay(panel_atlas, saved["toned.png"], kept["body"].redraws, panel_head)[0]
    ref_b = bodybake.lay_up_down(panel_atlas, ref_lvl, kept["body"].up_redraws, kept["body"].down_redraws, panel_head)[0]
    assert np.allclose(saved["from_redraws.png"], ref_b, atol=1e-5)


def test_spread_on_threads_gives_the_bytes_of_the_plain_loop():
    rng = np.random.default_rng(9)
    pos, cells = rng.random((2500, 3)), rng.random((37, 3))
    vals, wts, prior = rng.random((37, 3)) * 20 - 10, rng.random(37) + 0.5, rng.random(3)
    ref = np.empty((len(pos), 3))
    for i in range(0, len(pos), 300):
        d2 = ((pos[i:i + 300, None, :] - cells[None]) ** 2).sum(-1)
        w = np.exp(-d2 / (2 * 0.2 ** 2)) * wts[None]
        ref[i:i + 300] = (w @ vals + bodybake.PRIOR * prior[None]) / (w.sum(1, keepdims=True) + bodybake.PRIOR)
    assert bodybake._spread(pos, cells, vals, wts, 0.2, prior, chunk=300).tobytes() == ref.tobytes()
