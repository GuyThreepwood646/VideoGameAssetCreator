"""Redrawing views of a built model and laying them on its texture (vgac/modelviews.py), on small made-up arrays."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from vgac import face, headframe, modelviews as mv


def scene(n=512, seed=3):
    """A guide: a blocky patterned square on the guide grey, and its mask."""
    rng = np.random.default_rng(seed)
    mask = np.zeros((n, n), bool)
    mask[64:448, 96:416] = True
    blocks = np.kron(rng.random((n // 16, n // 16)), np.ones((16, 16)))
    img = np.full((n, n, 3), mv.GREY)
    img[mask] = (0.15 + 0.4 * blocks[mask])[:, None]
    return img, mask


def test_check_passes_the_guide_itself():
    img, mask = scene()
    r = mv.check_redraw(img, img, mask, mm=1.8)
    assert r["ok"] and r["outline"] > 0.99 and r["offset_mm"] < 0.2 and r["tiles"] >= mv.MIN_TILES


def test_check_fails_moved_detail():
    img, mask = scene()
    moved = img.copy()
    moved[mask] = np.roll(img, 4, axis=1)[mask]          # same outline, detail 4 px off
    r = mv.check_redraw(img, moved, mask, mm=1.8)
    assert r["outline"] > 0.95 and r["offset_mm"] > mv.MAX_OFFSET_MM and not r["ok"]


def test_check_fails_wrong_outline():
    img, mask = scene()
    short = img.copy()
    short[380:] = mv.GREY
    r = mv.check_redraw(img, short, mask, mm=1.8)
    assert r["outline"] < mv.MIN_OUTLINE and not r["ok"]


def test_check_without_detail_judges_the_outline_alone():
    img, _ = scene()
    mask = np.zeros((512, 512), bool)
    mask[70:442, 102:410] = True                         # no square is both inside and on an edge
    flat = np.where(mask[..., None], 0.3, mv.GREY) * np.ones(3)
    r = mv.check_redraw(flat, flat, mask, mm=1.8)
    assert r["offset_mm"] is None and r["ok"]
    assert not mv.check_redraw(img, flat, mask, mm=1.8)["ok"]      # the guide's detail has gone


def test_pale_hole_is_subject_and_a_real_gap_is_not():
    img, mask = scene()
    mask = mask.copy()
    mask[300:400, 230:290] = False                       # a gap the model really has
    red = np.where(mask[..., None], img, mv.GREY)
    red[150:220, 150:220] = mv.GREY                      # a pale surface drawn in the background's grey
    got = mv.redraw_mask(red, mask)
    assert got[185, 185]
    assert not got[350, 260]
    assert mv.cutout(red, mask)[185, 185] and not mv.cutout(red, mask)[20, 20]


def test_cutout_keeps_the_core_when_the_pale_surface_reaches_the_edge():
    img, mask = scene()
    red = img.copy()
    red[64:200, 96:200] = mv.GREY                        # opens onto the outline, so hole filling cannot help
    assert not mv.redraw_mask(red, mask)[120, 140]
    assert mv.cutout(red, mask)[120, 140]


def test_keep_detail_takes_tone_from_the_guide_and_detail_from_the_redraw():
    guide = np.full((128, 128, 3), 0.3)
    red = np.full((128, 128, 3), 0.7)
    red[60:68, 60:68] = 0.9
    out = mv.keep_detail(guide, red, sigma=8.0)
    assert abs(out[10, 10, 0] - 0.3) < 0.02              # the redraw's brighter broad tone is gone
    assert out[64, 64, 0] > 0.4                          # its spot is kept
    masked = mv.keep_detail(guide, red, sigma=8.0, mask=np.zeros((128, 128), bool))
    assert np.array_equal(masked, guide)


def test_steel_lets_broad_shading_through_only_within_the_limit():
    guide = np.full((128, 128, 3), 0.5)
    for red_level in (0.53, 0.95):
        red = np.full((128, 128, 3), red_level)
        out = mv.keep_detail(guide, red, sigma=8.0, steel=np.ones((128, 128), bool))
        moved = mv._lab(out)[64, 64, 0] - mv._lab(guide)[64, 64, 0]
        wanted = mv._lab(red)[64, 64, 0] - mv._lab(guide)[64, 64, 0]
        assert moved == pytest.approx(min(wanted, mv.STEEL_LIMIT_L), abs=0.3)


def test_steel_mask_needs_grey_metal():
    guide = np.full((4, 4, 3), 0.5)
    guide[0, 0] = (0.8, 0.2, 0.2)
    metal = np.ones((4, 4))
    metal[1, 1] = 0.0
    m = mv.steel_mask(guide, metal)
    assert m[2, 2] and not m[0, 0] and not m[1, 1]


def quad(z=0.0):
    """A unit square facing +Z, with a 1:1 UV."""
    v = np.array([[-0.5, -0.5, z], [0.5, -0.5, z], [0.5, 0.5, z], [-0.5, 0.5, z]])
    return {"verts": v, "faces": np.array([[0, 1, 2], [0, 2, 3]]), "vnormals": np.tile([0.0, 0.0, 1.0], (4, 1)),
            "uv": np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])}


def texels(z=0.0, nrm=(0.0, 0.0, 1.0)):
    t = (np.arange(16) + 0.5) / 16 - 0.5
    x, y = np.meshgrid(t, t)
    pos = np.stack([x.ravel() * 0.8, y.ravel() * 0.8, np.full(256, z)], 1)
    return SimpleNamespace(idx=np.arange(256), pos=pos, nrm=np.tile(nrm, (256, 1)))


def render_of(yaw=0.0):
    cam = face.Camera(target=np.zeros(3), yaw_deg=yaw, scale=1.2, size=64)
    return mv.render_view(quad(), np.full((8, 8, 3), 0.5), cam)


def test_laydown_paints_seen_texels_and_leaves_the_rest():
    base = np.zeros((16, 16, 3))
    r = render_of()
    lay = mv.Laydown(texels())
    assert lay.add(r, np.full((64, 64, 3), 0.9)) > 0.9
    out, cover = lay.apply(base)
    assert np.allclose(out, 0.9) and cover.min() == 1.0
    out, _ = lay.apply(base, region=np.zeros(256))
    assert np.allclose(out, 0.0)
    for unseen in (texels(z=-0.3), texels(nrm=(0.0, 0.0, -1.0))):      # behind the surface; facing away
        behind = mv.Laydown(unseen)
        behind.add(r, np.full((64, 64, 3), 0.9))
        assert np.allclose(behind.apply(base)[0], 0.0)


def test_laydown_the_squarer_view_wins():
    lay = mv.Laydown(texels())
    lay.add(render_of(0.0), np.full((64, 64, 3), 1.0))
    lay.add(render_of(60.0), np.full((64, 64, 3), 0.0))
    out, _ = lay.apply(np.zeros((16, 16, 3)))
    assert out[8, 8, 0] > 0.99                           # cos 60 to the eighth is 1/256 of square on


def test_laydown_refuses_a_picture_of_another_size():
    with pytest.raises(ValueError):
        mv.Laydown(texels()).add(render_of(), np.zeros((32, 32, 3)))


def test_facing():
    n = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
    assert list(mv.facing(n)) == [1.0, 0.0, 0.0] and list(mv.facing(n, up=False)) == [0.0, 1.0, 0.0]


# Eyes 6.4 cm apart at 1.6 m, looking along +Z, the face's surface 10 cm ahead of the skull's middle.
EYES = np.array([[-0.032, 1.6, 0.0864], [0.032, 1.6, 0.0864]])


def test_long_hair_does_not_cut_the_face_off():
    rng = np.random.default_rng(1)
    skull = rng.uniform((-0.1, 1.48, -0.1), (0.1, 1.72, 0.1), (600, 3))
    hair = rng.uniform((-0.1, 1.5, -0.3), (0.1, 1.72, -0.1), (1400, 3))
    verts = np.vstack([skull, hair])
    nose = np.array([[0.0, 1.57, 0.1]])
    top = face.find_head(verts)                          # a circle round the top of the mesh leaves the face out
    assert np.hypot(nose[0, 0] - top.centre[0], nose[0, 2] - top.centre[2]) > 0.90 * top.width
    frame = headframe.head_frame(EYES, 0.0)
    assert headframe.head_region(frame, nose)[0] == 1.0


def test_head_region_fades_round_the_centre_line_and_below_the_jaw():
    f = headframe.head_frame(EYES, 0.0)
    s = 0.064
    assert f.spacing == pytest.approx(s) and f.eye_y == pytest.approx(1.6)
    assert f.centre == pytest.approx([0.0, 0.0864 - 1.35 * s])
    at = lambda r, below: headframe.head_region(f, np.array([[f.centre[0] + r * s, f.eye_y - below * s, f.centre[1]]]))[0]
    assert [at(r, 0.0) for r in (2.2, 2.55, 2.9)] == pytest.approx([1.0, 0.5, 0.0])
    assert [at(0.0, b) for b in (2.2, 2.45, 2.7)] == pytest.approx([1.0, 0.5, 0.0])


def test_head_radial_ignores_height():
    f = headframe.head_frame(EYES, 0.0)
    s = 0.064
    pos = np.array([[f.centre[0] + r * s, f.eye_y - 5.0 * s, f.centre[1]] for r in (2.2, 2.55, 2.9)])
    assert headframe.head_radial(f, pos) == pytest.approx([1.0, 0.5, 0.0])
    assert headframe.head_region(f, pos) == pytest.approx([0.0, 0.0, 0.0])
    assert headframe.head_radial(None, pos) is None


def test_the_frame_turns_with_the_face():
    a = np.radians(90.0)
    turned = EYES @ np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    f = headframe.head_frame(turned, 90.0)
    assert f.centre == pytest.approx([0.0864 - 1.35 * 0.064, 0.0], abs=1e-9)


def test_head_camera_is_framed_in_eye_spacings():
    f = headframe.head_frame(EYES, 0.0)
    cam = mv.head_camera(f, 90.0)
    assert cam.yaw_deg == 90.0 and cam.scale == pytest.approx(9.5 * 0.064)
    assert cam.target == pytest.approx([0.0, 1.6 - 1.1 * 0.064, f.centre[1]])


def test_no_eyes_means_no_frame():
    for eyes in (None, EYES[:1], np.array([EYES[0], EYES[0]]), np.full((2, 3), np.nan)):
        assert headframe.head_frame(eyes, 0.0) is None
    assert headframe.head_region(None, np.zeros((1, 3))) is None and mv.head_camera(None, 0.0) is None


def test_head_prompts():
    hair = "The hair is red."
    assert hair in mv.head_prompt("side", hair) and hair in mv.head_prompt("back", hair, ", seen from directly behind")
    assert "  " not in mv.head_prompt("side")
    with pytest.raises(ValueError):
        mv.head_prompt("top")


class FakeClient:
    """Answers each draw with the next of the given pictures."""

    def __init__(self, pictures, fail=None):
        self.pictures, self.fail = list(pictures), fail
        self.graphs, self.withdrawn = [], []

    async def stage_input(self, src, name):
        return name

    async def queue_prompt(self, graph):
        self.graphs.append(graph)
        return f"p{len(self.graphs)}"

    async def wait(self, prompt_id, **kw):
        if self.fail:
            raise self.fail
        return {"outputs": {"save": {"images": [{"filename": "a.png"}]}}}

    async def download_output(self, item, dest):
        return face.save_rgb(self.pictures.pop(0), dest)

    async def withdraw(self, prompt_id):
        self.withdrawn.append(prompt_id)


def draw(client, tmp_path, render):
    return asyncio.run(mv.redraw_checked(client, render, tmp_path, "left", prompt="p", prefix="x", staged="vgac_t",
                                         head_png=tmp_path / "head.png"))


def test_second_seed_after_a_failed_check_then_none(tmp_path):
    img, mask = scene()
    render = SimpleNamespace(camera=SimpleNamespace(size=512), image=img, mask=mask, mm_per_px=1.8)
    bad = np.full_like(img, mv.GREY)
    client = FakeClient([bad, img])
    got, tries = draw(client, tmp_path, render)
    assert got is not None and [t["seed"] for t in tries] == [11, 12] and [t["ok"] for t in tries] == [False, True]
    assert client.graphs[0]["ks"]["inputs"]["seed"] == 11 and client.graphs[0]["pos"]["inputs"]["image2"]
    got, tries = draw(FakeClient([bad, bad]), tmp_path, render)
    assert got is None and len(tries) == 2


def test_a_stopped_draw_takes_its_prompt_off_the_card(tmp_path):
    img, mask = scene()
    client = FakeClient([], fail=RuntimeError("stopped"))
    render = SimpleNamespace(camera=SimpleNamespace(size=512), image=img, mask=mask, mm_per_px=1.8)
    with pytest.raises(RuntimeError):
        draw(client, tmp_path, render)
    assert client.withdrawn == ["p1"]


def test_laydown_add_filters_zero_weight_texels_with_identical_output(monkeypatch):
    from vgac import srcproject as sp

    rng = np.random.default_rng(7)
    r = render_of(20.0)
    pic = rng.random((64, 64, 3))
    # Mix front-facing seen texels, back-facing texels, and out-of-frame texels so most weights are zero.
    pos = np.vstack([texels().pos, texels(z=-0.5).pos, texels().pos + np.array([2.0, 0.0, 0.0])])
    nrm = np.vstack([texels().nrm, texels(nrm=(0.0, 0.0, -1.0)).nrm, texels().nrm])
    atlas = SimpleNamespace(idx=np.arange(len(pos)), pos=pos, nrm=nrm)
    mask = np.zeros((64, 64), bool)
    mask[10:45, 12:48] = True

    sampled_lengths: list[int] = []
    orig_sample_at = sp._sample_at

    def tracked_sample_at(flat, h, w, x, y):
        sampled_lengths.append(len(x))
        return orig_sample_at(flat, h, w, x, y)

    monkeypatch.setattr(sp, "_sample_at", tracked_sample_at)
    lay = mv.Laydown(atlas)
    share = lay.add(r, pic, mask=mask)
    assert len(sampled_lengths) == 1 and 0 < sampled_lengths[0] < len(pos) // 2

    # Unfiltered reference computation across all texels.
    cam, n = r.camera, r.camera.size
    p, depth = cam.project(atlas.pos)
    xi, yi = np.clip(p[:, 0].astype(int), 0, n - 1), np.clip(p[:, 1].astype(int), 0, n - 1)
    cos = cam.cos_to_camera(atlas.nrm, atlas.pos)
    tol = 2.5 * (cam.scale / n) / np.maximum(np.abs(cos), 0.15)
    seen = ((p[:, 0] >= 0) & (p[:, 0] < n) & (p[:, 1] >= 0) & (p[:, 1] < n)
            & (depth <= r.raster.z[yi, xi] + tol) & (cos > lay.cos_min))
    inside = face.erode(mask, lay.edge_px)
    w = np.where(seen & inside[yi, xi], np.clip(cos, 0, 1) ** lay.power, 0.0)
    ref_acc = orig_sample_at(pic.reshape(-1, 3), *pic.shape[:2], p[:, 0], p[:, 1]) * w[:, None]
    assert np.allclose(lay.acc, ref_acc, atol=1e-12)
    assert np.allclose(lay.wsum, w, atol=1e-12)
    assert share == pytest.approx(float((w > 0.05).mean()))

    # Zero seen texels skips the lookup entirely.
    empty = mv.Laydown(texels(nrm=(0.0, 0.0, -1.0)))
    assert empty.add(r, pic, mask=mask) == 0.0 and len(sampled_lengths) == 1


def test_laydown_add_by_chunks_gives_the_bytes_of_one_whole_call(monkeypatch):
    from vgac import srcproject as sp

    rng = np.random.default_rng(11)
    r = render_of(20.0)
    pic = rng.random((64, 64, 3))
    pos = np.vstack([texels().pos, texels(z=-0.5).pos, texels().pos + np.array([0.3, 0.1, 0.0])])
    nrm = np.vstack([texels().nrm, texels(nrm=(0.0, 0.0, -1.0)).nrm, texels(nrm=(0.6, 0.0, 0.8)).nrm])
    atlas = SimpleNamespace(idx=np.arange(len(pos)), pos=pos, nrm=nrm)

    def laid(chunk):
        monkeypatch.setattr(sp, "CHUNK", chunk)
        lay = mv.Laydown(atlas)
        share = lay.add(r, pic)
        lay.add(r, pic[::-1].copy())
        return lay, share

    whole, s0 = laid(1 << 30)
    parts, s1 = laid(37)
    assert s0 == s1 and whole.acc.tobytes() == parts.acc.tobytes() and whole.wsum.tobytes() == parts.wsum.tobytes()


def test_redraw_caches_head_png_upload_across_views(tmp_path):
    guide = face.save_rgb(np.full((16, 16, 3), 0.5), tmp_path / "guide.png")
    head = face.save_rgb(np.full((16, 16, 3), 0.7), tmp_path / "head.png")

    class RecordingClient(FakeClient):
        def __init__(self):
            super().__init__([np.full((16, 16, 3), 0.6)] * 5)
            self.base_url = "http://127.0.0.1:8188"
            self.staged_calls: list[tuple[object, str]] = []

        async def stage_input(self, src, name):
            self.staged_calls.append((src, name))
            return name

    client = RecordingClient()
    for view in ("front", "quarter", "left"):
        asyncio.run(mv.redraw(client, guide, tmp_path / f"out_{view}.png", prompt="p", seed=11,
                              prefix=f"x/{view}", staged=f"vgac_v_{view}", head_png=head, size=16))

    head_uploads = [c for c in client.staged_calls if c[0] == head]
    assert len(head_uploads) == 1
    assert [g["pos"]["inputs"]["image2"] for g in client.graphs] == [["sc2", 0]] * 3
    assert all(g["img2"]["inputs"]["image"] == "vgac_v_front_head.png" for g in client.graphs)
    assert all(g["negr"]["class_type"] == "ConditioningZeroOut" and "neg" not in g for g in client.graphs)

    # Switching server URL invalidates the cache so the new card gets the head image.
    client.base_url = "http://127.0.0.1:8189"
    asyncio.run(mv.redraw(client, guide, tmp_path / "out_right.png", prompt="p", seed=11,
                          prefix="x/right", staged="vgac_v_right", head_png=head, size=16))
    assert len([c for c in client.staged_calls if c[0] == head]) == 2


def test_full_size_references_keep_order_and_leave_1024_alone():
    from vgac.graphs.qwen_edit import compose_graph

    plain = compose_graph(["a.png", "b.png"], "p", 1, "x", 1024, 1024, zero_negative=True)
    assert compose_graph(["a.png", "b.png"], "p", 1, "x", 1024, 1024, zero_negative=True, ref_size=1024) == plain
    g = compose_graph(["a.png", "b.png"], "p", 1, "x", 1536, 1536, zero_negative=True, ref_size=1536)
    assert g["sc"]["inputs"]["megapixels"] == 2.25 and g["sc2"]["inputs"]["megapixels"] == 1.0
    assert "vae" not in g["pos"]["inputs"]
    assert g["enc1"]["inputs"]["pixels"] == ["sc", 0] and g["enc2"]["inputs"]["pixels"] == ["sc2", 0]
    assert g["ref1"]["inputs"]["conditioning"] == ["pos", 0] and g["ref2"]["inputs"]["conditioning"] == ["ref1", 0]
    assert g["posr"]["inputs"]["conditioning"] == ["ref2", 0]


def test_larger_redraw_is_checked_at_1024():
    import numpy as np

    from vgac import modelviews as mv

    mask = np.zeros((1536, 1536), bool)
    mask[300:1200, 450:1050] = True
    pic = np.where(mask[..., None], np.array([0.3, 0.3, 0.3]), mv.GREY)
    result = mv.check_redraw(pic, pic, mask, 1.0)
    assert result["ok"] and result["outline"] > 0.99
    assert mv.px(6, 1536) == 9 and mv.px(6, 1024) == 6
