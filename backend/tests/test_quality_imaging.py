import json

import numpy as np
from PIL import Image

from vgac import imaging, quality
from vgac.graphs.material import derive_maps, make_seamless, seam_error
from vgac.stages.export import lod_list, parse_lods


def _rgba(path, w=64, h=64, box=(16, 8, 48, 56), colour=(200, 50, 50)):
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for x in range(box[0], box[2]):
        for y in range(box[1], box[3]):
            im.putpixel((x, y), colour + (255,))
    im.save(path)
    return path


def test_silhouette_iou_and_alignment(tmp_path):
    a = _rgba(tmp_path / "a.png")
    b = _rgba(tmp_path / "b.png", box=(10, 10, 54, 54))
    sa, sb = imaging.silhouette(a, 64), imaging.silhouette(b, 64)
    assert imaging.iou(sa, sa) == 1.0
    assert 0.0 < imaging.iou(sa, sb) <= 1.0
    refs = {"front": sa, "left": sb, "back": sa, "right": sb}
    rendered = {yaw: (sa if yaw in (0, 180) else sb) for yaw in range(0, 360, 15)}
    best = imaging.best_alignment(refs, rendered)
    assert best["mean"] == 1.0 and best["offset"] == 0
    stats = imaging.alpha_bbox(a)
    assert stats["width"] == 32 and stats["height"] == 48 and not stats["empty"]
    assert imaging.mirror_iou(a, a) > 0.99


def test_histograms_and_masks(tmp_path):
    a = _rgba(tmp_path / "a.png")
    b = _rgba(tmp_path / "b.png", colour=(50, 50, 200))
    assert imaging.histogram_distance(imaging.colour_histogram(a), imaging.colour_histogram(a)) == 0.0
    assert imaging.histogram_distance(imaging.colour_histogram(a), imaging.colour_histogram(b)) > 0.9
    white = imaging.white_composite(a)
    assert Image.open(white).getpixel((0, 0)) == (255, 255, 255)
    mask = Image.new("L", (64, 64), 0)
    for x in range(32, 64):
        for y in range(64):
            mask.putpixel((x, y), 255)
    mask.save(tmp_path / "m.png")
    out = imaging.apply_mask(a, b, tmp_path / "m.png", tmp_path / "out.png")
    o = Image.open(out)
    assert o.getpixel((20, 20))[:3] == (200, 50, 50) and o.getpixel((40, 20))[:3] == (50, 50, 200)
    sheet = imaging.contact_sheet([a, b], tmp_path / "sheet.png", cell=32, columns=2)
    assert Image.open(sheet).size == (64, 56)  # a 24 px label bar under each cell


def test_quality_checks_shape():
    report = {"lods": {"LOD0": 20000, "LOD1": 10000, "LOD2": 5000, "LOD3": 2000}, "collider_verts": 54, "non_manifold_edges": 0,
              "boundary_edges": 0, "dims_m": [0.8, 0.4, 1.8], "lod_ratios": [0.5, 0.25, 0.1]}
    checks = quality.geometry_checks(report, 20000, 1.8) + quality.lod_checks(report, [0.5, 0.25, 0.1]) + quality.collider_checks(report)
    for c in checks:
        assert set(c) >= {"name", "passed", "message", "id", "ok", "value", "limit"}
    assert all(c["passed"] for c in checks), [c for c in checks if not c["passed"]]
    bad = quality.geometry_checks({**report, "non_manifold_edges": 200, "lods": {"LOD0": 30000}}, 20000, 1.8)
    failed = {c["name"] for c in bad if not c["passed"]}
    assert failed == {"triangle_budget", "manifold"}
    rig = quality.rig_checks({"bones": 31, "roots": ["root"], "verts": 100, "weighted_verts": 100, "max_influences": 4, "unnormalised_verts": 0}, True)
    assert all(c["passed"] for c in rig)
    assert quality.rig_checks({"bones": 0}, False)[0]["passed"]
    summary = quality.summarise(bad)
    assert summary["gate_ok"] is False and set(summary["checks_failed"]) == failed


def test_texture_checks(tmp_path):
    Image.new("RGB", (2048, 2048)).save(tmp_path / "base_color.png")
    Image.new("RGB", (1000, 2048)).save(tmp_path / "normal.png")
    checks = quality.texture_checks({"base_color": tmp_path / "base_color.png", "normal": tmp_path / "normal.png"}, 2048)
    by = {c["name"]: c["passed"] for c in checks}
    assert by["texture_base_color_pow2"] and by["texture_base_color_square"] and by["texture_base_color_budget"]
    assert not by["texture_normal_pow2"] and not by["texture_normal_square"]


def test_material_seamless_and_maps(tmp_path):
    rng = np.random.default_rng(0)
    arr = (rng.random((128, 128, 3)) * 255).astype(np.uint8)
    arr[:, :64] = (arr[:, :64] // 2) + 100  # a visible left-right difference so the raw image has a seam
    Image.fromarray(arr).save(tmp_path / "raw.png")
    raw_err = seam_error(tmp_path / "raw.png")
    base = make_seamless(tmp_path / "raw.png", tmp_path / "base_color.png")
    assert seam_error(base) < raw_err
    maps = derive_maps(base, tmp_path, preview_size=256)
    for key in ("height", "normal", "roughness", "metallic", "tile_preview"):
        assert maps[key].is_file()
    assert Image.open(maps["tile_preview"]).size == (256, 256)
    assert Image.open(maps["normal"]).mode == "RGB"


def test_lod_param_parsing():
    assert parse_lods("1.0, 0.5, 0.25, 0.1") == [0.5, 0.25, 0.1]
    assert parse_lods([0.5, 0.25]) == [0.5, 0.25]
    assert parse_lods("") is None and parse_lods(None) is None
    lods = lod_list({"LOD0": 100, "LOD1": 50, "LOD2": 25}, "pc_mid")
    assert lods == [{"level": 0, "triangles": 100, "screen_height": 0.6}, {"level": 1, "triangles": 50, "screen_height": 0.3}, {"level": 2, "triangles": 25, "screen_height": 0.12}]


def test_sprite_sheet(tmp_path):
    frames = [_rgba(tmp_path / f"f{i}.png") for i in range(3)]
    png, js = imaging.sprite_sheet(frames, tmp_path / "s.png", tmp_path / "s.json", 32, ["a", "b", "c"])
    atlas = json.loads(js.read_text())
    assert atlas["frames"]["c"] == {"x": 64, "y": 0, "w": 32, "h": 32}
    assert Image.open(png).size == (96, 32)


def _dilate_texel_by_texel(img, mask, px):
    """imaging.dilate one texel at a time: each ring reads only what was filled before it."""
    out, filled = img.copy(), mask.astype(bool).copy()
    h, w = mask.shape
    for _ in range(int(px)):
        new = filled.copy()
        for y in range(h):
            for x in range(w):
                if filled[y, x]:
                    continue
                for dy, dx in imaging._neighbours():  # the first direction with a filled source wins
                    if 0 <= y - dy < h and 0 <= x - dx < w and filled[y - dy, x - dx]:
                        out[y, x], new[y, x] = out[y - dy, x - dx], True
                        break
        filled = new
    return out


def test_dilate_copies_the_same_texel_as_a_walk_over_every_texel():
    rng = np.random.default_rng(21)
    for t in range(150):
        h, w = (int(v) for v in rng.integers(1, 14, 2))
        mask = rng.random((h, w)) < (0.02, 0.1, 0.5, 0.95)[t % 4]
        tail = ((), (1,), (3,))[t % 3]
        img = (rng.random((h, w) + tail) * 250).astype((np.uint8, np.float32, np.float64, np.int32)[t % 4])
        px = int(rng.choice([0, 1, 2, 4, 30]))
        kept = img.copy()
        for order in (img, np.asfortranarray(img), img[::-1][::-1]):
            order.flags.writeable = False
            got = imaging.dilate(order, mask, px)
            assert got.dtype == img.dtype and got.tobytes() == _dilate_texel_by_texel(img, mask, px).tobytes()
        assert img.tobytes() == kept.tobytes()


def test_dilate_of_an_empty_full_or_single_texel_sheet():
    rng = np.random.default_rng(22)
    img = rng.integers(0, 255, (9, 7, 3), dtype=np.uint8)
    none, every = np.zeros((9, 7), bool), np.ones((9, 7), bool)
    for mask in (none, every):
        got = imaging.dilate(img, mask, 5)
        assert (got == img).all() and not np.shares_memory(got, img)
    none[4, 2] = True
    assert (imaging.dilate(img, none, 50) == img[4, 2]).all()
    for shape in ((0, 0), (0, 5), (5, 0)):
        assert imaging.dilate(np.zeros(shape + (3,), np.uint8), np.zeros(shape, bool), 3).shape == shape + (3,)


def test_dilate_takes_number_masks_and_leaves_them_alone():
    rng = np.random.default_rng(23)
    img = rng.integers(0, 255, (12, 12), dtype=np.uint8)
    mask = np.zeros((12, 12), np.float32)
    mask[3:5, 6:8] = 0.25
    kept = mask.copy()
    assert (imaging.dilate(img, mask, 2) == _dilate_texel_by_texel(img, mask > 0, 2)).all()
    assert (mask == kept).all()


def test_fill_inner_holes_restores_subject_holes_and_keeps_backdrop_gaps():
    h, w = 64, 64
    backdrop = (220, 220, 220)
    rgb = np.full((h, w, 3), backdrop, dtype=np.uint8)
    rgb[10:54, 10:54] = (40, 60, 80)  # solid dark subject
    rgb[20:24, 20:24] = (255, 220, 40)  # glowing eye (non-backdrop, 16 px <= 2% of 1936)
    rgb[35:39, 35:39] = backdrop  # real see-through gap showing backdrop (16 px)

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[10:54, 10:54, :3] = rgb[10:54, 10:54]
    rgba[10:54, 10:54, 3] = 255
    rgba[20:24, 20:24, 3] = 0  # wrongly cut out eye
    rgba[35:39, 35:39, 3] = 0  # genuine backdrop gap

    out, filled = imaging.fill_inner_holes(rgba, rgb)
    assert filled == 16
    assert (out[20:24, 20:24, 3] == 255).all()
    assert (out[20:24, 20:24, :3] == (255, 220, 40)).all()
    assert (out[35:39, 35:39, 3] == 0).all()  # backdrop gap stays cut
    assert (out[0, :, 3] == 0).all()  # border stays transparent


def test_fill_inner_holes_respects_max_share():
    rgb = np.full((64, 64, 3), 230, dtype=np.uint8)
    rgb[8:56, 8:56] = (30, 30, 120)
    rgb[20:36, 20:36] = (200, 30, 30)  # big interior hole (256 px > 2% of ~2048)
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[8:56, 8:56, :3] = rgb[8:56, 8:56]
    rgba[8:56, 8:56, 3] = 255
    rgba[20:36, 20:36, 3] = 0

    out, filled = imaging.fill_inner_holes(rgba, rgb, max_share=0.02)
    assert filled == 0
    assert (out[20:36, 20:36, 3] == 0).all()


def test_clean_edges_bleeds_subject_colour_without_touching_alpha():
    rgba = np.zeros((20, 20, 4), dtype=np.uint8)
    rgba[6:14, 6:14] = (200, 40, 40, 255)  # solid red subject
    # 1-pixel semi-transparent fringe contaminated with grey backdrop colour
    rgba[5, 6:14] = (180, 180, 180, 120)
    rgba[14, 6:14] = (180, 180, 180, 120)
    alpha_before = rgba[..., 3].copy()

    out = imaging.clean_edges(rgba, solid=250, reach=3)
    assert np.array_equal(out[..., 3], alpha_before)
    assert (out[5, 6:14, :3] == (200, 40, 40)).all()
    assert (out[14, 6:14, :3] == (200, 40, 40)).all()
    assert (out[3, 6:14, :3] == (200, 40, 40)).all()  # 3 px reach
    assert (out[0, 6:14, :3] == (0, 0, 0)).all()  # beyond reach untouched


def test_polish_cutout_end_to_end(tmp_path):
    rgb = np.full((32, 32, 3), 240, dtype=np.uint8)
    rgb[6:26, 6:26] = (20, 160, 60)
    rgb[14:16, 14:16] = (20, 40, 240)  # small non-backdrop eye
    src = tmp_path / "src.png"
    Image.fromarray(rgb, "RGB").save(src)

    rgba = np.zeros((32, 32, 4), dtype=np.uint8)
    rgba[6:26, 6:26, :3] = rgb[6:26, 6:26]
    rgba[6:26, 6:26, 3] = 255
    rgba[14:16, 14:16, 3] = 0
    rgba[5, 6:26] = (240, 240, 240, 100)  # white halo fringe
    cut = tmp_path / "cutout.png"
    Image.fromarray(rgba, "RGBA").save(cut)

    info = imaging.polish_cutout(cut, src)
    assert info["holes_filled_px"] == 4
    out = np.array(Image.open(cut).convert("RGBA"))
    assert (out[14:16, 14:16, 3] == 255).all()
    assert (out[14:16, 14:16, :3] == (20, 40, 240)).all()
    assert (out[5, 6:26, :3] == (20, 160, 60)).all()
    assert (out[5, 6:26, 3] == 100).all()


def test_cutout_polish_is_an_off_by_default_trial():
    from types import SimpleNamespace

    from vgac import reference
    from vgac.stages.base import StageContext

    assert reference.validate_params("concept", {}, "humanoid").get("cutout_polish") is not True

    def ctx(own: dict, concept: dict | None):
        c = SimpleNamespace(version=SimpleNamespace(stage="turnaround", params=own),
                            stage_version=lambda s: SimpleNamespace(params=concept) if concept is not None else None)
        c.params = own
        return c

    on = StageContext._cutout_polish_on
    assert on(ctx({}, {})) is False
    assert on(ctx({}, None)) is False
    assert on(ctx({}, {"cutout_polish": True})) is True
    assert on(ctx({"cutout_polish": True}, None)) is True
