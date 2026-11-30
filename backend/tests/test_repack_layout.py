"""Moving UV islands apart (layoutspread): a short gutter grows to what the texture_padding check asks for and every texel
inside every island stays as it was; a good gutter is not touched by the stage's rule."""
import math

import numpy as np
from PIL import Image

from vgac import imaging, layoutspread
from vgac.stages import prep

TEX = 256


def _glb(path, gap_px):
    """Two square pieces side by side in UV space with `gap_px` empty texels between them."""
    import trimesh

    w = 0.4
    x1 = 0.1 + w + gap_px / TEX
    uv, verts, faces = [], [], []
    for i, x0 in enumerate((0.1, x1)):
        for dx, dy in ((0, 0), (w, 0), (w, w), (0, w)):
            uv.append((x0 + dx, 1.0 - (0.1 + dy)))
            verts.append((i * 2.0 + dx, dy, 0.0))
        b = 4 * i
        faces += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    m = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    img = Image.fromarray(np.random.default_rng(2).integers(0, 255, (TEX, TEX, 3), dtype=np.uint8))
    m.visual = trimesh.visual.TextureVisuals(uv=np.array(uv), material=trimesh.visual.material.PBRMaterial(baseColorTexture=img))
    m.export(str(path))


def _map(path):
    rng = np.random.default_rng(1)
    Image.fromarray(rng.integers(0, 255, (TEX, TEX, 3), dtype=np.uint8)).save(path)


def test_short_gutter_is_widened_and_interiors_are_unchanged(tmp_path):
    glb, tex_png = tmp_path / "m.glb", tmp_path / "base_color.png"
    _glb(glb, 1)
    _map(tex_png)
    old = imaging.load_uv_mesh(glb)
    old_labels = imaging.rasterise_uv(old, TEX)["labels"]
    pad = imaging.unwrap_padding(TEX)
    need = math.ceil(prep.PADDING_PASS_FRACTION * pad)
    assert prep.layout_gutter_short(glb, TEX)
    r = layoutspread.spread(glb, {"base_color": tex_png}, tmp_path, TEX, need)
    assert r["moved"], r
    new = imaging.load_uv_mesh(glb)
    new_labels = imaging.rasterise_uv(new, TEX)["labels"]
    assert imaging.gutter_px(new_labels, pad // 2 + 2) >= need
    assert not prep.layout_gutter_short(glb, TEX)
    before, after = np.array(Image.open(tex_png)), np.array(Image.open(r["maps"]["base_color"]))
    for island, (dy, dx) in r["shifts"].items():
        ys, xs = np.nonzero(old_labels == island)
        assert np.array_equal(before[ys, xs], after[ys + int(dy), xs + int(dx)])


def test_islands_that_cannot_be_separated_are_left_alone(tmp_path):
    glb, tex_png = tmp_path / "m.glb", tmp_path / "base_color.png"
    _glb(glb, 1)
    _map(tex_png)
    data = glb.read_bytes()
    r = layoutspread.spread(glb, {"base_color": tex_png}, tmp_path, TEX, 200)
    assert not r["moved"] and r["reason"]
    assert glb.read_bytes() == data


def test_a_good_gutter_is_not_short(tmp_path):
    glb = tmp_path / "good.glb"
    _glb(glb, 12)
    assert not prep.layout_gutter_short(glb, TEX)


def test_an_unreadable_model_is_left_alone(tmp_path):
    bad = tmp_path / "stub.glb"
    bad.write_bytes(b"not a glb at all, only a stand-in file")
    assert prep.layout_gutter_short(bad, TEX) is False
    assert prep.layout_gutter_short(tmp_path / "missing.glb", TEX) is False


def _spot(occ, md, oy, ox):
    """The nearest free place, every place counted on its own."""
    h, w = md.shape
    c = occ.shape[0]
    free = np.array([(y, x) for y in range(c - h + 1) for x in range(c - w + 1) if not (occ[y:y + h, x:x + w] & md).any()])
    if not len(free):
        return None
    return tuple(int(v) for v in free[np.argmin(((free - (oy, ox)) ** 2).sum(1))])


def _searches(monkeypatch):
    shapes = []
    real = layoutspread._overlap
    monkeypatch.setattr(layoutspread, "_overlap", lambda occ, md, shape: shapes.append(shape) or real(occ, md, shape))
    return shapes


def test_the_spot_search_finds_the_nearest_free_place(monkeypatch):
    monkeypatch.setattr(layoutspread, "WINDOW", 3)
    shapes = _searches(monkeypatch)
    rng = np.random.default_rng(5)
    none = 0
    for _ in range(250):
        c = int(rng.integers(24, 60))
        h, w = (int(v) for v in rng.integers(1, 7, 2))
        occ = rng.random((c, c)) < rng.choice([0.05, 0.2, 0.4, 1.0], p=[0.4, 0.4, 0.15, 0.05])
        md = np.ones((h, w), bool) if rng.random() < 0.5 else rng.random((h, w)) < 0.7
        md[0, 0] = True
        oy, ox = (int(v) for v in rng.integers(-4, c + 3, 2))
        want = _spot(occ, md, oy, ox)
        none += want is None
        assert layoutspread._nearest_spot(occ, int(occ.sum()), md, oy, ox) == want
    assert none and any(s[0] < 24 for s in shapes)  # both answers and the small search were met


def test_a_nearer_place_outside_the_first_window_is_not_missed(monkeypatch):
    monkeypatch.setattr(layoutspread, "WINDOW", 4)
    occ = np.ones((64, 64), bool)
    occ[26, 26] = False  # 5.7 away, in the corner of the first window
    occ[30, 35] = False  # 5 away, outside it
    assert layoutspread._nearest_spot(occ, 4094, np.ones((1, 1), bool), 30, 30) == (30, 35)


def test_the_small_search_is_left_out_when_it_could_round_wrong_or_would_not_be_small(monkeypatch):
    occ = np.zeros((128, 128), bool)
    occ[40:90, 40:90] = True
    md = np.ones((4, 4), bool)
    shapes = _searches(monkeypatch)
    want = layoutspread._nearest_spot(occ, 2500, md, 62, 62)
    assert shapes == [(128, 128)]  # 32 cells to every side is over a quarter of the sheet
    occ[:] = False
    occ[60:70, 60:70] = True
    want = layoutspread._nearest_spot(occ, 100, md, 62, 62)
    monkeypatch.setattr(layoutspread, "WINDOW", 10)
    shapes.clear()
    assert layoutspread._nearest_spot(occ, 100, md, 62, 62) == want and shapes == [(24, 24)]
    shapes.clear()
    layoutspread._nearest_spot(occ, 10**12, md, 62, 62)
    assert shapes == [(128, 128)]
    shapes.clear()
    monkeypatch.setattr(layoutspread, "FFT_NOISE", 1e9)
    assert layoutspread._nearest_spot(occ, 100, md, 62, 62) == want and shapes == [(128, 128)]


def test_the_overlap_count_stays_within_its_noise_bound():
    rng = np.random.default_rng(7)
    for shape in ((64, 64), (90, 75), (256, 256), (layoutspread._smooth(211), layoutspread._smooth(397))):
        assert all(n % 7 and n % 11 and n % 13 for n in shape)
        for part in (0.1, 0.9):
            h, w = shape[0] // 2, shape[1] // 2
            occ, md = rng.random(shape) < part, rng.random((h, w)) < part
            pad = np.zeros(shape)
            pad[:h, :w] = md
            exact = np.round(np.fft.irfft2(np.fft.rfft2(occ.astype(float)) * np.conj(np.fft.rfft2(pad)), s=shape))
            bound = layoutspread.FFT_NOISE * np.finfo(np.float32).eps * math.sqrt(occ.sum() * md.sum())
            assert np.abs(layoutspread._overlap(occ, md, shape) - exact).max() < bound


def test_a_length_for_the_transform_is_the_next_with_small_factors():
    assert [layoutspread._smooth(n) for n in (1, 7, 11, 16, 97, 211, 257)] == [1, 8, 12, 16, 100, 216, 270]


def test_the_plan_tells_the_search_how_many_cells_are_taken(monkeypatch):
    seen = []
    monkeypatch.setattr(layoutspread, "_nearest_spot", lambda occ, taken, md, oy, ox: seen.append((taken, int(occ.sum()))) or None)
    labels = np.zeros((64, 64), np.int32)
    labels[8:24, 8:24], labels[8:24, 40:52], labels[24:30, 8:20] = 1, 2, 3  # only the third is too near to another
    shifts, why = layoutspread.plan(labels, 8)
    assert len(seen) == 1 and seen[0][0] >= seen[0][1] > 0
    assert shifts is None and "no room" in why


def _moved(arr, labels, shifts, new_mask, scale):
    """The move one island at a time."""
    out, mask = np.zeros_like(arr), new_mask.copy()
    for i, (dy, dx) in shifts.items():
        ys, xs = np.nonzero(labels == i)
        out[ys + int(dy * scale), xs + int(dx * scale)] = arr[ys, xs]
        mask[ys + int(dy * scale), xs + int(dx * scale)] = True
    px = imaging.dilation_px(arr.shape[0])
    return imaging.fill_empty(imaging.dilate(out, mask, px), imaging.dilate(mask.astype(np.uint8), mask, px) > 0)


def test_one_move_serves_every_map_of_a_size():
    rng = np.random.default_rng(3)
    labels = np.zeros((64, 64), np.int32)
    labels[4:12, 4:12], labels[12:20, 4:12], labels[40:44, 40:60] = 7, 2, 4
    shifts = {7: (8, 24), 2: (12, 4), 4: (-4, -8), 9: (4, 4)}  # 9 has no texel at this size
    new_mask = np.zeros((64, 64), bool)
    new_mask[12:20, 27:37] = True  # covers texels nothing is copied to, and misses some that are
    kept = new_mask.copy()
    move = layoutspread._Move(labels, shifts, new_mask, 0.5)
    assert move.fits and (new_mask == kept).all()
    for shape, dtype in (((64, 64, 3), np.uint8), ((64, 64, 4), np.uint8), ((64, 64), np.uint8), ((64, 64), np.int32)):
        arr = rng.integers(1, 255, shape).astype(dtype)
        keep = arr.copy()
        got, want = move.apply(arr), _moved(arr, labels, shifts, new_mask, 0.5)
        assert got.dtype == want.dtype and got.tobytes() == want.tobytes() and (arr == keep).all()
    assert not layoutspread._Move(labels, {7: (8, 24), 2: (1, 0)}, new_mask, 0.5).fits
    assert not layoutspread._Move(labels, {7: (8, 24), 2: (0, 1)}, new_mask, 0.5).fits


def test_maps_of_other_sizes_and_the_images_in_the_model_move_with_the_layout(tmp_path):
    import trimesh

    glb, big, half, flat = (tmp_path / n for n in ("m.glb", "base_color.png", "ao.png", "rough.png"))
    _glb(glb, 1)
    _map(big)
    rng = np.random.default_rng(4)
    Image.fromarray(rng.integers(0, 255, (TEX // 2, TEX // 2), dtype=np.uint8)).save(half)
    Image.fromarray(rng.integers(0, 255, (TEX, TEX), dtype=np.uint8)).save(flat)
    before = imaging.load_uv_mesh(glb)
    inside = np.random.default_rng(2).integers(0, 255, (TEX, TEX, 3), dtype=np.uint8)
    r = layoutspread.spread(glb, {"base_color": big, "ao": half, "roughness": flat}, tmp_path, TEX, 4)
    assert r["moved"], r
    after = imaging.load_uv_mesh(glb)

    def want(arr):
        a, b = (imaging.rasterise_uv(m, arr.shape[0])["labels"] for m in (before, after))
        return _moved(arr, a, r["shifts"], b > 0, arr.shape[0] / TEX)

    for key, src in (("base_color", big), ("ao", half), ("roughness", flat)):
        assert np.array_equal(np.array(Image.open(r["maps"][key])), want(np.array(Image.open(src))))
    tex = trimesh.load(str(glb), force="mesh", process=False).visual.material.baseColorTexture
    assert np.array_equal(np.array(tex.convert("RGB")), want(inside))


def test_a_map_the_move_does_not_fit_leaves_everything_alone(tmp_path):
    glb, tex_png, small = tmp_path / "m.glb", tmp_path / "base_color.png", tmp_path / "ao.png"
    _glb(glb, 1)
    _map(tex_png)
    Image.fromarray(np.zeros((TEX // 8, TEX // 8), np.uint8)).save(small)
    data = glb.read_bytes()
    r = layoutspread.spread(glb, {"base_color": tex_png, "ao": small}, tmp_path, TEX, 4)
    assert not r["moved"] and "ao" in r["reason"] and glb.read_bytes() == data
    assert not list(tmp_path.glob("*_spread.png"))


def test_islands_lying_on_each_other_are_not_moved(tmp_path, monkeypatch):
    glb, tex_png = tmp_path / "m.glb", tmp_path / "base_color.png"
    _glb(glb, -40)  # the first island shows 62 of its 102 columns
    monkeypatch.setattr(layoutspread, "plan", lambda labels, need: ({1: (0, 0), 2: (0, 46)}, None))
    _map(tex_png)
    r = layoutspread.spread(glb, {"base_color": tex_png}, tmp_path, TEX, 4)
    assert not r["moved"] and "overlap" in r["reason"]


def test_of_equally_near_places_on_the_window_edge_the_first_is_taken(monkeypatch):
    monkeypatch.setattr(layoutspread, "WINDOW", 4)
    for places in (((26, 30), (30, 34)), ((30, 26), (30, 34)), ((30, 26), (34, 30))):
        occ = np.ones((64, 64), bool)
        for p in places:
            occ[p] = False
        assert layoutspread._nearest_spot(occ, 4094, np.ones((1, 1), bool), 30, 30) == places[0]


def _plan(labels, need):
    """The plan one island and one place at a time."""
    step = layoutspread.STEP
    c, r = labels.shape[0] // step, math.ceil(need / (2.0 * step))
    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    occ, shifts = np.zeros((c, c), bool), {}
    for i in ids[np.argsort(-counts)]:
        cells = np.unique(np.argwhere(labels == i) // step, axis=0)
        lo = cells.min(0)
        m = np.zeros(cells.max(0) - lo + 1, bool)
        m[tuple((cells - lo).T)] = True
        md = layoutspread._grow(np.pad(m, r), r)
        if max(md.shape) > c:
            return None
        oy, ox = (int(v) - r for v in lo)
        spot = _spot(occ, md, oy, ox)
        if spot is None:
            return None
        occ[spot[0]:spot[0] + md.shape[0], spot[1]:spot[1] + md.shape[1]] |= md
        shifts[int(i)] = ((spot[0] - oy) * step, (spot[1] - ox) * step)
    return shifts


def test_the_plan_is_the_one_made_place_by_place(monkeypatch):
    monkeypatch.setattr(layoutspread, "WINDOW", 4)
    rng = np.random.default_rng(11)
    planned = refused = 0
    for t in range(40):
        size = int(rng.choice([48, 64, 96]))
        labels = np.zeros((size, size), np.int32)
        for i in rng.permutation(30)[:int(rng.integers(1, 12))] + 1:
            h, w = (int(v) for v in rng.integers(1, size // 4 if t % 5 else size // 2 + 8, 2))
            y, x = (int(v) for v in rng.integers(0, size, 2))
            block = labels[y:y + h, x:x + w]
            block[rng.random(block.shape) < (0.2 if i % 3 == 0 else 1.0)] = i
        need = int(rng.choice([1, 4, 6, 10]))
        want = _plan(labels, need)
        got, why = layoutspread.plan(labels, need)
        assert got == want and (got is None or list(got) == list(want)) and (got is None) == bool(why)
        planned, refused = planned + (want is not None), refused + (want is None)
    assert planned and refused
