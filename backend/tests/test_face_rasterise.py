"""face.rasterise draws what a walk over the list, one triangle at a time, draws: every array, to the bit."""
from __future__ import annotations

import numpy as np
import pytest

from vgac import face


def _one_by_one(pts, depth, faces, size, tris=None):
    hgt, wid = (size, size) if isinstance(size, int) else size
    tri, bary, zbuf = np.full((hgt, wid), -1, dtype=np.int64), np.zeros((hgt, wid, 3)), np.full((hgt, wid), np.inf)
    for t in range(len(faces)) if tris is None else tris:
        (ax, ay), (bx, by), (cx, cy) = pts[faces[t]]
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) < 1e-12:
            continue
        X, Y = np.meshgrid(np.arange(wid) + 0.5, np.arange(hgt) + 0.5)
        w0 = ((bx - X) * (cy - Y) - (by - Y) * (cx - X)) / area
        w1 = ((cx - X) * (ay - Y) - (cy - Y) * (ax - X)) / area
        w2 = 1.0 - w0 - w1
        a, b, c = faces[t]
        z = w0 * depth[a] + w1 * depth[b] + w2 * depth[c]
        box = np.zeros((hgt, wid), bool)
        box[max(0, int(np.floor(min(ay, by, cy) - 0.5))):max(0, int(np.ceil(max(ay, by, cy) - 0.5)) + 1),
            max(0, int(np.floor(min(ax, bx, cx) - 0.5))):max(0, int(np.ceil(max(ax, bx, cx) - 0.5)) + 1)] = True
        win = box & (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9) & (z < zbuf)
        tri[win], zbuf[win], bary[win] = t, z[win], np.stack([w0, w1, w2], -1)[win]
    return {"tri": tri, "bary": bary, "z": zbuf}


def _same(a, b):
    assert list(a) == list(b) == ["tri", "bary", "z"]
    for k in a:
        assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and a[k].tobytes() == b[k].tobytes(), k


# everything small, everything large, both at once, and boxes drawn a few at a time
SETTINGS = [(400, 60_000), (30, 50), (0, 50), (10**9, 1), (10**9, 10**6)]


@pytest.fixture(params=SETTINGS)
def settings(request, monkeypatch):
    monkeypatch.setattr(face, "RASTER_SMALL", request.param[0])
    monkeypatch.setattr(face, "RASTER_BATCH", request.param[1])


def _soup(rng, k, size, reach):
    h, w = size
    pts = (rng.random((k, 1, 2)) * (w, h) * 1.4 - (0.2 * w, 0.2 * h) + (rng.random((k, 3, 2)) - 0.5) * rng.choice(reach, (k, 1, 1))).reshape(-1, 2)
    return pts, np.arange(3 * k).reshape(-1, 3)


@pytest.mark.parametrize("size", [(40, 40), (23, 61), (1, 50), (50, 1)])
def test_triangles_of_all_sizes(settings, size):
    rng = np.random.default_rng(4)
    pts, faces = _soup(rng, 60, size, [3.0, 12.0, 90.0])
    depth = rng.random(len(pts)) - 0.5
    _same(face.rasterise(pts, depth, faces, size), _one_by_one(pts, depth, faces, size))


@pytest.mark.parametrize("order", ["given", "reversed", "mixed", "repeated", "python list", "from the end"])
def test_the_first_in_the_list_wins_at_equal_depth(settings, order):
    """Large and small triangles lie over each other at one depth, so the order decides every pixel."""
    rng = np.random.default_rng(5)
    pts, faces = _soup(rng, 50, (40, 40), [4.0, 12.0, 60.0])
    k = len(faces)
    tris = {"given": None, "reversed": np.arange(k)[::-1], "mixed": rng.permutation(k), "repeated": rng.integers(0, k, 2 * k),
            "python list": rng.permutation(k)[:30].tolist(), "from the end": -2 - np.arange(k - 1)}[order]
    depth = np.zeros(len(pts))
    got = face.rasterise(pts, depth, faces, 40, tris)
    assert (got["tri"] != -1).mean() > 0.3
    _same(got, _one_by_one(pts, depth, faces, 40, tris))


def test_zeros_of_both_signs_are_equal_depths(settings):
    rng = np.random.default_rng(6)
    pts, faces = _soup(rng, 40, (40, 40), [4.0, 12.0, 60.0])
    depth = np.repeat(rng.choice([0.0, -0.0], len(faces)), 3)
    got = face.rasterise(pts, depth, faces, 40)
    assert len(set(np.signbit(got["z"][got["tri"] >= 0]).tolist())) == 2
    _same(got, _one_by_one(pts, depth, faces, 40))


@pytest.mark.parametrize("shift", [0.0, 0.5])
def test_shared_edges_and_corners_on_pixel_centres(settings, shift):
    u, v = np.meshgrid(np.arange(-3, 36, 6) + shift, np.arange(-3, 36, 6) + shift)
    pts = np.stack([u.ravel(), v.ravel()], 1)
    q = np.arange(u.size).reshape(u.shape)
    faces = np.concatenate([np.stack([q[:-1, :-1], q[1:, :-1], q[:-1, 1:]], -1).reshape(-1, 3),
                            np.stack([q[1:, 1:], q[:-1, 1:], q[1:, :-1]], -1).reshape(-1, 3)])
    for depth in (np.zeros(len(pts)), np.random.default_rng(7).random(len(pts))):
        got = face.rasterise(pts, depth, faces, 30)
        assert (got["tri"] >= 0).all()
        _same(got, _one_by_one(pts, depth, faces, 30))


def test_triangles_without_area_and_off_the_sheet(settings):
    pts = np.array([[2.0, 2], [9, 9], [16, 16], [-30, -30], [-20, -30], [-30, -20], [4, 4], [4, 4], [12, 5], [4, 12],
                    [90, 2], [99, 2], [99, 9]])
    faces = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [6, 8, 9], [10, 11, 12]])
    depth = np.arange(len(pts), dtype=float)
    got = face.rasterise(pts, depth, faces, 20)
    assert set(np.unique(got["tri"])) == {-1, 3}
    _same(got, _one_by_one(pts, depth, faces, 20))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_depths_that_are_no_number_or_without_limit(settings):
    rng = np.random.default_rng(8)
    pts, faces = _soup(rng, 60, (40, 40), [4.0, 12.0, 60.0])
    depth = np.repeat(rng.choice([np.nan, np.inf, -np.inf, 0.0, 1.0], len(faces)), 3)
    got = face.rasterise(pts, depth, faces, 40)
    assert np.isneginf(got["z"]).any() and np.isfinite(got["z"]).any()
    _same(got, _one_by_one(pts, depth, faces, 40))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_points_that_are_no_number_draw_nothing(settings):
    pts = np.array([[2.0, 2], [np.nan, 4], [5, 30], [3, 3], [33, 5], [5, 33]])
    got = face.rasterise(pts, np.zeros(6), np.array([[0, 1, 2], [3, 4, 5]]), 40)
    assert set(np.unique(got["tri"])) == {-1, 1}
    _same(got, _one_by_one(pts, np.zeros(6), np.array([[3, 3, 3], [3, 4, 5]]), 40))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("far", [(1e300, 9.0), (9.0, 1e300), (1e300, 1e300)])
def test_a_point_too_far_for_a_pixel_number_draws_nothing_and_leaves_the_rest(settings, far):
    pts = np.array([[5.0, 5], far, [6, 9], [3, 3], [33, 5], [5, 33]])
    got = face.rasterise(pts, np.zeros(6), np.array([[0, 1, 2], [3, 4, 5]]), 40)
    _same(got, _one_by_one(pts, np.zeros(6), np.array([[3, 3, 3], [3, 4, 5]]), 40))


def test_the_least_area_that_is_drawn(settings):
    pts, want = [], np.full((20, 20), -1)
    areas = [5e-13, 2e-12, 5e-12, 1e-3, 0.05, -5e-13, -2e-12, -5e-12, -1e-3, -0.05]
    for i, a in enumerate(areas):
        s = np.sqrt(abs(a) / 4)
        at = np.array([1.5 + 2 * (i % 5), 1.5 + 4 * (i // 5)])
        pts += [at + (-s, -s), at + (0, s), at + (s, -s)][::-1 if a > 0 else 1]
        if abs(a) > 1e-12:
            want[int(at[1]), int(at[0])] = i
    pts, faces = np.array(pts), np.arange(3 * len(areas)).reshape(-1, 3)
    got = face.rasterise(pts, np.zeros(len(pts)), faces, 20)
    np.testing.assert_array_equal(got["tri"], want)
    _same(got, _one_by_one(pts, np.zeros(len(pts)), faces, 20))


@pytest.mark.parametrize("lens", [None, 24.0])
def test_a_model_partly_behind_the_camera(settings, lens):
    rng = np.random.default_rng(9)
    verts = (rng.random((90, 3)) - 0.5) * 8
    cam = face.Camera(np.zeros(3), 30.0, 1.5, 48, 20.0, lens)
    faces = np.arange(90).reshape(-1, 3)
    pts, depth = cam.project(verts)
    assert (depth < 0).any()
    _same(face.rasterise(pts, depth, faces, 48), _one_by_one(pts, depth, faces, 48))


def test_number_types_and_untouched_inputs(settings):
    rng = np.random.default_rng(10)
    pts, faces = _soup(rng, 40, (40, 40), [4.0, 12.0, 60.0])
    depth = rng.random(len(pts))
    for p, d, f in ((pts.astype(np.float32), depth, faces), (pts, depth.astype(np.float32), faces), (np.round(pts).astype(int), depth, faces),
                    (np.asfortranarray(pts), depth[::-1], faces.astype(np.uint32)), (pts, depth, faces.astype(np.int32))):
        for a in (p, d, f):
            a.flags.writeable = False
        _same(face.rasterise(p, d, f, 40), _one_by_one(p, d, f, 40))


def test_an_empty_list_or_model_is_an_empty_sheet():
    pts, faces = np.zeros((3, 2)), np.array([[0, 1, 2]])
    for tris, f in (([], faces), (np.zeros(0, int), faces), (None, faces[:0])):
        got = face.rasterise(pts, np.zeros(3), f, (4, 6), tris)
        _same(got, {"tri": np.full((4, 6), -1), "bary": np.zeros((4, 6, 3)), "z": np.full((4, 6), np.inf)})


def test_the_arrays_can_be_written():
    got = face.rasterise(np.array([[0.0, 0], [5, 0], [0, 5]]), np.zeros(3), np.array([[0, 1, 2]]), 6)
    assert all(a.flags.owndata and a.flags.writeable and a.flags.c_contiguous for a in got.values())
