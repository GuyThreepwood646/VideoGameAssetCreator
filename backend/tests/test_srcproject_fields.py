"""compose's smooth fields are read only where they are used, and give what reading them at every texel gives, to the bit."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from vgac import face, imaging, srcproject


def _everywhere(pos, vals, wt, cell, passes, r):
    """The smoothed sums of vals*wt, of wt and of the texels, read at every texel."""
    lo = pos.min(0) - 3 * cell
    f = (pos - lo) / cell
    idx = np.floor(f).astype(int)
    dims = tuple(int(d) for d in idx.max(0) + 4)
    flat = np.ravel_multi_index(tuple(idx.T), dims)
    grids = [np.bincount(flat, weights=w, minlength=int(np.prod(dims))).reshape(dims).astype(float)
             for w in (*(vals[:, c] * wt for c in range(3)), wt, None)]
    for _ in range(passes):
        grids = [face._box3(g, r) for g in grids]
    return grids, f - 0.5


def _correction(atlas, delta, alpha, cell=0.012, passes=3, r=2):
    (*sd, sa, sn), fc = _everywhere(atlas.pos, delta, alpha, cell, passes, r)
    both = srcproject._trilinear_all(np.stack([*(s / np.maximum(sa, 1e-9) for s in sd), sa / np.maximum(sn, 1e-9)], -1), fc)
    return both[:, :3], np.clip(face.smoothstep(*srcproject.SURFACE_REACH, both[:, 3]), 0, 1)


def _mean(atlas, vals, wt, cell, passes):
    (*sv, sw, _), fc = _everywhere(atlas.pos, vals, wt, cell, passes, 1)
    tri = srcproject._trilinear_all(np.stack([*sv, sw], -1), fc)
    return tri[:, :3] / np.maximum(tri[:, 3], 1e-12)[:, None], tri[:, 3]


def _shaded(atlas, colour, painted):
    wt, vals = painted.astype(float), np.where(painted[:, None], colour, 0.0)
    out, w0 = _mean(atlas, vals, wt, srcproject.FILL_CELLS[0], 3)
    reach = np.clip(w0 / max(float(np.percentile(w0[painted], 50)) if painted.any() else 1.0, 1e-9) * 4.0, 0.0, 1.0)
    for cell in srcproject.FILL_CELLS[1:]:
        m, w = _mean(atlas, vals, wt, cell, 1)
        k = face.smoothstep(0.05, 0.5, w / max(float(np.percentile(w[painted], 50)) if painted.any() else 1.0, 1e-9))[:, None]
        out = out * (1 - k) + m * k
    return np.clip(out, 0.0, 1.0), reach


def _holes(atlas, paint, alpha):
    sel = (alpha > 0.5) & ~atlas.is_gut
    m, w = _mean(atlas, np.where(sel[:, None], paint, 0.0), sel.astype(float), srcproject.HOLE_CELL, 1)
    _, wall = _mean(atlas, np.zeros_like(paint), (~atlas.is_gut).astype(float), srcproject.HOLE_CELL, 1)
    k = face.smoothstep(*srcproject.HOLE_SHARE, w / np.maximum(wall, 1e-9)) * (1.0 - alpha) * (w > 1e-6)
    return np.clip(k, 0.0, 1.0), np.clip(m, 0.0, 1.0)


def _skin(atlas, kept, paint, alpha, zt):
    ok = (zt["face"] > 0.3) & ~atlas.is_gut & ~zt["keep"]
    painted = ok & (alpha > 0.5)
    col, cand = (paint, painted) if painted.sum() >= 50 else (kept, ok)
    if cand.sum() < 10:
        return kept
    lab = face.to_lab(col[cand][None])[0]
    near = np.linalg.norm((lab - np.median(lab, axis=0)) * np.array([0.5, 1.0, 1.0]), axis=1) < srcproject.SKIN_TOL
    ci = np.flatnonzero(cand)[near] if near.sum() >= 10 else np.flatnonzero(cand)
    w = np.zeros(len(alpha))
    w[ci] = 1.0
    field, reach = _correction(atlas, np.where(w[:, None] > 0, col, 0.0), w)
    return np.clip(field * reach[:, None] + np.median(col[ci], axis=0)[None] * (1 - reach[:, None]), 0, 1)


def _finish(atlas, base, paint, alpha, zt):
    need = atlas.is_gut & (alpha < 0.5) & (alpha[atlas.src] >= 0.5)
    paint, alpha = paint.copy(), alpha.copy()
    paint[need], alpha[need] = paint[atlas.src[need]], alpha[atlas.src[need]]
    kept, info = base.reshape(-1, 3)[atlas.idx], {}
    out, sel = kept, alpha > 0.5
    if sel.sum() > 100:
        corr, reach = _correction(atlas, np.where(sel[:, None], paint - kept, 0.0), np.where(sel, alpha, 0.0))
        out = np.clip(kept + corr * reach[:, None], 0, 1)
        if (sel & ~atlas.is_gut).sum() >= 100:
            k, c = _holes(atlas, paint, alpha)
            out = out * (1 - k[:, None]) + c * k[:, None]
            info["hole_fill"] = k
    if zt is not None:
        fw = zt.get("fill", zt["face"]) * ~zt["keep"]
        if (fw * (1 - alpha) > 0.5).any():
            out = out * (1 - fw[:, None]) + _skin(atlas, kept, paint, alpha, zt) * fw[:, None]
        else:
            fw = np.zeros_like(alpha)
        info["fill"] = fw * (1 - alpha)
        under = zt["under"]
        if (under * (1 - alpha) > 0.5).any():
            field, reach = _shaded(atlas, paint, (alpha > 0.5) & ~atlas.is_gut)
            took = under * (reach > 0.05)
            out = out * (1 - took[:, None]) + field * took[:, None]
            info["under_fill"] = took * (1 - alpha)
    out = out * (1 - alpha[:, None]) + paint * alpha[:, None]
    res = base.copy().reshape(-1, 3)
    res[atlas.idx] = np.clip(out, 0, 1)
    return imaging.dilate(res.reshape(atlas.T, atlas.T, 3), atlas.cover_ext, imaging.dilation_px(atlas.T)), info


def _same(a, b):
    assert type(a) is type(b)
    if isinstance(a, dict):
        assert list(a) == list(b)
        a, b = list(a.values()), list(b.values())
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _same(x, y)
    else:
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


T = 64


@pytest.fixture(params=[False, True], ids=["alone", "in compose"])
def layout(request):
    """A bent sheet with a gutter and a part that reaches further than the rest, which only the gutter covers."""
    rng = np.random.default_rng(2)
    a = SimpleNamespace(T=T, idx=np.sort(rng.permutation(T * T)[:3000]))
    u, v = (a.idx % T) / T, (a.idx // T) / T
    a.pos = np.stack([u * 0.3, v * 0.4, 0.05 * np.sin(u * 6)], 1) + rng.normal(0, 0.001, (3000, 3))
    a.is_gut = (u < 0.1) | (rng.random(3000) < 0.1)
    a.pos[0], a.is_gut[0] = (-0.05, -0.06, -0.03), True
    a.src = np.arange(3000)
    a.src[a.is_gut] = rng.choice(np.flatnonzero(~a.is_gut), int(a.is_gut.sum()))
    a.cover_ext = np.zeros(T * T, bool)
    a.cover_ext[a.idx] = True
    a.cover_ext = a.cover_ext.reshape(T, T)
    if request.param:
        a.cells = {}
    paint = np.clip(0.55 + rng.normal(0, 0.03, (3000, 3)), 0, 1)
    soft = np.clip((a.pos[:, 0] - 0.05) * 20, 0, 1) * (rng.random(3000) < 0.85)
    base = np.clip(0.4 + rng.normal(0, 0.1, (T, T, 3)), 0, 1)
    return a, paint, soft, base, rng


def _zone(a, rng, inside=0.2):
    f = np.clip((a.pos[:, 1] - inside) * 12, 0, 1)
    return {"face": f, "keep": rng.random(len(f)) < 0.1, "under": np.clip((0.25 - a.pos[:, 1]) * 12, 0, 1)}


@pytest.mark.parametrize("cell", [0.012, 0.03])
def test_the_correction_is_that_of_every_texel_again_and_again(layout, cell):
    a, paint, alpha, base, _ = layout
    for k in (1.0, 0.5):  # the second call meets the cells the first one made
        _same(srcproject.surface_correction(a, (paint - 0.4) * k, alpha, cell), _correction(a, (paint - 0.4) * k, alpha, cell))
        _same(srcproject.surface_correction(a, paint * k, alpha * k, 0.012), _correction(a, paint * k, alpha * k, 0.012))


def test_the_number_of_passes_and_the_radius_are_kept_apart(layout):
    a, paint, alpha, _, _ = layout
    want = [_correction(a, paint, alpha, 0.012, *p) for p in ((3, 2), (1, 2), (3, 1))]
    _same([srcproject.surface_correction(a, paint, alpha, 0.012, *p) for p in ((3, 2), (1, 2), (3, 1))], want)
    _same(srcproject.surface_correction(a, paint, alpha), want[0])


@pytest.mark.parametrize("passes", [1, 3])
def test_the_smooth_mean_is_that_of_every_texel(layout, passes):
    a, paint, alpha, _, _ = layout
    _same(srcproject._smooth_mean(a, paint, alpha, 0.02, passes), _mean(a, paint, alpha, 0.02, passes))


@pytest.mark.parametrize("some", [True, False])
def test_the_shaded_fill_of_some_texels_is_theirs_of_all(layout, some):
    a, paint, alpha, _, rng = layout
    painted = (alpha > 0.5) & ~a.is_gut & some
    col, reach = _shaded(a, paint, painted)
    _same(srcproject.shaded_fill(a, paint, painted), (col, reach))
    at = np.sort(rng.permutation(3000)[:100])
    _same(srcproject.shaded_fill(a, paint, painted, at), (col[at], reach[at]))


def test_the_hole_fill_is_that_of_every_texel_and_has_no_colour_under_full_paint(layout):
    a, paint, alpha, _, _ = layout
    k, c = srcproject.hole_fill(a, paint, alpha)
    want_k, want_c = _holes(a, paint, alpha)
    full = alpha == 1.0
    assert full.any() and 0 < (k > 0).sum() < len(k)
    _same((k, c[~full]), (want_k, want_c[~full]))
    assert not c[full].any()
    assert srcproject.hole_fill(a, paint, alpha * 0.4) is None


@pytest.mark.parametrize("face_at", [0.2, 0.39, 9.0])
def test_the_skin_tone_of_some_texels_is_theirs_of_all(layout, face_at):
    a, paint, alpha, base, rng = layout
    zt = _zone(a, rng, face_at)
    kept = base.reshape(-1, 3)[a.idx]
    for al in (alpha, alpha * 0.4):
        want = _skin(a, kept, paint, al, zt)
        _same(srcproject.skin_tone(a, kept, paint, al, zt), want)
        at = np.sort(rng.permutation(3000)[:100])
        _same(srcproject.skin_tone(a, kept, paint, al, zt, at), want[at])


@pytest.mark.parametrize("kind", ["soft", "all painted", "none painted", "few painted", "single precision"])
@pytest.mark.parametrize("zone", ["none", "face", "whole", "outside"])
def test_the_finished_atlas_is_that_of_every_texel(layout, kind, zone):
    a, paint, alpha, base, rng = layout
    alpha = {"all painted": np.ones(3000), "none painted": np.zeros(3000), "few painted": alpha * (np.arange(3000) < 150)}.get(kind, alpha)
    zt = None if zone == "none" else _zone(a, rng, {"face": 0.2, "whole": -1.0, "outside": 9.0}[zone])
    if kind == "single precision":
        base = base.astype(np.float32)
        if zt is not None:
            zt["face"], zt["under"] = zt["face"].astype(np.float32), zt["under"].astype(np.float32)
    before = [x.copy() for x in (paint, alpha, base, a.pos)]
    info = {}
    got = srcproject.finish(a, base, paint, alpha, zt, info)
    want, want_info = _finish(a, base, paint, alpha, zt)
    _same(got, want)
    _same(info, want_info)
    _same([paint, alpha, base, a.pos], before)


def test_the_neck_is_shifted_as_by_the_field_of_every_texel(layout):
    a, paint, _, _, rng = layout
    dh, db = (np.where(rng.random(3000) < 0.7, rng.random(3000), 0.0) for _ in range(2))
    nh, nb = rng.random((3000, 3)) * dh[:, None], (0.2 + 0.5 * rng.random((3000, 3))) * db[:, None]
    y0, y1, (cx, cz), width = 0.12, 0.2, (0.15, 0.0), 0.12
    y = a.pos[:, 1]
    band = face.smoothstep(y0 - 0.04, y0, y) * (1.0 - face.smoothstep(y1, y1 + 0.33 * (y1 - y0), y))
    band = band * (1.0 - face.smoothstep(0.8 * width, width, np.hypot(a.pos[:, 0] - cx, a.pos[:, 2] - cz)))
    both = (dh > 1e-9) & (db > 1e-9) & (band > 0)
    ch, cb = nh / np.maximum(dh, 1e-12)[:, None], nb / np.maximum(db, 1e-12)[:, None]
    shift, reach = _correction(a, np.where(both[:, None], ch - cb, 0.0), np.where(both, np.minimum(dh, db) / np.maximum(dh + db, 1e-12), 0.0))
    k = reach * band
    touch = (k > 1e-6) & (db > 1e-9)
    want = paint.copy()
    c = np.clip(cb[touch] + shift[touch] * k[touch, None], 0.0, 1.0)
    want[touch] = (nh[touch] + c * db[touch, None]) / np.maximum(dh[touch] + db[touch], 1e-12)[:, None]
    assert 0 < touch.sum() < 3000
    _same(srcproject.neck_tone_match(a, {"head": (nh, dh), "body": (nb, db)}, {"neck": (y0, y1), "chin": {"centre": (cx, cz), "width": width}}, paint), want)


def test_the_models_own_colour_under_a_fill_keeps_its_precision(layout):
    """Too little face to know a skin colour by: the fill is the model's own colour, in single precision throughout."""
    a, paint, alpha, base, rng = layout
    base = base.astype(np.float32)
    zt = {"face": np.zeros(3000, np.float32), "fill": (0.6 + 0.4 * rng.random(3000)).astype(np.float32),
          "keep": np.zeros(3000, bool), "under": np.zeros(3000, np.float32)}
    alpha = np.zeros(3000, np.float32)
    assert srcproject.skin_tone(a, base.reshape(-1, 3)[a.idx], paint, alpha, zt).dtype == np.float32
    _same(srcproject.finish(a, base, paint, alpha, zt), _finish(a, base, paint, alpha, zt)[0])


@pytest.mark.parametrize("odd", [0, 0.1])
def test_the_join_is_levelled_as_by_the_field_of_every_texel(layout, odd, monkeypatch):
    """One later view, with and without texels too far from the first field, which is then made again without them."""
    monkeypatch.setattr(srcproject, "TONE_MIN", 100)
    a, paint, _, _, rng = layout
    first, sel = np.flatnonzero(a.pos[:, 0] < 0.2), np.flatnonzero(a.pos[:, 0] > 0.1)
    w0, w = np.full(len(first), 0.9), 0.04 + 0.5 * rng.random(len(sel))
    col = np.clip(paint[sel] + [0.03, -0.02, 0.01] + (0.1 if odd else 0) * np.sin(a.pos[sel, 1:2] * 30) + (rng.random((len(sel), 1)) < odd) * 0.2, 0, 1)
    rw = np.zeros(3000)
    rw[first] = w0 ** 2
    rn = np.zeros((3000, 3))
    rn[first] = paint[first] * (w0 ** 2)[:, None]
    m = (w > srcproject.TONE_SEEN) & (rw[sel] > srcproject.TONE_SEEN ** 2) & ~a.is_gut[sel]
    ref = rn[sel[m]] / rw[sel[m]][:, None]
    ok = srcproject._guarded(ref, col[m])
    at = np.flatnonzero(m)[ok]
    tex = sel[at]
    delta, alpha = np.zeros((3000, 3)), np.zeros(3000)
    delta[tex], alpha[tex] = ref[ok] - col[at], np.clip(w[at] / 0.3, 0.0, 1.0)
    corr, reach = _correction(a, delta, alpha, srcproject.JOIN_CELL)
    far = np.abs(delta[tex] - corr[tex]).max(1) > srcproject.JOIN_RES
    assert far.any() == bool(odd) and (~far).sum() >= 100
    if far.any():
        alpha[tex[far]] = 0.0
        corr, reach = _correction(a, delta, alpha, srcproject.JOIN_CELL)
    fld = np.clip(corr[sel], -srcproject.JOIN_MAX, srcproject.JOIN_MAX) * reach[sel][:, None]
    cols, rec = srcproject.tone_adjust(a, [SimpleNamespace(name="picture"), SimpleNamespace(name="left")],
                                       [{"sel": first, "w": w0}, {"sel": sel, "w": w}], [{"col": paint[first]}, {"col": col}])
    _same(cols, [paint[first], np.clip(col + fld, 0.0, 1.0)])
    assert rec["left"] == {"shared": int(ok.sum()), "matched": True, "field_median": round(float(np.median(np.abs(fld).max(1))), 4),
                           "field_texels": int((np.abs(fld).max(1) > 0.005).sum())}


def test_the_cells_are_made_once_and_belong_to_one_run(layout, monkeypatch):
    a, paint, alpha, base, rng = layout
    made, real = [], srcproject._Cells.__init__
    monkeypatch.setattr(srcproject._Cells, "__init__", lambda self, atlas, cell: made.append(cell) or real(self, atlas, cell))
    for _ in range(2):
        srcproject.surface_correction(a, paint, alpha)
    srcproject.surface_correction(a, paint, alpha, 0.02)
    assert made == ([0.012, 0.02] if hasattr(a, "cells") else [0.012, 0.012, 0.02])
    b = SimpleNamespace(T=T, pos=a.pos, idx=a.idx, is_gut=a.is_gut)
    seen = []
    monkeypatch.setattr(srcproject, "zone_texels", lambda *x: None)
    monkeypatch.setattr(srcproject, "head_tone_offsets", lambda *x: (None, None))
    monkeypatch.setattr(srcproject, "blend", lambda *x, **k: (paint, alpha, None))
    monkeypatch.setattr(srcproject, "tone_adjust", lambda at, *x: seen.append(at.cells) or ([], {}))
    monkeypatch.setattr(srcproject, "finish", lambda at, *x: seen.append(at.cells) or base)
    srcproject.compose(b, [], [], 1, base)
    srcproject.compose(b, [], [], 1, base)
    assert seen[0] is seen[1] and seen[0] == {} and seen[2] is not seen[0] and not hasattr(b, "cells")


def test_cells_left_by_a_run_that_failed_are_not_met_again(layout, monkeypatch):
    a, _, _, base, _ = layout
    a.cells = {0.012: "of another run"}
    seen = []

    monkeypatch.setattr(srcproject, "zone_texels", lambda *x: None)
    monkeypatch.setattr(srcproject, "head_tone_offsets", lambda *x: (None, None))
    monkeypatch.setattr(srcproject, "tone_adjust", lambda atlas, *x: seen.append(dict(atlas.cells)) or ([], {}))
    monkeypatch.setattr(srcproject, "blend", lambda *x, **k: (None, None, None))
    monkeypatch.setattr(srcproject, "finish", lambda *x: base)
    srcproject.compose(a, [], [], 1, base)
    assert seen == [{}]


def test_a_compose_that_raises_leaves_no_cells_on_the_atlas(layout, monkeypatch):
    a, _, _, base, _ = layout

    def fail(atlas, *x):
        srcproject.surface_correction(atlas, np.zeros((len(atlas.pos), 3)), np.ones(len(atlas.pos)))
        assert atlas.cells
        raise RuntimeError("stopped")

    monkeypatch.setattr(srcproject, "zone_texels", lambda *x: None)
    monkeypatch.setattr(srcproject, "head_tone_offsets", lambda *x: (None, None))
    monkeypatch.setattr(srcproject, "tone_adjust", lambda *x: ([], {}))
    monkeypatch.setattr(srcproject, "blend", lambda *x, **k: (None, None, None))
    monkeypatch.setattr(srcproject, "finish", fail)
    with pytest.raises(RuntimeError, match="stopped"):
        srcproject.compose(a, [], [], 1, base)
    assert not hasattr(a, "cells")


def test_chunked_work_gives_the_bytes_of_one_whole_call(monkeypatch):
    """compose's lookups run by chunks on threads; every number must be that of the whole call."""
    monkeypatch.setattr(srcproject, "CHUNK", 64)
    rng = np.random.default_rng(3)
    img = rng.random((37, 41, 3))
    x, y = rng.random((2, 1001, 1)) * 45 - 2
    a, b, k = rng.random((1001, 3)), rng.random((1001, 3)), rng.random(1001)

    def work():
        return [srcproject.catmull(img, x, y), srcproject._sample(img, x[:, 0], y[:, 0]), srcproject._sample(img, a[:, :2] * 40, a[:, 1:] * 36),
                srcproject._lab(a), srcproject._smoothstep(0.2, 0.7, k), srcproject._mix(a, b, k),
                srcproject.apply_head_tone(a, srcproject.HeadTone(np.array([-0.1, 0.05, 0.0]), np.array([0.6, 0.5, 0.4])))]

    whole = work()
    with srcproject.chunked():
        parts = work()
    for one, many in zip(whole, parts):
        assert one.dtype == many.dtype and one.shape == many.shape and one.tobytes() == many.tobytes()


def test_chunk_threads_are_used_only_inside_chunked(monkeypatch):
    monkeypatch.setattr(srcproject, "CHUNK", 4)
    calls = []

    def fn(s):
        calls.append(s)
        return np.arange(10.0)[s]

    srcproject.by_chunks(fn, 10)
    assert calls == [slice(None)]
    calls.clear()
    with srcproject.chunked():
        assert srcproject.by_chunks(fn, 10).tolist() == list(range(10))
    assert len(calls) == 3


@pytest.mark.parametrize("cell", [0.05, 0.004])
def test_cells_from_marked_cells_equal_those_from_every_texel(monkeypatch, cell):
    rng = np.random.default_rng(5)
    atlas = SimpleNamespace(pos=rng.random((3000, 3)) * np.array([1.0, 1.8, 0.4]))
    monkeypatch.setattr(srcproject, "BRICKS_FROM", 1000)
    marked = srcproject._Cells(atlas, cell)
    monkeypatch.setattr(srcproject, "CELLS_MARKED", 0)
    plain = srcproject._Cells(atlas, cell)
    assert (marked.bricks is None) == (plain.bricks is None)
    assert marked.size == plain.size and marked.flat.tobytes() == plain.flat.tobytes()


def test_work_on_a_chunk_thread_is_never_spread_again(monkeypatch):
    """A pool task that itself asks for chunks makes one whole call instead of waiting on the pool it runs on."""
    monkeypatch.setattr(srcproject, "CHUNK", 4)
    monkeypatch.setattr(srcproject, "WORKERS", 1)
    monkeypatch.setattr(srcproject, "_chunk_pool", None)
    inner = []

    def leaf(s):
        return np.arange(10.0)[s]

    def outer(s):
        with srcproject.chunked():
            inner.append(srcproject.by_chunks(leaf, 10).tolist())
        return np.arange(12.0)[s]

    with srcproject.chunked():
        assert srcproject.by_chunks(outer, 12).tolist() == list(range(12))
    assert inner and all(x == list(range(10)) for x in inner)
    srcproject._chunk_pool.shutdown()
    monkeypatch.setattr(srcproject, "_chunk_pool", None)
