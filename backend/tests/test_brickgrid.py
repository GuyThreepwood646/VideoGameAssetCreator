"""The brick grid gives the dense grid's numbers to the bit: face._box3 and the trilinear read, and every smooth field
of srcproject and lightfix that uses it."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from vgac import brickgrid, face, lightfix, srcproject


def _same(a, b):
    if a is None or b is None:
        return a is b
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _cells(rng, dims, m, wall):
    idx = np.stack([rng.integers(0, d, m) for d in dims], 1)
    if wall:
        a = int(rng.integers(0, 3))
        idx[:, a] = int(rng.integers(0, dims[a]))
    return idx


@pytest.mark.parametrize("seed", range(6))
def test_box3_and_read_equal_the_dense_grid(seed):
    rng = np.random.default_rng(seed)
    for t in range(40):
        dims = tuple(int(x) for x in (rng.integers(1, 45, 3) if t % 3 else rng.choice([1, 7, 8, 9, 16, 17, 33], 3)))
        idx = _cells(rng, dims, int(rng.integers(1, 300)), t % 4 == 0)
        g = brickgrid.Bricks(idx, dims)
        w = rng.normal(size=len(idx)) * rng.choice([1e-6, 1.0, 1e6])
        dense = np.bincount(np.ravel_multi_index(tuple(idx.T), dims), weights=w, minlength=int(np.prod(dims))).reshape(dims)
        bricks = g.total(g.key(idx), w)
        k = (1.0, -2.0, 3.0)[: int(rng.integers(1, 4))]
        if t % 2:  # channels after the three cell axes
            dense, bricks = np.stack([dense * c for c in k], -1), np.stack([bricks * c for c in k], -1)
        r = int(rng.choice([1, 2]))
        for _ in range(int(rng.integers(1, 4))):
            dense, bricks = face._box3(dense, r), g.box3(bricks, r)
        every = np.argwhere(np.ones(dims, bool))
        kept = g.id[tuple((every // brickgrid.BRICK).T)] >= 0
        d = dense.reshape(-1, *dense.shape[3:])
        b = bricks.reshape(-1, *bricks.shape[4:])
        assert _same(d[kept], b[g.key(every[kept])])
        assert not d[~kept].any()  # what is not kept is 0 in the dense grid too
        d4 = dense if dense.ndim == 4 else dense[..., None]
        b4 = bricks if bricks.ndim == 5 else bricks[..., None]
        f = idx + rng.random((len(idx), 3)) - 0.5
        assert _same(srcproject._trilinear_all(d4, f), g.read(b4, f))


@pytest.mark.parametrize("axis", range(3))
def test_a_line_that_leaves_the_bricks_and_comes_back(axis):
    """Texels early in one brick (so the next is not kept) and again past the gap: the running sum carried over the
    gap must hold the cells the first brick's last window did not add, or the later bricks round differently."""
    B = brickgrid.BRICK
    for seed in range(60):
        rng = np.random.default_rng(seed)
        n = 64
        along = np.array([int(rng.integers(0, 2)), B * int(rng.integers(2, 6)) + int(rng.integers(0, B))])
        along = np.concatenate([along, rng.integers(0, n, int(rng.integers(0, 3)))])
        idx = np.ones((len(along), 3), int)
        idx[:, axis] = along
        dims = tuple(n if a == axis else 3 for a in range(3))
        g = brickgrid.Bricks(idx, dims)
        w = rng.normal(size=len(idx)) * 10.0 ** rng.integers(-3, 7, len(idx))
        dense = np.bincount(np.ravel_multi_index(tuple(idx.T), dims), weights=w, minlength=int(np.prod(dims))).reshape(dims)
        bricks = g.total(g.key(idx), w)
        for _ in range(3):
            dense, bricks = face._box3(dense, 2), g.box3(bricks, 2)
        every = np.argwhere(np.ones(dims, bool))
        kept = g.id[tuple((every // B).T)] >= 0
        assert _same(dense.reshape(-1)[kept], bricks.reshape(-1)[g.key(every[kept])]), seed


def test_a_changed_bit_is_seen():
    rng = np.random.default_rng(9)
    dims = (20, 30, 25)
    idx = _cells(rng, dims, 200, True)
    g = brickgrid.Bricks(idx, dims)
    w = rng.random(len(idx))
    dense = face._box3(np.bincount(np.ravel_multi_index(tuple(idx.T), dims), weights=w,
                                   minlength=int(np.prod(dims))).reshape(dims), 2)
    w2 = w.copy()
    w2[17] = np.nextafter(w2[17], 2.0)
    bricks = g.box3(g.total(g.key(idx), w2), 2)
    f = idx.astype(float)
    assert not _same(srcproject._trilinear_all(dense[..., None], f), g.read(bricks[..., None], f))


def test_a_cell_outside_the_bricks_is_refused():
    g = brickgrid.Bricks(np.array([[0, 0, 0]]), (40, 40, 40))
    with pytest.raises(ValueError):
        g.key(np.array([[39, 39, 39]]))


def test_bricks_hold_cells_round_the_texels_only():
    """The surface of a box 8 m across at 12 mm: the dense grid is mostly empty inside, the bricks hold a shell."""
    rng = np.random.default_rng(1)
    pos = _atlas(rng, 30000, 8.0).pos
    cells = srcproject._Cells(SimpleNamespace(pos=pos), 0.012)
    assert cells.bricks is not None
    assert cells.size < int(np.prod(cells.dims)) / 4
    assert srcproject._Cells(SimpleNamespace(pos=pos / 20), 0.012).bricks is None  # small: the whole grid


def _atlas(rng, n, span):
    """A model with a hollow box's surface, as a building is: texels on its six faces."""
    face_ = rng.integers(0, 6, n)
    p = rng.random((n, 3)) * span
    ax, side = face_ // 2, face_ % 2
    p[np.arange(n), ax] = side * span
    T = int(np.ceil(np.sqrt(n * 1.2)))
    idx = np.sort(rng.permutation(T * T)[:n])
    at = SimpleNamespace(T=T, idx=idx, pos=p, is_gut=rng.random(n) < 0.15, src=np.arange(n))
    isl = np.flatnonzero(~at.is_gut)
    at.src[at.is_gut] = rng.choice(isl, int(at.is_gut.sum()))
    cover = np.zeros(T * T, bool)
    cover[idx] = True
    at.cover_ext = cover.reshape(T, T)
    return at


def _both(monkeypatch, fn):
    """fn() with the dense grid, then with bricks (forced on at any size), and whether bricks were made."""
    made = []
    real = brickgrid.Bricks

    def counted(*a):
        made.append(1)
        return real(*a)

    monkeypatch.setattr(srcproject, "BRICKS_FROM", 10**18)
    dense = fn()
    monkeypatch.setattr(srcproject, "BRICKS_FROM", 0)
    monkeypatch.setattr(srcproject, "BRICKS_SHARE", 2.0)
    monkeypatch.setattr(brickgrid, "Bricks", counted)
    bricks = fn()
    return dense, bricks, bool(made)


def _flat(x):
    if isinstance(x, (tuple, list)):
        return [y for v in x for y in _flat(v)]
    if isinstance(x, dict):
        return [y for k in sorted(x) for y in _flat(x[k])]
    return [x]


@pytest.mark.parametrize("seed", range(4))
def test_srcproject_fields_equal_with_bricks(monkeypatch, seed):
    rng = np.random.default_rng(100 + seed)
    at = _atlas(rng, 3000, float(rng.choice([0.6, 1.5])))
    n = len(at.pos)
    paint = np.clip(0.5 + rng.normal(0, 0.1, (n, 3)), 0, 1)
    alpha = np.clip(rng.random(n) * 2 - 0.5, 0, 1)
    base = np.clip(0.4 + rng.normal(0, 0.1, (at.T, at.T, 3)), 0, 1)
    kept = base.reshape(-1, 3)[at.idx]
    delta = np.where((alpha > 0.5)[:, None], paint - kept, 0.0)
    calls = {
        "surface": lambda: srcproject.surface_correction(at, delta, alpha),
        "surface coarse": lambda: srcproject.surface_correction(at, delta, alpha, 0.05, 2, 1),
        "mean": lambda: srcproject._smooth_mean(at, paint, alpha, 0.02, 2),
        "shaded": lambda: srcproject.shaded_fill(at, paint, alpha > 0.5),
        "hole": lambda: srcproject.hole_fill(at, paint, alpha),
        "finish": lambda: srcproject.finish(at, base, paint, alpha),
    }
    for name, fn in calls.items():
        dense, bricks, made = _both(monkeypatch, fn)
        assert made, name
        d, b = _flat(dense), _flat(bricks)
        assert len(d) == len(b) and all(_same(x, y) for x, y in zip(d, b)), name


def test_lightfix_lowpass_equal_with_bricks(monkeypatch):
    rng = np.random.default_rng(7)
    at = _atlas(rng, 4000, 0.8)
    v = rng.normal(size=len(at.pos))

    def run():
        surf = SimpleNamespace(atlas=at, cache={})
        return [lightfix._lowpass(surf, v, lightfix.FEATHER_CELL), lightfix._lowpass(surf, v * 2, lightfix.FEATHER_CELL),
                lightfix._lowpass(surf, v, lightfix.OBSERVED_CELL)]

    dense, bricks, made = _both(monkeypatch, run)
    assert made and all(_same(x, y) for x, y in zip(dense, bricks))


def test_values_that_are_not_finite_use_the_whole_grid(monkeypatch):
    """A running sum through NaN or infinity is not that of the cells beside it: such values are blurred whole."""
    rng = np.random.default_rng(3)
    at = _atlas(rng, 2000, 0.8)
    n = len(at.pos)
    delta = rng.normal(0, 0.1, (n, 3))
    delta[5] = np.nan
    delta[900, 1] = np.inf
    alpha = rng.random(n)
    monkeypatch.setattr(srcproject, "BRICKS_FROM", 10**18)
    dense = srcproject.surface_correction(at, delta, alpha)
    dmean = srcproject._smooth_mean(at, delta, alpha, 0.02, 1)
    monkeypatch.setattr(srcproject, "BRICKS_FROM", 0)
    monkeypatch.setattr(srcproject, "BRICKS_SHARE", 2.0)
    assert all(_same(x, y) for x, y in zip(dense, srcproject.surface_correction(at, delta, alpha)))
    assert all(_same(x, y) for x, y in zip(dmean, srcproject._smooth_mean(at, delta, alpha, 0.02, 1)))
    cells = srcproject._Cells(at, 0.012)
    assert cells.bricks is not None and not cells.fits(3, 2, delta) and cells.fits(3, 2, alpha)


def test_a_blur_reaching_past_the_bricks_uses_the_whole_grid(monkeypatch):
    rng = np.random.default_rng(4)
    at = _atlas(rng, 2000, 0.8)
    n = len(at.pos)
    delta, alpha = rng.normal(0, 0.1, (n, 3)), rng.random(n)
    monkeypatch.setattr(srcproject, "BRICKS_FROM", 0)
    monkeypatch.setattr(srcproject, "BRICKS_SHARE", 2.0)
    cells = srcproject._Cells(at, 0.012)
    assert cells.bricks is not None and cells.fits(3, 2) and not cells.fits(4, 2) and not cells.fits(7, 1)
    far = srcproject.surface_correction(at, delta, alpha, 0.012, 4, 2)
    monkeypatch.setattr(srcproject, "BRICKS_FROM", 10**18)
    assert all(_same(x, y) for x, y in zip(far, srcproject.surface_correction(at, delta, alpha, 0.012, 4, 2)))
