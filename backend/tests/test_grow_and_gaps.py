"""face.grow by connected parts and imaging.island_gaps walking only the edge give what the step-by-step versions give,
to the bit; each case where the quick way could differ goes the step-by-step way; neck_handover reads only the front."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from vgac import face, imaging, srcproject


def _same(a, b):
    assert type(a) is type(b) and a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


@pytest.fixture
def steps(monkeypatch):
    """Counts the calls that went the step-by-step way."""
    seen = []
    real = face._grow_steps
    monkeypatch.setattr(face, "_grow_steps", lambda *a: seen.append(a) or real(*a))
    return seen


def _snake(h, w):
    """Rows joined at alternate ends: one path far longer than the sheet is wide."""
    m = np.zeros((h, w), bool)
    m[::2] = True
    for r in range(1, h, 2):
        m[r, (w - 1) if (r // 2) % 2 == 0 else 0] = True
    return m


@pytest.mark.parametrize("seed_at", [0.01, 0.2])
@pytest.mark.parametrize("fill", [0.45, 0.6, 0.9])
def test_grow_is_the_connected_parts_the_seed_touches(steps, seed_at, fill):
    rng = np.random.default_rng(int(fill * 100))
    allowed = rng.random((90, 130)) < fill
    seed = rng.random((90, 130)) < seed_at
    got = face.grow(seed, allowed)
    _same(got, face._grow_steps(seed, allowed))
    assert got.any() and not got.all() and len(steps) == 1  # the one call above: the quick way was taken


def test_a_path_longer_than_the_steps_goes_the_step_by_step_way(steps):
    allowed = _snake(40, 40)
    seed = np.zeros((40, 40), bool)
    seed[0, 0] = True
    full = face._grow_steps(seed, allowed, 10 ** 6)
    for n in (5, 300, 790, 818):  # 820 texels, the furthest 819 steps from the seed: 818 is one short
        got = face.grow(seed, allowed, n)
        _same(got, face._grow_steps(seed, allowed, n))
        assert got.sum() == n + 1 and not np.array_equal(got, full)
    assert len(steps) == 9  # the whole path above, and each of the four calls with the answer it is checked against
    _same(face.grow(seed, allowed, 819), full)  # long enough: the quick way, the same answer
    assert len(steps) == 9  # no further step-by-step call


def test_a_region_larger_than_the_steps_but_near_the_seed_is_taken_the_quick_way(steps):
    allowed = np.ones((100, 100), bool)
    seed = np.zeros((100, 100), bool)
    seed[50, 50] = True
    _same(face.grow(seed, allowed, 100), face._grow_steps(seed, allowed, 100))  # 9,999 texels, all within 100 steps
    _same(face.grow(seed, allowed, 99), face._grow_steps(seed, allowed, 99))  # the corners are 100 away
    assert len(steps) == 3


@pytest.mark.parametrize("case", ["empty array", "nothing allowed", "no seed inside", "not boolean", "zero steps"])
def test_each_case_the_quick_way_could_get_wrong_goes_the_step_by_step_way(steps, case):
    rng = np.random.default_rng(4)
    allowed = rng.random((30, 40)) < 0.6
    seed = rng.random((30, 40)) < 0.05
    if case == "empty array":
        allowed, seed = np.zeros((0, 40), bool), np.zeros((0, 40), bool)
    elif case == "nothing allowed":
        allowed = np.zeros_like(allowed)
    elif case == "no seed inside":
        seed = ~allowed
    elif case == "not boolean":
        allowed, seed = allowed.astype(np.uint8), seed.astype(np.uint8)
    got = face.grow(seed, allowed, 0 if case == "zero steps" else 4000)
    want = face._grow_steps(seed, allowed, 0 if case == "zero steps" else 4000)
    _same(got, want)
    assert len(steps) == 2  # this call and the one that gave want


def test_fill_holes_is_as_before():
    rng = np.random.default_rng(5)
    mask = rng.random((80, 80)) < 0.55
    border = np.zeros_like(mask)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    _same(face.fill_holes(mask), ~face._grow_steps(border & ~mask, ~mask))


def _labels(rng, h, w, n, share):
    return (rng.integers(1, n + 1, (h, w)) * (rng.random((h, w)) < share)).astype(np.int32)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint16])
@pytest.mark.parametrize("share", [0.02, 0.1, 0.4, 1.0])
def test_island_gaps_walking_the_edge_is_the_whole_sheet_walk(dtype, share):
    rng = np.random.default_rng(int(share * 10))
    for _ in range(20):
        h, w = (int(x) for x in rng.integers(1, 60, 2))
        labels = _labels(rng, h, w, int(rng.integers(1, 30)), share).astype(dtype)
        for px in (0, 1, 3, 8):
            _same(imaging.island_gaps(labels, px), imaging._island_gaps_sheet(labels, px))


def test_two_islands_reaching_a_texel_in_the_same_step_give_it_to_the_same_one():
    labels = np.zeros((7, 9), np.int32)
    labels[3, 1], labels[3, 7], labels[0, 4] = 1, 2, 3  # (3, 4) is three steps from 1 and 2 and from 3
    labels[6, 4] = 4
    _same(imaging.island_gaps(labels, 4), imaging._island_gaps_sheet(labels, 4))
    assert imaging.island_gaps(labels, 4).tolist() == imaging._island_gaps_sheet(labels, 4).tolist()


@pytest.mark.parametrize("case", ["no island", "below zero"])
def test_island_gaps_the_edge_walk_does_not_know_go_over_the_whole_sheet(monkeypatch, case):
    seen = []
    real = imaging._island_gaps_sheet
    monkeypatch.setattr(imaging, "_island_gaps_sheet", lambda *a: seen.append(a) or real(*a))
    labels = np.zeros((6, 6), np.int32)
    if case == "below zero":
        labels[1, 1], labels[4, 4] = 2, -1
        with pytest.raises(ValueError):  # bincount refuses it, as it did before
            imaging.island_gaps(labels, 2)
    else:
        assert imaging.island_gaps(labels, 2).size == 0
    assert len(seen) == 1


def _handover(atlas, parts, zone):
    """neck_handover with each 5 mm step over the whole atlas."""
    (nh, dh), (nb, db) = parts["head"], parts["body"]
    ch, y = zone["chin"], atlas.pos[:, 1]
    fwd = np.array([np.sin(np.radians(float(zone["cam"].yaw_deg))), 0.0, np.cos(np.radians(float(zone["cam"].yaw_deg)))])
    r = np.hypot(atlas.pos[:, 0] - ch["centre"][0], atlas.pos[:, 2] - ch["centre"][1])
    y0 = float(zone["neck"][0])
    top = float(ch["nose_y"]) - 0.5 * float(ch["L"])
    front = (r < 0.7 * ch["width"]) & (atlas.nrm @ fwd > 0.5) & ~atlas.is_gut & ((dh + db) > 1e-9)
    share, hs = [], []
    for yb in np.arange(top, y0 - 0.06, -0.005):
        s_ = front & (y <= yb) & (y > yb - 0.005)
        if s_.sum() < 10:
            continue
        hs.append(yb - 0.0025)
        share.append(float(np.median(dh[s_] / (dh[s_] + db[s_]))))
    return share, hs


@pytest.mark.parametrize("width", [0.05, 0.2, 0.5, "on the edges"])
def test_the_neck_hand_over_reads_the_same_steps(monkeypatch, width):
    rng = np.random.default_rng(7 if isinstance(width, str) else int(width * 100))
    n = 40000
    pos = rng.random((n, 3)) * [0.3, 0.5, 0.3]
    if width == "on the edges":  # every height exactly on a band edge of 5 mm, as the steps compute them
        edges = np.arange(0.4 - 0.05, 0.1 - 0.06, -0.005) - 0.005
        pos[:, 1], width = edges[rng.integers(0, len(edges), n)], 0.2
    atlas = SimpleNamespace(pos=pos, nrm=np.tile([0, 0, 1.0], (n, 1)) * rng.choice([1, -1], (n, 1)), is_gut=rng.random(n) < 0.1)
    dh = rng.random(n) * (pos[:, 1] > 0.2)
    db = rng.random(n) * (pos[:, 1] < 0.3)
    parts = {"head": (rng.random((n, 3)) * dh[:, None], dh), "body": (rng.random((n, 3)) * db[:, None], db)}
    zone = {"neck": (0.1, 0.25), "chin": {"centre": (0.15, 0.15), "width": width, "nose_y": 0.4, "L": 0.1}, "cam": SimpleNamespace(yaw_deg=0.0)}
    seen = []

    class Numpy:  # numpy as srcproject sees it, its medians written down
        def __getattr__(self, name):
            return getattr(np, name)

        @staticmethod
        def median(a, *k, **kw):
            seen.append(np.array(a))
            return np.median(a, *k, **kw)

    monkeypatch.setattr(srcproject, "np", Numpy())
    srcproject.neck_handover(atlas, parts, zone)
    share, hs = _handover(atlas, parts, zone)
    assert len(seen) >= len(share) > 3
    for got, want in zip(seen, share):  # each step's shares, in the same order, so the same middle
        assert float(np.median(got)) == want
