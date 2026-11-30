"""A vehicle's wheels found as cylinders (blender/wheelfit.py), on invented shapes, and what step 5 says about the ones it
could not cut."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

from tests.machine_tools import blender as machine_blender
from vgac import declared_parts as dp, guidance

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vgac" / "blender"))
import moving_parts as mp  # noqa: E402
import wheelfit as wf  # noqa: E402

TURN = trimesh.transformations.rotation_matrix(np.pi / 2, (0, 1, 0))  # z to x: an axle across the vehicle


def tube(radius, width, centre, inner=0.0, sections=32):
    m = (trimesh.creation.annulus(inner, radius, width, sections=sections) if inner
         else trimesh.creation.cylinder(radius, width, sections=sections))
    m.apply_transform(TURN)
    m.apply_translation(centre)
    return m


def spoked(centre, radius=0.4, width=0.2, sections=32):
    """A tyre, a hub and five thick spokes: most of its points do not lie on a surface of revolution."""
    parts = [tube(radius, width, centre, inner=0.8 * radius, sections=sections), tube(0.15 * radius, width, centre)]
    for k in range(5):
        a = 2 * np.pi * k / 5
        box = trimesh.creation.box((0.5 * width, 0.12 * radius, 0.7 * radius))
        v, f = trimesh.remesh.subdivide(*trimesh.remesh.subdivide(box.vertices, box.faces))
        m = trimesh.Trimesh(v, f)
        m.apply_translation((0, 0, 0.48 * radius))
        m.apply_transform(trimesh.transformations.rotation_matrix(a, (1, 0, 0)))
        m.apply_translation(centre)
        parts.append(m)
    return trimesh.util.concatenate(parts)


def lugged(centre, radius=0.5, width=0.4):
    """A tyre whose tread is slanted blocks: hardly a normal on it meets the axle."""
    parts = [tube(0.86 * radius, width, centre)]
    for k in range(18):
        box = trimesh.creation.box((width, 0.1 * radius, 0.16 * radius))
        box.apply_transform(trimesh.transformations.rotation_matrix(0.5, (0, 0, 1)))
        box.apply_transform(trimesh.transformations.rotation_matrix(0.35, (1, 0, 0)))
        box.apply_translation((0, 0, 0.92 * radius))
        box.apply_transform(trimesh.transformations.rotation_matrix(2 * np.pi * k / 18, (1, 0, 0)))
        box.apply_translation(centre)
        parts.append(box)
    return trimesh.util.concatenate(parts)


def car(wheel=spoked, radius=0.4, skip=(), axle=False, **kw):
    """A dense body on four wheels: most of the mesh's points are the body's. -> (points, faces, wheel middles)."""
    at = [(x, y, radius) for x in (-0.8, 0.8) for y in (-1.4, 1.4)]
    body = trimesh.creation.box((1.2, 4.0, 0.7), trimesh.transformations.translation_matrix((0, 0, 1.3)))
    v, f = trimesh.remesh.subdivide_to_size(body.vertices, body.faces, max_edge=0.08)
    parts = [trimesh.Trimesh(v, f)] + [wheel(c, radius, **kw) for i, c in enumerate(at) if i not in skip]
    if axle:
        parts += [tube(0.08, 1.6, (0, y, radius)) for y in (-1.4, 1.4)]
    m = trimesh.util.concatenate(parts)
    return np.asarray(m.vertices), np.asarray(m.faces), [np.array(c) for i, c in enumerate(at) if i not in skip]


def search(co, faces, points=(), **kw):
    said = {}
    _, _, info = mp.find_pieces(co, faces, list(points), kind="spin", info=True, rolls=True, say=said, **kw)
    return info, said


def finds(info, at):
    return len(info) == len(at) and all(min(np.linalg.norm(i["centre"] - c) for i in info) < 0.06 for c in at)


@pytest.mark.parametrize("wheel", [spoked, lugged])
def test_spoked_and_lugged_wheels_are_found_with_nothing_placed(wheel):
    co, faces, at = car(wheel)
    info, said = search(co, faces)
    assert finds(info, at) and said["missing"] == []
    assert all(abs(i["axis"][0]) > 0.99 for i in info)


def test_a_plain_wheel_with_few_points_is_found_and_keeps_its_points():
    co, faces, at = car(lambda c, r: tube(r, 0.2, c, sections=12))
    _, pieces, info = mp.find_pieces(co, faces, [], kind="spin", info=True, rolls=True)
    assert finds(info, at) and all(p.sum() >= 24 for p in pieces)


@pytest.mark.parametrize("wheel", [spoked, lugged])
@pytest.mark.parametrize("spot", [(0.0, 0.0), (0.0, -0.9), (0.5, 0.4), (-0.85, 0.1)])
def test_a_click_anywhere_on_a_wheel_gives_that_wheel(wheel, spot):
    co, faces, at = car(wheel)
    c = max(at, key=lambda c: (c[0], c[1]))
    info, said = search(co, faces, [c + [0.1, spot[0] * 0.4, spot[1] * 0.4]])
    assert finds(info, [c]) and said["not_cut"] == []


def test_marking_one_wheel_keeps_the_ones_the_search_finds():
    co, faces, at = car()
    info, _ = search(co, faces, [at[0] + [-0.1, 0.0, -0.3]], search=True)
    assert finds(info, at)


def test_the_wheel_ends_where_its_tyre_ends_and_leaves_the_axle():
    co, faces, at = car(axle=True)
    s = wf.Surface(*_welded(co, faces))
    for w in wf.find(s)[0]:
        g = wf.region(s, w)
        assert abs((g["lo2"] + g["hi2"]) / 2) < 0.04 and g["hi2"] - g["lo2"] < 0.3
        assert abs(abs(w["centre"][0]) - 0.8) < 0.03


def _welded(co, faces):
    inv, w = mp.weld(co)
    return w, inv[faces]


def test_a_click_off_any_wheel_cuts_nothing_and_says_why():
    co, faces, _ = car()
    info, said = search(co, faces, [[0.0, 0.0, 1.65]])
    assert info == [] and [x["why"] in dp.WHEEL_WHY for x in said["not_cut"]] == [True]


@pytest.mark.parametrize("what", ["barrel", "bent leg", "arch", "lamp"])
def test_other_round_things_are_not_wheels(what):
    body = trimesh.creation.box((1.2, 4.0, 0.7), trimesh.transformations.translation_matrix((0, 0, 1.3)))
    if what == "barrel":
        round_ = tube(0.5, 1.6, (0, 0, 0.5))
    elif what == "lamp":
        round_ = tube(0.2, 0.15, (0.6, 1.0, 1.4))
    else:
        m = trimesh.creation.annulus(0.45, 0.5, 0.1, sections=48)
        keep = (m.triangles_center[:, 0] > 0) if what == "bent leg" else (m.triangles_center[:, 0] < 0)
        m = trimesh.Trimesh(m.vertices, m.faces[keep], process=False)
        m.apply_transform(TURN)  # x to -z: the kept half hangs below its middle, or stands over it
        m.apply_translation((0.6, 0, 0.5))
        round_ = m
    m = trimesh.util.concatenate([body, round_])
    assert search(np.asarray(m.vertices), np.asarray(m.faces))[0] == []


def test_a_place_the_found_wheels_point_to_is_named_when_nothing_is_there():
    co, faces, at = car(skip=(3,))
    info, said = search(co, faces)
    assert finds(info, at) and len(said["missing"]) == 1
    assert np.allclose(said["missing"][0], mp.blender_to_gltf((0.8, 1.4, 0.4)), atol=0.06)


def test_a_loose_shred_beside_a_wheel_goes_with_it_and_the_body_does_not():
    wheel = tube(0.4, 0.2, (0, 0, 0.4))
    shred = trimesh.creation.box((0.02, 0.05, 0.05), trimesh.transformations.translation_matrix((0.16, 0, 0.75)))
    body = trimesh.creation.box((1.0, 3.0, 0.5), trimesh.transformations.translation_matrix((0.9, 0, 1.0)))
    m = trimesh.util.concatenate([wheel, shred, body])
    s = wf.Surface(*_welded(m.vertices, m.faces))
    w, _ = wf.at(s, (-0.1, 0.0, 0.2))
    g = wf.region(s, w)
    mine = wf.faces(s, w, g)
    out = wf.scraps(s, ~mine, [(w, g, 1.0)])
    n, k = len(wheel.faces), len(shred.faces)
    assert mine[:n].all() and (out[n:n + k] == 0).all() and (out[n + k:] == -1).all() and not mine[n + k:].any()


def bicycle(guard=True, lump=False):
    """A frame on two narrow wheels, a fork on both sides of each and a mudguard close over the top. -> (points, faces, wheel
    middles, how many faces come before the fork's and the guard's)."""
    at = [(0.0, y, 0.8) for y in (-1.3, 1.3)]
    parts, fixed = [], [trimesh.creation.box((0.1, 2.6, 0.3), trimesh.transformations.translation_matrix((0, 0, 2.0)))]
    for x, y, z in at:
        parts += [tube(0.8, 0.16, (x, y, z), inner=0.68, sections=96), tube(0.06, 0.16, (x, y, z))]
        for k in range(12):
            box = trimesh.creation.box((0.02, 0.02, 0.72), trimesh.transformations.translation_matrix((0, 0, 0.36)))
            box.apply_transform(trimesh.transformations.rotation_matrix(np.pi * k / 6, (1, 0, 0)))
            box.apply_translation((x, y, z))
            parts.append(box)
        for side in (-0.13, 0.13):
            fixed.append(trimesh.creation.box((0.06, 0.1, 1.3), trimesh.transformations.translation_matrix((side, y, z + 0.6))))
        if guard:
            m = trimesh.creation.annulus(0.83, 0.86, 0.2, sections=96)
            m.apply_transform(TURN)
            m = m.submesh([m.triangles_center[:, 2] > 0], append=True)
            m.apply_translation((x, y, z))
            fixed.append(m)
        if lump:  # a fixed box between the hub and the tyre
            fixed.append(trimesh.creation.box((0.14, 0.4, 0.4), trimesh.transformations.translation_matrix((x, y + 0.35, z))))
    m = trimesh.util.concatenate(parts + fixed)
    return np.asarray(m.vertices), np.asarray(m.faces), [np.array(c) for c in at], sum(len(p.faces) for p in parts)


@pytest.mark.parametrize("guard", [False, True])
def test_a_bicycles_fork_and_mudguard_stay_on_the_bicycle(guard):
    co, faces, at, n = bicycle(guard)
    s = wf.Surface(*_welded(co, faces))
    found, _ = wf.find(s)
    assert len(found) == 2 and all(min(np.linalg.norm(w["centre"] - c) for c in at) < 0.04 for w in found)
    for w in found:
        g = wf.region(s, w)
        assert abs(w["outer"] - 0.8) < 0.02 and w["centre"][0] + g["hi"] < 0.1 and w["centre"][0] + g["lo"] > -0.1
        mine = wf.faces(s, w, g)
        assert mine[:n].any() and not mine[n:].any() and wf.clean(s, mine, w)


def test_a_wheel_with_a_fixed_lump_beside_its_hub_is_not_clean():
    co, faces, at, n = bicycle(lump=True)
    s = wf.Surface(*_welded(co, faces))
    w = wf.find(s)[0][0]
    assert not wf.clean(s, wf.faces(s, w), w)


def test_a_wheel_that_runs_on_into_the_body_is_not_clean():
    co, faces, _ = car(lambda c, r: tube(r, 0.5, c, sections=96))
    s = wf.Surface(*_welded(co, faces))
    w = wf.find(s)[0][0]
    mine = wf.faces(s, w)
    assert wf.clean(s, mine, w)
    _, r, _, ang = wf._polar(s.wco[s.wf].mean(axis=1), w["centre"], w["axis"])
    mine &= ~((r > 0.6 * w["outer"]) & (np.floor((ang + np.pi) / (2 * np.pi) * 24) % 2 == 0))  # as if every other patch were body
    assert not wf.clean(s, mine, w)


@pytest.mark.parametrize("gap, size, twins", [(0.1, 1.0, 2), (0.3, 1.0, 0), (0.1, 0.8, 0)])
def test_two_tyres_of_a_size_side_by_side_on_one_axle_are_one_wheel(gap, size, twins):
    co, faces, at = car(lambda c, r: tube(r, 0.2, c))
    more = [tube(0.4 * size, 0.2, (np.sign(c[0]) * (abs(c[0]) - 0.2 - gap), c[1], 0.4 * size)) for c in at if c[1] > 0]
    m = trimesh.util.concatenate([trimesh.Trimesh(co, faces, process=False)] + more)
    info, _ = search(np.asarray(m.vertices), np.asarray(m.faces))
    twin = [i for i in info if i["wheel"].get("twin")]
    assert len(twin) == twins and len(info) >= 4
    for i in twin:
        assert abs(abs(i["centre"][0]) - 0.65) < 0.04 and i["wheel"]["hi"] - i["wheel"]["lo"] > 0.45


def test_a_wheels_own_inner_face_goes_with_it_and_the_axle_stays():
    co, faces, _ = car(lambda c, r: trimesh.util.concatenate([tube(r, 0.2, c), tube(0.5 * r, 0.06, (c[0] - np.sign(c[0]) * 0.12, c[1], c[2]))]), axle=True)
    s = wf.Surface(*_welded(co, faces))
    for w in wf.find(s)[0]:
        g = wf.region(s, w)
        assert 0.14 < (-g["lo2"] if w["centre"][0] > 0 else g["hi2"]) < 0.19


def _fine(m, edge=0.04):
    v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=edge)
    return trimesh.Trimesh(v, f, process=False)


def slabbed(slab, squash=1.0):
    """A wheel in a car and a slab of the body over its inner side. -> (Surface, the wheel, which faces are the slab's, which are the
    wheel's: masks)"""
    at = [np.array((x, y, 0.4)) for x in (-0.8, 0.8) for y in (-1.4, 1.4)]
    wheel = _fine(tube(0.4, 0.24, at[-1], sections=64))
    wheel.apply_translation(-at[-1])
    wheel.apply_scale([1, 1, squash])
    wheel.apply_translation(at[-1] + [0, 0, 0.4 * (squash - 1)])
    rest = [_fine(tube(0.4, 0.24, c, sections=64)) for c in at[:-1]]
    box = trimesh.creation.box((1.2, 4.0, 0.7), trimesh.transformations.translation_matrix((0, 0, 1.3)))
    parts = [wheel, *rest, _fine(box, 0.1)]
    x = at[-1][0] - 0.12 - (0.02 if slab else 0)
    if slab:
        a = np.linspace(0.35 * np.pi, 0.75 * np.pi, 24)
        ring = np.array([[x, at[-1][1] + r * np.cos(t), 0.4 + r * np.sin(t)] for t in a for r in (0.28, 0.34, 0.41)])
        tri = [t for i in range(23) for j in range(2) for t in ([3 * i + j, 3 * i + j + 1, 3 * i + j + 3], [3 * i + j + 1, 3 * i + j + 4, 3 * i + j + 3])]
        parts.append(trimesh.Trimesh(ring, tri, process=False))
    m = trimesh.util.concatenate(parts)
    s = wf.Surface(*_welded(np.asarray(m.vertices), np.asarray(m.faces)))
    n = len(wheel.faces)
    slabs = np.zeros(len(m.faces), dtype=bool)
    if slab:
        slabs[-len(parts[-1].faces):] = True
    wheel_ = np.zeros(len(m.faces), dtype=bool)
    wheel_[:n] = True
    w = min(wf.find(s)[0], key=lambda w: np.linalg.norm(w["centre"] - at[-1]))
    w["profile"] = wf.profile(s, w)
    return s, w, slabs, wheel_


def test_a_loose_slab_beside_the_tyre_stays_with_the_body():
    s, w, slab, wheel = slabbed(True)
    out = wf.trim(s, wheel | slab, w)
    assert not out[slab].any() and out[wheel].all()


@pytest.mark.parametrize("squash", [1.0, 1.06])
def test_a_wheel_without_a_slab_keeps_every_face(squash):
    s, w, _, wheel = slabbed(False, squash=squash)
    mine = wf.faces(s, w)
    out = wf.trim(s, mine, w)
    assert out[wheel & mine].mean() > 0.99


def test_a_shred_that_goes_round_is_not_a_shred():
    s, w, slab, wheel = slabbed(True)
    idx = np.where(wheel | slab)[0]
    bad = wf.shreds(s, idx, w)
    assert bad[slab[idx]].all() and not bad[wheel[idx]].any()


def test_a_single_triangle_cut_off_from_its_kind_goes_to_what_it_touches():
    m = trimesh.creation.icosphere(subdivisions=2)
    s = wf.Surface(m.vertices, m.faces)
    owner = np.zeros(len(m.faces), dtype=int)
    owner[7] = -1
    assert (wf.lone(s, owner, [0]) == 0).all()
    owner[:] = 2
    owner[7] = -1
    assert (wf.lone(s, owner, [0]) == owner).all()  # a piece that is not a wheel is left as it is


def _tyre(n=96, m=48, half=0.3):
    """A round tyre about x (centre at the origin, radius 1): a ring of round section. -> (vertices, faces)"""
    a, b = np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(0, 2 * np.pi, m, endpoint=False)
    A, B = np.meshgrid(a, b, indexing="ij")
    r = 0.7 + half * np.cos(B)
    v = np.stack([half * np.sin(B), r * np.cos(A), r * np.sin(A)], axis=-1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
    k = lambda i, j: (i % n) * m + j % m  # noqa: E731
    f = np.concatenate([np.stack([k(i, j), k(i + 1, j), k(i + 1, j + 1)], -1), np.stack([k(i, j), k(i + 1, j + 1), k(i, j + 1)], -1)]).reshape(-1, 3)
    return v, f


TYRE = {"centre": np.zeros(3), "axis": np.array((1.0, 0.0, 0.0)), "outer": 1.0}


def _tyre_line():
    return wf.outline(_tyre(192, 96)[0], TYRE)


def _hole(turn, way, size=0.35, n=24):
    """The edge of a hole in the tyre, about a turn and a direction across it (0 the tread, a quarter turn the side)."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    b, c = way + size / 0.3 * np.sin(a), turn + size * np.cos(a)
    r = 0.7 + 0.3 * np.cos(b)
    return np.c_[0.3 * np.sin(b), r * np.cos(c), r * np.sin(c)]


def _off(p):
    """How far points lie off the round tyre."""
    return np.abs(np.hypot(np.hypot(p[:, 1], p[:, 2]) - 0.7, p[:, 0]) - 0.3)


def test_the_outline_across_a_tyre_is_read_below_the_axle_only():
    v, _ = _tyre(192, 96)
    line = wf.outline(v, TYRE)
    high = v.copy()
    high[v[:, 2] > 0.1] *= 1.3  # whatever stands over the upper half
    assert np.allclose(wf.outline(high, TYRE), line)
    assert wf.outline(v[v[:, 2] > 0], TYRE) is None  # nothing of it shows below
    tyre = line[line[:, 0] > 0.6]
    assert np.abs(np.hypot(tyre[:, 0] - 0.7, tyre[:, 1]) - 0.3).max() < 0.02


def test_a_point_put_on_the_outline_and_back_is_where_it_was():
    line = _tyre_line()
    p = np.r_[_hole(1.2, 0.0), _hole(0.4, 0.7)]
    along, high, ang = wf.on_outline(p, TYRE, line)
    assert np.abs(wf.off_outline(along, high, ang, TYRE, line) - p).max() < 0.03


@pytest.mark.parametrize("way", [0.0, 0.6, -0.6])
def test_the_inner_points_of_a_fill_lie_on_the_tyre(way):
    ring = _hole(1.4, way)
    fill = wf.Fill(ring, TYRE, _tyre_line())
    assert fill.fits
    laid = [fill.spread(k, 60)[1] for k in range(3)]
    assert all(len(p) for p in laid) and max(_off(p).max() for p in laid) < 0.05
    top = ring.mean(axis=0)
    assert _off(top[None])[0] > 0.05  # the middle of a fan does not
    for out, fan, f in fill.webs(top):
        assert _off(out).max() < 0.06 and len(fan) == len(out) and set(f.ravel()) == set(range(len(ring) + len(out)))
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        _, n = np.unique(e, axis=0, return_counts=True)
        assert (n == 1).sum() == len(ring) and n.max() == 2  # it closes the hole, and nothing is laid twice


def test_a_fill_nearer_the_outline_measures_nearer():
    ring = _hole(1.4, 0.0)
    fill = wf.Fill(ring, TYRE, _tyre_line())
    n = len(ring)
    fan = fill.apart(ring.mean(axis=0)[None], np.array([[n, i, (i + 1) % n] for i in range(n)]))
    out, _, f = next(fill.webs(ring.mean(axis=0)))
    assert fill.apart(out, f) < 0.6 * fan


def test_a_hub_end_keeps_its_fan():
    a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = np.c_[np.full(16, 0.3), 0.2 * np.cos(a), 0.2 * np.sin(a)]
    assert not wf.Fill(ring, TYRE, _tyre_line()).fits


def test_a_fold_a_thin_triangle_and_an_empty_one_are_counted():
    p = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0.1, 0.9, 0.01), (0.5, 0.001, 0)], dtype=float)
    assert wf.flaws(p, np.array([(0, 1, 2)]))[0] == (0, 0, 0)
    (fold, _, _), bad = wf.flaws(p, np.array([(0, 1, 2), (1, 0, 3)]))
    assert fold == 1 and bad.all()
    assert wf.flaws(p, np.array([(0, 1, 4)]))[0][1] == 1
    assert wf.flaws(p, np.array([(0, 1, 1)]))[0][2] == 1


def test_a_failure_while_shaping_a_fill_is_put_on_the_row_and_goes_no_further(monkeypatch):
    def fails(ob, wheel):
        raise ValueError("no outline")
    monkeypatch.setattr(mp, "_shape_caps", fails)
    row = {"node": "wheels_1"}
    mp._shape_or_fan(None, TYRE, row)
    assert row["fan_kept"] == "ValueError: no outline"
    monkeypatch.setattr(mp, "_shape_caps", lambda ob, wheel: None)
    row = {"node": "wheels_1"}
    mp._shape_or_fan(None, TYRE, row)
    assert row == {"node": "wheels_1"}


FILL_SCRIPT = """
import sys, json, bpy, bmesh
import numpy as np
scripts, out = sys.argv[-2:]
sys.path.insert(0, scripts)
import moving_parts as mp
N, M = 96, 48
at = lambda i, j: (i % N) * M + j % M
a, b = np.meshgrid(np.linspace(0, 2 * np.pi, N, endpoint=False), np.linspace(0, 2 * np.pi, M, endpoint=False), indexing="ij")
r = 0.7 + 0.3 * np.cos(b)
pts = np.stack([0.3 * np.sin(b), r * np.cos(a), r * np.sin(a)], axis=-1).reshape(-1, 3).tolist()
gone = {(i, j % M) for lo in (14, 28) for i in range(lo, lo + 7) for j in range(-3, 4)}
quads = [(at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)) for i in range(N) for j in range(M) if (i, j) not in gone]
for lo in (14, 28):  # two holes in the tread, each closed by a fan
    ring = ([at(i, -3) for i in range(lo, lo + 7)] + [at(lo + 7, j) for j in range(-3, 4)]
            + [at(i, 4) for i in range(lo + 7, lo, -1)] + [at(lo, j) for j in range(4, -3, -1)])
    pts.append(np.mean([pts[i] for i in ring], axis=0).tolist())
    quads += [(len(pts) - 1, x, y) for x, y in zip(ring, ring[1:] + ring[:1])]
real, made = mp.wheelfit.Fill, []
def second_fails(*a):
    made.append(1)
    if len(made) == 2:
        raise ValueError("planted")
    return real(*a)
res = {}
for name, kind in (("shaped", real), ("failed", second_fails)):
    me = bpy.data.meshes.new(name)
    me.from_pydata(pts, [], quads)
    cap = me.attributes.new("vgac_cap", "INT", "FACE")
    for p in me.polygons:
        cap.data[p.index].value = int(len(p.vertices) == 3)
    ob, row = bpy.data.objects.new(name, me), {"node": name}
    look = lambda: [[v.co[:] for v in ob.data.vertices], [tuple(p.vertices) for p in ob.data.polygons]]
    was = look()
    mp.wheelfit.Fill = kind
    mp._shape_or_fan(ob, {"centre": np.zeros(3), "axis": np.array((1.0, 0.0, 0.0)), "outer": 1.0}, row)
    res[name] = {"row": row, "same": look() == was, "tries": len(made)}
json.dump(res, open(out, "w"))
"""


@pytest.mark.skipif(machine_blender() is None, reason="needs Blender (VGAC_TEST_BLENDER)")
def test_a_failure_part_way_through_a_wheel_leaves_every_fan_of_it(tmp_path):
    (tmp_path / "s.py").write_text(FILL_SCRIPT, encoding="utf-8")
    out = tmp_path / "out.json"
    run = subprocess.run([str(machine_blender()), "-b", "-t", "2", "--factory-startup", "--python", str(tmp_path / "s.py"), "--",
                          str(Path(mp.__file__).parent), str(out)], capture_output=True, text=True, timeout=300)
    assert out.is_file(), run.stdout[-800:] + run.stderr[-800:]
    res = json.loads(out.read_text())
    assert not res["shaped"]["same"] and "fan_kept" not in res["shaped"]["row"]  # both fills change when nothing fails
    assert res["failed"]["tries"] == 2 and res["failed"]["same"] and res["failed"]["row"]["fan_kept"] == "ValueError: planted"


def _row(x, z):
    return {"name": "wheels", "kind": "spin", "radius": 0.4, "pivot": [x, 0.4, z]}


@pytest.mark.parametrize("rows, spots, words, says", [
    ([(1, 1), (-1, 1), (1, -1), (-1, -1)], [], "a van", []),
    ([(1, 1), (-1, 1), (1, -1)], [], "a van", ["back right"]),
    ([(1, 1), (-1, 1), (1, -1)], [[-1, 0.4, -1]], "a van", ["back right"]),  # said once
    ([(1, -1), (-1, -1)], [], "a wheelbarrow", ["front"]),  # the wheel in the middle at the other end
    ([(1, -1), (-1, -1)], [], "a hand trolley", []),
    ([(0, 1), (0, -1)], [], "a bicycle", []),
    ([(0, 1)], [[0, 0.4, -1]], "a bicycle", ["back"]),
    ([], [[0, 0.4, 1], [0, 0.4, -1]], "a bicycle", ["front", "back"]),
])
def test_a_likely_missing_wheel_is_named_by_its_place(rows, spots, words, says):
    assert dp.missing_wheels([_row(*r) for r in rows], spots, 4.0, "Thing", words) == says


def _side(x, z, axle=(0.0, 0.0, -1.0)):
    return {**_row(x, z), "axis": list(axle)}


THREE = [(0.4, 0.66), (0.4, -0.66), (-1.7, 0.0)]  # a pair facing each other along z and a single wheel at the other end


@pytest.mark.parametrize("gone, says", [(None, []), (0, ["front left"]), (1, ["back left"]), (2, ["right"])])
def test_the_wheels_of_a_model_that_lies_sideways_face_each_other_along_their_axles(gone, says):
    rows = [_side(*p) for i, p in enumerate(THREE) if i != gone]
    assert dp.missing_wheels(rows, [], 4.0, "Thing", "a wheelbarrow") == says


@pytest.mark.parametrize("gone", range(3))
def test_a_place_a_found_wheel_points_to_is_named_on_a_model_that_lies_sideways_too(gone):
    rows = [_side(*p) for i, p in enumerate(THREE) if i != gone]
    x, z = THREE[gone]
    assert dp.wheel_place([x, 0.4, z], rows + [_side(x, z)], 4.0) in dp.missing_wheels(rows, [[x, 0.4, z]], 4.0, "Thing", "a wheelbarrow")


@pytest.mark.parametrize("last", [(1.0, 0.0, 0.0), None])
def test_wheels_whose_axles_disagree_face_each_other_across_the_model(last):
    rows = [_side(*p) for p in THREE[:2]] + [_side(*THREE[2], axle=last) if last else _row(*THREE[2])]
    assert dp.missing_wheels(rows, [], 4.0, "Thing", "a wheelbarrow") == dp.missing_wheels(
        [_row(*p) for p in THREE], [], 4.0, "Thing", "a wheelbarrow") != []


def test_the_check_says_which_point_cut_nothing_and_why():
    rows = [{"point": [0.8, 0.4, 1.4], "why": "rough"}, {"point": [-0.8, 0.4, -1.4], "why": "round"}]
    words = dp.not_cut_words(rows, 4.0)
    assert words[0].startswith("front left: ") and words[1].startswith("back right: ")
    c = guidance.describe_check({"name": "moving_parts", "passed": False, "value": 1, "limit": 1, "vars": {"moved": ["wheels"], "not_cut": words}})
    assert "front left: the round part there is too uneven" in c["help"]


def test_points_on_a_vehicles_wheels_add_to_the_search():
    wheels = {"name": "wheels", "kind": "spin"}
    points = [{"name": "wheels", "kind": "spin", "locations": [[0, 0, 0]]}]
    (row,) = dp.for_run([wheels], points, "vehicle")
    assert row["rolls"] and row["search"]
    (row,) = dp.for_run([wheels], points, "prop_rigid")
    assert row == points[0]
    two = dp.for_run([wheels, {"name": "back wheel", "kind": "spin"}], points, "vehicle")
    assert "search" not in two[0]  # the other part's wheels are not this one's
