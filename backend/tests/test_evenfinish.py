"""The finish pass (vgac/evenfinish.py): its bytes against the frozen reference, its measured gates on a made model whose true
paint and light are known, and a planted fault for each gate.

No card, no app. The model is a box with one UV island per side. Its paint is known, a copy lit from the right (the left half
darker by 1.15 stops) is the model the pass is given, and the card's copies of the sheet are made exactly from the known paint,
so every reading is against the known paint, in stops. A planted fault is a fault put in on purpose; each gate is also shown to
fail under one. Nothing calls the module yet, and a test says so.
"""

from __future__ import annotations

import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from vgac import evenfinish as F
from vgac import evenlight as E
from vgac import face

cv2.setNumThreads(2)
DATA = Path(__file__).resolve().parent / "data"
SIZE = 384
TEX = 512
VIEWS4 = [(0, 12), (90, 12), (180, 12), (270, 12)]     # level views: the underside is seen by none
DARK = -1.15                                            # stops taken off the left half


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, DATA / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_load("evenlight_reference", "evenlight_frozen.py")
REF = _load("finish_frozen", "finish_frozen.py")


# ---------------------------------------------------------------- the made model
def box(w=1.0, h=1.2, d=0.8):
    """A box, 24 vertices, one UV island per side in a 3 x 2 grid."""
    hx, hy, hz = w / 2, h / 2, d / 2
    sides = [  # origin, u axis, v axis
        ((-hx, -hy, hz), (w, 0, 0), (0, h, 0)), ((hx, -hy, -hz), (-w, 0, 0), (0, h, 0)),
        ((hx, -hy, hz), (0, 0, -d), (0, h, 0)), ((-hx, -hy, -hz), (0, 0, d), (0, h, 0)),
        ((-hx, hy, hz), (w, 0, 0), (0, 0, -d)), ((-hx, -hy, -hz), (w, 0, 0), (0, 0, d))]
    verts, faces, uv = [], [], []
    for k, (o, u, v) in enumerate(sides):
        o, u, v = np.array(o, float), np.array(u, float), np.array(v, float)
        base = len(verts)
        for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
            verts.append(o + u * a + v * b)
            uv.append(((k % 3 + .02 + .96 * a) / 3, 1 - ((k // 3) + .02 + .96 * (1 - b)) / 2))
        faces += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
    v, f = np.array(verts), np.array(faces)
    if np.einsum("ij,ij->i", np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), v[f[:, 0]]).mean() < 0:
        f = f[:, ::-1]
    return {"verts": v, "faces": f, "uv": np.array(uv), "vnormals": face.smooth_normals(v, f)}


@lru_cache(maxsize=None)
def setup():
    """mesh, paint (the known even colour), lit (the left half darker), cov, X, the cut-outs of the lit model and the exact
    evened cut-outs (the known paint drawn from the same cameras)."""
    mesh = box()
    cov, X, N = F.texels(mesh, TEX)
    rng = np.random.default_rng(3)
    base = .25 + .55 * np.abs(N)[:, [2, 0, 1]]
    brush = cv2.GaussianBlur(rng.normal(0, 1, (TEX, TEX)).astype(np.float32), (0, 0), 1.2)[cov] * .08
    paint = np.full((TEX, TEX, 3), 128, np.uint8)
    paint[cov] = np.clip((base * (1 + brush[:, None])) * 255, 8, 247).astype(np.uint8)
    lit = paint.copy()
    left = np.zeros((TEX, TEX), bool)
    left[cov] = X[:, 0] < 0
    lit[left] = E.to_srgb(E.to_linear(paint)[left] * 2 ** DARK)
    cams = F.cameras(mesh, VIEWS4, SIZE)
    cut = [F.render(mesh, lit, c) for c in cams]
    good = [F.render(mesh, paint, c) for c in cams]
    return SimpleNamespace(mesh=mesh, paint=paint, lit=lit, cov=cov, X=X, N=N, left=left, cams=cams, cut=cut, good=good)


def stops(a, b, mask):
    """Mean of the log2 ratio of two sRGB textures over the masked texels, per texel then over the channels."""
    return np.log2((E.to_linear(a[mask]) + .003) / (E.to_linear(b[mask]) + .003)).mean(-1)


def reading(S, out):
    """(mean absolute error in stops, left minus right error) of a baked texture against the known paint."""
    e = stops(out, S.paint, S.cov)
    side = S.X[:, 0] < 0
    return float(np.abs(e).mean()), float(e[side].mean() - e[~side].mean())


def detail(S, out):
    """The share of the known paint's fine detail (its high-pass energy, on the covered texels) that the result keeps."""
    hp = lambda t: (t.astype(np.float32) - cv2.GaussianBlur(t.astype(np.float32), (0, 0), 2))[S.cov]
    return float(np.std(hp(out)) / np.std(hp(S.paint)))


@lru_cache(maxsize=None)
def baked():
    S = setup()
    return F.bake(S.mesh, S.lit, S.cut, S.good, VIEWS4)


def bake_with(monkeypatch, evened=None, **consts):
    S = setup()
    for k, v in consts.items():
        monkeypatch.setattr(F, k, v)
    return F.bake(S.mesh, S.lit, S.cut, S.good if evened is None else evened, VIEWS4)


def poor_gain(S, k):
    """The known paint's pictures with only a share k of the gain: the lit picture lifted k of the way, in stops."""
    out = []
    for a, b in zip(S.cut, S.good):
        la, lb = E.to_linear(np.asarray(a)[..., :3].astype(np.float32)), E.to_linear(np.asarray(b)[..., :3].astype(np.float32))
        mix = E.to_srgb(la * ((lb + .003) / (la + .003)) ** k)
        out.append(Image.fromarray(np.dstack([mix, np.asarray(a)[..., 3:]]), "RGBA"))
    return out


# ---------------------------------------------------------------- 1 the port gives the reference's bytes
def reference_bake():
    S = setup()
    cv2.setRNGSeed(5)
    return REF.bake(S.mesh, S.lit, S.cut, S.good, VIEWS4)


def test_1_bake_gives_the_reference_bytes():
    assert np.array_equal(baked(), reference_bake())


@pytest.mark.parametrize("fault", [dict(EDGE=2), dict(SEEN=.0), dict(FILL_SEED=21), dict(DEPTH=.2)])
def test_1_planted_fault_changes_the_bytes(monkeypatch, fault):
    out = bake_with(monkeypatch, **fault)
    assert (out != reference_bake()).any()


def test_1_pieces_equal_the_reference_pieces():
    """cameras, render, sheet, tidy and texels are the reference's own."""
    S = setup()
    for a, b in zip(S.cams, REF.cameras(S.mesh, VIEWS4, SIZE)):
        assert np.array_equal(a.target, b.target) and a.scale == b.scale and a.tilt_deg == b.tilt_deg
    assert all(np.array_equal(np.asarray(a), np.asarray(REF.render(S.mesh, S.lit, c))) for a, c in zip(S.cut[:2], S.cams[:2]))
    assert np.array_equal(np.asarray(F.sheet(S.cut)), np.asarray(REF.sheet(S.cut)))
    sh = F.sheet(S.good)
    assert np.array_equal(np.asarray(F.tidy(sh, S.cut)), np.asarray(REF.tidy(sh, S.cut)))
    cov, X, N = REF.texels(S.mesh, TEX)
    assert np.array_equal(cov, S.cov) and np.array_equal(X, S.X) and np.array_equal(N, S.N)


# ---------------------------------------------------------------- 2 one half darker is corrected
def test_2_half_darker_is_corrected():
    S = setup()
    err, lr = reading(S, baked())
    lit_err, lit_lr = reading(S, S.lit)
    assert abs(lit_lr) > 0.9 and err < .15 and abs(lr) < .15
    assert detail(S, baked()) > .85


def test_2_planted_faults_fail(monkeypatch):
    S = setup()
    few = bake_with(monkeypatch, evened=poor_gain(S, .2))
    assert abs(reading(S, few)[1]) > .5
    shuffled = bake_with(monkeypatch, evened=S.good[1:] + S.good[:1])
    assert reading(S, shuffled)[0] > .3
    twice = F.bake(S.mesh, baked(), S.cut, S.good, VIEWS4)         # the gain laid on again
    assert reading(S, twice)[1] < -.5 or reading(S, twice)[0] > .5
    soft = [Image.fromarray(cv2.GaussianBlur(np.asarray(g), (0, 0), 6)) for g in S.good]
    blurred = bake_with(monkeypatch, evened=soft)
    assert detail(S, blurred) < .85 or reading(S, blurred)[0] > .15


# ---------------------------------------------------------------- 3 even paint changes nothing
def test_3_even_paint_changes_nothing():
    S = setup()
    out = F.bake(S.mesh, S.paint, S.good, S.good, VIEWS4)
    assert np.abs(stops(out, S.paint, S.cov)).max() <= .02


def test_3_planted_fault_gain_of_another_model_fails():
    S = setup()
    out = F.bake(S.mesh, S.paint, S.cut, S.good, VIEWS4)           # the lit model's gain laid on paint that was already even
    assert np.abs(stops(out, S.paint, S.cov)).max() > .5


# ---------------------------------------------------------------- 4 texels no view sees
def test_4_unseen_texels_are_filled(monkeypatch):
    """The underside is drawn by no view. Away from the line where the light changes (a step the fill cannot place) its texels
    are within .15 stop of the known paint."""
    S = setup()
    under = (S.N[:, 1] < -.9) & (np.abs(S.X[:, 0]) > .1)
    assert under.sum() > 1000
    e = stops(baked(), S.paint, S.cov)
    assert np.abs(e[under]).max() <= .15
    for fault in (dict(SEEN=.0), dict(DEPTH=9.)):
        e2 = stops(bake_with(monkeypatch, **fault), S.paint, S.cov)
        assert np.abs(e2[under]).max() > .15


# ---------------------------------------------------------------- 6 and 7 a wrong sheet is refused
def shifted(img, frac):
    """Every cell of a sheet moved sideways by a share of the cell."""
    a = np.asarray(img.convert("RGB")).copy()
    cols = E.COLS[4]
    w = a.shape[1] // cols
    out = np.full_like(a, E.GREY)
    k = int(w * frac)
    for i in range(4):
        y, x = i // cols * w, i % cols * w
        out[y:y + w, x + k:x + w] = a[y:y + w, x:x + w - k]
    return Image.fromarray(out)


def other_shape(S):
    """Sheets of a different subject: a flat disc in each cell."""
    pics = []
    for _ in range(4):
        p = np.full((E.CELL, E.CELL, 3), E.GREY, np.uint8)
        cv2.circle(p, (E.CELL // 2, E.CELL // 2), 240, (200, 90, 60), -1)
        pics.append(p)
    return E.contact_sheet(pics)


def test_6_good_sheet_reads_clean():
    S = setup()
    st = F.stray(F.sheet(S.good), S.cut)
    assert max(st) < .01


@pytest.mark.parametrize("wrong", ["shift25", "disc", "blank"])
def test_6_wrong_sheet_is_refused(wrong):
    S = setup()
    sh = {"shift25": lambda: shifted(F.sheet(S.good), .25), "disc": lambda: other_shape(S),
          "blank": lambda: E.contact_sheet([np.full((E.CELL, E.CELL, 3), E.GREY, np.uint8)] * 4)}[wrong]()
    out, rec = F.solve(S.cut, sh, None)
    assert out is None and rec["why"] == "match"


def test_6_planted_fault_without_stray_a_shifted_sheet_is_not_caught_by_stray(monkeypatch):
    S = setup()
    sh = shifted(F.sheet(S.good), .25)
    assert max(F.stray(sh, S.cut)) > F.STRAY_MAX
    monkeypatch.setattr(F, "stray", lambda *a: [0.0] * 4)
    calls = []
    monkeypatch.setattr(E, "solve", lambda g, f: calls.append(1) or ([S.cut], dict(passes=1, match_flat=None, before={}, after={})))
    out, rec = F.solve(S.cut, sh, None)
    assert out is not None and calls        # the outline match alone lets a sheet drawn 25 percent off through


def test_7_small_shift_is_not_refused():
    S = setup()
    assert max(F.stray(shifted(F.sheet(S.good), .03), S.cut)) < F.STRAY_MAX


def test_7_planted_fault_zero_limit_refuses(monkeypatch):
    S = setup()
    monkeypatch.setattr(F, "STRAY_MAX", 0.0)
    monkeypatch.setattr(F, "stray", lambda *a: [.007] * 4)
    out, rec = F.solve(S.cut, F.sheet(S.good), None)
    assert out is None and rec["why"] == "match"


# ---------------------------------------------------------------- 8 marks on the empty background are painted out
def test_8_ghosts_on_the_background_are_tidied_and_not_stray():
    S = setup()
    a = np.asarray(F.sheet(S.good).convert("RGB")).copy()
    w = a.shape[1] // 2
    a[20:70, 20:70] = (200, 40, 40)                       # on the empty background of cell 0
    a[w + 400:w + 450, 300:350] = (40, 40, 200)           # and of cell 3
    ghost = Image.fromarray(a)
    assert max(F.stray(ghost, S.cut)) == 0.0
    tidied = np.asarray(F.tidy(ghost, S.cut))
    assert np.abs(tidied[20:70, 20:70].astype(int) - E.GREY).max() < 12


def test_8_planted_fault_a_ghost_touching_the_subject_counts_as_stray():
    S = setup()
    a = np.asarray(F.sheet(S.good).convert("RGB")).copy()
    m = np.asarray(S.cut[0].getchannel("A")) > 128
    ys, xs = np.nonzero(cv2.resize(m.astype(np.uint8), (a.shape[1] // 2,) * 2))
    y, x = ys.min(), xs.min()
    a[max(y - 40, 0):y + 10, max(x - 40, 0):x + 10] = (200, 40, 40)
    assert max(F.stray(Image.fromarray(a), S.cut)) > 0


# ---------------------------------------------------------------- the whole chain on the made sheets
@lru_cache(maxsize=None)
def solved():
    S = setup()
    return F.solve(S.cut, F.sheet(S.good), None)


def test_solve_then_bake_corrects_the_light():
    S = setup()
    out, rec = solved()
    assert out is not None and rec["passes"] == 1 and rec["match_flat"] is None and rec["match"] >= E.MATCH_MIN
    err, lr = reading(S, F.bake(S.mesh, S.lit, S.cut, out, VIEWS4))
    assert err < .2 and abs(lr) < .15


# ---------------------------------------------------------------- 15 the limits sit where they should
def _fake(monkeypatch, match, stray_value):
    S = setup()
    placed = [SimpleNamespace(match=match)] * 4
    monkeypatch.setattr(E, "place", lambda *a: placed)
    monkeypatch.setattr(F, "stray", lambda *a: [stray_value] * 4)
    monkeypatch.setattr(E, "solve", lambda g, f: ([S.cut], dict(passes=1, match_flat=None, before={}, after={})))
    return F.solve(S.cut, F.sheet(S.good), None)


def test_15_match_limit(monkeypatch):
    assert _fake(monkeypatch, .7996, 0.0)[0] is not None
    assert _fake(monkeypatch, .7994, 0.0)[0] is None


def test_15_stray_limit(monkeypatch):
    assert _fake(monkeypatch, .9, .05)[0] is not None
    assert _fake(monkeypatch, .9, .051)[0] is None


def test_15_planted_fault_raw_value_compared(monkeypatch):
    """The unrounded value would refuse .7996 only when it is under .80 as read: round(.79996, 3) passes, 0.79996 does not."""
    assert _fake(monkeypatch, .79996, 0.0)[0] is not None
    assert not (.79996 >= E.MATCH_MIN)


# ---------------------------------------------------------------- 16 when the pass is asked for
@pytest.mark.parametrize("params,key,engine,mat,want", [
    ({"even_finish": True}, False, None, False, True),
    ({"even_finish": False}, True, None, False, False),
    ({"even_finish": None}, False, None, False, False),
    ({"even_finish": None}, True, None, False, True),
    ({"even_finish": None}, True, "upload", False, False),
    ({"even_finish": True}, False, "upload", False, True),
    ({"even_finish": None, "delight": "keep"}, True, None, False, False),
    ({"even_finish": True}, True, None, True, False),
])
def test_16_wanted(params, key, engine, mat, want):
    assert F.wanted(params, key, engine, mat) is want


# ---------------------------------------------------------------- nothing calls it yet
def test_nothing_calls_the_module():
    root = Path(F.__file__).resolve().parent
    users = [p.name for p in root.rglob("*.py") if p.name != "evenfinish.py" and "evenfinish" in p.read_text(encoding="utf-8", errors="ignore")]
    assert users == []
