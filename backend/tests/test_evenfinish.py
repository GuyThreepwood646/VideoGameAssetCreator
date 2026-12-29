"""The finish pass (vgac/evenfinish.py): its bytes against the frozen reference, its measured gates on a made model whose true
paint and light are known, and a planted fault for each gate.

No card, no app. The model is a box with one UV island per side. Its paint is known, a copy lit from the right (the left half
darker by 1.15 stops) is the model the pass is given, and the card's copies of the sheet are made exactly from the known paint,
so every reading is against the known paint, in stops. A planted fault is a fault put in on purpose; each gate is also shown to
fail under one. The last part runs run() on a fake clean-up and reads where step 4 calls it.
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


def test_16_only_people_and_buildings_are_evened_by_default():
    from vgac import reference
    assert {c["id"] for c in reference.categories() if c.get("even_finish")} == {"humanoid", "environment"}


# ---------------------------------------------------------------- a person's head takes the first pass alone
def _two_passes(monkeypatch):
    S = setup()
    monkeypatch.setattr(E, "solve", lambda g, flats: ([S.good if flats else S.cut], dict(passes=2 if flats else 1, match_flat=None, before={}, after={})))
    return S


@pytest.mark.parametrize("person,flat,has", [(True, True, True), (False, True, False), (True, False, False)])
def test_head_pictures_only_for_a_person_with_two_passes(monkeypatch, person, flat, has):
    S = _two_passes(monkeypatch)
    sh = F.sheet(S.good)
    out, rec = F.solve(S.cut, sh, sh if flat else None, person)
    assert ("on_head" in rec) is has
    if has:
        assert rec["on_head"] is S.cut and out is S.good


def test_head_share_is_the_top_of_the_height():
    S = setup()
    y = S.mesh["verts"][:, 1]
    at = lambda h: np.array([[0.0, y.min() + h * np.ptp(y), 0.0]])
    assert [float(F.head_share(S.mesh, at(h))[0]) for h in (0.0, .7, .86, 1.0)] == [0.0, 0.0, 1.0, 1.0]
    assert 0 < float(F.head_share(S.mesh, at(.825))[0]) < 1


def test_head_texels_take_the_head_pictures_and_the_rest_does_not(monkeypatch):
    """The head's pictures here change nothing: its texels keep the colour as painted, those below the neck are evened."""
    S = setup()
    monkeypatch.setattr(F, "VIEWS", VIEWS4)
    monkeypatch.setattr(F, "TEXELS", TEX)
    plain = F._even_maps(S.mesh, S.lit, None, S.cut, S.good)["base"]
    made = F._even_maps(S.mesh, S.lit, None, S.cut, S.good, S.cut)["base"]
    a = F.head_share(S.mesh, S.X)
    head, body = np.zeros(S.cov.shape, bool), np.zeros(S.cov.shape, bool)
    head[S.cov], body[S.cov] = a == 1, a == 0
    inner = lambda m: cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    assert inner(head).sum() > 50 and inner(body).sum() > 500
    assert np.abs(stops(made, S.lit, inner(head))).mean() < .03
    assert np.array_equal(made[inner(body)], plain[inner(body)])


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

# ================================================================ run(): the pass on a finished clean-up (DESIGN-finish 7, 9 to 20)
# A fake clean-up: the box's lit texture as the version's base colour, its mesh in place of the GLB, a fake card whose Marigold
# and Klein copies are the known paint's sheet. The sizes of the reduced set-up are put on the module, so run() renders exactly
# the cut-outs above.
import asyncio  # noqa: E402

from vgac import hairmat, imaging, prefs  # noqa: E402
from vgac.jobs import JobCancelled  # noqa: E402
from vgac.stages import face_detail  # noqa: E402


class Lease:
    def __init__(self, revoked=False):
        self.revoked, self.ended, self.interrupted = revoked, False, False

    async def end(self, interrupt=False):
        self.ended, self.interrupted = True, self.interrupted or interrupt


class Sc:
    """The parts of a StageContext run() uses."""

    def __init__(self, tmp, marigold=None, klein=None, stop_on=None):
        self.dir = Path(tmp)
        self.version = SimpleNamespace(id="v" * 32, metrics={})
        self.asset = SimpleNamespace(category="prop_rigid")
        self.settings = SimpleNamespace()
        self.files, self.calls, self.fractions, self.models = {}, [], [], []
        self.marigold, self.klein, self.stop_on = marigold, klein, stop_on
        self.staged = {}
        self.ctx = SimpleNamespace(check_cancelled=self._check, progress=lambda *a: None)
        self.cancelled = False

    def _check(self):
        if self.cancelled:
            raise JobCancelled("stopped")

    def file(self, key):
        return self.files.get(key)

    def register(self, key, path):
        self.files[key] = Path(path)

    def set_metrics(self, **kw):
        self.version.metrics.update(kw)

    def progress(self, fraction=None, message=None):
        if fraction is not None:
            self.fractions.append(fraction)
        self._check()

    def prefix(self, tag=""):
        return f"vgac/x/{tag}"

    def use_model(self, mid):
        self.models.append(mid)

    async def stage_input(self, path, name, instance=None):
        self.staged[name] = Image.open(path).convert("RGB")
        return name

    async def comfy(self, graph, instance=None, poll=1.0, message="", base=0.0, span=1.0, timeout=None):
        kind = "marigold" if any(n.get("class_type") == "MarigoldV2PostProcess" for n in graph.values()) else "klein"
        self.calls.append((kind, instance, timeout))
        self.progress(base, message)
        if self.stop_on == kind:
            self.cancelled = True
            raise JobCancelled("stopped")
        make = self.marigold if kind == "marigold" else self.klein
        result = make(self) if make is not None else F.sheet(setup().good)
        self.progress(base + span, message)
        return {"image": result}

    async def download_image(self, entry, node, dest, instance=None):
        entry["image"].convert("RGB").save(dest)
        return Path(dest)

    def client(self, instance=None):
        return SimpleNamespace(object_info=lambda node: None)


def boom(sc):
    raise RuntimeError("the engine said no")


@pytest.fixture
def card(monkeypatch, tmp_path):
    """The reduced sizes on the module, the box as the GLB's mesh, a recorded GLB write, and a card that may be leased."""
    S = setup()
    monkeypatch.setattr(F, "SIZE", SIZE)
    monkeypatch.setattr(F, "VIEWS", VIEWS4)
    monkeypatch.setattr(F, "TEXELS", TEX)
    monkeypatch.setattr(face, "load_mesh", lambda glb: S.mesh)
    glb_writes = []
    monkeypatch.setattr(imaging, "glb_replace_images", lambda glb, **kw: glb_writes.append(kw) or True)
    lease = Lease()
    state = SimpleNamespace(lease=lease, glb_writes=glb_writes, inst="b", leases=[])

    async def hold(sc, step, message="", first=None):
        # face_detail.hold_card: the card to draw on and the queue's lease on it (None, None without a card)
        if state.inst is None:
            return None, None
        state.leases.append(step)
        return state.inst, state.lease

    monkeypatch.setattr(face_detail, "hold_card", hold)
    monkeypatch.setattr(prefs, "disabled_instances", lambda settings=None: [])
    base = tmp_path / "base_color.png"
    Image.fromarray(S.lit).save(base)
    state.base = base
    state.glb = tmp_path / "prep.glb"
    state.glb.write_bytes(b"glb")
    return state


def go(sc, state):
    return asyncio.run(F.run(sc, state.glb, {"base_color": state.base, "normal": Path("n.png")}))


def fake_solve(monkeypatch):
    """solve() replaced by the reduced set-up's own solve (cached), recording what it was given."""
    seen = []
    out, rec = solved()     # made with the real solve before it is replaced

    def solve(cutouts, albedo, flat, person=False):
        seen.append(flat)
        return out, {**rec, "passes": 1 if flat is None else 2}

    monkeypatch.setattr(F, "solve", solve)
    return seen


def test_run_evens_the_colour_and_keeps_the_lit_colour(card, tmp_path, monkeypatch):
    """Both copies: the light is taken out (against the known paint), the colour before is kept byte for byte as
    base_color_lit, the GLB gets the new colour once, the lease ends, and the record says what was done."""
    S = setup()
    sc = Sc(tmp_path)
    maps, used = go(sc, card)
    row = sc.version.metrics["even_finish"]
    assert used and row["used"] and row["passes"] == 2 and row["why"] is None and row["note"] is None
    assert [k for k, _, _ in sc.calls] == ["marigold", "klein"] and all(i == "b" and t == E.CARD_LIMIT_SECONDS for _, i, t in sc.calls)
    assert maps["base_color"] == sc.files["base_color"] != card.base and maps["normal"] == Path("n.png")
    assert sc.files["base_color_lit"].read_bytes() == card.base.read_bytes()
    assert card.glb_writes == [{"base_color": sc.files["base_color"]}]
    out = np.asarray(Image.open(sc.files["base_color"]).convert("RGB"))
    err, lr = reading(S, out)
    assert err < .2 and abs(lr) < .15
    assert card.lease.ended and not card.lease.interrupted
    assert card.leases == [F.LEASE_STEP]
    assert len(row["match"]) == 4 and len(row["stray"]) == 4 and row["seen"] > .5 and len(row["gain"]) == 3
    assert set(row["seconds"]) == {"render", "card", "work"}
    assert {"qwen_edit", "marigold_albedo", "klein"} <= set(sc.models)
    assert F.checks(sc.version.metrics) == []
    # 20: the progress stays between the eyes and the glow
    assert sc.fractions and all(.95 <= f <= .98 for f in sc.fractions)
    for name in ("sheet.png", "albedo.png", "flat.png", "base_color.png", "base_color_lit.png"):
        assert (tmp_path / "evenfinish" / name).is_file()


def test_run_klein_failing_is_the_first_pass_alone_with_no_note(card, tmp_path, monkeypatch):
    seen = fake_solve(monkeypatch)
    sc = Sc(tmp_path, klein=boom)
    _, used = go(sc, card)
    row = sc.version.metrics["even_finish"]
    assert used and row["passes"] == 1 and row["why"] is None and seen == [None]
    assert "klein" not in sc.models and F.checks(sc.version.metrics) == []


def test_run_card_turned_off_after_marigold_sends_no_klein(card, tmp_path, monkeypatch):
    seen = fake_solve(monkeypatch)
    card.lease = Lease(revoked=True)
    sc = Sc(tmp_path)
    _, used = go(sc, card)
    assert used and [k for k, _, _ in sc.calls] == ["marigold"] and seen == [None]
    assert sc.version.metrics["even_finish"]["passes"] == 1 and card.lease.ended


def test_run_planted_fault_revoked_not_read_would_send_klein(card, tmp_path, monkeypatch):
    """Planted: the lease's revoked is not read, so the second copy goes to a card that was turned off."""
    fake_solve(monkeypatch)
    card.lease = SimpleNamespace(revoked=False, ended=False, end=Lease().end)   # revoked hidden from run()
    sc = Sc(tmp_path)
    go(sc, card)
    assert [k for k, _, _ in sc.calls] == ["marigold", "klein"]


def test_run_lease_refused_still_draws_on_that_card(card, tmp_path, monkeypatch):
    fake_solve(monkeypatch)
    card.lease = None
    sc = Sc(tmp_path)
    _, used = go(sc, card)
    assert used and [k for k, _, _ in sc.calls] == ["marigold", "klein"]


def test_run_lease_refused_and_card_off_sends_no_klein(card, tmp_path, monkeypatch):
    fake_solve(monkeypatch)
    card.lease = None
    monkeypatch.setattr(prefs, "disabled_instances", lambda settings=None: ["b"])
    sc = Sc(tmp_path)
    _, used = go(sc, card)
    assert used and [k for k, _, _ in sc.calls] == ["marigold"]


def unchanged(sc, state, why):
    """A pass that could not be made: the why and its sentence, nothing registered, the GLB not written, the note made."""
    row = sc.version.metrics["even_finish"]
    assert row["used"] is False and row["why"] == why and row["note"] == F.WHY[why]
    assert "base_color" not in sc.files and "base_color_lit" not in sc.files and "hair_base_color" not in sc.files
    assert state.glb_writes == []
    (c,) = F.checks(sc.version.metrics)
    assert c["name"] == "paint_even" and c["passed"] is False and c["vars"]["why"] == F.WHY[why]


def test_run_no_card(card, tmp_path):
    card.inst = None
    sc = Sc(tmp_path)
    maps, used = go(sc, card)
    assert not used and maps["base_color"] == card.base and sc.calls == []
    unchanged(sc, card, "card")


def test_run_marigold_failing_is_card_and_the_lease_ends(card, tmp_path):
    sc = Sc(tmp_path, marigold=boom)
    _, used = go(sc, card)
    assert not used and card.lease.ended and not card.lease.interrupted
    unchanged(sc, card, "card")


def test_run_marigold_failing_with_a_file_missing_is_no_model(card, tmp_path, monkeypatch):
    async def missing(sc, inst=None):
        return True

    monkeypatch.setattr(E, "_missing_model", missing)
    sc = Sc(tmp_path, marigold=boom)
    go(sc, card)
    unchanged(sc, card, "no_model")


@pytest.mark.parametrize("sheet", ["shifted", "other", "blank"])
def test_run_a_wrong_sheet_is_match_and_no_klein(card, tmp_path, sheet):
    S = setup()
    make = {"shifted": lambda sc: shifted(F.sheet(S.good), .25), "other": lambda sc: other_shape(S),
            "blank": lambda sc: Image.new("RGB", F.sheet(S.good).size, (E.GREY,) * 3)}[sheet]
    sc = Sc(tmp_path, marigold=make)
    _, used = go(sc, card)
    assert not used and [k for k, _, _ in sc.calls] == ["marigold"]
    unchanged(sc, card, "match")


def test_run_no_layout_is_error(card, tmp_path, monkeypatch):
    monkeypatch.setattr(face, "load_mesh", lambda glb: None)
    sc = Sc(tmp_path)
    go(sc, card)
    unchanged(sc, card, "error")


@pytest.mark.parametrize("when", ["marigold", "klein"])
def test_run_a_stop_passes_through_and_the_lease_ends(card, tmp_path, monkeypatch, when):
    fake_solve(monkeypatch)
    sc = Sc(tmp_path, stop_on=when)
    with pytest.raises(JobCancelled):
        go(sc, card)
    assert card.lease.ended and card.lease.interrupted
    assert "even_finish" not in sc.version.metrics and "base_color" not in sc.files


def test_run_a_stop_during_a_failing_call_is_a_stop_not_a_note(card, tmp_path):
    """A call that fails because the job was stopped: check_cancelled turns it into the stop."""
    def stopped(sc):
        sc.cancelled = True
        raise RuntimeError("interrupted")

    sc = Sc(tmp_path, marigold=stopped)
    with pytest.raises(JobCancelled):
        go(sc, card)
    assert card.lease.ended


def test_run_a_failing_glb_write_changes_nothing(card, tmp_path, monkeypatch):
    """The GLB is written last: when it fails nothing is registered and the hair's own file is left as it was."""
    fake_solve(monkeypatch)
    S = setup()
    hair = tmp_path / "hair_base_color.png"
    Image.fromarray(S.lit).save(hair)
    before = hair.read_bytes()
    monkeypatch.setattr(hairmat, "read_layout", lambda p: "layout")
    monkeypatch.setattr(hairmat, "submesh", lambda layout: S.mesh)

    def fails(glb, **kw):
        raise OSError("disk full")

    monkeypatch.setattr(imaging, "glb_replace_images", fails)
    sc = Sc(tmp_path)
    sc.files.update(hair_base_color=hair, hair_layout=tmp_path / "hair_layout.json")
    _, used = go(sc, card)
    row = sc.version.metrics["even_finish"]
    assert not used and row["why"] == "error"
    assert sc.files["hair_base_color"] == hair and hair.read_bytes() == before and "base_color" not in sc.files


def test_10_hair_texture_takes_the_same_gain(card, tmp_path, monkeypatch):
    """The hair's own texture (here laid out like the body) takes the gain of the views: its light left is within 0.10 stop
    of the body's, and its old file is kept where it was."""
    fake_solve(monkeypatch)
    S = setup()
    hair = tmp_path / "hair_base_color.png"
    Image.fromarray(S.lit).save(hair)
    before = hair.read_bytes()
    monkeypatch.setattr(hairmat, "read_layout", lambda p: "layout")
    monkeypatch.setattr(hairmat, "submesh", lambda layout: S.mesh)
    sc = Sc(tmp_path)
    sc.files.update(hair_base_color=hair, hair_layout=tmp_path / "hair_layout.json")
    _, used = go(sc, card)
    assert used and sc.version.metrics["even_finish"]["hair"] is True
    new = np.asarray(Image.open(sc.files["hair_base_color"]).convert("RGB"))
    body = np.asarray(Image.open(sc.files["base_color"]).convert("RGB"))
    assert sc.files["hair_base_color"] != hair and hair.read_bytes() == before
    left = S.left & S.cov
    assert abs(float(stops(new, S.paint, left).mean() - stops(body, S.paint, left).mean())) <= .10
    # planted: the hair left alone keeps the dark side
    assert abs(float(stops(S.lit, S.paint, left).mean() - stops(body, S.paint, left).mean())) > .5


def test_run_without_hair_files_leaves_hair_alone(card, tmp_path, monkeypatch):
    fake_solve(monkeypatch)
    sc = Sc(tmp_path)
    _, used = go(sc, card)
    assert used and sc.version.metrics["even_finish"]["hair"] is False and "hair_base_color" not in sc.files


# ---------------------------------------------------------------- 19 the note counts against nothing
def test_19_the_note_is_a_warning_note_with_its_words_and_fix():
    from vgac import check_headlines, check_tiers, guidance, quality

    for why in F.WHY:
        (c,) = F.checks({"even_finish": {"used": False, "why": why}})
        d = guidance.describe_check(c)
        assert d["help"] == f"The light was not evened out, because {F.WHY[why]}."
        assert d["severity"] == "warn" and d["fix"] == {"stage": "prep", "params": {"even_finish": True}, "label": "Try again with the light evened out"}
        s = quality.summarise([quality.check("texture_sharp", True, 1, 1), c])
        assert s["gate_ok"] is True and s["checks_failed"] == []
    assert check_tiers.tier_for("paint_even") == "advice"
    assert check_headlines.headline_for("paint_even") == "The light was not evened out in the model's colours"
    assert "paint_even" in quality.NOTE_CHECKS
    # with a real failure beside it, that failure is the reason
    s = quality.summarise([quality.check("texture_padding", False, 1, 8), *F.checks({"even_finish": {"why": "card"}})])
    assert s["checks_failed"] == ["texture_padding"]


def test_19_no_note_when_used_or_not_wanted():
    assert F.checks({"even_finish": {"used": True, "why": None}}) == []
    assert F.checks({}) == [] and F.checks(None) == []


# ---------------------------------------------------------------- 12, 9, 11 where step 4 calls it (stages/prep.py)
PREP = (Path(F.__file__).resolve().parent / "stages" / "prep.py").read_text(encoding="utf-8")


def _at(text):
    i = PREP.find(text)
    assert i >= 0, text
    return i


def test_12_the_pass_runs_after_the_cheeks_and_eyes_and_before_the_facets_and_the_shrink():
    call = _at('evenfinish.run(sc, out, final, ')
    assert _at('final = await fill_cheeks(sc, out, final, cheek)') < call
    assert _at('add_eyes(sc, out, final, head_yaw, tex, fdm)') < call
    assert _at('final, signs = await find_signs(sc, out, final)') < call
    assert call < _at('final = await colour_faces(sc, out, final, rec, head_yaw, signs, lit)')
    assert call < _at('final = await ship_late(sc, out, final, {**look, "cap": late_cap}, tex)')
    assert call < _at('make_glow(sc, out, final, body_views, early_glow, lit)')


def test_12_light_removal_waits_for_the_pass_and_runs_only_when_it_failed():
    assert 'light_after = surface["delight"] == "remove" and (srcproject.on(params, sc.asset.category, look) or even)' in PREP
    assert 'if light_after and not even and final.get("base_color"):\n            final = await remove_light(sc, out, final, hf)' in PREP
    assert '            if used:\n                lit = sc.file("base_color_lit")\n' in PREP
    assert '            elif light_after:\n                final = await remove_light(sc, out, final, hf)' in PREP
    assert 'checks += evenfinish.checks(m)' in PREP


def test_18_no_baked_light_row_when_the_pass_was_used():
    from vgac.stages import prep

    m = {"export_mesh_hash": "x", "delight_deferred": True, "light_fix": {"measured": True, "patch_before": .5}, "light_score": .3,
         "delight_mode": "remove"}
    assert any(c["name"] == "baked_light" for c in prep.surface_checks(m))
    assert not any(c["name"] == "baked_light" for c in prep.surface_checks({**m, "even_finish": {"used": True}}))
    # a pass that was asked for and failed: the light removal's row, as on master
    assert any(c["name"] == "baked_light" for c in prep.surface_checks({**m, "even_finish": {"used": False, "why": "card"}}))


def test_11_facet_decisions_read_the_colour_as_painted():
    from vgac import looktex

    S = setup()
    base = S.paint.astype(np.float64) / 255
    flat = np.full_like(base, .5)
    a = looktex.colour_per_face(flat, S.mesh, None)
    b = looktex.colour_per_face(flat, S.mesh, None, decide=base)
    # the flat colour has no detail anywhere; read from the brushed paint, the triangles that hold detail stay as painted
    assert a["detailed_faces"] == 0 and b["detailed_faces"] > 0


def test_18_picture_checks_read_the_lit_colour_and_the_speckle_the_shipped_one(monkeypatch, tmp_path):
    from vgac import hairlib, texfidelity
    from vgac.stages import mesh as mesh_stage

    got = {}
    monkeypatch.setattr(texfidelity, "measure_for_stage", lambda glb, pic, base, eye=None: got.setdefault("fid", base) and {"fit_ok": True})
    monkeypatch.setattr(texfidelity, "speckle_measure", lambda glb, base: got.setdefault("speckle", base) and {})
    monkeypatch.setattr(texfidelity, "fidelity_checks", lambda fid: [])
    monkeypatch.setattr(texfidelity, "speckle_check", lambda m: {"name": "texture_speckle"})
    monkeypatch.setattr(hairlib, "is_library", lambda sc: False)

    def no_view(sc, view):
        raise FileNotFoundError(view)

    monkeypatch.setattr(mesh_stage, "_input_image", no_view)
    pic = tmp_path / "cutout.png"
    pic.write_bytes(b"x")
    files = {"glb": tmp_path / "prep.glb", "base_color": tmp_path / "even.png", "base_color_lit": tmp_path / "lit.png"}

    def run(row):
        got.clear()
        sc = SimpleNamespace(asset=SimpleNamespace(category="prop_rigid"), file=files.get, version=SimpleNamespace(stage="prep", metrics=dict(row), params={}),
                             stage_version=lambda s: None, lineage_file=lambda k, s: pic if k == "cutout" else None, category={},
                             set_metrics=lambda **kw: sc.version.metrics.update(kw))
        asyncio.run(mesh_stage.fidelity_checks(sc, {}, None))
        return got["fid"], got["speckle"]

    assert run({"even_finish": {"used": True}}) == (files["base_color_lit"], files["base_color"])
    assert run({"even_finish": {"used": False, "why": "card"}}) == (files["base_color"], files["base_color"])
    assert run({}) == (files["base_color"], files["base_color"])


def test_hold_face_makes_the_gain_neutral_and_caps_it_inside_the_face_only():
    g = np.array([[1.8, 2.0, 2.2], [0.1, 0.2, 0.3], [-2.0, -1.0, -3.0], [1.8, 2.0, 2.2]], np.float32)
    w = np.array([1.0, 1.0, 1.0, 0.0])
    h = F.hold_face(g, w)
    assert np.array_equal(h[3], g[3]), "outside the face the gain is untouched"
    assert np.allclose(h[:3], h[:3, :1]), "inside, all three channels take the same gain (no hue change)"
    assert (np.abs(h[:3, 0]) < F.FACE_CAP).all() and h[0, 0] > .45 and h[2, 0] < -.45
    assert abs(float(h[1, 0]) - 0.2) < .03, "a small gain passes nearly as it was"
    half = F.hold_face(g[:1], np.array([.5]))
    assert np.allclose(half[0], .5 * g[0] + .5 * h[0], atol=1e-6)
    assert F.hold_face(g, None) is g


def test_the_face_keeps_its_tone_through_the_pass_and_the_rest_is_evened(monkeypatch):
    """The whole left half is 1.15 stops dark; texels weighted as face are lifted by at most FACE_CAP, the others fully."""
    S = setup()
    monkeypatch.setattr(F, "VIEWS", VIEWS4)
    monkeypatch.setattr(F, "TEXELS", TEX)
    w = (S.X[:, 1] > np.median(S.X[:, 1])).astype(np.float64)
    monkeypatch.setattr(F, "face_weight", lambda mesh, tex, yaw, pos, nrm: w)
    plain = F._even_maps(S.mesh, S.lit, None, S.cut, S.good)["base"]
    held = F._even_maps(S.mesh, S.lit, None, S.cut, S.good, None, 0.0)["base"]
    face_m, rest = np.zeros(S.cov.shape, bool), np.zeros(S.cov.shape, bool)
    face_m[S.cov], rest[S.cov] = (w == 1) & S.left[S.cov], (w == 0) & S.left[S.cov]
    inner = lambda m: cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    assert inner(face_m).sum() > 200 and inner(rest).sum() > 200
    assert stops(plain, S.lit, inner(face_m)).mean() > 1.0
    assert 0.2 < stops(held, S.lit, inner(face_m)).mean() < F.FACE_CAP
    assert np.array_equal(held[inner(rest)], plain[inner(rest)])


def test_the_clean_up_gives_the_pass_a_person_s_head_yaw_and_nobody_else():
    from pathlib import Path

    src = (Path(F.__file__).parent / "stages" / "prep.py").read_text(encoding="utf8")
    assert 'evenfinish.run(sc, out, final, float(head_yaw or 0.0) if sc.asset.category == "humanoid" else None)' in src
