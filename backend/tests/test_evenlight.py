"""The even-light recipe (vgac/evenlight.py): the recipe's bytes, its measured gates, its planted faults, the graphs, the card
calls of make_set on a fake card, the call time limit and the note check.

Nothing here uses a card or the app. The recipe is run on made pictures whose true paint and light are known ("set A": three
1024 px pictures with four plain parts, fine brush noise, side ramps, a hard shadow and a dark view; both sheets are the exact
flat pictures), so every reading is against the known paint, in stops. A planted fault is a fault put in on purpose: each
gate below is also shown to fail under one. The runs are shared (cached) because one solve of two passes takes about 15 seconds.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from vgac import evenlight as E
from vgac import library, quality
from vgac.graphs import evenlight as G
from vgac.jobs import JobCancelled

cv2.setNumThreads(2)
N = 1024
DATA = Path(__file__).resolve().parent / "data"


def _frozen():
    spec = importlib.util.spec_from_file_location("evenlight_frozen", DATA / "evenlight_frozen.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["evenlight_frozen"] = mod
    spec.loader.exec_module(mod)
    return mod


R = _frozen()


# ---------------------------------------------------------------- the made pictures
WIDE = {0: (0, 0), 1: (-90, 60), 2: (60, -110)}


def subject(i):
    """(flat paint, paint with brushwork, mask): body, head, belt and boots; the proportions change per view."""
    a = np.full((N, N, 3), E.GREY, np.uint8)
    m = np.zeros((N, N), np.uint8)
    w, h = WIDE[i % 3]

    def rect(x0, y0, x1, y1, c):
        a[y0:y1, x0:x1] = c
        m[y0:y1, x0:x1] = 255

    rect(300 - w, 300, 724 + w, 700, (60, 90, 170))
    rect(420, 120 - min(h, 100), 604, 300, (200, 150, 120))
    rect(300 - w, 560, 724 + w, 610, (110, 70, 40))
    rect(320 + 40 * (i % 3), 700, 700 - 40 * (i % 3), 900 + min(h, 60), (205, 200, 190))
    rng = np.random.default_rng(i % 3)
    t = cv2.GaussianBlur(rng.normal(0, 4, (N, N, 1)).astype(np.float32), (0, 0), 1.2)[..., None] * 3
    return a, np.clip(a + t * (m[..., None] > 0), 0, 255).astype(np.uint8), m


def light(i):
    x = np.broadcast_to(np.linspace(-.5, .5, N)[None, :], (N, N))
    y = np.linspace(-.5, .5, N)[:, None]
    g = 1.2 * x * (1 if i % 2 == 0 else -1) + (np.where(x + .15 * y > .08, -.7, 0) if i == 1 else 0) - (.7 if i == 2 else 0)
    return g.astype(np.float32)


def rgba(rgb, m):
    return Image.fromarray(np.dstack([rgb, m]), "RGBA")


def shift(rgb, g):
    return E.to_srgb(E.to_linear(rgb) * 2 ** g)


SUBS = [subject(i) for i in range(3)]
LIT = [rgba(shift(p, light(i)[..., None]), m) for i, (a, p, m) in enumerate(SUBS)]
FLAT = E.contact_sheet([a for a, _, _ in SUBS])
EVEN = [rgba(p, m) for a, p, m in SUBS]
BLANK = Image.new("RGB", FLAT.size, (E.GREY,) * 3)


def with_cell_flipped(sheet, n=3, index=1):
    out = sheet.copy()
    cols = E.COLS[n]
    w = sheet.width // cols
    x, y = index % cols * w, index // cols * w
    out.paste(sheet.crop((x, y, x + w, y + w)).transpose(Image.FLIP_TOP_BOTTOM), (x, y))
    return out


class patched:
    """Module attributes replaced for one block: how a planted fault is put in."""

    def __init__(self, **kw):
        self.kw = kw

    def __enter__(self):
        self.old = {k: getattr(E, k) for k in self.kw}
        for k, v in self.kw.items():
            setattr(E, k, v)

    def __exit__(self, *a):
        for k, v in self.old.items():
            setattr(E, k, v)


def run(cutouts, albedo, flat, **fault):
    """The recipe on one sheet: the module's own steps, the way make_set takes them. Returns (pictures, info, group)."""
    with patched(**fault):
        gs = E.groups([(f"k{i}", c) for i, c in enumerate(cutouts)])
        assert len(gs) == 1
        gs[0].placed = E.place(gs[0].pics, gs[0].masks, albedo)
        pics, info = E.solve(gs, None if flat is None else [flat])
    return pics[0], info, gs[0]


# ---------------------------------------------------------------- the readings, all in stops
def light_left(out, subs=SUBS):
    """log2(out / flat paint) inside the mask: the spread inside one picture and the offset between pictures, worst picture."""
    L = []
    for (a, p, m), o in zip(subs, out):
        q = cv2.erode(m, np.ones((15, 15), np.uint8)) > 0
        L.append((E.stops(E.to_linear(np.asarray(o)[..., :3])) - E.stops(E.to_linear(p)))[q])
    off = np.median(L[0])
    return max(float(np.std(d)) for d in L), max(abs(float(np.median(d) - off)) for d in L)


def detail(out, subs=SUBS):
    r = []
    for (a, p, m), o in zip(subs, out):
        q = cv2.erode(m, np.ones((31, 31), np.uint8)) > 0
        hp = lambda z: (lambda g: g - cv2.GaussianBlur(g, (0, 0), 3))(cv2.cvtColor(z, cv2.COLOR_RGB2GRAY).astype(np.float32))
        r.append(np.corrcoef(hp(p)[q], hp(np.asarray(o.convert("RGB")))[q])[0, 1])
    return min(r)


def step1_moved(out, ref=LIT, subs=SUBS):
    q = cv2.erode(subs[0][2], np.ones((15, 15), np.uint8)) > 0
    f = lambda im: E.stops(E.to_linear(np.asarray(im)[..., :3]))
    return float(np.median((f(out[0]) - f(ref[0]))[q]))


def change(ref, out, box, i):
    y0, y1, x0, x1 = box
    f = lambda im: E.stops(E.to_linear(np.asarray(im)[..., :3]))
    return float(np.median((f(out[i]) - f(ref[i]))[y0 + 2:y1 - 2, x0 + 2:x1 - 2]))


def same_pictures(a, b):
    return all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))


# ---------------------------------------------------------------- shared runs
@lru_cache(maxsize=None)
def good():
    return run(LIT, FLAT, FLAT)


@lru_cache(maxsize=None)
def alone():
    return run(LIT, FLAT, None)


def test_set_a_good_run_passes_every_gate():
    pics, info, _ = good()
    assert info["passes"] == 2
    within, between = light_left(pics)
    assert within <= 0.15 and between <= 0.10                      # reads .08 and .00 (the originals .33 and .67)
    assert detail(pics) >= 0.90                                    # reads .95
    assert abs(step1_moved(pics)) <= 0.20                          # reads .11
    for c, o in zip(LIT, pics):                                    # alpha byte for byte, same size
        assert np.array_equal(np.asarray(c.getchannel("A")), np.asarray(o.getchannel("A"))) and c.size == o.size
    w0, b0 = light_left(LIT)
    assert w0 > 0.15 and b0 > 0.10                                 # the originals fail the same gates


def test_pass_one_alone_holds_the_same_gates():
    pics, info, _ = alone()
    assert info["passes"] == 1 and info["match_flat"] is None
    within, between = light_left(pics)
    assert within <= 0.15 and between <= 0.10 and detail(pics) >= 0.90


def test_the_module_gives_the_frozen_recipe_bytes():
    pics, info, _ = good()
    ref, m = R.even_set(LIT, FLAT, FLAT)
    assert m["passes"] == info["passes"] == 2
    assert same_pictures(pics, ref)
    assert info["before"] == m["before"]["worst"] and info["after"] == m["after"]["worst"]
    ref1, _ = R.even_set(LIT, FLAT, None)
    assert same_pictures(alone()[0], ref1)


def test_a_fault_in_the_second_pass_changes_the_bytes():
    """A floor of 0 put on pass 1 (no darkening at all): the bytes differ from the frozen recipe, so the byte test can fail.
    (FLOOR itself on pass 1 changes nothing on this set: no pass 1 gain is darker than it.)"""
    orig = E.light_pass
    with patched(light_pass=lambda pics, masks, placed, floor=None, split=None: orig(pics, masks, placed, 0.0, split)):
        pics, _, _ = run(LIT, FLAT, FLAT)
    assert not same_pictures(pics, good()[0])


def test_gain_scaled_down_fails_the_light_gates():
    orig = E.apply
    pics, _, _ = run(LIT, FLAT, FLAT, apply=lambda r, m, g, t, goal=None: orig(r, m, g * .2, t, goal))
    within, between = light_left(pics)
    assert within > 0.15 and between > 0.10                        # .22 and .44


def test_each_picture_alone_fails_the_agreement_gate():
    orig = E.level
    pics, _, _ = run(LIT, FLAT, FLAT, level=lambda p, m, c, split=None: [orig([a], [b], [d])[0] for a, b, d in zip(p, m, c)])
    assert light_left(pics)[1] > 0.10                              # .63


def test_step_one_is_the_anchor():
    orig = E.level
    pics, _, _ = run(LIT, FLAT, FLAT, level=lambda p, m, c, split=None: orig(p[::-1], m[::-1], c[::-1])[::-1])
    assert abs(step1_moved(pics)) > 0.20                           # -.53 when the step 1 picture is not the anchor


def test_blurred_copies_fail_the_detail_gate():
    pics = [Image.fromarray(np.dstack([cv2.GaussianBlur(np.asarray(o)[..., :3], (0, 0), 8), np.asarray(o)[..., 3]]), "RGBA") for o in good()[0]]
    assert detail(pics) < 0.90


def test_already_even_pictures_stay_as_they_are():
    pics, _, _ = run(EVEN, FLAT, FLAT)
    assert light_left(pics, SUBS)[0] <= 0.02 and light_left(pics)[1] <= 0.02
    assert detail(pics) >= 0.90


def test_a_second_run_changes_a_third_at_most_of_the_first():
    pics, _, _ = good()
    again, _, _ = run(pics, FLAT, FLAT)
    mean = lambda X, Y: float(np.mean([np.abs(np.asarray(a)[..., :3].astype(int) - np.asarray(b)[..., :3].astype(int))[np.asarray(a)[..., 3] > 250].mean()
                                        for a, b in zip(X, Y)]))
    first, second = mean(LIT, pics), mean(pics, again)
    assert second <= first / 3                                     # 0.13 against 14.73


def _quarter_left(i, a, m):
    return shift(a, .25 * np.where(m > 0, light(i), 0)[..., None])


def test_joining_tones_sees_light_a_sheet_leaves_in():
    """Both sheets keep a quarter of the light: only the joining of tones into materials takes the rest out."""
    quarter = E.contact_sheet([_quarter_left(i, a, m) for i, (a, p, m) in enumerate(SUBS)])
    pics, _, _ = run(LIT, quarter, quarter)
    within, between = light_left(pics)
    assert within <= 0.20 and between <= 0.25                      # .11 and .16
    bad, _, _ = run(LIT, quarter, quarter, JOIN=0.0)
    within, between = light_left(bad)
    assert within > 0.20 or between > 0.25                         # .33 and .47


# ---------------------------------------------------------------- set B: coloured light, a rim line that is already bright
def set_b():
    rims = []
    warm = np.array([.12, 0, -.12], np.float32)
    out = []
    for i, (a, p, m) in enumerate(SUBS):
        g = light(i)
        x = np.linspace(-.5, .5, N)[None, :].repeat(N, 0)
        xs = np.nonzero(m[500] > 0)[0]
        shade = (x > 0) if i % 2 == 0 else (x < 0)
        g = g + np.where(shade, -1.0, 0)
        edge = xs[-1] - 40 if i % 2 == 0 else xs[0] + 26
        rim = np.zeros((N, N), bool)
        rim[340:540, edge:edge + 14] = True
        rims.append(rim)
        out.append(rgba(shift(p, np.where(rim, 0.0, g)[..., None] + np.where(shade[..., None], -warm * 2, warm)), m))
    return out, rims


SET_B = set_b()


def b_readings(pics):
    cb, rims = SET_B
    K = [cv2.erode(m, np.ones((15, 15), np.uint8)) > 0 for _, _, m in SUBS]
    p99 = hue = 0
    rim = -9
    for i, ((a, p, m), o) in enumerate(zip(SUBS, pics)):
        lo, lp = E.to_linear(np.asarray(o)[..., :3]), E.to_linear(p)
        d = cv2.GaussianBlur(E.stops(lo) - E.stops(lp), (0, 0), 3)
        p99 = max(p99, float(np.percentile(np.abs(d - np.median(d[K[i]]))[K[i]], 99)))
        h = (np.log2(lo[..., 0] + E.EPS) - np.log2(lo[..., 2] + E.EPS)) - (np.log2(lp[..., 0] + E.EPS) - np.log2(lp[..., 2] + E.EPS))
        hue = max(hue, float(np.percentile(np.abs(cv2.GaussianBlur(h.astype(np.float32), (0, 0), 6)[K[i]]), 90)))
        rr = cv2.erode(rims[i].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        rim = max(rim, float(np.median((E.stops(lo) - E.stops(lp))[rr])))
    return dict(rim=rim, colour=hue, p99=p99, within=light_left(pics)[0], between=light_left(pics)[1], step1=step1_moved(pics, EVEN), detail=detail(pics))


@lru_cache(maxsize=None)
def b_good():
    return run(SET_B[0], FLAT, FLAT)[0]


def test_set_b_good_run_passes_every_gate():
    r = b_readings(b_good())
    assert r["rim"] <= 0.40 and r["colour"] <= 0.38 and r["p99"] <= 0.45                      # .-14, .28, .34
    assert r["within"] <= 0.25 and r["between"] <= 0.12 and abs(r["step1"]) <= 0.20 and r["detail"] >= 0.75   # .15 .03 -.14 .82


def test_set_b_room_and_the_goal_hold_a_bright_rim_line():
    orig = E.apply
    bad = run(SET_B[0], FLAT, FLAT, ROOM=99.0, apply=lambda r, m, g, t, goal=None: orig(r, m, g, t, None))[0]
    r = b_readings(bad)
    assert r["rim"] > 0.40 or r["p99"] > 0.45                                                  # rim .72, worst one percent .48


def test_set_b_tint_takes_the_coloured_light_out():
    r = b_readings(run(SET_B[0], FLAT, FLAT, TINT=0.0)[0])
    assert r["colour"] > 0.38                                                                  # .48


def test_set_b_measures_see_faults_put_on_the_good_run():
    good_pics = b_good()
    mul = lambda o, g: rgba(shift(np.asarray(o)[..., :3], g), np.asarray(o)[..., 3])
    assert b_readings([mul(o, np.array([.25, 0, -.25], np.float32)) for o in good_pics])["colour"] > 0.38        # an orange cast .74
    assert abs(b_readings([mul(o, np.float32(-1)) for o in good_pics])["step1"]) > 0.20                           # a stop dark -1.10
    assert b_readings([mul(o, (-1.5 * (np.arange(N) > 520)).astype(np.float32)[:, None, None]) for o in good_pics])["within"] > 0.25   # dark at the bottom
    sm = np.zeros((N, N), np.float32)
    sm[330:540, 470:500] = -.5
    sm = cv2.GaussianBlur(sm, (0, 0), 6)
    assert b_readings([mul(o, sm[..., None]) if i == 1 else o for i, o in enumerate(good_pics)])["p99"] > 0.45    # a soft smear .52
    blur = [rgba(cv2.GaussianBlur(np.asarray(o)[..., :3], (0, 0), 8), np.asarray(o)[..., 3]) for o in good_pics]
    assert b_readings(blur)["detail"] < 0.75                                                                      # .10


# ---------------------------------------------------------------- FLOOR and SPOT
def test_floor_keeps_klein_from_darkening_a_band():
    """Already even pictures, Marigold's sheet exact, Klein's sheet with a soft band 0.6 stop darker on two views."""
    band = np.zeros((N, N), np.float32)
    band[300:560, 400:560] = -.6
    band = cv2.GaussianBlur(band, (0, 0), 20)
    dark = E.contact_sheet([a if i == 0 else shift(a, band[..., None]) for i, (a, p, m) in enumerate(SUBS)])
    box = (380, 480, 440, 520)
    pics, _, _ = run(EVEN, FLAT, dark)
    lost = -min(change(EVEN, pics, box, i) for i in range(3))
    assert lost <= 0.25                                                                        # reads .14
    bad, _, _ = run(EVEN, FLAT, dark, FLOOR=-9.0)
    assert -min(change(EVEN, bad, box, i) for i in range(3)) > 0.25                            # reads .54


def test_spot_keeps_a_small_bright_tube_from_turning_into_a_smear():
    box = (360, 520, 505, 517)
    ct = []
    for a, p, m in SUBS:
        q = p.copy()
        q[box[0]:box[1], box[2]:box[3]] = (255, 235, 150)
        ct.append(rgba(q, m))
    pics, _, _ = run(ct, FLAT, FLAT)
    assert -min(change(ct, pics, box, i) for i in range(3)) <= 0.60                            # reads .52
    bad, _, _ = run(ct, FLAT, FLAT, SPOT=9.0)
    assert -min(change(ct, bad, box, i) for i in range(3)) > 0.60                              # reads .89


# ---------------------------------------------------------------- the match test, the shared split, sizes
def test_klein_cells_are_placed_over_the_pass_one_pictures():
    seen = []
    orig = E.place
    gs = E.groups([(f"k{i}", c) for i, c in enumerate(LIT)])
    gs[0].placed = orig(gs[0].pics, gs[0].masks, FLAT)

    def spy(pics, masks, sheet):
        seen.append([np.array(p) for p in pics])
        return orig(pics, masks, sheet)

    with patched(place=spy):
        E.solve(gs, [FLAT])
    assert len(seen) == 1
    assert not any(np.array_equal(a, b) for a, b in zip(seen[0], gs[0].pics))                  # not the originals
    assert all(a.shape == b.shape for a, b in zip(seen[0], gs[0].pics))


def _stub_register(match):
    return lambda flat, mask, pic, w=E.WORK: E.Cell(flat, match, np.ones(flat.shape[:2], np.float32))


def test_the_match_test_reads_the_value_rounded_to_three_places():
    pics = [E.over_grey(c)[0] for c in LIT]
    masks = [E.over_grey(c)[1] for c in LIT]
    with patched(register=_stub_register(0.7996)):
        assert min(E.matches(E.place(pics, masks, FLAT))) >= E.MATCH_MIN            # 0.7996 reads .8
    with patched(register=_stub_register(0.7994)):
        assert min(E.matches(E.place(pics, masks, FLAT))) < E.MATCH_MIN             # 0.7994 reads .799


def test_a_shared_split_changes_nothing_and_another_sets_split_does():
    pics = [E._square(E.over_grey(c)[0]) for c in LIT]
    masks = [E._square(E.over_grey(c)[1]) for c in LIT]
    placed = E.place(pics, masks, FLAT)
    split = E.split_of(masks, placed)
    a, b = E.level(pics, masks, placed), E.level(pics, masks, placed, split)
    assert all(np.array_equal(x["gain"], y["gain"]) and np.array_equal(x["tint"], y["tint"]) for x, y in zip(a, b))
    e1, e2 = E.evenness(pics, masks, placed), E.evenness(pics, masks, placed, split)
    assert e1["worst"] == e2["worst"] and e1["within"] == e2["within"]
    # another set's split (the same cells moved aside) is not the same split
    other = E.contact_sheet([np.roll(a_, 90, axis=1) for a_, _, _ in SUBS])
    om = [np.roll(m, 90, axis=1) for m in masks]
    op = [np.roll(p, 90, axis=1) for p in pics]
    foreign = E.split_of(om, E.place(op, om, other))
    c = E.level(pics, masks, placed, foreign)
    assert not all(np.array_equal(x["gain"], y["gain"]) for x, y in zip(a, c))


def test_alpha_and_size_stay_for_square_narrow_and_large_pictures():
    narrow, big = LIT[1].crop((200, 0, 824, 1024)), LIT[2].resize((2048, 2048))
    cut = [LIT[0], narrow, big]
    flat_cuts = [rgba(*(SUBS[0][0], SUBS[0][2])), rgba(SUBS[1][0], SUBS[1][2]).crop((200, 0, 824, 1024)), rgba(SUBS[2][0], SUBS[2][2])]
    flat = E.contact_sheet([E.over_grey(c)[0] for c in flat_cuts])
    pics, _, _ = run(cut, flat, flat)
    for c, o in zip(cut, pics):
        assert o.size == c.size and o.mode == "RGBA"
        assert np.array_equal(np.asarray(c.getchannel("A")), np.asarray(o.getchannel("A")))
    assert pics[1].size == (624, 1024) and pics[2].size == (2048, 2048)


# ---------------------------------------------------------------- the set of a version
def test_set_keys_have_every_cutout_of_a_library_hair_version_and_not_the_refused_one():
    files = ["front", "front_cutout", "left_cutout", "back_cutout", "right_cutout", "quarter_cutout", "quarter2_cutout", "top_cutout",
             "pose_ready_cutout", "pose_refused_cutout", "bald_front_cutout", "bald_quarter_cutout", "bald_quarter2_cutout",
             "bald_left_cutout", "bald_right_cutout", "zz_cutout", "aa_cutout", "front_cutout_even"]
    keys = E.set_keys(files)
    assert keys == ["front_cutout", "left_cutout", "back_cutout", "right_cutout", "quarter_cutout", "quarter2_cutout", "top_cutout",
                    "pose_ready_cutout", "bald_front_cutout", "bald_quarter_cutout", "bald_quarter2_cutout", "bald_left_cutout",
                    "bald_right_cutout", "aa_cutout", "zz_cutout"]
    assert "bald_quarter2_cutout" in keys and "pose_refused_cutout" not in keys and "front" not in keys


def test_groups_put_the_step_one_picture_first_on_every_sheet_and_merge_equal_pictures():
    cuts = [("concept_cutout", LIT[0])]
    for i in range(13):
        cuts.append((f"v{i}_cutout", Image.fromarray(np.roll(np.asarray(LIT[i % 3]), 3 * (i + 1), axis=1), "RGBA")))
    cuts.append(("same_as_v0_cutout", cuts[1][1].copy()))
    gs = E.groups(cuts)
    assert [len(g.keys) for g in gs] == [8, 7] and gs[0].keys[0] == gs[1].keys[0] == "concept_cutout"
    assert sum(k == "concept_cutout" for g in gs for k in g.keys) == 2                   # first on both, once on each
    assert all("same_as_v0_cutout" not in g.keys for g in gs)                             # same bytes are one cell


def test_two_sheets_share_every_decision(monkeypatch):
    """Fourteen cut-outs on two sheets: the step 1 copy comes from the first sheet, and one bad Klein cell on the second
    sheet leaves pass 1 for both."""
    pics = [(SUBS[i % 3][0], SUBS[i % 3][2]) for i in range(14)]
    cuts = []
    for i, (a, m) in enumerate(pics):
        p = shift(SUBS[i % 3][1], light(i % 3)[..., None])
        cuts.append((f"k{i}", Image.fromarray(np.roll(np.dstack([p, m]), 4 * (i + 1), axis=1), "RGBA")))
    flat_pics = [np.roll(a, 4 * (i + 1), axis=1) for i, (a, m) in enumerate(pics)]
    gs = E.groups(cuts)
    assert len(gs) == 2 and gs[0].keys[0] == gs[1].keys[0]
    sheets = [E.contact_sheet([flat_pics[int(k[1:])] for k in g.keys]) for g in gs]
    for g, s in zip(gs, sheets):
        g.placed = E.place(g.pics, g.masks, s)
    assert all(min(E.matches(g.placed)) >= E.MATCH_MIN for g in gs)
    bad = sheets[1].copy()
    bad.paste((E.GREY,) * 3, (E.CELL, 0, 2 * E.CELL, E.CELL))                                # one Klein cell on the second sheet left empty
    flats = [sheets[0], bad]
    out, info = E.solve(gs, flats)
    assert info["passes"] == 1                                                            # one bad Klein cell on either sheet
    assert min(info["match_flat"].values()) < E.MATCH_MIN and len(out) == 2


# ---------------------------------------------------------------- the graphs
def classes(g):
    return [n["class_type"] for n in g.values()]


def test_albedo_graph_has_every_node_and_a_save_node():
    g = G.albedo_graph("sheet.png", "pre")
    for c in ("UNETLoader", "LoraLoaderModelOnly", "ModelSamplingAuraFlow", "ConditioningLoader", "VAELoader", "LoadImage", "VAEEncode",
              "DisableNoise", "KSamplerSelect", "ManualSigmas", "BasicGuider", "SamplerCustomAdvanced", "VAEDecode", "MarigoldV2PostProcess", "SaveImage"):
        assert c in classes(g), c
    assert g["m"]["inputs"]["sampling"] == "img_to_img_velocity" and g["m"]["inputs"]["shift"] == 1.73
    assert g["s"]["inputs"]["sigmas"] == "0.5, 0" and g["p"]["inputs"]["prediction"] == "albedo"
    assert g["save"]["class_type"] == "SaveImage" and g["save"]["inputs"]["images"] == ["p", 0] and g["save"]["inputs"]["filename_prefix"] == "pre"
    assert g["i"]["inputs"]["image"] == "sheet.png"
    assert g["u"]["inputs"]["unet_name"] == "Qwen\\qwen_image_edit_2511_fp8mixed.safetensors"
    assert g["l"]["inputs"]["lora_name"] == "Qwen\\marigold_v2_albedo.safetensors" and g["l"]["inputs"]["strength_model"] == 1.0
    assert g["v"]["inputs"]["vae_name"] == "Qwen\\marigold_v2_albedo_vae.safetensors"
    assert g["c"]["inputs"]["conditioning_name"] == "marigold_v2_albedo_conditioning.safetensors"
    assert "seed" not in str(g).lower() and "text" not in g["g"]["inputs"]                     # no prompt and no seed


def test_flat_graph_has_the_reference_wiring():
    g = G.flat_graph("sheet.png", E.PROMPT, E.SEED, "pre", 2048, 1024)
    assert classes(g).count("ReferenceLatent") == 2 and "BasicGuider" not in classes(g)
    assert g["9"]["class_type"] == "CFGGuider" and g["9"]["inputs"]["cfg"] == 1.0
    assert g["s"]["inputs"]["megapixels"] == pytest.approx(2048 * 1024 / 1e6) and g["s"]["inputs"]["resolution_steps"] == 16
    assert g["6"]["inputs"]["steps"] == 4 and g["7"]["inputs"]["noise_seed"] == 7
    assert g["4"]["inputs"]["text"] == E.PROMPT and g["z"]["class_type"] == "ConditioningZeroOut"
    assert g["rp"]["inputs"]["conditioning"] == ["4", 0] and g["rn"]["inputs"]["conditioning"] == ["z", 0]
    assert g["5"]["inputs"]["width"] == 2048 and g["5"]["inputs"]["height"] == 1024
    assert g["save"]["inputs"]["images"] == ["11", 0] and g["i"]["inputs"]["image"] == "sheet.png"


def test_the_graphs_name_only_files_on_the_model_list():
    """tests/test_model_list.py scans graphs/*.py; here the four Marigold-side files are named by the graph and listed."""
    import json
    here = Path(__file__).resolve().parents[2]
    dl = json.loads((here / "setup" / "downloads.json").read_text(encoding="utf-8"))
    saved = {d.get("save_as") for d in dl["models"].values()}
    for name in ("marigold_v2_albedo.safetensors", "marigold_v2_albedo_vae.safetensors", "marigold_v2_albedo_conditioning.safetensors"):
        assert name in saved
        assert name in str(G.albedo_graph("x", "p"))
    for key in ("marigold_albedo", "marigold_albedo_vae", "marigold_albedo_conditioning"):
        assert key in dl["models"] and dl["models"][key]["required"] is False
    # people are evened by default, so the starter set holds the pass's files, Klein and its decoder included
    for key in ("marigold_albedo", "marigold_albedo_vae", "marigold_albedo_conditioning", "klein", "flux2_vae"):
        assert [s["id"] for s in dl["sets"] if f"model:{key}" in s["items"]] == ["starter"]
        assert dl["models"][key]["licence"] == "Apache-2.0"
    starter = next(s for s in dl["sets"] if s["id"] == "starter")
    size = lambda s: sum(dl[{"model": "models", "addon": "addons", "project_file": "project_files"}[i.partition(":")[0]]][i.partition(":")[2]]["size"] for i in s["items"])
    assert len(starter["items"]) == 29 and size(starter) == 77_395_173_148
    assert dl["models"]["marigold_albedo"]["size"] + dl["models"]["marigold_albedo_vae"]["size"] + dl["models"]["marigold_albedo_conditioning"]["size"] == 1_960_144_342


# ---------------------------------------------------------------- make_set on a fake card
class FakeCtx:
    def __init__(self):
        self.instance, self.clients = "a", {"a": object()}
        self.cancelled = self.rerouted = False
        self.prompts = []

    def check_cancelled(self):
        if self.cancelled or self.rerouted:
            raise JobCancelled()

    def progress(self, *a):
        pass


class FakeClient:
    async def object_info(self, node):
        return None


class FakeCard:
    """The sheets a fake engine returns: what each call does, and a count of the calls."""

    def __init__(self, marigold=None, klein=None):
        self.marigold = marigold or (lambda sheet: FLAT)
        self.klein = klein or (lambda sheet: FLAT)
        self.calls = []                     # "marigold" or "klein", in order


class FakeSC:
    def __init__(self, tmp, card, cutouts, files, source_cut):
        self.ctx = FakeCtx()
        self.settings = SimpleNamespace(stage_instances={"concept": "a"})
        self.dir = tmp
        self.version = SimpleNamespace(id="v" * 32, files=files)
        self.card = card
        self.staged = {}
        self.fractions, self.messages, self.registered, self.models, self.timeouts = [], [], {}, [], []
        self.paths = {}
        self.source = SimpleNamespace(paths={"cutout": source_cut})

    def client(self, instance=None):
        return FakeClient()

    def prefix(self, tag=""):
        return f"vgac/x/{tag}"

    async def stage_input(self, path, name, instance=None):
        self.staged[name] = Image.open(path).convert("RGB")
        return name

    async def comfy(self, graph, instance=None, poll=1.0, message="", base=0.0, span=1.0, timeout=None):
        kind = "marigold" if "MarigoldV2PostProcess" in classes(graph) else "klein"
        self.card.calls.append(kind)
        self.timeouts.append(timeout)
        self.progress(base, message)
        sheet = self.staged[next(n["inputs"]["image"] for n in graph.values() if n["class_type"] == "LoadImage")]
        result = (self.card.marigold if kind == "marigold" else self.card.klein)(sheet)
        self.progress(base + span, f"{message}: finished, now working on the result on this computer")
        return {"image": result}

    async def download_image(self, entry, node, dest, instance=None):
        entry["image"].save(dest)
        return Path(dest)

    def progress(self, fraction=None, message=None):
        self.ctx.progress(fraction, message)
        if fraction is not None:
            self.fractions.append(fraction)
        if message:
            self.messages.append(message)
        self.ctx.check_cancelled()

    def register(self, key, path):
        self.registered[key] = Path(path)

    def use_model(self, mid):
        self.models.append(mid)


def make_world(tmp_path, monkeypatch, card, sub="w"):
    tmp_path = tmp_path / sub
    tmp_path.mkdir()
    names = ["front_cutout", "left_cutout"]
    files = {}
    paths = {}
    for k, c in zip(names, LIT[1:]):
        p = tmp_path / f"{k}.png"
        c.save(p)
        files[k] = str(p)
        paths[k] = p
    step1 = tmp_path / "step1.png"
    LIT[0].save(step1)
    out = tmp_path / "out"
    out.mkdir()
    sc = FakeSC(out, card, LIT, files, step1)
    sc.version.paths = paths
    monkeypatch.setattr(library, "version_file", lambda v, k, s=None: getattr(v, "paths", {}).get(k))
    return sc


def make(sc):
    return asyncio.run(E.make_set(sc, sc.source))


def test_make_set_with_both_models(tmp_path, monkeypatch):
    card = FakeCard()
    sc = make_world(tmp_path, monkeypatch, card)
    row = make(sc)
    assert row["used"] is True and row["passes"] == 2 and row["why"] is None and row["note"] is None
    assert card.calls == ["marigold", "klein"]                                  # one call each
    assert set(sc.registered) == {"concept_cutout_even", "front_cutout_even", "left_cutout_even"}
    assert sc.models == ["qwen_edit", "marigold_albedo", "klein"] and row["pictures"] == 3 and row["method"] == E.METHOD
    assert set(row["of"]) == {"concept_cutout", "front_cutout", "left_cutout"} and set(row["match"]) == set(row["of"])
    assert row["of"]["front_cutout"] == hashlib.sha1(Path(sc.version.paths["front_cutout"]).read_bytes()).hexdigest()
    assert row["before"] and row["after"] and set(row["seconds"]) == {"card", "work"}
    ref, _ = R.even_set(LIT, FLAT, FLAT)
    got = [Image.open(sc.registered[k]).convert("RGBA") for k in ("concept_cutout_even", "front_cutout_even", "left_cutout_even")]
    assert same_pictures(got, ref)                                              # the registered copies are the frozen recipe's bytes
    assert all(t == E.CARD_LIMIT_SECONDS for t in sc.timeouts)                  # each call is given 300 s
    # progress stays between 0.96 and 0.98 and the text starts with the plain words
    assert all(0.96 <= f <= 0.98 for f in sc.fractions) and sc.fractions
    assert all(m.startswith(E.PROGRESS) for m in sc.messages)


@pytest.mark.parametrize("klein", ["error", "blank", "flipped"])
def test_klein_missing_blank_or_wrong_gives_pass_one_and_no_note(tmp_path, monkeypatch, klein):
    def boom(sheet):
        raise RuntimeError("no model")

    cards = dict(error=boom, blank=lambda s: BLANK, flipped=lambda s: with_cell_flipped(FLAT))
    card = FakeCard(klein=cards[klein])
    sc = make_world(tmp_path, monkeypatch, card)
    row = make(sc)
    assert row["used"] is True and row["passes"] == 1 and row["why"] is None and row["note"] is None
    assert card.calls == ["marigold", "klein"]
    assert "klein" not in sc.models
    got = [Image.open(sc.registered[k]).convert("RGBA") for k in ("concept_cutout_even", "front_cutout_even", "left_cutout_even")]
    assert same_pictures(got, R.even_set(LIT, FLAT, None)[0])                   # equal to the run with no Klein sheet at all
    if klein != "error":
        assert row["match_flat"] and min(row["match_flat"].values()) < E.MATCH_MIN


@pytest.mark.parametrize("marigold", ["blank", "flipped"])
def test_a_bad_marigold_cell_makes_nothing_and_never_calls_klein(tmp_path, monkeypatch, marigold):
    card = FakeCard(marigold=(lambda s: BLANK) if marigold == "blank" else (lambda s: with_cell_flipped(FLAT)))
    sc = make_world(tmp_path, monkeypatch, card)
    row = make(sc)
    assert row["used"] is False and row["why"] == "match" and row["note"] == E.WHY["match"] and row["passes"] is None
    assert card.calls == ["marigold"]
    assert sc.registered == {} and not list(sc.dir.glob("*_even.png"))


def test_the_match_gate_is_what_stops_a_flipped_marigold_cell(tmp_path, monkeypatch):
    """The planted fault: the gate left out. The flipped cell (it reads 0.767) would then be used."""
    card = FakeCard(marigold=lambda s: with_cell_flipped(FLAT))
    sc = make_world(tmp_path, monkeypatch, card)
    with patched(MATCH_MIN=0.0, solve=lambda gs, flats: ([g.cutouts for g in gs], dict(passes=1, match_flat=None, before={}, after={}))):
        row = make(sc)
    assert row["used"] is True                                                  # so the gate above is the only thing that stops it


def test_a_failed_marigold_call_is_card_or_no_model(tmp_path, monkeypatch):
    def boom(sheet):
        raise RuntimeError("engine error")

    card = FakeCard(marigold=boom)
    sc = make_world(tmp_path, monkeypatch, card)
    row = make(sc)
    assert row["used"] is False and row["why"] == "card" and card.calls == ["marigold"]
    # the engine's own list lacks the file: no_model
    info = {"input": {"required": {"unet_name": [["other.safetensors"]], "lora_name": [["other.safetensors"]], "vae_name": [["other.safetensors"]],
                                   "conditioning_name": [["other.safetensors"]]}}}

    class Lacking(FakeClient):
        async def object_info(self, node):
            return info

    sc = make_world(tmp_path, monkeypatch, FakeCard(marigold=boom), "lacking")
    sc.client = lambda instance=None: Lacking()
    row = make(sc)
    assert row["why"] == "no_model" and row["note"] == E.WHY["no_model"]


def test_no_step_one_cutout_and_other_errors(tmp_path, monkeypatch):
    sc = make_world(tmp_path, monkeypatch, FakeCard())
    sc.source = SimpleNamespace(paths={})
    row = make(sc)
    assert row["used"] is False and row["why"] == "no_cutout" and sc.card.calls == []
    sc = make_world(tmp_path, monkeypatch, FakeCard(), "broken")
    with patched(solve=lambda gs, flats: 1 / 0):
        row = make(sc)
    assert row["used"] is False and row["why"] == "error" and sc.registered == {}


@pytest.mark.parametrize("where", ["marigold", "klein"])
@pytest.mark.parametrize("how", ["stop", "card_off"])
def test_a_stop_or_a_card_turned_off_ends_in_job_cancelled(tmp_path, monkeypatch, where, how):
    holder = {}

    def act(sheet):
        if how == "stop":
            holder["sc"].ctx.cancelled = True
            raise JobCancelled()
        holder["sc"].ctx.rerouted = True                                         # an ordinary exception while the card is turned off
        raise RuntimeError("the card went away")

    card = FakeCard(**{where: act})
    sc = make_world(tmp_path, monkeypatch, card)
    holder["sc"] = sc
    with pytest.raises(JobCancelled):
        make(sc)
    assert sc.registered == {}


# ---------------------------------------------------------------- the call time limit and the note check
class StalledClient:
    name = "a"

    def __init__(self, stall):
        self.stall, self.withdrawn, self.timeouts = stall, [], []

    async def run(self, graph, poll_seconds=1.0, timeout=None, on_poll=None):
        from vgac.comfy import ComfyStalled

        self.timeouts.append(timeout)
        if self.stall:
            raise ComfyStalled("timed out")
        return {"ok": True}

    async def withdraw(self, prompt_id):
        self.withdrawn.append(prompt_id)
        return "interrupted"


def _comfy_self(client, other=None):
    prompts = [(other or StalledClient(False), "someone-else"), (client, "mine-1"), (client, "mine-2")]
    return SimpleNamespace(client=lambda inst=None: client, note_card=lambda n: None, progress=lambda *a: None,
                           ctx=SimpleNamespace(progress=lambda *a: None, check_cancelled=lambda: None, prompts=prompts),
                           settings=SimpleNamespace(job_timeout_seconds=3600.0, stage_instances={}, instances={}))


def test_a_stalled_card_call_withdraws_its_own_prompt_only():
    from vgac.comfy import ComfyError
    from vgac.stages.base import StageContext

    c = StalledClient(True)
    with pytest.raises(ComfyError):
        asyncio.run(StageContext.comfy(_comfy_self(c), {"x": {"class_type": "LoadImage"}}, timeout=E.CARD_LIMIT_SECONDS))
    assert c.timeouts == [300.0] and c.withdrawn == ["mine-2"]                  # the last of this client's prompts, nobody else's
    c = StalledClient(True)
    with pytest.raises(ComfyError):
        asyncio.run(StageContext.comfy(_comfy_self(c), {"x": {"class_type": "LoadImage"}}))
    assert c.timeouts == [3600.0] and c.withdrawn == []                         # a call without a timeout withdraws nothing, limit as today


def test_the_timeout_never_lengthens_the_job_limit():
    from vgac.stages.base import StageContext

    c = StalledClient(False)
    me = _comfy_self(c)
    me.settings.job_timeout_seconds = 120.0
    asyncio.run(StageContext.comfy(me, {"x": {"class_type": "LoadImage"}}, timeout=E.CARD_LIMIT_SECONDS))
    assert c.timeouts == [120.0]


def test_the_note_check_counts_against_nothing(monkeypatch):
    note = quality.check("views_even", False, "match", None, vars={"why": "x"})
    other = quality.check("some_check", True, 1, 1)
    s = quality.summarise([note, other])
    assert s["gate_ok"] is True and s["checks_failed"] == [] and s["checks_passed"] == 1
    bad = quality.check("some_check", False, 1, 2)
    s = quality.summarise([note, bad])
    assert s["gate_ok"] is False and s["checks_failed"] == ["some_check"] and s["checks_passed"] == 0
    monkeypatch.setattr(quality, "NOTE_CHECKS", ())
    assert quality.summarise([note, other])["gate_ok"] is False                 # the planted fault: the list left empty


def test_autopilot_does_not_stop_for_the_note_check(monkeypatch):
    from vgac import autopilot

    v = SimpleNamespace(metrics={"checks": [quality.check("views_even", False, "match", None, vars={"why": "x"}),
                                            quality.check("some_check", False, 1, 2)]})
    assert [c["name"] for c in autopilot._failed_checks(v)] == ["some_check"]
    only = SimpleNamespace(metrics={"checks": [quality.check("views_even", False, "match", None, vars={"why": "x"})]})
    assert autopilot._failed_checks(only) == []
    for stop_on in ("never", "block", "warn"):
        assert autopilot._passes(only, stop_on) == (True, None)
    monkeypatch.setattr(quality, "NOTE_CHECKS", ())                              # the planted fault: the list left empty
    assert autopilot._passes(only, "warn")[0] is False
