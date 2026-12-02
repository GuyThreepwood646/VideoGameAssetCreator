"""Even light: take the light out of every picture of one asset, so the pictures are even and agree with each other.

The recipe is the one frozen on 2026-12-01 (24,507 bytes), ported without change; this file adds the sheets of more than one
group, the shared tone split, the solve over groups and the step that makes the set. Nothing here is called by a step yet.

In plain words
1. All cut-outs of the asset (step 1 first, then every view) go on one contact sheet, plain grey (235, 235, 235).
2. Two models look at the same sheet, once each. Marigold V2 albedo (one deterministic step on the Qwen-Image-Edit 2511 model the
   app already uses) gives a pixel-aligned copy with the light taken out; it is good at real shade and cast shadows and leaves
   shade painted in another hue. FLUX.2 Klein 4B redraws the sheet in flat light (PROMPT, seed 7); it understands painted shade
   but moves and simplifies things. Neither model's pixels are kept: they only say which pixels are one material and how much
   the light changed them.
3. register() lays each flat cell over its own cut-out (Marigold's fits as it is; Klein moves things by up to 5 percent).
4. level() splits the cells into tones, joins tones that differ only a little into one material over ALL pictures, reads the
   broad light change inside each material (a blur that never crosses into another material) and gives a smooth gain. A
   material keeps the brightness its lit part has in the step 1 picture. It is run twice: with Marigold's sheet on the original
   pixels, then with Klein's sheet on that result, where it may only lift (FLOOR).
5. apply() puts the gain on the ORIGINAL pixels, never lifting a pixel past the tone its material has in the sheet plus ROOM.
The result keeps the original's own lines, brushwork and alpha. If Klein's sheet does not match, the first pass alone is the
result. If Marigold's does not match, nothing is made and the pictures stay as drawn.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image

from .graphs.evenlight import albedo_graph, flat_graph

log = logging.getLogger("vgac.evenlight")

PROMPT = ("Redraw the subjects in flat, even light, soft studio or cloudy-day light, with no strong shadows and no bright highlights. "
          "Keep the same subjects, colours, poses, framing and the plain light grey background.")
SEED = 7                # Klein only; Marigold has no seed. No retries: a bad Klein match just skips the second pass
FLOOR = -0.15           # the second (Klein) pass may darken a pixel by at most this many stops
CELL = 512              # pixels per picture on the sheet
GREY = 235
COLS = {1: 1, 2: 2, 3: 3, 4: 2, 5: 3, 6: 3, 7: 4, 8: 4}   # a sheet holds at most 8; a second sheet starts with the step 1 picture again
MATCH_MIN = 0.80        # outline overlap after register(); under this the cell is not trusted
WORK = 512              # broad work happens at this size, the gain is enlarged
TONES, JOIN = 14, 9.0   # k-means tones, and the Lab distance under which two tones are one material
SIGMA = 10.0            # the broad blur, in pixels at WORK
ANCHOR = 0.75           # the share of a material (in the step 1 picture) that counts as lit and keeps its brightness
TINT = 1.0              # how much of a coloured light (warm key, blue shade) is taken out of what is lifted ...
TINT_FULL = 0.5         # ... reached once a pixel is lifted by this many stops, and half as much of it out of what is darkened
CAP = 2.5               # most a pixel may change, in stops
EPS = 0.004
SPOT, SPOT_SIGMA = 0.20, 32.0   # a small thing may be darkened at most this many stops more than what surrounds it (thin light tubes, sun through slots)
ROOM = 0.30              # a pixel is never lifted more than this far past the tone the flat sheet gives its material

METHOD = 1               # the version of this recipe, written to the record
ONE_CELL = 1024          # the size every cell is laid over its picture at
CARD_LIMIT_SECONDS = 300.0   # one card call (a sheet) that has not answered by then is taken for hung

STEP1_KEY = "concept_cutout"     # the step 1 cut-out's name in the set (its copy is concept_cutout_even)
ORDER = ("front", "left", "back", "right", "quarter", "quarter2", "top", "pose_ready",
         "bald_front", "bald_quarter", "bald_quarter2", "bald_left", "bald_right")
PROGRESS = "All views are drawn. Evening out the light in the pictures"
# Why a set was not made, by code: the sentence goes after "The light was not evened out, because ".
WHY = {
    "no_model": "the model that evens it out (Marigold) is not installed (get it under Setup, Models), so the pictures are used as drawn",
    "card": "the graphics card could not draw the even copy, so the pictures are used as drawn",
    "match": "the even copy did not line up with the pictures, so the pictures are used as drawn",
    "no_cutout": "this version has no cut-out of the step 1 picture, so the pictures are used as drawn",
    "error": "something went wrong while the light was evened out, so the pictures are used as drawn",
}
# The files a Marigold call loads, as (node, input, file): what the engine's own lists must hold, and the loader's model id.
MARIGOLD_FILES = (
    ("UNETLoader", "unet_name", "qwen_image_edit_2511_fp8mixed.safetensors", "qwen_edit"),
    ("LoraLoaderModelOnly", "lora_name", "marigold_v2_albedo.safetensors", "marigold_albedo"),
    ("VAELoader", "vae_name", "marigold_v2_albedo_vae.safetensors", "marigold_albedo_vae"),
    ("ConditioningLoader", "conditioning_name", "marigold_v2_albedo_conditioning.safetensors", "marigold_albedo_conditioning"),
)



# ---------------------------------------------------------------- light arithmetic
def to_linear(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32) / 255.0
    return np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)


def to_srgb(l: np.ndarray) -> np.ndarray:
    l = np.clip(l, 0, 1)
    return np.clip(np.where(l <= .0031308, l * 12.92, 1.055 * l ** (1 / 2.4) - .055) * 255 + .5, 0, 255).astype(np.uint8)


def luma(l: np.ndarray) -> np.ndarray:
    return l @ np.array([.2126, .7152, .0722], np.float32)


def stops(l: np.ndarray) -> np.ndarray:
    return np.log2(luma(l) + EPS).astype(np.float32)


def _blur(a: np.ndarray, s: float) -> np.ndarray:
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)


def _masked_blur(a: np.ndarray, w: np.ndarray, s: float) -> np.ndarray:
    return _blur(a * w, s) / np.maximum(_blur(w, s), 1e-6)


def _guided(guide: np.ndarray, p: np.ndarray, w: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Edge-aware smoothing of p that follows the edges of guide (a masked guided filter)."""
    box = lambda a: cv2.blur(a, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)
    n = np.maximum(box(w), 1e-5)
    mi, mp = box(guide * w) / n, box(p * w) / n
    a = (box(guide * p * w) / n - mi * mp) / (box(guide * guide * w) / n - mi * mi + eps)
    b = mp - a * mi
    return box(a * w) / n * guide + box(b * w) / n


# ---------------------------------------------------------------- the sheet
def over_grey(cutout: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """A cut-out (RGBA) -> its picture on plain grey and its mask 0..1, both on a square canvas."""
    im = cutout.convert("RGBA")
    if im.width != im.height:
        s = max(im.size)
        sq = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        sq.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
        im = sq
    bg = Image.new("RGB", im.size, (GREY,) * 3)
    bg.paste(im, mask=im.getchannel("A"))
    return np.asarray(bg), np.asarray(im.getchannel("A")).astype(np.float32) / 255


def contact_sheet(pictures: list[np.ndarray], cell: int = CELL) -> Image.Image:
    n = len(pictures)
    cols = COLS[n]
    sheet = Image.new("RGB", (cols * cell, -(-n // cols) * cell), (GREY,) * 3)
    for i, p in enumerate(pictures):
        sheet.paste(Image.fromarray(p).resize((cell, cell), Image.LANCZOS), (i % cols * cell, i // cols * cell))
    return sheet


def cells(sheet: Image.Image, n: int, size: int) -> list[np.ndarray]:
    c = sheet.width // COLS[n]
    return [np.asarray(sheet.convert("RGB").crop((i % COLS[n] * c, i // COLS[n] * c, (i % COLS[n] + 1) * c, (i // COLS[n] + 1) * c))
                       .resize((size, size), Image.LANCZOS)) for i in range(n)]


# ---------------------------------------------------------------- laying a flat cell over its picture
@dataclass
class Cell:
    flat: np.ndarray     # the flat cell moved onto the picture
    match: float         # outline overlap, 0..1
    valid: np.ndarray    # 1 where the flat cell really shows the subject


def register(flat: np.ndarray, mask: np.ndarray, picture: np.ndarray, w: int = WORK) -> Cell:
    z = lambda a: cv2.resize(a.astype(np.float32), (w, w), interpolation=cv2.INTER_AREA)
    edge = np.concatenate([flat[:16].reshape(-1, 3), flat[-16:].reshape(-1, 3)])       # the plain background, read where the cut-out is not
    free = np.concatenate([mask[:16].reshape(-1), mask[-16:].reshape(-1)]) < .05       # (a subject may run off the bottom of its picture)
    bg = np.median(edge[free] if free.sum() > 500 else edge, 0)

    def outline(t: int) -> np.ndarray:
        d = cv2.morphologyEx((np.abs(flat.astype(np.float32) - bg).max(2) > t).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        k, lab, st, _ = cv2.connectedComponentsWithStats(d)
        return np.isin(lab, [i for i in range(1, k) if st[i, 4] > .03 * st[1:, 4].max()]).astype(np.uint8) if k > 1 else d

    # a white subject on light grey needs a lower threshold than a dark one: take the outline whose area is nearest the cut-out's
    drawn = min((outline(t) for t in (26, 14, 8)), key=lambda q: abs(np.log((q.sum() + 1) / max((mask > .5).sum(), 1))))
    a, b = z(mask > .5), z(drawn)
    overlap = lambda W: (lambda q: float(np.minimum(a, q).sum() / max(np.maximum(a, q).sum(), 1e-6)))(
        cv2.warpAffine(b, W, (w, w), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP))
    best, score = np.eye(2, 3, dtype=np.float32), overlap(np.eye(2, 3, dtype=np.float32))
    starts = [np.eye(2, 3, dtype=np.float32)]
    if (a > .5).any() and (b > .5).any():
        span = lambda q: ([np.nonzero(q.max(0) > .5)[0][[0, -1]], np.nonzero(q.max(1) > .5)[0][[0, -1]]])
        (ax, ay), (bx, by) = span(a), span(b)
        sx, sy = (bx[1] - bx[0]) / max(ax[1] - ax[0], 1), (by[1] - by[0]) / max(ay[1] - ay[0], 1)
        if .85 < sx < 1.15 and .85 < sy < 1.15:
            starts.insert(0, np.array([[sx, 0, bx[0] - sx * ax[0]], [0, sy, by[0] - sy * ay[0]]], np.float32))
    grad = lambda g: np.minimum(_blur(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), 2), 160) * .35
    A = _blur(a, 3) * 120 + grad(z(cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY)))
    B = _blur(b, 3) * 120 + grad(z(cv2.cvtColor(flat, cv2.COLOR_RGB2GRAY)))
    for W0 in starts:
        try:
            _, W1 = cv2.findTransformECC(A, B, W0.copy(), cv2.MOTION_AFFINE, (3, 80, 1e-5), None, 5)
        except cv2.error:
            W1 = W0
        for q in (W0, W1):
            if overlap(q) > score:
                best, score = q, overlap(q)
    V = best.copy()
    V[:, 2] *= flat.shape[0] / w
    move = lambda im, border: cv2.warpAffine(im, V, flat.shape[1::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=border)
    return Cell(move(flat, cv2.BORDER_REPLICATE), score, move(drawn.astype(np.float32), cv2.BORDER_CONSTANT))


# ---------------------------------------------------------------- materials
def tones(flats: list[np.ndarray], weights: list[np.ndarray]) -> tuple[list[np.ndarray], np.ndarray]:
    """k-means tones of the flat pictures together, and how much each pixel belongs to each tone."""
    lab = [cv2.cvtColor(cv2.medianBlur(f, 5), cv2.COLOR_RGB2LAB).astype(np.float32) * np.array([.7, 1, 1], np.float32) for f in flats]
    X = np.concatenate([l[w > .9][::31] for l, w in zip(lab, weights)])
    cv2.setRNGSeed(5)
    _, _, C = cv2.kmeans(X, min(TONES, max(2, len(X) // 50)), None, (3, 60, 1e-4), 4, cv2.KMEANS_PP_CENTERS)
    out = []
    for l in lab:
        d = np.stack([((l - c) ** 2).sum(-1) for c in C], -1)
        s = np.exp(-(d - d.min(-1, keepdims=True)) / (2 * 7.0 ** 2))
        out.append((s / s.sum(-1, keepdims=True)).astype(np.float32))
    return out, C


def materials(C: np.ndarray) -> np.ndarray:
    """Tones that differ only a little, mostly in lightness, are one material (a plain white object gives many tones and one material)."""
    Q = C * np.array([.45 / .7, 1, 1])
    g = list(range(len(C)))
    for i in range(len(C)):
        for j in range(i):
            if np.linalg.norm(Q[i] - Q[j]) < JOIN:
                a, b = g[i], g[j]
                g = [b if x == a else x for x in g]
    return np.array(g)


# ---------------------------------------------------------------- levelling
def level(pictures: list[np.ndarray], masks: list[np.ndarray], placed: list[Cell], split: tuple | None = None) -> list[dict]:
    """Every picture's gain (log2, WORK size) and tint. pictures[0] is the step 1 picture. `split` is the result of one
    tones() call on these cells (split_of), when the caller has it already."""
    z = lambda a: cv2.resize(a.astype(np.float32), (WORK, WORK), interpolation=cv2.INTER_AREA)
    F = [cv2.resize(c.flat, (WORK, WORK), interpolation=cv2.INTER_AREA) for c in placed]
    M = [z(m) for m in masks]
    V = [cv2.erode(z(c.valid), np.ones((3, 3), np.uint8)) for c in placed]
    S, C = split if split is not None else tones(F, [m * (z(c.valid) > .9) for m, c in zip(M, placed)])
    mat = materials(C)
    D, yfs, ys = [], [], []
    for p, f, m, s, v in zip(pictures, F, M, S, V):
        l = np.stack([z(c) for c in np.moveaxis(to_linear(p), -1, 0)], -1)
        lf = to_linear(f)
        y, yf = stops(l), stops(lf)
        w = cv2.erode((m > .9).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32) * (v > .9)
        dy = np.clip(yf - y, -4, 4)
        dc = np.clip((np.log2(lf + EPS) - yf[..., None]) - (np.log2(l + EPS) - y[..., None]), -2, 2).astype(np.float32)
        P, Pc, sure = [], [], []
        for k in range(len(C)):
            mk = s[..., k] * w
            d = _blur(mk, SIGMA)
            sure.append(np.clip(d / .02, 0, 1))
            d = np.maximum(d, 1e-6)
            P.append(_blur(dy * mk, SIGMA) / d)
            Pc.append(_blur(dc * mk[..., None], SIGMA) / d[..., None])
        D.append((w, s, P, Pc, sure))
        yfs.append(yf)
        ys.append(y)
    base, base_c = {}, {}
    for g in set(mat.tolist()):
        ks = np.nonzero(mat == g)[0]
        v, c = [], []
        for part in (D[:1], D):      # the step 1 picture decides; a material it does not show uses the whole set
            v, c = [], []
            for w, s, P, Pc, sure in part:
                a = np.stack([s[..., k] * sure[k] for k in ks], -1)
                t = np.maximum(a.sum(-1), 1e-6)
                q = (w > 0) & (t > .5)
                if q.sum() > 60:
                    v.append(((a * np.stack([P[k] for k in ks], -1)).sum(-1) / t)[q])
                    c.append((sum(a[..., i, None] * Pc[k] for i, k in enumerate(ks)) / t[..., None])[q])
            if sum(map(len, v)) > 400:
                break
        if v:
            v, c = np.concatenate(v), np.concatenate(c)
            base[g] = float(np.quantile(v, 1 - ANCHOR))
            base_c[g] = np.median(c[v <= np.quantile(v, .5)], 0)
    out = []
    for w, s, P, Pc, sure in D:
        g, t, n = np.zeros_like(w), np.zeros(w.shape + (3,), np.float32), np.full_like(w, 1e-6)
        b = np.zeros_like(w)
        for k in range(len(C)):
            if int(mat[k]) not in base:
                continue
            a = s[..., k] * sure[k]
            g += a * (P[k] - base[int(mat[k])])
            b += a * base[int(mat[k])]
            t += a[..., None] * (Pc[k] - base_c[int(mat[k])])
            n += a
        f = np.maximum(w, 1e-4)
        goal = _masked_blur(np.where(w > 0, yfs[len(out)] - b / n, 0), f, 1.0)      # the tone every pixel would have in the set's even light
        _, lab = cv2.distanceTransformWithLabels((w <= 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        near = np.zeros(lab.max() + 1, np.float32)
        near[lab[w > 0]] = goal[w > 0]
        goal = np.where(w > 0, goal, near[lab])
        gain = _masked_blur(np.where(w > 0, g / n, 0), f, .8)
        tint = np.stack([_masked_blur(np.where(w > 0, t[..., c] / n, 0), f, 3) for c in range(3)], -1)
        # light is broad: a small patch that would be darkened much more, or lifted much less, than what surrounds it is a lamp or a
        # misread, not light. Never past the tone the material has in the even picture, so what is lit already stays as it is.
        broad = _masked_blur(gain, f, SPOT_SIGMA)
        low = np.minimum(broad, 0) - SPOT
        lift = np.minimum(broad - SPOT, goal - _masked_blur(ys[len(out)], f, 1.5))
        tint *= np.where(gain < low, low / np.minimum(gain, -1e-3), 1)[..., None]
        gain = np.maximum(np.maximum(gain, low), np.where(lift > 0, lift, -9))
        out.append(dict(goal=goal, gain=gain, tint=tint))
    return out


def apply(rgb: np.ndarray, mask: np.ndarray, gain: np.ndarray, tint: np.ndarray, goal: np.ndarray | None = None) -> np.ndarray:
    """The gain on the original pixels at their own size. Alpha is not touched here: the caller keeps it byte for byte."""
    h, w = rgb.shape[:2]
    up = lambda a: cv2.resize(a.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    lo = to_linear(rgb)
    inside = np.maximum(cv2.erode((mask > .9).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), 1e-3)
    g = np.clip(_guided(stops(lo), up(gain), inside, max(4, int(6 * h / 1024)), .02), -CAP, CAP)
    if goal is not None:     # a rim light, a highlight or an outline mixed with the background is already as bright as its material: leave it
        room = up(goal) - _blur(stops(lo).astype(np.float32), max(.6, 1.0 * h / 1024)) + ROOM
        g = np.where(g > 0, np.minimum(g, np.maximum(room, 0)), g)
    share = np.where(g > 0, np.clip(g / TINT_FULL, 0, 1), .5 * np.clip(-g / TINT_FULL, 0, 1))
    out = lo * 2 ** (g[..., None] + TINT * up(tint) * share[..., None])
    top = out.max(2, keepdims=True)
    shoulder = np.where(top > .8, .8 + .2 * (1 - np.exp(-(top - .8) / .2)), top)                 # no clipped whites
    shoulder = np.where(g[..., None] <= 0, top, np.maximum(shoulder, np.minimum(top, lo.max(2, keepdims=True))))   # never darken what was already bright
    return to_srgb(out * (shoulder / np.maximum(top, 1e-6)))


def split_of(masks: list[np.ndarray], placed: list[Cell]) -> tuple:
    """The one tones() call of a set of cells: level and evenness build the same weights from the same cells, so a pass and
    the two evenness readings that go with it can share it. masks are the squares at the cells' own size."""
    z = lambda a: cv2.resize(a.astype(np.float32), (WORK, WORK), interpolation=cv2.INTER_AREA)
    F = [cv2.resize(c.flat, (WORK, WORK), interpolation=cv2.INTER_AREA) for c in placed]
    return tones(F, [z(m) * (z(c.valid) > .9) for m, c in zip(masks, placed)])


# ---------------------------------------------------------------- did it work (no card, used by the tests and the record)
def evenness(pictures: list[np.ndarray], masks: list[np.ndarray], placed: list[Cell], split: tuple | None = None) -> dict:
    """All in stops, per picture, inside one material so that a design's own colours do not count as light.
    within : spread of the broad tone.   side : left half against right half.   tone : this picture's material against the same
    material over the whole set (signed, so one dark view shows). Judge the WORST picture, not the mean: one bad view in seven
    moves a mean by almost nothing."""
    z = lambda a: cv2.resize(a.astype(np.float32), (WORK, WORK), interpolation=cv2.INTER_AREA)
    F = [cv2.resize(c.flat, (WORK, WORK), interpolation=cv2.INTER_AREA) for c in placed]
    M = [z(m) * (z(c.valid) > .9) for m, c in zip(masks, placed)]
    S, C = split if split is not None else tones(F, M)
    mat = materials(C)
    rows, med = [], {}
    X = np.broadcast_to(np.arange(WORK), (WORK, WORK))
    for i, (p, m, s) in enumerate(zip(pictures, M, S)):
        y = stops(np.stack([z(c) for c in np.moveaxis(to_linear(p), -1, 0)], -1))
        owner = mat[s.argmax(-1)]
        xs = np.nonzero((m > .9).any(0))[0]
        mid = (xs[0] + xs[-1]) / 2 if len(xs) else WORK / 2
        for g in set(mat.tolist()):
            q = (m > .9) & (owner == g)
            n = int(q.sum())
            if n < 800:
                continue
            w = q.astype(np.float32)
            l, r = q & (X < mid - 8), q & (X > mid + 8)
            rows.append((i, n, float(_masked_blur(y, w, 13)[q].std()), float(abs(np.median(y[l]) - np.median(y[r]))) if min(l.sum(), r.sum()) > 300 else None))
            med.setdefault(g, []).append((i, n, float(np.median(y[q]))))
    mean = lambda L: sum(n * v for n, v in L) / sum(n for n, _ in L) if L else None
    per = lambda k: [mean([(r[1], r[k]) for r in rows if r[0] == i and r[k] is not None]) for i in range(len(pictures))]
    dev: dict[int, list] = {}
    for v in med.values():
        if len(v) >= 2:
            c = sum(n * t for _, n, t in v) / sum(n for _, n, _ in v)
            for i, n, t in v:
                dev.setdefault(i, []).append((n, t - c))
    out = dict(within=per(2), side=per(3), tone=[mean(dev.get(i, [])) for i in range(len(pictures))], match=[c.match for c in placed])
    worst = lambda L: max((abs(x) for x in L if x is not None), default=None)
    return dict(out, worst={k: worst(out[k]) for k in ("within", "side", "tone")}, mean={k: (lambda L: float(np.mean(L)) if L else None)([abs(x) for x in out[k] if x is not None]) for k in ("within", "side", "tone")})

# ---------------------------------------------------------------- sheets of one set
def _square(a: np.ndarray) -> np.ndarray:
    return cv2.resize(a, (ONE_CELL, ONE_CELL), interpolation=cv2.INTER_AREA) if a.shape[0] != ONE_CELL else a


@dataclass
class Group:
    """One sheet's worth of the set."""
    keys: list[str]
    cutouts: list[Image.Image]
    pics: list[np.ndarray]     # over_grey: squares at their own size
    masks: list[np.ndarray]
    placed: list[Cell] | None = None


def _sig(im: Image.Image) -> tuple:
    return (im.size, im.mode, hashlib.sha1(im.tobytes()).digest())


def groups(cutouts: list[tuple[str, Image.Image]]) -> list[Group]:
    """The set in sheets of at most 8 cells. cutouts[0] is the step 1 picture: it is the first cell of every sheet and is
    solved with that sheet as its anchor. Cut-outs with the same bytes are one cell (the first key stands for them)."""
    seen: set[tuple] = set()
    kept: list[tuple[str, Image.Image]] = []
    for key, im in cutouts:
        s = _sig(im)
        if s not in seen:
            seen.add(s)
            kept.append((key, im))
    first, rest = kept[:1], kept[1:]
    out = []
    for i in range(0, max(len(rest), 1), 7):
        chunk = first + rest[i:i + 7]
        pm = [over_grey(c) for _, c in chunk]
        out.append(Group([k for k, _ in chunk], [c for _, c in chunk], [p for p, _ in pm], [m for _, m in pm]))
    return out


def place(pics: list[np.ndarray], masks: list[np.ndarray], sheet: Image.Image) -> list[Cell]:
    """The cells of a flat sheet laid over their pictures at ONE_CELL, nothing else. The match test is on round(match, 3)."""
    P, K = [_square(p) for p in pics], [_square(m) for m in masks]
    return [register(f, m, p) for f, m, p in zip(cells(sheet, len(P), ONE_CELL), K, P)]


def matches(placed: list[Cell]) -> list[float]:
    return [round(c.match, 3) for c in placed]


def light_pass(pics: list[np.ndarray], masks: list[np.ndarray], placed: list[Cell], floor: float | None = None,
               split: tuple | None = None) -> list[np.ndarray]:
    """One sheet's levelling on the pictures (squares at their own size), after the caller's match test."""
    P, K = [_square(p) for p in pics], [_square(m) for m in masks]
    out = []
    for p, m, r in zip(pics, masks, level(P, K, placed, split)):
        g = r["gain"] if floor is None else np.maximum(r["gain"], floor)
        out.append(apply(p, m, g, r["tint"], r["goal"]))
    return out


def _worst(readings: list[dict]) -> dict:
    out = {}
    for k in ("within", "side", "tone"):
        vals = [r["worst"][k] for r in readings if r["worst"][k] is not None]
        out[k] = max(vals) if vals else None
    return out


def solve(gs: list[Group], flats: list[Image.Image] | None) -> tuple[list[list[Image.Image]], dict]:
    """gs hold Marigold's cells, already matched. Returns RGBA pictures per group, with the original alpha, and
    {passes, match_flat, before, after}. Pass 1 is Marigold's cells on the originals. Pass 2 (with `flats`) lays Klein's cells
    over the pass 1 pictures (register follows the picture's own edges), is taken only when every cell of every sheet matches,
    and may darken by FLOOR at most."""
    splits = [split_of([_square(m) for m in g.masks], g.placed) for g in gs]
    first = [light_pass(g.pics, g.masks, g.placed, None, sp) for g, sp in zip(gs, splits)]
    second, match_flat = None, None
    if flats is not None:
        mixed = [[(a * m[..., None] + GREY * (1 - m[..., None])).astype(np.uint8) for a, m in zip(f, g.masks)] for f, g in zip(first, gs)]
        placed2 = [place(mx, g.masks, fl) for mx, g, fl in zip(mixed, gs, flats)]
        match_flat = {}
        for g, pl in zip(gs, placed2):
            for key, v in zip(g.keys, matches(pl)):
                match_flat.setdefault(key, v)
        if all(min(matches(pl)) >= MATCH_MIN for pl in placed2):
            second = [light_pass(mx, g.masks, pl, FLOOR) for mx, g, pl in zip(mixed, gs, placed2)]
    final = second or first
    pictures, before, after = [], [], []
    for g, fin, sp in zip(gs, final, splits):
        out = []
        for c, p, full in zip(g.cutouts, g.pics, fin):
            rgba = np.asarray(c.convert("RGBA")).copy()
            h, w = rgba.shape[:2]
            s = max(h, w)
            y0, x0 = (s - h) // 2, (s - w) // 2
            new, old = full[y0:y0 + h, x0:x0 + w], p[y0:y0 + h, x0:x0 + w]
            soft = (rgba[..., 3] > 0) & (rgba[..., 3] < 255)     # soft edge: the colour change of the nearest solid pixel, not the grey mix
            solid = rgba[..., 3] >= 250
            if solid.any():
                ratio = (to_linear(new) + .002) / (to_linear(old) + .002)
                _, lab = cv2.distanceTransformWithLabels((~solid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
                near = np.ones((lab.max() + 1, 3), np.float32)
                near[lab[solid]] = ratio[solid]
                edge = to_srgb(to_linear(rgba[..., :3]) * near[lab])
                rgba[..., :3] = np.where(soft[..., None], edge, np.where(solid[..., None], new, rgba[..., :3]))
            out.append(Image.fromarray(rgba, "RGBA"))
        pictures.append(out)
        K = [_square(m) for m in g.masks]
        before.append(evenness([_square(p) for p in g.pics], K, g.placed, sp))
        after.append(evenness([_square(over_grey(o)[0]) for o in out], K, g.placed, sp))
    return pictures, dict(passes=2 if second else 1, match_flat=match_flat, before=_worst(before), after=_worst(after))


# ---------------------------------------------------------------- the set of one version
def set_keys(files: Iterable[str]) -> list[str]:
    """The version's *_cutout keys in the fixed order (the views, then the pose and bald ones, then any other by name), without
    the step 1 name and without the keys of a refused pose picture."""
    from .stages.turnaround import REFUSED_KEYS

    have = {k for k in files if k.endswith("_cutout") and k not in REFUSED_KEYS and k != STEP1_KEY}
    first = [f"{n}_cutout" for n in ORDER if f"{n}_cutout" in have]
    return first + sorted(have - set(first))


def _instance(sc) -> str:
    """The card the calls go to: the one the job runs on (which may have taken over), else the concept stage's card."""
    return sc.ctx.instance if sc.ctx.instance in sc.ctx.clients else sc.settings.stage_instances["concept"]


async def _missing_model(sc, inst: str | None = None) -> bool:
    """True when the engine's own lists lack one of the four files a Marigold call loads (a file the person chose under "I
    already have this" counts as present). Only for the wording of a failed call; trouble asking says False. inst: the card
    asked (the step's own card when None)."""
    from . import model_choices, preflight

    try:
        chosen = model_choices.load()
        client = sc.client(inst or _instance(sc))
        for node, inp, name, mid in MARIGOLD_FILES:
            if f"model:{mid}" in chosen or f"companion:{mid}" in chosen:
                continue
            ch = preflight.combo_choices(await client.object_info(node), inp)
            if ch is not None and not preflight.has_file(ch, name):
                return True
        return False
    except Exception:  # noqa: BLE001  (the wording only)
        return False


class _Failed(Exception):
    """A set that cannot be made, with the code of its reason (WHY)."""

    def __init__(self, why: str) -> None:
        super().__init__(why)
        self.why = why


async def _card(sc, make_graph, sheet: Image.Image, tag: str, base: float, clock: list[float], inst: str | None = None,
                message: str = PROGRESS, folder: Path | None = None, span: float = 0.01) -> Image.Image:
    """One sheet through one graph on the card: saved in the version folder (or `folder`), staged, run with the call's time
    limit, the result read back. make_graph(staged name, prefix) gives the graph. inst: the card (the step's own when None);
    message: the progress line."""
    import time

    inst = inst or _instance(sc)
    where = folder or sc.dir
    src = where / f"even_{tag}.png"
    await asyncio.to_thread(sheet.save, src)
    name = await sc.stage_input(src, f"vgac_{sc.version.id[:8]}_even_{tag}.png", inst)
    t0 = time.monotonic()
    try:
        entry = await sc.comfy(make_graph(name, sc.prefix(f"even_{tag}")), instance=inst, message=message,
                               timeout=CARD_LIMIT_SECONDS, base=base, span=span)
        dest = await sc.download_image(entry, "save", where / f"even_{tag}_out.png", inst)
    finally:
        clock[0] += time.monotonic() - t0
        sc.progress(None, message)           # comfy ends on its own "now working on the result" line
    return await asyncio.to_thread(lambda: Image.open(dest).convert("RGB"))


async def make_set(sc, source) -> dict:
    """Make the even copies of one step 2 version and register them (`<key>_even`, and `concept_cutout_even` for the step 1
    picture). `source` is the step 1 version. Returns the record of the version (metrics.even_light): used, and on a set
    that could not be made, why and its sentence. A stop, or a card turned off part way, ends in JobCancelled as everywhere."""
    import time

    from . import library
    from .jobs import JobCancelled

    t_all = time.monotonic()
    clock = [0.0]
    row: dict[str, Any] = dict(used=False, method=METHOD, passes=None, of={}, match=None, match_flat=None, before=None, after=None,
                               seconds=None, pictures=0, why=None, note=None)

    def seconds() -> dict:
        return dict(card=round(clock[0], 1), work=round(time.monotonic() - t_all - clock[0], 1))

    try:
        step1 = library.version_file(source, "cutout", sc.settings) if source is not None else None
        if step1 is None:
            raise _Failed("no_cutout")
        paths = [(STEP1_KEY, step1)] + [(k, library.version_file(sc.version, k, sc.settings)) for k in set_keys(sc.version.files)]
        paths = [(k, p) for k, p in paths if p is not None]
        row["of"] = {k: hashlib.sha1(p.read_bytes()).hexdigest() for k, p in paths}
        row["pictures"] = len(paths)

        def read() -> list[tuple[str, Image.Image]]:
            out = []
            for k, p in paths:
                with Image.open(p) as im:
                    out.append((k, im.convert("RGBA")))
            return out

        cutouts = await asyncio.to_thread(read)
        gs = await asyncio.to_thread(groups, cutouts)
        sheets = [await asyncio.to_thread(contact_sheet, g.pics) for g in gs]

        # Marigold on every sheet first: the Qwen model is still loaded from drawing the views.
        for i, (g, sheet) in enumerate(zip(gs, sheets)):
            try:
                albedo = await _card(sc, albedo_graph, sheet, f"marigold_{i}", 0.96, clock)
            except (JobCancelled, asyncio.CancelledError):
                raise
            except Exception:  # noqa: BLE001
                sc.ctx.check_cancelled()
                raise _Failed("no_model" if await _missing_model(sc) else "card")
            g.placed = await asyncio.to_thread(place, g.pics, g.masks, albedo)
        row["match"] = {}
        for g in gs:
            for key, v in zip(g.keys, matches(g.placed)):
                row["match"].setdefault(key, v)
        if any(min(matches(g.placed)) < MATCH_MIN for g in gs):
            raise _Failed("match")

        # Klein is optional: any trouble here only means the first pass alone.
        flats: list[Image.Image] | None = []
        for i, (g, sheet) in enumerate(zip(gs, sheets)):
            try:
                w, h = sheet.size
                flats.append(await _card(sc, lambda n, p, w=w, h=h: flat_graph(n, PROMPT, SEED, p, w, h), sheet, f"klein_{i}", 0.97, clock))
            except (JobCancelled, asyncio.CancelledError):
                raise
            except Exception:  # noqa: BLE001
                sc.ctx.check_cancelled()
                log.warning("the flat redraw of the even-light sheet failed; the first pass alone is used", exc_info=True)
                flats = None
                break

        sc.progress(None, PROGRESS)
        pictures, info = await asyncio.to_thread(solve, gs, flats)

        done: dict[tuple, Image.Image] = {}
        for g, pics in zip(gs, pictures):
            for c, im in zip(g.cutouts, pics):
                done.setdefault(_sig(c), im)         # the first sheet's copy of the step 1 picture
        keyed = {k: done[_sig(c)] for k, c in cutouts}

        def write() -> dict[str, Path]:
            out = {}
            for k, im in keyed.items():
                dest = sc.dir / f"{k}_even.png"
                im.save(dest)
                out[k] = dest
            return out

        files = await asyncio.to_thread(write)
        for k, dest in files.items():
            sc.register(f"{k}_even", dest)
        row.update(used=True, passes=info["passes"], match_flat=info["match_flat"], before=info["before"], after=info["after"])
        sc.use_model("qwen_edit")
        sc.use_model("marigold_albedo")
        if info["passes"] == 2:
            sc.use_model("klein")
    except (JobCancelled, asyncio.CancelledError):
        raise
    except _Failed as f:
        row.update(used=False, why=f.why, note=WHY[f.why])
    except Exception:  # noqa: BLE001
        sc.ctx.check_cancelled()
        log.exception("the even-light set could not be made")
        row.update(used=False, why="error", note=WHY["error"])
    row["seconds"] = seconds()
    return row
