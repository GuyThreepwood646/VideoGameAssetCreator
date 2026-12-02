"""Reference implementation: take the light out of every picture of ONE asset, so the pictures are even and agree.

The recipe as frozen on 2026-12-01, kept here only as the witness that vgac/evenlight.py gives its bytes: tests/test_evenlight.py
runs both on the same pictures. Do not edit it. numpy, OpenCV and Pillow only. Nothing here uses a card.

How it works, in plain words
1. All cut-outs of the asset (step 1 first, then every view) go on one contact sheet, plain grey (235, 235, 235).
2. Two models look at the same sheet, once each:
   a. Marigold V2 albedo (one deterministic step on the Qwen-Image-Edit 2511 base the app already ships): a pixel-aligned copy
      of the sheet with the light taken out. Very good at real shade and cast shadows; it leaves shade the artist painted in
      another hue (a brown and navy "dark side").
   b. FLUX.2 Klein 4B redraws the sheet in flat light (PROMPT, seed 7). It understands painted shade, but it moves and
      simplifies things.
   Neither model's pixels are kept. They are only used to learn which pixels are one material and how the light changed them.
3. register() lays each cell over its own cut-out (Marigold's fits as it is; Klein moves things by up to 5 percent).
4. level() splits a sheet into tones, joins tones that differ only a little into one material over ALL pictures, reads the
   broad light change inside each material (a blur that never crosses into another material), and gives a smooth gain. A
   material keeps the brightness its lit part has in the step 1 picture, which is the picture the person accepted.
   It is run twice: with Marigold's sheet on the original pixels, then with Klein's sheet on that result, where it may only
   LIFT (FLOOR): Klein's misplaced shapes can then no longer print dark smears.
5. apply() puts the gain on the ORIGINAL pixels. A pixel is never lifted past the tone its material has in the sheet plus ROOM
   (rim light and outlines stay as they are).
The output has the original's own lines, brushwork and alpha. If Klein's sheet does not match, the first pass alone is used.
If Marigold's does not match, nothing is made and the pictures stay as drawn.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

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
def level(pictures: list[np.ndarray], masks: list[np.ndarray], placed: list[Cell]) -> list[dict]:
    """Every picture's gain (log2, WORK size) and tint. pictures[0] is the step 1 picture."""
    z = lambda a: cv2.resize(a.astype(np.float32), (WORK, WORK), interpolation=cv2.INTER_AREA)
    F = [cv2.resize(c.flat, (WORK, WORK), interpolation=cv2.INTER_AREA) for c in placed]
    M = [z(m) for m in masks]
    V = [cv2.erode(z(c.valid), np.ones((3, 3), np.uint8)) for c in placed]
    S, C = tones(F, [m * (z(c.valid) > .9) for m, c in zip(M, placed)])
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


# ---------------------------------------------------------------- did it work (no card, used by the check and by the tests)
def evenness(pictures: list[np.ndarray], masks: list[np.ndarray], placed: list[Cell]) -> dict:
    """All in stops, per picture, inside one material so that a design's own colours do not count as light.
    within : spread of the broad tone.   side : left half against right half.   tone : this picture's material against the same
    material over the whole set (signed, so one dark view shows). Judge the WORST picture, not the mean: one bad view in seven
    moves a mean by almost nothing."""
    z = lambda a: cv2.resize(a.astype(np.float32), (WORK, WORK), interpolation=cv2.INTER_AREA)
    F = [cv2.resize(c.flat, (WORK, WORK), interpolation=cv2.INTER_AREA) for c in placed]
    M = [z(m) * (z(c.valid) > .9) for m, c in zip(masks, placed)]
    S, C = tones(F, M)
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


def albedo_graph(sheet_name: str, unet: str, lora: str, vae: str, conditioning: str) -> dict:
    """The ComfyUI graph for Marigold V2 (core nodes only)."""
    return {
        "u": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "l": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["u", 0], "lora_name": lora, "strength_model": 1.0}},
        "m": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["l", 0], "shift": 1.73, "sampling": "img_to_img_velocity"}},
        "c": {"class_type": "ConditioningLoader", "inputs": {"conditioning_name": conditioning}},
        "v": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "i": {"class_type": "LoadImage", "inputs": {"image": sheet_name}},
        "e": {"class_type": "VAEEncode", "inputs": {"pixels": ["i", 0], "vae": ["v", 0]}},
        "n": {"class_type": "DisableNoise", "inputs": {}},
        "k": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "s": {"class_type": "ManualSigmas", "inputs": {"sigmas": "0.5, 0"}},
        "g": {"class_type": "BasicGuider", "inputs": {"model": ["m", 0], "conditioning": ["c", 0]}},
        "a": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["n", 0], "guider": ["g", 0], "sampler": ["k", 0], "sigmas": ["s", 0],
                                                                "latent_image": ["e", 0]}},
        "d": {"class_type": "VAEDecode", "inputs": {"samples": ["a", 0], "vae": ["v", 0]}},
        "p": {"class_type": "MarigoldV2PostProcess", "inputs": {"image": ["d", 0], "prediction": "albedo"}},
    }


def _square(a: np.ndarray) -> np.ndarray:
    return cv2.resize(a, (1024, 1024), interpolation=cv2.INTER_AREA) if a.shape[0] != 1024 else a


def _one_pass(pics, masks, sheet, floor=None):
    """One sheet on the pictures (squares at their own size): the new pictures (None when a cell does not match), match, cells."""
    P, K = [_square(p) for p in pics], [_square(m) for m in masks]
    placed = [register(f, m, p) for f, m, p in zip(cells(sheet, len(P), 1024), K, P)]
    match = [round(c.match, 3) for c in placed]
    if min(match) < MATCH_MIN:            # all or nothing: pictures of one set are never evened by halves
        return None, match, placed
    out = []
    for p, m, r in zip(pics, masks, level(P, K, placed)):
        g = r["gain"] if floor is None else np.maximum(r["gain"], floor)
        out.append(apply(p, m, g, r["tint"], r["goal"]))
    return out, match, placed


def even_set(cutouts: list[Image.Image], albedo_sheet: Image.Image, flat_sheet: Image.Image | None) -> tuple[list[Image.Image] | None, dict]:
    """cutouts[0] is the step 1 cut-out. albedo_sheet is Marigold's copy of contact_sheet(...), flat_sheet is Klein's redraw of the
    same sheet (None when Klein is not installed or failed). Returns RGBA pictures with the original alpha, or None when the albedo
    sheet does not match, and the numbers for the version's record."""
    pics, masks = zip(*[over_grey(c) for c in cutouts])
    first, match_a, placed = _one_pass(pics, masks, albedo_sheet)
    if first is None:
        return None, dict(why="match", match=match_a)
    second, match_f = None, None
    if flat_sheet is not None:
        mixed = [(a * m[..., None] + GREY * (1 - m[..., None])).astype(np.uint8) for a, m in zip(first, masks)]
        second, match_f, _ = _one_pass(mixed, masks, flat_sheet, FLOOR)
    final = second or first
    out = []
    for c, p, full in zip(cutouts, pics, final):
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
    K = [_square(m) for m in masks]
    before = evenness([_square(p) for p in pics], K, placed)
    after = evenness([_square(over_grey(o)[0]) for o in out], K, placed)
    dark = [float(((stops(to_linear(a)) - stops(to_linear(b)))[m > .9] < -.5).mean()) for a, b, m in zip(final, pics, masks)]
    return out, dict(match=match_a, match_flat=match_f, passes=2 if second else 1, before=before, after=after,
                     darkened_half_stop=[round(x, 3) for x in dark])
