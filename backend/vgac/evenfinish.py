"""Take the light out of a finished model's base colour (the finish pass), at the end of the clean-up step (stages/prep.py),
after the cheeks and the eyes and before the facets and the shrink of a look. Off unless the setting even_finish or the
category's key says so (wanted).

numpy, OpenCV, Pillow and the app's own rasteriser (vgac.face). run() asks a card for the two copies of the contact sheet
(an albedo copy with Marigold, then a flat redraw with Klein) through evenlight's card call and hands them to solve().

1. render()  eight orthographic pictures of the base colour with no lamp: six round the model at 12 degrees, one from above, one
             from below. They go on one contact sheet of 512 px cells, exactly like the step 2 pictures.
2. the card  the albedo copy of that sheet and, optionally, the flat redraw.
3. stray()   read on the albedo copy before tidy: the share of each cell that is drawn away from the cut-out.
4. tidy()    the albedo copy sometimes holds stray marks on the empty background: they are painted out away from the subject, so
             only the subject's own outline decides the match.
5. solve()   the step 2 recipe (evenlight) on the eight pictures as one set: registers, levels per material over all eight,
             guards, two passes.
6. bake()    every picture's change (a smooth gain per pixel, log2, per channel) is read at every texel that picture sees,
             weighted by how squarely it faces the picture, faded to zero at outlines and depth steps, and averaged. Texels no
             picture sees take the gain of the nearest seen texels that face the same way. The gain goes on the texture's own
             pixels, so its detail stays.
Only the base colour changes. Emission, normal, roughness, metallic and alpha are never touched. When solve() refuses (a cell
under MATCH_MIN, or stray over STRAY_MAX) the texture is left byte for byte.

On a person the head takes the albedo copy's pass alone, fading into both passes over the neck (head_share): the flat
redraw has no features at a face's size on the sheet, and levelling a face after it paints patches beside the nose, along
the jaw and on the neck. The body keeps both passes, and with them the flatter side light.

bake() is cut in gains, fill and put so that a second texture on the same mesh (a separate hair map) can reuse the same
pictures: gains reads the views, fill spreads the gain to texels no view sees from a chosen source, put writes it on a texture.

On a person's face the gain is held: its average over the three channels (so the pass cannot tint the skin), softly capped at
FACE_CAP stops either way, by the face region's own weight (srcproject.face_zone, the face pass's finding). The pass takes the
shade a picture was lit with out of the body; the face keeps the tone it was painted in.
"""
from __future__ import annotations

import asyncio
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from . import evenlight as R
from . import face, glbparts, headtris

log = logging.getLogger("vgac.evenfinish")

METHOD = 2                          # the version of this recipe, written to the record
SIZE = 768                          # pixels per render
VIEWS = [(0, 12), (60, 12), (120, 12), (180, 12), (240, 12), (300, 12), (0, 72), (180, -50)]   # (yaw, tilt) degrees; front first
TEXELS = 1024                       # the gain is worked out on this atlas and enlarged to the texture
EDGE = 6                            # pixels over which a view fades out at outlines and depth steps
DEPTH = .012                        # a texel is seen when it is within this share of the size of the nearest surface
STEP = .04                          # a jump in depth larger than this share of the size is an outline
SEEN = .08                          # under this weight a texel is filled from its neighbours
MOST = 3.0                          # stops; evenlight itself stops at its CAP
STRAY_MAX = 0.05                    # share of a cell drawn away from its cut-out above which the sheet is refused
STRAY_DIFF = 26                     # a pixel this far from the empty background's median counts as drawn
FILL_SEED = 5                       # OpenCV's random state right before the neighbour index is built: the same bytes every run
SEEN_MIN = 100                      # under this many texels seen by some view nothing is changed
BASE = 0.965                        # where the step's progress bar stands while the pass runs (eyes 0.96, the glow after it)
PROGRESS = "Evening out the light in the colours"
LEASE_STEP = "even out the light"   # the card lease's step name, shown in the card's queue
CHECK = "paint_even"
NECK_FADE = 0.05                    # share of a person's height, under the head, over which the redraw's part comes in
FACE_REACH = 0.4                    # head widths past the face region over which the held gain gives way to the full gain
FACE_CAP = 0.5                      # stops: the most the pass may lighten or darken the face (soft cap on the channels' mean gain)
HEAD_MARGIN = 0.02                  # share of the height under the top HEAD_SHARE that still counts as head (chin, neck)
# Why a pass that was asked for could not be made, by code: the sentence goes after "The light was not evened out, because ".
# It promises nothing about the colours then: in a look that removes light, today's light removal runs after a failed pass.
WHY = {
    "no_model": "the model that evens it out (Marigold) is not installed (get it under Setup, Models)",
    "card": "the graphics card could not finish the job",
    "match": "the evened colours did not line up with the model",
    "error": "something went wrong while the light was evened out",
}


def cameras(mesh, views=VIEWS, size=SIZE):
    lo, hi = mesh["verts"].min(0), mesh["verts"].max(0)
    c, r = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
    out = []
    for yaw, tilt in views:
        cam = face.Camera(target=c, yaw_deg=yaw, scale=r, size=size, tilt_deg=tilt)
        p, _ = cam.project(mesh["verts"])
        s = max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) / size
        right, up, _ = cam.basis
        mid = (p.min(0) + p.max(0)) / 2 - size / 2
        target = c + right * mid[0] * r / size - up * mid[1] * r / size
        out.append(face.Camera(target=target, yaw_deg=yaw, scale=r * s * 1.12, size=size, tilt_deg=tilt))
    return out


def seen_model(glb, mesh, tex, eye_base: Path | None) -> tuple[dict, np.ndarray]:
    """What the pictures are drawn from, (mesh, texture uint8). mesh is the body alone when the eyes have their own
    texture, so it is drawn together with the eyes (their picture beside the body's) and the views show no open
    sockets. The body alone otherwise. The change is still laid on the body's own layout."""
    if eye_base is None or not Path(eye_base).is_file():
        return mesh, tex
    doc = glbparts.read(glb)
    ps = glbparts.parts(doc)
    name = lambda m: None if m is None else doc["json"]["materials"][m].get("name")
    eyes = {p["material"] for p in ps if face.is_eyes_material(name(p["material"]))}
    body = [p["material"] for p in ps if p["material"] not in eyes]
    if not eyes or not body:
        return mesh, tex
    pictures = {m: face.read_rgb(eye_base) for m in eyes}
    pictures[body[0]] = tex.astype(np.float64) / 255
    whole = glbparts.model(doc, ps, pictures)
    return whole["mesh"], np.clip(whole["picture"] * 255 + .5, 0, 255).astype(np.uint8)


def render(mesh, tex, cam) -> Image.Image:
    """One unlit picture as an RGBA cut-out, drawn at twice the size and brought down."""
    big = face.Camera(target=cam.target, yaw_deg=cam.yaw_deg, scale=cam.scale, size=cam.size * 2, tilt_deg=cam.tilt_deg)
    v = face.render_view(mesh, tex.astype(np.float64) / 255, big, 0)
    z = lambda a: cv2.resize(a.astype(np.float32), (cam.size, cam.size), interpolation=cv2.INTER_AREA)
    m = z(v["mask"])
    rgb = np.stack([z(v["image"][..., k] * v["mask"]) for k in range(3)], -1) / np.maximum(m, 1e-4)[..., None]
    return Image.fromarray(np.dstack([np.clip(rgb * 255 + .5, 0, 255).astype(np.uint8), np.clip(m * 255 + .5, 0, 255).astype(np.uint8)]), "RGBA")


def sheet(cutouts) -> Image.Image:
    return R.contact_sheet([R.over_grey(c)[0] for c in cutouts])


def _far(m: np.ndarray, w: int) -> np.ndarray:
    """Pixels of a cell that lie away from the cut-out (its alpha m, at the cell's size w)."""
    return cv2.dilate((m > 8).astype(np.uint8), np.ones((2 * (w // 40) + 1,) * 2, np.uint8)) == 0


def _cell_alpha(c: Image.Image, w: int) -> np.ndarray:
    return cv2.resize(np.asarray(c.convert("RGBA").getchannel("A")), (w, w), interpolation=cv2.INTER_AREA)


def tidy(albedo: Image.Image, cutouts) -> Image.Image:
    a = np.asarray(albedo.convert("RGB")).copy()
    cols = R.COLS[len(cutouts)]
    w = a.shape[1] // cols
    for i, c in enumerate(cutouts):
        y, x = i // cols * w, i % cols * w
        far = _far(_cell_alpha(c, w), w)
        cell = a[y:y + w, x:x + w]
        cell[far] = np.median(cell[far], 0) if far.any() else R.GREY
    return Image.fromarray(a)


def stray(albedo: Image.Image, cutouts) -> list[float]:
    """Per cell, read on the albedo copy before tidy: the share of the cut-out's area that is drawn away from the cut-out, in
    marks that touch it. tidy paints out the part of a wrong subject that lies outside the outline, which is the part that would
    fail it, so a moved, too big or different subject has to be seen here."""
    a = np.asarray(albedo.convert("RGB"))
    cols = R.COLS[len(cutouts)]
    w = a.shape[1] // cols
    out = []
    for i, c in enumerate(cutouts):
        y, x = i // cols * w, i % cols * w
        cell = a[y:y + w, x:x + w]
        m = _cell_alpha(c, w)
        far = _far(m, w)
        bg = np.median(cell[far], 0) if far.any() else np.full(3, R.GREY, np.float64)
        drawn = (np.abs(cell.astype(np.float32) - bg.astype(np.float32)).max(-1) > STRAY_DIFF).astype(np.uint8)
        drawn = cv2.morphologyEx(drawn, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab = cv2.connectedComponents(drawn, connectivity=8)
        touching = np.unique(lab[(m > 128) & (drawn > 0)])
        touching = touching[touching > 0]
        keep = np.isin(lab, touching) if len(touching) else np.zeros(drawn.shape, bool)
        area = max(int((m > 128).sum()), 1)
        out.append(float((keep & far).sum()) / area)
    return out


def texels(mesh, T=TEXELS):
    ras = face.rasterise(face.uv_pixels(mesh["uv"], T), np.zeros(len(mesh["uv"])), mesh["faces"], T)
    cov = ras["tri"] >= 0
    X = face.interpolate(mesh["verts"], mesh["faces"], ras)[cov]
    N = face.interpolate(mesh["vnormals"], mesh["faces"], ras)[cov]
    return cov, X, N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)


def gather(mesh, X, N, cam, img, alpha):
    """A view's pixels read at every texel: the value, and a weight (facing, seen, away from outlines)."""
    ras = face.view_raster(mesh, cam)
    m = ras["tri"] >= 0
    z = np.where(m, ras["z"], 1e9)
    p, dep = cam.project(X)
    x, y = p[:, 0], p[:, 1]
    xi, yi = np.clip(x.astype(int), 0, cam.size - 1), np.clip(y.astype(int), 0, cam.size - 1)
    size = np.ptp(mesh["verts"], axis=0).max()
    near = cv2.erode(np.where(m, z, -1e9).astype(np.float32), np.ones((3, 3), np.uint8))
    far = cv2.dilate(np.where(m, z, 1e9).astype(np.float32), np.ones((3, 3), np.uint8))
    inside = cv2.distanceTransform(((far - near < STEP * size) & (near > -1e8) & (alpha > .95)).astype(np.uint8), cv2.DIST_L2, 3)
    seen = (dep <= z[yi, xi] + DEPTH * size) & (x > 1) & (y > 1) & (x < cam.size - 2) & (y < cam.size - 2)
    w = np.where(seen, np.clip((cam.cos_to_camera(N, X) - .12) / .88, 0, 1) ** 2 * np.clip(inside[yi, xi] / EDGE, 0, 1), 0)
    return face.sample(img, x, y), w


def gains(mesh, X, N, cutouts, evened, views=VIEWS) -> tuple[np.ndarray, np.ndarray]:
    """The views' gains (log2 stops, per channel) averaged at every texel: (g, W), W the summed weight."""
    G, W = np.zeros((len(X), 3)), np.full(len(X), 1e-9)
    for c, o, cam in zip(cutouts, evened, cameras(mesh, views, cutouts[0].width)):
        a, b = np.asarray(c).astype(np.float32), np.asarray(o).astype(np.float32)
        q = np.clip(np.log2((R.to_linear(b[..., :3]) + .003) / (R.to_linear(a[..., :3]) + .003)), -MOST, MOST)
        v, w = gather(mesh, X, N, cam, q, a[..., 3] / 255)
        G += v * w[:, None]
        W += w
    return G / W[:, None], W


def fill(g, W, X, N, source, size: float | None = None) -> np.ndarray:
    """Texels no view sees (W under SEEN) take the gain of the nearest source texels that face the same way. source holds
    indices of seen texels; a sample of at most 40,000 of them builds the index. size is the model's largest extent (the
    texel positions' own extent when None). Returns a new array."""
    g = g.copy()
    size = float(np.ptp(X, axis=0).max()) if size is None else size
    ok = source[np.random.default_rng(0).choice(len(source), min(40000, len(source)), replace=False)]
    key = lambda i: np.ascontiguousarray(np.c_[X[i] / size, N[i] * .12], np.float32)
    cv2.setRNGSeed(FILL_SEED)
    tree = cv2.flann.Index(key(ok), dict(algorithm=1, trees=4))
    q = np.flatnonzero(W < SEEN)
    for i in range(0, len(q), 100000):
        part = q[i:i + 100000]
        jj, dd = tree.knnSearch(key(part), 12, params=dict(checks=128))
        k = 1 / (np.sqrt(np.maximum(dd, 0)) + 1e-3) ** 2
        f = (g[ok][jj] * k[..., None]).sum(1) / k.sum(1, keepdims=True)
        a = np.clip(W[part] / SEEN, 0, 1)[:, None]
        g[part] = g[part] * a + f * (1 - a)
    return g


def put(tex, cov, g) -> np.ndarray:
    """The gain spread past the island edges, enlarged to the texture, and 2 ** gain laid on its linear colour."""
    T = cov.shape[0]
    full = np.zeros((T, T, 3), np.float32)
    full[cov] = g
    _, lb = cv2.distanceTransformWithLabels((~cov).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    first = np.zeros((lb.max() + 1, 3), np.float32)
    first[lb[cov]] = full[cov]
    full = cv2.resize(np.where(cov[..., None], full, first[lb]), tex.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    return R.to_srgb(R.to_linear(tex) * 2 ** full)


def bake(mesh, tex, cutouts, evened, views=VIEWS) -> np.ndarray:
    cov, X, N = texels(mesh)
    g, W = gains(mesh, X, N, cutouts, evened, views)
    ok = np.flatnonzero(W > 1e-3)
    if len(ok) < 100:
        return tex
    return put(tex, cov, fill(g, W, X, N, ok, float(np.ptp(mesh["verts"], axis=0).max())))


def solve(cutouts, albedo: Image.Image, flat: Image.Image | None, person: bool = False) -> tuple[list[Image.Image] | None, dict]:
    """The step 2 recipe on the eight cut-outs as one set. albedo and flat are the card's copies of sheet(cutouts); flat may be
    None. Returns the evened cut-outs (None when refused) and the record: why and match when refused, else match, match_flat
    and passes. One group is built directly: two equal pictures must stay two cells. For a person whose second pass was
    taken, the record also holds on_head, the cut-outs evened without the flat redraw, for the head."""
    st = stray(albedo, cutouts)
    pm = [R.over_grey(c) for c in cutouts]
    g = R.Group([str(i) for i in range(len(cutouts))], list(cutouts), [p for p, _ in pm], [m for _, m in pm])
    g.placed = R.place(g.pics, g.masks, tidy(albedo, cutouts))
    m = R.matches(g.placed)
    if min(m) < R.MATCH_MIN or round(max(st), 3) > STRAY_MAX:
        return None, dict(why="match", match=min(m), stray=round(max(st), 3))
    flats = [flat] if flat is not None else None
    out, rec = R.solve([g], flats)
    mf = rec["match_flat"]
    info = dict(match=min(m), match_flat=min(mf.values()) if mf else None, passes=rec["passes"],
                stray=round(max(st), 3), before=rec["before"], after=rec["after"])
    if person and rec["passes"] == 2:
        info["on_head"] = R.solve([g], None)[0][0]
    return out[0], info


def wanted(params: dict, category_key: bool, engine: str | None, is_material: bool = False) -> bool:
    """Whether the pass is asked for. The person's setting (params["even_finish"]) wins when it is set. Unset, it is off for an
    imported model and when the person kept the light (params["delight"] == "keep"); else the category's own key. Never for a
    material."""
    if is_material:
        return False
    v = params.get("even_finish")
    if v is not None:
        return bool(v)
    if engine == "upload" or params.get("delight") == "keep":
        return False
    return bool(category_key)


def fits(cutouts, albedo: Image.Image) -> tuple[bool, list[float], list[float]]:
    """Whether the albedo copy lines up with the renders, as solve() decides it: (ok, match per cell, stray per cell). Read
    before the flat redraw is asked for, so a sheet that does not fit costs no second card call."""
    st = stray(albedo, cutouts)
    pm = [R.over_grey(c) for c in cutouts]
    m = R.matches(R.place([p for p, _ in pm], [k for _, k in pm], tidy(albedo, cutouts)))
    return min(m) >= R.MATCH_MIN and round(max(st), 3) <= STRAY_MAX, [round(float(v), 3) for v in m], [round(float(v), 3) for v in st]


def _gain_record(g: np.ndarray) -> list[float]:
    s = g.mean(-1)
    return [round(float(v), 3) for v in np.percentile(s, [5, 50, 95])] if len(s) else [0.0, 0.0, 0.0]


def head_share(mesh, X) -> np.ndarray:
    """How much of a person's head each position is, 0 to 1: 1 in the top share of the height (glTF: y is up), fading to 0
    over the neck."""
    y = mesh["verts"][:, 1]
    start = 1 - headtris.HEAD_SHARE - HEAD_MARGIN - NECK_FADE
    a = np.clip(((X[:, 1] - y.min()) / max(float(np.ptp(y)), 1e-9) - start) / NECK_FADE, 0, 1)
    return a * a * (3 - 2 * a)


def face_weight(mesh, tex: np.ndarray, head_yaw: float, pos: np.ndarray, nrm: np.ndarray) -> np.ndarray | None:
    """The face region's weight (0 to 1) at texels with surface positions pos and normals nrm: the face pass's own finding on
    the colour the pass is given (tex), looked at from where the face looks. None when no face is found."""
    from types import SimpleNamespace

    from . import facemarks, srcproject

    tok = facemarks.use_local()
    try:
        zone = srcproject.face_zone(mesh, tex.astype(np.float64) / 255, float(head_yaw))
        got = srcproject.zone_texels(SimpleNamespace(pos=pos, nrm=nrm), zone)
    finally:
        facemarks.done_local(tok)
    if got is None:
        return None
    w = got["face"]
    src = np.flatnonzero(w > 0.5)
    if len(src) < SEEN_MIN:
        return None
    # texels the head picture does not see (the jaw and cheeks turned away) take the weight of the nearest face texels, falling
    # to 0 over FACE_REACH head widths: a ramp in 3D, so the held gain meets the full gain without a step
    pick = src[np.random.default_rng(0).choice(len(src), min(40000, len(src)), replace=False)]
    cv2.setRNGSeed(FILL_SEED)
    tree = cv2.flann.Index(np.ascontiguousarray(pos[pick], np.float32), dict(algorithm=1, trees=4))
    _, dd = tree.knnSearch(np.ascontiguousarray(pos, np.float32), 1, params=dict(checks=64))
    reach = FACE_REACH * float(zone["head"].width)
    d = np.sqrt(np.maximum(dd[:, 0], 0))
    ramp = np.clip(1 - d / reach, 0, 1)
    return np.maximum(w, ramp * ramp * (3 - 2 * ramp))


def hold_face(g: np.ndarray, w: np.ndarray | None) -> np.ndarray:
    """The gain g (log2 stops, per channel) with the face's share w of it replaced by the channels' mean, softly capped at
    FACE_CAP either way: a smooth lift or fall of the tone, never a hue change. Returns a new array; g itself without a w."""
    if w is None:
        return g
    mean = g.mean(-1, keepdims=True)
    return g * (1 - w[:, None]) + FACE_CAP * np.tanh(mean / FACE_CAP) * w[:, None]


def _even_maps(mesh, tex: np.ndarray, hair: tuple[dict, np.ndarray] | None, cutouts, evened, on_head=None,
               head_yaw: float | None = None) -> dict[str, Any]:
    """The gain at every texel of the body (and of the hair's own texture), filled where no view sees, laid on the textures.
    With on_head (a person's cut-outs evened for the head) the texels of the head take the gain of those instead. With head_yaw
    (a person) the face's gain is held (hold_face).
    -> {base, hair, seen, gain}; base None when too few texels are seen."""
    cov, X, N = texels(mesh, TEXELS)
    g, W = gains(mesh, X, N, cutouts, evened, VIEWS)
    ok = np.flatnonzero(W > 1e-3)
    if len(ok) < SEEN_MIN:
        return dict(base=None, hair=None, seen=round(float(len(ok)) / max(len(W), 1), 4), gain=None)
    size = float(np.ptp(mesh["verts"], axis=0).max())
    g = fill(g, W, X, N, ok, size)
    gh = None
    if on_head is not None:
        gh = fill(gains(mesh, X, N, cutouts, on_head, VIEWS)[0], W, X, N, ok, size)
        a = head_share(mesh, X)[:, None]
        mixed = g * (1 - a) + gh * a
    else:
        mixed = g
    if head_yaw is not None:
        mixed = hold_face(mixed, face_weight(mesh, tex, head_yaw, X, N))
    out = dict(base=put(tex, cov, mixed), hair=None, seen=round(float(len(ok)) / len(W), 4), gain=_gain_record(mixed))
    if hair is not None:
        # the hair's own texture: its texels read the same views (the body mesh, which holds the hair triangles, decides what
        # each view sees); a hair texel no view sees is filled from the body's seen texels, so the hairline beside it agrees
        sub, htex = hair
        hcov, hX, hN = texels(sub, TEXELS)

        def of_hair(body, pictures):
            hg, hW = gains(mesh, hX, hN, cutouts, pictures, VIEWS)
            return fill(np.vstack([body, hg]), np.concatenate([np.full(len(body), 1.0), hW]), np.vstack([X, hX]), np.vstack([N, hN]), ok, size)[len(body):]

        h = of_hair(g, evened)
        if on_head is not None:
            a = head_share(mesh, hX)[:, None]
            h = h * (1 - a) + of_hair(gh, on_head) * a
        if head_yaw is not None:
            h = hold_face(h, face_weight(mesh, tex, head_yaw, hX, hN))
        out["hair"] = put(htex, hcov, h)
    return out


async def run(sc, glb: Path, maps: dict[str, Path], head_yaw: float | None = None) -> tuple[dict[str, Path], bool]:
    """The pass on the finished clean-up: renders, the card's two copies, solve, the gain baked into the base colour (and into
    hair_base_color when the hair has its own material; head_yaw, a person's, holds the face's gain), the GLB's base colour replaced, and base_color, base_color_lit and
    hair_base_color registered. Writes metrics.even_finish. -> (maps, used). Never raises: a pass that cannot be made leaves
    every file and the GLB byte for byte and records why; a stop (JobCancelled) passes through."""
    from . import hairmat, imaging, prefs
    from .jobs import JobCancelled
    from .stages import face_detail

    t_all = time.monotonic()
    clock = [0.0]
    t_render = [0.0]
    row: dict[str, Any] = dict(used=False, method=METHOD, passes=None, views=len(VIEWS), match=None, match_flat=None, stray=None,
                               seen=None, gain=None, before=None, after=None, hair=False, seconds=None, why=None, note=None)
    out_dir = sc.dir / "evenfinish"
    lease = None

    def fail(why: str) -> None:
        row.update(used=False, why=why, note=WHY[why])

    try:
        sc.progress(BASE, PROGRESS)
        out_dir.mkdir(parents=True, exist_ok=True)
        old_base = Path(maps["base_color"])
        hair_base, hair_layout = sc.file("hair_base_color"), sc.file("hair_layout")

        def prepare():
            t0 = time.monotonic()
            mesh = face.load_mesh(glb)
            if mesh is None:
                return None
            with Image.open(old_base) as im:
                tex = np.asarray(im.convert("RGB")).copy()
            seen, picture = seen_model(glb, mesh, tex, sc.file("eye_base_color"))
            cuts = [render(seen, picture, c) for c in cameras(mesh, VIEWS, SIZE)]
            sh = sheet(cuts)
            sh.save(out_dir / "sheet.png")
            t_render[0] = time.monotonic() - t0
            return mesh, tex, cuts, sh

        got = await asyncio.to_thread(prepare)
        if got is None:
            raise _Failed("error")
        mesh, tex, cutouts, sh = got

        inst, lease = await face_detail.hold_card(sc, LEASE_STEP, f"{PROGRESS}: waiting for a free graphics card")
        if inst is None:
            raise _Failed("card")
        try:
            albedo = await R._card(sc, R.albedo_graph, sh, "finish_marigold", BASE, clock, inst=inst, message=PROGRESS,
                                   folder=out_dir, span=0.005)
        except (JobCancelled, asyncio.CancelledError):
            raise
        except Exception:  # noqa: BLE001
            sc.ctx.check_cancelled()
            raise _Failed("no_model" if await R._missing_model(sc, inst) else "card")
        albedo.save(out_dir / "albedo.png")
        ok, match, st = await asyncio.to_thread(fits, cutouts, albedo)
        row.update(match=match, stray=st)
        if not ok:
            raise _Failed("match")

        # Klein is optional: a card turned off after Marigold's sheet, or any trouble, only means the first pass alone.
        flat = None
        off = lease.revoked if lease is not None else inst in prefs.disabled_instances(sc.settings)
        if not off:
            try:
                w, h = sh.size
                flat = await R._card(sc, lambda n, p: R.flat_graph(n, R.PROMPT, R.SEED, p, w, h), sh, "finish_klein", BASE + 0.005,
                                     clock, inst=inst, message=PROGRESS, folder=out_dir, span=0.005)
                flat.save(out_dir / "flat.png")
            except (JobCancelled, asyncio.CancelledError):
                raise
            except Exception:  # noqa: BLE001
                sc.ctx.check_cancelled()
                log.warning("the flat redraw of the finished model failed; the first pass alone is used", exc_info=True)
                flat = None
        if lease is not None:
            await lease.end()
            lease = None

        sc.progress(BASE + 0.01, PROGRESS)
        evened, info = await asyncio.to_thread(solve, cutouts, albedo, flat, sc.asset.category == "humanoid")
        if evened is None:
            raise _Failed("match")
        row.update(passes=info["passes"], match_flat=info.get("match_flat"), before=info.get("before"), after=info.get("after"))
        hair = None
        if hair_base is not None and hair_layout is not None:
            def read_hair():
                with Image.open(hair_base) as im:
                    return hairmat.submesh(hairmat.read_layout(hair_layout)), np.asarray(im.convert("RGB")).copy()
            hair = await asyncio.to_thread(read_hair)
        made = await asyncio.to_thread(_even_maps, mesh, tex, hair, cutouts, evened, info.get("on_head"), head_yaw)
        row.update(seen=made["seen"], gain=made["gain"])
        if made["base"] is None:
            raise _Failed("error")

        def write() -> dict[str, Path]:
            # every file under a new name first; the GLB last: an exception before it has changed nothing
            files = {"base_color": out_dir / "base_color.png", "base_color_lit": out_dir / "base_color_lit.png"}
            Image.fromarray(made["base"], "RGB").save(files["base_color"])
            shutil.copy2(old_base, files["base_color_lit"])
            if made["hair"] is not None:
                files["hair_base_color"] = out_dir / "hair_base_color.png"
                Image.fromarray(made["hair"], "RGB").save(files["hair_base_color"])
            imaging.glb_replace_images(glb, base_color=files["base_color"])
            return files

        files = await asyncio.to_thread(write)
        for key, p in files.items():
            sc.register(key, p)
        row.update(used=True, hair="hair_base_color" in files)
        sc.use_model("qwen_edit")
        sc.use_model("marigold_albedo")
        if info["passes"] == 2:
            sc.use_model("klein")
        maps = {**maps, "base_color": files["base_color"]}
    except (JobCancelled, asyncio.CancelledError):
        if lease is not None:
            await lease.end(interrupt=True)
        raise
    except _Failed as f:
        fail(f.why)
    except Exception:  # noqa: BLE001
        sc.ctx.check_cancelled()
        log.exception("the light of the finished model could not be evened out")
        fail("error")
    finally:
        if lease is not None and not lease.ended:
            await lease.end()
    work = time.monotonic() - t_all - clock[0] - t_render[0]
    row["seconds"] = dict(render=round(t_render[0], 1), card=round(clock[0], 1), work=round(work, 1))
    sc.set_metrics(even_finish=row)
    return maps, bool(row["used"])


class _Failed(Exception):
    def __init__(self, why: str) -> None:
        super().__init__(why)
        self.why = why


def checks(metrics: dict[str, Any] | None) -> list[dict[str, Any]]:
    """paint_even: a note (quality.NOTE_CHECKS) when the pass was asked for and could not be made; nothing otherwise. judge()
    builds it from the record, so a hair-only adjust or a shape edit that carries the record keeps it."""
    from . import quality

    row = (metrics or {}).get("even_finish") or {}
    why = row.get("why")
    if not why:
        return []
    return [quality.check(CHECK, False, why, None, vars={"why": WHY.get(why, WHY["error"])})]
