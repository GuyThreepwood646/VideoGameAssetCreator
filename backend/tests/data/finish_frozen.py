"""Reference implementation: take the light out of a FINISHED model's base colour (the 8,424 byte file frozen on 2026-12-01; only this docstring differs).

Kept only as the witness that vgac/evenfinish.py gives its bytes: tests/test_evenfinish.py runs both on the same made inputs. Do not
edit the code below. The module imports the even-light reference as `evenlight_reference`; the test puts tests/data/evenlight_frozen.py
there. Nothing here uses a card.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

import evenlight_reference as R     # in the app: from . import evenlight as R
from vgac import face

SIZE = 768                          # pixels per render
VIEWS = [(0, 12), (60, 12), (120, 12), (180, 12), (240, 12), (300, 12), (0, 72), (180, -50)]   # (yaw, tilt) degrees; front first
TEXELS = 1024                       # the gain is worked out on this atlas and enlarged to the texture
EDGE = 6                            # pixels over which a view fades out at outlines and depth steps
DEPTH = .012                        # a texel is seen when it is within this share of the size of the nearest surface
STEP = .04                          # a jump in depth larger than this share of the size is an outline
SEEN = .08                          # under this weight a texel is filled from its neighbours
MOST = 3.0                          # stops; even_set itself stops at 2.5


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


def tidy(albedo: Image.Image, cutouts) -> Image.Image:
    a = np.asarray(albedo.convert("RGB")).copy()
    cols = R.COLS[len(cutouts)]
    w = a.shape[1] // cols
    for i, c in enumerate(cutouts):
        y, x = i // cols * w, i % cols * w
        m = cv2.resize(np.asarray(c.convert("RGBA").getchannel("A")), (w, w), interpolation=cv2.INTER_AREA)
        far = cv2.dilate((m > 8).astype(np.uint8), np.ones((2 * (w // 40) + 1,) * 2, np.uint8)) == 0
        cell = a[y:y + w, x:x + w]
        cell[far] = np.median(cell[far], 0) if far.any() else R.GREY
    return Image.fromarray(a)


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


def bake(mesh, tex, cutouts, evened, views=VIEWS) -> np.ndarray:
    cov, X, N = texels(mesh)
    size = np.ptp(mesh["verts"], axis=0).max()
    G, W = np.zeros((len(X), 3)), np.full(len(X), 1e-9)
    for c, o, cam in zip(cutouts, evened, cameras(mesh, views, cutouts[0].width)):
        a, b = np.asarray(c).astype(np.float32), np.asarray(o).astype(np.float32)
        q = np.clip(np.log2((R.to_linear(b[..., :3]) + .003) / (R.to_linear(a[..., :3]) + .003)), -MOST, MOST)
        v, w = gather(mesh, X, N, cam, q, a[..., 3] / 255)
        G += v * w[:, None]
        W += w
    g, ok = G / W[:, None], np.flatnonzero(W > 1e-3)
    if len(ok) < 100:
        return tex
    ok = ok[np.random.default_rng(0).choice(len(ok), min(40000, len(ok)), replace=False)]
    key = lambda i: np.ascontiguousarray(np.c_[X[i] / size, N[i] * .12], np.float32)
    tree = cv2.flann.Index(key(ok), dict(algorithm=1, trees=4))
    q = np.flatnonzero(W < SEEN)
    for i in range(0, len(q), 100000):
        part = q[i:i + 100000]
        jj, dd = tree.knnSearch(key(part), 12, params=dict(checks=128))
        k = 1 / (np.sqrt(np.maximum(dd, 0)) + 1e-3) ** 2
        fill = (g[ok][jj] * k[..., None]).sum(1) / k.sum(1, keepdims=True)
        a = np.clip(W[part] / SEEN, 0, 1)[:, None]
        g[part] = g[part] * a + fill * (1 - a)
    T = cov.shape[0]
    full = np.zeros((T, T, 3), np.float32)
    full[cov] = g
    _, lb = cv2.distanceTransformWithLabels((~cov).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    first = np.zeros((lb.max() + 1, 3), np.float32)
    first[lb[cov]] = full[cov]
    full = cv2.resize(np.where(cov[..., None], full, first[lb]), tex.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    return R.to_srgb(R.to_linear(tex) * 2 ** full)


def finish(mesh, tex: np.ndarray, ask_albedo, ask_flat) -> tuple[np.ndarray, dict]:
    """ask_albedo(sheet) and ask_flat(sheet) are the two card calls (both may return None). The new base colour and a record."""
    cut = [render(mesh, tex, c) for c in cameras(mesh)]
    s = sheet(cut)
    albedo = ask_albedo(s)
    if albedo is None:
        return tex, dict(used=False, why="no_model")
    out, m = R.even_set(cut, tidy(albedo, cut), ask_flat(s))
    if out is None:
        return tex, dict(used=False, why="match", match=m["match"])
    return bake(mesh, tex, cut, out), dict(used=True, match=m["match"], match_flat=m["match_flat"], passes=m["passes"])
