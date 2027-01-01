"""Hair metal clearing reach (vgac/hair.py clear_hair_metal): a hair-coloured metal lock further from the found hair
than STRAY_METAL_RING loses its metal when it is no lower than the lowest hair; hair-coloured metal below the hair
(a collar) at the same distance keeps it."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
from PIL import Image

from vgac import face, hair
from vgac.stages import hair_detail as hd

T = 256
N = 40  # quads in the strip
HAIR = np.array([30.0, 0.0, 0.0])  # Lab of the hair group
SKIN = np.array([70.0, 15.0, 20.0])
CLOTH = np.array([50.0, -20.0, -30.0])


def strip(down: bool) -> dict[str, np.ndarray]:
    """N quads in a row (two triangles each), along x at one height, or running down in y when down. Each quad has its
    own cell in the texture; neighbours share vertex positions, so the triangles are joined in 3D."""
    verts, uv, faces = [], [], []
    cols = 8
    for i in range(N):
        a, b = float(i), float(i + 1)
        quad = ([(a, 2.0, 0.0), (b, 2.0, 0.0), (b, 2.1, 0.0), (a, 2.1, 0.0)] if not down else
                [(0.0, 2.0 - b * 0.01, 0.0), (0.1, 2.0 - b * 0.01, 0.0), (0.1, 2.0 - a * 0.01, 0.0), (0.0, 2.0 - a * 0.01, 0.0)])
        cx, cy = (i % cols) / cols, (i // cols) / cols
        cell = [(cx + 0.01, cy + 0.01), (cx + 0.11, cy + 0.01), (cx + 0.11, cy + 0.11), (cx + 0.01, cy + 0.11)]
        k = len(verts)
        verts += quad
        uv += cell
        faces += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    v = np.asarray(verts, dtype=np.float64)
    return {"verts": v, "uv": np.asarray(uv, dtype=np.float64), "faces": np.asarray(faces, dtype=np.int64),
            "vnormals": np.tile([0.0, 0.0, 1.0], (len(v), 1))}


def lab_rgb(lab: np.ndarray) -> np.ndarray:
    """An sRGB colour whose face.to_lab is close to lab (searched on a coarse grid; good enough to land in a group)."""
    from vgac import face

    g = np.linspace(0, 1, 33)
    rgb = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    d = np.linalg.norm(face.to_lab(rgb[None])[0] - lab, axis=1)
    return rgb[np.argmin(d)]


def setup(down: bool, monkeypatch):
    monkeypatch.setattr(hair.face, "find_head", lambda verts: None)  # the head line is not under test
    mesh = strip(down)
    base = np.tile(lab_rgb(HAIR), (T, T, 1))
    met = np.ones((T, T))
    tris = np.zeros(len(mesh["faces"]), dtype=bool)
    tris[:2] = True  # the first quad is the hair found
    return mesh, base, met, tris


def steps_from_hair(mesh, tris) -> np.ndarray:
    nb = hair.triangle_neighbours(mesh["faces"], mesh["verts"])
    out = np.full(len(tris), -1)
    cur = tris.copy()
    out[cur] = 0
    for k in range(1, 4 * N):
        cur = hair.ring(cur, nb, 1)
        out[cur & (out < 0)] = k
    return out


def metal_on(mesh, met, t) -> float:
    m = hair.tri_mask(mesh, np.eye(len(mesh["faces"]), dtype=bool)[t], T)
    return float(met[m].mean())


def test_a_lock_level_with_the_hair_loses_its_metal_beyond_the_old_reach(monkeypatch):
    mesh, base, met, tris = setup(False, monkeypatch)
    d = steps_from_hair(mesh, tris)
    lock = int(np.nonzero(d == hair.STRAY_METAL_RING + 4)[0][0])
    far = int(np.nonzero(d == hair.STRAY_METAL_RING_HIGH + 6)[0][0])
    out, n = hair.clear_hair_metal(mesh, met, base, tris, np.stack([HAIR, SKIN, CLOTH]), 0, 1)
    assert n > 0
    assert metal_on(mesh, out, lock) < 0.1
    assert metal_on(mesh, out, far) > 0.9  # past the wider reach: kept


def test_hair_coloured_metal_below_the_hair_keeps_the_old_reach(monkeypatch):
    mesh, base, met, tris = setup(True, monkeypatch)
    d = steps_from_hair(mesh, tris)
    near = int(np.nonzero(d == hair.STRAY_METAL_RING - 2)[0][0])
    collar = int(np.nonzero(d == hair.STRAY_METAL_RING + 4)[0][0])
    out, _ = hair.clear_hair_metal(mesh, met, base, tris, np.stack([HAIR, SKIN, CLOTH]), 0, 1)
    assert metal_on(mesh, out, near) < 0.1  # within the old reach: cleared as before
    assert metal_on(mesh, out, collar) > 0.9  # lower than the lowest hair: not reached by the wider ring


def test_other_colours_keep_their_metal(monkeypatch):
    mesh, base, met, tris = setup(False, monkeypatch)
    base[:] = lab_rgb(CLOTH)
    out, n = hair.clear_hair_metal(mesh, met, base, tris, np.stack([HAIR, SKIN, CLOTH]), 0, 1)
    assert n == 0 and np.array_equal(out, met)
