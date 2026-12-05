"""Hair metal clearing reach (vgac/hair.py clear_hair_metal): a hair-coloured metal lock further from the found hair
than STRAY_METAL_RING loses its metal when it is no lower than the lowest hair; hair-coloured metal below the hair
(a collar) at the same distance keeps it. A skipped hair pass clears the metal of the locks next to the hair but leaves
the found hair's own metal (vgac/stages/hair_detail.py matte_skipped)."""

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


class _Ctx:
    def __init__(self, folder: Path):
        self.dir = folder


def _png(arr: np.ndarray, path: Path) -> Path:
    if arr.ndim == 2:
        Image.fromarray((arr * 255).round().astype(np.uint8), "L").save(path)
    else:
        Image.fromarray((arr * 255).round().astype(np.uint8), "RGB").save(path)
    return path


def test_keep_hair_clears_the_lock_and_leaves_the_hair(monkeypatch):
    mesh, base, met, tris = setup(False, monkeypatch)
    d = steps_from_hair(mesh, tris)
    lock = int(np.nonzero(d == hair.STRAY_METAL_RING + 4)[0][0])
    out, n = hair.clear_hair_metal(mesh, met, base, tris, np.stack([HAIR, SKIN, CLOTH]), 0, 1, keep_hair=True)
    assert n > 0
    assert metal_on(mesh, out, lock) < 0.1
    assert metal_on(mesh, out, 0) > 0.9 and metal_on(mesh, out, 1) > 0.9  # the found hair keeps its metal


def test_a_skipped_pass_clears_the_locks_and_keeps_the_hair_metal(tmp_path, monkeypatch):
    mesh, base, met, tris = setup(False, monkeypatch)
    d = steps_from_hair(mesh, tris)
    lock = int(np.nonzero(d == hair.STRAY_METAL_RING + 4)[0][0])
    monkeypatch.setattr(hd.face, "load_mesh", lambda glb: mesh)
    maps = {"roughness": _png(np.full((T, T), 0.3), tmp_path / "r.png"), "metallic": _png(met, tmp_path / "m.png"),
            "base_color": _png(base, tmp_path / "b.png")}
    groups = {"centres": np.stack([HAIR, SKIN, CLOTH]), "hair_i": 0, "skin_i": 1}
    res = asyncio.run(hd.matte_skipped(_Ctx(tmp_path), tmp_path / "prep.glb", maps, tris, groups))
    assert res["record"]["applied"] is True and res["record"]["metal_cleared"] > 0
    out = np.asarray(Image.open(res["files"]["metallic"]).convert("L")) / 255.0
    assert metal_on(mesh, out, lock) < 0.1  # a lock beside the hair
    assert metal_on(mesh, out, 0) > 0.9 and metal_on(mesh, out, 1) > 0.9  # the hair itself keeps its metal


def test_a_skipped_pass_without_colour_groups_leaves_metal(tmp_path, monkeypatch):
    mesh, base, met, tris = setup(False, monkeypatch)
    monkeypatch.setattr(hd.face, "load_mesh", lambda glb: mesh)
    maps = {"roughness": _png(np.full((T, T), 0.3), tmp_path / "r.png"), "metallic": _png(met, tmp_path / "m.png"),
            "base_color": _png(base, tmp_path / "b.png")}
    res = asyncio.run(hd.matte_skipped(_Ctx(tmp_path), tmp_path / "prep.glb", maps, tris))
    assert "metallic" not in res["files"]


def test_front_hair_is_the_fringe_facing_forward_not_the_crown():
    """Of the found hair, only triangles facing forward in front of the head and within the face's width lie in front of
    the face; the crown (facing up), the back and a side lock far out keep their metal on a skipped pass."""
    head = face.Head(centre=np.array([0.0, 1.65, 0.0]), width=0.2, top=1.8, height=1.8)
    quads = {"fringe": ((-0.04, 1.70, 0.09), (0.0, 0.0, 1.0)), "crown": ((0.0, 1.79, 0.0), (0.0, 1.0, 0.0)),
             "back": ((0.0, 1.70, -0.09), (0.0, 0.0, -1.0)), "side": ((0.09, 1.70, 0.05), (0.0, 0.0, 1.0))}
    verts, faces = [], []
    for (cx, cy, cz), nrm in quads.values():
        n = np.asarray(nrm)
        a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(n, a); u /= np.linalg.norm(u); w = np.cross(n, u)
        c = np.array([cx, cy, cz]); k = len(verts)
        verts += [c - 0.01 * u - 0.01 * w, c + 0.01 * u - 0.01 * w, c + 0.01 * u + 0.01 * w, c - 0.01 * u + 0.01 * w]
        faces += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    mesh = {"verts": np.asarray(verts), "faces": np.asarray(faces)}
    front = hair.front_hair(mesh, np.ones(len(faces), dtype=bool), head)
    assert front.tolist() == [True, True, False, False, False, False, False, False]


def test_front_hair_metal_fades_in_from_the_forehead():
    """Hair lying in front of the face above the forehead skin: its metal is low where it meets the skin and rises
    smoothly to its own over FRONT_FADE head widths, with no step between neighbours; the skin is left alone."""
    head = face.Head(centre=np.array([0.0, 1.65, 0.0]), width=0.2, top=1.8, height=1.8)
    verts, uv, faces = [], [], []
    cols, size = 8, 0.005
    for i in range(N):
        y0, y1 = 1.60 + i * size, 1.60 + (i + 1) * size
        cx, cy = (i % cols) / cols, (i // cols) / cols
        k = len(verts)
        verts += [(-0.02, y0, 0.1), (0.02, y0, 0.1), (0.02, y1, 0.1), (-0.02, y1, 0.1)]
        uv += [(cx + 0.01, cy + 0.01), (cx + 0.11, cy + 0.01), (cx + 0.11, cy + 0.11), (cx + 0.01, cy + 0.11)]
        faces += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    v = np.asarray(verts, dtype=np.float64)
    mesh = {"verts": v, "uv": np.asarray(uv, dtype=np.float64), "faces": np.asarray(faces, dtype=np.int64),
            "vnormals": np.tile([0.0, 0.0, 1.0], (len(v), 1))}
    skin_quads = 6
    tris = np.ones(len(faces), dtype=bool)
    tris[: 2 * skin_quads] = False
    out, n = hair.fade_front_metal(mesh, np.ones((T, T)), tris, head)
    assert n > 0
    per = [metal_on(mesh, out, 2 * i) for i in range(N)]
    assert all(m > 0.99 for m in per[:skin_quads])  # the skin keeps its own
    hair_m = per[skin_quads:]
    assert hair_m[0] < 0.3  # where the hair meets the forehead
    reach = int(np.ceil(hair.FRONT_FADE * head.width / size))
    assert all(m > 0.99 for m in hair_m[reach + 1:])  # its own metal further up
    assert all(b >= a - 0.02 for a, b in zip(hair_m, hair_m[1:]))  # rising
    assert max(b - a for a, b in zip(hair_m, hair_m[1:])) < 0.3  # no hard step
