"""Face-weighted volume-preserving Taubin surface smoothing (P2.5 — Surface Calm).

Ported from AssetFurnace (image-to-3dlab), https://github.com/Bingeljell/image-to-3dlab, Apache-2.0;
changed for VGAC.
Source file: image_to_3dlab/surface_calm.py.

Pixal3D/TRELLIS.2 meshes can carry small front-facing ridges and dents (eyelid shelves,
lip bumps) that the painted picture already shades cleanly. Ten rounds of position-welded
Taubin smoothing (LAMBDA=0.5, MU=-0.53) weighted by how squarely each vertex faces the
front direction calms those bumps while preserving volume and keeping side/back armour
and folds crisp.

Gated to high-poly meshes (>= MIN_FACES = 40,000 triangles) by default: AssetFurnace
measured that smoothing at 20k faces ate fine features (teeth) and only won at ~50k.
Pure NumPy, no Blender required; updates POSITION and NORMAL in place via atomicfile.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from . import atomicfile, winding

LAMBDA = 0.5
MU = -0.53
DEFAULT_ROUNDS = 10
MIN_FACES = 40_000
FACING_FROM = 0.1
FACING_FULL = 0.4


def weld(positions: np.ndarray) -> np.ndarray:
    """Position-welded vertex index so UV-seam duplicates move together and never open."""
    span = float(np.ptp(positions))
    tol = max(span * 1e-6, 1e-9)
    grid = np.round(positions / tol).astype(np.int64)
    return np.unique(grid, axis=0, return_inverse=True)[1].ravel()


def vertex_normals(positions: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted unit vertex normals."""
    normals = np.zeros_like(positions, dtype=np.float64)
    face_n = np.cross(
        positions[faces[:, 1]] - positions[faces[:, 0]],
        positions[faces[:, 2]] - positions[faces[:, 0]],
    )
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_n)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def front_facing_weights(normals: np.ndarray, head_yaw_deg: float = 0.0) -> np.ndarray:
    """0..1 per vertex: how squarely each normal faces the front direction (+Z rotated by head_yaw_deg)."""
    rad = math.radians(float(head_yaw_deg))
    front = np.array([math.sin(rad), 0.0, math.cos(rad)], dtype=np.float64)
    cosine = normals @ front
    return np.clip((cosine - FACING_FROM) / (FACING_FULL - FACING_FROM), 0.0, 1.0)


def taubin(positions: np.ndarray, faces: np.ndarray, weights: np.ndarray, rounds: int = DEFAULT_ROUNDS) -> np.ndarray:
    """Position-welded Taubin smoothing scaled per vertex by `weights` in [0, 1]."""
    if rounds <= 0 or len(positions) == 0 or len(faces) == 0:
        return positions.copy()
    key = weld(positions)
    count = int(key.max()) + 1
    pos = np.zeros((count, 3), dtype=np.float64)
    np.add.at(pos, key, positions)
    pos /= np.bincount(key, minlength=count)[:, None]
    weight = np.zeros((count, 1), dtype=np.float64)
    np.maximum.at(weight, key, np.asarray(weights, dtype=np.float64)[:, None])
    welded = key[faces]
    edges = np.concatenate([welded[:, [0, 1]], welded[:, [1, 2]], welded[:, [2, 0]]], axis=0)
    a, b = edges[:, 0], edges[:, 1]
    degree = np.bincount(np.concatenate([a, b]), minlength=count)[:, None].astype(np.float64)
    for _ in range(rounds):
        for factor in (LAMBDA, MU):
            avg = np.zeros_like(pos)
            np.add.at(avg, a, pos[b])
            np.add.at(avg, b, pos[a])
            avg /= np.maximum(degree, 1.0)
            pos = pos + factor * weight * (avg - pos)
    return pos[key]


def _attribute_slots(doc: dict[str, Any], index: int) -> tuple[int, int, int]:
    acc = doc["accessors"][index]
    bv = doc["bufferViews"][acc["bufferView"]]
    return int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0)), int(bv.get("byteStride", 12)), int(acc["count"])


def _write_vec3(binary: bytearray, slots: tuple[int, int, int], values: np.ndarray) -> None:
    start, stride, count = slots
    for i in range(count):
        struct.pack_into("<3f", binary, start + i * stride, float(values[i, 0]), float(values[i, 1]), float(values[i, 2]))


def calm_glb(source: Path | str, dest: Path | str | None = None, *,
             rounds: int = DEFAULT_ROUNDS, head_yaw_deg: float = 0.0,
             min_faces: int = MIN_FACES, force: bool = False) -> dict[str, Any]:
    """Calm front-facing ridges on a high-poly GLB. Skips meshes under `min_faces` unless `force=True`.
    UVs, indices, materials and textures remain untouched."""
    src_path = Path(source)
    out_path = Path(dest) if dest is not None else src_path
    parsed = winding._split_glb(src_path.read_bytes())
    if parsed is None:
        return {"applied": False, "reason": "not a GLB", "triangles": 0}
    doc, raw_bin = parsed
    meshes = doc.get("meshes") or []
    if not meshes:
        return {"applied": False, "reason": "no meshes", "triangles": 0}

    total_tris = 0
    for mesh in meshes:
        for prim in mesh.get("primitives") or []:
            if prim.get("mode", 4) == 4 and "indices" in prim:
                total_tris += int(doc["accessors"][prim["indices"]]["count"]) // 3
    if not force and total_tris < min_faces:
        return {"applied": False, "reason": f"under {min_faces} triangles ({total_tris})", "triangles": total_tris}

    binary = bytearray(raw_bin)
    changed = False
    for mesh in meshes:
        for prim in mesh.get("primitives") or []:
            if prim.get("mode", 4) != 4 or "indices" not in prim or "POSITION" not in (prim.get("attributes") or {}):
                continue
            attrs = prim["attributes"]
            positions = winding._read_accessor(doc, raw_bin, attrs["POSITION"]).astype(np.float64)
            faces = winding._read_accessor(doc, raw_bin, prim["indices"]).reshape(-1, 3).astype(np.int64)
            if len(faces) == 0:
                continue
            key = weld(positions)
            welded_pos = np.zeros((int(key.max()) + 1, 3), dtype=np.float64)
            welded_pos[key] = positions
            normals = vertex_normals(welded_pos, key[faces])[key]
            weights = front_facing_weights(normals, head_yaw_deg=head_yaw_deg)
            calmed = taubin(positions, faces, weights, rounds=rounds)
            _write_vec3(binary, _attribute_slots(doc, attrs["POSITION"]), calmed)
            pos_acc = doc["accessors"][attrs["POSITION"]]
            pos_acc["min"] = [float(v) for v in calmed.min(axis=0)]
            pos_acc["max"] = [float(v) for v in calmed.max(axis=0)]
            if "NORMAL" in attrs:
                ck = weld(calmed)
                cw = np.zeros((int(ck.max()) + 1, 3), dtype=np.float64)
                cw[ck] = calmed
                new_n = vertex_normals(cw, ck[faces])[ck]
                _write_vec3(binary, _attribute_slots(doc, attrs["NORMAL"]), new_n)
            changed = True

    if not changed:
        return {"applied": False, "reason": "no triangle primitives", "triangles": total_tris}
    atomicfile.write_bytes_atomic(out_path, winding._pack_glb(doc, bytes(binary)))
    return {"applied": True, "rounds": int(rounds), "triangles": total_tris}
