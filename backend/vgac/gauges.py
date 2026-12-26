"""Objective mesh & normal-map diagnostic gauges (P1.4 — reports only, no hard gates).

Two pure-NumPy/trimesh measurements ported from AssetFurnace for diagnosing open VGAC faults:
1. `measure_ribbons`: share of position-welded faces touching an open boundary edge. Catches
   torn "mesh of ribbons" decodes before wasting time on finishing.
2. `measure_facets`: median shading-normal jump across interior (non-seam) edges relative to
   the flat dihedral angle (diagnoses flat-baked normal maps / hard edges, PL-339).

Run standalone:
    python -m vgac.gauges path/to/model.glb [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

# Ribbon / torn-mesh thresholds (percent of faces touching a boundary edge)
RIBBON_GATE_PCT = 10.0
RIBBON_FAIL_PCT = 25.0

# Normal-map faceting thresholds (median shading-jump / dihedral ratio across interior edges)
MIN_DIHEDRAL = float(np.radians(3.0))
MIN_EDGES = 100
FACETED_THRESHOLD = 0.3
INSET = 0.05


def boundary_stats(faces: np.ndarray) -> tuple[float, float]:
    """Return `(pct_boundary_edges, pct_faces_touching_boundary)` on an already-welded face array."""
    if len(faces) == 0:
        raise ValueError("mesh has no faces")
    edges = np.sort(
        np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0),
        axis=1,
    )
    _, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    on_boundary = counts == 1
    per_face = on_boundary[inverse].reshape(3, -1).T
    return (
        float(100.0 * on_boundary.sum() / len(counts)),
        float(100.0 * per_face.any(axis=1).sum() / len(faces)),
    )


def ribbon_verdict(pct_faces: float, gate: float = RIBBON_GATE_PCT) -> str:
    if pct_faces < gate:
        return "pass"
    if pct_faces < RIBBON_FAIL_PCT:
        return "marginal"
    return "fail"


def measure_ribbons(path: Path | str, gate: float = RIBBON_GATE_PCT) -> dict[str, Any]:
    """Weld UV-seam duplicates and measure open-edge / ribbon tearing on the largest mesh in `path`."""
    scene = trimesh.load(str(path), process=False)
    geom = max(scene.geometry.values(), key=lambda g: len(g.faces)) if isinstance(scene, trimesh.Scene) else scene
    mesh = trimesh.Trimesh(vertices=np.asarray(geom.vertices), faces=np.asarray(geom.faces), process=False)
    mesh.merge_vertices()
    pct_edges, pct_faces = boundary_stats(np.asarray(mesh.faces))
    return {
        "faces": int(len(mesh.faces)),
        "pct_boundary_edges": round(pct_edges, 2),
        "pct_faces_touching_boundary": round(pct_faces, 2),
        "verdict": ribbon_verdict(pct_faces, gate=gate),
    }


def _unit(v: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(length > 1e-12, length, 1.0)


def _face_tangents(positions: np.ndarray, faces: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p0, p1, p2 = (positions[faces[:, i]] for i in range(3))
    t0, t1, t2 = (uv[faces[:, i]] for i in range(3))
    e1, e2 = p1 - p0, p2 - p0
    d1, d2 = t1 - t0, t2 - t0
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(det) > 1e-12, 1.0 / np.where(det == 0, 1.0, det), 0.0)[:, None]
    return (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r, (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r


def _tangent_frame(normal: np.ndarray, tangent: np.ndarray, bitangent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = tangent - (tangent * normal).sum(1, keepdims=True) * normal
    degenerate = np.linalg.norm(t, axis=1) < 1e-9
    if degenerate.any():
        helper = np.where(np.abs(normal[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
        t[degenerate] = np.cross(helper[degenerate], normal[degenerate])
    t = _unit(t)
    side = np.sign((np.cross(normal, t) * bitangent).sum(1, keepdims=True))
    return t, np.cross(normal, t) * np.where(side == 0, 1.0, side)


def _shading_normal(tangent: np.ndarray, bitangent: np.ndarray, normal: np.ndarray, mapped: np.ndarray) -> np.ndarray:
    return _unit(tangent * mapped[:, :1] + bitangent * mapped[:, 1:2] + normal * mapped[:, 2:3])


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.arccos(np.clip((a * b).sum(1), -1.0, 1.0))


def _interior_edges(positions: np.ndarray, faces: np.ndarray, uv: np.ndarray) -> np.ndarray:
    _, weld = np.unique(np.round(positions, 6), axis=0, return_inverse=True)
    weld = weld.ravel()
    owner: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for f, tri in enumerate(faces):
        for i in range(3):
            j = (i + 1) % 3
            a, b = int(weld[tri[i]]), int(weld[tri[j]])
            key = (a, b) if a < b else (b, a)
            owner.setdefault(key, []).append((f, i, j) if a < b else (f, j, i))
    edges = []
    for pair in owner.values():
        if len(pair) != 2:
            continue
        (f, i, j), (g, k, m) = pair
        if np.allclose(uv[faces[f, i]], uv[faces[g, k]], atol=1e-5) and np.allclose(uv[faces[f, j]], uv[faces[g, m]], atol=1e-5):
            edges.append((f, g, i, j, k, m))
    return np.array(edges, dtype=np.int64).reshape(-1, 6)


def _edge_jumps(mesh: trimesh.Trimesh, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray] | None:
    mat = getattr(mesh.visual, "material", None)
    img_obj = getattr(mat, "normalTexture", None)
    uv = getattr(mesh.visual, "uv", None)
    if img_obj is None or uv is None or len(uv) != len(mesh.vertices):
        return None
    image = np.asarray(img_obj.convert("RGB"), dtype=np.float64) / 255.0 * 2.0 - 1.0
    positions, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    uv_arr = np.asarray(uv, float)
    normals = _unit(np.asarray(mesh.vertex_normals, float))
    edges = _interior_edges(positions, faces, uv_arr)
    if len(edges) > count:
        edges = edges[rng.choice(len(edges), size=count, replace=False)]
    if not len(edges):
        return np.zeros(0), np.zeros(0)
    tangent, bitangent = _face_tangents(positions, faces, uv_arr)
    flat = _unit(np.cross(positions[faces[:, 1]] - positions[faces[:, 0]], positions[faces[:, 2]] - positions[faces[:, 0]]))
    flat *= np.where((flat * normals[faces].mean(1)).sum(1, keepdims=True) < 0, -1.0, 1.0)
    h, w = image.shape[:2]
    sides = []
    for face_col, a_col, b_col in ((0, 2, 3), (1, 4, 5)):
        f = edges[:, face_col]
        bary = np.zeros((len(edges), 3))
        rows = np.arange(len(edges))
        bary[rows, edges[:, a_col]] += (1.0 - INSET) / 2.0
        bary[rows, edges[:, b_col]] += (1.0 - INSET) / 2.0
        bary[rows, 3 - edges[:, a_col] - edges[:, b_col]] += INSET
        tri = faces[f]
        smooth = _unit((bary[:, :, None] * normals[tri]).sum(1))
        t, b = _tangent_frame(smooth, tangent[f], bitangent[f])
        uv_sample = (bary[:, :, None] * uv_arr[tri]).sum(1)
        x = np.floor((uv_sample[:, 0] % 1.0) * w).astype(int).clip(0, w - 1)
        y = np.floor((1.0 - uv_sample[:, 1] % 1.0) * h).astype(int).clip(0, h - 1)
        sides.append(_shading_normal(t, b, smooth, image[y, x]))
    return _angle(sides[0], sides[1]), _angle(flat[edges[:, 0]], flat[edges[:, 1]])


def facet_score(jumps: np.ndarray, dihedrals: np.ndarray) -> dict[str, Any]:
    keep = dihedrals > MIN_DIHEDRAL
    if int(keep.sum()) < MIN_EDGES:
        return {"edges": int(keep.sum()), "jump_share": None}
    return {"edges": int(keep.sum()), "jump_share": round(float(np.median(jumps[keep] / dihedrals[keep])), 3)}


def measure_facets(path: Path | str, count: int = 20000, seed: int = 0) -> dict[str, Any]:
    """Measure normal-map faceting across interior edges of all normal-mapped meshes in `path`."""
    scene = trimesh.load(str(path), force="scene", process=False)
    rng = np.random.default_rng(seed)
    meshes = [g for g in scene.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    found = [x for g in meshes if (x := _edge_jumps(g, count, rng)) is not None]
    report: dict[str, Any] = {"meshes": len(meshes), "with_normal_map": len(found)}
    if not found:
        return {**report, "edges": 0, "jump_share": None, "verdict": "no normal map"}
    score = facet_score(np.concatenate([x[0] for x in found]), np.concatenate([x[1] for x in found]))
    if score["jump_share"] is None:
        v = "no edges to judge"
    else:
        v = "faceted" if score["jump_share"] >= FACETED_THRESHOLD else "smooth"
    return {**report, **score, "verdict": v}


def inspect_glb(path: Path | str) -> dict[str, Any]:
    """Run all diagnostic gauges on a GLB."""
    p = Path(path)
    return {"model": str(p), "ribbons": measure_ribbons(p), "facets": measure_facets(p)}


def main(argv: list[str] | None = None) -> int:  # pragma: no cover
    p = argparse.ArgumentParser(description="Run diagnostic quality gauges on a GLB.")
    p.add_argument("model", type=Path)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    rep = inspect_glb(args.model)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        r, f = rep["ribbons"], rep["facets"]
        print(f"{args.model.name}: ribbons={r['verdict']} ({r['pct_faces_touching_boundary']}% boundary faces), "
              f"facets={f['verdict']} (jump_share={f['jump_share']})")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
