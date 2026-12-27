"""Objective mesh & normal-map diagnostic gauges (P1.4 — reports only, no hard gates).

Ported from AssetFurnace (image-to-3dlab), https://github.com/Bingeljell/image-to-3dlab, Apache-2.0;
changed for VGAC.
Source file: scripts/normal_map_facets.py and scripts/strand_score.py.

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


# Strand detection constants (distances scaled from a 1.85 m figure)
STRAND_REF_HEIGHT = 1.85
STRAND_THIN = 0.015
STRAND_GAP_MIN = 0.001
STRAND_GAP_MAX = 0.040
STRAND_DEDUPE = 0.0003
STRAND_LAYERS = 10

# Outline protrusion constants
OUTLINE_TOLERANCE = 0.02
OUTLINE_MIN_VERTICES = 3


def skin_mask(rgb: np.ndarray) -> np.ndarray:
    """Skin-coloured pixels using a wide YCrCb rule covering light and dark painted skin."""
    r, g, b = (rgb[..., i].astype(np.float64) for i in range(3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = 128.0 + 0.5 * r - 0.4187 * g - 0.0813 * b
    cb = 128.0 - 0.1687 * r - 0.3313 * g + 0.5 * b
    return (cr > 133.0) & (cr < 180.0) & (cb > 77.0) & (cb < 135.0) & (y > 60.0)


def face_area(rgba: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Locate the face mask and box `(x0, y0, x1, y1)` in the top fifth of an RGBA cut-out (no scipy)."""
    import cv2

    alpha = rgba[..., 3] > 128
    rows = np.flatnonzero(alpha.any(axis=1))
    if not len(rows):
        return None
    top, bottom = int(rows[0]), int(rows[-1])
    head_h = max(1, (bottom - top) // 5)
    head = np.zeros_like(alpha)
    head[top : top + head_h] = alpha[top : top + head_h]
    skin = (skin_mask(rgba[..., :3]) & head).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(skin, connectivity=8)
    if n_labels <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    face_u8 = (labels == largest).astype(np.uint8) * 255
    r = max(2, head_h // 40)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    closed = cv2.morphologyEx(face_u8, cv2.MORPH_CLOSE, kernel, iterations=2)
    # Fill interior holes via border-connected background components
    inv = (closed == 0).astype(np.uint8)
    _, bg_lbl = cv2.connectedComponents(inv, connectivity=4)
    border = set(np.unique(np.concatenate([bg_lbl[0, :], bg_lbl[-1, :], bg_lbl[:, 0], bg_lbl[:, -1]]))) - {0}
    filled = np.where(np.isin(bg_lbl, list(border)), False, True)
    ys, xs = np.nonzero(filled)
    if not len(ys):
        return None
    return filled, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _ortho_fit(positions: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit mesh (+Y up, +Z front) orthographically onto an RGBA cutout's alpha bbox.
    Returns `(px, py, depth_from_front, height_units)`."""
    ys, xs = np.nonzero(alpha)
    if not len(ys):
        raise ValueError("cutout image has empty alpha")
    y0, y1 = float(ys.min()), float(ys.max())
    cx_img = 0.5 * (float(xs.min()) + float(xs.max()))
    h_img = max(1.0, y1 - y0)

    py_min, py_max = float(positions[:, 1].min()), float(positions[:, 1].max())
    h_mesh = max(1e-6, py_max - py_min)
    cx_mesh = float(np.median(positions[:, 0]))
    scale = h_img / h_mesh

    px = cx_img + (positions[:, 0] - cx_mesh) * scale
    py = y1 - (positions[:, 1] - py_min) * scale
    depth = float(positions[:, 2].max()) - positions[:, 2]  # 0 at front-most vertex, increases deeper
    return px, py, depth, h_mesh


def _fragments(tri_xy: np.ndarray, tri_depth: np.ndarray, size: tuple[int, int], chunk: int = 4096):
    height, width = size
    out_p, out_z, out_t = [np.zeros(0, np.int64)], [np.zeros(0)], [np.zeros(0, np.int64)]
    for start in range(0, len(tri_xy), chunk):
        xy = tri_xy[start : start + chunk]
        dz = tri_depth[start : start + chunk]
        lo = np.clip(np.floor(xy.min(axis=1) - 0.5), 0, [width - 1, height - 1]).astype(np.int64)
        hi = np.clip(np.ceil(xy.max(axis=1) - 0.5), 0, [width - 1, height - 1]).astype(np.int64)
        extent = hi - lo + 1
        counts = extent[:, 0] * extent[:, 1]
        counts[(xy.max(axis=1) < 0).any(axis=1) | (xy.min(axis=1)[:, 0] > width)
               | (xy.min(axis=1)[:, 1] > height)] = 0
        if counts.sum() == 0:
            continue
        tri = np.repeat(np.arange(len(xy)), counts)
        offset = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        px = lo[tri, 0] + offset % extent[tri, 0]
        py = lo[tri, 1] + offset // extent[tri, 0]
        cx, cy = px + 0.5, py + 0.5
        a, b, c = xy[tri, 0], xy[tri, 1], xy[tri, 2]
        den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        keep = np.abs(den) > 1e-12
        den = np.where(keep, den, 1.0)
        w0 = ((b[:, 1] - c[:, 1]) * (cx - c[:, 0]) + (c[:, 0] - b[:, 0]) * (cy - c[:, 1])) / den
        w1 = ((c[:, 1] - a[:, 1]) * (cx - c[:, 0]) + (a[:, 0] - c[:, 0]) * (cy - c[:, 1])) / den
        w2 = 1.0 - w0 - w1
        inside = keep & (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        tri = tri[inside]
        out_p.append(py[inside] * width + px[inside])
        out_z.append(w0[inside] * dz[tri, 0] + w1[inside] * dz[tri, 1] + w2[inside] * dz[tri, 2])
        out_t.append(tri + start)
    return np.concatenate(out_p), np.concatenate(out_z), np.concatenate(out_t)


def _skin_depth(pix: np.ndarray, z: np.ndarray, n_pix: int, scale: float) -> tuple[np.ndarray, np.ndarray]:
    if not len(pix):
        return np.full(n_pix, np.inf), np.zeros(n_pix, dtype=bool)
    order = np.lexsort((z, pix))
    pix, z = pix[order], z[order]
    keep = np.ones(len(pix), bool)
    keep[1:] = ~((pix[1:] == pix[:-1]) & (z[1:] - z[:-1] < STRAND_DEDUPE * scale))
    pix, z = pix[keep], z[keep]
    first = np.ones(len(pix), bool)
    first[1:] = pix[1:] != pix[:-1]
    start = np.flatnonzero(first)
    rank = np.arange(len(pix)) - np.repeat(start, np.diff(np.r_[start, len(pix)]))
    layers = np.full((n_pix, STRAND_LAYERS), np.inf)
    sel = rank < STRAND_LAYERS
    layers[pix[sel], rank[sel]] = z[sel]
    idx = np.zeros(n_pix, np.int64)
    active = np.isfinite(layers[:, 0])
    rows = np.arange(n_pix)
    for _ in range(STRAND_LAYERS // 2 - 1):
        d0 = layers[rows, np.minimum(idx, STRAND_LAYERS - 1)]
        d1 = layers[rows, np.minimum(idx + 1, STRAND_LAYERS - 1)]
        d2 = layers[rows, np.minimum(idx + 2, STRAND_LAYERS - 1)]
        sheet = (active & (idx + 2 < STRAND_LAYERS) & np.isfinite(d2) & (d1 - d0 < STRAND_THIN * scale)
                 & (d2 - d1 > STRAND_GAP_MIN * scale) & (d2 - d1 < STRAND_GAP_MAX * scale))
        if not sheet.any():
            break
        idx = np.where(sheet, idx + 2, idx)
        active = sheet
    return layers[rows, np.minimum(idx, STRAND_LAYERS - 1)], idx > 0


def _tri_pieces(faces: np.ndarray) -> int:
    if len(faces) == 0:
        return 0
    parent = list(range(len(faces)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    first: dict[int, int] = {}
    for i, corners in enumerate(faces.tolist()):
        for v in corners:
            j = first.setdefault(v, i)
            if j != i:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[ra] = rb
    return len({find(i) for i in range(len(faces))})


def measure_strands(glb_path: Path | str, front_image: Path | str) -> dict[str, Any]:
    """Count thin hair-strand triangles floating in front of the face (P1.4, PL-336 diagnostic)."""
    from PIL import Image

    with Image.open(front_image) as im:
        rgba = np.asarray(im.convert("RGBA"))
    found = face_area(rgba)
    mesh = trimesh.load(str(glb_path), force="mesh", process=False)
    total_faces = int(len(mesh.faces))
    if found is None or total_faces == 0:
        return {"strand_triangles": 0, "pieces": 0, "faces": total_faces, "face_found": False}

    face_mask, box = found
    x0, y0, x1, y1 = box
    positions = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    px, py, depth, h_mesh = _ortho_fit(positions, rgba[..., 3] > 128)
    scale = h_mesh / STRAND_REF_HEIGHT

    # Crop fragment rasterisation to the face bounding box for speed
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    local_xy = np.stack([px - x0, py - y0], axis=1)
    tri_xy = local_xy[faces]
    tri_d = depth[faces]
    in_box = ((tri_xy[:, :, 0].max(axis=1) >= 0) & (tri_xy[:, :, 0].min(axis=1) <= bw)
              & (tri_xy[:, :, 1].max(axis=1) >= 0) & (tri_xy[:, :, 1].min(axis=1) <= bh))
    sub_idx = np.flatnonzero(in_box)
    if not len(sub_idx):
        return {"strand_triangles": 0, "pieces": 0, "faces": total_faces, "face_found": True, "face_box": list(box)}

    pix, z, tri_local = _fragments(tri_xy[sub_idx], tri_d[sub_idx], (bh, bw))
    skin_z, has_sheet = _skin_depth(pix, z, bh * bw, scale)
    face_flat = face_mask[y0:y1, x0:x1].ravel()
    in_front = has_sheet[pix] & face_flat[pix] & (z < skin_z[pix] - 0.002 * scale)
    strand_tris = np.unique(sub_idx[tri_local[in_front]])
    n_pieces = _tri_pieces(faces[strand_tris]) if len(strand_tris) else 0
    return {
        "strand_triangles": int(len(strand_tris)),
        "pieces": int(n_pieces),
        "faces": total_faces,
        "face_found": True,
        "face_box": list(box),
    }


def measure_outline(
    glb_path: Path | str,
    cutout_image: Path | str,
    *,
    view: str = "front",
    tolerance: float = OUTLINE_TOLERANCE,
    min_vertices: int = OUTLINE_MIN_VERTICES,
) -> dict[str, Any]:
    """Find mesh parts protruding past an RGBA cutout's silhouette (P1.4, pure NumPy + cv2)."""
    import cv2
    from PIL import Image

    with Image.open(cutout_image) as im:
        rgba = np.asarray(im.convert("RGBA"))
    alpha = rgba[..., 3] > 127
    if not alpha.any():
        return {"clean": True, "parts": [], "message": "Empty cutout alpha."}

    outside_u8 = (~alpha).astype(np.uint8)
    dist, labels = cv2.distanceTransformWithLabels(outside_u8, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    # Build lookup from foreground pixel label -> (y, x)
    fg_ys, fg_xs = np.nonzero(alpha)
    # In DIST_LABEL_PIXEL, labels[y, x] is 1-indexed over zero-valued pixels in row-major order
    mesh = trimesh.load(str(glb_path), force="mesh", process=False)
    positions = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) == 0:
        return {"clean": True, "parts": [], "message": "Empty mesh."}

    # Rotate mesh if checking back/side views
    pts = positions.copy()
    if view == "back":
        pts[:, 0] = -pts[:, 0]
        pts[:, 2] = -pts[:, 2]
    elif view == "left":
        pts[:, 0], pts[:, 2] = positions[:, 2], -positions[:, 0]
    elif view == "right":
        pts[:, 0], pts[:, 2] = -positions[:, 2], positions[:, 0]

    px, py, _, h_mesh = _ortho_fit(pts, alpha)
    h_img, w_img = alpha.shape
    cx = np.clip(np.floor(px).astype(np.int64), 0, w_img - 1)
    cy = np.clip(np.floor(py).astype(np.int64), 0, h_img - 1)
    off = np.hypot(np.maximum(0.0, np.maximum(-px, px - w_img)), np.maximum(0.0, np.maximum(-py, py - h_img)))
    past_px = dist[cy, cx] + off
    past = past_px > (tolerance * w_img)
    if not past.any():
        return {
            "clean": True,
            "parts": [],
            "message": f"Nothing sticks out past the {view} picture (tolerance {tolerance:.0%}).",
        }

    # Union-Find connected components on protruding vertices
    parent = list(range(len(pts)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    keep_e = past[edges[:, 0]] & past[edges[:, 1]]
    for u, v in edges[keep_e].tolist():
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv

    groups: dict[int, list[int]] = {}
    for idx in np.flatnonzero(past).tolist():
        groups.setdefault(find(idx), []).append(idx)

    y_min = float(pts[:, 1].min())
    fg_count = len(fg_ys)
    parts: list[dict[str, Any]] = []
    for members in groups.values():
        if len(members) < min_vertices:
            continue
        m_arr = np.asarray(members, dtype=np.int64)
        far = int(m_arr[int(np.argmax(past_px[m_arr]))])
        lbl_idx = int(labels[cy[far], cx[far]]) - 1
        if 0 <= lbl_idx < fg_count:
            dx = float(px[far] - (fg_xs[lbl_idx] + 0.5))
            dy = float(py[far] - (fg_ys[lbl_idx] + 0.5))
        else:
            dx, dy = float(px[far] - w_img * 0.5), float(py[far] - h_img * 0.5)
        side = ("below" if dy > 0 else "above") if abs(dy) >= abs(dx) else ("right" if dx > 0 else "left")
        reach = float(past_px[far] / max(1.0, float(fg_ys.max() - fg_ys.min())))
        parts.append({
            "view": view,
            "side": side,
            "reach": round(reach, 4),
            "low": round(float((pts[m_arr, 1].min() - y_min) / h_mesh), 3),
            "high": round(float((pts[m_arr, 1].max() - y_min) / h_mesh), 3),
            "vertices": int(len(members)),
        })

    parts.sort(key=lambda p: -p["reach"])
    msg = (f"{len(parts)} part(s) stick out past the {view} outline (max reach {parts[0]['reach']:.0%} {parts[0]['side']})."
           if parts else f"Nothing sticks out past the {view} picture.")
    return {"clean": len(parts) == 0, "parts": parts, "message": msg}


def inspect_glb(path: Path | str, *, front_image: Path | str | None = None) -> dict[str, Any]:
    """Run all diagnostic gauges on a GLB (plus strands & outline when `front_image` is provided)."""
    p = Path(path)
    out: dict[str, Any] = {"model": str(p), "ribbons": measure_ribbons(p), "facets": measure_facets(p)}
    if front_image is not None and Path(front_image).is_file():
        out["strands"] = measure_strands(p, front_image)
        out["outline"] = measure_outline(p, front_image, view="front")
    return out


def main(argv: list[str] | None = None) -> int:  # pragma: no cover
    p = argparse.ArgumentParser(description="Run diagnostic quality gauges on a GLB.")
    p.add_argument("model", type=Path)
    p.add_argument("--front", type=Path, default=None, help="Optional RGBA front cutout for strand & outline checks")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    rep = inspect_glb(args.model, front_image=args.front)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        r, f = rep["ribbons"], rep["facets"]
        line = (f"{args.model.name}: ribbons={r['verdict']} ({r['pct_faces_touching_boundary']}% boundary faces), "
                f"facets={f['verdict']} (jump_share={f['jump_share']})")
        if "strands" in rep:
            line += f", strands={rep['strands']['strand_triangles']}"
        if "outline" in rep:
            line += f", outline={'clean' if rep['outline']['clean'] else str(len(rep['outline']['parts'])) + ' parts'}"
        print(line)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
