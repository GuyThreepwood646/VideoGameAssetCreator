"""Turn round inverted triangles that exterior cameras see from behind.

Ported from AssetFurnace (image-to-3dlab), https://github.com/Bingeljell/image-to-3dlab, Apache-2.0;
changed for VGAC.
Source file: image_to_3dlab/winding.py.

Decoded and simplified 3D meshes (Pixal3D / TRELLIS.2) can carry a small share of
triangles wound inward, which flattens normal-map relief during baking (PL-329)
and leaves dark chips or back-face holes in picture projection and game engines.

On a closed shell (open-edge share <= OPEN_EDGE_MAX), any front-most triangle
visible from an exterior camera must face toward that camera. This module renders
10 orthographic exterior views using VGAC's Z-buffered rasteriser (`face.rasterise`),
flips any visible triangle whose geometric normal points away from the camera,
splits its three corners so smooth shading cannot average with inverted neighbours,
assigns flat outward normals to the split corners, and writes the repaired GLB
atomically. Pure NumPy, no Blender required.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from . import atomicfile, face

RESOLUTION = 512
OPEN_EDGE_MAX = 0.05  # skip open sheets / cards (>5% boundary edges)

_COMPONENT_DTYPES: dict[int, np.dtype[Any]] = {
    5120: np.dtype("<i1"),
    5121: np.dtype("<u1"),
    5122: np.dtype("<i2"),
    5123: np.dtype("<u2"),
    5125: np.dtype("<u4"),
    5126: np.dtype("<f4"),
}

_TYPE_COUNTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def _exterior_cameras() -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return 10 orthonormal (right, up, view_dir) bases looking at the origin from outside:
    8 horizontal directions at 45-degree yaw steps + top (+Y) and bottom (-Y)."""
    cams: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    for deg in range(0, 360, 45):
        rad = math.radians(deg)
        # view_dir points from mesh toward the camera
        view_dir = np.array([math.sin(rad), 0.0, math.cos(rad)], dtype=np.float64)
        right = np.cross(world_up, view_dir)
        right /= np.linalg.norm(right)
        cams.append((right, world_up, view_dir))
    # Top (+Y) and bottom (-Y)
    cams.append((np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])))
    cams.append((np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])))
    return cams


def open_edge_share(positions: np.ndarray, faces: np.ndarray) -> float:
    """Fraction of position-welded undirected edges used by only one triangle.
    0.0 on a watertight closed mesh; ~0.5-1.0 on an open flat sheet."""
    if len(faces) == 0 or len(positions) == 0:
        return 1.0
    extent = float(np.ptp(positions, axis=0).max())
    tol = max(extent * 1e-5, 1e-6)
    quant = np.round(positions / tol).astype(np.int64)
    _, inverse = np.unique(quant, axis=0, return_inverse=True)
    wf = inverse[faces]
    edges = np.concatenate([wf[:, [0, 1]], wf[:, [1, 2]], wf[:, [2, 0]]], axis=0)
    edges = np.sort(edges, axis=1)
    # Ignore degenerate zero-length edges
    edges = edges[edges[:, 0] != edges[:, 1]]
    if len(edges) == 0:
        return 1.0
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return float((counts == 1).sum()) / float(len(counts))


def facing_away(positions: np.ndarray, faces: np.ndarray, resolution: int = RESOLUTION) -> np.ndarray:
    """Indices of triangles that at least one exterior camera sees front-most while they face away from it."""
    if len(faces) == 0 or len(positions) == 0:
        return np.empty(0, dtype=np.int64)
    pos = np.asarray(positions, dtype=np.float64)
    center = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
    centered = pos - center
    radius = float(np.linalg.norm(centered, axis=1).max())
    if radius < 1e-12:
        return np.empty(0, dtype=np.int64)

    scale = (resolution * 0.45) / radius
    half = resolution * 0.5
    away = np.zeros(len(faces), dtype=bool)

    for right, up, view_dir in _exterior_cameras():
        u = centered @ right * scale + half
        v = -centered @ up * scale + half
        depth = -(centered @ view_dir)  # smaller depth = closer to camera
        pts = np.stack([u, v], axis=1)
        tri_map = face.rasterise(pts, depth, faces, resolution)["tri"]
        seen = np.unique(tri_map[tri_map >= 0])
        if len(seen) == 0:
            continue
        a, b, c = pos[faces[seen, 0]], pos[faces[seen, 1]], pos[faces[seen, 2]]
        normals = np.cross(b - a, c - a)
        away[seen[(normals @ view_dir) < 0.0]] = True

    return np.flatnonzero(away)


def _split_glb(data: bytes) -> tuple[dict[str, Any], bytes] | None:
    if len(data) < 20 or data[:4] != b"glTF":
        return None
    jlen = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + jlen].decode("utf-8"))
    bin_off = 20 + jlen
    if len(data) < bin_off + 8:
        return doc, b""
    blen = struct.unpack_from("<I", data, bin_off)[0]
    return doc, data[bin_off + 8:bin_off + 8 + blen]


def _pack_glb(doc: dict[str, Any], binary: bytes) -> bytes:
    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * json_pad
    bin_pad = (4 - (len(binary) % 4)) % 4
    bin_bytes = binary + (b"\x00" * bin_pad)
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    header = struct.pack("<3I", 0x46546C67, 2, total)
    json_chunk = struct.pack("<2I", len(json_bytes), 0x4E4F534A) + json_bytes
    bin_chunk = struct.pack("<2I", len(bin_bytes), 0x004E4942) + bin_bytes
    return header + json_chunk + bin_chunk


def _read_accessor(doc: dict[str, Any], binary: bytes, index: int) -> np.ndarray:
    acc = doc["accessors"][index]
    bv = doc["bufferViews"][acc["bufferView"]]
    dtype = _COMPONENT_DTYPES[acc["componentType"]]
    ncomp = _TYPE_COUNTS[acc["type"]]
    count = int(acc["count"])
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    elem_bytes = dtype.itemsize * ncomp
    stride = int(bv.get("byteStride", elem_bytes))
    if stride == elem_bytes:
        arr = np.frombuffer(binary, dtype=dtype, count=count * ncomp, offset=offset)
        arr = arr.reshape((count, ncomp)) if ncomp > 1 else arr.reshape((count,))
        return arr.copy()
    raw = np.frombuffer(binary, dtype=np.uint8, count=stride * count, offset=offset).reshape(count, stride)
    arr = np.frombuffer(np.ascontiguousarray(raw[:, :elem_bytes]).tobytes(), dtype=dtype)
    return arr.reshape((count, ncomp)) if ncomp > 1 else arr.reshape((count,))


def _append_buffer(doc: dict[str, Any], chunks: list[bytes], cur_len: int, arr: np.ndarray,
                   target: int | None = None) -> tuple[int, int]:
    """Append contiguous array to BIN chunks (4-byte aligned), adding a bufferView. Returns (bv_index, new_len)."""
    pad = (4 - (cur_len % 4)) % 4
    if pad:
        chunks.append(b"\x00" * pad)
        cur_len += pad
    raw = np.ascontiguousarray(arr).tobytes()
    bv: dict[str, Any] = {"buffer": 0, "byteOffset": cur_len, "byteLength": len(raw)}
    if target is not None:
        bv["target"] = target
    bv_idx = len(doc["bufferViews"])
    doc["bufferViews"].append(bv)
    chunks.append(raw)
    return bv_idx, cur_len + len(raw)


def fix_glb(source: Path | str, dest: Path | str | None = None, *,
            resolution: int = RESOLUTION, max_open_share: float = OPEN_EDGE_MAX) -> dict[str, Any]:
    """Inspect a GLB and flip every visible front-most triangle facing away from exterior cameras.
    If no triangles need flipping (or the mesh is an open sheet), `dest` is not written and `written` is False.
    Returns `{flipped, triangles, open_share, skipped_open, written}`."""
    src_path = Path(source)
    out_path = Path(dest) if dest is not None else src_path
    parsed = _split_glb(src_path.read_bytes())
    if parsed is None:
        return {"flipped": 0, "triangles": 0, "open_share": None, "skipped_open": False, "written": False}
    doc, binary = parsed

    meshes = doc.get("meshes") or []
    if not meshes:
        return {"flipped": 0, "triangles": 0, "open_share": None, "skipped_open": False, "written": False}

    chunks: list[bytes] = [binary]
    cur_len = len(binary)
    total_flipped = 0
    total_tris = 0
    worst_open = 0.0
    skipped_open = False

    for mesh in meshes:
        for prim in mesh.get("primitives") or []:
            mode = prim.get("mode", 4)
            if mode != 4 or "indices" not in prim or "POSITION" not in (prim.get("attributes") or {}):
                continue
            attrs_idx: dict[str, int] = prim["attributes"]
            positions = _read_accessor(doc, binary, attrs_idx["POSITION"]).astype(np.float64)
            faces = _read_accessor(doc, binary, prim["indices"]).reshape(-1, 3).astype(np.int64)
            total_tris += len(faces)
            if len(faces) == 0:
                continue

            o_share = open_edge_share(positions, faces)
            worst_open = max(worst_open, o_share)
            if o_share > max_open_share:
                skipped_open = True
                continue

            flip = facing_away(positions, faces, resolution=resolution)
            if len(flip) == 0:
                continue

            total_flipped += len(flip)
            corners = faces[flip][:, [0, 2, 1]].reshape(-1)
            start = len(positions)
            new_faces = faces.copy()
            new_faces[flip] = np.arange(start, start + len(corners), dtype=np.int64).reshape(-1, 3)

            # Compute outward flat normals for the split corners
            flipped_pos = positions[corners].reshape(-1, 3, 3)
            flat_n = np.cross(flipped_pos[:, 1] - flipped_pos[:, 0], flipped_pos[:, 2] - flipped_pos[:, 0])
            flat_n /= np.maximum(np.linalg.norm(flat_n, axis=1, keepdims=True), 1e-20)

            for attr_name, acc_idx in list(attrs_idx.items()):
                orig = _read_accessor(doc, binary, acc_idx)
                appended = orig[corners].copy()
                if attr_name == "NORMAL":
                    appended = np.repeat(flat_n, 3, axis=0).astype(orig.dtype)
                elif attr_name == "TANGENT" and appended.ndim == 2 and appended.shape[1] == 4:
                    appended[:, 3] = -appended[:, 3]
                merged = np.concatenate([orig, appended], axis=0)
                bv_idx, cur_len = _append_buffer(doc, chunks, cur_len, merged, target=34962)
                new_acc = dict(doc["accessors"][acc_idx])
                new_acc["bufferView"] = bv_idx
                new_acc["byteOffset"] = 0
                new_acc["count"] = int(len(merged))
                if attr_name == "POSITION":
                    new_acc["min"] = [float(v) for v in merged.min(axis=0)]
                    new_acc["max"] = [float(v) for v in merged.max(axis=0)]
                new_acc_idx = len(doc["accessors"])
                doc["accessors"].append(new_acc)
                attrs_idx[attr_name] = new_acc_idx

            # Write updated indices (upgrade to uint32 if vertex count exceeds uint16)
            new_vcount = start + len(corners)
            idx_acc = dict(doc["accessors"][prim["indices"]])
            if new_vcount > 65535 or idx_acc["componentType"] == 5125:
                idx_dtype = np.dtype("<u4")
                idx_acc["componentType"] = 5125
            else:
                idx_dtype = np.dtype("<u2")
                idx_acc["componentType"] = 5123
            flat_idx = new_faces.reshape(-1).astype(idx_dtype)
            bv_idx, cur_len = _append_buffer(doc, chunks, cur_len, flat_idx, target=34963)
            idx_acc["bufferView"] = bv_idx
            idx_acc["byteOffset"] = 0
            idx_acc["count"] = int(len(flat_idx))
            idx_acc.pop("min", None)
            idx_acc.pop("max", None)
            new_idx_acc = len(doc["accessors"])
            doc["accessors"].append(idx_acc)
            prim["indices"] = new_idx_acc

    if total_flipped == 0:
        return {
            "flipped": 0,
            "triangles": int(total_tris),
            "open_share": round(worst_open, 4),
            "skipped_open": skipped_open,
            "written": False,
        }

    final_bin = b"".join(chunks)
    if doc.get("buffers"):
        doc["buffers"][0]["byteLength"] = len(final_bin)
    atomicfile.write_bytes_atomic(out_path, _pack_glb(doc, final_bin))
    return {
        "flipped": int(total_flipped),
        "triangles": int(total_tris),
        "open_share": round(worst_open, 4),
        "skipped_open": skipped_open,
        "written": True,
    }
