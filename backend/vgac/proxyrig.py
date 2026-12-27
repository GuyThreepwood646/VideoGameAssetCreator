"""Rig a dense mesh through a light copy of it (Max detail).

Step 5 runs on a proxy of PROXY_TRIANGLES triangles (blender/proxy.py). The full mesh is then put into the finished
proxy files: `graft` replaces the body's primitives of a rigged GLB with the full mesh, taking each full point's
weights from the closest place on the proxy's surface, and the rest-pose change a pass made to the proxy (palm-down)
with them. Soft motion is solved on the proxy too and `carry_shapes` moves its shape keys onto the full mesh.
Everything else of the proxy file (skeleton, moves, materials, other meshes) stays as it is. numpy and SciPy only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .glb_compress import build_glb, parse_glb

PROXY_ABOVE = 150_000        # a clean-up mesh with more triangles is rigged through a proxy (unlimited platforms only)
PROXY_TRIANGLES = 50_000
HAIR_PREFIX = "VGAC_Hair"    # the library hair the rig adds: never the body
CANDIDATES = 16              # proxy triangles tried for each full point, nearest centres first
CHUNK = 100_000
NUDGE = 0.2                  # a point is matched from this far toward its faces' centres, so split edges stay apart
FAR_SHARE = 0.005            # of the height: the 99th percentile the surface may differ by before the transfer fails
JUMP = 0.25                  # weight difference (sum of absolute values) across an edge that gets smoothed
JUMP_RINGS = 2
JUMP_ROUNDS = 5
MOVED = 1e-5                 # a proxy point that moved less than this (metres) did not move


def triangle_count(path: Path | str) -> int:
    """Triangles of every mesh of a GLB, from its JSON alone."""
    with open(path, "rb") as fh:
        head = fh.read(20)
        document = json.loads(fh.read(int.from_bytes(head[12:16], "little")))
    accessors = document.get("accessors") or []
    total = 0
    for mesh in document.get("meshes") or []:
        for p in mesh.get("primitives") or []:
            index = p.get("indices", (p.get("attributes") or {}).get("POSITION"))
            if index is not None:
                total += accessors[index]["count"] // 3
    return total


def vertex_count(path: Path | str) -> int:
    with open(path, "rb") as fh:
        head = fh.read(20)
        document = json.loads(fh.read(int.from_bytes(head[12:16], "little")))
    return sum(document["accessors"][p["attributes"]["POSITION"]]["count"]
               for m in document.get("meshes") or [] for p in m.get("primitives") or [])


@dataclass
class Body:
    """The body mesh of a GLB (the largest mesh that is not the hair), its primitives as one run of points."""
    document: dict
    binary: bytes
    node: int
    mesh: int
    pos: np.ndarray
    normals: np.ndarray
    uv: np.ndarray
    faces: np.ndarray
    joints: np.ndarray | None
    weights: np.ndarray | None
    slices: list[slice]
    face_slices: list[slice]


def _world(document: dict, node: int) -> np.ndarray:
    nodes = document["nodes"]
    above = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    m = np.eye(4)
    while node is not None:
        n = nodes[node]
        if "matrix" in n:
            local = np.array(n["matrix"], float).reshape(4, 4).T
        else:
            x, y, z, w = n.get("rotation", [0, 0, 0, 1])
            local = np.eye(4)
            local[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            local[:3, :3] = local[:3, :3] * np.array(n.get("scale", [1, 1, 1]), float)
            local[:3, 3] = n.get("translation", [0, 0, 0])
        m = local @ m
        node = above.get(node)
    return m


def read_body(path: Path | str) -> Body:
    from .softbody.glb_shapes import read_accessor

    document, binary = parse_glb(Path(path).read_bytes())
    accessors = document["accessors"]
    nodes = [(i, n) for i, n in enumerate(document.get("nodes", []))
             if "mesh" in n and not str(n.get("name", "")).startswith(HAIR_PREFIX)]
    if not nodes:
        raise ValueError(f"{Path(path).name} has no mesh")
    node, info = max(nodes, key=lambda p: ("skin" in p[1], sum(
        accessors[q["attributes"]["POSITION"]]["count"] for q in document["meshes"][p[1]["mesh"]]["primitives"])))
    skinned = "skin" in info
    matrix = np.eye(4) if skinned else _world(document, node)
    turn = np.linalg.inv(matrix[:3, :3]).T
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("pos", "nor", "uv", "faces", "joints", "weights")}
    slices, face_slices, start, start_face = [], [], 0, 0
    for p in document["meshes"][info["mesh"]]["primitives"]:
        a = p["attributes"]
        pos = read_accessor(document, binary, a["POSITION"]).astype(np.float64)
        n = len(pos)
        parts["pos"].append(pos @ matrix[:3, :3].T + matrix[:3, 3])
        nor = read_accessor(document, binary, a["NORMAL"]).astype(np.float64) if "NORMAL" in a else np.zeros((n, 3))
        parts["nor"].append(_unit(nor @ turn.T))
        parts["uv"].append(read_accessor(document, binary, a["TEXCOORD_0"]).astype(np.float64)
                           if "TEXCOORD_0" in a else np.zeros((n, 2)))
        faces = (read_accessor(document, binary, p["indices"])[:, 0].astype(np.int64)
                 if "indices" in p else np.arange(n)).reshape(-1, 3)
        parts["faces"].append(faces + start)
        if skinned:
            parts["joints"].append(read_accessor(document, binary, a["JOINTS_0"]).astype(np.int64))
            parts["weights"].append(read_accessor(document, binary, a["WEIGHTS_0"]).astype(np.float64))
        slices.append(slice(start, start + n))
        face_slices.append(slice(start_face, start_face + len(faces)))
        start += n
        start_face += len(faces)

    def joined(key: str) -> np.ndarray:
        return np.concatenate(parts[key]) if len(parts[key]) > 1 else parts[key][0]

    return Body(document, binary, node, info["mesh"], joined("pos"), joined("nor"), joined("uv"), joined("faces"),
                joined("joints") if skinned else None, joined("weights") if skinned else None, slices, face_slices)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _closest(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(barycentric (..., 3), distance) of the closest point of each triangle abc to p (Ericson, Real-Time Collision
    Detection 5.1.5), all of one broadcastable shape (..., 3)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2

    def safe(x: np.ndarray) -> np.ndarray:
        return np.where(np.abs(x) > 1e-30, x, 1.0)

    inside = safe(va + vb + vc)
    v, w = vb / inside, vc / inside
    # The regions outside the face, last one written wins, so they are written from the lowest priority up.
    edge = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
    t = (d4 - d3) / safe((d4 - d3) + (d5 - d6))
    v, w = np.where(edge, 1 - t, v), np.where(edge, t, w)
    edge = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    v, w = np.where(edge, 0.0, v), np.where(edge, d2 / safe(d2 - d6), w)
    corner = (d6 >= 0) & (d5 <= d6)
    v, w = np.where(corner, 0.0, v), np.where(corner, 1.0, w)
    edge = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    v, w = np.where(edge, d1 / safe(d1 - d3), v), np.where(edge, 0.0, w)
    corner = (d3 >= 0) & (d4 <= d3)
    v, w = np.where(corner, 1.0, v), np.where(corner, 0.0, w)
    corner = (d1 <= 0) & (d2 <= 0)
    v, w = np.where(corner, 0.0, v), np.where(corner, 0.0, w)
    bary = np.stack([1 - v - w, v, w], axis=-1)
    hit = a * bary[..., :1] + b * bary[..., 1:2] + c * bary[..., 2:]
    return bary, np.linalg.norm(p - hit, axis=-1)


def match(points: np.ndarray, normals: np.ndarray, verts: np.ndarray, faces: np.ndarray,
          height: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(triangle of each point, barycentric weights, distance) on the surface verts/faces. A triangle facing the other
    way counts as further, so a point does not take from the far side of a gap."""
    corners = verts[faces]
    face_normals = _unit(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
    tree = cKDTree(corners.mean(axis=1))
    k = min(CANDIDATES, len(faces))
    tri = np.empty(len(points), np.int64)
    bary = np.empty((len(points), 3))
    dist = np.empty(len(points))
    for start in range(0, len(points), CHUNK):
        part = slice(start, start + CHUNK)
        p = points[part]
        near = tree.query(p, k=k, workers=1)[1].reshape(len(p), k)
        c = corners[near]
        b, d = _closest(p[:, None, :], c[:, :, 0], c[:, :, 1], c[:, :, 2])
        away = np.einsum("nkj,nj->nk", face_normals[near], normals[part]) < 0
        best = (d + away * 0.01 * height).argmin(axis=1)
        row = np.arange(len(p))
        tri[part], bary[part], dist[part] = near[row, best], b[row, best], d[row, best]
    return tri, bary, dist


def nudged(pos: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Each point moved toward the middle of its own faces (NUDGE of the way)."""
    total, count = np.zeros_like(pos), np.zeros(len(pos))
    centres = pos[faces].mean(axis=1)
    for corner in range(3):
        np.add.at(total, faces[:, corner], centres)
        np.add.at(count, faces[:, corner], 1)
    used = count > 0
    out = pos.copy()
    out[used] += NUDGE * (total[used] / count[used, None] - pos[used])
    return out


def _dense(joints: np.ndarray, weights: np.ndarray, rows: np.ndarray, count: int) -> np.ndarray:
    out = np.zeros((len(rows), count), np.float32)
    np.add.at(out, (np.arange(len(rows))[:, None], joints[rows]), weights[rows])
    return out


def _top4(dense: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pick = np.argpartition(-dense, 3, axis=1)[:, :4] if dense.shape[1] > 4 else np.tile(np.arange(dense.shape[1]), (len(dense), 1))
    w = np.take_along_axis(dense, pick, axis=1)
    order = np.argsort(-w, axis=1, kind="stable")
    pick, w = np.take_along_axis(pick, order, axis=1), np.take_along_axis(w, order, axis=1)
    if pick.shape[1] < 4:
        pad = ((0, 0), (0, 4 - pick.shape[1]))
        pick, w = np.pad(pick, pad), np.pad(w, pad)
    total = w.sum(axis=1, keepdims=True)
    w = np.divide(w, total, out=np.zeros_like(w), where=total > 0)
    w[total[:, 0] <= 0, 0] = 1.0
    return np.where(w > 0, pick, 0), w


def _difference(joints: np.ndarray, weights: np.ndarray, a: np.ndarray, b: np.ndarray, count: int) -> np.ndarray:
    """Sum of absolute weight differences between points a and b."""
    out = np.empty(len(a))
    for start in range(0, len(a), CHUNK):
        part = slice(start, start + CHUNK)
        out[part] = np.abs(_dense(joints, weights, a[part], count) - _dense(joints, weights, b[part], count)).sum(axis=1)
    return out


def weld(pos: np.ndarray, joints: np.ndarray, weights: np.ndarray, count: int) -> np.ndarray:
    """One id per point: copies at one place (texture seams) whose weights agree share an id and, in place, one set of
    weights; copies that disagree (an edge split to part two limbs) stay apart."""
    keys = np.ascontiguousarray(np.round(pos, 6).astype(np.float32) + 0.0)
    place = np.unique(keys.view([("p", "V12")])["p"].ravel(), return_inverse=True)[1].ravel()
    ids = np.arange(len(pos))
    left = np.arange(len(pos))
    for _ in range(2):
        if not len(left):
            break
        _, first, back = np.unique(place[left], return_index=True, return_inverse=True)
        lead = left[first][back.ravel()]
        agree = (lead == left) | (_difference(joints, weights, left, lead, count) < JUMP)
        ids[left[agree]] = lead[agree]
        left = left[~agree]
    joints[:], weights[:] = joints[ids], weights[ids]
    return ids


def smooth_jumps(ids: np.ndarray, faces: np.ndarray, joints: np.ndarray, weights: np.ndarray, count: int) -> int:
    """Where the weights jump across an edge (two proxy parts matched side by side), average them over the surface a
    few times, in place. -> points smoothed."""
    f = ids[faces]
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges = edges[edges[:, 0] != edges[:, 1]]
    hot = np.zeros(len(ids), bool)
    jump = _difference(joints, weights, edges[:, 0], edges[:, 1], count) > JUMP
    if not jump.any():
        return 0
    hot[edges[jump].ravel()] = True
    for _ in range(JUMP_RINGS):
        hot[edges[hot[edges].any(axis=1)].ravel()] = True
    near = edges[hot[edges].any(axis=1)]
    used, local = np.unique(near.ravel(), return_inverse=True)
    local = local.reshape(-1, 2)
    field = _dense(joints, weights, used, count)
    moving = hot[used]
    degree = np.zeros(len(used))
    np.add.at(degree, local.ravel(), 1)
    for _ in range(JUMP_ROUNDS):
        total = np.zeros_like(field)
        np.add.at(total, local[:, 0], field[local[:, 1]])
        np.add.at(total, local[:, 1], field[local[:, 0]])
        field[moving] = 0.5 * field[moving] + 0.5 * total[moving] / degree[moving, None]
    j, w = _top4(field[moving])
    joints[used[moving]], weights[used[moving]] = j, w
    joints[:], weights[:] = joints[ids], weights[ids]
    return int(moving.sum())


def _in_pose(final: Body, before: Body) -> tuple[np.ndarray, np.ndarray]:
    """The final proxy's points and normals as they were before the rest pose changed. The two files list the same
    points; where the order differs they are told apart by texture place."""
    if len(before.pos) == len(final.pos) and np.allclose(before.uv, final.uv, atol=1e-5):
        return before.pos, before.normals
    tree = cKDTree(np.c_[before.uv * 1000.0, before.pos])
    near = tree.query(np.c_[final.uv * 1000.0, final.pos])[1]
    return before.pos[near], before.normals[near]


def _turned(n: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Normals n turned by the rotation that takes each a onto its b."""
    axis = np.cross(a, b)
    cos = (a * b).sum(axis=1, keepdims=True)
    k = 1.0 / np.maximum(1.0 + cos, 1e-6)
    return _unit(n * cos + np.cross(axis, n) + axis * (axis * n).sum(axis=1, keepdims=True) * k)


def graft(full_path: Path | str, proxy_path: Path | str, out_path: Path | str, *,
          before_path: Path | str | None = None) -> dict[str, Any]:
    """`proxy_path` (rigged, with its moves) with the body replaced by the mesh of `full_path`, written to out_path.

    before_path: the proxy as it was before a pass moved its rest pose (palm-down); the full mesh, which is still in that
    pose, is matched against it and then moved as the proxy was. ValueError in plain words when the two surfaces are not
    the same model."""
    full, proxy = read_body(full_path), read_body(proxy_path)
    if proxy.joints is None:
        raise ValueError("the proxy rig has no skin weights")
    base, base_normals = (proxy.pos, proxy.normals)
    if before_path is not None and Path(before_path).is_file():
        base, base_normals = _in_pose(proxy, read_body(before_path))
    height = float(np.ptp(full.pos, axis=0).max())
    tri, bary, dist = match(nudged(full.pos, full.faces), full.normals, base, proxy.faces, height)
    far = float(np.percentile(dist, 99))
    if far > FAR_SHARE * height:
        raise ValueError(f"the light copy of the model does not lie on the full one ({far * 1000:.0f} mm apart), "
                         "so the weights could not be moved over. Make it move again.")
    count = len(proxy.document["skins"][proxy.document["nodes"][proxy.node]["skin"]]["joints"])
    n = len(full.pos)
    joints, weights = np.zeros((n, 4), np.int64), np.zeros((n, 4))
    for start in range(0, n, CHUNK):
        part = slice(start, start + CHUNK)
        corner = proxy.faces[tri[part]]                                        # (c, 3)
        field = np.zeros((len(corner), count), np.float32)
        rows = np.arange(len(corner))[:, None, None]
        np.add.at(field, (rows, proxy.joints[corner]), proxy.weights[corner] * bary[part][:, :, None])
        joints[part], weights[part] = _top4(field)
    ids = weld(full.pos, joints, weights, count)
    smoothed = smooth_jumps(ids, full.faces, joints, weights, count)

    def mix(values: np.ndarray) -> np.ndarray:
        return np.einsum("nk,nkj->nj", bary, values[proxy.faces[tri]])

    shift = mix(proxy.pos - base)
    pos, normals = full.pos + shift, full.normals
    moved = np.linalg.norm(shift, axis=1) > MOVED
    if moved.any():
        normals = normals.copy()
        normals[moved] = _turned(normals[moved], _unit(mix(base_normals)[moved]), _unit(mix(proxy.normals)[moved]))
    _write(proxy, full, pos, normals, joints, weights, Path(out_path))
    return {"vertices": n, "triangles": len(full.faces), "proxy_triangles": len(proxy.faces), "smoothed": smoothed,
            "distance_p99": round(far, 6), "moved": int(moved.sum())}


def _write(proxy: Body, full: Body, pos: np.ndarray, normals: np.ndarray, joints: np.ndarray, weights: np.ndarray,
           out_path: Path) -> None:
    document, binary = proxy.document, bytearray(proxy.binary)
    views, accessors = document["bufferViews"], document["accessors"]

    def accessor(values: np.ndarray, component: int, kind: str, target: int, **extra: Any) -> int:
        binary.extend(b"\0" * (-len(binary) % 4))
        data = values.tobytes()
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data), "target": target})
        binary.extend(data)
        accessors.append({"bufferView": len(views) - 1, "componentType": component, "count": len(values), "type": kind,
                          **extra})
        return len(accessors) - 1

    mesh = document["meshes"][proxy.mesh]
    old = mesh["primitives"]
    primitives = []
    for number, (points, faces) in enumerate(zip(full.slices, full.face_slices, strict=True)):
        p = pos[points].astype("<f4")
        primitive = {"mode": 4, "attributes": {
            "POSITION": accessor(p, 5126, "VEC3", 34962, min=p.min(0).tolist(), max=p.max(0).tolist()),
            "NORMAL": accessor(normals[points].astype("<f4"), 5126, "VEC3", 34962),
            "TEXCOORD_0": accessor(full.uv[points].astype("<f4"), 5126, "VEC2", 34962),
            "JOINTS_0": accessor(joints[points].astype("<u2"), 5123, "VEC4", 34962),
            "WEIGHTS_0": accessor(weights[points].astype("<f4"), 5126, "VEC4", 34962)},
            "indices": accessor((full.faces[faces] - points.start).astype("<u4").ravel(), 5125, "SCALAR", 34963)}
        material = old[min(number, len(old) - 1)].get("material")
        if material is not None:
            primitive["material"] = material
        primitives.append(primitive)
    mesh["primitives"] = primitives
    mesh.pop("weights", None)
    binary.extend(b"\0" * (-len(binary) % 4))
    document["buffers"][0]["byteLength"] = len(binary)
    out_path.write_bytes(build_glb(document, bytes(binary)))


# ----------------------------------------------------------------------------- soft motion


class _Key:
    """One shape key of the full mesh, held as its moved points only; sliced, it gives the dense rows add_shapes
    stores."""

    def __init__(self, size: int, index: np.ndarray, values: np.ndarray):
        self.size, self.index, self.values = size, index, values

    def __getitem__(self, points: slice) -> np.ndarray:
        start, stop, _ = points.indices(self.size)
        out = np.zeros((stop - start, 3), np.float32)
        lo, hi = np.searchsorted(self.index, [start, stop])
        out[self.index[lo:hi] - start] = self.values[lo:hi]
        return out


def carry_shapes(full_path: Path | str, soft_proxy_path: Path | str, out_path: Path | str, check: Any = None) -> int:
    """The shape keys (and their strengths over each move) of the soft proxy, put onto the full rigged file.
    -> keys carried."""
    from .softbody import glb_shapes

    check = check or (lambda: None)
    source, source_binary = parse_glb(Path(soft_proxy_path).read_bytes())
    names = [n.removeprefix(glb_shapes.PREFIX) for n in _first_names(source)]
    if not names:
        raise ValueError("the soft copy has no shape keys")
    glb = Path(full_path).read_bytes()
    document, binary = parse_glb(glb)
    full_mesh, proxy_mesh = glb_shapes.skinned_mesh(document, binary), glb_shapes.skinned_mesh(source, source_binary)
    full = read_body(full_path)
    body = full.mesh
    by_part = {(m, p): s for m, p, s in proxy_mesh.slices}
    deltas = np.zeros((len(names), len(proxy_mesh.points), 3), np.float32)
    for (mesh, number), points in by_part.items():
        for k, target in enumerate(source["meshes"][mesh]["primitives"][number].get("targets", [])):
            deltas[k, points] = glb_shapes.read_accessor(source, source_binary, target["POSITION"])
    # Body: matched by place on the proxy's surface; every other mesh is the same in both files.
    proxy_body = [s for (m, _), s in by_part.items() if m == body]
    proxy_faces = np.concatenate([proxy_mesh.faces[(proxy_mesh.faces[:, 0] >= s.start) & (proxy_mesh.faces[:, 0] < s.stop)]
                                  for s in proxy_body])
    moved = np.flatnonzero(deltas.any(axis=(0, 2)))
    body_points = np.concatenate([np.arange(s.start, s.stop) for m, _, s in full_mesh.slices if m == body])
    p = full_mesh.points[body_points]
    normals = full.normals
    # Only the full points near a moving part of the proxy are matched.
    local = np.zeros(len(proxy_mesh.points), bool)
    local[moved] = True
    near_faces = proxy_faces[local[proxy_faces].any(axis=1)]
    if len(near_faces):
        edge = np.linalg.norm(proxy_mesh.points[near_faces] - proxy_mesh.points[np.roll(near_faces, 1, 1)], axis=2)
        reach = float(edge.max())
        near = np.flatnonzero(cKDTree(proxy_mesh.points[moved]).query(p, distance_upper_bound=2 * reach)[0] < np.inf)
    else:
        near = np.zeros(0, np.int64)
    check()
    height = float(np.ptp(full_mesh.points[:, 1]))
    tri, bary, _ = match(p[near], normals[near], proxy_mesh.points, proxy_faces, height)
    keys = []
    for k in range(len(names)):
        check()
        index, values = [], []
        values_here = np.einsum("nc,ncj->nj", bary, deltas[k][proxy_faces[tri]]).astype(np.float32)
        some = values_here.any(axis=1)
        index.append(body_points[near[some]])
        values.append(values_here[some])
        for mesh, number, points in full_mesh.slices:
            if mesh == body:
                continue
            own = deltas[k, by_part[mesh, number]]
            some = np.flatnonzero(own.any(axis=1))
            index.append(some + points.start)
            values.append(own[some])
        index, values = np.concatenate(index), np.concatenate(values)
        order = np.argsort(index, kind="stable")
        keys.append(_Key(len(full_mesh.points), index[order], values[order]))
    clips = []
    for animation in source.get("animations", []):
        for channel in animation["channels"]:
            if channel["target"].get("path") == "weights":
                sampler = animation["samplers"][channel["sampler"]]
                times = glb_shapes.read_accessor(source, source_binary, sampler["input"])[:, 0]
                amounts = glb_shapes.read_accessor(source, source_binary, sampler["output"]).reshape(len(times), -1)
                clips.append((times, amounts.astype(float)))
                break
        else:
            clips.append((np.array([0.0]), np.zeros((1, len(names)))))
    Path(out_path).write_bytes(glb_shapes.add_shapes(glb, names, keys, clips))
    return len(names)


def _first_names(document: dict) -> list[str]:
    for mesh in document.get("meshes", []):
        names = (mesh.get("extras") or {}).get("targetNames")
        if names:
            return list(names)
    return []
