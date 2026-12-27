# Ported from AssetFurnace (image-to-3dlab), https://github.com/Bingeljell/image-to-3dlab, Apache-2.0; changed for VGAC.
"""Add animated shape keys (stored bends of the mesh) to a rigged, animated GLB.

A shape key moves some of the mesh's points by a stored amount, times a strength that changes
over the clip. glTF applies them before the skeleton, so the bones, weights and moves already
in the file stay exactly as they are. `solver.py` works out the bends; this file only
reads and writes GLBs.

Two rules every key here follows, because programs disagree outside them:

* Strengths stay within 0..1. Blender (and Unity, by default) cuts anything else off, so a bend
  that goes both ways is stored as a push and a pull.
* The keys are the same for every clip of a character, only the strengths differ, so clips can
  share one mesh in a game.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..glb_compress import build_glb, parse_glb

PREFIX = "soft_"
_TYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
FLOAT, U16, U32 = 5126, 5123, 5125


def read_accessor(document: dict, binary: bytes, index: int) -> np.ndarray:
    """An accessor's values as (count, width): strides, sparse data and 0..1 integers handled."""
    accessor = document["accessors"][index]
    width, dtype = _WIDTH[accessor["type"]], np.dtype(_TYPES[accessor["componentType"]])

    def rows(view_index: int, offset: int, count: int, across: int, kind: np.dtype) -> np.ndarray:
        view = document["bufferViews"][view_index]
        return np.ndarray((count, across), kind, binary, view.get("byteOffset", 0) + offset,
                          (view.get("byteStride") or across * kind.itemsize, kind.itemsize))

    if "bufferView" in accessor:
        out = rows(accessor["bufferView"], accessor.get("byteOffset", 0), accessor["count"], width, dtype).copy()
    else:
        out = np.zeros((accessor["count"], width), dtype)
    if sparse := accessor.get("sparse"):
        where, values = sparse["indices"], sparse["values"]
        at = rows(where["bufferView"], where.get("byteOffset", 0), sparse["count"], 1,
                  np.dtype(_TYPES[where["componentType"]]))[:, 0]
        out[at] = rows(values["bufferView"], values.get("byteOffset", 0), sparse["count"], width, dtype)
    if accessor.get("normalized"):
        return np.maximum(out.astype(float) / np.iinfo(dtype).max, -1.0)
    return out


@dataclass
class Skinned:
    """Every skinned primitive of a GLB as one run of points, in file order."""
    points: np.ndarray           # (n, 3), as stored: the rest pose
    faces: np.ndarray            # (f, 3), into `points`
    joints: np.ndarray           # (n, k), into the skin's joint list
    weights: np.ndarray          # (n, k), rows sum to 1
    skin: int
    slices: list[tuple[int, int, slice]] = field(default_factory=list)  # mesh, primitive, its points


def skinned_mesh(document: dict, binary: bytes) -> Skinned:
    """The character's mesh. ValueError if it has none, or parts on different skeletons."""
    pairs = sorted({(n["mesh"], n["skin"]) for n in document.get("nodes", []) if "mesh" in n and "skin" in n})
    if not pairs:
        raise ValueError("this model has no skeleton: rig it first")
    if len({skin for _, skin in pairs}) > 1:
        raise ValueError("this model's parts hang on different skeletons, which soft motion can't handle")
    parts, slices, start = [], [], 0
    for mesh, _ in pairs:
        for number, primitive in enumerate(document["meshes"][mesh]["primitives"]):
            if primitive.get("mode", 4) != 4 or "KHR_draco_mesh_compression" in primitive.get("extensions", {}):
                raise ValueError("this model is stored compressed: use the file it was made from")
            attributes = primitive["attributes"]
            points = read_accessor(document, binary, attributes["POSITION"]).astype(float)
            sets = sorted(int(k[7:]) for k in attributes if k.startswith("JOINTS_"))
            joints = np.hstack([read_accessor(document, binary, attributes[f"JOINTS_{n}"]) for n in sets]).astype(int)
            weights = np.hstack([read_accessor(document, binary, attributes[f"WEIGHTS_{n}"]) for n in sets]).astype(float)
            total = weights.sum(1, keepdims=True)
            weights = np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)
            faces = (read_accessor(document, binary, primitive["indices"])[:, 0].astype(int)
                     if "indices" in primitive else np.arange(len(points))).reshape(-1, 3)
            parts.append((points, faces + start, joints, weights))
            slices.append((mesh, number, slice(start, start + len(points))))
            start += len(points)
    most = max(p[2].shape[1] for p in parts)

    def pad(a: np.ndarray) -> np.ndarray:
        return np.pad(a, ((0, 0), (0, most - a.shape[1])))

    return Skinned(np.vstack([p[0] for p in parts]), np.vstack([p[1] for p in parts]),
                   np.vstack([pad(p[2]) for p in parts]), np.vstack([pad(p[3]) for p in parts]),
                   pairs[0][1], slices)


def shape_names(document: dict) -> list[str]:
    """Names of the shape keys in the file ("" where a key has none)."""
    names: list[str] = []
    for mesh in document.get("meshes", []):
        count = max((len(p.get("targets", [])) for p in mesh.get("primitives", [])), default=0)
        listed = (mesh.get("extras") or {}).get("targetNames", [])
        names += [listed[i] if i < len(listed) else "" for i in range(count)]
    return names


def push_and_pull(shapes: np.ndarray, strengths: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Signed bends and strengths as pairs that only ever need 0..1: bend 1 out, bend 1 back, ..."""
    both = np.stack([shapes, -shapes], axis=1).reshape(-1, *shapes.shape[1:])
    return both, [np.stack([np.clip(s, 0, None), np.clip(-s, 0, None)], axis=2).reshape(len(s), -1) for s in strengths]


def add_shapes(glb: bytes, names: list[str], shapes: np.ndarray,
               clips: list[tuple[np.ndarray, np.ndarray]]) -> bytes:
    """`glb` with shape keys that play along with its moves.

    names: one per key; `soft_` is put in front. shapes: (keys, points, 3), or a list of keys each sliceable to its
    rows (proxyrig's sparse keys, which keep a dense mesh small in memory); points as in
    `skinned_mesh`. clips: one (times, strengths (frames, keys)) per animation in the file.
    No keys: the same bytes back.
    """
    if not names:
        return glb
    document, binary = parse_glb(glb)
    mesh = skinned_mesh(document, binary)
    if shape_names(document):
        raise ValueError("this file already has shape keys: start from the move without soft motion")
    dense = isinstance(shapes, np.ndarray)
    if (shapes.shape != (len(names), len(mesh.points), 3)) if dense else len(shapes) != len(names):
        raise ValueError(f"expected {len(names)} bends of {len(mesh.points)} points, got {shapes.shape}")
    animations = document.get("animations", [])
    if len(clips) != len(animations):
        raise ValueError(f"the file has {len(animations)} moves but {len(clips)} sets of strengths came")
    for times, strengths in clips:
        if strengths.shape != (len(times), len(names)):
            raise ValueError("each move needs one strength per key per frame")
        if not np.isfinite(strengths).all() or strengths.min() < 0 or strengths.max() > 1:
            raise ValueError("shape key strengths must stay within 0..1")
    if not all(np.isfinite(shapes if dense else s.values).all() for s in ([None] if dense else shapes)):
        raise ValueError("a bend has points that are not numbers")

    out, views, accessors = bytearray(binary), document["bufferViews"], document["accessors"]

    def view(data: bytes) -> int:
        out.extend(b"\0" * (-len(out) % 4))
        views.append({"buffer": 0, "byteOffset": len(out), "byteLength": len(data)})
        out.extend(data)
        return len(views) - 1

    def accessor(entry: dict[str, Any]) -> int:
        accessors.append(entry)
        return len(accessors) - 1

    def bend(offsets: np.ndarray) -> int:
        offsets = offsets.astype("<f4")
        entry = {"componentType": FLOAT, "count": len(offsets), "type": "VEC3",
                 "min": offsets.min(0).tolist(), "max": offsets.max(0).tolist()}
        moved = np.flatnonzero(offsets.any(axis=1))
        if len(moved):  # only the points that move are stored
            wide = len(offsets) > 65535
            entry["sparse"] = {
                "count": len(moved),
                "indices": {"bufferView": view(moved.astype("<u4" if wide else "<u2").tobytes()),
                            "componentType": U32 if wide else U16},
                "values": {"bufferView": view(offsets[moved].tobytes())}}
        return accessor(entry)

    labels = [PREFIX + n for n in names]
    for index, number, points in mesh.slices:
        owner = document["meshes"][index]
        owner["primitives"][number]["targets"] = [{"POSITION": bend(s[points])} for s in shapes]
        owner["weights"] = [0.0] * len(names)
        owner["extras"] = {**(owner.get("extras") or {}), "targetNames": labels}
    meshes = {index for index, _, _ in mesh.slices}
    nodes = [i for i, n in enumerate(document["nodes"]) if n.get("mesh") in meshes and "skin" in n]
    for animation, (times, strengths) in zip(animations, clips, strict=True):
        times = np.asarray(times, "<f4")
        when = accessor({"bufferView": view(times.tobytes()), "componentType": FLOAT, "count": len(times),
                         "type": "SCALAR", "min": [float(times[0])], "max": [float(times[-1])]})
        amount = accessor({"bufferView": view(strengths.astype("<f4").tobytes()), "componentType": FLOAT,
                           "count": strengths.size, "type": "SCALAR"})
        animation["samplers"].append({"input": when, "output": amount, "interpolation": "LINEAR"})
        sampler = len(animation["samplers"]) - 1
        animation["channels"] += [{"sampler": sampler, "target": {"node": n, "path": "weights"}} for n in nodes]
    out.extend(b"\0" * (-len(out) % 4))
    document["buffers"][0]["byteLength"] = len(out)
    return build_glb(document, bytes(out))
