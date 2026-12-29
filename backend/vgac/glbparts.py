"""The parts of a GLB (each mesh primitive placed by its node), read as one model for measuring, and written back part by
part so that a change to one part leaves every other byte of the file as it was.

read() parses the file; parts() lists the primitives with their vertices in the scene (node transforms applied), their
own vertex order, triangles and UVs (v flipped, as trimesh loads them, so face.uv_pixels lays them out the same way);
model() joins them into one mesh with one picture (each material's base colour side by side, the UVs moved into their
own slot), the shape face.render_view and the face finding take. set_part() puts new positions and normals for one part
into the file's data in place (same length, the other parts' bytes untouched); write() saves it.
"""
from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
_DTYPES = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read(path: Path | str) -> dict[str, Any]:
    """{json, bin (bytearray), path}."""
    b = Path(path).read_bytes()
    if struct.unpack_from("<I", b, 0)[0] != GLB_MAGIC:
        raise ValueError("not a GLB file")
    n = struct.unpack_from("<I", b, 12)[0]
    j = json.loads(b[20:20 + n])
    off = 20 + n
    bn = struct.unpack_from("<I", b, off)[0] if off < len(b) else 0
    return {"json": j, "bin": bytearray(b[off + 8: off + 8 + bn]), "path": Path(path)}


def write(doc: dict[str, Any], path: Path | str) -> None:
    js = json.dumps(doc["json"], separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    bin_ = bytes(doc["bin"]) + b"\0" * ((-len(doc["bin"])) % 4)
    total = 12 + 8 + len(js) + 8 + len(bin_)
    Path(path).write_bytes(struct.pack("<III", GLB_MAGIC, 2, total) + struct.pack("<II", len(js), CHUNK_JSON) + js
                           + struct.pack("<II", len(bin_), CHUNK_BIN) + bin_)


def _accessor(doc: dict[str, Any], i: int) -> tuple[np.ndarray, int, int]:
    """(array (count, width), byte start in the binary chunk, byte stride) of accessor i."""
    a = doc["json"]["accessors"][i]
    v = doc["json"]["bufferViews"][a["bufferView"]]
    dt = np.dtype(_DTYPES[a["componentType"]])
    w = _WIDTH[a["type"]]
    start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = v.get("byteStride") or dt.itemsize * w
    raw = np.frombuffer(bytes(doc["bin"]), dtype=np.uint8, count=stride * (a["count"] - 1) + dt.itemsize * w, offset=start) \
        if a["count"] else np.zeros(0, np.uint8)
    rows = np.lib.stride_tricks.as_strided(raw, shape=(a["count"], dt.itemsize * w), strides=(stride, 1)) if a["count"] else raw.reshape(0, dt.itemsize * w)
    return np.ascontiguousarray(rows).view(dt).reshape(a["count"], w).copy(), start, stride


def _node_matrix(nd: dict[str, Any]) -> np.ndarray:
    if "matrix" in nd:
        return np.asarray(nd["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4)
    x, y, z, w = nd.get("rotation", [0.0, 0.0, 0.0, 1.0])
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m[:3, :3] = r * np.asarray(nd.get("scale", [1.0, 1.0, 1.0]))[None, :]
    m[:3, 3] = nd.get("translation", [0.0, 0.0, 0.0])
    return m


def parts(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Every triangle primitive with POSITION and TEXCOORD_0, in scene order: {mesh, prim, material, matrix (4,4), local
    (n,3) as stored, verts (n,3) in the scene, faces (m,3), uv (n,2), position (accessor), normal (accessor or None)}."""
    j = doc["json"]
    out: list[dict[str, Any]] = []
    nodes = j.get("nodes", [])
    scene = j.get("scenes", [{"nodes": list(range(len(nodes)))}])[j.get("scene", 0)]

    def visit(ni: int, parent: np.ndarray) -> None:
        nd = nodes[ni]
        m = parent @ _node_matrix(nd)
        if "mesh" in nd:
            for pi, p in enumerate(j["meshes"][nd["mesh"]]["primitives"]):
                at = p.get("attributes", {})
                if p.get("mode", 4) != 4 or "POSITION" not in at or "TEXCOORD_0" not in at:
                    continue
                local = _accessor(doc, at["POSITION"])[0].astype(np.float64)
                uv = _accessor(doc, at["TEXCOORD_0"])[0].astype(np.float64)
                faces = (_accessor(doc, p["indices"])[0].reshape(-1, 3).astype(np.int64) if "indices" in p
                         else np.arange(len(local), dtype=np.int64).reshape(-1, 3))
                verts = local @ m[:3, :3].T + m[:3, 3]
                out.append({"mesh": nd["mesh"], "prim": pi, "material": p.get("material"), "matrix": m, "local": local,
                            "verts": verts, "faces": faces, "uv": np.stack([uv[:, 0], 1.0 - uv[:, 1]], axis=1),
                            "position": at["POSITION"], "normal": at.get("NORMAL")})
        for c in nd.get("children", []):
            visit(c, m)

    for ni in scene.get("nodes", []):
        visit(ni, np.eye(4))
    return out


def base_colour(doc: dict[str, Any], material: int | None) -> np.ndarray | None:
    """The base colour picture of a material (0..1 RGB), or None when it has none."""
    if material is None:
        return None
    j = doc["json"]
    info = (j["materials"][material].get("pbrMetallicRoughness") or {}).get("baseColorTexture")
    if info is None:
        return None
    src = j["textures"][info["index"]].get("source")
    im = j["images"][src]
    if "bufferView" not in im:
        return None
    v = j["bufferViews"][im["bufferView"]]
    data = bytes(doc["bin"][v.get("byteOffset", 0): v.get("byteOffset", 0) + v["byteLength"]])
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.float64) / 255.0


def model(doc: dict[str, Any], ps: list[dict[str, Any]], pictures: dict[int, np.ndarray] | None = None) -> dict[str, Any]:
    """The parts as one mesh and one picture: {mesh {verts, faces, uv, vnormals}, picture (T, T*slots, 3), tri_part
    (m,) the part each triangle comes from, tri_offset (parts,) its first triangle, vert_offset (parts,)}. pictures:
    a base colour per material that replaces the embedded one. A part without a picture gets its material's colour."""
    from . import face  # noqa: PLC0415

    pictures = pictures or {}
    mats = sorted({p["material"] for p in ps}, key=lambda m: (m is None, m if m is not None else 0))
    pics: dict[Any, np.ndarray] = {}
    for m in mats:
        pic = pictures.get(m) if m is not None else None
        pics[m] = pic if pic is not None else base_colour(doc, m)
    size = max([p.shape[0] for p in pics.values() if p is not None] or [64])
    slots = []
    for m in mats:
        pic = pics[m]
        if pic is None:
            f = ((doc["json"]["materials"][m].get("pbrMetallicRoughness") or {}).get("baseColorFactor") if m is not None else None) or [0.8, 0.8, 0.8, 1]
            pic = np.ones((size, size, 3)) * np.asarray(f[:3], dtype=np.float64)
        elif pic.shape[0] != size or pic.shape[1] != size:
            pic = np.asarray(Image.fromarray((np.clip(pic, 0, 1) * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR), dtype=np.float64) / 255.0
        slots.append(pic)
    slot_of = {m: i for i, m in enumerate(mats)}
    verts, faces, uv, tri_part, toff, voff = [], [], [], [], [], []
    n = 0
    t = 0
    for i, p in enumerate(ps):
        verts.append(p["verts"])
        faces.append(p["faces"] + n)
        s = slot_of[p["material"]]
        uv.append(np.stack([np.clip(p["uv"][:, 0], 0, 1) + s, p["uv"][:, 1]], axis=1) if len(mats) > 1 else p["uv"])
        tri_part.append(np.full(len(p["faces"]), i))
        toff.append(t)
        voff.append(n)
        n += len(p["verts"])
        t += len(p["faces"])
    v = np.vstack(verts)
    f = np.vstack(faces)
    mesh = {"verts": v, "faces": f, "uv": np.vstack(uv), "vnormals": face.smooth_normals(v, f)}
    return {"mesh": mesh, "picture": np.concatenate(slots, axis=1) if len(slots) > 1 else slots[0],
            "tri_part": np.concatenate(tri_part), "tri_offset": np.asarray(toff), "vert_offset": np.asarray(voff)}


def whole_model(glb: Path | str, mesh: dict[str, Any], tex: np.ndarray,
                eye_base: Path | str | None) -> tuple[dict[str, Any], np.ndarray]:
    """What a finished model is drawn from for looks, (mesh, picture): `mesh` and `tex` (the body alone when the eyes
    have their own material) joined with the eyes' part and their picture, so a render shows no open sockets. Without
    the eyes' picture or part, `mesh` and `tex` as given. The picture keeps the type of `tex` (uint8 or 0..1). For
    renders only: texel and UV work stays on the body."""
    from . import face  # noqa: PLC0415

    if eye_base is None or not Path(eye_base).is_file():
        return mesh, tex
    doc = read(glb)
    ps = parts(doc)
    name = lambda m: None if m is None else doc["json"]["materials"][m].get("name")
    eyes = {p["material"] for p in ps if face.is_eyes_material(name(p["material"]))}
    body = [p["material"] for p in ps if p["material"] not in eyes]
    if not eyes or not body:
        return mesh, tex
    top = 255.0 if tex.dtype == np.uint8 else 1.0
    pictures = {m: face.read_rgb(eye_base) for m in eyes}
    pictures[body[0]] = tex.astype(np.float64) / top
    whole = model(doc, ps, pictures)
    picture = whole["picture"] * top
    return whole["mesh"], np.clip(picture + .5, 0, 255).astype(np.uint8) if tex.dtype == np.uint8 else picture


def set_part(doc: dict[str, Any], part: dict[str, Any], local: np.ndarray, normals: np.ndarray | None = None) -> None:
    """Write new stored positions (and normals) for one part into the binary data in place, and the position bounds."""
    for acc, arr in ((part["position"], local), (part["normal"], normals)):
        if acc is None or arr is None:
            continue
        a = doc["json"]["accessors"][acc]
        old, start, stride = _accessor(doc, acc)
        data = np.asarray(arr, dtype=old.dtype).reshape(old.shape)
        row = data.dtype.itemsize * data.shape[1]
        for r in np.nonzero(np.any(data != old, axis=1))[0]:
            doc["bin"][start + r * stride: start + r * stride + row] = data[r].tobytes()
        if acc == part["position"]:
            a["min"] = data.min(axis=0).astype(float).tolist()
            a["max"] = data.max(axis=0).astype(float).tolist()
