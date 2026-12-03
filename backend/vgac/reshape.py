"""Save the Touch up shape brushes (Push, Pull, Smooth, Flatten, Remove part) as a new clean-up version.

The browser sends, per mesh part, the positions the brushes moved and the points of the loose pieces it removed. This
module matches each part to a primitive of the version's GLB (same point count and same starting positions), writes the
new positions, recomputes the normals round what moved, drops removed pieces, and keeps every other byte of the model:
the texture layout, the pictures and the material are untouched, so the maps stay lined up.

Points at one position (seams of the texture layout, hard edges) are moved together, so a brush never opens a crack.

The new version is marked `reshaped`, not `painted`: its geometry is new, so a rig of the old geometry must not be
reused (rig.retexture) and Adjust and Refine are refused, since they would rebuild from the 3D model and lose the edit.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from . import atomicfile, library, paintsave, quality
from .db import Version

INPUT = "reshape_input.json"  # what the panel sent, held in the version folder until the job has read it
OUTLINE = "reshape_outline.json"
MAX_POINTS = 2_000_000
MAX_COORD = 10_000.0
# Positions the panel read from the model must equal the file's to this (float32 round trip).
MATCH_TOL = 1e-5
# Vertices closer than this are one point of the surface (the exporter repeats them at seams with the same numbers).
WELD_DECIMALS = 6
# Normals at one point that agree this much are one smooth group; sharper edges keep normals of their own.
SMOOTH_DOT = 0.999
# Metrics of one run, or of the old geometry, that the new version must not carry over.
_NOT_CARRIED = ("painted", "painted_of", "geometry_of", "polished", "shaped", "shape_of", "shape_log", "elapsed_seconds",
                "checks", "checks_passed", "checks_failed", "gate_ok", "refit_of", "mesh_measures",
                "tint")
_NOT_CARRIED_PREFIX = ("paint_", "polish_")
_DROPPED_FILES = ("shape_rig",)  # weights of the old geometry
_FLOAT = 5126
_COMPONENT = {5120: "i1", 5121: "u1", 5122: "i2", 5123: "u2", 5125: "u4", _FLOAT: "f4"}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class _Glb:
    """A binary glTF held as its JSON and its binary chunk. Edited accessors get buffer views of their own."""

    def __init__(self, path: Path) -> None:
        data = Path(path).read_bytes()
        if data[:4] != b"glTF":
            raise ValueError("the model is not a GLB file")
        jlen = struct.unpack_from("<I", data, 12)[0]
        self.json = json.loads(data[20:20 + jlen])
        off = 20 + jlen
        blen = struct.unpack_from("<I", data, off)[0]
        self.bin = data[off + 8: off + 8 + blen]
        self.new: dict[int, bytes] = {}  # accessor index -> its new, tightly packed bytes

    def read(self, i: int) -> np.ndarray:
        """Accessor `i` as an (count, width) array."""
        acc = self.json["accessors"][i]
        if "sparse" in acc or "bufferView" not in acc:
            raise ValueError("the model stores its points in a way the shape brushes cannot edit")
        view = self.json["bufferViews"][acc["bufferView"]]
        dtype = np.dtype("<" + _COMPONENT[acc["componentType"]])
        width = _WIDTH[acc["type"]]
        count = acc["count"]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        packed = dtype.itemsize * width
        stride = view.get("byteStride") or packed
        raw = np.frombuffer(self.bin, np.uint8, count=(count - 1) * stride + packed if count else 0, offset=start)
        if stride != packed:
            raw = np.concatenate([raw[k * stride:k * stride + packed] for k in range(count)])
        return np.frombuffer(raw.tobytes(), dtype).reshape(count, width)

    def write(self, i: int, values: np.ndarray, *, bounds: bool = False) -> None:
        acc = self.json["accessors"][i]
        dtype = np.dtype("<" + _COMPONENT[acc["componentType"]])
        arr = np.ascontiguousarray(values.reshape(-1, _WIDTH[acc["type"]]), dtype=dtype)
        self.new[i] = arr.tobytes()
        acc["count"] = int(arr.shape[0])
        if "min" in acc or bounds:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]

    def save(self, path: Path) -> None:
        views = self.json["bufferViews"]
        accessors = self.json["accessors"]
        for i, chunk in self.new.items():
            old = views[accessors[i]["bufferView"]]
            view = {"buffer": 0, "byteLength": len(chunk)}
            if "target" in old:
                view["target"] = old["target"]
            views.append({**view, "_bytes": chunk})
            accessors[i]["bufferView"] = len(views) - 1
            accessors[i].pop("byteOffset", None)
        used = {a["bufferView"] for a in accessors if "bufferView" in a}
        used |= {im["bufferView"] for im in self.json.get("images", []) if "bufferView" in im}
        renumber: dict[int, int] = {}
        kept: list[dict[str, Any]] = []
        out = bytearray()
        for i, view in enumerate(views):
            if i not in used:
                continue
            chunk = view.pop("_bytes", None)
            if chunk is None:
                o = view.get("byteOffset", 0)
                chunk = self.bin[o:o + view["byteLength"]]
            while len(out) % 4:
                out.append(0)
            view["byteOffset"] = len(out)
            view["byteLength"] = len(chunk)
            out += chunk
            renumber[i] = len(kept)
            kept.append(view)
        while len(out) % 4:
            out.append(0)
        for item in [*accessors, *self.json.get("images", [])]:
            if "bufferView" in item:
                item["bufferView"] = renumber[item["bufferView"]]
        self.json["bufferViews"] = kept
        self.json["buffers"][0]["byteLength"] = len(out)
        js = json.dumps(self.json, separators=(",", ":")).encode()
        js += b" " * ((4 - len(js) % 4) % 4)
        total = 12 + 8 + len(js) + 8 + len(out)
        atomicfile.write_bytes_atomic(path, struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I", len(js)) + b"JSON" + js
                               + struct.pack("<I", len(out)) + b"BIN\x00" + bytes(out))

    def primitives(self) -> list[dict[str, Any]]:
        return [p for m in self.json.get("meshes", []) for p in m.get("primitives", [])
                if "POSITION" in p.get("attributes", {})]

    def faces(self, prim: dict[str, Any]) -> np.ndarray:
        if prim.get("mode", 4) != 4:
            raise ValueError("the shape brushes need a model made of triangles")
        if "indices" in prim:
            return self.read(prim["indices"]).reshape(-1, 3).astype(np.int64)
        return np.arange(self.json["accessors"][prim["attributes"]["POSITION"]]["count"], dtype=np.int64).reshape(-1, 3)


def weld(positions: np.ndarray) -> np.ndarray:
    """The point id of each vertex: vertices at the same position share one."""
    key = np.round(np.asarray(positions, np.float64), WELD_DECIMALS)
    _, ids = np.unique(key, axis=0, return_inverse=True)
    return ids.reshape(-1)


def components(point_faces: np.ndarray, points: int) -> np.ndarray:
    """The loose piece of each face (0..k-1): faces joined through shared points."""
    parent = np.arange(points)

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for a, b, c in point_faces.tolist():
        ra = find(a)
        for other in (b, c):
            ro = find(other)
            if ro != ra:
                parent[ro] = ra
    roots = np.array([find(int(f[0])) for f in point_faces], np.int64)
    return np.unique(roots, return_inverse=True)[1].reshape(-1)


def smooth_groups(point: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """The smooth group of each vertex: same point and near-equal normal."""
    group = np.zeros(len(point), np.int64)
    reps: dict[int, list[tuple[int, np.ndarray]]] = {}
    count = 0
    for v, (p, n) in enumerate(zip(point.tolist(), normals)):
        found = next((g for g, rep in reps.get(p, []) if float(np.dot(rep, n)) >= SMOOTH_DOT), None)
        if found is None:
            found = count
            count += 1
            reps.setdefault(p, []).append((found, n))
        group[v] = found
    return group


def new_normals(positions: np.ndarray, faces: np.ndarray, normals: np.ndarray, group: np.ndarray,
                moved: np.ndarray) -> np.ndarray:
    """Normals with the smooth groups round the moved vertices made again from their faces (weighted by face area).
    Every other normal is the file's own."""
    p = positions.astype(np.float64)
    face_n = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
    total = np.zeros((int(group.max()) + 1, 3))
    for corner in range(3):
        np.add.at(total, group[faces[:, corner]], face_n)
    touched_faces = moved[faces].any(axis=1)
    dirty = np.zeros(len(total), bool)
    dirty[group[faces[touched_faces]].reshape(-1)] = True
    length = np.linalg.norm(total, axis=1)
    out = normals.copy()
    take = dirty[group] & (length[group] > 1e-20)
    out[take] = (total[group[take]] / length[group[take]][:, None]).astype(normals.dtype)
    return out


def parse(body: dict[str, Any]) -> list[dict[str, Any]]:
    """The checked edits, one per mesh part, or ValueError."""
    meshes = body.get("meshes")
    if not isinstance(meshes, list) or not 0 < len(meshes) <= 64:
        raise ValueError("no shape edit was sent")
    out = []
    for m in meshes:
        try:
            count = int(m["vertex_count"])
            ids = np.asarray(m.get("ids") or [], np.int64)
            before = np.asarray(m.get("from") or [], np.float64).reshape(-1, 3)
            after = np.asarray(m.get("to") or [], np.float64).reshape(-1, 3)
            removed = np.asarray(m.get("removed") or [], np.int64)
        except (KeyError, TypeError, ValueError, OverflowError):
            raise ValueError("the shape edit is not readable") from None
        if not 0 < count <= MAX_POINTS or ids.ndim != 1 or removed.ndim != 1:
            raise ValueError("the shape edit is not readable")
        if len(ids) != len(before) or len(ids) != len(after) or not (len(ids) or len(removed)):
            raise ValueError("the shape edit does not list a start and an end for each moved point")
        for arr in (ids, removed):
            if len(arr) and (arr.min() < 0 or arr.max() >= count or len(np.unique(arr)) != len(arr)):
                raise ValueError("the shape edit names points the model does not have")
        for arr in (before, after):
            if not np.isfinite(arr).all() or (len(arr) and np.abs(arr).max() > MAX_COORD):
                raise ValueError("the shape edit moves points somewhere impossible")
        out.append({"vertex_count": count, "ids": ids, "from": before, "to": after, "removed": removed})
    return out


def _match(glb: _Glb, edits: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    free = glb.primitives()
    pairs = []
    for edit in edits:
        for prim in free:
            pos = glb.read(prim["attributes"]["POSITION"])
            if len(pos) != edit["vertex_count"]:
                continue
            if len(edit["ids"]) and np.abs(pos[edit["ids"]] - edit["from"]).max() > MATCH_TOL:
                continue
            pairs.append((prim, edit))
            free = [p for p in free if p is not prim]
            break
        else:
            raise ValueError("the shape edit does not belong to this model. Reload the page and edit again")
    return pairs


def apply(source: Path, dest: Path, edits: list[dict[str, Any]]) -> dict[str, int]:
    """Write `source` with the edits to `dest`. Raises ValueError when an edit does not fit the model. Returns counts."""
    glb = _Glb(source)
    pairs = _match(glb, edits)
    # The largest loose piece of the whole model is its body: it is never removed.
    biggest, owner = 0, None
    for prim in glb.primitives():
        pos = glb.read(prim["attributes"]["POSITION"])
        point = weld(pos)
        faces = glb.faces(prim)
        piece = components(point[faces], int(point.max()) + 1)
        sizes = np.bincount(piece)
        if sizes.max() > biggest:
            biggest, owner = int(sizes.max()), (id(prim), int(sizes.argmax()), faces, piece)
    moved_total = removed_faces = 0
    for prim, edit in pairs:
        attrs = prim["attributes"]
        pos = glb.read(attrs["POSITION"]).copy()
        point = weld(pos)
        faces = glb.faces(prim)
        moved = np.zeros(len(pos), bool)
        if len(edit["ids"]):
            old = pos.copy()
            pos[edit["ids"]] = edit["to"].astype(np.float32)
            moved[edit["ids"]] = (pos[edit["ids"]] != old[edit["ids"]]).any(axis=1)
            # Every copy of a moved point goes to the same place.
            target = np.zeros((int(point.max()) + 1, 3), np.float32)
            dirty = np.zeros(len(target), bool)
            target[point[moved]] = pos[moved]
            dirty[point[moved]] = True
            moved = dirty[point]
            pos[moved] = target[point[moved]]
            glb.write(attrs["POSITION"], pos, bounds=True)
        if "NORMAL" in attrs and moved.any():
            normals = glb.read(attrs["NORMAL"]).copy()
            fresh = new_normals(pos, faces, normals, smooth_groups(point, normals), moved)
            glb.write(attrs["NORMAL"], fresh)
            if "TANGENT" in attrs:
                tangent = glb.read(attrs["TANGENT"]).copy()
                t = tangent[:, :3] - fresh * (tangent[:, :3] * fresh).sum(axis=1, keepdims=True)
                length = np.linalg.norm(t, axis=1, keepdims=True)
                tangent[:, :3] = np.where(length > 1e-6, t / np.maximum(length, 1e-6), tangent[:, :3])
                glb.write(attrs["TANGENT"], tangent)
        moved_total += int(moved.sum())
        if len(edit["removed"]):
            if "targets" in prim:
                raise ValueError("a part with shape keys cannot have pieces removed")
            gone = np.zeros(len(pos), bool)
            gone[edit["removed"]] = True
            drop = gone[faces].any(axis=1)
            if not (gone[faces[drop]]).all():
                raise ValueError("only whole loose pieces can be removed")
            if owner is not None and owner[0] == id(prim) and gone[owner[2][owner[3] == owner[1]]].any():
                raise ValueError("the main body of the model cannot be removed")
            keep = ~gone
            if drop.all():
                raise ValueError("a whole part of the model cannot be removed")
            renumber = np.cumsum(keep) - 1
            for name, i in attrs.items():
                glb.write(i, glb_values(glb, i)[keep], bounds=name == "POSITION")
            new_faces = renumber[faces[~drop]].reshape(-1, 1)
            if "indices" in prim:
                glb.write(prim["indices"], new_faces)
            else:
                raise ValueError("pieces cannot be removed from a model without a triangle list")
            removed_faces += int(drop.sum())
    if not moved_total and not removed_faces:
        raise ValueError("nothing was changed")
    glb.save(dest)
    return {"points_moved": moved_total, "triangles_removed": removed_faces}


def glb_values(glb: _Glb, i: int) -> np.ndarray:
    """Accessor `i` as it will be saved: the new values when it was written already."""
    if i not in glb.new:
        return glb.read(i)
    acc = glb.json["accessors"][i]
    return np.frombuffer(glb.new[i], "<" + _COMPONENT[acc["componentType"]]).reshape(acc["count"], _WIDTH[acc["type"]])


def measure(glb_path: Path) -> dict[str, Any]:
    """The geometry numbers of the clean-up report that an edit can change, from the model: triangles, welded points,
    open and odd edges, flat triangles and the size box (in Blender axes: x, depth, height)."""
    glb = _Glb(glb_path)
    positions, faces, offset = [], [], 0
    for prim in glb.primitives():
        pos = glb.read(prim["attributes"]["POSITION"])
        faces.append(glb.faces(prim) + offset)
        positions.append(pos)
        offset += len(pos)
    pos = np.concatenate(positions).astype(np.float64)
    tri = np.concatenate(faces)
    point = weld(pos)
    pf = point[tri]
    edges = np.sort(np.concatenate([pf[:, [0, 1]], pf[:, [1, 2]], pf[:, [2, 0]]]), axis=1)
    _, use = np.unique(edges, axis=0, return_counts=True)
    area = np.linalg.norm(np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]]), axis=1) / 2.0
    used = pos[np.unique(tri)]
    lo = np.array([used[:, 0].min(), -used[:, 2].max(), used[:, 1].min()])
    hi = np.array([used[:, 0].max(), -used[:, 2].min(), used[:, 1].max()])
    return {"triangles": int(len(tri)), "vertices": int(len(np.unique(pf))),
            "non_manifold_edges": int((use != 2).sum()), "boundary_edges": int((use == 1).sum()),
            "degenerate_faces": int((area < 1e-12).sum()), "dims_m": [float(x) for x in hi - lo],
            "min_m": [float(x) for x in lo], "max_m": [float(x) for x in hi]}


def changed_report(report: dict[str, Any], before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """The report's geometry numbers moved by what the edit changed (`before` and `after` are measure() of the two
    models). Only the difference is applied, because later passes (the separate eyes) add to a model after its report."""
    def moved(old: Any, a: Any, b: Any) -> Any:
        if isinstance(a, list):
            return [moved(o, x, y) for o, x, y in zip(old if isinstance(old, list) else b, a, b)]
        value = (b if old is None else old) + (b - a if old is not None else 0)
        return round(value, 6) if isinstance(value, float) else value

    return {**report, **{k: moved(report.get(k), before[k], after[k]) for k in after}}


def write_input(folder: Path, body: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / INPUT).write_text(json.dumps(body), encoding="utf-8")


def check(source: Path, body: dict[str, Any]) -> None:
    """ValueError when the edit is not readable or does not belong to the model (before any version is made)."""
    _match(_Glb(source), parse(body))


def refusal(parent: Version) -> str | None:
    """The plain reason the shape brushes cannot be used on `parent`, or None."""
    if parent.files.get("with_hair_glb"):
        return "The shape brushes are not available yet on models with hair from the library."
    return None


async def run(sc: Any, params: dict[str, Any]) -> None:
    """The job behind a shape save (stage prep, op reshape). Runs on the host. Makes a new clean-up version."""
    import asyncio

    from .stages import prep

    parent = sc.parent
    if parent is None or parent.stage != "prep" or not parent.files:
        raise ValueError("only a clean-up version can be reshaped")
    if (why := refusal(parent)):
        raise ValueError(why)
    parent_glb = library.version_file(parent, "glb", sc.settings)
    parent_report = library.version_file(parent, "report", sc.settings)
    request = sc.dir / INPUT
    if parent_glb is None or parent_report is None or not request.is_file():
        raise ValueError("the shape edit was not received")
    edits = parse(json.loads(request.read_text(encoding="utf-8")))

    paintsave._copy_parent_files(sc, parent)
    files = sc.version.files
    for key in _DROPPED_FILES:
        old = library.version_file(sc.version, key, sc.settings)
        if old is not None:
            Path(old).unlink(missing_ok=True)
        files.pop(key, None)
    sc.version.files = files
    sc.save()
    sc.progress(0.1, "writing the new shape")
    new_glb = sc.dir / Path(parent_glb).name
    counts = await asyncio.to_thread(apply, Path(parent_glb), new_glb, edits)
    sc.register("glb", new_glb)

    sc.progress(0.4, "measuring the new shape")
    report = json.loads(Path(parent_report).read_text(encoding="utf-8"))
    before = await asyncio.to_thread(measure, Path(parent_glb))
    after = await asyncio.to_thread(measure, new_glb)
    report = changed_report(report, before, after)
    extent = round(float(quality.axis_extent(report["dims_m"], report.get("size_axis") or "height")), 6)
    report.update(size_extent_m=extent, height_m=report["dims_m"][2], glb=str(new_glb))
    outline = sc.dir / OUTLINE
    report.pop("outline", None)
    report.pop("outline_error", None)
    try:
        await sc.blender("reshape_outline.py", [Path(parent_glb), new_glb, "--report", outline], log_name="reshape.log")
        report["outline"] = json.loads(outline.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001  (the check then says it could not be measured)
        report["outline_error"] = str(e)[:300]
    outline.unlink(missing_ok=True)
    report_file = sc.dir / Path(parent_report).name
    report_file.write_text(json.dumps(report, indent=1), encoding="utf-8")
    sc.register("report", report_file)

    carried = {k: v for k, v in (parent.metrics or {}).items()
               if k not in _NOT_CARRIED and not k.startswith(_NOT_CARRIED_PREFIX)}
    # The version's metrics can be newer than its report (the eyes pass updates them), so they move from their own values.
    keys = ("triangles", "vertices", "non_manifold_edges", "boundary_edges", "degenerate_faces", "dims_m")
    held = {k: (parent.metrics or {}).get("dims" if k == "dims_m" else k) for k in keys}
    numbers = changed_report(held, {k: before[k] for k in keys}, {k: after[k] for k in keys})
    numbers["dims"] = numbers.pop("dims_m")
    sc.set_metrics(**{**carried, "reshaped": True, "reshape_of": parent.id, **numbers,
                      "size_extent_m": round(float(quality.axis_extent(numbers["dims"], report.get("size_axis") or "height")), 6),
                      "reshape_points_moved": counts["points_moved"], "reshape_triangles_removed": counts["triangles_removed"]})
    sc.set_params(reshape_of=parent.id)
    request.unlink(missing_ok=True)
    await prep.judge(sc)
