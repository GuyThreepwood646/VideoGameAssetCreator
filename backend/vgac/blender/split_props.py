"""Split a multi-prop GLB (prop sheet) into one upright, bottom-centred, named GLB per prop, headless.

Ported from AssetFurnace (image-to-3dlab), https://github.com/Bingeljell/image-to-3dlab, Apache-2.0;
changed for VGAC.
Source file: scripts/blender_split_props.py.

Run via VGAC's `tools.run_blender(settings, "split_props.py", args, log_path)`:
    blender -b --factory-startup --python-exit-code 1 -P split_props.py -- IN.glb OUT_DIR [--names barrel crate ...]

Ported from AssetFurnace's `scripts/blender_split_props.py` (Apache-2.0) with all pure-NumPy
geometry helpers kept free of `bpy` so they are directly unit-testable.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np

TILT_X_LIMIT = 45.0
TILT_Y_LIMIT = 20.0
TILT_SAMPLE = 6000
YAW_LIMIT = 45.0
YAW_STEP = 0.25
YAW_THRESHOLD = 0.10
YAW_TIE_MARGIN = 5.0
MIN_SHARE = 0.01

Box = tuple[tuple[float, float, float], tuple[float, float, float]]


def _glb_faces_front(data: bytes) -> bool:
    """True when the GLB carries an explicit front-facing stamp in asset.extras, else False."""
    if len(data) < 20 or data[:4] != b"glTF":
        return False
    try:
        jlen = struct.unpack_from("<I", data, 12)[0]
        doc = json.loads(data[20:20 + jlen].decode("utf-8"))
        extras = (doc.get("asset") or {}).get("extras") or {}
        return bool(extras.get("faces_front") or extras.get("turned_front") or extras.get("image_to_3dlab_facing") == "+Z")
    except Exception:
        return False


def parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" not in argv:
        raise SystemExit("split_props.py: put arguments after Blender's --")
    argv = argv[argv.index("--") + 1:]
    parser = argparse.ArgumentParser(prog="split_props.py")
    parser.add_argument("source", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--names", nargs="+", default=[])
    parser.add_argument("--turn", action="append", default=[], metavar="NAME=DEGREES")
    parser.add_argument("--no-straighten", dest="straighten", action="store_false")
    parser.add_argument("--yaw-threshold", type=float, default=YAW_THRESHOLD)
    parser.add_argument("--min-share", type=float, default=MIN_SHARE)
    # VGAC's step 3 to step 6 models all face +Z (stages/face.py), so "front" is the default; "raw" is for an unturned
    # Pixal3D build, which reads its rows the other way round.
    parser.add_argument("--facing", choices=("front", "raw"), default="front")
    args = parser.parse_args(argv)
    args.turn = parse_turns(args.turn)
    check_names(args.names)
    if not 0.0 <= args.yaw_threshold < 1.0:
        parser.error(f"--yaw-threshold must be in [0, 1), got {args.yaw_threshold}")
    if not 0.0 <= args.min_share < 1.0:
        parser.error(f"--min-share must be in [0, 1), got {args.min_share}")
    return args


def parse_turns(items: list[str]) -> dict[str, float]:
    turns: dict[str, float] = {}
    for item in items:
        name, sep, degrees = item.partition("=")
        if not sep or not name:
            raise SystemExit(f"--turn wants NAME=DEGREES, got {item!r}")
        try:
            turns[name] = float(degrees)
        except ValueError:
            raise SystemExit(f"--turn wants a number of degrees, got {item!r}") from None
    return turns


# A prop name becomes a file name in the output folder: letters, digits, "_" and "-" only, so it cannot carry a drive
# ("C:x"), a stream ("a:b"), a path or a leading "-" that argparse would read as an option.
NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,39}$")
RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(10)), *(f"lpt{i}" for i in range(10))}


def check_names(names: list[str]) -> None:
    seen: dict[str, str] = {}
    for name in names:
        if not NAME_RE.match(name or "") or name.casefold() in RESERVED:
            raise SystemExit(f"--names: {name!r} can't be a file name (letters, digits, _ and - only, up to 40)")
        key = name.casefold()
        if key in seen:
            raise SystemExit(f"--names: {seen[key]!r} and {name!r} would be the same file")
        seen[key] = name


def default_name(index: int) -> str:
    return f"prop_{index + 1:02d}"


def prop_names(count: int, given: list[str]) -> list[str]:
    names = list(given[:count])
    taken = {n.casefold() for n in names}
    number = len(names)
    while len(names) < count:
        candidate = default_name(number)
        number += 1
        if candidate.casefold() not in taken:
            names.append(candidate)
            taken.add(candidate.casefold())
    return names


def check_turns(turns: dict[str, float], names: list[str]) -> None:
    unknown = sorted(set(turns) - set(names))
    if unknown:
        raise SystemExit(f"--turn names no prop: {', '.join(unknown)}. Props: {', '.join(names)}")


def boxes_touch(a: Box, b: Box, margin: float) -> bool:
    (alo, ahi), (blo, bhi) = a, b
    return all(alo[i] - margin <= bhi[i] and blo[i] - margin <= ahi[i] for i in (0, 2))


def group_touching(boxes: list[Box], margin: float) -> list[list[int]]:
    parent = list(range(len(boxes)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if find(i) != find(j) and boxes_touch(boxes[i], boxes[j], margin):
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(boxes)):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


def keep_large(face_counts: list[int], share: float = MIN_SHARE) -> list[int]:
    total = sum(face_counts)
    return [i for i, n in enumerate(face_counts) if n >= share * total]


def front_overlap(a: Box, b: Box, margin: float) -> float:
    (alo, ahi), (blo, bhi) = a, b
    area = 1.0
    for i in (0, 2):
        area *= max(0.0, min(ahi[i], bhi[i]) - max(alo[i], blo[i]) + 2 * margin)
    return area


def group_parts(boxes: list[Box], face_counts: list[int], margin: float, share: float = MIN_SHARE) -> list[list[int]]:
    large = keep_large(face_counts, share)
    small = [i for i in range(len(boxes)) if i not in set(large)]

    def chains(members: list[int]) -> list[list[int]]:
        return [[members[i] for i in group]
                for group in group_touching([boxes[m] for m in members], margin)]

    props = chains(large)
    joins, alone = [], []
    for cluster in chains(small):
        contact = [(front_overlap(boxes[s], boxes[m], margin), -p)
                   for p, prop in enumerate(props) for m in prop for s in cluster
                   if boxes_touch(boxes[s], boxes[m], margin)]
        if contact:
            joins.append((-max(contact)[1], cluster))
        else:
            alone.append(cluster)
    for p, cluster in joins:
        props[p] += cluster
    total = sum(face_counts)
    kept = props + [c for c in alone if sum(face_counts[i] for i in c) >= share * total]
    return sorted((sorted(group) for group in kept), key=lambda group: group[0])


def reading_order(centres: list[tuple[float, float]], heights: list[float], left_is_plus_x: bool = True) -> list[int]:
    if not centres:
        return []
    tolerance = 0.5 * max(heights)
    by_height = sorted(range(len(centres)), key=lambda i: -centres[i][1])
    rows, current = [], [by_height[0]]
    for i in by_height[1:]:
        if centres[current[0]][1] - centres[i][1] < tolerance:
            current.append(i)
        else:
            rows.append(current)
            current = [i]
    rows.append(current)
    side = -1.0 if left_is_plus_x else 1.0
    return [i for row in rows for i in sorted(row, key=lambda i: side * centres[i][0])]


def tilt_matrix(x_degrees: float, y_degrees: float) -> np.ndarray:
    ax, ay = math.radians(x_degrees), math.radians(y_degrees)
    rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    return ry @ rx


def sample(points: np.ndarray) -> np.ndarray:
    if len(points) <= TILT_SAMPLE:
        return points
    return points[np.random.default_rng(0).choice(len(points), TILT_SAMPLE, replace=False)]


def box_volumes(points: np.ndarray, tilts: list[tuple[float, float]]) -> np.ndarray:
    rows = np.stack([tilt_matrix(ax, ay) for ax, ay in tilts])
    volumes = np.empty(len(tilts))
    for start in range(0, len(tilts), 128):
        batch = rows[start:start + 128]
        turned = points @ batch.reshape(-1, 3).T
        extent = (turned.max(0) - turned.min(0)).reshape(len(batch), 3)
        volumes[start:start + 128] = extent.prod(1)
    return volumes


def best_tilt(points: np.ndarray) -> tuple[float, float]:
    pts = sample(np.asarray(points, dtype=float))
    coarse = [(ax, ay) for ax in np.arange(-TILT_X_LIMIT, TILT_X_LIMIT + 0.5, 1.0)
              for ay in np.arange(-TILT_Y_LIMIT, TILT_Y_LIMIT + 0.5, 1.0)]
    cx, cy = coarse[int(np.argmin(box_volumes(pts, coarse)))]
    fine = [(cx + dx, cy + dy) for dx in np.arange(-1.0, 1.05, 0.1)
            for dy in np.arange(-1.0, 1.05, 0.1)]
    fx, fy = fine[int(np.argmin(box_volumes(pts, fine)))]
    return round(float(fx), 1), round(float(fy), 1)


def rotate_xy(points_xy: np.ndarray, degrees: float) -> np.ndarray:
    t = math.radians(degrees)
    r = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return np.asarray(points_xy, dtype=float) @ r.T


def footprint(points_xy: np.ndarray) -> float:
    return float(np.prod(points_xy.max(0) - points_xy.min(0)))


def best_yaw(points_xy: np.ndarray) -> tuple[float, float]:
    pts = sample(np.asarray(points_xy, dtype=float))
    base = footprint(pts)
    area, degrees = min((footprint(rotate_xy(pts, d)), float(d))
                        for d in np.arange(-YAW_LIMIT, YAW_LIMIT, YAW_STEP))
    gain = 1.0 - area / base if base > 0 else 0.0
    return round(degrees, 2), round(gain, 4)


def yaw_is_tie(degrees: float) -> bool:
    return abs(degrees) > YAW_LIMIT - YAW_TIE_MARGIN


def main() -> int:
    import bpy
    from mathutils import Matrix, Vector

    def select_only(objects, active) -> None:
        bpy.ops.object.select_all(action="DESELECT")
        for obj in objects:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = active

    args = parse_args(list(sys.argv))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    front = args.facing == "front" or _glb_faces_front(args.source.read_bytes())

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.source), merge_vertices=True)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit(f"no mesh found in {args.source}")

    select_only(meshes, meshes[0])
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    for obj in meshes:
        select_only([obj], obj)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.separate(type="LOOSE")
        bpy.ops.object.mode_set(mode="OBJECT")
    parts = [o for o in bpy.data.objects if o.type == "MESH"]

    def vertices(obj) -> np.ndarray:
        co = np.empty(len(obj.data.vertices) * 3)
        obj.data.vertices.foreach_get("co", co)
        return co.reshape(-1, 3)

    def bounds(obj) -> Box:
        co = vertices(obj)
        return tuple(co.min(0).tolist()), tuple(co.max(0).tolist())

    boxes = [bounds(p) for p in parts]
    extent = max(max(hi[i] for _, hi in boxes) - min(lo[i] for lo, _ in boxes) for i in range(3))
    groups = group_parts(boxes, [len(p.data.polygons) for p in parts], margin=0.01 * extent, share=args.min_share)
    kept = {i for group in groups for i in group}
    for i, part in enumerate(parts):
        if i not in kept:
            bpy.data.objects.remove(part)
    props = []
    for group in groups:
        select_only([parts[i] for i in group], parts[group[0]])
        if len(group) > 1:
            bpy.ops.object.join()
        props.append(bpy.context.view_layer.objects.active)

    boxes = [bounds(p) for p in props]
    centres = [((lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2) for lo, hi in boxes]
    heights = [hi[2] - lo[2] for lo, hi in boxes]
    props = [props[i] for i in reading_order(centres, heights, left_is_plus_x=not front)]
    names = prop_names(len(props), args.names)
    check_turns(args.turn, names)

    record, cursor = [], 0.0
    for name, prop in zip(names, props):
        prop.name = prop.data.name = name
        entry = {"name": name, "faces": len(prop.data.polygons)}
        if args.straighten:
            tx, ty = best_tilt(vertices(prop))
            prop.data.transform(Matrix(tilt_matrix(tx, ty).tolist()).to_4x4())
            yaw, gain = best_yaw(vertices(prop)[:, :2])
            turned = gain > args.yaw_threshold
            if turned:
                prop.data.transform(Matrix.Rotation(math.radians(yaw), 4, "Z"))
            entry.update(tilt_degrees=[tx, ty], yaw_degrees=yaw if turned else 0.0,
                         yaw_gain=gain, yaw_tie=turned and yaw_is_tie(yaw))
        if name in args.turn:
            prop.data.transform(Matrix.Rotation(math.radians(args.turn[name]), 4, "Z"))
            entry["extra_turn_degrees"] = args.turn[name]

        co = vertices(prop)
        lo, hi = co.min(0), co.max(0)
        prop.data.transform(Matrix.Translation(Vector((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))))
        prop.data.update()
        size = (hi - lo).tolist()
        entry["size"] = [round(s, 4) for s in size]
        prop.location = (cursor + size[0] / 2, 0.0, 0.0)
        cursor += size[0] + 0.15 * max(heights)
        record.append(entry)

    for name, prop in zip(names, props):
        home = prop.location.copy()
        prop.location = (0.0, 0.0, 0.0)
        select_only([prop], prop)
        bpy.ops.export_scene.gltf(filepath=str(args.out_dir / f"{name}.glb"), export_format="GLB", use_selection=True)
        prop.location = home

    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(args.out_dir / "props.blend"), compress=True)
    (args.out_dir / "props.json").write_text(json.dumps(
        {"source": str(args.source), "straighten": args.straighten,
         "yaw_threshold": args.yaw_threshold, "props": record}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
