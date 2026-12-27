"""Carry the soft-motion curves of `<anim>_soft.glb` into the packed files.

Blender's exporters mix shape-key animation between clips, so blender/pack.py exports the shapes without any animation.
The exact curves are then written here: into each packed GLB by clip name, and into soft_curves.json, from which the
Unity importer (VgacImport.cs -vgacSoft) adds them to whichever clips the prefab plays (a humanoid plays the shared
library's clips, which never had them).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .glb_compress import build_glb, parse_glb
from .softbody.glb_shapes import PREFIX, read_accessor


def _target_names(document: dict[str, Any], node: int) -> list[str]:
    mesh = document["nodes"][node].get("mesh")
    return [] if mesh is None else list((document["meshes"][mesh].get("extras") or {}).get("targetNames") or [])


def read_curves(soft_glb: Path) -> dict[str, Any]:
    """{"shapes": [name], "clips": [{"name", "times": [s], "weights": [frames x shapes, row after row]}]}."""
    document, binary = parse_glb(Path(soft_glb).read_bytes())
    shapes: list[str] = []
    clips = []
    for animation in document.get("animations") or []:
        for channel in animation["channels"]:
            if channel["target"].get("path") != "weights":
                continue
            names = _target_names(document, channel["target"]["node"])
            if not any(n.startswith(PREFIX) for n in names):
                continue
            sampler = animation["samplers"][channel["sampler"]]
            times = read_accessor(document, binary, sampler["input"])[:, 0]
            weights = read_accessor(document, binary, sampler["output"])[:, 0]
            shapes = shapes or names
            clips.append({"name": animation.get("name") or "", "times": np.round(times - times[0], 5).tolist(),
                          "weights": np.round(weights, 5).tolist()})
            break
    return {"shapes": shapes, "clips": clips}


def write_into(glb: Path, curves: dict[str, Any]) -> int:
    """Replace a packed GLB's shape-key animation with `curves`, clip by clip name. -> clips written."""
    document, binary = parse_glb(Path(glb).read_bytes())
    nodes = [(i, _target_names(document, i)) for i in range(len(document.get("nodes") or []))]
    nodes = [(i, names) for i, names in nodes if any(n.startswith(PREFIX) for n in names)]
    if not nodes or not document.get("animations"):
        return 0
    out = bytearray(binary)

    def accessor(values: np.ndarray, **extra: Any) -> int:
        out.extend(b"\0" * (-len(out) % 4))
        data = values.astype("<f4").tobytes()
        document["bufferViews"].append({"buffer": 0, "byteOffset": len(out), "byteLength": len(data)})
        out.extend(data)
        document["accessors"].append({"bufferView": len(document["bufferViews"]) - 1, "componentType": 5126,
                                      "count": values.size, "type": "SCALAR", **extra})
        return len(document["accessors"]) - 1

    by_name = {c["name"]: c for c in curves["clips"]}
    column = {n: i for i, n in enumerate(curves["shapes"])}
    written = 0
    for animation in document["animations"]:
        kept = [c for c in animation["channels"] if c["target"].get("path") != "weights"]
        # A packed clip need not start at 0 (pack.py's strips start at frame 1): the soft curve starts with the body.
        start = min((float(read_accessor(document, binary, animation["samplers"][c["sampler"]]["input"]).min())
                     for c in kept), default=0.0)
        used = sorted({c["sampler"] for c in kept})
        animation["samplers"] = [animation["samplers"][i] for i in used]
        animation["channels"] = [{**c, "sampler": used.index(c["sampler"])} for c in kept]
        clip = by_name.get(animation.get("name") or "")
        if clip is None:
            continue
        times = np.asarray(clip["times"], float) + start
        weights = np.asarray(clip["weights"], float).reshape(len(times), len(curves["shapes"]))
        when = accessor(times, min=[float(times.min())], max=[float(times.max())])
        for node, names in nodes:
            own = np.stack([weights[:, column[n]] if n in column else np.zeros(len(times)) for n in names], axis=1)
            animation["samplers"].append({"input": when, "output": accessor(own.ravel()), "interpolation": "LINEAR"})
            animation["channels"].append({"sampler": len(animation["samplers"]) - 1,
                                          "target": {"node": node, "path": "weights"}})
        written += 1
    out.extend(b"\0" * (-len(out) % 4))
    document["buffers"][0]["byteLength"] = len(out)
    Path(glb).write_bytes(build_glb(document, bytes(out)))
    return written
