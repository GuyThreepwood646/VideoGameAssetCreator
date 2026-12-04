"""The clean-up step's bake from a kept decoded build: every map of the final mesh read straight from the decoded mesh and
colour voxels the 3D step decoded (comfy-nodes/vgac-nodes/decoded_io.py).

The normal and occlusion maps are baked from the 3D step's rebuild of the decoded mesh, made again with the node and
settings of its own graph (trellis.convert_graph), so both steps bake with one recipe. The decoded mesh itself is never
their source: its faces do not all point outward.

UNTESTED ON A CARD: the VGAC nodes named here have not run in ComfyUI; no category asks for these graphs yet.
"""

from __future__ import annotations

import copy
from typing import Any

from .trellis import convert_graph

SAVE_NODE = "keep"
OUTPUT_KEY = "decoded"
IMAGE_NODES = {"s_base": "base_color", "s_met": "metallic", "s_rough": "roughness", "s_nrm": "normal", "s_ao": "ao"}


def with_decoded(graph: dict[str, Any], prefix: str) -> dict[str, Any]:
    """The 3D step's graph, also keeping the mesh its colour bake reads and the decoded colours."""
    return {**graph, SAVE_NODE: {"class_type": "VGACSaveDecoded",
                                 "inputs": {"mesh": ["refdec", 0], "voxel_colors": ["dtex", 0], "filename_prefix": prefix + "/decoded"}}}


def bake_graph(decoded: str, target: str, prefix: str, tex: int, normal: bool = True) -> dict[str, Any]:
    """`decoded` and `target` are the two npz files' absolute paths."""
    step3 = convert_graph("unused.png", "unused", tex=tex, remesh=True)
    rebuild = copy.deepcopy(step3["remesh"])
    rebuild["inputs"]["mesh"] = ["kept", 0]
    g: dict[str, Any] = {"kept": {"class_type": "VGACLoadDecoded", "inputs": {"path": decoded}},
                         "tgt": {"class_type": "VGACLoadBakeTarget", "inputs": {"path": target}},
                         "remesh": rebuild}
    g["bake"] = {"class_type": "BakeTextureFromVoxel",
                 "inputs": {**step3["bake"]["inputs"], "mesh": ["tgt", 0], "voxel_colors": ["kept", 1], "reference_mesh": ["kept", 0]}}
    occlusion = dict(step3["ao"]["inputs"])
    occlusion.update(low_poly=["tgt", 0], high_poly=["remesh", 0])
    g["ao"] = {"class_type": "BakeAmbientOcclusion", "inputs": occlusion}
    images = {"s_base": ["bake", 0], "s_met": ["bake", 1], "s_rough": ["bake", 2], "s_ao": ["ao", 0]}
    if normal:
        inputs = dict(step3["nrm"]["inputs"])
        inputs.update(low_poly=["tgt", 0], high_poly=["remesh", 0])
        g["nrm"] = {"class_type": "VGACBakeNormal", "inputs": inputs}
        images["s_nrm"] = ["nrm", 0]
    for node, link in images.items():
        g[node] = {"class_type": "SaveImage", "inputs": {"images": link, "filename_prefix": f"{prefix}/{IMAGE_NODES[node]}"}}
    return g
