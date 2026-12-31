"""Direct3D-V3 base colour: one VGACAlbedoBake node (comfy-nodes/vgac-nodes/d3d_albedo_node.py).

The node reads the game mesh, the front cut-out and the weights from this computer and writes the base colour PNG to
`out_path`; nothing goes through ComfyUI's input or output folders. Its outputs carry `report` (JSON text) under
REPORT_NODE.

Every node is a literal dict with "class_type" in double quotes: preflight.graph_nodes finds the node class there.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

NODE_CLASS = "VGACAlbedoBake"
REPORT_NODE = "ab"


def d3d_albedo_graph(mesh_path: Path | str, image_path: Path | str, weights_dir: Path | str, encoder_dir: Path | str,
                     out_path: Path | str, texture_size: int = 2048, seed: int = 2026) -> dict[str, Any]:
    return {
        REPORT_NODE: {"class_type": "VGACAlbedoBake", "inputs": {
            "mesh_path": str(Path(mesh_path).resolve()),
            "image_path": str(Path(image_path).resolve()),
            "weights_dir": str(Path(weights_dir).resolve()),
            "encoder_dir": str(Path(encoder_dir).resolve()),
            "out_path": str(Path(out_path).resolve()),
            "texture_size": str(int(texture_size)),
            "seed": int(seed),
        }},
    }
