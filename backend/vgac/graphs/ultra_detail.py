"""Ultra Detail: one VGACUltraDetailRefine node (comfy-nodes/vgac-nodes/ultra_detail_node.py).

The node reads the starter mesh, the front picture and the weights from this computer and writes the sculpt GLB to
`out_path`; nothing goes through ComfyUI's input or output folders (both on the system drive, and a dense sculpt is
large). Its outputs carry `report` (JSON text) under REPORT_NODE.

Every node is a literal dict with "class_type" in double quotes: preflight.graph_nodes finds the node class there.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

NODE_CLASS = "VGACUltraDetailRefine"
REPORT_NODE = "ud"


def ultra_detail_graph(mesh_path: Path | str, image_path: Path | str, weights_dir: Path | str, out_path: Path | str,
                       mode: str = "best", seed: int = 2026, target_faces: int = 0) -> dict[str, Any]:
    return {
        REPORT_NODE: {"class_type": "VGACUltraDetailRefine", "inputs": {
            "mesh_path": str(Path(mesh_path).resolve()),
            "image_path": str(Path(image_path).resolve()),
            "weights_dir": str(Path(weights_dir).resolve()),
            "out_path": str(Path(out_path).resolve()),
            "mode": str(mode),
            "seed": int(seed),
            "target_faces": int(target_faces),
        }},
    }
