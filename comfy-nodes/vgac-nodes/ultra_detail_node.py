# Ported from AssetFurnace (image-to-3dlab), https://github.com/Bingeljell/image-to-3dlab, Apache-2.0; changed for VGAC.
#
# Source: scripts/ultra_detail_generate.py (the run around the worker). Changed for VGAC: a ComfyUI node instead of a
# command, so the VGAC job queue holds the card and nothing else runs on it meanwhile; the weights folder, the files and
# the output path come from the VGAC backend; no cut-out step (VGAC passes the picture the mesh was built from), no
# visibility cull, no licence policy file and no provenance sidecar (VGAC records the models on the version).

"""VGACUltraDetailRefine: refine a starter mesh into a dense sculpt (Direct3D-V3 1.1 refine-only, DINOv3 ViT-H/16+).

Inputs are paths on this computer: the starter mesh (GLB), the front picture (an RGBA cut-out; an opaque picture is
used whole), the weights folder (holding mlx-1024, mlx-512 and dinov3-vith16plus; VGAC keeps it in its own local
folder, not in a ComfyUI model folder) and the GLB to write. Before it loads anything the node asks ComfyUI to let go of
its own models, because the refine needs most of the card. The sculpt is written in the starter mesh's coordinates.

The output is the path written, and a "report" entry in the prompt's outputs (JSON text: faces, seconds, memory peak).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from . import ultra_detail_core as core

log = logging.getLogger("vgac.ultra_detail")

MESH_SUFFIXES = (".glb", ".gltf", ".obj", ".ply")
IMAGE_SUFFIXES = (".png", ".webp", ".jpg", ".jpeg")


def check_paths(mesh_path: str, image_path: str, weights_dir: str, out_path: str, mode: str) -> tuple[Path, Path, Path, Path]:
    """The four paths, checked: absolute, the right kinds of file, the inputs present, the weights complete, and the
    output a .glb in a folder that exists (the node writes nothing else). Raises ValueError or FileNotFoundError."""
    paths = [Path(p) for p in (mesh_path, image_path, weights_dir, out_path)]
    for p in paths:
        if not p.is_absolute():
            raise ValueError(f"Ultra Detail needs absolute paths, got {str(p)!r}")
    mesh, image, weights, out = paths
    if mesh.suffix.lower() not in MESH_SUFFIXES or not mesh.is_file():
        raise FileNotFoundError(f"starter mesh not found or not a mesh file: {mesh}")
    if image.suffix.lower() not in IMAGE_SUFFIXES or not image.is_file():
        raise FileNotFoundError(f"front picture not found or not a picture: {image}")
    missing = core.missing_files(weights, mode)
    if missing:
        raise FileNotFoundError("; ".join(missing))
    if out.suffix.lower() != ".glb":
        raise ValueError(f"Ultra Detail writes only a .glb file, not {out.name!r}")
    if not out.parent.is_dir():
        raise FileNotFoundError(f"output folder does not exist: {out.parent}")
    return mesh, image, weights, out


class VGACUltraDetailRefine:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mesh_path": ("STRING", {"default": "", "tooltip": "The starter mesh (absolute path, .glb)."}),
            "image_path": ("STRING", {"default": "", "tooltip": "The front picture the mesh was built from (absolute path, RGBA cut-out)."}),
            "weights_dir": ("STRING", {"default": "", "tooltip": "Folder holding mlx-1024, mlx-512 and dinov3-vith16plus."}),
            "out_path": ("STRING", {"default": "", "tooltip": "The GLB to write (absolute path, .glb, in a folder that exists)."}),
            "mode": (list(core.MODES), {"default": core.DEFAULT_MODE, "tooltip": "best: 1024 grid; fast: 512 grid."}),
            "seed": ("INT", {"default": 2026, "min": 0, "max": 0x7FFFFFFF}),
            "target_faces": ("INT", {"default": 0, "min": 0, "max": 50_000_000, "tooltip": "0 keeps the full sculpt."}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("path",)
    FUNCTION = "refine"
    CATEGORY = "3D/VGAC"
    OUTPUT_NODE = True

    def refine(self, mesh_path, image_path, weights_dir, out_path, mode, seed, target_faces):
        mesh, image, weights, out = check_paths(mesh_path, image_path, weights_dir, out_path, mode)
        import comfy.model_management as mm
        import comfy.utils

        from . import ultra_detail_model

        # The refine needs most of the card: ComfyUI's own models (the 3D build's, the pictures') are let go first.
        mm.unload_all_models()
        mm.soft_empty_cache()
        bar = comfy.utils.ProgressBar(core.get_mode(mode).steps)
        report = ultra_detail_model.refine(
            mesh, image, out, weights, mode=mode, seed=int(seed), target_faces=int(target_faces),
            device=mm.get_torch_device(), check_interrupt=mm.throw_exception_if_processing_interrupted,
            on_step=lambda done, total: bar.update_absolute(done, total), log=log.info)
        mm.soft_empty_cache()
        report["path"] = os.fspath(out)
        return {"ui": {"report": [json.dumps(report)]}, "result": (os.fspath(out),)}


NODE_CLASS_MAPPINGS = {"VGACUltraDetailRefine": VGACUltraDetailRefine}
NODE_DISPLAY_NAME_MAPPINGS = {"VGACUltraDetailRefine": "VGAC Ultra Detail Refine"}
