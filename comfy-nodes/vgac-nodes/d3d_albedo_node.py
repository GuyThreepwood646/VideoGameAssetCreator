"""VGACAlbedoBake: a base colour picture for a finished game mesh from Direct3D-V3 1.1's albedo model (d3d_albedo/).

Inputs are paths on this computer: the game mesh (GLB with its UV layout), the front picture (an RGBA cut-out), the albedo
model folder (holding texture_transformers_1024), the DINOv3 encoder folder and the PNG to write. Before it loads anything
the node asks ComfyUI to let go of its own models. The output is the path written, and a "report" entry in the prompt's
outputs (JSON text: seconds, memory peak, faces, voxels).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

log = logging.getLogger("vgac.d3d_albedo")

SIZES = (1024, 2048, 4096)


def check_paths(mesh_path: str, image_path: str, weights_dir: str, encoder_dir: str, out_path: str) -> list[Path]:
    paths = [Path(p) for p in (mesh_path, image_path, weights_dir, encoder_dir, out_path)]
    for p in paths:
        if not p.is_absolute():
            raise ValueError(f"the albedo bake needs absolute paths, got {str(p)!r}")
    mesh, image, weights, encoder, out = paths
    if mesh.suffix.lower() not in (".glb", ".gltf") or not mesh.is_file():
        raise FileNotFoundError(f"game mesh not found or not a GLB: {mesh}")
    if image.suffix.lower() not in (".png", ".webp") or not image.is_file():
        raise FileNotFoundError(f"front picture not found or not a PNG/WebP cut-out: {image}")
    from .d3d_albedo.files import missing_files

    missing = missing_files(weights, encoder)
    if missing:
        raise FileNotFoundError("; ".join(missing))
    if out.suffix.lower() != ".png" or not out.parent.is_dir():
        raise ValueError(f"the albedo bake writes a .png into a folder that exists, not {out}")
    return paths


class VGACAlbedoBake:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mesh_path": ("STRING", {"default": "", "tooltip": "The game mesh (absolute path, .glb with UVs)."}),
            "image_path": ("STRING", {"default": "", "tooltip": "The front picture (absolute path, RGBA cut-out)."}),
            "weights_dir": ("STRING", {"default": "", "tooltip": "Folder holding texture_transformers_1024."}),
            "encoder_dir": ("STRING", {"default": "", "tooltip": "Folder holding the DINOv3 ViT-H/16+ encoder."}),
            "out_path": ("STRING", {"default": "", "tooltip": "The base colour PNG to write (absolute path)."}),
            "texture_size": (list(map(str, SIZES)), {"default": "2048"}),
            "seed": ("INT", {"default": 2026, "min": 0, "max": 0x7FFFFFFF}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("path",)
    FUNCTION = "bake"
    CATEGORY = "3D/VGAC"
    OUTPUT_NODE = True

    def bake(self, mesh_path, image_path, weights_dir, encoder_dir, out_path, texture_size, seed):
        mesh, image, weights, encoder, out = check_paths(mesh_path, image_path, weights_dir, encoder_dir, out_path)
        import comfy.model_management as mm
        import comfy.utils

        from .d3d_albedo import run

        mm.unload_all_models()
        mm.soft_empty_cache()
        bar = comfy.utils.ProgressBar(15)
        report = run.bake_albedo(mesh, image, out, weights, encoder, texture_size=int(texture_size), seed=int(seed),
                                 device=mm.get_torch_device(), check_interrupt=mm.throw_exception_if_processing_interrupted,
                                 on_step=lambda done, total: bar.update_absolute(done, total), log=log.info)
        mm.soft_empty_cache()
        report["path"] = os.fspath(out)
        return {"ui": {"report": [json.dumps(report)]}, "result": (os.fspath(out),)}


NODE_CLASS_MAPPINGS = {"VGACAlbedoBake": VGACAlbedoBake}
NODE_DISPLAY_NAME_MAPPINGS = {"VGACAlbedoBake": "VGAC Albedo Bake (Direct3D-V3)"}
