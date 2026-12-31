"""VGAC: Direct3D-V3 1.1 albedo baked onto an existing game mesh's own UV layout.

The texture half of the pack's Direct3DV3Pipeline.texture_mesh, without the shape stages, background removal or any
download: the front cut-out is encoded by DINOv3 ViT-H/16+, the mesh's surface voxels are coloured by the INT8 albedo
model, and the colours are baked into a base colour picture on the mesh's UVs. Only the primitives that use the body's
material are coloured (a hair or eye material with its own texture is left out), in the GLB's world coordinates.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import trimesh

from .files import TEXTURE_DIR, missing_files


def body_mesh(path: Path | str) -> tuple[trimesh.Trimesh, str]:
    """The primitives sharing the largest primitive's material, in world coordinates, as one mesh with their UVs."""
    scene = trimesh.load(str(path), force="scene", process=False)
    parts = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        geom = scene.geometry[name]
        uv = getattr(geom.visual, "uv", None)
        if not isinstance(geom, trimesh.Trimesh) or uv is None or len(uv) != len(geom.vertices):
            continue
        material = getattr(geom.visual, "material", None)
        parts.append((getattr(material, "name", None) or name, geom, transform))
    if not parts:
        raise ValueError(f"no textured triangles in {path}")
    body = max(parts, key=lambda p: len(p[1].faces))[0]
    vertices, faces, uvs, offset = [], [], [], 0
    for key, geom, transform in parts:
        if key != body:
            continue
        vertices.append(trimesh.transform_points(geom.vertices, transform))
        faces.append(np.asarray(geom.faces) + offset)
        uvs.append(np.asarray(geom.visual.uv, dtype=np.float32))
        offset += len(geom.vertices)
    mesh = trimesh.Trimesh(np.concatenate(vertices), np.concatenate(faces), process=False,
                           visual=trimesh.visual.texture.TextureVisuals(uv=np.concatenate(uvs)))
    return mesh, str(body)


def bake_albedo(mesh_path: Path | str, image_path: Path | str, out_png: Path | str, weights_dir: Path | str,
                encoder_dir: Path | str, *, texture_size: int = 2048, seed: int = 2026, steps: int | None = None,
                guidance: float | None = None, device: torch.device | None = None,
                check_interrupt: Callable[[], None] | None = None,
                on_step: Callable[[int, int], None] | None = None,
                log: Callable[[str], None] = print) -> dict:
    """Write the base colour picture to `out_png` (texture_size square, on the mesh's UVs). Returns a report dict."""
    from .models.checkpoint import load_denoiser
    from .models.image_encoder import DINOv3FeatureExtractor
    from .schedulers import sample_albedo
    from .texture.bake import bake_texture
    from .texture.surface import Surface
    from .utils.image import prepare_texture_image

    missing = missing_files(weights_dir, encoder_dir)
    if missing:
        raise FileNotFoundError("; ".join(missing))
    t0 = time.perf_counter()
    device = device or torch.device("cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    dtype = torch.bfloat16
    config = json.loads((Path(weights_dir) / TEXTURE_DIR / "config.json").read_text(encoding="utf-8"))
    sampling = config["sampling"]
    steps = int(steps or sampling["steps"])
    guidance = float(sampling["guidance_scale"] if guidance is None else guidance)
    mesh, material = body_mesh(mesh_path)
    log(f"[d3d_albedo] {len(mesh.faces):,} faces of material {material!r}, {texture_size} px, {steps} steps, guidance {guidance}")
    check = check_interrupt or (lambda: None)

    pixels = prepare_texture_image(str(image_path), config["image_size"])
    encoder = DINOv3FeatureExtractor(str(encoder_dir), dtype=dtype, local_files_only=True).to(device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        context = encoder(pixels.to(device), config["image_size"])
    encoder.cpu()
    del encoder, pixels
    torch.cuda.empty_cache()
    check()

    with torch.inference_mode():
        surface = Surface(mesh, device, resolution=config["resolution"])
        denoiser = load_denoiser(Path(weights_dir) / TEXTURE_DIR / "model.safetensors", config["denoiser"], dtype, device=device)

        def step(_resolution, done, total):
            check()
            if on_step is not None:
                on_step(done, total)

        generator = torch.Generator(device=device).manual_seed(int(seed))
        with torch.autocast("cuda", dtype=dtype):
            colors = sample_albedo(denoiser, surface.coords, context, generator, resolution=surface.resolution,
                                   patch_size=config["denoiser"]["patch_size"], steps=steps, guidance_scale=guidance,
                                   cfg_interval=sampling["cfg_interval"], time_shift=sampling["time_shift"],
                                   on_sampling_step=step)
        del denoiser, context
        torch.cuda.empty_cache()
        voxels = int(len(surface.coords))
        result = bake_texture(surface, colors, int(texture_size))
    out = Path(out_png)
    tmp = out.with_name(out.stem + ".part.png")
    result.visual.material.baseColorTexture.save(tmp)
    tmp.replace(out)
    peak = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
    report = {"seconds": round(time.perf_counter() - t0, 1), "peak_vram_gb": round(peak, 2), "faces": int(len(mesh.faces)),
              "voxels": voxels, "overlap_texels": int(getattr(surface, "overlap_texels", 0)), "texture_size": int(texture_size),
              "steps": steps, "guidance": guidance, "seed": int(seed), "material": material}
    log(f"[d3d_albedo] done {json.dumps(report)}")
    return report
