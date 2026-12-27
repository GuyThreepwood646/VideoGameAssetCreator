"""Hero Face helpers (P2.3): square padded head crop, local Real-ESRGAN 4x upscale, and shrunk hair-liner math.

Ported from AssetFurnace's `image_to_3dlab/hero.py` (Apache-2.0) to complement VGAC's `headgraft.py`
and `stages/face_detail.py` without requiring generative Qwen close-up redraws that can drift identity.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

CROP_PAD = 1.3      # square crop side = CROP_PAD * max(head_w, head_h)
CROP_DROP = 0.05    # shift crop centre slightly downward to keep neck collar in frame
LINER_SHRINK = 0.04 # shrink back half of old body head by 4% as solid liner under thin hair

_DEFAULT_ESRGAN_CLI = Path(r"F:\Projects\image-to-3dlab\vendor\realesrgan\realesrgan-ncnn-vulkan.exe")


def head_crop_box(head_box: tuple[int, int, int, int], img_size: tuple[int, int], *,
                  pad: float = CROP_PAD, drop: float = CROP_DROP) -> tuple[int, int, int, int]:
    """Compute a clamped square `(x0, y0, x1, y1)` crop around `head_box` `(hx0, hy0, hx1, hy1)`."""
    hx0, hy0, hx1, hy1 = head_box
    w, h = img_size
    hw, hh = max(1, hx1 - hx0), max(1, hy1 - hy0)
    side = min(w, h, max(1, int(round(max(hw, hh) * pad))))
    cx = 0.5 * (hx0 + hx1)
    cy = 0.5 * (hy0 + hy1) + drop * hh
    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    x0 = max(0, min(w - side, x0))
    y0 = max(0, min(h - side, y0))
    return (x0, y0, x0 + side, y0 + side)


def crop_head(image_path: Path | str, head_box: tuple[int, int, int, int], dest: Path | str) -> dict[str, Any]:
    """Write a square padded RGBA crop of the head to `dest` and return crop box metadata."""
    with Image.open(image_path) as im:
        rgba = im.convert("RGBA")
        box = head_crop_box(head_box, rgba.size)
        crop = rgba.crop(box)
        out = Path(dest)
        out.parent.mkdir(parents=True, exist_ok=True)
        crop.save(out)
    return {"path": str(out), "box": list(box), "size": list(crop.size)}


def find_esrgan_cli() -> Path | None:
    env = os.environ.get("VGAC_ESRGAN_CLI")
    p = Path(env) if env else _DEFAULT_ESRGAN_CLI
    return p if p.is_file() else None


def upscale_4x(src: Path | str, dest: Path | str, *, model: str = "realesrgan-x4plus") -> Path:
    """Upscale a head crop 4x using local `realesrgan-ncnn-vulkan.exe` (BSD-3-Clause)."""
    cli = find_esrgan_cli()
    if cli is None:
        raise FileNotFoundError("realesrgan-ncnn-vulkan.exe not found; set VGAC_ESRGAN_CLI.")
    out = Path(dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(cli), "-i", str(src), "-o", str(out), "-n", model, "-s", "4"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0 or not out.is_file():
        raise RuntimeError(f"Real-ESRGAN 4x failed (exit {proc.returncode}): {proc.stderr.strip()[-300:]}")
    return out


def shrink_liner_vertices(positions: np.ndarray, center: np.ndarray, shrink: float = LINER_SHRINK) -> np.ndarray:
    """Shrink the back half of the body's old head inward toward `center` by `shrink` (default 4%)
    to act as a solid hair liner behind thin hair strands."""
    pts = np.asarray(positions, dtype=np.float64)
    c = np.asarray(center, dtype=np.float64).reshape(1, 3)
    return c + (pts - c) * (1.0 - float(shrink))


def graft_head_with_liner(
    body_glb: Path | str,
    head_glb: Path | str,
    out_glb: Path | str,
    *,
    head_y_fraction: float = 0.80,
    liner_shrink: float = LINER_SHRINK,
) -> dict[str, Any]:
    """Align a high-detail 2nd-build `head_glb` onto `body_glb`'s head region, shrink the back
    half of the old body head by `liner_shrink` (default 4%) as a solid hair liner, and write `out_glb`."""
    import trimesh

    body = trimesh.load(str(body_glb), force="mesh", process=False)
    head = trimesh.load(str(head_glb), force="mesh", process=False)
    b_verts = np.asarray(body.vertices, dtype=np.float64).copy()
    h_verts = np.asarray(head.vertices, dtype=np.float64).copy()

    y_min, y_max = float(b_verts[:, 1].min()), float(b_verts[:, 1].max())
    y_cut = y_min + float(head_y_fraction) * max(1e-6, y_max - y_min)
    old_head_mask = b_verts[:, 1] >= y_cut
    if int(old_head_mask.sum()) < 8:
        raise ValueError("body mesh has too few vertices in the head region to graft")

    old_pts = b_verts[old_head_mask]
    old_center = old_pts.mean(axis=0)
    old_span = max(1e-6, float(old_pts[:, 1].max() - old_pts[:, 1].min()))

    h_center = h_verts.mean(axis=0)
    h_span = max(1e-6, float(h_verts[:, 1].max() - h_verts[:, 1].min()))
    scale = old_span / h_span
    aligned_head = (h_verts - h_center) * scale + old_center

    # Keep the back half of the old head shrunk inward as a solid hair liner; drop the front half
    z_mid = float(old_center[2])
    back_head = old_head_mask & (b_verts[:, 2] <= z_mid)
    front_head = old_head_mask & (b_verts[:, 2] > z_mid)
    b_verts[back_head] = shrink_liner_vertices(b_verts[back_head], old_center, shrink=liner_shrink)

    b_faces = np.asarray(body.faces, dtype=np.int64)
    keep_body_faces = ~front_head[b_faces].any(axis=1)
    body_kept = trimesh.Trimesh(vertices=b_verts, faces=b_faces[keep_body_faces], process=False)
    head_mesh = trimesh.Trimesh(vertices=aligned_head, faces=np.asarray(head.faces, dtype=np.int64), process=False)

    merged = trimesh.util.concatenate([body_kept, head_mesh])
    dest = Path(out_glb)
    dest.parent.mkdir(parents=True, exist_ok=True)
    merged.export(str(dest))
    return {
        "output": str(dest),
        "body_faces_kept": int(len(body_kept.faces)),
        "head_faces_added": int(len(head_mesh.faces)),
        "liner_vertices_shrunk": int(back_head.sum()),
        "scale": round(scale, 4),
    }
