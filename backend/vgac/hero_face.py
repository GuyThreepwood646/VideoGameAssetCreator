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
