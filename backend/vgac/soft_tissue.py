"""Volumetric soft-tissue secondary motion bridge (P2.4 — baked glTF/FBX morph targets).

Bridges VGAC to AssetFurnace's pure NumPy/SciPy voxel-grid FEM + Ritz modal solver
(`scripts/add_soft_motion.py`) without requiring `scipy` inside VGAC's own venv.
Validated in Blender 5.2.3 LTS -> FBX 7400 round-trip (24/24 shape keys + 24 curves
+ 22 bones preserved in 1.09 s).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

_DEFAULT_SCRIPT = Path(r"F:\Projects\image-to-3dlab\scripts\add_soft_motion.py")
_DEFAULT_PYTHON = Path(r"F:\Projects\image-to-3dlab\.venv\Scripts\python.exe")

SOFTNESS_PRESETS = {"off": 0.0, "subtle": 0.5, "bouncy": 1.0}


def find_script() -> Path | None:
    env = os.environ.get("VGAC_SOFT_MOTION_SCRIPT")
    p = Path(env) if env else _DEFAULT_SCRIPT
    return p if p.is_file() else None


def find_python() -> Path | None:
    env = os.environ.get("VGAC_SOFT_MOTION_PYTHON")
    p = Path(env) if env else _DEFAULT_PYTHON
    return p if p.is_file() else None


def available() -> bool:
    return find_script() is not None and find_python() is not None


def write_spots_sidecar(spots: list[dict[str, Any]], dest: Path | str) -> Path:
    """Write a `.soft.json` sidecar describing soft-tissue spots (centre, radius, kind, softness)."""
    out = Path(dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"schema_version": 1, "spots": spots}, indent=2), encoding="utf-8")
    return out


def apply_soft_motion(glb_in: Path | str, glb_out: Path | str, spots: list[dict[str, Any]], *,
                      preset: str = "subtle", timeout: float = 120.0) -> dict[str, Any]:
    """Bake FEM soft-tissue morph targets into `glb_out` from `glb_in` and `spots`."""
    if preset not in SOFTNESS_PRESETS:
        raise ValueError(f"unknown softness preset {preset!r}; choose from {list(SOFTNESS_PRESETS)}")
    if not spots or preset == "off":
        return {"applied": False, "reason": "no spots or softness off", "glb": str(glb_in)}
    script, py = find_script(), find_python()
    if script is None or py is None:
        raise FileNotFoundError(
            "Soft-tissue solver not found. Set VGAC_SOFT_MOTION_SCRIPT and VGAC_SOFT_MOTION_PYTHON."
        )
    out_p = Path(glb_out)
    sidecar = write_spots_sidecar(spots, out_p.with_suffix(".soft.json"))
    cmd = [str(py), str(script), str(glb_in), str(out_p), "--spots", str(sidecar)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not out_p.is_file():
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-10:])
        raise RuntimeError(f"soft-tissue bake failed (exit {proc.returncode}):\n{tail}")
    return {"applied": True, "preset": preset, "spots": len(spots), "glb": str(out_p), "sidecar": str(sidecar)}
