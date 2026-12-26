"""Ultra Detail geometry refinement bridge (P2.2 — Direct3D-V3 1.1 refine-only + DINOv3 ViT-H/16+).

Bridges VGAC to AssetFurnace's pure-PyTorch CUDA worker (`scripts/ultra_detail_generate.py --engine torch`)
using weights under `F:\\Projects\\image-to-3dlab\\models\\ultra-detail\\` (or `VGAC_ULTRA_DETAIL_*` env vars).
Streams stdout/stderr to log files and pins `CUDA_DEVICE_ORDER=PCI_BUS_ID` + `CUDA_VISIBLE_DEVICES`.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

_DEFAULT_SCRIPT = Path(r"F:\Projects\image-to-3dlab\scripts\ultra_detail_generate.py")
_DEFAULT_PYTHON = Path(r"F:\Projects\image-to-3dlab\.venv\Scripts\python.exe")
_DEFAULT_MODELS = Path(r"F:\Projects\image-to-3dlab\models\ultra-detail")

MODES = ("best", "fast")


def find_script() -> Path | None:
    env = os.environ.get("VGAC_ULTRA_DETAIL_SCRIPT")
    p = Path(env) if env else _DEFAULT_SCRIPT
    return p if p.is_file() else None


def find_python() -> Path | None:
    env = os.environ.get("VGAC_ULTRA_DETAIL_PYTHON")
    p = Path(env) if env else _DEFAULT_PYTHON
    return p if p.is_file() else None


def find_models() -> Path | None:
    env = os.environ.get("VGAC_ULTRA_DETAIL_MODELS")
    p = Path(env) if env else _DEFAULT_MODELS
    if (p / "mlx-1024" / "shape_transformers_1024.safetensors").is_file() and (p / "dinov3-vith16plus" / "model.safetensors").is_file():
        return p
    return None


def available() -> bool:
    return find_script() is not None and find_python() is not None and find_models() is not None


def build_command(python_exe: Path, script: Path, mesh_glb: Path, image_png: Path, out_glb: Path, *,
                  mode: str = "best", steps: int = 15, cfg: float = 4.0, seed: int = 2026,
                  target_faces: int = 0) -> list[str]:
    if mode not in MODES:
        raise ValueError(f"unknown ultra_detail mode {mode!r}; choose from {MODES}")
    return [
        str(python_exe),
        str(script),
        "--mesh", str(mesh_glb),
        "--image", str(image_png),
        "--out", str(out_glb),
        "--mode", mode,
        "--engine", "torch",
        "--steps", str(int(steps)),
        "--cfg", str(float(cfg)),
        "--seed", str(int(seed)),
        "--target-faces", str(int(target_faces)),
    ]


def refine_mesh(mesh_glb: Path | str, image_png: Path | str, out_glb: Path | str, *,
                mode: str = "best", steps: int = 15, cfg: float = 4.0, seed: int = 2026,
                target_faces: int = 0, cuda_device: int | None = None,
                check_cancelled: Callable[[], None] | None = None,
                register_process: Callable[[Any], None] | None = None) -> dict[str, Any]:
    """Run Direct3D-V3 1.1 Ultra Detail refinement on CUDA with file-backed logs."""
    py, script, models = find_python(), find_script(), find_models()
    if py is None or script is None or models is None:
        raise FileNotFoundError(
            "Ultra Detail (Direct3D-V3 1.1 + DINOv3 ViT-H/16+) is not installed. "
            "Run scripts/bootstrap_ultra_detail.py --yes or set VGAC_ULTRA_DETAIL_* env vars."
        )
    out_p = Path(out_glb)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_command(py, script, Path(mesh_glb), Path(image_png), out_p,
                        mode=mode, steps=steps, cfg=cfg, seed=seed, target_faces=target_faces)
    env = {
        **os.environ,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "ASSETFURNACE_MODELS": str(models.parent),
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
    }
    if cuda_device is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(int(cuda_device))

    out_log = out_p.with_suffix(".ud.out.log")
    err_log = out_p.with_suffix(".ud.err.log")
    t0 = time.monotonic()
    with out_log.open("wb") as fout, err_log.open("wb") as ferr:
        proc = subprocess.Popen(cmd, env=env, stdout=fout, stderr=ferr)
        from . import job_object
        job_object.assign_process(proc)
        if register_process is not None:
            register_process(proc)
        try:
            while proc.poll() is None:
                if check_cancelled is not None:
                    check_cancelled()
                time.sleep(0.5)
        except Exception:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise

    elapsed = round(time.monotonic() - t0, 1)
    if proc.returncode != 0 or not out_p.is_file():
        tail = ""
        for lp in (err_log, out_log):
            if lp.is_file():
                tail += "\n".join(lp.read_text(encoding="utf-8", errors="replace").splitlines()[-10:]) + "\n"
        raise RuntimeError(f"Ultra Detail failed (exit {proc.returncode}) after {elapsed}s:\n{tail.strip()}")
    return {"glb": out_p, "mode": mode, "elapsed_s": elapsed}
