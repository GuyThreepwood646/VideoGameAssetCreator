"""Native C++/GGML Pixal3D (`trellis-cli.exe`) runner for VGAC Step 3 (P2.1).

Measured on local hardware (2026-12-26, single-view 1024, 12 steps):
- RTX 3080 (10 GB): 422.0 s total (220.8 s GPU + 201.2 s CPU bake), 4,939 MiB peak VRAM.
- RTX 3060 (12 GB): 639.9 s total (442.8 s GPU + 197.1 s CPU bake), 7,002 MiB peak VRAM.

Key safeguards:
- Streams stdout/stderr to log files rather than pipes (avoids Windows pipe-buffer deadlocks).
- Monitors startup lines for silent CPU fallback (M8) and aborts immediately if no GPU loads.
- Pins `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES` to the stage's assigned GPU.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

DEFAULT_FOV_RAD = 0.34906585  # 20.0 degrees (Pixal3D gauge camera)
DEFAULT_RES = 1024
DEFAULT_GSS = 10.0
VIEW_SIZE = 768
SIDES = {"front": 0, "right": 270, "back": 180, "left": 90}
SIDE_ORDER = ("front", "right", "back", "left")
GAUGE_CAMERA = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, -2.83564091],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)

_DEFAULT_CLI_CANDIDATES = (
    Path(r"F:\Projects\image-to-3dlab\vendor\pixal3d-cpp\build\trellis-cli.exe"),
)
_DEFAULT_MODELS_CANDIDATES = {
    "sv": (Path(r"F:\Projects\image-to-3dlab\models\pixal3d-cpp\pixal3d-sv"),),
    "mv": (Path(r"F:\Projects\image-to-3dlab\models\pixal3d-cpp\pixal3d-q8_0-v1"),),
}

_GPU_RE = re.compile(r"(using CUDA|ggml_cuda_init:\s*found\s+[1-9]|using Metal|using ROCm|using Vulkan)", re.I)
_CPU_RE = re.compile(r"(using CPU|loaded CPU backend)", re.I)
_STAGE_RE = re.compile(r"\[(\d)/6\]\s*(.+)")


class CpuFallbackError(RuntimeError):
    """Raised when trellis-cli silently falls back to CPU instead of using a GPU."""


class BackendWatch:
    """Watches trellis-cli log lines and aborts if CPU backend is selected before any GPU backend (M8)."""

    def __init__(self) -> None:
        self.gpu_seen = False

    def feed(self, line: str) -> None:
        if _GPU_RE.search(line):
            self.gpu_seen = True
        elif not self.gpu_seen and _CPU_RE.search(line):
            raise CpuFallbackError(
                f"Pixal3D native binary fell back to CPU ({line.strip()}); aborting rather than running without a GPU."
            )


def find_cli() -> Path | None:
    env_cli = os.environ.get("VGAC_PIXAL3D_CLI")
    if env_cli:
        p = Path(env_cli)
        return p if p.is_file() else None
    for p in _DEFAULT_CLI_CANDIDATES:
        if p.is_file():
            return p
    return None


def find_models(mode: str = "sv") -> Path | None:
    env_dir = os.environ.get("VGAC_PIXAL3D_MODELS")
    if env_dir:
        p = Path(env_dir)
        sub = p / ("pixal3d-sv" if mode == "sv" else "pixal3d-q8_0-v1")
        if (sub / "pixal3d-models.json").is_file():
            return sub
        if (p / "pixal3d-models.json").is_file():
            return p
        return None
    for p in _DEFAULT_MODELS_CANDIDATES.get(mode, ()):
        if (p / "pixal3d-models.json").is_file():
            return p
    return None


def available(mode: str = "sv") -> bool:
    return find_cli() is not None and find_models(mode) is not None


def build_sv_command(cli: Path, models_dir: Path, image: Path, output_glb: Path, *,
                     seed: int = 42, res: int = DEFAULT_RES, fov_rad: float = DEFAULT_FOV_RAD,
                     gss: float = DEFAULT_GSS) -> list[str]:
    return [
        str(cli),
        "--sv-image", str(image),
        "--fov", f"{fov_rad:.8f}",
        "--models", str(models_dir),
        "--seed", str(int(seed)),
        "--res", str(int(res)),
        "--pixal3d-weights", "sv",
        "--gss", str(float(gss)),
        str(output_glb),
    ]


def build_mv_command(cli: Path, models_dir: Path, views_dir: Path, output_glb: Path, *,
                     seed: int = 42, res: int = DEFAULT_RES, gss: float = DEFAULT_GSS) -> list[str]:
    return [
        str(cli),
        "--views", str(views_dir),
        "--models", str(models_dir),
        "--seed", str(int(seed)),
        "--res", str(int(res)),
        "--pixal3d-weights", "mv",
        "--gss", str(float(gss)),
        str(output_glb),
    ]


def _turn_z(degrees: float) -> np.ndarray:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.round(np.array([[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]), 12)


def stage_views(view_paths: dict[str, Path | str], out_dir: Path, *,
                size: int = VIEW_SIZE, fov_rad: float = DEFAULT_FOV_RAD) -> Path:
    """Stage 2-view (front+back) or 4-view (front+right+back+left) RGBA cut-outs at one shared scale
    with a Pixal3D `transforms.json` camera rig."""
    sides = tuple(s for s in SIDE_ORDER if s in view_paths and view_paths[s] is not None)
    if len(sides) < 2:
        raise ValueError(f"multi-view staging requires at least 2 views, got {sides}")
    subjects: dict[str, Image.Image] = {}
    for side in sides:
        with Image.open(view_paths[side]) as im:
            rgba = im.convert("RGBA")
            box = rgba.getchannel("A").point(lambda a: 255 if a > 128 else 0).getbbox()
            subjects[side] = rgba.crop(box) if box else rgba
    widest = max(max(s.width, s.height) / max(s.height, 1) for s in subjects.values())
    target_h = 0.9 * size / widest
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for side in sides:
        subj = subjects[side]
        scale = target_h / max(subj.height, 1)
        resized = subj.resize((max(1, round(subj.width * scale)), max(1, round(subj.height * scale))), Image.LANCZOS)
        canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2), resized)
        fname = f"view_{SIDES[side]:03d}.png"
        canvas.save(out_dir / fname)
        frames.append({
            "file_path": fname,
            "transform_matrix": (_turn_z(SIDES[side]) @ GAUGE_CAMERA).tolist(),
            "camera_angle_x": float(fov_rad),
        })
    rig = {"camera_angle_x": float(fov_rad), "mesh_scale": 1, "frames": frames}
    (out_dir / "transforms.json").write_text(json.dumps(rig, indent=2), encoding="utf-8")
    return out_dir


def run_native(image: Path | str, output_glb: Path | str, *, views: dict[str, Path | str] | None = None,
               seed: int = 42, res: int = DEFAULT_RES, fov_deg: float | None = None, gss: float = DEFAULT_GSS,
               cuda_device: int | None = None,
               progress_cb: Callable[[float, str], None] | None = None,
               check_cancelled: Callable[[], None] | None = None,
               register_process: Callable[[Any], None] | None = None) -> dict[str, Any]:
    """Run native trellis-cli.exe single-view (`sv`) or multi-view (`mv`: 2-view front+back or 4-view)
    3D generation with file-backed logs and CPU-fallback guard."""
    cli = find_cli()
    use_mv = bool(views) and len(views) >= 2 and find_models("mv") is not None
    models = find_models("mv" if use_mv else "sv")
    if cli is None or models is None:
        raise FileNotFoundError(
            "Native Pixal3D (trellis-cli.exe + weights) is not installed. "
            "Set VGAC_PIXAL3D_CLI / VGAC_PIXAL3D_MODELS or install Pixal3D native."
        )
    out_glb = Path(output_glb)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    fov_rad = math.radians(float(fov_deg)) if fov_deg is not None else DEFAULT_FOV_RAD
    if use_mv and views is not None:
        views_dir = stage_views(views, out_glb.parent / "mv_views", fov_rad=fov_rad)
        cmd = build_mv_command(cli, models, views_dir, out_glb, seed=seed, res=res, gss=gss)
    else:
        cmd = build_sv_command(cli, models, Path(image), out_glb, seed=seed, res=res, fov_rad=fov_rad, gss=gss)

    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    if cuda_device is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(int(cuda_device))

    out_log = out_glb.with_suffix(".out.log")
    err_log = out_glb.with_suffix(".err.log")
    watch = BackendWatch()
    t0 = time.monotonic()

    with out_log.open("wb") as fout, err_log.open("wb") as ferr:
        proc = subprocess.Popen(cmd, env=env, stdout=fout, stderr=ferr)
        from . import job_object
        job_object.assign_process(proc)
        if register_process is not None:
            register_process(proc)
        out_pos = 0
        err_pos = 0
        try:
            while proc.poll() is None:
                if check_cancelled is not None:
                    check_cancelled()
                for log_path, is_err in ((err_log, True), (out_log, False)):
                    try:
                        text = log_path.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        continue
                    pos = err_pos if is_err else out_pos
                    if len(text) > pos:
                        chunk = text[pos:]
                        if is_err:
                            err_pos = len(text)
                        else:
                            out_pos = len(text)
                        for line in chunk.splitlines():
                            watch.feed(line)
                            m = _STAGE_RE.search(line)
                            if m and progress_cb is not None:
                                stage_n = int(m.group(1))
                                progress_cb(min(0.95, 0.1 + 0.14 * stage_n), f"Pixal3D native [{stage_n}/6]: {m.group(2).strip()[:60]}")
                time.sleep(0.5)
        except Exception:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise

    elapsed = round(time.monotonic() - t0, 1)
    if proc.returncode != 0 or not out_glb.is_file():
        tail = ""
        for p in (err_log, out_log):
            if p.is_file():
                tail += "\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[-10:]) + "\n"
        raise RuntimeError(f"Pixal3D native failed (exit {proc.returncode}) after {elapsed}s:\n{tail.strip()}")

    base_png = out_glb.with_name(out_glb.stem + "_base.png")
    svviews = out_glb.with_suffix(".svviews")
    return {
        "glb": out_glb,
        "base_color": base_png if base_png.is_file() else None,
        "svviews": svviews if svviews.is_dir() else None,
        "elapsed_s": elapsed,
        "fov_deg": round(math.degrees(fov_rad), 2),
        "gpu_confirmed": watch.gpu_seen,
    }
