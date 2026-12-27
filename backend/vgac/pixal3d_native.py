"""Native C++/GGML Pixal3D (pixal3d.cpp `trellis-cli.exe`) runner for VGAC Step 3 (P2.1).

Where it lives. The program, its DLLs and post-replay are in local/pixal3d-native/bin, the single-view weights in
local/pixal3d-native/models/sv and the multi-view (front + back, four views) weights in local/pixal3d-native/models/mv,
under the project folder (git-ignored). The "Is everything ready?" box installs them (extras.py, item pixal3d_native;
pins in setup/pixal3d-native-lock.json). VGAC_PIXAL3D_NATIVE_DIR moves the whole folder; VGAC_PIXAL3D_CLI and
VGAC_PIXAL3D_MODELS point at a program or a weights folder of the person's own.

Measured on local hardware (2026-12-26, single-view 1024, 12 steps):
- RTX 3080 (10 GB): 422.0 s total (220.8 s GPU + 201.2 s CPU bake), 4,939 MiB peak VRAM.
- RTX 3060 (12 GB): 639.9 s total (442.8 s GPU + 197.1 s CPU bake), 7,002 MiB peak VRAM.

What a run does:
- Streams stdout/stderr to log files rather than pipes (avoids Windows pipe-buffer deadlocks).
- Watches startup lines for a silent CPU fallback and stops the run if no GPU loads.
- Pins `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES` to the stage's card, gives the program only the
  environment it needs, with TEMP and TMP inside the version's folder, and no console window.
- Ends the whole process tree (jobs.kill_process) on a time limit, a Stop or any error.
- Turns the model to face +Z with its saved cameras (glb_turn), as VGAC's other builders face.
- Saves Pixal3D's own clean-up input (`<run>.post.bin`) when the program supports it and reruns that clean-up with
  post-replay at the 3D step's triangle target and texture size, so the model lands on the same target the ComfyUI
  builders get. Without post-replay or a dump, the full model is kept and the clean-up step decimates it.

The post-replay frame conversion, the dump check and the frame check are ported from AssetFurnace
(image_to_3dlab/pixal3d_native.py and scripts/pixal3d_generate.py, https://github.com/Bingeljell/image-to-3dlab),
Apache-2.0, changed for VGAC: run with VGAC's process guard and time limit, aimed at VGAC's triangle target.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from . import glb_turn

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

INSTALL_DIRNAME = "pixal3d-native"
CLI_NAME = "trellis-cli.exe" if os.name == "nt" else "trellis-cli"
REPLAY_NAME = "post-replay.exe" if os.name == "nt" else "post-replay"
MODEL_SETS = {"sv": "sv", "mv": "mv"}  # mode -> folder under models/
MODELS_MANIFEST = "pixal3d-models.json"

RUN_TIMEOUT_S = 30 * 60  # a 1024 build takes 7 to 11 minutes on the 3080 and 3060; three times that is a hang
REPLAY_TIMEOUT_S = 10 * 60  # post-replay takes seconds to a minute or two
# trellis-cli saves the clean-up input and still writes the model only when this is set and the binary carries it.
DUMP_ENV = "PIXAL3D_DUMP_CONTINUE"
DUMP_SUFFIX = ".post.bin"
# Environment names the program may need: Windows itself, the user's folders (the CUDA driver keeps its kernel cache in
# LOCALAPPDATA) and the processor. Everything else in the backend's environment (keys, Python and pip settings) stays out.
ENV_KEEP = ("SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PATHEXT", "OS", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
            "PROCESSOR_IDENTIFIER", "PROCESSOR_LEVEL", "PROCESSOR_REVISION", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA",
            "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "COMMONPROGRAMFILES",
            "USERNAME", "COMPUTERNAME", "HOME", "LANG", "LD_LIBRARY_PATH")

_GPU_RE = re.compile(r"(using CUDA|ggml_cuda_init:\s*found\s+[1-9]|using Metal|using ROCm|using Vulkan)", re.I)
_CPU_RE = re.compile(r"(using CPU|loaded CPU backend)", re.I)
_STAGE_RE = re.compile(r"\[(\d)/6\]\s*(.+)")


class CpuFallbackError(RuntimeError):
    """Raised when trellis-cli silently falls back to CPU instead of using a GPU."""


class ReplayFailed(RuntimeError):
    """post-replay could not make the model at the target; the full model is kept instead."""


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


# --- where the files are -------------------------------------------------------------------------------------------


def install_root() -> Path:
    """local/pixal3d-native under the project folder, or VGAC_PIXAL3D_NATIVE_DIR."""
    env = os.environ.get("VGAC_PIXAL3D_NATIVE_DIR")
    if env:
        return Path(env)
    from . import downloader  # project_dir is a function so tests can point it at a scratch folder

    return downloader.project_dir() / "local" / INSTALL_DIRNAME


def bin_dir() -> Path:
    return install_root() / "bin"


def models_dir(mode: str) -> Path:
    return install_root() / "models" / MODEL_SETS[mode]


def find_cli() -> Path | None:
    env_cli = os.environ.get("VGAC_PIXAL3D_CLI")
    p = Path(env_cli) if env_cli else bin_dir() / CLI_NAME
    return p if p.is_file() else None


def find_post_replay(cli: Path | None = None) -> Path | None:
    """post-replay beside the program (the prebuilt carries both)."""
    cli = cli or find_cli()
    if cli is None:
        return None
    p = cli.with_name(REPLAY_NAME)
    return p if p.is_file() else None


def find_models(mode: str = "sv") -> Path | None:
    env_dir = os.environ.get("VGAC_PIXAL3D_MODELS")
    if env_dir:
        p = Path(env_dir)
        sub = p / MODEL_SETS[mode]
        if (sub / MODELS_MANIFEST).is_file():
            return sub
        if (p / MODELS_MANIFEST).is_file():
            return p
        return None
    p = models_dir(mode)
    return p if (p / MODELS_MANIFEST).is_file() else None


def available(mode: str = "sv") -> bool:
    """Cheap: two file lookups, no hashing."""
    return find_cli() is not None and find_models(mode) is not None


def dump_supported(cli: Path) -> bool:
    """Whether this trellis-cli can save its clean-up input and still write the model. Read from the binary itself:
    upstream's prebuilt downloads lack it, and without it `--dump-post` would stop before writing the model."""
    try:
        return DUMP_ENV.encode() in cli.read_bytes()
    except OSError:
        return False


# --- commands --------------------------------------------------------------------------------------------------------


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


def with_dump(command: list[str], dump: Path) -> list[str]:
    """The command with `--dump-post` added; the output GLB stays the last argument."""
    return [*command[:-1], "--dump-post", str(dump), command[-1]]


def replay_command(post_replay: Path, dump: Path, output: Path, faces: int, atlas: int) -> list[str]:
    """The clean-up from `dump`, aimed at `faces` triangles with an `atlas`-texel texture. `--no-remesh`: the dump holds
    the already remeshed surface written by the same run."""
    return [str(post_replay), str(dump), str(output), "--no-remesh", "--faces", str(int(faces)), "--atlas", str(int(atlas))]


def child_env(cli: Path, tmp: Path, cuda_device: int | None, dump: bool, base: dict[str, str] | None = None) -> dict[str, str]:
    """Only what the program needs: Windows and user folders (ENV_KEEP), PATH with the program's folder first, TEMP and
    TMP in the version's folder, the card pin, and the dump switch only when this run saves a dump."""
    src = os.environ if base is None else base
    upper = {k.upper(): v for k, v in src.items()}
    env = {k: upper[k] for k in ENV_KEEP if k in upper}
    env["PATH"] = os.pathsep.join([str(cli.parent), upper.get("PATH", "")]).rstrip(os.pathsep)
    env["TEMP"] = env["TMP"] = str(tmp)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if cuda_device is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(int(cuda_device))
    if dump:
        env[DUMP_ENV] = "1"
    return env


def _kill_tree(proc: Any) -> None:
    from . import jobs

    jobs.kill_process(proc)


def _no_window() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


# --- multi-view staging ----------------------------------------------------------------------------------------------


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


# --- facing ----------------------------------------------------------------------------------------------------------


def face_front(output: Path) -> None:
    """Turn the GLB trellis-cli wrote to face +Z, and the cameras saved in `<output>.svviews/` with it.
    Ported from AssetFurnace scripts/pixal3d_generate.py `face_front` (Apache-2.0), changed for VGAC."""
    turned = output.with_name(output.name + ".turning")
    turned.write_bytes(glb_turn.turn_glb(output.read_bytes()))
    os.replace(turned, output)
    cameras = output.with_suffix(".svviews") / "transforms.json"
    if cameras.is_file():
        cameras.write_text(json.dumps(glb_turn.turn_cameras(json.loads(cameras.read_text(encoding="utf-8"))), indent=2) + "\n",
                           encoding="utf-8")


# --- post-replay: Pixal3D's own clean-up at the game triangle count ----------------------------------------------------

# post-replay's frame -> the turned model's: a proper rotation (determinant +1), so winding and normals stay outward.
REPLAY_FRAME = np.array([[1.0, 0.0, 0.0],
                         [0.0, 0.0, -1.0],
                         [0.0, 1.0, 0.0]])
# The frame check asks which way round the clean-up fits the raw model best: the clean-up smooths tips off (about 1%)
# while a wrong half turn can miss by as little as 1.3%. Maps from the converted model's bounds to where the raw one
# would be after each mistake:
WRONG_FRAMES = {
    "turned round": np.array([-1.0, 1.0, -1.0]),
    "mirrored": np.array([-1.0, 1.0, 1.0]),
}
CLEAR_WIN = 0.8  # only a clear win counts: a symmetric model fits about as well either way round
FRAME_TOLERANCE = 0.03  # beyond this, whichever way round, the clean-up is not the raw model's shape
DUMP_HEADER_BYTES = 16  # i32 V, F, Mv, res; then V*3 f32 verts, F*3 i32 faces, Mv*3 i32 coords, Mv*6 f32 pbr6
INDEX_TYPES = {5121: "<u1", 5123: "<u2", 5125: "<u4"}


def dump_problem(dump: Path) -> str | None:
    """Why post-replay cannot read this dump, or None when its size matches its own header. post-replay exits 1 without
    printing anything when a read falls short, so this says what is wrong first."""
    try:
        size = dump.stat().st_size
        with dump.open("rb") as handle:
            header = handle.read(DUMP_HEADER_BYTES)
    except OSError as e:
        return f"{dump.name} cannot be read ({e})"
    if len(header) < DUMP_HEADER_BYTES:
        return f"{dump.name} is {size} bytes, too short for its header"
    vertices, faces, voxels, res = struct.unpack("<4i", header)
    if vertices <= 0 or faces <= 0 or voxels < 0 or res <= 0:
        return f"{dump.name} starts with V={vertices} F={faces} Mv={voxels} res={res}, which is not a clean-up dump"
    expected = DUMP_HEADER_BYTES + 12 * vertices + 12 * faces + 36 * voxels
    if size < expected:
        return f"{dump.name} is {size} bytes but its header needs {expected}: it was not written completely"
    return None


def smooth_normals(positions: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals shared by every vertex at the same position: post-replay splits vertices along UV
    seams with per-face normals, which renders faceted. Unit length; a vertex on no face keeps a zero normal."""
    positions = np.asarray(positions, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    corners = positions[faces]
    face_normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    extent = float(np.ptp(positions, axis=0).max()) if len(positions) else 1.0
    keys = np.round(positions / max(extent, 1e-12) * 1e6).astype(np.int64)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.reshape(-1)
    pooled = np.zeros((group.max() + 1 if len(group) else 0, 3))
    for k in range(3):
        np.add.at(pooled, group[faces[:, k]], face_normals)
    normals = pooled[group]
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.divide(normals, length, out=np.zeros_like(normals), where=length > 1e-20)


def frame_problem(raw_bounds: np.ndarray, out_bounds: np.ndarray, tolerance: float = FRAME_TOLERANCE) -> str | None:
    """Why the converted model does not sit where the raw model does, or None. Every bound is compared (sizes alone match
    after a wrong half turn); the model is wrong when turned round or mirrored it would fit clearly better."""
    raw, out = np.asarray(raw_bounds, float), np.asarray(out_bounds, float)
    size = float(np.ptp(raw, axis=0).max()) or 1.0

    def miss(bounds: np.ndarray) -> float:
        return float(np.abs(raw - bounds).max()) / size

    here = miss(out)
    for name, flip in WRONG_FRAMES.items():
        moved = np.sort(out * flip, axis=0)  # a flipped axis swaps its low and high
        if miss(moved) < CLEAR_WIN * here:
            return f"the clean-up's model fits {miss(moved):.1%} {name} against {here:.1%} as it is; its frame is wrong"
    if here > tolerance:
        return f"the clean-up's model sits {here:.1%} away from the raw model (allowed {tolerance:.1%})"
    return None


def _rows(binary: bytearray, document: dict[str, Any], index: int) -> np.ndarray:
    accessor = document["accessors"][index]
    if accessor.get("componentType") != glb_turn.FLOAT or accessor.get("type") != "VEC3" or "sparse" in accessor:
        raise ValueError(f"accessor {index} is not plain float VEC3 data")
    view = document["bufferViews"][accessor["bufferView"]]
    stride = view.get("byteStride", 12)
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    return np.ndarray((accessor["count"], 3), dtype="<f4", buffer=binary, offset=start, strides=(stride, 4))


def _indices(binary: bytes, document: dict[str, Any], index: int) -> np.ndarray:
    accessor = document["accessors"][index]
    view = document["bufferViews"][accessor["bufferView"]]
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    return np.frombuffer(binary, dtype=INDEX_TYPES[accessor["componentType"]], count=accessor["count"], offset=start).reshape(-1, 3)


def convert_replay_glb(data: bytes) -> bytes:
    """post-replay's GLB in the turned model's frame, smooth-shaded and stamped as facing front. Positions and normals
    are rewritten where they sit, so textures and materials are kept byte for byte."""
    document, binary = glb_turn.parse_glb(data)
    for node in document.get("nodes", []):
        if any(key in node for key in glb_turn.NODE_TRANSFORMS):
            raise ValueError("GLB has node transforms; expected post-replay's raw output")
    out = bytearray(binary)
    for mesh in document.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            attributes = primitive.get("attributes", {})
            if "POSITION" not in attributes or "indices" not in primitive:
                raise ValueError("expected an indexed mesh with positions")
            positions = _rows(out, document, attributes["POSITION"])
            moved = np.asarray(positions, dtype=np.float64) @ REPLAY_FRAME.T
            positions[:] = moved
            accessor = document["accessors"][attributes["POSITION"]]
            accessor["min"], accessor["max"] = moved.min(0).tolist(), moved.max(0).tolist()
            if "NORMAL" in attributes:
                faces = _indices(bytes(out), document, primitive["indices"])
                _rows(out, document, attributes["NORMAL"])[:] = smooth_normals(moved, faces)
    document.setdefault("asset", {"version": "2.0"}).setdefault("extras", {})[glb_turn.FACING_KEY] = glb_turn.FRONT
    return glb_turn.build_glb(document, bytes(out))


def _log_tail(*logs: Path, lines: int = 10) -> str:
    tail = []
    for p in logs:
        try:
            tail += p.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-lines:]
        except OSError:
            continue
    return "\n".join(tail)


def run_replay(post_replay: Path, dump: Path, raw_glb: Path, faces: int, atlas: int, env: dict[str, str], *,
               timeout_s: float = REPLAY_TIMEOUT_S, check_cancelled: Callable[[], None] | None = None,
               register_process: Callable[[Any], None] | None = None,
               popen: Callable[..., Any] = subprocess.Popen) -> dict[str, Any]:
    """Rerun Pixal3D's clean-up at `faces`, convert it, check it sits where the turned raw model does, and write it over
    `raw_glb`. Raises ReplayFailed (the raw model is left as it was) on any problem."""
    problem = dump_problem(dump)
    if problem:
        raise ReplayFailed(f"its clean-up input cannot be read: {problem}")
    replayed = raw_glb.with_name(raw_glb.stem + ".replay.glb")
    log = raw_glb.with_name(raw_glb.stem + ".replay.log")
    with log.open("wb") as fout:
        proc = popen(replay_command(post_replay, dump, replayed, faces, atlas), env=env, stdout=fout, stderr=subprocess.STDOUT,
                     creationflags=_no_window())
        if register_process is not None:
            register_process(proc)
        deadline = time.monotonic() + timeout_s
        try:
            while proc.poll() is None:
                if check_cancelled is not None:
                    check_cancelled()
                if time.monotonic() > deadline:
                    raise ReplayFailed(f"post-replay ran longer than {int(timeout_s)} s and was stopped")
                time.sleep(0.25)
        except BaseException:
            _kill_tree(proc)
            raise
    if proc.returncode != 0 or not replayed.is_file():
        raise ReplayFailed(f"post-replay exited with code {proc.returncode}: {_log_tail(log) or '(no output)'}")
    try:
        converted = convert_replay_glb(replayed.read_bytes())
        problem = frame_problem(glb_turn.glb_bounds(raw_glb.read_bytes()), glb_turn.glb_bounds(converted))
    except (ValueError, KeyError, IndexError, struct.error) as e:
        raise ReplayFailed(f"post-replay's model could not be read ({e})") from e
    finally:
        replayed.unlink(missing_ok=True)
    if problem:
        raise ReplayFailed(problem)
    tmp = raw_glb.with_name(raw_glb.name + ".replaying")
    tmp.write_bytes(converted)
    os.replace(tmp, raw_glb)
    return {"route": "post-replay", "faces_requested": int(faces), "atlas": int(atlas),
            "triangles": glb_turn.triangle_count(converted)}


def _write_base_colour(glb: Path, dest: Path) -> bool:
    """The GLB's own base colour picture as a PNG at `dest`; False when it has none."""
    got = glb_turn.base_colour_image(glb.read_bytes())
    if got is None:
        return False
    with Image.open(io.BytesIO(got[0])) as im:
        im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB").save(dest)
    return True


# --- the run ---------------------------------------------------------------------------------------------------------


def run_native(image: Path | str, output_glb: Path | str, *, views: dict[str, Path | str] | None = None,
               seed: int = 42, res: int = DEFAULT_RES, fov_deg: float | None = None, gss: float = DEFAULT_GSS,
               cuda_device: int | None = None, target_faces: int | None = None, atlas: int = 2048,
               timeout_s: float = RUN_TIMEOUT_S,
               progress_cb: Callable[[float, str], None] | None = None,
               check_cancelled: Callable[[], None] | None = None,
               register_process: Callable[[Any], None] | None = None,
               popen: Callable[..., Any] = subprocess.Popen) -> dict[str, Any]:
    """Run trellis-cli single-view (`sv`) or multi-view (`mv`: front + back, or four views), turn the model to face +Z,
    then bring it to `target_faces` with post-replay when the program supports it."""
    cli = find_cli()
    use_mv = bool(views) and len(views or {}) >= 2 and find_models("mv") is not None
    mode = "mv" if use_mv else "sv"
    models = find_models(mode)
    if cli is None or models is None:
        raise FileNotFoundError(
            "Native Pixal3D (trellis-cli.exe and its weights) is not installed. Get it in the \"Is everything ready?\" box "
            "(Pixal3D native), or set VGAC_PIXAL3D_CLI and VGAC_PIXAL3D_MODELS."
        )
    out_glb = Path(output_glb)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_glb.parent / "pixal3d_native_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    fov_rad = math.radians(float(fov_deg)) if fov_deg is not None else DEFAULT_FOV_RAD
    if use_mv and views is not None:
        views_dir = stage_views(views, out_glb.parent / "mv_views", fov_rad=fov_rad)
        cmd = build_mv_command(cli, models, views_dir, out_glb, seed=seed, res=res, gss=gss)
    else:
        cmd = build_sv_command(cli, models, Path(image), out_glb, seed=seed, res=res, fov_rad=fov_rad, gss=gss)
    post_replay = find_post_replay(cli)
    dump = out_glb.with_suffix(DUMP_SUFFIX) if target_faces and post_replay is not None and dump_supported(cli) else None
    if dump is not None:
        cmd = with_dump(cmd, dump)
    env = child_env(cli, tmp, cuda_device, dump is not None)

    out_log = out_glb.with_suffix(".out.log")
    err_log = out_glb.with_suffix(".err.log")
    watch = BackendWatch()
    t0 = time.monotonic()
    deadline = t0 + timeout_s

    with out_log.open("wb") as fout, err_log.open("wb") as ferr:
        proc = popen(cmd, env=env, stdout=fout, stderr=ferr, creationflags=_no_window())
        try:
            from . import job_object

            job_object.assign_process(proc)
            if register_process is not None:
                register_process(proc)
            pos = {err_log: 0, out_log: 0}
            while proc.poll() is None:
                if check_cancelled is not None:
                    check_cancelled()
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Pixal3D native ran longer than {int(timeout_s // 60)} minutes and was stopped.")
                for log_path in (err_log, out_log):
                    try:
                        text = log_path.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        continue
                    if len(text) <= pos[log_path]:
                        continue
                    chunk, pos[log_path] = text[pos[log_path]:], len(text)
                    for line in chunk.splitlines():
                        watch.feed(line)
                        m = _STAGE_RE.search(line)
                        if m and progress_cb is not None:
                            stage_n = int(m.group(1))
                            progress_cb(min(0.9, 0.1 + 0.13 * stage_n), f"Pixal3D native [{stage_n}/6]: {m.group(2).strip()[:60]}")
                time.sleep(0.5)
        except BaseException:
            _kill_tree(proc)
            raise

    elapsed = round(time.monotonic() - t0, 1)
    if proc.returncode != 0 or not out_glb.is_file():
        raise RuntimeError(f"Pixal3D native failed (exit {proc.returncode}) after {elapsed}s:\n{_log_tail(err_log, out_log)}")

    face_front(out_glb)
    base_png = out_glb.with_name(out_glb.stem + "_base.png")
    svviews = out_glb.with_suffix(".svviews")

    if not target_faces:
        decimation: dict[str, Any] = {"route": "prep", "why": "no triangle target was given"}
    elif post_replay is None:
        decimation = {"route": "prep", "why": "this install has no post-replay program"}
    elif dump is None:
        decimation = {"route": "prep", "why": "this trellis-cli cannot save its clean-up input"}
    elif not dump.is_file():
        decimation = {"route": "prep", "why": "trellis-cli wrote no clean-up input"}
    else:
        if progress_cb is not None:
            progress_cb(0.92, f"Pixal3D clean-up at {int(target_faces):,} triangles")
        try:
            decimation = run_replay(post_replay, dump, out_glb, int(target_faces), int(atlas), env,
                                    check_cancelled=check_cancelled, register_process=register_process, popen=popen)
            # The run's own base colour belongs to the full model's UVs; the replayed model carries its own.
            base_png.unlink(missing_ok=True)
            try:
                _write_base_colour(out_glb, base_png)
            except (OSError, ValueError) as e:
                decimation["base_colour_error"] = str(e)[:200]
        except ReplayFailed as e:
            decimation = {"route": "prep", "why": f"post-replay did not finish: {str(e)[:300]}"}
    if dump is not None:
        dump.unlink(missing_ok=True)  # about 230 MB; only post-replay reads it
    shutil.rmtree(tmp, ignore_errors=True)

    return {
        "glb": out_glb,
        "base_color": base_png if base_png.is_file() else None,
        "svviews": svviews if svviews.is_dir() else None,
        "elapsed_s": elapsed,
        "fov_deg": round(math.degrees(fov_rad), 2),
        "gpu_confirmed": watch.gpu_seen,
        "mode": mode,
        "facing": glb_turn.FRONT,
        "decimation": decimation,
    }
