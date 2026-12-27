# Ported from AssetFurnace (image-to-3dlab), https://github.com/Bingeljell/image-to-3dlab, Apache-2.0; changed for VGAC.
#
# Sources: image_to_3dlab/afultradetail_torch.py (shibboleth_check, remnant_parts, the missing-file check) and
# image_to_3dlab/ultradetail_mlx.py (the two modes). Changed for VGAC: the weights folder is passed in by the caller
# (VGAC keeps it in its own local/models/ultra-detail, never in a ComfyUI model folder), and the AssetFurnace models-home
# lookup, licence policy, provenance sidecar and MLX route are left out.

"""Ultra Detail helpers that need no torch: the modes, the weight-file check and the refine-only key gate.

Ultra Detail refines a builder's starter mesh into a dense sculpt with the refine stage of Direct3D-V3 1.1 (MIT),
conditioned on the front picture through Meta's DINOv3 ViT-H/16+ encoder. Only the refine transformer is ever loaded:
the VecShape and Qwen-Image parts of Direct3D-V3 are never downloaded or read, and shibboleth_check refuses a checkpoint
that carries any of their tensors.

Kept free of torch so the VGAC backend tests (which have no torch) can import it straight from this folder.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

PORT_NAME = "afultradetail_torch"
CANONICAL_IDENTITY = "wushuang98/Direct3D-V3-1.1"
ENCODER_DIR = "dinov3-vith16plus"
DECODER_CHUNK = 8192  # patches per chunk in the pixel-attention decoder's per-patch passes (AssetFurnace BFG_CHUNK)
MAX_TOKENS = 180_000  # AssetFurnace's default cap on occupied patches; the voxelizer shrinks the mesh to fit under it

_FORBIDDEN_KEY_MARKERS = ("vecshape", "qwen", "cam_decoder", "cam_token")
_REQUIRED_KEY_MARKERS = (".blocks.0.attn1.to_q.weight", ".decoder.final_layer.linear.weight")


@dataclass(frozen=True)
class Mode:
    name: str
    resolution: int
    steps: int
    window_size: int  # 0: the model's own window
    cfg: float
    weights_subdir: str

    @property
    def checkpoint_name(self) -> str:
        return f"shape_transformers_{self.resolution}.safetensors"

    @property
    def config_name(self) -> str:
        return f"shape_transformers_{self.resolution}_config.json"


# AssetFurnace's two modes (ultradetail_mlx.MODES). The worker uses each mode's own steps, guidance and window.
MODES: dict[str, Mode] = {
    "fast": Mode("fast", 512, 15, 0, 4.0, "mlx-512"),
    "best": Mode("best", 1024, 15, 32, 4.0, "mlx-1024"),
}
DEFAULT_MODE = "best"


def get_mode(name: str = DEFAULT_MODE) -> Mode:
    key = (name or DEFAULT_MODE).strip().lower()
    if key not in MODES:
        raise ValueError(f"unknown Ultra Detail mode {name!r} (expected one of {tuple(MODES)})")
    return MODES[key]


def weight_paths(weights_dir: Path | str, mode: str = DEFAULT_MODE) -> dict[str, Path]:
    """The files one mode reads, under `weights_dir` (the folder holding mlx-1024, mlx-512 and dinov3-vith16plus)."""
    spec = get_mode(mode)
    root = Path(weights_dir)
    model_dir = root / spec.weights_subdir
    return {"root": root, "model_dir": model_dir, "checkpoint": model_dir / spec.checkpoint_name,
            "config": model_dir / spec.config_name, "encoder_dir": root / ENCODER_DIR}


def missing_files(weights_dir: Path | str, mode: str = DEFAULT_MODE) -> list[str]:
    """Plain descriptions of the files `mode` needs that are not in `weights_dir` (empty when all are there)."""
    p = weight_paths(weights_dir, mode)
    missing = []
    for label, path in (("refine weights", p["checkpoint"]), ("refine config", p["config"]),
                        ("DINOv3 encoder weights", p["encoder_dir"] / "model.safetensors"),
                        ("DINOv3 encoder config", p["encoder_dir"] / "config.json")):
        if not path.is_file():
            missing.append(f"Ultra Detail {mode} {label} not found ({path})")
    return missing


def shibboleth_check(keys: Iterable[str], prefix: str | None = None) -> list[str]:
    """The sorted tensor keys of a checkpoint that carries only the MIT refine-only tensors.

    Raises ValueError when a VecShape, Qwen or camera tensor is present, or when the refine transformer's structural
    tensors are missing (a different or damaged file)."""
    key_list = sorted(str(k) for k in keys)
    if not key_list:
        raise ValueError("checkpoint has no tensor keys")
    lowered = [k.lower() for k in key_list]
    for marker in _FORBIDDEN_KEY_MARKERS:
        bad = [k for k, lk in zip(key_list, lowered, strict=True) if marker in lk]
        if bad:
            raise ValueError(f"checkpoint failed the {PORT_NAME} gate: unexpected {marker!r} tensor ({bad[0]})")
    if prefix is not None:
        key_list = [k for k in key_list if k.startswith(prefix)]
        if not key_list:
            raise ValueError(f"checkpoint has no tensors under prefix {prefix!r}")
    for suffix in _REQUIRED_KEY_MARKERS:
        if not any(k.endswith(suffix) for k in key_list):
            raise ValueError(f"checkpoint missing expected refine tensor ending in {suffix!r}")
    return key_list


def remnant_parts(component_counts: Iterable[int], *, min_fraction: float = 0.005, min_faces: int = 100) -> list[int]:
    """Indices of the mesh parts large enough to keep after dropping floating specks (the largest part always stays)."""
    counts = [int(c) for c in component_counts]
    if not counts:
        return []
    largest = max(counts)
    threshold = max(min_faces, int(largest * min_fraction))
    kept = [i for i, c in enumerate(counts) if c >= threshold]
    return kept or [counts.index(largest)]


def to_source_frame(points, center, factor: float):
    """Refined-mesh vertices (the model's [-0.5, 0.5] cube) back in the starter mesh's own coordinates.

    The voxelizer moved the starter mesh by -center and scaled it by `factor` into the model's [-1, 1] space; the
    marching cubes give the surface in [-0.5, 0.5], half that. AssetFurnace hands the sculpt on in the model's cube and
    re-fits it by bounding box later; VGAC undoes the exact move here so the sculpt lies on the starter mesh and can be
    baked onto the game mesh directly. Works on numpy arrays (any array with broadcasting)."""
    return points * (2.0 / float(factor)) + center
