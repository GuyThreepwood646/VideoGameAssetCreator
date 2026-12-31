"""The files the albedo bake reads (torch-free, so the node can check its inputs before anything heavy loads)."""

from __future__ import annotations

from pathlib import Path

TEXTURE_DIR = "texture_transformers_1024"
WEIGHT_FILES = (f"{TEXTURE_DIR}/config.json", f"{TEXTURE_DIR}/model.safetensors")
ENCODER_FILES = ("config.json", "model.safetensors", "preprocessor_config.json")


def missing_files(weights_dir: Path | str, encoder_dir: Path | str) -> list[str]:
    weights, encoder = Path(weights_dir), Path(encoder_dir)
    return ([f"albedo model file missing: {weights / f}" for f in WEIGHT_FILES if not (weights / f).is_file()]
            + [f"picture encoder file missing: {encoder / f}" for f in ENCODER_FILES if not (encoder / f).is_file()])
