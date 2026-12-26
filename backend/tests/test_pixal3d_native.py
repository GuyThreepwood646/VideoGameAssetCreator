"""Unit tests for P2.1 native Pixal3D runner (vgac.pixal3d_native)."""

from __future__ import annotations

from pathlib import Path

import pytest

from vgac import pixal3d_native, reference


def test_backend_watch_accepts_gpu_and_aborts_on_cpu_fallback():
    ok = pixal3d_native.BackendWatch()
    ok.feed("ggml_cuda_init: found 1 CUDA devices (Total VRAM: 10239 MiB):")
    ok.feed("[trellis] using CUDA0: NVIDIA GeForce RTX 3080 (10239 MB) [auto]")
    ok.feed("load_backend: loaded CPU backend")  # fine AFTER GPU was confirmed
    assert ok.gpu_seen is True

    bad = pixal3d_native.BackendWatch()
    with pytest.raises(pixal3d_native.CpuFallbackError):
        bad.feed("load_backend: loaded CPU backend")


def test_build_sv_command_shape():
    cmd = pixal3d_native.build_sv_command(
        Path("trellis-cli.exe"), Path("models/pixal3d-sv"), Path("in.png"), Path("out.glb"),
        seed=7, res=1024, fov_rad=0.34906585, gss=10.0,
    )
    assert cmd[0] == "trellis-cli.exe"
    assert "--sv-image" in cmd and "in.png" in cmd
    assert "--pixal3d-weights" in cmd and "sv" in cmd
    assert "--seed" in cmd and "7" in cmd
    assert cmd[-1] == "out.glb"


def test_pixal3d_native_is_valid_mesh_builder():
    assert "pixal3d_native" in reference.MESH_BUILDERS
    v = reference.validate_params("mesh", {"builder": "pixal3d_native"}, "humanoid")
    assert v["builder"] == "pixal3d_native"


def test_stage_views_and_mv_command(tmp_path):
    import json
    from PIL import Image

    for name, color in (("front", (200, 40, 40, 255)), ("back", (40, 40, 200, 255))):
        im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        for x in range(32, 96):
            for y in range(16, 112):
                im.putpixel((x, y), color)
        im.save(tmp_path / f"{name}.png")

    staged = pixal3d_native.stage_views({"front": tmp_path / "front.png", "back": tmp_path / "back.png"}, tmp_path / "mv")
    assert (staged / "view_000.png").is_file()
    assert (staged / "view_180.png").is_file()
    rig = json.loads((staged / "transforms.json").read_text())
    assert len(rig["frames"]) == 2
    assert [f["file_path"] for f in rig["frames"]] == ["view_000.png", "view_180.png"]

    cmd = pixal3d_native.build_mv_command(Path("trellis-cli.exe"), Path("models/mv"), staged, Path("out.glb"), seed=9)
    assert "--views" in cmd and "--pixal3d-weights" in cmd and "mv" in cmd
