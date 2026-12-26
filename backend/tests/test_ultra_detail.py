"""Unit tests for P2.2 Ultra Detail bridge (vgac.ultra_detail)."""

from __future__ import annotations

from pathlib import Path

import pytest

from vgac import reference, ultra_detail


def test_build_command_shape():
    cmd = ultra_detail.build_command(
        Path("python.exe"), Path("ultra_detail_generate.py"),
        Path("in.glb"), Path("front.png"), Path("out.glb"),
        mode="best", steps=15, cfg=4.0, seed=42, target_faces=40000,
    )
    assert "--engine" in cmd and "torch" in cmd
    assert "--mode" in cmd and "best" in cmd
    assert "--target-faces" in cmd and "40000" in cmd

    with pytest.raises(ValueError):
        ultra_detail.build_command(Path("p"), Path("s"), Path("i"), Path("img"), Path("o"), mode="nope")


def test_ultra_detail_prep_knob_validates():
    v = reference.validate_params("prep", {"ultra_detail": True}, "humanoid")
    assert v["ultra_detail"] is True
