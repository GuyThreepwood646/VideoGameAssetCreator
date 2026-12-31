"""Unit tests for P2.4 (soft_tissue + Unity glTFast setting), and P2.6 API."""

from __future__ import annotations

import json

import numpy as np
import pytest

from vgac import main, soft_tissue


def test_soft_tissue_sidecar_and_presets(tmp_path):
    spots = [{"name": "belly", "centre": [0.0, 1.0, 0.1], "radius": 0.12, "kind": "flesh", "softness": 0.6}]
    p = soft_tissue.write_spots_sidecar(spots, tmp_path / "char.soft.json")
    data = json.loads(p.read_text())
    assert data["schema_version"] == 1 and len(data["spots"]) == 1

    # Preset "off" or empty spots is a safe no-op
    res = soft_tissue.apply_soft_motion(tmp_path / "in.glb", tmp_path / "out.glb", spots, preset="off")
    assert res["applied"] is False

    with pytest.raises(ValueError):
        soft_tissue.apply_soft_motion(tmp_path / "in.glb", tmp_path / "out.glb", spots, preset="invalid")


def test_unity_settings_import_format_validation():
    s_fbx = main._unity_settings(main.UnitySettingsIn(folder="VGAC", import_format="fbx"))
    assert s_fbx["import_format"] == "fbx"
    s_glb = main._unity_settings(main.UnitySettingsIn(folder="VGAC", import_format="glb_gltfast"))
    assert s_glb["import_format"] == "glb_gltfast"
    with pytest.raises(main.HTTPException):
        main._unity_settings(main.UnitySettingsIn(folder="VGAC", import_format="usd"))
