"""Unit tests for P2.3 (hero_face), P2.4 (soft_tissue + Unity glTFast setting), and P2.6 API."""

from __future__ import annotations

import json

import numpy as np
from PIL import Image
import pytest

from vgac import hero_face, main, soft_tissue


def test_hero_face_crop_and_liner_shrink(tmp_path):
    box = hero_face.head_crop_box((400, 100, 600, 300), (1024, 1024))
    # Square crop, padded by 1.3x (260 px), shifted down by 0.05*200=10 px
    assert box[2] - box[0] == box[3] - box[1] == 260
    assert box[0] >= 0 and box[1] >= 0 and box[2] <= 1024 and box[3] <= 1024

    img_p = tmp_path / "char.png"
    Image.new("RGBA", (1024, 1024), (100, 150, 200, 255)).save(img_p)
    out = hero_face.crop_head(img_p, (400, 100, 600, 300), tmp_path / "head.png")
    assert out["size"] == [260, 260]
    assert Image.open(out["path"]).size == (260, 260)

    pts = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    shrunk = hero_face.shrink_liner_vertices(pts, np.zeros(3), shrink=0.04)
    assert np.allclose(shrunk, pts * 0.96)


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
