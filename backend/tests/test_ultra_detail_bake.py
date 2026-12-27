"""The Ultra Detail sculpt as the normal-map bake source (vgac/blender/prep.py --detail-source, rebake.py normal_source).

prep.py on a plain low-poly sphere with a flat normal map, once alone and once with a bumpy dense sphere as the detail
source. The sculpt is written in the input GLB's own coordinates (as the node writes it), and prep turns and scales the
model on the way, so a sculpt that did not follow those moves would miss the model and bake nothing. With it, the normal
map carries the bumps, every texel is reached, and the exported model is the same game mesh (the sculpt is never in it).
"""
from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from test_great_assets_laneb import BACKEND, _blender


def _sphere_with_uvs(trimesh, subdivisions: int, bumps: float = 0.0):
    s = trimesh.creation.icosphere(subdivisions=subdivisions, radius=0.5)
    v = np.asarray(s.vertices, dtype=np.float64)
    if bumps:
        n = v / np.linalg.norm(v, axis=1, keepdims=True)
        v = v + n * bumps * (np.sin(v[:, 0] * 40) * np.sin(v[:, 1] * 40) * np.sin(v[:, 2] * 40))[:, None]
    d = v / np.linalg.norm(v, axis=1, keepdims=True)
    uv = np.stack([0.5 + np.arctan2(d[:, 0], d[:, 2]) / (2 * np.pi), 0.5 + np.arcsin(np.clip(d[:, 1], -1, 1)) / np.pi], 1)
    return v + [0.3, 0.9, -0.2], np.asarray(s.faces), uv  # off the origin, as a builder's model can be


def _run(tmp_path, with_detail: bool, bumps: float = 0.012, detail_scale: float = 1.0):
    exe = _blender()
    if not exe:
        pytest.skip("Blender not installed")
    trimesh = pytest.importorskip("trimesh")
    from PIL import Image

    verts, faces, uv = _sphere_with_uvs(trimesh, 3)
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(np.full((64, 64, 3), 160, np.uint8)))
    src = tmp_path / "low.glb"
    trimesh.Trimesh(verts, faces, visual=trimesh.visual.TextureVisuals(uv=uv, material=mat), process=False).export(src)
    maps = {"base_color": tmp_path / "base_color.png", "normal": tmp_path / "normal.png"}
    Image.fromarray(np.full((64, 64, 3), 160, np.uint8)).save(maps["base_color"])
    Image.fromarray(np.tile(np.array([128, 128, 255], np.uint8), (64, 64, 1))).save(maps["normal"])
    maps_json = tmp_path / "maps.json"
    maps_json.write_text(json.dumps({k: str(p) for k, p in maps.items()}), encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    out = out_dir / "prep.glb"
    args = [exe, "-b", "--factory-startup", "--python", str(BACKEND / "vgac" / "blender" / "prep.py"), "--", str(src), str(out),
            "ball", "--size", "1.6", "--yaw", "90", "--maps", str(maps_json), "--tex", "256", "--category", "prop_rigid"]
    if with_detail:
        dv, df, _ = _sphere_with_uvs(trimesh, 6, bumps=bumps)
        dv = dv * detail_scale
        detail = tmp_path / "ultra_detail.glb"
        trimesh.Trimesh(dv, df, process=False).export(detail)
        args += ["--detail-source", str(detail)]
    subprocess.run(args, check=True, capture_output=True, timeout=600)
    report = json.loads((out_dir / "prep_report.json").read_text())
    normal = None
    if report.get("rebaked") and report.get("rebake_maps", {}).get("normal"):
        normal = np.asarray(Image.open(report["rebake_maps"]["normal"]).convert("RGB"), np.float64)
    return report, normal


def test_the_sculpt_bakes_its_bumps_into_the_normal_map_and_stays_out_of_the_model(tmp_path):
    runs = {}
    for name, kw in (("plain", {"with_detail": False}), ("bumpy", {"with_detail": True}),
                     ("smooth", {"with_detail": True, "bumps": 0.0}), ("off", {"with_detail": True, "detail_scale": 0.7})):
        (tmp_path / name).mkdir()
        runs[name] = _run(tmp_path / name, **kw)
    plain, (detail, detail_normal) = runs["plain"][0], runs["bumpy"]
    assert plain["rebaked"] is False  # nothing changed the surface: the mesh step's maps are kept
    assert detail["rebaked"] is True and "ultra_detail" in detail["rebake_reason"] and detail["normal_from_detail"] is True
    assert detail["detail_source_faces"] > 10 * detail["triangles"]
    assert detail["triangles"] == plain["triangles"]  # the game mesh is the same; the sculpt is not exported
    # The sculpt lies on the turned and scaled model: nearly every texel's ray reaches it (measured 0.035; a sculpt at 0.7
    # times the size, which does not lie on the model, leaves 0.95 unreached).
    assert detail["rebake_unreached_detail"]["share"] < 0.1
    assert runs["off"][0]["rebake_unreached_detail"]["share"] > 0.5

    def spread(n):
        return float(np.std(n[..., 0]) + np.std(n[..., 1]))

    # The bumps are what the normal map carries: a smooth dense sphere bakes an almost flat map (measured 0.1), the
    # bumpy one a strongly varied one (measured 37.8).
    assert spread(runs["smooth"][1]) < 2.0 and spread(detail_normal) > 10.0
