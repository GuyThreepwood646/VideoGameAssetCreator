"""Unit tests for post-P2 modules and wired endpoints:
- leg_check (quadruped leg separation)
- print_export (.3MF / .STL)
- glb_compress (JPEG / WebP / drop_surface_maps)
- roblox_export (studs scale, PNG conversion, loose ORM split, tri checks)
- job_object (Windows Job Object guard)
- Unity glTFast direct GLB copy in stages/export.py
- FastAPI route registration for all new endpoints
"""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from PIL import Image

from vgac import glb_compress, job_object, leg_check, print_export, roblox_export
from vgac.stages import export as export_stage


def _make_textured_glb(*, with_normal: bool = True, with_mr: bool = True, size: int = 128) -> bytes:
    """Build a valid GLB with a noisy PNG baseColor (+ optional normal & metallicRoughness maps)."""
    rng = np.random.default_rng(42)
    base_img = Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8), "RGB")
    buf_base = io.BytesIO()
    base_img.save(buf_base, "PNG")
    base_bytes = buf_base.getvalue()

    mesh = trimesh.creation.box(extents=(1.0, 1.8, 0.5))
    # Give box simple UVs so trimesh writes a textured glTF
    uv = np.zeros((len(mesh.vertices), 2), dtype=np.float32)
    uv[:, 0] = (mesh.vertices[:, 0] + 0.5)
    uv[:, 1] = (mesh.vertices[:, 1] + 0.9) / 1.8
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=base_img)
    raw_glb = mesh.export(file_type="glb")

    doc, binary = glb_compress.parse_glb(raw_glb)
    # Ensure base image is PNG
    if not doc.get("images"):
        raise RuntimeError("expected trimesh to embed baseColor image")

    extra = bytearray(binary)

    def _add_png_image(arr: np.ndarray) -> int:
        bio = io.BytesIO()
        Image.fromarray(arr, "RGB").save(bio, "PNG")
        payload = bio.getvalue()
        extra.extend(b"\x00" * (-len(extra) % 4))
        offset = len(extra)
        extra.extend(payload)
        bv_idx = len(doc["bufferViews"])
        doc["bufferViews"].append({"buffer": 0, "byteOffset": offset, "byteLength": len(payload)})
        img_idx = len(doc["images"])
        doc["images"].append({"bufferView": bv_idx, "mimeType": "image/png"})
        tex_idx = len(doc["textures"])
        doc["textures"].append({"source": img_idx})
        return tex_idx

    mat = doc["materials"][0]
    if with_normal:
        n_arr = np.full((size, size, 3), [128, 128, 255], dtype=np.uint8)
        n_arr[:, :, 0] = rng.integers(100, 156, (size, size), dtype=np.uint8)
        mat["normalTexture"] = {"index": _add_png_image(n_arr)}
    if with_mr:
        mr_arr = np.zeros((size, size, 3), dtype=np.uint8)
        mr_arr[:, :, 1] = 180  # roughness (G)
        mr_arr[:, :, 2] = 40   # metallic (B)
        mat.setdefault("pbrMetallicRoughness", {})["metallicRoughnessTexture"] = {"index": _add_png_image(mr_arr)}

    doc["buffers"] = [{"byteLength": len(extra)}]
    return glb_compress.build_glb(doc, bytes(extra))


# ---------------------------------------------------------------- leg_check

def test_leg_check_passes_separated_and_fails_fused(tmp_path: Path):
    # Side view: body across top, two separated legs reaching bottom
    sep = np.zeros((200, 200, 4), dtype=np.uint8)
    sep[40:100, 30:170, 3] = 255      # body
    sep[100:190, 40:65, 3] = 255      # front leg
    sep[100:190, 135:160, 3] = 255    # hind leg
    p_sep = tmp_path / "sep.png"
    Image.fromarray(sep, "RGBA").save(p_sep)

    m_side, probs_side = leg_check.check_cutout(p_sep, view="side")
    assert probs_side == []
    assert m_side["open_under_body"] >= leg_check.MIN_OPEN_SIDE

    _, probs_front = leg_check.check_cutout(p_sep, view="front")
    assert probs_front == []

    # Fused block from top to bottom
    fused = np.zeros((200, 200, 4), dtype=np.uint8)
    fused[40:190, 40:160, 3] = 255
    p_fused = tmp_path / "fused.png"
    Image.fromarray(fused, "RGBA").save(p_fused)

    _, probs_fused_side = leg_check.check_cutout(p_fused, view="side")
    _, probs_fused_front = leg_check.check_cutout(p_fused, view="front")
    assert len(probs_fused_side) >= 1
    assert len(probs_fused_front) >= 1


# ---------------------------------------------------------------- print_export

def test_print_export_3mf_and_stl(tmp_path: Path):
    main_box = trimesh.creation.icosphere(subdivisions=3, radius=0.5)  # 1280 faces
    speck = trimesh.creation.box(extents=(0.01, 0.01, 0.01))           # 12 faces
    speck.apply_translation([2.0, 0.0, 0.0])
    combined = trimesh.util.concatenate([main_box, speck])
    src = tmp_path / "hero.glb"
    combined.export(str(src))

    out_3mf = tmp_path / "hero.3mf"
    rep_3mf = print_export.export_for_3dprint(src, out_3mf, height_mm=120.0, fmt="3mf")
    assert out_3mf.is_file()
    assert rep_3mf.parts_total == 2
    assert rep_3mf.parts_kept == 1
    assert rep_3mf.parts_dropped == 1
    assert abs(rep_3mf.dimensions_mm[2] - 120.0) < 1e-2
    assert abs(rep_3mf.z_min_mm) < 1e-3
    assert rep_3mf.watertight is True
    assert rep_3mf.volume_cm3 > 0
    assert "edges" in rep_3mf.to_dict()
    with zipfile.ZipFile(out_3mf) as zf:
        names = set(zf.namelist())
        assert {"[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"} <= names

    out_stl = tmp_path / "hero.stl"
    rep_stl = print_export.export_for_3dprint(src, out_stl, height_mm=100.0, fmt="stl")
    assert out_stl.is_file()
    assert abs(rep_stl.dimensions_mm[2] - 100.0) < 1e-2


# ---------------------------------------------------------------- glb_compress

def test_glb_compress_jpeg_and_drop_surface_maps(tmp_path: Path):
    raw = _make_textured_glb(with_normal=True, with_mr=True, size=128)
    src = tmp_path / "in.glb"
    src.write_bytes(raw)

    out_jpg = tmp_path / "out_jpg.glb"
    res = glb_compress.compress_glb(src, out_jpg, fmt="jpeg", quality=80, max_size=128)
    assert out_jpg.is_file()
    assert res["after_bytes"] < res["before_bytes"]
    doc, _ = glb_compress.parse_glb(out_jpg.read_bytes())
    assert any(img.get("mimeType") == "image/jpeg" for img in doc["images"])

    out_flat = tmp_path / "out_flat.glb"
    glb_compress.compress_glb(src, out_flat, fmt="jpeg", quality=85, drop_surface_maps=True, roughness=0.7)
    doc_flat, _ = glb_compress.parse_glb(out_flat.read_bytes())
    mat = doc_flat["materials"][0]
    assert "normalTexture" not in mat
    assert "metallicRoughnessTexture" not in mat["pbrMetallicRoughness"]
    assert mat["pbrMetallicRoughness"]["metallicFactor"] == 0.0
    assert mat["pbrMetallicRoughness"]["roughnessFactor"] == pytest.approx(0.7)
    assert len(doc_flat["images"]) == 1


# ---------------------------------------------------------------- roblox_export

def test_roblox_export_scales_splits_and_writes_folder(tmp_path: Path):
    raw = _make_textured_glb(with_normal=True, with_mr=True, size=64)
    src = tmp_path / "prop.glb"
    src.write_bytes(raw)

    out_dir = tmp_path / "roblox_out"
    summary = roblox_export.export_for_roblox(src, out_dir, kind="prop", height_studs=6.0)
    assert summary["passed"] is True
    assert summary["size_studs"] is not None
    assert abs(summary["size_studs"][1] - 6.0) < 0.05
    assert (out_dir / "model.glb").is_file()
    assert (out_dir / "check.json").is_file()
    assert (out_dir / "HOW-TO-IMPORT.txt").is_file()
    assert {"color.png", "normal.png", "roughness.png", "metalness.png"} <= set(summary["maps"])

    # Re-exporting a Roblox copy must be refused
    with pytest.raises(roblox_export.RobloxExportError):
        roblox_export.export((out_dir / "model.glb").read_bytes())


# ---------------------------------------------------------------- job_object

def test_job_object_assign_process():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.2)"])
    try:
        ok = job_object.assign_process(proc)
        if sys.platform == "win32":
            assert isinstance(ok, bool)
        else:
            assert ok is False
    finally:
        proc.wait(timeout=5)


# ---------------------------------------------------------------- glTFast Unity copy

def test_unity_gltfast_direct_copy(tmp_path: Path):
    proj = tmp_path / "UnityProj"
    (proj / "Assets").mkdir(parents=True)
    (proj / "Packages").mkdir()
    (proj / "Packages" / "manifest.json").write_text('{"dependencies": {"com.unity.cloud.gltfast": "6.19.0"}}')
    glb = tmp_path / "hero.glb"
    glb.write_bytes(b"glTF\x02\x00\x00\x00")

    recorded: dict = {}

    class DummySC:
        project = SimpleNamespace(
            unity_project_path=str(proj),
            unity_settings={"import_format": "glb_gltfast", "folder": "VGAC"},
        )
        asset = SimpleNamespace(category="humanoid", folder_id=None)
        settings = SimpleNamespace(unity_project="", unity_exe="")
        version = SimpleNamespace(id="v1", metrics={}, files={})
        dir = tmp_path
        db = None

        def file(self, key: str):
            return glb if key == "glb" else None

        def set_metrics(self, **kw):
            recorded.update(kw)

    asyncio.run(export_stage.import_into_project(DummySC(), "hero_12345678", {}))
    dest = proj / "Assets" / "VGAC" / "hero_12345678" / "hero_12345678.glb"
    assert dest.is_file()
    assert recorded["unity_project_import"]["ok"] is True
    assert recorded["unity_project_import"]["format"] == "glb_gltfast"

    # without the package Unity would ignore the file: nothing is copied and the outcome says why
    dest.unlink()
    (proj / "Packages" / "manifest.json").write_text('{"dependencies": {}}')
    recorded.clear()
    asyncio.run(export_stage.import_into_project(DummySC(), "hero_12345678", {}))
    assert not dest.exists()
    assert recorded["unity_project_import"]["ok"] is False
    assert "glTFast" in recorded["unity_project_import"]["error"]


# ---------------------------------------------------------------- FastAPI route registration & provenance policy

def test_soft_tissue_suggest_and_mirror(tmp_path: Path):
    from vgac import soft_tissue

    # Build a humanoid-proportioned mesh with a protruding belly (+Z around t=0.55)
    body = trimesh.creation.cylinder(radius=0.14, height=1.8, sections=24)
    # trimesh cylinder is Z-aligned; rotate to Y-up and ground at Y=0
    body.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0]))
    body.apply_translation([0.0, 0.9, 0.0])
    belly = trimesh.creation.icosphere(subdivisions=2, radius=0.18)
    belly.apply_translation([0.0, 1.0, 0.14])  # +Z front belly bulge
    combined = trimesh.util.concatenate([body, belly])
    glb = tmp_path / "char.glb"
    combined.export(str(glb))

    spots = soft_tissue.suggest_spots(glb)
    assert len(spots) >= 1
    assert any(s["name"] == "belly" for s in spots)

    sidecar = soft_tissue.write_spots_sidecar(spots, soft_tissue.sidecar_path_for(glb))
    loaded = soft_tissue.load_spots_sidecar(sidecar)
    assert len(loaded) == len(spots)

    m = soft_tissue.mirror_spot({"name": "cheek (L)", "kind": "flesh", "at": [0.12, 1.5, 0.08], "size": 0.08})
    assert m["name"] == "cheek (R)"
    assert m["at"][0] == pytest.approx(-0.12)


def test_provenance_validate_run_policy():
    from vgac import provenance

    res_ok = provenance.validate_run_policy(["klein"], commercial_only=True)
    assert res_ok["ok"] is True
    assert res_ok["blocked"] == []

    res_warn = provenance.validate_run_policy(["unknown_model_xyz"], commercial_only=False)
    assert res_warn["ok"] is True
    assert len(res_warn["warnings"]) == 1

    res_block = provenance.validate_run_policy(["unknown_model_xyz"], commercial_only=True)
    assert res_block["ok"] is False
    assert len(res_block["blocked"]) == 1


def test_new_api_routes_registered():
    from vgac.main import app

    paths = {getattr(r, "path", None) for r in app.routes}
    expected = {
        "/api/versions/{vid}/split-props",
        "/api/versions/{vid}/soft-spots",
        "/api/versions/{vid}/soft-spots/suggest",
        "/api/versions/{vid}/soft-motion",
        "/api/versions/{vid}/export-3dprint",
        "/api/versions/{vid}/compress-glb",
        "/api/versions/{vid}/export-roblox",
        "/api/versions/{vid}/hero-face-crop",
        "/api/provenance/check",
    }
    assert expected <= paths


# ---------------------------------------------------------------- P1.4 strands & outline gauges

def test_gauges_strands_and_outline(tmp_path: Path):
    from vgac import gauges

    # RGBA front cutout with a tall upright silhouette and skin-coloured head region
    img = np.zeros((256, 256, 4), dtype=np.uint8)
    img[20:236, 96:160, :3] = [100, 120, 180]  # body
    img[20:66, 108:148, :3] = [215, 170, 145]  # skin-coloured face in top fifth
    img[20:236, 96:160, 3] = 255
    cutout = tmp_path / "front.png"
    Image.fromarray(img, "RGBA").save(cutout)

    # Matching upright box (fits cleanly inside silhouette)
    box = trimesh.creation.box(extents=(0.4, 1.8, 0.3))
    box.apply_translation([0.0, 0.9, 0.0])
    clean_glb = tmp_path / "clean.glb"
    box.export(str(clean_glb))

    out_clean = gauges.measure_outline(clean_glb, cutout, view="front")
    assert out_clean["clean"] is True
    assert out_clean["parts"] == []

    # Add a protruding spike well past the right silhouette
    spike = trimesh.creation.box(extents=(0.6, 0.1, 0.1))
    spike.apply_translation([0.65, 0.9, 0.0])
    protruding_glb = tmp_path / "protruding.glb"
    trimesh.util.concatenate([box, spike]).export(str(protruding_glb))

    out_bad = gauges.measure_outline(protruding_glb, cutout, view="front")
    assert out_bad["clean"] is False
    assert len(out_bad["parts"]) >= 1
    assert out_bad["parts"][0]["side"] == "right"

    # Strand check runs cleanly and finds the face box
    st = gauges.measure_strands(clean_glb, cutout)
    assert st["face_found"] is True
    assert st["strand_triangles"] == 0


# ---------------------------------------------------------------- P2.3 Hero Face graft + knob

def test_hero_face_graft_with_liner_and_knob(tmp_path: Path):
    from vgac import hero_face, reference

    body = trimesh.creation.icosphere(subdivisions=2, radius=0.4)
    body.apply_scale([0.5, 2.2, 0.5])  # tall humanoid-like bounds
    head = trimesh.creation.icosphere(subdivisions=2, radius=0.15)
    body_p = tmp_path / "body.glb"
    head_p = tmp_path / "head.glb"
    out_p = tmp_path / "grafted.glb"
    body.export(str(body_p))
    head.export(str(head_p))

    rep = hero_face.graft_head_with_liner(body_p, head_p, out_p)
    assert out_p.is_file()
    assert rep["head_faces_added"] == len(head.faces)
    assert rep["liner_vertices_shrunk"] > 0

    validated = reference.validate_params("prep", {"hero_face_esrgan": True}, category="humanoid")
    assert validated.get("hero_face_esrgan") is True


def test_print_export_keeps_a_model_split_at_uv_seams(tmp_path):
    # Every face on its own vertices, as a textured game model is split along its seams: nothing may be dropped as a
    # loose part, and the welded result is closed.
    import trimesh

    from vgac import print_export

    box = trimesh.creation.box(extents=(1.0, 2.0, 1.0))
    box.unmerge_vertices()
    assert len(box.split(only_watertight=False)) > 1  # the seams really do split it
    src = tmp_path / "seamed.glb"
    box.export(str(src))
    report = print_export.export_for_3dprint(src, tmp_path / "seamed.3mf", height_mm=100.0, fmt="3mf")
    d = report.to_dict()
    assert d["output_faces"] == 12
    assert d["watertight"] is True


def test_licence_check_flags_by_licence_not_by_letters():
    from vgac import provenance

    assert provenance.licence_is_open("Apache-2.0")
    assert provenance.licence_is_open("MIT")
    assert provenance.licence_is_open("GPL (tool)")
    assert not provenance.licence_is_open("Tencent Hunyuan Community Licence")
    assert not provenance.licence_is_open("DINOv3 License (Meta)")
    assert not provenance.licence_is_open("DINOv3 License (Meta); NAF code Apache-2.0")
    assert not provenance.licence_is_open("Non-commercial model, outputs usable commercially")
    assert not provenance.licence_is_open("Gemma Terms of Use")
    assert not provenance.licence_is_open("")
    # On the real registry: an open model passes; DINOv3 (a TRELLIS.2 companion) is flagged.
    r = provenance.validate_run_policy(["zturbo"])
    assert r["warnings"] == [] and r["ok"]
    r = provenance.validate_run_policy(["trellis2"], commercial_only=True)
    assert not r["ok"] and any("DINOv3" in b["licence"] for b in r["blocked"])


def test_soft_motion_bakes_morph_targets_in_process(tmp_path):
    import json

    from soft_fixtures import HEIGHT, animated_glb

    from vgac import soft_tissue
    from vgac.glb_compress import parse_glb

    glb_in, glb_out = tmp_path / "in.glb", tmp_path / "in_soft.glb"
    glb_in.write_bytes(animated_glb())
    assert soft_tissue.available()
    # "label" is a key the solver does not know: it must be dropped, not refused
    spot = {"name": "hat", "at": [0, HEIGHT, 0], "size": 0.2, "softness": 0.6, "kind": "hanging", "label": "x"}
    r = soft_tissue.apply_soft_motion(glb_in, glb_out, [spot], preset="subtle")
    assert r == {"applied": True, "preset": "subtle", "spots": 1, "glb": str(glb_out),
                 "sidecar": str(glb_out.with_suffix(".soft.json"))}
    document, _ = parse_glb(glb_out.read_bytes())
    primitive = document["meshes"][0]["primitives"][0]
    assert primitive["targets"] and document["meshes"][0]["extras"]["targetNames"][0] == "soft_hat_1a"
    assert any(c["target"]["path"] == "weights" for c in document["animations"][0]["channels"])
    written = json.loads(glb_out.with_suffix(".soft.json").read_text(encoding="utf-8"))["spots"]
    assert set(written[0]) == {"name", "at", "size", "softness", "kind"}
    assert glb_in.read_bytes() == animated_glb()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.glb", "in_soft.glb", "in_soft.soft.json"]


def test_soft_motion_presets_set_the_amount(tmp_path, monkeypatch):
    from soft_fixtures import animated_glb

    from vgac import soft_tissue
    from vgac.softbody import solver

    seen = []

    def fake(glb, spots, *, amount, check):
        seen.append(amount)
        return glb, {"spots": [{}]}

    monkeypatch.setattr(solver, "add_soft_motion", fake)
    glb_in = tmp_path / "in.glb"
    glb_in.write_bytes(animated_glb())
    for preset in ("subtle", "bouncy"):
        soft_tissue.apply_soft_motion(glb_in, tmp_path / "out.glb", [{"at": [0, 1, 0], "size": 0.1}], preset=preset)
    assert seen == [0.5, 1.0]


def test_soft_motion_failures_write_nothing(tmp_path):
    from soft_fixtures import HEIGHT, animated_glb

    from vgac import soft_tissue

    glb_in, glb_out = tmp_path / "in.glb", tmp_path / "out.glb"
    glb_in.write_bytes(animated_glb())
    hat = {"name": "hat", "at": [0, HEIGHT, 0], "size": 0.2, "kind": "hanging"}
    for spots, message in (([{**hat, "size": 9}], "size"), ([{**hat, "at": [5, 5, 5]}], "not on the model"),
                           (["hat"], "not a set of settings")):
        with pytest.raises(ValueError, match=message):
            soft_tissue.apply_soft_motion(glb_in, glb_out, spots)
    with pytest.raises(RuntimeError, match="took longer"):
        soft_tissue.apply_soft_motion(glb_in, glb_out, [hat], timeout=-1)
    with pytest.raises(ValueError, match="new file"):
        soft_tissue.apply_soft_motion(glb_in, glb_in, [hat])
    assert soft_tissue.apply_soft_motion(glb_in, glb_out, [{**hat, "softness": 0}])["applied"] is False
    assert [p.name for p in tmp_path.iterdir()] == ["in.glb"]


def test_soft_motion_endpoint_reports_a_bad_spot_as_400(tmp_path, monkeypatch):
    from fastapi import HTTPException
    from soft_fixtures import animated_glb

    from vgac import library, main

    glb = tmp_path / "anim.glb"
    glb.write_bytes(animated_glb())
    monkeypatch.setattr(main, "_version", lambda db, vid: object())
    monkeypatch.setattr(library, "version_file", lambda v, key, settings: glb)
    with pytest.raises(HTTPException) as err:
        main.add_version_soft_motion("v", main.SoftMotionIn(spots=[{"at": [0, 0, 0], "size": 9}]), db=None)
    assert err.value.status_code == 400 and "size" in err.value.detail


def test_soft_motion_needs_no_outside_project():
    import inspect

    from vgac import soft_tissue

    source = inspect.getsource(soft_tissue)
    assert "image-to-3dlab" not in source and "subprocess" not in source


def test_soft_motion_off_bakes_nothing(tmp_path):
    from vgac import soft_tissue

    r = soft_tissue.apply_soft_motion(tmp_path / "in.glb", tmp_path / "out.glb", [{"name": "a"}], preset="off")
    assert r["applied"] is False


def test_native_builders_read_the_card_from_the_engine_config():
    # instance engine settings are a pydantic EngineConfig, not a dict
    import inspect

    from vgac.config import EngineConfig
    from vgac.stages import mesh, prep

    for mod in (mesh, prep):
        src = inspect.getsource(mod)
        assert '(inst_cfg.engine or {}).get(' not in src
    assert hasattr(EngineConfig, "model_fields") and "cuda_device" in EngineConfig.model_fields
