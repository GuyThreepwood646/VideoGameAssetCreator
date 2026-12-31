"""Targeted tests for wiring vgac.ownhair into humanoid clean-up (stages/prep.py, reference.py, guidance.py)."""

from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from vgac import guidance, headframe, library, reference
from vgac.db import Asset, Project, Version, session_factory
from vgac.jobs import JobContext
from vgac.stages import base as stage_base
from vgac.stages import export as export_stage
from vgac.stages import prep as prep_stage


def _sphere_mesh(
    centre: tuple[float, float, float],
    radius: float,
    n_lat: int = 16,
    n_lon: int = 24,
    uv_rect: tuple[float, float, float, float] = (0.05, 0.95, 0.05, 0.95),
    scale_y: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    phis = np.linspace(0.08 * np.pi, 0.92 * np.pi, n_lat)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=True)
    gp, gt = np.meshgrid(phis, thetas, indexing="ij")
    x = centre[0] + radius * np.sin(gp) * np.sin(gt)
    y = centre[1] + radius * scale_y * np.cos(gp)
    z = centre[2] + radius * np.sin(gp) * np.cos(gt)
    verts = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1).astype(np.float64)

    u = np.linspace(uv_rect[0], uv_rect[1], n_lon)
    v = np.linspace(uv_rect[2], uv_rect[3], n_lat)
    gu, gv = np.meshgrid(u, v, indexing="xy")
    uv = np.stack([gu.ravel(), gv.ravel()], axis=1).astype(np.float64)

    faces = []
    for r in range(n_lat - 1):
        for c in range(n_lon - 1):
            i0 = r * n_lon + c
            i1 = i0 + 1
            i2 = i0 + n_lon
            i3 = i2 + 1
            faces.append([i0, i2, i1])
            faces.append([i1, i2, i3])
    return verts, np.asarray(faces, dtype=np.int64), uv


def _merge_parts(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vs, fs, uvs = [], [], []
    off = 0
    for v, f, uv in parts:
        vs.append(v)
        fs.append(f + off)
        uvs.append(uv)
        off += len(v)
    return np.vstack(vs), np.vstack(fs), np.vstack(uvs)


def _save_textured_glb(verts: np.ndarray, faces: np.ndarray, uv: np.ndarray, tex_rgb: np.ndarray, glb_path: Path) -> None:
    tex_img = Image.fromarray(np.clip(np.round(tex_rgb * 255.0), 0, 255).astype(np.uint8), "RGB")
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=tex_img, roughnessFactor=0.8, metallicFactor=0.0)
    tm = trimesh.Trimesh(
        vertices=verts,
        faces=faces,
        visual=trimesh.visual.TextureVisuals(uv=uv, material=mat),
        process=False,
    )
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    tm.export(str(glb_path))


def _read_glb_json(glb_path: Path) -> dict:
    data = glb_path.read_bytes()
    jlen = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + jlen].decode("utf-8"))


def _synthetic_haired_and_bald(t_size: int = 256):
    # Eye spacing 0.064 m at y = 1.60 m looking along +Z.
    eyes = np.array([[-0.032, 1.60, 0.0864], [0.032, 1.60, 0.0864]], dtype=np.float64)
    frame = headframe.head_frame(eyes, yaw_deg=0.0)
    assert frame is not None
    cz = float(frame.centre[1])
    eye_y = frame.eye_y

    # Bald model: head sphere + torso cylinder/ellipsoid in separate UV halves.
    b_head = _sphere_mesh((0.0, eye_y, cz), 0.10, n_lat=14, n_lon=20, uv_rect=(0.05, 0.45, 0.05, 0.95))
    b_torso = _sphere_mesh((0.0, 1.10, cz), 0.20, n_lat=12, n_lon=16, uv_rect=(0.55, 0.95, 0.05, 0.45), scale_y=2.0)
    bv, bf, buv = _merge_parts([b_head, b_torso])

    # Haired model: same head/torso + crown hair cap in upper-right UV quadrant.
    h_cap = _sphere_mesh((0.0, eye_y + 0.04, cz - 0.02), 0.11, n_lat=16, n_lon=24, uv_rect=(0.55, 0.95, 0.55, 0.95))
    hv, hf, huv = _merge_parts([b_head, b_torso, h_cap])

    skin_col = np.array([0.85, 0.68, 0.56], dtype=np.float64)
    torso_col = np.array([0.25, 0.35, 0.70], dtype=np.float64)
    hair_built = np.array([0.44, 0.28, 0.16], dtype=np.float64)
    hair_painted = np.array([0.48, 0.26, 0.14], dtype=np.float64)

    def make_tex(upper_right_col: np.ndarray) -> np.ndarray:
        tex = np.zeros((t_size, t_size, 3), dtype=np.float64)
        tex[:, : t_size // 2] = skin_col
        tex[t_size // 2 :, t_size // 2 :] = torso_col
        tex[: t_size // 2, t_size // 2 :] = upper_right_col
        return tex

    bald_tex = make_tex(skin_col)
    built_tex = make_tex(hair_built)
    painted_tex = make_tex(hair_painted)
    return frame, (bv, bf, buv, bald_tex), (hv, hf, huv, built_tex, painted_tex)


def _make_context(settings, category: str = "humanoid", hair_source: str | None = "library"):
    with session_factory()() as db:
        proj = Project(name="P")
        db.add(proj)
        db.commit()
        asset = Asset(project_id=proj.id, name="Hero", category=category, style_preset="painted", platform_target="pc_mid", prompt="a person with long brown hair")
        db.add(asset)
        db.commit()
        bald_mesh_v = Version(asset_id=asset.id, stage="mesh", status="done", selected=True)
        if hair_source:
            bald_mesh_v.params = {"hair_source": hair_source}
        db.add(bald_mesh_v)
        db.commit()
        prep_v = Version(asset_id=asset.id, stage="prep", parent_version_id=bald_mesh_v.id, status="running")
        db.add(prep_v)
        db.commit()
        return asset.id, bald_mesh_v.id, prep_v.id


def test_own_hair_option_defaults_on_and_humanoid_only():
    prep_schema = {p["name"]: p for p in reference.STAGE_SCHEMAS["prep"]}
    opt = prep_schema["own_hair_piece"]
    assert opt["type"] == "boolean"
    assert opt["default"] is True
    assert reference.stage_defaults("prep")["own_hair_piece"] is True
    assert opt["categories"] == ["humanoid"]

    help_entry = guidance.PARAM_HELP["own_hair_piece"]
    assert help_entry["simple"] is False
    assert "On by default" in help_entry["help"]["meaning"]
    assert help_entry["help"]["why"]
    assert help_entry["help"]["technical"]

    assert reference.validate_params("prep", {"own_hair_piece": False}, category="humanoid")["own_hair_piece"] is False
    assert reference.validate_params("prep", {"own_hair_piece": True}, category="humanoid")["own_hair_piece"] is True
    assert "own_hair_piece" not in reference.validate_params("prep", {"own_hair_piece": True}, category="prop_rigid")


def test_own_hair_skips_cleanly_when_haired_source_missing(settings):
    _, bald_mesh_id, prep_id = _make_context(settings)
    ctx = JobContext(job_id="j", instance="b", payload={}, settings=settings, clients={}, _progress_cb=lambda f, m: None)
    with session_factory()() as db:
        prep_v = db.get(Version, prep_id)
        bald_mesh_v = db.get(Version, bald_mesh_id)
        sc = stage_base.StageContext(ctx, db, prep_v)
        body = sc.dir / "prep.glb"
        body.write_bytes(b"glTF")
        bald_png = sc.dir / "base_color.png"
        Image.new("RGB", (64, 64), (200, 160, 140)).save(bald_png)

        attached = asyncio.run(prep_stage.attach_own_hair(
            sc, body, {"base_color": bald_png}, {"own_hair_piece": True}, bald_mesh_v,
        ))
        assert attached is False
        m = sc.version.metrics["own_hair"]
        assert m["ran"] is False
        assert m["reason"] == "missing_haired_source"
        assert "No haired 3D build" in m["message"]

        # Explicit missing version ID also skips cleanly without failing clean-up.
        attached2 = asyncio.run(prep_stage.attach_own_hair(
            sc, body, {"base_color": bald_png},
            {"own_hair_piece": True, "own_hair_source_mesh": "does-not-exist"},
            bald_mesh_v,
        ))
        assert attached2 is False
        assert sc.version.metrics["own_hair"]["reason"] == "missing_haired_source"


def test_own_hair_synthetic_end_to_end_produces_export_compatible_hair_piece(settings):
    aid, bald_mesh_id, prep_id = _make_context(settings)
    frame, bald_data, haired_data = _synthetic_haired_and_bald(t_size=256)
    bv, bf, buv, bald_tex = bald_data
    hv, hf, huv, built_tex, painted_tex = haired_data

    # Register a completed haired mesh + haired prep version on the same asset for auto-discovery.
    with session_factory()() as db:
        asset = db.get(Asset, aid)
        haired_mesh_v = Version(asset_id=aid, stage="mesh", status="done", selected=False)
        haired_mesh_v.params = {"hair_source": "model"}
        db.add(haired_mesh_v)
        db.commit()
        hmd = library.version_dir(asset, haired_mesh_v, settings)
        h_mesh_glb = hmd / "model.glb"
        _save_textured_glb(hv, hf, huv, built_tex, h_mesh_glb)
        h_built_png = hmd / "base_color.png"
        Image.fromarray(np.clip(np.round(built_tex * 255.0), 0, 255).astype(np.uint8), "RGB").save(h_built_png)
        library.register_files(haired_mesh_v, {"glb": h_mesh_glb, "base_color": h_built_png}, settings)

        haired_prep_v = Version(asset_id=aid, stage="prep", parent_version_id=haired_mesh_v.id, status="done", selected=False)
        haired_prep_v.metrics = {
            "rebaked": False,
            "srcproject_head_limit": {
                "applied": True,
                "eye_spacing_m": round(frame.spacing, 4),
                "eye_height_m": round(frame.eye_y, 4),
                "centre_xz": [round(float(frame.centre[0]), 4), round(float(frame.centre[1]), 4)],
            },
        }
        db.add(haired_prep_v)
        db.commit()
        hpd = library.version_dir(asset, haired_prep_v, settings)
        h_prep_glb = hpd / "prep.glb"
        _save_textured_glb(hv, hf, huv, painted_tex, h_prep_glb)
        h_painted_png = hpd / "base_color.png"
        Image.fromarray(np.clip(np.round(painted_tex * 255.0), 0, 255).astype(np.uint8), "RGB").save(h_painted_png)
        library.register_files(haired_prep_v, {"glb": h_prep_glb, "base_color": h_painted_png}, settings)
        db.commit()

    ctx = JobContext(job_id="j", instance="b", payload={}, settings=settings, clients={}, _progress_cb=lambda f, m: None)
    with session_factory()() as db:
        prep_v = db.get(Version, prep_id)
        bald_mesh_v = db.get(Version, bald_mesh_id)
        sc = stage_base.StageContext(ctx, db, prep_v)
        body_glb = sc.dir / "prep.glb"
        _save_textured_glb(bv, bf, buv, bald_tex, body_glb)
        sc.register("glb", body_glb)
        bald_png = sc.dir / "base_color.png"
        Image.fromarray(np.clip(np.round(bald_tex * 255.0), 0, 255).astype(np.uint8), "RGB").save(bald_png)
        sc.register("base_color", bald_png)
        final_maps = {"base_color": bald_png}

        attached = asyncio.run(prep_stage.attach_own_hair(
            sc, body_glb, final_maps, {"own_hair_piece": True}, bald_mesh_v,
            bald_frame=frame, budget_triangles=20000,
        ))
        assert attached is True, sc.version.metrics.get("own_hair")
        db.refresh(prep_v)

        om = prep_v.metrics["own_hair"]
        assert om["ran"] is True
        assert om["hair_tris"] > 0
        assert om["lined_texels"] > 0
        assert om["hair_alpha"] == "cutout"
        assert prep_v.metrics["hair_library"]["attached"] is True
        assert prep_v.metrics["hair_library"]["alpha"] == "cutout"
        assert prep_v.metrics["hair_library"]["two_sided"] is True
        assert prep_v.metrics["body_glb_hash"]

        for key in ("hair_mesh", "hair_base_color", "hair_normal", "hair_roughness", "hair_flow", "hair_glb", "with_hair_glb", "base_color"):
            p = library.version_file(prep_v, key, settings)
            assert p is not None and p.is_file(), key

        with Image.open(library.version_file(prep_v, "hair_base_color", settings)) as him:
            assert him.mode == "RGBA"
            alpha = np.asarray(him)[..., 3]
            assert alpha.max() == 255 and alpha.min() == 0

        npz = np.load(library.version_file(prep_v, "hair_mesh", settings))
        assert {"verts", "tris", "uv", "role", "flow"} <= set(npz.files)
        assert npz["uv"].shape == (len(npz["tris"]), 3, 2)

        hair_doc = _read_glb_json(library.version_file(prep_v, "hair_glb", settings))
        hair_mat = next(m for m in hair_doc["materials"] if m.get("name") == "VGAC_Hair")
        assert hair_mat["alphaMode"] == "MASK"
        assert hair_mat["alphaCutoff"] == 0.5
        assert hair_mat["doubleSided"] is True

        # Verify export stage consumes the registered own-hair keys through the existing library-hair path.
        exp_v = Version(asset_id=aid, stage="export", parent_version_id=prep_v.id, status="running")
        db.add(exp_v)
        db.commit()
        exp_sc = stage_base.StageContext(ctx, db, exp_v)
        lib_hair = export_stage.library_hair(exp_sc)
        assert lib_hair is not None and lib_hair["alpha"] == "cutout"
        hair_in = export_stage.hair_inputs(exp_sc)
        assert {"hair_mesh", "hair_base_color", "hair_normal", "hair_roughness", "hair_flow"} <= set(hair_in)
        args = export_stage.pack_args(
            body_glb, exp_sc.dir, "Hero", [0.5], "hull", ["glb"], {"shading": "smooth"},
            hair={"library": lib_hair, "mesh": hair_in["hair_mesh"], "base_color": hair_in["hair_base_color"], "normal": hair_in["hair_normal"]},
        )
        assert "--hair-object" in args and "VGAC_Hair" in args
        assert "--hair-alpha" in args and "cutout" in args
        assert "--hair-two-sided" in args


def _run_minimal_prep(settings, monkeypatch, *, category: str = "humanoid", params: dict | None = None,
                      hair_source: str | None = "library"):
    _, bald_mesh_id, prep_id = _make_context(settings, category=category, hair_source=hair_source)

    async def fake_blender(self, script, args, log_name=""):
        out = self.dir / "prep.glb"
        out.write_bytes(b"glTF")
        (self.dir / "prep_report.json").write_text('{"triangles": 5000, "rebaked": false}', encoding="utf-8")

    async def fake_clear_skin(sc_, glb, maps):
        return maps, {"metrics": {"skin_metal": {"ran": False}}}

    async def fake_hair_find(*a, **kw):
        return {"plan": None, "record": {"ran": False}}

    async def fake_hair_run(*a, **kw):
        return {"files": {}, "metrics": {"hair_detail": {"ran": False}}, "relayout": False}

    async def fake_face_run(*a, **kw):
        return {"files": {}, "metrics": {"face_detail": {"ran": False}}, "relayout": False}

    async def fake_judge(*a, **kw):
        return None

    monkeypatch.setattr(stage_base.StageContext, "blender", fake_blender)
    monkeypatch.setattr(prep_stage.facing, "toes_of_file", lambda *a: {"found": False})
    monkeypatch.setattr(prep_stage, "facing_picture", lambda *a, **kw: None)
    monkeypatch.setattr(prep_stage, "layout_gutter_short", lambda *a: False)
    monkeypatch.setattr(prep_stage, "texture_pass", lambda *a: {
        "files": {},
        "metrics": {"export_mesh_hash": "h", "light_score": 0.1, "pbr": {"albedo_out": 0.0, "metal_mixed": 0.0}},
    })
    monkeypatch.setattr(prep_stage, "clear_skin_metal", fake_clear_skin)
    monkeypatch.setattr(prep_stage.srcproject, "on", lambda *a, **kw: False)
    monkeypatch.setattr(prep_stage.evenfinish, "wanted", lambda *a, **kw: False)
    monkeypatch.setattr(prep_stage, "eyes_wanted", lambda *a, **kw: False)
    monkeypatch.setattr(prep_stage.face_detail, "run", fake_face_run)
    monkeypatch.setattr(prep_stage.hair_detail, "find", fake_hair_find)
    monkeypatch.setattr(prep_stage.hair_detail, "start_finder", lambda *a, **k: None)
    monkeypatch.setattr(prep_stage.hair_detail, "run", fake_hair_run)
    monkeypatch.setattr(prep_stage, "remeasure_pbr", lambda *a: None)
    monkeypatch.setattr(prep_stage, "judge", fake_judge)
    monkeypatch.setattr(prep_stage.tint, "finished", lambda *a: None)

    ctx = JobContext(job_id="j", instance="b", payload={}, settings=settings, clients={}, _progress_cb=lambda f, m: None)
    with session_factory()() as db:
        asset = db.get(Version, bald_mesh_id).asset
        bald_mesh_v = db.get(Version, bald_mesh_id)
        md = library.version_dir(asset, bald_mesh_v, settings)
        m_glb = md / "model.glb"
        m_glb.parent.mkdir(parents=True, exist_ok=True)
        m_glb.write_bytes(b"glTF")
        m_png = md / "base_color.png"
        Image.new("RGB", (64, 64), (200, 160, 140)).save(m_png)
        library.register_files(bald_mesh_v, {"glb": m_glb, "base_color": m_png}, settings)
        db.commit()

        prep_v = db.get(Version, prep_id)
        sc = stage_base.StageContext(ctx, db, prep_v)
        asyncio.run(prep_stage._prep(sc, dict(params or {})))
        db.refresh(prep_v)
        return dict(prep_v.params or {}), dict(prep_v.metrics or {})


def test_own_hair_default_on_skips_cleanly_without_haired_source_and_respects_off_switch(settings, monkeypatch):
    # Default ON for humanoids: runs and skips cleanly when no haired source exists.
    p_default, m_default = _run_minimal_prep(settings, monkeypatch, category="humanoid", params={})
    assert p_default.get("own_hair_piece") is True
    assert m_default["own_hair"]["ran"] is False
    assert m_default["own_hair"]["reason"] == "missing_haired_source"

    # Explicit False turns it off without recording own_hair metrics.
    p_off, m_off = _run_minimal_prep(settings, monkeypatch, category="humanoid", params={"own_hair_piece": False})
    assert p_off.get("own_hair_piece") is not True
    assert "own_hair" not in m_off

    # Non-humanoids skip cleanly with no own_hair metric under default params, and record not_humanoid if forced.
    p_prop, m_prop = _run_minimal_prep(settings, monkeypatch, category="prop_rigid", params={})
    assert "own_hair_piece" not in p_prop
    assert "own_hair" not in m_prop
    _, m_prop_forced = _run_minimal_prep(settings, monkeypatch, category="prop_rigid", params={"own_hair_piece": True})
    assert m_prop_forced["own_hair"]["ran"] is False
    assert m_prop_forced["own_hair"]["reason"] == "not_humanoid"


def test_own_hair_haired_build_skips_auto_discovery_even_with_other_mesh_versions(settings, monkeypatch):
    aid, current_mesh_id, prep_id = _make_context(settings, category="humanoid", hair_source=None)
    ctx = JobContext(job_id="j", instance="b", payload={}, settings=settings, clients={}, _progress_cb=lambda f, m: None)
    with session_factory()() as db:
        asset = db.get(Asset, aid)
        other_mesh_v = Version(asset_id=aid, stage="mesh", status="done", selected=False)
        other_mesh_v.params = {"hair_source": "model"}
        db.add(other_mesh_v)
        db.commit()
        omd = library.version_dir(asset, other_mesh_v, settings)
        o_glb = omd / "model.glb"
        o_glb.parent.mkdir(parents=True, exist_ok=True)
        o_glb.write_bytes(b"glTF")
        o_png = omd / "base_color.png"
        Image.new("RGB", (64, 64), (90, 60, 40)).save(o_png)
        library.register_files(other_mesh_v, {"glb": o_glb, "base_color": o_png}, settings)

        current_mesh_v = db.get(Version, current_mesh_id)
        cmd = library.version_dir(asset, current_mesh_v, settings)
        c_glb = cmd / "model.glb"
        c_glb.parent.mkdir(parents=True, exist_ok=True)
        c_glb.write_bytes(b"glTF")
        c_png = cmd / "base_color.png"
        Image.new("RGB", (64, 64), (200, 160, 140)).save(c_png)
        library.register_files(current_mesh_v, {"glb": c_glb, "base_color": c_png}, settings)
        db.commit()

        called: list[str] = []
        monkeypatch.setattr(prep_stage.ownhair, "run_own_hair", lambda *a, **kw: called.append("run") or {"ran": False})

        prep_v = db.get(Version, prep_id)
        sc = stage_base.StageContext(ctx, db, prep_v)
        # Already-haired build with default params: skips auto-discovery cleanly (not_bald_build).
        attached = asyncio.run(prep_stage.attach_own_hair(
            sc, c_glb, {"base_color": c_png}, {}, current_mesh_v,
        ))
        assert attached is False
        assert called == []
        assert sc.version.metrics["own_hair"]["reason"] == "not_bald_build"

        # Explicit own_hair_source_mesh still resolves even when current build has hair_source=None.
        sources_explicit, skip_explicit = prep_stage.resolve_own_hair_sources(
            sc, {"own_hair_source_mesh": other_mesh_v.id}, current_mesh_v,
        )
        assert skip_explicit is None and sources_explicit is not None
        assert sources_explicit["haired_mesh_id"] == other_mesh_v.id

        # Bald build (hair_source="library") still auto-discovers the older haired mesh.
        current_mesh_v.params = {"hair_source": "library"}
        db.commit()
        sources_bald, skip_bald = prep_stage.resolve_own_hair_sources(sc, {}, current_mesh_v)
        assert skip_bald is None and sources_bald is not None
        assert sources_bald["haired_mesh_id"] == other_mesh_v.id
