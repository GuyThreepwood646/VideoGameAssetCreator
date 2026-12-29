"""Lane A, Phase 0 and 1 of docs/GREAT-ASSETS-PLAN.md: engine texture packs (G01, G02), the importer refresh rule (2.6),
the Unity checks and the "Using it in Unity" lines (G26, G32, G33)."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from vgac.stages import export

REPO = Path(__file__).resolve().parents[2]
IMPORTER = REPO / "unity-sandbox" / "Assets" / "Editor" / "VgacImport.cs"


def _grey(path: Path, value: int, size=(8, 8), mode="L") -> Path:
    Image.new(mode, size, value).save(path)
    return path


# --- packing ---------------------------------------------------------------------------------------------------------

def test_pack_round_trip_roughness_to_smoothness(tmp_path):
    base = tmp_path / "base_color.png"
    Image.new("RGB", (16, 8), (200, 100, 50)).save(base)
    rough = _grey(tmp_path / "roughness.png", round(0.3 * 255), size=(4, 2))  # smaller: resized to the base colour
    metal = _grey(tmp_path / "metallic.png", 255, size=(16, 8))
    ao = _grey(tmp_path / "ao.png", 90, size=(16, 8))
    out = export.pack_texture_maps({"base_color": base, "roughness": rough, "metallic": metal, "ao": ao}, tmp_path / "out", "Knight")
    assert set(out) == {"metallic_smoothness", "orm"}
    assert out["metallic_smoothness"].name == "T_Knight_MetallicSmoothness.png" and out["orm"].name == "T_Knight_ORM.png"
    ms = Image.open(out["metallic_smoothness"])
    assert ms.mode == "RGBA" and ms.size == (16, 8)
    px = np.asarray(ms)
    assert set(np.unique(px[..., 3])) <= {178, 179}  # roughness 0.3 -> smoothness 0.7
    assert (px[..., :3] == 255).all()
    orm = np.asarray(Image.open(out["orm"]))
    assert orm.shape == (8, 16, 3)
    assert (orm[..., 0] == 90).all() and set(np.unique(orm[..., 1])) <= {76, 77} and (orm[..., 2] == 255).all()


def test_pack_defaults_and_skips(tmp_path):
    # Roughness only: metallic defaults to 0, occlusion to 255.
    rough = _grey(tmp_path / "roughness.png", 200)
    out = export.pack_texture_maps({"roughness": rough, "metallic": None, "ao": tmp_path / "missing.png"}, tmp_path, "A")
    px = np.asarray(Image.open(out["metallic_smoothness"]))
    assert (px[..., 0] == 0).all() and (px[..., 3] == 55).all()
    orm = np.asarray(Image.open(out["orm"]))
    assert (orm[..., 0] == 255).all() and (orm[..., 1] == 200).all() and (orm[..., 2] == 0).all()
    # Occlusion only: no metal-and-shine pack (nothing to say about metal or shine), but an ORM pack.
    ao = _grey(tmp_path / "ao.png", 30)
    out = export.pack_texture_maps({"ao": ao}, tmp_path / "b", "B")
    assert set(out) == {"orm"}
    # No surface maps at all: nothing.
    assert export.pack_texture_maps({"base_color": None}, tmp_path / "c", "C") == {}


def test_pack_reads_16_bit_maps(tmp_path):
    p = tmp_path / "roughness.png"
    Image.fromarray(np.full((4, 4), 65535, dtype=np.uint16)).save(p)
    out = export.pack_texture_maps({"roughness": p}, tmp_path, "R")
    assert (np.asarray(Image.open(out["orm"]))[..., 1] == 255).all()


# --- importer refresh rule (2.6) -------------------------------------------------------------------------------------

def _cs(path: Path, version: str | None) -> Path:
    body = "public static class VgacImport {\n"
    if version is not None:
        body += f'    public const string Version = "{version}";\n'
    path.write_text(body + "}\n", encoding="utf-8")
    return path


def test_sandbox_importer_has_a_version():
    v = export.importer_version(IMPORTER)
    assert v is not None and v >= 2


def test_sync_importer_rules(tmp_path):
    src = _cs(tmp_path / "VgacImport.cs", "3")
    proj = tmp_path / "proj" / "Assets" / "Editor"
    assert export.sync_importer(src, proj) == {"action": "copied", "version": 3, "previous": None}
    assert export.importer_version(proj / "VgacImport.cs") == 3
    assert export.sync_importer(src, proj)["action"] == "current"
    _cs(proj / "VgacImport.cs", None)  # an old copy from before the constant existed
    assert export.sync_importer(src, proj) == {"action": "updated", "version": 3, "previous": None}
    _cs(proj / "VgacImport.cs", "2")
    assert export.sync_importer(src, proj) == {"action": "updated", "version": 3, "previous": 2}
    _cs(proj / "VgacImport.cs", "7")  # newer than ours: left alone
    r = export.sync_importer(src, proj)
    assert r["action"] == "kept_newer" and export.importer_version(proj / "VgacImport.cs") == 7
    assert export.sync_importer(tmp_path / "nope.cs", proj)["action"] == "no_source"


# --- Unity checks and how-to (G01, G26, G32, G33) --------------------------------------------------------------------

KNIGHT = {
    "ok": True, "humanoidValid": True, "avatar_mapping": "explicit", "clipCount": 46, "prefab": "Assets/VGAC/k/k.prefab",
    "texturesAssigned": ["base_color", "normal", "ao", "metallic_smoothness"],
    "clips": [{"name": "Rig|Idle_Loop", "loop": True}, {"name": "Rig|Walk_Loop", "loop": True}, {"name": "Rig|Jog_Fwd_Loop", "loop": True},
              {"name": "Rig|Sword_Attack", "loop": False}],
    "controller": {"states": ["Locomotion", "Attack", "Hit", "Dead", "More moves"],
                   "parameters": ["Speed:Float", "Attack:Trigger", "Hit:Trigger", "Die:Trigger"],
                   "roles": ["Idle=Rig|Idle_Loop", "Walk=Rig|Walk_Loop", "Run=Rig|Jog_Fwd_Loop", "Attack=Rig|Sword_Attack"]},
}


def _by_id(checks):
    return {c["id"]: c for c in checks}


def test_unity_checks_pass_for_a_good_import():
    c = _by_id(export.unity_checks(KNIGHT, humanoid=True, rigged=True))
    assert set(c) == {"materials_connected", "clips_loop", "controller_ready", "unity_humanoid_avatar"}
    assert all(x["passed"] for x in c.values())
    assert c["unity_humanoid_avatar"]["value"] == 46


def test_unity_checks_name_what_is_wrong():
    bad = dict(KNIGHT, texturesAssigned=["base_color", "normal", "ao"], humanoidValid=False,
               clips=[{"name": "Rig|Idle_Loop", "loop": True}, {"name": "Rig|Walk_Loop", "loop": False}],
               controller={"states": ["idle", "walk"], "parameters": [], "roles": ["Idle=Rig|Idle_Loop", "Walk=Rig|Walk_Loop"]})
    c = _by_id(export.unity_checks(bad, humanoid=True, rigged=True))
    assert not c["materials_connected"]["passed"]
    assert c["materials_connected"]["vars"] == {"missing": "metal and shine", "effect": "like plastic"}
    assert not c["clips_loop"]["passed"] and c["clips_loop"]["value"] == "walk"
    assert not c["controller_ready"]["passed"]
    assert not c["unity_humanoid_avatar"]["passed"] and c["unity_humanoid_avatar"]["value"] == 0


def test_unity_checks_for_a_prop():
    chest = {"ok": True, "texturesAssigned": ["base_color", "normal", "ao", "metallic_smoothness"], "clips": [], "controller": {}}
    assert [x["id"] for x in export.unity_checks(chest, humanoid=False, rigged=False)] == ["materials_connected"]


def test_unity_howto_names_only_the_moves_that_exist():
    lines = export.unity_howto("Assets/VGAC/k/k.prefab", KNIGHT["controller"])
    assert lines == [
        "Open the project in Unity Hub with Add > Add project from disk; New project makes an empty one.",
        "Drag the prefab from Assets/VGAC/k/k.prefab into your scene.",
        "Drag the .prefab, not the .fbx with the same name: the model file shows its collision shape as a white block.",
        'In your movement script, set the speed every frame: animator.SetFloat("Speed", speed);',
        'For one-off moves, call animator.SetTrigger("Attack"); (or "Hit", "Die").',
    ]
    assert export.unity_howto("x", {"states": [], "parameters": []}) == []
    assert export.unity_howto("x", None) == []


def test_speed_scale_for_creatures_only():
    rig = SimpleNamespace(metrics={"bones": 30}, params={})
    prep = SimpleNamespace(metrics={}, params={"size_m": 1.5})
    sc = SimpleNamespace(stage_version=lambda s: {"rig": rig, "prep": prep}[s], category={"size_m": 1.2})
    assert abs(export._speed_scale(sc, humanoid=False) - 1.5 / 1.8) < 1e-9
    assert export._speed_scale(sc, humanoid=True) is None
    prep.params = {}
    assert abs(export._speed_scale(sc, humanoid=False) - 1.2 / 1.8) < 1e-9
    rig.metrics = {"bones": 0}
    assert export._speed_scale(sc, humanoid=False) is None


def test_unity_args_pass_hitboxes_and_clip_info(tmp_path):
    rig = SimpleNamespace(metrics={"bones": 30}, params={})
    sc = SimpleNamespace(dir=tmp_path, platform="pc_mid", category={"rig_engine": "skintoken_generic", "size_m": 1.2},
                         stage_version=lambda s: rig, settings=SimpleNamespace(clips_libraries={}))
    args, flags, _ = export._unity_args(sc, {}, "wolf")
    assert "-vgacHitboxes" not in args and "-vgacClipInfo" not in args
    (tmp_path / "hitboxes.json").write_text("{}")
    (tmp_path / "anim_clips.json").write_text("{}")
    args, flags, _ = export._unity_args(sc, {"movement_shape": "box"}, "wolf")
    assert args["-vgacHitboxes"] == tmp_path / "hitboxes.json" and args["-vgacMovementShape"] == "box"
    assert args["-vgacClipInfo"] == tmp_path / "anim_clips.json"
    assert export._unity_args(sc, {"movement_shape": "bogus"}, "wolf")[0]["-vgacMovementShape"] == "auto"
    assert args["-vgacSpeedScale"] == f"{1.2 / 1.8:.3f}"



def test_avatar_check_counts_own_moves_and_the_shared_file():
    c = _by_id(export.unity_checks(dict(KNIGHT, clipCount=44), humanoid=True, rigged=True, moves_made=17, shared=42))
    check = c["unity_humanoid_avatar"]
    assert check["passed"] and check["value"] == 59 and check["vars"] == {"mapping": "explicit", "own": 17, "shared": 42}


def test_avatar_check_falls_back_to_unity_clip_count_without_a_move_list():
    c = _by_id(export.unity_checks(dict(KNIGHT, clipCount=44), humanoid=True, rigged=True))
    assert c["unity_humanoid_avatar"]["value"] == 44


def test_made_moves_counts_only_the_moves_that_were_made():
    rig_v = SimpleNamespace(metrics={"moves": [{"name": "idle", "made": True}, {"name": "walk", "made": True},
                                               {"name": "yes", "made": False}, {"name": "turn_left"}]})
    assert export.made_moves(rig_v) == 3
    assert export.made_moves(SimpleNamespace(metrics={})) is None
    assert export.made_moves(None) is None


def test_pack_gets_the_eye_maps_only_when_the_eyes_have_their_own_texture():
    base = export.pack_args("head.glb", "out", "Name", [], "smooth", ["glb"], {"shading": "smooth"})
    assert "--eye-base-color" not in base and "--eye-orm" not in base
    own = export.pack_args("head.glb", "out", "Name", [], "smooth", ["glb"], {"shading": "smooth"},
                           eye={"eye_base_color": "eye_base_color.png", "eye_orm": "eye_orm.png"})
    assert own[own.index("--eye-base-color") + 1] == "eye_base_color.png"
    assert own[own.index("--eye-orm") + 1] == "eye_orm.png"
    assert "eye_base_color" in export.EYE_KEYS and "eye_base_color" in export.DELIVER_KEYS


@pytest.mark.parametrize("uv_source", [False, True])  # the rig's GLB takes the eye faces from its prep GLB (--uv-source)
def test_the_eyes_own_material_and_texture_reach_the_packed_glb(tmp_path, uv_source):
    # pack.py keeps the eye faces in their own slot and gives it the eye texture: the GLB has a material of its own
    # with that texture, and the eye faces point at it
    import subprocess

    import machine_tools

    import test_eyes
    from vgac import eyes as eye_plan

    exe = machine_tools.blender()
    if exe is None:
        pytest.skip("Blender not found")
    head = tmp_path / "head.glb"
    job = test_eyes._tube_socket(head)
    job["own_material"] = True
    for i, eye in enumerate(job["eyes"]):
        eye["eye_rect"], eye["rim_rect"] = eye_plan.OWN_RECTS[i], eye_plan.OWN_RECTS[2 + i]
    report, cut = test_eyes._run_blender(tmp_path, head, job)
    assert report["ok"]
    eye_base, eye_orm = tmp_path / "eye_base_color.png", tmp_path / "eye_orm.png"
    Image.new("RGB", (256, 256), (90, 60, 40)).save(eye_base)
    Image.new("RGB", (256, 256), (255, 128, 0)).save(eye_orm)
    out = tmp_path / "pack"
    out.mkdir()
    args = ["--lods", "none", "--collider", "none", "--formats", "glb", "--eye-base-color", str(eye_base), "--eye-orm", str(eye_orm)]
    if uv_source:
        args += ["--uv-source", str(cut)]
    run = subprocess.run([str(exe), "-b", "--python-exit-code", "1", "--python", str(REPO / "backend" / "vgac" / "blender" / "pack.py"),
                          "--", str(cut), str(out), "Head", *args], capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    gltf = test_eyes._glb_json(out / "Head.glb")
    names = [m.get("name", "") for m in gltf["materials"]]
    assert "Head_Eyes" in names, names
    eye_slot = names.index("Head_Eyes")
    assert eye_slot == len(names) - 1, names  # the eyes come last, after the body and the hair's slot (pack.py apply_eye_slot)
    assert any(p.get("material") == eye_slot for mesh in gltf["meshes"] for p in mesh["primitives"])
    assert "baseColorTexture" in gltf["materials"][eye_slot]["pbrMetallicRoughness"]


@pytest.mark.parametrize("uv_source", [False, True])
def test_pack_reuses_prep_eye_textures_for_glb_and_fbx(tmp_path, uv_source):
    # When prep.glb already carries eye_base_color.png and eye_orm.png on vgac_eyes, pack.py reuses them without
    # --eye-base-color / --eye-orm and preserves the <Name>_Eyes material in both GLB and FBX.
    import json
    import subprocess

    import machine_tools
    import test_eyes
    from vgac import eyes as eye_plan

    exe = machine_tools.blender()
    if exe is None:
        pytest.skip("Blender not found")
    head = tmp_path / "head.glb"
    job = test_eyes._tube_socket(head)
    eye_base, eye_orm = tmp_path / "eye_base_color.png", tmp_path / "eye_orm.png"
    Image.new("RGB", (64, 64), (45, 110, 185)).save(eye_base)
    Image.new("RGB", (64, 64), (255, 217, 0)).save(eye_orm)
    job["own_material"] = True
    job["eye_base_color"] = str(eye_base)
    job["eye_orm"] = str(eye_orm)
    for i, eye in enumerate(job["eyes"]):
        eye["eye_rect"], eye["rim_rect"] = eye_plan.OWN_RECTS[i], eye_plan.OWN_RECTS[2 + i]
    report, prep_glb = test_eyes._run_blender(tmp_path, head, job)
    assert report["ok"]

    body_base, body_orm = tmp_path / "body_base.png", tmp_path / "body_orm.png"
    Image.new("RGB", (64, 64), (200, 150, 130)).save(body_base)
    Image.new("RGB", (64, 64), (255, 128, 0)).save(body_orm)
    out = tmp_path / "pack"
    out.mkdir()
    args = ["--lods", "none", "--collider", "none", "--formats", "glb,fbx",
            "--base-color", str(body_base), "--orm", str(body_orm)]
    if uv_source:
        args += ["--uv-source", str(prep_glb)]
    run = subprocess.run([str(exe), "-b", "--python-exit-code", "1", "--python", str(REPO / "backend" / "vgac" / "blender" / "pack.py"),
                          "--", str(prep_glb), str(out), "Knight", *args], capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    pack_report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert pack_report["eye_material"]["textures"] is True, pack_report

    glb_path = out / "Knight.glb"
    gltf = test_eyes._glb_json(glb_path)
    names = [m.get("name", "") for m in gltf["materials"]]
    assert "Knight_Eyes" in names, names
    eye_slot = names.index("Knight_Eyes")
    assert eye_slot == len(names) - 1, names
    assert any(p.get("material") == eye_slot for mesh in gltf["meshes"] for p in mesh["primitives"])
    got_base = test_eyes._glb_material_image(glb_path, "Knight_Eyes", "baseColorTexture")
    got_mr = test_eyes._glb_material_image(glb_path, "Knight_Eyes", "metallicRoughnessTexture")
    got_occ = test_eyes._glb_material_image(glb_path, "Knight_Eyes", "occlusionTexture")
    assert got_base is not None and np.allclose(got_base, (45, 110, 185), atol=2)
    assert got_mr is not None and np.allclose(got_mr, (255, 217, 0), atol=2)
    assert got_occ is not None and np.allclose(got_occ, (255, 217, 0), atol=2)

    fbx_path = out / "Knight.fbx"
    assert fbx_path.is_file()
    assert b"Knight_Eyes" in fbx_path.read_bytes()


def test_export_pack_reuses_prep_eye_textures_when_present(tmp_path, monkeypatch):
    import asyncio
    import json
    import test_eyes

    prep_dir = tmp_path / "prep"
    exp_dir = tmp_path / "export"
    prep_dir.mkdir()
    exp_dir.mkdir()
    eye_base = prep_dir / "eye_base_color.png"
    eye_orm = prep_dir / "eye_orm.png"
    body_base = prep_dir / "base_color.png"
    Image.new("RGB", (64, 64), (45, 110, 185)).save(eye_base)
    Image.new("RGB", (64, 64), (255, 217, 0)).save(eye_orm)
    Image.new("RGB", (64, 64), (200, 150, 130)).save(body_base)

    def _make_prep_glb(with_eye_tex):
        import trimesh

        p = prep_dir / ("prep_with_eye.glb" if with_eye_tex else "prep_no_eye.glb")
        body = trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], process=False)
        body.visual = trimesh.visual.TextureVisuals(
            uv=np.array([[0, 0], [1, 0], [0, 1]], float),
            material=trimesh.visual.material.PBRMaterial(name="vgac_baked", baseColorTexture=Image.open(body_base)),
        )
        eye_mat = trimesh.visual.material.PBRMaterial(name="vgac_eyes")
        if with_eye_tex:
            eye_mat.baseColorTexture = Image.open(eye_base)
            eye_mat.metallicRoughnessTexture = Image.open(eye_orm)
        eyes = trimesh.Trimesh([[0, 0, 1], [1, 0, 1], [0, 1, 1]], [[0, 1, 2]], process=False)
        eyes.visual = trimesh.visual.TextureVisuals(uv=np.array([[0, 0], [1, 0], [0, 1]], float), material=eye_mat)
        scene = trimesh.Scene()
        scene.add_geometry(body, node_name="body", geom_name="body")
        scene.add_geometry(eyes, node_name="eyes", geom_name="eyes")
        p.write_bytes(scene.export(file_type="glb"))
        return p

    prep_with = _make_prep_glb(True)
    prep_without = _make_prep_glb(False)

    async def fake_colliders(*a, **k):
        return "none", {"chosen": "none", "parts": []}

    monkeypatch.setattr(export, "_colliders", fake_colliders)

    for prep_glb, expect_cli_eye in ((prep_with, False), (prep_without, True)):
        seen_args = []
        run_dir = exp_dir / ("with" if not expect_cli_eye else "without")
        run_dir.mkdir()
        prep_v = SimpleNamespace(stage="prep", files={}, metrics={"eyes": {"ran": True, "texture": "own"}})
        files_map = {"glb": prep_glb, "base_color": body_base, "eye_base_color": eye_base, "eye_orm": eye_orm}
        registered = {}

        async def fake_blender(script, args, log_name=None):
            seen_args.append([str(a) for a in args])
            (run_dir / "report.json").write_text(json.dumps({"lods": {"LOD0": 2}, "bones": 0, "clips": []}), encoding="utf-8")

        sc = SimpleNamespace(
            dir=run_dir,
            platform="pc_mid",
            settings=SimpleNamespace(library_path=str(tmp_path)),
            asset=SimpleNamespace(category="humanoid"),
            version=SimpleNamespace(metrics={}, files={}),
            stage_version=lambda s: prep_v if s == "prep" else None,
            iter_lineage=lambda include_self=False: [prep_v],
            lineage_file=lambda k, stages: files_map.get(k) if "prep" in stages else None,
            copy_in=lambda p, nm: (run_dir / nm).write_bytes(Path(p).read_bytes()) and (run_dir / nm) or (run_dir / nm),
            register=lambda k, p: registered.__setitem__(k, Path(p)),
            set_params=lambda **kw: None,
            set_metrics=lambda **kw: None,
            use_model=lambda *a: None,
            progress=lambda *a: None,
            blender=fake_blender,
        )
        # Ensure copy_in returns the Path
        def _copy_in(p, nm):
            dest = run_dir / nm
            dest.write_bytes(Path(p).read_bytes())
            return dest
        sc.copy_in = _copy_in

        asyncio.run(export._pack(sc, {"lods": [], "collider": "none", "formats": ["glb", "fbx"]}, "Knight"))
        assert "eye_base_color" in registered and "eye_orm" in registered
        argv = seen_args[0]
        assert ("--eye-base-color" in argv) is expect_cli_eye
        assert ("--eye-orm" in argv) is expect_cli_eye
