"""Eye texture hand-off to an open Unity Editor and VgacImport.cs eye material wiring (PL-418)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from vgac.stages import export

REPO = Path(__file__).resolve().parents[2]
IMPORTER = REPO / "unity-sandbox" / "Assets" / "Editor" / "VgacImport.cs"
NAME = "Hero_1234abcd"


def _png(path: Path, rgb: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), rgb).save(path)
    return path


def test_handoff_textures_includes_eye_maps():
    assert "eye_base_color.png" in export.HANDOFF_TEXTURES
    assert "eye_orm.png" in export.HANDOFF_TEXTURES
    assert set(export.EYE_KEYS) == {"eye_base_color", "eye_orm"}
    assert set(export.EYE_KEYS) <= set(export.DELIVER_KEYS)


def test_open_editor_handoff_includes_prep_eye_maps_and_clears_stale(tmp_path, monkeypatch):
    prep_dir = tmp_path / "prep"
    eye_base = _png(prep_dir / "eye_base_color.png", (45, 110, 185))
    eye_orm = _png(prep_dir / "eye_orm.png", (255, 217, 0))
    prep_v = SimpleNamespace(metrics={"eyes": {"ran": True, "texture": "own"}})
    prep_files = {"eye_base_color": eye_base, "eye_orm": eye_orm}

    exp_dir = tmp_path / "export"
    exp_dir.mkdir()
    (exp_dir / f"{NAME}.fbx").write_bytes(b"fbx")
    _png(exp_dir / "base_color.png", (200, 160, 140))

    registered: dict[str, Path] = {}

    def _copy_in(p: Path, nm: str) -> Path:
        dst = exp_dir / nm
        dst.write_bytes(Path(p).read_bytes())
        return dst

    proj = tmp_path / "Game"
    (proj / "Assets").mkdir(parents=True)
    exe = tmp_path / "Unity.exe"
    exe.write_bytes(b"")
    metrics: dict = {}

    sc = SimpleNamespace(
        dir=exp_dir,
        platform="pc_mid",
        category={"rig_engine": "none"},
        asset=SimpleNamespace(name="Hero", id="1234abcd99", category="humanoid", folder_id=None),
        project=SimpleNamespace(name="Proj", id="p1234abcd99", unity_project_path=str(proj), unity_settings={}),
        version=SimpleNamespace(id="v123", files={}, metrics=metrics, params={}),
        settings=SimpleNamespace(
            export_path=str(tmp_path / "exports"),
            library_path=str(tmp_path / "library"),
            unity_project=str(REPO / "unity-sandbox"),
            unity_exe=str(exe),
            clips_libraries={},
        ),
        stage_version=lambda s: prep_v if s == "prep" else None,
        lineage_file=lambda k, stages: prep_files.get(k) if "prep" in stages else None,
        copy_in=_copy_in,
        register=lambda k, p: registered.__setitem__(k, Path(p)),
        file=lambda k: exp_dir / f"{NAME}.fbx" if k == "fbx" else registered.get(k),
        set_metrics=lambda **kw: metrics.update(kw),
        progress=lambda *a: None,
    )

    eye_in = export.eye_inputs(sc)
    assert set(eye_in) == {"eye_base_color", "eye_orm"}
    for key, path in eye_in.items():
        sc.register(key, path)

    monkeypatch.setattr(export, "unity_project_open", lambda p: True)
    asyncio.run(export._deliver(sc, NAME, {"unity": True}))

    folder = export.handoff_folder(proj, NAME)
    req = json.loads((folder / "vgac_import.json").read_text(encoding="utf-8"))
    for fname in ("eye_base_color.png", "eye_orm.png"):
        assert (folder / fname).is_file()
        assert fname in req["files"]
    assert (folder / "eye_base_color.png").read_bytes() == eye_base.read_bytes()
    assert (folder / "eye_orm.png").read_bytes() == eye_orm.read_bytes()

    # A later export without own eye maps removes stale eye maps from _incoming.
    (exp_dir / "eye_base_color.png").unlink()
    (exp_dir / "eye_orm.png").unlink()
    export.handoff_to_editor(exp_dir, proj, NAME, {"-vgacInput": exp_dir, "-vgacName": NAME}, ["-nographics"],
                             {"version": export.HANDOFF_MIN_IMPORTER})
    assert not (folder / "eye_base_color.png").exists()
    assert not (folder / "eye_orm.png").exists()


def test_vgac_import_copies_and_wires_eye_base_color_and_orm():
    src = IMPORTER.read_text(encoding="utf-8")
    assert 'new[] { "eye_base_color.png", "eye_orm.png" }' in src
    assert 'var eyeMs = "T_" + name + "_Eye_MetallicSmoothness.png";' in src
    assert 'UnpackEyeOrm(assetDir + "/eye_orm.png", eyeAoDst, eyeMsDst)' in src
    assert "aoPx[i] = new Color32(c.r, c.r, c.r, 255);" in src
    assert "msPx[i] = new Color32(c.b, c.b, c.b, (byte)(255 - c.g));" in src
    assert 'names.AddRange(new[] { "eye_base_color.png", "eye_orm.png", "eye_ao.png", eyeMs });' in src
    assert 'BuildMaterialFrom(assetDir, "eye_base_color.png", "", "eye_ao.png", eyeMs, tmp)' in src
    assert 'if (!tmp.texturesAssigned.Contains("metallic_smoothness"))' in src
    assert "EyeSmoothness" in src
