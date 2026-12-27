"""The review follow-ups on the AssetFurnace port: prop names, prop sheet reruns, the glTFast check, Hero Face."""
from __future__ import annotations

import importlib.util
import inspect
import json
from pathlib import Path

import pytest

from vgac import main, propsheet
from vgac.stages import export as export_stage


def _split_props_module():
    # blender/split_props.py imports bpy only inside its Blender entry point, so its helpers load in plain Python
    path = Path(main.__file__).with_name("blender") / "split_props.py"
    spec = importlib.util.spec_from_file_location("split_props_for_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("bad", ["C:evil", "a:b", "CON", "--min-share", "../x", "x/y", "", "a" * 41, ".hidden"])
def test_prop_names_that_are_not_plain_file_names_are_refused(bad):
    sp = _split_props_module()
    with pytest.raises(SystemExit):
        sp.check_names([bad])
    with pytest.raises(ValueError):
        main.SplitPropsIn(names=[bad])


def test_plain_prop_names_pass_and_turns_must_name_props():
    sp = _split_props_module()
    sp.check_names(["crate_01", "Barrel-2"])
    assert main.SplitPropsIn(names=["crate_01"], turns={"crate_01": 90}).turns == {"crate_01": 90.0}
    with pytest.raises(ValueError):
        main.SplitPropsIn(turns={"C:x": 90})
    with pytest.raises(ValueError):
        main.SplitPropsIn(turns={"crate": 900})


def test_vgac_models_are_read_as_facing_front_by_default():
    sp = _split_props_module()
    args = sp.parse_args(["blender", "--", "in.glb", "out"])
    assert args.facing == "front"
    assert sp.parse_args(["blender", "--", "in.glb", "out", "--facing", "raw"]).facing == "raw"


def test_a_new_split_replaces_the_last_one(tmp_path, monkeypatch):
    out = tmp_path / "props"
    out.mkdir()
    (out / "old_name.glb").write_bytes(b"old")

    def fake_blender(settings, script, args, log):
        (out / "props.json").write_text(json.dumps({"props": [{"name": "prop_01"}]}), encoding="utf-8")
        (out / "prop_01.glb").write_bytes(b"new")

    monkeypatch.setattr(propsheet, "run_blender", fake_blender)
    r = propsheet.split_sheet(None, tmp_path / "sheet.glb", out)
    assert not (out / "old_name.glb").exists()
    assert r["output_dir"] == str(out) and len(r["props"]) == 1


def test_gltfast_package_is_read_from_the_unity_manifest(tmp_path):
    assert export_stage.gltfast_package(tmp_path) is None
    (tmp_path / "Packages").mkdir()
    (tmp_path / "Packages" / "manifest.json").write_text(json.dumps({"dependencies": {"com.unity.ugui": "2.0.0"}}))
    assert export_stage.gltfast_package(tmp_path) is None
    (tmp_path / "Packages" / "manifest.json").write_text(json.dumps({"dependencies": {"com.unity.cloud.gltfast": "6.19.0"}}))
    assert export_stage.gltfast_package(tmp_path) == "com.unity.cloud.gltfast"
    (tmp_path / "Packages" / "manifest.json").write_text("not json")
    assert export_stage.gltfast_package(tmp_path) is None


def test_hero_face_upscale_uses_vgac_models_on_a_held_card():
    from vgac import hero_face
    from vgac.stages import face_detail

    assert not hasattr(hero_face, "upscale_4x") and not hasattr(hero_face, "find_esrgan_cli")
    src = inspect.getsource(face_detail)
    block = src[src.index('if params.get("hero_face_esrgan")'):]
    block = block[:block.index("if guide is not None")]
    assert "hold_card(" in block and "home.end()" in block and "upscale_graph(" in block


def test_no_feature_reaches_into_another_project_folder():
    root = Path(main.__file__).parent
    for name in ("hero_face.py", "stages/face_detail.py", "main.py", "propsheet.py", "stages/export.py"):
        assert "image-to-3dlab\\\\" not in (root / name).read_text(encoding="utf-8")
        assert "F:\\\\Projects\\\\image-to-3dlab" not in (root / name).read_text(encoding="utf-8")
