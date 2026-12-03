"""The step 4 tint (vgac/tint.py): a gain on the finished colour maps and nothing else, worked out from the colour as
painted so it never stacks, changed on its own without a card, and keeping painted work."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vgac import hairmat, imaging, library, paintsave, redo, step_defaults, tint
from vgac.db import Version, session_factory

from test_hair_library_pipeline import World, engines, lane1, path_of  # noqa: F401  (fixtures)

trimesh = pytest.importorskip("trimesh")


def _quad(x: float, picture: np.ndarray, name: str):
    v = np.array([[x, 0, 0], [x + 1, 0, 0], [x + 1, 0, 1], [x, 0, 1]], float)
    f = np.array([[0, 2, 1], [0, 3, 2]])
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    mat = trimesh.visual.material.PBRMaterial(name=name, baseColorTexture=Image.fromarray(picture),
                                              emissiveTexture=Image.fromarray(np.full((8, 8, 3), 90, np.uint8)),
                                              emissiveFactor=[1.0, 1.0, 1.0])
    return trimesh.Trimesh(v, f, visual=trimesh.visual.TextureVisuals(uv=uv, material=mat), process=False)


def _pictures(glb: Path) -> dict[str, dict[str, np.ndarray]]:
    """{material name: {base, glow}} of a model file."""
    out = {}
    for g in trimesh.load(str(glb), force="scene").geometry.values():
        m = g.visual.material
        out[m.name] = {"base": np.array(m.baseColorTexture.convert("RGB")), "glow": np.array(m.emissiveTexture.convert("RGB"))}
    return out


def _record_models(monkeypatch) -> None:
    """The faked clean-up writes no real model file (a real one sends every later pass over it): putting a picture
    inside it is stood in for by noting which picture went in."""
    real = imaging.glb_replace_images

    def put(glb, base_color=None, **more):
        data = Path(glb).read_bytes()
        if not data.startswith(b"glTF-"):
            return real(glb, base_color=base_color, **more)
        with Image.open(base_color) as im:
            Path(glb).write_bytes(data + b"|colour %d" % np.array(im.convert("RGB"))[-1, -1, 0])
        return True

    monkeypatch.setattr(imaging, "glb_replace_images", put)
    names = hairmat.glb_materials
    # the faked hairstyle fit writes no real model files either: they hold one hair material
    monkeypatch.setattr(hairmat, "glb_materials", lambda p: names(p) if Path(p).read_bytes().startswith(b"glTF") else [])


def _read(v: Version, key: str, settings) -> np.ndarray:
    with Image.open(path_of(v, key, settings)) as im:
        return np.array(im.convert("RGB"))


def _adjust(w: World, parent: Version, params: dict) -> Version:
    return w.run("prep", "adjust", w.new("prep", parent.id, {**parent.params, **params}), params)


# --- the gain ----------------------------------------------------------------------------------------------------------


def test_the_gain_acts_on_linear_light_and_clips_nothing():
    same, up, down = tint.lut(0), tint.lut(50), tint.lut(-50)
    assert (same == np.arange(256)).all()
    assert (np.diff(up.astype(int)) >= 0).all() and (np.diff(down.astype(int)) >= 0).all()
    assert up[0] == 0 and down[0] == 0 and up[255] == 255
    # mid grey, sRGB 128, is 0.216 of linear light: half of it is 92, and 1 - (1 - 0.216) ^ 2 is 167
    assert abs(int(down[128]) - 92) <= 1 and abs(int(up[128]) - 167) <= 1
    assert up[:230].max() < 255  # nothing short of the top is pushed to white
    assert (up[1:255] > same[1:255]).mean() > 0.95 and (down[2:] < same[2:]).all()


def test_the_alpha_channel_is_kept(tmp_path):
    a = np.random.default_rng(1).integers(0, 255, (16, 16, 4), np.uint8)
    Image.fromarray(a, "RGBA").save(tmp_path / "a.png")
    out = np.array(Image.open(tint.tint_file(tmp_path / "a.png", tmp_path / "b.png", -30)))
    assert out.shape == a.shape and (out[..., 3] == a[..., 3]).all() and (out[..., :3] == tint.lut(-30)[a[..., :3]]).all()


def test_each_material_gets_its_own_colour_and_the_glow_is_left(tmp_path):
    body, hair = np.full((8, 8, 3), 100, np.uint8), np.full((8, 8, 3), 200, np.uint8)
    glb = tmp_path / "with_hair.glb"
    trimesh.Scene([_quad(0, body, "body"), _quad(2, hair, "VGAC_Hair")]).export(glb)
    new = {"base_color": tmp_path / "body.png", "hair_base_color": tmp_path / "hair.png"}
    Image.fromarray(np.full((8, 8, 3), 10, np.uint8)).save(new["base_color"])
    Image.fromarray(np.full((8, 8, 3), 20, np.uint8)).save(new["hair_base_color"])

    class SC:
        def file(self, key):
            return glb if key == "with_hair_glb" else None

    tint._into_models(SC(), new)
    got = _pictures(glb)
    assert (got["body"]["base"] == 10).all() and (got["VGAC_Hair"]["base"] == 20).all()
    assert (got["body"]["glow"] == 90).all() and (got["VGAC_Hair"]["glow"] == 90).all()


# --- the settings ------------------------------------------------------------------------------------------------------


def test_the_setting_is_offered_and_is_not_a_saved_default():
    from vgac import reference

    p = next(p for p in reference._schema("prep") if p["name"] == "tint")
    assert (p["default"], p["min"], p["max"]) == (None, -50, 50) and "pictures" in p["description"]
    assert step_defaults.clean_stage("prep", {"tint": 20}) == {}


def test_only_a_lone_change_of_the_tint_takes_the_short_way():
    class V:
        stage, files, params, resolved = "prep", {"base_color": "b", "glb": "g"}, {"size_m": 2.0}, {}
        metrics: dict = {}

    assert tint.only_change(V(), {"tint": 20}) and tint.only_change(V(), {"tint": 20, "size_m": 2.0})
    assert not tint.only_change(V(), {"tint": 20, "size_m": 3.0})
    assert not tint.only_change(V(), {"size_m": 2.0}) and not tint.only_change(V(), {"tint": 0})
    assert not tint.only_change(V(), {"tint": 20, "face_fresh": True}) and not tint.only_change(None, {"tint": 20})


# --- in the clean-up ---------------------------------------------------------------------------------------------------


def test_a_clean_up_without_a_tint_makes_no_tint_files(settings, engines, monkeypatch):
    _record_models(monkeypatch)
    for params in ({}, {"prep": {"tint": 0}}):
        v = World(settings).chain(params)["prep"]
        assert not [k for k in v.files if k.endswith("_untinted")] and "tint" not in v.metrics
        assert (_read(v, "base_color", settings) == 128).all()


def test_a_clean_up_with_a_tint_changes_the_colour_and_records_it(settings, engines, monkeypatch):
    _record_models(monkeypatch)
    plain = World(settings).chain()["prep"]
    v = World(settings).chain({"prep": {"tint": 30}})["prep"]
    want = int(tint.lut(30)[128])
    assert (_read(v, "base_color", settings) == want).all()
    assert path_of(v, "glb", settings).read_bytes().endswith(b"|colour %d" % want)
    assert b"|colour" not in path_of(plain, "glb", settings).read_bytes()
    assert path_of(v, "base_color_untinted", settings).read_bytes() == path_of(plain, "base_color", settings).read_bytes()
    assert v.metrics["tint"] == {"percent": 30, "gain": round(2 ** 0.6, 4), "from": "painted"}
    assert redo.used(v)["tint"] == 30
    for key in ("metallic", "roughness", "normal", "ao"):
        assert path_of(v, key, settings).read_bytes() == path_of(plain, key, settings).read_bytes()
    # the checks read the colour as painted
    strip = lambda x: [(c.get("name"), c.get("ok"), c.get("value")) for c in x.metrics["checks"]]
    assert strip(v) == strip(plain)


def test_changing_only_the_tint_copies_the_rest_and_never_stacks(settings, engines, monkeypatch):
    _record_models(monkeypatch)
    w = World(settings)
    plain = w.chain()["prep"]
    asked = (len(engines.blender_calls), len(engines.graphs))
    dark = _adjust(w, plain, {"tint": -30})
    assert (len(engines.blender_calls), len(engines.graphs)) == asked  # no Blender and no card
    assert (_read(dark, "base_color", settings) == int(tint.lut(-30)[128])).all()
    for key in plain.files:
        if key not in ("base_color", "glb"):
            assert path_of(dark, key, settings).read_bytes() == path_of(plain, key, settings).read_bytes(), key
    assert dark.metrics["checks"] == plain.metrics["checks"] and dark.metrics["tint"]["from"] == "carried"
    assert dark.params["tint"] == -30 and redo.used(dark)["tint"] == -30
    light = _adjust(w, dark, {"tint": 20})
    assert (_read(light, "base_color", settings) == int(tint.lut(20)[128])).all()
    assert path_of(light, "base_color_untinted", settings).read_bytes() == path_of(plain, "base_color", settings).read_bytes()
    back = _adjust(w, light, {"tint": 0})
    assert path_of(back, "base_color", settings).read_bytes() == path_of(plain, "base_color", settings).read_bytes()
    assert back.metrics.get("tint") is None and "base_color_untinted" not in back.files
    # the version it was made from is untouched
    assert (_read(dark, "base_color", settings) == int(tint.lut(-30)[128])).all()


def test_a_painted_clean_up_keeps_its_paint(settings, engines, monkeypatch):
    _record_models(monkeypatch)
    w = World(settings)
    plain = w.chain()["prep"]
    painted = np.full((256, 256, 3), 128, np.uint8)
    painted[:64] = (200, 30, 30)
    Image.fromarray(painted).save(path_of(plain, "base_color", settings))
    with session_factory()() as db:
        v = db.get(Version, plain.id)
        v.metrics = {**v.metrics, "painted": True}
        db.commit()
        db.refresh(v)
        plain = v
    assert paintsave.refusal(plain)
    out = _adjust(w, plain, {"tint": -40})
    assert (_read(out, "base_color", settings) == tint.lut(-40)[painted]).all()
    assert out.metrics["painted"] is True
    with pytest.raises(ValueError):
        _adjust(w, plain, {"tint": -40, "size_m": 1.2})


def test_work_that_copies_a_tinted_clean_up_starts_from_its_colours(settings, engines, monkeypatch):
    _record_models(monkeypatch)
    w = World(settings)
    v = w.chain({"prep": {"tint": 30}})["prep"]
    vid = w.new("prep", v.id, dict(v.params))
    with session_factory()() as db:
        from vgac.jobs import JobContext
        from vgac.stages import base as stage_base

        ctx = JobContext(job_id="j", instance="b", payload={}, settings=settings, clients={}, _progress_cb=lambda f, m: None)
        sc = stage_base.StageContext(ctx, db, db.get(Version, vid))
        paintsave._copy_parent_files(sc, db.get(Version, v.id))
        copy = db.get(Version, vid)
        assert "base_color_untinted" not in copy.files and "base_color" in copy.files
        assert "tint" not in copy.params and "tint" not in (copy.resolved or {})
    assert "tint" in paintsave._RUN_METRICS


def test_a_new_hairstyle_gets_the_tint_too(settings, engines, lane1, monkeypatch):
    from vgac.hairlib import file_sha1

    _record_models(monkeypatch)
    w = World(settings, prompt="a woman with a ponytail", hair={"source": "library", "pick": None})
    plain = w.chain()["prep"]
    if "hair_base_color" not in plain.files:
        pytest.skip("the faked hairstyle fit writes no hair colour")
    hair = _read(plain, "hair_base_color", settings)
    v = _adjust(w, plain, {"tint": -30})
    assert (_read(v, "hair_base_color", settings) == tint.lut(-30)[hair]).all()
    assert v.metrics["body_glb_hash"] == file_sha1(path_of(v, "glb", settings)) != plain.metrics["body_glb_hash"]
