"""PL-449: the hair highlight on hair that shares the body's textures."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vgac import hair, hairmat
from vgac.stages import export, hair_detail

SANDBOX = Path(__file__).resolve().parents[2] / "unity-sandbox" / "Assets"
HAIR_LAB = np.array([[15.0, 10.0, 8.0], [70.0, 15.0, 20.0]])  # hair, skin


def plane(n: int = 20, size: float = 0.2) -> dict[str, np.ndarray]:
    """A flat square of n x n cells in the x-y plane, its texture coordinates the square itself."""
    g = np.linspace(0.0, 1.0, n + 1)
    u, v = np.meshgrid(g, g)
    uv = np.stack([u.ravel(), v.ravel()], axis=1)
    verts = np.column_stack([uv * size, np.zeros(len(uv))])
    faces = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            faces += [[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]]
    faces = np.array(faces)
    return {"verts": verts, "faces": faces, "uv": uv, "vnormals": np.tile([0.0, 0.0, 1.0], (len(verts), 1))}


def dark_texture(T: int = 128) -> np.ndarray:
    from vgac import face  # noqa: PLC0415

    x = np.linspace(0, 1, 64)
    rgb = np.stack(np.meshgrid(x, x, x), axis=-1).reshape(-1, 3)
    best = rgb[np.argmin(((face.to_lab(rgb) - HAIR_LAB[0]) ** 2).sum(axis=1))]
    return np.tile(best, (T, T, 1))


def test_the_region_takes_grown_triangles_only_where_the_outline_agrees():
    found = {"tris": np.array([True, False, False, False])}
    grown = np.array([True, True, True, False])
    assert hair_detail.shine_region(found, grown).tolist() == [True, False, False, False]
    found["outline_tris"] = np.array([False, True, False, True])
    assert hair_detail.shine_region(found, grown).tolist() == [True, True, False, False]


def test_layout_keeps_the_bodys_texture_coordinates_exactly(tmp_path):
    m = plane(3)
    m["uv"] = m["uv"] / 3.0
    tris = np.arange(len(m["faces"])) % 2 == 0
    p = hairmat.write_layout(m, tris, tmp_path / "hair_layout.json", 1024)
    lay = hairmat.read_layout(p)
    assert np.array_equal(lay["uv"], m["uv"][m["faces"][tris]])
    assert np.allclose(lay["corners"], m["verts"][m["faces"][tris]])


def test_flow_weight_is_zero_off_the_hair_and_fades_only_toward_left_out_hair(monkeypatch):
    m = plane()
    monkeypatch.setattr(hairmat, "strand_flow", lambda mesh, pos, nrm, *a: np.tile([0.0, -1.0, 0.0], (len(pos), 1)))
    centre = m["verts"][m["faces"]].mean(axis=1)
    tris = centre[:, 0] < 0.1  # the left half
    T = 128
    base = dark_texture(T)
    rgba = hairmat.shine_flow_map(m, tris, base, HAIR_LAB, 0)
    mid = rgba[T // 2]
    assert mid[20, 2] == 255  # deep inside
    assert mid[T // 2 - 2, 2] < 60  # beside hair-coloured triangles left out of the region
    assert mid[20, 0] == 128 or abs(int(mid[20, 0]) - 128) <= 2  # the strands run down the texture: u 0, v -1
    assert mid[20, 1] < 5
    skin = base.copy()
    skin[:, : T // 4] = [0.3, 0.8, 0.3]  # far from the hair colour
    assert hairmat.shine_flow_map(m, tris, skin, HAIR_LAB, 0)[T // 2, 8, 2] == 0  # skin inside a hair triangle
    protect = np.ones((T, T))
    assert hairmat.shine_flow_map(m, tris, base, HAIR_LAB, 0, protect)[T // 2, 20, 2] == 0  # the face's features


def test_glb_hair_material_takes_the_bodys_textures_and_keeps_its_name(tmp_path):
    p = tmp_path / "a.glb"
    gltf = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": 4}], "materials": [
        {"name": "K_Body", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}, "normalTexture": {"index": 1}},
        {"name": "K_Hair"}]}
    hairmat._write_glb(p, gltf, b"\0\0\0\0")
    assert hairmat.glb_share_material(p)
    mats = hairmat._read_glb(p)[0]["materials"]
    assert mats[1] == {**mats[0], "name": "K_Hair"}
    assert not hairmat.glb_share_material(p, material_suffix="_Nothing")


def test_urp_shader_is_versioned_apart_and_copied(tmp_path):
    src = SANDBOX / "VgacShaders" / "VgacHairURP.shader"
    assert export.urp_shader_version(src) == 1 and export.shader_version(src) is None
    dest = tmp_path / "p" / "VgacHairURP.shader"
    assert export.sync_urp_shader(src, dest)["action"] == "copied"
    assert export.sync_urp_shader(src, dest)["action"] == "current"
    text = src.read_text(encoding="utf-8")
    assert "PackageRequirements" in text and "UniversalForwardOnly" in text
    assert "guid:" in src.with_name(src.name + ".meta").read_text(encoding="utf-8")


def test_importer_knows_the_shared_mode():
    cs = (SANDBOX / "Editor" / "VgacImport.cs").read_text(encoding="utf-8")
    assert '"-vgacHairShared"' in cs and 'mat.SetFloat("_MetalKeep", a.hairShared ? 1f : 0f)' in cs


def test_shine_points_skip_phone_budgets(tmp_path):
    from types import SimpleNamespace

    sc = SimpleNamespace(asset=SimpleNamespace(category="humanoid"), platform="mobile_low", budget={"texture": 1024})
    m = plane()
    out = tmp_path / "hair_shine.json"
    rec = hair_detail.shine_points(sc, m, np.ones(len(m["faces"]), dtype=bool), HAIR_LAB, 0, dark_texture(), {}, out)
    assert rec == {"applies": False, "reason": "phone"} and not out.exists()
    sc.platform, sc.budget = None, {"texture": 2048}
    assert hair_detail.shine_points(sc, m, np.ones(len(m["faces"]), dtype=bool), HAIR_LAB, 0, dark_texture(), {}, out)["use"]
    doc = json.loads(out.read_text())
    assert len(doc["points"]) == len(m["faces"]) and doc["lab"] == hairmat.median_lab(
        m, np.ones(len(m["faces"]), dtype=bool), dark_texture()).round(3).tolist()


def _unity_stub(tmp_path, monkeypatch, metrics):
    from types import SimpleNamespace

    monkeypatch.setattr(export, "_is_humanoid", lambda sc: False)
    monkeypatch.setattr(export, "_speed_scale", lambda sc, h: None)
    monkeypatch.setattr(export, "engine_args", lambda sc: {})
    monkeypatch.setattr(export, "_write_finger_limits", lambda sc, h: None)
    monkeypatch.setattr(export, "showcase_sky", lambda: None)
    return SimpleNamespace(dir=tmp_path, platform="pc_mid", settings=SimpleNamespace(clips_libraries={}),
                           version=SimpleNamespace(metrics=metrics, files={}))


def test_importer_is_told_when_the_hair_shares_the_bodys_textures(tmp_path, monkeypatch):
    sc = _unity_stub(tmp_path, monkeypatch, {"hair_material": {"ok": True, "source": "shared"}})
    (tmp_path / "hair_flow.png").write_bytes(b"x")
    args = export._unity_args(sc, {}, "n")[0]
    assert args["-vgacHair"] == "on" and args["-vgacHairShared"] == "on"


def test_no_hair_list_means_no_layout_and_no_hair_material(tmp_path, monkeypatch):
    from types import SimpleNamespace

    # a non-humanoid or hairless clean-up writes no hair_shine list
    prep = SimpleNamespace(metrics={})
    sc = SimpleNamespace(dir=tmp_path, stage_version=lambda s: prep if s == "prep" else None, lineage_file=lambda *a: None)
    got = export.shine_inputs(sc, tmp_path / "a.glb", tmp_path / "base.png")
    assert got == {}
    look = {"shading": "smooth"}
    assert "--hair-layout" not in export.pack_args("in.glb", "out", "n", [], "none", ["glb"], look, hair=got or None)
    args = export._unity_args(_unity_stub(tmp_path, monkeypatch, {}), {}, "n")[0]
    assert "-vgacHair" not in args and "-vgacHairShared" not in args


def test_no_highlight_once_the_shape_changed(tmp_path, monkeypatch):
    from types import SimpleNamespace

    listed = tmp_path / "hair_shine.json"
    m = plane()
    points = m["verts"][m["faces"]].mean(axis=1)
    listed.write_text(json.dumps({"points": (points + 5.0).tolist(), "centres": HAIR_LAB.tolist(), "hair_i": 0, "lab": [0, 0, 0]}))
    monkeypatch.setattr(export.face, "load_mesh", lambda p: m)
    sc = SimpleNamespace(dir=tmp_path, stage_version=lambda s: SimpleNamespace(metrics={}) if s == "prep" else None,
                         lineage_file=lambda *a: listed)
    assert export.shine_inputs(sc, tmp_path / "a.glb", tmp_path / "base.png") == {}
    assert not (tmp_path / "hair_layout.json").exists()
