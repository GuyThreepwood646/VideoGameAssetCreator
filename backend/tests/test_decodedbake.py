"""Keeping the decoded 3D build and baking the clean-up step's maps from it: the graphs, the kept file's layout, the
colour moves made again, the route, and the final mesh written back into the 3D step's frame. No card."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from test_colourmatch import _box_glb, _picture_of, _tinted, _two_tone
from test_great_assets_laneb import BACKEND, _blender
from vgac import colourmatch, decodedbake, face, library
from vgac.blender import bake_target
from vgac.graphs import decodedbake as graphs
from vgac.graphs.pixal3d import pixal3d_graph
from vgac.graphs.trellis import convert_graph

PACK = Path(__file__).resolve().parents[2] / "comfy-nodes" / "vgac-nodes"


def _format():
    spec = importlib.util.spec_from_file_location("vgac_nodes_decoded_format", PACK / "decoded_format.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- graphs -------------------------------------------------------------------------------------------------------


def test_keeping_the_build_adds_one_node_and_changes_nothing_else():
    g = convert_graph("a.png", "p")
    kept = graphs.with_decoded(g, "p")
    assert graphs.SAVE_NODE not in g and {k: v for k, v in kept.items() if k != graphs.SAVE_NODE} == g
    node = kept[graphs.SAVE_NODE]
    assert node["inputs"]["mesh"] == ["refdec", 0] and node["inputs"]["voxel_colors"] == ["dtex", 0]
    four = pixal3d_graph({v: f"{v}.png" for v in ("front", "left", "back", "right")}, "p")
    assert "refdec" in four and "dtex" in four


def test_the_bake_uses_the_3d_steps_surface_and_settings():
    step3 = convert_graph("a.png", "p", tex=1024)
    g = graphs.bake_graph("F:/x/decoded.npz", "F:/x/target.npz", "p", 1024)
    assert g["nrm"]["inputs"]["high_poly"] == ["remesh", 0] and g["ao"]["inputs"]["high_poly"] == ["remesh", 0]
    assert g["remesh"]["inputs"] == {**step3["remesh"]["inputs"], "mesh": ["kept", 0]}
    for node in ("nrm", "ao"):
        differing = {"low_poly", "high_poly"}
        assert {k: v for k, v in g[node]["inputs"].items() if k not in differing} == {k: v for k, v in step3[node]["inputs"].items() if k not in differing}
        assert g[node]["inputs"]["low_poly"] == ["tgt", 0]
    assert g["bake"]["inputs"] == {"mesh": ["tgt", 0], "voxel_colors": ["kept", 1], "reference_mesh": ["kept", 0], "texture_size": 1024}
    links = [v for n in g.values() for v in n["inputs"].values() if isinstance(v, list)]
    assert all(link[0] in g for link in links)
    assert {"s_base", "s_met", "s_rough", "s_nrm", "s_ao"} <= set(g)


def test_a_look_without_a_normal_map_bakes_none():
    g = graphs.bake_graph("d", "t", "p", 512, normal=False)
    assert "nrm" not in g and "s_nrm" not in g


# --- the kept file ------------------------------------------------------------------------------------------------


def test_the_kept_file_reads_back(tmp_path):
    fmt = _format()
    rng = np.random.default_rng(0)
    v = rng.uniform(-0.5, 0.5, (200, 3))
    f = rng.integers(0, 200, (300, 3))
    c = rng.integers(0, 1024, (400, 3))
    col = rng.uniform(0, 1, (400, 6))
    path = tmp_path / "decoded.npz"
    np.savez_compressed(path, **fmt.pack(v, f, c, col, 1024))
    with np.load(path) as data:
        v2, f2, c2, col2, res = fmt.unpack(data)
    assert res == 1024 and np.array_equal(f2, f) and np.array_equal(c2, c)
    assert np.abs(v2 - v).max() <= 1.0 / fmt.STEPS and np.abs(col2 - col).max() < 1e-3


# --- the colour moves made again ----------------------------------------------------------------------------------


@pytest.mark.parametrize("chroma", [False, True])
def test_replay_makes_the_moves_the_match_made(tmp_path, chroma):
    glb, png, tex = _box_glb(tmp_path, level=0.45)
    built = _two_tone(tex, dark_to=0.12, light_to=0.60)
    shown = _tinted(_two_tone(tex, dark_to=0.30, light_to=0.70), 6.0, 2.0) if chroma else _two_tone(tex, dark_to=0.30, light_to=0.72)
    Image.fromarray(face.to_uint8(built)).save(png)
    before = face.read_rgb(png)
    picture = _picture_of(glb, shown, tmp_path, l_shift=0.0)
    rec = colourmatch.match_base_colour(glb, picture, png, chroma=chroma, regions=chroma)
    assert rec["applied"]
    rec = json.loads(json.dumps(rec))  # as it comes back from the version's metrics
    again = colourmatch.replay(before, rec)
    assert np.abs(face.to_uint8(again).astype(int) - face.to_uint8(face.read_rgb(png)).astype(int)).max() <= 1
    assert np.abs(face.to_uint8(again).astype(int) - face.to_uint8(before).astype(int)).max() > 3


def test_a_roof_move_cannot_be_made_again():
    rec = {"applied": True, "roof_lift": {"mode": "roof_lift"}}
    assert not colourmatch.replayable(rec)
    with pytest.raises(ValueError):
        colourmatch.replay(np.zeros((2, 3)), rec)
    assert colourmatch.replayable({"roof_lift": {"mode": "none"}}) and colourmatch.replayable(None)


# --- the route ----------------------------------------------------------------------------------------------------


def test_route(monkeypatch, tmp_path):
    monkeypatch.setattr(library, "version_file", lambda v, key, settings=None: tmp_path / "decoded.npz" if v.kept else None)
    on = {decodedbake.CATEGORY_KEY: True}

    def mesh(kept=True, remesh=True, **metrics):
        return SimpleNamespace(kept=kept, params={"remesh": remesh}, metrics=metrics)

    assert decodedbake.route({}, mesh(), False, False) == (None, None)
    assert decodedbake.route(on, mesh(), False, False) == (tmp_path / "decoded.npz", None)
    assert decodedbake.route(on, mesh(kept=False), False, False) == (None, "no_kept_build")
    assert decodedbake.route(on, None, False, False) == (None, "no_kept_build")
    assert decodedbake.route(on, mesh(remesh=False), False, False) == (None, "rebuild_off")
    assert decodedbake.route(on, mesh(), True, False) == (None, "mirrored")
    assert decodedbake.route(on, mesh(head_build={"used": True}), False, False) == (None, "joined_head")
    assert decodedbake.route(on, mesh(lightness_match={"roof_colour": {"mode": "roof_colour"}}), False, False) == (None, "roof_colour")
    from vgac import guidance

    assert {"no_kept_build", "rebuild_off", "mirrored", "joined_head", "roof_colour", "bake_failed"} == set(guidance.BAKE_SOURCE_NOTES)


# --- the final mesh back in the 3D step's frame -------------------------------------------------------------------


def test_the_target_is_written_back_where_the_import_had_it():
    a = np.radians(30.0)
    placed = np.array([[np.cos(a) * 2.0, -np.sin(a) * 2.0, 0, 0.3], [np.sin(a) * 2.0, np.cos(a) * 2.0, 0, -0.1], [0, 0, 2.0, 0.9], [0, 0, 0, 1]])
    original = np.array([[0.1, 0.2, 0.3], [-0.2, 0.0, 0.1], [0.0, 0.1, -0.4]])
    normal = np.array([[0.0, 0.0, 1.0]] * 3)
    tangent = np.array([[1.0, 0.0, 0.0]] * 3)
    turn = placed[:3, :3] / 2.0
    out = bake_target.target_arrays(original @ placed[:3, :3].T + placed[:3, 3], [[0.25, 0.2]] * 3, normal @ turn.T, tangent @ turn.T,
                                    [1.0, 1.0, -1.0], placed)
    assert np.allclose(out["vertices"], bake_target.to_model_axes(original), atol=1e-6)
    assert np.allclose(out["normals"], bake_target.to_model_axes(normal), atol=1e-6)
    assert np.allclose(out["tangents"][:, :3], bake_target.to_model_axes(tangent), atol=1e-6)
    assert np.allclose(out["tangents"][:, 3], [-1.0, -1.0, 1.0]) and np.allclose(out["uvs"], [[0.25, 0.8]] * 3)


def test_blender_prep_writes_the_target_in_the_models_own_frame(tmp_path):
    exe = _blender()
    if not exe:
        pytest.skip("Blender not installed")
    glb, png, _ = _box_glb(tmp_path)
    maps = tmp_path / "maps.json"
    maps.write_text(json.dumps({"base_color": str(png)}), encoding="utf-8")
    out = tmp_path / "out" / "prep.glb"
    run = subprocess.run([exe, "-b", "--factory-startup", "-t", "2", "--python", str(BACKEND / "vgac" / "blender" / "prep.py"), "--",
                          str(glb), str(out), "box", "--size", "2.5", "--yaw", "90", "--maps", str(maps), "--tex", "256",
                          "--rebake", "always", "--rebake-source", "decoded"], capture_output=True, text=True, timeout=300, env=dict(os.environ))
    report = json.loads((out.parent / "prep_report.json").read_text()) if (out.parent / "prep_report.json").is_file() else None
    assert report, run.stdout[-3000:] + run.stderr[-3000:]
    assert not report["rebaked"] and Path(report["bake_target"]).is_file() and not (out.parent / "base_color.png").is_file()
    import trimesh

    source = trimesh.load(glb, force="mesh")
    with np.load(report["bake_target"]) as t:
        corners = t["vertices"]
        assert len(corners) == 3 * report["triangles"] and np.allclose(np.linalg.norm(t["normals"], axis=1), 1.0, atol=1e-3)
    gap = np.linalg.norm(corners[:, None] - np.asarray(source.vertices)[None], axis=2).min(axis=1)
    assert gap.max() < 1e-5


# --- the bake's own handling of the maps --------------------------------------------------------------------------


def test_the_baked_maps_get_the_green_turn_and_the_colour_moves_and_go_into_the_model(tmp_path):
    glb, png, tex = _box_glb(tmp_path, level=0.45)
    folder = tmp_path / "version"
    folder.mkdir()
    target = folder / "prep_bake_target.npz"
    target.write_bytes(b"x")
    drawn = {"base_color": (100, 100, 100), "metallic": (0, 0, 0), "roughness": (128, 128, 128), "normal": (128, 200, 255), "ao": (255, 255, 255)}
    sent = {}

    async def comfy(graph, **kw):
        sent.update(graph=graph, instance=kw.get("instance"))
        return {}

    async def download_image(entry, node, dest, instance=None):
        Image.new("RGB", (256, 256), drawn[graphs.IMAGE_NODES[node]]).save(dest)
        return dest

    sc = SimpleNamespace(dir=folder, prefix=lambda tag="": "p/" + tag, comfy=comfy, download_image=download_image,
                         ctx=SimpleNamespace(), settings=SimpleNamespace(stage_instances={"mesh": "a"}))
    record = {"applied": True, "lightness": {"mode": "l_shift", "shift": [10.0, 0.0, 0.0]}}
    mesh_v = SimpleNamespace(params={"remesh": True}, resolved=None, metrics={"lightness_match": record})
    report = asyncio.run(decodedbake.bake(sc, {"rebaked": False, "bake_target": str(target)}, mesh_v, tmp_path / "decoded.npz", glb, 256, True))
    assert report["rebaked"] and set(report["rebake_maps"]) == set(drawn) and sent["instance"] == "a" and not target.exists()
    assert np.array(Image.open(folder / "normal.png"))[0, 0].tolist() == [128, 55, 255]
    base = face.read_rgb(folder / "base_color.png")
    expected = colourmatch.replay(np.full((1, 3), 100 / 255.0), record)
    assert np.abs(base[0, 0] - expected[0]).max() < 1.5 / 255


# --- switched off: a category without the key ----------------------------------------------------------------------


def _step3_build(tmp_path, monkeypatch, category, remesh=True):
    """One real _trellis_build with a stand-in engine. -> (the graph sent, the version folder, metrics, sc)."""
    import trimesh

    from vgac.stages import mesh as mesh_stage

    folder = tmp_path / ("on" if category else "off")
    folder.mkdir()
    sent: list = []
    fetched: list = []

    async def comfy(graph, **kw):
        sent.append(graph)
        return {"elapsed_seconds": 1.0, "outputs": {}}

    async def download_mesh(entry, dest, instance=None):
        trimesh.creation.box().export(dest)
        return dest

    async def fetch(sc, entry, dest):
        fetched.append(dest)
        dest.write_bytes(b"kept")
        return 4

    monkeypatch.setattr(decodedbake, "fetch", fetch)
    sc = SimpleNamespace(dir=folder, category=category, prefix=lambda tag="": "p", comfy=comfy, download_mesh=download_mesh,
                         progress=lambda *a, **k: None, version=SimpleNamespace(metrics={}, params={}, stage="mesh"))
    built = asyncio.run(mesh_stage._trellis_build(sc, "in.png", 0, 7, 49000, 2048, 1024, remesh, 1, False, None))
    return sent[0], folder, built["metrics"], sc, fetched


def test_without_the_key_the_3d_step_sends_its_own_graph_and_keeps_nothing(tmp_path, monkeypatch):
    graph, folder, metrics, sc, fetched = _step3_build(tmp_path, monkeypatch, {})
    assert graph == convert_graph("in.png", "p", 49000, 2048, 1024, 7, True, padding=1, tex_steps=24)
    assert not fetched and "decoded_bytes" not in metrics and not list(folder.glob("*.npz"))
    registered: list = []
    sc.register = lambda *a: registered.append(a)
    decodedbake.register(sc)
    assert not registered


def test_with_the_key_the_3d_step_adds_the_keeping_node(tmp_path, monkeypatch):
    graph, folder, metrics, _, fetched = _step3_build(tmp_path, monkeypatch, {decodedbake.CATEGORY_KEY: True})
    plain = convert_graph("in.png", "p", 49000, 2048, 1024, 7, True, padding=1, tex_steps=24)
    assert graph == graphs.with_decoded(plain, "p") and fetched == [folder / decodedbake.FILE] and metrics["decoded_bytes"] == 4


def test_with_the_rebuild_off_the_3d_step_writes_no_kept_build(tmp_path, monkeypatch):
    graph, folder, metrics, _, fetched = _step3_build(tmp_path, monkeypatch, {decodedbake.CATEGORY_KEY: True}, remesh=False)
    assert graph == convert_graph("in.png", "p", 49000, 2048, 1024, 7, False, padding=1, tex_steps=24)
    assert not fetched and "decoded_bytes" not in metrics and not list(folder.glob("*.npz"))


def test_no_category_sets_the_key():
    import yaml

    for path in (BACKEND / "vgac" / "data" / "categories").glob("*.yaml"):
        assert decodedbake.CATEGORY_KEY not in yaml.safe_load(path.read_text(encoding="utf-8")), path.name


def _prep_sc(tmp_path, category, report):
    calls: list = []
    metrics: dict = {}

    async def blender(script, args, **kw):
        calls.append((script, list(args)))
        body = dict(report)
        if "--rebake-source" in args:
            body = {"rebaked": False, "bake_target": str(tmp_path / "target.npz")}
        (tmp_path / "prep_report.json").write_text(json.dumps(body), encoding="utf-8")

    async def comfy(graph, **kw):
        raise AssertionError("no card work without the key")

    sc = SimpleNamespace(dir=tmp_path, category=category, blender=blender, comfy=comfy, settings=None, prefix=lambda tag="": "p",
                         ctx=SimpleNamespace(), set_metrics=lambda **kw: metrics.update(kw),
                         version=SimpleNamespace(params={}, metrics={}))
    return sc, calls, metrics


def test_without_the_key_the_clean_up_runs_blender_once_as_before(tmp_path, monkeypatch):
    monkeypatch.setattr(library, "version_file", lambda v, key, settings=None: tmp_path / "decoded.npz")
    report = {"rebaked": True, "rebake_seconds": 3.0}
    sc, calls, metrics = _prep_sc(tmp_path, {}, report)
    args = ["in.glb", "out.glb", "mesh", "--rebake", "auto"]
    out = asyncio.run(decodedbake.blender_prep(sc, args, SimpleNamespace(metrics={}, params={}), False, False, tmp_path / "out.glb", 256, True))
    assert calls == [("prep.py", args)] and out == report and not any(k.startswith("bake_") for k in metrics)


def test_a_failed_card_bake_falls_back_to_the_blender_bake_and_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(library, "version_file", lambda v, key, settings=None: tmp_path / "decoded.npz")

    async def broken(*a, **k):
        raise RuntimeError("no such node")

    monkeypatch.setattr(decodedbake, "bake", broken)
    report = {"rebaked": True, "rebake_seconds": 3.0}
    sc, calls, metrics = _prep_sc(tmp_path, {decodedbake.CATEGORY_KEY: True}, report)
    args = ["in.glb", "out.glb", "mesh"]
    out = asyncio.run(decodedbake.blender_prep(sc, args, SimpleNamespace(metrics={}, params={}), False, False, tmp_path / "out.glb", 256, True))
    assert [c[1] for c in calls] == [[*args, "--rebake-source", "decoded"], args] and out == report
    assert metrics["bake_source"] == "3d_step_maps" and metrics["bake_source_reason"] == "bake_failed" and metrics["bake_source_note"]


def test_a_3d_model_built_with_the_rebuild_off_is_not_baked_from_its_kept_build(tmp_path, monkeypatch):
    monkeypatch.setattr(library, "version_file", lambda v, key, settings=None: tmp_path / "decoded.npz")

    async def never(*a, **k):
        raise AssertionError("no card bake for this model")

    monkeypatch.setattr(decodedbake, "bake", never)
    report = {"rebaked": True, "rebake_seconds": 3.0}
    sc, calls, metrics = _prep_sc(tmp_path, {decodedbake.CATEGORY_KEY: True}, report)
    args = ["in.glb", "out.glb", "mesh"]
    mesh_v = SimpleNamespace(metrics={}, params={"remesh": False})
    out = asyncio.run(decodedbake.blender_prep(sc, args, mesh_v, False, False, tmp_path / "out.glb", 256, True))
    assert calls == [("prep.py", args)] and out == report
    assert metrics["bake_source"] == "3d_step_maps" and metrics["bake_source_reason"] == "rebuild_off"
    assert "rebuild turned off" in metrics["bake_source_note"]


# --- the node pack: new nodes only ----------------------------------------------------------------------------------


def test_the_node_pack_still_offers_every_earlier_node_beside_the_new_ones(monkeypatch):
    import sys
    from unittest import mock

    for name in ("folder_paths", "torch", "torch.nn", "torch.nn.functional", "trimesh"):
        monkeypatch.setitem(sys.modules, name, mock.MagicMock(name=name))
    monkeypatch.setitem(sys.modules, "server", None)  # no server: the host check logs and carries on
    spec = importlib.util.spec_from_file_location("vgac_nodes_pack", PACK / "__init__.py", submodule_search_locations=[str(PACK)])
    pack = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, pack)
    try:
        spec.loader.exec_module(pack)
        classes = pack.NODE_CLASS_MAPPINGS
        earlier = {"VGACLoadTrimesh", "VGACSaveTrimesh", "VGACTrellisShapeDecode", "VGACTrellisTextureDecode", "VGACThinMesh"}
        new = {"VGACSaveDecoded", "VGACLoadDecoded", "VGACLoadBakeTarget", "VGACBakeNormal"}
        assert set(classes) == earlier | new == set(pack.NODE_DISPLAY_NAME_MAPPINGS)
        assert {classes[n].__module__.rsplit(".", 1)[-1] for n in new} == {"decoded_io"}
        assert classes["VGACThinMesh"].__module__.endswith("mesh_thin") and classes["VGACLoadTrimesh"].__module__ == spec.name
    finally:
        for key in [k for k in sys.modules if k.startswith(spec.name + ".")]:
            del sys.modules[key]
