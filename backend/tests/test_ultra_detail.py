"""Ultra Detail (vgac/ultra_detail.py, graphs/ultra_detail.py, comfy-nodes/vgac-nodes/ultra_detail_*): self-contained in
VGAC, run as a ComfyUI prompt on a held 3D card, used only as the normal-map bake source, hidden until installed.

Torch-free: the node's torch module is never imported here; its torch-free helpers are loaded from the node folder."""

from __future__ import annotations

import asyncio
import importlib
import json
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vgac import extras, guidance, preflight, reference, ultra_detail
from vgac.graphs import ultra_detail as ud_graph

BACKEND = Path(__file__).resolve().parent.parent
REPO = BACKEND.parent
NODES = REPO / "comfy-nodes" / "vgac-nodes"
NODE_FILES = ["ultra_detail_core.py", "ultra_detail_model.py", "ultra_detail_node.py", "ultra_detail_mc_table.py"]


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 30))


def node_module(name: str):
    """A module of the node folder, imported under a stand-in package so the pack's __init__ (which needs ComfyUI)
    is not run."""
    pkg = "vgac_nodes_under_test"
    if pkg not in sys.modules:
        mod = types.ModuleType(pkg)
        mod.__path__ = [str(NODES)]
        sys.modules[pkg] = mod
    return importlib.import_module(f"{pkg}.{name}")


# --- self-contained ------------------------------------------------------------------------------------------------


def test_nothing_points_into_another_project():
    files = [BACKEND / "vgac" / "ultra_detail.py", BACKEND / "vgac" / "stages" / "prep.py",
             BACKEND / "vgac" / "graphs" / "ultra_detail.py", BACKEND / "vgac" / "extras.py",
             *[NODES / f for f in NODE_FILES]]
    for f in files:
        text = f.read_text(encoding="utf-8").lower()
        assert "f:\\projects\\image-to-3dlab" not in text and "f:/projects/image-to-3dlab" not in text, f
        if f.parent == NODES:
            # the credit names AssetFurnace's public repository; no path or import into it
            assert "import image_to_3dlab" not in text and "from image_to_3dlab" not in text, f
            assert text.replace("github.com/bingeljell/image-to-3dlab", "").count("image-to-3dlab") <= 1, f
        else:
            assert "image-to-3dlab" not in text and "image_to_3dlab" not in text, f


def test_every_ported_file_carries_the_credit():
    for f in ("ultra_detail_core.py", "ultra_detail_model.py", "ultra_detail_node.py"):
        head = (NODES / f).read_text(encoding="utf-8").splitlines()[0]
        assert head == ("# Ported from AssetFurnace (image-to-3dlab), https://github.com/Bingeljell/image-to-3dlab, "
                        "Apache-2.0; changed for VGAC."), f
    assert "BSD-3-Clause" in (NODES / "ultra_detail_mc_table.py").read_text(encoding="utf-8").splitlines()[0]


def test_the_node_is_registered_in_the_pack():
    init = (NODES / "__init__.py").read_text(encoding="utf-8")
    assert "ultra_detail_node" in init and "ultra_detail_node.NODE_CLASS_MAPPINGS" in init
    node = node_module("ultra_detail_node")
    assert set(node.NODE_CLASS_MAPPINGS) == {"VGACUltraDetailRefine"}
    # torch loads only when the node runs: the module itself imports none
    assert "import torch" not in (NODES / "ultra_detail_node.py").read_text(encoding="utf-8")


# --- the node's torch-free parts ---------------------------------------------------------------------------------------


def test_shibboleth_refuses_vecshape_and_qwen_and_a_foreign_file():
    core = node_module("ultra_detail_core")
    p = "shape_transformers_1024."
    good = [p + "blocks.0.attn1.to_q.weight", p + "decoder.final_layer.linear.weight", p + "x_embedder.weight"]
    assert core.shibboleth_check(good, prefix=p) == sorted(good)
    for bad in ("vecshape.encoder.weight", "qwen.layers.0.weight", p + "cam_decoder.w"):
        with pytest.raises(ValueError):
            core.shibboleth_check([*good, bad], prefix=p)
    with pytest.raises(ValueError):
        core.shibboleth_check([p + "x_embedder.weight"], prefix=p)


def test_modes_are_assetfurnaces_own():
    core = node_module("ultra_detail_core")
    best, fast = core.get_mode("best"), core.get_mode("fast")
    assert (best.resolution, best.steps, best.cfg, best.window_size, best.weights_subdir) == (1024, 15, 4.0, 32, "mlx-1024")
    assert (fast.resolution, fast.steps, fast.cfg, fast.window_size, fast.weights_subdir) == (512, 15, 4.0, 0, "mlx-512")
    with pytest.raises(ValueError):
        core.get_mode("ultra")


def test_remnant_parts_drops_specks_but_keeps_the_largest():
    core = node_module("ultra_detail_core")
    assert core.remnant_parts([50_000, 30, 2_000]) == [0, 2]
    assert core.remnant_parts([20, 10]) == [0]
    assert core.remnant_parts([]) == []


def test_the_sculpt_goes_back_onto_the_starter_mesh():
    """The voxelizer's move (centre, then 1.9 / extent times a shrink) is undone exactly by to_source_frame."""
    core = node_module("ultra_detail_core")
    rng = np.random.default_rng(1)
    verts = rng.normal(size=(200, 3)) * [0.4, 0.9, 0.3] + [1.0, 0.85, -0.2]
    low, high = verts.min(0), verts.max(0)
    center, factor = (low + high) / 2, 1.9 / float((high - low).max()) * 0.97
    model_cube = (verts - center) * factor / 2.0  # what the marching cubes give: half the model's [-1, 1] space
    assert np.allclose(core.to_source_frame(model_cube, center, factor), verts)


def test_missing_files_names_each_absent_file(tmp_path):
    core = node_module("ultra_detail_core")
    assert len(core.missing_files(tmp_path, "best")) == 4
    (tmp_path / "mlx-1024").mkdir()
    (tmp_path / "mlx-1024" / "shape_transformers_1024.safetensors").write_bytes(b"x")
    (tmp_path / "mlx-1024" / "shape_transformers_1024_config.json").write_text("{}")
    (tmp_path / "dinov3-vith16plus").mkdir()
    (tmp_path / "dinov3-vith16plus" / "model.safetensors").write_bytes(b"x")
    (tmp_path / "dinov3-vith16plus" / "config.json").write_text("{}")
    assert core.missing_files(tmp_path, "best") == []
    assert len(core.missing_files(tmp_path, "fast")) == 2


def test_the_node_writes_only_a_glb_at_an_absolute_path(tmp_path):
    node = node_module("ultra_detail_node")
    core = node_module("ultra_detail_core")
    w = tmp_path / "w"
    for rel in ("mlx-1024/shape_transformers_1024.safetensors", "mlx-1024/shape_transformers_1024_config.json",
                "dinov3-vith16plus/model.safetensors", "dinov3-vith16plus/config.json"):
        (w / rel).parent.mkdir(parents=True, exist_ok=True)
        (w / rel).write_bytes(b"x")
    mesh, pic = tmp_path / "m.glb", tmp_path / "f.png"
    mesh.write_bytes(b"g")
    pic.write_bytes(b"p")
    ok = node.check_paths(str(mesh), str(pic), str(w), str(tmp_path / "out.glb"), "best")
    assert ok[3] == tmp_path / "out.glb"
    with pytest.raises(ValueError):
        node.check_paths(str(mesh), str(pic), str(w), str(tmp_path / "out.py"), "best")
    with pytest.raises(ValueError):
        node.check_paths("m.glb", str(pic), str(w), str(tmp_path / "out.glb"), "best")
    with pytest.raises(FileNotFoundError):
        node.check_paths(str(mesh), str(pic), str(w), str(tmp_path / "nowhere" / "out.glb"), "best")
    with pytest.raises(FileNotFoundError):
        node.check_paths(str(mesh), str(pic), str(w), str(tmp_path / "out.glb"), "fast")  # fast weights absent
    assert core.DEFAULT_MODE == ultra_detail.MODE


def test_the_marching_cubes_table_is_complete():
    import base64

    table = node_module("ultra_detail_mc_table")
    arr = np.frombuffer(base64.b64decode(table.CASES_B64), dtype=np.int8).reshape(table.CASES_SHAPE)
    assert arr.shape == (256, 16) and (arr[0] == -1).all() and list(arr[1][:3]) == [0, 8, 3]


# --- graph, setup check, provenance ------------------------------------------------------------------------------------


def test_graph_is_one_node_with_absolute_paths(tmp_path):
    g = ud_graph.ultra_detail_graph(tmp_path / "a.glb", tmp_path / "f.png", tmp_path / "w", tmp_path / "o.glb",
                                    mode="best", seed=7, target_faces=1000)
    assert list(g) == [ud_graph.REPORT_NODE]
    node = g[ud_graph.REPORT_NODE]
    assert node["class_type"] == "VGACUltraDetailRefine" == ud_graph.NODE_CLASS
    ins = node["inputs"]
    assert all(Path(ins[k]).is_absolute() for k in ("mesh_path", "image_path", "weights_dir", "out_path"))
    assert (ins["mode"], ins["seed"], ins["target_faces"]) == ("best", 7, 1000)
    # the graph sends no steps or guidance: the node uses the mode's own
    assert "steps" not in ins and "cfg" not in ins


def test_the_setup_check_knows_the_node_as_optional():
    found = [g for g in preflight.graph_nodes() if "VGACUltraDetailRefine" in g["classes"]]
    assert found and found[0]["required"] is False and found[0]["stage"] == "mesh"


def test_models_yaml_records_both_models():
    for mid in ultra_detail.MODEL_IDS:
        rec = reference.model_record(mid)
        assert rec["licence"] != "unknown", mid
    assert reference.model_record("ultra_detail_d3d")["licence"] == "MIT"
    assert "DINOv3" in reference.model_record("ultra_detail_dino")["licence"]


def test_report_of_reads_the_nodes_json():
    entry = {"outputs": {"ud": {"report": [json.dumps({"faces": 12, "seconds": 3.5})]}}}
    assert ultra_detail.report_of(entry) == {"faces": 12, "seconds": 3.5}
    assert ultra_detail.report_of({}) == {}
    assert ultra_detail.report_of({"outputs": {"ud": {"report": ["not json"]}}}) == {}


# --- installed or not --------------------------------------------------------------------------------------------------


def install(root: Path, variant: str = "bf16", mode: str = "best") -> None:
    """Sparse files of the pinned sizes (the check reads sizes only)."""
    def put(path: Path, size: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.truncate(size)

    for rel, (size, _sha, need) in ultra_detail.D3D_FILES.items():
        if need == mode:
            put(root / rel, size)
    for name, (size, _sha) in ultra_detail.DINO_VARIANTS[variant].items():
        put(root / ultra_detail.DINO_DIR / name, size)


def test_available_needs_the_refine_weights_and_either_encoder_copy(tmp_path, monkeypatch):
    monkeypatch.setenv(ultra_detail.WEIGHTS_ENV, str(tmp_path))
    assert not ultra_detail.available()
    install(tmp_path, "official")
    assert ultra_detail.available() and ultra_detail.dino_variant() == "official"
    (tmp_path / ultra_detail.DINO_DIR / "model.safetensors").write_bytes(b"short")  # a wrong size is not installed
    assert not ultra_detail.available()


def test_the_switch_is_hidden_until_installed(tmp_path, monkeypatch):
    monkeypatch.setenv(ultra_detail.WEIGHTS_ENV, str(tmp_path))
    names = lambda: [p["name"] for p in reference._schema("prep")]  # noqa: E731
    assert "ultra_detail" not in names()
    install(tmp_path)
    assert "ultra_detail" in names()


def test_the_extras_row_pins_every_file_and_names_the_licence(tmp_path, monkeypatch):
    monkeypatch.setenv(ultra_detail.WEIGHTS_ENV, str(tmp_path))
    specs = extras.ultra_detail_specs()
    assert len(specs) == 7 and all(len(s.sha256) == 64 and s.size > 0 for s in specs)
    assert all(ultra_detail.D3D_REVISION in s.urls[0] and s.urls[0].startswith("https://huggingface.co/dgrauet/") for s in specs)
    assert all(tmp_path in s.dest.parents for s in specs)
    row = extras.ultra_detail_row()
    assert row["installed"] is False and "DINOv3 License" in row["licence"] and "MIT" in row["licence"]
    assert row["blocked"] == "" and "accept" in row["note"]  # the MIT files can be fetched; the encoder is by hand
    install(tmp_path, "bf16")
    (tmp_path / ultra_detail.DINO_DIR / "model.safetensors").unlink()
    row = extras.ultra_detail_row()
    assert "huggingface.co/facebook/dinov3" in row["blocked"] and str(tmp_path) in row["blocked"]
    install(tmp_path, "bf16")
    assert extras.ultra_detail_row()["installed"] is True
    assert any(r["id"] == "ultra_detail" for r in extras.rows())


def test_the_encoder_pins_cover_the_copy_in_place():
    bf16 = ultra_detail.DINO_VARIANTS["bf16"]
    assert all(len(sha) == 64 for _size, sha in bf16.values())
    assert set(bf16) == set(ultra_detail.DINO_VARIANTS["official"])


# --- the clean-up's use ---------------------------------------------------------------------------------------------


class FakeClient:
    def __init__(self, name, node=True, reachable=True, total_gb=24.0, total_bytes=None):
        self.name, self.node, self.reachable, self.total_gb = name, node, reachable, total_gb
        self.total_bytes = total_bytes if total_bytes is not None else int(total_gb * 1024**3)

    async def vram_summary(self):
        return {"reachable": self.reachable, "devices": [{"vram_total": self.total_bytes}]}

    async def object_info(self, cls):
        return {cls: {}} if self.node else None


class FakeLease:
    def __init__(self, instance):
        self.instance, self.ended, self.interrupted = instance, False, False

    async def end(self, interrupt=False):
        self.ended, self.interrupted = True, interrupt


def fake_sc(tmp_path, clients, wait=None, picture=True):
    pic = tmp_path / "input_image.png"
    pic.write_bytes(b"png")
    metrics, models, sent = {}, [], []
    settings = SimpleNamespace(instances={n: object() for n in clients}, stage_instances={"mesh": "a"},
                               instance_capabilities={n: ["mesh"] for n in clients})
    ctx = SimpleNamespace(instance="host", wait_card=wait, progress=lambda *a: None, check_cancelled=lambda: None)

    async def comfy(graph, instance=None, **kw):
        sent.append((instance, graph))
        Path(graph["ud"]["inputs"]["out_path"]).write_bytes(b"glb")
        return {"outputs": {"ud": {"report": [json.dumps({"faces": 1234, "seconds": 9.0, "steps": 15})]}}}

    sc = SimpleNamespace(dir=tmp_path, settings=settings, ctx=ctx, client=lambda n: clients[n], comfy=comfy,
                         use_model=models.append, set_metrics=lambda **v: metrics.update(v),
                         lineage_file=lambda key, stages=None: pic if (picture and key == "input") else None)
    return sc, metrics, models, sent


def test_prep_skips_with_a_note_when_not_installed(tmp_path, monkeypatch):
    monkeypatch.setenv(ultra_detail.WEIGHTS_ENV, str(tmp_path / "none"))
    sc, metrics, models, sent = fake_sc(tmp_path, {"a": FakeClient("a")})
    assert run(ultra_detail.refine_for_prep(sc, tmp_path / "m.glb", ships_normal=True, has_maps=True)) is None
    assert metrics["ultra_detail"]["ran"] is False and metrics["ultra_detail"]["reason"] == "not_installed"
    assert metrics["ultra_detail"]["message"] == guidance.ultra_detail_skipped("not_installed") and not sent and not models


def test_prep_skips_a_look_without_a_normal_map(tmp_path, monkeypatch):
    monkeypatch.setenv(ultra_detail.WEIGHTS_ENV, str(tmp_path / "w"))
    install(tmp_path / "w")
    sc, metrics, _models, sent = fake_sc(tmp_path, {"a": FakeClient("a")})
    assert run(ultra_detail.refine_for_prep(sc, tmp_path / "m.glb", ships_normal=False, has_maps=True)) is None
    assert metrics["ultra_detail"]["reason"] == "no_normal_map" and not sent


def test_prep_runs_on_the_held_card_and_records_the_models(tmp_path, monkeypatch):
    monkeypatch.setenv(ultra_detail.WEIGHTS_ENV, str(tmp_path / "w"))
    install(tmp_path / "w")
    leases, asked = [], []

    async def wait(kind, cards, step="", timeout=0, on_tick=None):
        asked.append((kind, cards))
        leases.append(FakeLease("b"))
        return leases[-1], ""

    sc, metrics, models, sent = fake_sc(tmp_path, {"a": FakeClient("a"), "b": FakeClient("b", total_gb=12.0)}, wait=wait)
    mesh = tmp_path / "m.glb"
    out = run(ultra_detail.refine_for_prep(sc, mesh, ships_normal=True, has_maps=True))
    assert out == tmp_path / "ultra_detail.glb" and out.is_file()
    assert asked == [(ultra_detail.CARD_KIND, ["a", "b"])]  # the mesh step's card first
    assert sent[0][0] == "b" and leases[0].ended and not leases[0].interrupted
    ins = sent[0][1]["ud"]["inputs"]
    assert ins["image_path"] == str((tmp_path / "input_image.png").resolve())  # the picture the mesh was built from
    assert ins["mesh_path"] == str(mesh.resolve()) and ins["mode"] == "best"
    assert models == list(ultra_detail.MODEL_IDS)
    m = metrics["ultra_detail"]
    assert m["ran"] is True and m["card"] == "b" and m["faces"] == 1234 and m["seconds"] == 9.0 and m["encoder"] == "bf16"


def test_a_card_under_the_memory_line_is_never_offered_the_sculpt(tmp_path, monkeypatch):
    monkeypatch.setenv(ultra_detail.WEIGHTS_ENV, str(tmp_path / "w"))
    install(tmp_path / "w")
    asked = []

    async def wait(kind, cards, step="", timeout=0, on_tick=None):
        asked.append(list(cards))
        return FakeLease("a"), ""

    clients = {"a": FakeClient("a", total_gb=24.0), "b": FakeClient("b", total_gb=8.0)}
    sc, metrics, _models, sent = fake_sc(tmp_path, clients, wait=wait)
    assert run(ultra_detail.refine_for_prep(sc, tmp_path / "m.glb", ships_normal=True, has_maps=True)) is not None
    assert asked == [["a"]] and sent[0][0] == "a"


def test_real_byte_counts_keep_the_twelve_and_ten_gb_cards_and_refuse_an_eight_gb_card(tmp_path, monkeypatch):
    # The counts the live app reports: card A 12884377600 bytes (11.9995 in cardmem's GB), card B 10736893952 (9.9995).
    monkeypatch.setenv(ultra_detail.WEIGHTS_ENV, str(tmp_path / "w"))
    install(tmp_path / "w")
    asked = []

    async def wait(kind, cards, step="", timeout=0, on_tick=None):
        asked.append(list(cards))
        return FakeLease(cards[0]), ""

    clients = {"a": FakeClient("a", total_bytes=12884377600), "b": FakeClient("b", total_bytes=10736893952),
               "c": FakeClient("c", total_bytes=8589934592)}
    sc, metrics, _models, sent = fake_sc(tmp_path, clients, wait=wait)
    assert ultra_detail.MIN_CARD_GB == 9.5
    assert run(ultra_detail.refine_for_prep(sc, tmp_path / "m.glb", ships_normal=True, has_maps=True)) is not None
    assert sorted(asked[0]) == ["a", "b"]


def test_a_skip_becomes_a_note_check_the_person_reads(tmp_path, monkeypatch):
    from vgac import quality

    monkeypatch.setenv(ultra_detail.WEIGHTS_ENV, str(tmp_path / "w"))
    install(tmp_path / "w")
    sc, metrics, _models, _sent = fake_sc(tmp_path, {"b": FakeClient("b", total_gb=8.0)})
    assert run(ultra_detail.refine_for_prep(sc, tmp_path / "m.glb", ships_normal=True, has_maps=True)) is None
    checks = ultra_detail.checks({"ultra_detail": metrics["ultra_detail"]})
    assert [c["name"] for c in checks] == ["ultra_detail"] and checks[0]["passed"] is False
    assert "ultra_detail" in quality.NOTE_CHECKS  # a note: it does not fail the step's gate
    assert "10 GB" in checks[0]["help"] and "10 GB" in checks[0]["vars"]["why"]
    assert ultra_detail.checks({"ultra_detail": {"ran": True}}) == [] and ultra_detail.checks({}) == []


def test_the_clean_up_judge_adds_the_ultra_detail_note():
    src = (BACKEND / "vgac" / "stages" / "prep.py").read_text(encoding="utf-8")
    assert "checks += ultra_detail.checks(m)" in src


def test_only_an_eight_gb_card_skips_with_a_plain_warning(tmp_path, monkeypatch):
    monkeypatch.setenv(ultra_detail.WEIGHTS_ENV, str(tmp_path / "w"))
    install(tmp_path / "w")
    sc, metrics, _models, sent = fake_sc(tmp_path, {"b": FakeClient("b", total_gb=8.0)})
    assert run(ultra_detail.refine_for_prep(sc, tmp_path / "m.glb", ships_normal=True, has_maps=True)) is None
    m = metrics["ultra_detail"]
    assert m["ran"] is False and m["reason"] == "no_card" and not sent
    assert "10 GB" in m["message"] and m["message"] == guidance.ultra_detail_skipped("no_card")


def test_no_free_card_skips_rather_than_running_beside_a_build(tmp_path, monkeypatch):
    monkeypatch.setenv(ultra_detail.WEIGHTS_ENV, str(tmp_path / "w"))
    install(tmp_path / "w")

    async def wait(kind, cards, step="", timeout=0, on_tick=None):
        return None, "every card it may use stayed busy"

    sc, metrics, _models, sent = fake_sc(tmp_path, {"a": FakeClient("a")}, wait=wait)
    assert run(ultra_detail.refine_for_prep(sc, tmp_path / "m.glb", ships_normal=True, has_maps=True)) is None
    assert metrics["ultra_detail"]["reason"] == "no_card" and not sent


def test_a_card_without_the_node_skips_and_hands_the_card_back(tmp_path, monkeypatch):
    monkeypatch.setenv(ultra_detail.WEIGHTS_ENV, str(tmp_path / "w"))
    install(tmp_path / "w")
    lease = FakeLease("a")

    async def wait(kind, cards, step="", timeout=0, on_tick=None):
        return lease, ""

    sc, metrics, _models, sent = fake_sc(tmp_path, {"a": FakeClient("a", node=False)}, wait=wait)
    assert run(ultra_detail.refine_for_prep(sc, tmp_path / "m.glb", ships_normal=True, has_maps=True)) is None
    assert metrics["ultra_detail"]["reason"] == "no_node" and not sent and lease.ended


def test_a_failed_run_never_fails_the_clean_up(tmp_path, monkeypatch):
    monkeypatch.setenv(ultra_detail.WEIGHTS_ENV, str(tmp_path / "w"))
    install(tmp_path / "w")
    lease = FakeLease("a")

    async def wait(kind, cards, step="", timeout=0, on_tick=None):
        return lease, ""

    sc, metrics, _models, _sent = fake_sc(tmp_path, {"a": FakeClient("a")}, wait=wait)

    async def broken(graph, instance=None, **kw):
        raise RuntimeError("CUDA out of memory")

    sc.comfy = broken
    assert run(ultra_detail.refine_for_prep(sc, tmp_path / "m.glb", ships_normal=True, has_maps=True)) is None
    assert metrics["ultra_detail"]["reason"] == "failed" and "out of memory" in metrics["ultra_detail"]["error"]
    assert lease.ended


def test_a_stop_withdraws_the_prompt_and_is_not_swallowed(tmp_path, monkeypatch):
    from vgac.jobs import JobCancelled

    monkeypatch.setenv(ultra_detail.WEIGHTS_ENV, str(tmp_path / "w"))
    install(tmp_path / "w")
    lease = FakeLease("a")

    async def wait(kind, cards, step="", timeout=0, on_tick=None):
        return lease, ""

    sc, _metrics, _models, _sent = fake_sc(tmp_path, {"a": FakeClient("a")}, wait=wait)

    async def stopped(graph, instance=None, **kw):
        raise JobCancelled()

    sc.comfy = stopped
    with pytest.raises(JobCancelled):
        run(ultra_detail.refine_for_prep(sc, tmp_path / "m.glb", ships_normal=True, has_maps=True))
    assert lease.ended and lease.interrupted


def test_prep_bakes_the_sculpt_as_the_normal_source_not_as_the_game_mesh():
    """The stage passes the sculpt to Blender as --detail-source and keeps building from the mesh step's model; the
    Blender script follows the model's every move with it and the re-bake takes the normal map from it."""
    stage = (BACKEND / "vgac" / "stages" / "prep.py").read_text(encoding="utf-8")
    block = stage[stage.index('if _switch(params, "ultra_detail"'):stage.index("paint_first = paints_full_first(mesh_v, mesh_maps)")]
    assert "args[0]" not in block and not re.search(r"(?<![\w_])src =", block)
    assert 'args += ["--detail-source", detail_src]' in stage
    script = (BACKEND / "vgac" / "blender" / "prep.py").read_text(encoding="utf-8")
    assert script.count("detail_follow(") == 5  # the definition plus yaw, scale, grid scale and the pivot move
    assert "normal_source=detail_obj" in script and '("ultra_detail", detail_obj is not None)' in script
    assert "drop_object(detail_obj)" in script
    rebake = (BACKEND / "vgac" / "blender" / "rebake.py").read_text(encoding="utf-8")
    assert "(normal_source if from_detail else source).select_set(True)" in rebake


def test_the_front_picture_is_the_mesh_cut_out_then_the_concept_cut_out_then_the_opaque_picture(tmp_path):
    from PIL import Image

    mesh_dir, concept = tmp_path / "mesh", tmp_path / "concept"
    mesh_dir.mkdir(), concept.mkdir()
    cut = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    cut.putpixel((4, 4), (200, 10, 10, 255))
    cut.save(mesh_dir / "input_image.png")
    cut.save(concept / "cutout.png")
    files = {"input": mesh_dir / "input_image.png", "cutout": concept / "cutout.png"}
    sc = SimpleNamespace(lineage_file=lambda key, stages=None: files.get(key))
    assert ultra_detail.front_picture(sc) == mesh_dir / "input_image.png"
    Image.new("RGB", (8, 8)).save(mesh_dir / "input_image.png")  # the mesh was built from a picture without a cut-out
    assert ultra_detail.front_picture(sc) == concept / "cutout.png"
    files.pop("cutout")
    assert ultra_detail.front_picture(sc) == mesh_dir / "input_image.png"


def test_the_old_prep_knob_still_validates():
    v = reference.validate_params("prep", {"ultra_detail": True}, "humanoid")
    assert v["ultra_detail"] is True
