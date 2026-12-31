"""Direct3D-V3 base colour (vgac/d3d_albedo.py, graphs/d3d_albedo.py, comfy-nodes/vgac-nodes/d3d_albedo*): an optional
clean-up pass on a held 3D card that repaints the finished base colour on the same layout, hidden until installed.

Torch-free: the vendored torch code is never imported here (its own GPU checks live with the trial records)."""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from vgac import d3d_albedo, extras, guidance, preflight, quality, reference, ultra_detail
from vgac.graphs import d3d_albedo as graph_mod

BACKEND = Path(__file__).resolve().parent.parent
REPO = BACKEND.parent
NODES = REPO / "comfy-nodes" / "vgac-nodes"
VENDORED = NODES / "d3d_albedo"


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 30))


def node_module(name: str):
    pkg = "vgac_nodes_albedo_under_test"
    if pkg not in sys.modules:
        mod = types.ModuleType(pkg)
        mod.__path__ = [str(NODES)]
        sys.modules[pkg] = mod
    return importlib.import_module(f"{pkg}.{name}")


def install(root: Path, dino: Path) -> None:
    for rel, (size, _sha) in d3d_albedo.FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            f.truncate(size)
    dino.mkdir(parents=True, exist_ok=True)
    for name, (size, _sha) in ultra_detail.DINO_VARIANTS["bf16"].items():
        with open(dino / name, "wb") as f:
            f.truncate(size)


@pytest.fixture
def installed(tmp_path, monkeypatch):
    monkeypatch.setenv(d3d_albedo.WEIGHTS_ENV, str(tmp_path / "w"))
    monkeypatch.setenv(ultra_detail.WEIGHTS_ENV, str(tmp_path / "ud"))
    install(tmp_path / "w", tmp_path / "ud" / ultra_detail.DINO_DIR)
    return tmp_path


class FakeClient:
    def __init__(self, node=True, total_gb=12.0):
        self.node, self.total = node, int(total_gb * 1024**3)

    async def vram_summary(self):
        return {"reachable": True, "devices": [{"vram_total": self.total}]}

    async def object_info(self, cls):
        return {cls: {}} if (self.node and cls == "VGACAlbedoBake") else None


class FakeLease:
    def __init__(self, instance):
        self.instance, self.ended = instance, False

    async def end(self, interrupt=False):
        self.ended = True


def cut_out(path: Path, alpha: bool = True) -> Path:
    im = Image.new("RGBA" if alpha else "RGB", (8, 8), (0, 0, 0, 0) if alpha else (0, 0, 0))
    im.putpixel((4, 4), (200, 10, 10, 255) if alpha else (200, 10, 10))
    im.save(path)
    return path


def fake_sc(tmp_path, clients, picture_alpha=True, fail=None):
    pic = cut_out(tmp_path / "input_image.png", picture_alpha)
    metrics, models, sent = {}, [], []
    settings = SimpleNamespace(instances={n: object() for n in clients}, stage_instances={"mesh": "a"},
                               instance_capabilities={n: ["mesh"] for n in clients})

    async def wait(kind, cards, step="", timeout=0, on_tick=None):
        sent.append(("wait", kind, list(cards)))
        return FakeLease(cards[0]), ""

    ctx = SimpleNamespace(instance="host", wait_card=wait, progress=lambda *a: None, check_cancelled=lambda: None)

    async def comfy(graph, instance=None, **kw):
        if fail:
            raise RuntimeError(fail)
        sent.append((instance, graph))
        Image.new("RGB", (4, 4)).save(graph["ab"]["inputs"]["out_path"])
        return {"outputs": {"ab": {"report": [json.dumps({"seconds": 75.0, "peak_vram_gb": 3.7, "faces": 18706})]}}}

    sc = SimpleNamespace(dir=tmp_path, settings=settings, ctx=ctx, client=lambda n: clients[n], comfy=comfy,
                         use_model=models.append, set_metrics=lambda **v: metrics.update(v),
                         lineage_file=lambda key, stages=None: pic if key == "input" else None)
    return sc, metrics, models, sent


def base(tmp_path, size=2048) -> Path:
    p = tmp_path / "base_color.png"
    Image.new("RGB", (size, size)).save(p)
    return p


# --- the vendored node -------------------------------------------------------------------------------------------------


def test_the_vendored_code_needs_no_nvdiffrast_flash_attn_compiled_extension_or_download():
    text = "\n".join(p.read_text(encoding="utf-8") for p in VENDORED.rglob("*.py"))
    for banned in ("import nvdiffrast", "import flash_attn\n", "direct3d_texture_voxelization", "import xatlas",
                   "hf_hub_download", "BiRefNet", "from_pretrained(\"", "BackgroundRemover"):
        assert banned not in text, banned
    assert (VENDORED / "LICENSE").read_text(encoding="utf-8").startswith("MIT License")
    changed = ["models/sparse_atten.py", "models/sparse_dit.py", "texture/bake.py", "texture/surface.py", "utils/image.py"]
    for rel in changed:
        head = (VENDORED / rel).read_text(encoding="utf-8").splitlines()[0]
        assert head.startswith("# Vendored from visualbruno/ComfyUI-Direct3D-V3 (MIT"), rel


def test_the_node_is_registered_and_imports_no_torch_until_it_runs():
    init = (NODES / "__init__.py").read_text(encoding="utf-8")
    assert "d3d_albedo_node.NODE_CLASS_MAPPINGS" in init
    node = node_module("d3d_albedo_node")
    assert set(node.NODE_CLASS_MAPPINGS) == {"VGACAlbedoBake"}
    assert "import torch" not in (NODES / "d3d_albedo_node.py").read_text(encoding="utf-8")
    assert "import torch" not in (VENDORED / "files.py").read_text(encoding="utf-8")


def test_the_node_refuses_relative_paths_and_missing_files(tmp_path):
    node = node_module("d3d_albedo_node")
    with pytest.raises(ValueError):
        node.check_paths("m.glb", "p.png", "w", "e", "o.png")
    mesh = tmp_path / "m.glb"
    mesh.write_bytes(b"glb")
    pic = cut_out(tmp_path / "p.png")
    with pytest.raises(FileNotFoundError, match="albedo model file missing"):
        node.check_paths(str(mesh), str(pic), str(tmp_path / "w"), str(tmp_path / "e"), str(tmp_path / "o.png"))


# --- the graph and the registrations -----------------------------------------------------------------------------------


def test_graph_names_the_node_and_absolute_paths(tmp_path):
    g = graph_mod.d3d_albedo_graph("m.glb", "p.png", "w", "e", tmp_path / "o.png", texture_size=4096, seed=7)
    ins = g["ab"]["inputs"]
    assert g["ab"]["class_type"] == "VGACAlbedoBake" and ins["texture_size"] == "4096" and ins["seed"] == 7
    assert all(Path(ins[k]).is_absolute() for k in ("mesh_path", "image_path", "weights_dir", "encoder_dir", "out_path"))
    assert preflight.GRAPH_USES["d3d_albedo"]["d3d_albedo_graph"][0] == "mesh"


def test_the_switch_is_offered_for_characters_and_vehicles_only_once_installed(installed):
    entry = next(e for e in reference.STAGE_SCHEMAS["prep"] if e["name"] == "d3d_albedo")
    assert entry["default"] is False and entry["categories"] == ["humanoid", "vehicle"]
    assert "DINOv3" in entry["description"] and "military" in entry["description"]
    assert any(e["name"] == "d3d_albedo" for e in reference._schema("prep"))


def test_the_switch_is_hidden_until_installed(tmp_path, monkeypatch):
    monkeypatch.setenv(d3d_albedo.WEIGHTS_ENV, str(tmp_path / "none"))
    assert not any(e["name"] == "d3d_albedo" for e in reference._schema("prep"))


def test_the_download_row_is_pinned_and_names_the_licences(tmp_path, monkeypatch):
    monkeypatch.setenv(d3d_albedo.WEIGHTS_ENV, str(tmp_path / "none"))
    specs = extras.d3d_albedo_specs()
    assert {s.id.partition(":")[2] for s in specs} == set(d3d_albedo.FILES)
    assert all(len(s.sha256) == 64 and s.size > 0 and d3d_albedo.REVISION in s.urls[0] for s in specs)
    row = extras.d3d_albedo_row()
    assert row["installed"] is False and row["size"] == sum(s for s, _ in d3d_albedo.FILES.values())
    assert "MIT" in row["licence"] and "DINOv3" in row["licence"]


def test_the_note_check_is_registered_everywhere_a_check_must_be():
    assert "d3d_albedo" in quality.NOTE_CHECKS
    assert d3d_albedo.checks({"d3d_albedo": {"ran": True}}) == [] and d3d_albedo.checks({}) == []
    c = d3d_albedo.checks({"d3d_albedo": {"ran": False, "reason": "no_card", "message": guidance.d3d_albedo_skipped("no_card")}})
    assert [x["name"] for x in c] == ["d3d_albedo"] and c[0]["passed"] is False and "10 GB" in c[0]["vars"]["why"]


def test_texture_size_is_the_largest_the_node_makes_not_above_the_current_one():
    assert d3d_albedo.texture_size_for(2048) == 2048 and d3d_albedo.texture_size_for(4096) == 4096
    assert d3d_albedo.texture_size_for(3000) == 2048 and d3d_albedo.texture_size_for(512) == 1024


# --- the pass ----------------------------------------------------------------------------------------------------------


def test_it_runs_on_a_held_card_and_records_what_it_did(installed):
    tmp = installed
    sc, metrics, models, sent = fake_sc(tmp, {"a": FakeClient(total_gb=12.0), "b": FakeClient(total_gb=10.0)})
    out = run(d3d_albedo.bake_for_prep(sc, tmp / "m.glb", base(tmp, 4096), flat_look=False))
    assert out is not None and out.is_file()
    assert sent[0][0] == "wait" and sent[0][1] == d3d_albedo.CARD_KIND and sorted(sent[0][2]) == ["a", "b"]
    ins = sent[1][1]["ab"]["inputs"]
    assert ins["texture_size"] == "4096" and Path(ins["image_path"]).name == "input_image.png"
    assert Path(ins["encoder_dir"]).name == ultra_detail.DINO_DIR
    assert models == list(d3d_albedo.MODEL_IDS)
    m = metrics["d3d_albedo"]
    assert m["ran"] is True and m["seconds"] == 75.0 and m["texture_size"] == 4096


@pytest.mark.parametrize("case,reason", [
    ("no_base", "no_base_colour"), ("flat", "flat_look"), ("opaque", "no_picture"), ("small_card", "no_card"),
    ("no_node", "no_node"), ("fails", "failed"),
])
def test_every_skip_is_recorded_with_the_sentence_the_person_reads(installed, case, reason):
    tmp = installed
    clients = {"a": FakeClient(node=case != "no_node", total_gb=8.0 if case == "small_card" else 12.0)}
    sc, metrics, _models, sent = fake_sc(tmp, clients, picture_alpha=case != "opaque", fail="out of memory" if case == "fails" else None)
    got = run(d3d_albedo.bake_for_prep(sc, tmp / "m.glb", None if case == "no_base" else base(tmp), flat_look=case == "flat"))
    assert got is None
    m = metrics["d3d_albedo"]
    assert m["ran"] is False and m["reason"] == reason and m["message"] == guidance.d3d_albedo_skipped(reason)


def test_not_installed_skips_before_any_card_work(tmp_path, monkeypatch):
    monkeypatch.setenv(d3d_albedo.WEIGHTS_ENV, str(tmp_path / "none"))
    sc, metrics, models, sent = fake_sc(tmp_path, {"a": FakeClient()})
    assert run(d3d_albedo.bake_for_prep(sc, tmp_path / "m.glb", base(tmp_path), flat_look=False)) is None
    assert metrics["d3d_albedo"]["reason"] == "not_installed" and not sent and not models


def test_the_clean_up_runs_it_before_the_eyes_and_the_light_evening_only_where_offered():
    stage = (BACKEND / "vgac" / "stages" / "prep.py").read_text(encoding="utf-8")
    i_cheeks = stage.index("final = await fill_cheeks(sc, out, final, cheek)")
    i_albedo = stage.index('if _switch(params, "d3d_albedo", sc.platform, sc.asset.category) and _offered("d3d_albedo", sc.asset.category):')
    i_eyes = stage.index('final = await steptime.run(sc, "eyes", add_eyes(sc, out, final, head_yaw, tex, fdm))')
    i_even = stage.index('sc.set_metrics(even_finish={"used": False, "skipped": "d3d_albedo_applied"})')
    assert i_cheeks < i_albedo < i_eyes < i_even
    assert "checks += d3d_albedo.checks(m)" in stage


def test_a_switch_stored_for_another_kind_of_asset_never_runs():
    from vgac.stages import prep

    assert prep._offered("d3d_albedo", "humanoid") and prep._offered("d3d_albedo", "vehicle")
    assert not prep._offered("d3d_albedo", "quadruped") and not prep._offered("ultra_detail", "prop")


def test_the_hair_keeps_the_clean_ups_colour_so_its_own_texture_still_agrees(tmp_path, monkeypatch):
    import numpy as np

    from vgac import face, hairmat

    # two triangles: the left half of the texture is hair, the right half body
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 0, 0], [6, 0, 0], [5, 1, 0]], dtype=np.float64)
    uv = np.array([[0.0, 0.0], [0.45, 0.0], [0.0, 1.0], [0.55, 0.0], [1.0, 0.0], [1.0, 1.0]])
    mesh = {"verts": verts, "faces": np.array([[0, 1, 2], [3, 4, 5]]), "uv": uv}
    layout = {"tex": 64, "centres": verts[:3].mean(axis=0, keepdims=True), "corners": verts[None, :3], "uv": uv[None, :3]}
    monkeypatch.setattr(face, "load_mesh", lambda glb: mesh)
    monkeypatch.setattr(hairmat, "read_layout", lambda p: layout)
    before, new = tmp_path / "before.png", tmp_path / "new.png"
    Image.new("RGB", (64, 64), (200, 0, 0)).save(before)
    Image.new("RGB", (64, 64), (0, 0, 200)).save(new)
    kept = d3d_albedo.keep_hair(tmp_path / "m.glb", before, new, tmp_path / "hair_layout.json")
    out = np.asarray(Image.open(new))
    assert kept > 0
    assert tuple(out[60, 2]) == (200, 0, 0)  # hair texel: the clean-up's colour
    assert tuple(out[60, 62]) == (0, 0, 200)  # body texel: Direct3D-V3's


def test_no_hair_found_leaves_the_new_colour_alone(tmp_path, monkeypatch):
    import numpy as np

    from vgac import face, hairmat

    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    mesh = {"verts": verts, "faces": np.array([[0, 1, 2]]), "uv": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])}
    layout = {"tex": 64, "centres": np.array([[9.0, 9.0, 9.0]]), "corners": verts[None], "uv": mesh["uv"][None]}
    monkeypatch.setattr(face, "load_mesh", lambda glb: mesh)
    monkeypatch.setattr(hairmat, "read_layout", lambda p: layout)
    new = tmp_path / "new.png"
    Image.new("RGB", (16, 16), (0, 0, 200)).save(new)
    assert d3d_albedo.keep_hair(tmp_path / "m.glb", new, new, tmp_path / "l.json") == 0


def test_the_cover_cache_is_dropped_when_the_bake_stops_between_its_two_calls():
    surface = (VENDORED / "texture" / "surface.py").read_text(encoding="utf-8")
    body = surface[surface.index("def _surface_candidates("):surface.index("def _candidate_chunks(")]
    assert "finally:\n        ext.clear()" in body
