"""Picture and model-file work of the export, rig, paint and own-hair steps runs in a worker thread, so the app answers
meanwhile. The files are the ones the same functions write when they are called directly, and a Stop during one of them
ends the step once that function is done."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import logging
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import test_paint_save as ps
from PIL import Image
from test_own_version_files import Packed, _context, _version
from test_paint_save import version_files  # noqa: F401  (a fixture)
from test_rig_glow import _glow_picture, _picture_glb, _sc

from vgac import face, hair, hair_outline, hairmat, imaging, library, paintsave, springs, tools
from vgac.stages import export, hair_detail, rig


class Watch:
    """Wraps functions so that each call notes whether it ran on the event loop's thread. A held one stays inside (30 s at
    most, and never on the loop's thread) until `let_go` is set."""

    def __init__(self, monkeypatch, *targets, held: str = "") -> None:
        self.loop_thread = threading.get_ident()  # the tests run their loop in this thread
        self.calls: list[str] = []
        self.on_loop: list[str] = []
        self.done: list[str] = []
        self.held = held
        self.inside, self.let_go = threading.Event(), threading.Event()
        for owner, name in targets:
            monkeypatch.setattr(owner, name, self._wrap(name, getattr(owner, name)))

    def _wrap(self, name, real):
        def call(*args, **kwargs):
            self.calls.append(name)
            if threading.get_ident() == self.loop_thread:
                self.on_loop.append(name)
            elif name == self.held and not self.inside.is_set():
                self.inside.set()
                self.let_go.wait(30)
            out = real(*args, **kwargs)
            self.done.append(name)
            return out
        return call


def _limited(coro):
    async def go():
        return await asyncio.wait_for(coro, 60)

    return asyncio.run(go())


def _stop_inside(watch: Watch, coro) -> BaseException | None:
    """Run the step, stop it while the held function is inside its thread, and give how the step ended. The step must not
    end before that function does."""
    async def go():
        step = asyncio.ensure_future(coro)
        while not watch.inside.is_set() and not step.done():
            await asyncio.sleep(0.005)
        try:
            assert watch.inside.is_set() and not step.done()
            step.cancel()
            for _ in range(20):
                await asyncio.sleep(0.001)
            assert not step.done() and watch.held not in watch.done
        finally:
            watch.let_go.set()
        return (await asyncio.gather(step, return_exceptions=True))[0]

    return _limited(go())


# --- tools.in_thread --------------------------------------------------------------------------------------------------


def test_in_thread_gives_what_the_function_gives():
    threads: list[int] = []

    def work(a, *, b):
        threads.append(threading.get_ident())
        return a, b

    assert _limited(tools.in_thread(work, 1, b=2)) == (1, 2)
    assert threads and threads[0] != threading.get_ident()


def test_in_thread_raises_what_the_function_raises():
    def work():
        raise ValueError("broken")

    with pytest.raises(ValueError, match="broken"):
        _limited(tools.in_thread(work))


@pytest.mark.parametrize("fails", [False, True])
def test_a_stop_is_answered_when_the_function_is_done(monkeypatch, caplog, fails):
    def work():
        if fails:
            raise ValueError("broken")

    ns = SimpleNamespace(work=work)
    watch = Watch(monkeypatch, (ns, "work"), held="work")
    with caplog.at_level(logging.ERROR, logger="asyncio"):
        got = _stop_inside(watch, tools.in_thread(ns.work))
        gc.collect()
    assert isinstance(got, asyncio.CancelledError) and watch.calls == ["work"]
    assert "never retrieved" not in caplog.text


@pytest.mark.parametrize("stops", [2, 3])
def test_repeated_stops_wait_for_the_function(caplog, stops):
    """Every Stop waits: the step ends only once the function is done, and its failure is read (not reported as never retrieved)."""
    let_go = threading.Event()

    def work():
        let_go.wait(30)
        raise ValueError("broken")

    async def go():
        step = asyncio.ensure_future(tools.in_thread(work))
        await asyncio.sleep(0.02)
        for _ in range(stops):
            step.cancel()
            await asyncio.sleep(0.02)
            assert not step.done()
        let_go.set()
        return (await asyncio.gather(step, return_exceptions=True))[0]

    with caplog.at_level(logging.ERROR, logger="asyncio"):
        got = _limited(go())
        gc.collect()
    assert isinstance(got, asyncio.CancelledError)
    assert "never retrieved" not in caplog.text


# --- export ------------------------------------------------------------------------------------------------------------


def _map(path: Path, value: int, size: int = 32) -> Path:
    Image.fromarray(np.arange(size * size, dtype=np.uint16).reshape(size, size).astype(np.uint8) // 2 + value, "L").save(path)
    return path


def _sums(folder: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}


@pytest.fixture
def packing(tmp_path, monkeypatch):
    """An export whose clean-up has real maps, up to Blender's pack (which stops it, or writes `report`)."""
    monkeypatch.setattr(library, "version_file", lambda v, key, settings=None: Path(v.files[key]) if v.files.get(key) else None)

    async def no_colliders(*args):
        return "none", {}

    monkeypatch.setattr(export, "_colliders", no_colliders)
    keys = ("glb", "base_color", "roughness", "metallic", "ao", "hair_roughness", "hair_ao", "hair_base_color", "hair_mesh", "hair_layout", "hair_flow")
    prep = _version(tmp_path, "p1", "prep", keys=keys)
    for i, key in enumerate(keys):
        if key not in ("glb", "hair_mesh", "hair_layout", "hair_flow"):
            _map(tmp_path / f"{key}.png", i)
            prep.files[key] = str(tmp_path / f"{key}.png")
    rig_v = _version(tmp_path, "r1", "rig", prep, keys=("glb",))
    sc = _context(tmp_path, prep, rig_v, _version(tmp_path, "e1", "export", rig_v))
    monkeypatch.setattr(export, "hair_inputs", lambda sc, keep: {k: Path(prep.files[k]) for k in keys if k.startswith("hair_")})
    return sc, prep


def test_export_packs_its_maps_off_the_loop(packing, tmp_path, monkeypatch):
    sc, prep = packing
    watch = Watch(monkeypatch, (export, "pack_texture_maps"))
    with pytest.raises(Packed):
        _limited(export._pack(sc, {}, "n"))
    assert watch.calls == ["pack_texture_maps"] * 2 and watch.on_loop == []
    want = tmp_path / "want"
    want.mkdir()
    real = export.pack_texture_maps
    real({k: Path(prep.files[k]) for k in ("roughness", "metallic", "ao")}, want, "n")
    real({k: Path(prep.files["hair_" + k]) for k in ("roughness", "ao")}, want, "n_Hair")
    got = {k: v for k, v in _sums(sc.dir).items() if k.startswith("T_")}
    assert got == _sums(want) and len(got) == 4
    assert {"metallic_smoothness", "orm", "hair_metallic_smoothness", "hair_orm"} <= set(sc.registered)


def test_a_stop_while_export_packs_waits_for_the_files(packing, monkeypatch):
    sc, _ = packing
    watch = Watch(monkeypatch, (export, "pack_texture_maps"), held="pack_texture_maps")
    assert isinstance(_stop_inside(watch, export._pack(sc, {}, "n")), asyncio.CancelledError)
    assert watch.done == ["pack_texture_maps"] and "orm" not in sc.registered
    assert (sc.dir / "T_n_ORM.png").is_file()


def test_export_finishes_the_hair_off_the_loop(packing, monkeypatch):
    sc, prep = packing
    seen: list = []

    async def blender(script, args, **kwargs):
        (sc.dir / "report.json").write_text(json.dumps({"hair_material": {"ok": True}}), encoding="utf-8")

    def finish(glbs, flow, folder):
        seen.append(([p.name for p in glbs], flow, folder))
        return ["n.glb"]

    class Done(Exception):
        pass

    def set_metrics(**values):
        if "hair_material" in values:
            seen.append(values["hair_material"]["anisotropy_glbs"])
            raise Done

    monkeypatch.setattr(sc, "blender", blender)
    monkeypatch.setattr(sc, "set_metrics", set_metrics)
    monkeypatch.setattr(export, "hair_glb_finish", finish)
    watch = Watch(monkeypatch, (export, "hair_glb_finish"))
    with pytest.raises(Done):
        _limited(export._pack(sc, {}, "n"))
    assert watch.calls == ["hair_glb_finish"] and watch.on_loop == []
    assert seen == [(["n.glb", "n_godot.glb"], Path(prep.files["hair_flow"]), sc.dir), ["n.glb"]]


def test_export_builds_the_clip_sheet_off_the_loop(tmp_path, monkeypatch):
    snaps = tmp_path / "unity_snapshots"
    snaps.mkdir()
    files = []
    for i in range(3):
        _map(snaps / f"walk_{i}.png", i)
        files.append(str(snaps / f"walk_{i}.png"))
    metrics: dict = {}

    async def unity(*args, **kwargs):
        (snaps / "snapshot_report.json").write_text(json.dumps({"files": files, "loopProbes": [1]}), encoding="utf-8")

    sc = SimpleNamespace(dir=tmp_path, progress=lambda *a: None, unity=unity, register=lambda k, p: metrics.__setitem__(k, p),
                         set_metrics=lambda **v: metrics.update(v), version=SimpleNamespace(metrics={}))
    watch = Watch(monkeypatch, (export, "contact_sheet"))
    _limited(export._unity_snapshot(sc, {}, "n"))
    assert watch.calls == ["contact_sheet"] and watch.on_loop == []
    want = imaging.contact_sheet(files, tmp_path / "want.png", cell=256, columns=5, labels=[Path(f).stem for f in files])
    assert metrics["unity_strip"].read_bytes() == want.read_bytes()
    assert metrics["unity_snapshot_frames"] == 3 and metrics["unity_loop_probes"] == [1]


# --- rig ----------------------------------------------------------------------------------------------------------------


def _rig_sc(tmp_path, blender, clips=("walk",)):
    got: dict = {}
    sc = SimpleNamespace(dir=tmp_path, progress=lambda *a: None, blender=blender, settings=SimpleNamespace(blender_timeout_seconds=1),
                         register=lambda k, p: got.__setitem__(k, Path(p)), set_metrics=lambda **v: got.update(v),
                         set_params=lambda **v: None, version=SimpleNamespace(metrics={"clips": list(clips)}), file=lambda k: None,
                         lineage_file=lambda *a: None, asset=SimpleNamespace(category="humanoid"))
    return sc, got


def _inspected(tmp_path):
    info = tmp_path / "rig_info"

    async def blender(script, args, **kwargs):
        info.mkdir()
        for name in ("rest", "bend_35"):
            Image.new("RGBA", (64, 64), (90, 120, 150, 200)).save(info / f"{name}.png")
        (info / "rig_info.json").write_text(json.dumps({
            "renders": {"rest": "rest.png", "bend_35": "bend_35.png"}, "bones": 1, "camera": {"centre": [0, 0, 0], "ortho_scale": 2.0, "res": 64},
            "bone_segments": [{"head": [0, 0, 0], "tail": [0.3, 0, 0.5]}]}))

    return _rig_sc(tmp_path, blender)


def test_the_rig_pictures_are_drawn_off_the_loop(tmp_path, monkeypatch):
    sc, got = _inspected(tmp_path)
    watch = Watch(monkeypatch, (rig, "overlay_bones"), (rig, "contact_sheet"))
    _limited(rig._inspect(sc, tmp_path / "rig.glb", True))
    assert watch.calls == ["overlay_bones", "contact_sheet"] and watch.on_loop == [] and "rig_info_error" not in got
    info = tmp_path / "rig_info"
    drawn = (info / "bones.png").read_bytes()
    assert got["bones"] == 1 and rig.overlay_bones(info).read_bytes() == drawn
    want = imaging.contact_sheet([info / "bones.png", info / "bend_35.png"], tmp_path / "want.png", cell=384, columns=2,
                                 labels=["Skeleton", "Bent 35 degrees"])
    assert got["bend_strip"].read_bytes() == want.read_bytes()


@pytest.mark.parametrize("held", ["overlay_bones", "contact_sheet"])
def test_a_stop_while_the_rig_pictures_are_drawn_is_not_taken_for_an_error(tmp_path, monkeypatch, held):
    sc, got = _inspected(tmp_path)
    watch = Watch(monkeypatch, (rig, "overlay_bones"), (rig, "contact_sheet"), held=held)
    assert isinstance(_stop_inside(watch, rig._inspect(sc, tmp_path / "rig.glb", True)), asyncio.CancelledError)
    assert held in watch.done and "rig_info_error" not in got and "bend_strip" not in got


def _with_frames(tmp_path):
    frames = tmp_path / "anim_frames"

    async def blender(script, args, **kwargs):
        frames.mkdir()
        for name in ("w0", "w1", "i0"):
            _map(frames / f"{name}.png", len(name))
        (frames / "frames.json").write_text(json.dumps({"clips": {"walk": ["w0.png", "w1.png"], "idle": ["i0.png"]}, "frames": 2}))

    return _rig_sc(tmp_path, blender)


def test_the_clip_strip_is_built_off_the_loop(tmp_path, monkeypatch):
    sc, got = _with_frames(tmp_path)
    watch = Watch(monkeypatch, (rig, "contact_sheet"))
    _limited(rig._strip(sc, tmp_path / "anim.glb"))
    assert watch.calls == ["contact_sheet"] and watch.on_loop == []
    frames = tmp_path / "anim_frames"
    labels = [f"{rig.move_label(c)}, frame {n}" for c, n in (("walk", 1), ("walk", 2), ("idle", 1))]
    want = imaging.contact_sheet([frames / f for f in ("w0.png", "w1.png", "i0.png")], tmp_path / "want.png", cell=256, columns=2, labels=labels)
    assert got["anim_strip"].read_bytes() == want.read_bytes()


def test_a_stop_while_the_clip_strip_is_built_waits_for_it(tmp_path, monkeypatch):
    sc, got = _with_frames(tmp_path)
    watch = Watch(monkeypatch, (rig, "contact_sheet"), held="contact_sheet")
    assert isinstance(_stop_inside(watch, rig._strip(sc, tmp_path / "anim.glb")), asyncio.CancelledError)
    assert watch.done == ["contact_sheet"] and "anim_strip" not in got and (tmp_path / "anim_strip.png").is_file()


def _swaying(tmp_path, monkeypatch):
    rep = {"pictures": {"front": {"file": "front.png", "lines": [[[1, 1], [20, 30]]]}}, "chains": [], "reason": None}

    async def blender(script, args, **kwargs):
        pics = tmp_path / "springs" / "springs_pictures"
        pics.mkdir(parents=True)
        Image.new("RGB", (64, 64), (40, 60, 80)).save(pics / "front.png")
        (tmp_path / "springs" / "springs_report.json").write_text(json.dumps(rep), encoding="utf-8")

    sc, got = _rig_sc(tmp_path, blender)
    (tmp_path / "anim.glb").write_bytes(b"glb")
    monkeypatch.setattr(springs, "enabled", lambda *a: (True, None))
    monkeypatch.setattr(rig, "_hair_points", lambda *a: None)
    monkeypatch.setattr(rig, "_description", lambda sc: "")
    monkeypatch.setattr(springs, "head_options", lambda *a: {"head_sway": "auto", "head_cloth": None, "headwear": None, "why": ""})
    monkeypatch.setattr(springs, "blender_args", lambda *a, **k: [])
    monkeypatch.setattr(rig, "stiff_parts_path", lambda sc: tmp_path / "none.json")
    return sc, got, rep


def test_the_sway_sheet_is_drawn_off_the_loop(tmp_path, monkeypatch):
    sc, got, rep = _swaying(tmp_path, monkeypatch)
    watch = Watch(monkeypatch, (springs, "found_sheet"))
    _limited(rig._springs(sc, tmp_path / "anim.glb", {}))
    assert watch.calls == ["found_sheet"] and watch.on_loop == [] and not got["springs"].get("error")
    want = springs.found_sheet(rep, tmp_path / "springs" / "springs_pictures", tmp_path / "want.png")
    assert got["springs_found"].read_bytes() == want.read_bytes()


def test_a_stop_while_the_sway_sheet_is_drawn_is_not_taken_for_an_error(tmp_path, monkeypatch):
    sc, got, _ = _swaying(tmp_path, monkeypatch)
    watch = Watch(monkeypatch, (springs, "found_sheet"), held="found_sheet")
    assert isinstance(_stop_inside(watch, rig._springs(sc, tmp_path / "anim.glb", {})), asyncio.CancelledError)
    assert watch.done == ["found_sheet"] and "springs" not in got and "springs_found" not in got


@pytest.fixture
def glow_files(monkeypatch):
    monkeypatch.setattr(rig.library, "version_file",
                        lambda v, key, settings=None: Path(v.files[key]) if v.files.get(key) and Path(v.files[key]).is_file() else None)


def test_the_glow_is_written_into_the_rig_off_the_loop(tmp_path, monkeypatch, glow_files):
    sc, version = _sc(tmp_path, _glow_picture(tmp_path))
    glb, other, plain = _picture_glb(sc.dir / "rig.glb"), _picture_glb(tmp_path / "want.glb"), sc.dir / "plain.glb"
    plain.write_bytes(b"not a model")
    watch = Watch(monkeypatch, (imaging, "glb_replace_images"), (rig, "_embeds_picture"))
    _limited(rig._carry_glow(sc, [glb, None, sc.dir / "missing.glb", plain]))
    assert watch.calls == ["_embeds_picture", "glb_replace_images", "_embeds_picture"] and watch.on_loop == []
    assert imaging.glb_replace_images(other, emission=sc.dir / "emission.png")
    assert glb.read_bytes() == other.read_bytes() and plain.read_bytes() == b"not a model"


def test_a_glow_that_cannot_be_written_stops_the_rig(tmp_path, monkeypatch, glow_files):
    sc, _ = _sc(tmp_path, _glow_picture(tmp_path))
    glb = _picture_glb(sc.dir / "rig.glb")
    monkeypatch.setattr(imaging, "glb_replace_images", lambda *a, **k: False)
    with pytest.raises(ValueError, match=r"the glow map could not be written into the rig \(rig.glb\)"):
        _limited(rig._carry_glow(sc, [glb]))


def test_a_stop_while_the_glow_is_written_waits_for_it(tmp_path, monkeypatch, glow_files):
    sc, _ = _sc(tmp_path, _glow_picture(tmp_path))
    one, two = _picture_glb(sc.dir / "rig.glb"), _picture_glb(sc.dir / "anim.glb")
    before = two.read_bytes()
    watch = Watch(monkeypatch, (imaging, "glb_replace_images"), held="glb_replace_images")
    assert isinstance(_stop_inside(watch, rig._carry_glow(sc, [one, two])), asyncio.CancelledError)
    assert watch.done == ["glb_replace_images"] and two.read_bytes() == before


def test_the_new_picture_is_written_into_a_reused_rig_off_the_loop(version_files, tmp_path, monkeypatch):  # noqa: F811
    sc, new_rig, donor, base, painted_dir = ps._retexture_setup(tmp_path, {}, {})
    monkeypatch.setattr(rig, "judge", lambda _sc: asyncio.sleep(0))
    monkeypatch.setattr(rig, "link_textures", lambda s: None)
    rough = _map(tmp_path / "rough.png", 3, ps.SIZE)
    real = sc.lineage_file
    sc.lineage_file = lambda key, stages=None: rough if key == "roughness" else real(key, stages)
    watch = Watch(monkeypatch, (imaging, "glb_replace_images"), (rig, "_embeds_picture"))
    assert _limited(rig.retexture(sc, "Mixamo", 4, {})) is True
    assert "glb_replace_images" in watch.calls and watch.on_loop == []
    want = tmp_path / "want.glb"
    want.write_bytes(Path(donor.files["glb"]).read_bytes())
    assert imaging.glb_replace_images(want, base_color=painted_dir / "base_color.png", roughness=rough, metallic=None)
    assert Path(new_rig.files["glb"]).read_bytes() == want.read_bytes()
    assert new_rig.metrics["retextured_maps"] == ["roughness"]


def test_a_new_picture_that_cannot_be_written_stops_the_reuse(version_files, tmp_path, monkeypatch):  # noqa: F811
    sc, *_ = ps._retexture_setup(tmp_path, {}, {})
    monkeypatch.setattr(imaging, "glb_replace_images", lambda *a, **k: False)
    with pytest.raises(ValueError, match=r"the new picture could not be written into the rig \(glb\)"):
        _limited(rig.retexture(sc, "Mixamo", 4, {}))


@pytest.mark.parametrize("painted, picture", [(True, True), (True, False), (False, True)])
def test_a_carried_rig_takes_the_paint_off_the_loop(tmp_path, monkeypatch, painted, picture):
    carried, rig_glb, want = _picture_glb(tmp_path / "cut.glb"), tmp_path / "rig.glb", _picture_glb(tmp_path / "want.glb")
    pic = _glow_picture(tmp_path)
    rough = _map(tmp_path / "rough.png", 2, 8)
    prep = SimpleNamespace(id="p", metrics={"painted": painted})
    monkeypatch.setattr(rig, "carry_donor", lambda *a: (SimpleNamespace(id="d"), prep, carried, None))
    monkeypatch.setattr(rig, "_reuse_parent", lambda *a, **k: rig_glb)
    monkeypatch.setattr(paintsave, "is_painted", lambda v: painted)
    monkeypatch.setattr(rig, "link_textures", lambda sc: None)
    files = {"roughness": rough, **({"base_color": pic} if picture else {})}
    sc = SimpleNamespace(dir=tmp_path, progress=lambda *a: None, set_metrics=lambda **v: None, set_params=lambda **v: None,
                         lineage_file=lambda key, stages=None: files.get(key), asset=SimpleNamespace(category="creature"), platform=None)
    for name in ("_limb_joins", "_inspect", "fit_hitboxes", "_animate", "_skin_stretch", "judge"):
        monkeypatch.setattr(rig, name, lambda *a, **k: asyncio.sleep(0))
    watch = Watch(monkeypatch, (imaging, "glb_replace_images"), (rig, "_embeds_picture"))
    assert _limited(rig.carry(sc, "Mixamo", 4, {})) is True
    assert watch.on_loop == [] and ("glb_replace_images" in watch.calls) is (painted and picture)
    if painted and picture:
        assert imaging.glb_replace_images(want, base_color=pic, roughness=rough, metallic=None)
    assert rig_glb.read_bytes() == want.read_bytes()


# --- paint save ---------------------------------------------------------------------------------------------------------


def _paint_case(tmp_path, kinds):
    """A painted save of `kinds` (colour, shine, metal, glow) on a clean-up that has every map, in the model too."""
    trimesh = pytest.importorskip("trimesh")
    base = ps._picture()
    parent = ps._glow_parent(tmp_path, base, np.full((ps.SIZE, ps.SIZE, 3), 30, np.uint8))
    model = trimesh.load(parent.files["glb"], force="mesh", process=False)
    model.visual.material.metallicRoughnessTexture = Image.new("RGB", (ps.SIZE, ps.SIZE), (0, 120, 10))
    model.export(parent.files["glb"])
    for name, value in (("roughness", 120), ("metallic", 10)):
        Image.new("RGB", (ps.SIZE, ps.SIZE), (value,) * 3).save(parent.folder / f"{name}.png")
        parent.files[name] = str(parent.folder / f"{name}.png")
    rows, cols = np.where(ps._island(tmp_path))
    edit = np.zeros((ps.SIZE, ps.SIZE), bool)
    edit[rows[:40], cols[:40]] = True
    mask = ps._png_b64(Image.fromarray((edit * 255).astype(np.uint8), "L"))
    painted = base.copy()
    painted[edit] = [220, 30, 30, 255]
    sent = {}
    if "colour" in kinds:
        sent.update(picture=ps._png_b64(Image.fromarray(painted)), mask=mask)
    if "shine" in kinds:
        sent.update(shine=ps._png_b64(Image.new("RGBA", (ps.SIZE, ps.SIZE), (200, 200, 200, 255))), shine_mask=mask)
    if "metal" in kinds:
        sent.update(metal=ps._png_b64(Image.new("RGBA", (ps.SIZE, ps.SIZE), (250, 250, 250, 255))), metal_mask=mask)
    if "glow" in kinds:
        sent.update(glow=ps._png_b64(Image.fromarray(ps._glow_picture(1.0, edit))), glow_mask=mask)
    child = ps._version("child")
    child.folder = tmp_path / "child"
    sc = ps._Sc(tmp_path / "child", parent, child)
    sc.parent_db_reads = []
    _write_inputs(sc.dir, sent)
    return sc, parent, child, edit


def _write_inputs(folder: Path, sent: dict[str, str]) -> None:
    import base64

    names = {"picture": paintsave.PAINT_INPUT, "mask": paintsave.PAINT_MASK_INPUT, "shine": paintsave.PAINT_SHINE_INPUT,
             "shine_mask": paintsave.PAINT_SHINE_MASK_INPUT, "metal": paintsave.PAINT_METAL_INPUT,
             "metal_mask": paintsave.PAINT_METAL_MASK_INPUT, "glow": paintsave.PAINT_GLOW_INPUT, "glow_mask": paintsave.PAINT_GLOW_MASK_INPUT}
    for key, text in sent.items():
        (folder / names[key]).write_bytes(base64.b64decode(text.split(",")[-1]))
    (folder / paintsave.PAINT_STROKES_INPUT).write_text(json.dumps([{"mode": "paint"}]), encoding="utf-8")


KINDS = [("colour",), ("shine",), ("metal",), ("glow",), ("colour", "shine", "metal", "glow"), ("shine", "glow")]


@pytest.mark.parametrize("kinds", KINDS)
def test_a_paint_save_reads_and_writes_its_pictures_off_the_loop(version_files, tmp_path, monkeypatch, kinds):  # noqa: F811
    sc, parent, child, edit = _paint_case(tmp_path, kinds)
    parent_reads: list[int] = []
    real_file = paintsave.library.version_file
    monkeypatch.setattr(paintsave.library, "version_file", lambda *a, **k: parent_reads.append(threading.get_ident()) or real_file(*a, **k))
    watch = Watch(monkeypatch, (Image, "open"), (Image.Image, "save"), (paintsave, "_edit_of"))
    _limited(paintsave.paint(sc, {}))
    assert watch.on_loop == [] and watch.calls.count("_edit_of") == len(kinds)
    assert set(parent_reads) == {threading.get_ident()}  # the version's record is asked on the loop only
    want = {"colour": "paint_mask", "shine": "paint_shine_mask", "metal": "paint_metal_mask"}
    for kind, key in want.items():
        assert (key in child.files) is (kind in kinds)
        if kind in kinds:
            assert (np.asarray(Image.open(child.files[key])) == edit * 255).all() and Path(child.files[key]).name == key + ".png"
    assert child.metrics["paint_texels"] == (int(edit.sum()) if "colour" in kinds else 0)
    if "glow" in kinds:
        em = np.asarray(Image.open(child.files["emission"]).convert("RGB"))
        assert (em[edit] > 30).any() and child.metrics["paint_glow_texels"] == int(edit.sum())
    assert not any((sc.dir / n).exists() for n in (paintsave.PAINT_INPUT, paintsave.PAINT_GLOW_INPUT, paintsave.PAINT_STROKES_INPUT))


def test_a_paint_save_that_clears_the_glow_leaves_no_glow_file(version_files, tmp_path, monkeypatch):  # noqa: F811
    sc, parent, child, edit = _paint_case(tmp_path, ("glow",))
    monkeypatch.setattr(paintsave, "carry_glow", lambda *a: None)
    _limited(paintsave.paint(sc, {}))
    assert "emission" not in child.files and not (sc.dir / "emission.png").exists()


@pytest.mark.parametrize("name, kinds, message", [
    ("colour", ("colour",), "the painted picture is 8 by 8, the picture is"), ("shine", ("shine",), "the painted shine picture is 8 by 8"),
    ("metal", ("metal",), "the painted metal picture is 8 by 8"), ("glow", ("glow",), "the painted glow picture is 8 by 8")])
def test_a_paint_save_of_another_size_is_refused_as_before(version_files, tmp_path, name, kinds, message):  # noqa: F811
    sc, *_ = _paint_case(tmp_path, kinds)
    file = {"colour": paintsave.PAINT_INPUT, "shine": paintsave.PAINT_SHINE_INPUT, "metal": paintsave.PAINT_METAL_INPUT, "glow": paintsave.PAINT_GLOW_INPUT}[name]
    Image.new("RGBA", (8, 8)).save(sc.dir / file, "PNG")
    with pytest.raises(ValueError, match=message):
        _limited(paintsave.paint(sc, {}))


def test_a_paint_save_with_nothing_painted_is_refused_as_before(version_files, tmp_path):  # noqa: F811
    sc, *_ = _paint_case(tmp_path, ("colour",))
    Image.new("L", (ps.SIZE, ps.SIZE)).save(sc.dir / paintsave.PAINT_MASK_INPUT, "PNG")
    with pytest.raises(ValueError, match="nothing was painted"):
        _limited(paintsave.paint(sc, {}))


@pytest.mark.parametrize("held", ["_edit_of", "write"])
def test_a_stop_during_a_paint_save_waits_for_the_pictures(version_files, tmp_path, monkeypatch, held):  # noqa: F811
    sc, parent, child, _ = _paint_case(tmp_path, ("colour",))
    if held == "write":
        real = Image.Image.save

        def save(self, dest, *args, **kwargs):
            return write(self, dest, *args, **kwargs) if str(dest).endswith("paint_mask.png") else real(self, dest, *args, **kwargs)

        ns = SimpleNamespace(write=real)
        watch = Watch(monkeypatch, (ns, "write"), held="write")
        write = ns.write
        monkeypatch.setattr(Image.Image, "save", save)
    else:
        watch = Watch(monkeypatch, (paintsave, "_edit_of"), held="_edit_of")
    assert isinstance(_stop_inside(watch, paintsave.paint(sc, {})), asyncio.CancelledError)
    assert watch.done == [held] and "paint_mask" not in child.files and not child.metrics.get("painted")


def test_a_stop_while_the_paint_is_composed_waits_for_the_files(version_files, tmp_path, monkeypatch):  # noqa: F811
    sc, parent, child, _ = _paint_case(tmp_path, ("colour",))
    watch = Watch(monkeypatch, (Image.Image, "save"), held="save")
    assert isinstance(_stop_inside(watch, paintsave.paint(sc, {})), asyncio.CancelledError)
    assert watch.done == ["save"] and "paint_mask" not in child.files


# --- own hair -----------------------------------------------------------------------------------------------------------


def _hair_case(tmp_path, monkeypatch):
    base = _map(tmp_path / "base.png", 5, 16)
    tris = np.array([True, False, True])
    found = {"found": True, "tris": tris, "centres": [[0.12345, 1, 2], [3, 4, 5]], "hair_i": 1, "skin_i": 0, "confidence": 0.9}
    monkeypatch.setattr(hair_detail, "skip_reason", lambda *a: None)
    monkeypatch.setattr(hair_detail, "pictures", lambda sc: {})
    monkeypatch.setattr(hair_outline, "find", lambda *a, **k: ({}, {"finder": "none"}))
    monkeypatch.setattr(hair, "find_hair", lambda *a, **k: dict(found))
    monkeypatch.setattr(face, "load_mesh", lambda glb: {"mesh": str(glb)})
    monkeypatch.setattr(hair, "texels_per_cm", lambda mesh, t, T: float(np.asarray(t).sum()) + T / 100)
    monkeypatch.setattr(hair, "hair_gain", lambda tpc, T: tpc * 2)
    monkeypatch.setattr(hair, "hair_points", lambda mesh, t: [[1, 2, 3]])
    monkeypatch.setattr(hair, "atlas_share", lambda mesh, t: 0.25)
    seen: list = []
    monkeypatch.setattr(hair_detail, "material_plan", lambda sc, mesh, *a: seen.append(mesh) or {"points": None, "record": {"applies": False}})
    got: dict = {}
    sc = SimpleNamespace(dir=tmp_path, settings=None, asset=SimpleNamespace(category="humanoid", id="a"), progress=lambda *a: None,
                         register=lambda k, p: got.__setitem__(k, (Path(p), Path(p).read_text(encoding="utf-8"))))
    return sc, base, got, seen


def test_the_hair_is_measured_off_the_loop(tmp_path, monkeypatch):
    sc, base, got, seen = _hair_case(tmp_path, monkeypatch)
    watch = Watch(monkeypatch, (face, "load_mesh"), (hair, "texels_per_cm"), (hair, "hair_points"), (hair, "atlas_share"), (hair, "hair_gain"),
                  (imaging, "image_size"))
    out = _limited(hair_detail.find(sc, tmp_path / "m.glb", {"base_color": base}, {}, {}))
    assert watch.on_loop == [] and watch.calls.count("load_mesh") == 1 and watch.calls.count("texels_per_cm") == 2
    rec = out["record"]
    assert (rec["texels_per_cm_before"], rec["body_texels_per_cm_before"], rec["atlas_share_before"]) == (2.16, 1.16, 0.25)
    assert rec["gain_asked"] == 4.32 and rec["texture_size"] == 16 and rec["confidence"] == 0.9 and rec["ran"] is False
    assert out["plan"] == {"points": tmp_path / "hair" / "hair_points.json", "gain": 4.32}
    assert got["hair_points"] == (tmp_path / "hair" / "hair_points.json", "[[1, 2, 3]]")  # written before it is registered
    assert json.loads((tmp_path / "hair" / "hair_find.json").read_text()) == {"centres": [[0.123, 1.0, 2.0], [3.0, 4.0, 5.0]], "hair_i": 1, "skin_i": 0}
    assert seen == [{"mesh": str(tmp_path / "m.glb")}]


def test_a_stop_while_the_hair_is_measured_waits_for_it(tmp_path, monkeypatch):
    sc, base, got, seen = _hair_case(tmp_path, monkeypatch)
    watch = Watch(monkeypatch, (face, "load_mesh"), held="load_mesh")
    assert isinstance(_stop_inside(watch, hair_detail.find(sc, tmp_path / "m.glb", {"base_color": base}, {}, {})), asyncio.CancelledError)
    assert watch.done == ["load_mesh"] and got == {} and seen == [] and (tmp_path / "hair" / "hair_find.json").is_file()


def _material_case(tmp_path, monkeypatch, mesh):
    bake = tmp_path / "hair" / "material" / "bake"

    async def blender(script, args, **kwargs):
        bake.mkdir(parents=True)
        (bake / "hairmat_report.json").write_text("{}")
        (bake / "hair_layout.json").write_text("{}")

    (tmp_path / "hair").mkdir()
    (tmp_path / "hair" / "hair_find.json").write_text(json.dumps({"centres": [[0, 0, 0]], "hair_i": 1, "skin_i": 0}))
    points = tmp_path / "points.json"
    points.write_text("[[7, 8, 9]]")
    body = {"base_color": np.linspace(0, 1, 48, dtype=np.float32).reshape(4, 4, 3), "roughness": np.linspace(0, 1, 16, dtype=np.float32).reshape(4, 4)}
    meas = {"texels_per_cm": 50.0, "tex": 1024, "triangles": 2}
    seen: dict = {}
    monkeypatch.setattr(hairmat, "paint_atlas", lambda *a, **k: seen.__setitem__("view_mesh", k["view_mesh"]) or {
        "measures": meas, "files": {}, "layout": None, "after": None, "sub": None})
    monkeypatch.setattr(hairmat, "into_body", lambda mesh, *a: seen.__setitem__("into", mesh) or body)
    monkeypatch.setattr(hairmat, "split_sheet", lambda mesh, base, mask, split, dest: seen.__setitem__("split", split) or dest)
    monkeypatch.setattr(hairmat, "before_after_sheet", lambda mesh, before, after, sub, a, dest: seen.__setitem__("after", after) or dest)
    monkeypatch.setattr(face, "load_mesh", lambda glb: {"loaded": str(glb)})
    monkeypatch.setattr(hair, "match_tris", lambda mesh, pts: seen.__setitem__("points", pts) or np.array([True]))
    monkeypatch.setattr(hair, "tri_mask", lambda mesh, t, n: np.eye(n, dtype=bool))
    sc = SimpleNamespace(dir=tmp_path, progress=lambda *a: None, blender=blender)
    done = {"mesh": mesh, "after_maps": {"base_color": None}, "before_maps": {"base_color": None}, "material_tris": None, "mask": np.ones((4, 4), bool)}
    return sc, done, body, seen, {"material": {"points": points, "tex": 1024}}


@pytest.mark.parametrize("mesh", [None, {"given": 1}])
def test_the_hairs_own_texture_is_written_off_the_loop(tmp_path, monkeypatch, mesh):
    sc, done, body, seen, plan = _material_case(tmp_path, monkeypatch, mesh)
    watch = Watch(monkeypatch, (face, "load_mesh"), (hair_detail, "_write"), (hair, "match_tris"), (hair, "tri_mask"))
    out = _limited(hair_detail.material(sc, tmp_path / "m.glb", {}, plan, {}, {}, done))
    assert out["record"].get("error") is None and out["record"]["use"] is True
    assert watch.on_loop == [] and watch.calls == ([] if mesh else ["load_mesh"]) + ["_write", "_write", "match_tris", "tri_mask"]
    assert seen["view_mesh"] == seen["into"] == (mesh or {"loaded": str(tmp_path / "m.glb")})
    assert seen["points"] == [[7, 8, 9]] and (seen["split"] == np.eye(4, dtype=bool)).all() and set(seen["after"]) == set(body)
    assert out["body_files"] == {k: tmp_path / "hair" / f"{k}.png" for k in body}
    for k, arr in body.items():
        assert hair_detail._write(arr, tmp_path / f"want_{k}.png").read_bytes() == out["body_files"][k].read_bytes()


@pytest.mark.parametrize("held", ["load_mesh", "_write", "match_tris"])
def test_a_stop_while_the_hairs_texture_is_written_is_not_taken_for_an_error(tmp_path, monkeypatch, held):
    sc, done, body, seen, plan = _material_case(tmp_path, monkeypatch, None)
    watch = Watch(monkeypatch, (face, "load_mesh"), (hair_detail, "_write"), (hair, "match_tris"), held=held)
    assert isinstance(_stop_inside(watch, hair_detail.material(sc, tmp_path / "m.glb", {}, plan, {}, {}, done)), asyncio.CancelledError)
    assert held in watch.done and "split" not in seen
