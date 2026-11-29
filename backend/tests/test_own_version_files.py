"""A step reads an earlier step's file from the nearest version of that step in its own lineage only, and export takes
the rig's files and maps from that rig."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from vgac import library
from vgac.stages import export, mesh
from vgac.stages.base import StageContext


class Packed(Exception):
    """Raised in place of Blender, once export has chosen its inputs."""


class Context(StageContext):
    def __init__(self, tmp_path: Path, version, versions, kept=()):
        self.version = version
        self.db = SimpleNamespace(get=lambda _model, vid: versions.get(vid))
        self.settings = None
        self.asset = SimpleNamespace(id="a", category="prop_rigid", make_it_move=True)
        self.category = {}
        self.platform = "pc_mid"
        self.dir = tmp_path / "out"
        self.dir.mkdir(exist_ok=True)
        self.registered: dict[str, Path] = {}
        self.chosen: dict = {}
        self.kept = {v.stage: v for v in kept}

    def selected_version(self, stage):
        return self.kept.get(stage)

    def register(self, key, path):
        self.registered[key] = Path(path)

    def set_params(self, **values):
        self.chosen.update(values)

    def set_metrics(self, **values):
        pass

    def use_model(self, model_id):
        pass

    def progress(self, fraction=None, message=None):
        pass

    async def blender(self, *args, **kwargs):
        raise Packed


@pytest.fixture(autouse=True)
def files_on_disk(monkeypatch):
    monkeypatch.setattr(library, "version_file", lambda v, key, settings=None: Path(v.files[key]) if v.files.get(key) else None)


def _version(tmp_path, vid, stage, parent=None, keys=(), params=None, metrics=None):
    files = {}
    for key in keys:
        f = tmp_path / f"{vid}_{key}"
        f.write_text(f"{vid} {key}")
        files[key] = str(f)
    return SimpleNamespace(id=vid, stage=stage, parent_version_id=parent.id if parent else None, files=files,
                           params=params or {}, metrics=metrics or {})


def _context(tmp_path, *chain, kept=()):
    """A context for the last version of `chain` (oldest first)."""
    return Context(tmp_path, chain[-1], {v.id: v for v in (*chain, *kept)}, kept)


def _pack(sc, monkeypatch):
    async def no_colliders(*args):
        return "none", {}

    monkeypatch.setattr(export, "_colliders", no_colliders)
    monkeypatch.setattr(export, "pack_texture_maps", lambda *args: {})
    with pytest.raises(Packed):
        asyncio.run(export._pack(sc, {}, "n"))


def test_a_key_the_nearest_version_lacks_is_not_borrowed(tmp_path):
    mesh_v = _version(tmp_path, "m1", "mesh", keys=("glb",))
    older = _version(tmp_path, "p1", "prep", mesh_v, keys=("hair_mesh",))
    newer = _version(tmp_path, "p2", "prep", older, keys=("glb",))
    other_branch = _version(tmp_path, "p3", "prep", mesh_v, keys=("hair_mesh",))
    sc = _context(tmp_path, mesh_v, older, newer, _version(tmp_path, "e1", "export", newer), kept=(other_branch,))
    assert sc.lineage_file("hair_mesh", ("prep",)) is None
    # a stage the lineage has no version of is still read from the kept one
    concept = _version(tmp_path, "c1", "concept", keys=("cutout",))
    sc.kept["concept"] = concept
    assert sc.lineage_file("cutout", ("concept",)) == Path(concept.files["cutout"])


def test_export_takes_rig_files_from_the_nearest_rig_only(tmp_path, monkeypatch):
    prep = _version(tmp_path, "p1", "prep", keys=("glb",))
    old_rig = _version(tmp_path, "r1", "rig", prep, keys=("glb", "anim_glb", "anim_clips", "springs", "hitboxes"))
    new_rig = _version(tmp_path, "r2", "rig", old_rig, keys=("glb",))
    sc = _context(tmp_path, prep, old_rig, new_rig, _version(tmp_path, "e1", "export", new_rig))
    _pack(sc, monkeypatch)
    assert sc.chosen["input"] == "rig.glb"
    assert not {"springs", "hitboxes", "anim_clips"} & set(sc.registered)


def test_export_ships_the_rigs_own_maps(tmp_path, monkeypatch):
    prep = _version(tmp_path, "p1", "prep", keys=("glb", "base_color", "normal"))
    rig = _version(tmp_path, "r1", "rig", prep, keys=("glb", "base_color"))
    sc = _context(tmp_path, prep, rig, _version(tmp_path, "e1", "export", rig))
    _pack(sc, monkeypatch)
    assert sc.registered["base_color"].read_text() == "r1 base_color"
    assert sc.registered["normal"].read_text() == "p1 normal"


def _hair_prep(tmp_path, keys):
    return _version(tmp_path, "p1", "prep", keys=keys, metrics={"hair_library": {"attached": True, "kind": "shell"}})


def _run_pack(tmp_path, monkeypatch, sc, join_ok=True):
    """_pack with a Blender that writes the join's files; -> the (script, args) calls up to pack.py."""
    calls = []

    async def blender(script, args, **kwargs):
        calls.append((script, list(args)))
        if script != "hairbind.py":
            raise Packed
        if join_ok:
            Path(args[1]).write_bytes(b"glb")
        Path(args[args.index("--report") + 1]).write_text('{"ok": %s}' % str(join_ok).lower())

    monkeypatch.setattr(sc, "blender", blender)
    _pack(sc, monkeypatch)
    return calls


def test_library_hair_without_a_rig_is_added_to_the_clean_up_model(tmp_path, monkeypatch):
    prep = _hair_prep(tmp_path, ("glb", "hair_mesh", "hair_base_color"))
    sc = _context(tmp_path, prep, _version(tmp_path, "e1", "export", prep))
    (join, join_args), (pack, pack_args) = _run_pack(tmp_path, monkeypatch, sc)
    assert join == "hairbind.py" and "--no-skeleton" in join_args and "--reference" not in join_args
    assert join_args[0].read_text() == "p1 glb"
    assert join_args[join_args.index("--hair-mesh") + 1] == sc.dir / "hair_mesh.npz"
    assert pack == "pack.py" and pack_args[0] == join_args[1] and "--hair-object" in pack_args
    assert sc.chosen["input"] == "prep.glb"


def test_a_join_that_fails_stops_the_export(tmp_path, monkeypatch):
    prep = _hair_prep(tmp_path, ("glb", "hair_mesh", "hair_base_color"))
    sc = _context(tmp_path, prep, _version(tmp_path, "e1", "export", prep))
    with pytest.raises(RuntimeError, match="hair could not be added"):
        _run_pack(tmp_path, monkeypatch, sc, join_ok=False)


def test_library_hair_whose_files_are_missing_is_refused(tmp_path, monkeypatch):
    prep = _hair_prep(tmp_path, ("glb",))
    sc = _context(tmp_path, prep, _version(tmp_path, "e1", "export", prep))
    with pytest.raises(ValueError, match="would have no hair"):
        _run_pack(tmp_path, monkeypatch, sc)


def test_a_rig_that_bound_the_hair_ships_its_animated_model_as_it_is(tmp_path, monkeypatch):
    prep = _hair_prep(tmp_path, ("glb", "hair_mesh", "hair_base_color"))
    rig = _version(tmp_path, "r1", "rig", prep, keys=("glb", "anim_glb"), metrics={"hair_bind": {"ok": True}})
    sc = _context(tmp_path, prep, rig, _version(tmp_path, "e1", "export", rig))
    [(script, args)] = _run_pack(tmp_path, monkeypatch, sc)
    assert script == "pack.py" and args[0].read_text() == "r1 anim_glb" and "--hair-object" in args


def test_the_delivered_folder_gets_the_hit_boxes_clips_and_colliders():
    assert {"hitboxes", "anim_clips", "colliders"} <= set(export.DELIVER_KEYS)


@pytest.mark.parametrize("params, found", [({"bald_only": True}, True), ({"pose_ready": False}, False)])
def test_pose_ready_picture_follows_a_bald_only_change_alone(tmp_path, monkeypatch, params, found):
    monkeypatch.setattr(mesh.hairlib, "is_library", lambda sc: False)
    first = _version(tmp_path, "t1", "turnaround", keys=("pose_ready_cutout",))
    later = _version(tmp_path, "t2", "turnaround", first, params=params)
    sc = _context(tmp_path, first, later, _version(tmp_path, "m1", "mesh", later))
    assert mesh._pose_ready_cutout(sc) == (Path(first.files["pose_ready_cutout"]) if found else None)
