"""An edited or owner-supplied picture carries through later steps.

Each test drives one selection function with a small stand-in for the stage context, so no ComfyUI or model is needed.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from vgac import hairlib, srcproject
from vgac.stages import concept, mesh, turnaround
from vgac.stages.base import StageContext  # noqa: F401  (the real context these functions are written for)


class Ctx:
    """The lineage lookups the selection functions use: one mesh version (with its params) and named files."""

    def __init__(self, mesh_params=None, files=None, stage="prep", category="humanoid"):
        self.mesh = SimpleNamespace(stage="mesh", params=mesh_params or {}, metrics={}, files={})
        self.files = dict(files or {})
        self.version = SimpleNamespace(stage=stage, params={}, id="v" * 32, parent_version_id=None, metrics={}, files={})
        self.asset = SimpleNamespace(category=category, parts=[], prompt="a knight")
        self.project = SimpleNamespace(style_lock={})
        self.settings = None
        self.dir = Path(".")

    def stage_version(self, stage):
        return self.mesh if stage == "mesh" else None

    def lineage_file(self, key, stages=None):
        return self.files.get(key)


def test_an_edited_picture_paints_no_turnaround_view(monkeypatch):
    # the 3D build came from an edited picture, so the unedited turnaround views are not painted back on.
    sc = Ctx(mesh_params={"picture_edit": True}, files={"front_cutout": Path("front.png"), "left_cutout": Path("left.png")})
    assert srcproject._turn_pictures(sc, {}) == {}


def test_an_unedited_build_still_paints_the_turnaround_views(monkeypatch):
    sc = Ctx(files={"left_cutout": Path("left.png"), "back_cutout": Path("back.png")})
    monkeypatch.setattr(hairlib, "is_library", lambda s: False)
    turn = srcproject._turn_pictures(sc, {})
    assert turn["left"] == Path("left.png") and turn["back"] == Path("back.png")


def test_an_edited_picture_is_the_reference_for_the_face_hair_and_eye_passes():
    # the face, hair and eye passes read the mesh's input picture when the person edited the build.
    sc = Ctx(mesh_params={"picture_edit": True}, files={"input": Path("edited.png"), "cutout": Path("step1.png")})
    assert srcproject.pass_picture(sc) == Path("edited.png")


def test_an_unedited_build_keeps_the_step_one_reference_for_the_passes():
    sc = Ctx(files={"input": Path("input.png"), "cutout": Path("step1.png")})
    assert srcproject.pass_picture(sc) == Path("step1.png")


def test_library_hair_paints_the_bald_views_and_never_the_back(monkeypatch):
    # the bald model is painted from the bald pictures, not the haired views.
    sc = Ctx(files={"bald_quarter_cutout": Path("bq.png"), "bald_left_cutout": Path("bl.png"),
                    "bald_right_cutout": Path("br.png"), "back_cutout": Path("haired_back.png"),
                    "left_cutout": Path("haired_left.png")})
    monkeypatch.setattr(hairlib, "is_library", lambda s: True)
    turn = srcproject._turn_pictures(sc, {})
    assert "back" not in turn
    assert turn["left"] == Path("bl.png") and turn["right"] == Path("br.png") and turn["quarter"] == Path("bq.png")


def test_a_lightness_match_on_an_edited_picture_has_no_step_one_target(monkeypatch):
    # an edit that changes lightness is not pulled back toward the step 1 picture.
    monkeypatch.setattr(hairlib, "is_library", lambda s: False)
    sc = Ctx(files={"cutout": Path("step1.png")}, stage="mesh")
    sc.version.stage = "mesh"
    sc.version.params = {"picture_edit": True}  # the build's own version carries the edit mark while it runs
    assert mesh.lightness_step1(sc) is None


def test_a_lightness_match_on_library_hair_has_no_step_one_target(monkeypatch):
    monkeypatch.setattr(hairlib, "is_library", lambda s: True)
    sc = Ctx(files={"cutout": Path("step1.png")}, stage="mesh")
    sc.version.stage = "mesh"
    assert mesh.lightness_step1(sc) is None


def test_an_unedited_built_hair_build_keeps_the_step_one_target(monkeypatch):
    monkeypatch.setattr(hairlib, "is_library", lambda s: False)
    sc = Ctx(files={"cutout": Path("step1.png")}, stage="mesh")
    sc.version.stage = "mesh"
    assert mesh.lightness_step1(sc) == Path("step1.png")


def test_a_redraw_with_words_carries_the_project_rule_sentence(monkeypatch):
    # the rules that apply reach the picture editor with the typed words.
    sc = Ctx()
    sc.project.style_lock = {"rules": [{"scope": "all", "add": "Keep the cape blue"}, {"scope": "prop", "add": "not shown"}]}
    words = concept.redraw_words(sc, "remove the hat")
    assert words == "remove the hat Keep the cape blue."
    assert concept.redraw_words(sc, "  ") == "  "  # no words: nothing is added


class BaldSC:
    """The stand-in for the adjust that makes the bald pictures: copies go to the new version's own files."""

    def __init__(self, parent, tmp):
        self.parent = parent
        self.settings = None
        self.version = SimpleNamespace(stage="turnaround", params={}, id="n" * 32, metrics={}, files={})
        self.registered: dict[str, str] = {}
        self.tmp = tmp

    def copy_in(self, src, name):
        return Path(src)

    def register(self, key, path):
        self.registered[key] = Path(path).name

    def set_params(self, **kw):
        self.version.params = dict(kw)

    def set_metrics(self, **kw):
        self.version.metrics = dict(kw)

    def progress(self, *_a, **_k):
        pass


def test_a_bald_only_adjust_carries_the_pose_pictures_and_the_marks(tmp_path, monkeypatch):
    # the pose-ready pictures and the moved marks go forward from the parent.
    files = {"pose_ready_picture": tmp_path / "pose_ready_picture.png", "pose_ready_cutout": tmp_path / "pose_ready_cutout.png",
             "marks": tmp_path / "marks.json"}
    parent = SimpleNamespace(stage="turnaround", id="p" * 32, params={}, metrics={"views": {}}, files=files)
    real = turnaround.library.version_file
    monkeypatch.setattr(turnaround.library, "version_file", lambda v, key, settings: files.get(key) if v is parent else real(v, key, settings))
    for name in ("_publish_views", "_note_second_quarter", "_start_bald"):
        monkeypatch.setattr(turnaround, name, lambda *a, **k: None)

    async def no_run(*a, **k):
        return None

    monkeypatch.setattr(turnaround, "_run_bald", no_run)
    sc = BaldSC(parent, tmp_path)
    asyncio.run(turnaround._bald_only(sc, parent, None, {}))
    assert sc.registered == {"pose_ready_picture": "pose_ready_picture.png", "pose_ready_cutout": "pose_ready_cutout.png",
                             "marks": "marks.json"}
