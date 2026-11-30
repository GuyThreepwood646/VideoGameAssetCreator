"""Try again and Fine-tune keep what the person set apart from what a step worked out for itself.

A version's `params` holds only the settings the person set; what the step worked out is recorded as `resolved`. A redo
therefore works every unset value out again, and keeps every set one. The steps run here for real, with the engines
stood in (test_hair_library_pipeline)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from test_hair_library_pipeline import SHELL, Engines, World, lane1  # noqa: F401  (the card-free run harness)
from vgac import hairlib, main, pipeline, redo, reference
from vgac.db import Asset, Version, session_factory
from vgac.jobs import JobContext
from vgac.stages import base as stage_base
from vgac.stages import concept as concept_stage
from vgac.stages import export as export_stage
from vgac.stages import mesh as mesh_stage
from vgac.stages import prep as prep_stage
from vgac.stages import rig as rig_stage
from vgac.stages import turnaround as turn_stage

MODULES = {"concept": concept_stage, "turnaround": turn_stage, "mesh": mesh_stage, "prep": prep_stage, "rig": rig_stage,
           "export": export_stage}


@pytest.fixture
def engines(settings, monkeypatch):
    e = Engines()
    e.install(monkeypatch)
    return e


@pytest.fixture
def jobs(monkeypatch):
    """The API's own redo endpoints, with the queue stood in: each submitted job is recorded, not queued."""
    sent: list[tuple[str, str, dict[str, Any]]] = []

    def submit(db, asset, v, op, payload):
        sent.append((v.id, op, dict(payload.get("params") or {})))
        return None

    monkeypatch.setattr(pipeline, "submit", submit)
    monkeypatch.setattr(pipeline, "queue", lambda: type("Q", (), {"settings": None, "supervisor": None, "disabled": set()})())
    monkeypatch.setattr(pipeline.firstrun, "blockers", lambda *a, **k: [])
    monkeypatch.setattr(pipeline, "job_to_dict", lambda job: {"id": "job"})
    monkeypatch.setattr(main, "job_to_dict", lambda job: {"id": "job"})
    return sent


def used(v: Version) -> dict[str, Any]:
    """Every setting the version ran with: the person's own, then what the step worked out."""
    return {**v.params, **(getattr(v, "resolved", None) or {})}


class Flow:
    """One asset taken through steps the way the app does it: a run, then Fine-tune or Try again of the result."""

    def __init__(self, world: World, sent: list) -> None:
        self.world, self.sent = world, sent

    def _execute(self, vid: str, op: str, params: dict[str, Any], stop_at_engine: bool = False) -> Version:
        with session_factory()() as db:
            v = db.get(Version, vid)
            ctx = JobContext(job_id="j", instance="b", payload={}, settings=self.world.settings, clients={},
                             _progress_cb=lambda f, m: None)
            sc = stage_base.StageContext(ctx, db, v)
            fn = getattr(MODULES[v.stage], "run" if op == "run" else "adjust")
            asyncio.run(fn(sc, dict(params)))
            v.status = "done"
            db.commit()
            pipeline.select(db, v)
            db.refresh(v)
            return v

    def _take(self) -> Version:
        vid, op, params = self.sent.pop()
        return self._execute(vid, op, params)

    def run(self, stage: str, params: dict[str, Any] | None = None) -> Version:
        with session_factory()() as db:
            main.run_stage(self.world.aid, stage, main.RunIn(params=params or {}), db)
        return self._take()

    def tune(self, v: Version, changes: dict[str, Any] | None = None) -> Version:
        with session_factory()() as db:
            main.adjust_version(v.id, main.AdjustIn(params=changes or {}), db)
        return self._take()

    def again(self, v: Version) -> Version:
        with session_factory()() as db:
            main.run_stage(self.world.aid, v.stage, main.RunIn(params={}, again_of=v.id), db)
        return self._take()

    def set_asset(self, **values: Any) -> None:
        with session_factory()() as db:
            a = db.get(Asset, self.world.aid)
            for k, val in values.items():
                setattr(a, k, val)
            db.commit()


def flow(settings, jobs, prompt: str = "a knight, 1.5 m tall") -> Flow:
    return Flow(World(settings, prompt=prompt), jobs)


# --- the three faults ---------------------------------------------------------------------------------------------------


def test_a_size_the_app_read_is_read_again_by_a_redo(settings, engines, jobs):
    f = flow(settings, jobs)
    f.run("turnaround")
    f.run("mesh")
    first = f.run("prep")
    assert used(first)["size_m"] == 1.5 and first.metrics["size_source"] == "description"
    f.set_asset(prompt="a knight, 2.4 m tall")
    for redo in (f.tune(first), f.again(first)):
        assert used(redo)["size_m"] == 2.4 and redo.metrics["size_source"] == "description"
        assert "size_m" not in redo.params


def test_a_size_the_person_set_stays_through_a_redo(settings, engines, jobs):
    f = flow(settings, jobs)
    f.run("turnaround")
    f.run("mesh")
    first = f.run("prep", {"size_m": 2.0})
    f.set_asset(prompt="a knight, 2.4 m tall")
    for redo in (f.tune(first), f.again(first)):
        assert used(redo)["size_m"] == 2.0 and redo.metrics["size_source"] == "asset"  # set at step 4: now the asset's answer


def test_the_face_tick_still_decides_after_the_first_clean_up(settings, engines, jobs):
    f = flow(settings, jobs)
    f.run("turnaround")
    f.run("mesh")
    first = f.run("prep")
    assert used(first)["face_detail"] is True
    f.set_asset(face_matters=False)
    off = f.tune(first)
    assert used(off)["face_detail"] is False and used(f.again(first))["face_detail"] is False
    f.set_asset(face_matters=True)
    assert used(f.tune(off))["face_detail"] is True and used(f.again(off))["face_detail"] is True


def test_a_face_that_does_not_matter_gets_no_extra_head_triangles(settings, engines, jobs):
    f = flow(settings, jobs)
    f.set_asset(face_matters=False)
    f.run("turnaround")
    f.run("mesh")
    first = f.run("prep")
    assert used(first)["head_triangles"] is False
    args = [str(a) for script, got in engines.blender_calls if script == "prep.py" for a in got]
    assert "--head-gain" not in args or float(args[args.index("--head-gain") + 1]) == 1.0


def test_try_again_at_step_3_keeps_the_room_for_the_head(settings, engines, jobs):
    f = flow(settings, jobs)
    f.run("turnaround")
    first = f.run("mesh")
    assert first.metrics["target_faces_source"] == "recipe" and used(first)["head_room"]
    again = f.again(first)
    assert again.metrics["target_faces_source"] == "recipe"
    assert used(again)["head_room"] == used(first)["head_room"] and used(again)["target_faces"] == used(first)["target_faces"]


def test_a_builder_chosen_by_fall_back_is_not_kept(settings, engines, jobs, monkeypatch):
    from vgac import pixal3d

    f = flow(settings, jobs)
    turn = f.run("turnaround")
    with session_factory()() as db:  # the stand-in pictures fail a view check, which alone would force the fall-back
        v = db.get(Version, turn.id)
        v.metrics = {**v.metrics, "flagged_views": []}
        db.commit()
    monkeypatch.setattr(pixal3d, "missing_files", lambda *a, **k: ["model"])
    first = f.run("mesh")
    assert used(first)["builder"] == "trellis2" and "builder_note" in first.metrics
    monkeypatch.setattr(pixal3d, "missing_files", lambda *a, **k: [])
    for redo in (f.again(first), f.tune(first)):
        assert used(redo)["builder"] == "pixal3d"


# --- every step, every setting --------------------------------------------------------------------------------------------


STEPS = ("turnaround", "mesh", "prep")  # the steps this harness runs whole; the others are covered by the next test


def sticky(before: Version, after: Version) -> list[str]:
    """The step's settings whose source or value a redo changed although nobody chose anything: a setting nobody set must
    stay out of `params` and come out the same."""
    out = []
    for p in reference.STAGE_SCHEMAS[before.stage]:
        name = p["name"]
        if name.endswith("seed"):
            continue
        if name in before.params or name in after.params:
            out.append(f"{before.stage}.{name}: recorded as chosen")
        elif used(before).get(name) != used(after).get(name):
            out.append(f"{before.stage}.{name}: {used(before).get(name)!r} became {used(after).get(name)!r}")
    return out


@pytest.mark.parametrize("path", ["tune", "again"])
def test_no_setting_nobody_chose_becomes_chosen(settings, engines, jobs, path):
    f = flow(settings, jobs)
    found = []
    for stage in STEPS:
        first = f.run(stage)
        second = getattr(f, path)(first)
        third = getattr(f, path)(second)
        found += sticky(first, second) + sticky(second, third)
    assert not found, "\n".join(sorted(set(found)))


class Stop(Exception):
    """The engine was asked for work: the step's settings are recorded by then."""


@pytest.mark.parametrize("stage", ["concept", "rig", "export"])
def test_the_other_steps_record_nothing_nobody_chose_as_chosen(settings, engines, jobs, monkeypatch, stage):
    f = flow(settings, jobs)
    for earlier in STEPS:
        f.run(earlier)

    f.set_asset(make_it_move=stage != "export")  # no rig is run here, so step 6 builds on the clean-up

    async def halt(*a, **k):
        raise Stop()

    for name in ("blender", "comfy"):
        monkeypatch.setattr(stage_base.StageContext, name, halt)
    with session_factory()() as db:
        main.run_stage(f.world.aid, stage, main.RunIn(params={}), db)
    vid, _op, params = f.sent.pop()
    with pytest.raises(Stop):
        f._execute(vid, "run", params)
    with session_factory()() as db:
        v = db.get(Version, vid)
        names = [p["name"] for p in reference.STAGE_SCHEMAS[stage] if p["name"] in v.params and not p["name"].endswith("seed")]
        assert not names, names


def test_a_fault_planted_in_a_real_run_is_found(settings, engines, jobs, monkeypatch):
    """One setting taken out of the central write rule, so the step writes it among the choices: the check names it."""
    real = redo.worked_names
    monkeypatch.setattr(redo, "worked_names", lambda stage: real(stage) - {"size_m"})
    f = flow(settings, jobs)
    f.run("turnaround")
    f.run("mesh")
    first = f.run("prep")
    assert sticky(first, f.tune(first)) == ["prep.size_m: recorded as chosen"]


def test_a_planted_sticky_setting_is_found():
    """The check itself fails on a planted fault: one worked-out value written where chosen ones go."""
    def version(params: dict, resolved: dict) -> Any:
        return type("V", (), {"stage": "prep", "params": params, "resolved": resolved})()

    clean = version({}, {"size_m": 1.5})
    planted = version({"size_m": 1.5}, {})
    assert sticky(clean, clean) == []
    assert sticky(clean, planted) == ["prep.size_m: recorded as chosen"]
    assert sticky(clean, version({}, {"size_m": 1.8})) == ["prep.size_m: 1.5 became 1.8"]


# --- what is carried, for every setting of every step -----------------------------------------------------------------


def row(stage: str, params: dict, resolved: dict | None = None) -> Any:
    return type("V", (), {"stage": stage, "params": params, "resolved": {} if resolved is None else resolved, "metrics": {},
                          "asset_id": "a"})()


def another(p: dict) -> Any:
    """A valid value of the setting that is not its default."""
    kind = p["type"]
    if kind == "boolean":
        return p["default"] is not True
    if kind == "select":
        return next(o for o in p["options"] if o != p["default"])
    if kind == "multiselect":
        return list(p["options"])[:1]
    if kind in ("number", "integer"):
        low = p.get("min", 1)
        return low if low != p["default"] else low + p.get("step", 1)
    return "0.5, 0.2" if p["name"] == "lods" else "a note"


@pytest.mark.parametrize("stage", list(reference.STAGE_SCHEMAS))
def test_every_setting_the_person_set_is_carried_by_both_redos(stage):
    for p in reference.STAGE_SCHEMAS[stage]:
        name = p["name"]
        if p["type"] in redo.LORA_TYPES or (stage == "concept" and name == "prompt_override"):
            continue
        value = reference.concept_models()[-1] if name == "model" else "trellis2" if name == "builder" else another(p)
        v = row(stage, {name: value}, {name: value})
        assert redo.carried(None, v, "tune")[0].get(name) == value, name
        got = redo.carried(None, v, "again")[0]
        assert (name not in got) if redo.is_seed(name) else got.get(name) == value, name


@pytest.mark.parametrize("stage", list(reference.STAGE_SCHEMAS))
def test_nothing_a_step_worked_out_is_carried(stage):
    worked = {n: "worked out" for n in redo.worked_names(stage)}
    v = row(stage, {}, dict(worked))
    for mode in ("tune", "again"):
        assert redo.carried(None, v, mode) == ({}, {})
    assert redo.carried(None, v, "copy") == ({}, worked)


def test_a_redo_drops_the_words_of_the_earlier_change_and_keeps_the_described_list():
    v = row("concept", {"instruction": "a red hat", "refine_of": "x", "described": [{"words": "a red hat"}], "prompt_override": "p"})
    for mode in ("tune", "again"):
        got = redo.carried(None, v, mode)[0]
        assert got["described"] == [{"words": "a red hat"}] and "instruction" not in got and "refine_of" not in got
    assert redo.carried(None, v, "copy")[0]["instruction"] == "a red hat"


def test_a_default_lora_follows_the_system_page_on_try_again_only():
    default = row("turnaround", {"view_addons": {"mine": "normal"}, "view_addons_by_default": ["mine"]})
    assert "view_addons" not in redo.carried(None, default, "again")[0]
    assert redo.carried(None, default, "tune")[0]["view_addons"] == {"mine": "normal"}
    for kept in (row("turnaround", {"view_addons": {}, "view_addons_by_default": []}),  # switched off
                 row("turnaround", redo.mark_own("turnaround", {"view_addons": {"mine": "normal"}, "view_addons_by_default": ["mine"]})),
                 row("turnaround", {"view_addons": {"mine": "normal", "other": "strong"}, "view_addons_by_default": ["mine"]})):
        for mode in ("again", "tune"):
            assert redo.carried(None, kept, mode)[0]["view_addons"] == kept.params["view_addons"]


def test_try_again_refuses_a_version_of_another_step(settings, engines, jobs):
    from fastapi import HTTPException

    f = flow(settings, jobs)
    turn = f.run("turnaround")
    with session_factory()() as db, pytest.raises(HTTPException) as e:
        main.run_stage(f.world.aid, "mesh", main.RunIn(again_of=turn.id), db)
    assert e.value.status_code == 400


def test_fine_tune_keeps_the_seed_and_try_again_draws_a_new_one(settings, engines, jobs):
    f = flow(settings, jobs)
    f.run("turnaround")
    first = f.run("mesh")
    assert used(f.tune(first))["seed"] == used(first)["seed"]
    assert used(f.again(first))["seed"] != used(first)["seed"]


def test_a_clean_up_that_reads_another_size_says_so(settings, engines, jobs):
    f = flow(settings, jobs)
    f.run("turnaround")
    f.run("mesh")
    first = f.run("prep")
    assert "size_change" not in first.metrics
    f.set_asset(prompt="a knight, 2.4 m tall")
    redone = f.tune(first)
    assert redone.metrics["size_change"] == {"was": 1.5, "now": 2.4, "source": "description"}
    line = next(c for c in redone.metrics["checks"] if c["name"] == "size_m")["help"]
    assert "was 1.5 m before, now 2.4 m: read from your description." in line


def test_the_hands_are_still_favoured_when_the_face_does_not_matter():
    from vgac import headtris

    rec = {"mesh": {}, "surface": {"shading": "smooth"}}
    room = {"head_room": 2.5}
    off = headtris.plan(rec, "humanoid", {}, "smooth", room, face_matters=False)
    assert off == {"weighted": True, "reason": "face_off", "head": False}
    args = headtris.blender_args(off, True)
    assert args[args.index("--head-gain") + 1] == 1.0 and "--hand-gain" in args
    asked = headtris.plan(rec, "humanoid", {"head_triangles": True}, "smooth", room, face_matters=False)
    assert headtris.blender_args(asked, True)[3] == headtris.HEAD_GAIN
    assert headtris.plan(rec, "humanoid", {"hand_triangles": False}, "smooth", room, face_matters=False)["weighted"] is False


# --- versions made before the two were kept apart -----------------------------------------------------------------------


def old_row(settings, stage: str, params: dict, metrics: dict | None = None) -> tuple[Any, str]:
    """A stored version of the old kind (resolved NULL) on a fresh asset."""
    w = World(settings, prompt="a knight, 1.5 m tall")
    with session_factory()() as db:
        v = Version(asset_id=w.aid, stage=stage, status="done")
        v.params, v.metrics = params, metrics or {}
        db.add(v)
        db.commit()
        return w, v.id


def own(vid: str) -> dict:
    with session_factory()() as db:
        return redo.chosen(db, db.get(Version, vid))


def test_old_rows_values_the_step_recorded_are_not_choices(settings):
    _, vid = old_row(settings, "mesh", {"builder": "trellis2", "engine": "trellis", "target_faces": 49000, "target_faces_source": "chosen",
                                        "texture_size": 2048, "texture_source": "recipe", "input_view": "quarter", "padding": 16,
                                        "remesh": True, "upsample": 1024, "tex_steps": 24, "seed": 5},
                     {"builder_note": "it fell back"})
    assert own(vid) == {"seed": 5}
    _, vid = old_row(settings, "prep", {"size_m": 1.5, "size_axis": "height", "size_word": "tall", "face_detail": True,
                                        "head_triangles": True, "pivot": "base", "shading": "auto", "face_strength": 1.0},
                     {"size_source": "chosen"})
    assert own(vid) == {}  # the size is what the description reads


def test_old_rows_what_differs_from_the_rules_stays_chosen(settings):
    _, vid = old_row(settings, "prep", {"size_m": 3.2, "size_axis": "height", "size_word": "tall", "face_detail": False,
                                        "head_triangles": False, "face_strength": 0.5}, {"size_source": "chosen"})
    assert own(vid) == {"size_m": 3.2, "head_triangles": False, "face_strength": 0.5}
    _, vid = old_row(settings, "mesh", {"target_faces": 12345, "target_faces_source": "chosen", "builder": "trellis2", "engine": "trellis"})
    assert own(vid) == {"target_faces": 12345, "builder": "trellis2"}  # people build with pixal3d unless someone says otherwise


def test_old_rows_a_size_once_read_for_the_asset_is_not_a_choice(settings):
    w, _ = old_row(settings, "prep", {"size_m": 0.7}, {"size_source": "description"})
    with session_factory()() as db:
        v = Version(asset_id=w.aid, stage="prep", status="done")
        v.params, v.metrics = {"size_m": 0.7}, {"size_source": "chosen"}  # handed back by a redo
        db.add(v)
        db.commit()
        again = v.id
    assert "size_m" not in own(again)


def test_a_chosen_hairstyle_and_a_picked_one_survive_a_redo(settings, engines, jobs, lane1):
    """A style chosen on a clean-up stays with it through Fine-tune; a style picked on the asset is read again from the asset."""
    f = Flow(World(settings, prompt="a woman with a ponytail", hair={"source": "library", "pick": None}), jobs)
    f.run("turnaround")
    f.run("mesh")
    chosen_ = f.run("prep", {"hair_style": SHELL})
    assert used(chosen_)["hair_style"] == SHELL and used(chosen_)["hair_style_source"] == "chosen"
    again = f.tune(chosen_, {"smooth_angle": 50.0})
    assert used(again)["hair_style"] == SHELL and used(again)["hair_style_source"] == "chosen"
    with session_factory()() as db:
        hairlib.set_choice(db, db.get(Asset, f.world.aid), pick=SHELL, changed_by="page")
    picked = f.run("prep")
    assert used(picked)["hair_style"] == SHELL and used(picked)["hair_style_source"] == "picked" and "hair_style" not in picked.params
    for redo_ in (f.tune(picked), f.again(picked)):
        assert used(redo_)["hair_style"] == SHELL and used(redo_)["hair_style_source"] == "picked"


def test_try_again_leaves_out_a_stored_choice_the_step_does_not_offer(settings):
    """Some steps recorded what drew or built a version under a setting's name; sent back as a choice it would be refused."""
    for stage, params in (("concept", {"model": "qwen_edit", "source": "compose"}), ("mesh", {"engine": "material"})):
        _, vid = old_row(settings, stage, params)
        with session_factory()() as db:
            again = redo.carried(db, db.get(Version, vid), "again")[0]
        assert not {"model", "engine"} & set(again), stage
        reference.validate_params(stage, again, "humanoid")


def test_a_typed_change_to_a_build_that_fell_back_edits_with_the_builder_it_was_made_by(settings, engines, jobs, monkeypatch):
    """The API allows the change because the parent was built from one picture; the step must build it the same way,
    even once the category's own builder could run again."""
    from vgac import pixal3d

    edited = []

    async def edit(sc, instruction, source, from_parent, **kw):
        edited.append(instruction)
        sc.register(mesh_stage.EDITED_KEY, sc.copy_in(source, "edited_cutout.png"))
        return source

    monkeypatch.setattr(mesh_stage, "_edit_picture", edit)
    f = flow(settings, jobs)
    turn = f.run("turnaround")
    with session_factory()() as db:
        v = db.get(Version, turn.id)
        v.metrics = {**v.metrics, "flagged_views": []}
        db.commit()
    monkeypatch.setattr(pixal3d, "missing_files", lambda *a, **k: ["model"])
    first = f.run("mesh")
    monkeypatch.setattr(pixal3d, "missing_files", lambda *a, **k: [])
    with session_factory()() as db:
        main.refine_version(first.id, main.RefineIn(instruction="a longer cloak"), db)
    vid, op, params = f.sent.pop()
    with session_factory()() as db:
        v = db.get(Version, vid)
        ctx = JobContext(job_id="j", instance="b", payload={}, settings=f.world.settings, clients={}, _progress_cb=lambda a, b: None)
        sc = stage_base.StageContext(ctx, db, v)
        asyncio.run(mesh_stage.refine(sc, "a longer cloak", None, None, params))
        db.refresh(v)
        assert edited == ["a longer cloak"] and used(v)["builder"] == "trellis2" and "builder" not in v.params
