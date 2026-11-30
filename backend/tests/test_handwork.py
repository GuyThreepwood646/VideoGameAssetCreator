"""Hand work is carried to a step made again, or named as lost: nothing the person did by hand goes quietly."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from vgac import autopilot, compose, library, main, pipeline
from vgac.db import Asset, Project, Version, session_factory


@pytest.fixture
def jobs(monkeypatch):
    sent: list[tuple[str, str, dict[str, Any]]] = []
    monkeypatch.setattr(pipeline, "submit", lambda db, a, v, op, payload: sent.append((v.id, op, dict(payload.get("params") or {}))))
    monkeypatch.setattr(pipeline, "queue", lambda: type("Q", (), {"settings": None, "supervisor": None, "disabled": set()})())
    monkeypatch.setattr(pipeline.firstrun, "blockers", lambda *a, **k: [])
    monkeypatch.setattr(pipeline, "job_to_dict", lambda job: {"id": "job"})
    for module in (main, compose):
        monkeypatch.setattr(module, "job_to_dict", lambda job: {"id": "job"})
    return sent


class Made:
    """An asset with stored versions, each built on the one before it."""

    def __init__(self, settings, category: str = "humanoid") -> None:
        self.settings = settings
        with session_factory()() as db:
            p = Project(name="P")
            db.add(p)
            db.commit()
            a = Asset(project_id=p.id, name="x", category=category, style_preset="painted", platform_target="pc_mid", prompt="a thing")
            db.add(a)
            db.commit()
            self.aid = a.id

    def version(self, stage: str, parent: str | None = None, params: dict | None = None, resolved: dict | None = None,
                files: dict[str, bytes] | None = None, status: str = "done", selected: bool = True, metrics: dict | None = None) -> str:
        with session_factory()() as db:
            a = db.get(Asset, self.aid)
            v = Version(asset_id=self.aid, stage=stage, parent_version_id=parent, status=status, selected=selected)
            v.params, v.resolved, v.metrics = params or {}, {} if resolved is None else resolved, metrics or {}
            db.add(v)
            db.commit()
            folder = library.version_dir(a, v, self.settings)
            written = {}
            for key, data in (files or {}).items():
                path = folder / (key + (".json" if key == "parts" else ".glb" if key == "glb" else ".png"))
                path.write_bytes(data)
                written[key] = path
            library.register_files(v, written, self.settings)
            db.commit()
            return v.id

    def set_aside(self, *ids: str) -> None:
        """As an automatic rebuild does: the later results are unkept and rejected."""
        with session_factory()() as db:
            for vid in ids:
                v = db.get(Version, vid)
                v.selected, v.status = False, "rejected"
            db.commit()

    def run(self, jobs, stage: str, params: dict | None = None) -> tuple[Version, dict[str, Any]]:
        with session_factory()() as db:
            pipeline.run_stage(db, db.get(Asset, self.aid), stage, params=params or {})
        vid, _op, payload = jobs.pop()
        with session_factory()() as db:
            return db.get(Version, vid), payload


MOVES = [{"clip": "ual1:Wave", "name": "wave", "loop": False}]


def test_added_and_removed_moves_and_the_chosen_stand_still_survive_a_rebuild(settings, jobs):
    m = Made(settings)
    prep = m.version("prep")
    rig = m.version("rig", prep, {"added_moves": MOVES, "removed_moves": ["run"], "idle_source": "ual1:Idle_Talk"})
    m.set_aside(rig)
    new, payload = m.run(jobs, "rig")
    for got in (payload, new.params):
        assert got["added_moves"] == MOVES and got["removed_moves"] == ["run"] and got["idle_source"] == "ual1:Idle_Talk"


def test_moves_the_request_sends_win_and_an_old_default_stand_still_is_not_a_choice(settings, jobs):
    m = Made(settings)
    prep = m.version("prep")
    with session_factory()() as db:
        v = db.get(Version, m.version("rig", prep, {"added_moves": MOVES, "idle_source": "builtin"}))
        v.resolved = None  # stored before choices were told apart
        db.commit()
    _, payload = m.run(jobs, "rig", {"added_moves": []})
    assert payload["added_moves"] == [] and "idle_source" not in payload


def test_the_chosen_front_goes_with_the_same_3d_model_only(settings, jobs):
    m = Made(settings, "prop_rigid")
    mesh = m.version("mesh")
    m.set_aside(m.version("prep", mesh, {"face_yaw": 90}, {"face_yaw": 90}))
    assert m.run(jobs, "prep")[1]["face_yaw"] == 90
    m2 = Made(settings, "prop_rigid")
    old_mesh = m2.version("mesh", selected=False)
    m2.set_aside(m2.version("prep", old_mesh, {"face_yaw": 90}, {"face_yaw": 90}))
    m2.version("mesh")
    assert "face_yaw" not in m2.run(jobs, "prep")[1]


def test_your_own_side_pictures_go_with_the_same_step_1_picture(settings, jobs):
    m = Made(settings)
    concept = m.version("concept")
    m.set_aside(m.version("turnaround", concept, {"supplied_views": ["back"]}, files={"supplied_back": b"mine"}))
    new, payload = m.run(jobs, "turnaround")
    assert payload["supplied_views"] == ["back"]
    assert library.version_file(new, "supplied_back", settings).read_bytes() == b"mine"


def test_your_own_side_pictures_are_named_when_the_step_1_picture_changed(settings, jobs):
    m = Made(settings)
    old = m.version("concept", selected=False)
    m.set_aside(m.version("turnaround", old, {"supplied_views": ["back"]}, files={"supplied_back": b"mine"}))
    m.version("concept")
    new, payload = m.run(jobs, "turnaround")
    assert payload["own_views_left_out"] == ["back"] and "supplied_views" not in payload and "supplied_back" not in new.files


def test_try_again_at_step_5_carries_the_moves_too(settings, jobs):
    m = Made(settings)
    prep = m.version("prep")
    rig = m.version("rig", prep, {"removed_moves": ["roll"]})
    with session_factory()() as db:
        main.run_stage(m.aid, "rig", main.RunIn(again_of=rig), db)
    assert jobs.pop()[2]["removed_moves"] == ["roll"]


# --- the automatic run -------------------------------------------------------------------------------------------------


def test_a_clean_up_made_after_the_skeleton_makes_the_later_steps_stale(settings):
    m = Made(settings)
    mesh = m.version("mesh")
    prep = m.version("prep", mesh, selected=False)
    rig = m.version("rig", prep)
    export = m.version("export", rig)
    painted = m.version("prep", prep)
    with session_factory()() as db:
        assert autopilot.stale(db, db.get(Version, rig)) and autopilot.stale(db, db.get(Version, export))
        assert not autopilot.stale(db, db.get(Version, painted))
        pipeline.select(db, db.get(Version, prep))  # the older clean-up kept again: the skeleton is current
        assert not autopilot.stale(db, db.get(Version, rig))


@pytest.mark.parametrize("given, kept", [
    ({}, {"turnaround": {"pose_ready": True}}),  # none sent for the step gone back to: its usual settings
    ({"export": {"collider": "hull"}}, {"turnaround": {"pose_ready": True}, "export": {"collider": "hull"}}),
])
def test_going_back_to_a_step_keeps_the_other_steps_settings(given, kept):
    stored = {"turnaround": {"pose_ready": True}, "export": {"collider": "mesh"}}
    assert autopilot.merged_stage_params(stored, given, "export") == kept
    assert autopilot.merged_stage_params(stored, given, None) == (given or None)  # a new run replaces them, as before


# --- pictures made of the person's own ----------------------------------------------------------------------------------


def test_try_again_on_a_combined_picture_combines_the_same_pictures_again(settings, jobs):
    m = Made(settings)
    roles = [{"role": "face", "note": None}, {"role": "outfit", "note": None}]
    first = m.version("concept", params={"source": "compose", "compose_roles": roles, "words": "a thing", "seed": 3, "model": "qwen_edit"},
                      files={"compose_1": b"one", "compose_2": b"two"})
    with session_factory()() as db:
        main.run_stage(m.aid, "concept", main.RunIn(again_of=first, count=2), db)
    made = list(jobs)
    assert [op for _, op, _ in made] == ["compose"]  # one picture, from the same pictures, never from the words alone
    with session_factory()() as db:
        new = db.get(Version, made[0][0])
        assert new.params["source"] == "compose" and new.params["compose_roles"] == roles and new.params.get("seed") != 3
        assert library.version_file(new, "compose_2", settings).read_bytes() == b"two"


@pytest.mark.parametrize("source", ["upload", "upload_edit", "from_model"])
def test_try_again_on_your_own_picture_is_refused_plainly(settings, jobs, source):
    m = Made(settings)
    first = m.version("concept", params={"source": source}, files={"image": b"mine"})
    with session_factory()() as db, pytest.raises(pipeline.Conflict) as e:  # the API answers 409 with the sentence
        main.run_stage(m.aid, "concept", main.RunIn(again_of=first), db)
    assert e.value.status == 409 and "your own" in e.value.detail and not jobs


def test_try_again_on_a_painted_picture_made_bigger_paints_again(settings, jobs):
    m = Made(settings)
    painted = m.version("concept", params={}, selected=False)
    bigger = m.version("concept", painted, {"source": "upload_edit", "upscaled_from": painted})
    with session_factory()() as db:
        main.run_stage(m.aid, "concept", main.RunIn(again_of=bigger), db)
    assert jobs.pop()[1] == "run"


@pytest.mark.parametrize("changed", [True, False])
def test_a_rig_made_again_takes_the_placed_points_and_says_when_it_moved_them(settings, changed):
    import trimesh

    from vgac import declared_parts
    from vgac.jobs import JobContext
    from vgac.stages import base, rig

    def box(size: float) -> bytes:
        return trimesh.creation.box(extents=(size, size, size)).export(file_type="glb")

    m = Made(settings)
    rows = [{"name": "tail", "kind": "sway", "location": [0.5, 0.5, 0.5]}]
    first_prep = m.version("prep", files={"glb": box(1.0)}, selected=False)
    old = m.version("rig", first_prep, files={"parts": json.dumps({"parts": rows}).encode()})
    m.set_aside(old)
    prep = m.version("prep", files={"glb": box(1.4 if changed else 1.0)})
    new = m.version("rig", prep, status="running", selected=False)
    with session_factory()() as db:
        ctx = JobContext(job_id="j", instance="host", payload={}, settings=settings, clients={}, _progress_cb=lambda f, msg: None)
        sc = base.StageContext(ctx, db, db.get(Version, new))
        rig.carry_points(sc)
        rig.record_stiff_points(sc)
        got = declared_parts.read_placed(rig.stiff_parts_path(sc))
        metrics = sc.version.metrics
        assert sc.file("parts") is not None  # the new version holds the points itself
    assert [r["name"] for r in got] == ["tail"]
    if changed:
        assert got[0]["location"] == [0.7, 0.7, 0.7] and "moved with the changed model" in metrics["points_note"]
    else:
        assert got[0]["location"] == [0.5, 0.5, 0.5] and "points_note" not in metrics

# --- by the routes a person takes --------------------------------------------------------------------------------------


def test_your_picture_added_on_a_step_2_version_still_goes_with_its_step_1_picture(settings, jobs):
    m = Made(settings)
    concept = m.version("concept")
    first = m.version("turnaround", concept, selected=False)
    added = m.version("turnaround", first, {"supplied_views": ["back"]}, files={"supplied_back": b"mine"}, selected=False)
    m.version("turnaround", added, {"supplied_views": ["back"]}, files={"supplied_back": b"mine"})  # a side redrawn since
    new, payload = m.run(jobs, "turnaround")
    assert payload["supplied_views"] == ["back"] and "own_views_left_out" not in payload
    assert library.version_file(new, "supplied_back", settings).read_bytes() == b"mine"


def test_a_picture_sent_with_the_request_wins_its_view_and_the_others_carry(settings, jobs):
    m = Made(settings)
    concept = m.version("concept")
    m.set_aside(m.version("turnaround", concept, {"supplied_views": ["back", "left"]},
                          files={"supplied_back": b"old back", "supplied_left": b"old left"}))
    new, payload = m.run(jobs, "turnaround", {"supplied_views": ["left"]})
    assert payload["supplied_views"] == ["back", "left"]
    assert library.version_file(new, "supplied_back", settings).read_bytes() == b"old back"
    assert library.version_file(new, "supplied_left", settings) is None  # the request writes its own


def test_asking_for_no_pictures_of_your_own_carries_none(settings, jobs):
    m = Made(settings)
    concept = m.version("concept")
    m.set_aside(m.version("turnaround", concept, {"supplied_views": ["back"]}, files={"supplied_back": b"mine"}))
    new, payload = m.run(jobs, "turnaround", {"supplied_views": []})
    assert payload["supplied_views"] == [] and "supplied_back" not in new.files


def test_try_again_takes_the_hand_work_of_the_version_repeated(settings, jobs):
    m = Made(settings)
    prep = m.version("prep")
    first = m.version("rig", prep, {"removed_moves": ["roll"]}, selected=False)
    m.version("rig", prep, {"added_moves": MOVES})
    with session_factory()() as db:
        main.run_stage(m.aid, "rig", main.RunIn(again_of=first), db)
    got = jobs.pop()[2]
    assert got["removed_moves"] == ["roll"] and "added_moves" not in got


def test_work_on_a_version_you_rejected_does_not_come_back(settings, jobs):
    m = Made(settings)
    prep = m.version("prep")
    m.version("rig", prep, {"added_moves": MOVES}, selected=False)
    thrown = m.version("rig", prep, {"removed_moves": ["roll"]})
    with session_factory()() as db:
        main.reject_version(thrown, db)
    _, payload = m.run(jobs, "rig")
    assert "removed_moves" not in payload and payload["added_moves"] == MOVES


# --- placed points on a model that changed ------------------------------------------------------------------------------


def _box(extents, subdivide=0, yaw=0):
    import numpy as np
    import trimesh

    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation((0, extents[1] / 2, 0))  # stands on the ground, as a cleaned-up model does
    for _ in range(subdivide):
        mesh = mesh.subdivide()
    if yaw:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(yaw), (0, 1, 0)))
    return mesh


@pytest.mark.parametrize("new_size, turn, want", [
    ((6.0, 4.0, 4.0), 0, (3.0, 2.0, 0.6)),       # the same shape, made twice as big
    ((2.0, 2.0, 3.0), 90, (0.3, 1.0, -1.5)),     # the front turned a quarter
    ((4.0, 4.0, 6.0), 90, (0.6, 2.0, -3.0)),     # both
])
def test_points_keep_their_place_on_a_model_that_is_bigger_or_turned(new_size, turn, want):
    from vgac.stages import rig

    old = _box((3.0, 2.0, 2.0))
    # `new` is the old shape turned about the upright axis and made bigger
    new = _box(new_size)
    rows = [{"name": "sign", "kind": "sway", "location": [1.5, 1.0, 0.3]}]  # on the +X face
    moved, count, _ = rig.carry_to(rows, old, new, turn)
    assert count == 1 and moved[0]["location"] == pytest.approx(list(want), abs=1e-3)


def test_points_stay_put_when_only_the_picture_on_the_model_changed():
    from vgac.stages import rig

    old = _box((1.0, 1.0, 1.0))
    again = _box((1.0, 1.0, 1.0))
    again.unmerge_vertices()  # the same surface, stored differently (as a painted copy is)
    assert rig.same_shape(old, again)
    assert not rig.same_shape(old, _box((1.0, 1.2, 1.0)))


def test_a_point_on_a_flat_panel_stays_on_the_panel_not_at_a_corner():
    from vgac.stages import rig

    old, new = _box((2.0, 2.0, 2.0), subdivide=2), _box((2.0, 2.0, 2.0))
    rows = [{"name": "flag", "kind": "sway", "location": [1.0, 1.1, 0.2]}]
    moved, _, longest = rig.carry_to(rows, old, new, 0)
    assert moved[0]["location"] == pytest.approx([1.0, 1.1, 0.2], abs=1e-3) and longest < 1e-3


# --- an automatic run that makes a step again ---------------------------------------------------------------------------


@pytest.mark.parametrize("ending", ["error", "cancelled", "done"])
def test_the_kept_skeleton_stays_until_its_replacement_is_kept(settings, monkeypatch, ending):
    import asyncio

    m = Made(settings, "humanoid")
    concept = m.version("concept")
    turn = m.version("turnaround", concept)
    mesh = m.version("mesh", turn)
    first = m.version("prep", mesh, selected=False)
    old = m.version("rig", first)
    m.version("prep", first)

    async def finish(ids):
        with session_factory()() as db:
            v = db.get(Version, ids[0])
            if ending == "cancelled":
                v.status, v.error = "rejected", "cancelled"
            else:
                v.status = ending
            db.commit()

    def start(db, a, stage, count=1, params=None, **_):
        v = pipeline.new_version(db, a, stage, pipeline.selected(db, a.id, "prep"), {})
        return [{"version": {"id": v.id}, "job": {"id": "job"}}]

    monkeypatch.setattr(pipeline, "run_stage", start)
    monkeypatch.setattr(autopilot, "_wait", finish)
    monkeypatch.setattr(autopilot, "active_queue", lambda: None)
    monkeypatch.setattr(autopilot, "_passes", lambda v, stop_on: (True, None))
    for name in ("redraw_pause_reason", "attention_reason"):
        monkeypatch.setattr(autopilot, name, lambda v, stop_on: None)
    autopilot._set(m.aid, status="running", until_stage="rig", stop_on="block")
    asyncio.run(autopilot._run(m.aid))
    with session_factory()() as db:
        kept = pipeline.selected(db, m.aid, "rig")
        state = autopilot.get_state(db.get(Asset, m.aid))
    assert kept is not None and (kept.id != old if ending == "done" else kept.id == old)
    assert "made again" in state["note"] and "history" in state["note"]


@pytest.mark.parametrize("same_mesh, want", [(True, [0.3, 1.0, -0.5]), (False, [0.5, 1.0, 0.3])])
def test_a_front_chosen_anew_turns_the_points_only_on_the_same_3d_model(settings, same_mesh, want):
    from vgac import declared_parts
    from vgac.jobs import JobContext
    from vgac.stages import base, rig

    def glb(taller: float) -> bytes:
        return _box((1.0, 2.0 + taller, 1.0)).export(file_type="glb")

    m = Made(settings)
    mesh = m.version("mesh")
    first = m.version("prep", mesh, files={"glb": glb(0.0)}, metrics={"face_yaw_applied": 0}, selected=False)
    old = m.version("rig", first, files={"parts": json.dumps({"parts": [{"name": "sign", "kind": "sway", "location": [0.5, 1.0, 0.3]}]}).encode()})
    m.set_aside(old)
    other = mesh if same_mesh else m.version("mesh")
    prep = m.version("prep", other, files={"glb": glb(0.0) if same_mesh else glb(0.002)}, metrics={"face_yaw_applied": 90})
    new = m.version("rig", prep, status="running", selected=False)
    with session_factory()() as db:
        ctx = JobContext(job_id="j", instance="host", payload={}, settings=settings, clients={}, _progress_cb=lambda f, msg: None)
        sc = base.StageContext(ctx, db, db.get(Version, new))
        rig.carry_points(sc)
        got = declared_parts.read_placed(rig.stiff_parts_path(sc))[0]["location"]
    assert got == pytest.approx(want, abs=3e-3)


def test_try_again_takes_the_points_of_the_version_repeated_and_never_a_rejected_ones(settings):
    from vgac.jobs import JobContext
    from vgac.stages import base, rig

    m = Made(settings)
    prep = m.version("prep")
    first = m.version("rig", prep, files={"parts": b'{"parts": []}'}, selected=False)
    plain = m.version("rig", prep, selected=False)
    thrown = m.version("rig", prep, files={"parts": b'{"parts": []}'})
    with session_factory()() as db:
        main.reject_version(thrown, db)

    def owner(params: dict) -> str | None:
        new = m.version("rig", prep, params, status="running", selected=False)
        with session_factory()() as db:
            ctx = JobContext(job_id="j", instance="host", payload={}, settings=settings, clients={}, _progress_cb=lambda f, msg: None)
            found = rig.parts_owner(base.StageContext(ctx, db, db.get(Version, new)))
            return None if found is None else found.id

    assert owner({}) == first and owner({"again_of": first}) == first and owner({"again_of": plain}) is None


@pytest.mark.parametrize("model", [b"not a model", None])
def test_points_that_cannot_be_carried_do_not_fail_the_step_and_stay_on_the_old_version(settings, model):
    from vgac import declared_parts
    from vgac.jobs import JobContext
    from vgac.stages import base, rig

    m = Made(settings)
    first = m.version("prep", files={"glb": _box((1.0, 1.0, 1.0)).export(file_type="glb")}, selected=False)
    rows = [{"name": "tail", "kind": "sway", "location": [0.5, 0.5, 0.5]}]
    old = m.version("rig", first, files={"parts": json.dumps({"parts": rows}).encode()})
    m.set_aside(old)
    # unreadable, or a model with no surface
    empty = b'{"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": []}]}'
    prep = m.version("prep", files={"glb": model or empty})

    def run(params: dict | None = None):
        new = m.version("rig", prep, params or {}, status="running", selected=False)
        with session_factory()() as db:
            ctx = JobContext(job_id="j", instance="host", payload={}, settings=settings, clients={}, _progress_cb=lambda f, msg: None)
            sc = base.StageContext(ctx, db, db.get(Version, new))
            rig.carry_points(sc)
            rig.record_stiff_points(sc)
            owner = rig.parts_owner(sc)
            return new, declared_parts.read_placed(rig.stiff_parts_path(sc)), sc.version.metrics, owner and owner.id

    new, got, metrics, _ = run()
    assert got == [] and "could not be carried" in metrics["points_note"] and "again" in metrics["points_note"]
    m.set_aside(new)
    assert run()[3] == old  # the next rebuild still finds the points where they were placed


# --- placed points on a rigged character: carried between the rig surfaces ------------------------------------------------


def _figure(flat_hand: bool, k: float = 1.0):
    """A body with a flat hand sticking out. A clean-up holds the hand flat; a rig that turned it holds it upright."""
    import trimesh

    body = trimesh.creation.box(extents=(0.4, 1.0, 0.2))
    body.apply_translation((0, 0.5, 0))
    hand = trimesh.creation.box(extents=(0.4, 0.04, 0.1) if flat_hand else (0.4, 0.1, 0.04))
    hand.apply_translation((0.4, 0.8, 0))
    mesh = trimesh.util.concatenate([body, hand])
    mesh.apply_scale(k)
    return mesh.export(file_type="glb")


TURNED = {"palm_down": {"Left": {"path": "turned"}, "Right": {"path": "turned"}}}
ON_HAND = [0.5, 0.85, 0.0]  # the top edge of the upright hand: 3 cm above the flat one


def _remade(settings, new_metrics=TURNED, old_rig="turned", new_rig=None, new_k=1.4, kind="stiff"):
    """A point placed on a rig's turned hand, then the character made bigger. Returns (the points the clean-up carry
    gives, the points after the rig carry, the recorded settings, whether the parts file stayed byte for byte)."""
    from vgac import declared_parts, redo
    from vgac.jobs import JobContext
    from vgac.stages import base, rig

    m = Made(settings)
    row = {"name": "pack", "kind": kind, "locations": [ON_HAND]} if kind == "stiff" else {"name": "tie", "kind": kind, "location": ON_HAND}
    stored = json.dumps({"parts": [row]}).encode()
    first = m.version("prep", files={"glb": _figure(True)}, selected=False)
    files = {"parts": stored}
    if old_rig:
        files["glb"] = _figure(False) if old_rig == "turned" else _figure(False, 1.2)
    old = m.version("rig", first, files=files, metrics=TURNED)
    m.set_aside(old)
    prep = m.version("prep", files={"glb": _figure(True, new_k)})
    new = m.version("rig", prep, status="running", selected=False)
    with session_factory()() as db:
        ctx = JobContext(job_id="j", instance="host", payload={}, settings=settings, clients={}, _progress_cb=lambda f, msg: None)
        sc = base.StageContext(ctx, db, db.get(Version, new))

        def read():
            r = declared_parts.read_placed(rig.stiff_parts_path(sc))[0]
            return r["locations"][0] if r.get("locations") else r["location"]

        rig.carry_points(sc)
        rig.record_stiff_points(sc)
        before, bytes_before = read(), Path(rig.stiff_parts_path(sc)).read_bytes()
        sc.set_metrics(**new_metrics)
        rig_glb = sc.dir / "rig.glb"
        rig_glb.write_bytes(_figure(False, new_k) if new_rig is None else new_rig)
        rig.carry_points_to_rig(sc, rig_glb)
        same = Path(rig.stiff_parts_path(sc)).read_bytes() == bytes_before
        return before, read(), redo.used(sc.version), same, stored


def test_a_point_on_a_turned_hand_stays_there_when_the_character_changes_size(settings):
    from vgac.stages import rig

    before, after, params, same, _ = _remade(settings)
    truth = [v * 1.4 for v in ON_HAND]
    assert before == pytest.approx([0.7, 1.148, 0.0], abs=2e-3)  # set down on the flat hand of the clean-up
    assert after == pytest.approx(truth, abs=5e-3) and not same
    # the version records the points the passes use, so a rig recorded with the others is not taken for it
    assert params[rig.STIFF_PARAM] == [{"name": "pack", "locations": [[round(v, 4) for v in after]]}]
    assert rig.reuse_differences(params, {**params, rig.STIFF_PARAM: [{"name": "pack", "locations": [before]}]}) == [rig.STIFF_PARAM]


@pytest.mark.parametrize("case", [
    {"new_metrics": {}},  # the new rig left the hands as they were
    {"new_metrics": {**TURNED, "separation": {"changed": True}}},  # one has a separated arm, the other not
    {"old_rig": None},  # no earlier rig model
    {"old_rig": "other frame"},  # the earlier rig stands at another size than its clean-up
    {"new_rig": b"not a model"},
])
def test_the_clean_up_carry_stands_where_the_rigs_cannot_be_compared(settings, case):
    before, after, params, same, _ = _remade(settings, **case)
    assert same and after == before


def test_an_unchanged_shape_copies_the_points_and_nothing_carries_them_again(settings):
    before, after, params, same, stored = _remade(settings, new_k=1.0)
    assert same and after == before == ON_HAND


def test_a_hanging_point_may_be_set_on_further_surface_without_stretching_the_rest():
    from vgac.stages import rig

    old, new = _box((1.0, 1.0, 1.0)), _box((1.0, 1.0, 1.0))
    above = _box((0.2, 0.2, 0.2))
    above.apply_translation((0, 1.0, 0))  # stands on top, as hair does
    rows = [{"name": "tie", "kind": "sway", "location": [0.0, 1.2, 0.0]}, {"name": "tail", "kind": "sway", "location": [0.5, 0.5, 0.3]}]
    moved, _, _ = rig.carry_to(rows, old, new, 0, also=above.triangles)
    assert moved[0]["location"] == pytest.approx([0.0, 1.2, 0.0], abs=1e-3)
    assert moved[1]["location"] == pytest.approx([0.5, 0.5, 0.3], abs=1e-3)


def test_a_point_on_library_hair_is_set_on_the_new_hair_not_on_the_head(settings):
    import io

    import numpy as np

    from vgac import declared_parts
    from vgac.jobs import JobContext
    from vgac.stages import base, rig

    hair = _box((0.2, 0.2, 0.2))  # from 1.34 to 1.54 once moved: it covers the head of the bigger body
    hair.apply_translation((0, 1.34, 0))
    stored = io.BytesIO()
    np.savez(stored, verts=np.asarray(hair.vertices, dtype=np.float32), tris=np.asarray(hair.faces))
    m = Made(settings)
    first = m.version("prep", files={"glb": _figure(True)}, selected=False)
    rows = [{"name": "tie", "kind": "sway", "location": [0.0, 1.1, 0.0]}]  # 10 cm above the old body, on its hair
    old = m.version("rig", first, files={"glb": _figure(True), "parts": json.dumps({"parts": rows}).encode()})
    m.set_aside(old)
    prep = m.version("prep", files={"glb": _figure(True, 1.4), "hair_mesh": stored.getvalue()}, metrics={"hair_library": {"attached": True}})
    new = m.version("rig", prep, status="running", selected=False)
    with session_factory()() as db:
        ctx = JobContext(job_id="j", instance="host", payload={}, settings=settings, clients={}, _progress_cb=lambda f, msg: None)
        sc = base.StageContext(ctx, db, db.get(Version, new))
        rig.carry_points(sc)
        assert declared_parts.read_placed(rig.stiff_parts_path(sc))[0]["location"] == pytest.approx([0.0, 1.4, 0.0], abs=1e-3)
        rig_glb = sc.dir / "rig.glb"
        rig_glb.write_bytes(_figure(True, 1.4))
        rig.carry_points_to_rig(sc, rig_glb)
        assert declared_parts.read_placed(rig.stiff_parts_path(sc))[0]["location"] == pytest.approx([0.0, 1.54, 0.0], abs=1e-3)  # the top of the hair, where it was


@pytest.mark.parametrize("category, engine, reached", [
    ("humanoid", "skintoken_mixamo", True),  # the one case that carries between rig surfaces
    ("quadruped", "skintoken", False),
    ("prop_rigid", "none", False),
])
def test_only_a_humanoid_rig_carries_points_between_rig_surfaces(tmp_path, monkeypatch, category, engine, reached):
    """The rig step run through with its card and Blender work stood in for, and a second carry waiting."""
    import asyncio
    from types import SimpleNamespace

    from vgac.stages import rig

    async def nothing(*a, **k):
        return None

    async def no(*a, **k):
        return False

    for name in ("_joins", "_leg_skin", "_limb_joins", "_separate_joined", "_fingers", "_finger_rigid", "_palm_down", "_hand_skin",
                 "_sleeve_skin", "_stretch_skin", "_eye_skin", "_worn_region", "_cut_pictures", "_inspect", "fit_hitboxes",
                 "_animate", "_skin_stretch", "judge", "_skip"):
        monkeypatch.setattr(rig, name, nothing)
    for name in ("retexture", "carry"):
        monkeypatch.setattr(rig, name, no)
    for name in ("guard_budget", "record_stiff_points", "link_textures"):
        monkeypatch.setattr(rig, name, lambda *a, **k: None)
    monkeypatch.setattr(rig, "library_hair", lambda sc: None)
    monkeypatch.setattr(rig, "_locate_output", lambda *a: tmp_path / "out.glb")
    monkeypatch.setattr(rig, "glb_joint_count", lambda p: 5)
    monkeypatch.setattr(rig, "_missing_parts", lambda *a: _done(0))
    monkeypatch.setattr(rig.ComfyClient, "texts_of", staticmethod(lambda entry, key: ["1"]))

    async def _done(value):
        return value

    def copy_in(src, name):
        (tmp_path / name).write_bytes(b"glb")
        return tmp_path / name

    waiting = ("owner", "before", 0.0)
    carried: list[Path] = []
    monkeypatch.setattr(rig, "carry_points", lambda sc: setattr(sc, "points_plan", waiting))
    monkeypatch.setattr(rig, "carry_points_to_rig", lambda sc, glb: carried.append(glb))
    sc = SimpleNamespace(
        asset=SimpleNamespace(category=category), category={"rig_engine": engine}, platform="pc_mid", dir=tmp_path,
        settings=SimpleNamespace(blender_timeout_seconds=1), version=SimpleNamespace(id="v" * 36, metrics={}, params={}),
        lineage_file=lambda *a, **k: tmp_path / "in.glb", stage_input=lambda *a: _done("in.glb"), prefix=lambda n: n,
        comfy=lambda *a, **k: _done({}), blender=nothing, copy_in=copy_in, use_model=lambda *a: None,
        set_params=lambda **k: None, set_metrics=lambda **k: None, register=lambda *a: None, progress=lambda *a: None,
        file=lambda key: None, iter_lineage=lambda **k: iter(()))
    asyncio.run(rig._rig(sc, {}))
    assert sc.points_plan == waiting and bool(carried) == reached
