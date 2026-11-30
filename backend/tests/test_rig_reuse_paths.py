"""Every way step 5 reuses an earlier rig compares settings. Each is run on versions stored both ways: "old", where
`params` holds everything the run used, and "split", where `params` holds only what was chosen and `resolved` what the
step worked out. The reuse decision must be the same."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from vgac import redo
from vgac.stages import rig

# What a step 5 run records without anyone choosing it.
WORKED_OUT = {"template_label": "Mixamo", "leg_skin": True, "clips_source": "auto", "hitboxes": "detailed", "hitbox_fit": "normal",
              "template": "auto", "group_per_vertex": 4, "idle_source": "builtin"}
FORMS = ["old", "split"]


def version(vid: str, form: str, worked: dict[str, Any] | None = None, chosen: dict[str, Any] | None = None, **more: Any) -> Any:
    worked, chosen = dict(WORKED_OUT if worked is None else worked), dict(chosen or {})
    params = {**worked, **chosen} if form == "old" else chosen
    resolved = None if form == "old" else {**worked, **chosen}
    base = dict(id=vid, stage="rig", parent_version_id=None, status="done", selected=False, files={}, metrics={})
    return SimpleNamespace(**{**base, **more}, params=params, resolved=resolved)


@pytest.fixture(autouse=True)
def files_are_paths(monkeypatch):
    monkeypatch.setattr(rig.library, "version_file",
                        lambda v, key, settings=None: Path(v.files[key]) if key in v.files and Path(v.files[key]).is_file() else None)


def with_glb(v: Any, tmp_path: Path) -> Any:
    p = tmp_path / f"{v.id}.glb"
    p.write_bytes(b"glb")
    v.files["glb"] = str(p)
    return v


class Sc:
    def __init__(self, parent: Any, new: Any) -> None:
        self.parent, self.version = parent, new
        self.settings = None
        self.asset = SimpleNamespace(id="a", category="humanoid")
        self.category = {"clips": ["idle", "walk"], "motion": "legs"}


def watch(monkeypatch) -> list[str]:
    took: list[str] = []

    async def refit(sc, parent, merged):
        took.append("refit")
        return True

    async def reuse(sc, parent, merged, parts):
        took.append("reuse:" + "+".join(sorted(parts)))
        return True

    async def full(sc, merged):
        took.append("rig again")

    monkeypatch.setattr(rig, "refit", refit)
    monkeypatch.setattr(rig, "reuse", reuse)
    monkeypatch.setattr(rig, "_rig", full)
    return took


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("change, path", [
    ({"hitbox_fit": "loose"}, "refit"),
    ({"hitbox_fit": "loose", "template": "auto"}, "refit"),   # sent again but unchanged
    ({"arm_pose": "open"}, "reuse:moves"),
    ({"idle_source": "builtin"}, "rig again"),                # the same as it has: an empty change rigs again
    ({"group_per_vertex": 3}, "rig again"),
])
def test_an_adjust_takes_the_same_path(monkeypatch, form, change, path):
    took = watch(monkeypatch)
    sc = Sc(version("parent", form), version("new", form, worked={}, chosen=change, status="running"))
    asyncio.run(rig.adjust(sc, dict(change)))
    assert took == [path]


@pytest.mark.parametrize("form", FORMS)
def test_a_donor_rig_is_found_by_its_template(tmp_path, form):
    donor = with_glb(version("donor", form, metrics={"body_glb_hash": "h", "weights_fix": rig.WEIGHTS_FIX}), tmp_path)
    sc = Sc(None, version("new", form, status="running"))
    sc.db = SimpleNamespace(scalars=lambda stmt: SimpleNamespace(all=lambda: [donor]))
    assert rig.find_donor(sc, "Mixamo", 4, "h") is donor
    assert rig.find_donor(sc, "Other", 4, "h") is None


@pytest.mark.parametrize("form", FORMS)
def test_a_donor_with_the_same_moves_is_used_as_it_is(form):
    donor = version("donor", form, chosen={"move_size": "big"})
    params = {**redo.used(version("new", form, chosen={"move_size": "big"}, status="running"))}
    assert rig._same_moves({"clips": ["idle"], "motion": "legs"}, params, redo.used(donor))
    assert not rig._same_moves({"clips": ["idle"], "motion": "legs"}, {**params, "move_size": "small"}, redo.used(donor))


@pytest.mark.parametrize("form", FORMS)
def test_a_painted_rig_donor_matches_on_what_both_ran_with(form):
    mine, theirs = version("new", form), version("donor", form)
    assert rig.reuse_differences(redo.used(mine), redo.used(theirs)) == []
    changed = version("other", form, chosen={"leg_skin": False})
    assert rig.reuse_differences(redo.used(mine), redo.used(changed)) == ["leg_skin"]


@pytest.mark.parametrize("form", FORMS)
def test_a_carried_rig_is_accepted_and_refused_the_same_way(monkeypatch, tmp_path, form):
    from vgac import paintsave

    shaped = version("shaped", form, worked={}, stage="prep", metrics={"shaped": True, "shape_log": {"rig_version": "donor"}})
    carried = tmp_path / "shape_rig.glb"
    carried.write_bytes(b"glb")
    shaped.files[rig.CARRY_FILE] = str(carried)
    donor = with_glb(version("donor", form), tmp_path)
    monkeypatch.setattr(paintsave, "geometry_root", lambda db, v: shaped)
    monkeypatch.setattr(paintsave, "is_shaped", lambda v: True)
    monkeypatch.setattr(rig, "library_hair", lambda sc: None)
    sc = Sc(shaped, version("new", form, status="running"))
    sc.db = SimpleNamespace(get=lambda cls, vid: donor)
    sc.iter_lineage = lambda include_self=False: iter([shaped])
    sc.set_metrics = lambda **v: None
    assert rig.carry_donor(sc, "Mixamo", 4, {})[0] is donor
    assert "template" in rig.carry_donor(sc, "Other", 4, {})[3]
    sc.version = version("new", form, chosen={"leg_skin": False}, status="running")
    assert "settings were changed" in rig.carry_donor(sc, "Mixamo", 4, {})[3]
