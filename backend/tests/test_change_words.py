"""A change in words either reaches something the step reads or is refused before a version is made
(vgac/change_words.py)."""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from vgac import change_words, reference

from test_api import _project_asset, client, fake_execute, wait_job  # noqa: F401  (fixtures)


def parent(stage, **used):
    return NS(stage=stage, params=used, resolved=None)


@pytest.mark.parametrize("stage", ["prep", "rig", "export"])
def test_steps_that_never_read_words_refuse(stage):
    why = change_words.refusal(stage, reference.category("humanoid"), parent(stage), {})
    assert why and why.startswith("Nothing was started")


@pytest.mark.parametrize("stage", ["concept", "turnaround"])
def test_picture_steps_read_words(stage):
    assert change_words.refusal(stage, reference.category("humanoid"), parent(stage), {}) is None


def test_four_view_build_refuses_and_one_picture_build_reads():
    cat = reference.category("humanoid")
    assert change_words.refusal("mesh", cat, parent("mesh", builder="pixal3d"), {})
    assert change_words.refusal("mesh", cat, parent("mesh"), {})  # the category's builder is the four-view one
    assert change_words.refusal("mesh", cat, parent("mesh", builder="trellis2"), {}) is None
    assert change_words.refusal("mesh", cat, parent("mesh", builder="pixal3d"), {"builder": "trellis2"}) is None
    assert change_words.refusal("mesh", cat, parent("mesh", builder="trellis2"), {"edit_picture": False})
    assert change_words.refusal("mesh", cat, parent("mesh", engine="hy3d", builder="trellis2"), {})
    assert change_words.refusal("mesh", reference.category("prop_rigid"), parent("mesh"), {}) is None


def test_material_reads_words_on_its_picture_only():
    cat = reference.category("material")
    assert change_words.refusal("concept", cat, parent("concept"), {}) is None
    assert change_words.refusal("prep", cat, parent("prep"), {})


def _built(client):  # noqa: F811
    p, a = _project_asset(client)
    for stage in ("concept", "turnaround", "mesh", "prep", "rig", "export"):
        out = client.post(f"/api/assets/{a['id']}/stages/{stage}/run", json={}).json()
        out = out[0] if isinstance(out, list) else out
        assert wait_job(client, out["job"]["id"])["status"] == "done"
    return a


def _versions(client, aid):
    return {s: len(v) for s, v in client.get(f"/api/assets/{aid}").json()["stages"].items()}


def test_a_refine_that_would_change_nothing_makes_no_version_and_no_job(client, fake_execute):  # noqa: F811
    a = _built(client)
    kept = client.get(f"/api/assets/{a['id']}").json()["selected"]
    before, jobs = _versions(client, a["id"]), len(fake_execute)
    for stage in ("mesh", "prep", "rig", "export"):
        r = client.post(f"/api/versions/{kept[stage]}/refine", json={"instruction": "smoother bending at the left elbow"})
        assert r.status_code == 409 and r.json()["detail"].startswith("Nothing was started"), (stage, r.text)
        r = client.post(f"/api/versions/{kept[stage]}/refine", json={"instruction": "x", "params": {"seed": 3}})
        assert r.status_code in (400, 409), (stage, r.text)
    assert _versions(client, a["id"]) == before and len(fake_execute) == jobs


def test_a_wordy_redo_fix_is_refused_where_no_words_are_read(client, fake_execute):  # noqa: F811
    a = _built(client)
    r = client.post(f"/api/assets/{a['id']}/autopilot", json={"from_stage": "rig", "fix": {"stage": "rig", "op": "refine", "instruction": "x"}})
    assert r.status_code == 400 and "Nothing was started" in r.text
