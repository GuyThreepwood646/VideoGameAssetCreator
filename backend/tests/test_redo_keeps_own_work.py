""""This step and every step after it" keeps what the person brought: a picture they uploaded (also an edit of it, or one
combined from their feature photos) is not painted over from the description, and a 3D model they brought is not
rebuilt. The run starts at the next step instead. A painted picture is still painted again."""
from __future__ import annotations

import pytest

from vgac.db import Version, session_factory

from test_api import _project_asset, client, fake_execute, wait_job  # noqa: F401  (fixtures)
from test_autopilot_step_settings import _start, _wait_autopilot


def _stages(client, aid: str) -> dict:  # noqa: F811
    return client.get(f"/api/assets/{aid}").json()["stages"]


def _built(client) -> str:  # noqa: F811
    """A finished solid object: every step but Make it move."""
    _, a = _project_asset(client, category="prop_rigid")
    assert _start(client, a["id"], {}).status_code == 200
    assert _wait_autopilot(client, a["id"])["status"] == "done"
    return a["id"]


def _mark(client, aid: str, stage: str, **params) -> str:  # noqa: F811
    """Mark the kept version of a stage as the app marks what a person brought."""
    vid = next(v["id"] for v in _stages(client, aid)[stage] if v["selected"])
    with session_factory()() as db:
        v = db.get(Version, vid)
        v.params = {**v.params, **params}
        db.commit()
    return vid


def _redo(client, aid: str, from_stage: str, fake_execute) -> list[str]:  # noqa: F811
    """Redo from a step, and the kinds of the jobs that redo ran."""
    before = len(fake_execute)
    assert _start(client, aid, {"from_stage": from_stage}).status_code == 200
    assert _wait_autopilot(client, aid)["status"] == "done"
    return [c["kind"].split(".")[0] for c in fake_execute[before:]]


def _kept(client, aid: str, stage: str) -> str:  # noqa: F811
    return next(v["id"] for v in _stages(client, aid)[stage] if v["selected"])


@pytest.mark.parametrize("source", ["upload", "upload_edit", "compose", "compose_edit"])
def test_the_persons_own_picture_is_kept_and_the_redo_starts_at_step_2(client, fake_execute, source):  # noqa: F811
    aid = _built(client)
    own = _mark(client, aid, "concept", source=source)
    views = _kept(client, aid, "turnaround")
    pictures = len(_stages(client, aid)["concept"])
    ran = _redo(client, aid, "concept", fake_execute)
    assert "concept" not in ran and "turnaround" in ran
    assert _kept(client, aid, "concept") == own and len(_stages(client, aid)["concept"]) == pictures  # none drawn
    assert _kept(client, aid, "turnaround") != views  # step 2 was made again


def test_a_painted_picture_is_painted_again(client, fake_execute):  # noqa: F811
    aid = _built(client)
    first = _kept(client, aid, "concept")
    ran = _redo(client, aid, "concept", fake_execute)
    assert ran.count("concept") == 1 and _kept(client, aid, "concept") != first


def test_a_painted_picture_made_bigger_is_painted_again(client, fake_execute):  # noqa: F811
    # "Upscale it" marks a painted picture as an edited upload; it was still painted.
    aid = _built(client)
    origin = _kept(client, aid, "concept")
    _redo(client, aid, "concept", fake_execute)  # a second painted picture, now the kept one
    _mark(client, aid, "concept", source="upload_edit", upscaled_from=origin)
    assert "concept" in _redo(client, aid, "concept", fake_execute)


@pytest.mark.parametrize("from_stage", ["concept", "turnaround", "mesh"])
def test_a_model_the_person_brought_is_kept(client, fake_execute, from_stage):  # noqa: F811
    aid = _built(client)
    _mark(client, aid, "concept", source="from_model")
    _mark(client, aid, "turnaround", source="from_model")
    own = _mark(client, aid, "mesh", source="upload", engine="upload")
    cleanup = _kept(client, aid, "prep")
    ran = _redo(client, aid, from_stage, fake_execute)
    assert not {"concept", "turnaround", "mesh"} & set(ran) and "prep" in ran
    assert _kept(client, aid, "mesh") == own and _kept(client, aid, "prep") != cleanup


def test_redoing_a_later_step_of_an_upload_is_unchanged(client, fake_execute):  # noqa: F811
    aid = _built(client)
    _mark(client, aid, "concept", source="upload")
    mesh = _kept(client, aid, "mesh")
    assert "mesh" in _redo(client, aid, "mesh", fake_execute) and _kept(client, aid, "mesh") != mesh


def test_a_new_picture_and_model_made_step_by_step_end_the_keeping(client, fake_execute):  # noqa: F811
    # The way out the confirmation names: "Just this step" at steps 1, 2 and 3, keeping each result.
    aid = _built(client)
    _mark(client, aid, "concept", source="from_model")
    _mark(client, aid, "turnaround", source="from_model")
    own = _mark(client, aid, "mesh", source="upload", engine="upload")
    for stage in ("concept", "turnaround", "mesh"):
        made = client.post(f"/api/assets/{aid}/stages/{stage}/run", json={}).json()
        made = made[0] if isinstance(made, list) else made
        assert wait_job(client, made["job"]["id"])["status"] == "done", stage
        assert client.post(f"/api/versions/{made['version']['id']}/select").status_code == 200
    new = _kept(client, aid, "mesh")
    assert new != own and next(v for v in _stages(client, aid)["mesh"] if v["id"] == new)["params"].get("source") is None
    assert "concept" in _redo(client, aid, "concept", fake_execute)
