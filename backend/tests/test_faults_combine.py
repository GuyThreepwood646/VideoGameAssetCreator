"""Combined pictures: their record of time, the settings they keep, and Fine-tune of an edit of one (no new picture is
drawn; other words are refused). The queue and the stage code run; graphics-card calls are the stand-ins of
test_own_images_api.py."""

from __future__ import annotations

from vgac import compose

from test_compose import _features
from test_own_images_api import _asset, _project, client, engine, wait_job  # noqa: F401  (fixtures)



def _combined(client):  # noqa: F811
    p = _project(client)
    a = _asset(client, p["id"], prompt="a tall ranger", features=_features())
    started = a["compose"]
    assert wait_job(client, started["job"]["id"])["status"] == "done"
    return client.get(f"/api/versions/{started['version']['id']}").json()


def test_a_combine_is_timed_and_names_no_model_in_its_settings(client, engine):  # noqa: F811
    v = _combined(client)
    assert "total" in v["metrics"]["timing"]
    assert "model" not in v["params"]


def test_a_fine_tune_of_an_edited_combine_keeps_its_picture(client, engine):  # noqa: F811
    v = _combined(client)
    ed = client.post(f"/api/versions/{v['id']}/refine", json={"instruction": "add a chain"})
    assert ed.status_code == 200, ed.text
    assert wait_job(client, ed.json()["job"]["id"])["status"] == "done"
    edited = client.get(f"/api/versions/{ed.json()['version']['id']}").json()
    assert edited["params"]["source"] == "compose_edit"
    drawn_before = len(engine["comfy"])
    adj = client.post(f"/api/versions/{edited['id']}/adjust", json={"params": {"seed": 4}})
    assert adj.status_code == 200, adj.text
    assert wait_job(client, adj.json()["job"]["id"])["status"] == "done"
    fine = client.get(f"/api/versions/{adj.json()['version']['id']}").json()
    assert fine["status"] == "done" and fine["params"]["source"] == "compose_edit" and "image" in fine["files"]
    assert len(engine["comfy"]) == drawn_before  # nothing was drawn: the picture was copied and cut out again
    # Other words would paint over the person's pictures, on an edit and on a combine alike.
    for vid in (edited["id"], v["id"]):
        r = client.post(f"/api/versions/{vid}/adjust", json={"params": {"prompt_override": "a red lantern"}})
        assert r.status_code == 409 and r.json()["detail"] == compose.YOUR_OWN
