"""Project folders (PL-195): one level deep, optional, made, renamed and deleted by the person; an asset goes in or
out of a folder, and deleting a folder keeps its assets."""

from __future__ import annotations

from fastapi.testclient import TestClient

from test_api import client, fake_execute  # noqa: F401  (fixtures: API client with the job execution faked)


def _project(c: TestClient) -> str:
    return c.post("/api/projects", json={"name": "Folders", "style_lock": {"prompt_block": "painted", "model": "zturbo"}}).json()["id"]


def _asset(c: TestClient, pid: str, name: str, **extra) -> dict:
    r = c.post(f"/api/projects/{pid}/assets", json={"name": name, "category": "prop_articulated", "style_preset": "painted", "prompt": f"a {name}", **extra})
    assert r.status_code == 201, r.text
    return r.json()


def test_folder_crud_and_names(client):
    pid = _project(client)
    assert client.get(f"/api/projects/{pid}/folders").json() == []
    r = client.post(f"/api/projects/{pid}/folders", json={"name": "  Weapons  "})
    assert r.status_code == 201 and r.json()["name"] == "Weapons" and r.json()["asset_count"] == 0
    fid = r.json()["id"]
    assert client.post(f"/api/projects/{pid}/folders", json={"name": "weapons"}).status_code == 409
    assert client.post(f"/api/projects/{pid}/folders", json={"name": "   "}).status_code in (400, 422)
    assert client.post(f"/api/projects/{pid}/folders", json={"name": "x" * 61}).status_code == 422
    other = _project(client)
    assert client.post(f"/api/projects/{other}/folders", json={"name": "Weapons"}).status_code == 201  # names are per project
    r = client.put(f"/api/folders/{fid}", json={"name": "Blades"})
    assert r.status_code == 200 and r.json()["name"] == "Blades"
    assert client.put(f"/api/folders/{fid}", json={"name": "BLADES"}).status_code == 200  # its own name is not a clash
    assert client.put("/api/folders/nope", json={"name": "x"}).status_code == 404
    assert [f["name"] for f in client.get(f"/api/projects/{pid}/folders").json()] == ["BLADES"]


def test_asset_moves_in_and_out_and_delete_keeps_it(client):
    pid = _project(client)
    fid = client.post(f"/api/projects/{pid}/folders", json={"name": "Props"}).json()["id"]
    a = _asset(client, pid, "chest", folder_id=fid)
    assert a["folder_id"] == fid
    assert client.get(f"/api/projects/{pid}/folders").json()[0]["asset_count"] == 1
    b = _asset(client, pid, "barrel")
    assert b["folder_id"] is None
    r = client.put(f"/api/assets/{b['id']}", json={"folder_id": fid})
    assert r.json()["folder_id"] == fid
    r = client.put(f"/api/assets/{b['id']}", json={"show_on_project": True})  # leaving folder_id out keeps it
    assert r.json()["folder_id"] == fid
    assert client.put(f"/api/assets/{b['id']}", json={"folder_id": None}).json()["folder_id"] is None
    assert client.put(f"/api/assets/{b['id']}", json={"folder_id": "missing"}).status_code == 404
    assert _asset(client, pid, "crate", folder_id=None)["folder_id"] is None
    assert client.post(f"/api/projects/{pid}/assets", json={"name": "x", "category": "prop_articulated", "style_preset": "painted", "folder_id": "missing"}).status_code == 404
    assert client.delete(f"/api/folders/{fid}").json()["ok"] is True
    listed = {x["name"]: x for x in client.get(f"/api/projects/{pid}/assets").json()}
    assert set(listed) == {"chest", "barrel", "crate"} and all(x["folder_id"] is None for x in listed.values())


def test_folder_of_another_project_is_refused(client):
    pid = _project(client)
    other = _project(client)
    fid = client.post(f"/api/projects/{other}/folders", json={"name": "Elsewhere"}).json()["id"]
    a = _asset(client, pid, "lamp")
    assert client.put(f"/api/assets/{a['id']}", json={"folder_id": fid}).status_code == 404


def test_variants_follow_their_base_folder(client):
    pid = _project(client)
    fid = client.post(f"/api/projects/{pid}/folders", json={"name": "Heroes"}).json()["id"]
    base = _asset(client, pid, "knight")
    assert client.put(f"/api/assets/{base['id']}", json={"folder_id": fid}).status_code == 200
    # A variant is an asset whose base_asset_id is the base; moving the base moves its variants with it.
    from vgac.db import Asset, session_factory
    variant = _asset(client, pid, "knight red")
    with session_factory()() as db:
        db.get(Asset, variant["id"]).base_asset_id = base["id"]
        db.commit()
    client.put(f"/api/assets/{base['id']}", json={"folder_id": None})
    assert client.get(f"/api/assets/{variant['id']}").json()["folder_id"] is None
    client.put(f"/api/assets/{base['id']}", json={"folder_id": fid})
    assert client.get(f"/api/assets/{variant['id']}").json()["folder_id"] == fid


def test_delete_project_removes_its_folders(client):
    pid = _project(client)
    client.post(f"/api/projects/{pid}/folders", json={"name": "Gone"})
    assert client.delete(f"/api/projects/{pid}").status_code == 200
    assert client.get(f"/api/projects/{pid}/folders").status_code == 404
