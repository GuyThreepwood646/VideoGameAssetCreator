"""An item set aside from a character starts like any other solid object (Make it move off) and sits in the character's
folder."""
from __future__ import annotations

from vgac import reference

from test_api import client, fake_execute  # noqa: F401  (fixtures)


def test_an_item_takes_the_solid_object_default_and_the_characters_folder(client):  # noqa: F811
    p = client.post("/api/projects", json={"name": "P"}).json()
    folder = client.post(f"/api/projects/{p['id']}/folders", json={"name": "Guards"}).json()
    a = client.post(f"/api/projects/{p['id']}/assets", json={"name": "guard", "category": "humanoid", "style_preset": "painted",
                                                           "prompt": "a guard holding a sword", "folder_id": folder["id"]}).json()
    items = [x for x in client.get(f"/api/projects/{p['id']}/assets").json() if x["id"] != a["id"]]
    assert items, "the sword was not set aside"
    default = reference.category("prop_rigid")["moves_by_default"]
    assert default is False
    for item in items:
        assert item["make_it_move"] is default and item["folder_id"] == folder["id"]
    assert client.get(f"/api/assets/{a['id']}").json()["make_it_move"] is True  # the character is unchanged
