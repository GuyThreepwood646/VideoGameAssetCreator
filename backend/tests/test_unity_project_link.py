"""The person's Unity project: its stored settings, the folder rules, "Export to Unity" and "Show in folder"."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from test_api import client, fake_execute, wait_job  # noqa: F401  (fixtures)
from test_unity_handoff import NAME, _setup
from vgac.stages import export

IMPORTER = Path(__file__).resolve().parents[2] / "unity-sandbox" / "Assets" / "Editor" / "VgacImport.cs"


def test_unity_folder_normalises_and_refuses():
    assert export.unity_folder("") == "VGAC"
    assert export.unity_folder("Assets/") == "VGAC"
    assert export.unity_folder("Assets\\Art\\My Models/") == "Art/My Models"
    for bad in ("../x", "Art/Editor", "Resources", "a/.hidden", "x<y", "end.", "n" * 90):
        with pytest.raises(ValueError):
            export.unity_folder(bad)


def test_unity_asset_root():
    assert export.unity_asset_root(None, "prop_rigid") == "Assets/VGAC"
    assert export.unity_asset_root({"folder": "Art", "by_type": True}, "prop_rigid") == "Assets/Art/Props"
    assert export.unity_asset_root({"by_type": True}, "humanoid") == "Assets/VGAC/Characters"
    assert export.unity_asset_root({"by_type": True}, "unknown") == "Assets/VGAC"


def test_unity_asset_root_by_project_folder():
    s = {"folder": "Art", "by_folder": True}
    assert export.unity_asset_root(s, "vehicle", "Farm tools") == "Assets/Art/Farm tools"
    assert export.unity_asset_root(s, "vehicle", None) == "Assets/Art"
    both = {**s, "by_type": True}
    assert export.unity_asset_root(both, "vehicle", "Farm") == "Assets/Art/Farm/Vehicles"
    assert export.unity_asset_root(both, "vehicle", None) == "Assets/Art/Vehicles"
    assert export.unity_asset_root({"folder": "Art"}, "vehicle", "Farm") == "Assets/Art"


def test_unity_subfolder_name_is_safe():
    assert export.unity_subfolder_name("a/b:c") == "a_b_c"
    assert export.unity_subfolder_name("..") == ""
    assert export.unity_subfolder_name("Editor") == "Editor_" and export.unity_subfolder_name("nul") == "nul_"


def test_project_folder_name_reaches_the_importer():
    from types import SimpleNamespace

    sc = SimpleNamespace(project=SimpleNamespace(unity_settings={"folder": "VGAC", "by_folder": True}),
                         asset=SimpleNamespace(category="prop_rigid", folder_id="f1"),
                         db=SimpleNamespace(get=lambda model, key: SimpleNamespace(name="Weapons") if key == "f1" else None))
    assert export._project_args(sc, {})["-vgacRoot"] == "Assets/VGAC/Weapons"
    sc.asset.folder_id = None
    assert export._project_args(sc, {}) == {}


def test_project_args_only_add_what_differs():
    from types import SimpleNamespace

    base = {"-vgacName": "X"}
    sc = SimpleNamespace(project=SimpleNamespace(unity_settings={"folder": "VGAC", "by_type": False, "preview_scene": True}),
                         asset=SimpleNamespace(category="vehicle"))
    assert export._project_args(sc, base) == base
    sc.project.unity_settings = {"folder": "Art", "by_type": True, "preview_scene": False}
    assert export._project_args(sc, base) == {**base, "-vgacRoot": "Assets/Art/Vehicles", "-vgacShowcase": "off"}


def test_importer_reads_the_new_arguments():
    cs = IMPORTER.read_text(encoding="utf-8")
    assert 'A("-vgacRoot")' in cs and 'A("-vgacShowcase")' in cs and "a.root + \"/\" + name" in cs


def test_project_unity_settings_api(client, tmp_path):
    p = client.post("/api/projects", json={"name": "U"}).json()
    assert p["unity_settings"] == {"folder": "VGAC", "by_type": False, "by_folder": False, "preview_scene": True, "import_format": "fbx"}
    r = client.put(f"/api/projects/{p['id']}", json={"unity_settings": {"folder": "Assets/Art", "by_type": True, "by_folder": True, "preview_scene": False}})
    assert r.json()["unity_settings"] == {"folder": "Art", "by_type": True, "by_folder": True, "preview_scene": False, "import_format": "fbx"}
    bad = client.put(f"/api/projects/{p['id']}", json={"unity_settings": {"folder": "Editor"}})
    assert bad.status_code == 400 and "Editor" in bad.json()["detail"]


def test_asset_folder_and_send_to_unity_refusals(client, monkeypatch):
    opened: list[Path] = []
    monkeypatch.setattr("vgac.user_addons._launch_explorer", lambda f: opened.append(f) or {"front": True})
    p = client.post("/api/projects", json={"name": "U"}).json()
    a = client.post(f"/api/projects/{p['id']}/assets", json={"name": "A", "prompt": "a box", "category": "prop_rigid", "style_preset": "painted"}).json()
    r = client.post(f"/api/assets/{a['id']}/open-folder")
    assert r.status_code == 200 and opened and opened[0].is_dir() and opened[0].name == a["id"]
    assert client.post("/api/assets/nope/open-folder").status_code == 404
    assert client.post("/api/versions/nope/send-to-unity").status_code == 404


def test_send_to_unity_hands_off_with_the_project_settings(tmp_path, monkeypatch):
    sc, proj, _ = _setup(tmp_path, True, monkeypatch)
    sc.project.unity_settings = {"folder": "Art", "by_type": True, "preview_scene": False}
    sc.version.params = {"export_name": NAME}
    sc.publish = lambda: None
    asyncio.run(export.send_to_unity(sc))
    req = json.loads((export.handoff_folder(proj, NAME) / "vgac_import.json").read_text(encoding="utf-8"))
    assert req["arguments"]["-vgacRoot"] == "Assets/Art/Props" and req["arguments"]["-vgacShowcase"] == "off"
    assert req["prefab"] == f"Assets/Art/Props/{NAME}/{NAME}.prefab"
    assert sc.metrics["unity_project_import"]["state"] == "sent"


def test_send_to_unity_batch_failure_is_an_error(tmp_path, monkeypatch):
    sc, _, _ = _setup(tmp_path, False, monkeypatch)
    sc.version.params = {"export_name": NAME}
    sc.publish = lambda: None

    async def unity(*a, **k):
        raise RuntimeError("licence")

    sc.unity = unity
    with pytest.raises(RuntimeError, match="licence"):
        asyncio.run(export.send_to_unity(sc))


def test_send_to_unity_queues_a_job_and_leaves_the_version_done(client, tmp_path, monkeypatch):
    from vgac import stages
    from vgac.db import Version, session_factory

    ran: list[str] = []

    async def execute(ctx, kind, payload):
        ran.append(kind)

    monkeypatch.setattr(stages, "execute", execute)
    proj = tmp_path / "Game"
    (proj / "Assets").mkdir(parents=True)
    (proj / "ProjectSettings").mkdir()
    p = client.post("/api/projects", json={"name": "U"}).json()
    a = client.post(f"/api/projects/{p['id']}/assets", json={"name": "A", "prompt": "a box", "category": "prop_rigid", "style_preset": "painted"}).json()
    fbx = tmp_path / "a.fbx"
    fbx.write_bytes(b"fbx")
    with session_factory()() as db:
        v = Version(asset_id=a["id"], stage="export", status="done", selected=True)
        db.add(v)
        db.commit()
        vid = v.id
    monkeypatch.setattr("vgac.main._version_files", lambda v: [("a.fbx", fbx)])
    r = client.post(f"/api/versions/{vid}/send-to-unity")
    assert r.status_code == 409 and "no Unity project" in r.json()["detail"]
    client.put(f"/api/projects/{p['id']}", json={"unity_project_path": str(proj)})
    r = client.post(f"/api/versions/{vid}/send-to-unity")
    assert r.status_code == 202 and r.json()["kind"] == "export.unity" and r.json()["version_id"] is None
    assert wait_job(client, r.json()["id"])["status"] == "done" and ran == ["export.unity"]
    assert client.get(f"/api/versions/{vid}").json()["status"] == "done"
