"""Files on this PC for the phone's upload boxes (vgac/pc_files.py): only inside the roots, only the kinds the app takes."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vgac import pc_files


@pytest.fixture
def client(tmp_path, monkeypatch):
    root = tmp_path / "Desktop"
    (root / "refs").mkdir(parents=True)
    (root / "knight.png").write_bytes(b"\x89PNG fake")
    (root / "notes.txt").write_text("not a kind the app takes")
    (root / ".hidden.png").write_bytes(b"x")
    (root / "refs" / "hero.glb").write_bytes(b"glTF")
    (tmp_path / "secret.png").write_bytes(b"outside")
    monkeypatch.setattr(pc_files, "roots_override", [("Desktop", root)])
    app = FastAPI()
    app.include_router(pc_files.router)
    return TestClient(app), root, tmp_path


def test_lists_only_wanted_kinds_and_folders(client):
    c, root, _ = client
    assert c.get("/api/pc-files").json()["roots"] == [{"name": "Desktop", "path": str(root)}]
    body = c.get("/api/pc-files", params={"path": str(root), "kinds": ".png,.jpg"}).json()
    assert [f["name"] for f in body["files"]] == ["knight.png"]
    assert [f["name"] for f in body["folders"]] == ["refs"]
    assert body["parent"] is None
    sub = c.get("/api/pc-files", params={"path": str(root / "refs"), "kinds": ".png"}).json()
    assert sub["files"] == [] and sub["parent"] == str(root)


def test_reads_a_file_inside_but_nothing_outside(client):
    c, root, tmp = client
    r = c.get("/api/pc-files/file", params={"path": str(root / "knight.png")})
    assert r.status_code == 200 and r.content == b"\x89PNG fake" and r.headers["content-type"] == "image/png"
    assert c.get("/api/pc-files/file", params={"path": str(tmp / "secret.png")}).status_code == 404
    assert c.get("/api/pc-files/file", params={"path": str(root / ".." / "secret.png")}).status_code == 404
    assert c.get("/api/pc-files/file", params={"path": str(root / "notes.txt")}).status_code == 404
    assert c.get("/api/pc-files", params={"path": str(tmp)}).status_code == 404
