"""An asset keeps one export name for life, so a rename updates its copy in a Unity project instead of adding another.

The export step runs for real up to its tools: Blender, Unity and the renders are stubbed, and the Unity project is an
open one, so each Hand off writes its request under Assets/VGAC/<export name>/."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path

import pytest

from vgac import items, pipeline
from vgac.db import Asset, Project, session_factory, utcnow
from vgac.jobs import JobContext
from vgac.stages import export
from vgac.stages.base import StageContext

SANDBOX = Path(__file__).resolve().parents[2] / "unity-sandbox"


@pytest.fixture
def game(settings, tmp_path, monkeypatch):
    """(db, asset, Unity project folder) with the export step's tools stubbed."""
    proj = tmp_path / "Game"
    (proj / "Assets").mkdir(parents=True)
    exe = tmp_path / "Unity.exe"
    exe.write_bytes(b"")
    monkeypatch.setattr(settings, "unity_exe", str(exe))
    monkeypatch.setattr(settings, "unity_project", str(SANDBOX))

    async def pack(sc, params, name):
        fbx = sc.dir / f"{name}.fbx"
        fbx.write_bytes(b"fbx")
        sc.register("fbx", fbx)
        return {}

    async def nothing(*a, **k):
        return None

    monkeypatch.setattr(export, "_pack", pack)
    for step in ("_unity", "_sprites", "render_beauty", "judge"):
        monkeypatch.setattr(export, step, nothing)
    monkeypatch.setattr(items, "equip", nothing)
    monkeypatch.setattr(export, "build_manifest", lambda *a: {})
    monkeypatch.setattr(export, "unity_project_open", lambda p: True)
    with session_factory()() as db:
        p = Project(name="P", unity_project_path=str(proj))
        db.add(p)
        db.commit()
        a = Asset(project_id=p.id, name="Old chest", category="prop_rigid", style_preset="painted", platform_target="pc_mid", prompt="a chest")
        db.add(a)
        db.commit()
        yield db, a, proj


def _context(db, settings, version) -> StageContext:
    ctx = JobContext(job_id="j", instance="host", payload={}, settings=settings, clients={}, _progress_cb=lambda f, m: None)
    return StageContext(ctx, db, version)


def _hand_off(db, settings, asset):
    v = pipeline.new_version(db, asset, "export", None, {})
    asyncio.run(export._export(_context(db, settings, v), {}))
    v.status = "done"
    db.commit()
    return v


def _earlier(db, asset, name: str, days: int, imported: dict | None):
    """A finished Hand off made before the name was stored on the asset."""
    v = pipeline.new_version(db, asset, "export", None, {"export_name": name})
    v.status = "done"
    v.created_at = utcnow() - timedelta(days=days)
    if imported is not None:
        v.metrics = {"unity_project_import": imported}
    db.commit()
    return v


def _in_unity(proj: Path) -> list[str]:
    return sorted(p.name for p in (proj / "Assets" / "VGAC").iterdir() if p.is_dir())


def _rename(db, asset, name: str) -> None:
    asset.name = name
    db.commit()


def test_a_rename_then_hand_off_goes_to_the_same_unity_folder(game, settings):
    db, a, proj = game
    _hand_off(db, settings, a)
    _rename(db, a, "Pirate chest")
    v = _hand_off(db, settings, a)
    assert _in_unity(proj) == [f"Old_chest_{a.id[:8]}"]
    assert v.resolved["export_name"] == a.export_name == f"Old_chest_{a.id[:8]}"


def test_the_name_survives_deleting_the_version_that_set_it(game, settings):
    db, a, proj = game
    first = _hand_off(db, settings, a)
    _rename(db, a, "Pirate chest")
    db.delete(first)
    db.commit()
    _hand_off(db, settings, a)
    assert _in_unity(proj) == [f"Old_chest_{a.id[:8]}"]


def test_an_asset_exported_before_the_name_was_stored_keeps_it(game, settings):
    db, a, proj = game
    old = f"Old_chest_{a.id[:8]}"
    _earlier(db, a, old, 3, {"ok": True, "prefab": "p"})
    _rename(db, a, "Pirate chest")
    _hand_off(db, settings, a)
    assert _in_unity(proj) == [old]


@pytest.mark.parametrize("imported", [{"ok": None, "state": "sent"}, None])
def test_a_hand_off_set_aside_by_a_redo_still_names_the_asset(game, settings, imported):
    db, a, proj = game
    old = f"Old_chest_{a.id[:8]}"
    _earlier(db, a, old, 3, imported).status = "rejected"
    db.commit()
    _rename(db, a, "Pirate chest")
    _hand_off(db, settings, a)
    assert _in_unity(proj) == [old]


def test_the_oldest_name_that_reached_unity_wins(game, settings):
    db, a, proj = game
    _earlier(db, a, "Never_sent", 9, None)
    _earlier(db, a, "Failed_send", 8, {"ok": False})
    _earlier(db, a, "In_the_game", 7, {"ok": None, "state": "sent"})
    _earlier(db, a, "Second_copy", 6, {"ok": True})
    _hand_off(db, settings, a)
    assert _in_unity(proj) == ["In_the_game"]


def test_sending_a_hand_off_made_under_another_name_is_refused(game, settings):
    db, a, proj = game
    _earlier(db, a, "In_the_game", 7, {"ok": True})
    other = _earlier(db, a, "Second_copy", 6, None)
    sc = _context(db, settings, other)
    fbx = sc.dir / "Second_copy.fbx"
    fbx.write_bytes(b"fbx")
    sc.register("fbx", fbx)
    with pytest.raises(RuntimeError, match="Run Hand off again"):
        asyncio.run(export.send_to_unity(sc))
    assert not (proj / "Assets" / "VGAC").exists()
