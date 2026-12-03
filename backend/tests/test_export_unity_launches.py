"""The Hand off step's Unity sandbox run: the snapshot launch happens only when it has something to show."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from vgac.stages import export


def _run(tmp_path, monkeypatch, report):
    exe = tmp_path / "Unity.exe"
    exe.write_bytes(b"")
    calls: list[str] = []
    metrics: dict = {}
    files: dict = {}

    async def unity(method, *args, **kwargs):
        calls.append(method)
        if method == "VgacImport.Run":
            (tmp_path / "unity_report.json").write_text(json.dumps(report), encoding="utf-8")
            return
        snaps = tmp_path / "unity_snapshots"
        snaps.mkdir()
        (snaps / "walk_00.png").write_bytes(b"png")
        (snaps / "snapshot_report.json").write_text(
            json.dumps({"files": [str(snaps / "walk_00.png")], "loopProbes": ["walk"]}), encoding="utf-8")

    sc = SimpleNamespace(dir=tmp_path, settings=SimpleNamespace(unity_exe=exe), unity=unity, file=lambda key: tmp_path / "n.fbx",
                         progress=lambda *a: None, use_model=lambda *a: None, set_metrics=lambda **v: metrics.update(v),
                         register=lambda key, path: files.__setitem__(key, path), version=SimpleNamespace(metrics={}))
    monkeypatch.setattr(export, "_unity_args", lambda *a: ({}, [], []))
    monkeypatch.setattr(export, "snapshot_args", lambda *a: {})
    asyncio.run(export._unity(sc, {}, "n"))
    return calls, metrics, files


@pytest.mark.parametrize("report", [{"ok": True, "clipCount": 0, "hairMaterial": ""}, {"ok": True},
                                    {"ok": False, "clipCount": 3, "hairMaterial": "Assets/VGAC/n/n_Hair.mat"}])
def test_unity_runs_once_without_clips_or_hair(tmp_path, monkeypatch, report):
    calls, metrics, files = _run(tmp_path, monkeypatch, report)
    assert calls == ["VgacImport.Run"]
    assert not {"unity_snapshot_frames", "unity_loop_probes", "unity_snapshot_error"} & set(metrics)
    assert set(files) == {"unity_report"}


@pytest.mark.parametrize("report", [{"ok": True, "clipCount": 3, "hairMaterial": ""},
                                    {"ok": True, "clipCount": 0, "hairMaterial": "Assets/VGAC/n/n_Hair.mat"}])
def test_clips_or_hair_take_the_snapshot_launch(tmp_path, monkeypatch, report):
    calls, metrics, files = _run(tmp_path, monkeypatch, report)
    assert calls == ["VgacImport.Run", "VgacImport.Snapshot"]
    assert metrics["unity_snapshot_frames"] == 1 and metrics["unity_loop_probes"] == ["walk"]
    assert set(files) == {"unity_report"}
