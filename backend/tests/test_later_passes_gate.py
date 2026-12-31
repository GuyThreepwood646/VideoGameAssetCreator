"""Targeted tests for gating redundant or degrading post-bake passes in stages/prep.py (PL-409)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image

from vgac import bodybake, evenfinish, headbake, imaging, reference, srcproject, tint
from vgac.stages import face_detail, hair_detail, prep


class _FakeContext:
    def __init__(self, tmp_path: Path, category: str = "humanoid", style_id: str = "painted") -> None:
        self.dir = tmp_path
        self.asset = SimpleNamespace(id="a1", category=category, prompt="a knight", size=None, face_matters=True)
        self.category = reference.category(category)
        self.style = reference.style(style_id)
        self.platform = "pc_mid"
        self.budget = reference.budget(category, "pc_mid")
        self.settings = SimpleNamespace(blender_timeout_seconds=60)
        self.version = SimpleNamespace(id="v_prep_1", params={}, metrics={}, files={})
        self.parent = None
        self.ctx = SimpleNamespace(check_cancelled=lambda: None)
        self._mesh_v = SimpleNamespace(id="v_mesh_1", stage="mesh", params={"engine": "trellis"}, metrics={})
        self._files: dict[str, Path] = {}

    def iter_lineage(self, include_self: bool = False):
        return [self._mesh_v]

    def stage_version(self, stage: str):
        return self._mesh_v if stage == "mesh" else None

    def selected_version(self, stage: str):
        return None

    def lineage_file(self, key: str, stages: tuple[str, ...]):
        return None

    def set_params(self, **kw) -> None:
        self.version.params = {**self.version.params, **kw}

    def set_metrics(self, **kw) -> None:
        self.version.metrics = {**self.version.metrics, **kw}

    def register(self, key: str, path: Path) -> None:
        self._files[key] = Path(path)

    def file(self, key: str):
        return self._files.get(key)

    def save(self) -> None:
        pass

    def progress(self, *a) -> None:
        pass

    def use_model(self, name: str) -> None:
        pass

    async def blender(self, script: str, args: list, log_name: str = "") -> None:
        out = self.dir / "prep.glb"
        out.write_bytes(b"glTF")
        (self.dir / "prep_report.json").write_text('{"triangles": 5000, "rebaked": false}', encoding="utf-8")


def _run_prep(tmp_path: Path, monkeypatch, *, body_applied: bool, head_applied: bool,
              category: str = "humanoid", params: dict | None = None, delight: str = "auto",
              mesh_params: dict | None = None, kept_views: list | None = None) -> tuple[_FakeContext, list[Any]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    calls: list[Any] = []
    sc = _FakeContext(tmp_path, category=category)
    if mesh_params is not None:
        sc._mesh_v.params = dict(mesh_params)
    src_glb = tmp_path / "mesh.glb"
    src_glb.write_bytes(b"glTF")
    base_png = tmp_path / "base.png"
    Image.new("RGB", (64, 64), (180, 140, 110)).save(base_png)
    painted_png = tmp_path / "painted.png"
    Image.new("RGB", (64, 64), (170, 130, 100)).save(painted_png)

    monkeypatch.setattr(prep, "own_mesh_glb", lambda _sc: (_sc._mesh_v, src_glb))
    monkeypatch.setattr(prep, "own_texture_maps", lambda mv, keys, s=None: ({"base_color": base_png}, []))
    monkeypatch.setattr(prep.facing, "toes_of_file", lambda *a: {"found": False})
    monkeypatch.setattr(prep, "facing_colour", lambda _sc: None)
    monkeypatch.setattr(prep, "facing_picture", lambda _sc, dims=None: None)
    monkeypatch.setattr(prep, "layout_gutter_short", lambda *a: False)
    monkeypatch.setattr(prep, "texture_pass", lambda *a: {
        "files": {},
        "metrics": {"export_mesh_hash": "h", "light_score": 0.1, "delight_deferred": bool(a[-1] and a[5] == "remove"),
                    "pbr": {"albedo_out": 0.0, "metal_mixed": 0.0}},
    })
    monkeypatch.setattr(prep, "remeasure_pbr", lambda *a: None)
    monkeypatch.setattr(prep, "judge", _async_noop(calls, "judge"))
    monkeypatch.setattr(tint, "finished", lambda *a: calls.append("tint"))
    monkeypatch.setattr(imaging, "glb_replace_images", lambda *a, **kw: None)

    async def fake_srcproject(sc_, glb, maps, p, keep=None, **kw):
        calls.append("srcproject")
        if keep is not None:
            keep["views"] = list(kept_views) if kept_views is not None else [object()]
            keep["images"] = [None] * len(keep["views"])
            keep["n_primary"] = len(keep["views"])
            keep["cheek"] = {"gap_share": 0.25, "gap_apart": 15.0, "reason": None, "delta": "fake"}
        return {**maps, "base_color": painted_png}

    monkeypatch.setattr(srcproject, "run_stage", fake_srcproject)
    monkeypatch.setattr(srcproject, "fit_for_glow", _async_noop(calls, "glow_fit"))

    async def fake_bodybake(sc_, glb, cur, built, kept, yaw):
        calls.append("body_from_model")
        sc_.set_metrics(body_from_model={"applied": body_applied})
        return cur

    async def fake_headbake(sc_, glb, cur, builder, kept):
        calls.append("head_bake")
        sc_.set_metrics(head_bake={"applied": head_applied})
        return (cur, object() if head_applied else None)

    monkeypatch.setattr(bodybake, "run", fake_bodybake)
    monkeypatch.setattr(headbake, "run", fake_headbake)

    async def fake_skin_metal(sc_, glb, maps):
        calls.append("skin_metal")
        return maps, {"metrics": {"skin_metal": {"ran": True, "metal_share_before": 0.0, "left_metal": 0, "skin_coloured_texels": 100}}}

    monkeypatch.setattr(prep, "clear_skin_metal", fake_skin_metal)

    async def fake_hair_find(*a, **kw):
        calls.append("hair_find")
        return {"plan": None, "record": {"ran": False, "skipped": "bald"}}

    async def fake_hair_run(*a, **kw):
        calls.append("hair_detail")
        return {"files": {}, "metrics": {"hair_detail": {"ran": False, "skipped": "bald"}}, "relayout": False}

    monkeypatch.setattr(hair_detail, "find", fake_hair_find)
    monkeypatch.setattr(hair_detail, "start_finder", lambda *a, **k: None)
    monkeypatch.setattr(hair_detail, "run", fake_hair_run)

    async def fake_face_detail(*a, **kw):
        calls.append("face_detail")
        return {"files": {}, "metrics": {"face_detail": {"ran": True, "sharpness_before": 0.8, "sharpness_after": 1.3, "feature_match_after": 0.85}}, "relayout": False}

    monkeypatch.setattr(face_detail, "run", fake_face_detail)
    monkeypatch.setattr(prep, "fill_cheeks", _async_passthrough(calls, "cheek_fill"))
    monkeypatch.setattr(prep, "remove_light", _async_passthrough(calls, "light_fix"))
    monkeypatch.setattr(prep, "eyes_wanted", lambda *a: category == "humanoid")
    monkeypatch.setattr(prep, "add_eyes", _async_passthrough(calls, "add_eyes"))

    async def fake_evenfinish(sc_, glb, maps, yaw=None):
        calls.append("even_finish")
        sc_.set_metrics(even_finish={"used": False, "why": "card"})
        return maps, False

    monkeypatch.setattr(evenfinish, "run", fake_evenfinish)
    monkeypatch.setattr(prep, "fold_eye_tags", _async_passthrough(calls, "eye_fold"))
    monkeypatch.setattr(prep, "attach_own_hair", _async_bool(calls, "own_hair_piece", True))
    def fake_snapshot(glb, views):
        calls.append(("snapshot_own_hair_views", [getattr(v, "name", None) for v in views]))
        return (None, [])

    monkeypatch.setattr(prep, "snapshot_own_hair_views", fake_snapshot)

    run_params = {"delight": delight, **(params or {})}
    asyncio.run(prep._prep(sc, run_params))
    return sc, calls


def _async_noop(calls: list[str], name: str):
    async def fn(*a, **kw):
        calls.append(name)
    return fn


def _async_passthrough(calls: list[str], name: str):
    async def fn(sc, glb, maps, *a, **kw):
        calls.append(name)
        return maps
    return fn


def _async_bool(calls: list[str], name: str, result: bool):
    async def fn(*a, **kw):
        calls.append(name)
        return result
    return fn


def test_head_bake_applied_skips_face_hair_cheeks_and_even_finish_while_keeping_eyes_and_own_hair(tmp_path, monkeypatch):
    sc, calls = _run_prep(
        tmp_path, monkeypatch,
        body_applied=True, head_applied=True,
        params={"own_hair_piece": True}, delight="remove",
    )
    assert "face_detail" not in calls
    assert "hair_find" not in calls
    assert "hair_detail" not in calls
    assert "cheek_fill" not in calls
    assert "even_finish" not in calls
    assert "light_fix" not in calls
    assert "skin_metal" in calls
    assert "add_eyes" in calls
    assert "own_hair_piece" in calls

    m = sc.version.metrics
    assert m["face_detail"] == {"ran": False, "skipped": "head_bake_applied"}
    assert m["hair_detail"] == {"ran": False, "skipped": "head_bake_applied"}
    assert m["cheek_fill"] == {"skipped": "head_bake_applied"}
    assert m["even_finish"] == {"used": False, "skipped": "model_bake_applied"}
    assert m["light_fix"] == {"ran": False, "skipped": "model_bake_applied"}

    assert face_detail.face_checks(m) == []
    assert hair_detail.hair_checks(m) == []
    assert evenfinish.checks(m) == []
    assert not any(c["name"] == "baked_light" for c in prep.surface_checks(m, {"delight": "remove"}))


def test_body_from_model_without_head_bake_skips_even_finish_and_keeps_face_detail(tmp_path, monkeypatch):
    sc, calls = _run_prep(
        tmp_path, monkeypatch,
        body_applied=True, head_applied=False,
        params={"head_bake": False}, delight="remove",
    )
    assert "face_detail" in calls
    assert "hair_find" in calls
    assert "hair_detail" in calls
    assert "cheek_fill" in calls
    assert "even_finish" not in calls
    assert "light_fix" not in calls
    assert "add_eyes" in calls

    m = sc.version.metrics
    assert m["face_detail"]["ran"] is True
    assert m["even_finish"] == {"used": False, "skipped": "model_bake_applied"}
    assert m["light_fix"] == {"ran": False, "skipped": "model_bake_applied"}


def test_neither_applied_preserves_face_detail_even_finish_and_lightfix(tmp_path, monkeypatch):
    sc, calls = _run_prep(
        tmp_path, monkeypatch,
        body_applied=False, head_applied=False,
        delight="remove",
    )
    assert "face_detail" in calls
    assert "hair_find" in calls
    assert "hair_detail" in calls
    assert "cheek_fill" in calls
    assert "even_finish" in calls
    assert "light_fix" in calls
    assert "add_eyes" in calls

    # Non-humanoid with even_finish enabled is also untouched.
    sc_env, calls_env = _run_prep(
        tmp_path / "env", monkeypatch,
        body_applied=False, head_applied=False,
        category="environment", delight="remove",
    )
    assert "even_finish" in calls_env
    assert "light_fix" in calls_env
    assert sc_env.version.metrics["even_finish"] == {"used": False, "why": "card"}


def test_own_hair_snapshot_skipped_on_haired_build_and_trimmed_to_head_on_bald_build(tmp_path, monkeypatch):
    def make_views():
        hv = srcproject.View("head", 1.0)
        hv.feather = hv.feather0 = "keep"
        bv = srcproject.View("picture", 1.0)
        bv.feather = bv.feather0 = "drop"
        return hv, bv

    # Haired build (no hair_source='library' and no explicit source): snapshot_own_hair_views is skipped.
    _, body_v1 = make_views()
    _, calls_haired = _run_prep(
        tmp_path / "haired", monkeypatch,
        body_applied=True, head_applied=True,
        params={"own_hair_piece": True},
        mesh_params={"engine": "trellis"},
        kept_views=[body_v1],
    )
    assert not any(isinstance(c, tuple) and c[0] == "snapshot_own_hair_views" for c in calls_haired)
    assert body_v1.feather is None

    # Bald build (hair_source='library'): non-head views are trimmed once head_bake skips face_detail,
    # while head views stay alive until snapshot_own_hair_views runs.
    head_v2, body_v2 = make_views()
    _, calls_bald = _run_prep(
        tmp_path / "bald", monkeypatch,
        body_applied=True, head_applied=True,
        params={"own_hair_piece": True},
        mesh_params={"engine": "trellis", "hair_source": "library"},
        kept_views=[head_v2, body_v2],
    )
    snaps = [c[1] for c in calls_bald if isinstance(c, tuple) and c[0] == "snapshot_own_hair_views"]
    assert snaps == [["head"]]
    assert body_v2.feather is None
