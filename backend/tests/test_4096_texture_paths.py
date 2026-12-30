"""Targeted tests for 4096 humanoid texture parameterization and 2048 default preservation (PL-399)."""

from __future__ import annotations

import asyncio
import io
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from vgac import glb_compress, reference, srcproject
from vgac.stages import mesh, prep


def _png_bytes(size: int, colour: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), colour).save(buf, "PNG")
    return buf.getvalue()


def _glb_with_colour_and_normal(size: int) -> bytes:
    """Minimal valid GLB with one material referencing a colour image and a normal image of `size`."""
    c_bytes = _png_bytes(size, (140, 110, 90))
    n_bytes = _png_bytes(size, (128, 128, 255))
    c_pad = (-len(c_bytes)) % 4
    n_offset = len(c_bytes) + c_pad
    binary = c_bytes + (b"\x00" * c_pad) + n_bytes
    doc = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(c_bytes)},
            {"buffer": 0, "byteOffset": n_offset, "byteLength": len(n_bytes)},
        ],
        "images": [
            {"bufferView": 0, "mimeType": "image/png"},
            {"bufferView": 1, "mimeType": "image/png"},
        ],
        "textures": [{"source": 0}, {"source": 1}],
        "materials": [{
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
            "normalTexture": {"index": 1},
        }],
    }
    return glb_compress.build_glb(doc, binary)


def _embedded_image_sizes(glb: bytes) -> list[tuple[int, int]]:
    doc, binary = glb_compress.parse_glb(glb)
    views = doc["bufferViews"]
    sizes = []
    for img in doc["images"]:
        v = views[img["bufferView"]]
        start = v.get("byteOffset", 0)
        with Image.open(io.BytesIO(binary[start : start + v["byteLength"]])) as im:
            sizes.append(im.size)
    return sizes


def test_srcproject_working_size_scales_to_4096_and_keeps_2048_default(tmp_path: Path, monkeypatch) -> None:
    assert srcproject.working_size(None) == 2048
    assert srcproject.working_size(1024) == 2048
    assert srcproject.working_size(2048) == 2048
    assert srcproject.working_size(4096) == 4096
    assert srcproject.working_size(8192) == 4096

    seen_sizes: list[int] = []
    dummy_mesh = {
        "verts": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        "faces": np.array([[0, 1, 2]]),
        "uv": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        "vnormals": np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
    }
    monkeypatch.setattr(srcproject.face, "load_mesh", lambda _glb: dummy_mesh)

    def fake_paint(mesh_arg, tex, picture, turnaround=None, *, size=None, **kwargs):
        resolved = srcproject.working_size(tex.shape[0]) if size is None else int(size)
        seen_sizes.append(resolved)
        return {"applied": False, "base_color": tex, "reason": "stopped for test", "metrics": {}}

    monkeypatch.setattr(srcproject, "paint", fake_paint)

    pic = tmp_path / "pic.png"
    Image.new("RGBA", (64, 64), (200, 150, 120, 255)).save(pic)
    for tex_side in (2048, 4096):
        base = tmp_path / f"base_{tex_side}.png"
        Image.new("RGB", (tex_side, tex_side), (128, 128, 128)).save(base)
        srcproject.apply_files(tmp_path / "m.glb", base, pic, None, tmp_path / f"out_{tex_side}.png")

    assert seen_sizes == [2048, 4096]


def test_mesh_targets_and_hy3d_unwrap_preserve_4096_for_humanoid_pc_mid_and_keep_non_humanoid_2048(tmp_path: Path, monkeypatch) -> None:
    rec_mid = reference.recipe("painted", "humanoid", "pc_mid")
    rec_high = reference.recipe("painted", "humanoid", "high")
    rec_max = reference.recipe("painted", "humanoid", "max_detail")
    rec_prop_mid = reference.recipe("painted", "prop_rigid", "pc_mid")
    pc_mid = reference.budget("humanoid", "pc_mid")
    high = reference.budget("humanoid", "high")
    max_detail = reference.budget("humanoid", "max_detail")
    prop_pc_mid = reference.budget("prop_rigid", "pc_mid")

    assert mesh.resolve_targets(rec_mid, {}, pc_mid, "humanoid")["texture_size"] == 4096
    assert mesh.resolve_targets(rec_high, {}, high, "humanoid")["texture_size"] == 4096
    assert mesh.resolve_targets(rec_max, {}, max_detail, "humanoid")["texture_size"] == 4096
    assert mesh.resolve_targets(rec_mid, {"texture_size": 2048}, pc_mid, "humanoid")["texture_size"] == 2048
    assert mesh.resolve_targets(rec_prop_mid, {}, prop_pc_mid, "prop_rigid")["texture_size"] == 2048

    assert mesh.hy3d_unwrap_resolution(rec_mid, {}, pc_mid, "humanoid") == 4096
    assert mesh.hy3d_unwrap_resolution(rec_high, {}, high, "humanoid") == 4096
    assert mesh.hy3d_unwrap_resolution(rec_max, {}, max_detail, "humanoid") == 4096
    assert mesh.hy3d_unwrap_resolution(rec_mid, {"texture_size": 2048}, pc_mid, "humanoid") == 2048
    assert mesh.hy3d_unwrap_resolution(rec_mid, {"texture_size": 1024}, pc_mid, "humanoid") == 2048
    assert mesh.hy3d_unwrap_resolution(rec_mid, {"texture_size": 8192}, pc_mid, "humanoid") == 4096
    assert mesh.hy3d_unwrap_resolution(rec_prop_mid, {}, prop_pc_mid, "prop_rigid") == 2048

    captured: dict[str, object] = {}

    def fake_hy3d_graph(*args, **kwargs):
        captured["graph_kwargs"] = dict(kwargs)
        return {"ok": True}

    monkeypatch.setattr(mesh, "hy3d_graph", fake_hy3d_graph)

    view_files = {}
    for v in mesh.HY3D_VIEWS:
        p = tmp_path / f"{v}_white.png"
        p.write_bytes(b"png")
        view_files[f"{v}_white"] = p

    metrics_recorded: dict[str, object] = {}

    class FakeSC:
        dir = tmp_path
        budget = high
        asset = SimpleNamespace(category="humanoid", style_preset="painted")
        version = SimpleNamespace(id="12345678abcd", params={}, resolved={})

        def lineage_file(self, key, _stages):
            return view_files.get(key)

        async def stage_input(self, path, name):
            return name

        def set_params(self, **kwargs):
            captured["params"] = dict(kwargs)

        def use_model(self, _name):
            pass

        def prefix(self, s):
            return s

        async def comfy(self, _graph, **_kwargs):
            return {"elapsed_seconds": 1.0}

        async def download_mesh(self, _entry, dest: Path):
            dest.write_bytes(b"glb")
            return dest

        def register(self, _key, _path):
            pass

        def set_metrics(self, **kwargs):
            metrics_recorded.update(kwargs)

    asyncio.run(mesh._hy3d(FakeSC(), {"seed": 7}))
    assert captured["graph_kwargs"]["unwrap_resolution"] == 4096
    assert captured["graph_kwargs"]["unwrap_padding"] == 16
    assert metrics_recorded["unwrap_resolution"] == 4096


def test_prep_hy3d_placeholder_resolution_uses_4096_when_targeted() -> None:
    assert prep.hy3d_placeholder_resolution({"unwrap_resolution": 4096}, {}, 2048) == 4096
    assert prep.hy3d_placeholder_resolution({}, {"texture_size": 4096}, 2048) == 4096
    assert prep.hy3d_placeholder_resolution({}, {}, 4096) == 4096
    assert prep.hy3d_placeholder_resolution({}, {}, 2048) == 2048
    assert prep.hy3d_placeholder_resolution({}, {}, 1024) == 2048
    assert prep.hy3d_placeholder_resolution(None, None, None) == 2048
    assert prep.hy3d_placeholder_resolution(None, None, None, "humanoid") == 4096
    assert prep.hy3d_placeholder_resolution({}, {}, 2048, "humanoid") == 2048
    assert prep.hy3d_placeholder_resolution({}, {"texture_size": 2048}, None, "humanoid") == 2048
    assert prep.hy3d_placeholder_resolution(None, None, None, "prop_rigid") == 2048


def test_humanoid_default_texture_size_4096_on_pc_mid_preserves_overrides_and_other_categories(tmp_path: Path) -> None:
    assert reference.budget("humanoid", "pc_mid")["texture"] == 4096
    assert reference.default_texture_size("humanoid") == 4096
    assert reference.default_texture_size("humanoid", "high") == 4096
    assert reference.default_texture_size("humanoid", "max_detail") == 4096
    assert reference.default_texture_size("humanoid", "pc_mid") == 4096
    assert reference.default_texture_size("humanoid", "mobile_low") == 1024
    assert reference.default_texture_size("prop_rigid") == 2048
    assert reference.default_texture_size("prop_rigid", "pc_mid") == 2048
    assert reference.default_texture_size(None) == 2048

    # Explicit texture_size=2048 overrides are preserved; non-humanoid pc_mid stays 2048.
    rec_mid = reference.recipe("painted", "humanoid", "pc_mid")
    assert mesh.resolve_targets(rec_mid, {"texture_size": 2048}, reference.budget("humanoid", "pc_mid"), "humanoid")["texture_size"] == 2048
    rec_high = reference.recipe("painted", "humanoid", "high")
    assert mesh.resolve_targets(rec_high, {"texture_size": 2048}, reference.budget("humanoid", "high"), "humanoid")["texture_size"] == 2048
    rec_prop_mid = reference.recipe("painted", "prop_rigid", "pc_mid")
    assert mesh.resolve_targets(rec_prop_mid, {}, reference.budget("prop_rigid", "pc_mid"), "prop_rigid")["texture_size"] == 2048

    # prep.texture_size_of defaults to 4096 for humanoids when budget is unset, while respecting pc_mid, overrides, and maps.
    assert prep.texture_size_of({}, {}, None, "humanoid") == 4096
    assert prep.texture_size_of({}, {}, 2048, "humanoid") == 2048
    assert prep.texture_size_of({}, {"texture_size": 2048}, None, "humanoid") == 2048
    assert prep.texture_size_of({}, {}, None, "prop_rigid") == 2048
    base_2048 = tmp_path / "base.png"
    Image.new("RGB", (2048, 2048), (128, 128, 128)).save(base_2048)
    assert prep.texture_size_of({"base_color": base_2048}, {}, None, "humanoid") == 2048


def test_glb_compress_preserves_4096_when_targeted_and_keeps_2048_default() -> None:
    raw_4096 = _glb_with_colour_and_normal(4096)

    out_default, _ = glb_compress.compress(raw_4096, fmt="png")
    assert _embedded_image_sizes(out_default) == [(2048, 2048), (2048, 2048)]

    out_4096, _ = glb_compress.compress(raw_4096, fmt="png", target_size=4096)
    assert _embedded_image_sizes(out_4096) == [(4096, 4096), (4096, 4096)]

    out_uncapped, _ = glb_compress.compress(raw_4096, fmt="png", max_size=None, normal_size=None)
    assert _embedded_image_sizes(out_uncapped) == [(4096, 4096), (4096, 4096)]

    out_clamped, _ = glb_compress.compress(raw_4096, fmt="png", target_size=8192)
    assert _embedded_image_sizes(out_clamped) == [(4096, 4096), (4096, 4096)]

    out_override, _ = glb_compress.compress(raw_4096, fmt="png", target_size=4096, max_size=2048)
    assert _embedded_image_sizes(out_override) == [(2048, 2048), (4096, 4096)]


def test_srcproject_stretch_gate_4096_matches_2048() -> None:
    """A 4096 atlas must evaluate physical surface-to-picture stretch identically to 2048."""
    import pytest

    # 0.632 m x 0.632 m quad (~0.40 m^2) mapped to [0.4, 0.6]^2 (~0.04 of UV space): ~1.54 mm/texel at 2048.
    half = 0.316
    verts = np.array([[-half, -half, 0.0], [half, -half, 0.0], [half, half, 0.0], [-half, half, 0.0]], dtype=np.float64)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    uv = np.array([[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]], dtype=np.float64)
    quad = {"verts": verts, "faces": faces, "uv": uv, "vnormals": srcproject.face.smooth_normals(verts, faces)}

    fit = {"s": 0.9, "rot": 0.0, "t": (0.0, 0.0), "n": srcproject.FIT_N}
    cam_scale = 2.0
    px_m_by_size = {}
    for wsize in (2048, 4096):
        m = srcproject.sim_to_full(fit, srcproject.PIC_N_BIG, wsize)
        px_m_by_size[wsize] = (cam_scale / wsize) / float(np.hypot(m[0, 0], m[1, 0])) * (
            srcproject.PIC_N_BIG / float(srcproject.PIC_N)
        )
    assert px_m_by_size[4096] == pytest.approx(px_m_by_size[2048], rel=1e-9)

    atlas_2048 = srcproject.Atlas(quad, 2048, gutter=0)
    atlas_4096 = srcproject.Atlas(quad, 4096, gutter=0)
    assert atlas_4096.pitch_m == pytest.approx(0.5 * atlas_2048.pitch_m, rel=0.01)

    ras_size = 256
    for yaw_deg in (0.0, 35.0, 65.0):
        cam = srcproject.face.Camera(target=np.zeros(3), yaw_deg=yaw_deg, scale=cam_scale, size=ras_size)
        ras = srcproject.Raster(quad, cam)

        def make_view(wsize: int) -> srcproject.View:
            v = srcproject.View("source", 1.0)
            v.cam = cam
            v.raster = ras
            v.size = wsize
            v.feather = v.feather0 = np.ones((ras_size, ras_size), dtype=np.float64)
            v.gate_ag = v.gate_fs = np.ones((ras_size, ras_size), dtype=np.float32)
            v.pic_px_m = px_m_by_size[wsize]
            return v

        v_2048 = make_view(2048)
        v_4096 = make_view(4096)
        p_2048 = srcproject.project_view(atlas_2048, v_2048)
        p_4096 = srcproject.project_view(atlas_4096, v_4096)

        accept_2048 = len(p_2048["sel"]) / len(atlas_2048.idx)
        accept_4096 = len(p_4096["sel"]) / len(atlas_4096.idx)
        assert accept_4096 == pytest.approx(accept_2048, abs=0.01)
        assert v_4096.stats["removed_by_stretch"] == pytest.approx(v_2048.stats["removed_by_stretch"], abs=0.005)
        if yaw_deg <= 35.0:
            assert v_4096.stats["removed_by_stretch"] == 0.0
            assert accept_4096 > 0.95
