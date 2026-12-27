"""Unit tests for P1.4 (vgac.gauges) and P2.5 (vgac.surface_calm)."""

from __future__ import annotations

import numpy as np
from PIL import Image
import trimesh

from vgac import gauges, reference, surface_calm


def test_ribbon_gauge_closed_vs_torn(tmp_path):
    closed = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    p_closed = tmp_path / "closed.glb"
    p_closed.write_bytes(closed.export(file_type="glb"))
    r_closed = gauges.measure_ribbons(p_closed)
    assert r_closed["pct_boundary_edges"] == 0.0
    assert r_closed["pct_faces_touching_boundary"] == 0.0
    assert r_closed["verdict"] == "pass"

    # Drop every other face to create a torn mesh of ribbons
    torn = trimesh.Trimesh(vertices=closed.vertices, faces=closed.faces[::2], process=False)
    p_torn = tmp_path / "torn.glb"
    p_torn.write_bytes(torn.export(file_type="glb"))
    r_torn = gauges.measure_ribbons(p_torn)
    assert r_torn["pct_faces_touching_boundary"] > 50.0
    assert r_torn["verdict"] == "fail"


def test_facet_gauge_smooth_vs_no_normal_map(tmp_path):
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    p_plain = tmp_path / "plain.glb"
    p_plain.write_bytes(sphere.export(file_type="glb"))
    r_plain = gauges.measure_facets(p_plain)
    assert r_plain["verdict"] == "no normal map"

    # Attach a neutral flat-blue tangent-space normal map (128, 128, 255) on smooth vertices -> smooth verdict
    uvs = np.stack([(sphere.vertices[:, 0] + 1.0) * 0.5, (sphere.vertices[:, 1] + 1.0) * 0.5], axis=1).astype(np.float32)
    norm_img = Image.new("RGB", (64, 64), (128, 128, 255))
    mat = trimesh.visual.material.PBRMaterial(normalTexture=norm_img)
    sphere.visual = trimesh.visual.TextureVisuals(uv=uvs, material=mat)
    p_smooth = tmp_path / "smooth.glb"
    p_smooth.write_bytes(sphere.export(file_type="glb"))
    r_smooth = gauges.measure_facets(p_smooth)
    assert r_smooth["with_normal_map"] == 1
    assert r_smooth["verdict"] == "smooth"
    assert r_smooth["jump_share"] is not None and r_smooth["jump_share"] < gauges.FACETED_THRESHOLD


def test_surface_calm_skips_low_poly_and_smooths_front_only(tmp_path):
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    # Add high-frequency bump on both front (+Z) and back (-Z) vertices
    verts = sphere.vertices.copy()
    front_idx = int(np.argmax(verts[:, 2]))
    back_idx = int(np.argmin(verts[:, 2]))
    verts[front_idx, 2] += 0.12
    verts[back_idx, 2] -= 0.12
    bumpy = trimesh.Trimesh(vertices=verts, faces=sphere.faces, process=False)
    src = tmp_path / "bumpy.glb"
    out = tmp_path / "calmed.glb"
    src.write_bytes(bumpy.export(file_type="glb"))

    # Default gate skips meshes under 40,000 triangles
    skipped = surface_calm.calm_glb(src, out)
    assert skipped["applied"] is False
    assert "under 40000" in skipped["reason"]
    assert not out.exists()

    # With force=True (or >= 40k tris): front bump is calmed while back bump is untouched
    res = surface_calm.calm_glb(src, out, rounds=10, force=True)
    assert res["applied"] is True
    loaded = list(trimesh.load(str(out), force="scene").geometry.values())[0]
    front_after = float(loaded.vertices[:, 2].max())
    back_after = float(loaded.vertices[:, 2].min())
    assert front_after < float(verts[front_idx, 2]) - 0.03  # front ridge calmed
    assert abs(back_after - float(verts[back_idx, 2])) < 1e-4  # back untouched


def test_surface_calm_knob_is_humanoid_only():
    v_hum = reference.validate_params("prep", {"surface_calm": True}, "humanoid")
    assert v_hum["surface_calm"] is True
    v_prop = reference.validate_params("prep", {"surface_calm": True}, "prop_rigid")
    assert "surface_calm" not in v_prop
