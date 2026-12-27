"""Unit tests for vgac.winding (exterior-camera inverted-triangle repair)."""

from __future__ import annotations

import numpy as np
import trimesh

from vgac import winding


def _export_glb(mesh: trimesh.Trimesh, path) -> None:
    path.write_bytes(mesh.export(file_type="glb"))


def _load_first_mesh(path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), force="scene")
    geoms = list(loaded.geometry.values())
    assert len(geoms) == 1
    return geoms[0]


def test_clean_closed_mesh_is_untouched(tmp_path):
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    src = tmp_path / "clean.glb"
    out = tmp_path / "out.glb"
    _export_glb(mesh, src)

    assert winding.open_edge_share(mesh.vertices, mesh.faces) == 0.0
    assert len(winding.facing_away(mesh.vertices, mesh.faces, resolution=256)) == 0

    res = winding.fix_glb(src, out, resolution=256)
    assert res["flipped"] == 0
    assert res["triangles"] == len(mesh.faces)
    assert res["skipped_open"] is False
    assert res["written"] is False
    assert not out.exists()


def test_planted_inverted_faces_are_flipped_and_outward_lit(tmp_path):
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    # Give every vertex a UV coordinate so we verify attribute preservation across split corners
    uvs = np.stack([
        (mesh.vertices[:, 0] + 1.0) * 0.5,
        (mesh.vertices[:, 1] + 1.0) * 0.5,
    ], axis=1).astype(np.float32)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uvs)

    # Plant 6 inverted triangles spread around the sphere
    planted = np.array([0, 17, 42, 85, 130, 200], dtype=np.int64)
    bad_faces = mesh.faces.copy()
    bad_faces[planted] = bad_faces[planted][:, [0, 2, 1]]
    bad_mesh = trimesh.Trimesh(vertices=mesh.vertices.copy(), faces=bad_faces, visual=mesh.visual, process=False)

    src = tmp_path / "bad.glb"
    out = tmp_path / "fixed.glb"
    _export_glb(bad_mesh, src)

    res = winding.fix_glb(src, out, resolution=256)
    assert res["written"] is True
    assert res["flipped"] == len(planted)
    assert res["triangles"] == len(bad_faces)
    assert res["skipped_open"] is False
    assert out.is_file()

    # Re-reading the repaired GLB must show zero inverted faces
    fixed = _load_first_mesh(out)
    assert len(fixed.faces) == len(bad_faces)
    assert len(winding.facing_away(fixed.vertices, fixed.faces, resolution=256)) == 0

    # Every repaired triangle's geometric normal must point outward (away from origin)
    for fi in planted:
        tri = fixed.vertices[fixed.faces[fi]]
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        normal /= np.linalg.norm(normal)
        center = tri.mean(axis=0)
        assert float(np.dot(normal, center)) > 0.0

    # Running fix_glb a second time must be a no-op
    res2 = winding.fix_glb(out, tmp_path / "fixed2.glb", resolution=256)
    assert res2["flipped"] == 0
    assert res2["written"] is False


def test_open_sheet_is_skipped(tmp_path):
    # A single flat quad (2 triangles, 4 boundary edges -> open_edge_share = 0.8)
    verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)  # wound -Z
    sheet = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    src = tmp_path / "sheet.glb"
    out = tmp_path / "sheet_out.glb"
    _export_glb(sheet, src)

    assert winding.open_edge_share(verts, faces) > winding.OPEN_EDGE_MAX
    res = winding.fix_glb(src, out, resolution=128)
    assert res["skipped_open"] is True
    assert res["flipped"] == 0
    assert res["written"] is False
    assert not out.exists()


def test_winding_fix_is_an_off_by_default_trial_and_cannot_fail_the_clean_up():
    import inspect

    from vgac import reference
    from vgac.stages import prep

    assert reference.validate_params("prep", {}, "prop_rigid").get("winding_fix") is not True
    src = inspect.getsource(prep)
    assert 'if params.get("winding_fix") is True:' in src
    block = src[src.index('if params.get("winding_fix") is True:'):]
    assert block.index("except Exception") < block.index("if wf.get(\"written\")")
