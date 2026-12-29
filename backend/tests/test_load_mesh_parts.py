"""A model whose eyes have their own material loads with the body's texture layout unchanged."""
from __future__ import annotations

import numpy as np
import pytest
import trimesh
from PIL import Image

from vgac import evenfinish, face, imaging


def _part(offset: float, uv: list, name: str, texture: bool):
    mat = trimesh.visual.material.PBRMaterial(name=name)
    if texture:
        mat.baseColorTexture = Image.new("RGB", (64, 64), (200, 40, 40))
    verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float64) + [offset, 0, 0]
    m = trimesh.Trimesh(vertices=verts, faces=[[0, 1, 2], [0, 2, 3]], process=False)
    m.visual = trimesh.visual.TextureVisuals(uv=np.asarray(uv, dtype=np.float64), material=mat)
    return m


BODY_UV = [[0.05, 0.1], [0.45, 0.1], [0.45, 0.9], [0.05, 0.9]]
EYE_UV = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]


def _glb(tmp_path, eye_name: str, eye_texture: bool, body_name: str = "vgac_baked"):
    body = _part(0.0, BODY_UV, body_name, True)
    eyes = _part(2.0, EYE_UV, eye_name, eye_texture)
    eyes = trimesh.Trimesh(vertices=eyes.vertices, faces=eyes.faces[:1], process=False, visual=eyes.visual)
    scene = trimesh.Scene()
    scene.add_geometry(body, node_name="mesh", geom_name="mesh")
    scene.add_geometry(eyes, node_name="eyes", geom_name="mesh_1")
    path = tmp_path / "two.glb"
    path.write_bytes(scene.export(file_type="glb"))
    return path


CASES = [("vgac_eyes", False), ("Knight_Eyes", True), ("Knight_Eyes_slot", False)]


@pytest.mark.parametrize("eye_name,eye_texture", CASES)
def test_load_mesh_leaves_the_body_layout_alone(tmp_path, eye_name, eye_texture):
    got = face.load_mesh(_glb(tmp_path, eye_name, eye_texture))
    np.testing.assert_allclose(got["uv"], BODY_UV, atol=1e-6)
    np.testing.assert_array_equal(got["faces"], [[0, 1, 2], [0, 2, 3]])


def test_load_uv_mesh_reads_the_body_layout(tmp_path):
    got = imaging.load_uv_mesh(_glb(tmp_path, "vgac_eyes", False))
    np.testing.assert_allclose(np.sort(got["uv"][:, 0]), [0.05, 0.05, 0.45, 0.45], atol=1e-6)


def test_a_body_named_like_eyes_is_kept(tmp_path):
    got = face.load_mesh(_glb(tmp_path, "vgac_eyes", False, body_name="Big_Eyes"))
    np.testing.assert_allclose(got["uv"], BODY_UV, atol=1e-6)


def test_the_render_model_keeps_the_eyes(tmp_path):
    glb = _glb(tmp_path, "vgac_eyes", False)
    body = face.load_mesh(glb)
    tex = np.full((64, 64, 3), 100, dtype=np.uint8)
    eye = tmp_path / "eye.png"
    Image.new("RGB", (64, 64), (0, 255, 0)).save(eye)
    mesh, picture = evenfinish.seen_model(glb, body, tex, eye)
    assert len(mesh["faces"]) == 3
    assert picture.shape[1] == 2 * picture.shape[0]
    assert (picture[:, 64:] == [0, 255, 0]).all()


def test_the_render_model_is_the_body_without_eyes_or_their_picture(tmp_path):
    glb = _glb(tmp_path, "vgac_eyes", False)
    body = face.load_mesh(glb)
    tex = np.zeros((64, 64, 3), dtype=np.uint8)
    mesh, picture = evenfinish.seen_model(glb, body, tex, None)
    assert mesh is body and picture is tex
