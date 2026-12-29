"""Renders of a finished model used for looks draw the eyes' own part with its own picture."""
from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image
from test_describe import T, _mask, _setup

from vgac import describe, face, glbparts, texfidelity

GREEN = (0, 200, 0)


def _plate(x0, x1, y0, y1, z, name, colour=None):
    verts = [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
    mat = trimesh.visual.material.PBRMaterial(name=name)
    if colour is not None:
        mat.baseColorTexture = Image.new("RGB", (64, 64), colour)
    mesh = trimesh.Trimesh(vertices=verts, faces=[(0, 1, 2), (0, 2, 3)], process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float), material=mat)
    return mesh


def _write(path: Path, parts) -> Path:
    scene = trimesh.Scene()
    for i, part in enumerate(parts):
        scene.add_geometry(part, node_name=f"n{i}", geom_name=f"g{i}")
    path.write_bytes(scene.export(file_type="glb"))
    return path


def _green(image: np.ndarray) -> int:
    """Pixels that are the eyes' green, in a 0..1 or 0..255 picture."""
    a = np.asarray(image, dtype=np.float64)
    a = a * 255 if a.max() <= 1.0 else a
    return int(((np.abs(a[..., :3] - GREEN) < 12).all(axis=-1)).sum())


@pytest.fixture
def eye_picture(tmp_path):
    path = tmp_path / "eye.png"
    Image.new("RGB", (64, 64), GREEN).save(path)
    return path


def _framed_model(tmp_path):
    """A frame-shaped body round an opening, with the eyes' part filling the opening."""
    body = [(-0.5, 0.5, 0.0, 0.4), (-0.5, 0.5, 0.6, 1.0), (-0.5, -0.1, 0.4, 0.6), (0.1, 0.5, 0.4, 0.6)]
    body = trimesh.util.concatenate([_plate(*b, 0.0, "vgac_baked", (200, 40, 40)) for b in body])
    body.visual.material = trimesh.visual.material.PBRMaterial(name="vgac_baked",
                                                              baseColorTexture=Image.new("RGB", (64, 64), (200, 40, 40)))
    return _write(tmp_path / "model.glb", [body, _plate(-0.1, 0.1, 0.4, 0.6, 0.0, "vgac_eyes")])


@pytest.mark.parametrize("with_picture", [True, False])
def test_the_colour_check_draws_the_eyes(tmp_path, eye_picture, with_picture):
    glb = _framed_model(tmp_path)
    base = tmp_path / "base.png"
    Image.new("RGB", (64, 64), (200, 40, 40)).save(base)
    pic = np.zeros((256, 256, 4), np.uint8)
    pic[32:224, 32:224] = (200, 40, 40, 255)
    got = texfidelity.score(glb, Image.fromarray(pic, "RGBA"), base, yaw=0.0, views=False, keep_images=True,
                            eye_base=eye_picture if with_picture else None)
    assert (_green(got["_images"]["render"]) > 100) is with_picture
    assert got["triangles"] == 8 and got["texture_px"] == 64  # the measures stay the body's


def test_the_colour_check_takes_the_eye_picture_from_the_stage(tmp_path, eye_picture, monkeypatch):
    seen = {}
    monkeypatch.setattr(texfidelity, "score", lambda *a, **k: seen.update(k) or {"error": "x"})
    texfidelity.measure_for_stage("m.glb", "p.png", "b.png", eye_base=eye_picture)
    assert seen["eye_base"] == eye_picture


@pytest.mark.parametrize("with_picture", [True, False])
def test_the_described_change_is_drawn_with_the_eyes(tmp_path, monkeypatch, eye_picture, with_picture):
    sc = _setup(tmp_path, monkeypatch, _mask())
    glb = Path(sc.parent.files["glb"])
    tex = Image.new("RGB", (T, T), (128, 128, 128))
    scene = trimesh.load_scene(str(glb), process=False)
    body = next(iter(scene.geometry.values()))
    body.visual.material = trimesh.visual.material.PBRMaterial(name="vgac_baked", baseColorTexture=tex)
    _write(glb, [body, _plate(-0.1, 0.1, 0.45, 0.55, 0.11, "vgac_eyes")])
    if with_picture:
        sc.parent.files["eye_base_color"] = str(eye_picture)
    asyncio.run(describe.run(sc, {}))
    assert (_green(np.asarray(Image.open(sc.version.files["describe_render"]).convert("RGB"))) > 100) is with_picture
    assert sc.metrics["described"]["painted_texels"] > 0


def test_the_shared_model_keeps_a_float_picture_in_its_own_scale(tmp_path, eye_picture):
    glb = _framed_model(tmp_path)
    body = face.load_mesh(glb)
    tex = np.full((64, 64, 3), 0.5)
    mesh, picture = glbparts.whole_model(glb, body, tex, eye_picture)
    assert len(mesh["faces"]) == len(body["faces"]) + 2
    assert picture.max() <= 1.0 and _green(picture) == 64 * 64
