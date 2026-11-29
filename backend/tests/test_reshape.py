"""The Touch up shape brushes save (reshape.py): points moved and loose pieces removed in the clean-up's GLB, with the
texture layout and the picture kept, normals made again, the report measured, and Adjust and Refine refused after it.

The model is a small GLB written here: a box with hard edges (a vertex per face corner) and a small box beside it.
Library lookups in the job test go to the test's own folders.
"""

from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_api import _project_asset, client, fake_execute, wait_job  # noqa: F401  (fixtures)

from vgac import library, paintsave, reshape
from vgac.db import Version, session_factory

IMAGE = b"\x89PNG\r\n\x1a\nnot-decoded-here"
BODY_VERTS = 24


def _box(centre, size):
    """A box as the exporter writes one: four vertices a face, one flat normal a face, its own UV square each."""
    pos, normals, uvs, faces = [], [], [], []
    for axis in range(3):
        for sign in (1, -1):
            n = np.zeros(3)
            n[axis] = sign
            u = np.roll(n, 1) * sign
            v = np.cross(n, u)
            start = len(pos)
            for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                pos.append(np.asarray(centre) + (n + du * u + dv * v) * size / 2)
                normals.append(n)
                uvs.append([(du + 1) / 2, (dv + 1) / 2])
            faces += [[start, start + 1, start + 2], [start, start + 2, start + 3]]
    return np.array(pos), np.array(normals), np.array(uvs), np.array(faces)


def _model():
    a = _box((0, 0.5, 0), 1.0)
    b = _box((2, 0.5, 0), 0.1)
    return (np.concatenate([a[0], b[0]]).astype("<f4"), np.concatenate([a[1], b[1]]).astype("<f4"),
            np.concatenate([a[2], b[2]]).astype("<f4"), np.concatenate([a[3], b[3] + len(a[0])]).astype("<u2"))


def _glb(path: Path) -> Path:
    pos, normals, uvs, faces = _model()
    chunks = [pos.tobytes(), normals.tobytes(), uvs.tobytes(), faces.tobytes(), IMAGE]
    views, binary = [], bytearray()
    for chunk in chunks:
        while len(binary) % 4:
            binary.append(0)
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(chunk)})
        binary += chunk
    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
         "min": pos.min(axis=0).tolist(), "max": pos.max(axis=0).tolist()},
        {"bufferView": 1, "componentType": 5126, "count": len(normals), "type": "VEC3"},
        {"bufferView": 2, "componentType": 5126, "count": len(uvs), "type": "VEC2"},
        {"bufferView": 3, "componentType": 5123, "count": faces.size, "type": "SCALAR"}]
    doc = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": len(binary)}], "bufferViews": views, "accessors": accessors,
           "images": [{"bufferView": 4, "mimeType": "image/png"}], "textures": [{"source": 0}],
           "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
           "nodes": [{"mesh": 0}], "scenes": [{"nodes": [0]}], "scene": 0}
    js = json.dumps(doc).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    while len(binary) % 4:
        binary.append(0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(binary)) + struct.pack("<I", len(js)) + b"JSON" + js
                     + struct.pack("<I", len(binary)) + b"BIN\x00" + bytes(binary))
    return path


def _read(path: Path):
    glb = reshape._Glb(path)
    prim = glb.primitives()[0]
    a = prim["attributes"]
    return (glb.read(a["POSITION"]), glb.read(a["NORMAL"]), glb.read(a["TEXCOORD_0"]), glb.faces(prim), glb)


def _image_of(glb) -> bytes:
    view = glb.json["bufferViews"][glb.json["images"][0]["bufferView"]]
    return glb.bin[view["byteOffset"]:view["byteOffset"] + view["byteLength"]]


def _raise_corner() -> dict:
    """Pull the box's corner (0.5, 1, 0.5) outward. The corner is three vertices (one a face)."""
    pos = _model()[0]
    corner = np.flatnonzero(np.isclose(pos, [0.5, 1.0, 0.5]).all(axis=1))
    assert len(corner) == 3
    to = pos[corner] + [0.1, 0.2, 0.1]
    return {"vertex_count": len(pos), "ids": corner.tolist(), "from": pos[corner].reshape(-1).tolist(), "to": to.reshape(-1).tolist(),
            "removed": []}


def test_a_moved_corner_is_written_with_normals_made_again_and_nothing_else_changed(tmp_path):
    src = _glb(tmp_path / "in.glb")
    counts = reshape.apply(src, tmp_path / "out.glb", reshape.parse({"meshes": [_raise_corner()]}))
    assert counts == {"points_moved": 3, "triangles_removed": 0}
    p0, n0, uv0, f0, g0 = _read(src)
    p1, n1, uv1, f1, g1 = _read(tmp_path / "out.glb")
    assert np.array_equal(uv0, uv1) and np.array_equal(f0, f1) and _image_of(g1) == IMAGE
    ids = _raise_corner()["ids"]
    others = np.ones(len(p0), bool)
    others[ids] = False
    assert np.array_equal(p0[others], p1[others])
    assert np.allclose(p1[ids], p0[ids] + [0.1, 0.2, 0.1])
    assert g1.json["accessors"][g1.primitives()[0]["attributes"]["POSITION"]]["max"][1] == pytest.approx(1.2)
    # Normals: unit, tilted where the corner's faces changed, the loose box's and the bottom face's untouched.
    assert np.allclose(np.linalg.norm(n1, axis=1), 1.0, atol=1e-5)
    assert not np.allclose(n1[ids], n0[ids])
    assert np.array_equal(n1[BODY_VERTS:], n0[BODY_VERTS:])
    bottom = np.flatnonzero((n0[:, 1] == -1) & (np.arange(len(n0)) < BODY_VERTS))
    assert np.array_equal(n1[bottom], n0[bottom])


def test_one_copy_of_a_point_moves_every_copy(tmp_path):
    edit = _raise_corner()
    edit.update(ids=edit["ids"][:1], **{"from": edit["from"][:3], "to": edit["to"][:3]})
    reshape.apply(_glb(tmp_path / "in.glb"), tmp_path / "out.glb", reshape.parse({"meshes": [edit]}))
    pos = _read(tmp_path / "out.glb")[0]
    assert np.isclose(pos, [0.6, 1.2, 0.6]).all(axis=1).sum() == 3


def test_a_loose_piece_is_removed_with_its_points(tmp_path):
    src = _glb(tmp_path / "in.glb")
    blob = list(range(BODY_VERTS, 2 * BODY_VERTS))
    counts = reshape.apply(src, tmp_path / "out.glb", reshape.parse({"meshes": [{"vertex_count": 48, "removed": blob}]}))
    assert counts == {"points_moved": 0, "triangles_removed": 12}
    p0, _n0, uv0, _f0, _g0 = _read(src)
    p1, n1, uv1, f1, g1 = _read(tmp_path / "out.glb")
    assert len(p1) == len(n1) == len(uv1) == BODY_VERTS and len(f1) == 12 and f1.max() == BODY_VERTS - 1
    assert np.array_equal(p1, p0[:BODY_VERTS]) and np.array_equal(uv1, uv0[:BODY_VERTS]) and _image_of(g1) == IMAGE
    m = reshape.measure(tmp_path / "out.glb")
    assert m["triangles"] == 12 and m["vertices"] == 8 and m["boundary_edges"] == 0 and m["non_manifold_edges"] == 0
    assert m["dims_m"] == pytest.approx([1.0, 1.0, 1.0]) and m["min_m"][2] == pytest.approx(0.0)


def test_edits_that_do_not_fit_the_model_are_refused(tmp_path):
    src = _glb(tmp_path / "in.glb")
    out = tmp_path / "out.glb"

    def apply(edit):
        reshape.apply(src, out, reshape.parse({"meshes": [edit]}))

    with pytest.raises(ValueError, match="main body"):
        apply({"vertex_count": 48, "removed": list(range(BODY_VERTS))})
    with pytest.raises(ValueError, match="whole loose pieces"):
        apply({"vertex_count": 48, "removed": [BODY_VERTS]})
    wrong = _raise_corner()
    wrong["from"] = [v + 0.5 for v in wrong["from"]]
    with pytest.raises(ValueError, match="does not belong"):
        apply(wrong)
    with pytest.raises(ValueError, match="does not belong"):
        apply({**_raise_corner(), "vertex_count": 99})
    still = _raise_corner()
    still["to"] = still["from"]
    with pytest.raises(ValueError, match="nothing was changed"):
        apply(still)
    assert not out.exists()


def test_parse_refuses_unreadable_edits():
    for bad in ({}, {"meshes": []}, {"meshes": [{"vertex_count": 4}]}, {"meshes": [{"vertex_count": 4, "ids": [9], "from": [0, 0, 0], "to": [1, 0, 0]}]},
                {"meshes": [{"vertex_count": 4, "ids": [1], "from": [0, 0, 0], "to": [float("nan"), 0, 0]}]},
                {"meshes": [{"vertex_count": 4, "ids": [1], "from": [0, 0, 0], "to": []}]}):
        with pytest.raises(ValueError):
            reshape.parse(bad)


# --- the job -------------------------------------------------------------------------------------------------------


class _Sc:
    def __init__(self, folder: Path, parent, version):
        self.dir, self.parent, self.version = folder, parent, version
        self.settings, self.asset = None, None
        self.metrics: dict = {}
        self.params: dict = {}

    def progress(self, *_a, **_k):
        pass

    def register(self, key, path):
        self.version.files = {**self.version.files, key: str(path)}

    def set_metrics(self, **values):
        self.metrics.update(values)

    def set_params(self, **values):
        self.params.update(values)

    def save(self):
        pass

    async def blender(self, script, args, log_name=None):
        assert script == "reshape_outline.py"
        Path(args[-1]).write_text(json.dumps({"iou_min": 0.99, "region_max": 0.0}), encoding="utf-8")


def test_the_job_makes_a_new_version_and_keeps_the_parent(tmp_path, monkeypatch):
    from vgac.stages import prep

    judged = []

    async def judge(sc):
        judged.append(sc)

    monkeypatch.setattr(prep, "judge", judge)
    monkeypatch.setattr(library, "version_dir", lambda _a, v, _s=None, create=True: tmp_path / v.id)
    monkeypatch.setattr(library, "version_file",
                        lambda v, key, _s=None: Path(v.files[key]) if v.files.get(key) and Path(v.files[key]).is_file() else None)
    glb = _glb(tmp_path / "parent" / "prep.glb")
    report = tmp_path / "parent" / "prep_report.json"
    # A report 8 triangles under the model: a pass after it added some (the separate eyes), and the edit keeps that gap.
    report.write_text(json.dumps({"triangles": 16, "size_axis": "height", "outline": {"iou_min": 0.5, "region_max": 0.1}}), encoding="utf-8")
    rigged = tmp_path / "parent" / "shape_rig.glb"
    rigged.write_bytes(b"old weights")
    before = glb.read_bytes()
    parent = SimpleNamespace(id="parent", stage="prep", files={"glb": str(glb), "report": str(report), "shape_rig": str(rigged)},
                             metrics={"triangles": 20, "painted": True, "paint_strokes": 2, "shaped": True, "head_triangles": 5, "checks": []})
    version = SimpleNamespace(id="child", stage="prep", files={})
    sc = _Sc(tmp_path / "child", parent, version)
    blob = list(range(BODY_VERTS, 2 * BODY_VERTS))
    reshape.write_input(sc.dir, {"meshes": [{"vertex_count": 48, "removed": blob}]})
    asyncio.run(reshape.run(sc, {}))

    assert glb.read_bytes() == before, "the source version is never changed"
    assert "shape_rig" not in version.files and rigged.is_file() and not (sc.dir / "shape_rig.glb").exists()
    new = json.loads(Path(version.files["report"]).read_text(encoding="utf-8"))
    assert new["triangles"] == 4 and new["outline"]["iou_min"] == 0.99 and new["size_extent_m"] == pytest.approx(1.0)
    assert sc.metrics["reshaped"] is True and sc.metrics["reshape_of"] == "parent" and sc.metrics["triangles"] == 8
    assert sc.metrics["head_triangles"] == 5
    assert not {"painted", "paint_strokes", "shaped", "checks"} & set(sc.metrics), "the old geometry's marks are not carried"
    assert not (sc.dir / reshape.INPUT).exists() and judged == [sc]


def test_adjust_and_refine_are_refused_on_a_reshaped_clean_up():
    shaped = SimpleNamespace(stage="prep", metrics={"reshaped": True})
    assert paintsave.refusal(shaped) == paintsave.RESHAPE_REFUSAL
    assert not paintsave.is_painted(shaped), "a rig of the old shape is never reused"


# --- the route -----------------------------------------------------------------------------------------------------


def test_the_route_makes_a_reshape_job_and_refuses_what_does_not_fit(client, fake_execute, settings):
    _project, asset = _project_asset(client, category="prop_rigid")
    with session_factory()() as db:
        prep = Version(asset_id=asset["id"], stage="prep", status="done", selected=True)
        prep.params, prep.metrics, prep.files = {}, {}, {}
        db.add(prep)
        db.commit()
        from vgac.db import Asset

        row = db.get(Asset, asset["id"])
        glb = _glb(library.version_dir(row, prep, settings) / "prep.glb")
        library.register_file(prep, "glb", glb, settings)
        db.commit()
        pid = prep.id
    body = {"meshes": [_raise_corner()]}
    assert client.post(f"/api/versions/{pid}/reshape", json={"meshes": [{**_raise_corner(), "vertex_count": 99}]}).status_code == 400
    assert client.post(f"/api/versions/{pid}/reshape", json={"meshes": []}).status_code == 422
    assert client.post("/api/versions/nope/reshape", json=body).status_code == 404
    r = client.post(f"/api/versions/{pid}/reshape", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["job"]["kind"] == "prep.reshape" and out["version"]["parent_version_id"] == pid
    wait_job(client, out["job"]["id"])
