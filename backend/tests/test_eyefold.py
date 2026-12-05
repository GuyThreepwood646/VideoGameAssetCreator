"""Folding a skin tag by the eyes into the face (vgac/eyefold.py), on a synthetic GLB: a flat face with a raised block
beside an eye, painted hair with skin between it and the scalp (what hair_grows_from_skin flags). The face finding and
the eye points are stood in for (the head view is rendered straight on); the fold, the paint and the file writing are
the real ones."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vgac import eyefold, eyehair, face, glbparts, srcproject

SKIN = np.array([0.80, 0.62, 0.50])
HAIR = np.array([0.08, 0.06, 0.05])
STEP = 0.0025
X0, X1, Y0, Y1 = -0.1, 0.1, 1.6, 1.8
EYES_3D = [(-0.03, 1.69), (0.03, 1.69)]
TAG = (-0.06, -0.0525, 1.68, 1.70)  # x0, x1, y0, y1 of the raised block: beside the eye, within the check's reach
RAISE = 0.012
FLAP = (-0.055, -0.0475, 1.675, 1.77)  # a strip hanging from the scalp down the temple, round the eye's outer corner
CAM = face.Camera(target=np.array([0.0, 1.69, 0.0]), yaw_deg=0.0, scale=0.3, size=512)
T = 256


def grid(tag: bool, flap: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = np.arange(X0, X1 + 1e-9, STEP)
    ys = np.arange(Y0, Y1 + 1e-9, STEP)
    X, Y = np.meshgrid(xs, ys)
    Z = np.zeros_like(X)
    if tag:
        Z[(X >= TAG[0]) & (X <= TAG[1]) & (Y >= TAG[2]) & (Y <= TAG[3])] = RAISE
    if flap:
        Z[(X >= FLAP[0]) & (X <= FLAP[1]) & (Y >= FLAP[2]) & (Y <= FLAP[3])] = flap
    verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    nx = len(xs)
    faces = []
    for j in range(len(ys) - 1):
        for i in range(nx - 1):
            a = j * nx + i
            faces += [(a, a + 1, a + nx + 1), (a, a + nx + 1, a + nx)]
    # a far, small triangle so the model is a standing figure's height (the measure scales it to that)
    n = len(verts)
    verts = np.vstack([verts, [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]]])
    faces.append((n, n + 1, n + 2))
    uv = np.stack([(verts[:, 0] - X0) / (X1 - X0), (verts[:, 1] - Y0) / (Y1 - Y0)], axis=1)
    return verts, np.asarray(faces, dtype=np.int64), np.clip(uv, 0, 1)


def head_picture(tag_hair: bool, flap: bool = False) -> np.ndarray:
    """Skin, a scalp of hair at the top, the raised block painted hair (when tag_hair), skin between it and the scalp."""
    img = np.tile(SKIN, (T, T, 1))
    rows = np.arange(T)[:, None] + 0.5
    cols = np.arange(T)[None, :] + 0.5
    y = Y1 - rows / T * (Y1 - Y0)
    x = X0 + cols / T * (X1 - X0)
    img[(y >= 1.77) & np.ones_like(x, dtype=bool)] = HAIR
    if tag_hair:
        img[(x >= TAG[0] - 0.003) & (x <= TAG[1] + 0.003) & (y >= TAG[2] - 0.003) & (y <= TAG[3] + 0.003)] = HAIR
    if flap:
        img[(x >= FLAP[0] - 0.003) & (x <= FLAP[1] + 0.003) & (y >= FLAP[2] - 0.003)] = HAIR
    return img


def png(arr: np.ndarray, grey: bool = False) -> bytes:
    b = io.BytesIO()
    a = (np.clip(arr, 0, 1) * 255).round().astype(np.uint8)
    Image.fromarray(a, "L" if grey else "RGB").save(b, format="PNG")
    return b.getvalue()


def write_glb(path: Path, parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]], pictures: list[np.ndarray]) -> None:
    """parts: (verts, faces, uv as trimesh loads it, material); one material per picture, with base colour,
    metallic-roughness, normal and occlusion images."""
    j: dict = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": []}], "nodes": [], "meshes": [], "materials": [],
               "textures": [], "images": [], "accessors": [], "bufferViews": [], "buffers": [{"byteLength": 0}]}
    blob = bytearray()

    def view(data: bytes) -> int:
        while len(blob) % 4:
            blob.append(0)
        j["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob.extend(data)
        return len(j["bufferViews"]) - 1

    def acc(arr: np.ndarray, ctype: int, typ: str, minmax: bool = False) -> int:
        a = {"bufferView": view(arr.tobytes()), "componentType": ctype, "count": int(len(arr)), "type": typ}
        if minmax:
            a["min"] = arr.min(axis=0).astype(float).tolist()
            a["max"] = arr.max(axis=0).astype(float).tolist()
        j["accessors"].append(a)
        return len(j["accessors"]) - 1

    def image(data: bytes) -> dict:
        j["images"].append({"bufferView": view(data), "mimeType": "image/png"})
        j["textures"].append({"source": len(j["images"]) - 1})
        return {"index": len(j["textures"]) - 1}

    for pic in pictures:
        mr = np.zeros((T, T, 3))
        mr[..., 1] = 0.6
        mr[..., 2] = 1.0
        j["materials"].append({"pbrMetallicRoughness": {"baseColorTexture": image(png(pic)), "metallicRoughnessTexture": image(png(mr))},
                               "normalTexture": image(png(np.tile([0.5, 0.5, 1.0], (T, T, 1)) * 0.9)),
                               "occlusionTexture": image(png(np.full((T, T, 3), 0.7)))})
    for verts, faces, uv, mat in parts:
        gl_uv = np.stack([uv[:, 0], 1.0 - uv[:, 1]], axis=1).astype(np.float32)
        prim = {"attributes": {"POSITION": acc(verts.astype(np.float32), 5126, "VEC3", True),
                               "NORMAL": acc(np.tile([0, 0, 1], (len(verts), 1)).astype(np.float32), 5126, "VEC3"),
                               "TEXCOORD_0": acc(gl_uv, 5126, "VEC2")},
                "indices": acc(faces.astype(np.uint32).ravel(), 5125, "SCALAR"), "material": mat}
        j["meshes"].append({"primitives": [prim]})
        j["nodes"].append({"mesh": len(j["meshes"]) - 1})
        j["scenes"][0]["nodes"].append(len(j["nodes"]) - 1)
    j["buffers"][0]["byteLength"] = len(blob)
    glbparts.write({"json": j, "bin": blob}, path)


def maps_for(folder: Path, pic: np.ndarray) -> dict[str, Path]:
    out = {"base_color": pic, "metallic": np.ones((T, T)), "roughness": np.full((T, T), 0.6),
           "normal": np.tile([0.5, 0.5, 1.0], (T, T, 1)) * 0.9, "ao": np.full((T, T), 0.7)}
    files = {}
    for k, a in out.items():
        p = folder / f"{k}.png"
        p.write_bytes(png(a, grey=a.ndim == 2))
        files[k] = p
    return files


@pytest.fixture
def stand_in(monkeypatch):
    """The face finding, hair colour and eye points stood in for: the head view straight on, as the real code renders it."""
    from vgac import facemarks

    def zone(mesh, tex, yaw, size=1024):
        view = face.render_view(mesh, tex, CAM)
        p, _ = CAM.project(np.array([[0.0, 1.64, 0.0]]))
        return {"found": True, "view": view, "cam": CAM, "info": {"skin": face.to_lab(SKIN[None, None])[0, 0].tolist(),
                                                                   "nose": (float(p[0, 0]), float(p[0, 1]))}}

    monkeypatch.setattr(srcproject, "face_zone", zone)
    monkeypatch.setattr(face, "hair_and_skin", lambda *a, **k: {"hair_lab": face.to_lab(HAIR[None, None])[0, 0]})
    monkeypatch.setattr(facemarks, "use_local", lambda: None)
    monkeypatch.setattr(facemarks, "done_local", lambda tok: None)

    def points(image):
        # the eye points in the view: the stand-in camera sees the scaled model, which the 1.8 m figure equals
        p, _ = CAM.project(np.array([[x, y, 0.0] for x, y in EYES_3D]) + scaled_shift())
        return {"eyes": p.tolist()}

    monkeypatch.setattr(facemarks, "points", points)


def scaled_shift() -> np.ndarray:
    """Where the measure's scaling (eyefold._scaled: x and z about the middle, y from the feet, to 1.8 m) moves a point
    of the synthetic model: it is 1.8 m tall already, its middle x is 0 and its z middle is half the raise or 0."""
    return np.zeros(3)


def head(tmp_path: Path, tag: bool, tag_hair: bool, extra_part: bool = False, flap: float = 0.0) -> tuple[Path, dict[str, Path]]:
    verts, faces, uv = grid(tag, flap)
    pic = head_picture(tag_hair, bool(flap))
    parts = [(verts, faces, uv, 0)]
    pics = [pic]
    if extra_part:
        bv = np.array([[-0.05, 0.5, 0.0], [0.05, 0.5, 0.0], [0.05, 0.6, 0.0], [-0.05, 0.6, 0.0]])  # centred: the model's middle stays put
        parts.append((bv, np.array([[0, 1, 2], [0, 2, 3]]), np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float), 1))
        pics.append(np.tile([0.2, 0.3, 0.9], (T, T, 1)))
    g = tmp_path / "prep.glb"
    write_glb(g, parts, pics)
    mdir = tmp_path / "maps"
    mdir.mkdir()
    return g, maps_for(mdir, pic)


def check_value(glb: Path) -> float:
    doc = glbparts.read(glb)
    ps = glbparts.parts(doc)
    whole = glbparts.model(doc, ps)
    mesh, _, _ = eyefold._scaled(whole["mesh"])
    return eyefold.look(mesh, whole["picture"], 0.0)["value"]


def test_one_part_reads_as_trimesh_loads_it(tmp_path):
    g, _ = head(tmp_path, True, True)
    doc = glbparts.read(g)
    ps = glbparts.parts(doc)
    m = face.load_mesh(g)
    whole = glbparts.model(doc, ps)
    assert np.allclose(whole["mesh"]["verts"], m["verts"]) and np.array_equal(whole["mesh"]["faces"], m["faces"])
    assert np.allclose(whole["mesh"]["uv"], m["uv"])


def test_a_planted_tag_is_folded_to_nothing(tmp_path, stand_in):
    g, maps = head(tmp_path, True, True)
    assert check_value(g) > eyehair.LIMIT
    res = eyefold.run(g, maps, 0.0, tmp_path / "fold")
    rec = res["record"]
    assert rec["ran"] and rec["value_before"] > eyehair.LIMIT and rec["value_after"] <= eyehair.LIMIT, rec
    assert check_value(g) <= eyehair.LIMIT
    verts = glbparts.parts(glbparts.read(g))[0]["local"]
    x, y = verts[:, 0], verts[:, 1]
    block = (x >= TAG[0]) & (x <= TAG[1]) & (y >= TAG[2]) & (y <= TAG[3])
    assert np.abs(verts[block, 2]).max() < 1e-4  # back on the face
    assert set(res["files"]) == {"base_color", "metallic", "roughness", "normal", "ao"}
    painted = face.read_rgb(res["files"]["base_color"])
    u = ((TAG[0] + TAG[1]) / 2 - X0) / (X1 - X0)
    v = ((TAG[2] + TAG[3]) / 2 - Y0) / (Y1 - Y0)
    assert np.abs(painted[int((1 - v) * T), int(u * T)] - SKIN).max() < 0.08  # skin, not hair
    assert np.asarray(Image.open(res["files"]["metallic"]))[int((1 - v) * T), int(u * T)] == 0


def test_no_open_edges_or_slivers_are_added(tmp_path, stand_in):
    g, maps = head(tmp_path, True, True)
    before = glbparts.parts(glbparts.read(g))[0]
    res = eyefold.run(g, maps, 0.0, tmp_path / "fold")
    after = glbparts.parts(glbparts.read(g))[0]
    wid = eyefold.weld(before["local"])
    every = np.ones(len(before["faces"]), dtype=bool)
    b = eyefold.mesh_faults(before["local"], before["faces"], wid, every)
    a = eyefold.mesh_faults(after["local"], after["faces"], wid, every)
    assert res["record"]["ran"]
    assert a["open_edges"] <= b["open_edges"] and a["slivers"] <= b["slivers"], (b, a)


@pytest.mark.parametrize("tag,tag_hair", [(False, False), (True, False), (False, True)])
def test_a_model_it_does_not_flag_is_left_byte_for_byte(tmp_path, stand_in, tag, tag_hair):
    """No raised block; a raised block painted skin (nothing grows out of the skin); hair painted flat on the face."""
    g, maps = head(tmp_path, tag, tag_hair)
    keep = {p: p.read_bytes() for p in [g, *maps.values()]}
    res = eyefold.run(g, maps, 0.0, tmp_path / "fold")
    assert not res["record"]["ran"] and res["files"] == {}
    assert all(p.read_bytes() == b for p, b in keep.items())
    assert not (tmp_path / "fold").exists()


def test_the_other_parts_keep_their_bytes(tmp_path, stand_in):
    g, maps = head(tmp_path, True, True, extra_part=True)
    doc0 = glbparts.read(g)
    other0 = glbparts.parts(doc0)[1]
    j0 = doc0["json"]

    def raw(doc, acc):
        a = doc["json"]["accessors"][acc]
        v = doc["json"]["bufferViews"][a["bufferView"]]
        return bytes(doc["bin"][v["byteOffset"]: v["byteOffset"] + v["byteLength"]])

    def image_bytes(doc, mat):
        jj = doc["json"]
        out = []
        m = jj["materials"][mat]
        for info in (m["pbrMetallicRoughness"]["baseColorTexture"], m["pbrMetallicRoughness"]["metallicRoughnessTexture"],
                     m["normalTexture"], m["occlusionTexture"]):
            im = jj["images"][jj["textures"][info["index"]]["source"]]
            v = jj["bufferViews"][im["bufferView"]]
            out.append(bytes(doc["bin"][v["byteOffset"]: v["byteOffset"] + v["byteLength"]]))
        return out

    keep_geo = [raw(doc0, other0[k]) for k in ("position", "normal")] + [raw(doc0, j0["meshes"][1]["primitives"][0]["indices"])]
    keep_img = image_bytes(doc0, 1)
    res = eyefold.run(g, maps, 0.0, tmp_path / "fold")
    assert res["record"]["ran"] and res["record"]["value_after"] <= eyehair.LIMIT, json.dumps(res["record"], default=str)
    doc1 = glbparts.read(g)
    other1 = glbparts.parts(doc1)[1]
    assert [raw(doc1, other1[k]) for k in ("position", "normal")] + [raw(doc1, doc1["json"]["meshes"][1]["primitives"][0]["indices"])] == keep_geo
    assert image_bytes(doc1, 1) == keep_img
    assert json.dumps(doc1["json"]["materials"][1], sort_keys=True) == json.dumps(j0["materials"][1], sort_keys=True)


def test_a_failure_leaves_the_model_as_it_was(tmp_path, stand_in, monkeypatch):
    g, maps = head(tmp_path, True, True)
    keep = g.read_bytes()

    def boom(*a, **k):
        raise RuntimeError("paint failed")

    monkeypatch.setattr(eyefold, "paint_maps", boom)
    res = eyefold.run(g, maps, 0.0, tmp_path / "fold")
    assert res["record"]["reason"] == "error" and g.read_bytes() == keep


def test_the_check_reads_a_model_with_several_parts(tmp_path, stand_in):
    g, maps = head(tmp_path, True, True, extra_part=True)
    rec = eyehair.measure(g, maps["base_color"], 0.0)
    assert rec is not None and rec["value"] > eyehair.LIMIT


def test_a_hair_flap_lying_round_the_eye_corner_is_folded(tmp_path, stand_in):
    """Hair joined to the scalp (the check does not flag it), lying close on the temple down past the eye line."""
    g, maps = head(tmp_path, False, False, flap=0.008)
    assert check_value(g) <= eyehair.LIMIT
    res = eyefold.run(g, maps, 0.0, tmp_path / "fold")
    rec = res["record"]
    assert rec["ran"] and rec.get("flap"), rec
    verts = glbparts.parts(glbparts.read(g))[0]["local"]
    x, y = verts[:, 0], verts[:, 1]
    low = (x >= FLAP[0]) & (x <= FLAP[1]) & (y >= FLAP[2]) & (y <= 1.70)
    assert np.abs(verts[low, 2]).mean() < 0.5 * 0.008  # the part by the eye lies down; the eye opening's rim stays put


@pytest.mark.parametrize("raise_m", [0.02])
def test_a_lock_hanging_clear_of_the_face_is_left_alone(tmp_path, stand_in, raise_m):
    g, maps = head(tmp_path, False, False, flap=raise_m)
    keep = {q: q.read_bytes() for q in [g, *maps.values()]}
    res = eyefold.run(g, maps, 0.0, tmp_path / "fold")
    assert not res["record"]["ran"] and res["files"] == {}
    assert all(q.read_bytes() == b for q, b in keep.items())
