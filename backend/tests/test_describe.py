"""Describe a change (describe.py): the model is drawn from the person's view, the edit is kept inside the mark and
projected back, and only marked texels that the camera sees change. The picture editor is replaced by a plain red
picture, so every change on the texture is the projection's own.

The model is a small GLB written here: a square facing the front (its texture on the left half) and one facing the back
(the right half).
"""

from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from PIL import Image
from test_api import _project_asset, client, fake_execute, wait_job  # noqa: F401  (fixtures)

from vgac import describe, imaging, library, paintsave
from vgac.db import Asset, Version, session_factory

T = 256
GREY = 128
FRONT_VIEW = [0.0, 0.0, -1.0]  # from the eye into the model: the camera stands at +Z


def _model(path: Path, picture: Image.Image) -> Path:
    corners = [(-0.5, 0.0), (0.5, 0.0), (0.5, 1.0), (-0.5, 1.0)]
    verts = [(x, y, 0.1) for x, y in corners] + [(-x, y, -0.1) for x, y in corners]
    uv = [(0.02, 0.02), (0.48, 0.02), (0.48, 0.98), (0.02, 0.98),
          (0.52, 0.02), (0.98, 0.02), (0.98, 0.98), (0.52, 0.98)]
    faces = [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7)]
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=picture)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False,
                           visual=trimesh.visual.TextureVisuals(uv=np.array(uv), material=material))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(mesh.export(file_type="glb"))
    return path


def _mask() -> np.ndarray:
    """A patch in the middle of the front square and one in the middle of the back square (rows as the picture)."""
    m = np.zeros((T, T), dtype=bool)
    m[96:160, 40:88] = True
    m[96:160, 168:216] = True
    return m


def _png(mask: np.ndarray) -> bytes:
    out = io.BytesIO()
    Image.fromarray((mask * 255).astype(np.uint8), "L").save(out, "PNG")
    return out.getvalue()


class _Sc:
    def __init__(self, folder: Path, parent, version):
        self.dir, self.parent, self.version = folder, parent, version
        self.settings, self.asset = None, SimpleNamespace(category="prop_rigid")
        self.ctx = SimpleNamespace(instance="b", clients={"b": object()})
        self.metrics: dict = {}
        self.params: dict = {}
        self.prompts: list[str] = []

    def progress(self, *_a, **_k):
        pass

    def register(self, key, path):
        self.version.files = {**self.version.files, key: str(path)}

    def file(self, key):
        return Path(self.version.files[key]) if self.version.files.get(key) else None

    def set_metrics(self, **values):
        self.metrics.update(values)

    def set_params(self, **values):
        self.params.update(values)

    def save(self):
        pass

    def use_model(self, _model_id):
        pass

    def record_cards(self):
        pass

    def prefix(self, tag=""):
        return f"vgac/test/{tag}"

    async def stage_input(self, _path, name, _instance=None):
        return name

    async def comfy(self, graph, **_kw):
        self.prompts.append(graph["pos"]["inputs"]["prompt"])
        return {}

    async def download_image(self, _entry, _node, dest, _instance=None):
        Image.new("RGB", (describe.PICTURE_SIZE, describe.PICTURE_SIZE), (220, 20, 20)).save(dest)
        return dest


def _setup(tmp_path, monkeypatch, mask: np.ndarray, relief: bool = False) -> _Sc:
    monkeypatch.setattr(library, "version_dir", lambda _a, v, _s=None, create=True: tmp_path / v.id)
    monkeypatch.setattr(library, "version_file",
                        lambda v, key, _s=None: Path(v.files[key]) if v.files.get(key) and Path(v.files[key]).is_file() else None)
    folder = tmp_path / "parent"
    folder.mkdir()
    base = folder / "base_color.png"
    Image.new("RGB", (T, T), (GREY, GREY, GREY)).save(base)
    glb = _model(folder / "prep.glb", Image.open(base).copy())
    parent = SimpleNamespace(id="parent", stage="prep", files={"glb": str(glb), "base_color": str(base)}, metrics={"triangles": 4})
    sc = _Sc(tmp_path / "child", parent, SimpleNamespace(id="child000", stage="prep", files={}))
    describe.write_inputs(sc.dir, _png(mask), "make it red", FRONT_VIEW, relief, 5)
    return sc


def test_a_marked_edit_lands_only_on_the_marked_texels_the_camera_sees(tmp_path, monkeypatch):
    mask = _mask()
    sc = _setup(tmp_path, monkeypatch, mask)
    asyncio.run(describe.run(sc, {}))

    new = np.asarray(Image.open(sc.version.files["base_color"]).convert("RGB")).astype(int)
    changed = (np.abs(new - GREY) > 2).any(axis=-1)
    island = imaging.rasterise_uv(imaging.load_uv_mesh(sc.parent.files["glb"]), T)["labels"] > 0
    assert not (changed & island & ~mask).any(), "no texel outside the mark changes"
    assert (new[112:144, 52:76] == [220, 20, 20]).all(), "the middle of the seen patch takes the edit"
    assert not changed[:, 128:].any(), "the marked patch facing away stays as it was"
    assert changed[:, :128].sum() > 0.8 * mask[:, :128].sum()
    assert sc.prompts == [f"make it red. {describe.KEEP_WORDS}"]
    assert sc.metrics["painted"] is True and sc.metrics["described"]["instruction"] == "make it red"
    assert sc.metrics["described"]["relief"] == {"asked": False, "made": False}
    assert sc.version.files["glb"] != sc.parent.files["glb"] and Path(sc.parent.files["glb"]).is_file()
    assert np.asarray(Image.open(sc.parent.files["base_color"])).min() == GREY, "the source version is never changed"
    left = {describe.MASK_INPUT, describe.REQUEST_INPUT, paintsave.PAINT_INPUT, paintsave.PAINT_MASK_INPUT}
    assert not [n for n in left if (sc.dir / n).exists()]


def test_a_mark_that_is_not_seen_fails_before_the_card_is_asked(tmp_path, monkeypatch):
    mask = _mask()
    mask[:, :128] = False
    sc = _setup(tmp_path, monkeypatch, mask)
    with pytest.raises(ValueError, match="seen well"):
        asyncio.run(describe.run(sc, {}))
    assert not sc.prompts and "base_color" not in sc.version.files


def test_a_mark_seen_at_a_slant_has_the_camera_tipped_toward_it():
    up = np.tile([0.0, 1.0, 0.0], (4, 1))
    low = np.array([0.0, np.sin(np.radians(20)), np.cos(np.radians(20))])  # 70 degrees off the surface
    back = describe.square_on(up, low)
    assert np.isclose(np.degrees(np.arccos(back[1])), describe.FACE_MAX_DEG)
    assert np.isclose(back[0], 0.0) and back[2] > 0, "the person's turn is kept"
    near = np.array([0.0, np.cos(np.radians(20)), np.sin(np.radians(20))])
    assert (describe.square_on(up, near) == near).all()
    around = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 0, 1.0], [0, 0, -1.0]])
    assert (describe.square_on(around, low) == low).all()


def test_raised_detail_says_why_when_the_model_has_no_bump_picture(tmp_path, monkeypatch):
    sc = _setup(tmp_path, monkeypatch, _mask(), relief=True)
    asyncio.run(describe.run(sc, {}))
    relief = sc.metrics["described"]["relief"]
    assert relief["made"] is False and "no bump picture" in relief["reason"]


def test_a_described_change_is_never_kept_by_the_job(tmp_path, monkeypatch):
    # The person presses "Yes, keep it" on the new version; the job must not keep it or the parent's kept mark.
    sc = _setup(tmp_path, monkeypatch, _mask())
    calls: list[str] = []
    monkeypatch.setattr(paintsave, "_keep_if_parent_kept", lambda _sc, parent: calls.append(parent.id))
    asyncio.run(describe.run(sc, {}))
    assert calls == [], "the version waits for the person's yes"


def test_a_described_change_with_raised_detail_is_not_kept_by_the_job(tmp_path, monkeypatch):
    def run(folder: Path, fail: bool) -> list[str]:
        folder.mkdir()
        sc = _setup(folder, monkeypatch, _mask(), relief=True)
        normal = folder / "parent" / "normal.png"
        Image.new("RGB", (T, T), (128, 128, 255)).save(normal)
        sc.parent.files["normal"] = str(normal)
        steps: list[str] = []

        def bumps(flat, *_a):
            steps.append("raised detail")
            if fail:
                raise RuntimeError("no bumps")
            return flat

        monkeypatch.setattr(describe, "relief_normal", bumps)
        monkeypatch.setattr(paintsave, "_keep_if_parent_kept", lambda _sc, parent: steps.append(f"keep {parent.id}"))
        if fail:
            with pytest.raises(RuntimeError):
                asyncio.run(describe.run(sc, {}))
        else:
            asyncio.run(describe.run(sc, {}))
        return steps

    assert run(tmp_path / "fails", fail=True) == ["raised detail"]
    assert run(tmp_path / "works", fail=False) == ["raised detail"]


def test_raised_detail_tilts_the_bump_picture_only_where_the_edit_landed():
    size = 64
    rows, cols = np.mgrid[16:48, 16:48]
    texel = (rows * size + cols).ravel()
    found = {"texel": texel, "sp": np.stack([cols.ravel() + 0.5, rows.ravel() + 0.5], 1), "alpha": np.ones(texel.size)}
    flat = np.zeros((size, size, 3), np.uint8)
    flat[:] = (128, 128, 255)
    upright = np.zeros((size, size, 3))
    upright[:, 30:34] = 1.0  # a bright bar down the picture: the surface rises towards it from both sides
    out = describe.relief_normal(flat, upright, found, size)
    assert out[32, 29, 0] < 120 and out[32, 34, 0] > 136
    across = np.zeros((size, size, 3))
    across[30:34, :] = 1.0  # a bar across: +Y of the map is up the picture
    out = describe.relief_normal(flat, across, found, size)
    assert out[29, 32, 1] > 136 and out[34, 32, 1] < 120
    outside = np.ones((size, size), bool)
    outside[16:48, 16:48] = False
    assert (out[outside] == flat[outside]).all()


def test_the_request_is_checked():
    assert describe.check_request("  add rivets  ", [0, 0, -2]) == ("add rivets", [0.0, 0.0, -1.0])
    for text, view in (("   ", [0, 0, -1]), ("x" * 600, [0, 0, -1]), ("x", [0, 0, 0]), ("x", [float("nan"), 0, 1])):
        with pytest.raises(ValueError):
            describe.check_request(text, view)
    with pytest.raises(ValueError, match="Nothing is marked"):
        describe.read_mask(_png(np.zeros((T, T), bool)), (T, T))
    with pytest.raises(ValueError, match="does not match"):
        describe.read_mask(_png(_mask()), (512, 512))


def test_the_route_queues_the_job_on_a_picture_card_and_refuses_what_does_not_fit(client, fake_execute, settings):
    _project, asset = _project_asset(client, category="prop_rigid")
    with session_factory()() as db:
        prep = Version(asset_id=asset["id"], stage="prep", status="done", selected=True)
        prep.params, prep.metrics, prep.files = {}, {}, {}
        db.add(prep)
        db.commit()
        row = db.get(Asset, asset["id"])
        folder = library.version_dir(row, prep, settings)
        folder.mkdir(parents=True, exist_ok=True)
        base = folder / "base_color.png"
        Image.new("RGB", (T, T), (GREY, GREY, GREY)).save(base)
        glb = _model(folder / "prep.glb", Image.open(base).copy())
        library.register_file(prep, "glb", glb, settings)
        library.register_file(prep, "base_color", base, settings)
        db.commit()
        pid = prep.id
    body = {"instruction": "add gold trim", "mask_png": base64.b64encode(_png(_mask())).decode(), "view": FRONT_VIEW}
    for bad in ({"mask_png": base64.b64encode(_png(np.zeros((T, T), bool))).decode()},
                {"mask_png": base64.b64encode(b"not a picture").decode()}, {"view": [0, 0, 0]}, {"instruction": "   "}):
        assert client.post(f"/api/versions/{pid}/describe", json={**body, **bad}).status_code == 400, bad
    assert client.post(f"/api/versions/{pid}/describe", json={**body, "instruction": ""}).status_code == 422
    assert client.post("/api/versions/nope/describe", json=body).status_code == 404
    r = client.post(f"/api/versions/{pid}/describe", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["job"]["kind"] == "prep.describe" and out["job"]["instance"] == "b"
    assert out["version"]["parent_version_id"] == pid and out["version"]["stage"] == "prep"
    assert wait_job(client, out["job"]["id"])["status"] == "done"
    assert fake_execute[-1]["payload"]["op"] == "describe"


def test_the_dispatcher_sends_the_describe_op_to_this_module():
    source = (Path(describe.__file__).parent / "stages" / "__init__.py").read_text(encoding="utf-8")
    assert 'op == "describe"' in source and "await describe.run(sc, params)" in source
