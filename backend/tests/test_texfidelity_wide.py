"""texfidelity wider fit: a picture drawn from nearly overhead fits with a steep camera, and a
picture with the same outline but none of the model's inner detail is refused by the edge guard."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from vgac import face, texfidelity

TEX = 256


def _texture() -> np.ndarray:
    rng = np.random.default_rng(3)
    noise = face.blur(rng.random((TEX, TEX, 3)), 1.0)
    noise = (noise - noise.min()) / (noise.max() - noise.min())
    stripes = (np.sin(np.arange(TEX) / 5.0)[None, :, None] * 0.5 + 0.5) * np.array([0.9, 0.5, 0.2])
    return np.clip(0.55 * noise + 0.45 * stripes, 0, 1)


def _plate(path, tex: np.ndarray) -> str:
    """A flat seven-sided plate lying on the ground (a lumpy outline with no mirror symmetry), its top textured."""
    import trimesh

    n = 7
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = 0.5 * (1 + 0.25 * np.sin(3 * ang) + 0.1 * np.cos(ang))
    rim = np.stack([r * np.cos(ang), np.zeros(n), -r * np.sin(ang)], axis=1)
    verts = np.vstack([[0, 0, 0], rim])
    faces = np.array([[0, 1 + i, 1 + (i + 1) % n] for i in range(n)])
    uv = np.stack([verts[:, 0] + 0.5, -verts[:, 2] + 0.5], axis=1)
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(face.to_uint8(tex)))
    mesh = trimesh.Trimesh(verts, faces, visual=trimesh.visual.TextureVisuals(uv=uv, material=mat), process=False)
    mesh.export(str(path))
    return str(path)


def _from_above(glb: str, tex: np.ndarray, flat: bool = False) -> np.ndarray:
    """The model drawn from tilt 75 as an RGBA cut-out; flat paints the cut-out one colour (same outline, no detail)."""
    mesh = face.load_mesh(glb)
    cam = face.Camera(target=np.zeros(3), yaw_deg=0, scale=1.6, size=1024, tilt_deg=75.0)
    r = face.render_view(mesh, tex, cam, background=0.0)
    rgb = face.to_uint8(r["image"])
    if flat:
        rgb[:] = (120, 90, 60)
    return np.dstack([rgb, (r["mask"] * 255).astype(np.uint8)])


@pytest.fixture(scope="module")
def plate(tmp_path_factory):
    d = tmp_path_factory.mktemp("wide")
    tex = _texture()
    return _plate(d / "plate.glb", tex), tex


def test_picture_from_overhead_fits_with_a_steep_camera(plate):
    glb, tex = plate
    r = texfidelity.score(glb, _from_above(glb, tex), views=False)
    assert r["fit_ok"], r
    assert r["tilt"] >= 60 and r["silhouette_iou"] > 0.9
    assert r["edge_term"] >= texfidelity.EDGE_MIN


def test_same_outline_without_the_inner_detail_is_refused(plate):
    glb, tex = plate
    r = texfidelity.score(glb, _from_above(glb, tex, flat=True), views=False)
    assert not r["fit_ok"], r
    refused = r["wide_fit_refused"]
    assert refused["silhouette_iou"] > 0.9 and refused["edge_term"] < texfidelity.EDGE_MIN
    checks = texfidelity.fidelity_checks(r)
    assert all("did not match the picture's" in str(c) for c in checks)


def _box(path, tex: np.ndarray) -> str:
    """A box whose faces each show a part of the texture: its outline fits a picture from several turns alike."""
    import trimesh

    tri = np.asarray(trimesh.creation.box((1.0, 1.3, 0.8)).triangles)
    verts = tri.reshape(-1, 3)
    corner = np.array([[0.0, 0.0], [0.3, 0.0], [0.0, 0.3]])
    uv = np.concatenate([corner + [0.33 * (i // 2 % 3), 0.5 * (i // 6)] for i in range(12)])
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(face.to_uint8(tex)))
    trimesh.Trimesh(verts, np.arange(36).reshape(-1, 3), visual=trimesh.visual.TextureVisuals(uv=uv, material=mat), process=False).export(str(path))
    return str(path)


def _drawn(glb: str, tex: np.ndarray, yaw: float, tilt: float = 0.0, lens: float | None = None) -> np.ndarray:
    mesh = face.load_mesh(glb)
    r = face.render_view(mesh, tex, texfidelity._frame_camera(mesh, yaw, 200, 256, tilt, lens), background=0.0)
    return np.dstack([face.to_uint8(r["image"]), (r["mask"] * 255).astype(np.uint8)])


def _flat(pic: np.ndarray) -> np.ndarray:
    out = pic.copy()
    out[..., :3] = (120, 90, 60)
    return out


def _cases(d):
    tex = _texture()
    box, plate = _box(d / "box.glb", tex), _plate(d / "plate.glb", tex)
    return [("several turns fit", box, _drawn(box, tex, 100.0), False), ("a later turn, not square", box, _drawn(box, tex, 225.0)[:, 20:250], True),
            ("wide, agrees", plate, _drawn(plate, tex, 0.0, 75.0), False), ("wide, refused", plate, _flat(_drawn(plate, tex, 0.0, 75.0)), False)]


def _same(a, b) -> bool:
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.tobytes() == b.tobytes()
    return type(a) is type(b) and a == b


def test_only_the_turns_that_fit_best_are_drawn_and_the_answer_is_that_of_drawing_all(tmp_path, monkeypatch):
    """Every turn the search looks at is drawn and compared here, and the shipped rule picks among them."""
    fits, draws, edges = [], [], []
    turn_fit, candidate, edge = texfidelity._turn_fit, texfidelity._front_candidate, texfidelity._edge_term
    monkeypatch.setattr(texfidelity, "_turn_fit", lambda *a: fits.append(turn_fit(*a)) or fits[-1])

    def drawing(*a):
        draws.append(a)
        r = candidate(*a)
        if len(a) == 10:  # the first turn, drawn without a fit made before
            fits.append(r)
        return r

    monkeypatch.setattr(texfidelity, "_front_candidate", drawing)
    monkeypatch.setattr(texfidelity, "_edge_term", lambda *a: edges.append((a[3], edge(*a))) or edges[-1][1])
    seen = set()
    for name, glb, pic, keep in _cases(tmp_path):
        fits.clear(), draws.clear(), edges.clear()
        got = texfidelity.score(glb, pic, views=False, size=256, keep_images=keep)
        mesh, tex = face.load_mesh(glb), texfidelity.load_texture(glb)
        rgb, mask = texfidelity.load_picture(pic)
        texel_m = texfidelity.texels_per_metre(mesh, tex)
        full = [candidate(mesh, tex, rgb, mask, f["yaw"], 256, keep, f["tilt"], f["lens"], texel_m) for f in fits]
        assert [c["silhouette_iou"] for c in full] == [f["silhouette_iou"] for f in fits]
        checked = {id(r): round(e, 4) for r, e in edges}
        good = [i for i, f in enumerate(fits) if not texfidelity._is_wide(f) or checked.get(id(f), 0) >= texfidelity.EDGE_MIN]
        level = [i for i in good if not texfidelity._is_wide(fits[i])] + sorted(
            (i for i in good if texfidelity._is_wide(fits[i])), key=lambda i: -fits[i]["silhouette_iou"])
        top = max(fits[i]["silhouette_iou"] for i in level)
        pool = [i for i in level if fits[i]["silhouette_iou"] >= top - 0.03]
        i = min(pool, key=lambda i: 1e9 if full[i]["delta_e"] is None else full[i]["delta_e"])
        want = dict(full[i])
        if id(fits[i]) in checked:
            want["edge_term"] = checked[id(fits[i])]
        images = want.pop("_images", None)
        want["fit_ok"] = want["silhouette_iou"] >= texfidelity.IOU_FIT_MIN
        assert _same({k: got[k] for k in want}, want) and list(got)[:len(want)] == list(want), name
        assert _same(got.get("_images"), images) if keep else "_images" not in got
        assert [len(a) for a in draws] == [10] + [11] * (len(pool) - (0 in pool)), name
        seen |= {"first in"} if 0 in pool else {"first out"}
        seen |= {"several"} if 1 < len(pool) < len(fits) else set()
        seen |= {"first not best"} if i != pool[0] else set()
        seen |= {"wide"} if "edge_term" in got else set()
        seen |= {"refused"} if "wide_fit_refused" in got else set()
    assert seen == {"several", "first not best", "first in", "first out", "wide", "refused"}


def test_a_fixed_turn_is_drawn_once_and_searched_never(tmp_path, monkeypatch):
    glb = _box(tmp_path / "box.glb", _texture())
    pic = _drawn(glb, _texture(), 30.0)
    fits, draws = [], []
    turn_fit, candidate = texfidelity._turn_fit, texfidelity._front_candidate
    monkeypatch.setattr(texfidelity, "_turn_fit", lambda *a: fits.append(a[2]) or turn_fit(*a))
    monkeypatch.setattr(texfidelity, "_front_candidate", lambda *a: draws.append(a[4]) or candidate(*a))
    for keep in (False, True):
        draws.clear()
        r = texfidelity.score(glb, pic, yaw=-330, views=False, size=256, keep_images=keep)
        assert fits == [] and draws == [30.0] and r["yaw"] == 30.0 and ("_images" in r) == keep


def test_a_turns_fit_is_the_fit_of_its_drawing(tmp_path):
    glb = _box(tmp_path / "box.glb", _texture())
    mesh, tex = face.load_mesh(glb), texfidelity.load_texture(glb)
    rgb, mask = texfidelity.load_picture(_drawn(glb, _texture(), 45.0, 15.0)[40:, 20:])
    for yaw, tilt, lens in ((0.0, 0.0, None), (45.0, 15.0, None), (300.0, 90.0, None), (45.0, 60.0, 50.0)):
        f = texfidelity._turn_fit(mesh, mask, yaw, 256, tilt, lens)
        a = texfidelity._front_candidate(mesh, tex, rgb, mask, yaw, 256, True, tilt, lens, 0.01)
        b = texfidelity._front_candidate(mesh, tex, rgb, mask, yaw, 256, True, tilt, lens, 0.01, f["fit"])
        assert _same(a, b)
        assert (f["yaw"], f["tilt"], f["lens"], f["silhouette_iou"]) == (a["yaw"], a["tilt"], a["lens"], a["silhouette_iou"])


@pytest.mark.parametrize("shape", [(120, 200), (200, 120)])
@pytest.mark.parametrize("lens", [None, 50.0])
def test_the_search_camera_frames_the_picture_by_its_longer_side_and_the_given_lens(shape, lens):
    mesh = {"verts": np.random.default_rng(3).random((20, 3))}
    mask = np.zeros(shape, bool)
    mask[10:61, 20:101] = True
    got = texfidelity._picture_camera(mesh, mask, 45.0, 256, 60.0, lens)
    assert repr(got) == repr(texfidelity._frame_camera(mesh, 45.0, 81 * 256 / 200, 256, 60.0, lens))


def test_the_lens_the_search_settles_on_is_the_lens_that_is_drawn(tmp_path, monkeypatch):
    glb = _plate(tmp_path / "plate.glb", _texture())
    pic = _drawn(glb, _texture(), 0.0, 75.0)
    asked, drawn = [], []

    def turn_fit(mesh, mask, yaw, size, tilt, lens):
        asked.append((yaw, tilt, lens))
        return {"yaw": yaw, "tilt": tilt, "lens": lens, "silhouette_iou": 0.95 if lens == 50.0 else 0.3, "fit": (yaw, tilt, lens)}

    def candidate(mesh, tex, rgb, mask, yaw, size, keep, tilt, lens, texel_m, fit=None):
        if fit is not None:
            drawn.append(((yaw, tilt, lens), fit))
        return {"yaw": yaw, "tilt": tilt, "lens": lens, "silhouette_iou": 0.3 if fit is None else 0.95, "delta_e": 1.0}

    monkeypatch.setattr(texfidelity, "_turn_fit", turn_fit)
    monkeypatch.setattr(texfidelity, "_front_candidate", candidate)
    monkeypatch.setattr(texfidelity, "_edge_term", lambda *a: 1.0)
    r = texfidelity.score(glb, pic, views=False, size=256)
    assert r["lens"] == 50.0 and drawn and all(pose == fit and pose in asked for pose, fit in drawn)
    assert {pose[2] for pose, _ in drawn} == {50.0} and {a[2] for a in asked} == {None, 85.0, 50.0}


def test_the_first_turn_can_win_among_several_and_is_not_drawn_again(tmp_path, monkeypatch):
    glb = _box(tmp_path / "box.glb", _texture())
    asked, drawn = [], []

    def turn_fit(mesh, mask, yaw, size, tilt, lens):
        asked.append(yaw)
        return {"yaw": yaw, "tilt": tilt, "lens": lens, "silhouette_iou": 0.82, "fit": {}}

    def candidate(mesh, tex, rgb, mask, yaw, size, keep, tilt, lens, texel_m, fit=None):
        drawn.append(yaw)
        return {"yaw": yaw, "tilt": tilt, "lens": lens, "silhouette_iou": 0.83, "delta_e": 1.0 + (fit is not None)}

    monkeypatch.setattr(texfidelity, "_turn_fit", turn_fit)
    monkeypatch.setattr(texfidelity, "_front_candidate", candidate)
    monkeypatch.setattr(texfidelity, "_edge_term", lambda *a: 0.0)
    r = texfidelity.score(glb, _drawn(glb, _texture(), 30.0), views=False, size=256)
    assert r["yaw"] == 0.0 and drawn.count(0.0) == 1 and len(drawn) > 1
    assert 330.0 in asked and 345.0 in asked and all(0 <= y < 360 for y in asked)
