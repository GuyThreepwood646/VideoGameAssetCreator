"""The head built on its own (vgac/headgraft.py, stages/mesh.py _head_build, docs/HEAD-BUILD-PLAN.md)."""
from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from PIL import Image

from vgac import guidance, headgraft, jobs, reference
from vgac.stages import mesh as mesh_stage

KNIGHT = Path(__file__).resolve().parents[2] / "bakeoff" / "out" / "texture_trials"


# --- when it runs -----------------------------------------------------------------------------------------------
def test_wanted_only_for_people_on_the_bald_route_with_trellis():
    on = {"head_build": True}
    assert headgraft.wanted("humanoid", on, True, "trellis")
    assert not headgraft.wanted("humanoid", on, False, "trellis")  # hair built with the model: tight crops came out flat
    assert not headgraft.wanted("quadruped", on, True, "trellis")
    assert not headgraft.wanted("humanoid", on, True, "hy3d")


def test_head_build_is_off_unless_turned_on():
    for params in ({}, {"head_build": None}, {"head_build": False}):
        assert not headgraft.wanted("humanoid", params, True, "trellis")
        assert not headgraft.wanted("humanoid", params, False, "trellis", "pixal3d")
    assert reference.stage_defaults("mesh").get("head_build") is None


def test_wanted_with_the_four_view_builder_keeps_the_hair():
    on = {"head_build": True}
    assert headgraft.wanted("humanoid", on, False, "trellis", "pixal3d")  # hair built with the head, from four views
    assert not headgraft.wanted("humanoid", on, False, "trellis", "trellis2")  # one haired crop built flat
    assert not headgraft.wanted("quadruped", on, False, "trellis", "pixal3d")


def test_crop_share_defaults_and_bounds():
    assert headgraft.crop_share({}) == headgraft.CROP_SHARE
    assert headgraft.crop_share({"head_crop": 0.05}) == headgraft.CROP_RANGE[0]
    assert headgraft.crop_share({"head_crop": "0.9"}) == headgraft.CROP_RANGE[1]
    assert headgraft.crop_share({"head_crop": "abc"}) == headgraft.CROP_SHARE


# --- the crop ---------------------------------------------------------------------------------------------------
def _figure(path: Path, w: int = 400, h: int = 800) -> Path:
    """A standing figure on a clear background: a round head at the top, a wide body below."""
    a = np.zeros((h, w, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    head = (xx - 240) ** 2 + (yy - 120) ** 2 < 60 ** 2  # off centre on purpose: the crop follows the head
    body = (np.abs(xx - 240) < 120) & (yy > 170) & (yy < 780)
    a[head | body] = (200, 170, 150, 255)
    Image.fromarray(a, "RGBA").save(path)
    return path


def test_crop_frames_the_head_with_a_clear_background(tmp_path):
    rec = headgraft.crop(_figure(tmp_path / "bald.png"), tmp_path / "head.png", 0.26)
    out = np.asarray(Image.open(tmp_path / "head.png"))
    assert out.shape == (1024, 1024, 4)
    alpha = out[..., 3] > 127
    assert alpha.mean() > 0.2 and not alpha[:20].any()  # the figure fills it, a little room above the head
    assert (out[~alpha][:, :3] == 0).all()  # fully clear: the builder builds whatever is not
    cols = np.where(alpha[:300].any(axis=0))[0]
    assert abs((cols[0] + cols[-1]) / 2 - 512) < 40  # centred on the head, not on the picture
    assert rec["share"] == 0.26


def test_crop_refuses_a_picture_without_a_figure(tmp_path):
    Image.new("RGBA", (64, 64), (0, 0, 0, 0)).save(tmp_path / "empty.png")
    with pytest.raises(ValueError):
        headgraft.crop(tmp_path / "empty.png", tmp_path / "out.png")


def _standing(path: Path, width: int, arms: bool, top: int = 100, height: int = 800) -> Path:
    """A figure seen from one side, all views at one scale: a head 120 across, then a body `width` across, with arms
    straight out at shoulder height when `arms` (a T pose seen from the front)."""
    a = np.zeros((1024, 1024, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:1024, 0:1024]
    head = (xx - 500) ** 2 + (yy - (top + 60)) ** 2 < 60 ** 2
    body = (np.abs(xx - 500) < width // 2) & (yy > top + 120) & (yy < top + height)
    mask = head | body
    if arms:
        mask |= (np.abs(yy - (top + 150)) < 15) & (np.abs(xx - 500) < 480)
    a[mask] = (200, 170, 150, 255)
    Image.fromarray(a, "RGBA").save(path)
    return path


def _outline_box(path: Path) -> tuple[int, int]:
    alpha = np.asarray(Image.open(path))[..., 3] > 127
    ys, xs = np.where(alpha)
    return int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)


def test_four_view_crops_keep_one_scale(tmp_path):
    """The four-view graph frames each picture square on its outline's longer side: every crop's outline must be as
    tall as the others and no wider than it is tall, whatever the view's width (a T pose from the front, a narrow
    side), or the views would be built at different sizes."""
    views = {"front": _standing(tmp_path / "f.png", 240, True), "left": _standing(tmp_path / "l.png", 90, False, top=104),
             "back": _standing(tmp_path / "b.png", 240, True), "right": _standing(tmp_path / "r.png", 90, False, top=98)}
    rec = headgraft.crop_views(views, tmp_path / "head", 0.26)
    assert set(rec["views"]) == set(views)
    boxes = {v: _outline_box(p) for v, p in rec["views"].items()}
    heights = [h for h, _ in boxes.values()]
    assert max(heights) - min(heights) <= 4, boxes
    assert all(w <= h + 2 for h, w in boxes.values()), boxes
    out = np.asarray(Image.open(rec["views"]["front"]))
    assert out.shape == (1024, 1024, 4) and (out[out[..., 3] <= 127][:, :3] == 0).all()
    assert rec["body_frame_px"] > rec["frame_px"] > 0


def test_four_view_crops_centre_the_head_beside_a_raised_hand(tmp_path):
    # a hand raised to the head's height, apart from it, must not move the crop off the head's middle
    plain = _standing(tmp_path / "p.png", 90, False)
    a = np.asarray(Image.open(plain)).copy()
    a[110:200, 300:360] = (120, 80, 60, 255)
    Image.fromarray(a, "RGBA").save(tmp_path / "h.png")
    views = {"front": _standing(tmp_path / "f.png", 240, True), "left": plain, "right": tmp_path / "h.png"}
    rec = headgraft.crop_views(views, tmp_path / "head", 0.26)
    side = rec["boxes"]["left"][2] - rec["boxes"]["left"][0]
    assert rec["boxes"]["right"][0] == rec["boxes"]["left"][0] and side > 0
    assert abs((rec["boxes"]["left"][0] + side / 2) - 500) <= 2


def test_four_view_crops_refuse_an_empty_view(tmp_path):
    views = {"front": _standing(tmp_path / "f.png", 240, True), "left": tmp_path / "l.png"}
    Image.new("RGBA", (64, 64), (0, 0, 0, 0)).save(views["left"])
    with pytest.raises(ValueError):
        headgraft.crop_views(views, tmp_path / "head")


def test_crop_scale_puts_both_models_in_the_views_pixels():
    # a 0.95-tall body over 760 px and a 0.96-tall head build over 207 px: the head's units shrink by about 0.27
    body = np.array([[0, -0.475, 0], [0, 0.475, 0]], float)
    head = np.array([[0, -0.48, 0], [0, 0.48, 0]], float)
    s = headgraft.crop_scale(body, head, (760, 207))
    assert abs(s - (207 / 0.96) * (0.95 / 760)) < 1e-9
    # the head build's height after scaling is its share of the body's, as in the views
    assert abs(0.96 * s / 0.95 - 207 / 760) < 1e-9


def _keys_only_graft(monkeypatch, tmp_path, outline_px, same_frame=True, head_width=0.6):
    """graft up to the neck-ring search, with the models and the side keys given: the body's chin read at a collar
    (0.6 under a top of 1.0), the head's top-to-chin 0.5 of its 1.0 height; returns the metrics and the chin the
    ring search was given (level 0 tilt)."""
    body = {"verts": np.array([[0, -1.0, 0], [0, 1.0, 0], [0.1, 0.9, 0]]), "faces": np.array([[0, 1, 2]])}
    head = {"verts": np.array([[0, 0.0, 0], [0, 1.0, 0], [0.1, 0.9, 0]]), "faces": np.array([[0, 1, 2]])}
    meshes = iter([body, head])
    monkeypatch.setattr(headgraft.face, "load_mesh", lambda p: dict(next(meshes)))
    monkeypatch.setattr(headgraft.face, "read_rgb", lambda p: np.zeros((4, 4, 3)))
    monkeypatch.setattr(headgraft.face, "smooth_normals", lambda v, f: np.zeros_like(v))
    monkeypatch.setattr(headgraft, "facing_yaw", lambda m, s: 0.0)
    monkeypatch.setattr(headgraft, "_find_head", lambda v, s, w=False: SimpleNamespace(centre=np.zeros(3)))
    keys = iter([{"top": 1.0, "tip": 0.8, "chin_bottom": 0.6, "neck": 0.55, "tip_z": 0.1, "centre_x": 0.0, "centre_z": 0.0,
                  "head_width": 0.3, "rows": {}, "refs": None},
                 {"top": 1.0, "tip": 0.7, "chin_bottom": 0.5, "neck": 0.4, "tip_z": 0.2, "centre_x": 0.0, "centre_z": 0.0,
                  "head_width": head_width, "rows": {}, "refs": None}])
    monkeypatch.setattr(headgraft, "side_keys", lambda *a, **k: next(keys))
    seen = []

    def no_ring(verts, faces, lo, hi, start, width):
        seen.append((lo, hi))
        return None

    monkeypatch.setattr(headgraft, "_neck_level", no_ring)
    g = headgraft.graft(tmp_path / "b.glb", {"base_color": tmp_path / "b.png"}, tmp_path / "h.glb",
                        {"base_color": tmp_path / "h.png"}, tmp_path / "out", same_frame, outline_px)
    return g, seen


def test_four_view_graft_scales_by_the_crops_and_takes_the_chin_from_the_head(monkeypatch, tmp_path):
    # body 2.0 tall over 800 px, head 1.0 tall over 200 px: scale 0.5, where the keys (0.4 over 0.5) would give 0.8
    g, seen = _keys_only_graft(monkeypatch, tmp_path, (800, 200))
    m = g["metrics"]
    assert m["scale_from"] == "crop" and m["scale"] == 0.5 and m["key_scale"] == 0.8
    assert m["width_ratio"] == 1.0
    # the head's chin (0.5) scaled and set on the body's top: 0.5 * 0.5 + 0.5 = 0.75, not the collar's 0.6
    assert m["body_chin_read"] == 0.6
    chin, H = 0.75, 0.25
    lo, hi = seen[0]
    assert abs(lo - (chin - headgraft.RING_LOW * H)) < 1e-9 and abs(hi - (chin - headgraft.RING_HIGH * H)) < 1e-9


def test_graft_without_the_crops_keeps_the_key_scale_and_the_body_chin(monkeypatch, tmp_path):
    g, seen = _keys_only_graft(monkeypatch, tmp_path, None)
    m = g["metrics"]
    assert "scale_from" not in m and "body_chin_read" not in m and m["scale"] == 0.8
    assert g["reason"] == "size"  # 0.6 * 0.8 / 0.3: the width check still refuses a wrong scale
    g, _ = _keys_only_graft(monkeypatch, tmp_path, (800, 200), same_frame=False)
    assert "scale_from" not in g["metrics"]
    # a head whose width agrees at the key scale reaches the ring search, which is measured from the body's own chin
    g, seen = _keys_only_graft(monkeypatch, tmp_path, None, head_width=0.375)
    lo, hi = seen[0]
    assert abs(lo - (0.6 - headgraft.RING_LOW * 0.4)) < 1e-9 and abs(hi - (0.6 - headgraft.RING_HIGH * 0.4)) < 1e-9


def _headjoin_funcs(*names):
    """Functions of blender/headjoin.py that need no Blender, loaded on their own."""
    import ast
    path = Path(headgraft.__file__).parent / "blender" / "headjoin.py"
    ns = {"np": np}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), str(path), "exec"), ns)
    return ns


def _raster_per_triangle(dst_uv, src_uv, tris, size):
    out = {}
    P = dst_uv * size - 0.5
    for lp in tris:
        x, y = P[lp, 0], P[lp, 1]
        x0, x1 = max(0, int(np.floor(x.min()))), min(size - 1, int(np.ceil(x.max())))
        y0, y1 = max(0, int(np.floor(y.min()))), min(size - 1, int(np.ceil(y.max())))
        d = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if x1 < x0 or y1 < y0 or abs(d) < 1e-12:
            continue
        for gy in range(y0, y1 + 1):
            for gx in range(x0, x1 + 1):
                l0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / d
                l1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / d
                b = np.clip([l0, l1, 1 - l0 - l1], 0, None)
                if min(l0, l1, 1 - l0 - l1) >= -0.05:
                    b = b / b.sum()
                    out[(gy, gx)] = b @ src_uv[lp]  # a later triangle wins
    return out


def test_headjoin_raster_in_batches_matches_one_triangle_at_a_time():
    raster = _headjoin_funcs("raster")["raster"]
    rng = np.random.default_rng(3)
    corners = rng.random((60, 2)) * 0.9 + 0.05
    tris = [[i, (i + 7) % 60, (i + 19) % 60] for i in range(60)] + [[0, 0, 1]]  # crossing triangles and a flat one
    dst = corners[np.array(tris).reshape(-1)]
    src = rng.random(dst.shape)
    loops = np.arange(dst.shape[0]).reshape(-1, 3)
    rows, cols, su, sv, tri_of, bary = raster(dst, src, loops, 48)
    got = {}
    for r, c, u, v in zip(rows, cols, su, sv):
        got[(r, c)] = np.array([u, v])
    want = _raster_per_triangle(dst, src, loops, 48)
    assert got.keys() == want.keys()
    assert max(np.abs(got[k] - want[k]).max() for k in want) < 1e-12
    assert np.allclose(bary.sum(axis=1), 1.0) and (np.diff(tri_of) >= 0).all()


def test_headjoin_grow_of_the_new_texels_matches_shifting_the_whole_map():
    grow = _headjoin_funcs("_grow")["_grow"]
    rng = np.random.default_rng(4)
    img = rng.random((40, 40, 4)).astype(np.float32)
    filled = rng.random((40, 40)) < 0.05
    img[~filled] = 0
    ref, f = img.copy(), filled.copy()
    for _ in range(6):
        acc = np.zeros_like(ref)
        cnt = np.zeros(f.shape, dtype=np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            ff = np.roll(np.roll(f, dy, axis=0), dx, axis=1)
            acc += np.roll(np.roll(ref, dy, axis=0), dx, axis=1) * ff[..., None]
            cnt += ff
        new = ~f & (cnt > 0)
        ref[new] = acc[new] / cnt[new][:, None]
        f |= new
    ref[~f] = ref[f].mean(axis=0)
    assert np.array_equal(grow(img, filled, 6), ref)


def test_head_camera_angle_narrows_with_the_crop():
    assert headgraft.head_fov(None, 300, 900) is None
    assert headgraft.head_fov(40.0, 900, 900) == 40.0
    narrow = headgraft.head_fov(40.0, 300, 900)
    assert 13.0 < narrow < 14.0  # 2 atan(tan 20 / 3)
    assert headgraft.head_fov(40.0, 1200, 900) == 40.0  # never wider than the whole figure's


def test_hair_only_when_the_crown_is_not_skin():
    skin = np.array([65.0, 14.0, 17.0])
    lab = np.array([[20.0, 2.0, 3.0], [66.0, 13.0, 18.0], [70.0, 0.0, 2.0]])
    assert headgraft.is_hair(lab, np.stack([skin, np.array([18.0, 2.0, 2.0])])).tolist() == [True, False, False]
    assert not headgraft.is_hair(lab, np.stack([skin, skin])).any()  # a bald crown: no hair at all


def test_head_of_a_four_view_head_build_is_its_top_share_whatever_its_units():
    """face.find_head's width cap is in metres; a head build comes out about one unit tall, where the cap took a thin
    band of hair at the crown for the head. The bald route keeps the capped head."""
    rng = np.random.default_rng(1)
    head = rng.normal(size=(400, 3)) * [0.2, 0.15, 0.2] + [0, 0.35, 0]
    shoulders = rng.uniform([-0.6, -0.5, -0.15], [0.6, 0.0, 0.15], size=(400, 3))
    verts = np.concatenate([head, shoulders])
    h = headgraft._find_head(verts, headgraft.HEAD_MODEL_SHARE, whole_band=True)
    top, bottom = verts[:, 1].max(), verts[:, 1].min()
    assert abs(h.centre[1] - (top - 0.5 * headgraft.HEAD_MODEL_SHARE * (top - bottom))) < 1e-9
    from vgac import face

    capped = headgraft._find_head(verts, headgraft.HEAD_MODEL_SHARE)
    assert np.allclose(capped.centre, face.find_head(verts, headgraft.HEAD_MODEL_SHARE).centre)


# --- the flat-board check ---------------------------------------------------------------------------------------
def _box_glb(path: Path, extents: tuple[float, float, float]) -> Path:
    m = trimesh.creation.box(extents=extents)
    m.visual = trimesh.visual.TextureVisuals(uv=np.random.default_rng(0).random((len(m.vertices), 2)))
    m.export(str(path))
    return path


def test_depth_ratio_tells_a_flat_board_from_a_bust(tmp_path):
    assert headgraft.depth_ratio(_box_glb(tmp_path / "board.glb", (1.0, 1.0, 0.024))) < headgraft.FLAT_RATIO
    assert headgraft.depth_ratio(_box_glb(tmp_path / "bust.glb", (0.9, 1.0, 0.44))) > headgraft.FLAT_RATIO


# --- the side outline -------------------------------------------------------------------------------------------
def _profile_mask() -> np.ndarray:
    """A side silhouette facing left: skull, nose bump, lips, chin, a neck recess and a collar that comes forward."""
    S = 512
    m = np.zeros((S, S), dtype=bool)
    reach = np.zeros(S)  # how far left of x=400 the outline reaches per row
    for y in range(S):
        if y < 40:
            r = 0.0
        elif y < 200:
            r = 150 * np.sqrt(max(0.0, 1 - ((y - 200) / 160) ** 2))
        elif y < 400:
            r = 150.0
        else:
            r = 0.0
        if 200 <= y < 230:
            r += 30 * np.sin(np.pi * (y - 200) / 30)  # the nose
        if 240 <= y < 270:
            r += 8  # the lips
        if 280 <= y < 320:
            r += 12  # the chin
        if 330 <= y < 370:
            r -= 60  # the neck
        if 370 <= y < 400:
            r += 10  # a collar, forward of the neck
        reach[y] = r
        if r > 0:
            m[y, int(400 - r): 420] = True
    return m


def test_profile_keys_find_the_keystones_in_order_and_stop_before_the_collar():
    k = headgraft.profile_keys(_profile_mask(), faces_left=True)
    assert 40 <= k["top"] <= 42
    assert 205 <= k["tip"] <= 225
    assert k["chin_front"] is not None and 280 <= k["chin_front"] < 325
    assert k["chin_bottom"] is not None and k["chin_front"] < k["chin_bottom"] <= 345
    assert k["neck"] is not None and 330 <= k["neck"] < 372  # the neck, not the collar below it


def test_head_colours_count_hair_only_when_the_crown_is_not_skin():
    skin = np.array([60.0, 18.0, 22.0])
    grey = np.array([[55.0, 1.0, 4.0]])  # armour
    # bald: the crown is skin, so a pale grey near it is not taken for hair
    assert not headgraft.is_head_colour(grey, np.stack([skin, np.array([70.0, 7.0, 16.0])]))[0]
    # dark hair: hair counts, grey armour still does not
    hair = np.array([14.0, 2.0, 2.0])
    refs = np.stack([skin, hair])
    assert headgraft.is_head_colour(np.array([[16.0, 2.0, 3.0]]), refs)[0]
    assert not headgraft.is_head_colour(grey, refs)[0]
    assert headgraft.is_head_colour(np.array([[55.0, 17.0, 21.0]]), refs)[0]  # shaded skin


# --- the check --------------------------------------------------------------------------------------------------
def _grid(n: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """A flat n x n grid of squares, two triangles each."""
    xs, ys = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
    verts = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1).astype(float)
    faces = []
    for j in range(n):
        for i in range(n):
            a_, b_, c_, d_ = j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i, (j + 1) * (n + 1) + i + 1
            faces += [(a_, b_, d_), (a_, d_, c_)]
    return verts, np.array(faces)


def test_tidy_drops_loose_fragments_and_fills_small_holes():
    verts, faces = _grid(20)
    cx = verts[faces].mean(axis=1)
    keep = cx[:, 1] < 12  # the bottom part kept
    hole = (np.abs(cx[:, 0] - 5) < 1.5) & (np.abs(cx[:, 1] - 5) < 1.5)  # a small hole inside it
    shard = (np.abs(cx[:, 0] - 15) < 1) & (np.abs(cx[:, 1] - 17) < 1)  # a loose piece above the cut
    out = headgraft.tidy(verts, faces, (keep & ~hole) | shard, only_largest=False)
    assert out[hole].all()
    assert not out[shard].any()
    assert (out == keep).all()
    # a big cut-away part is not a hole: it stays dropped
    assert not out[cx[:, 1] > 13].any()


def test_tidy_keeps_only_the_largest_piece_of_the_head():
    verts, faces = _grid(20)
    cx = verts[faces].mean(axis=1)
    keep = (cx[:, 1] < 12) | (cx[:, 1] > 15)
    out = headgraft.tidy(verts, faces, keep, only_largest=True)
    assert out[cx[:, 1] < 12].all() and not out[cx[:, 1] > 15].any()


def test_collar_edge_found_round_a_neck_and_not_on_an_open_neck():
    rng = np.random.default_rng(0)
    a = rng.uniform(-np.pi, np.pi, 4000)
    r = rng.uniform(0.05, 0.08, 4000)
    y = rng.uniform(0.0, 0.1, 4000) + 0.03 * (np.sin(a) > 0)  # higher at the back (z positive)
    pts = np.stack([r * np.cos(a), y, r * np.sin(a)], axis=1)
    grey = np.ones(len(pts), dtype=bool)
    edge = headgraft.collar_edge(pts, grey, (0.0, 0.0), chin=0.12, tip=0.2, H=0.2, head_width=0.15)
    assert edge is not None and len(edge["top"]) == headgraft.COLLAR_BINS
    assert edge["top"].max() > 0.12 and edge["top"].min() < 0.11  # the back rides higher
    assert np.all((edge["inner"] > 0.045) & (edge["inner"] < 0.07))
    assert headgraft.collar_edge(pts, ~grey, (0.0, 0.0), chin=0.12, tip=0.2, H=0.2, head_width=0.15) is None


def test_head_build_check_wording():
    assert mesh_stage.head_build_check({}) is None
    ok = mesh_stage.head_build_check({"head_build": {"wanted": True, "used": True}})
    assert ok["ok"] and "joined to the body at the neck" in ok["help"]
    bad = mesh_stage.head_build_check({"head_build": {"wanted": True, "used": False, "reason": "flat"}})
    assert not bad["ok"] and "the body's own head is used: it came out flat" in bad["help"]
    assert guidance.CHECK_GUIDE["head_build"]["severity"] == "warn"


# --- the 3D step with the builds mocked -------------------------------------------------------------------------
class _SC:
    def __init__(self, d: Path, params: dict):
        self.dir = d
        self.asset = SimpleNamespace(category="humanoid", id="asset0001")
        self.category = {"input_view_default": "concept"}
        self.budget = {"triangles": 20000, "texture": 2048}
        self.version = SimpleNamespace(params=dict(params), metrics={}, id="ver000001")
        self.registered: dict = {}
        self.messages: list = []
        self.blender_calls: list = []
        self.settings = SimpleNamespace(blender_timeout_seconds=60)
        self.frees = 0
        self.events: list = []  # ("free",) and ("build", seed) in the order they happen

    def client(self):
        sc = self

        class _Client:
            async def free(self):
                sc.frees += 1
                sc.events.append(("free",))

        return _Client()

    def set_params(self, **kw):
        self.version.params.update(kw)

    def set_metrics(self, **kw):
        self.version.metrics.update(kw)

    async def stage_input(self, _p, name):
        return name

    def register(self, key, p):
        self.registered[key] = Path(p)

    def progress(self, _f=None, msg=None):
        if msg:
            self.messages.append(msg)

    async def blender(self, script, args, log_name=None, timeout=0):
        self.blender_calls.append(script)
        self.blender_args = list(args)
        out = Path(args[1])
        out.write_text("joined glb")
        Image.new("RGB", (8, 8), (1, 2, 3)).save(out.parent / "base_color.png")
        return ""


@pytest.fixture
def head_stage(tmp_path, monkeypatch):
    state = {"depth": [0.4], "graft": {"ok": True, "reason": None, "metrics": {"width_ratio": 0.97}}}

    async def fake_build(sc, name, n, seed, *a, dest=None, tag="", **k):
        state["build_kw"] = k
        state["upsample"] = a[2]  # after head_faces, tex
        sc.events.append(("build", seed))
        out = Path(dest)
        (out / "model.glb").write_text(f"head {seed}")
        Image.new("RGB", (8, 8)).save(out / "base_color.png")
        return {"seed": seed, "elapsed": 1.0, "maps": {"base_color": out / "base_color.png"}, "other": [], "metrics": {}, "match": None}

    depths = iter(())

    def fake_depth(_glb):
        return next(depths)

    def fake_graft(body_glb, body_maps, head_glb, head_maps, out_dir, same_frame=False, outline_px=None):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        state["same_frame"] = same_frame
        state["outline_px"] = outline_px
        g = dict(state["graft"])
        if g["ok"]:
            (Path(out_dir) / "graft.glb").write_text("graft")
            g["glb"] = Path(out_dir) / "graft.glb"
            g["maps"] = {"base_color": Path(out_dir) / "graft_base_color.png"}
        return g

    monkeypatch.setattr(mesh_stage, "_trellis_build", fake_build)
    monkeypatch.setattr(mesh_stage.headgraft, "graft", fake_graft)
    monkeypatch.setattr(mesh_stage.headgraft, "depth_ratio", fake_depth)
    monkeypatch.setattr(mesh_stage, "finish_maps", lambda glb, maps, tex: {"atlas_used": 0.37})
    monkeypatch.setattr(mesh_stage, "OOM_FREE_SETTLE_SECONDS", 0)

    def run(four: bool = False, body_fov: float | None = 40.0, upsample: int = 1024, params: dict | None = None):
        nonlocal depths
        depths = iter(state["depth"])
        d = tmp_path / f"v{len(list(tmp_path.glob('v*')))}"
        d.mkdir()
        (d / "model.glb").write_text("body glb")
        Image.new("RGB", (8, 8), (9, 9, 9)).save(d / "base_color.png")
        src = _figure(d / "bald.png")
        views = None
        if four:
            views = {v: _standing(d / f"{v}.png", 240 if v in ("front", "back") else 90, v in ("front", "back"))
                     for v in ("front", "left", "back", "right")}
        sc = _SC(d, dict(params or {}))
        asyncio.run(mesh_stage._head_build(sc, sc.version.params, src, 7, 20000, 2048, upsample, True, 8, True, False,
                                           views=views, body_fov=body_fov if four else None))
        return sc

    return state, run


def test_joined_model_takes_the_body_builds_place(head_stage):
    state, run = head_stage
    sc = run()
    hb = sc.version.metrics["head_build"]
    assert hb["used"] and hb["reason"] is None and hb["seed"] == 7
    assert (sc.dir / "model.glb").read_text() == "joined glb"
    assert (sc.dir / mesh_stage.BODY_DIR / "model.glb").read_text() == "body glb"  # the body build kept beside it
    assert sc.blender_calls == ["headjoin.py"]
    assert {"glb", "base_color", "body_glb", "head_glb", "head_input"} <= set(sc.registered)
    assert sc.version.params["head_build"] is True and sc.version.params["head_crop"] == headgraft.CROP_SHARE


def test_four_view_head_is_built_from_the_four_crops_and_joined_in_the_body_frame(head_stage):
    state, run = head_stage
    sc = run(four=True, body_fov=40.0)
    hb = sc.version.metrics["head_build"]
    assert hb["used"] and hb["builder"] == "pixal3d" and hb["body_fov_deg"] == 40.0
    assert 0 < hb["camera_fov_deg"] < 40.0  # narrowed to the crop
    kw = state["build_kw"]
    assert set(kw["views"]) == {"front", "left", "back", "right"} and kw["fov"] == hb["camera_fov_deg"]
    assert state["same_frame"] is True
    assert state["outline_px"] == (hb["crop"]["figure_px"], hb["crop"]["frame_px"])
    assert "--fill-nearest" in sc.blender_args  # holes in a Pixal3D head's skin are filled from the nearest surface
    assert sc.registered["head_input"].name == "front_head.png"
    assert "views" not in hb["crop"] and hb["crop"]["frame_px"] > 0
    assert hb["camera_fov_source"] == "picture"


def test_four_view_head_takes_its_own_camera_angle_when_one_is_chosen(head_stage):
    state, run = head_stage
    sc = run(four=True, body_fov=40.0, params={"head_camera_angle": 20.0})
    hb = sc.version.metrics["head_build"]
    assert (hb["camera_fov_deg"], hb["camera_fov_source"]) == (20.0, "chosen")
    assert state["build_kw"]["fov"] == 20.0
    assert mesh_stage.head_camera_angle_of({"head_camera_angle": ""}) is None


def test_one_picture_head_is_built_as_before(head_stage):
    state, run = head_stage
    sc = run()
    assert state["build_kw"].get("views") is None and state["build_kw"].get("fov") is None
    assert state["same_frame"] is False and "builder" not in sc.version.metrics["head_build"]
    assert state["outline_px"] is None
    assert "--fill-nearest" not in sc.blender_args
    assert sc.frees == 0


def test_four_view_head_build_caps_the_upsample_and_one_picture_keeps_it(head_stage):
    state, run = head_stage
    sc = run(four=True, upsample=1536)
    assert state["upsample"] == headgraft.HEAD_UPSAMPLE_MAX and sc.version.metrics["head_build"]["upsample"] == 1024
    sc = run(upsample=1536)
    assert state["upsample"] == 1536 and "upsample" not in sc.version.metrics["head_build"]
    run(four=True, upsample=512)
    assert state["upsample"] == 512  # a lower setting is kept


def test_four_view_head_build_frees_the_card_first(head_stage):
    _state, run = head_stage
    sc = run(four=True)
    assert sc.events == [("free",), ("build", 7)] and sc.version.metrics["head_build"]["used"]


def _oom_first(monkeypatch, times: int):
    real = mesh_stage._trellis_build
    calls = []

    async def oom(*a, **k):
        calls.append(1)
        if len(calls) <= times:
            a[0].events.append(("build", a[3]))
            raise mesh_stage.ComfyError("prompt failed: torch.OutOfMemoryError: out of memory")
        return await real(*a, **k)

    monkeypatch.setattr(mesh_stage, "_trellis_build", oom)
    return calls


@pytest.mark.parametrize("four", [False, True])
def test_a_head_build_out_of_memory_is_freed_and_built_once_more_with_the_same_seed(head_stage, monkeypatch, four):
    _state, run = head_stage
    _oom_first(monkeypatch, 1)
    sc = run(four=four)
    hb = sc.version.metrics["head_build"]
    first = [("free",)] if four else []
    assert sc.events == first + [("build", 7), ("free",), ("build", 7)]
    assert hb["out_of_memory_retry"] and hb["used"]


def test_a_second_out_of_memory_keeps_the_body_head(head_stage, monkeypatch):
    _state, run = head_stage
    calls = _oom_first(monkeypatch, 2)
    sc = run()
    hb = sc.version.metrics["head_build"]
    assert len(calls) == 2 and not hb["used"] and hb["reason"] == "error"
    assert (sc.dir / "model.glb").read_text() == "body glb"


def test_stop_during_the_retry_still_stops(head_stage, monkeypatch):
    _state, run = head_stage
    calls = []

    async def oom_then_stop(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise mesh_stage.ComfyError("prompt failed: torch.OutOfMemoryError: out of memory")
        raise jobs.JobCancelled()

    monkeypatch.setattr(mesh_stage, "_trellis_build", oom_then_stop)
    with pytest.raises(jobs.JobCancelled):
        run()


def test_a_head_build_error_that_is_not_memory_is_not_retried(head_stage, monkeypatch):
    _state, run = head_stage
    calls = []

    async def broken(*a, **k):
        calls.append(1)
        raise mesh_stage.ComfyError("prompt failed: a node is missing")

    monkeypatch.setattr(mesh_stage, "_trellis_build", broken)
    sc = run()
    hb = sc.version.metrics["head_build"]
    assert len(calls) == 1 and not hb["used"] and hb["reason"] == "error"


def test_a_flat_head_is_built_once_more_then_the_body_head_stays(head_stage):
    state, run = head_stage
    state["depth"] = [0.02, 0.01]
    sc = run()
    hb = sc.version.metrics["head_build"]
    assert not hb["used"] and hb["reason"] == "flat" and len(hb["tries"]) == 2
    assert hb["tries"][0]["seed"] != hb["tries"][1]["seed"]
    assert (sc.dir / "model.glb").read_text() == "body glb" and not sc.blender_calls


def test_a_flat_first_try_and_a_good_second_try_is_used(head_stage):
    state, run = head_stage
    state["depth"] = [0.02, 0.4]
    sc = run()
    hb = sc.version.metrics["head_build"]
    assert hb["used"] and hb["seed"] == hb["tries"][1]["seed"]


def test_a_head_that_does_not_fit_keeps_the_body_head(head_stage):
    state, run = head_stage
    state["graft"] = {"ok": False, "reason": "size", "metrics": {"width_ratio": 1.49}}
    sc = run()
    hb = sc.version.metrics["head_build"]
    assert not hb["used"] and hb["reason"] == "size", hb
    assert hb["width_ratio"] == 1.49
    assert (sc.dir / "model.glb").read_text() == "body glb" and "glb" not in sc.registered


def test_stop_still_stops(head_stage, monkeypatch):
    state, run = head_stage

    async def stopped(*a, **k):
        raise jobs.JobCancelled()

    monkeypatch.setattr(mesh_stage, "_trellis_build", stopped)
    with pytest.raises(jobs.JobCancelled):
        run()


# --- the real graft on the bake-off knight (slow; only where the bake-off builds exist) --------------------------
@pytest.mark.skipif(not (KNIGHT / "knightbald_u1024_t4096" / "model.glb").is_file()
                    or not (KNIGHT / "knightbaldhead_u1024_t4096" / "model.glb").is_file(), reason="bake-off builds not here")
def test_graft_on_the_bald_knight(tmp_path):
    body, head = KNIGHT / "knightbald_u1024_t4096", KNIGHT / "knightbaldhead_u1024_t4096"
    maps = lambda d: {k: d / f"{k}.png" for k in headgraft.NEUTRAL if (d / f"{k}.png").is_file()}  # noqa: E731
    g = headgraft.graft(body / "model.glb", maps(body), head / "model.glb", maps(head), tmp_path)
    assert g["ok"], g
    m = g["metrics"]
    assert 0.9 < m["width_ratio"] < 1.05
    assert m["head_faces_kept"] > 1000 and m["body_faces_dropped"] > 300
    assert m["head_texture_share"] <= headgraft.HEAD_SHARE_MAX + 1e-6
    joined = trimesh.load(str(g["glb"]), force="mesh", process=False)
    assert len(joined.faces) == m["triangles"]
    sheet = Image.open(g["maps"]["base_color"])
    assert sheet.size[0] == sheet.size[1] == 2 * Image.open(body / "base_color.png").size[0]


@pytest.mark.skipif(not (KNIGHT / "knightbald_u1024_t4096" / "model.glb").is_file()
                    or not (KNIGHT / "knightbaldhead_u1024_t4096" / "model.glb").is_file(), reason="bake-off builds not here")
def test_graft_on_turned_builds_as_from_a_three_quarter_picture(tmp_path):
    """Step 3 builds people from the three-quarter bald view: both models come out turned. The graft turns them to
    face the front, joins them, and turns the result back by the body's own turn."""
    from vgac import face

    body, head = KNIGHT / "knightbald_u1024_t4096", KNIGHT / "knightbaldhead_u1024_t4096"
    maps = lambda d: {k: d / f"{k}.png" for k in headgraft.NEUTRAL if (d / f"{k}.png").is_file()}  # noqa: E731
    for d, turn, share, name in ((body, -38, 0.13, "body"), (head, -44, 0.45, "head")):
        tm = trimesh.load(str(d / "model.glb"), force="mesh", process=False)
        c = face.find_head(np.asarray(tm.vertices), share).centre
        tm.vertices = headgraft._turned(np.asarray(tm.vertices), turn, c)
        tm.export(str(tmp_path / f"{name}.glb"))
    g = headgraft.graft(tmp_path / "body.glb", maps(body), tmp_path / "head.glb", maps(head), tmp_path / "out")
    assert g["ok"], g
    assert abs(g["metrics"]["body_yaw"] - 38) <= 7 and abs(g["metrics"]["head_yaw"] - 44) <= 7
    assert 0.9 < g["metrics"]["width_ratio"] < 1.05
    joined = face.load_mesh(g["glb"])
    assert abs(headgraft.facing_yaw(joined, 0.13) - g["metrics"]["body_yaw"]) <= 4  # still turned like the body


# --- the ring across the neck -----------------------------------------------------------------------------------
def _tube(n_around: int, n_up: int, radius, y0: float, y1: float, centre=(0.0, 0.0)):
    """An open tube round the y axis (radius a number or a function of the angle), outward-facing triangles, and
    texture positions (u round, v up)."""
    a = np.linspace(-np.pi, np.pi, n_around, endpoint=False) + 0.01
    ys = np.linspace(y0, y1, n_up + 1)
    rr = radius(a) if callable(radius) else np.full(len(a), radius)
    verts = np.array([[centre[0] + r * np.cos(t), y, centre[1] + r * np.sin(t)] for y in ys for t, r in zip(a, rr)])
    uv = np.array([[i / n_around, j / n_up] for j in range(n_up + 1) for i in range(n_around)])
    faces = []
    for j in range(n_up):
        for i in range(n_around):
            p, q = j * n_around + i, j * n_around + (i + 1) % n_around
            faces += [(p, (j + 1) * n_around + i, q), (q, (j + 1) * n_around + i, (j + 1) * n_around + (i + 1) % n_around)]
    return verts, uv, np.array(faces)


def _area(v, f):
    return float(np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum() / 2)


def test_split_cuts_exactly_at_the_height_and_keeps_the_winding():
    v, uv, f = _tube(24, 6, 1.0, 0.0, 1.0)
    y = 0.43
    cross = (v[f][:, :, 1].min(axis=1) < y) & (v[f][:, :, 1].max(axis=1) > y)
    v2, uv2, below, parent = headgraft._split(v, uv, f[cross], y, keep_above=False)
    _, _, above, _ = headgraft._split(v, uv, f[cross], y, keep_above=True)
    assert len(parent) == len(below) and parent.max() < cross.sum()
    assert (v2[below][:, :, 1] <= y + 1e-12).all()
    assert abs(_area(v2, below) + _area(headgraft._split(v, uv, f[cross], y, True)[0], above) - _area(v, f[cross])) < 1e-9
    new = np.arange(len(v), len(v2))
    assert np.allclose(v2[new, 1], y) and len(new) == 48  # one new vertex per cut edge (24 upright, 24 slanted)
    n_old = np.cross(v[f[cross][parent]][:, 1] - v[f[cross][parent]][:, 0], v[f[cross][parent]][:, 2] - v[f[cross][parent]][:, 0])
    n_new = np.cross(v2[below][:, 1] - v2[below][:, 0], v2[below][:, 2] - v2[below][:, 0])
    assert ((n_old * n_new).sum(axis=1) > 0).all()


def test_strip_closes_the_gap_between_two_rings_of_different_counts():
    bv, buv, bf = _tube(40, 4, 1.0, 0.0, 1.0)
    hv, huv, hf = _tube(23, 4, 0.9, 0.9, 2.0, centre=(0.05, 0.0))
    cb = (bv[bf][:, :, 1].min(axis=1) < 0.6) & (bv[bf][:, :, 1].max(axis=1) > 0.6)
    ch = (hv[hf][:, :, 1].min(axis=1) < 1.3) & (hv[hf][:, :, 1].max(axis=1) > 1.3)
    bv2, buv2, b_new, b_par = headgraft._split(bv, buv, bf[cb], 0.6, keep_above=False)
    hv2, _, h_new, _ = headgraft._split(hv, huv, hf[ch], 1.3, keep_above=True)
    sv, suv, sf = headgraft._strip(bv2, buv2, b_new, bf[cb][b_par], len(bv), hv2, h_new, len(hv), (0.0, 0.0))
    assert len(sf) == 2 * 40 + 2 * 23  # one triangle per ring edge (two cut edges per square of each tube)
    # joined by position, the strip and both rings' cut edges make a closed band: every edge used twice
    allv = np.concatenate([bv2, hv2, sv])
    faces = np.concatenate([b_new, h_new + len(bv2), sf + len(bv2) + len(hv2)])
    _, w = np.unique(np.round(allv * 1e9), axis=0, return_inverse=True)
    w = w.reshape(-1)[faces]
    e = np.sort(np.concatenate([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    ring_lo, ring_hi = bv2[:, 1].min(), hv2[:, 1].max()
    assert (counts <= 2).all()
    # outward-facing, and reading the body's texture inside its own triangles
    tri = sv[sf]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    c = tri.mean(axis=1)
    assert ((n[:, 0] * c[:, 0] + n[:, 2] * c[:, 2]) > 0).all()
    assert (suv >= -1e-9).all() and (suv[:, 1] <= 1.0 + 1e-9).all()
    assert ring_lo < ring_hi


def _rings(n_body: int, n_head: int, head_radius: float = 0.9):
    """A body tube cut at 0.6 (kept under) and a head tube cut at 1.3 (kept over): the split pieces the loft joins."""
    bv, buv, bf = _tube(n_body, 4, 1.0, 0.0, 1.0)
    hv, huv, hf = _tube(n_head, 8, head_radius, 0.9, 2.0, centre=(0.03, 0.0))
    cb = (bv[bf][:, :, 1].min(axis=1) < 0.6) & (bv[bf][:, :, 1].max(axis=1) > 0.6)
    ch = (hv[hf][:, :, 1].min(axis=1) < 1.3) & (hv[hf][:, :, 1].max(axis=1) > 1.3)
    bv2, _, b_new, _ = headgraft._split(bv, buv, bf[cb], 0.6, keep_above=False)
    hv2, huv2, h_new, _ = headgraft._split(hv, huv, hf[ch], 1.3, keep_above=True)
    above = hf[~ch & (hv[hf][:, :, 1].min(axis=1) >= 1.3)]
    return bv2, b_new, len(bv), hv2, huv2, h_new, len(hv), np.concatenate([above, h_new])


def _closed_band(bv2, b_new, hv2, h_new, sv, sf, open_edges):
    """Joined by position, the strip and both rings' cut pieces make one band: no edge used more than twice, and the
    only edges used once are the pieces' own far edges (open_edges of them)."""
    allv = np.concatenate([bv2, hv2, sv])
    faces = np.concatenate([b_new, h_new + len(bv2), sf + len(bv2) + len(hv2)])
    _, w = np.unique(np.round(allv * 1e9), axis=0, return_inverse=True)
    w = w.reshape(-1)[faces]
    e = np.sort(np.concatenate([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return (counts <= 2).all() and (counts == 1).sum() == open_edges


def test_loft_on_an_open_neck_reads_the_bodys_own_neck_at_each_rows_height():
    bv2, b_new, b_first, hv2, huv2, h_new, h_first, hk = _rings(40, 40)
    # the body's old neck where the strip stands, its texture running up it (v from 0.2 at 0.5 to 0.3 at 1.4: a
    # neck's piece of a body's texture is small)
    ov, ouv, of = _tube(48, 17, 0.97, 0.5, 1.4)
    ouv = np.stack([0.2 + 0.1 * ouv[:, 0], 0.2 + 0.1 * ouv[:, 1]], axis=1)
    sv, suv, sf = headgraft._lofted(bv2, b_new, b_first, hv2, huv2, h_new, h_first, hk, (0.0, 0.0), 0.1, None,
                                    (ov, ouv, of))
    assert _closed_band(bv2, b_new, hv2, h_new, sv, sf, 80)
    want = 0.2 + 0.1 * (sv[:, 1] - 0.5) / 0.9
    err = np.abs(suv[:, 1] - want)
    # each position read at its own height (a triangle across the texture's own seam reads round one corner)
    assert np.median(err) < 0.001 and (err < 0.002).mean() > 0.95
    t = suv[sf]
    area = np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1]))
    assert np.median(area) > 1e-6  # each triangle reads its own piece of the neck, not a thin band stretched


@pytest.mark.parametrize("n_head", [40, 23])
def test_loft_joins_the_rings_without_twist_in_evenly_spaced_rows(n_head):
    bv2, b_new, b_first, hv2, huv2, h_new, h_first, hk = _rings(40, n_head)
    sv, suv, sf = headgraft._lofted(bv2, b_new, b_first, hv2, huv2, h_new, h_first, hk, (0.0, 0.0), 0.1)
    assert _closed_band(bv2, b_new, hv2, h_new, sv, sf, 40 + n_head)
    assert not _closed_band(bv2, b_new, hv2, h_new, sv + 10.0, sf, 40 + n_head)
    tri = sv[sf]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    c = tri.mean(axis=1)
    assert ((n[:, 0] * c[:, 0] + n[:, 2] * c[:, 2]) > 0).all()  # facing out
    # no twist: the middle rows stand at even angles round the axis, and no triangle spans more than a column or two
    inner = (sv[:, 1] > 0.6 + 1e-6) & (sv[:, 1] < 1.3 - 1e-6)
    cols = max(2 * 40, 2 * n_head)  # one column per ring vertex of the larger ring (two cut edges per square)
    a = np.arctan2(sv[inner, 2], sv[inner, 0])
    k = (a + np.pi) / (2 * np.pi) * cols - 0.5
    assert np.allclose(k, np.round(k), atol=1e-6)
    ta = np.arctan2(tri[:, :, 2], tri[:, :, 0])
    spread = np.abs(np.angle(np.exp(1j * (ta - ta[:, :1])))).max(axis=1)
    assert spread.max() < 2.5 * 2 * np.pi / min(2 * 40, 2 * n_head)  # within the coarser ring's own spacing
    # rows about one edge apart (0.7 up and 0.1 in, edge 0.1: eight rows, seven inside), evenly spaced on upright
    # rings (each row's height varies a little round the neck with the head's ring off the middle)
    y = np.sort(sv[inner, 1])
    rows = np.split(y, np.where(np.diff(y) > 0.02)[0] + 1)
    assert len(rows) == 7 and max(np.ptp(r) for r in rows) < 0.01
    gaps = np.diff(np.concatenate([[0.6], [r.mean() for r in rows], [1.3]]))
    assert gaps.max() < 1.25 * gaps.min()
    # texture read from the head's throat, every triangle with some area
    assert (suv >= 0).all() and (suv <= 1).all()
    t = suv[sf]
    area = np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1]))
    assert (area > 0).all()
    # ... read along the throat, not from a few spots: away from the tube's own texture seam (where u runs from 1 back
    # to 0, at the back) hardly any triangle falls back to the small stand-in triangle
    stand_in = np.isclose(area, headgraft.LOFT_UV_DOT ** 2, rtol=1e-3)
    away = np.abs(np.arctan2(c[:, 2], c[:, 0])) < np.radians(160)
    assert stand_in[away].mean() < 0.03


def test_loft_leaves_each_ring_along_its_surface_within_the_cap():
    # a body that leans out going up (a cone, dr/dy 0.3) and one that leans out steeply (2.0): the slope read at the
    # ring follows the first and is held to LOFT_SLOPE_MAX on the second
    for lean, want in ((0.3, 0.3), (2.0, headgraft.LOFT_SLOPE_MAX)):
        v, uv, f = _tube(40, 4, 1.0, 0.0, 1.0)
        v[:, [0, 2]] *= (1.0 + lean * v[:, 1:2]) / 1.0
        cross = (v[f][:, :, 1].min(axis=1) < 0.6) & (v[f][:, :, 1].max(axis=1) > 0.6)
        v2, _, new, _ = headgraft._split(v, uv, f[cross], 0.6, keep_above=False)
        loop = headgraft._ring_loop(v2, new, len(v))[0]
        s = headgraft._edge_slope(loop, v2, new, len(v), (0.0, 0.0))
        assert np.allclose(s, want, atol=0.02)


def test_seam_check_passes_a_lofted_strip_and_fails_one_turned_over():
    bv2, b_new, b_first, hv2, huv2, h_new, h_first, hk = _rings(40, 23)
    sv, _, sf = headgraft._lofted(bv2, b_new, b_first, hv2, huv2, h_new, h_first, hk, (0.0, 0.0), 0.1)
    good = headgraft.seam_check(sv, sf, bv2, b_new, b_first, hv2, h_new, h_first, (0.0, 0.0))
    assert good["ok"] and good["folded"] == 0.0 and good["missed"] == []
    assert good["seam"]["body"] < 30 and good["seam"]["head"] < 30
    # a sixth of the strip's faces turned over (a strip folded back on itself there): fails on both counts
    c = sv[sf].mean(axis=1)
    turn = np.abs(np.arctan2(c[:, 2], c[:, 0]) - np.pi / 2) < np.pi / 6
    bad_f = sf.copy()
    bad_f[turn] = bad_f[turn][:, ::-1]
    bad = headgraft.seam_check(sv, bad_f, bv2, b_new, b_first, hv2, h_new, h_first, (0.0, 0.0))
    assert not bad["ok"] and bad["folded"] > headgraft.FOLD_SHARE
    assert max(bad["seam"].values()) > headgraft.SEAM_SHARP
    # a strip that misses its rings (moved off them) is no join
    off = headgraft.seam_check(sv + np.array([0.0, 0.0, 1e-3]), sf, bv2, b_new, b_first, hv2, h_new, h_first, (0.0, 0.0))
    assert not off["ok"] and off["missed"] == ["body", "head"]
    # ... but one off by a rounding error is still on them
    assert headgraft.seam_check(sv + 1e-9, sf, bv2, b_new, b_first, hv2, h_new, h_first, (0.0, 0.0))["ok"]


def test_seam_check_passes_a_good_join_beside_an_inner_wall_the_cut_also_crosses():
    # the head's neck a double skin at the ring (an inner wall facing in, just inside): the cut pieces hold a second
    # loop the strip does not join, which must not count against it
    bv2, b_new, b_first, hv2, huv2, h_new, h_first, hk = _rings(40, 23)
    wv, wuv, wf = _tube(23, 8, 0.85, 0.9, 2.0, centre=(0.03, 0.0))
    wf = wf[:, ::-1]
    cw = (wv[wf][:, :, 1].min(axis=1) < 1.3) & (wv[wf][:, :, 1].max(axis=1) > 1.3)
    wv2, _, w_new, _ = headgraft._split(wv, wuv, wf[cw], 1.3, keep_above=True)
    sv, _, sf = headgraft._lofted(bv2, b_new, b_first, hv2, huv2, h_new, h_first, hk, (0.0, 0.0), 0.1)
    # one vertex list: the head's and the wall's old vertices first, then both rings' new ones
    nh, nw = h_first, len(wv)
    hv3 = np.concatenate([hv2[:nh], wv, hv2[nh:], wv2[nw:]])
    h_idx = np.where(h_new < nh, h_new, h_new + nw)
    w_idx = np.where(w_new < nw, w_new + nh, w_new - nw + len(hv2) + nw)
    check = headgraft.seam_check(sv, sf, bv2, b_new, b_first, hv3, np.concatenate([h_idx, w_idx]), nh + nw, (0.0, 0.0))
    assert check["ok"] and check["missed"] == []


def test_head_ring_sits_most_of_the_way_up_but_clear_of_the_chin():
    # cut at 0, chin at 0.1, top-to-chin 1: the ring at HEAD_RING_LIFT of the way up
    assert np.isclose(headgraft._head_ring(0.0, 0.001, 0.1, 1.0), headgraft.HEAD_RING_LIFT * 0.1)
    # a short neck (chin 0.02 over the cut): held RING_CHIN_MIN of top-to-chin under the chin
    assert np.isclose(headgraft._head_ring(0.0, 0.001, 0.02, 1.0), 0.02 - headgraft.RING_CHIN_MIN)
    # no room at all: never under one edge over the cut
    assert np.isclose(headgraft._head_ring(0.0, 0.004, 0.005, 1.0), 0.004)


def test_fit_lofted_evens_out_a_spike_and_holds_the_range():
    a = np.linspace(-np.pi, np.pi, 80, endpoint=False)
    q = np.ones_like(a)
    q[np.abs(a - np.pi / 2) < 0.1] = 1.4  # the body's old chin read at the front
    out = headgraft._fit_lofted(a, q)
    lo, hi = headgraft.LOFT_FIT
    assert (out >= lo - 1e-9).all() and (out <= hi + 1e-9).all()
    assert out.max() < 1.15 + 1e-9 and out.max() - out.min() < 0.15
    assert np.allclose(headgraft._fit_lofted(a, np.full_like(a, 1.05)), 1.05)


def test_rim_shift_follows_the_collar_round_the_neck_and_wraps():
    bins = 12
    mids = -np.pi + (np.arange(bins) + 0.5) * 2 * np.pi / bins
    tops = 1.0 + 0.1 * np.cos(mids)  # high at +x, low at -x
    rim = headgraft._rim_offsets(tops, (0.0, 0.0))
    assert abs(float(np.median(rim["off"]))) < 1e-12
    at = lambda a: float(headgraft._rim_shift(rim, np.array([[np.cos(a), 0.0, np.sin(a)]]))[0])
    assert at(0.0) > 0.05 and at(np.pi) < -0.05
    # no jump across the back (angle +-pi), where the slices wrap
    assert abs(at(np.pi - 1e-6) - at(-np.pi + 1e-6)) < 1e-4


def test_ring_ratio_matches_each_vertex_to_the_body_surface_at_its_angle():
    a = np.linspace(-np.pi, np.pi, 30, endpoint=False)
    ring = np.stack([0.8 * np.cos(a), np.zeros_like(a), 0.8 * np.sin(a)], axis=1)
    b = np.linspace(-np.pi, np.pi, 200, endpoint=False)
    inner = np.stack([1.0 * np.cos(b), np.zeros_like(b), 1.0 * np.sin(b)], axis=1)
    outer = np.stack([1.3 * np.cos(b), np.zeros_like(b), 1.3 * np.sin(b)], axis=1)  # a shirt collar further out
    ang, q = headgraft._ring_ratio(ring, np.concatenate([inner, outer]), (0.0, 0.0))
    assert np.all(np.diff(ang) > 0)
    assert np.allclose(q, 1.0 / 0.8, atol=1e-3)


def test_neck_level_finds_the_narrow_round_part():
    # a neck (radius 0.5) between shoulders (wide, open at the front) and a head (radius 0.8)
    nv, nuv, nf = _tube(36, 6, 0.5, 0.0, 1.0)
    sv, suv, sf = _tube(36, 2, lambda t: 1.6 + 0.0 * t, -1.0, 0.0)
    sf = sf[np.sin(sv[sf][:, :, 2].mean(axis=1) / 1.6 * np.pi) < 0.9]  # a gap at the front
    hv, huv, hf = _tube(36, 4, 0.8, 1.0, 2.0)
    v = np.concatenate([sv, nv, hv])
    f = np.concatenate([sf, nf + len(sv), hf + len(sv) + len(nv)])
    level = headgraft._neck_level(v, f, -0.8, 1.8, (0.0, 0.0), head_width=1.8)
    assert level is not None
    _, y, axis, r = level
    assert 0.0 < y < 1.0 and np.allclose(r, 0.5, atol=0.02) and np.hypot(*axis) < 0.02


def test_facing_out_tells_the_skin_from_a_thin_shells_inner_wall():
    v, _, f = _tube(24, 4, 1.0, 0.0, 1.0)
    assert headgraft._facing_out(v, f, (0.0, 0.0)).all()
    assert not headgraft._facing_out(v, f[:, ::-1], (0.0, 0.0)).any()


def test_ring_is_the_outer_wall_of_a_thin_shell():
    # a neck built as a thin shell: an inner wall facing the axis just inside the skin
    vo, _, fo = _tube(36, 4, 1.0, 0.0, 1.0)
    vi, _, fi = _tube(36, 4, 0.9, 0.0, 1.0)
    v = np.concatenate([vo, vi])
    f = np.concatenate([fo, fi[:, ::-1] + len(vo)])
    lo, hi = v[f][:, :, 1].min(axis=1), v[f][:, :, 1].max(axis=1)
    cross = (lo < 0.6) & (hi > 0.6)
    pairs = headgraft._face_pairs(v, f)
    out = headgraft._facing_out(v, f, (0.0, 0.0))
    ring = headgraft._ring_faces(v, f, cross & out, (0.0, 0.0), pairs)
    assert ring.any() and (ring <= (np.arange(len(f)) < len(fo))).all()
    # without the facing rule the innermost wall wins, which nobody sees
    inner = headgraft._ring_faces(v, f, cross, (0.0, 0.0), pairs)
    assert (inner <= (np.arange(len(f)) >= len(fo))).all()


def test_ring_goes_round_a_neck_with_faces_turned_inward_and_they_are_turned_back():
    # a neck with two patches of faces turned inward (as a head build's neck can come out), which split its outward
    # faces at the ring into two pieces, one running far up the neck; a flap hanging down and out from the neck's top
    # edge, facing in; and a thin shell's inner wall just inside the neck, facing in
    nv, _, nf = _tube(36, 7, 1.0, 0.0, 0.7)
    fv, _, ff = _tube(36, 2, 1.0, 0.0, 1.0)
    t = fv[:, 1].copy()
    fv[:, [0, 2]] *= (1.0 + 2.0 * t)[:, None]
    fv[:, 1] = 0.7 - 0.2 * t  # its top edge on the neck's top edge at 0.7
    wv, _, wf = _tube(36, 7, 0.95, 0.0, 0.7)
    v = np.concatenate([nv, fv, wv])
    f = np.concatenate([nf, ff + len(nv), wf[:, ::-1] + len(nv) + len(fv)])
    n = np.arange(len(f))
    neck, flap = n < len(nf), (n >= len(nf)) & (n < len(nf) + len(ff))
    c = v[f].mean(axis=1)
    ang = np.degrees(np.arctan2(c[:, 2], c[:, 0])) % 360
    turned = neck & ((((ang > 50) & (ang < 70)) & (c[:, 1] > 0.6)) | (((ang > 195) & (ang < 255)) & (c[:, 1] > 0.1)))
    assert turned.sum() > headgraft.TIDY_SMALL
    f[turned] = f[turned][:, ::-1]
    if headgraft._facing_out(v, f[flap], (0.0, 0.0)).any():
        f[flap] = f[flap][:, ::-1]
    lo, hi = v[f][:, :, 1].min(axis=1), v[f][:, :, 1].max(axis=1)
    cross = (lo < 0.65) & (hi > 0.65)
    assert (cross & turned).any() and (cross & flap).any()
    pairs = headgraft._face_pairs(v, f)
    out = headgraft._facing_out(v, f, (0.0, 0.0))
    alone = headgraft._ring_faces(v, f, cross & out, (0.0, 0.0), pairs)
    assert alone.sum() < (cross & neck).sum()  # one piece of the neck only: its back left open
    ring = headgraft._ring_faces(v, f, cross & out, (0.0, 0.0), pairs, cross & ~out)
    assert (ring == (cross & neck)).all()
    # the whole turned patch, up and down the neck, is turned back; the flap and the inner wall are not
    layer = headgraft._in_layer(c, headgraft._inner_profile(v, f[out], 0.0, 0.7, (0.0, 0.0), 3.0), (0.0, 0.0))
    back = headgraft._turned_neck(f, ring, out, layer, pairs)
    assert (back == turned).all()


def test_neck_check_fails_a_long_open_edge_in_the_neck_band_and_passes_a_small_gap():
    # a neck tube whose open ends lie outside the band checked
    v, _, f = _tube(36, 10, 1.0, 0.0, 1.0)
    c = v[f].mean(axis=1)
    ang = np.degrees(np.arctan2(c[:, 2], c[:, 0])) % 360
    band = (c[:, 1] > 0.4) & (c[:, 1] < 0.6)
    assert headgraft.neck_check(v, f, (0.0, 0.0), 0.3, 0.7, 3.0)["ok"]
    # two faces missing (a crumpled spot): a loop of a few edges, passes
    small = f[~(band & (ang > 100) & (ang < 110) & (np.arange(len(f)) % 2 == 0))]
    assert headgraft.neck_check(v, small, (0.0, 0.0), 0.3, 0.7, 3.0)["ok"]
    # a strip of the neck missing round a quarter of it (a ring piece not joined): fails
    torn = f[~(band & (ang > 90) & (ang < 180))]
    check = headgraft.neck_check(v, torn, (0.0, 0.0), 0.3, 0.7, 3.0)
    assert not check["ok"] and check["loops"][0] >= headgraft.LOOP_MAX
    # the same hole above the band is not the neck's
    assert headgraft.neck_check(v, torn, (0.0, 0.0), 0.65, 0.9, 3.0)["ok"]
    assert "neck" in headgraft.REASONS


def test_neck_check_leaves_out_the_open_edge_of_a_hidden_inner_wall():
    # a closed double shell cut open: the skin joined through the band, and just inside it an inner wall (facing the
    # axis) that ends in the band with an open edge all round
    v, _, f = _tube(36, 10, 1.0, 0.0, 1.0)
    vi, _, fi = _tube(36, 5, 0.97, 0.5, 1.0)
    fi = fi[:, ::-1] + len(v)
    both = np.concatenate([f, fi])
    check = headgraft.neck_check(np.concatenate([v, vi]), both, (0.0, 0.0), 0.3, 0.7, 3.0)
    assert check["ok"] and check["inner"] and check["inner"][0] >= headgraft.LOOP_MAX
    # an inward sheet with no skin over it (the inside of kept hair, its outside dropped) still fails
    check = headgraft.neck_check(np.concatenate([v, vi * [1.5, 1.0, 1.5]]), both, (0.0, 0.0), 0.3, 0.7, 3.0)
    assert not check["ok"]
    # the same wall facing out (a torn hem standing in the band) still fails
    outward = np.concatenate([f, fi[:, ::-1]])
    check = headgraft.neck_check(np.concatenate([v, vi]), outward, (0.0, 0.0), 0.3, 0.7, 3.0)
    assert not check["ok"] and check["loops"][0] >= headgraft.LOOP_MAX
