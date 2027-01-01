"""vgac/srcproject.py, the face region (docs/AFTER-TEST-CHANGES.md D2 items 5 to 8), on synthetic models (no Blender, no
card): side and back views stay off the face, contradicting turns are refused, unpainted face texels take a skin
tone, and the head is fitted on its own."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vgac import face, facemarks, lipmarks, srcproject

from tests.test_srcproject import SIZE, T, model, picture, soft_base


def fitted(name: str, yaw: float = 0.0, **kw):  # noqa: ANN003, ANN201
    mesh = model()
    tex = soft_base()
    centre, scale = srcproject.model_frame(mesh)
    pic, alpha = srcproject.prepare_picture(picture(), SIZE)
    v = srcproject.fit_view(mesh, tex, pic, alpha, name, [yaw], centre, scale, size=SIZE, use_flow=False, **kw)
    return mesh, tex, v


def disc_zone(mesh, tex, r_px: float = 50.0) -> dict:  # noqa: ANN001
    """A face region by hand: a disc in the middle of a front picture of the quad."""
    centre, scale = srcproject.model_frame(mesh)
    cam = face.Camera(target=centre, yaw_deg=0.0, scale=scale, size=SIZE)
    view = face.render_view(mesh, tex, cam)
    ys, xs = np.mgrid[0:SIZE, 0:SIZE] + 0.5
    disc = (np.hypot(xs - SIZE / 2, ys - SIZE / 2) < r_px) & view["mask"]
    return {"found": True, "cam": cam, "z": view["raster"]["z"], "weight": disc.astype(np.float64), "view": view}


def test_zone_texels_are_the_region_seen_from_the_front() -> None:
    mesh = model(with_back=True)
    tex = soft_base()
    atlas = srcproject.Atlas(mesh, T)
    zone = disc_zone(mesh, tex)
    zt = srcproject.zone_texels(atlas, zone)
    front = atlas.pos[:, 2] > -0.5
    centre = front & (np.hypot(atlas.pos[:, 0], atlas.pos[:, 1]) < 0.15)
    assert zt["face"][centre].min() > 0.9
    assert zt["face"][~front].max() == 0.0  # the back quad is behind: never in the face region
    assert zt["face"][front & (np.hypot(atlas.pos[:, 0], atlas.pos[:, 1]) > 0.35)].max() == 0.0
    assert srcproject.zone_texels(atlas, None) is None
    assert srcproject.zone_texels(atlas, {"found": False}) is None


def test_side_and_back_views_stay_off_the_face_region() -> None:
    mesh, tex, v = fitted("left")
    assert v.ok
    srcproject.prepare_gates(v)
    atlas = srcproject.Atlas(mesh, T)
    free = srcproject.project_view(atlas, v)
    atlas.zone = srcproject.zone_texels(atlas, disc_zone(mesh, tex))
    kept_off = srcproject.project_view(atlas, v)
    w_free, w_off = np.zeros(atlas.idx.size), np.zeros(atlas.idx.size)
    w_free[free["sel"]], w_off[kept_off["sel"]] = free["w"], kept_off["w"]
    inside = atlas.zone["face"] > 0.99
    assert w_free[inside].min() > 0.01
    assert w_off[inside].max() == 0.0
    assert v.stats["removed_by_face_region"] > 0.0
    outside = atlas.zone["face"] == 0.0
    assert np.allclose(w_off[outside], w_free[outside])


def test_the_front_and_three_quarter_views_still_paint_the_face() -> None:
    for name in ("source", "quarter", "quarter2"):
        mesh, tex, v = fitted(name)
        srcproject.prepare_gates(v)
        atlas = srcproject.Atlas(mesh, T)
        atlas.zone = srcproject.zone_texels(atlas, disc_zone(mesh, tex))
        p = srcproject.project_view(atlas, v)
        w = np.zeros(atlas.idx.size)
        w[p["sel"]] = p["w"]
        assert w[atlas.zone["face"] > 0.99].min() > 0.01, name
        assert v.stats["removed_by_face_region"] == 0.0


def test_no_head_no_face_region() -> None:
    z = srcproject.face_zone(model(), soft_base())
    assert z["found"] is False and z["reason"] == "no_head"


def turned(**yaws: float) -> dict:
    out = {}
    for n, y in yaws.items():
        v = srcproject.View(n, 1.0)
        v.ok, v.info = True, {"name": n, "yaw": y}
        out[n] = v
    return out


def test_a_back_view_fitted_near_the_front_is_refused() -> None:
    f = turned(source=0.0, back=140.0)
    assert srcproject.refuse_contradicting_turns(f, 0.0) == {}
    f = turned(source=60.0, back=160.0)
    out = srcproject.refuse_contradicting_turns(f, *srcproject.front_turn(f)[:1])
    assert set(out) == {"back"} and not f["back"].ok
    assert "contradicts the front" in f["back"].info["refused"] and f["back"].info["turn_from_front_deg"] == 100.0


def test_left_and_right_on_one_side_refuse_the_one_that_belongs_on_the_other() -> None:
    f = turned(left=95.0, right=102.5)  # the stored M1-outfit2 run: both side views drawn facing the same way
    assert set(srcproject.refuse_contradicting_turns(f, 0.0)) == {"right"}
    assert f["left"].ok and not f["right"].ok
    f = turned(left=-80.0, right=-100.0)
    assert set(srcproject.refuse_contradicting_turns(f, 0.0)) == {"left"}
    f = turned(left=65.0, right=-105.0)  # turned with the model: judged against the front's own turn
    assert srcproject.refuse_contradicting_turns(f, -27.5) == {}
    f = turned(left=20.0, right=-90.0)
    assert set(srcproject.refuse_contradicting_turns(f, 0.0)) == {"left"}  # a side view seen from the front


def test_three_quarter_views_take_their_sides_from_the_built_from_picture() -> None:
    pic = turned(picture=-45.0)["picture"]
    pic.info["front_view"] = False
    f = turned(quarter=-42.5, quarter2=-20.0)  # the stored M1-outfit1 run: both drawn from the picture's side
    out = srcproject.refuse_contradicting_turns(f, 0.0, pic)
    assert set(out) == {"quarter2"} and f["quarter"].ok
    f = turned(quarter=40.0, quarter2=-30.0)  # no built-from three-quarter picture: the usual sides, nothing refused
    assert srcproject.refuse_contradicting_turns(f, 0.0) == {}


def test_a_creature_view_fitted_far_from_its_label_is_refused_and_a_correct_one_kept() -> None:
    # a labelled 45-degree quarter fitted at -50 (95 degrees off) is refused for a quadruped and kept for a humanoid
    f = turned(quarter=-50.0)
    out = srcproject.refuse_off_label_turns(f, None, None, "quadruped")
    assert set(out) == {"quarter"} and not f["quarter"].ok
    assert "contradicts its label" in f["quarter"].info["refused"]
    assert f["quarter"].info["turn_from_label_deg"] == -95.0
    f = turned(quarter=-50.0)
    assert srcproject.refuse_off_label_turns(f, None, None, "humanoid") == {} and f["quarter"].ok
    # a view 82.5 degrees off its label is inside the 90 degree guard and kept; a planted 45 degree guard would refuse it
    f = turned(quarter=-37.5)
    assert srcproject.refuse_off_label_turns(f, None, None, "quadruped") == {} and f["quarter"].ok
    # a correct view at 45 searched at 40 is kept for a quadruped
    f = turned(quarter=40.0)
    assert srcproject.refuse_off_label_turns(f, None, None, "quadruped") == {} and f["quarter"].ok
    # the built-from picture takes its label from the drawn view it was made as; a picture with no label is never refused
    pic = turned(picture=-50.0)["picture"]
    assert set(srcproject.refuse_off_label_turns({}, pic, "quarter", "winged")) == {"picture"} and not pic.ok
    pic = turned(picture=-50.0)["picture"]
    assert srcproject.refuse_off_label_turns({}, pic, None, "winged") == {} and pic.ok


def test_the_front_turn_comes_from_the_first_frontal_picture() -> None:
    f = turned(source=332.5, front=-2.5, picture=40.0)
    assert srcproject.front_turn(f, 5.0) == (332.5, "source")
    f["source"].ok = False
    assert srcproject.front_turn(f, 5.0) == (-2.5, "front")
    f["front"].ok = False
    assert srcproject.front_turn(f, 5.0) == (5.0, "head")  # a three-quarter picture is not a front


SKIN = np.array([0.82, 0.62, 0.52])


def test_unpainted_face_texels_take_the_painted_skin_tone() -> None:
    mesh = model()
    atlas = srcproject.Atlas(mesh, T)
    x, y = atlas.pos[:, 0], atlas.pos[:, 1]
    base = np.full((T, T, 3), 0.45)
    flat = base.reshape(-1, 3)
    eye = (np.hypot(x - 0.12, y - 0.05) < 0.06)  # a dark feature of the model's own colour, right of the middle
    flat[atlas.idx[eye]] = (0.1, 0.08, 0.06)
    alpha = (x < 0.0).astype(np.float64)  # the picture painted the left half only, in skin
    paint = np.tile(SKIN, (atlas.idx.size, 1)) * (1 + 0.02 * np.sin(40 * y))[:, None]
    face_w = (np.hypot(x, y) < 0.3).astype(np.float64)
    hair = (y > 0.2) & (np.abs(x) < 0.1)  # the model's hair inside the face region: never filled
    zt = {"face": face_w, "keep": hair}
    info: dict = {}
    new = srcproject.finish(atlas, base, paint, alpha, zt, info).reshape(-1, 3)[atlas.idx]
    plain = srcproject.finish(atlas, base, paint, alpha).reshape(-1, 3)[atlas.idx]
    inner = ~atlas.is_gut
    assert np.abs(new[eye & inner] - SKIN).max() < 0.05  # the model's own eye is gone under skin
    assert np.abs(plain[eye & inner] - SKIN).max() > 0.3  # (it stayed before)
    assert np.allclose(new[hair & inner & (alpha < 0.5)], plain[hair & inner & (alpha < 0.5)])
    out = (face_w == 0) & inner
    assert np.allclose(new[out], plain[out])
    assert info["fill"][eye & inner].min() > 0.99 and info["fill"][alpha > 0.5].max() == 0.0


def test_skin_comes_from_the_model_when_the_face_was_not_painted() -> None:
    mesh = model()
    atlas = srcproject.Atlas(mesh, T)
    x, y = atlas.pos[:, 0], atlas.pos[:, 1]
    base = np.full((T, T, 3), 0.0)
    flat = base.reshape(-1, 3)
    flat[atlas.idx] = SKIN
    eye = np.hypot(x - 0.12, y - 0.05) < 0.05
    flat[atlas.idx[eye]] = (0.1, 0.08, 0.06)
    alpha = np.zeros(atlas.idx.size)
    zt = {"face": (np.hypot(x, y) < 0.3).astype(np.float64), "keep": np.zeros(atlas.idx.size, dtype=bool)}
    new = srcproject.finish(atlas, base, np.zeros((atlas.idx.size, 3)), alpha, zt).reshape(-1, 3)[atlas.idx]
    assert np.abs(new[eye & ~atlas.is_gut] - SKIN).max() < 0.05


def head_view(z: np.ndarray, img: np.ndarray, region: np.ndarray) -> tuple[dict, dict, face.Camera]:
    S = z.shape[0]
    ys, xs = np.where(region)
    info = {"region": region, "skin": list(face.to_lab(SKIN[None, None])[0, 0]), "nose": (S // 2, S // 2 + 10),
            "box": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())), "width_px": float(xs.max() - xs.min())}
    view = {"image": img, "mask": np.isfinite(z), "raster": {"z": z}}
    return view, info, face.Camera(target=np.zeros(3), yaw_deg=0.0, scale=0.25, size=S)


def test_glasses_and_hair_keep_their_colour() -> None:
    S = 256
    Y, X = np.mgrid[0:S, 0:S] + 0.5
    head = np.hypot(X - S / 2, (Y - S / 2) / 1.3) < 100
    z = np.where(head, 0.0, np.inf)
    lens = np.hypot(X - 95, Y - 120) < 22  # a solid lens 1 cm in front of the face
    z = np.where(lens, -0.01, z)
    region = head & (Y > 70)
    img = np.where(head[..., None], SKIN, 0.25)
    img = np.where((head & (Y <= 70))[..., None], np.array([0.15, 0.1, 0.05]), img)  # dark hair on top
    view, info, cam = head_view(z, img, region)
    keep = srcproject.never_skin(view, info, cam)
    assert keep[lens].mean() > 0.95
    rim = (np.hypot(X - 95, Y - 120) > 20) & (np.hypot(X - 95, Y - 120) < 24)
    assert keep[rim].mean() > 0.95
    assert keep[head & (Y <= 60)].mean() > 0.95  # the hair
    other_eye = np.hypot(X - 161, Y - 120) < 15
    assert keep[other_eye].mean() == 0.0  # bare skin around the other eye is free to fill


def head_from(mesh, tex, rect=(40, 216, 40, 216)):  # noqa: ANN001, ANN201
    """A stand-in head view: the picture fitted from the front, named as the head view, with its own zone picture."""
    centre, scale = srcproject.model_frame(mesh)
    pic, alpha = srcproject.prepare_picture(picture(rect), SIZE)
    v = srcproject.fit_view(mesh, tex, pic, alpha, srcproject.HEAD_VIEW, [0.0], centre, scale, size=SIZE, use_flow=False)
    v.zone_img = np.zeros((SIZE, SIZE))
    v.zone_img[: SIZE // 2] = 1.0  # the upper half only ("above the neck")
    srcproject.prepare_gates(v, {"disc": True, "stretch": True, "agree": False, "flowsat": False})
    return v


def test_a_view_paints_inside_its_own_zone_only() -> None:
    mesh, tex = model(), soft_base()
    v = head_from(mesh, tex)
    atlas = srcproject.Atlas(mesh, T)
    p = srcproject.project_view(atlas, v)
    y = atlas.pos[p["sel"], 1]
    assert y.min() > -0.05 and (y > 0.2).any()


def test_the_head_view_comes_first_even_when_the_whole_body_fit_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    mesh, tex = model(), soft_base()
    rec = {"name": "head", "picture": "source", "how": "eyes and mouth"}

    def fresh_head(*a, **k):
        # paint releases a view's buffers once used, so each paint gets its own head view, as fit_head makes in the app
        hv = head_from(mesh, tex)
        hv.info = rec
        return hv, rec

    monkeypatch.setattr(srcproject, "face_zone", lambda *a, **k: {"found": False, "reason": "test"})
    monkeypatch.setattr(srcproject, "fit_head", fresh_head)
    # the body fits: the head view is first, the body's original after it, the built-from picture after that
    r = srcproject.paint(mesh, tex, picture(), source=picture(), size=SIZE, picture_yaws=[0.0])
    assert r["applied"]
    assert list(r["metrics"]["srcproject_share_by_view"]) == ["head", "source", "picture"]
    assert r["metrics"]["srcproject_measured_against"] == "source"
    assert r["metrics"]["srcproject_views"]["head"]["picture"] == "source"
    # every whole-body fit refused (an outline match nothing reaches): the head alone still paints
    r = srcproject.paint(mesh, tex, picture(), size=SIZE, picture_yaws=[0.0], min_iou=1.01)
    assert r["metrics"]["srcproject_views"]["picture"].get("refused")
    assert list(r["metrics"]["srcproject_share_by_view"]) == ["head"]
    assert r["metrics"]["srcproject_share_by_view"]["head"] > 0.05


def test_no_face_no_head_view() -> None:
    v, rec = srcproject.fit_head(model(), {"found": False, "reason": "no_head"}, [("source", picture())], 0.001)
    assert v is None and "not found" in rec["refused"]


def test_the_local_finder_answers_without_a_card(monkeypatch: pytest.MonkeyPatch) -> None:
    pts = {"eyes": [(60.0, 40.0), (40.0, 40.0)], "mouth": (50.0, 70.0), "left": (42.0, 70.0), "right": (58.0, 70.0)}
    monkeypatch.setattr(lipmarks, "available", lambda: True)
    monkeypatch.setattr(lipmarks, "find", lambda img: pts)
    info = {"nose": (50, 55), "width_px": 60.0}
    img = np.zeros((100, 100, 3))
    assert facemarks.find(img, info) is None  # nothing set: the darkest-spot finder is used, as before
    tok = facemarks.use_local()
    try:
        assert facemarks.active()
        m = facemarks.find(img, info)
    finally:
        facemarks.done_local(tok)
    assert m["how"] == "mediapipe" and m["eyes"] == [(40.0, 40.0), (60.0, 40.0)] and m["mouth_corners"] == [(42.0, 70.0), (58.0, 70.0)]
    assert not facemarks.active()
    monkeypatch.setattr(lipmarks, "find", lambda img: {**pts, "mouth": (50.0, 20.0)})  # a mouth above the nose: not the model's
    tok = facemarks.use_local()
    try:
        assert facemarks.find(img, info) is None
    finally:
        facemarks.done_local(tok)


def test_a_failed_upscale_is_said_and_shown_as_a_warning() -> None:
    from vgac.stages import prep

    fail = {"upscaled": [], "failed": {k: "All connection attempts failed" for k in ("picture", "source", "left")}}
    note = srcproject.upscale_note(fail)
    assert note.startswith("3 of 3 pictures could not be made sharper") and "smaller pictures" in note
    c = prep.upscale_check(fail)
    assert c["passed"] is False and c["severity"] == "warn" and c["help"] == note
    assert srcproject.upscale_note({"upscaled": [], "skipped": "no card to draw on"}).startswith("The pictures were not")
    assert prep.upscale_check({"upscaled": [], "skipped": "no card to draw on"}) is None  # noted, not warned
    assert prep.upscale_check({"upscaled": ["picture", "source"], "model": ["x"]}) is None
    assert prep.upscale_check(None) is None
    checks = prep.prep_checks({}, {}, {"srcproject_upscale": fail}, "humanoid", None)
    assert any(ch["name"] == "pictures_sharpened" and not ch["passed"] for ch in checks)


def test_the_fill_stays_inside_its_own_area_when_there_is_one() -> None:
    mesh = model()
    atlas = srcproject.Atlas(mesh, T)
    x, y = atlas.pos[:, 0], atlas.pos[:, 1]
    base = np.full((T, T, 3), 0.45)
    alpha = (x < 0.0).astype(np.float64)
    paint = np.tile(SKIN, (atlas.idx.size, 1))
    face_w = (np.hypot(x, y) < 0.3).astype(np.float64)
    box = ((np.abs(x - 0.1) < 0.08) & (np.abs(y) < 0.08)).astype(np.float64)
    info: dict = {}
    zt = {"face": face_w, "keep": np.zeros(atlas.idx.size, dtype=bool), "fill": box}
    new = srcproject.finish(atlas, base, paint, alpha, zt, info).reshape(-1, 3)[atlas.idx]
    plain = srcproject.finish(atlas, base, paint, alpha).reshape(-1, 3)[atlas.idx]
    inner = ~atlas.is_gut
    assert np.abs(new[(box > 0) & inner] - SKIN).max() < 0.05
    rim = (face_w > 0) & (box == 0) & (alpha < 0.5) & inner  # the rest of the face keeps the old colour, as before
    assert np.allclose(new[rim], plain[rim])


def test_one_scale_point_fit_and_where_it_moves_points() -> None:
    src = np.array([[400.0, 450.0], [600.0, 450.0], [500.0, 640.0]])
    dst = (src - 512.0) * 1.1 + 512.0 + np.array([12.0, -30.0])
    a = srcproject.fit_points(src, dst, 1024)
    assert abs(a["sx"] - 1.1) < 1e-3 and a["sx"] == a["sy"] and a["residual_px"] < 0.01
    assert np.allclose(srcproject.moved_points(src, a), dst, atol=0.01)
    img = np.zeros((1024, 1024))
    img[450, 400] = 1.0  # face.apply_alignment puts the pixel where moved_points says
    out = face.apply_alignment(img, a)
    y, x = np.unravel_index(int(np.argmax(out)), out.shape)
    assert abs(x + 0.5 - dst[0, 0]) <= 1.0 and abs(y + 0.5 - dst[0, 1]) <= 1.0


def test_a_squashed_head_fit_is_fitted_again_with_one_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    pts = np.array([[400.0, 450.0], [600.0, 450.0], [500.0, 640.0]])
    monkeypatch.setattr(srcproject, "head_points", lambda img: pts)
    even = {"sx": 0.9, "sy": 0.92, "tx": 0.0, "ty": 0.0, "centre": (512.0, 512.0), "score": 0.5}
    assert srcproject.limit_squash(None, None, even, 1024) is even
    squashed = {**even, "sx": 0.87, "sy": 0.81}
    a = srcproject.limit_squash(None, None, squashed, 1024)
    assert a["sx"] == a["sy"] and "one scale" in a["squash"] and a["score"] == 0.5


def test_no_body_fit_paints_where_a_head_view_paints() -> None:
    N = 6
    atlas = type("A", (), {"idx": np.arange(N)})()
    img = lambda c: np.full((4, 4, 3), c)  # noqa: E731
    sp = np.full((N, 2), 2.0)
    head = {"sel": np.arange(N), "sp": sp, "w": np.array([0.5, 0.2, 0.08, 0.05, 0.0, 0.0])}
    side = {"sel": np.arange(N), "sp": sp, "w": np.array([0.3, 0.3, 0.3, 0.3, 0.3, 0.3])}
    body = {"sel": np.arange(N), "sp": sp, "w": np.full(N, 0.6)}
    paint, alpha, dom = srcproject.blend(atlas, [head, side, body], [img(0.9), img(0.5), img(0.1)], 3, [True, True, False])
    assert dom[0] == 0 and dom[1] == 0  # the front head view where it sees well
    assert paint[0, 0] > 0.85 and (dom != 2).all()  # no body colour under the head views (they blend among themselves)
    assert paint[:, 0].min() >= 0.5 - 1e-6
    assert dom[4] == 1 and dom[5] == 1  # the side head view where the front does not reach
    assert np.allclose(paint[4:], 0.5, atol=0.01)  # and the body stays off under it too
    plain, _, dom2 = srcproject.blend(atlas, [head, body], [img(0.9), img(0.1)], 2, [True, False])
    assert dom2[5] == 1 and dom2[0] == 0  # no head paint at all: the body paints there


def test_a_three_quarter_head_takes_its_body_turn_unless_that_contradicts_the_front() -> None:
    v = srcproject.View("quarter", 0.5)
    v.info = {"yaw": 47.5, "refused": "silhouette match 0.827 is under 0.85"}
    assert srcproject.side_head_yaw("quarter", v, 0.0) == (47.5, "its whole-body fit")
    v.info = {"yaw": -45.0}  # the stored W1-outfit1 run: 12 degrees from the turned face, that side is skipped
    assert srcproject.side_head_yaw("quarter2", v, -33.4)[0] is None
    v.info = {"yaw": 20.0, "refused": "its turn contradicts the front: ..."}
    assert srcproject.side_head_yaw("quarter2", v, 0.0)[0] is None
    assert srcproject.side_head_yaw("quarter2", None, 5.0)[0] == 5.0 - srcproject.SIDE_HEAD_YAW


def test_one_head_view_per_side_and_within_its_turn() -> None:
    assert srcproject.one_head_per_side({"quarter": -42.5, "quarter2": -20.0}, -1.4) == {
        "quarter2": "both three-quarter views frame the head from the same side; this one is nearer the front"}
    assert srcproject.one_head_per_side({"quarter": 40.0, "quarter2": -30.0}, 0.0) == {}
    v = srcproject.View("quarter", 0.5)
    v.info = {"yaw": -30.0}
    assert srcproject.side_head_yaw("quarter", v, -180.0)[0] is None  # 150 degrees from the face: not a three-quarter view


def test_the_turn_search_score_is_exactly_the_whole_frame_score() -> None:
    rng = np.random.default_rng(0)
    n = 256
    yy, xx = np.mgrid[0:n, 0:n]
    pm = face.blur(((np.abs(xx - 128) < 30) & (np.abs(yy - 128) < 100)).astype(float), 1.5)
    rm = (np.abs(xx - 131) < 33) & (np.abs(yy - 125) < 97)
    ys, xs = np.nonzero(pm > 0)
    sup = (int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max()))
    for _ in range(200):
        M = srcproject.sim_matrix(rng.uniform(0.6, 1.4), rng.uniform(-0.1, 0.1), rng.uniform(-60, 60), rng.uniform(-60, 60), n)
        assert srcproject.iou_warped(pm, sup, M, rm, int(rm.sum()), n) == srcproject.iou(srcproject.warp_mask(pm, M, n) > 0.5, rm)
    edge = pm.copy()
    edge[:, :3] = 1.0  # a figure touching the edge: warped whole, as before
    ys, xs = np.nonzero(edge > 0)
    sup = (int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max()))
    M = srcproject.sim_matrix(0.9, 0.05, 20.0, 5.0, n)
    assert srcproject.iou_warped(edge, sup, M, rm, int(rm.sum()), n) == srcproject.iou(srcproject.warp_mask(edge, M, n) > 0.5, rm)


def test_a_prepared_picture_is_the_same_and_made_once(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from PIL import Image

    path = tmp_path / "pic.png"
    Image.fromarray((picture() * 255).astype(np.uint8), "RGBA").save(path)
    calls = []
    real = srcproject.prepare_picture
    monkeypatch.setattr(srcproject, "prepare_picture", lambda src, n=None: calls.append(1) or real(src, n))
    prep = srcproject.Prepared()
    a = prep(path, SIZE)
    b = prep(str(path), SIZE)
    assert len(calls) == 1 and a[0] is b[0]
    want = real(path, SIZE)
    assert np.array_equal(a[0], want[0]) and np.array_equal(a[1], want[1])
    with pytest.raises(ValueError):
        a[0][0, 0, 0] = 1.0  # read-only: no caller changes what another reads
    prep(path, SIZE * 2)
    assert len(calls) == 2  # another size is another picture


def test_a_model_built_from_the_second_three_quarter_view_refuses_no_turn_views() -> None:
    def setup():  # noqa: ANN202
        pic = turned(picture=-40.0)["picture"]
        pic.info["front_view"] = False
        return pic, turned(quarter=40.0, quarter2=-40.0, left=90.0, right=-90.0, back=180.0)

    pic, f = setup()  # built from quarter2: the picture is quarter2's, on the - side; quarter is the other side's
    assert srcproject.refuse_contradicting_turns(f, 0.0, pic, "quarter2") == {}
    assert all(v.ok for v in f.values())
    pic, f = setup()  # the same fits read as a quarter build (as before): quarter sits on the wrong side of its picture
    assert set(srcproject.refuse_contradicting_turns(f, 0.0, pic, "quarter")) == {"quarter", "quarter2"}
    pic, f = setup()
    assert set(srcproject.refuse_contradicting_turns(f, 0.0, pic)) == {"quarter", "quarter2"}  # no input_view: quarter
    assert srcproject.other_quarter("quarter2") == "quarter"
    assert srcproject.other_quarter("quarter") == srcproject.other_quarter(None) == "quarter2"


def test_the_box_blur_is_the_same_as_with_index_arrays() -> None:
    def old(a, r):  # noqa: ANN001, ANN202  (face.box_blur before it took slices)
        out = a.astype(np.float64)
        for axis in (0, 1):
            pad = [(0, 0)] * out.ndim
            pad[axis] = (r + 1, r)
            c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis)
            n = out.shape[axis]
            out = (np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis) - np.take(c, np.arange(0, n), axis=axis)) / (2 * r + 1)
        return out

    rng = np.random.default_rng(3)
    for shape, r in (((257, 300), 5), ((128, 96, 3), 12), ((64, 64), 1), ((50, 40, 3), 30)):
        a = rng.random(shape)
        assert np.array_equal(face.box_blur(a, r), old(a, r))
    assert np.array_equal(face.box_blur(np.ones((4, 4)), 0), np.ones((4, 4)))


def test_without_a_face_finder_the_record_says_so(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(lipmarks, "available", lambda: False)
    # the model file is missing here whether or not this checkout has one in its runtime folder
    monkeypatch.setattr(lipmarks, "model_path", lambda: tmp_path / "missing" / "face_landmarker.task")
    assert facemarks.finder() == {"finder": "none"}  # nothing asked for: no finder, nothing missing
    tok = facemarks.use_local()
    try:
        f = facemarks.finder()
        assert f["finder"] == "none" and ("model" in f["missing"] or "package" in f["missing"])
        v, rec = srcproject.fit_side_head(None, None, None, {"found": True}, "quarter", None, 40.0, 0.001)
        assert v is None and rec["refused"].startswith("no face finder: ")
    finally:
        facemarks.done_local(tok)
    monkeypatch.setattr(lipmarks, "available", lambda: True)
    tok = facemarks.use_local()
    try:
        assert facemarks.finder() == {"finder": "processor"}
    finally:
        facemarks.done_local(tok)


def test_the_projection_records_its_face_finder() -> None:
    r = srcproject.paint(model(), soft_base(), picture(), mode="off", size=SIZE, picture_yaws=[0.0])
    assert r["metrics"]["srcproject_face_finder"] == {"finder": "none"}
    r = srcproject.paint(model(), soft_base(), picture(), mode="off", size=SIZE, picture_yaws=[0.0], min_iou=1.01)
    assert r["metrics"]["srcproject_face_finder"] == {"finder": "none"}  # also when every picture is refused


def test_a_head_view_never_paints_its_pictures_outermost_rows() -> None:
    S = 1000
    a = {"sx": 0.88, "sy": 0.88, "tx": 0.0, "ty": 0.0, "centre": (500.0, 500.0)}  # shrunk: the edges reach past the frame
    w = srcproject.frame_weight(a, S)
    img = np.zeros((S, S))
    img[-1, :] = 1.0  # the picture's last row, which face.apply_alignment repeats past the frame
    moved = face.apply_alignment(img, a)
    assert moved[-30:].max() > 0.9  # the repeated rows are there ...
    assert w[moved > 0.5].max() == 0.0  # ... and get no weight
    assert w[500, 500] == 1.0
    edge = int(S * 0.5 - (S * 0.5 - srcproject.HEAD_FRAME_MARGIN[0] * S) * 0.88)  # 3 percent in from the frame
    assert w[500, :edge].max() == 0.0
    grown = {**a, "sx": 1.2, "sy": 1.2}  # enlarged: nothing reaches past the frame, only the margin
    g = srcproject.frame_weight(grown, S)
    assert g[500, 500] == 1.0 and 0.0 < g[500, 0] < 1.0  # its edge pixel takes colour 8 percent in: partly weighted


def test_a_head_view_does_not_paint_surface_seen_edge_on() -> None:
    for yaw, painted in ((60.0, True), (75.0, False)):  # cosine 0.5 and 0.26
        for name in ("head", "source"):
            mesh, tex, v = fitted(name, yaw)
            if not v.ok:
                continue
            srcproject.prepare_gates(v, {"disc": True, "stretch": False, "agree": False, "flowsat": False})
            p = srcproject.project_view(srcproject.Atlas(mesh, T), v)
            got = float(p["w"].max()) if len(p["w"]) else 0.0
            if name == "head":
                assert (got > 0.0) == painted, (yaw, got)


class _A:  # a stand-in atlas: positions and normals only
    def __init__(self, pos, nrm):  # noqa: ANN001
        self.pos, self.nrm = np.asarray(pos, float), np.asarray(nrm, float)


def test_the_chin_underside_is_found_from_the_surface() -> None:
    chin = {"nose_y": 1.6, "L": 0.12, "centre": [0.0, 0.0], "width": 0.16}
    a = _A([[0.0, 1.52, 0.03], [0.0, 1.52, 0.03], [0.0, 1.65, 0.05], [0.4, 1.52, 0.0]],
           [[0.0, -0.9, 0.4], [0.0, 0.2, 1.0], [0.0, -0.9, 0.4], [0.0, -0.9, 0.4]])
    u = srcproject.chin_underside(a, chin)
    assert u[0] > 0.99  # under the chin, facing down
    assert u[1] == 0.0  # facing forward: the head views see it
    assert u[2] == 0.0  # above the nose
    assert u[3] == 0.0  # far from the head's middle (a shoulder)


def test_the_chin_underside_takes_the_painted_colour_around_it() -> None:
    mesh = model()
    atlas = srcproject.Atlas(mesh, T)
    x, y = atlas.pos[:, 0], atlas.pos[:, 1]
    base = np.full((T, T, 3), 0.1)  # the step 3 colour: dark
    alpha = (y > 0.0).astype(np.float64)  # the upper half painted, in skin
    paint = np.tile(SKIN, (atlas.idx.size, 1))
    under = ((y < 0.0) & (y > -0.06)).astype(np.float64)  # a strip just below the painted part
    zt = {"face": np.zeros(atlas.idx.size), "keep": np.zeros(atlas.idx.size, dtype=bool), "under": under}
    info: dict = {}
    new = srcproject.finish(atlas, base, paint, alpha, zt, info).reshape(-1, 3)[atlas.idx]
    strip = (under > 0) & ~atlas.is_gut
    assert np.abs(new[strip] - SKIN).max() < 0.05  # skin, not the step 3 colour
    assert info["under_fill"][strip].min() > 0.99
    far = (y < -0.3) & ~atlas.is_gut
    plain = srcproject.finish(atlas, base, paint, alpha).reshape(-1, 3)[atlas.idx]
    assert np.allclose(new[far], plain[far])  # outside the underside: as before


def test_body_fits_hand_over_by_where_the_head_views_cover_not_by_their_weight() -> None:
    N = 4
    atlas = type("A", (), {"idx": np.arange(N)})()
    img = lambda c: np.full((4, 4, 3), c)  # noqa: E731
    sp = np.full((N, 2), 2.0)
    # texel 0: a cheek the head view covers fully but sees at a low weight; 1 and 2: down the neck fade; 3: the chest
    head = {"sel": np.arange(N), "sp": sp, "w": np.array([0.03, 0.04, 0.01, 0.0]),
            "cover_sel": np.arange(3), "cover": np.array([1.0, 0.5, 0.2])}
    body = {"sel": np.arange(N), "sp": sp, "w": np.full(N, 0.6)}
    paint, alpha, dom = srcproject.blend(atlas, [head, body], [img(0.9), img(0.1)], 2, [True, False])
    assert abs(paint[0, 0] - 0.9) < 1e-9  # the cheek: no body colour, though the head view's weight is only 0.03
    assert 0.1 < paint[2, 0] < paint[1, 0] < 0.9  # down the neck: more of the body the further down
    assert abs(paint[3, 0] - 0.1) < 1e-9  # the chest: the body alone


def test_the_neck_tone_match_shifts_the_body_paint_in_the_band_only() -> None:
    mesh = model()
    atlas = srcproject.Atlas(mesh, T)
    N = atlas.idx.size
    y = atlas.pos[:, 1]
    head_c, body_c = np.array([0.8, 0.6, 0.5]), np.array([0.6, 0.45, 0.4])  # the body fit a little darker
    detail = (0.03 * np.sin(60 * atlas.pos[:, 0]))[:, None]  # fine detail in the body paint (stubble, say)
    dh = np.clip((y - 0.0) / 0.2, 0, 1) ** 2  # the head views fade out downward from y 0.2 to 0
    db = np.where(y < 0.15, 0.25, 0.0)  # the body fits come in below 0.15
    parts = {"head": (head_c * dh[:, None], dh), "body": ((body_c + detail) * db[:, None], db)}
    paint = (parts["head"][0] + parts["body"][0]) / np.maximum(dh + db, 1e-12)[:, None]
    zone = {"neck": (0.0, 0.2), "chin": {"centre": [0.0, 0.0], "width": 2.0}}
    out = srcproject.neck_tone_match(atlas, parts, zone, paint)
    band = (y > -0.05) & (y < 0.1) & ~atlas.is_gut
    far = (y < -0.3) & ~atlas.is_gut  # well below the band (the chest)
    assert np.abs(out[band] - head_c).mean() < np.abs(paint[band] - head_c).mean()  # toward the head views' tone
    assert np.array_equal(out[far], paint[far])  # the chest untouched
    d_in = out[band] - out[band].mean(axis=0)
    d_was = paint[band] - paint[band].mean(axis=0)
    assert np.corrcoef(d_in[:, 0], d_was[:, 0])[0, 1] > 0.9  # the fine detail is kept, only the tone moved


def test_a_head_view_painting_well_holds_the_body_fits_off_whatever_its_cover() -> None:
    N = 2
    atlas = type("A", (), {"idx": np.arange(N)})()
    img = lambda c: np.full((4, 4, 3), c)  # noqa: E731
    sp = np.full((N, 2), 2.0)
    head = {"sel": np.arange(N), "sp": sp, "w": np.array([0.3, 0.3]), "cover_sel": np.arange(N), "cover": np.array([0.4, 0.0])}
    body = {"sel": np.arange(N), "sp": sp, "w": np.full(N, 0.6)}
    paint, _, _ = srcproject.blend(atlas, [head, body], [img(0.9), img(0.1)], 2, [True, False])
    assert np.allclose(paint[:, 0], 0.9)  # weight 0.3 is over HEAD_HANDOVER: no body colour


def test_the_chin_fill_carries_the_shading_of_both_its_borders() -> None:
    xs, ys = np.meshgrid(np.arange(-0.05, 0.05, 0.001), np.arange(-0.08, 0.08, 0.001))  # a 1 mm grid, like a real atlas
    pos = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], 1)
    atlas = _A(pos, np.tile([0.0, 0.0, 1.0], (len(pos), 1)))
    y = pos[:, 1]
    top, bottom = np.array([0.85, 0.65, 0.55]), np.array([0.55, 0.40, 0.33])
    shade = 0.05 * np.sin(y * 300)[:, None]  # shading in the painted surface
    painted = (y > 0.04) | (y < -0.04)  # an 8 cm gap, about a chin's underside
    colour = np.where((y > 0)[:, None], top, bottom) + shade
    f, reach = srcproject.shaded_fill(atlas, colour, painted)
    gap = np.abs(y) < 0.04
    up_edge, low_edge, middle = gap & (y > 0.036), gap & (y < -0.036), gap & (np.abs(y) < 0.004)
    jaw_border = colour[painted & (y > 0.04) & (y < 0.044)].mean(axis=0)  # the painted jaw just above the gap
    neck_border = colour[painted & (y < -0.04) & (y > -0.044)].mean(axis=0)
    assert np.abs(f[up_edge] - jaw_border).mean() < 0.02  # next to the jaw: the jaw's own colour and shading there
    assert np.abs(f[low_edge] - neck_border).mean() < 0.02  # next to the neck: the neck's
    mid = f[middle].mean(axis=0)
    assert np.all(mid > bottom + 0.05) and np.all(mid < top - 0.05)  # in between: blended, not one border's colour
    assert reach[gap].min() > 0.05
    assert np.ptp(f[gap][:, 0]) > 0.15  # not one colour across the gap


def test_a_three_quarter_built_from_picture_on_the_back_is_refused() -> None:
    pic = turned(picture=150.0)["picture"]
    pic.info["front_view"] = False
    assert "contradicts the front" in srcproject.picture_contradicts_front(pic, 0.0)
    for y in (45.0, -40.0, 75.0, 315.0):  # every stored run's built-from picture sits 25 to 55 degrees from the front
        ok = turned(picture=y)["picture"]
        ok.info["front_view"] = False
        assert srcproject.picture_contradicts_front(ok, 0.0) is None, y
    front_pic = turned(picture=170.0)["picture"]
    front_pic.info["front_view"] = True  # a front picture is the front: not judged here
    assert srcproject.picture_contradicts_front(front_pic, 0.0) is None


def test_the_chin_fill_takes_no_colour_from_the_collar() -> None:
    mesh = model()
    atlas = srcproject.Atlas(mesh, T)
    y = atlas.pos[:, 1]
    base = np.full((T, T, 3), 0.1)
    green = np.array([0.25, 0.35, 0.2])  # a jacket collar the body fits painted just below the gap
    paint = np.where((y > 0.0)[:, None], SKIN, green) * np.ones((atlas.idx.size, 3))
    alpha = ((y > 0.0) | (y < -0.08)).astype(np.float64)
    under = ((y < 0.0) & (y > -0.08)).astype(np.float64)
    zt = {"face": np.zeros(atlas.idx.size), "keep": np.zeros(atlas.idx.size, dtype=bool), "under": under,
          "head_painted": y > 0.0}
    new = srcproject.finish(atlas, base, paint, alpha, zt).reshape(-1, 3)[atlas.idx]
    strip = (under > 0) & ~atlas.is_gut
    assert np.abs(new[strip] - SKIN).max() < 0.05  # skin, not mixed with the collar's green


def test_a_head_pictures_frame_grows_down_to_the_neck_fade() -> None:
    head = face.Head(centre=np.array([0.0, 1.68, 0.0]), width=0.2, top=1.8, height=1.8)
    cam = face.head_camera(head, 10.0, 1000)  # bottom edge about at the jaw, 1.49 m
    zone = {"neck": (1.36, 1.45)}
    big, n = srcproject.neck_frame(cam, zone)
    assert n > 0 and big.size == cam.size + 2 * n
    assert abs(big.scale / big.size - cam.scale / cam.size) < 1e-12  # the same pixels per metre
    assert abs((big.target[1] + 0.5 * big.scale) - (cam.target[1] + 0.5 * cam.scale)) < 1e-12  # the same top edge
    bottom = big.target[1] - 0.5 * big.scale
    assert bottom + srcproject.HEAD_FRAME_MARGIN[1] * big.scale <= 1.36 - 0.9 * srcproject.HEAD_FRAME_BELOW  # full weight there
    same, n0 = srcproject.neck_frame(big, zone)
    assert n0 == 0 and same is big  # a frame that already reaches is kept


def test_a_head_picture_framed_again_on_the_taller_camera_lines_up_with_its_fit() -> None:
    rng = np.random.default_rng(3)
    cut = np.concatenate([face.blur(rng.random((900, 600, 3)), 3), np.ones((900, 600, 1))], -1)
    cut[:, :50, 3] = 0.0
    head = face.Head(centre=np.array([0.0, 1.68, 0.0]), width=0.2, top=1.8, height=1.8)
    cam = face.head_camera(head, 0.0, 400)
    big, n = srcproject.neck_frame(cam, {"neck": (1.36, 1.45)})
    a = {"sx": 0.95, "sy": 0.95, "tx": -12.0, "ty": 20.0, "centre": (190.0, 210.0)}
    small_ = face.apply_alignment(face.painted_head(cut, head, cam, size=cam.size)["image"], a)
    tall = face.apply_alignment(face.painted_head(cut, head, big, size=big.size)["image"],
                                {**a, "centre": (a["centre"][0] + n, a["centre"][1])})
    inner = (slice(40, 360), slice(40, 360))
    assert np.abs(tall[:400, n:n + 400][inner] - small_[inner]).max() < 0.02  # the same picture in the same place


def test_body_fits_cross_over_the_head_views_in_the_neck_fade() -> None:
    N = 3
    atlas = type("A", (), {"idx": np.arange(N)})()
    img = lambda c: np.full((4, 4, 3), c)  # noqa: E731
    sp = np.full((N, 2), 2.0)
    # texel 0: above the neck fade; 1: half way down it; 2: near its foot. The head view paints well at 0 and 1
    head = {"sel": np.arange(N), "sp": sp, "w": np.array([0.8, 0.4, 0.15]), "cover_sel": np.arange(N),
            "cover": np.array([1.0, 0.5, 0.15])}
    body = {"sel": np.arange(N), "sp": sp, "w": np.full(N, 0.6)}
    atlas.zone = {"above_neck": np.array([1.0, 0.0, 0.0])}
    paint, _, _ = srcproject.blend(atlas, [head, body], [img(0.9), img(0.1)], 2, [True, False])
    assert abs(paint[0, 0] - 0.9) < 1e-9  # above the fade the head view holds the body fits off, as before
    assert 0.1 < paint[2, 0] < paint[1, 0] < 0.9  # in the fade they cross over: more of the body further down
    atlas.zone = {"above_neck": np.ones(N)}  # without it (the old hand-over) the body fits were held off down to the foot
    old, _, _ = srcproject.blend(atlas, [head, body], [img(0.9), img(0.1)], 2, [True, False])
    assert abs(old[1, 0] - 0.9) < 1e-9 and abs(old[2, 0] - 0.9) < 1e-9


def test_the_neck_hand_over_measure_finds_a_line_across_the_neck() -> None:
    ys = np.linspace(1.30, 1.60, 601)
    pos = np.stack([np.zeros_like(ys), ys, np.full_like(ys, 0.05)], -1)
    atlas = _A(pos, np.tile([0.0, 0.0, 1.0], (ys.size, 1)))
    atlas.is_gut = np.zeros(ys.size, dtype=bool)
    zone = {"neck": (1.36, 1.45), "chin": {"nose_y": 1.61, "L": 0.19, "centre": [0.0, 0.0], "width": 0.16},
            "cam": face.Camera(target=np.zeros(3), yaw_deg=0.0, scale=0.3, size=100)}
    head_c, body_c = np.array([0.8, 0.6, 0.5]), np.array([0.6, 0.45, 0.4])
    for lo, hi, ok in ((1.48, 1.49, False), (1.37, 1.44, True)):  # a cut 1 cm tall, and a fade 7 cm tall
        dh = face.smoothstep(lo, hi, ys)
        db = 1.0 - dh
        m = srcproject.neck_handover(atlas, {"head": (head_c * dh[:, None], dh), "body": (body_c * db[:, None], db)}, zone)
        assert m is not None and m["ok"] is ok, m
        assert m["step"] > 5.0  # the two paints' colours differ


def test_the_finish_card_says_when_the_neck_has_a_line_across_it() -> None:
    m = {"srcproject_neck_handover": {"span_m": 0.005, "step": 16.5, "ok": False}}
    (nj,) = srcproject.neck_checks(m)
    assert nj["id"] == "neck_join" and not nj["passed"] and nj["severity"] == "warn" and "0.5 cm" in nj["help"]
    assert nj.get("fix_note") and not nj.get("fix")  # no button moves it: an honest line instead
    (ok,) = srcproject.neck_checks({"srcproject_neck_handover": {"span_m": 0.03, "step": 1.7, "ok": True}})
    assert ok["passed"] and "over 3 cm" in ok["help"]
    assert srcproject.neck_checks({}) == [] and srcproject.neck_checks({"srcproject_neck_handover": None}) == []


def test_a_head_pictures_outline_off_the_models_head_is_measured_above_the_chin() -> None:
    S = 200
    cam = face.Camera(target=np.array([0.0, 1.70, 0.0]), yaw_deg=40.0, scale=0.3, size=S)  # rows 0..199 span 1.85..1.55 m
    zone = {"chin": {"nose_y": 1.66, "L": 0.14, "centre": [0.0, 0.0], "width": 0.16}}  # the chin at 1.569 m, row 187
    yy, xx = np.mgrid[0:S, 0:S]
    model = (np.hypot(xx - 100, yy - 90) < 60) | ((yy > 187) & (np.abs(xx - 100) < 25))  # a head and its neck
    v = type("V", (), {})()
    v.cam, v.raster = cam, type("R", (), {"mask": model})()
    v.alpha_img = model.astype(np.float64)
    assert srcproject.head_outline_match(v, zone) == 1.0
    v.alpha_img = (np.hypot(xx - 100, yy - 90) < 60) | ((yy > 187) & (np.abs(xx - 100) < 60))  # a different neck only
    assert srcproject.head_outline_match(v, zone) == 1.0  # below the chin does not count
    v.alpha_img = (np.hypot(xx - 125, yy - 90) < 60).astype(np.float64)  # the picture's head lies 25 px forward
    assert srcproject.head_outline_match(v, zone) < 0.8
    assert srcproject.head_outline_match(v, {}) is None


def test_a_three_quarter_head_view_takes_the_fronts_skin_tone_by_one_offset() -> None:
    N = 2000
    skin, lighter, hair = np.array([0.80, 0.60, 0.50]), np.array([0.90, 0.70, 0.60]), np.array([0.15, 0.10, 0.08])
    front_img = np.tile(skin, (16, 16, 1))
    side_img = np.tile(lighter, (16, 16, 1))
    side_img[:, 8:] = hair  # half the side view's texels are hair, which the front paints as skin here
    atlas = type("A", (), {"idx": np.arange(N), "is_gut": np.zeros(N, dtype=bool), "zone": {"face": np.ones(N)}})()
    sp_f = np.full((N, 2), 4.0)
    sp_s = np.stack([np.where(np.arange(N) % 2 == 0, 3.0, 12.0), np.full(N, 4.0)], 1)
    views = [type("V", (), {"name": n})() for n in ("head", "head_quarter", "source")]
    projs = [{"sel": np.arange(N), "sp": sp_f, "w": np.full(N, 0.5)}, {"sel": np.arange(N), "sp": sp_s, "w": np.full(N, 0.5)},
             {"sel": np.arange(N), "sp": sp_f, "w": np.full(N, 0.5)}]
    shifts, rec = srcproject.head_tone_offsets(atlas, views, projs, [front_img, side_img, front_img])
    assert shifts[0] is None and shifts[2] is None  # the front itself and the body fits are left as they are
    assert np.abs(shifts[1].offset - (skin - lighter)).max() < 0.01, shifts[1]  # the skin's difference, not pulled by the hair
    assert np.abs(shifts[1].skin - lighter).max() < 0.01, shifts[1]
    assert rec["head_quarter"]["matched"] and rec["head_quarter"]["overlap"] == N // 2
    paint, _, _ = srcproject.blend(atlas, projs[1:2], [side_img], 1, [True], None, shifts[1:2])
    assert np.abs(paint[0] - skin).max() < 0.01  # the side view's skin painted in the front's tone
    share = face.luminance(hair) / face.luminance(shifts[1].skin)  # darker than the skin: part of the darkening only
    assert np.abs(paint[1] - (hair + shifts[1].offset * share)).max() < 1e-6


def test_a_darkening_tone_match_fades_in_shadow_and_a_lightening_one_does_not() -> None:
    skin = np.array([0.70, 0.55, 0.45])
    ramp = np.linspace(0.0, 1.0, 101)[:, None] * np.ones(3)
    down = srcproject.apply_head_tone(ramp, srcproject.HeadTone(np.full(3, -0.10), skin))
    lit = face.luminance(ramp) >= face.luminance(skin)
    assert np.abs(down[lit] - (ramp[lit] - 0.10)).max() < 1e-9  # at the skin's lightness and above: the whole offset
    assert (down[1:] > 0).all()  # no shadow reaches black
    assert (np.diff(down, axis=0) > 0).all()  # and the order of light and dark is kept
    up = srcproject.apply_head_tone(ramp, srcproject.HeadTone(np.full(3, 0.06), skin))
    assert np.abs(up - np.clip(ramp + 0.06, 0, 1)).max() < 1e-9


HAIR = np.array([0.08, 0.06, 0.05])


def fringe_head() -> tuple[dict, dict, face.Camera, dict[str, np.ndarray]]:
    """A head picture with dark hair on top, a strand down the middle of the forehead, dark eyes joined to the hair by a
    strand each, and a side lock that reaches below the nose. Returns the view, face info, camera and the parts."""
    S = 256
    Y, X = np.mgrid[0:S, 0:S] + 0.5
    head = np.hypot(X - S / 2, (Y - S / 2) / 1.3) < 100
    z = np.where(head, 0.0, np.inf)
    parts = {
        "top": head & (Y <= 70),
        "strand": head & (np.abs(X - 128) < 8) & (Y > 70) & (Y < 104),
        "eyes": (np.hypot(X - 95, Y - 120) < 10) | (np.hypot(X - 161, Y - 120) < 10),
        "eye_strands": head & ((np.abs(X - 95) < 3) | (np.abs(X - 161) < 3)) & (Y > 70) & (Y < 115),
        "lock": head & (X > 40) & (X < 56) & (Y > 70) & (Y < 220),
    }
    img = np.where(head[..., None], SKIN, 0.25)
    for name in ("top", "strand", "eyes", "eye_strands", "lock"):
        img = np.where(parts[name][..., None], HAIR, img)
    view, info, cam = head_view(z, img, head & (Y > 70))
    return view, info, cam, parts


def test_hair_hold_spares_the_eyes_and_everything_below_the_nose(monkeypatch: pytest.MonkeyPatch) -> None:
    view, info, cam, parts = fringe_head()
    S = view["image"].shape[0]
    Y = np.mgrid[0:S, 0:S][0] + 0.5
    monkeypatch.setattr(facemarks, "points", lambda img: {"eyes": [(95.0, 120.0), (161.0, 120.0)], "mouth": (128.0, 180.0)})
    seg = face.hair_and_skin(view["image"], view["image"], info, view["mask"])
    assert seg["old_hair"][parts["eyes"]].mean() > 0.95  # the dark eyes join the hair, as on a real model
    hold = srcproject.hair_hold(view, info, seg)
    gap = 66.0
    Yi, Xi = np.mgrid[0:S, 0:S] + 0.5
    near_eye = (np.hypot(Xi - 95, Yi - 120) < srcproject.HOLD_EYE_R * gap) | (np.hypot(Xi - 161, Yi - 120) < srcproject.HOLD_EYE_R * gap)
    assert hold[near_eye].sum() == 0  # nothing round either eye is held
    assert hold[parts["strand"]].mean() > 0.95  # the strand across the forehead is
    assert hold[parts["lock"] & (Y < info["nose"][1])].mean() > 0.95  # and the lock above the nose
    assert hold[Y >= info["nose"][1]].sum() == 0  # nothing below the nose
    monkeypatch.setattr(facemarks, "points", lambda img: None)
    assert srcproject.hair_hold(view, info, seg) is None  # no eyes found: nothing held


def test_hair_hold_takes_a_flap_standing_in_front_of_an_eye(monkeypatch: pytest.MonkeyPatch) -> None:
    view, info, cam, parts = fringe_head()
    S = view["image"].shape[0]
    Yi, Xi = np.mgrid[0:S, 0:S] + 0.5
    # a flap of hair 1 cm in front of the face, hanging from the hair over the right-hand eye's upper half
    flap = (np.abs(Xi - 161) < 14) & (Yi > 70) & (Yi < 116)
    view["raster"]["z"] = np.where(flap, -0.01, view["raster"]["z"])
    view["image"] = np.where(flap[..., None], HAIR, view["image"])
    monkeypatch.setattr(facemarks, "points", lambda img: {"eyes": [(95.0, 120.0), (161.0, 120.0)], "mouth": (128.0, 180.0)})
    seg = face.hair_and_skin(view["image"], view["image"], info, view["mask"])
    gap = 66.0
    r = 0.95 * srcproject.HOLD_EYE_R * gap  # inside the disc, clear of its rim's rounding
    disc_l = np.hypot(Xi - 95, Yi - 120) < r
    disc_r = np.hypot(Xi - 161, Yi - 120) < r
    without = srcproject.hair_hold(view, info, seg)
    assert without[disc_r].sum() == 0  # without the camera: today's rule, nothing round the eyes
    hold = srcproject.hair_hold(view, info, seg, cam)
    assert hold[flap & disc_r].mean() > 0.9  # the flap over the eye is held
    assert hold[disc_l].sum() == 0  # the other eye, dark and joined to the hair but lying on the face, is not
    assert hold[disc_r & ~flap].sum() == 0  # nor the rest of that eye
    far = np.hypot(Xi - 161, Yi - 120) > 1.05 * srcproject.HOLD_EYE_R * gap
    assert np.array_equal(hold & far, without & far)  # and nothing changes away from the flap's eye


def test_a_face_with_no_flap_stands_out_nowhere() -> None:
    view, info, cam, _ = fringe_head()
    assert not srcproject.proud_of_face(view, cam).any()


def test_paint_is_held_back_on_hair_strands_painted_as_skin_only() -> None:
    mesh = model()
    atlas = srcproject.Atlas(mesh, T)
    x, y = atlas.pos[:, 0], atlas.pos[:, 1]
    base = np.full((T, T, 3), 0.1)
    flat = base.reshape(-1, 3)
    flat[atlas.idx] = SKIN
    strand = (np.abs(x) < 0.05) & (y > 0.1)  # the model's own hair across the forehead
    flat[atlas.idx[strand]] = HAIR
    hold = strand.copy()
    paint = np.tile(SKIN, (atlas.idx.size, 1))  # the picture shows skin everywhere ...
    painted_hair = strand & (y > 0.25)
    paint[painted_hair] = np.array([0.12, 0.09, 0.07])  # ... except the top of the strand, which it shows as hair
    alpha = np.ones(atlas.idx.size)
    labs = {"hair": list(face.to_lab(HAIR[None, None])[0, 0]), "skin": list(face.to_lab(SKIN[None, None])[0, 0])}
    zt = {"face": (np.hypot(x, y) < 0.4).astype(np.float64), "keep": hold, "hold": hold, "hold_lab": labs}
    info: dict = {}
    new = srcproject.finish(atlas, base, paint, alpha, zt, info).reshape(-1, 3)[atlas.idx]
    inner = ~atlas.is_gut
    skin_on_strand = strand & ~painted_hair & inner
    assert np.abs(new[skin_on_strand] - HAIR).max() < 0.02  # the strand keeps the model's hair colour
    assert np.abs(new[painted_hair & inner] - np.array([0.12, 0.09, 0.07])).max() < 0.02  # the picture's hair still lands
    assert np.abs(new[~strand & inner] - SKIN).max() < 0.02  # and the skin beside it is painted as before
    assert info["held"][skin_on_strand].all() and not info["held"][~strand].any()
    assert srcproject.hair_held(paint, {"face": zt["face"], "keep": hold}) is None  # no hold, nothing held


def test_a_hair_strand_no_picture_paints_keeps_its_own_colour() -> None:
    """The part of a strand the pictures do not reach (alpha 0) is not pulled toward the skin painted round it."""
    mesh = model()
    atlas = srcproject.Atlas(mesh, T)
    x, y = atlas.pos[:, 0], atlas.pos[:, 1]
    base = np.full((T, T, 3), 0.1)
    flat = base.reshape(-1, 3)
    flat[atlas.idx] = SKIN
    strand = (np.abs(x) < 0.05) & (y > 0.1)
    flat[atlas.idx[strand]] = HAIR
    paint = np.tile(SKIN, (atlas.idx.size, 1))
    alpha = np.ones(atlas.idx.size)
    unreached = strand & (y < 0.2)  # the pictures do not reach the strand's lower end
    alpha[unreached] = 0.0
    labs = {"hair": list(face.to_lab(HAIR[None, None])[0, 0]), "skin": list(face.to_lab(SKIN[None, None])[0, 0])}
    zt = {"face": (np.hypot(x, y) < 0.4).astype(np.float64), "keep": strand, "hold": strand, "hold_lab": labs}
    new = srcproject.finish(atlas, base, paint, alpha, zt, {}).reshape(-1, 3)[atlas.idx]
    inner = ~atlas.is_gut
    assert np.abs(new[unreached & inner] - HAIR).max() < 0.02
    assert np.abs(new[~strand & inner] - SKIN).max() < 0.02  # the skin beside it is painted as before
    # without the hold, the unreached end is pulled toward the painted skin round it (what the hold prevents)
    plain = srcproject.finish(atlas, base, paint, alpha, {**zt, "hold": np.zeros_like(strand)}, {}).reshape(-1, 3)[atlas.idx]
    assert np.abs(plain[unreached & inner] - HAIR).max() > 0.1


def test_the_points_fallback_keeps_to_the_face_pass_rules_for_an_eye_and_mouth_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    crop_pts = np.array([[150.0, 350.0], [350.0, 340.0], [260.0, 600.0]])
    render_pts = crop_pts * 1.02 + [200.0, -20.0]
    crop, render = np.zeros((4, 4, 3)), np.ones((4, 4, 3))
    info = {"width_px": 385.0}
    found = {"crop": crop_pts, "render": render_pts}
    monkeypatch.setattr(srcproject, "head_points", lambda img: found["crop"] if img is crop else found["render"])
    match = {"score": 0.47}
    monkeypatch.setattr(face, "feature_match", lambda *a, **k: match["score"])
    b, why = srcproject.points_head_fit(crop, render, info, None, 1024, 0.40)
    assert b is not None and why == "" and b["score"] == 0.47 and "refused" in b["how"]
    assert np.allclose(srcproject.moved_points(crop_pts, b), render_pts, atol=0.05)
    assert srcproject.points_head_fit(crop, render, info, None, 1024, 0.60)[0] is None  # more than FIT_BEHIND_MAX behind
    match["score"] = 0.62
    assert srcproject.points_head_fit(crop, render, info, None, 1024, 0.68)[0] is None  # under FIT_HOLD_MIN, the refused fit over it
    assert srcproject.points_head_fit(crop, render, info, None, 1024, 0.64)[0] is not None  # the same score, the refused fit under it
    match["score"] = 0.25
    assert "score" in srcproject.points_head_fit(crop, render, info, None, 1024, 0.0)[1]  # under POINTS_FIT_SCORE_MIN
    match["score"] = 0.47
    found["render"] = crop_pts * 1.5 + [-100.0, -150.0]
    assert "scale" in srcproject.points_head_fit(crop, render, info, None, 1024, 0.40)[1]  # a scale no head crop needs
    found["render"] = crop_pts + [500.0, 0.0]
    assert "moves the face" in srcproject.points_head_fit(crop, render, info, None, 1024, 0.40)[1]  # another face, further off
    found["render"] = crop_pts + np.array([[200.0, 0.0], [200.0, 0.0], [300.0, 0.0]])
    assert "residual" in srcproject.points_head_fit(crop, render, info, None, 1024, 0.40)[1]  # the mouth does not follow
    found["crop"] = None
    assert srcproject.points_head_fit(crop, render, info, None, 1024, 0.40)[0] is None  # no face found in the picture


def test_fit_head_takes_the_points_fallback_only_when_the_fit_is_refused_and_the_eyes_land(monkeypatch: pytest.MonkeyPatch) -> None:
    from vgac.stages import face_detail

    cam = type("C", (), {"size": 64, "yaw_deg": -25.0})()
    zone = {"found": True, "head": None, "cam": cam, "view": {"image": np.zeros((64, 64, 3))}, "info": {"width_px": 30.0}}
    monkeypatch.setattr(face, "inner_face", lambda info: None)
    monkeypatch.setattr(face, "painted_head", lambda *a, **k: {"image": np.zeros((64, 64, 3)), "head_px": 20.0})
    monkeypatch.setattr(srcproject, "limit_squash", lambda crop, render, a, size: a)
    monkeypatch.setattr(srcproject, "make_head_view", lambda *a, **k: srcproject.View("head", 1.0))
    prep = lambda src, n: (np.zeros((64, 64, 3)), np.ones((64, 64)))  # noqa: E731
    whole = {"how": "whole face", "score": 0.4, "sx": 1.0, "sy": 1.0, "tx": -100.0, "ty": 0.0}
    monkeypatch.setattr(face_detail, "fit_picture", lambda *a: dict(whole))
    points = {"how": "eyes and mouth, one scale, after the fit was refused", "score": 0.47, "sx": 1.02, "sy": 1.02,
              "tx": 200.0, "ty": -20.0}
    calls = []

    def fallback(*a):  # noqa: ANN002, ANN202
        calls.append(a[-1])
        return dict(points), ""

    monkeypatch.setattr(srcproject, "points_head_fit", fallback)
    errors = {"whole face": None, points["how"]: 0.014}
    monkeypatch.setattr(srcproject, "head_fit_error", lambda crop, render, info, a: errors[a["how"]])
    v, rec = srcproject.fit_head({}, zone, [("source", "pic")], 1.0, prep=prep)
    assert v is not None and rec["how"] == points["how"] and calls == [0.4]
    assert rec["refused_fit"].startswith("its eyes and mouth could not be found on both (fit: whole face, score 0.40")
    errors[points["how"]] = 0.3  # the fallback's eyes land off the model's: still refused, both reasons kept
    v, rec = srcproject.fit_head({}, zone, [("source", "pic")], 1.0, prep=prep)
    assert v is None and "fit: whole face" in rec["refused"] and "fallback: its eyes land 0.30" in rec["refused"]
    errors[points["how"]], points["score"] = 0.014, 0.1  # a fallback under ALIGN_MIN is refused by fit_head too
    v, rec = srcproject.fit_head({}, zone, [("source", "pic")], 1.0, prep=prep)
    assert v is None and "score 0.10" in rec["refused"]
    calls.clear()
    errors["whole face"] = 0.02  # a fit that passes is used as it is, and the fallback is not tried
    v, rec = srcproject.fit_head({}, zone, [("source", "pic")], 1.0, prep=prep)
    assert v is not None and rec["how"] == "whole face" and "refused_fit" not in rec and calls == []
