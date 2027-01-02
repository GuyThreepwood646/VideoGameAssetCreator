"""The whole-head bake (vgac/headbake.py) on a small made-up head: skip rules, checks and fallbacks, the bake region."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from vgac import face, headbake as hb, headframe, modelviews as mv, reference, srcproject as sp

S = 0.064                                       # eye spacing
EYE_Y = 1.6
EYES = np.array([[-S / 2, EYE_Y, 0.10], [S / 2, EYE_Y, 0.10]])
FRAME = headframe.head_frame(EYES, 0.0)
SIDE = 256


def _ball(n=48, radius=0.11):
    """A head-sized ball round the frame's centre line, a plate below the jaw facing the front (not head), and a far-off
    triangle at the floor so the figure has a height."""
    lat, lon = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(-np.pi, np.pi, n), indexing="ij")
    cz = FRAME.centre[1]
    v = np.stack([radius * np.sin(lat) * np.sin(lon), EYE_Y - 0.02 + radius * np.cos(lat), cz + radius * np.sin(lat) * np.cos(lon)], -1)
    uv = np.stack([(lon + np.pi) / (2 * np.pi), 0.1 + 0.9 * (1 - lat / np.pi)], -1)
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    faces = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    verts = np.concatenate([v.reshape(-1, 3), [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0]]])
    uvs = np.concatenate([uv.reshape(-1, 2), [[0.0, 0.0], [0.05, 0.0], [0.0, 0.05]]])
    faces = np.concatenate([faces, [[n * n, n * n + 1, n * n + 2]]])
    plate = [[-0.06, 1.32, 0.08], [0.06, 1.32, 0.08], [0.06, 1.40, 0.08], [-0.06, 1.40, 0.08]]
    at = len(verts)
    verts = np.concatenate([verts, plate])
    uvs = np.concatenate([uvs, [[0.1, 0.0], [0.3, 0.0], [0.3, 0.08], [0.1, 0.08]]])
    faces = np.concatenate([faces, [[at, at + 1, at + 2], [at, at + 2, at + 3]]])
    return {"verts": verts, "faces": faces, "uv": uvs, "vnormals": face.smooth_normals(verts, faces)}


@pytest.fixture(scope="module")
def ball():
    mesh = _ball()
    return mesh, sp.Atlas(mesh, SIDE)


def _colour_tex(atlas, per_texel):
    flat = np.zeros((SIDE * SIDE, 3))
    flat[atlas.idx] = per_texel
    return flat.reshape(SIDE, SIDE, 3)


def test_head_bake_knob_is_humanoid_only_and_on_by_default():
    knob = next(p for p in reference.STAGE_SCHEMAS["prep"] if p["name"] == "head_bake")
    assert knob["default"] is True
    assert reference.validate_params("prep", {"head_bake": False}, "humanoid")["head_bake"] is False
    assert reference.validate_params("prep", {"head_bake": True}, "humanoid")["head_bake"] is True
    assert "head_bake" not in reference.validate_params("prep", {"head_bake": True}, "prop_rigid")


def test_without_a_front_head_picture_or_its_eyes_the_bake_is_skipped(monkeypatch):
    with pytest.raises(hb.Skip, match=hb.NO_FRAME):
        hb.placed_pictures({}, [SimpleNamespace(name="front")])
    view = SimpleNamespace(name=sp.HEAD_VIEW, cam=SimpleNamespace(yaw_deg=0.0))
    monkeypatch.setattr(sp, "eyes_on_mesh", lambda mesh, v: None)
    with pytest.raises(hb.Skip, match=hb.NO_EYES):
        hb.placed_pictures({}, [view])


def test_hair_over_the_face_is_measured_from_the_front(ball):
    mesh, atlas = ball
    r, ahead, side = hb._in_frame(FRAME, atlas.pos)
    crown = atlas.pos[:, 1] > EYE_Y + 0.5 * S
    assert hb.face_hair_share(mesh, atlas, crown, FRAME, SIDE) < hb.HAIR_OVER_FACE_MAX
    lock = crown | ((side < 0.5 * S) & (ahead > 0))
    assert hb.face_hair_share(mesh, atlas, lock, FRAME, SIDE) > hb.HAIR_OVER_FACE_MAX


def test_black_hair_is_hair_and_dark_eye_holes_are_not(ball):
    mesh, atlas = ball
    _, ahead, side = hb._in_frame(FRAME, atlas.pos)
    y = atlas.pos[:, 1]
    black, skin = np.array([0.05, 0.04, 0.04]), np.array([0.8, 0.6, 0.5])
    col = np.where(((y > EYE_Y + 0.7 * S) | (ahead < 0.3 * S))[:, None], black, skin)
    eye = (ahead > 1.0 * S) & (np.abs(side - S / 2) < 0.2 * S) & (np.abs(y - EYE_Y) < 0.2 * S)
    col = np.where(eye[:, None], black, col)
    hair = hb.hair_texels(atlas, _colour_tex(atlas, col), FRAME, headframe.head_region(FRAME, atlas.pos), hb.real_scale(mesh))
    assert hair[y > EYE_Y + 1.0 * S].mean() > 0.9
    assert hair[eye].sum() < 0.2 * eye.sum()


def test_a_bare_crown_reads_no_hair_and_light_hair_still_does(ball):
    mesh, atlas = ball
    y = atlas.pos[:, 1]
    on_head, real = headframe.head_region(FRAME, atlas.pos), hb.real_scale(mesh)
    skin, scalp, shade = np.array([0.80, 0.60, 0.50]), np.array([0.68, 0.51, 0.42]), np.array([0.45, 0.35, 0.30])
    crown, chin = y > EYE_Y + 0.9 * S, y < EYE_Y - 1.5 * S

    def read(col):
        return hb.hair_texels(atlas, _colour_tex(atlas, col), FRAME, on_head, real)

    # a shaved scalp a little darker than the cheeks, part of it their very colour, and a shaded chin
    bare = np.where(crown[:, None], scalp, skin)
    # about a third of the crown the cheeks' very colour (the bald man read 0.37)
    bare = np.where((crown & (atlas.pos[:, 0] > 0.01))[:, None], skin, bare)
    assert 0.25 < np.all(bare[crown] == skin, axis=1).mean() < 0.45
    assert read(np.where(chin[:, None], shade, bare)).sum() == 0
    # blond hair: as near the skin on average, but none of it skin
    blond = np.where(crown[:, None], np.array([0.85, 0.66, 0.40]), skin)
    blond = np.where((crown & (atlas.pos[:, 0] > 0.057))[:, None], skin, blond)     # a little skin showing through
    assert 0.02 < np.all(blond[crown] == skin, axis=1).mean() < 0.15
    assert read(blond)[crown & (atlas.pos[:, 0] < 0.05)].mean() > 0.9
    # dark hair with a bald patch stays hair
    balding = np.where((crown & (atlas.pos[:, 0] <= 0.02))[:, None], 0.05, skin)
    assert read(balding)[crown & (atlas.pos[:, 0] < -0.02)].mean() > 0.9


def test_a_bare_heads_skin_comes_from_the_picture(ball):
    mesh, atlas = ball
    on_head, real = headframe.head_region(FRAME, atlas.pos), hb.real_scale(mesh)
    skin, drawn = np.array([0.80, 0.60, 0.50]), np.array([0.76, 0.57, 0.47])
    flat = _colour_tex(atlas, skin)
    size = 128
    camera = mv.head_camera(FRAME, 0.0, size=size)
    pictures = {sp.HEAD_VIEW: hb.HeadPicture(camera, np.full((size, size, 3), drawn), np.ones((size, size), bool))}
    guide = hb.clean_guide(mesh, atlas, flat, flat, np.zeros(len(atlas.pos), bool), on_head, FRAME, pictures, real)
    _, ahead, side = hb._in_frame(FRAME, atlas.pos)
    front = (ahead > 1.2 * S) & (side < 0.8 * S) & (np.abs(atlas.pos[:, 1] - (EYE_Y - 0.7 * S)) < 0.4 * S)
    assert np.abs(guide.reshape(-1, 3)[atlas.idx][front] - drawn).mean() < 0.01


def test_a_haired_head_is_untouched_by_the_bare_head_rule(ball, monkeypatch):
    mesh, atlas = ball
    on_head, real = headframe.head_region(FRAME, atlas.pos), hb.real_scale(mesh)
    y = atlas.pos[:, 1]
    skin, brown = np.array([0.80, 0.60, 0.50]), np.array([0.30, 0.18, 0.10])
    tex = _colour_tex(atlas, np.where((y > EYE_Y + 0.7 * S)[:, None], brown, skin))
    hair = hb.hair_texels(atlas, tex, FRAME, on_head, real)
    monkeypatch.setattr(hb, "BARE_SEP", 0.0)                # the rule switched off: the map as it was before it
    assert hair.any() and np.array_equal(hair, hb.hair_texels(atlas, tex, FRAME, on_head, real))
    # and with hair on the map, a picture's hair colour still may not paint the face's skin
    size = 128
    camera = mv.head_camera(FRAME, 0.0, size=size)
    pictures = {sp.HEAD_VIEW: hb.HeadPicture(camera, np.full((size, size, 3), brown), np.ones((size, size), bool))}
    guide = hb.clean_guide(mesh, atlas, tex, tex, hair, on_head, FRAME, pictures, real)
    _, ahead, side = hb._in_frame(FRAME, atlas.pos)
    front = (ahead > 1.2 * S) & (side < 0.8 * S) & (np.abs(y - (EYE_Y - 0.7 * S)) < 0.4 * S)
    assert np.abs(guide.reshape(-1, 3)[atlas.idx][front] - skin).mean() < 0.01


def test_eyes_and_mouth_limits():
    ref = {"eyes": np.array([[10.0, 10.0], [30.0, 10.0]]), "mouth": np.array([20.0, 30.0])}
    at = lambda e, m: {"eyes": ref["eyes"] + [e, 0], "mouth": ref["mouth"] + [m, 0]}
    assert hb.check_face(ref, at(3.9, 4.9), 1.0)["ok"]
    assert not hb.check_face(ref, at(4.1, 0), 1.0)["ok"]
    assert not hb.check_face(ref, at(0, 5.1), 1.0)["ok"]
    assert not hb.check_face(ref, None, 1.0)["ok"]


def _render(size=64):
    mask = np.zeros((size, size), bool)
    mask[8:56, 8:56] = True
    img = np.where(mask[..., None], 0.3, mv.GREY) * np.ones(3)
    return SimpleNamespace(image=img, mask=mask, mm_per_px=1.0)


def _drawer(pictures):
    seeds = []

    async def draw(name, render, prompt, seed):
        seeds.append(seed)
        return pictures.pop(0)

    return draw, seeds


def test_a_failed_view_gets_a_second_seed_then_is_left_out():
    render = _render()
    bad = np.full_like(render.image, mv.GREY)
    spec = hb.ViewSpec("back", None, "back")
    draw, seeds = _drawer([bad, render.image])
    got, tries = asyncio.run(hb.draw_view(spec, render, draw, ""))
    assert got is not None and seeds == [11, 12] and [t["ok"] for t in tries] == [False, True]
    draw, _ = _drawer([bad, bad])
    assert asyncio.run(hb.draw_view(spec, render, draw, ""))[0] is None


def test_a_side_view_that_turned_the_head_round_gets_a_second_seed():
    n = 256
    mask = np.zeros((n, n), bool)
    mask[8:250, 8:250] = True
    img = np.where(mask[..., None], 0.5, mv.GREY) * np.ones(3)     # the shoulders, the same in both
    img[8:56, 8:32], img[8:56, 32:56] = 0.1, 0.8                    # the head: dark hair on the left, pale face on the right
    head = np.zeros((n, n), bool)
    head[8:56, 8:56] = True
    render = SimpleNamespace(image=img, mask=mask, mm_per_px=1.0)
    turned = img.copy()
    turned[8:56, 8:32], turned[8:56, 32:56] = 0.8, 0.1              # the face drawn where the back of the hair is
    spec = hb.ViewSpec("side_right", None, "side")
    draw, seeds = _drawer([turned, render.image.copy()])
    got, tries = asyncio.run(hb.draw_view(spec, render, draw, "", head_px=head))
    assert seeds == [11, 12] and tries[0]["outline"] >= mv.MIN_OUTLINE and tries[0]["head_match"] < 0
    assert not tries[0]["ok"] and tries[1]["ok"] and tries[1]["head_match"] > 0.9 and got is not None
    draw, _ = _drawer([turned])                             # without the head's pixels only the outline is read
    assert asyncio.run(hb.draw_view(spec, render, draw, ""))[0] is turned
    even = img.copy()
    even[8:56, 8:56] = 0.5                                  # a head too even to judge (a helmet, a bald head): the outline decides
    render = SimpleNamespace(image=even, mask=mask, mm_per_px=1.0)
    draw, _ = _drawer([turned])
    got, tries = asyncio.run(hb.draw_view(spec, render, draw, "", head_px=head))
    assert got is turned and tries[0]["head_match"] is None


def test_a_side_view_is_judged_on_the_head_and_shoulders_not_a_hand_at_the_edge():
    n = 256
    mask = np.zeros((n, n), bool)
    mask[8:56, 8:56] = mask[56:150, 8:150] = True                   # the head and the shoulders
    mask[200:250, 200:250] = True                                   # a raised hand at the picture's corner
    img = np.where(mask[..., None], 0.5, mv.GREY) * np.ones(3)
    img[8:56, 8:32], img[8:56, 32:56] = 0.1, 0.7
    head = np.zeros((n, n), bool)
    head[8:56, 8:56] = True
    render = SimpleNamespace(image=img, mask=mask, mm_per_px=1.0)
    no_hand = img.copy()
    no_hand[200:250, 200:250] = mv.GREY
    assert not hb.check_outline(no_hand, mask)["ok"]                # the whole outline refuses it
    got, tries = asyncio.run(hb.draw_view(hb.ViewSpec("side_left", None, "side"), render, _drawer([no_hand])[0], "",
                                          head_px=head))
    assert got is no_hand and tries[0]["outline"] >= mv.MIN_OUTLINE and tries[0]["head_match"] > 0.9
    no_shoulder = img.copy()
    no_shoulder[56:150, 80:150] = mv.GREY                           # an outline wrong beside the head still fails
    assert asyncio.run(hb.draw_view(hb.ViewSpec("side_left", None, "side"), render, _drawer([no_shoulder] * 2)[0], "",
                                    head_px=head))[0] is None
    assert asyncio.run(hb.draw_view(hb.ViewSpec("back", None, "back"), render, _drawer([no_hand] * 2)[0], "",
                                    head_px=head))[0] is None       # back and above keep the whole outline


def test_the_side_outline_zone_is_in_millimetres_at_any_guide_size():
    def scene(n, s):                                                # a head, shoulders and a hand 95 * s px from the head
        mask = np.zeros((n, n), bool)
        mask[8 * s:56 * s, 8 * s:56 * s] = mask[56 * s:100 * s, 8 * s:100 * s] = True
        mask[8 * s:40 * s, 150 * s:180 * s] = True
        img = np.where(mask[..., None], 0.5, mv.GREY) * np.ones(3)
        head = np.zeros((n, n), bool)
        head[8 * s:56 * s, 8 * s:56 * s] = True
        no_hand = img.copy()
        no_hand[8 * s:40 * s, 150 * s:180 * s] = mv.GREY
        return mask, head, no_hand

    mask, head, no_hand = scene(256, 1)                             # 2 mm a pixel: the hand is 190 mm out
    assert hb.check_outline(no_hand, mask, head, 2.0)["ok"]
    assert not hb.check_outline(no_hand, mask, head, 1.0)["ok"]     # at 1 mm a pixel it is 95 mm out, inside the zone
    mask, head, no_hand = scene(2 * mv.SIZE, 2 * mv.SIZE // 256)    # a guide larger than the check size, read smaller
    assert hb.check_outline(no_hand, mask, head, 2.0 * 256 / (2 * mv.SIZE))["ok"]
    assert not hb.check_outline(no_hand, mask, head, 256 / (2 * mv.SIZE))["ok"]


def test_the_side_views_say_which_way_the_face_looks():
    specs = {s.name: s for s in hb.view_specs(FRAME, {sp.HEAD_VIEW: hb.HeadPicture(mv.head_camera(FRAME, 0.0, size=64), None, None)})}
    assert "left edge" in mv.head_prompt("side", "", specs["side_left"].where)
    assert "right edge" in mv.head_prompt("side", "", specs["side_right"].where)


def test_the_front_needs_a_face_to_compare_with(monkeypatch):
    render = _render()
    monkeypatch.setattr(hb, "marks", lambda img: None)
    draw, _ = _drawer([render.image, render.image])
    got, tries = asyncio.run(hb.draw_view(hb.ViewSpec("front", None, "face", front=True), render, draw, ""))
    assert got is None and len(tries) == 2
    draw, _ = _drawer([render.image])
    assert asyncio.run(hb.draw_view(hb.ViewSpec("quarter", None, "face"), render, draw, ""))[0] is not None


def test_the_front_and_quarters_are_held_to_the_placed_head_picture_or_the_render(monkeypatch):
    render = _render()
    placed = hb.HeadPicture(None, np.zeros((64, 64, 3)), render.mask)
    here = {"eyes": np.array([[10.0, 10.0], [30.0, 10.0]]), "mouth": np.array([20.0, 30.0])}
    moved = {"eyes": here["eyes"] + [8, 0], "mouth": here["mouth"]}
    redraw = render.image.copy()
    spec = hb.ViewSpec("front", None, "face", placed=placed, front=True)

    def marks_by(faces):
        monkeypatch.setattr(hb, "marks", lambda img: next(m for pic, m in faces if img is pic or pic is None))

    marks_by([(placed.picture, here), (render.image, here), (None, moved)])      # the redraw moved the face off both
    draw, _ = _drawer([redraw, redraw])
    got, tries = asyncio.run(hb.draw_view(spec, render, draw, ""))
    assert got is None and tries[0]["eyes_off_mm"] == [8.0, 8.0]
    marks_by([(placed.picture, here), (None, moved)])                           # the paint's face sits off the picture's
    draw, _ = _drawer([redraw])
    got, tries = asyncio.run(hb.draw_view(spec, render, draw, ""))
    assert got is redraw and tries[0]["held_to"] == "render"
    marks_by([(placed.picture, moved), (render.image, moved), (None, here)])
    draw, _ = _drawer([redraw, redraw])
    assert asyncio.run(hb.draw_view(spec, render, draw, ""))[0] is None


def _dotted(n=256, seed=3):
    """A figure with blotchy detail on grey, and two blue eyes and a red mouth far from the middle."""
    rng = np.random.default_rng(seed)
    img = np.full((n, n, 3), mv.GREY)
    mask = np.zeros((n, n), bool)
    mask[20:240, 30:226] = True
    img[mask] = face.blur(rng.random((n, n)), 3)[mask][:, None] * [0.6, 0.5, 0.4] + 0.2
    for (x, y), col in (((70, 60), (0, 0, 1)), ((186, 60), (0, 0, 1)), ((128, 200), (1, 0, 0))):
        img[y - 4:y + 5, x - 4:x + 5] = col
    return img, mask


def _dot_marks(img):
    blue = (img[..., 2] > 0.8) & (img[..., 0] < 0.3)
    red = (img[..., 0] > 0.8) & (img[..., 2] < 0.3)
    if blue.sum() < 4 or red.sum() < 4:
        return None
    ys, xs = np.nonzero(blue)
    left = xs < xs.mean()
    eyes = np.array([[xs[left].mean(), ys[left].mean()], [xs[~left].mean(), ys[~left].mean()]])
    ys, xs = np.nonzero(red)
    return {"eyes": eyes, "mouth": np.array([xs.mean(), ys.mean()])}


def test_a_three_quarter_with_no_face_to_hold_to_is_held_to_the_head_frames_eyes(monkeypatch):
    render = _render()
    frame_px = np.array([[20.0, 20.0], [40.0, 20.0]])
    camera = SimpleNamespace(project=lambda pos: (frame_px, np.zeros(2)))
    spec = hb.ViewSpec("quarter_left", camera, "face", eyes=np.zeros((2, 3)))
    near, far = render.image.copy(), render.image.copy()
    found = {id(near): {"eyes": frame_px + [6, 0], "mouth": np.array([30.0, 40.0])},
             id(far): {"eyes": frame_px + [20, 0], "mouth": np.array([30.0, 40.0])}}
    monkeypatch.setattr(hb, "marks", lambda img: found.get(id(img)))     # the render shows no face
    monkeypatch.setattr(hb, "line_up", lambda picture, render: None)
    draw, _ = _drawer([near])
    got, tries = asyncio.run(hb.draw_view(spec, render, draw, ""))
    assert got is near and tries[0]["held_to"] == "head frame" and tries[0]["eyes_off_mm"] == [6.0, 6.0]
    hidden = render.image.copy()                            # no face the finder reads, as on the render: the outline decides
    draw, _ = _drawer([far, hidden])                        # the face turned away, then a good redraw with the face hidden
    got, tries = asyncio.run(hb.draw_view(spec, render, draw, ""))
    assert got is hidden and tries[0]["eyes_off_mm"] == [20.0, 20.0] and not tries[0]["ok"]
    assert not tries[1]["face_found"] and tries[1]["ok"] and tries[1]["outline"] >= mv.MIN_OUTLINE
    draw, _ = _drawer([far, far])
    assert asyncio.run(hb.draw_view(spec, render, draw, ""))[0] is None
    specs = hb.view_specs(FRAME, {sp.HEAD_VIEW: hb.HeadPicture(mv.head_camera(FRAME, 0.0, size=64), None, None),
                                  "head_quarter": hb.HeadPicture(mv.head_camera(FRAME, 40.0, size=64), None, None)})
    assert all((s.eyes is not None) == (s.kind == "face" and not s.front) for s in specs)
    cropped = np.full_like(render.image, mv.GREY)           # eyes in place but the head not drawn: the outline fails
    found[id(cropped)] = found[id(near)]
    draw, _ = _drawer([cropped, near])
    got, tries = asyncio.run(hb.draw_view(spec, render, draw, ""))
    assert got is near and not tries[0]["ok"] and "eyes_off_mm" not in tries[0] and tries[1]["outline"] >= mv.MIN_OUTLINE


def test_a_redraw_framed_larger_is_lined_up_before_its_check(monkeypatch):
    img, mask = _dotted()
    render = SimpleNamespace(image=img, mask=mask, mm_per_px=1.0)
    monkeypatch.setattr(hb, "marks", _dot_marks)
    larger = face.scale_image(img, 1.08, 1.08, 0.0, 10.0, (128.0, 128.0))
    draw, _ = _drawer([larger])
    got, tries = asyncio.run(hb.draw_view(hb.ViewSpec("front", None, "face", front=True), render, draw, ""))
    assert got is not None and tries[0]["ok"] and abs(tries[0]["lined_up"]["sx"] - 1 / 1.08) < 0.02
    assert np.abs(got[mask] - img[mask]).mean() < np.abs(larger[mask] - img[mask]).mean() / 2      # laid as lined up
    other, _ = _dotted(seed=4)                                  # drawn differently: nothing to line up to
    other[52:69, 62:79], other[52:69, 178:195], other[192:209, 120:137] = mv.GREY, mv.GREY, mv.GREY
    other[52:61, 74:83] = other[52:61, 190:199] = (0, 0, 1)
    other[196:205, 132:141] = (1, 0, 0)
    draw, _ = _drawer([other, other])
    got, tries = asyncio.run(hb.draw_view(hb.ViewSpec("front", None, "face", front=True), render, draw, ""))
    assert got is None and not tries[0]["ok"] and "lined_up" not in tries[0]


SMALL_FACE = ((100, 100), (156, 100), (128, 160))       # eyes and mouth of a face well inside _dotted's figure


def _small_face(eyes=(0, 0), mouth=(0, 0)):
    """_dotted's figure with a smaller face, its eyes and mouth moved by the given pixels."""
    img, mask = _dotted()
    img[52:69, 62:79], img[52:69, 178:195], img[192:209, 120:137] = 0.4, 0.4, 0.4
    for (x, y), (dx, dy), col in zip(SMALL_FACE, (eyes, eyes, mouth), ((0, 0, 1), (0, 0, 1), (1, 0, 0))):
        img[y + dy - 4:y + dy + 5, x + dx - 4:x + dx + 5] = col
    return img, mask


def test_a_front_whose_whole_face_sits_a_little_off_has_it_moved_back(monkeypatch):
    import cv2
    img, mask = _small_face()
    render = SimpleNamespace(image=img, mask=mask, mm_per_px=1.0)
    monkeypatch.setattr(hb, "marks", _dot_marks)
    monkeypatch.setattr(hb, "line_up", lambda picture, render: None)
    front = hb.ViewSpec("front", None, "face", front=True)
    high = _small_face((-2, -4), (-2, -4))[0]                  # 4.5 mm up and left, eyes and mouth alike
    draw, _ = _drawer([high])
    got, tries = asyncio.run(hb.draw_view(front, render, draw, ""))
    assert got is not None and tries[0]["ok"] and (tries[0]["face_moved"]["dx_mm"], tries[0]["face_moved"]["dy_mm"]) == (2.0, 4.0)
    assert tries[0]["before"]["eyes_off_mm"] == [4.5, 4.5] and max(tries[0]["eyes_off_mm"]) <= 1.0
    core = np.ones(mask.shape, np.uint8)                        # beyond the fade round the eyes and mouth nothing moves,
    cv2.fillPoly(core, [np.array(SMALL_FACE, np.int32)], 0)     # the figure's outline included
    beyond = cv2.distanceTransform(core, cv2.DIST_L2, 5) > hb.FACE_SHIFT_FADE * 56 + 2
    edge = mask & ~face.erode(mask, 2)
    assert (beyond & mask).sum() > 20000 and np.abs(got[beyond] - high[beyond]).max() < 1e-6
    assert np.abs(got[edge] - high[edge]).max() < 1e-6
    far = _small_face((0, -7), (0, -7))[0]                      # more than a tenth of an eye spacing off: not moved
    stretched = _small_face((0, -5), (0, 5))[0]                 # eyes up and mouth down: a different face
    draw, _ = _drawer([far, stretched])
    got, tries = asyncio.run(hb.draw_view(front, render, draw, ""))
    assert got is None and not any("face_moved" in t for t in tries)
    wide = img.copy()                                           # a move that would shift the outline is refused
    monkeypatch.setattr(hb, "FACE_SHIFT_FADE", 3.0)
    draw, _ = _drawer([high, high])
    assert asyncio.run(hb.draw_view(front, SimpleNamespace(image=wide, mask=mask, mm_per_px=1.0), draw, ""))[0] is None
    monkeypatch.setattr(hb, "FACE_SHIFT_FADE", 0.45)
    quarter = hb.ViewSpec("quarter_left", None, "face")         # three-quarters are not moved
    draw, _ = _drawer([high, high])
    assert asyncio.run(hb.draw_view(quarter, render, draw, ""))[0] is None


def _specs(mesh, monkeypatch):
    pictures = {sp.HEAD_VIEW: hb.HeadPicture(mv.head_camera(FRAME, 0.0, size=256), np.zeros((256, 256, 3)), None)}
    specs = hb.view_specs(FRAME, pictures)
    for s in specs:
        s.camera = face.Camera(s.camera.target, s.camera.yaw_deg, s.camera.scale, 256, s.camera.tilt_deg)
    monkeypatch.setattr(hb, "marks", lambda img: {"eyes": np.zeros((2, 2)), "mouth": np.zeros(2)})
    monkeypatch.setattr(hb, "HEAD_MATCH_MIN", -1.0)        # flat-colour redraws have no light and dark to follow
    return specs


def test_seven_views_in_order(ball, monkeypatch):
    specs = _specs(ball[0], monkeypatch)
    assert [s.name for s in specs] == ["front", "quarter_left", "quarter_right", "side_left", "side_right", "back", "above"]
    assert specs[0].front and not any(s.front for s in specs[1:])


def test_the_bake_paints_the_head_only_and_a_failed_view_is_left_out(ball, monkeypatch):
    mesh, atlas = ball
    specs = _specs(mesh, monkeypatch)
    base = _colour_tex(atlas, np.array([0.2, 0.2, 0.2]))
    red = np.array([0.9, 0.1, 0.1])
    drawn = []

    async def draw(name, render, prompt, seed):
        drawn.append(name)
        if name == "side_left":
            return np.full_like(render.image, mv.GREY)          # nothing where the head is: fails the outline
        return np.where(render.mask[..., None], red, mv.GREY)

    hair = np.zeros(len(atlas.idx), bool)
    out, info = asyncio.run(hb.bake(mesh, atlas, base, hair, FRAME, specs, draw))
    assert drawn.count("side_left") == 2 and info["views"]["side_left"]["used"] is None
    assert info["views"]["side_right"]["used"] == 11
    after = out.reshape(-1, 3)[atlas.idx]
    region = headframe.head_region(FRAME, atlas.pos)
    assert np.abs(after[region > 0.99] - red).mean() < 0.05
    outside = region < 1e-6
    assert outside.any() and np.abs(after[outside] - 0.2).max() < 1e-9


def test_a_front_that_fails_twice_skips_the_bake(ball, monkeypatch):
    mesh, atlas = ball
    specs = _specs(mesh, monkeypatch)

    async def draw(name, render, prompt, seed):
        return np.full_like(render.image, mv.GREY)

    monkeypatch.setattr(hb, "marks", lambda img: None)
    with pytest.raises(hb.Skip, match=hb.FRONT_FAILED):
        asyncio.run(hb.bake(mesh, atlas, _colour_tex(atlas, 0.2), np.zeros(len(atlas.idx), bool), FRAME, specs, draw))


def test_a_new_layout_keeps_the_baked_head(ball):
    mesh, atlas = ball
    baked, painted = _colour_tex(atlas, 0.8), _colour_tex(atlas, 0.1)
    out = hb.blend_head(mesh, FRAME, baked, painted).reshape(-1, 3)[atlas.idx]
    region = headframe.head_region(FRAME, atlas.pos)
    assert np.allclose(out[region > 0.99], 0.8) and np.allclose(out[region < 0.01], 0.1)
    assert (region < 0.01).any() and (region > 0.99).any()


def test_a_face_under_hair_skips_before_any_card_is_asked(monkeypatch, tmp_path):
    from PIL import Image

    base = face.save_rgb(np.zeros((8, 8, 3)), tmp_path / "base.png")
    Image.new("RGBA", (8, 8), (9, 9, 9, 255)).save(tmp_path / "cut.png")
    monkeypatch.setattr(face, "load_mesh", lambda glb: {"verts": np.zeros((1, 3))})
    monkeypatch.setattr(mv, "head_picture", lambda im: np.zeros((8, 8, 3)))
    monkeypatch.setattr(hb, "prepare", lambda *a: {"share": hb.HAIR_OVER_FACE_MAX + 0.01})
    seen = {}

    def no_card(*a):
        raise AssertionError("no card should be asked")

    sc = SimpleNamespace(set_metrics=seen.update, dir=tmp_path, lineage_file=lambda *a: tmp_path / "cut.png", client=no_card)
    current = {"base_color": base}
    out, frame = asyncio.run(hb.run(sc, tmp_path / "m.glb", current, base, {"views": [1]}))
    assert out == current and frame is None
    assert seen["head_bake"]["reason"] == hb.HAIR_OVER_FACE and seen["head_bake"]["applied"] is False


@pytest.mark.parametrize("builder, views, reason", [(None, [1], "builder"), ("b", [], "no pictures")])
def test_nothing_to_work_from_is_recorded(tmp_path, builder, views, reason):
    seen = {}
    sc = SimpleNamespace(set_metrics=seen.update)
    asyncio.run(hb.run(sc, tmp_path / "m.glb", {"base_color": "x"}, builder, {"views": views}))
    assert reason in seen["head_bake"]["reason"]


def test_clothing_below_the_mouth_is_not_baked(ball):
    mesh, atlas = ball
    _, _, side = hb._in_frame(FRAME, atlas.pos)
    below = (EYE_Y - atlas.pos[:, 1]) / S
    skin, cloth = np.array([0.8, 0.6, 0.5]), np.array([0.4, 0.4, 0.45])
    worn = (below > 1.3) & (side > 0.9 * S)
    builder = _colour_tex(atlas, np.where(worn[:, None], cloth, skin))
    hair = worn | (atlas.pos[:, 1] > EYE_Y + 0.9 * S)         # the hair map can take grey cloth for hair
    builder = _colour_tex(atlas, np.where((atlas.pos[:, 1] > EYE_Y + 0.9 * S)[:, None], 0.03, np.where(worn[:, None], cloth, skin)))
    region = hb.bake_region(atlas, builder, FRAME, hair, hb.real_scale(mesh))
    head = headframe.head_region(FRAME, atlas.pos) > 0.99
    deep = head & (below > 1.5) & (below < 1.8) & (side > 1.2 * S)
    bare = head & (below > 1.2) & (below < 1.8) & (side < 0.6 * S)
    assert deep.any() and region[deep].max() < 0.05
    assert bare.any() and region[bare].min() > 0.95
    low = below > hb.NECK_END[1] + 0.01
    assert low.any() and region[low].max() == 0.0


def test_hair_the_front_draws_lighter_than_the_back_keeps_its_colour(ball, monkeypatch):
    mesh, atlas = ball
    specs = [s for s in _specs(mesh, monkeypatch) if s.name in ("front", "back")]
    base = _colour_tex(atlas, np.array([0.2, 0.2, 0.2]))
    hair = atlas.pos[:, 1] > EYE_Y + 0.5 * S
    light, dark = np.array([0.55, 0.3, 0.18]), np.array([0.12, 0.07, 0.05])

    async def draw(name, render, prompt, seed):
        return np.where(render.mask[..., None], light if name == "front" else dark, mv.GREY)

    out, _ = asyncio.run(hb.bake(mesh, atlas, base, hair, FRAME, specs, draw, region=headframe.head_region(FRAME, atlas.pos)))
    _, ahead, side = hb._in_frame(FRAME, atlas.pos)
    front_top = hair & (ahead > 1.0 * S) & (side < 0.5 * S) & (atlas.pos[:, 1] > EYE_Y + 0.8 * S)
    got = out.reshape(-1, 3)[atlas.idx[front_top]]
    assert front_top.sum() > 50 and (np.abs(got - light).max(1) < 0.05).mean() > 0.95


def test_bake_matches_full_apply_reference(ball, monkeypatch):
    mesh, atlas = ball
    specs = _specs(mesh, monkeypatch)
    base = _colour_tex(atlas, np.array([0.2, 0.25, 0.3]))
    hair = atlas.pos[:, 1] > EYE_Y + 0.5 * S
    region = headframe.head_region(FRAME, atlas.pos)

    async def draw(name, render, prompt, seed):
        col = np.array([0.85, 0.4, 0.35]) if name == "front" else np.array([0.65, 0.45, 0.35])
        return np.where(render.mask[..., None], col, mv.GREY)

    out, info = asyncio.run(hb.bake(mesh, atlas, base.copy(), hair, FRAME, specs, draw, region=region))

    # Full-copy Laydown.apply reference.
    down = mv.Laydown(atlas, power=hb.POWER)
    hair_tex = np.zeros((SIDE * SIDE, 3))
    hair_tex[atlas.idx] = hair[:, None]
    hair_tex = hair_tex.reshape(SIDE, SIDE, 3)
    work, cover = base.copy(), np.zeros(len(atlas.idx))
    for spec in specs:
        render = mv.render_view(mesh, work, spec.camera)
        picture, _ = asyncio.run(hb.draw_view(spec, render, draw, "The hair is the same colour all over, smooth, with fine strands."))
        if not spec.front:
            cov = np.zeros((SIDE * SIDE, 3))
            cov[atlas.idx] = cover[:, None]
            cov_px = sp.render_colour(render.raster, cov.reshape(SIDE, SIDE, 3), bg=0.0)[..., 0]
            hair_px = render.mask & (sp.render_colour(render.raster, hair_tex, bg=0.0)[..., 0] > 0.5)
            picture = hb.match_hair(picture, render.image, hair_px, cov_px)
        down.add(render, picture, mv.cutout(picture, render.mask))
        work, cover = down.apply(base, region=region, full_at=hb.FULL_AT)
    flat = work.reshape(-1, 3).copy()
    col = flat[atlas.idx]
    seen = np.clip(down.wsum / hb.FULL_AT, 0, 1)
    for kind in (hair, ~hair):          # skin from skin, hair from hair
        hb._fill_nearest(col, atlas.pos, np.nonzero((region > 0.5) & (seen < 0.5) & kind)[0],
                         np.nonzero((region > 0.5) & (seen >= 1.0) & kind)[0], hb.FILL_REACH_M / hb.real_scale(mesh))
    flat[atlas.idx] = col
    ref_out = flat.reshape(work.shape)

    assert np.allclose(out, ref_out, atol=1e-5)
    assert info["texels_filled"] >= 0


def _gap_bake(ball, monkeypatch, hair, fail="quarter_left"):
    """Bake with the front drawing one colour and every other view another, one three-quarter failing."""
    mesh, atlas = ball
    specs = _specs(mesh, monkeypatch)
    real = hb.draw_view

    async def draw_view(spec, render, draw, note, **kw):
        if spec.name.startswith(fail):                      # and its retry at a smaller turn
            return None, [{"seed": 11, "ok": False}]
        return await real(spec, render, draw, note, **kw)

    async def draw(name, render, prompt, seed):
        col = np.array([0.5, 0.25, 0.1]) if name == "front" else np.array([0.9, 0.7, 0.6])
        return np.where(render.mask[..., None], col, mv.GREY)

    monkeypatch.setattr(hb, "draw_view", draw_view)
    out, info = asyncio.run(hb.bake(mesh, atlas, _colour_tex(atlas, 0.2), hair, FRAME, specs, draw))
    cam = {s.name: s.camera for s in specs}
    return out.reshape(-1, 3)[atlas.idx], info, cam


def test_a_failed_three_quarter_is_drawn_again_at_a_smaller_turn(ball, monkeypatch):
    mesh, atlas = ball
    specs = _specs(mesh, monkeypatch)
    real, drawn = hb.draw_view, {}

    async def draw_view(spec, render, draw, note, **kw):
        drawn[spec.name] = spec
        if spec.name == "quarter_left":
            return None, [{"seed": 11, "ok": False}, {"seed": 12, "ok": False}]
        return await real(spec, render, draw, note, **kw)

    async def draw(name, render, prompt, seed):
        return np.where(render.mask[..., None], np.array([0.9, 0.7, 0.6]), mv.GREY)

    monkeypatch.setattr(hb, "draw_view", draw_view)
    out, info = asyncio.run(hb.bake(mesh, atlas, _colour_tex(atlas, 0.2), np.zeros(len(atlas.idx), bool), FRAME, specs, draw))
    views = info["views"]
    assert views["quarter_left"]["retried_as"] == "quarter_left_at30" and "front_claims" not in views["quarter_left"]
    assert views["quarter_left_at30"]["used"] == 11 and hb._turn(drawn["quarter_left_at30"].camera, FRAME) == hb.RETRY_TURN
    assert "retried_as" not in views["quarter_right"]


def test_a_laid_placed_quarter_keeps_its_side_when_the_45_degree_view_fails(ball, monkeypatch):
    mesh, atlas = ball
    specs = _specs(mesh, monkeypatch)
    placed = hb.ViewSpec("head_quarter", mv.head_camera(FRAME, -18.0, size=256), "face")
    specs = [specs[0], placed] + [s for s in specs[1:] if s.name != "quarter_right"]
    specs.insert(3, hb.ViewSpec("quarter_right", mv.head_camera(FRAME, -45.0, size=256), "face"))
    real = hb.draw_view

    async def draw_view(spec, render, draw, note, **kw):
        if spec.name.startswith("quarter_right"):
            return None, [{"seed": 11, "ok": False}]
        return await real(spec, render, draw, note, **kw)

    async def draw(name, render, prompt, seed):
        return np.where(render.mask[..., None], np.array([0.9, 0.7, 0.6]), mv.GREY)

    monkeypatch.setattr(hb, "draw_view", draw_view)
    _, info = asyncio.run(hb.bake(mesh, atlas, _colour_tex(atlas, 0.2), np.zeros(len(atlas.idx), bool), FRAME, specs, draw))
    right = info["views"]["quarter_right"]
    assert "front_claims" not in right and "retried_as" not in right     # 18 degrees is near 30: no retry, no claim
    assert hb.retry_spec(specs[0], FRAME) is None and hb.retry_spec(placed, FRAME) is None


def test_a_placed_quarter_turned_little_does_not_stand_in_for_the_45_degree_view():
    front = hb.HeadPicture(mv.head_camera(FRAME, 0.0, size=64), None, None)
    for turn, drawn in ((-18.0, True), (-40.0, False)):
        placed = hb.HeadPicture(mv.head_camera(FRAME, turn, size=64), None, None)
        names = [s.name for s in hb.view_specs(FRAME, {sp.HEAD_VIEW: front, "head_quarter": placed})]
        assert ("quarter_right" in names) == drawn and "quarter_left" in names and "head_quarter" in names


def test_the_front_takes_over_a_failed_three_quarters_skin(ball, monkeypatch):
    mesh, atlas = ball
    hair = np.zeros(len(atlas.idx), bool)
    after, info, cam = _gap_bake(ball, monkeypatch, hair)
    assert info["views"]["quarter_left"]["front_claims"] and "front_claims" not in info["views"]["quarter_right"]
    front_cos = cam["front"].cos_to_camera(atlas.nrm, atlas.pos)
    region = headframe.head_region(FRAME, atlas.pos) > 0.99

    def share_of_front(quarter):       # where the quarter looks squarely and the front only at a slant
        at = region & (cam[quarter].cos_to_camera(atlas.nrm, atlas.pos) > 0.9) & (front_cos > 0.35) & (front_cos < 0.6)
        assert at.sum() > 20
        return float(np.mean((0.9 - after[at, 0]) / 0.4))

    assert share_of_front("quarter_left") > 0.5             # mostly the front's colour, not the side view's
    assert share_of_front("quarter_right") < 0.3            # the quarter that held paints its own share, as before


def test_the_front_leaves_the_hair_beside_a_failed_three_quarter_to_the_side_views(ball, monkeypatch):
    mesh, atlas = ball
    hair = atlas.pos[:, 1] > EYE_Y + 0.3 * S
    after, _, cam = _gap_bake(ball, monkeypatch, hair)
    with monkeypatch.context() as m:
        m.setattr(hb, "GAP_CLAIM", 0.0)
        before, _, _ = _gap_bake(ball, monkeypatch, hair)
    front_cos = cam["front"].cos_to_camera(atlas.nrm, atlas.pos)
    quarter_cos = cam["quarter_left"].cos_to_camera(atlas.nrm, atlas.pos)
    gap = (headframe.head_region(FRAME, atlas.pos) > 0.99) & (quarter_cos > 0.75)
    deep_hair = gap & (atlas.pos[:, 1] > EYE_Y + 0.5 * S) & (front_cos < 0.6)
    skin = gap & ~hair & (quarter_cos > 0.9) & (front_cos > 0.35) & (front_cos < 0.6)
    assert deep_hair.sum() > 20 and skin.sum() > 20
    assert np.abs(after[deep_hair] - before[deep_hair]).max() < 0.02
    assert np.abs(after[skin] - before[skin]).mean() > 0.1


def test_laydown_power_and_soften(ball):
    mesh, atlas = ball
    camera = face.Camera(np.array([0.0, EYE_Y, 0.0]), 0.0, 0.3, 128)
    render = mv.render_view(mesh, _colour_tex(atlas, 0.5), camera)
    picture = np.ones((128, 128, 3))
    plain, flat, none = (mv.Laydown(atlas, power=6.0) for _ in range(3))
    plain.add(render, picture)
    flat.add(render, picture, power=0.0)
    none.add(render, picture, soften=lambda w: np.zeros(len(w)))
    seen = plain.wsum > 0
    assert seen.any() and np.allclose(flat.wsum[seen], 1.0) and not none.wsum.any()


def test_laydown_with_soften_of_one_gives_the_plain_numbers_chunk_by_chunk(ball, monkeypatch):
    mesh, atlas = ball
    monkeypatch.setattr(sp, "CHUNK", 4096)          # several chunks on the small test atlas
    camera = face.Camera(np.array([0.0, EYE_Y, 0.0]), 30.0, 0.3, 128)
    render = mv.render_view(mesh, _colour_tex(atlas, 0.5), camera)
    picture = np.random.default_rng(1).random((128, 128, 3))
    plain, soft = mv.Laydown(atlas, power=6.0), mv.Laydown(atlas, power=6.0)
    plain.add(render, picture)
    soft.add(render, picture, soften=lambda w: np.ones(len(w)))
    assert len(atlas.idx) > 3 * 4096 and plain.wsum.any()
    assert np.array_equal(plain.wsum, soft.wsum) and np.array_equal(plain.acc, soft.acc)


# --- another kind off the neck and ears, and the neck painted afresh ------------------------------------------------


SKIN_RGB, HAIR_RGB, BLUE_RGB = np.array([0.8, 0.6, 0.5]), np.array([0.08, 0.06, 0.05]), np.array([0.1, 0.2, 0.7])
BROWN_RGB = np.array([0.24, 0.11, 0.04])                  # dark brown hair, darker than the mark on the neck below


def test_a_redraw_paints_only_skin_on_skin_and_hair_on_hair_outside_the_face():
    n = 64
    subject = np.ones((n, n), bool)
    hair_px = np.zeros((n, n), bool)
    hair_px[:16] = True                                     # the model's hair along the top
    check_px = np.ones((n, n), bool)
    check_px[16:40, 16:48] = False                          # the face, painted as drawn
    pic = np.ones((n, n, 3)) * SKIN_RGB
    pic[:16, :32] = HAIR_RGB                                # hair on the hair: kept
    pic[:16, 32:] = SKIN_RGB                                # skin on the hair (an ear drawn over it): dropped
    pic[44:, :20] = BLUE_RGB                                # the redraw's collar up the neck: dropped
    pic[44:, 20:40] = mv.GREY                               # the background beside an ear: dropped
    pic[20:30, 20:30] = BLUE_RGB                            # inside the face nothing is checked
    keep, ref = hb.same_kind(pic, subject, hair_px, check_px, ~check_px & ~hair_px, None)
    assert keep[:16, :32].all() and not keep[:16, 32:].any()
    assert not keep[44:, :40].any() and keep[44:, 40:].all()
    assert keep[20:30, 20:30].all()
    assert np.linalg.norm(ref - hb._lab(SKIN_RGB[None])[0]) < 5       # read off the redraw's own face


def test_a_view_with_no_face_is_judged_on_the_skin_read_from_an_earlier_one():
    n = 64
    subject, hair_px, check_px = np.ones((n, n), bool), np.zeros((n, n), bool), np.ones((n, n), bool)
    no_face = np.zeros((n, n), bool)
    pic = np.ones((n, n, 3)) * SKIN_RGB
    pic[32:] = BLUE_RGB
    ref = hb._lab(SKIN_RGB[None])[0]
    keep, got = hb.same_kind(pic, subject, hair_px, check_px, no_face, ref)
    assert keep[:32].all() and not keep[32:].any() and got is ref
    keep, _ = hb.same_kind(pic, subject, hair_px, check_px, no_face, None)
    assert keep.all()                                       # no skin colour known: nothing to judge it by


def test_the_bake_keeps_a_redraws_collar_off_the_models_skin(ball, monkeypatch):
    mesh, atlas = ball
    specs = [s for s in _specs(mesh, monkeypatch) if s.name in ("front", "back")]
    base = _colour_tex(atlas, np.array([0.7, 0.5, 0.4]))
    hair = np.zeros(len(atlas.idx), bool)
    region = headframe.head_region(FRAME, atlas.pos)

    async def draw(name, render, prompt, seed):
        return np.where(render.mask[..., None], SKIN_RGB if name == "front" else BLUE_RGB, mv.GREY)

    _, ahead, _ = hb._in_frame(FRAME, atlas.pos)
    back = (region > 0.99) & (ahead < -0.8 * S)
    blue = lambda out: (np.abs(out.reshape(-1, 3)[atlas.idx[back]] - BLUE_RGB).max(1) < 0.1).mean()
    plain, _ = asyncio.run(hb.bake(mesh, atlas, base.copy(), hair, FRAME, specs, draw, region=region))
    assert back.sum() > 100 and blue(plain) > 0.8          # without the builder's skin, the back takes the blue
    out, info = asyncio.run(hb.bake(mesh, atlas, base.copy(), hair, FRAME, specs, draw, region=region,
                                    skin=np.ones(len(atlas.idx), bool)))
    assert blue(out) == 0.0 and info["views"]["back"]["other_kind"] > 0.9
    core = (region > 0.99) & hb.face_core(FRAME, atlas.pos) & (ahead > 1.3 * S)
    assert core.any() and np.abs(out.reshape(-1, 3)[atlas.idx[core]] - SKIN_RGB).max() < 0.05


R_NECK = 0.05                                           # 0.78 eye spacings


def _neck(n=64, m=48):
    """A neck: an upright tube round the frame's centre line from the crown to 3.4 eye spacings below eye height, the
    inside of a collar ring (facing in) round its foot, and a triangle at the floor so the figure has a height."""
    cx, cz = FRAME.centre
    a, t = np.meshgrid(np.linspace(-np.pi, np.pi, n), np.linspace(0, 1, m), indexing="ij")
    y = EYE_Y + 1.2 * S - t * 4.6 * S                       # from the crown
    tube = np.stack([cx + R_NECK * np.sin(a), y, cz + R_NECK * np.cos(a)], -1).reshape(-1, 3)
    tube_uv = np.stack([(a + np.pi) / (2 * np.pi), 0.1 + 0.5 * t], -1).reshape(-1, 2)
    idx = np.arange(n * m).reshape(n, m)
    q = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    tube_f = np.concatenate([np.stack([q[0], q[2], q[1]], -1).reshape(-1, 3), np.stack([q[0], q[3], q[2]], -1).reshape(-1, 3)])
    ring = np.stack([cx + 1.15 * S * np.sin(a[:, :8]), EYE_Y - (2.0 + 0.1 * t[:, :8] / t[0, 7]) * S,
                     cz + 1.15 * S * np.cos(a[:, :8])], -1).reshape(-1, 3)
    ring_uv = np.stack([(a[:, :8] + np.pi) / (2 * np.pi), 0.7 + 0.1 * t[:, :8] / t[0, 7]], -1).reshape(-1, 2)
    ridx = np.arange(n * 8).reshape(n, 8) + len(tube)
    r = ridx[:-1, :-1], ridx[1:, :-1], ridx[1:, 1:], ridx[:-1, 1:]
    ring_f = np.concatenate([np.stack([r[0], r[1], r[2]], -1).reshape(-1, 3), np.stack([r[0], r[2], r[3]], -1).reshape(-1, 3)])
    at = len(tube) + len(ring)
    ahead = FRAME.centre[1] + 1.2 * S                       # the cheeks, where the face's skin colour is read
    cheeks = [[cx - 0.5 * S, EYE_Y - 0.5 * S, ahead], [cx + 0.5 * S, EYE_Y - 0.5 * S, ahead],
              [cx + 0.5 * S, EYE_Y - 1.2 * S, ahead], [cx - 0.5 * S, EYE_Y - 1.2 * S, ahead]]
    verts = np.concatenate([tube, ring, [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0]], cheeks])
    uvs = np.concatenate([tube_uv, ring_uv, [[0.0, 0.0], [0.05, 0.0], [0.0, 0.05]],
                          [[0.85, 0.95], [0.95, 0.95], [0.95, 0.85], [0.85, 0.85]]])
    c = at + 3
    faces = np.concatenate([tube_f, ring_f, [[at, at + 1, at + 2], [c, c + 2, c + 1], [c, c + 3, c + 2]]])
    return {"verts": verts, "faces": faces, "uv": uvs, "vnormals": face.smooth_normals(verts, faces)}


@pytest.fixture(scope="module")
def neck():
    mesh = _neck()
    return mesh, sp.Atlas(mesh, SIDE)


def test_the_neck_is_found_by_its_shape_and_its_clothing_left_alone(neck):
    mesh, atlas = neck
    pos = atlas.pos
    below = (EYE_Y - pos[:, 1]) / S
    r, ahead, side = hb._in_frame(FRAME, pos)
    tube = np.abs(r - R_NECK) < 0.002
    ring = r > 1.1 * S
    turn = np.degrees(np.arctan2(pos[:, 0] - FRAME.centre[0], pos[:, 2] - FRAME.centre[1]))
    within = lambda lo, hi, a0, a1: tube & (below > lo) & (below < hi) & (turn > a0) & (turn < a1)
    mark = within(1.6, 2.3, -20, 20)                        # the builder's darker skin on the front of the neck: neck
    scarf = within(1.3, 2.5, 145, 180)                       # a red scarf the builder coloured on the back: clothing
    collar = within(1.3, 2.5, -135, -90)                     # the pictures painted a blue collar here: clothing
    rim = within(1.3, 2.5, 55, 100)                          # and a light metal rim here: clothing
    leather = within(1.3, 2.5, -180, -140)                   # a tan leather band, the skin's hue, 34 Lab off: clothing
    builder = np.where(mark[:, None], [0.5, 0.35, 0.27], SKIN_RGB)   # 26 Lab from the skin, inside NECK_LAB
    builder = np.where(leather[:, None], [0.42, 0.28, 0.2], builder)
    builder = np.where(scarf[:, None], [0.7, 0.12, 0.12], builder)
    hanging = within(1.3, 2.5, 100, 145)                     # brown hair hanging beside the neck, under the hair map's reach
    builder = np.where(hanging[:, None], BROWN_RGB, builder)
    builder[below < 1.0] = SKIN_RGB                          # the cheeks the skin colour is read from
    builder[atlas.pos[:, 1] > EYE_Y + 0.9 * S] = BROWN_RGB   # the crown's hair
    painted = np.where(collar[:, None], BLUE_RGB, np.where(rim[:, None], [0.75, 0.75, 0.76], [0.5, 0.35, 0.3]))
    hair = tube & (below > 1.1) & (below < 1.3) & (np.abs(turn) > 150)   # hair painted on the nape itself: neck
    hair |= pos[:, 1] > EYE_Y + 0.9 * S                      # the crown's hair, as the hair map finds it
    w = hb.neck_weight(atlas, _colour_tex(atlas, painted), _colour_tex(atlas, builder), FRAME, hair, hb.real_scale(mesh))
    inner = lambda sel, m=0.012: sel & (EdgeShrink(pos, sel, m / hb.real_scale(mesh)))
    bare = within(1.6, 2.1, -75, -35)
    assert inner(bare, 0.004).any() and w[inner(bare, 0.004)].min() > 0.9
    assert inner(mark, 0.004).any() and w[inner(mark, 0.004)].min() > 0.9
    for sel in (scarf, collar, rim, hanging, leather):
        assert inner(sel, 0.01).any() and w[inner(sel, 0.01)].max() < 0.1
    assert ring.any() and w[ring].max() < 0.05              # the inside of the collar faces in
    assert w[below < hb.NECK_FROM - 0.1].max() == 0.0 and w[below > headframe.BELOW_OUT].max() == 0.0
    nape = hair & (np.abs(turn) > 160) & (below > 1.0)
    assert nape.any() and np.median(w[nape]) > 0.3


def EdgeShrink(pos, sel, reach):
    """Per point: in sel and every sel-less point is further than reach away."""
    from scipy.spatial import cKDTree

    out_pts = pos[~sel]
    d, _ = cKDTree(out_pts).query(pos, k=1)
    return d > reach


def test_the_neck_takes_the_jaws_skin_smoothly(neck):
    mesh, atlas = neck
    below = (EYE_Y - atlas.pos[:, 1]) / S
    rng = np.random.default_rng(1)
    col = rng.uniform(0.1, 0.6, (len(atlas.idx), 3))         # streaks and patches
    jaw = below < 0.9
    col[jaw] = SKIN_RGB
    weight = np.clip((below - 1.0) / 0.5, 0, 1) * (below < 3.0)
    before = col.copy()
    n = hb.neck_paint(col, atlas.pos, weight, jaw, hb.real_scale(mesh))
    full = weight > 0.999
    assert n == (weight > 0.01).sum() and full.any()
    assert np.abs(col[full] - SKIN_RGB).max() < 0.02
    assert np.array_equal(col[weight == 0], before[weight == 0])


def test_light_hair_drawn_on_the_hair_is_kept():
    n = 64
    subject, hair_px, check_px = np.ones((n, n), bool), np.zeros((n, n), bool), np.ones((n, n), bool)
    hair_px[:32] = True
    face_px = np.zeros((n, n), bool)
    face_px[40:, 20:44] = True
    check_px[face_px] = False
    blonde = np.array([0.85, 0.72, 0.45])
    pic = np.ones((n, n, 3)) * SKIN_RGB
    pic[:32] = blonde
    pic[:8, :8] = mv.GREY                                   # the background drawn on the hair: dropped
    keep, _ = hb.same_kind(pic, subject, hair_px, check_px, face_px, None)
    assert keep[8:32].all() and not keep[:8, :8].any()


def test_the_bake_paints_the_neck_afresh_and_nothing_below_the_head(neck, monkeypatch):
    mesh, atlas = neck
    below = (EYE_Y - atlas.pos[:, 1]) / S
    base = _colour_tex(atlas, np.array([0.3, 0.2, 0.2]))
    weight = np.where((below > 1.5) & (below < 2.0), 1.0, 0.0)
    monkeypatch.setattr(hb, "marks", lambda img: {"eyes": np.zeros((2, 2)), "mouth": np.zeros(2)})
    spec = hb.ViewSpec("front", mv.head_camera(FRAME, 0.0, size=256), "face", front=True)
    hair = np.zeros(len(atlas.idx), bool)

    async def draw(name, render, prompt, seed):
        return np.where(render.mask[..., None], SKIN_RGB, mv.GREY)

    out, info = asyncio.run(hb.bake(mesh, atlas, base, hair, FRAME, [spec], draw, region=np.ones(len(atlas.idx)), neck=weight))
    flat = out.reshape(-1, 3)[atlas.idx]
    assert info["neck_painted"] == int((weight > 0.01).sum()) > 0
    assert np.abs(flat[weight > 0.99] - SKIN_RGB).max() < 0.05      # the seen face's skin, all round the neck
    floor = atlas.pos[:, 1] < 0.1
    assert np.allclose(flat[floor], base.reshape(-1, 3)[atlas.idx][floor])


def test_blonde_hair_hanging_beside_a_pale_neck_is_left_alone(neck):
    mesh, atlas = neck
    pos = atlas.pos
    below = (EYE_Y - pos[:, 1]) / S
    turn = np.degrees(np.arctan2(pos[:, 0] - FRAME.centre[0], pos[:, 2] - FRAME.centre[1]))
    blonde = np.array([0.85, 0.72, 0.45])                   # near the skin's colour (under SKIN_LAB), the skin's hue
    crown = pos[:, 1] > EYE_Y + 0.9 * S
    hanging = (below > 1.3) & (below < 2.1) & (turn > 100) & (turn < 160)
    builder = np.where((crown | hanging)[:, None], blonde, SKIN_RGB)
    painted = np.tile([0.7, 0.5, 0.42], (len(pos), 1))
    inner = lambda sel: sel & EdgeShrink(pos, sel, 0.01 / hb.real_scale(mesh))
    w = hb.neck_weight(atlas, _colour_tex(atlas, painted), _colour_tex(atlas, builder), FRAME, crown, hb.real_scale(mesh))
    assert inner(hanging).any() and w[inner(hanging)].max() < 0.1
    bare = (below > 1.5) & (below < 2.0) & (turn > -60) & (turn < -20)
    assert w[inner(bare)].min() > 0.9
    bald = hb.neck_weight(atlas, _colour_tex(atlas, painted), _colour_tex(atlas, np.tile(SKIN_RGB, (len(pos), 1))), FRAME,
                          np.zeros(len(pos), bool), hb.real_scale(mesh))
    assert bald[inner(bare)].min() > 0.9                    # a bare crown: the skin is not taken for hair


def test_a_deep_brown_neck_is_neck(neck):
    mesh, atlas = neck
    pos = atlas.pos
    below = (EYE_Y - pos[:, 1]) / S
    turn = np.degrees(np.arctan2(pos[:, 0] - FRAME.centre[0], pos[:, 2] - FRAME.centre[1]))
    skin = np.array([0.18, 0.12, 0.09])                     # little colour (Lab chroma about 10)
    builder = np.where((below > 1.0)[:, None], skin * 0.7, skin)    # the neck in shadow, darker still
    painted = np.tile(skin * 0.8, (len(pos), 1))
    w = hb.neck_weight(atlas, _colour_tex(atlas, painted), _colour_tex(atlas, np.tile(builder, (1, 1))), FRAME,
                       np.zeros(len(pos), bool), hb.real_scale(mesh))
    bare = (below > 1.5) & (below < 2.0) & (np.abs(turn) < 60) & (np.abs(np.hypot(pos[:, 0] - FRAME.centre[0], pos[:, 2] - FRAME.centre[1]) - R_NECK) < 0.002)
    assert bare.any() and w[bare].min() > 0.9


def test_a_torn_skin_edge_on_the_lower_neck_is_painted_over_smoothly(neck):
    mesh, atlas = neck
    pos = atlas.pos
    below = (EYE_Y - pos[:, 1]) / S
    r, _, _ = hb._in_frame(FRAME, pos)
    tube = np.abs(r - R_NECK) < 0.002
    turn = np.degrees(np.arctan2(pos[:, 0] - FRAME.centre[0], pos[:, 2] - FRAME.centre[1]))
    # the builder's skin ends in grey teeth 5 mm long (0.08 eye spacings), one every 10 degrees round the neck
    edge = 2.0 - 0.08 * ((turn / 10.0) % 1.0)
    builder = np.where((below > edge)[:, None], [0.3, 0.25, 0.17], SKIN_RGB)
    painted = np.tile([0.5, 0.35, 0.3], (len(pos), 1))
    w = hb.neck_weight(atlas, _colour_tex(atlas, painted), _colour_tex(atlas, builder), FRAME, np.zeros(len(pos), bool),
                       hb.real_scale(mesh))
    front = tube & (np.abs(turn) < 60)
    teeth = front & (below > 1.75) & (below < 2.0)
    assert (teeth & (below > edge)).any() and w[teeth].min() > 0.9         # the grey teeth take the skin
    # the paint ends on one smooth line: where it falls under a half, the same height all round the front
    ends = [below[front & (np.abs(turn - a) < 3) & (w > 0.5)].max() for a in range(-50, 51, 5)]
    assert np.ptp(ends) < 0.05 and min(ends) > 2.0                      # one texel row (0.036) against 0.08 teeth
    assert w[front & (below > 2.0 + hb.NECK_DOWN_M / hb.real_scale(mesh) / S + 0.1)].max() < 0.1   # and not far below


def test_the_normal_map_goes_flat_on_the_baked_skin_below_the_nose(neck):
    mesh, atlas = neck
    pos = atlas.pos
    below = (EYE_Y - pos[:, 1]) / S
    turn = np.degrees(np.arctan2(pos[:, 0] - FRAME.centre[0], pos[:, 2] - FRAME.centre[1]))
    hair = (np.abs(turn) > 150) & (below < 1.0)
    n = len(pos)
    w = hb.flat_weight(atlas, FRAME, np.ones(n), np.ones(n, bool), hair, np.zeros(n), hb.real_scale(mesh))
    tilted = np.full((SIDE * 2, SIDE * 2, 3), [0.8, 0.5, 0.8])              # steps the builder left: 37 degrees off
    flat = hb.flatten_normal(tilted, atlas, w)
    up = lambda sel: flat[2 * (atlas.idx[sel] // SIDE), 2 * (atlas.idx[sel] % SIDE)]      # the map is twice the atlas's size
    inner = lambda sel: sel & EdgeShrink(pos, sel, 0.02 / hb.real_scale(mesh))   # past the fade (NECK_VOTE_M)
    jaw = inner((below > 1.4) & (below < 2.0) & (np.abs(turn) < 40))
    nose = inner(hb.face_core(FRAME, pos) & (below < hb.FLAT_FADE[0]) & (below > 0.3))
    assert jaw.any() and np.abs(up(jaw) - [0.5, 0.5, 1.0]).max() < 0.02
    assert nose.any() and np.abs(up(nose) - [0.8, 0.5, 0.8]).max() < 0.02  # the eyes and nose keep theirs
    assert inner(hair).any() and np.abs(up(inner(hair)) - [0.8, 0.5, 0.8]).max() < 0.02
    assert np.array_equal(hb.flatten_normal(tilted, atlas, np.zeros(n)), tilted)


def test_a_coloured_collar_under_the_skin_keeps_its_colour(neck):
    mesh, atlas = neck
    pos = atlas.pos
    below = (EYE_Y - pos[:, 1]) / S
    r, _, _ = hb._in_frame(FRAME, pos)
    turn = np.degrees(np.arctan2(pos[:, 0] - FRAME.centre[0], pos[:, 2] - FRAME.centre[1]))
    red = below > 2.0                                       # a red collar (builder and pictures) straight under bare skin
    builder = np.where(red[:, None], [0.7, 0.12, 0.12], SKIN_RGB)
    painted = np.where(red[:, None], [0.65, 0.15, 0.12], [0.5, 0.35, 0.3])
    w = hb.neck_weight(atlas, _colour_tex(atlas, painted), _colour_tex(atlas, builder), FRAME, np.zeros(len(pos), bool),
                       hb.real_scale(mesh))
    collar = (np.abs(r - R_NECK) < 0.002) & (np.abs(turn) < 60) & (below > 2.0 + 0.003 / hb.real_scale(mesh) / S)
    assert collar.any() and w[collar].max() < 0.1


def test_the_ears_keep_their_normal_map(neck):
    mesh, atlas = neck
    pos = atlas.pos
    below = (EYE_Y - pos[:, 1]) / S
    n = len(pos)
    w = hb.flat_weight(atlas, FRAME, np.ones(n), np.ones(n, bool), np.zeros(n, bool), np.zeros(n), hb.real_scale(mesh))
    side = ~hb.face_core(FRAME, pos) & (below > 0.0) & (below < hb.FLAT_SIDE_FADE[0])    # beside the face, above the lobes
    assert side.any() and w[side].max() == 0.0
    assert w[(below > 1.6) & (below < 2.0)].min() > 0.9


@pytest.mark.parametrize("reach", [1.0, 0.26, 0.15])
def test_a_bare_heads_gap_fades_into_the_skin_around_it(reach):
    """An unseen stretch between two tones blends them, with no step where the views stop, whether the gap is within
    reach of one side, just under twice the reach, or wider."""
    x = np.linspace(0.0, 1.0, 20001)
    pos = np.stack([x, np.zeros_like(x), np.zeros_like(x)], 1)
    seen = np.clip((np.abs(x - 0.5) - 0.2) / 0.05, 0.0, 1.0)          # none between 0.3 and 0.7, full past 0.25 and 0.75
    base = np.zeros((20001, 3))
    tone = np.where(x < 0.5, 0.4, 0.8)[:, None]
    col = base * (1 - seen[:, None]) + tone * seen[:, None]
    filled = hb._blend_unseen(col, base, pos, seen, np.ones(20001), reach)
    assert filled == int((seen < 0.5).sum())
    assert np.abs(col[200:, 0] - col[:-200, 0]).max() < 0.08           # over each hundredth of the stretch
    assert col[:, 0].min() > 0.39 and col[:, 0].max() < 0.81


def test_a_bare_heads_blend_fades_out_past_any_gap_on_a_head():
    """Seen skin on one side only: its whole tone well past the reach, the base far beyond, and no step between."""
    x = np.linspace(0.0, 1.0, 20001)
    pos = np.stack([x, np.zeros_like(x), np.zeros_like(x)], 1)
    seen = (x <= 0.1).astype(float)
    base = np.zeros((20001, 3))
    col = base + 0.5 * seen[:, None]
    hb._blend_unseen(col, base, pos, seen, np.ones(20001), 0.2)       # reaches: 1.9 at x=0.48, past 3 from x=0.72
    assert np.allclose(col[x < 0.48, 0], 0.5) and np.allclose(col[x > 0.72, 0], 0.0)
    assert np.abs(np.diff(col[:, 0])).max() < 0.005
