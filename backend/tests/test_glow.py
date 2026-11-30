"""Glow map for scenery (vgac/glow.py): which picture pixels glow, and how the map travels to the export and the importer."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from vgac import glow
from vgac.stages import export

REPO = Path(__file__).resolve().parents[2]


def _sign(panel, letters):
    """A grey picture with a 60 x 30 sign panel carrying a bar of pale letters, and a plain 60 x 30 box of the same panel colour."""
    img = np.full((200, 200, 3), 0.3)
    img[20:50, 20:80] = panel
    for x in (30, 44, 58):                 # three letters, 6 x 8 pixels each
        img[30:38, x:x + 6] = letters
    img[120:150, 20:80] = panel            # the same colour, no letters
    return img


def test_letters_glow_brightest_and_plain_panels_do_not():
    out, rec = glow.mask_picture(_sign((0.9, 0.2, 0.8), (1.0, 0.9, 1.0)))   # neon pink panel, near-white letters
    assert rec["signs"] == 1
    assert out[33, 47].min() > 0.8                          # the letters glow in their own colour (pale: low saturation)
    assert 0.3 < out[25, 25].max() < out[33, 47].max()      # the panel glows less
    assert out[135, 50].max() == 0.0                        # the same panel without letters does not


def test_warm_signs_and_surfaces_do_not_glow():
    out, rec = glow.mask_picture(_sign((1.0, 0.6, 0.15), (1.0, 0.95, 0.8)))   # orange with pale marks: a box, an awning
    assert out.max() == 0.0 and rec["signs"] == 0


def test_glow_categories_and_travels_to_export():
    """Buildings, vehicles and objects carry a glow map; only buildings keep the triangles under a lettered sign."""
    glowing = {"environment", "vehicle", "prop_rigid", "prop_articulated"}
    for p in (REPO / "backend/vgac/data/categories").glob("*.yaml"):
        cat = yaml.safe_load(p.read_text(encoding="utf-8"))
        assert bool(cat.get("emission_map")) == (p.stem in glowing), p.stem
        assert bool(cat.get("keep_signs")) == (p.stem == "environment"), p.stem
    assert "emission" in export.TEXTURE_KEYS and "emission" in export.DELIVER_KEYS
    assert "emission.png" in export.HANDOFF_TEXTURES
    args = export.pack_args("in.glb", "out", "n", [0.5], "hull", ["glb"], {"shading": "smooth"}, emission="emission.png")
    assert args[args.index("--emission") + 1] == "emission.png"
    assert "--emission" not in export.pack_args("in.glb", "out", "n", [0.5], "hull", ["glb"], {"shading": "smooth"})


def test_importer_assigns_the_emission_slot():
    cs = (REPO / "unity-sandbox/Assets/Editor/VgacImport.cs").read_text(encoding="utf-8")
    assert '"_EmissionMap"' in cs and '"emission.png"' in cs and 'EnableKeyword("_EMISSION")' in cs
    pack = (REPO / "backend/vgac/blender/pack.py").read_text(encoding="utf-8")
    assert 'bsdf.inputs["Emission Color"]' in pack


def test_touch_up_keeps_glow_except_where_painted(tmp_path):
    from PIL import Image
    src = np.zeros((8, 8, 3), np.uint8)
    src[:, :] = (200, 100, 50)
    Image.fromarray(src).save(tmp_path / "e.png")
    painted = np.zeros((8, 8), bool)
    painted[:4] = True
    out = glow.carry(tmp_path / "e.png", tmp_path / "o.png", painted)
    arr = np.asarray(Image.open(out))
    assert arr[:4].max() == 0 and arr[4:].min() == 50
    assert glow.carry(tmp_path / "none.png", tmp_path / "o2.png") is None


def _wide_glow(monkeypatch, share_texels):
    """emission_map over a 10 x 10 texture of which `share_texels` texels glow, with the layout and the paint stubbed out."""
    class FakeAtlas:
        shared = 0
        idx = np.arange(100).reshape(10, 10)
        is_gut = np.zeros((10, 10), dtype=bool)

        def __init__(self, mesh, size):
            pass

    em = np.zeros((10, 10, 3))
    em.reshape(-1, 3)[:share_texels] = 1.0
    monkeypatch.setattr(glow, "Atlas", FakeAtlas)
    monkeypatch.setattr(glow.srcproject, "compose", lambda *a, **k: {"base_color": em, "alpha": np.ones((10, 10))})
    view = type("V", (), {"alpha_img": None})()
    kept = {"views": [view], "images": [np.zeros((4, 4, 3))], "n_primary": 1, "category": "environment"}
    return kept


def test_share_guard_holds_the_colour_rule_but_not_the_finders_named_parts(monkeypatch):
    kept = _wide_glow(monkeypatch, 60)   # 0.6 of the painted texels glow, over MAX_SHARE
    monkeypatch.setattr(glow, "mask_picture", lambda im, al=None: (np.ones((4, 4, 3)), {"signs": 1}))
    em, rec = glow.emission_map({}, kept, 10)
    assert em is None and rec["reason"] == "bright and saturated over most of the picture"
    em, rec = glow.emission_map({}, kept, 10, gains=[np.ones((4, 4))])
    assert em is not None and rec["made"] and rec["glow_share"] == 0.6


def test_window_glows_only_where_lit():
    from PIL import Image

    from vgac import finder_worker

    rgb = np.full((40, 40, 3), 0.7, np.float32)          # a pale wall
    rgb[10:20, 10:20] = 0.2                              # dark glass
    rgb[25:35, 10:20] = (1.0, 0.7, 0.2)                  # a warm lit pane
    hsv = np.asarray(Image.fromarray((rgb * 255).astype(np.uint8), "RGB").convert("HSV"))
    mask = np.zeros((40, 40), bool)
    mask[8:37, 8:22] = True
    lit = finder_worker.lit_pixels(rgb, hsv, (8, 8, 22, 37), mask)
    assert not lit[10:20, 10:20].any() and lit[25:35, 10:20].all()

    # a pale cream pane beside a bright wall is lit (bright and warm); a shaded brown patch and a grey-green pane are not
    rgb[:] = 0.92
    rgb[10:20, 10:20] = (0.84, 0.80, 0.66)    # cream: H about 44, S 0.21, V 0.84
    rgb[25:35, 10:20] = (0.49, 0.34, 0.25)    # shaded brown: H 17, V 0.49
    rgb[10:20, 25:35] = (0.74, 0.78, 0.70)    # grey-green glass
    hsv = np.asarray(Image.fromarray((rgb * 255).astype(np.uint8), "RGB").convert("HSV"))
    mask[:] = False
    mask[8:37, 8:37] = True
    lit = finder_worker.lit_pixels(rgb, hsv, (8, 8, 37, 37), mask)
    assert lit[10:20, 10:20].all() and not lit[25:35, 10:20].any() and not lit[10:20, 25:35].any()


def test_window_is_decided_whole_by_its_lit_share():
    from PIL import Image

    from vgac import finder_worker

    def share(lit_cols):
        rgb = np.full((40, 40, 3), 0.5, np.float32)             # a mid wall
        rgb[10:30, 10:10 + lit_cols] = (1.0, 0.7, 0.2)          # warm lit part, the rest of the pane stays wall-coloured grey
        rgb[10:30, 10 + lit_cols:30] = 0.3
        hsv = np.asarray(Image.fromarray((rgb * 255).astype(np.uint8), "RGB").convert("HSV"))
        mask = np.zeros((40, 40), bool)
        mask[10:30, 10:30] = True
        return finder_worker.window_lit_share(rgb, hsv, (10, 10, 30, 30), mask)

    assert share(12) >= finder_worker.WINDOW_LIT_SHARE > share(4)


def test_missed_windows_are_caught_only_when_window_shaped_and_like_the_named_ones():
    from PIL import Image

    from vgac import finder_worker

    rgb = np.full((120, 160, 3), 0.45, np.float32)            # a mid wall
    warm = (1.0, 0.7, 0.2)
    named = np.zeros((120, 160), bool)
    lit = []
    for k in range(5):                                         # five named lit windows, 12 x 20
        m = np.zeros_like(named)
        m[10:30, 6 + k * 18:18 + k * 18] = True
        rgb[m] = warm
        named |= m
        lit.append(m)
    rgb[60:80, 10:22] = warm                                   # a missed window, same size and colour
    rgb[60:64, 40:140] = warm                                  # a long thin warm bar: not a window
    rgb[90:110, 100:112] = (1.0, 0.2, 0.2)                     # a bright red patch: not the windows' colour
    hsv = np.asarray(Image.fromarray((rgb * 255).astype(np.uint8), "RGB").convert("HSV"))
    found = finder_worker.missed_windows(rgb, hsv, named, lit)
    assert len(found) == 1 and found[0][1][60:80, 10:22].all() and not found[0][1][60:64, 40:140].any()
    assert finder_worker.missed_windows(rgb, hsv, named, lit[:4]) == []   # too few named windows to learn from


def test_finder_names_lights_in_few_short_prompts():
    """The person's lit parts are named, the generic "glowing light" first, at most five names to a prompt (a long prompt lowers
    every name's score); signs, figures and windows keep their own kinds."""
    from vgac import finder_worker

    names = [n for g in finder_worker.LIGHT_GROUPS for n in g]
    assert finder_worker.LIGHT_GROUPS[0] == ("glowing light",)
    for phrase in ("lantern", "lamp", "candle", "light bulb", "fire", "lit screen", "hologram", "visor", "thruster", "laser",
                   "energy core", "plasma", "glowing crystal", "glowing rune", "magic orb", "glowing eyes",
                   "glowing mushroom", "wisp", "spell fire", "light strip"):
        assert phrase in names, phrase
    assert len(names) == len(set(names)) and all(len(g) <= 5 for g in finder_worker.LIGHT_GROUPS)
    assert finder_worker.GLOW_PHRASES == {"neon sign": "sign", "neon figure": "figure", "lit window": "window"}


def _scene():
    """A 100 x 100 picture: a mid-grey ground; a lamp (near white over most of itself, dark cap); a cream board (bright but
    under the light level); a brown box; a pale patch on a pale wall (no brighter than round it)."""
    v = np.full((100, 100), 0.5, np.float32)
    lamp = np.zeros((100, 100), bool)
    lamp[10:30, 10:25] = True
    v[10:30, 10:25] = 0.99
    v[10:13, 10:25] = 0.3                     # the cap
    board = np.zeros_like(lamp)
    board[40:55, 10:40] = True
    v[40:55, 10:40] = 0.9
    box = np.zeros_like(lamp)
    box[70:85, 10:25] = True
    v[70:85, 10:25] = 0.55
    v[55:100, 50:100] = 0.97                  # a pale wall in sun ...
    patch = np.zeros_like(lamp)
    patch[70:80, 70:80] = True                # ... and a patch of it named by the words
    v[70:80, 70:80] = 0.99
    return v, {"lamp": (lamp, (10, 10, 25, 30)), "board": (board, (10, 40, 40, 55)), "box": (box, (10, 70, 25, 85)),
               "patch": (patch, (70, 70, 80, 80))}


def test_a_light_glows_on_its_bright_pixels_and_named_pale_or_dull_parts_do_not():
    from vgac import finder_worker

    v, parts = _scene()
    g, rec = finder_worker.light_gain(v, parts["lamp"][1], parts["lamp"][0])
    assert rec["glows"] and g[20, 15] == 1.0 and g[11, 15] == 0.0   # the lit body glows, its dark cap does not
    for name in ("board", "box", "patch"):
        mask, box = parts[name]
        g, rec = finder_worker.light_gain(v, box, mask)
        assert not rec["glows"] and g.max() == 0.0, name


class _Part:
    """The atlas stand-in spread_lights needs: texel positions, and which texels are gutter."""

    def __init__(self, pos):
        self.pos = pos
        self.is_gut = np.zeros(len(pos), bool)


def _lamp_on_post():
    """Texels on a ball (a lamp, radius 5 cm) seen from +z only, a post below it of another colour, and a far plate of the
    lamp's colour (1 m away) so the model is 1 m across."""
    rng = np.random.default_rng(0)
    d = rng.normal(size=(6000, 3))
    ball = d / np.linalg.norm(d, axis=1, keepdims=True) * 0.05
    post = np.stack([np.zeros(800), np.linspace(-0.3, -0.05, 800), np.zeros(800)], 1) + rng.normal(scale=0.004, size=(800, 3))
    plate = np.stack([np.full(400, 1.0), rng.uniform(-0.05, 0.05, 400), rng.uniform(-0.05, 0.05, 400)], 1)
    pos = np.concatenate([ball, post, plate])
    base = np.concatenate([np.tile([0.9, 0.85, 0.6], (6000, 1)), np.tile([0.4, 0.2, 0.1], (800, 1)), np.tile([0.9, 0.85, 0.6], (400, 1))])
    front = np.zeros(len(pos), bool)
    front[:6000] = ball[:, 2] > 0
    return pos, base, front


def test_a_lights_glow_reaches_round_its_part_and_stops_at_another_colour():
    pos, base, front = _lamp_on_post()
    seen = front.copy()
    seen[6000:6400] = True                     # part of the post is seen (and dark): it keeps what the picture shows
    glow_n = np.zeros((len(pos), 3))
    glow_n[front] = (1.0, 0.9, 0.5)
    added = glow.spread_lights(_Part(pos), glow_n, front.copy(), seen, base)
    back = np.zeros(len(pos), bool)
    back[:6000] = pos[:6000, 2] < -0.01
    assert added[back].mean() > 0.9 and glow_n[back].max(axis=1).mean() > 0.8   # the far side of the lamp glows
    # the post and the far plate do not, past the speck fill's one step (SPREAD_CELL of the model) round the lamp
    far = np.zeros(len(pos), bool)
    far[6000:] = np.linalg.norm(pos[6000:], axis=1) > 0.05 + glow.SPREAD_CELL * 1.05
    assert not added[far].any() and glow_n[far].max() == 0.0
    assert not added[seen].any()


def test_no_seeds_no_spread():
    pos, base, front = _lamp_on_post()
    glow_n = np.zeros((len(pos), 3))
    added = glow.spread_lights(_Part(pos), glow_n, np.zeros(len(pos), bool), front, base)
    assert not added.any() and glow_n.max() == 0.0


def test_glow_fit_never_touches_the_base_colour_or_the_model(tmp_path, monkeypatch):
    """A vehicle's glow fit keeps the fitted views for the glow map and leaves the base colour file, the model and the
    version's registered files as they were."""
    import asyncio

    from vgac import srcproject

    glb, base = tmp_path / "m.glb", tmp_path / "base.png"
    glb.write_bytes(b"model")
    base.write_bytes(b"colour")
    seen = {}

    def fake_apply(glb_, base_, picture, turn, out_png, **kw):
        seen.update(kw)
        kw["keep"].update(views=[type("V", (), {"name": "source"})()], images=[np.zeros((2, 2, 3))], n_primary=1)
        return {"applied": False, "reason": "fitted for the glow map only", "base_color": Path(base_), "metrics": {"srcproject_seconds": 1.0}}

    monkeypatch.setattr(srcproject, "apply_files", fake_apply)
    monkeypatch.setattr(srcproject, "original_pictures", lambda sc, p: (None, None))
    registered, metrics = [], {}

    class SC:
        dir = tmp_path
        asset = type("A", (), {"category": "vehicle"})()

        def lineage_file(self, *a):
            return tmp_path / "pic.png"

        def stage_version(self, s):
            return None

        def register(self, *a):
            registered.append(a)

        def set_metrics(self, **k):
            metrics.update(k)

    keep = {}
    asyncio.run(srcproject.fit_for_glow(SC(), glb, {"base_color": base}, {}, keep))
    assert seen["glow_only"] is True and keep["views"] and not registered and keep["roles"] == {"picture": "picture"}
    assert "source" not in seen    # one picture only
    assert glb.read_bytes() == b"model" and base.read_bytes() == b"colour"
    assert metrics["glow_fit"]["fitted"] and metrics["glow_fit"]["views"] == ["source"]


def test_paint_glow_only_returns_before_any_compose(monkeypatch):
    """paint(glow_only=True) never composes, so it cannot make a base colour."""
    import inspect

    from vgac import srcproject

    src = inspect.getsource(srcproject.paint)
    i, j = src.index("if glow_only:"), src.index("c = compose(atlas, views, images, n_primary, tex, zone)")
    assert i < j and "return res" in src[i:j]


def test_the_finders_result_on_the_picture_is_read_through_the_fit():
    """early_gains reads the finder's result on the picture into each view fitted from it, at the picture points the
    aligned picture was read from (View.pic_uv); a view of another picture adds no glow; no matching view: None."""
    g = np.zeros((10, 10), np.float32)
    g[2, 7] = 1.0                                   # a lit pixel at x 7, y 2 of the picture
    view = type("V", (), {"name": "picture", "pic_uv": (np.full((3, 3), 0.75, np.float32), np.full((3, 3), 0.25, np.float32))})()
    other = type("V", (), {"name": "source", "pic_uv": (np.zeros((3, 3), np.float32), np.zeros((3, 3), np.float32))})()
    kept = {"views": [view, other], "images": [np.zeros((3, 3, 3)), np.zeros((3, 3, 3))], "roles": {"picture": "source"}}
    gains, lights, rec = glow.early_gains(kept, {"source": (g, g)}, {"method": "finder"})
    assert gains[0].min() == 1.0 and lights[0].min() == 1.0     # every aligned pixel read from (7.5, 2.5): the lit one
    assert gains[1].max() == 0.0                                 # "source" here is another picture (roles maps the names)
    assert glow.early_gains({"views": [other], "images": [np.zeros((3, 3, 3))]}, {"picture": (g, g)}, {}) is None


def test_glow_compose_without_colour_matching(monkeypatch):
    """A vehicle's glow: the blended views where they reach, black where they do not, never the base colour's compose
    (colour matching between the views); with nothing glowing, no finishing either."""
    from vgac import srcproject

    class A:
        T = 4
        idx = np.array([0, 5, 10])
        is_gut = np.zeros(3, bool)
        src = np.arange(3)
        cover_ext = np.zeros((4, 4), bool)

    A.cover_ext.reshape(-1)[A.idx] = True
    monkeypatch.setattr(srcproject, "project_view", lambda atlas, v: {"sel": np.array([0, 1]), "w": np.ones(2)})
    monkeypatch.setattr(srcproject, "blend", lambda atlas, projs, images, n, heads: (
        np.array([[1.0, 0.5, 0.2], [0.4, 0.4, 0.4], [0.9, 0.9, 0.9]]), np.array([1.0, 1.0, 0.0]), None))
    monkeypatch.setattr(srcproject, "compose", lambda *a, **k: (_ for _ in ()).throw(AssertionError("compose is for the base colour")))
    v = type("V", (), {"name": "picture"})()
    c = glow.glow_compose(A(), [v], [np.zeros((2, 2, 3))], 1)
    em = c["base_color"].reshape(-1, 3)
    assert np.allclose(em[0], (1.0, 0.5, 0.2)) and np.allclose(em[5], 0.4) and em[10].max() == 0.0


def test_vehicles_and_objects_skip_windows_and_neon_figures():
    src = (REPO / "backend/vgac/finder_worker.py").read_text(encoding="utf-8")
    assert 'if kind in ("window", "figure") and not windows:' in src


def test_glow_compose_finishes_a_glowing_map(monkeypatch):
    """With something glowing, the paint's own finishing (srcproject.finish, on black) makes the map."""
    from vgac import srcproject

    class A:
        T = 4
        idx = np.arange(30) % 16
        is_gut = np.zeros(30, bool)

    monkeypatch.setattr(srcproject, "project_view", lambda atlas, v: {})
    monkeypatch.setattr(srcproject, "blend", lambda *a: (np.ones((30, 3)), np.ones(30), None))
    seen = {}
    monkeypatch.setattr(srcproject, "finish", lambda atlas, base, paint, alpha: seen.setdefault("base", base) * 0 + 0.5)
    c = glow.glow_compose(A(), [type("V", (), {"name": "picture"})()], [np.zeros((2, 2, 3))], 1)
    assert seen["base"].max() == 0.0 and c["base_color"].max() == 0.5


def test_a_box_round_a_whole_object_is_not_a_sign():
    """On a vehicle or an object a named box over OBJECT_MAX_BOX_SHARE of the picture is the whole model, not a lit part."""
    from vgac import finder_worker

    assert finder_worker.OBJECT_MAX_BOX_SHARE < finder_worker.MAX_BOX_SHARE
    src = (REPO / "backend/vgac/finder_worker.py").read_text(encoding="utf-8")
    assert "whole = (MAX_BOX_SHARE if windows else OBJECT_MAX_BOX_SHARE) * W * H" in src


@pytest.mark.parametrize("category, carried", [("environment", False), ("vehicle", True), ("prop_rigid", True),
                                               ("prop_articulated", True)])
def test_a_lights_glow_is_carried_round_its_part_except_on_buildings(monkeypatch, category, carried):
    from vgac import srcproject

    class A:
        T = 4
        idx = np.arange(16)
        is_gut = np.zeros(16, bool)
        shared = 0.0
        cover_ext = np.ones((4, 4), bool)

    composed = {"projs": [], "alpha": np.ones(16), "base_color": np.ones((4, 4, 3))}
    monkeypatch.setattr(glow, "Atlas", lambda mesh, size: A())
    monkeypatch.setattr(srcproject, "compose", lambda *a, **k: composed)
    monkeypatch.setattr(glow, "glow_compose", lambda *a: composed)
    monkeypatch.setattr(srcproject, "blend", lambda *a: (np.ones((16, 3)), np.ones(16), None))
    calls = []
    monkeypatch.setattr(glow, "spread_lights", lambda atlas, g, seeds, seen, base: calls.append(int(seeds.sum())) or np.zeros(16, bool))
    kept = {"views": [type("V", (), {"name": "picture"})()], "images": [np.ones((4, 4, 3))], "n_primary": 1, "category": category}
    em, rec = glow.emission_map({}, kept, 4, [np.ones((4, 4))], [np.ones((4, 4))], np.ones((4, 4, 3)))
    assert rec["made"] and em is not None                   # the map itself is made either way
    assert calls == ([16] if carried else [])
