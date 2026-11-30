"""vgac/cheekfill.py on synthetic models (no Blender, no card): the cheek surface no picture painted is filled from the
painted skin around it, only from MIN_GAP up, never on hair, never where the face pass painted, and not at all on a
face that does not show."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
from PIL import Image

from vgac import cheekfill, face, imaging, lipmarks, srcproject
from vgac.stages import prep

from tests.test_srcproject import T, model

SKIN = np.array([0.75, 0.55, 0.45])
BUILT = np.array([0.45, 0.30, 0.25])  # what the 3D step left where nothing painted
HAIR = np.array([0.12, 0.08, 0.05])


def layout(unpainted_from: float = 0.2, hair: bool = False, head_fit: bool = True, built=BUILT):  # noqa: ANN001, ANN201
    """A front quad whose cheeks are all of it: painted skin left of x = unpainted_from, nothing painted right of it,
    and, with hair, a stripe along the top marked as hair. -> (atlas, tex, composed, at) where at holds the texel sets."""
    atlas = srcproject.Atlas(model(), T)
    x, y = atlas.pos[:, 0], atlas.pos[:, 1]
    keep = (y > 0.3) if hair else np.zeros(x.shape, dtype=bool)
    gap = x > unpainted_from
    alpha = np.where(gap, 0.0, 1.0)
    paint = np.where(gap[:, None], 0.0, SKIN)
    now = np.where(gap[:, None], built, SKIN)
    tex = np.full((T, T, 3), 0.4)
    tex.reshape(-1, 3)[atlas.idx] = BUILT
    base = tex.copy()
    base.reshape(-1, 3)[atlas.idx] = now
    inside = (np.abs(x) < 0.4) & (np.abs(y) < 0.4)
    zone = {"face": np.ones(x.shape), "keep": keep, "oval": inside.astype(np.float64), "cheek": inside.astype(np.float64),
            "fill": np.zeros(x.shape), "head_painted": np.full(x.shape, head_fit) & ~gap}
    composed = {"zone": zone, "paint": paint, "alpha": alpha, "base_color": base}
    return atlas, tex, composed, SimpleNamespace(gap=gap & inside & ~keep & ~atlas.is_gut, keep=keep & ~atlas.is_gut,
                                                 other=~(gap & inside & ~keep) & ~atlas.is_gut)


def test_a_small_gap_is_left_alone() -> None:
    atlas, tex, composed, _ = layout(unpainted_from=0.38)  # about 3 percent of the cheek
    got = cheekfill.measure(atlas, tex, composed)
    assert 0.0 < got["gap_share"] < cheekfill.MIN_GAP
    assert got["delta"] is None and got["reason"] == "small_gap"


def test_a_gap_of_the_cheeks_own_colour_is_left_alone() -> None:
    atlas, tex, composed, _ = layout(built=SKIN * 0.98)
    got = cheekfill.measure(atlas, tex, composed)
    assert got["gap_share"] >= cheekfill.MIN_GAP and got["gap_apart"] < cheekfill.LOOKS_APART
    assert got["delta"] is None and got["reason"] == "looks_the_same"


def test_a_gap_is_filled_from_the_painted_skin_and_nothing_else_changes() -> None:
    atlas, tex, composed, at = layout(hair=True)
    got = cheekfill.measure(atlas, tex, composed)
    assert got["gap_share"] >= cheekfill.MIN_GAP and got["reason"] is None
    flat = got["delta"].reshape(-1, 3)[atlas.idx]
    new = composed["base_color"].reshape(-1, 3)[atlas.idx] + flat
    near_edge = at.gap & (atlas.pos[:, 0] < 0.23)
    assert np.abs(new[near_edge] - SKIN).max() < 0.02
    assert np.abs(flat[at.other]).max() == 0.0
    assert at.keep.any() and np.abs(flat[at.keep]).max() == 0.0


def test_hair_coloured_surface_the_hair_finder_left_unmarked_is_not_filled() -> None:
    atlas, tex, composed, at = layout()
    hair_here = at.gap & (atlas.pos[:, 1] > 0.1)
    tex.reshape(-1, 3)[atlas.idx[hair_here]] = HAIR
    composed["zone"]["colours"] = tuple(face.to_lab(c[None, None])[0, 0] for c in (HAIR, SKIN))
    flat = cheekfill.measure(atlas, tex, composed)["delta"].reshape(-1, 3)[atlas.idx]
    assert np.abs(flat[hair_here]).max() == 0.0
    assert np.abs(flat[at.gap & ~hair_here]).max() > 0.1


def test_no_head_fit_or_no_landmarks_means_no_fill() -> None:
    atlas, tex, composed, _ = layout(head_fit=False)
    assert cheekfill.measure(atlas, tex, composed)["reason"] == "no_head_fit"
    del composed["zone"]["cheek"]
    assert cheekfill.measure(atlas, tex, composed)["reason"] == "no_face_landmarks"
    assert cheekfill.measure(atlas, tex, {**composed, "zone": None})["delta"] is None


def test_zone_needs_landmarks_round_the_nose(monkeypatch) -> None:  # noqa: ANN001
    S = 100
    view = {"image": np.full((S, S, 3), 0.6), "mask": np.ones((S, S), dtype=bool)}
    info = {"region": np.ones((S, S), dtype=bool), "nose": (50, 50), "box": (20, 20, 80, 80), "width_px": 60.0,
            "skin": face.to_lab(SKIN[None, None])[0, 0]}
    monkeypatch.setattr(lipmarks, "find", lambda img: None)
    assert cheekfill.zone(view, info) == {}
    square = [(20.0, 20.0), (80.0, 20.0), (80.0, 80.0), (20.0, 80.0)]
    monkeypatch.setattr(lipmarks, "find", lambda img: {"outline": square, "cheeks": [square]})
    got = cheekfill.zone(view, info)
    assert got["oval"][50, 50] > 0.99 and got["oval"][5, 5] == 0.0 and got["cheeks"][50, 50] == 1.0
    assert cheekfill.zone(view, {**info, "nose": (5, 5)}) == {}


def test_landmarks_give_the_face_outline_and_four_cheek_patches() -> None:
    lp = lipmarks.from_mesh_points(np.random.default_rng(0).uniform(0, 100, (478, 2)))
    assert len(lp["outline"]) == len(lipmarks.FACE_OUTLINE) and len(lp["cheeks"]) == 4


def _png(path, arr):  # noqa: ANN001, ANN202
    face.save_rgb(arr, path)
    return path


def test_apply_spares_what_the_face_pass_painted_and_writes_nothing_without_a_change(tmp_path) -> None:  # noqa: ANN001
    base = _png(tmp_path / "base.png", np.full((8, 8, 3), 0.4))
    delta = np.zeros((8, 8, 3), dtype=np.float32)
    delta[2:6, 2:6] = 0.2
    weight = np.zeros((8, 8), dtype=np.uint8)
    weight[2:6, 2:4] = 255
    Image.fromarray(weight).save(tmp_path / "w.png")
    n = cheekfill.apply(base, delta, tmp_path / "w.png", tmp_path / "out.png")
    out = np.asarray(Image.open(tmp_path / "out.png").convert("RGB")).astype(int)
    assert n == 8 and (out[2:6, 2:4] == out[0, 0]).all() and (out[2:6, 4:6] > out[0, 0] + 40).all()
    assert cheekfill.apply(base, np.zeros_like(delta), None, tmp_path / "none.png") == 0
    assert not (tmp_path / "none.png").exists()
    big = _png(tmp_path / "big.png", np.full((16, 16, 3), 0.4))
    assert cheekfill.apply(big, delta, None, tmp_path / "big_out.png") == 64


class FakeContext:
    def __init__(self, tmp_path, category: str = "humanoid", prompt: str = "a knight") -> None:  # noqa: ANN001
        self.asset = SimpleNamespace(category=category, prompt=prompt)
        self.dir, self.metrics, self.files = tmp_path, {}, {}

    def set_metrics(self, **kw) -> None:  # noqa: ANN003
        self.metrics.update(kw)

    def register(self, key: str, path) -> None:  # noqa: ANN001
        self.files[key] = path


def _filled(tmp_path, monkeypatch, cheek, **ctx):  # noqa: ANN001, ANN003, ANN202
    monkeypatch.setattr(imaging, "glb_replace_images", lambda *a, **k: None)
    sc = FakeContext(tmp_path, **ctx)
    maps = {"base_color": _png(tmp_path / "base.png", np.full((8, 8, 3), 0.4))}
    got = asyncio.run(prep.fill_cheeks(sc, tmp_path / "m.glb", maps, cheek))
    return sc, maps, got


def test_the_step_fills_only_a_character_whose_face_shows(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    delta = np.full((8, 8, 3), 0.2, dtype=np.float32)
    cheek = {"gap_share": 0.24, "gap_apart": 20.0, "reason": None, "delta": delta}
    sc, maps, got = _filled(tmp_path, monkeypatch, cheek)
    assert got["base_color"] != maps["base_color"] and sc.files["base_color"] == got["base_color"]
    assert sc.metrics["cheek_fill"] == {"gap_share": 0.24, "gap_apart": 20.0, "texels": 64, "reason": None}
    for ctx, reason in (({"prompt": "a thief in a full face mask"}, "face_hidden"), ({"prompt": "a masked thief"}, "face_cover")):
        sc, maps, got = _filled(tmp_path, monkeypatch, cheek, **ctx)
        assert got == maps and not sc.files and sc.metrics["cheek_fill"]["reason"] == reason
    sc, maps, got = _filled(tmp_path, monkeypatch, {"gap_share": 0.01, "gap_apart": None, "reason": "small_gap", "delta": None})
    assert got == maps and not sc.files and sc.metrics["cheek_fill"]["texels"] == 0
    for kwargs, value in (({"category": "quadruped"}, cheek), ({}, None)):
        sc, maps, got = _filled(tmp_path, monkeypatch, value, **kwargs)
        assert got == maps and not sc.files and not sc.metrics


def test_the_fill_follows_the_layout_the_model_keeps() -> None:
    assert prep.cheek_on_layout({"first": 1}, {"again": 1}, True) == {"again": 1}
    assert prep.cheek_on_layout({"first": 1}, {"again": 1}, False) == {"first": 1}
    assert prep.cheek_on_layout({"first": 1}, None, True) is None


def test_painting_again_measures_the_new_layout_for_characters_only(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setattr(srcproject, "compose", lambda atlas, *a, **k: {"base_color": np.zeros((T, T, 3))})
    monkeypatch.setattr(cheekfill, "measure", lambda atlas, tex, c: {"new": True})
    for category, want in (("humanoid", {"new": True}), ("quadruped", None)):
        kept = {"views": [], "images": [], "n_primary": 0, "category": category, "cheek": {"old": True}}
        srcproject.repaint(model(), np.zeros((T, T, 3)), kept)
        assert kept.get("cheek") == want
