"""vgac/unshaded.py and the picture paint's fit-versus-colour split (synthetic pictures and models, no card)."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from test_srcproject import SIZE, island_expected, model, picture, soft_base

from vgac import evenlight, face, reference, srcproject, unshaded

N = 256


def shaded(dark: float = 0.35) -> np.ndarray:
    """An RGBA square: one warm material, its left half in shade."""
    a = np.zeros((N, N, 4), np.uint8)
    a[40:216, 40:216] = (170, 120, 90, 255)
    a[40:216, 40:128, :3] = (np.array([170, 120, 90]) * (1 - dark)).astype(np.uint8)
    return a


def albedo_of(rgba: np.ndarray, colour=(170, 120, 90)) -> Image.Image:
    """What a Marigold copy of that picture shows: the same shape, evenly lit, on the sheet."""
    flat = rgba.copy()
    flat[..., :3] = np.where(rgba[..., 3:] > 0, np.array(colour, np.uint8), rgba[..., :3])
    pic = evenlight.over_grey(Image.fromarray(flat, "RGBA"))[0]
    return evenlight.contact_sheet([pic], evenlight.ONE_CELL)


def tones(lightness: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    return np.zeros((1, 2), np.float32), np.array([lightness])


def halves(rgb: np.ndarray) -> tuple[float, float]:
    return float(rgb[60:196, 60:110].mean()), float(rgb[60:196, 146:196].mean())


def gain(rgba: np.ndarray) -> np.ndarray:
    pic, mask = evenlight.over_grey(Image.fromarray(rgba, "RGBA"))
    return unshaded.gain_of(pic, mask, albedo_of(rgba))


def test_the_copy_lifts_the_shaded_half_and_leaves_the_background() -> None:
    rgba = shaded()
    out = unshaded.compose(rgba, gain(rgba), tones())
    left0, right0 = halves(rgba[..., :3])
    left, right = halves(out)
    assert right0 - left0 > 30 and abs(right - left) < 0.4 * (right0 - left0)
    assert np.array_equal(out[rgba[..., 3] == 0], rgba[..., :3][rgba[..., 3] == 0])


def test_no_pixel_is_lifted_past_the_lit_tone_of_the_step_1_picture() -> None:
    rgba = shaded()
    free = halves(unshaded.compose(rgba, gain(rgba), tones()))[0]
    held = halves(unshaded.compose(rgba, gain(rgba), tones(lightness=0.0)))[0]
    assert held < free - 15 and abs(held - halves(rgba[..., :3])[0]) < 4


def test_an_edge_pixel_of_an_opaque_picture_moves_by_the_subjects_share_only() -> None:
    rgba = shaded()
    rgba[rgba[..., 3] == 0, :3] = 230
    rgba[100:140, 39, :3] = 230          # an edge column that is all background colour ...
    rgba[100:140, 39, 3] = 20            # ... and nearly none of the subject
    moved = lambda **k: float(np.abs(unshaded.compose(rgba, gain(rgba), tones(), **k)[100:140, 39].astype(int) - 230).mean())
    assert moved(opaque=True) < 0.6 * moved(opaque=False)


class Sheets:
    """A stage context whose card draws the albedo copy the test gives it."""

    def __init__(self, tmp: Path, answer):
        self.dir, self.answer, self.models, self.metrics = tmp, answer, [], {}
        self.version = SimpleNamespace(id="0123456789ab")
        self.ctx = SimpleNamespace(check_cancelled=lambda: None, instance="b", clients={})
        self.category = {"unshaded_paint": True}

    def progress(self, *a, **k) -> None: ...

    def use_model(self, name: str) -> None:
        self.models.append(name)

    def set_metrics(self, **k) -> None:
        self.metrics.update(k)

    def lineage_file(self, key: str, stages) -> Path:
        return self.dir / "step1.png"


def run_copies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer, card: str | None = "b"):
    from vgac.stages import face_detail

    async def hold(sc, step, message="", first=None):
        # face_detail.hold_card: the card to draw on and its lease (None, None without a card); no lease here
        return (card, None) if card else (None, None)

    async def draw(sc, graph, sheet, tag, *a, **k):
        return answer()

    monkeypatch.setattr(face_detail, "hold_card", hold)
    monkeypatch.setattr(evenlight, "_card", draw)
    monkeypatch.setattr(unshaded, "skin_of", lambda im: None)
    path, step1 = tmp_path / "front.png", tmp_path / "step1.png"
    Image.fromarray(shaded(), "RGBA").save(path)
    Image.fromarray(shaded(0.0), "RGBA").save(step1)
    sc = Sheets(tmp_path, answer)
    made, record = asyncio.run(unshaded.copies(sc, {"front": path, "left": None}, step1, tmp_path / "out"))
    return path, made, record, sc


def test_the_set_is_written_beside_the_pictures_and_records_its_models(tmp_path, monkeypatch) -> None:
    path, made, record, sc = run_copies(tmp_path, monkeypatch, lambda: albedo_of(shaded()))
    assert record["used"] and list(made) == ["front"] and made["front"] != path
    with Image.open(made["front"]) as new, Image.open(path) as old:
        assert new.size == old.size and np.array_equal(np.asarray(new)[..., 3], np.asarray(old)[..., 3])
        assert halves(np.asarray(new)[..., :3])[0] > halves(np.asarray(old)[..., :3])[0] + 15
    assert "marigold_albedo" in sc.models


def test_a_sheet_that_does_not_line_up_gives_no_set(tmp_path, monkeypatch) -> None:
    wrong = np.zeros((N, N, 4), np.uint8)
    wrong[5:60, 5:250] = (10, 200, 10, 255)
    _, made, record, _ = run_copies(tmp_path, monkeypatch, lambda: albedo_of(wrong, (10, 200, 10)))
    assert made is None and record["why"] == "match" and "painted as drawn" in record["note"]


def test_no_card_gives_no_set(tmp_path, monkeypatch) -> None:
    _, made, record, _ = run_copies(tmp_path, monkeypatch, lambda: albedo_of(shaded()), card=None)
    assert made is None and record["why"] == "card"


def test_only_people_are_painted_from_copies() -> None:
    assert {c["id"] for c in reference.categories() if c.get("unshaded_paint")} == {"humanoid"}


def test_a_category_without_the_key_makes_no_copies(tmp_path, monkeypatch) -> None:
    async def never(*a, **k):
        raise AssertionError("no copies for this category")

    monkeypatch.setattr(unshaded, "copies", never)
    sc = Sheets(tmp_path, None)
    sc.category = {"unshaded_paint": False}
    assert asyncio.run(srcproject.colour_copies(sc, {}, {}, tmp_path)) is None and not sc.metrics


def lifted(rgb: np.ndarray) -> np.ndarray:
    """A copy's kind of change: lighter, the same picture."""
    return np.clip(rgb * 0.8 + 0.17, 0, 1)


def test_the_view_is_fitted_on_the_drawn_picture_and_takes_its_colour_from_the_copy() -> None:
    mesh, tex, drawn = model(), soft_base(), picture()
    plain = srcproject.paint(mesh, tex, drawn, mode="off", size=SIZE, picture_yaws=[0.0])
    other = srcproject.paint(mesh, tex, drawn, mode="off", size=SIZE, picture_yaws=[0.0], colours={"picture": np.concatenate([lifted(drawn[..., :3]), drawn[..., 3:]], axis=-1)})
    assert plain["applied"], plain["reason"]
    def fit(r):
        info = {k: v for k, v in r["metrics"]["srcproject_views"]["picture"].items() if k not in ("gates", "colour")}
        info["pose_search"] = {k: v for k, v in info["pose_search"].items() if k != "seconds"}
        return info

    assert other["applied"], other["reason"]
    assert fit(other) == fit(plain)
    assert other["metrics"]["srcproject_views"]["picture"]["colour"] == "unshaded copy"
    assert other["metrics"]["srcproject_painted_share"] == plain["metrics"]["srcproject_painted_share"]
    inside, expected = island_expected()
    to_copy = np.abs(other["base_color"] - lifted(expected))[inside].mean()
    assert to_copy < 0.06 and to_copy < 0.5 * np.abs(other["base_color"] - expected)[inside].mean()


def test_a_head_view_takes_the_copys_colour_with_its_own_crop_fit_and_ear_move(monkeypatch) -> None:
    seen = {}

    def crop(cutout, head, cam, size=1024, background=0.25):
        seen.update(head=head, cam=cam)
        return {"image": cutout[..., :3].copy()}

    monkeypatch.setattr(face, "painted_head", crop)
    v = srcproject.View("head", 1.0)
    ys, xs = np.mgrid[0:64, 0:64].astype(np.float32)
    v.head, v.cam = "the head", SimpleNamespace(size=64)
    v.align = {"sx": 1.0, "sy": 1.0, "tx": 4.0, "ty": 0.0, "centre": (32.0, 32.0)}
    v.ear_maps = (xs, ys - 2.0)
    copy = np.zeros((64, 64, 3))
    copy[20:30, 20:30] = 1.0
    srcproject.recolour(v, copy, np.ones((64, 64)))
    want = np.roll(np.roll(copy, 4, axis=1), 2, axis=0)
    assert seen == {"head": "the head", "cam": v.cam}
    assert np.abs(v.pic_aligned - want)[8:56, 8:56].mean() < 0.01


def test_every_view_names_the_picture_it_takes_its_colour_from() -> None:
    front_head = srcproject.View("head", 1.0)
    front_head.drawn = "source"
    named = [front_head] + [srcproject.View(n, 1.0) for n in ("head_quarter", "head_quarter2", "picture", "back")]
    assert [srcproject.picture_name(v) for v in named] == ["source", "quarter", "quarter2", "picture", "back"]
