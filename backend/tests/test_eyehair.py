"""Hair growing from the skin by the eyes (vgac/eyehair.py), on synthetic head pictures: a raised lock beside an eye
counts only when skin colour cuts it from the scalp hair; a joined lock, flat brows and a head with no lock read 0."""
from __future__ import annotations

import numpy as np

from vgac import eyehair, face, srcproject

S = 256
SKIN = np.array([0.80, 0.62, 0.50])
HAIR = np.array([0.08, 0.06, 0.05])
EYES = [(95.0, 120.0), (161.0, 120.0)]


def head(lock: bool = True, cut: bool = False, brows: bool = True) -> tuple[dict, dict, face.Camera]:
    """A head picture: dark hair on top, skin below, dark eyes and brows painted flat on the face; with lock, a strip of hair
    1 cm in front of the face beside the left-hand eye, hanging from the hair; with cut, skin colour painted across the
    strip just under the hair, so the strip is cut from the scalp in colour (the planted case)."""
    Y, X = np.mgrid[0:S, 0:S] + 0.5
    inside = np.hypot(X - S / 2, (Y - S / 2) / 1.3) < 100
    z = np.where(inside, 0.0, np.inf)
    img = np.where(inside[..., None], SKIN, 0.25)
    img = np.where((inside & (Y <= 70))[..., None], HAIR, img)
    for ex, ey in EYES:
        img = np.where((np.hypot(X - ex, Y - ey) < 9)[..., None], HAIR, img)
        if brows:
            img = np.where(((np.abs(X - ex) < 18) & (np.abs(Y - (ey - 22)) < 3))[..., None], HAIR, img)
    if lock:
        strip = inside & (np.abs(X - 66) < 7) & (Y > 60) & (Y < 140)
        z = np.where(strip, -0.01, z)
        img = np.where(strip[..., None], HAIR, img)
        if cut:
            img = np.where((strip & (Y > 70) & (Y < 84))[..., None], SKIN, img)
    view = {"image": img, "mask": np.isfinite(z), "raster": {"z": z}}
    info = {"skin": list(face.to_lab(SKIN[None, None])[0, 0]), "nose": (S // 2, S // 2 + 20)}
    return view, info, face.Camera(target=np.zeros(3), yaw_deg=0.0, scale=0.25, size=S)


def value(**kw) -> float:
    view, info, cam = head(**kw)
    hair_lab = face.to_lab(HAIR[None, None])[0, 0]
    return eyehair.lone_hair(view, info, hair_lab, EYES, srcproject.proud_of_face(view, cam))["value"]


def test_a_lock_cut_from_the_hair_by_skin_colour_is_counted() -> None:
    assert value(cut=True) > eyehair.LIMIT


def test_a_lock_joined_to_the_hair_is_not() -> None:
    assert value(cut=False) == 0.0


def test_flat_brows_and_eyes_are_not_hair_growing_from_the_skin() -> None:
    assert value(lock=False) == 0.0


def test_the_check_warns_over_the_limit_and_is_not_made_without_a_measure() -> None:
    assert eyehair.check(None) == []
    assert eyehair.check({"value": None}) == []
    bad = eyehair.check({"value": 0.061, "pieces": 1})
    assert len(bad) == 1 and bad[0]["id"] == eyehair.CHECK and not bad[0]["ok"]
    good = eyehair.check({"value": 0.0, "pieces": 0})
    assert good[0]["ok"]
