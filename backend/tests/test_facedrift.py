"""The face after the finished-model even-light pass (vgac/facedrift.py), on synthetic head pictures: a softened or a
recoloured face is flagged, an unchanged or only brightened one passes, and no measure gives no check."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from vgac import facedrift

S = 256
Y, X = np.mgrid[0:S, 0:S] + 0.5
REGION = np.hypot(X - S / 2, (Y - S / 2) / 1.2) < 90


def face_picture(seed: int = 3) -> np.ndarray:
    """A skin-coloured face with sharp dark features (eyes, brows, mouth) and a little fine texture."""
    rng = np.random.default_rng(seed)
    img = np.empty((S, S, 3))
    img[:] = (0.78, 0.60, 0.48)
    img += rng.normal(0, 0.01, img.shape)
    for ex in (100, 156):
        img[np.hypot(X - ex, Y - 112) < 7] = (0.10, 0.07, 0.06)
        img[(np.abs(X - ex) < 16) & (np.abs(Y - 92) < 2.5)] = (0.15, 0.10, 0.08)
    img[(np.abs(X - 128) < 20) & (np.abs(Y - 170) < 2.5)] = (0.45, 0.20, 0.18)
    return np.clip(img, 0, 1)


def test_an_unchanged_face_passes() -> None:
    a = face_picture()
    rec = facedrift.compare(a, a.copy(), REGION)
    assert rec["sharp_ratio"] == pytest.approx(1.0, abs=0.01) and rec["shift"] < 0.5 and rec["match"] > 0.95
    assert facedrift.verdict(rec) is None
    assert facedrift.check(rec)[0]["passed"] is True


def test_a_softened_face_is_flagged() -> None:
    a = face_picture()
    soft = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 3.0).astype(np.float64)
    rec = facedrift.compare(a, soft, REGION)
    assert facedrift.verdict(rec) == "softer"
    c = facedrift.check(rec)[0]
    assert c["passed"] is False and c["name"] == facedrift.CHECK


def test_a_recoloured_face_is_flagged() -> None:
    a = face_picture()
    lab = cv2.cvtColor(a.astype(np.float32), cv2.COLOR_RGB2LAB)
    lab[..., 1] += 10
    lab[..., 2] += 12
    tint = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float64)
    rec = facedrift.compare(a, tint, REGION)
    assert rec["sharp_ratio"] > 0.9 and facedrift.verdict(rec) == "recoloured"


def test_a_lighter_face_of_the_same_colour_is_not_a_recolour() -> None:
    a = face_picture()
    lab = cv2.cvtColor(a.astype(np.float32), cv2.COLOR_RGB2LAB)
    lab[..., 0] += 6  # the light evened out: lightness only
    lighter = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float64)
    rec = facedrift.compare(a, lighter, REGION)
    assert facedrift.verdict(rec) is None


def test_no_measure_gives_no_check() -> None:
    assert facedrift.check(None) == []
    assert facedrift.check({"sharp_ratio": None}) == []
    assert facedrift.verdict(None) is None


def test_the_clean_up_reads_the_face_after_the_pass_and_judge_reports_it() -> None:
    from pathlib import Path

    src = (Path(facedrift.__file__).parent / "stages" / "prep.py").read_text(encoding="utf8")
    run, read = src.index("evenfinish.run(sc, out, final, "), src.index("facedrift.measure")
    assert run < read < src.index("colour_faces(sc, out, final, rec"), "the face is read right after the pass, before later colour work"
    assert 'facedrift.check(m.get("face_after_light"))' in src
