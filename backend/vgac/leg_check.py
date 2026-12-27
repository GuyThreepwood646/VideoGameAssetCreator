"""Quadruped leg-separation pre-check (ported from AssetFurnace `leg_check.py`, Apache-2.0).

Ported from AssetFurnace (image-to-3dlab), https://github.com/Bingeljell/image-to-3dlab, Apache-2.0;
changed for VGAC.
Source file: image_to_3dlab/leg_check.py.

Checks whether a four-legged subject's legs stand apart in a cut-out picture before spending
GPU time on 3D generation. Where legs touch in the outline, 3D builders fuse them into a lump.
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

LEVELS = (0.03, 0.08, 0.15)  # heights above lowest pixel as shares of subject height
MIN_OPEN_SIDE = 0.12         # side view: minimum open height share under the body
MIN_FEET_GAP = 0.02          # front/back view: minimum width share gap between feet
MIN_PART = 0.015             # parts narrower than this width share are specks
ALPHA_CUT = 128


def _runs(row: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, row.astype(np.int8), 0]))
    return [(int(s), int(e)) for s, e in zip(edges[::2], edges[1::2]) if e - s >= min_len]


def _merged(runs: list[tuple[int, int]], min_gap: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in runs:
        if out and s - out[-1][1] < min_gap:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def measure(covered: np.ndarray) -> dict[str, Any]:
    """Measure leg parts and gaps near the floor and open space under the body."""
    ys, xs = np.nonzero(covered)
    if not len(ys):
        return {"subject": None, "parts": {}, "gaps": {}, "open_under_body": 0.0}
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    sub = covered[y0:y1 + 1, x0:x1 + 1]
    h, w = sub.shape
    min_len = max(2, round(MIN_PART * w))
    parts: dict[float, int] = {}
    gaps: dict[float, float] = {}
    for level in LEVELS:
        row = sub[h - 1 - int(level * h)]
        runs = _merged(_runs(row, min_len), min_len)
        parts[level] = len(runs)
        gaps[level] = round(max(((b[0] - a[1]) / w for a, b in pairwise(runs)), default=0.0), 3)
    floor = np.flatnonzero(sub[h - 1 - int(LEVELS[0] * h)])
    open_share = 0.0
    if len(floor):
        span = sub[:, floor.min():floor.max() + 1][::-1]
        hit = np.where(span.any(axis=0), span.argmax(axis=0), h)
        open_share = float(hit.max()) / h
    return {"subject": [int(w), int(h)], "parts": parts, "gaps": gaps, "open_under_body": round(open_share, 3)}


def problems(m: dict[str, Any], view: str) -> list[str]:
    """Return plain-language leg-separation issues for `view` ('side', 'front', or 'back'); empty if clean."""
    if m["subject"] is None:
        return ["no subject in the picture"]
    found: list[str] = []
    if view == "side":
        if m["open_under_body"] < MIN_OPEN_SIDE:
            found.append(
                f"only {m['open_under_body']:.0%} of the height is open under the body between front and hind legs "
                f"(at least {MIN_OPEN_SIDE:.0%} needed)"
            )
        if m["parts"][LEVELS[1]] < 2:
            found.append(f"the legs are one part {LEVELS[1]:.0%} above the feet, so the 3D builder may fuse them")
    else:
        if m["parts"][LEVELS[0]] < 2 or m["gaps"][LEVELS[0]] < MIN_FEET_GAP:
            found.append(
                f"the feet touch in the {view} view (gap {m['gaps'][LEVELS[0]]:.0%} of width, "
                f"at least {MIN_FEET_GAP:.0%} needed)"
            )
    return found


def check_cutout(path: Path | str, view: str = "front") -> tuple[dict[str, Any], list[str]]:
    """Measure an RGBA cut-out PNG and return `(metrics, problems)`."""
    with Image.open(path) as im:
        covered = np.asarray(im.convert("RGBA"))[:, :, 3] > ALPHA_CUT
    m = measure(covered)
    return m, problems(m, view)
