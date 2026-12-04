"""The colours of a hollow lid's inside (blender/hollow.py), painted into the texture.

The plan names two empty squares of the texture, for the inside and for the rim, and points on the object's own outer
walls. The inside is the walls' middle colour, darker, and the rim that colour as it is, with the walls' own spread of
lightness as grain. An object of wood in a look that draws surface detail gets boards (has_boards); anything else gets a
plain inside. Shine follows the walls, never glossier than SHINE_FLOOR; nothing inside is metal.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

INSIDE_SHADE = 0.72  # the inside against the walls' colour
RIM_SHADE = 0.95
METAL = 128  # a wall point at or over this metal value (0 to 255) gives no colour
GRAIN_MIN, GRAIN_MAX = 0.04, 0.09  # grain on boards, as a share of the colour
SHINE_FLOOR = 175  # roughness, 0 to 255: a glossier inside shows every facet of the ceiling
WOOD_WORDS = ("wood", "wooden", "plank", "planks", "timber", "oak", "pine", "crate", "barrel")
PLAIN_LOOKS = ("clay", "lowpoly_flat", "retro64")  # these draw broad single colours
LUMA = np.array([0.299, 0.587, 0.114])


def has_boards(look: str | None, words: str | None) -> bool:
    """True when the inside is drawn as boards: the asset is of wood by its own name or description, in a look that
    draws surface detail."""
    said = "".join(ch.lower() if ch.isalnum() else " " for ch in str(words or "")).split()
    return str(look or "") not in PLAIN_LOOKS and any(w in WOOD_WORDS for w in said)


def wall_colour(base: np.ndarray, samples: list[list[float]], metal: np.ndarray | None = None,
                rough: np.ndarray | None = None) -> dict[str, Any]:
    """base: (H, W, 3) 0 to 255; samples: texture points (u, v), v up; metal, rough: (h, w) 0 to 255. -> {colour (3,),
    vary (spread of the walls' lightness, 0 to 1), rough (0 to 255 or None)}. The colour is the middle of the walls'
    non-metal points in each channel, so bands and trim that cover less than half of them do not tint it."""
    uv = np.clip(np.asarray(samples, dtype=float), 0.0, 0.999999)

    def at(img):
        h, w = img.shape[:2]
        return img[((1.0 - uv[:, 1]) * h).astype(int).clip(0, h - 1), (uv[:, 0] * w).astype(int)]

    colours = at(base).astype(float)
    keep = np.ones(len(uv), dtype=bool)
    if metal is not None:
        keep = at(metal) < METAL
        if keep.sum() < len(uv) // 10:  # a metal box: its metal is its colour
            keep = np.ones(len(uv), dtype=bool)
    low, high = np.percentile(colours[keep] @ LUMA, (30, 70))
    return {"colour": np.median(colours[keep], axis=0), "vary": float((high - low) / 255.0),
            "rough": None if rough is None else float(np.median(at(rough)[keep]))}


def tile(side: int, colour: np.ndarray, vary: float, boards: bool, seed: int = 7) -> np.ndarray:
    """One square of the inside: (side, side, 3). The square repeats mirrored, so board gaps sit at a quarter and three
    quarters of its height (two boards per square, evenly spaced across the mirror)."""
    rng = np.random.default_rng(seed)
    at = (np.arange(side) + 0.5) / side
    grain = np.zeros((side, side))
    for _ in range(6):  # long soft streaks along the rows
        freq, phase = rng.uniform(4, 26), rng.uniform(0, 2 * np.pi)
        wobble = 1.5 * np.sin(2 * np.pi * rng.uniform(0.3, 1.2) * at[None, :] + phase)
        grain += np.sin(2 * np.pi * freq * at[:, None] + phase + wobble)
    grain /= max(np.abs(grain).max(), 1e-9)
    strength = float(np.clip(vary, GRAIN_MIN, GRAIN_MAX)) if boards else min(vary, GRAIN_MAX) * 0.3
    shade = 1.0 + grain * strength + rng.standard_normal((side, side)) * 0.008
    if boards:
        for line in (0.25, 0.75):
            shade[np.abs(at - line) < max(0.012, 0.8 / side), :] *= 0.68
    return np.clip(np.asarray(colour, dtype=float)[None, None, :] * shade[..., None], 0, 255)


def _put(img: np.ndarray, square: list[float], gutter: float, patch) -> None:
    """Write patch(side) over a texture square and its gutter, the gutter carrying the square's edge outward."""
    h, w = img.shape[:2]
    u0, v0, side = square
    x0, x1 = int(round(u0 * w)), int(round((u0 + side) * w))
    y0, y1 = int(round((1.0 - v0 - side) * h)), int(round((1.0 - v0) * h))
    x1, y1 = max(x1, x0 + 1), max(y1, y0 + 1)
    g = max(1, int(round(gutter * w)))
    core = patch(max(x1 - x0, y1 - y0))
    core = core[:y1 - y0, :x1 - x0]
    pad = ((g, g), (g, g)) + (((0, 0),) if core.ndim == 3 else ())
    full = np.pad(core, pad, mode="edge")
    ys, xs = max(y0 - g, 0), max(x0 - g, 0)
    ye, xe = min(y1 + g, h), min(x1 + g, w)
    img[ys:ye, xs:xe] = full[ys - (y0 - g):ye - (y0 - g), xs - (x0 - g):xe - (x0 - g)]


def paint(plan: dict[str, Any], maps: dict[str, Path | None], out_dir: Path, boards: bool = False,
          gutter: float = 4.0 / 2048.0) -> dict[str, Path]:
    """Paint the inside into copies of the maps. plan: blender/moving_parts.py's report["hollow"]; maps: base_color
    (needed), roughness, metallic, normal, ao. -> {key: the painted copy in out_dir, as inner_<key>.png}."""
    base_path = maps.get("base_color")
    if base_path is None:
        return {}
    loaded: dict[str, np.ndarray] = {}
    for key, p in maps.items():
        if p is not None:
            mode = "RGB" if key in ("base_color", "normal") else "L"
            loaded[key] = np.asarray(Image.open(p).convert(mode)).copy()
    walls = wall_colour(loaded["base_color"], plan["samples"], loaded.get("metallic"), loaded.get("roughness"))
    rough = 217.0 if walls["rough"] is None else float(np.clip(walls["rough"], SHINE_FLOOR, 250))
    spots = (("inner_square", INSIDE_SHADE, boards), ("rim_square", RIM_SHADE, False))
    if plan["rim_square"] == plan["inner_square"]:
        spots = spots[:1]
    for name, shade, planked in spots:
        square = plan[name]

        def flat(value, side):
            return np.full((side, side), value, dtype=np.uint8)

        for key, img in loaded.items():
            if key == "base_color":
                _put(img, square, gutter,
                     lambda side: tile(side, walls["colour"] * shade, walls["vary"], planked).round().astype(np.uint8))
            elif key == "normal":
                _put(img, square, gutter, lambda side: np.broadcast_to(np.array([128, 128, 255], dtype=np.uint8), (side, side, 3)).copy())
            else:
                value = {"roughness": int(round(rough)), "metallic": 0, "ao": 255}[key]
                _put(img, square, gutter, lambda side, value=value: flat(value, side))
    out: dict[str, Path] = {}
    for key, img in loaded.items():
        path = Path(out_dir) / f"inner_{key}.png"
        Image.fromarray(img).save(path)
        out[key] = path
    return out
