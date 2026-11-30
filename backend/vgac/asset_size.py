""""How big is it?": the answer kept on the asset (db.Asset.size) and the app's own reading when there is none.

A size is {size_m, axis} along one of reference.SIZE_AXES, or, for a category built on the grid, {grid_footprint,
grid_height} as step 4 offers them. Nothing is stored until the person answers: without an answer step 4 reads the
description as it does for any asset (stages/prep.py resolve_size).
"""

from __future__ import annotations

from typing import Any

from . import reference

# Step 4's settings that say how big the model is; an answer on the asset replaces what an earlier version carried.
SIZE_KEYS = ("size_m", "height_m", "size_axis", "size_word")
GRID_KEYS = ("grid_footprint", "grid_height")


def on_grid(category_id: str) -> bool:
    return category_id in reference.GRID_CATEGORIES


def sized(category_id: str) -> bool:
    return category_id in reference.SIZE_CATEGORIES or on_grid(category_id)


def clean(category_id: str, value: Any) -> dict[str, Any] | None:
    """The answer checked for this kind of asset; None when nothing is answered. ValueError with a plain sentence."""
    if not value or not sized(category_id):
        return None
    if not isinstance(value, dict):
        raise ValueError("The size must be a number in metres.")
    if on_grid(category_id):
        picked = {k: value[k] for k in GRID_KEYS if value.get(k) not in (None, "", "auto")}
        checked = reference.validate_params("prep", picked, category_id)
        return {k: v for k, v in checked.items() if k in GRID_KEYS} or None
    size = value.get("size_m")
    if size in (None, ""):
        return None
    checked = reference.validate_params("prep", {"size_m": size}, category_id)
    axis = value.get("axis") if value.get("axis") in reference.SIZE_AXES else reference.size_spec(category_id)["axis"]
    return {"size_m": checked["size_m"], "axis": axis}


def from_request(category_id: str, params: dict[str, Any] | None, held: dict[str, Any] | None) -> dict[str, Any] | None:
    """The answer a step 4 request gives by setting a size itself (its knob, or a Fix), or None when it sets none."""
    params = params or {}
    if on_grid(category_id):
        if not any(k in params for k in GRID_KEYS):
            return None
        return clean(category_id, {**(held or {}), **{k: params[k] for k in GRID_KEYS if k in params}}) or {}
    size = params.get("size_m") or params.get("height_m")
    if not size:
        return None
    axis = params.get("size_axis") or ("height" if not params.get("size_m") else None)
    return clean(category_id, {"size_m": size, "axis": axis})


def reading(category_id: str, description: str | None) -> dict[str, Any]:
    """What the app takes the size to be from the description alone, and where it got it, in plain words:
    {size_m, axis, word, source: description | object | category, because}."""
    from .stages.prep import resolve_size

    found = resolve_size(category_id, {}, description)
    source = found["size_source"]
    if source == "description":
        written = reference.parse_size(description, reference.size_spec(category_id)["default"])
        because = f'read from "{written["text"].strip()}" in your description'
    elif source == "object":
        named = reference.object_size(category_id, description)
        because = f'the usual size of a {named["label"].replace("_", " ")}'
    else:
        because = "the usual size for this kind of asset: no size is written in the description"
    return {"size_m": found["size_m"], "axis": found["size_axis"], "word": found["size_word"], "source": source, "because": because}
