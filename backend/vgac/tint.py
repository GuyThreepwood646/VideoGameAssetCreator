"""Lighten or darken the finished colours of a model (the step 4 setting `tint`).

A gain on the finished colour maps only: the body's base colour, the separate hair colour map, and the same pictures
inside the model files. The pictures the model was made from, the glow, the surface detail, shine and metal and the
alpha channel are never touched. The colour before the gain is kept (`<key>_untinted`), so a changed tint is always
worked out from it and never stacks. With the setting empty or 0 nothing here runs.

metrics.tint: {percent, gain, from}, from "painted" when the colour started from the finished colour of this clean-up and
"carried" when only the tint was changed and the files were copied from the version before.
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import evenlight, hairlib, hairmat, imaging, library, redo

PARAM = "tint"
LIMIT = 50          # percent either way
STOP = 50           # percent per stop: +50 doubles the light in the colours, -50 halves it
MAPS = ("base_color", "hair_base_color")
KEPT = "_untinted"
DIR = "tint"
# Measures that describe the run that made the parent, not the copy.
_NOT_CARRIED = ("elapsed_seconds", "refit_of", "body_glb_hash", "tint")


def amount(params: dict[str, Any] | None) -> int:
    """The tint asked for, in percent: 0 when the setting is empty."""
    value = (params or {}).get(PARAM)
    return 0 if value in (None, "") else max(-LIMIT, min(LIMIT, int(round(float(value)))))


def applied(version: Any) -> int:
    """The tint already in a version's finished colours, in percent."""
    return amount({PARAM: ((getattr(version, "metrics", None) or {}).get("tint") or {}).get("percent")})


def gain(percent: int) -> float:
    return 2.0 ** (percent / STOP)


def lut(percent: int) -> np.ndarray:
    """256 sRGB values after the gain, which acts on linear light. Darkening is a plain gain. Lightening bends towards
    white (1 - (1 - x) ^ gain), which doubles the dark colours and clips nothing."""
    x = evenlight.to_linear(np.arange(256))
    g = gain(percent)
    return evenlight.to_srgb(x * g if g <= 1 else 1 - (1 - x) ** g)


def tint_file(source: Path | str, dest: Path | str, percent: int) -> Path:
    """The picture at `source` with the tint, written to `dest` as PNG; an alpha channel is kept as it is."""
    with Image.open(source) as im:
        alpha = "A" in im.getbands() or "transparency" in im.info
        a = np.asarray(im.convert("RGBA" if alpha else "RGB")).copy()
    a[..., :3] = lut(percent)[a[..., :3]]
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a, "RGBA" if alpha else "RGB").save(dest, "PNG")
    return dest


def _into_models(sc: Any, colours: dict[str, Path]) -> None:
    """The new colour pictures put inside the version's model files: the clean-up model, and the hair model and the
    body-with-hair model of a library hairstyle (the hair material is the one whose name ends in "Hair")."""
    for key in ("glb", "hair_glb", "with_hair_glb"):
        glb = sc.file(key)
        if glb is None:
            continue
        names = hairmat.glb_materials(glb) if key != "glb" else [""]
        for i, name in enumerate(names):
            picture = colours.get("hair_base_color" if str(name).endswith("Hair") else "base_color")
            if picture is not None:
                imaging.glb_replace_images(glb, base_color=picture, material=i)


def apply(sc: Any, percent: int, sources: dict[str, Path], origin: str) -> bool:
    """Tint the pictures in `sources` ({file key: the untinted picture}) and put them on this version: the colour files,
    the kept untinted copies and the model files. 0 puts the untinted pictures back. -> False when there is no colour."""
    if not sources:
        return False
    out = Path(sc.dir) / DIR
    colours: dict[str, Path] = {}
    for key, source in sources.items():
        dest = out / f"{key}.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if percent:
            kept = out / f"{key}{KEPT}.png"
            if Path(source).resolve() != kept.resolve():
                shutil.copy2(source, kept)
            colours[key] = tint_file(kept, dest, percent)
            sc.register(key + KEPT, kept)
        else:
            shutil.copy2(source, dest)
            colours[key] = dest
        sc.register(key, colours[key])
    _into_models(sc, colours)
    record = {"percent": percent, "gain": round(gain(percent), 4), "from": origin} if percent else None
    sc.set_metrics(tint=record)
    glb = sc.file("glb")
    if glb is not None and (sc.version.metrics or {}).get("body_glb_hash"):
        # the body file changed: a rig made on the other colours is not reused for it
        sc.set_metrics(body_glb_hash=hairlib.file_sha1(glb))
    return True


def finished(sc: Any, percent: int, keys: tuple[str, ...] = MAPS) -> bool:
    """Tint the colour this clean-up has just finished."""
    if not percent:
        return False
    return apply(sc, percent, {k: p for k in keys if (p := sc.file(k)) is not None}, "painted")


def only_change(parent: Any, params: dict[str, Any]) -> bool:
    """A Fine-tune on a clean-up that changes the tint and nothing else: the parent's files are copied and only the
    colours change, so no card is used and painted or reshaped work is kept."""
    if parent is None or getattr(parent, "stage", None) != "prep" or PARAM not in (params or {}):
        return False
    files = getattr(parent, "files", None) or {}
    if not files.get("base_color") or not files.get("glb"):
        return False
    ran = redo.used(parent)
    if any(k != PARAM and not redo._same(ran.get(k), v) for k, v in params.items()):
        return False
    return amount(params) != applied(parent)


async def retint(sc: Any, parent: Any, params: dict[str, Any]) -> None:
    """The job of a tint-only Fine-tune: copy the parent's work, then tint from its untinted colour when it has one,
    else from its finished colour. Checks and measures are the parent's: they describe the colour as painted."""
    from . import paintsave

    percent = amount(params)
    redo.adopt(sc, parent)
    had = applied(parent)
    sources: dict[str, Path] = {}
    for key in MAPS:
        kept = library.version_file(parent, key + KEPT, sc.settings) if had else None
        source = kept or library.version_file(parent, key, sc.settings)
        if source is not None:
            sources[key] = Path(source)

    def work() -> None:
        paintsave._copy_parent_files(sc, parent, keep_tint=True)
        sc.set_metrics(**{k: v for k, v in (parent.metrics or {}).items() if k not in _NOT_CARRIED})
        if (parent.metrics or {}).get("body_glb_hash"):
            sc.set_metrics(body_glb_hash=parent.metrics["body_glb_hash"])
        sc.set_params(**{PARAM: percent})
        apply(sc, percent, sources, "carried")

    sc.progress(0.2, "Changing the colours")
    await asyncio.to_thread(work)
