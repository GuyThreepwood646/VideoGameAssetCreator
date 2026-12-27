"""Prop sheets (P2.6): one 3x3 grid prompt -> one 3D run -> up to 9 upright, bottom-centred prop GLBs.

Ported from AssetFurnace (image-to-3dlab), https://github.com/Bingeljell/image-to-3dlab, Apache-2.0;
changed for VGAC.
Source file: viewer/props_api.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import Settings
from .tools import run_blender

PROP_SHEET_PROMPT = (
    "A 3x3 grid of nine separate objects, same art style, clear gaps between them, "
    "each object whole and centred in its cell, plain flat light grey background, "
    "soft even studio lighting, no text, no borders."
)


def build_sheet_prompt(description: str) -> str:
    """Append the 3x3 prop-sheet framing prompt to a user description."""
    text = (description or "").strip()
    if not text:
        return PROP_SHEET_PROMPT
    if not text.endswith((".", "!", "?")):
        text += "."
    return f"{text} {PROP_SHEET_PROMPT}"


def split_sheet(settings: Settings, source_glb: Path | str, out_dir: Path | str, *,
                names: list[str] | None = None, turns: dict[str, float] | None = None,
                straighten: bool = True) -> dict[str, Any]:
    """Run headless Blender `split_props.py` on a multi-prop GLB and return the parsed `props.json` with GLB paths."""
    src = Path(source_glb)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # A new split replaces the last one: props from an earlier run with other names would otherwise stay behind.
    for old in [*out.glob("*.glb"), out / "props.json"]:
        if old.is_file():
            old.unlink()
    args: list[Any] = [src, out]
    if names:
        args += ["--names", *names]
    for k, deg in (turns or {}).items():
        args += ["--turn", f"{k}={deg}"]
    if not straighten:
        args.append("--no-straighten")
    run_blender(settings, "split_props.py", args, out / "split_props.log")
    manifest = json.loads((out / "props.json").read_text(encoding="utf-8"))
    for entry in manifest.get("props") or []:
        entry["glb"] = str(out / f"{entry['name']}.glb")
    manifest["output_dir"] = str(out)
    return manifest
