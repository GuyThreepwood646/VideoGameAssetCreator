"""Baking the clean-up step's maps from the kept decoded 3D build.

A category with the `bake_from_decoded` key keeps, in each new 3D version it builds with TRELLIS.2 or Pixal3D, the
decoded mesh and colour voxels (the `decoded` file). When the clean-up step then changes the surface, it bakes every map
once, from those, onto its final mesh on a graphics card, makes the 3D step's own colour moves again on the new base
colour, and writes the maps into its model. Without the file, or where the bake cannot stand in for the 3D step's maps,
the maps are baked again from the 3D step's model in Blender (blender/rebake.py), as for every other category.

UNTESTED ON A CARD: the nodes this module's graphs use have not run in ComfyUI. No category sets the key, so nothing
here runs until one does.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import colourmatch, guidance, imaging, library, normalfix, redo, steptime
from .comfy import ComfyClient, ComfyError
from .graphs import decodedbake as graphs

CATEGORY_KEY = "bake_from_decoded"
KEY = "decoded"
FILE = "decoded.npz"
SOURCE_DECODED = "decoded"
SOURCE_MAPS = "3d_step_maps"


async def fetch(sc: Any, entry: dict[str, Any], dest: Path) -> int:
    """The kept build's file, downloaded from the engine that made it, and the engine's own copy removed. -> its size."""
    items = ComfyClient.files_of(entry, graphs.OUTPUT_KEY)
    if not items:
        raise ComfyError("The graphics engine did not hand back the kept 3D build. Update the app's nodes in Settings, restart the engine and build again.")
    client = sc.client()
    await client.download_output(items[0], dest)
    if client.output_dir is not None:
        (client.output_dir / (items[0].get("subfolder") or "") / items[0]["filename"]).unlink(missing_ok=True)
    return dest.stat().st_size


def register(sc: Any) -> None:
    """Add the kept build to the 3D version's files; a model joined from two builds keeps none."""
    path = sc.dir / FILE
    if (sc.version.metrics or {}).get("head_build", {}).get("used"):
        path.unlink(missing_ok=True)
    elif path.is_file():
        sc.register(KEY, path)


def route(category: Any, mesh_v: Any, symmetric: bool, paint_first: bool, settings: Any = None) -> tuple[Path | None, str | None]:
    """(the kept build to bake from, None), or (None, why the 3D step's maps are baked instead). (None, None) for a
    category without the key: nothing is recorded."""
    if not category.get(CATEGORY_KEY):
        return None, None
    path = library.version_file(mesh_v, KEY, settings) if mesh_v is not None else None
    if path is None:
        return None, "no_kept_build"
    if paint_first:
        return None, "no_kept_build"
    if symmetric:
        return None, "mirrored"
    metrics = mesh_v.metrics or {}
    if (metrics.get("head_build") or {}).get("used"):
        return None, "joined_head"
    if not colourmatch.replayable(metrics.get("lightness_match")):
        return None, "roof_colour"
    return path, None


def record(source: str, reason: str | None = None) -> dict[str, Any]:
    return {"bake_source": source, "bake_source_reason": reason,
            "bake_source_note": guidance.BAKE_SOURCE_NOTES.get(reason) if reason else None}


def _replay_colour(base_png: Path, rec: dict[str, Any] | None) -> None:
    if not rec or not rec.get("applied"):
        return
    with Image.open(base_png) as im:
        rgb = np.asarray(im.convert("RGB"), np.float32) / 255.0
    out = colourmatch.replay(rgb, rec)
    Image.fromarray((np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)).save(base_png)


async def _card(sc: Any) -> tuple[str, Any]:
    """The card for the bake: a free one lent by the queue, else the 3D step's own."""
    ask = getattr(sc.ctx, "borrow", None)
    if ask is not None:
        lease, _ = await ask(kind="mesh", step="texture bake")
        if lease is not None:
            return lease.instance, lease
    return sc.settings.stage_instances["mesh"], None


async def blender_prep(sc: Any, args: list[Any], mesh_v: Any, symmetric: bool, paint_first: bool, glb: Path, tex: int,
                       keep_normal: bool) -> dict[str, Any]:
    """The clean-up step's Blender prep, with the maps baked from the kept build where the route allows it. Without the
    category key this is prep.py run once with `args`. -> prep.py's report."""
    from .jobs import JobCancelled

    decoded, why_not = route(sc.category, mesh_v, symmetric, paint_first, sc.settings)

    async def run(extra: list[str]) -> dict[str, Any]:
        with steptime.part(sc, "blender_prep"):   # waits for the host's Blender; a re-bake there is inside it
            await sc.blender("prep.py", [*args, *extra], log_name="prep.log")
        return json.loads((sc.dir / "prep_report.json").read_text())

    report = await run(["--rebake-source", "decoded"] if decoded else [])
    if report.get("bake_target"):
        try:
            with steptime.part(sc, "decoded_bake"):
                report = await bake(sc, report, mesh_v, decoded, glb, tex, keep_normal)
        except (JobCancelled, asyncio.CancelledError):
            raise
        except Exception as e:  # noqa: BLE001  (no card or no node: the 3D step's maps are baked in Blender instead)
            sc.set_metrics(**record(SOURCE_MAPS, "bake_failed"), bake_source_error=str(e)[:300])
            return await run([])
        sc.set_metrics(**record(SOURCE_DECODED))
    elif why_not and report.get("rebaked"):
        sc.set_metrics(**record(SOURCE_MAPS, why_not))
    return report


async def bake(sc: Any, report: dict[str, Any], mesh_v: Any, decoded: Path, glb: Path, tex: int, keep_normal: bool) -> dict[str, Any]:
    """Bake the final mesh Blender wrote (report["bake_target"]) from the kept build, and write the maps beside `glb`
    and into it. -> the report as a re-bake in Blender would have left it."""
    from .stages.mesh import finish_maps

    t0 = time.monotonic()
    target = Path(report["bake_target"])
    used = redo.used(mesh_v)
    graph = graphs.bake_graph(str(Path(decoded).resolve()), str(target.resolve()), sc.prefix("decoded_bake"), tex,
                              remesh=bool(used.get("remesh", True)), normal=keep_normal, options=graphs.source_options(used))
    instance, lease = await _card(sc)
    try:
        entry = await sc.comfy(graph, instance=instance, message="Baking the textures from the 3D build", base=0.4, span=0.25)
        maps: dict[str, Path] = {}
        for node, key in graphs.IMAGE_NODES.items():
            if node in graph:
                maps[key] = Path(await sc.download_image(entry, node, sc.dir / f"{key}.png", instance))
    finally:
        if lease is not None:
            await lease.end()

    def finish() -> None:
        if "normal" in maps:
            normalfix.flip_green_png(maps["normal"])  # the same turn the 3D step gives its own normal bake
        finish_maps(glb, maps, tex)
        _replay_colour(maps["base_color"], (mesh_v.metrics or {}).get("lightness_match"))
        imaging.glb_replace_images(glb, base_color=maps["base_color"], metallic=maps.get("metallic"),
                                   roughness=maps.get("roughness"), normal=maps.get("normal"), occlusion=maps.get("ao"))

    await asyncio.to_thread(finish)
    target.unlink(missing_ok=True)
    return {**report, "rebaked": True, "rebake_maps": {k: str(p) for k, p in maps.items()}, "rebake_unreached": None,
            "rebake_seconds": round(time.monotonic() - t0, 2), "rebake_seconds_blender": 0.0}
