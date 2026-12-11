"""Stage registry and dispatcher.

Each stage module exposes async run(sc, params), refine(sc, instruction, view, mask_png, params) and
adjust(sc, params), and optionally judge(sc). execute() builds the StageContext for a job and calls the right
one. The tileable material category uses the material module for concept, mesh and export, and the prep and rig
modules record a skip.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import importlib
from pathlib import Path
from typing import Any

from ..db import Version, session_factory
from ..jobs import JobContext, parse_kind
from ..reference import STAGE_ORDER
from .. import heavywork, steptime
from .base import StageContext

STAGE_MODULES = {s: f"vgac.stages.{s}" for s in STAGE_ORDER}
MATERIAL_STAGES = ("concept", "mesh", "export")


def module_for(stage: str, is_material: bool = False):
    if stage not in STAGE_MODULES:
        raise ValueError(f"unknown stage {stage!r}")
    if is_material and stage in MATERIAL_STAGES:
        return importlib.import_module("vgac.stages.material")
    return importlib.import_module(STAGE_MODULES[stage])


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_MASK_B64 = 6_000_000  # a 2048 px RGBA PNG mask is well under this


def decode_mask(mask_b64: str) -> bytes:
    """Strict base64 decode of a PNG mask (optionally a data: URL). Raises ValueError for anything else."""
    if len(mask_b64) > MAX_MASK_B64:
        raise ValueError("mask_png is too large")
    data = mask_b64.split(",", 1)[1] if mask_b64.startswith("data:") else mask_b64
    try:
        raw = base64.b64decode(data, validate=True)
    except (ValueError, binascii.Error) as e:
        raise ValueError("mask_png is not valid base64") from e
    if not raw.startswith(PNG_SIGNATURE):
        raise ValueError("mask_png is not a PNG image")
    return raw


def _write_mask(sc: StageContext, mask_b64: str | None) -> Path | None:
    if not mask_b64:
        return None
    p = sc.dir / "mask.png"
    p.write_bytes(decode_mask(mask_b64))
    sc.register("mask", p)
    return p


async def execute(ctx: JobContext, kind: str, payload: dict[str, Any]) -> None:
    heavywork.bind(ctx)  # this job's heavy processor steps share one limit (heavywork.py) and report their wait to it
    stage, op, is_material = parse_kind(kind)
    if kind == "rig.pose_preview":
        # The Resting pose preview (WP-76, pose_preview.py): procanim and the hand close-ups on the host, one at a time.
        from .. import pose_preview

        await asyncio.to_thread(pose_preview.run_job, ctx, payload)
        return
    if stage == "suggest":
        # The suggested worn item (WP-69, item_suggest.py): Blender and the finder, one at a time on the host.
        from .. import item_suggest

        await asyncio.to_thread(item_suggest.run_job, ctx, payload)
        return
    if payload.get("task") == "style_from_image":
        # A review-engine job with no version (POST /api/projects/{pid}/style-from-image).
        from . import style

        await style.describe(ctx, payload)
        return
    mod = module_for(stage, is_material)
    with session_factory()() as db:
        version = db.get(Version, payload.get("version_id"))
        if version is None:
            raise ValueError(f"job {ctx.job_id}: version {payload.get('version_id')!r} not found")
        sc = StageContext(ctx, db, version)
        params = dict(payload.get("params") or {})
        if op == "unity":
            # "Export to Unity" on a finished version: no step runs, so the step's timings stay as they were.
            await mod.send_to_unity(sc)
            return
        steptime.begin(sc)
        if op == "run":
            await mod.run(sc, params)
        elif op == "refine":
            mask = _write_mask(sc, payload.get("mask_png"))
            if payload.get("views"):
                # Several views of a turnaround redrawn together (the API only accepts `views` for that step).
                await mod.refine(sc, payload.get("instruction") or "", payload.get("view"), mask, params, views=list(payload["views"]))
            else:
                await mod.refine(sc, payload.get("instruction") or "", payload.get("view"), mask, params)
        elif op == "adjust":
            await mod.adjust(sc, params)
        elif op == "paint":
            # Touch up save (WP-23): a new clean-up version with the painted picture (paintsave.py).
            if stage != "prep":
                raise ValueError(f"the {stage} step cannot be painted")
            from .. import paintsave

            await paintsave.paint(sc, params)
        elif op == "smooth":
            # Smooth the paint (WP-24): a new clean-up version with the painted picture smoothed inside its mask.
            if stage != "prep":
                raise ValueError(f"the {stage} step cannot be smoothed")
            from .. import paintsave

            await paintsave.smooth(sc, params)
        elif op == "shape":
            # Separate a fused arm (WP-26): a new clean-up version from the one the rig was made from (shape.py).
            if stage != "prep":
                raise ValueError(f"the {stage} step cannot be shaped")
            from .. import shape

            await shape.run(sc, params)
        elif op == "reshape":
            # The Touch up shape brushes: a new clean-up version with the edited shape (reshape.py).
            if stage != "prep":
                raise ValueError(f"the {stage} step cannot be reshaped")
            from .. import reshape

            await reshape.run(sc, params)
        elif op == "describe":
            # Touch up "Describe a change": a marked area redrawn by the picture editor and painted back (describe.py).
            if stage != "prep":
                raise ValueError(f"the {stage} step cannot take a described change to the model")
            from .. import describe

            await describe.run(sc, params)
        elif op == "upload":
            # The person's own picture, already written into the version folder by the API (uploads.py).
            upload = getattr(mod, "upload", None)
            if upload is None:
                raise ValueError(f"the {stage} step does not take your own picture")
            await upload(sc, params, payload.get("view"))
        elif op == "upscale":
            # "Upscale it": a bigger copy of a concept picture (stages/concept.upscale).
            fn = getattr(mod, "upscale", None)
            if fn is None:
                raise ValueError(f"the {stage} step cannot upscale")
            await fn(sc, params)
        elif op == "compose":
            # Feature photos: one concept picture combined from the person's own pictures (vgac/compose.py).
            from .. import compose

            await compose.run(sc, params)
        elif op == "judge":
            if (payload.get("mode") or "metrics") == "local":
                from . import judge as judge_mod

                await judge_mod.local(sc)
            else:
                judge = getattr(mod, "judge", None)
                if judge is not None:
                    await judge(sc)
        else:
            raise ValueError(f"unknown op {op!r}")
        if op in ("run", "refine", "adjust", "upload", "upscale", "compose"):   # the picture steps too (F20)
            steptime.finish(sc)   # WP-91: metrics.timing, parts and total
            sc.record_cards()     # PL-108: metrics.cards, the cards this run drew on
        sc.save()


async def judge_metrics(version_id: str, settings, clients: dict[str, Any] | None = None) -> None:
    """Recompute the measurable metrics for a version from its files (POST /versions/{id}/judge mode=metrics)."""
    from ..jobs import JobContext

    with session_factory()() as db:
        version = db.get(Version, version_id)
        if version is None:
            raise ValueError("version not found")
        from ..db import Asset

        asset = db.get(Asset, version.asset_id)
        mod = module_for(version.stage, asset.category == "material")
        ctx = JobContext(job_id="judge", instance="host", payload={}, settings=settings, clients=clients or {}, _progress_cb=lambda f, m: None)
        sc = StageContext(ctx, db, version)
        judge = getattr(mod, "judge", None)
        if judge is not None:
            await judge(sc)
        sc.save()
