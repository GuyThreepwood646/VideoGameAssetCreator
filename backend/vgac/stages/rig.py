"""Stage 5, rig (SkinToken on instance B, then Blender on the host).

Template: category rig_engine skintoken_mixamo -> "Mixamo", skintoken -> "Keep model names", none -> skip with
metrics.rigid = true (the prep GLB passes through as files.glb). SkinToken asserting on an empty skinning
prediction is also "rigid, no rig", not an error. After rigging: rig_info (bones, weight coverage, rest and bend
renders at 35 and 90 degrees, skeleton overlay), hit boxes and the body shape for moving (hitboxes.py, plan
section 4.2), then procedural idle and walk clips (procanim) and a rendered strip of them.

An Adjust that changes only the hit-box knobs (hitboxes, hitbox_fit, hitbox_regions) re-fits the hit boxes on the
parent's rigged files instead of running SkinToken again (about 10 seconds). An Adjust that changes only the moves
(added_moves, removed_moves from "Add a move", and the moves knobs) makes only the moves again on the parent's
skeleton the same way (moves.py); both together do both.

Spring bones (vgac/springs.py, blender/springs.py; setting `springs`, humanoids, on by default) run after the moves:
parts that hang clear of the body get a chain of bones and the sway is baked into every clip of anim.glb. Turning the
setting on or off makes only the moves again. Check `springs`; files springs, springs_found, springs_report.

Hair from the library (docs/HAIR-LIBRARY-PLAN.md section 6; only when the clean-up version attached a hairstyle,
metrics.hair_library.attached): after the moves and before the spring bones, hair_bind keeps anim.glb as anim_body and
binds the VGAC_Hair object into anim.glb (blender/hairbind.py; metrics.hair_bind, check hair_bound); the spring bones
then give the hairstyle's hanging groups their chains. When a done rig of the asset was built on the same body
(body_glb_hash), template and weights per vertex, it is the donor: no SkinToken, its rigged body and moves are reused and
only the hair is bound again. With today's hair none of this runs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .. import declared_parts, grip_guard, guidance, hairlib, handwork, headtris, imaging, innerpaint, library, limbjoins, proxyrig, quality, redo, reference, steptime
from ..comfy import ComfyClient, ComfyError
from ..moves import move_label
from ..graphs.skintoken import TEMPLATES, rig_graph
from ..imaging import contact_sheet
from ..tools import in_thread
from .base import StageContext

log = logging.getLogger(__name__)

# Most SkinToken runs per rig; a second run is made only when the first is missing a body-plan part (see rig()).
RIG_TRIES = 2
HITBOX_PARAMS = ("hitboxes", "hitbox_fit", "hitbox_regions")
HITBOX_CATEGORIES = ("humanoid", "quadruped", "multileg", "winged", "serpent")
HITBOX_MODES = ("detailed", "simple", "none")
HITBOX_FITS = ("snug", "normal", "loose")
# Each shape costs physics time on small devices, so Phone gets head and body only (plan 4.2, owner decision).
HITBOX_MODE_BY_PLATFORM = {"mobile_low": "simple"}
# Files a re-fit makes itself; every other file of the parent rig version is reused.
HITBOX_FILES = ("hitboxes",)
# Metrics that belong to one run and are not carried over from the parent on a re-fit.
_RUN_METRICS = ("checks", "checks_passed", "checks_failed", "gate_ok", "hitboxes", "hitbox_error", "elapsed_seconds", "refit_of")


def hitbox_params(platform: str | None, params: dict[str, Any]) -> dict[str, Any]:
    """The hit-box knobs with their defaults: detailed on PC and Showcase, simple on Phone; normal snugness; every
    region found. Unknown values fall back to the default."""
    mode = params.get("hitboxes")
    if mode not in HITBOX_MODES:
        mode = HITBOX_MODE_BY_PLATFORM.get(platform or "", "detailed")
    fit = params.get("hitbox_fit")
    if fit not in HITBOX_FITS:
        fit = "normal"
    regions = params.get("hitbox_regions")
    if isinstance(regions, str):
        regions = [r.strip() for r in regions.split(",") if r.strip()]
    regions = [str(r) for r in regions] if regions else None
    return {"hitboxes": mode, "hitbox_fit": fit, "hitbox_regions": regions}


def hitbox_summary(doc: dict[str, Any]) -> dict[str, Any]:
    """metrics.hitboxes: what the rig view line, the finish card and the checks need from hitboxes.json."""
    boxes = doc.get("hitboxes") or []
    return {"count": int(doc.get("count") or 0), "mode": doc.get("mode"), "fit": doc.get("fit"), "factor": doc.get("factor"),
            "fallback": bool(doc.get("fallback")), "skeleton": doc.get("skeleton"),
            "names": [h.get("name") for h in boxes], "regions": [h.get("region") for h in boxes],
            "regions_found": doc.get("regions_found") or [],
            "cover": doc.get("cover"), "overreach": doc.get("overreach"),
            "movement_default": (doc.get("movement") or {}).get("default")}


def _check(id_: str, ok: bool, value: Any, limit: Any, **vars_: Any) -> dict[str, Any]:
    """quality.check plus the optional `vars` the check contract (plan 2.1) fills sentences from."""
    c = quality.check(id_, ok, value, limit)
    if vars_:
        c["vars"] = vars_
        c = guidance.describe_check(c)
    return c


def hitbox_checks(doc: dict[str, Any] | None, error: str | None = None) -> list[dict[str, Any]]:
    """hitbox_cover and hitbox_overreach (warn) from hitboxes.json; hitbox_fit only when fitting failed (it passes
    silently, so it is not listed then). No checks when the user chose no hit boxes."""
    if error:
        return [_check("hitbox_fit", False, 0, ">0")]
    if not doc or doc.get("mode") == "none" or not doc.get("count"):
        return []
    n = int(doc["count"])
    cover, cmin = doc.get("cover"), float(doc.get("cover_min") or 0.85)
    missing = doc.get("missing") or []
    if missing:
        # A part with no box makes cover 0 by construction, so the check names the parts instead of a percentage.
        labels = doc.get("missing_labels") or missing
        return [_check("hitbox_cover", False, 0, cmin, n=n, parts=_join_words([str(x) for x in labels]))]
    out = []
    over, omax = doc.get("overreach"), float(doc.get("overreach_max") or 1.6)
    short = cover is not None and float(cover) < cmin
    too_big = over is not None and float(over) > omax
    if short and too_big:
        # Too few boxes in one place and too big in another: one item with one re-fit (the two fixes would undo each other).
        return [_check("hitbox_cover", False, round(float(cover), 4), cmin, n=n, cover=f"{round(float(cover) * 100)}%",
                       times=f"{float(over):.1f}", both=True)]
    if cover is not None:
        out.append(_check("hitbox_cover", float(cover) >= cmin, round(float(cover), 4), cmin, n=n, cover=f"{round(float(cover) * 100)}%"))
    if over is not None:
        out.append(_check("hitbox_overreach", float(over) <= omax, round(float(over), 2), omax, n=n, times=f"{float(over):.1f}"))
    return out


def resolve_template(sc: StageContext, params: dict[str, Any]) -> str | None:
    """-> SkinToken template label, or None for no rig."""
    t = params.get("template") or "auto"
    if t == "none":
        return None
    if t in TEMPLATES:
        return TEMPLATES[t]
    engine = sc.category.get("rig_engine", "none")
    if engine == "skintoken_mixamo":
        return TEMPLATES["mixamo"]
    if engine == "skintoken":
        return TEMPLATES["generic"]
    return None


def rig_skips(category_id: str, params: dict[str, Any] | None) -> bool:
    """True when the rig step skips rigging (the material category, template "none", or a category whose rig_engine
    is none), so it needs no graphics card. The same rule as _rig and resolve_template, read from the category id and
    the step's params alone, so the queue can send such a step to the host (jobs.route)."""
    if category_id == "material":
        return True
    t = (params or {}).get("template") or "auto"
    if t == "none":
        return True
    if t in TEMPLATES:
        return False
    try:
        engine = reference.category(category_id).get("rig_engine", "none")
    except KeyError:
        return False  # an unknown category keeps the card route, as before
    return engine not in ("skintoken_mixamo", "skintoken")


def overlay_bones(info_dir: Path) -> Path | None:
    """Draw the skeleton from rig_info.json over rest.png."""
    info = json.loads((info_dir / "rig_info.json").read_text())
    if not info.get("bone_segments") or not (info_dir / "rest.png").is_file():
        return None
    cam = info["camera"]
    cx, cy, cz = cam["centre"]
    S, R = cam["ortho_scale"], cam["res"]

    def proj(p):
        return ((p[0] - cx) / S + 0.5) * R, (0.5 - (p[2] - cz) / S) * R

    im = Image.open(info_dir / "rest.png").convert("RGBA")
    bg = Image.new("RGBA", im.size, (110, 110, 110, 255))
    bg.alpha_composite(im)
    dr = ImageDraw.Draw(bg)
    for b in info["bone_segments"]:
        h, t = proj(b["head"]), proj(b["tail"])
        dr.line([h, t], fill=(255, 200, 0, 255), width=3)
        dr.ellipse([h[0] - 4, h[1] - 4, h[0] + 4, h[1] + 4], fill=(255, 60, 60, 255))
    out = info_dir / "bones.png"
    bg.convert("RGB").save(out)
    return out


async def _skip(sc: StageContext, reason: str, src: Path | None) -> None:
    if src is not None:
        sc.register("glb", sc.copy_in(src, "rig.glb"))
    link_textures(sc)
    moving = _moving_parts(sc)
    sc.set_metrics(rigid=True, bones=0, reason=reason, moving_parts=moving)
    checks = quality.rig_checks({"bones": 0}, rig_expected=False, moving_parts=moving)
    cut = await _cut_moving_parts(sc, src)
    if cut is not None:
        checks.extend(cut)
    # after the cut, which replaces rig.glb and writes anim.glb
    await _carry_glow(sc, [sc.file("glb"), sc.file("anim_glb")])
    sc.set_metrics(**quality.summarise(checks))


def _moving_parts(sc: StageContext) -> list[str]:
    """The names of the asset's declared parts that are to move as their own skinned piece (kind separate), which a
    rigid asset cannot do yet, for the bones check. Hinged, spinning and sliding parts are _cut_moving_parts's."""
    return [p["name"] for p in (sc.asset.parts or []) if p.get("kind") == "separate"]


# The run's moving-part points (WP-29), recorded in the version's params like STIFF_PARAM: [{name, kind, locations,
# side, open_at_rest, angle or distance}] in the parts file's order, or absent when none are placed.
MOVING_PARAM = "moving_points"
# The Blender pass's reason when it ran and found nothing to cut (blender/moving_parts.py).
NO_PIECE = "no piece found at the points"
# the Hover settings this run applies (declared_parts.HOVER_MOTIONS), or absent when Hover is off.
HOVER_PARAM = "hover_values"


def hover_for(sc: StageContext) -> dict[str, float | bool]:
    """The Hover settings this run uses: the version's own (or the rig it came from) parts file, else the asset's setup
    values (db.Asset.hover). All zero = no hover."""
    stored = declared_parts.read_hover(stiff_parts_path(sc))
    if stored is not None:
        return stored
    return declared_parts.hover_values(getattr(sc.asset, "hover", None))


def moving_points_for(sc: StageContext) -> list[dict[str, Any]]:
    """The hinged, spinning and sliding parts with points this run applies (the parts file stiff_parts_path finds)."""
    rows = declared_parts.for_moving(declared_parts.read_placed(stiff_parts_path(sc)))
    return [{**r, "locations": [[round(float(v), 4) for v in loc] for loc in r["locations"]]} for r in rows]


# A lid on these is made hollow (blender/hollow.py); a hatch on a vehicle or a piece of scenery stays a plain cut.
HOLLOW_CATEGORIES = ("prop_rigid", "prop_articulated")


def _triangle_aim(sc: StageContext) -> int:
    """The triangle count the asset's look and platform aim at; 0 when they are not known."""
    platform, look = getattr(sc, "platform", None), getattr(sc.asset, "style_preset", None)
    if platform is None:
        return 0
    return int(reference.recipe(look, sc.asset.category, platform, strict=False)["mesh"]["triangles"] or 0)


async def _paint_inside(sc: StageContext, plan: dict[str, Any], glbs: list[Path]) -> None:
    """A hollow lid's inside, painted into the rig version's own copies of the clean-up's maps (innerpaint.py) and
    written into its model files. The export takes the rig's maps before the clean-up's."""
    maps = {key: sc.lineage_file(key, ("prep",)) or sc.lineage_file(key, ("mesh",))
            for key in ("base_color", "roughness", "metallic", "normal", "ao")}
    boards = not plan.get("lean") and innerpaint.has_boards(getattr(sc.asset, "style_preset", None),
                                   f"{getattr(sc.asset, 'name', '')} {getattr(sc.asset, 'prompt', '')}")
    painted = await in_thread(innerpaint.paint, plan, maps, sc.dir, boards)
    for key, path in painted.items():
        sc.register(key, path)
    for glb in glbs:
        if painted and not await in_thread(
                _write_pictures, glb, base_color=painted.get("base_color"), roughness=painted.get("roughness"),
                metallic=painted.get("metallic"), normal=painted.get("normal"), occlusion=painted.get("ao")):
            raise ValueError(f"the inside could not be written into the rig ({Path(glb).name})")


async def _cut_moving_parts(sc: StageContext, src: Path | None) -> list[dict[str, Any]] | None:
    """Hinged lids and doors, spinning wheels and sliding drawers on an object with no skeleton (blender/moving_parts.py,
    WP-29). Each placed part is cut from the model, capped, and put under a still pivot node and a moving node with its
    clips; rig.glb becomes that model at rest and anim.glb the same with the clips (anim_clips.json beside it, as the
    moves step writes for characters). -> the moving_parts check, or None when the asset declared no such part (then
    nothing here touches the version: no param, no metric, no file). metrics.moving_cut: the pass's report."""
    declared = [p for p in (sc.asset.parts or []) if p.get("kind") in declared_parts.MOVING_KINDS]
    answer = getattr(sc.asset, "movement", None) or []
    points = [] if "none" in answer else moving_points_for(sc)
    # a part the description says the item has none of is left alone unless the person placed points for it
    placed = {p["name"].lower() for p in points}
    # (a "wheels" answer to "How does it move?" wins over the description)
    wheeled = set(answer).intersection(declared_parts.WHEELED)
    none_said = [p["name"] for p in declared
                 if p["name"].lower() not in placed and declared_parts.said_none(p["name"], getattr(sc.asset, "prompt", None))
                 and not (wheeled and p["name"].lower() in ("wheel", declared_parts.WHEEL_PART))]
    declared = [p for p in declared if p["name"] not in none_said]
    note = [quality.check("moving_parts", True, 0, 0, vars={"moved": [], "none_said": none_said})] if none_said else []
    if declared_parts.lacks_wheels(sc.asset.parts or [], getattr(sc.asset, "category", None), answer,
                                   getattr(sc.asset, "name", None), getattr(sc.asset, "prompt", None)):
        no_part = [quality.check("wheel_part", False, 0, 1, vars={"answered": bool(answer)})]
    else:
        no_part = []
    hover = hover_for(sc)
    on = declared_parts.hover_on(hover)
    if not declared and not points and not on:
        return (note + no_part) or None
    # UNTESTED (the real pack stage and a full export with a shape-found part were not run): wheels and lids with no
    # points are found by shape on props and vehicles (declared_parts.for_shape); every other part waits for points.
    by_shape = declared_parts.for_shape(declared, points, sc.asset.category)
    run = declared_parts.for_run(declared, points, sc.asset.category)
    sc.set_params(**{MOVING_PARAM: run or None, HOVER_PARAM: hover if on else None})
    unplaced = declared_parts.unplaced_moving(declared, points)
    searched: list[str] = []  # parts the app looked for by shape and did not find: left out, with a note
    done: list[str] = []
    rep_rows: list[dict[str, Any]] = []  # the pieces the pass cut
    size_m: float | None = None
    not_cut: list[str] = []  # points on a wheel that cut nothing, and why
    spots: list[list[float]] = []  # places a found wheel points to where no wheel was found
    pass_failed: str | None = None  # why the Blender pass could not run (moving_cut), when it could not
    if (run or on) and src is not None:
        sc.progress(0.3, "cutting the moving parts free")
        rig_glb, anim_glb = sc.dir / "rig.glb", sc.dir / "anim.glb"
        out_rig, report_path = sc.dir / "rig_moving.glb", sc.dir / "moving_parts.json"
        parts_file = declared_parts.write_placed(sc.dir / "moving_points.json", run)
        t0 = time.time()
        try:
            args = [src, out_rig, anim_glb, "--parts", parts_file, "--report", report_path]
            if sc.asset.category in HOLLOW_CATEGORIES:
                args += ["--hollow", "--budget", _triangle_aim(sc)]
            await sc.blender("moving_parts.py", args + (["--hover", json.dumps(hover, separators=(",", ":"))] if on else []),
                             log_name="moving_parts.log", timeout=sc.settings.blender_timeout_seconds)
            rep = (json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file()
                   else {"ok": False, "reason": "the Blender pass wrote no report (moving_parts.log says why)"})
        except Exception as e:  # noqa: BLE001
            rep = {"ok": False, "reason": str(e)[:300]}
        rep["seconds"] = round(time.time() - t0, 1)
        if rep.get("ok") and out_rig.is_file() and anim_glb.is_file():
            shutil.move(str(out_rig), str(rig_glb))
            sc.register("glb", rig_glb)
            sc.register("anim_glb", anim_glb)
            clips = sc.dir / "anim_clips.json"
            clips.write_text(json.dumps({"version": 1, "fps": rep.get("fps"), "root_motion": False, "clips": rep.get("clips", []),
                                         "parts": rep.get("parts", [])}, indent=1), encoding="utf-8")
            sc.register("anim_clips", clips)
            sc.register("moving_report", report_path)
            if rep.get("hollow"):
                await _paint_inside(sc, rep["hollow"], [rig_glb, anim_glb])
        else:
            anim_glb.unlink(missing_ok=True)
        cut = {k: rep.get(k) for k in ("ok", "reason", "seconds", "rest_offset_m", "added_open_edges", "added_folded_edges", "hover")}
        cut["parts"] = [{k: r.get(k) for k in ("name", "kind", "piece", "node", "how", "amount", "unit", "clips")} for r in rep.get("parts", [])]
        cut["clips"] = [c.get("name") for c in rep.get("clips", [])]
        if rep.get("hollow"):
            cut["hollow"] = {k: v for k, v in rep["hollow"].items() if k != "samples"}
        elif rep.get("hollow_skipped"):
            cut["hollow_skipped"] = rep["hollow_skipped"]
        sc.set_metrics(moving_cut=cut)
        rep_rows, size_m = rep.get("parts") or [], rep.get("size_m")
        not_cut = declared_parts.not_cut_words(rep.get("not_cut") or [], size_m)
        spots = rep.get("missing") or []
        if rep.get("ok"):
            done = sorted({r["name"] for r in rep.get("parts", [])})
            unplaced = [n for n in unplaced if n not in done]  # a part the shape search found needs no click
        if rep.get("ok") or (rep.get("reason") == NO_PIECE and not on):  # the search ran: finding nothing is its answer
            searched = [x["name"] for x in by_shape if x["name"] in unplaced]
            unplaced = [n for n in unplaced if n not in searched]
        else:
            pass_failed = str(rep.get("reason") or "the Blender pass did not finish")
    elif run or on:
        pass_failed = "there is no model to cut the parts from"
    # moving_parts (likely to show): a declared part with no points that is not found by shape, or a placed point that
    # found no piece when the pass ran. A shape search that finds nothing is only a note on the check.
    # moving_cut (worth a look): the Blender pass itself failed, so the points could not be tried; a retry may fix it.
    missing = [] if pass_failed else [p["name"] for p in points if p["name"] not in done]
    checks: list[dict[str, Any]] = []
    if unplaced or (run and not pass_failed):  # a hover-only object has no part to check
        checks.append(quality.check("moving_parts", not unplaced and not missing and not not_cut, len(done), len(declared) or len(points),
                                    vars={"moved": done, "unplaced": unplaced, "not_found": missing, "searched": searched, "not_cut": not_cut}))
    else:
        checks += note
    # wheels_found: a vehicle that runs on wheels has some, each side wheel has one facing it, and there is no place where
    # the found wheels say another should be.
    force = declared_parts.movement_in_force(sc.asset.category, answer, getattr(sc.asset, "name", None), getattr(sc.asset, "prompt", None))
    wheel_parts = [p for p in declared if p.get("kind") == "spin" and declared_parts.names_wheel(p["name"])]
    if wheel_parts and set(force).intersection(declared_parts.WHEELED) and not pass_failed:
        n = sum(1 for r in rep_rows if r.get("kind") == "spin" and declared_parts.names_wheel(r.get("name")))
        name, prompt = getattr(sc.asset, "name", None), getattr(sc.asset, "prompt", None)
        alone = declared_parts.missing_wheels(rep_rows, spots, size_m, name, prompt)
        # One wheel is right for a wheelbarrow; on anything else it is a round piece of the body or the others were missed.
        single = n == 1 and not declared_parts.one_wheeled(name, prompt)
        checks.append(quality.check("wheels_found", n > 0 and not alone and not single, n, 1, vars={"alone": alone, "single": single}))
    if pass_failed:
        checks.append(quality.check("moving_cut", False, 0, len(run), vars={"reason": pass_failed}))
    return checks + no_part


def guard_budget(sc: StageContext, src: Path) -> None:
    """Refuse a model over the triangle budget on purpose (the 3D step left room for the head, vgac/headtris.py) when
    no clean-up model under the budget stands between it and the rig: the clean-up step was skipped or did not bring
    it back. Models built at the budget pass as before."""
    mesh_v = sc.stage_version("mesh")
    if mesh_v is None:
        return
    prep_v = sc.stage_version("prep")
    prep_glb = library.version_file(prep_v, "glb", sc.settings) if prep_v is not None else None
    from_prep = prep_glb is not None and Path(prep_glb).resolve() == Path(src).resolve()
    prep_tris = (prep_v.metrics or {}).get("triangles") if from_prep else None
    if from_prep and prep_tris is None:
        return  # an older clean-up version without a count: nothing to judge by
    problem = headtris.handoff_problem(redo.used(mesh_v), (mesh_v.metrics or {}).get("triangles"), prep_tris, sc.budget.get("triangles"))
    if problem:
        raise ValueError(problem)


def _ancestry(db: Any, v: Any) -> list[Any]:
    """The version and its parents up the chain (a loop in the data ends the walk)."""
    from ..db import Version

    out: list[Any] = []
    seen: set[str] = set()
    cur = v
    while cur is not None and cur.id not in seen:
        out.append(cur)
        seen.add(cur.id)
        cur = db.get(Version, cur.parent_version_id) if cur.parent_version_id else None
    return out


# Settings that never change the rig's result, so two runs that differ only in them may share one rig: the random
# seeds (any name ending in seed, see reuse_differences) and the bookkeeping the app writes beside the settings.
REUSE_IGNORED = ("fresh_attempt", "_keep_when_done", "instruction", "view", "views", "fix_for", "edit_addons", "edit_addons_applied",
                 "reference_experimental", "face_fresh")


def reuse_differences(mine: dict[str, Any], theirs: dict[str, Any]) -> list[str]:
    """The settings that differ between two rig versions and change the result (sorted names). Empty means a donor's
    rig is the same rig. Seeds and REUSE_IGNORED are left out; an unset value and a missing one are the same."""
    out = []
    for k in sorted(set(mine) | set(theirs)):
        if k in REUSE_IGNORED or k.endswith("seed"):
            continue
        if mine.get(k) is None and theirs.get(k) is None:
            continue
        if mine.get(k) != theirs.get(k):
            out.append(k)
    return out


def _rig_candidates(sc: StageContext, root: Any, template: str, gpv: int) -> list[Any]:
    """Finished rigs of this asset on the same geometry (the clean-up chain starts at `root`) with the same template and
    per-vertex groups. The asset's selected rig first, then the newest."""
    from sqlalchemy import select

    from .. import paintsave
    from ..db import Version

    rigs = sc.db.scalars(select(Version).where(Version.asset_id == sc.asset.id, Version.stage == "rig", Version.status == "done")
                         .order_by(Version.created_at.desc())).all()
    picked = []
    for r in rigs:
        if r.id == sc.version.id or (r.metrics or {}).get("rigid"):
            continue
        p = redo.used(r)
        if p.get("template_label") != template or int(p.get("group_per_vertex") or 4) != gpv:
            continue
        if library.version_file(r, "glb", sc.settings) is None:
            continue
        prep = next((v for v in _ancestry(sc.db, r) if v.stage == "prep"), None)
        if prep is not None and paintsave.geometry_root(sc.db, prep).id == root.id:
            picked.append(r)
    return sorted(picked, key=lambda r: 0 if getattr(r, "selected", False) else 1)  # stable: newest first within each group


def _embeds_picture(path: Path | str) -> bool:
    """True when the GLB has a material and an embedded image, so the picture is inside the file."""
    import struct

    data = Path(path).read_bytes()
    if data[:4] != b"glTF":
        return False
    gltf = json.loads(data[20:20 + struct.unpack_from("<I", data, 12)[0]])
    return bool(gltf.get("materials")) and bool(gltf.get("images"))


def _write_pictures(path: Path, **pictures: Any) -> bool:
    """imaging.glb_replace_images on a GLB that embeds a picture; any other GLB is left as it is. False when the pictures
    could not be written."""
    return not _embeds_picture(path) or imaging.glb_replace_images(path, **pictures)


async def _carry_glow(sc: StageContext, glbs: list[Path | None]) -> None:
    """The rig takes the nearest clean-up's glow map, by the rule stages/export.py uses (so an older clean-up's glow is
    never picked): it is registered as the version's `emission` file and written as the emissive texture of each GLB
    that embeds a picture. A clean-up with no glow gives a rig with none: a glow file copied in from an earlier rig is
    dropped."""
    near = next((v for v in sc.iter_lineage(include_self=False) if v.stage == "prep"), None)
    glow = library.version_file(near, "emission", sc.settings) if near is not None else None
    if glow is None:
        files = sc.version.files
        files.pop("emission", None)
        sc.version.files = files
        (sc.dir / "emission.png").unlink(missing_ok=True)
        return
    picture = sc.copy_in(glow, "emission.png")
    sc.register("emission", picture)
    for p in glbs:
        if p is not None and Path(p).is_file() and not await in_thread(_write_pictures, p, emission=picture):
            raise ValueError(f"the glow map could not be written into the rig ({Path(p).name})")


def _clean_up_shine_metal(sc: StageContext) -> dict[str, Path]:
    """The clean-up's shine (roughness) and metal pictures, whichever exist. Both reuse paths write them into the
    rig's GLB, so a painted shine or metal is never left at the donor's values, also after a colour-only paint."""
    maps: dict[str, Path] = {}
    for key in ("roughness", "metallic"):
        p = sc.lineage_file(key, ("prep",))
        if p is not None:
            maps[key] = Path(p)
    return maps


async def retexture(sc: StageContext, template: str, gpv: int, params: dict[str, Any]) -> bool:
    """WP-23 rig.retexture: a rig made from a painted clean-up (step 4) reuses a finished rig of the same geometry, its
    skeleton, weights, hit boxes and moves, and takes the new picture. No SkinToken run, so it is taken only when the
    person did not ask for a fresh attempt (Try again) and every setting that changes the result is the same as the
    donor's. The first donor that qualifies is used. False otherwise; the caller then rigs as usual, and the reason is
    kept in metrics.retexture_why."""
    from .. import paintsave

    painted = next((v for v in sc.iter_lineage(include_self=False) if v.stage == "prep"), None)
    if not paintsave.is_painted(painted):
        return False
    if params.get(FRESH_ATTEMPT):
        sc.set_metrics(retexture_why="a fresh attempt was asked for, so the rig is made again")
        return False
    root = paintsave.geometry_root(sc.db, painted)
    mine = redo.used(sc.version)
    why = "no finished rig of this model was found"
    for donor in _rig_candidates(sc, root, template, gpv):
        diff = reuse_differences(mine, redo.used(donor))
        if diff:
            why = "the settings differ from " + "the earlier rig: " + ", ".join(diff)
            continue
        picture = sc.lineage_file("base_color", ("prep",))
        if picture is None:
            raise FileNotFoundError("the painted clean-up has no picture")
        recoloured = None
        if ((donor.metrics or {}).get("separation") or {}).get("changed"):
            # WP-75: the rig's separated arm has caps the new paint knows nothing of: colour them again from it
            recoloured, caps_why, caps_rep = await _recolour_caps(sc, donor, Path(picture))
            if recoloured is None:
                why = caps_why
                continue
            picture = recoloured
        sc.progress(0.05, "the paint changed the picture only: reusing the rig of this model")
        if _reuse_parent(sc, donor, skip=(), skip_metrics=()) is None:
            continue
        maps = _clean_up_shine_metal(sc)
        for key in ("glb", "anim_glb", "anim_body"):
            path = sc.file(key)
            # A rig GLB that carries a material and picture of its own gets the new picture; the rig's own picture
            # (the base_color file, linked below) is what the viewer and the export use for the rest. A painted shine
            # or metal picture goes into the GLB's metallic-roughness channels the same way (WP-32).
            if path is not None and Path(path).is_file() and not await in_thread(
                    _write_pictures, path, base_color=picture, roughness=maps.get("roughness"), metallic=maps.get("metallic")):
                raise ValueError(f"the new picture could not be written into the rig ({key})")
        await _carry_glow(sc, [sc.file("glb"), sc.file("anim_glb"), sc.file("anim_body")])
        link_textures(sc)
        if recoloured is not None:
            sc.register("base_color", recoloured)
        sc.set_metrics(retextured_of=donor.id, retexture_from=painted.id, rig_method="retexture", retexture_why=None,
                       retextured_maps=sorted(maps) or None,
                       caps_recoloured=None if recoloured is None else {
                           "caps": int(caps_rep.get("recoloured") or 0),
                           "ring_colour_diff": [c.get("ring_colour_diff") for c in caps_rep.get("caps", [])]})
        await judge(sc)
        return True
    sc.set_metrics(retexture_why=why)
    return False


RECOLOURED_FILE = "caps_recoloured_base_color.png"


async def _recolour_caps(sc: StageContext, donor: Any, picture: Path) -> tuple[Path | None, str | None, dict[str, Any]]:
    """WP-75: the new picture with the donor rig's caps coloured again from it (separate.recolour: the caps found by
    the rig's caps file, coloured from the new paint round their rings as the cut coloured them). -> (the picture, None,
    report), or (None, why the rig is made again, report)."""
    from .. import separate, shape

    caps = library.version_file(donor, shape.CAPS_KEY, sc.settings)
    glb = library.version_file(donor, "glb", sc.settings)
    if caps is None or glb is None:
        return None, "the earlier rig's separated arm has no caps file, so the rig is made again", {}
    out = sc.dir / RECOLOURED_FILE
    try:
        rep = await asyncio.to_thread(separate.recolour, sc.settings, Path(glb), Path(caps), picture, out,
                                      timeout=float(sc.settings.blender_timeout_seconds))
    except Exception as e:  # noqa: BLE001
        rep = {"ok": False, "reason": "error", "error": str(e)[:300]}
    if not rep.get("ok") or not out.is_file():
        return None, ("the separated arm's caps could not be coloured from the new paint "
                      f"({rep.get('reason') or 'no picture'}), so the rig is made again"), rep
    return out, None, rep


# WP-27: a shaped clean-up keeps the rig it was shaped on. The Shape tab's job stores the cut model on that rig's
# skeleton, with the weights the engine derived again round the cut, as this file of the new clean-up.
CARRY_FILE = "shape_rig"


def carry_donor(sc: StageContext, template: str, gpv: int, params: dict[str, Any]) -> tuple[Any, Any, Path | None, str | None]:
    """(donor rig, shaped clean-up, carried model, None) when this rig can be carried over from the rig the clean-up was
    shaped on, else (None, None, None, why) with why None when the clean-up is not shaped at all."""
    from .. import paintsave
    from ..db import Version

    prep = next((v for v in sc.iter_lineage(include_self=False) if v.stage == "prep"), None)
    if prep is None:
        return None, None, None, None
    shaped = paintsave.geometry_root(sc.db, prep)
    if not paintsave.is_shaped(shaped):
        return None, None, None, None
    if params.get(FRESH_ATTEMPT):
        return None, None, None, "Try again was asked for"
    if library.version_file(prep, "glb", sc.settings) and _proxy_mode(sc, library.version_file(prep, "glb", sc.settings)):
        return None, None, None, "a dense model's separated arm is not carried over"
    log = (shaped.metrics or {}).get("shape_log") or {}
    donor = sc.db.get(Version, str(log.get("rig_version") or ""))
    carried = library.version_file(shaped, CARRY_FILE, sc.settings)
    if donor is None or donor.status != "done" or library.version_file(donor, "glb", sc.settings) is None:
        return None, None, None, "the rig the arm was separated on is gone"
    if carried is None:
        return None, None, None, "the separated model has no weights to keep"
    if (donor.metrics or {}).get("hair_bind") or library_hair(sc) is not None:
        return None, None, None, "hair from the library is bound to the body"
    dp = redo.used(donor)
    if dp.get("template_label") != template or int(dp.get("group_per_vertex") or 4) != gpv:
        return None, None, None, "a different rig template was chosen"
    diff = reuse_differences(redo.used(sc.version), dp)
    if diff:
        sc.set_metrics(carry_settings_changed=diff)  # the setting names, for checks; the page shows the plain line
        return None, None, None, "the rig settings were changed since that rig"
    return donor, prep, Path(carried), None


async def carry(sc: StageContext, template: str, gpv: int, params: dict[str, Any], bend_test: bool = True) -> bool:
    """WP-27 rig.carry: a rig made from a shaped clean-up (the Shape tab's separated arm) carries over the rig the arm was
    separated on, without running SkinToken: the skeleton and every weight away from the cut are the donor's, the cut
    model with the weights derived again round the cut is the clean-up's CARRY_FILE. Only what the cut changes is made
    again: the rig renders, the joined-limb check, hit boxes, moves and the skin-stretch measure. False (with
    metrics.carry_why) when it does not apply; the caller then rigs as usual."""
    donor, prep, carried, why = carry_donor(sc, template, gpv, params)
    if donor is None:
        if why:
            sc.set_metrics(carry_why=why)
        return False
    sc.progress(0.05, "the arm was separated on an earlier rig: carrying its skeleton and weights over")
    rig_glb = _reuse_parent(sc, donor, skip=_CARRY_REDONE_FILES, skip_metrics=_CARRY_REDONE_METRICS)
    if rig_glb is None:
        sc.set_metrics(carry_why="the earlier rig has no model")
        return False
    shutil.copyfile(carried, rig_glb)
    from .. import paintsave

    if paintsave.is_painted(prep):  # painted after the shape: the rig takes the new picture, as rig.retexture does
        picture = sc.lineage_file("base_color", ("prep",))
        if picture is not None:
            maps = _clean_up_shine_metal(sc)
            await in_thread(_write_pictures, rig_glb, base_color=picture, roughness=maps.get("roughness"), metallic=maps.get("metallic"))
    link_textures(sc)
    sc.set_metrics(carried_of=donor.id, carry_from=prep.id, rig_method="carry", carry_why=None, rigid=False, refit_of=None)
    await _limb_joins(sc, rig_glb)
    await _inspect(sc, rig_glb, bend_test)
    hp = hitbox_params(sc.platform, params)
    if sc.asset.category in HITBOX_CATEGORIES:
        sc.set_params(**hp)
    await fit_hitboxes(sc, rig_glb, hp)
    await _animate(sc, rig_glb, params)
    await _skin_stretch(sc)
    await judge(sc)
    return True


# The refusal prefix rig_fix.py writes when a humanoid's named bones do not match its geometry (ROLE_FAULT there).
ROLE_FAULT_PREFIX = "the bone roles do not match the skeleton's geometry: "


def _role_fault(report: Path) -> str | None:
    """The plain message when rig_fix refused the bone roles on geometry (the rig stops rather than move on with the
    raw names), else None. Other refusals (no legs, upright and so on) keep the raw names as before."""
    if not report.is_file():
        return None
    reason = str(((json.loads(report.read_text(encoding="utf-8")) or {}).get("bone_names") or {}).get("skipped_reason") or "")
    if not reason.startswith(ROLE_FAULT_PREFIX):
        return None
    return ("The rig stopped: the skeleton's bones are named in a way that does not match its shape. "
            + reason[len(ROLE_FAULT_PREFIX):] + ". Make the picture's arms and spine match and rig it again.")


def _proxy_mode(sc: StageContext, src: Path) -> bool:
    """Whether this rig is made on a light copy (proxyrig): only on a platform with no triangle limit, and only for a
    model too dense to rig directly."""
    return bool((getattr(sc, "budget", None) or {}).get("unlimited")) and proxyrig.triangle_count(src) > proxyrig.PROXY_ABOVE


async def _proxy(sc: StageContext, src: Path, out: Path) -> Path:
    """blender/proxy.py: the light copy of `src` at `out`."""
    await sc.blender("proxy.py", [src, out, "--triangles", proxyrig.PROXY_TRIANGLES], log_name=f"{out.stem}.log",
                     timeout=sc.settings.blender_timeout_seconds)
    return out


def _proxy_note(sc: StageContext, **values: Any) -> None:
    sc.set_metrics(proxy_rig={**(sc.version.metrics.get("proxy_rig") or {}), **values})


async def _finish_full(sc: StageContext) -> None:
    """A dense rig: put the full mesh into the finished proxy files (rig and moves), keeping the proxy beside each as
    `<name>_proxy.glb`."""
    full = sc.file("rig_full")
    if full is None:
        return
    sc.progress(0.95, "moving the weights onto the full model")
    before = sc.file("rig_pre_palm")
    for key, kept in (("glb", "glb_proxy"), ("anim_glb", "anim_proxy")):
        path = sc.file(key)
        if path is None or not Path(path).is_file():
            continue
        path = Path(path)
        light = path.with_name(f"{path.stem}_proxy.glb")
        shutil.copyfile(path, light)
        sc.register(kept, light)
        with steptime.part(sc, "full_mesh"):
            report = await asyncio.to_thread(proxyrig.graft, Path(full), light, path,
                                             before_path=Path(before) if before is not None else None)
        _proxy_note(sc, full_triangles=report["triangles"], triangles=report["proxy_triangles"],
                    distance_p99=report["distance_p99"], smoothed=report["smoothed"])


async def _rig(sc: StageContext, params: dict[str, Any]) -> None:
    if sc.asset.category == "material":
        sc.set_metrics(skipped=True, rigid=True, reason="material category has no mesh")
        return
    src = sc.lineage_file("glb", ("prep", "mesh"))
    if src is None:
        raise FileNotFoundError("no prep or mesh glb in lineage")
    guard_budget(sc, src)
    carry_points(sc)  # before anything reads the placed points
    template = resolve_template(sc, params)
    target_faces = int(params.get("target_faces") or 0)
    gpv = int(params.get("group_per_vertex") or 4)
    bco = bool(params.get("bottom_center_origin", True))
    bend_test = bool(params.get("bend_test", True))
    sc.set_params(template=params.get("template") or "auto", template_label=template, target_faces=target_faces, group_per_vertex=gpv,
                  bottom_center_origin=bco, bend_test=bend_test)
    hp = hitbox_params(sc.platform, params)
    if sc.asset.category in HITBOX_CATEGORIES:
        sc.set_params(**hp)
    if template is None:
        await _skip(sc, f"rig_engine {sc.category.get('rig_engine', 'none')}", src)
        return
    record_stiff_points(sc)
    if await retexture(sc, template, gpv, params):
        return
    if await carry(sc, template, gpv, params, bend_test):
        return
    lib_hair = library_hair(sc)
    if lib_hair is not None:
        # Hair from the library: the body is the clean-up GLB without hair; a rig built on the same body is reused.
        sc.set_metrics(body_glb_hash=lib_hair.get("body_glb_hash"))
        donor = find_donor(sc, template, gpv, lib_hair.get("body_glb_hash"))
        if donor is not None:
            sc.progress(0.05, "only the hair changed: reusing the rigged body")
            await rig_from_donor(sc, donor, params, bend_test)
            return

    dense = None   # the full mesh, when the rig is made on a light copy of it
    if _proxy_mode(sc, src):
        dense = src
        src = await _proxy(sc, dense, sc.dir / "proxy.glb")
        target_faces = 0
    sc.use_model("skintoken")
    mesh_name = await sc.stage_input(src, f"vgac_{sc.version.id[:8]}_rig_in.glb")
    graph = rig_graph(mesh_name, sc.prefix("rig"), target_faces, template=template, group_per_vertex=gpv, bottom_center_origin=bco)
    # SkinToken samples its skeleton (do_sample, no seed input), so runs on the same mesh can differ in parts. A run
    # with every body-plan part is kept as it is; otherwise a second run is made and the run with fewer missing
    # parts is kept (ties: more joints). Only categories with a body plan are checked; the rest keep the first run.
    runs: list[dict[str, Any]] = []   # one per run that returned: missing parts, joints, copied GLB, queue entry
    for attempt in range(RIG_TRIES):
        try:
            with steptime.part(sc, "skintoken"):   # includes any wait for the card
                entry = await sc.comfy(graph, poll=5.0, message="SkinToken rig", base=0.05 + 0.25 * attempt, span=0.25)
        except ComfyError as e:
            if e.is_assertion() or any("skin" in m.lower() and "empty" in m.lower() for m in e.exception_messages):
                if runs:
                    break   # a later run came back empty; keep the one that rigged
                await _skip(sc, "SkinToken returned an empty skinning prediction (rigid object)", dense or src)
                sc.set_metrics(skintoken_error=str(e)[:500])
                return
            raise
        rigged = _locate_output(sc, ComfyClient.texts_of(entry, "show"))
        copied = sc.copy_in(rigged, f"rig_try{attempt}.glb")
        missing = await _missing_parts(sc, copied, f"rig_try{attempt}")
        runs.append({"missing": missing, "joints": glb_joint_count(copied), "file": copied, "entry": entry})
        if missing == 0:
            break
    best = pick_run(runs)
    best_file, entry = best["file"], best["entry"]
    sc.set_metrics(rig_runs=[{"missing": r["missing"], "joints": r["joints"]} for r in runs])
    faces_text = ComfyClient.texts_of(entry, "faces")
    raw_glb = sc.copy_in(best_file, "rig_raw.glb")
    rig_glb = sc.dir / "rig.glb"
    try:
        # Repair weights: unweighted vertices inherit the nearest weighted vertex, 4 influences max, normalised.
        # It also restores what the rigger drops: texture coordinates, the material and the size cleanup set.
        # The Mixamo template's names are wrong on real rigs; rig_fix renames humanoid bones by geometry.
        fix_report = sc.dir / "rig_fix.json"
        skeleton = "humanoid" if template == TEMPLATES["mixamo"] else "other"
        with steptime.part(sc, "rig_fix"):
            await sc.blender("rig_fix.py", [raw_glb, rig_glb, "--reference", src, "--report", fix_report, "--skeleton", skeleton],
                             log_name="rig_fix.log", timeout=sc.settings.blender_timeout_seconds)
        if fix_report.is_file():
            rep = json.loads(fix_report.read_text(encoding="utf-8")) or {}
            ref, names = rep.get("reference") or {}, rep.get("bone_names") or {}
            if "stray_weights" in rep:
                sc.set_metrics(weights_fix=WEIGHTS_FIX, stray_weights=int((rep.get("stray_weights") or {}).get("verts") or 0))
            sc.set_metrics(rig_restore={"ok": bool(ref.get("ok")), "uvs": ref.get("uvs"), "scale_factor": ref.get("scale_factor"),
                                        "size_m": ref.get("size_after_m"), "reason": ref.get("reason"),
                                        "bone_names": {"count": int(names.get("renamed") or 0),
                                                       "corrected": bool(names) and not names.get("skipped_reason"),
                                                       "left_is": names.get("left_is"), "reason": names.get("skipped_reason")}})
    except Exception as e:  # noqa: BLE001
        sc.set_metrics(rig_fix_error=str(e)[:500])
    fault = _role_fault(sc.dir / "rig_fix.json")
    if fault:
        raise ValueError(fault)
    if not rig_glb.is_file():
        rig_glb = raw_glb
    cut = full_rig = None
    if dense is not None:
        full_rig = sc.dir / "rig_full.glb"
        with steptime.part(sc, "full_mesh"):
            await asyncio.to_thread(proxyrig.graft, dense, rig_glb, full_rig)
        sc.register("rig_full", full_rig)
    if template == TEMPLATES["mixamo"]:
        if full_rig is None:
            await steptime.run(sc, "joins", _joins(sc, rig_glb, params))
        else:  # parted on the full mesh, so the light copy made from it has the same shape
            start = time.monotonic()
            await steptime.run(sc, "joins", _joins(sc, full_rig, params))
            _proxy_note(sc, joins_seconds=round(time.monotonic() - start, 1))
            joins = sc.version.metrics.get("joins") or {}
            if joins.get("error"):
                _proxy_note(sc, joins_note="Legs joined by the 3D build were not parted on the full model.")
            elif joins.get("legs_parted"):
                await _proxy(sc, full_rig, rig_glb)
        await steptime.run(sc, "leg_skin", _leg_skin(sc, rig_glb, params))
        await steptime.run(sc, "limb_joins", _limb_joins(sc, rig_glb))
        start = time.monotonic()
        cut = await steptime.run(sc, "separate_joined", _separate_joined(sc, src, rig_glb, full_rig))  # then the shoulder skin pass, after any cut
        if full_rig is not None:
            _proxy_note(sc, separate_seconds=round(time.monotonic() - start, 1))
        await steptime.run(sc, "fingers", _fingers(sc, rig_glb, params))
        await steptime.run(sc, "finger_rigid", _finger_rigid(sc, rig_glb, params))
        await steptime.run(sc, "palm_down", _palm_down(sc, rig_glb, params))
        turned = sc.dir / "rig_before_palm_down.glb"
        if full_rig is not None and turned.is_file():
            sc.register("rig_pre_palm", turned)
        await steptime.run(sc, "hand_skin", _hand_skin(sc, rig_glb))
        await steptime.run(sc, "sleeve_skin", _sleeve_skin(sc, rig_glb))
        await steptime.run(sc, "stretch_skin", _stretch_skin(sc, rig_glb))
        await steptime.run(sc, "eye_skin", _eye_skin(sc, rig_glb))
        carry_points_to_rig(sc, rig_glb)  # before the passes that read the placed points
        await steptime.run(sc, "worn_region", _worn_region(sc, rig_glb, params))
    sc.register("glb", rig_glb)
    link_textures(sc)
    await _cut_pictures(sc, cut)
    sc.set_metrics(rigid=False, elapsed_seconds=entry.get("elapsed_seconds"), faces_rigged=int(faces_text[0]) if faces_text and str(faces_text[0]).isdigit() else None,
                   template=template)
    await steptime.run(sc, "inspect", _inspect(sc, rig_glb, bend_test))
    await steptime.run(sc, "hitboxes", fit_hitboxes(sc, rig_glb, hp))
    await steptime.run(sc, "animate", _animate(sc, rig_glb, params))
    await steptime.run(sc, "skin_stretch", _skin_stretch(sc))
    await steptime.run(sc, "judge", judge(sc))


_MISSING_UNKNOWN = 999   # sorts a run whose body-plan check failed after every run that was checked


def pick_run(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """The run to keep: fewest missing body-plan parts, then most joints; a run whose check failed counts as the most
    missing. Ties keep the earlier run."""
    return min(runs, key=lambda r: (_MISSING_UNKNOWN if r["missing"] is None else r["missing"], -r["joints"]))


async def _missing_parts(sc: StageContext, glb: Path, name: str) -> int | None:
    """Body-plan parts the raw rig lacks: hitboxes.py's detailed classification (the same regions and expected parts
    the hit boxes use), run in Blender on this one file. 0 for a category without a body plan (no check). None when
    the check could not run, which counts as missing parts for choosing between runs."""
    if sc.asset.category not in HITBOX_CATEGORIES:
        return 0
    out = sc.dir / f"{name}_parts.json"
    try:
        await sc.blender("hitboxes.py", [glb, out, "--category", sc.asset.category, "--mode", "detailed", "--fit", "normal"],
                         log_name=f"{name}_parts.log", timeout=sc.settings.blender_timeout_seconds)
        return len((json.loads(out.read_text()) or {}).get("missing") or [])
    except Exception:  # noqa: BLE001
        return None


def glb_joint_count(path: Path) -> int:
    """Joints in the largest skin of a GLB file, read from its JSON chunk (no Blender). 0 when the file is not a
    readable GLB, so an unreadable run is never preferred."""
    try:
        data = path.read_bytes()
        if data[:4] != b"glTF" or data[16:20] != b"JSON":
            return 0
        doc = json.loads(data[20:20 + int.from_bytes(data[12:16], "little")].decode("utf-8"))
        return max((len(s.get("joints") or []) for s in doc.get("skins") or []), default=0)
    except (OSError, ValueError, AttributeError, TypeError):
        return 0


def _locate_output(sc: StageContext, paths: list[str]) -> Path:
    client = sc.client()
    out_dir = client.output_dir.resolve() if client.output_dir is not None else None
    for p in paths:
        cand = Path(str(p).strip())
        if out_dir is None:
            continue
        # SkinToken reports absolute or output-relative paths; either way the file must sit inside ComfyUI's
        # output folder, never anywhere else on disk.
        full = (cand if cand.is_absolute() else out_dir / cand).resolve()
        try:
            full.relative_to(out_dir)
        except ValueError:
            continue
        if full.is_file():
            return full
    if client.output_dir is not None:
        matches = sorted(client.output_dir.glob(sc.prefix("rig") + "*.glb"), key=lambda q: q.stat().st_mtime)
        if matches:
            return matches[-1]
    raise FileNotFoundError(f"rigged GLB not found; SkinToken reported {paths!r}")


async def _inspect(sc: StageContext, rig_glb: Path, bend_test: bool) -> None:
    info_dir = sc.dir / "rig_info"
    try:
        sc.progress(0.6, "rig inspection render")
        await sc.blender("rig_info.py", [rig_glb, info_dir, "35,90" if bend_test else "35"], log_name="rig_info.log", timeout=sc.settings.blender_timeout_seconds)
        info = json.loads((info_dir / "rig_info.json").read_text())
        sc.register("rig_info", info_dir / "rig_info.json")
        for key, fname in (info.get("renders") or {}).items():
            sc.register(key, info_dir / fname)
        bones_png = await in_thread(overlay_bones, info_dir)
        if bones_png:
            sc.register("bones", bones_png)
        strip_paths = [info_dir / f for f in [bones_png.name if bones_png else "rest.png"] + [fn for k, fn in (info.get("renders") or {}).items() if k != "rest"] if (info_dir / f).is_file()]
        if strip_paths:
            sc.register("bend_strip", await in_thread(contact_sheet, strip_paths, sc.dir / "bend_strip.png", cell=384, columns=len(strip_paths),
                                                      labels=[_bend_label(p.stem) for p in strip_paths]))
        sc.set_metrics(bones=info.get("bones"), bone_names=info.get("bone_names"), roots=info.get("roots"),
                       weight_coverage=round(float(info.get("weight_coverage", 0.0)), 4), max_influences=info.get("max_influences"),
                       unnormalised_verts=info.get("unnormalised_verts"), bent=info.get("bent"))
    except Exception as e:
        sc.set_metrics(rig_info_error=str(e)[:500])


async def fit_hitboxes(sc: StageContext, rig_glb: Path, hp: dict[str, Any]) -> None:
    """Run hitboxes.py on the rigged GLB: hitboxes.json (registered as "hitboxes") and metrics.hitboxes. A failure
    leaves the rig version usable and is reported by the hitbox_fit check."""
    if sc.asset.category not in HITBOX_CATEGORIES:
        return
    out = sc.dir / "hitboxes.json"
    args: list[Any] = [rig_glb, out, "--category", sc.asset.category, "--mode", hp["hitboxes"], "--fit", hp["hitbox_fit"]]
    if hp.get("hitbox_regions"):
        args += ["--regions", ",".join(hp["hitbox_regions"])]
    try:
        sc.progress(0.7, "fitting the hit boxes")
        await sc.blender("hitboxes.py", args, log_name="hitboxes.log", timeout=sc.settings.blender_timeout_seconds)
        doc = json.loads(out.read_text())
        sc.register("hitboxes", out)
        sc.set_metrics(hitboxes=hitbox_summary(doc), hitbox_error=None)
    except Exception as e:  # noqa: BLE001
        sc.set_metrics(hitboxes={"count": 0, "mode": hp["hitboxes"], "fit": hp["hitbox_fit"], "failed": True},
                       hitbox_error=str(e)[:500])


def only_hitbox_change(parent_params: dict[str, Any], params: dict[str, Any]) -> bool:
    """True when the Adjust changes at least one hit-box knob and nothing else. An empty change (a plain "Try
    again") still rigs again."""
    changed = {k for k, v in params.items() if parent_params.get(k) != v}
    return bool(changed) and changed <= set(HITBOX_PARAMS)


# The knobs that only change the moves: with nothing else changed, the skeleton is reused and only the moves are
# made again (procanim, retarget, the strip), as the hit-box re-fit does for hit boxes.
MOVES_PARAMS = ("added_moves", "removed_moves", "moves", "clips_source", "move_size", "move_speed", "motion", "springs",
                "idle_source", "head_sway", "arm_pose", "neutral_pose", "hand_pose", "finger_curl")
# anim_body and hair_bind exist only when the hair comes from the library (hair_bind below); with today's hair the
# keys are never present, so listing them changes nothing there.
ANIM_FILES = ("anim_glb", "anim_clips", "anim_report", "anim_retarget", "anim_strip", "springs", "springs_found", "springs_report",
              "anim_body", "hair_bind")
_ANIM_METRICS = ("clips", "missing_clips", "library_clips", "procedural_clips", "clips_source", "library_skipped", "library_missing",
                 "retarget_error", "retarget_seconds", "retarget", "anim_error", "anim_kind", "legs_moved", "legs_total", "wings_found", "walk_probe",
                 "moves", "clips_library", "added_moves_missing", "added_moves_reasons", "springs", "hair_bind")
# What a carried rig makes again because the cut changed it: the rig's renders, hit boxes, moves and the measures
# taken on them. Everything else (skeleton, fingers, palm-down, stiff parts, weights away from the cut) is the donor's.
_CARRY_REDONE_FILES = HITBOX_FILES + ANIM_FILES + ("rig_info", "bones", "bend_strip", "skin_stretch")
_CARRY_REDONE_METRICS = _ANIM_METRICS + ("limb_joins", "skin_stretch", "hitboxes", "hitbox_error", "bent", "retextured_of",
                                         "retexture_from", "retexture_why", "rig_method")
KEEP_MARKER = "_keep_when_done"
# Sent by "Try again" on a rig (StagePanel): the person asked for a new rig, so a painted clean-up does not reuse one.
# Never stored on the version (pipeline.run_stage keeps it out of the version's settings).
FRESH_ATTEMPT = "fresh_attempt"


def reuse_change(parent_params: dict[str, Any], params: dict[str, Any]) -> set[str] | None:
    """{"hitboxes", "moves"} parts an Adjust changes when it changes only hit-box and moves knobs, else None (rig
    again). An empty change still rigs again."""
    changed = {k for k, v in params.items() if k != KEEP_MARKER and parent_params.get(k) != v}
    if not changed or not changed <= set(HITBOX_PARAMS) | set(MOVES_PARAMS):
        return None
    return ({"hitboxes"} if changed & set(HITBOX_PARAMS) else set()) | ({"moves"} if changed & set(MOVES_PARAMS) else set())


# The version of the weight clean-up (blender/rig_fix.py). 2 releases influences from a bone far across the body (a
# fingertip tied to a toe bone), which pulled hands into spikes in motion. A rig cleaned by an older version is
# cleaned again the next time it is reused, so characters made before the fix get it without being rigged again.
WEIGHTS_FIX = 2


def needs_weights_fix(metrics: dict[str, Any] | None) -> bool:
    m = metrics or {}
    return not m.get("rigid") and int(m.get("weights_fix") or 0) < WEIGHTS_FIX


async def _fix_weights_again(sc: StageContext, rig_glb: Path) -> None:
    """Run the current weight clean-up on a reused rig, in place. A failure keeps the rig as it was."""
    out, report = sc.dir / "rig_refixed.glb", sc.dir / "rig_fix_again.json"
    try:
        await sc.blender("rig_fix.py", [rig_glb, out, "--report", report, "--weights-only"], log_name="rig_fix_again.log",
                         timeout=sc.settings.blender_timeout_seconds)
        rep = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
        if out.is_file() and out.stat().st_size > 0:
            shutil.move(str(out), str(rig_glb))
            sc.set_metrics(weights_fix=WEIGHTS_FIX, stray_weights=int((rep.get("stray_weights") or {}).get("verts") or 0), weights_fixed_again=True)
            await _hand_skin(sc, rig_glb)  # the clean-up may have moved hand weight back to the forearm
            await _sleeve_skin(sc, rig_glb)  # the clean-up gave the sleeve its first weights back
            await _stretch_skin(sc, rig_glb)  # and brought back the steep weight changes
            await _eye_skin(sc, rig_glb)  # separate eyes follow the head alone
    except Exception as e:  # noqa: BLE001
        sc.set_metrics(weights_fix_error=str(e)[:300])


def _reuse_parent(sc: StageContext, parent: Any, skip: tuple[str, ...] = HITBOX_FILES, skip_metrics: tuple[str, ...] = ()) -> Path | None:
    """Copy the parent rig version's files (all but `skip`, by default its hit boxes) into this version at the same
    relative paths and carry its metrics over, so deleting the parent later cannot break this version. -> the copied
    rig GLB."""
    redo.adopt(sc, parent)
    parent_dir = library.version_dir(sc.asset, parent, sc.settings, create=False).resolve()
    for key in list(parent.files):
        if key in skip:
            continue
        src = library.version_file(parent, key, sc.settings)
        if src is None:
            continue
        src = Path(src).resolve()
        try:
            rel = src.relative_to(parent_dir)
        except ValueError:
            rel = Path(src.name)
        dest = sc.dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src != dest.resolve():
            shutil.copy2(src, dest)
        sc.register(key, dest)
    for key, kept in (("glb", "glb_proxy"), ("anim_glb", "anim_proxy")):
        # A dense rig's passes run on the light copy; judge puts the full mesh back.
        if sc.file(key) is not None and sc.file(kept) is not None:
            shutil.copyfile(sc.file(kept), sc.file(key))
    carried = {k: v for k, v in (parent.metrics or {}).items() if k not in _RUN_METRICS and k not in skip_metrics}
    sc.set_metrics(**carried, refit_of=parent.id)
    glb = sc.file("glb")
    return Path(glb) if glb is not None else None


async def reuse(sc: StageContext, parent: Any, params: dict[str, Any], parts: set[str]) -> bool:
    """Re-fit the hit boxes and/or make the moves again on the parent's skeleton (no SkinToken). False when the
    parent has no rig to reuse; the caller then rigs again. With the keep marker (POST /api/assets/{aid}/moves) the
    new version is kept when its moves were made, as the person expects after "Add them"."""
    if parent is None or parent.stage != "rig" or (parent.metrics or {}).get("rigid"):
        return False
    if "hitboxes" in parts and sc.asset.category not in HITBOX_CATEGORIES:
        parts = parts - {"hitboxes"}
        if not parts:
            return False
    if library.version_file(parent, "glb", sc.settings) is None:
        return False
    # A rig cleaned by an older version of the weight clean-up is cleaned again, and its moves are then made again
    # too (the animated file carries the weights).
    refix = needs_weights_fix(parent.metrics)
    if refix:
        parts = parts | {"moves"}
    sc.progress(0.05, "making the moves again" if "moves" in parts else "fitting the hit boxes")
    skip = (HITBOX_FILES if "hitboxes" in parts else ()) + (ANIM_FILES if "moves" in parts else ())
    rig_glb = _reuse_parent(sc, parent, skip, _ANIM_METRICS if "moves" in parts else ())
    if rig_glb is None:
        return False
    await _rig_base(sc, parent, rig_glb, params, refix=refix, moves="moves" in parts)
    if "hitboxes" in parts:
        hp = hitbox_params(sc.platform, params)
        sc.set_params(**hp)
        await fit_hitboxes(sc, rig_glb, hp)
    if "moves" in parts:
        sc.set_metrics(remade_moves_of=parent.id)
        await _animate(sc, rig_glb, params)
    await judge(sc)
    m = sc.version.metrics
    if params.get(KEEP_MARKER) and parent.selected and not m.get("anim_error") and not m.get("retarget_error") and m.get("clips"):
        from .. import pipeline

        pipeline.select(sc.db, sc.version)
    return True


async def _rig_base(sc: StageContext, parent: Any, rig_glb: Path, params: dict[str, Any], refix: bool, moves: bool) -> None:
    """The rig GLB a reused version starts from, when the weight clean-up or the moves are due (WP-69 review): restore the
    parent's pre-pass rig if the parent applied the stiff pass, run the clean-up if refix is due, then apply the current
    stiff points. Nothing is due: the rig stays the parent's."""
    if not (refix or moves):
        return
    await _moves_base(sc, parent, rig_glb, refix)
    points = record_stiff_points(sc)
    if points:
        await _worn_region(sc, rig_glb, params, points)


async def _moves_base(sc: StageContext, parent: Any, rig_glb: Path, refix: bool) -> None:
    """Make the rig GLB a moves rerun starts from (WP-69 reuse). When the parent applied the stiff pass (its pre-pass
    copy exists), the copy is restored first, so the pass is gone unless the current points apply it again. Then the
    weight clean-up runs on that base when refix is due (it is not overwritten afterwards). In place."""
    parent_dir = library.version_dir(sc.asset, parent, sc.settings, create=False)
    pre = parent_dir / "rig_before_worn_region.glb"
    if pre.is_file():
        shutil.copy2(pre, rig_glb)
    if refix:
        sc.progress(0.08, "cleaning up the skin weights")
        await _fix_weights_again(sc, rig_glb)


async def refit(sc: StageContext, parent: Any, params: dict[str, Any]) -> bool:
    """Re-fit only the hit boxes on the parent's rigged files. False when the parent has no rig to reuse; the caller
    then rigs again."""
    if parent is None or parent.stage != "rig" or (parent.metrics or {}).get("rigid") or sc.asset.category not in HITBOX_CATEGORIES:
        return False
    if library.version_file(parent, "glb", sc.settings) is None:
        return False
    sc.progress(0.05, "fitting the hit boxes")
    rig_glb = _reuse_parent(sc, parent)
    if rig_glb is None:
        return False
    hp = hitbox_params(sc.platform, params)
    sc.set_params(**hp)
    await fit_hitboxes(sc, rig_glb, hp)
    await judge(sc)
    return True


CLIPS_SOURCES = ("auto", "library", "procedural")


def clips_source(params: dict[str, Any]) -> str:
    """The clips_source knob with its default: auto. Unknown values fall back to auto."""
    v = str(params.get("clips_source") or "auto").strip().lower()
    return v if v in CLIPS_SOURCES else "auto"


def library_file(path: Path | str | None) -> Path | None:
    """The file retarget.py loads for a configured clip library. config.yaml names the Unity FBX; the same download
    carries a glTF copy (the Godot or Unreal-Godot folder) that Blender reads faster and with the bone axes intact,
    so that is preferred. -> None when nothing usable is on disk."""
    if not path:
        return None
    p = Path(path)
    if p.suffix.lower() == ".glb" and p.is_file():
        return p
    root = p.parent
    for anc in list(p.parents)[:4]:
        if (anc / "License.txt").is_file():
            root = anc
            break
    if root.is_dir():
        # The pack's own file, not a spare mannequin (pack 2 also has a Female Mannequin GLB with no moves).
        glbs = sorted(root.rglob("*.glb"), key=lambda q: (0 if "godot" in str(q).lower() else 1, "mannequin" in str(q).lower(), len(str(q))))
        if glbs:
            return glbs[0]
    return p if p.is_file() else None


def library_rows(category: dict[str, Any], moves: Any) -> list[dict[str, Any]]:
    """The category's library_clips, narrowed to the moves knob when it is set (a row is made when its `move` is
    one of the chosen moves)."""
    rows = [r for r in (category.get("library_clips") or []) if isinstance(r, dict) and r.get("name")]
    if moves is None:
        return rows
    chosen = {str(m).strip().lower() for m in (moves if isinstance(moves, (list, tuple)) else str(moves).split(","))}
    return [r for r in rows if str(r.get("move") or r["name"]).lower() in chosen]


def use_library(sc: StageContext, params: dict[str, Any]) -> tuple[bool, str | None]:
    """(retarget library clips?, reason when not). Humanoids only (Mixamo-named skeleton), the knob not set to
    built-in moves, a configured library on disk."""
    if clips_source(params) == "procedural":
        return False, "built-in moves chosen"
    if sc.category.get("rig_engine") != "skintoken_mixamo" or not sc.category.get("library_clips"):
        return False, "library clips are for human-shaped skeletons"
    lib_id = params.get("clips_library") or "ual1"
    if lib_id == "none":
        return False, "no clip library chosen"
    if library_file((sc.settings.clips_libraries or {}).get(lib_id)) is None:
        return False, f"clip library {lib_id} not found on disk"
    return True, None


def library_missing_of(sc: StageContext, params: dict[str, Any]) -> list[str] | None:
    """[the chosen library id] when a humanoid asked for its clip library and the file is not on disk, else None.
    Only humanoids get the warning: a non-humanoid, built-in moves and "no library" are not a missing library."""
    if clips_source(params) == "procedural" or sc.category.get("rig_engine") != "skintoken_mixamo" or not sc.category.get("library_clips"):
        return None
    lib_id = params.get("clips_library") or "ual1"
    if lib_id == "none" or library_file((sc.settings.clips_libraries or {}).get(lib_id)) is not None:
        return None
    return [lib_id]


def chosen_moves_of(category: dict[str, Any], params: dict[str, Any]) -> Any:
    """The moves knob as the person chose it, or None. A stored value equal to the category's own clip list is the
    default the stage wrote back into the params, not a choice: it must not narrow the library moves (an Adjust
    inherits the parent's params, and reading it as a choice dropped jump, crouch, roll and interact)."""
    v = params.get("moves")
    if v is None:
        return None
    default = category.get("clips")
    if isinstance(v, (list, tuple)) and isinstance(default, (list, tuple)) and list(v) == list(default):
        return None
    return v


def gait_arm_pose(params: dict[str, Any]) -> str:
    """The arm_pose setting (close, relaxed or open; relaxed when empty). Unknown values raise ValueError."""
    from ..blender import gait

    return gait.arm_pose_choice(params.get("arm_pose"))


def gait_hand_pose(params: dict[str, Any]) -> str:
    """The hand_pose setting (open, relaxed or fist; relaxed when empty). Unknown values raise ValueError (WP-76)."""
    from ..blender import gait

    return gait.hand_pose_choice(params.get("hand_pose"))


def gait_finger_curl(params: dict[str, Any]) -> float:
    """The finger_curl setting (0 to 1.5; 1 when empty). Out-of-range values raise ValueError (WP-76)."""
    from ..blender import gait

    return gait.finger_curl_amount(params.get("finger_curl"))


async def _grip_guard(sc: StageContext, anim_glb: Path, moves: Any, params: dict[str, Any], chosen_moves: Any,
                      build_args) -> None:
    """The attack-grip guard (grip_guard.py): measure the built-in attack's hands with the skin-stretch measure, and when
    the share reaches the bar, rebuild the attack with a smaller grip until it clears the bar or the floor is reached.
    Only built-in attacks are guarded: when the library's attack replaces it at the retarget, nothing here reaches the
    shipped clip, so the guard does not run. Never raises; the step records what it did in hand_grip_guard."""
    from .. import moves as moves_mod

    rec: dict[str, Any] = {"bar": grip_guard.GRIP_BAR, "steps": list(grip_guard.GRIP_STEPS), "grip_scale": grip_guard.DEFAULT_SCALE}
    t0 = time.monotonic()
    names = None if moves is None else (list(moves) if isinstance(moves, (list, tuple)) else str(moves).split(","))
    try:
        if names is not None and "attack" not in names:
            rec["skipped"] = "no attack clip in this build"
            return
        ok, _ = use_library(sc, params)
        if ok and any(r.get("move") == "attack" for r in moves_mod.move_rows(sc.category, params, chosen_moves)):
            rec["skipped"] = "the library attack replaces the built-in one"
            return
        work = sc.dir / "grip_guard"
        work.mkdir(exist_ok=True)

        async def hands_share(glb: Path, tag: str) -> float | None:
            out = work / f"{tag}_stretch.json"
            await sc.blender("skin_stretch.py", [glb, out, "--clips", "attack"], log_name=f"grip_guard_{tag}.log",
                             timeout=sc.settings.blender_timeout_seconds)
            hands = (json.loads(out.read_text(encoding="utf-8")).get("clips", {}).get("attack", {})
                     .get("regions", {}).get("hands") or {})
            return hands.get("over_share")

        first = await hands_share(anim_glb, "default")
        rec["default_share"] = first
        trials: list[tuple[float, float | None]] = []
        for scale in grip_guard.trial_scales(first):
            trial = work / f"attack_{scale:g}.glb"
            await sc.blender("procanim.py", build_args(trial, "attack", scale), log_name=f"grip_guard_build_{scale:g}.log",
                             timeout=sc.settings.blender_timeout_seconds)
            share = await hands_share(trial, f"attack_{scale:g}")
            trials.append((scale, share))
            if share is None or share < grip_guard.GRIP_BAR:
                break  # the first step under the bar is kept; the smaller grips are not built
        chosen, warning = grip_guard.choose(trials)
        rec.update(trials=[{"grip_scale": s, "hands_over_share": v} for s, v in trials], grip_scale=chosen, warning=warning)
        if chosen != grip_guard.DEFAULT_SCALE:
            # The whole move set is rebuilt at the chosen grip; only the attack differs from the default build.
            await sc.blender("procanim.py", build_args(anim_glb, clips_for(moves), chosen), log_name="procanim.log",
                             timeout=sc.settings.blender_timeout_seconds)
        sc.set_params(grip_scale=chosen)
    except Exception as e:  # noqa: BLE001
        rec["error"] = str(e)[:300]
    finally:
        rec["seconds"] = round(time.monotonic() - t0, 2)
        sc.set_metrics(hand_grip_guard=rec)


def clips_for(moves: Any) -> str | None:
    """The --clips argument for the moves list the build uses (None when the build takes every clip)."""
    if moves is None:
        return None
    return (",".join(moves) if isinstance(moves, (list, tuple)) else str(moves)) or "none"


async def _animate(sc: StageContext, rig_glb: Path, params: dict[str, Any] | None = None) -> None:
    """The moves: procedural clips per category (motion and moves: G30, G31), then for humanoids the hand-made CC0
    library clips retargeted onto the skeleton (retarget.py; clips_source auto or library), which replace the
    procedural clips of the same name. The procedural clips stay as the fallback and for every non-humanoid. Then a
    rendered strip of the final clips. File names: anim.glb, anim_clips.json, anim_anim.json (and
    anim_retarget.json when the library ran)."""
    params = dict(params or {})
    from .. import moves as moves_mod

    params["idle_source"] = moves_mod.resolve_idle_source(params, getattr(getattr(sc, "parent", None), "stage", None))
    anim_glb = sc.dir / "anim.glb"
    await _carry_glow(sc, [rig_glb])  # before the moves are made, so anim.glb is built from the rig with its glow
    motion = params.get("motion") or sc.category.get("motion")
    chosen_moves = chosen_moves_of(sc.category, params)
    moves = chosen_moves if chosen_moves is not None else sc.category.get("clips")
    clips_arg = (",".join(moves) if isinstance(moves, (list, tuple)) else str(moves)) if moves is not None else None
    arm_pose = gait_arm_pose(params)
    hand_pose, finger_curl = gait_hand_pose(params), gait_finger_curl(params)

    def build_args(out_glb: Path, clips: str | None, grip: float) -> list[Any]:
        args: list[Any] = [rig_glb, out_glb, 24]
        if motion:
            args += ["--motion", str(motion)]
        if clips is not None:
            args += ["--clips", clips or "none"]
        if params.get("move_size"):
            args += ["--size", str(params["move_size"])]
        if params.get("move_speed"):
            args += ["--speed", str(params["move_speed"])]
        args += ["--arm-pose", arm_pose]
        args += ["--hand-pose", hand_pose, "--finger-curl", f"{finger_curl:g}"]  # WP-76: the resting hand in every built-in clip
        if grip != grip_guard.DEFAULT_SCALE:  # the guard's rebuild only; the default build keeps its arguments
            args += ["--grip-scale", f"{grip:g}"]
        if params.get("neutral_pose"):  # D9: one still frame of the stand-still arm angle (procanim ignores it off a humanoid)
            args += ["--neutral-pose"]
        return args

    args = build_args(anim_glb, clips_arg, grip_guard.DEFAULT_SCALE)
    sc.set_params(motion=motion, moves=list(moves) if isinstance(moves, (list, tuple)) else moves, clips_source=clips_source(params),
                  idle_source=params["idle_source"], arm_pose=arm_pose, hand_pose=hand_pose, finger_curl=finger_curl)
    try:
        sc.progress(0.75, "making the moves")
        await sc.blender("procanim.py", args, log_name="procanim.log", timeout=sc.settings.blender_timeout_seconds)
        report_path, clips_path = sc.dir / "anim_anim.json", sc.dir / "anim_clips.json"
        if not anim_glb.is_file():
            # F14: Blender exits 0 when the script stops on an error, so a missing anim.glb is the only sign of it.
            # Every chosen move is then missing, so the step's clips check names them.
            sc.set_metrics(clips=[], missing_clips=list(moves) if isinstance(moves, (list, tuple)) else [])
            raise RuntimeError("the moves script stopped before writing anim.glb: " + _log_error(sc.dir / "procanim.log"))
        await _grip_guard(sc, anim_glb, moves, params, chosen_moves, build_args)
        sc.register("anim_glb", anim_glb)
        await _carry_glow(sc, [anim_glb])
        if clips_path.is_file():
            sc.register("anim_clips", clips_path)
        if report_path.is_file():
            sc.register("anim_report", report_path)
            rep = json.loads(report_path.read_text())
            sc.set_metrics(anim_kind=rep.get("kind"), motion=rep.get("motion"), clips=rep.get("clips"),
                           missing_clips=rep.get("missing_clips"), legs_moved=rep.get("legs_moved"),
                           legs_total=rep.get("legs_total"), wings_found=rep.get("wings_found"), walk_probe=rep.get("walk_probe"),
                           clips_source="procedural", library_clips=[], procedural_clips=list(rep.get("clips") or []),
                           hand_fingers=[len(h.get("fingers") or []) for h in (rep.get("hands") or [])])  # WP-76: finger chains per hand (0 = one-lump)
        await _retarget(sc, anim_glb, params, chosen_moves)
        await _creature_clips(sc, anim_glb, params, chosen_moves)
        await _after_moves(sc, anim_glb, params)
    except Exception as e:
        sc.set_metrics(anim_error=str(e)[:500])


def _log_error(log: Path) -> str:
    """The end of the last Python traceback in a Blender log (its last 3 lines), or a note that there is none."""
    from ..tools import traceback_tail

    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "no log"
    return traceback_tail(text) or "no error in the log"


async def _after_moves(sc: StageContext, anim_glb: Path, params: dict[str, Any]) -> None:
    """After the moves: the library hair joins the skeleton (only when the hair comes from the library), the spring
    bones, then the rendered strip. Raises like the rest of _animate (the caller records anim_error)."""
    await hair_bind(sc, anim_glb)
    await _springs(sc, anim_glb, params)
    await _strip(sc, anim_glb)


def _bend_label(stem: str) -> str:
    """The words under a picture of the bend strip: the skeleton, then each bend in degrees."""
    if stem.startswith("bend_") and stem[5:].isdigit():
        return f"Bent {stem[5:]} degrees"
    return "Skeleton" if stem in ("bones", "rest") else stem.replace("_", " ").capitalize()


async def _strip(sc: StageContext, anim_glb: Path) -> None:
    """The rendered strip of the final clips (anim_strip)."""
    if not (sc.version.metrics.get("clips") or []):
        return
    sc.progress(0.88, "render clip strip")
    frames_dir = sc.dir / "anim_frames"
    await sc.blender("render_anim.py", [anim_glb, frames_dir, 6, 256], log_name="render_anim.log", timeout=sc.settings.blender_timeout_seconds)
    frames = json.loads((frames_dir / "frames.json").read_text())
    paths, labels = [], []
    for clip, files in (frames.get("clips") or {}).items():
        for i, f in enumerate(files):
            paths.append(frames_dir / f)
            labels.append(f"{move_label(clip)}, frame {i + 1}")
    if paths:
        strip = await in_thread(contact_sheet, paths, sc.dir / "anim_strip.png", cell=256, columns=frames.get("frames", 6), labels=labels)
        sc.register("anim_strip", strip)


# --- Hair from the library (docs/HAIR-LIBRARY-PLAN.md section 6) ----------------------------------------------------
# Everything below runs only when the clean-up version on the lineage attached a library hairstyle
# (metrics.hair_library.attached and its hair_mesh file). With today's hair none of it is reached.

HAIR_OBJECT = "VGAC_Hair"
HAIR_BOUND_MIN = 0.999


def library_hair(sc: Any) -> dict[str, Any] | None:
    """{mesh: hair_mesh.npz, parts: hair_parts.json or None, prep_glb, metrics} when the clean-up version on the
    lineage attached library hair; None otherwise (today's hair)."""
    prep_v = sc.stage_version("prep") if hasattr(sc, "stage_version") else None
    if prep_v is None:
        return None
    hl = (prep_v.metrics or {}).get("hair_library") or {}
    if not hl.get("attached"):
        return None
    mesh = library.version_file(prep_v, "hair_mesh", sc.settings)
    if mesh is None:
        return None
    return {"mesh": Path(mesh), "parts": library.version_file(prep_v, "hair_parts", sc.settings),
            "prep_glb": library.version_file(prep_v, "glb", sc.settings), "metrics": hl,
            "body_glb_hash": (prep_v.metrics or {}).get("body_glb_hash"), "prep_version": prep_v}


def hair_bind_metrics(rep: dict[str, Any] | None, seconds: float | None = None, error: str | None = None) -> dict[str, Any]:
    """metrics.hair_bind from hairbind.py's report."""
    r = rep or {}
    return {"ok": bool(r.get("ok")) and not error, "verts": int(r.get("verts") or 0), "rest_share": r.get("rest_share"),
            "nape_blend_verts": int(r.get("nape_blend_verts") or 0), "groups": len(r.get("groups") or []),
            "bound_share": r.get("bound_share"), "follow_error_m": r.get("follow_error_m"), "seconds": seconds,
            "error": (error or r.get("error") or "")[:300] or None}


async def hair_bind(sc: StageContext, anim_glb: Path) -> None:
    """Join the library hair to the skeleton (blender/hairbind.py), between the moves and the spring bones. anim.glb
    is kept first as the version file anim_body (what the donor path starts from), then written again with the
    VGAC_Hair object in it. Does nothing (no files, no metrics) when the hair is not from the library. A failure keeps
    the body-only anim.glb and records metrics.hair_bind.error."""
    lib = library_hair(sc)
    if lib is None or not anim_glb.is_file():
        return
    body = sc.dir / "anim_body.glb"
    if anim_glb.resolve() != body.resolve():
        shutil.copy2(anim_glb, body)
    sc.register("anim_body", body)
    out, rep_path = sc.dir / "hair_bind_out.glb", sc.dir / "hair_bind.json"
    args: list[Any] = [anim_glb, out, "--hair-mesh", lib["mesh"], "--report", rep_path]
    if lib.get("prep_glb") is not None:
        args += ["--reference", lib["prep_glb"]]
    t0 = time.monotonic()
    sc.progress(0.85, "fitting the hair to the skeleton")
    try:
        await sc.blender("hairbind.py", args, log_name="hairbind.log", timeout=sc.settings.blender_timeout_seconds)
        rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else {}
        if rep.get("ok") and out.is_file() and out.stat().st_size > 0:
            shutil.move(str(out), str(anim_glb))
            sc.register("hair_bind", rep_path)
        sc.set_metrics(hair_bind=hair_bind_metrics(rep, round(time.monotonic() - t0, 2)))
    except Exception as e:  # noqa: BLE001
        rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else {}
        sc.set_metrics(hair_bind=hair_bind_metrics(rep, round(time.monotonic() - t0, 2), error=str(e)))


def hair_bound_check(m: dict[str, Any]) -> dict[str, Any] | None:
    """hair_bound (warn): the share of the library hair's vertices following the skeleton, against 1.0. vars
    groups_swaying (spring chains made on the hair's hanging groups) and rest_on_head. None without library hair."""
    hb = m.get("hair_bind")
    if not hb:
        return None
    share = float(hb.get("bound_share") or 0.0) if hb.get("ok") else 0.0
    sp = m.get("springs") or {}
    swaying = sum(1 for c in sp.get("chains") or [] if c.get("library"))
    return quality.check("hair_bound", share >= HAIR_BOUND_MIN, round(share, 4), 1.0,
                         vars={"groups_swaying": swaying, "rest_on_head": int(hb.get("groups") or 0) == 0})


# Settings a donor rig must share with this one: the same body (body_glb_hash), template and weights per vertex.
def _same_moves(category: dict[str, Any], a: dict[str, Any], b: dict[str, Any]) -> bool:
    keys = ("added_moves", "removed_moves", "move_size", "move_speed", "clips_library")
    from .. import moves as moves_mod

    if moves_mod.idle_source(a) != moves_mod.idle_source(b):
        return False
    if any((a.get(k) or None) != (b.get(k) or None) for k in keys):
        return False
    if clips_source(a) != clips_source(b):  # the stage writes the default ("auto") back into its params
        return False
    return chosen_moves_of(category, a) == chosen_moves_of(category, b) and (a.get("motion") or category.get("motion")) == (b.get("motion") or category.get("motion"))


def find_donor(sc: Any, template: str, gpv: int, body_hash: str | None) -> Any:
    """A done rig of this asset built on a clean-up body with the same body_glb_hash, template and weights per vertex,
    with its rigged GLB on disk and the current weight clean-up; newest first. None when there is none."""
    if not body_hash or getattr(sc, "db", None) is None:
        return None
    from sqlalchemy import select

    from ..db import Version

    rows = sc.db.scalars(select(Version).where(Version.asset_id == sc.asset.id, Version.stage == "rig", Version.status == "done",
                                               Version.id != sc.version.id).order_by(Version.created_at.desc())).all()
    for v in rows:
        m, p = v.metrics or {}, redo.used(v)
        if m.get("rigid") or m.get("body_glb_hash") != body_hash or needs_weights_fix(m):
            continue
        if p.get("template_label") != template or int(p.get("group_per_vertex") or 4) != gpv:
            continue
        if library.version_file(v, "glb", sc.settings) is None:
            continue
        return v
    return None


async def rig_from_donor(sc: StageContext, donor: Any, params: dict[str, Any], bend_test: bool) -> None:
    """Only the hair changed: reuse the donor's rigged body (rig.glb, rig_fix, rig_info, hit boxes; no SkinToken). When
    the moves settings match, start from the donor's anim_body.glb and only bind the hair, add the spring bones and
    render the strip; otherwise make the moves again on the donor's skeleton."""
    same = _same_moves(sc.category, {**redo.used(sc.version), **params}, redo.used(donor)) and library.version_file(donor, "anim_body", sc.settings) is not None
    skip = ("anim_glb", "anim_strip", "springs", "springs_found", "springs_report", "hair_bind") if same else ANIM_FILES
    skip_m = ("springs", "hair_bind") if same else _ANIM_METRICS
    rig_glb = _reuse_parent(sc, donor, skip, skip_m)
    m = sc.version.metrics
    m.pop("refit_of", None)
    sc.version.metrics = m
    sc.set_metrics(rig_donor=donor.id)
    link_textures(sc)
    if rig_glb is None:
        raise FileNotFoundError("the donor rig has no rigged GLB")
    if same:
        anim_glb = sc.dir / "anim.glb"
        shutil.copy2(sc.file("anim_body"), anim_glb)
        sc.register("anim_glb", anim_glb)
        try:
            await _after_moves(sc, anim_glb, params)
        except Exception as e:  # noqa: BLE001
            sc.set_metrics(anim_error=str(e)[:500])
    else:
        await _animate(sc, rig_glb, params)
    await judge(sc)


# The library turns every finger joint about 77 degrees in almost every clip (a loose fist), more than a short finger closes
# without folding into its neighbours or through the palm. The retarget limits each finger joint's turn to this many degrees
# (blender/retarget.py --finger-cap). 0 turns it off. The fists and grips keep the library's own curl: clips named punch or
# attack, and library actions Punch_*, Sword_* and Pistol_* (a held item or a punch needs a closed hand).
FINGER_CAP_DEFAULT = 20.0
FINGER_CAP_EXCEPT = ("punch", "attack", "Punch_", "Sword_", "Pistol_")


def finger_cap_of(params: dict[str, Any]) -> float | None:
    """Degrees per finger joint the moves are limited to (setting finger_cap; default FINGER_CAP_DEFAULT; 0 or false: none)."""
    v = params.get("finger_cap", FINGER_CAP_DEFAULT)
    if v is None or v is False:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return FINGER_CAP_DEFAULT
    return v if v > 0 else None


async def _retarget(sc: StageContext, anim_glb: Path, params: dict[str, Any], chosen_moves: Any) -> None:
    """Retarget the library clips into anim.glb (in place). A failure leaves the procedural clips and records
    retarget_error; metrics say which clips came from where and how long it took."""
    ok, reason = use_library(sc, params)
    if not ok:
        sc.set_metrics(library_skipped=reason, library_missing=library_missing_of(sc, params))
        return
    from .. import moves as moves_mod

    removed = moves_mod.removed_list(params)
    rows = moves_mod.move_rows(sc.category, params, chosen_moves)
    if not rows:
        sc.set_metrics(library_skipped="no library clips match the chosen moves", library_missing=None)
        return
    libs, lib_missing = moves_mod.libraries_for(rows, sc.settings)
    if not libs:
        packs_gone = [k for k in lib_missing if not k.startswith(moves_mod.MINE_PREFIX)]
        sc.set_metrics(library_skipped=next(iter(lib_missing.values()), "no clip library found on disk"),
                       library_missing=packs_gone or None)
        return
    spec_path = sc.dir / "anim_retarget_spec.json"
    spec_path.write_text(json.dumps(moves_mod.spec_rows(rows), indent=1), encoding="utf-8")
    loops = ",".join(str(r["name"]) for r in rows if r.get("loop"))
    report = sc.dir / "anim_retarget.json"
    args: list[Any] = [anim_glb, anim_glb, "--library", ";".join(f"{lid}={p}" for lid, p in libs), "--spec", spec_path,
                       "--loops", loops or "none", "--fps", 24, "--report", report]
    cap = finger_cap_of(params)
    sc.set_params(finger_cap=cap or 0)
    if cap:
        args += ["--finger-cap", cap, "--finger-cap-except", ",".join(FINGER_CAP_EXCEPT)]
    proc = list(sc.version.metrics.get("procedural_clips") or [])
    if removed:
        # Built-in moves the person took off (and built-in copies of removed library moves) are not kept.
        args += ["--keep", ",".join(c for c in proc if c not in removed) or "none"]
    t0 = time.monotonic()
    sc.set_metrics(library_skipped=None, library_missing=None)
    try:
        sc.progress(0.82, "moving the move-library clips onto the skeleton (retargeting)")
        await sc.blender("retarget.py", args, log_name="retarget.log", timeout=sc.settings.blender_timeout_seconds)
    except Exception as e:  # noqa: BLE001
        rep = json.loads(report.read_text()) if report.is_file() else {}
        sc.set_metrics(retarget_error=str(rep.get("error") or e)[:500], retarget_seconds=round(time.monotonic() - t0, 2))
        return
    rep = json.loads(report.read_text()) if report.is_file() else {}
    sc.register("anim_retarget", report)
    wanted = [str(r["name"]) for r in rows]
    made = list(rep.get("clips") or [])
    side = sc.dir / "anim_clips.json"
    side_doc = json.loads(side.read_text(encoding="utf-8")) if side.is_file() else None
    added_missing = [r["name"] for r in rows if r.get("added") and r["name"] not in made]
    reasons = {k: moves_mod.plain_reason(v) for k, v in (rep.get("clip_reasons") or {}).items()}
    for r in rows:
        lid = r["from"][0]["library"] if r.get("from") else None
        if r["name"] not in made and lid in lib_missing:
            reasons[r["name"]] = lib_missing[lid]
    sc.set_metrics(clips=made, clips_source="library" if rep.get("library_clips") else "procedural",
                   library_clips=rep.get("library_clips") or [], procedural_clips=rep.get("procedural_clips") or [],
                   missing_clips=[c for c in wanted if c not in made], retarget_error=None,
                   retarget_seconds=round(time.monotonic() - t0, 2), clips_library=",".join(lid for lid, _ in libs),
                   moves=moves_mod.moves_metrics(side_doc, rows, removed), added_moves_missing=added_missing,
                   added_moves_reasons={n: reasons.get(n, "") for n in added_missing},
                   retarget={"leg_ratio": rep.get("leg_ratio"), "missing_bones": rep.get("missing_bones") or [],
                             "seconds_in_blender": rep.get("seconds"), "faithful_max_deg": _faithful_max(rep),
                             "libraries": {k: {"leg_ratio": v.get("leg_ratio"), "fps": v.get("fps"), "error": v.get("error")}
                                           for k, v in (rep.get("libraries") or {}).items()}})
    # Where the moves came from, next to the models the export manifest lists (licence, and "Where it came from").
    # The list replaces the one carried over from the parent (a move taken off takes its source with it).
    recs = moves_mod.source_records([r for r in rows if r["name"] in made], sc.settings)
    ids = {r["id"] for r in recs}
    kept_models = [x for x in (sc.version.metrics.get("models") or []) if isinstance(x, dict) and x.get("role") != "moves" and x.get("id") not in ids]
    sc.set_metrics(models=kept_models + recs)


def hand_made_rows(category: dict[str, Any], moves: Any, root: Path | None) -> list[dict[str, Any]]:
    """The category's hand-made creature clips (hand_made_clips in its yaml) that the moves knob keeps and whose file is
    on disk, as the rows creature_clips.py takes: name, file, loop, pack, licence, from. A clip is looked for as
    <root>/<animal>/animations/<clip>.glb, the `from` value being "<animal>/<clip>"."""
    spec = category.get("hand_made_clips") or {}
    if root is None or not spec:
        return []
    chosen = None if moves is None else {str(m).strip().lower() for m in (moves if isinstance(moves, (list, tuple)) else str(moves).split(","))}
    out = []
    for r in spec.get("clips") or []:
        name = str(r.get("name") or "")
        if not name or (chosen is not None and name not in chosen):
            continue
        animal, _, clip = str(r.get("from") or "").partition("/")
        f = Path(root) / animal / "animations" / f"{clip}.glb"
        if animal and clip and f.is_file():
            out.append({"name": name, "file": str(f), "loop": bool(r.get("loop")), "pack": spec.get("pack") or "mesh2motion",
                        "licence": spec.get("licence") or "CC0 1.0", "from": str(r["from"])})
    return out


async def _creature_clips(sc: StageContext, anim_glb: Path, params: dict[str, Any], chosen_moves: Any) -> None:
    """Move the hand-made creature clips (CC0 Mesh2Motion) onto the creature's skeleton by bone role (creature_clips.py),
    replacing the generated clip of the same name in anim.glb. Every clip the pack has no file for, and every clip when
    the knob says built-in moves, the pack is missing or the script fails, stays the generated one."""
    if not sc.category.get("hand_made_clips"):
        return
    if clips_source(params) == "procedural":
        sc.set_metrics(library_skipped="built-in moves chosen")
        return
    rows = hand_made_rows(sc.category, chosen_moves, getattr(sc.settings, "creature_clips_dir", None))
    if not rows:
        sc.set_metrics(library_skipped="no hand-made clip for this creature found on disk")
        return
    classes = sc.dir / "anim_anim.json"
    spec_path = sc.dir / "anim_retarget_spec.json"
    spec_path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    report = sc.dir / "anim_retarget.json"
    t0 = time.monotonic()
    try:
        sc.progress(0.82, "moving the hand-made creature clips onto the skeleton")
        await sc.blender("creature_clips.py", [anim_glb, anim_glb, "--classes", classes, "--spec", spec_path, "--fps", 24, "--report", report],
                         log_name="creature_clips.log", timeout=sc.settings.blender_timeout_seconds)
    except Exception as e:  # noqa: BLE001
        rep = json.loads(report.read_text()) if report.is_file() else {}
        sc.set_metrics(retarget_error=str(rep.get("error") or e)[:500], retarget_seconds=round(time.monotonic() - t0, 2))
        return
    rep = json.loads(report.read_text()) if report.is_file() else {}
    sc.register("anim_retarget", report)
    made = list(rep.get("library_clips") or [])
    sc.set_metrics(clips=rep.get("clips") or [], clips_source="library" if made else "procedural", library_clips=made,
                   procedural_clips=[c for c in (rep.get("clips") or []) if c not in made], retarget_error=None, library_skipped=None,
                   missing_clips=[r["name"] for r in rows if r["name"] not in made], clips_library=rows[0]["pack"],
                   retarget_seconds=round(time.monotonic() - t0, 2))
    if made:
        kept = [x for x in (sc.version.metrics.get("models") or []) if isinstance(x, dict) and x.get("id") != rows[0]["pack"]]
        sc.set_metrics(models=kept + [{**reference.model_record(rows[0]["pack"]), "role": "moves"}])


def _hair_points(sc: StageContext, work: Path) -> Path | None:
    """The hair pass's hair triangles (their centres, glTF space) for the spring bones: the clean-up version's
    hair/hair_points.json when the hair pass found the hair; when the hair pass never ran on it (older versions, the
    pass turned off), the hair is found here the same way (hair.find_hair, no pictures). None when there is no hair to
    go by (the pass stood back, or nothing was found)."""
    prep_v = sc.stage_version("prep")
    if prep_v is None:
        return None
    registered = library.version_file(prep_v, "hair_points", sc.settings)
    if registered is not None:
        return Path(registered)
    try:
        p = Path(library.version_dir(sc.asset, prep_v, sc.settings, create=False)) / "hair" / "hair_points.json"
    except Exception:  # noqa: BLE001
        return None
    if p.is_file():
        return p  # a clean-up from before the file was registered
    if (prep_v.metrics or {}).get("hair_detail") is not None or sc.asset.category != "humanoid":
        return None  # the hair pass ran and stood back: the hair could not be told apart
    glb = library.version_file(prep_v, "glb", sc.settings)
    base = sc.lineage_file("base_color", ("prep", "mesh"))
    if glb is None or base is None:
        return None
    from .. import face, hair

    def find() -> Path | None:
        found = hair.find_hair(Path(glb), Path(base), sc.lineage_file("metallic", ("prep", "mesh")))
        if not found.get("found"):
            return None
        out = work / "hair_points.json"
        out.write_text(json.dumps(hair.hair_points(face.load_mesh(Path(glb)), found["tris"])), encoding="utf-8")
        return out

    try:
        return find()
    except Exception:  # noqa: BLE001
        return None


async def _springs(sc: StageContext, anim_glb: Path, params: dict[str, Any]) -> None:
    """Spring bones (vgac/springs.py, blender/springs.py): find the parts that hang free, add a chain of bones to each,
    fade the weights onto it and bake the sway into every clip of anim.glb (in place; the file before is kept as
    springs/anim_plain.glb). Files: springs (springs.json), springs_found (what was taken as a hanging part, with the
    chains drawn on it), springs_report. metrics.springs says what sways or why nothing does. Never raises."""
    from .. import declared_parts
    from .. import springs as springs_mod

    rep_path = sc.dir / "anim_anim.json"
    try:
        anim_rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else {}
    except (OSError, ValueError):
        anim_rep = {}
    on, reason = springs_mod.enabled(sc.asset.category, params, anim_rep)
    if sc.asset.category in springs_mod.CATEGORIES:
        sc.set_params(springs=bool(on or reason != "off"))
    if not on:
        sc.set_metrics(springs=springs_mod.metrics(None, False, reason) if reason else None)
        return
    if not (sc.version.metrics.get("clips") or []) or not anim_glb.is_file():
        sc.set_metrics(springs=springs_mod.metrics(None, True, "no_clips"))
        return
    work = sc.dir / "springs"
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    out = work / "anim_springs.glb"
    try:
        sc.progress(0.86, "spring bones: finding what hangs free")
        lib = library_hair(sc) if (sc.version.metrics.get("hair_bind") or {}).get("ok") else None
        # With library hair the body is bald: its hair points mean nothing, and the hair object brings its own groups.
        hair_points = None if lib is not None else await asyncio.to_thread(_hair_points, sc, work)
        hb = sc.file("hitboxes")
        head = springs_mod.head_options(params, _description(sc))
        sc.set_params(head_sway=head["head_sway"])
        # Declared sway parts with a location (declared_parts.py): the region round each point gets a chain even where
        # the search finds none. Locations are in the rig GLB's frame; blender/springs.py converts them.
        declared = declared_parts.for_springs(declared_parts.read_placed(stiff_parts_path(sc)))
        declared_path = None
        if declared:
            declared_path = declared_parts.write_placed(work / "declared.json", declared)
        args = springs_mod.blender_args(anim_glb, out, work, sc.dir / "anim_clips.json", Path(hb) if hb else None, hair_points,
                                        sc.lineage_file("metallic", ("prep", "mesh")),
                                        library_hair=(HAIR_OBJECT, lib["mesh"], lib.get("parts")) if lib is not None else None,
                                        head=head, declared=declared_path)
        await sc.blender("springs.py", args, log_name="springs.log", timeout=sc.settings.blender_timeout_seconds)
        rep = json.loads((work / "springs_report.json").read_text(encoding="utf-8"))
        family = ((lib or {}).get("metrics") or {}).get("family")  # library hair: the hairstyle's family words
        sheet = await in_thread(springs_mod.found_sheet, rep, work / "springs_pictures", sc.dir / "springs_found.png", family=family)
        if sheet is not None:
            sc.register("springs_found", sheet)
        sc.register("springs_report", work / "springs_report.json")
        if rep.get("chains") and out.is_file() and out.stat().st_size > 0:
            shutil.copy2(anim_glb, work / "anim_plain.glb")
            shutil.move(str(out), str(anim_glb))
            doc = sc.dir / "springs.json"
            shutil.copy2(work / "springs.json", doc)
            sc.register("springs", doc)
        sc.set_metrics(springs={**springs_mod.metrics(rep, True, None, round(time.monotonic() - t0, 2), family=family),
                                "head": {k: head[k] for k in ("head_cloth", "headwear", "why")}})
    except Exception as e:  # noqa: BLE001
        sc.set_metrics(springs=springs_mod.metrics(None, True, None, round(time.monotonic() - t0, 2), error=str(e)))


def _description(sc: StageContext) -> str:
    """The asset's description and the words given with its first picture (feature photos), for the spring bones' head words."""
    words = [getattr(sc.asset, "prompt", "") or ""]
    try:
        for v in sc.iter_lineage(include_self=False):
            if v.stage == "concept":
                words.append(str((v.params or {}).get("words") or ""))
                words.append(str((v.params or {}).get("note") or ""))
    except Exception:  # noqa: BLE001
        pass
    return " ".join(w for w in words if w)


# Joins the 3D build made between parts that never meet on a body. blender/joins.py parts legs joined low down (the
# strand between the shoes); limbjoins.py then measures upper arms, forearms, hands and thighs grown into the body or
# into each other on the model the game gets, and the check limb_joins names them. (The older check `joins` counted
# forearm and hand triangles only and passed a model with both upper arms grown into the jacket; it is no longer made.)


async def _joins(sc: StageContext, rig_glb: Path, params: dict[str, Any]) -> None:
    """Part the legs where the 3D build joined them low down (in place), and measure forearms joined to the body.
    metrics.joins: {legs_parted (edges split), released, arm_joins {L, R}, measured_only}. Never raises."""
    part = params.get("part_legs", True) is not False
    sc.set_params(part_legs=part)
    out = sc.dir / "rig_joins.glb"
    report = sc.dir / "joins.json"
    try:
        args: list[Any] = [rig_glb, out, "--report", report] + ([] if part else ["--measure-only"])
        await sc.blender("joins.py", args, log_name="joins.log", timeout=sc.settings.blender_timeout_seconds)
        rep = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
        parted = int(rep.get("leg_edges") or 0) if part else 0
        if parted and out.is_file() and out.stat().st_size > 0:
            shutil.copy2(rig_glb, sc.dir / "rig_before_joins.glb")
            shutil.move(str(out), str(rig_glb))
        sc.set_metrics(joins={"legs_parted": parted, "legs_found": int(rep.get("leg_edges") or 0), "released": int(rep.get("released") or 0),
                              "arm_joins": rep.get("arm_joins"), "leg_edge_z": rep.get("leg_edge_z"), "measured_only": not part,
                              "reason": rep.get("reason")})
    except Exception as e:  # noqa: BLE001
        sc.set_metrics(joins={"error": str(e)[:300]})


async def _leg_skin(sc: StageContext, rig_glb: Path, params: dict[str, Any]) -> None:
    """Leg skin pass (blender/leg_skin.py, WP-18): smooths the noisy leg weights over four passes, keeps four
    influences and normalised weights, in place. Setting leg_skin (default on) turns it off. The knee re-split is off in
    the script (--half 0). metrics.leg_skin: {ok, meshes: [...]} or {reason}. Never raises."""
    on = params.get("leg_skin", True) is not False
    sc.set_params(leg_skin=on)
    if not on:
        return
    out = sc.dir / "rig_leg_skin.glb"
    report = sc.dir / "leg_skin.json"
    try:
        await sc.blender("leg_skin.py", [rig_glb, out, "--report", report], log_name="leg_skin.log",
                         timeout=sc.settings.blender_timeout_seconds)
        rep = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
        if rep.get("ok") and out.is_file() and out.stat().st_size > 0:
            shutil.copy2(rig_glb, sc.dir / "rig_before_leg_skin.glb")
            shutil.move(str(out), str(rig_glb))
            sc.set_metrics(leg_skin={"ok": True, "meshes": rep.get("meshes", [])})
        else:
            sc.set_metrics(leg_skin={"ok": False, "reason": rep.get("reason") or "not run"})
    except Exception as e:  # noqa: BLE001
        sc.set_metrics(leg_skin={"error": str(e)[:300]})


async def _hand_skin(sc: StageContext, rig_glb: Path) -> None:
    """Hand skin pass (blender/hand_skin.py, PL-126): skin around the hand moves its forearm and twist weight onto the Hand
    bone, with a smooth ramp across the wrist; finger weights stay. In place, only when something changed; the rig before it
    is kept as rig_before_hand_skin.glb. metrics.hand_skin: {ok, changed, vertices, sides} or {reason}. Never raises."""
    out = sc.dir / "rig_hand_skin.glb"
    report = sc.dir / "hand_skin.json"
    try:
        await sc.blender("hand_skin.py", [rig_glb, out, "--report", report], log_name="hand_skin.log",
                         timeout=sc.settings.blender_timeout_seconds)
        rep = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
        if rep.get("ok") and rep.get("changed") and out.is_file() and out.stat().st_size > 0:
            shutil.copy2(rig_glb, sc.dir / "rig_before_hand_skin.glb")
            shutil.move(str(out), str(rig_glb))
        sc.set_metrics(hand_skin={"ok": True, "changed": int(rep.get("changed") or 0), "vertices": int(rep.get("changed_vertices") or 0),
                                  "sides": rep.get("sides") or {}}
                       if rep.get("ok") else {"ok": False, "reason": rep.get("reason") or "not run"})
    except Exception as e:  # noqa: BLE001
        sc.set_metrics(hand_skin={"error": str(e)[:300]})
    finally:
        report.unlink(missing_ok=True)
        out.unlink(missing_ok=True)


async def _sleeve_skin(sc: StageContext, rig_glb: Path) -> None:
    """Sleeve skin pass (blender/sleeve_skin.py, WP-79): on forearm skin, leg weight goes to the arm; skirt skin gives back
    the forearm weight it took from a sleeve lying against it, so a bell sleeve does not follow the legs. In place,
    only when something changed; the rig before it is kept as rig_before_sleeve_skin.glb. metrics.sleeve_skin: {ok,
    changed, leg_weight_vertices} or {reason}. Never raises."""
    out = sc.dir / "rig_sleeve_skin.glb"
    report = sc.dir / "sleeve_skin.json"
    try:
        await sc.blender("sleeve_skin.py", [rig_glb, out, "--report", report], log_name="sleeve_skin.log",
                         timeout=sc.settings.blender_timeout_seconds)
        rep = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
        if rep.get("ok") and rep.get("changed") and out.is_file() and out.stat().st_size > 0:
            shutil.copy2(rig_glb, sc.dir / "rig_before_sleeve_skin.glb")
            shutil.move(str(out), str(rig_glb))
        sc.set_metrics(sleeve_skin={"ok": True, **{k: int(rep.get(k) or 0) for k in
                                                    ("changed", "leg_weight_vertices")}}
                       if rep.get("ok") else {"ok": False, "reason": rep.get("reason") or "not run"})
    except Exception as e:  # noqa: BLE001
        sc.set_metrics(sleeve_skin={"error": str(e)[:300]})
    finally:
        report.unlink(missing_ok=True)
        out.unlink(missing_ok=True)


async def _stretch_skin(sc: StageContext, rig_glb: Path) -> None:
    """Stretch skin pass (blender/stretch_skin.py, PL-127): skin on a steep weight change from one vertex to the next (thin
    cloth such as a collar rim or a hem) is pulled toward its neighbours' weights, so the edge does not stretch to several
    times its rest length in the moves. Hand skin is left as it is. In place, only when something changed; the rig before it
    is kept as rig_before_stretch_skin.glb. metrics.stretch_skin: {ok, changed, vertices, steep_before, steep_after} or
    {reason}. Never raises."""
    out = sc.dir / "rig_stretch_skin.glb"
    report = sc.dir / "stretch_skin.json"
    try:
        await sc.blender("stretch_skin.py", [rig_glb, out, "--report", report], log_name="stretch_skin.log",
                         timeout=sc.settings.blender_timeout_seconds)
        rep = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
        if rep.get("ok") and rep.get("changed") and out.is_file() and out.stat().st_size > 0:
            shutil.copy2(rig_glb, sc.dir / "rig_before_stretch_skin.glb")
            shutil.move(str(out), str(rig_glb))
        sc.set_metrics(stretch_skin={"ok": True, "changed": int(rep.get("changed") or 0), "vertices": int(rep.get("vertices") or 0),
                                     "steep_before": int(rep.get("steep_edges_before") or 0),
                                     "steep_after": int(rep.get("steep_edges_after") or 0)}
                       if rep.get("ok") else {"ok": False, "reason": rep.get("reason") or "not run"})
    except Exception as e:  # noqa: BLE001
        sc.set_metrics(stretch_skin={"error": str(e)[:300]})
    finally:
        report.unlink(missing_ok=True)
        out.unlink(missing_ok=True)


async def _eye_skin(sc: StageContext, rig_glb: Path) -> None:
    """Eye skin pass (blender/eye_skin.py): a clean-up with separate eyes (metrics.eyes.rects, their squares of the texture)
    gets its eyes and sockets weighted to the Head bone alone. In place; nothing to do without such a clean-up.
    metrics.eye_skin: {ok, vertices} or {reason}. Never raises."""
    rects = next((((v.metrics or {}).get("eyes") or {}).get("rects") for v in sc.iter_lineage(include_self=False)
                  if v.stage == "prep"), None)
    if not rects:
        return
    out = sc.dir / "rig_eye_skin.glb"
    report = sc.dir / "eye_skin.json"
    squares = sc.dir / "eye_squares.json"
    try:
        squares.write_text(json.dumps(rects), encoding="utf-8")
        await sc.blender("eye_skin.py", [rig_glb, out, "--rects", squares, "--report", report], log_name="eye_skin.log",
                         timeout=sc.settings.blender_timeout_seconds)
        rep = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
        if rep.get("ok") and rep.get("changed") and out.is_file() and out.stat().st_size > 0:
            shutil.move(str(out), str(rig_glb))
        sc.set_metrics(eye_skin={"ok": True, "vertices": int(rep.get("vertices") or 0)} if rep.get("ok")
                       else {"ok": False, "reason": rep.get("reason") or "not run"})
    except Exception as e:  # noqa: BLE001
        sc.set_metrics(eye_skin={"error": str(e)[:300]})
    finally:
        report.unlink(missing_ok=True)
        squares.unlink(missing_ok=True)
        out.unlink(missing_ok=True)


async def _shoulder_skin(sc: StageContext, rig_glb: Path) -> None:
    """Shoulder skin pass (blender/shoulder_skin.py, WP-75): collarbone weight on skin standing high above the
    collarbone (a hood, a tall collar, hair on the shoulder) goes to the chest, so the collarbone lift in the moves
    does not swing it toward the neck (a separated arm's side also gets the band under the collarbone, _cut). In place, only
    when something changed; the rig before it is kept as rig_before_shoulder_skin.glb. metrics.shoulder_skin: {ok,
    changed, sides} or {reason}. Never raises."""
    try:
        rep = await _skin_pass(sc, rig_glb, keep_before=sc.dir / "rig_before_shoulder_skin.glb")
        sc.set_metrics(shoulder_skin={"ok": True, "changed": int(rep.get("changed") or 0), "sides": rep.get("sides") or {}}
                       if rep.get("ok") else {"ok": False, "reason": rep.get("reason") or "not run"})
    except Exception as e:  # noqa: BLE001
        sc.set_metrics(shoulder_skin={"error": str(e)[:300]})


async def _skin_pass(sc: StageContext, glb: Path, keep_before: Path | None = None, below: list[str] | None = None) -> dict[str, Any]:
    """blender/shoulder_skin.py on `glb`, in place when it changed something (the file before it copied to
    keep_before); `below`: the separated sides (L, R), which also get the band under the collarbone. -> its report.
    Raises on a Blender error."""
    glb = Path(glb)
    out = glb.with_name(glb.stem + "_shoulder_skin.glb")
    report = glb.with_name(glb.stem + "_shoulder_skin.json")
    args = [glb, out, "--report", report] + (["--below", ",".join(below)] if below else [])
    await sc.blender("shoulder_skin.py", args, log_name="shoulder_skin.log",
                     timeout=sc.settings.blender_timeout_seconds)
    rep = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
    if rep.get("ok") and rep.get("changed") and out.is_file() and out.stat().st_size > 0:
        if keep_before is not None:
            shutil.copy2(glb, keep_before)
        shutil.move(str(out), str(glb))
    report.unlink(missing_ok=True)
    return rep


# WP-75 part B: an upper arm the 3D build grew into the body (metrics.limb_joins state `joined`) is separated here with
# the Shape tab's engine (separate.py), before anything reads the rig's mesh for bends or moves. The rig keeps the
# engine's rigged copy (the cut model on this skeleton in its rest pose, weights derived again round the cut); its
# caps file and its pictures with the caps' colour (shape.refresh_pictures) are this rig version's.
SEPARATION_WORK = "separation_work"


SIDE_WORD = {"L": "left", "R": "right"}
WORSE_WORD = {"shoulder": "the shoulder stretch more", "side": "the side stretch more",
              "crossings": "the skin fold through itself", "flap": "the skin under the arm pull out into a flap"}


def separation_message(cut: list[str], worse: dict[str, list[str]], refused: list[str] | None = None) -> str | None:
    """The plain line the rig page shows about the arm separation: which arms were separated, which were left joined
    and why (`worse`: {side: what the cut made worse when the arm is raised}; `refused`: the engine's own lines)."""
    parts = []
    if cut:
        names = " and ".join(SIDE_WORD[x] for x in cut)
        verb = "arms were" if len(cut) > 1 else "arm was"
        parts.append(f"The {names} {verb} separated from the body, so the side does not stretch like a web when the arm "
                     "lifts.")
    for side, why in worse.items():
        what = " and ".join(WORSE_WORD[w] for w in why)
        parts.append(f"The {SIDE_WORD[side]} arm was left joined to the body: separating it made {what} when the arm is "
                     "raised.")
    if refused:
        parts.append("The arm was left joined to the body. " + " ".join(refused))
    return " ".join(parts) or None


async def _cut(sc: StageContext, src: Path, rig_glb: Path, sides: list[str], work: Path) -> tuple[Path | None, dict[str, Any]]:
    """The Shape tab's engine on `sides` of the rig -> (the rigged cut model with the shoulder skin pass, the band
    under the collarbone on the cut sides, the engine's report), or (None, report) when it refused, or (None, {reason, error}) when it failed."""
    from .. import separate, shape

    rigged = work / f"{shape.CARRY_KEY}.glb"
    side = sides[0] if len(sides) == 1 else "both"
    try:
        report = await asyncio.to_thread(separate.separate, sc.settings, Path(src), Path(rig_glb), work / Path(src).name,
                                         side=side, rigged_out=rigged, timeout=float(sc.settings.blender_timeout_seconds))
    except Exception as e:  # noqa: BLE001
        return None, {"reason": "error", "error": str(e)[:300]}
    if not report.get("changed") or not rigged.is_file():
        return None, report
    try:
        await _skin_pass(sc, rigged, below=sides)
    except Exception as e:  # noqa: BLE001
        return None, {"reason": "error", "error": str(e)[:300]}
    return rigged, report


async def _cut_worse(sc: StageContext, before: Path, after: Path) -> dict[str, list[str]] | None:
    """blender/cut_check.py: {side L/R: what the cut made worse with the arm raised and the collarbone lifted} (empty
    when nothing), or None when the check could not run. Its numbers go to metrics.cut_check."""
    report = sc.dir / "cut_check.json"
    try:
        await sc.blender("cut_check.py", [before, after, "--report", report], log_name="cut_check.log",
                         timeout=sc.settings.blender_timeout_seconds)
        rep = json.loads(report.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    if not rep.get("ok"):
        return None
    sc.set_metrics(cut_check={k: rep.get(k) for k in ("before", "after", "worse")})
    return {("L" if k == "Left" else "R"): v for k, v in (rep.get("worse") or {}).items()}


async def _separate_joined(sc: StageContext, src: Path, rig_glb: Path, full: Path | None = None) -> dict[str, Any] | None:
    """Separate each joined upper arm (WP-75), with the shoulder skin pass after. The cut is kept only on the sides
    where it does not make raising the arm worse (cut_check.py, with the collarbone lift): shoulder or side stretch,
    armpit crossings, or a flap of skin pulled out under the arm. metrics.separation: {changed, sides (cut), worse,
    message, messages, summary}; `message` is the plain line for the rig page. The rig before the cut is kept as
    rig_before_separation.glb; where nothing is cut the rig carries on as it was, with the shoulder skin pass. The
    joined-limb measure runs again on a cut rig.
    A dense rig (full given) cuts the full mesh, with the light rig_glb saying where the arm is; rig_glb then becomes a
    light copy of the cut mesh, and `full` the cut mesh itself.
    -> {cut_glb, caps} for _cut_pictures when the model changed, else None. Never raises."""
    from .. import separate, shape

    limbs = ((sc.version.metrics or {}).get("limb_joins") or {}).get("limbs") or {}
    sides = [x for x, name in (("L", "Left"), ("R", "Right")) if (limbs.get(f"{name}_upperarm") or {}).get("state") == "joined"]
    if not sides:
        sc.set_metrics(separation={"changed": False, "reason": "no upper arm is joined to the body", "message": None})
        await _shoulder_skin(sc, rig_glb)
        return None
    sc.progress(0.55, "separating the arm the 3D build joined to the body")
    before = sc.dir / "rig_before_separation.glb"
    shutil.copy2(rig_glb, before)
    work = sc.dir / SEPARATION_WORK
    mesh = full or src
    rigged, report = await _cut(sc, mesh, before, sides, work)
    await _shoulder_skin(sc, rig_glb)  # the uncut rig with the pass: the rig when nothing is cut, and the check's base
    if rigged is None:
        refused = report.get("messages") or ["The separation could not run, so the rig was made as before."]
        sc.set_metrics(separation={"changed": False, "reason": report.get("reason") or "refused",
                                   "message": separation_message([], {}, refused), "messages": report.get("messages", []),
                                   **({"error": report["error"]} if report.get("error") else {})})
        shutil.rmtree(work, ignore_errors=True)
        return None
    try:
        light = rigged if full is None else await _proxy(sc, rigged, work / "cut_proxy.glb")
        worse = await _cut_worse(sc, rig_glb, light)
    except Exception as e:  # noqa: BLE001
        worse = None
        sc.set_metrics(separation_error=str(e)[:300])
    if worse is None:  # whether the cut helps cannot be told: the rig stays as it was
        sc.set_metrics(separation={"changed": False, "reason": "check_failed", "message": separation_message(
            [], {}, ["Whether separating it helps could not be measured, so the rig was made as before."])})
        shutil.rmtree(work, ignore_errors=True)
        return None
    keep = [x for x in sides if x not in worse]
    if keep and keep != sides:  # cut again, only where it helps
        shutil.rmtree(work, ignore_errors=True)
        rigged, report = await _cut(sc, mesh, before, keep, work)
        if rigged is not None and full is not None:
            try:
                light = await _proxy(sc, rigged, work / "cut_proxy.glb")
            except Exception:  # noqa: BLE001
                rigged = None
        elif rigged is not None:
            light = rigged
        if rigged is None:
            keep = []
    info = {"worse": worse, "messages": report.get("messages", []), "summary": separate.summary(report) if keep else None}
    if not keep:
        sc.set_metrics(separation={"changed": False, "reason": "made_worse", "sides": [],
                                   "message": separation_message([], worse), **info})
        shutil.rmtree(work, ignore_errors=True)
        return None
    shutil.copyfile(light, rig_glb)
    if full is not None:
        shutil.copyfile(rigged, full)
    caps_src = work / separate.CAPS_FILE
    caps = json.loads(caps_src.read_text(encoding="utf-8")).get("caps", []) if caps_src.is_file() else []
    if caps_src.is_file():
        caps_file = sc.dir / f"{shape.CAPS_KEY}.json"
        shutil.copyfile(caps_src, caps_file)
        sc.register(shape.CAPS_KEY, caps_file)
    sc.set_metrics(separation={"changed": True, "sides": keep, "message": separation_message(keep, worse), **info})
    await _limb_joins(sc, rig_glb)
    return {"cut_glb": work / Path(mesh).name, "caps": caps}


async def _cut_pictures(sc: StageContext, cut: dict[str, Any] | None) -> None:
    """After link_textures: the rig version's own pictures with the caps' colour (the clean-up's pictures with the
    caps' texels from the cut model, shape.refresh_pictures, as the Shape job makes them). Removes the work folder."""
    from .. import shape

    if not cut:
        return
    try:
        sources = {k: sc.lineage_file(k, ("prep", "mesh")) for k in shape.PICTURES}
        made = await asyncio.to_thread(shape.refresh_pictures, Path(cut["cut_glb"]), cut["caps"], sources, sc.dir)
        for kind, f in made.items():
            sc.register(kind, f)
    except Exception as e:  # noqa: BLE001
        sc.set_metrics(separation_pictures_error=str(e)[:300])
    shutil.rmtree(sc.dir / SEPARATION_WORK, ignore_errors=True)


# WP-69 stiff parts (blender/worn_region.py): a part the person placed as stiff moves with one spine bone. Its region
# is grown from the point on the rest mesh; the seam and the bone are set in the script.


# WP-69: the stiff points are a setting of the rig, not only a file. The points a run applies are recorded in its
# params (STIFF_PARAM, canonical: [{name, locations}] in order, or nothing when there are none), so a donor rig whose
# points differ is not reused (reuse_differences counts the key), and a moves-only rerun applies the current points.
STIFF_PARAM = "stiff_points"


def stiff_parts_path(sc: StageContext) -> Path | None:
    """The parts file the stiff points come from: this version's own, else the rig this one was adjusted from, else the
    asset's selected rig (a fresh rig from a painted clean-up has no parent rig)."""
    own = sc.file("parts")
    if own is not None:
        return Path(own)
    if sc.parent is not None and sc.parent.stage == "rig":
        found = library.version_file(sc.parent, "parts", sc.settings)
        if found is not None:
            return Path(found)
    from sqlalchemy import select

    from ..db import Version

    earlier = parts_owner(sc)
    if earlier is not None:
        return Path(library.version_file(earlier, "parts", sc.settings))
    return None


def parts_owner(sc: StageContext) -> Any:
    """The rig whose placed points a new one takes: the one Try again repeats, else the asset's newest that holds any
    (the kept one first, else one an automatic rebuild set aside). Never one the person rejected."""
    from sqlalchemy import select

    from ..db import Version

    again = (getattr(sc.version, "params", None) or {}).get("again_of")
    if again:
        v = sc.db.get(Version, again)
        return v if v is not None and library.version_file(v, "parts", sc.settings) is not None else None
    rows = sc.db.scalars(select(Version).where(Version.asset_id == sc.asset.id, Version.stage == "rig", Version.id != sc.version.id,
                                               Version.status.in_(("done", "rejected"))).order_by(Version.created_at.desc())).all()
    rows = sorted((v for v in rows if not handwork.thrown_out(v)), key=lambda v: not v.selected)  # stable: newest first
    return next((v for v in rows if _holds_points(sc, v)), None)


def _holds_points(sc: StageContext, v: Any) -> bool:
    """The version has a parts file; one that could not take the points counts only once some are placed on it."""
    found = library.version_file(v, "parts", sc.settings)
    return found is not None and (not (v.metrics or {}).get(NOT_CARRIED) or bool(declared_parts.read_placed(found)))


def _prep_of(sc: StageContext, v: Any) -> Any:
    """The clean-up version a rig was made on."""
    from ..db import Version

    seen: set[str] = set()
    while v is not None and v.id not in seen:
        if v.stage == "prep":
            return v
        seen.add(v.id)
        v = sc.db.get(Version, v.parent_version_id) if v.parent_version_id else None
    return None


def same_shape(a: Any, b: Any, near: float = 1e-3) -> bool:
    """Both meshes have their corners in the same places (within `near` metres), however the file stores them: a painted
    copy splits and reorders them without moving any."""
    import itertools

    import numpy as np

    def cells(mesh: Any) -> set[tuple[int, ...]]:
        return set(map(tuple, np.floor(np.asarray(mesh.vertices, dtype=float) / near).astype(int).tolist()))

    ca, cb = cells(a), cells(b)
    steps = list(itertools.product((-1, 0, 1), repeat=3))

    def covered(these: set, those: set) -> bool:
        return all(c in those or any((c[0] + x, c[1] + y, c[2] + z) in those for x, y, z in steps) for c in these)

    return covered(ca, cb) and covered(cb, ca)


def carry_to(rows: list[dict[str, Any]], old: Any, new: Any, turn_deg: float = 0.0,
             also: Any = None) -> tuple[list[dict[str, Any]], int, float]:
    """Placed points of `old` put on `new`: turned about the upright axis by `turn_deg` (a front chosen anew), carried
    from the old model's box to the new one's (a new size or proportion), then set on the nearest point of the new
    surface. `also`: further triangles (n, 3, 3) a point may be set on, which take no part in the box. Points are where
    the person clicked on the surface, not corners of it. Returns (rows, points, the longest last step onto the surface
    in metres)."""
    import numpy as np
    import trimesh

    angle = np.radians(turn_deg)
    turn = np.array([[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]])
    before = np.asarray(old.vertices, dtype=float) @ turn.T
    after = np.asarray(new.vertices, dtype=float)
    low, size = before.min(axis=0), np.ptp(before, axis=0)
    scale = np.divide(np.ptp(after, axis=0), size, out=np.ones(3), where=size > 1e-9)
    triangles = np.asarray(new.triangles, dtype=float)
    if also is not None:
        triangles = np.concatenate([triangles, np.asarray(also, dtype=float)])
    count, longest = 0, 0.0

    def place(point: Any) -> list[float]:
        nonlocal count, longest
        mapped = after.min(axis=0) + (turn @ np.asarray(point, dtype=float) - low) * scale
        on = trimesh.triangles.closest_point(triangles, np.tile(mapped, (len(triangles), 1)))
        distance = np.linalg.norm(on - mapped, axis=1)
        i = int(np.nanargmin(distance))
        count += 1
        longest = max(longest, float(distance[i]))
        return [round(float(x), 5) for x in on[i]]

    out = []
    for row in rows:
        row = dict(row)
        if row.get("location"):
            row["location"] = place(row["location"])
        if row.get("locations"):
            row["locations"] = [place(p) for p in row["locations"]]
        out.append(row)
    return out, count, longest


def _hold(sc: StageContext, found: Path) -> None:
    """Copy a parts file onto this rig version as it is."""
    dest = sc.dir / declared_parts.FILE
    shutil.copyfile(found, dest)
    sc.register("parts", dest)  # the key parts_api and stiff_parts_path read


# The metric of a rig that could not take the earlier points.
NOT_CARRIED = "points_not_carried"


def carry_points(sc: StageContext) -> None:
    """Take the earlier placed points onto the rig being made. Failing to is no reason to lose the rig: this version then
    holds none and says so, and the earlier version keeps them."""
    try:
        _carry_points(sc)
    except Exception:  # noqa: BLE001  (an unreadable or empty model, or anything else in the geometry)
        log.exception("placed points not carried to version %s", sc.version.id)
        # an empty file of its own, so the rest of the step does not take the earlier points uncarried
        sc.register("parts", declared_parts.write_placed(sc.dir / declared_parts.FILE, []))
        sc.set_metrics(**{NOT_CARRIED: True}, points_note="Your placed points could not be carried to this model. "
                                                          "Place them again on this step; the earlier version still has them.")


def _carry_points(sc: StageContext) -> None:
    """On a model whose shape or front changed the points are carried onto it and the version says so; otherwise
    (painted only) they are copied as they are."""
    if sc.file("parts") is not None or sc.parent is None or getattr(sc, "db", None) is None:
        return
    owner = parts_owner(sc)
    if owner is None:
        return
    path = Path(library.version_file(owner, "parts", sc.settings))
    before, now = _prep_of(sc, owner), _prep_of(sc, sc.parent)
    if before is None or now is None:
        return
    if before.id == now.id:
        _hold(sc, path)
        return
    old_glb, new_glb = library.version_file(before, "glb", sc.settings), library.version_file(now, "glb", sc.settings)
    if old_glb is None or new_glb is None:
        return
    turn = 0.0
    if handwork.mesh_of(sc.db, before) == handwork.mesh_of(sc.db, now):
        # On one 3D model a different front turns the result; two 3D models are each turned to face forward already.
        turn = float((now.metrics or {}).get("face_yaw_applied") or 0) - float((before.metrics or {}).get("face_yaw_applied") or 0)
    import trimesh

    old, new = (trimesh.load(str(f), force="mesh", process=False) for f in (old_glb, new_glb))
    if not len(old.faces) or not len(new.faces):
        raise ValueError("a clean-up model with no surface")
    if turn % 360 == 0 and same_shape(old, new):
        _hold(sc, path)
        return
    moved, count, longest = carry_to(declared_parts.read_placed(path), old, new, turn)
    if not count:
        _hold(sc, path)  # only a hover setting: no points to move
        return
    _store_carried(sc, path, moved, count, longest, turn)
    sc.points_plan = (owner, before, turn)  # a rigged model may carry them again, between rig surfaces
    sc.set_metrics(points_note=f"Your {count} placed point{'s were' if count > 1 else ' was'} moved with the changed model and "
                               f"set on its surface. Look at {'them' if count > 1 else 'it'} on this step and move any that "
                               f"{'are' if count > 1 else 'is'} off.")


def _store_carried(sc: StageContext, path: Path, moved: list[dict[str, Any]], count: int, longest: float, turn: float) -> None:
    """The carried points as this version's own parts file, with the hover setting of the file they came from."""
    dest = declared_parts.write_placed(sc.dir / declared_parts.FILE, moved, hover=declared_parts.read_hover(path))
    sc.register("parts", dest)
    sc.set_metrics(points_carried={"points": count, "longest_to_surface_m": round(longest, 4), "turned_deg": turn % 360})


# How far a rig's height may stand from its clean-up's for the two to be in one frame, metres.
RIG_FRAME_M = 0.005


def _pose_state(metrics: dict[str, Any] | None) -> tuple[bool, bool, bool]:
    """What the skin passes did to a rig's surface: each hand turned, and an arm separated."""
    m = metrics or {}
    palm = m.get("palm_down") or {}
    left, right = ((palm.get(side) or {}).get("path") == "turned" for side in ("Left", "Right"))
    return left, right, bool((m.get("separation") or {}).get("changed"))


def carry_points_to_rig(sc: StageContext, rig_glb: Path) -> None:
    """A rigged character's points were placed on its rig's surface, which the skin passes move off the clean-up's. So
    where the clean-up carry ran, carry them again from rig surface to rig surface, when the two can be compared."""
    plan = getattr(sc, "points_plan", None)
    if plan is None:
        return
    try:
        _carry_points_to_rig(sc, Path(rig_glb), *plan)
    except Exception:  # noqa: BLE001  (an unreadable or empty model, or anything else in the geometry)
        log.exception("placed points not carried between rig surfaces for version %s", sc.version.id)


def _carry_points_to_rig(sc: StageContext, rig_glb: Path, owner: Any, before: Any, turn: float) -> None:
    import numpy as np
    import trimesh

    old_glb = library.version_file(owner, "glb", sc.settings)
    old_clean = library.version_file(before, "glb", sc.settings)
    if old_glb is None or old_clean is None or (owner.metrics or {}).get("rigid"):
        return
    if _pose_state(owner.metrics) != _pose_state(sc.version.metrics):
        return  # turned against unturned, or cut against uncut: the surfaces differ by more than the shape change
    old, clean, new = (trimesh.load(str(f), force="mesh", process=False) for f in (old_glb, old_clean, rig_glb))
    if not len(old.faces) or not len(new.faces):
        raise ValueError("a rig with no surface")
    if abs(float(np.ptp(old.vertices[:, 1])) - float(np.ptp(clean.vertices[:, 1]))) > RIG_FRAME_M:
        return  # an older rig kept in another frame than its clean-up
    lib = library_hair(sc)
    hair = None
    if lib is not None:
        with np.load(lib["mesh"]) as d:  # already in the model file's axes
            hair = d["verts"][d["tris"]]
    path = Path(library.version_file(owner, "parts", sc.settings))
    moved, count, longest = carry_to(declared_parts.read_placed(path), old, new, turn, also=hair)
    if count:
        _store_carried(sc, path, moved, count, longest, turn)
        record_stiff_points(sc)


def stiff_points_for(sc: StageContext) -> list[dict[str, Any]]:
    """The stiff parts with points this run applies, canonical (see STIFF_PARAM)."""
    rows = declared_parts.for_stiff(declared_parts.read_placed(stiff_parts_path(sc)))
    return [{"name": r["name"], "locations": [[round(float(v), 4) for v in loc] for loc in r["locations"]]} for r in rows]


def _keep_parts_file(sc: StageContext) -> None:
    """Copy the parts file the stiff points come from into this rig version, so the points the person placed stay on
    the version (rig page, later moves and springs) and are not lost when the rig is made again from another rig."""
    if sc.file("parts") is not None:
        return
    found = stiff_parts_path(sc)
    if found is not None and Path(found).is_file():
        _hold(sc, Path(found))


def record_stiff_points(sc: StageContext) -> list[dict[str, Any]]:
    """Set the run's STIFF_PARAM from the points it will apply (None when there are none) and return them."""
    _keep_parts_file(sc)
    points = stiff_points_for(sc)
    sc.set_params(**{STIFF_PARAM: points or None})
    return points


async def _worn_region(sc: StageContext, rig_glb: Path, params: dict[str, Any], points: list[dict[str, Any]] | None = None) -> None:
    """Stiff parts (blender/worn_region.py, WP-69): each placed stiff part moves with the spine bone nearest its region.
    Applies `points` (the run's record, see record_stiff_points) or, when not given, the points stiff_points_for finds.
    Does nothing when no stiff part is placed. metrics.worn_region: {ok, points, meshes} or {reason}. Never raises."""
    if points is None:
        points = stiff_points_for(sc)
    if not points:
        return
    out = sc.dir / "rig_worn_region.glb"
    report = sc.dir / "worn_region.json"
    points_file = declared_parts.write_placed(sc.dir / "stiff_points.json", points)
    args = [rig_glb, out, "--report", report, "--points", points_file]
    try:
        await sc.blender("worn_region.py", args, log_name="worn_region.log",
                         timeout=sc.settings.blender_timeout_seconds)
        rep = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
        if rep.get("ok") and out.is_file() and out.stat().st_size > 0:
            shutil.copy2(rig_glb, sc.dir / "rig_before_worn_region.glb")
            shutil.move(str(out), str(rig_glb))
            sc.set_metrics(worn_region={"ok": True, "points": rep.get("points", []), "meshes": rep.get("meshes", [])})
        else:
            sc.set_metrics(worn_region={"ok": False, "reason": rep.get("reason") or "not run"})
    except Exception as e:  # noqa: BLE001
        sc.set_metrics(worn_region={"error": str(e)[:300]})


async def _skin_stretch(sc: StageContext) -> None:
    """metrics.skin_stretch (blender/skin_stretch.py, WP-18): the share of edges over 1.3 times their rest length in
    walk and run, per body region, measured on the animated GLB. Measure only: nothing is changed. Never raises."""
    anim = sc.dir / "anim.glb"
    if not anim.is_file():
        return
    out = sc.dir / "skin_stretch.json"
    try:
        await sc.blender("skin_stretch.py", [anim, out, "--clips", "walk,run"], log_name="skin_stretch.log",
                         timeout=sc.settings.blender_timeout_seconds)
        if out.is_file():
            sc.set_metrics(skin_stretch=json.loads(out.read_text(encoding="utf-8")))
    except Exception as e:  # noqa: BLE001
        sc.set_metrics(skin_stretch={"error": str(e)[:300]})


async def _limb_joins(sc: StageContext, rig_glb: Path) -> None:
    """metrics.limb_joins (limbjoins.measure, about a second of CPU, in a thread). Never raises."""
    try:
        sc.set_metrics(limb_joins=await asyncio.to_thread(limbjoins.measure, rig_glb))
    except Exception as e:  # noqa: BLE001
        sc.set_metrics(limb_joins={"measured": False, "reason": "error", "error": str(e)[:300]})


def limb_joins_check(m: dict[str, Any] | None, joins: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """The rig check `limb_joins` (warn) from metrics.limb_joins, with the leg-parting pass (metrics.joins) said in its
    text. None when the measure did not run (not a Mixamo-template rig, or an older version). The check carries its own
    help text (limbjoins.check_values; it is not in guidance.CHECK_GUIDE), like `fingers`."""
    j = joins or {}
    v = limbjoins.check_values(m, legs_parted=int(j.get("legs_parted") or 0),
                               legs_left_joined=bool(j.get("measured_only") and j.get("legs_found")))
    if v is None:
        return None
    c = quality.check("limb_joins", v["ok"], v["value"], v["limit"], vars=v["vars"])
    c["severity"] = "warn"
    c["help"] = v["help"]
    if not v["ok"]:
        c["fix"] = {**v["fix"], "label": v["fix_label"]}
        c["fix_label"] = v["fix_label"]
    return c


def springs_check(m: dict[str, Any] | None) -> dict[str, Any] | None:
    """The rig check `springs` from metrics.springs (vgac/springs.check_values), or None when it does not apply."""
    from .. import springs as springs_mod

    v = springs_mod.check_values(m)
    if v is None:
        return None
    return quality.check("springs", v["ok"], v["value"], v["limit"], vars=v["vars"])


async def _fingers(sc: StageContext, rig_glb: Path, params: dict[str, Any]) -> None:
    """Build the finger chains SkinToken left out, from the hand's own geometry (blender/finger_build.py), in place.
    Runs after rig_fix (the bones carry their Mixamo names) and before anything reads the skeleton (rig inspection, hit
    boxes, the moves, the export), so they all see the new bones. A hand that already has five fingers is untouched; a
    hand the skeleton saw as one lump gets nothing. metrics.finger_build: {Left, Right: {path, built, ...}} with path
    complete, tips, proportion or lump. Never raises. Setting build_fingers (default on) turns it off."""
    on = params.get("build_fingers", True) is not False
    sc.set_params(build_fingers=on)
    if not on:
        return
    out = sc.dir / "rig_fingers.glb"
    report = sc.dir / "finger_build.json"
    try:
        await sc.blender("finger_build.py", [rig_glb, out, "--report", report], log_name="finger_build.log", timeout=sc.settings.blender_timeout_seconds)
        rep = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
        sides = {s: {k: v for k, v in (rep.get(s) or {}).items() if k in ("path", "built", "peaks", "reach_m", "kept", "renamed", "reason", "chains", "error")}
                 for s in ("Left", "Right")}
        if sum(int(v.get("built") or 0) for v in sides.values()) and out.is_file() and out.stat().st_size > 0:
            shutil.copy2(rig_glb, sc.dir / "rig_before_fingers.glb")
            shutil.move(str(out), str(rig_glb))
        if report.is_file():
            sc.register("finger_build", report)
        sc.set_metrics(finger_build=sides)
    except Exception as e:  # noqa: BLE001
        sc.set_metrics(finger_build={"error": str(e)[:300]})


async def _finger_rigid(sc: StageContext, rig_glb: Path, params: dict[str, Any]) -> None:
    """Rigid finger segments (blender/finger_rigid.py), in place: every finger chain straight with its joints at the anatomical fractions, each
    segment's skin on its own bone with a short blend at each joint, the first bone stopping at the knuckle. Runs after the finger build and the
    lane naming and before the palm-down turn and everything that reads the skeleton. Skin only moves between a finger's own bones and the
    palm bone, so fingers SkinToken already separated stay separate. metrics.finger_rigid: {Left, Right: {straightened, skipped, verts}}.
    Never raises. Setting finger_rigid (default on) turns it off; off leaves the rig as it was."""
    on = params.get("finger_rigid", True) is not False
    sc.set_params(finger_rigid=on)
    if not on:
        return
    out = sc.dir / "rig_finger_rigid.glb"
    report = sc.dir / "finger_rigid.json"
    try:
        await sc.blender("finger_rigid.py", [rig_glb, out, "--report", report], log_name="finger_rigid.log", timeout=sc.settings.blender_timeout_seconds)
        rep = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
        sides = {s: {k: v for k, v in (rep.get(s) or {}).items() if k in ("straightened", "skipped", "verts")} for s in ("Left", "Right")}
        if any(v.get("straightened") for v in sides.values()) and out.is_file() and out.stat().st_size > 0:
            shutil.copy2(rig_glb, sc.dir / "rig_before_finger_rigid.glb")
            shutil.move(str(out), str(rig_glb))
        if report.is_file():
            sc.register("finger_rigid", report)
        sc.set_metrics(finger_rigid=sides)
    except Exception as e:  # noqa: BLE001
        sc.set_metrics(finger_rigid={"error": str(e)[:300]})


async def _palm_down(sc: StageContext, rig_glb: Path, params: dict[str, Any]) -> None:
    """Turn the hands from palm-forward to palm-down and re-bind (blender/palm_down.py), in place. The pictures show open
    palms forward, so the skeleton is fitted that way and the retarget's T-pose and Unity's Humanoid avatar keep it; every
    clip then shows palms forward. Needs the finger chains (the palm is read from them), so it runs after _fingers, and
    before anything reads the skeleton (rig inspection, hit boxes, sockets, the moves, the export). Three forearm twist bones
    per turned arm (Extra_ForeArmTwist_*) keep the forearm's thickness. metrics.palm_down: {Left, Right: {path turned or
    skipped, roll_deg, twist_bones, reason}}, the degrees each hand was turned. Never raises. Setting palm_down (default on)
    turns it off."""
    on = params.get("palm_down", True) is not False
    sc.set_params(palm_down=on)
    if not on:
        return
    out = sc.dir / "rig_palm_down.glb"
    report = sc.dir / "palm_down.json"
    try:
        await sc.blender("palm_down.py", [rig_glb, out, "--report", report], log_name="palm_down.log", timeout=sc.settings.blender_timeout_seconds)
        rep = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
        sides = {s: {k: v for k, v in (rep.get(s) or {}).items() if k in ("path", "roll_deg", "twist_bones", "reason")} for s in ("Left", "Right")}
        if any(v.get("path") == "turned" for v in sides.values()) and out.is_file() and out.stat().st_size > 0:
            shutil.copy2(rig_glb, sc.dir / "rig_before_palm_down.glb")
            shutil.move(str(out), str(rig_glb))
        if report.is_file():
            sc.register("palm_down", report)
        sc.set_metrics(palm_down=sides)
    except Exception as e:  # noqa: BLE001
        sc.set_metrics(palm_down={"error": str(e)[:300]})


PREFIX = "mixamorig:"
FINGER_NAMES = ("Thumb", "Index", "Middle", "Ring", "Pinky")
FINGER_WORDS = {"Thumb": "thumb", "Index": "index finger", "Middle": "middle finger", "Ring": "ring finger", "Pinky": "little finger"}
FINGER_BONES = 3  # bones per finger the game's humanoid skeleton uses; a fourth bone on a chain is spare
FINGERS_FULL = FINGER_BONES * len(FINGER_NAMES)


def finger_counts(bone_names: list[str] | None) -> dict[str, dict[str, int]] | None:
    """Finger bones per hand and per finger, from the mapped bone names: {"Left": {"Thumb": 3, "Index": 3, ...}, "Right": ...}.
    Only bones 1 to 3 of a finger count (a fourth is spare). None when the skeleton has no LeftHand and RightHand bone
    (not a mapped humanoid: the check does not apply)."""
    names = set(bone_names or [])
    if f"{PREFIX}LeftHand" not in names or f"{PREFIX}RightHand" not in names:
        return None
    out: dict[str, dict[str, int]] = {}
    for side in ("Left", "Right"):
        out[side] = {f: sum(1 for k in range(1, FINGER_BONES + 1) if f"{PREFIX}{side}Hand{f}{k}" in names) for f in FINGER_NAMES}
    return out


def _hand_chains(segments: list[dict[str, Any]] | None, side: str) -> int | None:
    """How many chains hang below one wrist bone in the stored skeleton (None when unknown). One chain means the
    skeleton saw the hand as a single lump (a mitten or fused fingers)."""
    if not segments:
        return None
    wrist = f"{PREFIX}{side}Hand"
    kids = [s for s in segments if s.get("parent") == wrist]
    return len(kids)


FINGER_OFF_SKIN_CM = 1.5  # a finger chain with a joint outside the hand's skin by more than this is not on the hand (blender/finger_skin.py:
#                            inside a closed skin counts as on it; rig_info stores the worst distance outside)


def finger_order_found(segments: list[dict[str, Any]] | None, side: str) -> list[str] | None:
    """The four fingers of one hand in lane order from the thumb, re-derived from the skeleton's own geometry (blender/rig_fix.py
    finger_lane_order), as the finger names; None when the hand has no thumb and four finger chains."""
    if not segments:
        return None
    from ..blender import rig_fix

    by = {s["name"]: s for s in segments}
    hand = f"{PREFIX}{side}Hand"
    chains = {f: [f"{hand}{f}{i}" for i in (1, 2, 3)] for f in FINGER_NAMES}
    if hand not in by or not all(n in by for ch in chains.values() for n in ch):
        return None
    import numpy as np

    bs = rig_fix.Bones([{"name": s["name"], "parent": s.get("parent"), "head": s["head"], "tail": s.get("tail", s["head"])} for s in segments])
    rest = [chains[f][0] for f in FINGER_NAMES if f != "Thumb"]
    order = rig_fix.finger_lane_order(bs, bs.pos[hand], chains["Thumb"][0], rest, {c[0]: c for c in chains.values()}, np.array([0.0, -1.0, 0.0]))
    return [next(f for f in FINGER_NAMES if chains[f][0] == b) for b in order]


def fingers_check(bone_names: list[str] | None, segments: list[dict[str, Any]] | None = None,
                  build: dict[str, Any] | None = None, chains: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """The rig check `fingers` (warn): every hand has all five fingers of three bones. None when the skeleton is not a
    mapped humanoid. `build` is metrics.finger_build (what the finger build did per hand). A hand that has all five fingers must
    also have them named in lane order from the thumb (re-derived from the segments) and every chain on the hand's skin (`chains`
    is rig_info's finger_chains: the worst joint's distance outside the skin in cm per finger, 0 when inside). The check carries its own help text (it
    is not in guidance.CHECK_GUIDE)."""
    counts = finger_counts(bone_names)
    if counts is None:
        return None
    total = sum(sum(h.values()) for h in counts.values())
    lacking: dict[str, list[str]] = {}
    for side, h in counts.items():
        miss = [f for f in FINGER_NAMES if h[f] < FINGER_BONES]
        if miss:
            lacking[side] = miss
    c = quality.check("fingers", not lacking, total, 2 * FINGERS_FULL,
                      vars={"left": counts["Left"], "right": counts["Right"], "lacking": {k.lower(): v for k, v in lacking.items()}})
    c["severity"] = "warn"
    paths = {side: (((build or {}).get(side) or {}).get("path")) for side in ("Left", "Right")}
    made = [side for side, pth in paths.items() if pth in ("tips", "proportion") and int(((build or {}).get(side) or {}).get("built") or 0)]
    c["vars"]["finger_build"] = paths
    # Five fingers on each hand, but named in the wrong order, or a chain off the hand's skin: still a fault.
    wrong_order: dict[str, list[str]] = {}
    off_skin: dict[str, dict[str, float]] = {}
    if not lacking:
        for side in ("Left", "Right"):
            found = finger_order_found(segments, side)
            if found is not None and found != [f for f in FINGER_NAMES if f != "Thumb"]:
                wrong_order[side] = found
            far = {f: cm for f, cm in (((chains or {}).get(side)) or {}).items() if cm is not None and cm > FINGER_OFF_SKIN_CM}
            if far:
                off_skin[side] = far
    if wrong_order or off_skin:
        c["passed"], c["ok"] = False, False
        c["vars"].update(wrong_order={k.lower(): v for k, v in wrong_order.items()}, off_skin={k.lower(): v for k, v in off_skin.items()})
        parts = []
        if wrong_order:
            sides = " and ".join(s.lower() for s in wrong_order)
            parts.append(f"The fingers on the {sides} {'hands are' if len(wrong_order) == 2 else 'hand are'} named out of order (counting from the thumb they are "
                         "not index, middle, ring, little finger). All the bones are there and the hand still closes, but anything that treats the fingers "
                         "one by one, such as Unity's finger settings or a move that curls one finger, would bend the wrong one.")
        if off_skin:
            sides = " and ".join(s.lower() for s in off_skin)
            worst = max(cm for d in off_skin.values() for cm in d.values())
            parts.append(f"A finger bone chain on the {sides} {'hands lies' if len(off_skin) == 2 else 'hand lies'} outside the hand's skin (up to {worst:.0f} cm away), "
                         "so that finger would not move with the skin it belongs to.")
        c["help"] = " ".join(parts) + " Rigging again names and places them again; if it comes back the same, the model's hand is the cause."
        c["fix"] = {"stage": "rig", "params": {}, "label": "Rig again"}
        c["fix_label"] = "Rig again"
        return c
    if not lacking and made:
        both = len(made) == 2
        c["help"] = (f"{'Both hands have' if both else 'The ' + made[0].lower() + ' hand has'} all five fingers. The skeleton step left some finger "
                     "bones out, so the missing fingers were built from the shape of the hand. They sit where the model's fingers are, but they are "
                     "estimates: fingers that touch in the model bend together, so a closed hand can look stiffer than a real one.")
        return c
    if not lacking:
        c["help"] = "Both hands have all five fingers (thumb, index, middle, ring and little finger), so a hand can close, grip and point in the game."
        return c
    parts = []
    for side, miss in lacking.items():
        have = [f for f in FINGER_NAMES if f not in miss]
        if not have:
            parts.append(f"the {side.lower()} hand has no finger bones")
        else:
            parts.append(f"the {side.lower()} hand has only the {_join_words([FINGER_WORDS[f] for f in have])} "
                         f"(missing the {_join_words([FINGER_WORDS[f] for f in miss])})")
    what = " and ".join(parts)
    one = len(lacking) == 1
    what = what[0].upper() + what[1:] + "."
    lumps = [s for s in lacking if paths.get(s) == "lump" or _hand_chains(segments, s) == 1]
    if lumps:
        cause = ("The cause is the model's hands, not the skeleton: the model's " + ("hand is a single lump" if one else "hands are single lumps") + " (mittens or fingers fused together), "
                 "and no skeleton can place finger bones inside a lump. ")
        todo = ("Making the 3D model again with \"Open the hands first (hands only)\" turned on, or making the side views again with \"Pose for 3D first\" "
                "turned on, gives the hands separate fingers; then rig again.")
        fix = {"stage": "mesh", "params": {"hand_edit": True}}
        label = "Build the 3D model again with open hands"
    else:
        cause = ("The skeleton step did not place every finger bone, although the model's hand may have enough shape for it. "
                 "Where the fingers are pressed together or small in the model, the skeleton step leaves them out. ")
        todo = ("Rigging again sometimes gives a fuller hand, but in our tests it usually came out the same. "
                "A model with clearly separate fingers (\"Pose for 3D first\" in the side views step, or \"Open the hands first (hands only)\" in the 3D model step) "
                "is the dependable fix; then rig again.")
        fix = {"stage": "rig", "params": {}}
        label = "Rig again"
    c["help"] = (f"{what} In the game {'that hand cannot' if one else 'those hands cannot'} close into a fist, grip an item with {'its' if one else 'their'} fingers or point, "
                 "and the missing fingers stay stiff when the hand moves. The character still passes Unity's humanoid check and moves normally. "
                 f"{cause}{todo}")
    c["fix"] = {**fix, "label": label}
    c["fix_label"] = label
    return c


def _join_words(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _faithful_max(rep: dict[str, Any]) -> float | None:
    """Largest angle between a source limb segment and the same target segment over every library clip (the IK
    that plants the feet accounts for most of it)."""
    vals = [v.get("max_deg") for d in (rep.get("detail") or {}).values() for v in (d.get("segment_angle") or {}).values()]
    vals = [float(v) for v in vals if v is not None]
    return round(max(vals), 1) if vals else None


def link_textures(sc: StageContext) -> None:
    """The rig version shows the maps that ship: the clean-up step's (which may have painted the face or corrected the
    colours), else the mesh stage's."""
    from .prep import link_textures as _lt

    _lt(sc, stages=("prep",) if sc.stage_version("prep") is not None else ("mesh",))


def _carry_soft_spots(sc: StageContext) -> None:
    """Carry over any saved `.soft.json` sidecar from the asset's most recent prior rig version."""
    from .. import soft_tissue, softgate
    from ..db import Version
    from sqlalchemy import select

    target_glb = sc.file("anim_glb") or sc.file("glb")
    if target_glb is None or not Path(target_glb).is_file():
        return
    dest = soft_tissue.sidecar_path_for(target_glb)
    if dest.is_file():
        return
    db = getattr(sc, "db", None)
    if db is None:
        return
    prior = db.scalars(
        select(Version)
        .where(Version.asset_id == sc.asset.id, Version.stage == "rig", Version.id != sc.version.id)
        .order_by(Version.created_at.desc())
    ).all()
    for prev in prior:
        for key in ("anim_glb", "glb"):
            p = library.version_file(prev, key, sc.settings)
            if p is None:
                continue
            saved = softgate.read_sidecar(p)
            if saved["source"] is None:
                continue
            if saved["source"] == "person":  # an emptied list too: the person removed every spot
                softgate.write(target_glb, saved["spots"], "person", saved["preset"])
                sc.set_metrics(soft_spots_carried=len(saved["spots"]))
            return


async def _soft_motion(sc: StageContext) -> None:
    """Soft motion by default (vgac/softgate.py): a person's saved spots are carried over, else the spots the asset's
    materials and parts allow are applied, and baked into the copy of the animated model that export takes."""
    from .. import softgate

    anim = sc.file("anim_glb")
    db = getattr(sc, "db", None)
    if anim is None or db is None or not Path(anim).is_file():
        return
    _carry_soft_spots(sc)
    sc.progress(0.97, "soft motion")
    record = await asyncio.to_thread(softgate.run, db, sc.version, sc.asset, sc.category, sc.settings, Path(anim))
    sc.set_metrics(soft_motion=record)


async def judge(sc: StageContext) -> None:
    await _finish_full(sc)
    await _soft_motion(sc)
    info_path = sc.file("rig_info")
    if sc.version.metrics.get("rigid"):
        checks = quality.rig_checks({"bones": sc.version.metrics.get("bones", 0)}, rig_expected=False,
                                    moving_parts=sc.version.metrics.get("moving_parts"))
    elif info_path is not None:
        checks = quality.rig_checks(json.loads(Path(info_path).read_text()), rig_expected=True,
                                    group_per_vertex=redo.used(sc.version).get("group_per_vertex"))
    else:
        checks = quality.rig_checks({"bones": sc.version.metrics.get("bones", 0)}, rig_expected=True)
    if sc.version.metrics.get("anim_glb") or sc.file("anim_glb") or sc.version.metrics.get("anim_error"):
        m = sc.version.metrics
        if m.get("rig_restore") is not None:
            checks.append(quality.check("rig_restore", bool(m["rig_restore"].get("ok")), bool(m["rig_restore"].get("ok")), True))
            uvc = quality.uv_transfer_check(m["rig_restore"].get("uvs"))  # WP-92: warning only
            if uvc is not None:
                checks.append(uvc)
        clips, missing = m.get("clips") or [], m.get("missing_clips") or []
        checks.append(quality.check("clips", bool(clips) and not missing, clips, clips + missing, vars={"missing": missing}))
        # The move library was meant to run (humanoid, automatic or library) but gave no clips.
        if m.get("library_skipped") is None and "library_clips" in m and (m.get("library_clips") or m.get("retarget_error")):
            lib = m.get("library_clips") or []
            checks.append(quality.check("library_clips", bool(lib) and not m.get("retarget_error"), len(lib), ">0",
                                        vars={"count": len(lib), "reason": m.get("retarget_error") or ""}))
        # A humanoid whose chosen clip library is not on disk: a warning (owner decision D12), not a stop.
        if m.get("library_missing"):
            checks.append(quality.check("library_missing", False, ", ".join(m["library_missing"]), "found on this PC",
                                        vars={"library": ", ".join(m["library_missing"])}))
        # Moves the person added ("Add a move"): every one made, or which were not and why.
        added = [x for x in (m.get("moves") or []) if isinstance(x, dict) and x.get("added")]
        if added:
            missing_added = [x.get("label") or x.get("name") for x in added if not x.get("made", True)]
            made_n = len(added) - len(missing_added)
            why = "; ".join(sorted({str(v) for v in (m.get("added_moves_reasons") or {}).values() if v}))
            checks.append(quality.check("added_moves", not missing_added, made_n, len(added),
                                        vars={"missing": missing_added, "reason": (why[:1].upper() + why[1:] + ".") if why else ""}))
        if sc.asset.category in ("quadruped", "multileg") and m.get("legs_total"):
            checks.append(quality.check("legs_moved", (m.get("legs_moved") or 0) >= m["legs_total"], m.get("legs_moved"), m["legs_total"]))
        if sc.asset.category == "winged":
            checks.append(quality.check("wings_found", bool(m.get("wings_found")), bool(m.get("wings_found")), True))
        sp = springs_check(m.get("springs"))
        if sp is not None:
            checks.append(sp)
        hb = hair_bound_check(m)
        if hb is not None:
            checks.append(hb)
    if not sc.version.metrics.get("rigid") and info_path is not None:
        info = json.loads(Path(info_path).read_text())
        fc = fingers_check(info.get("bone_names"), info.get("bone_segments"), sc.version.metrics.get("finger_build"), info.get("finger_chains"))
        if fc is not None:
            checks.append(fc)
    lj = limb_joins_check(sc.version.metrics.get("limb_joins"), sc.version.metrics.get("joins"))
    if lj is not None:
        checks.append(lj)
    if not sc.version.metrics.get("rigid") and sc.asset.category in HITBOX_CATEGORIES:
        hb_path = sc.file("hitboxes")
        doc = json.loads(Path(hb_path).read_text()) if hb_path is not None else None
        checks += hitbox_checks(doc, sc.version.metrics.get("hitbox_error"))
    sc.set_metrics(**quality.summarise(checks))


async def run(sc: StageContext, params: dict[str, Any]) -> None:
    await _rig(sc, params)


async def refine(sc: StageContext, instruction: str, view: str | None, mask_png: Path | None, params: dict[str, Any]) -> None:
    parent = sc.parent
    merged = {**redo.for_run(sc, {}), **params, "instruction": instruction}
    await _rig(sc, merged)


async def adjust(sc: StageContext, params: dict[str, Any]) -> None:
    parent = sc.parent
    parent_params = redo.used(parent)
    merged = {**redo.for_run(sc, {}), **params}
    if parent is not None and only_hitbox_change(parent_params, params) and await refit(sc, parent, merged):
        return
    parts = reuse_change(parent_params, params) if parent is not None else None
    if parts and await reuse(sc, parent, merged, parts):
        return
    merged.pop(KEEP_MARKER, None)
    await _rig(sc, merged)
