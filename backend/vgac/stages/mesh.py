"""Stage 3, mesh and texture (instance A).

trellis (default): TRELLIS.2 shape + texture + native post chain from one RGBA cutout, output model.glb with
base_color, metallic, roughness, normal and ao PNGs, decimated to the category/platform triangle budget.
hy3d: Hunyuan3D-2mv from the four turnaround views over white (shape only, Tencent licence recorded).
builder (trellis engine only): "trellis2" (the default) builds from one picture; "pixal3d" builds from the front, left,
back and right cut-outs of step 2 with graphs/pixal3d.py (same output, same post chain, colour rebuilds and audit). A
Pixal3D build records input_view "front" (the picture the model is posed to and painted from first) and the camera angle
it used (metrics.camera_fov_deg, with camera_fov_source "picture" for MoGe-2's estimate of the front picture, the default,
or "chosen" for the version's camera_angle). It is refused, in plain words, when its files are missing (vgac/pixal3d.py)
and on the bald route (no bald back picture is drawn); it never edits the picture (no hand edit, no described edit) and
never builds the head on its own. The builder is in params.builder, metrics.builder and metrics.recipe.mesh.builder.
The default triangle target sits 2 percent under the budget so prep need not decimate again (G05 a). UnwrapMesh
padding is max(4, texture / 256) texels and every map is grown max(8, texture / 128) texels into the empty space
after the bake (G03); metrics record the atlas share used, the measured gutter and the UV hash of the baked mesh.
After the job: silhouette audit at 15-degree steps against the turnaround cutouts (Blender on the host).
refine with an instruction edits the picture first (TRELLIS only): the input view's cutout over white goes through the
Qwen instruction edit on the picture card (the concept card, else this job's card) with "keep everything else the same"
words after the person's, BiRefNet cuts it out, and the model is built from that cutout (files edited_picture and
edited_cutout, params picture_edit and edit_seed). A refine of an edited version edits the edited picture again; adjust
(Fine-tune) of one keeps its edited picture. A Resume keeps an edit already made. Hunyuan3D builds from all four views,
so its refine still only re-runs with a new seed and records the instruction. adjust re-runs with merged params.

Recipes (reference.recipe): when the version does not choose them, the triangle target is the recipe's share of the
budget (a quarter for low-poly, 40 percent for Retro 64) and the texture size the recipe's cap (never over the
platform's). A look without surface bumps (mesh.normal_map false) never registers the normal map the builder bakes,
and its model.glb loses its copy. The checks measure against the recipe's targets, and say so.

Full budget build (params full_budget; category file build_at_platform_budget, buildings): under a look that asks for
fewer triangles than the platform allows (Low-poly) the TRELLIS target and the texture size are the platform's, and the
clean-up step reduces to the look's budget (prep_triangle_limit) and shrinks the maps. The 3D step's checks measure it
against the platform budget.

More triangles on the head (vgac/headtris.py): for humanoids in a look that keeps the full budget with smooth shading,
the TRELLIS target is headtris.HEAD_ROOM times the usual one (params head_room). The model is over the budget on
purpose; its triangle_budget check measures it against its own target and says why. The clean-up step decimates it back
to the budget with the head kept, and the rig step refuses a model that is still over (headtris.handoff_problem).

Colour against the picture (vgac/texcolour.py): TRELLIS sometimes predicts a near-black base colour from a bright
picture. Each build's base colour is measured against the picture; while it is under texcolour.RATIO_MIN the model is
built again with the next seed (texcolour.MAX_TRIES builds in all), the closest is kept, and its seed becomes the
version's seed (first_seed keeps the one it started from). Check texture_matches_picture (block) when even the closest
is too dark.

Hair from the library (vgac/hairlib.py, docs/HAIR-LIBRARY-PLAN.md sections 2 and 5): when the version's hair_source is
"library" (an explicit param, else the asset's setting), the model is built from the bald counterpart of its input
view (concept and front: bald_front_cutout; quarter: bald_quarter_cutout), the silhouette audit compares against the
bald front, left and right (no back) and texture_matches_picture against the picture it was built from; at the end
the library's hairstyles are ranked on the bald model (hairfit.rank) and the hair_fit check reports the best. A
missing bald picture is a plain error, never a quiet fall back to the haired one. An explicit hair_source "model" (the
hair_fit Fix) also sets the asset back to today's hair. Hunyuan3D always builds today's hair.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import time
from pathlib import Path
from typing import Any

from .. import buildpose, change_words, colourmatch, declared_parts, facing, guidance, hairlib, headgraft, heavywork, headtris, imaging, library, meshgeom, normalfix, quality, redo, reference, spikecheck, steptime, texcolour, texfidelity
from ..comfy import ComfyClient, ComfyError
from ..db import Version
from ..graphs.hy3d import HY3D_VIEWS, hy3d_graph
from ..graphs.pixal3d import FOV_NODE, PIXAL3D_VIEWS, pixal3d_graph
from ..graphs.qwen_edit import edit_graph
from ..graphs.trellis import IMAGE_NODES, UNWRAP_PADDING_MAX, convert_graph
from ..imaging import (VIEW_YAW, atlas_used, best_alignment, contact_sheet, dilate_png, dilation_px, gutter_px, image_size,
                       load_uv_mesh, rasterise_uv, silhouette, unwrap_padding, uv_hash)
from .base import StageContext, random_seed
from .concept import stage_recipe
from .turnaround import POSE_GUARD_RETRIES, SECOND_QUARTER, THREEQ_ARM_RANGE, pose_check

TEXTURE_KEYS = ("base_color", "metallic", "roughness", "normal", "ao")
# G05 (a): the mesh stage aims this far under the platform budget so prep does not have to decimate again.
BUDGET_HEADROOM = 0.98


def _silhouette_match(views_dir: Path, yaws, refs: dict[str, Path]) -> dict[str, Any]:
    """Rendered silhouettes against the reference cutouts, best yaw alignment. Pure CPU work, run in a thread."""
    rendered = {yaw: silhouette(views_dir / f"shade_{yaw}.png") for yaw in yaws}
    ref_sils = {v: silhouette(p) for v, p in refs.items()}
    best = best_alignment(ref_sils, rendered)
    # every turn's score, so the facing decision can see how narrowly the best turn won (facing.margin)
    best["turn_scores"] = facing.turn_scores(ref_sils, rendered)
    return best


def _input_image(sc: StageContext, input_view: str) -> Path:
    edited = _edited_cutout(sc)
    if edited is not None:
        return edited  # built from the picture its instruction edited (made from the bald view when the hair is the library's)
    if hairlib.is_library(sc):
        # Built bald on purpose: the bald counterpart of the view, and never the haired picture.
        key = "bald_front_cutout" if input_view in ("concept", "front") else f"bald_{input_view}_cutout"
        p = sc.lineage_file(key, ("turnaround",))
        if p is None:
            raise FileNotFoundError(f"Hair from the library needs the bald {key[5:-7]} picture from Check all sides, and "
                                    "it is missing. Make the bald picture again in Check all sides, or use the hair built "
                                    "with the 3D model.")
        return p
    if input_view == "concept":
        posed = _pose_ready_cutout(sc)  # the turnaround's pose-ready picture, when it made one
        if posed is not None:
            return posed
        p = sc.lineage_file("cutout", ("concept",))
        if p is None:
            raise FileNotFoundError("no concept cutout in lineage")
        return p
    p = sc.lineage_file(f"{input_view}_cutout", ("turnaround",))
    if p is None:
        raise FileNotFoundError(f"no turnaround view {input_view!r} in lineage")
    return p


def _pose_ready_cutout(sc: StageContext) -> Path | None:
    """The pose-ready cut-out the side views were drawn from: the nearest Check all sides version's own. A bald-only
    change copies its parent's views without the pose files, so with the model's own hair they are read from the
    version it copied. (The bald pictures such a change draws start from the concept, so they have no pose-ready one.)"""
    p = sc.lineage_file("pose_ready_cutout", ("turnaround",))
    if p is not None or not hasattr(sc, "stage_version") or hairlib.is_library(sc):
        return p
    v = sc.stage_version("turnaround")
    while v is not None and (getattr(v, "params", None) or {}).get("bald_only") and v.parent_version_id:
        v = sc.db.get(Version, v.parent_version_id)
        p = library.version_file(v, "pose_ready_cutout", sc.settings) if v is not None else None
        if p is not None:
            return p
    return None


# Which three-quarter view the builder is given (docs/MESH-RESEARCH.md, part 4 method 1). The builder joins body parts
# wherever its one picture shows them touching, so a `quarter` view redrawn with the arms down (the worst realistic run,
# M1-outfit1) gives fused arms, while the other three-quarter view of the same run kept the pose and gave free arms and
# open hands. For a humanoid whose build view is not set by hand, both three-quarter views are measured against the
# person's picture with step 2's pose_held measure (turnaround.pose_check, three-quarter limits); `quarter` is used
# unless it lost the pose and `quarter2` kept it.
# UNTESTED ON A CARD: the model's facing after a build from quarter2 (the facing tests should absorb it), and the rebuild itself.
# input_view_origin is recorded only when this step switched the view ("pose"); a recorded view that is that one, or the
# category's default, is decided again on every build, and any other recorded view was the person's. So a person who
# picks `quarter` by hand gets the default's behaviour (the chooser may still switch it).
BUILD_VIEW_ORIGINS = ("pose", "four_views")  # four_views: the front a Pixal3D build recorded (never a choice)


def pick_build_view(first: dict[str, Any] | None, second: dict[str, Any] | None) -> tuple[str, str]:
    """(the view to build from, why) from the pose_held checks of `quarter` and `quarter2` (None: not measurable).
    why: kept (quarter held, or nothing to compare), switched (quarter lost it and quarter2 kept it), both_lost."""
    if first is None or first["ok"]:
        return "quarter", "kept"
    if second is not None and second["ok"]:
        return SECOND_QUARTER, "switched"
    return "quarter", ("both_lost" if second is not None else "kept")


def _pose_cutouts(sc: StageContext) -> tuple[Path | None, dict[str, Path]]:
    """(the person's picture's cut-out, the pictures the builder would be given for quarter and quarter2); a view whose
    picture is missing (the bald one of a library hairstyle too) is left out."""
    ref = _pose_ready_cutout(sc) or sc.lineage_file("cutout", ("concept",))
    pics: dict[str, Path] = {}
    for v in ("quarter", SECOND_QUARTER):
        try:
            p = _input_image(sc, v)
        except FileNotFoundError:
            continue
        if p is not None and Path(p).is_file():
            pics[v] = Path(p)
    return (Path(ref) if ref is not None and Path(ref).is_file() else None), pics


def _measure_build_views(ref: Path, pics: dict[str, Path]) -> dict[str, dict[str, Any]]:
    r = imaging.pose_extents(ref)
    return {v: pose_check(v, imaging.pose_extents(p), r) for v, p in pics.items()}


async def choose_build_view(sc: StageContext, view: str) -> dict[str, Any]:
    """The build view for a humanoid started from the default `quarter`: {view, why, measures}; why "none" when nothing
    was measured (not a humanoid, the default is another view, a picture edit, no picture to compare with)."""
    out: dict[str, Any] = {"view": view, "why": "none", "measures": {}}
    if sc.asset.category != "humanoid" or view != "quarter" or _edited_cutout(sc) is not None:
        return out
    ref, pics = _pose_cutouts(sc)
    if ref is None or "quarter" not in pics:
        return out
    try:
        checks = await asyncio.to_thread(_measure_build_views, ref, pics)
    except Exception:  # noqa: BLE001  (a picture that cannot be measured: build from quarter, as before)
        return out
    chosen, why = pick_build_view(checks.get("quarter"), checks.get(SECOND_QUARTER))
    out.update(view=chosen, why=why, measures={v: {"arm": c["value"], "leg": c["leg_ratio"], "ok": c["ok"]} for v, c in checks.items()})
    return out


def build_view_words(rec: dict[str, Any] | None) -> str | None:
    """The plain sentence for a build view decision (metrics.build_view), None when nothing was measured."""
    if not rec or rec.get("why") in (None, "none"):
        return None
    if rec["why"] == "switched":
        return ("Built from the other three-quarter view, because the first one had lost the pose of the arms and legs in your "
                "picture and the other one kept it. Arms held clear of the body in the picture are not fused to it in the model.")
    if rec["why"] == "both_lost":
        return ("Both three-quarter views have the arms or legs in a different place from your picture, so the 3D model can "
                "grow the arms into the body. Draw the side views again before building.")
    return "The three-quarter view the model was built from has the arms and legs where they are in your picture."


def build_view_check(metrics: dict[str, Any]) -> dict[str, Any] | None:
    """The pose_held_build check (warn): fails only when both three-quarter views lost the pose; None when not measured."""
    rec = (metrics or {}).get("build_view")
    if not rec or rec.get("why") in (None, "none"):
        return None
    m = (rec.get("measures") or {}).get(rec.get("view") or "quarter") or {}
    return quality.check("pose_held_build", rec["why"] != "both_lost", m.get("arm"), list(THREEQ_ARM_RANGE),
                         vars={"switched": rec["why"] == "switched", "words": build_view_words(rec)})


def default_target_faces(budget_triangles: int | None, unlimited: bool = False) -> int:
    """The triangle target when the version does not set one: the platform budget less a little headroom, so the weld
    and hole filling in prep do not push the model over the budget and force a second decimation (and a re-bake).
    A platform with no triangle limit (unlimited, Max detail) asks for 0: the builder keeps its whole mesh. The 20000
    fallback is for a missing budget on the other platforms only, never for an unlimited one."""
    if unlimited:
        return 0
    if not budget_triangles:
        return 20000
    return max(500, int(int(budget_triangles) * BUDGET_HEADROOM))


# The fewest triangles a recipe's target may ask the builder for.
RECIPE_FACES_MIN = 200


def recipe_target_faces(rec: dict[str, Any], budget_triangles: int | None, unlimited: bool = False) -> int:
    """The triangle target from the recipe: its share of the budget (reference.recipe mesh.triangles) less the same
    headroom as the budget default; the budget default itself when the recipe keeps the full budget. Unlimited: the
    look's own ceiling (its triangle_cap) less the headroom, or 0 when the look sets none."""
    t = (rec.get("mesh") or {}).get("triangles")
    if unlimited:
        return max(RECIPE_FACES_MIN, int(int(t) * BUDGET_HEADROOM)) if t else 0
    if not t or not budget_triangles or int(t) >= int(budget_triangles):
        return default_target_faces(budget_triangles)
    return max(RECIPE_FACES_MIN, int(int(t) * BUDGET_HEADROOM))


def full_budget_applies(rec: dict[str, Any], budget: dict[str, Any], category_id: str | None) -> bool:
    """Whether the 3D step builds at the platform's triangle and texture budget and leaves the reduction to the look's
    budget to the clean-up step: a category that asks for it (`build_at_platform_budget` in its file) under a look that
    asks for less than the platform allows (Low-poly) and has no bake size of its own (Retro 64 keeps its route)."""
    m = rec.get("mesh") or {}
    if not category_id or m.get("bake_texture"):
        return False
    try:
        if not reference.category(category_id).get("build_at_platform_budget"):
            return False
    except KeyError:
        return False
    t, platform = m.get("triangles"), budget.get("triangles")
    if budget.get("unlimited"):
        return bool(t)  # no platform limit: any look ceiling is the reduction target, and the build is left whole
    return bool(t and platform and int(t) < int(platform))


def resolve_targets(rec: dict[str, Any], params: dict[str, Any], budget: dict[str, Any], category_id: str | None = None) -> dict[str, Any]:
    """{target_faces, target_faces_source, texture_size, texture_source}: the version's choice ("chosen"), else the
    recipe's ("recipe"; the platform budget for looks that keep it). With category_id, when the look and category get
    more triangles on the head (headtris.applies) and the target is the recipe's, the target is headtris.HEAD_ROOM
    times larger and the result has head_room: the clean-up step decimates back to the budget with the head kept.
    When full_budget_applies, the target and the texture size are the platform's and the result has full_budget: the
    clean-up step reduces to the look's budget (prep_triangle_limit) and shrinks the maps."""
    m = rec.get("mesh") or {}
    room = None
    full = full_budget_applies(rec, budget, category_id)
    if params.get("target_faces"):
        faces, fsrc = int(params["target_faces"]), "chosen"
    else:
        unlimited = bool(budget.get("unlimited"))
        faces, fsrc = recipe_target_faces(rec, budget.get("triangles"), unlimited), "recipe"
        if full:
            faces = default_target_faces(budget.get("triangles"), unlimited)
        if category_id is not None and budget.get("triangles") and headtris.applies(rec, category_id):
            faces, room = headtris.room_target(faces), headtris.HEAD_ROOM
    if params.get("texture_size"):
        tex, tsrc = int(params["texture_size"]), "chosen"
    elif full:
        tex, tsrc = int(budget.get("texture") or 2048), "recipe"
    else:
        # a look that paints at a larger size than it ships (Retro 64) bakes at that size; the clean-up shrinks it
        tex, tsrc = int(m.get("bake_texture") or m.get("texture") or budget.get("texture") or 2048), "recipe"
    out = {"target_faces": faces, "target_faces_source": fsrc, "texture_size": tex, "texture_source": tsrc}
    if room:
        out["head_room"] = room
    if full and fsrc == "recipe":
        out["full_budget"] = True
    return out


def resolve_padding(params: dict[str, Any], tex: int) -> int:
    """UnwrapMesh padding in texels: the version's padding, else max(4, texture / 256), within the node's 1 to 16."""
    p = params.get("padding")
    # The unwrap node leaves about half its padding as real space between pieces (measured live: 8 asked, 4 found),
    # so ask for double the target; the node's own limit is 16.
    value = int(p) if p not in (None, "") else 2 * unwrap_padding(tex)
    return max(1, min(UNWRAP_PADDING_MAX, value))


def finish_maps(glb: Path, maps: dict[str, Path], tex: int) -> dict[str, Any]:
    """G03 after the bake: grow every map max(8, size / 128) texels into the empty texture space (nearest colour), and
    measure the layout: share of the atlas used, gutter between pieces, and the UV hash of the mesh the maps were
    baked on. Pure CPU work, run in a thread."""
    uvm = load_uv_mesh(glb)
    if uvm is None:
        return {}
    masks: dict[int, Any] = {}
    grown = {}
    for key, path in maps.items():
        size = image_size(path)[0]
        if size not in masks:
            masks[size] = rasterise_uv(uvm, size)["labels"]
        px = dilation_px(size)
        dilate_png(path, masks[size] > 0, px)
        grown[key] = px
    labels = masks.get(tex) if tex in masks else rasterise_uv(uvm, tex)["labels"]
    pad = unwrap_padding(tex)
    return {"atlas_used": round(atlas_used(labels), 4), "texture_padding_px": gutter_px(labels, pad // 2 + 2),
            "dilated_px": grown, "bake_mesh_hash": uv_hash(uvm)}


DEFAULT_TEX_STEPS = 24  # the texture sampler's steps (graphs/trellis.py); 12 on request (Adjust)
DEFAULT_BUILDER = "trellis2"


def builder_of(params: dict[str, Any] | None) -> str:
    """The version's builder: "trellis2" unless it names another of reference.MESH_BUILDERS."""
    b = (params or {}).get("builder") or DEFAULT_BUILDER
    if b not in reference.MESH_BUILDERS:
        raise ValueError(f"unknown 3D builder {b!r}")
    return b


def four_views(sc: StageContext) -> dict[str, Path]:
    """The front, left, back and right cut-outs of step 2 for the four-view build; a plain error when one is missing."""
    if hairlib.is_library(sc):
        raise ValueError("The four-view builder (Pixal3D) builds the hair with the model; it cannot build with hair from the "
                         "library, because no bald back picture is drawn. Use TRELLIS.2, or the hair built with the 3D model.")
    out: dict[str, Path] = {}
    for v in PIXAL3D_VIEWS:
        p = sc.lineage_file(f"{v}_cutout", ("turnaround",))
        if p is None or not Path(p).is_file():
            raise FileNotFoundError(f"The four-view builder (Pixal3D) needs the {v} picture from Check all sides, and it is missing. "
                                    "Draw the side views again, or use TRELLIS.2.")
        out[v] = Path(p)
    return out


def recipe_with_builder(rec: dict[str, Any], builder: str) -> dict[str, Any]:
    """metrics.recipe for the 3D step: the recipe's mesh and surface sections, the mesh section with the builder used."""
    out = reference.recipe_record(rec, "mesh", "surface")
    out["mesh"] = {**(out.get("mesh") or {}), "builder": builder}
    return out


def default_builder(sc: StageContext, params: dict[str, Any]) -> tuple[str, str | None]:
    """(builder, note) for a 3D step that names no builder. A builder named in the params (the person's choice, or the
    one a version was built with) always wins. Otherwise the category's `builder_default` (data/categories) applies, and
    when its needs are not met the build uses TRELLIS.2 and `note` says why in plain words: hair from the library (one
    picture, the bald route, builds the head on its own), the Pixal3D files missing, or a step 2 picture missing or
    flagged by Check all sides."""
    if params.get("builder"):
        return builder_of(params), None
    want = sc.category.get("builder_default") or DEFAULT_BUILDER
    if want == DEFAULT_BUILDER:
        return DEFAULT_BUILDER, None
    bv = getattr(sc.asset, "build_views", None) or reference.DEFAULT_BUILD_VIEWS
    if bv == "single":
        return DEFAULT_BUILDER, "This asset is set to Single view, so the 3D model was built directly from the step 1 picture."
    if bv == "front_back":
        return DEFAULT_BUILDER, "This asset is set to Front + Back, so the 3D model was built from the front view and painted with both front and back."
    if want not in reference.MESH_BUILDERS:
        raise ValueError(f"unknown 3D builder {want!r} in the {sc.asset.category} category data")
    if hairlib.is_library(sc):
        return DEFAULT_BUILDER, "The hair comes from the library, which is built from one picture, so the 3D model was built from one picture instead of all four sides."
    from .. import pixal3d

    if pixal3d.missing_files(fresh=True):
        return DEFAULT_BUILDER, ("The four-sides 3D builder is not installed, so the 3D model was built from one picture. "
                                 "You can get it in the \"Is everything ready?\" box.")
    turn = sc.stage_version("turnaround")
    flagged = [v for v in PIXAL3D_VIEWS if v in ((turn.metrics or {}).get("flagged_views") or [])] if turn is not None else []
    if flagged:
        return DEFAULT_BUILDER, ("The " + ", ".join(flagged) + " picture did not pass Check all sides, so the 3D model was built from one picture "
                                 "instead of all four sides. Draw that side again to build from all four.")
    try:
        four_views(sc)
    except (FileNotFoundError, ValueError):
        return DEFAULT_BUILDER, "One of the four side pictures is missing, so the 3D model was built from one picture instead of all four sides."
    return want, None


async def _pixal3d_native(sc: StageContext, params: dict[str, Any]) -> None:
    """Native C++/GGML Pixal3D build (P2.1, vgac/pixal3d_native.py): single view, front + back, or four views by the
    asset's build views. Frees ComfyUI VRAM first so the full GPU is available. Aims at the same triangle target and
    texture size as the ComfyUI builders (resolve_targets) through post-replay; when that cannot run, the full model is
    kept and metrics.native_decimation says the clean-up step decimates it. Provenance names the native weight set
    used (pixal3d_native_sv or pixal3d_native_mv)."""
    from .. import pixal3d_native

    bv = getattr(sc.asset, "build_views", None) or reference.DEFAULT_BUILD_VIEWS
    mv_views: dict[str, Path] | None = None
    if bv == "front_back":
        f_p = sc.lineage_file("front_cutout", ("turnaround",)) or sc.lineage_file("cutout", ("concept",))
        b_p = sc.lineage_file("back_cutout", ("turnaround",))
        if f_p is not None and b_p is not None and Path(f_p).is_file() and Path(b_p).is_file():
            mv_views = {"front": Path(f_p), "back": Path(b_p)}
    elif bv == "all_sides" and not hairlib.is_library(sc):
        try:
            mv_views = four_views(sc)
        except (FileNotFoundError, ValueError):
            mv_views = None

    if bv == "single":
        default_view = "concept"
    elif bv == "front_back":
        default_view = "front"
    else:
        default_view = sc.category.get("input_view_default") or "concept"
    by_hand = bool(params.get("input_view")) and params["input_view"] != default_view and params.get("input_view_origin") not in BUILD_VIEW_ORIGINS
    decided = {"view": params["input_view"], "why": "none", "measures": {}} if by_hand else await choose_build_view(sc, default_view)
    input_view = "front" if mv_views else decided["view"]
    src = mv_views["front"] if mv_views else _input_image(sc, input_view)
    seed = int(params.get("seed") or random_seed())
    fov_deg = camera_angle_of(params)
    rec = stage_recipe(sc)
    targets = resolve_targets(rec, params, sc.budget, sc.asset.category)
    target_faces, tex = targets["target_faces"], targets["texture_size"]

    # Free ComfyUI VRAM on the target card before launching native trellis-cli.exe
    inst_name = sc.ctx.instance if sc.ctx.instance in sc.ctx.clients else sc.settings.stage_instances.get("mesh", "a")
    try:
        await sc.client(inst_name).free(unload=True)
    except Exception:  # noqa: BLE001
        pass
    inst_cfg = sc.settings.instances.get(inst_name)
    cuda_dev = getattr(inst_cfg.engine, "cuda_device", None) if inst_cfg and inst_cfg.engine else None

    sc.set_params(engine="trellis", builder="pixal3d_native", input_view=input_view, seed=seed, upsample=1024,
                  target_faces=target_faces, texture_size=tex, target_faces_source=targets["target_faces_source"],
                  texture_source=targets["texture_source"], head_room=targets.get("head_room"))
    if targets.get("full_budget"):
        sc.set_params(full_budget=True)
    sc.register("input", sc.copy_in(src, "input_image.png"))
    out_glb = sc.dir / "model.glb"

    sc.progress(0.05, "Starting Pixal3D native")
    with steptime.part(sc, "pixal3d_native"):
        res = await asyncio.to_thread(
            pixal3d_native.run_native,
            src,
            out_glb,
            views=mv_views,
            seed=seed,
            fov_deg=fov_deg,
            cuda_device=cuda_dev,
            target_faces=target_faces,
            atlas=tex,
            progress_cb=lambda frac, msg: sc.progress(frac, msg),
            check_cancelled=sc.ctx.check_cancelled,
            register_process=sc.ctx.register_process,
        )

    sc.use_model("pixal3d_native_mv" if res.get("mode") == "mv" else "pixal3d_native_sv")
    sc.register("glb", res["glb"])
    if res.get("base_color") is not None:
        base_dest = sc.dir / "base_color.png"
        shutil.copy2(res["base_color"], base_dest)
        sc.register("base_color", base_dest)

    tris = None
    try:
        from .. import glb_turn

        tris = glb_turn.triangle_count(out_glb.read_bytes())
    except Exception:  # noqa: BLE001
        pass

    sc.set_metrics(
        builder="pixal3d_native",
        engine="trellis",
        triangles=tris,
        target_faces=target_faces,
        texture_size=tex,
        target_faces_source=targets["target_faces_source"],
        texture_source=targets["texture_source"],
        native_mode=res.get("mode"),
        native_decimation=res.get("decimation"),
        facing=res.get("facing"),
        camera_fov_deg=res["fov_deg"],
        camera_fov_source="chosen",
        pixal3d_native_seconds=res["elapsed_s"],
        recipe=recipe_with_builder(rec, "pixal3d_native"),
    )
    sc.progress(1.0, "Pixal3D native done")


async def _trellis(sc: StageContext, params: dict[str, Any]) -> None:
    builder, builder_note = default_builder(sc, params)
    if builder == "pixal3d_native":
        await _pixal3d_native(sc, params)
        return
    if builder_note:
        sc.set_metrics(builder_note=builder_note)
    views: dict[str, Path] | None = None
    if builder == "pixal3d":
        from .. import pixal3d

        missing = pixal3d.missing_files(fresh=True)
        if missing:
            raise FileNotFoundError("The four-view builder (Pixal3D) needs model files that are not installed: " + ", ".join(missing)
                                    + ". Use TRELLIS.2, or put the files in the ComfyUI models folders.")
        views = four_views(sc)
        from .. import cropcheck  # recorded only: how much today's per-view crop would rescale the views (vgac/cropcheck.py)
        sc.set_metrics(crop_check=cropcheck.spread_check(views))
        decided = {"view": "front", "why": "none", "measures": {}}
    else:
        bv = getattr(sc.asset, "build_views", None) or reference.DEFAULT_BUILD_VIEWS
        if bv == "single":
            default_view = "concept"
        elif bv == "front_back":
            default_view = "front"
        else:
            default_view = sc.category.get("input_view_default") or "concept"
        # A view the person chose is kept as it is; the default (and a view this step chose itself) is decided again here.
        by_hand = bool(params.get("input_view")) and params["input_view"] != default_view and params.get("input_view_origin") not in BUILD_VIEW_ORIGINS
        decided = {"view": params["input_view"], "why": "none", "measures": {}} if by_hand else await choose_build_view(sc, default_view)
    input_view = decided["view"]
    rec = stage_recipe(sc)
    # The TRELLIS builder only: more triangles than the budget, on purpose, for the clean-up step's weighted decimation
    targets = resolve_targets(rec, params, sc.budget, sc.asset.category)
    target_faces, tex = targets["target_faces"], targets["texture_size"]
    keep_normal = bool(rec["mesh"]["normal_map"])
    upsample = int(params.get("upsample") or rec["mesh"].get("upsample") or 1024)
    tex_steps = int(params.get("tex_steps") or DEFAULT_TEX_STEPS)
    # The first build's seed: the one given (the person's, or a Resume's), else a new one. Builds again after a too-dark
    # base colour take the seeds that follow from it (texcolour.try_seed); the kept build's seed replaces it at the end.
    first_seed = int(params.get("seed") or random_seed())
    remesh = bool(sc.category.get("remesh_default", True)) if params.get("remesh") is None else bool(params["remesh"])
    padding = resolve_padding(params, tex)
    # The side views step already opened the hands when its version holds a pose-ready picture.
    posed = bool(params.get("hand_edit")) and _pose_ready_cutout(sc) is not None
    if views is None and params.get("hand_edit") and not posed and sc.asset.category == "humanoid" and sc.file(EDITED_KEY) is None \
            and not (sc.version.params or {}).get("hand_edit_refused"):
        # The picture is edited once so the hands are open and apart (phase 0 of docs/HANDS-PLAN.md); a Resume keeps the edit.
        # Guarded (WP-09): a redraw that adds or takes off clothing is drawn again, then not used (hand_guard check).
        if await _edit_picture(sc, HAND_EDIT, _input_image(sc, input_view), None, guarded=True) is None:
            sc.set_params(hand_edit=False, hand_edit_refused=True)  # no hands were opened: the build uses the person's picture
        else:
            sc.set_params(hand_edit=True)
    src = views["front"] if views is not None else _input_image(sc, input_view)
    sc.set_params(engine="trellis", builder=builder, input_view=input_view, target_faces=target_faces, texture_size=tex, upsample=upsample, tex_steps=tex_steps, seed=first_seed, remesh=remesh,
                  padding=padding, target_faces_source=targets["target_faces_source"], texture_source=targets["texture_source"],
                  head_room=targets.get("head_room"), first_seed=None)
    if targets.get("full_budget"):
        sc.set_params(full_budget=True)
    if views is not None:
        sc.set_params(input_view_origin="four_views")
    elif params.get("input_view_origin") == "four_views":
        sc.set_params(input_view_origin=None)
    if decided["why"] in ("switched", "both_lost"):  # nothing is recorded when the chooser changed nothing and found nothing wrong
        if decided["why"] == "switched":
            sc.set_params(input_view_origin="pose")
        sc.set_metrics(build_view=decided, build_view_note=build_view_words(decided))
    if views is None:
        sc.use_model("trellis2")
        name = await sc.stage_input(src, f"vgac_{sc.version.id[:8]}_mesh_in.png")
        names = None
    angle = camera_angle_of(params) if views is not None else None
    if views is not None:
        for mid in ("pixal3d_mv", "pixal3d_dino") + (("moge2",) if angle is None else ()):
            sc.use_model(mid)
        names = {v: await sc.stage_input(p, f"vgac_{sc.version.id[:8]}_mesh_in_{v}.png") for v, p in views.items()}
        name = names["front"]
    sc.register("input", sc.copy_in(src, "input_image.png"))
    picture = None
    if sc.asset.category != "material":
        try:
            picture = await asyncio.to_thread(texcolour.picture_stats, src)
        except Exception as e:  # noqa: BLE001  (no comparison: the model is built once, as before)
            sc.set_metrics(texture_match_error=str(e)[:300])
    tries_dir = sc.dir / TRIES_DIR
    shutil.rmtree(tries_dir, ignore_errors=True)  # a Resume starts the tries again from the first

    async def build_once(seed: int, n: int) -> dict[str, Any]:
        return await _trellis_build(sc, name, n, seed, target_faces, tex, upsample, remesh, padding, keep_normal, picture,
                                    tex_steps=tex_steps, match_to=src, views=names, fov=angle)

    async def build_shape_try(seed: int, n: int) -> dict[str, Any]:
        return await _trellis_build(sc, name, n, seed, target_faces, tex, upsample, remesh, padding, keep_normal, picture,
                                    tex_steps=tex_steps, match_to=src, views=names, fov=angle)

    def on_retry(n: int, last: dict[str, Any]) -> None:
        sc.progress(0.05, f"The colours came out too dark against the picture, so the 3D model is being built again "
                          f"(build {n + 1} of {texcolour.MAX_TRIES})")

    best, tries = await texcolour.build_with_rerolls(first_seed, picture is not None, build_once,
                                                     lambda n: _keep_aside(sc.dir, tries_dir / f"try{n + 1}"),
                                                     lambda n: _bring_back(tries_dir / f"try{n + 1}", sc.dir), on_retry)
    kept = tries[best]
    all_builds = list(tries)
    shape = None
    if meshgeom.rebuilds_wanted(sc.asset.category):
        kept, extra, shape = await _shape_gate(sc, kept, build_shape_try, tries_dir)
        all_builds += extra
    shutil.rmtree(tries_dir, ignore_errors=True)
    for key in ("glb", *kept["maps"].keys(), *kept["other"]):
        p = sc.dir / ("model.glb" if key == "glb" else f"{key}.png")
        if p.is_file():
            sc.register(key, p)
    # The seed that made the kept build, so a re-run or a Fine-tune from it makes the same model; first_seed when it
    # took more than one build.
    sc.set_params(seed=kept["seed"], first_seed=first_seed if kept["seed"] != first_seed else None)
    sc.set_metrics(**kept["metrics"])
    sc.set_metrics(engine="trellis", builder=builder, seed=kept["seed"], elapsed_seconds=kept["elapsed"], target_faces=target_faces, texture_size=tex,
                   unwrap_padding_px=padding, target_faces_source=targets["target_faces_source"], texture_source=targets["texture_source"],
                   normal_map=keep_normal, recipe=recipe_with_builder(rec, builder),
                   elapsed_seconds_all=round(sum(float(t["elapsed"] or 0) for t in all_builds), 1))
    if picture is not None:
        sc.set_metrics(picture_colour=picture, **texcolour.record(best, tries))
        sc.set_metrics(texture_match=kept.get("match"))  # the kept build's own, which a shape rebuild may have replaced
    if shape is not None:
        sc.set_metrics(shape_rebuild=shape)
    if views is None and headgraft.wanted(sc.asset.category, params, hairlib.is_library(sc), "trellis"):
        await _head_build(sc, params, src, int(kept["seed"]), target_faces, tex, upsample, remesh, padding, keep_normal, tex_steps)


# --- The shape gate: build again when the model is torn (WP-83, decision D23) -----------------------------------
# A broken 3D model never stops an automatic build. On a route in meshgeom.REBUILD_ROUTES the kept build's grey-view measures
# (mesh_health.py) are judged here; when one is over its limit the model is built again with the next seeds (at most
# meshgeom.REBUILD_MAX extra builds, each a full build through the same job), the best is kept (meshgeom.pick_best: whole
# and colour-passing first, then whole only, then colour only, then neither; lowest folded share, then lowest seed, within
# each) and, when it still fails, the model_whole check says so on the finished page.
SHAPE_DIR = "shape_health"


async def _health(sc: StageContext, glb: Path, tag: str) -> dict[str, Any] | None:
    """mesh_health.py on one build: its report, or None when Blender failed (then the build counts as unmeasured)."""
    out = sc.dir / SHAPE_DIR / tag
    try:
        with steptime.part(sc, "shape_health"):
            await sc.blender("mesh_health.py", [glb, out, 64], log_name=f"shape_{tag}.log", timeout=sc.settings.blender_timeout_seconds)
        return json.loads((out / "health.json").read_text())
    except Exception as e:  # noqa: BLE001  (a build that cannot be measured is not rebuilt for it)
        sc.set_metrics(shape_health_error=str(e)[:300])
        return None


def _shape_try(build: dict[str, Any], report: dict[str, Any] | None, passed: bool | None) -> dict[str, Any]:
    """One shape try's record: its folded share, the grey-view verdict, and its base colour against the picture (the same
    texcolour.compare every build makes; None when the colour could not be measured)."""
    folded = None if report is None else float((report.get("folded") or {}).get("120", 0.0))
    m = build.get("match")
    colour = None if m is None else {"ratio": m.get("ratio"), "ok": bool(m.get("ok"))}
    return {"seed": build["seed"], "folded": folded, "passed": passed, "elapsed": build.get("elapsed"), "colour": colour}


async def _shape_gate(sc: StageContext, kept: dict[str, Any], build_again, tries_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    """Judge the kept build; while it fails, build again with the next seeds (at most REBUILD_MAX). Returns (the build to keep,
    the extra builds made, the record kept in metrics.shape_rebuild). The kept build's files are in the version folder."""
    category = sc.asset.category
    report = await _health(sc, sc.dir / "model.glb", "try1")
    passed = None if report is None else meshgeom.passes(category, report)
    tried = [_shape_try(kept, report, passed)]
    builds = [kept]
    soft = passed is not False and meshgeom.soft_fold_over(category, tried[0]["folded"])
    if passed is not False and not soft:  # whole, or not measurable: nothing to rebuild
        return kept, [], {"tries": tried, "kept_try": 1, "extra_builds": 0, "kept_passed": passed}
    # A torn model gets up to REBUILD_MAX more builds; one that is whole but over the category's soft folded limit gets one.
    most = meshgeom.REBUILD_MAX if passed is False else 1
    extra: list[dict[str, Any]] = []
    for i in range(1, most + 1):
        _keep_aside(sc.dir, tries_dir / f"shape{i}")
        seed = texcolour.try_seed(int(kept["seed"]), i)
        if soft:
            sc.progress(0.05, "The 3D model has more folded surface than usual, so it is being built once more and the better one kept")
        else:
            sc.progress(0.05, f"The 3D model came out torn, so it is being built again (extra build {i} of {meshgeom.REBUILD_MAX})")
        with steptime.part(sc, "shape_rebuild"):
            build = await build_again(seed, texcolour.MAX_TRIES + i - 1)
        report = await _health(sc, sc.dir / "model.glb", f"try{i + 1}")
        passed = None if report is None else meshgeom.passes(category, report)
        builds.append(build)
        extra.append(build)
        tried.append(_shape_try(build, report, passed))
        if passed is not False:
            break
    best = meshgeom.pick_best(tried)
    if best != len(builds) - 1:
        _keep_aside(sc.dir, tries_dir / f"shape{len(builds)}")
        _bring_back(tries_dir / f"shape{best + 1}", sc.dir)
    record = {"tries": tried, "kept_try": best + 1, "extra_builds": len(extra), "kept_passed": tried[best]["passed"]}
    if soft:
        record["soft_rebuild"] = True
    return builds[best], extra, record


# --- The head built on its own (vgac/headgraft.py, docs/HEAD-BUILD-PLAN.md) -------------------------------------
# On the bald route for people, a second build from a head-and-shoulders crop of the bald picture gives the face real
# brows, eyes, nose and lips; it is joined to the body at the neck and the two textures are baked into one
# (blender/headjoin.py), so the model that leaves this step is one mesh with one texture, as before. Any failure keeps
# the body's own head (files as built) and records why; the body build is kept in body/ when the join is used.
HEAD_DIR = "head"
BODY_DIR = "body"


async def _head_build(sc: StageContext, params: dict[str, Any], src: Path, seed: int, target_faces: int, tex: int, upsample: int,
                      remesh: bool, padding: int, keep_normal: bool, tex_steps: int = DEFAULT_TEX_STEPS) -> None:
    from ..jobs import JobCancelled

    t0 = time.time()
    share = headgraft.crop_share(params)
    sc.set_params(head_build=True, head_crop=share)
    rec: dict[str, Any] = {"wanted": True, "used": False, "reason": None}
    hdir = sc.dir / HEAD_DIR
    shutil.rmtree(hdir, ignore_errors=True)
    hdir.mkdir(parents=True, exist_ok=True)
    try:
        sc.progress(0.76, "Building the head on its own")
        try:
            rec["crop"] = await asyncio.to_thread(headgraft.crop, src, hdir / "head_input.png", share)
        except ValueError:
            rec["reason"] = "no_picture"
            return
        name = await sc.stage_input(hdir / "head_input.png", f"vgac_{sc.version.id[:8]}_head_in.png")
        # No target (no platform limit) leaves the head's build whole too; the 2000 floor is for a counted target only.
        head_faces = max(2000, int(target_faces * headgraft.HEAD_FACES_SHARE)) if target_faces else 0
        built = None
        tries: list[dict[str, Any]] = []
        for n, s in enumerate((seed, texcolour.try_seed(seed, 1))):
            res = await _trellis_build(sc, name, n, s, head_faces, tex, upsample, remesh, padding, keep_normal, None,
                                       dest=hdir, tag="head", tex_steps=tex_steps)
            ratio = await asyncio.to_thread(headgraft.depth_ratio, hdir / "model.glb")
            tries.append({"seed": s, "depth_ratio": ratio, "elapsed": res.get("elapsed")})
            if ratio is not None and ratio >= headgraft.FLAT_RATIO:
                built = res
                rec["seed"] = s
                break
        rec["tries"] = tries
        if built is None:
            rec["reason"] = "flat"
            return
        sc.progress(0.79, "Joining the head to the body")
        body_maps = {k: sc.dir / f"{k}.png" for k in TEXTURE_KEYS if (sc.dir / f"{k}.png").is_file()}
        g = await heavywork.to_thread(headgraft.graft, sc.dir / "model.glb", body_maps, hdir / "model.glb", built["maps"], hdir / "graft")
        rec.update({k: v for k, v in g["metrics"].items() if not k.endswith("_rows")})
        if not g["ok"]:
            rec["reason"] = g["reason"]
            return
        mj = hdir / "graft" / "graft_maps.json"
        mj.write_text(json.dumps({k: str(Path(p).resolve()) for k, p in g["maps"].items()}), encoding="utf-8")
        joined = hdir / "joined"
        joined.mkdir(parents=True, exist_ok=True)
        await sc.blender("headjoin.py", [g["glb"], joined / "model.glb", "--maps", mj, "--tex", tex, "--padding", unwrap_padding(tex),
                                         "--margin", dilation_px(tex), "--strip", int(g["metrics"].get("strip_faces") or 0)],
                       log_name="headjoin.log", timeout=sc.settings.blender_timeout_seconds)
        if not (joined / "model.glb").is_file() or not (joined / "base_color.png").is_file():
            rec["reason"] = "join"
            return
        # The body build stays beside it (body/), and the joined model takes its place under the same names.
        bdir = sc.dir / BODY_DIR
        shutil.rmtree(bdir, ignore_errors=True)
        bdir.mkdir(parents=True, exist_ok=True)
        for fname in BUILD_FILES:
            p = sc.dir / fname
            if p.is_file():
                shutil.copy2(p, bdir / fname)
        shutil.copy2(joined / "model.glb", sc.dir / "model.glb")
        maps_now: dict[str, Path] = {}
        for key in body_maps:
            jp = joined / f"{key}.png"
            if jp.is_file():
                shutil.copy2(jp, sc.dir / f"{key}.png")
                maps_now[key] = sc.dir / f"{key}.png"
        if not keep_normal:
            imaging.glb_replace_images(sc.dir / "model.glb", drop_normal=True)
        try:
            sc.set_metrics(**await heavywork.to_thread(finish_maps, sc.dir / "model.glb", maps_now, tex))
        except Exception as e:  # noqa: BLE001  (the maps stay as baked)
            sc.set_metrics(dilate_error=str(e)[:300])
        for key in ("glb", *maps_now):
            sc.register(key, sc.dir / ("model.glb" if key == "glb" else f"{key}.png"))
        sc.register("body_glb", bdir / "model.glb")
        sc.register("head_glb", hdir / "model.glb")
        sc.register("head_input", hdir / "head_input.png")
        rec["used"] = True
    except JobCancelled:
        raise
    except Exception as e:  # noqa: BLE001  (the body's own head stays: the model as built)
        rec["reason"] = "error"
        rec["error"] = str(e)[:300]
    finally:
        rec["seconds"] = round(time.time() - t0, 1)
        sc.set_metrics(head_build=rec)


# Where the 3D step keeps an earlier build while it builds again (texcolour.build_with_rerolls); removed afterwards.
TRIES_DIR = "tries"
# The files one build writes in the version folder, besides the maps.
BUILD_FILES = ("model.glb", *(f"{k}.png" for k in IMAGE_NODES.values()))


def _keep_aside(src_dir: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name in BUILD_FILES:
        p = src_dir / name
        if p.is_file():
            shutil.move(str(p), str(dest / name))


def _bring_back(src: Path, dest_dir: Path) -> None:
    for name in BUILD_FILES:
        (dest_dir / name).unlink(missing_ok=True)
        p = src / name
        if p.is_file():
            shutil.copy2(p, dest_dir / name)


async def _trellis_build(sc: StageContext, name: str, n: int, seed: int, target_faces: int, tex: int, upsample: int, remesh: bool,
                         padding: int, keep_normal: bool, picture: dict[str, Any] | None,
                         dest: Path | None = None, tag: str = "", tex_steps: int = DEFAULT_TEX_STEPS,
                         match_to: Path | None = None, views: dict[str, str] | None = None,
                         fov: float | None = None) -> dict[str, Any]:
    """One TRELLIS.2 build into the version folder (or `dest`): model.glb and the maps, normal map flipped, maps grown
    into the seams, and the base colour measured against the picture. `tag` names a second build of the same version
    (the head built on its own). `match_to` is the picture the base colour's lightness is moved towards afterwards, in
    base_color.png and in the GLB (colourmatch.py; None for the head build and anything without a picture). `views`: the uploaded front, left, back
    and right names for the Pixal3D four-view build (graphs/pixal3d.py) in place of the one picture `name`; `fov` its
    camera angle (None: the front picture's own estimate).
    Returns {seed, elapsed, maps, other, metrics, match}."""
    out = Path(dest) if dest is not None else sc.dir
    if tag:
        prefix = sc.prefix(tag if n == 0 else f"{tag}{n + 1}")
        message = "TRELLIS.2 convert, the head on its own" + ("" if n == 0 else f", build {n + 1}")
        base, span = 0.76, 0.02
    else:
        prefix = sc.prefix() if n == 0 else sc.prefix(f"try{n + 1}")
        what = "Pixal3D four-view build" if views else "TRELLIS.2 convert"
        message = what if n == 0 else f"{what}, build {n + 1}"
        base, span = 0.05, 0.7
    if views:
        graph = pixal3d_graph(views, prefix, target_faces, tex, upsample, seed, remesh, padding=padding, tex_steps=tex_steps, fov=fov)
    else:
        graph = convert_graph(name, prefix, target_faces, tex, upsample, seed, remesh, padding=padding, tex_steps=tex_steps)
    with steptime.part(sc, "head_graph" if tag else "graph"):   # includes any wait for the card
        entry = await sc.comfy(graph, poll=5.0, message=message, base=base, span=span)
    t_after = time.monotonic()
    glb = await sc.download_mesh(entry, out / "model.glb")
    if not keep_normal:
        # The recipe's look: no bump map (the GLB's own copy goes too).
        imaging.glb_replace_images(glb, drop_normal=True)
    maps: dict[str, Path] = {}
    other: list[str] = []
    for node, key in IMAGE_NODES.items():
        if key == "normal" and not keep_normal:
            continue  # the builder always bakes one; a look without surface bumps never registers or ships it
        imgs = ComfyClient.images_of(entry, node)
        if imgs:
            p = await sc.client().download_output(imgs[0], out / f"{key}.png")
            if key in TEXTURE_KEYS:
                maps[key] = Path(p)
            else:
                other.append(key)
    metrics: dict[str, Any] = {}
    if views:
        used = camera_fov(entry) if fov is None else round(float(fov), 2)
        if used is not None:
            metrics["camera_fov_deg"] = used
        metrics["camera_fov_source"] = "picture" if fov is None else "chosen"
    if keep_normal:
        # The builder writes the normal map's green channel upside down (vgac/normalfix.py): flipped once, here, in
        # normal.png and in the GLB's own copy, and the version marked so the clean-up step never flips it again.
        metrics.update(await heavywork.to_thread(normalfix.fix_download, Path(glb), maps.get("normal")))
    try:
        sc.progress(0.76, "Growing the textures into the seams")
        metrics.update(await heavywork.to_thread(finish_maps, Path(glb), maps, tex))
    except Exception as e:  # the maps stay as baked; the prep checks still measure the layout
        metrics["dilate_error"] = str(e)[:300]
    if match_to is not None and maps.get("base_color") is not None:
        try:
            sc.progress(0.77, "Matching the lightness to the picture")
            view = "front" if views else redo.used(sc.version).get("input_view")
            step1 = lightness_step1(sc)
            metrics["lightness_match"] = await heavywork.to_thread(colourmatch.match_base_colour, Path(glb), Path(match_to),
                                                              Path(maps["base_color"]), view=view, step1=step1,
                                                              route=meshgeom.route_of(sc.asset.category))
        except Exception as e:  # noqa: BLE001  (not matched: the base colour stays as built)
            metrics["lightness_match"] = {"applied": False, "reason": "error", "error": str(e)[:300]}
    match = None
    if picture is not None:
        try:
            match = texcolour.compare(picture, await asyncio.to_thread(texcolour.texture_stats, maps.get("base_color"), Path(glb)))
        except Exception as e:  # noqa: BLE001  (not measured: kept as it is, like a build that passes)
            metrics["texture_match_error"] = str(e)[:300]
    steptime.add(sc, "head_after_graph" if tag else "after_graph", time.monotonic() - t_after)   # download, normal fix, seams, lightness match
    return {"seed": seed, "elapsed": entry.get("elapsed_seconds"), "maps": maps, "other": other, "metrics": metrics, "match": match}


def lightness_step1(sc: Any) -> Path | None:
    """The step-1 picture the lightness match may take as its target (colourmatch: used when the build view's mean
    lightness is far from it). None for a build from an edited picture, so the person's edit (say, a darker hair) is kept,
    and for library hair, whose bald picture is measured against the haired one."""
    mv = sc.version if sc.version.stage == "mesh" else sc.stage_version("mesh")
    if (mv is not None and (mv.params or {}).get("picture_edit")) or hairlib.is_library(sc):
        return None
    return sc.lineage_file("cutout", ("concept",))


def camera_angle_of(params: dict[str, Any] | None) -> float | None:
    """The version's Pixal3D camera angle in degrees, or None for the front picture's own estimate."""
    v = (params or {}).get("camera_angle")
    return None if v in (None, "") else float(v)


def camera_fov(entry: dict[str, Any]) -> float | None:
    """The horizontal camera angle MoGe-2 estimated for the front picture (the four-view graph's PreviewAny), rounded."""
    for t in ComfyClient.texts_of(entry, FOV_NODE):
        try:
            return round(float(t), 2)
        except ValueError:
            continue
    return None


# Tencent's own Hunyuan3D-2mv settings (graphs/hy3d.py explains the source).
HY3D_STEPS = 50
HY3D_CFG = 5.0
HY3D_OCTREE = 384
# The UV layout size of a Hunyuan3D mesh (its UnwrapMesh resolution, texels): the texture size prep paints at.
HY3D_UNWRAP_RESOLUTION = 2048
# The grid of the topology clean-up before the unwrap (RemeshMesh): 768 gave 2.8 million triangles; 256 is the Hunyuan octree.
HY3D_REMESH_RESOLUTION = 256


async def _hy3d(sc: StageContext, params: dict[str, Any]) -> None:
    seed = int(params.get("seed") or random_seed())
    names = {}
    for v in HY3D_VIEWS:
        p = sc.lineage_file(f"{v}_white", ("turnaround",))
        if p is None:
            raise FileNotFoundError(f"hy3d needs turnaround view {v} over white")
        names[v] = await sc.stage_input(p, f"vgac_{sc.version.id[:8]}_hy_{v}.png")
    steps = int(params.get("steps") or HY3D_STEPS)
    cfg = float(params.get("cfg") or HY3D_CFG)
    octree = int(params.get("octree") or HY3D_OCTREE)
    sc.set_params(engine="hy3d", seed=seed, steps=steps, cfg=cfg, octree=octree)
    sc.use_model("hy3d_mv")
    with steptime.part(sc, "graph"):
        entry = await sc.comfy(hy3d_graph(names, sc.prefix("model"), steps=steps, cfg=cfg, seed=seed, octree_resolution=octree,
                                          unwrap_resolution=HY3D_UNWRAP_RESOLUTION, unwrap_padding=imaging.unwrap_padding(HY3D_UNWRAP_RESOLUTION),
                                          remesh=HY3D_REMESH_RESOLUTION),
                               poll=5.0, message="Hunyuan3D-2mv", base=0.05, span=0.7)
    t_after = time.monotonic()
    glb = await sc.download_mesh(entry, sc.dir / "model.glb")
    sc.register("glb", glb)
    # The raw mesh is unwrapped at full detail (UnwrapMesh, pec) so prep can paint it and shrink it after (stages/prep.py).
    sc.set_metrics(engine="hy3d", seed=seed, elapsed_seconds=entry.get("elapsed_seconds"), textured=False,
                   unwrap_resolution=HY3D_UNWRAP_RESOLUTION)
    steptime.add(sc, "after_graph", time.monotonic() - t_after)


async def audit(sc: StageContext) -> None:
    """Silhouette IoU against the turnaround cutouts; records metrics.silhouette_iou. Never fails the job."""
    glb = sc.file("glb")
    if glb is None:
        return
    refs = {}
    bald = hairlib.is_library(sc)
    for v in VIEW_YAW:
        if bald and v == "back":
            continue  # no bald back picture is drawn
        p = sc.lineage_file(f"bald_{v}_cutout" if bald else f"{v}_cutout", ("turnaround",))
        if p is not None:
            refs[v] = p
    try:
        sc.progress(0.8, "silhouette audit render")
        views_dir = sc.dir / "views"
        await sc.blender("render_views.py", [glb, views_dir, 256, 15, "shade"], log_name="render_views.log", timeout=sc.settings.blender_timeout_seconds)
        info = json.loads((views_dir / "info.json").read_text())
        sc.set_metrics(triangles=info.get("triangles"), dims=info.get("dims"))
        sc.register("views_dir", views_dir / "info.json")
        if refs:
            best = await asyncio.to_thread(_silhouette_match, views_dir, info.get("yaws", range(0, 360, 15)), refs)
            sc.set_metrics(silhouette_iou=best["mean"], views={v: {"silhouette_iou": x} for v, x in best["views"].items()},
                           silhouette_offset=best["offset"], silhouette_sign=best["sign"],
                           silhouette_turn_scores={str(k): v for k, v in best.get("turn_scores", {}).items()})
        front = views_dir / "shade_0.png"
        if front.is_file():
            sc.register("preview", front)
        sheet_paths = [views_dir / f"shade_{y}.png" for y in range(0, 360, 45) if (views_dir / f"shade_{y}.png").is_file()]
        if sheet_paths:
            sheet = await asyncio.to_thread(contact_sheet, sheet_paths, sc.dir / "sheet.png", cell=256, columns=4, labels=[p.stem for p in sheet_paths])
            sc.register("sheet", sheet)
    except Exception as e:  # Blender missing or render failed: keep the mesh, record the problem
        sc.set_metrics(audit_error=str(e)[:500])
    await measure_geometry(sc, glb)
    await measure_wheels(sc, glb)
    if sc.asset.category == "humanoid":
        spikes = await asyncio.to_thread(spikecheck.measure_glb, glb)
        if spikes is not None:
            sc.set_metrics(eye_spikes=spikes)
    if hairlib.is_library(sc):
        await rank_hair(sc, glb)
    await judge(sc)


GREY_DIR = "grey"
GREY_LABELS = {0: "front", 90: "right", 180: "back", 270: "left"}


async def measure_geometry(sc: StageContext, glb: Path) -> None:
    """Is the model whole (vgac/meshgeom.py): Blender joins the seam duplicates and counts open edges, bad joins, folded
    edges, slivers and pieces (metrics.geometry), and draws four grey views with the texture off (file grey_sheet),
    because a texture can hide damage. Nothing for materials. Never fails the job."""
    if meshgeom.route_of(sc.asset.category) is None:
        return
    try:
        sc.progress(0.9, "checking the model is whole")
        out = sc.dir / GREY_DIR
        extra = ["--see-into"] if meshgeom.see_through_wanted(sc.asset.category) else []
        await sc.blender("mesh_health.py", [glb, out, 384, *extra], log_name="mesh_health.log", timeout=sc.settings.blender_timeout_seconds)
        report = json.loads((out / "health.json").read_text())
        sc.set_metrics(geometry=meshgeom.summary(sc.asset.category, report))
        paths = [out / f"grey_{y}.png" for y in report.get("yaws", GREY_LABELS)]
        sheet = await asyncio.to_thread(contact_sheet, paths, sc.dir / "grey_sheet.png", cell=384, columns=4,
                                        labels=[GREY_LABELS.get(y, str(y)) + ", no texture" for y in report.get("yaws", GREY_LABELS)])
        sc.register("grey_sheet", sheet)
    except Exception as e:  # noqa: BLE001  (Blender missing or the render failed: keep the mesh, record the problem)
        sc.set_metrics(geometry_error=str(e)[:500])


WHEELS_NOTE_MIN = 2  # a single round thing (a lamp, an engine) is not a wheel


async def measure_wheels(sc: StageContext, glb: Path) -> None:
    """How many wheels the model of a vehicle that only hovers still stands on (metrics.wheels_left): step 5's own search
    (blender/wheelfit.py, plain numpy, on the host) on the welded model in Blender's frame. Only for a vehicle that hovers
    and does nothing else, never for the person's own 3D model. It cannot see wheels that stand on pads or above them, so
    it is a note (judge), never a gate. Never fails the job."""
    a = sc.asset
    if redo.used(sc.version).get("engine") == "upload" or not declared_parts.only_hovers(a.category, a.movement, a.name, a.prompt):
        return
    sc.progress(0.93, "checking that no wheels are left")
    try:
        from .. import colliders
        from ..blender import wheelfit

        def count() -> int:
            return len(wheelfit.find(wheelfit.Surface(*colliders.load_glb_zup(glb)))[0])

        sc.set_metrics(wheels_left=await asyncio.to_thread(count))
    except Exception as e:  # noqa: BLE001  (a note is never worth a failed model)
        sc.set_metrics(wheels_error=str(e)[:200])


def wheels_check(metrics: dict[str, Any]) -> dict[str, Any] | None:
    """wheels_left, a note (quality.NOTE_CHECKS): the model of a vehicle that should float still has wheels."""
    n = (metrics or {}).get("wheels_left")
    if not isinstance(n, int) or isinstance(n, bool) or n < WHEELS_NOTE_MIN:
        return None
    return quality.check("wheels_left", False, n, 0)


HAIR_RANK_DIR = "hair_rank"
HAIR_CANDIDATES_MAX = 4


async def rank_hair(sc: StageContext, glb: Path) -> None:
    """Hair from the library: the hairstyles ranked on the bald model (hairfit.rank, Blender on the host), turned by
    the audit's best turn. Files hair_candidates and hair_cand_1 to 4; metrics.hair_library. Never fails the job."""
    from ..jobs import JobCancelled

    m = sc.version.metrics or {}
    try:
        from .. import hairfit, hairstyles  # lane 1

        family, words = hairstyles.family_of(sc.asset.prompt or "")
        need = {k: sc.lineage_file(k, ("turnaround",)) for k in ("hair_picture", "bald_front_cutout", "hair_outline_front")}
        missing = [k for k, p in need.items() if p is None]
        if missing:
            raise FileNotFoundError("the bald pictures from Check all sides are missing: " + ", ".join(missing))
        best = None
        floor = float(sc.category.get("silhouette_min") or DEFAULT_SILHOUETTE_MIN)
        if m.get("silhouette_offset") is not None and m.get("silhouette_iou") is not None and float(m["silhouette_iou"]) >= floor:
            best = quality.best_turn(m["silhouette_offset"], int(m.get("silhouette_sign") or 1))
        yaw = quality.auto_turn(best)
        sc.progress(0.9, "Trying the hairstyles from the library on the bald model")
        out_dir = sc.dir / HAIR_RANK_DIR
        hl = dict(await hairfit.rank(sc, Path(glb), need["hair_picture"], need["bald_front_cutout"], need["hair_outline_front"],
                                     family, yaw, out_dir) or {})
        hl.setdefault("family", family)
        hl.setdefault("family_words", list(words or []))
        hl["yaw"] = yaw
        cj = out_dir / "hair_candidates.json"
        if cj.is_file():
            sc.register("hair_candidates", cj)
        for i in range(1, HAIR_CANDIDATES_MAX + 1):
            png = out_dir / f"hair_cand_{i}.png"
            if png.is_file():
                sc.register(f"hair_cand_{i}", png)
    except JobCancelled:
        raise
    except Exception as e:  # noqa: BLE001  (the 3D model stands; the pick can still be made by hand later)
        hl = {"error": str(e)[:300], "candidates": [], "best": None, "best_score": None, "nothing_fits": True}
    sc.set_metrics(hair_library=hl)


DEFAULT_SILHOUETTE_MIN = 0.6


def look_vars(rec: dict[str, Any], budget: dict[str, Any]) -> dict[str, Any]:
    """Placeholder values for checks measured against the recipe's own target instead of the platform budget."""
    known = {s["id"]: s for s in reference.styles()}
    look = (known.get(rec.get("style")) or {}).get("look") or rec.get("style")
    return {"look": look, "platform_triangles": budget.get("triangles"), "platform_texture": budget.get("texture")}


def triangle_target(rec: dict[str, Any], params: dict[str, Any], budget: dict[str, Any]) -> tuple[int | None, dict[str, Any] | None]:
    """The triangle limit a check measures against, and the check's vars: the version's own target when it was built
    over the budget on purpose for the head (headtris; vars head_room, platform_triangles); the recipe's target when
    the look asks for fewer triangles than the platform allows (and the version did not choose more), else the
    platform budget and no vars."""
    platform = budget.get("triangles")
    room = headtris.mesh_limit(params, platform)
    if room:
        return room, {"head_room": True, "platform_triangles": platform}
    if params.get("full_budget"):
        return platform, None  # built at the platform budget on purpose; the clean-up step reduces it to the look's
    target = (rec.get("mesh") or {}).get("triangles")
    chosen = params.get("target_faces_source") == "chosen" or (params.get("target_faces") and "target_faces_source" not in params)
    if chosen and int(params.get("target_faces") or 0) > int(target or 0):
        return platform, None
    if target and (budget.get("unlimited") or (platform and int(target) < int(platform))):
        return int(target), {**look_vars(rec, budget), "recipe": True}
    return platform, None


HY3D_RAW_NOTE = "hy3d_raw_triangles"


def raw_triangle_note(rec: dict[str, Any], params: dict[str, Any], budget: dict[str, Any], tris: int | None) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Hunyuan3D has no decimation in its graph, so its step 3 count is the raw marching-cubes output. It is not judged
    here: prep reduces it to prep_triangle_limit and judges that. Returns (the plain note check or None, the metrics to record:
    the raw count and the limit prep will use)."""
    from .prep import prep_triangle_limit

    pl = prep_triangle_limit(rec, params, budget)
    metrics = {"hy3d_raw_triangles": tris, "hy3d_prep_limit": pl["limit"], "hy3d_prep_limit_source": pl["source"]}
    if tris is None:
        return None, metrics
    return quality.check(HY3D_RAW_NOTE, True, tris, pl["limit"]), metrics


def texture_target(rec: dict[str, Any], budget: dict[str, Any], baked: bool = False, full_budget: bool = False) -> tuple[int | None, dict[str, Any] | None]:
    """The texture size limit a check measures against: the recipe's when smaller than the platform's. baked: the 3D
    step's own maps, which a look with a bake size (Retro 64) makes at that size before the clean-up shrinks them.
    full_budget: the 3D step built at the platform's size on purpose (the clean-up step shrinks the maps)."""
    platform = budget.get("texture")
    if baked and full_budget:
        return platform, None
    m = rec.get("mesh") or {}
    tex = (m.get("bake_texture") if baked else None) or m.get("texture")
    if tex and platform and int(tex) < int(platform):
        return int(tex), {**look_vars(rec, budget), "recipe": True}
    return platform, None


def with_vars(checks: list[dict[str, Any]], vars: dict[str, Any] | None, suffix: str) -> list[dict[str, Any]]:
    """Add vars to the checks whose name ends with suffix."""
    if vars:
        for c in checks:
            if str(c.get("name") or c.get("id") or "").endswith(suffix):
                c["vars"] = {**(c.get("vars") or {}), **vars}
                c.update(guidance.describe_check(c))  # the sentence again, with the new values
    return checks


async def judge(sc: StageContext) -> None:
    rec = stage_recipe(sc)
    tex_limit, tex_vars = texture_target(rec, sc.budget, baked=True, full_budget=bool(redo.used(sc.version).get("full_budget")))
    checks = with_vars(quality.texture_checks({k: library.version_file(sc.version, k, sc.settings) for k in TEXTURE_KEYS}, tex_limit),
                       tex_vars, "_budget")
    tris = sc.version.metrics.get("triangles")
    if redo.used(sc.version).get("engine") == "hy3d":
        note, hm = raw_triangle_note(rec, redo.used(sc.version), sc.budget, tris)
        sc.set_metrics(**hm)
        if note:
            checks.append(note)
    else:
        limit, tvars = triangle_target(rec, redo.used(sc.version), sc.budget)
        if tris is not None and limit:
            checks.append(quality.check("triangle_budget", tris <= limit * (1 + quality.TRIANGLE_BUDGET_TOLERANCE), tris, limit, vars=tvars))
    iou = sc.version.metrics.get("silhouette_iou")
    if iou is not None:
        # Long-bodied categories (quadruped, serpent, winged) never match a flat concept as closely as a biped does,
        # so each category may lower the floor (silhouette_min in its yaml); 0.6 is the biped default.
        floor = float(sc.category.get("silhouette_min") or DEFAULT_SILHOUETTE_MIN)
        bald = {"bald": True} if hairlib.is_library(sc) else None
        checks.append(quality.check("silhouette_iou", iou >= floor, iou, floor, vars=bald))
    nc = await upright_check(sc, "mesh", sc.file("glb"), sc.file("normal"))
    if nc:
        checks.append(nc)
    tc = await colour_check(sc)
    if tc:
        checks.append(tc)
    checks += await fidelity_checks(sc, rec, redo.used(sc.version).get("input_view"))
    if hairlib.is_library(sc):
        hc = hairlib.fit_check(sc.version.metrics, "mesh")
        if hc:
            checks.append(hc)
    hb = head_build_check(sc.version.metrics)
    if hb:
        checks.append(hb)
    pb = build_view_check(sc.version.metrics)
    if pb:
        checks.append(pb)
    es = quality.eye_spike_check((sc.version.metrics or {}).get("eye_spikes"))
    if es:
        checks.append(es)
    hg = (sc.version.metrics or {}).get("hand_guard")
    if hg:
        checks.append(buildpose.redraw_guard_check("hand_guard", "The hand redraw", hg, int(hg.get("tries") or 1) > 1,
                                                   "It was not used; the 3D model was built from your own picture."))
    extra_builds = int(((sc.version.metrics or {}).get("shape_rebuild") or {}).get("extra_builds") or 0)
    gc = meshgeom.check(sc.asset.category, sc.version.metrics.get("geometry"), redo.used(sc.version).get("remesh"), extra_builds)
    if gc:
        checks.append(gc)
    st = meshgeom.see_through_check(sc.asset.category, sc.version.metrics.get("geometry"))
    if st:
        checks.append(st)
    wc = wheels_check(sc.version.metrics)
    if wc:
        checks.append(wc)
    sc.set_metrics(**quality.summarise(checks))


def head_build_check(metrics: dict[str, Any]) -> dict[str, Any] | None:
    """The head_build check (warn): passes when the head built on its own was joined; fails with the reason the body's
    own head was kept. None when the head was not built on its own."""
    hb = (metrics or {}).get("head_build")
    if not hb or not hb.get("wanted"):
        return None
    used = bool(hb.get("used"))
    reason = hb.get("reason")
    return quality.check("head_build", used, "joined" if used else (reason or "error"), "joined",
                         vars={"reason": reason, "reason_words": headgraft.REASONS.get(reason or "error", headgraft.REASONS["error"])})


async def fidelity_checks(sc: StageContext, rec: dict[str, Any], input_view: str | None) -> list[dict[str, Any]]:
    """texture_sharp, texture_colour_matches_picture and texture_speckle (vgac/texfidelity.py), report-only: the model's flat colour from
    the picture's side against the picture, measured once and kept in the metrics (texture_fidelity). Nothing for
    materials and models without a base colour. Used by the 3D step and by prep. Never fails the job."""
    if sc.asset.category == "material":
        return []
    glb, base = sc.file("glb"), sc.file("base_color")
    if glb is None or base is None:
        return []
    # sharpness and colour against the lit picture read the colour as painted when the clean-up evened its light out
    # (vgac/evenfinish.py), else an even model would fail them; the speckle reads the shipped colour
    lit = sc.file("base_color_lit") if ((sc.version.metrics or {}).get("even_finish") or {}).get("used") else None
    painted = lit or base
    if "texture_fidelity" not in (sc.version.metrics or {}):
        try:
            # Against the original picture (what the texture should look like), not the view drawn from it that the
            # model was built from; the built-from picture when the original has hair the bald model lacks, or shows
            # what an edit removed.
            mv = sc.version if sc.version.stage == "mesh" else sc.stage_version("mesh")
            orig = None
            if not hairlib.is_library(sc) and not (mv is not None and (mv.params or {}).get("picture_edit")):
                orig = sc.lineage_file("cutout", ("concept",))
            original = orig is not None and Path(orig).is_file()
            view = input_view or sc.category.get("input_view_default") or "concept"
            try:
                built_from: Path | None = _input_image(sc, view)
            except FileNotFoundError:
                if not original:
                    raise
                built_from = None
            pic = Path(orig) if original else built_from
            eye = sc.file("eye_base_color")  # the eyes' own picture, when the clean-up gave them one
            fid = await asyncio.to_thread(texfidelity.measure_for_stage, glb, pic, painted, eye)
            fid["against"] = "original" if original else "built_from"
            front = sc.lineage_file("front_cutout", ("turnaround",)) if original else None
            redrawn = texfidelity.outline_overlap(orig, front) if front is not None and Path(front).is_file() else None
            if redrawn is not None:
                fid["step1_vs_drawn_front"] = redrawn
            if redrawn is not None and redrawn < texfidelity.REDRAWN_IOU and not fid.get("fit_ok") and built_from is not None and Path(built_from) != Path(orig):
                # step 2 redrew the picture (a new pose or view) and the model was built from the redrawn views: when the
                # step 1 picture does not line up, the built-from picture is compared, and the record says so
                alt = await asyncio.to_thread(texfidelity.measure_for_stage, glb, built_from, painted, eye)
                if alt.get("fit_ok"):
                    fid = {**alt, "against": "built_from", "why": "redrawn", "step1_vs_drawn_front": redrawn,
                           "original_silhouette_iou": fid.get("silhouette_iou")}
        except Exception as e:  # noqa: BLE001  (no picture to compare with)
            fid = {"error": str(e)[:200]}
        sc.set_metrics(texture_fidelity=fid)
    if "texture_speckle" not in (sc.version.metrics or {}):
        sc.set_metrics(texture_speckle=await asyncio.to_thread(texfidelity.speckle_measure, glb, base))
    checks = texfidelity.fidelity_checks(sc.version.metrics.get("texture_fidelity") or {})
    return checks + [texfidelity.speckle_check(sc.version.metrics.get("texture_speckle"))]


async def colour_check(sc: StageContext) -> dict[str, Any] | None:
    """The texture_matches_picture check (vgac/texcolour.py). A TRELLIS build measures itself while it is made; an older
    version is measured once here, from its kept files and the picture it was built from, and the result kept in the
    metrics. None for Hunyuan3D (no base colour), tileable materials and pictures with no cut-out. Never fails the job."""
    m = sc.version.metrics or {}
    if sc.asset.category == "material" or redo.used(sc.version).get("engine", "trellis") != "trellis":
        return None
    if not m.get("texture_match") and "texture_match_measured" not in m:
        try:
            view = redo.used(sc.version).get("input_view") or sc.category.get("input_view_default") or "concept"
            pic = _input_image(sc, view)
            match = await asyncio.to_thread(texcolour.measure, sc.file("base_color"), sc.file("glb"), pic)
        except Exception as e:  # noqa: BLE001  (no picture or no texture layout: nothing to compare)
            sc.set_metrics(texture_match_measured=False, texture_match_error=str(e)[:300])
            return None
        if match is None:
            sc.set_metrics(texture_match_measured=False)
            return None
        sc.set_metrics(texture_match=match, texture_tries=1, texture_try_kept=1)
    return texcolour.check(sc.version.metrics)


async def upright_check(sc: StageContext, stage: str, glb: Path | None, normal: Path | None) -> dict[str, Any] | None:
    """The normal_map_upright check (vgac/normalfix.py) on a model and its normal map, measured once and kept in the
    metrics (normal_upright); None without a normal map. Never fails the job."""
    m = sc.version.metrics.get("normal_upright")
    if not m and glb is not None and normal is not None and Path(glb).is_file() and Path(normal).is_file():
        try:
            m = await asyncio.to_thread(normalfix.upright, Path(glb), Path(normal))
        except Exception as e:  # noqa: BLE001  (a measure that fails leaves the model as it is)
            sc.set_metrics(normal_upright_error=str(e)[:300])
            return None
        if m:
            sc.set_metrics(normal_upright=m)
    return normalfix.check(m, stage)


def hair_source(sc: StageContext, params: dict[str, Any], engine: str) -> None:
    """Record the version's hair_source (only when the library is on or a param names it, so today's builds keep
    today's params). An explicit "model" (the hair_fit Fix) sets the asset back to today's hair."""
    explicit = params.get("hair_source")
    src, note = hairlib.mesh_source(sc.asset, explicit, engine)
    if src is None:
        return
    sc.set_params(hair_source=src)
    if note:
        sc.set_metrics(hair_library_note=note)
    if explicit == hairlib.MODEL and hairlib.asset_source(sc.asset) == hairlib.LIBRARY:
        hairlib.set_choice(sc.db, sc.asset, hairlib.MODEL, changed_by="fix")


# --- Out of memory on the card ----------------------------------------------------------------------------------------
# A card that runs out of memory fails the 3D build with the engine's own words. The build frees its card and runs once
# more; if that also runs out, it runs with the other builder once; then it stops with a plain message. Any other error
# is raised as it is, and a build that succeeds is never touched.
OOM_MARKERS = ("out of memory", "allocation on device", "too large to decode")
OOM_FREE_SETTLE_SECONDS = 2.0
TOO_COMPLEX_MESSAGE = ("The picture is too complex for the graphics card: the 3D model ran out of graphics memory with both "
                       "builders. Try a simpler picture, with fewer loose pieces.")


def is_out_of_memory(err: BaseException) -> bool:
    """Whether a build failed because its card ran out of memory: the engine's own words in the error text, including
    the messages of the failed node that a ComfyError carries."""
    if not isinstance(err, ComfyError):
        return False
    text = " ".join([str(err), *err.exception_messages]).lower()
    return any(marker in text for marker in OOM_MARKERS)


def other_builder(builder: str) -> str:
    """The builder the out-of-memory retry tries after the first one ran out: the other of the two."""
    return "pixal3d" if builder == DEFAULT_BUILDER else DEFAULT_BUILDER


async def _free_card(sc: StageContext) -> None:
    """Asks the job's card to let go of its models and memory (the engine has no prompt running after a failed build)."""
    await sc.client().free()
    await asyncio.sleep(OOM_FREE_SETTLE_SECONDS)


async def _trellis_with_recovery(sc: StageContext, params: dict[str, Any]) -> None:
    """_trellis, with the out-of-memory steps: free and retry, then the other builder, then the plain message. Each try
    is recorded in metrics.oom_tries."""
    tries: list[dict[str, Any]] = []

    def record(builder: str, result: str) -> None:
        tries.append({"builder": builder, "result": result})
        sc.set_metrics(oom_tries=list(tries))

    try:
        await _trellis(sc, params)
        return
    except ComfyError as e:
        if not is_out_of_memory(e):
            raise
        # The builder the build actually used: _trellis records it before it draws, and a version that names none
        # takes the category's default, which is not always TRELLIS.2.
        first = redo.used(sc.version).get("builder") or builder_of(params)
        record(first, "out_of_memory")
    sc.progress(0.05, "The graphics card ran out of memory, so it is freed and the 3D model is built again")
    await _free_card(sc)
    try:
        await _trellis(sc, params)
        record(first, "built_after_free")
        return
    except ComfyError as e:
        if not is_out_of_memory(e):
            raise
        record(first, "out_of_memory_again")
    other = other_builder(first)
    sc.progress(0.05, "The graphics card ran out of memory again, so the 3D model is built with the other builder")
    await _free_card(sc)
    try:
        await _trellis(sc, {**params, "builder": other})
        record(other, "built_with_other_builder")
        return
    except ComfyError as e:
        if not is_out_of_memory(e):
            raise
        record(other, "out_of_memory")
    except Exception as e:  # noqa: BLE001  (the other builder cannot run here, e.g. its files are not installed)
        record(other, f"unavailable: {str(e)[:200]}")
    raise RuntimeError(TOO_COMPLEX_MESSAGE)


async def run(sc: StageContext, params: dict[str, Any]) -> None:
    engine = params.get("engine") or "trellis"
    hair_source(sc, params, engine)
    if engine == "hy3d":
        await _hy3d(sc, params)
    elif engine == "trellis":
        await _trellis_with_recovery(sc, params)
    else:
        raise ValueError(f"unknown mesh engine {engine!r}")
    await steptime.run(sc, "audit", audit(sc))   # silhouette render, geometry and hair checks in Blender, then judge


async def upload(sc: StageContext, params: dict[str, Any], view: str | None = None) -> None:
    """Your own 3D model ("Use my own 3D model", POST /api/assets/{aid}/stages/mesh/upload): vgac/model_import.py."""
    from .. import model_import

    await model_import.run_job(sc)


# Settings of a step 3 version made from your own model (vgac/model_import.py), never carried into a build.
IMPORT_PARAMS = ("source", "engine", "file_name", "turn", "texture_size", "hair_source")


def inherit(parent_params: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    """Parent params under the new ones, without the triangle target and texture size the parent took from the recipe
    (only a chosen value carries over, so a new run follows the recipe as it is now)."""
    base = dict(parent_params or {})
    if base.get("engine") == "upload":
        # A Fine-tune or a described change of your own model builds a new model from the pictures of steps 1 and 2
        # (renders of yours): none of the import's own settings apply to a build.
        for key in IMPORT_PARAMS:
            base.pop(key, None)
    if "hair_source" not in params:
        base.pop("hair_source", None)  # upstream follows the asset's hair setting unless the new params name one
    for key, src in (("target_faces", "target_faces_source"), ("texture_size", "texture_source")):
        if base.get(src) == "recipe" and key not in params:
            base.pop(key, None)
        base.pop(src, None)
    base.pop("full_budget", None)  # set again by the run when the route still applies
    return {**base, **params}


async def refine(sc: StageContext, instruction: str, view: str | None, mask_png: Path | None, params: dict[str, Any]) -> None:
    parent = sc.parent
    merged = {**inherit(redo.for_run(sc, {}), params), "seed": params.get("seed") or random_seed(), "instruction": instruction}
    for key in EDIT_PARAMS:
        merged.pop(key, None)  # the parent's edit is used below as the picture to edit, never as this version's own
    sc.set_params(instruction=instruction, refine_of=parent.id if parent else None)
    # A change in words edits the build it is made on, so a one-picture parent is built from one picture again, even
    # where the category's own builder could run now (change_words allows the change on what the parent was built with).
    ran = (getattr(parent, "resolved", None) or {}).get("builder") if parent is not None else None
    if not merged.get("builder") and ran == DEFAULT_BUILDER:
        merged["builder"] = ran
    one_picture = False
    if (merged.get("engine") or "trellis") == "trellis" and instruction.strip() and merged.get("edit_picture") is not False:
        builder = default_builder(sc, merged)[0]
        if builder != DEFAULT_BUILDER:
            # The four-view build never reads the edited picture, so no minutes are spent on an unchanged model.
            raise ValueError(change_words.NOTHING_WOULD_CHANGE + change_words.INSTEAD["mesh"])
        one_picture = True
    if one_picture:
        input_view = merged.get("input_view") or redo.used(parent).get("input_view") or sc.category.get("input_view_default") or "concept"
        merged["input_view"] = input_view
        if sc.file(EDITED_KEY) is None:  # a Resume keeps the edit it already made
            from_parent = _parent_edit(sc, input_view)
            await _edit_picture(sc, instruction, from_parent or _input_image(sc, input_view), parent.id if from_parent and parent else None)
        else:
            sc.set_params(picture_edit=True)
    await _rerun_from_mesh_parent(sc, merged)


async def adjust(sc: StageContext, params: dict[str, Any]) -> None:
    parent = sc.parent
    merged = inherit(redo.for_run(sc, {}), params)
    for key in EDIT_PARAMS:
        merged.pop(key, None)
    # Fine-tune of a version built from an edited picture keeps that picture (same engine and view only).
    input_view = merged.get("input_view") or redo.used(parent).get("input_view") or sc.category.get("input_view_default") or "concept"
    kept = _parent_edit(sc, input_view) if (merged.get("engine") or "trellis") == "trellis" and builder_of(merged) == DEFAULT_BUILDER else None
    if kept is not None:
        merged["input_view"] = input_view  # the edited picture goes with the view it was made of
    if kept is not None and sc.file(EDITED_KEY) is None:
        sc.register(EDITED_KEY, sc.copy_in(kept, "edited_cutout.png"))
        pic = library.version_file(parent, "edited_picture", sc.settings) if parent else None
        if pic is not None and Path(pic).is_file():
            sc.register("edited_picture", sc.copy_in(pic, "edited_picture.png"))
    if kept is not None or (sc.file(EDITED_KEY) is not None and (sc.version.params or {}).get("picture_edit")):
        sc.set_params(picture_edit=True, edit_seed=(parent.params or {}).get("edit_seed") if parent else None,
                      edit_from=parent.id if parent else None)
    await _rerun_from_mesh_parent(sc, merged)


async def _rerun_from_mesh_parent(sc: StageContext, merged: dict[str, Any]) -> None:
    # Inputs come from the lineage above the mesh parent; lineage_file walks through it, so nothing to swap.
    await run(sc, merged)


# --- the picture edit behind a refine instruction ---------------------------------------------------------------------

EDITED_KEY = "edited_cutout"
# The hand redraw (the mesh param hand_edit): what the phase 0 trials used. Fingers resolve in the build only when they
# are separate in the picture, and the three-quarter view shows a hand edge-on unless its back faces the camera.
HAND_EDIT = ("Redraw only the hands: each hand open with the back of the hand toward the camera, all five fingers straight, long and "
             "slightly spread apart with clear gaps between them, thumb separate." + buildpose.KEEP_WORN)
# Params that belong to one version's own picture edit: never inherited as they are.
EDIT_PARAMS = ("picture_edit", "edit_seed", "edit_from")
# After the person's words, so the edit changes only what they asked for and the cutout stays usable for 3D.
EDIT_SUFFIX = ("Change only what is asked. Keep everything else exactly the same: the same character, design, colours, "
               "materials, outfit, every tool, weapon and attachment, pose, camera angle, size and framing, the whole body in "
               "frame, on a plain white background.")
EDIT_MEGAPIXELS = 1.0


def edit_prompt(instruction: str) -> str:
    text = " ".join(instruction.split())
    if text and text[-1] not in ".!?":
        text += "."
    return f"{text} {EDIT_SUFFIX}"


def edit_size(w: int, h: int, megapixels: float = EDIT_MEGAPIXELS) -> tuple[int, int]:
    """The edit's output size: the picture's shape at about a megapixel, each side a multiple of 16."""
    scale = (megapixels * 1024 * 1024 / max(1, w * h)) ** 0.5
    return max(256, int(round(w * scale / 16)) * 16), max(256, int(round(h * scale / 16)) * 16)


def _edited_cutout(sc: StageContext) -> Path | None:
    if not (sc.version.params or {}).get("picture_edit"):
        return None
    p = sc.file(EDITED_KEY)
    return Path(p) if p is not None and Path(p).is_file() else None


def _parent_edit(sc: StageContext, input_view: str) -> Path | None:
    """The parent mesh version's edited cutout, when it made one from the same view."""
    parent = sc.parent
    if parent is None or parent.stage != "mesh" or not (parent.params or {}).get("picture_edit"):
        return None
    if (redo.used(parent).get("input_view") or sc.category.get("input_view_default") or "concept") != input_view:
        return None
    p = library.version_file(parent, EDITED_KEY, sc.settings)
    return Path(p) if p is not None and Path(p).is_file() else None


def _picture_cards(sc: StageContext) -> list[str]:
    """Where the edit runs: the card that makes pictures, then this job's own card if that one cannot be reached."""
    out: list[str] = []
    for name in (sc.settings.stage_instances.get("concept"), sc.ctx.instance):
        if name and name in sc.ctx.clients and name not in out:
            out.append(name)
    return out


async def _edit_once(sc: StageContext, instruction: str, white: Path, w: int, h: int, cards: list[str], n: int) -> dict[str, Any]:
    """One edit of the white-backed picture on the first card that works, and its cut-out; try n (0 first) names the files."""
    seed = random_seed()
    suffix = "" if n == 0 else f"_{n + 1}"
    last: Exception | None = None
    for card in cards:
        try:
            name = await sc.stage_input(white, f"vgac_{sc.version.id[:8]}_mesh_edit_src.png", card)
            entry = await sc.comfy(edit_graph(name, edit_prompt(instruction), seed, sc.prefix("edit"), w, h), instance=card, poll=1.0,
                                   message="Editing the picture as described" + (", second try" if n else ""), base=0.0, span=0.04)
            edited = await sc.download_image(entry, "save", sc.dir / f"edited_picture{suffix}.png", card)
            cut = await sc.cutout(Path(edited), f"edited_cutout{suffix}", instance=card, base=0.04, span=0.01)
            break
        except Exception as e:  # noqa: BLE001  (try the next card; a cancelled job stops at once)
            if type(e).__name__ == "JobCancelled":
                raise
            last = e
    else:
        raise RuntimeError(f"the picture could not be edited: {last}")
    stats = cut.get("stats") or {}
    if stats.get("empty") or float(stats.get("coverage") or 0) < 0.02:
        raise RuntimeError("the edited picture came out without the character; try the change again or word it differently")
    return {"seed": seed, "card": card, "entry": entry, "picture": edited, "cutout": Path(cut["cutout"])}


async def _edit_picture(sc: StageContext, instruction: str, src: Path, edit_from: str | None, guarded: bool = False) -> Path | None:
    """Edit the input picture with the instruction and cut it out; registers edited_picture and edited_cutout.
    guarded: the character guard (buildpose.guard) compares each try with `src`; a refused try is drawn again with a
    new seed (POSE_GUARD_RETRIES more times), and when every try is refused nothing is registered and None comes back
    (the hand_guard check, from metrics.hand_guard, then says so). UNTESTED ON A CARD (WP-09)."""
    white = await asyncio.to_thread(imaging.white_composite, src, sc.dir / "edit_source.png")
    w, h = edit_size(*image_size(white))
    cards = _picture_cards(sc)
    if not cards:
        raise RuntimeError("no graphics card can edit the picture")
    sc.use_model("qwen_edit")
    sc.use_model("qwen_lightning_lora")
    tries: list[dict[str, Any]] = []
    for n in range(1 + (POSE_GUARD_RETRIES if guarded else 0)):
        try:
            made = await _edit_once(sc, instruction, white, w, h, cards, n)
        except Exception as e:  # noqa: BLE001  (a failed reroll is a refused try; the first failure still fails the step)
            if n == 0 or type(e).__name__ == "JobCancelled":
                raise
            tries[-1]["guard"] = {**tries[-1]["guard"], "ok": False}
            break
        if guarded:
            made["guard"] = await asyncio.to_thread(buildpose.guard, src, made["cutout"])
        tries.append(made)
        if not guarded or made["guard"]["ok"]:
            break
    kept = tries[-1]
    if guarded:
        g = kept["guard"]
        sc.set_metrics(hand_guard={"tries": len(tries), "ok": g["ok"], "reasons": g["reasons"], "not_compared": g["not_compared"],
                                   "seeds": [t["seed"] for t in tries], "measures": [t["guard"].get("measures") for t in tries]})
        if not g["ok"]:
            sc.register("hand_refused_picture", kept["picture"])
            sc.register("hand_refused_cutout", kept["cutout"])
            return None
    sc.register("edited_picture", kept["picture"])
    sc.register(EDITED_KEY, kept["cutout"])
    sc.set_params(picture_edit=True, edit_seed=kept["seed"], edit_from=edit_from)
    sc.set_metrics(picture_edit={"seed": kept["seed"], "card": kept["card"], "size": [w, h],
                                 "elapsed_seconds": kept["entry"].get("elapsed_seconds"), "prompt": edit_prompt(instruction)})
    return kept["cutout"]
