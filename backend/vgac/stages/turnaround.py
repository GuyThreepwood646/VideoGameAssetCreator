"""Stage 2, preview turnaround: concept image -> views with Qwen-Image-Edit-2511 + multiple-angles LoRA, per-view
BiRefNet cutouts and consistency checks (instance B).

Checks per view against the front view: silhouette height ratio, bounding-box aspect, colour histogram distance,
and left-right mirror IoU. A failing view is re-rolled with a new seed once when auto_reroll is on, then
flagged. refine re-runs one view; adjust re-runs the whole set with new params.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .. import bodymarks, buildpose, hair_sides, hairlib, handwork, library, quality, redo, reference, side_agree, steptime
from ..db import Version
from ..graphs.qwen_edit import (BACK_HAIR_SENTENCE, BACK_SIDES_SENTENCE, CAMERA_TURNS, CUT_NODE, SHEET_INPUT, SHEET_ORDER, angle_cutout_graph, angle_graph, camera_graph,
                                edit_graph, sheet_graph, view_prompt)
from ..imaging import alpha_bbox, apply_mask, colour_histogram, contact_sheet, histogram_distance, pair_overlap, pose_extents, white_composite
from .base import StageContext, random_seed
from .concept import redraw_words, stage_recipe
from .picture_loras import chosen_ids, edit_loras

DEFAULT_VIEWS = ["front", "left", "back", "right", "quarter"]
# The three-quarter view from the other side: off by default for humanoids (`second_quarter: false`), and opt-in via
# `second_quarter: true` (or when `source_project: true` is turned on for another category). When `second_quarter` is
# off, quarter2 is not added and second_quarter_check returns None (no warning). When opted in and missing, the step
# warns (second_quarter_check) and offers to draw just that view (add_views).
SECOND_QUARTER = "quarter2"
SECOND_QUARTER_CATEGORIES = ("humanoid",)


def wants_second_quarter(category: str | None, params: dict[str, Any]) -> bool:
    """Whether this asset draws the second three-quarter view (`quarter2`): for humanoids, only when explicitly opted
    in (`second_quarter=True`, off by default); for other categories, when `source_project=True`."""
    if category in SECOND_QUARTER_CATEGORIES:
        return params.get("second_quarter") is True
    return params.get("source_project") is True


def with_second_quarter(views: list[str], category: str | None, params: dict[str, Any]) -> list[str]:
    if (wants_second_quarter(category, params) and "quarter" in views and SECOND_QUARTER not in views
            and params.get("second_quarter") is not False):
        i = views.index("quarter") + 1
        return views[:i] + [SECOND_QUARTER] + views[i:]
    return views


def second_quarter_check(category: str | None, params: dict[str, Any], views: Any) -> dict[str, Any] | None:
    """second_quarter (warn): the failed check when the second three-quarter view was opted into (or clean-up paints
    from the views on another category) but this step holds no second three-quarter view; None when it is there, when
    second_quarter is off (the default for humanoids), or the asset does not need it."""
    if not wants_second_quarter(category, params) or SECOND_QUARTER in views:
        return None
    switched_off = params.get("second_quarter") is False
    return quality.check("second_quarter", False, 0, 1, vars={"switched_off": switched_off})


def set_step_checks(sc: StageContext, new: list[dict[str, Any]], drop: tuple[str, ...] = ()) -> None:
    """Add checks to the step's own (the bald picture's, the second three-quarter view's), each replacing an older one of
    its name (and `drop` names removed), and write the summary."""
    names = {c["name"] for c in new} | set(drop)
    kept = [c for c in ((getattr(sc.version, "metrics", None) or {}).get("checks") or []) if c.get("name") not in names]
    sc.set_metrics(**quality.summarise(kept + list(new)))


# CARD TRIAL 2026-11-13: OFF. The references zoomed and cropped the back in 7 of 10 draws (legs cut, pose_held fails) and cost about 65 percent more time per back; see the trial notes. True: a character's back view is drawn last, with the two finished side views as pictures
# 2 and 3 (the kept picture stays picture 1) and words asking the hair to match them (graphs/qwen_edit.BACK_SIDES_SENTENCE),
# because the back came out with a narrower, shorter column of hair than the sides show. False, or `back_references: false`
# in a version's settings: as before. Always off where the hair comes from the library (the bald pictures have no hair to
# match and the haired views are replaced) and for any turn method but the standard one. metrics.back_references records it.
BACK_REFERENCES = False
# True: when a back view fails hair_matches_sides because its hair is swept to one side, the redraws are drawn with
# graphs/qwen_edit.BACK_HAIR_SENTENCE (the hair hangs straight down the back, no wind, nothing streaming out to a side). Never on
# the first draw: from the first draw it gave two short-haired men long hair and turned a braid and two ponytails into a loose
# curtain (card test 2026-11-14). A sweep verdict exists only for loose long hair below the shoulders, so tied-up and short hair
# never get the words. False, or `back_hair_words: false` in a version's settings: never. Standard turn method, humanoids that
# are not bald only (library hair has its own hair).
BACK_HAIR_WORDS = True


def back_hair_words_on(sc: StageContext, params: dict[str, Any], method: str) -> bool:
    chosen = params.get("back_hair_words")
    on = BACK_HAIR_WORDS if chosen is None else bool(chosen)
    return bool(on and method == "standard" and _category(sc) == "humanoid" and not _bald_on(sc, params))


def back_references_on(sc: StageContext, params: dict[str, Any], method: str) -> bool:
    chosen = params.get("back_references")
    on = BACK_REFERENCES if chosen is None else bool(chosen)
    return bool(on and method == "standard" and _category(sc) == "humanoid" and not _bald_on(sc, params))


def hair_not_measured(why: str) -> dict[str, Any]:
    """hair_matches_sides when there was nothing to compare (bald, short or tied-up hair, a hat, a mask that could not follow
    the hair): it passes (a back is never redrawn for it) but says it was not measured, never that the hair matches."""
    return {"id": "hair_matches_sides", "ok": True, "value": "not measured", "limit": None, "measured": False, "severity": "warn",
            "help": ("Not measured: the hair in this back view was not compared with the side views, because "
                     f"{hair_sides.NOT_MEASURED.get(why, why)}.")}


def hair_check(res: dict[str, Any]) -> dict[str, Any]:
    """hair_matches_sides (warn) from hair_sides.compare_with_reason: the back view's hair against the side views' (how far down it
    reaches and how wide) and against itself (swept to one side). value is how much higher the back's hair ends than theirs
    (a share of the head-to-shoulder height), or, when only the sweep was measured, how much further it reaches to one side
    than to the other (head widths); the sentence is the check's own."""
    swept = bool(res.get("swept"))
    gap = res.get("end_gap")
    if res["ok"]:
        if gap is None:
            text = ("The hair in this back view hangs evenly on both sides of the spine. How far down it reaches and how wide "
                    "it is were not compared with the side views.")
        else:
            text = "The hair in this back view is as long and as wide as the side views show it."
    else:
        if swept:
            what = "is swept out to one side of the back, where the side views show it hanging straight down"
        elif gap > res["limit"]:
            what = ("is shorter than the side views show it: it stops higher up, at the neck, where they show it falling to the shoulders")
        else:
            what = "is a narrow strip down the middle of the back, where the side views show it falling wider"
        text = (f"The hair in this back view {what}. The 3D model and its texture take the back of the hair from this "
                "picture, so the hair would look different from behind. Draw this view again.")
    sweep = res.get("sweep") or {}
    only_sweep = gap is None
    return {"id": "hair_matches_sides", "ok": res["ok"], "value": sweep.get("asym") if only_sweep else gap,
            "limit": hair_sides.MAX_SWEEP if only_sweep else res["limit"],
            "width_ratio": res["width_ratio"], **({"sweep": sweep} if sweep else {}), "severity": "warn", "help": text}


MAX_REROLLS = 1
# A drawn view of a non-humanoid that fails only the colour check, this far from the front view, is not drawn again: a
# second drawing at such a distance seldom passes. The first drawing is kept and flagged.
COLOUR_NO_REDRAW_ABOVE = 0.45
# side_agree (vgac/side_agree.py): the left and right views checked against the front and back once all three exist.
SIDE_CHECKED = ("left", "right")
# UNTESTED ON A CARD: True: the side views are checked by side_agree after all views exist. False, or `side_agree: false` in a
# version's settings: never. metrics.views[view].checks carries the result when on.
SIDE_AGREE = True


def side_agree_on(sc: StageContext) -> bool:
    chosen = (getattr(getattr(sc, "version", None), "params", None) or {}).get("side_agree")
    return SIDE_AGREE if chosen is None else bool(chosen)
# Views drawn from opposite sides of the figure. The later-drawn one of a pair is checked against the earlier one
# (same_side): mirror images of each other when right, the same way round when one was drawn from the wrong side.
# Only left and right also take the mirror_iou limit, as before, and only when the category is symmetric (symmetric_on).
PARTNER = {"left": "right", "right": "left", "quarter": SECOND_QUARTER, SECOND_QUARTER: "quarter"}
MIRROR_PAIRS = ("left", "right")
# same_side fails when the as-drawn overlap beats the mirrored one by more than this. Not zero: a subject that looks the
# same from both sides (a barrel, a figure standing square to the camera) has the two overlaps equal, and noise would
# decide. The realistic test's two faulty pairs sit at +0.285 and +0.150, its 20 good pairs at -0.017 and below.
SAME_SIDE_MARGIN = 0.05
# pose_held: the views seen straight from the front or the back must keep the picture's pose. Their arm reach (outline
# width from shoulder to wrist height) and leg reach (width over the lower 40 percent), each as a share of the figure's
# height, are compared with the same of the picture's cut-out; a ratio outside the range means arms or legs are in a
# different place. The realistic test (17 runs): front views 0.34 to 0.62 of the picture's arm and leg reach in 16
# runs where the drawn arms hung down or the legs closed, 1.00 in the 1 run that held the pose; back views 0.95 to
# 1.03 (arms) and 0.87 to 0.96 (legs) in all 17. The gap between 0.62 and 0.87 holds the limits. Side and
# three-quarter views are not checked: a side outline hides arm spread, and no stored view of either kind has a
# known-held pose to calibrate against.
# The two three-quarter views are checked too, with limits of their own, because the 3D step is built from one of them
# (stages/mesh.choose_build_view): a turn of 45 degrees narrows the outline, so the held-pose arm ratio sits near 0.7
# there, not 1.0. The realistic test (15 runs): quarter arm ratio 0.61 to 0.72 in 14 runs and 0.46 in the 1 run that lost
# the pose (arms hanging; M1-outfit1), quarter2 0.74 to 0.98 in all 15; the gap between 0.46 and 0.61 holds the lower arm
# limit. The leg limits are a guard only: no stored view lost its legs (quarter 0.72 to 0.90, quarter2 0.81 to 1.23),
# so there is no failing example behind them.
POSE_VIEWS = ("front", "back")
THREEQ_VIEWS = ("quarter", SECOND_QUARTER)
POSE_ARM_RANGE = (0.8, 1.25)
POSE_LEG_RANGE = (0.75, 1.3)
THREEQ_ARM_RANGE = (0.55, 1.25)
THREEQ_LEG_RANGE = (0.6, 1.4)
POSE_CHECKED = POSE_VIEWS + THREEQ_VIEWS
PARTNER_WORDS = {"left": "left side", "right": "right side", "quarter": "three-quarter", SECOND_QUARTER: "other three-quarter"}
LIMITS = {"height_ratio": (0.75, 1.3), "hist_distance": 0.35, "mirror_iou": 0.55, "min_coverage": 0.02}

# How the views are turned (turn_method). standard: the multiple-angles LoRA, one view at a time, every category.
# sheet: the character turnaround sheet LoRA draws front, right, back, left and quarter in one picture; characters
# only, it makes the look more photographic (bake-off 5.1). shadow_free: the camera-angle LoRA turns the camera
# around the concept on white, no cast shadows; rigid props only, colours match a little less (bake-off 5.2).
# A view a method cannot draw (top), a failing view's redraws with the sheet and any redraw of a sheet view with a
# described change use the standard method; metrics.views[view].method says which one drew each view.
TURN_METHODS: dict[str, list[str] | None] = {"standard": None, "sheet": ["humanoid"], "shadow_free": ["prop_rigid"]}
METHOD_ADDON = {"standard": ("qwen_angles", "qwen_angles_lora"), "sheet": ("turnaround_sheet", "qwen_sheet_lora"),
                "shadow_free": ("turnaround_white", "qwen_camera_lora")}
METHOD_STRENGTH = 1.0  # the sheet and the camera LoRA ran at 1.0 in the bake-off; lora_strength is the standard one's
SHEET_MIN_WIDTH = 20  # a run of figure columns narrower than this is a speck, not a figure
VIEW_SIZE = 1024  # each figure cut from the sheet is padded to a square and scaled to this, like a standard view


def turn_method(category: str | None, params: dict[str, Any]) -> str:
    """The version's turn_method, checked against the asset's category (standard when not set)."""
    m = str(params.get("turn_method") or "standard")
    if m not in TURN_METHODS:
        raise ValueError(f"turn_method must be one of {sorted(TURN_METHODS)}")
    allowed = TURN_METHODS[m]
    if allowed is not None and category not in allowed:
        what = {"sheet": "characters", "shadow_free": "rigid props"}[m]
        raise ValueError(f"the {m} turn is for {what} only")
    return m


def _category(sc: StageContext) -> str | None:
    return getattr(getattr(sc, "asset", None), "category", None)


def symmetric_on(sc: StageContext) -> bool:
    """Whether the asset's category is meant to be mirror-symmetric (data/categories symmetric). Unknown: yes, as before."""
    cid = _category(sc)
    if not cid:
        return True
    try:
        return bool(reference.category(cid).get("symmetric", True))
    except KeyError:
        return True


def method_draws(method: str, view: str) -> bool:
    """Whether `method` itself can draw `view` (else the standard method draws it)."""
    if method == "sheet":
        return view in SHEET_ORDER
    if method == "shadow_free":
        return view == "front" or view in CAMERA_TURNS
    return True


def _source_image(sc: StageContext, source: Version | None) -> Path:
    """The concept image of `source`, the version the views are generated from (not necessarily sc.parent)."""
    if source is None:
        raise ValueError("turnaround needs a concept parent version")
    src = library.version_file(source, "image", sc.settings)
    if src is None:
        raise FileNotFoundError("parent concept image missing")
    return src


def concept_of(sc: StageContext, v: Version | None) -> Version | None:
    """The concept version a turnaround version's views come from: up the parents past every adjust and refine of
    the turnaround (a bald_only adjust, a refine of a refine), to the first version that is not a turnaround. For a
    turnaround made straight from the concept this is its parent, as before; None when there is none."""
    seen: set[str] = set()
    cur = sc.db.get(Version, v.parent_version_id) if v is not None and v.parent_version_id else None
    while cur is not None and cur.stage == "turnaround" and cur.id not in seen:
        seen.add(cur.id)
        cur = sc.db.get(Version, cur.parent_version_id) if cur.parent_version_id else None
    return None if cur is None or cur.stage == "turnaround" else cur


def same_side_check(view: str, as_drawn: float, mirror: float) -> dict[str, Any]:
    """same_side: fails when this view's outline matches its partner's better as drawn than mirrored, which means both
    were drawn from the same side of the figure (the realistic test: both side views of one run faced the same way and
    the 3D model came out facing backwards; both three-quarter views of another showed the same cheek). value is the
    as-drawn overlap, limit the mirrored one plus SAME_SIDE_MARGIN. A warning, like the other view checks; the sentence
    is the check's own."""
    ok = as_drawn <= mirror + SAME_SIDE_MARGIN
    partner = PARTNER_WORDS.get(PARTNER.get(view, ""), "opposite")
    if ok:
        text = f"This view and the {partner} view are drawn from opposite sides of the figure."
    else:
        text = (f"This view looks drawn from the same side as the {partner} view: their outlines match better as drawn "
                f"({as_drawn:.0%}) than mirrored ({mirror:.0%}). Draw this view again, or the model can come out facing "
                "the wrong way or with one side painted twice.")
    return {"id": "same_side", "ok": ok, "value": round(as_drawn, 4), "limit": round(mirror + SAME_SIDE_MARGIN, 4), "severity": "warn",
            "help": text}


def colour_redraw_skipped(category: str | None, info: dict[str, Any]) -> bool:
    """Whether a failing view's first drawing is kept without a redraw: a known category other than humanoid, the colour
    check the only failed one, and its distance above COLOUR_NO_REDRAW_ABOVE."""
    if not category or category == "humanoid":
        return False
    failed = [c["name"] for c in info.get("checks", []) if not c.get("passed")]
    return failed == ["hist_dist"] and info.get("hist_dist", 0.0) > COLOUR_NO_REDRAW_ABOVE


def _view_name(view: str) -> str:
    return {"quarter": "three-quarter view", SECOND_QUARTER: "other three-quarter view"}.get(view, f"{view} view")


def pose_check(view: str, ext: dict[str, float], ref: dict[str, float]) -> dict[str, Any]:
    """pose_held: fails when this front or back view's arms or legs reach sideways a different amount than the
    picture's (ext and ref are imaging.pose_extents of the view and of the picture's cut-out). value is the arm ratio,
    leg_ratio the other; a warning, with a sentence saying which view and what differs."""
    arm_range, leg_range = (THREEQ_ARM_RANGE, THREEQ_LEG_RANGE) if view in THREEQ_VIEWS else (POSE_ARM_RANGE, POSE_LEG_RANGE)
    arm = ext["arm"] / max(1e-6, ref["arm"])
    leg = ext["leg"] / max(1e-6, ref["leg"])
    arm_ok = arm_range[0] <= arm <= arm_range[1]
    leg_ok = leg_range[0] <= leg <= leg_range[1]
    ok = arm_ok and leg_ok
    if ok:
        text = f"The arms and legs of this {_view_name(view)} are where they are in your picture."
    else:
        what = []
        if not arm_ok:
            what.append(f"the arms reach {arm:.0%} as far out as in your picture ({'closer to the body' if arm < 1 else 'further out'})")
        if not leg_ok:
            what.append(f"the legs are {leg:.0%} as far apart as in your picture ({'closer together' if leg < 1 else 'further apart'})")
        text = (f"In this {_view_name(view)} " + " and ".join(what) + ". The pose changed when it was drawn, so painting it onto "
                "the model can streak the arms and body. Draw this view again, or edit it so the arms and legs are where they are in your picture.")
    return {"id": "pose_held", "ok": ok, "value": round(arm, 4), "leg_ratio": round(leg, 4),
            "limit": list(arm_range), "leg_limit": list(leg_range),
            "severity": "warn", "help": text}


def view_checks(view: str, stats: dict[str, Any], front: dict[str, Any] | None, hist_front, hist_view, mirror: float | None,
                as_drawn: float | None = None, pose: tuple[dict[str, float], dict[str, float]] | None = None,
                hair: dict[str, Any] | None = None, symmetric: bool = True) -> dict[str, Any]:
    """The checks of one view. mirror and as_drawn are its outline's overlap with its partner view's (mirrored, and as
    drawn; imaging.pair_overlap), given when the partner exists: left and right take the mirror_iou limit, and every
    pair takes same_side when as_drawn is given. pose is (the view's pose_extents, the picture's) for a front or back view
    of a humanoid; it adds pose_held. hair is hair_sides.compare_with_reason's answer for a back view; it adds hair_matches_sides.
    symmetric: the category is meant to be mirror-symmetric (data/categories symmetric). Only then do left and right take
    the mirror_iou limit; a lidded chest or a one-sided vehicle is not its own mirror image, so the limit would fail it."""
    checks: list[dict[str, Any]] = []
    checks.append({"id": "coverage", "ok": stats["coverage"] >= LIMITS["min_coverage"], "value": stats["coverage"], "limit": LIMITS["min_coverage"]})
    out: dict[str, Any] = {"bbox": stats}
    if front is not None and view != "front" and front.get("height"):
        ratio = stats["height"] / max(1, front["height"])
        out["height_ratio"] = round(ratio, 4)
        lo, hi = LIMITS["height_ratio"]
        checks.append({"id": "height_ratio", "ok": lo <= ratio <= hi, "value": round(ratio, 4), "limit": [lo, hi]})
        out["aspect"] = stats["aspect"]
        out["aspect_vs_front"] = round(stats["aspect"] / max(1e-6, front["aspect"]), 4)
    if hist_front is not None and hist_view is not None and view != "front":
        d = histogram_distance(hist_front, hist_view)
        out["hist_dist"] = round(d, 4)
        checks.append({"id": "hist_dist", "ok": d <= LIMITS["hist_distance"], "value": round(d, 4), "limit": LIMITS["hist_distance"]})
    if mirror is not None and view in MIRROR_PAIRS and symmetric:
        out["mirror_iou"] = round(mirror, 4)
        checks.append({"id": "mirror_iou", "ok": mirror >= LIMITS["mirror_iou"], "value": round(mirror, 4), "limit": LIMITS["mirror_iou"]})
    if mirror is not None and as_drawn is not None:
        out["pair_as_drawn"], out["pair_mirrored"] = round(as_drawn, 4), round(mirror, 4)
        checks.append(same_side_check(view, as_drawn, mirror))
    if pose is not None and view in POSE_CHECKED:
        pc = pose_check(view, *pose)
        out["pose_arm_ratio"], out["pose_leg_ratio"] = pc["value"], pc["leg_ratio"]
        checks.append(pc)
    if hair is not None and view == "back":
        if hair.get("measured") is False:
            checks.append(hair_not_measured(hair["why"]))
        else:
            out["hair_end_gap"], out["hair_width_ratio"] = hair["end_gap"], hair["width_ratio"]
            if hair.get("sweep"):
                out["hair_sweep"] = hair["sweep"]["asym"]
                if hair.get("swept"):
                    out["hair_swept"] = True
            checks.append(hair_check(hair))
    out["checks"] = [{"name": c["id"], "passed": c["ok"], "message": f"{c['value']} (limit {c['limit']})", **c} for c in checks]
    out["passed"] = all(c["ok"] for c in checks)
    out["ok"] = out["passed"]
    return out


# UNTESTED ON A CARD (docs/SPEED-AUDIT.md O2 a). True: each view's cut-out nodes are in the view's own graph
# (graphs/qwen_edit.angle_cutout_graph), so the engine keeps the drawing model's loader nodes from one view to the next
# instead of a separate cut-out job evicting them. False, or `cutout_in_graph: false` in a version's settings: the old
# two jobs per view. metrics.cutout_in_view_graph records which one a version used.
CUTOUT_IN_VIEW_GRAPH = True


# UNTESTED ON A CARD (docs/SPEED-AUDIT.md O7). True: the view graph's negative is the positive with zeroed values, not a
# second pass of the picture through the text encoder (the sampler runs at cfg 1.0 and never uses the negative: the
# evidence is quoted at graphs/qwen_edit.angle_graph). False, or `zero_negative: false` in a version's settings: as
# before. metrics.zero_negative records which a version used.
ZERO_NEGATIVE = True


def zero_negative_on(sc: StageContext) -> bool:
    chosen = (getattr(getattr(sc, "version", None), "params", None) or {}).get("zero_negative")
    return ZERO_NEGATIVE if chosen is None else bool(chosen)


def cutout_in_graph(sc: StageContext) -> bool:
    chosen = (getattr(getattr(sc, "version", None), "params", None) or {}).get("cutout_in_graph")
    return CUTOUT_IN_VIEW_GRAPH if chosen is None else bool(chosen)


# PL-426: the angles LoRA draws its "front-left quarter" and "left side" tags (our quarter2 and right) short of their
# turn, and quarter2 twisted: on the realistic knight the body at -27.5 to -37.5 with the head 10 to 25 degrees further,
# while its "front-right quarter" tag lands square. These views are drawn from the mirrored start picture with the other
# side's tag and mirrored back, so every view uses a direction the LoRA draws well. Card trial 2026-12-31 (4 seeds knight,
# 3 seeds swimwear woman, same seeds): quarter2 body at -42.5 to -47.5 and the head within 8 degrees of it; the right side
# 5 degrees nearer -90. Humanoids only (not tried on other categories). `mirror_drawn: false` in a version's settings
# draws them as before; metrics.views[view].mirror_drawn records it.
MIRROR_DRAWN = {"quarter2": "quarter", "right": "left"}
MIRROR_DRAWN_ON = True


_SIDE_WORDS = re.compile(r"\b(left|right)\b", re.IGNORECASE)


def mirror_drawn_on(sc: StageContext) -> bool:
    chosen = (getattr(getattr(sc, "version", None), "params", None) or {}).get("mirror_drawn")
    return (MIRROR_DRAWN_ON if chosen is None else bool(chosen)) and _category(sc) == "humanoid"


def mirror_this_view(sc: StageContext, view: str, typed: str, references: list[str] | None,
                     loras: list[dict[str, Any]] | None) -> bool:
    """Whether this drawing goes the mirror route. Not when the person's own typed words name a side (in the mirrored
    picture they would mean the other one; the recipe's words and the project rules are not read, so a side word there
    cannot switch the route off for every version), and not with the person's own view LoRAs, which learned the
    character unmirrored and could pull a one-sided feature back to its trained side (not tried on a card)."""
    return (view in MIRROR_DRAWN and not references and not loras and not _SIDE_WORDS.search(typed or "")
            and mirror_drawn_on(sc))


def _mirror_file(path: Path, dest: Path | None = None) -> None:
    """Mirror a picture left to right into dest (default: in place), upright first (EXIF orientation applied, as the
    engine's loader does) and in RGB or RGBA."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGBA" if "A" in im.getbands() else "RGB")
        out = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    out.save(dest or path)


async def _generate_view(sc: StageContext, src_name: str, view: str, seed: int, lora_strength: float, extra: str, base: float, span: float,
                         name: str | None = None, instance: str | None = None, references: list[str] | None = None,
                         loras: list[dict[str, Any]] | None = None, src_path: Path | None = None,
                         typed: str = "") -> dict[str, Any]:
    """One drawn view. `name` (default the view) names its files: the bald pictures use bald_<view>. `instance`: the
    card it is drawn and cut out on (default the job's own card); the graph is the same on every card. `loras`: the
    person's own LoRAs for the views (view_addons); the bald pictures pass none. `src_path`: the local start picture
    behind src_name; with it, a MIRROR_DRAWN view is drawn from its mirror image (mirror_this_view). `typed`: the
    person's own redraw words within `extra`, the only words checked for a side."""
    name = name or view
    on = {"instance": instance} if instance else {}
    mirrored = src_path is not None and mirror_this_view(sc, view, typed, references, loras)
    tag = view
    if mirrored:
        flipped = sc.dir / f"{name}_mirror_src.png"
        await asyncio.to_thread(_mirror_file, Path(src_path), flipped)
        src_name = await sc.stage_input(flipped, f"vgac_{sc.version.id[:8]}_{name}_mirror_src{'_' + instance if instance else ''}.png", **on)
        tag = MIRROR_DRAWN[view]
    prompt = view_prompt(tag, extra, _category(sc))
    if cutout_in_graph(sc):
        graph = angle_cutout_graph(src_name, prompt, seed, sc.prefix(f"{name}_{seed}"), sc.prefix(name),
                                   lora_strength=lora_strength, zero_negative=zero_negative_on(sc), references=references, loras=loras)
        entry = await sc.comfy(graph, message=f"view {name}", base=base, span=span, **on)
        raw = await sc.download_image(entry, "save", sc.dir / f"{name}_raw.png", **on)
        await sc.download_image(entry, CUT_NODE, sc.dir / f"{name}.png", **on)
        if mirrored:
            await asyncio.to_thread(_mirror_file, raw)
            await asyncio.to_thread(_mirror_file, sc.dir / f"{name}.png")
        res = await sc.finish_cutout(sc.dir / f"{name}.png", source=raw)
        return {"raw": raw, "cutout": res["cutout"], "white": res["white"], "stats": res.get("stats"), "mirror_drawn": mirrored}
    graph = angle_graph(src_name, prompt, seed, sc.prefix(f"{name}_{seed}"), lora_strength=lora_strength,
                        zero_negative=zero_negative_on(sc), references=references, loras=loras)
    entry = await sc.comfy(graph, message=f"view {name}", base=base, span=span * 0.7, **on)
    raw = await sc.download_image(entry, "save", sc.dir / f"{name}_raw.png", **on)
    if mirrored:
        await asyncio.to_thread(_mirror_file, raw)
    res = await sc.cutout(raw, name, base=base + span * 0.7, span=span * 0.3, **on)
    return {"raw": raw, "cutout": res["cutout"], "white": res["white"], "stats": res.get("stats"), "mirror_drawn": mirrored}


def _measure(cutout: Path, stats: dict[str, Any] | None, other_cutout: Path | None,
             hist_paths: dict[str, Path | None], ref_cutout: Path | None = None):
    """CPU part of a view's checks (no database access, so it runs in a worker thread): bbox stats, the outline's
    overlap with the partner view's (as drawn, mirrored), colour histograms for the views in `hist_paths`, and, given the
    picture's cut-out, the arm and leg reach of this view and of the picture (pose_held)."""
    if stats is None:
        stats = alpha_bbox(cutout)
    pair = pair_overlap(cutout, other_cutout) if other_cutout is not None else None
    hists = {v: (colour_histogram(p) if p else None) for v, p in hist_paths.items()}
    pose = (pose_extents(cutout), pose_extents(ref_cutout)) if ref_cutout is not None else None
    return stats, pair, hists, pose


def sheet_input(cutout: Path, dest: Path) -> Path:
    """The sheet LoRA's input: the concept cut-out on white, cropped to the subject and padded to SHEET_INPUT
    (turn_ab.py sheet_input)."""
    with Image.open(cutout) as im:
        im = im.convert("RGBA")
    a = np.asarray(im.getchannel("A")) > 127
    ys, xs = np.where(a)
    if not len(ys):
        raise ValueError("the concept cut-out has no subject in it")
    crop = im.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    W, H = SHEET_INPUT
    s = min(W * 0.9 / crop.width, H * 0.92 / crop.height)
    crop = crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s))), Image.LANCZOS)
    bg = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    bg.alpha_composite(crop, ((W - crop.width) // 2, (H - crop.height) // 2))
    bg.convert("RGB").save(dest)
    return dest


def sheet_figures(cutout: Path) -> list[tuple[int, int]]:
    """The column ranges [x0, x1) of the figures in a sheet cut-out: runs of columns with subject in them, wider than
    SHEET_MIN_WIDTH (turn_ab.py split_sheet)."""
    with Image.open(cutout) as im:
        a = np.asarray(im.convert("RGBA").getchannel("A")) > 127
    col = a.sum(axis=0) > 2
    figs, x, n = [], 0, len(col)
    while x < n:
        if col[x]:
            x0 = x
            while x < n and col[x]:
                x += 1
            if x - x0 > SHEET_MIN_WIDTH:
                figs.append((x0, x))
        x += 1
    return figs


# WP-53: the sheet LoRA draws every figure too narrow (measured on five characters, bakeoff/wp53/measure.json: 1.30 to
# 1.44 times narrower than the step 1 picture; the standard route matches it within 1 percent). One factor per sheet:
# the step 1 cut-out's width over height divided by the mean of the sheet's front and back figures, clamped to the
# range below. When that measure is unreliable, the fixed fallback (the median of the five measured factors) is used.
SHEET_WIDEN_FALLBACK = 1.381
SHEET_WIDEN_RANGE = (1.0, 1.6)
SHEET_WIDEN_DISAGREE = 0.10  # front and back figures differing by more than this share of their mean: unreliable
# Only the front and back figures are widened: the sides measured stouter than the standard side when widened on the
# model (bakeoff/wp53, model builds of knight, goblin and hero); the quarter was not measured. Others stay as drawn.
SHEET_WIDEN_VIEWS = ("front", "back")


def _ratio(im_alpha: np.ndarray) -> float | None:
    """width over height of the alpha (> 127) in a boolean mask, or None when empty."""
    ys, xs = np.where(im_alpha)
    if not len(xs):
        return None
    return round(float(xs.max() - xs.min() + 1) / float(ys.max() - ys.min() + 1), 4)


def figure_ratios(cutout: Path) -> list[float | None]:
    """width over height of each figure in a sheet cut-out, in left-to-right order (sheet_figures)."""
    with Image.open(cutout) as im:
        a = np.asarray(im.convert("RGBA").getchannel("A")) > 127
    return [_ratio(a[:, x0:x1]) for x0, x1 in sheet_figures(cutout)]


def sheet_widen(step1_cut: Path | None, sheet_cut: Path) -> dict[str, Any]:
    """The widening factor for one sheet (WP-53): {factor, fallback, reason, clamped, step1_ratio, front_ratio,
    back_ratio, figures}. Front and back are SHEET_ORDER's first and third figures; they are read from the sheet
    before any widening."""
    figs = figure_ratios(sheet_cut)
    front, back = (figs[0], figs[2]) if len(figs) == len(SHEET_ORDER) else (None, None)
    r1 = None
    if step1_cut is not None and Path(step1_cut).is_file():
        with Image.open(step1_cut) as im:
            r1 = _ratio(np.asarray(im.convert("RGBA").getchannel("A")) > 127)
    reason = None
    if r1 is None:
        reason = "no step 1 cut-out"
    elif len(figs) != len(SHEET_ORDER):
        reason = f"{len(figs)} figures, not {len(SHEET_ORDER)}"
    elif front is None or back is None:
        reason = "front or back figure missing"
    elif abs(front - back) / ((front + back) / 2) > SHEET_WIDEN_DISAGREE:
        reason = "front and back figures disagree"
    if reason is not None:
        factor, fallback, clamped = SHEET_WIDEN_FALLBACK, True, False
    else:
        raw = r1 / ((front + back) / 2)
        lo, hi = SHEET_WIDEN_RANGE
        factor = min(max(raw, lo), hi)
        fallback, clamped = False, factor != raw
    return {"factor": round(factor, 4), "fallback": fallback, "reason": reason, "clamped": clamped,
            "step1_ratio": r1, "front_ratio": front, "back_ratio": back, "figures": len(figs)}


def _square(im: Image.Image, fill: tuple[int, ...]) -> Image.Image:
    side = max(im.width, im.height)
    bg = Image.new(im.mode, (side, side), fill)
    bg.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return bg.resize((VIEW_SIZE, VIEW_SIZE), Image.LANCZOS)


def split_sheet(raw: Path, cutout: Path, out_dir: Path, widen: float = 1.0) -> dict[str, dict[str, Path]] | None:
    """The sheet cut into one picture per view, in SHEET_ORDER: {view: {raw, cutout, white}}, each padded to a square
    of VIEW_SIZE like a standard view. widen stretches each figure sideways by that factor first (WP-53: the sheet
    LoRA draws figures too narrow). None when the sheet does not hold exactly five figures."""
    figs = sheet_figures(cutout)
    if len(figs) != len(SHEET_ORDER):
        return None
    with Image.open(raw) as im:
        rgb = im.convert("RGB")
    with Image.open(cutout) as im:
        rgba = im.convert("RGBA").resize(rgb.size)
    out: dict[str, dict[str, Path]] = {}
    for view, (x0, x1) in zip(SHEET_ORDER, figs):
        box = (max(0, x0 - 10), 0, min(rgb.width, x1 + 10), rgb.height)
        r_im, c_im = rgb.crop(box), rgba.crop(box)
        f = widen if view in SHEET_WIDEN_VIEWS else 1.0
        if f != 1.0:
            w = max(1, round(r_im.width * f))
            r_im, c_im = r_im.resize((w, r_im.height), Image.LANCZOS), c_im.resize((w, c_im.height), Image.LANCZOS)
        r = out_dir / f"{view}_raw.png"
        c = out_dir / f"{view}.png"
        _square(r_im, (255, 255, 255)).save(r)
        _square(c_im, (0, 0, 0, 0)).save(c)
        out[view] = {"raw": r, "cutout": c, "white": white_composite(c, out_dir / f"{view}_white.png")}
    return out


# --- the pose-ready picture (docs/HANDS-PLAN.md, "Pose ready results") --------------------------------------------------

# One edit of the front picture before any angle is drawn, so every view and the 3D build agree about the pose and the
# hands. The concept version itself is never touched. Unlike the 3D step's hand_edit, a held object is removed on
# purpose. The wording is buildpose's (a wide A pose, feet apart, hands open; sentences for bare or gloved hands and a
# black-and-white picture when the person's picture shows them). The guard (buildpose.guard) compares the redraw with
# the person's picture; a refused redraw is tried once more with a new seed, and when that is refused too the views are
# drawn from the person's own picture (files pose_refused_picture, pose_refused_cutout; the pose_guard check offers to
# keep it anyway: param pose_keep_refused = the version holding it). UNTESTED ON A CARD: the new wording and the guard.
POSE_READY = buildpose.POSE_READY
POSE_MOUTH = " Give the face a relaxed, closed mouth with the lips together; keep the same face, eyes, nose and features."
POSE_KEYS = ("pose_ready_picture", "pose_ready_cutout")
REFUSED_KEYS = ("pose_refused_picture", "pose_refused_cutout")
POSE_GUARD_RETRIES = 2   # redraws after the first: one in three clears the feet limit, so three tries clear about 70 percent (two, 56)


def pose_ready_on(params: dict[str, Any], category: str | None) -> bool:
    """Whether the pose-ready edit applies: the param is on and the asset is a humanoid."""
    return bool(params.get("pose_ready")) and category == "humanoid"


def pose_ready_prompt(neutral_mouth: bool = False, measure: dict[str, Any] | None = None) -> str:
    return buildpose.pose_prompt(measure, POSE_MOUTH if neutral_mouth else "")


def _pose_parent_files(sc: StageContext, neutral_mouth: bool) -> dict[str, Path] | None:
    """The parent turnaround's pose-ready files, when it made them with the same mouth setting (a redraw of one view,
    an upload or an adjust keeps the picture the other views were drawn from)."""
    parent = sc.parent
    if parent is None or parent.stage != "turnaround" or not redo.used(parent).get("pose_ready"):
        return None
    if bool(redo.used(parent).get("neutral_mouth")) != neutral_mouth:
        return None
    out = {k: library.version_file(parent, k, sc.settings) for k in POSE_KEYS}
    return {k: Path(p) for k, p in out.items() if p is not None and Path(p).is_file()} if all(out.values()) else None


def _refused_files(sc: StageContext, vid: Any) -> dict[str, Path] | None:
    """The refused pose redraw of step 2 version `vid` of this asset (for "Use the redraw anyway"), or None."""
    db = getattr(sc, "db", None)
    if db is None or not isinstance(vid, str):
        return None
    v = db.get(Version, vid)
    if v is None or v.stage != "turnaround" or v.asset_id != getattr(sc.asset, "id", None):
        return None
    out = {k: library.version_file(v, k, sc.settings) for k in REFUSED_KEYS}
    return {k: Path(p) for k, p in out.items() if p is not None and Path(p).is_file()} if all(out.values()) else None


def _person_cutout(sc: StageContext) -> Path | None:
    """The person's own step 1 cut-out the redraw is measured and guarded against, or None."""
    find = getattr(sc, "lineage_file", None)
    p = find("cutout", ("concept",)) if find is not None else None
    return Path(p) if p is not None and Path(p).is_file() else None


def _guard_check(sc: StageContext, g: dict[str, Any], retried: bool, kept_anyway: bool = False, tries_note: str = "") -> None:
    """The pose_guard check on this version (warn): passed when the redraw kept the character. tries_note: a sentence for the
    card when more than one try was drawn (how many, which was kept, why)."""
    ok = bool(g.get("ok")) and not kept_anyway
    words = buildpose.guard_words(g, kept_anyway=kept_anyway, retried=retried)
    vars_ = {"words": f"{words} {tries_note}".strip() if tries_note else words, "reasons": g.get("reasons") or [],
             "not_compared": g.get("not_compared") or [], "kept_anyway": kept_anyway,
             **({"version": sc.version.id} if not ok and not kept_anyway else {})}
    set_step_checks(sc, [quality.check("pose_guard", ok, "kept" if g.get("ok") else "changed", "kept", vars=vars_)])


def mesh_stage() -> Any:
    from . import mesh  # the mesh step's picture-edit helpers (it does not import this module at load time)

    return mesh


async def _pose_edit(sc: StageContext, white: Path, prompt: str, seed: int, n: int, w: int, h: int,
                     loras: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """One pose redraw on the first picture card that works: {picture, cutout, card, entry}. `loras`: the person's own
    LoRAs for the pose redraw (pose_addons), checked by the caller before this runs."""
    cards = mesh_stage()._picture_cards(sc)
    if not cards:
        raise RuntimeError("no graphics card can edit the picture")
    name = "pose_ready_picture" if n == 0 else f"pose_ready_picture_{n + 1}"
    cut_name = "pose_ready_cutout" if n == 0 else f"pose_ready_cutout_{n + 1}"
    last: Exception | None = None
    for card in cards:
        try:
            src_name = await sc.stage_input(white, f"vgac_{sc.version.id[:8]}_pose_src.png", card)
            entry = await sc.comfy(edit_graph(src_name, prompt, seed, sc.prefix("pose"), w, h, loras=loras), instance=card, poll=1.0,
                                   message="Posing the character for 3D" + (", second try" if n else ""), base=0.0, span=0.04)
            edited = await sc.download_image(entry, "save", sc.dir / f"{name}.png", card)
            cut = await sc.cutout(Path(edited), cut_name, instance=card, base=0.04, span=0.01)
            break
        except Exception as e:  # noqa: BLE001  (try the next card; a cancelled job stops at once)
            if type(e).__name__ == "JobCancelled":
                raise
            last = e
    else:
        raise RuntimeError(f"the picture could not be posed: {last}")
    stats = cut.get("stats") or {}
    if stats.get("empty") or float(stats.get("coverage") or 0) < 0.02:
        raise RuntimeError("the posed picture came out without the character; run it again")
    return {"picture": Path(edited), "cutout": Path(cut["cutout"]), "card": card, "entry": entry}


def _feet_gap(cutout: Path) -> float | None:
    """The gap between the feet over the height in a redraw's cut-out (buildpose.measure), None when it cannot be read."""
    try:
        return float(buildpose.measure(cutout)["legs"]["gap"])
    except Exception:  # noqa: BLE001  (an unread gap only means no reason to try again for it)
        return None


def _arm_angle(cutout: Path) -> float | None:
    """The larger upper-arm angle of a redraw's cut-out (buildpose.redraw_arm_angle), None when it cannot be read."""
    try:
        return buildpose.redraw_arm_angle(buildpose.measure(cutout))
    except Exception:  # noqa: BLE001  (an unread arm only means no reason to try again for it)
        return None


def _pose_choice_changed(sc: StageContext, params: dict[str, Any]) -> bool:
    """True when the pose LoRA choice differs from the one the parent's pose picture was drawn with (a kept picture
    must not be reported as drawn with a LoRA it did not use)."""
    chosen = {a["id"]: a["strength"] if a["strength"] != "custom" else a["value"]
              for a in reference.resolve_addons(reference.EDIT_MODEL, "edit", None, None, params.get("pose_addons") or None)["applied"]}
    parent_params = (sc.parent.params if sc.parent is not None else None) or {}
    return chosen != (parent_params.get("pose_addons_applied") or {})


async def _pose_ready_picture(sc: StageContext, params: dict[str, Any], src: Path) -> Path | None:
    """The concept picture edited once into a wide A pose (files pose_ready_picture, pose_ready_cutout), guarded
    against changing the character; None when the param is off, the asset is not a humanoid, or the guard refused the
    redraw twice (the views are then drawn from the person's picture). Reuses the parent's edit or this version's own
    (Resume)."""
    if not pose_ready_on(params, _category(sc)):
        return None
    mouth = bool(params.get("neutral_mouth"))
    own = {k: sc.file(k) for k in POSE_KEYS}
    if all(own.values()):
        return Path(own["pose_ready_picture"])
    if all(sc.file(k) for k in REFUSED_KEYS):
        return None  # Resume after a refusal: the views are drawn from the person's picture, as before
    kept = _pose_parent_files(sc, mouth)
    if kept and not _pose_choice_changed(sc, params):
        for k, p in kept.items():
            sc.register(k, sc.copy_in(p, p.name))
        # The kept picture was drawn with the parent's pose LoRAs: this version carries that record on, so the next
        # version compares against it (and inherit() drops it only from the parent's own run).
        sc.set_params(pose_ready=True, neutral_mouth=mouth,
                      pose_addons_applied=dict((sc.parent.params or {}).get("pose_addons_applied") or {}))
        return Path(sc.file("pose_ready_picture"))
    refused = _refused_files(sc, params.get("pose_keep_refused")) if params.get("pose_keep_refused") else None
    if refused:
        for old, new in zip(REFUSED_KEYS, POSE_KEYS):
            sc.register(new, sc.copy_in(refused[old], f"{new}.png"))
        source_v = sc.db.get(Version, params["pose_keep_refused"])
        sc.set_params(pose_ready=True, neutral_mouth=mouth,
                      pose_addons_applied=dict((source_v.params or {}).get("pose_addons_applied") or {}))
        prior = (source_v.metrics or {}).get("pose_guard") or {}
        g = {"ok": False, "reasons": prior.get("reasons") or ["it changed the character"], "not_compared": prior.get("not_compared") or []}
        sc.set_metrics(pose_guard={**prior, "kept_anyway": True, "from_version": params["pose_keep_refused"]})
        _guard_check(sc, g, retried=int(prior.get("tries") or 0) > 1, kept_anyway=True)
        return Path(sc.file("pose_ready_picture"))
    from ..imaging import image_size

    person = _person_cutout(sc)
    measure = await asyncio.to_thread(buildpose.measure, person) if person is not None else None
    white = await asyncio.to_thread(white_composite, src, sc.dir / "pose_source.png")
    w, h = mesh_stage().edit_size(*image_size(white))
    sc.use_model("qwen_edit")
    sc.use_model("qwen_lightning_lora")
    prompt = pose_ready_prompt(mouth, measure)
    # The person's LoRAs for the pose redraw only (pose_addons), checked on every card the redraw may use before the first try.
    pose_loras = await edit_loras(sc, "pose_addons", params, card=_drawing_card(sc))
    tries: list[dict[str, Any]] = []
    for n in range(1 + POSE_GUARD_RETRIES):
        seed = random_seed()
        made = await _pose_edit(sc, white, prompt, seed, n, w, h, loras=pose_loras)
        if person is not None:
            g = await asyncio.to_thread(buildpose.guard, person, made["cutout"])
        else:
            g = {"ok": True, "reasons": [], "not_compared": ["the whole redraw (your picture's cut-out was not found)"], "measures": {}}
        gap = await asyncio.to_thread(_feet_gap, made["cutout"])
        arm = await asyncio.to_thread(_arm_angle, made["cutout"])
        tries.append({**made, "seed": seed, "guard": g, "gap": gap, "arm": arm})
        # Another try while the character was not kept, or was kept with the arms raised nearly to a T-pose or the feet so close
        # that the 3D model may join the thighs;
        # the try kept at the end is the best of them, not just the last.
        pick = buildpose.choose_try([{"guard_ok": t["guard"]["ok"], "gap": t["gap"], "arm": t["arm"]} for t in tries],
                                    POSE_GUARD_RETRIES - n)
        if not pick["another"]:
            break
    kept = tries[pick["keep"]] if pick["keep"] is not None else tries[-1]
    note = (f"The pose was redrawn {len(tries)} times; try {tries.index(kept) + 1} was kept: {pick['why']}." if len(tries) > 1 else "")
    sc.set_metrics(pose_guard={"tries": len(tries), "ok": kept["guard"]["ok"], "reasons": kept["guard"]["reasons"],
                               "not_compared": kept["guard"]["not_compared"], "seeds": [t["seed"] for t in tries],
                               "measures": [t["guard"].get("measures") for t in tries], "gaps": [t["gap"] for t in tries],
                               "arms": [t["arm"] for t in tries],
                               "kept_try": tries.index(kept) + 1, "why": pick["why"]})
    if not kept["guard"]["ok"]:
        sc.register("pose_refused_picture", kept["picture"])
        sc.register("pose_refused_cutout", kept["cutout"])
        sc.set_params(pose_ready=True, neutral_mouth=mouth, pose_refused=True)
        _guard_check(sc, kept["guard"], retried=len(tries) > 1, tries_note=note)
        sc.publish()
        return None
    sc.register("pose_ready_picture", kept["picture"])
    sc.register("pose_ready_cutout", kept["cutout"])
    sc.set_params(pose_ready=True, neutral_mouth=mouth, pose_seed=kept["seed"])
    sc.set_metrics(pose_ready={"seed": kept["seed"], "card": kept["card"], "size": [w, h], "neutral_mouth": mouth,
                               "prompt": prompt, "elapsed_seconds": kept["entry"].get("elapsed_seconds")})
    _guard_check(sc, kept["guard"], retried=len(tries) > 1, tries_note=note)
    sc.publish()  # the redraw exists about 40 seconds in; show it now, not when the whole step ends (UI-18)
    return Path(sc.file("pose_ready_picture"))


def _pose_for_3d(sc: StageContext, source: Version | None, posed: Path | None) -> None:
    """After a pose redraw, the pose_for_3d check on this version, measured on the redraw the views are drawn from;
    humanoids only. Without a redraw the step 1 version already carries it for the person's picture, so step 2 adds
    nothing. Never fails the step."""
    if _category(sc) != "humanoid" or posed is None:
        return
    cut = sc.file("pose_ready_cutout")
    if cut is None or not Path(cut).is_file():
        return
    held = getattr(sc.asset, "held_item", None) or {}
    try:
        m = buildpose.measure(cut)
        set_step_checks(sc, [buildpose.pose_check(m, (held.get("label") or "item") if held else None,
                                                  after_redraw=posed is not None)])
    except Exception as e:  # noqa: BLE001  (a readiness extra never breaks the step)
        sc.set_metrics(pose_for_3d_error=str(e)[:200])


async def _concept_cutout(sc: StageContext, source: Version | None, src: Path) -> Path:
    """The concept's own cut-out (the pose-ready one when this version made it), or a fresh one of its picture."""
    posed = sc.file("pose_ready_cutout")
    if posed is not None and Path(posed).is_file():
        return Path(posed)
    p = library.version_file(source, "cutout", sc.settings) if source is not None else None
    if p is not None:
        return Path(p)
    res = await sc.cutout(src, "concept_cut", base=0.02, span=0.03)
    return Path(res["cutout"])


async def _draw_sheet(sc: StageContext, source: Version | None, src: Path, seed: int,
                      loras: list[dict[str, Any]] | None = None) -> dict[str, dict[str, Path]] | None:
    """One sheet job and its split; None (and metrics.sheet says why) when it does not split into five figures."""
    cut = await _concept_cutout(sc, source, src)
    inp = await asyncio.to_thread(sheet_input, cut, sc.dir / "sheet_input.png")
    name = await sc.stage_input(inp, f"vgac_{sc.version.id[:8]}_sheet_input.png")
    sc.progress(0.05, "drawing every side in one picture")
    entry = await sc.comfy(sheet_graph(name, seed, sc.prefix(f"sheet_{seed}"), strength=METHOD_STRENGTH, loras=loras),
                           message="every side in one picture", base=0.05, span=0.5)
    raw = await sc.download_image(entry, "save", sc.dir / "sheet_raw.png")
    res = await sc.cutout(raw, "sheet", base=0.55, span=0.05)
    sc.register("sheet", raw)
    widen = await asyncio.to_thread(sheet_widen, cut, Path(res["cutout"]))
    views = await asyncio.to_thread(split_sheet, Path(raw), Path(res["cutout"]), sc.dir, widen["factor"])
    figs = len(await asyncio.to_thread(sheet_figures, Path(res["cutout"])))
    sc.set_metrics(sheet={"seed": seed, "figures": figs, "split": views is not None, "widen": widen})
    return views


async def _camera_source(sc: StageContext, source: Version | None, src: Path) -> dict[str, Path]:
    """The shadow-free turn's input and front view: the concept's cut-out on white (the concept is the front)."""
    cut = await _concept_cutout(sc, source, src)
    c = sc.copy_in(cut, "front.png")
    w = await asyncio.to_thread(white_composite, c, sc.dir / "front_white.png")
    raw = sc.copy_in(w, "front_raw.png")
    return {"raw": raw, "cutout": c, "white": w}


async def _camera_view(sc: StageContext, src_name: str, view: str, seed: int, extra: str, base: float, span: float,
                       loras: list[dict[str, Any]] | None = None) -> dict[str, Path]:
    graph = camera_graph(src_name, view, seed, sc.prefix(f"{view}_{seed}"), strength=METHOD_STRENGTH, extra=extra, loras=loras)
    entry = await sc.comfy(graph, message=f"view {view}", base=base, span=span * 0.7)
    raw = await sc.download_image(entry, "save", sc.dir / f"{view}_raw.png")
    res = await sc.cutout(raw, view, base=base + span * 0.7, span=span * 0.3)
    return {"raw": raw, "cutout": res["cutout"], "white": res["white"], "stats": res.get("stats")}


def supplied_files(sc: StageContext, views: list[str] | None = None) -> dict[str, Path]:
    """The person's own pictures on this version (files supplied_<view>, written by the API)."""
    out: dict[str, Path] = {}
    for v in views or list(reference.TURNAROUND_VIEWS):
        p = sc.file(f"supplied_{v}")
        if p is not None:
            out[v] = p
    return out


def _carry_supplied(sc: StageContext, parent: Version | None) -> dict[str, Path]:
    """The person's own pictures on the parent, copied into this version (files supplied_<view>) and returned for the
    draw, so an adjust keeps them as they are instead of redrawing them from the concept."""
    out: dict[str, Path] = {}
    if parent is None:
        return out
    for v in reference.TURNAROUND_VIEWS:
        p = library.version_file(parent, f"supplied_{v}", sc.settings)
        if p is not None:
            sc.register(f"supplied_{v}", sc.copy_in(p, p.name))
            out[v] = p
    return out


# Two cards (docs/AFTER-TEST-CHANGES.md A3, A5, D2 items 17 and 19). When the job's queue lends a second card that is
# free (jobs.JobQueue.lend: on, allowed to draw pictures, idle, nothing waiting, engine running, memory for the
# drawing model), the views are drawn in this order: the front (the second card is asked for after it); then the left side (quarter, then left) on the job's
# own card and the right side (quarter2, then right) on the lent card at the same time; then the back, on the job's
# card once both sides are done, after the lent card is handed back. Each view keeps its seed (the base seed plus its
# place in the usual order), prompt and settings, so the same seeds give the same pictures as one after another (on
# the same kind of card). A redraw stays on its side's card. The pair checks run on the right side's view once its
# left partner is finished, as one after another runs them on the later view of each pair. When the lent card's
# engine stops answering, or the person turns it off, the rest of the right side is drawn on the job's card after the
# left side; when the job is stopped the lent card is interrupted and handed back. No second card free: one after
# another on one card, in the usual order, exactly as before. The sheet and the shadow-free turn always run one after
# another: the sheet draws every side in one picture, and the shadow-free turn is for rigid props, whose four views
# are drawn by another model add-on that was never tried on the second card.
LEFT_SIDE = ("quarter", "left")
RIGHT_SIDE = (SECOND_QUARTER, "right")


def _home_card(sc: StageContext) -> str | None:
    """The card the step's job runs on (None in tests without a job)."""
    return getattr(getattr(sc, "ctx", None), "instance", None)


def _gpu(sc: StageContext, card: str | None) -> str:
    """The card's plain name ("RTX 3080") for messages."""
    settings = getattr(sc, "settings", None)
    if card and settings is not None and card in getattr(settings, "instances", {}):
        from ..jobs import gpu_name
        return gpu_name(card, settings)
    return f"graphics card {card}" if card else "graphics card"


async def _borrow_for_sides(sc: StageContext, method: str, left: list[str], right: list[str]) -> tuple[Any, str]:
    """(the lent card's Lease, "") when the two sides can be drawn at once on two cards, else (None, why not)."""
    if not left or not right:
        return None, "only one side of the figure is drawn in this step"
    if method == "sheet":
        return None, "the turnaround sheet draws every side in one picture"
    if method != "standard":
        return None, "the shadow-free turn draws its views one after another"
    borrow = getattr(getattr(sc, "ctx", None), "borrow", None)
    if borrow is None:
        return None, "this step cannot ask for a second card"
    import inspect

    kw = {"step": "turnaround side"} if "step" in inspect.signature(borrow).parameters else {}
    return await borrow(**kw)


async def _both_sides(sc: StageContext, lease: Any, left: list[str], right: list[str], do_view) -> str | None:
    """Draw the left side on the job's card and the right side on the lent card at the same time, and hand the lent
    card back. Returns a plain note when the right side had to be finished on the job's card, else None. A failure on
    either side stops the other and is raised; stopping the job stops both (the caller withdraws the job's prompts on the lent card)."""
    from ..jobs import is_engine_lost

    notes: list[str] = []

    async def left_side() -> None:
        for v in left:
            await do_view(v, None, "skip")

    left_task = asyncio.create_task(left_side())

    async def right_side() -> None:
        for v in right:
            if not lease.ended and not lease.revoked:
                try:
                    await do_view(v, lease.instance, "wait")
                    continue
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    if not (lease.revoked or is_engine_lost(e)):
                        raise
                    why = lease.revoked_reason or f"the graphics engine on {lease.gpu} stopped answering"
                    notes.append(f"{why}, so the right side was finished on the {_gpu(sc, _home_card(sc))}")
                    await lease.end()
            elif not lease.ended:
                notes.append(f"{lease.revoked_reason}, so the right side was finished on the {_gpu(sc, _home_card(sc))}")
                await lease.end()
            # The job's card is free once the left side is done (waiting does not stop the left side).
            await asyncio.wait({left_task})
            if left_task.cancelled() or left_task.exception() is not None:
                return   # the left side failed: that failure is the one reported
            await do_view(v, None, "wait")

    right_task = asyncio.create_task(right_side())
    tasks = {left_task, right_task}
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        failed = [t for t in (left_task, right_task) if t.done() and not t.cancelled() and t.exception() is not None]
        if failed:
            raise failed[0].exception()  # type: ignore[misc]
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.wait(tasks)
        for t in tasks:
            if not t.cancelled():
                t.exception()  # retrieved, so a second failure is not reported as never retrieved
    await lease.end()
    return "; ".join(notes) or None


async def _supplied_view(sc: StageContext, view: str, path: Path, base: float, span: float,
                         instance: str | None = None) -> dict[str, Any]:
    """A view the person supplied: kept as it is (copied as the view picture) and cut out like a drawn one."""
    raw = sc.copy_in(path, f"{view}_raw.png")
    res = await sc.cutout(raw, view, base=base, span=span, **({"instance": instance} if instance else {}))
    return {"raw": raw, "cutout": res["cutout"], "white": res["white"], "stats": res.get("stats")}


def stale_kept_views(keep: dict[str, dict[str, Any]] | None, chosen: list[str]) -> list[str]:
    """Kept views that were drawn with other personal LoRAs than the step now uses (a changed view choice): they are
    redrawn, never reported as drawn with the new choice. A supplied picture is the person's own and is never redrawn.
    A view from before the record existed counts as drawn with none."""
    want = sorted(chosen)
    return [v for v, info in (keep or {}).items() if not info.get("supplied") and sorted(info.get("loras") or []) != want]


async def _run_views(sc: StageContext, views: list[str], params: dict[str, Any], source: Version | None,
                     keep: dict[str, dict[str, Any]] | None = None, extra: str = "",
                     supplied: dict[str, Path] | None = None, method: str | None = None,
                     edit_views: dict[str, Path] | None = None) -> None:
    """Generate and check `views` from the concept image of `source`. Views in `supplied` are the person's own
    pictures: cut out and checked like the rest, never redrawn; one that fails a check warns and is kept. `method`
    (default: the params' turn_method) says how the views are turned (TURN_METHODS). `edit_views` {view: picture}: a
    view changed by editing that picture with the typed words (`extra`), without the turn LoRA, instead of being
    drawn again from the concept (see EDIT_THE_VIEW)."""
    supplied = dict(supplied or {})
    chosen_method = turn_method(_category(sc), params)
    method = method or chosen_method
    src = _source_image(sc, source)
    # The person's LoRAs for the side views (view_addons): checked on every card before the first job of this run. A
    # kept view keeps the record of the LoRAs it was drawn with; every view drawn here records the ones it was drawn with.
    view_loras = await edit_loras(sc, "view_addons", params, card=_drawing_card(sc))
    stale = stale_kept_views(keep, [a["id"] for a in view_loras])
    if stale:
        keep = {v: info for v, info in (keep or {}).items() if v not in stale}
        views = [*views, *[v for v in stale if v not in views]]  # redrawn with the choice now in force
    posed = await steptime.run(sc, "pose_ready", _pose_ready_picture(sc, params, src))
    if posed is not None:
        src = posed  # every drawn view starts from the pose-ready picture; the concept stays as it is
    await asyncio.to_thread(_pose_for_3d, sc, source, posed)
    src_name = await sc.stage_input(src, f"vgac_{sc.version.id[:8]}_concept.png")
    rec = stage_recipe(sc)
    # The camera-angle helper's strength: the version's, else the recipe's (the add-on's normal step, 0.9, unless the
    # look sets its own). The recipe's prompt words go after the view words, before any refine instruction.
    chosen = params.get("lora_strength")
    lora_strength = float(chosen) if chosen is not None else float(rec["turnaround"]["lora_strength"])
    suffix = rec["turnaround"].get("prompt_suffix") or ""
    typed = extra or ""   # the person's own words: the mirror route checks only these for a side (mirror_this_view)
    instruction = redraw_words(sc, extra or "")  # a described change, with the project rules; the camera turn gets it without the look's words
    extra = " ".join(p for p in (suffix, extra) if p and p.strip())
    auto_reroll = bool(params.get("auto_reroll", True))
    base_seed = params.get("seed")
    sc.use_model("qwen_edit")
    sc.use_model("qwen_lightning_lora")

    results: dict[str, dict[str, Any]] = dict(keep or {})
    order = ["front"] + [v for v in views if v != "front"] if "front" in views or "front" in results else list(views)
    todo = [v for v in order if v in views]
    n = max(1, len(todo))
    hist_cache: dict[str, Any] = {}
    drawn = [v for v in todo if v not in supplied]
    used: set[str] = set()

    # The sheet draws every view it can in one job before the loop; the shadow-free turn starts from the concept on
    # white, which is also its front view. The recipe's prompt words are for the standard method's view prompts.
    sheet: dict[str, dict[str, Path]] | None = None
    cam: dict[str, Any] | None = None
    if method == "sheet" and any(method_draws("sheet", v) for v in drawn):
        sheet_seed = int(base_seed) if base_seed else random_seed()
        sc.use_model("qwen_sheet_lora")
        used.add("sheet")
        sheet = await steptime.run(sc, "draw_sheet", _draw_sheet(sc, source, src, sheet_seed, loras=view_loras))
    elif method == "shadow_free" and any(method_draws("shadow_free", v) for v in drawn):
        sc.use_model("qwen_camera_lora")
        used.add("shadow_free")
        front = await _camera_source(sc, source, src)
        cam = {"front": front, "name": await sc.stage_input(front["white"], f"vgac_{sc.version.id[:8]}_concept_white.png")}
    # The sheet's figures fill the rest of the bar quickly; the per-view jobs share it otherwise.
    lo, width = (0.6, 0.35) if sheet else (0.05, 0.9)

    # The picture's cut-out the front and back views' arm and leg reach is held to (pose_held); humanoids only.
    pose_ref: Path | None = None
    if _category(sc) == "humanoid" and any(v in POSE_CHECKED for v in todo):
        posed_cut = sc.file("pose_ready_cutout")
        stored = Path(posed_cut) if posed_cut is not None and Path(posed_cut).is_file() else (
            library.version_file(source, "cutout", sc.settings) if source is not None else None)
        pose_ref = Path(stored) if stored is not None and Path(stored).is_file() else None   # no cut-out yet: no check, no new job

    # The cards (see LEFT_SIDE): the job's own card draws everything, unless a second card is lent for the right side.
    home = _home_card(sc)
    src_names: dict[str | None, str] = {None: src_name}

    back_refs = back_references_on(sc, params, method)
    hair_words = back_hair_words_on(sc, params, method)
    with_words: set[str] = set()
    side_pictures: dict[str | None, list[str]] = {}
    with_refs: set[str] = set()

    async def side_references(card: str | None) -> list[str]:
        """The two finished side views, staged on the card that draws the back (none when either is missing)."""
        if card not in side_pictures:
            names: list[str] = []
            for side in ("left", "right"):
                p = sc.file(f"{side}_white")
                if p is None or not Path(p).is_file():
                    names = []
                    break
                tag = f"_{card}" if card else ""
                names.append(await sc.stage_input(Path(p), f"vgac_{sc.version.id[:8]}_back_ref_{side}{tag}.png", instance=card))
            side_pictures[card] = names
        return side_pictures[card]

    async def draw(view: str, seed: int, attempts: int, at: float, card: str | None = None, words: bool = False) -> tuple[dict[str, Any], str]:
        if sheet is not None and attempts == 0 and view in sheet:
            return dict(sheet[view]), "sheet"
        if cam is not None and method_draws("shadow_free", view):
            if view == "front":
                return dict(cam["front"]), "shadow_free"
            return await _camera_view(sc, cam["name"], view, seed, instruction, at, width / n, loras=view_loras), "shadow_free"
        if edit_views and view in edit_views:
            on = {"instance": card} if card else {}
            edit_name = await sc.stage_input(edit_views[view], f"vgac_{sc.version.id[:8]}_{view}_edit_src.png", **on)
            entry = await sc.comfy(edit_graph(edit_name, instruction, seed, sc.prefix(f"{view}_{seed}")), message=f"view {view} (edited)",
                                   base=at, span=width / n * 0.7, **on)
            raw = await sc.download_image(entry, "save", sc.dir / f"{view}_raw.png", **on)
            res = await sc.cutout(raw, view, base=at + width / n * 0.7, span=width / n * 0.3, **on)
            return {"raw": raw, "cutout": res["cutout"], "white": res["white"], "stats": res.get("stats")}, "edit"
        sc.use_model("qwen_angles_lora")
        used.add("standard")
        refs = await side_references(card) if view == "back" and back_refs else []
        if refs:
            with_refs.add(view)
            extra_v = " ".join(p for p in (extra, BACK_SIDES_SENTENCE) if p)
        else:
            with_refs.discard(view)
            extra_v = extra
        if view == "back" and hair_words and words:
            with_words.add(view)
            extra_v = " ".join(p for p in (extra_v, BACK_HAIR_SENTENCE) if p)
        else:
            with_words.discard(view)
        if card is None:
            return await _generate_view(sc, src_name, view, seed, lora_strength, extra_v, at, width / n, loras=view_loras, src_path=src, typed=typed,
                                        **({"references": refs} if refs else {})), "standard"
        if card not in src_names:
            # Its own copy of the start picture, so the job's card never reads a file while it is being copied.
            src_names[card] = await sc.stage_input(src, f"vgac_{sc.version.id[:8]}_concept_{card}.png", instance=card)
        return await _generate_view(sc, src_names[card], view, seed, lora_strength, extra_v, at, width / n,
                                    instance=card, loras=view_loras, src_path=src, typed=typed, **({"references": refs} if refs else {})), "standard"

    finished = [0]   # views done, for the progress bar when two cards draw at once
    # The back's hair check needs the front, left and right cut-outs. When the back finishes before they do (one card
    # draws it before the right view) the check waits in hair_open and settle_hair runs it as soon as the last one is in.
    hair_open = [False]
    check_args: dict[str, tuple] = {}
    back_card: dict[str, str | None] = {}
    parallel = [False]
    index = {v: i for i, v in enumerate(todo)}
    view_done: dict[str, asyncio.Event] = {v: asyncio.Event() for v in todo}

    async def do_view(view: str, card: str | None = None, partner: str = "check", attempts0: int = 0) -> None:
        """Draw (or cut out) one view, check it and redraw it on the same card until it passes or runs out of
        redraws. card: a lent card (None: the job's own). partner: "check" compares it with its partner view as today;
        "skip" leaves that to the partner (two cards: the left side's views are drawn while their partners are);
        "wait" waits until the partner is finished first (the right side's views). attempts0: a redraw of a view that
        already passed through here (the back, once its hair could be compared) carries on from that many redraws."""
        i = index[view]
        attempts = attempts0
        seed = int(base_seed) + i if base_seed and not attempts0 else random_seed()
        back_card[view] = card
        where = f" on the {_gpu(sc, card or home)}" if parallel[0] else ""
        while True:
            at = lo + width * (finished[0] if parallel[0] else i) / n
            drew = "supplied"
            if view in supplied:
                sc.progress(at, f"your {view} view{where}")
                files = await _supplied_view(sc, view, supplied[view], at, width / n, instance=card)
            else:
                sc.progress(at, f"view {view} attempt {attempts + 1}{where}")
                # The hair words only on a redraw of a back whose hair was found swept (see BACK_HAIR_WORDS).
                prev = results.get(view) or {}
                with steptime.part(sc, f"redraw_{view}" if attempts else f"draw_{view}"):   # WP-91: a card queue wait counts
                    files, drew = await draw(view, seed, attempts, at, card, words=bool(attempts and prev.get("hair_swept")))
            sc.register(view, files["raw"])
            sc.register(f"{view}_cutout", files["cutout"])
            sc.register(f"{view}_white", files["white"])
            hist_cache.pop(view, None)
            front_stats = results.get("front", {}).get("bbox") if view != "front" else None
            other = PARTNER.get(view)
            if partner == "wait" and other in view_done:
                await view_done[other].wait()
            # File lookups read the version row, so they stay on the event loop; the image work goes to a thread.
            other_cutout = sc.file(f"{other}_cutout") if other and partner != "skip" else None
            front_cutout = sc.file("front_cutout") if view != "front" else None
            want: dict[str, Path | None] = {view: sc.file(f"{view}_cutout")}
            if front_cutout and "front" not in hist_cache:
                want["front"] = front_cutout
            stats, pair, new_hists, pose = await asyncio.to_thread(_measure, files["cutout"], files.get("stats"), other_cutout, want,
                                                                    pose_ref if view in POSE_CHECKED else None)
            hist_cache.update(new_hists)
            as_drawn, mirror = pair if pair is not None else (None, None)
            hair = None
            if view == "back" and view not in supplied and _category(sc) == "humanoid" and not _bald_on(sc, params):
                others = [sc.file(f"{v}_cutout") for v in ("front", "left", "right")]
                hair_open[0] = not all(others)   # one card: the right view is not drawn yet; settle_hair measures it then
                if all(others):
                    hair, why = await asyncio.to_thread(hair_sides.compare_with_reason, files["cutout"], *others)
                    if hair is None:
                        hair = {"measured": False, "why": why}
            check_args[view] = (view, stats, front_stats, hist_cache["front"] if front_cutout else None, hist_cache[view], mirror,
                                as_drawn, pose)
            info = view_checks(*check_args[view], hair, symmetric=symmetric_on(sc))
            if view in with_refs and drew == "standard":
                info["references"] = ["left", "right"]
            if view in with_words and drew == "standard":
                info["hair_words"] = True
            info["seed"] = None if view in supplied or (drew == "shadow_free" and view == "front") else seed
            info["rerolls"] = attempts
            info["method"] = drew
            if drew == "standard" and files.get("mirror_drawn"):
                info["mirror_drawn"] = True
            # The person's own LoRAs this view was drawn with (none for a supplied picture or the shadow-free front,
            # which is the concept's cut-out), so a kept view reports what it really had.
            info["loras"] = [] if drew in ("supplied", "edit") or (drew == "shadow_free" and view == "front") else [a["id"] for a in view_loras]
            if card or home:
                info["card"] = card or home
            if view in supplied:
                info["supplied"] = True
            results[view] = info
            if other in results and mirror is not None and view in MIRROR_PAIRS and symmetric_on(sc):
                results[other]["mirror_iou"] = round(mirror, 4)
            if view in supplied or info["passed"] or not auto_reroll or attempts >= MAX_REROLLS:
                info["flagged"] = not info["passed"]
                break
            if not attempts and colour_redraw_skipped(_category(sc), info):
                info["flagged"] = True
                info["redraw_skipped"] = "colour"   # the version says why this failing view was drawn only once
                break
            attempts += 1
            seed = random_seed()
        if not attempts0:
            finished[0] += 1
        view_done[view].set()
        _publish_views(sc, results)
        if view != "back":
            await settle_hair(False)

    async def settle_hair(force: bool) -> None:
        """The back's hair check once the front, left and right cut-outs all exist (force: now, with what there is, so the
        back's card never lacks the entry: it then says why it was not measured). A failing back is redrawn as it would
        have been had the check been ready when it was drawn."""
        if not hair_open[0] or "back" not in results:
            return
        others = [sc.file(f"{v}_cutout") for v in ("front", "left", "right")]
        if not all(others) and not force:
            return
        hair_open[0] = False
        cut = sc.file("back_cutout")
        if all(others) and cut:
            hair, why = await asyncio.to_thread(hair_sides.compare_with_reason, cut, *others)
        else:
            hair, why = None, "pictures"
        info = results["back"]
        info.update(view_checks(*check_args["back"], hair if hair is not None else {"measured": False, "why": why},
                                symmetric=symmetric_on(sc)))
        if info["passed"] or not auto_reroll or info.get("rerolls", 0) >= MAX_REROLLS:
            info["flagged"] = not info["passed"]
            _publish_views(sc, results)
            return
        await do_view("back", back_card.get("back"), "check", info.get("rerolls", 0) + 1)

    async def settle_sides() -> None:
        """side_agree on each left and right view once the front and back cut-outs exist (a side can be drawn before the
        back). A failing side view is drawn again on its own card, up to MAX_REROLLS, as the back's hair check is."""
        if _category(sc) != "humanoid" or not side_agree_on(sc):
            return
        side_redrawn = False
        for view in SIDE_CHECKED:
            while view in results and view not in supplied:
                fr, bk, cut = sc.file("front_cutout"), sc.file("back_cutout"), sc.file(f"{view}_cutout")
                info = results[view]
                if not (fr and bk and cut):
                    # Not measured, never read as agreement: a missing picture is flagged, not redrawn.
                    res = quality.not_measured("side_agree", f"the {view} view", "its front, back or side picture is missing")
                    info["checks"] = [c for c in info.get("checks", []) if c.get("name") != "side_agree"] + [res]
                    info["passed"] = info["ok"] = False
                    info["flagged"] = True
                    _publish_views(sc, results)
                    break
                res = await asyncio.to_thread(side_agree.check, view, cut, fr, bk)
                checks = [c for c in info.get("checks", []) if c.get("name") != "side_agree"] + [res]
                info["checks"] = checks
                info["side_agree"] = {"height": res["value"], "feet": res["vars"]["feet"]}
                info["passed"] = info["ok"] = all(c["passed"] for c in checks)
                if info["passed"] or not auto_reroll or info.get("rerolls", 0) >= MAX_REROLLS:
                    info["flagged"] = not info["passed"]
                    _publish_views(sc, results)
                    break
                # A redraw runs on the job's own card: a side drawn on a lent card may already have been handed back.
                side_redrawn = True
                await do_view(view, None, "check", info.get("rerolls", 0) + 1)
        # A redrawn side changes the picture the back's hair was compared with: measure the hair again.
        if side_redrawn and "back" in results and "back" not in supplied and _category(sc) == "humanoid" and not _bald_on(sc, params):
            hair_open[0] = True
            await settle_hair(True)

    left = [v for v in LEFT_SIDE if v in todo]
    right = [v for v in RIGHT_SIDE if v in todo]
    lease: Any = None
    cards: dict[str, Any] = {"mode": "one after another", "why": "", "card": home}
    try:
        # The front is drawn on the job's card before a second card is asked for, so no loan sits idle meanwhile.
        for view in [v for v in todo if v == "front"]:
            await do_view(view)
        lease, why = await _borrow_for_sides(sc, method, left, right)
        cards["why"] = why
        if lease is None:
            # With the side views as references the back is drawn after them (its seed stays its place in the usual order).
            for view in ([v for v in todo if v != "back"] + ["back"] if back_refs and "back" in todo else todo):
                if view != "front":
                    await do_view(view)
        else:
            cards = {"mode": "two cards", "card": home, "second_card": lease.instance}
            parallel[0] = True
            sc.progress(lo + width * finished[0] / n, f"drawing the left side on the {_gpu(sc, home)} and the right side "
                                                      f"on the {lease.gpu} at the same time")
            fallback = await _both_sides(sc, lease, left, right, do_view)
            if fallback:
                cards["fallback"] = fallback
            for view in [v for v in todo if v != "front" and v not in left and v not in right]:
                await do_view(view)   # the back (and any other view) after both sides
        await settle_hair(True)
        await settle_sides()
    finally:
        if lease is not None and not lease.ended:
            await lease.end(interrupt=True)   # stopped or failed part-way: stop what is left on the lent card
        sc.set_metrics(cards=cards)
    sc.set_params(views=list(views), lora_strength=lora_strength, auto_reroll=auto_reroll, seed=base_seed,
                  **({"pose_ready": True} if posed is not None else {}),
                  **({"second_quarter": bool(params["second_quarter"])} if params.get("second_quarter") is not None else {}),
                  lora_strength_source="chosen" if chosen is not None else "recipe", turn_method=chosen_method,
                  supplied_views=sorted({*(params.get("supplied_views") or []), *supplied}))
    # The LoRAs behind every view this version holds, the ones copied from the parent included (a view from before
    # turn_method was drawn the standard way).
    behind = {r.get("method") or "standard" for r in results.values() if not r.get("supplied")} | used
    addons = [{"id": "qwen_lightning", "value": 1.0, "required": True}]
    for m in ("standard", "sheet", "shadow_free"):
        if m in behind:
            sc.use_model(METHOD_ADDON[m][1])
            addons.append({"id": METHOD_ADDON[m][0], "value": lora_strength if m == "standard" else METHOD_STRENGTH,
                           "required": m == "standard"})
    sc.set_metrics(recipe=reference.recipe_record(rec, "turnaround"), addons=addons, turn_method=chosen_method,
                   cutout_in_view_graph=cutout_in_graph(sc), zero_negative=zero_negative_on(sc),
                   **({"back_references": True} if any(r.get("references") for r in results.values()) else {}))
    _publish_views(sc, results)
    _note_second_quarter(sc, results)
    if BODY_MARKS:
        await steptime.run(sc, "body_marks", asyncio.to_thread(body_marks, sc, list(views)))


# Mark the body (bodymarks.py): after the views are in, the marks on the front and both side pictures, in marks.json (file
# "marks"), metrics.body_marks and the body_marks check. A version drawn from another (a redraw, your own picture for a view,
# an added view) carries the parent's marks: only the views drawn now are found again, and your moved marks on them are
# kept and marked as possibly out of date. Run again for the same step 1 picture, the marks you removed stay off.
# False: no marks (the step's tests that draw fake pictures).
BODY_MARKS = True


def body_marks(sc: StageContext, redrawn: list[str]) -> None:
    """The marks for this version: `redrawn` are the views drawn by this run; from a turnaround parent with marks, the
    other views' marks and every moved mark are carried (bodymarks.carry), else all are found afresh. Never fails the
    step: a fault is recorded in metrics."""
    if _category(sc) not in bodymarks.CATEGORIES:
        sc.set_metrics(body_marks={"skipped": "marks are made for characters with a human body only"})
        return
    files = {v: p for v in bodymarks.MARK_VIEWS if (p := sc.file(f"{v}_cutout")) is not None}
    if "front" not in files:
        sc.set_metrics(body_marks={"skipped": "there is no front view to mark"})
        return
    try:
        parent = sc.parent
        before = None
        if parent is not None and parent.stage == "turnaround":
            before = bodymarks.read(library.version_file(parent, "marks", sc.settings))
        doc = bodymarks.carry(before, files, redrawn, sc.version.id) if before else bodymarks.compute(files)
        if before is None and parent is not None and parent.stage != "turnaround":
            try:
                again = (sc.version.params or {}).get("again_of")
                old = sc.db.get(Version, again) if again else handwork.previous(sc.db, sc.asset.id, "turnaround")
                if old is not None and handwork._picture_of(sc.db, old) == parent.id:
                    bodymarks.keep_removed(doc, bodymarks.read(library.version_file(old, "marks", sc.settings)))
            except Exception:  # noqa: BLE001  (the earlier version could not be read: the new marks stand as found)
                pass
        sc.register("marks", bodymarks.write(doc, sc.dir / "marks.json"))
        sc.set_metrics(body_marks=bodymarks.summary(doc))
        set_step_checks(sc, [bodymarks.check(doc, bodymarks.stop_on(sc.version.params))])
    except Exception as e:  # noqa: BLE001  (the views are good without marks; the panel offers to find them again)
        sc.set_metrics(body_marks={"error": str(e)[:300]})


def _note_second_quarter(sc: StageContext, results: dict[str, dict[str, Any]]) -> None:
    """Once the step's views are all in: the second_quarter warning when the second three-quarter view is missing, and
    a parent's warning taken away when it is there now."""
    missing = second_quarter_check(_category(sc), redo.used(sc.version), results)
    if missing is not None:
        set_step_checks(sc, [missing])
    elif any(c.get("name") == "second_quarter" for c in ((sc.version.metrics or {}).get("checks") or [])):
        set_step_checks(sc, [], drop=("second_quarter",))


def _publish_views(sc: StageContext, results: dict[str, dict[str, Any]]) -> None:
    sc.set_metrics(views=results, views_total=len(results), views_passed=sum(1 for r in results.values() if r.get("passed")),
                   flagged_views=[v for v, r in results.items() if r.get("flagged")],
                   supplied_views=[v for v, r in results.items() if r.get("supplied")],
                   consistency_ok=not any(r.get("flagged") for r in results.values()))


def _drawing_card(sc: StageContext) -> str | None:
    """The card the turnaround pictures are drawn on (mesh._picture_cards: the concept card, else this job's own), so the
    LoRA check asks that card. None when no card can draw."""
    if getattr(sc, "settings", None) is None:  # a bare stage context (tests): the job's own card
        return None
    cards = mesh_stage()._picture_cards(sc)
    return cards[0] if cards else None

async def run(sc: StageContext, params: dict[str, Any]) -> None:
    if params.get("views"):
        views = with_second_quarter(list(params["views"]), _category(sc), params)
    elif getattr(sc.asset, "build_views", None) == "front_back":
        views = ["front", "back"]
    else:
        views = with_second_quarter(list(sc.category.get("views") or DEFAULT_VIEWS), _category(sc), params)
    supplied = supplied_files(sc)
    views += [v for v in supplied if v not in views]
    if params.get(handwork.VIEWS_LEFT_OUT):
        names = " and ".join(params[handwork.VIEWS_LEFT_OUT])
        sc.set_metrics(own_views_note=f"Your own {names} picture was not used: it was added for another step 1 picture. "
                                      "Add it again on this version if it still matches.")
    bald = _bald_on(sc, params)
    if bald:
        _start_bald(sc, params)
    await _run_views(sc, views, params, sc.parent, supplied=supplied)
    if bald:
        await steptime.run(sc, "bald", _run_bald(sc, sc.parent, params))


async def upload(sc: StageContext, params: dict[str, Any], view: str | None = None) -> None:
    """POST /api/versions/{vid}/views/{view}/upload: a new turnaround version with the person's own picture for one
    view (files supplied_<view>) and every other view copied forward from the parent turnaround."""
    parent = sc.parent
    if parent is None or parent.stage != "turnaround":
        raise ValueError("your own view needs a turnaround version to add it to")
    if not view:
        raise ValueError("which view the picture is for was not given")
    path = sc.file(f"supplied_{view}")
    if path is None:
        raise FileNotFoundError("your picture for this view is missing")
    keep: dict[str, dict[str, Any]] = {}
    for v, info in (parent.metrics.get("views") or {}).items():
        if v == view:
            continue
        for key in (v, f"{v}_cutout", f"{v}_white", f"supplied_{v}"):
            p = library.version_file(parent, key, sc.settings)
            if p is not None:
                sc.register(key, sc.copy_in(p, p.name))
        keep[v] = info
    views = list(redo.used(parent).get("views") or DEFAULT_VIEWS)
    if view not in views:
        views.append(view)
    merged = {**inherit(redo.for_run(sc, {}), params), "views": views, "supplied_of": parent.id,
              "supplied_views": sorted({*(parent.params.get("supplied_views") or []), view})}
    sc.set_params(**merged)
    sc.set_metrics(views=keep)
    _copy_bald(sc, parent)
    grand = concept_of(sc, parent)
    if grand is None:
        raise ValueError("turnaround parent has no concept parent")
    await _run_views(sc, [view], merged, grand, keep=keep, supplied={view: path})
    sc.set_params(views=views)


def turnaround_views(v: Any) -> list[str]:
    """Every view a turnaround version has: the ones its settings list plus any it holds a result for. (A redraw made
    before 2026-11-06 left only the redrawn view in the settings, so the results are read too.)"""
    listed = list(redo.used(v).get("views") or DEFAULT_VIEWS)
    extra = [x for x in ((v.metrics or {}).get("views") or {}) if x not in listed]
    if not extra:
        return listed
    known = list(reference.TURNAROUND_VIEWS)
    return sorted(listed + extra, key=lambda x: known.index(x) if x in known else len(known))


async def refine(sc: StageContext, instruction: str, view: str | None, mask_png: Path | None, params: dict[str, Any],
                 views: list[str] | None = None) -> None:
    """Redraw one view (`view`) or several together (`views`) in one new version; every other view is copied
    forward from the parent, so the new version is complete and can be redrawn from again."""
    parent = sc.parent
    if parent is None or parent.stage != "turnaround":
        raise ValueError("turnaround refine needs a turnaround parent version")
    targets = list(dict.fromkeys(views or ([view] if view else [])))
    if not targets:
        raise ValueError("no views were chosen to redraw")  # the API refuses this first; never a quiet fall back to the front
    if mask_png is not None and len(targets) != 1:
        raise ValueError("a marked area changes one view only")  # a mask drawn on one view does not fit the others
    all_views = turnaround_views(parent)
    for t in targets:
        if t not in all_views:
            raise ValueError(f"view {t!r} is not part of the parent turnaround")
    # Copy every other view forward so the new version is complete.
    keep: dict[str, dict[str, Any]] = {}
    for v, info in (parent.metrics.get("views") or {}).items():
        if v in targets:
            continue
        for key in (v, f"{v}_cutout", f"{v}_white", f"supplied_{v}"):
            p = library.version_file(parent, key, sc.settings)
            if p is not None:
                sc.register(key, sc.copy_in(p, p.name))
        keep[v] = info
    # A view the person supplied and now has redrawn is no longer their own picture.
    still_supplied = [v for v in (parent.params.get("supplied_views") or []) if v not in targets]
    merged = {**inherit(redo.for_run(sc, {}), params), "seed": params.get("seed"), "instruction": instruction, "refine_of": parent.id,
              "refined_view": targets[0], "refined_views": targets, "views": all_views, "supplied_views": still_supplied}
    sc.set_params(**merged)
    sc.set_metrics(views=keep)
    _copy_bald(sc, parent)
    # The concept source is the turnaround parent's parent.
    grand = concept_of(sc, parent)
    if grand is None:
        raise ValueError("turnaround parent has no concept parent")
    # The sheet draws all five sides at once, so a redraw of some of them uses the standard turn.
    method = "standard" if turn_method(_category(sc), merged) == "sheet" else None
    edit_views = await _edit_picture(sc, parent, targets, instruction)
    if edit_views:
        method = "standard"  # no sheet or shadow-free set-up for a view that is edited
    await _run_views(sc, targets, merged, grand, keep=keep, extra=instruction, method=method, edit_views=edit_views)
    # _run_views records the views it drew; the version holds all of them (as upload does).
    sc.set_params(views=all_views)
    if mask_png is not None:
        await _mask_view(sc, parent, targets[0], Path(mask_png))


# The cut-out of a marked view is made again from the blended picture; the cut-out runs near the end of the step.
MASK_CUTOUT_BASE = 0.9


async def _mask_view(sc: StageContext, parent: Version, view: str, mask_png: Path) -> None:
    """The redrawn view keeps the parent's picture outside the marked area and takes the new one inside it, along the
    soft edge of the mask (imaging.apply_mask, as the first picture's refine does). The view's cut-out and white copy
    are made again from the blended picture so the view's files agree."""
    drawn = sc.file(view)
    original = library.version_file(parent, view, sc.settings)
    if drawn is None or original is None:
        raise ValueError(f"the {view} view has no picture to mark")
    blended = apply_mask(original, drawn, mask_png, sc.dir / f"{view}_marked.png")
    sc.register(view, blended)
    res = await sc.cutout(Path(blended), view, base=MASK_CUTOUT_BASE, span=0.1)
    sc.register(f"{view}_cutout", res["cutout"])
    sc.register(f"{view}_white", res["white"])


# EDIT_THE_VIEW, non-humanoids only (WP-42 card trial, 2026-11-19, a building, "remove the people", five views): a typed change to ONE view is
# made by editing that view's own picture with the picture editor, without the turn LoRA. Redrawing it from the concept
# with the words added changed the design (a window lost on the back, the right side rebuilt) and a removal stayed weak;
# the edit kept the view as it was and took the people out of every view (docs/research, sheet in the WP-42 notes).
# Several views, a plain redraw (no words) and a person's own picture still go through the concept: a redraw must be
# able to change the view, and several views must stay alike. UNTESTED ON A CARD as code here: only the trial's
# equivalent (the first-picture edit of each stored view) ran on a card.
PLAIN_REDRAW_WORDS = "Redraw this view"


async def _edit_picture(sc: StageContext, parent: Version, targets: list[str], instruction: str) -> dict[str, Path] | None:
    """{view: the parent's picture of it} when this refine changes one view of a non-humanoid with typed words, else None."""
    words = (instruction or "").strip()
    if _category(sc) == "humanoid":
        return None  # the edit never ran on a person (pose_held, hair and bald copies): people still redraw from the concept
    if len(targets) != 1 or not words or words == PLAIN_REDRAW_WORDS or targets[0] in (parent.params.get("supplied_views") or []):
        return None
    p = library.version_file(parent, targets[0], sc.settings)
    return {targets[0]: Path(p)} if p is not None and Path(p).is_file() else None


def inherit(parent_params: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    """Parent params under the new ones, without a camera-angle strength the parent took from the recipe."""
    base = dict(parent_params or {})
    if base.pop("lora_strength_source", None) == "recipe" and "lora_strength" not in params:
        base.pop("lora_strength", None)
    if "bald_only" not in params:
        base.pop("bald_only", None)  # the marker belongs to the adjust that asked for it
    if "add_views" not in params:
        base.pop("add_views", None)  # likewise
    for key in ("view_addons_applied", "pose_addons_applied"):
        base.pop(key, None)  # the record of the parent's own run; this run writes its own (picture_loras.edit_loras)
    return {**base, **params}


async def _add_views(sc: StageContext, parent: Version | None, source: Version | None, params: dict[str, Any]) -> None:
    """The add_views adjust (the second_quarter check's fix): every view is copied forward from the parent turnaround and
    only the views asked for, that it lacks, are drawn. The bald pictures go forward unchanged."""
    if parent is None or parent.stage != "turnaround":
        raise ValueError("the missing view needs a turnaround version to add it to")
    wanted = [v for v in dict.fromkeys(params.get("add_views") or []) if v in reference.TURNAROUND_VIEWS]
    have = turnaround_views(parent)
    targets = [v for v in wanted if v not in (parent.metrics.get("views") or {})]
    keep: dict[str, dict[str, Any]] = {}
    for v, info in (parent.metrics.get("views") or {}).items():
        for key in (v, f"{v}_cutout", f"{v}_white", f"supplied_{v}"):
            p = library.version_file(parent, key, sc.settings)
            if p is not None:
                sc.register(key, sc.copy_in(p, p.name))
        keep[v] = info
    known = list(reference.TURNAROUND_VIEWS)
    all_views = sorted(dict.fromkeys(have + targets), key=lambda x: known.index(x) if x in known else len(known))
    merged = {**params, "views": all_views, "second_quarter": True if SECOND_QUARTER in targets else params.get("second_quarter")}
    if merged["second_quarter"] is None:
        merged.pop("second_quarter")
    merged.pop("add_views", None)  # the marker belongs to the adjust that asked for it
    # A kept view drawn with other personal LoRAs than the choice now in force is redrawn, not kept (stale_kept_views).
    stale = stale_kept_views(keep, chosen_ids(merged, "view_addons"))
    for v in stale:
        keep.pop(v, None)
    targets = [*targets, *[v for v in stale if v not in targets]]
    sc.set_params(**merged)
    sc.set_metrics(**{k: v for k, v in (parent.metrics or {}).items() if k not in ("checks", "checks_passed", "checks_failed", "gate_ok", "models", "cards")})
    _copy_bald(sc, parent)
    if not targets:
        _publish_views(sc, keep)
        _note_second_quarter(sc, keep)
        if BODY_MARKS:
            await asyncio.to_thread(body_marks, sc, [])
        return
    await _run_views(sc, targets, merged, source, keep=keep)
    sc.set_params(views=all_views)


async def adjust(sc: StageContext, params: dict[str, Any]) -> None:
    parent = sc.parent
    merged = inherit(redo.for_run(sc, {}), params)
    if not params.get("bald_only"):
        merged.pop("bald_only", None)  # the marker belongs to the adjust that asked for it
    for key in ("refined_view", "refined_views"):
        merged.pop(key, None)  # what the parent's change redrew is not what this settings change does
    views = list(merged.get("views") or DEFAULT_VIEWS)
    if params.get("second_quarter") is False and "views" not in params and SECOND_QUARTER in views:
        views = [v for v in views if v != SECOND_QUARTER]
    views = with_second_quarter(views, _category(sc), merged)
    if parent is not None and parent.stage == "turnaround":
        # The concept source is the turnaround parent's parent; this version's own parent stays the turnaround.
        source = concept_of(sc, parent)
    else:
        source = parent
    if merged.get("bald_only"):
        await _bald_only(sc, parent, source, merged)
        return
    if merged.get("add_views"):
        await _add_views(sc, parent, source, merged)
        return
    merged.pop("add_views", None)
    bald = _bald_on(sc, merged)
    if bald:
        _start_bald(sc, merged)
    await _run_views(sc, views, merged, source, supplied=_carry_supplied(sc, parent))
    if bald:
        await _run_bald(sc, source, merged)


# --- the bald pictures (hair from the library, docs/HAIR-LIBRARY-PLAN.md section 2) ----------------------------------

# The wig trial's bald edit, word for word (runtime/tmp/wigtrial/edit.py PROMPTS["bald"], clean on 5 of 5 characters).
# A sentence about keeping a beard is added only when the description has one: said to a beardless character, the word
# drew a beard on her (the live run of 11-06: both women came back as bald bearded men).
BALD_PROMPT = ("Make this character completely bald: remove all of the hair, including the fringe, any ponytail and any "
               "loose locks, and show a smooth, clean, hairless bald scalp with a natural rounded skull shape and both ears "
               "visible. Keep the face, eyes, expression, ears, skin tone, neck, outfit, pose, proportions, framing, art "
               "style, lighting and background exactly the same.")
BALD_BEARD_SENTENCE = " Keep the beard and moustache exactly as they are."
BEARD_WORDS = ("beard", "bearded", "moustache", "mustache", "moustached", "goatee", "stubble", "sideburns", "whiskers")


def has_facial_hair(description: str | None) -> bool:
    """The description names a beard, moustache or stubble (BEARD_WORDS)."""
    from .. import hairpic

    return hairpic.any_of(hairpic.norm(description), list(BEARD_WORDS))


def bald_prompt(description: str | None) -> str:
    """The bald edit's prompt: the trial's, plus the beard sentence only when the description names facial hair."""
    return BALD_PROMPT + (BALD_BEARD_SENTENCE if has_facial_hair(description) else "")
# quarter is the 3D input; the other three-quarter view, left and right are for the face pass. No back.
BALD_SIDE_VIEWS = ("quarter", "quarter2", "left", "right")
BALD_KEPT_MIN = 0.9  # bald_picture: share of the picture outside the hair that must stay unchanged
BALD_FACE_DELTA_MAX = 10.0  # over this the face changed (the measure's own units, from baldpic.kept_measure)
BALD_NO_HAIR_SHARE = 0.002  # a hair outline under this share of the picture: no hair was taken away
BALD_REDRAWS = 1  # one automatic redraw with bald_seed + 1 when the check fails; the better one is kept
BALD_FILE_KEYS = ("hair_outline_front", "hair_picture", "bald_sheet")
BALD_METRIC_KEYS = ("bald", "checks", "checks_passed", "checks_failed", "gate_ok")


def _bald_on(sc: StageContext, params: dict[str, Any]) -> bool:
    """Draw the bald pictures: the version says so (bald_views), else the asset's hair setting is the library."""
    if isinstance(params.get("bald_views"), bool):
        return params["bald_views"]
    return hairlib.wants_bald(getattr(sc, "asset", None))


def _start_bald(sc: StageContext, params: dict[str, Any]) -> int:
    """Pick the bald seed and write it at once (the picked_seed pattern), so a Stop and Resume draws the same picture."""
    seed = params.get("bald_seed")
    seed = int(seed) if seed not in (None, "") else random_seed()
    sc.set_params(bald_views=True, bald_seed=seed)
    return seed


def _copy_bald(sc: StageContext, parent: Version) -> None:
    """refine and upload: every bald picture and its record go forward unchanged (nothing when there are none)."""
    files = getattr(parent, "files", None) or {}
    keys = [k for k in files if k.startswith("bald_") or k in BALD_FILE_KEYS]
    if not keys:
        return
    for key in keys:
        p = library.version_file(parent, key, sc.settings)
        if p is not None:
            sc.register(key, sc.copy_in(p, p.name))
    sc.set_metrics(**{k: v for k, v in (parent.metrics or {}).items() if k in BALD_METRIC_KEYS})


async def _bald_only(sc: StageContext, parent: Version | None, source: Version | None, params: dict[str, Any]) -> None:
    """The bald_only adjust: every view is copied from the parent turnaround and only the bald pictures are drawn."""
    if parent is None or parent.stage != "turnaround":
        raise ValueError("the bald pictures need a turnaround version to add them to")
    keep: dict[str, dict[str, Any]] = {}
    for v, info in (parent.metrics.get("views") or {}).items():
        for key in (v, f"{v}_cutout", f"{v}_white", f"supplied_{v}"):
            p = library.version_file(parent, key, sc.settings)
            if p is not None:
                sc.register(key, sc.copy_in(p, p.name))
        keep[v] = info
    for key in (*POSE_KEYS, "marks"):  # the pose-ready pictures and the person's moved marks go forward unchanged
        p = library.version_file(parent, key, sc.settings)
        if p is not None:
            sc.register(key, sc.copy_in(p, p.name))
    sc.set_params(**{**params, "bald_only": True})
    sc.set_metrics(**{k: v for k, v in (parent.metrics or {}).items() if k not in BALD_METRIC_KEYS and k != "models"})
    _publish_views(sc, keep)
    _note_second_quarter(sc, keep)
    _start_bald(sc, params)
    await _run_bald(sc, source, params)


def _edit_size(w: int, h: int) -> tuple[int, int]:
    """About a megapixel in the concept's own proportions, in steps of 16 (the edit model's latent)."""
    s = math.sqrt(1024 * 1024 / max(1, w * h))
    return max(256, int(round(w * s / 16)) * 16), max(256, int(round(h * s / 16)) * 16)


def _rgba(image: Path, alpha_from: Path | None, size: tuple[int, int]) -> np.ndarray:
    with Image.open(image) as im:
        a = np.asarray(im.convert("RGB").resize(size, Image.LANCZOS))
    if alpha_from is not None and Path(alpha_from).is_file():
        with Image.open(alpha_from) as im:
            al = np.asarray(im.convert("RGBA").resize(size, Image.LANCZOS))[..., 3]
    else:
        al = np.full(a.shape[:2], 255, np.uint8)
    return np.dstack([a, al])


def _target(bald_alpha: np.ndarray) -> dict[str, Any]:
    """The picture-side measures of the trial's fitprep.py on the bald cut-out: the figure's height and top, the neck
    (narrowest row 8 to 25 percent below the top), the head's centre, width and height (as shares of the height)."""
    cut = np.asarray(bald_alpha) > 127
    ys, xs = np.where(cut)
    if not len(ys):
        raise ValueError("the bald picture has no figure in it")
    top, bot = int(ys.min()), int(ys.max())
    H = max(1, bot - top)
    lo, hi = int(0.08 * H), max(int(0.08 * H) + 1, int(0.25 * H))
    widths = np.array([cut[y].sum() for y in range(top, min(cut.shape[0], top + hi))])
    neck = top + lo + int(np.argmin(widths[lo:hi])) if len(widths) > lo else top + hi
    rows = cut[top:neck]
    hx = np.where(rows)[1]
    head_cx = float(np.median(hx)) if len(hx) else float(np.median(xs))
    sums = [int(r.sum()) for r in rows if r.sum()]
    head_w = float(np.percentile(sums, 90)) if sums else 0.0
    return {"H_px": int(H), "top_px": top, "neck_px": int(neck), "head_cx_px": head_cx, "head_w": head_w / H,
            "head_h": (neck - top) / H, "img_w": int(cut.shape[1]), "img_h": int(cut.shape[0])}


def _eye_cover(mask: np.ndarray, boxes: Any) -> float | None:
    """The share of the eye boxes ([x0, y0, x1, y1] in pixels) the hair covers in the original picture."""
    total, covered = 0, 0
    for b in boxes or []:
        try:
            x0, y0, x1, y1 = (int(round(float(v))) for v in list(b)[:4])
        except (TypeError, ValueError):
            continue
        part = mask[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
        total += part.size
        covered += int(part.sum())
    return round(covered / total, 4) if total else None


def _bald_measure(orig_img: Path, orig_cut: Path | None, bald_raw: Path, bald_cut: Path, size: tuple[int, int],
                  bearded: bool = False) -> dict[str, Any]:
    """The bald front against the concept (CPU work, run in a thread): hair outline, kept share, face change, reason."""
    from .. import baldpic  # lane 1

    orig = _rgba(orig_img, orig_cut, size)
    bald = _rgba(bald_raw, bald_cut, size)
    mask = np.asarray(baldpic.outline_mask(orig, bald)).astype(bool)
    kept = dict(baldpic.kept_measure(orig, bald, mask) or {})
    share = float(kept.get("kept_share") or 0.0)
    delta = kept.get("face_delta")
    target = baldpic.measure_target(bald) if hasattr(baldpic, "measure_target") else _target(bald[..., 3])
    fm = face_measure(orig, bald, mask, target, bearded=bearded)
    reason = kept.get("reason")
    if reason is None:
        if mask.mean() < BALD_NO_HAIR_SHARE:
            reason = "no_hair_removed"
        elif not face_kept(fm):
            reason = "face_changed"  # a beard or another face drawn: kept_share alone did not see it
        elif share >= BALD_KEPT_MIN:
            reason = None
        elif delta is not None and float(delta) > BALD_FACE_DELTA_MAX:
            reason = "face_changed"
        else:
            reason = "clothes_changed"
    return {"mask": mask, "kept_share": round(share, 4), "face_delta": None if delta is None else round(float(delta), 3),
            "face_dark": fm["face_dark"], "face_change": fm["face_change"], "face_px": fm["face_px"],
            "beard_change": fm.get("beard_change"), "bearded": bearded,
            "reason": reason, "ok": reason is None, "orig": orig, "bald": bald, "hair_px": int(mask.sum())}


def _jsonable(o: Any) -> Any:
    return o.tolist() if hasattr(o, "tolist") else float(o)


def _bald_record(meas: dict[str, Any], out_dir: Path, size: tuple[int, int]) -> dict[str, Any]:
    """hair_outline_front (L at the concept's size) and hair_picture (JSON) from the kept bald front's measures."""
    from .. import baldpic  # lane 1

    mask = meas["mask"]
    if hasattr(baldpic, "picture_record"):
        # Lane 1's port of the trial's fitprep.py and prep_pic.py: target (with the hair's extent), eyes, colour.
        mask, rec = baldpic.picture_record(meas["orig"], meas["bald"], meas["bald"][..., :3])
        mask = np.asarray(mask).astype(bool)
        rec = {**rec, "size": list(size)}
    else:
        target = baldpic.target(meas["bald"]) if hasattr(baldpic, "target") else _target(meas["bald"][..., 3])
        boxes = baldpic.eye_boxes(meas["bald"], target)
        boxes = boxes.tolist() if hasattr(boxes, "tolist") else boxes
        rec = {"target": target, "eye_boxes": boxes, "pic_eye_cover": _eye_cover(mask, boxes),
               "colour": baldpic.hair_colour(meas["orig"], mask), "outline_px": int(mask.sum()), "size": list(size)}
    outline = out_dir / "hair_outline_front.png"
    Image.fromarray((mask * 255).astype(np.uint8), "L").resize(size).save(outline)
    pic = out_dir / "hair_picture.json"
    pic.write_text(json.dumps(rec, default=_jsonable), encoding="utf-8")
    return {"outline": outline, "picture": pic, "record": json.loads(pic.read_text(encoding="utf-8"))}


def _resize_to(path: Path, size: tuple[int, int]) -> None:
    with Image.open(path) as im:
        out = im.convert("RGB").resize(size, Image.LANCZOS)
    out.save(path)


async def _bald_front(sc: StageContext, src_name: str, seed: int, n: int, size: tuple[int, int]) -> dict[str, Path]:
    """One bald edit of the concept, resized to the concept's size and cut out."""
    ew, eh = _edit_size(*size)
    graph = edit_graph(src_name, bald_prompt(getattr(sc.asset, "prompt", "")), seed, sc.prefix(f"bald_front_{seed}"), width=ew, height=eh)
    base = 0.95 + 0.01 * n
    entry = await sc.comfy(graph, message="bald picture (the character without hair)", base=base, span=0.005)
    raw = Path(await sc.download_image(entry, "save", sc.dir / f"bald_front_try{n + 1}_raw.png"))
    await asyncio.to_thread(_resize_to, raw, size)
    res = await sc.cutout(raw, f"bald_front_try{n + 1}", base=base + 0.005, span=0.005)
    return {"raw": raw, "cutout": Path(res["cutout"]), "white": Path(res["white"])}


async def _run_bald(sc: StageContext, source: Version | None, params: dict[str, Any]) -> None:
    """Hair from the library: the bald front edited from the concept (checked with bald_picture, one redraw with
    bald_seed + 1 when it fails, the better one kept), then bald quarter, left and right drawn from it, each with the
    seed its haired view used. Files bald_<view>, bald_<view>_cutout, bald_<view>_white, hair_outline_front,
    hair_picture and bald_sheet; metrics.bald (never inside metrics.views) and the bald_picture check."""
    t0 = time.time()
    src = _source_image(sc, source)
    orig_cut = library.version_file(source, "cutout", sc.settings) if source is not None else None
    if sc.file("pose_ready_picture") is not None and sc.file("pose_ready_cutout") is not None:
        # The bald picture is edited from the pose-ready one, and its unchanged-share is measured against that picture.
        src, orig_cut = Path(sc.file("pose_ready_picture")), Path(sc.file("pose_ready_cutout"))
    seed = redo.used(sc.version).get("bald_seed")
    seed = int(seed) if seed not in (None, "") else _start_bald(sc, params)
    with Image.open(src) as im:
        size = im.size
    src_name = await sc.stage_input(src, f"vgac_{sc.version.id[:8]}_bald_concept.png")
    sc.use_model("qwen_edit")
    sc.use_model("qwen_lightning_lora")
    tries: list[dict[str, Any]] = []
    for n in range(1 + BALD_REDRAWS):
        sc.progress(0.95, "Drawing the bald picture (the character without hair)" + (", second try" if n else ""))
        files = await _bald_front(sc, src_name, seed + n, n, size)
        try:
            meas = await asyncio.to_thread(_bald_measure, src, orig_cut, files["raw"], files["cutout"], size,
                                           has_facial_hair(getattr(sc.asset, "prompt", "")))
        except Exception as e:  # noqa: BLE001  (the measure failed: the picture is kept and the check says so)
            meas = {"mask": None, "kept_share": None, "face_delta": None, "reason": "error", "ok": False, "error": str(e)[:300]}
        tries.append({"seed": seed + n, "files": files, "meas": meas})
        if meas["ok"]:
            break
    best = max(range(len(tries)), key=lambda i: _try_rank(tries[i]["meas"]))
    kept = tries[best]
    sc.register("bald_front", kept["files"]["raw"])
    sc.register("bald_front_cutout", kept["files"]["cutout"])
    sc.register("bald_front_white", kept["files"]["white"])
    meas = kept["meas"]
    info: dict[str, Any] = {}
    if meas.get("mask") is not None:
        try:
            info = await asyncio.to_thread(_bald_record, meas, sc.dir, size)
            sc.register("hair_outline_front", info["outline"])
            sc.register("hair_picture", info["picture"])
        except Exception as e:  # noqa: BLE001
            meas = {**meas, "reason": "error", "ok": False, "error": str(e)[:300]}

    # Bald quarter, left and right from the bald front, with the seeds the haired views used.
    rec = stage_recipe(sc)
    chosen = params.get("lora_strength")
    lora_strength = float(chosen) if chosen is not None else float(rec["turnaround"]["lora_strength"])
    extra = rec["turnaround"].get("prompt_suffix") or ""
    sc.use_model("qwen_angles_lora")
    bald_name = await sc.stage_input(kept["files"]["raw"], f"vgac_{sc.version.id[:8]}_bald_front.png")
    view_info = sc.version.metrics.get("views") or {}
    seeds: dict[str, int] = {"front": int(kept["seed"])}
    for k, view in enumerate(BALD_SIDE_VIEWS):
        vs = (view_info.get(view) or {}).get("seed")
        vs = int(vs) if vs else seed + 10 + k
        sc.progress(0.97, f"Drawing the bald {view} view")
        files = await _generate_view(sc, bald_name, view, vs, lora_strength, extra, 0.97, 0.01, name=f"bald_{view}",
                                     src_path=Path(kept["files"]["raw"]))
        sc.register(f"bald_{view}", files["raw"])
        sc.register(f"bald_{view}_cutout", files["cutout"])
        sc.register(f"bald_{view}_white", files["white"])
        seeds[view] = vs
    try:
        pairs = []
        for v in ("front", *BALD_SIDE_VIEWS):
            for key in (f"{v}_white", f"bald_{v}_white"):
                p = sc.file(key)
                if p is not None:
                    pairs.append((p, key[:-len("_white")]))
        if pairs:
            sheet = await asyncio.to_thread(contact_sheet, [p for p, _ in pairs], sc.dir / "bald_sheet.png", 256, 2,
                                            [label for _, label in pairs])
            sc.register("bald_sheet", sheet)
    except Exception:  # noqa: BLE001  (the sheet is for looking at; nothing depends on it)
        pass
    record = {"seed": seed, "kept_seed": int(kept["seed"]), "seeds": seeds, "kept_share": meas.get("kept_share"),
              "face_delta": meas.get("face_delta"), "reason": meas.get("reason"), "rerolled": len(tries) > 1,
              "face_dark": meas.get("face_dark"), "face_change": meas.get("face_change"),
              "beard_change": meas.get("beard_change"), "bearded": bool(meas.get("bearded")),
              "tries": [{"seed": t["seed"], "kept_share": t["meas"].get("kept_share"), "face_delta": t["meas"].get("face_delta"),
                         "face_dark": t["meas"].get("face_dark"), "face_change": t["meas"].get("face_change"),
                         "beard_change": t["meas"].get("beard_change"),
                         "reason": t["meas"].get("reason")} for t in tries],
              "hair_px": meas.get("hair_px"), "eye_cover": (info.get("record") or {}).get("pic_eye_cover"),
              "colour": (info.get("record") or {}).get("colour"), "seconds": round(time.time() - t0, 1)}
    if meas.get("error"):
        record["error"] = meas["error"]
    sc.set_metrics(bald=record)
    set_step_checks(sc, [bald_check(record)])


def bald_check(record: dict[str, Any]) -> dict[str, Any]:
    """bald_picture (warn): kept_share against BALD_KEPT_MIN, with the reason when it fails."""
    share = record.get("kept_share")
    ok = record.get("reason") is None and share is not None and float(share) >= BALD_KEPT_MIN
    return quality.check("bald_picture", ok, share, BALD_KEPT_MIN,
                         vars={"face_delta": record.get("face_delta"), "face_dark": record.get("face_dark"),
                               "face_change": record.get("face_change"), "beard_change": record.get("beard_change"),
                               "rerolled": bool(record.get("rerolled")),
                               "reason": None if ok else (record.get("reason") or "clothes_changed")})


def _try_rank(meas: dict[str, Any]) -> tuple:
    """Which bald front to keep: one that passes; else the one whose face changed least (the drawn beard, then the
    change over the face), then the larger kept share."""
    dark = meas.get("face_dark")
    if meas.get("bearded"):
        dark = meas.get("beard_change")  # for a bearded character: how much the beard changed
    change = meas.get("face_change")
    return (bool(meas.get("ok")), -(float(dark) if dark is not None else 99.0), -(float(change) if change is not None else 99.0),
            float(meas.get("kept_share") or -1.0))


# --- the face inside the bald edit (live fault 11-06: women came back as bearded men and kept_share passed) ----------

# Where the face sits in the head box measured on the bald cut-out (top of the skull to the neck), as shares of its
# height and width: the face below the brow, and the lower face (upper lip, jaw and chin), where a beard shows.
FACE_BOX = (0.36, 1.0, 0.40)  # from, to (share of head height), half width (share of head width)
LOWER_BOX = (0.66, 1.04, 0.32)
CROWN_BOX = (-0.05, 0.22, 0.30)  # the top of the head, hair in the original wherever the outline covers it
SKIN_BOX = (0.58, 0.72, 0.12)  # nose and inner cheeks: skin in the original
FACE_DARKER_L = 18.0  # Lab lightness units: a pixel this much darker in the bald picture counts as darkened
# Calibrated on 50 real bald edits (runtime/tmp/hairpipe/calib.json, bald_prompt_check.png): 32 clean ones (the trial
# prompt and the trial prompt with a face sentence, 8 characters, 2 seeds) had face_dark 0.000 to 0.006 and face_change
# 3.6 to 6.9; 18 with a drawn beard (the live ponytail and bob knight, and 16 from the prompt that named a beard) had
# face_dark 0.056 to 0.285 and face_change 4.8 to 12.6. face_dark alone separates them.
FACE_DARK_MAX = 0.03  # face_dark: share of the lower face darkened; over it a beard or stubble was drawn
FACE_CHANGE_MAX = 9.0  # face_change: mean Lab difference over the face, outside the hair; over it the face changed
# A character whose description has facial hair: the beard is left out of the face measures (it is beard, not skin, and
# the original's beard and long hair run together), face_change is measured on the upper face (forehead, eyes, nose and
# cheeks above the beard line) and beard_change (every pixel of the lower face, beard included) catches a beard the edit
# took away or changed. Calibrated in runtime/tmp/hairpipe/calib_beard.json (see the report of 11-06).
UPPER_BOX = (0.40, 0.62, 0.30)  # eyes, nose and cheeks above the beard line, inside the temples
BEARD_BOX = (0.70, 1.0, 0.32)  # moustache, jaw and chin: the beard
BEARD_SKIN_BOX = (0.50, 0.64, 0.10)  # nose and inner cheeks above the beard line: the skin colour
BEARD_FROM_SKIN = 20.0  # Lab: a pixel of the beard box this far from the skin colour is beard (or lips) in the original
BEARD_PIXEL_DELTA = 20.0  # Lab: a beard pixel that changed this much was taken away or redrawn
HEAD_TALL_MIN = 1.25  # a head is at least this many times as tall as it is wide; a beard hides the neck from the outline
UPPER_CHANGE_MAX = 12.0  # median Lab difference over the upper face
BEARD_CHANGE_MAX = 0.35  # share of the original's beard pixels the edit changed


def _box(target: dict[str, Any], spec: tuple[float, float, float], shape: tuple[int, int]) -> tuple[int, int, int, int]:
    top, hh = float(target["top_px"]), float(target["neck_px"]) - float(target["top_px"])
    cx, hw = float(target["head_cx_px"]), float(target["head_w"]) * float(target["H_px"])
    y0, y1 = int(round(top + spec[0] * hh)), int(round(top + spec[1] * hh))
    x0, x1 = int(round(cx - spec[2] * hw)), int(round(cx + spec[2] * hw))
    return max(0, x0), max(0, y0), min(shape[1], max(x0 + 1, x1)), min(shape[0], max(y0 + 1, y1))


def face_measure(orig: np.ndarray, bald: np.ndarray, mask: np.ndarray, target: dict[str, Any], bearded: bool = False) -> dict[str, Any]:
    """Original against bald inside the face only, at the picture's own resolution, leaving out the hair outline
    (grown a little) and the background: face_change (mean Lab difference over the face) and face_dark (share of the
    lower face, upper lip to chin, that became FACE_DARKER_L darker: a drawn beard or stubble)."""
    from .. import baldpic  # lane 1

    o, b = np.asarray(orig), np.asarray(bald)
    H, W = o.shape[:2]
    lab_o, lab_b = baldpic.to_lab(o[..., :3]), baldpic.to_lab(b[..., :3])
    # The hair outline is where the two pictures differ, so a drawn beard falls inside it. Only the outline's pixels
    # that were hair in the original are left out: those closer to the hair's colour (the outline on the crown) than
    # to the skin's (the original's nose and cheeks).
    outline = np.asarray(mask, bool)
    crown = np.zeros((H, W), bool)
    cx0, cy0, cx1, cy1 = _box(target, CROWN_BOX, (H, W))
    crown[max(0, cy0 - int(0.2 * (cy1 - cy0))):cy1, cx0:cx1] = True
    sx0, sy0, sx1, sy1 = _box(target, SKIN_BOX, (H, W))
    skin_px = lab_o[sy0:sy1, sx0:sx1].reshape(-1, 3)
    hair = outline.copy()
    if (outline & crown).any() and len(skin_px):
        hair_lab = np.median(lab_o[outline & crown], axis=0)
        skin_lab = np.median(skin_px, axis=0)
        hair = outline & (np.linalg.norm(lab_o - hair_lab, axis=-1) < np.linalg.norm(lab_o - skin_lab, axis=-1))
    # Specks of shading that happen to match the hair colour are dropped (an opening) before the hair is left out.
    r = max(1, int(round(0.003 * max(H, W))))
    hair = baldpic.morph(baldpic.morph(hair, r, "erode"), r, "dilate")
    keep = ~hair
    if o.shape[2] == 4:
        keep &= o[..., 3] > 127
    if b.shape[2] == 4:
        keep &= b[..., 3] > 127
    out: dict[str, Any] = {}
    for name, spec in (("face", FACE_BOX), ("lower", LOWER_BOX)):
        x0, y0, x1, y1 = _box(target, spec, (H, W))
        sel = keep[y0:y1, x0:x1]
        out[f"{name}_px"] = int(sel.sum())
        if not sel.any():
            out[f"{name}_change"] = None
            out[f"{name}_dark"] = None
            continue
        lo, lb = lab_o[y0:y1, x0:x1][sel], lab_b[y0:y1, x0:x1][sel]
        out[f"{name}_change"] = round(float(np.linalg.norm(lo - lb, axis=1).mean()), 2)
        out[f"{name}_dark"] = round(float(((lo[:, 0] - lb[:, 0]) > FACE_DARKER_L).mean()), 4)
    if not bearded:
        return {"face_change": out["face_change"], "face_dark": out["lower_dark"], "face_px": out["face_px"],
                "lower_px": out["lower_px"], "lower_change": out["lower_change"]}
    # Bearded: the upper face with the hair left out as above, and the lower face as it is (the beard is to be kept).
    # A full beard joins the head to the chest in the outline, so the neck found there can sit at the nose: the head
    # is taken to be at least HEAD_TALL_MIN times as tall as it is wide.
    target = dict(target)
    hw = float(target["head_w"]) * float(target["H_px"])
    if float(target["neck_px"]) - float(target["top_px"]) < HEAD_TALL_MIN * hw:
        target["neck_px"] = float(target["top_px"]) + HEAD_TALL_MIN * hw
    x0, y0, x1, y1 = _box(target, UPPER_BOX, (H, W))
    sel = keep[y0:y1, x0:x1]
    upper = None
    if sel.any():
        upper = round(float(np.median(np.linalg.norm(lab_o[y0:y1, x0:x1][sel] - lab_b[y0:y1, x0:x1][sel], axis=1))), 2)
    x0, y0, x1, y1 = _box(target, BEARD_BOX, (H, W))
    fig = np.ones((H, W), bool)
    if o.shape[2] == 4:
        fig &= o[..., 3] > 127
    if b.shape[2] == 4:
        fig &= b[..., 3] > 127
    # The beard in the original: pixels of the beard box whose colour is far from the face's skin (the nose and
    # cheeks above the beard line). beard_change is the share of them the edit changed by more than BEARD_PIXEL_DELTA.
    sx0, sy0, sx1, sy1 = _box(target, BEARD_SKIN_BOX, (H, W))
    skin_lab = np.median(lab_o[sy0:sy1, sx0:sx1].reshape(-1, 3), axis=0)
    lo, lb = lab_o[y0:y1, x0:x1], lab_b[y0:y1, x0:x1]
    beard_px = fig[y0:y1, x0:x1] & (np.linalg.norm(lo - skin_lab, axis=-1) > BEARD_FROM_SKIN)
    beard = None
    if beard_px.sum() >= 20:
        beard = round(float((np.linalg.norm(lo - lb, axis=-1)[beard_px] > BEARD_PIXEL_DELTA).mean()), 4)
    return {"face_change": upper, "face_dark": None, "beard_change": beard, "bearded": True, "face_px": int(sel.sum()),
            "lower_px": int(beard_px.sum()), "lower_change": beard}


def face_kept(fm: dict[str, Any]) -> bool:
    """The face is the picture's own: no beard drawn on the lower face and no large change over the face. For a bearded
    character: the upper face unchanged and the beard kept."""
    if fm.get("bearded"):
        up, beard = fm.get("face_change"), fm.get("beard_change")
        return (up is None or float(up) <= UPPER_CHANGE_MAX) and (beard is None or float(beard) <= BEARD_CHANGE_MAX)
    dark, change = fm.get("face_dark"), fm.get("face_change")
    return (dark is None or float(dark) <= FACE_DARK_MAX) and (change is None or float(change) <= FACE_CHANGE_MAX)
