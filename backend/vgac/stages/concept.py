"""Stage 1, concept: prompt -> image (+ BiRefNet cutout) on instance B.

run: Z-Image Turbo by default; the model comes from params.model, else reference.painter (zturbo | zbase | klein |
anima | chroma). The words, add-ons, palette and avoid list come from the project style lock, or from the asset's own
look when the person chose another (reference.step1_lock). The prompt is the category's view words when it has them, the asset
prompt (ending in a full stop) plus the
style block, the look's hair sentence (vgac/hairpic.py), a palette sentence when the project style lock names colours,
the category readiness block, and last the look's face sentence (vgac/hairpic.face_sentence). refine: Qwen-Image-Edit-2511
instruction edit of the parent image, optionally limited to a mask. adjust: re-run with the parent's params updated.

Add-ons (data/addons.yaml): the recipe's defaults, then the style lock's `loras` (registry ids, optionally
"id:strength"), then the version's `addons` knob ({id: off | subtle | normal | strong}). Each is applied only when the
chosen model is in its base_models; unknown ids are reported in metrics.addons_unknown, never a failure. The version
records the recipe (metrics.recipe) and the add-ons applied (params.addons_applied, metrics.addons). An add-on the look's
recipe loads (Retro 64's late-90s add-on) that the engine does not have stops the step before anything is drawn, with
what is missing and how to get it (missing_look_addons); the setup check lists the same file.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

from .. import declared_parts, imaging, redo, reference
from ..graphs.concept import concept_graph, prompt_with_triggers, save_node
from ..graphs.qwen_edit import edit_graph
from .picture_loras import edit_loras
from ..imaging import apply_mask
from .base import StageContext, random_seed


def stage_recipe(sc: StageContext) -> dict[str, Any]:
    """The recipe for this asset's style, category and platform (today's defaults for a style the app does not know)."""
    style = getattr(sc, "style", None) or {}
    asset = getattr(sc, "asset", None)
    sid = style.get("id") or getattr(asset, "style_preset", None) or ""
    try:
        return reference.recipe(sid, getattr(asset, "category", None), getattr(sc, "platform", None), strict=False)
    except (KeyError, TypeError):
        # A context without a known category or platform (a test double, an asset from an older data set): the
        # recipe of today's defaults.
        return reference.default_recipe(sid)


def palette_sentence(palette: Any, wording: str | None = None) -> str:
    """The style lock's palette (hex colours) as a sentence the painter understands: colour names, not codes.
    `wording` (a look's palette_wording, with a {colours} slot) names only the first three colours, as accents."""
    names = imaging.palette_names(palette, 3 if wording else 8)
    if not names:
        return ""
    listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return wording.format(colours=listed) if wording else f"Colour palette: mostly {listed}."


def hair_sentence(sc: StageContext, params: dict[str, Any], description: str) -> str:
    """The look's hair or fur sentence for this description (vgac/hairpic.py); "" for assets without hair, for a
    bald, helmeted or hooded character, or with params.hair_block false."""
    from .. import hairpic

    if not params.get("hair_block", True):
        return ""
    return hairpic.hair_sentence(description, getattr(sc, "style", None), getattr(sc, "category", None))


def face_sentence(sc: StageContext, params: dict[str, Any], description: str) -> str:
    """The look's face sentence for this description (vgac/hairpic.face_sentence); "" for a look without one, a
    category it does not name, a description that hides the face, or with params.face_block false."""
    from .. import hairpic

    if not params.get("face_block", True):
        return ""
    return hairpic.face_sentence(description, getattr(sc, "style", None), getattr(sc, "category", None))


_QUOTED_WORDS = re.compile(r"[\"“][^\"“”]*[A-Za-z0-9][^\"“”]*[\"”]")


def long_body(category: dict[str, Any], description: str) -> bool:
    """True when the description names one of the category's long limbless animals (`long_body_words`, whole words,
    singular or plural), which are painted in the category's rest pose."""
    words = category.get("long_body_words") or []
    if not words:
        return False
    return re.search(rf"\b(?:{'|'.join(map(re.escape, words))})(?:e?s)?\b", description or "", re.IGNORECASE) is not None


def movement_of(sc: StageContext, description: str) -> list[str]:
    """How this vehicle moves: the person's answer, else what the name and description say."""
    asset = sc.asset
    return declared_parts.movement_in_force(getattr(asset, "category", None), getattr(asset, "movement", None),
                                            getattr(asset, "name", None), description)


def pose_block_for(category: dict[str, Any], description: str, pose_recipe: str | None = None) -> str:
    """The category's pose block; its lettered variant (`pose_block_lettered`) when the description puts words in quotes,
    so a sign is lettered with exactly those words. Without quoted words the plain block applies. A long limbless animal
    (long_body) takes `long_body_pose_block`. For humanoids, `pose_recipe == 'palms_down'` uses `pose_block_palms_down`."""
    if long_body(category, description):
        return category.get("long_body_pose_block") or category.get("pose_block") or ""
    if pose_recipe == "palms_down" and category.get("pose_block_palms_down"):
        return category["pose_block_palms_down"]
    lettered = category.get("pose_block_lettered")
    if lettered and _QUOTED_WORDS.search(description or ""):
        return lettered
    return category.get("pose_block") or ""


def full_stop(text: str) -> str:
    """The description ending in a full stop, so the style block that follows is a new sentence."""
    text = text.rstrip().rstrip(",;:").rstrip()
    if not text or text[-1] in ".!?":
        return text
    if text[-1] in "\"')" and len(text) > 1 and text[-2] in ".!?":
        return text
    return text + "."


def hair_negative(sc: StageContext, params: dict[str, Any]) -> str:
    """The hair negative terms for the description the prompt was built from."""
    from .. import hairpic

    if not params.get("hair_block", True):
        return ""
    return hairpic.hair_negative(_description(sc, params), getattr(sc, "style", None), getattr(sc, "category", None))


def _description(sc: StageContext, params: dict[str, Any]) -> str:
    from .. import items

    held = items.concept_prompt_parts(sc.asset)
    return (params.get("prompt_override") or "").strip() or ((held or {}).get("prompt") or sc.asset.prompt).strip()


def look_lock(sc: StageContext) -> dict[str, Any]:
    """The look settings this picture is painted with (reference.step1_lock)."""
    return reference.step1_lock(sc.project.style_lock, getattr(sc.asset, "style_preset", None))


def project_rules(sc: StageContext) -> list[dict[str, Any]]:
    """The project's rules (style lock "rules") that apply to this asset: scope "all" or the asset's own category."""
    cat = getattr(sc.asset, "category", None)
    return [r for r in (sc.project.style_lock or {}).get("rules") or [] if r.get("scope") in ("all", cat)]


def rules_add_sentence(sc: StageContext) -> str:
    """The add lines of the project rules that apply, each as its own sentence (empty when none)."""
    return " ".join(full_stop(r["add"]) for r in project_rules(sc) if r.get("add"))


def redraw_words(sc: StageContext, words: str) -> str:
    """The typed words of a picture redraw, with the project rules' add sentence after them, so the picture editor keeps
    to the rules (a redraw otherwise sees only the words)."""
    if not (words or "").strip():
        return words
    return " ".join(p for p in (words.strip(), rules_add_sentence(sc)) if p)


def rules_avoid_terms(sc: StageContext) -> str:
    """The avoid lines of the project rules that apply, as negative-prompt terms (empty when none)."""
    return ", ".join(r["avoid"] for r in project_rules(sc) if r.get("avoid"))


def negative_terms(sc: StageContext, model: str, base: str | None) -> str | None:
    """The negative prompt: the base terms, plus the project rules' avoid lines when the picture model takes a negative
    prompt (models.yaml negative). A model without one ignores the avoid lines; their wish is in the add lines instead."""
    if not (reference.models().get(model) or {}).get("negative"):
        return base
    return ", ".join(x for x in (base, rules_avoid_terms(sc)) if x) or None


def build_prompt(sc: StageContext, params: dict[str, Any]) -> str:
    return prompt_and_view(sc, params)[0]


def prompt_and_view(sc: StageContext, params: dict[str, Any]) -> tuple[str, str | None]:
    """The step 1 prompt, and the view it asks the picture to be seen from (picture_view.asked: the category's
    picture_view when the category's own wording is in the prompt, else None)."""
    from .. import picture_view

    lock = look_lock(sc)
    # Items (vgac/items.py): a character with its items set aside is painted empty-handed; a held item gets its own
    # pose block instead of the rigid prop's.
    from .. import items

    held = items.concept_prompt_parts(sc.asset)
    base = (params.get("prompt_override") or "").strip() or ((held or {}).get("prompt") or sc.asset.prompt).strip()
    # The category's view words (view_lead, or long_body_lead for a long limbless animal) go first: Z-Image Turbo follows
    # view words at the start of the prompt and ignores them at the end. Only with the category's own wording.
    description = base
    lead_key = "long_body_lead" if long_body(sc.category, description) else "view_lead"
    lead = (sc.category.get(lead_key) or "").strip()
    uses_category = params.get("readiness_block", True) and not (held or {}).get("pose_block") and sc.category.get("pose_block")
    if lead and uses_category and not base.startswith(lead):
        base = f"{lead} {base}"
    force = movement_of(sc, description)
    parts = [full_stop(base), declared_parts.movement_prompt(sc.category, force)[0]]
    style_block = (lock.get("prompt_block") or "").strip() or (sc.style.get("prompt_block") or "").strip()
    if style_block:
        parts.append(style_block)
    rules = rules_add_sentence(sc)
    if rules:
        parts.append(rules)
    hair = hair_sentence(sc, params, base)
    if hair:
        parts.append(hair)
    # A look with its own palette wording puts it near the end, where it colours details and not the whole subject.
    wording = sc.style.get("palette_wording")
    pal = palette_sentence(lock.get("palette"), wording) if params.get("palette_block", True) else ""
    if pal and not wording:
        parts.append(pal)
    category_wording = False
    if params.get("readiness_block", True) and (held or {}).get("pose_block"):
        parts.append(held["pose_block"])
    elif params.get("readiness_block", True) and sc.category.get("pose_block"):
        floating = sc.category.get("pose_block_floating") if declared_parts.floats_clear(force) else None
        parts.append(floating or pose_block_for(sc.category, description, pose_recipe=params.get("pose_recipe")))
        category_wording = True
    if (held or {}).get("sentence"):
        parts.append(held["sentence"])
    if any(p.get("from") != "category" for p in sc.asset.parts):  # the declared parts (declared_parts.py); a category default is not drawn
        parts.append("The following parts are clearly separate pieces: " + ", ".join(p["name"] for p in sc.asset.parts if p.get("from") != "category") + ".")
    if pal and wording:
        parts.append(pal)
    # Last: placed after the style block it changed the character more (runtime/tmp/celface).
    parts.append(face_sentence(sc, params, base))
    return " ".join(p for p in parts if p), picture_view.asked(sc.category, category_wording)


def resolve_model(sc: StageContext, params: dict[str, Any]) -> str:
    own = getattr(getattr(sc, "asset", None), "concept_model", None)  # the painter chosen for the asset
    return params.get("model") or own or reference.painter(look_lock(sc), sc.style.get("id"), getattr(sc, "platform", None))[0]


def resolve_concept_addons(sc: StageContext, model: str, params: dict[str, Any], rec: dict[str, Any] | None = None) -> dict[str, Any]:
    rec = rec or stage_recipe(sc)
    lock = look_lock(sc)
    return reference.resolve_addons(model, "concept", rec["addons"], lock.get("loras"), params.get("addons") or None)


def missing_look_addons_message(missing: list[dict[str, Any]], look: str) -> str:
    """The plain sentence for a look's add-on the engine lacks (the setup check names the same file)."""
    names = ", ".join(f"{a.get('label') or a['id']} ({str(a['file']).replace(chr(92), '/').rsplit('/', 1)[-1]})" for a in missing)
    one = len(missing) == 1
    return (f"The {look} look needs {'an add-on that is' if one else 'add-ons that are'} not installed in ComfyUI: {names}. "
            "It is part of the Starter set: on the System page choose 'Get or check the models' and get the Starter set "
            "again (files you have are skipped). Then restart ComfyUI and run this step again.")


async def missing_look_addons(sc: StageContext, applied: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The add-ons the look's recipe loads (source "recipe") that the concept engine does not
    list. Empty when all are there, or when the engine cannot be asked (the step then runs as before)."""
    from ..preflight import combo_choices, has_file

    need = [a for a in applied if a.get("source") == "recipe" and a.get("file")]
    if not need:
        return []
    try:
        choices = combo_choices(await sc.client().object_info("LoraLoaderModelOnly"), "lora_name")
    except Exception:  # noqa: BLE001  (an engine that does not answer is the submit's problem)
        return []
    if choices is None:
        return []
    return [a for a in need if not has_file(choices, str(a["file"]))]


async def _pose_control(sc: StageContext, model: str, params: dict[str, Any], width: int, height: int) -> dict[str, Any] | None:
    """The guide picture (vgac/pose_control.py), drawn by Z-Image Turbo with the category's own wording: the skeleton for a
    category that sets `pose_control`, the S outline for a long limbless animal (`long_body_control`); not for a picture
    whose character holds an item (the item sets the pose) and not for the other painters. The guide is
    staged on the picture card under a name of its own and recorded in the metrics."""
    from .. import items, pose_control

    spec, draw = pose_control.control_spec(sc.category), pose_control.skeleton
    if spec is None and sc.category.get("long_body_control") and long_body(sc.category, _description(sc, params)):
        spec, draw = pose_control.control_spec(sc.category, "long_body_control"), pose_control.s_outline
    held = items.concept_prompt_parts(sc.asset) or {}
    if spec is None or model != "zturbo" or not params.get("readiness_block", True) or held.get("pose_block"):
        return None
    path = sc.dir / "pose_control.png"
    draw(width, height).save(path)
    name = await sc.stage_input(path, f"vgac_{sc.version.id[:8]}_pose_control.png")
    sc.set_params(pose_control=spec)
    sc.use_model("pose_control")
    return {"image": name, **spec}


def clear_own_marks(sc: StageContext) -> None:
    """A picture painted from words is not the person's own, whatever it was made from: a Fine-tune child starts with its
    parent's settings, so the marks autopilot.redo_from reads are taken off."""
    own = getattr(getattr(sc, "version", None), "params", None) or {}
    marked = {k: None for k in ("source", "upscaled_from") if own.get(k) is not None}
    if marked:
        sc.set_params(**marked)


async def _generate(sc: StageContext, params: dict[str, Any]) -> None:
    rec = stage_recipe(sc)
    model = resolve_model(sc, params)
    seed = int(params.get("seed") or random_seed())
    width = int(params.get("width") or 1024)
    height = int(params.get("height") or 1024)
    steps = params.get("steps") or rec["concept"].get("steps")
    adds = resolve_concept_addons(sc, model, params, rec)
    applied = adds["applied"]
    prompt, view = prompt_and_view(sc, params)
    negative = negative_terms(sc, model, look_lock(sc).get("negative") or rec["concept"].get("negative") or None)
    from .. import items

    aside = items.concept_prompt_parts(sc.asset) or {}
    if aside.get("negative") and (reference.models().get(model) or {}).get("negative"):
        # Painters that take a negative prompt are also told not to paint the items set aside.
        negative = ", ".join(x for x in (negative, aside["negative"]) if x)
    moves_neg = declared_parts.movement_prompt(sc.category, movement_of(sc, _description(sc, params)))[1]
    if moves_neg and (reference.models().get(model) or {}).get("negative"):
        negative = ", ".join(x for x in (negative, moves_neg) if x)
    hair_neg = hair_negative(sc, params) if (reference.models().get(model) or {}).get("negative") else ""
    if hair_neg:
        # Painters that take a negative prompt are told what hair converts badly (vgac/hairpic.py).
        negative = ", ".join(x for x in (negative, hair_neg) if x)
    if aside.get("set_aside"):
        sc.set_metrics(items_set_aside=aside["set_aside"])
    clear_own_marks(sc)
    sc.set_params(model=model, seed=seed, width=width, height=height, steps=steps, prompt=prompt, negative=negative or "",
                  picture_view=view, addons_applied={a["id"]: a["strength"] if a["strength"] != "custom" else a["value"] for a in applied})
    sc.set_metrics(recipe=reference.recipe_record(rec, "concept", "addons"), addons=applied, addons_ignored=adds["ignored"],
                   addons_unknown=adds["unknown"], prompt_final=prompt_with_triggers(prompt, applied))
    missing = await missing_look_addons(sc, applied)
    if missing:
        style = getattr(sc, "style", None) or {}
        raise RuntimeError(missing_look_addons_message(missing, str(style.get("look_label") or style.get("look") or "chosen")))
    sc.use_model(model)
    for a in applied:
        sc.models_used[f"addon:{a['id']}"] = reference.addon_record(a["id"])
    control = await _pose_control(sc, model, params, width, height)
    graph = concept_graph(model, prompt, seed, sc.prefix("image"), width=width, height=height, steps=steps, negative=negative,
                          addons=applied, control=control)
    # A vehicle that only hovers is drawn with wheels whatever its words say: in a look that has won its trial the drawing
    # is edited once more (compose.HOVER), and the painter's own picture is kept as drawn_whole. The edit is never caught:
    # a failed one fails the job like a failed drawing, so wheels are never shipped without a word.
    hover = _style_id(sc) in (sc.category.get("hover_edit") or []) and declared_parts.only_hovers(
        sc.asset.category, sc.asset.movement, sc.asset.name, _description(sc, params))
    entry = await sc.comfy(graph, message="concept image", base=0.05, span=0.3 if hover else 0.6)
    image = await sc.download_image(entry, save_node(model), sc.dir / ("drawn_whole.png" if hover else "image.png"))
    elapsed = entry.get("elapsed_seconds")
    if hover:
        from .. import compose

        sc.register("drawn_whole", image)
        noun = declared_parts.gear_noun(_description(sc, params), sc.asset.name)
        image = await compose.hover_pass(sc, image, compose.HOVER.format(n=noun), seed, sc.dir / "image.png",
                                         *compose.edit_size(width, height))
        more = ((sc.version.metrics or {}).get("hover_edit") or {}).get("elapsed_seconds")
        if elapsed is not None and more is not None:
            elapsed = elapsed + more
    sc.register("image", image)
    sc.set_metrics(seed=seed, model=model, elapsed_seconds=elapsed, prompt_id=entry.get("prompt_id"),
                   models=list(sc.models_used.values()))
    await _cutout(sc, image)


async def _cutout(sc: StageContext, image: Path) -> None:
    res = await sc.cutout(image, "cutout", base=0.7, span=0.25)
    sc.register("cutout", res["cutout"])
    sc.register("cutout_white", res["white"])
    sc.set_metrics(cutout=res["stats"])
    await readiness_judge(sc, Path(res["cutout"]))


async def readiness_judge(sc: StageContext, cutout: Path | None = None) -> None:
    """Is the picture ready for 3D? One subject, whole in frame, big enough, and for people arms away from the body
    (readiness.concept_checks, all warnings). Written as metrics.checks with the gate summary."""
    from .. import compose, quality, readiness

    cutout = cutout or sc.file("cutout")
    if cutout is None:
        return
    sc.progress(0.96, "checking it is ready for 3D")
    try:
        held = getattr(getattr(sc, "asset", None), "held_item", None) or {}
        checks = await asyncio.to_thread(readiness.concept_checks, cutout, sc.category,
                                         (held.get("label") or "item") if held else None,
                                         compose.face_matters(sc) is not False)
    except (OSError, ValueError) as e:  # an unreadable cutout: no readiness checks, never a failed picture
        sc.set_metrics(readiness_error=str(e)[:200])
        return
    hair = await asyncio.to_thread(_hair_check, sc, cutout)
    if hair is not None:
        checks.append(hair)
    light = await asyncio.to_thread(light_check, cutout, sc.category, _style_id(sc))
    if light is not None:
        checks.append(light)
    params = getattr(getattr(sc, "version", None), "params", None) or {}
    # Clothes and hair are only compared for a person. A drawing from the person's one picture changes it on purpose, so
    # it is not compared with it; nor is a copy of one.
    if (params.get("source") == "compose" and compose.is_person(sc.category)
            and not compose.drawn(getattr(sc, "version", None))):
        pics = [(r.get("role", "other"), sc.file(f"compose_{i}")) for i, r in enumerate(params.get("compose_roles") or [], start=1)]
        match = await asyncio.to_thread(compose_check, [(r, f) for r, f in pics if f is not None], cutout)
        if match is not None:
            checks.append(match)
    drawn = await _face_check(sc, cutout)
    if drawn is not None:
        checks.append(drawn)
    rg = (getattr(getattr(sc, "version", None), "metrics", None) or {}).get("redraw_guard")
    if rg:
        from .. import buildpose

        checks.append(buildpose.redraw_guard_check("redraw_guard", "The redraw", rg, int(rg.get("tries") or 1) > 1,
                                                   "It is kept because you asked for it; the version before it is unchanged."))
    sc.set_metrics(**quality.summarise(checks))


def _hair_check(sc: StageContext, cutout: Path) -> dict[str, Any] | None:
    """Hair over the eyes (vgac/hairpic.py), for characters with head hair whose description does not ask for it,
    and not when the face does not matter. Never fails the picture: anything unexpected means no check."""
    from .. import compose, hairpic

    if compose.face_matters(sc) is False:
        return None
    try:
        params = getattr(getattr(sc, "version", None), "params", None) or {}
        text = (params.get("prompt_override") or "").strip() or (getattr(sc.asset, "prompt", "") or "")
        return hairpic.eyes_check(cutout, text, getattr(sc, "category", None), getattr(sc, "style", None))
    except Exception:  # noqa: BLE001  a readiness extra must never break the concept step
        return None


# --- hard light on the person (readiness check soft_light) ---------------------------------------------------------
# The 3D step bakes the light of the picture into the colour of the model: half a face in cast shadow, or legs in
# shadow under a bright chest, come out as dark paint that no game lighting can lift. Measured on the cut-out alone,
# in well under a second: the skin pixels (the warm hues hairpic.eye_cover looks for, any brightness) are split into
# 8 bands down the figure and two halves across, each cell with enough skin gets its mean lightness (CIE L, the
# conversion of face.to_lab), and the ratio of the darkest cell to the brightest is the measure. Flat light keeps the
# ratio above 0.4 on every test picture (dark skin and dark clothes included, because the ratio compares skin with
# skin of the same person); the two hard-light pictures give 0.15 and 0.17. Over the 28 stored Realistic pictures the
# next lowest is 0.41.
LIGHT_RATIO_MIN = 0.29  # darkest skin cell over brightest skin cell; under this the light is hard
LIGHT_STYLE = "realistic_pbr"  # only the Realistic look: the painted looks have shading of their own (14 of 89 stored pictures fall under the limit)
LIGHT_SIDE = 256
LIGHT_BANDS = 8
LIGHT_CELL_MIN_PX = 25  # skin pixels (at LIGHT_SIDE) a cell needs to count
LIGHT_CELLS_MIN = 4  # fewer cells with skin (a fully covered person): no verdict


def light_measure(cutout: Any) -> dict[str, Any] | None:
    """{ratio, cells, bright, dark} for a standing person's cut-out (RGBA path or PIL image), or None when too little
    skin shows to tell (fewer than LIGHT_CELLS_MIN cells with skin)."""
    import numpy as np
    from PIL import Image

    from .. import face

    im = (cutout if isinstance(cutout, Image.Image) else Image.open(cutout)).convert("RGBA")
    w, h = im.size
    sc = LIGHT_SIDE / max(w, h)
    if sc < 1:
        im = im.resize((max(1, round(w * sc)), max(1, round(h * sc))), Image.Resampling.BOX)
    a = np.asarray(im, dtype=np.float32) / 255.0
    fg = a[..., 3] > 0.5
    if fg.sum() < 200:
        return None
    lab = face.to_lab(a[..., :3])
    lum, ca, cb = lab[..., 0], lab[..., 1], lab[..., 2]
    skin = fg & (ca > 4) & (ca < 30) & (cb > 6) & (cb > 0.6 * ca) & (lum > 8)
    ys, xs = np.nonzero(fg)
    top, bot, lo, hi = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    cells: list[float] = []
    for b in range(LIGHT_BANDS):
        y0 = top + (bot - top + 1) * b // LIGHT_BANDS
        y1 = top + (bot - top + 1) * (b + 1) // LIGHT_BANDS
        for k in range(2):
            x0 = lo + (hi - lo + 1) * k // 2
            x1 = lo + (hi - lo + 1) * (k + 1) // 2
            m = skin[y0:y1, x0:x1]
            if int(m.sum()) >= LIGHT_CELL_MIN_PX:
                cells.append(float(lum[y0:y1, x0:x1][m].mean()))
    if len(cells) < LIGHT_CELLS_MIN or max(cells) <= 0:
        return None
    return {"ratio": min(cells) / max(cells), "cells": len(cells), "bright": max(cells), "dark": min(cells)}


# --- a combined picture keeps the clothes and the hair of the pictures it was made from ------------------------------
# Measured on the stored runs (1 composed run, 6 pictures; and the Realistic test's pictures as same-outfit and
# different-outfit pairs): the same outfit in another picture differs by at most 8.3 in Lab (colour distance) in the
# upper or lower body band; the repainted outfit of the stored composed run by 25 to 35. The hair colour of the same
# person differs by at most 16 across pictures; no stored picture has a different hair colour, so the hair limit is
# set from the colour scale (black against dark brown is under 20), not from a measured miss.
COMPOSE_OUTFIT_MAX = 20.0
COMPOSE_HAIR_MAX = 25.0
COMPOSE_SIDE = 256
COMPOSE_PLAIN_MIN = 0.8  # share of the border that is one plain colour; busier pictures give no verdict


def _compose_bands(path: Any) -> dict[str, Any] | None:
    """Mean Lab colour of the upper body (28 to 55 percent of the figure's height), the lower body (55 to 92) and the
    hair (the top 12 percent without skin) of a picture with a plain background, or a cut-out; None when the
    background is not plain (a candid photo) or the figure is too small to read."""
    import numpy as np
    from PIL import Image

    from .. import face

    im = path if isinstance(path, Image.Image) else Image.open(path)
    im = im.convert("RGBA") if im.mode in ("RGBA", "LA", "P") else im.convert("RGB")
    s = COMPOSE_SIDE / max(im.size)
    if s < 1:
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.Resampling.NEAREST)
    a = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
    lab = face.to_lab(a[..., :3])
    if im.mode == "RGBA" and float(a[..., 3].min()) < 0.99:
        fg = a[..., 3] > 0.5
    else:
        edge = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        med = np.median(edge, axis=0)
        if float((np.linalg.norm(edge - med, axis=-1) < 12).mean()) < COMPOSE_PLAIN_MIN:
            return None
        fg = np.linalg.norm(lab - med, axis=-1) > 14
    if int(fg.sum()) < 300:
        return None
    ys = np.nonzero(fg)[0]
    top, height = int(ys.min()), int(ys.max()) - int(ys.min()) + 1
    L, ca, cb = lab[..., 0], lab[..., 1], lab[..., 2]
    skin = (ca > 4) & (ca < 30) & (cb > 6) & (cb > 0.6 * ca) & (L > 8)

    def band(lo: float, hi: float, no_skin: bool) -> Any:
        y0, y1 = top + int(height * lo), top + int(height * hi)
        m = fg[y0:y1] & (~skin[y0:y1] if no_skin else True)
        return lab[y0:y1][m].mean(axis=0) if int(m.sum()) >= 60 else None

    return {"upper": band(0.28, 0.55, False), "lower": band(0.55, 0.92, False), "hair": band(0.0, 0.12, True)}


def compose_measure(inputs: list[tuple[str, Any]], cutout: Any) -> dict[str, Any] | None:
    """How far the combined picture's clothes and hair are from the pictures they came from: {outfit, hair} (Lab colour
    distances, None for a part that could not be compared), or None when nothing could be. `inputs` is
    [(role, picture)]: body and outfit pictures give the clothes, face pictures the hair, and the person's own picture
    ("character") gives both."""
    import numpy as np

    got = _compose_bands(cutout)
    if got is None:
        return None
    outfit: list[float] = []
    hair: list[float] = []
    for role, pic in inputs:
        try:
            b = _compose_bands(pic)
        except Exception:  # noqa: BLE001  an unreadable input: it simply is not compared
            continue
        if b is None:
            continue
        # "character" is the person's own picture, which the combined one starts from: it gives the clothes and the hair too.
        if role in ("character", "body", "outfit"):
            parts = [float(np.linalg.norm(b[k] - got[k])) for k in ("upper", "lower") if b[k] is not None and got[k] is not None]
            if parts:
                outfit.append(max(parts))
        if role in ("character", "face") and b["hair"] is not None and got["hair"] is not None:
            hair.append(float(np.linalg.norm(b["hair"] - got["hair"])))
    if not outfit and not hair:
        return None
    return {"outfit": min(outfit) if outfit else None, "hair": min(hair) if hair else None}


def compose_check(inputs: list[tuple[str, Any]], cutout: Any) -> dict[str, Any] | None:
    """The check `compose_match` (a warning only) for a picture combined from the person's own pictures: the clothes
    and the hair colour still look like the pictures'. None when nothing could be compared. Never breaks the step."""
    from .. import quality

    try:
        m = compose_measure(inputs, cutout)
    except Exception:  # noqa: BLE001
        return None
    if m is None:
        return None
    ratios = {"the clothes": (m["outfit"] or 0.0) / COMPOSE_OUTFIT_MAX, "the hair": (m["hair"] or 0.0) / COMPOSE_HAIR_MAX}
    changed = [k for k, v in ratios.items() if v > 1.0]
    return quality.check("compose_match", not changed, round(max(ratios.values()), 2), 1.0,
                         vars={"changed": " and ".join(changed), "outfit": None if m["outfit"] is None else round(m["outfit"], 1),
                               "hair": None if m["hair"] is None else round(m["hair"], 1)})


def _style_id(sc: StageContext) -> str:
    style = getattr(sc, "style", None) or {}
    return style.get("id") or getattr(getattr(sc, "asset", None), "style_preset", None) or ""


def light_check(cutout: Any, category: dict[str, Any] | None, style_id: str | None = LIGHT_STYLE) -> dict[str, Any] | None:
    """The readiness check `soft_light` (a warning only) for a person's cut-out, or None for anything but a person in
    the Realistic look, an unreadable picture, or one that shows too little skin to tell. Never breaks the concept step."""
    from .. import quality, readiness

    cat = category or {}
    if (cat.get("id") or "humanoid") != "humanoid" or style_id != LIGHT_STYLE:
        return None
    try:
        m = light_measure(cutout)
    except Exception:  # noqa: BLE001  a readiness extra must never break the concept step
        return None
    if m is None:
        return None
    return quality.check("soft_light", m["ratio"] >= LIGHT_RATIO_MIN, round(m["ratio"], 2), LIGHT_RATIO_MIN,
                         vars={"redraw": readiness.redraw_instruction(cat)})


async def _face_check(sc: StageContext, cutout: Path) -> dict[str, Any] | None:
    """The face is drawn (vgac/hairpic.face_check): for the looks whose face block asks for the check, a close-up of the
    head goes to the local vision model (graphs.judge, Gemma 3) on the judge's card. Never fails the picture: anything
    unexpected means no check; only a cancelled job stops it."""
    from .. import compose, hairpic
    from ..comfy import ComfyClient
    from ..graphs.judge import judge_graph

    if compose.completed(getattr(sc, "version", None)) and compose.face_matters(sc) is False:
        return None  # the drawing's own answer: the asset does not have it yet while the drawing is checked
    try:
        params = getattr(getattr(sc, "version", None), "params", None) or {}
        text = (params.get("prompt_override") or "").strip() or (getattr(sc.asset, "prompt", "") or "")
        if not hairpic.face_check_applies(text, getattr(sc, "category", None), getattr(sc, "style", None)):
            return None
        crop = await asyncio.to_thread(hairpic.head_crop, cutout)
        if crop is None:
            return None
        path = sc.dir / "face_check.png"
        await asyncio.to_thread(crop.save, path)
        instance = sc.ctx.instance if sc.ctx.instance in sc.ctx.clients else sc.settings.judge_instance
        name = await sc.stage_input(path, f"vgac_{sc.version.id[:8]}_face_check.png", instance=instance)
        sc.progress(0.97, "checking the face is drawn")
        entry = await sc.comfy(judge_graph(name, hairpic.FACE_CHECK_PROMPT, max_length=60), instance=instance, poll=1.0,
                               message="checking the face is drawn (Gemma 3)", base=0.97, span=0.02)
        answer = hairpic.parse_face_answer("\n".join(ComfyClient.texts_of(entry, "show")))
        return hairpic.face_check(answer, entry.get("elapsed_seconds"))
    except Exception as e:  # noqa: BLE001  a readiness extra must never break the concept step
        if type(e).__name__ == "JobCancelled":
            raise
        return None


async def judge(sc: StageContext) -> None:
    """Recompute checks (POST judge mode=metrics): the readiness checks from the stored cutout."""
    await readiness_judge(sc)


async def upload(sc: StageContext, params: dict[str, Any], view: str | None = None) -> None:
    """A concept made from the person's own picture (files.image written by the upload endpoint): the same cutout
    the painted pictures get, then the readiness checks."""
    image = sc.file("image")
    if image is None:
        raise FileNotFoundError("the uploaded picture is missing")
    if not sc.version.params.get("source"):
        sc.set_params(source="upload")
    sc.set_metrics(source=sc.version.params.get("source"), models=list(sc.models_used.values()))
    await _cutout(sc, image)


# "Upscale it" (the detail_size check): the picture made bigger with a learned upscaler so the subject is about
# readiness.UPSCALE_TARGET_PX tall. Photos and the Realistic look use 4xRealWebPhoto v4 (Phhofm, CC BY 4.0, made for
# real phone and web photos with their noise and compression); painted and drawn looks use Real-ESRGAN x2plus (BSD).
UPSCALE_PHOTO_MODEL = "4xRealWebPhoto_v4_dat2.pth"
UPSCALE_ART_MODEL = "RealESRGAN_x2plus.pth"
UPSCALE_MAX_FACTOR = 4.0
UPSCALE_MAX_SIDE = 4096


def upscale_plan(size: tuple[int, int], subject_px: float | None, photo: bool) -> dict[str, Any]:
    """The factor and output size for an upscale: enough for the subject to reach the target, at least 1.25 times,
    at most UPSCALE_MAX_FACTOR and UPSCALE_MAX_SIDE on the longer side."""
    from ..readiness import UPSCALE_TARGET_PX

    w, h = size
    want = UPSCALE_TARGET_PX / float(subject_px) if subject_px else UPSCALE_TARGET_PX / float(max(w, h))
    factor = max(1.25, min(UPSCALE_MAX_FACTOR, want))
    factor = min(factor, UPSCALE_MAX_SIDE / float(max(w, h)))
    return {"factor": round(factor, 3), "width": int(round(w * factor)), "height": int(round(h * factor)),
            "model": UPSCALE_PHOTO_MODEL if photo else UPSCALE_ART_MODEL}


def upscale_graph(image_name: str, model: str, width: int, height: int, prefix: str) -> dict[str, Any]:
    return {
        "img": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "um": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": model}},
        "up": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["um", 0], "image": ["img", 0]}},
        "fit": {"class_type": "ImageScale", "inputs": {"image": ["up", 0], "upscale_method": "lanczos", "width": width, "height": height, "crop": "disabled"}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["fit", 0], "filename_prefix": prefix}},
    }


async def upscale(sc: StageContext, params: dict[str, Any]) -> None:
    """A bigger copy of the parent concept's picture, then the same cutout and checks as an uploaded picture."""
    from PIL import Image

    from .. import library

    parent = sc.parent
    if parent is None:
        raise ValueError("upscaling needs the picture to upscale")
    src = library.version_file(parent, "image", sc.settings)
    if src is None:
        raise FileNotFoundError("the picture to upscale is missing")
    checks = {c.get("name"): c for c in (parent.metrics or {}).get("checks") or []}
    subject = (checks.get("detail_size") or checks.get("big_enough") or {}).get("value")
    with Image.open(src) as im:
        size = im.size
    photo = sc.asset.style_preset == "realistic_pbr" or parent.params.get("source") in ("upload", "upload_edit")
    plan = upscale_plan(size, float(subject) if subject else None, photo)
    source = "upload_edit" if parent.params.get("source") in ("upload", "upload_edit", None) else parent.params.get("source")
    sc.set_params(**{**redo.for_run(sc, {}), "source": source, "upscaled_from": parent.id, "upscale_model": plan["model"],
                     "upscale_factor": plan["factor"], "upload_size": [plan["width"], plan["height"]]})
    sc.use_model("upscale_photo" if photo else "upscale_art")
    name = await sc.stage_input(src, f"vgac_{sc.version.id[:8]}_upscale_src.png")
    entry = await sc.comfy(upscale_graph(name, plan["model"], plan["width"], plan["height"], sc.prefix("upscale")),
                           message=f"upscaling {plan['factor']:.2f} times", base=0.05, span=0.6)
    image = await sc.download_image(entry, "save", sc.dir / "image.png")
    sc.register("image", image)
    sc.set_metrics(source=source, upscale={**plan, "from_size": list(size), "subject_before": subject},
                   elapsed_seconds=entry.get("elapsed_seconds"))
    await _cutout(sc, Path(image))


async def run(sc: StageContext, params: dict[str, Any]) -> None:
    await _generate(sc, params)


def refine_own_choices(params: dict[str, Any]) -> dict[str, Any]:
    """The refine's own LoRA choice: the request's `edit_addons`, or None when it sent none. Written over the parent's
    value, so a refine of a combined picture never shows a choice that did not draw it. The record of what was applied is
    written by picture_loras.edit_loras in this run."""
    return {"edit_addons": params.get("edit_addons"), "edit_addons_applied": None,
            "edit_addons_by_default": params.get("edit_addons_by_default") or []}


async def refine(sc: StageContext, instruction: str, view: str | None, mask_png: Path | None, params: dict[str, Any]) -> None:
    parent = sc.parent
    if parent is None or not parent.files.get("image"):
        raise ValueError("refine needs a parent concept version with an image")
    from .. import library

    src = library.version_file(parent, "image", sc.settings)
    if src is None:
        raise FileNotFoundError("parent image missing on disk")
    seed = int(params.get("seed") or random_seed())
    # An edit of the person's own picture is no longer their picture as it came, but still not a painted one.
    source = "upload_edit" if parent.params.get("source") in ("upload", "upload_edit") else parent.params.get("source")
    if source == "compose":
        source = "compose_edit"  # its folder has no source pictures, so a fine-tune of it keeps its picture
    sc.set_params(**{**redo.for_run(sc, {}), **params, **refine_own_choices(params), "seed": seed,
                     "instruction": instruction, "refine_of": parent.id, "source": source})
    sc.use_model("qwen_edit")
    sc.use_model("qwen_lightning_lora")
    name = await sc.stage_input(src, f"vgac_{sc.version.id[:8]}_refine_src.png")
    # EXPERIMENTAL: a reference picture (files.reference, written by the refine endpoint) as Picture 2.
    ref = sc.file("reference")
    ref_name = await sc.stage_input(ref, f"vgac_{sc.version.id[:8]}_refine_ref.png") if ref is not None else None
    if ref_name:
        sc.set_params(reference_experimental=True)
    # The person's own LoRAs for this refine only: the request's choice (never the parent's, which the job does not carry).
    loras = await edit_loras(sc, "edit_addons", params)
    # "Redraw it ready for 3D" (readiness.HUMANOID_REDRAW) is guarded (WP-09): a redraw that adds or takes off clothing is
    # drawn again with a new seed, and when every try is refused the last is kept with a redraw_guard warning.
    # UNTESTED ON A CARD.
    from .. import buildpose, readiness

    person = None
    if mask_png is None and readiness.is_humanoid_redraw(instruction) and ref_name is None:
        person = library.version_file(parent, "cutout", sc.settings)
    tries = 1
    if person is not None:
        from .turnaround import POSE_GUARD_RETRIES

        tries += POSE_GUARD_RETRIES
    guard: dict[str, Any] | None = None
    used = 0
    for n in range(tries):
        if n:
            seed = random_seed()
            sc.set_params(seed=seed)
        try:
            entry = await sc.comfy(edit_graph(name, redraw_words(sc, instruction), seed, sc.prefix("edit"), reference_name=ref_name, loras=loras),
                                   message="instruction edit" + (" with a reference picture" if ref_name else "") + (", another try" if n else ""),
                                   base=0.05, span=0.6)
            # A guarded redraw's tries are kept apart; the last good one becomes image.png below.
            dest = sc.dir / ("edit_raw.png" if mask_png else f"redraw_try_{n + 1}.png" if person is not None else "image.png")
            got = await sc.download_image(entry, "save", dest)
            if person is None:
                edited = got
                break
            cut = await sc.cutout(Path(got), "guard_cutout")
            verdict = await asyncio.to_thread(buildpose.guard, Path(person), Path(cut["cutout"]), True)
        except Exception as e:  # noqa: BLE001  (a failed reroll keeps the try before it; a failed first try fails the step)
            if n == 0 or type(e).__name__ == "JobCancelled":
                raise
            break
        edited, guard, used = got, verdict, n + 1
        if guard["ok"]:
            break
    if person is not None:
        import shutil

        shutil.copyfile(edited, sc.dir / "image.png")
        edited = sc.dir / "image.png"
    if guard is not None:
        sc.set_metrics(redraw_guard={"tries": used, "ok": guard["ok"], "reasons": guard["reasons"],
                                     "not_compared": guard["not_compared"], "measures": guard.get("measures")})
    if mask_png is not None:
        sc.register("edit_raw", edited)
        edited = apply_mask(src, edited, mask_png, sc.dir / "image.png")
    sc.register("image", edited)
    sc.set_metrics(seed=seed, model="qwen_edit", instruction=instruction, elapsed_seconds=entry.get("elapsed_seconds"))
    await _cutout(sc, Path(edited))


def _has_compose_pictures(sc: StageContext) -> bool:
    """Whether the parent's own folder holds the first picture a combine was made from."""
    from .. import library

    return library.version_file(sc.parent, "compose_1", sc.settings) is not None


async def adjust(sc: StageContext, params: dict[str, Any]) -> None:
    from .. import compose

    parent = sc.parent
    if compose.drawn(parent):
        # A drawing from the person's picture is drawn again from that picture (Draw it again), never fine-tuned.
        from .. import guidance

        raise ValueError(guidance.PARTIAL_NO_FINE_TUNE)
    source = (parent.params or {}).get("source") if parent is not None else None
    if source in ("compose", "compose_edit") and params.get("prompt_override"):
        # Other words would paint over the person's pictures; the autopilot's Fix path does not pass through main.py.
        from .. import compose

        raise ValueError(compose.YOUR_OWN)
    if source == "compose" and _has_compose_pictures(sc):
        # Fine-tune of a picture combined from the person's pictures (feature photos): combine the same pictures again.
        from .. import compose

        await compose.adjust(sc, params)
        return
    if source in ("upload", "upload_edit", "compose", "compose_edit") and not params.get("prompt_override"):
        # Fine-tune on the person's own picture, an edit of it, or a combined picture whose source pictures are not in
        # its folder (an edit or an upscale of it) keeps the picture: copy it and cut it out again, never paint over it.
        from .. import library

        src = library.version_file(parent, "image", sc.settings)
        if src is None:
            raise FileNotFoundError("the uploaded picture is missing")
        sc.set_params(**{**redo.for_run(sc, {}), **params})
        sc.register("image", sc.copy_in(src, "image.png"))
        await upload(sc, params)
        return
    merged = {**redo.for_run(sc, {}), **params}
    merged.pop("prompt", None)
    merged.pop("addons_applied", None)
    await _generate(sc, merged)
