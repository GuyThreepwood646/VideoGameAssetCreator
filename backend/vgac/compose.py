"""Feature photos: one first picture combined from the person's own pictures of a face, a body, an outfit or anything
else, given in the New asset form (POST /api/projects/{pid}/assets with `features`; main.create_asset calls `start`).

Each picture goes through uploads.py (the same checks as every own picture) and is written into the new concept
version's folder as files.compose_1 .. compose_N. With "A picture I have" the person's main picture comes first, in the
role "character" (the whole character, except what the feature photos replace). One job (op "compose",
stages/__init__.py) then asks Qwen-Image-Edit (graphs.qwen_edit.compose_graph) for one new full-body picture: the face
from the face picture, the build from the body picture, the clothes from the outfit picture, drawn in the project's look
(the style lock's prompt block and the category's pose block, through stages/concept.build_prompt; not its palette or
hair rule, so the clothes and the hair stay as in the pictures) on a plain background, standing the way the later steps
want. All the pictures make ONE step 1 picture (one version, one job). It is a normal concept version
(params.source = "compose"): cut out and checked like a painted picture, so nothing after step 1 changes; Fine-tune
combines the same pictures again (`adjust`).

For a human character the first face picture is also kept as the asset's own face close-up (library.own_face_closeup,
the step 4 face pass), so the sharper face is used where it matters most. With "A picture I have" and only face
pictures, nothing is redrawn: the person's picture is step 1 as it came and the face goes to the close-up only.

The words of the instruction depend on what is combined (`is_person`: the category's yaml gives it a head of hair). A
person's keep the hair and the clothes; anything else is asked for as one whole thing of its category's noun, with no
word of a person.

The edit model reads at most three pictures (COMPOSE_MAX). With more, the first two (in role order: character, face,
body, outfit, other) go in on their own and the rest are laid side by side on one sheet as the third picture; the
prompt says so and the version records it (metrics.compose).

A step 1 picture drawn from the person's one picture (vgac/partial.py: the whole thing from part of it, or the whole picture
changed as asked) is the same job with one picture and a mark, metrics.drawn {for, replaces, applied, answers, shows,
category, guide}, written when the version is made. `_complete` draws it; the answers reach the asset only when the drawing
succeeds and is kept (`after_drawing`, and pipeline.select through `apply`); `draw` is the one way a drawing is started
again.
"""

from __future__ import annotations

import shutil
from typing import Any

from fastapi import HTTPException
from PIL import Image
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from . import guidance, library, partial, people, pipeline, redo, reference, uploads
from .config import get_settings
from .db import Asset, Version, job_to_dict, version_to_dict
from .graphs.qwen_edit import COMPOSE_MAX, compose_graph, meaning_graph, understood_graph
from .own_images import FACE_CLOSEUP_CATEGORIES, FORM, decode_or_400, image_field, save_face_closeup

# The roles a feature photo can have; "character" is only the main picture of "A picture I have".
FEATURE_ROLES = ("face", "body", "outfit", "other")
ROLES = ("character", *FEATURE_ROLES)
# What the painter takes from each kind of picture of a person.
ROLE_WORDS = {
    "character": "the whole character, except what the other pictures replace",
    "face": "the face, the head and the hair",
    "body": "the body: its build, height and proportions",
    "outfit": "the clothes, armour and gear",
    "other": "the details it shows",
}
# The same for anything that is not a person; {noun} is the category's own noun. A creature has a head to take a face
# from, a thing has a front.
OTHER_ROLE_WORDS = {
    "character": "the whole {noun}, except what the other pictures replace",
    "face": "the front",
    "body": ROLE_WORDS["body"],
    "outfit": "the outer parts, fittings and gear",
    "other": ROLE_WORDS["other"],
}
CREATURE_FACE = "the face and the head"
PICTURES_MAX = 6
CLOSEUP_MIN = 128  # the smallest side own_images.upload_face_closeup takes
SHEET_CELL = 512
SHEET_BG = (235, 235, 235)
NO_CATEGORY = ("material", "environment", "foliage")


class CropIn(BaseModel):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: int = Field(gt=0)
    h: int = Field(gt=0)


class FeatureIn(BaseModel):
    role: str = "other"
    image: str = image_field(min_length=1)
    note: str | None = Field(default=None, max_length=200)
    # The box round the person the form suggested or the person set (people.py), in the picture's own pixels. The picture
    # is cut to it before anything is drawn. Absent: the whole photo.
    crop: CropIn | None = None
    # How many people the form found in the picture (0 when none or not looked for). With the whole photo and more than
    # one, the version records that the other people may be on the character.
    people_found: int = Field(default=0, ge=0, le=people.MAX_PEOPLE)


def ordered(roles: list[dict[str, Any]]) -> list[int]:
    """The pictures' indexes in role order (face, body, outfit, other), keeping the person's order within a role."""
    return sorted(range(len(roles)), key=lambda i: (ROLES.index(roles[i]["role"]) if roles[i]["role"] in ROLES else len(ROLES), i))


def plan_inputs(roles: list[dict[str, Any]]) -> list[list[int]]:
    """Which pictures go into each of the edit model's (at most three) inputs: one picture each, or with more than
    three, the first two on their own and the rest together on one sheet."""
    order = ordered(roles)
    if len(order) <= COMPOSE_MAX:
        return [[i] for i in order]
    return [[order[0]], [order[1]], order[2:]]


def is_person(category: dict[str, Any]) -> bool:
    """Whether what is combined is a person: the category's yaml gives it a head of hair. A creature has fur or none
    named, and a thing has no hair key."""
    return category.get("hair") == "head"


def category_noun(category: dict[str, Any]) -> str:
    return reference.CATEGORY_NOUNS.get(category.get("id")) or str(category.get("label") or category.get("id")).lower()


def role_words(category: dict[str, Any]) -> dict[str, str]:
    """ROLE_WORDS as they read for this category."""
    if is_person(category):
        return ROLE_WORDS
    words = {k: v.format(noun=category_noun(category)) for k, v in OTHER_ROLE_WORDS.items()}
    if category.get("hair"):
        words["face"] = CREATURE_FACE
    return words


def _what(r: dict[str, Any], by_role: dict[str, str]) -> str:
    words = by_role.get(r["role"], by_role["other"])
    note = (r.get("note") or "").strip().rstrip(".")
    return f"{words} ({note})" if note else words


def compose_prompt(roles: list[dict[str, Any]], plan: list[list[int]], look_prompt: str,
                   category: dict[str, Any]) -> str:
    """The instruction: what to take from which picture, then the asset's own prompt with the look (build_prompt)."""
    person, by_role = is_person(category), role_words(category)
    noun = category_noun(category)
    if person:
        opening = "Draw one new full-body picture of a single character that combines these pictures."
        same = ("It is the same one person or creature throughout. Keep the hair (its colour, length and style) and "
                "the clothes exactly as the pictures show them, with the same colours.")
    else:
        opening = f"Draw one new picture of one whole {noun} that combines these pictures."
        same = (f"It is the same one {noun} throughout. Keep its shape, colours, surfaces and markings exactly as the "
                "pictures show them.")
    lines = [opening]
    for n, group in enumerate(plan, start=1):
        if len(group) == 1:
            lines.append(f"Take {_what(roles[group[0]], by_role)} from Picture {n}.")
        else:
            parts = "; ".join(f"picture {k} on it, from the left: {_what(roles[i], by_role)}" for k, i in enumerate(group, start=1))
            lines.append(f"Picture {n} is a sheet of {len(group)} pictures side by side. Take from it: {parts}.")
    lines.append(f"{same} Do not copy the pictures' backgrounds, poses, lighting or camera angles; the next sentences "
                 "only set how it is drawn and posed.")
    lines.append(look_prompt.strip())
    lines.append("Plain light grey background with nothing else in the picture.")
    return " ".join(x for x in lines if x)


def sheet(images: list[Image.Image], cell: int = SHEET_CELL) -> Image.Image:
    """Pictures side by side on plain grey, each fitted into a cell x cell square."""
    out = Image.new("RGB", (cell * len(images), cell), SHEET_BG)
    for k, im in enumerate(images):
        im = uploads.flatten(im) if im.mode == "RGBA" else im.convert("RGB")
        im.thumbnail((cell, cell), Image.LANCZOS)
        out.paste(im, (k * cell + (cell - im.width) // 2, (cell - im.height) // 2))
    return out


# --- the job (op "compose" on a concept version) ---------------------------------------------------------------------


async def run(sc, params: dict[str, Any]) -> None:
    """Draw the combined picture from files.compose_1..N, then the cutout and readiness checks of step 1."""
    from .stages import concept
    from .stages.base import random_seed
    from .stages.picture_loras import edit_loras

    p = {**(sc.version.params or {}), **(params or {})}
    roles = list(p.get("compose_roles") or [])
    if not roles:
        raise ValueError("no pictures to combine")
    paths = []
    for i in range(len(roles)):
        f = sc.file(f"compose_{i + 1}")
        if f is None:
            raise FileNotFoundError(f"picture {i + 1} to combine is missing")
        paths.append(f)
    if mark(sc.version).get("shows"):
        await _complete(sc, p, paths[0])
        return
    plan = plan_inputs(roles)
    seed = int(p.get("seed") or random_seed())
    width = int(p.get("width") or 1024)
    height = int(p.get("height") or 1024)
    words = (p.get("words") or "").strip()
    # The look sets how it is drawn, not what the person wears or how the hair is done: no palette sentence and no hair
    # rule here (the palette repainted the outfit and the hair rule tied the hair back in the one stored composed run).
    look = concept.build_prompt(sc, {**p, "prompt_override": words or None, "palette_block": False, "hair_block": False})
    prompt = compose_prompt(roles, plan, look, sc.category)
    sc.set_params(seed=seed, width=width, height=height, prompt=prompt, model="qwen_edit", source="compose")
    sc.use_model("qwen_edit")
    sc.use_model("qwen_lightning_lora")
    names = []
    for n, group in enumerate(plan, start=1):
        if len(group) == 1:
            src = paths[group[0]]
        else:
            src = sc.dir / "compose_sheet.png"
            sheet([Image.open(paths[i]) for i in group]).save(src)
            sc.register("compose_sheet", src)
        names.append(await sc.stage_input(src, f"vgac_{sc.version.id[:8]}_compose_{n}.png"))
    # The person's own LoRAs for combining (edit_addons): checked on every card before the job; a later adjust carries them.
    loras = await edit_loras(sc, "edit_addons", p)
    sc.progress(0.05, "combining your pictures")
    entry = await sc.comfy(compose_graph(names, prompt, seed, sc.prefix("compose"), width=width, height=height, loras=loras),
                           message=f"combining {len(roles)} picture{'s' if len(roles) > 1 else ''}", base=0.05, span=0.6)
    image = await sc.download_image(entry, "save", sc.dir / "image.png")
    sc.register("image", image)
    sc.set_metrics(seed=seed, model="qwen_edit", source="compose", elapsed_seconds=entry.get("elapsed_seconds"),
                   prompt_id=entry.get("prompt_id"), prompt_final=prompt, models=list(sc.models_used.values()),
                   compose={"pictures": len(roles), "inputs": [[roles[i]["role"] for i in g] for g in plan],
                            "sheet": any(len(g) > 1 for g in plan),
                            "crops": [r.get("crop") for r in roles], "whole_with_others": [bool(r.get("whole_with_others")) for r in roles]})
    await concept._cutout(sc, image)


# --- hover pads in place of wheels (the pads edit) ------------------------------------------------------------------

# The one edit that takes a vehicle's wheels off, closes its sides and puts hover pads under it. Exact words of the card
# trial that left no wheels on 28 edited pictures; do not reword. It says "built without wheels" once, because lists of
# closed panels without it kept the wheels, and otherwise describes the sides that are wanted. It names the front, because
# wordings that described a hull swallowed bumper, grille and lamps, and it never says stripes, because that word drew
# some. It is sent alone and as it is: never with the project's rules, look words or light words. {n} is one plain word
# (declared_parts.gear_noun).
HOVER = ("Change Picture 1: the {n} is now a hover {n} that was built without wheels. Its doors and painted side panels "
         "simply continue, flush and unbroken, through the places where wheels would be, down to one straight lower edge "
         "level with the bottom of the bumpers. Four flat, level, round metal hover pads, one under each corner, are joined "
         "to the underside by short struts and glow softly underneath. The {n} floats well above the floor on them, with a "
         "clear gap under it. Picture 2 only shows what such closed sides and pads look like; nothing else is taken from it. "
         "Everything else in Picture 1 stays exactly the same: the front with its grille, lamps and bumper, the windows, the "
         "paint, every colour and marking and nothing added to them, the art style, the view, the size and the position, "
         "plain light grey background.")
# A grey clay hover van, our own picture, shown to the editor for its meaning only (graphs.qwen_edit.meaning_graph): with
# it the wheel wells closed more often, and its shape and colour never showed up in a picture.
HOVER_DEMO = "hover_demo.png"


def edit_size(width: int, height: int) -> tuple[int, int]:
    """The same shape at about 1024 x 1024 pixels of area, each side rounded to 16: the size every trial edit was made at."""
    scale = (1024 * 1024 / max(1, width * height)) ** 0.5
    return max(16, round(width * scale / 16) * 16), max(16, round(height * scale / 16) * 16)


async def hover_pass(sc, src, prompt: str, seed: int, dest, width: int = 1024, height: int = 1024,
                     loras: list[dict[str, Any]] | None = None, base: float = 0.35, span: float = 0.3):
    """The pads edit of `src` (a drawing's raw picture), saved as `dest`: Picture 1 is `src`, Picture 2 the demo picture,
    understood only. Writes metrics.hover_edit {prompt, prompt_id, elapsed_seconds} and the two models used. Nothing is
    caught here: a failed edit fails the job, so wheels are never shipped without a word."""
    from .config import DATA_DIR

    tag = sc.version.id[:8]
    image = await sc.stage_input(src, f"vgac_{tag}_hover_src.png")
    shown = await sc.stage_input(DATA_DIR / HOVER_DEMO, f"vgac_{tag}_hover_demo.png")
    sc.use_model("qwen_edit")
    sc.use_model("qwen_lightning_lora")
    graph = meaning_graph(image, shown, prompt, seed, sc.prefix("hover"), width=width, height=height, loras=loras)
    entry = await sc.comfy(graph, message="putting the hover pads on", base=base, span=span)
    out = await sc.download_image(entry, "save", dest)
    sc.set_metrics(hover_edit={"prompt": graph["pos"]["inputs"]["prompt"], "prompt_id": entry.get("prompt_id"),
                               "elapsed_seconds": entry.get("elapsed_seconds")})
    return out


async def _complete(sc, p: dict[str, Any], original) -> None:
    """Draw the step 1 picture the mark asks for from the person's one picture: the whole thing from a part (a person to
    the app's stick figure), or the whole picture changed as asked. Then the cut-out, which must have kept the drawing,
    on plain grey as image.png, and for a person's part the face of the given picture kept as face_crop (only the guide of
    the step 4 close-up)."""
    from . import pose_control
    from .graphs.qwen_edit import edit_graph
    from .stages import concept
    from .stages.base import random_seed
    from .stages.picture_loras import edit_loras

    m = mark(sc.version)
    if m.get("category") != sc.asset.category:
        raise ValueError(guidance.PARTIAL_KIND_CHANGED)
    given = m.get("answers") or {}
    build = given.get("build") or {}
    part = partial.drawn_anew(build)  # a part or a drawing: a new picture on the category's canvas
    seed = int(p.get("seed") or random_seed())
    if part:
        width, height = partial.size(sc.asset.category)
    else:
        with Image.open(original) as im:
            width, height = edit_size(*im.size)
    tag = sc.version.id[:8]
    names = [await sc.stage_input(original, f"vgac_{tag}_compose_1.png")]
    guide = part and bool(m.get("guide"))
    if guide:
        g = sc.dir / "compose_guide.png"
        pose_control.skeleton(width, height).save(g)
        sc.register("compose_guide", g)
        names.append(await sc.stage_input(g, f"vgac_{tag}_compose_guide.png"))
    # Demo pictures, understood only, after the pictures drawn from; the encoder takes three pictures in all.
    from .config import DATA_DIR

    shown_files = [DATA_DIR / d["picture"] for d in partial.mark_demos(sc, m)][:COMPOSE_MAX - len(names)] if part else []
    shown = [await sc.stage_input(f, f"vgac_{tag}_demo_{i + 1}.png") for i, f in enumerate(shown_files)]
    prompt = partial.prompt(sc, m, p.get("words"), len(names) if guide else None, len(shown))
    sc.set_params(seed=seed, width=width, height=height, prompt=prompt, model="qwen_edit", source="compose")
    sc.use_model("qwen_edit")
    sc.use_model("qwen_lightning_lora")
    loras = await edit_loras(sc, "edit_addons", p)
    if build.get("drawing"):
        message = "drawing a finished picture from your drawing"
    else:
        message = "drawing the whole thing from your picture" if part else "changing your picture as you asked"
    sc.progress(0.05, message)
    if shown:
        graph = understood_graph(names, shown, prompt, seed, sc.prefix("compose"), width=width, height=height, loras=loras)
    elif part:
        graph = compose_graph(names, prompt, seed, sc.prefix("compose"), width=width, height=height, loras=loras)
    else:
        graph = edit_graph(names[0], prompt, seed, sc.prefix("compose"), width=width, height=height, loras=loras)
    entry = await sc.comfy(graph, message=message, base=0.05, span=0.6)
    drawn_png = await sc.download_image(entry, "save", sc.dir / "drawn.png")
    sc.register("drawn", drawn_png)
    roles = list(p.get("compose_roles") or [])[:1]
    sc.set_metrics(seed=seed, model="qwen_edit", source="compose", elapsed_seconds=entry.get("elapsed_seconds"),
                   prompt_id=entry.get("prompt_id"), prompt_final=prompt, models=list(sc.models_used.values()),
                   compose={"pictures": 1, "inputs": [[r["role"] for r in roles]], "sheet": False,
                            "crops": [r.get("crop") for r in roles],
                            "whole_with_others": [bool(r.get("whole_with_others")) for r in roles]})
    await concept._cutout(sc, drawn_png)
    cut = sc.file("cutout")
    if cut is None or not partial.cut_ok(cut, guide):
        raise ValueError(guidance.PARTIAL_NOT_CUT)
    with Image.open(cut) as c:
        image = uploads.save_png(uploads.flatten(c.copy()), sc.dir, "image.png")
    sc.register("image", image)
    # The face of a photograph guides the step 4 close-up; a drawing's face is drawn anew, so none is kept.
    if (part and not build.get("drawing") and sc.asset.category == "humanoid" and roles and roles[0].get("role") == "character"
            and partial.head_shown(sc.asset.prompt, given.get("face_matters"))):
        with Image.open(original) as im:
            rgb = im.convert("RGB")
        box = partial.face_box(rgb)
        if box is not None:
            sc.register("face_crop", uploads.save_png(rgb.crop(box), sc.dir, "face_crop.png"))


async def adjust(sc, params: dict[str, Any]) -> None:
    """Fine-tune of a combined picture: the same pictures again (copied from the parent) with the changed settings."""
    parent = sc.parent
    if drawn(parent):
        raise ValueError(guidance.PARTIAL_NO_FINE_TUNE)
    roles = list((parent.params or {}).get("compose_roles") or [])
    for i in range(len(roles)):
        src = library.version_file(parent, f"compose_{i + 1}", sc.settings)
        if src is None:
            raise FileNotFoundError(f"picture {i + 1} to combine is missing")
        sc.register(f"compose_{i + 1}", sc.copy_in(src, f"compose_{i + 1}.png"))
    merged = {**redo.for_run(sc, {}), **(params or {})}
    merged.pop("prompt", None)
    if "seed" not in (params or {}):
        merged.pop("seed", None)
    sc.set_params(**merged)
    await run(sc, merged)


# --- from the New asset form ------------------------------------------------------------------------------------------


Checked = list[tuple[dict[str, Any], Image.Image]]


def check(category: str, features: list[FeatureIn]) -> Checked:
    """The feature photos decoded and checked before the asset is made: [({role, note}, picture)]. 400 for an unknown
    role, an unreadable picture or a kind of asset nothing is drawn for."""
    if not features:
        return []
    if category in NO_CATEGORY:
        raise HTTPException(400, "Feature photos work for characters, creatures and props, not for this kind of asset.")
    out: Checked = []
    for k, pic in enumerate(features, start=1):
        if pic.role not in FEATURE_ROLES:
            raise HTTPException(400, f"feature photo {k}: role must be one of {list(FEATURE_ROLES)}")
        img = decode_or_400(pic.image, f"{pic.role} picture")
        rec: dict[str, Any] = {"role": pic.role, "note": (pic.note or "").strip() or None, "cropped": False, "crop": None,
                               "people_found": pic.people_found, "whole_with_others": False}
        if pic.crop is not None:
            box = people.clamp_box(pic.crop.model_dump(), *img.size)
            if box is None:
                raise HTTPException(400, f"feature photo {k}: the box is outside the picture or too small")
            img = img.crop((box["x"], box["y"], box["x"] + box["w"], box["y"] + box["h"]))
            rec.update(cropped=True, crop=[box["x"], box["y"], box["w"], box["h"]])
        elif pic.people_found > 1:
            rec["whole_with_others"] = True
        out.append((rec, img))
    return out


def keep_face_closeup(a: Asset, features: Checked) -> bool:
    """The first face picture big enough becomes the asset's own face close-up (human characters only)."""
    if a.category not in FACE_CLOSEUP_CATEGORIES:
        return False
    for role, img in features:
        if role["role"] == "face" and min(img.size) >= CLOSEUP_MIN:
            save_face_closeup(a, img, FORM)
            return True
    return False


def face_closeup_too_small(a: Asset, features: Checked) -> bool:
    """Whether a human character's face photos are all too small to be kept for the step 4 face pass."""
    faces = [img for role, img in features if role["role"] == "face"]
    return a.category in FACE_CLOSEUP_CATEGORIES and bool(faces) and all(min(img.size) < CLOSEUP_MIN for img in faces)


def needs_drawing(features: Checked, picture: Image.Image | None) -> bool:
    """Whether step 1 is drawn from the pictures: always from a description, and from the person's own picture only
    when a feature photo other than a face is given (a face alone goes to the close-up; the picture stays as it came)."""
    if not features:
        return False
    return picture is None or any(r["role"] != "face" for r, _ in features)


def _register(db: Session, v: Version, key: str, path) -> None:
    library.register_file(v, key, path, get_settings())
    db.add(v)
    db.commit()


YOUR_OWN = ("This is your own picture, so there is nothing to draw again from it. Add another picture, change this one under "
            "\"Describe the change\", or use \"Draw a new step 1 picture\" to paint one from the description.")


def repeat(db: Session, a: Asset, v: Any) -> list[dict[str, Any]] | None:
    """Try again on a step 1 picture made of the person's own pictures: a combined one is combined again from the same
    pictures; their own picture is refused. None for a picture the app painted (also one made bigger), which Try again
    paints again."""
    from .db import Version
    from .stages.base import random_seed

    seen: set[str] = set()
    while (origin := (v.params or {}).get("upscaled_from")) and origin not in seen and db.get(Version, origin) is not None:
        seen.add(origin)
        v = db.get(Version, origin)
    source = (v.params or {}).get("source")
    found = origin_of(db, v)
    if found is not None and drawn(found):
        refuse(db, a)
        newest = answers(a)
        if newest is None:
            raise pipeline.Conflict(guidance.PARTIAL_OTHER_KIND)
        roles, files = originals(db, v)
        if len(files) != 1:
            raise pipeline.Conflict(guidance.PARTIAL_SEVERAL)
        with Image.open(files[0]) as im:
            picture = im.copy()
        return [draw(db, a, picture, roles[0], newest, None)]
    if source in ("upload", "upload_edit", "from_model"):
        raise pipeline.Conflict(YOUR_OWN)
    if source not in ("compose", "compose_edit"):
        return None
    while v is not None and (v.params or {}).get("source") != "compose":
        v = db.get(Version, v.parent_version_id) if v.parent_version_id else None
    paths = [library.version_file(v, f"compose_{i}") for i in range(1, len((v.params or {}).get("compose_roles") or []) + 1)] if v else []
    if not paths or any(p is None for p in paths):
        raise pipeline.Conflict("The pictures this one was combined from are no longer in the library, so it cannot be combined again.")
    again = {k: v.params[k] for k in ("source", "compose_roles", "words", "readiness_block", "edit_addons",
                                      "edit_addons_by_default") if k in v.params}
    new = pipeline.new_version(db, a, "concept", None, {**again, "seed": random_seed()})
    folder = library.version_dir(a, new, get_settings())
    for i, path in enumerate(paths, start=1):
        _register(db, new, f"compose_{i}", shutil.copy2(path, folder / f"compose_{i}.png"))
    job = pipeline.submit(db, a, new, "compose", {"params": {}})
    db.refresh(new)
    return [{"job": job_to_dict(job), "version": version_to_dict(new)}]


def start(db: Session, a: Asset, features: Checked, picture: Image.Image | None, seed: int | None = None,
          edit_addons: dict[str, str] | None = None, answers: dict[str, Any] | None = None, replaces: str = "",
          applied: bool = False, role: dict[str, Any] | None = None) -> dict[str, Any]:
    """The one step 1 picture combined from the feature photos (the person's main picture first, as "character"):
    {job, version}. The asset's description gives the words; `edit_addons` is the person's LoRAs for combining.
    With `answers` (a drawing from the one picture, partial.py) the version gets its mark before the job is queued, and
    the words are the person's own words for that drawing; `role` keeps the picture's role (a lone face photo)."""
    from .stages.base import random_seed

    if edit_addons is None:
        # Nothing chosen: your LoRAs that start on for combined photos of this kind of asset (lora_defaults.py).
        from . import lora_defaults

        edit_addons = lora_defaults.defaults_for("edit_addons", a.category) or None
        by_default = list(edit_addons or {})
    else:
        by_default = []
    first_role = dict(role) if role else {"role": "character", "note": None}
    pairs = ([(first_role, picture)] if picture is not None else []) + list(features)
    roles = [r for r, _ in pairs]
    words = (a.prompt or "").strip() or None
    build = (answers or {}).get("build")
    if build:
        words = partial.own_words(a, build) or None
    v = pipeline.new_version(db, a, "concept", None, {"source": "compose", "compose_roles": roles, "words": words,
                                                       "seed": int(seed if seed is not None else random_seed()),
                                                       "readiness_block": True,
                                                       **({"edit_addons": edit_addons} if edit_addons else {}),
                                                       **({"edit_addons_by_default": by_default} if by_default else {})})
    if answers is not None:
        drawn_mark = {"for": v.id, "replaces": replaces, "applied": applied, "answers": dict(answers)}
        if build:
            drawn_mark.update(shows=build["shows"], drawing=bool(build.get("drawing")), category=a.category,
                              guide=partial.guide_for(a.category, build))
        library.update_metrics(v, drawn=drawn_mark)
        db.commit()
    folder = library.version_dir(a, v, get_settings())
    for i, (_, img) in enumerate(pairs, start=1):
        _register(db, v, f"compose_{i}", uploads.save_png(uploads.flatten(img) if img.mode == "RGBA" else img, folder, f"compose_{i}.png"))
    job = pipeline.submit(db, a, v, "compose", {"params": {}})
    db.refresh(v)
    return {"job": job_to_dict(job), "version": version_to_dict(v)}


# --- a step 1 picture drawn from the person's one picture (partial.py) ---------------------------------------------------

ANSWER_KEYS = ("build", "movement", "face_matters", "wears_armour")
DRAWN_KINDS = ("concept.compose", "concept.upload")


def mark(v: Any) -> dict[str, Any]:
    """The version's metrics.drawn: what was asked of a drawing from the person's one picture, or of using it as it is."""
    return dict(((getattr(v, "metrics", None) or {}).get("drawn")) or {})


def drawn(v: Any) -> bool:
    """A picture drawn from the person's one picture, or a copy of one (a variant)."""
    return bool(mark(v).get("shows"))


def completed(v: Any) -> bool:
    """Drawn, and this very version is the drawing (not a variant's copy of it)."""
    m = mark(v)
    return bool(m.get("shows")) and m.get("for") == getattr(v, "id", None)


def _newest_drawn(a: Asset) -> Version | None:
    found = [v for v in a.versions if v.stage == "concept" and drawn(v)]
    return max(found, key=lambda v: v.created_at) if found else None


def answers(a: Asset) -> dict[str, Any] | None:
    """The newest answers: the build of the newest drawn step 1 version, whatever its status, with the other answers from
    the same mark while it is not applied and from the asset once it is; `edit_addons` that version's, {} when none.
    None when nothing was drawn, or it was drawn for another kind of asset."""
    v = _newest_drawn(a)
    if v is None:
        return None
    m = mark(v)
    if m.get("category") != a.category:
        return None
    given = m.get("answers") or {}
    out: dict[str, Any] = {"build": given.get("build")}
    if m.get("applied"):
        out.update(movement=a.movement, face_matters=a.face_matters, wears_armour=a.wears_armour)
    else:
        out.update({k: given.get(k) for k in ANSWER_KEYS[1:]})
    out["edit_addons"] = dict((v.params or {}).get("edit_addons") or {})
    return out


def face_matters(sc: Any) -> bool | None:
    """The answer to The face matters: the mark's on a completion (not on the asset yet while it is checked), else the
    asset's."""
    v = getattr(sc, "version", None)
    if completed(v):
        return (mark(v).get("answers") or {}).get("face_matters")
    return getattr(getattr(sc, "asset", None), "face_matters", None)


def origin_of(db: Session, v: Any) -> Version | None:
    """The version whose own folder holds the person's picture(s) this one comes from: up through upscales, then
    parents, to the one with compose_1 or a plain upload."""
    seen: set[str] = set()
    while v is not None and v.id not in seen:
        seen.add(v.id)
        params = v.params or {}
        if library.version_file(v, "compose_1") is not None or params.get("source") == "upload":
            return v
        nxt = params.get("upscaled_from") or v.parent_version_id
        v = db.get(Version, nxt) if nxt else None
    return None


def originals(db: Session, v: Any) -> tuple[list[dict[str, Any]], list]:
    """(roles, files) of the person's picture(s) behind `v`; a plain upload gives its own image as the character."""
    o = origin_of(db, v)
    if o is None:
        return [], []
    roles = list((o.params or {}).get("compose_roles") or [])
    if roles:
        files = [library.version_file(o, f"compose_{i}") for i in range(1, len(roles) + 1)]
        return (roles, files) if all(files) else ([], [])
    img = library.version_file(o, "image")
    return ([{"role": "character", "note": None}], [img]) if img is not None else ([], [])


def redrawing(a: Asset) -> Version | None:
    """A step 1 version with a mark that is queued or running."""
    return next((v for v in a.versions if v.stage == "concept" and v.status in ("queued", "running") and mark(v)), None)


def own_model(db: Session, a: Asset) -> bool:
    """The asset's kept 3D model is the person's own (model_import.py)."""
    mesh = pipeline.selected(db, a.id, "mesh")
    return mesh is not None and redo.used(mesh).get("engine") == "upload"


def refuse(db: Session, a: Asset) -> None:
    """The refusals a drawing and Draw it again share (pipeline.Conflict): the automatic build runs, step 1 is being
    drawn, the asset is built on the person's own 3D model, or no card can run step 1 now."""
    from . import autopilot, firstrun

    if autopilot.get_state(a).get("status") == "running":
        raise pipeline.Conflict(guidance.PARTIAL_BUILD_RUNNING)
    if redrawing(a) is not None:
        raise pipeline.Conflict(guidance.PARTIAL_DRAWING_NOW)
    if own_model(db, a):
        raise pipeline.Conflict(guidance.PARTIAL_OWN_MODEL)
    q = pipeline.queue()
    found = firstrun.blockers(q.settings, "concept", a.category, None, q.supervisor, disabled=q.disabled)
    if found:
        raise pipeline.Conflict(firstrun.sentence(found))


def draw(db: Session, a: Asset, picture: Image.Image, role: dict[str, Any], given: dict[str, Any],
         edit_addons: dict[str, str] | None) -> dict[str, Any]:
    """Draw step 1 from the person's one picture with these answers, or use it as it is when the build is None: the one
    place behind the complete endpoint and Try again. A build is checked again (a look that left the list is a 400) and
    one that now asks nothing is a 409. edit_addons None: those of the given answers."""
    from . import own_images

    given = dict(given)
    addons = given.pop("edit_addons", None)
    build = given.get("build")
    if build is not None:
        build = partial.recheck(a.category, a.style_preset, build)
        if build is None:
            raise pipeline.Conflict(guidance.PARTIAL_NOTHING_ASKED)
        given["build"] = build
    kept = pipeline.selected(db, a.id, "concept")
    replaces = kept.id if kept is not None else ""
    asked = {k: given.get(k) for k in ANSWER_KEYS}
    if build is None:
        return own_images.start_concept_from_picture(db, a, picture, replaces=replaces, answers=asked)
    return start(db, a, [], picture, edit_addons=edit_addons if edit_addons is not None else (addons or {}),
                 answers=asked, replaces=replaces, role={"role": role.get("role", "character"), "note": role.get("note")})


def apply(db: Session, a: Asset, v: Any) -> None:
    """The answers of the drawing behind `v` go onto the asset, once: when its origin's mark is its own and not applied,
    and a drawing was made for this kind of asset. Only the answers the mark holds."""
    from . import declared_parts

    o = origin_of(db, v) if getattr(v, "id", None) else None
    m = mark(o)
    if not m or m.get("for") != o.id or m.get("applied"):
        return
    if m.get("shows") and m.get("category") != a.category:
        return
    given = m.get("answers") or {}
    if "build" in given:
        build = given["build"]
        a.build = build
        if build and build.get("what") and not (a.prompt or "").strip():
            a.prompt = build["what"]
    if given.get("movement") is not None:
        declared_parts.apply_movement(a, given["movement"], keep_parts=False, keep_hover=False)
    if given.get("face_matters") is not None:
        a.face_matters = given["face_matters"]
    if given.get("wears_armour") is not None:
        a.wears_armour = given["wears_armour"]
    m["applied"] = True
    library.update_metrics(o, drawn=m)
    db.commit()


def after_drawing(kind: str, version_id: str | None, asset_id: str | None) -> None:
    """The finished-job hook (jobs.FINISHED_HOOKS): a drawing, or a picture used as it is, that took over from the kept
    step 1 picture puts its answers on the asset, is kept, sets the later steps aside and moves the automatic build's
    card to it. Only while its job is the one finishing, only when the kept picture is none, itself or the one it
    replaces, and never on an asset built on the person's own 3D model."""
    if kind not in DRAWN_KINDS or not version_id or not asset_id:
        return
    from .db import session_factory

    with session_factory()() as db:
        v = db.get(Version, version_id)
        a = db.get(Asset, asset_id)
        if v is None or a is None or v.status not in ("queued", "running"):
            return
        m = mark(v)
        if "replaces" not in m or m.get("for") != v.id:
            return
        kept = pipeline.selected(db, a.id, "concept")
        if kept is not None and kept.id not in (v.id, m.get("replaces")):
            return
        if own_model(db, a):
            return
        apply(db, a, v)
        old = pipeline.supersede(db, a, v)
        from . import autopilot

        autopilot.show_drawn(a.id, old, v.id)
