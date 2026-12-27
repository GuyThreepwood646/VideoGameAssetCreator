"""What a version's settings carry into the next one: the person's choices apart from what a step worked out.

A version's `params` holds what the person set (and records of the request, such as `source`); `resolved` holds what the
step worked out or used. A setting nobody chose is therefore worked out again by every redo, from the asset as it is now.
`used(v)` is what the version ran with; every reader of that goes through it.

`carried(db, v, mode)` is the one place that decides what a new version starts from:
- "again" (Try again): the chosen settings only, and no seeds.
- "tune" (Fine-tune, a Fix, a described change, a rebuild): the chosen settings and the request's records, less the words
  of the earlier change. A step run adds the seeds and a few things that must not change unasked (for_run).
- "copy" (Touch up, a variant: nothing is worked out again): both, unchanged.

A version made before `resolved` existed has it as None. Its `params` mixes the two, so each worked-out value is told
apart by rule (_old_chosen); the stored row is never rewritten.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select

from . import asset_size, reference

LORA_TYPES = ("addons", "edit_addons")

# Keys a step records beside its settings that must not pass for choices when a later version starts from this one.
FACE_SEEDS = ("face_detail_seed", "face_seed", "face_closeup_seed", "face_closeup_seed_2", "face_closeup_seed_3", "face_closeup_seed_4")
COMPANIONS: dict[str, tuple[str, ...]] = {
    "concept": (),
    "turnaround": ("lora_strength_source", "bald_seed", "pose_seed"),
    "mesh": ("target_faces_source", "texture_source", "head_room", "full_budget", "first_seed", "input_view_origin", "hair_source",
             "steps", "cfg", "octree"),
    "prep": ("size_axis", "size_word", "hair_source", "hair_style", "hair_style_source", "hair_allowance", "hair_cover",
             "source_project_mode", *FACE_SEEDS),
    "rig": ("template_label", "grip_scale", "idle_source", "finger_cap", "leg_skin", "build_fingers", "finger_rigid", "palm_down",
            "stiff_points", "moving_points", "hover_values"),
    "export": ("export_name", "input", "collider_shape"),
}
# The words of one change belong to the version they made.
CHANGE_RECORDS = ("instruction", "refine_of", "refined_view", "refined_views", "fix_for", "own_views_left_out", "again_of")
# The person's described changes to a step 1 picture; carried by every redo.
DESCRIBED = "described"


def schema(stage: str) -> list[dict[str, Any]]:
    return reference.STAGE_SCHEMAS.get(stage, [])


def worked_names(stage: str) -> set[str]:
    """The names a step's own writes put in `resolved`: its settings (not the LoRA choices, which pipeline.new_version
    fills and marks) and their companions."""
    return {p["name"] for p in schema(stage) if p["type"] not in LORA_TYPES} | set(COMPANIONS.get(stage, ()))


def is_seed(name: str) -> bool:
    return name == "seed" or name.endswith("_seed") or name.startswith("face_closeup_seed")


def used(v: Any) -> dict[str, Any]:
    """Everything the version ran with: the settings' plain defaults, what was chosen, and what the step worked out. A
    version made before `resolved` existed has all of that in `params` already."""
    if v is None:
        return {}
    resolved = getattr(v, "resolved", None)
    if resolved is None:
        return dict(getattr(v, "params", None) or {})
    defaults = {p["name"]: p["default"] for p in schema(v.stage) if p["default"] is not None}
    return {**defaults, **(getattr(v, "params", None) or {}), **resolved}


def adopt(sc: Any, parent: Any) -> None:
    """A version that copies the parent's work forward starts from what the parent ran with; the step then overwrites
    what it works out again."""
    mine = getattr(sc.version, "resolved", None)
    if mine is None:
        return
    names = worked_names(sc.version.stage)
    for key, value in used(parent).items():
        if key in names:
            mine.setdefault(key, value)
    sc.version.resolved = mine
    sc.save()


def lora_knobs(stage: str) -> list[str]:
    return [p["name"] for p in schema(stage) if p["type"] in LORA_TYPES] + (["edit_addons"] if stage == "concept" else [])


def mark_own(stage: str, request: dict[str, Any]) -> dict[str, Any]:
    """A LoRA setting the request sends is the person's whole choice from then on, whatever it started from."""
    return {**request, **{f"{k}_own": True for k in lora_knobs(stage) if request.get(k) is not None}}


def _default_loras(params: dict[str, Any], knob: str) -> bool:
    """The setting holds only LoRAs that start on by default, and the person never sent it."""
    mark, value = params.get(f"{knob}_by_default"), params.get(knob)
    return bool(mark) and isinstance(value, dict) and set(mark) == set(value) and not params.get(f"{knob}_own")


def _valid(stage: str, name: str, value: Any) -> bool:
    try:
        reference.validate_params(stage, {name: value})
    except ValueError:
        return False
    return True


def chosen(db: Any, v: Any) -> dict[str, Any]:
    """The settings and companions of `v` that the person set."""
    names = worked_names(v.stage)
    if getattr(v, "resolved", None) is not None:
        return {k: val for k, val in (v.params or {}).items() if k in names}
    return _old_chosen(db, v)


def carried(db: Any, v: Any, mode: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """(params, resolved) a new version made from `v` starts with; resolved is {} except for a copy."""
    params = dict(v.params or {})
    if mode == "copy":
        resolved = getattr(v, "resolved", None)
        return params, None if resolved is None else dict(resolved)
    own = chosen(db, v)
    names = worked_names(v.stage)
    if v.stage == "prep" and db is not None and _answered(db, v):
        # The person's answer on the asset is the newest word on the size: no earlier version's own size outlives it.
        replaced = (*asset_size.SIZE_KEYS, *asset_size.GRID_KEYS)
        own = {k: val for k, val in own.items() if k not in replaced}
        params = {k: val for k, val in params.items() if k not in replaced}
    if mode == "again":
        offered = {p["name"] for p in schema(v.stage) if p["type"] not in LORA_TYPES}
        out = {k: val for k, val in own.items() if k in offered and not is_seed(k) and val is not None and _valid(v.stage, k, val)}
        if "size_m" in out:
            out.update({k: own[k] for k in ("size_axis", "size_word") if k in own})
        for knob in lora_knobs(v.stage):
            if params.get(knob) is not None and not _default_loras(params, knob):
                out[knob] = params[knob]
                out[f"{knob}_own"] = True
        if DESCRIBED in params:
            out[DESCRIBED] = params[DESCRIBED]
        return out, {}
    if mode != "tune":
        raise ValueError(f"unknown redo mode {mode!r}")
    drop = set(CHANGE_RECORDS)
    if v.stage == "concept":
        drop.add("prompt_override")  # for the one attempt it was given for (reference.inherited_params)
    if v.stage == "mesh" and used(v).get("engine") == "upload":
        from .stages.mesh import IMPORT_PARAMS  # a rebuild of your own model is a new build from the pictures

        drop.update(IMPORT_PARAMS)
    records = {k: val for k, val in params.items() if k not in names and k not in drop}
    return {**records, **{k: val for k, val in own.items() if k not in drop}}, {}


def _answered(db: Any, v: Any) -> bool:
    from .db import Asset

    asset = db.get(Asset, v.asset_id)
    return asset is not None and bool(getattr(asset, "size", None))


def for_run(sc: Any, params: dict[str, Any]) -> dict[str, Any]:
    """The settings an adjust or refine of the parent version runs with: what "tune" carries, the parent's seeds, the
    other things a Fine-tune must not change unasked, and the request on top."""
    parent = sc.parent
    if parent is None:
        return dict(params)
    stage = getattr(parent, "stage", None)
    if stage != getattr(sc.version, "stage", stage):
        return dict(params)
    db = getattr(sc, "db", None)
    if db is None or getattr(parent, "asset_id", None) is None:
        return {**used(parent), **params}
    ran = used(parent)
    keep = {k: val for k, val in ran.items() if is_seed(k) or k == "idle_source" or (stage == "turnaround" and k == "views")}
    return {**carried(db, parent, "tune")[0], **keep, **params}


# --- versions made before `resolved` ----------------------------------------------------------------------------------


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-6
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _lods(value: Any) -> Any:
    from .stages.export import parse_lods

    try:
        return parse_lods(value)
    except ValueError:
        return value


def _size_chosen(db: Any, v: Any, asset: Any) -> bool:
    """Whether an old clean-up's stored size was the person's: not one the step records as read, nor one the app would
    read or had read for this asset (a redo used to hand a read size back as chosen)."""
    from .db import Version
    from .stages.prep import resolve_size

    size = v.params.get("size_m") or v.params.get("height_m")
    if size is None or (v.metrics or {}).get("size_source") not in (None, "chosen"):
        return False
    if _same(float(size), float(reference.size_spec(asset.category)["default"])):
        return False
    if _same(float(size), float(resolve_size(asset.category, {}, asset.prompt)["size_m"])):
        return False
    rows = db.scalars(select(Version).where(Version.asset_id == v.asset_id, Version.stage == "prep", Version.id != v.id)).all()
    for other in rows:
        read = (other.metrics or {}).get("size_source") not in (None, "chosen")
        had = used(other).get("size_m")
        if read and had is not None and _same(float(had), float(size)):
            return False
    return True


def _worked_values(db: Any, v: Any, asset: Any) -> dict[str, list[Any]]:
    """For each setting, the values the step would have recorded of itself."""
    from .db import Project

    stage, params, metrics = v.stage, v.params or {}, v.metrics or {}
    # The step overwrites these with a value of its own for the kind of asset, so the plain default is no evidence there.
    out: dict[str, list[Any]] = {k: [val] for k, val in reference.stage_defaults(stage).items() if val is not None and k not in ("builder", "pivot")}

    def add(name: str, *values: Any) -> None:
        out.setdefault(name, []).extend(values)

    cat = reference.category(asset.category)
    project = db.get(Project, asset.project_id)
    platform = asset.platform_target or (project.platform_target if project else None)
    budget = reference.budget(asset.category, platform)
    rec = reference.recipe(asset.style_preset, asset.category, platform, strict=False)
    if stage == "concept":
        lock = reference.step1_lock(project.style_lock if project else None, asset.style_preset)
        add("model", asset.concept_model, reference.painter(lock, asset.style_preset, platform)[0])
        add("steps", (rec.get("concept") or {}).get("steps"))
    elif stage == "turnaround":
        from .stages.turnaround import DEFAULT_VIEWS, SECOND_QUARTER

        views = list(cat.get("views") or DEFAULT_VIEWS)
        both = views[: views.index("quarter") + 1] + [SECOND_QUARTER] + views[views.index("quarter") + 1:] if "quarter" in views else views
        add("views", views, both)
        add("neutral_mouth", False)
        add("pose_ready", False)
        if params.get("lora_strength_source") == "recipe":
            add("lora_strength", params.get("lora_strength"))
    elif stage == "mesh":
        from . import headgraft, headtris
        from .stages import mesh

        unlimited = bool(budget.get("unlimited"))
        full = mesh.default_target_faces(budget.get("triangles"), unlimited)
        by_recipe = mesh.recipe_target_faces(rec, budget.get("triangles"), unlimited)
        add("target_faces", full, by_recipe, headtris.room_target(full), headtris.room_target(by_recipe))
        if params.get("target_faces_source") == "recipe":
            add("target_faces", params.get("target_faces"))
        m = rec.get("mesh") or {}
        add("texture_size", m.get("bake_texture"), m.get("texture"), budget.get("texture"))
        if params.get("texture_source") == "recipe":
            add("texture_size", params.get("texture_size"))
        add("builder", cat.get("builder_default") or mesh.DEFAULT_BUILDER)
        if metrics.get("builder_note"):
            add("builder", params.get("builder"))  # the build fell back
        add("input_view", cat.get("input_view_default") or "concept")
        if params.get("input_view_origin"):
            add("input_view", params.get("input_view"))
        add("upsample", int(m.get("upsample") or 1024))
        add("remesh", bool(cat.get("remesh_default", True)))
        add("padding", mesh.resolve_padding({}, int(params.get("texture_size") or budget.get("texture") or 2048)))
        add("head_crop", headgraft.crop_share({}))
    elif stage == "prep":
        add("grid_m", cat.get("grid_m"), 1)
        add("pivot", cat.get("pivot") or "base", "corner")
        add("pbr_fix", bool(reference.style(asset.style_preset).get("pbr_fix_default", False))
            if asset.style_preset in {s["id"] for s in reference.styles()} else False)
        add("face_detail", True, False)  # the asset's "The face matters" decides again
        add("face_strength", 1.0)
        add("hair_strength", 1.0)
    elif stage == "rig":
        from .stages import rig

        add("motion", cat.get("motion"))
        add("moves", cat.get("clips"))
        for name, val in rig.hitbox_params(platform, {}).items():
            add(name, val)
        add("hitbox_regions", [])
    elif stage == "export":
        add("lods", reference.lod_ratios(platform, asset.category))
        add("formats", ["fbx", "glb"])
        add("sprite_directions", 8)
        add("sprite_size", 128)
    return out


def _old_chosen(db: Any, v: Any) -> dict[str, Any]:
    from .db import Asset

    params = dict(v.params or {})
    names = worked_names(v.stage)
    asset = db.get(Asset, v.asset_id)
    if asset is None:
        return {k: val for k, val in params.items() if k in names}
    if v.stage == "mesh" and params.get("engine") in ("upload", "material"):
        return {}
    worked = _worked_values(db, v, asset)
    out: dict[str, Any] = {}
    for name in (p["name"] for p in schema(v.stage) if p["type"] not in LORA_TYPES):
        value = params.get(name)
        if value is None or name == "size_m":
            continue
        if name == "lods":
            value = _lods(value)
        if not any(_same(value, w) for w in worked.get(name, [])):
            out[name] = params[name]
    for name in params:
        if is_seed(name) and name in names:
            out[name] = params[name]  # "again" drops every seed; "tune" keeps them
    if v.stage == "prep":
        if _size_chosen(db, v, asset):
            out["size_m"] = params.get("size_m") or params.get("height_m")
            if params.get("size_axis") not in (None, reference.size_spec(asset.category)["axis"]):
                out.update({k: params[k] for k in ("size_axis", "size_word") if params.get(k)})
        if params.get("hair_style_source") == "chosen":
            out.update({k: params[k] for k in ("hair_style", "hair_style_source") if params.get(k)})
        if params.get("hair_cover") not in (None, "normal"):
            out["hair_cover"] = params["hair_cover"]
    if v.stage == "rig":
        out.update({k: params[k] for k in ("leg_skin", "build_fingers", "finger_rigid", "palm_down") if params.get(k) is False})
        if params.get("finger_cap") not in (None, 20, 20.0):
            out["finger_cap"] = params["finger_cap"]
    return out
