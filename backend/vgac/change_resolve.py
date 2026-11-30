"""What an action read from typed words (read_change.py) would do on one version, in the words the person confirms.
Nothing here runs or writes anything.

A resolved item has `kind`, `line` (what will happen, naming the part and side), `scope` (how wide the effect is),
`keeps` (what is not changed), `words` (the part of what was typed that was used) and, by kind:
  "adjust"  `params`: settings sent as one change of this step
  "again"   the step again with a new random start
  "open"    a tool or another step: `find` (on this page), `knob` (a Fine-tune setting), `stage`, `ui`
  "none"    understood, and there is nothing to do or no way to do it

A rule for every line: a setting that covers more than the part the person may have named says everything it covers and
that one part cannot be changed alone. Every claim about what runs follows the step's own code (stages/rig.py adjust and
reuse, stages/prep.py), and a setting nobody chose is read the way the step itself reads it (`effective`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import moves, reference, springs, srcproject
from .stages import face_detail, hair_detail, rig

MOVE_LABELS = {"idle": "stand still", "walk": "walk", "run": "run", "turn": "turn on the spot", "attack": "attack",
               "hit": "get hit", "death": "die", "jump": "jump", "crouch": "crouch", "roll": "roll", "interact": "interact",
               "flap": "flap", "glide": "glide", "takeoff": "take off", "land": "land", "slither": "slither"}
STEP_NAMES = {"concept": "step 1, the picture", "mesh": "step 3, the 3D model", "prep": "step 4, Clean up",
              "rig": "step 5, Make it move", "export": "step 6, Hand off"}
AXIS_PHRASES = {"height": "from the ground to the top", "horizontal": "along the longer side on the ground",
                "longest": "along its longest side"}
# The typed axis each way of measuring can honestly take; no kind of asset measures a width on its own.
AXIS_TAKES = {"height": ("any", "height"), "horizontal": ("any", "length"), "longest": ("any", "length")}


@dataclass
class Facts:
    """What the lines need about the version and its asset, beside the settings it ran with."""
    category_id: str
    platform: str | None = None
    face_matters: bool = True
    metrics: dict[str, Any] = field(default_factory=dict)
    size_answer: dict[str, Any] | None = None  # the asset's "How big is it?"
    reading: dict[str, Any] | None = None  # the app's own reading of the size


def _adjust(line: str, **params: Any) -> dict[str, Any]:
    return {"kind": "adjust", "line": line, "params": params}


def _none(line: str) -> dict[str, Any]:
    return {"kind": "none", "line": line}


def _open(line: str, **where: Any) -> dict[str, Any]:
    return {"kind": "open", "line": line, **where}


def has_setting(stage: str, category_id: str, name: str) -> bool:
    """Whether this kind of asset has the setting; the server drops one it does not have, which would change nothing."""
    entry = next((p for p in reference.STAGE_SCHEMAS[stage] if p["name"] == name), None)
    return entry is not None and (entry.get("categories") is None or category_id in entry["categories"])


def effective(name: str, ran: dict[str, Any], facts: Facts) -> Any:
    """The value the step works with for this setting: what the version ran with, else what the step itself takes when
    nothing is chosen."""
    category = reference.category(facts.category_id)
    if name == "springs":
        return springs.enabled(facts.category_id, ran)[0]
    if name in ("hitboxes", "hitbox_fit"):
        return rig.hitbox_params(facts.platform, ran)[name]
    if name == "arm_pose":
        return rig.gait_arm_pose(ran)
    if name == "hand_pose":
        return rig.gait_hand_pose(ran)
    if name == "finger_curl":
        return rig.gait_finger_curl(ran)
    if name == "head_sway":
        return ran.get(name) or "auto"
    if name in ("move_size", "move_speed"):
        return ran.get(name) or "normal"
    if name in ("neutral_pose", "symmetric"):
        return bool(ran.get(name) or False)
    if name == "pivot":
        return ran.get(name) or category.get("pivot") or "base"
    if name in ("shading", "delight"):
        return ran.get(name) or "auto"
    if name == "face_detail":
        return facts.face_matters if ran.get(name) is None else ran.get(name) is not False
    if name == "face_strength":
        return face_detail.strength_of(ran)
    if name == "face_sides":
        return ran.get(name) is not False
    if name == "hair_detail":
        return hair_detail.on(ran)
    if name == "hair_strength":
        return hair_detail.strength_of(ran)
    if name == "source_project":
        return srcproject.on(ran, facts.category_id)
    return ran.get(name)


def _switch(ran: dict[str, Any], facts: Facts, name: str, on: bool, label: str) -> dict[str, Any]:
    if bool(effective(name, ran, facts)) == on:
        return _none(f"{label} is already {'on' if on else 'off'}.")
    return _adjust(f"{label}: turn {'on' if on else 'off'}.", **{name: on})


def _choice(ran: dict[str, Any], facts: Facts, name: str, value: Any, line: str, already: str) -> dict[str, Any]:
    return _none(already) if effective(name, ran, facts) == value else _adjust(line, **{name: value})


def _notch(ran: dict[str, Any], facts: Facts, name: str, up: bool, step: float, low: float, high: float, label: str) -> dict[str, Any]:
    now = float(effective(name, ran, facts))
    new = round(min(high, max(low, now + (step if up else -step))), 2)
    if new == round(now, 2):
        return _none(f"{label} is already at its {'highest' if up else 'lowest'}.")
    return _adjust(f"{label}: {now:g} to {new:g}.", **{name: new})


def move_names(category: dict[str, Any], move: str) -> set[str]:
    """The clip names a typed move stands for on this kind of asset."""
    names = {r["name"] for r in moves.default_rows(category) if r["move"] == move} | {move}
    return names | ({"turn_left", "turn_right"} if move == "turn" else set())


def _moves(category: dict[str, Any], ran: dict[str, Any], facts: Facts, verb: str, asked: list[str]) -> dict[str, Any]:
    """Moves are taken off and put back with the lists the Moves panel uses; the moves setting would also drop the library
    moves."""
    made = [str(m.get("name")) for m in facts.metrics.get("moves") or [] if m.get("made", True) and m.get("name")]
    removed = moves.removed_list(ran)
    if not moves.takes_library_moves(category) or not made:
        return _open("Choose the moves in Fine-tune.", knob="moves")
    words = ", ".join(MOVE_LABELS.get(n, n) for n in asked)
    wanted = set().union(*(move_names(category, n) for n in asked))
    present = [n for n in made if n in wanted and n not in removed]
    if verb == "move_add":
        if any(n in wanted for n in removed):
            return _adjust(f"Put back the moves: {words}.", removed_moves=[n for n in removed if n not in wanted])
        if present:
            return _none(f"This character already has: {words}.")
        return _open(f"Add {words} from the library in the Moves panel.", find=".moves-panel")
    if not present:
        return _none(f"This character does not have: {words}.")
    take = present if verb == "move_remove" else [n for n in made if n not in wanted and n not in removed]
    if not take:
        return _none(f"The moves are already only: {words}.")
    if not [n for n in made if n not in removed and n not in take]:
        return _none("A character needs at least one move.")
    shown = ", ".join(n.replace("_", " ") for n in take)
    return _adjust(f"Take off these moves: {shown}.", removed_moves=removed + take)


def _region_label(region: str) -> str:
    side = {"_l": "the character's left ", "_r": "the character's right "}.get(region[-2:], "")
    base = region[:-2] if side else region
    return side + base.replace("_", " ")


def _regions(ran: dict[str, Any], facts: Facts, off: bool, names: list[str]) -> dict[str, Any]:
    found = list((facts.metrics.get("hitboxes") or {}).get("regions_found") or [])
    now = list(ran.get("hitbox_regions") or found)
    if not now:
        return _open("Choose the hit boxes by body part.", knob="hitbox_regions")
    words = ", ".join(_region_label(r) for r in names)
    new = [r for r in now if r not in names] if off else now + [r for r in names if r not in now]
    if new == now:
        return _none(f"Hit boxes on {words}: already {'off' if off else 'on'}.")
    return _adjust(f"Hit box on {words}: {'off' if off else 'on'}.", hitbox_regions=new)


def _size(facts: Facts, ran: dict[str, Any], arg: dict[str, Any]) -> dict[str, Any]:
    metres, typed = arg["m"], arg["axis"]
    if facts.category_id in reference.GRID_CATEGORIES:
        return _open("This asset's size is set in grid squares, in Fine-tune.", knob="grid_footprint")
    axis = reference.size_spec(facts.category_id)["axis"]
    measured = AXIS_PHRASES[axis]
    if typed not in AXIS_TAKES[axis]:
        return _open(f"This kind of asset is measured {measured}, and you gave a {typed}. Set the size in Fine-tune.", knob="size_m")
    if not 0.01 <= metres <= 100:
        return _none("A size is between 1 cm and 100 m.")
    answer, reading = facts.size_answer or {}, facts.reading or {}
    if answer.get("size_m"):
        was = f"{float(answer['size_m']):g} m (your answer)"
    elif ran.get("size_m"):  # what this version was built at
        was = f"{float(ran['size_m']):g} m ({'your answer' if facts.metrics.get('size_source') == 'chosen' else 'the app’s reading'})"
    elif reading.get("size_m"):
        was = f"{float(reading['size_m']):g} m (the app’s reading)"
    else:
        was = "not set"
    return _adjust(f"“How big is it?” becomes {metres:g} m, measured {measured}; it was {was}.", size_m=metres, size_axis=axis)


def resolve(stage: str, facts: Facts, ran: dict[str, Any], action: str, arg: Any) -> dict[str, Any]:
    """One action on the version that ran with `ran`."""
    if action.startswith("go_"):
        step = action[3:]
        return _open(f"This belongs to {STEP_NAMES[step]}.", stage=step)
    category = reference.category(facts.category_id)

    def lacking(name: str) -> dict[str, Any] | None:
        return None if has_setting(stage, facts.category_id, name) else _none("This kind of asset has no such setting.")

    if stage == "prep":
        if action == "size":
            return lacking("size_m") or _size(facts, ran, arg)
        if action == "size_ask":
            return _open("Set the size.", knob="size_m")
        if action == "face_forward":
            return _open("Choose which way is the front.", knob="face_yaw")
        if action == "pivot":
            return lacking("pivot") or _choice(ran, facts, "pivot", arg, f"Pivot point: {'base' if arg == 'base' else 'centre'}.",
                                               "The pivot is already there.")
        if action == "shading":
            return lacking("shading") or _choice(ran, facts, "shading", arg, f"Shading: {arg}.", f"Shading is already {arg}.")
        if action == "symmetric":
            return lacking("symmetric") or _switch(ran, facts, "symmetric", arg == "on", "Make both sides match")
        if action == "face_paint":
            if arg in ("on", "off"):
                return lacking("face_detail") or _switch(ran, facts, "face_detail", arg == "on", "Match the face to the picture")
            return lacking("face_strength") or _notch(ran, facts, "face_strength", arg == "stronger", 0.2, 0.0, 1.0, "Face strength")
        if action == "new_face":
            return lacking("face_detail") or _adjust("Try a different face: the face is drawn from new random seeds.", face_fresh=True)
        if action == "cheek_paint_off":
            return lacking("face_sides") or _switch(ran, facts, "face_sides", False, "Paint both cheeks from the side views")
        if action == "hair_detail":
            if arg in ("on", "off"):
                return lacking("hair_detail") or _switch(ran, facts, "hair_detail", arg == "on", "Hair detail")
            return lacking("hair_strength") or _notch(ran, facts, "hair_strength", arg == "stronger", 0.2, 0.0, 1.0, "Hair strength")
        if action == "hair_style":
            return lacking("hair_detail") or _open("Choose a hairstyle in step 3.", stage="mesh", ui="hair_picker")
        if action == "remove_shadows":
            return lacking("delight") or _choice(ran, facts, "delight", "remove" if arg == "on" else "keep",
                                                 f"Painted-on shadows: {'remove' if arg == 'on' else 'keep'}.",
                                                 "The shadows are already set like that.")
        if action == "picture_paint":
            return lacking("source_project") or _switch(ran, facts, "source_project", arg == "on", "Paint the picture onto the model")
        if action == "touch_up_describe":
            where = "" if arg in (None, "any", "both") else f" on the {arg}"
            return _open(f"Open Touch up, Describe a change, for the spot{where}.", find='[data-testid="describe-change"]')
        if action == "touch_up_shape":
            return _open("Touch up the shape with the shape brushes.", find='[data-testid="shape-brushes"]')
        if action == "touch_up_glow":
            return _open("Paint the glow with Touch up.", find='[data-testid="touch-up"]')

    if stage == "rig":
        if action == "separate_arm":
            which = {"left": "the character's left arm", "right": "the character's right arm"}.get(arg, "the arms")
            return _open(f"Separate {which} from the body with the Shape tab.", find=".shape-tab")
        if action == "points":
            return _open("Place the part with the parts editor.", find='[data-testid="declared-points"]')
        if action == "hover":
            return _open("Set the hover sliders.", find=".moves-panel")
        if action == "moves_panel":
            return _open("Use the Moves panel.", find=".moves-panel")
        if facts.metrics.get("rigid"):
            return _none("This model has no skeleton, so there is nothing here for that to change.")
        if action in ("move_add", "move_remove", "move_only"):
            return lacking("moves") or _moves(category, ran, facts, action, arg if isinstance(arg, list) else [arg])
        if action in ("move_size", "move_speed"):
            what = "size" if action == "move_size" else "speed"
            return lacking(action) or _choice(ran, facts, action, arg, f"All moves, {what}: {arg}.", f"The move {what} is already {arg}.")
        if action in ("hitboxes", "hitbox_fit"):
            label = "Hit boxes" if action == "hitboxes" else "Hit box fit"
            return lacking(action) or _choice(ran, facts, action, arg, f"{label}: {arg}.", f"{label} already {arg}.")
        if action in ("hitbox_region_off", "hitbox_region_on"):
            return lacking("hitbox_regions") or _regions(ran, facts, action.endswith("off"), arg if isinstance(arg, list) else [arg])
        if action == "sway":
            return lacking("springs") or _switch(ran, facts, "springs", arg == "on", "Spring bones, for the whole character")
        if action == "head_sway":
            return lacking("head_sway") or _choice(ran, facts, "head_sway", arg, f"What may sway on the head: {arg}.",
                                                   "The head sway is already set like that.")
        if action == "arm_pose":
            return lacking("arm_pose") or _choice(ran, facts, "arm_pose", arg, f"Resting arms, both: {arg}.", f"The arm pose is already {arg}.")
        if action == "hand_pose":
            return lacking("hand_pose") or _choice(ran, facts, "hand_pose", arg, f"Both hands: {arg}.", f"The hand shape is already {arg}.")
        if action == "finger_curl":
            if arg == "none":
                return lacking("finger_curl") or _choice(ran, facts, "finger_curl", 0.0, "Finger curl: none.", "The fingers are already straight.")
            return lacking("finger_curl") or _notch(ran, facts, "finger_curl", arg == "more", 0.3, 0.0, 1.5, "Finger curl")
        if action == "neutral_clip":
            return lacking("neutral_pose") or _switch(ran, facts, "neutral_pose", arg == "on", "Neutral pose clip")
        if action == "rig_again":
            return {"kind": "again", "line": "Make a new skeleton. It may be better or worse than this one."}

    return _none("Nothing here does that.")


# How far a setting reaches.
SCOPES = {
    "springs": "Every part that sways (hair, capes, tails, straps and the like). One part cannot be switched alone.",
    "head_sway": "Everything hanging on the head. One part of it cannot be switched alone.",
    "arm_pose": "Both arms, in every move. One arm cannot be set alone.",
    "hand_pose": "Both hands, in every move. One hand cannot be set alone.",
    "finger_curl": "The fingers of both hands. One hand cannot be set alone.",
    "move_size": "Every move, not one.",
    "move_speed": "Every move, not one.",
    "removed_moves": "Only which moves the character has.",
    "hitboxes": "Every hit box.",
    "hitbox_fit": "Every hit box.",
    "hitbox_regions": "Only the hit boxes named.",
    "neutral_pose": "One still pose clip.",
    "size_m": "The whole asset is resized, not one part.",
    "pivot": "The whole asset's centre point.",
    "shading": "The whole model.",
    "symmetric": "The whole model: both halves are made to match.",
    "face_detail": "A setting about the face.",
    "face_strength": "A setting about the face.",
    "face_fresh": "A setting about the face.",
    "face_sides": "A setting about both cheeks.",
    "hair_detail": "A setting about all of the hair.",
    "hair_strength": "A setting about all of the hair.",
    "delight": "The painted-on shadows over the whole surface.",
    "source_project": "The paint over the whole model.",
}


def reach(params: dict[str, Any]) -> str:
    return " ".join(dict.fromkeys(SCOPES[k] for k in params if k in SCOPES))


def stays(stage: str, params: dict[str, Any], facts: Facts) -> str:
    """What the change leaves alone, as the step's own code goes about it."""
    if stage == "prep":
        text = ("The 3D model and your other settings stay. The whole clean-up runs again from that model, so paint, face and hair "
                "can come out a little differently.")
        if "size_m" in params:
            text += " Later steps use the new size, and points you placed are moved onto the resized model: check them."
        return text
    parts = []
    if any(k in rig.HITBOX_PARAMS for k in params):
        parts.append("the hit boxes are fitted again")
    if any(k in rig.MOVES_PARAMS for k in params):
        parts.append("the moves are made again")
    text = f"The skeleton is not made again: {' and '.join(parts)}."
    if rig.needs_weights_fix(facts.metrics):
        text += " This is an older rig, so its skin weights are cleaned up again too."
    return text


def does_work_here(stage: str) -> str:
    """What the page says can be changed by words at this step, for when nothing was understood."""
    return {"prep": "size, front side, pivot, shading, face and hair painting, and spots to touch up",
            "rig": "moves, move speed and size, hit boxes, resting pose and sway"}.get(stage, "")


def _used_words(reader: Any, stage: str, category_id: str, text: str, action: dict[str, Any]) -> str:
    """The part of what was typed that gave this action, as typed; the whole of it when no single part does."""
    for clause in reader.clauses(text):
        if action in reader.read(stage, category_id, clause)[0]:
            at = text.lower().find(clause)
            return text[at:at + len(clause)] if at >= 0 else clause
    return text.strip()


def read_change(stage: str, facts: Facts, ran: dict[str, Any], text: str) -> dict[str, Any]:
    from . import read_change as reader

    actions, unread = reader.read(stage, facts.category_id, text)
    now = dict(ran)
    params: dict[str, Any] = {}
    items = []
    for a in actions:
        item = resolve(stage, facts, now, a["action"], a["arg"])
        item.update(action=a["action"], arg=a["arg"], words=_used_words(reader, stage, facts.category_id, text, a), scope="", keeps="")
        if item["kind"] == "adjust":
            now.update(item["params"])
            params.update(item["params"])
            item["scope"], item["keeps"] = reach(item["params"]), stays(stage, item["params"], facts)
        elif item["kind"] == "again":
            item["scope"], item["keeps"] = "The whole skeleton and skin are made again.", "The model and your settings stay."
        elif item["kind"] == "open":
            item["scope"] = "Nothing runs: this only takes you there."
        items.append(item)
    return {"actions": items, "params": params, "not_understood": unread, "instead": does_work_here(stage)}
