"""Declared parts: the pieces a person names for a character, as structured entries (WP-20).

Two levels, both plain JSON:

- The asset declares its parts (db.Asset.parts, set on step 1 and in the asset's settings): a list of
  {name, kind}. A kind says what the part is for:
    separate  a piece that must move or swap on its own (a lid, a weapon). Today this only names the piece in the
              step 1 picture prompt; nothing rigs it.
    sway      a part that hangs and should sway (a cape hem, a ponytail, a tail, a scarf end). Humanoids only. The
              rig step's spring bones (blender/springs.py --declared) take its location when it has one.
    stiff     a worn item that moves with one body part and does not bend (WP-69). Humanoids only.
    hinge     a lid, door, hatch or gate that swings open about a hinge (WP-29). Objects with no skeleton only.
    spin      a wheel, propeller or fan that turns about its own centre (WP-29). Objects with no skeleton only.
    slide     a drawer or sliding door that moves straight out (WP-29). Objects with no skeleton only.
  A part named without a kind takes one from its name where the category allows it (lid -> hinge, wheels -> spin,
  drawer -> slide), else separate.
- A finished rig version places them: its own parts.json, a list of {name, kind, location}. A location is a point on
  the model in its rest pose, in metres, in the rig GLB's own frame (glTF: Y up, the character facing +Z). The
  location lives on the version because a new mesh moves every point. A rig made again takes the earlier points, and
  where the model's shape or front changed they are carried onto the new one first (stages/rig.py carry_points).

Nothing here touches Blender. blender/springs.py reads the rig's declared list through rig.py, which calls
`for_springs` below.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

KINDS = ("separate", "sway", "stiff", "hinge", "spin", "slide")
# Moving parts on objects with no skeleton (WP-29): each is cut from the model and moves about its own pivot
# (blender/moving_parts.py).
MOVING_KINDS = ("hinge", "spin", "slide")
# Kinds that need a location to do anything in the rig step: sway (spring bones), stiff (rigid with a spine bone) and
# the moving kinds (the points say where the piece is).
LOCATED_KINDS = ("sway", "stiff") + MOVING_KINDS
MULTI_POINT_KINDS = ("stiff",) + MOVING_KINDS
MAX_POINTS = 8  # points per stiff or moving part; each grows its own piece
RIGID_KINDS = ("separate",) + MOVING_KINDS
# Kinds a category may use. Sway and stiff are for people-shaped characters (the spring and worn-item passes only run
# on humanoids); hinge, spin and slide for objects with no skeleton.
CATEGORY_KINDS = {"humanoid": ("separate", "sway", "stiff"), "prop_rigid": RIGID_KINDS, "prop_articulated": RIGID_KINDS,
                  "vehicle": RIGID_KINDS, "environment": RIGID_KINDS}
DEFAULT_KIND = "separate"
# The moving part an item's own name or description names (item_defaults): the first group with a word of the item's name,
# else of its description. One part per item; the person adds or changes the rest.
ITEM_PARTS = (
    (("gate", "gates"), "gate leaf", "hinge"),
    (("chest", "trunk", "coffin", "lid", "lids"), "lid", "hinge"),
    (("door", "doors"), "door", "hinge"),
    (("hatch", "hatches", "trapdoor"), "hatch", "hinge"),
    (("wheel", "wheels", "wheelbarrow", "tyre", "tyres", "cart", "handcart", "bicycle", "bike", "trolley"), "wheel", "spin"),
    (("drawer", "drawers"), "drawer", "slide"),
)
# Words that name the same piece, for a description that says the item has none of it (said_none).
NONE_WORDS = (("wheel", "wheels", "tyre", "tyres", "tire", "tires"), ("door", "doors"), ("lid", "lids"), ("drawer", "drawers"),
              ("hatch", "hatches"), ("gate", "gates"))
# The kind a part named without one takes, where its category allows it: the first rule with a word of its name.
NAME_KINDS = (("spin", ("wheel", "wheels", "tyre", "tyres", "tire", "tires", "propeller", "fan", "rotor", "gear", "cog")),
              ("slide", ("drawer", "drawers", "tray")),
              ("hinge", ("lid", "door", "doors", "hatch", "gate", "flap", "shutter", "shutters", "cover", "trapdoor")))
ROTOR_WORDS = ("propeller", "propellers", "fan", "fans", "rotor", "rotors", "blade", "blades")
WHEEL_MIDDLE = 0.05  # a wheel within this share of the vehicle's size of its middle line is a single wheel
WHEEL_FACING = 0.05  # two wheels face each other when they are this close front to back (or within a radius)
SIDES = ("auto", "back", "front", "left", "right", "top", "bottom")
ANGLE_RANGE = (5.0, 180.0)  # hinge: degrees the part turns when open
DISTANCE_RANGE = (0.1, 1.0)  # slide: share of the piece's own depth it moves out
# The shape search (for_shape) runs on these categories (props and vehicles: the ones CATEGORY_KINDS gives every moving
# kind that are not scenery) and finds a hinge only for a lid on top: these names. A door, a gate or a flap is not on top.
SHAPE_CATEGORIES = ("prop_rigid", "prop_articulated", "vehicle")
LID_WORDS = ("lid", "lids", "hatch", "trapdoor", "cover")
DOOR_WORDS = ("door", "doors", "gate")  # these open 90 degrees by default; anything else on a hinge 100
DOOR_ANGLE = 90.0
LID_ANGLE = 100.0
DEFAULT_DISTANCE = 0.8
NAME_MAX = 40
COORD_MAX_M = 20.0  # scenery and vehicles reach further from their centre than a character
FILE = "parts.json"


class PartError(ValueError):
    """A declared part that is not allowed; the message is plain words for the person."""


# Hover: a whole-object loop on an object with no skeleton, made in code (blender/moving_parts.py). Four
# motions, one slider each (0 = off, 1 = a lot); they mix freely, and all four at 0 makes no clip. Z is always up:
#   bob_x  side to side
#   bob_y  forward and back
#   bob_z  up and down
#   tilt   rocking in place (roll and pitch), like a boat at anchor, and leaning the way it travels on the level
# one tick, circle: bob_x and bob_y take turns, so the object goes round (it needs both above 0); and speed, 0 (half
# speed, a 4 second loop) to 1 (double speed, a 1 second loop), 0.5 the 2 second loop. Speed alone does not turn hover on.
HOVER_MOTIONS = ("bob_x", "bob_y", "bob_z", "tilt")
HOVER_CIRCLE = "circle"
HOVER_SPEED = "speed"
HOVER_SPEED_START = 0.5
HOVER_NAMES = {"bob_x": "Bob X", "bob_y": "Bob Y", "bob_z": "Bob Z", "tilt": "Tilt", HOVER_SPEED: "Speed"}
HOVER_RANGE = (0.0, 1.0)
HOVER_OFF: dict[str, float | bool] = {**{m: 0.0 for m in HOVER_MOTIONS}, HOVER_CIRCLE: False,
                                      HOVER_SPEED: HOVER_SPEED_START}
# A floating word starts a gentle up-and-down bob; a boat word adds tilt (the values the person sets win).
HOVER_WORDS = ("hover", "hovers", "hovering", "hovercraft", "float", "floats", "floating", "levitate", "levitates",
               "levitating", "boat", "boats", "drone", "drones")
HOVER_BOAT_WORDS = ("boat", "boats")
HOVER_START = {"float": {"bob_z": 0.3}, "boat": {"bob_z": 0.3, "tilt": 0.3}}
HOVER_CATEGORIES = ("prop_rigid", "prop_articulated", "vehicle", "environment")
FILE_HOVER = "hover"  # the key in parts.json that holds the hover settings


def kinds_for(category: str | None) -> tuple[str, ...]:
    return CATEGORY_KINDS.get(str(category or ""), ("separate",))


def _words(name: Any) -> list[str]:
    return "".join(c.lower() if c.isalnum() else " " for c in str(name)).split()


def kind_from_name(name: str, category: str | None) -> str:
    """The kind a part named without one takes: a moving kind from its name where the category allows it, else
    separate."""
    allowed = kinds_for(category)
    words = _words(name)
    for kind, names in NAME_KINDS:
        if kind in allowed and any(w in names for w in words):
            return kind
    return DEFAULT_KIND


def said_none(part_name: Any, prompt: Any) -> bool:
    """True when the description says the item has none of this part ("no wheels", "without any doors"), so the app
    neither adds it by itself nor looks for it by shape."""
    names = _words(part_name)
    if not names:
        return False
    group = next((g for g in NONE_WORDS if names[-1] in g), (names[-1], names[-1] + "s"))
    words = _words(prompt or "")
    return any(w in group and (words[max(i - 1, 0):i] in (["no"], ["without"])
                               or words[max(i - 2, 0):i] in (["no", "any"], ["without", "any"])) for i, w in enumerate(words))


def names_rotor(part_name: Any) -> bool:
    """True for a spin part that is named for blades (a propeller, a fan), which are not round and not found as a wheel."""
    return bool(set(_words(part_name)).intersection(ROTOR_WORDS))


def names_wheel(part_name: Any) -> bool:
    return bool(set(_words(part_name)).intersection(NONE_WORDS[0]))


def one_wheeled(name: Any, prompt: Any) -> bool:
    """True when the name or description names a vehicle with a single wheel."""
    return bool(set(_words(name or "") + _words(prompt or "")).intersection(("wheelbarrow", "barrow", "unicycle", "monowheel")))


def _cut_wheels(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r.get("kind") == "spin" and names_wheel(r.get("name")) and r.get("pivot")]


def wheels_across(wheels: list[dict[str, Any]]) -> int:
    """The way the wheels face each other, along their axles: 0 (x), or 2 (z) when every axle says the model lies sideways."""
    axles = [w.get("axis") for w in wheels]
    return 2 if axles and all(a and abs(a[2]) > abs(a[0]) for a in axles) else 0


def _alone(wheels: list[dict[str, Any]], size: float) -> list[dict[str, Any]]:
    """The wheels off the middle line with none facing them on the other side."""
    a = wheels_across(wheels)
    b = 2 - a
    out = []
    for w in wheels:
        p = w["pivot"]
        if abs(p[a]) < WHEEL_MIDDLE * size:
            continue
        near = max(WHEEL_FACING * size, float(w.get("radius") or 0.0))
        if not any(o["pivot"][a] * p[a] < 0 and abs(o["pivot"][b] - p[b]) <= near for o in wheels):
            out.append(w)
    return out


def lacks_wheels(parts: list[dict[str, Any]], category: str | None, movement: list[str] | None, name: Any, prompt: Any) -> bool:
    """A vehicle that moves on wheels but has no turning part they could be, so nothing looks for them. A description that says
    it has none is believed unless the person answered otherwise."""
    if not set(movement_in_force(category, movement, name, prompt)).intersection(WHEELED):
        return False
    if not movement and said_none(WHEEL_PART, prompt):
        return False
    return not any(p.get("kind") == "spin" and not names_rotor(p.get("name")) for p in parts)


def unmatched_wheels(rows: list[dict[str, Any]], size: float | None) -> list[str]:
    """Where a vehicle's wheel has no wheel facing it on the other side ("front left"): a sign that the search missed one.
    rows: the cut pieces (moving_parts.json), pivots in the glTF frame: x to the vehicle's left, z forward. A wheel on the
    middle line (a wheelbarrow, a bicycle) needs none."""
    wheels = _cut_wheels(rows)
    size = float(size or 1.0)
    return [wheel_place(w["pivot"], wheels, size) for w in _alone(wheels, size)]


# Why a point placed on a wheel cut nothing (blender/wheelfit.py good, at), in words.
WHEEL_WHY = {"round": "the surface round that point is not round like a wheel", "cover": "too little of a round tread shows there",
             "low": "what is there is not round below its middle", "rough": "the round part there is too uneven to spin",
             "width": "the round part there is too wide or too thin for a wheel", "off": "the round part there runs on into the body",
             "joined": "the wheel there is joined to fixed parts and cannot be cut off cleanly"}
TWO_WHEELED = ("trolley", "dolly", "cart", "chariot", "rickshaw", "trailer", "carriage", "sulky", "segway", "hoverboard", "cannon")


def not_cut_words(rows: list[dict[str, Any]], size: float | None) -> list[str]:
    """Each placed point that gave no wheel, in words: where it is and why. rows: the cut report's not_cut."""
    out = []
    for r in rows:
        place = wheel_place(r["point"], rows, float(size or 1.0), "point")
        out.append(f"{place}: {WHEEL_WHY.get(str(r.get('why')), WHEEL_WHY['round'])}")
    return out


def missing_wheels(rows: list[dict[str, Any]], spots: list[list[float]], size: float | None, name: Any, prompt: Any) -> list[str]:
    """Where a wheel was probably missed, in words: wheels with none facing them (unmatched_wheels), places a found wheel
    points to where none was found (spots, the cut report's missing), and the other end of a vehicle with a single pair of
    wheels, unless it is one that has only a pair. "front left" names the place of the missing wheel."""
    wheels = _cut_wheels(rows)
    size = float(size or 1.0)
    a = wheels_across(wheels)
    b = 2 - a
    over = [[-v if i == a else v for i, v in enumerate(w["pivot"])] for w in _alone(wheels, size)]  # where each one's partner would be
    out = [wheel_place(p, wheels + [{"pivot": q} for q in over], size) for p in over]
    out += [wheel_place(p, wheels + [{"pivot": q} for q in spots], size) for p in spots]
    if len(wheels) == 2 and not out:
        p, q = (w["pivot"] for w in wheels)
        if (p[a] * q[a] < 0 and abs(p[b] - q[b]) <= WHEEL_FACING * size
                and not set(_words(name or "") + _words(prompt or "")).intersection(TWO_WHEELED)):
            here, there = ("left", "right") if a else ("front", "back")
            out.append(there if p[b] + q[b] > 0 else here)
    return list(dict.fromkeys(out))


def wheel_place(pivot: list[float], wheels: list[dict[str, Any]], size: float, key: str = "pivot") -> str:
    """Which wheel this is, in words: "front left", "back right", "middle left", "front"."""
    zs = [w[key][2] for w in wheels]
    mid, half = (max(zs) + min(zs)) / 2, (max(zs) - min(zs)) / 2
    end = "" if half < WHEEL_FACING * size else ("front" if pivot[2] > mid + half / 3 else "back" if pivot[2] < mid - half / 3 else "middle")
    side = "" if abs(pivot[0]) < WHEEL_MIDDLE * size else ("left" if pivot[0] > 0 else "right")
    return f"{end} {side}".strip() or "middle"


def _no_wheels(part_name: Any, name: Any, prompt: Any) -> bool:
    """True for a wheel part the app must not add by itself: the description says there are none, or the item floats
    (HOVER_WORDS) and neither its name nor its description names a wheel ("a hover cart")."""
    if said_none(part_name, prompt):
        return True
    wheel_words = NONE_WORDS[0]
    words = set(_words(name or "")) | set(_words(prompt or ""))
    last = _words(part_name)[-1:]
    return bool(last) and last[0] in wheel_words and bool(words.intersection(HOVER_WORDS)) and not words.intersection(wheel_words)


# "How does it move?" (db.Asset.movement): asked for vehicles. Several answers may be given; "none" stands alone.
# Not answered: the app reads the name and the description (guess_movement).
MOVEMENT_CATEGORY = "vehicle"
MOVEMENTS = ("wheels", "tracks", "hover", "jets", "legs", "rails", "water", "wings", "rotors", "none")
WHEELED = ("wheels", "rails")  # answers that get a spin part for the wheels
GROUND_GEAR = ("wheels", "tracks", "legs", "rails")  # a vehicle on any of these stands on the ground
WHEEL_PART = "wheels"
# Words that say how a vehicle moves, for a question that was not answered.
MOVEMENT_WORDS = {
    "wheels": ("wheel", "wheels", "wheeled", "tyre", "tyres", "tire", "tires"),
    "tracks": ("tracks", "tracked", "caterpillar", "halftrack", "bulldozer", "excavator", "snowcat"),
    "hover": ("hover", "hovers", "hovering", "hovercraft", "float", "floats", "floating", "levitate", "levitates",
              "levitating"),  # and any word that starts with "hover" (a hoverbike)
    "jets": ("rocket", "rockets", "jet", "jets", "thruster", "thrusters", "spaceship", "spaceships", "starship",
             "spacecraft", "starfighter"),
    "legs": ("legs", "legged", "mech", "mecha", "walker"),
    "rails": ("train", "locomotive", "tram", "railway", "railroad", "minecart"),
    "water": ("boat", "boats", "rowboat", "sailboat", "speedboat", "motorboat", "lifeboat", "steamboat", "ship", "ships",
              "sail", "sails", "sailing", "yacht", "canoe", "kayak", "raft", "submarine", "barge", "jetski"),
    "wings": ("wing", "wings", "winged", "plane", "airplane", "aeroplane", "aircraft", "glider", "biplane"),
    "rotors": ("helicopter", "helicopters", "quadcopter", "gyrocopter", "autogyro", "drone", "drones", "rotor", "rotors",
               "propeller", "propellers"),
}
SPACESHIPS = ("spaceship", "spaceships", "starship", "spacecraft", "starfighter")
FLOAT_ONLY = ("float", "floats", "floating")  # beside a boat word these mean on the water, not in the air
# Names of things that usually run on wheels: they count only when nothing else says how it moves.
USUALLY_WHEELED = ("wheelbarrow", "car", "truck", "lorry", "van", "bus", "buggy", "cart", "handcart", "wagon", "bicycle", "bike",
                   "motorbike", "motorcycle", "trolley", "jeep", "tractor", "kart", "carriage",
                   "ambulance", "taxi", "limousine", "scooter", "tricycle", "chariot", "rickshaw", "forklift")
_GEAR_CUT = re.compile(r"[.,;:(]|\s(?:with|that|which|who)\s", re.I)


def gear_noun(*texts: Any) -> str:
    """The one plain word compose.HOVER names the vehicle by ("the car is now a hover car"): of each text in turn, the part
    before the first full stop, comma, semicolon, colon, bracket or with/that/which/who, and of it the last word that
    is in USUALLY_WHEELED; "vehicle" when no text has one. A whole noun line, or a word that holds hover, does not fit
    the sentence it is said twice in."""
    for text in texts:
        head = _GEAR_CUT.split(f" {text or ''} ", maxsplit=1)[0]
        found = [w for w in _words(head) if w in USUALLY_WHEELED]
        if found:
            return found[-1]
    return "vehicle"


def clean_movement(v: Any, category: str | None) -> list[str] | None:
    """The answer in a fixed order, or None when nothing is ticked. Raises PartError."""
    if v is None or v == []:
        return None
    if category != MOVEMENT_CATEGORY:
        raise PartError("How it moves is asked for vehicles only.")
    if not isinstance(v, list) or any(x not in MOVEMENTS for x in v):
        raise PartError(f"How it moves is one or more of: {', '.join(MOVEMENTS)}.")
    if "none" in v and len(set(v)) > 1:
        raise PartError("'Does not move' cannot be ticked together with a way of moving.")
    return [m for m in MOVEMENTS if m in v]


def guess_movement(name: Any, prompt: Any) -> list[str]:
    """How the name and description say a vehicle moves; empty when they do not say. "No wheels" says nothing for
    wheels."""
    words: list[str] = []
    for text in (name, prompt):
        w = _words(text or "")
        for i, word in enumerate(w):
            before, after = w[max(i - 2, 0):i], w[i + 1:i + 2]
            if before[-1:] in (["no"], ["without"]) or before in (["no", "any"], ["without", "any"]):
                continue
            if (word == "jet" and after == ["black"]) or (word == "wing" and after in (["mirror"], ["mirrors"])):
                continue
            if word in ("ship", "ships") and before[-1:] in (["space"], ["star"]):
                word = "spaceship"
            if word == "tracks" and before[-1:] in (["train"], ["railway"], ["railroad"], ["rail"], ["tram"]):
                continue  # what it runs on, not a part of it
            if word == "jet" and after in (["ski"], ["skis"]):
                word = "jetski"
            if word.startswith("hover"):
                word = "hover"
            words.append(word)
    have = set(words)
    if have.intersection(SPACESHIPS):
        have -= {"ship", "ships"}  # a spaceship named "Ship"
    found = {m for m, names in MOVEMENT_WORDS.items() if have.intersection(names)}
    if "water" in found and not have.intersection(set(MOVEMENT_WORDS["hover"]) - set(FLOAT_ONLY)):
        found.discard("hover")
    usually = bool(have.intersection(USUALLY_WHEELED))
    if "tank" in have and not usually and "wheels" not in found:  # "a fuel tank truck" is a truck
        found.add("tracks")
    if (usually and not found.intersection(("hover", "water", "tracks", "legs", "rails"))
            and not said_none(WHEEL_PART, f"{name or ''}. {prompt or ''}")):
        found.add("wheels")
    return [m for m in MOVEMENTS if m in found]


def movement_in_force(category: str | None, movement: list[str] | None, name: Any, prompt: Any) -> list[str]:
    """The person's answer, else what the name and description say; empty for other categories."""
    if category != MOVEMENT_CATEGORY:
        return []
    return list(movement) if movement else guess_movement(name, prompt)


def movement_prompt(category: dict[str, Any], force: list[str]) -> tuple[str, str]:
    """(the sentences the step 1 prompt adds, the terms to keep out), from the category's `movement` data. A term is
    never kept out when the thing it names is also ticked."""
    rows = category.get("movement") or {}
    add = " ".join(rows[m]["add"] for m in force if (rows.get(m) or {}).get("add"))
    avoid_words = category.get("movement_avoid_words") or {}
    taken = set(force) | ({"tyres"} if "wheels" in force else set())
    keys = dict.fromkeys(k for m in force for k in (rows.get(m) or {}).get("avoid") or [])
    return add, ", ".join(avoid_words[k] for k in keys if k not in taken and k in avoid_words)


def floats_clear(force: list[str]) -> bool:
    """True when the picture shows the vehicle off the ground: it hovers and nothing it stands on is ticked."""
    return "hover" in force and not set(force).intersection(GROUND_GEAR)


def only_hovers(category: str | None, movement: list[str] | None, name: Any, prompt: Any) -> bool:
    """A vehicle that hovers and does nothing else: the movement in force is exactly hover, and it was ticked or a word of
    the name or the description starts with hover or levitat. The float words alone do not count ("a milk float", "a
    wagon with lanterns floating above it"). The pads edit after a drawing from words and the wheels note ask this."""
    if movement_in_force(category, movement, name, prompt) != ["hover"]:
        return False
    if movement:
        return True
    return any(w.startswith(("hover", "levitat")) for w in _words(name or "") + _words(prompt or ""))


def apply_movement(a: Any, movement: list[str] | None, keep_parts: bool, keep_hover: bool,
                    keep_move: bool = False) -> None:
    """A changed answer to "How does it move?": the wheels part and Hover follow it. Parts the person named and a
    hover they have tuned stay, except under "Does not move", which takes every moving part and the hover off."""
    from . import reference

    if a.category != MOVEMENT_CATEGORY or movement == a.movement:
        return
    before = default_hover(a.category, a.name, a.prompt, a.movement)
    was_still = a.movement == ["none"]
    a.movement = movement
    still = "none" in (movement or [])
    if not keep_parts:
        fallback = [str(n) for n in (reference.category(a.category).get("parts_default") or [])]
        defaults = item_defaults(a.category, a.name, a.prompt, fallback, movement)
        wheel_names = ("wheel", WHEEL_PART)
        kept = [p for p in a.parts
                if not (p["kind"] == "spin" and p["name"].lower() in wheel_names)
                and not (still and p["kind"] in MOVING_KINDS)]
        have = {p["name"].lower() for p in kept}
        a.parts = kept + [p for p in defaults if p["name"].lower() not in have]
    if not keep_move:
        # A vehicle that does not move has nothing for step 5 to make.
        if still and not any(p["kind"] in MOVING_KINDS for p in a.parts):
            a.make_it_move = False
        elif was_still and not still:
            a.make_it_move = True
    if not keep_hover:
        after = default_hover(a.category, a.name, a.prompt, movement)
        untouched = bool(before) and a.hover == hover_values(before)
        if after and (not hover_on(a.hover) or untouched):
            a.hover = hover_values(after)
            a.make_it_move = True
        elif not after and (before or still):
            a.hover = None


def item_defaults(category: str | None, name: Any, prompt: Any, fallback: list[str],
                  movement: list[str] | None = None) -> list[dict[str, str]]:
    """The parts a new asset starts with when the person named none: the moving part the item's own name names (a
    gate gets a gate leaf, a chest a lid, a wheelbarrow a wheel), else the description's, else the category's fallback
    names. Kinds come from the name and the category. An object with no such word and no fallback gets no part.
    A vehicle's wheels come from how it moves (movement_in_force), beside a door or hatch its words name."""
    allowed = kinds_for(category)
    vehicle = category == MOVEMENT_CATEGORY
    force = movement_in_force(category, movement, name, prompt)
    if "none" in force:
        return []
    named: list[dict[str, str]] = []
    for text in (name, prompt):
        words = set(_words(text or ""))
        for names, label, kind in ITEM_PARTS:
            if vehicle and kind == "spin":
                continue
            if kind in allowed and words.intersection(names) and not _no_wheels(label, name, prompt):
                named = [{"name": label, "kind": kind}]
                break
        if named:
            break
    if named and not vehicle:
        return named
    if force:
        return ([{"name": WHEEL_PART, "kind": "spin"}] if set(force).intersection(WHEELED) else []) + named
    # Rows from the category's fallback carry "from": "category": the picture is not asked to draw them (concept.py).
    return [{"name": n, "kind": kind_from_name(n, category), "from": "category"}
            for n in fallback if not _no_wheels(n, name, prompt)] + named


def default_hover(category: str | None, name: Any, prompt: Any,
                  movement: list[str] | None = None) -> dict[str, float] | None:
    """The Hover values a new asset starts with when its name or description names something that floats: a gentle
    bob, or bob plus tilt for a boat. None when nothing names it or the category has no skeleton (HOVER_CATEGORIES).
    A vehicle goes by how it moves: hovering bobs, on the water it bobs and tilts, and a craft held up by rotors alone (a
    drone, a helicopter) bobs too."""
    if category not in HOVER_CATEGORIES:
        return None
    if category == MOVEMENT_CATEGORY:
        force = movement_in_force(category, movement, name, prompt)
        if "water" in force:
            return dict(HOVER_START["boat"])
        hangs = "rotors" in force and not set(force).intersection(GROUND_GEAR + ("wings",))
        return dict(HOVER_START["float"]) if "hover" in force or hangs else None
    words = set(_words(name or "")) | set(_words(prompt or ""))
    if not words.intersection(HOVER_WORDS):
        return None
    return dict(HOVER_START["boat" if words.intersection(HOVER_BOAT_WORDS) else "float"])


def hover_on(values: dict[str, float | bool] | None) -> bool:
    """True when any motion has a value above zero (all at zero is no hover)."""
    return bool(values) and any(float(values.get(m, 0.0)) > 0 for m in HOVER_MOTIONS)


def hover_values(v: dict[str, Any] | None) -> dict[str, float | bool]:
    """Stored hover settings with every key present: a missing slider is 0, a missing circle is off, a missing speed is
    the middle."""
    v = v or {}
    return {**{m: float(v.get(m, 0.0)) for m in HOVER_MOTIONS}, HOVER_CIRCLE: bool(v.get(HOVER_CIRCLE, False)),
            HOVER_SPEED: float(v.get(HOVER_SPEED, HOVER_SPEED_START))}


def clean_hover(v: Any) -> dict[str, float | bool] | None:
    """The four slider values, each 0 to 1, the circle tick and the speed (0 to 1). None when not given. Missing
    sliders count as off, a missing speed as the middle."""
    if v is None:
        return None
    if not isinstance(v, dict):
        raise PartError("Hover is Bob X, Bob Y, Bob Z, Tilt and Speed, each a number from 0 to 1, and circle, true or "
                        "false.")
    unknown = set(v) - set(HOVER_OFF)
    if unknown:
        raise PartError(f"Unknown hover setting '{sorted(unknown)[0]}'. Use bob_x, bob_y, bob_z, tilt, circle or speed.")
    circle = v.get(HOVER_CIRCLE, False)
    if not isinstance(circle, bool):
        raise PartError("Move in a circle is true or false.")
    sliders = {m: _number(v.get(m, 0.0), *HOVER_RANGE, f"The {HOVER_NAMES[m]} slider") for m in HOVER_MOTIONS}
    speed = _number(v.get(HOVER_SPEED, HOVER_SPEED_START), *HOVER_RANGE, "The Speed slider")
    return {**sliders, HOVER_CIRCLE: circle, HOVER_SPEED: speed}


def default_angle(name: str) -> float:
    return DOOR_ANGLE if any(w in DOOR_WORDS for w in _words(name)) else LID_ANGLE


def clean_name(name: Any) -> str:
    text = " ".join(str(name or "").split())
    if not text:
        raise PartError("A part needs a name.")
    if len(text) > NAME_MAX:
        raise PartError(f"A part name can be at most {NAME_MAX} characters: {text[:NAME_MAX]}...")
    return text


def clean_kind(kind: Any, category: str | None) -> str:
    k = str(kind or DEFAULT_KIND).strip().lower()
    if k not in KINDS:
        raise PartError(f"Unknown part kind '{k}'. Use one of: {', '.join(KINDS)}.")
    if k not in kinds_for(category):
        if k in MOVING_KINDS:
            raise PartError(f"A '{k}' part is only for objects with no skeleton: props, vehicles and scenery.")
        raise PartError(f"A '{k}' part is only for humanoid characters so far.")
    return k


def _number(v: Any, lo: float, hi: float, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or not lo <= float(v) <= hi:
        raise PartError(f"{what} must be a number from {lo:g} to {hi:g}.")
    return round(float(v), 3)


def clean_motion(it: dict[str, Any], kind: str, name: str) -> dict[str, Any]:
    """A moving part's settings: side (hinge: where the hinge is, or auto), open_at_rest (the model shows it open, so
    the clips run the other way), angle (hinge, degrees) and distance (slide, share of the piece's depth)."""
    side = str(it.get("side") or "auto").strip().lower()
    if side not in SIDES:
        raise PartError(f"The hinge side is one of: {', '.join(SIDES)}.")
    out: dict[str, Any] = {"side": side, "open_at_rest": bool(it.get("open_at_rest"))}
    if kind == "hinge":
        a = it.get("angle")
        out["angle"] = default_angle(name) if a is None else _number(a, *ANGLE_RANGE, "The opening angle")
    if kind == "slide":
        d = it.get("distance")
        out["distance"] = DEFAULT_DISTANCE if d is None else _number(d, *DISTANCE_RANGE, "The sliding distance")
    return out


def clean_location(loc: Any) -> list[float] | None:
    if loc is None:
        return None
    if not isinstance(loc, (list, tuple)) or len(loc) != 3:
        raise PartError("A location is three numbers: x, y and z in metres.")
    out = []
    for v in loc:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise PartError("A location is three numbers: x, y and z in metres.")
        if abs(float(v)) > COORD_MAX_M:
            raise PartError(f"A location must be within {COORD_MAX_M:g} metres of the model's centre.")
        out.append(round(float(v), 4))
    return out


def normalize(items: Any, category: str | None) -> list[dict[str, str]]:
    """The asset's declared parts: [{name, kind}], names unique without regard to case. Raises PartError."""
    if items is None:
        return []
    if not isinstance(items, list):
        raise PartError("Parts must be a list.")
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for it in items:
        if isinstance(it, str):  # the old label form is not accepted
            raise PartError("Parts are named pieces with a kind now, for example {\"name\": \"cape\", \"kind\": \"sway\"}.")
        if not isinstance(it, dict):
            raise PartError("Each part is a name and a kind.")
        name = clean_name(it.get("name"))
        key = name.lower()
        if key in seen:
            raise PartError(f"The part '{name}' is listed twice.")
        seen.add(key)
        out.append({"name": name, "kind": clean_kind(it.get("kind") or kind_from_name(name, category), category)})
    return out


def read_stored(raw: Any) -> list[dict[str, str]]:
    """The declared parts as stored (db.Asset.parts). Rows in the old label form are not read: they show as no parts."""
    if not isinstance(raw, list):
        return []
    return [dict({"name": str(r["name"]), "kind": str(r.get("kind") or DEFAULT_KIND)},
                 **({"from": "category"} if r.get("from") == "category" else {}))
            for r in raw if isinstance(r, dict) and r.get("name")]


def placed(items: Any, declared: list[dict[str, str]], category: str | None) -> list[dict[str, Any]]:
    """A version's placed parts: [{name, kind, location}]. Each must be declared on the asset with the same kind, and
    a sway part with a location must be a humanoid's. Raises PartError."""
    if not isinstance(items, list):
        raise PartError("Placed parts must be a list.")
    have = {p["name"].lower(): p["kind"] for p in declared}
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for it in items:
        if not isinstance(it, dict):
            raise PartError("Each placed part is a name, a kind and a location.")
        name = clean_name(it.get("name"))
        key = name.lower()
        if key in seen:
            raise PartError(f"The part '{name}' is placed twice.")
        seen.add(key)
        if key not in have:
            raise PartError(f"'{name}' is not a declared part of this character.")
        kind = clean_kind(it.get("kind") or have[key], category)
        if kind != have[key]:
            raise PartError(f"'{name}' is declared as {have[key]}, not {kind}.")
        if kind in MULTI_POINT_KINDS:
            locs = [clean_location(x) for x in (it.get("locations") or [])]
            if any(x is None for x in locs):
                raise PartError(f"Each point of a {kind} part is three numbers in metres.")
            if len(locs) > MAX_POINTS:
                raise PartError(f"A {kind} part takes at most {MAX_POINTS} points.")
            row = {"name": name, "kind": kind, "location": None, "locations": locs}
            if kind in MOVING_KINDS:
                row.update(clean_motion(it, kind, name))
            out.append(row)
        else:
            out.append({"name": name, "kind": kind, "location": clean_location(it.get("location")), "locations": []})
    return out


def read_placed(path: Path | None) -> list[dict[str, Any]]:
    """A version's parts.json as a list (an unreadable or missing file is no parts)."""
    if path is None or not Path(path).is_file():
        return []
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rows = doc.get("parts") if isinstance(doc, dict) else None
    return [r for r in rows or [] if isinstance(r, dict) and r.get("name")]


def read_hover(path: Path | None) -> dict[str, float | bool] | None:
    """The Hover values stored in a version's parts.json (None when the file or the key is missing)."""
    if path is None or not Path(path).is_file():
        return None
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    v = doc.get(FILE_HOVER) if isinstance(doc, dict) else None
    if not isinstance(v, dict):
        return None
    return hover_values(v)


def write_placed(path: Path, parts: list[dict[str, Any]], hover: dict[str, float | bool] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = {"parts": parts}
    if hover is not None:
        doc[FILE_HOVER] = clean_hover(hover)
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return path


def for_springs(placed_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The sway parts that have a location, for blender/springs.py --declared: [{name, kind, location}]."""
    return [{"name": r["name"], "kind": r["kind"], "location": r["location"]}
            for r in placed_rows if r.get("kind") == "sway" and r.get("location")]


def for_stiff(placed_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The stiff parts that have points, for blender/worn_region.py --points: [{name, locations}] (WP-69)."""
    return [{"name": r["name"], "locations": r["locations"]}
            for r in placed_rows if r.get("kind") == "stiff" and r.get("locations")]


def for_moving(placed_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The moving parts that have points, for blender/moving_parts.py --parts (WP-29): [{name, kind, locations, side,
    open_at_rest, angle or distance}]."""
    keys = ("name", "kind", "locations", "side", "open_at_rest", "angle", "distance")
    return [{k: r[k] for k in keys if k in r} for r in placed_rows if r.get("kind") in MOVING_KINDS and r.get("locations")]


def for_shape(declared: list[dict[str, str]], placed_rows: list[dict[str, Any]], category: str | None) -> list[dict[str, Any]]:
    """The declared parts with no points on this version that the Blender pass finds by shape, as rows with no locations
    (blender/moving_parts.py find_pieces), with the settings a placed part starts with: on a prop or a vehicle
    (SHAPE_CATEGORIES), a spin part that is not named for blades and a hinge named for a lid (LID_WORDS). Doors, gates,
    other hinges, slides, propellers and every other category stay for the person to mark. A vehicle's wheels also carry
    `rolls`: only round pieces that can roll it along count."""
    if category not in SHAPE_CATEGORIES:
        return []
    have = {r["name"].lower() for r in for_moving(placed_rows)}
    return [{"name": p["name"], "kind": p["kind"], "locations": [], "side": "auto", "open_at_rest": False,
             **({"angle": default_angle(p["name"])} if p["kind"] == "hinge" else {}),
             **({"rolls": True} if p["kind"] == "spin" and category == MOVEMENT_CATEGORY else {})}
            for p in declared
            if p["name"].lower() not in have
            and ((p.get("kind") == "spin" and not names_rotor(p["name"])) or (p.get("kind") == "hinge" and any(w in LID_WORDS for w in _words(p["name"]))))]


def for_run(declared: list[dict[str, str]], points: list[dict[str, Any]], category: str | None) -> list[dict[str, Any]]:
    """The rows the Blender pass gets: the placed parts (for_moving) and the ones it looks for itself (for_shape). A vehicle's
    wheels with points carry `rolls` (a point says "a wheel is here"), and `search` when they are its only wheels: marking a
    missed wheel does not lose the ones the search finds."""
    wheels = [p["name"].lower() for p in declared if p.get("kind") == "spin" and names_wheel(p["name"])]
    own = [r for r in points if category == MOVEMENT_CATEGORY and r["name"].lower() in wheels]
    rows = [{**r, "rolls": True, **({"search": True} if len(wheels) == 1 else {})} if r in own else r for r in points]
    return rows + for_shape(declared, points, category)


def unplaced_moving(declared: list[dict[str, str]], placed_rows: list[dict[str, Any]]) -> list[str]:
    """The declared moving parts (hinge, spin, slide) with no points on this version, for the rig step's check."""
    have = {r["name"].lower() for r in for_moving(placed_rows)}
    return [p["name"] for p in declared if p.get("kind") in MOVING_KINDS and p["name"].lower() not in have]


def view(declared: list[dict[str, str]], placed_rows: list[dict[str, Any]], applies: bool) -> dict[str, Any]:
    """What the API answers: the asset's declared parts, this version's placed parts and whether the rig step reads
    them (a rig version only)."""
    loc = {r["name"].lower(): r for r in placed_rows}
    rows = []
    for p in declared:
        r = loc.get(p["name"].lower()) or {}
        row = {"name": p["name"], "kind": p["kind"], "location": r.get("location"), "locations": r.get("locations") or []}
        if p["kind"] in MOVING_KINDS:
            row.update({"side": r.get("side") or "auto", "open_at_rest": bool(r.get("open_at_rest"))})
            if p["kind"] == "hinge":
                row["angle"] = r.get("angle", default_angle(p["name"]))
            if p["kind"] == "slide":
                row["distance"] = r.get("distance", DEFAULT_DISTANCE)
        rows.append(row)
    return {"parts": rows, "placed": placed_rows, "applies_to_rig": applies}
