"""Plain word rules that read a typed change at steps 4 (Clean up) and 5 (Make it move) into actions the app already has.

`read(step, category, text)` returns (actions, not_understood). An action is {"action": name, "arg": value or None}
from data/change_actions.yaml. Nothing is proposed for a clause the rules do not clearly understand: refusing is the
safe answer, and a wrong action is far worse than none. A clause that only asks to leave something alone asks for
nothing. Left and right are the character's own. No number is made up here.
"""

from __future__ import annotations

import re
from typing import Any

STEPS = ("prep", "rig")

NEG = (r"\b(no|not|none|never|don'?t|do not|doesn'?t|does not|isn'?t|is not|aren'?t|are not|won'?t|shouldn'?t|should not|"
       r"cannot|can'?t|without|stop|except|unless|only|leave|keep|avoid|rather than|instead of)\b")
REMOVE = r"\b(remove|delete|drop|get rid of|take (?:out|off|away)|turn off|switch off|disable|skip|lose)\b"
KEEP_ONLY = r"^(please )?(and |but )?(no need to (?:change|touch|alter)|keep|leave|don'?t (?:touch|change|move|alter)|do not (?:touch|change|move|alter))\b"
NUMBER = r"(\d+(?:\.\d+)?)"
OFF_TOPIC = (r"\b(footsteps?|sounds?|music|audio|voices?|dialog\w*|story|quests?|lore|multiplayer|server|scripts?|source code|c#|ai|"
             r"behaviou?r|inventory|damage|health bar|score|level design|enem(?:y|ies)|price|sell|upload|publish|steam|app store|play store|"
             r"weather(?!ing)|physics engine|particles?|trailer|email|save game|shader code)\b")
MOVES = {
    "idle": r"idle|stand(?:ing)? still", "walk": r"walk(?:s|ing)?(?: cycle| animation| move)?", "run": r"run(?:s|ning)?(?! out)|sprint\w*",
    "turn": r"turn(?:ing)? (?:animation|move|on the spot)|turn on the spot", "attack": r"attack\w*", "hit": r"hit reaction|get(?:ting)? hit",
    "death": r"death|dying|die", "jump": r"jump\w*", "crouch": r"crouch\w*", "roll": r"dodge roll|roll(?:ing)?(?: animation| move)?",
    "interact": r"interact\w*", "flap": r"flap\w*", "glide": r"glid\w+", "takeoff": r"take ?-?off", "land": r"landing",
    "slither": r"slither\w*",
}
REGIONS = {"head": "head", "neck": "neck", "chest": "chest", "hips": "hips?", "tail": "tail", "upper_arm": "upper ?arm",
           "forearm": "forearm|lower arm", "thigh": "thigh|upper leg", "shin": "shin|lower leg", "wing": "wing"}
SIDED = ("upper_arm", "forearm", "thigh", "shin", "wing")
SURFACE = (r"\b(wear|worn|scuff\w*|scratch\w*|dirt\w*|rust\w*|moss\w*|mud\w*|blood\w*|stain\w*|weather(?:ed|ing)|paint\w*|colou?r\w*|"
           r"darker|lighter|brighter|red|blue|green|yellow|black|white|brown|gold\w*|silver|gr[ae]y|purple|orange|pink|"
           r"repaint\w*|spots|vines|dark|lighten\w*|plastic|textures?|reflections?|gloss\w*|moss\w*|rust\w*|pattern\w*|logo|symbol|stripes?|tattoo|freckles?|scars?|shin(?:y|ier)|matte|rough(?:er)?|grime|burn\w*|cracks?)\b")
EXPORT_WORDS = r"\b(lods?|detail levels?|levels? of detail|collider|collision|fbx|glb|unity|sprites?\w*|export\w*|unreal|hand ?off)\b"


MOVING_PARTS = r"\b(doors?|lids?|drawers?|gates?|hatch|shutters?|bridge|wheels?|propeller|blades? of the windmill|windmill)\b"
# The asset is too heavy for the machine: fewer triangles, not a paler colour.
HEAVY = (r"\btoo heavy\b|\b(?:game|model|file) is (?:too )?(?:heavy|slow)\b|\bruns? (?:smoother|faster|better) on\b|"
         r"\b(?:cut|reduce|fewer) (?:the )?(?:polys|polygons|triangles)\b")
def has(pattern: str, text: str) -> bool:
    return re.search(pattern, text) is not None


def clauses(text: str) -> list[str]:
    t = re.sub(r"\s+", " ", text.lower().replace("’", "'")).strip()
    split = (r" just (?=make|clean|fix|smooth)|[.;!]+(?=\s|$)|,? (?:and then|then|and also|but|also|plus) |,(?=\s)"
             r"| and (?=(?:make|add|remove|set|turn|drop|give|keep|leave|don'?t|take|fix|put|change|use|delete|smooth|paint|"
             r"include|export|play|no) )")
    return [c.strip(" ?") for c in re.split(split, t) if c and c.strip(" ?")]


def side(c: str) -> str:
    left = has(r"\bleft\b", c)
    right = has(r"\bright\b(?! (?:now|away|size|height|place|way|amount|spot|after|before|there|here|thing))", c)
    if left and right or has(r"\bboth (?:sides|arms|hands|legs)\b", c):
        return "both"
    if left:
        return "left"
    if right:
        return "right"
    for s in ("back", "front", "top", "bottom"):
        if has(rf"\b(?:the|on|at|from|its|his|her|their) (?:the )?{s}\b", c):
            return s
    return "any"


def on_off(c: str) -> str | None:
    """'on' or 'off', or None when the clause's polarity is not clear (two negations, or except, unless, only)."""
    if has(r"\b(only|except|unless|rather than|instead of)\b", c) or len(re.findall(NEG + "|" + REMOVE, c)) > 1:
        return None
    return "off" if has(REMOVE, c) or has(r"\b(no|not|without|stop|don'?t|do not|off|shouldn'?t|should not)\b", c) else "on"


def more_or_less(c: str) -> str | None:
    if has(NEG, c):
        return None
    up = has(r"\b(more|stronger|increase\w*|higher|sharper|crisper|extra|bigger|larger|boost)\b", c)
    down = has(r"\b(less|fewer|weaker|reduce\w*|lower|softer|lighter|smaller|cut|decrease|too (?:strong|many|much|heavy))\b", c)
    return None if up == down else ("up" if up else "down")


def act(name: str, arg: Any = None) -> list[dict[str, Any]]:
    return [{"action": name, "arg": arg}]


def stated_size(c: str) -> dict[str, Any] | None:
    m = re.search(NUMBER + r"\s*-?\s*(mm|cm|centimet(?:re|er)s?|m\b|met(?:re|er)s?|ft\b|feet|foot|inch(?:es)?)", c)
    if not m:
        return None
    unit = m[2]
    scale = 0.001 if unit == "mm" else 0.01 if unit.startswith("c") else 0.3048 if unit[0] == "f" else 0.0254 if unit[0] == "i" else 1.0
    axis = ("height" if has(r"\b(tall|high|height)\b", c) else "length" if has(r"\b(long|length)\b", c)
            else "width" if has(r"\b(wide|width|across)\b", c) else "any")
    return {"action": "size", "arg": {"m": round(float(m[1]) * scale, 4), "axis": axis}}


# A size that belongs to a part ("a 2 m sword") is not the asset's size.
PART_NOUNS = (r"\b(sword|blade|door|hat|helmet|handle|wheel|window|tail|horns?|arms?|legs?|belt|strap|hole|gap|stripe|cape|"
              r"staff|spear|shield|wall|roof|chimney|antenna|ears?|nose|head|wings?|neck)s?\b")


def other_step(c: str, here: str) -> str | None:
    """The step a clause belongs to when its words name that step's things, else None."""
    if has(EXPORT_WORDS, c) and here != "export":
        return "go_export"
    if has(r"\b(hit ?box\w*|hover(?:s|ing)?|skeleton|bones?|rig(?:ged|ging)?|animat\w*|walk cycle|attack move)\b", c) and here != "rig":
        return "go_rig"
    if here != "prep" and (has(r"\b(pivot|faces the wrong way|facing|metres tall|meters tall|real size)\b", c) or stated_size(c)):
        return "go_prep"
    if here not in ("mesh", "rig") and has(r"\b(triangles?|polygons?|poly ?count)\b", c):
        return "go_mesh"
    return None


def _prep(c: str, cat: str) -> list[dict[str, Any]] | None:
    if has(MOVING_PARTS, c) and has(r"\b(open\w*|slid\w*|spin\w*|swing\w*)\b", c):
        return None if has(NEG, c) else act("go_rig")
    if has(HEAVY, c):
        return None if has(NEG, c) else act("go_mesh")
    if has(r"\b(should be|turn (?:this|it) into) (?:a|an)\b", c):
        return None if has(NEG, c) else act("go_concept")
    size = stated_size(c)
    if size:
        whole = has(r"\b(tall|high|long|wide|height|length|width|big|size|metres|meters|scale|should be|make (?:it|him|her|them))\b", c)
        return [size] if whole and not has(NEG, c) and not has(PART_NOUNS, c) else None
    if has(r"\b(pivot|origin)\b", c):
        if has(r"\b(don'?t|do not)\b", c):
            return None
        wanted = re.sub(r"\b(not|instead of|rather than) (?:at )?(?:the )?\w+", "", c)
        base = has(r"\b(base|bottom|feet|floor|ground)\b", wanted)
        centre = has(r"\b(cent(?:er|re)|middle)\b", wanted)
        return None if base == centre else act("pivot", "base" if base else "center")
    if has(r"\b(facing|faces|face) (?:is )?(?:the )?(?:wrong|backwards?|sideways)|\bfront is\b|turn (?:it|the model) (?:around|round)|"
           r"\brotate\b|\bfaces? the other way", c):
        return None if has(NEG, c) else act("face_forward")
    if has(r"\b(flat|facet\w*) shad|\bsmooth shad|\bfacets?\b|\bfaceted\b|\blow ?-?poly look", c):
        way = on_off(c)
        if way is None:
            return None
        flat = has(r"flat|facet|low ?-?poly", c)
        return act("shading", "flat" if flat == (way == "on") else "smooth")
    if has(r"\b(symmetr\w*|mirror\w*)\b", c):
        way = on_off(c)
        return act("symmetric", way) if way else None
    if cat == "humanoid":
        if has(r"\b(different|new|another) face\b", c):
            return None if has(NEG, c) else act("new_face")
        if has(r"\bhair\b.*\b(long|longer|short|shorter|braid\w*|curly|straight)\b|\bhair ?style\b|\bdifferent hair(?:cut)?\b|\bnew hair\b|\bbald\b", c):
            return None if has(NEG, c) else act("hair_style")
        if has(r"\bhair\b|\bstrands?\b", c) and has(r"\b(detail|strands?|shading)\b", c):
            way = more_or_less(c)
            if way:
                return act("hair_detail", "stronger" if way == "up" else "weaker")
            switch = on_off(c)
            return act("hair_detail", switch) if switch and has(REMOVE + r"|\b(no|without|turn (?:on|off))\b", c) else None
        if has(r"\bsmudg\w*|\bseams?\b", c) and has(r"\b(cheeks?|ears?|neck)\b", c):
            return None if has(KEEP_ONLY, c) else act("cheek_paint_off")
        if has(r"\b(face paint\w*|painted face|match(?:ing)? the face|paint(?:ing)? (?:of |on )?the face)\b", c):
            way = more_or_less(c)
            if way:
                return act("face_paint", "stronger" if way == "up" else "weaker")
            switch = on_off(c)
            return act("face_paint", switch) if switch and has(REMOVE + r"|\b(no|stop|don'?t|turn (?:on|off))\b", c) else None
    if has(r"\b(painted|baked)[ -](?:on |in )?(?:shadows?|lighting)\b|\bdelight\b|\bremove (?:the |all )?shadows\b", c):
        return act("remove_shadows", "on") if has(REMOVE, c) and not has(r"\b(don'?t|do not|not|keep)\b", c) else None
    if has(r"\bglow\w*\b|\blight(?:s|ed)? up\b|\bemissi\w*", c):
        return None if has(NEG + "|" + REMOVE, c) else act("touch_up_glow")
    if has(r"\b(bigger|smaller|larger|scale (?:it )?(?:up|down)|too (?:big|small|large|tall|short)|taller|shorter)\b", c) and not has(NEG, c) \
            and has(r"\b(it|him|her|them|model|whole|thing|asset|character|size|scale)\b|^(?:a bit |much |way )?(?:bigger|smaller|taller|shorter)$", c) \
            and not has(PART_NOUNS, c):
        return act("size_ask")
    step = other_step(c, "prep")
    if step:
        return None if has(NEG, c) else act(step)
    if has(r"\b(fused|fingers?|missing (?:a |an |the |his |her )?(?:arm|leg|hand|finger|wheel)|thicker|thinner|longer|wider)\b", c):
        return None if has(NEG, c) else act("go_mesh")
    if has(r"\b(bumps?|dents?|spikes?|lumps?|bumpy|lumpy|flatten|smooth out|smooth (?:the|this|that|down)|stray|floating (?:piece|bit)|"
           r"jagged|poking|spiky|soften|trim|flush)\b", c):
        return None if has(NEG, c) else act("touch_up_shape", side(c))
    if has(r"\b(give|add|put|should wear|is wearing)\b.*\b(hat|helmet|cape|cloak|armou?r|boots|glasses|backpack|beard|wings)\b", c):
        return None if has(NEG, c) else act("go_concept")
    if has(SURFACE, c) and len(c.split()) > 1:
        # "not so shiny" asks for a change; other negations do not.
        if has(NEG, c) and not has(r"\bnot (?:so|as|quite so)\b|\bless\b", c):
            return None
        return act("touch_up_describe", side(c))
    return None


def _rig(c: str, cat: str) -> list[dict[str, Any]] | None:
    if has(r"hit ?-?box\w*|\bhit (?:shapes?|volumes?|capsules?)\b", c):
        regions: list[str] = []
        for key, pattern in REGIONS.items():
            if has(rf"\b(?:{pattern})s?\b", c):
                if key in SIDED:
                    s = side(c)
                    if s == "both":
                        regions += [f"{key}_l", f"{key}_r"]
                    elif s in ("left", "right"):
                        regions.append(f"{key}_{s[0]}")
                    else:
                        return None
                else:
                    regions.append(key)
        if regions:
            way = on_off(c)
            if way is None or has(r"\b(bigger|smaller|snug\w*|tight\w*|loose\w*)\b", c):
                return None
            if way == "on" and not has(r"\b(add|include|give|put|want|need|turn on)\b", c):
                return None
            return [{"action": "hitbox_region_off" if way == "off" else "hitbox_region_on", "arg": r} for r in regions]
        if has(r"\b(arms?|legs?|foot|feet|hands?|left|right)\b", c):
            return None
        if has(r"^(?:i )?(?:please )?(?:no|remove|delete|drop|turn off|get rid of|without|don'?t (?:want|need|add)(?: any)?|"
               r"do not (?:want|need|add)(?: any)?)(?: the| all| all the)? hit ?-?box\w*(?: please)?$", c):
            return act("hitboxes", "none")
        if has(NEG + "|" + REMOVE, c):
            return None
        for fit, pattern in (("snug", r"\b(snug\w*|tight\w*|closer|smaller)\b"), ("loose", r"\b(loose\w*|roomier|bigger|larger|more room)\b")):
            if has(pattern, c):
                return act("hitbox_fit", fit)
        if has(r"\b(detailed|more detail\w*|more accurate)\b", c):
            return act("hitboxes", "detailed")
        if has(r"\b(simple|simpler|simplify|fewer)\b", c):
            return act("hitboxes", "simple")
        return None
    if has(r"\b(fused|stuck|joined|glued|attached)\b", c):
        if has(NEG, c):
            return None
        if has(r"\b(arms?|elbows?|hands?)\b", c):
            s = side(c)
            return act("separate_arm", s if s in ("left", "right") else "both")
        return act("go_mesh") if has(r"\b(legs?|fingers?)\b", c) else None
    if has(r"\b(hat|helmet|hood|headscarf|veil)\b", c) and has(r"\b(sway\w*|wobbl\w*|swing\w*|bounc\w*|flop\w*)\b", c):
        return act("head_sway", "hair") if on_off(c) == "off" else None
    if has(r"\b(glossy|matte|shin(?:y|ier))\b", c):
        return None if has(NEG, c) else act("go_prep")
    if has(r"\b(cape|cloak|ponytail|braid|spring ?bones?|springs|skirt|scarf|tail)\b", c) \
            and has(r"\b(sway\w*|swing\w*|mov\w+|flow\w*|stiff|bounc\w*|jiggl\w*|wobbl\w*|spring\w*)\b", c):
        way = on_off(c)
        if way is None:
            return None
        if has(r"\bstiff\b", c):
            return act("points", side(c)) if way == "on" else None
        return act("sway", way)
    if has(r"\b(hover\w*|float\w*|bob(?:s|bing)?|levitat\w*|tilt\w*)\b", c):
        return None if has(NEG, c) else act("hover")
    if has(r"\b(hinges?|doors?|lids?|drawers?|wheels?|hatch|propeller|gears?|gates?|bridge|windmill|blades)\b", c) \
            and has(r"\b(open\w*|spin\w*|swing\w*|slid\w*|turn\w*|hinge\w*|rotat\w*|mov\w+|roll\w*|raise\w*|lift\w*)\b", c):
        return None if has(NEG, c) else act("points", side(c))
    if has(r"\b(stiff|rigid)\b", c) and not any(has(rf"\b(?:{p})\b", c) for p in MOVES.values()):
        return None if has(NEG, c) else act("points", side(c))
    if has(r"\barms?\b", c) and has(r"\b(close\w*|tuck\w*|further|farther|wider|away|apart|out)\b", c):
        if has(NEG + r"|\b(left|right)\b", c):
            return None
        return act("arm_pose", "close" if has(r"\b(closer|tuck\w*)\b", c) or (has(r"\bclose\b", c) and not has(r"\btoo close\b", c)) else "open")
    if has(r"\b(left|right)\b", c) and has(r"\b(hands?|arms?|fingers?|legs?|foot|feet)\b", c):
        return None  # the resting pose settings cover both sides at once
    if has(r"\b(fists?|clench\w*)\b", c):
        return act("hand_pose", "fist") if on_off(c) == "on" else None
    if has(r"\bhands? (?:more )?open\b|\bopen (?:the )?hands\b|\bflat hands\b", c):
        return None if has(NEG, c) else act("hand_pose", "open")
    if has(r"\bfingers?\b.*\bcurl\w*|\bcurl\w*\b.*\bfingers?\b", c):
        way = more_or_less(c)
        return act("finger_curl", "more" if way == "up" else "less") if way else None
    if has(r"\bneutral (?:pose|clip)\b", c):
        way = on_off(c)
        return act("neutral_clip", way) if way else None
    if has(r"\b(re-?rig|rig (?:it )?again|new skeleton|different skeleton|bones again|redo the (?:bones|skeleton|rig))\b", c):
        return None if has(NEG, c) else act("rig_again")
    if has(r"\b(before|after) (?:it|he|she|they) (?:attacks?|jumps?|runs?|walks?)\b", c):
        return None if has(NEG, c) else act("moves_panel")
    if has(r"\b(add|give|need|want)\b.*\bbones? (?:for|to|in)\b", c):
        return None if has(NEG, c) else act("points", side(c))
    found = [k for k, pattern in MOVES.items() if has(rf"\b(?:{pattern})\b", c)]
    if not found and has(r"\b(all|the|every) (?:moves|animations|clips)\b|^(?:everything|animations?|moves)\b", c):
        if has(NEG, c):
            return None
        for name, arg, pattern in (("move_speed", "fast", r"\b(faster|speed up|quicker|too slow)\b"),
                                   ("move_speed", "slow", r"\b(slower|slow down|too fast)\b"),
                                   ("move_size", "big", r"\b(bigger|larger|exaggerat\w*|more dramatic|too small)\b"),
                                   ("move_size", "small", r"\b(smaller|subtler|calmer|tone (?:it |them )?down|too big)\b")):
            if has(pattern, c):
                return act(name, arg)
        return None
    if found:
        if has(r"\b(faster|slower|bigger|smaller|speed|slow|fast|quick\w*|heavier|angrier|smoother|looks?|feels?|stride|limp\w*|"
               r"sneak\w*|change|different|replace|swap|move better)\b", c):
            return None if has(r"\b(no|not|don'?t|do not|without|keep|leave)\b", c) else act("moves_panel")
        if re.match(r"^(?:please )?(?:i )?(?:only|just)(?: need| want| keep)?", c):
            return None if has(r"\b(no|not|don'?t|except|without)\b", c) else act("move_only", sorted(found))
        way = on_off(c)
        if way == "off" and has(REMOVE + r"|\b(no|without|don'?t (?:need|want|include)|do not (?:need|want|include))\b", c):
            return [{"action": "move_remove", "arg": f} for f in found]
        if way == "on" and has(r"\b(add|include|give|needs?|want|also|missing)\b", c) \
                and not has(r"\b(while|holding|with (?:a|his|her|the)|two|combo|double|backwards?|sideways)\b", c):
            return [{"action": "move_add", "arg": f} for f in found]
        return None
    if has(r"\b(add|give|want|need)\b.*\b(danc\w+|wave|waving|salute|clap\w*|sit\w*|climb\w*|swim\w*|fly\w*|kick\w*|punch\w*|spell|"
           r"cast\w*|block\w*|emote|victory|cheer\w*|reload\w*|shoot\w*)\b", c):
        return None if has(NEG, c) else act("moves_panel")
    if has(EXPORT_WORDS, c) or has(r"\b(lower[- ]detail|far away)\b", c):
        return None if has(NEG, c) else act("go_export")
    if has(NEG, c):
        return None
    if stated_size(c) or has(r"\b(textures?|colou?rs?|face paint\w*|pivot|facing|taller|shorter)\b", c):
        return act("go_prep")
    return act("go_mesh") if has(r"\b(triangles?|polys|polygons?)\b", c) else None


READERS = {"prep": _prep, "rig": _rig}


def read(step: str, category: str, text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """(actions, the clauses that were not understood)."""
    reader = READERS[step]
    actions: list[dict[str, Any]] = []
    unread: list[str] = []
    parts = clauses(text)
    if step == "rig" and re.match(r"\s*(?:please )?(?:i )?(?:only|just)\b", text.lower()):
        parts = [" ".join(text.lower().replace(",", " ").split())]  # "only idle, walk and run" is one list
    heavy = has(HEAVY, text.lower())
    for c in parts:
        if heavy and step == "prep" and has(r"\blighter\b", c):
            c = "too heavy"
        if has(KEEP_ONLY, c) and not has(r"\b(only|just)\b", c):
            continue  # asks to leave something alone
        got = None if has(OFF_TOPIC, c) else reader(c, category)
        if got:
            actions += [g for g in got if g not in actions]
        else:
            unread.append(c)
    return actions, unread
