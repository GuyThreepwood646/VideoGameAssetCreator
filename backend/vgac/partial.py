"""A step 1 picture drawn from the person's one picture: the whole thing from part of it ("part"), a finished picture
from the person's own rough or uncoloured drawing ("drawing", whole or a part), or the whole picture changed as the
person asked ("change"). The words of that drawing, the answers it is drawn from, the demo pictures that go along for
their meaning only, and the two checks of its result. No card calls: compose.py runs the drawing (compose._complete)
and stores the answers (metrics.drawn).

A category offers an answer only in the looks its yaml lists (`complete: {part, change, drawing}`), filled look by look
by the in-app trial; with empty lists nothing is offered and nothing here runs.

Build (Asset.build, and the mark's answers): {"shows": "part" | "whole", "drawing": bool, "what": the noun line with its
article (things, a part or a drawing), "details": what should be added or different}. A whole picture that is not a
drawing, with nothing asked, is None: today's upload.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import HTTPException
from PIL import Image

from . import declared_parts, guidance, reference

ANSWERS = ("part", "change", "drawing")
BUILD_KEYS = ("shows", "drawing", "what", "details")
WHAT_MAX = 120
DETAILS_MAX = 400
FACE_MIN = 128  # the smallest side of a kept face crop, as compose.CLOSEUP_MIN
CUT_MIN_SHARE = 0.03  # a cut-out under this share of the frame is no drawing
LIMB_MARGIN = 0.04  # a limb line point counts within this share of the picture's height of the cut-out
LIMB_SHARE = 0.5  # and each limb line needs at least this share of its points counted
LIMBS = ((2, 3), (3, 4), (5, 6), (6, 7), (8, 9), (9, 10), (11, 12), (12, 13))  # pose_control.points pairs
FACE_POINTS = (0, 2, 5, 9, 10)  # nose, both eyes, both mouth corners (MediaPipe pose)
HELMETS = ["helmet", "helm", "helmeted", "great helm", "full helm"]
COLOURS = ("red orange yellow green blue purple violet pink brown black white grey gray silver gold golden teal turquoise "
           "cyan navy beige cream maroon").split()

# The words (frozen by the confirm card run). Never list features to keep: naming them made the painter add them. One
# head sentence for everyone.
COPY = "copy the head exactly as it is in Picture 1, adding nothing to it"
PERSON_PART = ("Draw one new full-body picture of the same person as in Picture 1. Picture 1 shows only part of them: {copy}, "
               "and draw the whole rest of the body from head to feet.")
THING_PART = ("Picture 1 shows only part of {a_what}. Draw one new picture of the complete {what}. Keep the design, shapes, "
              "colours, materials and details that Picture 1 shows, and invent the missing parts so that they match it.")
# A drawing is finished and coloured: the leads say so and keep whatever colour it has, never more of it than it shows.
PERSON_DRAWING_WHOLE = ("Picture 1 is a drawing of a character. Draw one new full-body picture of that same character, "
                        "finished and fully coloured, with exactly the same design, shape, parts and proportions as the "
                        "drawing: {copy}. Where the drawing has colours, keep them.")
PERSON_DRAWING_PART = ("Picture 1 is a drawing of part of a character. Draw one new full-body picture of that same character, "
                       "finished and fully coloured: {copy}, and draw the whole rest of the body from head to feet. Where the "
                       "drawing has colours, keep them.")
THING_DRAWING_WHOLE = ("Picture 1 is a drawing of {a_what}. Draw the finished, fully coloured {what} with exactly the same "
                       "design, shape, parts and proportions as the drawing. Where the drawing has colours, keep them.")
THING_DRAWING_PART = ("Picture 1 is a drawing of only part of {a_what}. Draw one new, finished and fully coloured picture of "
                      "the complete {what}. Keep the design, shapes and details that the drawing shows and any colours it "
                      "has, and invent the missing parts so that they match it.")
# A demo picture goes to the painter's text side only (graphs.qwen_edit.understood_graph): it says what a thing means,
# and its shape and colour cannot reach the picture. The sentence names what it is for and that nothing else is taken.
DEMO = "Picture {n} only shows what {shows} look like; nothing else is taken from it."
FOLLOW = "Where the next sentences ask for something different from Picture 1, follow them."
THAT = "It is {a_what}."
SHOWN = "It floats on the round glowing hover pads that Picture 1 shows, one at each corner, in place of wheels."
CHANGE = ("Change this picture: {details} Everything else stays exactly the same: the same {kept}, colours, view, size and "
          "position, plain light grey background.")
KEPT_PERSON = "body, face and clothes"
KEPT_THING = "shape, parts"
LIGHT_PERSON = "The light is even from every side, with no shadows on the face or body."
LIGHT_THING = "The light is even from every side, with no shadows on the subject and no floor shadow."
STYLED = "The whole figure, face and hair included, is drawn in that same style, not photographed."
DONT_PERSON = "Do not copy the background, pose, light or camera angle of Picture 1."
DONT_THING = "Do not copy the background, light or cropping of Picture 1."
GUIDE = ("Picture {n} is a stick figure that sets only the pose: the person stands exactly in that pose, the head, hands and "
         "feet where the stick figure has them. Do not draw the stick figure.")
PHOTO_LOOK = "realistic_pbr"  # the one look whose people are not told to be drawn in a style


# --- what is offered --------------------------------------------------------------------------------------------------


def _complete(category: str) -> dict[str, Any]:
    try:
        return reference.category(category).get("complete") or {}
    except Exception:  # noqa: BLE001  (an unknown category offers nothing)
        return {}


def offered(category: str, look: str | None, answer: str) -> bool:
    """The look is in the category's list for this answer ("part", "change" or "drawing")."""
    return bool(look) and look in (_complete(category).get(answer) or [])


def offers_any(category: str) -> bool:
    c = _complete(category)
    return any(c.get(k) for k in ANSWERS)


def public(c: dict[str, Any]) -> dict[str, Any] | None:
    """GET /api/categories' `complete`: the lists and chips, or None when the category has no key."""
    comp = c.get("complete")
    if not comp:
        return None
    return {**{k: list(comp.get(k) or []) for k in ANSWERS}, "chips": [dict(x) for x in comp.get("chips") or []]}


def size(category: str) -> tuple[int, int]:
    w, h = _complete(category).get("size") or (1024, 1024)
    return int(w), int(h)


def guided(category: str) -> bool:
    return _complete(category).get("guide") == "skeleton"


def drawn_anew(build: dict[str, Any] | None) -> bool:
    """A new picture is drawn from the person's one (a part or a drawing), as opposed to the whole picture edited."""
    return bool(build) and (build.get("shows") == "part" or bool(build.get("drawing")))


def guide_for(category: str, build: dict[str, Any] | None) -> bool:
    """The stick figure goes along: a part in a guided category; a drawing only where `complete.drawing_guide` is true,
    because a drawing sets its own pose and proportions."""
    if not drawn_anew(build) or not guided(category):
        return False
    return bool(_complete(category).get("drawing_guide")) if build.get("drawing") else True


def view_lead(category: dict[str, Any]) -> str:
    """The view words a drawing opens with: `complete.view_lead` when the key is there ("" for none), else the
    category's own view_lead, which was written to open a description."""
    comp = category.get("complete") or {}
    return str(comp["view_lead"] if "view_lead" in comp else category.get("view_lead") or "").strip()


def _wordset(*texts: str | None) -> set[str]:
    return {w for t in texts for w in re.findall(r"[a-z]+", (t or "").lower())}


def demos(category: str, look: str | None, build: dict[str, Any] | None, movement: list[str] | None) -> list[dict[str, str]]:
    """The demo pictures that go along with a part or a drawing, for their meaning only: [{picture, shows}], at most
    two. A gear demo of `complete.demos` when its key is an answered way of moving, or one of its `words` is in the noun
    line or the details; then the look's demo of `complete.look_demos`. Empty tables send none."""
    if not drawn_anew(build):
        return []
    comp = _complete(category)
    said = _wordset(build.get("what"), build.get("details"))
    out = []
    for key, d in (comp.get("demos") or {}).items():
        if key in (movement or []) or said & set(d.get("words") or []):
            out.append({"picture": str(d["picture"]), "shows": str(d["shows"])})
            break
    d = (comp.get("look_demos") or {}).get(look or "")
    if d:
        out.append({"picture": str(d["picture"]), "shows": str(d["shows"])})
    return out


# --- the noun line ------------------------------------------------------------------------------------------------------

SHORT = {"mr", "mrs", "ms", "dr", "st", "no", "vs", "jr", "sr"}
BARE = r"(?:\d+|two|three|four|five|six|some|several|many|both|with|which|who)\b"
PART = (r"(?:close-?up|photo|picture|drawing|sketch|view|front|back|rear|left|right|top|bottom|upper|lower|side|corner|half|"
        r"part|piece|section|head|face|bust|body|cab|end)")
LEAD = re.compile(rf"^(?:(?:a|an|the|one|just|only)\s+)*(?:(?:{PART}[\s-]+)*{PART}\s+(?:of|from)\s+"
                  r"|half\s+(?=(?:an?|the|my|our|your|his|her|their|its|this|that)\s))", re.I)
OWNER = re.compile(r"^(?:my|our|your|his|her|their|its|this|that)\s+", re.I)
TAIL = re.compile(rf"['’]s?\s+(?:{PART}\s+)*{PART}$", re.I)
STOP = re.compile(r"\s*[,;:(]|\s(?:with|that|which|who)\s")


def first(text: str | None) -> str:
    """The first sentence: it ends at . ! or ? and a space, except after a short title (Mr, Dr, No) or a single letter."""
    t = " ".join((text or "").split())
    for m in re.finditer(r"[.!?]+\s+", t):
        word = re.findall(r"[A-Za-z0-9]+", t[:m.start()])[-1:]
        if word and (word[0].lower() in SHORT or (len(word[0]) == 1 and word[0].isalpha())):
            continue
        return t[:m.start()]
    return t.rstrip(" .!?")


def noun(text: str | None) -> tuple[str, str, str]:
    """(the noun with its article, the bare noun, the tail) of the first sentence: "the front of a red sports car, two
    doors" gives ("a red sports car", "red sports car", ", two doors"). A part phrase, an owner word and a trailing 's head
    are dropped, repeated until nothing changes, so the noun read from its own noun is the same."""
    head = first(text)
    cut = STOP.search(head)
    tail = head[cut.start():] if cut else ""
    s, was = head[:len(head) - len(tail)].strip(), None
    while s != was:
        was, s = s, TAIL.sub("", OWNER.sub("", LEAD.sub("", s))).strip().rstrip(" .!?")
    m = re.match(r"(?i)(a|an|the)\s+(.+)", s)
    if m:
        return f"{m.group(1).lower()} {m.group(2)}", m.group(2), tail
    last = (s.split() or [""])[-1].lower()
    if not s or re.match(rf"(?i){BARE}", s) or (last.endswith("s") and not last.endswith(("ss", "us", "is"))):
        return s, s, tail
    return ("an " if re.match(r"(?i)[aeio]|u(?!ni|se|ti)", s) else "a ") + s, s, tail


def coloured(what: str) -> bool:
    """The bare noun holds a colour word."""
    bare = noun(what)[1]
    return any(re.search(rf"(?i)(?<!\w){c}(?!\w)", bare) for c in COLOURS)


def _full_stop(text: str) -> str:
    from .stages import concept

    return concept.full_stop(text)


def thing_words(text: str | None, what: str) -> str:
    """A thing's own words: when the bare noun of `what` stands in the description's first sentence, that sentence is
    rebuilt from `what` and its tail (or dropped when it has none), then the sentences after it; otherwise the whole
    description."""
    t, head, tail, (a_what, bare, _) = " ".join((text or "").split()), first(text), noun(text)[2], noun(what)
    if not bare or not re.search(rf"(?i)(?<!\w){re.escape(bare)}(?!\w)", head):
        return t
    parts = [a_what + tail if tail else "", t[len(head):].lstrip(" .!?")]
    return " ".join(_full_stop(x) for x in parts if x)


def person_words(asset: Any) -> str:
    """A person's own words: the description, less the held items the person set aside (a sword, not a hat or a bag), and
    only when it still starts with the same two words."""
    from . import items

    text = " ".join((getattr(asset, "prompt", "") or "").split())
    eq = getattr(asset, "equipment", None) or {}
    aside = {a.get("type") for a in eq.get("set_aside") or []} if eq.get("choice") == "separate" else set()
    if not text or not aside:
        return text
    found = [i for i in items.detect(text, getattr(asset, "category", None))["items"]
             if i["type"] in aside and items.item_type(i["type"]).get("kind") not in ("worn", "head")]
    if not found:
        return text
    stripped = " ".join(items.strip_items(text, found).split())
    return stripped if stripped.lower().split()[:2] == text.lower().split()[:2] else text


def own_words(asset: Any, build: dict[str, Any]) -> str:
    """What of the person's own description the drawing is sent: none for a whole picture that is edited (its change is
    the details)."""
    if not drawn_anew(build):
        return ""
    if getattr(asset, "category", None) == "humanoid":
        return person_words(asset)
    return thing_words(getattr(asset, "prompt", ""), build.get("what") or "")


def head_shown(description: str | None, face_matters: bool | None) -> bool:
    """The picture's face is copied and described: not when The face matters is off, nor for a description that hides
    the face (a closed helmet, a robot, a mask). Gives the face sentence and the kept face crop."""
    from . import hairpic

    if face_matters is False:
        return False
    if hairpic.face_hidden(description) in ("hidden", "body", "cover"):
        return False
    return not hairpic._worn(hairpic.norm(description), HELMETS)


# --- the answers ---------------------------------------------------------------------------------------------------------


def _look_label(look: str | None) -> str:
    try:
        return str(reference.style(look or "").get("label") or look)
    except Exception:  # noqa: BLE001
        return str(look or "")


def asked(build: dict[str, Any] | None) -> bool:
    """Something is asked of the picture: a part or a drawing is always drawn; a whole picture only with details."""
    if not build:
        return False
    return drawn_anew(build) or bool(build.get("details"))


def clean(category: str, look: str | None, raw: Any, words: str | None) -> dict[str, Any] | None:
    """The build as stored, None for a whole picture with nothing asked (today's route). HTTPException 400 for a build
    this category and look do not offer, or one that is not filled in."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) - set(BUILD_KEYS):
        raise HTTPException(400, guidance.PARTIAL_UNKNOWN)
    if category == "material":
        raise HTTPException(400, guidance.PARTIAL_MATERIAL)
    shows = raw.get("shows", "whole")
    if shows not in ("part", "whole"):
        raise HTTPException(400, guidance.PARTIAL_UNKNOWN)
    label = _look_label(look)
    drawing = bool(raw.get("drawing"))
    if drawing and not offered(category, look, "drawing"):
        raise HTTPException(400, guidance.PARTIAL_NOT_DRAWING.format(look=label))
    details = " ".join(str(raw.get("details") or "").split())
    if len(details) > DETAILS_MAX:
        raise HTTPException(400, guidance.PARTIAL_DETAILS_LONG)
    if shows == "whole" and not drawing:
        if not details:
            return None
        if not offered(category, look, "change"):
            raise HTTPException(400, guidance.PARTIAL_NOT_CHANGE.format(look=label))
        return {"shows": "whole", "drawing": False, "what": "", "details": details}
    if shows == "part" and not offered(category, look, "part"):
        raise HTTPException(400, guidance.PARTIAL_NOT_PART.format(look=label))
    what = ""
    if category != "humanoid":
        typed = " ".join(str(raw.get("what") or "").split())
        what = (typed or noun(words)[0])[:WHAT_MAX].strip()
        if not what:
            raise HTTPException(400, guidance.PARTIAL_NO_NOUN)
    return {"shows": shows, "drawing": drawing, "what": what, "details": details}


def recheck(category: str, look: str | None, build: dict[str, Any] | None) -> dict[str, Any] | None:
    """A stored build checked again before it is drawn again: the look may have left the list (400)."""
    if not build:
        return None
    return clean(category, look, {k: build.get(k) for k in BUILD_KEYS if k in build}, build.get("what"))


# --- the words sent --------------------------------------------------------------------------------------------------


def _join(parts: list[str]) -> str:
    return " ".join(" ".join(p for p in parts if p).split())


def _pose_block(sc: Any, what: str, words: str, details: str, floats: bool, answered: bool) -> str:
    from .stages import concept

    cat = sc.category
    floating = cat.get("pose_block_floating")
    if floating and (floats or (not answered and "hover" in declared_parts.guess_movement(None, f"{what} {words} {details}"))):
        return floating
    return concept.pose_block_for(cat, f"{what} {words}".strip())


def mark_demos(sc: Any, mark: dict[str, Any]) -> list[dict[str, str]]:
    """The demo pictures of this drawing, from the mark's answers and the asset's look."""
    answers = mark.get("answers") or {}
    look = getattr(sc.asset, "style_preset", None) or (getattr(sc, "style", None) or {}).get("id")
    return demos(sc.asset.category, look, answers.get("build"), answers.get("movement"))


def prompt(sc: Any, mark: dict[str, Any], words: str | None, guide_at: int | None, demos_sent: int = 0) -> str:
    """The one prompt of a drawing, from the mark's answers. A whole picture that is edited: CHANGE alone, with the
    project's rules as every words edit has them. A part or a drawing: the lead, then what the person said and asked,
    the look, the pose, light and what not to copy, for a person the stick figure, and last what each of the first
    `demos_sent` demo pictures is for (they follow the picture and the stick figure)."""
    from . import hairpic, items
    from .stages import concept

    answers = mark.get("answers") or {}
    build = answers.get("build") or {}
    person = sc.category.get("id") == "humanoid"
    details = _full_stop(build.get("details") or "")
    drawing = bool(build.get("drawing"))
    whole = build.get("shows") != "part"
    if not drawn_anew(build):
        kept = KEPT_PERSON if person else KEPT_THING
        return concept.redraw_words(sc, " ".join(CHANGE.format(details=details, kept=kept).split()))
    words = _full_stop(words or "")
    movement = answers.get("movement")
    floats = bool(movement) and declared_parts.floats_clear(movement)
    move = ""
    if movement:
        if floats:
            move = _join([declared_parts.movement_prompt(sc.category, [m for m in movement if m != "hover"])[0], SHOWN])
        else:
            move = declared_parts.movement_prompt(sc.category, movement)[0]
    held = items.concept_prompt_parts(sc.asset) or {}
    what = build.get("what") or ""
    face = ""
    if person:
        if drawing:
            lead = (PERSON_DRAWING_WHOLE if whole else PERSON_DRAWING_PART).format(copy=COPY)
        else:
            lead = PERSON_PART.format(copy=COPY)
        description = getattr(sc.asset, "prompt", "") or ""
        if head_shown(description, answers.get("face_matters")):
            face = hairpic.face_sentence(description, getattr(sc, "style", None), sc.category)
        follow = that = ""
    else:
        a_what, bare, _ = noun(what)
        lead = (THING_DRAWING_WHOLE if whole else THING_DRAWING_PART) if drawing else THING_PART
        lead = lead.format(a_what=a_what, what=bare)
        that = THAT.format(a_what=a_what) if coloured(what) else ""
        follow = FOLLOW if (words or details or move or that) else ""
    pose = held.get("pose_block") or _pose_block(sc, what, words, details, floats, bool(movement))
    view = view_lead(sc.category) if not held.get("pose_block") else ""
    lock = concept.look_lock(sc)
    look_words = (lock.get("prompt_block") or "").strip() or ((getattr(sc, "style", None) or {}).get("prompt_block") or "").strip()
    look = getattr(sc.asset, "style_preset", None) or (getattr(sc, "style", None) or {}).get("id")
    first_demo = (guide_at or 1) + 1
    shown = [DEMO.format(n=first_demo + i, shows=d["shows"]) for i, d in enumerate(mark_demos(sc, mark)[:demos_sent])]
    return _join([view, lead, follow, that, words, details, move, look_words, concept.rules_add_sentence(sc), pose,
                  held.get("sentence") or "", face,
                  LIGHT_PERSON if person else LIGHT_THING,
                  STYLED if person and look != PHOTO_LOOK else "",
                  DONT_PERSON if person else DONT_THING,
                  GUIDE.format(n=guide_at) if person and guide_at else "", *shown])


def stop_reason(v: Any) -> str:
    """The sentence of the one stop after a drawing."""
    mark = ((getattr(v, "metrics", None) or {}).get("drawn") or {})
    if mark.get("drawing"):
        return guidance.STOP_DRAWING
    return guidance.STOP_PART if mark.get("shows") == "part" else guidance.STOP_CHANGE


# --- the checks of the result ------------------------------------------------------------------------------------------


def face_box(img: Image.Image) -> tuple[int, int, int, int] | None:
    """The main person's face as a square (x0, y0, x1, y1) in picture pixels: 2.5 d round the middle of the eyes and mouth,
    d the larger of the ear distance and 2.2 times the eyes-to-mouth distance. None without a detector, a person, a
    clearly seen nose, eyes and mouth, or under FACE_MIN."""
    from . import people

    found = people.find(img)
    ps = found.get("people") or []
    main = people.main_person(ps)
    if found.get("status") != "ok" or main is None:
        return None
    lm = ps[main].get("landmarks") or []
    if len(lm) < 11 or any(lm[i][2] < people.VIS_MIN for i in FACE_POINTS):
        return None
    W, H = img.size
    pt = {i: np.array([lm[i][0] * W, lm[i][1] * H]) for i in (0, 2, 5, 7, 8, 9, 10)}
    eyes, mouth = (pt[2] + pt[5]) / 2, (pt[9] + pt[10]) / 2
    d = max(float(np.linalg.norm(pt[7] - pt[8])), 2.2 * float(np.linalg.norm(eyes - mouth)))
    side = 2.5 * d
    cx, cy = (eyes + mouth) / 2
    x0, y0 = max(0, int(round(cx - side / 2))), max(0, int(round(cy - side / 2)))
    x1, y1 = min(W, int(round(cx + side / 2))), min(H, int(round(cy + side / 2)))
    if min(x1 - x0, y1 - y0) < FACE_MIN:
        return None
    return x0, y0, x1, y1


def _mask(cutout: Path) -> np.ndarray:
    img = Image.open(cutout)
    if img.mode == "RGBA":
        return np.asarray(img.getchannel("A")) > 127
    return np.ones(img.size[::-1], dtype=bool)


def cut_ok(cutout: Path, guided_: bool) -> bool:
    """The cut-out kept the drawing. Guided (a person drawn to the stick figure): each limb line of the figure has at
    least half its points on the cut-out or within 4 percent of the picture's height of it. Always: not empty and at
    least 3 percent of the frame."""
    from . import pose_control

    mask = _mask(cutout)
    H, W = mask.shape
    if not mask.any() or mask.mean() < CUT_MIN_SHARE:
        return False
    if not guided_:
        return True
    pts = pose_control.points(W, H)
    r = LIMB_MARGIN * H
    ri = int(math.ceil(r))
    for a, b in LIMBS:
        (ax, ay), (bx, by) = pts[a], pts[b]
        hits = 0
        n = 21
        for k in range(n):
            t = k / (n - 1)
            x, y = ax + (bx - ax) * t, ay + (by - ay) * t
            x0, x1 = max(0, int(x) - ri), min(W, int(x) + ri + 1)
            y0, y1 = max(0, int(y) - ri), min(H, int(y) + ri + 1)
            win = mask[y0:y1, x0:x1]
            if win.any():
                ys, xs = np.nonzero(win)
                if float(np.min((xs + x0 - x) ** 2 + (ys + y0 - y) ** 2)) <= r * r:
                    hits += 1
        if hits < LIMB_SHARE * n:
            return False
    return True
