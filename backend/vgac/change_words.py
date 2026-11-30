"""Words typed under "Describe the change", and where a step can use them.

A step 1 picture and a step 2 view are edited from the words, and so is a one-picture 3D build. Anywhere else the step
would run again with the same inputs, so a change in words is refused before a version or a job is made.
"""

from __future__ import annotations

from typing import Any

NOTHING_WOULD_CHANGE = "Nothing was started: typed changes are not used at this step, so the result would be the same. "
INSTEAD = {
    "mesh": "Change the step 1 picture, draw the views again, then build.",
    "prep": "Use Fine-tune for settings and size, or Touch up to paint a spot.",
    "rig": "Use the Moves panel, the parts editor or Fine-tune.",
    "export": "Use Fine-tune.",
}
READS_WORDS = ("concept", "turnaround")
# Steps whose run has no input the words could change (a 3D build edits its picture on one of its builders).
NEVER_READ = ("prep", "rig", "export")


def edits_picture(category: dict[str, Any], parent: Any, request: dict[str, Any]) -> bool:
    """Whether a change in words to this 3D model edits the picture it is built from: only a one-picture TRELLIS build
    does. The request's setting wins, else what the parent ran with, else the category's default."""
    # What the parent was chosen to run with and what it did run with; not redo.used, whose schema default would name
    # a builder the version never recorded.
    ran = {**(parent.params or {}), **(getattr(parent, "resolved", None) or {})}
    engine = request.get("engine") or ran.get("engine") or "trellis"
    builder = request.get("builder") or ran.get("builder") or category.get("builder_default") or "trellis2"
    if engine == "upload":  # your own model: a change in words builds a new one from the pictures
        engine, builder = "trellis", request.get("builder") or category.get("builder_default") or "trellis2"
    return engine == "trellis" and builder == "trellis2" and request.get("edit_picture") is not False


def refusal(stage: str, category: dict[str, Any], parent: Any, request: dict[str, Any]) -> str | None:
    """The plain reason a change in words is refused on `parent`, or None when the words change something."""
    material = category.get("id") == "material"
    if stage == "concept" or (stage in READS_WORDS and not material):
        return None
    if stage == "mesh" and not material and edits_picture(category, parent, request):
        return None
    return NOTHING_WOULD_CHANGE + INSTEAD.get(stage, "Use Fine-tune.")
