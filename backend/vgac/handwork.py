"""Work done by hand that a step made again must not lose.

A new version of a step (Try again, a start-over, an automatic rebuild) starts from the settings the person chose
(redo.py). What they did by hand is not a setting: moves added or taken off, the chosen Stand still, their own side and
back pictures, the side they chose as the front. `carried` takes those from the version Try again repeats, else the
one the new version replaces; never from a version the person rejected themselves. What the request sends wins. Placed
points are carried by stages/rig.py, which knows the models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from . import library, redo, reference
from .db import Asset, Version, is_stopped

# The metric a step shows when it left the person's own side or back pictures out.
VIEWS_LEFT_OUT = "own_views_left_out"
MOVE_LISTS = ("added_moves", "removed_moves")


# The mark Reject puts on a version. A version an automatic rebuild set aside has the same status and no mark. Versions
# rejected before the mark existed cannot be told apart and count as set aside.
REJECTED_BY = "rejected_by"


def thrown_out(v: Version) -> bool:
    return bool((v.metrics or {}).get(REJECTED_BY))


def previous(db: Session, asset_id: str, stage: str) -> Version | None:
    """The version of a step that a new one replaces: the kept one, else the newest that finished, also one an
    automatic rebuild set aside."""
    rows = db.scalars(select(Version).where(Version.asset_id == asset_id, Version.stage == stage,
                                            Version.status.in_(("done", "rejected"))).order_by(Version.created_at.desc())).all()
    rows = [v for v in rows if not is_stopped(v) and not thrown_out(v)]
    return next((v for v in rows if v.selected), rows[0] if rows else None)


def _picture_of(db: Session, v: Version) -> str | None:
    """The step 1 picture a step 2 version was drawn for. Adding a picture or drawing a view again puts the new version
    under the step 2 version it came from, so the way up is walked."""
    seen: set[str] = set()
    while v.parent_version_id and v.id not in seen:
        seen.add(v.id)
        parent = db.get(Version, v.parent_version_id)
        if parent is None or parent.stage != "turnaround":
            return v.parent_version_id
        v = parent
    return None


def mesh_of(db: Session, v: Version | None) -> str | None:
    seen: set[str] = set()
    while v is not None and v.id not in seen:
        if v.stage == "mesh":
            return v.id
        seen.add(v.id)
        v = db.get(Version, v.parent_version_id) if v.parent_version_id else None
    return None


def carried(db: Session, asset: Asset, stage: str, parent: Version | None, request: dict[str, Any],
            repeats: Version | None = None) -> tuple[dict[str, Any], dict[str, Path]]:
    """(settings, files) of the person's own work for a new version of `stage` built on `parent`, to be laid over the
    request. `repeats` is the version Try again was pressed on. The files are copied into the new version."""
    before = repeats if repeats is not None else previous(db, asset.id, stage)
    params: dict[str, Any] = {}
    files: dict[str, Path] = {}
    if before is None:
        return params, files
    ran = redo.used(before)
    if stage == "rig":
        params.update({k: ran[k] for k in MOVE_LISTS if ran.get(k)})
        idle = str((before.params or {}).get("idle_source") or "")
        # A version made before choices were told apart records the app's own pick too; a named clip is always a choice.
        if idle and (before.resolved is not None or ":" in idle):
            params["idle_source"] = idle
        params = {k: v for k, v in params.items() if k not in request}
    elif stage == "prep":
        yaw = redo.chosen(db, before).get("face_yaw")
        # The same 3D model: the side the person chose is still its front.
        if "face_yaw" not in request and yaw not in (None, "auto") and parent is not None and mesh_of(db, before) == parent.id:
            params["face_yaw"] = yaw
    elif stage == "turnaround":
        sent = request.get("supplied_views")
        if sent is not None and not sent:
            return params, files  # asked for with no pictures of their own
        own = [v for v in (ran.get("supplied_views") or []) if v in reference.TURNAROUND_VIEWS and v not in (sent or [])]
        if own and parent is not None and _picture_of(db, before) == parent.id:
            for view in own:
                path = library.version_file(before, f"supplied_{view}")
                if path is not None and Path(path).is_file():
                    files[f"supplied_{view}"] = Path(path)
            kept = [v for v in own if f"supplied_{v}" in files]
            if kept:
                params["supplied_views"] = sorted({*kept, *(sent or [])})
        elif own:
            params[VIEWS_LEFT_OUT] = own  # drawn for another step 1 picture: they would not match this one
    return params, files
