"""Soft motion on by default (end of step 5): which suggested spots are applied, and the bake of the `_soft.glb` copy.

A category's YAML lists the spots it may use (`soft_spots`); the rest of the suggestions are left off. Each spot is then
checked against what VGAC knows about the asset, and keeps a plain `reason` when it is left off:

* the character's body is metal: nothing moves;
* the skeleton (named humanoid bones): a belly, chest, seat, hair or hat spot must sit on that part of the body, not on
  an arm, the head of a torso spot, or a backpack hung on the head;
* the finished metallic map: a spot whose surface is mostly metal is left off (much less is enough for a character
  who wears armour);
* a hair spot needs hair there (the hair pass's points, or library hair); a hat tip needs a hat in the description;
* a spot on a part declared "stiff" is left off.

The spots live in `<anim>.soft.json` beside the rig GLB ("source": "auto" or "person"). A person's saved list is
kept as it is: only their own ticks decide then. `bake` writes `<anim>_soft.glb`, which export prefers.
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from . import declared_parts, face, library, soft_tissue
from .glb_compress import parse_glb
from .softbody.solver import SMOOTH

log = logging.getLogger(__name__)

METAL_TEXEL = 0.5      # a texel above this is metal (as in skinmetal)
METAL_SHARE = 0.5      # a spot with this share of metal surface is left off
ARMOUR_SHARE = 0.2     # ... and this much is enough on a character who wears armour
BONE_SHARE = 0.6       # share of a spot's points that the right bones must carry
_TORSO = ("Hips", "Spine", "Spine1", "Spine2")
_LEGS = ("LeftUpLeg", "RightUpLeg")
BONES = {"belly": _TORSO[:3] + _LEGS, "chest": _TORSO[1:] + ("LeftShoulder", "RightShoulder"), "seat": _TORSO[:2] + _LEGS,
         "hair": ("Head", "Neck"), "hat tip": ("Head",)}
HAT = re.compile(r"\b(hat|hood|hooded|cap|beanie|nightcap|toque|bonnet|jester)\b", re.I)


def sidecar_of(anim_glb: Path) -> Path:
    return soft_tissue.sidecar_path_for(anim_glb)


def soft_glb_of(anim_glb: Path) -> Path:
    return Path(anim_glb).with_name(f"{Path(anim_glb).stem}_soft.glb")


def read_sidecar(anim_glb: Path) -> dict[str, Any]:
    spots = soft_tissue.load_spots_sidecar(sidecar_of(anim_glb))
    try:
        doc = json.loads(sidecar_of(anim_glb).read_text(encoding="utf-8"))
        source, preset = doc.get("source"), doc.get("preset")
    except (OSError, ValueError, AttributeError):
        source = preset = None
    # a sidecar from before this module was a person's own save
    return {"spots": spots, "source": source or ("person" if spots else None),
            "preset": preset if preset in soft_tissue.SOFTNESS_PRESETS else "subtle"}


def lineage_file(db: Any, version: Any, key: str, stages: tuple[str, ...], settings: Any) -> Path | None:
    from .db import Version

    v = version
    while v is not None:
        if v.stage in stages:
            p = library.version_file(v, key, settings)
            if p is not None and p.is_file():
                return p
        v = db.get(Version, v.parent_version_id) if v.parent_version_id else None
    return None


def _box(points: np.ndarray) -> tuple[np.ndarray, float]:
    lo, hi = points.min(0), points.max(0)
    return (lo + hi) / 2, float((hi - lo).max()) or 1.0


class Evidence:
    """What the asset's files say at a point of the rig GLB. Every source may be missing."""

    def __init__(self, anim_glb: Path, textured: Path | None, metallic: Path | None, hair_points: Path | None):
        from .softbody import glb_shapes

        document, binary = parse_glb(Path(anim_glb).read_bytes())
        mesh = glb_shapes.skinned_mesh(document, binary)
        self.points = mesh.points
        self.height = float(np.ptp(mesh.points[:, 1]))
        joints = [document["nodes"][j].get("name", "") for j in document["skins"][mesh.skin]["joints"]]
        self.bone = np.array(joints, dtype=object)[mesh.joints[np.arange(len(mesh.points)), mesh.weights.argmax(1)]]
        self.named = any(n.startswith("mixamorig") for n in joints)
        self.mid, self.scale = _box(self.points)
        self.metal = self.centres = self.area = self.hair = None
        textured_mesh = face.load_mesh(textured) if textured else None
        if textured_mesh is not None and metallic:
            v, f = textured_mesh["verts"], textured_mesh["faces"]
            mid, scale = _box(v)
            v = (v - mid) / scale
            uv = textured_mesh["uv"][f].mean(1) % 1
            met = face.read_rgb(metallic)[..., 0]
            h, w = met.shape
            self.metal = met[np.clip((1 - uv[:, 1]) * h, 0, h - 1).astype(int), np.clip(uv[:, 0] * w, 0, w - 1).astype(int)]
            self.centres = cKDTree(v[f].mean(1))
            self.area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
            if hair_points:
                try:
                    pts = np.asarray(json.loads(Path(hair_points).read_text(encoding="utf-8")), float).reshape(-1, 3)
                except (OSError, ValueError):
                    pts = np.zeros((0, 3))
                self.hair = (pts - mid) / scale

    def at(self, spot: dict[str, Any]) -> dict[str, Any]:
        at = np.asarray(spot["at"], float)
        radius = float(spot["size"]) * self.height
        dist = np.linalg.norm(self.points - at, axis=1)
        near = dist < radius
        if not near.any():
            near = dist <= dist.min()
        out: dict[str, Any] = {}
        allowed = BONES.get(soft_tissue.label(spot["name"]))
        if self.named and allowed:
            names = [str(n).split(":")[-1] for n in self.bone[near]]
            out["on_body_part"] = round(sum(n in allowed for n in names) / len(names), 2)
        here = (self.points[dist.argmin()] - self.mid) / self.scale
        if self.centres is not None:
            shares = []
            for reach in (1, 1 + SMOOTH):      # the spot itself, then as far as its fade runs
                ids = self.centres.query_ball_point(here, reach * radius / self.scale)
                if ids:
                    w = self.area[ids]
                    shares.append(float(w[self.metal[ids] > METAL_TEXEL].sum() / max(w.sum(), 1e-12)))
            if shares:
                out["metal"] = round(max(shares), 2)
        if self.hair is not None:
            out["hair_points"] = int((np.linalg.norm(self.hair - here, axis=1) < radius / self.scale).sum())
        return out


def decide(spot: dict[str, Any], seen: dict[str, Any], *, allowed: list[str], body_is_metal: bool, wears_armour: bool,
           description: str | None, library_hair: bool, stiff_points: list[list[float]], height: float) -> str | None:
    """Why this spot is left off, or None to apply it."""
    name = soft_tissue.label(spot["name"])
    if name not in allowed:
        return f"soft motion has not been shown to help a {name} on this kind of asset"
    if body_is_metal:
        return "the character's body is metal"
    if seen.get("on_body_part") is not None and seen["on_body_part"] < BONE_SHARE:
        return f"it is not on the {name}'s part of the body"
    metal, limit = seen.get("metal"), ARMOUR_SHARE if wears_armour else METAL_SHARE
    if metal is not None and metal >= limit:
        return f"{round(metal * 100)}% of the surface there is metal" + (" (the character wears armour)" if wears_armour else "")
    if name == "hair" and not library_hair and not seen.get("hair_points"):
        return "no hair was found there"
    if name == "hat tip" and not HAT.search(description or ""):
        return "the description names no hat or hood"
    radius = (1 + SMOOTH) * float(spot["size"]) * height      # as far as the spot's fade runs
    if any(np.linalg.norm(np.subtract(p, spot["at"])) < radius for p in stiff_points):
        return "a part declared stiff is there"
    return None


def evaluate(db: Any, version: Any, asset: Any, category: dict[str, Any], settings: Any, anim_glb: Path) -> list[dict[str, Any]]:
    """The suggested spots, each with `applied` and, when left off, `reason`, and what was seen there."""
    spots = soft_tissue.suggest_spots(anim_glb)
    if not spots:
        return []
    allowed = list(category.get("soft_spots") or [])
    evidence = Evidence(anim_glb, lineage_file(db, version, "glb", ("prep",), settings),
                        lineage_file(db, version, "metallic", ("rig", "prep", "mesh"), settings),
                        lineage_file(db, version, "hair_points", ("rig", "prep", "mesh"), settings))
    rows = declared_parts.read_placed(library.version_file(version, "parts", settings))
    stiff = [point for part in declared_parts.for_stiff(rows) for point in part["locations"]]
    out = []
    for spot in spots:
        seen = evidence.at(spot)
        reason = decide(spot, seen, allowed=allowed, body_is_metal=asset.metal_in_force, wears_armour=asset.armour_in_force,
                        description=asset.prompt, library_hair=bool(asset.hair), stiff_points=stiff, height=evidence.height)
        out.append({**spot, "applied": reason is None, **({"reason": reason} if reason else {}), "seen": seen})
    return out


def bake(anim_glb: Path, spots: list[dict[str, Any]], *, preset: str = "subtle",
         drop_refused: bool = False) -> dict[str, Any]:
    """`<anim>_soft.glb` from the applied spots. The new copy replaces the old one only when the bake succeeds; with
    nothing to apply the old one is removed, so none is ever stale.

    drop_refused: a spot the solver cannot use (off the model, too small) is marked left off in `spots`, with its words
    as the reason, and the rest are baked; the record's `left_off` names them."""
    out = soft_glb_of(anim_glb)
    applied = [s for s in spots if s.get("applied", True)]
    left_off: list[str] = []
    new = out.with_name(f"{out.stem}.new.glb")
    try:
        while True:
            try:
                record = soft_tissue.apply_soft_motion(anim_glb, new, applied, preset=preset) if applied else {
                    "applied": False, "reason": "no spot applies"}
                break
            except ValueError as e:
                bad = [s for s in applied if str(e).startswith(f"{s.get('name')}:")] if drop_refused else []
                if not bad:
                    raise
                for s in bad:
                    s.update(applied=False, reason=str(e).split(":", 1)[1].strip())
                    left_off.append(str(s.get("name")))
                applied = [s for s in applied if s not in bad]
        if record["applied"]:
            os.replace(new, out)
            record["glb"] = str(out)
        else:
            out.unlink(missing_ok=True)
    finally:
        new.unlink(missing_ok=True)
        new.with_suffix(".soft.json").unlink(missing_ok=True)
    record.pop("sidecar", None)
    return {**record, "left_off": left_off} if left_off else record


def write(anim_glb: Path, spots: list[dict[str, Any]], source: str, preset: str = "subtle") -> None:
    sidecar_of(anim_glb).write_text(json.dumps({"schema_version": 2, "source": source, "preset": preset, "spots": spots},
                                               indent=2), encoding="utf-8")


def run(db: Any, version: Any, asset: Any, category: dict[str, Any], settings: Any, anim_glb: Path) -> dict[str, Any]:
    """The end of step 5. Never raises: a failure is recorded and the rig stays as it is."""
    record: dict[str, Any] = {"applied": False}
    try:
        saved = read_sidecar(anim_glb)
        if saved["source"] == "person":
            spots = saved["spots"]
        elif asset.soft_motion is False or not category.get("soft_spots"):
            spots = []
        else:
            spots = evaluate(db, version, asset, category, settings, anim_glb)
            write(anim_glb, spots, "auto")
        if asset.soft_motion is False:
            soft_glb_of(anim_glb).unlink(missing_ok=True)
            return {**record, "reason": "soft motion is off for this asset"}
        auto = saved["source"] != "person"
        record.update(bake(anim_glb, spots, preset=saved["preset"], drop_refused=auto))
        if auto and spots:
            write(anim_glb, spots, "auto", saved["preset"])
        record.pop("glb", None)
        record["spots"] = [{k: s.get(k) for k in ("name", "applied", "reason")} for s in spots]
        record["applied_spots"] = sum(bool(s.get("applied", True)) for s in spots) if record["applied"] else 0
    except Exception as e:  # noqa: BLE001
        log.exception("soft motion failed")
        soft_glb_of(anim_glb).unlink(missing_ok=True)
        record.update(applied=False, error=str(e)[:300])
    return record
