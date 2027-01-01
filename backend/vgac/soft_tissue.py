"""Volumetric soft-tissue secondary motion & auto-suggestion (P2.4 — baked glTF/FBX morph targets).

Provides:
* Pure-NumPy `suggest_spots(glb_path)` auto-suggestion (belly, one chest spot per breast, seat, hat tip, hair, tail)
  with zero external dependencies beyond NumPy + `glb_compress.parse_glb`.
* Sidecar persistence (`load_spots_sidecar`, `write_spots_sidecar`).
* `apply_soft_motion`: bakes the spots with the voxel-grid FEM + Ritz modal solver in `vgac.softbody`
  (needs SciPy; everything above works without it). Validated in Blender 5.2.3 LTS -> FBX 7400 round-trip (24/24 shape keys + 24 curves + 22 bones).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .glb_compress import parse_glb

SOFTNESS_PRESETS = {"off": 0.0, "subtle": 0.5, "bouncy": 1.0}
SPOT_SOFTNESS = {"hat tip": 0.6, "hair": 0.7, "tail": 0.5, "belly": 0.6, "chest": 0.5, "seat": 0.5}
HAIR_BACK_BAND = (0.68, 0.92)   # heights (share of the total) where hair lying on the back is looked for
HAIR_BEHIND = 0.06              # how far behind the torso centre it reaches there, share of height (FLESH_DEPTH still applies)
FLESH_DEPTH = 0.072  # minimum protrusion off torso midline (share of height)
# A breast is measured against the chest wall, not the torso's middle (Nebel, fatty part modelling): how far each side
# stands forward of the breastbone at the same height. Calibrated on the rigged humanoids of 2026-12-31: two with
# breasts measured 0.017 and 0.024 to 0.029 of the height; a suit, a cloak and armour at most 0.012.
BREAST_BUMP = 0.015
BREAST_ROWS = (0.66, 0.78)       # heights searched for a breast's tip, a share of the height from the feet
BREAST_REACH = (0.03, 0.10)      # how far from the middle a tip may sit, a share of the height
BREAST_MATCH = 0.4               # most the two sides' bumps may differ, a share of the larger one
BREAST_OFFSET = 0.015            # most the two tips may sit off mirror images of each other, a share of the height
SIDES = {1.0: "chest (L)", -1.0: "chest (R)"}   # glTF faces +Z, so the character's left is +X
MOST_SUGGESTIONS = 6
SPOT_KEYS = ("name", "at", "size", "softness", "kind")


def available() -> bool:
    """Whether baking can run: the solver (and the SciPy it needs) imports."""
    try:
        from .softbody import solver  # noqa: F401
    except ImportError:
        return False
    return True


def sidecar_path_for(glb_path: Path | str) -> Path:
    p = Path(glb_path)
    return p.with_suffix(".soft.json")


def write_spots_sidecar(spots: list[dict[str, Any]], dest: Path | str) -> Path:
    """Write a `.soft.json` sidecar describing soft-tissue spots (name, at, size, kind, softness)."""
    out = Path(dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"schema_version": 1, "spots": spots}, indent=2), encoding="utf-8")
    return out


def load_spots_sidecar(path: Path | str) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        return []
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    spots = doc.get("spots") if isinstance(doc, dict) else None
    return list(spots) if isinstance(spots, list) else []


def _extract_positions(document: dict[str, Any], binary: bytes) -> np.ndarray:
    """Read all mesh POSITION vertices from a parsed GLB as an (N, 3) float64 array."""
    accessors = document.get("accessors") or []
    views = document.get("bufferViews") or []
    chunks: list[np.ndarray] = []
    for mesh in document.get("meshes") or []:
        for prim in mesh.get("primitives") or []:
            idx = (prim.get("attributes") or {}).get("POSITION")
            if idx is None or idx >= len(accessors):
                continue
            acc = accessors[idx]
            if acc.get("componentType") != 5126 or "bufferView" not in acc:
                continue
            bv = views[acc["bufferView"]]
            offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            stride = bv.get("byteStride") or 12
            arr = np.ndarray((acc["count"], 3), dtype="<f4", buffer=binary, offset=offset, strides=(stride, 4))
            chunks.append(np.asarray(arr, dtype=np.float64))
    return np.vstack(chunks) if chunks else np.zeros((0, 3), dtype=np.float64)


def suggest_spots(glb_path: Path | str, *, max_spots: int = MOST_SUGGESTIONS) -> list[dict[str, Any]]:
    """Auto-suggest up to `max_spots` likely soft spots (belly, chest, seat, hat tip, hair, tail)
    directly from a character GLB's geometry (pure NumPy, no SciPy required).

    Assumes standard glTF orientation (+Y up, +Z front, X left/right).
    """
    data = Path(glb_path).read_bytes()
    doc, binary = parse_glb(data)
    pts = _extract_positions(doc, binary)
    if len(pts) < 24:
        return []

    y_min, y_max = float(pts[:, 1].min()), float(pts[:, 1].max())
    height = y_max - y_min
    if height <= 1e-4:
        return []

    # Normalize vertical position t in [0, 1] from feet to crown, centred X/Z around torso core
    t = (pts[:, 1] - y_min) / height
    torso_core = pts[(t >= 0.45) & (t <= 0.75)]
    cx = float(np.median(torso_core[:, 0])) if len(torso_core) else float(np.median(pts[:, 0]))
    cz = float(np.median(torso_core[:, 2])) if len(torso_core) else float(np.median(pts[:, 2]))
    torso_w = float(np.percentile(np.abs(torso_core[:, 0] - cx), 85)) if len(torso_core) else 0.15 * height
    torso_w = max(torso_w, 0.08 * height)

    found: list[tuple[float, dict[str, Any]]] = []

    def _add_bulge(label: str, mask: np.ndarray, sign_z: float, kind: str = "flesh") -> bool:
        """Adds the spot when the bulge is deep enough; says whether it did."""
        idx = np.flatnonzero(mask)
        if len(idx) < 10:
            return False
        sub = pts[idx]
        proj = sign_z * (sub[:, 2] - cz)
        depth = float(np.percentile(proj, 98))
        if depth < FLESH_DEPTH * height:
            return False
        top = sub[proj >= np.percentile(proj, 85)]
        center = top.mean(axis=0)
        pick = sub[np.linalg.norm(sub - center, axis=1).argmin()]
        size = float(np.clip(0.85 * depth / height, 0.08, 0.18))
        found.append((depth, {
            "name": label,
            "kind": kind,
            "at": [round(float(v), 4) for v in pick],
            "size": round(size, 3),
            "softness": SPOT_SOFTNESS.get(label, 0.55),
        }))
        return True

    # Belly: front torso between hips (0.48) and lower chest (0.64)
    belly_m = (t >= 0.48) & (t <= 0.64) & (pts[:, 2] > cz) & (np.abs(pts[:, 0] - cx) <= 0.70 * torso_w)
    _add_bulge("belly", belly_m, 1.0, "flesh")

    found += [(depth, spot) for depth, spot in _breasts(pts, t, cx, cz, height)]

    # Seat: rear hips/glutes (0.42 .. 0.56)
    seat_m = (t >= 0.42) & (t <= 0.56) & (pts[:, 2] < cz) & (np.abs(pts[:, 0] - cx) <= 0.85 * torso_w)
    _add_bulge("seat", seat_m, -1.0, "flesh")

    # Hat tip: narrow crown rising sharply at top 12% of model
    head_pts = pts[t >= 0.80]
    if len(head_pts) >= 20:
        head_w = max(float(np.ptp(head_pts[:, 0])), float(np.ptp(head_pts[:, 2])), 1e-4)
        top_pts = pts[t >= 0.94]
        if len(top_pts) >= 3:
            top_w = max(float(np.ptp(top_pts[:, 0])), float(np.ptp(top_pts[:, 2])))
            if top_w < 0.35 * head_w:
                tip = top_pts[top_pts[:, 1].argmax()]
                found.append((0.15 * height, {
                    "name": "hat tip",
                    "kind": "hanging",
                    "at": [round(float(v), 4) for v in tip],
                    "size": 0.11,
                    "softness": SPOT_SOFTNESS["hat tip"],
                }))

    # Hair: rear head volume extending behind head centre (0.76 .. 0.92), as before. Only when that finds none, long hair
    # lying on the upper back is looked for lower (HAIR_BACK_BAND, measured on the ranger: the hair reaches 0.065 to 0.075
    # of the height behind the torso centre from 0.68 to 0.84). Looked for in both at once, the many back points would
    # outweigh a bun or ponytail and pull its spot off the head. softgate decides whether it is hair.
    hair_m = (t >= 0.76) & (t <= 0.92) & (pts[:, 2] < cz - 0.08 * height) & (np.abs(pts[:, 0] - cx) <= 0.85 * torso_w)
    if not _add_bulge("hair", hair_m, -1.0, "hanging"):
        back_m = ((t >= HAIR_BACK_BAND[0]) & (t <= HAIR_BACK_BAND[1]) & (pts[:, 2] < cz - HAIR_BEHIND * height)
                  & (np.abs(pts[:, 0] - cx) <= 0.85 * torso_w))
        _add_bulge("hair", back_m, -1.0, "hanging")

    # Tail: slender midline protrusion extending far behind hips (0.30 .. 0.55)
    tail_m = (t >= 0.30) & (t <= 0.55) & (pts[:, 2] < cz - 0.16 * height) & (np.abs(pts[:, 0] - cx) <= 0.25 * torso_w)
    if np.count_nonzero(tail_m) >= 8:
        sub = pts[tail_m]
        far = sub[sub[:, 2].argmin()]
        span = abs(float(far[2]) - cz)
        width = max(float(np.ptp(sub[:, 0])), 1e-4)
        if span >= 2.2 * width:
            found.append((span, {
                "name": "tail",
                "kind": "hanging",
                "at": [round(float(v), 4) for v in far],
                "size": round(float(np.clip(0.5 * span / height, 0.08, 0.16)), 3),
                "softness": SPOT_SOFTNESS["tail"],
            }))

    found.sort(key=lambda pair: pair[0], reverse=True)
    kept = [spot for _, spot in found[:max_spots]]
    sides = [spot for _, spot in found if spot["name"] in SIDES.values()]
    if len(sides) == 2 and sum(spot in kept for spot in sides) == 1:   # both breasts or neither, never one
        last = next(i for i in range(len(kept) - 1, -1, -1) if kept[i] not in sides)
        kept[last] = next(spot for spot in sides if spot not in kept)
    return kept


def _breasts(pts: np.ndarray, t: np.ndarray, cx: float, cz: float, height: float) -> list[tuple[float, dict[str, Any]]]:
    """One spot on each breast's tip, or none: both sides must stand forward of the breastbone by BREAST_BUMP, by
    about as much as each other, at mirror-image places (a strap or a pouch on one side is not a chest)."""
    front = pts[:, 2] > cz
    tips = {}
    for side in SIDES:
        best = None
        for row in np.linspace(*BREAST_ROWS, 49):
            here = front & (np.abs(t - row) < 0.004)
            off = side * (pts[:, 0] - cx)
            middle = pts[here & (np.abs(off) < 0.008 * height), 2]
            near = np.flatnonzero(here & (off > BREAST_REACH[0] * height) & (off < BREAST_REACH[1] * height))
            if len(middle) < 2 or len(near) < 2:
                continue
            tip = near[pts[near, 2].argmax()]
            bump = float(pts[tip, 2] - middle.max()) / height
            if best is None or bump > best[0]:
                best = (bump, tip)
        if best is None:
            return []
        tips[side] = best
    (left, at_left), (right, at_right) = tips[1.0], tips[-1.0]
    mirrored = max(abs(pts[at_left, 0] + pts[at_right, 0] - 2 * cx), abs(pts[at_left, 1] - pts[at_right, 1])) / height
    if min(left, right) < BREAST_BUMP or abs(left - right) > BREAST_MATCH * max(left, right) or mirrored > BREAST_OFFSET:
        return []
    out = []
    for side, (bump, tip) in tips.items():
        size = float(np.clip(0.85 * abs(pts[tip, 0] - cx) / height, 0.025, 0.08))   # stops short of the breastbone
        # Ranked as a belly of the same standing: just past its own cut-off reads like just past FLESH_DEPTH.
        out.append((bump / BREAST_BUMP * FLESH_DEPTH * height, {"name": SIDES[side], "kind": "flesh", "at": [round(float(v), 4) for v in pts[tip]],
                                    "size": round(size, 3), "softness": SPOT_SOFTNESS["chest"]}))
    return out


def label(name: str) -> str:
    """The kind of place a spot's name says, without its side: "chest (L)" is a chest."""
    return name[:-4] if name.endswith((" (L)", " (R)")) else name


# A bake runs several times slower while another job works in the same engine, so the limit is wide: it only stops a
# runaway bake, never an ordinary one on a busy machine.
BAKE_TIMEOUT = 600.0


def looping_clips(anim_glb: Path) -> set[str]:
    """The names of the moves that repeat, from the clip sidecar beside the animated model (`<anim>_clips.json`)."""
    sidecar = anim_glb.with_name(f"{anim_glb.stem}_clips.json")
    try:
        clips = json.loads(sidecar.read_text(encoding="utf-8")).get("clips", [])
    except (OSError, ValueError, AttributeError):
        return set()
    return {str(c["name"]) for c in clips if isinstance(c, dict) and c.get("loop") and c.get("name")}


def apply_soft_motion(glb_in: Path | str, glb_out: Path | str, spots: list[dict[str, Any]], *,
                      preset: str = "subtle", timeout: float = BAKE_TIMEOUT) -> dict[str, Any]:
    """Bake FEM soft-tissue morph targets into `glb_out` from `glb_in` and `spots`.

    Writes only `glb_out` and its `.soft.json` sidecar, and only once the bake has succeeded. ValueError says in
    plain words what is wrong with the spots or the model. The time limit is checked between spots and moves, and
    grows with the model (a second for every 1,000 points). A dense rig with a `<name>_proxy.glb` beside it (proxyrig)
    is solved on the proxy and its shape keys carried to the full file.
    """
    if preset not in SOFTNESS_PRESETS:
        raise ValueError(f"unknown softness preset {preset!r}; choose from {list(SOFTNESS_PRESETS)}")
    if not spots or preset == "off":
        return {"applied": False, "reason": "no spots or softness off", "glb": str(glb_in)}
    try:
        from .softbody import solver
    except ImportError as exc:
        # FileNotFoundError is what the endpoint reports as "solver not available" (503).
        raise FileNotFoundError(f"soft motion needs SciPy (backend/requirements.txt): {exc}") from None
    src, out_p = Path(glb_in), Path(glb_out)
    if out_p.resolve() == src.resolve():
        raise ValueError("the soft-motion copy must be a new file: the stiff move is needed to bake it again")
    # The solver refuses any key it does not know, so only the ones it knows are passed on.
    clean = [{k: s[k] for k in SPOT_KEYS if k in s} if isinstance(s, dict) else s for s in spots]
    parsed = solver.parse_spots({"spots": clean})
    proxy = src.with_name(f"{src.stem}_proxy.glb")
    if proxy.is_file():
        from . import proxyrig

        timeout = max(timeout, proxyrig.vertex_count(src) / 1000.0)
    deadline = time.monotonic() + timeout

    def check() -> None:
        if time.monotonic() > deadline:
            raise RuntimeError(f"soft-tissue bake took longer than {timeout:.0f} s and was stopped")

    source = proxy if proxy.is_file() else src
    # A repeating move (walk, idle) keeps wobbling across its restart; a one-off move settles by its last frame.
    data, report = solver.add_soft_motion(source.read_bytes(), parsed, loop=looping_clips(src),
                                          amount=SOFTNESS_PRESETS[preset], check=check)
    if not report["spots"]:
        return {"applied": False, "reason": "every spot is stiff (softness 0)", "glb": str(glb_in)}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if proxy.is_file():
        solved = out_p.with_name(f"{out_p.stem}.proxy_solved.glb")
        try:
            solved.write_bytes(data)
            proxyrig.carry_shapes(src, solved, out_p, check=check)
        finally:
            solved.unlink(missing_ok=True)
    else:
        out_p.write_bytes(data)
    sidecar = write_spots_sidecar(clean, out_p.with_suffix(".soft.json"))
    return {"applied": True, "preset": preset, "spots": len(clean), "glb": str(out_p), "sidecar": str(sidecar)}
