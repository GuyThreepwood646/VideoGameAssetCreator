"""The ready-to-drive Unity prefab of a wheeled vehicle (step 6, `drive_prefab`, off by default).

plan() decides from what the export already holds (the moving parts of anim_clips.json and how the vehicle moves)
whether a drive can be built, and which wheels steer and which push. The Unity importer builds the prefab from that
(drive.json, -vgacDrive); when there is none, `reason` is the plain sentence the import report and the finish card show.
Points and axles are in the model's own frame: x to the vehicle's left, y up, z forward, metres.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from . import declared_parts

AXLE_DOT = 0.96  # a wheel's axle is within about 16 degrees of across the vehicle
GROUND_SLACK = 0.25  # a wheel stands on the ground when its lowest point is within this share of its radius of the lowest
MIDDLE_SHARE = 0.25  # a wheel this close to the middle line, as a share of the widest wheel's offset, has no partner
INSET_SHARE = 0.2  # a pair whose offsets from the middle line differ by more than this is mentioned
# How a vehicle moves that a wheeled drive does not suit, in plain words.
NOT_DRIVEN = {"hover": "it hovers", "tracks": "it runs on tracks", "legs": "it walks on legs", "rails": "it runs on rails",
              "water": "it travels on water", "wings": "it flies with wings", "rotors": "it has rotors or propellers",
              "none": "it does not move"}

# The Vehicles module and, when only the new Input System is on, its package: without them the script would not compile.
VEHICLES_MODULE = "com.unity.modules.vehicles"
INPUT_PACKAGE = "com.unity.inputsystem"


def _no(reason: str) -> dict[str, Any]:
    return {"ok": False, "reason": reason, "wheels": [], "wheel_nodes": [], "notes": []}


def plan(parts: list[dict[str, Any]] | None, movement: list[str] | None, hover_clip: bool = False) -> dict[str, Any]:
    """-> {ok, reason, wheels: [{node, radius, steer, drive}], wheel_nodes (every wheel, carrying or not), notes}. parts: anim_clips.json "parts"; movement: how the
    vehicle moves (empty when nothing says); hover_clip: the model carries the bobbing clip."""
    force = list(movement or [])
    wheels = [p for p in parts or [] if p.get("kind") == "spin" and p.get("node") and p.get("pivot") and p.get("axis")
              and p.get("radius") and declared_parts.names_wheel(p.get("name"))]
    blocked = [words for key, words in NOT_DRIVEN.items() if key in force]
    count = f"{len(wheels)} wheel{'' if len(wheels) == 1 else 's'}"
    # A vehicle said to have wheels is told about its wheels first: a barrow's legs are not what stops it.
    if blocked and "wheels" not in force:
        return _no(f"Only vehicles on wheels get one, and {blocked[0]}.")
    if len(wheels) < 3:
        return _no(f"It needs at least 3 wheels that turn, and step 5 (Make it move) cut {count}. "
                   "Mark every wheel there and run it again.")
    if blocked:
        return _no(f"Only vehicles that just roll get one, and {blocked[0]}.")
    if hover_clip:
        return _no("Hover is on, which lifts and lowers the whole model. Turn Hover off at step 5 (Make it move).")
    if any(abs(float(w["axis"][0])) < AXLE_DOT for w in wheels):
        return _no("A wheel's axle does not point across the vehicle. Run step 5 (Make it move) again, or mark the "
                   "wheels there.")
    notes: list[str] = []
    ground = min(float(w["pivot"][1]) - float(w["radius"]) for w in wheels)
    standing = [w for w in wheels if float(w["pivot"][1]) - float(w["radius"]) - ground <= GROUND_SLACK * float(w["radius"])]
    if len(standing) < len(wheels):
        notes.append(f"{len(wheels) - len(standing)} wheel(s) off the ground (a spare) do not carry the vehicle.")
    if len(standing) < 3:
        return _no("Fewer than 3 of its wheels stand on the ground.")
    xs = [float(w["pivot"][0]) for w in standing]
    zs = [float(w["pivot"][2]) for w in standing]
    radius = max(float(w["radius"]) for w in standing)
    widest = max(abs(x) for x in xs)
    sides = [w for w in standing if abs(float(w["pivot"][0])) > MIDDLE_SHARE * widest]
    near = max(radius, 0.1 * (max(zs) - min(zs)))
    for w in sides:
        x, z = float(w["pivot"][0]), float(w["pivot"][2])
        partners = [o for o in sides if float(o["pivot"][0]) * x < 0 and abs(float(o["pivot"][2]) - z) <= near]
        if not partners:
            place = declared_parts.wheel_place(w["pivot"], standing, max(max(zs) - min(zs), 2 * widest))
            return _no(f"The {place} wheel has no wheel facing it on the other side, so one seems to be missing. "
                       "Mark every wheel at step 5 (Make it move) and run it again.")
        other = abs(float(partners[0]["pivot"][0]))
        if abs(x) < (1 - INSET_SHARE) * other:
            notes.append(f"Wheel {w['node']} sits further in than the wheel facing it.")
    if not sides or max(zs) - min(zs) < radius or max(xs) - min(xs) < radius:
        return _no("Its wheels do not stand both front and back and left and right, so it would fall over.")
    # The foremost wheels steer; the rest push.
    front = max(zs) - near
    rows = [{"node": w["node"], "radius": round(float(w["radius"]), 5), "steer": float(w["pivot"][2]) >= front,
             "drive": float(w["pivot"][2]) < front} for w in standing]
    if not any(r["drive"] for r in rows):
        return _no("All its wheels are at one end.")
    return {"ok": True, "reason": "", "wheels": rows, "wheel_nodes": [w["node"] for w in wheels], "notes": notes}


def project_problem(project: Path | str) -> str:
    """Why the drive script would not compile in this Unity project; "" when it would. Read only."""
    root = Path(project)
    try:
        packages = (root / "Packages" / "manifest.json").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if VEHICLES_MODULE not in packages:
        return "Your Unity project has the built-in Vehicles module switched off (Window, Package Manager, Built-in)."
    try:
        settings = (root / "ProjectSettings" / "ProjectSettings.asset").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if "activeInputHandler: 1" in settings and INPUT_PACKAGE not in packages:
        return "Your Unity project uses only the new Input System but does not have its package."
    return ""


def howto(report: dict[str, Any]) -> list[str]:
    """The "Using it in Unity" lines about the drive prefab, from the importer's report; empty when none was asked for."""
    if report.get("drivePrefab"):
        lines = [f"Ready to drive: drag {report['drivePrefab']} into a scene, above ground that has a collider, and press Play. "
                 "Arrow keys or W A S D drive and steer, Space brakes. Its speed and springs are on its VgacDrive component."]
    elif report.get("driveMessage"):
        lines = [f"No ready-to-drive prefab: {report['driveMessage']}"]
    else:
        return []
    return lines + [str(n) for n in report.get("driveNotes") or []]
