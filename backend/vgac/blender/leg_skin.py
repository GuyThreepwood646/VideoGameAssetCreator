"""Blender headless: leg and hip skin pass on a rigged GLB (WP-18), run after rig_fix and the joins.

Run: blender -b --python leg_skin.py -- <rig.glb> <out.glb> --report <json> [--passes 4] [--alpha 0.5]
     [--band 0.03] [--half 0] [--gate 0.5] [--no-keep-dominant] [--max-change 0.3]

Three changes, all on the skin weights of the leg zone only (vertices with at least LEG_MASS_MIN of their weight on
thigh, calf, foot or toe bones). Bone lengths, the rest mesh and the animation are not touched.
1. Smoothing (on by default, PASSES 4): each zone vertex takes ALPHA of its neighbours' average weights, but only
   where all its neighbours are in the zone too, so the edge of the zone (the hip and the crotch) is not pulled.
2. Knee transition, gated (GATE): thigh and calf weights are re-split by height about the knee joint, but only on a rig
   whose own shin share (shin_share, from its weights before this pass) is under GATE. Inside HALF of the body height
   either side of the knee the calf share runs from 0 to 1 over BAND (a 2 BAND wide ramp centred on the knee). The
   unconditional trial at HALF 0.10 raised leg stretch on five of eight rigs; the gate keeps rigs with their own shin
   bone untouched. --gate 0 turns the gate off and --half decides.
3. Influences: every zone vertex keeps its four largest weights and the rest are normalised to sum 1.
The copies a texture seam splits a vertex into are worked on as one (seam_groups) and get the same weights, so the seam
does not open when the leg bends.

Everything above main() is plain numpy so the backend tests can run it without Blender.
"""
import json
import os
import sys

import numpy as np

LEG_MASS_MIN = 0.05  # share of a vertex's weight on leg bones from which it is in the leg zone
MAX_INFLUENCES = 4
AUTO_BLEND = 1.0  # where the gate fires, the leg weights below the hip are this share automatic (bone heat) and the rest raw
MAX_CHANGE = 0.3  # a smoothed row whose weights moved by more than this (sum of absolute changes) keeps its own
SEAM_TOL = 0.02  # vertices at one place are one seam-split vertex when their weights differ by at most this (half the L1 difference)
# Knee gate: the knee re-split runs only on a rig whose own shin share is under GATE_SHIN_SHARE. The shin share is the mean
# calf weight of the leg-zone vertices from GATE_BAND of the body height below the knee up to the knee, measured on the
# rig's own weights before this pass. A shin share well under one half means the shin is weighted to the thigh; the
# threshold sits between that case and a shin that has its own bone. Rigs above it keep their weights exactly.
# GATE_HALF is the re-split reach used when the gate fires and --half is not given.
GATE_SHIN_SHARE = 0.5
GATE_BAND = 0.15
GATE_HALF = 0.10


def leg_group_kind(name):
    """'thigh', 'calf', 'foot', 'left' or 'right' tags for a bone name, or None when it is not a leg bone."""
    n = str(name or "").replace("mixamorig:", "").lower()
    if "upleg" in n or "thigh" in n:
        kind = "thigh"
    elif "foot" in n or "toe" in n or "ankle" in n:
        kind = "foot"
    elif n.endswith("leg") or "calf" in n or n.startswith("leg") or "leg" in n:
        kind = "calf"
    else:
        return None
    side = "left" if "left" in n or n.startswith("l_") or n.startswith("l ") else ("right" if "right" in n or n.startswith("r_") else None)
    return kind, side


def leg_zone(W, leg_cols):
    """Boolean per vertex: the share of its weight on leg columns is at least LEG_MASS_MIN."""
    if not leg_cols:
        return np.zeros(W.shape[0], dtype=bool)
    mass = W[:, leg_cols].sum(axis=1)
    return mass >= LEG_MASS_MIN


def neighbour_sums(W, edges):
    """Sum of neighbour weights per vertex, and the neighbour count and the all-neighbours-in-zone flag come from the
    caller. edges: (E, 2) vertex index pairs."""
    V, G = W.shape
    acc = np.zeros((V, G))
    deg = np.zeros(V)
    if len(edges):
        a, b = edges[:, 0], edges[:, 1]
        np.add.at(acc, a, W[b])
        np.add.at(acc, b, W[a])
        np.add.at(deg, a, 1.0)
        np.add.at(deg, b, 1.0)
    return acc, deg


def smooth_zone(W, edges, zone, passes=4, alpha=0.5, keep_dominant=True, max_change=MAX_CHANGE):
    """Smooth the weights of the zone vertices whose neighbours are all in the zone. Returns (new W, changed count).
    Rows are kept normalised where they were. With keep_dominant (default) a vertex whose strongest bone would change
    keeps its original weights: on a dwarf's cloak hem, smoothing handed hem vertices to a leg bone's neighbours and
    the hem tore into spikes at the knee (WP-18 review, frame 8 of the run clip)."""
    W = np.array(W, dtype=float, copy=True)
    if not np.any(zone) or not len(edges):
        return W, 0
    orig = W.copy()
    V = W.shape[0]
    # A vertex is smoothable when every neighbour is in the zone.
    bad = np.zeros(V, dtype=bool)
    a, b = edges[:, 0], edges[:, 1]
    np.logical_or.at(bad, a, ~zone[b])
    np.logical_or.at(bad, b, ~zone[a])
    movable = zone & ~bad
    changed = np.zeros(V, dtype=bool)
    for _ in range(max(0, int(passes))):
        acc, deg = neighbour_sums(W, edges)
        ok = movable & (deg > 0)
        if not np.any(ok):
            break
        avg = acc[ok] / deg[ok, None]
        W[ok] = (1.0 - alpha) * W[ok] + alpha * avg
        changed |= ok
    if keep_dominant:
        moved = changed & (np.argmax(W, axis=1) != np.argmax(orig, axis=1))
        W[moved] = orig[moved]
        changed &= ~moved
    if max_change > 0:
        # Rows whose weights moved by more than max_change (sum of absolute changes) keep their original weights.
        far = changed & (np.abs(W - orig).sum(axis=1) > max_change)
        W[far] = orig[far]
        changed &= ~far
    return W, int(changed.sum())


def narrow_knee(W, z, zone, thigh_cols, calf_cols, knee_z, height, band=0.03, half=0.10):
    """Re-split thigh and calf weight by height about the knee. Only zone vertices within `half` * height of the knee
    change. Returns (new W, count changed)."""
    W = np.array(W, dtype=float, copy=True)
    if height <= 0 or not thigh_cols or not calf_cols:
        return W, 0
    band_m = max(1e-6, band * height)
    half_m = half * height
    near = zone & (np.abs(z - knee_z) <= half_m)
    tot = W[:, thigh_cols].sum(axis=1) + W[:, calf_cols].sum(axis=1)
    sel = near & (tot > 1e-9)
    if not np.any(sel):
        return W, 0
    rows = np.where(sel)[0]
    # Calf share: 0 above the knee, 1 below it, a linear ramp of 2 * band_m centred on the knee.
    calf_share = np.clip(0.5 - (z[rows] - knee_z) / (2.0 * band_m), 0.0, 1.0)
    # Within each group the columns keep their own proportions (left and right legs never share a column pair).
    for cols, share in ((thigh_cols, 1.0 - calf_share), (calf_cols, calf_share)):
        sub = W[np.ix_(rows, cols)]
        s = sub.sum(axis=1)
        frac = np.where(s[:, None] > 1e-12, sub / np.maximum(s[:, None], 1e-12), 0.0)
        W[np.ix_(rows, cols)] = frac * (tot[rows] * share)[:, None]
    return W, int(len(rows))


def cap_influences(W, k=MAX_INFLUENCES, rows=None):
    """Keep the k largest weights of each row (rows: a boolean mask, default all) and normalise to sum 1.
    Returns (new W, rows whose influence count was above k before)."""
    W = np.array(W, dtype=float, copy=True)
    idx = np.arange(W.shape[0]) if rows is None else np.where(rows)[0]
    if len(idx) == 0:
        return W, 0
    sub = W[idx]
    over = int(np.sum((sub > 1e-6).sum(axis=1) > k))
    if sub.shape[1] > k:
        cut = -np.sort(-sub, axis=1)[:, k - 1:k]
        sub = np.where(sub >= cut, sub, 0.0)
        # Ties at the cut can keep more than k; take the first k in column order among them.
        extra = (sub > 1e-6).sum(axis=1) > k
        for r in np.where(extra)[0]:
            cols = np.where(sub[r] > 1e-6)[0]
            keep = cols[np.argsort(-sub[r, cols], kind="stable")][:k]
            row = np.zeros(sub.shape[1])
            row[keep] = sub[r, keep]
            sub[r] = row
    s = sub.sum(axis=1)
    sub = np.where(s[:, None] > 1e-12, sub / np.maximum(s[:, None], 1e-12), sub)
    W[idx] = sub
    return W, over


def max_influences(W):
    return int((np.asarray(W) > 1e-6).sum(axis=1).max()) if np.size(W) else 0


def shin_share(W, z, zone, calf_cols, knee_z, height):
    """Mean calf weight of the leg-zone vertices from GATE_BAND of the height below the knee up to the knee, or None
    when there are none (no knee, no calf bones or no zone vertices in that band)."""
    if knee_z is None or not calf_cols or not np.any(zone):
        return None
    band = zone & (z >= knee_z - GATE_BAND * height) & (z < knee_z)
    if not np.any(band):
        return None
    return float(np.asarray(W)[band][:, calf_cols].sum(axis=1).mean())


def auto_legs(W, auto, zone, z, hip_z, leg_cols, blend=AUTO_BLEND):
    """Leg-chain rows below the hip: the leg columns' total weight is kept and shared out as blend * automatic + (1 -
    blend) * raw, the automatic share taken over the leg columns only. Rows above the hip and non-leg columns are not
    touched. Returns (new W, rows changed, leg rows below the hip that the automatic weights left empty)."""
    W = np.array(W, dtype=float, copy=True)
    if hip_z is None or not leg_cols or auto is None:
        return W, 0, 0
    rows = np.where(zone & (z < hip_z))[0]
    if not len(rows):
        return W, 0, 0
    raw = W[np.ix_(rows, leg_cols)]
    mass = raw.sum(axis=1)
    A = np.asarray(auto, dtype=float)[np.ix_(rows, leg_cols)]
    a_sum = A.sum(axis=1)
    empty = int(np.sum((a_sum <= 1e-9) & (mass > 1e-9)))
    ok = (a_sum > 1e-9) & (mass > 1e-9)
    if not np.any(ok):
        return W, 0, empty
    rows, raw, mass, A, a_sum = rows[ok], raw[ok], mass[ok], A[ok], a_sum[ok]
    frac_auto = A / a_sum[:, None]
    frac_raw = raw / mass[:, None]
    mixed = blend * frac_auto + (1.0 - blend) * frac_raw
    W[np.ix_(rows, leg_cols)] = mixed * mass[:, None]
    return W, int(len(rows)), empty


def seam_groups(co, W, tol=SEAM_TOL):
    """Group number per vertex: the copies a UV or normal seam splits a vertex into (same place, weights within `tol`,
    half the sum of absolute differences) share one. Copies that already carry different weights stay apart."""
    key = np.round(np.asarray(co, dtype=float) / 1e-5).astype(np.int64)
    _, place = np.unique(key, axis=0, return_inverse=True)
    out = np.zeros(len(key), dtype=int)
    heads = {}  # place -> [(first vertex, group)]
    count = 0
    for v, at in enumerate(place.ravel()):
        for first, grp in heads.setdefault(int(at), []):
            if 0.5 * np.abs(W[v] - W[first]).sum() <= tol:
                out[v] = grp
                break
        else:
            heads[int(at)].append((v, count))
            out[v] = count
            count += 1
    return out


def run_numpy(W, edges, z, names, knee_z, height, passes=4, alpha=0.5, band=0.03, half=0.0, keep_dominant=True,
              max_change=MAX_CHANGE, gate=0.0, hip_z=None, auto_provider=None, co=None):
    """The whole pass on arrays. names: one bone name per column. Returns (W, report dict).
    gate: where the rig's own shin share is under this value, the leg chain below the hip is re-weighted from the
    automatic (bone heat) weights that auto_provider() returns (AUTO_BLEND); 0 means the gate is off and `half` decides,
    as before. An auto_provider that returns None leaves the weights unchanged.
    co: (V, 3) positions. Given, the copies of a seam-split vertex are worked on as one and all get the same new weights:
    smoothed apart, the seam would open when the leg bends."""
    W = np.asarray(W, dtype=float)
    if co is not None and len(W):
        grp = seam_groups(co, W)
        n = int(grp.max()) + 1
        if n < len(W):
            cnt = np.bincount(grp, minlength=n).astype(float)

            def mean(a):
                a = np.asarray(a, dtype=float)
                out = np.zeros((n,) + a.shape[1:])
                np.add.at(out, grp, a)
                return out / cnt.reshape((-1,) + (1,) * (a.ndim - 1))

            eg = grp[np.asarray(edges, dtype=int).reshape(-1, 2)]
            eg = np.unique(np.sort(eg[eg[:, 0] != eg[:, 1]], axis=1), axis=0).reshape(-1, 2)
            provider = None
            if auto_provider is not None:
                def provider():
                    auto = auto_provider()
                    return None if auto is None else mean(auto)
            Wg = mean(W)
            Wg2, report = run_numpy(Wg, eg, mean(z), names, knee_z, height, passes=passes, alpha=alpha, band=band,
                                    half=half, keep_dominant=keep_dominant, max_change=max_change, gate=gate, hip_z=hip_z,
                                    auto_provider=provider)
            rows = (np.abs(Wg2 - Wg).sum(axis=1) > 1e-9)[grp]
            out = W.copy()
            out[rows] = Wg2[grp[rows]]
            report["seam_copies"] = int(len(W) - n)
            return out, report
    kinds = [leg_group_kind(n) for n in names]
    leg_cols = [i for i, k in enumerate(kinds) if k]
    zone = leg_zone(W, leg_cols)
    report = {"zone_vertices": int(zone.sum()), "max_influences_before": max_influences(W), "passes": passes,
              "alpha": alpha, "band": band, "half": half}
    W1, smoothed = smooth_zone(W, edges, zone, passes=passes, alpha=alpha, keep_dominant=keep_dominant,
                               max_change=max_change)
    report["smoothed_vertices"] = smoothed
    thigh_cols, calf_cols = [], []
    for side in ("left", "right"):
        t = [i for i, k in enumerate(kinds) if k and k[0] == "thigh" and k[1] == side]
        c = [i for i, k in enumerate(kinds) if k and k[0] == "calf" and k[1] == side]
        if t and c:
            thigh_cols += t
            calf_cols += c
    # The gate reads the rig's own weights (before smoothing): a shin already on its own bone keeps its weights.
    share = shin_share(W, z, zone, calf_cols, knee_z, height)
    fired = gate > 0 and share is not None and share < gate
    report.update(shin_share=None if share is None else round(share, 4), gate=gate, gate_fired=bool(fired))
    W2 = W1
    if fired:
        auto = auto_provider() if auto_provider is not None else None
        if auto is None:
            report.update(narrowed_vertices=0, knee_z=None, reason="automatic weights unavailable")
        else:
            leg_only = leg_cols
            W2, rows_changed, empty = auto_legs(W1, auto, zone, z, hip_z, leg_only)
            report.update(narrowed_vertices=0, knee_z=None, auto_rows=rows_changed, auto_empty_rows=empty,
                          hip_z=None if hip_z is None else round(float(hip_z), 4))
            if rows_changed:
                report["reason"] = "automatic leg weights"
            elif empty:
                report["reason"] = "automatic weights empty on the leg rows below the hip"
            else:
                report["reason"] = "no leg rows below the hip"
    elif half > 0 and thigh_cols and calf_cols and knee_z is not None:
        W2, narrowed = narrow_knee(W1, z, zone, thigh_cols, calf_cols, knee_z, height, band=band, half=half)
        report.update(narrowed_vertices=narrowed, knee_z=round(float(knee_z), 4), half=half)
    else:
        report.update(narrowed_vertices=0, knee_z=None,
                      reason="knee transition off" if half <= 0 else "no thigh and calf pair")
    W3, over = cap_influences(W2, rows=zone)
    report.update(over_four_before_cap=over, max_influences_after=max_influences(W3),
                  row_sum_error=float(np.abs(W3[zone].sum(axis=1) - 1.0).max()) if np.any(zone) else 0.0)
    return W3, report


# ---- Blender side -------------------------------------------------------------------------------------------------


def automatic_weights(arm, o, vg_names):  # pragma: no cover - runs inside Blender
    """Bone heat (automatic) weights of mesh o for the armature's bones, as a (V, len(vg_names)) array of o's own vertices,
    or None when Blender cannot make them. Bone heat gives no weights on a mesh with doubled vertices or open edges (it
    fails without an error), so the solve runs on a copy with doubles merged and loose vertices removed; each of o's
    vertices then takes the weights of the nearest copy vertex. o is not changed."""
    import bpy
    from mathutils import kdtree
    scene = bpy.context.scene
    if bpy.context.object is not None and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    dup = o.copy()
    dup.data = o.data.copy()
    scene.collection.objects.link(dup)
    mesh = dup.data
    try:
        bpy.ops.object.select_all(action="DESELECT")
        dup.select_set(True)
        bpy.context.view_layer.objects.active = dup
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.remove_doubles(threshold=1e-5)
        bpy.ops.mesh.delete_loose()
        bpy.ops.mesh.normals_make_consistent(inside=False)
        bpy.ops.object.mode_set(mode="OBJECT")
        for g in list(dup.vertex_groups):
            dup.vertex_groups.remove(g)
        bpy.ops.object.select_all(action="DESELECT")
        dup.select_set(True)
        arm.select_set(True)
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        idx = {n: i for i, n in enumerate(vg_names)}
        clean = np.zeros((len(mesh.vertices), len(vg_names)))
        for v in mesh.vertices:
            for g in v.groups:
                name = dup.vertex_groups[g.group].name
                if name in idx:
                    clean[v.index, idx[name]] = g.weight
        if not clean.any():
            return None
        tree = kdtree.KDTree(len(mesh.vertices))
        for v in mesh.vertices:
            tree.insert(v.co, v.index)
        tree.balance()
        out = np.zeros((len(o.data.vertices), len(vg_names)))
        for v in o.data.vertices:
            _, near, _ = tree.find(v.co)
            out[v.index] = clean[near]
        return out
    except RuntimeError:
        return None
    finally:
        if bpy.context.object is not None and bpy.context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.data.objects.remove(dup, do_unlink=True)
        bpy.data.meshes.remove(mesh)


def main():  # pragma: no cover - runs inside Blender
    import bmesh  # noqa: F401
    import bpy
    from mathutils import Vector  # noqa: F401

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _common  # noqa: E402

    argv = _common.after_double_dash()
    src, dst = os.path.abspath(argv[0]), os.path.abspath(argv[1])
    report_path = _common.opt("--report", None)
    passes = int(_common.opt("--passes", "4"))
    alpha = float(_common.opt("--alpha", "0.5"))
    band = float(_common.opt("--band", "0.03"))
    half = float(_common.opt("--half", "0"))
    gate = float(_common.opt("--gate", str(GATE_SHIN_SHARE)))
    keep_dom = not _common.flag("--no-keep-dominant")
    max_change = float(_common.opt("--max-change", str(MAX_CHANGE)))
    _common.open_glb(src)
    scene = bpy.context.scene
    arm = next((o for o in scene.objects if o.type == "ARMATURE"), None)
    meshes = [o for o in scene.objects if o.type == "MESH" and o.vertex_groups]
    report = {"ok": False, "meshes": []}
    if arm is None or not meshes:
        report["reason"] = "no armature or no skinned mesh"
    else:
        names = [b.name for b in arm.data.bones]
        bone_world = {b.name: arm.matrix_world @ b.head_local for b in arm.data.bones}
        for o in meshes:
            vg_names = [g.name for g in o.vertex_groups]
            V = len(o.data.vertices)
            W = np.zeros((V, len(vg_names)))
            for v in o.data.vertices:
                for g in v.groups:
                    W[v.index, g.group] = g.weight
            co = np.array([tuple(o.matrix_world @ v.co) for v in o.data.vertices], dtype=float).reshape(-1, 3)
            edges = np.array([[e.vertices[0], e.vertices[1]] for e in o.data.edges], dtype=int).reshape(-1, 2)
            height = float(co[:, 2].max() - co[:, 2].min()) if V else 0.0
            knee_z = None
            for side in ("left", "right"):
                for n in names:
                    k = leg_group_kind(n)
                    if k and k[0] == "calf" and k[1] == side and n in bone_world:
                        zk = float(bone_world[n].z)
                        knee_z = zk if knee_z is None else (knee_z + zk) / 2
            thigh_z = [float(bone_world[n].z) for n in names if (leg_group_kind(n) or ("", None))[0] == "thigh" and n in bone_world]
            hip_z = sum(thigh_z) / len(thigh_z) if thigh_z else None
            W2, rep = run_numpy(W, edges, co[:, 2], vg_names, knee_z, height, passes=passes, alpha=alpha, band=band, half=half,
                                 gate=gate, hip_z=hip_z, auto_provider=lambda o=o: automatic_weights(arm, o, vg_names),
                                 keep_dominant=keep_dom, max_change=max_change, co=co)
            for gi, g in enumerate(o.vertex_groups):
                g.remove([v.index for v in o.data.vertices])
            for gi, g in enumerate(o.vertex_groups):
                for vi in np.where(W2[:, gi] > 1e-6)[0]:
                    g.add([int(vi)], float(W2[vi, gi]), "REPLACE")
            rep["mesh"] = o.name
            report["meshes"].append(rep)
        report["ok"] = True
    if report_path:
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
    if report["ok"]:
        bpy.ops.object.select_all(action="DESELECT")
        keep = [o for o in scene.objects if o.type == "ARMATURE" or (o.type == "MESH" and o.vertex_groups)]
        for o in keep:
            o.select_set(True)
        bpy.context.view_layer.objects.active = keep[0]
        bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB", use_selection=True, export_apply=False, export_animations=True)
    print("LEG_SKIN_OK" if report["ok"] else "LEG_SKIN_SKIPPED", report.get("reason", ""))


if __name__ == "__main__":  # pragma: no cover
    main()
