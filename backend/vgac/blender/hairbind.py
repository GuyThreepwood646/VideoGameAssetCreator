"""Blender headless: bind the library hair to the skeleton (docs/HAIR-LIBRARY-PLAN.md section 6, rig step).

Run: blender -b --python hairbind.py -- <anim.glb> <out.glb> --hair-mesh <hair_mesh.npz> --report <hair_bind.json>
     [--hair-parts <hair_parts.json>] [--reference <prep.glb>] [--fps 24]
Run: blender -b --python hairbind.py -- <prep.glb> <out.glb> --hair-mesh <hair_mesh.npz> --report <hair_join.json>
     --no-skeleton

Runs in the rig step after the moves are made and before the spring bones (stages/rig.py hair_bind), so hit boxes,
procanim and retarget never see the hair. It builds the object VGAC_Hair from the canonical hair_mesh.npz (verts in
glTF Y-up metres in the clean-up model's space, tris, corner uv, role 0 rests on the head, 1 the scalp cap, 2+k hang
group k) with the material VGAC_Hair, parents it to the armature with an Armature modifier and gives it weights:
- by height alone, so that neighbouring strands never take different bones (copying the nearest body vertex's
  weights did, and the hair tore on fast clips): the Head's share is 1 high on the skull and falls evenly to 0 below
  the neck joint (the Head bone's head), the rest going to the chest (Spine2);
- hair lying on the skin takes the short span NEAR_SPAN and gives half of it to the Neck, as the nape under it does;
  hair hanging free of the skin takes the long span FREE_SPAN, Head to chest, so a tail bends over its length. Which
  of the two a vertex takes is its distance to the skin, evened out over the hair round it;
- far down the back the chest's share passes slowly to the hips (LOW_SPAN), so waist-length hair hangs with the body
  rather than sticking out from a twisting chest;
- at the nape, hair within a few mm of the skin takes the skin's own head, neck and torso shares (NAPE_SKIN), so
  a turning head does not sink it into the neck; the change over to the rule by height is evened out;
- hang-group vertices: the same rule; the spring chains, added next by springs.py, then take them over along the chain.
The clips are left as they are; the file is written again with the same NLA export as procanim and springs.

With --reference (the clean-up GLB the hair was fitted on) the hair is carried by the same box fit rig_fix used to put
the rig back at the clean-up size (centre in x and y, feet on the ground, uniform scale); when the rig was restored
this is the identity.

With --no-skeleton (the export of an asset with no rig) the same VGAC_Hair object is added to the clean-up GLB as it
stands, with no weights, and the report is {ok, verts, faces, seconds}.

Report: {ok, verts, faces, rest_share, nape_blend_verts, groups, bound_share, follow_error_m, seconds, transform}.
bound_share is the share of hair vertices whose weights sum to 1 on bones of the skeleton (the hair_bound check);
follow_error_m is how far the hair resting on the head strays from the head bone's own motion in one walk frame.

Everything above main() is plain numpy so the backend tests can run it without Blender.
"""
import json
import math
import os
import sys

import numpy as np

HAIR_OBJECT = "VGAC_Hair"
HAIR_MATERIAL = "VGAC_Hair"
# where the Head's share runs from 1 to 0, as metres (above, below) the neck joint
NEAR_SPAN = (0.10, 0.10)   # hair lying on the skin
FREE_SPAN = (0.14, 0.30)   # hair hanging free of it: a long soft bend, or a tumbling head tears it
LOW_SPAN = (0.30, 1.10)    # metres below the neck joint over which the chest's share passes to the hips
NAPE_SKIN = (0.008, 0.025)  # hair this close to the skin moves as the skin does, fading to not at all this far off...
NAPE_BAND = (-0.10, -0.06, 0.08, 0.12)  # ... between these heights about the neck joint (fading in, full, fading out)
NECK_SHARE = 0.5           # of the near hair's weights, how much follows the head -> neck -> chest chain
FREE_FROM_M = 0.01         # hair this close to the skin counts as lying on it...
FREE_AT_M = 0.05           # ... and this far from it as hanging free
EVEN_M = 0.03              # the grid the on-skin/free measure is evened out over
NECK_ROLES = ("Neck",)
CHEST_ROLES = ("Spine2", "Spine1", "Spine")   # the first the skeleton has
HIPS_ROLES = ("Hips",)
HEAD_ROLES = ("Head",)
MAX_INFLUENCES = 4


def role_of(name):
    """The humanoid role in a bone name: "mixamorig:Head" -> "Head"; Extra and spring bones have none."""
    n = name.split(":")[-1].split("|")[-1]
    if n.startswith("Extra_") or n.startswith("Spring_"):
        return None
    return n


def gltf_to_blender(P):
    """glTF (x, y up, z toward the viewer) -> Blender (x, -z, y)."""
    P = np.asarray(P, float).reshape(-1, 3)
    return np.stack([P[:, 0], -P[:, 2], P[:, 1]], axis=1)


def box_fit(src_lo, src_hi, dst_lo, dst_hi):
    """(scale, shift) carrying a box onto another as rig_fix.restore_from_reference does: uniform scale by the largest
    side, centred in x and y, standing on the same floor. p' = p * scale + shift."""
    src_lo, src_hi, dst_lo, dst_hi = (np.asarray(v, float) for v in (src_lo, src_hi, dst_lo, dst_hi))
    s = float(np.max(dst_hi - dst_lo)) / max(float(np.max(src_hi - src_lo)), 1e-9)
    lo, hi = src_lo * s, src_hi * s
    shift = np.array([(dst_lo[0] + dst_hi[0]) / 2 - (lo[0] + hi[0]) / 2, (dst_lo[1] + dst_hi[1]) / 2 - (lo[1] + hi[1]) / 2,
                      dst_lo[2] - lo[2]])
    return s, shift


def match_positions(A, B, tol):
    """For each point of A the index of the nearest point of B within `tol` (-1 when none), and its distance. A grid
    hash, no KD tree needed. Used to find the npz vertex (and its role) of every vertex of an imported hair object."""
    A = np.asarray(A, float).reshape(-1, 3)
    B = np.asarray(B, float).reshape(-1, 3)
    key = lambda P: np.floor(P / tol).astype(np.int64)  # noqa: E731
    table = {}
    for i, k in enumerate(map(tuple, key(B))):
        table.setdefault(k, []).append(i)
    idx = np.full(len(A), -1, np.int64)
    dist = np.full(len(A), np.inf)
    offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    for i, k in enumerate(map(tuple, key(A))):
        best, bd = -1, np.inf
        for o in offs:
            cand = table.get((k[0] + o[0], k[1] + o[1], k[2] + o[2]))
            if not cand:
                continue
            d = np.linalg.norm(B[cand] - A[i], axis=1)
            j = int(np.argmin(d))
            if d[j] < bd:
                best, bd = cand[j], float(d[j])
        if best >= 0 and bd <= tol:
            idx[i], dist[i] = best, bd
    return idx, dist


def roles_by_position(V_obj, npz_verts, npz_role, tol=1e-4):
    """The npz role of each vertex of a hair object, matched by position after both are normalised to their bounding
    boxes (the glTF export reorders and splits vertices; a uniform scale and shift between the two does not matter).
    -> (role (n,) with -1 where nothing matched, worst distance in normalised units)."""
    V = np.asarray(V_obj, float).reshape(-1, 3)
    N = np.asarray(npz_verts, float).reshape(-1, 3)

    def norm(P):
        lo, hi = P.min(axis=0), P.max(axis=0)
        return (P - (lo + hi) / 2) / max(float(np.max(hi - lo)), 1e-9)

    idx, dist = match_positions(norm(V), norm(N), tol)
    role = np.where(idx >= 0, np.asarray(npz_role)[np.clip(idx, 0, None)], -1)
    ok = idx >= 0
    return role.astype(np.int64), float(dist[ok].max()) if ok.any() else None


def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / max(e1 - e0, 1e-9), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def even_out(V, x, cell=EVEN_M):
    """The values x of the points V averaged over their surroundings: spread to the corners of a grid of `cell` and read
    back, both trilinearly, so the result changes smoothly in space."""
    V = np.asarray(V, float).reshape(-1, 3)
    x = np.asarray(x, float)
    if not len(V):
        return x
    g = (V - V.min(axis=0)) / cell
    base = np.floor(g).astype(np.int64)
    f = g - base
    size = base.max(axis=0) + 2
    nodes, share = [], []
    for corner in np.ndindex(2, 2, 2):
        c = np.array(corner)
        nodes.append(np.ravel_multi_index((base + c).T, size))
        share.append(np.prod(np.where(c, f, 1 - f), axis=1))
    nodes, share = np.stack(nodes, axis=1), np.stack(share, axis=1)
    _, at = np.unique(nodes, return_inverse=True)
    at = at.reshape(nodes.shape)
    total = np.bincount(at.ravel(), weights=share.ravel())
    value = np.bincount(at.ravel(), weights=(share * x[:, None]).ravel()) / np.maximum(total, 1e-12)
    return (share * value[at]).sum(axis=1)


def free_share(V, skin_dist):
    """0 for hair lying on the skin, 1 for hair hanging free of it, evened out over the hair round each vertex."""
    return even_out(V, smoothstep(FREE_FROM_M, FREE_AT_M, skin_dist))


def height_share(z, neck_z, span):
    """The part of the way down from the Head to the chest at height z: 0 at span[0] above the neck joint and higher,
    1 at span[1] below it and lower (Blender z up)."""
    up, down = span
    return np.clip((neck_z + up - np.asarray(z, float)) / (up + down), 0.0, 1.0)


def nape_follow(V, neck_z, weights, skin, skin_dist, head, neck, chest):
    """The weights with the hair lying on the nape moved as the skin under it. skin (n, 3): the head, neck and torso
    shares of the nearest body vertex; skin_dist its distance. -> a new list of {bone: w}."""
    V = np.asarray(V, float)
    if chest is None or not len(V):
        return weights
    dz = V[:, 2] - neck_z
    lo, full, top, hi = NAPE_BAND
    share = ((1.0 - smoothstep(NAPE_SKIN[0], NAPE_SKIN[1], skin_dist)) * smoothstep(lo, full, dz)
             * (1.0 - smoothstep(top, hi, dz)))
    share = even_out(V, share)
    skin = np.stack([even_out(V, np.asarray(skin, float)[:, k]) for k in range(3)], axis=1)
    out = []
    for i, w in enumerate(weights):
        mix = {b: x * (1.0 - share[i]) for b, x in w.items()}
        for k, b in enumerate((head, neck if neck is not None else chest, chest)):
            mix[b] = mix.get(b, 0.0) + float(share[i] * skin[i, k])
        out.append(limit_normalise(mix))
    return out


def limit_normalise(w, n=MAX_INFLUENCES):
    """{bone: weight} -> the n strongest, summing to 1 (empty stays empty)."""
    top = sorted(((b, float(x)) for b, x in w.items() if x > 1e-6), key=lambda t: -t[1])[:n]
    tot = sum(x for _, x in top)
    return {b: x / tot for b, x in top} if tot > 0 else {}


def bind_weights(V, role, neck_z, head, neck, chest, hips, skin_dist):
    """Weights for the hair's vertices. V (n, 3) Blender space; role (n,) npz roles (2+k hang group); neck_z the Head
    bone's head height; head, neck, chest, hips the bones' names (all but head None when the skeleton has none);
    skin_dist per vertex the distance to the body. -> (weights list of {bone: w}, stats)."""
    V = np.asarray(V, float)
    role = np.asarray(role)
    free = free_share(V, skin_dist)
    near_t = height_share(V[:, 2], neck_z, NEAR_SPAN)
    free_t = height_share(V[:, 2], neck_z, FREE_SPAN)
    low = np.clip((neck_z - LOW_SPAN[0] - V[:, 2]) / (LOW_SPAN[1] - LOW_SPAN[0]), 0.0, 1.0)
    out, blended, rest = [], 0, 0
    for i in range(len(V)):
        w = {head: 1.0}
        if chest is not None:
            f, t = float(free[i]), float(near_t[i])
            to_chest = f * float(free_t[i]) + (1 - f) * t
            w = {head: 1.0 - to_chest, chest: to_chest}
            if neck is not None:
                # part of the near hair goes by way of the neck: half way down it is the Neck's alone
                via = (1 - f) * NECK_SHARE
                mid = 1.0 - abs(2 * t - 1.0)
                w[neck] = via * mid
                w[head] -= via * min(t, 1 - t)
                w[chest] -= via * min(t, 1 - t)
            if hips is not None:
                w[hips] = w[chest] * float(low[i])
                w[chest] -= w[hips]
        w = limit_normalise(w)
        if w.get(head, 0.0) >= 1.0 - 1e-6:
            rest += 1
        else:
            blended += 1
        out.append(w)
    n = max(len(V), 1)
    groups = sorted({int(r) - 2 for r in role if r >= 2})
    return out, {"verts": int(len(V)), "nape_blend_verts": int(blended), "rest_share": round(rest / n, 4), "groups": groups}


def bound_share(weights, bones):
    """Share of vertices whose weights sum to 1 (within 1e-3) on bones that exist in the skeleton."""
    if not weights:
        return 0.0
    names = set(bones)
    good = sum(1 for w in weights if w and abs(sum(x for b, x in w.items() if b in names) - 1.0) <= 1e-3)
    return round(good / len(weights), 4)


def _opt(argv, flag, default=None):
    return argv[argv.index(flag) + 1] if flag in argv else default


def read_hair(npz_path):
    """The canonical hair_mesh.npz -> (verts in Blender space, tris, corner uv (tris, 3, 2), role per vertex)."""
    d = np.load(npz_path)
    Vg = np.asarray(d["verts"], float)
    tris = np.asarray(d["tris"], np.int64)
    uv = np.asarray(d["uv"], float).reshape(len(tris), 3, 2)
    role = np.asarray(d["role"], np.int64) if "role" in d.files else np.zeros(len(Vg), np.int64)
    return gltf_to_blender(Vg), tris, uv, role


def hair_object(bpy, body, V, tris, uv):  # pragma: no cover - runs inside Blender
    """The VGAC_Hair object with the VGAC_Hair material, its UV layer named as the body's, linked to the scene."""
    me = bpy.data.meshes.new(HAIR_OBJECT)
    me.from_pydata([tuple(p) for p in V], [], [tuple(int(i) for i in t) for t in tris])
    me.update()
    uv_name = body.data.uv_layers.active.name if body.data.uv_layers else "UVMap"
    layer = me.uv_layers.new(name=uv_name)
    flat = uv.reshape(-1, 2)
    # from_pydata keeps the face order and each face's corner order
    layer.data.foreach_set("uv", flat.astype(np.float32).ravel())
    for p in me.polygons:
        p.use_smooth = True
    mat = bpy.data.materials.get(HAIR_MATERIAL) or bpy.data.materials.new(HAIR_MATERIAL)
    me.materials.append(mat)
    hair = bpy.data.objects.new(HAIR_OBJECT, me)
    bpy.context.scene.collection.objects.link(hair)
    return hair


def join_without_skeleton(bpy, _common, src, dst, npz_path, report):  # pragma: no cover - runs inside Blender
    """--no-skeleton: the hair lies where it was fitted, in the clean-up model's own space."""
    _common.open_glb(src)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.name.startswith(HAIR_OBJECT)]
    if not meshes:
        report["error"] = "no model in the clean-up file"
        return
    V, tris, uv, _ = read_hair(npz_path)
    hair_object(bpy, max(meshes, key=lambda o: len(o.data.vertices)), V, tris, uv)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB", use_selection=True, export_animations=False,
                              export_apply=False)
    report.update(ok=True, verts=int(len(V)), faces=int(len(tris)))


def main():  # pragma: no cover - runs inside Blender
    import time

    import bpy
    from mathutils import Vector
    from mathutils.kdtree import KDTree

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _common

    t0 = time.time()
    argv = _common.after_double_dash()
    src, dst = os.path.abspath(argv[0]), os.path.abspath(argv[1])
    npz_path = os.path.abspath(_opt(argv, "--hair-mesh"))
    report_path = os.path.abspath(_opt(argv, "--report"))
    ref_path = _opt(argv, "--reference")
    fps = int(_opt(argv, "--fps", "24"))
    report = {"ok": False}

    def finish():
        report["seconds"] = round(time.time() - t0, 2)
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)

    if "--no-skeleton" in argv:
        join_without_skeleton(bpy, _common, src, dst, npz_path, report)
        finish()
        return
    _common.open_glb(src)
    scene = bpy.context.scene
    scene.render.fps = fps
    arm = next((o for o in scene.objects if o.type == "ARMATURE"), None)
    bodies = [o for o in scene.objects if o.type == "MESH" and o.vertex_groups and o.name != HAIR_OBJECT]
    if arm is None or not bodies:
        report["error"] = "no skinned body in the animated file"
        finish()
        return
    body = max(bodies, key=lambda o: len(o.data.vertices))
    for o in [o for o in scene.objects if o.name.startswith(HAIR_OBJECT)]:
        bpy.data.objects.remove(o, do_unlink=True)  # a hair left from an earlier bind
    V, tris, uv, role = read_hair(npz_path)
    # The rest pose: no clip playing.
    ad = arm.animation_data
    muted = []
    if ad is not None:
        ad.action = None
        muted = [(t, t.mute) for t in ad.nla_tracks]
        for t, _ in muted:
            t.mute = True
    arm.data.pose_position = "REST"
    bpy.context.view_layer.update()
    BW = body.matrix_world
    BV = np.array([tuple(BW @ v.co) for v in body.data.vertices])
    transform = {"scale": 1.0, "shift": [0.0, 0.0, 0.0], "reference": None}
    if ref_path and os.path.isfile(ref_path):
        before = set(bpy.data.objects)
        _common.import_glb(ref_path)
        new = [o for o in bpy.data.objects if o not in before]
        refs = [o for o in new if o.type == "MESH"]
        if refs:
            ro = max(refs, key=lambda o: len(o.data.vertices))
            RV = np.array([tuple(ro.matrix_world @ v.co) for v in ro.data.vertices])
            s, sh = box_fit(RV.min(0), RV.max(0), BV.min(0), BV.max(0))
            V = V * s + sh
            transform = {"scale": round(s, 6), "shift": [round(float(x), 5) for x in sh], "reference": os.path.basename(ref_path)}
        for o in new:
            bpy.data.objects.remove(o, do_unlink=True)
    report["transform"] = transform
    hair = hair_object(bpy, body, V, tris, uv)
    hair.parent = arm
    hair.matrix_parent_inverse = arm.matrix_world.inverted()
    mod = hair.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    # Weights.
    AW = arm.matrix_world
    bones = list(arm.data.bones)
    names = [b.name for b in bones]
    roles = {b.name: role_of(b.name) for b in bones}
    head = next((b for b in bones if roles[b.name] in HEAD_ROLES), None)
    if head is None:
        report["error"] = "the skeleton has no Head bone"
        finish()
        return
    neck_z = float((AW @ head.head_local).z)
    neck = next((b.name for r in NECK_ROLES for b in bones if roles[b.name] == r), None)
    chest = next((b.name for r in CHEST_ROLES for b in bones if roles[b.name] == r), None)
    kd = KDTree(len(BV))
    for j in range(len(BV)):
        kd.insert(Vector(BV[j]), j)
    kd.balance()
    closest = [kd.find(Vector(p)) for p in V]
    skin_d = np.array([c[2] for c in closest])
    gname = {g.index: g.name for g in body.vertex_groups}
    skin = np.zeros((len(V), 3))   # head, neck and torso shares of the skin under each hair vertex
    for i, c in enumerate(closest):
        for g in body.data.vertices[int(c[1])].groups:
            r = roles.get(gname.get(g.group))
            skin[i, 0 if r in HEAD_ROLES else 1 if r in NECK_ROLES else 2] += g.weight
    skin /= np.maximum(skin.sum(axis=1, keepdims=True), 1e-9)
    hips = next((b.name for r in HIPS_ROLES for b in bones if roles[b.name] == r), None)
    weights, stats = bind_weights(V, role, neck_z, head.name, neck, chest, hips, skin_d)
    weights = nape_follow(V, neck_z, weights, skin, skin_d, head.name, neck, chest)
    stats["rest_share"] = round(sum(w.get(head.name, 0.0) >= 1.0 - 1e-6 for w in weights) / max(len(weights), 1), 4)
    stats["nape_blend_verts"] = int(sum(w.get(head.name, 0.0) < 1.0 - 1e-6 for w in weights))
    for i, w in enumerate(weights):
        for b, x in w.items():
            g = hair.vertex_groups.get(b) or hair.vertex_groups.new(name=b)
            g.add([i], float(x), "REPLACE")
    report.update(stats)
    report["faces"] = int(len(tris))
    report["neck_z"] = round(neck_z, 4)
    report["head_bone"] = head.name
    report["bound_share"] = bound_share(weights, names)
    report["cap_verts"] = int(np.sum(role == 1))
    # Does it follow? One frame of the walk (or the first clip): hair resting above the neck should move exactly as the
    # head bone does.
    arm.data.pose_position = "POSE"
    try:
        tracks = list(ad.nla_tracks) if ad else []
        track = next((t for t in tracks if "walk" in t.name.lower()), tracks[0] if tracks else None)
        if track is not None and track.strips:
            for t in tracks:
                t.mute = t != track
            st = track.strips[0]
            scene.frame_set(int(round((st.frame_start + st.frame_end) / 2)))
            dg = bpy.context.evaluated_depsgraph_get()
            he = hair.evaluated_get(dg)
            m2 = he.to_mesh()
            P = np.array([tuple(he.matrix_world @ v.co) for v in m2.vertices])
            he.to_mesh_clear()
            M = AW @ arm.pose.bones[head.name].matrix @ head.matrix_local.inverted() @ AW.inverted()
            sel = [i for i, w in enumerate(weights) if w.get(head.name, 0) >= 1 - 1e-6]
            if sel and len(P) == len(V):
                exp = np.array([tuple(M @ Vector(V[i])) for i in sel])
                report["follow_error_m"] = round(float(np.max(np.linalg.norm(P[sel] - exp, axis=1))), 6)
                report["follow_clip"] = track.name
                report["moved_m"] = round(float(np.max(np.linalg.norm(P[sel] - V[sel], axis=1))), 4)
    except Exception as e:  # noqa: BLE001
        report["follow_error"] = str(e)[:200]
    for t, m in muted:
        t.mute = m
    for pb in arm.pose.bones:
        pb.location = (0, 0, 0)
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.scale = (1, 1, 1)
    scene.frame_set(1)
    bpy.ops.object.select_all(action="SELECT")
    has_anim = bool(ad and ad.nla_tracks)
    args = dict(filepath=dst, export_format="GLB", use_selection=True, export_animations=has_anim,
                export_animation_mode="NLA_TRACKS", export_force_sampling=True, export_apply=False)
    try:
        bpy.ops.export_scene.gltf(**args, export_anim_slide_to_zero=True)
    except TypeError:
        bpy.ops.export_scene.gltf(**args)
    report["ok"] = True
    report["clips"] = [t.name for t in ad.nla_tracks] if ad else []
    finish()
    print("HAIRBIND_OK", report.get("verts"), "verts", report.get("bound_share"), "bound")


if __name__ == "__main__":
    main()
