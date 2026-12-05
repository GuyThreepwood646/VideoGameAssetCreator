"""Fold in a skin tag by the eyes: the piece eyehair.lone_hair flags (a raised piece beside an eye whose colour does not
reach the scalp hair), pulled back onto the face and painted skin.

The 3D builder sometimes pushes a patch of the head's own surface out beside an eye, and the picture paint colours it
partly skin, partly hair: a tag that is neither face nor fringe. Its edge is joined to the face all round, so deleting
it would leave a hole (cutting and filling such flaps left jagged lids before). Instead:

1. Find it: the head view of srcproject.face_zone, the check's own measure (eyehair.lone_hair), and the triangles under
   the flagged pixels, grown over neighbours whose corners stand GROW_M or more out of the head on average (the depth
   closed over srcproject.HOLD_UNDER_M), within the check's reach of the eyes (eyehair.REACH eye gaps: the growth
   never runs on into the hair). Triangles over an eye opening (EYE_OPEN around each eye point) are never taken.
2. Fold it: its vertices inside the edge move onto the smooth surface the edge spans (each the mean of its neighbours,
   the edge fixed), on the part of the model that holds it; every other part keeps its bytes.
3. Paint it: its texels take the colour of the skin round it (the head view after the fold, filled from skin-coloured
   pixels only: hair, brows, lashes and the eyes are not sources, so no dark smudge is drawn onto the lid); the normal
   map is flat there, the metal off, roughness and occlusion those of the ring round it. Surface the piece hid in the
   head view and the fold uncovers is painted the same way (the paint left it whatever lay behind the tag).
A second kind is found the same way and folded the same: a hair-coloured flap that hangs from the hair down the temple
and round the outer corner of an eye, lying close on the face (hanging_flap). The check does not flag it, since its
colour reaches the scalp, but it reads as a skin tag once the finish lightens it. A real lock beside the face hangs clear
of the cheek, and a fringe ends above the eye line or lies on the forehead; neither is taken.
4. Again, up to MAX_PASSES: the check is measured again, and raised triangles still standing next to what was folded
   (a sliver the first piece stopped short of) are folded too.

A pass that would add open edges or slivers round the spot is undone and the work stops there. A model the check does
not flag is not written at all. Never raises: a failure leaves the model and its maps as they were.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import eyehair, face, glbparts

GROW_M = 0.003  # a neighbour joins the piece when its corners stand this far out of the head on average
NEXT_RING = 2  # triangles this many steps from what was folded are looked at again on the next pass
MAX_PASSES = 4
EYE_OPEN = (0.3, 0.14)  # half-width and half-height round each eye point, in eye gaps: never folded or painted
MAX_PIECE_SHARE = 0.5  # a piece seen larger than this share of the eye gap squared is not a tag: left alone
UNCOVER_PX = 6  # head-view pixels round the folded piece where surface it hid is looked for
OPEN_AO_PERCENTILE = 90
SOURCE_RING_PX = 30  # the fill takes its colours from skin within this many head-view pixels of the piece
SLIVER_DEG = 5.0
FLAP_MIN_PX = 50  # head-view pixels: smaller raised pieces are left alone
FLAP_HAIR = 0.5  # share of a flap's pixels nearer the hair colour than the skin
FLAP_TOUCH = 0.05  # eye gaps: a flap comes this close to an eye opening
FLAP_BELOW = 0.15  # eye gaps: a flap reaches this far below the eye line
FLAP_STAND_M = 0.012  # a flap's triangles stand less than this out of the head (median): it lies on the face
MAP_KEYS = ("base_color", "normal", "metallic", "roughness", "ao")
FLAT_NORMAL = (0.5, 0.5, 1.0)


# --- finding ---------------------------------------------------------------------------------------------------------
def _scaled(mesh: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray, float]:
    v = mesh["verts"]
    lo, hi = v.min(axis=0), v.max(axis=0)
    shift = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
    k = eyehair.PERSON_M / max(float(hi[1] - lo[1]), 1e-9)
    verts = (v - shift) * k
    return {**mesh, "verts": verts, "vnormals": face.smooth_normals(verts, mesh["faces"])}, shift, k


def closed_depth(view: dict[str, Any], cam: face.Camera) -> np.ndarray:
    """The head view's depth closed over srcproject.HOLD_UNDER_M: the surface under anything narrower standing out."""
    import cv2  # noqa: PLC0415

    from . import srcproject  # noqa: PLC0415

    z = view["raster"]["z"]
    m = np.isfinite(z)
    zf = np.where(m, z, float(np.max(z[m])) if m.any() else 0.0).astype(np.float32)
    n = max(3, int(round(srcproject.HOLD_UNDER_M / (cam.scale / cam.size))))
    return cv2.morphologyEx(zf, cv2.MORPH_CLOSE, np.ones((n, n), np.uint8)).astype(np.float64)


def look(mesh: dict[str, Any], picture: np.ndarray, head_yaw: float) -> dict[str, Any] | None:
    """The check's measure on the model, with what the fold needs: {value, mask, view, info, cam, eyes, gap, hair_lab,
    stand (n,) metres each vertex stands out of the head}. None when no face, eyes or hair colour is found."""
    from . import facemarks, srcproject  # noqa: PLC0415

    zone = srcproject.face_zone(mesh, picture, float(head_yaw))
    if not zone.get("found"):
        return None
    view, info, cam = zone["view"], zone["info"], zone["cam"]
    seg = face.hair_and_skin(view["image"], view["image"], info, view["mask"])
    marks = facemarks.points(view["image"])
    if seg.get("hair_lab") is None or not marks or len(marks.get("eyes") or []) < 2:
        return None
    eyes = np.asarray(marks["eyes"], dtype=np.float64)[:2]
    r = eyehair.lone_hair(view, info, seg["hair_lab"], eyes, srcproject.proud_of_face(view, cam))
    under = closed_depth(view, cam)
    p, d = cam.project(mesh["verts"])
    xi = np.clip(p[:, 0].astype(int), 0, cam.size - 1)
    yi = np.clip(p[:, 1].astype(int), 0, cam.size - 1)
    out = {"value": r["value"], "mask": r["mask"], "view": view, "info": info, "cam": cam, "eyes": eyes,
           "gap": float(np.linalg.norm(eyes[1] - eyes[0])), "hair_lab": np.asarray(seg["hair_lab"], dtype=np.float64),
           "stand": under[yi, xi] - d, "pts": p}
    out["flap"] = hanging_flap(out, mesh["faces"], srcproject.proud_of_face(view, cam))
    return out


def hanging_flap(seen: dict[str, Any], faces: np.ndarray, proud: np.ndarray) -> np.ndarray:
    """Head-view pixels (S,S) of raised pieces by the eyes that are hair flaps lying on the face round an eye's outer
    corner: a connected piece of proud pixels within the check's reach, off the eye openings and not across the midline,
    FLAP_HAIR hair-coloured, within FLAP_TOUCH of an eye opening, reaching FLAP_BELOW below the eye line, and whose
    triangles stand under FLAP_STAND_M out of the head (median)."""
    import cv2  # noqa: PLC0415

    view, eyes, gap = seen["view"], seen["eyes"], seen["gap"]
    mask = view["mask"]
    S = mask.shape[0]
    Y, X = np.mgrid[0:S, 0:S]
    near = np.min(np.stack([np.hypot(X - e[0], Y - e[1]) for e in eyes]), axis=0) < eyehair.REACH * gap
    opening = eye_open(np.stack([X.ravel() + 0.5, Y.ravel() + 0.5], axis=1), eyes, gap).reshape(S, S)
    lab = face.to_lab(np.clip(view["image"], 0.0, 1.0))
    k = np.array([0.5, 1.0, 1.0])
    hairc = mask & (np.linalg.norm((lab - seen["hair_lab"]) * k, axis=-1)
                    < np.linalg.norm((lab - np.asarray(seen["info"]["skin"], dtype=np.float64)) * k, axis=-1))
    touch = face.dilate_mask(opening, max(1, int(round(FLAP_TOUCH * gap))))
    tri = view["raster"]["tri"]
    stand_tri = seen["stand"][faces].mean(axis=1)
    mid_x = float(np.mean(eyes[:, 0]))
    eye_line = float(np.mean(eyes[:, 1]))
    n, lbl = cv2.connectedComponents((proud & near & ~opening).astype(np.uint8), connectivity=8)
    out = np.zeros(mask.shape, dtype=bool)
    for i in range(1, n):
        piece = lbl == i
        if piece.sum() < FLAP_MIN_PX:
            continue
        ys, xs = np.nonzero(piece)
        if xs.min() < mid_x < xs.max() or not (piece & touch).any() or ys.max() - eye_line < FLAP_BELOW * gap:
            continue
        if hairc[piece].mean() < FLAP_HAIR:
            continue
        t = np.unique(tri[piece & (tri >= 0)])
        if len(t) and float(np.median(stand_tri[t])) < FLAP_STAND_M:
            out |= piece
    return out


def eye_open(pts: np.ndarray, eyes: np.ndarray, gap: float) -> np.ndarray:
    """Which view points (n,2) lie over an eye opening."""
    out = np.zeros(len(pts), dtype=bool)
    for e in eyes:
        out |= ((pts[:, 0] - e[0]) / (EYE_OPEN[0] * gap)) ** 2 + ((pts[:, 1] - e[1]) / (EYE_OPEN[1] * gap)) ** 2 < 1.0
    return out


def neighbours(faces: np.ndarray, wid: np.ndarray) -> list[np.ndarray]:
    """Triangles sharing a welded edge, per triangle."""
    e: dict[tuple[int, int], list[int]] = {}
    for t, f in enumerate(wid[faces]):
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            e.setdefault((min(a, b), max(a, b)), []).append(t)
    nb: list[list[int]] = [[] for _ in range(len(faces))]
    for ts in e.values():
        for t in ts:
            nb[t].extend(x for x in ts if x != t)
    return [np.asarray(x, dtype=np.int64) for x in nb]


def ring(sel: np.ndarray, nb: list[np.ndarray], n: int) -> np.ndarray:
    out = sel.copy()
    for _ in range(n):
        add = np.zeros_like(out)
        for t in np.nonzero(out)[0]:
            add[nb[t]] = True
        out |= add
    return out


def weld(verts: np.ndarray) -> np.ndarray:
    key = np.round(verts * 1e5).astype(np.int64)
    return np.unique(key, axis=0, return_inverse=True)[1].reshape(-1)


def piece_of(seeds: np.ndarray, stand_tri: np.ndarray, allowed: np.ndarray, nb: list[np.ndarray]) -> np.ndarray:
    """The seed triangles grown over allowed neighbours standing GROW_M or more out of the head (stand_tri)."""
    sel = seeds & allowed
    while True:
        grow = ring(sel, nb, 1) & allowed & (stand_tri >= GROW_M)
        if (sel | grow).sum() == sel.sum():
            return sel
        sel |= grow


# --- folding ---------------------------------------------------------------------------------------------------------
def membrane(verts: np.ndarray, faces: np.ndarray, wid: np.ndarray, piece: np.ndarray) -> tuple[np.ndarray, int]:
    """The welded vertices only the piece's triangles use, each moved to the mean of its welded neighbours (the rest
    fixed): the smooth surface the piece's edge spans. -> (new vertices, points moved)."""
    nw = int(wid.max()) + 1
    inside = np.zeros(nw, dtype=bool)
    inside[wid[faces[piece]].ravel()] = True
    edge = np.zeros(nw, dtype=bool)
    edge[wid[faces[~piece]].ravel()] = True
    free = np.nonzero(inside & ~edge)[0]
    if not len(free):
        return verts.copy(), 0
    pos = np.zeros((nw, 3))
    pos[wid] = verts
    nbs: dict[int, set[int]] = {}
    for f in wid[faces[piece]]:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            nbs.setdefault(int(a), set()).add(int(b))
            nbs.setdefault(int(b), set()).add(int(a))
    idx = {int(w): i for i, w in enumerate(free)}
    A = np.zeros((len(free), len(free)))
    B = np.zeros((len(free), 3))
    for w, i in idx.items():
        ns = nbs[w]
        A[i, i] = len(ns)
        for n in ns:
            if n in idx:
                A[i, idx[n]] -= 1.0
            else:
                B[i] += pos[n]
    pos[free] = np.linalg.solve(A, B)
    return pos[wid], int(len(free))


def mesh_faults(verts: np.ndarray, faces: np.ndarray, wid: np.ndarray, region: np.ndarray) -> dict[str, int]:
    """Round the spot (triangles in region): open welded edges, slivers (smallest angle under SLIVER_DEG), folded edges
    (neighbours turning more than 120 degrees)."""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(b - a, c - a)
    nrm = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-15)

    def ang(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
        u, v = q - p, r - p
        cos = (u * v).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-15)
        return np.degrees(np.arccos(np.clip(cos, -1, 1)))

    R = np.nonzero(region)[0]
    amin = np.minimum(np.minimum(ang(a[R], b[R], c[R]), ang(b[R], c[R], a[R])), ang(c[R], a[R], b[R]))
    e: dict[tuple[int, int], list[int]] = {}
    for t in R:
        f = wid[faces[t]]
        for p, q in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            e.setdefault((min(p, q), max(p, q)), [])
    for t, f in enumerate(wid[faces]):
        for p, q in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            k = (min(p, q), max(p, q))
            if k in e:
                e[k].append(t)
    open_e = sum(1 for ts in e.values() if len(ts) == 1)
    folded = sum(1 for ts in e.values() if len(ts) == 2 and float(nrm[ts[0]] @ nrm[ts[1]]) < -0.5)
    return {"open_edges": int(open_e), "slivers": int((amin < SLIVER_DEG).sum()), "folded_edges": int(folded)}


# --- painting --------------------------------------------------------------------------------------------------------
def skin_fill(image: np.ndarray, mask: np.ndarray, piece_px: np.ndarray, info: dict[str, Any], hair_lab: np.ndarray,
              eyes: np.ndarray, gap: float) -> np.ndarray:
    """The head view with the piece's pixels filled from the skin round them: pixels nearer the hair colour than the
    skin's, darker than the skin by a third, or over an eye opening are not sources (Lab, lightness counted half)."""
    import cv2  # noqa: PLC0415

    lab = face.to_lab(np.clip(image, 0, 1))
    k = np.array([0.5, 1.0, 1.0])
    skin = np.asarray(info["skin"], dtype=np.float64)
    skinlike = mask & (np.linalg.norm((lab - skin) * k, axis=-1) < np.linalg.norm((lab - hair_lab) * k, axis=-1)) \
        & (lab[..., 0] > skin[0] * (2.0 / 3.0))
    S = mask.shape[0]
    Y, X = np.mgrid[0:S, 0:S]
    opening = eye_open(np.stack([X.ravel() + 0.5, Y.ravel() + 0.5], axis=1), eyes, gap).reshape(S, S)
    near = face.dilate_mask(piece_px, SOURCE_RING_PX)
    hole = face.dilate_mask(piece_px, 2) | (near & ~(skinlike & ~opening))
    img8 = (np.clip(image, 0, 1) * 255).round().astype(np.uint8)
    filled = cv2.inpaint(img8, hole.astype(np.uint8) * 255, 8, cv2.INPAINT_NS)
    return filled.astype(np.float64) / 255.0


def texels(mesh: dict[str, Any], T: int, tris: np.ndarray) -> dict[str, np.ndarray]:
    """{ys, xs, pos (n,3), covered (T,T)} of the triangles' texels at size T."""
    uvp = face.uv_pixels(mesh["uv"], T)
    ras = face.rasterise(uvp, np.zeros(len(uvp)), mesh["faces"], T, np.nonzero(tris)[0])
    cov = ras["tri"] >= 0
    ys, xs = np.nonzero(cov)
    return {"ys": ys, "xs": xs, "pos": face.interpolate(mesh["verts"], mesh["faces"], ras)[cov], "covered": cov}


def spill_into(img: np.ndarray, written: np.ndarray, keep: np.ndarray, px: int = 3) -> np.ndarray:
    """The written texels' values carried px texels into texels no triangle uses (so filtering at the edge of a
    texture island does not pull in the old colour)."""
    from . import hair  # noqa: PLC0415

    out = img.copy()
    if out.ndim == 2:
        return hair.spill(out, written, keep, px)
    for ch in range(out.shape[2]):
        out[..., ch] = hair.spill(out[..., ch], written, keep, px)
    return out


def paint_maps(maps: dict[str, Path], part_mesh: dict[str, Any], material_mesh: dict[str, Any], paint: np.ndarray,
               cam: face.Camera, fill: np.ndarray, out_dir: Path, tag: str) -> tuple[dict[str, Path], int]:
    """The texels of the triangles in `paint` in every map: base colour from the fill (sampled where each texel's surface
    point is seen), normal flat, metal 0, roughness and occlusion the median of the ring round them.
    -> (new map files, base colour texels written)."""
    from PIL import Image  # noqa: PLC0415

    files: dict[str, Path] = {}
    written_n = 0
    for key in MAP_KEYS:
        p = maps.get(key)
        if p is None or not Path(p).is_file():
            continue
        im = Image.open(p)
        grey = im.mode in ("L", "I", "I;16", "F")
        arr = np.asarray(im.convert("L") if grey else im.convert("RGB"), dtype=np.float64) / 255.0
        T = arr.shape[0]
        reg = texels(part_mesh, T, paint)
        if not len(reg["ys"]):
            continue
        used = texels(material_mesh, T, np.ones(len(material_mesh["faces"]), dtype=bool))["covered"]
        written = reg["covered"]
        new = arr.copy()
        if key == "base_color":
            sp, _ = cam.project(reg["pos"])
            new[reg["ys"], reg["xs"]] = face.sample(fill, sp[:, 0], sp[:, 1])
            written_n = int(written.sum())
        elif key == "normal":
            new[reg["ys"], reg["xs"]] = np.asarray(FLAT_NORMAL) if not grey else 0.5
        elif key == "metallic":
            new[reg["ys"], reg["xs"]] = 0.0
        else:
            # roughness: the ring's median; occlusion: open skin, the ring's lighter values (the ring also holds the
            # hair's shadowed edge)
            r = max(2, T // 340)
            band = face.dilate_mask(written, r * 3) & ~face.dilate_mask(written, r) & used
            if not band.any():
                continue
            new[reg["ys"], reg["xs"]] = np.percentile(arr[band], OPEN_AO_PERCENTILE if key == "ao" else 50, axis=0)
        new = spill_into(new, written, used & ~written)
        dest = out_dir / f"{key}_{tag}.png"
        out = (np.clip(new, 0, 1) * 255).round().astype(np.uint8)
        Image.fromarray(out, "L" if grey else "RGB").save(dest)
        files[key] = dest
    return files, written_n


# --- the pass --------------------------------------------------------------------------------------------------------
def run(glb: Path | str, maps: dict[str, Path], head_yaw: float, out_dir: Path | str) -> dict[str, Any]:
    """Fold in the flagged tags of a finished model (the GLB changes in place, new maps are written to out_dir).
    -> {record, files (map key -> new file)}. Never raises; on a failure the model and maps are as they were."""
    glb, out_dir = Path(glb), Path(out_dir)
    keep = glb.read_bytes()
    try:
        return _run(glb, {k: Path(v) for k, v in maps.items() if k in MAP_KEYS and v is not None}, float(head_yaw), out_dir)
    except Exception as e:  # noqa: BLE001  (never fails the clean-up step)
        glb.write_bytes(keep)
        return {"record": {"ran": False, "reason": "error", "error": str(e)[:300]}, "files": {}}


def _run(glb: Path, maps: dict[str, Path], head_yaw: float, out_dir: Path) -> dict[str, Any]:
    from . import facemarks, imaging  # noqa: PLC0415

    record: dict[str, Any] = {"ran": False, "passes": 0, "triangles": 0, "points_moved": 0, "texels": 0}
    if maps.get("base_color") is None:
        return {"record": {**record, "reason": "no_base_color"}, "files": {}}
    cur = dict(maps)
    files: dict[str, Path] = {}
    folded_parts: dict[int, np.ndarray] = {}
    tok = facemarks.use_local()
    try:
        for n in range(MAX_PASSES + 1):
            doc = glbparts.read(glb)
            ps = glbparts.parts(doc)
            if not ps:
                return {"record": {**record, "reason": "no_mesh"}, "files": files}
            body_mat = 0 if any(q["material"] == 0 for q in ps) else ps[0]["material"]  # the step's maps are the first material's
            whole = glbparts.model(doc, ps, {body_mat: face.read_rgb(cur["base_color"])} if body_mat is not None else None)
            mesh, _shift, _k = _scaled(whole["mesh"])
            seen = look(mesh, whole["picture"], head_yaw)
            if seen is None:
                return {"record": {**record, "reason": record.get("reason") or "no_face"}, "files": files}
            if n == 0:
                record["value_before"] = seen["value"]
            record["value_after"] = seen["value"]
            if n == MAX_PASSES:
                break
            F = mesh["faces"]
            tri_part = whole["tri_part"]
            ras_tri = seen["view"]["raster"]["tri"]
            flagged = np.zeros(len(F), dtype=bool)
            if seen["value"] > eyehair.LIMIT:
                if seen["mask"].sum() > MAX_PIECE_SHARE * seen["gap"] ** 2:
                    record["reason"] = "piece_too_large"
                    break
                t = np.unique(ras_tri[seen["mask"] & (ras_tri >= 0)])
                flagged[t] = True
            elif n == 0 and seen["flap"].any():
                if seen["flap"].sum() > MAX_PIECE_SHARE * seen["gap"] ** 2:
                    record["reason"] = "piece_too_large"
                    break
                flagged[np.unique(ras_tri[seen["flap"] & (ras_tri >= 0)])] = True
                record["flap"] = True
            wid = weld(mesh["verts"])
            nb = neighbours(F, wid)
            stand_tri = seen["stand"][F].mean(axis=1)
            centres = seen["pts"][F].mean(axis=1)
            reach = np.min(np.stack([np.hypot(centres[:, 0] - e[0], centres[:, 1] - e[1]) for e in seen["eyes"]]), axis=0)
            allowed = ~eye_open(centres, seen["eyes"], seen["gap"]) & (reach < eyehair.REACH * seen["gap"])
            done = np.zeros(len(F), dtype=bool)
            for pi, m in folded_parts.items():
                done[whole["tri_offset"][pi]: whole["tri_offset"][pi] + len(m)] = m
            seeds = flagged.copy()
            if done.any():
                seeds |= ring(done, nb, NEXT_RING) & ~done & (stand_tri >= GROW_M)
            seeds &= allowed
            if not seeds.any():
                break
            part_i = int(np.bincount(tri_part[seeds]).argmax())
            allowed &= tri_part == part_i
            piece = piece_of(seeds, stand_tri, allowed, nb)
            if not piece.any():
                break
            part = ps[part_i]
            if part["material"] != body_mat:
                record["reason"] = "piece_on_another_material"
                break
            t0 = whole["tri_offset"][part_i]
            v0 = whole["vert_offset"][part_i]
            pf = part["faces"]
            ppiece = piece[t0: t0 + len(pf)]
            # fold, on the part's own stored vertices (the membrane is the same in any placement)
            pwid = weld(part["local"])
            new_local, moved = membrane(part["local"], pf, pwid, ppiece)
            pnb = neighbours(pf, pwid)
            region = ring(ppiece, pnb, 3)
            before = mesh_faults(part["local"], pf, pwid, region)
            after = mesh_faults(new_local, pf, pwid, region)
            if after["open_edges"] > before["open_edges"] or after["slivers"] > before["slivers"]:
                record["reason"] = "would_add_faults"
                record["faults_refused"] = after
                break
            changed = np.any(new_local != part["local"], axis=1)
            normals = None
            if part["normal"] is not None:
                old_n = glbparts._accessor(doc, part["normal"])[0].astype(np.float64)
                touched = np.zeros(len(new_local), dtype=bool)
                touched[np.unique(pf[np.any(changed[pf], axis=1)])] = True
                normals = old_n.copy()
                normals[touched] = face.smooth_normals(new_local, pf)[touched]
            # paint: the head view after the fold, filled from the skin round the piece
            after_mesh = {**mesh, "verts": mesh["verts"].copy()}
            m4 = part["matrix"]
            scene_new = new_local @ m4[:3, :3].T + m4[:3, 3]
            after_mesh["verts"][v0: v0 + len(new_local)] = (scene_new - _shift) * _k
            after_mesh["vnormals"] = face.smooth_normals(after_mesh["verts"], F)
            view2 = face.render_view(after_mesh, whole["picture"], seen["cam"])
            tri2 = view2["raster"]["tri"]
            piece_px = np.isin(tri2, np.nonzero(piece)[0])
            # surface the piece hid and the fold uncovers carries whatever the paint left behind the tag: painted too
            shown_before = np.zeros(len(F), dtype=bool)
            shown_before[np.unique(ras_tri[ras_tri >= 0])] = True
            uncovered_px = (tri2 >= 0) & ~piece_px & face.dilate_mask(piece_px, UNCOVER_PX)
            uncovered_px &= ~shown_before[np.maximum(tri2, 0)]
            uncovered = np.zeros(len(F), dtype=bool)
            uncovered[np.unique(tri2[uncovered_px])] = True
            uncovered &= allowed
            fill = skin_fill(view2["image"], view2["mask"], piece_px | uncovered_px, seen["info"], seen["hair_lab"], seen["eyes"], seen["gap"])
            part_mesh = {"verts": after_mesh["verts"][v0: v0 + len(new_local)], "faces": pf, "uv": part["uv"]}
            same = [i for i, q in enumerate(ps) if q["material"] == body_mat]
            mat_mesh = {"verts": np.vstack([ps[i]["verts"] for i in same]), "uv": np.vstack([ps[i]["uv"] for i in same]),
                        "faces": np.vstack([ps[i]["faces"] + sum(len(ps[j]["verts"]) for j in same[:k]) for k, i in enumerate(same)])}
            out_dir.mkdir(parents=True, exist_ok=True)
            paint = ppiece | uncovered[t0: t0 + len(pf)]
            new_files, painted = paint_maps(cur, part_mesh, mat_mesh, paint, seen["cam"], fill, out_dir, f"pass{n + 1}")
            glbparts.set_part(doc, part, new_local, normals)
            glbparts.write(doc, glb)
            if new_files:
                kw = {k: v for k, v in new_files.items() if k in ("base_color", "metallic", "roughness", "normal")}
                if "ao" in new_files:
                    kw["occlusion"] = new_files["ao"]
                imaging.glb_replace_images(glb, **kw, material=body_mat or 0)
            cur.update(new_files)
            files.update(new_files)
            folded_parts[part_i] = folded_parts.get(part_i, np.zeros(len(pf), dtype=bool)) | ppiece
            record["uncovered_triangles"] = record.get("uncovered_triangles", 0) + int(paint.sum() - ppiece.sum())
            record.update(ran=True, passes=n + 1, triangles=record["triangles"] + int(ppiece.sum()),
                          points_moved=record["points_moved"] + moved, texels=record["texels"] + painted)
            record.setdefault("faults_before", before)
            record["faults_after"] = after
            record["part"] = part_i
    finally:
        facemarks.done_local(tok)
    return {"record": record, "files": files}

