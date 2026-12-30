"""Standalone own-hair route for characters whose hair covers the face or hangs past the head.

UNTESTED ON A CARD: wired into stages/prep.py behind clean-up option own_hair_piece (default False), not yet run on a graphics card.

When hair crosses the face or falls below the head, the bald route paints a clean face without obstructions while the
character's own hair is split off the haired build, placed on the bald build, refined in colour and shape, and mounted
as its own alpha-cutout piece:

    split_hair                H1: split hair off the haired build by builder colour, welded across UV seams
    fit_to_bald / place_hair  H3: rigid + scale fit (body then face) onto the bald build, pushing inside hair to 5 mm
    build_opacity_map         H6: two-ring edge + texel-level alpha cutout, cleared where head pictures see face
    colour_hair_from_paint    H7: hair colour from the haired build's finished paint, non-hair fills, 4-texel bleed
    extract_opaque_hair_mesh      drop clear triangles and loose specks, fix stretched UVs, close small holes
    build_scalp_lining        H4 + H5: eye-frame scalp map (neck stays skin) + 20%-darker hair-print lining
    compute_hair_flow         H8: 3D surface flow from root geodesic distance and painted strand orientation
    comb_hair                 H8: mean colour and strand grain along flow lines
    smooth_hair_shape         H10: Taubin shape smoothing with open edges sliding along the boundary + 5 mm push-out
    unify_hair_colour         H10: pull chroma three quarters toward median and clamp highlights above the 90th pct
    rebuild_closed_hair_skin  H11: 3 mm cell skin joined with head, 2-cell closing, hollow fill, smoothed, nearest-hair colour
    blend_cap_and_tail_skin   H12: closed skin behind ears/off head (tail) + tidied H10 hair for cap, front, and face locks
    smooth_carried_flow       H13: carry old-hair flow onto skin texels and smooth 40 rounds as per-triangle tensors
    recomb_tail_skin          H13: re-comb tail skin texture along carried flow with fine strand and clump grain

Coordinates are glTF (Y up, character faces +Z), images are float RGB in 0..1, and lengths in metres assume a
FIGURE_HEIGHT_M (1.7 m) standing figure. Heavy calls are pure CPU (NumPy/SciPy/OpenCV) for asyncio.to_thread.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from . import colourmatch, face, hair as hair_mod, headframe, imaging, srcproject as sp
from .headframe import HeadFrame

FIGURE_HEIGHT_M = 1.7
WELD_TOL_FRAC = 1e-5

# H3 placement and clearance
MIN_PUSH_M = 0.005
PUSH_SEARCH_M = 0.05

# H4 + H5 scalp map and hair-print lining
SCALP_AZIMUTH_DEG = (0.0, 40.0, 75.0, 100.0, 140.0, 180.0)
SCALP_HEIGHT_IOD = (1.05, 1.05, 0.35, 0.15, -0.90, -1.10)
LINING_DARKEN = 0.8
LINING_LIFT_M = 0.002

# H6 + H7 edge opacity, paint transfer, and mesh cleanup
RIM_RINGS = 2
ISLAND_BLEED_PX = 4
MIN_COMPONENT_TRIS = 150
HOLE_MAX_PERIMETER_M = 0.30
STRETCHED_UV_RATIO = 2.5e-5
NOT_HAIR_MAX_L = 55.0
OLIVE_MIN_L = 38.0
OLIVE_DELTA_B = 12.0
BELOW_CROWN_L_MARGIN = 6.0
SWEEP_MAX_L = 50.0

# H8 flow and combing
FLOW_NEIGHBOURS = 12
FLOW_SMOOTH_ITERS = 8
COMB_STEPS = 20
COMB_STEP_M = 0.0015
COMB_MAX_GAP_M = 0.003
GRAIN_STRENGTH = 0.10
GRAIN_CLIP = 2.5
FLOW_SEED = 7

# H10 shape smoothing and one-hair-colour pull
TAUBIN_ROUNDS = 60
TAUBIN_LAMBDA = 0.63
TAUBIN_MU = -0.642
HEAD_SMOOTH_WEIGHT = 0.3
HEAD_SMOOTH_DIST_M = 0.012
AB_PULL = 0.75
HIGHLIGHT_PULL = 0.70

# H11 closed tail skin
SKIN_CELL_M = 0.003
SKIN_CLOSE_RADIUS_CELLS = 2.0
SKIN_HEAD_BAND_M = 0.03
SKIN_HEAD_DROP_M = 0.004
SKIN_HEAD_MAX_GAP_M = 0.012
SKIN_MIN_COMPONENT_TRIS = 400
SKIN_SMOOTH_PRE_ROUNDS = 15
SKIN_SMOOTH_POST_ROUNDS = 40
SKIN_PRE_MU = 1.0 / (0.1 - 1.0 / TAUBIN_LAMBDA)
SKIN_INSET_M = 0.003
SKIN_CLEARANCE_M = 0.004
SKIN_TEX_SIZE = 2048
SKIN_BALD_ATLAS_SIZE = 1024
DEFAULT_HAIR_BUDGET = 15500
_KDTREE_WORKERS_THRESHOLD = 4096

# H12 cap and tail blend
BLEND_OLD_AHEAD_IOD = -0.6
BLEND_OLD_HEAD_M = 0.020
BLEND_SCALP_HEAD_M = 0.038
BLEND_SKIN_AHEAD_IOD = -0.3
BLEND_SKIN_HEAD_M = 0.012
BLEND_MIN_FRONT_TRIS = 300

# H13 carried flow smoothing and tail re-comb
CARRIED_FLOW_NEIGHBOURS = 12
CARRIED_FLOW_ROUNDS = 40
RECOMB_STEPS = 20
RECOMB_STEP_M = 0.0015
RECOMB_MAX_GAP_M = 0.003
RECOMB_FINE_GRAIN = 0.06
RECOMB_CLUMP_GRAIN = 0.05
RECOMB_CLUMP_NEIGHBOURS = 8
RECOMB_SEED = 5


# --- data records ----------------------------------------------------------------------------------------------------


@dataclass
class HairSplit:
    mask: np.ndarray          # (m,) bool per triangle of the haired mesh
    hair_colour: np.ndarray   # (3,) median Lab colour of crown hair
    face_colour: np.ndarray   # (3,) median Lab colour of face skin
    body_colour: np.ndarray   # (3,) median Lab colour of upper-torso skin
    neighbours: np.ndarray    # (m, 3) edge-adjacent triangles (-1 where open)
    weld: np.ndarray          # (n,) welded vertex id per original vertex


@dataclass
class BaldFit:
    scale: float
    rotation: np.ndarray      # (3, 3)
    translation: np.ndarray   # (3,)
    bald_frame: HeadFrame
    real_b: float             # metres per bald-mesh unit
    body_gap_mm: float
    face_gap_mm: float

    def apply(self, points: np.ndarray) -> np.ndarray:
        return self.scale * (points @ self.rotation.T) + self.translation


@dataclass
class HeadViewObservation:
    camera: face.Camera
    image: np.ndarray                         # float RGB in 0..1, shape (H, W, 3)
    subject_mask: np.ndarray | None = None    # (H, W) bool; inferred from corners when None
    eyes: np.ndarray | None = None            # (2, 2) pixel coords in image
    mouth: np.ndarray | None = None           # (2,) pixel coords in image


@dataclass
class OpacityResult:
    opacity: np.ndarray       # (T, T) uint8
    label: np.ndarray         # (T, T) uint8: 0 outside, 1 interior hair, 2 two-ring rim
    piece_mask: np.ndarray    # (m,) bool: hair + two neighbour rings
    rim_mask: np.ndarray      # (m,) bool: boundary triangles in the cut zone
    pad_mask: np.ndarray      # (T, T) bool: 4-texel island bleed region
    pad_iy: np.ndarray        # (T, T) int: source row for pad_mask
    pad_ix: np.ndarray        # (T, T) int: source col for pad_mask
    hair_lab: np.ndarray      # (3,) median Lab colour of interior painted hair
    cleared_front_count: int


@dataclass
class ColourResult:
    texture: np.ndarray       # (T, T, 3) float RGB in 0..1
    filled_count: int
    swept_count: int


@dataclass
class LiningResult:
    bald_texture: np.ndarray          # (Tb, Tb, 3) float RGB in 0..1
    liner_mesh: dict[str, np.ndarray] # bald-scalp sub-mesh lifted by LINING_LIFT_M
    scalp_mask: np.ndarray            # bool over near-head bald texels
    lined_count: int
    lining_tris: int


@dataclass
class FlowResult:
    texel_indices: np.ndarray   # indices into atlas.idx for opaque hair texels
    points_m: np.ndarray        # (N, 3) surface positions in metres
    normals: np.ndarray         # (N, 3) unit normals
    directions: np.ndarray      # (N, 3) unit tangent flow directions
    certainty: np.ndarray       # (N,) flow tensor coherence in 0..1
    root_mask: np.ndarray       # (N,) bool: texels on the head roots
    reached_mask: np.ndarray    # (N,) bool: texels reached from roots by geodesic walk
    tree: cKDTree
    neighbours: np.ndarray      # (N, k) nearest-neighbour indices


@dataclass
class SkinResult:
    skin_mesh: dict[str, np.ndarray]
    texture: np.ndarray             # (RT, RT, 3) float RGB in 0..1
    hair_cells: int
    closed_added_cells: int
    dropped_components: int
    open_edges: int


@dataclass
class BlendResult:
    front_mesh: dict[str, np.ndarray]
    tail_mesh: dict[str, np.ndarray]
    kept_front_tris: int
    dropped_stub_count: int
    dropped_stub_tris: int
    kept_tail_tris: int


@dataclass
class CarriedFlowResult:
    points_m: np.ndarray            # (16 * nF, 3) skin texel positions in metres
    normals: np.ndarray             # (16 * nF, 3) triangle normals per texel
    directions: np.ndarray          # (16 * nF, 3) carried (and optionally smoothed) flow directions
    tri_directions: np.ndarray      # (nF, 3) per-triangle tangent flow directions
    raw_tri_directions: np.ndarray  # (nF, 3) per-triangle unsmoothed carried directions
    texel_coords: np.ndarray        # (16 * nF, 2) int64 (row, col) in the skin texture
    turn_deg: np.ndarray            # (nF,) smoothing direction change in degrees


@dataclass
class RecombResult:
    texture: np.ndarray             # (RT, RT, 3) float RGB in 0..1
    carried_flow: CarriedFlowResult
    combed_texels: int
    median_turn_deg: float
    p90_turn_deg: float


# --- geometry and frame helpers --------------------------------------------------------------------------------------


def real_scale(verts: np.ndarray) -> float:
    """Metres per mesh coordinate unit on a standing FIGURE_HEIGHT_M figure."""
    return FIGURE_HEIGHT_M / max(float(np.ptp(verts[:, 1])), 1e-9)


def weld_vertices(verts: np.ndarray, tol_frac: float = WELD_TOL_FRAC) -> np.ndarray:
    """Assign one integer id to vertices sharing the same 3D position across UV seams."""
    height = max(float(np.ptp(verts[:, 1])), 1e-9)
    step = tol_frac * height
    keys = np.round(verts / step).astype(np.int64)
    _, wid = np.unique(keys, axis=0, return_inverse=True)
    return wid.reshape(-1)


def _tree_workers(n_queries: int) -> int:
    """Use multi-threaded cKDTree queries only above the thread-pool dispatch threshold."""
    return -1 if n_queries >= _KDTREE_WORKERS_THRESHOLD else 1


def _unique_sorted_edge_keys(edges: np.ndarray, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Unique sorted edge rows (n, 2) via 1D int64 keys -> (unique_edges, counts)."""
    if len(edges) == 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)
    keys = edges[:, 0].astype(np.int64) * stride + edges[:, 1].astype(np.int64)
    ukeys, counts = np.unique(keys, return_counts=True)
    return np.stack([ukeys // stride, ukeys % stride], axis=1).astype(np.int64), counts


def triangle_neighbours(faces: np.ndarray, weld: np.ndarray) -> np.ndarray:
    """For each triangle, up to three edge-adjacent triangle indices (-1 where open)."""
    m = len(faces)
    nb = np.full((m, 3), -1, dtype=np.int64)
    if m == 0:
        return nb
    wf = weld[faces]
    edges = np.sort(np.concatenate([wf[:, [0, 1]], wf[:, [1, 2]], wf[:, [2, 0]]]), axis=1)
    stride = int(wf.max()) + 1
    keys = edges[:, 0].astype(np.int64) * stride + edges[:, 1]
    order = np.argsort(keys, kind="stable")
    ks = keys[order]
    tri = np.tile(np.arange(m, dtype=np.int64), 3)[order]
    same = ks[1:] == ks[:-1]
    a, b = tri[:-1][same], tri[1:][same]
    valid = a != b
    a, b = a[valid], b[valid]
    if len(a) == 0:
        return nb
    # Deduplicate same-edge triangle pairs (if non-manifold >2 faces share an edge, take up to 3 per triangle).
    src = np.concatenate([a, b])
    dst = np.concatenate([b, a])
    order_sd = np.argsort(src, kind="stable")
    src = src[order_sd]
    dst = dst[order_sd]
    starts = np.flatnonzero(np.r_[True, src[1:] != src[:-1]])
    idx_in_grp = np.arange(len(src), dtype=np.int64) - np.repeat(starts, np.diff(np.r_[starts, len(src)]))
    keep = idx_in_grp < 3
    nb[src[keep], idx_in_grp[keep]] = dst[keep]
    return nb


def boundary_loops(faces: np.ndarray, weld: np.ndarray) -> list[list[int]]:
    """Open edges of a triangle subset chained into closed vertex loops (welded ids for joining)."""
    if len(faces) == 0:
        return []
    wf = weld[faces]
    count: dict[tuple[int, int], int] = {}
    for a, b in ((0, 1), (1, 2), (2, 0)):
        for i in range(len(faces)):
            u, v = int(wf[i, a]), int(wf[i, b])
            key = (u, v) if u < v else (v, u)
            count[key] = count.get(key, 0) + 1
    nxt: dict[int, list[tuple[int, int]]] = {}
    for a, b in ((0, 1), (1, 2), (2, 0)):
        for i in range(len(faces)):
            u, v = int(wf[i, a]), int(wf[i, b])
            key = (u, v) if u < v else (v, u)
            if count[key] == 1:
                nxt.setdefault(v, []).append((u, int(faces[i, b])))
    out: list[list[int]] = []
    used: set[int] = set()
    for start in list(nxt):
        if start in used:
            continue
        loop: list[int] = []
        cur = start
        while cur in nxt and cur not in used and nxt[cur]:
            used.add(cur)
            to, orig_v = nxt[cur][0]
            loop.append(orig_v)
            cur = to
        if cur == start and len(loop) >= 3:
            out.append(loop)
    return out


def face_forward(frame: HeadFrame) -> np.ndarray:
    """Unit horizontal forward vector of the face from HeadFrame.yaw_deg."""
    a = math.radians(frame.yaw_deg)
    return np.array([math.sin(a), 0.0, math.cos(a)], dtype=np.float64)


def frame_eye_midpoint(frame: HeadFrame) -> np.ndarray:
    """3D midpoint between the eyes reconstructed from HeadFrame."""
    fwd = face_forward(frame)
    return np.array([
        frame.centre[0] + fwd[0] * headframe.BACK * frame.spacing,
        frame.eye_y,
        frame.centre[1] + fwd[2] * headframe.BACK * frame.spacing,
    ], dtype=np.float64)


def transform_frame(frame: HeadFrame, scale: float, rotation: np.ndarray, translation: np.ndarray) -> HeadFrame:
    """Map a HeadFrame through a similarity transform X' = scale * X @ rotation.T + translation."""
    def _xform(p: np.ndarray) -> np.ndarray:
        return scale * (p @ rotation.T) + translation

    cen3 = _xform(np.array([frame.centre[0], frame.eye_y, frame.centre[1]], dtype=np.float64))
    eye3 = _xform(frame_eye_midpoint(frame))
    fwd = rotation @ face_forward(frame)
    yaw_deg = math.degrees(math.atan2(float(fwd[0]), float(fwd[2])))
    return HeadFrame(
        centre=cen3[[0, 2]],
        eye_y=float(eye3[1]),
        spacing=float(scale * frame.spacing),
        yaw_deg=float(yaw_deg),
    )


def _connected_components(nb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Connected component id per triangle and component sizes."""
    n = len(nb)
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    rows = np.repeat(np.arange(n, dtype=np.int64), nb.shape[1])
    cols = nb.reshape(-1)
    valid = cols >= 0
    adj = sparse.csr_matrix(
        (np.ones(int(valid.sum()), dtype=np.int8), (rows[valid], cols[valid])),
        shape=(n, n),
    )
    _, comp = connected_components(adj, directed=False, return_labels=True)
    comp = comp.astype(np.int64)
    sizes = np.bincount(comp).astype(np.int64)
    return comp, sizes


def _subject_mask_from_corners(img: np.ndarray) -> np.ndarray:
    """Subject foreground mask against a plain background estimated from image corners."""
    import cv2  # noqa: PLC0415

    corners = np.concatenate([
        img[:12, :12].reshape(-1, 3),
        img[:12, -12:].reshape(-1, 3),
        img[-12:, :12].reshape(-1, 3),
        img[-12:, -12:].reshape(-1, 3),
    ])
    bg = np.median(corners, axis=0)
    m = (np.abs(img - bg).max(axis=2) > 0.06).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    if n_labels < 2:
        return m > 0
    biggest = float(stats[1:, 4].max())
    keep = [i for i in range(1, n_labels) if stats[i, 4] > 0.03 * biggest]
    return np.isin(labels, keep)


# --- H1: split hair off the haired build -----------------------------------------------------------------------------


def split_hair(
    mesh: dict[str, np.ndarray],
    built_tex: np.ndarray,
    frame: HeadFrame,
    *,
    max_growth_rounds: int = 400,
    painted_tex: np.ndarray | None = None,
) -> HairSplit:
    """Split hair triangles off a haired build by builder colour per triangle, grown from the head after welding.

    On the head (from headframe.head_region), a triangle is seeded as hair when its builder Lab colour is nearer the
    crown's median hair colour than the face's median skin colour (and not near-black), or when finished paint confirms
    dark scalp hair under builder glare. Below the head, hair candidates near the hair colour and nearer hair than torso
    skin are grown triangle-to-triangle from the head seed across welded UV seams, followed by majority-voting rounds.
    """
    if frame is None:
        raise ValueError("a HeadFrame is required to locate the crown, face and torso")
    verts, faces = mesh["verts"], mesh["faces"]
    weld = weld_vertices(verts)
    nb = triangle_neighbours(faces, weld)
    if len(faces) == 0:
        zero = np.zeros(3, dtype=np.float64)
        return HairSplit(np.zeros(0, dtype=bool), zero, zero, zero, nb, weld)

    cen = verts[faces].mean(axis=1)
    lab = hair_mod.triangle_colours(mesh, built_tex)
    hc, eye_y, iod = frame.centre, frame.eye_y, frame.spacing
    fd = face_forward(frame)
    on_head = headframe.head_region(frame, cen) > 0.3

    r = np.hypot(cen[:, 0] - hc[0], cen[:, 2] - hc[1])
    ahead = (cen[:, 0] - hc[0]) * fd[0] + (cen[:, 2] - hc[1]) * fd[2]
    side = np.abs((cen[:, 0] - hc[0]) * fd[2] - (cen[:, 2] - hc[1]) * fd[0])

    crown = (cen[:, 1] > eye_y + 0.9 * iod) & (r < 2.4 * iod)
    cheeks = (ahead > 1.0 * iod) & (side < 1.2 * iod) & (cen[:, 1] < eye_y - 0.35 * iod) & (cen[:, 1] > eye_y - 1.5 * iod)
    chest = (ahead > 0.5 * iod) & (side < 1.5 * iod) & (cen[:, 1] < eye_y - 3.2 * iod) & (cen[:, 1] > eye_y - 4.6 * iod)

    if not crown.any() or not cheeks.any():
        zero = np.zeros(3, dtype=np.float64)
        return HairSplit(np.zeros(len(faces), dtype=bool), zero, zero, zero, nb, weld)

    hair_c = np.median(lab[crown], axis=0)
    face_c = np.median(lab[cheeks], axis=0)
    body_c = np.median(lab[chest], axis=0) if chest.any() else face_c

    dh = np.linalg.norm(lab - hair_c, axis=1)
    dark = lab[:, 0] < 22.0
    hair = on_head & (dh < np.linalg.norm(lab - face_c, axis=1)) & ~dark
    if painted_tex is not None:
        lab_p = hair_mod.triangle_colours(mesh, painted_tex)
        hair_p = np.median(lab_p[crown], axis=0)
        face_p = np.median(lab_p[cheeks], axis=0)
        scalp_cap = on_head & ((ahead < 0.8 * iod) | (cen[:, 1] > eye_y + 0.3 * iod))
        paint_hair = (
            scalp_cap
            & (lab_p[:, 0] < 40.0)
            & (np.linalg.norm(lab_p - hair_p, axis=1) < np.linalg.norm(lab_p - face_p, axis=1))
        )
        hair |= paint_hair

    where = ((r < 3.0 * iod) & (cen[:, 1] > eye_y - 3.5 * iod)) | ((ahead < 0.8 * iod) & (side < 5.0 * iod))
    cand = (
        ~on_head
        & where
        & (cen[:, 1] > eye_y - 9.0 * iod)
        & (dh < np.linalg.norm(lab - body_c, axis=1))
        & (dh < 18.0)
        & ~dark
    )

    for _ in range(max_growth_rounds):
        touch = (hair[np.maximum(nb, 0)] & (nb >= 0)).any(axis=1)
        new = cand & ~hair & touch
        if not new.any():
            break
        hair |= new

    n_nb = (nb >= 0).sum(axis=1)
    for _ in range(2):
        votes = (hair[np.maximum(nb, 0)] & (nb >= 0)).sum(axis=1)
        hair = np.where(n_nb >= 2, votes * 2 > n_nb, hair) | (hair & (votes * 2 == n_nb))

    return HairSplit(
        mask=hair,
        hair_colour=hair_c,
        face_colour=face_c,
        body_colour=body_c,
        neighbours=nb,
        weld=weld,
    )


# --- H3: place split hair onto the bald build ------------------------------------------------------------------------


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity fit (scale, rotation, translation) mapping src onto dst in least squares."""
    ma, mb = src.mean(axis=0), dst.mean(axis=0)
    a0, b0 = src - ma, dst - mb
    cov = a0.T @ b0 / max(len(src), 1)
    u, s_vals, vt = np.linalg.svd(cov)
    d = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(vt.T @ u.T)))])
    rot = vt.T @ d @ u.T
    denom = float((a0 ** 2).sum(axis=1).mean())
    scale = float((s_vals * np.diag(d)).sum() / max(denom, 1e-12))
    trans = mb - scale * (rot @ ma)
    return scale, rot, trans


def icp_fit(
    src: np.ndarray,
    dst: np.ndarray,
    tree: cKDTree,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
    *,
    iters: int = 40,
    keep: float = 0.8,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Trimmed nearest-point ICP refinement returning (scale, rotation, translation, median_dist)."""
    if len(src) < 3:
        return scale, rotation, translation, 0.0
    for _ in range(iters):
        d, j = tree.query(scale * (src @ rotation.T) + translation)
        ok = d <= np.quantile(d, keep)
        if int(ok.sum()) < 3:
            break
        scale, rotation, translation = umeyama(src[ok], dst[j[ok]])
    d, _ = tree.query(scale * (src @ rotation.T) + translation)
    return scale, rotation, translation, float(np.median(d))


def fit_to_bald(
    haired_mesh: dict[str, np.ndarray],
    hair_mask: np.ndarray,
    bald_mesh: dict[str, np.ndarray],
    frame: HeadFrame,
) -> BaldFit:
    """Align the haired build onto the bald build by body-to-body then face-to-face nearest-point ICP."""
    verts, faces = haired_mesh["verts"], haired_mesh["faces"]
    bv = bald_mesh["verts"]
    real_h = real_scale(verts)
    btree = cKDTree(bv)

    rest_idx = np.unique(faces[~hair_mask]) if (~hair_mask).any() else np.arange(len(verts))
    pts = verts[rest_idx]
    hc, eye_y, iod = frame.centre, frame.eye_y, frame.spacing
    fd = face_forward(frame)

    body = pts[pts[:, 1] < eye_y - 3.5 * iod]
    if len(body) < 3:
        body = pts

    s0 = float(np.ptp(bv[:, 1]) / max(float(np.ptp(verts[:, 1])), 1e-9))
    t0 = np.array([
        np.median(bv[:, 0]) - s0 * np.median(body[:, 0]),
        bv[:, 1].min() - s0 * verts[:, 1].min(),
        np.median(bv[:, 2]) - s0 * np.median(body[:, 2]),
    ], dtype=np.float64)

    stride = max(1, len(body) // 20000)
    s, r_mat, t_vec, d_body = icp_fit(body[::stride], bv, btree, s0, np.eye(3), t0, iters=40, keep=0.8)

    ahead = (pts[:, 0] - hc[0]) * fd[0] + (pts[:, 2] - hc[1]) * fd[2]
    r_h = np.hypot(pts[:, 0] - hc[0], pts[:, 2] - hc[1])
    face_pts = pts[
        (ahead > 0.4 * iod)
        & (r_h < 2.4 * iod)
        & (pts[:, 1] > eye_y - 1.9 * iod)
        & (pts[:, 1] < eye_y + 1.2 * iod)
    ]
    d_face = d_body
    if len(face_pts) >= 3:
        s, r_mat, t_vec, d_face = icp_fit(face_pts, bv, btree, s, r_mat, t_vec, iters=60, keep=0.7)

    bald_frame = transform_frame(frame, s, r_mat, t_vec)
    real_b = real_h / max(s, 1e-9)
    return BaldFit(
        scale=float(s),
        rotation=r_mat,
        translation=t_vec,
        bald_frame=bald_frame,
        real_b=float(real_b),
        body_gap_mm=float(d_body * real_h * 1000.0),
        face_gap_mm=float(d_face * real_h * 1000.0),
    )


def push_outside_head(
    verts: np.ndarray,
    bald_mesh: dict[str, np.ndarray],
    real_b: float,
    *,
    min_clearance_m: float = MIN_PUSH_M,
    search_m: float = PUSH_SEARCH_M,
    bald_tree: cKDTree | None = None,
    vertex_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Push any placed hair vertex closer than min_clearance_m (5 mm) or inside the bald head outward."""
    out = verts.copy()
    if len(out) == 0:
        return out, 0
    bv, bn = bald_mesh["verts"], bald_mesh["vnormals"]
    tree = bald_tree if bald_tree is not None else cKDTree(bv)
    idx = np.arange(len(out)) if vertex_indices is None else np.asarray(vertex_indices, dtype=np.int64)
    if len(idx) == 0:
        return out, 0
    d, j = tree.query(out[idx])
    depth = ((out[idx] - bv[j]) * bn[j]).sum(axis=1)
    min_u = min_clearance_m / real_b
    search_u = search_m / real_b
    inside = (d < search_u) & (depth < min_u)
    if inside.any():
        out[idx[inside]] += bn[j[inside]] * (min_u - depth[inside])[:, None]
    return out, int(inside.sum())


def place_hair(
    haired_mesh: dict[str, np.ndarray],
    hair_faces: np.ndarray,
    fit: BaldFit,
    bald_mesh: dict[str, np.ndarray],
    *,
    min_clearance_m: float = MIN_PUSH_M,
) -> tuple[dict[str, np.ndarray], int]:
    """Transform the haired mesh into bald space and push hair vertices outside the bald head to 5 mm."""
    hv = fit.apply(haired_mesh["verts"])
    used = np.unique(hair_faces)
    hv, pushed = push_outside_head(hv, bald_mesh, fit.real_b, min_clearance_m=min_clearance_m, vertex_indices=used)
    hn = haired_mesh["vnormals"] @ fit.rotation.T
    piece = {
        "verts": hv,
        "uv": haired_mesh["uv"].copy(),
        "vnormals": hn,
        "faces": np.asarray(hair_faces, dtype=np.int64).copy(),
    }
    return piece, pushed


# --- H6: two-ring edge + texel-level alpha cutout --------------------------------------------------------------------


def build_opacity_map(
    mesh: dict[str, np.ndarray],
    built_tex: np.ndarray,
    painted_tex: np.ndarray,
    split: HairSplit,
    frame: HeadFrame,
    head_views: Sequence[HeadViewObservation] = (),
    *,
    bleed_px: int = ISLAND_BLEED_PX,
    atlas: sp.Atlas | None = None,
) -> OpacityResult:
    """Build the texel-level opacity map over hair + two neighbour rings, cleared where head views see face."""
    import cv2  # noqa: PLC0415

    faces = mesh["faces"]
    verts = mesh["verts"]
    hair_mask = split.mask
    nb = split.neighbours
    piece = hair_mask.copy()
    for _ in range(RIM_RINGS):
        piece |= (piece[np.maximum(nb, 0)] & (nb >= 0)).any(axis=1)

    hc, iod = frame.centre, frame.spacing
    fd = face_forward(frame)
    tri_cen = verts[faces].mean(axis=1)
    tri_ahead = (tri_cen[:, 0] - hc[0]) * fd[0] + (tri_cen[:, 2] - hc[1]) * fd[2]
    front_tri = (tri_ahead > 0.25 * iod) & (tri_cen[:, 1] < frame.eye_y + 0.6 * iod)
    inner_rim = hair_mask & ((~hair_mask)[np.maximum(nb, 0)] & (nb >= 0)).any(axis=1) & front_tri
    rim = (piece & ~hair_mask) | inner_rim

    t_size = painted_tex.shape[0]
    uvp = face.uv_pixels(mesh["uv"], t_size)

    def _tri_px(sel: np.ndarray) -> list[np.ndarray]:
        return [np.round(uvp[f]).astype(np.int32) for f in faces[sel]]

    label = np.zeros((t_size, t_size), dtype=np.uint8)
    interior_polys = _tri_px(hair_mask & ~rim)
    rim_polys = _tri_px(rim)
    if interior_polys:
        cv2.fillPoly(label, interior_polys, 1)
    if rim_polys:
        cv2.fillPoly(label, rim_polys, 2)

    at = atlas if atlas is not None else sp.Atlas(mesh, t_size)
    lbl = label.reshape(-1)[at.idx]
    on_head = headframe.head_region(frame, at.pos) > 0.3
    skin_mask = (lbl == 0) & on_head
    a_t = (at.pos[:, 0] - hc[0]) * fd[0] + (at.pos[:, 2] - hc[1]) * fd[2]
    skin_paint_mask = (lbl == 0) & on_head & (a_t > 0.4 * iod)

    # Convert only the texel subsets actually read by rim classification and hair/skin Lab comparisons.
    lb = np.zeros((len(at.idx), 3), dtype=np.float64)
    lb_need = skin_mask | (lbl == 2)
    if lb_need.any():
        lb[lb_need] = face.to_lab(np.clip(built_tex.reshape(-1, 3)[at.idx[lb_need]], 0.0, 1.0).reshape(1, -1, 3))[0]
    lt = np.zeros((len(at.idx), 3), dtype=np.float64)
    lt_need = (lbl > 0) | skin_paint_mask
    if lt_need.any():
        lt[lt_need] = face.to_lab(np.clip(painted_tex.reshape(-1, 3)[at.idx[lt_need]], 0.0, 1.0).reshape(1, -1, 3))[0]

    skin_b = np.median(lb[skin_mask], axis=0) if skin_mask.any() else split.face_colour
    hair_b = np.asarray(split.hair_colour, dtype=np.float64)

    interior_sel = lbl == 1
    front_crown_sel = interior_sel & (at.pos[:, 1] > frame.eye_y + 0.3 * iod) & (a_t > -0.2 * iod)
    crown_sel = interior_sel & (at.pos[:, 1] > frame.eye_y + 0.4 * iod)
    if int(front_crown_sel.sum()) >= 200 and int(front_crown_sel.sum()) >= int(0.01 * max(int(interior_sel.sum()), 1)):
        hair_now = np.median(lt[front_crown_sel], axis=0)
    elif int(crown_sel.sum()) >= 200 and int(crown_sel.sum()) >= int(0.02 * max(int(interior_sel.sum()), 1)):
        hair_now = np.median(lt[crown_sel], axis=0)
    elif interior_sel.any():
        hair_now = np.median(lt[interior_sel], axis=0)
    elif (lbl > 0).any():
        hair_now = np.median(lt[lbl > 0], axis=0)
    else:
        hair_now = hair_b.copy()

    alpha = (lbl == 1).astype(np.float64)
    rim_t = lbl == 2
    if rim_t.any():
        d_hair = np.linalg.norm(lb[rim_t] - hair_b, axis=1)
        d_skin = np.linalg.norm(lb[rim_t] - skin_b, axis=1)
        alpha[rim_t] = (d_hair < d_skin).astype(np.float64)

    front_face = (lbl > 0) & (a_t > 0.25 * iod) & on_head & (at.pos[:, 1] < frame.eye_y + 0.6 * iod)
    skin_paint_mask = (lbl == 0) & on_head & (a_t > 0.4 * iod)
    if skin_paint_mask.any() and front_face.any():
        face_p = np.median(lt[skin_paint_mask], axis=0)
        if np.linalg.norm(face_p - hair_now) > 15.0 and face_p[0] > hair_now[0] + 15.0:
            ff_idx = np.nonzero(front_face)[0]
            d_hp = np.linalg.norm(lt[ff_idx] - hair_now, axis=1)
            d_sp = np.linalg.norm(lt[ff_idx] - face_p, axis=1)
            paint_skin = (lt[ff_idx, 0] > 42.0) & (d_sp < d_hp)
            alpha[ff_idx[paint_skin]] = 0.0

    front = np.nonzero((lbl > 0) & (a_t > 0.3 * iod) & on_head)[0]
    seen = np.zeros(len(front), dtype=np.float64)
    skin_votes = np.zeros(len(front), dtype=np.float64)

    if len(front) > 0 and head_views:
        pos_f, nrm_f = at.pos[front], at.nrm[front]
        for obs in head_views:
            cam = obs.camera
            n_pic = cam.size
            pic = np.asarray(obs.image, dtype=np.float64)
            if pic.shape[:2] != (n_pic, n_pic):
                raise ValueError(f"head view image shape {pic.shape[:2]} does not match camera size {n_pic}")
            raw_subj = obs.subject_mask if obs.subject_mask is not None else _subject_mask_from_corners(pic)
            subj = face.erode(raw_subj, 3)
            pl = face.to_lab(np.clip(pic, 0.0, 1.0))
            hair_p = subj & ((pl[..., 0] < 42.0) | (np.linalg.norm(pl - hair_now, axis=2) < 20.0))
            if obs.eyes is not None and obs.mouth is not None:
                feat = np.zeros((n_pic, n_pic), dtype=np.uint8)
                dd = max(float(np.linalg.norm(obs.eyes[0] - obs.eyes[1])), 30.0)
                for e in obs.eyes:
                    cv2.ellipse(
                        feat,
                        (int(e[0]), int(e[1] - 0.10 * dd)),
                        (int(0.40 * dd), int(0.30 * dd)),
                        0, 0, 360, 1, -1,
                    )
                cv2.ellipse(
                    feat,
                    (int(obs.mouth[0]), int(obs.mouth[1])),
                    (int(0.42 * dd), int(0.22 * dd)),
                    0, 0, 360, 1, -1,
                )
                hair_p &= feat == 0

            ras = sp.Raster(mesh, cam)
            p, depth = cam.project(pos_f)
            xi = np.clip(p[:, 0].astype(int), 0, n_pic - 1)
            yi = np.clip(p[:, 1].astype(int), 0, n_pic - 1)
            cosv = cam.cos_to_camera(nrm_f, pos_f)
            tol = 2.5 * (cam.scale / n_pic) / np.maximum(np.abs(cosv), 0.15)
            vis = (
                (p[:, 0] >= 0) & (p[:, 0] < n_pic)
                & (p[:, 1] >= 0) & (p[:, 1] < n_pic)
                & (depth <= ras.z[yi, xi] + tol)
                & (cosv > 0.3)
                & subj[yi, xi]
            )
            seen += vis
            skin_votes += vis & ~hair_p[yi, xi]

    clear = (seen >= 1) & (skin_votes > 0.6 * seen)
    alpha[front[clear]] = 0.0

    opacity = np.zeros(t_size * t_size, dtype=np.uint8)
    opacity[at.idx] = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
    opacity = opacity.reshape(t_size, t_size)
    opacity = np.where(label == 2, cv2.medianBlur(opacity, 5), opacity)

    # Smooth jagged cutout steps and pinholes on the front cheek/face boundary without eroding cap seams.
    if front_face.any():
        ff_2d = np.zeros(t_size * t_size, dtype=bool)
        ff_2d[at.idx[front_face]] = True
        ff_2d = ff_2d.reshape(t_size, t_size)
        k_sz = max(3, (t_size // 192) | 1)
        k_smooth = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        ff_bin = ((opacity > 127) & (label > 0)).astype(np.uint8) * 255
        ff_clean = cv2.morphologyEx(ff_bin, cv2.MORPH_OPEN, k_smooth)
        ff_clean = cv2.morphologyEx(ff_clean, cv2.MORPH_CLOSE, k_smooth)
        ff_clean = cv2.GaussianBlur(ff_clean, (5, 5), 0.9)
        opacity = np.where(ff_2d, ff_clean, opacity)

    if (label > 0).any():
        dist_o, (iy, ix) = ndimage.distance_transform_edt(label == 0, return_indices=True)
        pad = (label == 0) & (dist_o <= bleed_px)
        opacity[pad] = opacity[iy[pad], ix[pad]]
    else:
        pad = np.zeros_like(label, dtype=bool)
        iy = np.zeros_like(label, dtype=np.int64)
        ix = np.zeros_like(label, dtype=np.int64)

    return OpacityResult(
        opacity=opacity,
        label=label,
        piece_mask=piece,
        rim_mask=rim,
        pad_mask=pad,
        pad_iy=iy,
        pad_ix=ix,
        hair_lab=hair_now,
        cleared_front_count=int(clear.sum()),
    )


# --- H7: hair colour from finished paint + island bleed --------------------------------------------------------------


def colour_hair_from_paint(
    painted_tex: np.ndarray,
    opacity_res: OpacityResult,
    atlas: sp.Atlas,
    frame: HeadFrame,
    *,
    bleed_px: int = ISLAND_BLEED_PX,
) -> ColourResult:
    """Take hair colour from the haired build's finished paint, fill non-hair patches, and bleed past islands."""
    hair_tex = np.clip(painted_tex, 0.0, 1.0).copy()
    t_size = hair_tex.shape[0]
    lbl_all = opacity_res.label.reshape(-1)[atlas.idx]
    sel = lbl_all > 0
    if not sel.any():
        return ColourResult(texture=hair_tex, filled_count=0, swept_count=0)

    sel_idx = atlas.idx[sel]
    sel_pos = atlas.pos[sel]
    lbl = lbl_all[sel]
    alpha = opacity_res.opacity.reshape(-1)[sel_idx] / 255.0
    hair_now = opacity_res.hair_lab

    lt2 = face.to_lab(hair_tex.reshape(-1, 3)[sel_idx].reshape(1, -1, 3))[0]
    chroma = np.hypot(lt2[:, 1], lt2[:, 2])
    c_hair = float(np.hypot(hair_now[1], hair_now[2]))

    opaque_hair = alpha > 0.5
    bare = opaque_hair & (lt2[:, 0] < 60.0) & (
        ((chroma < 0.35 * c_hair) & (lt2[:, 1] < 4.0))
        | ((lt2[:, 2] < hair_now[2] - 10.0) & (lt2[:, 1] < 3.0))
    )
    off = opaque_hair & ((lt2[:, 0] > NOT_HAIR_MAX_L) | ((lt2[:, 0] > OLIVE_MIN_L) & (lt2[:, 2] > hair_now[2] + OLIVE_DELTA_B)))

    p90_pool = (lbl == 1) & opaque_hair & ~bare & ~off
    if p90_pool.any():
        p90 = float(np.percentile(lt2[p90_pool, 0], 90))
        off |= opaque_hair & (lt2[:, 0] > p90 + BELOW_CROWN_L_MARGIN) & (sel_pos[:, 1] < frame.eye_y + 0.5 * frame.spacing)

    bad = bare | off
    good = np.nonzero((lbl == 1) & ~bad)[0]
    if len(good) == 0:
        good = np.nonzero(opaque_hair & ~bad)[0]

    filled = 0
    if len(good) > 0 and bad.any():
        sample_good = good[:: max(1, len(good) // 400000)]
        gtree = cKDTree(sel_pos[sample_good])
        q_bad = sel_pos[bad]
        _, j = gtree.query(q_bad, workers=_tree_workers(len(q_bad)))
        lt2[bad] = lt2[sample_good[j]]
        filled = int(bad.sum())

    rgb = np.clip(colourmatch.from_lab(lt2), 0.0, 1.0)
    hair_tex.reshape(-1, 3)[sel_idx] = rgb

    # Bleed colour across texture island borders (using the precomputed pad or recomputing if bleed_px differs).
    if bleed_px == ISLAND_BLEED_PX:
        pad, iy, ix = opacity_res.pad_mask, opacity_res.pad_iy, opacity_res.pad_ix
    else:
        dist_o, (iy, ix) = ndimage.distance_transform_edt(opacity_res.label == 0, return_indices=True)
        pad = (opacity_res.label == 0) & (dist_o <= bleed_px)
    hair_tex[pad] = hair_tex[iy[pad], ix[pad]]

    # Final 2D texture sweep on active opaque hair texels only (avoids full-texture to_lab).
    sweep_l = SWEEP_MAX_L if hair_now[0] < 40.0 else max(NOT_HAIR_MAX_L, float(hair_now[0]) + 10.0)
    opaq_2d = opacity_res.opacity > 127
    sweep = np.zeros((t_size, t_size), dtype=bool)
    if opaq_2d.any():
        lab_op = face.to_lab(hair_tex[opaq_2d].reshape(1, -1, 3))[0]
        bad_op = (lab_op[:, 0] > sweep_l) | ((lab_op[:, 0] > OLIVE_MIN_L) & (lab_op[:, 2] > hair_now[2] + OLIVE_DELTA_B))
        if bad_op.any():
            oy, ox = np.nonzero(opaq_2d)
            sweep[oy[bad_op], ox[bad_op]] = True
    valid_2d = opaq_2d & ~sweep
    swept = 0
    if sweep.any() and valid_2d.any():
        _, (iy2, ix2) = ndimage.distance_transform_edt(~valid_2d, return_indices=True)
        hair_tex[sweep] = hair_tex[iy2[sweep], ix2[sweep]]
        swept = int(sweep.sum())
        if t_size > 0:
            hair_tex[pad] = hair_tex[iy[pad], ix[pad]]

    return ColourResult(texture=hair_tex, filled_count=filled, swept_count=swept)


# --- mesh cleanup & small-hole closing -------------------------------------------------------------------------------


def extract_opaque_hair_mesh(
    haired_mesh: dict[str, np.ndarray],
    fit: BaldFit,
    bald_mesh: dict[str, np.ndarray],
    opacity_res: OpacityResult,
    split: HairSplit,
    frame: HeadFrame,
    *,
    min_component_tris: int = MIN_COMPONENT_TRIS,
    min_clearance_m: float = MIN_PUSH_M,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build the placed hair mesh: drop clear triangles & loose specks, push out, fix stretched UVs, close small holes."""
    verts, faces = haired_mesh["verts"], haired_mesh["faces"]
    real_h = real_scale(verts)
    t_size = opacity_res.opacity.shape[0]
    uvp = face.uv_pixels(haired_mesh["uv"], t_size)
    pf = faces[opacity_res.piece_mask]
    piece_indices = np.nonzero(opacity_res.piece_mask)[0]

    if len(pf) > 0:
        samples = [uvp[pf].mean(axis=1)] + [(uvp[pf].mean(axis=1) + uvp[pf[:, k]]) / 2.0 for k in range(3)]
        amax = np.max([
            opacity_res.opacity[
                np.clip(np.round(q[:, 1]).astype(int), 0, t_size - 1),
                np.clip(np.round(q[:, 0]).astype(int), 0, t_size - 1),
            ]
            for q in samples
        ], axis=0)
        keep_opaq = amax > 127
        pf = pf[keep_opaq]
        kept_orig = piece_indices[keep_opaq]
    else:
        kept_orig = np.zeros(0, dtype=np.int64)

    if len(pf) > 0 and min_component_tris > 1:
        pnb = triangle_neighbours(pf, split.weld)
        comp, sizes = _connected_components(pnb)
        keep_comp = sizes[comp] >= min_component_tris
        pf = pf[keep_comp]
        kept_orig = kept_orig[keep_comp]

    hv = fit.apply(verts)
    if len(pf) > 0:
        used = np.unique(pf)
        hv, _ = push_outside_head(hv, bald_mesh, fit.real_b, min_clearance_m=min_clearance_m, vertex_indices=used)

    hn = haired_mesh["vnormals"] @ fit.rotation.T
    if len(pf) > 0:
        ua = uvp[pf]
        a_tex = 0.5 * np.abs(
            (ua[:, 1, 0] - ua[:, 0, 0]) * (ua[:, 2, 1] - ua[:, 0, 1])
            - (ua[:, 1, 1] - ua[:, 0, 1]) * (ua[:, 2, 0] - ua[:, 0, 0])
        )
        a_m2 = 0.5 * np.linalg.norm(np.cross(verts[pf[:, 1]] - verts[pf[:, 0]], verts[pf[:, 2]] - verts[pf[:, 0]]), axis=1) * real_h * real_h
        thin = (a_m2 / np.maximum(a_tex, 1e-6)) > STRETCHED_UV_RATIO
        ref_tris = (~thin) & split.mask[kept_orig]
        if thin.any() and ref_tris.any():
            ref = np.unique(pf[ref_tris])
            _, jr = cKDTree(verts[ref]).query(verts[pf[thin]].mean(axis=1))
            k0 = len(hv)
            hvx = np.vstack([hv, hv[pf[thin]].reshape(-1, 3)])
            uvx = np.vstack([haired_mesh["uv"], np.repeat(haired_mesh["uv"][ref[jr]], 3, axis=0)])
            nx = np.vstack([hn, hn[pf[thin]].reshape(-1, 3)])
            fx = np.vstack([pf[~thin], (k0 + np.arange(3 * int(thin.sum()), dtype=pf.dtype)).reshape(-1, 3)])
        else:
            hvx, uvx, nx, fx = hv, haired_mesh["uv"].copy(), hn, pf
    else:
        hvx, uvx, nx, fx = hv, haired_mesh["uv"].copy(), hn, pf

    hair_piece = {"verts": hvx, "uv": uvx, "vnormals": nx, "faces": fx}

    # Close small non-face holes left by ears/neck/shoulders in the core hair shell.
    hc, eye_y, iod = frame.centre, frame.eye_y, frame.spacing
    fd = face_forward(frame)
    lp = boundary_loops(faces[split.mask], split.weld)
    fan_verts: list[np.ndarray] = []
    fan_uvs: list[np.ndarray] = []
    fan_normals: list[np.ndarray] = []
    if lp:
        per = [float(np.linalg.norm(verts[l] - verts[np.roll(l, -1)], axis=1).sum()) * real_h for l in lp]
        biggest = int(np.argmax(per))
        huv = haired_mesh["uv"]
        for i, loop in enumerate(lp):
            c0 = verts[loop].mean(axis=0)
            side_c0 = abs((c0[0] - hc[0]) * fd[2] - (c0[2] - hc[1]) * fd[0])
            on_face = (
                ((c0[0] - hc[0]) * fd[0] + (c0[2] - hc[1]) * fd[2] > 0.3 * iod)
                and (side_c0 < 1.0 * iod)
                and (eye_y - 2.2 * iod < c0[1] < eye_y + 1.2 * iod)
            )
            if i == biggest or per[i] > HOLE_MAX_PERIMETER_M or on_face:
                continue
            arr = np.asarray(loop, dtype=np.int64)
            centre = hv[arr].mean(axis=0)
            out_n = hn[arr].mean(axis=0)
            out_norm = float(np.linalg.norm(out_n))
            out_n = out_n / out_norm if out_norm > 1e-9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
            for a_idx, b_idx in zip(arr.tolist(), np.roll(arr, -1).tolist()):
                tri_n = np.cross(hv[b_idx] - hv[a_idx], centre - hv[a_idx])
                if float(np.dot(tri_n, out_n)) < 0.0:
                    v0, v1, uv0, uv1 = hv[b_idx], hv[a_idx], huv[b_idx], huv[a_idx]
                else:
                    v0, v1, uv0, uv1 = hv[a_idx], hv[b_idx], huv[a_idx], huv[b_idx]
                if float(np.linalg.norm(uv1 - uv0)) > 0.05:
                    uv1 = uv0
                fan_verts.extend([v0, v1, centre])
                fan_uvs.extend([uv0, uv1, uv0])
                fan_normals.extend([out_n, out_n, out_n])

    fv = np.asarray(fan_verts, dtype=np.float64).reshape(-1, 3) if fan_verts else np.zeros((0, 3), dtype=np.float64)
    fuv = np.asarray(fan_uvs, dtype=np.float64).reshape(-1, 2) if fan_uvs else np.zeros((0, 2), dtype=np.float64)
    fnrm = np.asarray(fan_normals, dtype=np.float64).reshape(-1, 3) if fan_normals else np.zeros((0, 3), dtype=np.float64)
    fans_mesh = {
        "verts": fv,
        "uv": fuv,
        "vnormals": fnrm,
        "faces": np.arange(len(fv), dtype=np.int64).reshape(-1, 3),
    }
    return hair_piece, fans_mesh


# --- H4 + H5: scalp map and hair-print lining ------------------------------------------------------------------------


def _head_atlas(mesh: dict[str, np.ndarray], T: int, centre: np.ndarray, radius: float, gutter: int = sp.GUTTER_PX) -> sp.Atlas:
    """Build an sp.Atlas over only triangles overlapping the head bounding box at full texture resolution T."""
    v, f, vn = mesh["verts"], mesh["faces"], mesh["vnormals"]
    tv = v[f]
    head_tris = np.nonzero(
        (tv.max(axis=1) >= centre - radius).all(axis=1)
        & (tv.min(axis=1) <= centre + radius).all(axis=1)
    )[0]
    at = object.__new__(sp.Atlas)
    at.T = T
    at.shared = 0.0
    at.pitch_m = 0.0
    if len(head_tris) == 0:
        at.cover = np.zeros((T, T), dtype=bool)
        at.cover_ext = at.cover
        at.idx = np.zeros(0, dtype=np.int64)
        at.pos = np.zeros((0, 3), dtype=np.float64)
        at.nrm = np.zeros((0, 3), dtype=np.float64)
        at.is_gut = np.zeros(0, dtype=bool)
        at.src = np.zeros(0, dtype=np.int64)
        return at

    uvp = face.uv_pixels(mesh["uv"], T)
    ras = face.rasterise(uvp, np.zeros(len(uvp)), f, T, tris=head_tris)
    cover = ras["tri"] >= 0
    isl = np.flatnonzero(cover.ravel())
    tri_flat = ras["tri"].ravel() if (gutter > 0 and isl.size) else None
    tri_hit = ras["tri"][cover]
    b_hit = ras["bary"][cover]
    del ras
    f_hit = f[tri_hit]
    pos = b_hit[:, 0:1] * v[f_hit[:, 0]] + b_hit[:, 1:2] * v[f_hit[:, 1]] + b_hit[:, 2:3] * v[f_hit[:, 2]]
    n = b_hit[:, 0:1] * vn[f_hit[:, 0]] + b_hit[:, 1:2] * vn[f_hit[:, 1]] + b_hit[:, 2:3] * vn[f_hit[:, 2]]
    nrm = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    fh_u = f[head_tris]
    area = 0.5 * np.linalg.norm(np.cross(v[fh_u[:, 1]] - v[fh_u[:, 0]], v[fh_u[:, 2]] - v[fh_u[:, 0]]), axis=1).sum()
    at.cover = cover
    at.cover_ext = cover
    at.pitch_m = math.sqrt(area / max(isl.size, 1))
    at.is_gut = np.zeros(isl.size, dtype=bool)
    at.src = np.arange(isl.size)
    at.idx, at.pos, at.nrm = isl, pos, nrm

    if gutter > 0 and isl.size and tri_flat is not None:
        src_img = np.where(cover, np.arange(T * T, dtype=np.int64).reshape(T, T), -1)
        gsrc = imaging.dilate(src_img, cover, gutter)
        del src_img
        gi = np.flatnonzero(((gsrc >= 0) & ~cover).ravel())
        if len(gi) > 0:
            srcflat = gsrc.ravel()[gi]
            t = tri_flat[srcflat]
            del gsrc, tri_flat
            p = np.stack([(gi % T) + 0.5, (gi // T) + 0.5], 1)
            tv_px = uvp[f[t]]
            d1, d2 = tv_px[:, 1] - tv_px[:, 0], tv_px[:, 2] - tv_px[:, 0]
            det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
            ok = np.abs(det) > 1e-9
            safe = np.where(ok, det, 1.0)
            rel = p - tv_px[:, 0]
            b1 = (rel[:, 0] * d2[:, 1] - rel[:, 1] * d2[:, 0]) / safe
            b2 = (d1[:, 0] * rel[:, 1] - d1[:, 1] * rel[:, 0]) / safe
            b0 = 1.0 - b1 - b2
            gpos = b0[:, None] * v[f[t, 0]] + b1[:, None] * v[f[t, 1]] + b2[:, None] * v[f[t, 2]]
            gn = b0[:, None] * vn[f[t, 0]] + b1[:, None] * vn[f[t, 1]] + b2[:, None] * vn[f[t, 2]]
            gn /= np.maximum(np.linalg.norm(gn, axis=1, keepdims=True), 1e-12)
            lut = np.full(T * T, -1, dtype=np.int64)
            lut[isl] = np.arange(isl.size)
            own = lut[srcflat]
            reach = sp.GUTTER_REACH_TEXELS * gutter * at.pitch_m
            keep = ok & (own >= 0) & (np.linalg.norm(gpos - pos[np.maximum(own, 0)], axis=1) <= reach)
            at.idx = np.concatenate([isl, gi[keep]])
            at.pos = np.concatenate([pos, gpos[keep]])
            at.nrm = np.concatenate([nrm, gn[keep]])
            at.is_gut = np.concatenate([at.is_gut, np.ones(int(keep.sum()), dtype=bool)])
            at.src = np.concatenate([at.src, own[keep]])
            ext = cover.copy().reshape(-1)
            ext[gi[keep]] = True
            at.cover_ext = ext.reshape(T, T)
    return at


def build_scalp_lining(
    bald_mesh: dict[str, np.ndarray],
    bald_tex: np.ndarray,
    bald_frame: HeadFrame,
    hair_mesh: dict[str, np.ndarray],
    hair_tex: np.ndarray,
    opacity: np.ndarray,
    real_b: float,
    *,
    bald_atlas: sp.Atlas | None = None,
    hair_atlas: sp.Atlas | None = None,
) -> LiningResult:
    """Apply the eye-frame scalp map (neck stays skin) and 20%-darker hair-print lining onto the bald head."""
    bv, bf = bald_mesh["verts"], bald_mesh["faces"]
    tb = bald_tex.shape[0]
    cen_b = np.array([bald_frame.centre[0], bald_frame.eye_y, bald_frame.centre[1]], dtype=np.float64)
    iod_b = bald_frame.spacing
    ab = bald_atlas if (bald_atlas is not None and bald_atlas.T == tb) else _head_atlas(bald_mesh, tb, cen_b, 3.6 * iod_b)
    ah = hair_atlas if hair_atlas is not None else sp.Atlas(hair_mesh, hair_tex.shape[0])

    fd_b = face_forward(bald_frame)
    fh = np.array([fd_b[0], 0.0, fd_b[2]], dtype=np.float64)
    fh /= max(float(np.hypot(fh[0], fh[2])), 1e-9)

    near = np.nonzero(np.linalg.norm(ab.pos - cen_b, axis=1) < 3.6 * iod_b)[0]
    if len(near) == 0:
        return LiningResult(
            bald_texture=bald_tex.copy(),
            liner_mesh={"verts": bv.copy(), "uv": bald_mesh["uv"].copy(), "vnormals": bald_mesh["vnormals"].copy(), "faces": np.zeros((0, 3), dtype=np.int64)},
            scalp_mask=np.zeros(0, dtype=bool),
            lined_count=0,
            lining_tris=0,
        )

    u = ab.pos[near] - cen_b
    horiz = np.maximum(np.hypot(u[:, 0], u[:, 2]), 1e-9)
    az = np.degrees(np.arccos(np.clip((u @ fh) / horiz, -1.0, 1.0)))
    hgt = (ab.pos[near][:, 1] - bald_frame.eye_y) / iod_b
    scalp = hgt > np.interp(az, SCALP_AZIMUTH_DEG, SCALP_HEIGHT_IOD)

    vis_idx = np.nonzero(opacity.reshape(-1)[ah.idx] > 127)[0]
    bald_lined = bald_tex.copy()
    if len(vis_idx) == 0:
        return LiningResult(
            bald_texture=bald_lined,
            liner_mesh={"verts": bv.copy(), "uv": bald_mesh["uv"].copy(), "vnormals": bald_mesh["vnormals"].copy(), "faces": np.zeros((0, 3), dtype=np.int64)},
            scalp_mask=scalp,
            lined_count=0,
            lining_tris=0,
        )

    vis_sub = vis_idx[:: max(1, len(vis_idx) // 400000)]
    hp = ah.pos[vis_sub]
    vis_rgb = hair_tex.reshape(-1, 3)[ah.idx[vis_sub]]
    htree = cKDTree(hp)

    k_q = min(6, len(hp))
    q_near = ab.pos[near]
    dd, jj = htree.query(q_near, k=k_q, distance_upper_bound=0.025 / real_b, workers=_tree_workers(len(q_near)))
    if k_q == 1:
        dd, jj = dd[:, None], jj[:, None]
    vec = hp[np.minimum(jj, len(hp) - 1)] - q_near[:, None, :]
    al = (vec * ab.nrm[near][:, None, :]).sum(axis=2)
    la = np.linalg.norm(vec - al[..., None] * ab.nrm[near][:, None, :], axis=2)
    under = (np.isfinite(dd) & (al > -0.003 / real_b) & (la < 0.008 / real_b)).any(axis=1)

    lined = (scalp & (az > 60.0)) | (under & (hgt > 0.6) & (az <= 60.0)) | (under & scalp)
    if lined.any():
        q_lined = ab.pos[near[lined]]
        _, j1 = htree.query(q_lined, workers=_tree_workers(len(q_lined)))
        bald_lined.reshape(-1, 3)[ab.idx[near[lined]]] = LINING_DARKEN * vis_rgb[j1]

    lm = np.zeros(tb * tb, dtype=np.uint8)
    lm[ab.idx[near[lined]]] = 1
    lm = lm.reshape(tb, tb)
    uvb = face.uv_pixels(bald_mesh["uv"], tb)
    cb = np.clip(np.round(uvb[bf].mean(axis=1)).astype(int), 0, tb - 1)
    lt_tri = lm[cb[:, 1], cb[:, 0]] > 0
    lv = np.unique(bf[lt_tri])
    l_verts = bv.copy()
    if len(lv) > 0:
        l_verts[lv] += bald_mesh["vnormals"][lv] * (LINING_LIFT_M / real_b)
    liner = {
        "verts": l_verts,
        "uv": bald_mesh["uv"].copy(),
        "vnormals": bald_mesh["vnormals"].copy(),
        "faces": bf[lt_tri].copy(),
    }
    return LiningResult(
        bald_texture=bald_lined,
        liner_mesh=liner,
        scalp_mask=scalp,
        lined_count=int(lined.sum()),
        lining_tris=int(lt_tri.sum()),
    )


# --- H8: hair flow map and combing -----------------------------------------------------------------------------------


def _surface_gradient(f: np.ndarray, pts: np.ndarray, nrm: np.ndarray, nb: np.ndarray) -> np.ndarray:
    """Tangent-projected least-squares gradient of scalar f over k-NN neighbourhoods."""
    a_mat = pts[nb] - pts[:, None, :]
    b_vec = f[nb] - f[:, None]
    ata = np.einsum("nki,nkj->nij", a_mat, a_mat)
    trace = np.trace(ata, axis1=1, axis2=2)
    reg = np.maximum(1e-3 * trace, 1e-12)[:, None, None] * np.eye(3, dtype=a_mat.dtype)
    rhs = np.einsum("nki,nk->ni", a_mat, b_vec)[..., None]
    g = np.linalg.solve(ata + reg, rhs)[..., 0]
    return g - (g * nrm).sum(axis=1, keepdims=True) * nrm


def _spread_neighbours(values: np.ndarray, nb: np.ndarray) -> np.ndarray:
    """Mean over each texel and its k-NN neighbours."""
    acc = values.copy()
    for j in range(nb.shape[1]):
        acc += values[nb[:, j]]
    return acc / (nb.shape[1] + 1)


def compute_hair_flow(
    mesh: dict[str, np.ndarray],
    tex: np.ndarray,
    opacity: np.ndarray,
    frame: HeadFrame,
    real: float | None = None,
    *,
    atlas: sp.Atlas | None = None,
) -> FlowResult:
    """Find per-texel 3D hair flow from root geodesic distance (off head) and painted strand orientation (on head)."""
    t_size = tex.shape[0]
    at = atlas if atlas is not None else sp.Atlas(mesh, t_size)
    r_scale = real if real is not None else real_scale(mesh["verts"])

    sel = np.nonzero(opacity.reshape(-1)[at.idx] > 127)[0]
    pts = (at.pos[sel] * r_scale).astype(np.float64)
    nrm = at.nrm[sel].astype(np.float64)
    col = np.clip(tex.reshape(-1, 3)[at.idx[sel]], 0.0, 1.0).astype(np.float64)
    n_pts = len(pts)

    if n_pts < 4:
        tree = cKDTree(pts if n_pts > 0 else np.zeros((1, 3), dtype=np.float64))
        dirs = np.tile(np.array([0.0, -1.0, 0.0]), (n_pts, 1))
        return FlowResult(
            texel_indices=sel,
            points_m=pts,
            normals=nrm,
            directions=dirs,
            certainty=np.zeros(n_pts, dtype=np.float64),
            root_mask=np.zeros(n_pts, dtype=bool),
            reached_mask=np.zeros(n_pts, dtype=bool),
            tree=tree,
            neighbours=np.zeros((n_pts, 0), dtype=np.int64),
        )

    k_nb = min(FLOW_NEIGHBOURS, n_pts - 1)
    tree = cKDTree(pts)
    dist, nb = tree.query(pts, k=k_nb + 1, workers=_tree_workers(n_pts))
    dist, nb = dist[:, 1:], nb[:, 1:]

    root_centre = np.array([frame.centre[0], frame.eye_y + 0.4 * frame.spacing, frame.centre[1]], dtype=np.float64) * r_scale
    root = np.linalg.norm(pts - root_centre, axis=1) < 1.9 * frame.spacing * r_scale

    graph = sparse.csr_matrix(
        (dist.ravel(), (np.repeat(np.arange(n_pts), k_nb), nb.ravel())),
        shape=(n_pts, n_pts),
    )
    if root.any():
        d_geo = dijkstra(graph, directed=False, indices=np.nonzero(root)[0], min_only=True)
    else:
        d_geo = np.full(n_pts, np.inf, dtype=np.float64)
    reach = np.isfinite(d_geo)
    d_geo = np.where(reach, d_geo, 0.0)
    gd = _surface_gradient(d_geo, pts, nrm, nb)
    gn = np.linalg.norm(gd, axis=1)
    c_g = np.where(reach & ~root & (gn > 0.3), 1.0, 0.0)
    g = gd / np.maximum(gn, 1e-9)[:, None]

    lum = face.to_lab(col.reshape(1, -1, 3))[0, :, 0] / 100.0
    gl = _surface_gradient(_spread_neighbours(lum[:, None], nb)[:, 0], pts, nrm, nb)
    s_tensor = _spread_neighbours(np.einsum("ni,nj->nij", gl, gl), nb)
    w, vec = np.linalg.eigh(s_tensor)
    e1 = vec[:, :, 2]
    coh = (w[:, 2] - w[:, 1]) / np.maximum(w[:, 2] + w[:, 1], 1e-12)
    p60 = max(float(np.percentile(w[:, 2], 60)), 1e-12)
    strong = np.clip(w[:, 2] / p60, 0.0, 1.0)
    c_t = coh * strong * np.where(root, 1.0, 0.25)
    strand_dir = np.cross(nrm, e1)
    strand_dir /= np.maximum(np.linalg.norm(strand_dir, axis=1, keepdims=True), 1e-9)

    tn = c_t[:, None, None] * np.einsum("ni,nj->nij", strand_dir, strand_dir) + c_g[:, None, None] * np.einsum("ni,nj->nij", g, g)
    for _ in range(FLOW_SMOOTH_ITERS):
        tn = _spread_neighbours(tn, nb)

    w2, vec2 = np.linalg.eigh(tn)
    a = vec2[:, :, 2]
    a -= (a * nrm).sum(axis=1, keepdims=True) * nrm
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    sure = (w2[:, 2] - w2[:, 1]) / np.maximum(w2[:, 2] + w2[:, 1], 1e-12)

    return FlowResult(
        texel_indices=sel,
        points_m=pts,
        normals=nrm,
        directions=a,
        certainty=sure,
        root_mask=root,
        reached_mask=reach,
        tree=tree,
        neighbours=nb,
    )


def _comb_along_flow(
    points_m: np.ndarray,
    directions: np.ndarray,
    tree: cKDTree,
    colours: np.ndarray,
    noises: Sequence[np.ndarray],
    steps: int,
    step_m: float,
    max_gap_m: float,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Accumulate colour and noise channels forward and backward along 3D tangent flow lines."""
    n_pts = len(points_m)
    acc_c = colours.copy()
    acc_n = [n.copy() for n in noises]
    acc_w = np.ones(n_pts, dtype=np.float64)

    for sign in (1.0, -1.0):
        q = points_m.copy()
        dv = sign * directions
        alive = np.ones(n_pts, dtype=bool)
        for k in range(1, steps + 1):
            idx_a = np.nonzero(alive)[0]
            if len(idx_a) == 0:
                break
            q_a = q[idx_a] + step_m * dv[idx_a]
            q[idx_a] = q_a
            dq, j = tree.query(q_a, distance_upper_bound=max_gap_m, workers=_tree_workers(len(q_a)))
            still = dq < max_gap_m
            if not still.any():
                alive[idx_a] = False
                break
            alive[idx_a[~still]] = False
            idx_s = idx_a[still]
            js = j[still]
            dvs = dv[idx_s]
            aj = directions[js]
            aj = np.where(((aj * dvs).sum(axis=1) < 0)[:, None], -aj, aj)
            dv[idx_s] = aj
            wk = 0.5 + 0.5 * math.cos(math.pi * k / (steps + 1))
            acc_c[idx_s] += wk * colours[js]
            for idx_n, n_arr in enumerate(noises):
                acc_n[idx_n][idx_s] += wk * n_arr[js]
            acc_w[idx_s] += wk

    return acc_c / acc_w[:, None], acc_n, acc_w


def comb_hair(
    tex: np.ndarray,
    opacity: np.ndarray,
    flow: FlowResult,
    atlas: sp.Atlas,
    *,
    steps: int = COMB_STEPS,
    step_m: float = COMB_STEP_M,
    max_gap_m: float = COMB_MAX_GAP_M,
    grain_strength: float = GRAIN_STRENGTH,
    seed: int = FLOW_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Comb hair colour along the 3D flow lines and add matching strand grain."""
    t_size = tex.shape[0]
    n_pts = len(flow.points_m)
    if n_pts == 0:
        return tex.copy(), np.zeros(0, dtype=np.float64)

    col = np.clip(tex.reshape(-1, 3)[atlas.idx[flow.texel_indices]], 0.0, 1.0).astype(np.float64)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n_pts)
    combed, [acc_n], acc_w = _comb_along_flow(
        flow.points_m, flow.directions, flow.tree, col, [noise], steps, step_m, max_gap_m
    )
    grain = acc_n / np.sqrt(acc_w)
    grain = (grain - grain.mean()) / max(float(grain.std()), 1e-9)
    out = np.clip(combed * (1.0 + grain_strength * np.clip(grain, -GRAIN_CLIP, GRAIN_CLIP))[:, None], 0.0, 1.0)

    img = tex.copy()
    img.reshape(-1, 3)[atlas.idx[flow.texel_indices]] = out
    inside = np.zeros(t_size * t_size, dtype=bool)
    inside[atlas.idx[flow.texel_indices]] = True
    inside_2d = inside.reshape(t_size, t_size)
    fill = (opacity > 127) & ~inside_2d
    if fill.any() and inside_2d.any():
        _, (iy, ix) = ndimage.distance_transform_edt(~inside_2d, return_indices=True)
        img[fill] = img[iy[fill], ix[fill]]
    return img, grain


# --- H10: Taubin shape smoothing and one-hair-colour pull ------------------------------------------------------------


def _taubin_smooth_vertices(
    verts: np.ndarray,
    faces: np.ndarray,
    rounds: int,
    lam: float,
    mu: float,
    *,
    slide_open_edges: bool = True,
    weight: np.ndarray | None = None,
) -> np.ndarray:
    """Taubin smoothing on indexed vertices, optionally sliding open edges along the boundary."""
    n_v = len(verts)
    if n_v == 0 or len(faces) == 0 or rounds <= 0:
        return verts.copy()
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    ue, ecount = _unique_sorted_edge_keys(edges, n_v)
    adj = sparse.coo_matrix((np.ones(len(ue)), (ue[:, 0], ue[:, 1])), shape=(n_v, n_v))
    adj = (adj + adj.T).tocsr()
    if slide_open_edges:
        be = ue[ecount == 1]
        badj = sparse.coo_matrix((np.ones(len(be)), (be[:, 0], be[:, 1])), shape=(n_v, n_v))
        badj = (badj + badj.T).tocsr()
        on_edge = np.asarray(badj.sum(axis=1)).reshape(-1) > 0
        m_mat = (sparse.diags((~on_edge).astype(float)) @ adj + sparse.diags(on_edge.astype(float)) @ badj).tocsr()
    else:
        on_edge = np.zeros(n_v, dtype=bool)
        m_mat = adj
    live = (np.asarray(adj.sum(axis=1)).reshape(-1) > 0).astype(np.float64)[:, None]
    w = live if weight is None else live * weight
    if slide_open_edges and weight is not None and on_edge.any():
        w = np.where(on_edge[:, None], np.maximum(w, 0.75 * live), w)
    deg = np.maximum(np.asarray(m_mat.sum(axis=1)).reshape(-1), 1.0)[:, None]
    x = verts.copy()
    for _ in range(rounds):
        for step in (lam, mu):
            x = x + step * w * ((m_mat @ x) / deg - x)
    return x


def smooth_hair_shape(
    hair_piece: dict[str, np.ndarray],
    bald_mesh: dict[str, np.ndarray],
    real_b: float,
    *,
    rounds: int = TAUBIN_ROUNDS,
    lam: float = TAUBIN_LAMBDA,
    mu: float = TAUBIN_MU,
    head_weight: float = HEAD_SMOOTH_WEIGHT,
    head_dist_m: float = HEAD_SMOOTH_DIST_M,
    min_clearance_m: float = MIN_PUSH_M,
    bald_tree: cKDTree | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Taubin smoothing without shrinkage: open edges slide along the boundary; near-head hair moves at 30 percent."""
    verts, faces = hair_piece["verts"], hair_piece["faces"]
    if len(faces) == 0:
        return dict(hair_piece), np.zeros(0, dtype=np.float64)

    weld = weld_vertices(verts)
    w_faces = weld[faces]
    _, inv = np.unique(w_faces, return_inverse=True)
    wl = inv.reshape(-1, 3)
    n_w = int(wl.max()) + 1

    x = np.zeros((n_w, 3), dtype=np.float64)
    cntv = np.zeros(n_w, dtype=np.float64)
    np.add.at(x, wl.reshape(-1), verts[faces.reshape(-1)])
    np.add.at(cntv, wl.reshape(-1), 1.0)
    x /= np.maximum(cntv[:, None], 1.0)

    tree = bald_tree if bald_tree is not None else cKDTree(bald_mesh["verts"])
    dh, _ = tree.query(x)
    wv = np.where(dh < head_dist_m / real_b, head_weight, 1.0)[:, None]

    x0 = x.copy()
    x = _taubin_smooth_vertices(x, wl, rounds, lam, mu, slide_open_edges=True, weight=wv)
    x, _ = push_outside_head(x, bald_mesh, real_b, min_clearance_m=min_clearance_m, bald_tree=tree)
    moved_m = np.linalg.norm(x - x0, axis=1) * real_b

    verts2 = verts.copy()
    verts2[faces.reshape(-1)] = x[wl.reshape(-1)]
    out_piece = {
        "verts": verts2,
        "uv": hair_piece["uv"].copy(),
        "vnormals": face.smooth_normals(verts2, faces),
        "faces": faces.copy(),
    }
    return out_piece, moved_m


def unify_hair_colour(
    tex: np.ndarray,
    opacity: np.ndarray,
    atlas: sp.Atlas,
    *,
    ab_pull: float = AB_PULL,
    highlight_pull: float = HIGHLIGHT_PULL,
    pad_mask: np.ndarray | None = None,
    pad_iy: np.ndarray | None = None,
    pad_ix: np.ndarray | None = None,
    ref_lab: np.ndarray | None = None,
) -> np.ndarray:
    """Pull hair chroma three quarters toward the median and clamp lightness above the 90th percentile."""
    tex2 = np.clip(tex, 0.0, 1.0).copy()
    t_size = tex2.shape[0]
    op = np.nonzero(opacity.reshape(-1)[atlas.idx] > 127)[0]
    if len(op) == 0:
        return tex2

    lab = face.to_lab(tex2.reshape(-1, 1, 3)[atlas.idx[op]].reshape(1, -1, 3))[0]
    med = np.median(lab, axis=0)
    target_ab = np.asarray(ref_lab[1:], dtype=np.float64) if ref_lab is not None else med[1:]
    lab[:, 1:] = target_ab + (1.0 - ab_pull) * (lab[:, 1:] - target_ab)
    if ref_lab is not None and med[0] > float(ref_lab[0]) + 8.0:
        wash_cap = max(float(ref_lab[0]) + 8.0, 28.0)
        washed = lab[:, 0] > wash_cap
        lab[washed, 0] = wash_cap + (1.0 - highlight_pull) * (lab[washed, 0] - wash_cap)
    p90 = float(np.percentile(lab[:, 0], 90))
    hi = lab[:, 0] > p90
    lab[hi, 0] = p90 + (1.0 - highlight_pull) * (lab[hi, 0] - p90)

    tex2.reshape(-1, 3)[atlas.idx[op]] = np.clip(colourmatch.from_lab(lab), 0.0, 1.0)

    inside = np.zeros(t_size * t_size, dtype=bool)
    inside[atlas.idx[op]] = True
    inside_2d = inside.reshape(t_size, t_size)
    fill = (opacity > 127) & ~inside_2d
    if fill.any() and inside_2d.any():
        _, (iy, ix) = ndimage.distance_transform_edt(~inside_2d, return_indices=True)
        tex2[fill] = tex2[iy[fill], ix[fill]]
    if pad_mask is not None and pad_iy is not None and pad_ix is not None:
        tex2[pad_mask] = tex2[pad_iy[pad_mask], pad_ix[pad_mask]]
    return tex2


# --- H11: rebuild hair as one closed skin ----------------------------------------------------------------------------


def _extract_voxel_surface(closed: np.ndarray, lo: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Extract oriented boundary faces of a boolean 3D voxel grid as indexed vertices and triangles."""
    dims = closed.shape
    ny1, nz1 = dims[1] + 1, dims[2] + 1

    def _vid(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return (x * ny1 + y) * nz1 + z

    tris: list[np.ndarray] = []
    for ax in range(3):
        a0 = np.take(closed, np.arange(dims[ax] - 1), axis=ax)
        a1 = np.take(closed, np.arange(1, dims[ax]), axis=ax)
        for pos_side in (True, False):
            ijk = np.argwhere((a0 & ~a1) if pos_side else (~a0 & a1))
            if len(ijk) == 0:
                continue
            i, j, k = ijk[:, 0], ijk[:, 1], ijk[:, 2]
            if ax == 0:
                corners = [_vid(i + 1, j, k), _vid(i + 1, j + 1, k), _vid(i + 1, j + 1, k + 1), _vid(i + 1, j, k + 1)]
            elif ax == 1:
                corners = [_vid(i, j + 1, k), _vid(i, j + 1, k + 1), _vid(i + 1, j + 1, k + 1), _vid(i + 1, j + 1, k)]
            else:
                corners = [_vid(i, j, k + 1), _vid(i + 1, j, k + 1), _vid(i + 1, j + 1, k + 1), _vid(i, j + 1, k + 1)]
            if not pos_side:
                corners = corners[::-1]
            tris.append(np.stack([corners[0], corners[1], corners[2]], axis=1))
            tris.append(np.stack([corners[0], corners[2], corners[3]], axis=1))

    if not tris:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    raw_faces = np.vstack(tris)
    ids, inv = np.unique(raw_faces, return_inverse=True)
    faces = inv.reshape(-1, 3).astype(np.int64)
    verts = lo + np.stack([ids // (ny1 * nz1), (ids // nz1) % ny1, ids % nz1], axis=1) * h
    return verts, faces


def _empty_skin_result(tex_size: int, face_dtype: np.dtype) -> SkinResult:
    return SkinResult(
        skin_mesh={
            "verts": np.zeros((0, 3), dtype=np.float64),
            "uv": np.zeros((0, 2), dtype=np.float64),
            "vnormals": np.zeros((0, 3), dtype=np.float64),
            "faces": np.zeros((0, 3), dtype=face_dtype),
        },
        texture=np.zeros((tex_size, tex_size, 3), dtype=np.float64),
        hair_cells=0,
        closed_added_cells=0,
        dropped_components=0,
        open_edges=0,
    )


def _decimate_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    target_tris: int,
    *,
    preserve_boundary: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Simplify an indexed triangle mesh toward target_tris via batch independent-set QEM edge collapses."""
    v = np.asarray(verts, dtype=np.float64).copy()
    f = np.asarray(faces, dtype=np.int64).copy()
    if len(f) <= target_tris or target_tris < 4:
        return v, f

    n_v = len(v)
    p0 = v[f[:, 0]]
    fn = np.cross(v[f[:, 1]] - p0, v[f[:, 2]] - p0)
    area2 = np.linalg.norm(fn, axis=1)
    valid = area2 > 1e-18
    n = np.zeros_like(fn)
    n[valid] = fn[valid] / area2[valid, None]
    d = -(n * p0).sum(axis=1)
    p = np.column_stack([n, d])
    idx_i = [0, 0, 0, 0, 1, 1, 1, 2, 2, 3]
    idx_j = [0, 1, 2, 3, 1, 2, 3, 2, 3, 3]
    qf = p[:, idx_i] * p[:, idx_j] * area2[:, None]
    qv = np.zeros((n_v, 10), dtype=np.float64)
    for k in range(3):
        np.add.at(qv, f[:, k], qf)

    bbox_scale = max(float(np.ptp(v, axis=0).max()), 1e-9)
    reg_eps = 1e-8 * (bbox_scale ** 2)
    live_f = np.ones(len(f), dtype=bool)

    for _ in range(48):
        live_idx = np.nonzero(live_f)[0]
        cur_f = f[live_idx]
        n_cur = len(cur_f)
        if n_cur <= target_tris:
            break

        edges_all = np.sort(
            np.concatenate([cur_f[:, [0, 1]], cur_f[:, [1, 2]], cur_f[:, [2, 0]]]),
            axis=1,
        )
        ue, ecount = _unique_sorted_edge_keys(edges_all, n_v)
        if len(ue) == 0:
            break

        if preserve_boundary:
            be = ue[ecount == 1]
            is_bnd = np.zeros(n_v, dtype=bool)
            if len(be) > 0:
                is_bnd[be[:, 0]] = True
                is_bnd[be[:, 1]] = True
            u_all, w_all = ue[:, 0], ue[:, 1]
            cand_mask = ~(is_bnd[u_all] | is_bnd[w_all])
            if int(cand_mask.sum()) < max(10, (n_cur - target_tris) // 4):
                cand_mask = ~(is_bnd[u_all] ^ is_bnd[w_all])
            ue = ue[cand_mask]
            if len(ue) == 0:
                break

        u, w = ue[:, 0], ue[:, 1]
        qs = qv[u] + qv[w]
        a_mat = np.empty((len(ue), 3, 3), dtype=np.float64)
        a_mat[:, 0, 0] = qs[:, 0] + reg_eps
        a_mat[:, 0, 1] = a_mat[:, 1, 0] = qs[:, 1]
        a_mat[:, 0, 2] = a_mat[:, 2, 0] = qs[:, 2]
        a_mat[:, 1, 1] = qs[:, 4] + reg_eps
        a_mat[:, 1, 2] = a_mat[:, 2, 1] = qs[:, 5]
        a_mat[:, 2, 2] = qs[:, 7] + reg_eps
        b_vec = np.stack([-qs[:, 3], -qs[:, 6], -qs[:, 8]], axis=1)

        mid = 0.5 * (v[u] + v[w])
        try:
            opt = np.linalg.solve(a_mat, b_vec[..., None])[..., 0]
        except np.linalg.LinAlgError:
            opt = mid

        elen = np.linalg.norm(v[w] - v[u], axis=1)
        bad_opt = (~np.isfinite(opt).all(axis=1)) | (np.linalg.norm(opt - mid, axis=1) > 1.5 * np.maximum(elen, 1e-9))
        opt[bad_opt] = mid[bad_opt]

        x0, x1, x2 = opt[:, 0], opt[:, 1], opt[:, 2]
        err = (
            qs[:, 0] * x0 * x0
            + 2.0 * qs[:, 1] * x0 * x1
            + 2.0 * qs[:, 2] * x0 * x2
            + 2.0 * qs[:, 3] * x0
            + qs[:, 4] * x1 * x1
            + 2.0 * qs[:, 5] * x1 * x2
            + 2.0 * qs[:, 6] * x1
            + qs[:, 7] * x2 * x2
            + 2.0 * qs[:, 8] * x2
            + qs[:, 9]
        )
        err = np.maximum(err, 0.0) + 1e-12 * (elen ** 2)

        order = np.argsort(err)
        need_drop_tris = n_cur - target_tris
        max_collapses = max(1, min(max(1, need_drop_tris // 2), int(0.30 * len(ue))))

        adj: list[list[int]] = [[] for _ in range(n_v)]
        for a_i, b_i in zip(u.tolist(), w.tolist()):
            adj[a_i].append(b_i)
            adj[b_i].append(a_i)

        locked = np.zeros(n_v, dtype=bool)
        chosen: list[int] = []
        for ei in order.tolist():
            ua, wa = int(u[ei]), int(w[ei])
            if locked[ua] or locked[wa]:
                continue
            chosen.append(ei)
            locked[ua] = True
            locked[wa] = True
            for nb_v in adj[ua]:
                locked[nb_v] = True
            for nb_v in adj[wa]:
                locked[nb_v] = True
            if len(chosen) >= max_collapses:
                break

        if not chosen:
            break

        chosen_arr = np.asarray(chosen, dtype=np.int64)
        cu, cw, copt = u[chosen_arr], w[chosen_arr], opt[chosen_arr]
        v_new = v.copy()
        v_new[cu] = copt
        v_new[cw] = copt
        remap = np.arange(n_v, dtype=np.int64)
        remap[cw] = cu

        in_sel = np.zeros(n_v, dtype=bool)
        in_sel[cu] = True
        in_sel[cw] = True
        touch = in_sel[cur_f].any(axis=1)
        fl_t = cur_f[touch]
        fn_old = np.cross(v[fl_t[:, 1]] - v[fl_t[:, 0]], v[fl_t[:, 2]] - v[fl_t[:, 0]])
        fl_new = remap[fl_t]
        non_deg = (fl_new[:, 0] != fl_new[:, 1]) & (fl_new[:, 1] != fl_new[:, 2]) & (fl_new[:, 2] != fl_new[:, 0])
        fn_new = np.cross(v_new[fl_new[:, 1]] - v_new[fl_new[:, 0]], v_new[fl_new[:, 2]] - v_new[fl_new[:, 0]])
        dot = (fn_old * fn_new).sum(axis=1)
        flipped = non_deg & (dot < 0.2 * np.linalg.norm(fn_old, axis=1) * np.linalg.norm(fn_new, axis=1))
        if flipped.any():
            bad_verts = set(fl_t[flipped].ravel().tolist())
            keep_c = [
                k for k, (ua, wa) in enumerate(zip(cu.tolist(), cw.tolist()))
                if ua not in bad_verts and wa not in bad_verts
            ]
            if not keep_c:
                break
            chosen_arr = chosen_arr[keep_c]
            cu, cw, copt = u[chosen_arr], w[chosen_arr], opt[chosen_arr]

        v[cu] = copt
        qv[cu] = qv[cu] + qv[cw]
        remap = np.arange(n_v, dtype=np.int64)
        remap[cw] = cu
        f[live_idx] = remap[cur_f]
        fl_cur = f[live_idx]
        deg = (fl_cur[:, 0] == fl_cur[:, 1]) | (fl_cur[:, 1] == fl_cur[:, 2]) | (fl_cur[:, 2] == fl_cur[:, 0])
        live_f[live_idx[deg]] = False

    f_out = f[live_f]
    used, inv = np.unique(f_out.reshape(-1), return_inverse=True)
    return v[used], inv.reshape(-1, 3).astype(np.int64)


def rebuild_closed_hair_skin(
    hair_piece: dict[str, np.ndarray],
    hair_tex: np.ndarray,
    opacity: np.ndarray,
    bald_mesh: dict[str, np.ndarray],
    real_b: float,
    *,
    close_radius_cells: float = SKIN_CLOSE_RADIUS_CELLS,
    cell_m: float = SKIN_CELL_M,
    min_component_tris: int = SKIN_MIN_COMPONENT_TRIS,
    tex_size: int = SKIN_TEX_SIZE,
    max_tris: int | None = None,
    hair_atlas: sp.Atlas | None = None,
    bald_atlas: sp.Atlas | None = None,
) -> SkinResult:
    """Rebuild placed hair as one closed voxel-derived skin, dropping head faces and looking up hair colour."""
    face_dtype = hair_piece["faces"].dtype
    if len(hair_piece["faces"]) == 0:
        return _empty_skin_result(tex_size, face_dtype)

    at = hair_atlas if hair_atlas is not None else sp.Atlas(hair_piece, hair_tex.shape[0])
    opq = opacity.reshape(-1)[at.idx] > 127
    if not opq.any():
        return _empty_skin_result(tex_size, face_dtype)

    q_pts = at.pos[opq]
    q_col = np.clip(hair_tex.reshape(-1, 3)[at.idx[opq]], 0.0, 1.0)
    ab = bald_atlas if bald_atlas is not None else sp.Atlas(bald_mesh, SKIN_BALD_ATLAS_SIZE)
    if len(ab.pos) == 0:
        raise ValueError("bald mesh has no rasterized atlas texels")
    h = cell_m / real_b
    q_lo = q_pts.min(axis=0)
    q_hi = q_pts.max(axis=0)
    h_pad = max(SKIN_HEAD_BAND_M, PUSH_SEARCH_M) / real_b + 15.0 * h
    near_b = (
        (ab.pos[:, 0] >= q_lo[0] - h_pad) & (ab.pos[:, 0] <= q_hi[0] + h_pad)
        & (ab.pos[:, 1] >= q_lo[1] - h_pad) & (ab.pos[:, 1] <= q_hi[1] + h_pad)
        & (ab.pos[:, 2] >= q_lo[2] - h_pad) & (ab.pos[:, 2] <= q_hi[2] + h_pad)
    )
    if near_b.any():
        hpos, hnrm = ab.pos[near_b], ab.nrm[near_b]
    else:
        hpos, hnrm = ab.pos, ab.nrm
    htree = cKDTree(hpos)
    qtree = cKDTree(q_pts)

    lo = q_lo - 12.0 * h
    dims = np.ceil((q_hi + 12.0 * h - lo) / h).astype(int)
    occ = np.zeros(dims, dtype=bool)
    qi = np.clip(np.floor((q_pts - lo) / h).astype(int), 0, dims - 1)
    occ[qi[:, 0], qi[:, 1], qi[:, 2]] = True

    dist_occ = ndimage.distance_transform_edt(~occ)
    hair_solid = dist_occ <= 1.0
    nearv = np.argwhere(dist_occ <= 10.0)
    head = np.zeros(dims, dtype=bool)
    if len(nearv) > 0:
        c_pts = lo + (nearv + 0.5) * h
        band_u = SKIN_HEAD_BAND_M / real_b
        dh, jh = htree.query(c_pts, distance_upper_bound=band_u, workers=_tree_workers(len(c_pts)))
        valid_h = np.isfinite(dh)
        if valid_h.any():
            jh_v = jh[valid_h]
            sd = ((c_pts[valid_h] - hpos[jh_v]) * hnrm[jh_v]).sum(axis=1)
            inside = sd < 0.0
            if inside.any():
                nv = nearv[valid_h][inside]
                head[nv[:, 0], nv[:, 1], nv[:, 2]] = True

    solid = hair_solid | head
    grown = ndimage.distance_transform_edt(~solid) <= close_radius_cells
    grown = ndimage.binary_fill_holes(grown)
    closed = (ndimage.distance_transform_edt(grown) > close_radius_cells) | solid
    closed = ndimage.gaussian_filter(closed.astype(np.float32), 1.0) > 0.5
    closed[[0, -1], :, :] = False
    closed[:, [0, -1], :] = False
    closed[:, :, [0, -1]] = False

    hair_cells = int(hair_solid.sum())
    closed_added = int((closed & ~solid).sum())
    if not closed.any():
        res = _empty_skin_result(tex_size, face_dtype)
        res.hair_cells = hair_cells
        res.closed_added_cells = closed_added
        return res

    x_verts, f_tris = _extract_voxel_surface(closed, lo, h)
    if len(f_tris) == 0:
        res = _empty_skin_result(tex_size, face_dtype)
        res.hair_cells = hair_cells
        res.closed_added_cells = closed_added
        return res

    x_verts = _taubin_smooth_vertices(
        x_verts, f_tris, SKIN_SMOOTH_PRE_ROUNDS, TAUBIN_LAMBDA, SKIN_PRE_MU, slide_open_edges=False
    )

    cen = x_verts[f_tris].mean(axis=1)
    _, jh = htree.query(cen, workers=_tree_workers(len(cen)))
    sdc = ((cen - hpos[jh]) * hnrm[jh]).sum(axis=1)
    gap_u = (close_radius_cells * cell_m + SKIN_HEAD_MAX_GAP_M) / real_b
    dq, _ = qtree.query(cen, distance_upper_bound=gap_u, workers=_tree_workers(len(cen)))
    is_head = (sdc < SKIN_HEAD_DROP_M / real_b) | (~np.isfinite(dq))
    f_tris = f_tris[~is_head]
    if len(f_tris) == 0:
        res = _empty_skin_result(tex_size, face_dtype)
        res.hair_cells = hair_cells
        res.closed_added_cells = closed_added
        return res

    nbf = triangle_neighbours(f_tris, np.arange(len(x_verts), dtype=np.int64))
    comp, sizes = _connected_components(nbf)
    min_tris = max(min_component_tris, int(0.1 * sizes.max()))
    dropped_components = int((sizes < min_tris).sum())
    f_tris = f_tris[sizes[comp] >= min_tris]
    if len(f_tris) == 0:
        res = _empty_skin_result(tex_size, face_dtype)
        res.hair_cells = hair_cells
        res.closed_added_cells = closed_added
        res.dropped_components = dropped_components
        return res

    x_verts = _taubin_smooth_vertices(
        x_verts, f_tris, SKIN_SMOOTH_POST_ROUNDS, TAUBIN_LAMBDA, TAUBIN_MU, slide_open_edges=True
    )

    fn = np.cross(x_verts[f_tris[:, 1]] - x_verts[f_tris[:, 0]], x_verts[f_tris[:, 2]] - x_verts[f_tris[:, 0]])
    vn = np.zeros_like(x_verts)
    for k in range(3):
        np.add.at(vn, f_tris[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)

    x_verts = x_verts - (SKIN_INSET_M / real_b) * vn
    dq2, j2 = htree.query(x_verts, workers=_tree_workers(len(x_verts)))
    depth = ((x_verts - hpos[j2]) * hnrm[j2]).sum(axis=1)
    ins = (dq2 < PUSH_SEARCH_M / real_b) & (depth < SKIN_CLEARANCE_M / real_b)
    if ins.any():
        x_verts[ins] += hnrm[j2[ins]] * (SKIN_CLEARANCE_M / real_b - depth[ins])[:, None]

    if max_tris is not None and len(f_tris) > max_tris:
        x_verts, f_tris = _decimate_mesh(x_verts, f_tris, int(max_tris), preserve_boundary=True)
        fn = np.cross(x_verts[f_tris[:, 1]] - x_verts[f_tris[:, 0]], x_verts[f_tris[:, 2]] - x_verts[f_tris[:, 0]])
        vn = np.zeros_like(x_verts)
        for k in range(3):
            np.add.at(vn, f_tris[:, k], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        dq2, j2 = htree.query(x_verts, workers=_tree_workers(len(x_verts)))
        depth = ((x_verts - hpos[j2]) * hnrm[j2]).sum(axis=1)
        ins = (dq2 < PUSH_SEARCH_M / real_b) & (depth < SKIN_CLEARANCE_M / real_b)
        if ins.any():
            x_verts[ins] += hnrm[j2[ins]] * (SKIN_CLEARANCE_M / real_b - depth[ins])[:, None]

    e2 = np.sort(np.concatenate([f_tris[:, [0, 1]], f_tris[:, [1, 2]], f_tris[:, [2, 0]]]), axis=1)
    _, ec = _unique_sorted_edge_keys(e2, len(x_verts))
    open_edges = int((ec == 1).sum())

    tex_size = max(4, int(tex_size))
    while len(f_tris) > (tex_size // 4) ** 2:
        tex_size *= 2
    nb_ = tex_size // 4

    t_i = np.arange(len(f_tris), dtype=np.int64)
    bx, by = (t_i % nb_) * 4, (t_i // nb_) * 4
    probe = face.uv_pixels(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64), tex_size)
    mx = np.stack([probe[1] - probe[0], probe[2] - probe[0]], axis=1)
    px = np.empty((len(f_tris), 3, 2), dtype=np.float64)
    for k, (cx, cy) in enumerate(((0.5, 0.5), (3.0, 0.5), (0.5, 3.0))):
        px[:, k, 0] = bx + cx
        px[:, k, 1] = by + cy
    uv = np.linalg.solve(mx, (px.reshape(-1, 2) - probe[0]).T).T

    skin_mesh = {
        "verts": x_verts[f_tris.reshape(-1)],
        "uv": uv,
        "vnormals": vn[f_tris.reshape(-1)],
        "faces": np.arange(3 * len(f_tris), dtype=face_dtype).reshape(-1, 3),
    }

    stex = np.zeros((tex_size, tex_size, 3), dtype=np.float64)
    p0, p1, p2 = x_verts[f_tris[:, 0]], x_verts[f_tris[:, 1]], x_verts[f_tris[:, 2]]
    d1, d2 = p1 - p0, p2 - p0
    k_q = min(10, len(q_pts))
    n_f = len(f_tris)
    pts_16 = np.empty((16, n_f, 3), dtype=np.float64)
    for i in range(4):
        u_w = (i - 0.5) / 2.5
        for j in range(4):
            v_w = (j - 0.5) / 2.5
            pts_16[i * 4 + j] = p0 + u_w * d1 + v_w * d2
    flat_pts = pts_16.reshape(-1, 3)
    dq_all, jq_all = qtree.query(flat_pts, k=k_q, workers=_tree_workers(len(flat_pts)))
    if k_q == 1:
        dq_all, jq_all = dq_all[:, None], jq_all[:, None]
    w_all = 1.0 / (dq_all + 0.6 * h)
    col_all = np.clip((q_col[jq_all] * w_all[..., None]).sum(axis=1) / w_all.sum(axis=1, keepdims=True), 0.0, 1.0)
    col_16 = col_all.reshape(16, n_f, 3)
    for i in range(4):
        for j in range(4):
            stex[by + j, bx + i] = col_16[i * 4 + j]

    return SkinResult(
        skin_mesh=skin_mesh,
        texture=stex,
        hair_cells=hair_cells,
        closed_added_cells=closed_added,
        dropped_components=dropped_components,
        open_edges=open_edges,
    )


# --- H12: blend cap/face locks with closed tail skin ------------------------------------------------------------------


def blend_cap_and_tail_skin(
    hair_piece: dict[str, np.ndarray],
    skin_mesh: dict[str, np.ndarray],
    bald_mesh: dict[str, np.ndarray],
    bald_frame: HeadFrame,
    real_b: float,
    *,
    ahead_old_iod: float = BLEND_OLD_AHEAD_IOD,
    head_dist_old_m: float = BLEND_OLD_HEAD_M,
    ahead_skin_iod: float = BLEND_SKIN_AHEAD_IOD,
    head_dist_skin_m: float = BLEND_SKIN_HEAD_M,
    min_front_tris: int = BLEND_MIN_FRONT_TRIS,
    bald_atlas: sp.Atlas | None = None,
) -> BlendResult:
    """Use the rebuilt closed skin only behind the ears and off the head; keep tidied H10 hair for cap and face locks."""
    ab = bald_atlas if bald_atlas is not None else sp.Atlas(bald_mesh, 1024)
    if len(ab.pos) == 0:
        raise ValueError("bald mesh has no rasterized atlas texels")

    cen = np.array([bald_frame.centre[0], bald_frame.eye_y, bald_frame.centre[1]], dtype=np.float64)
    fdb = face_forward(bald_frame)
    iodb = bald_frame.spacing

    hp = ab.pos[ab.pos[:, 1] > cen[1] - 2.0 * iodb]
    if len(hp) == 0:
        hp = ab.pos
    htree = cKDTree(hp)

    def _where(m: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        if len(m["faces"]) == 0:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        c = m["verts"][m["faces"]].mean(axis=1)
        return (c - cen) @ fdb / iodb, htree.query(c, workers=_tree_workers(len(c)))[0] * real_b

    ah_o, dh_o = _where(hair_piece)
    ah_s, dh_s = _where(skin_mesh)
    if len(ah_o) > 0:
        cen_o_y = hair_piece["verts"][hair_piece["faces"]].mean(axis=1)[:, 1]
        on_scalp_cap = (cen_o_y > bald_frame.eye_y - 0.1 * iodb) & (dh_o < BLEND_SCALP_HEAD_M)
    else:
        on_scalp_cap = np.zeros(0, dtype=bool)
    keep_old = (ah_o > ahead_old_iod) | (dh_o < head_dist_old_m) | on_scalp_cap
    keep_skin = (ah_s < ahead_skin_iod) & (dh_s > head_dist_skin_m)

    fo = hair_piece["faces"][keep_old] if len(keep_old) > 0 else np.zeros((0, 3), dtype=hair_piece["faces"].dtype)
    dropped_stub_count = 0
    dropped_stub_tris = 0
    if len(fo) > 0 and min_front_tris > 1:
        weld = weld_vertices(hair_piece["verts"])
        pnb = triangle_neighbours(fo, weld)
        comp, sizes = _connected_components(pnb)
        dropped_stub_count = int((sizes < min_front_tris).sum())
        dropped_stub_tris = int(sizes[sizes < min_front_tris].sum())
        fo = fo[sizes[comp] >= min_front_tris]

    front_mesh = {
        "verts": hair_piece["verts"].copy(),
        "uv": hair_piece["uv"].copy(),
        "vnormals": hair_piece["vnormals"].copy(),
        "faces": fo.copy(),
    }
    kept_skin_faces = (
        skin_mesh["faces"][keep_skin].copy() if len(keep_skin) > 0 else np.zeros((0, 3), dtype=skin_mesh["faces"].dtype)
    )
    tail_mesh = {
        "verts": skin_mesh["verts"].copy(),
        "uv": skin_mesh["uv"].copy(),
        "vnormals": skin_mesh["vnormals"].copy(),
        "faces": kept_skin_faces,
    }
    return BlendResult(
        front_mesh=front_mesh,
        tail_mesh=tail_mesh,
        kept_front_tris=len(fo),
        dropped_stub_count=dropped_stub_count,
        dropped_stub_tris=dropped_stub_tris,
        kept_tail_tris=len(kept_skin_faces),
    )


# --- H13: carry flow onto tail skin, tensor-smooth, and re-comb ------------------------------------------------------


def smooth_carried_flow(
    tail_mesh: dict[str, np.ndarray],
    flow: FlowResult,
    real_b: float,
    tex_size: int = SKIN_TEX_SIZE,
    *,
    rounds: int = CARRIED_FLOW_ROUNDS,
    neighbours: int = CARRIED_FLOW_NEIGHBOURS,
    fit: BaldFit | None = None,
) -> CarriedFlowResult:
    """Carry nearest old-hair flow onto each skin texel laid flat, then tensor-smooth across 12 nearest triangles."""
    faces = tail_mesh["faces"]
    n_tris = len(faces)
    if n_tris == 0 or len(flow.points_m) == 0:
        return CarriedFlowResult(
            points_m=np.zeros((0, 3), dtype=np.float64),
            normals=np.zeros((0, 3), dtype=np.float64),
            directions=np.zeros((0, 3), dtype=np.float64),
            tri_directions=np.zeros((n_tris, 3), dtype=np.float64),
            raw_tri_directions=np.zeros((n_tris, 3), dtype=np.float64),
            texel_coords=np.zeros((0, 2), dtype=np.int64),
            turn_deg=np.zeros(n_tris, dtype=np.float64),
        )

    nb_ = tex_size // 4
    t0 = faces[:, 0] // 3
    if (t0 >= nb_ * nb_).any():
        raise ValueError(f"tail triangle patch index exceeds {tex_size}px skin layout")
    bx, by = (t0 % nb_) * 4, (t0 // nb_) * 4

    verts = tail_mesh["verts"]
    if fit is None:
        p0, p1, p2 = (verts[faces[:, k]] * real_b for k in range(3))
    else:
        real_h = fit.real_b * fit.scale
        p0, p1, p2 = (((verts[faces[:, k]] - fit.translation) @ fit.rotation / max(fit.scale, 1e-9)) * real_h for k in range(3))

    fn = np.cross(p1 - p0, p2 - p0)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)

    pts, nrm, where = [], [], []
    for i in range(4):
        for j in range(4):
            u, v = (i - 0.5) / 2.5, (j - 0.5) / 2.5
            pts.append(p0 + u * (p1 - p0) + v * (p2 - p0))
            nrm.append(fn)
            where.append(np.stack([by + j, bx + i], axis=1))
    s_pts = np.vstack(pts).astype(np.float64)
    n_vec = np.vstack(nrm).astype(np.float64)
    tex_rc = np.vstack(where).astype(np.int64)

    _, jf = cKDTree(flow.points_m).query(s_pts, workers=_tree_workers(len(s_pts)))
    f = flow.directions[jf].copy()
    f -= (f * n_vec).sum(axis=1, keepdims=True) * n_vec
    f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)

    tensors = np.zeros((n_tris, 3, 3), dtype=np.float64)
    for b in range(16):
        fb = f[b * n_tris : (b + 1) * n_tris]
        tensors += np.einsum("ni,nj->nij", fb, fb)

    before = np.linalg.eigh(tensors)[1][:, :, 2]
    before -= (before * fn).sum(axis=1, keepdims=True) * fn
    before /= np.maximum(np.linalg.norm(before, axis=1, keepdims=True), 1e-9)

    if rounds > 0 and n_tris > 1:
        cen = (p0 + p1 + p2) / 3.0
        k_nb = min(neighbours, n_tris - 1)
        _, nbt = cKDTree(cen).query(cen, k=k_nb + 1, workers=_tree_workers(len(cen)))
        for _ in range(rounds):
            acc = np.zeros_like(tensors)
            for jn in range(k_nb + 1):
                acc += tensors[nbt[:, jn]]
            tensors = acc / (k_nb + 1)
        dt = np.linalg.eigh(tensors)[1][:, :, 2]
        dt -= (dt * fn).sum(axis=1, keepdims=True) * fn
        dt /= np.maximum(np.linalg.norm(dt, axis=1, keepdims=True), 1e-9)
        turn_deg = np.degrees(np.arccos(np.clip(np.abs((dt * before).sum(axis=1)), 0.0, 1.0)))
        f_out = np.tile(dt, (16, 1))
    else:
        dt = before
        turn_deg = np.zeros(n_tris, dtype=np.float64)
        f_out = f

    return CarriedFlowResult(
        points_m=s_pts,
        normals=n_vec,
        directions=f_out,
        tri_directions=dt,
        raw_tri_directions=before,
        texel_coords=tex_rc,
        turn_deg=turn_deg,
    )


def recomb_tail_skin(
    tail_mesh: dict[str, np.ndarray],
    skin_tex: np.ndarray,
    carried_flow: CarriedFlowResult | FlowResult,
    real_b: float | None = None,
    *,
    rounds: int = CARRIED_FLOW_ROUNDS,
    steps: int = RECOMB_STEPS,
    step_m: float = RECOMB_STEP_M,
    max_gap_m: float = RECOMB_MAX_GAP_M,
    fine_grain: float = RECOMB_FINE_GRAIN,
    clump_grain: float = RECOMB_CLUMP_GRAIN,
    seed: int = RECOMB_SEED,
    fit: BaldFit | None = None,
) -> RecombResult:
    """Re-comb the rebuilt tail skin texture along carried flow lines with fine strand and clump grain."""
    if isinstance(carried_flow, FlowResult):
        if real_b is None:
            raise ValueError("real_b is required when passing a raw FlowResult to recomb_tail_skin")
        cf = smooth_carried_flow(tail_mesh, carried_flow, real_b, tex_size=skin_tex.shape[0], rounds=rounds, fit=fit)
    else:
        cf = carried_flow

    stex2 = np.clip(skin_tex, 0.0, 1.0).copy()
    n_pts = len(cf.points_m)
    if n_pts == 0:
        return RecombResult(texture=stex2, carried_flow=cf, combed_texels=0, median_turn_deg=0.0, p90_turn_deg=0.0)

    col0 = stex2[cf.texel_coords[:, 0], cf.texel_coords[:, 1]].astype(np.float64)
    stree = cKDTree(cf.points_m)
    rng = np.random.default_rng(seed)
    n1 = rng.standard_normal(n_pts)
    n2 = rng.standard_normal(n_pts)
    k_clump = min(RECOMB_CLUMP_NEIGHBOURS + 1, n_pts)
    if k_clump > 1:
        _, nb = stree.query(cf.points_m, k=k_clump, workers=_tree_workers(n_pts))
        for _ in range(2):
            n2 = n2[nb].mean(axis=1)
    n2 /= max(float(n2.std()), 1e-9)

    combed, [acc_1, acc_2], acc_w = _comb_along_flow(
        cf.points_m, cf.directions, stree, col0, [n1, n2], steps, step_m, max_gap_m
    )
    g1 = acc_1 / np.sqrt(acc_w)
    g2 = acc_2 / acc_w
    g1 = (g1 - g1.mean()) / max(float(g1.std()), 1e-9)
    g2 = (g2 - g2.mean()) / max(float(g2.std()), 1e-9)
    out = np.clip(
        combed * (1.0 + fine_grain * np.clip(g1, -GRAIN_CLIP, GRAIN_CLIP) + clump_grain * np.clip(g2, -GRAIN_CLIP, GRAIN_CLIP))[:, None],
        0.0,
        1.0,
    )
    stex2[cf.texel_coords[:, 0], cf.texel_coords[:, 1]] = out
    med_turn = float(np.median(cf.turn_deg)) if len(cf.turn_deg) > 0 else 0.0
    p90_turn = float(np.percentile(cf.turn_deg, 90)) if len(cf.turn_deg) > 0 else 0.0
    return RecombResult(
        texture=stex2,
        carried_flow=cf,
        combed_texels=n_pts,
        median_turn_deg=med_turn,
        p90_turn_deg=p90_turn,
    )


# --- clean-up orchestration and export-compatible hair piece output ----------------------------------------------------


def _y_rotation(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _align_mesh_to_target(
    src_mesh: dict[str, np.ndarray],
    dst_mesh: dict[str, np.ndarray],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Coarse 4-yaw search + trimmed ICP aligning src_mesh onto dst_mesh -> (scale, rotation, translation)."""
    sv, dv = src_mesh["verts"], dst_mesh["verts"]
    s0 = float(np.ptp(dv[:, 1]) / max(float(np.ptp(sv[:, 1])), 1e-9))
    stride = max(1, len(sv) // 6000)
    pts = sv[::stride]
    dtree = cKDTree(dv)
    best: tuple[float, float, np.ndarray, np.ndarray] | None = None
    for yaw in (0.0, 90.0, 180.0, 270.0):
        r0 = _y_rotation(yaw)
        rp = pts @ r0.T
        t0 = np.array([
            np.median(dv[:, 0]) - s0 * np.median(rp[:, 0]),
            dv[:, 1].min() - s0 * (sv @ r0.T)[:, 1].min(),
            np.median(dv[:, 2]) - s0 * np.median(rp[:, 2]),
        ], dtype=np.float64)
        s, r_mat, t_vec, d_med = icp_fit(pts, dv, dtree, s0, r0, t0, iters=20, keep=0.8)
        if best is None or d_med < best[0]:
            best = (d_med, s, r_mat, t_vec)
    assert best is not None
    return best[1], best[2], best[3]


def _atlas_from_transformed_mesh(
    base_atlas: sp.Atlas,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> sp.Atlas:
    """Create a transformed Atlas copy without re-rasterising identical UV/face topology."""
    at = object.__new__(sp.Atlas)
    at.T = base_atlas.T
    at.cover = base_atlas.cover
    at.cover_ext = base_atlas.cover_ext
    at.shared = base_atlas.shared
    at.pitch_m = float(base_atlas.pitch_m) * float(scale)
    at.is_gut = base_atlas.is_gut
    at.src = base_atlas.src
    at.idx = base_atlas.idx
    at.pos = float(scale) * (base_atlas.pos @ rotation.T) + translation
    at.nrm = base_atlas.nrm @ rotation.T
    return at


def _build_updatable_atlas(mesh: dict[str, np.ndarray], t_size: int, gutter: int = sp.GUTTER_PX):
    """Build an sp.Atlas once and return a fast geometry refitter when only verts/vnormals change."""
    uvp = face.uv_pixels(mesh["uv"], t_size)
    f = mesh["faces"]
    ras = face.rasterise(uvp, np.zeros(len(uvp)), f, t_size)
    cover = ras["tri"] >= 0
    isl = np.flatnonzero(cover.ravel())
    tp = uvp[f]
    tri_px = 0.5 * np.abs(
        (tp[:, 1, 0] - tp[:, 0, 0]) * (tp[:, 2, 1] - tp[:, 0, 1])
        - (tp[:, 1, 1] - tp[:, 0, 1]) * (tp[:, 2, 0] - tp[:, 0, 0])
    ).sum()
    shared = float(max(0.0, 1.0 - isl.size / max(tri_px, 1.0)))

    tri_flat = ras["tri"].ravel() if (gutter > 0 and isl.size) else None
    f_hit = f[ras["tri"][cover]]
    b_hit = ras["bary"][cover]
    del ras

    g_info = None
    if gutter > 0 and isl.size and tri_flat is not None:
        src_img = np.where(cover, np.arange(t_size * t_size, dtype=np.int64).reshape(t_size, t_size), -1)
        gsrc = imaging.dilate(src_img, cover, gutter)
        del src_img
        gi = np.flatnonzero(((gsrc >= 0) & ~cover).ravel())
        if len(gi) > 0:
            srcflat = gsrc.ravel()[gi]
            t = tri_flat[srcflat]
            del gsrc, tri_flat
            p = np.stack([(gi % t_size) + 0.5, (gi // t_size) + 0.5], 1)
            tv_px = uvp[f[t]]
            d1, d2 = tv_px[:, 1] - tv_px[:, 0], tv_px[:, 2] - tv_px[:, 0]
            det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
            ok = np.abs(det) > 1e-9
            safe = np.where(ok, det, 1.0)
            rel = p - tv_px[:, 0]
            b1 = (rel[:, 0] * d2[:, 1] - rel[:, 1] * d2[:, 0]) / safe
            b2 = (d1[:, 0] * rel[:, 1] - d1[:, 1] * rel[:, 0]) / safe
            b0 = 1.0 - b1 - b2
            lut = np.full(t_size * t_size, -1, dtype=np.int64)
            lut[isl] = np.arange(isl.size)
            own = lut[srcflat]
            g_info = (gi, f[t], b0, b1, b2, ok, own)

    def _eval(m: dict[str, np.ndarray]) -> sp.Atlas:
        v, vn, mf = m["verts"], m["vnormals"], m["faces"]
        at = object.__new__(sp.Atlas)
        at.T = t_size
        at.cover = cover
        at.cover_ext = cover
        at.shared = shared
        area = 0.5 * np.linalg.norm(np.cross(v[mf[:, 1]] - v[mf[:, 0]], v[mf[:, 2]] - v[mf[:, 0]]), axis=1).sum()
        at.pitch_m = math.sqrt(area / max(isl.size, 1))
        pos = b_hit[:, 0:1] * v[f_hit[:, 0]] + b_hit[:, 1:2] * v[f_hit[:, 1]] + b_hit[:, 2:3] * v[f_hit[:, 2]]
        n = b_hit[:, 0:1] * vn[f_hit[:, 0]] + b_hit[:, 1:2] * vn[f_hit[:, 1]] + b_hit[:, 2:3] * vn[f_hit[:, 2]]
        nrm = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        at.is_gut = np.zeros(isl.size, dtype=bool)
        at.src = np.arange(isl.size)
        at.idx, at.pos, at.nrm = isl, pos, nrm
        if g_info is not None:
            gi, gf, b0, b1, b2, ok, own = g_info
            gpos = b0[:, None] * v[gf[:, 0]] + b1[:, None] * v[gf[:, 1]] + b2[:, None] * v[gf[:, 2]]
            gn = b0[:, None] * vn[gf[:, 0]] + b1[:, None] * vn[gf[:, 1]] + b2[:, None] * vn[gf[:, 2]]
            gn /= np.maximum(np.linalg.norm(gn, axis=1, keepdims=True), 1e-12)
            reach = sp.GUTTER_REACH_TEXELS * gutter * at.pitch_m
            keep = ok & (own >= 0) & (np.linalg.norm(gpos - pos[np.maximum(own, 0)], axis=1) <= reach)
            at.idx = np.concatenate([isl, gi[keep]])
            at.pos = np.concatenate([pos, gpos[keep]])
            at.nrm = np.concatenate([nrm, gn[keep]])
            at.is_gut = np.concatenate([at.is_gut, np.ones(int(keep.sum()), dtype=bool)])
            at.src = np.concatenate([at.src, own[keep]])
            ext = cover.copy().reshape(-1)
            ext[gi[keep]] = True
            at.cover_ext = ext.reshape(t_size, t_size)
        return at

    return _eval(mesh), _eval


def _transfer_paint_with_atlas(
    src_mesh: dict[str, np.ndarray],
    src_tex: np.ndarray,
    dst_mesh: dict[str, np.ndarray],
    t_size: int,
) -> tuple[np.ndarray, sp.Atlas]:
    """Sample src_tex onto dst_mesh's UV layout at t_size, returning (transferred_tex, dst_atlas)."""
    from PIL import Image  # noqa: PLC0415

    if src_tex.shape[0] > t_size:
        src_tex = face.resize(src_tex, t_size, Image.LANCZOS)
    s, r_mat, t_vec = _align_mesh_to_target(src_mesh, dst_mesh)
    aligned = {
        "verts": s * (src_mesh["verts"] @ r_mat.T) + t_vec,
        "faces": src_mesh["faces"],
        "uv": src_mesh["uv"],
        "vnormals": src_mesh["vnormals"] @ r_mat.T,
    }
    a_src = sp.Atlas(aligned, src_tex.shape[0])
    a_dst = sp.Atlas(dst_mesh, t_size)
    out = np.zeros((t_size, t_size, 3), dtype=np.float64)
    if len(a_src.pos) == 0 or len(a_dst.pos) == 0:
        return out, a_dst
    _, j = cKDTree(a_src.pos).query(a_dst.pos, workers=_tree_workers(len(a_dst.pos)))
    out.reshape(-1, 3)[a_dst.idx] = np.clip(src_tex.reshape(-1, 3)[a_src.idx[j]], 0.0, 1.0)
    return out, a_dst


def _transfer_paint_to_mesh(
    src_mesh: dict[str, np.ndarray],
    src_tex: np.ndarray,
    dst_mesh: dict[str, np.ndarray],
    t_size: int,
) -> np.ndarray:
    """Sample src_tex onto dst_mesh's UV layout by 3D proximity after rigid+scale alignment."""
    out, _ = _transfer_paint_with_atlas(src_mesh, src_tex, dst_mesh, t_size)
    return out


def _compact_mesh(mesh: dict[str, np.ndarray], role: np.ndarray | None = None) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Drop unreferenced vertices and remap faces to 0..k-1."""
    faces = np.asarray(mesh["faces"], dtype=np.int64)
    if len(faces) == 0:
        empty = {
            "verts": np.zeros((0, 3), dtype=np.float64),
            "uv": np.zeros((0, 2), dtype=np.float64),
            "vnormals": np.zeros((0, 3), dtype=np.float64),
            "faces": np.zeros((0, 3), dtype=np.int64),
        }
        return empty, np.zeros(0, dtype=np.int8)
    used, inv = np.unique(faces.reshape(-1), return_inverse=True)
    out = {
        "verts": np.asarray(mesh["verts"][used], dtype=np.float64),
        "uv": np.asarray(mesh["uv"][used], dtype=np.float64),
        "vnormals": np.asarray(mesh["vnormals"][used], dtype=np.float64),
        "faces": inv.reshape(-1, 3).astype(np.int64),
    }
    r = np.zeros(len(used), dtype=np.int8) if role is None else np.asarray(role[used], dtype=np.int8)
    return out, r


def _tail_candidate_tris(
    piece: dict[str, np.ndarray],
    bald_mesh: dict[str, np.ndarray],
    bald_frame: HeadFrame,
    real_b: float,
) -> int:
    """Count triangles behind the ears and off the head (H12 tail region)."""
    if len(piece["faces"]) == 0:
        return 0
    cen = piece["verts"][piece["faces"]].mean(axis=1)
    head_cen = np.array([bald_frame.centre[0], bald_frame.eye_y, bald_frame.centre[1]], dtype=np.float64)
    fdb = face_forward(bald_frame)
    ahead = (cen - head_cen) @ fdb / max(bald_frame.spacing, 1e-6)
    bv = bald_mesh["verts"]
    hp = bv[bv[:, 1] > head_cen[1] - 2.0 * bald_frame.spacing]
    if len(hp) == 0:
        hp = bv
    dist_m = cKDTree(hp).query(cen)[0] * real_b
    return int(((ahead < BLEND_SKIN_AHEAD_IOD) & (dist_m > BLEND_SKIN_HEAD_M)).sum())


def _resize_rgba(rgb: np.ndarray, alpha_u8: np.ndarray, size: int) -> np.ndarray:
    """Pack float RGB (0..1) + uint8 alpha into a (size, size, 4) uint8 array."""
    from PIL import Image  # noqa: PLC0415

    rgb_u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    rgba = np.dstack([rgb_u8, alpha_u8])
    if rgba.shape[0] == size and rgba.shape[1] == size:
        return rgba
    return np.asarray(Image.fromarray(rgba, "RGBA").resize((size, size), Image.LANCZOS), dtype=np.uint8)


def _pack_tail_patches(
    tail_mesh: dict[str, np.ndarray],
    patch_ids: np.ndarray,
    skin_tex: np.ndarray,
    min_quad_sz: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Pack kept tail triangles and their 4x4 skin patches into a square RGBA quadrant without cross-patch bleed."""
    k_tris = len(tail_mesh["faces"])
    quad_sz = max(64, int(min_quad_sz))
    if k_tris == 0:
        return np.zeros((quad_sz, quad_sz, 4), dtype=np.uint8), tail_mesh["uv"].copy(), quad_sz

    src_nb = skin_tex.shape[0] // 4
    sx = (patch_ids % src_nb) * 4
    sy = (patch_ids // src_nb) * 4
    off4 = np.arange(4, dtype=np.int64)
    patches_4 = skin_tex[sy[:, None, None] + off4[None, :, None], sx[:, None, None] + off4[None, None, :]]

    if k_tris <= (quad_sz // 4) ** 2:
        patch_px = 4
        patches = patches_4
        corners = ((0.5, 0.5), (3.0, 0.5), (0.5, 3.0))
    else:
        while k_tris > (quad_sz // 2) ** 2:
            quad_sz *= 2
        patch_px = 2
        patches = patches_4.reshape(k_tris, 2, 2, 2, 2, 3).mean(axis=(2, 4))
        corners = ((0.5, 0.5), (1.5, 0.5), (0.5, 1.5))

    fill_rgb = np.clip(np.round(patches.mean(axis=(0, 1, 2)) * 255.0), 0, 255).astype(np.uint8)
    quad_rgba = np.empty((quad_sz, quad_sz, 4), dtype=np.uint8)
    quad_rgba[..., :3] = fill_rgb
    quad_rgba[..., 3] = 255

    nb = quad_sz // patch_px
    t_i = np.arange(k_tris, dtype=np.int64)
    dx = (t_i % nb) * patch_px
    dy = (t_i // nb) * patch_px
    off_p = np.arange(patch_px, dtype=np.int64)
    quad_rgba[dy[:, None, None] + off_p[None, :, None], dx[:, None, None] + off_p[None, None, :], :3] = np.clip(
        np.round(patches * 255.0), 0, 255
    ).astype(np.uint8)

    probe = face.uv_pixels(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64), quad_sz)
    mx = np.stack([probe[1] - probe[0], probe[2] - probe[0]], axis=1)
    px = np.empty((k_tris, 3, 2), dtype=np.float64)
    for c_idx, (cx, cy) in enumerate(corners):
        px[:, c_idx, 0] = dx + cx
        px[:, c_idx, 1] = dy + cy
    tri_uv = np.linalg.solve(mx, (px.reshape(-1, 2) - probe[0]).T).T.reshape(k_tris, 3, 2)

    quad_uv = tail_mesh["uv"].copy()
    for c_idx in range(3):
        quad_uv[tail_mesh["faces"][:, c_idx]] = tri_uv[:, c_idx]
    return quad_rgba, quad_uv, quad_sz


def _patch_hair_cutout_glb(glb_path: Path, mat_name: str = "VGAC_Hair") -> None:
    """Ensure the hair material in a written GLB carries MASK alphaMode, cutoff 0.5, doubleSided and library extras."""
    from . import hairmat  # noqa: PLC0415

    gltf, bin_data = hairmat._read_glb(glb_path)
    changed = False
    for m in gltf.get("materials") or []:
        if m.get("name") == mat_name:
            m["alphaMode"] = "MASK"
            m["alphaCutoff"] = 0.5
            m["doubleSided"] = True
            m.setdefault("extras", {})["vgac_hair"] = "library"
            changed = True
    if changed:
        hairmat._write_glb(glb_path, gltf, bin_data)


def _write_hair_glbs(
    verts: np.ndarray,
    tris: np.ndarray,
    uv_verts: np.ndarray,
    vnormals: np.ndarray,
    hair_rgba_path: Path,
    bald_glb: Path,
    hair_glb_path: Path,
    with_hair_glb_path: Path,
) -> None:
    """Write standalone hair.glb and combined with_hair.glb with alpha-cutout VGAC_Hair material."""
    import trimesh  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    with Image.open(hair_rgba_path) as im:
        tex_img = im.convert("RGBA").copy()
    mat = trimesh.visual.material.PBRMaterial(
        name="VGAC_Hair",
        baseColorTexture=tex_img,
        alphaMode="MASK",
        alphaCutoff=0.5,
        doubleSided=True,
        roughnessFactor=0.55,
        metallicFactor=0.0,
    )
    hair_tm = trimesh.Trimesh(
        vertices=verts,
        faces=tris,
        vertex_normals=vnormals,
        visual=trimesh.visual.TextureVisuals(uv=uv_verts, material=mat),
        process=False,
    )
    hair_tm.export(str(hair_glb_path))
    _patch_hair_cutout_glb(hair_glb_path)

    loaded = trimesh.load(str(bald_glb), force="scene")
    scene = loaded if isinstance(loaded, trimesh.Scene) else trimesh.Scene({"body": loaded})
    scene.add_geometry(hair_tm, node_name="VGAC_Hair", geom_name="VGAC_Hair")
    scene.export(str(with_hair_glb_path))
    _patch_hair_cutout_glb(with_hair_glb_path)


def run_own_hair(
    haired_glb: Path | str,
    built_tex_path: Path | str,
    painted_tex_path: Path | str,
    bald_glb: Path | str,
    bald_tex_path: Path | str,
    out_dir: Path | str,
    *,
    haired_frame: HeadFrame | None = None,
    bald_frame: HeadFrame | None = None,
    head_views: Sequence[HeadViewObservation] = (),
    haired_painted_glb: Path | str | None = None,
    tex_size: int | None = None,
    include_tail_skin: bool = True,
    triangle_budget: int | None = DEFAULT_HAIR_BUDGET,
) -> dict[str, Any]:
    """Run the full own-hair pipeline on a haired + bald build pair and write library-compatible hair-piece files.

    Returns {ran: True, files: {...}, metrics: {...}} on success, or {ran: False, reason: ..., message: ...} when
    inputs are unusable or no hair region can be split. Pure CPU; safe to run via asyncio.to_thread.
    """
    from PIL import Image  # noqa: PLC0415
    from . import hairfit  # noqa: PLC0415

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    haired_mesh = face.load_mesh(haired_glb)
    bald_mesh = face.load_mesh(bald_glb)
    if haired_mesh is None or bald_mesh is None:
        return {
            "ran": False,
            "reason": "invalid_mesh",
            "message": "One of the 3D models has no texture layout or surface, so own hair was skipped.",
        }

    built_tex = face.read_rgb(built_tex_path)
    painted_raw = face.read_rgb(painted_tex_path)
    src_t_size = int(built_tex.shape[0])
    ship_tex = int(tex_size or min(max(src_t_size, 1024), 2048))
    # Work at ship_tex (<= 2048) for hair maps so 4096 builds avoid 4x wasted work before final export downscaling.
    t_size = min(src_t_size, ship_tex)
    if built_tex.shape[0] != t_size:
        built_tex = face.resize(built_tex, t_size, Image.LANCZOS)

    cached_haired_atlas: sp.Atlas | None = None
    if haired_painted_glb is not None:
        hp_mesh = face.load_mesh(haired_painted_glb)
        if hp_mesh is not None:
            painted_tex, cached_haired_atlas = _transfer_paint_with_atlas(hp_mesh, painted_raw, haired_mesh, t_size)
        else:
            painted_tex = built_tex.copy()
    elif painted_raw.shape[0] != t_size:
        painted_tex = face.resize(painted_raw, t_size, Image.LANCZOS)
    else:
        painted_tex = painted_raw
    del painted_raw

    if haired_frame is None:
        if bald_frame is None:
            return {
                "ran": False,
                "reason": "no_head_frame",
                "message": "The eyes on the head could not be located to place the hair piece.",
            }
        s_align, r_align, t_align = _align_mesh_to_target(haired_mesh, bald_mesh)
        inv_s = 1.0 / max(s_align, 1e-9)
        inv_r = r_align.T
        inv_t = -(inv_r @ t_align) * inv_s
        haired_frame = transform_frame(bald_frame, inv_s, inv_r, inv_t)

    if bald_frame is not None:
        dyaw = ((bald_frame.yaw_deg - haired_frame.yaw_deg + 180.0) % 360.0) - 180.0
        if abs(dyaw) > 15.0:
            r_y = _y_rotation(dyaw)
            haired_mesh = {
                **haired_mesh,
                "verts": haired_mesh["verts"] @ r_y.T,
                "vnormals": haired_mesh["vnormals"] @ r_y.T,
            }
            if cached_haired_atlas is not None:
                cached_haired_atlas = _atlas_from_transformed_mesh(
                    cached_haired_atlas, 1.0, r_y, np.zeros(3, dtype=np.float64),
                )
            haired_frame = transform_frame(haired_frame, 1.0, r_y, np.zeros(3, dtype=np.float64))

    split = split_hair(haired_mesh, built_tex, haired_frame, painted_tex=painted_tex)
    if not split.mask.any():
        return {
            "ran": False,
            "reason": "no_hair_found",
            "message": "No distinct hair region was found on the haired build to split off.",
        }

    fit = fit_to_bald(haired_mesh, split.mask, bald_mesh, haired_frame)
    placed_full = {
        "verts": fit.apply(haired_mesh["verts"]),
        "uv": haired_mesh["uv"],
        "vnormals": haired_mesh["vnormals"] @ fit.rotation.T,
        "faces": haired_mesh["faces"],
    }
    full_atlas = (
        _atlas_from_transformed_mesh(cached_haired_atlas, fit.scale, fit.rotation, fit.translation)
        if cached_haired_atlas is not None
        else sp.Atlas(placed_full, t_size)
    )
    del cached_haired_atlas
    op_res = build_opacity_map(placed_full, built_tex, painted_tex, split, fit.bald_frame, head_views, atlas=full_atlas)
    del built_tex
    col_res = colour_hair_from_paint(painted_tex, op_res, full_atlas, fit.bald_frame)
    del painted_tex, full_atlas

    piece, fans = extract_opaque_hair_mesh(haired_mesh, fit, bald_mesh, op_res, split, haired_frame)
    if len(fans["faces"]) > 0 and len(piece["faces"]) > 0:
        v_off = len(piece["verts"])
        piece = {
            "verts": np.vstack([piece["verts"], fans["verts"]]),
            "uv": np.vstack([piece["uv"], fans["uv"]]),
            "vnormals": np.vstack([piece["vnormals"], fans["vnormals"]]),
            "faces": np.vstack([piece["faces"], fans["faces"] + v_off]),
        }
    if len(piece["faces"]) == 0:
        return {
            "ran": False,
            "reason": "no_opaque_hair",
            "message": "No opaque hair surface remained after trimming clear edges.",
        }

    files: dict[str, Path] = {}
    piece_atlas, refit_piece_atlas = _build_updatable_atlas(piece, t_size)
    bald_tex = face.read_rgb(bald_tex_path)
    bald_atlas = sp.Atlas(bald_mesh, min(bald_tex.shape[0], SKIN_BALD_ATLAS_SIZE))
    lining = build_scalp_lining(
        bald_mesh, bald_tex, fit.bald_frame, piece, col_res.texture, op_res.opacity, fit.real_b,
        bald_atlas=bald_atlas, hair_atlas=piece_atlas,
    )
    del bald_tex
    lined_texels = int(lining.lined_count)
    lining_tris = int(lining.lining_tris)
    if lined_texels > 0:
        files["base_color"] = face.save_rgb(lining.bald_texture, out / "base_color.png")
    del lining

    flow = compute_hair_flow(piece, col_res.texture, op_res.opacity, fit.bald_frame, real=fit.real_b, atlas=piece_atlas)
    combed_tex, _grain = comb_hair(col_res.texture, op_res.opacity, flow, piece_atlas)
    del col_res
    piece_smooth, _moved = smooth_hair_shape(piece, bald_mesh, fit.real_b)
    piece_smooth_atlas = refit_piece_atlas(piece_smooth)
    unified_tex = unify_hair_colour(
        combed_tex, op_res.opacity, piece_smooth_atlas,
        pad_mask=op_res.pad_mask, pad_iy=op_res.pad_iy, pad_ix=op_res.pad_ix,
        ref_lab=op_res.hair_lab,
    )
    del combed_tex

    front_tris = int(len(piece_smooth["faces"]))
    tail_tris = 0
    tail_skin_used = False

    final_mesh, final_role = _compact_mesh(piece_smooth)
    final_rgba = _resize_rgba(unified_tex, op_res.opacity, ship_tex)

    tail_candidates = _tail_candidate_tris(piece_smooth, bald_mesh, fit.bald_frame, fit.real_b) if include_tail_skin else 0
    if include_tail_skin and tail_candidates >= max(50, SKIN_MIN_COMPONENT_TRIS // 2):
        max_tail_tris = None
        if triangle_budget is not None:
            empty_skin = {
                "verts": np.zeros((0, 3), dtype=np.float64),
                "uv": np.zeros((0, 2), dtype=np.float64),
                "vnormals": np.zeros((0, 3), dtype=np.float64),
                "faces": np.zeros((0, 3), dtype=np.int64),
            }
            est_front = blend_cap_and_tail_skin(
                piece_smooth, empty_skin, bald_mesh, fit.bald_frame, fit.real_b, bald_atlas=bald_atlas,
            ).kept_front_tris
            max_tail_tris = max(SKIN_MIN_COMPONENT_TRIS, int(triangle_budget) - est_front)
        skin_tex_sz = max(SKIN_TEX_SIZE, ship_tex)
        skin_res = rebuild_closed_hair_skin(
            piece_smooth, unified_tex, op_res.opacity, bald_mesh, fit.real_b,
            tex_size=skin_tex_sz, max_tris=max_tail_tris, hair_atlas=piece_smooth_atlas, bald_atlas=bald_atlas,
        )
        if len(skin_res.skin_mesh["faces"]) > 0:
            blend_res = blend_cap_and_tail_skin(
                piece_smooth, skin_res.skin_mesh, bald_mesh, fit.bald_frame, fit.real_b, bald_atlas=bald_atlas,
            )
            if blend_res.kept_tail_tris > 0:
                carried = smooth_carried_flow(blend_res.tail_mesh, flow, fit.real_b, tex_size=skin_res.texture.shape[0])
                recomb = recomb_tail_skin(blend_res.tail_mesh, skin_res.texture, carried, fit.real_b)
                tail_skin_used = True
                tail_tris = int(blend_res.kept_tail_tris)
                tail_patch_ids = blend_res.tail_mesh["faces"][:, 0] // 3
                front_mesh, f_role = _compact_mesh(blend_res.front_mesh)
                tail_mesh, t_role = _compact_mesh(
                    blend_res.tail_mesh, np.full(len(blend_res.tail_mesh["verts"]), 2, dtype=np.int8),
                )
                front_tris = int(len(front_mesh["faces"]))
                if front_tris > 0:
                    half = max(512, ship_tex // 2)
                    tail_rgba, tail_quad_uv, half = _pack_tail_patches(
                        tail_mesh, tail_patch_ids, recomb.texture, half,
                    )
                    combined_sz = half * 2
                    ship_tex = combined_sz
                    front_uv = front_mesh["uv"].copy()
                    front_uv[:, 0] = front_uv[:, 0] * 0.5
                    front_uv[:, 1] = 0.5 + front_uv[:, 1] * 0.5
                    tail_uv = tail_quad_uv.copy()
                    tail_uv[:, 0] = 0.5 + tail_uv[:, 0] * 0.5
                    tail_uv[:, 1] = 0.5 + tail_uv[:, 1] * 0.5
                    offset = len(front_mesh["verts"])
                    final_mesh = {
                        "verts": np.vstack([front_mesh["verts"], tail_mesh["verts"]]),
                        "uv": np.vstack([front_uv, tail_uv]),
                        "vnormals": np.vstack([front_mesh["vnormals"], tail_mesh["vnormals"]]),
                        "faces": np.vstack([front_mesh["faces"], tail_mesh["faces"] + offset]),
                    }
                    final_role = np.concatenate([f_role, t_role]).astype(np.int8)
                    final_rgba = np.zeros((combined_sz, combined_sz, 4), dtype=np.uint8)
                    final_rgba[:half, :half] = _resize_rgba(unified_tex, op_res.opacity, half)
                    final_rgba[:half, half:] = tail_rgba
                else:
                    tail_rgba, tail_quad_uv, ship_tex = _pack_tail_patches(
                        tail_mesh, tail_patch_ids, recomb.texture, ship_tex,
                    )
                    tail_mesh["uv"] = tail_quad_uv
                    final_mesh, final_role = tail_mesh, t_role
                    final_rgba = tail_rgba

    verts = final_mesh["verts"]
    tris = final_mesh["faces"]
    uv_verts = final_mesh["uv"]
    vnormals = final_mesh["vnormals"]
    if len(flow.points_m) > 0:
        _, jf = flow.tree.query(verts * fit.real_b, workers=_tree_workers(len(verts)))
        vflow = flow.directions[jf].astype(np.float32)
    else:
        vflow = np.tile(np.array([0.0, -1.0, 0.0], dtype=np.float32), (len(verts), 1))

    hair_base_path = out / "hair_base_color.png"
    Image.fromarray(final_rgba, "RGBA").save(hair_base_path, "PNG")
    files["hair_base_color"] = hair_base_path

    hair_normal_path = out / "hair_normal.png"
    Image.new("RGB", (64, 64), (128, 128, 255)).save(hair_normal_path, "PNG")
    files["hair_normal"] = hair_normal_path

    hair_rough_path = out / "hair_roughness.png"
    Image.new("L", (64, 64), int(round(hairfit.ROUGHNESS * 255))).save(hair_rough_path, "PNG")
    files["hair_roughness"] = hair_rough_path

    hair_npz_path = out / "hair_mesh.npz"
    np.savez_compressed(
        hair_npz_path,
        verts=verts.astype(np.float32),
        tris=tris.astype(np.int32),
        uv=uv_verts[tris].astype(np.float32),
        role=final_role.astype(np.int8),
        flow=vflow,
    )
    files["hair_mesh"] = hair_npz_path

    flow_error = None
    try:
        flow_png = hairfit._flow_png(hair_npz_path, ship_tex, out / "hair_flow.png")
        if flow_png is not None and flow_png.is_file():
            files["hair_flow"] = flow_png
    except Exception as ex:  # noqa: BLE001
        flow_error = str(ex)[:200]

    hair_glb_path = out / "hair.glb"
    with_hair_glb_path = out / "with_hair.glb"
    _write_hair_glbs(
        verts, tris, uv_verts, vnormals, hair_base_path, Path(bald_glb), hair_glb_path, with_hair_glb_path,
    )
    files["hair_glb"] = hair_glb_path
    files["with_hair_glb"] = with_hair_glb_path

    metrics: dict[str, Any] = {
        "ran": True,
        "split_tris": int(split.mask.sum()),
        "piece_tris": int(len(piece["faces"])),
        "hair_tris": int(len(tris)),
        "front_tris": int(front_tris),
        "tail_tris": int(tail_tris),
        "tail_skin_used": bool(tail_skin_used),
        "lined_texels": lined_texels,
        "lining_tris": lining_tris,
        "cleared_front_texels": int(op_res.cleared_front_count),
        "body_gap_mm": round(float(fit.body_gap_mm), 2),
        "face_gap_mm": round(float(fit.face_gap_mm), 2),
        "tex": int(ship_tex),
        "alpha": "cutout",
        "hair_alpha": "cutout",
        "two_sided": True,
    }
    if flow_error:
        metrics["flow_error"] = flow_error
    return {"ran": True, "files": files, "metrics": metrics}

