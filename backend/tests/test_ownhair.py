"""Tests for the standalone own-hair module (vgac/ownhair.py)."""

from __future__ import annotations

import numpy as np
import pytest

from vgac import colourmatch, face, headframe, ownhair, srcproject as sp


# --- synthetic mesh and texture builders -----------------------------------------------------------------------------


def _make_grid_patch(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    z_fn,
    uv_x: tuple[float, float] = (0.1, 0.9),
    uv_y: tuple[float, float] = (0.1, 0.9),
    *,
    flip_normals: bool = False,
) -> dict[str, np.ndarray]:
    """Build a triangulated rectangular UV patch in glTF coordinates."""
    nx, ny = len(x_vals), len(y_vals)
    gx, gy = np.meshgrid(x_vals, y_vals, indexing="xy")
    gz = z_fn(gx, gy)
    verts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1).astype(np.float64)

    ux = np.linspace(uv_x[0], uv_x[1], nx)
    uy = np.linspace(uv_y[0], uv_y[1], ny)
    gux, guy = np.meshgrid(ux, uy, indexing="xy")
    uv = np.stack([gux.ravel(), guy.ravel()], axis=1).astype(np.float64)

    faces = []
    for r in range(ny - 1):
        for c in range(nx - 1):
            i0 = r * nx + c
            i1 = i0 + 1
            i2 = i0 + nx
            i3 = i2 + 1
            if flip_normals:
                faces.append([i0, i2, i1])
                faces.append([i1, i2, i3])
            else:
                faces.append([i0, i1, i2])
                faces.append([i1, i3, i2])
    f_arr = np.asarray(faces, dtype=np.int64)
    return {
        "verts": verts,
        "faces": f_arr,
        "uv": uv,
        "vnormals": face.smooth_normals(verts, f_arr),
    }


def _merge_parts(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Concatenate disjoint mesh parts into one mesh dict and recompute seam-welded normals."""
    verts, faces, uvs = [], [], []
    offset = 0
    for p in parts:
        verts.append(p["verts"])
        uvs.append(p["uv"])
        faces.append(p["faces"] + offset)
        offset += len(p["verts"])
    v_all = np.vstack(verts)
    f_all = np.vstack(faces)
    return {
        "verts": v_all,
        "faces": f_all,
        "uv": np.vstack(uvs),
        "vnormals": face.smooth_normals(v_all, f_all),
    }


def _make_sphere_mesh(
    centre: tuple[float, float, float],
    radius: float,
    n_lat: int = 16,
    n_lon: int = 24,
    *,
    uv_rect: tuple[float, float, float, float] = (0.05, 0.95, 0.05, 0.95),
    scale_y: float = 1.0,
) -> dict[str, np.ndarray]:
    """Closed UV-sphere mesh with outward normals."""
    phis = np.linspace(0.08 * np.pi, 0.92 * np.pi, n_lat)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=True)
    gp, gt = np.meshgrid(phis, thetas, indexing="ij")
    x = centre[0] + radius * np.sin(gp) * np.sin(gt)
    y = centre[1] + radius * scale_y * np.cos(gp)
    z = centre[2] + radius * np.sin(gp) * np.cos(gt)
    verts = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1).astype(np.float64)

    u = np.linspace(uv_rect[0], uv_rect[1], n_lon)
    v = np.linspace(uv_rect[2], uv_rect[3], n_lat)
    gu, gv = np.meshgrid(u, v, indexing="xy")
    uv = np.stack([gu.ravel(), gv.ravel()], axis=1).astype(np.float64)

    faces = []
    for r in range(n_lat - 1):
        for c in range(n_lon - 1):
            i0 = r * n_lon + c
            i1 = i0 + 1
            i2 = i0 + n_lon
            i3 = i2 + 1
            faces.append([i0, i2, i1])
            faces.append([i1, i2, i3])
    f_arr = np.asarray(faces, dtype=np.int64)
    return {
        "verts": verts,
        "faces": f_arr,
        "uv": uv,
        "vnormals": face.smooth_normals(verts, f_arr),
    }


def _standard_frame() -> headframe.HeadFrame:
    # Eyes 6.4 cm apart at y = 1.60 m looking along +Z.
    eyes = np.array([[-0.032, 1.60, 0.0864], [0.032, 1.60, 0.0864]], dtype=np.float64)
    frame = headframe.head_frame(eyes, yaw_deg=0.0)
    assert frame is not None
    return frame


def _lab_to_rgb1(L: float, a: float, b: float) -> np.ndarray:
    return np.clip(colourmatch.from_lab(np.array([L, a, b], dtype=np.float64)), 0.0, 1.0)


# --- H1: split hair by builder colour with welded UV seams -------------------------------------------------------------


def _build_h1_character() -> tuple[dict[str, np.ndarray], np.ndarray, headframe.HeadFrame, slice]:
    """Head + torso + crown hair + hanging tail split by a UV seam (separate vertex indices, identical 3D coords)."""
    frame = _standard_frame()
    iod = frame.spacing
    cz = float(frame.centre[1])
    eye_y = frame.eye_y

    # Crown cap above eye_y - 2.8*iod (covering head), with a UV seam at y = eye_y - 2.8*iod (outside head_region).
    crown_y = np.linspace(eye_y - 2.8 * iod, eye_y + 1.8 * iod, 11)
    crown_x = np.linspace(-1.2 * iod, 1.2 * iod, 7)
    crown = _make_grid_patch(
        crown_x, crown_y,
        lambda x, y: cz - 1.5 * iod + 0.02 * (x ** 2),
        uv_x=(0.05, 0.45), uv_y=(0.55, 0.95),
    )

    # Hanging hair tail strictly below the head (y <= eye_y - 2.8*iod) sharing the exact seam edge y = eye_y - 2.8*iod,
    # but placed in a separate UV island so its vertices are NOT shared by index with `crown`.
    tail_y = np.linspace(eye_y - 6.0 * iod, eye_y - 2.8 * iod, 9)
    tail = _make_grid_patch(
        crown_x, tail_y,
        lambda x, y: cz - 1.5 * iod + 0.02 * (x ** 2),
        uv_x=(0.55, 0.95), uv_y=(0.55, 0.95),
    )

    # Face cheeks (+Z side of head) and upper torso chest + lower body (skin coloured).
    cheek_y = np.linspace(eye_y - 1.4 * iod, eye_y - 0.4 * iod, 5)
    cheek_x = np.linspace(-0.9 * iod, 0.9 * iod, 5)
    cheeks = _make_grid_patch(
        cheek_x, cheek_y,
        lambda x, y: np.full_like(x, cz + 1.5 * iod),
        uv_x=(0.05, 0.45), uv_y=(0.05, 0.45),
    )

    chest_y = np.linspace(eye_y - 4.4 * iod, eye_y - 3.3 * iod, 5)
    chest_x = np.linspace(-1.0 * iod, 1.0 * iod, 5)
    chest = _make_grid_patch(
        chest_x, chest_y,
        lambda x, y: np.full_like(x, cz + 1.0 * iod),
        uv_x=(0.55, 0.95), uv_y=(0.05, 0.45),
    )

    feet_y = np.linspace(0.0, 0.2, 3)
    feet = _make_grid_patch(
        np.linspace(-0.2, 0.2, 3), feet_y,
        lambda x, y: np.full_like(x, cz),
        uv_x=(0.55, 0.95), uv_y=(0.05, 0.45),
    )

    mesh = _merge_parts([crown, tail, cheeks, chest, feet])
    n_crown = len(crown["faces"])
    n_tail = len(tail["faces"])
    tail_slice = slice(n_crown, n_crown + n_tail)

    tex = np.zeros((128, 128, 3), dtype=np.float64)
    hair_rgb = _lab_to_rgb1(42.0, 12.0, 28.0)   # dark blonde/brown builder hair
    skin_rgb = _lab_to_rgb1(74.0, 12.0, 18.0)   # skin
    tex[:64, :] = hair_rgb    # top UV half (v in 0.5..1.0 -> rows 0..64)
    tex[64:, :] = skin_rgb    # bottom UV half (v in 0.0..0.5 -> rows 64..128)
    return mesh, tex, frame, tail_slice


def test_h1_splits_hair_across_welded_uv_seams_and_excludes_skin():
    mesh, tex, frame, tail_slice = _build_h1_character()
    split = ownhair.split_hair(mesh, tex, frame)

    # Crown and tail triangles are selected; cheeks, chest, and feet stay False.
    assert split.mask[:tail_slice.start].all()
    assert split.mask[tail_slice].all()
    assert not split.mask[tail_slice.stop:].any()


def test_h1_planted_bug_unwelded_seams_fail_to_grow_tail(monkeypatch):
    mesh, tex, frame, tail_slice = _build_h1_character()
    # Planted bug: disable position welding so UV seam vertices remain split.
    monkeypatch.setattr(ownhair, "weld_vertices", lambda verts, tol_frac=1e-5: np.arange(len(verts), dtype=np.int64))
    broken = ownhair.split_hair(mesh, tex, frame)
    assert not broken.mask[tail_slice].any()


def test_h1_dark_crevices_below_L22_are_not_marked_as_hair():
    mesh, tex, frame, tail_slice = _build_h1_character()
    # Paint the bottom of the tail near-black (L < 22) like an eye/crevice shadow.
    tex_dark = tex.copy()
    tex_dark[:20, 64:] = _lab_to_rgb1(10.0, 0.0, 0.0)
    split = ownhair.split_hair(mesh, tex_dark, frame)
    assert split.mask[tail_slice].sum() < (tail_slice.stop - tail_slice.start)


# --- H3: body-then-face fit and 5 mm push-out ------------------------------------------------------------------------


def test_h3_body_then_face_fit_handles_head_size_mismatch():
    frame = _standard_frame()
    iod = frame.spacing
    cz = float(frame.centre[1])

    # Build a synthetic humanoid: torso/legs below eye_y - 3.5*iod + head/face + hair.
    body = _make_sphere_mesh((0.0, 0.72, cz), 0.22, n_lat=14, n_lon=20, scale_y=3.0)
    face_shell = _make_sphere_mesh((0.0, frame.eye_y - 0.3 * iod, cz + 0.3 * iod), 1.8 * iod, n_lat=14, n_lon=20)
    hair_shell = _make_sphere_mesh((0.0, frame.eye_y + 0.2 * iod, cz - 0.4 * iod), 2.1 * iod, n_lat=10, n_lon=14)
    haired = _merge_parts([body, face_shell, hair_shell])
    n_body_v = len(body["verts"])
    n_face_v = len(face_shell["verts"])
    n_non_hair = len(body["faces"]) + len(face_shell["faces"])
    hair_mask = np.zeros(len(haired["faces"]), dtype=bool)
    hair_mask[n_non_hair:] = True

    # Bald build: global scale 1.05 + shift, plus the head is 8% larger relative to the body!
    angle = np.radians(12.0)
    rot_true = np.array([[np.cos(angle), 0.0, -np.sin(angle)], [0.0, 1.0, 0.0], [np.sin(angle), 0.0, np.cos(angle)]])
    shift_true = np.array([0.15, -0.05, 0.22])

    bald_body = _make_sphere_mesh((0.0, 0.72, cz), 0.22, n_lat=14, n_lon=20, scale_y=3.0)
    bald_face = _make_sphere_mesh((0.0, frame.eye_y - 0.3 * iod, cz + 0.3 * iod), 1.8 * iod * 1.08, n_lat=14, n_lon=20)
    bald = _merge_parts([bald_body, bald_face])
    bald["verts"] = 1.05 * (bald["verts"] @ rot_true.T) + shift_true
    bald["vnormals"] = face.smooth_normals(bald["verts"], bald["faces"])

    fit = ownhair.fit_to_bald(haired, hair_mask, bald, frame)
    # Face fit adapts to the 8% larger head (1.05 * 1.08 = 1.134) so face_gap_mm stays tiny.
    assert fit.scale == pytest.approx(1.05 * 1.08, abs=0.025)
    assert fit.face_gap_mm < 2.5

    # Compare against body-only fit (planted bug: skipping face refinement):
    from scipy.spatial import cKDTree

    btree = cKDTree(bald["verts"])
    rest_v = haired["verts"][np.unique(haired["faces"][~hair_mask])]
    body_pts = rest_v[rest_v[:, 1] < frame.eye_y - 3.5 * iod]
    s_b, r_b, t_b, _ = ownhair.icp_fit(body_pts, bald["verts"], btree, 1.05, np.eye(3), shift_true, iters=40, keep=0.8)
    face_pts = haired["verts"][n_body_v : n_body_v + n_face_v]
    d_body_only, _ = btree.query(s_b * (face_pts @ r_b.T) + t_b)
    body_only_mm = float(np.median(d_body_only)) * ownhair.real_scale(haired["verts"]) * 1000.0
    assert body_only_mm > 5.0
    assert fit.face_gap_mm < body_only_mm * 0.4


def test_h3_push_outside_head_enforces_5mm_clearance():
    bald = _make_sphere_mesh((0.0, 1.6, 0.0), 0.12, n_lat=20, n_lon=32)
    real_b = 1.0  # 1 mesh unit = 1 metre
    # Test vertices: one deep inside (-0.01 m), one too close (+0.002 m), one far outside (+0.025 m).
    verts = np.array([
        [0.0, 1.6, 0.12 - 0.010],
        [0.0, 1.6, 0.12 + 0.002],
        [0.0, 1.6, 0.12 + 0.025],
    ], dtype=np.float64)

    pushed_v, count = ownhair.push_outside_head(verts, bald, real_b)
    assert count == 2
    from scipy.spatial import cKDTree

    _, j = cKDTree(bald["verts"]).query(pushed_v)
    depths = ((pushed_v - bald["verts"][j]) * bald["vnormals"][j]).sum(axis=1)
    assert depths[0] == pytest.approx(ownhair.MIN_PUSH_M, abs=1e-4)
    assert depths[1] == pytest.approx(ownhair.MIN_PUSH_M, abs=1e-4)
    assert np.allclose(pushed_v[2], verts[2])

    # Planted-bug check: with push disabled, inside/close vertices fail the 5 mm clearance invariant.
    unpushed_depths = ((verts - bald["verts"][j]) * bald["vnormals"][j]).sum(axis=1)
    assert (unpushed_depths[:2] < ownhair.MIN_PUSH_M).all()


# --- H4 + H5: scalp map and hair-print lining ------------------------------------------------------------------------


def test_h4_h5_scalp_map_lines_scalp_darkens_20_percent_and_keeps_neck_skin():
    frame = _standard_frame()
    iod = frame.spacing
    cz = float(frame.centre[1])
    eye_y = frame.eye_y

    # Bald surface: scalp at top/back, neck below eye_y - 1.3*iod, face front below eye_y + 0.4*iod.
    # Use a back+top cylinder/patch spanning from neck up to crown.
    bald_back = _make_grid_patch(
        np.linspace(-1.0 * iod, 1.0 * iod, 11),
        np.linspace(eye_y - 2.2 * iod, eye_y + 1.8 * iod, 21),
        lambda x, y: np.full_like(x, cz - 1.4 * iod),
        uv_x=(0.05, 0.95), uv_y=(0.05, 0.95),
        flip_normals=True,
    )
    bald_tex = np.full((128, 128, 3), 0.75, dtype=np.float64)  # uniform skin tone

    # Hair covering BOTH the scalp AND hanging right over the neck!
    hair_over = _make_grid_patch(
        np.linspace(-1.0 * iod, 1.0 * iod, 11),
        np.linspace(eye_y - 2.2 * iod, eye_y + 1.8 * iod, 21),
        lambda x, y: np.full_like(x, cz - 1.4 * iod - 0.008),
        uv_x=(0.05, 0.95), uv_y=(0.05, 0.95),
        flip_normals=True,
    )
    hair_rgb = np.array([0.40, 0.25, 0.15], dtype=np.float64)
    hair_tex = np.full((128, 128, 3), hair_rgb, dtype=np.float64)
    opacity = np.full((128, 128), 255, dtype=np.uint8)
    real_b = 1.0

    res = ownhair.build_scalp_lining(bald_back, bald_tex, frame, hair_over, hair_tex, opacity, real_b)
    assert res.lined_count > 0 and res.lining_tris > 0

    ab = sp.Atlas(bald_back, 128)
    # Scalp texels at the back crown (hgt > 0.5) are lined at 0.8 * hair_rgb (20% darker).
    crown_px = ab.pos[:, 1] > eye_y + 0.5 * iod
    crown_cols = res.bald_texture.reshape(-1, 3)[ab.idx[crown_px]]
    assert np.allclose(crown_cols, 0.8 * hair_rgb, atol=0.02)

    # Neck texels below nape hairline (hgt < -1.3) stay skin, even though hair hangs 8 mm behind them.
    neck_px = ab.pos[:, 1] < eye_y - 1.3 * iod
    neck_cols = res.bald_texture.reshape(-1, 3)[ab.idx[neck_px]]
    assert np.allclose(neck_cols, 0.75, atol=1e-6)

    # Liner triangles are lifted outward by LINING_LIFT_M (2 mm) along bald normals.
    used_lv = np.unique(res.liner_mesh["faces"])
    lift = ((res.liner_mesh["verts"][used_lv] - bald_back["verts"][used_lv]) * bald_back["vnormals"][used_lv]).sum(axis=1)
    assert np.allclose(lift, ownhair.LINING_LIFT_M, atol=1e-6)


# --- H6: two-ring edge + texel-level alpha cutout --------------------------------------------------------------------


def test_h6_two_ring_alpha_cutout_face_clearing_and_4px_bleed():
    frame = _standard_frame()
    iod = frame.spacing
    cz = float(frame.centre[1])
    eye_y = frame.eye_y

    # Front-facing grid from chest up to crown, with a hair lock on the upper-left/centre and skin elsewhere.
    # Hair triangles sit at y >= eye_y + 0.5*iod (plus a front strand dropping to eye_y - 0.1*iod at x=0).
    x_vals = np.linspace(-1.5 * iod, 1.5 * iod, 13)
    y_vals = np.linspace(eye_y - 4.5 * iod, eye_y + 1.8 * iod, 25)
    mesh = _make_grid_patch(
        x_vals, y_vals,
        lambda x, y: np.full_like(x, cz + 1.6 * iod),
        uv_x=(0.15, 0.85), uv_y=(0.15, 0.85),
    )

    t_size = 128
    built_tex = np.full((t_size, t_size, 3), _lab_to_rgb1(72.0, 12.0, 18.0), dtype=np.float64)  # skin
    hair_b_rgb = _lab_to_rgb1(32.0, 10.0, 22.0)
    # Paint hair onto the top half of UV (y >= eye_y + 0.5*iod -> v >= 0.78, row <= 32) plus one front lock down to row 56.
    built_tex[:32, :] = hair_b_rgb
    built_tex[32:56, 54:74] = hair_b_rgb
    painted_tex = built_tex.copy()

    split = ownhair.split_hair(mesh, built_tex, frame)
    assert split.mask.any() and (~split.mask).any()

    # Render a head close-up where the front lock is painted as skin (face revealed by head picture).
    cam = face.Camera(target=np.array([frame.centre[0], eye_y, cz]), yaw_deg=0.0, scale=6.0 * iod, size=128)
    head_pic = sp.render_colour(sp.Raster(mesh, cam), np.full_like(painted_tex, _lab_to_rgb1(72.0, 12.0, 18.0)), bg=0.82)
    obs = ownhair.HeadViewObservation(camera=cam, image=head_pic)

    res = ownhair.build_opacity_map(mesh, built_tex, painted_tex, split, frame, head_views=[obs])
    assert res.piece_mask.sum() > split.mask.sum()
    assert res.cleared_front_count > 0

    # Verify 4-texel bleed outside the hair UV island (label == 0 within distance <= 4 gets non-zero opacity from opaque edge).
    assert (res.opacity[res.pad_mask] > 0).any()
    from scipy import ndimage

    dist_o = ndimage.distance_transform_edt(res.label == 0)
    far_outside = (res.label == 0) & (dist_o > 5.0)
    assert (res.opacity[far_outside] == 0).all()


# --- H7: paint transfer, non-hair fill, and 4-texel bleed ------------------------------------------------------------


def test_h7_transfers_painted_colour_fills_patches_and_bleeds_4_texels():
    frame = _standard_frame()
    iod = frame.spacing
    cz = float(frame.centre[1])
    eye_y = frame.eye_y

    # Hair mesh extending from crown (above eye_y + 0.5*iod) down below crown.
    mesh = _make_grid_patch(
        np.linspace(-1.2 * iod, 1.2 * iod, 13),
        np.linspace(eye_y - 2.5 * iod, eye_y + 1.8 * iod, 17),
        lambda x, y: np.full_like(x, cz - 1.4 * iod),
        uv_x=(0.2, 0.8), uv_y=(0.2, 0.8),
        flip_normals=True,
    )
    t_size = 128
    # Builder colour is blonde (would crush if shifted uniformly), finished paint is chestnut brown.
    built_tex = np.full((t_size, t_size, 3), _lab_to_rgb1(65.0, 5.0, 35.0), dtype=np.float64)
    brown_lab = np.array([28.0, 14.0, 20.0])
    brown_rgb = _lab_to_rgb1(*brown_lab)
    painted_tex = np.zeros((t_size, t_size, 3), dtype=np.float64)
    # UV rect (0.2, 0.8) maps to pixels [25.6..102.4]; fill strictly inside the rasterized island [26:102, 26:102].
    painted_tex[26:102, 26:102] = brown_rgb

    # Plant non-hair defects inside the opaque hair island:
    # 1. Pale skin patch (L = 68 > 55)
    painted_tex[30:38, 30:38] = _lab_to_rgb1(68.0, 12.0, 18.0)
    # 2. Olive patch (L = 44 > 38, b = brown_b + 20 > brown_b + 12)
    painted_tex[50:58, 30:38] = _lab_to_rgb1(44.0, -5.0, brown_lab[2] + 20.0)
    # 3. Below-crown bright patch (L = 38 > p90 + 6 = 34, y < eye_y + 0.5*iod -> lower UV rows ~70..95)
    painted_tex[80:88, 60:68] = _lab_to_rgb1(40.0, 12.0, 18.0)
    # 4. Uncoloured grey-blue inner-wall patch (low chroma, b < hair_b - 8)
    painted_tex[40:48, 70:78] = _lab_to_rgb1(35.0, 0.0, brown_lab[2] - 15.0)

    split = ownhair.HairSplit(
        mask=np.ones(len(mesh["faces"]), dtype=bool),
        hair_colour=face.to_lab(built_tex[:1, :1])[0, 0],
        face_colour=np.array([70.0, 10.0, 15.0]),
        body_colour=np.array([70.0, 10.0, 15.0]),
        neighbours=ownhair.triangle_neighbours(mesh["faces"], ownhair.weld_vertices(mesh["verts"])),
        weld=ownhair.weld_vertices(mesh["verts"]),
    )
    at = sp.Atlas(mesh, t_size)
    op_res = ownhair.build_opacity_map(mesh, built_tex, painted_tex, split, frame, atlas=at)
    col_res = ownhair.colour_hair_from_paint(painted_tex, op_res, at, frame)

    assert col_res.filled_count > 0
    # All four planted defects inside the island are replaced with chestnut brown.
    for r0, c0 in ((34, 34), (54, 34), (84, 64), (44, 74)):
        lab_out = face.to_lab(col_res.texture[r0:r0 + 1, c0:c0 + 1])[0, 0]
        assert np.linalg.norm(lab_out - brown_lab) < 5.0

    # 4-texel island bleed populated pad_mask with brown, while far outside stayed 0.
    assert np.allclose(col_res.texture[op_res.pad_mask], brown_rgb, atol=0.05)
    from scipy import ndimage

    far_out = (op_res.label == 0) & (ndimage.distance_transform_edt(op_res.label == 0) > 5.0)
    assert np.allclose(col_res.texture[far_out], 0.0)

    # Planted-bug check: with bleed_px=0, the border 1..4 px outside the island stays black (0.0).
    no_bleed = ownhair.colour_hair_from_paint(painted_tex, op_res, at, frame, bleed_px=0)
    assert np.allclose(no_bleed.texture[op_res.pad_mask], 0.0)


# --- H8: hair flow map and combing -----------------------------------------------------------------------------------


def test_h8_flow_and_combing_smear_along_strands():
    frame = _standard_frame()
    iod = frame.spacing
    cz = float(frame.centre[1])
    eye_y = frame.eye_y

    # Hair sheet hanging vertically from root (eye_y + 1.0*iod) down to (eye_y - 4.0*iod).
    mesh = _make_grid_patch(
        np.linspace(-1.0 * iod, 1.0 * iod, 25),
        np.linspace(eye_y - 4.0 * iod, eye_y + 1.0 * iod, 49),
        lambda x, y: np.full_like(x, cz - 1.4 * iod),
        uv_x=(0.1, 0.9), uv_y=(0.1, 0.9),
        flip_normals=True,
    )
    t_size = 128
    # Vertical stripes + a horizontal bright blotch across the middle rows.
    tex = np.full((t_size, t_size, 3), 0.25, dtype=np.float64)
    for col in range(10, 118, 8):
        tex[:, col:col + 4] = 0.45
    blotch_before = tex[62:66, 30:98].copy()
    tex[62:66, 30:98] = 0.85

    opacity = np.full((t_size, t_size), 255, dtype=np.uint8)
    at = sp.Atlas(mesh, t_size)
    flow = ownhair.compute_hair_flow(mesh, tex, opacity, frame, real=1.0, atlas=at)

    assert flow.root_mask.any() and (~flow.root_mask).any()
    assert flow.reached_mask.all()
    # Off the head roots, geodesic flow runs vertically downward (|y| dominant).
    off_root = ~flow.root_mask
    assert np.median(np.abs(flow.directions[off_root, 1])) > 0.85

    combed, grain = ownhair.comb_hair(tex, opacity, flow, at)
    assert len(grain) == len(flow.points_m)
    # Combing smears the horizontal blotch along the vertical flow, reducing its peak lightness.
    assert combed[64, 64, 0] < 0.72
    # Neighbours along the vertical flow (rows) correlate more tightly than across (cols).
    inner = combed[24:104, 24:104, 0]
    diff_along_flow = np.abs(np.diff(inner, axis=0)).mean()
    diff_across_flow = np.abs(np.diff(inner, axis=1)).mean()
    assert diff_along_flow < diff_across_flow * 0.6


# --- H10: Taubin smoothing with sliding open edges + one-hair-colour pull --------------------------------------------


def test_h10_taubin_smooths_without_shrinking_and_slides_open_edges():
    bald = _make_sphere_mesh((0.0, 1.6, 0.0), 0.10, n_lat=16, n_lon=24)
    real_b = 1.0

    # Hair sheet well off the head (z = -0.15) with a jagged boundary edge and an interior bump.
    xs = np.linspace(-0.08, 0.08, 17)
    ys = np.linspace(1.40, 1.60, 17)
    piece = _make_grid_patch(xs, ys, lambda x, y: np.full_like(x, -0.15), flip_normals=True)

    # Plant an interior spike at centre and a zig-zag wave along the bottom open edge (row 0).
    nx = len(xs)
    centre_idx = (len(ys) // 2) * nx + (nx // 2)
    piece["verts"][centre_idx, 2] -= 0.025
    bottom_edge = np.arange(nx)
    orig_y_bottom = float(piece["verts"][bottom_edge, 1].mean())
    piece["verts"][bottom_edge[1:-1:2], 1] -= 0.012
    piece["verts"][bottom_edge[2:-1:2], 1] += 0.012
    piece["vnormals"] = face.smooth_normals(piece["verts"], piece["faces"])

    smoothed, moved_m = ownhair.smooth_hair_shape(piece, bald, real_b)
    assert len(moved_m) > 0
    # Interior spike is smoothed down, while mean sheet position does not drift/shrink.
    assert abs(smoothed["verts"][centre_idx, 2] - (-0.15)) < 0.012
    # Bottom open edge straightens its zig-zag along Y without retracting inward toward Y > 1.40!
    bottom_y = smoothed["verts"][bottom_edge[1:-1], 1]
    assert np.std(bottom_y) < 0.004
    assert abs(float(bottom_y.mean()) - orig_y_bottom) < 0.002

    # Near-head vertices (< 12 mm) smooth less than off-head vertices, and push-out keeps >= 5 mm clearance.
    close_piece = _make_grid_patch(
        np.linspace(-0.04, 0.04, 9),
        np.linspace(1.56, 1.64, 9),
        lambda x, y: np.full_like(x, 0.095),  # slightly inside radius 0.10 sphere at z~0.10
    )
    close_smoothed, _ = ownhair.smooth_hair_shape(close_piece, bald, real_b)
    from scipy.spatial import cKDTree

    _, j = cKDTree(bald["verts"]).query(close_smoothed["verts"])
    depths = ((close_smoothed["verts"] - bald["verts"][j]) * bald["vnormals"][j]).sum(axis=1)
    assert depths.min() >= ownhair.MIN_PUSH_M - 5e-4


def test_h10_unify_hair_colour_pulls_chroma_and_highlights():
    mesh = _make_grid_patch(np.linspace(-0.1, 0.1, 9), np.linspace(1.4, 1.6, 9), lambda x, y: np.zeros_like(x))
    t_size = 64
    tex = np.zeros((t_size, t_size, 3), dtype=np.float64)
    # Fill island with varied chroma around median (L=35, a=10, b=15) plus bright highlight outliers (L=75).
    rng = np.random.default_rng(42)
    lab_in = np.zeros((t_size, t_size, 3), dtype=np.float64)
    lab_in[..., 0] = 35.0 + rng.uniform(-3.0, 3.0, (t_size, t_size))
    lab_in[..., 1] = 10.0 + rng.uniform(-12.0, 12.0, (t_size, t_size))
    lab_in[..., 2] = 15.0 + rng.uniform(-12.0, 12.0, (t_size, t_size))
    lab_in[:10, :10, 0] = 75.0
    tex = np.clip(colourmatch.from_lab(lab_in), 0.0, 1.0)
    opacity = np.full((t_size, t_size), 255, dtype=np.uint8)
    at = sp.Atlas(mesh, t_size)

    out = ownhair.unify_hair_colour(tex, opacity, at)
    lab_before = face.to_lab(tex.reshape(-1, 1, 3)[at.idx].reshape(1, -1, 3))[0]
    lab_after = face.to_lab(out.reshape(-1, 1, 3)[at.idx].reshape(1, -1, 3))[0]

    med_ab = np.median(lab_before[:, 1:], axis=0)
    spread_before = np.linalg.norm(lab_before[:, 1:] - med_ab, axis=1).mean()
    spread_after = np.linalg.norm(lab_after[:, 1:] - np.median(lab_after[:, 1:], axis=0), axis=1).mean()
    assert spread_after < spread_before * 0.35

    p90_before = float(np.percentile(lab_before[:, 0], 90))
    assert lab_after[:, 0].max() < lab_before[:, 0].max() - 15.0
    assert lab_after[:, 0].max() == pytest.approx(p90_before + 0.3 * (lab_before[:, 0].max() - p90_before), abs=1.5)


def test_no_h9_or_density_tatter_removal_built():
    names = " ".join(dir(ownhair)).lower()
    for forbidden in ("ribbon", "tatter", "strand_tip"):
        assert forbidden not in names


def test_extract_opaque_hair_mesh_drops_clear_tris_and_loose_bits():
    frame = _standard_frame()
    iod = frame.spacing
    cz = float(frame.centre[1])
    eye_y = frame.eye_y

    # Main hair sheet (>= 150 tris) + a small disconnected loose bit (8 tris) + a clear strip.
    main_patch = _make_grid_patch(
        np.linspace(-1.0 * iod, 1.0 * iod, 11),
        np.linspace(eye_y - 1.0 * iod, eye_y + 1.0 * iod, 11),
        lambda x, y: np.full_like(x, cz - 1.5 * iod),
        uv_x=(0.1, 0.45), uv_y=(0.55, 0.9),
    )  # 200 tris
    loose_bit = _make_grid_patch(
        np.linspace(1.5 * iod, 1.8 * iod, 3),
        np.linspace(eye_y - 0.5 * iod, eye_y, 3),
        lambda x, y: np.full_like(x, cz - 1.5 * iod),
        uv_x=(0.55, 0.65), uv_y=(0.55, 0.65),
    )  # 8 tris
    clear_patch = _make_grid_patch(
        np.linspace(-0.5 * iod, 0.5 * iod, 3),
        np.linspace(eye_y - 2.0 * iod, eye_y - 1.5 * iod, 3),
        lambda x, y: np.full_like(x, cz - 1.5 * iod),
        uv_x=(0.55, 0.85), uv_y=(0.1, 0.3),
    )  # 8 tris in clear UV region
    haired = _merge_parts([main_patch, loose_bit, clear_patch])
    bald = _make_sphere_mesh((0.0, eye_y, cz), 0.08, n_lat=10, n_lon=12)

    t_size = 128
    opacity = np.zeros((t_size, t_size), dtype=np.uint8)
    opacity[:64, :] = 255  # top UV half opaque (main + loose_bit), bottom UV half clear (clear_patch)
    label = (opacity > 0).astype(np.uint8)
    split = ownhair.HairSplit(
        mask=np.ones(len(haired["faces"]), dtype=bool),
        hair_colour=np.array([30.0, 10.0, 15.0]),
        face_colour=np.array([70.0, 10.0, 15.0]),
        body_colour=np.array([70.0, 10.0, 15.0]),
        neighbours=ownhair.triangle_neighbours(haired["faces"], ownhair.weld_vertices(haired["verts"])),
        weld=ownhair.weld_vertices(haired["verts"]),
    )
    op_res = ownhair.OpacityResult(
        opacity=opacity,
        label=label,
        piece_mask=np.ones(len(haired["faces"]), dtype=bool),
        rim_mask=np.zeros(len(haired["faces"]), dtype=bool),
        pad_mask=np.zeros((t_size, t_size), dtype=bool),
        pad_iy=np.zeros((t_size, t_size), dtype=np.int64),
        pad_ix=np.zeros((t_size, t_size), dtype=np.int64),
        hair_lab=np.array([30.0, 10.0, 15.0]),
        cleared_front_count=0,
    )
    fit = ownhair.BaldFit(
        scale=1.0,
        rotation=np.eye(3),
        translation=np.zeros(3),
        bald_frame=frame,
        real_b=1.0,
        body_gap_mm=0.0,
        face_gap_mm=0.0,
    )
    piece, _ = ownhair.extract_opaque_hair_mesh(haired, fit, bald, op_res, split, frame)
    assert len(piece["faces"]) == len(main_patch["faces"])


# --- H11 + H12 + H13: closed tail skin, cap/tail blend, and tensor-smoothed re-comb -----------------------------------


def test_h11_closed_skin_closes_slit_and_drops_head_faces():
    from scipy.spatial import cKDTree

    frame = _standard_frame()
    cz = float(frame.centre[1])
    eye_y = frame.eye_y

    bald = _make_sphere_mesh((0.0, eye_y, cz), 0.10, n_lat=14, n_lon=20)
    ys = np.linspace(eye_y - 0.22, eye_y + 0.02, 17)
    # Two lobes separated by an 8 mm vertical slit around x = 0 (within 2-cell 3 mm closing = 12 mm).
    left_lobe = _make_grid_patch(
        np.linspace(-0.048, -0.004, 11),
        ys,
        lambda x, y: cz - 0.108 - 0.032 * np.clip((eye_y - y) / 0.22, 0.0, 1.0),
        uv_x=(0.05, 0.45), uv_y=(0.10, 0.90),
        flip_normals=True,
    )
    right_lobe = _make_grid_patch(
        np.linspace(0.004, 0.048, 11),
        ys,
        lambda x, y: cz - 0.108 - 0.032 * np.clip((eye_y - y) / 0.22, 0.0, 1.0),
        uv_x=(0.55, 0.95), uv_y=(0.10, 0.90),
        flip_normals=True,
    )
    hair = _merge_parts([left_lobe, right_lobe])

    t_size = 128
    tex = np.zeros((t_size, t_size, 3), dtype=np.float64)
    tex[:, :64] = np.array([0.36, 0.22, 0.14])
    tex[:, 64:] = np.array([0.44, 0.28, 0.18])
    opacity = np.full((t_size, t_size), 255, dtype=np.uint8)

    res = ownhair.rebuild_closed_hair_skin(
        hair,
        tex,
        opacity,
        bald,
        real_b=1.0,
        tex_size=1024,
        bald_atlas=sp.Atlas(bald, 256),
    )

    assert res.closed_added_cells > 0
    assert len(res.skin_mesh["faces"]) >= 400
    assert res.skin_mesh["verts"].shape[0] == 3 * len(res.skin_mesh["faces"])

    # The 8 mm slit along x = 0 is bridged by the closed skin surface.
    slit_probe = np.array([[0.0, eye_y - 0.11, cz - 0.124]], dtype=np.float64)
    d_slit, _ = cKDTree(res.skin_mesh["verts"]).query(slit_probe)
    assert float(d_slit[0]) < 0.008

    # Head faces were dropped and remaining skin stays clear of the bald head.
    ab = sp.Atlas(bald, 256)
    _, j_head = cKDTree(ab.pos).query(res.skin_mesh["verts"])
    depths = ((res.skin_mesh["verts"] - ab.pos[j_head]) * ab.nrm[j_head]).sum(axis=1)
    assert depths.min() >= 0.002

    # Nearest-hair colour was transferred onto the skin texture patches.
    assert res.texture.max() > 0.30


def test_h12_blend_keeps_face_locks_h10_and_uses_closed_skin_for_tail():
    frame = _standard_frame()
    iod = frame.spacing
    cz = float(frame.centre[1])
    eye_y = frame.eye_y

    bald = _make_sphere_mesh((0.0, eye_y, cz), 1.6 * iod, n_lat=14, n_lon=20)
    # Main cap / face-lock piece in front (ahead = +0.5*iod > -0.6*iod, >= 300 tris).
    front_cap = _make_grid_patch(
        np.linspace(-1.4 * iod, 1.4 * iod, 15),
        np.linspace(eye_y - 1.4 * iod, eye_y + 1.4 * iod, 15),
        lambda x, y: np.full_like(x, cz + 0.5 * iod),
    )
    # Old off-head tail strictly behind -0.6*iod and > 2 cm from head.
    old_tail = _make_grid_patch(
        np.linspace(-0.9 * iod, 0.9 * iod, 7),
        np.linspace(eye_y - 4.8 * iod, eye_y - 2.2 * iod, 7),
        lambda x, y: np.full_like(x, cz - 2.4 * iod),
        flip_normals=True,
    )
    # Small disconnected stub (< 300 tris) within the keep-old ahead zone.
    stub = _make_grid_patch(
        np.linspace(1.8 * iod, 2.0 * iod, 3),
        np.linspace(eye_y - 0.3 * iod, eye_y + 0.3 * iod, 3),
        lambda x, y: np.full_like(x, cz - 0.4 * iod),
    )
    hair_piece = _merge_parts([front_cap, old_tail, stub])

    # Skin mesh with front piece (dropped), near-head piece < 12 mm (dropped), and behind-ear off-head tail (kept).
    skin_front = _make_grid_patch(
        np.linspace(-0.6 * iod, 0.6 * iod, 5),
        np.linspace(eye_y - 0.6 * iod, eye_y + 0.6 * iod, 5),
        lambda x, y: np.full_like(x, cz + 0.5 * iod),
    )
    skin_near_head = _make_grid_patch(
        np.linspace(-0.2 * iod, 0.2 * iod, 5),
        np.linspace(eye_y - 0.2 * iod, eye_y + 0.2 * iod, 5),
        lambda x, y: np.full_like(x, cz - 1.68 * iod),
        flip_normals=True,
    )
    skin_tail = _make_grid_patch(
        np.linspace(-0.8 * iod, 0.8 * iod, 5),
        np.linspace(eye_y - 4.8 * iod, eye_y - 2.2 * iod, 5),
        lambda x, y: np.full_like(x, cz - 2.4 * iod),
        flip_normals=True,
    )
    skin_merged = _merge_parts([skin_front, skin_near_head, skin_tail])
    # Convert skin_merged to H11's unshared per-triangle vertex layout.
    sf = skin_merged["faces"]
    skin_mesh = {
        "verts": skin_merged["verts"][sf.reshape(-1)],
        "uv": skin_merged["uv"][sf.reshape(-1)],
        "vnormals": skin_merged["vnormals"][sf.reshape(-1)],
        "faces": np.arange(3 * len(sf), dtype=np.int64).reshape(-1, 3),
    }

    res = ownhair.blend_cap_and_tail_skin(
        hair_piece,
        skin_mesh,
        bald,
        frame,
        real_b=1.0,
        bald_atlas=sp.Atlas(bald, 256),
    )

    assert res.kept_front_tris == len(front_cap["faces"])
    assert res.dropped_stub_count >= 1
    assert res.kept_tail_tris == len(skin_tail["faces"])
    # All kept tail faces lie behind -0.3 * iod and away from the head.
    tail_cen = res.tail_mesh["verts"][res.tail_mesh["faces"]].mean(axis=1)
    assert (tail_cen[:, 2] < cz - 0.3 * iod).all()


def test_h13_tensor_smoothing_reduces_chevron_variance_and_recombs_tail():
    from scipy.spatial import cKDTree

    grid = _make_grid_patch(
        np.linspace(-0.08, 0.08, 16),
        np.linspace(1.30, 1.50, 16),
        lambda x, y: np.full_like(x, -0.14),
        flip_normals=True,
    )
    gf = grid["faces"]
    n_tris = len(gf)
    tail_mesh = {
        "verts": grid["verts"][gf.reshape(-1)],
        "uv": grid["uv"][gf.reshape(-1)],
        "vnormals": grid["vnormals"][gf.reshape(-1)],
        "faces": np.arange(3 * n_tris, dtype=np.int64).reshape(-1, 3),
    }

    tex_size = 256
    nb_ = tex_size // 4
    stex = np.zeros((tex_size, tex_size, 3), dtype=np.float64)
    tri_cen = tail_mesh["verts"][tail_mesh["faces"]].mean(axis=1)
    t_idx = np.arange(n_tris)
    bx, by = (t_idx % nb_) * 4, (t_idx // nb_) * 4
    upper = tri_cen[:, 1] > 1.40
    for i in range(4):
        for j in range(4):
            stex[by[upper] + j, bx[upper] + i] = np.array([0.70, 0.45, 0.25])
            stex[by[~upper] + j, bx[~upper] + i] = np.array([0.22, 0.14, 0.09])

    # Old-hair flow with a sharp chevron seam along x = 0.
    pts = grid["verts"].copy()
    dirs = np.where(
        (pts[:, 0] < 0.0)[:, None],
        np.array([[0.6, -0.8, 0.0]]),
        np.array([[-0.6, -0.8, 0.0]]),
    )
    flow = ownhair.FlowResult(
        texel_indices=np.arange(len(pts), dtype=np.int64),
        points_m=pts,
        normals=np.tile(np.array([0.0, 0.0, -1.0]), (len(pts), 1)),
        directions=dirs,
        certainty=np.ones(len(pts), dtype=np.float64),
        root_mask=np.zeros(len(pts), dtype=bool),
        reached_mask=np.ones(len(pts), dtype=bool),
        tree=cKDTree(pts),
        neighbours=np.zeros((len(pts), 0), dtype=np.int64),
    )

    cf0 = ownhair.smooth_carried_flow(tail_mesh, flow, real_b=1.0, tex_size=tex_size, rounds=0)
    cf40 = ownhair.smooth_carried_flow(tail_mesh, flow, real_b=1.0, tex_size=tex_size, rounds=40)

    _, nbt = cKDTree(tri_cen).query(tri_cen, k=5)
    jump0 = float((1.0 - np.abs((cf0.tri_directions[:, None, :] * cf0.tri_directions[nbt[:, 1:]]).sum(axis=2))).mean())
    jump40 = float((1.0 - np.abs((cf40.tri_directions[:, None, :] * cf40.tri_directions[nbt[:, 1:]]).sum(axis=2))).mean())
    assert jump40 < jump0 * 0.5
    assert cf40.turn_deg.max() > 5.0
    assert np.allclose(np.linalg.norm(cf40.directions, axis=1), 1.0, atol=1e-6)
    assert np.max(np.abs((cf40.directions * cf40.normals).sum(axis=1))) < 1e-6

    recomb = ownhair.recomb_tail_skin(tail_mesh, stex, cf40, real_b=1.0)
    assert recomb.combed_texels == 16 * n_tris
    assert np.isfinite(recomb.texture).all()
    assert 0.0 <= recomb.texture.min() and recomb.texture.max() <= 1.0
    rc = cf40.texel_coords
    assert np.std(recomb.texture[rc[:, 0], rc[:, 1]] - stex[rc[:, 0], rc[:, 1]]) > 0.01

    recomb_direct = ownhair.recomb_tail_skin(tail_mesh, stex, flow, real_b=1.0)
    assert np.allclose(recomb_direct.texture, recomb.texture)


def test_h11_dense_closed_skin_over_65536_tris_steps_atlas_and_packs_cleanly(monkeypatch, tmp_path):
    """Closed skin exceeding 65,536 triangles (1024px 4x4 patch cap) steps up cleanly without seam bleed."""
    from pathlib import Path

    from PIL import Image
    import trimesh

    frame = _standard_frame()
    cz = float(frame.centre[1])
    eye_y = frame.eye_y

    bald_head = _make_sphere_mesh((0.0, eye_y, cz), 0.10, n_lat=12, n_lon=16, uv_rect=(0.05, 0.45, 0.05, 0.95))
    bald_torso = _make_sphere_mesh((0.0, 1.10, cz), 0.20, n_lat=10, n_lon=14, uv_rect=(0.55, 0.95, 0.05, 0.45), scale_y=2.0)
    bald = _merge_parts([bald_head, bald_torso])

    hair_cap = _make_sphere_mesh((0.0, eye_y + 0.04, cz + 0.01), 0.11, n_lat=12, n_lon=16, uv_rect=(0.55, 0.95, 0.76, 0.95))
    hair_tail = _make_grid_patch(
        np.linspace(-0.08, 0.08, 20),
        np.linspace(eye_y - 0.25, eye_y + 0.04, 24),
        lambda x, y: np.full_like(x, cz - 0.135),
        uv_x=(0.55, 0.95),
        uv_y=(0.55, 0.74),
        flip_normals=True,
    )
    haired = _merge_parts([bald_head, bald_torso, hair_cap, hair_tail])

    t_size = 128
    skin_rgb = _lab_to_rgb1(74.0, 12.0, 18.0)
    torso_rgb = np.array([0.25, 0.35, 0.70], dtype=np.float64)
    hair_rgb = _lab_to_rgb1(42.0, 12.0, 28.0)

    def _make_tex(hair_c: np.ndarray) -> np.ndarray:
        tex = np.zeros((t_size, t_size, 3), dtype=np.float64)
        tex[:, : t_size // 2] = skin_rgb
        tex[t_size // 2 :, t_size // 2 :] = torso_rgb
        tex[: t_size // 2, t_size // 2 :] = hair_c
        return tex

    bald_tex = _make_tex(skin_rgb)
    built_tex = _make_tex(hair_rgb)

    dense_patch = _make_grid_patch(
        np.linspace(-0.07, 0.07, 210),
        np.linspace(eye_y - 0.23, eye_y - 0.06, 210),
        lambda x, y: np.full_like(x, cz - 0.135),
        flip_normals=True,
    )
    assert len(dense_patch["faces"]) == 87362  # > 65,536 patches in 1024px

    monkeypatch.setattr(
        ownhair,
        "_extract_voxel_surface",
        lambda closed, lo, h: (dense_patch["verts"].copy(), dense_patch["faces"].copy()),
    )

    skin_res = ownhair.rebuild_closed_hair_skin(
        hair_tail,
        built_tex,
        np.full((t_size, t_size), 255, dtype=np.uint8),
        bald,
        real_b=1.0,
        tex_size=1024,
        bald_atlas=sp.Atlas(bald, 128),
    )
    assert len(skin_res.skin_mesh["faces"]) > 65536
    assert skin_res.texture.shape == (2048, 2048, 3)

    def _save_glb(mesh_d: dict[str, np.ndarray], tex_rgb: np.ndarray, path: Path) -> Path:
        img = Image.fromarray(np.clip(np.round(tex_rgb * 255.0), 0, 255).astype(np.uint8), "RGB")
        mat = trimesh.visual.material.PBRMaterial(baseColorTexture=img, roughnessFactor=0.8, metallicFactor=0.0)
        trimesh.Trimesh(
            vertices=mesh_d["verts"],
            faces=mesh_d["faces"],
            vertex_normals=mesh_d["vnormals"],
            visual=trimesh.visual.TextureVisuals(uv=mesh_d["uv"], material=mat),
            process=False,
        ).export(str(path))
        return path

    haired_glb = _save_glb(haired, built_tex, tmp_path / "haired.glb")
    bald_glb = _save_glb(bald, bald_tex, tmp_path / "bald.glb")
    built_png = face.save_rgb(built_tex, tmp_path / "built.png")
    bald_png = face.save_rgb(bald_tex, tmp_path / "bald.png")

    orig_flow = ownhair.smooth_carried_flow
    orig_recomb = ownhair.recomb_tail_skin
    monkeypatch.setattr(
        ownhair,
        "smooth_carried_flow",
        lambda tail_mesh, flow, real_b, tex_size=ownhair.SKIN_TEX_SIZE, **kw: orig_flow(
            tail_mesh, flow, real_b, tex_size=tex_size, rounds=1, **kw
        ),
    )
    monkeypatch.setattr(
        ownhair,
        "recomb_tail_skin",
        lambda tail_mesh, skin_tex, carried_flow, real_b=None, **kw: orig_recomb(
            tail_mesh, skin_tex, carried_flow, real_b, steps=1, **kw
        ),
    )

    res = ownhair.run_own_hair(
        haired_glb,
        built_png,
        built_png,
        bald_glb,
        bald_png,
        tmp_path / "out",
        haired_frame=frame,
        bald_frame=frame,
        tex_size=1024,
        triangle_budget=None,
    )
    assert res["ran"] is True
    assert res["metrics"]["tail_skin_used"] is True
    assert res["metrics"]["front_tris"] > 0
    assert res["metrics"]["tail_tris"] > 65536
    assert res["metrics"]["tex"] == 2048

    with Image.open(res["files"]["hair_base_color"]) as him:
        rgba = np.asarray(him.convert("RGBA"), dtype=np.float64) / 255.0
    assert rgba.shape[:2] == (2048, 2048)

    npz = np.load(res["files"]["hair_mesh"])
    tail_mask = npz["role"][npz["tris"][:, 0]] == 2
    tail_uv = npz["uv"][tail_mask].reshape(-1, 2)
    px = face.uv_pixels(tail_uv, rgba.shape[0])
    sampled = face.sample(rgba, px[:, 0], px[:, 1])
    assert float(sampled[..., 3].min()) == pytest.approx(1.0, abs=1e-3)
    assert float(sampled[..., :3].min()) > 0.05


# --- PL-412: temple cap recovery, cheek skin clear, dark-brown preservation, and triangle budget ---------------------


def test_pl412_temple_cap_recovery_and_cheek_skin_clear():
    frame = _standard_frame()
    iod = frame.spacing
    cz = float(frame.centre[1])
    eye_y = frame.eye_y

    # Right-temple patch (x < -0.5*iod, ahead < 0.8*iod, y > eye_y + 0.2*iod) plus crown, face cheeks, and cheek lock.
    crown = _make_grid_patch(
        np.linspace(-1.2 * iod, 1.2 * iod, 9),
        np.linspace(eye_y + 0.9 * iod, eye_y + 1.8 * iod, 7),
        lambda x, y: np.full_like(x, cz),
        uv_x=(0.05, 0.45), uv_y=(0.55, 0.95),
    )
    temple = _make_grid_patch(
        np.linspace(-1.4 * iod, -0.8 * iod, 7),
        np.linspace(eye_y + 0.2 * iod, eye_y + 0.9 * iod, 7),
        lambda x, y: np.full_like(x, cz - 0.2 * iod),
        uv_x=(0.55, 0.95), uv_y=(0.55, 0.95),
    )
    cheeks = _make_grid_patch(
        np.linspace(-0.9 * iod, 0.9 * iod, 7),
        np.linspace(eye_y - 1.4 * iod, eye_y - 0.4 * iod, 7),
        lambda x, y: np.full_like(x, cz + 1.5 * iod),
        uv_x=(0.05, 0.45), uv_y=(0.05, 0.45),
    )
    # Front cheek lock with built hair colour across the whole patch, but skin painted over bottom half.
    cheek_lock = _make_grid_patch(
        np.linspace(-1.1 * iod, -0.5 * iod, 7),
        np.linspace(eye_y - 1.0 * iod, eye_y + 0.2 * iod, 9),
        lambda x, y: np.full_like(x, cz + 1.2 * iod),
        uv_x=(0.55, 0.95), uv_y=(0.05, 0.45),
    )
    mesh = _merge_parts([crown, temple, cheeks, cheek_lock])
    n_crown = len(crown["faces"])
    n_temple = len(temple["faces"])
    temple_sl = slice(n_crown, n_crown + n_temple)

    t_size = 128
    hair_b = _lab_to_rgb1(42.0, 6.0, 22.0)
    skin_rgb = _lab_to_rgb1(70.0, 12.0, 20.0)
    glare_rgb = _lab_to_rgb1(62.0, 8.0, 20.0)  # closer to skin than hair_b in built_tex
    dark_hair = _lab_to_rgb1(18.0, 9.0, 15.0)

    built_tex = np.zeros((t_size, t_size, 3), dtype=np.float64)
    built_tex[:64, :64] = hair_b       # crown
    built_tex[:64, 64:] = glare_rgb    # temple glare in built_tex
    built_tex[64:, :64] = skin_rgb     # cheeks
    built_tex[64:, 64:] = hair_b       # cheek_lock looks like hair in built_tex

    painted_tex = built_tex.copy()
    painted_tex[:64, :64] = dark_hair
    painted_tex[:64, 64:] = dark_hair
    painted_tex[96:, 64:] = skin_rgb   # bottom half of cheek_lock painted as cheek skin

    # Without painted_tex, temple glare is missed; with painted_tex, temple patch is recovered.
    split_built = ownhair.split_hair(mesh, built_tex, frame)
    assert not split_built.mask[temple_sl].all()
    split_fixed = ownhair.split_hair(mesh, built_tex, frame, painted_tex=painted_tex)
    assert split_fixed.mask[temple_sl].all()

    at = sp.Atlas(mesh, t_size)
    op_res = ownhair.build_opacity_map(mesh, built_tex, painted_tex, split_fixed, frame, atlas=at)
    # Temple UV quadrant stays opaque despite built_tex glare; skin-painted cheek flap is cleared.
    assert float(op_res.opacity[12:52, 76:116].mean()) > 240.0
    assert float(op_res.opacity[102:118, 76:116].mean()) < 15.0


def test_pl412_colour_preserves_dark_brown_without_olive_drift():
    frame = _standard_frame()
    iod = frame.spacing
    cz = float(frame.centre[1])
    eye_y = frame.eye_y

    crown = _make_grid_patch(
        np.linspace(-1.0 * iod, 1.0 * iod, 9),
        np.linspace(eye_y + 0.3 * iod, eye_y + 1.5 * iod, 9),
        lambda x, y: np.full_like(x, cz + 0.4 * iod),
        uv_x=(0.15, 0.45), uv_y=(0.55, 0.85),
    )
    tail = _make_grid_patch(
        np.linspace(-1.0 * iod, 1.0 * iod, 9),
        np.linspace(eye_y - 3.0 * iod, eye_y - 0.5 * iod, 13),
        lambda x, y: np.full_like(x, cz - 1.5 * iod),
        uv_x=(0.55, 0.85), uv_y=(0.15, 0.45),
        flip_normals=True,
    )
    mesh = _merge_parts([crown, tail])

    t_size = 128
    dark_brown = np.array([22.0, 10.0, 16.0])
    olive_tan = np.array([47.0, 4.0, 29.0])
    grey_inner = np.array([35.0, 0.0, 3.0])

    built_tex = np.full((t_size, t_size, 3), _lab_to_rgb1(*olive_tan), dtype=np.float64)
    painted_tex = np.zeros((t_size, t_size, 3), dtype=np.float64)
    painted_tex[:64, :] = _lab_to_rgb1(*dark_brown)
    painted_tex[64:, :] = _lab_to_rgb1(*olive_tan)
    # Plant grey-blue inner-wall defect inside the crown UV island (v in 0.55..0.85 -> rows ~20..57, cols ~20..57).
    painted_tex[32:40, 32:40] = _lab_to_rgb1(*grey_inner)

    split = ownhair.HairSplit(
        mask=np.ones(len(mesh["faces"]), dtype=bool),
        hair_colour=olive_tan.copy(),
        face_colour=np.array([70.0, 12.0, 18.0]),
        body_colour=np.array([70.0, 12.0, 18.0]),
        neighbours=ownhair.triangle_neighbours(mesh["faces"], ownhair.weld_vertices(mesh["verts"])),
        weld=ownhair.weld_vertices(mesh["verts"]),
    )
    at = sp.Atlas(mesh, t_size)
    op_res = ownhair.build_opacity_map(mesh, built_tex, painted_tex, split, frame, atlas=at)
    col_res = ownhair.colour_hair_from_paint(painted_tex, op_res, at, frame)
    unified = ownhair.unify_hair_colour(col_res.texture, op_res.opacity, at, ref_lab=op_res.hair_lab)

    crown_lab = face.to_lab(unified[24:52, 24:52])
    tail_lab = face.to_lab(unified[76:104, 76:104])
    defect_lab = face.to_lab(unified[34:38, 34:38])

    # Crown keeps rich dark brown (no lightness wash or olive-green shift); defect is filled; tail shifts toward brown.
    assert float(np.median(crown_lab[..., 0])) < 30.0
    assert float(np.median(crown_lab[..., 1])) > 7.0
    assert float(np.median(defect_lab[..., 1])) > 6.5
    assert float(np.median(tail_lab[..., 0])) < 36.0
    assert float(np.median(tail_lab[..., 2])) < 22.0


def test_pl412_decimate_mesh_respects_triangle_budget():
    sphere = _make_sphere_mesh((0.0, 1.5, 0.0), 0.12, n_lat=32, n_lon=48)
    assert len(sphere["faces"]) > 2500

    dv, df = ownhair._decimate_mesh(sphere["verts"], sphere["faces"], target_tris=600)
    assert 4 <= len(df) <= 600
    assert df.max() < len(dv)
    area2 = np.linalg.norm(np.cross(dv[df[:, 1]] - dv[df[:, 0]], dv[df[:, 2]] - dv[df[:, 0]]), axis=1)
    assert (area2 > 1e-12).all()

    # Open patch preserves boundary perimeter while simplifying interior.
    patch = _make_grid_patch(np.linspace(-0.1, 0.1, 21), np.linspace(1.3, 1.6, 21), lambda x, y: np.zeros_like(x))
    pv, pf = ownhair._decimate_mesh(patch["verts"], patch["faces"], target_tris=200, preserve_boundary=True)
    assert 4 <= len(pf) <= 200
    assert float(pv[:, 0].min()) == pytest.approx(-0.1, abs=1e-4)
    assert float(pv[:, 0].max()) == pytest.approx(0.1, abs=1e-4)


# --- PL-424: CPU/RAM optimizations preserve output quality -----------------------------------------------------------


def test_pl424_updatable_atlas_matches_full_atlas_after_vertex_move():
    mesh = _make_grid_patch(np.linspace(-0.1, 0.1, 11), np.linspace(1.4, 1.6, 11), lambda x, y: np.zeros_like(x))
    at0, refit = ownhair._build_updatable_atlas(mesh, 128)
    ref0 = sp.Atlas(mesh, 128)
    assert np.array_equal(at0.idx, ref0.idx)
    assert np.allclose(at0.pos, ref0.pos)
    assert np.allclose(at0.nrm, ref0.nrm)

    moved_v = mesh["verts"].copy()
    moved_v[:, 2] += 0.004 * np.sin(moved_v[:, 0] * 20.0)
    moved = {
        **mesh,
        "verts": moved_v,
        "vnormals": face.smooth_normals(moved_v, mesh["faces"]),
    }
    at1 = refit(moved)
    ref1 = sp.Atlas(moved, 128)
    assert np.array_equal(at1.idx, ref1.idx)
    assert np.array_equal(at1.cover, ref1.cover)
    assert np.array_equal(at1.cover_ext, ref1.cover_ext)
    assert np.allclose(at1.pos, ref1.pos)
    assert np.allclose(at1.nrm, ref1.nrm)


def test_pl424_colour_hair_from_paint_skips_full_image_to_lab(monkeypatch):
    frame = _standard_frame()
    iod = frame.spacing
    cz = float(frame.centre[1])
    eye_y = frame.eye_y

    mesh = _make_grid_patch(
        np.linspace(-1.0 * iod, 1.0 * iod, 9),
        np.linspace(eye_y - 1.5 * iod, eye_y + 1.5 * iod, 9),
        lambda x, y: np.full_like(x, cz - 1.4 * iod),
        uv_x=(0.25, 0.55), uv_y=(0.25, 0.55),
        flip_normals=True,
    )
    t_size = 128
    brown = _lab_to_rgb1(24.0, 10.0, 16.0)
    built_tex = np.full((t_size, t_size, 3), _lab_to_rgb1(42.0, 8.0, 22.0), dtype=np.float64)
    painted_tex = np.zeros((t_size, t_size, 3), dtype=np.float64)
    painted_tex[58:96, 32:70] = brown
    painted_tex[66:72, 42:48] = _lab_to_rgb1(68.0, 12.0, 18.0)

    split = ownhair.HairSplit(
        mask=np.ones(len(mesh["faces"]), dtype=bool),
        hair_colour=face.to_lab(built_tex[:1, :1])[0, 0],
        face_colour=np.array([70.0, 10.0, 15.0]),
        body_colour=np.array([70.0, 10.0, 15.0]),
        neighbours=ownhair.triangle_neighbours(mesh["faces"], ownhair.weld_vertices(mesh["verts"])),
        weld=ownhair.weld_vertices(mesh["verts"]),
    )
    at = sp.Atlas(mesh, t_size)
    op_res = ownhair.build_opacity_map(mesh, built_tex, painted_tex, split, frame, atlas=at)

    lab_shapes: list[tuple[int, ...]] = []
    orig_to_lab = face.to_lab

    def _spy_to_lab(arr: np.ndarray) -> np.ndarray:
        lab_shapes.append(arr.shape)
        return orig_to_lab(arr)

    monkeypatch.setattr(face, "to_lab", _spy_to_lab)
    col_res = ownhair.colour_hair_from_paint(painted_tex, op_res, at, frame)

    assert col_res.filled_count > 0
    assert all(s != (t_size, t_size, 3) for s in lab_shapes)
    assert all(int(np.prod(s[:-1])) < t_size * t_size // 2 for s in lab_shapes)
    assert float(face.to_lab(col_res.texture[68:70, 44:46])[0, 0, 0]) < 32.0


def test_pl424_run_own_hair_caps_work_tex_and_bald_atlas(monkeypatch, tmp_path):
    from PIL import Image
    import trimesh

    frame = _standard_frame()
    cz = float(frame.centre[1])
    eye_y = frame.eye_y

    bald_head = _make_sphere_mesh((0.0, eye_y, cz), 0.10, n_lat=12, n_lon=16, uv_rect=(0.05, 0.45, 0.05, 0.95))
    bald_torso = _make_sphere_mesh((0.0, 1.10, cz), 0.20, n_lat=10, n_lon=14, uv_rect=(0.55, 0.95, 0.05, 0.45), scale_y=2.0)
    bald = _merge_parts([bald_head, bald_torso])

    hair_cap = _make_sphere_mesh((0.0, eye_y + 0.04, cz + 0.01), 0.11, n_lat=12, n_lon=16, uv_rect=(0.55, 0.95, 0.55, 0.95))
    haired = _merge_parts([bald_head, bald_torso, hair_cap])

    in_size = 512
    skin_rgb = _lab_to_rgb1(74.0, 12.0, 18.0)
    torso_rgb = np.array([0.25, 0.35, 0.70], dtype=np.float64)
    hair_rgb = _lab_to_rgb1(22.0, 9.0, 15.0)

    def _make_tex(hair_c: np.ndarray) -> np.ndarray:
        tex = np.zeros((in_size, in_size, 3), dtype=np.float64)
        tex[:, : in_size // 2] = skin_rgb
        tex[in_size // 2 :, in_size // 2 :] = torso_rgb
        tex[: in_size // 2, in_size // 2 :] = hair_c
        return tex

    bald_tex = _make_tex(skin_rgb)
    built_tex = _make_tex(hair_rgb)

    def _save_glb(mesh_d: dict[str, np.ndarray], tex_rgb: np.ndarray, path):
        img = Image.fromarray(np.clip(np.round(tex_rgb * 255.0), 0, 255).astype(np.uint8), "RGB")
        mat = trimesh.visual.material.PBRMaterial(baseColorTexture=img, roughnessFactor=0.8, metallicFactor=0.0)
        trimesh.Trimesh(
            vertices=mesh_d["verts"],
            faces=mesh_d["faces"],
            vertex_normals=mesh_d["vnormals"],
            visual=trimesh.visual.TextureVisuals(uv=mesh_d["uv"], material=mat),
            process=False,
        ).export(str(path))
        return path

    haired_glb = _save_glb(haired, built_tex, tmp_path / "haired.glb")
    bald_glb = _save_glb(bald, bald_tex, tmp_path / "bald.glb")
    built_png = face.save_rgb(built_tex, tmp_path / "built.png")
    bald_png = face.save_rgb(bald_tex, tmp_path / "bald.png")

    atlas_sizes: list[int] = []
    orig_init = sp.Atlas.__init__

    def _spy_init(self, mesh, T, gutter=sp.GUTTER_PX):
        atlas_sizes.append(int(T))
        return orig_init(self, mesh, T, gutter)

    monkeypatch.setattr(sp.Atlas, "__init__", _spy_init)
    monkeypatch.setattr(ownhair, "SKIN_BALD_ATLAS_SIZE", 128)

    res = ownhair.run_own_hair(
        haired_glb,
        built_png,
        built_png,
        bald_glb,
        bald_png,
        tmp_path / "out",
        haired_frame=frame,
        bald_frame=frame,
        tex_size=256,
        include_tail_skin=False,
    )
    assert res["ran"] is True
    # full_atlas runs at ship_tex (256), bald_atlas runs at SKIN_BALD_ATLAS_SIZE (128), never at 512.
    assert atlas_sizes == [256, 128]
    # Output bald base_color keeps full input bald_tex resolution (512x512).
    with Image.open(res["files"]["base_color"]) as bim:
        assert bim.size == (in_size, in_size)
    with Image.open(res["files"]["hair_base_color"]) as him:
        assert him.size == (256, 256)





