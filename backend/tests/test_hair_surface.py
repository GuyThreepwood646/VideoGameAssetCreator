"""The hair's surface without the colour pass (PL-446): which builds get it (hair.surface_tier), the colour-free paint
(hair.paint_hair colour=False: no colour written, the metal kept, rough hair with a smoother band, the face's features left
alone, a Lab limit for a region that was not confirmed), the region's growth down long hair (hair.grow_region) and the
stage's call (vgac/stages/hair_detail.py surface_paint, surface)."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import numpy as np

from vgac import face, hair
from vgac.stages import hair_detail as hd

HAIR_RGB = (0.25, 0.14, 0.08)
SKIN_RGB = (0.9, 0.7, 0.6)
GOLD_RGB = (0.83, 0.66, 0.22)


def cap(n: int = 24, r: float = 0.1, top_deg: float = 80.0) -> dict[str, np.ndarray]:
    """A head-sized dome (Y up), its texture laid out from above: u from x, v from z."""
    verts, uv = [], []
    for i in range(n + 1):
        th = math.radians(top_deg) * i / n
        for j in range(n):
            ph = 2 * math.pi * j / n
            x, y, z = r * math.sin(th) * math.cos(ph), r * math.cos(th), r * math.sin(th) * math.sin(ph)
            verts.append((x, y, z))
            uv.append((0.5 + 0.45 * x / r, 0.5 + 0.45 * z / r))
    faces = []
    for i in range(n):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            c, d = (i + 1) * n + j, (i + 1) * n + (j + 1) % n
            faces += [(a, b, c), (b, d, c)]  # wound so the normals point out of the dome
    v = np.array(verts, dtype=np.float64)
    f = np.array(faces, dtype=np.int64)
    return {"verts": v, "faces": f, "uv": np.array(uv), "vnormals": face.smooth_normals(v, f)}


def centres() -> np.ndarray:
    return face.to_lab(np.array([HAIR_RGB, SKIN_RGB, (0.3, 0.3, 0.55)]))


def maps(T: int = 128) -> dict[str, np.ndarray]:
    base = np.zeros((T, T, 3))
    base[:] = HAIR_RGB
    return {"base_color": base, "normal": np.tile(np.array([0.5, 0.5, 1.0]), (T, T, 1)),
            "roughness": np.full((T, T), 0.7), "metallic": np.full((T, T), 1.0), "ao": np.ones((T, T))}


def surface(m, mp, **kw):
    return hair.paint_hair(m, mp, np.ones(len(m["faces"]), dtype=bool), centres(), 0, 1, strength=1.0, seed=3,
                           highlight=False, photoreal=True, colour=False, **kw)


def up_of_texels(m, T):
    reg = hair.texel_region(m, T, np.ones(len(m["faces"]), dtype=bool))
    up = np.zeros((T, T))
    up[reg["ys"], reg["xs"]] = reg["nrm"][:, 1]
    return up


# --- which builds get the surface -----------------------------------------------------------------------------------


def test_surface_tier_follows_what_the_finder_could_say():
    tris = np.ones(10, dtype=bool)
    base = {"tris": tris, "centres": centres(), "hair_i": 0, "skin_i": 1}
    assert hair.surface_tier({**base, "found": True}) == "region"
    assert hair.surface_tier({**base, "found": False, "reason": "pictures_disagree", "outline": {"used": True}, "agreement": 0.1}) == "region"
    assert hair.surface_tier({**base, "found": False, "reason": "pictures_disagree", "agreement": 0.34}) == "region"
    assert hair.surface_tier({**base, "found": False, "reason": "pictures_disagree", "agreement": 0.2}) == "colour"
    assert hair.surface_tier({**base, "found": False, "reason": "crown_mixed"}) == "colour"
    # an outline never overrides the exclusions
    assert hair.surface_tier({**base, "found": False, "reason": "joined_to_clothing", "outline": {"used": True}}) == "region"
    assert hair.surface_tier({**base, "found": False, "reason": "not_hair_colour", "outline": {"used": True}}) is None
    # the colour tier treats only a natural hair colour: a blue hood on a mixed crown is left alone
    assert hair.surface_tier({**base, "hair_i": 2, "found": False, "reason": "crown_mixed"}) is None
    for reason in ("helmet", "bald", "no_face", "not_hair_colour", "hair_like_skin"):
        assert hair.surface_tier({**base, "found": False, "reason": reason}) is None
    assert hair.surface_tier({"found": False, "reason": "crown_mixed"}) is None  # no triangles
    assert hair.surface_tier({**base, "tris": np.zeros(10, dtype=bool), "found": False, "reason": "crown_mixed"}) is None


# --- the colour-free paint ------------------------------------------------------------------------------------------


def test_the_surface_writes_no_colour_and_keeps_the_metal():
    m, mp = cap(20), maps()
    r = surface(m, mp)
    mask = r["mask"]
    assert mask.sum() > 1000
    assert "base_color" not in r["maps"] and r["measures"]["colour_written"] is False
    assert "metallic" not in r["maps"]  # the builder's metal tints the highlight with the hair's colour
    assert np.abs(r["maps"]["normal"][mask] - mp["normal"][mask]).max() > 0.02  # strand relief


def test_rough_hair_with_a_smoother_band_where_it_faces_up_and_out():
    m, mp = cap(24), maps()
    r = surface(m, mp)
    rough, mask = r["maps"]["roughness"], r["mask"]
    up = up_of_texels(m, 128)
    band = mask & (np.abs(up - hair.ROUGH_BAND_UP[0]) < 0.08)
    top = mask & (up > 0.95)
    assert band.sum() > 50 and top.sum() > 20
    assert rough[top].mean() > hair.ROUGH_BASE - 0.05  # most of the hair: rough, a faint sheen
    assert rough[band].mean() < rough[top].mean() - 0.1  # the band: smoother
    assert rough[mask].min() >= 0.3


def test_the_face_keeps_its_roughness_and_relief_but_loses_metal_when_metal_goes():
    m, mp = cap(20), maps()
    protect = np.zeros((128, 128))
    protect[:, :64] = 1.0
    r = surface(m, mp, protect=protect, surface={"keep_metal": False})
    mask = r["mask"]
    kept = mask & (protect > 0.5)
    kept[:, 56:] = False  # the protection fades over about a centimetre at its edge
    assert kept.sum() > 100
    assert np.allclose(r["maps"]["roughness"][kept], 0.7)
    assert np.allclose(r["maps"]["normal"][kept], mp["normal"][kept])
    assert r["maps"]["metallic"][kept].max() < 1e-9  # a lock over the brow still loses its metal


def test_a_lab_limit_leaves_jewellery_of_another_colour_alone():
    m, mp = cap(20), maps()
    mp["base_color"][40:60, 40:90] = GOLD_RGB  # a gold band on the hair triangles
    r = surface(m, mp, lab_max=hair.SURFACE_LAB_MAX, surface={"keep_metal": False})
    gold = np.zeros((128, 128), dtype=bool)
    gold[44:56, 44:86] = True
    assert r["maps"]["metallic"][gold].min() > 0.99  # the gold keeps its metal
    assert np.allclose(r["maps"]["roughness"][gold], 0.7)
    hairpx = r["mask"] & ~face.dilate_mask(gold, 6)
    assert hairpx.sum() > 500 and r["maps"]["metallic"][hairpx].max() < 1e-9


def test_the_band_and_relief_follow_the_metal():
    m = cap(24)
    up = up_of_texels(m, 128)
    res = {}
    for metal in (1.0, 0.0):
        mp = maps()
        mp["metallic"][:] = metal
        r = surface(m, mp)
        band = r["mask"] & (np.abs(up - hair.ROUGH_BAND_UP[0]) < 0.08)
        res[metal] = (r["maps"]["roughness"][band].mean(), r["measures"]["bump_tilt_mean"])
    assert res[0.0][0] > res[1.0][0] + 0.04  # hair without metal: a rougher band (no grey sheen over the crown)
    assert res[0.0][1] < res[1.0][1] * 0.75  # and less relief
    r = surface(m, maps(), surface={"rough_band": 0.7, "tilt": 0.05})  # set values apply whatever the metal
    band = r["mask"] & (np.abs(up - hair.ROUGH_BAND_UP[0]) < 0.08)
    assert abs(r["maps"]["roughness"][band].mean() - res[0.0][0]) < 0.03


def test_stray_locks_lose_metal_while_the_kept_hair_keeps_its_own():
    m = cap(20)
    rows = np.arange(len(m["faces"])) // 40
    T = 128
    hair_t = rows < 6
    met = np.ones((T, T))
    out, n = hair.clear_hair_metal(m, met, maps(T)["base_color"], hair_t, centres(), 0, 1, keep_tris=hair_t)
    on_hair = face.erode(hair.tri_mask(m, hair_t, T), 2)  # (texels on the border belong to both)
    near = hair.tri_mask(m, (rows >= 7) & (rows < 8), T) & ~hair.tri_mask(m, rows < 7, T)
    assert n > 0 and near.any() and out[near].max() < 1e-9  # the lock beside the hair
    assert out[on_hair].min() > 0.99  # the hair treated keeps its metal


def test_metal_can_be_taken_off():
    m, mp = cap(20), maps()
    r = surface(m, mp, surface={"keep_metal": False})
    assert r["maps"]["metallic"][r["mask"]].max() < 1e-9


def test_no_relief_leaves_the_normal_map():
    m, mp = cap(20), maps()
    r = surface(m, mp, surface={"relief": False})
    assert "normal" not in r["maps"]


# --- the region grows down long hair ---------------------------------------------------------------------------------


def _coloured(m, T, rgb_of_row):
    """A texture where each triangle row of the dome has the colour rgb_of_row(row)."""
    base = np.zeros((T, T, 3))
    reg = hair.texel_region(m, T, np.ones(len(m["faces"]), dtype=bool))
    rows = reg["tri"] // (2 * 20)
    for row in np.unique(rows):
        sel = rows == row
        base[reg["ys"][sel], reg["xs"][sel]] = rgb_of_row(int(row))
    return face.dilate_mask(np.zeros((T, T), dtype=bool), 0), base


def test_the_region_grows_through_hair_coloured_neighbours_only():
    m = cap(20)
    T = 256
    rows = np.arange(len(m["faces"])) // 40
    seed = rows < 4
    _, base = _coloured(m, T, lambda r: HAIR_RGB if r < 12 else (0.3, 0.3, 0.55))  # hair, then a blue collar
    c = centres()
    grown = hair.grow_region(m, seed, base, c, 0)
    y = m["verts"][m["faces"]].mean(axis=1)[:, 1]
    H = m["verts"][:, 1].max() - m["verts"][:, 1].min()
    reach = y >= y[seed].min() - hair.GROW_DROP * H
    assert grown[(rows < 12) & reach].all()  # the long hair below the seed, within the reach
    assert (grown & ~seed).any()
    assert not grown[rows >= 13].any()  # the collar
    assert not grown[~reach].any()


def test_the_region_grows_no_further_than_its_reach():
    m = cap(20)
    T = 256
    rows = np.arange(len(m["faces"])) // 40
    _, base = _coloured(m, T, lambda r: HAIR_RGB)
    c = centres()
    grown = hair.grow_region(m, rows < 2, base, c, 0, head_only=True)
    y = m["verts"][m["faces"]].mean(axis=1)[:, 1]
    H = m["verts"][:, 1].max() - m["verts"][:, 1].min()
    assert not grown[y < m["verts"][:, 1].max() - hair.HEAD_BAND * H - 1e-9].any()
    assert grown.sum() > (rows < 2).sum()


def test_a_rejected_region_is_held_to_the_head_band():
    m = cap(20)
    rows = np.arange(len(m["faces"])) // 40
    _, base = _coloured(m, 256, lambda r: HAIR_RGB)
    seed = (rows < 2) | (rows >= 16)  # the crown and a piece far below it (a hair-coloured cloak)
    grown = hair.grow_region(m, seed, base, centres(), 0, head_only=True)
    y = m["verts"][m["faces"]].mean(axis=1)[:, 1]
    H = m["verts"][:, 1].max() - m["verts"][:, 1].min()
    assert not grown[y < m["verts"][:, 1].max() - hair.HEAD_BAND * H - 1e-9].any()
    assert grown[rows < 2].all()


# --- the stage's call -----------------------------------------------------------------------------------------------


def _found(m, reason="crown_mixed", crown=HAIR_RGB):
    c = face.to_lab(np.array([crown, SKIN_RGB, (0.3, 0.3, 0.55)]))
    return {"found": False, "reason": reason, "tris": np.ones(len(m["faces"]), dtype=bool), "centres": c, "hair_i": 0, "skin_i": 1}


def test_surface_paint_writes_the_data_maps_at_their_own_size():
    m = cap(20)
    mp = maps(128)
    mp["base_color"] = np.tile(np.array(HAIR_RGB), (256, 256, 1))  # the colour at twice the data maps' size
    res = hd.surface_paint(m, mp, _found(m), {"photoreal": True})
    assert res["tier"] == "colour"
    assert set(res["maps"]) <= set(hd.SURFACE_MAPS) and res["maps"]["roughness"].shape == (128, 128)
    assert res["measures"]["data_size"] == 128


def test_surface_paint_stands_back_where_a_helmet_is_possible():
    m = cap(20)
    res = hd.surface_paint(m, maps(), _found(m, crown=(0.75, 0.75, 0.77)), {"photoreal": True})  # a light grey crown
    assert res["maps"] == {} and res["reason"] == "helmet_possible"


def test_surface_paint_does_nothing_without_a_region():
    m = cap(20)
    res = hd.surface_paint(m, maps(), {"found": False, "reason": "helmet"}, {"photoreal": True})
    assert res["maps"] == {} and res["tier"] is None


class _Asset:
    id = "a1"


class _Ctx:
    def __init__(self, folder: Path):
        self.dir = folder
        self.asset = _Asset()
        self.style = {"delight_default": "remove"}


def test_surface_writes_files_and_the_glb_and_never_the_colour(tmp_path, monkeypatch):
    m = cap(20)
    mp = maps()
    paths = {}
    for k in ("base_color", "normal", "roughness", "metallic", "ao"):
        paths[k] = hd._write(mp[k], tmp_path / f"{k}.png")
    monkeypatch.setattr(hd.face, "load_mesh", lambda glb: m)
    swapped = {}
    monkeypatch.setattr(hd.imaging, "glb_replace_images", lambda glb, **kw: swapped.update(kw))
    monkeypatch.setattr(hd.hair, "glb_replace_normal", lambda glb, p: swapped.update(normal=p))
    res = asyncio.run(hd.surface(_Ctx(tmp_path), tmp_path / "prep.glb", paths, _found(m), {"style": "realistic_pbr"}, {}))
    assert res["record"]["applied"] is True and res["record"]["tier"] == "colour"
    assert set(res["files"]) == {"normal", "roughness"}
    assert "base_color" not in swapped and swapped.get("roughness") == res["files"]["roughness"]
    assert not (tmp_path / "hair" / "base_color_surface.png").exists()


def test_a_change_worked_out_small_keeps_its_sign_and_the_untouched_texels():
    orig = np.tile(np.array([0.5, 0.5, 1.0]), (64, 64, 1))
    orig[::2, ::3] = [0.52, 0.47, 0.99]  # full-size detail the small copy cannot hold
    from PIL import Image
    small = np.stack([face.resize(orig[..., i], 32, Image.BOX) for i in range(3)], axis=-1)
    after = small.copy()
    after[:8, :8, 0] -= 0.2  # a change that lowers the red channel
    out = hd.scale_change(orig, small, after)
    assert out[2:12, 2:12, 0].mean() < orig[2:12, 2:12, 0].mean() - 0.1  # the sign survives the scaling
    assert np.array_equal(out[40:, 40:], orig[40:, 40:])  # untouched texels keep their full-size detail
    r = np.full((64, 64), 0.7)
    rs = np.full((32, 32), 0.7)
    ra = rs.copy()
    ra[20:, 20:] = 0.9
    ro = hd.scale_change(r, rs, ra)
    assert abs(ro[50, 50] - 0.9) < 1e-6 and ro[5, 5] == 0.7


def test_dark_cloth_near_dark_hair_is_not_grown_into():
    m = cap(20)
    rows = np.arange(len(m["faces"])) // 40
    cloth = (0.12, 0.16, 0.09)  # dark green: within GROW_LAB of nothing but its own group
    _, base = _coloured(m, 256, lambda r: HAIR_RGB if r < 6 else cloth)
    c = face.to_lab(np.array([HAIR_RGB, SKIN_RGB, cloth]))
    grown = hair.grow_region(m, rows < 3, base, c, 0)
    assert not grown[rows >= 7].any()


def test_a_rejected_region_covering_little_of_the_head_is_left_alone():
    m = cap(20)
    rows = np.arange(len(m["faces"])) // 40
    T = 128
    _, base = _coloured(m, T, lambda r: HAIR_RGB if r < 1 else (0.3, 0.3, 0.55))  # a knob of hair colour on a blue cap
    mp = {**maps(T), "base_color": base}
    found = {**_found(m), "tris": rows < 1, "centres": centres()}
    res = hd.surface_paint(m, mp, found, {"photoreal": True})
    assert res["maps"] == {} and res["reason"] == "too_little_of_the_head"


def test_strict_stray_clearing_leaves_dark_steel_beside_the_hair():
    m = cap(20)
    rows = np.arange(len(m["faces"])) // 40
    T = 128
    steel = (0.35, 0.35, 0.4)  # within STRAY_METAL_LAB of the hair but its own colour group
    _, base = _coloured(m, T, lambda r: HAIR_RGB if r < 6 else steel)
    c = face.to_lab(np.array([HAIR_RGB, SKIN_RGB, steel]))
    near = face.erode(hair.tri_mask(m, (rows >= 7) & (rows < 9), T), 2)
    loose, _ = hair.clear_hair_metal(m, np.ones((T, T)), base, rows < 6, c, 0, 1, keep_tris=rows < 6)
    strict, _ = hair.clear_hair_metal(m, np.ones((T, T)), base, rows < 6, c, 0, 1, keep_tris=rows < 6, strict=True)
    assert loose[near].min() < 0.5  # steel within STRAY_METAL_LAB of dark hair
    assert strict[near].min() > 0.99
