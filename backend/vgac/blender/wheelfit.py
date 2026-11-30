"""Wheels on a welded mesh, found as cylinders (plain numpy; used by moving_parts.py inside Blender and by the tests).

A tyre's tread faces out from its axle at one distance all the way round. The surface is sampled evenly by area, so a
thinned mesh (few points on smooth rubber, many on spokes and bodywork) counts the same as a dense one. A wheel's axle is
level and runs across the model, or along it when the model faces sideways, so a wheel is three numbers (where along,
how high, how big) and a place on the axle. Each outward facing sample votes for the middles it could belong to (find);
each place with votes is fitted and measured (fit); what measures like a wheel is kept. A concave arch faces the other
way and does not vote.

A person's click says "a wheel is here": the same fit, kept to wheels that hold the click (at).
"""
import numpy as np

SAMPLES = 60000  # points spread over the surface
CELL = 0.01  # the votes' grid, share of the asset's size
SLAB = 0.02  # ... and its cells along the axle
R_MIN, R_MAX = 0.03, 0.42  # a wheel's radius, shares of the asset's size
OUT_DOT = 0.6  # a tread sample faces out from the axle within about 53 degrees (a lugged tyre's sides still count)
FLAT = 0.6  # a voting sample's normal leans along the axle by less than this
LOW, HIGH = -0.15, 0.5  # a wheel's lowest point lies within these shares of its radius of the ground
BAND = 0.1  # tread lies within this share of the radius
SLICES = 48
VOTE_EACH = 3  # one sample in this many votes
SMALLEST = 0.35  # the search takes no wheel smaller than this share of the biggest (a tyre's own tube is round too)
PEAKS = 60  # places tried per axle direction
REACH = 2.4  # a fit looks at the surface within this many radii of the guess
STEP = 0.04  # the width is walked in steps of this share of the radius
SHOULDER = 0.82  # a tyre's rounded shoulder reaches in to this share of the radius
WALK_SHARE = 0.5  # a step belongs to the tyre while it has this share of the turn the tyre's best step has
MAX_WIDTH = 1.3  # a wheel is at most this many radii wide (a barrel or a body is wider)
MIN_WIDTH = 0.05
RIM = 0.03  # the cut reaches this share of the radius past it
MAX_JOIN = 1.8  # a wheel that runs on into the body for more turns of its rim than this is not cut
MAX_JOIN_MID = 1.5  # ... and one between a fork for more than this
MAX_LUMP, MAX_PEAK = 0.03, 3.0  # ... nor one between a fork with a lump this big between its hub and its tyre
UNDER_GUARD = 0.7  # a tyre under a mudguard shows in at least this share of the upper turn
UNDERSIDE = 0.5  # ... and the guard's underside, facing the axle, in this share
NARROW = 0.5  # a wheel narrower than this many radii
TRIM = 0.02  # surface past the wheel's own profile by more than this is the body's
WOBBLE = 4.0  # ... and by this many times the wobble of the part under the axle
FRAY = 0.5  # trimming may lengthen the seam out at the tyre by this many turns
SPECK = 0.002  # a patch smaller than this share of the wheel stays on it
RINGS = np.arange(0.6, 0.95, 0.1)  # the rings of radius a side is read in
GUARD_RIM = 0.01  # ... and this under a mudguard
HUB = 0.6  # a hub standing out of the outer face lies within this share of the radius of the axle
SCRAP = 0.3  # a loose bit within this share of the radius of the wheel's ends is the wheel's
PAD = 0.015  # past the surface read
FACE = 0.3  # a wheel's inner face is as round as a wheel from this share of the radius out to HUB
INNER = 0.35  # ... and stands out past the tread by at most this share
TWIN_GAP = 0.6  # two tyres on one axle are at most this many radii apart
SIDE = 0.06  # ... and this share past each side of the tread
TILT_SNAP = 3.0  # degrees: an axle closer than this to straight across is straight across (the fit's own noise)
TILT_MAX = 16.0
LEAN_LOSS = 1.15  # a lean may fit the tread's roundness this much worse, not more
# What measures like a wheel. cover: share of the turn with tread. low: the same for the part below the axle, which no arch
# hides. rough: how far the tread's distance from the axle varies, share of the radius. off: share of the part below
# the axle where other surface joins on beyond the tread (a bumper's end, a hull).
BAR = {"width": 1.3, "cover": 0.8, "low": 0.85, "rough": 0.04, "off": 0.3}
PARTNER_BAR = {"cover": 0.55, "low": 0.7, "rough": 0.06, "off": 0.5}  # at a place another found wheel points to
CLICK_BAR = {"cover": 0.4, "low": 0.5, "rough": 0.07, "off": 1.0}  # where a person clicked


class Surface:
    """A welded mesh and even samples of it: p (points), n (face normals)."""

    def __init__(self, wco, wf, size=None, count=SAMPLES, seed=7):
        self.wco = np.asarray(wco, dtype=float)
        self.wf = np.asarray(wf, dtype=int).reshape(-1, 3)
        self.size = float(size or np.ptp(self.wco, axis=0).max())
        a, b, c = (self.wco[self.wf[:, k]] for k in range(3))
        cr = np.cross(b - a, c - a)
        area = np.linalg.norm(cr, axis=1)
        rng = np.random.default_rng(seed)
        total = max(float(area.sum()), 1e-12)
        # one sample per equal step of area, so every part of the surface has its share
        at = (np.arange(count) + rng.random(count)) / count * total
        fid = np.minimum(np.searchsorted(np.cumsum(area), at), len(area) - 1)
        r1, r2 = np.sqrt(rng.random(count)), rng.random(count)
        self.p = (1 - r1)[:, None] * a[fid] + (r1 * (1 - r2))[:, None] * b[fid] + (r1 * r2)[:, None] * c[fid]
        self.n = cr[fid] / np.maximum(area[fid], 1e-12)[:, None]
        self.lo, self.hi = self.wco.min(axis=0), self.wco.max(axis=0)
        self.ground = float(self.lo[2])
        self.mid = (self.lo + self.hi) / 2


class _Near:
    """The samples of a surface within a box round a point."""

    def __init__(self, s, c, half):
        k = np.abs(s.p - c).max(axis=1) <= half
        self.p, self.n, self.size, self.mid, self.lo, self.hi = s.p[k], s.n[k], s.size, s.mid, s.lo, s.hi


def _polar(p, c, a):
    """-> (place along the axle, distance from it, unit direction out, angle round it; 0 level, -pi/2 straight down)."""
    rel = p - c
    t = rel @ a
    rad = rel - np.outer(t, a)
    r = np.linalg.norm(rad, axis=1)
    u = rad / np.maximum(r, 1e-12)[:, None]
    e1 = np.cross(a, (0.0, 0.0, 1.0))
    e1 = e1 / max(np.linalg.norm(e1), 1e-12)
    return t, r, u, np.arctan2(u[:, 2], u @ e1)


def _slices(ang, keep):
    s = np.zeros(SLICES, dtype=bool)
    s[((ang[keep] + np.pi) / (2 * np.pi) * SLICES).astype(int) % SLICES] = True
    return s


_MIDS = (np.arange(SLICES) + 0.5) / SLICES * 2 * np.pi - np.pi
BELOW = (_MIDS > np.radians(-165)) & (_MIDS < np.radians(-15))  # the slices under the axle


def votes(s, ax, grounded=True, near=None):
    """Places a wheel with its axle along axis ax may be, best first. -> [(point, radius)]. grounded: only wheels that
    stand on the ground. near: only places whose wheel could hold this point."""
    al = 1 - ax
    keep = np.abs(s.n[:, ax]) < FLAT
    if near is not None:
        keep &= np.abs(s.p - near).max(axis=1) <= 2.2 * R_MAX * s.size
    p, n = s.p[keep][::VOTE_EACH], s.n[keep][::VOTE_EACH]
    if not len(p):
        return []
    ln = np.linalg.norm(n[:, [al, 2]], axis=1)
    nu, nz = n[:, al] / ln, n[:, 2] / ln
    cell, slab = CELL * s.size, SLAB * s.size
    lo = np.array([s.lo[ax], s.lo[al] - cell, s.lo[2] - cell])
    shape = np.ceil(np.array([(s.hi[ax] - lo[0]) / slab, (s.hi[al] - lo[1]) / cell, (s.hi[2] - lo[2]) / cell])).astype(int) + 2
    out = []
    grid = np.zeros(shape)
    best_r = np.zeros(shape)
    best_w = np.zeros(shape)
    it = np.floor((p[:, ax] - lo[0]) / slab).astype(int)
    for r in np.arange(R_MIN * s.size, R_MAX * s.size, cell):
        cu, cz = p[:, al] - nu * r, p[:, 2] - nz * r
        ok = (cu > lo[1]) & (cu < s.hi[al]) & (cz > s.lo[2]) & (cz < s.hi[2])
        if grounded:
            gap = cz - r - s.ground
            ok &= (gap >= LOW * r) & (gap <= HIGH * r)
        if near is not None:
            ok &= np.hypot(cu - near[al], cz - near[2]) <= 1.15 * r
            ok &= np.abs(p[:, ax] - near[ax]) <= 1.0 * r
        if not ok.any():
            continue
        iu, iz = np.floor((cu[ok] - lo[1]) / cell).astype(int), np.floor((cz[ok] - lo[2]) / cell).astype(int)
        g = np.bincount(np.ravel_multi_index((it[ok], iu, iz), shape), minlength=grid.size).reshape(shape) / r
        # the neighbouring cells count too: a middle between two cells, a tyre across two slabs
        g = g + np.roll(g, 1, 1) + np.roll(g, -1, 1)
        g = g + np.roll(g, 1, 2) + np.roll(g, -1, 2)
        g = g + np.roll(g, 1, 0) + np.roll(g, -1, 0)
        better = g > best_w
        best_w[better], best_r[better] = g[better], r
    grid = best_w
    top = float(grid.max())
    for _ in range(PEAKS):
        k = np.unravel_index(int(np.argmax(grid)), grid.shape)
        if grid[k] <= 0.1 * top:
            break
        r = float(best_r[k])
        c = np.zeros(3)
        c[ax], c[al], c[2] = lo[0] + (k[0] + 0.5) * slab, lo[1] + (k[1] + 0.5) * cell, lo[2] + (k[2] + 0.5) * cell
        out.append((c, r))
        w = max(int(0.25 * r / cell), 1)
        ws = max(int(0.3 * r / slab), 1)
        grid[max(k[0] - ws, 0): k[0] + ws + 1, max(k[1] - w, 0): k[1] + w + 1, max(k[2] - w, 0): k[2] + w + 1] = 0
    return out


def _measure(s, a, c, R, span):
    """How much like a wheel the surface at span along the axle (a, c) is. -> dict (see BAR)."""
    box = np.abs(s.p - c).max(axis=1) <= 1.6 * R
    p, n = s.p[box], s.n[box]
    t, r, u, ang = _polar(p, c, a)
    here = (t >= span[0]) & (t <= span[1])
    facing = np.einsum("ij,ij->i", n, u)
    tread = here & (np.abs(r - R) <= BAND * R) & (facing > OUT_DOT)
    got = _slices(ang, tread)
    off = _slices(ang, here & (r > (1 + 1.5 * BAND) * R) & (r < 1.4 * R))
    rr = r[tread]
    return {"cover": float(got.mean()), "low": float(got[BELOW].mean()), "off": float(off[BELOW].mean()),
            "rough": float(np.median(np.abs(rr - np.median(rr)))) / R if len(rr) else 1.0, "tread": int(tread.sum())}


def _circle(x, y, w):
    """Weighted least squares circle. -> (x, y, r)."""
    A = np.c_[2 * x, 2 * y, np.ones(len(x))] * w[:, None]
    sol = np.linalg.lstsq(A, (x * x + y * y) * w, rcond=None)[0]
    return sol[0], sol[1], float(np.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 0.0)))


def fit(s, ax, c, R):
    """The wheel near the guess (c, R) with its axle along axis ax. -> a dict {axis, centre, radius, lo, hi (the tread's
    ends along the axle from the centre), cover, low, rough, off, width} or None when nothing round is there."""
    al = 1 - ax
    c = np.asarray(c, dtype=float).copy()
    s = _Near(s, c, REACH * R)
    R0, c0 = R, c.copy()
    span = max(0.12 * R, SLAB * s.size)
    for k in range(8):
        band = (0.25, 0.2, 0.15, 0.12, BAND, BAND, BAND, BAND)[k]
        d = np.c_[s.p[:, al] - c[al], s.p[:, 2] - c[2]]
        r = np.linalg.norm(d, axis=1)
        facing = (s.n[:, al] * d[:, 0] + s.n[:, 2] * d[:, 1]) / np.maximum(r, 1e-12)
        sel = (np.abs(s.p[:, ax] - c[ax]) <= span) & (np.abs(r - R) <= band * R) & (facing > OUT_DOT)
        if sel.sum() < 12:
            return None
        ang = np.arctan2(d[sel, 1], d[sel, 0])
        sl = ((ang + np.pi) / (2 * np.pi) * SLICES).astype(int) % SLICES
        cnt = np.bincount(sl, minlength=SLICES)
        if (cnt > 0).mean() < 0.25:
            return None
        w = 1.0 / np.sqrt(cnt[sl])  # every part of the turn counts the same
        w = w * np.clip(1 - (np.abs(r[sel] - R) / (band * R)) ** 2, 0.02, 1)
        x, z, _ = _circle(s.p[sel, al], s.p[sel, 2], w)
        rr = np.hypot(s.p[sel, al] - x, s.p[sel, 2] - z)
        c[al], c[2] = x, z
        R = float(np.median(rr))
        if np.hypot(c[al] - c0[al], c[2] - c0[2]) > 0.4 * R0 or not 0.6 < R / R0 < 1.6:
            return None
    a = np.zeros(3)
    a[ax] = 1.0
    got = _width(s, a, c, R)
    if got is None:
        return None
    c, a, R, lo, hi = got
    for _ in range(2):  # the axle's own tilt, from the whole tread, and the width again along it
        a2, c2, R2 = _tilt(s, a, c, R, lo, hi)
        got = _width(s, a2, c2, R2)
        if got is None:
            break
        c, a, R, lo, hi = got
    if abs(a[ax]) < np.cos(np.radians(TILT_MAX)):
        return None
    c = _middle(s, a, c, R, lo, hi)
    R = _lugs(s, a, c, R, lo, hi)
    out = {"axis": a, "centre": c, "radius": R, "lo": lo, "hi": hi, "width": (hi - lo) / R, "ax": ax}
    out.update(_measure(s, a, c, R, (lo, hi)))
    c2, R2 = _unguarded(s, a, c, R, lo, hi) if _middle_one(s, ax, c, R) else (c, R)  # what it measures like stays: under a guard joined to it little tyre is left to see
    out["guard"] = R2 < R
    out["centre"], out["radius"] = c, R = c2, R2
    # the outermost tread (lugs stand past the middle of the tread)
    # taken slice by slice, so a bar that runs close over the tyre at one place does not count
    t, r, u, ang = _polar(s.p, c, a)
    tread = (t >= lo) & (t <= hi) & (np.abs(r - R) <= BAND * R) & (np.einsum("ij,ij->i", s.n, u) > 0.5)
    rs, sl = r[tread], ((ang[tread] + np.pi) / (2 * np.pi) * SLICES).astype(int) % SLICES
    under = [np.quantile(rs[sl == k], 0.97) for k in np.unique(sl) if BELOW[k] or not out["guard"]]  # a mudguard lies over the top
    out["outer"] = float(np.quantile(under, 0.75)) if len(under) else R
    out["step"] = float(out["cover"] + out["low"] - 4 * out["rough"] - out["off"])
    return out


def _width(s, a, c, R):
    """Walk along the axle from the tread and stop where the surface at the tread's distance is no longer round. The centre
    moves to the middle. -> (centre, axis, R, lo, hi) or None."""
    t, r, u, ang = _polar(s.p, c, a)
    reach = MAX_WIDTH * R * 1.1
    facing = np.einsum("ij,ij->i", s.n, u)
    sel = (np.abs(t) <= reach) & (r <= (1 + BAND) * R) & (r >= SHOULDER * R) & (facing > 0.1)
    sh = np.floor(t[sel] / (STEP * R)).astype(int)
    if not len(sh):
        return None
    first, last = int(sh.min()), int(sh.max())
    share = np.zeros(last - first + 1)
    sl = ((ang[sel] + np.pi) / (2 * np.pi) * (SLICES // 2)).astype(int) % (SLICES // 2)
    for k in range(first, last + 1):
        share[k - first] = len(np.unique(sl[sh == k])) / (SLICES // 2)
    # start at the roundest step near the guess
    centre_k = -first
    near = np.arange(max(centre_k - 4, 0), min(centre_k + 5, len(share)))
    if not len(near):
        return None
    k0 = int(near[np.argmax(share[near] - 0.01 * np.abs(near - centre_k))])
    best = float(np.sort(share[near])[-min(3, len(near))])
    if best < 0.3:
        return None
    ok = share >= WALK_SHARE * best
    i = j = k0
    while i - 1 >= 0 and (ok[i - 1] or (i - 2 >= 0 and ok[i - 2])):
        i -= 1
    while j + 1 < len(ok) and (ok[j + 1] or (j + 2 < len(ok) and ok[j + 2])):
        j += 1
    lo, hi = (i + first) * STEP * R, (j + 1 + first) * STEP * R
    m = (lo + hi) / 2
    return c + a * m, a, R, lo - m, hi - m


def _middle(s, a, c, R, lo, hi):
    """The tread's outermost surface is as far from the axle on every side: where it is further on one side the middle moves
    that way. Slanted lugs, whose near faces alone look like tread, pull a plain circle fit to one side. -> the middle."""
    f1 = np.cross(a, (0.0, 0.0, 1.0))
    f1 /= np.linalg.norm(f1)
    f2 = np.cross(f1, a)
    c0 = c
    for _ in range(3):
        t, r, u, ang = _polar(s.p, c, a)
        sel = (t >= lo) & (t <= hi) & (np.abs(r - R) <= 1.5 * BAND * R) & (np.einsum("ij,ij->i", s.n, u) > 0.0)
        sl = ((ang[sel] + np.pi) / (2 * np.pi) * SLICES).astype(int) % SLICES
        rs = r[sel]
        got = [(_MIDS[k], np.quantile(rs[sl == k], 0.9)) for k in np.unique(sl) if (sl == k).sum() >= 4]
        if len(got) < SLICES // 2:
            return c0
        th, far = np.array(got).T
        x = np.c_[np.cos(th), np.sin(th), np.ones(len(th))]
        w = np.ones(len(th))
        for _ in range(6):
            k = np.linalg.lstsq(x * w[:, None], far * w, rcond=None)[0]
            res = np.abs(far - x @ k)
            w = 1 / (1 + (res / max(2 * np.median(res), 0.005 * R)) ** 2)
        c = c + f1 * k[0] + f2 * k[1]
    return c if np.linalg.norm(c - c0) < 0.15 * R else c0


def _lugs(s, a, c, R, lo, hi):
    """The radius of a tyre whose blocks stand past the round the fit took: the same distance further out all the way
    under the axle."""
    t, r, u, ang = _polar(s.p, c, a)
    sel = (t >= lo) & (t <= hi) & (r > 0.9 * R) & (r < 1.55 * R) & (np.einsum("ij,ij->i", s.n, u) > -0.3)
    far = np.zeros(SLICES)
    np.maximum.at(far, ((ang[sel] + np.pi) / (2 * np.pi) * SLICES).astype(int) % SLICES, r[sel])
    far = far[BELOW]
    tip = float(np.median(far))
    if tip > 1.04 * R and (np.abs(far - tip) < 0.06 * R).mean() >= 0.9:
        return tip
    return R


def _middle_one(s, ax, c, R):
    """The wheel stands on the model's middle line (a bicycle's, a barrow's): a fork holds it, not an axle on one side."""
    return abs(c[ax] - s.mid[ax]) <= max(0.5 * R, 0.1 * float(s.hi[ax] - s.lo[ax]))


def _unguarded(s, a, c, R, lo, hi):
    """A mudguard close over the tyre faces out like tread and pulls the circle up and out. The circle through the outermost
    surface under the axle, where no guard is, when the one found does not lie on it. -> (centre, radius)."""
    f1 = np.cross(a, (0.0, 0.0, 1.0))
    f1 /= np.linalg.norm(f1)
    f2 = np.cross(f1, a)
    c2, R2, was = c, R, None
    for _ in range(3):
        t, r, u, ang = _polar(s.p, c2, a)
        sel = (t >= lo) & (t <= hi) & (np.abs(r - R2) <= 1.5 * BAND * R) & (np.einsum("ij,ij->i", s.n, u) > 0.3)
        sl = ((ang[sel] + np.pi) / (2 * np.pi) * SLICES).astype(int) % SLICES
        rs = r[sel]
        got = [(_MIDS[k], np.quantile(rs[sl == k], 0.95)) for k in np.unique(sl) if BELOW[k] and (sl == k).sum() >= 4]
        if len(got) < 0.85 * BELOW.sum():
            return c, R
        th, far = np.array(got).T
        if was is None:
            was = float(np.median(np.abs(far - np.median(far))))
        x, y = far * np.cos(th), far * np.sin(th)
        w = np.ones(len(x))
        for _ in range(6):
            dx, dy, q = _circle(x, y, w)
            res = np.abs(np.hypot(x - dx, y - dy) - q)
            w = 1 / (1 + (res / max(2 * np.median(res), 0.004 * R)) ** 2)
        c2, R2 = c2 + f1 * dx + f2 * dy, q
    now = float(np.median(res))
    if now < 0.006 * R and now < 0.5 * was and was > 0.004 * R and R2 < R and max(np.linalg.norm(c2 - c) / R, abs(R2 / R - 1)) < 0.2:
        # the tyre goes on round under the guard, whose underside faces it. A wheel that is taller than it is wide (the 3D step
        # draws some so) has neither.
        t, r, u, ang = _polar(s.p, c2, a)
        facing = np.einsum("ij,ij->i", s.n, u)
        here = (t >= lo) & (t <= hi)
        tyre = _slices(ang, here & (np.abs(r - R2) < 0.03 * R2) & (facing > OUT_DOT))[~BELOW].mean()
        under = _slices(ang, here & (r > R2) & (r < 1.35 * R2) & (facing < -0.5))[~BELOW].mean()
        if tyre >= UNDER_GUARD and under >= UNDERSIDE:
            return c2, R2
    return c, R


def _spread(s, a, c, R, lo, hi):
    """How far the tread's distance from the axle (a, c) varies."""
    t, r, u, _ = _polar(s.p, c, a)
    sel = (t >= lo) & (t <= hi) & (np.abs(r - R) <= 1.5 * BAND * R) & (np.einsum("ij,ij->i", s.n, u) > OUT_DOT)
    return float(np.mean(np.abs(r[sel] - np.median(r[sel])))) if sel.any() else np.inf


def _tilt(s, a, c, R, lo, hi):
    """The axle's lean: a wheel that leans has its tread's middle further along the axle on one side of the turn and nearer
    on the other. Slices that do not follow (something joined to the tyre there) count little. Then the axle's place
    and the radius again, seen along the leaned axle. -> (axis, centre, radius)."""
    ax = int(np.argmax(np.abs(a)))
    straight = np.eye(3)[ax]
    e1 = np.cross(straight, (0.0, 0.0, 1.0))
    e2 = np.array((0.0, 0.0, 1.0))
    t, r, u, ang = _polar(s.p, c, straight)
    reach = np.tan(np.radians(TILT_MAX)) * R
    sel = (t >= lo - reach) & (t <= hi + reach) & (np.abs(r - R) <= BAND * R) & (np.einsum("ij,ij->i", s.n, u) > OUT_DOT)
    sl = ((ang[sel] + np.pi) / (2 * np.pi) * SLICES).astype(int) % SLICES
    ts = t[sel]
    mids, at_ = [], []
    for k in np.unique(sl):
        q = ts[sl == k]
        if len(q) >= 4:
            mids.append(float(np.quantile(q, 0.05) + np.quantile(q, 0.95)) / 2)
            at_.append(_MIDS[k])
    if len(mids) >= SLICES // 2:
        y, x = np.array(mids), np.c_[np.cos(at_), np.sin(at_), np.ones(len(at_))]
        w = np.ones(len(y))
        for _ in range(8):
            k = np.linalg.lstsq(x * w[:, None], y * w, rcond=None)[0]
            res = np.abs(y - x @ k)
            w = 1 / (1 + (res / max(1.5 * np.median(res), 0.01 * R)) ** 2)
        lean = np.hypot(k[0], k[1]) / R
        if np.tan(np.radians(TILT_SNAP)) < lean < np.tan(np.radians(TILT_MAX)) and np.median(res) < 0.3 * lean * R:
            b = straight - (k[0] / R) * e1 - (k[1] / R) * e2
            b /= np.linalg.norm(b)
            c = c + straight * k[2]
            f1 = np.cross(b, (0.0, 0.0, 1.0))
            f1 /= np.linalg.norm(f1)
            f2 = np.cross(f1, b)
            t, r, u, ang = _polar(s.p, c, b)
            sel = (np.abs(t) <= (hi - lo) / 2) & (np.abs(r - R) <= 1.5 * BAND * R) & (np.einsum("ij,ij->i", s.n, u) > OUT_DOT)
            if sel.sum() > 12:
                d = s.p[sel] - c
                w = 1 / (1 + ((r[sel] - R) / (0.04 * R)) ** 2)
                x, y, R2 = _circle(d @ f1, d @ f2, w)
                if np.hypot(x, y) < 0.15 * R and abs(R2 / R - 1) < 0.1:
                    c2 = c + f1 * x + f2 * y
                    if _spread(s, b, c2, R2, lo, hi) <= LEAN_LOSS * _spread(s, straight, c, R, lo, hi):  # a lean that does not fit the tread is something joined to it
                        return b, c2, R2
    return straight, c, R


def good(w, bar):
    """None when the fit measures like a wheel, else the first reason it does not (a key of BAR, or "width")."""
    if not MIN_WIDTH <= w["width"] <= bar.get("width", MAX_WIDTH):
        return "width"
    for k in ("cover", "low"):
        if w[k] < bar[k]:
            return k
    for k in ("rough", "off"):
        if w[k] > bar[k]:
            return k
    return None


def same(a, b):
    """Two fits of one wheel: their cylinders overlap."""
    d = b["centre"] - a["centre"]
    along = abs(float(d @ a["axis"]))
    off = np.linalg.norm(d - a["axis"] * (d @ a["axis"]))
    return (along < 0.5 * ((a["hi"] - a["lo"]) + (b["hi"] - b["lo"])) and off < 0.8 * max(a["radius"], b["radius"]))


def holds(w, p):
    """The point lies on wheel w (a little outside it counts: a click on a rounded shoulder, a hub)."""
    d = np.asarray(p, dtype=float) - w["centre"]
    t = float(d @ w["axis"])
    off = np.linalg.norm(d - w["axis"] * t)
    return bool(off <= 1.1 * w["outer"] and w["lo"] - 0.6 * w["radius"] <= t <= w["hi"] + 0.6 * w["radius"])


def grounded(s, w):
    gap = float(w["centre"][2]) - w["outer"] - s.ground
    return LOW * w["radius"] <= gap <= HIGH * w["radius"]


def _best(fits):
    """One fit per wheel, the best measured first."""
    out = []
    for w in sorted(fits, key=lambda w: -w["step"]):
        if not any(same(w, o) for o in out):
            out.append(w)
    return out


def _partners(s, w, found, ax):
    """Places found wheel w points to: its mirror image in the model's middle and the places of its size on each axle line."""
    m = w["centre"].copy()
    m[ax] = 2 * s.mid[ax] - m[ax]
    out = [(m, w["radius"])]
    for o in found:
        q = o["centre"].copy()
        q[ax] = w["centre"][ax]
        out.append((q, o["radius"]))
    return out


def find(s, given=()):
    """Every wheel a vehicle rolls on; given: the ones a person clicked, which stay. -> (wheels, missing): missing are the places another found
    wheel points to where nothing measured like a wheel."""
    best = ([], [])
    for ax in (0, 1):
        fits = []
        for c, r in votes(s, ax):
            w = fit(s, ax, c, r)
            if w is not None and good(w, BAR) is None and grounded(s, w):
                fits.append(w)
        mine = [w for w in given if w["ax"] == ax]
        big = max([w["radius"] for w in fits + mine], default=0.0)
        found = mine + [w for w in _best([w for w in fits if w["radius"] >= SMALLEST * big]) if not any(same(w, g) for g in given)]
        for w in list(found):
            for c, r in _partners(s, w, found, ax):
                q = fit(s, ax, c, r)
                if (q is not None and good(q, PARTNER_BAR) is None and grounded(s, q) and not any(same(q, o) for o in found)
                        and abs(q["radius"] / r - 1) < 0.15):
                    found.append(q)
        if ax == 1 and len(found) < 2:  # a model that faces sideways: its wheels agree with each other, two or more
            found = mine
        if len(given) and len(mine) * 2 < len(given):
            continue  # the clicked wheels roll the other way
        if sum(w["step"] * w["radius"] for w in found) > sum(w["step"] * w["radius"] for w in best[0]):
            best = (found, [])
    found = _twins(best[0] + [w for w in given if not any(w is o for o in best[0])])
    miss = []
    for w in found:
        ax = w["ax"]
        al = 1 - ax
        halves = [(w2["centre"][ax] + o["centre"][ax]) / 2 for w2 in found for o in found
                  if o["centre"][ax] - w2["centre"][ax] > w2["radius"] and abs(o["centre"][al] - w2["centre"][al]) < 0.5 * w2["radius"]]
        middle = float(np.median(halves)) if halves else float(s.mid[ax])  # between the pairs, else the model's own
        m = w["centre"].copy()
        m[ax] = 2 * middle - m[ax]
        if abs(m[ax] - w["centre"][ax]) > 0.1 * s.size and not any(abs(o["centre"] - m).max() < 0.6 * w["radius"] for o in found):
            miss.append(m)
    return found, miss


def at(s, p):
    """The wheel a person clicked at p. -> (wheel or None, reason): the reason when none is "round" (nothing round
    round the point) or the measure that failed (see good)."""
    p = np.asarray(p, dtype=float)
    fits, why = [], "round"
    for ax in (0, 1):
        for c, r in votes(s, ax, grounded=False, near=p):
            w = fit(s, ax, c, r)
            if w is None:
                continue
            if not holds(w, p):
                continue
            bad = good(w, CLICK_BAR)
            if bad is None:
                fits.append(w)
            elif why == "round":
                why = bad
    if not fits:
        return None, why
    # most wheels stand on the ground; a spare does not
    worth = lambda w: w["step"] + (0.3 if grounded(s, w) else 0.0)  # noqa: E731
    best = max(fits, key=worth)
    # a hub cap or a rim is round too and lies inside the tyre: of the circles nearly as good as the best, the largest
    fits = [w for w in fits if worth(w) >= worth(best) - 0.25 and w["cover"] >= best["cover"] - 0.08 and w["ax"] == best["ax"]
            and np.linalg.norm(np.delete(w["centre"] - best["centre"], w["ax"])) < 0.3 * max(w["radius"], best["radius"])]
    return max(fits, key=lambda w: w["radius"]), None


def _twins(found):
    """Two tyres side by side on one axle are one wheel: the same axle line, size and side, a small gap between. -> wheels"""
    out = []
    for w in found:
        for k, o in enumerate(out):
            ax, d = w["ax"], w["centre"] - o["centre"]
            gap = abs(d[ax]) - (w["hi"] - w["lo"] + o["hi"] - o["lo"]) / 2
            R = max(w["radius"], o["radius"])
            if o["ax"] == ax and np.linalg.norm(np.delete(d, ax)) < 0.15 * R and abs(w["radius"] / o["radius"] - 1) < 0.1 and gap < TWIN_GAP * R:
                ends = [q["centre"][ax] + np.sign(q["axis"][ax]) * q[e] for q in (w, o) for e in ("lo", "hi")]
                c = (w["centre"] + o["centre"]) / 2
                c[ax] = (min(ends) + max(ends)) / 2
                half = (max(ends) - min(ends)) / 2
                best = max(w, o, key=lambda q: q["step"])
                out[k] = {**best, "centre": c, "lo": -half, "hi": half, "width": 2 * half / best["radius"], "twin": True}
                break
        else:
            out.append(w)
    return out


def _side_end(s, w, out, r0, r1, reach, share):
    """How far along the axle, towards out (+1 or -1), the surface between r0 and r1 from the axle goes under the axle: the
    place that `share` of the slices there reach. A fork or a stay is in few of them. None: too little is there."""
    edge = w["hi"] if out > 0 else -w["lo"]
    t, r, _, ang = _polar(s.p, w["centre"], w["axis"])
    t = t * out
    sel = (r >= r0) & (r <= r1) & (t > edge - 0.3 * w["outer"]) & (t <= edge + reach)
    sl = ((ang[sel] + np.pi) / (2 * np.pi) * SLICES).astype(int) % SLICES
    far = [float(t[sel][sl == k].max()) if (sl == k).any() else -np.inf for k in np.where(BELOW)[0]]
    end = float(np.quantile(far, 1 - share, method="lower"))
    return end if np.isfinite(end) else None


def region(s, w):
    """Where wheel w ends: {lo, hi: the flat ends of the tyre along the axle, lo2, hi2: the same near the axle, with the round
    hub that stands out of its outer face and its inner face, without the axle stub, rim: the distance from the axle, hub:
    how far from the axle the hub may reach}. A narrow tyre between a fork has its ends read under the axle: the fork,
    the stays and the mudguard come from above or from the side, so it is cut without them."""
    R = w["outer"]
    ends, near = [], []
    inner = not _middle_one(s, w["ax"], w["centre"], R)
    for out, edge in ((-1, -w["lo"]), (1, w["hi"])):
        e = _side_end(s, w, out, 0.7 * R, 1.02 * R, SIDE * R, 0.5) if not inner and w["width"] < NARROW else None
        ends.append(edge + SIDE * R if e is None else min(e + PAD * R, edge + SIDE * R))
        # a wheel near the middle line has the fork or the engine beside it, and keeps its own width
        f = _side_end(s, w, out, FACE * R, HUB * R, INNER * R, 0.7) if inner else None
        # a face that runs on to the end of the reach is the body beside the wheel
        near.append(edge if f is None or f > edge + 0.9 * INNER * R else max(f + PAD * R, edge))
        if e is not None:
            near[-1] = min(edge, ends[-1])
    lo, hi = -ends[0], ends[1]
    lo2, hi2 = _hub(s, w, lo, hi)
    if lo2 == lo:
        lo2 = -near[0]
    if hi2 == hi:
        hi2 = near[1]
    return {"lo": lo, "hi": hi, "lo2": lo2, "hi2": hi2, "rim": R * (1 + (GUARD_RIM if w.get("guard") else RIM)), "hub": HUB * R}


def within(w, g, p, n):
    """The points p (normals n) inside wheel w's region g that are not the arch over it."""
    t, r, u, _ = _polar(p, w["centre"], w["axis"])
    got = (r <= g["rim"]) & (r > g["hub"]) & (t >= g["lo"]) & (t <= g["hi"])
    facing = np.einsum("ij,ij->i", n, u)
    got &= ~((facing < -0.5) & (r > 0.9 * w["outer"])) & ~((facing < 0.1) & (r > 0.97 * w["outer"]))
    return got | ((r <= g["hub"]) & (t >= g["lo2"]) & (t <= g["hi2"]))


def _dense(s, w, count=40000):
    """Even samples of the surface near wheel w, many for a small wheel too. -> (points, normals)"""
    v = s.wco[s.wf]
    reach = 1.3 * w["outer"] + w["hi"] - w["lo"]
    v = v[np.abs(v - w["centre"]).max(axis=2).min(axis=1) <= reach]
    cr = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    area = np.linalg.norm(cr, axis=1)
    rng = np.random.default_rng(3)
    k = np.minimum(np.searchsorted(np.cumsum(area), (np.arange(count) + rng.random(count)) / count * area.sum()), len(area) - 1)
    r1, r2 = np.sqrt(rng.random(count)), rng.random(count)
    p = (1 - r1)[:, None] * v[k, 0] + (r1 * (1 - r2))[:, None] * v[k, 1] + (r1 * r2)[:, None] * v[k, 2]
    return p, cr[k] / np.maximum(area[k], 1e-18)[:, None]


def _terms(ang, oval):
    x = [np.ones(len(ang)), np.cos(ang), np.sin(ang)]
    return np.c_[tuple(x + ([np.cos(2 * ang), np.sin(2 * ang)] if oval else []))]


def _curve(val, oval):
    """val (one per slice of the turn) as a level, a lean and (oval) an oval. The slices under the axle count most: the body is
    above. -> (coefficients of _terms, how far past the curve is still the wheel: more on a wheel that wobbles), or None when
    too little of the turn shows."""
    ok = np.isfinite(val)
    if ok.sum() < 0.6 * SLICES or ok[BELOW].sum() < 0.7 * BELOW.sum():
        return None
    x, y, below = _terms(_MIDS[ok], oval), val[ok], BELOW[ok]
    base = np.where(below, 1.0, 0.4)
    w = base.copy()
    for _ in range(12):
        k = np.linalg.lstsq(x * w[:, None], y * w, rcond=None)[0]
        res = np.abs(y - x @ k)
        w = base / (1 + (res / max(1.5 * float(np.median(res[below])), 0.004)) ** 2)
    return k, TRIM + WOBBLE * max(float(np.median(res[below])) - 0.003, 0.0)


def profile(s, w):
    """The shape of wheel w past 0.6 radii, in radii: where its two sides end in each ring of radius and how far its tread
    reaches, as curves over the turn. -> {"side": {(out, ring): curve or None}, "rim": curve or None}"""
    p, n = _dense(s, w)
    R = w["outer"]
    t, r, u, ang = _polar(p, w["centre"], w["axis"])
    t, r = t / R, r / R
    sl = ((ang + np.pi) / (2 * np.pi) * SLICES).astype(int) % SLICES

    def slices(sel, x, share):
        val = np.full(SLICES, np.nan)
        for k in np.unique(sl[sel]):
            q = x[sel][sl[sel] == k]
            if len(q) >= 3:
                val[k] = np.quantile(q, share)
        return val

    out = {"side": {}, "rim": None}
    for sign, edge in ((-1, -w["lo"] / R), (1, w["hi"] / R)):
        for i, r0 in enumerate(RINGS):
            sel = (r >= r0) & (r < r0 + 0.1) & (np.abs(t * sign - edge) < SIDE + 0.25) & ((n @ w["axis"]) * sign > -0.2)
            out["side"][(sign, i)] = _curve(slices(sel, t * sign, 0.97), False)
    sel = (t >= w["lo"] / R) & (t <= w["hi"] / R) & (np.abs(r - 1) < 1.5 * BAND) & (np.einsum("ij,ij->i", n, u) > 0.3)
    out["rim"] = _curve(slices(sel, r, 0.95), True)
    return out


def stands_off(w, prof, p):
    """Which points p lie off wheel w's profile: past a side's end or past the tread, outside 0.6 radii. -> mask"""
    R = w["outer"]
    t, r, _, ang = _polar(p, w["centre"], w["axis"])
    t, r = t / R, r / R
    off = np.zeros(len(r), dtype=bool)
    ring = np.clip(((r - RINGS[0]) / 0.1).astype(int), 0, len(RINGS) - 1)
    for (sign, i), k in prof["side"].items():
        if k is not None:
            off |= (ring == i) & (t * sign > _terms(ang, False) @ k[0] + k[1])
    if prof["rim"] is not None:
        off |= r > _terms(ang, True) @ prof["rim"][0] + prof["rim"][1]
    return off & (r > RINGS[0])


def _unpolar(t, r, ang, w):
    a = np.asarray(w["axis"], dtype=float)
    e1 = np.cross(a, (0.0, 0.0, 1.0))
    e1 = e1 / max(np.linalg.norm(e1), 1e-12)
    return w["centre"] + np.outer(t, a) + np.outer(r * np.cos(ang), e1) + np.outer(r * np.sin(ang), (0.0, 0.0, 1.0))


OUT = 0.05  # the outline across a wheel is read in steps of this many radii
HEART = 0.7  # the tyre's own roundness is read from a point this far out, in radii, in the middle of its width
TURN = 100  # ... in the directions this many degrees either side of straight out
WIDE = 10  # degrees to a direction


def outline(p, w):
    """The outline across wheel w, from points p of its surface, read under the axle where no body is: a line from near the axle
    out along one side, over the tread and back along the other. -> (n, 2) of (distance from the axle, place along it) in radii,
    or None when too little of it shows."""
    t, r, _, ang = _polar(p, w["centre"], w["axis"])
    low = BELOW[((ang + np.pi) / (2 * np.pi) * SLICES).astype(int) % SLICES]
    t, r = t[low] / w["outer"], r[low] / w["outer"]
    rim = r > HEART
    if rim.sum() < 200:
        return None
    mid = (np.quantile(t[rim], 0.02) + np.quantile(t[rim], 0.98)) / 2
    way, far = np.degrees(np.arctan2(t - mid, r - HEART)), np.hypot(t - mid, r - HEART)
    at = np.arange(-TURN, TURN + 1, WIDE)
    reach = np.array([np.quantile(far[k], 0.9) if k.sum() >= 4 else np.nan for k in (np.abs(way - x) < WIDE / 2 for x in at)])
    ok = np.isfinite(reach)
    if ok.sum() < 0.9 * len(at):
        return None
    reach = np.interp(at, at[ok], reach[ok])
    round_ = np.c_[HEART + reach * np.cos(np.radians(at)), mid + reach * np.sin(np.radians(at))]
    sides = []
    for sign, end in ((-1, round_[0]), (1, round_[-1])):
        rows, x = [], end[0] - OUT
        while x > 0.1:
            k = np.abs(r - x) < OUT / 2
            if k.sum() >= 4:
                rows.append((x, mid + sign * np.quantile((t[k] - mid) * sign, 0.9)))
            x -= OUT
        sides.append(np.array(rows).reshape(-1, 2))
    return np.r_[sides[0][::-1], round_, sides[1]]


def _along(line):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]


def on_outline(p, w, line):
    """Points p against the outline: -> (place along the line, height off it, turn), radii and radians."""
    t, r, _, ang = _polar(p, w["centre"], w["axis"])
    q = np.c_[r, t] / w["outer"]
    a, d = line[:-1], np.diff(line, axis=0)
    size = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
    k = np.clip(((q[:, None] - a) * d).sum(axis=2) / size ** 2, 0, 1)
    gap = q[:, None] - a - k[:, :, None] * d
    best = np.linalg.norm(gap, axis=2).argmin(axis=1)
    i = np.arange(len(q))
    out = np.c_[-d[:, 1], d[:, 0]] / size[:, None]
    return _along(line)[best] + k[i, best] * size[best], (gap[i, best] * out[best]).sum(axis=1), ang


def off_outline(along, high, ang, w, line):
    """Back from on_outline. -> (n, 3)"""
    x = _along(line)
    k = np.clip(np.searchsorted(x, along) - 1, 0, len(line) - 2)
    d = np.diff(line, axis=0)[k]
    size = np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
    q = line[k] + d / size * (along - x[k])[:, None] + np.c_[-d[:, 1], d[:, 0]] / size * high[:, None]
    return _unpolar(w["outer"] * q[:, 1], w["outer"] * q[:, 0], ang, w)


def within_line(flat, q):
    """Which points q lie inside the closed line flat. -> mask"""
    a, b = flat, np.roll(flat, -1, axis=0)
    up = (a[:, 1] > q[:, None, 1]) != (b[:, 1] > q[:, None, 1])
    x = a[:, 0] + (q[:, None, 1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(b[:, 1] == a[:, 1], 1e-12, b[:, 1] - a[:, 1])
    return (up & (q[:, None, 0] < x)).sum(axis=1) % 2 == 1


FILL_STEP = 0.07  # points in a fill this far apart, in radii


class Fill:
    """A patch that closes the opening with the edge `ring` (points in order) on wheel w's own outline."""

    def __init__(self, ring, w, line):
        along, self.high, ang = on_outline(ring, w, line)
        self.ring, self.w, self.line = ring, w, line
        whole = _along(line)[-1]
        left = along.mean() < whole / 2
        far = along if left else whole - along
        mid = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
        turn = (ang - mid + np.pi) % (2 * np.pi) - np.pi
        o = ring.mean(axis=0)
        x, y = np.linalg.svd(ring - o, full_matrices=False)[2][:2]
        R = w["outer"]
        # the edge laid flat, three ways: seen along the axle, rolled out, seen straight on; each with its way back to the outline
        self.maps = [
            (np.c_[far * np.cos(ang), far * np.sin(ang)],
             lambda q, h: off_outline(*(lambda d: (d if left else whole - d, h, np.arctan2(q[:, 1], q[:, 0])))(np.hypot(q[:, 0], q[:, 1])), w, line)),
            (np.c_[turn, along], lambda q, h: off_outline(q[:, 1], h, q[:, 0] + mid, w, line)),
            (np.c_[(ring - o) @ x, (ring - o) @ y] / R, lambda q, h: self.onto(o + R * (np.outer(q[:, 0], x) + np.outer(q[:, 1], y)), h)),
        ]
        # not a hub's end, nor a hole that goes over onto both sides
        self.fits = bool((_polar(ring, w["centre"], w["axis"])[1] > 0.6 * R).mean() > 0.5 and far.max() < 0.9 * whole)

    def onto(self, p, high):
        along, _, ang = on_outline(p, self.w, self.line)
        return off_outline(along, high, ang, self.w, self.line)

    def apart(self, more, f):
        """How far the triangles f (over the edge's points, then more) lie off the outline, on average over their area, in radii."""
        v = np.r_[self.ring, more][f]
        area = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
        mix = np.array([(1, 1, 1), (3, 3, 0), (0, 3, 3), (3, 0, 3)], dtype=float)
        p = np.einsum("kj,ijd->ikd", mix / mix.sum(axis=1)[:, None], v).reshape(-1, 3)
        _, high, _ = on_outline(p, self.w, self.line)
        return float((np.abs(high).reshape(-1, len(mix)).mean(axis=1) * area).sum() / max(area.sum(), 1e-18))

    def lift(self, k, q, share=1.0):
        """Flat points of map k in space, bent to meet the edge: less the further from it."""
        flat, back = self.maps[k]
        d = np.linalg.norm(q[:, None] - flat, axis=2)
        near = 1 / np.maximum(d, 1e-4) ** 3
        bend = (near * np.clip(self.high, -0.06, 0.06)).sum(axis=1) / near.sum(axis=1) * np.exp(-d.min(axis=1, initial=9.0) / 0.1)
        return back(q, share * bend)

    def spread(self, k, most):
        """Even inner points of map k, at most that many, for an edge that does not cross itself there. -> (flat, in space)"""
        a = self.maps[k][0]
        b = np.roll(a, -1, axis=0)
        lo, hi = a.min(axis=0), a.max(axis=0)
        step = max(FILL_STEP, float((hi - lo).max()) / 60)
        while True:
            x, y = np.meshgrid(np.arange(lo[0], hi[0] + step, step), np.arange(lo[1], hi[1] + step, step * 0.866))
            x = x + (np.arange(len(x)) % 2)[:, None] * step / 2
            q = np.c_[x.ravel(), y.ravel()]
            q = q[within_line(a, q)]
            t = np.clip(((q[:, None] - a) * (b - a)).sum(axis=2) / np.maximum(((b - a) ** 2).sum(axis=1), 1e-12), 0, 1)
            d = np.linalg.norm(q[:, None] - a - t[:, :, None] * (b - a), axis=2)
            q = q[d.min(axis=1, initial=9.0) > 0.4 * step]
            if len(q) <= most:
                return q, self.lift(k, q)
            step *= 1.2

    def webs(self, top):
        """For an edge that crosses itself: coarser rings part of the way to the middle, and the middle. -> yields (where they
        lie on the outline, where they lie on the fan with the middle `top`, triangles over the edge's points, then these)"""
        n = len(self.ring)
        for k, (flat, _) in enumerate(self.maps):
            for part, size in ((0.5, 3), (0.75, 3), (0.5, 6), (0.75, 6), (0.3, 6)):
                m = max(n // size, 3)
                at = [i * n // m for i in range(m + 1)]
                mid = flat.mean(axis=0)
                q = np.r_[[mid + part * (flat[at[i]:at[i + 1]].mean(axis=0) - mid) for i in range(m)], [mid]]
                of = np.repeat(np.arange(m), np.diff(at))
                f = [(i, (i + 1) % n, n + of[i]) for i in range(n)]
                f += [((i + 1) % n, n + of[(i + 1) % n], n + of[i]) for i in range(n) if of[i] != of[(i + 1) % n]]
                f += [(n + i, n + (i + 1) % m, n + m) for i in range(m)]
                fan = np.r_[[top + part * (self.ring[at[i]:at[i + 1]].mean(axis=0) - top) for i in range(m)], [top]]
                yield self.lift(k, q, 0.5), fan, np.array(f)


def flaws(p, f):
    """Of the triangles f over points p: (folds, two that share an edge turned more than 150 degrees; thin ones; ones with no
    area), and which triangles they are."""
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    area = np.linalg.norm(n, axis=1)
    n = n / np.maximum(area, 1e-18)[:, None]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    key = e.min(axis=1) * len(p) + e.max(axis=1)
    o = np.argsort(key, kind="stable")
    face = np.tile(np.arange(len(f)), 3)[o]
    m = np.where(key[o][1:] == key[o][:-1])[0]
    fold = (n[face[m]] * n[face[m + 1]]).sum(axis=1) < np.cos(np.radians(150))
    longest = np.linalg.norm(p[f] - p[np.roll(f, -1, axis=1)], axis=2).max(axis=1)
    thin = area < 0.02 * longest ** 2
    bad = thin.copy()
    bad[face[m][fold]] = bad[face[m + 1][fold]] = True
    return (int(fold.sum()), int(thin.sum()), int((area <= 1e-12 * longest.max() ** 2).sum())), bad


def _edge_ids(s, f):
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    return e[:, 0] * len(s.wco) + e[:, 1]


def lone(s, owner, mine):
    """owner (one per face: a piece's number, -1 the body) with each single triangle that is cut off from its own kind given to
    what it touches: on its own it cannot be closed. Only between the pieces mine and the body. -> owner"""
    owner = owner.copy()
    e = _edge_ids(s, s.wf)
    order = np.argsort(e, kind="stable")
    face = np.tile(np.arange(len(s.wf)), 3)[order]
    same_edge = np.where(e[order][1:] == e[order][:-1])[0]
    a, b = face[same_edge], face[same_edge + 1]
    a, b = np.r_[a, b], np.r_[b, a]
    may = np.isin(owner, [-1, *mine])
    for _ in range(2):
        kin = np.zeros(len(owner), dtype=bool)
        kin[a[owner[a] == owner[b]]] = True
        k = np.where(~kin[a] & may[a] & may[b] & (owner[a] != owner[b]))[0]
        if not len(k):
            break
        owner[a[k]] = owner[b[k]]
    return owner


def trimmed(s, idx, w):
    """Of wheel w's faces idx, those that are the body's: off its profile, in a patch big enough to see (a speck stays, so the
    seam is not frayed), and the loose shreds that leaves. A point where the seam would touch itself goes to the body too.
    -> mask over idx"""
    f = s.wf[idx]
    v = s.wco[f]
    area = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
    off = stands_off(w, w["profile"], v.mean(axis=1))
    k = np.where(off)[0]
    if len(k):
        _, inv = np.unique(_joined(len(s.wco), f[k])[f[k][:, 0]], return_inverse=True)
        off[k[(np.bincount(inv, weights=area[k]) < SPECK * area.sum())[inv]]] = False
        body = np.ones(len(s.wf), dtype=bool)
        body[idx] = False
        k = np.where(off)[0]
        if len(k):  # a patch that is joined to nothing of the body is the wheel's own
            _, inv = np.unique(_joined(len(s.wco), f[k])[f[k][:, 0]], return_inverse=True)
            held = np.zeros(inv.max() + 1, dtype=bool)
            held[np.tile(inv, 3)[np.isin(_edge_ids(s, f[k]), _edge_ids(s, s.wf[body]))]] = True
            off[k[~held[inv]]] = False
    e0 = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, first, inv = np.unique(e0[:, 0] * len(s.wco) + e0[:, 1], return_index=True, return_inverse=True)
    for _ in range(8 if off.any() else 0):
        n, m = np.bincount(inv), np.bincount(inv, weights=np.tile(off, 3))
        seam = e0[first[(m > 0) & (m < n)]]
        pinch = np.bincount(seam.ravel(), minlength=len(s.wco)) > 2
        more = pinch[f].any(axis=1) & ~off
        if not more.any():
            break
        off |= more
    keep = np.where(~off)[0]
    off[keep[shreds(s, idx[keep], w)]] = True
    return off


def shreds(s, idx, w):
    """Of wheel w's faces idx, those of a loose part that lies past 0.6 radii and does not go round the turn. -> mask over idx"""
    if not len(idx):
        return np.zeros(0, dtype=bool)
    f = s.wf[idx]
    v = s.wco[f]
    area = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
    _, inv = np.unique(_joined(len(s.wco), f)[f[:, 0]], return_inverse=True)
    size = np.bincount(inv, weights=area)
    _, r, _, ang = _polar(v.mean(axis=1), w["centre"], w["axis"])
    far = np.bincount(inv, weights=r * area) / np.maximum(size, 1e-18) > RINGS[0] * w["outer"]
    turn = np.zeros((len(size), 24), dtype=bool)
    turn[inv, ((ang + np.pi) / (2 * np.pi) * 24).astype(int) % 24] = True
    bad = far & (turn.sum(axis=1) < 18)
    bad[int(np.argmax(size))] = False
    return bad[inv]


def _joined(n, f):
    """One label per point for each part of the faces f that is joined up."""
    lab = np.arange(n)
    while True:
        m = lab[f].min(axis=1)
        new = lab.copy()
        for k in range(3):
            np.minimum.at(new, f[:, k], m)
        new = new[new]
        if np.array_equal(new, lab):
            return lab
        lab = new


def scraps(s, rest, wheels):
    """Bits the cut left on their own beside a wheel (a rim that wobbles past the flat cut, a shred of the tread): parts of
    the faces `rest` (mask) joined to nothing else that lie wholly beside one wheel and are small beside it. wheels:
    [(wheel, region, its faces' area)]. -> the wheel each face goes to, -1 for none."""
    out = np.full(len(s.wf), -1)
    idx = np.where(rest)[0]
    if not len(idx):
        return out
    f = s.wf[idx]
    lab = _joined(len(s.wco), f)[f[:, 0]]
    _, inv = np.unique(lab, return_inverse=True)
    v = s.wco[f]
    size = np.bincount(inv, weights=np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1))
    for k, (w, g, area) in enumerate(wheels):
        ok = np.ones(len(size), dtype=bool)
        # a bar of the frame over the tyre, cut off at both of the wheel's ends, is the body's
        t, r, _, _ = _polar(v.mean(axis=1), w["centre"], w["axis"])
        lo, hi, near = np.full(len(size), np.inf), np.full(len(size), -np.inf), np.full(len(size), np.inf)
        np.minimum.at(lo, inv, t)
        np.maximum.at(hi, inv, t)
        np.minimum.at(near, inv, r)
        ok &= ~((near > 0.85 * w["outer"]) & (hi - lo > 0.6 * (g["hi"] - g["lo"])))
        for c in range(3):
            t, r, _, _ = _polar(v[:, c], w["centre"], w["axis"])
            far = (r > 1.05 * g["rim"]) | (t < g["lo2"] - SCRAP * w["outer"]) | (t > g["hi2"] + SCRAP * w["outer"])
            ok[inv[far]] = False
        ok &= size < 0.3 * area
        if w.get("guard"):  # a shred of the guard is the body's
            ok &= near < 0.85 * w["outer"]
        out[idx[ok[inv]]] = k
    return out


def faces(s, w, g=None):
    """The faces that belong to wheel w: those within its region, joined to it or not, without a lip of the arch that dips
    into it (a small patch far from the axle). -> mask over s.wf."""
    v = s.wco[s.wf]
    cr = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    area = np.linalg.norm(cr, axis=1)
    mid = v.mean(axis=1)
    got = within(w, g or region(s, w), mid, cr / np.maximum(area, 1e-18)[:, None])
    idx = np.where(got)[0]
    if not len(idx):
        return got
    lab = _joined(len(s.wco), s.wf[idx])
    f = s.wf[idx]
    _, inv = np.unique(lab[f[:, 0]], return_inverse=True)
    size = np.bincount(inv, weights=area[idx])
    near = np.full(len(size), np.inf)
    _, r, _, _ = _polar(mid[idx], w["centre"], w["axis"])
    np.minimum.at(near, inv, r)
    got[idx[~((size >= 0.1 * size.max()) | (near < 0.85 * w["outer"]))[inv]]] = False
    return got


def trim(s, mine, w):
    """The faces mine (mask) of wheel w without what stands off its profile (trimmed), unless that would fray the wheel: a rim
    too uneven to read keeps its faces. -> mask"""
    idx = np.where(mine)[0]
    out = mine.copy()
    out[idx[trimmed(s, idx, w)]] = False
    return out if carries(s, out, w)[2] <= max(carries(s, mine, w)[2] + FRAY, 1.0) else mine


def carries(s, mine, w):
    """What the faces mine (mask) hold that is not the wheel. -> (lump: the surface between hub and tyre that stands far over
    what the rest of the turn has, share of the tyre's; peak: its fullest slice, times the middle one; join: how long the wheel
    runs on into the body out at the tyre, in turns of the rim)."""
    f = s.wf[mine]
    v = s.wco[f]
    area = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
    _, r, _, ang = _polar(v.mean(axis=1), w["centre"], w["axis"])
    R = w["outer"]
    sl = ((ang + np.pi) / (2 * np.pi) * 24).astype(int) % 24
    mid = (r > 0.2 * R) & (r < 0.8 * R)
    c = np.bincount(sl[mid], weights=area[mid], minlength=24)
    med = max(float(np.median(c)), 1e-12)
    lump = float(np.clip(c - 2 * med, 0, None).sum() / max(area[r >= 0.8 * R].sum(), 1e-12))
    e = np.sort(np.concatenate([s.wf[:, [0, 1]], s.wf[:, [1, 2]], s.wf[:, [2, 0]]]), axis=1)
    _, first, inv = np.unique(e[:, 0] * len(s.wco) + e[:, 1], return_index=True, return_inverse=True)
    n, k = np.bincount(inv), np.bincount(inv, weights=np.tile(mine, 3))
    b = e[first[(k > 0) & (k < n)]]
    p, q = s.wco[b[:, 0]], s.wco[b[:, 1]]
    _, br, _, _ = _polar((p + q) / 2, w["centre"], w["axis"])
    join = float(np.linalg.norm(p - q, axis=1)[br >= 0.65 * R].sum() / (2 * np.pi * R))
    return lump, float(c.max() / med), join


def clean(s, mine, w):
    """The faces mine are the wheel and nothing else to speak of (carries)."""
    lump, peak, join = carries(s, mine, w)
    if not _middle_one(s, w["ax"], w["centre"], w["radius"]):
        return join <= MAX_JOIN
    return join <= MAX_JOIN_MID and not (lump > MAX_LUMP and peak > MAX_PEAK)


def inside(s, w):
    """The welded points of wheel w's faces. -> mask"""
    out = np.zeros(len(s.wco), dtype=bool)
    out[np.unique(s.wf[faces(s, w)])] = True
    return out


def _hub(s, w, lo, hi):
    """How far out a round hub stands past the outer face: steps while what is there is round. A wheel near the middle line
    has a fork on each side and keeps its own width."""
    ax, R = w["ax"], w["outer"]
    side = w["centre"][ax] - s.mid[ax]
    half = float(s.hi[ax] - s.lo[ax]) / 2
    if abs(side) < max(0.5 * w["radius"], 0.2 * half):
        return lo, hi
    out = 1.0 if side * w["axis"][ax] > 0 else -1.0
    t, r, u, ang = _polar(s.p, w["centre"], w["axis"])
    edge = hi if out > 0 else -lo
    at_ = t * out
    end = edge
    while end - edge < 0.6 * R:
        sel = (at_ >= end) & (at_ < end + STEP * R) & (r <= HUB * R)
        beyond = (at_ >= end) & (at_ < end + STEP * R) & (r > HUB * R) & (r < R)
        if sel.sum() < 4 or _slices(ang, sel)[::1].mean() < 0.4 or beyond.sum() > sel.sum():
            break
        end += STEP * R
    return (lo, end) if out > 0 else (-end, hi)
