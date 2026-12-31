"""VGAC: pure-torch port of Direct3D-V3's surface_cover.cu (cover(tri, r, offsets, total)), so no compiled extension is needed.

Same rule as the kernel: project each triangle along its dominant normal axis, clip it to every grid square of its
bounding box (Sutherland-Hodgman, float64), and cover the depth span of each clipped piece. Pair = (cell key << 31) | face.
The count call and the emit call share one computation (cached on the triangle tensor).
"""
import torch

triangle_bits = 31
_CACHE = {}
_CHUNK = 1 << 19  # (triangle, square) candidates per pass


def _clip(px, py, pz, cnt, axis, bound, lower):
    # px,py,pz: [N, 12]; cnt: [N]; returns the clipped polygon
    N = px.shape[0]
    ar = torch.arange(N, device=px.device)
    ox = torch.zeros_like(px); oy = torch.zeros_like(py); oz = torch.zeros_like(pz)
    n = torch.zeros_like(cnt)
    coord = px if axis == 0 else py
    for i in range(12):
        live = i < cnt
        if not live.any():
            break
        prev = (i + cnt - 1) % cnt.clamp_min(1)
        ax, ay, az, ac = px[ar, prev], py[ar, prev], pz[ar, prev], coord[ar, prev]
        bx, by, bz, bc = px[:, i], py[:, i], pz[:, i], coord[:, i]
        da = ac - bound
        db = bc - bound
        ai = da >= 0 if lower else da <= 0
        bi = db >= 0 if lower else db <= 0
        cross = live & (ai != bi)
        t = da / torch.where(cross, da - db, torch.ones_like(da))
        m = cross & (n < 12)
        idx = n.clamp_max(11)
        ox[ar[m], idx[m]] = (ax + t * (bx - ax))[m]
        oy[ar[m], idx[m]] = (ay + t * (by - ay))[m]
        oz[ar[m], idx[m]] = (az + t * (bz - az))[m]
        n = n + m.long()
        m = live & bi & (n < 12)
        idx = n.clamp_max(11)
        ox[ar[m], idx[m]] = bx[m]
        oy[ar[m], idx[m]] = by[m]
        oz[ar[m], idx[m]] = bz[m]
        n = n + m.long()
    return ox, oy, oz, n


def _cell(v, r):
    return torch.floor(v).clamp(0, r - 1).long()


def _compute(tri, r):
    dev = tri.device
    T = tri.shape[0]
    v = tri.double()
    e1 = v[:, 1] - v[:, 0]
    e2 = v[:, 2] - v[:, 0]
    nrm = torch.linalg.cross(e1, e2)
    z = nrm.abs().argmax(1)  # first index on ties, as the kernel's strict > keeps the lower axis
    ok = nrm.gather(1, z[:, None])[:, 0] != 0
    x = (z + 1) % 3
    y = (z + 2) % 3
    P = v * r
    X = P.gather(2, x[:, None, None].expand(T, 3, 1))[..., 0]
    Y = P.gather(2, y[:, None, None].expand(T, 3, 1))[..., 0]
    Z = P.gather(2, z[:, None, None].expand(T, 3, 1))[..., 0]
    x0 = _cell(X.min(1).values, r); x1 = _cell(X.max(1).values, r)
    y0 = _cell(Y.min(1).values, r); y1 = _cell(Y.max(1).values, r)
    w = x1 - x0 + 1
    area = torch.where(ok, w * (y1 - y0 + 1), torch.zeros_like(w))
    counts = torch.zeros(T, dtype=torch.long, device=dev)
    keys_out, tid_out = [], []
    starts = torch.cumsum(area, 0) - area
    total = int(area.sum())
    tris = torch.nonzero(area > 0)[:, 0]
    # split triangles into groups of about _CHUNK candidates
    ca = torch.cumsum(area[tris], 0)
    bounds = torch.searchsorted(ca, torch.arange(_CHUNK, int(ca[-1]) + _CHUNK, _CHUNK, device=dev)).tolist() if len(tris) else []
    lo = 0
    for hi in bounds + [len(tris)]:
        hi = min(max(hi + 1, lo + 1), len(tris))
        if lo >= len(tris):
            break
        ids = tris[lo:hi]
        lo = hi
        a = area[ids]
        tid = torch.repeat_interleave(ids, a)
        k = torch.arange(len(tid), device=dev) - torch.repeat_interleave(torch.cumsum(a, 0) - a, a)
        ix = x0[tid] + k % w[tid]
        iy = y0[tid] + torch.div(k, w[tid], rounding_mode="floor")
        px = torch.zeros((len(tid), 12), dtype=torch.float64, device=dev)
        py = torch.zeros_like(px); pz = torch.zeros_like(px)
        px[:, :3] = X[tid]; py[:, :3] = Y[tid]; pz[:, :3] = Z[tid]
        cnt = torch.full((len(tid),), 3, dtype=torch.long, device=dev)
        ixd = ix.double(); iyd = iy.double()
        px, py, pz, cnt = _clip(px, py, pz, cnt, 0, ixd, True)
        px, py, pz, cnt = _clip(px, py, pz, cnt, 0, ixd + 1, False)
        px, py, pz, cnt = _clip(px, py, pz, cnt, 1, iyd, True)
        px, py, pz, cnt = _clip(px, py, pz, cnt, 1, iyd + 1, False)
        keep = cnt > 0
        valid = torch.arange(12, device=dev)[None] < cnt[:, None]
        low = torch.where(valid, pz, torch.full_like(pz, float("inf"))).min(1).values
        high = torch.where(valid, pz, torch.full_like(pz, float("-inf"))).max(1).values
        tid, ix, iy = tid[keep], ix[keep], iy[keep]
        s = _cell(low[keep], r); e = _cell(high[keep], r)
        span = e - s + 1
        counts.index_add_(0, tid, span)
        rep_t = torch.repeat_interleave(tid, span)
        off = torch.arange(len(rep_t), device=dev) - torch.repeat_interleave(torch.cumsum(span, 0) - span, span)
        iz = torch.repeat_interleave(s, span) + off
        rx = torch.repeat_interleave(ix, span); ry = torch.repeat_interleave(iy, span)
        axes = torch.stack((torch.repeat_interleave(x[tid], span), torch.repeat_interleave(y[tid], span),
                            torch.repeat_interleave(z[tid], span)), 1)
        p = torch.zeros((len(rep_t), 3), dtype=torch.long, device=dev)
        p.scatter_(1, axes, torch.stack((rx, ry, iz), 1))
        key = (p[:, 0] * r + p[:, 1]) * r + p[:, 2]
        keys_out.append((key << triangle_bits) | rep_t)
    pairs = torch.cat(keys_out) if keys_out else torch.empty(0, dtype=torch.long, device=dev)
    return counts, pairs


def cover(tri, r, offsets, total):
    assert tri.is_cuda and tri.dtype == torch.float32 and tri.dim() == 3 and tri.shape[1:] == (3, 3)
    key = (tri.data_ptr(), tri.shape[0], r)
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = _compute(tri, r)
    counts, pairs = _CACHE[key]
    if total < 0:
        return counts
    assert pairs.numel() == total, (pairs.numel(), total)
    _CACHE.clear()
    return pairs


def clear():
    """Drop the cached counts and pairs (the caller does this after its two calls, also when it stops between them)."""
    _CACHE.clear()
