"""A 3D grid of cells stored only where the surface is: bricks of BRICK cells on a side, kept where texels lie or a
few cells from them, every other cell taken to be 0.

srcproject's smooth surface fields (surface_correction, _smooth_mean) sum texels into a grid of cells a few millimetres
across over the model's bounds, box-blur it (face._box3) and read it back at the texels. Held dense, that grid grows
with the cube of the model's size: about 535 million cells, 4.3 GB a channel, at 12 mm over a 10 m building, nearly all
of them empty. The texels lie on the surface, so the cells a blur can reach are a thin shell round it.

Bricks.box3 gives the same numbers as face._box3, bit for bit: face._box3 blurs each line of cells as the difference
of two running sums, and a running sum does not change over cells that are 0, so each brick's sums start from the sum
the line carried into it and add the same values in the same order. Cells beyond the reach of every texel are 0 in the
dense grid too (an empty window gives a difference of equal sums, exactly 0), and they are never read. That holds
while the values are finite; callers use the dense grid when they are not."""

from __future__ import annotations

from typing import Any

import numpy as np

BRICK = 8   # cells on a side of a brick
REACH = 6   # cells round each texel's cell that are kept: the furthest three box blurs of radius 2 carry a value


class Bricks:
    """The bricks of a grid of `dims` cells that hold the cells within REACH of the cells `idx` (n, 3). Arrays on it
    have the shape (bricks, BRICK, BRICK, BRICK, ...): a grid's cells, brick by brick."""

    def __init__(self, idx: np.ndarray, dims: tuple[int, int, int]):
        B = BRICK
        self.dims = dims
        self.nb = tuple(-(-d // B) for d in dims)
        have = np.zeros(self.nb, dtype=bool)
        lo = np.maximum(idx - REACH, 0) // B
        hi = np.minimum(idx + REACH, np.array(dims) - 1) // B
        mid = idx // B
        for bx in (lo[:, 0], mid[:, 0], hi[:, 0]):  # REACH < BRICK: a cell's reach spans at most three bricks an axis
            for by in (lo[:, 1], mid[:, 1], hi[:, 1]):
                for bz in (lo[:, 2], mid[:, 2], hi[:, 2]):
                    have[bx, by, bz] = True
        self.coord = np.argwhere(have)  # (K, 3), in C order
        self.count = len(self.coord)
        self.id = np.full(self.nb, -1, dtype=np.int64)
        self.id[tuple(self.coord.T)] = np.arange(self.count)
        self.size = self.count * B ** 3

    def key(self, idx: np.ndarray) -> np.ndarray:
        """The place of the cells idx (n, 3) in an array on the bricks, flattened to one value per cell."""
        B = BRICK
        b = self.id[tuple((idx // B).T)]
        if (b < 0).any():
            raise ValueError("a cell outside the kept bricks was asked for")
        loc = idx % B
        return ((b * B + loc[:, 0]) * B + loc[:, 1]) * B + loc[:, 2]

    def total(self, key: np.ndarray, wt: np.ndarray | None = None) -> np.ndarray:
        """np.bincount over the cells, as the dense grid's: the same sums, added in the same order."""
        B = BRICK
        return np.bincount(key, weights=wt, minlength=self.size).reshape((self.count, B, B, B))

    def box3(self, a: np.ndarray, r: int) -> np.ndarray:
        """face._box3(a, r) on the bricks: a box blur of radius r along the three cell axes, edges clamped."""
        out = a.astype(np.float64)
        for axis in range(3):
            out = self._line(out, axis, r)
        return out

    def _line(self, a: np.ndarray, axis: int, r: int) -> np.ndarray:
        """One axis of face._box3. The dense blur pads each line with r + 1 copies of its first cell and r of its last,
        takes the running sum c and gives (c[i + 2r + 1] - c[i]) / (2r + 1). Here each brick is done with the r + 1
        cells before it and the r after it (taken from its neighbours, or the clamped edge), and its running sum
        starts from `pre`: the line's running sum just before those r + 1 cells."""
        B = BRICK
        if 2 * r + 2 > B:
            raise ValueError("box radius too large for the brick size")
        n = self.dims[axis]
        others = [x for x in range(3) if x != axis]
        rest = a.shape[4:]
        lines = np.moveaxis(a, 1 + axis, 1)  # (K, B along axis, B, B, ...)
        out = np.zeros_like(a)
        out_lines = np.moveaxis(out, 1 + axis, 1)
        pre = np.zeros((self.nb[others[0]], self.nb[others[1]], B, B) + rest)
        col = self.coord[:, others]
        step = self.coord[:, axis]
        order = np.argsort(step, kind="stable")
        bounds = np.searchsorted(step[order], np.arange(self.nb[axis] + 1))
        q0 = np.arange(B + 2 * r + 1) - (r + 1)  # the window's places along the line, from the brick's first cell
        nbr = np.moveaxis(self.id, axis, 0)  # brick ids, the step first
        for t in range(self.nb[axis]):
            ids = order[bounds[t]:bounds[t + 1]]
            if ids.size:
                c0, c1 = col[ids, 0], col[ids, 1]
                q = t * B + q0
                cq = np.clip(q, 0, n - 1)
                which, loc = cq // B - t, cq % B  # -1, 0 or 1: the brick before, this one or the one after
                seg = np.zeros((ids.size, q.size, B, B) + rest)
                for w in (-1, 0, 1):
                    at = np.flatnonzero((which == w) & (q <= n + r - 1))
                    if not at.size:
                        continue
                    if w == 0:
                        seg[:, at] = lines[ids][:, loc[at]]
                        continue
                    if not 0 <= t + w < self.nb[axis]:
                        continue
                    b = nbr[t + w][c0, c1]
                    ok = np.flatnonzero(b >= 0)
                    if ok.size:
                        seg[ok[:, None], at[None, :]] = lines[b[ok][:, None], loc[at][None, :]]
                c = np.cumsum(np.concatenate([pre[c0, c1][:, None], seg], axis=1), axis=1)
                del seg
                res = (c[:, 2 * r + 2:2 * r + 2 + B] - c[:, 1:1 + B]) / (2 * r + 1)
                past = t * B + np.arange(B) >= n
                if past.any():
                    res[:, past] = 0.0
                out_lines[ids] = res
                pre[c0, c1] = c[:, B]
                del c, res
            if t + 1 < self.nb[axis]:
                # a line whose next brick is not kept still carries the last r + 1 cells of this brick into its sum
                here = nbr[t]
                nxt = nbr[t + 1]
                carry = np.argwhere((here >= 0) & (nxt < 0))
                if carry.size:
                    b = here[carry[:, 0], carry[:, 1]]
                    s = pre[carry[:, 0], carry[:, 1]]
                    for j in range(B - r - 1, B):
                        s = s + lines[b, j]
                    pre[carry[:, 0], carry[:, 1]] = s
        return out

    def read(self, grid: np.ndarray, f: np.ndarray) -> np.ndarray:
        """srcproject._trilinear_all on the bricks: every channel of grid (bricks, B, B, B, c) at the fractional cells
        f (n, 3), with the same corners, weights and order of sums."""
        dims = np.array(self.dims)
        f = np.clip(f, 0, dims - 1)
        i0 = np.floor(f).astype(int)
        i1 = np.minimum(i0 + 1, dims - 1)
        t = f - i0
        flat = grid.reshape(-1, grid.shape[4])
        out: Any = 0.0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    ix = i1[:, 0] if dx else i0[:, 0]
                    iy = i1[:, 1] if dy else i0[:, 1]
                    iz = i1[:, 2] if dz else i0[:, 2]
                    wgt = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * (t[:, 2] if dz else 1 - t[:, 2])
                    out = out + flat.take(self.key(np.stack([ix, iy, iz], 1)), axis=0) * wgt[:, None]
        return out
