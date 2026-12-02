"""Give every UV island a wider gutter without touching a texel inside any island.

The texture_padding check fails when the empty texels between islands (the gutter) are too few. Re-baking onto a new layout
fixes that but resamples every map. This module moves the islands instead: each keeps its shape, size and orientation and
is shifted by a whole number of texels (an even number, so a half-size map such as the occlusion map moves by whole texels
too). The texels of each island are copied to the new place unchanged in every map and in the images inside the GLB, the
UV coordinates move by exactly that many texels, and the new gutter is filled by growing the edge texels outward.
Nothing is baked or filtered. When the islands cannot be placed with the wanted gutter, or the result does not measure up,
the model is left as it is and the reason is returned.
"""
from __future__ import annotations

import io
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import atomicfile, imaging

OVERLAP_KEEP = 0.85  # the share of an island's texels that must have been its own before the move
STEP = 2  # islands move in steps of this many texels of the layout size
WINDOW = 32  # cells around an island the spot search looks in first
FFT_NOISE = 8.0  # bounds the rounding error of an overlap count; a larger value sends more searches to the whole sheet


def _grow(mask: np.ndarray, r: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(r):
        o = out.copy()
        o[1:] |= out[:-1]
        o[:-1] |= out[1:]
        out = o.copy()
        o[:, 1:] |= out[:, :-1]
        o[:, :-1] |= out[:, 1:]
        out = o
    return out


def _texels(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """(island labels, texels of each, label -> its rows and columns in reading order), from one sort of the sheet."""
    ys, xs = np.nonzero(labels > 0)
    lab = labels[ys, xs]
    order = np.argsort(lab, kind="stable")
    ids, start, counts = np.unique(lab[order], return_index=True, return_counts=True)
    ys, xs = ys[order].astype(np.int32), xs[order].astype(np.int32)
    return ids, counts, {int(i): (ys[s:s + n], xs[s:s + n]) for i, s, n in zip(ids, start, counts)}


def _smooth(n: int) -> int:
    """The smallest length from n up with no prime factor above 5, which the transform handles fast and with little rounding."""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def _overlap(occ: np.ndarray, md: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """How many taken cells the island would cover at each place of the sheet (or of a part of it)."""
    pad = np.zeros(shape, np.float32)
    pad[:md.shape[0], :md.shape[1]] = md
    return np.fft.irfft2(np.fft.rfft2(occ.astype(np.float32), s=shape) * np.conj(np.fft.rfft2(pad)), s=shape)


def _nearest_spot(occ: np.ndarray, taken: int, md: np.ndarray, oy: int, ox: int) -> tuple[int, int] | None:
    """The free place nearest to (oy, ox), the first in reading order of equally near ones, or None. The neighbourhood is
    searched first and its answer taken only when no nearer place can lie outside it; otherwise the whole sheet decides.
    Counts come from a float32 transform, so the neighbourhood is used only while rounding cannot turn either answer.
    taken: at least the number of taken cells of occ."""
    c = occ.shape[0]
    h, w = md.shape
    if FFT_NOISE * np.finfo(np.float32).eps * math.sqrt(float(taken) * float(md.sum())) < 0.5:
        for r in (WINDOW, 4 * WINDOW):
            y0, x0, y1, x1 = max(oy - r, 0), max(ox - r, 0), min(oy + r, c - h), min(ox + r, c - w)
            if y1 < y0 or x1 < x0:
                continue
            shape = (_smooth(y1 + h - y0), _smooth(x1 + w - x0))
            if 4 * shape[0] * shape[1] > c * c:  # bounds what an unsuccessful look adds to the search of the whole sheet
                break
            ov = _overlap(occ[y0:y1 + h, x0:x1 + w], md, shape)[:y1 - y0 + 1, :x1 - x0 + 1]
            cy, cx = np.nonzero(ov < 0.5)
            if len(cy):
                d = (cy + y0 - oy) ** 2 + (cx + x0 - ox) ** 2
                k = int(np.argmin(d))
                if d[k] <= r * r:
                    return int(cy[k] + y0), int(cx[k] + x0)
    ok = _overlap(occ, md, (c, c)) < 0.5
    ok[c - h + 1:, :] = False
    ok[:, c - w + 1:] = False
    if not ok.any():
        return None
    cy, cx = np.nonzero(ok)
    k = int(np.argmin((cy - oy) ** 2 + (cx - ox) ** 2))
    return int(cy[k]), int(cx[k])


def plan(labels: np.ndarray, need: int) -> tuple[dict[int, tuple[int, int]] | None, str | None]:
    """Island label -> (rows, columns) to move it by, in texels (multiples of STEP), so that every pair of islands is at
    least `need` texels apart; or (None, reason). Largest islands first, each at the allowed spot nearest to where it is."""
    c = labels.shape[0] // STEP
    r = int(math.ceil(need / (2.0 * STEP)))  # each island grown by r cells on every side: apart by at least 2 r cells
    ids, counts, texels = _texels(labels)
    occ = np.zeros((c, c), bool)
    taken = 0
    shifts: dict[int, tuple[int, int]] = {}
    for i in ids[np.argsort(-counts)]:
        ys, xs = texels[int(i)]
        y0, y1, x0, x1 = int(ys[0]) // STEP, int(ys[-1]) // STEP + 1, int(xs.min()) // STEP, int(xs.max()) // STEP + 1
        m = np.zeros((y1 - y0, x1 - x0), bool)
        m[ys // STEP - y0, xs // STEP - x0] = True
        md = _grow(np.pad(m, r), r)
        h, w = md.shape
        oy, ox = y0 - r, x0 - r
        if h > c or w > c:
            return None, "an island is larger than the sheet allows"
        if 0 <= oy and 0 <= ox and oy + h <= c and ox + w <= c and not (occ[oy:oy + h, ox:ox + w] & md).any():
            py, px = oy, ox
        else:
            spot = _nearest_spot(occ, taken, md, oy, ox)
            if spot is None:
                return None, "no room to separate the islands without scaling them"
            py, px = spot
        occ[py:py + h, px:px + w] |= md
        taken += int(md.sum())
        shifts[int(i)] = ((py - oy) * STEP, (px - ox) * STEP)
    return shifts, None


class _Move:
    """How every map of one size is read when the islands move: `take`, the texel each texel is copied from (-1: none),
    and `cover`, the texels an island or its filled edge reaches. labels and new_mask (the texels the moved islands cover)
    are `scale` times the layout size (the shifts are in layout texels). `fits` is False when a shift is not a whole
    number of texels at this size."""

    def __init__(self, labels: np.ndarray, shifts: dict[int, tuple[int, int]], new_mask: np.ndarray, scale: float):
        self.fits = all(dy * scale == int(dy * scale) and dx * scale == int(dx * scale) for dy, dx in shifts.values())
        if not self.fits:
            return
        size = labels.shape[0]
        _, _, texels = _texels(labels)
        owner = np.full(labels.shape, -1, np.int32)
        covered = new_mask.copy()
        for i, (dy, dx) in shifts.items():
            if i not in texels:
                continue
            ys, xs = texels[i]
            ty, tx = ys + int(dy * scale), xs + int(dx * scale)
            owner[ty, tx] = ys * size + xs
            covered[ty, tx] = True  # a copied texel is never overwritten by the fill
        place = np.arange(size * size, dtype=np.int32).reshape(size, size)
        source = imaging.dilate(place, covered, imaging.dilation_px(size))  # a filled texel holds the place it copies
        self.cover = covered | (source != place)
        self.take = owner.ravel()[source]

    def apply(self, arr: np.ndarray) -> np.ndarray:
        """arr with the texels of each island copied to its shifted place, then the gutter filled from the edge texels."""
        out = arr.reshape((self.take.size,) + arr.shape[2:])[self.take]
        out[self.take < 0] = 0
        return imaging.fill_empty(out, self.cover)


def _png(arr: np.ndarray, mode: str) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, "PNG")
    return buf.getvalue()


def spread(glb: Path, maps: dict[str, Path], out_dir: Path, tex: int, need: int) -> dict[str, Any]:
    """Spread the islands of `glb` (rewritten in place) and write every map of `maps` again into `out_dir` (as
    <name>_spread.png). -> {moved, reason, maps (the new files when moved, else the old ones), islands, gutter_before,
    gutter_after}."""
    glb, out_dir = Path(glb), Path(out_dir)
    result: dict[str, Any] = {"moved": False, "reason": None, "maps": dict(maps)}
    uv = imaging.load_uv_mesh(glb)
    if uv is None:
        result["reason"] = "the model has no texture layout"
        return result
    pad = imaging.unwrap_padding(tex)
    labels = imaging.rasterise_uv(uv, tex)["labels"]
    result["gutter_before"] = imaging.gutter_px(labels, pad // 2 + 2)
    shifts, why = plan(labels, need)
    if shifts is None:
        result["reason"] = why
        return result
    faces, island = uv["faces"], uv["island"]
    moved_uv = dict(uv)
    moved_uv["uv"] = uv["uv"].copy()
    vert_shift = np.zeros((len(uv["uv"]), 2))
    move_of = np.zeros((int(island.max()) + 2, 2))
    for i, (dy, dx) in shifts.items():
        move_of[i] = (dx / tex, dy / tex)  # the file's V runs down the image, like the texel rows
    vert_shift[faces] = move_of[island + 1][:, None]  # labels are island + 1
    moved_uv["uv"] = uv["uv"] + vert_shift * np.array([1.0, -1.0])  # trimesh flips V on load
    new_labels = imaging.rasterise_uv(moved_uv, tex)["labels"]
    # An island touching a neighbour lost its border texels to it in the first layout; once apart it has them back. An island
    # that lost much more than a border (islands lying on top of each other, as after a mirror) cannot be moved unchanged.
    had, has = (np.bincount(a.ravel(), minlength=len(move_of)) for a in (labels, new_labels))
    if any(int(had[i]) < OVERLAP_KEEP * int(has[i]) for i in shifts):
        result["reason"] = "the islands overlap in the texture, so they cannot be moved apart unchanged"
        return result
    result["gutter_after"] = imaging.gutter_px(new_labels, pad // 2 + 2)
    if result["gutter_after"] < need:
        result["reason"] = "the islands could not be placed far enough apart"
        return result

    moves: dict[int, _Move] = {}

    def moved(arr: np.ndarray) -> np.ndarray | None:
        size = arr.shape[0]
        if size not in moves:
            a, b = (labels, new_labels) if size == tex else (imaging.rasterise_uv(x, size)["labels"] for x in (uv, moved_uv))
            moves[size] = _Move(a, shifts, b > 0, size / tex)
        return moves[size].apply(arr) if moves[size].fits else None

    new_maps: dict[str, Path] = {}
    written: dict[Path, bytes] = {}
    for key, p in maps.items():
        with Image.open(p) as im:
            mode = im.mode
            arr = np.array(im)
        out = moved(arr)
        if out is None:
            result["reason"] = f"the {key} map has a size the move does not fit"
            return result
        dest = out_dir / f"{Path(p).stem}_spread.png"
        written[dest] = _png(out, mode)
        new_maps[key] = dest

    data = glb.read_bytes()
    jlen = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20:20 + jlen])
    bin_off = 20 + jlen
    bin_data = bytearray(data[bin_off + 8:bin_off + 8 + struct.unpack_from("<I", data, bin_off)[0]])
    prims = [pr for m in gltf.get("meshes") or [] for pr in m["primitives"]]
    if len(prims) != 1 or "TEXCOORD_0" not in prims[0]["attributes"]:
        result["reason"] = "the model is not one mesh with one texture layout"
        return result
    acc = gltf["accessors"][prims[0]["attributes"]["TEXCOORD_0"]]
    bv = gltf["bufferViews"][acc["bufferView"]]
    if acc["componentType"] != 5126 or acc["type"] != "VEC2" or bv.get("byteStride") not in (None, 8) or acc["count"] != len(uv["uv"]):
        result["reason"] = "the texture coordinates are not one plain float pair per vertex"
        return result
    o = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    coords = np.frombuffer(bytes(bin_data[o:o + acc["count"] * 8]), dtype="<f4").reshape(-1, 2).astype(np.float64)
    bin_data[o:o + acc["count"] * 8] = (coords + vert_shift).astype("<f4").tobytes()
    replace: dict[int, bytes] = {}
    for im in gltf.get("images") or []:
        if "bufferView" not in im:
            continue
        v = gltf["bufferViews"][im["bufferView"]]
        start = v.get("byteOffset", 0)
        with Image.open(io.BytesIO(bytes(bin_data[start:start + v["byteLength"]]))) as pim:
            mode = pim.mode
            arr = np.array(pim)
        out = moved(arr)
        if out is None:
            result["reason"] = "an image in the model has a size the move does not fit"
            return result
        replace[im["bufferView"]] = _png(out, mode)
    out_bin = bytearray()
    for vi, v in enumerate(gltf["bufferViews"]):
        if v.get("buffer", 0) != 0:
            continue
        start = v.get("byteOffset", 0)
        chunk = replace.get(vi, bytes(bin_data[start:start + v["byteLength"]]))
        while len(out_bin) % 4:
            out_bin.append(0)
        v["byteOffset"] = len(out_bin)
        v["byteLength"] = len(chunk)
        out_bin += chunk
    while len(out_bin) % 4:
        out_bin.append(0)
    gltf["buffers"][0]["byteLength"] = len(out_bin)
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    for dest, b in written.items():
        atomicfile.write_bytes_atomic(dest, b)
    atomicfile.write_bytes_atomic(glb, struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(out_bin)) + struct.pack("<I", len(js)) + b"JSON" + js
                    + struct.pack("<I", len(out_bin)) + b"BIN\x00" + bytes(out_bin))
    result.update(moved=True, maps=new_maps, islands=len(shifts), shifts=shifts)
    return result
