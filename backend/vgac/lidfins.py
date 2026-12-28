"""Fins round a character's eyes (clean-up step, before the eyes): the surface standing out at the lids is replaced by a
smooth lid patch (blender/lidfins.py does the mesh work).

The 3D builder can raise thin rims round the eye openings that read as fins from the side and cover the eyes for the eye
step. Where spikecheck finds them over its limit, each eye's area is taken out and refilled, and the patch is painted
from the model's own front view, which shows the lids and eyes in front of the fins. This module decides where the eyes
are and what the patch is painted with. A head under the limit is left alone.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import eyes, face, facemarks, imaging, spikecheck
from .blender import uvfit

HALF_U, HALF_V = 0.44, 0.3  # half-width and half-height of the patch round each eye, in eye gaps
REACH = 1.3  # the patch's texture square reaches this many half-widths out from the eye's middle
TEXTURE_PIECE_PX = (256, 192, 144, 96)  # its side on a 2048 texture; smaller ones are tried when there is no room
PATCH_ROUGHNESS = 0.7


def needed(glb: Path | str, base_color: Path | str | None) -> float | None:
    """The height in mm of the tallest thing standing out at the lids, when over the check's limit; else None."""
    found = spikecheck.measure_glb(glb, base_color)
    mm = None if found is None else float(found["max_mm"])
    return mm if mm is not None and mm > spikecheck.LIMIT_MM else None


def place(uvmesh: dict[str, np.ndarray], tex: int) -> list[list[float]] | None:
    """Two squares [u0, v0, side] in free texture space, or None."""
    fixed = uvmesh["uv"][uvmesh["faces"]]
    for px in TEXTURE_PIECE_PX:
        side = px / 2048.0
        island = np.array([[[0, 0], [side, 0], [side, side]], [[0, 0], [side, side], [0, side]]], dtype=np.float64)
        spots = uvfit.place_islands(fixed, [island, island.copy()], res=max(512, min(tex, 1024)), pad_cells=4, keep_near=False)
        if spots is None:
            continue
        return [[float(x) for x in uvfit.apply_placement(island.reshape(-1, 2), spot).min(axis=0)] + [float(side)]
                for spot in spots]
    return None


def plan(glb: Path | str, base_color: Path | str, head_yaw: float, tex: int) -> dict[str, Any] | None:
    """The Blender job and each eye's front picture for the patch, or None when no face or no texture room is found."""
    mesh = face.load_mesh(glb)
    head = None if mesh is None else face.find_head(mesh["verts"])
    if head is None:
        return None
    cam = face.head_camera(head, float(head_yaw), eyes.RENDER)
    view = face.render_view(mesh, face.read_rgb(base_color), cam)
    tok = facemarks.use_local()
    try:
        marks = facemarks.points(view["image"])
    finally:
        facemarks.done_local(tok)
    if not marks or len(marks.get("eyes") or []) < 2:
        return None
    pts = np.asarray(marks["eyes"], dtype=np.float64)[:2]
    uvmesh = imaging.load_uv_mesh(glb)
    rects = None if uvmesh is None else place(uvmesh, tex)
    if rects is None:
        return None
    px_m = cam.scale / cam.size
    gap = float(np.linalg.norm(pts[1] - pts[0]))
    z = view["raster"]["z"]
    out, pictures = [], []
    for (x, y), rect in zip(pts, rects):
        half_u, half_v = HALF_U * gap, HALF_V * gap
        turn = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        rim_x = np.clip((x + half_u * np.cos(turn)).astype(int), 0, cam.size - 1)
        rim_y = np.clip((y + half_v * np.sin(turn)).astype(int), 0, cam.size - 1)
        depth = z[rim_y, rim_x]
        if not np.isfinite(depth).any():
            return None
        reach = half_u * REACH
        out.append({"centre": [float((x - cam.size / 2) * px_m), float(-(y - cam.size / 2) * px_m)],
                    "half_u": half_u * px_m, "half_v": half_v * px_m, "reach": reach * px_m,
                    "lid": float(np.median(depth[np.isfinite(depth)])), "rect": rect})
        pictures.append(front_patch(view["image"], view["mask"], x, y, reach, 256))
    right, up, fwd = cam.basis
    job = {"camera": {"target": cam.target.tolist(), "right": right.tolist(), "up": up.tolist(), "forward": fwd.tolist()},
           "eyes": out}
    return {"job": job, "pictures": pictures}


def front_patch(image: np.ndarray, mask: np.ndarray, x: float, y: float, reach: float, size: int) -> np.ndarray:
    """The front view's square of half-width `reach` pixels round (x, y), (size, size, 3), pixels off the model filled
    from their neighbours."""
    import cv2  # noqa: PLC0415

    at = (np.arange(size) + 0.5) / size * 2 * reach - reach
    X, Y = np.meshgrid(x + at, y + at)
    patch = face.sample(image, X, Y)
    n = image.shape[0]
    off = ~mask[np.clip(Y.astype(int), 0, n - 1), np.clip(X.astype(int), 0, n - 1)]
    if off.any():
        u8 = (np.clip(patch, 0, 1) * 255).round().astype(np.uint8)
        patch = cv2.inpaint(u8, off.astype(np.uint8) * 255, 4, cv2.INPAINT_NS).astype(np.float64) / 255.0
    return patch


def paint_maps(maps: dict[str, Path], planned: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    """Copies of the texture maps in out_dir with the two patches written into their squares. -> {key: path}."""
    from PIL import Image  # noqa: PLC0415

    values = {"normal": [0.5, 0.5, 1.0], "metallic": [0.0, 0.0, 0.0], "roughness": [PATCH_ROUGHNESS] * 3, "ao": [1.0] * 3}
    out: dict[str, Path] = {}
    for key in ("base_color", *values):
        src = maps.get(key)
        if src is None or not Path(src).is_file():
            continue
        out[key] = Path(out_dir) / f"{key}.png"
        Image.open(src).save(out[key])
        for eye, picture in zip(planned["job"]["eyes"], planned["pictures"]):
            eyes.write_square(out[key], eye["rect"], picture if key == "base_color" else np.array([values[key]]))
    return out
