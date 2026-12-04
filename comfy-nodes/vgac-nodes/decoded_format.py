# Copyright (C) 2026 Runtime Forge LLC
#
# This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
# License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
# warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this program. If not, see
# <https://www.gnu.org/licenses/>.

"""The layout of a kept decoded build (numpy only, so the app's tests can read it without ComfyUI).

Vertices are stored as 16-bit steps across the mesh's own bounding box (finer than the voxel grid), faces as 32-bit
indices, voxel cells as 16-bit coordinates and the voxel channels (colour, metallic, roughness, alpha) as 16-bit floats.
"""

from __future__ import annotations

import numpy as np

VERSION = 1
STEPS = 65535


def pack(vertices, faces, coords, colours, resolution: int) -> dict[str, np.ndarray]:
    vertices = np.asarray(vertices, np.float64)
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    return {"version": np.int32(VERSION), "box": np.stack([lo, hi]),
            "vertices": np.round((vertices - lo) / span * STEPS).astype(np.uint16),
            "faces": np.asarray(faces).astype(np.int32),
            "coords": np.asarray(coords).astype(np.uint16),
            "colours": np.asarray(colours).astype(np.float16),
            "resolution": np.int32(resolution)}


def unpack(data) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """-> vertices (float32), faces (int32), cells (int32), channels (float32), grid resolution."""
    if int(data["version"]) != VERSION:
        raise ValueError("This kept 3D build was written by a different version of the app.")
    lo, hi = data["box"]
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    vertices = (data["vertices"].astype(np.float64) / STEPS * span + lo).astype(np.float32)
    return (vertices, data["faces"].astype(np.int32), data["coords"].astype(np.int32), data["colours"].astype(np.float32),
            int(data["resolution"]))
