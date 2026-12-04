"""The final mesh written for the clean-up's bake from a kept decoded build: pure maths, no bpy, so the tests can
import it.

prep.py turns, sizes and moves the model; the decoded mesh and colour voxels are still where the 3D step made them. So
the final mesh is written back into that frame (the inverse of everything prep placed it with), in the model file's
axes and texture convention, one vertex per triangle corner.
"""
import numpy as np


def to_model_axes(v):
    """Blender's Z-up axes to the model file's Y-up: (x, y, z) -> (x, z, -y)."""
    v = np.asarray(v)
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], axis=-1)


def target_arrays(positions, uvs, normals, tangents, signs, placed):
    """Per-corner arrays (n, 3), (n, 2), (n, 3), (n, 3), (n,) of the placed mesh in Blender's frame, and `placed`, the
    4 x 4 matrix that took the imported model there. -> {vertices, uvs, normals, tangents} (float32) in the frame of the
    3D step's model file. The tangents' fourth value is the sign ComfyUI's bake expects: its bitangent points down the
    texture, Blender's up it."""
    placed = np.asarray(placed, np.float64)
    linear, shift = placed[:3, :3], placed[:3, 3]
    points = (np.asarray(positions, np.float64) - shift) @ np.linalg.inv(linear).T

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)

    normal = unit(np.asarray(normals, np.float64) @ linear)  # normals follow the inverse transpose
    tangent = unit(np.asarray(tangents, np.float64) @ np.linalg.inv(linear).T)
    uv = np.array(uvs, np.float64)
    uv[:, 1] = 1.0 - uv[:, 1]
    sign = -np.asarray(signs, np.float64)
    return {"vertices": to_model_axes(points).astype(np.float32), "uvs": uv.astype(np.float32),
            "normals": to_model_axes(normal).astype(np.float32),
            "tangents": np.concatenate([to_model_axes(tangent), sign[:, None]], axis=1).astype(np.float32)}
