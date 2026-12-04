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

"""Keeping a decoded 3D build, and baking from it again.

VGACSaveDecoded writes the decoded mesh the texture bake read and the decoded colour voxels to one compressed npz, so
the clean-up step can bake every map straight from them onto its final mesh. VGACLoadDecoded reads it back.
VGACLoadBakeTarget reads that final mesh (an npz written by the clean-up's Blender step: one vertex per triangle corner,
with its texture place, normal and tangent, in the decoded mesh's own frame). VGACBakeNormal is ComfyUI's normal bake
with the target's own tangents, so the map matches the tangent basis the finished model is shown with.

UNTESTED ON A CARD: these four nodes have not run in ComfyUI.
"""

from __future__ import annotations

import os

import numpy as np
import torch

import folder_paths

from . import decoded_format, trellis_internals as comfy_side


def _one(mesh):
    vertices, faces = comfy_side.mesh_item()(mesh, 0)[:2]
    return vertices, faces


class VGACSaveDecoded:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mesh": ("MESH",), "voxel_colors": ("VOXEL",), "filename_prefix": ("STRING", {"default": "3D/decoded"})}}

    RETURN_TYPES = ()
    FUNCTION = "save"
    CATEGORY = "3D/VGAC"
    OUTPUT_NODE = True

    def save(self, mesh, voxel_colors, filename_prefix):
        vertices, faces = _one(mesh)
        coords = voxel_colors.data
        if coords.shape[-1] == 4:  # a batch column: one subject only
            coords = coords[coords[:, 0] == 0][:, 1:]
        arrays = decoded_format.pack(vertices.cpu().numpy(), faces.cpu().numpy(), coords.cpu().numpy(),
                                     voxel_colors.voxel_colors.cpu().float().numpy(), int(voxel_colors.resolution))
        folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory())
        name = f"{filename}_{counter:05}_.npz"
        np.savez_compressed(os.path.join(folder, name), **arrays)
        return {"ui": {"decoded": [{"filename": name, "subfolder": subfolder, "type": "output"}]}}


class VGACLoadDecoded:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"path": ("STRING", {"default": "", "tooltip": "A decoded npz, absolute or relative to the input folder."})}}

    RETURN_TYPES = ("MESH", "VOXEL")
    RETURN_NAMES = ("mesh", "voxel_colors")
    FUNCTION = "load"
    CATEGORY = "3D/VGAC"

    def load(self, path):
        with np.load(_full(path)) as data:
            vertices, faces, coords, colours, resolution = decoded_format.unpack(data)
        mesh = comfy_side.mesh_type()(vertices=torch.from_numpy(vertices)[None], faces=torch.from_numpy(faces)[None])
        batched = torch.cat([torch.zeros((len(coords), 1), dtype=torch.int32), torch.from_numpy(coords)], dim=1)
        voxel = comfy_side.voxel_type()(batched, torch.from_numpy(colours), resolution)
        return (mesh, voxel)


class VGACLoadBakeTarget:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"path": ("STRING", {"default": "", "tooltip": "A bake target npz, absolute or relative to the input folder."})}}

    RETURN_TYPES = ("MESH",)
    RETURN_NAMES = ("mesh",)
    FUNCTION = "load"
    CATEGORY = "3D/VGAC"

    def load(self, path):
        with np.load(_full(path)) as data:
            vertices, uvs, normals, tangents = (torch.from_numpy(data[k].astype(np.float32)) for k in ("vertices", "uvs", "normals", "tangents"))
        faces = torch.arange(len(vertices), dtype=torch.int32).reshape(-1, 3)
        mesh = comfy_side.mesh_type()(vertices=vertices[None], faces=faces[None], uvs=uvs.clamp(0.0, 1.0)[None], normals=normals[None])
        mesh.tangents = tangents[None]
        return (mesh,)


class VGACBakeNormal:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"low_poly": ("MESH",), "high_poly": ("MESH",),
                             "resolution": ("INT", {"default": 2048, "min": 64, "max": 8192}),
                             "cage_distance": ("FLOAT", {"default": 0.05, "min": 0.001, "max": 0.5, "step": 0.001}),
                             "ignore_backfaces": ("BOOLEAN", {"default": True})}}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("normal_map",)
    FUNCTION = "bake"
    CATEGORY = "3D/VGAC"

    def bake(self, low_poly, high_poly, resolution, cage_distance, ignore_backfaces):
        device = comfy_side.torch_device()
        vertices, faces = _one(low_poly)
        high_v, high_f = _one(high_poly)
        comfy_side.clear_card(max(int(resolution) ** 2 * 512, int(high_f.shape[0]) * 512), device)
        high_v, high_f = high_v.to(device).float(), high_f.to(device).long()
        image = comfy_side.normal_bake()(
            high_v, high_f, comfy_side.vertex_normals()(high_v, high_f),
            vertices.cpu().numpy(), faces.cpu().numpy().astype(np.uint32), low_poly.uvs[0].cpu().numpy().astype(np.float32),
            low_poly.normals[0].to(device), low_poly.tangents[0].to(device), int(resolution),
            cage_distance=float(cage_distance), ignore_backfaces=bool(ignore_backfaces))
        return (torch.from_numpy(np.ascontiguousarray(image)).float().clamp(0.0, 1.0)[None],)


def _full(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(folder_paths.get_input_directory(), path)


NODE_CLASS_MAPPINGS = {"VGACSaveDecoded": VGACSaveDecoded, "VGACLoadDecoded": VGACLoadDecoded,
                       "VGACLoadBakeTarget": VGACLoadBakeTarget, "VGACBakeNormal": VGACBakeNormal}
NODE_DISPLAY_NAME_MAPPINGS = {"VGACSaveDecoded": "VGAC Save Decoded", "VGACLoadDecoded": "VGAC Load Decoded",
                              "VGACLoadBakeTarget": "VGAC Load Bake Target", "VGACBakeNormal": "VGAC Bake Normal"}
