# Vendored from visualbruno/ComfyUI-Direct3D-V3 (MIT, see LICENSE in this folder) at commit 18f04d8; changed for VGAC: the UV
# rasterize runs in torch (no nvdiffrast), and the mesh's own UV layout is always kept (no unwrap).
"""UV parameterization, surface-aware texture baking and textured GLB construction."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image


@dataclass
class Atlas:
    # Splitting UV seams must preserve face and corner order.
    vertex_ids: np.ndarray
    faces: np.ndarray
    uv: np.ndarray

    def __post_init__(self):
        # Check the same float32 coordinates that survive the glTF V flip and back.
        self.uv[:, 1] = 1 - (1 - self.uv[:, 1])


# VGAC: the UV atlas is rasterized in torch at texel centres with a top-left fill rule (a shared edge belongs to one
# triangle), instead of with nvdiffrast. rast[..., 0:2] are the weights of vertices 0 and 1, rast[..., 3] the face id + 1.
# Where two faces cover one texel the lowest id wins and both are listed in `conflicts`.
_RASTER_CHUNK = 1 << 22


def rasterize(atlas, size, device):
    uv = torch.as_tensor(atlas.uv, dtype=torch.float64, device=device)
    faces = torch.as_tensor(atlas.faces, dtype=torch.long, device=device)
    F = len(faces)
    px = uv[:, 0] * size
    py = (1 - uv[:, 1]) * size
    X = px[faces]; Y = py[faces]  # [F, 3]
    area = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])
    ok = area != 0
    # pixel centres c + 0.5 inside the bbox
    x0 = torch.ceil(X.min(1).values - 0.5).clamp(0, size).long()
    x1 = torch.floor(X.max(1).values - 0.5).clamp(-1, size - 1).long()
    y0 = torch.ceil(Y.min(1).values - 0.5).clamp(0, size).long()
    y1 = torch.floor(Y.max(1).values - 0.5).clamp(-1, size - 1).long()
    w = (x1 - x0 + 1).clamp_min(0)
    h = (y1 - y0 + 1).clamp_min(0)
    cnt = torch.where(ok, w * h, torch.zeros_like(w))
    BIG = F + 1
    lo_id = torch.full((size * size,), BIG, dtype=torch.long, device=device)
    hi_id = torch.full((size * size,), -1, dtype=torch.long, device=device)
    hits_pix, hits_tid, hits_b0, hits_b1 = [], [], [], []
    tris = torch.nonzero(cnt > 0)[:, 0]
    csum = torch.cumsum(cnt[tris], 0)
    start = 0
    while start < len(tris):
        base = csum[start - 1] if start else torch.zeros((), dtype=torch.long, device=device)
        end = int(torch.searchsorted(csum, base + _RASTER_CHUNK, right=True))
        end = max(end, start + 1)
        ids = tris[start:end]
        start = end
        c = cnt[ids]
        tid = torch.repeat_interleave(ids, c)
        k = torch.arange(len(tid), device=device) - torch.repeat_interleave(torch.cumsum(c, 0) - c, c)
        ix = x0[tid] + k % w[tid]
        iy = y0[tid] + torch.div(k, w[tid], rounding_mode="floor")
        sx = ix.double() + 0.5
        sy = iy.double() + 0.5
        tx = X[tid]; ty = Y[tid]
        sgn = torch.sign(area[tid])

        def edge(a, b):
            ax, ay, bx, by = tx[:, a], ty[:, a], tx[:, b], ty[:, b]
            e = ((bx - ax) * (sy - ay) - (by - ay) * (sx - ax)) * sgn
            dx = (bx - ax) * sgn; dy = (by - ay) * sgn
            topleft = (dy > 0) | ((dy == 0) & (dx < 0))
            return e, (e > 0) | ((e == 0) & topleft)

        e0, in0 = edge(1, 2)  # opposite vertex 0
        e1, in1 = edge(2, 0)
        e2, in2 = edge(0, 1)
        inside = in0 & in1 & in2
        tot = (e0 + e1 + e2)
        pix = (iy * size + ix)[inside]
        t = tid[inside]
        lo_id.scatter_reduce_(0, pix, t, "amin")
        hi_id.scatter_reduce_(0, pix, t, "amax")
        hits_pix.append(pix); hits_tid.append(t)
        hits_b0.append((e0 / tot)[inside].float()); hits_b1.append((e1 / tot)[inside].float())
    rast = torch.zeros((size * size, 4), dtype=torch.float32, device=device)
    if hits_pix:
        pix = torch.cat(hits_pix); t = torch.cat(hits_tid)
        win = lo_id[pix] == t
        pix, t = pix[win], t[win]
        rast[pix, 0] = torch.cat(hits_b0)[win]
        rast[pix, 1] = torch.cat(hits_b1)[win]
        rast[pix, 3] = (t + 1).float()
    overlap = (hi_id >= 0) & (lo_id != hi_id) & (lo_id < BIG)
    conflicts = torch.cat((lo_id[overlap], hi_id[overlap])).int().cpu().numpy()
    return rast.view(size, size, 4), conflicts


def _prepare_atlas(surface, size, device):
    """VGAC: always the game mesh's own UV layout, since its other maps share it. A few overlapping texels take one face's
    colour; a zero-area UV triangle gets no texels of its own. A mesh without usable UVs is refused (no unwrap)."""
    mesh = surface.mesh
    uv = getattr(mesh.visual, "uv", None)
    if uv is None or uv.shape != (len(mesh.vertices), 2) or not np.isfinite(uv).all():
        raise ValueError("The mesh has no usable texture layout (UVs) to bake the base colour onto.")
    atlas = Atlas(np.arange(len(uv)), np.asarray(mesh.faces, dtype=np.int32), np.clip(np.array(uv, dtype=np.float32), 0, 1))
    rast, conflicts = rasterize(atlas, size, device)
    surface.overlap_texels = len(conflicts) // 2
    return atlas, rast, None


def pad_islands(rgb, valid):
    """Extend nearest valid colors into unused texels to prevent dark filtering seams."""
    if not valid.any():
        raise ValueError("UV atlas covers no colored texels")
    if valid.all():
        return rgb
    _, nearest = cv2.distanceTransformWithLabels(
        (~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    palette = np.empty((valid.sum() + 1, rgb.shape[-1]), dtype=np.uint8)
    palette[nearest[valid]] = rgb[valid]
    return palette[nearest]


def _sample(surface, colors, faces, bary, *, corner=False):
    rgb, hit = surface.interpolate(colors, faces, bary)
    if corner and not hit.all():
        centers = torch.full_like(bary[~hit], 1 / 3)
        rgb[~hit], hit[~hit] = surface.interpolate(colors, faces[~hit], centers)
    if not hit.all():
        points = (surface.tri[faces[~hit]] * bary[~hit, :, None]).sum(1)
        grid = points * surface.resolution - 0.5
        coords = surface.coords.float()
        nearest = [torch.cdist(p, coords, compute_mode="donot_use_mm_for_euclid_dist").argmin(1)
                   for p in grid.split(4)]
        rgb[~hit] = colors[torch.cat(nearest)]
    return rgb


def _paint_blocks(pixels, surface, colors, ids, xy, width):
    faces = torch.as_tensor(ids, device=colors.device)
    corners = [_sample(surface, colors, faces, b.expand(len(ids), 3), corner=True)
               for b in torch.eye(3, device=colors.device)]
    a, b, c = corners
    # Complete the fourth texel so bilinear filtering interpolates the three corner colors.
    block = torch.stack((a, b, c, b + c - a), dim=1).reshape(-1, 2, 2, 3)
    block = (block.clamp(0, 1) * 255).round().byte().cpu().numpy()
    x, y = xy.T
    for j in range(width):
        for i in range(width):
            pixels[y + j, x + i] = block[:, j * 2 // width, i * 2 // width]


@torch.inference_mode()
def bake_texture(surface, colors, size=2048):
    """Bake RGB albedo into a single base-color texture on the original mesh."""
    if colors.shape != (len(surface.coords), 3) or colors.device != surface.coords.device:
        raise ValueError("Expected one RGB color per occupied voxel on the surface device.")
    mesh = surface.mesh
    atlas, rast, patches = _prepare_atlas(surface, size, colors.device)

    rast = rast.reshape(-1, 4)
    texels = torch.zeros((size * size, 3), dtype=torch.uint8, device=colors.device)
    valid = rast[:, 3] > 0
    for pixels in torch.where(valid)[0].split(65536):
        samples = rast[pixels]
        faces = samples[:, 3].long() - 1
        bary = torch.cat((samples[:, :2], 1 - samples[:, :2].sum(1, keepdim=True)), dim=1)
        values = _sample(surface, colors, faces, bary)
        texels[pixels] = (values.clamp(0, 1) * 255).round().byte()

    pixels = pad_islands(texels.view(size, size, 3).cpu().numpy(), valid.view(size, size).cpu().numpy())
    if patches is not None:
        _paint_blocks(pixels, surface, colors, *patches)
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(pixels),
        metallicFactor=0.0,
        roughnessFactor=1.0,
        doubleSided=True,
    )
    return trimesh.Trimesh(
        vertices=mesh.vertices[atlas.vertex_ids],
        faces=atlas.faces,
        vertex_normals=mesh.vertex_normals[atlas.vertex_ids],
        visual=trimesh.visual.texture.TextureVisuals(uv=atlas.uv, material=material),
        process=False,
    )
