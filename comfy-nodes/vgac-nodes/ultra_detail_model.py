# Ported from AssetFurnace (image-to-3dlab), https://github.com/Bingeljell/image-to-3dlab, Apache-2.0; changed for VGAC.
#
# Source: scripts/afultradetail_torch_worker.py (AssetFurnace's pure-PyTorch bf16 port of the Direct3D-V3 1.1 refine
# stage). The model classes, the conditional K/V cache (build_bonfire_cache) and the denoiser pass (bezalel_refine) are
# AssetFurnace's own, unchanged. Changed for VGAC:
# - a function (refine) called by the ComfyUI node in place of a command-line worker; it runs inside ComfyUI on the card
#   ComfyUI was started on, after ComfyUI has let go of its own models, and stops between steps when the prompt is
#   interrupted;
# - the marching cubes case table is VGAC's copy (ultra_detail_mc_table.py), so scikit-image is not needed;
# - the voxelizer returns the move and scale it applied, and the sculpt is moved back into the starter mesh's own
#   coordinates (ultra_detail_core.to_source_frame) so it can be baked onto the game mesh without a re-fit;
# - the GLB is written to a temporary name and swapped in, so a failed run never leaves half a file at the output path;
# - the encoder is loaded with transformers 5's `dtype` argument (ComfyUI's Python has transformers 5).

"""Direct3D-V3 1.1 refine-only sculpt in PyTorch: DINOv3 picture features -> sparse DiT -> sparse marching cubes.

Pure Python and PyTorch, no compiled extensions: fused scaled dot-product attention, the unconditional pass skipped
outside the guidance interval, conditional K/V, 3D RoPE and window partitions cached once per run, and the decoder's
per-patch passes chunked (DECODER_CHUNK) to bound memory.
"""

from __future__ import annotations

import base64
import json
import math
import os
import time
from collections.abc import Callable
from itertools import product
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

try:  # loaded as part of the vgac-nodes package inside ComfyUI
    from . import ultra_detail_core as core
    from .ultra_detail_mc_table import CASESCLASSIC
except ImportError:  # loaded on its own (a check run with this folder on sys.path)
    import ultra_detail_core as core
    from ultra_detail_mc_table import CASESCLASSIC

DECODER_CHUNK = core.DECODER_CHUNK
DINO_FEATURE_LAYERS = (4, 8, 16, 32)


def jubilee_flush(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


class _LayerNormF32(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.float() if self.weight is not None else None
        b = self.bias.float() if self.bias is not None else None
        return F.layer_norm(x.float(), self.normalized_shape, w, b, self.eps).to(x.dtype)


class _RMSNormF32(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if elementwise_affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = xf * rms
        if self.weight is not None:
            out = out * self.weight.float()
        return out.to(x.dtype)


class _MLP(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1 = nn.Linear(width, width * 4, bias=True)
        self.fc2 = nn.Linear(width * 4, width, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="none"))


class _TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_size: int, max_period: int = 10000):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_period = max_period
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, freq_size, bias=True),
            nn.GELU(),
            nn.Linear(freq_size, hidden_size, bias=True),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.hidden_size // 2
        exponent = -math.log(self.max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        emb = t[:, None].float() * torch.exp(exponent)[None, :]
        t_freq = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if self.hidden_size % 2 == 1:
            t_freq = F.pad(t_freq, (0, 1))
        return self.mlp(t_freq.to(self.mlp[0].weight.dtype)).unsqueeze(1)


class _WindowPartition:
    def __init__(self, fwd: torch.Tensor, bwd: torch.Tensor, seq_lens: list[int], cu: list[int]):
        self.fwd = fwd
        self.bwd = bwd
        self.seq_lens = seq_lens
        self.cu = cu
        self.equal_len = len(set(seq_lens)) == 1


def calc_window_partition(coords: np.ndarray, window_size: int, shift_window: int, device: torch.device) -> _WindowPartition:
    dim = coords.shape[1] - 1
    shifted = coords.copy()
    shifted[:, 1:] += shift_window
    max_coords = shifted[:, 1:].max(axis=0).tolist()
    num_win = [math.ceil((mc + 1) / window_size) for mc in max_coords]
    offset = np.cumprod(np.array([1] + num_win[::-1], dtype=np.int64)).tolist()[::-1]
    shifted[:, 1:] //= window_size
    keys = (shifted.astype(np.int64) * np.array(offset[: dim + 1], dtype=np.int64)[None]).sum(axis=1)
    fwd = np.argsort(keys, kind="stable")
    bwd = np.empty_like(fwd)
    bwd[fwd] = np.arange(len(fwd))
    counts = np.bincount(keys)
    seq_lens = counts[counts != 0].tolist()
    cu = np.concatenate([[0], np.cumsum(seq_lens)]).tolist()
    return _WindowPartition(
        fwd=torch.from_numpy(fwd.astype(np.int64)).to(device),
        bwd=torch.from_numpy(bwd.astype(np.int64)).to(device),
        seq_lens=seq_lens,
        cu=cu,
    )


def _precompute_rope(coords_xyz: torch.Tensor, head_dim: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    freq_dim = head_dim // 2 // 3
    freqs = 1.0 / (10000.0 ** (torch.arange(freq_dim, device=coords_xyz.device, dtype=torch.float32) / freq_dim))
    phases = torch.outer(coords_xyz.reshape(-1).float(), freqs)
    cos = torch.cos(phases).reshape(*coords_xyz.shape[:-1], -1)
    sin = torch.sin(phases).reshape(*coords_xyz.shape[:-1], -1)
    half = head_dim // 2
    if cos.shape[-1] < half:
        pad = half - cos.shape[-1]
        cos = torch.cat([cos, torch.ones((*cos.shape[:-1], pad), device=cos.device, dtype=torch.float32)], dim=-1)
        sin = torch.cat([sin, torch.zeros((*sin.shape[:-1], pad), device=sin.device, dtype=torch.float32)], dim=-1)
    return cos.unsqueeze(-2).to(dtype), sin.unsqueeze(-2).to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xr, xi = x[..., 0::2], x[..., 1::2]
    return torch.stack([xr * cos - xi * sin, xr * sin + xi * cos], dim=-1).reshape_as(x)


def _windowed_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, part: _WindowPartition) -> torch.Tensor:
    nh, hd = q.shape[1], q.shape[2]
    qs, ks, vs = q[part.fwd], k[part.fwd], v[part.fwd]
    if part.equal_len:
        bs, length = len(part.seq_lens), part.seq_lens[0]
        qb = qs.reshape(bs, length, nh, hd).transpose(1, 2)
        kb = ks.reshape(bs, length, nh, hd).transpose(1, 2)
        vb = vs.reshape(bs, length, nh, hd).transpose(1, 2)
        out = F.scaled_dot_product_attention(qb, kb, vb).transpose(1, 2).reshape(bs * length, nh, hd)
    else:
        chunks = []
        for i in range(len(part.seq_lens)):
            s, e = part.cu[i], part.cu[i + 1]
            qh = qs[s:e].transpose(0, 1).unsqueeze(0)
            kh = ks[s:e].transpose(0, 1).unsqueeze(0)
            vh = vs[s:e].transpose(0, 1).unsqueeze(0)
            o = F.scaled_dot_product_attention(qh, kh, vh)[0].transpose(0, 1)
            chunks.append(o)
        out = torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]
    return out[part.bwd]


class _SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, qkv_bias: bool, qk_norm: bool):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.to_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_k = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_v = nn.Linear(dim, dim, bias=qkv_bias)
        self.q_norm = _RMSNormF32(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = _RMSNormF32(self.head_dim) if qk_norm else nn.Identity()
        self.out_proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                w0: _WindowPartition, w1: _WindowPartition) -> torch.Tensor:
        n = x.shape[0]
        half = self.num_heads // 2
        q = _apply_rope(self.to_q(x).reshape(n, self.num_heads, self.head_dim), cos, sin)
        k = _apply_rope(self.to_k(x).reshape(n, self.num_heads, self.head_dim), cos, sin)
        v = self.to_v(x).reshape(n, self.num_heads, self.head_dim)
        q, k = self.q_norm(q), self.k_norm(k)
        o0 = _windowed_sdpa(q[:, :half], k[:, :half], v[:, :half], w0)
        o1 = _windowed_sdpa(q[:, half:], k[:, half:], v[:, half:], w1)
        return self.out_proj(torch.cat([o0, o1], dim=1).reshape(n, -1))


class _CrossAttention(nn.Module):
    def __init__(self, qdim: int, kdim: int, num_heads: int, qkv_bias: bool, qk_norm: bool):
        super().__init__()
        self.kdim = kdim
        self.num_heads = num_heads
        self.head_dim = qdim // num_heads
        self.to_q = nn.Linear(qdim, qdim, bias=qkv_bias)
        self.to_k = nn.Linear(kdim, qdim, bias=qkv_bias)
        self.to_v = nn.Linear(kdim, qdim, bias=qkv_bias)
        self.q_norm = _RMSNormF32(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = _RMSNormF32(self.head_dim) if qk_norm else nn.Identity()
        self.out_proj = nn.Linear(qdim, qdim, bias=True)


class _SparseDiTBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, context_dim: int, qkv_bias: bool, qk_norm: bool,
                 skip_connection: bool):
        super().__init__()
        self.norm1 = _LayerNormF32(hidden_size, eps=1e-6, elementwise_affine=True)
        self.attn1 = _SelfAttention(hidden_size, num_heads, qkv_bias, qk_norm)
        self.norm2 = _LayerNormF32(hidden_size, eps=1e-6, elementwise_affine=True)
        self.attn2 = _CrossAttention(hidden_size, context_dim, num_heads, qkv_bias, qk_norm)
        self.norm3 = _LayerNormF32(hidden_size, eps=1e-6, elementwise_affine=True)
        self.skip_norm = _LayerNormF32(hidden_size, eps=1e-6, elementwise_affine=True) if skip_connection else None
        self.skip_linear = nn.Linear(2 * hidden_size, hidden_size) if skip_connection else None
        self.mlp = _MLP(hidden_size)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True))


class _PixelAttentionBlock(nn.Module):
    def __init__(self, channels: int, z_channels: int, patch_size: int, num_heads: int,
                 qkv_bias: bool, qk_norm: bool):
        super().__init__()
        self.channels = channels
        self.patch_size = patch_size
        self.norm1 = _LayerNormF32(channels, eps=1e-6, elementwise_affine=True)
        self.compact_proj = nn.Linear(patch_size**3 * channels, z_channels)
        self.compact_unproj = nn.Linear(z_channels, patch_size**3 * channels)
        self.attn1 = _SelfAttention(z_channels, num_heads, qkv_bias, qk_norm)
        self.norm2 = _LayerNormF32(channels, eps=1e-6, elementwise_affine=True)
        self.mlp = _MLP(channels)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(z_channels, patch_size**3 * 6 * channels, bias=True),
        )


class _DecoderFinalLayer(nn.Module):
    def __init__(self, model_channels: int, out_channels: int):
        super().__init__()
        self.norm_final = _LayerNormF32(model_channels, eps=1e-6, elementwise_affine=False)
        self.linear = nn.Linear(model_channels, out_channels, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.norm_final(x))


class _PixelAttentionDecoder(nn.Module):
    def __init__(self, in_channels: int, model_channels: int, out_channels: int, z_channels: int,
                 num_res_blocks: int, patch_size: int, num_heads: int, qkv_bias: bool, qk_norm: bool):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, model_channels)
        self.res_blocks = nn.ModuleList([
            _PixelAttentionBlock(model_channels, z_channels, patch_size, num_heads, qkv_bias, qk_norm)
            for _ in range(num_res_blocks)
        ])
        self.final_layer = _DecoderFinalLayer(model_channels, out_channels)


class SparseDiTTorch(nn.Module):
    def __init__(self, denoiser_cfg: dict):
        super().__init__()
        in_ch = int(denoiser_cfg["in_channels"])
        hidden = int(denoiser_cfg["hidden_size"])
        ctx_dim = int(denoiser_cfg["context_dim"])
        depth = int(denoiser_cfg["depth"])
        heads = int(denoiser_cfg["num_heads"])
        patch_size = int(denoiser_cfg["patch_size"])
        dec_ch = int(denoiser_cfg["decoder_hidden_size"])
        n_dec = int(denoiser_cfg["num_decoder_blocks"])
        qkv_bias = bool(denoiser_cfg["qkv_bias"])
        qk_norm = bool(denoiser_cfg["qk_norm"])

        self.depth = depth
        self.in_channels = in_ch
        self.out_channels = in_ch
        self.patch_size = patch_size
        self.window_size = int(denoiser_cfg["window_size"])
        self.shift_window = int(denoiser_cfg["shift_window"])
        self.time_factor = float(denoiser_cfg["time_factor"])
        self.x_embedder = nn.Linear(in_ch * patch_size**3, hidden, bias=True)
        self.t_embedder = _TimestepEmbedder(hidden, hidden * 4)
        self.blocks = nn.ModuleList([
            _SparseDiTBlock(hidden, heads, ctx_dim, qkv_bias, qk_norm, skip_connection=(layer > depth // 2))
            for layer in range(depth)
        ])
        self.decoder = _PixelAttentionDecoder(
            in_ch, dec_ch, in_ch, hidden, n_dec, patch_size, heads, qkv_bias, qk_norm,
        )


@torch.inference_mode()
def build_bonfire_cache(
    model: SparseDiTTorch,
    coords_np: np.ndarray,
    cond: torch.Tensor,
    *,
    window_size: int | None = None,
    device: torch.device,
    dtype: torch.dtype,
) -> dict:
    ws = window_size or model.window_size
    sw = (ws // 2) if window_size else model.shift_window
    w0 = calc_window_partition(coords_np, ws, 0, device)
    w1 = calc_window_partition(coords_np, ws, sw, device)
    coords_xyz = torch.from_numpy(coords_np[:, 1:].astype(np.float32)).to(device)
    cos, sin = _precompute_rope(coords_xyz, model.blocks[0].attn1.head_dim, dtype)
    cond_w = cond.to(device=device, dtype=dtype)
    kv_cache = []
    for block in model.blocks:
        ca = block.attn2
        k = ca.k_norm(ca.to_k(cond_w).reshape(-1, ca.num_heads, ca.head_dim)).transpose(0, 1).unsqueeze(0).contiguous()
        v = ca.to_v(cond_w).reshape(-1, ca.num_heads, ca.head_dim).transpose(0, 1).unsqueeze(0).contiguous()
        kv_cache.append((k, v))
    return {"w0": w0, "w1": w1, "cos": cos, "sin": sin, "kv": kv_cache}


@torch.inference_mode()
def bezalel_refine(
    model: SparseDiTTorch,
    x: torch.Tensor,
    t: torch.Tensor,
    bonfire_cache: dict,
    *,
    is_uncond: bool,
    bfg_chunk: int = DECODER_CHUNK,
) -> torch.Tensor:
    dtype = model.x_embedder.weight.dtype
    xw = x.to(dtype)
    t_emb = model.t_embedder(t.float() * model.time_factor).to(dtype)
    s = model.x_embedder(xw)

    w0, w1 = bonfire_cache["w0"], bonfire_cache["w1"]
    cos, sin = bonfire_cache["cos"], bonfire_cache["sin"]
    kv_cache = bonfire_cache["kv"]

    skips: list[torch.Tensor] = []
    half_depth = model.depth // 2
    for layer, block in enumerate(model.blocks):
        if block.skip_linear is not None:
            s = block.skip_norm(block.skip_linear(torch.cat([skips.pop(), s], dim=-1)))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaLN_modulation(t_emb).squeeze(1).chunk(6, dim=1)
        xn = block.norm1(s) * (1 + scale_msa) + shift_msa
        s = s + block.attn1(xn, cos, sin, w0, w1) * gate_msa

        ca = block.attn2
        if is_uncond and ca.to_v.bias is None:
            s = s + ca.out_proj.bias
        elif is_uncond:
            z = torch.zeros((1, ca.kdim), device=s.device, dtype=dtype)
            k0 = ca.k_norm(ca.to_k(z).reshape(1, ca.num_heads, ca.head_dim)).transpose(0, 1).unsqueeze(0)
            v0 = ca.to_v(z).reshape(1, ca.num_heads, ca.head_dim).transpose(0, 1).unsqueeze(0)
            q = ca.q_norm(ca.to_q(block.norm2(s)).reshape(-1, ca.num_heads, ca.head_dim)).transpose(0, 1).unsqueeze(0)
            ctx = F.scaled_dot_product_attention(q, k0, v0)[0].transpose(0, 1).reshape(s.shape[0], -1)
            s = s + ca.out_proj(ctx)
        else:
            kh, vh = kv_cache[layer]
            q = ca.q_norm(ca.to_q(block.norm2(s)).reshape(-1, ca.num_heads, ca.head_dim)).transpose(0, 1).unsqueeze(0)
            ctx = F.scaled_dot_product_attention(q, kh, vh)[0].transpose(0, 1).reshape(s.shape[0], -1)
            s = s + ca.out_proj(ctx)

        mlpn = block.norm3(s) * (1 + scale_mlp) + shift_mlp
        s = s + block.mlp(mlpn) * gate_mlp
        if layer < half_depth:
            skips.append(s)

    patches = model.patch_size**3
    xd = model.decoder.input_proj(xw.reshape(-1, patches, model.in_channels))
    for rb in model.decoder.res_blocks:
        ch = rb.channels
        mods, compact = [], []
        for start in range(0, len(xd), bfg_chunk):
            end = start + bfg_chunk
            m = rb.adaLN_modulation(s[start:end]).reshape(-1, patches, 6, ch)
            shift1, scale1, rest = m[:, :, 0], m[:, :, 1], m[:, :, 2:]
            comp = rb.compact_proj(((1 + scale1) * rb.norm1(xd[start:end]) + shift1).flatten(1))
            compact.append(comp)
            mods.append(rest)
        compact_all = torch.cat(compact, dim=0) if len(compact) > 1 else compact[0]
        attended = rb.attn1(compact_all, cos, sin, w0, w1)
        out_chunks = []
        for ci, start in enumerate(range(0, len(xd), bfg_chunk)):
            end = start + bfg_chunk
            gate, shift2, scale2, mlp_gate = (mods[ci][:, :, i] for i in range(4))
            res = xd[start:end] + gate * rb.compact_unproj(attended[start:end]).reshape(-1, patches, ch)
            out_chunks.append(res + mlp_gate * rb.mlp((1 + scale2) * rb.norm2(res) + shift2))
        xd = torch.cat(out_chunks, dim=0) if len(out_chunks) > 1 else out_chunks[0]
    return torch.clamp(model.decoder.final_layer(xd).squeeze(-1), -1.0, 1.0)



def _voxelize_mesh_patches(vertices: np.ndarray, faces: np.ndarray, resolution: int, patch_size: int,
                           max_tokens: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Pure-NumPy surface voxelizer: (occupied dilated patch coordinates [N, 4], the centre it moved the mesh by, the
    scale it applied). The mesh is centred on its bounding box, scaled so its longest side spans 1.9 of the model's
    [-1, 1] cube, then shrunk 1 percent at a time while it needs more than `max_tokens` patches."""
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    extent = float((high - low).max())
    if extent <= 0:
        raise ValueError("coarse mesh has zero extent")
    center = (low + high) * 0.5
    base_factor = 1.9 / extent
    centered = (vertices - center) * base_factor
    grid = resolution // patch_size
    v0, v1, v2 = centered[faces[:, 0]], centered[faces[:, 1]], centered[faces[:, 2]]
    edge_max = np.maximum(np.linalg.norm(v1 - v0, axis=1), np.linalg.norm(v2 - v0, axis=1))
    edge_max = np.maximum(edge_max, np.linalg.norm(v2 - v1, axis=1))

    scale = 1.0
    while True:
        scaled_v = centered * scale
        sv0, sv1, sv2 = scaled_v[faces[:, 0]], scaled_v[faces[:, 1]], scaled_v[faces[:, 2]]
        voxel_step = 2.0 / resolution
        n_div = int(max(1, min(16, math.ceil(float(np.percentile(edge_max * scale, 99.5)) / voxel_step))))
        pts_list = [scaled_v]
        if n_div > 1:
            samples = np.linspace(0.0, 1.0, n_div + 1, dtype=np.float32)
            for u in samples:
                for v in samples:
                    if u + v <= 1.0 + 1e-6:
                        w = 1.0 - u - v
                        pts_list.append(w * sv0 + u * sv1 + v * sv2)
        else:
            pts_list.append((sv0 + sv1 + sv2) / 3.0)
        pts = np.concatenate(pts_list, axis=0)
        vox = np.floor((pts * 0.5 + 0.5) * resolution).astype(np.int32)
        in_bounds = ((vox >= 0) & (vox < resolution)).all(axis=1)
        vox = vox[in_bounds]
        occupied = np.zeros(grid**3, dtype=bool)
        lo = vox // patch_size
        hi = np.minimum(vox + 1, resolution - 1) // patch_size
        for ax, ay, az in product((lo, hi), repeat=3):
            occupied[(ax[:, 0] * grid + ay[:, 1]) * grid + az[:, 2]] = True
        coords = np.argwhere(occupied.reshape(grid, grid, grid)).astype(np.int32)
        if not len(coords):
            raise ValueError(f"no occupied patches at resolution {resolution}")
        if len(coords) <= max_tokens:
            coords4 = np.concatenate([np.zeros((len(coords), 1), dtype=np.int32), coords], axis=1)
            return coords4, center.astype(np.float64), float(base_factor * scale)
        if scale < 1.0 / (resolution - 1):
            raise ValueError(f"mesh requires at least {len(coords)} tokens at resolution {resolution}")
        scale *= 0.99


def _sparse_mc(latent_sdf: torch.Tensor, latent_index: torch.Tensor, voxel_size: int, patch_size: int,
               mc_threshold: float) -> tuple[np.ndarray, np.ndarray]:
    origins = latent_index.long() * patch_size
    i = torch.arange(patch_size**3, device=latent_sdf.device)
    offsets = (i // patch_size**2, i // patch_size % patch_size, i % patch_size)
    strides = (voxel_size**2, voxel_size, 1)
    base = sum(origins[:, axis] * stride for axis, stride in enumerate(strides))
    delta = sum(offset * stride for offset, stride in zip(offsets, strides, strict=True))
    keys = base[:, None] + delta
    valid = torch.ones_like(keys, dtype=torch.bool)
    for axis, offset in enumerate(offsets):
        coord = origins[:, axis, None] + offset
        valid &= (coord >= 0) & (coord < voxel_size - 1)
    keys, order = keys[valid].sort()
    sdf = latent_sdf.reshape_as(valid)[valid][order].float() - mc_threshold

    r = voxel_size
    cube_off = keys.new_tensor([0, 1, r + 1, r, r * r, r * r + 1, r * r + r + 1, r * r + r])
    bits = 2 ** torch.arange(8, device=keys.device)
    cells, cases = [], []
    for orig in keys.split(131072):
        nbr = orig[:, None] + cube_off
        idx = torch.searchsorted(keys, nbr).clamp_max_(len(keys) - 1)
        case = ((sdf[idx] < 0).long() * bits).sum(1)
        active = (case != 0) & (case != 255) & (keys[idx] == nbr).all(1)
        cells.append(idx[active])
        cases.append(case[active])
    cubes, case_ids = torch.cat(cells), torch.cat(cases)
    if not len(cubes):
        raise ValueError("no surface crosses the marching cubes threshold")

    shape, encoded = CASESCLASSIC
    table = torch.from_numpy(np.frombuffer(base64.b64decode(encoded), dtype=np.int8).reshape(shape).copy()).to(keys.device)
    edges = torch.tensor(
        [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]],
        device=keys.device,
    )
    rows = table[case_ids]
    owners, slots = (rows >= 0).nonzero(as_tuple=True)
    ends = cubes[owners[:, None], edges[rows[owners, slots].long()]]
    n = len(keys)
    pair_keys = ends.amin(1) * n + ends.amax(1)
    unique, faces = torch.unique(pair_keys, return_inverse=True)
    a, b = unique // n, unique % n

    def pos(indices: torch.Tensor) -> torch.Tensor:
        k = keys[indices]
        return torch.stack((k // r**2, k // r % r, k % r), 1).float()

    t = sdf[a] / (sdf[a] - sdf[b])
    verts = torch.lerp(pos(a), pos(b), t[:, None]) / (r - 1) - 0.5
    return verts.cpu().numpy(), faces.reshape(-1, 3).cpu().numpy()


@torch.inference_mode()
def _encode_image(encoder_dir: Path, image_path: Path, image_size: int, device: torch.device,
                  dtype: torch.dtype) -> torch.Tensor:
    from PIL import Image
    from torchvision.transforms import Normalize
    from transformers import DINOv3ViTModel

    img = Image.open(image_path).convert("RGBA")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    rgb = arr[..., :3] * arr[..., 3:4] + (1.0 - arr[..., 3:4])  # the cut-out on white, as the model was trained
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)
    if tensor.shape[-2:] != (image_size, image_size):
        tensor = F.interpolate(tensor, size=(image_size, image_size), mode="bicubic", align_corners=False, antialias=True)
    tensor = Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))(tensor).to(dtype)

    # transformers 5 names the argument `dtype` (AssetFurnace's pin used `torch_dtype`); the .to() makes either certain
    backbone = DINOv3ViTModel.from_pretrained(str(encoder_dir), dtype=dtype, local_files_only=True).to(device=device, dtype=dtype).eval()
    tokens = backbone.embeddings(tensor)
    rope = getattr(backbone, "rope_embeddings", None) or backbone.rotary_emb
    positions = rope(tensor)
    blocks = getattr(backbone, "model", backbone).layer
    feats = []
    for depth, block in enumerate(blocks, start=1):
        tokens = block(tokens, position_embeddings=positions)
        if depth in DINO_FEATURE_LAYERS:
            feats.append(backbone.norm(tokens))
    cond = torch.cat(feats, dim=-1).squeeze(0).contiguous()
    del backbone
    jubilee_flush(device)
    return cond


def _load_model(ckpt_path: Path, cfg: dict, device: torch.device, dtype: torch.dtype) -> SparseDiTTorch:
    from safetensors import safe_open

    prefix = f"shape_transformers_{cfg['resolution']}."
    state: dict[str, torch.Tensor] = {}
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
        valid_keys = core.shibboleth_check(f.keys(), prefix=prefix)
        for key in valid_keys:
            state[key.removeprefix(prefix)] = f.get_tensor(key).to(device=device, dtype=dtype)
    model = SparseDiTTorch(cfg["denoiser"])
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"weight mismatch: missing={len(missing)} unexpected={len(unexpected)}")
    return model.eval()


def _dtype_for(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.bfloat16
    return torch.float32


def refine(mesh_path: Path | str, image_path: Path | str, out_path: Path | str, weights_dir: Path | str, *,
           mode: str = core.DEFAULT_MODE, seed: int = 2026, target_faces: int = 0, device: torch.device | None = None,
           max_tokens: int = core.MAX_TOKENS, decoder_chunk: int = DECODER_CHUNK,
           check_interrupt: Callable[[], None] | None = None,
           on_step: Callable[[int, int], None] | None = None,
           log: Callable[[str], None] = print) -> dict:
    """Refine the starter mesh at `mesh_path` into a sculpt, conditioned on the front picture at `image_path`, and write
    it as a GLB at `out_path`, in the starter mesh's own coordinates. Uses `mode`'s own steps, guidance and window.
    `check_interrupt` is called between steps and may raise to stop; `on_step(done, total)` reports progress.
    Returns a report dict (faces, vertices, seconds, peak memory, mode, steps, cfg)."""
    import trimesh

    spec = core.get_mode(mode)
    missing = core.missing_files(weights_dir, spec.name)
    if missing:
        raise FileNotFoundError("; ".join(missing))
    paths = core.weight_paths(weights_dir, spec.name)
    if decoder_chunk < 64:
        raise ValueError("decoder_chunk must be at least 64")
    if target_faces < 0:
        raise ValueError("target_faces must be non-negative")
    check = check_interrupt or (lambda: None)

    t_all = time.perf_counter()
    if device is None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    dtype = _dtype_for(device)
    cfg = json.loads(paths["config"].read_text(encoding="utf-8"))
    if int(cfg["resolution"]) != spec.resolution:
        raise ValueError(f"config {paths['config'].name} is for resolution {cfg['resolution']}, not {spec.resolution}")
    log(f"[ultra_detail] device={device} dtype={dtype} mode={spec.name} res={spec.resolution}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    cond = _encode_image(paths["encoder_dir"], Path(image_path), int(cfg["image_size"]), device, dtype)
    log(f"[encoder] {tuple(cond.shape)} in {time.perf_counter() - t0:.2f}s")
    check()

    t0 = time.perf_counter()
    model = _load_model(paths["checkpoint"], cfg, device, dtype)
    log(f"[load] {paths['checkpoint'].name} in {time.perf_counter() - t0:.2f}s")
    check()

    t0 = time.perf_counter()
    coarse = trimesh.load(str(mesh_path), force="mesh", process=False)
    coords_np, center, factor = _voxelize_mesh_patches(
        np.asarray(coarse.vertices, dtype=np.float32), np.asarray(coarse.faces, dtype=np.int32),
        spec.resolution, model.patch_size, int(max_tokens))
    log(f"[voxelize] {len(coords_np):,} patches in {time.perf_counter() - t0:.2f}s")

    bonfire_cache = build_bonfire_cache(model, coords_np, cond, window_size=spec.window_size or None, device=device, dtype=dtype)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    latents = torch.randn((len(coords_np), model.patch_size**3 * model.out_channels), generator=gen, device=device,
                          dtype=torch.float32)
    steps, guidance = spec.steps, spec.cfg
    timesteps = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
    low, high = tuple(cfg["sampling"]["cfg_interval"])
    t_sample = time.perf_counter()
    for i in range(steps):
        check()
        t_val, t_next = float(timesteps[i]), float(timesteps[i + 1])
        timestep = torch.tensor([t_val], device=device, dtype=torch.float32)
        use_cfg = guidance > 1.0 and (t_val < high) and ((low == 0) or (t_val > low))
        x_cond = bezalel_refine(model, latents, timestep, bonfire_cache, is_uncond=False, bfg_chunk=decoder_chunk)
        if use_cfg:
            x_uncond = bezalel_refine(model, latents, timestep, bonfire_cache, is_uncond=True, bfg_chunk=decoder_chunk)
            pred = x_uncond + guidance * (x_cond - x_uncond)
        else:
            pred = x_cond
        pred = torch.clamp(pred, -1.0, 1.0)
        noise = torch.randn(pred.shape, generator=gen, device=device, dtype=pred.dtype)
        latents = pred * t_next + (1.0 - t_next) * noise
        log(f"[step] {i + 1:2d}/{steps} t={t_val:.3f}{' (CFG)' if use_cfg else ''} elapsed={time.perf_counter() - t_sample:.1f}s")
        if on_step is not None:
            on_step(i + 1, steps)

    peak_gb = round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if device.type == "cuda" else None
    patch_size = model.patch_size
    del model, bonfire_cache, cond
    jubilee_flush(device)

    t_mc = time.perf_counter()
    coords_t = torch.from_numpy(coords_np[:, 1:]).to(device)
    verts, faces = _sparse_mc(latents.float(), coords_t, spec.resolution, patch_size, float(cfg["mc_threshold"]))
    del latents, coords_t
    jubilee_flush(device)
    log(f"[mc] {len(verts):,}v {len(faces):,}f in {time.perf_counter() - t_mc:.2f}s")

    verts = core.to_source_frame(verts.astype(np.float64), center, factor)
    out_mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    parts = out_mesh.split(only_watertight=False)
    if len(parts):
        keep_idx = core.remnant_parts([len(p.faces) for p in parts])
        kept = [parts[i] for i in keep_idx]
        out_mesh = trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0]
    if target_faces > 0 and len(out_mesh.faces) > target_faces:
        import fast_simplification

        lv, lf = fast_simplification.simplify(np.asarray(out_mesh.vertices, dtype=np.float64),
                                              np.asarray(out_mesh.faces, dtype=np.int32), target_count=int(target_faces))
        out_mesh = trimesh.Trimesh(vertices=lv, faces=lf, process=True)
    if out_mesh.is_watertight and out_mesh.volume < 0:
        out_mesh.invert()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.glb")
    out_mesh.export(str(tmp), file_type="glb")
    os.replace(tmp, out)
    report = {"faces": int(len(out_mesh.faces)), "vertices": int(len(out_mesh.vertices)), "patches": int(len(coords_np)),
              "mode": spec.name, "resolution": spec.resolution, "steps": steps, "cfg": guidance, "seed": int(seed),
              "seconds": round(time.perf_counter() - t_all, 1), "peak_vram_gb": peak_gb, "device": str(device)}
    log(f"[done] {report['faces']:,}f total={report['seconds']}s -> {out}")
    return report
