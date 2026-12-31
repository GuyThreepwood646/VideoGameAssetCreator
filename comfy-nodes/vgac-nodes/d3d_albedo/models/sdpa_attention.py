"""VGAC: stand-in for the three flash-attn 2 calls Direct3D-V3's sparse attention makes, on torch SDPA.

Variable-length segments are grouped by length bucket and padded, with a key mask, so many short windows run as a few
batched SDPA calls instead of one call each.
"""
import torch
import torch.nn.functional as F

_BUDGET = 2**26  # elements of q*k scores allowed per batched call (bf16: 128 MB)


def _sdpa(q, k, v, mask=None):
    # q,k,v: [B, L, H, D] -> [B, L, H, D]
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask)
    return out.transpose(1, 2)


def flash_attn_qkvpacked_func(qkv, *args, **kwargs):
    q, k, v = qkv.unbind(2)
    return _sdpa(q, k, v)


def _varlen(q, k, v, cu_q, cu_k):
    cu_q = cu_q.tolist()
    cu_k = cu_k.tolist()
    n = len(cu_q) - 1
    lq = [cu_q[i + 1] - cu_q[i] for i in range(n)]
    lk = [cu_k[i + 1] - cu_k[i] for i in range(n)]
    out = q.new_empty(q.shape)
    H, D = q.shape[1], q.shape[2]
    big = [i for i in range(n) if lq[i] * lk[i] * H > _BUDGET // 4 or lq[i] > 4096]
    for i in big:
        qs = q[cu_q[i]:cu_q[i + 1]]
        ks = k[cu_k[i]:cu_k[i + 1]][None]
        vs = v[cu_k[i]:cu_k[i + 1]][None]
        step = max(1, _BUDGET // max(1, lk[i] * H))
        for s in range(0, lq[i], step):
            out[cu_q[i] + s:cu_q[i] + min(lq[i], s + step)] = _sdpa(qs[s:s + step][None], ks, vs)[0]
    small = sorted((i for i in range(n) if i not in set(big)), key=lambda i: (lq[i], lk[i]))
    j = 0
    while j < len(small):
        # a group of similar sizes, padded to the group's largest
        Lq = lq[small[j]]
        group = []
        Lk = 0
        while j < len(small) and lq[small[j]] <= max(Lq, 1) * 1.25 + 8:
            cand = small[j]
            Lq2 = max(Lq, lq[cand])
            Lk2 = max(Lk, lk[cand])
            if group and (len(group) + 1) * Lq2 * Lk2 * H > _BUDGET:
                break
            group.append(cand)
            Lq, Lk = Lq2, Lk2
            j += 1
        B = len(group)
        if Lq == 0:
            continue
        qp = q.new_zeros((B, Lq, H, D))
        kp = k.new_zeros((B, Lk, H, D))
        vp = v.new_zeros((B, Lk, H, D))
        mask = torch.zeros((B, 1, 1, Lk), dtype=torch.bool, device=q.device)
        for b, i in enumerate(group):
            qp[b, :lq[i]] = q[cu_q[i]:cu_q[i + 1]]
            kp[b, :lk[i]] = k[cu_k[i]:cu_k[i + 1]]
            vp[b, :lk[i]] = v[cu_k[i]:cu_k[i + 1]]
            mask[b, ..., :lk[i]] = True
        res = _sdpa(qp, kp, vp, mask)
        for b, i in enumerate(group):
            out[cu_q[i]:cu_q[i + 1]] = res[b, :lq[i]]
    return out


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen, *args, **kwargs):
    q, k, v = qkv.unbind(1)
    return _varlen(q, k, v, cu_seqlens, cu_seqlens)


def flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_k, max_q, max_k, *args, **kwargs):
    k, v = kv.unbind(1)
    return _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k)
