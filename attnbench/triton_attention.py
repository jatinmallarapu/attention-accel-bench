"""Tiled online softmax inspired by the credited Triton fused-attention tutorial."""

import math

import torch
import triton
import triton.language as tl

from .reference import attention_shapes


@triton.jit
def _attention(Q, K, V, OUT, N: tl.constexpr, D: tl.constexpr, HQ: tl.constexpr,
               HKV: tl.constexpr, SCALE: tl.constexpr, CAUSAL: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr):
    tile = tl.program_id(0)
    bh = tl.program_id(1)
    # Map grouped query heads directly onto their shared KV head, without repetition.
    kv_bh = (bh // HQ) * HKV + (bh % HQ) // (HQ // HKV)
    rows = tile * BM + tl.arange(0, BM)
    cols = tl.arange(0, BN)
    ds = tl.arange(0, D)
    q = tl.load(Q + bh * N * D + rows[:, None] * D + ds[None, :],
                mask=rows[:, None] < N, other=0)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.zeros((BM,), tl.float32)
    numerator = tl.zeros((BM, D), tl.float32)
    end = N
    if CAUSAL:
        end = tl.minimum((tile + 1) * BM, N)
    for start in range(0, end, BN):
        keys = start + cols
        k = tl.load(K + kv_bh * N * D + keys[None, :] * D + ds[:, None],
                    mask=keys[None, :] < N, other=0)
        logits = tl.dot(q, k) * (SCALE * 1.4426950408889634)
        valid = keys[None, :] < N
        if CAUSAL:
            valid = valid & (rows[:, None] >= keys[None, :])
        logits = tl.where(valid, logits, -float("inf"))
        updated = tl.maximum(maximum, tl.max(logits, axis=1))
        p = tl.exp2(logits - updated[:, None])
        alpha = tl.exp2(maximum - updated)
        # The previous numerator and denominator must use the new softmax origin.
        numerator *= alpha[:, None]
        denominator = denominator * alpha + tl.sum(p, axis=1)
        v = tl.load(V + kv_bh * N * D + keys[:, None] * D + ds[None, :],
                    mask=keys[:, None] < N, other=0)
        numerator += tl.dot(p.to(v.dtype), v)
        maximum = updated
    output = numerator / denominator[:, None]
    tl.store(OUT + bh * N * D + rows[:, None] * D + ds[None, :],
             output.to(OUT.dtype.element_ty), mask=rows[:, None] < N)


def triton_attention(q, k, v, causal=False, block_m=64, block_n=64, num_warps=4):
    b, hq, n, d = attention_shapes(q, k, v)
    if not q.is_cuda or q.dtype != torch.float16:
        raise ValueError("The custom attention kernel supports CUDA FP16 only")
    if d not in (16, 32, 64, 128) or block_m not in (32, 64, 128) or block_n not in (32, 64):
        raise ValueError("Unsupported head dimension or tile configuration")
    if num_warps not in (4, 8) or any(not t.is_contiguous() for t in (q, k, v)):
        raise ValueError("Use contiguous tensors and four or eight warps")
    if any(t.requires_grad for t in (q, k, v)):
        raise ValueError("Forward-only experiment; backward is deliberately unsupported")
    output = torch.empty_like(q)
    _attention[(triton.cdiv(n, block_m), b * hq)](
        q, k, v, output, n, d, hq, k.shape[1], 1 / math.sqrt(d), causal,
        block_m, block_n, num_warps=num_warps, num_stages=2,
    )
    return output
