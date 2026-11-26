"""Readable baselines preserve the same FP16 inputs and output contract as the kernels."""

import math

import torch
import torch.nn.functional as F


def attention_shapes(q, k, v):
    if q.ndim != 4 or k.ndim != 4 or v.shape != k.shape:
        raise ValueError("Expected Q[B,Hq,N,D] and matching K,V[B,Hkv,N,D]")
    b, hq, n, d = q.shape
    if min(b, hq, n, d) < 1 or k.shape[0] != b or k.shape[2:] != (n, d):
        raise ValueError("This experiment supports nonempty self-attention only")
    if k.shape[1] < 1 or hq % k.shape[1]:
        raise ValueError("Query heads must be divisible by KV heads")
    if any(t.device != q.device or t.dtype != q.dtype for t in (k, v)):
        raise ValueError("Q, K and V must share device and dtype")
    return b, hq, n, d


def naive_attention(q, k, v, causal=False):
    """Materialize scores, mask and softmax; GQA expansion is explicit in this baseline."""
    _, hq, n, d = attention_shapes(q, k, v)
    if hq != k.shape[1]:
        factor = hq // k.shape[1]
        k, v = (t.repeat_interleave(factor, dim=1) for t in (k, v))
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d)
    if causal:
        future = torch.ones(n, n, device=q.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(future, float("-inf"))
    accumulation = torch.float64 if q.dtype == torch.float64 else torch.float32
    probability = torch.softmax(scores.to(accumulation), dim=-1).to(q.dtype)
    return probability @ v


def sdpa_attention(q, k, v, causal=False):
    attention_shapes(q, k, v)
    return F.scaled_dot_product_attention(
        q, k, v, is_causal=causal, dropout_p=0.0, enable_gqa=q.shape[1] != k.shape[1]
    )


def rmsnorm_eager(x, weight, eps=1e-6):
    if x.ndim < 1 or x.numel() == 0 or weight.shape != (x.shape[-1],):
        raise ValueError("RMSNorm needs nonempty rows and one weight per hidden element")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("epsilon must be finite and positive")
    if weight.device != x.device or weight.dtype != x.dtype:
        raise ValueError("Input and weight must share dtype and device")
    xf = x.to(torch.float64 if x.dtype == torch.float64 else torch.float32)
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * weight).to(x.dtype)
