"""Equivalent last-token attention isolates repeated projection work in a toy decoder."""

import torch
import torch.nn.functional as F

from .kv_cache import ContiguousKVCache, PagedKVCache


def decode(x, w_qkv, heads, cache="none"):
    if heads < 1 or x.ndim != 2 or x.shape[1] % heads or w_qkv.shape != (x.shape[1], 3 * x.shape[1]):
        raise ValueError("Expected X[T,model] and packed QKV projection [model,3*model]")
    if cache not in {"none", "contiguous", "paged"} or x.shape[0] < 1:
        raise ValueError("Unknown cache mode or empty input")
    total, model = x.shape
    d = model // heads
    storage = None
    if cache == "contiguous":
        storage = ContiguousKVCache(heads, total, d, x.dtype, x.device)
    elif cache == "paged":
        storage = PagedKVCache((total + 15) // 16, 16, heads, d, x.dtype, x.device)
    outputs = []
    for step in range(total):
        prefix = x[:step + 1] if storage is None else x[step:step + 1]
        q, k, v = (prefix @ w_qkv).view(-1, 3, heads, d).permute(1, 2, 0, 3)
        if cache == "contiguous":
            k, v = storage.append(k[:, 0], v[:, 0])
        elif cache == "paged":
            storage.append("request", k[:, 0], v[:, 0])
            k, v = storage.gather("request")
        # Every available key is in the past. Non-square is_causal=True would mask
        # this single query against the FIRST key instead of the full prefix.
        # Keep an explicit batch dimension so CUDA fused SDPA backends can run.
        outputs.append(F.scaled_dot_product_attention(
            q[:, -1:].unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
            is_causal=False).squeeze(0))
    return torch.cat(outputs, dim=1)
