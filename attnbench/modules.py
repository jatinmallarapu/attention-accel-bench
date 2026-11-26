"""Small nn.Module adapters expose state dictionaries and an explicit backend choice."""

import torch
from torch import nn

from .reference import rmsnorm_eager, sdpa_attention


class Attention(nn.Module):
    def __init__(self, backend="sdpa", causal=True):
        super().__init__()
        if backend not in {"sdpa", "triton"}:
            raise ValueError("Choose sdpa or triton explicitly")
        self.backend, self.causal = backend, causal

    def forward(self, q, k, v):
        if self.backend == "triton":
            from .triton_attention import triton_attention

            return triton_attention(q, k, v, self.causal)
        return sdpa_attention(q, k, v, self.causal)


class RMSNorm(nn.Module):
    def __init__(self, hidden, backend="eager", eps=1e-6):
        super().__init__()
        if backend not in {"eager", "triton"}:
            raise ValueError("Choose eager or triton explicitly")
        self.weight = nn.Parameter(torch.ones(hidden), requires_grad=False)
        self.backend, self.eps = backend, eps

    def forward(self, x):
        if self.backend == "triton":
            from .triton_rmsnorm import triton_rmsnorm

            return triton_rmsnorm(x, self.weight, self.eps)
        return rmsnorm_eager(x, self.weight, self.eps)
