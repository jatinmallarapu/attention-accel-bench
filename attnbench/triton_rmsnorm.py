"""One CUDA launch fuses the reduction, normalization and scale for each row."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm(X, W, Y, N: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + cols, cols < N, other=0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPS)
    w = tl.load(W + cols, cols < N, other=0).to(tl.float32)
    tl.store(Y + row * N + cols, (x * inv_rms * w).to(Y.dtype.element_ty), cols < N)


def triton_rmsnorm(x, weight, eps=1e-6):
    if x.ndim < 1 or x.numel() == 0 or not 1 <= x.shape[-1] <= 8192:
        raise ValueError("Supported hidden sizes are 1..8192 with nonempty rows")
    if weight.shape != (x.shape[-1],) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Expected a hidden-size weight and positive finite epsilon")
    if not x.is_cuda or x.dtype != torch.float16 or weight.dtype != x.dtype:
        raise ValueError("This kernel requires CUDA FP16 input and weight")
    if weight.device != x.device or not x.is_contiguous() or not weight.is_contiguous():
        raise ValueError("Use contiguous tensors on the same CUDA device; no hidden copies")
    if x.requires_grad or weight.requires_grad:
        raise ValueError("Forward-only kernel: gradients are not implemented")
    y = torch.empty_like(x)
    n = x.shape[-1]
    _rmsnorm[(x.numel() // n,)](x, weight, y, n, eps, triton.next_power_of_2(n))
    return y
