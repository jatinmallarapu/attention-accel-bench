"""Zeros, unaligned hidden sizes and large values exercise the reduction contract."""

import pytest
import torch

from attnbench.modules import RMSNorm
from attnbench.reference import rmsnorm_eager


def test_rmsnorm_matches_formula_and_serializes():
    x = torch.randn(2, 3, 17, dtype=torch.float64)
    weight = torch.randn(17, dtype=x.dtype)
    oracle = x / torch.sqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight
    torch.testing.assert_close(rmsnorm_eager(x, weight), oracle)
    module = RMSNorm(17).double()
    module.load_state_dict({"weight": weight})
    torch.testing.assert_close(module(x), oracle)


@pytest.mark.parametrize("eps", [0, -1, float("nan")])
def test_invalid_epsilon(eps):
    with pytest.raises(ValueError, match="epsilon"):
        rmsnorm_eager(torch.ones(3, 8), torch.ones(8), eps)


@pytest.mark.gpu
@pytest.mark.parametrize("hidden", [17, 768, 4096, 5120, 8192])
@pytest.mark.parametrize("scale", [0, 1, 100])
def test_triton_rmsnorm(hidden, scale):
    from attnbench.triton_rmsnorm import triton_rmsnorm

    x = torch.randn(32, hidden, device="cuda", dtype=torch.float16) * scale
    weight = torch.randn(hidden, device=x.device, dtype=x.dtype)
    actual = triton_rmsnorm(x, weight)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, rmsnorm_eager(x, weight), atol=0.01, rtol=0.01)
