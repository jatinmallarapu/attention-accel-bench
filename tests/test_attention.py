"""FP64 oracles and ragged boundaries detect causal-mask and head-mapping mistakes."""

import pytest
import torch

from attnbench.modules import Attention
from attnbench.reference import naive_attention, sdpa_attention


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("heads,kv_heads", [(4, 4), (4, 1)])
def test_sdpa_matches_high_precision(causal, heads, kv_heads):
    q = torch.randn(2, heads, 17, 16, dtype=torch.float64)
    k, v = (torch.randn(2, kv_heads, 17, 16, dtype=q.dtype) for _ in range(2))
    expected = naive_attention(q, k, v, causal)
    torch.testing.assert_close(sdpa_attention(q, k, v, causal), expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(Attention(causal=causal)(q, k, v), expected)


def test_causal_future_does_not_change_prefix():
    q, k, v = (torch.randn(1, 2, 9, 16) for _ in range(3))
    before = sdpa_attention(q, k, v, True)
    k[:, :, 5:] += 100
    v[:, :, 5:] -= 100
    torch.testing.assert_close(sdpa_attention(q, k, v, True)[:, :, :5], before[:, :, :5])


def test_invalid_gqa_or_cross_attention_rejected():
    q = torch.randn(1, 3, 5, 16)
    k = torch.randn(1, 2, 5, 16)
    with pytest.raises(ValueError, match="divisible"):
        naive_attention(q, k, k)
    with pytest.raises(ValueError, match="self-attention"):
        sdpa_attention(q, q[:, :, :3], q[:, :, :3])


@pytest.mark.gpu
@pytest.mark.parametrize("n", [1, 17, 65, 128, 333, 1024])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("kv_heads", [4, 1])
def test_triton_attention(n, causal, kv_heads):
    from attnbench.triton_attention import triton_attention

    q = torch.randn(2, 4, n, 64, device="cuda", dtype=torch.float16)
    k, v = (torch.randn(2, kv_heads, n, 64, device="cuda", dtype=q.dtype) for _ in range(2))
    oracle = naive_attention(q.double(), k.double(), v.double(), causal).half()
    torch.testing.assert_close(triton_attention(q, k, v, causal), oracle, atol=0.02, rtol=0)


@pytest.mark.gpu
def test_attention_rejects_hidden_layout_copy_and_gradients():
    from attnbench.triton_attention import triton_attention

    q = torch.randn(1, 2, 64, 64, device="cuda", dtype=torch.float16)
    with pytest.raises(ValueError, match="contiguous"):
        triton_attention(q.transpose(2, 3), q, q)
    with pytest.raises(ValueError, match="backward"):
        triton_attention(q.requires_grad_(), q, q)


@pytest.mark.gpu
@pytest.mark.parametrize("dim", [16, 32, 128])
def test_supported_head_dimensions(dim):
    from attnbench.triton_attention import triton_attention

    q, k, v = (torch.randn(1, 2, 65, dim, device="cuda", dtype=torch.float16)
               for _ in range(3))
    torch.testing.assert_close(triton_attention(q, k, v, True),
                               naive_attention(q.double(), k.double(), v.double(), True).half(),
                               atol=0.02, rtol=0)
