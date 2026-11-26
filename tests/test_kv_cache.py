"""A shared pool must preserve sequence ownership through exhaustion and block reuse."""

import pytest
import torch

from attnbench.decode import decode
from attnbench.kv_cache import ContiguousKVCache, PagedKVCache


def test_paged_gather_matches_contiguous_and_release_reuses_blocks():
    paged = PagedKVCache(9, 4, 2, 3, dtype=torch.float32)
    contiguous = {i: ContiguousKVCache(2, 9, 3, dtype=torch.float32) for i in range(3)}
    for step in range(9):
        for seq in range(3):
            k, v = torch.randn(2, 3), torch.randn(2, 3)
            expected = contiguous[seq].append(k, v)
            paged.append(seq, k, v)
            for got, want in zip(paged.gather(seq), expected):
                torch.testing.assert_close(got, want)
    reserved = paged.stats()["reserved_pool_bytes"]
    paged.release(1)
    assert paged.stats()["free_blocks"] == 3
    paged.append("new", torch.ones(2, 3), torch.ones(2, 3))
    assert paged.stats()["reserved_pool_bytes"] == reserved
    torch.testing.assert_close(paged.gather("new")[0], torch.ones(2, 1, 3))
    torch.testing.assert_close(paged.gather(0)[0], contiguous[0].view()[0])


def test_exhaustion_and_bad_token_do_not_mutate_ownership():
    cache = PagedKVCache(1, 1, 2, 3)
    k = torch.ones(2, 3, dtype=torch.float16)
    cache.append("a", k, k)
    snapshot = cache.stats().copy()
    with pytest.raises(MemoryError):
        cache.append("b", k, k)
    assert cache.stats() == snapshot and "b" not in cache.block_table
    with pytest.raises(ValueError):
        cache.append("b", k.float(), k.float())
    assert cache.stats() == snapshot
    cache.release("a")
    with pytest.raises(KeyError):
        cache.release("a")
    with pytest.raises(KeyError):
        cache.gather("missing")


def test_contiguous_overflow():
    cache = ContiguousKVCache(1, 1, 2)
    k = torch.ones(1, 2, dtype=torch.float16)
    cache.append(k, k)
    with pytest.raises(OverflowError):
        cache.append(k, k)
    assert cache.length == 1


@pytest.mark.parametrize("mode", ["contiguous", "paged"])
def test_cached_decode_has_identical_outputs(mode):
    x = torch.randn(17, 32, dtype=torch.float64) / 10
    w = torch.randn(32, 96, dtype=x.dtype) / 10
    torch.testing.assert_close(decode(x, w, 4, mode), decode(x, w, 4), atol=1e-10, rtol=1e-10)


def test_single_query_decode_must_see_the_entire_prefix():
    import torch.nn.functional as F

    q = torch.zeros(1, 1, 2)
    k = torch.zeros(1, 3, 2)
    v = torch.tensor([[[1., 1.], [2., 2.], [6., 6.]]])
    output = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    torch.testing.assert_close(output, torch.full((1, 1, 2), 3.))
