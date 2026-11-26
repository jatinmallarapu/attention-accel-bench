"""Keep a seeded capacity simulation separate from measured CUDA decode timing."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from attnbench.decode import decode

from .common import environment, measure, require_gpu, save


def capacity():
    lengths = np.random.default_rng(2026).integers(100, 4001, size=64)
    live = int(lengths.sum())
    contiguous = 64 * 4096
    paged = int(((lengths + 15) // 16 * 16).sum())
    rows = []
    for heads in (16, 4):
        bytes_per_token = 2 * heads * 64 * 2
        for impl, slots in [("contiguous", contiguous), ("paged", paged)]:
            rows.append({"impl": impl, "kv_heads": heads, "requests": 64, "block_size": 16,
                         "live_tokens": live, "capacity_tokens": slots,
                         "live_bytes": live * bytes_per_token,
                         "capacity_bytes": slots * bytes_per_token,
                         "unused_capacity_pct": 100 * (slots - live) / slots,
                         "status": "calculated_seeded_workload_not_vram_measurement"})
    Path("results").mkdir(exist_ok=True)
    Path("results/request_lengths.json").write_text(json.dumps(lengths.tolist()) + "\n")
    return save("kv_capacity", rows)


@torch.inference_mode()
def run(quick=False):
    require_gpu()
    rows = []
    for total in ([64, 256] if quick else [256, 512, 1024, 2048]):
        x = torch.randn(total, 1024, dtype=torch.float16, device="cuda") * 0.1
        w = torch.randn(1024, 3072, dtype=x.dtype, device=x.device) / 32
        reference = decode(x, w, 16, "none")
        for cache in ("none", "contiguous", "paged"):
            result = decode(x, w, 16, cache)
            torch.testing.assert_close(result, reference, atol=0.02, rtol=0.01)
            del result
            timing = measure(lambda: decode(x, w, 16, cache), samples=5, inner=1, warmup=1)
            rows.append({"cache": cache, "tokens": total, "model_dim": 1024, "heads": 16,
                         "status": "measured", **timing,
                         "tokens_s": total * 1000 / timing["p50_ms"]})
    return save("kv_decode", rows, {**environment(),
                "scope": "single attention layer; includes projection, cache and Python loop; not LLM serving"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capacity-only", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    capacity()
    if not args.capacity_only:
        run(args.quick)
