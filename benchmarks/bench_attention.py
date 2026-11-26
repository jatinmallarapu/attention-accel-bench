"""Compare MHA and GQA forward passes; skipped workloads remain explicit CSV rows."""

import argparse
import functools
import json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from attnbench.reference import naive_attention, sdpa_attention

from .common import environment, measure, numerical_error, require_gpu, save, sdpa_backend


@torch.inference_mode()
def run(quick=False):
    from attnbench.triton_attention import triton_attention

    require_gpu()
    rows, configs = [], []
    # Tune on a separate fixed shape; publish every candidate, not just the winner.
    tune_n = 1024
    q, k, v = (torch.randn(2, 8, tune_n, 64, device="cuda", dtype=torch.float16)
               for _ in range(3))
    ref = sdpa_attention(q, k, v, True)
    for bm, bn in [(32, 32), (64, 64), (128, 64)]:
        for warps in (4, 8):
            cfg = {"block_m": bm, "block_n": bn, "num_warps": warps}
            try:
                fn = functools.partial(triton_attention, q, k, v, True, **cfg)
                out = fn()
                torch.testing.assert_close(out, ref, atol=0.02, rtol=0)
                configs.append({**cfg, "status": "measured", **measure(fn, samples=7, inner=5)})
            except Exception as error:  # Each failed tuning candidate is recorded, never hidden.
                configs.append({**cfg, "status": "failed", "error": str(error)[:300]})
    valid = [c for c in configs if c["status"] == "measured"]
    if not valid:
        raise RuntimeError("No tile configuration passed correctness")
    best = min(valid, key=lambda c: c["p50_ms"])
    chosen = {key: best[key] for key in ("block_m", "block_n", "num_warps")}
    save("attention_tile_sweep", configs, environment())
    Path("results/selected_config.json").write_text(json.dumps(chosen, indent=2) + "\n")
    for n in ([333, 1024] if quick else [333, 512, 1024, 2048, 4096, 8192]):
        q, k, v = (torch.randn(4, 16, n, 64, device="cuda", dtype=torch.float16)
                   for _ in range(3))
        for causal in (False, True):
            reference = sdpa_attention(q, k, v, causal)
            actual_backend = sdpa_backend(q, k, v, causal)
            functions = {
                "naive": functools.partial(naive_attention, q, k, v, causal),
                "sdpa_auto": functools.partial(sdpa_attention, q, k, v, causal),
                "triton": functools.partial(triton_attention, q, k, v, causal, **chosen),
            }
            for name, fn in functions.items():
                row = {"impl": name, "batch": 4, "q_heads": 16, "kv_heads": 16,
                       "seq_len": n, "head_dim": 64, "causal": causal,
                       "backend": actual_backend if name == "sdpa_auto" else name}
                if name == "naive" and n > 2048:
                    rows.append({**row, "status": "skipped_memory_budget",
                                 "reason": "predeclared N<=2048 naive limit; not a measured OOM"})
                    continue
                result = fn()
                torch.testing.assert_close(result, reference, atol=0.02, rtol=0)
                errors = numerical_error(result, reference)
                del result
                timing = measure(fn, samples=10 if quick else 20)
                # Useful triangular work, not proof of actual hardware instruction throughput.
                pairs = n * (n + 1) / 2 if causal else n * n
                flops = 4 * 4 * 16 * pairs * 64
                rows.append({**row, "status": "measured", **errors, **timing,
                             "effective_tflops": flops / timing["p50_ms"] / 1e9})
    # Forced backend probes explicitly expose unsupported hardware/backend combinations.
    q, k, v = (torch.randn(2, 8, 128, 64, device="cuda", dtype=torch.float16)
               for _ in range(3))
    probes = []
    for name, backend in [("math", SDPBackend.MATH), ("efficient", SDPBackend.EFFICIENT_ATTENTION),
                          ("flash", SDPBackend.FLASH_ATTENTION)]:
        try:
            with sdpa_kernel(backend):
                sdpa_attention(q, k, v, True)
                torch.cuda.synchronize()
            probes.append({"backend": name, "status": "supported"})
        except RuntimeError as error:
            probes.append({"backend": name, "status": "unsupported", "reason": str(error)[:400]})
    Path("results/sdpa_backend_probes.json").write_text(json.dumps(probes, indent=2) + "\n")
    gq = torch.randn(2, 16, 333, 64, device="cuda", dtype=torch.float16)
    gk, gv = (torch.randn(2, 4, 333, 64, device="cuda", dtype=torch.float16) for _ in range(2))
    torch.testing.assert_close(triton_attention(gq, gk, gv, True, **chosen),
                               naive_attention(gq, gk, gv, True), atol=0.02, rtol=0)
    return save("attention", rows, {**environment(), "selected_config": chosen,
                                    "gqa_correctness": "16 query / 4 KV heads passed"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    run(parser.parse_args().quick)
