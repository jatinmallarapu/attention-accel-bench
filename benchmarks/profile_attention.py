"""Profiler attribution supplies observed kernel names instead of guessed SDPA dispatch."""

import json
from collections import Counter
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from attnbench.reference import naive_attention, sdpa_attention

from .common import require_gpu


@torch.inference_mode()
def run():
    from attnbench.triton_attention import triton_attention

    require_gpu()
    Path("results/traces").mkdir(parents=True, exist_ok=True)
    q, k, v = (torch.randn(4, 16, 2048, 64, device="cuda", dtype=torch.float16)
               for _ in range(3))
    for name, fn in [("naive", naive_attention), ("sdpa", sdpa_attention),
                     ("triton", triton_attention)]:
        for _ in range(5):
            fn(q, k, v, True)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                     profile_memory=True, record_shapes=True) as trace:
            for _ in range(10):
                fn(q, k, v, True)
            torch.cuda.synchronize()
        table = trace.key_averages().table(sort_by="self_device_time_total", row_limit=15)
        Path(f"results/profile_{name}.txt").write_text(table)
        trace.export_chrome_trace(f"results/traces/{name}.json")
        events = json.loads(Path(f"results/traces/{name}.json").read_text())["traceEvents"]
        kernels = Counter(e["name"] for e in events if e.get("cat") == "kernel")
        Path(f"results/profile_{name}.json").write_text(json.dumps({
            "iterations": 10, "kernel_launches": sum(kernels.values()),
            "kernels": dict(kernels)}, indent=2) + "\n")
        print(name, table, flush=True)


if __name__ == "__main__":
    run()
