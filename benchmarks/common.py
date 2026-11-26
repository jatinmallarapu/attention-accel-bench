"""Separate warm-up, event timing and allocator measurements to avoid mixed claims."""

import gc
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def require_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU measurement requires an existing CUDA device; no CPU proxy numbers")
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False


def environment():
    import triton

    prop = torch.cuda.get_device_properties(0)
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        driver = "unavailable"
    files = sorted(Path("attnbench").glob("*.py")) + sorted(Path("benchmarks").glob("*.py"))
    return {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "status": "measured", "gpu": prop.name, "compute_capability": list(prop.major_minor)
        if hasattr(prop, "major_minor") else [prop.major, prop.minor],
        "vram_bytes": prop.total_memory, "torch": torch.__version__,
        "triton": triton.__version__, "cuda": torch.version.cuda, "driver": driver,
        "python": platform.python_version(), "dtype": "float16", "seed": 2026,
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "timing_scope": "CUDA events around repeated operator calls; compilation excluded",
        "memory_scope": "incremental PyTorch allocator peak above live inputs; not process VRAM",
    }


@torch.inference_mode()
def measure(fn, samples=20, inner=10, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(samples):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(inner):
            fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / inner)
    gc.collect()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    output = fn()
    torch.cuda.synchronize()
    incremental = torch.cuda.max_memory_allocated() - baseline
    output_bytes = output.numel() * output.element_size()
    del output
    return {
        "p50_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
        "sample_min_ms": float(min(times)), "samples": samples, "inner_repeats": inner,
        "incremental_peak_bytes": incremental, "output_bytes": output_bytes,
        "workspace_peak_bytes": max(0, incremental - output_bytes),
    }


def numerical_error(actual, reference):
    difference = actual.float() - reference.float()
    return {
        "max_abs_error": float(difference.abs().max()),
        "relative_rms_error": float(difference.square().mean().sqrt()
                                    / reference.float().square().mean().sqrt().clamp_min(1e-12)),
    }


def save(name, rows, metadata=None):
    Path("results").mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"results/{name}.csv", index=False)
    if metadata is not None:
        Path(f"results/{name}.manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(df.to_string(index=False), flush=True)
    return df


def sdpa_backend(q, k, v, causal):
    from torch.profiler import ProfilerActivity, profile

    from attnbench.reference import sdpa_attention

    with profile(activities=[ProfilerActivity.CPU]) as trace:
        sdpa_attention(q, k, v, causal)
        torch.cuda.synchronize()
    names = [event.key for event in trace.key_averages() if "scaled_dot_product" in event.key]
    return ";".join(names) or "unidentified; inspect profiler"
