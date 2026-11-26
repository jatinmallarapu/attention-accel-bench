# Attention Acceleration Bench

**Triton kernels and reproducible benchmarks for transformer attention, RMSNorm and KV-cache strategies.**

[![tests](https://github.com/jatinmallarapu/attention-accel-bench/actions/workflows/tests.yml/badge.svg)](https://github.com/jatinmallarapu/attention-accel-bench/actions/workflows/tests.yml)
![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%20%E2%80%93%203.12-blue)
![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6-orange)
![License MIT](https://img.shields.io/badge/license-MIT-green)

An inference engineering lab: implement the math, verify it against high-precision references, measure the actual device, and publish the evidence. Includes online-softmax attention, fused RMSNorm, grouped-query attention (GQA), cache allocation and equivalent last-token decode experiments.

## Results and evidence

Measured on a **Tesla T4 (SM75), FP16, PyTorch 2.6.0+cu124 and Triton 3.2.0**, on November 26, 2026. **59 tests passed on the GPU runtime**. CPU CI runs 16 tests and explicitly skips 43 GPU tests. No paid compute was used.

| Workload | Naive / eager p50 | SDPA p50 | Triton p50 | Comparison |
|---|---:|---:|---:|---|
| Causal attention, N=333 | 1.593 ms | 0.113 ms | 0.081 ms | 1.40× vs SDPA |
| Causal attention, N=2048 | 51.429 ms | 3.475 ms | 2.520 ms | 1.38× vs SDPA |
| Causal attention, N=8192 | Not run: budget limit | 47.710 ms | 32.828 ms | 1.45× vs SDPA |
| RMSNorm, width 4,096 | 2.800 ms | — | 0.305 ms | 9.19× vs eager |

Attention: B=4, H=16, D=64. RMSNorm: 4,096 rows. These are CUDA-event per-call means summarized across samples, with compile excluded; they are not service request tail latencies.

At N=2,048, tiled attention is **20.41× faster than the materialized reference** and uses **16 MiB** incremental allocator peak versus **2,564 MiB**. This excludes already-live inputs and is not total VRAM. The selected tile is **64×64, four warps**, from six published candidates.

**The backend matters:** SDPA selected PyTorch/CUTLASS memory-efficient attention on this T4; a forced FlashAttention probe was unsupported. The measured Triton win is against that backend on these shapes, not a claim to beat FlashAttention-2 or other GPUs.

**Where the simple design loses:** at 256 decode tokens, no-cache was faster than the Python-managed contiguous cache. At 2,048 tokens:

| Single-layer decode | p50 ms | Tokens/s |
|---|---:|---:|
| none | 959.98 | 2,133 |
| contiguous | 366.83 | 5,583 |
| paged | 700.74 | 2,923 |

Contiguous caching is 2.62× faster than no-cache here. Paging is slower than contiguous because this teaching implementation gathers/copies blocks; it is not a fused paged-attention kernel. All modes produce matching last-token outputs. These are synthetic single-layer measurements, not model serving throughput.

**Calculated capacity, separate from timings:** for the seeded 64-request workload, unused capacity is **49.98% contiguous vs 0.35% paged**. Four KV heads use **¼ the KV bytes** of sixteen at equal token capacity. A preallocated pool still reserves all of its blocks.

![Causal attention latency](results/attention_p50_ms_True.png)
![Incremental attention allocation](results/attention_incremental_peak_bytes_True.png)

Audit the captured evidence with `python scripts/verify_results.py`. Test-report hostnames are omitted.

[Full measurements and caveats](docs/RESULTS.md) · [Raw CSVs, manifests and test reports](results/) · [Measurement protocol](docs/MEASUREMENT.md)

## Reproduce

[Open the GPU notebook](https://colab.research.google.com/github/jatinmallarapu/attention-accel-bench/blob/main/notebooks/run_on_colab.ipynb) on a free T4 runtime. No account token or model download is needed. The notebook uses an isolated Python 3.11 environment to avoid changing Colab's packages.

```bash
git clone https://github.com/jatinmallarapu/attention-accel-bench.git
cd attention-accel-bench
python -m pip install -e '.[gpu,dev]' && python -m benchmarks.run_suite
```

On a CPU machine, install PyTorch from its CPU wheel index before `pip install -e '.[dev]'`, then run `make test` and `make capacity`. GPU benchmarking intentionally fails on CPU instead of reporting proxy numbers. See [measurement protocol](docs/MEASUREMENT.md) for warm-up, timing and memory definitions.

## How it works

```mermaid
flowchart LR
  Input[Q K V tensors] --> Oracle[FP64 reference tests]
  Input --> Naive[Materialized attention]
  Input --> SDPA[PyTorch SDPA dispatcher]
  Input --> Tiled[Triton online softmax]
  Oracle --> Check[Correctness gate]
  Naive --> Check
  SDPA --> Check
  Tiled --> Check
  Check --> Bench[CUDA events and allocator peak]
  Bench --> Evidence[CSV manifests plots profiler]
```

**Attention.** A textbook implementation writes an N×N score matrix to device memory. This kernel processes query and key/value tiles, keeping a per-query maximum, softmax denominator and weighted-value accumulator in on-chip storage. When a new tile increases the maximum, the previous denominator and accumulator are multiplied by `exp(old_max - new_max)`. This preserves the softmax normalization mathematically without retaining earlier scores. Floating-point arithmetic still introduces rounding error, which the tests measure against FP64 attention. Causal execution skips tiles above the diagonal and masks partial tiles, including non-power-of-two sequence lengths. GQA maps each group of query heads to a shared KV head without duplicating the KV tensors. The implementation removes the quadratic score allocation; computation remains quadratic in sequence length. It is a forward-only educational kernel, inspired by the [official Triton fused-attention tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html), rather than a replacement for a production inference engine.

**RMSNorm.** One program reduces each row in FP32 and applies the weight in a single kernel. Fusion reduces intermediate allocations and global-memory traffic. The bandwidth plot uses a stated logical minimum byte count; it is not a hardware DRAM-counter measurement.

**KV cache.** Contiguous storage reserves a maximum length per request. Paging assigns fixed-size blocks to live sequences and returns them on release. Tests check block boundaries, exhaustion without partial allocation, reuse and isolation between requests. This implementation's `gather()` copies blocks into a contiguous tensor: it demonstrates ownership and fragmentation, **not a fused PagedAttention kernel**. Releasing a sequence returns blocks to the pool but does not release the pool's reserved VRAM.

## PyTorch integration

```python
import torch
from attnbench.modules import Attention, RMSNorm

q = torch.randn(1, 16, 333, 64, device="cuda", dtype=torch.float16)
k = torch.randn(1, 4, 333, 64, device="cuda", dtype=torch.float16)
with torch.inference_mode():
    out = Attention(backend="triton", causal=True)(q, k, k)
    normalized = RMSNorm(64, backend="triton").cuda().half()(out)
```

Backend selection is explicit; custom kernels reject unsupported dtypes, layouts and gradients instead of silently copying or falling back. Eager/SDPA modules remain available for CPU references.

## What to inspect

| Engineering question | Implementation and evidence |
|---|---|
| Is online softmax correct? | `triton_attention.py`; FP64 oracle, causal prefix invariance and ragged-length tests |
| Which backend actually runs? | SDPA operator attribution, forced backend probes and CUDA profiler kernel names |
| Does fusion reduce traffic? | RMSNorm latency, incremental allocator peak and explicitly defined logical GB/s |
| Is cache speedup a fair comparison? | Every decode mode computes the same last-query output; no-cache recomputes prefix projections |
| What does paging save? | Seeded logical capacity simulation plus real block allocation/release tests |
| How does GQA affect storage? | 16-query/4-KV correctness check and fourfold KV-byte calculation at equal token capacity |

## Limitations and next steps

Custom kernels support FP16 contiguous self-attention only, head dimensions 16/32/64/128, without dropout, arbitrary masks or a backward pass. SDPA selects a backend based on hardware and inputs; it is **not assumed to use FlashAttention-2 on T4**. The tile sweep tunes one separate shape and publishes all candidates; it is not exhaustive autotuning.

Decode benchmarks are a single synthetic attention layer with projection and Python-loop overhead, not end-to-end LLM serving. Cache memory figures exclude model weights and the allocator's reserved pool. Measurements on one T4 do not establish portability or performance on Hopper, CPUs or AMD GPUs. Future work includes a fused paged decode kernel, backward support, shape-specific tuning, and layer streaming with measured PCIe/compute overlap. Tokenization and layer streaming are discussed as extensions, not implemented features. See [interview notes](docs/INTERVIEW_GUIDE.md).

Personal research project, not affiliated with OpenInfer. [MIT license](LICENSE). [References and attribution](THIRD_PARTY_NOTICES.md).
