# Attention Acceleration Bench

**Triton kernels and reproducible benchmarks for transformer attention, RMSNorm and KV-cache strategies.**

[![tests](https://github.com/jatinmallarapu/attention-accel-bench/actions/workflows/tests.yml/badge.svg)](https://github.com/jatinmallarapu/attention-accel-bench/actions/workflows/tests.yml)
![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%20%E2%80%93%203.12-blue)
![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6-orange)
![License MIT](https://img.shields.io/badge/license-MIT-green)

An inference engineering lab: implement the math, verify it against high-precision references, measure the actual device, and publish the evidence. Includes online-softmax attention, fused RMSNorm, grouped-query attention (GQA), cache allocation and equivalent last-token decode experiments.

## Results and evidence

GPU measurements are being collected. No GPU speedup is claimed until the measured CSVs, hardware manifests and GPU test report are committed. CPU CI verifies reference math, cache ownership and decode equivalence; it skips CUDA tests explicitly.

The seeded 64-request capacity experiment is available through `make capacity`. It calculates logical capacity and fragmentation, rather than claiming measured GPU memory savings.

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

Custom kernels support FP16 contiguous self-attention only, head dimensions 16/32/64/128, without dropout, arbitrary masks or a backward pass. SDPA selects a backend based on hardware and inputs; it is **not assumed to use FlashAttention-2 on T4**. No claim of beating SDPA is made in advance. The tile sweep tunes one separate shape and publishes all candidates; it is not exhaustive autotuning.

Decode benchmarks are a single synthetic attention layer with projection and Python-loop overhead, not end-to-end LLM serving. Cache memory figures exclude model weights and the allocator's reserved pool. Measurements on one T4 do not establish portability or performance on Hopper, CPUs or AMD GPUs. Future work includes a fused paged decode kernel, backward support, shape-specific tuning, and layer streaming with measured PCIe/compute overlap. Tokenization and layer streaming are discussed as extensions, not implemented features. See [interview notes](docs/INTERVIEW_GUIDE.md).

Personal research project, not affiliated with OpenInfer. [MIT license](LICENSE). [References and attribution](THIRD_PARTY_NOTICES.md).
