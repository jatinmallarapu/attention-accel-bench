# T4 results and interpretation

Measured source commit: [`b7371ad`](https://github.com/jatinmallarapu/attention-accel-bench/tree/b7371adbe2742aaafc4cde3d9103f6c19214b251). Source hashes are embedded in each manifest. All 59 tests passed; all benchmark stages completed. Charts are derived from the measured CSVs.

## Attention

| Causal | N | Naive p50 ms | SDPA p50 ms | Triton p50 ms |
|---|---:|---:|---:|---:|
| True | 333 | 1.5930 | 0.1134 | 0.0812 |
| True | 512 | 2.8485 | 0.1795 | 0.1292 |
| True | 1024 | 11.0865 | 0.9055 | 0.5816 |
| True | 2048 | 51.4286 | 3.4747 | 2.5203 |
| True | 4096 | budget skip | 13.6196 | 9.7469 |
| True | 8192 | budget skip | 47.7095 | 32.8284 |
| False | 333 | 1.4995 | 0.1670 | 0.1304 |
| False | 512 | 2.1895 | 0.3568 | 0.1761 |
| False | 1024 | 8.4553 | 1.5540 | 1.0324 |
| False | 2048 | 38.3757 | 6.0372 | 4.0670 |
| False | 4096 | budget skip | 24.9437 | 17.0297 |
| False | 8192 | budget skip | 99.0936 | 62.1552 |

## Profiling findings

- Over ten warmed-up causal forwards at N=2,048, the materialized reference launched **90 GPU kernels (9 per forward)**, including GEMMs, mask operations, casts and softmax.
- SDPA launched **10 CUTLASS SM75 memory-efficient attention kernels (1 per forward)**. The custom Triton implementation launched **10 `_attention` kernels (1 per forward)**. Fewer launches explain the reference gap but do not alone explain the difference between the two fused implementations.
- The tiled kernel avoids the N×N PyTorch allocation. Its attention allocator peak equals its output allocation at these tested shapes. This says nothing about register spills, CUDA context memory or process-wide reserved VRAM; hardware-counter profiling is a next step.

Operator tables and kernel counts are in `results/profile_*.txt` and `results/profile_*.json`. Raw Chrome traces can be regenerated with `make profile`; they are excluded from Git.

## RMSNorm and decode

![RMSNorm logical bandwidth](../results/rmsnorm_bandwidth.png)
![Equivalent decode throughput](../results/decode.png)

Width 4,096: fused RMSNorm reports 220.13 logical minimum GB/s. This is an effective tensor-byte metric, not measured DRAM traffic. The eager baseline uses multiple elementwise operations and FP32 intermediates, so its logical minimum metric understates its actual memory traffic.

The decode cache pays Python indexing/copy overhead that can dominate short sequences. The paged gather also materializes the prefix on every step. A production paged decode kernel should read block tables directly; this repo intentionally exposes that remaining work.

## Scope of the evidence

One T4 runtime, one synthetic workload family and FP16 inference only. CUDA-event sample distributions are not confidence intervals over independent sessions. GPU clocks and shared-runtime conditions may change timings. Tile tuning uses a separate shape and six candidates; no exhaustive search or universal optimality is claimed. No end-to-end model accuracy, training/backward performance, multi-GPU throughput or Hopper results were measured.
