# Measured operator results

CUDA-event p50; compile excluded.

| Workload | Implementation | p50 ms | p95 ms |
|---|---|---:|---:|
| Causal attention N=2048 | naive | 51.4286 | 51.9401 |
| Causal attention N=2048 | sdpa_auto | 3.4747 | 3.4920 |
| Causal attention N=2048 | triton | 2.5203 | 2.8955 |

See CSVs and manifests for all shapes, errors and allocator measurements.
