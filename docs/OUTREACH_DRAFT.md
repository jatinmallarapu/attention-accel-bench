# Draft only

Use only after the measured results are published, and insert an actual result rather than an estimate:

I built a correctness-first transformer acceleration lab in PyTorch and Triton, covering tiled attention, fused RMSNorm, GQA and KV-cache allocation. The T4 benchmark reports both wins and losses against PyTorch's actual SDPA backend, with FP64 correctness tests and profiler evidence. One useful finding was [insert measured finding]. The repository includes a runnable Colab notebook and raw CSVs so the comparison can be checked: https://github.com/jatinmallarapu/attention-accel-bench

This is a draft for the repository owner to edit and publish. No outreach has been sent.
