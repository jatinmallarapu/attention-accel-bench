# Measurement protocol

Seed 2026; FP16 inputs; FP32 custom accumulators; TF32 disabled. The manifest captures GPU, compute capability, VRAM, driver, CUDA/PyTorch/Triton/Python versions and SHA-256 for every implementation and benchmark source file.

1. Run correctness tests before benchmarks. GPU tests use FP64 attention or eager RMSNorm as an oracle, including odd lengths, causal masking, GQA and large activation scales.
2. Compile and warm up each implementation before timing. CUDA events time repeated calls on the default stream, synchronized at each sample. Report p50/p95 across samples of per-call means, not individual request latency or service tail latency. Attention/RMSNorm use 20 samples × 10 calls; tuning uses 7 × 5; decode uses 5 × 1.
3. Measure one separate forward pass after resetting allocator peak statistics. Subtract live-input allocation from the peak. Report output bytes and additional workspace separately. This covers PyTorch allocator allocations, not CUDA context, driver memory or complete process VRAM. Inputs and reference outputs are already live and excluded from the increment.
4. Sweep attention N=333,512,1024,2048,4096,8192; B=4,H=16,D=64, causal and noncausal. Naive N>2048 is a predeclared memory-budget skip, not a measured OOM. Tile tuning uses B=2,H=8,N=1024,D=64 and six configurations. All candidate timings/failures are retained.
5. Record actual SDPA operator dispatch and force each backend on a small probe. Unsupported backends remain explicit. Do not generalize FlashAttention availability from another GPU architecture.
6. RMSNorm uses 4,096 rows and widths 768,1024,4096,5120,8192. Logical bytes are `(2*x.numel()+weight.numel())*element_size`, an effective minimum traffic metric. Cache behavior can make this different from physical DRAM throughput.
7. Decode uses a single packed projection, d_model=1024,H=16 and 256–2048 generated tokens. The no-cache path reprojects the prefix but computes only the last query. All three outputs must match. Paging's materializing gather and Python overhead are included.
8. Capacity simulation draws 64 request lengths uniformly from 100–4000 inclusive. Compare 4,096 contiguous slots per request with 16-token blocks. These are calculated capacity figures, not GPU allocator measurements. A preallocated paged pool can reserve more memory than occupied blocks.

Profiler compilation is warmed up. Ten forwards are captured per implementation. Raw Chrome traces are excluded from Git because they are large; compact kernel-name counts and operator tables are committed. Timings collected inside a profiler are diagnostic, not the headline performance numbers.

Repeat on an idle GPU for stronger estimates. Clock variability, shared runtime conditions, thermal state, small sample counts and Python dispatch affect results. This project reports one device run rather than confidence intervals over independent GPU sessions.
