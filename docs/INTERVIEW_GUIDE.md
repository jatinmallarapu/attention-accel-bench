# Design questions and tradeoffs

**Why does online softmax work?** Rescale the previous unnormalized sum and weighted-value accumulator by `exp(m_old-m_new)` when the running maximum changes. The numerator and denominator retain the same scale. Mathematical equivalence does not imply bitwise floating-point equality.

**Why doesn't tiling remove quadratic work?** Every allowed query/key pair still contributes. Tiling avoids writing the quadratic score matrix, improving IO complexity and peak workspace. The input/output footprint grows linearly at fixed batch, heads and head dimension.

**What would improve the attention kernel?** Inspect occupancy, register pressure and memory access before changing tile sizes. Sweep more shapes and architecture-specific configurations. Separate prefill from decode; a large-query prefill kernel is not an efficient one-token decode kernel. Measure custom GQA against the actual SDPA backend without expanded KV tensors where supported.

**Why is RMSNorm often memory-bound?** A row reduction and elementwise scaling do relatively little arithmetic per byte. Fusion removes intermediate reads/writes and launches. Logical GB/s suggests efficiency but a roofline claim requires measured memory traffic and hardware counters, not just the tensor byte formula.

**Why might paging lose on latency here?** Python block management and `gather()` add work and copies. Production PagedAttention reads block tables inside the attention kernel. This example demonstrates allocator correctness and internal fragmentation, while measuring the overhead honestly.

**How does GQA save memory?** At fixed token count, dtype and head dimension, 4 KV heads use one quarter the KV bytes of 16 KV heads. Query heads do not need their own cached keys and values. This is a capacity identity, not a claim of fourfold end-to-end speedup.

**What would layer streaming add?** Offload weights to host memory and prefetch the next layer while executing the current layer. Measure pinned-memory bandwidth, PCIe transfer time, staging-buffer size and overlap. It trades throughput and latency for reduced device residency. This repo does not implement it.

**Where does tokenization fit?** End-to-end profiling should separate CPU tokenization, host/device transfer, prefill and decode. Optimizing a GPU attention kernel cannot fix a CPU tokenizer bottleneck. A future serving harness should report all phases independently.

**What CUDA experience does this demonstrate?** Writing GPU programs in Triton, inspecting generated GPU kernel execution and managing memory/timing within PyTorch. It does not demonstrate a handwritten CUDA C++ extension or multi-GPU deployment.
