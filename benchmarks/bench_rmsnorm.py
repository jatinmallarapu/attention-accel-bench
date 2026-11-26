"""Logical bytes/s is an effective bandwidth metric, not measured DRAM traffic."""

import torch

from attnbench.reference import rmsnorm_eager

from .common import environment, measure, numerical_error, require_gpu, save


@torch.inference_mode()
def run():
    from attnbench.triton_rmsnorm import triton_rmsnorm

    require_gpu()
    rows = []
    for hidden in (768, 1024, 4096, 5120, 8192):
        x = torch.randn(4096, hidden, dtype=torch.float16, device="cuda")
        weight = torch.randn(hidden, dtype=x.dtype, device=x.device)
        reference = rmsnorm_eager(x, weight)
        for name, fn in [("eager", rmsnorm_eager), ("triton", triton_rmsnorm)]:
            result = fn(x, weight)
            torch.testing.assert_close(result, reference, atol=0.01, rtol=0.01)
            errors = numerical_error(result, reference)
            del result
            timing = measure(lambda: fn(x, weight))
            logical = (2 * x.numel() + weight.numel()) * x.element_size()
            rows.append({"impl": name, "rows": 4096, "hidden": hidden, "status": "measured",
                         **errors, **timing, "logical_bytes": logical,
                         "effective_gb_s": logical / timing["p50_ms"] / 1e6})
    return save("rmsnorm", rows, environment())


if __name__ == "__main__":
    run()
