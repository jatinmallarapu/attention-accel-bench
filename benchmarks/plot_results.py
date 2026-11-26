"""Render measured CSVs without injecting example or estimated performance values."""

import os
from pathlib import Path

# Colab exports an inline backend unavailable inside a clean subprocess environment.
os.environ["MPLBACKEND"] = "Agg"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    root = Path("results")
    attention = pd.read_csv(root / "attention.csv")
    measured = attention[attention.status == "measured"]
    for causal in (True, False):
        selected = measured[measured.causal == causal]
        for metric, label in [("p50_ms", "Latency (ms)"),
                              ("incremental_peak_bytes", "Incremental allocator peak (bytes)")]:
            ax = selected.pivot(index="seq_len", columns="impl", values=metric).plot(
                marker="o", logx=True, logy=True, figsize=(8, 4.5))
            ax.set(xlabel="Sequence length", ylabel=label,
                   title=f"FP16 attention, causal={causal}, B=4 H=16 D=64")
            ax.grid(alpha=0.25)
            plt.tight_layout()
            plt.savefig(root / f"attention_{metric}_{causal}.svg")
            plt.savefig(root / f"attention_{metric}_{causal}.png", dpi=150)
            plt.close()
    norm = pd.read_csv(root / "rmsnorm.csv")
    norm.pivot(index="hidden", columns="impl", values="effective_gb_s").plot(
        marker="o", ylabel="Logical minimum GB/s", title="RMSNorm: 4,096 rows")
    plt.tight_layout()
    plt.savefig(root / "rmsnorm_bandwidth.svg")
    plt.savefig(root / "rmsnorm_bandwidth.png", dpi=150)
    plt.close()
    decode = pd.read_csv(root / "kv_decode.csv")
    decode.pivot(index="tokens", columns="cache", values="tokens_s").plot(
        marker="o", ylabel="Tokens/s", title="Single-layer decode, including Python/cache overhead")
    plt.tight_layout()
    plt.savefig(root / "decode.svg")
    plt.savefig(root / "decode.png", dpi=150)
    plt.close()
    lines = ["# Measured operator results", "", "CUDA-event p50; compile excluded.", "",
             "| Workload | Implementation | p50 ms | p95 ms |", "|---|---|---:|---:|"]
    for row in measured[(measured.causal) & (measured.seq_len == 2048)].itertuples():
        lines.append(f"| Causal attention N=2048 | {row.impl} | {row.p50_ms:.4f} | {row.p95_ms:.4f} |")
    lines.extend(["", "See CSVs and manifests for all shapes, errors and allocator measurements."])
    (root / "SUMMARY.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
