"""Fail closed on correctness; retain a compact evidence bundle after every stage."""

import argparse
import base64
import subprocess
import sys
import zipfile
from pathlib import Path


def bundle():
    with zipfile.ZipFile("attention-results.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(Path("results").rglob("*")):
            if path.is_file() and "traces" not in path.parts:
                archive.write(path, path.as_posix())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    Path("results").mkdir(exist_ok=True)
    stages = [
        ["pytest", "-q", "--junitxml=results/gpu-tests.xml"],
        ["benchmarks.bench_attention"], ["benchmarks.bench_rmsnorm"],
        ["benchmarks.bench_kv_cache"], ["benchmarks.profile_attention"],
        ["benchmarks.plot_results"],
    ]
    for command in stages:
        print("STAGE", command[0], flush=True)
        subprocess.run([sys.executable, "-m", *command], check=True)
        bundle()
    if args.export:
        payload = base64.b64encode(Path("attention-results.zip").read_bytes()).decode()
        print("BEGIN_" + "ATTN_RESULTS\n" + payload + "\nEND_" + "ATTN_RESULTS", flush=True)


if __name__ == "__main__":
    main()
