"""Audit captured GPU results; normalize checkout line endings for source hashes."""

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1]
assert json.loads((root / "results/run_status.json").read_text())["status"] == "complete"
report = ET.parse(root / "results/gpu-tests.xml").getroot()
for suite in report.iter("testsuite"):
    assert int(suite.get("failures", "0")) == 0 and int(suite.get("errors", "0")) == 0
    assert int(suite.get("skipped", "0")) == 0
print("GPU tests:", sum(int(s.get("tests", "0")) for s in report.iter("testsuite")))
for path in sorted((root / "results").glob("*.manifest.json")):
    manifest = json.loads(path.read_text())
    for name, wanted in manifest["source_sha256"].items():
        assert (
            hashlib.sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == wanted
        ), (name, path.name)
    print(path.name, manifest["gpu"], manifest["torch"], manifest["triton"])
for name in ["attention", "rmsnorm", "kv_decode", "attention_tile_sweep"]:
    frame = pd.read_csv(root / f"results/{name}.csv")
    measured = frame[frame.status == "measured"]
    assert (measured.p50_ms > 0).all() and (measured.p95_ms >= measured.p50_ms).all()
    print(name, len(measured), "measured rows")
for name in ["naive", "sdpa", "triton"]:
    profile = json.loads((root / f"results/profile_{name}.json").read_text())
    assert profile["kernel_launches"] > 0
    print(name, "kernels per call:", profile["kernel_launches"] / profile["iterations"])
print("Evidence audit passed")
