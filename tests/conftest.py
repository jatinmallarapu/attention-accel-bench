"""CPU CI collects kernel tests without requiring a Triton installation."""

import importlib.util
import sys

import pytest
import torch

GPU = sys.platform == "linux" and torch.cuda.is_available() and importlib.util.find_spec("triton")


def pytest_collection_modifyitems(items):
    if not GPU:
        for item in items:
            if "gpu" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="requires Linux CUDA and Triton"))


@pytest.fixture(autouse=True)
def deterministic_inputs():
    torch.manual_seed(2026)
