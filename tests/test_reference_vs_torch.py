"""
Cross-checks python/tinyvision's NumPy reference executor (reference.py)
against PyTorch itself, through the real tracer + optimizer pipeline. This
is the primary correctness oracle whenever torch is available; reference.py
exists precisely so the same checks still work without it.

Run:
    python3 tests/test_reference_vs_torch.py
    python3 -m pytest tests/ -q
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "export"))

from tinyvision import passes, reference, tracer  # noqa: E402


def _check(model_cls, input_shape, cfg=None, seed=0, atol=1e-4):
    torch.manual_seed(seed)
    model = model_cls().eval()
    g = tracer.trace(model, input_shape)
    passes.run_all(g, cfg)

    x = torch.randn(*input_shape)
    with torch.no_grad():
        expected = model(x).numpy().reshape(-1)

    actual = reference.run_graph(g, x.numpy()).reshape(-1)

    max_diff = float(np.max(np.abs(expected - actual)))
    assert max_diff < atol, f"{model_cls.__name__}: max abs diff {max_diff} >= {atol}"
    return max_diff


def test_tinycnn():
    from model_def import TinyCNN

    diff = _check(TinyCNN, (1, 1, 28, 28))
    print(f"TinyCNN: max abs diff {diff:.2e}")


def test_tinycnn_v2():
    from model_def_v2 import TinyCNNv2

    diff = _check(TinyCNNv2, (1, 1, 28, 28))
    print(f"TinyCNNv2: max abs diff {diff:.2e}")


def test_tinycnn_v2_ablated():
    """Same graph, every optimization pass off -- must still match PyTorch,
    proving the passes are perf-only and never change the answer."""
    from model_def_v2 import TinyCNNv2

    diff = _check(TinyCNNv2, (1, 1, 28, 28), cfg=passes.OptConfig.none())
    print(f"TinyCNNv2 (unoptimized): max abs diff {diff:.2e}")


if __name__ == "__main__":
    test_tinycnn()
    test_tinycnn_v2()
    test_tinycnn_v2_ablated()
    print("all tests passed")
