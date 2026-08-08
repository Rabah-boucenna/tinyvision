#!/usr/bin/env python3
"""
Compiles a PyTorch model through the full TinyVision milestone-2 pipeline:

    nn.Module --(tracer.trace)-->        Graph IR
              --(passes.run_all)-->      optimized Graph IR
              --(memplan.run)-->         arena-planned Graph IR
              --(serialize.save)-->      model.tvm

and writes a matching <out>.input.bin / <out>.expected.bin pair (PyTorch's
own forward pass on the same random input) so the C runtime's output
(engine/graph_runtime.c, built as `tvm_run`) can be diffed against it
bit-for-bit -- see verify_v2.py.

Usage:
    python3 compile.py tinycnn    --out ../build/tinycnn
    python3 compile.py tinycnn_v2 --out ../build/tinycnn_v2
    python3 compile.py tinycnn_v2 --out ../build/tinycnn_v2_ablated --ablate
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "export"))

from tinyvision import memplan, passes, serialize, tracer  # noqa: E402


def _load_model(name: str):
    if name == "tinycnn":
        from model_def import TinyCNN

        return TinyCNN(), (1, 1, 28, 28)
    if name == "tinycnn_v2":
        from model_def_v2 import TinyCNNv2

        return TinyCNNv2(), (1, 1, 28, 28)
    raise SystemExit(f"unknown model {name!r}; choices: tinycnn, tinycnn_v2")


def compile_model(name: str, out_prefix: Path, cfg: "passes.OptConfig | None" = None) -> None:
    torch.manual_seed(0)
    model, input_shape = _load_model(name)
    model.eval()

    g = tracer.trace(model, input_shape)
    before = g.summary()

    passes.run_all(g, cfg)
    memplan.run(g)

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    tvm_path = serialize.save(g, out_prefix.with_suffix(".tvm"))
    serialize.dump_text(g, out_prefix.with_suffix(".tvm.txt"))

    x = torch.randn(*input_shape)
    with torch.no_grad():
        y = model(x)

    x.numpy().astype("float32").tofile(out_prefix.with_suffix(".input.bin"))
    y.numpy().astype("float32").tofile(out_prefix.with_suffix(".expected.bin"))

    print(f"=== {name} ===")
    print(before)
    print()
    print(passes.optimization_report(g))
    print()
    print(memplan.report(g))
    print()
    print(f"wrote {tvm_path}")
    print(f"wrote {out_prefix.with_suffix('.input.bin')}")
    print(f"wrote {out_prefix.with_suffix('.expected.bin')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=["tinycnn", "tinycnn_v2"])
    ap.add_argument("--out", required=True, type=Path, help="output path prefix, e.g. ../build/tinycnn")
    ap.add_argument("--ablate", action="store_true", help="disable all optimization passes (OptConfig.none())")
    args = ap.parse_args()

    cfg = passes.OptConfig.none() if args.ablate else passes.OptConfig()
    compile_model(args.model, args.out, cfg)
