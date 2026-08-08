"""TinyVision graph compiler.

Traces a PyTorch model, optimizes it, and emits a .tvm file the C runtime
(engine/graph_runtime.c) can execute.

  ir.py         graph IR (Graph, Node, Tensor, op codes)
  tracer.py     nn.Module -> Graph (torch.fx based)
  passes.py     the optimizer (BN folding, activation fusion, ...)
  memplan.py    static arena allocator
  serialize.py  the .tvm on-disk format (writer + reader)
  reference.py  NumPy oracle, used for constant folding and as a torch-free
                fallback correctness check
"""

from . import ir, memplan, passes, reference, serialize, tracer  # noqa: F401
