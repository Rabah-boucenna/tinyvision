"""
TinyVision graph IR.

This is the middle of the pipeline: a PyTorch model is traced into a Graph of
Nodes and Tensors, the optimizer rewrites that Graph, the memory planner
assigns arena offsets to it, and the serializer writes it out as a .tvm file
that the C runtime executes.

Design notes
------------
* Everything is NCHW, N == 1. Batch is deliberately out of scope: this engine
  targets single-image latency (edge inference), which is the case where a
  from-scratch engine can actually be competitive.
* All shapes are resolved *here*, in Python, not in C. The C runtime never
  computes a shape -- it reads them out of the file. That keeps the runtime
  small and makes every shape bug a Python bug, where it is far easier to find.
* Tensors are either ACTIVATION (live in the arena, offset assigned by the
  memory planner) or CONSTANT (live in the weight blob, offset assigned by the
  serializer). Weights are ordinary graph tensors, not a side channel, so
  constant folding is just a graph rewrite.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# --------------------------------------------------------------------------
# Op codes. These integers are part of the on-disk format -- append only,
# never renumber. They must stay in sync with tv_op_t in engine/include/graph.h.
# --------------------------------------------------------------------------
OP_CONV2D = 1
OP_DEPTHWISE = 2
OP_LINEAR = 3
OP_RELU = 4
OP_RELU6 = 5
OP_MAXPOOL = 6
OP_AVGPOOL = 7
OP_GLOBALAVGPOOL = 8
OP_BATCHNORM = 9
OP_ADD = 10
OP_SOFTMAX = 11
OP_FLATTEN = 12
OP_LEAKYRELU = 13
OP_SIGMOID = 14
OP_CONCAT = 15
OP_PAD = 16

OP_NAMES = {
    OP_CONV2D: "Conv2D",
    OP_DEPTHWISE: "DepthwiseConv2D",
    OP_LINEAR: "Linear",
    OP_RELU: "ReLU",
    OP_RELU6: "ReLU6",
    OP_MAXPOOL: "MaxPool",
    OP_AVGPOOL: "AvgPool",
    OP_GLOBALAVGPOOL: "GlobalAvgPool",
    OP_BATCHNORM: "BatchNorm",
    OP_ADD: "Add",
    OP_SOFTMAX: "Softmax",
    OP_FLATTEN: "Flatten",
    OP_LEAKYRELU: "LeakyReLU",
    OP_SIGMOID: "Sigmoid",
    OP_CONCAT: "Concat",
    OP_PAD: "Pad",
}

# Fused activation codes (attr_i[9] on Conv/Linear).
ACT_NONE = 0
ACT_RELU = 1
ACT_RELU6 = 2
ACT_LEAKYRELU = 3
ACT_SIGMOID = 4

ACT_NAMES = {
    ACT_NONE: "",
    ACT_RELU: "+ReLU",
    ACT_RELU6: "+ReLU6",
    ACT_LEAKYRELU: "+LeakyReLU",
    ACT_SIGMOID: "+Sigmoid",
}

# Which elementwise ops can be folded into a preceding Conv/Linear.
ACT_FOR_OP = {
    OP_RELU: ACT_RELU,
    OP_RELU6: ACT_RELU6,
    OP_LEAKYRELU: ACT_LEAKYRELU,
    OP_SIGMOID: ACT_SIGMOID,
}

# Convolution kernel selection (attr_i[10]). AUTO is resolved by the
# select_algorithms pass; the runtime never sees AUTO.
ALGO_AUTO = 0
ALGO_NAIVE = 1
ALGO_IM2COL_GEMM = 2
ALGO_DIRECT_1X1 = 3
ALGO_DEPTHWISE = 4

ALGO_NAMES = {
    ALGO_AUTO: "auto",
    ALGO_NAIVE: "naive",
    ALGO_IM2COL_GEMM: "im2col+gemm",
    ALGO_DIRECT_1X1: "direct-1x1",
    ALGO_DEPTHWISE: "depthwise",
}

# Tensor kinds.
KIND_ACTIVATION = 0
KIND_CONSTANT = 1

N_ATTR_I = 12
N_ATTR_F = 4
MAX_INPUTS = 4


@dataclass
class Tensor:
    """A value in the graph. Shape is always 4D (n, c, h, w)."""

    id: int
    name: str
    shape: tuple[int, int, int, int]
    kind: int = KIND_ACTIVATION
    data: np.ndarray | None = None  # only for KIND_CONSTANT
    offset: int = -1  # arena byte offset (activations) or blob offset (constants)

    @property
    def numel(self) -> int:
        n, c, h, w = self.shape
        return n * c * h * w

    @property
    def nbytes(self) -> int:
        return self.numel * 4

    @property
    def is_const(self) -> bool:
        return self.kind == KIND_CONSTANT

    def __repr__(self) -> str:
        k = "const" if self.is_const else "act"
        return f"<T{self.id} {self.name} {tuple(self.shape)} {k}>"


@dataclass
class Node:
    """One operation. `inputs` and `output` are tensor ids."""

    op: int
    name: str
    inputs: list[int]
    output: int
    attr_i: list[int] = field(default_factory=lambda: [0] * N_ATTR_I)
    attr_f: list[float] = field(default_factory=lambda: [0.0] * N_ATTR_F)

    def __repr__(self) -> str:
        return f"<{OP_NAMES.get(self.op, self.op)} {self.name} in={self.inputs} out={self.output}>"

    # -- convenience accessors for conv-like attributes -------------------
    @property
    def in_ch(self) -> int:
        return self.attr_i[0]

    @property
    def out_ch(self) -> int:
        return self.attr_i[1]

    @property
    def kh(self) -> int:
        return self.attr_i[2]

    @property
    def kw(self) -> int:
        return self.attr_i[3]

    @property
    def stride_h(self) -> int:
        return self.attr_i[4]

    @property
    def stride_w(self) -> int:
        return self.attr_i[5]

    @property
    def pad_h(self) -> int:
        return self.attr_i[6]

    @property
    def pad_w(self) -> int:
        return self.attr_i[7]

    @property
    def groups(self) -> int:
        return self.attr_i[8]

    @property
    def act(self) -> int:
        return self.attr_i[9]

    @act.setter
    def act(self, v: int) -> None:
        self.attr_i[9] = v

    @property
    def algo(self) -> int:
        return self.attr_i[10]

    @algo.setter
    def algo(self, v: int) -> None:
        self.attr_i[10] = v

    @property
    def has_bias(self) -> int:
        return self.attr_i[11]


class Graph:
    """A whole model: tensors, nodes in topological (execution) order."""

    def __init__(self, name: str = "model") -> None:
        self.name = name
        self.tensors: dict[int, Tensor] = {}
        self.nodes: list[Node] = []
        self.input_id: int = -1
        self.output_id: int = -1
        self._next_id = 0
        self.arena_bytes = 0
        self.scratch_bytes = 0
        self.pass_log: list[str] = []
        self.class_labels: list[str] = []

    # -- construction ----------------------------------------------------
    def new_tensor(
        self,
        name: str,
        shape: tuple[int, int, int, int],
        kind: int = KIND_ACTIVATION,
        data: np.ndarray | None = None,
    ) -> Tensor:
        tid = self._next_id
        self._next_id += 1
        t = Tensor(id=tid, name=name, shape=tuple(int(s) for s in shape), kind=kind, data=data)
        self.tensors[tid] = t
        return t

    def const(self, name: str, arr: np.ndarray) -> Tensor:
        """Register a constant tensor from a numpy array of any rank <= 4."""
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        shape = list(arr.shape)
        while len(shape) < 4:
            shape.insert(0, 1)
        if len(shape) > 4:
            raise ValueError(f"constant {name} has rank {len(shape)} > 4")
        return self.new_tensor(name, tuple(shape), kind=KIND_CONSTANT, data=arr.reshape(-1))

    def add_node(self, node: Node) -> Node:
        self.nodes.append(node)
        return node

    def t(self, tid: int) -> Tensor:
        return self.tensors[tid]

    # -- queries ---------------------------------------------------------
    def producer(self, tid: int) -> Node | None:
        for n in self.nodes:
            if n.output == tid:
                return n
        return None

    def consumers(self, tid: int) -> list[Node]:
        return [n for n in self.nodes if tid in n.inputs]

    def live_tensor_ids(self) -> set[int]:
        """Tensor ids actually reachable from the output. Used by DCE."""
        keep: set[int] = {self.output_id, self.input_id}
        producers = {n.output: n for n in self.nodes}
        stack = [self.output_id]
        while stack:
            tid = stack.pop()
            node = producers.get(tid)
            if node is None:
                continue
            for i in node.inputs:
                if i not in keep:
                    keep.add(i)
                    stack.append(i)
        return keep

    def log(self, msg: str) -> None:
        self.pass_log.append(msg)

    # -- validation ------------------------------------------------------
    def validate(self) -> None:
        """Catch malformed graphs in Python rather than as a C segfault."""
        seen_outputs: set[int] = set()
        defined: set[int] = {tid for tid, t in self.tensors.items() if t.is_const}
        defined.add(self.input_id)

        if self.input_id not in self.tensors:
            raise ValueError("graph has no input tensor")
        if self.output_id not in self.tensors:
            raise ValueError("graph has no output tensor")

        for i, node in enumerate(self.nodes):
            if len(node.inputs) > MAX_INPUTS:
                raise ValueError(f"node {node.name} has {len(node.inputs)} inputs, max {MAX_INPUTS}")
            for tid in node.inputs:
                if tid not in self.tensors:
                    raise ValueError(f"node {node.name} reads unknown tensor {tid}")
                if tid not in defined:
                    raise ValueError(
                        f"node {node.name} (index {i}) reads tensor {tid} "
                        f"before it is produced -- nodes must be topologically sorted"
                    )
            if node.output in seen_outputs:
                raise ValueError(f"tensor {node.output} written by more than one node")
            if self.tensors[node.output].is_const:
                raise ValueError(f"node {node.name} writes to constant tensor {node.output}")
            seen_outputs.add(node.output)
            defined.add(node.output)

            expected = infer_shape(self, node)
            actual = self.tensors[node.output].shape
            if tuple(expected) != tuple(actual):
                raise ValueError(
                    f"node {node.name}: declared output shape {actual} "
                    f"but shape inference says {expected}"
                )

        if self.output_id not in defined:
            raise ValueError("graph output is never produced")

    def summary(self) -> str:
        lines = [f"Graph '{self.name}': {len(self.nodes)} nodes, {len(self.tensors)} tensors"]
        lines.append(f"  input  T{self.input_id} {self.tensors[self.input_id].shape}")
        lines.append(f"  output T{self.output_id} {self.tensors[self.output_id].shape}")
        for n in self.nodes:
            shape = self.tensors[n.output].shape
            extra = ""
            if n.op in (OP_CONV2D, OP_DEPTHWISE):
                extra = (
                    f" k={n.kh}x{n.kw} s={n.stride_h} p={n.pad_h} g={n.groups}"
                    f" {ALGO_NAMES[n.algo]}{ACT_NAMES[n.act]}"
                )
            elif n.op == OP_LINEAR:
                extra = f" {n.in_ch}->{n.out_ch}{ACT_NAMES[n.act]}"
            elif n.op in (OP_MAXPOOL, OP_AVGPOOL):
                extra = f" k={n.kh}x{n.kw} s={n.stride_h} p={n.pad_h}"
            lines.append(f"  {OP_NAMES.get(n.op, n.op):<16} {str(shape):<20}{extra}")
        return "\n".join(lines)

    def total_params(self) -> int:
        return sum(t.numel for t in self.tensors.values() if t.is_const)

    def total_macs(self) -> int:
        """Multiply-accumulate count. The denominator for GFLOP/s numbers."""
        macs = 0
        for n in self.nodes:
            _, oc, oh, ow = self.tensors[n.output].shape
            if n.op in (OP_CONV2D, OP_DEPTHWISE):
                macs += oc * oh * ow * (n.in_ch // max(n.groups, 1)) * n.kh * n.kw
            elif n.op == OP_LINEAR:
                macs += n.in_ch * n.out_ch
        return macs


# --------------------------------------------------------------------------
# Shape inference
# --------------------------------------------------------------------------
def conv_out_size(size: int, k: int, stride: int, pad: int) -> int:
    return (size + 2 * pad - k) // stride + 1


def infer_shape(g: Graph, node: Node) -> tuple[int, int, int, int]:
    """Output shape of `node` given the shapes of its inputs."""
    x = g.tensors[node.inputs[0]].shape
    n, c, h, w = x

    if node.op in (OP_CONV2D, OP_DEPTHWISE):
        oh = conv_out_size(h, node.kh, node.stride_h, node.pad_h)
        ow = conv_out_size(w, node.kw, node.stride_w, node.pad_w)
        return (n, node.out_ch, oh, ow)

    if node.op in (OP_MAXPOOL, OP_AVGPOOL):
        oh = conv_out_size(h, node.kh, node.stride_h, node.pad_h)
        ow = conv_out_size(w, node.kw, node.stride_w, node.pad_w)
        return (n, c, oh, ow)

    if node.op == OP_GLOBALAVGPOOL:
        return (n, c, 1, 1)

    if node.op == OP_LINEAR:
        return (n, node.out_ch, 1, 1)

    if node.op == OP_FLATTEN:
        return (n, c * h * w, 1, 1)

    if node.op == OP_PAD:
        return (n, c, h + 2 * node.pad_h, w + 2 * node.pad_w)

    if node.op == OP_CONCAT:
        total = sum(g.tensors[i].shape[1] for i in node.inputs)
        return (n, total, h, w)

    # Elementwise: ReLU, ReLU6, LeakyReLU, Sigmoid, BatchNorm, Add, Softmax
    return x


def recompute_shapes(g: Graph) -> None:
    """Re-run shape inference over the whole graph, in place."""
    for node in g.nodes:
        g.tensors[node.output].shape = infer_shape(g, node)
