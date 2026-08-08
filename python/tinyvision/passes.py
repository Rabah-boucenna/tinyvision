"""
Optimization passes over the TinyVision graph IR.

This module is "the compiler". Every pass takes a Graph and mutates it in
place, appending a one-line summary to `graph.pass_log` so the export step can
print an optimization report (and so the benchmark can show what each pass
actually bought).

Passes, in the order run_all() applies them:

  1. canonicalize          materialize implicit biases, normalize attributes
  2. fold_batchnorm        Conv -> BatchNorm  becomes  Conv with modified W,b
  3. fuse_activation       Conv/Linear/Add -> ReLU  becomes a fused epilogue
  4. remove_flatten        Flatten before Linear is a no-op on flat storage
  5. fold_constants        evaluate any subgraph whose inputs are all constant
  6. select_algorithms     pick a convolution kernel per node
  7. dead_code_elimination drop tensors and nodes nothing reads

Each pass is independently switchable through OptConfig, which is what makes
the ablation benchmark ("how much did fusion actually help?") possible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ir import (
    ACT_FOR_OP,
    ACT_NONE,
    ALGO_AUTO,
    ALGO_DEPTHWISE,
    ALGO_DIRECT_1X1,
    ALGO_IM2COL_GEMM,
    ALGO_NAIVE,
    OP_ADD,
    OP_BATCHNORM,
    OP_CONV2D,
    OP_DEPTHWISE,
    OP_FLATTEN,
    OP_LINEAR,
    OP_NAMES,
    Graph,
    Node,
    recompute_shapes,
)


@dataclass
class OptConfig:
    """Which passes to run. All-off reproduces the naive milestone-1 engine."""

    fold_batchnorm: bool = True
    fuse_activation: bool = True
    remove_flatten: bool = True
    fold_constants: bool = True
    select_algorithms: bool = True
    dead_code: bool = True
    # When False, every convolution is forced to the reference implementation.
    # Used by the ablation benchmark as the "before optimization" baseline.
    fast_kernels: bool = True

    @classmethod
    def none(cls) -> "OptConfig":
        return cls(
            fold_batchnorm=False,
            fuse_activation=False,
            remove_flatten=False,
            fold_constants=False,
            select_algorithms=True,  # still needed: runtime rejects ALGO_AUTO
            dead_code=False,
            fast_kernels=False,
        )


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _only_consumer(g: Graph, tid: int, node: Node) -> bool:
    """True if `node` is the single reader of tensor `tid` and tid isn't the output."""
    if tid == g.output_id:
        return False
    consumers = g.consumers(tid)
    return len(consumers) == 1 and consumers[0] is node


def _rewire(g: Graph, old: int, new: int) -> None:
    """Every node reading `old` now reads `new`."""
    for n in g.nodes:
        n.inputs = [new if i == old else i for i in n.inputs]
    if g.output_id == old:
        g.output_id = new


# --------------------------------------------------------------------------
# 1. canonicalize
# --------------------------------------------------------------------------
def canonicalize(g: Graph) -> None:
    """Give every Conv/Linear an explicit bias tensor.

    A bias-less convolution is rare enough that supporting it in the runtime
    would mean a branch in the hot epilogue for no benefit. Materializing a
    zero bias costs out_ch floats and removes the branch entirely.
    """
    added = 0
    for n in g.nodes:
        if n.op in (OP_CONV2D, OP_DEPTHWISE, OP_LINEAR):
            if len(n.inputs) < 3:
                bias = g.const(f"{n.name}.bias_zero", np.zeros(n.out_ch, dtype=np.float32))
                n.inputs = list(n.inputs) + [bias.id]
                added += 1
            n.attr_i[11] = 1
            if n.attr_i[8] <= 0:  # groups
                n.attr_i[8] = 1
    if added:
        g.log(f"canonicalize: materialized {added} implicit bias tensor(s)")


# --------------------------------------------------------------------------
# 2. Conv + BatchNorm folding
# --------------------------------------------------------------------------
def fold_batchnorm(g: Graph) -> None:
    """Fold an eval-mode BatchNorm into the weights of the convolution feeding it.

    BatchNorm at inference time is a per-channel affine map. The tracer already
    reduces (gamma, beta, running_mean, running_var, eps) to (scale, shift):

        y = x * scale + shift,   scale = gamma / sqrt(var + eps)
                                 shift = beta - mean * scale

    A convolution immediately before it is also affine in its output channel,
    so the two compose exactly:

        W'[oc] = W[oc] * scale[oc]
        b'[oc] = b[oc] * scale[oc] + shift[oc]

    This is exact, not an approximation, and it removes an entire memory pass
    over the activation -- usually the single biggest win on a BN-heavy net
    like MobileNet.
    """
    folded = 0
    removed: list[Node] = []

    for bn in g.nodes:
        if bn.op != OP_BATCHNORM:
            continue
        conv = g.producer(bn.inputs[0])
        if conv is None or conv.op not in (OP_CONV2D, OP_DEPTHWISE):
            continue
        if conv.act != ACT_NONE:
            continue  # activation already applied between them -- not foldable
        if not _only_consumer(g, conv.output, bn):
            continue

        w = g.t(conv.inputs[1])
        b = g.t(conv.inputs[2])
        scale = g.t(bn.inputs[1])
        shift = g.t(bn.inputs[2])
        if not (w.is_const and b.is_const and scale.is_const and shift.is_const):
            continue

        oc = conv.out_ch
        wd = w.data.reshape(oc, -1)
        s = scale.data.reshape(oc, 1)
        w.data = np.ascontiguousarray((wd * s).reshape(-1), dtype=np.float32)
        b.data = np.ascontiguousarray(
            b.data * scale.data + shift.data, dtype=np.float32
        )

        _rewire(g, bn.output, conv.output)
        removed.append(bn)
        folded += 1

    for n in removed:
        g.nodes.remove(n)
    if folded:
        g.log(f"fold_batchnorm: folded {folded} BatchNorm layer(s) into preceding convolutions")


# --------------------------------------------------------------------------
# 3. activation fusion
# --------------------------------------------------------------------------
def fuse_activation(g: Graph) -> None:
    """Fuse ReLU / ReLU6 / LeakyReLU / Sigmoid into the producer's epilogue.

    The standalone activation reads and writes the whole activation tensor.
    Applied inside the producer's bias-add loop, while the value is still in a
    register, it costs a single instruction and zero extra memory traffic.
    """
    fusable_producers = (OP_CONV2D, OP_DEPTHWISE, OP_LINEAR, OP_ADD)
    fused = 0
    removed: list[Node] = []

    for act in g.nodes:
        code = ACT_FOR_OP.get(act.op)
        if code is None:
            continue
        prod = g.producer(act.inputs[0])
        if prod is None or prod.op not in fusable_producers:
            continue
        if prod.act != ACT_NONE:
            continue
        if not _only_consumer(g, prod.output, act):
            continue

        prod.act = code
        prod.attr_f[0] = act.attr_f[0]  # leaky slope, unused otherwise
        _rewire(g, act.output, prod.output)
        removed.append(act)
        fused += 1

    for n in removed:
        g.nodes.remove(n)
    if fused:
        g.log(f"fuse_activation: fused {fused} activation(s) into producer epilogues")


# --------------------------------------------------------------------------
# 4. flatten elimination
# --------------------------------------------------------------------------
def remove_flatten(g: Graph) -> None:
    """Delete Flatten nodes.

    Tensor storage is already contiguous row-major NCHW, and PyTorch's
    flatten(1) walks C then H then W -- the exact same order. So a flatten is
    purely a reinterpretation of the shape, and the following Linear reads the
    same bytes either way. Dropping the node saves a full tensor copy.
    """
    removed: list[Node] = []
    for f in g.nodes:
        if f.op != OP_FLATTEN:
            continue
        if f.output == g.output_id:
            continue
        _rewire(g, f.output, f.inputs[0])
        removed.append(f)
    for n in removed:
        g.nodes.remove(n)
    if removed:
        g.log(f"remove_flatten: eliminated {len(removed)} Flatten node(s) (zero-copy reshape)")


# --------------------------------------------------------------------------
# 5. constant folding
# --------------------------------------------------------------------------
def fold_constants(g: Graph) -> None:
    """Evaluate any node whose inputs are all constants, at compile time.

    On the models shipped here this usually fires zero times -- which is the
    honest result and worth stating. It exists because it is cheap insurance:
    graph rewrites (especially BN folding on a branch) can leave behind
    all-constant subgraphs, and this sweeps them up instead of paying for them
    on every single inference.
    """
    from .reference import eval_node  # local import avoids a cycle

    folded = 0
    removed: list[Node] = []
    for n in g.nodes:
        if not n.inputs or not all(g.t(i).is_const for i in n.inputs):
            continue
        try:
            arrays = [g.t(i).data.reshape(g.t(i).shape) for i in n.inputs]
            out = eval_node(g, n, arrays)
        except Exception:
            continue  # not foldable by the reference executor; leave it alone
        t = g.t(n.output)
        t.kind = 1  # KIND_CONSTANT
        t.data = np.ascontiguousarray(out.reshape(-1), dtype=np.float32)
        removed.append(n)
        folded += 1

    for n in removed:
        g.nodes.remove(n)
    if folded:
        g.log(f"fold_constants: precomputed {folded} node(s) at compile time")


# --------------------------------------------------------------------------
# 6. algorithm selection
# --------------------------------------------------------------------------
def select_algorithms(g: Graph, fast: bool = True) -> None:
    """Choose a convolution kernel per node.

    The runtime has four convolution implementations and no dispatch logic of
    its own -- the choice is baked into the file, so there is no per-inference
    branching and the decision is visible/auditable in the exported model.

      depthwise    groups == channels; im2col would blow up the buffer for no
                   reuse, and the direct loop has a perfectly good access pattern
      direct-1x1   a 1x1 stride-1 conv already *is* a GEMM over the spatial
                   dimension; building an im2col copy of the input would be
                   pure wasted bandwidth
      im2col+gemm  the general case: pay one copy to turn convolution into a
                   dense matmul, then run the blocked SIMD microkernel
      naive        the six-loop reference, kept as the correctness oracle and
                   the "before" number in the ablation table
    """
    counts: dict[int, int] = {}
    for n in g.nodes:
        if n.op not in (OP_CONV2D, OP_DEPTHWISE):
            continue
        if not fast:
            n.algo = ALGO_NAIVE
        elif n.op == OP_DEPTHWISE or (n.groups > 1 and n.groups == n.in_ch == n.out_ch):
            n.algo = ALGO_DEPTHWISE
        elif n.kh == 1 and n.kw == 1 and n.stride_h == 1 and n.stride_w == 1 and n.pad_h == 0 and n.pad_w == 0 and n.groups == 1:
            n.algo = ALGO_DIRECT_1X1
        elif n.groups == 1:
            n.algo = ALGO_IM2COL_GEMM
        else:
            n.algo = ALGO_NAIVE  # general grouped conv: reference path
        counts[n.algo] = counts.get(n.algo, 0) + 1

    if counts:
        from .ir import ALGO_NAMES

        desc = ", ".join(f"{ALGO_NAMES[k]}x{v}" for k, v in sorted(counts.items()))
        g.log(f"select_algorithms: {desc}")

    for n in g.nodes:
        if n.op in (OP_CONV2D, OP_DEPTHWISE) and n.algo == ALGO_AUTO:
            raise ValueError(f"node {n.name} left with ALGO_AUTO")


# --------------------------------------------------------------------------
# 7. dead code elimination
# --------------------------------------------------------------------------
def dead_code_elimination(g: Graph) -> None:
    live = g.live_tensor_ids()
    keep_nodes = [n for n in g.nodes if n.output in live]
    dropped_nodes = len(g.nodes) - len(keep_nodes)
    g.nodes = keep_nodes

    used: set[int] = {g.input_id, g.output_id}
    for n in g.nodes:
        used.update(n.inputs)
        used.add(n.output)
    dropped_tensors = [tid for tid in g.tensors if tid not in used]
    for tid in dropped_tensors:
        del g.tensors[tid]

    if dropped_nodes or dropped_tensors:
        g.log(
            f"dead_code_elimination: removed {dropped_nodes} node(s), "
            f"{len(dropped_tensors)} tensor(s)"
        )


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def run_all(g: Graph, cfg: OptConfig | None = None) -> Graph:
    cfg = cfg or OptConfig()
    before_nodes = len(g.nodes)

    canonicalize(g)
    if cfg.fold_batchnorm:
        fold_batchnorm(g)
    if cfg.fuse_activation:
        fuse_activation(g)
    if cfg.remove_flatten:
        remove_flatten(g)
    if cfg.fold_constants:
        fold_constants(g)
    if cfg.select_algorithms:
        select_algorithms(g, fast=cfg.fast_kernels)
    if cfg.dead_code:
        dead_code_elimination(g)

    recompute_shapes(g)
    g.validate()
    g.log(f"total: {before_nodes} nodes -> {len(g.nodes)} nodes")
    return g


def optimization_report(g: Graph) -> str:
    lines = ["Optimization report", "-" * 60]
    if not g.pass_log:
        lines.append("  (no passes ran)")
    for entry in g.pass_log:
        lines.append(f"  {entry}")
    lines.append("-" * 60)
    op_counts: dict[str, int] = {}
    for n in g.nodes:
        op_counts[OP_NAMES.get(n.op, str(n.op))] = op_counts.get(OP_NAMES.get(n.op, str(n.op)), 0) + 1
    lines.append("  final ops: " + ", ".join(f"{k}x{v}" for k, v in sorted(op_counts.items())))
    return "\n".join(lines)
