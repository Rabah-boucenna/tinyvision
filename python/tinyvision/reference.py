"""
NumPy reference executor for the TinyVision graph IR.

Three jobs:

1. Constant folding needs to actually evaluate nodes at compile time.
2. The test suite needs golden values. PyTorch is the primary oracle, but
   requiring torch to run the C engine's tests would make the tests useless in
   exactly the environment where you most want them (a fresh machine, CI, a
   box with no GPU stack). This module is the fallback oracle, and it is
   cross-checked against PyTorch by tests/test_reference_vs_torch.py whenever
   torch happens to be installed.
3. It documents the semantics of every op in ~10 readable lines each, which is
   a far better spec than the C kernels.

Deliberately written for clarity over speed, except convolution, which uses
im2col because a Python 6-deep loop is unusably slow even at MNIST scale.
"""

from __future__ import annotations

import numpy as np

from .ir import (
    ACT_LEAKYRELU,
    ACT_NONE,
    ACT_RELU,
    ACT_RELU6,
    ACT_SIGMOID,
    OP_ADD,
    OP_AVGPOOL,
    OP_BATCHNORM,
    OP_CONCAT,
    OP_CONV2D,
    OP_DEPTHWISE,
    OP_FLATTEN,
    OP_GLOBALAVGPOOL,
    OP_LEAKYRELU,
    OP_LINEAR,
    OP_MAXPOOL,
    OP_PAD,
    OP_RELU,
    OP_RELU6,
    OP_SIGMOID,
    OP_SOFTMAX,
    Graph,
    Node,
)


# --------------------------------------------------------------------------
# primitives
# --------------------------------------------------------------------------
def apply_act(x: np.ndarray, act: int, param: float = 0.0) -> np.ndarray:
    if act == ACT_NONE:
        return x
    if act == ACT_RELU:
        return np.maximum(x, 0.0)
    if act == ACT_RELU6:
        return np.clip(x, 0.0, 6.0)
    if act == ACT_LEAKYRELU:
        return np.where(x >= 0, x, x * param)
    if act == ACT_SIGMOID:
        return 1.0 / (1.0 + np.exp(-x))
    raise ValueError(f"unknown activation code {act}")


def im2col(x: np.ndarray, kh: int, kw: int, sh: int, sw: int, ph: int, pw: int) -> np.ndarray:
    """(1,C,H,W) -> (C*kh*kw, OH*OW) patch matrix, matching the C kernel's layout."""
    _, c, h, w = x.shape
    oh = (h + 2 * ph - kh) // sh + 1
    ow = (w + 2 * pw - kw) // sw + 1
    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant")
    cols = np.empty((c * kh * kw, oh * ow), dtype=np.float32)
    idx = 0
    for ci in range(c):
        for ky in range(kh):
            for kx in range(kw):
                patch = xp[0, ci, ky : ky + sh * oh : sh, kx : kx + sw * ow : sw]
                cols[idx] = patch.reshape(-1)
                idx += 1
    return cols


def conv2d(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
    stride: tuple[int, int],
    pad: tuple[int, int],
    groups: int = 1,
    act: int = ACT_NONE,
    act_param: float = 0.0,
) -> np.ndarray:
    """w has shape (out_ch, in_ch//groups, kh, kw)."""
    _, cin, h, wd = x.shape
    oc, cin_g, kh, kw = w.shape
    sh, sw = stride
    ph, pw = pad
    oh = (h + 2 * ph - kh) // sh + 1
    ow = (wd + 2 * pw - kw) // sw + 1

    if groups == 1:
        cols = im2col(x, kh, kw, sh, sw, ph, pw)          # (cin*kh*kw, oh*ow)
        out = w.reshape(oc, -1).astype(np.float32) @ cols  # (oc, oh*ow)
    else:
        oc_g = oc // groups
        out = np.empty((oc, oh * ow), dtype=np.float32)
        for g in range(groups):
            xs = x[:, g * cin_g : (g + 1) * cin_g]
            cols = im2col(xs, kh, kw, sh, sw, ph, pw)
            wg = w[g * oc_g : (g + 1) * oc_g].reshape(oc_g, -1)
            out[g * oc_g : (g + 1) * oc_g] = wg @ cols

    out = out + b.reshape(-1, 1)
    out = apply_act(out, act, act_param)
    return out.reshape(1, oc, oh, ow).astype(np.float32)


def maxpool(x: np.ndarray, kh: int, kw: int, sh: int, sw: int, ph: int = 0, pw: int = 0) -> np.ndarray:
    _, c, h, w = x.shape
    oh = (h + 2 * ph - kh) // sh + 1
    ow = (w + 2 * pw - kw) // sw + 1
    # -inf padding so padded cells can never win the max (matches PyTorch)
    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant", constant_values=-np.inf)
    out = np.empty((1, c, oh, ow), dtype=np.float32)
    for i in range(oh):
        for j in range(ow):
            window = xp[0, :, i * sh : i * sh + kh, j * sw : j * sw + kw]
            out[0, :, i, j] = window.reshape(c, -1).max(axis=1)
    return out


def avgpool(x: np.ndarray, kh: int, kw: int, sh: int, sw: int, ph: int = 0, pw: int = 0) -> np.ndarray:
    _, c, h, w = x.shape
    oh = (h + 2 * ph - kh) // sh + 1
    ow = (w + 2 * pw - kw) // sw + 1
    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant")
    out = np.empty((1, c, oh, ow), dtype=np.float32)
    for i in range(oh):
        for j in range(ow):
            window = xp[0, :, i * sh : i * sh + kh, j * sw : j * sw + kw]
            # count_include_pad=True, i.e. PyTorch's default
            out[0, :, i, j] = window.reshape(c, -1).mean(axis=1)
    return out


def softmax(x: np.ndarray) -> np.ndarray:
    """Max-subtracted, over the flattened non-batch axis. The subtraction is
    not cosmetic: without it a logit around 90 overflows float32 exp()."""
    flat = x.reshape(1, -1)
    m = flat.max(axis=1, keepdims=True)
    e = np.exp(flat - m)
    return (e / e.sum(axis=1, keepdims=True)).reshape(x.shape).astype(np.float32)


# --------------------------------------------------------------------------
# node dispatch
# --------------------------------------------------------------------------
def eval_node(g: Graph, n: Node, ins: list[np.ndarray]) -> np.ndarray:
    x = ins[0]
    op = n.op

    if op in (OP_CONV2D, OP_DEPTHWISE):
        w = ins[1].reshape(n.out_ch, n.in_ch // max(n.groups, 1), n.kh, n.kw)
        b = ins[2].reshape(-1)
        return conv2d(
            x, w, b,
            stride=(n.stride_h, n.stride_w),
            pad=(n.pad_h, n.pad_w),
            groups=max(n.groups, 1),
            act=n.act,
            act_param=n.attr_f[0],
        )

    if op == OP_LINEAR:
        w = ins[1].reshape(n.out_ch, n.in_ch)
        b = ins[2].reshape(-1)
        y = w @ x.reshape(-1) + b
        return apply_act(y, n.act, n.attr_f[0]).reshape(1, n.out_ch, 1, 1).astype(np.float32)

    if op == OP_RELU:
        return np.maximum(x, 0.0).astype(np.float32)
    if op == OP_RELU6:
        return np.clip(x, 0.0, 6.0).astype(np.float32)
    if op == OP_LEAKYRELU:
        return np.where(x >= 0, x, x * n.attr_f[0]).astype(np.float32)
    if op == OP_SIGMOID:
        return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)

    if op == OP_MAXPOOL:
        return maxpool(x, n.kh, n.kw, n.stride_h, n.stride_w, n.pad_h, n.pad_w)
    if op == OP_AVGPOOL:
        return avgpool(x, n.kh, n.kw, n.stride_h, n.stride_w, n.pad_h, n.pad_w)
    if op == OP_GLOBALAVGPOOL:
        return x.mean(axis=(2, 3), keepdims=True).astype(np.float32)

    if op == OP_BATCHNORM:
        # already reduced to eval-mode affine form by the tracer
        scale = ins[1].reshape(1, -1, 1, 1)
        shift = ins[2].reshape(1, -1, 1, 1)
        return (x * scale + shift).astype(np.float32)

    if op == OP_ADD:
        return apply_act(x + ins[1], n.act, n.attr_f[0]).astype(np.float32)

    if op == OP_SOFTMAX:
        return softmax(x)

    if op == OP_FLATTEN:
        return x.reshape(1, -1, 1, 1)

    if op == OP_PAD:
        return np.pad(
            x, ((0, 0), (0, 0), (n.pad_h, n.pad_h), (n.pad_w, n.pad_w)), mode="constant"
        ).astype(np.float32)

    if op == OP_CONCAT:
        return np.concatenate(ins, axis=1).astype(np.float32)

    raise ValueError(f"reference executor has no implementation for op {op}")


def run_graph(g: Graph, x: np.ndarray, collect: bool = False):
    """Execute the whole graph. Returns the output, or (output, per-node dict)."""
    values: dict[int, np.ndarray] = {}
    for tid, t in g.tensors.items():
        if t.is_const:
            values[tid] = t.data.reshape(t.shape)
    values[g.input_id] = np.ascontiguousarray(x, dtype=np.float32).reshape(
        g.tensors[g.input_id].shape
    )

    trace: dict[str, np.ndarray] = {}
    for n in g.nodes:
        ins = [values[i] for i in n.inputs]
        out = eval_node(g, n, ins)
        expected = g.tensors[n.output].shape
        if tuple(out.shape) != tuple(expected):
            raise ValueError(
                f"reference executor: node {n.name} produced {out.shape}, graph says {expected}"
            )
        values[n.output] = out
        if collect:
            trace[n.name] = out

    result = values[g.output_id]
    return (result, trace) if collect else result
