"""
Tracer: PyTorch nn.Module -> TinyVision Graph IR.

Uses torch.fx to symbolically trace the model's forward() into a linear,
already-topologically-sorted sequence of placeholder / call_module /
call_function / call_method / output nodes, then walks that sequence once,
translating each fx node into zero or one ir.Node.

Shape bookkeeping: this module computes each node's output shape itself
(using ir.conv_out_size, the same formula ir.infer_shape uses) rather than
running a separate shape-propagation pass. That means the only thing that
has to be right here is the *static attributes* -- kernel size, stride,
padding, groups, negative_slope, ... -- pulled off each nn.Module or
function call. graph.validate() (called at the end of trace()) then
independently re-derives every shape from those attributes via
ir.infer_shape and fails loudly if the two disagree.

Deliberately narrow: it supports exactly the module/function vocabulary the
TinyVision op set covers (see ir.OP_*). Anything else raises
NotImplementedError naming the offending fx node -- a loud failure at trace
time beats a silently wrong graph, same philosophy as engine/src/model.c's
die().
"""

from __future__ import annotations

import operator

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from . import ir
from .ir import Graph, Node


def _pair(v):
    if isinstance(v, (tuple, list)):
        return int(v[0]), int(v[1])
    return int(v), int(v)


class _ModuleTracer:
    def __init__(self, model: nn.Module, input_shape: tuple[int, int, int, int]):
        self.model = model
        self.input_shape = input_shape
        self.env: dict[fx.Node, int] = {}  # fx Node -> our tensor id
        self.g = Graph(name=model.__class__.__name__)

    # -- helpers -----------------------------------------------------
    def _resolve(self, a):
        """fx Node -> our tensor id; anything else (python scalars) unchanged."""
        if isinstance(a, fx.Node):
            return self.env[a]
        return a

    def _const(self, name: str, tensor: torch.Tensor) -> int:
        arr = tensor.detach().cpu().numpy()
        return self.g.const(name, arr).id

    def _new_node(self, op: int, name: str, inputs: list[int], out_shape) -> int:
        out = self.g.new_tensor(f"{name}.out", out_shape)
        self.g.add_node(Node(op=op, name=name, inputs=list(inputs), output=out.id))
        return out.id

    def _simple_act(self, fx_node: fx.Node, x_id: int, op: int, name: str) -> None:
        out_id = self._new_node(op, name, [x_id], self.g.t(x_id).shape)
        self.env[fx_node] = out_id

    # -- module dispatch ----------------------------------------------
    def _trace_module(self, fx_node: fx.Node) -> None:
        mod = self.model.get_submodule(fx_node.target)
        x_id = self._resolve(fx_node.args[0])
        name = str(fx_node.target).replace(".", "_")
        xt = self.g.t(x_id)

        if isinstance(mod, nn.Conv2d):
            kh, kw = _pair(mod.kernel_size)
            sh, sw = _pair(mod.stride)
            ph, pw = _pair(mod.padding)
            groups = mod.groups
            in_ch, out_ch = mod.in_channels, mod.out_channels
            depthwise = groups > 1 and groups == in_ch == out_ch
            op = ir.OP_DEPTHWISE if depthwise else ir.OP_CONV2D

            w_id = self._const(f"{name}.weight", mod.weight)
            b_id = self._const(
                f"{name}.bias" if mod.bias is not None else f"{name}.bias_zero",
                mod.bias if mod.bias is not None else torch.zeros(out_ch),
            )

            oh = ir.conv_out_size(xt.shape[2], kh, sh, ph)
            ow = ir.conv_out_size(xt.shape[3], kw, sw, pw)
            out_id = self._new_node(op, name, [x_id, w_id, b_id], (1, out_ch, oh, ow))
            n = self.g.nodes[-1]
            n.attr_i[0:9] = [in_ch, out_ch, kh, kw, sh, sw, ph, pw, groups]
            n.attr_i[11] = 1  # has_bias
            self.env[fx_node] = out_id
            return

        if isinstance(mod, nn.BatchNorm2d):
            var = mod.running_var.detach()
            mean = mod.running_mean.detach()
            gamma = mod.weight.detach() if mod.weight is not None else torch.ones_like(var)
            beta = mod.bias.detach() if mod.bias is not None else torch.zeros_like(var)
            scale = gamma / torch.sqrt(var + mod.eps)
            shift = beta - mean * scale
            s_id = self._const(f"{name}.scale", scale)
            sh_id = self._const(f"{name}.shift", shift)
            out_id = self._new_node(ir.OP_BATCHNORM, name, [x_id, s_id, sh_id], xt.shape)
            self.env[fx_node] = out_id
            return

        if isinstance(mod, nn.ReLU):
            self._simple_act(fx_node, x_id, ir.OP_RELU, name)
            return
        if isinstance(mod, nn.ReLU6):
            self._simple_act(fx_node, x_id, ir.OP_RELU6, name)
            return
        if isinstance(mod, nn.LeakyReLU):
            out_id = self._new_node(ir.OP_LEAKYRELU, name, [x_id], xt.shape)
            self.g.nodes[-1].attr_f[0] = float(mod.negative_slope)
            self.env[fx_node] = out_id
            return
        if isinstance(mod, nn.Sigmoid):
            self._simple_act(fx_node, x_id, ir.OP_SIGMOID, name)
            return

        if isinstance(mod, nn.MaxPool2d):
            kh, kw = _pair(mod.kernel_size)
            sh, sw = _pair(mod.stride if mod.stride is not None else mod.kernel_size)
            ph, pw = _pair(mod.padding)
            oh = ir.conv_out_size(xt.shape[2], kh, sh, ph)
            ow = ir.conv_out_size(xt.shape[3], kw, sw, pw)
            out_id = self._new_node(ir.OP_MAXPOOL, name, [x_id], (1, xt.shape[1], oh, ow))
            self.g.nodes[-1].attr_i[2:8] = [kh, kw, sh, sw, ph, pw]
            self.env[fx_node] = out_id
            return

        if isinstance(mod, nn.AvgPool2d):
            kh, kw = _pair(mod.kernel_size)
            sh, sw = _pair(mod.stride if mod.stride is not None else mod.kernel_size)
            ph, pw = _pair(mod.padding)
            oh = ir.conv_out_size(xt.shape[2], kh, sh, ph)
            ow = ir.conv_out_size(xt.shape[3], kw, sw, pw)
            out_id = self._new_node(ir.OP_AVGPOOL, name, [x_id], (1, xt.shape[1], oh, ow))
            self.g.nodes[-1].attr_i[2:8] = [kh, kw, sh, sw, ph, pw]
            self.env[fx_node] = out_id
            return

        if isinstance(mod, nn.AdaptiveAvgPool2d):
            if mod.output_size not in (1, (1, 1)):
                raise NotImplementedError(
                    f"tracer: AdaptiveAvgPool2d only supports output_size=1, got {mod.output_size}"
                )
            out_id = self._new_node(ir.OP_GLOBALAVGPOOL, name, [x_id], (1, xt.shape[1], 1, 1))
            self.env[fx_node] = out_id
            return

        if isinstance(mod, nn.Linear):
            w_id = self._const(f"{name}.weight", mod.weight)
            b_id = self._const(
                f"{name}.bias" if mod.bias is not None else f"{name}.bias_zero",
                mod.bias if mod.bias is not None else torch.zeros(mod.out_features),
            )
            out_id = self._new_node(
                ir.OP_LINEAR, name, [x_id, w_id, b_id], (1, mod.out_features, 1, 1)
            )
            n = self.g.nodes[-1]
            n.attr_i[0] = mod.in_features
            n.attr_i[1] = mod.out_features
            n.attr_i[11] = 1
            self.env[fx_node] = out_id
            return

        if isinstance(mod, nn.Flatten):
            n_feat = xt.shape[1] * xt.shape[2] * xt.shape[3]
            out_id = self._new_node(ir.OP_FLATTEN, name, [x_id], (1, n_feat, 1, 1))
            self.env[fx_node] = out_id
            return

        if isinstance(mod, nn.Softmax):
            out_id = self._new_node(ir.OP_SOFTMAX, name, [x_id], xt.shape)
            self.env[fx_node] = out_id
            return

        if isinstance(mod, (nn.Dropout, nn.Identity)):
            self.env[fx_node] = x_id  # eval-mode no-op: alias, emit nothing
            return

        raise NotImplementedError(
            f"tracer: unsupported module {type(mod).__name__} ({fx_node.target})"
        )

    # -- function/method dispatch --------------------------------------
    def _trace_function(self, fx_node: fx.Node) -> None:
        target = fx_node.target
        name = fx_node.name

        if target in (torch.relu, F.relu):
            self._simple_act(fx_node, self._resolve(fx_node.args[0]), ir.OP_RELU, name)
            return
        if target is F.relu6:
            self._simple_act(fx_node, self._resolve(fx_node.args[0]), ir.OP_RELU6, name)
            return
        if target in (torch.sigmoid, F.sigmoid):
            self._simple_act(fx_node, self._resolve(fx_node.args[0]), ir.OP_SIGMOID, name)
            return
        if target is F.leaky_relu:
            x_id = self._resolve(fx_node.args[0])
            slope = fx_node.args[1] if len(fx_node.args) > 1 else fx_node.kwargs.get("negative_slope", 0.01)
            out_id = self._new_node(ir.OP_LEAKYRELU, name, [x_id], self.g.t(x_id).shape)
            self.g.nodes[-1].attr_f[0] = float(slope)
            self.env[fx_node] = out_id
            return

        if target is torch.flatten:
            x_id = self._resolve(fx_node.args[0])
            start_dim = fx_node.args[1] if len(fx_node.args) > 1 else fx_node.kwargs.get("start_dim", 0)
            if start_dim != 1:
                raise NotImplementedError("tracer: torch.flatten only supported with start_dim=1")
            xt = self.g.t(x_id)
            n_feat = xt.shape[1] * xt.shape[2] * xt.shape[3]
            out_id = self._new_node(ir.OP_FLATTEN, name, [x_id], (1, n_feat, 1, 1))
            self.env[fx_node] = out_id
            return

        if target in (torch.softmax, F.softmax):
            x_id = self._resolve(fx_node.args[0])
            out_id = self._new_node(ir.OP_SOFTMAX, name, [x_id], self.g.t(x_id).shape)
            self.env[fx_node] = out_id
            return

        if target in (operator.add, torch.add):
            a_id = self._resolve(fx_node.args[0])
            b_id = self._resolve(fx_node.args[1])
            if not isinstance(b_id, int):
                raise NotImplementedError("tracer: Add only supported between two activations")
            out_id = self._new_node(ir.OP_ADD, name, [a_id, b_id], self.g.t(a_id).shape)
            self.env[fx_node] = out_id
            return

        if target is torch.cat:
            ids = [self._resolve(t) for t in fx_node.args[0]]
            shapes = [self.g.t(i).shape for i in ids]
            n, _, h, w = shapes[0]
            total_c = sum(s[1] for s in shapes)
            out_id = self._new_node(ir.OP_CONCAT, name, ids, (n, total_c, h, w))
            self.env[fx_node] = out_id
            return

        raise NotImplementedError(f"tracer: unsupported function {target} ({fx_node.name})")

    def _trace_method(self, fx_node: fx.Node) -> None:
        target = fx_node.target
        x_id = self._resolve(fx_node.args[0])
        xt = self.g.t(x_id)

        if target == "flatten":
            start_dim = fx_node.args[1] if len(fx_node.args) > 1 else 1
            if start_dim != 1:
                raise NotImplementedError("tracer: .flatten() only supported with start_dim=1")
            n_feat = xt.shape[1] * xt.shape[2] * xt.shape[3]
            out_id = self._new_node(ir.OP_FLATTEN, fx_node.name, [x_id], (1, n_feat, 1, 1))
            self.env[fx_node] = out_id
            return

        if target in ("view", "reshape"):
            shape_args = list(fx_node.args[1:])
            if len(shape_args) == 2 and shape_args[1] == -1:
                n_feat = xt.shape[1] * xt.shape[2] * xt.shape[3]
                out_id = self._new_node(ir.OP_FLATTEN, fx_node.name, [x_id], (1, n_feat, 1, 1))
                self.env[fx_node] = out_id
                return
            raise NotImplementedError(f"tracer: unsupported .{target}{tuple(shape_args)}")

        if target == "mean":
            dims = fx_node.args[1] if len(fx_node.args) > 1 else fx_node.kwargs.get("dim")
            if dims in ((2, 3), [2, 3]):
                out_id = self._new_node(ir.OP_GLOBALAVGPOOL, fx_node.name, [x_id], (1, xt.shape[1], 1, 1))
                self.env[fx_node] = out_id
                return
            raise NotImplementedError("tracer: .mean() only supported over dims (2, 3)")

        raise NotImplementedError(f"tracer: unsupported method .{target}()")

    # -- driver -----------------------------------------------------
    def run(self) -> Graph:
        traced = fx.symbolic_trace(self.model)

        for fx_node in traced.graph.nodes:
            if fx_node.op == "placeholder":
                t = self.g.new_tensor("input", self.input_shape)
                self.g.input_id = t.id
                self.env[fx_node] = t.id

            elif fx_node.op == "call_module":
                self._trace_module(fx_node)

            elif fx_node.op == "call_function":
                self._trace_function(fx_node)

            elif fx_node.op == "call_method":
                self._trace_method(fx_node)

            elif fx_node.op == "get_attr":
                obj = self.model
                for part in str(fx_node.target).split("."):
                    obj = getattr(obj, part)
                self.env[fx_node] = self._const(str(fx_node.target), obj)

            elif fx_node.op == "output":
                ret = fx_node.args[0]
                if isinstance(ret, (tuple, list)):
                    ret = ret[0]
                self.g.output_id = self._resolve(ret)

            else:
                raise NotImplementedError(f"tracer: unsupported fx node kind {fx_node.op}")

        ir.recompute_shapes(self.g)  # consistency check: re-derive vs. infer_shape
        return self.g


def trace(model: nn.Module, input_shape: tuple[int, int, int, int]) -> Graph:
    """Trace `model` (put into eval mode) into a TinyVision Graph.

    `input_shape` is (1, C, H, W) -- batch is always 1, see ir.py's module
    docstring for why.
    """
    if input_shape[0] != 1:
        raise ValueError("TinyVision only supports batch size 1")
    model = model.eval()
    g = _ModuleTracer(model, input_shape).run()
    g.validate()
    return g
