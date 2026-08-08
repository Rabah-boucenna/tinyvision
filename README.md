# TinyVision

A CNN inference engine built from scratch in C, verified against PyTorch at
every stage. There are two complete, independently-verified pipelines in
this repo:

* **Milestone 1** — a naive C engine that reads a hand-exported text
  architecture file and a raw weight blob, and runs a fixed CNN forward
  pass. No compiler, no optimization, one op = one function.
* **Milestone 2** — a real graph compiler. It traces an arbitrary PyTorch
  model with `torch.fx`, builds an internal graph IR, optimizes that graph
  (BatchNorm folding, activation fusion, dead code elimination, convolution
  algorithm selection), statically plans an activation memory arena, and
  serializes the result to a compact binary `.tvm` file that a second,
  more capable C runtime executes.

Milestone 2 does not replace milestone 1 — both exist, both build, both are
checked bit-for-bit against PyTorch. Milestone 1 is the correctness
baseline milestone 2 is measured against.

Every weight in every demo model is random. The point everywhere is
**numeric agreement with PyTorch**, not a trained/useful classifier.

---

## Table of contents

1. [How it all fits together](#how-it-all-fits-together)
2. [Milestone 1 — naive engine](#milestone-1--naive-engine)
   - [Pipeline](#milestone-1-pipeline)
   - [File-by-file](#milestone-1-file-by-file)
   - [`model.arch` / `weights.bin` format](#modelarch--weightsbin-format)
3. [Milestone 2 — graph compiler + runtime](#milestone-2--graph-compiler--runtime)
   - [Pipeline](#milestone-2-pipeline)
   - [File-by-file](#milestone-2-file-by-file)
   - [`.tvm` binary format](#tvm-binary-format)
4. [Repo layout](#repo-layout)
5. [Build & run](#build--run)

---

## How it all fits together

```
                    ┌─────────────────────┐        ┌──────────────────────┐
                    │     MILESTONE 1      │        │      MILESTONE 2      │
                    │   (naive, hand-fed)  │        │  (compiler-driven)    │
                    └─────────────────────┘        └──────────────────────┘

export/model_def.py                        export/model_def.py
        │                                   export/model_def_v2.py
        ▼                                            │
export/export_model.py                               ▼
        │                                   python/tinyvision/tracer.py
        ▼                                            │  (torch.fx trace)
  model.arch (text)                                  ▼
  weights.bin (raw f32)                    python/tinyvision/ir.py (Graph)
        │                                            │
        ▼                                            ▼
engine/src/model.c                         python/tinyvision/passes.py
  (text parser + dispatch)                           │  (optimize in place)
        │                                            ▼
        ▼                                   python/tinyvision/memplan.py
engine/src/ops_*.c                                   │  (arena offsets)
  (one .c file per op)                                ▼
        │                                   python/tinyvision/serialize.py
        ▼                                            │  (write .tvm)
   engine_bin                                         ▼
        │                                        model.tvm
        ▼                                            │
export/verify.py                                      ▼
  (diff vs PyTorch)                        engine/src/graph_runtime.c
                                            engine/include/graph.h
                                                       │  (load + execute .tvm)
                                                       ▼
                                                   tvm_run
                                                       │
                                                       ▼
                                            python/verify_v2.py
                                              (diff vs PyTorch)
```

Both pipelines end the same way: run the C binary, dump raw float32 bytes,
compare against PyTorch's own output for the same random input, and fail
loudly (`FAIL - divergence too large`) if the max absolute difference isn't
tiny (`< 1e-4`).

---

## Milestone 1 — naive engine

### Milestone-1 pipeline

```
PyTorch model (export/model_def.py)
        │
        ▼
export/export_model.py  →  writes model.arch (text) + weights.bin (float32, packed)
        │                →  also runs a forward pass on a random input and
        │                   saves input.bin + output_expected.bin
        ▼
engine/  (C)  loads model.arch + weights.bin, runs forward pass on input.bin,
              writes output_actual.bin                    (binary: engine_bin)
        │
        ▼
export/verify.py  →  compares output_actual.bin vs output_expected.bin
```

No optimization anywhere in this half of the repo: no SIMD, no operator
fusion, no threading, and the engine calls `malloc`/`free` once per layer.
That's intentional — the only question milestone 1 answers is "does a
from-scratch engine compute exactly what PyTorch computes," and keeping
every op naive keeps that question easy to answer by inspection.

### Milestone-1 file-by-file

**`export/model_def.py`** — the reference model, `TinyCNN`. Two conv blocks
(`Conv2d(1,8,k=3,p=1)` → `ReLU` → `MaxPool(2,2)`, then `Conv2d(8,16,k=3,p=1)`
→ `ReLU` → `MaxPool(2,2)`), then `Flatten` → `Linear(784,64)` → `ReLU` →
`Linear(64,10)` → `Softmax`. Input is `1×1×28×28` (MNIST-shaped). Besides
the normal `forward()`, the class carries two extra methods that only exist
to drive the exporter: `arch_lines()` returns the exact text lines that go
into `model.arch`, and `weight_tensors()` returns the model's learnable
tensors in the precise order the C engine expects to read them out of
`weights.bin` (conv1.weight, conv1.bias, conv2.weight, conv2.bias,
fc1.weight, fc1.bias, fc2.weight, fc2.bias).

**`export/export_model.py`** — the exporter script. Seeds `torch.manual_seed(0)`
for reproducibility, instantiates `TinyCNN`, writes `model.arch` from
`arch_lines()`, writes `weights.bin` by concatenating every tensor from
`weight_tensors()` as raw little-endian float32, then generates one random
`1×1×28×28` input, runs it through the real PyTorch model, and saves both
the input and PyTorch's own output as raw float32 (`input.bin`,
`output_expected.bin`) — these are the two files the C engine's output gets
checked against.

**`engine/include/tensor.h`** — defines `Tensor`: a flat `{c, h, w, float
*data}` struct, always batch-size 1. `tensor_alloc(c,h,w)` does one
`calloc`; `tensor_free` frees it. `tensor_at(t, ch, y, x)` is the one
indexing helper every op uses, computing `data[(ch*h + y)*w + x]` — i.e.
storage is row-major NCHW with N implicit. 1D tensors (post-flatten,
post-linear) reuse the same struct with `h = w = 1` and `c = length`, so
every op stays written in terms of `Tensor` with no special-casing.

**`engine/include/ops.h`** — declares the five op functions the engine
supports: `op_conv2d`, `op_relu_inplace`, `op_maxpool`, `op_linear`,
`op_softmax_inplace`. Documents the weight layout convention: conv weights
are `[out_ch, in_ch, k, k]` row-major, linear weights are `[out_features,
in_features]` row-major — both exactly PyTorch's own in-memory layout, so
`export_model.py` never has to transpose or reshape anything before writing
bytes.

**`engine/include/model.h`** — declares the single entry point
`model_run(arch_path, weights_path, input)`, which parses `model.arch`,
streams weights out of `weights.bin`, executes every layer in order, and
returns the final `Tensor`. No error-handling contract beyond "exit(1) with
a message on anything wrong" — the design note in the header explicitly
says v1 favors making bugs loud over handling them gracefully.

**`engine/src/tensor.c`** — implements `tensor_alloc`/`tensor_free`. Nothing
clever: `calloc(c*h*w, sizeof(float))`.

**`engine/src/ops_conv2d.c`** — `op_conv2d`. Direct (non-im2col), six nested
loops: output channel → output row → output col → input channel → kernel
row → kernel col. Zero-padding handled by bounds-checking
`iy = oy*stride - pad + ky` / `ix = ox*stride - pad + kx` and skipping
out-of-range reads (equivalent to zero-padding since the accumulator
already starts at `bias[oc]` and nothing is added for skipped positions).
Weight indexing: `weight[((oc*in_ch + ic)*k + ky)*k + kx]`, matching
PyTorch's `[out_ch, in_ch, k, k]` layout exactly. The file's own comment
calls this "the baseline every future optimization gets measured against" —
that promise is what milestone 2's `conv_naive_grouped` in
`graph_runtime.c` keeps, generalized to grouped convolution.

**`engine/src/ops_relu.c`** — `op_relu_inplace`: one loop, `if (x[i] < 0) x[i]
= 0`.

**`engine/src/ops_maxpool.c`** — `op_maxpool`: four nested loops (channel,
output row, output col, then kernel row/col), tracking a running max
initialized to `-FLT_MAX`. No padding support (milestone 1 never needs it —
`MAXPOOL k=2 stride=2` is the only pooling shape used).

**`engine/src/ops_linear.c`** — `op_linear`: for every output feature, dot
product of the input vector against that output's weight row, plus bias.
`O(out_features × in_features)`, no blocking.

**`engine/src/ops_softmax.c`** — `op_softmax_inplace`: numerically-stable
softmax over the *whole* tensor (max-subtract, `expf`, normalize by sum).
Because by the time softmax runs the tensor has already been flattened by
the preceding `LINEAR` layers down to `(out_features, 1, 1)`, "whole
tensor" and "class dimension" are the same thing.

**`engine/src/model.c`** — the interpreter. `WeightReader` wraps
`weights.bin`: it's read into memory once, and `next_floats(wr, count)`
hands out sequential, non-overlapping slices as each layer asks for its
weights — there's no shape information stored in the binary at all, so the
reader trusts `model.arch` completely and just walks forward through the
blob. `model_run()` opens `model.arch`, reads it one line at a time with
`fgets`, and dispatches on a `strncmp` prefix match: `INPUT` checks the
declared shape against the tensor actually passed in; `CONV2D` reads
`in/out/k/stride/pad` with `sscanf`, pulls `out_ch*in_ch*k*k` weight floats
and `out_ch` bias floats out of the reader, and calls `op_conv2d`; `RELU`
and `MAXPOOL`/`LINEAR`/`SOFTMAX` follow the same pattern; `FLATTEN` is free
— since storage is already contiguous row-major `(c,h,w)` and that's
exactly PyTorch's `flatten(1)` order too, it's purely a metadata change
(`c = c*h*w; h = w = 1`), no data movement. Every intermediate tensor is
freed as soon as the next layer's output replaces it.

**`engine/src/main.c`** — CLI entry point for `engine_bin`. Takes exactly 4
args (`model.arch weights.bin input.bin output.bin`), loads the input as a
raw float32 blob (hardcoded to `1×28×28` — the comment flags this as the
one thing to fix first if a second input shape is ever needed), calls
`model_run`, writes the output tensor's bytes back out raw.

**`export/verify.py`** — reads `output_expected.bin` and whatever output
file it's pointed at (`output_actual.bin` by default), computes elementwise
`abs(a-b)`, prints the max, and exits non-zero with `FAIL` if that max is
`≥ 1e-4`.

### `model.arch` / `weights.bin` format

`model.arch` is a line-based text file, one layer per line:

```
INPUT C H W
CONV2D in=<C> out=<C> k=<K> stride=<S> pad=<P>
RELU
MAXPOOL k=<K> stride=<S>
FLATTEN
LINEAR in=<N> out=<M>
SOFTMAX
```

`weights.bin` stores every learnable tensor back-to-back, in the order its
layer appears in `model.arch`, each as raw float32, row-major (`CONV2D` →
weight `[out,in,k,k]` then bias `[out]`; `LINEAR` → weight `[out,in]` then
bias `[out]`). Shapes are never stored in the binary — the engine derives
them from `model.arch`, which keeps the C loader tiny (no JSON dependency).

---

## Milestone 2 — graph compiler + runtime

Milestone 1 hardcodes one architecture into two hand-written
representations (the PyTorch model and a matching text `model.arch`) kept
in sync by hand — add a layer to one and you must remember to add it to the
other. Milestone 2 removes that duplication entirely: **one** PyTorch model
is the only source of truth, and a real compiler pipeline derives
everything else from it.

### Milestone-2 pipeline

```
PyTorch model (any nn.Module — export/model_def.py or export/model_def_v2.py)
        │
        ▼
python/tinyvision/tracer.py     torch.fx trace → Graph IR (python/tinyvision/ir.py)
        │
        ▼
python/tinyvision/passes.py     the optimizer:
        │                         1. canonicalize          — materialize implicit biases
        │                         2. fold_batchnorm         — Conv→BN becomes Conv w/ modified W,b
        │                         3. fuse_activation        — Conv/Linear/Add→ReLU becomes one node
        │                         4. remove_flatten         — Flatten before Linear is a no-op
        │                         5. fold_constants         — evaluate all-constant subgraphs early
        │                         6. select_algorithms      — pick a conv kernel per node
        │                         7. dead_code_elimination  — drop unreachable nodes/tensors
        ▼
python/tinyvision/memplan.py    static arena allocator: every activation gets a
        │                       byte offset into one shared buffer, reusing space
        │                       between tensors whose lifetimes don't overlap
        ▼
python/tinyvision/serialize.py  writes the .tvm file (header + tensor table +
        │                       node table + weight blob — no JSON/protobuf)
        ▼
                              model.tvm
        │
        ▼
engine/graph_runtime.c (+ engine/include/graph.h)
        │    loads the .tvm file, does exactly one malloc for the whole
        │    activation arena and one for im2col scratch, then executes
        │    each node by dispatching on the algorithm/activation the
        │    compiler already baked in — zero per-inference branching.
        │                                                 (binary: tvm_run)
        ▼
python/verify_v2.py   compares tvm_run's output against PyTorch's own
                       forward pass (max abs diff)
```

`python/tinyvision/reference.py` is a third, independent implementation of
every op (NumPy this time). It has two jobs: it's what `fold_constants`
calls to actually evaluate constant subgraphs at compile time, and it's the
torch-free oracle `tests/test_reference_vs_torch.py` cross-checks against
real PyTorch whenever torch happens to be installed — useful in a CI
environment with no GPU/torch stack.

Two demo models exercise this pipeline end to end:

* **`export/model_def.py` (`TinyCNN`)** — the milestone-1 model, traced
  through the *new* pipeline too, as a cross-check that both engines agree
  on the same architecture and the same random weights produce the same
  output.
* **`export/model_def_v2.py` (`TinyCNNv2`)** — a small "MobileNet-style"
  block designed specifically to give every pass and every convolution
  algorithm something real to do:
  - `Conv2d → BatchNorm2d → ReLU` (stem) — BN folds into the conv, then
    ReLU fuses into the (now BN-folded) conv's epilogue. One node in the
    end.
  - a depthwise `Conv2d(groups=8)` → `BatchNorm2d` → `ReLU` — same folding/
    fusion, but `select_algorithms` routes it to the dedicated depthwise
    kernel instead of the general one.
  - a pointwise 1×1 `Conv2d` → `BatchNorm2d`, no activation after it (its
    consumer is the residual `Add`, not fusable) — exercises the
    direct-1×1 algorithm and a folded-but-unfused conv.
  - `y + identity` — a residual add across the depthwise/pointwise branch.
  - `AdaptiveAvgPool2d(1)` → `Flatten` → `Linear` → `Softmax` — the
    `Flatten` here is a genuine no-op (input and output shape are already
    identical) and gets eliminated by `remove_flatten`.

### Milestone-2 file-by-file

#### `python/tinyvision/ir.py` — the graph IR

Defines the vocabulary every other module speaks:

- **Op codes** (`OP_CONV2D=1` … `OP_PAD=16`) — plain integers, documented as
  append-only/never-renumber because they're part of the on-disk `.tvm`
  format, not just an in-memory enum.
- **Activation codes** (`ACT_NONE/RELU/RELU6/LEAKYRELU/SIGMOID`) — the
  "fused epilogue" a Conv/Linear/Add node can carry instead of a standalone
  activation node.
- **Algorithm codes** (`ALGO_AUTO/NAIVE/IM2COL_GEMM/DIRECT_1X1/DEPTHWISE`) —
  which convolution kernel a node has been assigned; `ALGO_AUTO` is a
  placeholder the `select_algorithms` pass is required to resolve before
  the graph is considered valid.
- **`Tensor`** dataclass — a value in the graph: `id`, `name`, 4D `shape`,
  `kind` (`ACTIVATION` or `CONSTANT`), `data` (only for constants), and
  `offset` (arena byte offset for activations, weight-blob offset for
  constants, assigned later by `memplan.py`/`serialize.py`).
- **`Node`** dataclass — one operation: `op`, `inputs` (tensor ids, ≤4),
  `output` (one tensor id), a 12-slot `attr_i` int array and a 4-slot
  `attr_f` float array. Convenience properties (`in_ch`, `out_ch`, `kh`,
  `kw`, `stride_h/w`, `pad_h/w`, `groups`, `act`, `algo`, `has_bias`) read
  fixed indices out of `attr_i` — this fixed-slot layout is what lets the
  same 128-byte C struct (`tv_node_t` in `graph.h`) represent every op type
  without a union.
- **`Graph`** class — the whole model: a `tensors` dict, an ordered `nodes`
  list, `input_id`/`output_id`. Key methods: `producer(tid)` /
  `consumers(tid)` (linear scans — fine at this graph size), `live_tensor_ids()`
  (backward reachability from the output, used by DCE),
  `validate()` (re-derives every node's output shape via `infer_shape` and
  raises if it disagrees with the stored shape — this is what catches a
  tracer bug immediately instead of letting a wrong shape silently
  propagate), `total_params()`/`total_macs()` (used in `summary()`'s
  report).
- **`infer_shape(g, node)` / `recompute_shapes(g)`** — the one place shape
  arithmetic lives: conv/pool output size via `conv_out_size` (the standard
  `(size + 2*pad - k)//stride + 1` formula), `GLOBALAVGPOOL` → `(n,c,1,1)`,
  `LINEAR` → `(n,out_ch,1,1)`, `FLATTEN` → `(n, c*h*w, 1, 1)`, `PAD` grows
  H/W, `CONCAT` sums channel counts, everything else (activations,
  BatchNorm, Add, Softmax) passes the input shape through unchanged.

#### `python/tinyvision/tracer.py` — PyTorch model → Graph IR

The one file that turns an arbitrary `nn.Module` into an `ir.Graph`. Uses
`torch.fx.symbolic_trace`, which walks the model's `forward()` and returns
an already topologically-sorted list of `placeholder` / `call_module` /
`call_function` / `call_method` / `output` nodes — the tracer's job is just
to translate each of those into zero or one `ir.Node`.

- **Shape strategy**: rather than running a separate shape-propagation
  pass, the tracer computes each node's output shape itself, using the
  exact same `ir.conv_out_size` formula `ir.infer_shape` uses internally.
  That means the tracer only has to get *static attributes* right (kernel
  size, stride, padding, groups, negative_slope, …); `Graph.validate()`
  then independently re-derives every shape and fails loudly if the two
  disagree — a bug in the tracer's shape math can't silently produce a
  wrong-but-plausible graph.
- **`_trace_module`** — dispatches on `type(submodule)`:
  - `nn.Conv2d` → `OP_CONV2D`, or `OP_DEPTHWISE` if
    `groups > 1 and groups == in_channels == out_channels`. Registers
    `weight` and `bias` (or a materialized zero bias) as graph constants.
  - `nn.BatchNorm2d` → `OP_BATCHNORM`. This is the one op the tracer does
    real math for, not just attribute copying: it reduces PyTorch's 5-value
    eval-mode BN (`gamma, beta, running_mean, running_var, eps`) down to
    the two values the runtime actually needs, `scale = gamma/sqrt(var+eps)`
    and `shift = beta - mean*scale`, so `fold_batchnorm` downstream can
    compose them into the preceding conv's weights with pure arithmetic.
  - `nn.ReLU`/`ReLU6`/`LeakyReLU`/`Sigmoid` → the matching `OP_*`.
  - `nn.MaxPool2d`/`AvgPool2d` → `OP_MAXPOOL`/`OP_AVGPOOL` with
    kernel/stride/padding attrs.
  - `nn.AdaptiveAvgPool2d` → `OP_GLOBALAVGPOOL` (only `output_size=1` is
    supported — anything else raises `NotImplementedError`).
  - `nn.Linear` → `OP_LINEAR`.
  - `nn.Flatten`/`nn.Softmax` → `OP_FLATTEN`/`OP_SOFTMAX`.
  - `nn.Dropout`/`nn.Identity` → no node at all; the fx node is just
    aliased to its input's tensor id (correct because both are no-ops in
    eval mode).
- **`_trace_function`** — handles the functional call style
  (`torch.relu(x)`, `x + y`, `torch.flatten(x, 1)`, `torch.cat(...)`, …),
  which is how `model_def.py`'s `TinyCNN.forward()` is actually written.
  `operator.add`/`torch.add` becomes `OP_ADD` (residual connections);
  `torch.cat` becomes `OP_CONCAT`.
- **`_trace_method`** — handles tensor method calls like `x.flatten(1)`,
  `x.view(n, -1)`, `x.mean((2,3))`.
- Anything not covered raises `NotImplementedError` naming the exact fx
  node — deliberately narrow, on the theory that a loud failure at trace
  time beats a silently wrong graph (same philosophy as `model.c`'s
  `die()` in milestone 1).
- **`trace(model, input_shape)`** — the public entry point: forces the
  model into eval mode, asserts batch size 1, runs the tracer, and calls
  `graph.validate()` before returning.

#### `python/tinyvision/passes.py` — the optimizer

Seven passes, each independently toggleable via `OptConfig` (which is what
makes `compile.py --ablate` — "how much did optimization actually buy?" —
possible: `OptConfig.none()` turns everything off except the algorithm
selector, which it forces to `ALGO_NAIVE` for every conv instead of
skipping).

1. **`canonicalize`** — gives every Conv/Linear an explicit bias input
   (materializing a zero-bias constant if the module had `bias=False`), so
   the runtime never needs a "does this node have a bias" branch.
2. **`fold_batchnorm`** — for every `BatchNorm` node whose sole producer is
   a `Conv`/`Depthwise` node with no activation already applied, folds the
   BN's `(scale, shift)` directly into the conv's weight/bias
   (`W' = W*scale`, `b' = b*scale + shift`) and deletes the BN node. This
   is exact, not an approximation — BatchNorm at inference time is a
   per-output-channel affine map, and a convolution is also affine in its
   output channel, so the two compose exactly.
3. **`fuse_activation`** — for every `ReLU`/`ReLU6`/`LeakyReLU`/`Sigmoid`
   node whose sole producer is a `Conv`/`Depthwise`/`Linear`/`Add` node
   with no activation yet, sets the producer's `act` attribute and deletes
   the standalone activation node. Applied inside the producer's own
   bias-add loop (in C), this costs one instruction and zero extra memory
   traffic compared to a full extra pass over the tensor.
4. **`remove_flatten`** — deletes `Flatten` nodes (except one that happens
   to be the graph's final output), rewiring consumers straight to the
   flatten's input. Safe because tensor storage is already contiguous
   row-major NCHW and PyTorch's `flatten(1)` walks C→H→W — the same order —
   so a flatten never actually needs to move bytes.
5. **`fold_constants`** — for any node whose *every* input is a constant,
   evaluates it immediately via `reference.eval_node` and replaces it with
   a constant tensor. On both demo models this fires zero times (there's no
   all-constant subgraph to fold) — the pass docstring calls that "the
   honest result," included as cheap insurance against future graphs where
   BN folding on a branch leaves one behind.
6. **`select_algorithms`** — the only pass that touches `attr_i[ALGO]`.
   Depthwise (`groups==channels`) → `ALGO_DEPTHWISE`; 1×1/stride-1/pad-0/
   groups-1 → `ALGO_DIRECT_1X1`; general groups-1 → `ALGO_IM2COL_GEMM`;
   anything else (general grouped conv) → `ALGO_NAIVE`. With
   `fast_kernels=False` (i.e. `OptConfig.none()`), every conv is forced to
   `ALGO_NAIVE` regardless of shape — this is why the C runtime's naive
   kernel has to support arbitrary `groups`, not just `groups=1`.
7. **`dead_code_elimination`** — walks backward from the graph's output
   (`Graph.live_tensor_ids()`), drops any node/tensor that isn't reachable.

`run_all(g, cfg)` runs all seven in this exact order (order matters:
`fold_batchnorm` must run before `fuse_activation`, since it needs to see
un-fused conv nodes to fold into), then calls `recompute_shapes` and
`g.validate()` again as a final consistency check, and appends a
`total: N nodes -> M nodes` line to the pass log.
`optimization_report(g)` renders that log plus a final op-count summary —
this is what `compile.py` prints after compiling.

#### `python/tinyvision/memplan.py` — static memory planning

Milestone 1's engine calls `malloc`/`free` once per layer — correct, but
scattered across the heap, with nothing guaranteed to stay resident in
cache between layers. This module instead computes every activation
tensor's *lifetime* (the range of node indices between when it's produced
and when it's last consumed) and packs all of them into one arena, reusing
space between tensors whose lifetimes don't overlap — the runtime then does
exactly one allocation for the whole model and never allocates again.

- **`compute_lifetimes(g)`** — for every non-constant tensor, finds the
  first node that writes it and the last node that reads it. The graph
  input/output are given sentinel lifetimes (`-1`/`n_nodes`) so they can
  never be recycled mid-graph.
- **`peak_live_bytes(intervals)`** — a sweep-line computation of the
  theoretical minimum arena size (the most bytes simultaneously live at any
  point) — printed alongside the actual arena size so you can see how close
  the packer gets to optimal.
- **`plan_arena(g)`** — the packer itself: sort tensors largest-first, and
  for each one scan already-placed tensors it conflicts with (overlapping
  lifetime) in offset order, placing it in the first gap that fits or after
  the last conflict. This is the standard "dynamic storage allocation"
  greedy heuristic (the problem is NP-hard in general) — the same one
  TFLite's arena planner and most production runtimes use, and it
  typically lands within a few percent of the theoretical minimum on
  ordinary CNN graphs.
- **`plan_scratch(g)`** — sizes one shared scratch buffer for the largest
  `im2col` patch matrix in the model (only `ALGO_IM2COL_GEMM` nodes need
  it), so it's allocated once and reused — and stays hot in cache — across
  every im2col layer instead of being a fresh cold buffer each time.
- **`run(g)`** — applies the plan, writes `g.arena_bytes`/`g.scratch_bytes`,
  and logs how much smaller the packed arena is than the naive
  sum-of-all-tensors total, plus how far it landed from the theoretical
  minimum.
- **`report(g)`** — a human-readable per-tensor table (shape, bytes,
  offset, live range) — printed by `compile.py`.

#### `python/tinyvision/serialize.py` — the `.tvm` on-disk format

Writes and reads the single binary file that holds everything the C
runtime needs — shapes, the node list, arena layout, and weights — with no
JSON/protobuf/flatbuffer dependency. See [`.tvm` binary format](#tvm-binary-format)
below for the exact byte layout.

- **`save(g, path)`** — concatenates every constant tensor's bytes into one
  64-byte-aligned blob (sorted by id, for reproducible/diffable output);
  compacts tensor ids to a dense `0..N-1` range if DCE left holes (so the C
  runtime can index the tensor table directly instead of hashing); packs
  the header, tensor table, and node table with Python's `struct` module;
  pads to the weight blob's aligned offset; writes the whole thing.
- **`dump_text(g, path)`** — a human-readable sidecar (`.tvm.txt`), not read
  by the runtime, purely so "why is my model wrong" starts with reading a
  text file instead of writing a hex-dump script.
- **`load(path)`** — reads a `.tvm` file back into a `Graph` (used by tests/
  tooling, not by `compile.py`'s own pipeline).

#### `python/tinyvision/reference.py` — the NumPy oracle

A from-scratch-in-NumPy implementation of every op the IR defines, written
for clarity over speed (except convolution, which uses `im2col` — a Python
6-deep loop would be unusably slow even at this scale). Three jobs, per its
own docstring: (1) `fold_constants` needs something to actually evaluate
nodes with at compile time; (2) it's a torch-free correctness oracle for
environments with no GPU/torch stack; (3) each op's ~10-line implementation
is a more readable spec of that op's exact semantics than prose would be.
`eval_node(g, n, ins)` dispatches by op code; `run_graph(g, x)` executes an
entire graph node-by-node, checking every node's actual output shape
against the graph's declared shape as it goes (same "fail loud" instinct
as `Graph.validate()`).

#### `export/model_def_v2.py` — the milestone-2 demo model

Described above under [Milestone-2 pipeline](#milestone-2-pipeline) — see
that section for what each layer is there to exercise.

#### `python/compile.py` — the CLI

Wires the whole compiler together for one of the two demo models:
`tracer.trace` → `passes.run_all` → `memplan.run` → `serialize.save` (plus
`dump_text`). Also runs the *actual* PyTorch model on a random input and
writes `<out>.input.bin`/`<out>.expected.bin`, so the C side has something
exact to be checked against. Prints the graph summary before optimization,
the optimization report, and the memory-plan report. `--ablate` swaps in
`OptConfig.none()`.

#### `python/verify_v2.py`

The milestone-2 counterpart to `export/verify.py`: reads
`<prefix>.expected.bin` and `<prefix>.actual.bin`, diffs them, and
prints `PASS`/`FAIL` on the same `1e-4` threshold.

#### `tests/test_reference_vs_torch.py`

Traces both demo models, runs the *default* optimized pass pipeline through
the NumPy reference executor, and asserts the result matches real PyTorch
within `1e-4`. A third test (`test_tinycnn_v2_ablated`) runs the exact same
model through `OptConfig.none()` instead — same architecture, every pass
disabled — and asserts it *still* matches PyTorch, which is the concrete
proof that every optimization pass in `passes.py` changes performance and
never changes the answer.

#### `engine/include/graph.h` — the C side of the `.tvm` format

Defines `tv_op_t`/`tv_act_t`/`tv_algo_t`/`tv_kind_t` enums whose integer
values are copy-pasted 1:1 from `ir.py`'s `OP_*`/`ACT_*`/`ALGO_*`/`KIND_*`
constants (a comment on both sides says "append-only, never renumber" for
exactly this reason). Declares `tv_header_t`, `tv_tensor_t`, `tv_node_t` —
`#pragma pack(1)` structs whose field order and width match
`serialize.py`'s `struct.pack` format strings exactly, with
`_Static_assert`s pinning their sizes to 64/48/128 bytes so a future edit
that breaks the match fails at compile time instead of at runtime with a
garbled model. `tv_model_t` is the loaded-model handle: the three tables
plus three owned buffers (weight blob, activation arena, im2col scratch).
Declares `tv_load`/`tv_free`/`tv_run`/`tv_input_nbytes`/`tv_output_nbytes`.

#### `engine/src/graph_runtime.c` — the loader + interpreter

- **`tv_load(path)`** — reads the whole file into memory once, validates
  the magic number and version, copies out the header/tensor
  table/node table, copies the weight blob, `calloc`s the activation arena
  and (if needed) the im2col scratch buffer. All in one pass, no
  re-parsing.
- **`tv_data(m, t)`** — the one indirection every kernel goes through:
  returns a pointer into the weight blob for constant tensors, or into the
  arena for activation tensors, using each tensor's stored `offset`.
  Because `serialize.py` compacts tensor ids to a dense `0..N-1` range,
  `m->tensors[tid]` is a direct array index, never a hash lookup.
- **Convolution — four kernels, one dispatcher (`run_conv`)**, selected
  purely by `node->attr_i[TV_ATTR_ALGO]` (a value the Python compiler
  already decided — the runtime makes zero convolution-algorithm decisions
  of its own):
  - `conv_naive_grouped` — the general case, arbitrary `groups`. Six nested
    loops, same shape as milestone 1's `op_conv2d` but generalized so each
    output channel only reads its own group's input channels. This is what
    `ALGO_NAIVE` and (via `OptConfig.none()`) every conv falls back to when
    optimization is off.
  - `conv_depthwise` — `groups == in_ch == out_ch`: each output channel
    reads exactly one input channel, no cross-channel summation at all
    (the inner "sum over input channels in the group" loop simply doesn't
    exist).
  - `conv_direct_1x1` — `k=1, stride=1, pad=0, groups=1`: a 1×1 convolution
    has no spatial neighborhood, so it degenerates to a per-pixel matmul
    over channels — `im2col` would just copy the input for no benefit, so
    this kernel skips straight to the dot products.
  - `conv_im2col_gemm` — the general `groups=1` case: unrolls input patches
    into the shared scratch buffer (row order `ic,ky,kx`, matching both the
    weight tensor's own flat layout and `reference.py`'s `im2col`
    function), then runs a plain triple-loop matmul against it. The matmul
    itself is intentionally unblocked/non-SIMD — same "correctness first"
    stance as milestone 1's ops — the file's comment explicitly flags
    blocking/SIMD as future work.
  - Every one of the four applies the node's fused activation
    (`apply_act`, a small `switch` on `TV_ACT_*`) inline on the
    accumulator before writing it out — the actual mechanism behind
    `fuse_activation`'s "zero extra memory traffic" claim.
- **`run_linear`** — dot product per output feature, same shape as
  milestone 1's `op_linear`, plus fused activation.
- **`run_elementwise_act`** — shared implementation for standalone
  `RELU`/`RELU6`/`LEAKYRELU`/`SIGMOID` nodes (reached only when
  `fuse_activation` didn't have anywhere to fuse them, e.g. the very first
  op in a graph, or under `--ablate`).
- **`run_maxpool`/`run_avgpool`/`run_globalavgpool`** — direct ports of
  `reference.py`'s versions; avgpool divides by the *full* `kh*kw` even
  near a padded edge (`count_include_pad=True`, PyTorch's default).
- **`run_batchnorm`** — `y = x*scale + shift` per channel. Only reached if
  `fold_batchnorm` didn't fold a particular BN away (e.g. nothing
  convolutional precedes it) — the runtime still has to be able to execute
  it standalone, so it does.
- **`run_add`** — elementwise sum of two same-shape activations (residual
  connections), with fused activation support.
- **`run_softmax`** — max-subtracted softmax over the whole tensor, same
  algorithm as milestone 1's `op_softmax_inplace`.
- **`run_flatten`** — a `memcpy` (input and output are still separate arena
  slots even though the reshape is logically free) — only reached when
  `remove_flatten` is disabled, since it eliminates these nodes by default.
- **`run_pad`/`run_concat`** — zero-padding and channel-dim concatenation;
  implemented for completeness even though neither demo model currently
  emits them.
- **`tv_run(m, input, out)`** — copies the caller's input bytes into the
  input tensor's arena slot, executes every node in file order via one
  `switch` on `op`, then copies the output tensor's arena bytes back out.
  No allocation anywhere in this function.

#### `engine/src/main_tvm.c`

CLI entry point for `tvm_run`: `tvm_run <model.tvm> <input.bin>
<output.bin>`. Loads the model, reads the input file (sized from the
model's own declared input shape — unlike milestone 1's `main.c`, nothing
about the input shape is hardcoded here), runs it, writes the output.

### `.tvm` binary format

One file holds everything: shapes, the node list, the arena layout, and
weights. All little-endian, every struct packed with no padding, so the C
loader is a handful of `memcpy`s with no alignment/packing-pragma
gymnastics needed elsewhere in the codebase.

```
offset 0            header          64 bytes
offset 64            tensor table    48 bytes × n_tensors
...                  node table      128 bytes × n_nodes
...                  padding to a 64-byte boundary
weight_offset        weight blob     every constant, 64-byte aligned
```

**Header (64 bytes)**

| field | type | meaning |
|---|---|---|
| `magic` | u32 | `0x314D5654` ("TVM1") |
| `version` | u32 | `1` — loader refuses anything else |
| `n_tensors` | u32 | tensor table length |
| `n_nodes` | u32 | node table length |
| `input_id` / `output_id` | u32 | which tensor is the graph's input/output |
| `arena_bytes` | u64 | activation arena size (from `memplan.py`) |
| `scratch_bytes` | u64 | im2col scratch buffer size |
| `weight_offset` | u64 | byte offset of the weight blob |
| `weight_bytes` | u64 | weight blob length |
| `reserved0/1` | u32×2 | unused |

**Tensor entry (48 bytes, × n_tensors)**

| field | type | meaning |
|---|---|---|
| `id` | u32 | dense `0..n_tensors-1` |
| `kind` | u32 | `0`=activation, `1`=constant |
| `shape` | i32×4 | `(n, c, h, w)` |
| `offset` | u64 | arena offset (activation) or blob offset (constant) |
| `nbytes` | u64 | `n*c*h*w*4` |
| `reserved0/1` | u32×2 | unused |

**Node entry (128 bytes, × n_nodes)**

| field | type | meaning |
|---|---|---|
| `op` | u32 | one of `TV_OP_*` |
| `n_inputs` | u32 | ≤ 4 |
| `inputs` | i32×4 | tensor ids, unused slots = -1 |
| `output` | i32 | tensor id |
| `attr_i` | i32×12 | see the fixed-slot layout below |
| `attr_f` | f32×4 | `attr_f[0]` = LeakyReLU slope, rest unused |
| `name` | char×32 | UTF-8, null-padded |
| `reserved0` | u32 | unused |

`attr_i` slot meanings (identical on both the Python and C sides —
`ir.Node`'s properties and `graph.h`'s `TV_ATTR_*` enum index the same
positions):

`[0] in_ch  [1] out_ch  [2] kh  [3] kw  [4] stride_h  [5] stride_w
 [6] pad_h  [7] pad_w   [8] groups  [9] act  [10] algo  [11] has_bias`

---

## Repo layout

```
export/
  model_def.py         milestone-1 reference PyTorch nn.Module (TinyCNN)
  model_def_v2.py       milestone-2 demo nn.Module (TinyCNNv2 — BN, depthwise, residual)
  export_model.py       milestone-1: exports model.arch + weights.bin + input/output pair
  verify.py              milestone-1: numeric diff between engine_bin output and PyTorch
engine/
  include/
    tensor.h, ops.h, model.h    milestone-1 (naive engine)
    graph.h                      milestone-2 (.tvm format + graph runtime)
  src/
    tensor.c, ops_conv2d.c, ops_relu.c,
    ops_maxpool.c, ops_linear.c,
    ops_softmax.c, model.c, main.c    milestone-1  (binary: engine_bin)
    graph_runtime.c, main_tvm.c        milestone-2  (binary: tvm_run)
python/
  tinyvision/
    __init__.py
    ir.py           graph IR (Graph, Node, Tensor, op codes, shape inference)
    tracer.py       torch.fx trace -> Graph IR
    passes.py       the optimizer (7 passes + OptConfig)
    memplan.py      static arena allocator
    serialize.py    the .tvm on-disk format (writer + reader)
    reference.py    NumPy oracle (constant folding + torch-free tests)
  compile.py         CLI: model name -> .tvm + input/expected .bin
  verify_v2.py        milestone-2: numeric diff between tvm_run output and PyTorch
tests/
  test_reference_vs_torch.py    cross-checks reference.py against PyTorch
Makefile
```

---

## Build & run

Requires a C compiler + `make`, and Python with `torch`+`numpy` for the
Python-side scripts.

**Windows note:** if you're on native Windows PowerShell (not WSL) without
a compiler, the fastest path is `conda install -c conda-forge m2w64-toolchain
make -y`, then use `python` (not `python3`) and `.\engine_bin` /
`.\tvm_run` (not `./engine_bin`) below.

### Milestone 1

```
make
./engine_bin export/model.arch export/weights.bin export/input.bin output_actual.bin
python3 export/verify.py
```

### Milestone 2

```
make                                                       # builds engine_bin AND tvm_run
cd python
python3 compile.py tinycnn_v2 --out ../build/tinycnn_v2     # trace -> optimize -> plan -> serialize
cd ..
./tvm_run build/tinycnn_v2.tvm build/tinycnn_v2.input.bin build/tinycnn_v2.actual.bin
python3 python/verify_v2.py build/tinycnn_v2
```

`compile.py --ablate` runs the same trace through `OptConfig.none()` (every
pass off, every conv forced to the naive algorithm) — useful for confirming
the passes are perf-only and never change the answer, and as the "before
optimization" number in an ablation benchmark.

```
python3 -m pytest tests/ -q          # or: python3 tests/test_reference_vs_torch.py
```
