"""
Static memory planning.

The naive engine called malloc()/free() once per layer. That is wrong twice
over: allocation is not free, and more importantly the buffers end up scattered
across the heap so nothing stays resident in L2 between layers.

Instead, the compiler computes every activation's lifetime here and packs them
all into one contiguous arena, reusing space between tensors whose lifetimes do
not overlap. The runtime then does exactly one allocation for the entire model
and never allocates again -- which is also what makes the engine usable
somewhere with no dynamic allocation at all.

The packing problem is the "dynamic storage allocation" problem and is
NP-hard, so we use the standard greedy heuristic (largest tensor first, lowest
non-conflicting offset), which is what TFLite's arena planner and most
production runtimes do. It gets within a few percent of the theoretical lower
bound -- the peak concurrent live bytes -- on typical CNN graphs, and the
export report prints both numbers so you can see the gap.
"""

from __future__ import annotations

from dataclasses import dataclass

from .ir import (
    OP_CONV2D,
    OP_DEPTHWISE,
    Graph,
)

ALIGN = 64  # one cache line; also enough for AVX-512 aligned loads


def _align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) // a * a


@dataclass
class Interval:
    tid: int
    start: int  # index of the node that writes it
    end: int    # index of the last node that reads it
    size: int   # aligned bytes
    offset: int = -1

    def overlaps(self, other: "Interval") -> bool:
        return not (self.end < other.start or other.end < self.start)


def compute_lifetimes(g: Graph) -> list[Interval]:
    """Liveness for every activation tensor, in node-index time."""
    n_nodes = len(g.nodes)
    first: dict[int, int] = {}
    last: dict[int, int] = {}

    # The graph input exists before node 0 and the output must survive past the
    # final node, otherwise the planner would happily recycle both.
    first[g.input_id] = -1
    last[g.input_id] = -1
    first[g.output_id] = n_nodes
    last[g.output_id] = n_nodes

    for i, node in enumerate(g.nodes):
        out = node.output
        if not g.t(out).is_const:
            first[out] = min(first.get(out, i), i)
            last[out] = max(last.get(out, i), i)
        for tid in node.inputs:
            if g.t(tid).is_const:
                continue
            first.setdefault(tid, i)
            last[tid] = max(last.get(tid, i), i)

    intervals: list[Interval] = []
    for tid, t in g.tensors.items():
        if t.is_const:
            continue
        if tid not in first:
            continue  # unreachable; DCE should already have removed it
        intervals.append(
            Interval(tid=tid, start=first[tid], end=last[tid], size=_align_up(t.nbytes))
        )
    return intervals


def peak_live_bytes(intervals: list[Interval]) -> int:
    """Lower bound on arena size: the most bytes simultaneously live."""
    if not intervals:
        return 0
    events: list[tuple[int, int]] = []
    for iv in intervals:
        events.append((iv.start, iv.size))
        events.append((iv.end + 1, -iv.size))
    events.sort()
    cur = peak = 0
    for _, delta in events:
        cur += delta
        peak = max(peak, cur)
    return peak


def plan_arena(g: Graph) -> tuple[int, dict[int, int]]:
    """Assign an arena offset to every activation. Returns (arena_bytes, offsets)."""
    intervals = compute_lifetimes(g)
    # Largest first: big tensors are the hard ones to place, and placing them
    # while the arena is still empty is what makes the greedy work.
    order = sorted(intervals, key=lambda iv: (-iv.size, iv.start))
    placed: list[Interval] = []

    for iv in order:
        conflicts = sorted(
            (p for p in placed if p.overlaps(iv)), key=lambda p: p.offset
        )
        offset = 0
        for c in conflicts:
            if offset + iv.size <= c.offset:
                break  # found a gap big enough before this neighbour
            offset = max(offset, c.offset + c.size)
        iv.offset = offset
        placed.append(iv)

    arena = max((iv.offset + iv.size for iv in placed), default=0)
    return arena, {iv.tid: iv.offset for iv in placed}


def plan_scratch(g: Graph) -> int:
    """Bytes needed for the largest im2col patch matrix in the model.

    Only im2col convolutions need scratch. Sizing it once for the worst layer
    and reusing it everywhere means the buffer is hot in cache across layers
    instead of being a fresh cold allocation each time.
    """
    from .ir import ALGO_IM2COL_GEMM

    worst = 0
    for n in g.nodes:
        if n.op not in (OP_CONV2D, OP_DEPTHWISE):
            continue
        if n.algo != ALGO_IM2COL_GEMM:
            continue
        _, _, oh, ow = g.t(n.output).shape
        rows = (n.in_ch // max(n.groups, 1)) * n.kh * n.kw
        worst = max(worst, rows * oh * ow * 4)
    return _align_up(worst)


def run(g: Graph) -> None:
    """Apply the memory plan to the graph, and log what it saved."""
    intervals = compute_lifetimes(g)
    naive_total = sum(iv.size for iv in intervals)
    lower_bound = peak_live_bytes(intervals)

    arena, offsets = plan_arena(g)
    for tid, off in offsets.items():
        g.t(tid).offset = off

    g.arena_bytes = arena
    g.scratch_bytes = plan_scratch(g)

    saved = (1.0 - arena / naive_total) * 100 if naive_total else 0.0
    over = (arena / lower_bound - 1.0) * 100 if lower_bound else 0.0
    g.log(
        f"memory_plan: arena {arena / 1024:.1f} KiB for {len(intervals)} activations "
        f"(unpooled would be {naive_total / 1024:.1f} KiB, -{saved:.0f}%; "
        f"theoretical min {lower_bound / 1024:.1f} KiB, +{over:.1f}%)"
    )
    if g.scratch_bytes:
        g.log(f"memory_plan: im2col scratch {g.scratch_bytes / 1024:.1f} KiB")


def report(g: Graph) -> str:
    intervals = sorted(compute_lifetimes(g), key=lambda iv: iv.start)
    lines = ["Memory plan", "-" * 72]
    lines.append(f"{'tensor':<10}{'shape':<20}{'bytes':>10}{'offset':>10}{'live':>14}")
    for iv in intervals:
        t = g.t(iv.tid)
        lines.append(
            f"T{iv.tid:<9}{str(t.shape):<20}{t.nbytes:>10}{t.offset:>10}"
            f"{f'[{iv.start},{iv.end}]':>14}"
        )
    lines.append("-" * 72)
    lines.append(f"arena   : {g.arena_bytes:>10} bytes")
    lines.append(f"scratch : {g.scratch_bytes:>10} bytes")
    lines.append(f"weights : {g.total_params() * 4:>10} bytes")
    return "\n".join(lines)
