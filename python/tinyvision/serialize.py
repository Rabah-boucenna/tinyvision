"""
The .tvm on-disk model format.

One file holds everything the runtime needs: shapes, node list, arena layout
and weights. The C loader is ~60 lines of fread with no JSON, protobuf or
flatbuffer dependency, which was the whole point -- the runtime should be
something you can read in an afternoon and drop onto a microcontroller.

Layout
------
    offset 0      header            64 bytes
    offset 64     tensor table      48 bytes x n_tensors
    ...           node table       128 bytes x n_nodes
    ...           padding to 64-byte boundary
    weight_offset weight blob       every constant, 64-byte aligned

All little-endian. Every struct size is a multiple of 8 and every field sits
at its natural alignment, so the C side can fread() straight into the structs
without packing pragmas or byte shuffling.

Versioning: MAGIC identifies the format, VERSION gates compatibility. The
loader refuses anything it does not recognise instead of reading garbage --
a mismatched model file should be an error message, not a segfault.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from .ir import ALGO_NAMES, ACT_NAMES, KIND_CONSTANT, OP_NAMES, Graph

MAGIC = 0x314D5654  # 'TVM1' little-endian
VERSION = 1

HEADER_SIZE = 64
TENSOR_SIZE = 48
NODE_SIZE = 128
BLOB_ALIGN = 64

HEADER_FMT = "<6I4Q2I"       # 6*4 + 4*8 + 2*4 = 64
TENSOR_FMT = "<2I4i2Q2I"     # 8 + 16 + 16 + 8   = 48
NODE_FMT = "<2I4ii12i4f32s I"  # see below

# struct.calcsize on the node format with a trailing pad field:
#   2I(8) 4i(16) i(4) 12i(48) 4f(16) 32s(32) I(4) = 128
NODE_FMT = "<2I4i i 12i 4f 32s I".replace(" ", "")

assert struct.calcsize(HEADER_FMT) == HEADER_SIZE, struct.calcsize(HEADER_FMT)
assert struct.calcsize(TENSOR_FMT) == TENSOR_SIZE, struct.calcsize(TENSOR_FMT)
assert struct.calcsize(NODE_FMT) == NODE_SIZE, struct.calcsize(NODE_FMT)


def _align(x: int, a: int = BLOB_ALIGN) -> int:
    return (x + a - 1) // a * a


def save(g: Graph, path: str | Path) -> Path:
    """Write the graph to `path`. Assumes passes + memory planning have run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    consts = [t for t in g.tensors.values() if t.is_const]
    # Deterministic ordering makes exported files byte-reproducible, which
    # matters if you ever want to diff two exports or cache them.
    consts.sort(key=lambda t: t.id)

    blob = bytearray()
    for t in consts:
        while len(blob) % BLOB_ALIGN:
            blob.append(0)
        t.offset = len(blob)
        arr = np.ascontiguousarray(t.data, dtype="<f4").reshape(-1)
        if arr.size != t.numel:
            raise ValueError(
                f"constant {t.name}: {arr.size} values but shape {t.shape} needs {t.numel}"
            )
        blob += arr.tobytes()
    while len(blob) % BLOB_ALIGN:
        blob.append(0)

    tensors = sorted(g.tensors.values(), key=lambda t: t.id)
    # Tensor ids must be a dense 0..N-1 range so the runtime can index a flat
    # array instead of hashing. Compact them here if passes left holes.
    remap = {t.id: i for i, t in enumerate(tensors)}
    if any(t.id != remap[t.id] for t in tensors):
        for t in tensors:
            t.id = remap[t.id]
        for n in g.nodes:
            n.inputs = [remap[i] for i in n.inputs]
            n.output = remap[n.output]
        g.input_id = remap[g.input_id]
        g.output_id = remap[g.output_id]
        g.tensors = {t.id: t for t in tensors}
        tensors = sorted(g.tensors.values(), key=lambda t: t.id)

    table_bytes = HEADER_SIZE + TENSOR_SIZE * len(tensors) + NODE_SIZE * len(g.nodes)
    weight_offset = _align(table_bytes)

    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        VERSION,
        len(tensors),
        len(g.nodes),
        g.input_id,
        g.output_id,
        int(g.arena_bytes),
        int(g.scratch_bytes),
        weight_offset,
        len(blob),
        0,
        0,
    )

    tensor_table = b"".join(
        struct.pack(
            TENSOR_FMT,
            t.id,
            t.kind,
            t.shape[0], t.shape[1], t.shape[2], t.shape[3],
            max(int(t.offset), 0),
            t.nbytes,
            0, 0,
        )
        for t in tensors
    )

    node_table = b""
    for n in g.nodes:
        ins = list(n.inputs) + [-1] * (4 - len(n.inputs))
        node_table += struct.pack(
            NODE_FMT,
            n.op,
            len(n.inputs),
            ins[0], ins[1], ins[2], ins[3],
            n.output,
            *[int(v) for v in n.attr_i],
            *[float(v) for v in n.attr_f],
            n.name.encode("utf-8")[:31],
            0,
        )

    body = header + tensor_table + node_table
    body += b"\x00" * (weight_offset - len(body))
    body += bytes(blob)

    path.write_bytes(body)
    return path


def dump_text(g: Graph, path: str | Path) -> Path:
    """Human-readable sidecar. Not read by the runtime -- purely for debugging.

    Having this means "why is my model wrong" starts with reading a file
    instead of writing a hex-dump script.
    """
    path = Path(path)
    lines: list[str] = []
    lines.append(f"# TinyVision model dump: {g.name}")
    lines.append(f"# format v{VERSION}")
    lines.append("")
    lines.append(f"input   T{g.input_id} {g.t(g.input_id).shape}")
    lines.append(f"output  T{g.output_id} {g.t(g.output_id).shape}")
    lines.append(f"arena   {g.arena_bytes} bytes")
    lines.append(f"scratch {g.scratch_bytes} bytes")
    lines.append(f"params  {g.total_params()}")
    lines.append(f"MACs    {g.total_macs()}")
    lines.append("")
    lines.append("# tensors")
    for t in sorted(g.tensors.values(), key=lambda t: t.id):
        kind = "const" if t.is_const else "act  "
        lines.append(f"T{t.id:<4} {kind} {str(t.shape):<20} off={t.offset:<10} {t.name}")
    lines.append("")
    lines.append("# nodes")
    for i, n in enumerate(g.nodes):
        extra = ""
        if n.op in (1, 2):  # conv, depthwise
            extra = (
                f" k={n.kh}x{n.kw} s={n.stride_h}x{n.stride_w} p={n.pad_h}x{n.pad_w}"
                f" g={n.groups} algo={ALGO_NAMES[n.algo]}{ACT_NAMES[n.act]}"
            )
        elif n.op == 3:
            extra = f" {n.in_ch}->{n.out_ch}{ACT_NAMES[n.act]}"
        lines.append(
            f"{i:<3} {OP_NAMES.get(n.op, n.op):<16} in={n.inputs} out=T{n.output}"
            f" shape={g.t(n.output).shape}{extra}"
        )
    path.write_text("\n".join(lines) + "\n")
    return path


# --------------------------------------------------------------------------
# reader -- used by tests and tooling to round-trip a file back into Python
# --------------------------------------------------------------------------
def load(path: str | Path) -> Graph:
    from .ir import Node, Tensor

    raw = Path(path).read_bytes()
    (magic, version, n_tensors, n_nodes, input_id, output_id,
     arena, scratch, weight_off, weight_bytes, _, _) = struct.unpack_from(HEADER_FMT, raw, 0)
    if magic != MAGIC:
        raise ValueError(f"not a TinyVision model (magic {magic:#x})")
    if version != VERSION:
        raise ValueError(f"model format v{version}, this build expects v{VERSION}")

    g = Graph(name=Path(path).stem)
    g.arena_bytes = arena
    g.scratch_bytes = scratch
    g.input_id = input_id
    g.output_id = output_id

    off = HEADER_SIZE
    for _ in range(n_tensors):
        tid, kind, d0, d1, d2, d3, toff, nbytes, _, _ = struct.unpack_from(TENSOR_FMT, raw, off)
        off += TENSOR_SIZE
        t = Tensor(id=tid, name=f"T{tid}", shape=(d0, d1, d2, d3), kind=kind, offset=toff)
        if kind == KIND_CONSTANT:
            t.data = np.frombuffer(
                raw, dtype="<f4", count=nbytes // 4, offset=weight_off + toff
            ).copy()
        g.tensors[tid] = t
    g._next_id = n_tensors

    for _ in range(n_nodes):
        vals = struct.unpack_from(NODE_FMT, raw, off)
        off += NODE_SIZE
        op, n_in = vals[0], vals[1]
        inputs = [v for v in vals[2:6][:n_in]]
        output = vals[6]
        attr_i = list(vals[7:19])
        attr_f = list(vals[19:23])
        name = vals[23].split(b"\x00")[0].decode("utf-8", "replace")
        g.nodes.append(Node(op=op, name=name, inputs=inputs, output=output,
                            attr_i=attr_i, attr_f=attr_f))
    return g
