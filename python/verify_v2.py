"""
Compares tvm_run's output for a compiled model against the *.expected.bin
that compile.py wrote (PyTorch's own forward pass). Mirrors export/verify.py,
but for the milestone-2 graph runtime.

Usage: python3 verify_v2.py ../build/tinycnn_v2
  (expects ../build/tinycnn_v2.expected.bin and ../build/tinycnn_v2.actual.bin)
"""
import struct
import sys


def read_f32(path):
    with open(path, "rb") as f:
        data = f.read()
    n = len(data) // 4
    return list(struct.unpack(f"<{n}f", data))


def main():
    if len(sys.argv) != 2:
        print("usage: verify_v2.py <prefix>")
        sys.exit(1)
    prefix = sys.argv[1]
    expected = read_f32(f"{prefix}.expected.bin")
    actual = read_f32(f"{prefix}.actual.bin")

    if len(expected) != len(actual):
        print(f"SHAPE MISMATCH: expected {len(expected)} values, got {len(actual)}")
        sys.exit(1)

    diffs = [abs(a - b) for a, b in zip(expected, actual)]
    max_diff = max(diffs)
    print("expected:", [round(v, 6) for v in expected])
    print("actual:  ", [round(v, 6) for v in actual])
    print(f"max abs diff: {max_diff:.8f}")

    if max_diff < 1e-4:
        print("PASS - graph runtime output matches PyTorch")
    else:
        print("FAIL - divergence too large")
        sys.exit(1)


if __name__ == "__main__":
    main()
