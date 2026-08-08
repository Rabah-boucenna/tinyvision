import struct
import sys

def read_f32(path):
    with open(path, "rb") as f:
        data = f.read()
    n = len(data) // 4
    return list(struct.unpack(f"<{n}f", data))

expected = read_f32("export/output_expected.bin")
actual = read_f32(sys.argv[1] if len(sys.argv) > 1 else "output_actual.bin")

if len(expected) != len(actual):
    print(f"SHAPE MISMATCH: expected {len(expected)} values, got {len(actual)}")
    sys.exit(1)

diffs = [abs(a - b) for a, b in zip(expected, actual)]
max_diff = max(diffs)

print("expected:", [round(v, 6) for v in expected])
print("actual:  ", [round(v, 6) for v in actual])
print(f"max abs diff: {max_diff:.8f}")

if max_diff < 1e-4:
    print("PASS - engine output matches PyTorch")
else:
    print("FAIL - divergence too large")
    sys.exit(1)
