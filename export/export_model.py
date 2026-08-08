import struct
import torch
from model_def import TinyCNN

torch.manual_seed(0)

model = TinyCNN()
model.eval()

# --- architecture file ---
with open("export/model.arch", "w") as f:
    f.write("\n".join(model.arch_lines()) + "\n")

# --- weights.bin: every tensor back-to-back, float32, row-major ---
with open("export/weights.bin", "wb") as f:
    for t in model.weight_tensors():
        f.write(t.detach().numpy().astype("float32").tobytes())

# --- a random test input + PyTorch's own output, for the C engine to match ---
x = torch.randn(1, 1, 28, 28)
with torch.no_grad():
    y = model(x)

with open("export/input.bin", "wb") as f:
    f.write(x.numpy().astype("float32").tobytes())

with open("export/output_expected.bin", "wb") as f:
    f.write(y.numpy().astype("float32").tobytes())

print("Exported model.arch, weights.bin, input.bin, output_expected.bin")
print("Expected output:", y.detach().numpy())
