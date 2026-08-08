"""
Reference model. Kept intentionally small: 2 conv blocks + 2 linear layers,
using only the ops TinyVision v1 supports (Conv2D, ReLU, MaxPool, Linear,
Softmax). No BatchNorm yet -- that's the next op to add on both sides.

Input: 1x28x28 (MNIST-shaped, but weights are random for now -- milestone 1
only checks that the engine reproduces PyTorch's math, not that it's a
trained/useful classifier).
"""
import torch
import torch.nn as nn


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(16 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = self.pool(x)                # 28x28 -> 14x14
        x = torch.relu(self.conv2(x))
        x = self.pool(x)                # 14x14 -> 7x7
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        x = torch.softmax(x, dim=1)
        return x

    def arch_lines(self):
        """Textual architecture description consumed by the C engine."""
        return [
            "INPUT 1 28 28",
            "CONV2D in=1 out=8 k=3 stride=1 pad=1",
            "RELU",
            "MAXPOOL k=2 stride=2",
            "CONV2D in=8 out=16 k=3 stride=1 pad=1",
            "RELU",
            "MAXPOOL k=2 stride=2",
            "FLATTEN",
            "LINEAR in=784 out=64",
            "RELU",
            "LINEAR in=64 out=10",
            "SOFTMAX",
        ]

    def weight_tensors(self):
        """Learnable tensors in the exact order the C engine expects them."""
        return [
            self.conv1.weight, self.conv1.bias,
            self.conv2.weight, self.conv2.bias,
            self.fc1.weight, self.fc1.bias,
            self.fc2.weight, self.fc2.bias,
        ]
