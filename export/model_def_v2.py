"""
Milestone-2 demo model.

model_def.py (TinyCNN) is deliberately minimal -- it only uses the ops the
milestone-1 naive engine understands. This model exists to give the
milestone-2 compiler (python/tinyvision/passes.py) something to actually
optimize:

  * BatchNorm after every conv          -> exercises fold_batchnorm
  * ReLU after (most) BatchNorms        -> exercises fuse_activation
  * a depthwise conv                    -> exercises select_algorithms' depthwise path
  * a 1x1 pointwise conv                -> exercises select_algorithms' direct-1x1 path
  * a plain 3x3 conv                    -> exercises select_algorithms' im2col+gemm path
  * a residual add                      -> exercises OP_ADD / the arena planner's
                                            handling of a tensor with two live uses
  * global average pool + flatten       -> exercises remove_flatten (the flatten
                                            here is a no-op reshape and should be
                                            eliminated)

Like model_def.py, weights are random -- this checks the engine reproduces
PyTorch's math, not that it's a trained/useful classifier.
"""
import torch
import torch.nn as nn


class TinyCNNv2(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(8)
        self.relu1 = nn.ReLU()

        # depthwise + pointwise ("MobileNet block"), with a residual add
        # around the pointwise half.
        self.dw = nn.Conv2d(8, 8, kernel_size=3, stride=1, padding=1, groups=8)
        self.bn_dw = nn.BatchNorm2d(8)
        self.relu_dw = nn.ReLU()
        self.pw = nn.Conv2d(8, 8, kernel_size=1, stride=1, padding=0)
        self.bn_pw = nn.BatchNorm2d(8)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(8, 10)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = self.relu1(self.bn1(self.stem(x)))    # Conv+BN+ReLU -> fuses to one node
        identity = x
        y = self.relu_dw(self.bn_dw(self.dw(x)))   # depthwise conv, BN+ReLU fused
        y = self.bn_pw(self.pw(y))                 # pointwise (1x1) conv, BN folded, no act
        x = y + identity                            # residual add
        x = self.pool(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        x = self.softmax(x)
        return x
