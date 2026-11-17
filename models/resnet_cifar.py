"""ResNet for 32x32 CIFAR images.

Standard BasicBlock ResNet, but with a 3x3 stride-1 stem and no max-pool
(the ImageNet 7x7/stride-2 stem + max-pool shrinks 32x32 inputs too fast).
"""

from typing import Sequence

import torch
from torch import nn

from models.common import CIFAR100_MEAN, CIFAR100_STD, Normalize

# Blocks per stage for each supported depth (BasicBlock only).
DEPTH_TO_BLOCKS = {
    10: (1, 1, 1, 1),
    18: (2, 2, 2, 2),
    34: (3, 4, 6, 3),
}


class BasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class ResNetCIFAR(nn.Module):
    """ResNet-{10,18,34} for CIFAR. Input: (B, 3, 32, 32) images in [0, 1].

    width: multiplies the stage channels (64, 128, 256, 512); used for the
    cheaper trend-line models (e.g. width=0.5).
    """

    def __init__(
        self,
        num_classes: int = 100,
        width: float = 1.0,
        depth: int = 18,
        blocks: Sequence[int] = None,
    ):
        super().__init__()
        if blocks is None:
            if depth not in DEPTH_TO_BLOCKS:
                raise ValueError(f"depth must be one of {sorted(DEPTH_TO_BLOCKS)}, got {depth}")
            blocks = DEPTH_TO_BLOCKS[depth]
        chans = [max(8, int(round(c * width))) for c in (64, 128, 256, 512)]

        self.normalize = Normalize(CIFAR100_MEAN, CIFAR100_STD)
        self.stem = nn.Sequential(
            nn.Conv2d(3, chans[0], 3, 1, 1, bias=False),
            nn.BatchNorm2d(chans[0]),
            nn.ReLU(inplace=True),
        )
        layers, in_ch = [], chans[0]
        for i, (out_ch, n) in enumerate(zip(chans, blocks)):
            stride = 1 if i == 0 else 2
            for j in range(n):
                layers.append(BasicBlock(in_ch, out_ch, stride if j == 0 else 1))
                in_ch = out_ch
        self.layers = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(in_ch, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Small head init: near-uniform initial predictions (initial CE ~ ln(100)).
        nn.init.trunc_normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layers(self.stem(self.normalize(x)))
        return self.head(torch.flatten(self.pool(x), 1))
