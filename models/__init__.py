from typing import Optional

from torch import nn

from models.common import count_params
from models.resnet_cifar import ResNetCIFAR
from models.teacher import DINOv2Teacher
from models.vit_small import SmallViT

ARCHS = ("resnet18", "vit_small", "teacher")


def build_model(
    arch: str,
    num_classes: int = 100,
    width: float = 1.0,
    depth: Optional[int] = None,
    **kwargs,
) -> nn.Module:
    """All models take (B, 3, 32, 32) images in [0, 1] and return (B, num_classes) logits.

    depth=None uses the default (18 for the ResNet, 6 blocks for the ViT).
    """
    if arch == "resnet18":
        return ResNetCIFAR(num_classes, width=width, depth=depth or 18, **kwargs)
    if arch == "vit_small":
        return SmallViT(num_classes, width=width, depth=depth or 6, **kwargs)
    if arch == "teacher":
        return DINOv2Teacher(num_classes, **kwargs)
    raise ValueError(f"Unknown arch '{arch}'. Choose from {ARCHS}")


__all__ = ["ARCHS", "build_model", "count_params", "ResNetCIFAR", "SmallViT", "DINOv2Teacher"]
