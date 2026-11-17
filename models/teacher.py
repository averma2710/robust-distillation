"""Frozen DINOv2 ViT-B/14 teacher with a trainable linear head.

Takes the same (B, 3, 32, 32) [0, 1] batch as the students, resizes to 224x224
on the device, applies ImageNet normalization, takes the 768-d CLS embedding
from the frozen backbone and applies a trainable nn.Linear(768, 100).
"""

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from models.common import IMAGENET_MEAN, IMAGENET_STD, Normalize

DINOV2_REPO = "facebookresearch/dinov2"
DINOV2_MODEL = "dinov2_vitb14"
EMBED_DIM = 768


def load_dinov2(name: str = DINOV2_MODEL) -> nn.Module:
    return torch.hub.load(DINOV2_REPO, name)


class FakeBackbone(nn.Module):
    """Tiny offline stand-in for DINOv2, ONLY for smoke tests (--fake-teacher).
    Maps (B, 3, 224, 224) -> (B, 768) with a fixed random projection of 8x8 pooled pixels."""

    def __init__(self, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(8)
        self.proj = nn.Linear(3 * 8 * 8, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.pool(x).flatten(1))


class DINOv2Teacher(nn.Module):
    """backbone: any module mapping (B, 3, H, W) normalized images to (B, embed_dim)
    CLS features. Defaults to DINOv2 ViT-B/14 from torch.hub; tests pass a small
    stand-in so they run offline.
    """

    def __init__(
        self,
        num_classes: int = 100,
        backbone: Optional[nn.Module] = None,
        embed_dim: int = EMBED_DIM,
        resize: int = 224,
    ):
        super().__init__()
        self.backbone = backbone if backbone is not None else load_dinov2()
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.resize = resize
        self.normalize = Normalize(IMAGENET_MEAN, IMAGENET_STD)
        self.head = nn.Linear(embed_dim, num_classes)

    def train(self, mode: bool = True) -> "DINOv2Teacher":
        # Only the head ever trains; the backbone stays in eval mode.
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def features(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 3, 32, 32) [0, 1] images -> (B, 768) frozen CLS embeddings."""
        x = F.interpolate(x, size=(self.resize, self.resize), mode="bicubic", align_corners=False)
        x = self.normalize(x.clamp_(0.0, 1.0))  # bicubic overshoots slightly; PIL would clip
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).float())

    def head_state_dict(self) -> dict:
        """The only trained weights (77k params); the backbone is reloaded from hub."""
        return self.head.state_dict()
