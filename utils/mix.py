"""Batch-level Mixup / CutMix (applied in the training loop, after per-image aug).

The mixed images are fed to BOTH the student and the teacher, and the mixed
soft labels are used for the CE term.
"""

import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn.functional as F


@dataclass
class MixConfig:
    mixup_alpha: float = 0.8   # 0 disables Mixup
    cutmix_alpha: float = 1.0  # 0 disables CutMix
    prob: float = 1.0          # probability of mixing a given batch
    switch_prob: float = 0.5   # P(CutMix) when both are enabled
    label_smoothing: float = 0.0

    @property
    def enabled(self) -> bool:
        return self.prob > 0 and (self.mixup_alpha > 0 or self.cutmix_alpha > 0)


def _sample_beta(alpha: float, device) -> float:
    g = torch.distributions.Beta(torch.tensor(alpha), torch.tensor(alpha))
    return float(g.sample())


def _rand_box(h: int, w: int, lam: float) -> Tuple[int, int, int, int]:
    cut = math.sqrt(1.0 - lam)
    ch, cw = int(h * cut), int(w * cut)
    cy, cx = int(torch.randint(h, (1,))), int(torch.randint(w, (1,)))
    y0, y1 = max(cy - ch // 2, 0), min(cy + ch // 2, h)
    x0, x1 = max(cx - cw // 2, 0), min(cx + cw // 2, w)
    return y0, y1, x0, x1


def soft_targets(y: torch.Tensor, num_classes: int, smoothing: float = 0.0) -> torch.Tensor:
    off = smoothing / num_classes
    return F.one_hot(y, num_classes).float() * (1.0 - smoothing) + off


def mix_batch(
    x: torch.Tensor, y: torch.Tensor, num_classes: int, cfg: MixConfig
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns (mixed images, soft targets of shape (B, num_classes)).

    Pairs each image with the batch reversed (as in timm). All randomness comes
    from torch's global RNG, so it follows --seed.
    """
    target = soft_targets(y, num_classes, cfg.label_smoothing)
    if not cfg.enabled or float(torch.rand(1)) >= cfg.prob:
        return x, target

    use_cutmix = cfg.cutmix_alpha > 0 and (cfg.mixup_alpha <= 0 or float(torch.rand(1)) < cfg.switch_prob)
    x = x.clone()
    if use_cutmix:
        lam = _sample_beta(cfg.cutmix_alpha, x.device)
        y0, y1, x0, x1 = _rand_box(x.shape[-2], x.shape[-1], lam)
        x[:, :, y0:y1, x0:x1] = x.flip(0)[:, :, y0:y1, x0:x1]
        lam = 1.0 - (y1 - y0) * (x1 - x0) / (x.shape[-2] * x.shape[-1])  # actual pasted area
    else:
        lam = _sample_beta(cfg.mixup_alpha, x.device)
        x = lam * x + (1.0 - lam) * x.flip(0)
    return x, lam * target + (1.0 - lam) * target.flip(0)
