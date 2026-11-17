"""Optimizers, LR schedules and the default per-architecture recipes.

Recipes are fixed per architecture BEFORE distillation is added: the normal and
distilled runs of an architecture use the same recipe. Every value can be
overridden from the command line.
"""

import math

import torch
from torch import nn

RECIPES = {
    "resnet18": dict(
        optimizer="sgd", lr=0.1, momentum=0.9, weight_decay=5e-4,
        batch_size=128, epochs=200, warmup_epochs=0, drop_path=0.0, grad_clip=0.0,
    ),
    "vit_small": dict(
        optimizer="adamw", lr=1e-3, momentum=0.9, weight_decay=0.05,
        batch_size=128, epochs=200, warmup_epochs=5, drop_path=0.1, grad_clip=1.0,
    ),
    # Linear head on precomputed (frozen) DINOv2 CLS features.
    "teacher": dict(
        optimizer="adamw", lr=1e-3, momentum=0.9, weight_decay=1e-4,
        batch_size=512, epochs=30, warmup_epochs=0, drop_path=0.0, grad_clip=0.0,
    ),
}


def param_groups(model: nn.Module, weight_decay: float, skip_1d: bool):
    """With skip_1d, biases / norm weights / pos-emb / cls-token get no weight decay."""
    if not skip_1d:
        return [{"params": [p for p in model.parameters() if p.requires_grad], "weight_decay": weight_decay}]
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(("pos_embed", "cls_token")):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def build_optimizer(model: nn.Module, name: str, lr: float, weight_decay: float, momentum: float = 0.9):
    if name == "sgd":
        groups = param_groups(model, weight_decay, skip_1d=False)
        return torch.optim.SGD(groups, lr=lr, momentum=momentum, nesterov=True)
    if name == "adamw":
        groups = param_groups(model, weight_decay, skip_1d=True)
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999))
    raise ValueError(f"Unknown optimizer '{name}'")


def warmup_cosine(optimizer, total_steps: int, warmup_steps: int, min_ratio: float = 1e-3):
    """Per-step schedule: linear warmup, then cosine decay to min_ratio * lr."""

    def factor(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return min_ratio + (1 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
