"""Training / evaluation loops shared by train.py and eval.py."""

from contextlib import nullcontext
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from utils.losses import distillation_loss, soft_cross_entropy
from utils.mix import MixConfig, mix_batch


def autocast(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    num_classes: int,
    mix_cfg: MixConfig,
    mode: str = "normal",
    teacher: Optional[nn.Module] = None,
    alpha: float = 0.5,
    T: float = 4.0,
    amp: bool = False,
    grad_clip: float = 0.0,
    step: int = 0,
    max_steps: Optional[int] = None,
):
    """One pass over `loader`. Returns (global step, mean loss, hit_max_steps).

    The batch is augmented/mixed ONCE and the same tensor goes to the student and
    (in distill mode) the teacher.
    """
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        if max_steps is not None and step >= max_steps:
            return step, total / max(n, 1), True
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        x, target = mix_batch(x, y, num_classes, mix_cfg)

        with autocast(device, amp):
            logits = model(x)
            if mode == "distill":
                with torch.no_grad():
                    t_logits = teacher(x)
                loss = distillation_loss(logits, t_logits, target, alpha, T)
            else:
                loss = soft_cross_entropy(logits, target)

        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss {loss.item()} at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip and grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        step += 1
        total += loss.item() * x.shape[0]
        n += x.shape[0]
    return step, total / max(n, 1), False


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool = False,
    max_batches: Optional[int] = None,
):
    """Returns (predicted labels int16, true labels int16) as numpy arrays."""
    model.eval()
    preds, labels = [], []
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        with autocast(device, amp):
            logits = model(x.to(device, non_blocking=True))
        preds.append(logits.argmax(-1).cpu())
        labels.append(torch.as_tensor(y))
    return (
        torch.cat(preds).numpy().astype(np.int16),
        torch.cat(labels).numpy().astype(np.int16),
    )


def accuracy(preds: np.ndarray, labels: np.ndarray) -> float:
    return float((preds == labels).mean()) if len(labels) else float("nan")
