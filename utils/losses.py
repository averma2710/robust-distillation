import torch
import torch.nn.functional as F


def soft_cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """CE with soft (e.g. Mixup/CutMix) targets of shape (B, C)."""
    return torch.sum(-target * F.log_softmax(logits.float(), dim=-1), dim=-1).mean()


def kd_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor, T: float) -> torch.Tensor:
    """T^2 * KL(p_t^T || p_s^T) (Hinton et al.), averaged over the batch."""
    return F.kl_div(
        F.log_softmax(student_logits.float() / T, dim=-1),
        F.softmax(teacher_logits.float() / T, dim=-1),
        reduction="batchmean",
    ) * (T * T)


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    target: torch.Tensor,
    alpha: float,
    T: float,
) -> torch.Tensor:
    """L = (1 - alpha) * CE(y, p_s) + alpha * T^2 * KL(p_t^T || p_s^T)."""
    return (1.0 - alpha) * soft_cross_entropy(student_logits, target) + alpha * kd_kl(
        student_logits, teacher_logits, T
    )
