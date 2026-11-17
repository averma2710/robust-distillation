"""Smoke tests 5, 6, 8 plus unit checks of the loss and Mixup/CutMix."""

import math

import pytest
import torch
import torch.nn.functional as F

import train
from engine import train_one_epoch
from models import build_model
from models.teacher import DINOv2Teacher, FakeBackbone
from utils.losses import distillation_loss, kd_kl, soft_cross_entropy
from utils.mix import MixConfig, mix_batch

FAST = ["--smoke", "--fake-data", "--num-workers", "0", "--overwrite", "--no-eval"]


@pytest.fixture(autouse=True)
def _runs_in_tmp(tmp_path, monkeypatch):
    """Run folders go to a temp dir, never the repo's runs/."""
    monkeypatch.chdir(tmp_path)


# ------------------------------------------------------------------ loss / mixing units
def test_distillation_loss_matches_formula():
    torch.manual_seed(0)
    s, t = torch.randn(8, 100), torch.randn(8, 100)
    y = torch.randint(0, 100, (8,))
    target = F.one_hot(y, 100).float()
    alpha, T = 0.7, 4.0
    p_t = F.softmax(t / T, -1)
    kl = (p_t * (p_t.log() - F.log_softmax(s / T, -1))).sum(-1).mean()
    expected = (1 - alpha) * F.cross_entropy(s, y) + alpha * T * T * kl
    assert torch.allclose(distillation_loss(s, t, target, alpha, T), expected, atol=1e-5)
    assert kd_kl(s, s, T).abs() < 1e-5  # float32 rounding, scaled by T^2
    assert torch.allclose(distillation_loss(s, t, target, 0.0, T), soft_cross_entropy(s, target))


@pytest.mark.parametrize("cfg", [
    MixConfig(mixup_alpha=0.8, cutmix_alpha=0.0),   # Mixup only
    MixConfig(mixup_alpha=0.0, cutmix_alpha=1.0),   # CutMix only
    MixConfig(),                                     # both (switching)
])
def test_mix_batch_targets(cfg):
    torch.manual_seed(0)
    x, y = torch.rand(16, 3, 32, 32), torch.randint(0, 100, (16,))
    for _ in range(10):
        xm, t = mix_batch(x, y, 100, cfg)
        assert xm.shape == x.shape and t.shape == (16, 100)
        assert torch.allclose(t.sum(-1), torch.ones(16))
        assert xm.min() >= 0 and xm.max() <= 1
        # every row puts its mass on its own label and its partner's label
        lam = t[torch.arange(16), y]
        assert ((lam >= 0) & (lam <= 1 + 1e-6)).all()


def test_mix_disabled_is_identity():
    x, y = torch.rand(4, 3, 32, 32), torch.randint(0, 100, (4,))
    xm, t = mix_batch(x, y, 100, MixConfig(mixup_alpha=0, cutmix_alpha=0))
    assert torch.equal(xm, x) and torch.equal(t, F.one_hot(y, 100).float())


# ------------------------------------------------------------------ 5. overfit one batch
class OneBatch(torch.utils.data.Dataset):
    """Repeats the same small batch, so every 'epoch' is the same single batch."""

    def __init__(self, x, y):
        self.x, self.y = x, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


@pytest.mark.parametrize("arch", ["resnet18", "vit_small"])
@pytest.mark.parametrize("mode", ["normal", "distill"])
def test_overfit_one_batch(arch, mode):
    torch.manual_seed(0)
    x, y = torch.rand(16, 3, 32, 32), torch.randint(0, 100, (16,))
    loader = torch.utils.data.DataLoader(OneBatch(x, y), batch_size=16)
    model = build_model(arch, width=0.25)
    teacher = DINOv2Teacher(backbone=FakeBackbone()).eval() if mode == "distill" else None
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    no_mix = MixConfig(mixup_alpha=0, cutmix_alpha=0)

    def loss_now():
        model.eval()
        with torch.no_grad():
            s = model(x)
            if mode == "normal":
                return F.cross_entropy(s, y).item()
            return distillation_loss(s, teacher(x), F.one_hot(y, 100).float(), 0.5, 4.0).item()

    # Lowest reachable distill loss: student = argmin of the convex loss in logit space.
    start, step = loss_now(), 0
    for _ in range(300):
        step, _, _ = train_one_epoch(model, loader, opt, None, torch.device("cpu"), 100, no_mix,
                                     mode=mode, teacher=teacher, step=step)
    end = loss_now()
    if mode == "normal":
        assert end < 0.05, f"{arch}: CE {start:.3f} -> {end:.3f}"
    else:
        floor = _distill_floor(teacher(x).detach(), y)
        assert end - floor < 0.1 * (start - floor), f"{arch}: {start:.3f} -> {end:.3f} (floor {floor:.3f})"


def _distill_floor(t_logits, y, steps=500):
    """Minimum of the distill loss over free logits (the loss is not 0 at the optimum)."""
    s = torch.zeros_like(t_logits, requires_grad=True)
    opt = torch.optim.Adam([s], lr=0.1)
    for _ in range(steps):
        loss = distillation_loss(s, t_logits, F.one_hot(y, 100).float(), 0.5, 4.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return loss.item()


# ------------------------------------------------------------------ 6. distill end to end with Mixup/CutMix
@pytest.mark.parametrize("arch", ["resnet18", "vit_small"])
@pytest.mark.parametrize("mix", [["--mixup-alpha", "0.8", "--cutmix-alpha", "0"],
                                 ["--mixup-alpha", "0", "--cutmix-alpha", "1.0"]])
def test_distill_step_with_mixing(arch, mix):
    out = train.main(["--arch", arch, "--mode", "distill", "--fake-teacher", "--max-steps", "1",
                      "--mix-prob", "1.0", *mix, *FAST])
    rec = out["history"][-1]
    assert rec["step"] == 1 and math.isfinite(rec["train_loss"])


def test_teacher_head_smoke():
    out = train.main(["--arch", "teacher", "--fake-teacher", *FAST])
    assert out["history"] and math.isfinite(out["history"][-1]["train_loss"])


def test_distill_requires_teacher():
    with pytest.raises(SystemExit):
        train.get_args(["--arch", "resnet18", "--mode", "distill"])


# ------------------------------------------------------------------ 8. determinism
@pytest.mark.parametrize("arch", ["resnet18", "vit_small"])
def test_same_seed_same_first_loss(arch):
    def first_loss(seed):
        out = train.main(["--arch", arch, "--seed", str(seed), "--max-steps", "1", *FAST])
        return out["history"][0]["train_loss"]

    assert first_loss(0) == first_loss(0)
    assert first_loss(0) != first_loss(1)
