"""Smoke tests 1-4: parameter counts, forward shapes, frozen teacher, initial loss."""

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from models import build_model, count_params
from models.teacher import DINOv2Teacher

# Targets quoted in the proposal; must match within 5%.
PARAM_TARGETS = {"resnet18": 11.2e6, "vit_small": 10.7e6}


class FakeBackbone(nn.Module):
    """Offline stand-in for DINOv2: (B, 3, 224, 224) -> (B, 768)."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 768)
        self.drop = nn.Dropout(0.5)  # lets us check the backbone stays in eval mode

    def forward(self, x):
        assert x.shape[-2:] == (224, 224), "teacher must resize to 224 before the backbone"
        return self.drop(self.proj(x.mean(dim=(2, 3))))


@pytest.fixture(scope="module")
def real_teacher():
    try:
        return build_model("teacher")
    except Exception as e:  # offline / hub unavailable
        pytest.skip(f"could not load DINOv2 from torch.hub: {e}")


# 1. Parameter counts
@pytest.mark.parametrize("arch", sorted(PARAM_TARGETS))
def test_param_count(arch):
    n = count_params(build_model(arch))
    target = PARAM_TARGETS[arch]
    assert abs(n - target) / target < 0.05, f"{arch}: {n/1e6:.2f}M vs target {target/1e6:.1f}M"


@pytest.mark.parametrize("arch", sorted(PARAM_TARGETS))
def test_width_shrinks_model(arch):
    full = count_params(build_model(arch, width=1.0))
    half = count_params(build_model(arch, width=0.5))
    assert half < 0.35 * full  # params scale ~width^2


# 2. Forward shapes
@pytest.mark.parametrize("arch", sorted(PARAM_TARGETS))
@pytest.mark.parametrize("width", [1.0, 0.5])
def test_student_forward_shape(arch, width):
    out = build_model(arch, width=width)(torch.rand(3, 3, 32, 32))
    assert out.shape == (3, 100)


def test_custom_depth():
    assert build_model("resnet18", depth=10)(torch.rand(2, 3, 32, 32)).shape == (2, 100)
    assert build_model("vit_small", depth=4)(torch.rand(2, 3, 32, 32)).shape == (2, 100)


# 3. Teacher: frozen, eval mode, correct shapes (offline stand-in backbone)
def test_teacher_frozen_with_fake_backbone():
    t = DINOv2Teacher(backbone=FakeBackbone())
    t.train()
    assert not t.backbone.training and t.head.training
    assert all(not p.requires_grad for p in t.backbone.parameters())
    x = torch.rand(2, 3, 32, 32)
    f1, f2 = t.features(x), t.features(x)
    assert torch.equal(f1, f2)  # dropout inactive -> backbone really in eval mode
    out = t(x)
    assert out.shape == (2, 100)
    out.sum().backward()
    assert t.head.weight.grad is not None
    assert all(p.grad is None for p in t.backbone.parameters())


# 3. Teacher: the real DINOv2 loads, stays frozen and runs on 2 images
@pytest.mark.network
def test_real_teacher_loads_frozen(real_teacher):
    t = real_teacher
    t.train()
    assert not t.backbone.training
    assert count_params(t, trainable_only=True) == 768 * 100 + 100
    assert 80e6 < count_params(t) < 90e6
    out = t(torch.rand(2, 3, 32, 32))
    assert out.shape == (2, 100)
    out.sum().backward()
    assert all(p.grad is None for p in t.backbone.parameters())


# 4. Initial loss of an untrained student ~ ln(100)
@pytest.mark.parametrize("arch", sorted(PARAM_TARGETS))
def test_initial_loss_near_ln100(arch):
    torch.manual_seed(0)
    model = build_model(arch)
    x, y = torch.rand(64, 3, 32, 32), torch.randint(0, 100, (64,))
    with torch.no_grad():
        loss = F.cross_entropy(model(x), y).item()
    assert abs(loss - math.log(100)) < 0.15, f"{arch}: initial loss {loss:.3f}"


# 10. GPU timing of the teacher (skipped without CUDA): per-epoch estimate for Kai
@pytest.mark.network
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_teacher_gpu_timing(real_teacher):
    import time

    t = real_teacher.cuda().eval()
    x = torch.rand(128, 3, 32, 32, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3):  # warm-up
            t(x)
        torch.cuda.synchronize()
        n, t0 = 10, time.time()
        for _ in range(n):
            t(x)
        torch.cuda.synchronize()
    per_batch = (time.time() - t0) / n
    per_epoch = per_batch * (45000 / 128)
    print(f"\nteacher fwd (bf16, batch 128): {per_batch*1000:.1f} ms/batch "
          f"-> ~{per_epoch:.0f} s of teacher time per distillation epoch (45k images)")
    assert per_batch > 0
