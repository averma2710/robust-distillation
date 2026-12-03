"""Smoke tests 7 and 9 plus run-folder behaviour (resume, skip, teacher weights)."""

import json
import os

import numpy as np
import pytest
import torch

import eval as eval_mod
import train
from datasets.cifar_c import ALL_CORRUPTIONS, EXTRA_CORRUPTIONS, MAIN_CORRUPTIONS
from models import build_model
from utils import io

N_PER_SEV = 4  # images per severity in the fake CIFAR-100-C


@pytest.fixture(autouse=True)
def _runs_in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def fake_cifar_c(tmp_path):
    """Same layout as the real CIFAR-100-C, but N_PER_SEV images per severity."""
    d = tmp_path / "CIFAR-100-C"
    d.mkdir()
    rng = np.random.default_rng(0)
    np.save(d / "labels.npy", np.tile(rng.integers(0, 100, N_PER_SEV), 5).astype(np.uint8))
    for c in ALL_CORRUPTIONS:
        np.save(d / f"{c}.npy", rng.integers(0, 256, (5 * N_PER_SEV, 32, 32, 3), dtype=np.uint8))
    return str(d)


def base_args(arch, *extra):
    return ["--arch", arch, "--fake-data", "--num-workers", "0", "--runs-dir", "runs", *extra]


# ------------------------------------------------------------------ 7. fp16 save / load round trip
@pytest.mark.parametrize("arch", ["resnet18", "vit_small"])
def test_fp16_weights_round_trip(arch, tmp_path):
    torch.manual_seed(0)
    model = build_model(arch, width=0.5)
    # one optimizer step so BN running stats / weights are not at their init values
    model.train()
    torch.optim.SGD(model.parameters(), lr=0.1).zero_grad()
    model(torch.rand(8, 3, 32, 32)).sum().backward()
    model.eval()

    path = io.save_weights(str(tmp_path), model)
    state = torch.load(path)
    assert all(v.dtype == torch.float16 for v in state.values() if v.is_floating_point())

    reloaded = io.load_weights(build_model(arch, width=0.5), path).eval()
    x = torch.rand(64, 3, 32, 32)
    with torch.no_grad():
        a, b = model(x), reloaded(x)
    assert torch.allclose(a, b, atol=5e-2, rtol=1e-2), (a - b).abs().max()
    assert (a.argmax(-1) == b.argmax(-1)).float().mean() >= 0.95


def test_weights_size_fp16(tmp_path):
    path = io.save_weights(str(tmp_path), build_model("resnet18"))
    assert 20e6 < os.path.getsize(path) < 25e6  # ~22 MB instead of ~45 MB


# ------------------------------------------------------------------ 9. eval writes a correctly shaped preds.npz
@pytest.mark.parametrize("arch", ["resnet18", "vit_small"])
def test_train_then_eval_writes_outputs(arch, fake_cifar_c):
    out = train.main(base_args(arch, "--smoke", "--cifar-c-dir", fake_cifar_c))
    run_dir = out["run_dir"]
    for f in (io.CONFIG, io.METRICS, io.LOG, io.WEIGHTS, io.PREDS):
        assert os.path.exists(os.path.join(run_dir, f)), f
    assert not os.path.exists(os.path.join(run_dir, io.CHECKPOINT))  # removed after a finished run

    preds = np.load(os.path.join(run_dir, io.PREDS))
    expected = {"clean", "labels", "labels_c"} | {f"{c}_s{s}" for c in ALL_CORRUPTIONS for s in range(1, 6)}
    assert set(preds.files) == expected
    assert preds["clean"].dtype == np.int16 and preds["clean"].shape == preds["labels"].shape
    for c in ALL_CORRUPTIONS:
        for s in range(1, 6):
            assert preds[f"{c}_s{s}"].shape == (N_PER_SEV,) and preds[f"{c}_s{s}"].dtype == np.int16

    m = json.load(open(os.path.join(run_dir, io.METRICS)))
    assert m["train_finished"] and 0 <= m["test_acc"] <= 1
    assert set(m["cifar100c_per_corruption"]) == set(MAIN_CORRUPTIONS)
    assert set(m["extra_per_corruption"]) == set(EXTRA_CORRUPTIONS)
    np.testing.assert_allclose(m["cifar100c_mean"], np.mean(list(m["cifar100c_per_corruption"].values())))

    cfg = json.load(open(os.path.join(run_dir, io.CONFIG)))
    assert cfg["seed"] == 0 and cfg["arch"] == arch and "git_commit" in cfg and "split_sha256" in cfg


def test_eval_cli_rerun_matches(fake_cifar_c):
    run_dir = train.main(base_args("resnet18", "--smoke", "--no-eval"))["run_dir"]
    m1 = eval_mod.main(["--run", run_dir, "--cifar-c-dir", fake_cifar_c, "--num-workers", "0"])[0]
    p1 = dict(np.load(os.path.join(run_dir, io.PREDS)))
    m2 = eval_mod.main(["--run", run_dir, "--cifar-c-dir", fake_cifar_c, "--num-workers", "0"])[0]
    p2 = dict(np.load(os.path.join(run_dir, io.PREDS)))
    assert m1["cifar100c_mean"] == m2["cifar100c_mean"]
    assert all(np.array_equal(p1[k], p2[k]) for k in p1)


def test_eval_without_cifar_c_is_skipped_in_train():
    out = train.main(base_args("resnet18", "--smoke", "--cifar-c-dir", "does/not/exist"))
    assert out["metrics"]["cifar100c_mean"] is None and "test_acc" in out["metrics"]


# ------------------------------------------------------------------ resume / skip
@pytest.mark.parametrize("arch", ["resnet18", "vit_small"])
def test_resume_is_exact(arch, monkeypatch):
    """3 epochs straight == crash during epoch 2, then resume (same final weights and losses)."""
    common = base_args(arch, "--width", "0.25", "--epochs", "3", "--batch-size", "64", "--no-eval")
    full = train.main([*common, "--run-name", "full"])

    real_epoch, calls = train.train_one_epoch, {"n": 0}

    def crash_in_second_epoch(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt("simulated crash")
        return real_epoch(*a, **kw)

    monkeypatch.setattr(train, "train_one_epoch", crash_in_second_epoch)
    with pytest.raises(KeyboardInterrupt):
        train.main([*common, "--run-name", "part"])
    monkeypatch.setattr(train, "train_one_epoch", real_epoch)
    assert os.path.exists(os.path.join("runs", "part", io.CHECKPOINT))

    resumed = train.main([*common, "--run-name", "part"])  # same command resumes
    assert [r["epoch"] for r in resumed["history"]] == [1, 2, 3]
    assert [r["train_loss"] for r in resumed["history"]] == [r["train_loss"] for r in full["history"]]
    assert resumed["history"][-1]["train_loss"] == full["history"][-1]["train_loss"]
    a, b = full["model"].state_dict(), resumed["model"].state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_finished_run_is_skipped_and_overwrite_retrains():
    args = base_args("resnet18", "--smoke", "--no-eval")
    assert not train.main(args).get("skipped")
    assert train.main(args)["skipped"]
    assert not train.main([*args, "--overwrite"]).get("skipped")


def test_resume_refuses_changed_settings():
    args = base_args("resnet18", "--width", "0.25", "--epochs", "2", "--no-eval", "--keep-checkpoint",
                     "--run-name", "r", "--max-steps", "2")
    run_dir = train.main(args)["run_dir"]
    os.remove(os.path.join(run_dir, io.METRICS))
    with pytest.raises(SystemExit):
        train.main([a if a != "0.25" else "0.5" for a in args])


# ------------------------------------------------------------------ teacher
def test_teacher_run_saves_head_only(fake_cifar_c):
    out = train.main(base_args("teacher", "--fake-teacher", "--smoke", "--cifar-c-dir", fake_cifar_c))
    state = torch.load(os.path.join(out["run_dir"], io.WEIGHTS))
    assert set(state) == {"head.weight", "head.bias"} and state["head.weight"].shape == (100, 768)

    # The saved head loads into a distill run.
    d = train.main(base_args("resnet18", "--mode", "distill", "--fake-teacher", "--smoke", "--no-eval",
                             "--teacher-head", os.path.join(out["run_dir"], io.WEIGHTS)))
    assert d["history"]


def test_run_name_pattern():
    a = train.get_args(["--arch", "resnet18", "--mode", "distill", "--fake-teacher"])
    assert io.run_name(a) == "resnet18_distill_w1.0_f1.0_e200_a0.5_T4.0_s0"
    b = train.get_args(["--arch", "vit_small", "--width", "0.5", "--data-frac", "0.25", "--seed", "2"])
    assert io.run_name(b) == "vit_small_normal_w0.5_f0.25_e200_s2"


def test_run_name_adds_lr_only_when_not_default():
    default = train.get_args(["--arch", "vit_small", "--lr", "1e-3"])
    assert io.run_name(default) == "vit_small_normal_w1.0_f1.0_e200_s0"
    low = train.get_args(["--arch", "vit_small", "--lr", "2.5e-4"])
    assert io.run_name(low) == "vit_small_normal_w1.0_f1.0_e200_lr0.00025_s0"
    kd = train.get_args(["--arch", "resnet18", "--mode", "distill", "--fake-teacher", "--lr", "0.05",
                         "--alpha", "0.5", "--T", "2.0"])
    assert io.run_name(kd) == "resnet18_distill_w1.0_f1.0_e200_lr0.05_a0.5_T2.0_s0"


def test_student_lr_does_not_change_teacher_lookup():
    import run_experiments as rx
    path = rx.teacher_head_path(["--runs-dir", "runs", "--lr", "2.5e-4"])
    assert path == os.path.join("runs", "teacher_normal_w1.0_f1.0_e30_s0", io.WEIGHTS)
