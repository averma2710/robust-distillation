"""Orchestrator CLI: --arch limits the main and trend stages to one student."""

import pytest

import run_experiments as rx
from utils import io


@pytest.fixture
def calls(tmp_path, monkeypatch):
    """Record the argv of every run instead of training, with a fake teacher head and
    tuning summary in a temp runs folder."""
    monkeypatch.chdir(tmp_path)
    recorded = []
    monkeypatch.setattr(rx, "run_one", lambda argv, label="": recorded.append(argv) or (None, {}))
    monkeypatch.setattr(rx, "ensure_cifar_c", lambda *a: None)
    head = tmp_path / "runs" / "teacher_normal_w1.0_f1.0_e30_s0" / "weights.pt"
    head.parent.mkdir(parents=True)
    head.write_bytes(b"")
    io.write_json(str(tmp_path / "runs" / "tuning_summary.json"), {"best_alpha": 0.5, "best_T": 2.0})
    return recorded


def archs_run(recorded):
    return {argv[argv.index("--arch") + 1] for argv in recorded}


def test_main_runs_both_students_by_default(calls):
    rx.main(["--stage", "main", "--runs-dir", "runs"])
    assert archs_run(calls) == {"resnet18", "vit_small"}
    assert len(calls) == 12


def test_main_arch_runs_one_student_and_passes_flags_through(calls):
    rx.main(["--stage", "main", "--arch", "vit_small", "--runs-dir", "runs", "--lr", "2.5e-4"])
    assert archs_run(calls) == {"vit_small"}
    assert len(calls) == 6  # 3 normal + 3 distill
    assert all(argv[argv.index("--lr") + 1] == "2.5e-4" for argv in calls)


def test_trend_arch_still_works(calls):
    rx.main(["--stage", "trend", "--arch", "resnet18", "--runs-dir", "runs"])
    assert archs_run(calls) == {"resnet18"}
    assert len(calls) == 7


@pytest.mark.parametrize("stage", ["teacher", "tune"])
def test_arch_rejected_for_other_stages(stage):
    with pytest.raises(SystemExit):
        rx.parse_cli(["--stage", stage, "--arch", "vit_small"])


def test_missing_tuning_summary_says_how_to_reuse_it(calls, tmp_path):
    (tmp_path / "runs" / "tuning_summary.json").unlink()
    with pytest.raises(SystemExit, match="copy an existing tuning_summary.json"):
        rx.main(["--stage", "main", "--arch", "vit_small", "--runs-dir", "runs"])
