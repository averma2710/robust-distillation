"""push_weights.py against an in-memory fake Hub (no network, no token)."""

import json
import os
import shutil

import pytest

import push_weights as pw
from utils.io import CONFIG, METRICS, WEIGHTS

REPO = "team/robust-distillation"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


class FakeHub:
    """Stores committed files in a dict; counts commits."""

    def __init__(self, repo_id=REPO):
        self.repo_id, self.files, self.commits = repo_id, {}, []

    def ensure_repo(self, private):
        self.private = private

    def read_index(self):
        raw = self.files.get(pw.INDEX)
        return (json.loads(raw) if raw else {"runs": {}}), f"rev{len(self.commits)}"

    def commit(self, files, message, description, parent):
        assert parent == f"rev{len(self.commits)}"
        for path, src in files.items():
            self.files[path] = src if isinstance(src, bytes) else open(src, "rb").read()
        self.commits.append({"message": message, "paths": sorted(files)})
        return f"https://huggingface.co/{self.repo_id}/commit/{len(self.commits)}"

    def download(self, patterns, local_dir):
        for path in patterns:
            if path in self.files:
                os.makedirs(os.path.join(local_dir, os.path.dirname(path)), exist_ok=True)
                with open(os.path.join(local_dir, path), "wb") as f:
                    f.write(self.files[path])


def make_run(runs_dir, name, *, arch="resnet18", mode="normal", finished=True, weights=b"w" * 100,
             dirty=False, **cfg_overrides):
    d = os.path.join(runs_dir, name)
    os.makedirs(d, exist_ok=True)
    cfg = {"arch": arch, "mode": mode, "width": 1.0, "depth": None, "data_frac": 1.0, "epochs": 200,
           "seed": 0, "alpha": 0.5, "T": 4.0, "teacher_head": None, "smoke": False, "fake_data": False,
           "fake_teacher": False, "git_commit": COMMIT, "git_dirty": dirty, "created": "2026-11-18T00:00:00+00:00",
           "torch_version": "2.6.0", "split_sha256": "ab" * 32, **cfg_overrides}
    json.dump(cfg, open(os.path.join(d, CONFIG), "w"))
    json.dump({"train_finished": finished, "val_acc": 0.75, "test_acc": 0.7412, "cifar100c_mean": 0.45,
               "extra_mean": 0.5, "params": 11220132, "train_hours": 3.2}, open(os.path.join(d, METRICS), "w"))
    if weights is not None:
        open(os.path.join(d, WEIGHTS), "wb").write(weights)
    return d


@pytest.fixture
def runs(tmp_path):
    r = str(tmp_path / "runs")
    make_run(r, "teacher_normal_w1.0_f1.0_e30_s0", arch="teacher", epochs=30)
    make_run(r, "resnet18_normal_w1.0_f1.0_e200_s0")
    make_run(r, "resnet18_distill_w1.0_f1.0_e200_a0.5_T4.0_s0", mode="distill",
             teacher_head="runs/teacher_normal_w1.0_f1.0_e30_s0/weights.pt")
    # never pushed:
    make_run(r, "vit_small_normal_w1.0_f1.0_e200_s0", finished=False)
    make_run(r, "vit_small_normal_w1.0_f1.0_e200_s1", weights=None)
    make_run(r, "resnet18_normal_w1.0_f1.0_e1_s0", fake_data=True)
    make_run(os.path.join(r, "smoke"), "resnet18_normal_w1.0_f1.0_e1_s0", smoke=True)
    return r


def test_push_uploads_only_real_finished_runs(runs):
    hub = FakeHub()
    out = pw.push(hub, runs)
    assert sorted(out["pushed"]) == ["resnet18_distill_w1.0_f1.0_e200_a0.5_T4.0_s0",
                                     "resnet18_normal_w1.0_f1.0_e200_s0", "teacher_normal_w1.0_f1.0_e30_s0"]
    assert out["skipped"] == {"resnet18_normal_w1.0_f1.0_e1_s0": "smoke / fake-data / fake-teacher run",
                              "vit_small_normal_w1.0_f1.0_e200_s0": "not finished",
                              "vit_small_normal_w1.0_f1.0_e200_s1": "no weights.pt"}
    assert len(hub.commits) == 1 and hub.private is False
    for n in out["pushed"]:
        for f in (WEIGHTS, CONFIG, METRICS, pw.CARD):
            assert f"{n}/{f}" in hub.files
    assert not any(p.startswith("smoke/") for p in hub.files)
    assert {pw.INDEX, pw.CARD} <= set(hub.files)


def test_cards_say_what_the_run_is_and_where_it_came_from(runs):
    hub = FakeHub()
    pw.push(hub, runs, code_url="https://github.com/team/code")
    distill = hub.files["resnet18_distill_w1.0_f1.0_e200_a0.5_T4.0_s0/README.md"].decode()
    assert "CIFAR ResNet-18 (width 1.0), distilled from the teacher run `teacher_normal_w1.0_f1.0_e30_s0`" in distill
    assert "alpha=0.5, T=4.0" in distill and "200 epochs on 100% of the 45k" in distill
    assert f"https://github.com/team/code/tree/{COMMIT}" in distill
    assert "74.12%" in distill and "uncommitted" not in distill
    assert pw.file_sha256(os.path.join(runs, "resnet18_distill_w1.0_f1.0_e200_a0.5_T4.0_s0", WEIGHTS)) in distill

    teacher = hub.files["teacher_normal_w1.0_f1.0_e30_s0/README.md"].decode()
    assert "frozen DINOv2 ViT-B/14" in teacher and "Only the head is stored" in teacher

    normal = hub.files["resnet18_normal_w1.0_f1.0_e200_s0/README.md"].decode()
    assert "trained from scratch with cross-entropy" in normal

    index = json.loads(hub.files[pw.INDEX])
    assert index["runs"]["resnet18_distill_w1.0_f1.0_e200_a0.5_T4.0_s0"]["teacher_run"] == \
        "teacher_normal_w1.0_f1.0_e30_s0"
    table = hub.files[pw.CARD].decode()
    assert sum(line.startswith("| [`") for line in table.splitlines()) == 3  # one row per run


def test_uploaded_config_has_no_absolute_paths(tmp_path):
    r = str(tmp_path / "runs")
    home = "/home/someuser/project"
    d = make_run(r, "resnet18_distill_w1.0_f1.0_e200_a0.5_T4.0_s0", mode="distill",
                 teacher_head=f"{home}/runs/teacher_normal_w1.0_f1.0_e30_s0/weights.pt",
                 run_dir=f"{home}/runs/resnet18_distill_w1.0_f1.0_e200_a0.5_T4.0_s0", data_dir="./data")
    cfg_path = os.path.join(d, CONFIG)
    json.dump({**json.load(open(cfg_path)), "runs_dir": f"{home}/runs"}, open(cfg_path, "w"))
    hub = FakeHub()
    pw.push(hub, r)
    raw = hub.files["resnet18_distill_w1.0_f1.0_e200_a0.5_T4.0_s0/config.json"].decode()
    assert "someuser" not in raw and "/home" not in raw
    cfg = json.loads(raw)
    assert cfg["teacher_head"] == "…/teacher_normal_w1.0_f1.0_e30_s0/weights.pt"
    assert cfg["run_dir"] == "…/resnet18_distill_w1.0_f1.0_e200_a0.5_T4.0_s0"
    assert cfg["data_dir"] == "./data" and cfg["arch"] == "resnet18"  # relative paths, other keys kept
    # the local file is not modified
    local = json.load(open(os.path.join(r, "resnet18_distill_w1.0_f1.0_e200_a0.5_T4.0_s0", CONFIG)))
    assert local["runs_dir"] == f"{home}/runs"


def test_dirty_code_is_labelled(tmp_path):
    r = str(tmp_path / "runs")
    make_run(r, "resnet18_normal_w1.0_f1.0_e200_s0", dirty=True)
    hub = FakeHub()
    pw.push(hub, r)
    assert "trained with uncommitted changes" in hub.files["resnet18_normal_w1.0_f1.0_e200_s0/README.md"].decode()


def test_second_push_is_a_no_op_and_changes_are_pushed(runs):
    hub = FakeHub()
    pw.push(hub, runs)
    assert pw.push(hub, runs)["pushed"] == [] and len(hub.commits) == 1

    # Re-evaluated metrics for one run -> only that run is re-uploaded; the index keeps the others.
    p = os.path.join(runs, "resnet18_normal_w1.0_f1.0_e200_s0", METRICS)
    m = json.load(open(p)); m["test_acc"] = 0.75; json.dump(m, open(p, "w"))
    assert pw.push(hub, runs)["pushed"] == ["resnet18_normal_w1.0_f1.0_e200_s0"]
    assert len(json.loads(hub.files[pw.INDEX])["runs"]) == 3
    assert not any(path.startswith("teacher") for path in hub.commits[-1]["paths"])


def test_index_from_another_machine_is_kept(runs, tmp_path):
    hub = FakeHub()
    other = str(tmp_path / "other_runs")
    make_run(other, "vit_small_normal_w1.0_f1.0_e200_s2", arch="vit_small", seed=2)
    pw.push(hub, other)
    pw.push(hub, runs)
    assert len(json.loads(hub.files[pw.INDEX])["runs"]) == 4


def test_dry_run_uploads_nothing(runs, capsys):
    out = pw.main(["push", "--dry-run", "--runs-dir", runs])
    assert out["dry_run"] and len(out["pushed"]) == 3
    assert "would push" in capsys.readouterr().out


def test_pull_restores_weights_and_checks_sha(runs, tmp_path):
    hub = FakeHub()
    pw.push(hub, runs)
    dest = str(tmp_path / "elsewhere")
    assert len(pw.pull(hub, dest)) == 3
    name = "resnet18_normal_w1.0_f1.0_e200_s0"
    assert open(os.path.join(dest, name, WEIGHTS), "rb").read() == open(os.path.join(runs, name, WEIGHTS), "rb").read()

    hub.files[f"{name}/{WEIGHTS}"] = b"tampered"
    shutil.rmtree(dest)
    with pytest.raises(SystemExit, match="does not match"):
        pw.pull(hub, dest, [name])
    with pytest.raises(SystemExit, match="Not on the Hub"):
        pw.pull(hub, dest, ["nope"])


def test_repo_is_required(runs, monkeypatch):
    monkeypatch.delenv("HF_REPO", raising=False)
    with pytest.raises(SystemExit):
        pw.main(["push", "--runs-dir", runs])


def test_cards_show_the_learning_rate(tmp_path):
    d = str(tmp_path / "runs")
    make_run(d, "vit_small_normal_w1.0_f1.0_e200_lr0.00025_s0", arch="vit_small",
             optimizer="adamw", lr=2.5e-4, weight_decay=0.05, batch_size=128, warmup_epochs=5, drop_path=0.1)
    hub = FakeHub()
    pw.push(hub, d)
    card = hub.files["vit_small_normal_w1.0_f1.0_e200_lr0.00025_s0/README.md"].decode()
    assert "ADAMW at learning rate 0.00025" in card
    assert "| 0.00025 |" in hub.files[pw.CARD].decode()


def test_runs_pushed_before_the_recipe_get_cards_not_weights(runs):
    hub = FakeHub()
    pw.push(hub, runs)
    index = json.loads(hub.files[pw.INDEX])
    for e in index["runs"].values():
        del e["recipe"]  # what an index written before this change looks like
    hub.files[pw.INDEX] = json.dumps(index).encode()

    result = pw.push(hub, runs)
    assert result["pushed"] == [] and len(result["relabelled"]) == 3
    assert not any(p.endswith(WEIGHTS) for p in hub.commits[-1]["paths"])
    assert all("recipe" in e for e in json.loads(hub.files[pw.INDEX])["runs"].values())
    assert pw.push(hub, runs)["pushed"] == []
