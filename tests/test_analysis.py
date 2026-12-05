"""Analysis pipeline on synthetic run folders (same format as train.py / eval.py write)."""

import json
import os

import numpy as np

import analyze
from analysis.robustness import fit_line, probit
from analysis.runs import load_runs
from analysis.synthetic import make_synthetic_runs


def test_fit_recovers_line():
    clean = np.linspace(0.4, 0.8, 8)
    from scipy.stats import norm
    corrupt = norm.cdf(0.9 * probit(clean) - 0.5)
    f = fit_line(clean, corrupt)
    assert abs(f.slope - 0.9) < 1e-6 and abs(f.intercept + 0.5) < 1e-6 and f.r2 > 0.999
    assert np.allclose(f.er(clean, corrupt), 0, atol=1e-9)
    assert np.isclose(f.er([0.6], [f.predict(0.6) + 0.02])[0], 0.02)


def test_end_to_end(tmp_path):
    runs = make_synthetic_runs(str(tmp_path / "runs"), n=300)
    rs = load_runs(runs)
    roles = {r: len(rs.select(role=r)) for r in ("teacher", "main", "distill", "trend", "tune")}
    assert roles == {"teacher": 1, "main": 6, "distill": 6, "trend": 14, "tune": 3}

    out = tmp_path / "results"
    s = analyze.main(["--runs-dir", runs, "--out", str(out), "--formats", "png"])
    figs = sorted(os.listdir(out / "figures"))
    assert len(figs) == 9, figs
    for t in ("table1_main_results", "table2_er_tests", "table3_per_corruption"):
        assert (out / "tables" / f"{t}.csv").exists() and (out / "tables" / f"{t}.tex").exists()
    saved = json.loads((out / "summary.json").read_text())
    assert saved["archs"]["vit_small"]["er_distill"]["mean"] > 0   # synthetic KD bonus
    assert "vit_minus_resnet_er_gain" in s


def test_partial_results(tmp_path):
    """Only some runs finished: figures that need missing runs are skipped, no crash."""
    runs = make_synthetic_runs(str(tmp_path / "runs"), n=200)
    for name in os.listdir(runs):
        if name.startswith("vit_small") or name.startswith("teacher") or "distill" in name:
            m = os.path.join(runs, name, "metrics.json")
            d = json.load(open(m))
            d["train_finished"] = False
            json.dump(d, open(m, "w"))
    os.remove(os.path.join(runs, "tuning_summary.json"))
    s = analyze.main(["--runs-dir", runs, "--out", str(tmp_path / "res"), "--formats", "png"])
    assert list(s["archs"]) == ["resnet18"] and s["skipped_runs"]


def test_one_learning_rate_per_arch(tmp_path):
    """A ViT-S rerun at another learning rate never shares a trend line with the old runs."""
    import shutil
    runs = make_synthetic_runs(str(tmp_path / "runs"), n=200)
    old = "vit_small_normal_w1.0_f1.0_e200_s0"
    new = "vit_small_normal_w1.0_f1.0_e200_lr0.00025_s0"
    shutil.copytree(os.path.join(runs, old), os.path.join(runs, new))
    cfg_p = os.path.join(runs, new, "config.json")
    cfg = json.load(open(cfg_p))
    cfg["lr"] = 2.5e-4
    json.dump(cfg, open(cfg_p, "w"))

    rs = load_runs(runs)                      # default rate: the new run is left out
    assert len(rs.select("vit_small", "main")) == 3
    assert [n for n, _ in rs.skipped] == [new]

    chosen = load_runs(runs, lr={"vit_small": 2.5e-4})        # analyze.py --lr vit_small=2.5e-4
    assert [r.name for r in chosen.select("vit_small", "main")] == [new]
    assert not chosen.select("vit_small", "trend")              # old-rate trend runs left out
    assert len(chosen.select("resnet18", "main")) == 3          # ResNet untouched
    assert chosen.lr["vit_small"] == 2.5e-4


def test_rerun_folder_read_alongside_runs(tmp_path):
    """ResNet-18 from runs/, ViT-S from a separate rerun folder at another learning rate."""
    import shutil
    runs = make_synthetic_runs(str(tmp_path / "runs"), n=200)
    rerun = tmp_path / "runs_vit_lr0.00025"
    rerun.mkdir()
    for name in os.listdir(runs):
        if name.startswith("vit_small"):
            base, seed = name.rsplit("_s", 1)
            new = f"{base}_lr0.00025_s{seed}"
            shutil.copytree(os.path.join(runs, name), rerun / new)
            cfg_p = rerun / new / "config.json"
            cfg = json.load(open(cfg_p))
            cfg["lr"] = 2.5e-4
            json.dump(cfg, open(cfg_p, "w"))
    teacher = next(n for n in os.listdir(runs) if n.startswith("teacher"))
    (rerun / teacher).mkdir()
    (rerun / teacher / "weights.pt").write_bytes(b"")   # copied head only, as in the rerun plan
    shutil.copy(os.path.join(runs, "tuning_summary.json"), rerun)

    rs = load_runs([runs, str(rerun)], lr={"vit_small": 2.5e-4})
    vit = rs.select("vit_small")
    assert vit and all(os.path.dirname(r.path) == str(rerun) for r in vit)
    assert len(rs.select("vit_small", "main")) == 3 and len(rs.select("vit_small", "trend")) == 7
    assert len(rs.select("resnet18", "main")) == 3 and rs.teacher is not None
    assert all("lr 0.001" in why for _, why in rs.skipped)   # only the old ViT-S runs left out

    s = analyze.main(["--runs-dir", runs, str(rerun), "--lr", "vit_small=2.5e-4",
                      "--out", str(tmp_path / "res"), "--formats", "png"])
    assert set(s["archs"]) == {"resnet18", "vit_small"} and s["lr"]["vit_small"] == 2.5e-4


def test_distilled_variants_are_scored_without_extrapolation(tmp_path):
    """A weaker distilled run (fewer epochs) at the main KD setting gets role distill_trend,
    is scored against the line, and counts towards the in-range estimate when its clean
    accuracy lies inside the trend runs' range."""
    import csv
    import shutil

    from analysis.compute import compute

    runs = make_synthetic_runs(str(tmp_path / "runs"), n=200)
    rs = load_runs(runs)
    src = rs.select("resnet18", "distill")[0]
    pts = rs.fit_runs("resnet18")
    lo, hi = min(r.clean for r in pts), max(r.clean for r in pts)

    name = src.name.replace("_e200_", "_e50_")
    dst = os.path.join(runs, name)
    shutil.copytree(src.path, dst)
    for fname, key, value in (("config.json", "epochs", 50), ("metrics.json", "test_acc", (lo + hi) / 2)):
        p = os.path.join(dst, fname)
        d = json.loads(open(p).read())
        d[key] = value
        open(p, "w").write(json.dumps(d))

    rs = load_runs(runs)
    assert [r.name for r in rs.select("resnet18", "distill_trend")] == [name]
    assert rs.select("resnet18", "distill")  # the main distilled runs keep their role
    ers = compute(rs).er["overall"]["resnet18"]
    assert len(ers["distill_trend"].values) == 1
    assert len(ers["distill_in_range"].values) >= 1

    out = tmp_path / "results"
    s = analyze.main(["--runs-dir", runs, "--out", str(out), "--formats", "png"])
    a = s["archs"]["resnet18"]
    assert a["er_distill_trend"]["n"] == 1 and a["er_distill_in_range"]["extrapolated"] is False
    assert "extrapolated" in a["er_distill"] and len(a["fit"]["clean_range"]) == 2
    rows = list(csv.DictReader(open(out / "tables" / "tableA_distilled_runs.csv")))
    assert {r["run"]: r["inside_trend_range"] for r in rows}[name] == "1"


def test_same_recipe_pairs(tmp_path):
    """Each weaker distilled run is paired with the normal run trained the same way (same
    epochs here), both scored against the same line; the default recipe is one more pair."""
    import csv
    import shutil

    from analysis.compute import compute

    runs = make_synthetic_runs(str(tmp_path / "runs"), n=200)
    rs = load_runs(runs)
    src = rs.select("resnet18", "distill")[0]
    pts = rs.fit_runs("resnet18")
    lo, hi = min(r.clean for r in pts), max(r.clean for r in pts)
    dst = os.path.join(runs, src.name.replace("_e200_", "_e50_"))
    shutil.copytree(src.path, dst)
    for fname, key, value in (("config.json", "epochs", 50), ("metrics.json", "test_acc", (lo + hi) / 2)):
        p = os.path.join(dst, fname)
        d = json.loads(open(p).read())
        d[key] = value
        open(p, "w").write(json.dumps(d))

    rs = load_runs(runs)
    res = compute(rs)
    pr = res.pairs["resnet18"]
    assert [r["variant"] for r in pr.rows] == ["default", "50 ep"]
    fit = res.fits["overall"]["resnet18"]
    kd = rs.select("resnet18", "distill_trend")[0]
    normal = [r for r in rs.select("resnet18", "trend") if r.variant == "50 ep"][0]
    want = fit.er([kd.clean], [kd.c_mean])[0] - fit.er([normal.clean], [normal.c_mean])[0]
    assert np.isclose(pr.rows[1]["diff"], want)
    assert np.isclose(pr.mean, np.mean([r["diff"] for r in pr.rows]))
    assert pr.ci_lo < pr.mean < pr.ci_hi
    assert len(res.pairs["vit_small"].rows) == 1          # default pair only: no interval
    assert np.isnan(res.pairs["vit_small"].ci_lo)

    out = tmp_path / "results"
    s = analyze.main(["--runs-dir", runs, "--out", str(out), "--formats", "png"])
    assert s["archs"]["resnet18"]["kd_pairs"]["n"] == 2
    assert s["archs"]["vit_small"]["kd_pairs"]["ci_lo"] is None
    json.loads((out / "summary.json").read_text())       # stays valid JSON (no NaN)
    rows = list(csv.DictReader(open(out / "tables" / "tableA_kd_pairs.csv")))
    assert [(r["arch"], r["variant"]) for r in rows if r["arch"] == "resnet18"] == \
        [("resnet18", "default"), ("resnet18", "50 ep")]
