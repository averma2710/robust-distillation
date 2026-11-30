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
