"""Report tables (CSV with full precision + LaTeX booktabs for the write-up) and summary.json."""

import csv
import os

import numpy as np

from analysis.compute import METRICS, Results
from analysis.runs import ARCH_LABEL, CORRUPTIONS, FAMILIES, SEVERITIES, RunSet, pretty_corruption


def _p(x, d=1):
    return f"{100 * x:.{d}f}"


def _pm(vals, d=1):
    vals = np.asarray(vals, float)
    if len(vals) < 2:
        return _p(vals.mean(), d)
    return f"{100 * vals.mean():.{d}f} ± {100 * vals.std(ddof=1):.{d}f}"


def _s(x, d=1):
    return f"{100 * x:+.{d}f}"


def _ci(lo, hi, d=1):
    return f"[{100 * lo:+.{d}f}, {100 * hi:+.{d}f}]"


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_latex(path, header, rows, caption, label, align=None):
    esc = lambda s: str(s).replace("%", r"\%").replace("±", r"$\pm$").replace("†", r"$^\dagger$") \
        .replace("_", r"\_").replace("−", "$-$").replace("²", "$^2$").replace("Δ", r"$\Delta$")
    align = align or "l" + "r" * (len(header) - 1)
    lines = [r"\begin{table}[t]", r"\centering", r"\small", rf"\begin{{tabular}}{{{align}}}",
             r"\toprule", " & ".join(esc(h) for h in header) + r" \\", r"\midrule"]
    lines += [" & ".join(esc(c) for c in row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
              r"\end{table}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main_results(rs: RunSet, res: Results, out):
    """T1: clean acc, CIFAR-100-C acc and effective robustness per model (mean ± std over seeds)."""
    header = ["Model", "Seeds", "Clean acc. (%)", "CIFAR-100-C acc. (%)", "ER (pp)"]
    rows, raw = [], []
    t = rs.teacher
    if t is not None:
        rows.append(["DINOv2 ViT-B/14 teacher", "1", _p(t.clean), _p(t.c_mean), "–"])
        raw.append(["teacher", "teacher", 1, t.clean, 0, t.c_mean, 0, "", ""])
    for arch in res.archs:
        for mode, role in (("normal", "main"), ("distill", "distill")):
            runs = rs.select(arch, role)
            if not runs:
                continue
            g = res.er["overall"][arch].get(mode)
            name = f"{ARCH_LABEL[arch]} {'KD' if mode == 'distill' else 'normal'}"
            rows.append([name, str(len(runs)), _pm([r.clean for r in runs]),
                         _pm([r.c_mean for r in runs]),
                         f"{100 * g.mean:+.2f} ± {100 * g.std:.2f}"])
            c, k = np.array([r.clean for r in runs]), np.array([r.c_mean for r in runs])
            raw.append([arch, mode, len(runs), c.mean(), c.std(ddof=1) if len(c) > 1 else 0,
                        k.mean(), k.std(ddof=1) if len(k) > 1 else 0, g.mean, g.std])
    write_csv(os.path.join(out, "table1_main_results.csv"),
              ["arch", "mode", "n_seeds", "clean_mean", "clean_std", "c_mean", "c_std",
               "er_mean", "er_std"], raw)
    write_latex(os.path.join(out, "table1_main_results.tex"), header, rows,
                "Clean and CIFAR-100-C accuracy (mean $\\pm$ std over seeds) and effective robustness "
                "(ER, mean $\\pm$ std over seeds) against each architecture's probit trend line of "
                "from-scratch models.", "tab:main")
    return rows


def er_tests(rs: RunSet, res: Results, out):
    """T2: the comparisons that answer the research question (overall CIFAR-100-C)."""
    rows = []
    for arch in res.archs:
        ers = res.er["overall"][arch]
        if "distill" in ers:
            g = ers["distill"]
            rows.append([f"ER of {ARCH_LABEL[arch]} KD", g.mean, g.std])
        if "distill_in_range" in ers:
            g = ers["distill_in_range"]
            rows.append([f"ER of {ARCH_LABEL[arch]} KD, runs inside the trend range (n={len(g.values)})",
                         g.mean, g.std if len(g.values) > 1 else None])
        if arch in res.delta.get("overall", {}):
            d = res.delta["overall"][arch]
            rows.append([f"ER gain from KD, {ARCH_LABEL[arch]} (KD − normal)", d[0], None])
        if arch in res.pairs:
            pr = res.pairs[arch]
            ci = f", 95% CI {_s(pr.ci_lo, 2)} to {_s(pr.ci_hi, 2)}" if np.isfinite(pr.ci_lo) else ""
            rows.append([f"ER gain from KD, {ARCH_LABEL[arch]}, same-recipe pairs "
                         f"(n={len(pr.rows)}, {pr.n_positive} positive{ci})", pr.mean, None])
    if "overall" in res.gap:
        g = res.gap["overall"]
        rows.append(["ViT-S gain − ResNet-18 gain", g[0], None])
    for arch in res.archs:
        t = res.er["overall"][arch].get("teacher")
        if t is not None:
            rows.append([f"Teacher ER vs {ARCH_LABEL[arch]} line (extrapolated)", t.mean, None])
    write_csv(os.path.join(out, "table2_er_tests.csv"), ["quantity", "mean", "std_over_seeds"], [[q, m, "" if s is None else s] for q, m, s in rows])
    write_latex(os.path.join(out, "table2_er_tests.tex"),
                ["Quantity", "Estimate (pp)"],
                [[q, _s(m, 2) + ("" if s is None else f" ± {100 * s:.2f}")] for q, m, s in rows],
                "Effective-robustness comparisons on CIFAR-100-C (mean of 15 corruptions). "
                "Seed-averaged estimates; ± is the std over seeds.", "tab:er_tests", "lr")
    return rows


def per_corruption(rs: RunSet, res: Results, out):
    """T3: per corruption, for each arch: fit R², KD accuracy gain, ER of KD, ER gain from KD."""
    raw, tex = [], []
    for fam, cs in FAMILIES.items():
        for c in cs:
            texrow = [pretty_corruption(c)]
            for arch in res.archs:
                f = res.fits[c][arch]
                ers = res.er[c][arch]
                n, kd = ers.get("normal"), ers.get("distill")
                d = res.delta.get(c, {}).get(arch)
                poor = res.poor_fit(c, arch)
                raw.append([c, fam, arch, f.slope, f.intercept, f.r2, int(poor),
                            n.corrupt_mean if n else "", kd.corrupt_mean if kd else "",
                            kd.mean if kd else "", kd.std if kd else "", d[0] if d else ""])
                texrow += [f"{f.r2:.2f}" + ("†" if poor else ""),
                           _s(kd.corrupt_mean - n.corrupt_mean) if (n and kd) else "–",
                           _s(kd.mean) if kd else "–", _s(d[0]) if d else "–"]
            tex.append(texrow)
    write_csv(os.path.join(out, "table3_per_corruption.csv"),
              ["corruption", "family", "arch", "slope", "intercept", "r2", "poor_fit",
               "acc_normal", "acc_kd", "er_kd", "er_kd_std", "er_gain"], raw)
    header = ["Corruption"]
    for arch in res.archs:
        a = ARCH_LABEL[arch]
        header += [f"{a} R²", f"{a} ΔAcc", f"{a} ER", f"{a} ΔER"]
    write_latex(os.path.join(out, "table3_per_corruption.tex"), header, tex,
                "Per-corruption results (pp). R²: probit trend-line fit; ΔAcc: KD minus normal "
                "accuracy; ER: effective robustness of the KD student; ΔER: KD minus normal ER. "
                f"† marks fits with $R^2 < {res.poor_fit_r2:g}$, whose ER should be read with care.",
                "tab:per_corruption")


def trend_tables(rs: RunSet, res: Results, out):
    """T4 (appendix): every model on the trend lines, and the fitted line parameters."""
    rows = []
    for arch in res.archs:
        for r in rs.fit_runs(arch):
            rows.append([r.name, arch, r.role, r.variant, r.seed, r.clean, r.c_mean])
    write_csv(os.path.join(out, "tableA_trend_models.csv"),
              ["run", "arch", "role", "variant", "seed", "clean", "c_mean"], rows)
    write_latex(os.path.join(out, "tableA_trend_models.tex"),
                ["Architecture", "Variant", "Seed", "Clean (%)", "CIFAR-100-C (%)"],
                [[ARCH_LABEL[a], v, str(s), _p(c), _p(k)] for _, a, _, v, s, c, k in rows],
                "From-scratch models used to fit each architecture's trend line.",
                "tab:trend_models", "llrrr")
    fits = [[m, a, f.slope, f.intercept, f.r2, f.n, f.clean_lo, f.clean_hi]
            for m in METRICS for a, f in res.fits.get(m, {}).items()]
    write_csv(os.path.join(out, "tableA_trend_fits.csv"),
              ["metric", "arch", "slope", "intercept", "r2_probit", "n", "clean_lo", "clean_hi"], fits)


def distilled_runs_table(rs: RunSet, res: Results, out):
    """TA (appendix): every distilled run at the main KD setting, its ER against its
    architecture's line, and whether its clean accuracy lies inside the trend runs' range."""
    rows = []
    for arch in res.archs:
        fit = res.fits["overall"][arch]
        for r in rs.select(arch, ("distill", "distill_trend")):
            er = float(fit.er([r.clean], [r.c_mean])[0])
            rows.append([r.name, arch, r.role, r.variant, r.seed, r.clean, r.c_mean, er,
                         int(fit.clean_lo <= r.clean <= fit.clean_hi)])
    write_csv(os.path.join(out, "tableA_distilled_runs.csv"),
              ["run", "arch", "role", "variant", "seed", "clean", "c_mean", "er", "inside_trend_range"],
              rows)


def kd_pairs_table(rs: RunSet, res: Results, out):
    """TA (appendix): same-recipe pairs, each distilled run against the normal run trained the
    same way, both scored against the architecture's line (see compute.PairResult)."""
    rows = [[arch, r["variant"], r["clean_distill"], r["clean_normal"], r["er_distill"],
             r["er_normal"], r["diff"]]
            for arch in res.archs if arch in res.pairs for r in res.pairs[arch].rows]
    write_csv(os.path.join(out, "tableA_kd_pairs.csv"),
              ["arch", "variant", "clean_kd", "clean_normal", "er_kd", "er_normal", "er_gain"], rows)


def severity_table(rs: RunSet, res: Results, out):
    rows = []
    groups = [("teacher", "teacher", [rs.teacher] if rs.teacher else [])]
    groups += [(a, m, rs.select(a, role)) for a in res.archs
               for m, role in (("normal", "main"), ("distill", "distill"))]
    for arch, mode, runs in groups:
        if runs:
            rows.append([arch, mode, len(runs), np.mean([r.clean for r in runs])]
                        + [np.mean([r.per_severity[s] for r in runs]) for s in SEVERITIES])
    write_csv(os.path.join(out, "tableA_severity.csv"),
              ["arch", "mode", "n", "clean"] + [f"s{s}" for s in SEVERITIES], rows)


def summary(rs: RunSet, res: Results):
    """Machine-readable headline numbers (also printed by analyze.py)."""
    s = {"lr": dict(rs.lr),
         "kd_setting": {"alpha": rs.kd_setting[0], "T": rs.kd_setting[1]} if rs.kd_setting else None,
         "n_runs": {role: len(rs.select(role=role))
                    for role in ("teacher", "main", "distill", "distill_trend", "trend", "tune")},
         "skipped_runs": [{"run": n, "reason": why} for n, why in rs.skipped],
         "poor_fit_r2_threshold": res.poor_fit_r2,
         "archs": {}}
    if rs.teacher:
        s["teacher"] = {"clean": rs.teacher.clean, "c_mean": rs.teacher.c_mean}
    for arch in res.archs:
        f = res.fits["overall"][arch]
        d = {"fit": {"slope": f.slope, "intercept": f.intercept, "r2": f.r2, "n": f.n,
                     "clean_range": [f.clean_lo, f.clean_hi]}}
        for g, e in res.er["overall"][arch].items():
            d[f"er_{g}"] = {"mean": e.mean, "std": e.std, "n": len(e.values),
                            "clean": e.clean_mean, "c_mean": e.corrupt_mean,
                            # group's mean clean accuracy outside the trend runs' range: its ER
                            # rests on extending the line beyond its data
                            "extrapolated": not (f.clean_lo <= e.clean_mean <= f.clean_hi)}
        if arch in res.delta.get("overall", {}):
            dl = res.delta["overall"][arch]
            d["er_gain_from_kd"] = {"mean": dl[0]}
        if arch in res.pairs:
            pr = res.pairs[arch]
            fin = lambda x: float(x) if np.isfinite(x) else None
            d["kd_pairs"] = {"mean": pr.mean, "ci_lo": fin(pr.ci_lo), "ci_hi": fin(pr.ci_hi),
                             "n": len(pr.rows), "n_positive": pr.n_positive,
                             "variants": [r["variant"] for r in pr.rows]}
        d["poor_fit_corruptions"] = [c for c in CORRUPTIONS if res.poor_fit(c, arch)]
        s["archs"][arch] = d
    if "overall" in res.gap:
        g = res.gap["overall"]
        s["vit_minus_resnet_er_gain"] = {"mean": g[0]}
    return s


def write_all(rs, res, out):
    os.makedirs(out, exist_ok=True)
    if res.archs:
        main_results(rs, res, out)
        er_tests(rs, res, out)
        per_corruption(rs, res, out)
        trend_tables(rs, res, out)
        distilled_runs_table(rs, res, out)
        kd_pairs_table(rs, res, out)
        severity_table(rs, res, out)
