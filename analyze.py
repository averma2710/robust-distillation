"""Figures and tables for the report, from finished run folders.

  python analyze.py                          # reads runs/, writes results/
  python analyze.py --runs-dir runs --out results --formats pdf png
  python analyze.py --demo                   # synthetic runs -> results_demo/ (preview only)
  python analyze.py --runs-dir runs runs_vit_lr2.5e-4 --lr vit_small=2.5e-4
                                             # ResNet from runs/, ViT-S rerun at lr 2.5e-4

Reads only config.json, metrics.json, log.jsonl and preds.npz (+ runs/tuning_summary.json).
One learning rate per student is analysed: --lr if given, else the recipe default. Runs at
other rates are listed as skipped.

Outputs:
  <out>/figures/fig1a-c..fig4  main report figures (fig1a/b/c: line / +CI / +CI+PI)      figA1..A3  appendix figures
  <out>/tables/table1..3      CSV + LaTeX              tableA_*   appendix CSV / LaTeX
  <out>/summary.json          headline numbers, skipped runs, poorly fitting corruptions
"""

import argparse
import json
import os

import matplotlib.pyplot as plt

from analysis import plots, tables
from analysis.compute import compute
from analysis.runs import ARCH_LABEL, STUDENT_ARCHS, load_runs


def print_summary(s):
    pp = lambda x: f"{100 * x:+.2f} pp"
    print("\n================ summary ================")
    print("runs per role:", s["n_runs"])
    if s["skipped_runs"]:
        print(f"skipped {len(s['skipped_runs'])} folders:")
        for r in s["skipped_runs"]:
            print(f"   {r['run']}: {r['reason']}")
    if s.get("lr"):
        print("learning rate analysed:", ", ".join(f"{ARCH_LABEL[a]} {v:g}" for a, v in s["lr"].items()))
    if s.get("kd_setting"):
        print(f"main KD setting: alpha={s['kd_setting']['alpha']} T={s['kd_setting']['T']}")
    if "teacher" in s:
        t = s["teacher"]
        print(f"teacher: clean {100 * t['clean']:.1f}%  CIFAR-100-C {100 * t['c_mean']:.1f}%")
    for arch, d in s["archs"].items():
        f = d["fit"]
        print(f"\n{ARCH_LABEL[arch]}: trend fit n={f['n']}  R^2={f['r2']:.3f}")
        for g in ("normal", "distill", "distill_trend", "distill_in_range", "teacher"):
            e = d.get(f"er_{g}")
            if e:
                print(f"   ER {g:16s} {pp(e['mean'])} ± {100 * e['std']:.2f}   "
                      f"(n={e['n']}, clean {100 * e['clean']:.1f}%, C {100 * e['c_mean']:.1f}%)"
                      + ("  [extrapolated]" if e["extrapolated"] else ""))
        if "er_gain_from_kd" in d:
            g = d["er_gain_from_kd"]
            print(f"   ER gain from KD  {pp(g['mean'])}")
        if "kd_pairs" in d:
            g = d["kd_pairs"]
            ci = f" [{pp(g['ci_lo'])}, {pp(g['ci_hi'])}]" if g["ci_lo"] is not None else ""
            print(f"   ER gain from KD, same-recipe pairs  {pp(g['mean'])}{ci}  "
                  f"(n={g['n']}, {g['n_positive']} positive)")
        if d["poor_fit_corruptions"]:
            print(f"   poor fits (R^2 < {s['poor_fit_r2_threshold']}): "
                  f"{', '.join(d['poor_fit_corruptions'])}")
    if "vit_minus_resnet_er_gain" in s:
        g = s["vit_minus_resnet_er_gain"]
        print(f"\nViT-S gain - ResNet-18 gain: {pp(g['mean'])}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", nargs="+", default=["runs"],
                   help="one or more runs folders, e.g. runs runs_vit_lr2.5e-4 (a run name found "
                        "in several is read from the first)")
    p.add_argument("--out", default=None, help="default: results/ (results_demo/ with --demo)")
    p.add_argument("--formats", nargs="+", default=["pdf", "png"])
    p.add_argument("--poor-fit-r2", type=float, default=0.8,
                   help="flag corruptions whose trend line has probit R^2 below this")
    p.add_argument("--only", nargs="+", default=None, help="only these figure names")
    p.add_argument("--demo", action="store_true", help="analyse synthetic runs (NOT real results)")
    p.add_argument("--lr", nargs="+", default=[], metavar="ARCH=RATE",
                   help="learning rate to analyse per student, e.g. vit_small=2.5e-4 "
                        "(default: the recipe default in utils/optim.py)")
    args = p.parse_args(argv)
    lr = {}
    for item in args.lr:
        arch, sep, val = item.partition("=")
        if not sep or arch not in STUDENT_ARCHS:
            p.error(f"--lr expects ARCH=RATE with ARCH in {', '.join(STUDENT_ARCHS)}; got {item!r}")
        lr[arch] = float(val)

    out = args.out or ("results_demo" if args.demo else "results")
    runs_dir = args.runs_dir
    if args.demo:
        from analysis.synthetic import make_synthetic_runs
        runs_dir = [os.path.join(out, "synthetic_runs")]
        if not os.path.exists(os.path.join(runs_dir[0], "tuning_summary.json")):
            print(f"writing synthetic runs to {runs_dir[0]} ...")
            make_synthetic_runs(runs_dir[0])

    rs = load_runs(runs_dir, lr=lr)
    res = compute(rs, poor_fit_r2=args.poor_fit_r2)

    fig_dir, tab_dir = os.path.join(out, "figures"), os.path.join(out, "tables")
    os.makedirs(fig_dir, exist_ok=True)
    plots.setup_style()
    for name, (fn, _) in plots.FIGURES.items():
        if args.only and name not in args.only:
            continue
        fig = fn(rs, res)
        if fig is None:
            print(f"[skip] {name}: the runs it needs are missing")
            continue
        for ext in args.formats:
            fig.savefig(os.path.join(fig_dir, f"{name}.{ext}"))
        plt.close(fig)
        print(f"[fig]  {os.path.join(fig_dir, name)}.{{{','.join(args.formats)}}}")

    tables.write_all(rs, res, tab_dir)
    s = tables.summary(rs, res)
    if args.demo:
        s["WARNING"] = "synthetic demo data, not real results"
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(s, f, indent=2)
    print(f"[tab]  {tab_dir}/   [json] {os.path.join(out, 'summary.json')}")
    print_summary(s)
    return s


if __name__ == "__main__":
    main()
