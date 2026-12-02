"""Training-dynamics plots that show why the from-scratch ViT-S underperforms.

Reads only log.jsonl / config.json / metrics.json in each run folder (never writes there).

  python3 vit_lr_plots.py --runs-dir runs --out results_vit_lr
  python3 vit_lr_plots.py --runs-dir runs runs_vit_lr2.5e-4   # V6 then compares both rates

Figures:
  V1_lr_schedule        warmup + cosine learning-rate schedule (ViT-S vs ResNet-18)
  V2_vit_width_curves   val accuracy and train loss for ViT-S at width 0.25 / 0.5 / 1.0
  V3_learning_speed     LR on top, val-accuracy gain per epoch below: when does each model learn?
  V4_vit_epoch_budget   ViT-S trained for 50/100/200/300 epochs, by epoch and by fraction of training
  V5_seed_spread        normal vs KD, 3 seeds each, ResNet-18 vs ViT-S
  V6_lr_comparison      ViT-S (width 1, seed 0) at every learning rate found in the runs folder

V1-V5 use the runs at the default learning rate (the original recipe).
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from analysis.plots import COLOR, setup_style

GREY = "#8a8985"
WIDTH_COLOR = {0.25: "#f2a27a", 0.5: "#e0703c", 1.0: "#a8431a"}   # light -> dark = narrow -> wide
EPOCH_COLOR = {50: "#f6c3a6", 100: "#f2a27a", 200: "#e0703c", 300: "#a8431a"}


def load(runs_dirs, name):
    """The run called `name` from the first runs folder that has it (None if none does)."""
    dirs = [runs_dirs] if isinstance(runs_dirs, str) else runs_dirs
    path = next((os.path.join(d, name) for d in dirs
                 if os.path.exists(os.path.join(d, name, "log.jsonl"))), None)
    if path is None:
        return None
    with open(os.path.join(path, "log.jsonl")) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    by_epoch = {r["epoch"]: r for r in recs if "epoch" in r and "val_acc" in r}
    recs = [by_epoch[e] for e in sorted(by_epoch)]
    out = {k: np.array([r[k] for r in recs], float) for k in ("epoch", "train_loss", "val_acc", "lr")}
    mp = os.path.join(path, "metrics.json")
    if os.path.exists(mp):
        with open(mp) as f:
            out["test_acc"] = json.load(f).get("test_acc")
    return out


def name(arch, mode="normal", w=1.0, f=1.0, e=200, s=0, kd="a0.5_T2.0"):
    mid = f"_{kd}" if mode == "distill" else ""
    return f"{arch}_{mode}_w{w}_f{f}_e{e}{mid}_s{s}"


def smooth(y, k=9):
    k = max(1, min(k, len(y)))
    pad = np.pad(y, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def shade_high_lr(ax, run, frac=0.5):
    """Grey band over the epochs where LR is above `frac` of its peak."""
    hi = run["lr"] >= frac * run["lr"].max()
    if hi.any():
        ep = run["epoch"][hi]
        ax.axvspan(ep.min(), ep.max(), color="#efeeea", zorder=0, lw=0)


def fig_lr_schedule(runs_dir):
    v, r = load(runs_dir, name("vit_small")), load(runs_dir, name("resnet18"))
    if v is None or r is None:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharex=True)
    for ax, run, arch, title in ((axes[0], v, "vit_small", "ViT-S  (AdamW, peak 1e-3)"),
                                 (axes[1], r, "resnet18", "ResNet-18  (SGD, peak 0.1)")):
        ax.plot(run["epoch"], run["lr"], color=COLOR[arch], lw=2)
        ax.set_title(title, loc="left")
        ax.set_xlabel("epoch")
        ax.set_ylim(0, run["lr"].max() * 1.15)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    axes[0].set_ylabel("learning rate")
    axes[0].annotate("5-epoch warmup", xy=(5, v["lr"].max()), xytext=(30, v["lr"].max() * 1.07),
                     fontsize=8, color=GREY, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    axes[0].annotate("cosine decay to 0", xy=(130, v["lr"][129]), xytext=(135, v["lr"].max() * 0.75),
                     fontsize=8, color=GREY)
    fig.suptitle("Learning-rate schedule: warmup, then cosine decay", x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def fig_width_curves(runs_dir):
    runs = {w: load(runs_dir, name("vit_small", w=w)) for w in (0.25, 0.5, 1.0)}
    runs = {w: r for w, r in runs.items() if r is not None}
    if 1.0 not in runs:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharex=True)
    for ax in axes:
        shade_high_lr(ax, runs[1.0])
    for w, r in runs.items():
        lab = f"width {w:g}" + (f"  (test {100 * r['test_acc']:.1f}%)" if r.get("test_acc") else "")
        axes[0].plot(r["epoch"], 100 * r["val_acc"], color=WIDTH_COLOR[w], lw=2, label=lab)
        axes[1].plot(r["epoch"], r["train_loss"], color=WIDTH_COLOR[w], lw=2, label=f"width {w:g}")
    axes[0].set_ylabel("validation accuracy (%)")
    axes[1].set_ylabel("training loss")
    for ax in axes:
        ax.set_xlabel("epoch")
    axes[0].set_title("Validation accuracy", loc="left")
    axes[1].set_title("Training loss", loc="left")
    axes[0].text(4, axes[0].get_ylim()[1] * 0.96, "grey: LR above half its peak", fontsize=8,
                 color=GREY, va="top")
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    fig.suptitle("ViT-S: the full-width model stalls while the learning rate is high",
                 x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def fig_learning_speed(runs_dir):
    runs = [("ViT-S width 1.0", load(runs_dir, name("vit_small")), WIDTH_COLOR[1.0]),
            ("ViT-S width 0.25", load(runs_dir, name("vit_small", w=0.25)), WIDTH_COLOR[0.25])]
    runs = [x for x in runs if x[1] is not None]
    if not runs:
        return None
    fig, (top, bot) = plt.subplots(2, 1, figsize=(7.5, 5.2), sharex=True,
                                   gridspec_kw=dict(height_ratios=[1, 2]))
    v = runs[0][1]
    top.plot(v["epoch"], v["lr"] / v["lr"].max(), color=GREY, lw=2)
    top.set_ylabel("LR / peak LR")
    top.set_ylim(0, 1.1)
    top.set_title("Learning rate (same shape for every run)", loc="left")
    for lab, r, c in runs:
        gain = np.diff(np.concatenate([[0.0], 100 * r["val_acc"]]))
        bot.plot(r["epoch"][1:], smooth(gain)[1:], color=c, lw=2, label=lab)
    bot.axhline(0, color=GREY, lw=0.8)
    bot.set_ylabel("val-accuracy gain per epoch\n(pp, 9-epoch average)")
    bot.set_xlabel("epoch")
    bot.set_title("How fast each model is learning", loc="left")
    bot.legend(frameon=False, fontsize=8)
    bot.set_ylim(-0.3, 1.6)
    bot.axvspan(5, 40, color="#efeeea", zorder=0, lw=0)
    bot.text(7, 1.5, "epochs 5-40: LR at its peak", fontsize=8, color=GREY, va="top")
    fig.suptitle("At peak LR the full-width ViT-S gains less per epoch than the narrow one",
                 x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def fig_epoch_budget(runs_dir):
    runs = {e: load(runs_dir, name("vit_small", e=e)) for e in (50, 100, 200, 300)}
    runs = {e: r for e, r in runs.items() if r is not None}
    if len(runs) < 2:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for e, r in runs.items():
        lab = f"{e} epochs" + (f"  (test {100 * r['test_acc']:.1f}%)" if r.get("test_acc") else "")
        axes[0].plot(r["epoch"], 100 * r["val_acc"], color=EPOCH_COLOR[e], lw=2, label=lab)
        axes[1].plot(r["epoch"] / e, 100 * r["val_acc"], color=EPOCH_COLOR[e], lw=2)
    axes[0].set_xlabel("epoch")
    axes[1].set_xlabel("fraction of training done")
    axes[0].set_ylabel("validation accuracy (%)")
    axes[0].set_title("By epoch", loc="left")
    axes[1].set_title("By fraction of the schedule", loc="left")
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    fig.suptitle("ViT-S: at the same epoch, shorter runs (whose LR has already dropped) are ahead",
                 x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def fig_seed_spread(runs_dir):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    any_run = False
    for ax, arch, title in ((axes[0], "resnet18", "ResNet-18"), (axes[1], "vit_small", "ViT-S")):
        for mode, ls in (("normal", "--"), ("distill", "-")):
            for s in (0, 1, 2):
                r = load(runs_dir, name(arch, mode=mode, s=s))
                if r is None:
                    continue
                any_run = True
                ax.plot(r["epoch"], 100 * r["val_acc"], color=COLOR[arch], ls=ls, lw=1.4,
                        alpha=1.0 if mode == "distill" else 0.6,
                        label=("KD" if mode == "distill" else "normal") if s == 0 else None)
        ax.set_title(title, loc="left")
        ax.set_xlabel("epoch")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0].set_ylabel("validation accuracy (%)")
    if not any_run:
        plt.close(fig)
        return None
    fig.suptitle("Three seeds each: ViT-S runs spread out more than ResNet-18 runs",
                 x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def _default_recipe_runs(runs_dirs, arch, mode="normal", seed=0):
    """lr -> run for the default recipe (width 1, all data, default epochs) at every learning rate found."""
    from utils.optim import RECIPES
    out = {}
    found = [(rd, d) for rd in runs_dirs if os.path.isdir(rd) for d in sorted(os.listdir(rd))]
    for runs_dir, d in found:
        cp = os.path.join(runs_dir, d, "config.json")
        if not os.path.exists(cp):
            continue
        with open(cp) as f:
            c = json.load(f)
        if (c.get("arch") == arch and c.get("mode") == mode and int(c.get("seed", -1)) == seed
                and float(c.get("width", 1)) == 1.0 and float(c.get("data_frac", 1)) == 1.0
                and c.get("depth") is None and int(c.get("epochs", 0)) == RECIPES[arch]["epochs"]):
            r = load(runs_dir, d)
            if r is not None:
                out.setdefault(float(c.get("lr", RECIPES[arch]["lr"])), r)
    return out


def fig_lr_comparison(runs_dir):
    runs = _default_recipe_runs(runs_dir, "vit_small")
    if len(runs) < 2:
        return None  # only one learning rate so far: nothing to compare
    ramp = ["#a8431a", "#e0703c", "#f2a27a", "#f6c3a6"]          # dark = highest LR
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharex=True)
    for i, (lr, r) in enumerate(sorted(runs.items(), reverse=True)):
        c = ramp[min(i, len(ramp) - 1)]
        lab = f"lr {lr:g}" + (f"  (test {100 * r['test_acc']:.1f}%)" if r.get("test_acc") else "")
        axes[0].plot(r["epoch"], 100 * r["val_acc"], color=c, lw=2, label=lab)
        axes[1].plot(r["epoch"], r["train_loss"], color=c, lw=2)
    axes[0].set_ylabel("validation accuracy (%)")
    axes[1].set_ylabel("training loss")
    axes[0].set_title("Validation accuracy", loc="left")
    axes[1].set_title("Training loss", loc="left")
    for ax in axes:
        ax.set_xlabel("epoch")
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    fig.suptitle("ViT-S (width 1, seed 0) at each learning rate tried", x=0.02, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    return fig


FIGURES = {
    "V1_lr_schedule": fig_lr_schedule,
    "V2_vit_width_curves": fig_width_curves,
    "V3_learning_speed": fig_learning_speed,
    "V4_vit_epoch_budget": fig_epoch_budget,
    "V5_seed_spread": fig_seed_spread,
    "V6_lr_comparison": fig_lr_comparison,
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", nargs="+", default=["runs"],
                   help="one or more runs folders, e.g. runs runs_vit_lr2.5e-4")
    p.add_argument("--out", default="results_vit_lr")
    p.add_argument("--formats", nargs="+", default=["png", "pdf"])
    args = p.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    setup_style()
    for fname, fn in FIGURES.items():
        fig = fn(args.runs_dir)
        if fig is None:
            print(f"[skip] {fname}: runs missing")
            continue
        for ext in args.formats:
            fig.savefig(os.path.join(args.out, f"{fname}.{ext}"))
        plt.close(fig)
        print(f"[fig]  {os.path.join(args.out, fname)}")


if __name__ == "__main__":
    main()
