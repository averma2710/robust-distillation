"""Report figures. Each fig_* function takes (RunSet, Results) and returns a Figure,
or None when the runs it needs are missing.

Encoding, kept the same in every figure:
  colour  = architecture (ResNet-18 blue, ViT-S orange, teacher grey)
  marker  = trend model (small hollow circle) / normal (hollow square) / KD (filled diamond) /
            KD variant with fewer epochs or less data (hollow diamond)
  line    = normal dashed, KD solid
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from analysis.compute import Results  # noqa: E402
from functools import partial  # noqa: E402

from analysis.robustness import probit  # noqa: E402
from analysis.runs import (ARCH_LABEL, CORRUPTIONS, FAMILIES, SEVERITIES, RunSet,  # noqa: E402
                           pretty_corruption)

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
COLOR = {"resnet18": "#2a78d6", "vit_small": "#eb6834", "teacher": "#52514e"}
TINT = {"resnet18": "#cde2fb", "vit_small": "#fbd9c9"}
NEG, MID, POS = "#e34948", "#f0efec", "#2a78d6"   # diverging: red <- grey -> blue
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

FULL_W, HALF_W = 6.9, 3.4   # inches: two-column and one-column widths
MODE_STYLE = {"normal": dict(ls="--", marker="s", mfc="white"),
              "distill": dict(ls="-", marker="D", mfc=None)}
MODE_NAME = {"normal": "Normal", "distill": "KD"}


def setup_style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.6, "lines.markersize": 5,
        "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
    })


def pct(x):
    return 100 * np.asarray(x, dtype=float)


# ------------------------------------------------------------------ probit axes
_TICKS = [.01, .02, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .98, .99]


def _probit_axis(ax, axis, lo, hi):
    """Axis in probit units, ticks labelled in accuracy %."""
    zlo, zhi = probit(lo), probit(hi)
    ticks = [t for t in _TICKS if zlo <= probit(t) <= zhi]
    setter = ax.set_xlim if axis == "x" else ax.set_ylim
    setter(zlo, zhi)
    (ax.set_xticks if axis == "x" else ax.set_yticks)(probit(ticks))
    (ax.set_xticklabels if axis == "x" else ax.set_yticklabels)([f"{100 * t:g}" for t in ticks])


def _limits(vals, pad=0.08):
    z = probit(vals)
    span = max(z.max() - z.min(), 0.2)
    return (float(np.clip(_inv(z.min() - pad * span), 0.005, 0.99)),
            float(np.clip(_inv(z.max() + pad * span), 0.01, 0.995)))


def _inv(z):
    from scipy.stats import norm
    return norm.cdf(z)


def _scatter_panel(ax, rs, res, arch, metric, bands=("ci",), show_teacher=True, small=False,
                   lims=None):
    """Trend points, fitted line (solid in the fitted range, dashed when extrapolated),
    optional 95% bands ('ci' = confidence band of the line, 'pi' = prediction band for one
    new model), normal and KD seeds, teacher. Returns the KD group ER (or None)."""
    c = COLOR[arch]
    fit = res.fits[metric][arch]
    pts = rs.fit_runs(arch)
    trend, main, kd = rs.select(arch, "trend"), rs.select(arch, "main"), rs.select(arch, "distill")
    kd_var = rs.select(arch, "distill_trend")
    teacher = rs.teacher if show_teacher else None
    shown = pts + kd + kd_var + ([teacher] if teacher else [])
    if lims is None:
        lims = (*_limits([r.clean for r in shown]), *_limits([r.acc(metric) for r in shown]))
    xlo, xhi, ylo, yhi = lims

    grid = _inv(np.linspace(probit(xlo), probit(xhi), 160))
    for kind, alpha in (("pi", 0.07), ("ci", 0.18)):      # wider, lighter band underneath
        if kind in bands:
            lo_b, hi_b = fit.band(grid, kind)
            ax.fill_between(probit(grid), probit(lo_b), probit(hi_b), color=c, alpha=alpha, lw=0)
    yfit = probit(fit.predict(grid))
    inside = (grid >= fit.clean_lo) & (grid <= fit.clean_hi)
    ax.plot(probit(grid), np.where(inside, yfit, np.nan), color=c, lw=1.4)
    ax.plot(probit(grid), np.where(~inside, yfit, np.nan), color=c, lw=1.0, ls=(0, (3, 2)))

    ms = 14 if small else 26
    ax.scatter(probit([r.clean for r in trend]), probit([r.acc(metric) for r in trend]),
               s=ms, facecolor="white", edgecolor=c, lw=1.0, zorder=3)
    ax.scatter(probit([r.clean for r in main]), probit([r.acc(metric) for r in main]),
               s=ms * 1.3, marker="s", facecolor="white", edgecolor=c, lw=1.2, zorder=4)
    ax.scatter(probit([r.clean for r in kd]), probit([r.acc(metric) for r in kd]),
               s=ms * 1.6, marker="D", facecolor=c, edgecolor="white", lw=0.8, zorder=5)
    if kd_var:
        ax.scatter(probit([r.clean for r in kd_var]), probit([r.acc(metric) for r in kd_var]),
                   s=ms * 1.4, marker="D", facecolor="white", edgecolor=c, lw=1.2, zorder=5)
    if teacher:
        ax.scatter(probit(teacher.clean), probit(teacher.acc(metric)), s=ms * 4, marker="*",
                   facecolor=COLOR["teacher"], edgecolor="white", lw=0.6, zorder=5)
        if not small:
            ax.annotate("teacher", (probit(teacher.clean), probit(teacher.acc(metric))),
                        xytext=(-6, 4), textcoords="offset points", ha="right",
                        fontsize=7, color=INK2)
    _probit_axis(ax, "x", xlo, xhi)
    _probit_axis(ax, "y", ylo, yhi)
    return res.er[metric][arch].get("distill")


def fig_er_scatter(rs: RunSet, res: Results, bands=("ci",), annotate=False):
    """F1. Corrupted vs clean accuracy on probit axes, one panel per student architecture.
    bands: () line only, ('ci',) confidence band, ('ci', 'pi') plus prediction band.
    annotate: print the KD group ERs in each panel. Off by default: the headline number is
    the same-recipe pair estimate (table 2), which these per-group values would contradict."""
    if not res.archs:
        return None
    fig, axes = plt.subplots(1, len(res.archs), figsize=(FULL_W, 3.0), squeeze=False)
    for ax, arch in zip(axes[0], res.archs):
        kd = _scatter_panel(ax, rs, res, arch, "overall", bands)
        ax.set_title(f"{ARCH_LABEL[arch]}", color=INK)
        if annotate and kd is not None:
            ax.text(0.97, 0.04, f"KD effective robustness {pct(kd.mean):+.1f} pp",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=INK2)
        in_range = res.er["overall"][arch].get("distill_in_range")
        if annotate and in_range is not None:
            ax.text(0.97, 0.11, f"KD inside the trend range {pct(in_range.mean):+.1f} pp "
                                f"(n={len(in_range.values)})",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=INK2)
        ax.set_xlabel("Clean CIFAR-100 test accuracy (%, probit scale)")
    axes[0][0].set_ylabel("CIFAR-100-C accuracy (%, probit scale)")
    handles = [
        Line2D([], [], ls="", marker="o", mfc="white", mec=INK2, label="trend models (normal)"),
        Line2D([], [], ls="", marker="s", mfc="white", mec=INK2, label="normal, default recipe"),
        Line2D([], [], ls="", marker="D", mfc=INK2, mec="white", label="KD students"),
        *([Line2D([], [], ls="", marker="D", mfc="white", mec=INK2,
                  label="KD, fewer epochs / less data")]
          if any(rs.select(a, "distill_trend") for a in res.archs) else []),
        Line2D([], [], ls="", marker="*", mfc=COLOR["teacher"], mec="white", ms=9,
               label="DINOv2 teacher"),
        Line2D([], [], color=INK2, lw=1.4, label="probit fit (dashed: extrapolated)"),
    ]
    if "ci" in bands:
        handles.append(Patch(facecolor=INK2, alpha=0.25, label="95% confidence band (line)"))
    if "pi" in bands:
        handles.append(Patch(facecolor=INK2, alpha=0.10, label="95% prediction band (one model)"))
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12 - 0.04 * (len(handles) > 6)))
    fig.tight_layout()
    return fig


def fig_er_bars(rs: RunSet, res: Results):
    """F2. Effective robustness of normal vs KD students (mean over seeds)."""
    archs = [a for a in res.archs if res.er["overall"][a]]
    if not archs:
        return None
    fig, ax = plt.subplots(figsize=(HALF_W, 2.6))
    w = 0.34
    for i, arch in enumerate(archs):
        ers = res.er["overall"][arch]
        for j, mode in enumerate(("normal", "distill")):
            g = ers.get(mode)
            if g is None:
                continue
            x = i + (j - 0.5) * (w + 0.04)
            filled = mode == "distill"
            ax.bar(x, pct(g.mean), w, color=COLOR[arch] if filled else TINT[arch],
                   edgecolor=COLOR[arch], lw=1.0, zorder=2)
            ax.annotate(f"{pct(g.mean):+.1f}", (x, pct(g.mean)), xytext=(0, 3 if g.mean >= 0 else -9),
                        textcoords="offset points", ha="center", fontsize=7, color=INK2)
    ax.axhline(0, color=INK2, lw=0.8, zorder=1)
    ax.set_xticks(range(len(archs)))
    ax.set_xticklabels([ARCH_LABEL[a] for a in archs])
    ax.set_ylabel("Effective robustness (pp)")
    ax.set_title("Effective robustness on CIFAR-100-C")
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.2)
    ax.legend(handles=[Patch(facecolor="#f0efec", edgecolor=INK2, label="Normal"),
                       Patch(facecolor=INK2, edgecolor=INK2, label="KD")],
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.tight_layout()
    return fig


def fig_per_corruption_er(rs: RunSet, res: Results):
    """F3. Effective robustness of the KD students per corruption (mean over seeds), drawn as
    bars like F2: one bar per architecture, measured against that corruption's own trend line.
    Corruptions whose trend line fits poorly (R^2 below the threshold) are marked."""
    archs = [a for a in res.archs if "distill" in res.er["overall"][a]]
    if not archs:
        return None
    rows, labels, fam_bounds = [], [], []
    for fam, cs in FAMILIES.items():
        start = len(rows)
        for c in cs:
            rows.append(c)
            labels.append(pretty_corruption(c))
        fam_bounds.append((fam, start, len(rows) - 1))
    rows = ["overall"] + rows
    labels = ["mean (15)"] + labels
    fam_bounds = [(f, s + 1, e + 1) for f, s, e in fam_bounds]

    fig, ax = plt.subplots(figsize=(HALF_W, 4.6))
    bh = 0.36                                               # bar height
    off = {a: ((len(archs) - 1) / 2 - k) * (bh + 0.04) for k, a in enumerate(archs)}  # first on top
    # x range from well-fitting rows only; a poor fit's extreme bar is clipped with an arrow
    good = [pct(res.er[m][a]["distill"].mean) for m in rows for a in archs
            if not res.poor_fit(m, a)] or [-1.0, 1.0]
    xlo, xhi = min(min(np.min(good), 0), -0.5), max(np.max(good), 0.5)
    pad = 0.08 * (xhi - xlo)
    xlo, xhi = xlo - pad, xhi + pad
    clip = lambda v: float(np.clip(v, xlo, xhi))
    any_poor = any_clipped = False
    for i, metric in enumerate(rows):
        y = -i
        poor = [a for a in archs if res.poor_fit(metric, a)]
        if poor:
            ax.axhspan(y - 0.45, y + 0.45, color="#f0efec", lw=0, zorder=0)
        for a in archs:
            m = pct(res.er[metric][a]["distill"].mean)
            yy = y + off[a]
            weak = a in poor
            ax.barh(yy, clip(m), bh, color=TINT[a] if weak else COLOR[a],
                    edgecolor=COLOR[a], lw=0.8, zorder=2)
            if clip(m) != m:
                any_clipped = True
                ax.scatter(clip(m), yy, marker=">" if m > 0 else "<", s=16, color=COLOR[a],
                           zorder=3, clip_on=False)
        if poor:
            labels[i] += " †"
            any_poor = True
    ax.axvline(0, color=INK2, lw=0.8, zorder=1)
    ax.axhline(-0.5, color=MUTED, lw=0.6)
    ax.set_yticks([-i for i in range(len(rows))])
    ax.set_yticklabels(labels)
    ax.get_yticklabels()[0].set_fontweight("bold")
    for fam, s, e in fam_bounds:
        ax.text(1.01, -(s + e) / 2, fam, transform=ax.get_yaxis_transform(), rotation=-90,
                va="center", ha="left", fontsize=7, color=MUTED)
        if s > 1:
            ax.axhline(-s + 0.5, color=GRID, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-len(rows) + 0.4, 0.6)
    ax.set_xlim(xlo, xhi)
    ax.set_xlabel("KD effective robustness (pp, mean of 3 seeds)")
    ax.set_title("Effective robustness by corruption")
    handles = [Patch(facecolor=COLOR[a], edgecolor=COLOR[a], label=ARCH_LABEL[a]) for a in archs]
    if any_poor:   # legend entries only when something on the plot needs them
        note = f"† poor trend fit ($R^2$ < {res.poor_fit_r2:g})" + ("; ▸ clipped" if any_clipped else "")
        handles.append(Patch(facecolor="#f0efec", label=note))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.08), ncol=2)
    fig.tight_layout()
    return fig


def _sev_curve(r):
    return np.array([r.clean] + [r.per_severity[s] for s in SEVERITIES])


def _model_groups(rs, res):
    """(label, color, mode, runs) for teacher + each arch x {normal, KD}."""
    out = []
    for arch in res.archs or ():
        for mode, role in (("normal", "main"), ("distill", "distill")):
            runs = rs.select(arch, role)
            if runs:
                out.append((f"{ARCH_LABEL[arch]} {MODE_NAME[mode]}", COLOR[arch], mode, runs))
    return out


def _plot_group(ax, x, ys, color, mode, label):
    ys = np.asarray(ys)
    m = ys.mean(0)
    st = MODE_STYLE[mode]
    ax.plot(x, m, color=color, ls=st["ls"], marker=st["marker"], ms=4,
            mfc=st["mfc"] or color, mec=color, label=label)
    if len(ys) > 1:
        ax.fill_between(x, ys.min(0), ys.max(0), color=color, alpha=0.12, lw=0)


def fig_severity(rs: RunSet, res: Results):
    """F4. Accuracy vs corruption severity (left) and the same relative to clean (right)."""
    groups = _model_groups(rs, res)
    if not groups:
        return None
    x = np.arange(len(SEVERITIES) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.7))
    t = rs.teacher
    for ax, rel in zip(axes, (False, True)):
        if t is not None:
            y = _sev_curve(t)
            y = y / y[0] if rel else y
            ax.plot(x, pct(y), color=COLOR["teacher"], marker="*", ms=7, lw=1.4,
                    label="DINOv2 teacher")
        for label, color, mode, runs in groups:
            ys = np.array([_sev_curve(r) for r in runs])
            if rel:
                ys = ys / ys[:, :1]
            _plot_group(ax, x, pct(ys), color, mode, label)
        ax.set_xticks(x)
        ax.set_xticklabels(["clean"] + [str(s) for s in SEVERITIES])
        ax.set_xlabel("Corruption severity")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Accuracy (mean of 15 corruptions)")
    axes[1].set_ylabel("Accuracy retained (% of clean)")
    axes[1].set_title("Relative to clean accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout()
    return fig


def fig_teacher_agreement(rs: RunSet, res: Results):
    """F5. How often each student predicts the same class as the teacher, by severity."""
    if not res.agreement:
        return None
    x = np.arange(len(SEVERITIES) + 1)
    fig, ax = plt.subplots(figsize=(HALF_W, 2.6))
    for arch in res.archs:
        for mode in ("normal", "distill"):
            vals = res.agreement.get(arch, {}).get(mode)
            if vals:
                ys = np.array([[v[s] for s in (0,) + SEVERITIES] for v in vals])
                _plot_group(ax, x, pct(ys), COLOR[arch], mode, f"{ARCH_LABEL[arch]} {MODE_NAME[mode]}")
    ax.set_xticks(x)
    ax.set_xticklabels(["clean"] + [str(s) for s in SEVERITIES])
    ax.set_xlabel("Corruption severity")
    ax.set_ylabel("Agreement with teacher (%)")
    ax.set_title("Prediction agreement with the teacher")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ appendix
def fig_per_corruption_fits(rs: RunSet, res: Results):
    """A1. Trend-line fit per corruption (rows = corruption families), both architectures."""
    if not res.archs:
        return None
    ncol = max(len(cs) for cs in FAMILIES.values())
    fig, axes = plt.subplots(len(FAMILIES), ncol, figsize=(FULL_W, 1.75 * len(FAMILIES) + 0.4))
    for r, (fam, cs) in enumerate(FAMILIES.items()):
        for k in range(ncol):
            ax = axes[r][k]
            if k >= len(cs):
                ax.axis("off")
                continue
            c = cs[k]
            shown = [x for a in res.archs for x in rs.fit_runs(a) + rs.select(a, "distill")]
            xlo, xhi = _limits([x.clean for x in shown])
            ylo, yhi = _limits([x.acc(c) for x in shown])
            lines = []
            for a in res.archs:
                _scatter_panel(ax, rs, res, a, c, (), show_teacher=False, small=True,
                               lims=(xlo, xhi, ylo, yhi))
                f = res.fits[c][a]
                lines.append(f"$R^2$ {f.r2:.2f}" + (" †" if res.poor_fit(c, a) else ""))
            ax.set_title(pretty_corruption(c), fontsize=8)
            for j, (a, t) in enumerate(zip(res.archs, lines)):
                ax.text(0.97, 0.05 + 0.12 * j, t, transform=ax.transAxes, ha="right",
                        fontsize=6, color=COLOR[a])
            ax.tick_params(labelsize=6)
    fig.supxlabel("Clean accuracy (%, probit scale)", fontsize=8)
    fig.supylabel("Corrupted accuracy (%, probit scale)", fontsize=8)
    handles = [Line2D([], [], color=COLOR[a], marker="D", label=ARCH_LABEL[a]) for a in res.archs]
    handles += [Line2D([], [], ls="", marker="o", mfc="white", mec=INK2, label="trend models"),
                Line2D([], [], ls="", marker="s", mfc="white", mec=INK2, label="normal, default"),
                Line2D([], [], ls="", marker="D", mfc=INK2, mec="white", label="KD students"),
        *([Line2D([], [], ls="", marker="D", mfc="white", mec=INK2,
                  label="KD, fewer epochs / less data")]
          if any(rs.select(a, "distill_trend") for a in res.archs) else []),
                ]
    if any(res.poor_fit(c, a) for c in CORRUPTIONS for a in res.archs):
        handles.append(Line2D([], [], ls="", label=f"† poor fit ($R^2$ < {res.poor_fit_r2:g})"))
    empty = [axes[r][k] for r, cs in enumerate(FAMILIES.values()) for k in range(len(cs), ncol)]
    if empty:
        empty[0].legend(handles=handles, loc="center")
    else:
        fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    return fig


def fig_training_curves(rs: RunSet, res: Results):
    """A2. Validation accuracy per epoch, main runs (mean over seeds, min-max band)."""
    archs = [a for a in res.archs if rs.select(a, ("main", "distill"))]
    if not archs:
        return None
    fig, axes = plt.subplots(1, len(archs), figsize=(FULL_W, 2.5), squeeze=False, sharey=True)
    for ax, arch in zip(axes[0], archs):
        for mode, role in (("normal", "main"), ("distill", "distill")):
            logs = [r.log() for r in rs.select(arch, role)]
            logs = [lg for lg in logs if lg]
            if not logs:
                continue
            n = min(len(lg) for lg in logs)
            ep = np.array([rec["epoch"] for rec in logs[0][:n]])
            ys = pct([[rec["val_acc"] for rec in lg[:n]] for lg in logs])
            st = MODE_STYLE[mode]
            ax.plot(ep, ys.mean(0), color=COLOR[arch], ls=st["ls"], lw=1.3,
                    label=f"{MODE_NAME[mode]} ({len(logs)} seeds)")
            if len(logs) > 1:
                ax.fill_between(ep, ys.min(0), ys.max(0), color=COLOR[arch], alpha=0.15, lw=0)
        ax.set_title(ARCH_LABEL[arch])
        ax.set_xlabel("Epoch")
        ax.legend(loc="lower right")
    axes[0][0].set_ylabel("Validation accuracy (%)")
    fig.tight_layout()
    return fig


def fig_tuning(rs: RunSet, res: Results):
    """A3. KD grid search (ResNet-18, seed 0): final val accuracy and extra-corruption mean."""
    t = rs.tuning
    if not t or not t.get("candidates"):
        return None
    cands = t["candidates"]
    alphas = sorted({c["alpha"] for c in cands})
    Ts = sorted({c["T"] for c in cands})
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, axes = plt.subplots(1, 2, figsize=(HALF_W * 1.4, 2.0))
    for ax, key, title in zip(axes, ("val_acc", "extra_mean"),
                              ("Val accuracy (%)", "Extra-4 corruption acc. (%)")):
        M = np.full((len(alphas), len(Ts)), np.nan)
        for c in cands:
            M[alphas.index(c["alpha"]), Ts.index(c["T"])] = pct(c[key])
        lo, hi = np.nanmin(M), np.nanmax(M)
        ax.imshow(M, cmap=cmap, vmin=lo - 0.3 * (hi - lo + 1e-9), vmax=hi, aspect="auto")
        for i in range(len(alphas)):
            for j in range(len(Ts)):
                if np.isfinite(M[i, j]):
                    dark = (M[i, j] - lo) / (hi - lo + 1e-9) > 0.55
                    ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=8,
                            color="white" if dark else INK)
        wi, wj = alphas.index(t["best_alpha"]), Ts.index(t["best_T"])
        ax.add_patch(Rectangle((wj - 0.5, wi - 0.5), 1, 1, fill=False, ec=INK, lw=1.6))
        ax.set_xticks(range(len(Ts)))
        ax.set_xticklabels([f"{x:g}" for x in Ts])
        ax.set_yticks(range(len(alphas)))
        ax.set_yticklabels([f"{x:g}" for x in alphas])
        ax.set_xlabel("Temperature T")
        ax.set_ylabel(r"$\alpha$")
        ax.set_title(title, fontsize=8)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("KD tuning (ResNet-18, seed 0; box = selected)", fontsize=8, x=0.02, ha="left",
                 color=INK2)
    fig.tight_layout()
    return fig


FIGURES = {
    # name: (function, part of the main report?)
    # three versions of the same figure; pick one for the report
    "fig1a_effective_robustness_line": (partial(fig_er_scatter, bands=()), True),
    "fig1b_effective_robustness_ci": (partial(fig_er_scatter, bands=("ci",)), True),
    "fig1c_effective_robustness_ci_pi": (partial(fig_er_scatter, bands=("ci", "pi")), True),
    "fig2_effective_robustness_bars": (fig_er_bars, True),
    "fig3_per_corruption_er": (fig_per_corruption_er, True),
    "fig4_accuracy_vs_severity": (fig_severity, True),
    # parked for now (re-enable by uncommenting): 
    # "fig5_teacher_agreement": (fig_teacher_agreement, True),
    "figA1_per_corruption_fits": (fig_per_corruption_fits, False),
    "figA2_training_curves": (fig_training_curves, False),
    "figA3_kd_tuning": (fig_tuning, False),
}
