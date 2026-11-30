"""Effective robustness (Taori et al. 2020; Miller et al. 2021).

For each student architecture we fit an ordinary least-squares line to (clean, corrupted)
accuracy of its from-scratch models on probit axes:
    y = a + b x,   x = probit(clean acc),   y = probit(corrupted acc).
A model's effective robustness (ER) is how far its corrupted accuracy sits above the line,
in accuracy space:  ER = acc_C - Phi(a + b * probit(acc_clean)).
All accuracies are fractions; callers report ER in percentage points (pp).

Uncertainty uses the standard regression formulas on the one sample of n trend models,
with s^2 = RSS / (n - 2) and t = t_{0.975, n-2}:
    confidence band (where the mean line is):  y0 +- t s sqrt(    1/n + (x0 - xbar)^2 / Sxx)
    prediction band (where one new model is):  y0 +- t s sqrt(1 + 1/n + (x0 - xbar)^2 / Sxx)
Bands are computed in probit units and their edges mapped back with Phi (monotone, so the
coverage carries over). Intervals for ER add the seed-to-seed spread of the group.
"""

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from scipy.stats import norm, t as student_t

EPS = 1e-4
LEVEL = 0.95


def probit(p):
    return norm.ppf(np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS))


def inv_probit(z):
    return norm.cdf(z)


@dataclass
class LineFit:
    slope: float
    intercept: float
    r2: float              # in probit space
    n: int
    s: float               # residual std, probit units
    xbar: float
    sxx: float
    clean_lo: float        # range of clean accuracy covered by the fit points
    clean_hi: float

    @property
    def df(self) -> int:
        return self.n - 2

    @property
    def tcrit(self) -> float:
        return float(student_t.ppf(0.5 + LEVEL / 2, self.df))

    def z(self, clean):
        return self.slope * probit(clean) + self.intercept

    def predict(self, clean):
        return inv_probit(self.z(clean))

    def er(self, clean, corrupt):
        return np.asarray(corrupt, dtype=float) - self.predict(clean)

    def se_mean(self, clean):
        """Std. error of the fitted mean line at this clean accuracy (probit units)."""
        x = probit(clean)
        return self.s * np.sqrt(1 / self.n + (x - self.xbar) ** 2 / self.sxx)

    def se_pred(self, clean):
        """Std. error for one new model at this clean accuracy (probit units)."""
        x = probit(clean)
        return self.s * np.sqrt(1 + 1 / self.n + (x - self.xbar) ** 2 / self.sxx)

    def band(self, clean, kind="ci"):
        """95% confidence ('ci') or prediction ('pi') band, as accuracies (lo, hi)."""
        se = self.se_mean(clean) if kind == "ci" else self.se_pred(clean)
        z = self.z(clean)
        return inv_probit(z - self.tcrit * se), inv_probit(z + self.tcrit * se)


def fit_line(clean: Sequence[float], corrupt: Sequence[float]) -> LineFit:
    clean, corrupt = np.asarray(clean, float), np.asarray(corrupt, float)
    n = len(clean)
    if n < 3:
        raise ValueError(f"need >= 3 models for a trend line, got {n}")
    x, y = probit(clean), probit(corrupt)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    rss = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - rss / ss_tot if ss_tot > 0 else float("nan")
    return LineFit(float(slope), float(intercept), r2, n, float(np.sqrt(rss / (n - 2))),
                   float(x.mean()), float(np.sum((x - x.mean()) ** 2)),
                   float(clean.min()), float(clean.max()))


@dataclass
class GroupER:
    """ER of a group of runs (e.g. 3 seeds of ResNet-18 KD) against one line."""
    values: np.ndarray     # per run, fraction
    mean: float            # ER of the group (fraction)
    std: float             # across runs (seeds), fraction
    ci_lo: float           # 95% interval of the group ER (fraction)
    ci_hi: float
    clean_mean: float
    corrupt_mean: float
    # internals, probit units, used for differences between groups
    resid: float = 0.0     # mean residual above the line
    seed_var: float = 0.0  # variance of that mean from seeds alone
    xbar: float = 0.0      # mean probit clean accuracy of the group
    scale: float = 1.0     # d(accuracy) / d(probit) near the group, for converting to pp


def group_er(fit: LineFit, clean, corrupt) -> GroupER:
    """Interval combines (1) uncertainty of the line at the group's clean accuracy and
    (2) seed-to-seed spread of the group's residuals (zero for a single run)."""
    clean, corrupt = np.asarray(clean, float), np.asarray(corrupt, float)
    m = len(clean)
    r = probit(corrupt) - fit.z(clean)                        # residuals, probit units
    rbar = float(r.mean())
    seed_var = float(r.var(ddof=1) / m) if m > 1 else 0.0
    x0 = float(np.mean(clean))
    z0 = float(fit.z(x0))
    se = float(np.sqrt(fit.se_mean(x0) ** 2 + seed_var))
    to_acc = lambda d: float(inv_probit(z0 + d) - inv_probit(z0))
    values = fit.er(clean, corrupt)
    # reported ER = plain average of the seeds' ER; the interval fields are kept for reference
    return GroupER(values, float(values.mean()), float(values.std(ddof=1)) if m > 1 else 0.0,
                   to_acc(rbar - fit.tcrit * se), to_acc(rbar + fit.tcrit * se),
                   x0, float(corrupt.mean()), rbar, seed_var, float(probit(x0)),
                   float(norm.pdf(z0 + rbar)))


def er_difference(fit: LineFit, a: GroupER, b: GroupER):
    """ER(a) - ER(b) for two groups against the SAME line (e.g. KD - normal).
    The intercept cancels; only the slope's uncertainty times the clean-accuracy gap remains:
        var = (xbar_a - xbar_b)^2 s^2 / Sxx + seed_var_a + seed_var_b.
    Returns (estimate, lo, hi, se) in accuracy units (converted with the local slope of Phi)."""
    dx = a.xbar - b.xbar
    se_p = float(np.sqrt(dx ** 2 * fit.s ** 2 / fit.sxx + a.seed_var + b.seed_var))
    scale = (a.scale + b.scale) / 2
    est = a.mean - b.mean
    half = fit.tcrit * se_p * scale
    return est, est - half, est + half, se_p * scale


def independent_difference(d1, d2, df):
    """(est, lo, hi) of d1 - d2 for estimates from different lines (independent)."""
    est = d1[0] - d2[0]
    se = float(np.hypot(d1[3], d2[3]))
    half = float(student_t.ppf(0.5 + LEVEL / 2, df)) * se
    return est, est - half, est + half, se


def teacher_agreement(student_preds: dict, teacher_preds: dict, corruptions: List[str],
                      severities=(1, 2, 3, 4, 5)) -> Dict[int, float]:
    """Fraction of images on which the student predicts the same class as the teacher.
    Key 0 = clean test set; 1..5 = mean over the given corruptions at that severity."""
    out = {0: float(np.mean(student_preds["clean"] == teacher_preds["clean"]))}
    for s in severities:
        out[s] = float(np.mean([np.mean(student_preds[f"{c}_s{s}"] == teacher_preds[f"{c}_s{s}"])
                                for c in corruptions]))
    return out
