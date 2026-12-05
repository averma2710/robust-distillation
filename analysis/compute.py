"""All numbers behind the figures and tables, computed once from a RunSet."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy.stats import t as student_t

from analysis.robustness import (LEVEL, GroupER, LineFit, er_difference, fit_line, group_er,
                                 independent_difference, teacher_agreement)
from analysis.runs import CORRUPTIONS, SEVERITIES, STUDENT_ARCHS, RunSet

METRICS = ("overall",) + CORRUPTIONS


@dataclass
class PairResult:
    """ER gain from KD on same-recipe pairs: each distilled run minus the normal run trained
    the same way (same width, depth, data fraction and epochs), both scored against the same
    line; the default recipe counts as one pair (means over its seeds). Both runs of a pair lie
    inside the line's data (when the distilled one does), and the training setting's own effect
    on the line cancels. The interval is a t-interval over pairs; it ignores the line's own
    uncertainty, which mostly cancels within a pair."""
    rows: List[dict]        # variant, clean_distill, clean_normal, er_distill, er_normal, diff
    mean: float
    ci_lo: float            # nan with a single pair
    ci_hi: float
    n_positive: int


def kd_pairs(rs: RunSet, fit: LineFit, arch: str) -> Optional[PairResult]:
    er = lambda r: float(fit.er([r.clean], [r.c_mean])[0])
    rows = []
    kd, nm = rs.select(arch, "distill"), rs.select(arch, "main")
    if kd and nm:
        rows.append(dict(variant="default",
                         clean_distill=float(np.mean([r.clean for r in kd])),
                         clean_normal=float(np.mean([r.clean for r in nm])),
                         er_distill=float(np.mean([er(r) for r in kd])),
                         er_normal=float(np.mean([er(r) for r in nm]))))
    key = lambda r: (r.width, r.depth, r.data_frac, r.epochs)
    normals = {key(r): r for r in rs.select(arch, "trend")}
    for r in rs.select(arch, "distill_trend"):
        m = normals.get(key(r))
        if m is not None:
            rows.append(dict(variant=r.variant, clean_distill=r.clean, clean_normal=m.clean,
                             er_distill=er(r), er_normal=er(m)))
    if not rows:
        return None
    for row in rows:
        row["diff"] = row["er_distill"] - row["er_normal"]
    d = np.array([row["diff"] for row in rows])
    half = (float(student_t.ppf(0.5 + LEVEL / 2, len(d) - 1)) * d.std(ddof=1) / np.sqrt(len(d))
            if len(d) > 1 else float("nan"))
    return PairResult(rows, float(d.mean()), float(d.mean() - half), float(d.mean() + half),
                      int((d > 0).sum()))


@dataclass
class Results:
    fits: Dict[str, Dict[str, LineFit]] = field(default_factory=dict)          # metric -> arch
    # metric -> arch -> group; groups: normal, distill, teacher, distill_trend (weaker distilled
    # variants) and distill_in_range (distilled runs inside the trend runs' clean range)
    er: Dict[str, Dict[str, Dict[str, GroupER]]] = field(default_factory=dict)
    delta: Dict[str, Dict[str, tuple]] = field(default_factory=dict)  # metric -> arch -> (est, lo, hi, se)
    gap: Dict[str, tuple] = field(default_factory=dict)               # metric -> (est, lo, hi, se)
    agreement: Dict[str, Dict[str, list]] = field(default_factory=dict)  # arch -> mode -> [per-seed]
    pairs: Dict[str, PairResult] = field(default_factory=dict)  # arch -> same-recipe pairs (overall)
    archs: tuple = ()
    poor_fit_r2: float = 0.8

    def poor_fit(self, metric: str, arch: str) -> bool:
        f = self.fits.get(metric, {}).get(arch)
        return f is None or not np.isfinite(f.r2) or f.r2 < self.poor_fit_r2


def compute(rs: RunSet, poor_fit_r2: float = 0.8, agreement: bool = False) -> Results:
    res = Results(poor_fit_r2=poor_fit_r2)
    teacher = rs.teacher
    archs = []
    for arch in STUDENT_ARCHS:
        pts = rs.fit_runs(arch)
        if len(pts) < 3:
            print(f"WARNING: {arch}: only {len(pts)} normal runs, need >= 3 for a trend line; "
                  f"skipping this architecture")
            continue
        archs.append(arch)
        groups_runs = {"normal": rs.select(arch, "main"), "distill": rs.select(arch, "distill")}
        if teacher is not None:
            groups_runs["teacher"] = [teacher]
        # Weaker distilled variants, and every distilled run whose clean accuracy lies inside
        # the trend runs' range: the ER of the latter needs no extrapolation of the line.
        lo, hi = min(r.clean for r in pts), max(r.clean for r in pts)
        groups_runs["distill_trend"] = rs.select(arch, "distill_trend")
        groups_runs["distill_in_range"] = [r for r in rs.select(arch, ("distill", "distill_trend"))
                                           if lo <= r.clean <= hi]
        for metric in METRICS:
            fit = fit_line([r.clean for r in pts], [r.acc(metric) for r in pts])
            res.fits.setdefault(metric, {})[arch] = fit
            ers = {g: group_er(fit, [r.clean for r in runs], [r.acc(metric) for r in runs])
                   for g, runs in groups_runs.items() if runs}
            res.er.setdefault(metric, {})[arch] = ers
            if "normal" in ers and "distill" in ers:
                res.delta.setdefault(metric, {})[arch] = er_difference(
                    fit, ers["distill"], ers["normal"])
        pairs = kd_pairs(rs, res.fits["overall"][arch], arch)
        if pairs is not None:
            res.pairs[arch] = pairs

    res.archs = tuple(archs)
    if all(a in res.delta.get("overall", {}) for a in STUDENT_ARCHS):
        df = min(res.fits["overall"][a].df for a in STUDENT_ARCHS)
        for metric in METRICS:
            res.gap[metric] = independent_difference(
                res.delta[metric]["vit_small"], res.delta[metric]["resnet18"], df)

    if agreement and teacher is not None and teacher.preds() is not None:
        tp = teacher.preds()
        for arch in archs:
            for mode, role in (("normal", "main"), ("distill", "distill")):
                vals = [teacher_agreement(r.preds(), tp, list(CORRUPTIONS), SEVERITIES)
                        for r in rs.select(arch, role) if r.preds() is not None]
                if vals:
                    res.agreement.setdefault(arch, {})[mode] = vals
    return res
