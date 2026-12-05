"""Collect finished run folders into flat records and give each one a role.

Roles (from config.json + runs/tuning_summary.json, never from the folder name):
  teacher   frozen DINOv2 + linear head
  main      normal student at the default recipe (w1.0, f1.0, default epochs), seeds 0-2
  trend     any other normal student (width / data / epoch variants)
  distill        distilled student at the default recipe with the winning (alpha, T)
  distill_trend  distilled student with the winning (alpha, T) but a trend variant (width /
                 data / epochs): weaker distilled models whose clean accuracy can fall inside
                 the trend line's range, so their ER needs no extrapolation
  tune           any other distilled student (the stage-2 grid)

The trend line of an architecture is fitted on ALL its normal runs (trend + main),
as specified in experiment.md. Distilled runs are never part of the fit.

One learning rate per student architecture: the one given to load_runs(lr=...)
(analyze.py --lr), else the recipe default in utils/optim.py. Runs at any other rate (e.g.
the first ViT-S runs after a rerun at a lower rate) are left out and listed as skipped, so
two recipes never end up on the same trend line.
"""

import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

from datasets.cifar_c import MAIN_CORRUPTIONS
from utils.optim import RECIPES

STUDENT_ARCHS = ("resnet18", "vit_small")
ARCH_LABEL = {"resnet18": "ResNet-18", "vit_small": "ViT-S", "teacher": "DINOv2 teacher"}
MODE_LABEL = {"normal": "Normal", "distill": "KD"}
SEVERITIES = (1, 2, 3, 4, 5)

# Hendrycks & Dietterich's four families; plots and tables keep this order.
FAMILIES = {
    "noise": ("gaussian_noise", "shot_noise", "impulse_noise"),
    "blur": ("defocus_blur", "glass_blur", "motion_blur", "zoom_blur"),
    "weather": ("snow", "frost", "fog", "brightness"),
    "digital": ("contrast", "elastic_transform", "pixelate", "jpeg_compression"),
}
CORRUPTIONS = tuple(c for cs in FAMILIES.values() for c in cs)
assert sorted(CORRUPTIONS) == sorted(MAIN_CORRUPTIONS)


def pretty_corruption(c: str) -> str:
    return {"jpeg_compression": "JPEG", "elastic_transform": "elastic"}.get(c, c.replace("_", " "))


@dataclass
class Run:
    name: str
    path: str
    arch: str
    mode: str
    seed: int
    width: float
    depth: Optional[int]
    data_frac: float
    epochs: int
    alpha: Optional[float]
    T: Optional[float]
    clean: float                      # clean CIFAR-100 test accuracy
    c_mean: float                     # CIFAR-100-C, 15 main corruptions x 5 severities
    per_corruption: Dict[str, float]
    per_severity: Dict[int, float]
    val_acc: Optional[float]
    extra_mean: Optional[float]
    lr: Optional[float] = None
    role: str = ""
    variant: str = ""                 # short description for trend runs, e.g. "width 0.25"
    _preds: Optional[dict] = field(default=None, repr=False)

    def acc(self, metric: str) -> float:
        """metric: 'overall' (CIFAR-100-C mean) or one corruption name."""
        return self.c_mean if metric == "overall" else self.per_corruption[metric]

    def preds(self) -> Optional[dict]:
        """preds.npz as a dict of arrays (loaded lazily, cached). None if missing."""
        if self._preds is None:
            p = os.path.join(self.path, "preds.npz")
            if not os.path.exists(p):
                return None
            import numpy as np
            with np.load(p) as z:
                self._preds = {k: z[k] for k in z.files}
        return self._preds

    def log(self) -> List[dict]:
        p = os.path.join(self.path, "log.jsonl")
        if not os.path.exists(p):
            return []
        with open(p) as f:
            recs = [json.loads(line) for line in f if line.strip()]
        # a run that crashed between writing an epoch line and saving its checkpoint repeats
        # that epoch after resuming; keep the last record per epoch, in epoch order
        by_epoch = {r["epoch"]: r for r in recs if "epoch" in r and "val_acc" in r}
        return [by_epoch[e] for e in sorted(by_epoch)]


@dataclass
class RunSet:
    runs: List[Run]
    skipped: List[Tuple[str, str]]         # (folder, reason)
    kd_setting: Optional[Tuple[float, float]]
    tuning: Optional[dict]
    lr: Dict[str, float] = field(default_factory=dict)   # arch -> learning rate analysed

    def select(self, arch=None, role=None) -> List[Run]:
        roles = (role,) if isinstance(role, str) else role
        return sorted(
            (r for r in self.runs
             if (arch is None or r.arch == arch) and (roles is None or r.role in roles)),
            key=lambda r: (r.role, r.variant, r.seed))

    def fit_runs(self, arch) -> List[Run]:
        return self.select(arch, ("trend", "main"))

    @property
    def teacher(self) -> Optional[Run]:
        t = self.select("teacher", "teacher")
        return min(t, key=lambda r: r.seed) if t else None


def _is_default_recipe(cfg) -> bool:
    return (float(cfg.get("width", 1.0)) == 1.0 and cfg.get("depth") is None
            and float(cfg.get("data_frac", 1.0)) == 1.0
            and int(cfg["epochs"]) == RECIPES[cfg["arch"]]["epochs"])


def _variant(cfg) -> str:
    parts = []
    if float(cfg.get("width", 1.0)) != 1.0:
        parts.append(f"width {cfg['width']:g}")
    if cfg.get("depth") is not None:
        parts.append(f"depth {cfg['depth']}")
    if float(cfg.get("data_frac", 1.0)) != 1.0:
        parts.append(f"data {cfg['data_frac']:g}")
    if int(cfg["epochs"]) != RECIPES[cfg["arch"]]["epochs"]:
        parts.append(f"{cfg['epochs']} ep")
    return ", ".join(parts) or "default"


def chosen_lrs(override: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """arch -> learning rate to analyse: override, else the recipe default."""
    lrs = {a: float(RECIPES[a]["lr"]) for a in STUDENT_ARCHS}
    lrs.update({a: float(v) for a, v in (override or {}).items()})
    return lrs


def load_runs(runs_dir: Union[str, Sequence[str]], lr: Optional[Dict[str, float]] = None) -> RunSet:
    """runs_dir: one runs folder or several (e.g. runs/ plus a ViT rerun folder); a run name
    found in more than one folder is read from the first.
    lr: optional {arch: learning rate} to analyse instead of the recipe default."""
    dirs = [runs_dir] if isinstance(runs_dir, str) else list(runs_dir)
    lrs = chosen_lrs(lr)
    runs, skipped, cfgs = [], [], {}
    for runs_dir in dirs:
        for name in sorted(os.listdir(runs_dir)):
            path = os.path.join(runs_dir, name)
            if name == "smoke" or not os.path.isdir(path):
                continue
            if name in cfgs:
                continue  # e.g. the teacher head copied into a rerun folder: already read
            label = name if len(dirs) == 1 else path
            reason, run, cfg = _read_run(name, path, lrs)
            if run is None:
                skipped.append((label, reason))
                continue
            runs.append(run)
            cfgs[name] = cfg

    tuning = None
    for d in dirs:
        tp = os.path.join(d, "tuning_summary.json")
        if os.path.exists(tp):
            with open(tp) as f:
                t = json.load(f)
            if tuning is None:
                tuning = t
            elif (t["best_alpha"], t["best_T"]) != (tuning["best_alpha"], tuning["best_T"]):
                print(f"WARNING: {tp} picks a different (alpha, T) than the first folder; "
                      f"using alpha={tuning['best_alpha']} T={tuning['best_T']}")
    kd = _kd_setting(runs, cfgs, tuning)

    for r in runs:
        cfg = cfgs[r.name]
        if r.arch == "teacher":
            r.role = "teacher"
        elif r.mode == "normal":
            r.role = "main" if _is_default_recipe(cfg) else "trend"
        else:
            at_kd = kd is not None and (float(r.alpha), float(r.T)) == kd
            if at_kd and _is_default_recipe(cfg):
                r.role = "distill"
            elif at_kd:
                r.role = "distill_trend"
            else:
                r.role = "tune"
        r.variant = _variant(cfg) if r.arch != "teacher" else ""
    return RunSet(runs, skipped, kd, tuning, lrs)


def _read_run(name, path, lrs):
    """(skip reason, Run, config) for one run folder; Run is None when it is skipped."""
    cfg_p, met_p = os.path.join(path, "config.json"), os.path.join(path, "metrics.json")
    if not (os.path.exists(cfg_p) and os.path.exists(met_p)):
        return "no config.json / metrics.json", None, None
    with open(cfg_p) as f:
        cfg = json.load(f)
    with open(met_p) as f:
        m = json.load(f)
    if cfg.get("smoke") or cfg.get("fake_data") or cfg.get("max_steps") is not None:
        return "smoke / fake-data / max-steps run", None, None
    if not m.get("train_finished"):
        return "training not finished", None, None
    if m.get("test_acc") is None or m.get("cifar100c_mean") is None:
        return "evaluation missing (re-run the stage to repair it)", None, None
    run_lr = float(cfg.get("lr", RECIPES[cfg["arch"]]["lr"]))
    if cfg["arch"] in lrs and not math.isclose(run_lr, lrs[cfg["arch"]], rel_tol=1e-6):
        return f"lr {run_lr:g} (analysing {cfg['arch']} at lr {lrs[cfg['arch']]:g})", None, None
    run = Run(
        name=name, path=path, arch=cfg["arch"], mode=cfg["mode"], seed=int(cfg["seed"]),
        width=float(cfg.get("width", 1.0)), depth=cfg.get("depth"),
        data_frac=float(cfg.get("data_frac", 1.0)), epochs=int(cfg["epochs"]),
        alpha=cfg.get("alpha") if cfg["mode"] == "distill" else None,
        T=cfg.get("T") if cfg["mode"] == "distill" else None,
        clean=m["test_acc"], c_mean=m["cifar100c_mean"],
        per_corruption=m["cifar100c_per_corruption"],
        per_severity={int(k): v for k, v in m["cifar100c_per_severity"].items()},
        val_acc=m.get("val_acc"), extra_mean=m.get("extra_mean"), lr=run_lr,
    )
    return "", run, cfg


def _kd_setting(runs, cfgs, tuning):
    """(alpha, T) of the main distilled runs: from tuning_summary.json when present,
    otherwise the setting that appears for the most seeds at the default recipe."""
    if tuning is not None:
        return float(tuning["best_alpha"]), float(tuning["best_T"])
    counts = {}
    for r in runs:
        if r.mode == "distill" and _is_default_recipe(cfgs[r.name]):
            counts.setdefault((float(r.alpha), float(r.T)), set()).add((r.arch, r.seed))
    if not counts:
        return None
    best = max(counts, key=lambda k: len(counts[k]))
    print(f"WARNING: tuning_summary.json not found; using alpha={best[0]} T={best[1]} "
          f"(the most common distill setting) as the main KD setting")
    return best
