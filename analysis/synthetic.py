"""Synthetic run folders in the exact format train.py / eval.py write, so the analysis
can be developed and previewed before the real runs finish (`python analyze.py --demo`).

The numbers are made up but shaped like the expected results: from-scratch models lie on
a probit line, KD students sit a little above it (ViT more than ResNet), the teacher is far
more robust, and Gaussian noise gets a noisy (poorly fitting) line. NOT real results.
"""

import json
import os
import zlib

import numpy as np
from scipy.stats import norm

from datasets.cifar_c import ALL_CORRUPTIONS, EXTRA_CORRUPTIONS, MAIN_CORRUPTIONS
from utils.io import run_name

SEVERITIES = (1, 2, 3, 4, 5)
HARDNESS = {  # how much each corruption hurts (probit units per severity step)
    "gaussian_noise": .42, "shot_noise": .36, "impulse_noise": .40, "speckle_noise": .33,
    "defocus_blur": .22, "glass_blur": .40, "motion_blur": .25, "zoom_blur": .27,
    "gaussian_blur": .25, "snow": .22, "frost": .25, "fog": .20, "brightness": .07,
    "contrast": .30, "elastic_transform": .17, "pixelate": .22, "jpeg_compression": .24,
    "spatter": .15, "saturate": .10,
}
CLEAN = {  # target clean accuracy per (arch, variant)
    "resnet18": {"default": .780, ("width", .25): .690, ("width", .5): .745,
                 ("data_frac", .25): .560, ("data_frac", .5): .675,
                 ("epochs", 50): .725, ("epochs", 100): .760, ("epochs", 300): .790},
    "vit_small": {"default": .700, ("width", .25): .580, ("width", .5): .650,
                  ("data_frac", .25): .420, ("data_frac", .5): .570,
                  ("epochs", 50): .600, ("epochs", 100): .660, ("epochs", 300): .730},
}
KD_CLEAN = {"resnet18": .800, "vit_small": .760}
KD_BONUS = {"resnet18": .04, "vit_small": .11}      # probit units above the line
SLOPE = {"resnet18": 1.0, "vit_small": 0.92, "teacher": 1.0}
AGREE = {"normal": .35, "distill": .65}             # how much a student copies the teacher


class _Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _cfg(arch, mode, seed, width=1.0, data_frac=1.0, epochs=200, alpha=0.5, T=4.0):
    return dict(arch=arch, mode=mode, seed=seed, width=width, depth=None, data_frac=data_frac,
                epochs=epochs, alpha=alpha, T=T, smoke=False, fake_data=False, max_steps=None,
                synthetic=True)


def _targets(arch, clean, bonus, rng, noise=0.03):
    """Accuracy per preds key, built from the probit line plus a bonus."""
    acc = {"clean": clean}
    z = norm.ppf(clean)
    for c in ALL_CORRUPTIONS:
        jitter = rng.normal(0, 0.30 if c == "gaussian_noise" else noise)
        for s in SEVERITIES:
            zc = SLOPE[arch] * z - HARDNESS[c] * s * (1.3 if arch == "vit_small" else 1.0) \
                 - 0.1 + bonus + jitter
            acc[f"{c}_s{s}"] = float(norm.cdf(zc))
    return acc


def _preds(acc, teacher_acc, rho, n, labels, labels_c, seed, rng):
    out = {"labels": labels, "labels_c": labels_c}
    for k, a in acc.items():
        y = labels if k == "clean" else labels_c
        shared = np.random.default_rng([seed, zlib.crc32(k.encode())])
        u = shared.random(n)                                  # image difficulty, shared by all models
        t_wrong = (y + shared.integers(1, 100, n)) % 100       # the teacher's wrong guess
        copy = rng.random(n) < rho
        v = np.where(copy, u, rng.random(n))
        correct = v < a
        if teacher_acc is None:                                # this IS the teacher
            correct, wrong = u < a, t_wrong
        else:
            teacher_wrong = u >= teacher_acc[k]
            wrong = np.where(copy & teacher_wrong, t_wrong, (y + rng.integers(1, 100, n)) % 100)
        out[k] = np.where(correct, y, wrong).astype(np.int16)
    return out


def _metrics(preds, name, cfg, val_acc):
    acc = lambda k: float(np.mean(preds[k] == (preds["labels"] if k == "clean" else preds["labels_c"])))
    a = {(c, s): acc(f"{c}_s{s}") for c in ALL_CORRUPTIONS for s in SEVERITIES}
    mean = lambda cs, ss=SEVERITIES: float(np.mean([a[(c, s)] for c in cs for s in ss]))
    return dict(
        run_name=name, arch=cfg["arch"], mode=cfg["mode"], seed=cfg["seed"], val_acc=val_acc,
        best_val_acc=val_acc, train_finished=True, test_acc=acc("clean"),
        cifar100c_mean=mean(MAIN_CORRUPTIONS),
        cifar100c_per_corruption={c: mean([c]) for c in MAIN_CORRUPTIONS},
        cifar100c_per_severity={str(s): mean(MAIN_CORRUPTIONS, [s]) for s in SEVERITIES},
        extra_mean=mean(EXTRA_CORRUPTIONS),
        extra_per_corruption={c: mean([c]) for c in EXTRA_CORRUPTIONS},
    )


def make_synthetic_runs(runs_dir, n=2000, seed=0, best=(0.9, 4.0)):
    """Write teacher + 4 tuning + 12 main + 14 trend runs (30 folders) into runs_dir."""
    rng = np.random.default_rng(seed)
    os.makedirs(runs_dir, exist_ok=True)
    lab_rng = np.random.default_rng(seed + 1)
    labels = lab_rng.integers(0, 100, n).astype(np.int16)
    labels_c = labels.copy()

    def write(cfg, acc, teacher_acc, rho):
        args = _Args(**cfg)
        name = run_name(args)
        d = os.path.join(runs_dir, name)
        os.makedirs(d, exist_ok=True)
        preds = _preds(acc, teacher_acc, rho, n, labels, labels_c, seed, rng)
        val = float(np.clip(acc["clean"] + rng.normal(0, .004), 0, 1))
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2)
        with open(os.path.join(d, "metrics.json"), "w") as f:
            json.dump(_metrics(preds, name, cfg, val), f, indent=2)
        tau = cfg["epochs"] / 5
        with open(os.path.join(d, "log.jsonl"), "w") as f:
            for e in range(1, cfg["epochs"] + 1):
                v = val * (1 - np.exp(-e / tau)) + rng.normal(0, .006)
                f.write(json.dumps({"epoch": e, "val_acc": round(float(v), 4)}) + "\n")
        np.savez_compressed(os.path.join(d, "preds.npz"), **preds)
        return name, preds

    t_acc = _targets("teacher", .912, 0.55, rng)
    write(_cfg("teacher", "normal", 0, epochs=30), t_acc, None, 1.0)

    def student(arch, mode, seed_, clean, bonus, **kw):
        acc = _targets(arch, float(np.clip(clean + rng.normal(0, .004), .01, .99)), bonus, rng)
        return write(_cfg(arch, mode, seed_, **kw), acc, t_acc, AGREE[mode])

    for arch, variants in CLEAN.items():
        for key, clean in variants.items():
            if key == "default":
                for s in (0, 1, 2):
                    student(arch, "normal", s, clean, rng.normal(0, .02))
            else:
                student(arch, "normal", 0, clean, rng.normal(0, .02), **{key[0]: key[1]})
        for s in (0, 1, 2):
            student(arch, "distill", s, KD_CLEAN[arch], KD_BONUS[arch], alpha=best[0], T=best[1])

    cands = []
    for alpha in (0.5, 0.9):
        for T in (2.0, 4.0):
            if (alpha, T) == best:
                name = run_name(_Args(**_cfg("resnet18", "distill", 0, alpha=alpha, T=T)))
            else:
                name, _ = student("resnet18", "distill", 0, KD_CLEAN["resnet18"] - .01 * (T == 2.0)
                                  - .006 * (alpha == .5), KD_BONUS["resnet18"] * .7,
                                  alpha=alpha, T=T)
            with open(os.path.join(runs_dir, name, "metrics.json")) as f:
                m = json.load(f)
            cands.append({"run_name": name, "alpha": alpha, "T": T, "val_acc": m["val_acc"],
                          "extra_mean": m["extra_mean"]})
    win = next(c for c in cands if (c["alpha"], c["T"]) == best)
    with open(os.path.join(runs_dir, "tuning_summary.json"), "w") as f:
        json.dump({"best_alpha": best[0], "best_T": best[1], "winning_run_name": win["run_name"],
                   "rule": "synthetic", "candidates": cands}, f, indent=2)
    return runs_dir
