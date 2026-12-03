"""Orchestrator for the KD -> CIFAR-100-C robustness experiments.

Example usage:

  python run_experiments.py --smoke [--fake-teacher]
  python run_experiments.py --stage teacher
  python run_experiments.py --stage tune
  python run_experiments.py --stage main [--arch resnet18|vit_small]
  python run_experiments.py --stage trend [--arch resnet18|vit_small]

Any flag not recognised here is passed straight through to train.py.
"""
import argparse
import os
import shutil
import tempfile
import time

import numpy as np

import train
from datasets.cifar_c import ALL_CORRUPTIONS, ensure_cifar100c_downloaded
from utils import io
from utils.optim import RECIPES

SEEDS = [0, 1, 2]
TUNE_ALPHAS = [0.5, 0.9]
TUNE_TS = [2.0, 4.0]
TIE_MARGIN = 0.005  # val_acc is a fraction, so 0.005 = 0.5%; candidates this close are tied


# ----------------- Helpers -----------------------------------------------------
def resolve_run_dir(argv):
    """Run folder for this argv. Mirrors prepare_run_dir() in train.py."""
    args = train.get_args(argv)
    runs_dir = args.runs_dir or os.path.join("runs", "smoke" if args.smoke else "")
    return os.path.join(runs_dir, args.run_name or io.run_name(args))


def repair_eval_if_needed(argv, run_dir):
    """A run can be 'finished' (weights saved) but have no evaluation: eval crashed, or
    CIFAR-100-C was missing when it trained. train.main skips such runs, so redo only the
    evaluation here, using Derek's eval.evaluate_run (no evaluation logic of our own)."""
    args = train.get_args(argv)
    metrics_path = os.path.join(run_dir, io.METRICS)
    if args.no_eval or not os.path.exists(metrics_path):
        return
    if not io.read_json(metrics_path).get("train_finished"):
        return  # not trained yet / interrupted: train.main handles it
    has_preds = os.path.exists(os.path.join(run_dir, io.PREDS))
    if has_preds and io.read_json(metrics_path).get("cifar100c_mean") is not None:
        return  # evaluation already complete
    print(f"[repair] {os.path.basename(run_dir)} is finished but its evaluation is missing; "
          f"running eval only", flush=True)
    from eval import evaluate_run  # lazy import, same as train.py

    evaluate_run(run_dir, args.data_dir, args.cifar_c_dir, train.pick_device(args.device),
                 num_workers=args.num_workers, skip_missing_c=True,
                 max_batches=1 if args.smoke else None)


def run_one(argv, label=""):
    """Train one run (train.main skips it if already finished), then make sure its
    evaluation exists. Returns (run_dir, metrics)."""
    run_dir = resolve_run_dir(argv)
    print(f"\n=== {label or os.path.basename(run_dir)} ===", flush=True)
    train.main(argv)  # ignore its return value; skipped runs return run_dir=None
    repair_eval_if_needed(argv, run_dir)
    metrics_path = os.path.join(run_dir, io.METRICS)
    metrics = io.read_json(metrics_path) if os.path.exists(metrics_path) else {}
    return run_dir, metrics


# --------------------------- Smoke test stage ------------------------------------- 
def make_fake_cifar_c(path, n_per_sev=64, seed=0):
    """Tiny random CIFAR-100-C with the real layout: labels.npy + <corruption>.npy."""
    rng = np.random.default_rng(seed)
    os.makedirs(path, exist_ok=True)
    n = 5 * n_per_sev  # 5 severity blocks stacked
    np.save(os.path.join(path, "labels.npy"), rng.integers(0, 100, n).astype(np.int64))
    for c in ALL_CORRUPTIONS:
        imgs = rng.integers(0, 256, (n, 32, 32, 3), dtype=np.uint8)
        np.save(os.path.join(path, f"{c}.npy"), imgs)


def stage_smoke(common_flags, data_dir, fake_teacher=False):
    """Stage 0: all 5 pipelines, 1 epoch / 5 steps, to check everything runs end to end."""
    t0 = time.time()
    flags = list(common_flags) + ["--smoke", "--overwrite"]
    kd_flags = ["--fake-teacher"] if fake_teacher else []  # only teacher + distill runs need it
    tmp = None
    if not os.path.exists(os.path.join(data_dir, "CIFAR-100-C", "labels.npy")):
        tmp = tempfile.mkdtemp(prefix="fake_cifar100c_")
        make_fake_cifar_c(tmp)
        flags += ["--cifar-c-dir", tmp]
        print(f"Real CIFAR-100-C not found; using fake data in {tmp}")
    print(f"Teacher backbone: {'FAKE (tiny random)' if fake_teacher else 'real DINOv2 ViT-B/14'}")
    try:
        teacher_dir, _ = run_one(["--arch", "teacher", "--mode", "normal", "--seed", "0"]
                                 + kd_flags + flags, "smoke: teacher")
        head = os.path.join(teacher_dir, io.WEIGHTS)
        for arch in ("resnet18", "vit_small"):
            run_one(["--arch", arch, "--mode", "normal", "--seed", "0"] + flags,
                    f"smoke: {arch} normal")
            run_one(["--arch", arch, "--mode", "distill", "--seed", "0",
                     "--teacher-head", head] + kd_flags + flags, f"smoke: {arch} distill")
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nSmoke test passed in {time.time() - t0:.0f}s")


# --------------------------- Main training + tuning ------------------------------------- 
def teacher_head_path(common_flags):
    """weights.pt of the seed-0 teacher run, located with the same argv rules as train.main.
    The teacher's own learning rate goes last, so a student --lr passed through to the
    main stage doesn't change which teacher run is looked up."""
    argv = (["--arch", "teacher", "--mode", "normal", "--seed", "0"] + list(common_flags)
            + ["--lr", str(RECIPES["teacher"]["lr"])])
    return os.path.join(resolve_run_dir(argv), io.WEIGHTS)


def require_teacher_head(common_flags):
    head = teacher_head_path(common_flags)
    if not os.path.exists(head):
        raise SystemExit(f"Teacher head not found at {head}. Run --stage teacher first, or copy "
                         f"an existing teacher weights.pt to that path to reuse it.")
    return head


def tuning_summary_path(common_flags):
    """runs/tuning_summary.json (follows --runs-dir)."""
    argv = ["--arch", "resnet18"] + list(common_flags)
    return os.path.join(os.path.dirname(resolve_run_dir(argv)), "tuning_summary.json")


def stage_teacher(common_flags):
    argv = ["--arch", "teacher", "--mode", "normal", "--seed", "0"] + list(common_flags)
    run_one(argv, "teacher head (frozen DINOv2 + linear)")


def pick_winner(results, margin=TIE_MARGIN):
    """results: dicts with val_acc and extra_mean. Rank by val_acc (final-epoch accuracy on the
    5k clean val split, i.e. the model that gets saved and evaluated); among candidates within
    `margin` of the best, take the highest extra_mean. Never looks at test data."""
    best = max(r["val_acc"] for r in results)
    tied = [r for r in results if best - r["val_acc"] <= margin + 1e-9]
    return max(tied, key=lambda r: r["extra_mean"])


def stage_tune(common_flags):
    head = require_teacher_head(common_flags)
    results = []
    for alpha in TUNE_ALPHAS:
        for T in TUNE_TS:
            argv = ["--arch", "resnet18", "--mode", "distill", "--seed", "0",
                    "--alpha", str(alpha), "--T", str(T),
                    "--teacher-head", head] + list(common_flags)
            run_dir, m = run_one(argv, f"tune: resnet18 distill alpha={alpha} T={T}")
            if m.get("val_acc") is None or m.get("extra_mean") is None:
                raise SystemExit(f"{run_dir} has no val_acc/extra_mean. Is CIFAR-100-C present? "
                                 f"Fix that and re-run this stage: missing evaluations are redone.")
            results.append({"run_name": os.path.basename(run_dir), "alpha": alpha, "T": T,
                            "val_acc": m["val_acc"], "extra_mean": m["extra_mean"]})

    winner = pick_winner(results)
    summary = {"best_alpha": winner["alpha"], "best_T": winner["T"],
               "winning_run_name": winner["run_name"],
               "rule": f"max final-epoch val_acc; ties within {TIE_MARGIN} broken by extra_mean",
               "candidates": results}
    path = tuning_summary_path(common_flags)
    io.write_json(path, summary)

    print("\nalpha    T    val_acc  extra_mean")
    for r in results:
        print(f"{r['alpha']:<6} {r['T']:<5} {r['val_acc']:.4f}   {r['extra_mean']:.4f}")
    print(f"Winner: alpha={winner['alpha']} T={winner['T']}  -> {path}")


def stage_main(common_flags, archs=None):
    head = require_teacher_head(common_flags)
    path = tuning_summary_path(common_flags)
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found. Run --stage tune first, or copy an existing "
                         f"tuning_summary.json into this runs folder to reuse its alpha and T.")
    best = io.read_json(path)
    alpha, T = best["best_alpha"], best["best_T"]
    print(f"Using alpha={alpha}, T={T} from {path}")

    for arch in ("resnet18", "vit_small"):
        if archs and arch not in archs:
            continue
        for seed in SEEDS:
            run_one(["--arch", arch, "--mode", "normal", "--seed", str(seed)] + list(common_flags),
                    f"main: {arch} normal s{seed}")
        for seed in SEEDS:
            # resnet18 seed 0 has the same run_name as the winning tune run -> skipped
            run_one(["--arch", arch, "--mode", "distill", "--seed", str(seed),
                     "--alpha", str(alpha), "--T", str(T), "--teacher-head", head]
                    + list(common_flags), f"main: {arch} distill s{seed}")


# ---------------------------Trend line------------------------------------- 
# One factor changed at a time; everything else stays at the default recipe.
_WIDTH = [("--width", w) for w in (0.25, 0.5)]
_DATA = [("--data-frac", f) for f in (0.25, 0.5)]
_EPOCHS = [("--epochs", e) for e in (50, 100, 300)]  # 300 extends the line toward the KD students
TREND_VARIANTS = {
    "resnet18": _WIDTH + _DATA + _EPOCHS,   # 7 runs
    "vit_small": _WIDTH + _DATA + _EPOCHS,  # 7 runs
}


def stage_trend(common_flags, archs=None):
    for arch, variants in TREND_VARIANTS.items():
        if archs and arch not in archs:
            continue
        for flag, value in variants:
            # variant flag goes LAST so it wins over any duplicate in common_flags
            argv = (["--arch", arch, "--mode", "normal", "--seed", "0"]
                    + list(common_flags) + [flag, str(value)])
            run_one(argv, f"trend: {arch} {flag} {value}")


def ensure_cifar_c(data_dir, cifar_c_dir):
    """Real stages need CIFAR-100-C before the first run: train.py only warns when it is
    missing and still marks the run finished. Downloads it (~2.7 GB) if it is not there.
    CIFAR-100 itself is downloaded by torchvision on first use."""
    if cifar_c_dir:  # a custom location cannot be auto-downloaded into
        if not os.path.exists(os.path.join(cifar_c_dir, "labels.npy")):
            raise SystemExit(f"CIFAR-100-C not found at {cifar_c_dir} (--cifar-c-dir). "
                             f"Point it at an existing folder, or drop the flag to auto-download "
                             f"into {data_dir}/CIFAR-100-C.")
        return
    if not os.path.exists(os.path.join(data_dir, "CIFAR-100-C", "labels.npy")):
        print("CIFAR-100-C not found; downloading it now (~2.7 GB)...", flush=True)
    ensure_cifar100c_downloaded(data_dir, download=True)  # no-op if already there


def parse_cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true", help="stage 0: run all 5 pipelines quickly")
    p.add_argument("--stage", choices=["teacher", "tune", "main", "trend"])
    p.add_argument("--arch", choices=list(TREND_VARIANTS),
                   help="main and trend stages only: run just this architecture")
    p.add_argument("--fake-teacher", action="store_true", help="smoke only: tiny random backbone")
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--runs-dir", default=None)
    p.add_argument("--cifar-c-dir", default=None)
    args, passthrough = p.parse_known_args(argv)  # unknown flags go straight to train.py
    if args.smoke == (args.stage is not None):
        p.error("give exactly one of --smoke or --stage <teacher|tune|main|trend>")
    if args.fake_teacher and not args.smoke:
        p.error("--fake-teacher only applies to --smoke")
    if args.arch and args.stage not in ("main", "trend"):
        p.error("--arch only applies to --stage main and --stage trend")
    return args, passthrough


def main(argv=None):
    args, passthrough = parse_cli(argv)
    common = ["--data-dir", args.data_dir]
    for flag, val in (("--runs-dir", args.runs_dir), ("--cifar-c-dir", args.cifar_c_dir)):
        if val is not None:
            common += [flag, val]
    common += passthrough

    if args.smoke:
        stage_smoke(common, args.data_dir, fake_teacher=args.fake_teacher)
        return
    ensure_cifar_c(args.data_dir, args.cifar_c_dir)
    archs = [args.arch] if args.arch else None
    if args.stage == "trend":
        stage_trend(common, archs=archs)
    elif args.stage == "main":
        stage_main(common, archs=archs)
    else:
        {"teacher": stage_teacher, "tune": stage_tune}[args.stage](common)


if __name__ == "__main__":
    main()
