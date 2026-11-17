"""Train a student (normal / distill) or the teacher's linear head, then evaluate it.

Examples:
  python train.py --arch teacher                          # teacher head on frozen DINOv2 features
  python train.py --arch resnet18 --mode normal --seed 0
  python train.py --arch vit_small --mode distill --teacher-head runs/<teacher_run>/weights.pt --alpha 0.5 --T 4
  python train.py --arch resnet18 --width 0.5 --data-frac 0.5 --epochs 100   # trend-line model
  python train.py --arch resnet18 --smoke                 # a few steps, to check the pipeline

Each run writes runs/<run_name>/ (see utils/io.py). Re-running the same command
resumes from checkpoint.pt if the run was interrupted, and does nothing if it
already finished (use --overwrite to retrain). After training, eval.py is run on
the clean test set and CIFAR-100-C (skip with --no-eval).

Training never touches the test set or CIFAR-100-C; it reports clean accuracy
on the 5k val set each epoch.
"""

import argparse
import json
import os
import shutil
import time
from typing import Optional

import torch
from torch.utils.data import TensorDataset

from engine import accuracy, autocast, predict, train_one_epoch
from models import build_model, count_params
from models.teacher import DINOv2Teacher, FakeBackbone
from utils import io
from utils.data import make_loader, train_val_datasets
from utils.mix import MixConfig
from utils.optim import RECIPES, build_optimizer, warmup_cosine
from utils.seed import seed_everything

NUM_CLASSES = 100
# Settings that must match when resuming a run (anything else may change, e.g. --num-workers).
RESUME_KEYS = ("arch", "mode", "width", "depth", "data_frac", "subset_seed", "epochs", "batch_size",
               "lr", "weight_decay", "momentum", "optimizer", "warmup_epochs", "drop_path", "seed",
               "alpha", "T", "mixup_alpha", "cutmix_alpha", "mix_prob", "label_smoothing", "no_strong_aug")


def get_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", required=True, choices=sorted(RECIPES))
    p.add_argument("--mode", default="normal", choices=["normal", "distill"])
    # distillation
    p.add_argument("--alpha", type=float, default=0.5, help="weight of the KD term")
    p.add_argument("--T", type=float, default=4.0, help="distillation temperature")
    p.add_argument("--teacher-head", default=None, help="trained teacher head weights (distill mode)")
    # model size (trend-line variants)
    p.add_argument("--width", type=float, default=1.0)
    p.add_argument("--depth", type=int, default=None)
    # data
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--data-frac", type=float, default=1.0, help="fraction of the 45k train set")
    p.add_argument("--subset-seed", type=int, default=0, help="seed for the --data-frac subset")
    p.add_argument("--no-strong-aug", action="store_true", help="only crop + flip per image")
    p.add_argument("--mixup-alpha", type=float, default=0.8)
    p.add_argument("--cutmix-alpha", type=float, default=1.0)
    p.add_argument("--mix-prob", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    # recipe (None -> per-architecture default from utils/optim.py)
    for name, typ in [("epochs", int), ("batch-size", int), ("lr", float), ("weight-decay", float),
                      ("momentum", float), ("warmup-epochs", float), ("drop-path", float),
                      ("grad-clip", float)]:
        p.add_argument(f"--{name}", type=typ, default=None)
    p.add_argument("--optimizer", default=None, choices=["sgd", "adamw"])
    # outputs
    p.add_argument("--runs-dir", default=None, help="default: runs/ (runs/smoke/ with --smoke)")
    p.add_argument("--run-name", default=None, help="default: built from the arguments (utils/io.py)")
    p.add_argument("--overwrite", action="store_true", help="delete an existing run folder and retrain")
    p.add_argument("--no-eval", action="store_true", help="skip test / CIFAR-100-C evaluation after training")
    p.add_argument("--cifar-c-dir", default=None, help="default: <data-dir>/CIFAR-100-C")
    p.add_argument("--keep-checkpoint", action="store_true", help="keep checkpoint.pt after a run finishes")
    # runtime
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--device", default=None, help="cuda / cpu / mps (default: cuda if available)")
    p.add_argument("--no-amp", action="store_true", help="disable bf16 autocast (on by default on CUDA)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=None, help="stop after this many optimizer steps")
    p.add_argument("--smoke", action="store_true", help="1 epoch, 5 steps, small batches, tiny eval")
    p.add_argument("--fake-data", action="store_true", help="random tensors instead of CIFAR (tests)")
    p.add_argument("--fake-teacher", action="store_true", help="tiny random teacher backbone (tests)")
    args = p.parse_args(argv)

    for k, v in RECIPES[args.arch].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.smoke:
        args.epochs = 1
        args.max_steps = args.max_steps or 5
        args.batch_size = min(args.batch_size, 32)
        args.num_workers = 0
    if args.arch == "teacher" and args.mode != "normal":
        p.error("--arch teacher trains the teacher head; use --mode normal")
    if args.mode == "distill" and not (args.teacher_head or args.fake_teacher):
        p.error("--mode distill needs --teacher-head (or --fake-teacher for tests)")
    return args


def pick_device(name: Optional[str]) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def epoch_seed(seed: int, epoch: int) -> int:
    """Data order + augmentation of each epoch depend only on (seed, epoch), so resuming is exact."""
    return seed * 1_000_003 + epoch


def build_teacher(args, device) -> DINOv2Teacher:
    teacher = DINOv2Teacher(NUM_CLASSES, backbone=FakeBackbone() if args.fake_teacher else None)
    if args.teacher_head:
        io.load_weights(teacher, args.teacher_head)
    return teacher.to(device).eval()


# --------------------------------------------------------------------- shared loop
def fit(args, run_dir, save_model, train_model, train_loader, val_loader, opt, sched,
        device, amp, mix_cfg, log, teacher=None, val_max_batches=None):
    """Epoch loop with per-epoch val accuracy, log.jsonl and checkpoint.pt (resumable).

    save_model: what gets checkpointed (the teacher wrapper for the head run).
    train_model: what gets trained / evaluated (the head alone for the head run).
    """
    step, start_epoch, history = 0, 0, []
    if os.path.exists(os.path.join(run_dir, io.CHECKPOINT)):
        ckpt = io.load_checkpoint(run_dir, save_model, opt, sched)
        step, start_epoch, history = ckpt["step"], ckpt["epoch"], ckpt["history"]
        log({"event": "resume", "epoch": start_epoch, "step": step})

    for epoch in range(start_epoch, args.epochs):
        if args.max_steps is not None and step >= args.max_steps:
            break
        t0 = time.time()
        train_loader.generator.manual_seed(epoch_seed(args.seed, epoch))
        step, loss, stop = train_one_epoch(
            train_model, train_loader, opt, sched, device, NUM_CLASSES, mix_cfg,
            mode=args.mode, teacher=teacher, alpha=args.alpha, T=args.T, amp=amp,
            grad_clip=args.grad_clip, step=step, max_steps=args.max_steps,
        )
        preds, labels = predict(train_model, val_loader, device, amp, max_batches=val_max_batches)
        rec = {"epoch": epoch + 1, "step": step, "train_loss": round(loss, 4),
               "val_acc": round(accuracy(preds, labels), 4), "lr": opt.param_groups[0]["lr"],
               "sec": round(time.time() - t0, 1)}
        history.append(rec)
        log(rec)
        io.append_log(run_dir, rec)
        io.save_checkpoint(run_dir, save_model, opt, sched, epoch + 1, step, history)
        if stop:
            break
    return history


# --------------------------------------------------------------------- teacher head
@torch.no_grad()
def extract_features(teacher: DINOv2Teacher, ds, args, device, amp: bool):
    loader = make_loader(ds, 256, train=False, num_workers=args.num_workers)
    feats, labels = [], []
    for i, (x, y) in enumerate(loader):
        if args.smoke and i >= 2:
            break
        with autocast(device, amp):
            feats.append(teacher.features(x.to(device)).float().cpu())
        labels.append(torch.as_tensor(y))
    return torch.cat(feats), torch.cat(labels)


def cached_features(teacher, ds, split: str, args, device, amp):
    """Frozen CLS features are cached under <data-dir>/features/ (gitignored) and reused."""
    if args.fake_data or args.fake_teacher or args.smoke:
        return extract_features(teacher, ds, args, device, amp)
    frac = f"_f{args.data_frac}_ss{args.subset_seed}" if split == "train" and args.data_frac < 1 else ""
    path = os.path.join(args.data_dir, "features", f"dinov2_vitb14_{split}{frac}.pt")
    if os.path.exists(path):
        d = torch.load(path)
        return d["feats"], d["labels"]
    feats, labels = extract_features(teacher, ds, args, device, amp)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"feats": feats, "labels": labels}, path)
    return feats, labels


def train_teacher_head(args, run_dir, device, amp: bool, log):
    teacher = build_teacher(args, device)
    train_ds, val_ds = train_val_datasets(
        args.data_dir, args.fake_data, augment=False, data_frac=args.data_frac, subset_seed=args.subset_seed
    )
    t0 = time.time()
    f_train, y_train = cached_features(teacher, train_ds, "train", args, device, amp)
    f_val, y_val = cached_features(teacher, val_ds, "val", args, device, amp)
    log({"event": "features", "train": list(f_train.shape), "val": list(f_val.shape),
         "sec": round(time.time() - t0, 1)})

    train_loader = make_loader(TensorDataset(f_train, y_train), args.batch_size, True, 0, args.seed)
    val_loader = make_loader(TensorDataset(f_val, y_val), 1024, False, 0)
    spe = len(train_loader)
    opt = build_optimizer(teacher.head, args.optimizer, args.lr, args.weight_decay, args.momentum)
    sched = warmup_cosine(opt, args.epochs * spe, int(args.warmup_epochs * spe))
    no_mix = MixConfig(mixup_alpha=0, cutmix_alpha=0, label_smoothing=args.label_smoothing)
    history = fit(args, run_dir, teacher, teacher.head, train_loader, val_loader, opt, sched,
                  device, amp=False, mix_cfg=no_mix, log=log)
    return teacher, history


# --------------------------------------------------------------------- students
def train_student(args, run_dir, device, amp: bool, log):
    extra = {"drop_path": args.drop_path} if args.arch == "vit_small" else {}
    model = build_model(args.arch, NUM_CLASSES, width=args.width, depth=args.depth, **extra).to(device)
    teacher = build_teacher(args, device) if args.mode == "distill" else None

    train_ds, val_ds = train_val_datasets(
        args.data_dir, args.fake_data, strong_aug=not args.no_strong_aug,
        data_frac=args.data_frac, subset_seed=args.subset_seed,
    )
    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers, args.seed)
    val_loader = make_loader(val_ds, 256, False, args.num_workers)
    spe = len(train_loader)
    total_steps = args.epochs * spe
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)

    opt = build_optimizer(model, args.optimizer, args.lr, args.weight_decay, args.momentum)
    sched = warmup_cosine(opt, total_steps, int(args.warmup_epochs * spe))
    mix_cfg = MixConfig(args.mixup_alpha, args.cutmix_alpha, args.mix_prob, 0.5, args.label_smoothing)
    log({"event": "start", "params": count_params(model), "train_size": len(train_ds),
         "val_size": len(val_ds), "steps_per_epoch": spe, "device": str(device), "amp": amp})
    history = fit(args, run_dir, model, model, train_loader, val_loader, opt, sched, device, amp,
                  mix_cfg, log, teacher=teacher, val_max_batches=2 if args.smoke else None)
    return model, history


# --------------------------------------------------------------------- main
def prepare_run_dir(args, log) -> Optional[str]:
    """Returns the run folder, or None if this run already finished (nothing to do)."""
    runs_dir = args.runs_dir or os.path.join("runs", "smoke" if args.smoke else "")
    run_dir = os.path.join(runs_dir, args.run_name or io.run_name(args))
    metrics_path = os.path.join(run_dir, io.METRICS)

    if args.overwrite and os.path.isdir(run_dir):
        shutil.rmtree(run_dir)
    if os.path.exists(metrics_path) and io.read_json(metrics_path).get("train_finished"):
        log({"event": "skip", "reason": "already finished (use --overwrite to retrain)", "run_dir": run_dir})
        return None

    os.makedirs(run_dir, exist_ok=True)
    cfg_path = os.path.join(run_dir, io.CONFIG)
    if os.path.exists(os.path.join(run_dir, io.CHECKPOINT)) and os.path.exists(cfg_path):
        saved = io.read_json(cfg_path)
        diff = {k: (saved.get(k), getattr(args, k)) for k in RESUME_KEYS if saved.get(k) != getattr(args, k)}
        if diff:
            raise SystemExit(f"Cannot resume {run_dir}: settings differ (saved, now): {diff}. "
                             f"Use --overwrite to start over.")
    else:
        io.save_config(run_dir, args, {"run_dir": run_dir})
    return run_dir


def main(argv=None):
    args = get_args(argv)
    log = lambda rec: print(json.dumps(rec), flush=True)
    log({"event": "config", **vars(args)})
    run_dir = prepare_run_dir(args, log)
    if run_dir is None:
        return {"args": args, "run_dir": None, "skipped": True}

    seed_everything(args.seed, args.deterministic)
    device = pick_device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    t0 = time.time()
    if args.arch == "teacher":
        model, history = train_teacher_head(args, run_dir, device, amp, log)
    else:
        model, history = train_student(args, run_dir, device, amp, log)

    io.save_weights(run_dir, model)
    best = max(history, key=lambda r: r["val_acc"]) if history else {}
    metrics = io.update_json(
        os.path.join(run_dir, io.METRICS),
        run_name=os.path.basename(run_dir), arch=args.arch, mode=args.mode, seed=args.seed,
        val_acc=history[-1]["val_acc"] if history else None,
        best_val_acc=best.get("val_acc"), best_epoch=best.get("epoch"),
        epochs_completed=history[-1]["epoch"] if history else 0,
        steps=history[-1]["step"] if history else 0,
        params=count_params(model, trainable_only=args.arch == "teacher"),
        train_hours=round((time.time() - t0) / 3600, 3),  # this invocation only
        train_finished=True,
    )
    if not args.keep_checkpoint:
        os.remove(os.path.join(run_dir, io.CHECKPOINT))

    if not args.no_eval:
        from eval import evaluate_run

        metrics = evaluate_run(run_dir, args.data_dir, args.cifar_c_dir, device,
                               num_workers=args.num_workers, skip_missing_c=True,
                               max_batches=1 if args.smoke else None)
    log({"event": "done", "run_dir": run_dir,
         **{k: metrics.get(k) for k in ("val_acc", "test_acc", "cifar100c_mean")}})
    return {"args": args, "model": model, "history": history, "run_dir": run_dir, "metrics": metrics}


if __name__ == "__main__":
    main()
