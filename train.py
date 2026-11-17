"""Train a student (normal / distill) or the teacher's linear head.

Examples:
  python train.py --arch teacher                          # teacher head on frozen DINOv2 features
  python train.py --arch resnet18 --mode normal --seed 0
  python train.py --arch vit_small --mode distill --teacher-head runs/<teacher_run>/weights.pt --alpha 0.5 --T 4
  python train.py --arch resnet18 --width 0.5 --data-frac 0.5 --epochs 100   # trend-line model
  python train.py --arch resnet18 --smoke                 # a few steps, to check the pipeline

Never touches the test set or CIFAR-100-C; reports clean accuracy on the 5k val set.
"""

import argparse
import json
import math
import os
import time
from typing import Optional

import torch
from torch.utils.data import DataLoader, TensorDataset

from engine import accuracy, autocast, predict, train_one_epoch
from models import build_model, count_params
from models.teacher import DINOv2Teacher, FakeBackbone
from utils.data import make_loader, train_val_datasets
from utils.mix import MixConfig
from utils.optim import RECIPES, build_optimizer, warmup_cosine
from utils.seed import seed_everything

NUM_CLASSES = 100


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
    # runtime
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--device", default=None, help="cuda / cpu / mps (default: cuda if available)")
    p.add_argument("--no-amp", action="store_true", help="disable bf16 autocast (on by default on CUDA)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=None, help="stop after this many optimizer steps")
    p.add_argument("--smoke", action="store_true", help="1 epoch, 5 steps, small batches, 2 val batches")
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


def build_teacher(args, device) -> DINOv2Teacher:
    teacher = DINOv2Teacher(NUM_CLASSES, backbone=FakeBackbone() if args.fake_teacher else None)
    if args.teacher_head:
        teacher.head.load_state_dict(load_head_state(args.teacher_head))
    return teacher.to(device).eval()


def load_head_state(path: str) -> dict:
    """Accepts the head's own state_dict ('weight', 'bias') or a full teacher one ('head.weight', ...)."""
    state = torch.load(path, map_location="cpu")
    return {k.removeprefix("head."): v.float() for k, v in state.items() if not k.startswith("backbone.")}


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
    """Frozen CLS features are cached under data/features/ (gitignored) and reused."""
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


def train_teacher_head(args, device, amp: bool, log):
    teacher = build_teacher(args, device)
    train_ds, val_ds = train_val_datasets(
        args.data_dir, args.fake_data, augment=False, data_frac=args.data_frac, subset_seed=args.subset_seed
    )
    t0 = time.time()
    f_train, y_train = cached_features(teacher, train_ds, "train", args, device, amp)
    f_val, y_val = cached_features(teacher, val_ds, "val", args, device, amp)
    log({"event": "features", "train": list(f_train.shape), "val": list(f_val.shape), "sec": round(time.time() - t0, 1)})

    head = teacher.head
    train_loader = make_loader(TensorDataset(f_train, y_train), args.batch_size, True, 0, args.seed)
    val_loader = make_loader(TensorDataset(f_val, y_val), 1024, False, 0)
    steps_per_epoch = len(train_loader)
    opt = build_optimizer(head, args.optimizer, args.lr, args.weight_decay, args.momentum)
    sched = warmup_cosine(opt, args.epochs * steps_per_epoch, int(args.warmup_epochs * steps_per_epoch))
    no_mix = MixConfig(mixup_alpha=0, cutmix_alpha=0, label_smoothing=args.label_smoothing)

    step, history = 0, []
    for epoch in range(args.epochs):
        step, loss, stop = train_one_epoch(
            head, train_loader, opt, sched, device, NUM_CLASSES, no_mix,
            step=step, max_steps=args.max_steps,
        )
        preds, labels = predict(head, val_loader, device)
        rec = {"epoch": epoch + 1, "step": step, "train_loss": round(loss, 4),
               "val_acc": round(accuracy(preds, labels), 4), "lr": opt.param_groups[0]["lr"]}
        history.append(rec)
        log(rec)
        if stop:
            break
    return teacher, history


# --------------------------------------------------------------------- students
def train_student(args, device, amp: bool, log):
    model = build_model(args.arch, NUM_CLASSES, width=args.width, depth=args.depth,
                        **({"drop_path": args.drop_path} if args.arch == "vit_small" else {})).to(device)
    teacher = build_teacher(args, device) if args.mode == "distill" else None

    train_ds, val_ds = train_val_datasets(
        args.data_dir, args.fake_data, strong_aug=not args.no_strong_aug,
        data_frac=args.data_frac, subset_seed=args.subset_seed,
    )
    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers, args.seed)
    val_loader = make_loader(val_ds, 256, False, args.num_workers)
    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)

    opt = build_optimizer(model, args.optimizer, args.lr, args.weight_decay, args.momentum)
    sched = warmup_cosine(opt, total_steps, int(args.warmup_epochs * steps_per_epoch))
    mix_cfg = MixConfig(args.mixup_alpha, args.cutmix_alpha, args.mix_prob, 0.5, args.label_smoothing)
    log({"event": "start", "params": count_params(model), "train_size": len(train_ds),
         "val_size": len(val_ds), "steps_per_epoch": steps_per_epoch, "device": str(device), "amp": amp})

    step, history = 0, []
    for epoch in range(args.epochs):
        t0 = time.time()
        step, loss, stop = train_one_epoch(
            model, train_loader, opt, sched, device, NUM_CLASSES, mix_cfg,
            mode=args.mode, teacher=teacher, alpha=args.alpha, T=args.T, amp=amp,
            grad_clip=args.grad_clip, step=step, max_steps=args.max_steps,
        )
        preds, labels = predict(model, val_loader, device, amp, max_batches=2 if args.smoke else None)
        rec = {"epoch": epoch + 1, "step": step, "train_loss": round(loss, 4),
               "val_acc": round(accuracy(preds, labels), 4), "lr": opt.param_groups[0]["lr"],
               "sec": round(time.time() - t0, 1)}
        history.append(rec)
        log(rec)
        if stop:
            break
    return model, history


def main(argv=None):
    args = get_args(argv)
    seed_everything(args.seed, args.deterministic)
    device = pick_device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    log = lambda rec: print(json.dumps(rec), flush=True)
    log({"event": "config", **vars(args)})

    if args.arch == "teacher":
        model, history = train_teacher_head(args, device, amp, log)
    else:
        model, history = train_student(args, device, amp, log)
    return {"args": args, "model": model, "history": history}


if __name__ == "__main__":
    main()
