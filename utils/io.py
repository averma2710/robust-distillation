"""Run folders: config, metrics, fp16 weights and resumable checkpoints.

runs/<run_name>/
  config.json     every argument + git commit + seed + environment     (commit)
  log.jsonl       one line per epoch                                    (commit)
  metrics.json    final val / test / CIFAR-100-C accuracy                (commit)
  preds.npz       int16 predicted labels: clean + every corruption/sev  (commit)
  weights.pt      fp16 state_dict (teacher: head only)                  (main runs only, see README)
  checkpoint.pt   full resume state                                     (never committed)
"""

import hashlib
import json
import os
import random
import subprocess
from datetime import datetime, timezone

import numpy as np
import torch
from torch import nn

from utils.optim import RECIPES

CONFIG, METRICS, LOG = "config.json", "metrics.json", "log.jsonl"
WEIGHTS, CHECKPOINT, PREDS = "weights.pt", "checkpoint.pt", "preds.npz"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_name(args) -> str:
    """e.g. resnet18_distill_w1.0_f1.0_e200_a0.5_T4.0_s0

    A learning rate other than the architecture's default in utils/optim.py adds
    `_lr<rate>` after the epochs (vit_small_normal_w1.0_f1.0_e200_lr0.00025_s0), so runs
    that differ only in learning rate never share a folder. Runs at the default rate keep
    the names they always had. Keep the defaults fixed: change the rate with --lr.
    """
    parts = [args.arch, args.mode, f"w{args.width}"]
    if args.depth is not None:
        parts.append(f"d{args.depth}")
    parts += [f"f{args.data_frac}", f"e{args.epochs}"]
    lr = getattr(args, "lr", None)  # None: an args object without a recipe (analysis/synthetic.py)
    if lr is not None and lr != RECIPES[args.arch]["lr"]:
        parts.append(f"lr{lr:g}")
    if args.mode == "distill":
        parts += [f"a{args.alpha}", f"T{args.T}"]
    parts.append(f"s{args.seed}")
    return "_".join(parts)


def git_info() -> dict:
    def git(*cmd):
        try:
            return subprocess.check_output(["git", *cmd], cwd=REPO_ROOT, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None

    status = git("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(status) if status is not None else None}


def file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def write_json(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
    os.replace(tmp, path)  # atomic: never leaves a half-written file


def read_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def update_json(path: str, **fields) -> dict:
    obj = read_json(path) if os.path.exists(path) else {}
    obj.update(fields)
    write_json(path, obj)
    return obj


def append_log(run_dir: str, rec: dict) -> None:
    with open(os.path.join(run_dir, LOG), "a") as f:
        f.write(json.dumps(rec) + "\n")


def save_config(run_dir: str, args, extra: dict) -> None:
    from datasets.cifar import SPLIT_FILE

    cfg = {
        **vars(args),
        **git_info(),
        **extra,
        "split_file": os.path.relpath(SPLIT_FILE, REPO_ROOT),
        "split_sha256": file_sha256(SPLIT_FILE),
        "torch_version": torch.__version__,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(os.path.join(run_dir, CONFIG), cfg)


# ---------------------------------------------------------------- weights (fp16)
def trainable_state_dict(model: nn.Module) -> dict:
    """Teacher: only the linear head (the frozen backbone is reloaded from torch.hub)."""
    if hasattr(model, "head_state_dict"):
        return {f"head.{k}": v for k, v in model.head_state_dict().items()}
    return model.state_dict()


def save_weights(run_dir: str, model: nn.Module) -> str:
    state = {
        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        for k, v in trainable_state_dict(model).items()
    }
    path = os.path.join(run_dir, WEIGHTS)
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)
    return path


def load_weights(model: nn.Module, path: str) -> nn.Module:
    """Loads fp16 weights into a float32 model (casts back to the model's dtypes)."""
    state = torch.load(path, map_location="cpu")
    if hasattr(model, "head_state_dict"):
        model.head.load_state_dict({k.removeprefix("head."): v.float() for k, v in state.items()})
    else:
        ref = model.state_dict()
        model.load_state_dict({k: v.to(ref[k].dtype) for k, v in state.items()})
    return model


# ---------------------------------------------------------------- checkpoints (resume)
def rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(run_dir: str, model, optimizer, scheduler, epoch: int, step: int, history: list) -> None:
    path = os.path.join(run_dir, CHECKPOINT)
    torch.save(
        {
            "model": trainable_state_dict(model),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "step": step,
            "history": history,
            "rng": rng_state(),
        },
        path + ".tmp",
    )
    os.replace(path + ".tmp", path)  # a crash mid-save keeps the previous checkpoint


def load_checkpoint(run_dir: str, model, optimizer, scheduler) -> dict:
    ckpt = torch.load(os.path.join(run_dir, CHECKPOINT), map_location="cpu", weights_only=False)
    if hasattr(model, "head_state_dict"):
        model.head.load_state_dict({k.removeprefix("head."): v for k, v in ckpt["model"].items()})
    else:
        model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt["scheduler"] is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    set_rng_state(ckpt["rng"])
    return ckpt
