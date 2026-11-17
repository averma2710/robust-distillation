"""Evaluate a trained run on the clean test set and CIFAR-100-C.

  python eval.py --run runs/resnet18_normal_w1.0_f1.0_e200_s0
  python eval.py --run runs/*_s0              # several runs
  python eval.py --run runs/X --download      # fetch CIFAR-100-C (~2.7 GB) first

Writes into the run folder:
  preds.npz     int16 predicted labels. Keys: 'clean', '<corruption>_s<1..5>' for all
                15 main + 4 extra corruptions, plus 'labels' / 'labels_c' (true labels).
  metrics.json  adds test_acc, cifar100c_mean (15 main corruptions x 5 severities),
                per-corruption / per-severity means, and extra_mean (4 extra, kept separate).

Analysis should read preds.npz / metrics.json; nothing needs re-running.
"""

import argparse
import os
from typing import Optional

import numpy as np
import torch

from datasets.cifar_c import EXTRA_CORRUPTIONS, MAIN_CORRUPTIONS, CIFAR100C, ensure_cifar100c_downloaded
from engine import accuracy, predict
from models import build_model
from models.teacher import DINOv2Teacher, FakeBackbone
from utils.data import make_loader, test_dataset
from utils.io import CONFIG, METRICS, PREDS, WEIGHTS, load_weights, read_json, update_json

SEVERITIES = (1, 2, 3, 4, 5)


def load_run_model(run_dir: str, device: torch.device):
    cfg = read_json(os.path.join(run_dir, CONFIG))
    if cfg["arch"] == "teacher":
        model = DINOv2Teacher(100, backbone=FakeBackbone() if cfg.get("fake_teacher") else None)
    else:
        extra = {"drop_path": cfg["drop_path"]} if cfg["arch"] == "vit_small" else {}
        model = build_model(cfg["arch"], 100, width=cfg["width"], depth=cfg["depth"], **extra)
    load_weights(model, os.path.join(run_dir, WEIGHTS))
    return model.to(device).eval(), cfg


def evaluate_run(
    run_dir: str,
    data_dir: str = "./data",
    cifar_c_dir: Optional[str] = None,
    device: Optional[torch.device] = None,
    batch_size: int = 512,
    num_workers: int = 4,
    skip_missing_c: bool = False,
    max_batches: Optional[int] = None,
) -> dict:
    """Predict on clean test + CIFAR-100-C, write preds.npz, merge results into metrics.json."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    model, cfg = load_run_model(run_dir, device)

    def run(ds):
        loader = make_loader(ds, batch_size, train=False, num_workers=num_workers)
        return predict(model, loader, device, amp, max_batches=max_batches)

    preds = {}
    preds["clean"], preds["labels"] = run(test_dataset(data_dir, fake=cfg.get("fake_data", False)))
    metrics = {"test_acc": accuracy(preds["clean"], preds["labels"])}
    print(f"[{os.path.basename(run_dir)}] clean test acc {metrics['test_acc']:.4f}", flush=True)

    c_dir = cifar_c_dir or os.path.join(data_dir, "CIFAR-100-C")
    if not os.path.exists(os.path.join(c_dir, "labels.npy")):
        if not skip_missing_c:
            raise FileNotFoundError(f"CIFAR-100-C not found at {c_dir}; run eval.py with --download")
        print(f"WARNING: CIFAR-100-C not found at {c_dir}; skipped. Re-run eval.py later.", flush=True)
        metrics["cifar100c_mean"] = None
    else:
        n_per_sev = len(np.load(os.path.join(c_dir, "labels.npy"), mmap_mode="r")) // len(SEVERITIES)
        acc = {}
        for c in MAIN_CORRUPTIONS + EXTRA_CORRUPTIONS:
            for s in SEVERITIES:
                ds = CIFAR100C(c_dir, c, s, normalize=False, n_per_severity=n_per_sev)
                p, y = run(ds)
                preds[f"{c}_s{s}"] = p
                preds.setdefault("labels_c", y)
                acc[(c, s)] = accuracy(p, y)
            print(f"  {c:18s} " + " ".join(f"{acc[(c, s)]:.3f}" for s in SEVERITIES), flush=True)

        def mean(cs, ss=SEVERITIES):
            return float(np.mean([acc[(c, s)] for c in cs for s in ss]))

        metrics.update(
            cifar100c_mean=mean(MAIN_CORRUPTIONS),
            cifar100c_per_corruption={c: mean([c]) for c in MAIN_CORRUPTIONS},
            cifar100c_per_severity={str(s): mean(MAIN_CORRUPTIONS, [s]) for s in SEVERITIES},
            extra_mean=mean(EXTRA_CORRUPTIONS),
            extra_per_corruption={c: mean([c]) for c in EXTRA_CORRUPTIONS},
        )
        print(f"  CIFAR-100-C mean (15 main): {metrics['cifar100c_mean']:.4f}   "
              f"extra (4): {metrics['extra_mean']:.4f}", flush=True)

    np.savez_compressed(os.path.join(run_dir, PREDS), **preds)
    return update_json(os.path.join(run_dir, METRICS), **metrics)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", nargs="+", required=True, help="run folder(s) containing config.json + weights.pt")
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--cifar-c-dir", default=None, help="default: <data-dir>/CIFAR-100-C")
    p.add_argument("--download", action="store_true", help="download CIFAR-100-C if missing")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    if args.download and args.cifar_c_dir is None:
        ensure_cifar100c_downloaded(args.data_dir, download=True)
    device = torch.device(args.device) if args.device else None
    return [
        evaluate_run(r, args.data_dir, args.cifar_c_dir, device, args.batch_size, args.num_workers)
        for r in args.run
    ]


if __name__ == "__main__":
    main()
