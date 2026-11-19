# Does Robustness Transfer? (AI 360)

We distil a frozen DINOv2 ViT-B/14 teacher into two ~11M-parameter students on
CIFAR-100, a CIFAR ResNet-18 and a small ViT, and test everything on
CIFAR-100-C (15 corruptions x 5 severities). The question is which student
inherits more of the teacher's robustness beyond what its clean accuracy
predicts (effective robustness, measured against a trend line of from-scratch
models of the same architecture).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # smoke tests, CPU only, ~3 min (downloads DINOv2 once, ~330 MB)
```

CIFAR-100 downloads automatically into `data/` on the first run. CIFAR-100-C
(~2.7 GB) downloads with `python eval.py --run <run_dir> --download`, or put the
extracted `CIFAR-100-C/` folder in `data/`.

## How to run

Every command writes a folder `runs/<run_name>/`. Re-running the same command
**resumes** an interrupted run from its last epoch and **does nothing** for a
finished run (add `--overwrite` to retrain). Training ends with an evaluation on
the clean test set and CIFAR-100-C.

Check any command first with `--smoke` (5 steps, tiny eval, written to `runs/smoke/`).

**1. Teacher head** (frozen DINOv2 + linear head; run once, before any distillation)
```bash
python train.py --arch teacher
# -> runs/teacher_normal_w1.0_f1.0_e30_s0/weights.pt  (head only, 77k params)
```
The first run caches the frozen CLS features in `data/features/`, so later runs take seconds.

**2. Baseline students** (cross-entropy on labels)
```bash
python train.py --arch resnet18  --mode normal --seed 0
python train.py --arch vit_small --mode normal --seed 0
```

**3. Distilled students** (same recipe as the baseline, plus the KD term)
```bash
TEACHER=runs/teacher_normal_w1.0_f1.0_e30_s0/weights.pt
python train.py --arch resnet18  --mode distill --teacher-head $TEACHER --alpha 0.5 --T 4 --seed 0
python train.py --arch vit_small --mode distill --teacher-head $TEACHER --alpha 0.5 --T 4 --seed 0
```
Main runs: 2 architectures x {normal, distill} x seeds {0, 1, 2} = 12 runs.

**4. Trend-line models** (cheaper from-scratch models; vary width, data fraction, epochs)
```bash
python train.py --arch resnet18  --mode normal --width 0.5  --data-frac 0.5 --epochs 100
python train.py --arch vit_small --mode normal --width 0.25 --data-frac 1.0 --epochs 50
```

**5. Evaluation** (re-run or evaluate later; training already does this)
```bash
python eval.py --run runs/resnet18_normal_w1.0_f1.0_e200_s0
python eval.py --run runs/*_s0 --download     # several runs; fetches CIFAR-100-C if missing
```

Useful flags: `--epochs`, `--lr`, `--batch-size` and the rest of the recipe
(defaults per architecture in `utils/optim.py`), `--num-workers`, `--no-eval`,
`--keep-checkpoint`, `--device`. See `python train.py --help`.

## Outputs

`runs/<arch>_<mode>_w<width>_f<data_frac>_e<epochs>[_a<alpha>_T<T>]_s<seed>/`

| File | Contents | In git? |
|---|---|---|
| `config.json` | every argument, git commit, seed, split-file hash | yes |
| `log.jsonl` | train loss and val accuracy per epoch | yes |
| `metrics.json` | val / test accuracy, CIFAR-100-C mean (15 main), per corruption / severity, extra-4 mean | yes |
| `preds.npz` | int16 predicted labels: `clean`, `<corruption>_s<1-5>` (19 corruptions), plus `labels`, `labels_c` | yes |
| `weights.pt` | fp16 `state_dict` (~22 MB per student; teacher: head only) | no, on Hugging Face (below) |
| `checkpoint.pt` | full resume state; deleted when a run finishes | never |

Analysis should read `preds.npz` and `metrics.json` only, so nothing needs retraining.

### Weights on Hugging Face

`weights.pt` files stay out of git (`*.pt` is gitignored) and go to the team's
Hugging Face Hub model repo instead, in the same `<run_name>/` folders.

```bash
pip install huggingface_hub && hf auth login      # once per machine (or export HF_TOKEN=...)
export HF_REPO=<org>/<repo>

python push_weights.py push --dry-run             # list what would be uploaded
python push_weights.py push                       # after each stage; already-uploaded runs are skipped
python push_weights.py pull [--run NAME ...]      # download into runs/ (sha256-checked)
```

Only finished runs are pushed, never `runs/smoke/` or `--fake-data` / `--fake-teacher`
runs. Each run gets a generated README saying what it is (model, normal or distilled
and from which teacher, alpha/T, epochs, data fraction, seed), its results, the git
commit it was trained from (flagged if the code had uncommitted changes) and the
sha256 of its weights. The repo's front page has a table of every run.

## Reproducibility

- `--seed` sets `random`, `numpy` and `torch` (CPU + CUDA) and the DataLoader
  shuffling / worker seeds. Data order and augmentation depend only on (seed, epoch).
- The 45k/5k train/val split is fixed by `splits/cifar100_train45k_val5k.npz`
  and does not depend on `--seed`.
- Training only reports accuracy on the 5k val set; the test set and CIFAR-100-C
  are used only by `eval.py`.

## Layout

```
datasets/   CIFAR-100 (45k/5k/10k) and CIFAR-100-C loaders
models/     ResNet-18 (CIFAR), small ViT, frozen DINOv2 teacher + linear head
train.py    training (normal / distill / teacher head), run folders, resume
eval.py     clean + CIFAR-100-C evaluation -> preds.npz, metrics.json
engine.py   training step and prediction loop
utils/      Mixup/CutMix, losses, optimizers and recipes, seeding, run I/O
tests/      smoke tests (pytest)
splits/     committed train/val split
```
