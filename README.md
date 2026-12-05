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

`runs/<arch>_<mode>_w<width>_f<data_frac>_e<epochs>[_lr<lr>][_a<alpha>_T<T>]_s<seed>/`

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

## Analysis (figures and tables for the report)

```bash
python analyze.py                 # reads runs/, writes results/{figures,tables,summary.json}
python analyze.py --demo          # synthetic runs -> results_demo/ (preview only, NOT real results)
# ResNet-18 from runs/, ViT-S from its rerun folder at lr 2.5e-4:
python analyze.py --runs-dir runs runs_vit_lr2.5e-4 --lr vit_small=2.5e-4
```

Reads only `config.json`, `metrics.json`, `log.jsonl`, `preds.npz` and
`tuning_summary.json`: no GPU or datasets needed. Several runs folders can be read together.
One learning rate is analysed per student (`--lr`, else the recipe default); runs at other
rates are listed as skipped, so two recipes never share a trend line. Partial results work,
and figures whose runs are missing are skipped. Effective robustness (ER) = CIFAR-100-C
accuracy minus the prediction of the architecture's probit trend line, which is fitted on
all its normal runs (trend + 3 main). ER is averaged over the 3 seeds and shown with ± std; the only intervals are the
trend-line bands in fig1b/c (standard least-squares formulas, t with n-2 df).

| Output | Shows |
|---|---|
| `fig1a/b/c_effective_robustness_*` | clean vs CIFAR-100-C on probit axes per architecture, three versions: line only / + confidence band / + confidence and prediction bands |
| `fig2_effective_robustness_bars` | ER of normal vs KD students (mean over 3 seeds), the headline comparison |
| `fig3_per_corruption_er` | KD ER per corruption (mean of 3 seeds, bars like fig2), grouped by family; each corruption uses its own line from figA1; poor fits marked † |
| `fig4_accuracy_vs_severity` | accuracy and accuracy retained vs severity, teacher and all students |
| `figA1-A3` | per-corruption fits (line only, no bands), training curves, KD tuning grid (appendix) |
| `table1_main_results` | clean / C accuracy and ER per model (CSV + LaTeX) |
| `table2_er_tests` | ER of KD, ER gain from KD, ViT minus ResNet gain (seed-averaged) |
| `table3_per_corruption` | per corruption: fit R², accuracy gain, ER, ER gain |

Options: `--poor-fit-r2 0.8`, `--formats pdf png`, `--only <fig names>`.

### Notes on the trend line

- **Confidence band** (fig1b/c): where the *average* trend line could lie, from the uncertainty
  in its slope and intercept. **Prediction band** (fig1c, lighter): where a *single new*
  normally trained model would land, so it also includes how much models scatter around the line.
  A KD student outside the prediction band is a stronger claim than one above the confidence band.
- Each line is fitted on 10 models per architecture (the 3 default-recipe seeds count as 3
  near-identical points). Effective robustness is averaged over seeds and reported as mean ± std,
  as in the KD literature; ± reflects seed variation only, not the line's uncertainty (see fig1b).
- The 300-epoch trend run should keep the KD students inside the fitted range (solid line).
  The teacher sits far beyond it (dashed), so its effective robustness is shown for reference only.
- Per-corruption results are descriptive, since many comparisons are made at once. With 3 seeds and 10 trend
  points, small differences should be read with care.
- **Same-recipe pairs** (table 2, `tableA_kd_pairs.csv`, `kd_pairs` in summary.json): each distilled run
  minus the normal run trained the same way (same width, depth, data fraction and epochs), both scored
  against the same line; the default recipe counts as one pair (seed means). With the weaker distilled
  runs (role `distill_trend`) inside the trend range, this needs no extrapolation, and the training
  setting's own effect on the line cancels. The interval is a t-interval over pairs.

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
analyze.py  report figures / tables from finished runs (analysis/)
engine.py   training step and prediction loop
utils/      Mixup/CutMix, losses, optimizers and recipes, seeding, run I/O
tests/      smoke tests (pytest)
splits/     committed train/val split
```
