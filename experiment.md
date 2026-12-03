# Experiments

**Question:** does distilling from a frozen foundation model (DINOv2 ViT-B/14) transfer
out-of-distribution corruption robustness to students of a different architecture
(CIFAR ResNet-18, small ViT), beyond what clean accuracy predicts?

## Protocol
- **Teacher:** frozen DINOv2 ViT-B/14 (86M) + trainable linear head (768 -> 100), 30 epochs.
- **Students (~11M params, 200 epochs):** CIFAR ResNet-18 and ViT-Small, each trained
  normally and with KD, 3 seeds each.
- **Evaluation:** 15 main CIFAR-100-C corruptions x 5 severities (final test only). The 4
  extra corruptions (speckle_noise, gaussian_blur, spatter, saturate) are used only for
  tuning tie-breaks.
- All accuracy values (`val_acc`, `test_acc`, ...) are fractions in [0, 1].

## Setup
Run `run_experiments.py` from the repo root. 

All runs write to `runs/<run_name>/` with
`<arch>_<mode>_w<width>_f<data_frac>_e<epochs>[_lr<lr>][_a<alpha>_T<T>]_s<seed>`.
`_lr<lr>` appears only when `--lr` differs from the architecture's default in `utils/optim.py`.
Every stage is safe to re-run: finished runs are skipped, interrupted runs resume from
`checkpoint.pt`, and `--overwrite` forces a retrain. See "If something fails" below.

## Stage 0: smoke test
    python run_experiments.py --smoke                  # real DINOv2 (needs torch.hub download)
    python run_experiments.py --smoke --fake-teacher   # tiny random backbone, instant

Runs all 5 pipelines (teacher, ResNet-18 normal/distill, ViT-Small normal/distill) for
1 epoch / 5 steps with a tiny eval, to check training, checkpointing, eval and the
teacher-head hand-off.
- Full check (Kai, GPU machine): real teacher. The first run downloads DINOv2.
- Quick check (dev machines): add `--fake-teacher`.

If real CIFAR-100-C is missing, a small random stand-in is generated in a temp folder and
deleted afterward. Outputs go to `runs/smoke/` and are not used in any analysis.

## Stage 1: teacher head
    python run_experiments.py --stage teacher

Trains the linear head on frozen DINOv2 CLS features (cached in `data/features/`),
30 epochs, seed 0. Output: `runs/teacher_normal_w1.0_f1.0_e30_s0/weights.pt`. The
teacher is also evaluated on clean test and CIFAR-100-C, which gives the "how much
robustness is there to inherit" number. This evaluation is the heaviest one (about 950k
images through DINOv2 at 224x224).

## Stage 2: KD hyperparameter tuning
    python run_experiments.py --stage tune

4 ResNet-18 distill runs (seed 0), grid alpha in {0.5, 0.9} x T in {2.0, 4.0}. The
OFA-KD default (0.5, 4.0) is tested against a higher teacher weight and a sharper
temperature, since our DINOv2 teacher (~91%) is much stronger than typical CIFAR teachers.

**Selection rule (no test leakage):** rank by `val_acc`, the final-epoch accuracy on the 5k
clean val split. This is the same model that is saved as `weights.pt` and evaluated.
Candidates within 0.005 of the best are tied; break ties
with `extra_mean` (mean over the 4 holdout corruptions). The 15 main corruptions and the
test set are never used. Result: `runs/tuning_summary.json` (`best_alpha`, `best_T`,
`winning_run_name`, plus all four candidates for auditing). Commit this file: the
analysis needs it.

## Stage 3: main runs (12)
    python run_experiments.py --stage main

Seeds 0, 1, 2 for each of: ResNet-18 normal, ResNet-18 distill, ViT-Small normal,
ViT-Small distill. Both distill rows use the winning (alpha, T) from stage 2. ResNet-18
distill seed 0 is the same run as the winning stage-2 run, so it is skipped and costs no
GPU time.

To rerun one student only (for example with a changed recipe), add `--arch`:

    python run_experiments.py --stage main --arch vit_small --runs-dir runs_vit_lr2.5e-4 --lr 2.5e-4

Without `--arch`, both students run, and any recipe flag passed through (such as `--lr`)
applies to both. A recipe change needs its own `--runs-dir`, because run names don't
include the learning rate or other recipe settings. That folder needs `tuning_summary.json`
and the teacher head before this stage runs. Copy them from `runs/` so the existing alpha, T
and teacher are reused:

    D=runs_vit_lr2.5e-4
    mkdir -p $D/teacher_normal_w1.0_f1.0_e30_s0
    cp runs/tuning_summary.json $D/
    cp runs/teacher_normal_w1.0_f1.0_e30_s0/weights.pt $D/teacher_normal_w1.0_f1.0_e30_s0/

## Stage 4: trend-line baselines
    python run_experiments.py --stage trend
    python run_experiments.py --stage trend --arch vit_small   # one architecture only

Cheaper from-scratch runs (`--mode normal --seed 0`) used to fit the probit
effective-robustness baseline. One factor changes at a time, the rest stay at the default
recipe. The same 7 variants run for ResNet-18 and ViT-Small (14 runs total):
- width: 0.25, 0.5
- data fraction: 0.25, 0.5 (fixed subset, `--subset-seed 0`)
- epochs: 50, 100, 300 (300 is a strong run, so the line reaches toward the KD students)

**Points on each architecture's line (for analysis):** the 7 trend runs plus the 3 normal
full-size runs from stage 3 (seeds 0, 1, 2; w1.0, f1.0, e200), which are not rerun here.
KD students are never part of the fit: they are compared against this line.

**Splitting across machines:** use `--arch` to run one architecture per machine. On Colab,
point `--runs-dir` at persistent storage (for example Drive), because interrupted runs
only resume if `checkpoint.pt` survives.

## Common options
    --data-dir DIR  --runs-dir DIR  --cifar-c-dir DIR

`train.py` uses CUDA automatically when it is available. Any other flag (including
`--device`, if you ever need it) is passed through to `train.py`. Example dry run of a
real stage:

    python run_experiments.py --stage main --epochs 1 --max-steps 5 --runs-dir runs_dry

Do not pass `--epochs` for real runs: it would also override the teacher's 30 epochs.
For a dry run of stages 2-3, run the teacher stage with the same flags and `--runs-dir`
first.

## If something fails
Re-run the same command. Finished runs are skipped, interrupted runs resume from their last
epoch, and a finished run with missing evaluation gets only its evaluation redone
(a `[repair]` line is printed).
Two cases need a human: a non-finite loss (it will likely recur, so check that run first),
and "Cannot resume ... settings differ" (fix the flags, or add `--overwrite`).