"""Upload trained weights to the team's Hugging Face Hub repo, and download them again.

  python push_weights.py push --repo ORG/NAME [--dry-run] [--run NAME ...]
  python push_weights.py pull --repo ORG/NAME [--run NAME ...]

(or set HF_REPO=ORG/NAME instead of --repo). Log in once with `hf auth login`,
or set HF_TOKEN.

Layout on the Hub mirrors runs/:

  README.md                  table of every run (generated)
  index.json                 one entry per run: settings, results, code commit, weights sha256
  <run_name>/weights.pt      fp16 state_dict (teacher: head only)
  <run_name>/config.json     every training argument, git commit, split hash
                             (absolute paths shortened, so no usernames / folder layout go public)
  <run_name>/metrics.json    val / test / CIFAR-100-C results
  <run_name>/README.md       what the run is, its results and where it came from (generated)

Only finished runs are pushed. Smoke runs and runs with --fake-data / --fake-teacher are
never pushed. Runs whose weights are already on the Hub are skipped, so it is safe to
push after every stage.
"""
import argparse
import json
import os
from typing import Optional

from utils.io import CONFIG, METRICS, WEIGHTS, file_sha256, read_json

INDEX, CARD = "index.json", "README.md"
RECIPE_KEYS = ("optimizer", "lr", "weight_decay", "batch_size", "warmup_epochs", "drop_path")

ARCH_NAMES = {"resnet18": "CIFAR ResNet-18", "vit_small": "small ViT", "teacher": "DINOv2 ViT-B/14 teacher"}


# ------------------------------------------------------------------ which runs, and what they are
def skip_reason(run_dir: str) -> Optional[str]:
    """None if the run should be pushed, else why not."""
    if not os.path.exists(os.path.join(run_dir, WEIGHTS)):
        return "no weights.pt"
    for f in (CONFIG, METRICS):
        if not os.path.exists(os.path.join(run_dir, f)):
            return f"no {f}"
    cfg, m = read_json(os.path.join(run_dir, CONFIG)), read_json(os.path.join(run_dir, METRICS))
    if not m.get("train_finished"):
        return "not finished"
    if cfg.get("smoke") or cfg.get("fake_data") or cfg.get("fake_teacher"):
        return "smoke / fake-data / fake-teacher run"
    return None


def local_runs(runs_dir: str, only=None):
    """(pushable run names, {name: reason} for the rest). Skips runs/smoke/."""
    names = sorted(d for d in os.listdir(runs_dir)
                   if d != "smoke" and os.path.isdir(os.path.join(runs_dir, d)))
    if only:
        missing = set(only) - set(names)
        if missing:
            raise SystemExit(f"Not found in {runs_dir}: {', '.join(sorted(missing))}")
        names = [n for n in names if n in only]
    ok, skipped = [], {}
    for n in names:
        reason = skip_reason(os.path.join(runs_dir, n))
        if reason is None:
            ok.append(n)
        else:
            skipped[n] = reason
    return ok, skipped


def teacher_run_name(cfg: dict) -> Optional[str]:
    """runs/<teacher_run>/weights.pt -> <teacher_run>."""
    path = cfg.get("teacher_head")
    return os.path.basename(os.path.dirname(os.path.normpath(path))) if path else None


def public_config(cfg: dict) -> dict:
    """config.json as uploaded: absolute paths (which can contain usernames, e.g.
    /home/<user>/...) are cut down to their last part. The teacher head keeps its run folder,
    so it still says which teacher was used."""
    out = {}
    for k, v in cfg.items():
        if isinstance(v, str) and os.path.isabs(v):
            v = "…/" + (f"{teacher_run_name(cfg)}/{os.path.basename(v)}" if k == "teacher_head"
                        else os.path.basename(os.path.normpath(v)))
        out[k] = v
    return out


def run_entry(run_dir: str) -> dict:
    """Everything the index and model card need about one run."""
    cfg, m = read_json(os.path.join(run_dir, CONFIG)), read_json(os.path.join(run_dir, METRICS))
    weights = os.path.join(run_dir, WEIGHTS)
    distill = cfg["mode"] == "distill"
    return {
        "run_name": os.path.basename(os.path.normpath(run_dir)),
        "arch": cfg["arch"], "mode": cfg["mode"], "width": cfg["width"], "depth": cfg.get("depth"),
        "data_frac": cfg["data_frac"], "epochs": cfg["epochs"], "seed": cfg["seed"],
        "alpha": cfg["alpha"] if distill else None, "T": cfg["T"] if distill else None,
        "teacher_run": teacher_run_name(cfg) if distill else None,
        "recipe": {k: cfg.get(k) for k in RECIPE_KEYS},
        "val_acc": m.get("val_acc"), "test_acc": m.get("test_acc"),
        "cifar100c_mean": m.get("cifar100c_mean"), "extra_mean": m.get("extra_mean"),
        "params": m.get("params"), "train_hours": m.get("train_hours"),
        "git_commit": cfg.get("git_commit"), "git_dirty": cfg.get("git_dirty"),
        "created": cfg.get("created"), "torch_version": cfg.get("torch_version"),
        "split_sha256": cfg.get("split_sha256"),
        "weights_sha256": file_sha256(weights), "weights_mb": round(os.path.getsize(weights) / 1e6, 1),
    }


def describe(e: dict) -> str:
    """One plain-English sentence saying what the run is."""
    if e["arch"] == "teacher":
        return (f"Linear head (768 -> 100) trained for {e['epochs']} epochs (seed {e['seed']}) on frozen "
                f"DINOv2 ViT-B/14 CLS features. Only the head is stored here; the backbone is "
                f"reloaded from torch.hub (facebookresearch/dinov2).")
    model = f"{ARCH_NAMES.get(e['arch'], e['arch'])} (width {e['width']}"
    model += f", depth {e['depth']})" if e["depth"] else ")"
    how = (f"distilled from the teacher run `{e['teacher_run']}` (alpha={e['alpha']}, T={e['T']})"
           if e["mode"] == "distill" else "trained from scratch with cross-entropy (no teacher)")
    return (f"{model}, {how}, for {e['epochs']} epochs on {e['data_frac'] * 100:g}% of the 45k "
            f"CIFAR-100 train split, seed {e['seed']}{_recipe_words(e)}.")


def _recipe_words(e: dict) -> str:
    r = e.get("recipe") or {}
    if r.get("lr") is None:
        return ""
    return f", {(r.get('optimizer') or '').upper() or 'optimizer'} at learning rate {r['lr']:g}"


def _lr(e: dict) -> str:
    lr = (e.get("recipe") or {}).get("lr")
    return "–" if lr is None else f"{lr:g}"


def _same_run(old: Optional[dict], new: dict) -> bool:
    """True when the weights and results are unchanged. The recipe is left out, so runs
    pushed before it was recorded get it added to their cards without a new weights upload."""
    strip = lambda d: {k: v for k, v in d.items() if k != "recipe"}
    return old is not None and strip(old) == strip(new)


# ------------------------------------------------------------------ generated cards
def _pct(x) -> str:
    return "–" if x is None else f"{100 * x:.2f}%"


def _commit(e: dict, code_url: Optional[str]) -> str:
    c = e.get("git_commit") or "unknown"
    s = f"[`{c[:7]}`]({code_url.rstrip('/')}/tree/{c})" if code_url and c != "unknown" else f"`{c[:7]}`"
    return s + (" ⚠ trained with uncommitted changes" if e.get("git_dirty") else "")


def run_card(e: dict, repo_id: str, code_url: Optional[str] = None) -> str:
    name = e["run_name"]
    tags = ["knowledge-distillation", "robustness", "cifar-100-c", e["arch"], e["mode"]]
    lines = [
        "---", "library_name: pytorch", "datasets:", "- cifar100", "tags:",
        *[f"- {t}" for t in tags], "---", "",
        f"# {name}", "", describe(e), "",
        "| Metric | Value |", "|---|---|",
        f"| Val accuracy (5k held-out train images) | {_pct(e['val_acc'])} |",
        f"| Test accuracy (CIFAR-100, 10k) | {_pct(e['test_acc'])} |",
        f"| CIFAR-100-C mean (15 corruptions x 5 severities) | {_pct(e['cifar100c_mean'])} |",
        f"| CIFAR-100-C extra-4 mean | {_pct(e['extra_mean'])} |",
        "",
        "## Where it came from", "",
        f"- Code: commit {_commit(e, code_url)}",
        f"- Trained: {e.get('created') or 'unknown'}, torch {e.get('torch_version') or '?'}"
        + (f", {e['train_hours']} h" if e.get("train_hours") is not None else ""),
        f"- Train/val split: `splits/cifar100_train45k_val5k.npz`, sha256 `{(e.get('split_sha256') or '?')[:16]}…`",
        f"- Weights: fp16, {e['weights_mb']} MB, {e['params']:,} parameters, sha256 `{e['weights_sha256']}`"
        if e.get("params") else f"- Weights: fp16, {e['weights_mb']} MB, sha256 `{e['weights_sha256']}`",
    ]
    if e.get("teacher_run"):
        lines.append(f"- Teacher: [`{e['teacher_run']}`](../{e['teacher_run']})")
    lines += [
        "- Every training argument: [`config.json`](config.json); all results: [`metrics.json`](metrics.json)",
        "",
        "## Load", "",
        "From a checkout of the project code:", "",
        "```bash",
        f"python push_weights.py pull --repo {repo_id} --run {name}",
        "```", "```python",
        "from eval import load_run_model",
        f'model, cfg = load_run_model("runs/{name}", "cpu")',
        "```", "",
    ]
    return "\n".join(lines)


def index_card(index: dict, repo_id: str, code_url: Optional[str] = None) -> str:
    runs = index.get("runs", {})
    lines = [
        "---", "library_name: pytorch", "datasets:", "- cifar100",
        "tags:", "- knowledge-distillation", "- robustness", "- cifar-100-c", "---", "",
        "# Does Robustness Transfer? Trained weights", "",
        "A frozen DINOv2 ViT-B/14 teacher (+ linear head) distilled into two ~11M-parameter "
        "CIFAR-100 students (CIFAR ResNet-18, small ViT), plus from-scratch baselines and "
        "trend-line models. Each folder is one training run; its README says exactly what it is "
        "and which code commit produced it.", "",
        f"Download: `python push_weights.py pull --repo {repo_id} [--run NAME]` from the project code.", "",
        "| Run | Model | Mode | LR | α | T | Seed | Test acc | C-100-C mean | Commit |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in sorted(runs):
        e = runs[name]
        lines.append(
            f"| [`{name}`]({name}) | {ARCH_NAMES.get(e['arch'], e['arch'])} w{e['width']} "
            f"f{e['data_frac']} e{e['epochs']} | {e['mode']} | {_lr(e)} | {e['alpha'] if e['alpha'] is not None else '–'} "
            f"| {e['T'] if e['T'] is not None else '–'} | {e['seed']} | {_pct(e['test_acc'])} "
            f"| {_pct(e['cifar100c_mean'])} | {_commit(e, code_url)} |")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ the Hub (wrapped so tests can fake it)
class Hub:
    def __init__(self, repo_id: str):
        from huggingface_hub import HfApi

        self.repo_id, self.api = repo_id, HfApi()

    def ensure_repo(self, private: bool) -> None:
        self.api.create_repo(self.repo_id, private=private, exist_ok=True)

    def read_index(self):
        """(index, revision). The revision is passed back to commit() so two machines pushing
        at once fail loudly instead of overwriting each other's index."""
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError

        revision = self.api.model_info(self.repo_id).sha
        try:
            path = hf_hub_download(self.repo_id, INDEX, revision=revision)
        except EntryNotFoundError:
            return {"runs": {}}, revision
        return read_json(path), revision

    def commit(self, files: dict, message: str, description: str, parent: Optional[str]) -> str:
        from huggingface_hub import CommitOperationAdd

        ops = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=src) for p, src in files.items()]
        info = self.api.create_commit(self.repo_id, ops, commit_message=message,
                                      commit_description=description, parent_commit=parent)
        return info.commit_url

    def download(self, patterns, local_dir: str) -> None:
        from huggingface_hub import snapshot_download

        snapshot_download(self.repo_id, allow_patterns=patterns, local_dir=local_dir)


# ------------------------------------------------------------------ push / pull
def push(hub, runs_dir: str, only=None, dry_run=False, private=False, code_url=None):
    names, skipped = local_runs(runs_dir, only)
    for n, why in skipped.items():
        print(f"skip  {n}: {why}")
    entries = {n: run_entry(os.path.join(runs_dir, n)) for n in names}
    for n, e in entries.items():
        if e["git_dirty"]:
            print(f"warn  {n}: trained with uncommitted code changes (labelled in its README)")

    if dry_run:
        for n, e in entries.items():
            print(f"would push  {n}  ({e['weights_mb']} MB, commit {(e['git_commit'] or '?')[:7]})")
        return {"pushed": list(entries), "skipped": skipped, "dry_run": True}

    hub.ensure_repo(private)
    index, revision = hub.read_index()
    index.setdefault("runs", {})
    changed = [n for n, e in entries.items() if not _same_run(index["runs"].get(n), e)]
    relabel = [n for n, e in entries.items() if n not in changed and index["runs"][n] != e]
    for n in sorted(set(entries) - set(changed) - set(relabel)):
        print(f"same  {n}: already on the Hub")
    for n in sorted(relabel):
        print(f"card  {n}: weights already on the Hub; updating its recipe in the cards")
    if not changed and not relabel:
        print("Nothing new to push.")
        return {"pushed": [], "skipped": skipped}

    files = {}
    for n in relabel:
        index["runs"][n] = entries[n]
        files[f"{n}/{CARD}"] = run_card(entries[n], hub.repo_id, code_url).encode()
    for n in changed:
        d = os.path.join(runs_dir, n)
        index["runs"][n] = entries[n]
        files.update({f"{n}/{WEIGHTS}": os.path.join(d, WEIGHTS),
                      f"{n}/{CONFIG}": (json.dumps(public_config(read_json(os.path.join(d, CONFIG))),
                                                   indent=2) + "\n").encode(),
                      f"{n}/{METRICS}": os.path.join(d, METRICS),
                      f"{n}/{CARD}": run_card(entries[n], hub.repo_id, code_url).encode()})
    files[INDEX] = (json.dumps(index, indent=2, sort_keys=True) + "\n").encode()
    files[CARD] = index_card(index, hub.repo_id, code_url).encode()

    commits = sorted({(entries[n]["git_commit"] or "unknown")[:7] for n in changed})
    message = (f"Add {len(changed)} run(s) from code {', '.join(commits)}" if changed
               else f"Add the training recipe to {len(relabel)} run card(s)")
    url = hub.commit(files, message, "\n".join(f"- {n}" for n in changed + relabel), parent=revision)
    print(f"Pushed {len(changed)} run(s), updated {len(relabel)} card(s): {url}")
    return {"pushed": changed, "relabelled": relabel, "skipped": skipped, "url": url}


def pull(hub, runs_dir: str, only=None):
    index, _ = hub.read_index()
    runs = index.get("runs", {})
    names = sorted(only or runs)
    missing = [n for n in names if n not in runs]
    if missing:
        raise SystemExit(f"Not on the Hub: {', '.join(missing)}")
    hub.download([f"{n}/{f}" for n in names for f in (WEIGHTS, CONFIG, METRICS)], runs_dir)
    for n in names:  # the file must be the one the index describes
        got = file_sha256(os.path.join(runs_dir, n, WEIGHTS))
        if got != runs[n]["weights_sha256"]:
            raise SystemExit(f"{n}: downloaded weights.pt does not match its sha256 in {INDEX}")
        print(f"ok    {n}")
    return names


def main(argv=None, hub=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["push", "pull"])
    p.add_argument("--repo", default=os.environ.get("HF_REPO"), help="ORG/NAME (default: $HF_REPO)")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--run", nargs="+", default=None, help="only these run names")
    p.add_argument("--dry-run", action="store_true", help="push: list what would be uploaded")
    p.add_argument("--private", action="store_true", help="push: create the repo as private")
    p.add_argument("--code-url", default=None,
                   help="push: link commits in the READMEs, e.g. https://github.com/ORG/REPO")
    args = p.parse_args(argv)
    if not args.repo and not (args.command == "push" and args.dry_run):
        p.error("give --repo ORG/NAME or set HF_REPO")
    if args.command == "push" and not os.path.isdir(args.runs_dir):
        p.error(f"{args.runs_dir} does not exist")

    hub = hub or (Hub(args.repo) if args.repo else None)
    if args.command == "push":
        return push(hub, args.runs_dir, args.run, args.dry_run, args.private, args.code_url)
    return pull(hub, args.runs_dir, args.run)


if __name__ == "__main__":
    main()
