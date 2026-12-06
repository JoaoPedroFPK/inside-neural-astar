"""Retrain Neural A*: Model B (the original recipe) and Model C (same recipe, rotated data).

* **Model A** - the checkpoint released with the paper
  (``neural-astar/model/mazes_032_moore_c8``); not trained here.
* **Model B** - upstream's own training entry point
  (``neural-astar/scripts/train.py``) with upstream's own configuration
  (``neural-astar/scripts/config/train.yaml``), unchanged: seed 1234, 50
  epochs, batch 100, RMSprop lr 1e-3, Tmax 0.25, CNN encoder of depth 4 on
  the ``m+`` input (map + start/goal), L1 loss between the search history and
  the optimal path, checkpoint = best validation ``h_mean``. That is the recipe
  that produced Model A (its file name, ``epoch=33-step=272``, is 34 epochs x
  8 batches of 100 of the 800 training maps). The only overrides are where
  outputs go (``logdir``, ``hydra.run.dir``), so the submodule is never written.
* **Model C** - the same command with ``dataset`` pointing at the benchmark
  whose train and valid splits hold all four quarter turns of every map
  (``rotation_experiment/rotated_dataset.py``). Same hyper-parameters and the
  same number of epochs, so C sees 4x the maps per epoch (4x the gradient
  steps); ``--epochs`` changes that if a same-steps comparison is wanted.

Usage:
    python rotation_experiment/train.py --model B
    python rotation_experiment/train.py --model C
    python rotation_experiment/train.py --model B --epochs 1 --tag probe   # timing probe

Checkpoints: ``rotation_experiment/models/<model>_seed<seed>/<dataset>/lightning_logs/version_0/checkpoints/*.ckpt``,
with ``run.json`` (command, seconds, return code) next to them. A model
directory whose run finished (``run.json`` with return code 0) is not retrained
(``--overwrite``); an interrupted run - which leaves a 1-epoch checkpoint
behind - is moved aside and trained again.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from glob import glob
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"
#: upstream's dataset path (relative to the submodule, as in train.yaml)
UPSTREAM_DATASET = "planning-datasets/data/mpd/mazes_032_moore_c8"
ROTATED_DATASET = HERE / "data" / "mazes_032_moore_c8_rot4"
#: upstream's train.yaml seed
UPSTREAM_SEED = 1234
#: the rotation-resistant model as trained for the study, versioned so it can be
#: used without retraining (provenance and sha256 in rotation_resistant.json)
SHIPPED_ROTATION_RESISTANT = HERE / "checkpoints" / "rotation_resistant.ckpt"


def model_dir(model: str, seed: int = UPSTREAM_SEED, tag: str = "") -> Path:
    """Where a retrained model lives."""
    return MODELS_DIR / f"{model}_seed{seed}{('_' + tag) if tag else ''}"


def find_checkpoint(directory: Path) -> Path | None:
    """The most recent checkpoint upstream's ModelCheckpoint left under `directory`, if any."""
    found = glob(str(directory / "**" / "*.ckpt"), recursive=True)
    return Path(max(found, key=os.path.getmtime)) if found else None


def is_complete(directory: Path) -> bool:
    """A model counts as trained only if its run finished: ``run.json`` with return code 0.

    A checkpoint alone is not enough: upstream's ModelCheckpoint writes one
    after the first epoch, so an interrupted run leaves a 1-epoch checkpoint
    behind.
    """
    record = directory / "run.json"
    if not record.exists():
        return False
    run = json.loads(record.read_text())
    return run.get("returncode") == 0 and find_checkpoint(directory) is not None


def resolve_checkpoint(model: str, seed: int = UPSTREAM_SEED) -> Path | None:
    """The checkpoint to use for a model: a finished local training run, else the versioned one.

    A local run (``models/<model>_seed<seed>``) wins, so retraining replaces the
    shipped model; for the rotation-resistant model (``C``) the versioned file
    is the fallback. ``None`` when neither exists.
    """
    directory = model_dir(model, seed)
    if is_complete(directory):
        return find_checkpoint(directory)
    if model == "C" and seed == UPSTREAM_SEED and SHIPPED_ROTATION_RESISTANT.exists():
        return SHIPPED_ROTATION_RESISTANT
    return None


def rel_to_submodule(path: Path) -> str:
    """Path relative to the submodule, with forward slashes (hydra-safe on Windows)."""
    return Path(os.path.relpath(path, config.SUBMODULE_DIR)).as_posix()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=("B", "C"), required=True)
    parser.add_argument("--seed", type=int, default=UPSTREAM_SEED, help="default: upstream's 1234")
    parser.add_argument("--epochs", type=int, default=None, help="default: upstream's 50")
    parser.add_argument("--tag", default="", help="suffix of the model directory (e.g. probe)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    out_dir = model_dir(args.model, args.seed, args.tag)
    if is_complete(out_dir) and not args.overwrite:
        print(f"Model {args.model} already trained: {find_checkpoint(out_dir)} (use --overwrite to retrain)")
        return 0
    if out_dir.exists() and any(out_dir.iterdir()):
        # an interrupted run or --overwrite: keep the old files aside instead of mixing runs
        aside = out_dir.with_name(f"{out_dir.name}_previous_{time.strftime('%Y%m%d_%H%M%S')}")
        out_dir.rename(aside)
        print(f"previous (incomplete or overwritten) run moved to {aside}", flush=True)
    if args.model == "C":
        if not ROTATED_DATASET.with_suffix(".npz").exists():
            print(f"{ROTATED_DATASET}.npz missing: run rotation_experiment/rotated_dataset.py first", file=sys.stderr)
            return 1
        dataset = rel_to_submodule(ROTATED_DATASET)
    else:
        dataset = UPSTREAM_DATASET
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "scripts/train.py",
               f"dataset={dataset}",
               f"seed={args.seed}",
               f"logdir={rel_to_submodule(out_dir)}",
               f"hydra.run.dir={rel_to_submodule(out_dir / 'hydra')}"]
    if args.epochs is not None:
        command.append(f"params.num_epochs={args.epochs}")
    print("running (cwd = neural-astar):", " ".join(command[1:]), flush=True)
    started = time.time()
    log_path = out_dir / "train.log"
    with open(log_path, "w", encoding="utf-8") as log:
        completed = subprocess.run(command, cwd=config.SUBMODULE_DIR, stdout=log, stderr=subprocess.STDOUT)
    seconds = time.time() - started
    ckpt = find_checkpoint(out_dir)
    record = {"model": args.model, "seed": args.seed, "epochs": args.epochs or 50, "dataset": dataset,
              "command": command[1:], "seconds": round(seconds, 1), "returncode": completed.returncode,
              "checkpoint": ckpt.relative_to(HERE).as_posix() if ckpt else None,
              "best_epoch": int(ckpt.name.split("epoch=")[1].split("-")[0]) if ckpt and "epoch=" in ckpt.name else None}
    (out_dir / "run.json").write_text(json.dumps(record, indent=2))
    if completed.returncode != 0 or ckpt is None:
        print(f"training FAILED (return code {completed.returncode}); last lines of {log_path}:", file=sys.stderr)
        print("".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines(True)[-30:]), file=sys.stderr)
        return 1
    print(f"Model {args.model}: {ckpt} in {seconds / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
