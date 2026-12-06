"""Training data for Model C: the maze benchmark with every map turned by 0/90/180/270 degrees.

Model C is trained exactly like Model B (upstream's recipe, see
``rotation_experiment/train.py``); only the data differ. The ``train`` and
``valid`` splits are replaced by their four quarter turns (800 -> 3200 and
100 -> 400 maps), the ``test`` split is copied unchanged (it is never used in
training). Validation is rotated too, because upstream keeps the checkpoint
with the best validation ``h_mean``: an unrotated validation split would pick
the epoch that is best at 0 degrees only.

Each benchmark entry has four arrays (upstream ``MazeDataset._process``):

* ``map_designs`` ``(N, H, W)`` and ``goal_maps`` ``(N, 1, H, W)`` - turned with
  ``np.rot90`` like the maps of the rotation experiment;
* ``opt_dists`` ``(N, 1, H, W)`` - distances do not depend on orientation, so
  they are just turned;
* ``opt_policies`` ``(N, 8, 1, H, W)`` - one-hot *directions*. Turning the
  array is not enough: the direction itself turns. One counter-clockwise
  quarter turn sends cell ``(r, c)`` to ``(W-1-c, r)``, so a move ``(dr, dc)``
  becomes ``(-dc, dr)``; channel ``i`` of the turned policy is written to the
  channel of the turned move (`rotate_policy`). Upstream builds the training
  target (``opt_traj``) by walking this policy from a random start, so a wrong
  permutation would silently teach wrong paths; `check_policy` verifies on
  every turned map that each reachable cell's action steps to a neighbour
  exactly one move closer to the goal.

Usage:
    python rotation_experiment/rotated_dataset.py
    -> rotation_experiment/data/mazes_032_moore_c8_rot4.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import ACTION_TO_MOVE  # noqa: E402  (upstream's action order)

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "data" / "mazes_032_moore_c8_rot4.npz"
SPLITS: Dict[str, int] = {"train": 0, "valid": 4, "test": 8}
ROTATED_SPLITS = ("train", "valid")


def action_permutation(k: int) -> np.ndarray:
    """``perm[i]`` = the action whose move is action ``i``'s move turned by `k` quarter turns."""
    index = {move: i for i, move in enumerate(ACTION_TO_MOVE)}
    perm = np.empty(len(ACTION_TO_MOVE), dtype=int)
    for i, (dr, dc) in enumerate(ACTION_TO_MOVE):
        for _ in range(k % 4):
            dr, dc = -dc, dr
        perm[i] = index[(dr, dc)]
    return perm


def rotate_policy(policies: np.ndarray, k: int) -> np.ndarray:
    """Turn ``(N, 8, 1, H, W)`` one-hot policies by `k` counter-clockwise quarter turns."""
    turned = np.rot90(policies, k, axes=(-2, -1))
    out = np.empty_like(turned)
    out[:, action_permutation(k)] = turned
    return np.ascontiguousarray(out)


def rotate_split(arrays: Tuple[np.ndarray, ...], k: int) -> Tuple[np.ndarray, ...]:
    """One split's four arrays turned by `k` quarter turns."""
    maps, goals, policies, dists = arrays
    turn = lambda a: np.ascontiguousarray(np.rot90(a, k, axes=(-2, -1)))  # noqa: E731
    return turn(maps), turn(goals), rotate_policy(policies, k), turn(dists)


def check_policy(maps: np.ndarray, policies: np.ndarray, dists: np.ndarray) -> int:
    """Number of reachable non-goal cells whose action does not step one move closer to the goal.

    Distances are the raw (negated) arrays: reachable cells have ``-d`` with
    ``d < H*W``, the goal ``0``.
    """
    d = -dists[:, 0]
    h, w = d.shape[1:]
    reachable = (maps > 0.5) & (d > 0) & (d < h * w)
    action = policies[:, :, 0].argmax(axis=1)
    bad = 0
    rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    for i, (dr, dc) in enumerate(ACTION_TO_MOVE):
        sel = reachable & (action == i)
        n_idx, r, c = np.nonzero(sel)
        nr, nc = r + dr, c + dc
        inside = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
        bad += int((~inside).sum())
        n_idx, r, c, nr, nc = n_idx[inside], r[inside], c[inside], nr[inside], nc[inside]
        ok = (maps[n_idx, nr, nc] > 0.5) & (d[n_idx, nr, nc] == d[n_idx, r, c] - 1)
        bad += int((~ok).sum())
    del rows, cols
    return bad


def action_histogram(maps: np.ndarray, policies: np.ndarray, dists: np.ndarray) -> Dict[str, float]:
    """Share of each action over reachable non-goal cells (direction bias of the training targets)."""
    d = -dists[:, 0]
    reachable = (maps > 0.5) & (d > 0) & (d < d.shape[1] * d.shape[2])
    action = policies[:, :, 0].argmax(axis=1)[reachable]
    names = ("up", "right", "left", "down", "up-right", "up-left", "down-right", "down-left")
    return {names[i]: float((action == i).mean()) for i in range(len(names))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--npz", type=Path, default=None, help="source benchmark (default: the maze file)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    from rotation_experiment.make_configs import default_npz

    src = args.npz or default_npz()
    with np.load(src) as f:
        raw = {k: f[k] for k in f.files}
    out: Dict[str, np.ndarray] = {}
    report: Dict[str, object] = {"source": src.name, "splits": {}}
    for split, base in SPLITS.items():
        arrays = tuple(raw[f"arr_{base + j}"] for j in range(4))
        report["splits"][split] = {"action_share_original": action_histogram(arrays[0], arrays[2], arrays[3])}
        if split in ROTATED_SPLITS:
            turned = [rotate_split(arrays, k) for k in range(4)]
            bad = [check_policy(t[0], t[2], t[3]) for t in turned]
            if any(bad):
                print(f"{split}: policy check failed for rotations {bad}", file=sys.stderr)
                return 1
            arrays = tuple(np.concatenate([t[j] for t in turned]) for j in range(4))
            report["splits"][split]["rotations"] = [0, 90, 180, 270]
        else:
            report["splits"][split]["rotations"] = [0]
        report["splits"][split]["maps"] = int(arrays[0].shape[0])
        report["splits"][split]["policy_errors"] = check_policy(arrays[0], arrays[2], arrays[3])
        for j in range(4):
            out[f"arr_{base + j}"] = arrays[j].astype(raw[f"arr_{base + j}"].dtype)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
