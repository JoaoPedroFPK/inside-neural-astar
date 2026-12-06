"""Rotation experiment, step 1: generate the 10 000 base configurations.

A configuration is ``(map, S, G)``. Every map of the maze benchmark gets the
same number of configurations (1000 maps x 10 = 10 000), drawn by
`rotation_experiment.core.sample_configurations`:

1. candidates = free cells of a regular lattice covering ~10 % of the map
   (stride 3, equally spaced; random lattice offset per map);
2. pool = unordered candidate pairs that are connected and at least
   ``--min-dist`` moves apart (exact 8-connected BFS);
3. ``--per-map`` pairs drawn uniformly without replacement; which end is the
   start is a fair coin.

Maps are numbered globally: train 0-799, valid 800-899, test 900-999 (the
``SPLIT`` and ``MAP_INDEX`` columns keep the original split and index, so the
analysis can separate maps seen in training from unseen ones).

Usage:
    python rotation_experiment/make_configs.py --seed 0

Writes ``rotation_experiment/results/configurations.csv`` (``;``-separated) and
``rotation_experiment/results/configurations.json`` (parameters and summary).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import load_split  # noqa: E402
from rotation_experiment.core import (  # noqa: E402
    CONFIG_COLUMNS,
    CONFIGS_PER_MAP,
    MIN_OPT_DIST,
    SAMPLE_FRACTION,
    SEP,
    SPLIT_ORDER,
    format_rc,
    lattice_stride,
    sample_configurations,
)

OUT_DIR = Path(__file__).resolve().parent / "results"


def default_npz() -> Path:
    """The maze file: ``data/`` symlink if present, else the submodule copy."""
    return config.MAZE_NPZ if config.MAZE_NPZ.exists() else config.family_npz("mazes")


def load_all_maps(npz: Path):
    """Every map of the three splits, numbered globally in `SPLIT_ORDER`."""
    out = []
    for split in SPLIT_ORDER:
        data = load_split(split, npz)
        for i in range(len(data)):
            out.append((split, i, data.map_designs[i]))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-map", type=int, default=CONFIGS_PER_MAP)
    parser.add_argument("--fraction", type=float, default=SAMPLE_FRACTION)
    parser.add_argument("--min-dist", type=int, default=MIN_OPT_DIST)
    parser.add_argument("--npz", type=Path, default=None, help="maze .npz (default: the benchmark)")
    parser.add_argument("--out", type=Path, default=OUT_DIR / "configurations.csv")
    args = parser.parse_args(argv)

    npz = args.npz or default_npz()
    maps = load_all_maps(npz)
    t0 = time.time()
    rows, failures = [], []
    dists, pools = [], []
    for global_id, (split, index, map_design) in enumerate(maps):
        rng = np.random.default_rng([args.seed, global_id])
        try:
            confs = sample_configurations(map_design, rng, args.per_map, args.fraction, args.min_dist)
        except ValueError as err:
            failures.append({"MAP": global_id, "SPLIT": split, "MAP_INDEX": index, "reason": str(err)})
            continue
        pools.append(confs.n_valid_pairs)
        for j, (s, g, d) in enumerate(confs.pairs):
            rows.append([global_id * args.per_map + j, global_id, split, index, format_rc(s), format_rc(g), d,
                         format_rc(confs.offset), confs.n_candidates, confs.n_valid_pairs])
            dists.append(d)
        if (global_id + 1) % 100 == 0:
            print(f"  {global_id + 1}/{len(maps)} maps, {time.time() - t0:.0f} s", flush=True)

    if failures:
        # Equal representation per map is a requirement: refuse to write an unbalanced file.
        print(f"{len(failures)} map(s) cannot supply {args.per_map} configurations:", file=sys.stderr)
        for f in failures[:10]:
            print("   ", f, file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=SEP)
        writer.writerow(CONFIG_COLUMNS)
        writer.writerows(rows)

    dists = np.array(dists)
    meta = {
        "npz": str(npz.resolve().relative_to(config.REPO_ROOT)) if npz.resolve().is_relative_to(config.REPO_ROOT) else str(npz),
        "seed": args.seed,
        "maps": len(maps),
        "per_map": args.per_map,
        "configurations": len(rows),
        "fraction": args.fraction,
        "lattice_stride": lattice_stride(args.fraction),
        "min_dist": args.min_dist,
        "d_opt": {"min": int(dists.min()), "median": float(np.median(dists)), "mean": float(dists.mean()),
                  "max": int(dists.max())},
        "valid_pairs_per_map": {"min": int(min(pools)), "median": float(np.median(pools))},
        "maps_per_split": {s: sum(1 for m in maps if m[0] == s) for s in SPLIT_ORDER},
        "seconds": round(time.time() - t0, 1),
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
