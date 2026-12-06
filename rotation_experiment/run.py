"""Rotation experiment, step 2: run a planner on every configuration x 4 rotations.

For each base configuration of ``rotation_experiment/results/configurations.csv`` (see
``rotation_experiment/make_configs.py``) the map, start and goal are turned
together by 0, 90, 180 and 270 degrees (counter-clockwise, ``np.rot90``) and
the planner is run on each copy: 10 000 x 4 = 40 000 executions.

Planners (``--planner``):

``astar``
    Classical A* with upstream's heuristic and unit costs
    (`rotation_experiment.core.astar_trace`, a line-for-line copy of
    `src.exact_solver.solve_astar`, which `make step2` validated against
    upstream's `VanillaAstar`: 100 % equal expansions and costs). numpy only.
    Output: ``rotation_experiment/results/astar_rotation_experiment.csv``.

``neural``
    The pretrained Neural A* (`src.planner.load_pretrained_neural_astar`, or
    ``--checkpoint`` for another encoder): the encoder's cost map, then
    upstream's differentiable A* module. Executions are batched
    (``--batch-configs`` configurations x 4 rotations per batch; batching does
    not change results, and ``--check`` verifies every execution against the
    numpy replica of the search run on the same cost map).
    Output: ``rotation_experiment/results/neural_astar_rotation_experiment.csv``
    for Model A (the checkpoint released with the paper, default) and
    ``neural_astar_<B|C>_rotation_experiment.csv`` for the retrained models
    (``--model B|C``, see ``rotation_experiment/train.py``).

Columns (``;``-separated):

====  ===================================================================
ID    base configuration
ROT   rotation in degrees (0, 90, 180, 270)
MAP   global map id (train 0-799, valid 800-899, test 900-999)
S, G  start and goal ``(row, col)`` in the rotated map
O     opened nodes: closed U free 8-neighbours of closed nodes (goal
      excluded as a parent) - `rotation_experiment.core.opened_mask`
E     expanded (closed) nodes, start and goal included, as upstream counts
L     moves on the returned path (-1 if none)
P     the path, ``(r, c), (r, c), ...`` from S to G, in the rotated map
====  ===================================================================

Rows are written every ``--every`` executions (default 100) and the run
resumes where it stopped: configurations already complete in the output are
skipped (``--overwrite`` starts again).

Usage:
    python rotation_experiment/run.py --planner astar
    python rotation_experiment/run.py --planner neural
    python rotation_experiment/run.py --planner neural --limit 50   # smoke test
    python rotation_experiment/run.py --planner neural --model B    # a retrained model
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from rotation_experiment.core import (  # noqa: E402
    CHECKPOINT_EVERY,
    ROTATIONS_DEG,
    CheckpointedCsv,
    astar_trace,
    format_path,
    format_rc,
    opened_mask,
    ordered_path_from_map,
    read_configurations,
    rotate_map_deg,
    rotate_rc_deg,
)

from rotation_experiment.make_configs import default_npz, load_all_maps  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
MODELS = ("A", "B", "C")


def default_out(planner: str, model: str = "A") -> Path:
    """Result file of a planner (and, for Neural A*, of a model)."""
    if planner == "astar":
        return OUT_DIR / "astar_rotation_experiment.csv"
    return OUT_DIR / ("neural_astar_rotation_experiment.csv" if model == "A"
                      else f"neural_astar_{model}_rotation_experiment.csv")


def model_checkpoint(model: str, seed: int):
    """Checkpoint (directory) of a model: A = upstream's, B/C = ``rotation_experiment/train.py``'s."""
    if model == "A":
        return None  # load_pretrained_neural_astar's default
    from rotation_experiment.train import find_checkpoint, is_complete, model_dir

    directory = model_dir(model, seed)
    if not is_complete(directory):
        raise SystemExit(f"Model {model} has no finished training run under {directory}: "
                         f"run rotation_experiment/train.py --model {model}")
    return find_checkpoint(directory)


def rel(path: Path) -> str:
    """Path relative to the repository when possible (no machine-specific paths in the outputs)."""
    try:
        return Path(path).resolve().relative_to(config.REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def rotated_problem(conf: Dict, maps, degrees: int):
    """Map, start and goal of one configuration turned by `degrees`."""
    base = maps[conf["MAP"]][2]
    shape = base.shape
    return (rotate_map_deg(base, degrees), rotate_rc_deg(conf["S"], degrees, shape),
            rotate_rc_deg(conf["G"], degrees, shape))


def run_astar(todo: List[Dict], maps, out: CheckpointedCsv, stats: Dict) -> None:
    """Classical A* on every rotated copy, one execution at a time."""
    t0 = time.time()
    for n, conf in enumerate(todo, 1):
        for deg in ROTATIONS_DEG:
            m, s, g = rotated_problem(conf, maps, deg)
            tr = astar_trace(m, s, g)
            if not tr.path:
                stats["no_path"].append([conf["ID"], deg])
            out.add([conf["ID"], deg, conf["MAP"], format_rc(s), format_rc(g), int(tr.opened.sum()),
                     tr.expansions, tr.n_moves, format_path(tr.path)])
        progress(n, len(todo), t0)


def run_neural(todo: List[Dict], maps, out: CheckpointedCsv, stats: Dict, checkpoint, batch_configs: int,
               check: bool) -> None:
    """Neural A* on every rotated copy, `batch_configs` configurations per batch."""
    import torch

    from src.planner import encode_cost_map, load_pretrained_neural_astar, run_astar_module

    planner = load_pretrained_neural_astar(checkpoint)
    device = config.get_device()
    stats["checkpoint"] = rel(Path(checkpoint) if checkpoint else config.PRETRAINED_CKPT_DIR)
    t0 = time.time()
    done = 0
    for b in range(0, len(todo), batch_configs):
        chunk = todo[b: b + batch_configs]
        problems = [(conf, deg, *rotated_problem(conf, maps, deg)) for conf in chunk for deg in ROTATIONS_DEG]
        m_t = torch.from_numpy(np.stack([p[2] for p in problems]).astype(np.float32))[:, None]
        s_t = torch.zeros_like(m_t)
        g_t = torch.zeros_like(m_t)
        for i, (_, _, _, s, g) in enumerate(problems):
            s_t[i, 0, s[0], s[1]] = 1.0
            g_t[i, 0, g[0], g[1]] = 1.0
        m_t, s_t, g_t = m_t.to(device), s_t.to(device), g_t.to(device)
        with torch.no_grad():
            costs = encode_cost_map(planner, m_t, s_t, g_t)
            res = run_astar_module(planner, costs, s_t, g_t, m_t)
        hist = res.histories[:, 0].cpu().numpy()
        paths = res.paths[:, 0].cpu().numpy()
        costs_np = costs[:, 0].cpu().numpy().astype(np.float64)
        for i, (conf, deg, m, s, g) in enumerate(problems):
            closed = hist[i] > 0
            try:
                path = ordered_path_from_map(paths[i], m, s, g)
            except ValueError as err:
                path = []
                stats["no_path"].append([conf["ID"], deg, str(err)])
            if check:
                ref = astar_trace(m, s, g, cost_map=costs_np[i])
                if ref.expansions != int(closed.sum()) or ref.path != path:
                    stats["check_mismatch"].append([conf["ID"], deg, int(closed.sum()), ref.expansions,
                                                    len(path) - 1, ref.n_moves])
                stats["checked"] += 1
            out.add([conf["ID"], deg, conf["MAP"], format_rc(s), format_rc(g), int(opened_mask(closed, m, g).sum()),
                     int(closed.sum()), len(path) - 1 if path else -1, format_path(path)])
        done += len(chunk)
        progress(done, len(todo), t0, every=batch_configs)


def progress(n: int, total: int, t0: float, every: int = 250) -> None:
    """Print progress every `every` configurations."""
    if n % every == 0 or n == total:
        el = time.time() - t0
        eta = el / n * (total - n)
        print(f"  {n}/{total} configurations ({4 * n} executions), {el:.0f} s, ETA {eta:.0f} s", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--planner", choices=("astar", "neural"), required=True)
    parser.add_argument("--configs", type=Path, default=OUT_DIR / "configurations.csv")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--npz", type=Path, default=None)
    parser.add_argument("--model", choices=MODELS, default="A",
                        help="A = checkpoint released with the paper (default), B/C = retrained (train.py)")
    parser.add_argument("--train-seed", type=int, default=1234, help="seed of the B/C model to load")
    parser.add_argument("--checkpoint", type=Path, default=None, help="any other Neural A* checkpoint (overrides --model)")
    parser.add_argument("--batch-configs", type=int, default=25, help="configurations per Neural A* batch")
    parser.add_argument("--no-check", action="store_true", help="skip the per-execution numpy cross-check")
    parser.add_argument("--every", type=int, default=CHECKPOINT_EVERY, help="executions per checkpoint")
    parser.add_argument("--limit", type=int, default=None, help="only the first N configurations")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    config.set_global_seeds(args.seed) if args.planner == "neural" else np.random.seed(args.seed)
    confs = read_configurations(args.configs)
    if args.limit:
        confs = confs[: args.limit]
    maps = load_all_maps(args.npz or default_npz())
    out_path = args.out or default_out(args.planner, args.model)
    checkpoint = args.checkpoint
    if args.planner == "neural" and checkpoint is None:
        checkpoint = model_checkpoint(args.model, args.train_seed)
    out = CheckpointedCsv(out_path, every=args.every, overwrite=args.overwrite)
    todo = [c for c in confs if c["ID"] not in out.done]
    print(f"{args.planner}: {len(confs)} configurations, {len(confs) - len(todo)} already done, "
          f"{len(todo)} to run -> {out_path}", flush=True)

    stats: Dict = {"no_path": [], "check_mismatch": [], "checked": 0}
    t0 = time.time()
    try:
        if args.planner == "astar":
            run_astar(todo, maps, out, stats)
        else:
            run_neural(todo, maps, out, stats, checkpoint, args.batch_configs, not args.no_check)
    finally:
        out.flush()
        meta_path = out_path.with_suffix(".json")
        meta = {"planner": args.planner, "model": args.model if args.planner == "neural" else None,
                "configs": rel(args.configs), "rows_in_file": out.written,
                "seconds_this_run": round(time.time() - t0, 1), "no_path": stats["no_path"],
                "checked": stats["checked"], "check_mismatch": stats["check_mismatch"],
                "checkpoint": stats.get("checkpoint")}
        meta_path.write_text(json.dumps(meta, indent=2))
    print(f"done: {out.written} rows in {out_path}; no path: {len(stats['no_path'])}; "
          f"check mismatches: {len(stats['check_mismatch'])}/{stats['checked']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
