"""The demo's drawing board: any grid the user paints, run through Neural A* stage by stage.

The other demo views start from the dataset's test mazes. Here the user picks a
grid size, paints walls, start and goal freely in the browser, and asks for one
forward pass of the real pretrained planner. Everything the planner does on
the way is kept for display:

* the encoder's input and the output of each of its five 3 x 3 convolution
  blocks (the mean over channels and the most varied channels), the last
  block's output before the sigmoid, and the cost map ("guidance map") the
  sigmoid makes of it;
* the A* search on that cost map, expansion by expansion, next to classical
  A* (the same search module on flat unit costs) for comparison;
* the exact shortest route (Dijkstra), so the verdict uses the project's
  error rule: the planner fails only if its route is longer than the optimum.

The encoder was trained on 32 x 32 mazes. It is fully convolutional, so any
square size runs; other sizes are outside its training distribution, which the
page says.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.exact_solver import solve_dijkstra  # noqa: E402
from src.grid import RC, is_reachable  # noqa: E402
from src.planner import encoder_activations, expansion_order, make_vanilla_astar, run_astar_module  # noqa: E402

#: Square grid sizes the page offers. 32 is the size the encoder was trained on.
SIZES = (16, 24, 32, 48, 64)
TRAINED_SIZE = 32
#: Hidden channels shown per block, picked by spatial spread of their activation.
TOP_CHANNELS = 6
RANDOM_WALL_SHARE = 0.3
TOL = 1e-6


def quantize(image: np.ndarray) -> Dict[str, object]:
    """A float map as 0-255 integers plus its range, compact enough for JSON.

    The page only colours these maps; the range lets it name the raw value of
    a cell to within 1/255 of the span.
    """
    lo, hi = float(image.min()), float(image.max())
    span = hi - lo
    q = np.zeros(image.shape, dtype=np.uint8) if span < 1e-12 else np.round((image - lo) / span * 255).astype(np.uint8)
    return {"q": q.tolist(), "lo": round(lo, 4), "hi": round(hi, 4)}


def order_route(path_map: np.ndarray, start: RC, goal: RC) -> List[RC]:
    """The route's cells from start to goal (shared with the maze view)."""
    from scripts.demo import order_path

    return order_path(path_map, start, goal)


class DrawState:
    """A user-drawn planning problem and, once run, every stage of the planner on it."""

    def __init__(self, planner, split=None, seed: int = 0) -> None:
        self.planner = planner
        self.vanilla = make_vanilla_astar(g_ratio=planner.g_ratio)
        self.split = split
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.maze_index = -1
        self.result: Optional[Dict[str, object]] = None
        self.message = ""
        self.new(TRAINED_SIZE, "blank")

    # ----------------------------------------------------------- problems
    def new(self, size: int, fill: str = "blank") -> None:
        """Start a new grid: empty, with random walls, or a copy of the next test maze."""
        if fill == "maze":
            if self.split is None:
                self.message = "No test mazes loaded."
                return
            self.maze_index = (self.maze_index + 1) % len(self.split)
            inst = self.split.instance(self.maze_index, seed=self.seed)
            grid, start, goal = inst.map_design.astype(np.float32), inst.start_rc, inst.goal_rc
            label = f"Test maze {self.maze_index}, 32 × 32. Edit it, then run."
        else:
            size = int(size)
            if size not in SIZES:
                self.message = f"Grid size must be one of {', '.join(map(str, SIZES))}."
                return
            start, goal = (1, 1), (size - 2, size - 2)
            grid = np.ones((size, size), dtype=np.float32)
            if fill == "random":
                for _ in range(100):
                    trial = (self.rng.random((size, size)) >= RANDOM_WALL_SHARE).astype(np.float32)
                    trial[start] = trial[goal] = 1
                    if is_reachable(trial, start, goal):
                        grid = trial
                        break
                label = f"Random walls on {size} × {size}. Paint, then run."
            elif fill == "blank":
                label = f"Empty {size} × {size} grid. Paint walls, then run."
            else:
                self.message = f"Unknown starting grid {fill!r}."
                return
        self.run(grid.astype(int).tolist(), list(start), list(goal))
        self.message = label

    def run(self, grid: Sequence[Sequence[int]], start: Sequence[int], goal: Sequence[int]) -> bool:
        """Validate a drawn problem and run the planner on it, keeping every stage.

        Returns:
            bool: False if the problem was refused (the previous result stays).
        """
        problem = self._validate(grid, start, goal)
        if problem is None:
            return False
        self.result = self._evaluate(*problem)
        r = self.result
        self.message = f"Ran on {r['n']} × {r['n']}: {r['neural']['expanded']} cells expanded."
        return True

    def _validate(self, grid, start, goal) -> Optional[Tuple[np.ndarray, RC, RC]]:
        try:
            m = np.asarray(grid, dtype=np.float64)
            start = (int(start[0]), int(start[1]))
            goal = (int(goal[0]), int(goal[1]))
        except (TypeError, ValueError, IndexError, KeyError, OverflowError):
            self.message = "The drawing could not be read."
            return None
        if m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape[0] not in SIZES:
            self.message = f"The grid must be square, one of {', '.join(map(str, SIZES))} cells a side."
            return None
        if not np.isin(m, (0, 1)).all():
            self.message = "Cells must be 0 (wall) or 1 (free)."
            return None
        n = m.shape[0]
        if not all(0 <= v < n for v in start + goal):
            self.message = "Start and goal must be on the grid."
            return None
        if start == goal:
            self.message = "Start and goal must be different cells."
            return None
        m = m.astype(np.float32)
        m[start] = m[goal] = 1  # the endpoints are always free
        if not is_reachable(m, start, goal):
            self.message = "The goal cannot be reached from the start: open a way through, then run."
            return None
        return m, start, goal

    # ----------------------------------------------------------- the planner
    def _evaluate(self, m: np.ndarray, start: RC, goal: RC) -> Dict[str, object]:
        n = m.shape[0]
        maps = torch.from_numpy(m)[None, None]
        starts, goals = torch.zeros_like(maps), torch.zeros_like(maps)
        starts[0, 0][start] = 1
        goals[0, 0][goal] = 1
        stages = dict(encoder_activations(self.planner, maps, starts, goals))
        cost = stages["cost"]
        neural = run_astar_module(self.planner, cost, starts, goals, maps, store_intermediate_results=True)
        classical = run_astar_module(self.vanilla, maps, starts, goals, maps, store_intermediate_results=True)
        optimum = solve_dijkstra(m, start, goal)

        layers = []
        blocks = sorted(k for k in stages if k.startswith("block"))
        for i, key in enumerate(blocks, start=1):
            act = stages[key][0].numpy()
            spread = act.reshape(act.shape[0], -1).std(axis=1)
            top = np.argsort(-spread, kind="stable")[:TOP_CHANNELS]
            layers.append({
                "key": key, "name": f"Conv {i}", "channels": int(act.shape[0]), "reach": 2 * i + 1,
                "active": round(float((act > 0).mean()), 3),
                "mean": quantize(act.mean(axis=0)),
                "top": [dict(quantize(act[c]), ch=int(c)) for c in top if spread[c] > 0],
            })
        layers.append({"key": "logit", "name": f"Conv {len(blocks) + 1}", "channels": 1, "reach": 2 * len(blocks) + 3,
                       "mean": quantize(stages["logit"][0, 0].numpy()), "top": []})

        def search(output) -> Dict[str, object]:
            path_map = output.paths[0, 0].numpy()
            return {
                "order": [list(rc) for rc in expansion_order(output)],
                "route": [list(rc) for rc in order_route(path_map, start, goal)],
                "expanded": int(output.histories[0, 0].sum()),
                "moves": float(path_map.sum() - 1),
            }

        cost_map = cost[0, 0].numpy()
        nn_search = search(neural)
        on_route = np.zeros_like(m, dtype=bool)
        for rc in nn_search["route"]:
            on_route[tuple(rc)] = True
        free = m > 0
        off = free & ~on_route
        return {
            "n": n, "grid": m.astype(int).tolist(), "start": list(start), "goal": list(goal),
            "trained_size": n == TRAINED_SIZE,
            "layers": layers,
            "cost": np.round(cost_map, 3).tolist(),
            "cost_route": round(float(cost_map[on_route].mean()), 3),
            "cost_off": round(float(cost_map[off].mean()), 3) if off.any() else None,
            "heuristic": self._heuristic(n, goal).round(2).tolist(),
            "neural": nn_search,
            "classical": search(classical),
            "optimal": {"route": [list(map(int, rc)) for rc in optimum.path], "moves": float(optimum.cost)},
        }

    @staticmethod
    def _heuristic(n: int, goal: RC) -> np.ndarray:
        """The search's own guess of the distance left: Chebyshev distance to the goal.

        Same formula as upstream's `get_heuristic` without its 0.001 tie-break term.
        """
        r, c = np.mgrid[0:n, 0:n]
        return np.maximum(np.abs(r - goal[0]), np.abs(c - goal[1])).astype(np.float64)

    # ----------------------------------------------------------- reading
    def verdict(self) -> Tuple[str, str]:
        """The project's error rule on the last run, as (level, text)."""
        r = self.result
        if r is None:
            return "warn", "Not run yet"
        extra = r["neural"]["moves"] - r["optimal"]["moves"]
        if extra > TOL:
            return "fail", f"Failed: route {extra:.0f} move{'' if round(extra) == 1 else 's'} too long"
        if r["neural"]["expanded"] > r["classical"]["expanded"]:
            return "warn", "Shortest route, but more work than classical A*"
        return "ok", "Shortest route found"

    def snapshot(self) -> Dict[str, object]:
        level, headline = self.verdict()
        return {"mode": "draw", "sizes": list(SIZES), "trained_size": TRAINED_SIZE,
                "level": level, "headline": headline, "message": self.message, "result": self.result}

    def apply(self, name: str, arg: object = None) -> None:
        """Run one named action (the page's API for this view)."""
        if name == "new":
            arg = arg or {}
            self.new(int(arg.get("size", TRAINED_SIZE)), str(arg.get("fill", "blank")))
        elif name == "run":
            if not isinstance(arg, dict):
                raise ValueError("run needs {grid, start, goal}")
            self.run(arg.get("grid"), arg.get("start"), arg.get("goal"))
        else:
            raise ValueError(f"unknown action {name!r}")


def main() -> int:
    """Run one generated grid through every stage and print what the page would show."""
    import argparse

    from src import config
    from src.data import load_split
    from src.planner import load_pretrained_neural_astar

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=TRAINED_SIZE, choices=SIZES)
    parser.add_argument("--fill", default="random", choices=("blank", "random", "maze"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config.set_global_seeds(args.seed)
    board = DrawState(load_pretrained_neural_astar(), load_split("test"), seed=args.seed)
    board.new(args.size, args.fill)
    r = board.result
    print(board.message)
    for layer in r["layers"]:
        print(f"  {layer['name']:7s} {layer['channels']:4d} channels, reach {layer['reach']:2d}, "
              f"mean range {layer['mean']['lo']:+.2f} .. {layer['mean']['hi']:+.2f}")
    print(f"  Neural A*: {r['neural']['moves']:.0f} moves, {r['neural']['expanded']} expanded; "
          f"classical A*: {r['classical']['expanded']} expanded; optimum {r['optimal']['moves']:.0f}")
    print(f"  verdict: {board.verdict()[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
