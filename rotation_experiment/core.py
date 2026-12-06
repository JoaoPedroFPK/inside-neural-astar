"""Rotation experiment: the same configuration turned by 0, 90, 180 and 270 degrees.

A *configuration* is a map with a start ``S`` and a goal ``G``. Turning all
three together by a quarter turn gives the same planning problem: the grid
graph is mapped onto itself, all eight moves still cost 1, and upstream's
heuristic (Chebyshev + ``0.001 x`` Euclidean) is unchanged by the turn. So for
classical A* every node keeps its ``f``-value; only the tie-breaking order
(row-major cell index) changes. Two expectations follow and are what this
experiment measures at scale:

* **Assumption I** - classical A* returns a path of the optimal length on every
  copy (possibly a different, equally short path);
* **Assumption II** - its node counts (opened ``O``, expanded ``E``) vary
  little between copies, the variation being due to tie-breaking alone.

Neural A* runs the same search on a cost map produced by a learned CNN that
nothing forces to be rotation-equivariant, so any extra variation is the
encoder's.

This module is numpy-only (the planner part lives in
``rotation_experiment/run.py``). It provides:

1. configuration generation - regular-lattice sampling of candidate cells
   (about 10 % of the cells, equally spaced), then random reachable pairs with
   a minimum optimal distance (`sample_configurations`);
2. an instrumented copy of the project's classical A* that also returns the
   closed set and the opened set (`astar_trace`), checked against
   `src.exact_solver.solve_astar` in the tests;
3. the measurements shared by both planners: opened nodes from the closed set
   (`opened_mask`), an ordered path from a binary path map
   (`ordered_path_from_map`), and the CSV format (`format_rc`, `format_path`,
   `parse_rc`, `parse_path`);
4. a checkpointed CSV writer that can resume a crashed run
   (`CheckpointedCsv`).

Conventions: cells are ``(row, col)``, as everywhere else in this repository.
``ROT`` is in degrees, counter-clockwise, exactly ``np.rot90(map, ROT // 90)``;
``S``, ``G`` and ``P`` of a rotated execution are in the rotated frame.
"""

from __future__ import annotations

import csv
import heapq
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.exact_solver import (
    G_RATIO,
    TB_FACTOR,
    _neighbor_offsets,
    _prepare,
    _reconstruct,
    chebyshev_heuristic,
)
from src.grid import MOVES_8, RC, bfs_distances

# --------------------------------------------------------------------------- constants
#: Rotations studied, in degrees (counter-clockwise, ``np.rot90`` convention).
ROTATIONS_DEG: Tuple[int, ...] = (0, 90, 180, 270)
#: Fraction of the map's cells used as start/goal candidates.
SAMPLE_FRACTION: float = 0.10
#: Minimum optimal (unit-cost, 8-connected) distance between S and G.
MIN_OPT_DIST: int = 10
#: Base configurations per map (1000 mazes x 10 = 10 000).
CONFIGS_PER_MAP: int = 10
#: Executions written per checkpoint.
CHECKPOINT_EVERY: int = 100
#: CSV separator for every file of this experiment.
SEP: str = ";"
#: Columns of the experiment CSVs.
RESULT_COLUMNS: Tuple[str, ...] = ("ID", "ROT", "MAP", "S", "G", "O", "E", "L", "P")
#: Columns of the configuration file.
CONFIG_COLUMNS: Tuple[str, ...] = (
    "ID", "MAP", "SPLIT", "MAP_INDEX", "S", "G", "D_OPT", "LATTICE_OFFSET", "N_CANDIDATES", "N_VALID_PAIRS",
)
#: Global map numbering: the three splits of the maze benchmark, in this order.
SPLIT_ORDER: Tuple[str, ...] = ("train", "valid", "test")


# --------------------------------------------------------------------------- formatting
def format_rc(rc: RC) -> str:
    """``(r, c)`` as the text written to the CSVs, e.g. ``"(3, 17)"``."""
    return f"({int(rc[0])}, {int(rc[1])})"


def format_path(path: Sequence[RC]) -> str:
    """A path as ``"(r0, c0), (r1, c1), ..."``; empty string for no path."""
    return ", ".join(format_rc(rc) for rc in path)


def parse_rc(text: str) -> RC:
    """Inverse of `format_rc`."""
    r, c = text.strip().strip("()").split(",")
    return (int(r), int(c))


def parse_path(text: str) -> List[RC]:
    """Inverse of `format_path`."""
    text = (text or "").strip()
    if not text:
        return []
    return [parse_rc(chunk) for chunk in text[1:-1].split("), (")]


def rotate_rc_deg(rc: RC, degrees: int, shape: Tuple[int, int]) -> RC:
    """Where cell `rc` lands after ``np.rot90(array, degrees // 90)``."""
    from src.symmetry import rotate_rc

    if degrees % 90:
        raise ValueError(f"rotation must be a multiple of 90 degrees, got {degrees}")
    return rotate_rc(rc, degrees // 90, shape)


def rotate_map_deg(map_design: np.ndarray, degrees: int) -> np.ndarray:
    """The map turned by `degrees` counter-clockwise (a contiguous copy)."""
    if degrees % 90:
        raise ValueError(f"rotation must be a multiple of 90 degrees, got {degrees}")
    return np.ascontiguousarray(np.rot90(map_design, degrees // 90))


def unrotate_rc_deg(rc: RC, degrees: int, shape_rotated: Tuple[int, int]) -> RC:
    """Bring a cell of the rotated copy back to the original frame."""
    return rotate_rc_deg(rc, (-degrees) % 360, shape_rotated)


# --------------------------------------------------------------------------- configurations
def lattice_points(shape: Tuple[int, int], fraction: float = SAMPLE_FRACTION,
                   offset: Tuple[int, int] = (0, 0)) -> List[RC]:
    """Equally spaced cells covering about `fraction` of an ``(H, W)`` grid.

    The spacing is ``stride = round(1 / sqrt(fraction))`` in both directions
    (3 for 10 %), so neighbouring points are exactly `stride` cells apart. On a
    32 x 32 grid with stride 3 that is 11 x 11 = 121 points (11.8 % of the
    cells), the regular lattice closest to 10 %.

    Args:
        shape: Grid shape ``(H, W)``.
        fraction: Target fraction of cells.
        offset: ``(row, col)`` of the lattice's first point, each in
            ``[0, stride)``.

    Returns:
        list[tuple[int, int]]: The lattice cells, row-major.
    """
    stride = lattice_stride(fraction)
    if not (0 <= offset[0] < stride and 0 <= offset[1] < stride):
        raise ValueError(f"offset {offset} outside [0, {stride})")
    rows = range(offset[0], shape[0], stride)
    cols = range(offset[1], shape[1], stride)
    return [(r, c) for r in rows for c in cols]


def lattice_stride(fraction: float = SAMPLE_FRACTION) -> int:
    """Lattice spacing giving about `fraction` of the cells (3 for 10 %)."""
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    return max(1, int(round(1.0 / math.sqrt(fraction))))


@dataclass(frozen=True)
class MapConfigurations:
    """The configurations drawn from one map.

    Attributes:
        pairs: ``(S, G, optimal distance)`` triples, `CONFIGS_PER_MAP` of them.
        offset: Lattice offset the candidates came from.
        n_candidates: Free lattice cells (the candidates).
        n_valid_pairs: Unordered candidate pairs that are reachable and at
            least `min_dist` apart, i.e. the pool the pairs were drawn from.
    """

    pairs: List[Tuple[RC, RC, int]]
    offset: Tuple[int, int]
    n_candidates: int
    n_valid_pairs: int


def bfs_field(map_design: np.ndarray, source_rc: RC) -> np.ndarray:
    """8-connected unit-cost BFS distances from `source_rc`, by frontier dilation.

    Same result as `src.grid.bfs_distances` (checked in the tests), but one
    numpy dilation per BFS level instead of a Python loop over cells, which
    makes configuration generation ~20x faster.

    Returns:
        np.ndarray: Float64 ``(H, W)`` distances, ``np.inf`` where unreachable.
    """
    free = np.asarray(map_design) == 1
    h, w = free.shape
    dist = np.full((h, w), np.inf)
    if not free[source_rc]:
        return dist
    seen = np.zeros((h, w), dtype=bool)
    frontier = np.zeros((h, w), dtype=bool)
    frontier[source_rc] = True
    level = 0
    while frontier.any():
        dist[frontier] = level
        seen |= frontier
        padded = np.pad(frontier, 1)
        grown = np.zeros_like(frontier)
        for dr, dc in MOVES_8:
            grown |= padded[1 + dr: 1 + dr + h, 1 + dc: 1 + dc + w]
        frontier = grown & free & ~seen
        level += 1
    return dist


def valid_pairs(map_design: np.ndarray, candidates: Sequence[RC],
                min_dist: int = MIN_OPT_DIST) -> List[Tuple[int, int, int]]:
    """Unordered candidate pairs that are connected and at least `min_dist` apart.

    Distances are exact: one 8-connected BFS per candidate
    (`src.grid.bfs_distances`, the unit-cost model of the whole project).

    Returns:
        list[tuple[int, int, int]]: ``(i, j, distance)`` with ``i < j``
        indexing `candidates`, in lexicographic order.
    """
    out = []
    for i, a in enumerate(candidates):
        dist = bfs_field(map_design, a)
        for j in range(i + 1, len(candidates)):
            d = dist[candidates[j]]
            if np.isfinite(d) and d >= min_dist:
                out.append((i, j, int(d)))
    return out


def sample_configurations(map_design: np.ndarray, rng: np.random.Generator,
                          n: int = CONFIGS_PER_MAP, fraction: float = SAMPLE_FRACTION,
                          min_dist: int = MIN_OPT_DIST) -> MapConfigurations:
    """Draw `n` configurations ``(S, G)`` from one map.

    Steps, as specified for the experiment:

    1. candidates: the free cells of a regular lattice covering ~`fraction` of
       the map (`lattice_points`). The lattice offset is drawn at random per
       map, so the candidates are not always the same cell positions across
       maps (e.g. never the border rows);
    2. the pool: unordered candidate pairs that are connected and at least
       `min_dist` moves apart (`valid_pairs`), so every configuration has a
       path;
    3. `n` pairs drawn uniformly without replacement from the pool; which end
       is the start is a fair coin.

    If an offset yields fewer than `n` valid pairs the other offsets are tried
    in a random order; if none does, `ValueError` is raised (the map cannot
    supply `n` configurations under these rules).

    Args:
        map_design: ``(H, W)`` binary map, ``1`` = free.
        rng: Seeded generator; the only source of randomness.
        n: Configurations to draw.
        fraction: Fraction of cells in the lattice.
        min_dist: Minimum optimal distance between S and G.

    Returns:
        MapConfigurations: The pairs and the bookkeeping of how they were drawn.
    """
    stride = lattice_stride(fraction)
    offsets = [(a, b) for a in range(stride) for b in range(stride)]
    order = rng.permutation(len(offsets))
    for idx in order:
        offset = offsets[int(idx)]
        candidates = [rc for rc in lattice_points(map_design.shape, fraction, offset) if map_design[rc] == 1]
        pool = valid_pairs(map_design, candidates, min_dist)
        if len(pool) < n:
            continue
        chosen = rng.choice(len(pool), size=n, replace=False)
        pairs = []
        for p in chosen:
            i, j, d = pool[int(p)]
            a, b = candidates[i], candidates[j]
            s, g = (a, b) if rng.random() < 0.5 else (b, a)
            pairs.append((s, g, d))
        return MapConfigurations(pairs=pairs, offset=offset, n_candidates=len(candidates),
                                 n_valid_pairs=len(pool))
    raise ValueError(f"no lattice offset gives {n} reachable pairs at distance >= {min_dist}")


# --------------------------------------------------------------------------- measurements
def opened_mask(closed: np.ndarray, map_design: np.ndarray, goal_rc: RC) -> np.ndarray:
    """Every node that entered the open list, from the closed (expanded) set.

    In upstream's A* (no reopening) a node enters the open list when it is the
    start or a free 8-neighbour of an expanded node that is not yet closed.
    Neighbours that were already closed are in the closed set anyway, so the
    union over the search is ``closed  U  (free 8-neighbours of closed)``.
    The goal is excluded as a parent: the search stops when it selects the
    goal, before opening the goal's neighbours. The start is always closed
    first, so it is covered.

    This is computed the same way for both planners, because upstream's module
    does not return its open list.

    Args:
        closed: ``(H, W)`` binary map of expanded nodes (``histories``).
        map_design: ``(H, W)`` binary map, ``1`` = free.
        goal_rc: Goal cell.

    Returns:
        np.ndarray: ``(H, W)`` boolean map of opened nodes.
    """
    closed = np.asarray(closed) > 0
    parents = closed.copy()
    parents[goal_rc] = False
    padded = np.pad(parents, 1)
    h, w = closed.shape
    grown = np.zeros_like(closed)
    for dr, dc in MOVES_8:
        grown |= padded[1 + dr: 1 + dr + h, 1 + dc: 1 + dc + w]
    return closed | (grown & (np.asarray(map_design) == 1))


def ordered_path_from_map(path_map: np.ndarray, map_design: np.ndarray,
                          start_rc: RC, goal_rc: RC) -> List[RC]:
    """Order the cells of a binary path map from start to goal.

    Upstream's planners return the route as a binary map. A legal route
    (`src.grid.validate_path_map`: free cells, contains S and G, connected,
    and the BFS distance from S to G inside the marked cells is
    ``n_cells - 1``) has exactly one marked cell at each BFS distance
    ``0 .. n - 1`` from S, so sorting by that distance is the order, with no
    ambiguity.

    Raises:
        ValueError: If the map is not a legal route (with the reason).
    """
    from src.grid import validate_path_map

    ok, reason = validate_path_map(path_map, map_design, start_rc, goal_rc)
    if not ok:
        raise ValueError(reason)
    sub = (np.asarray(path_map) > 0).astype(np.float32)
    dist = bfs_distances(sub, start_rc)
    cells = [tuple(int(v) for v in rc) for rc in np.argwhere(sub > 0)]
    cells.sort(key=lambda rc: dist[rc])
    if [int(dist[rc]) for rc in cells] != list(range(len(cells))):  # pragma: no cover - guarded above
        raise ValueError("path cells are not one per BFS level")
    return cells


@dataclass(frozen=True)
class AstarTrace:
    """Classical A* with its node sets exposed.

    Attributes:
        path: Cells from start to goal inclusive (empty if unsolved).
        closed: ``(H, W)`` boolean map of expanded nodes.
        opened: ``(H, W)`` boolean map of nodes that ever had a finite ``g``.
        expansions: ``closed.sum()``, counted as upstream counts (start and goal
            included).
    """

    path: List[RC]
    closed: np.ndarray
    opened: np.ndarray
    expansions: int

    @property
    def n_moves(self) -> int:
        """Number of moves on the path, or -1 if unsolved."""
        return len(self.path) - 1 if self.path else -1


def astar_trace(map_design: np.ndarray, start_rc: RC, goal_rc: RC,
                cost_map: Optional[np.ndarray] = None, g_ratio: float = G_RATIO,
                tb_factor: float = TB_FACTOR) -> AstarTrace:
    """`src.exact_solver.solve_astar`, line for line, returning the node sets.

    Same priority ``f = g_ratio * g + (1 - g_ratio) * (h + cost[v])``, same
    row-major tie-breaking (heap on ``(f, flat index)``), same parent-charged
    costs, no reopening. `rotation_experiment/tests/test_core.py` checks that the
    path and the expansion count equal `solve_astar`'s, and that `opened`
    equals `opened_mask(closed, ...)`.
    """
    free, cost, height, width = _prepare(map_design, cost_map)
    for name, rc in (("start", start_rc), ("goal", goal_rc)):
        if not (0 <= rc[0] < height and 0 <= rc[1] < width):
            raise ValueError(f"{name} {rc} outside map of shape {(height, width)}")
        if not free[rc[0] * width + rc[1]]:
            raise ValueError(f"{name} {rc} is an obstacle")
    h_flat = chebyshev_heuristic(map_design.shape, goal_rc, tb_factor).ravel()
    start_idx = start_rc[0] * width + start_rc[1]
    goal_idx = goal_rc[0] * width + goal_rc[1]
    g = np.full(height * width, np.inf)
    parent = np.full(height * width, -1, dtype=np.int64)
    closed = np.zeros(height * width, dtype=bool)
    g[start_idx] = 0.0

    def priority(idx: int, g_value: float) -> float:
        return g_ratio * g_value + (1.0 - g_ratio) * (h_flat[idx] + cost[idx])

    heap = [(priority(start_idx, 0.0), start_idx)]
    offsets = _neighbor_offsets(width)
    path: List[RC] = []
    while heap:
        _, idx = heapq.heappop(heap)
        if closed[idx]:
            continue
        closed[idx] = True
        if idx == goal_idx:
            path = _reconstruct(parent, start_idx, goal_idx, width)
            break
        row, col = divmod(idx, width)
        step_cost = cost[idx]
        for dr, dc, offset in offsets:
            nr, nc = row + dr, col + dc
            if not (0 <= nr < height and 0 <= nc < width):
                continue
            nb = idx + offset
            if not free[nb] or closed[nb]:
                continue
            tentative = g[idx] + step_cost
            if tentative < g[nb]:
                g[nb] = tentative
                parent[nb] = idx
                heapq.heappush(heap, (priority(nb, tentative), nb))
    closed_map = closed.reshape(height, width)
    return AstarTrace(path=path, closed=closed_map, opened=np.isfinite(g).reshape(height, width),
                      expansions=int(closed.sum()))


# --------------------------------------------------------------------------- csv
def read_configurations(path: Path) -> List[Dict[str, object]]:
    """Read the configuration file into dicts with parsed cells and ints."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter=SEP):
            rows.append({
                "ID": int(row["ID"]),
                "MAP": int(row["MAP"]),
                "SPLIT": row["SPLIT"],
                "MAP_INDEX": int(row["MAP_INDEX"]),
                "S": parse_rc(row["S"]),
                "G": parse_rc(row["G"]),
                "D_OPT": int(row["D_OPT"]),
            })
    return rows


class CheckpointedCsv:
    """Append-only result CSV, flushed to disk every `every` rows, resumable.

    On opening an existing file, rows of configurations that are incomplete
    (fewer than `rows_per_id` rows, i.e. a crash mid-write) are dropped by
    rewriting the file, and the complete IDs are reported in `done`, so the
    caller skips them.
    """

    def __init__(self, path: Path, columns: Sequence[str] = RESULT_COLUMNS,
                 every: int = CHECKPOINT_EVERY, rows_per_id: int = len(ROTATIONS_DEG),
                 overwrite: bool = False):
        self.path = Path(path)
        self.columns = list(columns)
        self.every = int(every)
        self.buffer: List[List[str]] = []
        self.done: Set[int] = set()
        self.written = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and not overwrite:
            with open(self.path, newline="", encoding="utf-8") as f:
                reader = csv.reader(f, delimiter=SEP)
                header = next(reader, None)
                rows = list(reader)
            if header != self.columns:
                raise ValueError(f"{self.path} has columns {header}, expected {self.columns}; "
                                 "use --overwrite to start again")
            counts: Dict[int, int] = {}
            for row in rows:
                counts[int(row[0])] = counts.get(int(row[0]), 0) + 1
            self.done = {i for i, c in counts.items() if c >= rows_per_id}
            keep = [row for row in rows if int(row[0]) in self.done]
            if len(keep) != len(rows):
                self._rewrite(keep)
            self.written = len(keep)
        else:
            self._rewrite([])

    def _rewrite(self, rows: Iterable[Sequence[str]]) -> None:
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter=SEP)
            writer.writerow(self.columns)
            writer.writerows(rows)
        os.replace(tmp, self.path)

    def add(self, row: Sequence[object]) -> None:
        """Queue one row; writes to disk when `every` rows are queued."""
        if len(row) != len(self.columns):
            raise ValueError(f"row has {len(row)} fields, expected {len(self.columns)}")
        self.buffer.append([str(v) for v in row])
        if len(self.buffer) >= self.every:
            self.flush()

    def flush(self) -> None:
        """Append the queued rows and fsync."""
        if not self.buffer:
            return
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f, delimiter=SEP).writerows(self.buffer)
            f.flush()
            os.fsync(f.fileno())
        self.written += len(self.buffer)
        self.buffer = []
