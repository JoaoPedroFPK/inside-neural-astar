"""Rotation experiment (rotation_experiment/): sampling, the A* trace, the CSV round trip."""

from __future__ import annotations

import numpy as np
import pytest

from src.exact_solver import solve_astar, solve_dijkstra
from src.grid import bfs_distances
from rotation_experiment.core import (
    ROTATIONS_DEG,
    CheckpointedCsv,
    astar_trace,
    bfs_field,
    format_path,
    lattice_points,
    lattice_stride,
    opened_mask,
    ordered_path_from_map,
    parse_path,
    rotate_map_deg,
    rotate_rc_deg,
    sample_configurations,
    unrotate_rc_deg,
)
from src.symmetry import path_to_map


def _rooms(seed: int, n: int = 32) -> np.ndarray:
    """A synthetic map in the benchmark's style: thin walls with wide openings."""
    rng = np.random.default_rng(seed)
    m = np.ones((n, n), np.float32)
    for _ in range(6):
        k = rng.integers(n)
        line = (slice(k, k + 1), slice(None)) if rng.random() < .5 else (slice(None), slice(k, k + 1))
        m[line] = 0
        for g in rng.integers(0, n, 3):
            gap = (slice(k, k + 1), slice(max(0, g - 2), g + 3)) if line[1] == slice(None) else \
                (slice(max(0, g - 2), g + 3), slice(k, k + 1))
            m[gap] = 1
    m[rng.random((n, n)) < .05] = 0
    return m


MAPS = [_rooms(s) for s in range(6)]


def test_lattice_is_equally_spaced_and_about_ten_percent() -> None:
    assert lattice_stride(0.10) == 3
    pts = lattice_points((32, 32), 0.10, (1, 2))
    assert len(pts) == 11 * 10
    rows, cols = sorted({r for r, _ in pts}), sorted({c for _, c in pts})
    assert set(np.diff(rows)) == {3} and set(np.diff(cols)) == {3}


def test_bfs_field_equals_project_bfs() -> None:
    for m in MAPS:
        for src in [tuple(rc) for rc in np.argwhere(m == 1)[::97]]:
            assert np.array_equal(bfs_field(m, src), bfs_distances(m, src))


def test_configurations_are_reachable_distinct_and_far_enough() -> None:
    for i, m in enumerate(MAPS):
        conf = sample_configurations(m, np.random.default_rng([0, i]), n=10, min_dist=10)
        assert len(conf.pairs) == 10
        assert len({frozenset((s, g)) for s, g, _ in conf.pairs}) == 10
        stride = lattice_stride()
        for s, g, d in conf.pairs:
            assert m[s] == 1 and m[g] == 1 and d >= 10
            assert solve_dijkstra(m, s, g).cost == d
            assert (s[0] - conf.offset[0]) % stride == 0 and (g[1] - conf.offset[1]) % stride == 0


def test_configurations_are_reproducible() -> None:
    a = sample_configurations(MAPS[0], np.random.default_rng([3, 7]))
    b = sample_configurations(MAPS[0], np.random.default_rng([3, 7]))
    assert a == b


@pytest.mark.parametrize("with_costs", [False, True])
def test_astar_trace_replicates_solve_astar(with_costs: bool) -> None:
    for i, m in enumerate(MAPS):
        cost = np.random.default_rng(i).random(m.shape) if with_costs else None
        for s, g, _ in sample_configurations(m, np.random.default_rng(i)).pairs:
            tr, ref = astar_trace(m, s, g, cost), solve_astar(m, s, g, cost)
            assert tr.path == ref.path and tr.expansions == ref.expansions
            assert np.array_equal(tr.opened, opened_mask(tr.closed, m, g))


def test_assumption_one_on_synthetic_maps() -> None:
    """Classical A* returns an optimal route on every quarter turn."""
    for i, m in enumerate(MAPS):
        for s, g, d in sample_configurations(m, np.random.default_rng(i)).pairs:
            for deg in ROTATIONS_DEG:
                tr = astar_trace(rotate_map_deg(m, deg), rotate_rc_deg(s, deg, m.shape), rotate_rc_deg(g, deg, m.shape))
                assert tr.n_moves == d


def test_ordered_path_and_text_round_trip() -> None:
    m = MAPS[1]
    for s, g, _ in sample_configurations(m, np.random.default_rng(1)).pairs:
        cost = np.random.default_rng(2).random(m.shape)
        path = astar_trace(m, s, g, cost).path
        assert ordered_path_from_map(path_to_map(path, m.shape), m, s, g) == path
        assert parse_path(format_path(path)) == path
    assert parse_path("") == []


def test_ordered_path_rejects_a_branch() -> None:
    m = np.ones((5, 5), np.float32)
    p = np.zeros((5, 5)); p[0, 0] = p[1, 1] = p[2, 2] = p[0, 2] = 1
    with pytest.raises(ValueError):
        ordered_path_from_map(p, m, (0, 0), (2, 2))


def test_unrotate_inverts_rotate() -> None:
    for deg in ROTATIONS_DEG:
        for rc in [(0, 0), (3, 17), (31, 5)]:
            turned = rotate_rc_deg(rc, deg, (32, 32))
            assert unrotate_rc_deg(turned, deg, (32, 32)) == rc


def test_checkpointed_csv_drops_partial_configurations(tmp_path) -> None:
    path = tmp_path / "out.csv"
    out = CheckpointedCsv(path, every=4)
    for i in range(3):
        for deg in ROTATIONS_DEG:
            out.add([i, deg, 0, "(0, 0)", "(1, 1)", 3, 2, 1, "(0, 0), (1, 1)"])
    out.add([3, 0, 0, "(0, 0)", "(1, 1)", 3, 2, 1, "(0, 0), (1, 1)"])
    out.flush()   # simulate a crash after a partial configuration
    again = CheckpointedCsv(path)
    assert again.done == {0, 1, 2} and again.written == 12
    assert len(path.read_text().strip().splitlines()) == 13
