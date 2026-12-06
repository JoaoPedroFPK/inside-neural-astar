"""Model C's training data: turning a map must turn the optimal policy's directions too."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rotation_experiment.core import bfs_field
from rotation_experiment.rotated_dataset import action_permutation, check_policy, rotate_policy, rotate_split
from rotation_experiment.tests.test_core import MAPS
from src.data import ACTION_TO_MOVE, optimal_trajectory


def _benchmark_like(maps, goals):
    """Arrays in the benchmark's layout, with a policy built from exact distances (upstream action order)."""
    n, h, w = maps.shape
    goal_maps = np.zeros((n, 1, h, w))
    policies = np.zeros((n, 8, 1, h, w))
    dists = np.full((n, 1, h, w), -float(h * w))
    for i, (m, g) in enumerate(zip(maps, goals)):
        goal_maps[i, 0][g] = 1
        d = bfs_field(m, g)
        dists[i, 0][np.isfinite(d)] = -d[np.isfinite(d)]
        for r, c in zip(*np.nonzero(np.isfinite(d) & (d > 0))):
            for a, (dr, dc) in enumerate(ACTION_TO_MOVE):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and d[nr, nc] == d[r, c] - 1:
                    policies[i, a, 0, r, c] = 1
                    break
    return maps.astype(np.float32), goal_maps, policies, dists


GOALS = [tuple(int(v) for v in np.argwhere(m == 1)[len(np.argwhere(m == 1)) // 2]) for m in MAPS]
DATA = _benchmark_like(np.stack(MAPS), GOALS)


def test_permutation_is_a_rotation_group() -> None:
    p1 = action_permutation(1)
    assert sorted(p1) == list(range(8))
    assert np.array_equal(action_permutation(2), p1[p1])
    assert np.array_equal(p1[p1][p1][p1], np.arange(8))
    assert np.array_equal(action_permutation(0), np.arange(8))


def test_built_policy_is_valid() -> None:
    maps, _, policies, dists = DATA
    assert check_policy(maps, policies, dists) == 0


@pytest.mark.parametrize("k", [1, 2, 3])
def test_rotated_policy_is_valid_and_unpermuted_is_not(k: int) -> None:
    maps, goals, policies, dists = rotate_split(DATA, k)
    assert check_policy(maps, policies, dists) == 0
    wrong = np.ascontiguousarray(np.rot90(DATA[2], k, axes=(-2, -1)))   # cells turned, directions not
    assert check_policy(maps, wrong, dists) > 0


@pytest.mark.parametrize("k", [1, 2, 3])
def test_walking_the_rotated_policy_gives_an_optimal_route(k: int) -> None:
    maps, goals, policies, dists = rotate_split(DATA, k)
    for i in range(len(maps)):
        goal = tuple(int(v) for v in np.argwhere(goals[i, 0] == 1)[0])
        d = -dists[i, 0]
        far = np.argwhere((d > 0) & (d < 1024))[::50]
        for start in map(tuple, far):
            traj = optimal_trajectory(policies[i], start, goal)
            assert traj.sum() == d[start]   # start marked, goal not: one cell per move


def test_real_benchmark_rotations_are_valid() -> None:
    from rotation_experiment.make_configs import default_npz

    path = default_npz()
    if not Path(path).exists():
        pytest.skip("benchmark not downloaded")
    with np.load(path) as f:
        arrays = tuple(f[f"arr_{j}"][:50] for j in range(4))
    for k in range(4):
        m, _, p, d = rotate_split(arrays, k)
        assert check_policy(m, p, d) == 0
