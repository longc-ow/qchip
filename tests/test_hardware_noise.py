"""Tests for the measurements in scripts/hardware_noise.py, on made-up shots."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import hardware_noise as hn                                                 # noqa: E402
from qchip.dem import Fault, edge_probabilities, estimate_dem, near_links, sample_dem  # noqa: E402

LAYERS, CHECKS = 12, 4


def _ordinary_noise():
    """Only near faults: neighbouring checks, misreads, and the two ends."""
    dem = []
    for t in range(LAYERS):
        for c in range(CHECKS):
            u = t * CHECKS + c
            if c + 1 < CHECKS:
                dem.append(Fault((u, u + 1), 0, 0.04))
            if t + 1 < LAYERS:
                dem.append(Fault((u, u + CHECKS), 0, 0.03))
        dem += [Fault((t * CHECKS,), 1, 0.04), Fault((t * CHECKS + CHECKS - 1,), 0, 0.04)]
    return dem


def _shots(dem, n, seed):
    return sample_dem(dem, n, LAYERS * CHECKS, seed)[0]


def _with_memory(events, rng):
    """Now and then a check goes bad and fires at random for the rest of the shot."""
    grid = events.reshape(-1, LAYERS, CHECKS).copy()
    for s in np.flatnonzero(rng.random(len(grid)) < 0.3):
        c, t = rng.integers(CHECKS), rng.integers(LAYERS - 4)
        grid[s, t:, c] = rng.integers(0, 2, LAYERS - t)
    return grid


def test_near_links():
    near = near_links(3, 4)
    assert near[0, 1] and near[0, 4] and near[0, 5] and near[1, 4]
    assert not near[0, 0] and not near[0, 2] and not near[0, 8] and not near[3, 4]
    assert np.array_equal(near, near.T)


def test_ordinary_noise_has_no_memory_and_bad_checks_do():
    plain = _shots(_ordinary_noise(), 40_000, 0)
    grid = plain.reshape(-1, LAYERS, CHECKS)
    assert abs(hn.refire_excess(grid, [2, 5])).max() < 0.005
    bad = _with_memory(plain, np.random.default_rng(1))
    assert hn.refire_excess(bad, [2, 5]).min() > 0.02


def test_only_noise_with_memory_breaks_the_graph_model():
    """A negative boundary probability means the links explain more events
    than there were. Ordinary noise never needs that."""
    near = near_links(LAYERS, CHECKS)
    plain = _shots(_ordinary_noise(), 40_000, 2)
    assert edge_probabilities(plain, near)[2].min() > -0.01
    bad = _with_memory(plain, np.random.default_rng(3)).reshape(len(plain), -1)
    assert edge_probabilities(bad)[2].mean() < -0.02


def test_near_only_keeps_far_pairs_out():
    bad = _with_memory(_shots(_ordinary_noise(), 20_000, 4), np.random.default_rng(5))
    history = np.bitwise_xor.accumulate(bad, axis=1).reshape(len(bad), -1)
    near = near_links(LAYERS, CHECKS)
    pairs = lambda dem: [f.detectors for f in dem if len(f.detectors) == 2]
    assert any(not near[p] for p in pairs(estimate_dem(history, LAYERS, CHECKS)))
    assert all(near[p] for p in pairs(estimate_dem(history, LAYERS, CHECKS, near_only=True)))


def test_match_rates_hits_the_target_rates():
    dem = _ordinary_noise()
    rates = hn.implied_rates(dem, LAYERS * CHECKS)
    assert _shots(dem, 100_000, 6).mean(axis=0) == pytest.approx(rates, abs=0.006)
    inflated = [Fault(f.detectors, f.flip, 1.3 * f.p) for f in dem]
    back = hn.match_rates(inflated, rates)
    assert hn.implied_rates(back, LAYERS * CHECKS) == pytest.approx(rates, abs=1e-4)


def test_streaks_are_counted_once():
    grid = np.zeros((2, 8, 2), dtype=np.uint8)
    grid[0, 1:5, 0] = 1                                # one streak of 4
    grid[0, 6, 0] = 1                                  # one of 1
    grid[1, 5:8, 1] = 1                                # one of 3, up to the last layer
    assert (hn.streak_counts(grid, 5) * 2 / 1000).tolist() == [3, 2, 2, 1, 0]


def test_bursts_are_found_and_padded():
    per_shot = np.random.default_rng(7).normal(100, 10, 20_000)
    assert hn.find_bursts(per_shot) == []
    per_shot[8_000:8_050] += 60
    (first, last), = hn.find_bursts(per_shot)
    assert 7_850 < first < 7_950 and 8_100 < last < 8_200


def test_bad_neighbours_hide_the_outer_qubits_and_the_fix_brings_them_back():
    """Outer data qubits flip 4% of the time here. When two neighbouring checks
    go bad together, every link between them looks too strong and the leftover
    estimate for the outer qubit falls below zero. (One check going bad alone
    does not do this.) The inner qubits' average is fooled much less."""
    plain = _shots(_ordinary_noise(), 40_000, 6).reshape(-1, LAYERS, CHECKS)
    rng = np.random.default_rng(7)
    bad = plain.copy()
    for s in np.flatnonzero(rng.random(len(bad)) < 0.2):      # checks 0 and 1 together
        bad[s, :, :2] = rng.integers(0, 2, (LAYERS, 2))
    near = near_links(LAYERS, CHECKS)
    left = [t * CHECKS for t in range(1, LAYERS - 1)]
    leftover = lambda x: edge_probabilities(x.reshape(len(x), -1), near)[2][left].mean()
    assert abs(leftover(plain) - 0.04) < 0.004
    assert abs(leftover(_with_memory(plain, rng)) - 0.04) < 0.01
    assert leftover(bad) < 0

    for grid in (plain, bad):
        history = np.bitwise_xor.accumulate(grid, axis=1).reshape(len(grid), -1)
        dem = {f.detectors: f.p for f in estimate_dem(history, LAYERS, CHECKS, near_only=True,
                                                      outer_from_inner=True)}
        assert 0.03 < np.mean([dem[(u,)] for u in left]) < 0.08
