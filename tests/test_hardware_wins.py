"""Tests for scripts/hardware_wins.py that need no download."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import hardware_wins as hw                                                  # noqa: E402
from qchip.dem import Fault, sample_dem                                     # noqa: E402


def test_longest_streak():
    fired = np.array([[1, 1, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0]], dtype=np.uint8)
    events = np.stack([fired, 1 - fired], axis=2)
    assert hw.longest_streak(events).tolist() == [[3, 1], [0, 6]]


def chain(layers, checks, same, later):
    """Flips between checks 0 and 1 only: both at once, or check 1 a layer later."""
    faults = [Fault((t * checks, t * checks + 1), 0, same) for t in range(layers)]
    return faults + [Fault((t * checks, (t + 1) * checks + 1), 0, later) for t in range(layers - 1)]


def test_outer_rates_recover_the_truth_and_diagonals_add_to_them():
    shots, layers, checks = 200_000, 6, 2
    events, _ = sample_dem(chain(layers, checks, 0.03, 0.01), shots, layers * checks, seed=0)
    events = events.reshape(shots, layers, checks)
    assert np.allclose(hw.outer_rates(events, 1, 0, False), 0.03, atol=0.003)
    full = 0.03 * 0.99 + 0.01 * 0.97
    assert np.allclose(hw.outer_rates(events, 1, 0, True), [0.03] + [full] * 5, atol=0.003)
    assert np.allclose(hw.outer_rates(events, 0, 1, True), [full] * 5 + [0.03], atol=0.003)


def test_only_outer_edges_with_a_check_outside_are_changed():
    checks, layers = 24, 3
    events = (np.random.default_rng(0).random((5000, layers, checks)) < 0.1).astype(np.uint8)
    dem = [Fault((0, 1), 0, 0.2)] + [Fault((4 * t + c,), int(c == 0), 0.3)
                                     for t in range(layers) for c in (0, 3)]
    first = hw.measured_dem(dem, events, 0, True)       # the chain's own end keeps its rate
    changed = {f.detectors for f, g in zip(first, dem) if f != g}
    assert changed == {(3,), (7,), (11,)}
    middle = hw.measured_dem(dem, events, 5, True)
    assert middle[0] == dem[0] and all(f != g for f, g in zip(middle[1:], dem[1:]))
    assert [(f.detectors, f.flip) for f in middle] == [(f.detectors, f.flip) for f in dem]


def test_same_events_removes_a_gap_that_is_only_about_event_counts():
    """The gap grows with the number of events and ignores streaks, but streak
    shots have more events. Plain averages differ; matched ones don't."""
    rng = np.random.default_rng(1)
    events = rng.integers(10, 30, 100_000)
    streak = rng.random(len(events)) < events / 200
    gap = -(rng.random(len(events)) < events / 100).astype(float)
    assert gap[streak].mean() < gap[~streak].mean() - 0.01
    _, _, diff, se, covered = hw.same_events(gap, streak, events)
    assert abs(diff) < 4 * se and covered == 1
    assert hw.same_events(gap - 0.1 * streak, streak, events)[2] < -0.08


def test_ratio_se():
    b = np.random.default_rng(2).random(10_000)
    assert np.allclose(hw.ratio_se(b / 2, b), (0.5, 0), atol=1e-9)
