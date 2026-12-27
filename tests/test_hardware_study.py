"""Tests for the comparison in scripts/hardware_study.py that need no download."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import hardware_study as hs                                                 # noqa: E402


def test_training_sets_are_nested_and_stay_in_the_training_shots():
    small, large = (hs.training_shots(hs.FULL, n, 1) for n in (1000, 30000))
    assert set(small) <= set(large) and len(set(large)) == 30000
    assert large.max() < 300_000
    assert not np.array_equal(small, hs.training_shots(hs.FULL, 1000, 2))


def test_bursts_are_left_out():
    kept = hs.training_shots(hs.FULL, 300_000, 0, hs.NO_BURSTS)
    assert 298_000 < len(kept) < 300_000 and not np.isin(57_775, kept)


def test_quick_run_never_reads_test_shots():
    first_test_shot = hs.FULL["split"]["test"].start
    assert all(s.stop <= first_test_shot for s in hs.QUICK["split"].values())


def test_compare_counts_each_shot_once():
    """Five identical windows carry no more information than one."""
    rng = np.random.default_rng(0)
    a, b = rng.random((20_000, 1)) < 0.12, rng.random((20_000, 1)) < 0.10
    one = hs.compare(a, b)
    five = hs.compare(np.repeat(a, 5, axis=1), np.repeat(b, 5, axis=1))
    assert np.allclose(one[:3], five[:3]) and len(one[3]) == 4
    assert abs(one[0] - 0.02) < 4 * one[1]


def test_every_network_is_trained_once_smallest_first():
    """5 sizes x 3 seeds, one at 300,000 shots, one without bursts, per window."""
    jobs = hs.main_jobs(hs.FULL, (32, 64, 1e-3))
    assert len(jobs) == len({hs.job_name(j) for j in jobs}) == 5 * (5 * 3 + 1 + 1)
    assert [j["size"] for j in jobs] == sorted(j["size"] for j in jobs)
