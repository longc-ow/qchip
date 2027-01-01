"""Tests for qchip/sweep_decoder.py."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from qchip.dem import Fault, LikelihoodDecoder, sample_dem                  # noqa: E402
from qchip.sweep_decoder import (                                           # noqa: E402
    Sweep, SweepLikelihoodDecoder, learn_rates, probabilities, score,
)


def random_dem(layers, n_checks, seed, low=0.01, high=0.15):
    """Every fault that stays within two layers, with random rates and labels."""
    rng, n, out = np.random.default_rng(seed), layers * n_checks, []
    for i in range(n):
        out.append(Fault((i,), int(rng.integers(2)), rng.uniform(low, high)))
        for j in range(i + 1, n):
            if j // n_checks - i // n_checks <= 1:
                out.append(Fault((i, j), int(rng.integers(2)), rng.uniform(low, high)))
    return out


def raw(events, layers, n_checks):
    return np.bitwise_xor.accumulate(events.reshape(-1, layers, n_checks), axis=1).reshape(
        len(events), -1)


@pytest.mark.parametrize("layers,n_checks", [(1, 4), (2, 3), (5, 3), (4, 4)])
def test_agrees_with_brute_force(layers, n_checks):
    dem, n = random_dem(layers, n_checks, layers), layers * n_checks
    table = LikelihoodDecoder(layers, n_checks, dem)
    events, _ = sample_dem(dem, 2000, n, seed=1)
    sweep = Sweep(dem, layers, n_checks)
    got = score(sweep, probabilities(dem), sweep.patterns(events)).numpy()
    keys = events.astype(np.int64) @ (1 << np.arange(n))
    assert np.allclose(got, np.log(table.table[:, keys]).T, atol=1e-4)
    history = raw(events, layers, n_checks)
    assert np.array_equal(SweepLikelihoodDecoder(layers, n_checks, dem).predict_flip(history),
                          table.predict_flip(history))


def test_rejects_faults_that_reach_too_far():
    with pytest.raises(ValueError):
        Sweep([Fault((0, 8), 0, 0.1)], 3, 4)


def test_probabilities_of_everything_add_up_to_one():
    dem = random_dem(3, 3, 0)
    every = (np.arange(2 ** 9)[:, None] >> np.arange(9)) & 1
    sweep = Sweep(dem, 3, 3)
    assert abs(float(score(sweep, probabilities(dem), sweep.patterns(every)).exp().sum()) - 1) < 1e-4


def test_long_histories_stay_finite():
    dem = random_dem(60, 4, 0, 1e-6, 1e-3)
    sweep = Sweep(dem, 60, 4)
    events = (np.random.default_rng(0).random((200, 240)) < 0.5).astype(np.uint8)
    assert torch.isfinite(score(sweep, probabilities(dem), sweep.patterns(events))).all()


@pytest.mark.parametrize("use_labels", [False, True])
def test_learning_repairs_wrong_rates(use_labels):
    rng = np.random.default_rng(0)
    true = [Fault(f.detectors, int(f.detectors[0] % 3 == 0 and len(f.detectors) == 1), f.p)
            for f in random_dem(4, 3, 2, 0.01, 0.06)]
    wrong = [Fault(f.detectors, f.flip, float(np.clip(f.p * np.exp(rng.normal(0, 1.2)), 1e-3, 0.4)))
             for f in true]
    events, labels = sample_dem(true, 40_000, 12, seed=3)
    dem, history = learn_rates(wrong, 4, 3, events[:30_000], labels[:30_000] if use_labels else None,
                               rate=0.05, passes=4)
    assert min(history) < history[0]
    new, y = raw(events[30_000:], 4, 3), labels[30_000:]
    error = [np.mean(SweepLikelihoodDecoder(4, 3, d).predict_flip(new) != y)
             for d in (wrong, dem, true)]
    assert error[1] < error[0] and error[1] < error[2] + 0.01


def test_learning_can_keep_the_start():
    dem = random_dem(2, 3, 0)
    events, _ = sample_dem(dem, 500, 6, seed=0)
    same, history = learn_rates(dem, 2, 3, events, rate=0.0, passes=1)
    assert np.allclose([f.p for f in same], [f.p for f in dem]) and len(history) == 2
