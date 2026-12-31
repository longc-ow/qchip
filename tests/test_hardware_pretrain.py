"""Tests for scripts/hardware_pretrain.py that need no download."""

import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import hardware_pretrain as hp                                              # noqa: E402
from qchip.torch_decoder import SpaceTimeNet, to_grid                       # noqa: E402


def test_grid_matches_the_decoder_input():
    events = (np.random.default_rng(0).random((50, 6 * 4)) < 0.2).astype(np.uint8)
    raw = np.bitwise_xor.accumulate(events.reshape(50, 6, 4), axis=1).reshape(50, -1)
    assert np.array_equal(hp.grid(events, "cpu").float().numpy(), to_grid(raw, 4))


def test_learning_rate_falls_to_zero():
    rates = [hp.falling(1e-3, k, 100) for k in range(101)]
    assert rates[0] == 1e-3 and abs(rates[-1]) < 1e-12 and rates == sorted(rates, reverse=True)


def test_quick_run_never_reads_test_shots():
    assert all(s.stop <= hp.SPLIT["test"].start for s in hp.QUICK["split"].values())


def toy(n, seed):
    """Label = did check 0 fire in the first layer."""
    events = (np.random.default_rng(seed).random((n, 12)) < 0.3).astype(np.uint8)
    return hp.grid(events, "cpu"), hp.labels(events[:, 0], "cpu")


def test_finetuning_learns_and_keeps_the_best_pass():
    torch.manual_seed(0)
    x, y = toy(4000, 0)
    model = SpaceTimeNet(4, 8, 8)
    history = hp.finetune(dict(passes=6), model, x, y, seed=0, rate=1e-2)
    assert len(history) == 7 and min(history) < 0.1 < history[0]
    held = np.random.default_rng(0).permutation(len(y))[:400]
    loss = torch.nn.BCEWithLogitsLoss()(hp.logits(model, x[held]), y[held])
    assert abs(float(loss) - min(history)) < 1e-6


def test_finetuning_can_keep_the_starting_network():
    """A learning rate that wrecks the network must not replace a good start."""
    torch.manual_seed(0)
    x, y = toy(4000, 0)
    model = SpaceTimeNet(4, 8, 8)
    hp.finetune(dict(passes=6), model, x, y, seed=0, rate=1e-2)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    history = hp.finetune(dict(passes=2), model, x, 1 - y, seed=0, rate=0.0)
    assert history[0] == min(history)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
