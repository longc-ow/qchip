"""Tests for the PyTorch space-time decoder (skipped if PyTorch is missing)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from qchip.decoders import detection_events                                  # noqa: E402
from qchip.torch_decoder import SpaceTimeNet, TorchDecoder, to_grid           # noqa: E402


def _history(shots=200, rounds=5, n_checks=4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=(shots, rounds * n_checks)).astype(np.int8)


def test_to_grid_layout():
    h = _history(rounds=5)
    g = to_grid(h, n_checks=4)
    assert g.shape == (200, 5, 2, 4) and g.dtype == np.float32
    assert np.array_equal(g[:, :, 0].reshape(200, -1), h)                     # channel 0: raw
    assert np.array_equal(g[:, :, 1].reshape(200, -1), detection_events(h, 5, 4))
    with pytest.raises(ValueError):
        to_grid(h[:, :19], n_checks=4)


@pytest.mark.parametrize("rounds", [1, 3, 5, 20])
def test_one_model_accepts_any_number_of_rounds(rounds):
    """The property the round-generalization experiment relies on."""
    net = SpaceTimeNet(n_checks=4)
    out = net(torch.from_numpy(to_grid(_history(shots=7, rounds=rounds), 4)))
    assert out.shape == (7,)


def test_parameter_count_is_small():
    assert 5_000 < TorchDecoder(n_checks=4).n_parameters() < 15_000


def test_can_memorise_a_tiny_random_dataset():
    """Standard sanity check for a training loop: with enough capacity and no
    early stopping, the network must fit 64 random labels perfectly."""
    h = _history(shots=64, seed=1)
    y = np.random.default_rng(2).integers(0, 2, size=64)
    dec = TorchDecoder(n_checks=4, channels=32, hidden=64, lr=3e-3, batch_size=16,
                       max_epochs=400, patience=400, val_fraction=1 / 64)
    dec.fit(h, y)
    assert (dec.predict_flip(h) == y).mean() >= 0.95


def test_learns_a_simple_rule_and_generalises():
    """Label = check 0 of the last round: learnable, and should transfer to
    unseen shots (and to histories of a different length)."""
    train = _history(shots=2000, seed=3)
    test = _history(shots=1000, seed=4)
    dec = TorchDecoder(n_checks=4, seed=0).fit(train, train[:, -4])
    assert (dec.predict_flip(test) == test[:, -4]).mean() > 0.97
    longer = _history(shots=1000, rounds=8, seed=5)
    assert (dec.predict_flip(longer) == longer[:, -4]).mean() > 0.9


def test_training_is_reproducible_with_a_seed():
    h = _history(shots=500, seed=6)
    y = h[:, 0] ^ h[:, -1]
    a = TorchDecoder(n_checks=4, seed=7, max_epochs=5).fit(h, y).logits(h)
    b = TorchDecoder(n_checks=4, seed=7, max_epochs=5).fit(h, y).logits(h)
    assert np.allclose(a, b)


def test_quick_structured_study_writes_consistent_outputs(tmp_path):
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "structured_study.py")
    spec = importlib.util.spec_from_file_location("structured_study", path)
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)

    search, curves, rounds = study.main(["--quick", "--out", str(tmp_path)])
    for name in ("search.csv", "learning_curves.csv", "rounds.csv", "structured.png"):
        assert (tmp_path / name).exists()
    cfg, n_sc = study.QUICK, len(study.SCENARIOS)
    assert sum(r["selected"] for r in search) == n_sc
    trained = [r for r in curves if r["train_size"]]
    assert len(trained) == n_sc * len(cfg["train_sizes"]) * len(cfg["seeds"])
    gru5 = [r for r in rounds if r["decoder"] == "CNN+GRU trained on 5 rounds"]
    assert len(gru5) == n_sc * len(cfg["test_rounds"]) * len(cfg["seeds"])
    assert all(0 <= r["test_error"] <= 1 for r in rounds)


def test_mixed_lengths_train_one_model():
    parts = [_history(shots=1500, rounds=r, seed=r) for r in (2, 6)]
    dec = TorchDecoder(n_checks=4, seed=0).fit_mixed([(h, h[:, -4]) for h in parts])
    for rounds in (2, 4, 6):
        test = _history(shots=500, rounds=rounds, seed=50 + rounds)
        assert (dec.predict_flip(test) == test[:, -4]).mean() > 0.95


def test_quick_mixed_length_study_writes_consistent_outputs(tmp_path):
    pytest.importorskip("pymatching")
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "mixed_length_study.py")
    spec = importlib.util.spec_from_file_location("mixed_length_study", path)
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    rows = study.main(["--quick", "--out", str(tmp_path)])
    assert (tmp_path / "mixed.csv").exists() and (tmp_path / "mixed.png").exists()
    cfg = study.QUICK
    per_length = 1 + len(cfg["mixes"]) * len(cfg["seeds"])
    assert len(rows) == len(study.SCENARIOS) * len(cfg["test_rounds"]) * per_length
