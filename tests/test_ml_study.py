"""Tests for the generic classifier decoder and the ML study script."""

import csv
import importlib.util
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from qchip.decoders import ClassifierDecoder, NeuralDecoder

_SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "ml_study.py")
_spec = importlib.util.spec_from_file_location("ml_study", _SCRIPT)
ml_study = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ml_study)


def _xor_data(n=400, seed=0):
    """Two syndrome bits whose label is their parity (XOR)."""
    x = np.random.default_rng(seed).integers(0, 2, size=(n, 2))
    return x, x[:, 0] ^ x[:, 1]


def test_linear_model_cannot_learn_parity_but_trees_can():
    """Why logistic regression is only a baseline: decoding depends on parities
    of syndrome bits, and no linear rule computes XOR."""
    x, y = _xor_data()
    linear = ClassifierDecoder(LogisticRegression(), "linear").fit(x, y)
    trees = ClassifierDecoder(HistGradientBoostingClassifier(random_state=0), "trees").fit(x, y)
    assert (linear.predict_flip(x) == y).mean() <= 0.76
    assert (trees.predict_flip(x) == y).mean() == 1.0


def test_classifier_decoder_handles_a_single_class():
    x = np.zeros((10, 3), dtype=int)
    dec = ClassifierDecoder(LogisticRegression(), "linear").fit(x, np.ones(10, dtype=int))
    assert np.all(dec.predict_flip(x) == 1)


def test_neural_decoder_passes_regularisation_through():
    assert NeuralDecoder(alpha=0.01).model.alpha == 0.01
    assert NeuralDecoder().model.alpha == 1e-4            # scikit-learn's default


def test_quick_study_writes_consistent_outputs(tmp_path):
    hyper, curves, drift, forms = ml_study.main(["--quick", "--out", str(tmp_path)])
    for name in ("hyperparams.csv", "learning_curves.csv", "input_forms.csv",
                 "drift.csv", "ml_study.png", "input_forms.png"):
        assert (tmp_path / name).exists()
    inputs = ml_study.QUICK["inputs"]
    # Exactly one selected setting per model family, input form and scenario.
    for scenario in ml_study.SCENARIOS:
        for family in ml_study.QUICK["grids"]:
            for form in inputs:
                chosen = [r for r in hyper if r["scenario"] == scenario and r["model"] == family
                          and r["input"] == form and r["selected"]]
                assert len(chosen) == 1
    sizes = ml_study.QUICK["train_sizes"]
    n_families = len(ml_study.QUICK["grids"])
    # learning_curves.csv (raw input only, original format): lookup, default
    # network and the tuned families, at every training size.
    trained = [r for r in curves if r["train_size"] > 0]
    assert len(trained) == len(ml_study.SCENARIOS) * (2 + n_families) * len(sizes)
    assert all("input" not in r for r in curves)
    # input_forms.csv: the tuned families once per input form, plus lookup and default.
    trained_forms = [r for r in forms if r["train_size"] > 0]
    assert len(trained_forms) == (len(ml_study.SCENARIOS)
                                  * (2 + n_families * len(inputs)) * len(sizes))
    # The raw rows in both files are the same runs.
    raw = [{k: v for k, v in r.items() if k != "input"} for r in forms
           if r["input"] in ("raw", "")]
    assert raw == curves
    # Drift: 2 trained decoders x every (p_train, p_test) pair, per scenario.
    ps = ml_study.QUICK["drift_ps"]
    trained_drift = [r for r in drift if r["p_train"] != ""]
    assert len(trained_drift) == len(ml_study.SCENARIOS) * 2 * len(ps) ** 2
    with open(tmp_path / "drift.csv") as f:
        assert all(0 <= float(r["test_error"]) <= 1 for r in csv.DictReader(f))
