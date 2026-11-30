"""Tests for the experiment script and the neural decoder's warning handling."""

import importlib.util
import os
import time
import warnings

import numpy as np

from qchip import StatevectorSimulator, NoiseModel
from qchip.decoders import NeuralDecoder
from qchip.repetition import RepetitionCode

# scripts/ is not a package, so load run_experiment.py by file path.
_SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "run_experiment.py")
_spec = importlib.util.spec_from_file_location("run_experiment", _SCRIPT)
run_experiment = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_experiment)


def test_simulate_keeps_rows_aligned_and_is_reproducible():
    code = RepetitionCode(3)
    sim = StatevectorSimulator()
    data, syn, logical = run_experiment.simulate(sim, code, NoiseModel(), shots=300, seed=4)
    assert data.shape == (300, 3) and syn.shape == (300, 2) and logical.shape == (300,)
    # Without noise every data qubit equals the stored logical value, so this
    # checks the shuffle moved data rows and labels together.
    assert np.all(data == logical[:, None])
    assert 0 < logical.sum() < 300                     # both values present, mixed
    again = run_experiment.simulate(sim, code, NoiseModel(), shots=300, seed=4)
    assert np.array_equal(again[2], logical)


def test_quick_run_is_fast_and_writes_outputs(tmp_path):
    t0 = time.time()
    rows = run_experiment.main(["--quick", "--out", str(tmp_path)])
    assert time.time() - t0 < 20
    assert len(rows) == 3 * len(run_experiment.QUICK_PS)
    assert (tmp_path / "results.csv").exists()
    assert (tmp_path / "decoder_comparison.png").exists()


def test_neural_decoder_records_non_convergence_instead_of_warning():
    rng = np.random.default_rng(0)
    syn = rng.integers(0, 2, size=(400, 4))
    labels = rng.integers(0, 2, size=400)       # pure noise: cannot converge in 2 steps
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # any leaked warning fails the test
        dec = NeuralDecoder(max_iter=2).fit(syn, labels)
    assert dec.converged is False
