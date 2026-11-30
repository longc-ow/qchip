import numpy as np
import pytest

from qchip import Circuit, StatevectorSimulator, NoiseModel, entanglement_entropy
from qchip.gates import rx
from qchip.repetition import RepetitionCode
from qchip.decoders import (
    canonical_correction, optimal_flip, logical_failures, MinWeightDecoder, LookupDecoder,
)

sim = StatevectorSimulator()


# ------------------------------------------------------------------ simulator
def test_x_twice_is_identity():
    c = Circuit(1).x(0).x(0)
    assert np.allclose(sim.statevector(c), [1, 0])


def test_bit_ordering_qubit0_is_most_significant():
    c = Circuit(3).x(0)
    psi = sim.statevector(c)
    assert np.isclose(abs(psi[0b100]), 1)


def test_bell_state_amplitudes_and_sampling():
    c = Circuit(2).h(0).cnot(0, 1)
    psi = sim.statevector(c)
    assert np.allclose(psi, np.array([1, 0, 0, 1]) / np.sqrt(2))
    bits = sim.run(c, shots=20000, seed=1)
    assert np.all(bits[:, 0] == bits[:, 1])            # always correlated
    assert abs(bits[:, 0].mean() - 0.5) < 0.02         # 50/50


def test_cnot_on_non_adjacent_and_reversed_qubits():
    c = Circuit(3).x(2).cnot(2, 0)
    psi = sim.statevector(c)
    assert np.isclose(abs(psi[0b101]), 1)


def test_rotation_probabilities():
    theta = 0.7
    c = Circuit(1).gate(rx(theta), 0)
    psi = sim.statevector(c)
    assert np.isclose(abs(psi[1]) ** 2, np.sin(theta / 2) ** 2)


def test_state_stays_normalised():
    c = Circuit(4).h(0).cnot(0, 1).gate(rx(1.1), 2).cnot(2, 3).h(3)
    assert np.isclose(np.linalg.norm(sim.statevector(c)), 1)


def test_zero_shots_returns_empty_array():
    """Regression: run(shots=0) used to crash. The experiment can ask for 0
    shots of one logical value when the total shot count is small."""
    bits = sim.run(Circuit(3).h(0), shots=0)
    assert bits.shape == (0, 3) and bits.dtype == np.int8
    with_records = Circuit(2).measure_reset(1)
    assert sim.run(with_records, shots=0).shape == (0, 3)


def test_invalid_qubits_rejected():
    with pytest.raises(ValueError):
        Circuit(2).cnot(0, 0)
    with pytest.raises(ValueError):
        Circuit(2).x(5)


# ---------------------------------------------------------------------- noise
def test_idle_flip_rate_matches_probability():
    c = Circuit(1).idle(0)
    bits = sim.run(c, shots=40000, noise=NoiseModel(p_idle=0.1), seed=2)
    assert abs(bits.mean() - 0.1) < 0.01


def test_crosstalk_flips_pairs_together():
    c = Circuit(2).idle(0, 1)
    noise = NoiseModel(p_pair=0.2, pairs=[(0, 1)])
    bits = sim.run(c, shots=20000, noise=noise, seed=3)
    assert np.all(bits[:, 0] == bits[:, 1])
    assert abs(bits[:, 0].mean() - 0.2) < 0.015


def test_readout_error_rate():
    c = Circuit(1)
    bits = sim.run(c, shots=40000, noise=NoiseModel(p_meas=0.05), seed=4)
    assert abs(bits.mean() - 0.05) < 0.006


# --------------------------------------------------------------- entanglement
def test_product_state_has_zero_entropy():
    c = Circuit(2).h(0).h(1)
    assert np.isclose(entanglement_entropy(sim.statevector(c), 1), 0, atol=1e-9)


def test_bell_state_has_one_bit():
    c = Circuit(2).h(0).cnot(0, 1)
    assert np.isclose(entanglement_entropy(sim.statevector(c), 1), 1)


def test_ghz_entropy_is_one_bit_at_every_cut():
    n = 5
    c = Circuit(n).h(0)
    for q in range(1, n):
        c.cnot(0, q)
    psi = sim.statevector(c)
    for cut in range(1, n):
        assert np.isclose(entanglement_entropy(psi, cut), 1)


# ------------------------------------------------------------ repetition code
@pytest.mark.parametrize("logical", [0, 1])
def test_noiseless_code_has_no_errors(logical):
    code = RepetitionCode(5)
    bits = sim.run(code.circuit(logical), shots=200, seed=5)
    data, syn = code.split(bits)
    assert np.all(data == logical)
    assert np.all(syn == 0)


def test_single_flip_gives_expected_syndrome():
    code = RepetitionCode(5)
    c = code.encode(0).x(2)              # deliberately flip data qubit 2
    code.extract_syndrome(c)
    bits = sim.run(c, shots=10, seed=6)
    _, syn = code.split(bits)
    assert np.all(syn == [0, 1, 1, 0])


def test_canonical_correction_reproduces_syndrome():
    rng = np.random.default_rng(7)
    e = rng.integers(0, 2, size=(500, 5)).astype(np.int8)
    s = e[:, :-1] ^ e[:, 1:]
    c = canonical_correction(s)
    assert np.all((c[:, :-1] ^ c[:, 1:]) == s)
    assert np.all((c == e).all(axis=1) | (c != e).all(axis=1))


def test_min_weight_corrects_all_single_errors():
    d = 5
    e = np.eye(d, dtype=np.int8)
    s = e[:, :-1] ^ e[:, 1:]
    logical = np.zeros(d, dtype=np.int8)
    fails = logical_failures(e, logical, s, MinWeightDecoder().predict_flip(s))
    assert not fails.any()


def test_lookup_learns_optimal_labels():
    rng = np.random.default_rng(8)
    e = (rng.random((2000, 5)) < 0.1).astype(np.int8)
    s = e[:, :-1] ^ e[:, 1:]
    logical = np.zeros(len(e), dtype=np.int8)
    labels = optimal_flip(e, logical, s)
    dec = LookupDecoder().fit(s, labels)
    lookup_fail = logical_failures(e, logical, s, dec.predict_flip(s)).mean()
    mw_fail = logical_failures(e, logical, s, MinWeightDecoder().predict_flip(s)).mean()
    assert lookup_fail <= mw_fail + 1e-9
