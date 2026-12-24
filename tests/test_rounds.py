"""Tests for mid-circuit measure+reset and repeated syndrome rounds."""

import numpy as np
import pytest

from qchip import Circuit, StatevectorSimulator, NoiseModel
from qchip.repetition import RepetitionCode
from qchip.decoders import LookupDecoder, MinWeightDecoder

sim = StatevectorSimulator()


# ------------------------------------------------------- measure + reset op
def test_measure_reset_records_outcome_and_resets_to_zero():
    c = Circuit(2).h(0).cnot(0, 1).measure_reset(1)
    bits = sim.run(c, shots=4000, seed=1)
    assert bits.shape == (4000, 3)                 # 1 mid-circuit bit + 2 final bits
    record, q0, q1 = bits[:, 0], bits[:, 1], bits[:, 2]
    assert np.all(record == q0)                    # Bell pair: record agrees with q0
    assert np.all(q1 == 0)                         # q1 was reset
    assert abs(record.mean() - 0.5) < 0.04


def test_measure_reset_readout_error_affects_record_not_reset():
    c = Circuit(1).x(0).measure_reset(0)
    bits = sim.run(c, shots=20000, noise=NoiseModel(p_meas=0.1), seed=2)
    assert abs(bits[:, 0].mean() - 0.9) < 0.01     # recorded 1, misread 10% of the time
    assert abs(bits[:, 1].mean() - 0.1) < 0.01     # final readout of the reset |0>, also 10% misread


def test_statevector_refuses_mid_circuit_measurement():
    with pytest.raises(ValueError):
        sim.statevector(Circuit(1).measure_reset(0))


# ------------------------------------------------------------ syndrome rounds
@pytest.mark.parametrize("d,rounds", [(3, 1), (3, 4), (5, 3), (5, 5)])
def test_round_counting_and_syndrome_shapes(d, rounds):
    code = RepetitionCode(d, rounds=rounds)
    c = code.circuit(0)
    assert code.n_qubits == 2 * d - 1                          # ancillas are reused
    assert sum(op.kind == "idle" for op in c.ops) == rounds
    assert sum(op.kind == "measure_reset" for op in c.ops) == rounds - 1
    assert c.n_mid_measurements == (rounds - 1) * (d - 1)
    bits = sim.run(c, shots=50, seed=3)
    data, history = code.split(bits)
    assert data.shape == (50, d)
    assert history.shape == (50, rounds * (d - 1)) == (50, code.syndrome_length)
    assert code.last_round(history).shape == (50, d - 1)


def test_one_round_is_the_original_circuit():
    """rounds=1 must reproduce the single-round experiment exactly."""
    code = RepetitionCode(5, rounds=1)
    names = [op.name for op in code.circuit(1).ops]
    assert "measure_reset" not in names
    noise = NoiseModel(p_idle=0.05, p_gate=0.005, p_meas=0.005)
    a = sim.run(code.circuit(1), shots=500, noise=noise, seed=4)
    b = sim.run(RepetitionCode(5).circuit(1), shots=500, noise=noise, seed=4)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("logical", [0, 1])
def test_noiseless_rounds_give_quiet_history(logical):
    code = RepetitionCode(5, rounds=3)
    data, history = code.split(sim.run(code.circuit(logical), shots=100, seed=5))
    assert np.all(data == logical)
    assert np.all(history == 0)


def test_data_error_persists_across_later_rounds():
    """A flip before round 2 shows up in rounds 2 and 3 but not round 1."""
    code = RepetitionCode(5, rounds=3)
    c = code.encode(0)
    c.idle(*code.data)
    code.extract_syndrome(c)
    c.measure_reset(*code.ancillas)                 # round 1: quiet
    c.x(2)                                          # data error between rounds
    for r in (2, 3):
        c.idle(*code.data)
        code.extract_syndrome(c)
        if r < 3:
            c.measure_reset(*code.ancillas)
    _, history = code.split(sim.run(c, shots=10, seed=6))
    rounds = history.reshape(10, 3, 4)
    assert np.all(rounds[:, 0] == 0)
    assert np.all(rounds[:, 1] == [0, 1, 1, 0])
    assert np.all(rounds[:, 2] == [0, 1, 1, 0])


def test_decoders_use_only_last_round_when_asked():
    rng = np.random.default_rng(7)
    history = rng.integers(0, 2, size=(300, 12)).astype(np.int8)   # 3 rounds of 4 checks
    last = history[:, -4:]
    assert np.array_equal(MinWeightDecoder(n_checks=4).predict_flip(history),
                          MinWeightDecoder().predict_flip(last))
    # An empty lookup table falls back to minimum-weight on the last round.
    empty = LookupDecoder(n_checks=4)
    assert np.array_equal(empty.predict_flip(history), MinWeightDecoder().predict_flip(last))
    assert empty.coverage(history) == 0.0


# ------------------------------------------------------------ detection events
from qchip.decoders import (                                                # noqa: E402
    detection_events, syndrome_features, FeatureDecoder, NeuralDecoder,
)


def _random_history(shots=500, rounds=5, n_checks=4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=(shots, rounds * n_checks)).astype(np.int8)


def test_detection_events_are_undone_by_a_running_xor():
    """Events and raw history carry the same information."""
    history = _random_history()
    events = detection_events(history, rounds=5, n_checks=4).reshape(-1, 5, 4)
    back = np.bitwise_xor.accumulate(events, axis=1).reshape(len(history), -1)
    assert np.array_equal(back, history)


def test_one_data_error_gives_two_events_in_one_round():
    # d = 5: data qubit 2 sits between checks 1 and 2. It flips before round 2,
    # so the raw history shows checks 1 and 2 lit from round 2 to the end.
    raw = np.zeros((5, 4), dtype=np.int8)
    raw[2:, [1, 2]] = 1
    events = detection_events(raw.reshape(1, -1), rounds=5, n_checks=4).reshape(5, 4)
    expected = np.zeros((5, 4), dtype=np.int8)
    expected[2, [1, 2]] = 1
    assert np.array_equal(events, expected)


def test_one_misread_ancilla_gives_two_events_in_one_check():
    # Check 0 is misread in round 2 only: events in rounds 2 and 3.
    raw = np.zeros((5, 4), dtype=np.int8)
    raw[2, 0] = 1
    events = detection_events(raw.reshape(1, -1), rounds=5, n_checks=4).reshape(5, 4)
    expected = np.zeros((5, 4), dtype=np.int8)
    expected[[2, 3], 0] = 1
    assert np.array_equal(events, expected)


def test_one_round_events_equal_the_syndrome():
    history = _random_history(rounds=1)
    assert np.array_equal(detection_events(history, rounds=1, n_checks=4), history)


def test_feature_forms_shapes_and_layout():
    history = _random_history()
    assert np.array_equal(syndrome_features(history, 5, 4, "raw"), history)
    both = syndrome_features(history, 5, 4, "both")
    assert both.shape == (len(history), 40)
    assert np.array_equal(both[:, :20], history)
    assert np.array_equal(both[:, 20:], detection_events(history, 5, 4))
    with pytest.raises(ValueError):
        syndrome_features(history, 5, 4, "nonsense")


def test_lookup_table_is_unchanged_by_detection_events():
    """A one-to-one change of input cannot help or hurt a lookup table: each
    history still gets its own entry. (Only checked on histories seen in
    training: for unseen ones the fallback decoder reads the last round,
    which means something different in the events form.)"""
    history = _random_history(shots=3000, rounds=3)
    labels = np.random.default_rng(1).integers(0, 2, size=len(history))
    raw = FeatureDecoder(LookupDecoder(4), rounds=3, n_checks=4, form="raw").fit(history, labels)
    ev = FeatureDecoder(LookupDecoder(4), rounds=3, n_checks=4, form="events").fit(history, labels)
    assert np.array_equal(raw.predict_flip(history), ev.predict_flip(history))


def test_feature_decoder_names_and_passes_converted_input():
    history = _random_history(rounds=3)
    labels = history[:, -1]                      # learnable from the raw input
    dec = FeatureDecoder(NeuralDecoder(hidden=(8,), max_iter=50), 3, 4, form="events")
    assert dec.name == "Neural network [events]"
    dec.fit(history, labels)
    assert dec.inner.model.n_features_in_ == 12
    assert FeatureDecoder(NeuralDecoder(), 3, 4, form="both").name == "Neural network [both]"
