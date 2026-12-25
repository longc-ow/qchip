"""Tests for detector error models and the decoders built on them."""

import itertools

import numpy as np
import pytest

from qchip import NoiseModel, StatevectorSimulator
from qchip.decoders import MatchingDecoder, detection_events, optimal_flip
from qchip.dem import (
    Fault, LikelihoodDecoder, WeightedMatchingDecoder, _layout_edges, edge_probabilities,
    estimate_dem, learn_flips, merge_faults, raw_faults, split_ambiguous, tile_dem, true_dem,
)
from qchip.repetition import RepetitionCode

P = 0.04


def _noise(code, crosstalk):
    if crosstalk:
        return NoiseModel(p_idle=P / 4, p_pair=P, pairs=code.neighbour_pairs,
                          p_gate=P / 10, p_meas=P / 10)
    return NoiseModel(p_idle=P, p_gate=P / 10, p_meas=P / 10)


def _sample(dem, n_det, shots, seed):
    """Draw detection events and labels straight from a DEM."""
    rng = np.random.default_rng(seed)
    events, labels = np.zeros((shots, n_det), dtype=np.int8), np.zeros(shots, dtype=np.int8)
    for f in dem:
        hit = rng.random(shots) < f.p
        for d in f.detectors:
            events[:, d] ^= hit
        labels ^= (hit & bool(f.flip)).astype(np.int8)
    return events, labels


def _to_history(events, rounds, n_checks):
    grid = events.reshape(-1, rounds, n_checks)
    return np.bitwise_xor.accumulate(grid, axis=1).reshape(len(events), -1)


# --------------------------------------------------------- the true error model
@pytest.mark.parametrize("crosstalk", [False, True])
def test_every_fault_is_a_graph_edge(crosstalk):
    """Crosstalk included: a pair flip hits the check between the two qubits
    twice, which cancels. So matching can represent all of this noise."""
    code = RepetitionCode(5, rounds=4)
    assert max(len(f.detectors) for f in raw_faults(code, _noise(code, crosstalk))) == 2


def test_known_faults_have_the_expected_signature():
    code = RepetitionCode(5, rounds=4)
    memory = {f.detectors: f for f in true_dem(code, NoiseModel(p_idle=P))}
    assert set(memory) == {e for e in _layout_edges(4, 4) if len(e) == 1 or e[1] == e[0] + 1}
    assert memory[(4,)].flip == 1 and memory[(7,)].flip == 0          # qubit 0, qubit 4
    pairs = {f.detectors for f in true_dem(
        code, NoiseModel(p_pair=P, pairs=code.neighbour_pairs))}
    assert {(5,), (4, 6), (5, 7), (6,)} <= pairs                      # round 1
    misread = {f.detectors for f in true_dem(code, NoiseModel(p_meas=P))}
    assert (5, 9) in misread and (13,) in misread                     # mid, final round


@pytest.mark.parametrize("crosstalk", [False, True])
def test_dem_predicts_the_simulator(crosstalk):
    """Detector and label rates from the DEM match real simulated shots."""
    code, shots = RepetitionCode(3, rounds=3), 40000
    noise = _noise(code, crosstalk)
    data, history = code.split(StatevectorSimulator().run(code.circuit(0), shots, noise, seed=1))
    labels = optimal_flip(data, np.zeros(shots, dtype=np.int8), code.last_round(history))
    dem = true_dem(code, noise)
    seen = np.append(detection_events(history, 3, 2).mean(axis=0), labels.mean())
    expected = [(1 - np.prod([1 - 2 * f.p for f in dem if d in f.detectors])) / 2
                for d in range(6)]
    expected.append((1 - np.prod([1 - 2 * f.p for f in dem if f.flip])) / 2)
    assert np.allclose(seen, expected, atol=4 * np.sqrt(0.25 / shots))


def test_logical_one_has_the_same_detectable_faults():
    """Preparing |1_L> adds one X gate. Its noise flips every data qubit, which
    no check can see; everything else is the same."""
    code = RepetitionCode(5, rounds=3)
    noise = _noise(code, True)
    seen = [merge_faults([f for f in raw_faults(code, noise, v) if f.detectors])
            for v in (0, 1)]
    assert [(f.detectors, f.flip) for f in seen[0]] == [(f.detectors, f.flip) for f in seen[1]]
    assert np.allclose([f.p for f in seen[0]], [f.p for f in seen[1]])
    hidden = [f for f in raw_faults(code, noise, 1) if not f.detectors and f.flip]
    assert len(hidden) == 1


def test_merge_uses_the_xor_rule():
    merged = merge_faults([Fault((0,), 1, 0.1), Fault((0,), 1, 0.2), Fault((0,), 0, 0.3)])
    assert [(f.detectors, f.flip) for f in merged] == [((0,), 0), ((0,), 1)]
    assert np.isclose(merged[1].p, 0.1 * 0.8 + 0.2 * 0.9)


# -------------------------------------------------------------------- decoders
@pytest.mark.parametrize("crosstalk", [False, True])
def test_single_faults_are_corrected_except_the_ambiguous_ones(crosstalk):
    pytest.importorskip("pymatching")
    code = RepetitionCode(5, rounds=4)
    dem = true_dem(code, _noise(code, crosstalk))
    kept, lost = split_ambiguous(dem)
    dec = WeightedMatchingDecoder(4, 4, dem)

    def answer(f):
        events = np.zeros((1, 16), dtype=np.int8)
        events[0, list(f.detectors)] = 1
        return dec.predict_flip(_to_history(events, 4, 4))[0]

    assert all(answer(f) == f.flip for f in kept)
    # An encoding fault on qubit 0 looks like a memory error on qubit 1 but
    # leaves a logical error: the encoding circuit is not fault-tolerant.
    assert ((0, 1), 1) in [(f.detectors, f.flip) for f in lost]
    assert all(answer(f) != f.flip for f in lost)


def test_equal_weights_on_the_basic_edges_is_plain_matching():
    """Both decoders must pick a lowest-weight explanation. With equal weights
    there can be ties, which they may break differently, so compare each with
    a brute-force search over all sets of faults instead of with each other."""
    pytest.importorskip("pymatching")
    d, rounds, n_checks = 3, 3, 2
    dem = [Fault(e, int(len(e) == 1 and e[0] % n_checks == 0), 0.1)
           for e in _layout_edges(rounds, n_checks)]
    cheapest = {}
    for chosen in itertools.product([0, 1], repeat=len(dem)):
        pattern, flip = 0, 0
        for f in itertools.compress(dem, chosen):
            pattern ^= sum(1 << k for k in f.detectors)
            flip ^= f.flip
        key = (pattern, flip)
        cheapest[key] = min(cheapest.get(key, 99), sum(chosen))
    events = np.array(list(itertools.product([0, 1], repeat=6)), dtype=np.int8)
    history = _to_history(events, rounds, n_checks)
    patterns = events @ (1 << np.arange(6))
    for dec in (MatchingDecoder(d, rounds), WeightedMatchingDecoder(rounds, n_checks, dem)):
        for pattern, flip in zip(patterns, dec.predict_flip(history)):
            assert cheapest[pattern, int(flip)] <= cheapest[pattern, 1 - int(flip)]


def test_likelihood_decoder_is_exact_and_at_least_as_good_as_matching():
    pytest.importorskip("pymatching")
    code = RepetitionCode(3, rounds=3)
    dem = true_dem(code, _noise(code, True))
    best = LikelihoodDecoder(3, 2, dem)
    assert np.isclose(best.table.sum(), 1.0)
    events, labels = _sample(dem, 6, 100000, seed=3)
    history = _to_history(events, 3, 2)
    error = (best.predict_flip(history) != labels).mean()
    assert abs(error - best.expected_error()) < 0.004
    # Compare exact error rates over all 64 patterns, not sampled ones.
    every = np.array(list(itertools.product([0, 1], repeat=6)), dtype=np.int8)
    answer = WeightedMatchingDecoder(3, 2, dem).predict_flip(_to_history(every, 3, 2))
    keys = every @ (1 << np.arange(6))
    matching_error = best.table[1 - answer, keys].sum()
    assert best.expected_error() <= matching_error < 1.05 * best.expected_error()
    with pytest.raises(ValueError):
        LikelihoodDecoder(10, 4, [])


# ------------------------------------------------------------------- estimator
def test_estimator_recovers_known_probabilities():
    dem = [Fault((0,), 1, 0.05), Fault((0, 1), 0, 0.08), Fault((1, 2), 0, 0.02),
           Fault((2,), 0, 0.1)]
    events, _ = _sample(dem, 3, 200000, seed=4)
    pair, _, boundary = edge_probabilities(events)
    assert np.allclose([pair[0, 1], pair[1, 2], pair[0, 2]], [0.08, 0.02, 0], atol=0.003)
    assert np.allclose(boundary, [0.05, 0, 0.1], atol=0.004)


def test_estimated_dem_matches_the_true_one():
    code = RepetitionCode(5, rounds=4)
    kept, _ = split_ambiguous(true_dem(code, _noise(code, True)))
    events, _ = _sample(kept, 16, 200000, seed=5)
    estimated = {f.detectors: f for f in estimate_dem(_to_history(events, 4, 4), 4, 4)}
    for f in kept:
        if f.p > 0.005:
            assert estimated[f.detectors].flip == f.flip
            assert abs(estimated[f.detectors].p - f.p) < 0.005


def test_labels_fix_the_edges_geometry_gets_wrong():
    """Encoding faults join check 0 to a far check and flip the answer. The
    geometric rule says they don't; labelled shots say they do."""
    code = RepetitionCode(5, rounds=4)
    kept = {f.detectors: f for f in split_ambiguous(true_dem(code, _noise(code, False)))[0]}
    events, labels = _sample(kept.values(), 16, 200000, seed=7)
    history = _to_history(events, 4, 4)
    guessed = {f.detectors: f for f in estimate_dem(history, 4, 4)}
    assert guessed[(0, 3)].flip == 0 and kept[(0, 3)].flip == 1
    learned = {f.detectors: f for f in learn_flips(guessed.values(), history, labels, 4, 4)}
    assert all(learned[e].flip == f.flip for e, f in kept.items())
    few = learn_flips(guessed.values(), history[:5], labels[:5], 4, 4)    # too little data
    assert [f.flip for f in few] == [f.flip for f in guessed.values()]


def test_label_learning_handles_long_histories():
    """80 detectors do not fit in a 64-bit key; the last one must still count."""
    events = np.zeros((40, 80), dtype=np.int8)
    events[:20, 79] = 1
    labels = events[:, 79].copy()
    dem = [Fault((0,), 1, 0.1), Fault((79,), 0, 0.1)]
    assert [f.flip for f in learn_flips(dem, _to_history(events, 20, 4), labels, 20, 4)] == [1, 1]


def test_estimator_works_with_very_little_data():
    pytest.importorskip("pymatching")
    quiet = np.zeros((20, 16), dtype=np.int8)
    dec = WeightedMatchingDecoder(4, 4).fit(quiet)
    every = np.random.default_rng(6).integers(0, 2, size=(200, 16)).astype(np.int8)
    assert set(np.unique(dec.predict_flip(every))) <= {0, 1}          # always decodable


@pytest.mark.parametrize("new_rounds", [3, 5, 9])
def test_tiling_reproduces_the_model_at_another_length(new_rounds):
    """Same noise every round, so a 5-round model stretched to n rounds must
    equal the model built for n rounds directly."""
    def model(rounds):
        code = RepetitionCode(5, rounds=rounds)
        return split_ambiguous(true_dem(code, _noise(code, True)))[0]
    tiled = {f.detectors: f for f in tile_dem(model(5), 5, new_rounds, 4)}
    direct = {f.detectors: f for f in model(new_rounds)}
    assert set(tiled) == set(direct)
    for key, f in direct.items():
        assert tiled[key].flip == f.flip and np.isclose(tiled[key].p, f.p)


def test_quick_matching_study_writes_consistent_outputs(tmp_path):
    pytest.importorskip("pymatching")
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "matching_study.py")
    spec = importlib.util.spec_from_file_location("matching_study", path)
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)

    accuracy, paired, edges, rounds = study.main(["--quick", "--out", str(tmp_path)])
    for name in ("accuracy.csv", "paired.csv", "edges.csv", "rounds.csv", "matching.png"):
        assert (tmp_path / name).exists()
    n_sc = len(study.SCENARIOS)
    assert len(rounds) == n_sc * 6 * len(study.QUICK["test_rounds"])
    assert all(0 <= r["test_error"] <= 1 for r in accuracy + rounds)
    assert all(np.isclose(r["a_minus_b"], r["error_a"] - r["error_b"]) for r in paired)
