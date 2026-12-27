"""Tests for loading Google's repetition-code run and cutting it into windows.

The last tests need the downloaded data (see qchip/hardware.py) and are skipped
without it. Everything else runs on our own simulator or a made-up circuit."""

import os

import numpy as np
import pytest

from qchip import NoiseModel, StatevectorSimulator
from qchip.decoders import optimal_flip
from qchip.dem import Fault, edge_probabilities, sample_dem
from qchip.hardware import (
    BLOCK, DEFAULT_FOLDER, SPLIT, HardwareRun, cut_dem, data_flips, load_run, parse_layout,
    read_01, read_b8, read_dem, window, window_starts,
)
from qchip.repetition import RepetitionCode

# Three data qubits (5, 2, 7) and two checks (4, 1): the chain is 2 -4- 7 -1- 5.
# The layers list their detectors in different orders, as Google's file does.
CIRCUIT = """QUBIT_COORDS(0, 0) 5
QUBIT_COORDS(0, 1) 1
QUBIT_COORDS(1, 1) 7
QUBIT_COORDS(1, 2) 4
QUBIT_COORDS(2, 2) 2
CX sweep[0] 5 sweep[1] 2 sweep[2] 7
CZ 1 5 4 2
CZ 1 7 7 4
M 1 4
DETECTOR(0, 1, 0) rec[-2]
DETECTOR(1, 2, 0) rec[-1]
M 1 4
DETECTOR(1, 2, 1) rec[-1] rec[-3]
DETECTOR(0, 1, 1) rec[-2] rec[-4]
M 5 2 7
"""


def test_layout_follows_the_chain_not_the_file():
    layout = parse_layout(CIRCUIT)
    assert layout.data == [(2, 2), (1, 1), (0, 0)]
    assert layout.checks == [(1, 2), (0, 1)]
    assert layout.detector.tolist() == [[1, 0], [2, 3]]
    assert layout.final_columns.tolist() == [1, 2, 0]
    assert layout.round_columns.tolist() == [1, 0]
    assert layout.start_columns.tolist() == [1, 2, 0]


def test_layout_refuses_a_circuit_that_is_not_a_chain():
    with pytest.raises(ValueError, match="chain"):
        parse_layout(CIRCUIT.replace("CZ 1 7 7 4", "CZ 1 7"))


def test_reading_packed_and_text_shots(tmp_path):
    bits = np.random.default_rng(0).integers(0, 2, (7, 11), dtype=np.uint8)
    np.packbits(bits, axis=1, bitorder="little").tofile(tmp_path / "x.b8")
    assert np.array_equal(read_b8(str(tmp_path / "x.b8"), 11), bits)
    for newline in (b"\n", b"\r\n"):
        (tmp_path / "x.01").write_bytes(newline.join([b"0", b"1", b"1", b"0"]) + newline)
        assert read_01(str(tmp_path / "x.01")).tolist() == [0, 1, 1, 0]


def _simulated_run(d=7, rounds=3, shots=1500):
    """Our own simulator's shots, written down the way Google does it: an extra
    layer computed from the data qubits, and one parity bit per shot."""
    code, sim = RepetitionCode(d, rounds), StatevectorSimulator()
    noise = NoiseModel(p_idle=0.08, p_gate=0.01, p_meas=0.03)
    events, flips = [], []
    for logical in (0, 1):
        data, history = code.split(sim.run(code.circuit(logical), noise=noise, shots=shots,
                                           seed=logical))
        raw = np.concatenate([history, data[:, :-1] ^ data[:, 1:]], axis=1)
        raw = raw.reshape(shots, rounds + 1, d - 1).astype(np.uint8)
        raw[:, 1:] ^= raw[:, :-1].copy()
        events.append(raw)
        flips.append((data ^ logical).astype(np.uint8))
    return np.concatenate(events), np.concatenate(flips)


def test_flips_are_recovered_from_events_and_parity_alone():
    events, flips = _simulated_run()
    assert np.array_equal(data_flips(events, np.bitwise_xor.reduce(flips, axis=1)), flips)
    with pytest.raises(ValueError, match="odd"):
        data_flips(events[:, :, :-1], np.zeros(len(events), dtype=np.uint8))


@pytest.mark.parametrize("d", [3, 5])
def test_window_labels_match_optimal_flip(d):
    events, flips = _simulated_run()
    run = HardwareRun(events, flips, None)
    for start in range(7 - d + 1):
        history, labels = window(run, start, d)
        assert history.shape == (len(events), 4 * (d - 1))
        inside = flips[:, start:start + d].astype(np.int8)
        last = history[:, -(d - 1):]
        assert np.array_equal(last, inside[:, :-1] ^ inside[:, 1:])
        assert np.array_equal(labels, optimal_flip(inside, np.zeros(len(inside), np.int8), last))
    with pytest.raises(ValueError):
        window(run, 7 - d + 1, d)


def test_windows_share_nothing_and_the_split_respects_blocks():
    run = HardwareRun(np.zeros((1, 2, 24), np.uint8), np.zeros((1, 25), np.uint8), None)
    assert window_starts(run) == [0, 5, 10, 15, 20]
    edges = [(s.start, s.stop) for s in SPLIT.values()]
    assert all(a % BLOCK == 0 and b % BLOCK == 0 for a, b in edges)
    assert all(edges[i][1] == edges[i + 1][0] for i in range(len(edges) - 1))


def test_sampled_shots_have_the_right_rates():
    dem = [Fault((0, 1), 0, 0.05), Fault((1, 2), 1, 0.02), Fault((2,), 1, 0.10)]
    events, labels = sample_dem(dem, 200_000, 3, seed=1)
    pair, se, boundary = edge_probabilities(events)
    assert pair[0, 1] == pytest.approx(0.05, abs=0.003)
    assert pair[1, 2] == pytest.approx(0.02, abs=0.003)
    assert pair[0, 2] == pytest.approx(0.0, abs=4 * se[0, 2])
    assert boundary[2] == pytest.approx(0.10, abs=0.005)
    assert labels.mean() == pytest.approx(0.02 * 0.9 + 0.98 * 0.10, abs=0.004)


# ------------------------------------------------------------- the real data
needs_data = pytest.mark.skipif(not os.path.isdir(DEFAULT_FOLDER),
                                reason="Google's data is not downloaded")


@needs_data
def test_real_flips_match_the_raw_measurements():
    """The files also hold every raw measurement, which gives the true flip of
    each data qubit without going through detection events or the parity."""
    shots = slice(50_000, 65_000)                    # includes the high-energy event
    run = load_run(shots=shots)
    at = lambda name, bits: read_b8(os.path.join(DEFAULT_FOLDER, name), bits)[shots]
    measured, start = at("measurements.b8", 1225), at("sweep.b8", 25)
    final = measured[:, 1200:][:, run.layout.final_columns]
    begin = start[:, run.layout.start_columns]
    assert np.array_equal(final ^ begin, run.flips)
    rounds = measured[:, :1200].reshape(-1, 50, 24)[:, :, run.layout.round_columns]
    assert np.array_equal(rounds[:, 1:] ^ rounds[:, :-1], run.events[:, 1:50])
    assert np.array_equal(final[:, :-1] ^ final[:, 1:] ^ rounds[:, -1], run.events[:, 50])
    zero = np.zeros(len(final), np.int8)
    for k in window_starts(run):
        history, labels = window(run, k)
        assert np.array_equal(labels, optimal_flip(run.flips[:, k:k + 5].astype(np.int8), zero,
                                                   history[:, -4:].astype(np.int8)))


@needs_data
def test_googles_weights_sit_on_neighbouring_detectors():
    run = load_run(shots=slice(0, 10))
    faults = read_dem(os.path.join(DEFAULT_FOLDER, "pij_from_even_for_odd.dem"), run.layout)
    assert len(faults) == 3625
    for f in faults:
        layer, check = np.divmod(f.detectors, 24)
        if len(f.detectors) == 1:
            assert check[0] in (0, 23)
        else:
            assert abs(np.diff(layer)[0]) <= 1 and abs(np.diff(check)[0]) <= 1


def test_cut_dem_gives_the_outer_qubits_boundary_edges():
    """Whole chain of 4 checks; window on data qubits 1-3 (checks 1 and 2)."""
    n = 4
    faults = [Fault((0, 1), 0, 0.1),               # data qubit 1: outside check and first check
              Fault((1, 2), 0, 0.2),               # data qubit 2: inside
              Fault((2, 3), 0, 0.3),               # data qubit 3: last check and outside
              Fault((1, 5), 0, 0.05),              # check 1 misread
              Fault((0, 5), 0, 0.1),               # data qubit 1, mid-round: next layer
              Fault((3, 7), 0, 0.4)]               # a misread outside: gone
    cut = {(f.detectors, f.flip): f.p for f in cut_dem(faults, n, 1, d=3)}
    assert cut == pytest.approx({((0,), 1): 0.1, ((0, 1), 0): 0.2, ((1,), 0): 0.3,
                                 ((0, 2), 0): 0.05, ((2,), 1): 0.1})
    with pytest.raises(ValueError):
        cut_dem([Fault((0, 2), 0, 0.1)], n, 2, d=3)       # skips a check
