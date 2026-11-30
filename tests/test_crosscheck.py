"""Cross-checks against standard tools. These need the optional extras in
requirements-dev.txt (Qiskit, PyMatching) and are skipped without them."""

import numpy as np
import pytest

from qchip import Circuit, StatevectorSimulator
from qchip.gates import rx, rz
from qchip.decoders import MinWeightDecoder


def _random_unitary(dim, rng):
    """A random unitary from the QR decomposition of a complex Gaussian matrix."""
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


@pytest.mark.parametrize("seed", range(10))
def test_statevector_matches_qiskit(seed):
    qiskit = pytest.importorskip("qiskit")
    from qiskit.quantum_info import Statevector

    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 6))
    ours, theirs = Circuit(n), qiskit.QuantumCircuit(n)
    for _ in range(25):
        kind = rng.integers(0, 6)
        a, b = (int(x) for x in rng.choice(n, size=2, replace=False))
        theta = float(rng.uniform(0, 2 * np.pi))
        if kind == 0:
            ours.h(a); theirs.h(a)
        elif kind == 1:
            ours.gate(rx(theta), a); theirs.rx(theta, a)
        elif kind == 2:
            ours.gate(rz(theta), a); theirs.rz(theta, a)
        elif kind == 3:
            ours.gate("S", a); theirs.s(a)
        elif kind == 4:
            ours.cnot(a, b); theirs.cx(a, b)
        else:
            u = _random_unitary(4, rng)
            ours.gate(u, a, b)
            # Qiskit is little-endian: the FIRST listed qubit is the LEAST
            # significant bit of the matrix index, the opposite of qchip.
            # Listing the qubits reversed makes the same 4x4 matrix mean the same gate.
            theirs.unitary(u, [b, a])

    psi = StatevectorSimulator().statevector(ours)
    # qchip: qubit 0 is the most significant bit. Qiskit: qubit 0 is the least
    # significant. Reversing the order of the qubit axes converts between them.
    psi_qiskit_order = psi.reshape((2,) * n).transpose(range(n - 1, -1, -1)).reshape(-1)
    expected = np.asarray(Statevector(theirs).data)
    assert np.allclose(psi_qiskit_order, expected, atol=1e-10)


@pytest.mark.parametrize("d", [3, 5, 7])
def test_matching_equals_min_weight_for_one_round(d):
    pytest.importorskip("pymatching")
    from qchip.decoders import MatchingDecoder

    rng = np.random.default_rng(d)
    syndrome = rng.integers(0, 2, size=(500, d - 1)).astype(np.int8)
    assert np.array_equal(MatchingDecoder(d).predict_flip(syndrome),
                          MinWeightDecoder().predict_flip(syndrome))


def test_matching_ignores_a_one_round_measurement_blip():
    """With 3 rounds, a check that fires in round 2 only looks like a
    measurement error (two detection events at the same check, one round
    apart), so matching pairs them with a timelike edge and applies no
    data correction."""
    pytest.importorskip("pymatching")
    from qchip.decoders import MatchingDecoder

    d, rounds = 5, 3
    history = np.zeros((1, rounds, d - 1), dtype=np.int8)
    history[0, 1, 0] = 1                                # check 0 blips in round 2 only
    flat = history.reshape(1, -1)
    assert MatchingDecoder(d, rounds).predict_flip(flat)[0] == 0

    # A persistent change (data error) in the same place is corrected as usual:
    history[0, 1:, 0] = 1                               # check 0 fires in rounds 2 and 3
    flips = MatchingDecoder(d, rounds).predict_flip(history.reshape(1, -1))
    assert np.array_equal(flips, MinWeightDecoder(n_checks=d - 1).predict_flip(history.reshape(1, -1)))
