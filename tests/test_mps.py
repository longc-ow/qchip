"""Tests for the matrix-product-state backend, checked against the exact simulator."""

import numpy as np
import pytest

from qchip import Circuit, StatevectorSimulator, entanglement_entropy
from qchip.gates import rx, rz
from qchip.mps import MPSSimulator, MPS

exact = StatevectorSimulator()


def brickwork(n, layers, seed):
    """Random rotations on every qubit, then CNOTs on alternating neighbour pairs."""
    rng = np.random.default_rng(seed)
    c = Circuit(n)
    for layer in range(layers):
        for q in range(n):
            c.gate(rx(rng.uniform(0, 2 * np.pi)), q)
            c.gate(rz(rng.uniform(0, 2 * np.pi)), q)
        for q in range(layer % 2, n - 1, 2):
            if rng.random() < 0.5:
                c.cnot(q, q + 1)
            else:
                c.cnot(q + 1, q)              # reversed order exercises the SWAP path
    return c


def fidelity(a, b):
    return abs(np.vdot(a, b)) ** 2


def test_zero_state_is_a_product_state():
    mps = MPS.zero_state(4)
    assert mps.bond_dims == [1, 1, 1]
    psi = mps.to_statevector()
    assert psi[0] == 1 and np.allclose(psi[1:], 0)


@pytest.mark.parametrize("seed", range(4))
def test_matches_exact_simulator_without_truncation(seed):
    c = brickwork(n=7, layers=5, seed=seed)
    mps = MPSSimulator(max_bond=64).run(c)
    assert np.allclose(mps.to_statevector(), exact.statevector(c), atol=1e-10)
    assert mps.truncation_error < 1e-12


def test_bond_dimension_matches_schmidt_rank():
    """The bond at each cut equals the number of nonzero Schmidt coefficients."""
    n = 6
    c = Circuit(n).h(0)
    for q in range(n - 1):
        c.cnot(q, q + 1)                      # GHZ state: Schmidt rank 2 at every cut
    mps = MPSSimulator().run(c)
    assert mps.bond_dims == [2] * (n - 1)
    psi = mps.to_statevector()
    assert all(np.isclose(entanglement_entropy(psi, cut), 1) for cut in range(1, n))


def test_truncation_lowers_fidelity_and_is_tracked():
    c = brickwork(n=8, layers=6, seed=0)
    psi = exact.statevector(c)
    fids, errs = [], []
    for chi in (1, 2, 4, 16):
        mps = MPSSimulator(max_bond=chi).run(c)
        assert max(mps.bond_dims) <= chi
        fids.append(fidelity(psi, mps.to_statevector()))
        errs.append(mps.truncation_error)
    assert fids == sorted(fids)               # more bond dimension, better fidelity
    assert np.isclose(fids[-1], 1) and errs[-1] < 1e-12
    assert errs[0] > errs[1] > errs[2]


def test_truncated_state_stays_normalised():
    mps = MPSSimulator(max_bond=2).run(brickwork(n=8, layers=6, seed=1))
    assert np.isclose(np.linalg.norm(mps.to_statevector()), 1)


def test_rejects_non_neighbour_gates():
    with pytest.raises(ValueError):
        MPSSimulator().run(Circuit(3).cnot(0, 2))


def test_many_qubits_low_entanglement_is_cheap():
    """40 qubits: far beyond a state vector (2**40 amplitudes), but a shallow
    circuit keeps the bonds small, so the MPS stays tiny."""
    mps = MPSSimulator(max_bond=16).run(brickwork(n=40, layers=2, seed=2))
    assert max(mps.bond_dims) <= 4
    assert mps.memory() < 2000
