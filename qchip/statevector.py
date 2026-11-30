"""Batched state-vector simulator.

The state of n qubits is a vector of 2**n complex amplitudes. We store it as a
tensor of shape (shots, 2, 2, ..., 2) so that

  * a gate on qubit q is a matrix multiply along axis q+1, and
  * every shot (with its own random noise) is simulated in parallel.

Qubit 0 is the most significant bit: basis state |q0 q1 ... q_{n-1}>.

Circuits may contain mid-circuit `measure_reset` ops. Their results come
first in the output of `run`, followed by the final measurement of every qubit.
"""

from typing import Optional

import numpy as np

from .circuit import Circuit
from .noise import NoiseModel

# Indices into the Pauli lookup used for gate noise.
_PAULI_X, _PAULI_Y, _PAULI_Z = 1, 2, 3


class StatevectorSimulator:
    def __init__(self, max_batch: int = 4096):
        # Memory per batch ~ max_batch * 2**n * 16 bytes; chunk to stay small.
        self.max_batch = max_batch

    # ------------------------------------------------------------------ public
    def statevector(self, circuit: Circuit) -> np.ndarray:
        """Noiseless final state as a flat vector of length 2**n."""
        if circuit.n_mid_measurements:
            raise ValueError("a circuit with mid-circuit measurements has no single "
                             "final state vector; use run() instead")
        psi = self._initial_state(circuit.n_qubits, 1)
        for op in circuit.ops:
            if op.kind == "gate":
                psi = self._apply_gate(psi, op.matrix, op.qubits)
        return psi.reshape(-1)

    def run(
        self,
        circuit: Circuit,
        shots: int,
        noise: Optional[NoiseModel] = None,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Simulate `shots` noisy runs and measure every qubit at the end.

        Returns an int8 array of shape (shots, n_mid + n_qubits): first the
        bits recorded by mid-circuit `measure_reset` ops (in circuit order),
        then the final measurement of qubits 0..n-1. Without mid-circuit
        measurements this is just (shots, n_qubits).
        """
        noise = noise or NoiseModel.noiseless()
        if shots == 0:                       # e.g. no shots happened to store logical 1
            return np.zeros((0, circuit.n_mid_measurements + circuit.n_qubits), dtype=np.int8)
        rng = np.random.default_rng(seed)
        out = []
        remaining = shots
        while remaining > 0:
            b = min(remaining, self.max_batch)
            out.append(self._run_batch(circuit, b, noise, rng))
            remaining -= b
        return np.concatenate(out, axis=0)

    # ---------------------------------------------------------------- internals
    @staticmethod
    def _initial_state(n: int, batch: int) -> np.ndarray:
        psi = np.zeros((batch,) + (2,) * n, dtype=complex)
        psi[(slice(None),) + (0,) * n] = 1.0
        return psi

    @staticmethod
    def _apply_gate(psi: np.ndarray, matrix: np.ndarray, qubits) -> np.ndarray:
        k = len(qubits)
        axes = [q + 1 for q in qubits]
        u = matrix.reshape((2,) * (2 * k))
        # Contract the gate's input indices with the target axes...
        psi = np.tensordot(u, psi, axes=(list(range(k, 2 * k)), axes))
        # ...which moves the output indices to the front; put them back.
        return np.moveaxis(psi, list(range(k)), axes)

    @staticmethod
    def _flip(psi: np.ndarray, q: int, mask: np.ndarray) -> None:
        """Apply Pauli X on qubit q, only for shots where mask is True."""
        if mask.any():
            psi[mask] = np.flip(psi[mask], axis=q + 1)

    @staticmethod
    def _phase(psi: np.ndarray, q: int, mask: np.ndarray) -> None:
        """Apply Pauli Z on qubit q, only for shots where mask is True."""
        if mask.any():
            idx = [slice(None)] * psi.ndim
            idx[0] = mask
            idx[q + 1] = 1
            psi[tuple(idx)] *= -1

    def _gate_noise(self, psi, qubits, p, rng):
        b = psi.shape[0]
        for q in qubits:
            hit = rng.random(b) < p
            pauli = np.where(hit, rng.integers(1, 4, size=b), 0)
            # Y = iXZ; the global phase doesn't affect measurements.
            self._phase(psi, q, (pauli == _PAULI_Z) | (pauli == _PAULI_Y))
            self._flip(psi, q, (pauli == _PAULI_X) | (pauli == _PAULI_Y))

    def _idle_noise(self, psi, qubits, noise: NoiseModel, rng):
        b = psi.shape[0]
        flips = {q: rng.random(b) < noise.idle_rate(q) for q in qubits}
        if noise.p_pair > 0:
            for a, c in noise.pairs:
                if a in flips and c in flips:
                    both = rng.random(b) < noise.p_pair
                    flips[a] ^= both
                    flips[c] ^= both
        for q, mask in flips.items():
            self._flip(psi, q, mask)

    def _measure_reset(self, psi, q, p_meas, rng):
        """Measure qubit q in every shot, collapse the state, reset q to |0>.

        1. P(q = 1) is the total |amplitude|^2 of the half of the state where
           q is 1. Sample the outcome per shot from it.
        2. Collapse: zero the half that wasn't observed, then renormalise.
        3. Reset: where the outcome was 1, flip q back to |0>.
        4. Readout error: the *recorded* bit is wrong with probability p_meas.
           The reset itself is assumed perfect (an unconditional reset to |0>,
           so a misread does not cause a wrong reset).
        Returns the recorded bits, shape (shots,).
        """
        b = psi.shape[0]
        one = [slice(None)] * psi.ndim
        one[q + 1] = 1
        sum_axes = tuple(range(1, psi.ndim))
        p1 = (np.abs(psi[tuple(one)]) ** 2).sum(axis=sum_axes[:-1])
        outcome = rng.random(b) < p1

        for value, mask in ((0, outcome), (1, ~outcome)):   # zero the other branch
            idx = [slice(None)] * psi.ndim
            idx[0] = mask
            idx[q + 1] = value
            psi[tuple(idx)] = 0
        norm = np.sqrt((np.abs(psi) ** 2).sum(axis=sum_axes))
        psi /= norm.reshape((b,) + (1,) * (psi.ndim - 1))

        self._flip(psi, q, outcome)                         # |1> -> |0>
        recorded = outcome.astype(np.int8)
        if p_meas > 0:
            recorded ^= (rng.random(b) < p_meas).astype(np.int8)
        return recorded

    def _run_batch(self, circuit, b, noise, rng):
        n = circuit.n_qubits
        psi = self._initial_state(n, b)
        records = []                            # one (b,) array per mid-circuit measurement
        for op in circuit.ops:
            if op.kind == "gate":
                psi = self._apply_gate(psi, op.matrix, op.qubits)
                if noise.p_gate > 0:
                    self._gate_noise(psi, op.qubits, noise.p_gate, rng)
            elif op.kind == "idle":
                self._idle_noise(psi, op.qubits, noise, rng)
            elif op.kind == "measure_reset":
                for q in op.qubits:
                    records.append(self._measure_reset(psi, q, noise.p_meas, rng))

        # Measure all qubits: sample a basis state from |amplitude|^2 per shot.
        probs = np.abs(psi.reshape(b, -1)) ** 2
        cdf = np.cumsum(probs, axis=1)
        cdf /= cdf[:, -1:]                      # guard against rounding drift
        r = rng.random((b, 1))
        outcome = (cdf < r).sum(axis=1)
        bits = ((outcome[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(np.int8)

        if noise.p_meas > 0:
            bits ^= (rng.random(bits.shape) < noise.p_meas).astype(np.int8)
        if records:
            bits = np.concatenate([np.stack(records, axis=1), bits], axis=1)
        return bits
