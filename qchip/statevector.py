"""Batched state-vector simulator.

The state of n qubits is a vector of 2**n complex amplitudes. We store it as a
tensor of shape (shots, 2, 2, ..., 2) so that

  * a gate on qubit q is a matrix multiply along axis q+1, and
  * every shot (with its own random noise) is simulated in parallel.

Qubit 0 is the most significant bit: basis state |q0 q1 ... q_{n-1}>.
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

        Returns an int8 array of shape (shots, n_qubits) of measured bits.
        """
        noise = noise or NoiseModel.noiseless()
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

    def _run_batch(self, circuit, b, noise, rng):
        n = circuit.n_qubits
        psi = self._initial_state(n, b)
        for op in circuit.ops:
            if op.kind == "gate":
                psi = self._apply_gate(psi, op.matrix, op.qubits)
                if noise.p_gate > 0:
                    self._gate_noise(psi, op.qubits, noise.p_gate, rng)
            elif op.kind == "idle":
                self._idle_noise(psi, op.qubits, noise, rng)

        # Measure all qubits: sample a basis state from |amplitude|^2 per shot.
        probs = np.abs(psi.reshape(b, -1)) ** 2
        cdf = np.cumsum(probs, axis=1)
        cdf /= cdf[:, -1:]                      # guard against rounding drift
        r = rng.random((b, 1))
        outcome = (cdf < r).sum(axis=1)
        bits = ((outcome[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(np.int8)

        if noise.p_meas > 0:
            bits ^= (rng.random(bits.shape) < noise.p_meas).astype(np.int8)
        return bits
