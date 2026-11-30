"""A minimal circuit description, independent of how it gets simulated.

Keeping the circuit separate from the simulator means a different backend
(e.g. a matrix-product-state simulator) can run the same circuits later.
"""

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple, Union

import numpy as np

from .gates import GATES


@dataclass
class Op:
    kind: str                      # "gate", "idle" or "measure_reset"
    qubits: Tuple[int, ...]
    matrix: Union[np.ndarray, None] = None
    name: str = ""


@dataclass
class Circuit:
    n_qubits: int
    ops: List[Op] = field(default_factory=list)

    def _check(self, qubits: Sequence[int]) -> Tuple[int, ...]:
        qubits = tuple(int(q) for q in qubits)
        if len(set(qubits)) != len(qubits):
            raise ValueError(f"repeated qubit in {qubits}")
        for q in qubits:
            if not 0 <= q < self.n_qubits:
                raise ValueError(f"qubit {q} out of range for {self.n_qubits} qubits")
        return qubits

    def gate(self, name_or_matrix, *qubits: int) -> "Circuit":
        """Add a gate by name ("H", "CNOT", ...) or by explicit unitary matrix."""
        qubits = self._check(qubits)
        if isinstance(name_or_matrix, str):
            name, matrix = name_or_matrix, GATES[name_or_matrix]
        else:
            name, matrix = "U", np.asarray(name_or_matrix, dtype=complex)
        if matrix.shape != (2 ** len(qubits),) * 2:
            raise ValueError(f"gate {name} has shape {matrix.shape}, needs {len(qubits)} qubits")
        self.ops.append(Op("gate", qubits, matrix, name))
        return self

    def idle(self, *qubits: int) -> "Circuit":
        """Mark a time step where these qubits sit idle and pick up memory noise."""
        qubits = self._check(qubits or range(self.n_qubits))
        self.ops.append(Op("idle", qubits, name="idle"))
        return self

    def measure_reset(self, *qubits: int) -> "Circuit":
        """Measure these qubits mid-circuit, record the results, then reset
        them to |0> so they can be reused (e.g. ancillas between syndrome
        rounds). Reusing ancillas keeps the qubit count, and so the 2**n
        state size, the same however many rounds are run."""
        qubits = self._check(qubits)
        self.ops.append(Op("measure_reset", qubits, name="measure_reset"))
        return self

    @property
    def n_mid_measurements(self) -> int:
        """How many bits mid-circuit measurements will record per shot."""
        return sum(len(op.qubits) for op in self.ops if op.kind == "measure_reset")

    # Convenience shorthands
    def h(self, q): return self.gate("H", q)
    def x(self, q): return self.gate("X", q)
    def z(self, q): return self.gate("Z", q)
    def cnot(self, c, t): return self.gate("CNOT", c, t)
