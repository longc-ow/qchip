"""Distance-d bit-flip repetition code.

One logical bit is stored in d data qubits (|0_L> = |00...0>, |1_L> = |11...1>).
d-1 ancilla qubits measure the parities of neighbouring data qubits. Those
parities (the *syndrome*) reveal where bit flips probably happened without
revealing the stored logical value.

Layout: data qubits 0..d-1, ancillas d..2d-2. Ancilla i checks data i and i+1.
"""

from dataclasses import dataclass

import numpy as np

from .circuit import Circuit


@dataclass
class RepetitionCode:
    d: int = 5

    def __post_init__(self):
        if self.d < 3 or self.d % 2 == 0:
            raise ValueError("use an odd distance d >= 3")

    @property
    def n_qubits(self) -> int:
        return 2 * self.d - 1

    @property
    def data(self):
        return list(range(self.d))

    @property
    def ancillas(self):
        return list(range(self.d, 2 * self.d - 1))

    @property
    def neighbour_pairs(self):
        """Physically adjacent data qubits (where crosstalk can happen)."""
        return [(i, i + 1) for i in range(self.d - 1)]

    def encode(self, logical: int = 0) -> Circuit:
        """Prepare |0_L> or |1_L> on the data qubits."""
        c = Circuit(self.n_qubits)
        if logical:
            c.x(0)
        for q in self.data[1:]:
            c.cnot(0, q)
        return c

    def extract_syndrome(self, c: Circuit) -> Circuit:
        """Copy each neighbouring parity onto its ancilla."""
        for i, a in enumerate(self.ancillas):
            c.cnot(i, a)
            c.cnot(i + 1, a)
        return c

    def circuit(self, logical: int = 0) -> Circuit:
        """Full memory experiment: encode, idle (memory noise), extract syndrome."""
        c = self.encode(logical)
        c.idle(*self.data)
        return self.extract_syndrome(c)

    def split(self, bits: np.ndarray):
        """Split measured bits into (data_bits, syndrome)."""
        return bits[:, : self.d], bits[:, self.d:]
