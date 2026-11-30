"""Distance-d bit-flip repetition code.

One logical bit is stored in d data qubits (|0_L> = |00...0>, |1_L> = |11...1>).
d-1 ancilla qubits measure the parities of neighbouring data qubits. Those
parities (the *syndrome*) reveal where bit flips probably happened without
revealing the stored logical value.

Layout: data qubits 0..d-1, ancillas d..2d-2. Ancilla i checks data i and i+1.

Repeated rounds (`rounds=r`): a real memory experiment measures the syndrome
over and over while the data waits. Each round is: idle (noise acts), copy the
parities onto the ancillas, measure and reset the ancillas. The ancillas are
reused every round (mid-circuit measure + reset) rather than allocating fresh
ones, so the chip stays at 2d-1 qubits however many rounds we run; fresh
ancillas would need d + r(d-1) qubits, i.e. 25 qubits for d=5, r=5, which is
beyond a state-vector simulator. The last round's ancillas are simply read out
with the data at the end.

The decoder then sees a *space-time* syndrome history of r(d-1) bits. Repeated
rounds let it tell a real data error (the parity changes and stays changed)
from a one-off measurement error (the parity blips for a single round).
"""

from dataclasses import dataclass

import numpy as np

from .circuit import Circuit


@dataclass
class RepetitionCode:
    d: int = 5
    rounds: int = 1

    def __post_init__(self):
        if self.d < 3 or self.d % 2 == 0:
            raise ValueError("use an odd distance d >= 3")
        if self.rounds < 1:
            raise ValueError("rounds must be at least 1")

    @property
    def n_checks(self) -> int:
        """Parity checks per round (one per ancilla)."""
        return self.d - 1

    @property
    def syndrome_length(self) -> int:
        """Bits in the full syndrome history: one set of checks per round."""
        return self.rounds * self.n_checks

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
        """Full memory experiment: encode, then `rounds` times: idle (memory
        noise) and extract the syndrome. Ancillas are measured and reset
        between rounds; the final round is read out at the end with the data.
        With rounds=1 this is exactly the original single-round circuit."""
        c = self.encode(logical)
        for r in range(self.rounds):
            c.idle(*self.data)
            self.extract_syndrome(c)
            if r < self.rounds - 1:
                c.measure_reset(*self.ancillas)
        return c

    def split(self, bits: np.ndarray):
        """Split the simulator output into (data_bits, syndrome_history).

        The simulator returns [mid-circuit records..., final qubits 0..2d-2].
        The history is ordered round by round, shape (shots, rounds*(d-1));
        the last d-1 columns are the final round."""
        n_mid = (self.rounds - 1) * self.n_checks
        final = bits[:, n_mid:]
        data = final[:, : self.d]
        history = np.concatenate([bits[:, :n_mid], final[:, self.d:]], axis=1)
        return data, history

    def last_round(self, history: np.ndarray) -> np.ndarray:
        """The final round's syndrome: what single-round decoders use."""
        return history[:, -self.n_checks:]
