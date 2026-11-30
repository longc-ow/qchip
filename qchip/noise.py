"""Stochastic Pauli noise for a small chip.

Noise is modelled by randomly inserting Pauli errors (X, Y or Z) into each
shot. This "Pauli twirl" approximation is standard in error-correction studies
and lets us simulate many shots in parallel.

Supported noise sources:
  * gate noise     - after every gate, each involved qubit gets a random
                     X/Y/Z error with probability p_gate
  * idle noise     - during an `idle` step, qubit q gets an X (bit) flip with
                     its own probability p_idle[q] (real chips have bad qubits)
  * crosstalk      - during an `idle` step, each coupled pair (a, b) flips
                     *together* with probability p_pair (correlated noise)
  * readout noise  - each measured bit is reported wrong with probability p_meas
"""

from dataclasses import dataclass, field
from typing import Dict, Sequence, Tuple, Union

import numpy as np


@dataclass
class NoiseModel:
    p_gate: float = 0.0
    p_idle: Union[float, Dict[int, float]] = 0.0
    p_pair: float = 0.0
    pairs: Sequence[Tuple[int, int]] = field(default_factory=tuple)
    p_meas: float = 0.0

    def idle_rate(self, q: int) -> float:
        if isinstance(self.p_idle, dict):
            return self.p_idle.get(q, 0.0)
        return self.p_idle

    @staticmethod
    def noiseless() -> "NoiseModel":
        return NoiseModel()
