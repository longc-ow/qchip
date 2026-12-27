"""Real chip data: Google's distance-25 repetition code, cut into distance-5 codes.

Source: "Suppressing quantum errors by scaling a surface code logical qubit"
(arXiv 2207.06431), data at https://zenodo.org/records/6804040 (CC BY 4.0). The
data is not in this repository. Download the zip, extract it, and point
`load_run` at the folder `repetition_code_bZ_d25_r50_center_5_5`.

The run: 25 data qubits, 24 checks, 50 rounds, 500,000 shots. Every shot has
51 layers of detection events: 50 measured rounds, plus one computed from the
final readout of the data qubits.

Three things differ from our simulator:

  * **Order.** The chain of qubits snakes across a 2D chip, and the files list
    the checks in a different order in the first and last layers. So columns
    are matched by qubit coordinates, never by position in the file.
  * **What is recorded.** Google stores one bit per shot: whether the parity of
    all 25 data qubits came out flipped. We need the flip of each qubit.
    `data_flips` recovers them exactly.
  * **Size.** The full code almost never fails (tens of failures in the whole
    run), so there is nothing to compare decoders on. Any 5 neighbouring data
    qubits and the 4 checks between them are a complete distance-5 code, which
    fails often enough. `window` cuts one out.
"""

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .decoders import canonical_correction
from .dem import Fault, merge_faults

RUN = "repetition_code_bZ_d25_r50_center_5_5"
DEFAULT_FOLDER = os.path.join(os.path.expanduser("~"), "qchip-data", "zenodo-6804040", RUN)
BLOCK = 5000                     # shots taken in a row with the same starting pattern
SPLIT = {"train": slice(0, 300_000), "validation": slice(300_000, 400_000),
         "test": slice(400_000, 500_000)}


# ------------------------------------------------------------- reading files
def read_b8(path: str, bits: int) -> np.ndarray:
    """Bit-packed shots -> (shots, bits). Each shot starts on a new byte and
    the lowest bit of a byte comes first."""
    packed = np.fromfile(path, dtype=np.uint8).reshape(-1, (bits + 7) // 8)
    return np.unpackbits(packed, axis=1, count=bits, bitorder="little")


def read_01(path: str) -> np.ndarray:
    """One '0' or '1' per line -> (shots,)."""
    with open(path, "rb") as f:
        text = f.read().split()
    return np.array(text, dtype="S1").view(np.uint8) - ord("0")


@dataclass
class Layout:
    """Where everything is, in chain order (one end of the code to the other).

    data, checks   (row, col) on the chip of each data qubit and each check;
                   check i sits between data qubits i and i + 1
    detector       (layers, checks): the file's column for each detector
    final_columns  the column of each data qubit in the final measurement
    round_columns  the column of each check within one round of measurements
    start_columns  the column of each data qubit in the starting pattern
    """
    data: List[Tuple[int, int]]
    checks: List[Tuple[int, int]]
    detector: np.ndarray
    final_columns: np.ndarray
    round_columns: np.ndarray
    start_columns: np.ndarray


def parse_layout(circuit: str) -> Layout:
    """Work out the chain from the text of circuit_ideal.stim: which two data
    qubits each check touches, walked from one end to the other."""
    place = {int(q): (int(r), int(c)) for r, c, q in
             re.findall(r"^QUBIT_COORDS\((\d+), (\d+)\) (\d+)", circuit, re.M)}
    measured = [[int(q) for q in line.split()]
                for line in re.findall(r"^M (.+)$", circuit, re.M)]
    check_qubits, data_qubits = measured[0], measured[-1]
    if any(m != check_qubits for m in measured[:-1]):
        raise ValueError("the checks are measured in a different order in some rounds")

    touches: Dict[int, set] = {a: set() for a in check_qubits}
    for line in re.findall(r"^CZ (.+)$", circuit, re.M):
        q = [int(x) for x in line.split()]
        for a, b in zip(q[::2], q[1::2]):
            check, data = (a, b) if a in touches else (b, a)
            touches[check].add(data)
    ends = [q for q in data_qubits if sum(q in t for t in touches.values()) == 1]
    if len(ends) != 2 or any(len(t) != 2 for t in touches.values()):
        raise ValueError("not a repetition code: the qubits do not form one chain")

    chain, order = [min(ends)], []
    while len(chain) < len(data_qubits):
        check = next(a for a, t in touches.items() if chain[-1] in t and a not in order)
        order.append(check)
        chain.append(next(q for q in touches[check] if q != chain[-1]))

    column = {place[a]: i for i, a in enumerate(order)}
    names = [tuple(map(int, m)) for m in
             re.findall(r"^DETECTOR\((\d+), (\d+), (\d+)\)", circuit, re.M)]
    detector = np.full((max(t for *_, t in names) + 1, len(order)), -1)
    for k, (r, c, t) in enumerate(names):
        detector[t, column[r, c]] = k
    if (detector < 0).any():
        raise ValueError("some detectors are missing")
    start = {int(q): int(i) for i, q in re.findall(r"sweep\[(\d+)\] (\d+)", circuit)}
    return Layout([place[q] for q in chain], [place[a] for a in order], detector,
                  np.array([data_qubits.index(q) for q in chain]),
                  np.array([check_qubits.index(a) for a in order]),
                  np.array([start[q] for q in chain]))


# --------------------------------------------------------- one run, in order
@dataclass
class HardwareRun:
    """events (shots, layers, checks) and flips (shots, data qubits), both in
    chain order. flips[s, q] = 1 if qubit q ended up different from how it
    started; decoders must never see it, it only makes labels."""
    events: np.ndarray
    flips: np.ndarray
    layout: Layout


def data_flips(events: np.ndarray, parity: np.ndarray) -> np.ndarray:
    """Which data qubits flipped, from detection events and the recorded parity.

    A running XOR over the layers gives the last layer's raw syndrome, which
    was computed from the data qubits themselves, so it says exactly which
    neighbours differ. That leaves two options, each the opposite of the other.
    With an odd number of qubits their parities differ, so the recorded parity
    picks the right one."""
    n_data = events.shape[2] + 1
    if n_data % 2 == 0:
        raise ValueError("the parity only settles it for an odd number of data qubits")
    last = np.bitwise_xor.reduce(events, axis=1)
    option = canonical_correction(last).astype(np.uint8)          # the one with qubit 0 unflipped
    wrong = np.bitwise_xor.reduce(option, axis=1) ^ np.asarray(parity, dtype=np.uint8)
    return option ^ wrong[:, None]


def load_run(folder: str = DEFAULT_FOLDER, shots: slice = slice(None)) -> HardwareRun:
    """Load (some) shots of the run. `shots` is a slice in the order the chip
    took them, e.g. SPLIT["train"]."""
    with open(os.path.join(folder, "circuit_ideal.stim")) as f:
        layout = parse_layout(f.read())
    packed_width = (layout.detector.size + 7) // 8
    packed = np.memmap(os.path.join(folder, "detection_events.b8"), dtype=np.uint8,
                       mode="r").reshape(-1, packed_width)[shots]
    bits = np.unpackbits(packed, axis=1, count=layout.detector.size, bitorder="little")
    events = bits[:, layout.detector]
    parity = read_01(os.path.join(folder, "obs_flips_actual.01"))[shots]
    return HardwareRun(events, data_flips(events, parity), layout)


def window(run: HardwareRun, start: int, d: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """The distance-d code on data qubits start ... start + d - 1.

    Returns (history, labels) in the same form our simulator gives: raw
    syndromes (shots, layers * (d - 1)) and the `optimal_flip` label, i.e.
    whether the canonical correction is the wrong one of the two."""
    if not 0 <= start <= run.flips.shape[1] - d:
        raise ValueError(f"no {d} data qubits starting at {start}")
    raw = np.bitwise_xor.accumulate(run.events[:, :, start:start + d - 1], axis=1)
    # The last layer is exact, so the canonical correction (which leaves the
    # first qubit alone) is wrong precisely when the first qubit did flip.
    return raw.reshape(len(raw), -1), run.flips[:, start].astype(np.int8)


def window_starts(run: HardwareRun, d: int = 5) -> List[int]:
    """Windows that share no qubit and no check: 0, 5, 10, 15, 20 for d = 5."""
    return list(range(0, run.flips.shape[1] - d + 1, d))


# ------------------------------------------------------ Google's own weights
def read_dem(path: str, layout: Layout) -> List[Fault]:
    """Read one of Google's .dem files, with detectors renumbered to
    layer * checks + check in chain order. `flip` is their label (the parity of
    all the data qubits), not ours. Faults on more than two detectors come with
    a suggested split into pairs, separated by ^; those are refused here."""
    index = np.empty(layout.detector.size, dtype=int)
    index[layout.detector.ravel()] = np.arange(layout.detector.size)
    faults = []
    with open(path) as f:
        for p, targets in re.findall(r"^error\(([^)]+)\) (.+)$", f.read(), re.M):
            if "^" in targets:
                raise ValueError("this file has faults on more than two detectors")
            detectors = sorted(int(index[int(k)]) for k in re.findall(r"D(\d+)", targets))
            faults.append(Fault(tuple(detectors), int("L0" in targets), float(p)))
    return faults


def cut_dem(faults: List[Fault], n_checks: int, start: int, d: int = 5) -> List[Fault]:
    """What a whole-chain error model looks like from inside `window(run, start, d)`.

    Detectors outside the window are dropped, so a flip of an outer data qubit,
    which fires one check inside and one outside, becomes a boundary edge.
    `flip` is set for our label: 1 if the window's first data qubit flips, which
    is what a fault does if it fires the window's first check but none of the
    others and is not a misread."""
    out = []
    for f in faults:
        places = [divmod(k, n_checks) for k in f.detectors]
        inside = [(t, c - start) for t, c in places if start <= c < start + d - 1]
        if not inside:
            continue
        others = [c for _, c in places if not start <= c < start + d - 1]
        if any(c not in (start - 1, start + d - 1) for c in others):
            raise ValueError(f"{f} reaches further than the next check")
        if len(inside) == 1:
            c = inside[0][1]
            if c not in (0, d - 2):
                raise ValueError(f"{f} fires a single check in the middle of the window")
            flip = int(c == 0)
        else:
            flip = 0
        out.append(Fault(tuple(sorted(t * (d - 1) + c for t, c in inside)), flip, f.p))
    return merge_faults(out)
