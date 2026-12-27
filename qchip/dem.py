"""Detector error models: which fault flips which detectors, and how often.

A *detector* is one check in one round, seen as a detection event (did the
check change since the previous round?). A *detector error model* (DEM) lists
every independent fault in the circuit as

    (detectors it flips, whether it flips the label, probability).

Matching needs exactly this list: each fault that flips two detectors is an
edge between them, each fault that flips one is an edge to the boundary, and a
fault with probability p gets the weight log((1 - p) / p), so rare faults are
expensive.

There are two ways to get one here:

  * `true_dem` reads it off the simulator: insert each possible fault into the
    circuit by hand, run it without noise, and see what changes. This uses the
    exact noise model, which nobody has for a real chip.
  * `estimate_dem` uses only recorded syndromes, like a learned decoder: how
    much more often two detectors fire together than chance would allow gives
    the probability of the fault they share.

and two decoders that use one:

  * `WeightedMatchingDecoder`: minimum-weight perfect matching (PyMatching).
  * `LikelihoodDecoder`: adds up the probability of *every* combination of
    faults that explains the syndrome, not just the likeliest one. This is the
    best possible decoder for a given DEM, but its table doubles in size with
    every detector, so it only works for short histories (20 detectors here).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .circuit import Circuit
from .decoders import detection_events, optimal_flip
from .noise import NoiseModel
from .repetition import RepetitionCode
from .statevector import StatevectorSimulator


@dataclass(frozen=True)
class Fault:
    """One independent error mechanism.

    detectors  sorted detector indices it flips (round * n_checks + check)
    flip       1 if it changes the right answer (the `optimal_flip` label)
    p          its probability per shot
    """
    detectors: Tuple[int, ...]
    flip: int
    p: float


def _xor_probability(p: float, q: float) -> float:
    """Probability that exactly one of two independent events happens. Two
    faults with the same effect cancel if both happen."""
    return p * (1 - q) + q * (1 - p)


def merge_faults(faults: List[Fault]) -> List[Fault]:
    """Combine faults that flip the same detectors and the same label."""
    merged: Dict[Tuple[Tuple[int, ...], int], float] = {}
    for f in faults:
        key = (f.detectors, f.flip)
        merged[key] = _xor_probability(merged.get(key, 0.0), f.p)
    return [Fault(d, flip, p) for (d, flip), p in sorted(merged.items()) if p > 0]


# ------------------------------------------------------- the true error model
def _fault_locations(code: RepetitionCode, circuit: Circuit, noise: NoiseModel):
    """Every place noise can flip a bit: yields (op index, qubits, probability).
    The fault happens right after that op. Z errors are left out: every state
    in this circuit is a plain bit string, which Z does not change."""
    for k, op in enumerate(circuit.ops):
        if op.kind == "gate":
            for q in op.qubits:                      # X, Y, Z equally likely; X and Y flip
                yield k, (q,), noise.p_gate * 2 / 3
        elif op.kind == "idle":
            for q in op.qubits:
                yield k, (q,), noise.idle_rate(q)
            for a, b in noise.pairs:
                if a in op.qubits and b in op.qubits:
                    yield k, (a, b), noise.p_pair


def _with_flips(circuit: Circuit, k: int, qubits) -> Circuit:
    """The same circuit with an X on each of `qubits` right after op k."""
    out = Circuit(circuit.n_qubits, list(circuit.ops[: k + 1]))
    for q in qubits:
        out.x(q)
    out.ops.extend(circuit.ops[k + 1:])
    return out


def _effect(code: RepetitionCode, bits: np.ndarray, logical: int) -> Tuple[Tuple[int, ...], int]:
    """(detectors that fired, label) for one shot's measurement results."""
    data, history = code.split(bits)
    events = detection_events(history, code.rounds, code.n_checks)[0]
    label = optimal_flip(data, np.array([logical], dtype=np.int8), code.last_round(history))[0]
    return tuple(np.flatnonzero(events).tolist()), int(label)


def raw_faults(code: RepetitionCode, noise: NoiseModel, logical: int = 0) -> List[Fault]:
    """Every single fault in the circuit, one entry per location, found by
    running the noiseless circuit once per fault."""
    sim = StatevectorSimulator()
    circuit = code.circuit(logical)
    faults = []
    for k, qubits, p in _fault_locations(code, circuit, noise):
        if p > 0:
            bits = sim.run(_with_flips(circuit, k, qubits), shots=1, seed=0)
            faults.append(Fault(*_effect(code, bits, logical), p))
    if noise.p_meas > 0:                             # misreads: flip the recorded bit
        clean = sim.run(circuit, shots=1, seed=0)
        for m in range(clean.shape[1]):
            bits = clean.copy()
            bits[0, m] ^= 1
            faults.append(Fault(*_effect(code, bits, logical), noise.p_meas))
    return faults


def true_dem(code: RepetitionCode, noise: NoiseModel) -> List[Fault]:
    """The error model of `code.circuit()` under `noise`.

    One approximation: labels are combined by XOR, as if the label of two
    faults were the XOR of their labels. That is exact except when two or more
    *final-round* readings are wrong in the same shot, because the label is a
    majority vote over the data qubits after correction.

    The model is for a stored 0. Storing a 1 takes one extra X gate, whose
    noise can flip every data qubit at once. No detector sees that, so it
    changes no decision, but it adds up to p_gate * 2/3 to any decoder's error.
    """
    return merge_faults([f for f in raw_faults(code, noise) if f.detectors or f.flip])


def split_ambiguous(dem: List[Fault]) -> Tuple[List[Fault], List[Fault]]:
    """Split a merged DEM into (kept, ambiguous).

    Some faults look identical (same detectors) but need opposite answers. No
    decoder can tell them apart, so matching keeps the likelier one; the other
    is returned separately, as are faults that fire no detector at all."""
    best: Dict[Tuple[int, ...], Fault] = {}
    lost = []
    for f in sorted(dem, key=lambda f: -f.p):
        if not f.detectors or f.detectors in best:
            lost.append(f)
        else:
            best[f.detectors] = f
    return sorted(best.values(), key=lambda f: f.detectors), lost


# ----------------------------------------------- estimating it from syndromes
def near_links(rounds: int, n_checks: int) -> np.ndarray:
    """Which detector pairs a single ordinary fault can fire: the same or a
    neighbouring check, in the same or the next round. (Which of the two
    diagonals really happens depends on the order of the gates; both are
    allowed.) True/False matrix."""
    layer, check = np.divmod(np.arange(rounds * n_checks), n_checks)
    return ((abs(layer[:, None] - layer) <= 1) & (abs(check[:, None] - check) <= 1)
            & ~np.eye(len(layer), dtype=bool))


def edge_probabilities(events: np.ndarray, allowed: Optional[np.ndarray] = None
                       ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate every edge's probability from detection events alone.

    Write each detector as a sign s = (-1)^x. If detectors i and j share a
    fault of probability p, and everything else touching them is independent,
        E[s_i] = A (1 - 2p),   E[s_j] = B (1 - 2p),   E[s_i s_j] = A B
    (the shared fault flips both signs, so it cancels in the product). Hence
        (1 - 2p)^2 = E[s_i] E[s_j] / E[s_i s_j].
    What is left of E[s_i] after dividing out all of i's pair edges is its
    boundary edge.

    Returns (pair, pair_se, boundary): a symmetric matrix of pair
    probabilities, the standard error each would have if the true value were
    zero, and one boundary probability per detector.

    `allowed` (a True/False matrix) limits which pairs count as edges when the
    boundary is worked out. On a real chip this matters: noise that fires many
    detectors in a row makes *every* pair of them look like an edge, and
    together those explain more events than there are, which shows up as a
    negative boundary probability.
    """
    events = np.asarray(events)
    n_shots, n_det = events.shape
    counts = np.zeros((n_det, n_det))                # shots where i and j both fired
    for start in range(0, n_shots, 50_000):          # in pieces, to save memory
        x = events[start:start + 50_000].astype(np.float64)
        counts += x.T @ x
    rate, both = np.diag(counts) / n_shots, counts / n_shots
    s = np.clip(1 - 2 * rate, 1e-6, None)
    ss = np.clip(1 - 2 * (rate[:, None] + rate[None, :] - 2 * both), 1e-6, None)
    pair = (1 - np.sqrt(s[:, None] * s[None, :] / ss)) / 2
    np.fill_diagonal(pair, 0.0)
    variance = rate * (1 - rate)
    pair_se = np.sqrt(variance[:, None] * variance[None, :] / n_shots) / ss
    np.fill_diagonal(pair_se, np.inf)
    used = np.where(pair > 3 * pair_se, pair, 0.0)
    if allowed is not None:
        used = np.where(allowed, used, 0.0)
    boundary = (1 - s / np.prod(1 - 2 * used, axis=1)) / 2
    return pair, pair_se, boundary


def _layout_edges(rounds: int, n_checks: int):
    """The edges any repetition code has, whatever its noise: neighbouring
    checks (a data qubit between them), the same check one round later (a
    misread), and the two ends of the chain (the outer data qubits)."""
    for r in range(rounds):
        for i in range(n_checks):
            u = r * n_checks + i
            if i + 1 < n_checks:
                yield u, u + 1
            if r + 1 < rounds:
                yield u, u + n_checks
        yield (r * n_checks,)
        yield (r * n_checks + n_checks - 1,)


def estimate_dem(history: np.ndarray, rounds: int, n_checks: int,
                 z: float = 3.0, near_only: bool = False,
                 outer_from_inner: bool = False) -> List[Fault]:
    """Estimate a matching-ready DEM from raw syndrome histories only: no
    labels, no knowledge of the noise.

    A pair (or boundary) edge is kept if its estimate is more than `z`
    standard errors above zero. The basic layout edges are always kept, with
    probability at least 1/(shots + 2), so that every syndrome can be decoded
    even when there is little data. With `near_only`, pairs that no ordinary
    fault can fire (see `near_links`) are never edges.

    The two outer data qubits touch one check each, so their edges are
    estimated from whatever the other edges leave unexplained. Noise with a
    memory makes the other edges look too strong and leaves too little, often
    less than nothing. With `outer_from_inner`, each outer qubit gets the
    average rate of the inner data qubits in the same round instead.

    The syndrome cannot say whether a fault flips the label, so that comes
    from the code's geometry: errors between two checks never involve qubit 0
    (label 0), and an error chain ending at one check runs to the nearer end
    of the code (label 1 if that is qubit 0's end).
    """
    events = detection_events(history, rounds, n_checks)
    n_shots, n_det = events.shape
    allowed = near_links(rounds, n_checks) if near_only else ~np.eye(n_det, dtype=bool)
    pair, pair_se, boundary = edge_probabilities(events, allowed)
    rate = events.mean(axis=0)
    boundary_se = np.sqrt(np.maximum(rate * (1 - rate), 1 / n_shots) / n_shots)
    floor = 1 / (n_shots + 2)

    p = {}
    for i in range(n_det):
        for j in range(i + 1, n_det):
            if allowed[i, j] and pair[i, j] > z * pair_se[i, j]:
                p[i, j] = pair[i, j]
        if boundary[i] > z * boundary_se[i]:
            p[(i,)] = boundary[i]
    for edge in _layout_edges(rounds, n_checks):
        if edge not in p:
            estimate = boundary[edge[0]] if len(edge) == 1 else pair[edge]
            p[edge] = max(estimate, floor)
    if outer_from_inner:
        if n_checks < 2:
            raise ValueError("there are no inner data qubits to average over")
        for r in range(rounds):
            first = r * n_checks
            last = first + n_checks - 1
            inner = np.mean([pair[u, u + 1] for u in range(first, last)])
            p[(first,)] = p[(last,)] = max(inner, floor)

    half = (n_checks + 1) // 2                       # checks 0..half-1 are nearer qubit 0
    return [Fault(e, int(len(e) == 1 and e[0] % n_checks < half), float(min(q, 0.499)))
            for e, q in sorted(p.items())]


def learn_flips(dem: List[Fault], history: np.ndarray, labels: np.ndarray, rounds: int,
                n_checks: int, min_shots: int = 10) -> List[Fault]:
    """Replace each edge's geometric label with one read off labelled shots.

    Geometry gets some faults wrong: an encoding fault on qubit 0 fires two
    checks but leaves a logical error, which no local picture suggests. So look
    at the training shots where exactly this edge's detectors fired and nothing
    else, and take the majority label. Edges with fewer than `min_shots` such
    shots keep the geometric label."""
    events = detection_events(history, rounds, n_checks)
    votes: Dict[Tuple[int, ...], List[int]] = {}      # detectors -> [shots, shots with label 1]
    few_fired = np.flatnonzero(np.isin(events.sum(axis=1), (1, 2)))
    for k in few_fired:
        count = votes.setdefault(tuple(np.flatnonzero(events[k]).tolist()), [0, 0])
        count[0] += 1
        count[1] += int(labels[k])
    out = []
    for f in dem:
        n, m = votes.get(f.detectors, (0, 0))
        out.append(Fault(f.detectors, int(2 * m > n), f.p) if n >= min_shots else f)
    return out


def tile_dem(dem: List[Fault], rounds: int, new_rounds: int, n_checks: int) -> List[Fault]:
    """Stretch (or shrink) a matching-ready DEM to another number of rounds.

    The noise is the same in every round, so the first round (which also has
    the encoding errors) and the last round (whose misreads are never checked
    again) are copied, and every round in between gets the average of the
    middle rounds. Edges between rounds are averaged over all of them, by how
    many rounds they span."""
    if rounds < 3 or new_rounds < 2:
        raise ValueError("need at least 3 rounds to tile from and 2 to tile to")
    groups: Dict[tuple, List[float]] = {}
    votes: Dict[tuple, float] = {}                    # > 0: this kind of edge flips the label
    for f in dem:
        r = [d // n_checks for d in f.detectors]
        checks = tuple(d % n_checks for d in f.detectors)
        span = r[-1] - r[0]
        where = "any" if span else ("first" if r[0] == 0 else
                                    "last" if r[0] == rounds - 1 else "middle")
        groups.setdefault((where, span, checks), []).append(f.p)
        votes[where, span, checks] = (votes.get((where, span, checks), 0.0)
                                      + (f.p if f.flip else -f.p))
    out = []
    for (where, span, checks), ps in groups.items():
        n_places = {"any": rounds - span, "first": 1, "last": 1, "middle": rounds - 2}[where]
        p = sum(ps) / n_places                        # an edge missing from a round counts as 0
        starts = {"any": range(new_rounds - span), "first": [0], "last": [new_rounds - 1],
                  "middle": range(1, new_rounds - 1)}[where]
        for r in starts:
            dets = (r * n_checks + checks[0],)
            if len(checks) == 2:
                dets += ((r + span) * n_checks + checks[1],)
            out.append(Fault(dets, int(votes[where, span, checks] > 0), p))
    return sorted(out, key=lambda f: f.detectors)


def sample_dem(dem: List[Fault], shots: int, n_detectors: int,
               seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Make up shots from an error model: every fault happens on its own with
    its own probability. Returns (detection events, labels).

    This is what the chip would produce if the model were the whole story, so
    comparing it with real shots shows what the model misses."""
    rng = np.random.default_rng(seed)
    events = np.zeros((shots, n_detectors), dtype=np.uint8)
    labels = np.zeros(shots, dtype=np.int8)
    for f in dem:
        # How many shots have this fault, then which ones: far fewer random
        # numbers than one per shot when p is small.
        hit = rng.choice(shots, size=rng.binomial(shots, f.p), replace=False, shuffle=False)
        for d in f.detectors:
            events[hit, d] ^= 1
        labels[hit] ^= f.flip
    return events, labels


# ---------------------------------------------------------------- the decoders
class WeightedMatchingDecoder:
    """Minimum-weight perfect matching on the graph described by a DEM.

    Give it a `dem`, or leave it out and call `fit`, which estimates one from
    the training syndromes. The labels are ignored unless `use_labels` is set;
    then they decide which edges flip the answer (see `learn_flips`).
    """
    name = "Weighted matching"

    def __init__(self, rounds: int, n_checks: int, dem: Optional[List[Fault]] = None,
                 use_labels: bool = False):
        self.rounds, self.n_checks, self.use_labels = rounds, n_checks, use_labels
        self.dem = dem
        self.matching = None if dem is None else self._build(dem)

    def _build(self, dem: List[Fault]):
        import pymatching                             # optional dependency
        kept, _ = split_ambiguous(dem)
        graph = pymatching.Matching()
        for f in kept:
            if len(f.detectors) > 2:
                raise ValueError(f"{f} flips more than two detectors: not a graph edge")
            args = dict(weight=float(np.log((1 - f.p) / f.p)),
                        fault_ids={0} if f.flip else set())
            if len(f.detectors) == 2:
                graph.add_edge(*f.detectors, **args)
            else:
                graph.add_boundary_edge(f.detectors[0], **args)
        graph.ensure_num_fault_ids(1)
        return graph

    def fit(self, syndrome, labels=None):
        self.dem = estimate_dem(syndrome, self.rounds, self.n_checks)
        if self.use_labels:
            self.dem = learn_flips(self.dem, syndrome, labels, self.rounds, self.n_checks)
        self.matching = self._build(self.dem)
        return self

    def predict_flip(self, syndrome):
        events = detection_events(np.asarray(syndrome, dtype=np.uint8), self.rounds, self.n_checks)
        return self.matching.decode_batch(events)[:, 0].astype(np.int8)


class LikelihoodDecoder:
    """The best possible decoder for a given DEM, by brute force.

    Builds the exact probability of every (detector pattern, label) pair: start
    with "nothing happened", then for each fault mix the table with a copy of
    itself shifted by that fault's effect. Decoding looks up which label is
    more likely for the pattern seen.
    """
    name = "Maximum likelihood"
    max_detectors = 22

    def __init__(self, rounds: int, n_checks: int, dem: List[Fault]):
        n_det = rounds * n_checks
        if n_det > self.max_detectors:
            raise ValueError(f"{n_det} detectors would need a table of 2^{n_det + 1} entries")
        self.rounds, self.n_checks, self.dem = rounds, n_checks, dem
        # Index = detector bits (detector k is bit k) + label in the top bit.
        index = np.arange(2 ** (n_det + 1))
        table = np.zeros(len(index))
        table[0] = 1.0
        for f in dem:
            effect = sum(1 << d for d in f.detectors) | (f.flip << n_det)
            table = (1 - f.p) * table + f.p * table[index ^ effect]
        self.table = table.reshape(2, -1)             # rows: label 0, label 1

    def expected_error(self) -> float:
        """Logical error rate of this decoder if the DEM is exactly right."""
        return float(self.table.min(axis=0).sum())

    def fit(self, syndrome, labels=None):
        return self

    def predict_flip(self, syndrome):
        events = detection_events(np.asarray(syndrome), self.rounds, self.n_checks)
        keys = events.astype(np.int64) @ (1 << np.arange(events.shape[1]))
        return (self.table[1, keys] > self.table[0, keys]).astype(np.int8)
