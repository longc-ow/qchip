"""Decoders for the repetition code.

For a syndrome s (s_i = e_i XOR e_{i+1} for error pattern e), exactly two
error patterns are consistent with it: a canonical one c (with c_0 = 0) and
its complement c XOR 11...1. Decoding is therefore a binary choice:

    flip = 0  ->  correct with c
    flip = 1  ->  correct with the complement

Every decoder here just predicts `flip` from the syndrome. The decoders share
one interface (`fit`, `predict_flip`), so a matching decoder or a bigger code
can be dropped in later.
"""

import warnings
from typing import Optional

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier


def canonical_correction(syndrome: np.ndarray) -> np.ndarray:
    """The error pattern with c_0 = 0 that reproduces the syndrome."""
    s = np.asarray(syndrome, dtype=np.int8)
    c = np.zeros((s.shape[0], s.shape[1] + 1), dtype=np.int8)
    c[:, 1:] = np.cumsum(s, axis=1) % 2
    return c


def optimal_flip(data_bits: np.ndarray, logical: np.ndarray, syndrome: np.ndarray) -> np.ndarray:
    """Training label: which of the two corrections actually fixes this shot."""
    d = data_bits.shape[1]
    error = data_bits ^ logical[:, None].astype(np.int8)
    residual = error ^ canonical_correction(syndrome)
    return (residual.sum(axis=1) > d // 2).astype(np.int8)


def logical_failures(data_bits, logical, syndrome, flip) -> np.ndarray:
    """True where the corrected data decodes to the wrong logical value."""
    correction = canonical_correction(syndrome) ^ np.asarray(flip, dtype=np.int8)[:, None]
    corrected = data_bits ^ correction
    decoded = (corrected.sum(axis=1) > data_bits.shape[1] // 2).astype(np.int8)
    return decoded != logical


def physical_error_rate(data_bits, logical) -> float:
    """Baseline: how often a single unprotected data qubit ends up wrong.
    The code is only worth using if its logical error rate beats this."""
    return float((data_bits != logical[:, None]).mean())


def detection_events(history: np.ndarray, rounds: int, n_checks: int) -> np.ndarray:
    """Turn a syndrome history into detection events.

    `history` has shape (shots, rounds * n_checks), ordered round by round.
    Round 0 is kept as measured; every later round is XORed with the round
    before it, so a bit is 1 only where a check *changed*. One data error then
    shows up as two events in a single round (instead of a streak lasting until
    the end), and one misread ancilla as two events in the same check in
    consecutive rounds.

    This is a one-to-one change of representation: a running XOR over rounds
    (`np.bitwise_xor.accumulate(..., axis=1)`) gives the history back.
    """
    h = np.asarray(history).reshape(-1, rounds, n_checks)
    events = h.copy()
    events[:, 1:] ^= h[:, :-1]
    return events.reshape(len(h), rounds * n_checks)


INPUT_FORMS = ("raw", "events", "both")


def syndrome_features(history: np.ndarray, rounds: int, n_checks: int,
                      form: str = "raw") -> np.ndarray:
    """The decoder input in one of three forms:

    raw     the syndrome history as measured
    events  detection events only (see `detection_events`)
    both    the two side by side (twice as many input bits)

    All three carry the same information. They differ in how easy it is for a
    model to learn from them: with `events` the final round's syndrome, which
    the label depends on, is only available as an XOR over all rounds.
    """
    history = np.asarray(history)
    if form == "raw":
        return history
    events = detection_events(history, rounds, n_checks)
    if form == "events":
        return events
    if form == "both":
        return np.concatenate([history, events], axis=1)
    raise ValueError(f"unknown input form {form!r}; expected one of {INPUT_FORMS}")


class FeatureDecoder:
    """Wrap a decoder so it sees a different form of the syndrome history.

    `fit` and `predict_flip` still take the raw history (that is what the
    experiments pass around and score against); the wrapper converts it with
    `syndrome_features` before handing it to the inner decoder.
    """

    def __init__(self, inner, rounds: int, n_checks: int, form: str = "raw"):
        if form not in INPUT_FORMS:
            raise ValueError(f"unknown input form {form!r}; expected one of {INPUT_FORMS}")
        self.inner, self.rounds, self.n_checks, self.form = inner, rounds, n_checks, form
        self.name = inner.name if form == "raw" else f"{inner.name} [{form}]"

    def _features(self, syndrome):
        return syndrome_features(syndrome, self.rounds, self.n_checks, self.form)

    def fit(self, syndrome, labels):
        self.inner.fit(self._features(syndrome), labels)
        return self

    def predict_flip(self, syndrome):
        return self.inner.predict_flip(self._features(syndrome))


class MinWeightDecoder:
    """Textbook decoder: assume the fewest possible errors happened.
    For the repetition code this is equivalent to minimum-weight perfect
    matching under independent, identical noise.

    With several syndrome rounds, pass `n_checks=d-1`: it then looks only at
    the final round (the last d-1 columns) and ignores the history."""
    name = "Minimum-weight"

    def __init__(self, n_checks: Optional[int] = None):
        self.n_checks = n_checks

    def fit(self, syndrome, labels):
        return self

    def predict_flip(self, syndrome):
        if self.n_checks is not None:
            syndrome = syndrome[:, -self.n_checks:]
        c = canonical_correction(syndrome)
        return (c.sum(axis=1) > c.shape[1] // 2).astype(np.int8)


class LookupDecoder:
    """Data-driven lookup table: for each syndrome seen in training, pick the
    correction that worked most often. With few ancillas this is the
    maximum-likelihood decoder for the noise it was trained on, so it is the
    ceiling any learned decoder can reach. It does not scale: the table has
    2**(d-1) entries."""
    name = "Learned lookup table"

    def __init__(self, n_checks: Optional[int] = None):
        self.table = {}
        self.fallback = MinWeightDecoder(n_checks)   # for syndromes never seen in training

    def fit(self, syndrome, labels):
        keys = _keys(syndrome)
        # Group shots by syndrome; for each group, count shots and label-1 shots.
        unique, group = np.unique(keys, return_inverse=True)
        n_shots = np.bincount(group)
        n_flip = np.bincount(group, weights=labels)
        # Majority vote per syndrome (ties go to 0, like round() did before).
        majority = (2 * n_flip > n_shots).astype(int)
        self.table = dict(zip(unique.tolist(), majority.tolist()))
        return self

    def coverage(self, syndrome) -> float:
        """Fraction of these shots whose syndrome was seen during training.
        When this is low, the table is mostly falling back to minimum-weight."""
        return float(np.mean([int(k) in self.table for k in _keys(syndrome)]))

    def predict_flip(self, syndrome):
        keys = _keys(syndrome)
        default = self.fallback.predict_flip(syndrome)
        return np.array(
            [self.table.get(int(k), int(f)) for k, f in zip(keys, default)], dtype=np.int8
        )


class NeuralDecoder:
    """Small neural network (multi-layer perceptron) mapping syndrome -> flip.

    Training uses early stopping: 10% of the training shots are held out and
    training stops once accuracy on them stops improving. If it instead runs
    out of iterations, scikit-learn raises a ConvergenceWarning. We catch only
    that warning (other warnings still show) and record it in `self.converged`
    so the experiment can report it instead of hiding it.

    `alpha` is the L2 penalty on the weights (regularisation: larger values
    push the network towards simpler functions, which helps when training
    data is scarce). The default 1e-4 is scikit-learn's own default.
    """
    name = "Neural network"

    def __init__(self, hidden=(32, 32), seed: Optional[int] = 0, max_iter: int = 500,
                 alpha: float = 1e-4):
        self.model = MLPClassifier(
            hidden_layer_sizes=hidden, max_iter=max_iter, early_stopping=True,
            random_state=seed, alpha=alpha,
        )
        self._constant = None
        self.converged = True

    def fit(self, syndrome, labels):
        if len(np.unique(labels)) < 2:          # all one class: nothing to learn
            self._constant = int(labels[0])
            return self
        self._constant = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")      # record every warning raised by fit()
            self.model.fit(syndrome, labels)
        self.converged = True
        for w in caught:
            if issubclass(w.category, ConvergenceWarning):
                self.converged = False           # remembered, not printed
            else:                                # anything else is passed on unchanged
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        return self

    def predict_flip(self, syndrome):
        if self._constant is not None:
            return np.full(len(syndrome), self._constant, dtype=np.int8)
        return self.model.predict(syndrome).astype(np.int8)


class ClassifierDecoder:
    """Wrap any scikit-learn classifier as a decoder (syndrome -> flip).

    Used to compare model families on the same task, e.g. logistic regression
    (a linear baseline: it can only weigh each syndrome bit independently, so
    it cannot represent parity-like rules) or gradient-boosted trees.
    """

    def __init__(self, model, name: str):
        self.model = model
        self.name = name
        self._constant = None

    def fit(self, syndrome, labels):
        if len(np.unique(labels)) < 2:          # all one class: nothing to learn
            self._constant = int(labels[0])
            return self
        self._constant = None
        self.model.fit(syndrome, labels)
        return self

    def predict_flip(self, syndrome):
        if self._constant is not None:
            return np.full(len(syndrome), self._constant, dtype=np.int8)
        return self.model.predict(syndrome).astype(np.int8)


def _keys(syndrome: np.ndarray) -> np.ndarray:
    weights = 1 << np.arange(syndrome.shape[1])
    return syndrome.astype(np.int64) @ weights


class MatchingDecoder:
    """Minimum-weight perfect matching, using the PyMatching library.

    This is the standard decoder in the error-correction literature, included
    as an independent cross-check. PyMatching is an optional dependency
    (requirements-dev.txt); it is imported only when this class is used.

    How it works: each parity check is a node in a graph and each data qubit is
    an edge between the two checks it touches (the end qubits connect to a
    boundary). A flipped check is a "defect"; matching pairs up defects along
    the cheapest set of edges, and those edges are the correction.

    With several rounds the graph gets a time direction: the decoder sees
    *detection events* (where a check's value changed from the previous round),
    and a vertical "timelike" edge between rounds stands for a measurement
    error. All edges have equal weight here, so this is plain minimum-weight
    matching in space and time. With rounds=1 it gives exactly the same answers
    as MinWeightDecoder (checked in the tests).

    PyMatching assumes the final round is measured perfectly, which is not quite
    true in our simulation (ancilla readout is noisy). Like the other decoders,
    it is scored against the final round's syndrome.
    """
    name = "Matching (PyMatching)"

    def __init__(self, d: int, rounds: int = 1):
        import pymatching                                   # optional dependency
        self.d, self.rounds = d, rounds
        n_checks = d - 1
        check_matrix = np.zeros((n_checks, d), dtype=np.uint8)
        for i in range(n_checks):                           # check i watches data i, i+1
            check_matrix[i, i] = check_matrix[i, i + 1] = 1
        self.matching = pymatching.Matching.from_check_matrix(
            check_matrix, repetitions=rounds if rounds > 1 else None)

    def fit(self, syndrome, labels):
        return self                                         # nothing to learn

    def predict_flip(self, syndrome):
        n_checks = self.d - 1
        events = detection_events(np.asarray(syndrome, dtype=np.uint8),
                                  self.rounds, n_checks).reshape(-1, self.rounds, n_checks)
        flips = np.empty(len(events), dtype=np.int8)
        for i, ev in enumerate(events):
            ev = ev.T if self.rounds > 1 else ev[0]         # PyMatching wants (checks, rounds)
            correction = self.matching.decode(ev)
            # The correction reproduces the final syndrome, so it is either the
            # canonical correction (which has no flip on qubit 0) or its
            # complement. Its bit 0 tells us which.
            flips[i] = correction[0]
        return flips
