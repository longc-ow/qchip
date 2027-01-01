"""The best possible decoder for a given error model, for any number of rounds.

Matching picks the single likeliest set of faults that explains a syndrome.
This adds up the probability of *every* set, for each of the two labels, and
answers with the likelier label. `dem.LikelihoodDecoder` does the same with one
table over all detectors, which doubles in size with every detector.

The table is not needed when a fault only reaches from one layer into the next.
Then all that matters about the layers already read is

    which detectors of the next layer have been flipped so far (4 checks: 16
    possibilities) and the label so far (2 possibilities),

so 32 numbers per shot are enough, updated once per layer. This is the same
trick as the forward pass of a hidden Markov model.

Every step is a sum of products of the fault probabilities, so PyTorch can
differentiate it, and `learn_rates` can improve the probabilities themselves:

  * from detection events only, by making the recorded ones as likely as possible;
  * or from the labels as well, by making the right label as likely as possible.

Needs PyTorch (requirements-ml.txt).
"""

from typing import List, Optional

import numpy as np
import torch

from .decoders import detection_events
from .dem import Fault

TINY = 1e-30


class Sweep:
    """Everything about a DEM except its probabilities: which faults start in
    which layer, and what they flip."""

    def __init__(self, dem: List[Fault], layers: int, n_checks: int, device="cpu"):
        self.layers, self.n_checks, self.device = layers, n_checks, device
        self.size = 2 ** n_checks
        slots = [[] for _ in range(layers)]           # faults by the first layer they touch
        for k, f in enumerate(dem):
            first = min(f.detectors) // n_checks
            effect = f.flip << (2 * n_checks)
            for d in f.detectors:
                if d // n_checks - first > 1:
                    raise ValueError(f"{f} reaches further than the next layer")
                effect |= 1 << (d - first * n_checks)
            slots[first].append((k, effect))
        self.depth = max(len(s) for s in slots)
        fault = np.full((layers, self.depth), len(dem))             # len(dem): "no fault here"
        effect = np.zeros((layers, self.depth), dtype=np.int64)
        for r, here in enumerate(slots):
            for j, (k, e) in enumerate(here):
                fault[r, j], effect[r, j] = k, e
        self.fault = torch.as_tensor(fault, dtype=torch.long, device=device)
        index = np.arange(2 * self.size ** 2)
        self.shifted = torch.as_tensor(effect[:, :, None] ^ index, device=device)
        # step[e, (c, l), (c', l')]: what the layer's own faults must flip, if
        # the events are e, earlier faults flipped c and l, and c' and l' come out.
        e, c, l, c2, l2 = np.ogrid[:self.size, :self.size, :2, :self.size, :2]
        step = (e ^ c) | (c2 << n_checks) | ((l ^ l2) << (2 * n_checks))
        self.step = torch.as_tensor(step.reshape(self.size, 2 * self.size, 2 * self.size),
                                    device=device)

    def layer_tables(self, p: torch.Tensor) -> torch.Tensor:
        """(layers, effects): how likely the faults starting in a layer are to
        have each combined effect."""
        p = torch.cat([p, p.new_zeros(1)])[self.fault]
        table = p.new_zeros(self.layers, 2 * self.size ** 2)
        table[:, 0] = 1
        for j in range(self.depth):
            q = p[:, j, None]
            table = (1 - q) * table + q * table.gather(1, self.shifted[:, j])
        return table

    def log_joint(self, p: torch.Tensor, patterns: torch.Tensor) -> torch.Tensor:
        """(shots, 2): log P(these events and label 0), and the same for label 1.
        `patterns`: (shots, layers), each layer's events as one number."""
        steps = self.layer_tables(p.double())[:, self.step].float()
        state = torch.zeros(len(patterns), 1, 2 * self.size, device=steps.device)
        state[:, 0, 0] = 1
        total = 0
        for r in range(self.layers):
            state = state @ steps[r][patterns[:, r]]
            scale = state.sum(dim=2, keepdim=True).clamp_min(TINY)   # keeps the numbers near 1
            state, total = state / scale, total + scale[:, 0].log()
        return state[:, 0, :2].clamp_min(TINY).log() + total

    def patterns(self, events) -> torch.Tensor:
        """Detection events (shots, layers * checks) -> one number per layer."""
        events = np.asarray(events, dtype=np.int64).reshape(-1, self.layers, self.n_checks)
        return torch.as_tensor(events @ (1 << np.arange(self.n_checks)), device=self.device)


def probabilities(dem: List[Fault], device="cpu") -> torch.Tensor:
    return torch.tensor([f.p for f in dem], dtype=torch.float64, device=device)


def score(sweep: Sweep, p, patterns, batch: int = 5000) -> torch.Tensor:
    with torch.no_grad():
        return torch.cat([sweep.log_joint(p, part) for part in patterns.split(batch)])


def loss_of(log_joint, labels: Optional[torch.Tensor]):
    """Without labels: how unlikely the events are. With: how unlikely the
    right label is, given the events."""
    if labels is None:
        return -torch.logsumexp(log_joint, dim=1).mean()
    return torch.nn.functional.cross_entropy(log_joint, labels)


def learn_rates(dem: List[Fault], layers: int, n_checks: int, events, labels=None,
                rate: float = 0.03, passes: int = 10, batch: int = 1000, seed: int = 0,
                device="cpu"):
    """Improve a DEM's probabilities by gradient descent. Uses the labels only
    if they are given. A random tenth of the shots is held out, and the pass
    with the lowest loss on it is kept; pass 0 is the DEM unchanged. The
    learning rate falls to zero. Returns (new DEM, held-out loss per pass)."""
    sweep = Sweep(dem, layers, n_checks, device)
    x = sweep.patterns(events)
    y = None if labels is None else torch.as_tensor(np.asarray(labels), device=device).long()
    order = torch.from_numpy(np.random.default_rng(seed).permutation(len(x))).to(device)
    n_held = max(1, len(x) // 10)
    held, used = order[:n_held], order[n_held:]
    logit = torch.logit(probabilities(dem, device)).requires_grad_()
    optimiser = torch.optim.Adam([logit], lr=rate)
    steps = passes * -(-len(used) // batch)
    falling = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    torch.manual_seed(seed)
    history, best = [], None
    for k in range(passes + 1):
        if k:
            for part in used[torch.randperm(len(used)).to(device)].split(batch):
                optimiser.zero_grad()
                out = sweep.log_joint(torch.sigmoid(logit), x[part])
                loss_of(out, None if y is None else y[part]).backward()
                optimiser.step()
                falling.step()
        p = torch.sigmoid(logit.detach())
        history.append(float(loss_of(score(sweep, p, x[held]), None if y is None else y[held])))
        if history[-1] == min(history):
            best = p.cpu().numpy()
    return [Fault(f.detectors, f.flip, float(q)) for f, q in zip(dem, best)], history


class SweepLikelihoodDecoder:
    """Maximum likelihood for a given DEM, one layer at a time."""
    name = "Maximum likelihood"

    def __init__(self, rounds: int, n_checks: int, dem: List[Fault], device="cpu"):
        self.rounds, self.n_checks, self.dem = rounds, n_checks, dem
        self.sweep, self.p = Sweep(dem, rounds, n_checks, device), probabilities(dem, device)

    def fit(self, syndrome, labels=None):
        return self

    def predict_flip(self, syndrome):
        events = detection_events(np.asarray(syndrome, dtype=np.uint8), self.rounds, self.n_checks)
        out = score(self.sweep, self.p, self.sweep.patterns(events))
        return (out[:, 1] > out[:, 0]).cpu().numpy().astype(np.int8)
