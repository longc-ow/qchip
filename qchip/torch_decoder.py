"""A space-time neural decoder in PyTorch: convolution across checks, GRU across rounds.

The scikit-learn MLP sees the syndrome history as one flat vector, so it has
to learn "an error at check 1 in round 2" separately from "an error at check 3
in round 4", and it only accepts the history length it was trained on. This
model builds the structure of the problem in:

  * each round is a short 1D signal over the checks, with two channels: the
    raw syndrome and the detection events (see `qchip.decoders`; the ML study
    found the models need the raw final state *and* benefit from local events);
  * the same small convolution filters are applied at every position and in
    every round (an error looks the same wherever and whenever it happens);
  * a GRU (a recurrent layer) reads the rounds in order and keeps a small
    memory, so the model accepts any number of rounds;
  * a linear head turns the memory after the last round into one logit:
    the score for "flip = 1".

`TorchDecoder` wraps the model in the same `fit` / `predict_flip` interface as
the other decoders. PyTorch is an optional dependency (requirements-ml.txt).
"""

from typing import Optional, Sequence

import numpy as np
import torch
from torch import nn

from .decoders import detection_events


def to_grid(history: np.ndarray, n_checks: int) -> np.ndarray:
    """Syndrome history (shots, rounds * n_checks) -> (shots, rounds, 2, n_checks).

    Channel 0 is the raw syndrome, channel 1 the detection events. The number
    of rounds is read off the width, so histories of any length work.
    """
    history = np.asarray(history)
    if history.shape[1] % n_checks:
        raise ValueError(f"history width {history.shape[1]} is not a multiple of {n_checks}")
    rounds = history.shape[1] // n_checks
    raw = history.reshape(-1, rounds, n_checks)
    events = detection_events(history, rounds, n_checks).reshape(-1, rounds, n_checks)
    return np.stack([raw, events], axis=2).astype(np.float32)


class SpaceTimeNet(nn.Module):
    """Conv1d over checks (shared by every round), then a GRU over rounds."""

    def __init__(self, n_checks: int = 4, channels: int = 16, hidden: int = 32):
        super().__init__()
        # kernel_size=3: each output sees a check and its two neighbours, the
        # area one data error affects. padding=1 pads with zeros past the end
        # checks, which also lets the filters tell the ends from the middle.
        self.conv = nn.Sequential(
            nn.Conv1d(2, channels, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.gru = nn.GRU(channels * n_checks, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, T, 2, n_checks) -> logits of shape (N,)."""
        n, t = x.shape[:2]
        f = self.conv(x.reshape(n * t, 2, -1))     # every round through the same filters
        f = f.reshape(n, t, -1)                     # (N, T, channels * n_checks)
        _, h = self.gru(f)                          # h: (1, N, hidden), memory after the last round
        return self.head(h[-1]).squeeze(-1)


class TorchDecoder:
    """Trains a `SpaceTimeNet` with early stopping; same interface as the
    other decoders.

    Training: binary cross-entropy on the logits (`BCEWithLogitsLoss`, more
    stable than a sigmoid followed by the loss), Adam, shuffled minibatches.
    Like the scikit-learn MLP, it holds out `val_fraction` of the training
    shots and stops once the loss on them has not improved for `patience`
    epochs, then restores the best weights. The experiment's own validation
    and test sets are never seen here.
    """
    name = "Space-time CNN+GRU"

    def __init__(self, n_checks: int, channels: int = 16, hidden: int = 32,
                 lr: float = 1e-3, batch_size: int = 256, max_epochs: int = 300,
                 patience: int = 10, val_fraction: float = 0.1,
                 seed: Optional[int] = 0):
        self.n_checks = n_checks
        self.channels, self.hidden = channels, hidden
        self.lr, self.batch_size = lr, batch_size
        self.max_epochs, self.patience, self.val_fraction = max_epochs, patience, val_fraction
        self.seed = seed
        self.model: Optional[SpaceTimeNet] = None
        self.history: Sequence[dict] = []          # per-epoch losses, for inspection

    def n_parameters(self) -> int:
        net = self.model or SpaceTimeNet(self.n_checks, self.channels, self.hidden)
        return sum(p.numel() for p in net.parameters())

    def fit(self, syndrome, labels):
        return self.fit_mixed([(syndrome, labels)])

    def fit_mixed(self, parts):
        """Train one model on several sets of shots, given as (syndrome,
        labels) pairs, which may have different numbers of rounds. Shots in a
        minibatch must have the same length, so each batch comes from one set,
        and the batches are visited in random order."""
        rng = np.random.default_rng(self.seed)
        if self.seed is not None:
            torch.manual_seed(self.seed)
        train, held_out = [], []
        for syndrome, labels in parts:
            x = torch.from_numpy(to_grid(syndrome, self.n_checks))
            y = torch.as_tensor(np.asarray(labels), dtype=torch.float32)
            # Hold out part of the training shots for early stopping.
            order = rng.permutation(len(x))
            n_val = max(1, int(round(self.val_fraction * len(x))))
            val_idx, tr_idx = order[:n_val], order[n_val:]
            train.append((x[tr_idx], y[tr_idx]))
            held_out.append((x[val_idx], y[val_idx]))
        n_train = sum(len(y) for _, y in train)
        n_held_out = sum(len(y) for _, y in held_out)

        self.model = SpaceTimeNet(self.n_checks, self.channels, self.hidden)
        optimiser = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.BCEWithLogitsLoss()

        best_loss, best_state, since_best = float("inf"), None, 0
        self.history = []
        for epoch in range(self.max_epochs):
            self.model.train()
            batches = []                                # (which set, which shots)
            for i, (_, y) in enumerate(train):
                perm = torch.from_numpy(rng.permutation(len(y)))
                batches += [(i, b) for b in perm.split(self.batch_size)]
            if len(train) > 1:
                batches = [batches[k] for k in rng.permutation(len(batches))]
            total = 0.0
            for i, batch in batches:
                x, y = train[i]
                optimiser.zero_grad()                   # clear gradients from the last step
                loss = loss_fn(self.model(x[batch]), y[batch])
                loss.backward()                         # gradients of the loss w.r.t. every weight
                optimiser.step()                        # move the weights a small step downhill
                total += loss.item() * len(batch)

            self.model.eval()
            with torch.no_grad():
                val_loss = sum(loss_fn(self.model(x), y).item() * len(y)
                               for xs, ys in held_out           # in pieces, to save memory
                               for x, y in zip(xs.split(16384), ys.split(16384))) / n_held_out
            self.history.append({"epoch": epoch, "train_loss": total / n_train,
                                 "val_loss": val_loss})
            if val_loss < best_loss - 1e-5:
                best_loss, since_best = val_loss, 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                since_best += 1
                if since_best >= self.patience:
                    break
        self.model.load_state_dict(best_state)
        self.epochs_trained = len(self.history)
        return self

    def logits(self, syndrome) -> np.ndarray:
        x = torch.from_numpy(to_grid(syndrome, self.n_checks))
        self.model.eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(x), 8192):
                out.append(self.model(x[start:start + 8192]))
        return torch.cat(out).numpy()

    def predict_flip(self, syndrome):
        return (self.logits(syndrome) > 0).astype(np.int8)
