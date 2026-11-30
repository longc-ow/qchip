"""Compare decoders for a distance-d repetition code under three noise scenarios.

For each scenario and each physical error rate p:
  1. simulate noisy shots of the code (random logical 0/1),
  2. train the learned decoders on one set of shots,
  3. measure logical error rates on a separate test set.

With --rounds r the syndrome is measured r times; the learned decoders see the
whole space-time history, while minimum-weight looks only at the final round.
If PyMatching is installed (requirements-dev.txt), a matching decoder that uses
the whole history is included too.

Outputs <out>/results.csv and <out>/decoder_comparison.png, where <out> defaults
to results/d<d> (one round) or results/d<d>_rounds_<r>.

Usage:  python scripts/run_experiment.py [--shots 20000] [--d 5] [--rounds 1] [--out DIR]
        python scripts/run_experiment.py --quick     # ~10 s smoke run
"""

import argparse
import csv
import os
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qchip import StatevectorSimulator, NoiseModel                       # noqa: E402
from qchip.repetition import RepetitionCode                               # noqa: E402
from qchip.decoders import (                                              # noqa: E402
    MinWeightDecoder, LookupDecoder, NeuralDecoder, MatchingDecoder,
    optimal_flip, logical_failures, physical_error_rate,
)

try:
    import pymatching  # noqa: F401                                        # optional extra
    HAVE_PYMATCHING = True
except ImportError:
    HAVE_PYMATCHING = False


def make_decoders(code: RepetitionCode):
    """Fresh, untrained decoders for one data point."""
    decoders = [MinWeightDecoder(code.n_checks), LookupDecoder(code.n_checks), NeuralDecoder()]
    if HAVE_PYMATCHING:
        decoders.append(MatchingDecoder(code.d, code.rounds))
    return decoders


def scenarios(code: RepetitionCode):
    """Each scenario maps a physical error rate p to a NoiseModel."""
    bad = code.d // 2                     # the middle data qubit is "bad"
    return {
        "Independent noise": lambda p: NoiseModel(
            p_idle=p, p_gate=p / 10, p_meas=p / 10),
        "One bad qubit (5x error rate)": lambda p: NoiseModel(
            p_idle={q: (min(5 * p, 0.5) if q == bad else p) for q in code.data},
            p_gate=p / 10, p_meas=p / 10),
        "Correlated crosstalk": lambda p: NoiseModel(
            p_idle=p / 4, p_pair=p, pairs=code.neighbour_pairs,
            p_gate=p / 10, p_meas=p / 10),
    }


def simulate(sim, code, noise, shots, seed):
    """Simulate `shots` noisy runs of the code with a random logical value each.

    The simulator runs one circuit at a time, so we simulate all the logical-0
    shots, then all the logical-1 shots, stack them, and shuffle the rows with
    one random permutation (applied identically to data, syndrome and the
    logical labels). Every step uses a seed, so results are reproducible.
    """
    rng = np.random.default_rng(seed)
    n_ones = int(rng.binomial(shots, 0.5))      # how many shots store logical 1
    counts = {0: shots - n_ones, 1: n_ones}

    data, syn, logical = [], [], []
    for value in (0, 1):
        bits = sim.run(code.circuit(value), shots=counts[value], noise=noise,
                       seed=seed * 10 + value)
        d_, s_ = code.split(bits)
        data.append(d_)
        syn.append(s_)
        logical.append(np.full(counts[value], value, dtype=np.int8))

    shuffle = rng.permutation(shots)
    data = np.concatenate(data)[shuffle]
    syn = np.concatenate(syn)[shuffle]
    logical = np.concatenate(logical)[shuffle]
    return data, syn, logical


def batch_size(n_qubits, max_amplitudes=2 ** 22):
    """Shots per simulator batch, so one batch holds at most ~4M amplitudes
    (64 MB of complex numbers). d=5 (9 qubits) keeps the default 4096 shots;
    d=7 (13 qubits, 8192 amplitudes per shot) drops to 512."""
    return max(1, min(4096, max_amplitudes // 2 ** n_qubits))


FULL_PS = [0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16]
QUICK_PS = [0.02, 0.06, 0.13]
QUICK_SHOTS = 2000


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--shots", type=int, default=20000, help="shots for train AND for test")
    parser.add_argument("--d", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=1, help="syndrome measurement rounds")
    parser.add_argument("--out", default=None,
                        help="output folder (default: results/d<d>[_rounds_<r>], "
                             "or results_quick with --quick)")
    parser.add_argument("--quick", action="store_true",
                        help=f"smoke run: {QUICK_SHOTS} shots and p in {QUICK_PS}")
    args = parser.parse_args(argv)
    if args.quick:
        args.shots = QUICK_SHOTS
    if args.out is None:                    # never let a quick run overwrite real results
        args.out = "results_quick" if args.quick else os.path.join(
            "results", f"d{args.d}" if args.rounds == 1 else f"d{args.d}_rounds_{args.rounds}")

    os.makedirs(args.out, exist_ok=True)
    code = RepetitionCode(args.d, rounds=args.rounds)
    sim = StatevectorSimulator(max_batch=batch_size(code.n_qubits))
    ps = QUICK_PS if args.quick else FULL_PS
    rows = []
    t0 = time.time()

    for s_idx, (name, make_noise) in enumerate(scenarios(code).items()):
        for p_idx, p in enumerate(ps):
            noise = make_noise(p)
            seed = 1000 * s_idx + 10 * p_idx
            tr_data, tr_syn, tr_log = simulate(sim, code, noise, args.shots, seed + 1)
            te_data, te_syn, te_log = simulate(sim, code, noise, args.shots, seed + 2)
            # Labels and scoring use the final round's syndrome (which of its two
            # consistent corrections to apply); decoders may look at all rounds.
            labels = optimal_flip(tr_data, tr_log, code.last_round(tr_syn))

            row = {"scenario": name, "p": p,
                   "physical": physical_error_rate(te_data, te_log)}
            for dec in make_decoders(code):
                dec.fit(tr_syn, labels)
                fails = logical_failures(te_data, te_log, code.last_round(te_syn),
                                         dec.predict_flip(te_syn))
                row[dec.name] = float(fails.mean())
                if isinstance(dec, LookupDecoder):
                    # Share of test shots whose syndrome history appeared in training.
                    row["lookup_coverage"] = dec.coverage(te_syn)
                if not getattr(dec, "converged", True):
                    print(f"  note: {dec.name} hit max_iter without converging "
                          f"({name}, p={p})")
            rows.append(row)
            rates = "  ".join(f"{k.split()[0].lower()}={v:.4f}" for k, v in row.items()
                              if k not in ("scenario", "p", "lookup_coverage"))
            print(f"[{time.time() - t0:6.1f}s] {name:32s} p={p:.2f}  {rates}  "
                  f"coverage={row['lookup_coverage']:.2f}", flush=True)

    with open(os.path.join(args.out, "results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot(rows, ps, args, os.path.join(args.out, "decoder_comparison.png"))
    return rows


def plot(rows, ps, args, path):
    names = list(dict.fromkeys(r["scenario"] for r in rows))
    series = [
        ("physical", "Single physical qubit (no code)", "#9aa0a6", "--", "o"),
        ("Minimum-weight", "Minimum-weight decoder", "#1f77b4", "-", "s"),
        ("Learned lookup table", "Learned lookup table", "#2ca02c", ":", "^"),
        ("Neural network", "Neural network decoder", "#d62728", "-", "D"),
        ("Matching (PyMatching)", "Matching (PyMatching)", "#ff7f0e", "--", "v"),
    ]
    series = [s for s in series if s[0] in rows[0]]       # matching only if it ran
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4.3), sharey=True)
    for ax, name in zip(axes, names):
        sub = [r for r in rows if r["scenario"] == name]
        for key, label, color, ls, marker in series:
            y = [max(r[key], 0.5 / args.shots) for r in sub]   # keep zeros visible on log axis
            ax.plot(ps, y, ls, color=color, marker=marker, ms=4, lw=1.6, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("Physical error rate p")
        ax.grid(True, which="both", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Logical error rate")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    rounds = "" if args.rounds == 1 else f", {args.rounds} syndrome rounds"
    fig.suptitle(f"Distance-{args.d} repetition code{rounds}: decoder comparison "
                 f"({args.shots:,} test shots per point)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
