"""Does a bigger repetition code help? Logical error rate vs distance d.

Theory: if only data qubits fail (independently, rate p), a distance-d code
fails only when more than half of the d qubits flip, so the logical error rate
falls like p**((d+1)/2): faster for larger d at small p.

This script checks that, and checks what happens with the full noise model
used in the main experiment (which adds gate and readout errors). It uses the
minimum-weight decoder and independent noise, for d = 3, 5, 7.

  * "memory noise only":  p_idle = p, no gate or readout errors
  * "full noise":         p_idle = p, p_gate = p/10, p_meas = p/10
                          (the "Independent noise" scenario of run_experiment.py)

Writes results/distance_scaling/distance_scaling.csv and .png.

Usage:  python scripts/distance_scaling.py [--shots 50000]  (about 15 min, mostly d=7)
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from qchip import StatevectorSimulator, NoiseModel                       # noqa: E402
from qchip.repetition import RepetitionCode                               # noqa: E402
from qchip.decoders import MinWeightDecoder, logical_failures             # noqa: E402
from run_experiment import batch_size                                     # noqa: E402

PS = [0.01, 0.02, 0.04, 0.08]
DISTANCES = [3, 5, 7]
MODELS = {
    "memory noise only": lambda p: NoiseModel(p_idle=p),
    "full noise": lambda p: NoiseModel(p_idle=p, p_gate=p / 10, p_meas=p / 10),
}


def logical_error_rate(d, noise, shots, seed):
    """Store logical 0, run the noisy memory experiment, decode, count failures.
    (The code treats 0 and 1 symmetrically, so logical 0 alone is enough.)"""
    code = RepetitionCode(d)
    sim = StatevectorSimulator(max_batch=batch_size(code.n_qubits))
    data, syn = code.split(sim.run(code.circuit(0), shots=shots, noise=noise, seed=seed))
    logical = np.zeros(shots, dtype=np.int8)
    return float(logical_failures(data, logical, syn, MinWeightDecoder().predict_flip(syn)).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shots", type=int, default=50000)
    parser.add_argument("--out", default=os.path.join("results", "distance_scaling"))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows, t0 = [], time.time()
    for m_idx, (model, make_noise) in enumerate(MODELS.items()):
        for d in DISTANCES:
            for p_idx, p in enumerate(PS):
                rate = logical_error_rate(d, make_noise(p), args.shots,
                                          seed=100 * m_idx + 10 * d + p_idx)
                rows.append({"noise": model, "d": d, "p": p, "logical_error": rate,
                             "shots": args.shots})
                print(f"[{time.time() - t0:6.1f}s] {model:18s} d={d} p={p:.2f}  "
                      f"logical={rate:.5f}", flush=True)

    with open(os.path.join(args.out, "distance_scaling.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    colors = {3: "#9aa0a6", 5: "#1f77b4", 7: "#d62728"}
    for ax, model in zip(axes, MODELS):
        for d in DISTANCES:
            sub = [r for r in rows if r["noise"] == model and r["d"] == d]
            y = [max(r["logical_error"], 0.5 / args.shots) for r in sub]
            ax.plot(PS, y, "o-", color=colors[d], label=f"d = {d}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(model.capitalize(), fontsize=11)
        ax.set_xlabel("Physical error rate p")
        ax.grid(True, which="both", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Logical error rate (minimum-weight)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"Repetition code: logical error vs distance ({args.shots:,} shots per point)",
                 fontsize=12)
    fig.tight_layout()
    path = os.path.join(args.out, "distance_scaling.png")
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
