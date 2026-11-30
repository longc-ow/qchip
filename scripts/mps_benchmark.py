"""Benchmark the matrix-product-state (MPS) backend against the exact simulator.

Two experiments:
  1. Accuracy vs bond dimension: a 16-qubit random brickwork circuit, deep
     enough to be strongly entangled. For each max bond dimension we compare
     the MPS state with the exact state (fidelity) and with the MPS's own
     estimate (accumulated truncation error).
  2. Runtime vs number of qubits: a shallow (low-entanglement) circuit, timed
     with the exact state-vector simulator (until it gets too big) and with
     the MPS simulator up to 50 qubits.

Writes results/mps/mps_benchmark.csv and results/mps/mps_benchmark.png.

Usage:  python scripts/mps_benchmark.py
"""

import csv
import os
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qchip import Circuit, StatevectorSimulator                       # noqa: E402
from qchip.gates import rx, rz                                         # noqa: E402
from qchip.mps import MPSSimulator                                     # noqa: E402

OUT = os.path.join("results", "mps")


def brickwork(n, layers, seed):
    """Random single-qubit rotations, then CNOTs on alternating neighbour pairs.
    Entanglement grows with the number of layers."""
    rng = np.random.default_rng(seed)
    c = Circuit(n)
    for layer in range(layers):
        for q in range(n):
            c.gate(rx(rng.uniform(0, 2 * np.pi)), q)
            c.gate(rz(rng.uniform(0, 2 * np.pi)), q)
        for q in range(layer % 2, n - 1, 2):
            c.cnot(q, q + 1)
    return c


def timed(fn, repeats=3):
    """Best of a few runs, to reduce timing noise."""
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - t0)
    return best, result


def accuracy_vs_bond(n=16, layers=12, seed=0):
    c = brickwork(n, layers, seed)
    exact = StatevectorSimulator().statevector(c)
    rows = []
    for chi in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        mps = MPSSimulator(max_bond=chi).run(c)
        fid = abs(np.vdot(exact, mps.to_statevector())) ** 2
        rows.append({"experiment": "accuracy", "n_qubits": n, "max_bond": chi,
                     "infidelity": 1 - fid, "truncation_error": mps.truncation_error,
                     "memory_mps": mps.memory(), "memory_exact": 2 ** n})
        print(f"chi={chi:4d}  1-fidelity={1 - fid:.2e}  "
              f"truncation_error={mps.truncation_error:.2e}  mps numbers={mps.memory()}")
    return rows


def runtime_vs_qubits(layers=3, max_bond=32, exact_limit=24):
    rows = []
    for n in (8, 12, 16, 20, 22, 24, 30, 40, 50):
        c = brickwork(n, layers, seed=n)
        t_mps, mps = timed(lambda: MPSSimulator(max_bond=max_bond).run(c))
        t_exact = None
        if n <= exact_limit:
            t_exact, _ = timed(lambda: StatevectorSimulator().statevector(c), repeats=1)
        rows.append({"experiment": "runtime", "n_qubits": n, "max_bond": max_bond,
                     "time_mps_s": t_mps, "time_exact_s": t_exact,
                     "max_bond_used": max(mps.bond_dims),
                     "truncation_error": mps.truncation_error})
        exact_txt = f"{t_exact:.3f}s" if t_exact is not None else "  (too big)"
        print(f"n={n:3d}  mps={t_mps:.4f}s  exact={exact_txt}  "
              f"largest bond={max(mps.bond_dims)}  truncation_error={mps.truncation_error:.1e}")
    return rows


def plot(acc, run, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))

    chi = [r["max_bond"] for r in acc]
    floor = 1e-16                                            # keep exact zeros on a log axis
    ax1.plot(chi, [max(r["infidelity"], floor) for r in acc], "o-", color="#1f77b4",
             label="1 - fidelity (vs exact state)")
    ax1.plot(chi, [max(r["truncation_error"], floor) for r in acc], "s--", color="#d62728",
             label="Truncation error (discarded weight)")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlabel("Maximum bond dimension")
    ax1.set_ylabel("Error")
    ax1.set_title(f"Accuracy: {acc[0]['n_qubits']}-qubit entangling circuit", fontsize=11)
    ax1.legend(fontsize=8, frameon=False)

    n = [r["n_qubits"] for r in run]
    ax2.plot(n, [r["time_mps_s"] for r in run], "o-", color="#2ca02c", label="MPS")
    ex = [(r["n_qubits"], r["time_exact_s"]) for r in run if r["time_exact_s"] is not None]
    ax2.plot([x for x, _ in ex], [t for _, t in ex], "s-", color="#9467bd",
             label="Exact state vector")
    ax2.set_yscale("log")
    ax2.set_xlabel("Number of qubits")
    ax2.set_ylabel("Runtime (s)")
    bond_cap = run[0]["max_bond"]
    ax2.set_title(f"Runtime: shallow circuit (bond cap {bond_cap})", fontsize=11)
    ax2.legend(fontsize=8, frameon=False)

    for ax in (ax1, ax2):
        ax.grid(True, which="both", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


def main():
    os.makedirs(OUT, exist_ok=True)
    print("Accuracy vs bond dimension")
    acc = accuracy_vs_bond()
    print("\nRuntime vs number of qubits")
    run = runtime_vs_qubits()
    rows = acc + run
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "experiment", k))
    with open(os.path.join(OUT, "mps_benchmark.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    plot(acc, run, os.path.join(OUT, "mps_benchmark.png"))


if __name__ == "__main__":
    main()
