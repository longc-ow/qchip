"""Does training on a mix of history lengths fix the CNN+GRU's extrapolation?

structured_study.py found that a CNN+GRU trained on 5 rounds falls apart at 10
and 20 rounds, while the same model trained at each length does well. Here one
model is trained on several lengths at once, with the same total number of
training shots (50,000) and the same hyperparameters:

    5 rounds only        the earlier setting, retrained here
    3, 5 and 10 rounds   20 and 40 rounds are still longer than anything seen
    3, 5, 10 and 20      only 40 rounds is longer than anything seen

Each is tested on 3, 5, 10, 20 and 40 rounds with 3 training seeds, next to
matching with the true weights and the committed results of the model retrained
at each length. The 3-20 round test sets are the same shots as before.

The shot budget is equal but longer histories hold more rounds, so the mixes
do see more data in total; `training_rounds` in the CSV records how much.

Writes mixed.csv and mixed.png to --out (default results/mixed_length/).
Needs PyTorch and PyMatching.

Usage:  python scripts/mixed_length_study.py            # full run
        python scripts/mixed_length_study.py --quick    # small smoke run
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

from qchip.dem import WeightedMatchingDecoder, true_dem                      # noqa: E402
from qchip.torch_decoder import TorchDecoder                                # noqa: E402
from run_experiment import scenarios                                        # noqa: E402
from ml_study import Dataset, SCENARIOS, D, P, ROUNDS, write_csv             # noqa: E402
from matching_study import STRUCTURED, load_simulator, selected_gru_params   # noqa: E402

FULL = dict(mixes=[(5,), (3, 5, 10), (3, 5, 10, 20)], test_rounds=[3, 5, 10, 20, 40],
            shots=50000, n_test=20000, seeds=[0, 1, 2], pool=100000, max_epochs=300)
QUICK = dict(mixes=[(5,), (3, 6)], test_rounds=[3, 8], shots=600, n_test=300,
             seeds=[0], pool=600, max_epochs=3)
REFERENCE = "Matching, true weights"


def mix_name(mix):
    return "CNN+GRU trained on " + ", ".join(map(str, mix)) + " rounds"


def run(cfg, out, log):
    rows = []
    for s_idx, scenario in enumerate(SCENARIOS):
        seed0 = 50000 + 1000 * s_idx                    # same seeds as the other studies

        def simulate(rounds, shots, seed):
            code, sim = load_simulator(rounds)
            return Dataset.simulate(sim, code, scenarios(code)[scenario](P), shots, seed)

        log(f"== {scenario}: simulating")
        tests = {r: simulate(r, cfg["n_test"], seed0 + 400 + r) for r in cfg["test_rounds"]}
        for r, test in tests.items():
            dem = true_dem(test.code, scenarios(test.code)[scenario](P))
            err = test.error(WeightedMatchingDecoder(r, D - 1, dem))
            rows.append({"scenario": scenario, "decoder": REFERENCE, "rounds": r, "seed": "",
                         "test_error": err, "training_rounds": 0})
            log(f"   {REFERENCE}, {r} rounds: {err:.4f}")

        lengths = sorted({r for mix in cfg["mixes"] if len(mix) > 1 for r in mix})
        largest = max(cfg["shots"] // len(m) for m in cfg["mixes"] if len(m) > 1)
        train = {r: simulate(r, largest, seed0 + 300 + r) for r in lengths}
        five = simulate(ROUNDS, cfg["pool"], seed0 + 1).head(cfg["shots"])   # as before

        params = selected_gru_params(scenario)
        for mix in cfg["mixes"]:
            share = cfg["shots"] // len(mix)
            parts = [five] if mix == (ROUNDS,) else [train[r].head(share) for r in mix]
            for seed in cfg["seeds"]:
                t = time.time()
                dec = TorchDecoder(D - 1, seed=seed, max_epochs=cfg["max_epochs"], **params)
                dec.fit_mixed([(p.syn, p.labels) for p in parts])
                errs = {r: test.error(dec) for r, test in tests.items()}
                rows += [{"scenario": scenario, "decoder": mix_name(mix), "rounds": r,
                          "seed": seed, "test_error": e,
                          "training_rounds": sum(p.syn.size for p in parts) // (D - 1)}
                         for r, e in errs.items()]
                log(f"   {mix_name(mix)}, seed {seed}: "
                    + " ".join(f"{r}:{e:.4f}" for r, e in errs.items())
                    + f"  ({dec.epochs_trained} epochs, {time.time() - t:.0f}s)")
    write_csv(os.path.join(out, "mixed.csv"), rows)
    plot(rows, cfg, os.path.join(out, "mixed.png"))
    return rows


def plot(rows, cfg, path):
    with open(os.path.join(STRUCTURED, "rounds.csv")) as f:
        retrained = [r for r in csv.DictReader(f)
                     if r["decoder"] == "CNN+GRU retrained at this length"]
    colors = ["#17becf", "#d62728", "#9467bd"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, scenario in zip(axes, SCENARIOS):
        here = [r for r in rows if r["scenario"] == scenario]
        lengths = cfg["test_rounds"]
        for mix, color in zip(cfg["mixes"], colors):
            groups = [[r["test_error"] for r in here if r["decoder"] == mix_name(mix)
                       and r["rounds"] == n] for n in lengths]
            ax.fill_between(lengths, [min(g) for g in groups], [max(g) for g in groups],
                            color=color, alpha=0.2, lw=0)
            ax.plot(lengths, [np.mean(g) for g in groups], "o-", color=color, lw=1.7, ms=4,
                    label=mix_name(mix))
        sub = [r for r in retrained if r["scenario"] == scenario]
        ax.plot([int(r["rounds"]) for r in sub], [float(r["test_error"]) for r in sub], "s:",
                color="#8c564b", lw=1.2, ms=4, label="CNN+GRU retrained at each length")
        sub = [r for r in here if r["decoder"] == REFERENCE]
        ax.plot([r["rounds"] for r in sub], [r["test_error"] for r in sub], "--",
                color="#333333", lw=1.4, label=REFERENCE)
        ax.set(xscale="log", yscale="log", xlabel="Syndrome rounds at test time",
               ylabel="Test logical error rate")
        ax.set_xticks(lengths, [str(n) for n in lengths])
        ax.minorticks_off()
        ax.set_title(f"{scenario}, p={P}", fontsize=11)
        ax.grid(True, which="both", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small smoke run")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    out = args.out or ("results_mixed_quick" if args.quick
                       else os.path.join("results", "mixed_length"))
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    rows = run(QUICK if args.quick else FULL, out,
               lambda m: print(f"[{time.time() - t0:7.1f}s] {m}", flush=True))
    print(f"saved results to {out}/")
    return rows


if __name__ == "__main__":
    main()
