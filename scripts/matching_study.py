"""Learn the noise, or learn the decoder?

The earlier studies compared learned decoders with a PyMatching graph in which
every edge costs the same. Here matching gets proper weights (qchip/dem.py),
either from the true noise model or estimated from training syndromes, and is
compared with the CNN+GRU on the same shots (same seeds as ml_study.py and
structured_study.py; d = 5, p = 0.04).

  A. 5 rounds: uniform weights, true weights, and weights estimated from
     500 ... 100,000 shots, next to the CNN+GRU's committed learning curve.
     The maximum-likelihood decoder for the true noise model shows how good
     any decoder could be. The CNN+GRU is also retrained on 100,000 shots
     (needs PyTorch) to compare decoders shot by shot on the same test set.
  B. How close are the estimated edge probabilities to the true ones?
  C. 3, 5, 10 and 20 rounds: weights estimated at each length, and weights
     estimated on 5 rounds only and tiled to the other lengths, next to the
     committed CNN+GRU results.

Writes accuracy.csv, paired.csv, edges.csv, rounds.csv and matching.png to
--out (default results/matching/). Needs PyMatching (requirements-dev.txt).

Usage:  python scripts/matching_study.py            # full run
        python scripts/matching_study.py --quick    # small smoke run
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

from qchip import StatevectorSimulator                                     # noqa: E402
from qchip.repetition import RepetitionCode                                 # noqa: E402
from qchip.decoders import MatchingDecoder, logical_failures                # noqa: E402
from qchip.dem import (                                                     # noqa: E402
    LikelihoodDecoder, WeightedMatchingDecoder, estimate_dem, split_ambiguous,
    tile_dem, true_dem,
)
from run_experiment import scenarios, batch_size                            # noqa: E402
from ml_study import Dataset, SCENARIOS, D, P, ROUNDS, write_csv            # noqa: E402

N_CHECKS = D - 1
STRUCTURED = os.path.join(HERE, "..", "results", "structured")
FULL = dict(train_sizes=[500, 1000, 2000, 5000, 10000, 20000, 50000, 100000],
            pool=100000, n_test=40000, repeats=3, gru_seeds=[0, 1, 2],
            test_rounds=[3, 5, 10, 20], rounds_train=50000, rounds_test=20000)
QUICK = dict(train_sizes=[300, 1000], pool=1000, n_test=800, repeats=2, gru_seeds=[],
             test_rounds=[3, 6], rounds_train=500, rounds_test=300)

UNIFORM, TRUE = "Matching, equal weights", "Matching, true weights"
ESTIMATED, BEST = "Matching, estimated weights", "Maximum likelihood (true noise)"
TILED, GRU = "Matching, weights estimated on 5 rounds", "CNN+GRU"


def failures(dataset, decoder):
    """Per-shot True/False: did this decoder get the shot wrong?"""
    return logical_failures(dataset.data, dataset.logical,
                            dataset.code.last_round(dataset.syn),
                            decoder.predict_flip(dataset.syn))


def compare(a, b):
    """Difference in error rate a - b on the same shots, with its standard
    error. Shots both get right or both get wrong cancel out, so this is a
    sharper test than comparing two separate error bars."""
    diff = a.astype(int) - b.astype(int)
    return float(diff.mean()), float(diff.std() / np.sqrt(len(diff)))


def load_simulator(rounds):
    code = RepetitionCode(D, rounds=rounds)
    return code, StatevectorSimulator(max_batch=batch_size(code.n_qubits))


def selected_gru_params(scenario):
    with open(os.path.join(STRUCTURED, "search.csv")) as f:
        row = next(r for r in csv.DictReader(f)
                   if r["scenario"] == scenario and r["selected"] == "True")
    params = dict(kv.split("=") for kv in row["params"].split(", "))
    return {"channels": int(params["channels"]), "hidden": int(params["hidden"]),
            "lr": float(params["lr"])}


def run(cfg, out, log):
    acc_rows, pair_rows, edge_rows, round_rows = [], [], [], []
    for s_idx, scenario in enumerate(SCENARIOS):
        seed0 = 50000 + 1000 * s_idx                    # same seeds as the other studies
        code, sim = load_simulator(ROUNDS)
        noise = scenarios(code)[scenario](P)
        log(f"== {scenario}: simulating")
        pool = Dataset.simulate(sim, code, noise, cfg["pool"], seed0 + 1)
        test = Dataset.simulate(sim, code, noise, cfg["n_test"], seed0 + 3)

        # A. Accuracy at 5 rounds -------------------------------------------
        dem = true_dem(code, noise)
        kept, _ = split_ambiguous(dem)
        best = LikelihoodDecoder(ROUNDS, N_CHECKS, dem)
        wrong = {UNIFORM: failures(test, MatchingDecoder(D, ROUNDS)),
                 TRUE: failures(test, WeightedMatchingDecoder(ROUNDS, N_CHECKS, dem)),
                 BEST: failures(test, best)}
        for name, w in wrong.items():
            acc_rows.append({"scenario": scenario, "decoder": name, "train_size": 0,
                             "repeat": "", "test_error": float(w.mean())})
            log(f"   {name:34s} {w.mean():.5f}")
        log(f"   (likelihood decoder's own prediction: {best.expected_error():.5f})")

        true_p = {f.detectors: f.p for f in kept}
        for n in cfg["train_sizes"]:
            errs, gaps = [], []
            for k in range(cfg["repeats"]):              # separate slices of the pool
                chunk = pool.syn[k * n:(k + 1) * n]
                if len(chunk) < n:
                    break
                dec = WeightedMatchingDecoder(ROUNDS, N_CHECKS).fit(chunk)
                w = failures(test, dec)
                errs.append(float(w.mean()))
                acc_rows.append({"scenario": scenario, "decoder": ESTIMATED, "train_size": n,
                                 "repeat": k, "test_error": errs[-1]})
                # B. Estimated against true edge probabilities --------------
                found = {f.detectors: f.p for f in dec.dem}
                gaps.append(np.mean([abs(found.get(e, 0.0) - p) for e, p in true_p.items()]))
                for e in sorted(set(found) | set(true_p)):
                    edge_rows.append({"scenario": scenario, "train_size": n, "repeat": k,
                                      "edge": "-".join(map(str, e)),
                                      "true_p": true_p.get(e, 0.0),
                                      "estimated_p": found.get(e, 0.0)})
                if k == 0:
                    wrong[ESTIMATED] = w                 # ends as the largest size
            log(f"   estimated from {n:6d}: " + " ".join(f"{e:.4f}" for e in errs)
                + f"   mean edge error {np.mean(gaps):.4f}")

        # Shot-by-shot comparison with the CNN+GRU --------------------------
        for seed in cfg["gru_seeds"]:
            from qchip.torch_decoder import TorchDecoder  # optional dependency
            gru = TorchDecoder(N_CHECKS, seed=seed, **selected_gru_params(scenario))
            wrong[f"{GRU}, seed {seed}"] = failures(test, gru.fit(pool.syn, pool.labels))
            log(f"   CNN+GRU seed {seed}: {wrong[f'{GRU}, seed {seed}'].mean():.5f}")
        names = list(wrong)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                diff, se = compare(wrong[a], wrong[b])
                pair_rows.append({"scenario": scenario, "a": a, "b": b,
                                  "error_a": float(wrong[a].mean()),
                                  "error_b": float(wrong[b].mean()),
                                  "a_minus_b": diff, "standard_error": se})

        # C. Other numbers of rounds ----------------------------------------
        from_5 = estimate_dem(pool.syn[:cfg["rounds_train"]], ROUNDS, N_CHECKS)
        for r in cfg["test_rounds"]:
            code_r, sim_r = load_simulator(r)
            noise_r = scenarios(code_r)[scenario](P)
            train_r = Dataset.simulate(sim_r, code_r, noise_r, cfg["rounds_train"],
                                       seed0 + 300 + r)
            test_r = Dataset.simulate(sim_r, code_r, noise_r, cfg["rounds_test"],
                                      seed0 + 400 + r)
            decoders = {
                UNIFORM: MatchingDecoder(D, r),
                TRUE: WeightedMatchingDecoder(r, N_CHECKS, true_dem(code_r, noise_r)),
                ESTIMATED: WeightedMatchingDecoder(r, N_CHECKS).fit(train_r.syn),
                TILED: WeightedMatchingDecoder(r, N_CHECKS,
                                               tile_dem(from_5, ROUNDS, r, N_CHECKS)),
            }
            for name, dec in decoders.items():
                round_rows.append({"scenario": scenario, "decoder": name, "rounds": r,
                                   "test_error": float(failures(test_r, dec).mean())})
            log(f"   rounds={r}: " + "  ".join(f"{x['test_error']:.4f}"
                                              for x in round_rows[-len(decoders):]))

    write_csv(os.path.join(out, "accuracy.csv"), acc_rows)
    write_csv(os.path.join(out, "paired.csv"), pair_rows)
    write_csv(os.path.join(out, "edges.csv"), edge_rows)
    write_csv(os.path.join(out, "rounds.csv"), round_rows)
    plot(acc_rows, edge_rows, round_rows, cfg, os.path.join(out, "matching.png"))
    return acc_rows, pair_rows, edge_rows, round_rows


# ------------------------------------------------------------------ figure
STYLE = {UNIFORM: ("#ff7f0e", "o--"), TRUE: ("#333333", "s-"),
         ESTIMATED: ("#1f77b4", "o-"), TILED: ("#9467bd", "^--"),
         BEST: ("#2ca02c", ":"), GRU: ("#17becf", "D-")}


def _committed(name):
    with open(os.path.join(STRUCTURED, name)) as f:
        return list(csv.DictReader(f))


def _band(ax, xs, groups, name, label):
    color, style = STYLE[name]
    ax.fill_between(xs, [min(g) for g in groups], [max(g) for g in groups], color=color,
                    alpha=0.2, lw=0)
    ax.plot(xs, [np.mean(g) for g in groups], style, color=color, lw=1.7, ms=4, label=label)


def plot(acc_rows, edge_rows, round_rows, cfg, path):
    curves, gru_rounds = _committed("learning_curves.csv"), _committed("rounds.csv")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for row, scenario in enumerate(SCENARIOS):
        ax = axes[row, 0]
        rows = [r for r in acc_rows if r["scenario"] == scenario]
        for name in (UNIFORM, TRUE, BEST):
            ax.axhline(next(r["test_error"] for r in rows if r["decoder"] == name),
                       color=STYLE[name][0], ls=":" if name == BEST else "--", lw=1.3, label=name)
        sizes = cfg["train_sizes"]
        _band(ax, sizes, [[r["test_error"] for r in rows if r["decoder"] == ESTIMATED
                           and r["train_size"] == n] for n in sizes], ESTIMATED, ESTIMATED)
        gru = [r for r in curves if r["scenario"] == scenario and r["train_size"] != "0"]
        gru_sizes = sorted({int(r["train_size"]) for r in gru})
        _band(ax, gru_sizes, [[float(r["test_error"]) for r in gru
                               if int(r["train_size"]) == n] for n in gru_sizes], GRU, GRU)
        ax.set(xscale="log", yscale="log", xlabel="Training shots",
               ylabel="Test logical error rate")
        ax.set_title(f"A. {scenario}, {ROUNDS} rounds, p={P}", fontsize=11)

        ax = axes[row, 1]
        edges = [r for r in edge_rows if r["scenario"] == scenario
                 and r["train_size"] == max(sizes) and r["repeat"] == 0]
        ax.plot([r["true_p"] for r in edges], [r["estimated_p"] for r in edges], "o",
                color=STYLE[ESTIMATED][0], ms=4, alpha=0.6, label="one edge")
        top = 1.1 * max(max(r["true_p"], r["estimated_p"]) for r in edges)
        ax.plot([0, top], [0, top], color="#999999", lw=0.9, ls="--", label="perfect estimate")
        ax.set(xlabel="True edge probability", ylabel="Estimated edge probability")
        ax.set_title(f"B. Estimated noise ({max(sizes):,} shots)", fontsize=11)

        ax = axes[row, 2]
        rows = [r for r in round_rows if r["scenario"] == scenario]
        for name in (UNIFORM, TRUE, ESTIMATED, TILED):
            sub = [r for r in rows if r["decoder"] == name]
            color, style = STYLE[name]
            ax.plot([r["rounds"] for r in sub], [r["test_error"] for r in sub], style,
                    color=color, lw=1.4, ms=4, label=name)
        gru = [r for r in gru_rounds if r["scenario"] == scenario
               and r["decoder"] == "CNN+GRU trained on 5 rounds"]
        lengths = sorted({int(r["rounds"]) for r in gru})
        _band(ax, lengths, [[float(r["test_error"]) for r in gru if int(r["rounds"]) == n]
                            for n in lengths], GRU, "CNN+GRU trained on 5 rounds")
        ax.set(yscale="log", xlabel="Syndrome rounds at test time",
               ylabel="Test logical error rate")
        ax.set_title(f"C. {scenario}: other lengths", fontsize=11)
    for ax in axes.flat:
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
    out = args.out or ("results_matching_quick" if args.quick
                       else os.path.join("results", "matching"))
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    result = run(QUICK if args.quick else FULL, out,
                 lambda m: print(f"[{time.time() - t0:7.1f}s] {m}", flush=True))
    print(f"saved results to {out}/")
    return result


if __name__ == "__main__":
    main()
