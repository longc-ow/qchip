"""Does building the code's structure into the model help? (PyTorch CNN+GRU)

Setting as in scripts/ml_study.py: d = 5, p = 0.04, independent noise and
correlated crosstalk. The data sets use the same seeds as ml_study.py, so the
5-round training pool, validation set and test set are the *same shots*, and
the numbers can be compared directly with results/ml_study/ (the script checks
this by recomputing PyMatching's error).

  0. Hyperparameter search: a small grid for the space-time model
     (qchip/torch_decoder.py), trained on 20,000 shots, chosen on the
     validation set.
  A. Learning curves at 5 rounds, 3 training seeds per point, next to the
     tuned scikit-learn models and PyMatching from results/ml_study/.
  B. Round generalization: train on 5 rounds, test on 3, 5, 10 and 20 rounds.
     At each length, compare with PyMatching, minimum-weight decoding, the
     same model retrained at that length, and the tuned MLP retrained at that
     length (the MLP cannot take a different length, so it is given the
     advantage of training on the test length).

Writes search.csv, learning_curves.csv, rounds.csv and structured.png to
--out (default results/structured/).

Usage:  python scripts/structured_study.py           # about 1.5 hours on a CPU
        python scripts/structured_study.py --quick   # small smoke run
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
from qchip.decoders import MinWeightDecoder, NeuralDecoder                  # noqa: E402
from qchip.torch_decoder import TorchDecoder                                # noqa: E402
from run_experiment import scenarios, batch_size, HAVE_PYMATCHING           # noqa: E402
from ml_study import Dataset, SCENARIOS, D, P, ROUNDS, write_csv            # noqa: E402

if HAVE_PYMATCHING:
    from qchip.decoders import MatchingDecoder                              # noqa: E402

FULL = dict(
    grid=[{"channels": c, "hidden": h, "lr": lr}
          for c, h in [(16, 32), (32, 64)] for lr in [1e-3, 3e-3]],
    search_train=20000, n_val=20000, n_test=40000,
    train_sizes=[500, 1000, 2000, 5000, 10000, 20000, 50000, 100000],
    seeds=[0, 1, 2],
    test_rounds=[3, 5, 10, 20], rounds_train=50000, rounds_test=20000,
    references=True,
)
QUICK = dict(
    grid=[{"channels": 8, "hidden": 16, "lr": 3e-3}],
    search_train=600, n_val=400, n_test=600,
    train_sizes=[300, 600], seeds=[0, 1],
    test_rounds=[3, 5, 8], rounds_train=600, rounds_test=400,
    references=False,
)
# The tuned MLP from ml_study (raw input), used as the retrained baseline in B.
MLP_PARAMS = {"hidden": (128, 128), "alpha": 0.01}
QUICK_MLP = {"hidden": (16,), "alpha": 1e-4}


def make_gru(params, seed, quick=False):
    return TorchDecoder(D - 1, channels=params["channels"], hidden=params["hidden"],
                        lr=params["lr"], seed=seed, max_epochs=30 if quick else 300)


def describe(params):
    return ", ".join(f"{k}={v}" for k, v in params.items())


def run(cfg, out, log, quick=False):
    search_rows, curve_rows, round_rows = [], [], []
    mlp_params = QUICK_MLP if quick else MLP_PARAMS

    for s_idx, scenario in enumerate(SCENARIOS):
        seed0 = 50000 + 1000 * s_idx                    # same seeds as ml_study.py
        code = RepetitionCode(D, rounds=ROUNDS)
        sim = StatevectorSimulator(max_batch=batch_size(code.n_qubits))
        make_noise = scenarios(code)[scenario]
        log(f"== {scenario}: simulating pool, validation and test sets")
        pool = Dataset.simulate(sim, code, make_noise(P), max(cfg["train_sizes"]), seed0 + 1)
        val = Dataset.simulate(sim, code, make_noise(P), cfg["n_val"], seed0 + 2)
        test = Dataset.simulate(sim, code, make_noise(P), cfg["n_test"], seed0 + 3)

        # 0. Hyperparameter search ------------------------------------------
        search_set = pool.head(cfg["search_train"])
        scored = []
        for params in cfg["grid"]:
            t = time.time()
            dec = make_gru(params, seed=0, quick=quick).fit(search_set.syn, search_set.labels)
            scored.append((val.error(dec), params))
            log(f"   search {describe(params):35s} val={scored[-1][0]:.5f} "
                f"({dec.epochs_trained} epochs, {time.time() - t:.0f}s)")
        best_err, best = min(scored, key=lambda s: s[0])
        for err, params in scored:
            search_rows.append({"scenario": scenario, "params": describe(params),
                                "n_parameters": make_gru(params, 0).n_parameters(),
                                "val_error": err, "selected": params is best})

        # A. Learning curves ------------------------------------------------
        for n in cfg["train_sizes"]:
            train = pool.head(n)
            errs = []
            for seed in cfg["seeds"]:
                dec = make_gru(best, seed, quick).fit(train.syn, train.labels)
                errs.append(test.error(dec))
                curve_rows.append({"scenario": scenario, "train_size": n, "seed": seed,
                                   "test_error": errs[-1], "epochs": dec.epochs_trained})
            log(f"   n={n:6d}  test error " + " ".join(f"{e:.4f}" for e in errs))
        if HAVE_PYMATCHING:
            m_err = test.error(MatchingDecoder(D, ROUNDS))
            log(f"   PyMatching on the same test set: {m_err:.5f}")
            curve_rows.append({"scenario": scenario, "train_size": 0, "seed": "",
                               "test_error": m_err, "epochs": ""})

        # B. Round generalization -------------------------------------------
        base = pool.head(cfg["rounds_train"])
        trained_at_5 = [make_gru(best, seed, quick).fit(base.syn, base.labels)
                        for seed in cfg["seeds"]]
        for r in cfg["test_rounds"]:
            code_r = RepetitionCode(D, rounds=r)
            sim_r = StatevectorSimulator(max_batch=batch_size(code_r.n_qubits))
            noise = scenarios(code_r)[scenario](P)
            t = time.time()
            train_r = Dataset.simulate(sim_r, code_r, noise, cfg["rounds_train"],
                                       seed0 + 300 + r)
            test_r = Dataset.simulate(sim_r, code_r, noise, cfg["rounds_test"],
                                      seed0 + 400 + r)
            log(f"   rounds={r}: simulated in {time.time() - t:.0f}s")

            def add(name, err, seed=""):
                round_rows.append({"scenario": scenario, "decoder": name, "rounds": r,
                                   "seed": seed, "test_error": err})

            for seed, dec in zip(cfg["seeds"], trained_at_5):
                add("CNN+GRU trained on 5 rounds", test_r.error(dec), seed)
            add("CNN+GRU retrained at this length",
                test_r.error(make_gru(best, 0, quick).fit(train_r.syn, train_r.labels)), 0)
            add("MLP retrained at this length", test_r.error(
                NeuralDecoder(hidden=mlp_params["hidden"], alpha=mlp_params["alpha"])
                .fit(train_r.syn, train_r.labels)), 0)
            add("Minimum-weight (last round)", test_r.error(MinWeightDecoder(code_r.n_checks)))
            if HAVE_PYMATCHING:
                add("Matching (PyMatching)", test_r.error(MatchingDecoder(D, r)))
            log("   " + "  ".join(f"{row['decoder'][:22]}={row['test_error']:.4f}"
                                  for row in round_rows[-(len(cfg["seeds"]) + 4):]))

    write_csv(os.path.join(out, "search.csv"), search_rows)
    write_csv(os.path.join(out, "learning_curves.csv"), curve_rows)
    write_csv(os.path.join(out, "rounds.csv"), round_rows)
    plot(curve_rows, round_rows, cfg, os.path.join(out, "structured.png"))
    return search_rows, curve_rows, round_rows


# ------------------------------------------------------------------ figure
def _ml_study_references():
    """Best learned decoders from results/ml_study/input_forms.csv (same test
    sets), at every training size."""
    path = os.path.join(HERE, "..", "results", "ml_study", "input_forms.csv")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


REFS = [("Neural network (tuned)", "raw", "MLP (tuned, raw input)", "#d62728"),
        ("Gradient boosting (tuned)", "both", "Gradient boosting (tuned, both)", "#8c564b")]
B_STYLE = {
    "CNN+GRU retrained at this length": ("#17becf", "s--"),
    "MLP retrained at this length": ("#d62728", "D:"),
    "Minimum-weight (last round)": ("#1f77b4", "v--"),
    "Matching (PyMatching)": ("#ff7f0e", "o--"),
}


def plot(curve_rows, round_rows, cfg, path):
    refs = _ml_study_references() if cfg["references"] else []
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for row, scenario in enumerate(SCENARIOS):
        ax = axes[row, 0]
        rows = [r for r in curve_rows if r["scenario"] == scenario]
        sizes = sorted({r["train_size"] for r in rows if r["train_size"]})
        per = [[r["test_error"] for r in rows if r["train_size"] == n] for n in sizes]
        ax.fill_between(sizes, [min(e) for e in per], [max(e) for e in per],
                        color="#17becf", alpha=0.25, lw=0)
        ax.plot(sizes, [np.mean(e) for e in per], "o-", color="#17becf", lw=1.8, ms=4,
                label=f"CNN+GRU (mean, range over {len(cfg['seeds'])} seeds)")
        for name, form, label, color in REFS:
            sub = [r for r in refs if r["scenario"] == scenario and r["decoder"] == name
                   and r["input"] == form]
            if sub:
                ax.plot([int(r["train_size"]) for r in sub],
                        [float(r["test_error"]) for r in sub], ".-", color=color, lw=1.1,
                        alpha=0.8, label=label)
        match = [r for r in rows if r["train_size"] == 0]
        if match:
            ax.axhline(match[0]["test_error"], color="#ff7f0e", ls="--", lw=1.2,
                       label="Matching (PyMatching, no training)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Training shots (5 rounds)")
        ax.set_ylabel("Test logical error rate")
        ax.set_title(f"A. Learning curves: {scenario.lower()}, p={P}", fontsize=11)

        ax = axes[row, 1]
        rows = [r for r in round_rows if r["scenario"] == scenario]
        rounds = cfg["test_rounds"]
        gru = [[r["test_error"] for r in rows if r["rounds"] == n
                and r["decoder"] == "CNN+GRU trained on 5 rounds"] for n in rounds]
        ax.fill_between(rounds, [min(e) for e in gru], [max(e) for e in gru],
                        color="#17becf", alpha=0.25, lw=0)
        ax.plot(rounds, [np.mean(e) for e in gru], "o-", color="#17becf", lw=2, ms=5,
                label="CNN+GRU trained on 5 rounds only")
        for name, (color, style) in B_STYLE.items():
            sub = [r for r in rows if r["decoder"] == name]
            if sub:
                ax.plot([r["rounds"] for r in sub], [r["test_error"] for r in sub], style,
                        color=color, lw=1.3, ms=4, label=name)
        ax.axvline(5, color="#999999", lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.set_xticks(rounds)
        ax.set_xlabel("Syndrome rounds at test time")
        ax.set_ylabel("Test logical error rate")
        ax.set_title(f"B. Round generalization: {scenario.lower()}", fontsize=11)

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
    cfg = QUICK if args.quick else FULL
    out = args.out or ("results_structured_quick" if args.quick
                       else os.path.join("results", "structured"))
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    result = run(cfg, out, lambda m: print(f"[{time.time() - t0:7.1f}s] {m}", flush=True),
                 quick=args.quick)
    print(f"saved results to {out}/")
    return result


if __name__ == "__main__":
    main()
