"""Machine-learning study of the decoders: data needs, model choice, robustness.

Setting: distance-5 repetition code with 5 syndrome rounds (20 syndrome bits),
p = 0.04. This is where the main experiment found the neural network starting
to matter: the lookup table no longer sees every syndrome history in training.
Two noise scenarios: independent noise (where matching's assumptions hold) and
correlated crosstalk (where they don't).

Three questions, answered with standard ML practice: a training pool, a
separate validation set for choosing hyperparameters, and a test set that is
used only for the final numbers.

  1. Hyperparameter search. For each model family (neural network, logistic
     regression, gradient-boosted trees) try a small grid, train on 20,000
     shots, and pick the setting with the lowest validation error.
  2. Learning curves. Train every decoder on 500 ... 100,000 shots and
     measure the test error. How much data does each one need?
  3. Noise drift. Real chips drift. Train at one physical error rate, test
     at another, and compare with a decoder trained at the test rate.

Steps 1 and 2 are repeated for three forms of the decoder input (see
`qchip.decoders.syndrome_features`): the raw syndrome history, detection
events (where a check changed from the previous round, which is what
PyMatching works on), and both side by side. Each form gets its own
hyperparameter search, so no form inherits settings tuned for another. The
drift test uses the raw form only.

Minimum-weight (last round only) and PyMatching need no training and are
shown as reference lines.

Writes hyperparams.csv, learning_curves.csv (raw input; read by the demo
page), input_forms.csv (learning curves for every input form), drift.csv,
ml_study.png and input_forms.png to --out (default results/ml_study/).

Usage:  python scripts/ml_study.py            # about 11 minutes
        python scripts/ml_study.py --quick    # small smoke run (~30 s)
"""

import argparse
import csv
import functools
import os
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from qchip import StatevectorSimulator                                     # noqa: E402
from qchip.repetition import RepetitionCode                                 # noqa: E402
from qchip.decoders import (                                                # noqa: E402
    MinWeightDecoder, LookupDecoder, NeuralDecoder, ClassifierDecoder,
    FeatureDecoder, INPUT_FORMS, optimal_flip, logical_failures,
)
from qchip.decoders import MatchingDecoder                                   # noqa: E402
from run_experiment import simulate, scenarios, batch_size, HAVE_PYMATCHING  # noqa: E402

D, ROUNDS, P = 5, 5, 0.04
SCENARIOS = ["Independent noise", "Correlated crosstalk"]

FULL = dict(
    train_sizes=[500, 1000, 2000, 5000, 10000, 20000, 50000, 100000],
    search_train=20000, n_val=20000, n_test=40000, inputs=list(INPUT_FORMS),
    drift_ps=[0.02, 0.04, 0.08], drift_train=20000, drift_test=20000,
    grids={
        "Neural network": [{"hidden": h, "alpha": a}
                           for h in [(32, 32), (64, 64), (128, 128)]
                           for a in [1e-4, 1e-3, 1e-2]],
        "Logistic regression": [{"C": c} for c in [0.01, 0.1, 1.0, 10.0]],
        "Gradient boosting": [{"learning_rate": lr, "max_leaf_nodes": m}
                              for lr in [0.05, 0.1, 0.2] for m in [15, 31]],
    },
)
QUICK = dict(
    train_sizes=[500, 2000], search_train=2000, n_val=1000, n_test=2000,
    inputs=list(INPUT_FORMS),
    drift_ps=[0.02, 0.08], drift_train=1000, drift_test=1000,
    grids={
        "Neural network": [{"hidden": (32, 32), "alpha": 1e-4}],
        "Logistic regression": [{"C": 1.0}],
        "Gradient boosting": [{"learning_rate": 0.1, "max_leaf_nodes": 15}],
    },
)


# ----------------------------------------------------------------- helpers
def make_model(family, params, form="raw"):
    """A fresh, untrained decoder of the given family and hyperparameters,
    fed the syndrome history in the given input form."""
    if family == "Neural network":
        model = NeuralDecoder(hidden=params["hidden"], alpha=params["alpha"])
    elif family == "Logistic regression":
        model = ClassifierDecoder(LogisticRegression(C=params["C"], max_iter=2000), family)
    elif family == "Gradient boosting":
        model = ClassifierDecoder(HistGradientBoostingClassifier(
            learning_rate=params["learning_rate"], max_leaf_nodes=params["max_leaf_nodes"],
            max_iter=300, random_state=0), family)
    else:
        raise ValueError(family)
    return FeatureDecoder(model, ROUNDS, D - 1, form)


def describe(params):
    return ", ".join(f"{k}={v}" for k, v in params.items())


class Dataset:
    """A set of shots: syndrome history (decoder input), labels, and what is
    needed to score a decoder (data bits, true logical value)."""

    def __init__(self, code, data, syn, logical):
        self.code = code
        self.data, self.syn, self.logical = data, syn, logical
        self.labels = optimal_flip(data, logical, code.last_round(syn))

    @classmethod
    def simulate(cls, sim, code, noise, shots, seed):
        return cls(code, *simulate(sim, code, noise, shots, seed))

    def head(self, n):
        """The first n shots (shots are already in random order)."""
        return Dataset(self.code, self.data[:n], self.syn[:n], self.logical[:n])

    def error(self, decoder):
        """Logical error rate of a (trained) decoder on these shots."""
        flips = decoder.predict_flip(self.syn)
        return float(logical_failures(self.data, self.logical,
                                      self.code.last_round(self.syn), flips).mean())


def reference_decoders(code):
    refs = [MinWeightDecoder(code.n_checks)]
    if HAVE_PYMATCHING:
        refs.append(MatchingDecoder(code.d, code.rounds))
    return refs


# --------------------------------------------------------------- the study
def run(cfg, out, log):
    code = RepetitionCode(D, rounds=ROUNDS)
    sim = StatevectorSimulator(max_batch=batch_size(code.n_qubits))
    noise_for = scenarios(code)
    hyper_rows, form_rows, drift_rows = [], [], []

    for s_idx, scenario in enumerate(SCENARIOS):
        make_noise = noise_for[scenario]
        seed0 = 50000 + 1000 * s_idx
        log(f"== {scenario}, p={P}: simulating pool, validation and test sets")
        pool = Dataset.simulate(sim, code, make_noise(P), max(cfg["train_sizes"]), seed0 + 1)
        val = Dataset.simulate(sim, code, make_noise(P), cfg["n_val"], seed0 + 2)
        test = Dataset.simulate(sim, code, make_noise(P), cfg["n_test"], seed0 + 3)

        # 1. Hyperparameter search on the validation set, per input form -----
        search_set = pool.head(cfg["search_train"])
        best = {}                                   # (family, form) -> params
        for form in cfg["inputs"]:
            for family, grid in cfg["grids"].items():
                scored = []
                for params in grid:
                    dec = make_model(family, params, form).fit(search_set.syn,
                                                               search_set.labels)
                    scored.append((val.error(dec), params))
                    log(f"   search {family:20s} {form:6s} {describe(params):35s} "
                        f"val={scored[-1][0]:.5f}")
                best_err, best_params = min(scored, key=lambda t: t[0])
                best[family, form] = best_params
                for err, params in scored:
                    hyper_rows.append({"scenario": scenario, "model": family,
                                       "input": form, "params": describe(params),
                                       "val_error": err,
                                       "selected": params is best_params})

        # 2. Learning curves on the test set ---------------------------------
        # (name, input form) -> factory. The lookup table and the default
        # network use the raw form only (a lookup table cannot gain from a
        # one-to-one change of input; see tests/test_rounds.py).
        learners = {("Learned lookup table", "raw"): lambda: LookupDecoder(code.n_checks),
                    ("Neural network (default)", "raw"): lambda: NeuralDecoder()}
        for (family, form), params in best.items():
            learners[f"{family} (tuned)", form] = functools.partial(
                make_model, family, params, form)
        for n in cfg["train_sizes"]:
            train = pool.head(n)
            for (name, form), factory in learners.items():
                err = test.error(factory().fit(train.syn, train.labels))
                form_rows.append({"scenario": scenario, "decoder": name, "input": form,
                                  "train_size": n, "test_error": err})
            log(f"   n={n:6d}  " + "  ".join(
                f"{SHORT[r['decoder']]}/{r['input']}={r['test_error']:.4f}"
                for r in form_rows[-len(learners):]))
        for ref in reference_decoders(code):
            err = test.error(ref)
            form_rows.append({"scenario": scenario, "decoder": ref.name, "input": "",
                              "train_size": 0, "test_error": err})
            log(f"   reference {ref.name}: {err:.5f}")

        # 3. Noise drift: train at p_train, test at p_test --------------------
        drift_tests = {p: Dataset.simulate(sim, code, make_noise(p), cfg["drift_test"],
                                  seed0 + 100 + i)
                       for i, p in enumerate(cfg["drift_ps"])}
        for i, p_train in enumerate(cfg["drift_ps"]):
            train = Dataset.simulate(sim, code, make_noise(p_train), cfg["drift_train"],
                            seed0 + 200 + i)
            trained = {"Learned lookup table": LookupDecoder(code.n_checks),
                       "Neural network (tuned)": make_model(
                           "Neural network", best["Neural network", "raw"])}
            for dec in trained.values():
                dec.fit(train.syn, train.labels)
            for p_test, tset in drift_tests.items():
                for name, dec in trained.items():
                    drift_rows.append({"scenario": scenario, "decoder": name,
                                       "p_train": p_train, "p_test": p_test,
                                       "test_error": tset.error(dec)})
            log(f"   drift: trained at p={p_train}")
        for p_test, tset in drift_tests.items():
            for ref in reference_decoders(code):
                drift_rows.append({"scenario": scenario, "decoder": ref.name,
                                   "p_train": "", "p_test": p_test,
                                   "test_error": tset.error(ref)})

    # The raw-input curves keep the original learning_curves.csv format.
    curve_rows = [{k: v for k, v in r.items() if k != "input"}
                  for r in form_rows if r["input"] in ("raw", "")]
    write_csv(os.path.join(out, "hyperparams.csv"), hyper_rows)
    write_csv(os.path.join(out, "learning_curves.csv"), curve_rows)
    write_csv(os.path.join(out, "input_forms.csv"), form_rows)
    write_csv(os.path.join(out, "drift.csv"), drift_rows)
    plot(curve_rows, drift_rows, cfg, os.path.join(out, "ml_study.png"))
    plot_forms(form_rows, cfg, os.path.join(out, "input_forms.png"))
    return hyper_rows, curve_rows, drift_rows, form_rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


# Short names for progress output.
SHORT = {
    "Learned lookup table": "lookup",
    "Neural network (default)": "nn-default",
    "Neural network (tuned)": "nn-tuned",
    "Logistic regression (tuned)": "logistic",
    "Gradient boosting (tuned)": "boosting",
}


# ------------------------------------------------------------------ figure
COLORS = {
    "Learned lookup table": "#2ca02c",
    "Neural network (default)": "#ff9896",
    "Neural network (tuned)": "#d62728",
    "Logistic regression (tuned)": "#9467bd",
    "Gradient boosting (tuned)": "#8c564b",
    "Minimum-weight": "#1f77b4",
    "Matching (PyMatching)": "#ff7f0e",
}


def plot(curve_rows, drift_rows, cfg, path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for row, scenario in enumerate(SCENARIOS):
        ax = axes[row, 0]
        rows = [r for r in curve_rows if r["scenario"] == scenario]
        for name in dict.fromkeys(r["decoder"] for r in rows):
            sub = [r for r in rows if r["decoder"] == name]
            color = COLORS.get(name, "#333333")
            if sub[0]["train_size"] == 0:                     # needs no training
                ax.axhline(sub[0]["test_error"], color=color, ls="--", lw=1.3, label=name)
            else:
                ax.plot([r["train_size"] for r in sub], [r["test_error"] for r in sub],
                        "o-", color=color, ms=4, lw=1.6, label=name)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Training shots")
        ax.set_ylabel("Test logical error rate")
        ax.set_title(f"Learning curves: {scenario.lower()}, p={P}, {ROUNDS} rounds",
                     fontsize=11)

        ax = axes[row, 1]
        rows = [r for r in drift_rows if r["scenario"] == scenario]
        ps = cfg["drift_ps"]
        nn = [r for r in rows if r["decoder"] == "Neural network (tuned)"]
        shades = plt.cm.Reds(np.linspace(0.45, 0.95, len(ps)))
        for shade, p_train in zip(shades, ps):
            sub = [r for r in nn if r["p_train"] == p_train]
            ax.plot([r["p_test"] for r in sub], [r["test_error"] for r in sub], "o-",
                    color=shade, lw=1.6, label=f"Neural network trained at p={p_train}")
        for ref in ("Matching (PyMatching)", "Minimum-weight"):
            sub = [r for r in rows if r["decoder"] == ref]
            if sub:
                ax.plot([r["p_test"] for r in sub], [r["test_error"] for r in sub], "s--",
                        color=COLORS[ref], lw=1.2, ms=4, label=f"{ref} (no training)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Physical error rate at test time")
        ax.set_ylabel("Test logical error rate")
        ax.set_title(f"Noise drift: {scenario.lower()}", fontsize=11)

    for ax in axes.flat:
        ax.grid(True, which="both", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


FORM_STYLE = {"raw": ("o-", "raw syndrome history"),
              "events": ("s--", "detection events"),
              "both": ("^:", "both")}


def plot_forms(form_rows, cfg, path):
    """One panel per (scenario, model family): test error vs training shots,
    one line per input form, with PyMatching as the reference."""
    families = list(cfg["grids"])
    fig, axes = plt.subplots(len(SCENARIOS), len(families),
                             figsize=(4.6 * len(families), 4 * len(SCENARIOS)),
                             sharex=True, squeeze=False)
    for row, scenario in enumerate(SCENARIOS):
        rows = [r for r in form_rows if r["scenario"] == scenario]
        for col, family in enumerate(families):
            ax = axes[row, col]
            name = f"{family} (tuned)"
            color = COLORS[name]
            for form in cfg["inputs"]:
                sub = [r for r in rows if r["decoder"] == name and r["input"] == form]
                style, label = FORM_STYLE[form]
                ax.plot([r["train_size"] for r in sub], [r["test_error"] for r in sub],
                        style, color=color, ms=4, lw=1.5, label=label)
            for ref in ("Matching (PyMatching)", "Minimum-weight"):
                sub = [r for r in rows if r["decoder"] == ref]
                if sub:
                    ax.axhline(sub[0]["test_error"], color=COLORS[ref], ls="--", lw=1.1,
                               label=f"{ref} (no training)")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{family}: {scenario.lower()}", fontsize=10)
            if row == len(SCENARIOS) - 1:
                ax.set_xlabel("Training shots")
            if col == 0:
                ax.set_ylabel("Test logical error rate")
            ax.grid(True, which="both", alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(fontsize=7, frameon=False)
    fig.suptitle(f"Does the input form matter? d={D}, {ROUNDS} rounds, p={P}", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small smoke run")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    cfg = QUICK if args.quick else FULL
    out = args.out or ("results_ml_quick" if args.quick else os.path.join("results", "ml_study"))
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    result = run(cfg, out, lambda msg: print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True))
    print(f"saved results to {out}/")
    return result


if __name__ == "__main__":
    main()
