"""Which decoder is best on a real chip: matching or the CNN+GRU?

Decodes Google's distance-25 repetition-code run (qchip/hardware.py), cut into
five distance-5 windows. The design and the predictions were written down and
committed first: see HARDWARE_PLAN.md.

Every decoder sees the same training shots (the first 300,000 of the run).
Every choice is made on validation shots (the next 100,000). The test shots
(the last 100,000) are only opened by the last stage.

  tune    CNN+GRU settings: three candidates, trained on 100,000 shots each.
          The one with the lowest validation error, averaged over the windows,
          is used everywhere.
  train   The CNN+GRU on 1,000 ... 300,000 shots, and once more on all of them
          with the three bursts of errors left out.
  test    Fits matching (seconds), picks its version on validation shots, then
          runs everything on the test shots once.

Training takes hours, so each trained network is saved to --models as it
finishes, and running a stage again skips what is already there.

Matching comes in four versions: every link costs the same; weights estimated
from the training syndromes with ordinary (near) links only; the same with the
outer-qubit fix (`estimate_dem`); and every link found. Google's own weights
are a reference, not a rival: they were estimated from the whole run, test
shots included. Edge labels (`learn_flips`) are left out: they are read off
shots with one or two detection events, and these have more than twenty.

Writes tuning.csv, accuracy.csv, paired.csv, blocks.csv, summary.json and
decoding.png to --out (default results/hardware_decoding/).

Usage:  python scripts/hardware_study.py tune
        python scripts/hardware_study.py train
        python scripts/hardware_study.py test
        python scripts/hardware_study.py all --quick    # smoke run, no test shots
"""

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from qchip.decoders import MatchingDecoder                                  # noqa: E402
from qchip.dem import WeightedMatchingDecoder, estimate_dem                 # noqa: E402
from qchip.hardware import (                                                # noqa: E402
    BLOCK, DEFAULT_FOLDER, SPLIT, cut_dem, load_run, read_dem, window,
)

D, N_CHECKS, LAYERS = 5, 4, 51
STARTS = [0, 5, 10, 15, 20]
NOISE_SUMMARY = os.path.join(HERE, "..", "results", "hardware", "summary.json")
FULL = dict(split=SPLIT, sizes=[1000, 3000, 10000, 30000, 100000, 300000], seeds=[0, 1, 2],
            seeds_largest=[0, 1, 2], tune_size=100000, max_epochs=2000, min_steps=1500,
            grid=[(32, 64, 1e-3), (32, 64, 3e-3), (64, 128, 1e-3)])
QUICK = dict(split={"train": slice(0, 3000), "validation": slice(300_000, 305_000),
                    "test": slice(305_000, 315_000)},      # validation shots, not test shots
             sizes=[300, 1000], seeds=[0, 1], seeds_largest=[0, 1], tune_size=300, max_epochs=2,
             min_steps=1, grid=[(8, 8, 1e-3), (8, 8, 3e-3)])

EQUAL, GOOGLE, NET = "Matching, equal weights", "Matching, Google's weights", "CNN+GRU"
VERSIONS = {"Matching, estimated weights": dict(near_only=True, outer_from_inner=True),
            "Matching, estimated, no outer-qubit fix": dict(near_only=True),
            "Matching, estimated, every link": dict()}
ALL_SHOTS, NO_BURSTS = "all shots", "bursts left out"


def training_shots(cfg, size, seed, bursts=ALL_SHOTS):
    """Which training shots to use: `size` of them, in an order fixed by the
    seed, so a smaller set is always part of a larger one."""
    n = cfg["split"]["train"].stop
    order = np.random.default_rng(1000 + seed).permutation(n)[:size]
    if bursts == NO_BURSTS:
        with open(NOISE_SUMMARY) as f:                 # found on training shots only
            for first, end in json.load(f)["bursts"]:
                order = order[(order < first) | (order >= end)]
    return order


# ------------------------------------------------------- training the networks
def job_name(job):
    channels, hidden, lr = job["params"]
    tail = "_nobursts" if job["bursts"] == NO_BURSTS else ""
    return f"w{job['start']}_n{job['size']}_s{job['seed']}_c{channels}_h{hidden}_lr{lr:g}{tail}"


def make_job(start, size, seed, params, bursts=ALL_SHOTS):
    return dict(start=start, size=size, seed=seed, params=tuple(params), bursts=bursts)


def patience(cfg, size):
    """Epochs to wait for an improvement. At first the loss hardly moves (about
    1,000 steps at 30,000 shots), and with few shots an epoch is only a few steps, so
    a fixed patience of 10 epochs would give up before learning starts."""
    steps = max(1, int(np.ceil(0.9 * size / 256)))
    return max(10, int(np.ceil(cfg["min_steps"] / steps)))


def train_one(cfg, job, data, models, threads):
    """Train one network and save it. Runs in its own process."""
    import torch
    from qchip.torch_decoder import TorchDecoder
    torch.set_num_threads(threads)
    t0 = time.time()
    x, y = window(load_run(data, cfg["split"]["train"]), job["start"])
    pick = training_shots(cfg, job["size"], job["seed"], job["bursts"])
    channels, hidden, lr = job["params"]
    dec = TorchDecoder(N_CHECKS, channels=channels, hidden=hidden, lr=lr, seed=job["seed"],
                       max_epochs=cfg["max_epochs"], patience=patience(cfg, job["size"]))
    dec.fit(x[pick], y[pick])
    del x, y
    v, truth = window(load_run(data, cfg["split"]["validation"]), job["start"])
    result = dict(job, validation_error=float((dec.predict_flip(v) != truth).mean()),
                  epochs=dec.epochs_trained, parameters=dec.n_parameters(),
                  seconds=round(time.time() - t0, 1), history=list(dec.history))
    path = os.path.join(models, job_name(job))
    torch.save(dec.model.state_dict(), path + ".pt")
    with open(path + ".json", "w") as f:               # written last: marks the job as done
        json.dump(result, f)
    return result


def load_result(models, job):
    path = os.path.join(models, job_name(job) + ".json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_network(models, job):
    import torch
    from qchip.torch_decoder import SpaceTimeNet, TorchDecoder
    channels, hidden, _ = job["params"]
    dec = TorchDecoder(N_CHECKS, channels=channels, hidden=hidden)
    dec.model = SpaceTimeNet(N_CHECKS, channels, hidden)
    dec.model.load_state_dict(torch.load(os.path.join(models, job_name(job) + ".pt"),
                                         weights_only=True))
    return dec


def train_all(cfg, jobs, data, models, workers, log):
    todo = [j for j in jobs if load_result(models, j) is None]
    log(f"{len(jobs)} networks, {len(jobs) - len(todo)} already trained")
    threads = max(1, (os.cpu_count() or 1) // (workers + 1))
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(train_one, cfg, j, data, models, threads) for j in todo]
        for k, future in enumerate(as_completed(futures), 1):
            r = future.result()
            log(f"  {k}/{len(todo)} {job_name(r)}: validation error "
                f"{r['validation_error']:.4f}, {r['epochs']} epochs, {r['seconds']:.0f} s")


def tuning_jobs(cfg):
    return [make_job(w, cfg["tune_size"], 0, p) for p in cfg["grid"] for w in STARTS]


def choose_settings(cfg, models, out):
    """Lowest validation error averaged over the windows."""
    rows = []
    for params in cfg["grid"]:
        results = [load_result(models, make_job(w, cfg["tune_size"], 0, params)) for w in STARTS]
        if None in results:
            raise SystemExit("run the tune stage first")
        rows.append({"channels": params[0], "hidden": params[1], "lr": params[2],
                     "parameters": results[0]["parameters"],
                     "validation_error": float(np.mean([r["validation_error"] for r in results])),
                     **{f"window_{w}": r["validation_error"] for w, r in zip(STARTS, results)}})
    best = int(np.argmin([r["validation_error"] for r in rows]))
    for k, r in enumerate(rows):
        r["selected"] = k == best
    write_csv(os.path.join(out, "tuning.csv"), rows)
    return tuple(cfg["grid"][best])


def main_jobs(cfg, params):
    """Smallest first, all windows at one size before the next, so a stopped
    run still leaves a usable part."""
    largest, jobs = max(cfg["sizes"]), []
    for size in cfg["sizes"]:
        for seed in cfg["seeds_largest"] if size == largest else cfg["seeds"]:
            jobs += [make_job(w, size, seed, params) for w in STARTS]
    return jobs + [make_job(w, largest, 0, params, NO_BURSTS) for w in STARTS]


# ------------------------------------------------------------ the comparison
def compare(a, b):
    """Error rate a - b, with standard errors, from arrays (shots, windows) of
    1 = wrong (or a fraction, averaged over training seeds). The five windows
    of a shot are not independent, so each shot counts once. The second
    standard error treats each block of 5,000 shots as one measurement, which
    also allows for the chip changing between blocks."""
    diff = (np.asarray(a, dtype=float) - b).reshape(len(a), -1).mean(axis=1)
    blocks = diff[:len(diff) // BLOCK * BLOCK].reshape(-1, BLOCK).mean(axis=1)
    by_block = blocks.std(ddof=1) / np.sqrt(len(blocks)) if len(blocks) > 1 else float("nan")
    return float(diff.mean()), float(diff.std() / np.sqrt(len(diff))), float(by_block), blocks


def google_predictions(faults, start, history, first_shot):
    """Google gives two sets of weights: one estimated from even shots, for use
    on odd ones, and the other way round."""
    out = np.empty(len(history), dtype=np.int8)
    for parity, dem in enumerate(faults):              # dem for even shots, then for odd
        mine = (np.arange(len(history)) + first_shot) % 2 == parity
        dec = WeightedMatchingDecoder(LAYERS, N_CHECKS, cut_dem(dem, 24, start, D))
        out[mine] = dec.predict_flip(history[mine])
    return out


def test_stage(cfg, params, data, models, out, log):
    train = load_run(data, cfg["split"]["train"])
    google = [read_dem(os.path.join(data, f"pij_from_{n}.dem"), train.layout)
              for n in ("odd_for_even", "even_for_odd")]
    jobs = main_jobs(cfg, params)
    if any(load_result(models, j) is None for j in jobs):
        raise SystemExit("run the train stage first")
    held = {"validation": load_run(data, cfg["split"]["validation"])}
    largest = max(cfg["sizes"])

    # Fit everything before the test shots are read.
    decoders = {}                           # (name, size, seed, bursts) -> one decoder per window
    for k, start in enumerate(STARTS):
        x, _ = window(train, start)
        def add(key, dec):
            decoders.setdefault(key, []).append(dec)
        add((EQUAL, 0, 0, ALL_SHOTS), MatchingDecoder(D, LAYERS))
        for name, how in VERSIONS.items():
            for size in cfg["sizes"]:              # the largest set is every shot: one fit
                for seed in [0] if size == largest else cfg["seeds"]:
                    for bursts in (ALL_SHOTS, NO_BURSTS) if size == largest else (ALL_SHOTS,):
                        pick = training_shots(cfg, size, seed, bursts)
                        dem = estimate_dem(x[pick], LAYERS, N_CHECKS, **how)
                        add((name, size, seed, bursts),
                            WeightedMatchingDecoder(LAYERS, N_CHECKS, dem))
        for job in jobs:
            if job["start"] == start:
                add((NET, job["size"], job["seed"], job["bursts"]), load_network(models, job))
        log(f"window {start}: all decoders ready")

    rows, wrong = [], {}
    for which in ("validation", "test"):
        if which == "test":
            scores = {name: np.mean([r["error"] for r in rows if r["decoder"] == name
                                     and r["train_size"] == largest and r["bursts"] == ALL_SHOTS])
                      for name in VERSIONS}
            best_matching = min(scores, key=scores.get)
            log(f"matching version chosen on validation shots: {best_matching}")
            log("opening the test shots")
            held[which] = load_run(data, cfg["split"][which])
        run = held.pop(which)
        first = cfg["split"][which].start
        cut = [window(run, w) for w in STARTS]
        everyone = dict(decoders)
        everyone[GOOGLE, 0, 0, ALL_SHOTS] = None
        for key, decs in everyone.items():
            name, size, seed, bursts = key
            miss = np.stack([
                (google_predictions(google, w, x, first) if decs is None
                 else decs[k].predict_flip(x)) != y
                for k, (w, (x, y)) in enumerate(zip(STARTS, cut))], axis=1)
            if which == "test":
                wrong[key] = miss
            for k, w in enumerate(STARTS):
                rows.append({"shots": which, "decoder": name, "train_size": size, "seed": seed,
                             "bursts": bursts, "window": w, "error": float(miss[:, k].mean())})
        log(f"{which} shots decoded")

    def pooled(name, size, bursts=ALL_SHOTS):
        """Wrong or not per shot and window, averaged over training seeds."""
        return np.mean([m for (n, s, _, b), m in wrong.items()
                        if (n, s, b) == (name, size, bursts)], axis=0)

    pairs, blocks = [], []
    def add_pair(label, a, b, size, bursts=ALL_SHOTS):
        for w in ["all"] + STARTS:
            cols = slice(None) if w == "all" else [STARTS.index(w)]
            gap, se, by_block, per_block = compare(a[:, cols], b[:, cols])
            pairs.append({"comparison": label, "train_size": size, "bursts": bursts, "window": w,
                          "error_a": float(a[:, cols].mean()), "error_b": float(b[:, cols].mean()),
                          "a_minus_b": gap, "standard_error": se, "block_standard_error": by_block})
            if w == "all" and size == largest and bursts == ALL_SHOTS:
                blocks.extend({"comparison": label, "block": k, "a_minus_b": float(g)}
                              for k, g in enumerate(per_block))
    equal, reference = wrong[EQUAL, 0, 0, ALL_SHOTS], wrong[GOOGLE, 0, 0, ALL_SHOTS]
    for size in cfg["sizes"]:
        net, matching = pooled(NET, size), pooled(best_matching, size)
        add_pair(f"{NET} - {best_matching}", net, matching, size)
        add_pair(f"{best_matching} - {EQUAL}", matching, equal, size)
        add_pair(f"{best_matching} - {GOOGLE}", matching, reference, size)
        add_pair(f"{NET} - {EQUAL}", net, equal, size)
    add_pair(f"{NET} - {best_matching}", pooled(NET, largest, NO_BURSTS),
             pooled(best_matching, largest, NO_BURSTS), largest, NO_BURSTS)

    write_csv(os.path.join(out, "accuracy.csv"), rows)
    write_csv(os.path.join(out, "paired.csv"), pairs)
    write_csv(os.path.join(out, "blocks.csv"), blocks)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump({"network": dict(zip(("channels", "hidden", "lr"), params)),
                   "matching_version": best_matching,
                   "validation_error_of_each_version": scores,
                   "test_shots": len(equal), "windows": STARTS}, f, indent=1)
    plot(rows, pairs, blocks, best_matching, cfg, os.path.join(out, "decoding.png"))
    for r in pairs:
        if r["window"] == "all":
            log(f"{r['train_size']:7d} {r['comparison']} ({r['bursts']}): {r['error_a']:.4f} - "
                f"{r['error_b']:.4f} = {r['a_minus_b']:+.4f} "
                f"+- {r['standard_error']:.4f} (blocks {r['block_standard_error']:.4f})")
    return rows, pairs


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# -------------------------------------------------------------------- figure
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE = "#257de0", "#f47230"


def plot(rows, pairs, blocks, best_matching, cfg, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#c2c2c2"})
    largest = max(cfg["sizes"])
    test = [r for r in rows if r["shots"] == "test" and r["bursts"] == ALL_SHOTS]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16, 4.9))

    def by_seed(name, size):                           # mean over windows, one value per seed
        seeds = sorted({r["seed"] for r in test if r["decoder"] == name and r["train_size"] == size})
        return [100 * np.mean([r["error"] for r in test if r["decoder"] == name
                               and r["train_size"] == size and r["seed"] == s]) for s in seeds]
    for name, color in ((best_matching, BLUE), (NET, ORANGE)):
        values = [by_seed(name, n) for n in cfg["sizes"]]
        a.fill_between(cfg["sizes"], [min(v) for v in values], [max(v) for v in values],
                       color=color, alpha=0.2, lw=0)
        a.plot(cfg["sizes"], [np.mean(v) for v in values], "o-", color=color, lw=2, ms=6,
               mec="white", mew=0.8, label=name)
    for name, style in ((EQUAL, "--"), (GOOGLE, ":")):
        a.axhline(by_seed(name, 0)[0], color=MUTED, ls=style, lw=1.4, label=name)
    a.set(xscale="log", ylim=(0, None), xlabel="Training shots", ylabel="Shots decoded wrongly (%)",
          title="A. Error against training data")

    label = f"{NET} - {best_matching}"
    sub = [r for r in pairs if r["comparison"] == label and r["train_size"] == largest
           and r["bursts"] == ALL_SHOTS]
    names = ["All" if r["window"] == "all" else f"{r['window']}-{r['window'] + D - 1}" for r in sub]
    b.axhline(0, color="#999999", lw=1)
    b.errorbar(names, [100 * r["a_minus_b"] for r in sub],
               yerr=[300 * r["standard_error"] for r in sub], fmt="o", color=ORANGE, ms=7,
               capsize=4, lw=2)
    b.set(xlabel="Data qubits in the window", ylabel="Network minus matching (points)",
          title=f"B. Gap by window, {largest:,} shots (bars: 3 s.e.)")

    gaps = [100 * r["a_minus_b"] for r in blocks if r["comparison"] == label]
    c.axhline(0, color="#999999", lw=1)
    c.plot(range(1, len(gaps) + 1), gaps, "o-", color=ORANGE, lw=1.5, ms=6, mec="white", mew=0.8)
    c.set(xlabel="Test block (5,000 shots each, in time order)",
          ylabel="Network minus matching (points)", title="C. The same gap over time",
          xticks=[k for k in (1, 5, 10, 15, 20) if k <= max(len(gaps), 1)])
    for ax in (a, b, c):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in (b, c):                                  # above the line: matching is better
        low, high = ax.get_ylim()
        room = 0.1 * (high - low)                      # for the two labels
        ax.set_ylim(min(low, 0) - room, max(high, 0) + room)
        ax.text(0.99, 0.98, "matching better", transform=ax.transAxes, ha="right", va="top",
                color=MUTED, fontsize=9)
        ax.text(0.99, 0.02, "network better", transform=ax.transAxes, ha="right", va="bottom",
                color=MUTED, fontsize=9)
    a.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["tune", "train", "test", "all"])
    parser.add_argument("--quick", action="store_true", help="smoke run; reads no test shots")
    parser.add_argument("--data", default=DEFAULT_FOLDER)
    parser.add_argument("--models", default=None, help="where trained networks are kept")
    parser.add_argument("--out", default=None)
    parser.add_argument("--workers", type=int, default=5, help="networks trained at once")
    args = parser.parse_args(argv)
    cfg = QUICK if args.quick else FULL
    out = args.out or ("results_hardware_quick" if args.quick
                       else os.path.join("results", "hardware_decoding"))
    models = args.models or os.path.join(os.path.expanduser("~"), "qchip-data",
                                         "models_quick" if args.quick else "models")
    os.makedirs(out, exist_ok=True)
    os.makedirs(models, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)
    if args.stage in ("tune", "all"):
        train_all(cfg, tuning_jobs(cfg), args.data, models, args.workers, log)
    params = choose_settings(cfg, models, out)
    log(f"network settings (channels, hidden, learning rate): {params}")
    if args.stage in ("train", "all"):
        train_all(cfg, main_jobs(cfg, params), args.data, models, args.workers, log)
    if args.stage in ("test", "all"):
        return test_stage(cfg, params, args.data, models, out, log)


if __name__ == "__main__":
    main()
