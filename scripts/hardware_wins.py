"""Why does the network beat matching on data qubits 0-9 of the real chip?

The question, the tests and the predictions were committed first: see "Why does
the network win on data qubits 0-9?" in HARDWARE_PLAN.md. Nothing is trained
here. It uses the three 300,000-shot networks per window that
scripts/hardware_study.py saved.

  1. Where the wins come from: the share of the network's lead that comes from
     shots with a *streak*, one check firing 8 or more rounds in a row.
  2. The same split in the windows matching wins.
  3. Matching again, with the flip rates of the outer data qubits measured
     using the checks just outside the window, instead of assumed.

Writes split.csv, weights.csv and summary.json to --out (default
results/hardware_wins/). Decoded shots are kept in --cache, so the numbers can
be worked out again without decoding.

Usage:  python scripts/hardware_wins.py --shots validation    # trial run
        python scripts/hardware_wins.py --shots test
        python scripts/hardware_wins.py --shots made-up       # checks test 3's code
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

from hardware_study import (                                                # noqa: E402
    D, FULL, LAYERS, N_CHECKS, STARTS, VERSIONS, load_network, make_job, write_csv,
)
from qchip.dem import (                                                     # noqa: E402
    Fault, WeightedMatchingDecoder, edge_probabilities, estimate_dem, sample_dem,
)
from qchip.hardware import DEFAULT_FOLDER, SPLIT, load_run, read_dem, window  # noqa: E402

STREAK = 8
MATCHING = "Matching, estimated weights"                # chosen earlier, on validation shots
ASSUMED, SAME, DIAGONAL = "assumed", "measured, same round", "measured, with diagonals"
PARAMS, SIZE, SEEDS = (64, 128, 1e-3), max(FULL["sizes"]), FULL["seeds_largest"]
LEAD_WINDOWS = [0, 5]                                   # where the network wins


def longest_streak(events):
    """(shots, layers, checks) -> longest run of rounds each check fired, (shots, checks)."""
    now = np.zeros((len(events), events.shape[2]), dtype=np.int16)
    best = now.copy()
    for layer in range(events.shape[1]):
        now = (now + 1) * events[:, layer]
        best = np.maximum(best, now)
    return best


def outer_rates(events, inside, outside, diagonals):
    """Flip rate per layer of the data qubit between two neighbouring checks,
    as seen from `inside`: how often it fires that check in that layer. With
    `diagonals`, flips that fire `outside` one layer earlier or later count too."""
    layers = events.shape[1]
    both = np.concatenate([events[:, :, inside], events[:, :, outside]], axis=1)
    pair = np.clip(edge_probabilities(both)[0][:layers, layers:], 0, None)
    rate = np.diag(pair).copy()
    if diagonals:
        for a, b in ((slice(0, -1), slice(1, None)), (slice(1, None), slice(0, -1))):
            index = np.arange(layers)
            p = pair[index[a], index[b]]                # inside at layer a, outside at layer b
            rate[a] = rate[a] * (1 - p) + p * (1 - rate[a])
    return rate


def measured_dem(dem, events, start, diagonals):
    """`dem` for the window at `start`, with measured rates for its two outer
    data qubits. `events` covers the whole chain. The first and last qubit of
    the whole chain have a check on one side only, so they keep their rate."""
    new = {}
    for inside, outside in ((start, start - 1), (start + D - 2, start + D - 1)):
        if 0 <= outside < events.shape[2]:
            rates = outer_rates(events, inside, outside, diagonals)
            for layer, p in enumerate(rates):
                new[(layer * N_CHECKS + inside - start,)] = float(max(p, 1 / (len(events) + 2)))
    return [Fault(f.detectors, f.flip, new.get(f.detectors, f.p)) for f in dem]


def decode_window(start, which, data, models, cache, threads):
    """Decode one window with everything and save who got which shot wrong."""
    import torch
    torch.set_num_threads(threads)
    train = load_run(data, SPLIT["train"])
    x, _ = window(train, start)
    dems = {ASSUMED: estimate_dem(x, LAYERS, N_CHECKS, **VERSIONS[MATCHING])}
    for name, diagonals in ((SAME, False), (DIAGONAL, True)):
        dems[name] = measured_dem(dems[ASSUMED], train.events, start, diagonals)
    del train, x
    run = load_run(data, SPLIT[which])
    x, y = window(run, start)
    events = run.events[:, :, start:start + N_CHECKS]
    out = {"streak": longest_streak(events), "events": events.sum(axis=(1, 2), dtype=np.int32)}
    for name, dem in dems.items():
        out[name] = WeightedMatchingDecoder(LAYERS, N_CHECKS, dem).predict_flip(x) != y
    out["network"] = np.mean([load_network(models, make_job(start, SIZE, s, PARAMS)).predict_flip(x)
                              != y for s in SEEDS], axis=0)
    np.savez_compressed(os.path.join(cache, f"{which}_w{start}.npz"), **out)
    return start


def check_on_made_up_shots(start, data, shots=100_000):
    """Where every fault really is independent, measured outer rates should
    help. Makes up shots of the whole chain from Google's weights and returns
    {rates: (change in error against the assumed rates, standard error)}."""
    layout = load_run(data, slice(0, 1)).layout
    checks = len(layout.checks)
    faults = []
    for f in read_dem(os.path.join(data, "pij_from_odd_for_even.dem"), layout):
        fired = [k % checks for k in f.detectors]
        inside = [c for c in fired if start <= c < start + N_CHECKS]
        first = inside == [start] and (start == 0 or start - 1 in fired)
        faults.append(Fault(f.detectors, int(first), f.p))    # did the window's first qubit flip?

    def made_up(seed):
        events, labels = sample_dem(faults, shots, LAYERS * checks, seed)
        events = events.reshape(shots, LAYERS, checks)
        raw = np.bitwise_xor.accumulate(events[:, :, start:start + N_CHECKS], axis=1)
        return events, raw.reshape(shots, -1), labels
    events, x, _ = made_up(1)
    dems = {ASSUMED: estimate_dem(x, LAYERS, N_CHECKS, **VERSIONS[MATCHING])}
    for name, diagonals in ((SAME, False), (DIAGONAL, True)):
        dems[name] = measured_dem(dems[ASSUMED], events, start, diagonals)
    _, x, y = made_up(2)
    wrong = {name: (WeightedMatchingDecoder(LAYERS, N_CHECKS, dem).predict_flip(x) != y)
             .astype(float) for name, dem in dems.items()}
    return {name: mean_se(wrong[name] - wrong[ASSUMED]) for name in (SAME, DIAGONAL)}


# ------------------------------------------------------------- working it out
def mean_se(v):
    return float(v.mean()), float(v.std() / np.sqrt(len(v)))


def ratio_se(a, b):
    """mean(a) / mean(b) for paired values, with its standard error."""
    r = a.mean() / b.mean()
    return float(r), float((a - r * b).std() / np.sqrt(len(a)) / abs(b.mean()))


def same_events(gap, streak, events):
    """Average gap of shots without a streak, weighted so that they have the
    same numbers of events as the streak shots. Streak shots with no such
    partner are left out of both sides; `covered` is the share that is kept.
    Returns (streak gap, partner gap, difference, its standard error, covered)."""
    kept, rows = [], []
    for n in np.unique(events[streak]):
        a, b = gap[streak & (events == n)], gap[~streak & (events == n)]
        if len(b) >= 10:
            rows.append((len(a), a.mean(), b.mean(), b.var() / len(b)))
            kept.append(a)
    w, a, b, var = np.array(rows).T
    w = w / w.sum()
    kept = np.concatenate(kept)
    se = np.sqrt(kept.var() / len(kept) + (w ** 2 * var).sum())
    return float(w @ a), float(w @ b), float(w @ (a - b)), float(se), len(kept) / streak.sum()


def split_row(start, matching, shots):
    """Tests 1 and 2 for one window. Gaps are network minus matching."""
    gap = shots["network"] - shots[matching]
    streak = shots["streak"].max(axis=1) >= STREAK
    row = {"window": start, "matching_weights": matching, "streak_shots": float(streak.mean())}
    for name, part in (("all", slice(None)), ("streak", streak), ("no_streak", ~streak)):
        row[f"gap_{name}"], row[f"se_{name}"] = mean_se(gap[part])
        row[f"network_{name}"] = float(shots["network"][part].mean())
        row[f"matching_{name}"] = float(shots[matching][part].mean())
    row["share_from_streaks"], row["se_share"] = ratio_se(gap * streak, gap)
    (_, row["gap_partners"], row["streak_minus_partners"], row["se_partners"],
     row["partners_cover"]) = same_events(gap, streak, shots["events"])
    return row


def analyse(cache, which):
    shots = {w: dict(np.load(os.path.join(cache, f"{which}_w{w}.npz"))) for w in STARTS}
    names = (ASSUMED, SAME, DIAGONAL)
    split = [split_row(w, m, shots[w]) for m in names for w in STARTS]
    weights = []
    for w in STARTS:
        for m in (SAME, DIAGONAL):
            better, se = mean_se(shots[w][m].astype(float) - shots[w][ASSUMED])
            new, old = shots[w]["network"] - shots[w][m], shots[w]["network"] - shots[w][ASSUMED]
            left, se_left = ratio_se(new, old)
            weights.append({"window": w, "matching_weights": m, "error": float(shots[w][m].mean()),
                            "error_assumed": float(shots[w][ASSUMED].mean()),
                            "measured_minus_assumed": better, "standard_error": se,
                            "gap_left": left, "se_left": se_left})

    def lead(m):                                        # both winning windows, per shot
        return np.mean([shots[w][m] - shots[w]["network"] for w in LEAD_WINDOWS], axis=0)
    from_streaks = np.mean([(shots[w][ASSUMED] - shots[w]["network"])
                            * (shots[w]["streak"].max(axis=1) >= STREAK)
                            for w in LEAD_WINDOWS], axis=0)
    summary = {"shots": which, "streak_rounds": STREAK, "lead": mean_se(lead(ASSUMED)),
               "share_from_streaks": ratio_se(from_streaks, lead(ASSUMED)),
               "lead_left": {m: ratio_se(lead(m), lead(ASSUMED)) for m in (SAME, DIAGONAL)},
               "error_0_to_9": {m: float(np.mean([shots[w][m].mean() for w in LEAD_WINDOWS]))
                                for m in names}}
    return split, weights, summary


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--shots", choices=["validation", "test", "made-up"], required=True)
    home = os.path.join(os.path.expanduser("~"), "qchip-data")
    parser.add_argument("--data", default=DEFAULT_FOLDER)
    parser.add_argument("--models", default=os.path.join(home, "models"))
    parser.add_argument("--cache", default=os.path.join(home, "wins"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    out = args.out or ("results_wins_validation" if args.shots == "validation"
                       else os.path.join("results", "hardware_wins"))
    os.makedirs(args.cache, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    if args.shots == "made-up":
        with ProcessPoolExecutor(len(STARTS)) as pool:
            found = dict(zip(STARTS, pool.map(check_on_made_up_shots, STARTS,
                                              [args.data] * len(STARTS))))
        with open(os.path.join(out, "made_up.json"), "w") as f:
            json.dump(found, f, indent=1)
        print(json.dumps(found, indent=1))
        return found
    best = None
    if args.shots == "test":                            # the version was picked before this
        errors = analyse(args.cache, "validation")[2]["error_0_to_9"]
        best = min((SAME, DIAGONAL), key=errors.get)
        print(f"judged on: {best} (validation errors {errors})", flush=True)
    todo = [w for w in STARTS
            if not os.path.exists(os.path.join(args.cache, f"{args.shots}_w{w}.npz"))]
    threads = max(1, (os.cpu_count() or 1) // (len(STARTS) + 1))
    with ProcessPoolExecutor(len(STARTS)) as pool:
        for w in pool.map(decode_window, todo, *([v] * len(todo) for v in (
                args.shots, args.data, args.models, args.cache, threads))):
            print(f"[{time.time() - t0:6.1f}s] window {w} decoded", flush=True)
    split, weights, summary = analyse(args.cache, args.shots)
    summary["judged_on"] = best
    write_csv(os.path.join(out, "split.csv"), split)
    write_csv(os.path.join(out, "weights.csv"), weights)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    for r in split:
        print(f"{r['window']:2d} {r['matching_weights']:25s} streak shots {r['streak_shots']:.3f} | gap "
              + " | ".join(f"{n} {100 * r['gap_' + n]:+.2f} ({100 * r['se_' + n]:.2f})"
                           for n in ("all", "streak", "no_streak"))
              + f" | share {r['share_from_streaks']:.2f} ({r['se_share']:.2f})"
              f" | partners {100 * r['gap_partners']:+.2f}, streak minus partners "
              f"{100 * r['streak_minus_partners']:+.2f} ({100 * r['se_partners']:.2f}),"
              f" cover {r['partners_cover']:.3f}")
    for r in weights:
        print(r)
    print(json.dumps(summary, indent=1))
    return split, weights, summary


if __name__ == "__main__":
    main()
