"""Does the pretrained network beat the best fixed decoder on a real chip?

The rules were written first: see "Stage D" in HARDWARE_PLAN.md. The rival adds
up every set of errors that explains the checks (qchip/sweep_decoder.py) instead
of picking the likeliest one, like matching. Three versions of its error rates:

  A  estimated from the checks, as for matching
  B  learned from the checks only, starting from A
  C  learned from the checks and the answers, starting from A

  learn  Learns B and C on the training shots. Finished jobs are skipped, and
         --windows splits the work, so several copies can run side by side.
  test   Picks the settings and the rival on the validation shots, then scores
         everything on the test shots against the networks from
         scripts/hardware_pretrain.py.

Writes accuracy.csv, validation.csv, gaps.csv and summary.json to --out (default
results/hardware_likelihood/).

Usage:  python scripts/hardware_likelihood.py learn
        python scripts/hardware_likelihood.py test
        python scripts/hardware_likelihood.py all --quick     # smoke run, no test shots
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

import hardware_pretrain as hp                                              # noqa: E402
from hardware_study import (                                                # noqa: E402
    LAYERS, N_CHECKS, STARTS, VERSIONS, compare, write_csv,
)
from hardware_wins import MATCHING, STREAK, longest_streak                  # noqa: E402
from qchip.dem import Fault, WeightedMatchingDecoder, estimate_dem          # noqa: E402
from qchip.hardware import DEFAULT_FOLDER, SPLIT, load_run, window          # noqa: E402
from qchip.sweep_decoder import SweepLikelihoodDecoder, learn_rates         # noqa: E402

FULL = dict(split=SPLIT, passes=10, batch=1000, rates=[0.03, 0.01], windows=STARTS)
QUICK = dict(split=dict(hp.QUICK["split"]), passes=1, batch=500, rates=[0.03, 0.01],
             windows=[0, 5])                                # its "test" is validation shots
STARTING = ["unscaled", "scaled"]
VERSION = {"A": "A: estimated", "B": "B: learned from checks",
           "C": "C: learned from checks and answers"}
NETWORK, PLAIN, LEARNED = "network", "matching", "matching, rival's rates"


def starting_dem(train, start, scaled):
    if scaled:
        return hp.made_up_model(train, start)
    return estimate_dem(window(train, start)[0], LAYERS, N_CHECKS, **VERSIONS[MATCHING])


def settings(cfg, version):
    return [(s, None) for s in STARTING] if version == "A" else \
        [(s, r) for s in STARTING for r in cfg["rates"]]


def path_of(folder, version, start, setting):
    return os.path.join(folder, f"{version}_w{start}_{setting[0]}_lr{setting[1]:g}.json")


def learn_stage(cfg, args, log):
    train = load_run(args.data, cfg["split"]["train"])
    for w in args.windows or cfg["windows"]:
        events, answers = hp.window_events(train, w), window(train, w)[1]
        for version in "BC":
            for setting in settings(cfg, version):
                path = path_of(args.models, version, w, setting)
                if os.path.exists(path):
                    continue
                t = time.time()
                dem, history = learn_rates(
                    starting_dem(train, w, setting[0] == "scaled"), LAYERS, N_CHECKS, events,
                    answers if version == "C" else None, rate=setting[1], passes=cfg["passes"],
                    batch=cfg["batch"], device=args.device)
                with open(path + ".part", "w") as f:
                    json.dump({"held_out_loss": history,
                               "faults": [[list(x.detectors), x.flip, x.p] for x in dem]}, f)
                os.replace(path + ".part", path)          # only whole files get the real name
                log(f"{version} window {w} {setting[0]} rate {setting[1]:g}: held-out loss "
                    f"{history[0]:.4f} -> {min(history):.4f}, best pass {int(np.argmin(history))} "
                    f"of {cfg['passes']} ({time.time() - t:.0f} s)")


def load_dem(train, folder, version, start, setting):
    if version == "A":
        return starting_dem(train, start, setting[0] == "scaled")
    with open(path_of(folder, version, start, setting)) as f:
        return [Fault(tuple(d), flip, p) for d, flip, p in json.load(f)["faults"]]


def wrong_with(dem, x, y, device):
    return SweepLikelihoodDecoder(LAYERS, N_CHECKS, dem, device).predict_flip(x) != y


def pick(rows):
    """{version: its best setting}, and the version that is the rival, from
    validation errors: rows of version, start, rate, window, error."""
    scores = {}
    for r in rows:
        scores.setdefault(r["version"], {}).setdefault((r["start"], r["rate"]), []).append(r["error"])
    best = {v: min(s, key=lambda k: np.mean(s[k])) for v, s in scores.items()}
    return best, min(best, key=lambda v: np.mean(scores[v][best[v]]))


def validate(cfg, args, train, log):
    held, rows = load_run(args.data, cfg["split"]["validation"]), []
    for w in cfg["windows"]:
        x, y = window(held, w)
        for version in "ABC":
            for setting in settings(cfg, version):
                dem = load_dem(train, args.models, version, w, setting)
                rows.append({"version": version, "start": setting[0], "rate": setting[1],
                             "window": w, "error": float(wrong_with(dem, x, y, args.device).mean())})
    best, rival = pick(rows)
    for v in best:
        mean = np.mean([r["error"] for r in rows
                        if r["version"] == v and (r["start"], r["rate"]) == best[v]])
        log(f"{VERSION[v]}: {best[v]} chosen, validation error {mean:.5f}")
    log(f"the rival is {VERSION[rival]}")
    return rows, best, rival


def network_wrong(cfg, args, run, w):
    """(shots,): how many of the 3 networks got each shot wrong, as a fraction."""
    x, y = hp.grid(hp.window_events(run, w), args.device), hp.labels(window(run, w)[1], args.device)
    if cfg is QUICK:
        return np.mean([hp.wrong(hp.real_only(hp.QUICK, None, w, s, args.device), x, y)
                        for s in (0, 1)], axis=0)
    rate = hp.chosen_rate(hp.FULL, args.networks, hp.FAKE_REAL)
    return np.mean([hp.wrong(hp.load(hp.path_of(args.networks, hp.FAKE_REAL, w, s, rate),
                                     args.device), x, y) for s in hp.FULL["seeds"]], axis=0)


def test_stage(cfg, args, log):
    train = load_run(args.data, cfg["split"]["train"])
    checks, best, rival = validate(cfg, args, train, log)
    run, miss, streak, rows = load_run(args.data, cfg["split"]["test"]), {}, [], []
    for w in cfg["windows"]:
        x, y = window(run, w)
        events = hp.window_events(run, w).reshape(-1, LAYERS, N_CHECKS)
        streak.append(longest_streak(events).max(axis=1) >= STREAK)
        dems = {v: load_dem(train, args.models, v, w, best[v]) for v in "ABC"}
        found = {NETWORK: network_wrong(cfg, args, run, w),
                 PLAIN: WeightedMatchingDecoder(
                     LAYERS, N_CHECKS, starting_dem(train, w, False)).predict_flip(x) != y}
        found.update({v: wrong_with(dems[v], x, y, args.device) for v in "ABC"})
        usable = [Fault(f.detectors, f.flip, min(f.p, 0.499)) for f in dems[rival]]
        found[LEARNED] = WeightedMatchingDecoder(LAYERS, N_CHECKS, usable).predict_flip(x) != y
        for name, m in found.items():
            miss.setdefault(name, []).append(m.astype(float))
            rows.append({"decoder": name, "window": w, "error": float(m.mean())})
        log(f"window {w} decoded")
    miss = {k: np.stack(v, axis=1) for k, v in miss.items()}
    streak = np.stack(streak, axis=1)

    gaps = []
    pairs = [(NETWORK, rival)] + [(NETWORK, v) for v in "ABC" if v != rival] + \
        [(v, PLAIN) for v in "ABC"] + [(NETWORK, PLAIN), (LEARNED, PLAIN), (NETWORK, LEARNED)]
    for a, b in pairs:
        gap, se, by_block, _ = compare(miss[a], miss[b])
        gaps.append({"a": a, "b": b, "window": "all", "shots": "all", "a_minus_b": gap,
                     "standard_error": se, "block_standard_error": by_block})
        for k, w in enumerate(cfg["windows"]):
            diff = miss[a][:, k] - miss[b][:, k]
            for name, part in (("all", slice(None)), ("streak", streak[:, k]),
                               ("no_streak", ~streak[:, k])):
                d = diff[part]
                gaps.append({"a": a, "b": b, "window": w, "shots": name,
                             "a_minus_b": float(d.mean()) if len(d) else float("nan"),
                             "standard_error": float(d.std() / np.sqrt(len(d))) if len(d)
                             else float("nan"), "block_standard_error": ""})
    gap, se = gaps[0]["a_minus_b"], gaps[0]["standard_error"]
    verdict = "tie" if abs(gap) <= 3 * se else "network wins" if gap < 0 else "rival wins"
    summary = {"verdict": verdict, "rival": VERSION[rival],
               "settings": {v: list(best[v]) for v in best},
               "errors": {k: float(v.mean()) for k, v in miss.items()}}
    write_csv(os.path.join(args.out, "validation.csv"), checks)
    write_csv(os.path.join(args.out, "accuracy.csv"), rows)
    write_csv(os.path.join(args.out, "gaps.csv"), gaps)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    log(json.dumps(summary, indent=1))
    for g in gaps:
        log(f"{g['a']} - {g['b']}, window {g['window']}, {g['shots']}: "
            f"{100 * g['a_minus_b']:+.2f} ({100 * g['standard_error']:.2f})")
    return summary, gaps


def main(argv=None):
    home = os.path.join(os.path.expanduser("~"), "qchip-data")
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["learn", "test", "all"])
    parser.add_argument("--quick", action="store_true", help="smoke run; reads no test shots")
    parser.add_argument("--windows", type=int, nargs="*", help="learn only these groups")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data", default=DEFAULT_FOLDER)
    parser.add_argument("--models", default=None, help="where the learned rates are kept")
    parser.add_argument("--networks", default=os.path.join(home, "models_pretrain"),
                        help="the networks from hardware_pretrain.py")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    cfg = QUICK if args.quick else FULL
    args.models = args.models or os.path.join(
        home, "models_likelihood_quick" if args.quick else "models_likelihood")
    args.out = args.out or ("results_likelihood_quick" if args.quick
                            else os.path.join("results", "hardware_likelihood"))
    os.makedirs(args.models, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)
    log(f"device: {args.device}")
    if args.stage in ("learn", "all"):
        learn_stage(cfg, args, log)
    if args.stage in ("test", "all"):
        os.makedirs(args.out, exist_ok=True)
        return test_stage(cfg, args, log)


if __name__ == "__main__":
    main()
