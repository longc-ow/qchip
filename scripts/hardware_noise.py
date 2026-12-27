"""What is a real chip's noise like, and can an error graph describe it?

Looks at Google's distance-25 repetition-code run (qchip/hardware.py) before
any decoder touches it. Matching assumes every fault fires at most two
detectors, close together, independently of everything else. So:

  1. Fit that model to the real shots: `estimate_dem` with near links only.
     It cannot be made to fit: the links it needs to explain how often close
     detectors fire together add up to more events than there are. Google's own
     published weights have the same problem (checked below).
  2. So scale the links down until every detector fires at its real rate
     (`match_rates`), and make up the same number of shots from that. The
     unscaled model's shots are compared too, to show the scaling is not what
     makes the difference.
  3. Compare. Whatever the fakes get wrong is noise the graph cannot describe.

  A. Does the chip drift? Each check's firing rate over the run.
  B. Bursts: stretches of shots where the whole chip misbehaves.
  C. Links between checks that are not neighbours in the code, against how far
     apart they are on the chip.
  D. After a check fires, how much likelier is it to fire again k rounds later?
  E. Detection events per shot.
  F. Streaks: the same check firing in many rounds in a row.

Only training shots are used, and no labels. Bursts are left out of C-F.
Writes the numbers behind each panel and noise.png to --out (default
results/hardware/). Needs the downloaded data.

Usage:  python scripts/hardware_noise.py            # about 2 minutes
        python scripts/hardware_noise.py --quick    # 20,000 shots
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from qchip.dem import (                                                     # noqa: E402
    Fault, edge_probabilities, estimate_dem, near_links, sample_dem,
)
from qchip.hardware import (                                                # noqa: E402
    BLOCK, DEFAULT_FOLDER, SPLIT, load_run, read_dem,
)

SPAN, CUTOFF = 20, 8.0           # a burst: a 20-shot average 8 standard errors above normal
LAGS = list(range(1, 31))


# ---------------------------------------------------------------- measurements
def rolling_mean(x, span=SPAN):
    return np.convolve(x, np.ones(span) / span, mode="same")


def find_bursts(per_shot, span=SPAN, cutoff=CUTOFF, pad=100):
    """Stretches where the average number of events over `span` shots is more
    than `cutoff` standard errors above the median shot. Returns [(first,
    last + 1)], padded on both sides because a burst fades out slowly."""
    level = (rolling_mean(per_shot, span) - np.median(per_shot)) / (per_shot.std() / span ** 0.5)
    hot = np.flatnonzero(level > cutoff)
    if len(hot) == 0:
        return []
    groups = np.split(hot, np.flatnonzero(np.diff(hot) > 2 * pad) + 1)
    return [(int(max(g[0] - pad, 0)), int(min(g[-1] + pad + 1, len(per_shot)))) for g in groups]


def refire_excess(events, lags):
    """P(a check fires at round t + k, given it fired at t) minus its usual
    rate, averaged over checks and rounds, for each k in `lags`. The first and
    last layers are left out because their rates differ from the rest."""
    x = events[:, 1:-1].astype(np.float32)
    rate = x.mean(axis=0)
    out = []
    for k in lags:
        both = (x[:, :-k] * x[:, k:]).mean(axis=0, dtype=np.float64)
        out.append(float((both - rate[:-k] * rate[k:]).sum() / rate[:-k].sum()))
    return np.array(out)


def streak_counts(events, longest=12):
    """How many streaks of at least k rounds in a row, per 1,000 shots, for
    k = 1 ... longest."""
    out, alive = [], events.astype(bool)
    for k in range(1, longest + 1):
        # `alive` marks rounds that start k firings in a row; a streak is
        # counted once, where the round before it did not fire.
        before = np.concatenate([np.zeros_like(alive[:, :1]),
                                 events[:, :alive.shape[1] - 1].astype(bool)], axis=1)
        out.append(1000 * float((alive & ~before).sum()) / len(events))
        if alive.shape[1] <= 1:
            break
        alive = alive[:, :-1] & events[:, k:].astype(bool)
    return np.array(out)


def chip_distance(places):
    """Steps along rows plus columns between every two checks. The closest two
    checks can be is 2: there is always a data qubit in between."""
    xy = np.array(places)
    return np.abs(xy[:, None] - xy).sum(axis=-1)


# ------------------------------------------------------------------- the model
def implied_rates(dem, n_detectors):
    """How often each detector should fire if the model were right."""
    sign = np.ones(n_detectors)
    for f in dem:
        sign[list(f.detectors)] *= 1 - 2 * f.p
    return (1 - sign) / 2


def match_rates(dem, rates, steps=200):
    """Scale a model's faults until every detector fires at the given rate,
    changing their relative strengths as little as possible.

    In terms of w = -log(1 - 2p), the faults on a detector simply add up, so
    each step multiplies every fault by how far off its detectors are."""
    target = -np.log(1 - 2 * np.asarray(rates))
    w = np.array([-np.log(1 - 2 * f.p) for f in dem])
    first = np.array([f.detectors[0] for f in dem])
    last = np.array([f.detectors[-1] for f in dem])        # the same one for lone faults
    pair = first != last
    for _ in range(steps):
        total = np.bincount(first, w, len(target)) + np.bincount(last[pair], w[pair], len(target))
        factor = target / total
        w = w * np.sqrt(factor[first] * factor[last])
    return [Fault(f.detectors, f.flip, float((1 - np.exp(-x)) / 2)) for f, x in zip(dem, w)]


# ----------------------------------------------------------------------- study
def run(folder, shots, out, log):
    data = load_run(folder, shots)
    events, layers, n_checks = data.events, data.events.shape[1], data.events.shape[2]
    per_shot = events.sum(axis=(1, 2)).astype(float)
    log(f"{len(events):,} shots, {per_shot.mean():.1f} events per shot")

    blocks = events.reshape(-1, BLOCK, layers, n_checks).mean(axis=(1, 2))
    chance = np.sqrt(blocks.mean() * (1 - blocks.mean()) / (BLOCK * layers))
    bursts = find_bursts(per_shot)
    keep = np.ones(len(events), dtype=bool)
    for a, b in bursts:
        keep[a:b] = False
    log("bursts: " + ", ".join(f"shots {a:,}-{b - 1:,} (up to {per_shot[a:b].max():.0f} events)"
                               for a, b in bursts))
    calm = events[keep]

    # The full error model breaks down, the near-links one does not ----------
    flat = calm.reshape(len(calm), -1)
    pair, pair_se, any_boundary = edge_probabilities(flat)
    near = near_links(layers, n_checks)
    _, _, near_boundary = edge_probabilities(flat, near)
    log(f"all links: {np.mean(any_boundary < 0):.0%} of detectors get a negative boundary "
        f"probability; near links only: {np.mean(near_boundary < 0):.0%}")
    history = np.bitwise_xor.accumulate(calm, axis=1).reshape(len(calm), -1)
    raw_dem = estimate_dem(history, layers, n_checks, near_only=True)
    google = read_dem(os.path.join(folder, "pij_from_even_for_odd.dem"), data.layout)
    dem = match_rates(raw_dem, flat.mean(axis=0))
    implied = {name: float(implied_rates(m, flat.shape[1]).sum())
               for name, m in (("near_links", raw_dem), ("google", google), ("scaled", dem))}
    implied["real"] = float(flat.mean(axis=0).sum())
    log("events per shot: " + ", ".join(f"{k} {v:.1f}" for k, v in implied.items()))
    in_both = [(f.p, pair[f.detectors]) for f in google if len(f.detectors) == 2]
    agreement = float(np.corrcoef(np.array(in_both).T)[0, 1])
    log(f"our link strengths against Google's: correlation {agreement:.4f}")
    fake, fake_raw = (sample_dem(m, len(calm), layers * n_checks, seed=seed)[0]
                      .reshape(calm.shape) for seed, m in enumerate((dem, raw_dem)))

    # C. links between checks that are not neighbours ------------------------
    grid = pair.reshape(layers, n_checks, layers, n_checks)
    same_layer = np.mean([grid[t, :, t, :] for t in range(1, layers - 1)], axis=0)
    fake_pair = edge_probabilities(fake.reshape(len(fake), -1))[0]
    fake_grid = fake_pair.reshape(layers, n_checks, layers, n_checks)
    fake_same = np.mean([fake_grid[t, :, t, :] for t in range(1, layers - 1)], axis=0)
    distance = chip_distance(data.layout.checks)
    links = [{"check_a": i, "check_b": j, "chip_distance": int(distance[i, j]),
              "neighbours_in_code": j == i + 1, "real": float(same_layer[i, j]),
              "fake": float(fake_same[i, j])}
             for i in range(n_checks) for j in range(i + 1, n_checks)]

    # D-F. real against fake --------------------------------------------------
    kinds = {"real": calm, "fake": fake, "fake_unscaled": fake_raw}
    refire = {k: refire_excess(x, LAGS) for k, x in kinds.items()}
    streaks = {k: streak_counts(x) for k, x in kinds.items()}
    totals = {k: x.sum(axis=(1, 2)).astype(float) for k, x in kinds.items()}
    for name in kinds:
        log(f"{name}: spread of events per shot {totals[name].std():.2f}; excess refiring after "
            + ", ".join(f"{k} rounds {refire[name][k - 1]:.4f}" for k in (1, 2, 5, 10, 20))
            + f"; streaks of 5+ per 1,000 shots {streaks[name][4]:.2f}")

    summary = {
        "shots": len(events), "shots_without_bursts": int(keep.sum()), "bursts": bursts,
        "events_per_shot": float(per_shot.mean()),
        "rate_by_layer": events.mean(axis=(0, 2)).tolist(),
        "rate_by_check": events.mean(axis=(0, 1)).tolist(),
        "drift": {"spread_over_blocks": float((blocks.std(axis=0) / blocks.mean(axis=0)).mean()),
                  "spread_if_no_drift": float(chance / blocks.mean())},
        "negative_boundary_share": {"all_links": float(np.mean(any_boundary < 0)),
                                    "near_links": float(np.mean(near_boundary < 0))},
        "events_per_shot_implied": implied,
        "link_correlation_with_google": agreement,
        "events_per_shot_spread": {k: float(v.std()) for k, v in totals.items()},
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    write(out, "drift.csv", ["block", "check", "rate"],
          [(b, c, blocks[b, c]) for b in range(len(blocks)) for c in range(n_checks)])
    write(out, "links.csv", list(links[0]), [tuple(r.values()) for r in links])
    write(out, "refire.csv", ["rounds_later", *refire], zip(LAGS, *refire.values()))
    write(out, "streaks.csv", ["at_least", *streaks], zip(range(1, 99), *streaks.values()))
    plot(blocks, per_shot, bursts, links, refire, streaks, totals, os.path.join(out, "noise.png"))
    return summary, links, refire, streaks


def write(out, name, header, rows):
    with open(os.path.join(out, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([[f"{x:.6g}" if isinstance(x, float) else x for x in row] for row in rows])


# ---------------------------------------------------------------------- figure
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
REAL, FAKE = "#257de0", "#f47230"
DIVERGING = LinearSegmentedColormap.from_list("drift", ["#0f4a96", "#6aabf1", "#efefef",
                                                        "#f5a27a", "#b3400a"])


def plot(blocks, per_shot, bursts, links, refire, streaks, totals, path):
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": "#c2c2c2"})
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8))
    (a, b, c), (d, e, f) = axes

    change = 100 * (blocks / blocks.mean(axis=0) - 1).T
    top = np.ceil(np.percentile(abs(change), 99) / 5) * 5
    image = a.imshow(change, aspect="auto", cmap=DIVERGING, vmin=-top, vmax=top,
                     extent=[0, len(per_shot) / 1000, 23.5, -0.5], interpolation="nearest")
    fig.colorbar(image, ax=a, label="% above or below its average", extend="both")
    a.set(xlabel="Shot (thousands)", ylabel="Check", title="A. The chip drifts")

    smooth = rolling_mean(per_shot)
    width = max(1, len(smooth) // 1500)
    peak = smooth[:len(smooth) // width * width].reshape(-1, width)[1:-1]
    x = (np.arange(len(peak)) + 1.5) * width / 1000      # the ends average over nothing
    b.fill_between(x, peak.min(axis=1), peak.max(axis=1), color=REAL, lw=0)
    for first, last in bursts:
        height = smooth[first:last].max()
        b.annotate(f"{height:.0f}", (first / 1000, height), xytext=(5, 0),
                   textcoords="offset points", va="center", color=INK)
    b.set(xlabel="Shot (thousands)", ylabel=f"Events per shot ({SPAN}-shot average)",
          title="B. Sudden bursts hit the whole chip")
    b.set_ylim(top=b.get_ylim()[1] * 1.05)

    others = [r for r in links if not r["neighbours_in_code"]]
    jitter = np.random.default_rng(0).uniform(-0.3, 0.3, len(others))
    for key, color, shift in (("real", REAL, -0.35), ("fake", FAKE, 0.35)):
        c.plot([r["chip_distance"] + shift + 0.5 * j for r, j in zip(others, jitter)],
               [100 * r[key] for r in others], "o", color=color, ms=5, mec="white", mew=0.6,
               label="Real" if key == "real" else "Fake")
    c.set(xlabel="Distance on the chip (2 = as close as possible)",
          ylabel="Chance of firing together (%)",
          title="C. Extra links, mostly between close checks")

    for ax, x, series in ((d, LAGS, {k: 100 * v for k, v in refire.items()}),
                          (f, range(1, 1 + len(streaks["real"])), streaks)):
        for key, color in (("real", REAL), ("fake", FAKE)):
            y = np.array(series[key], dtype=float)
            if ax is f:
                y = np.where(y > 0, y, np.nan)
            ax.plot(x, y, "o-", color=color, lw=2, ms=5, mec="white", mew=0.6,
                    label="Real" if key == "real" else "Fake")
    d.axhline(0, color="#c2c2c2", lw=1)
    d.set(xlabel="Rounds later", ylabel="Extra chance of firing again (% points)",
          title="D. Real noise has a memory")
    f.set(yscale="log", xlabel="Rounds in a row, at least", ylabel="Streaks per 1,000 shots",
          title="F. Long streaks the graph almost never makes")

    low, high = np.percentile(np.concatenate([totals["real"], totals["fake"]]), [0.01, 99.99])
    # Faults fire in pairs, so the fakes' totals are nearly always even. Bins an
    # even number wide keep that from showing up as a comb.
    bins = np.arange(np.floor(low / 10) * 10, high + 10, 10)
    for key, color in (("real", REAL), ("fake", FAKE)):
        share = np.histogram(totals[key], bins=bins)[0] / len(totals[key])
        e.stairs(100 * share, bins, color=color, lw=2, label="Real" if key == "real" else "Fake")
    e.set(xlabel="Detection events in a shot", ylabel="Shots (%)", ylim=(0, None),
          title="E. Real shots vary more")

    for ax in (b, c, d, e, f):
        ax.grid(True, color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    for ax in (c, d, e, f):
        ax.legend(frameon=False, labelcolor=MUTED)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=2.5, h_pad=2.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_FOLDER, help="the extracted run's folder")
    parser.add_argument("--quick", action="store_true", help="20,000 shots only")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    if not os.path.isdir(args.data):
        parser.error(f"no data at {args.data}; see qchip/hardware.py for where to get it")
    out = args.out or ("results_hardware_quick" if args.quick
                       else os.path.join("results", "hardware"))
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    result = run(args.data, slice(0, 20_000) if args.quick else SPLIT["train"], out,
                 lambda m: print(f"[{time.time() - t0:6.1f}s] {m}", flush=True))
    print(f"saved results to {out}/")
    return result


if __name__ == "__main__":
    main()
