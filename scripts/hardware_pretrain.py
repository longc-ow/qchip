"""Does pretraining on made-up shots help the CNN+GRU on a real chip?

The rules were written first: see "Stage C" in HARDWARE_PLAN.md. For every
window and seed, the network is pretrained on made-up shots from matching's own
error model (scaled so that every check fires at its real rate), then
fine-tuned on the 300,000 real training shots.

  pretrain  Made-up shots only.
  finetune  Real shots, starting from the pretrained network ("fake_real") and,
            as a control, from the network that only ever saw real shots
            ("real_real"). Picks each one's learning rate on validation shots.
  test      Everything on the test shots, against matching.

Trained networks are saved to --models as they finish, and running a stage
again skips them. Needs a graphics card to be quick: about 42,000 shots a
second on an RTX 5060 laptop card, against 8,000 on a 24-core processor.

Writes accuracy.csv, gaps.csv and summary.json to --out (default
results/hardware_pretraining/).

Usage:  python scripts/hardware_pretrain.py pretrain
        python scripts/hardware_pretrain.py finetune
        python scripts/hardware_pretrain.py test
        python scripts/hardware_pretrain.py all --quick    # smoke run, no test shots
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

from hardware_noise import match_rates                                      # noqa: E402
from hardware_study import (                                                # noqa: E402
    LAYERS, N_CHECKS, STARTS, VERSIONS, compare, load_network, make_job, training_shots,
    write_csv,
)
from hardware_wins import MATCHING, STREAK, longest_streak                  # noqa: E402
from qchip.dem import WeightedMatchingDecoder, estimate_dem, sample_dem     # noqa: E402
from qchip.hardware import DEFAULT_FOLDER, SPLIT, load_run, window          # noqa: E402
from qchip.torch_decoder import SpaceTimeNet                                # noqa: E402

PARAMS, BATCH = (64, 128, 1e-3), 256
FULL = dict(split=SPLIT, real=300_000, fake=10_000_000, chunk=500_000, passes=10,
            seeds=[0, 1, 2], rates=[1e-3, 3e-4], windows=STARTS, check=100_000)
QUICK = dict(split={"train": slice(0, 3000), "validation": slice(300_000, 303_000),
                    "test": slice(303_000, 313_000)},      # validation shots, not test shots
             real=3000, fake=4000, chunk=2000, passes=2, seeds=[0, 1], rates=[1e-3, 3e-4],
             windows=[0, 5], check=2000)
FAKE, FAKE_REAL, REAL, REAL_REAL = "fake", "fake_real", "real", "real_real"


# ------------------------------------------------------------------ training
def grid(events, device):
    """Detection events (shots, layers * checks) -> the network's input as
    small integers on `device`: raw syndrome and events, like `to_grid`."""
    events = np.asarray(events, dtype=np.uint8).reshape(len(events), -1, N_CHECKS)
    raw = np.bitwise_xor.accumulate(events, axis=1)
    return torch.from_numpy(np.stack([raw, events], axis=2)).to(device)


def labels(y, device):
    return torch.as_tensor(np.asarray(y), dtype=torch.float32, device=device)


def falling(rate, step, steps):
    """Cosine from `rate` down to 0."""
    return rate * 0.5 * (1 + math.cos(math.pi * step / steps))


def run_pass(model, optimiser, x, y, order, rate, step, steps):
    """One pass over (x, y). Returns the number of steps taken so far."""
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for batch in order.split(BATCH):
        for group in optimiser.param_groups:
            group["lr"] = falling(rate, step, steps)
        optimiser.zero_grad()
        loss_fn(model(x[batch].float()), y[batch]).backward()
        optimiser.step()
        step += 1
    return step


def logits(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(part.float()) for part in x.split(8192)])


def wrong(model, x, y):
    return ((logits(model, x) > 0) != (y > 0)).cpu().numpy()


def pretrain(cfg, dem, seed, device):
    """A new network trained on cfg["fake"] made-up shots, each seen once."""
    torch.manual_seed(seed)
    model = SpaceTimeNet(N_CHECKS, *PARAMS[:2]).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=PARAMS[2])
    chunks, step = cfg["fake"] // cfg["chunk"], 0
    steps = chunks * math.ceil(cfg["chunk"] / BATCH)
    for k in range(chunks):
        events, y = sample_dem(dem, cfg["chunk"], LAYERS * N_CHECKS, seed=[seed, k])
        x, y = grid(events, device), labels(y, device)
        step = run_pass(model, optimiser, x, y, torch.arange(len(y), device=device), PARAMS[2],
                        step, steps)
    return model


def finetune(cfg, model, x, y, seed, rate):
    """Continue on real shots. The held-out tenth is the one the real-only
    network of this seed used, so neither starting point has trained on it.
    Returns the loss on it before the first pass and after each one."""
    device, loss_fn = x.device, nn.BCEWithLogitsLoss()
    order = torch.from_numpy(np.random.default_rng(seed).permutation(len(y))).to(device)
    n_held = max(1, int(round(0.1 * len(y))))
    held, used = order[:n_held], order[n_held:]
    torch.manual_seed(seed)
    optimiser = torch.optim.Adam(model.parameters(), lr=rate)
    steps, step = cfg["passes"] * math.ceil(len(used) / BATCH), 0
    history, best = [], None
    for k in range(cfg["passes"] + 1):
        if k:
            mixed = used[torch.randperm(len(used)).to(device)]
            step = run_pass(model, optimiser, x, y, mixed, rate, step, steps)
        history.append(float(loss_fn(logits(model, x[held]), y[held])))
        if history[-1] == min(history):
            best = {name: v.clone() for name, v in model.state_dict().items()}
    model.load_state_dict(best)
    return history


# ------------------------------------------------------------------ the files
def path_of(models, kind, start, seed, rate=None):
    return os.path.join(models, f"{kind}_w{start}_s{seed}" + (f"_lr{rate:g}" if rate else ""))


def save(path, model, info):
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path + ".pt")
    with open(path + ".json", "w") as f:               # written last: marks it as done
        json.dump(info, f)


def info_of(path):
    if not os.path.exists(path + ".json"):
        return None
    with open(path + ".json") as f:
        return json.load(f)


def load(path, device):
    model = SpaceTimeNet(N_CHECKS, *PARAMS[:2])
    model.load_state_dict(torch.load(path + ".pt", weights_only=True))
    return model.to(device)


def real_only(cfg, real_models, start, seed, device):
    """The network from scripts/hardware_study.py; an untrained one in a smoke run."""
    if cfg is QUICK:
        torch.manual_seed(seed)
        return SpaceTimeNet(N_CHECKS, *PARAMS[:2]).to(device)
    return load_network(real_models, make_job(start, cfg["real"], seed, PARAMS)).model.to(device)


def window_events(run, start):
    return run.events[:, :, start:start + N_CHECKS].reshape(len(run.events), -1)


def made_up_model(run, start):
    """What the made-up shots are drawn from: matching's error model for the
    window, scaled so that every check fires at its real rate in every layer."""
    dem = estimate_dem(window(run, start)[0], LAYERS, N_CHECKS, **VERSIONS[MATCHING])
    return match_rates(dem, window_events(run, start).mean(axis=0))


# ----------------------------------------------------------------- the stages
def pretrain_stage(cfg, args, log):
    todo = [(s, w) for s in cfg["seeds"] for w in cfg["windows"]
            if info_of(path_of(args.models, FAKE, w, s)) is None]
    if not todo:
        return
    train, dems = load_run(args.data, cfg["split"]["train"]), {}
    for w in sorted({w for _, w in todo}):
        dems[w] = made_up_model(train, w)
    del train
    log(f"error models ready, {len(todo)} networks to pretrain")
    for seed, w in todo:
        t = time.time()
        model = pretrain(cfg, dems[w], seed, args.device)
        events, y = sample_dem(dems[w], cfg["check"], LAYERS * N_CHECKS, seed=[seed, 10 ** 6])
        net = wrong(model, grid(events, args.device), labels(y, args.device)).mean()
        raw = np.bitwise_xor.accumulate(events.reshape(-1, LAYERS, N_CHECKS), axis=1)
        teacher = WeightedMatchingDecoder(LAYERS, N_CHECKS, dems[w])
        match = (teacher.predict_flip(raw.reshape(len(raw), -1)) != y).mean()
        save(path_of(args.models, FAKE, w, seed), model,
             {"error_on_fakes": float(net), "matching_on_fakes": float(match),
              "seconds": time.time() - t})
        log(f"pretrained window {w} seed {seed}: on new made-up shots {net:.4f}, "
            f"matching {match:.4f} ({time.time() - t:.0f} s)")


def chosen_rate(cfg, models, kind):
    """Lowest validation error averaged over the windows, seed 0."""
    def score(rate):
        found = [info_of(path_of(models, kind, w, cfg["seeds"][0], rate)) for w in cfg["windows"]]
        return np.mean([f["validation_error"] for f in found])
    return min(cfg["rates"], key=score)


def finetune_stage(cfg, args, log):
    train = load_run(args.data, cfg["split"]["train"])
    held = load_run(args.data, cfg["split"]["validation"])
    data = {}
    for w in cfg["windows"]:
        data[w] = (window_events(train, w), window(train, w)[1], window_events(held, w),
                   window(held, w)[1])
    del train, held

    def one(kind, w, seed, rate):
        path = path_of(args.models, kind, w, seed, rate)
        if info_of(path) is not None:
            return
        t, (events, y, v_events, v_y) = time.time(), data[w]
        model = (load(path_of(args.models, FAKE, w, seed), args.device) if kind == FAKE_REAL
                 else real_only(cfg, args.real_models, w, seed, args.device))
        # Same shots in the same order as the real-only network, so that its
        # held-out tenth can be found again.
        pick = np.random.default_rng(1000 + seed).permutation(len(y)) if cfg is QUICK \
            else training_shots(dict(split=SPLIT), cfg["real"], seed)
        history = finetune(cfg, model, grid(events[pick], args.device),
                           labels(y[pick], args.device), seed, rate)
        error = float(wrong(model, grid(v_events, args.device), labels(v_y, args.device)).mean())
        save(path, model, {"validation_error": error, "held_out_loss": history,
                           "seconds": time.time() - t})
        log(f"{kind} window {w} seed {seed} rate {rate:g}: validation {error:.4f}, best pass "
            f"{int(np.argmin(history))} of {cfg['passes']} ({time.time() - t:.0f} s)")

    first = cfg["seeds"][0]
    for kind in (FAKE_REAL, REAL_REAL):
        for rate in cfg["rates"]:
            for w in cfg["windows"]:
                one(kind, w, first, rate)
    for kind in (FAKE_REAL, REAL_REAL):
        rate = chosen_rate(cfg, args.models, kind)
        log(f"{kind}: learning rate {rate:g} chosen on validation shots")
        for seed in cfg["seeds"][1:]:
            for w in cfg["windows"]:
                one(kind, w, seed, rate)


def test_stage(cfg, args, log):
    rates = {k: chosen_rate(cfg, args.models, k) for k in (FAKE_REAL, REAL_REAL)}
    train = load_run(args.data, cfg["split"]["train"])
    run = load_run(args.data, cfg["split"]["test"])
    miss, streak, rows = {}, [], []                     # miss[kind]: (seeds, shots, windows)
    for w in cfg["windows"]:
        x, y = window(run, w)
        dem = estimate_dem(window(train, w)[0], LAYERS, N_CHECKS, **VERSIONS[MATCHING])
        events = window_events(run, w)
        streak.append(longest_streak(events.reshape(-1, LAYERS, N_CHECKS)).max(axis=1) >= STREAK)
        found = {"matching": [WeightedMatchingDecoder(LAYERS, N_CHECKS, dem).predict_flip(x) != y]}
        x, target = grid(events, args.device), labels(y, args.device)
        for kind in (REAL, REAL_REAL, FAKE, FAKE_REAL):
            found[kind] = [wrong(real_only(cfg, args.real_models, w, s, args.device) if kind == REAL
                                 else load(path_of(args.models, kind, w, s, rates.get(kind)),
                                           args.device), x, target) for s in cfg["seeds"]]
        for kind, per_seed in found.items():
            miss.setdefault(kind, []).append(np.stack(per_seed))
            rows += [{"decoder": kind, "window": w, "seed": s, "error": float(m.mean())}
                     for s, m in enumerate(per_seed)]
        log(f"window {w} decoded")
    mean = {k: np.stack([m.mean(axis=0) for m in v], axis=1) for k, v in miss.items()}
    streak = np.stack(streak, axis=1)

    gaps = []
    for a, b in ((FAKE_REAL, "matching"), (REAL, "matching"), (REAL_REAL, "matching"),
                 (FAKE, "matching"), (FAKE_REAL, REAL_REAL), (FAKE_REAL, REAL), (FAKE_REAL, FAKE)):
        gap, se, by_block, _ = compare(mean[a], mean[b])
        gaps.append({"a": a, "b": b, "window": "all", "shots": "all", "a_minus_b": gap,
                     "standard_error": se, "block_standard_error": by_block})
        for k, w in enumerate(cfg["windows"]):
            diff = mean[a][:, k] - mean[b][:, k]
            for name, part in (("all", slice(None)), ("streak", streak[:, k]),
                               ("no_streak", ~streak[:, k])):
                d = diff[part]
                gaps.append({"a": a, "b": b, "window": w, "shots": name,
                             "a_minus_b": float(d.mean()),
                             "standard_error": float(d.std() / np.sqrt(len(d))),
                             "block_standard_error": ""})
    summary = {"learning_rates": rates, "real_shots": cfg["real"], "fake_shots": cfg["fake"],
               "errors": {k: float(v.mean()) for k, v in mean.items()},
               "by_seed": {k: [float(np.mean([m[s].mean() for m in v])) for s in range(len(v[0]))]
                           for k, v in miss.items()}}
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
    parser.add_argument("stage", choices=["pretrain", "finetune", "test", "all"])
    parser.add_argument("--quick", action="store_true", help="smoke run; reads no test shots")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data", default=DEFAULT_FOLDER)
    parser.add_argument("--models", default=None, help="where the new networks are kept")
    parser.add_argument("--real-models", default=os.path.join(home, "models"),
                        help="the networks from hardware_study.py")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    cfg = QUICK if args.quick else FULL
    args.models = args.models or os.path.join(
        home, "models_pretrain_quick" if args.quick else "models_pretrain")
    args.out = args.out or ("results_pretrain_quick" if args.quick
                            else os.path.join("results", "hardware_pretraining"))
    os.makedirs(args.models, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)
    log(f"device: {args.device}")
    if args.stage in ("pretrain", "all"):
        pretrain_stage(cfg, args, log)
    if args.stage in ("finetune", "all"):
        finetune_stage(cfg, args, log)
    if args.stage in ("test", "all"):
        return test_stage(cfg, args, log)


if __name__ == "__main__":
    main()
