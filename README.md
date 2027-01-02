# qchip — a noisy quantum chip simulator with learned error decoding

[![tests](https://github.com/longc-ow/qchip/actions/workflows/tests.yml/badge.svg)](https://github.com/longc-ow/qchip/actions/workflows/tests.yml)

A from-scratch quantum circuit simulator (NumPy) used to study **how well
machine-learned decoders correct errors on a small noisy quantum chip**,
compared with standard decoders, in simulation and on real data from a Google
chip.

**[Interactive demo](https://longc-ow.github.io/qchip/)**: step through noisy runs and watch the decoders at work, or explore the results.

![Decoder comparison](results/d5/decoder_comparison.png)

## What's in it

| Module | What it does |
|---|---|
| `qchip/statevector.py` | Batched state-vector simulator: gates are tensor contractions, and thousands of noisy shots run in parallel |
| `qchip/noise.py` | Stochastic Pauli noise: gate errors, per-qubit memory errors, correlated crosstalk between neighbours, readout errors |
| `qchip/entanglement.py` | Schmidt decomposition and entanglement entropy via **SVD** of the reshaped state |
| `qchip/repetition.py` | Distance-*d* bit-flip repetition code (encode → idle → syndrome extraction) |
| `qchip/decoders.py` | Minimum-weight decoder, data-driven lookup-table decoder, neural-network (MLP) decoder, a wrapper for any scikit-learn classifier, and a PyMatching (minimum-weight perfect matching) decoder |
| `qchip/torch_decoder.py` | Space-time decoder in PyTorch: convolution across checks, GRU across rounds, trained with early stopping (optional dependency) |
| `qchip/dem.py` | Detector error models, read off the simulator or estimated from syndromes; weighted matching and exact maximum-likelihood decoders |
| `qchip/sweep_decoder.py` | Exact maximum-likelihood decoder for any number of rounds, with error rates that can be learned by gradient descent (needs PyTorch) |
| `qchip/hardware.py` | Loads Google's repetition-code data and cuts it into distance-5 codes |
| `qchip/mps.py` | Matrix-product-state simulator: two-qubit gates split by **truncated SVD**, so low-entanglement circuits scale to 50 qubits |
| `scripts/run_experiment.py` | Generates data with the simulator, trains decoders, plots logical error rates |
| `scripts/distance_scaling.py` | Logical error rate vs code distance, with and without gate/readout noise |
| `scripts/ml_study.py` | Learning curves, validation-set hyperparameter search across model families, and a noise-drift test |
| `scripts/structured_study.py` | Learning curves for the PyTorch decoder, and training on 5 rounds while testing on 3–20 |
| `scripts/matching_study.py` | Matching with true and estimated weights against the CNN+GRU and the best possible decoder |
| `scripts/mixed_length_study.py` | Training the CNN+GRU on several history lengths at once |
| `scripts/hardware_noise.py` | What the noise on the real chip looks like, before decoding anything |
| `scripts/hardware_study.py` | Matching against the CNN+GRU on the real data |
| `scripts/hardware_wins.py` | Why the network does better on some qubits of the real chip |
| `scripts/hardware_pretrain.py` | Pretraining on simulated shots, then fine-tuning on real ones (slow without a graphics card) |
| `scripts/hardware_likelihood.py` | The pretrained network against the maximum-likelihood decoder on the real data (slow without a graphics card) |
| `scripts/mps_benchmark.py` | MPS accuracy vs bond dimension, and runtime vs qubit count against the exact simulator |
| `scripts/export_demo_data.py` | Exports the committed results, plus lookup tables and sample shots, for the demo page |
| `docs/` | The static demo page (plain HTML, CSS and JavaScript; served by GitHub Pages) |
| `tests/` | Tests: gate correctness, sampling statistics, noise rates, entanglement of known states, code behaviour, plus cross-checks against Qiskit and PyMatching (skipped if those aren't installed) |

## Quick start

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt    # optional: Qiskit + PyMatching cross-checks
pip install -r requirements-ml.txt --index-url https://download.pytorch.org/whl/cpu  # optional: PyTorch decoder
pytest -q                              # ~3 min with everything installed
python scripts/run_experiment.py       # ~2 min, writes results/d5/
python scripts/run_experiment.py --quick   # ~10 s smoke run, writes results_quick/
```

Each experiment writes to its own folder under `results/`. The committed
results were produced with Python 3.14, NumPy 2.5, scikit-learn 1.9,
Matplotlib 3.11, Qiskit 2.6 and PyMatching 2.4. Seeds are fixed, but other
library versions may shift the last digits.

## Experiment

A distance-5 repetition code stores one logical bit in 5 data qubits; 4 ancilla
qubits measure neighbouring parities (the *syndrome*). A decoder sees only the
syndrome and must choose a correction. For the repetition code every syndrome
has exactly two consistent corrections, so decoding is a binary classification
problem — a natural fit for ML.

Three noise scenarios, swept over physical error rate *p*:

1. **Independent noise** — every qubit fails independently at rate *p*
2. **One bad qubit** — the middle qubit fails 5× more often (real chips have outlier qubits)
3. **Correlated crosstalk** — neighbouring qubits fail *together* at rate *p*

Each point: 20,000 training shots and 20,000 separate test shots, all produced
by the simulator.

## Results

**Main results:**

- **On real hardware data, a pretrained neural network beats weighted matching.**
  On 100,000 held-out shots from a Google Quantum AI chip, it decodes 9.61%
  wrongly (mean of 3 training runs) and matching 10.28%, or 6.5% fewer mistakes.
  It is better in all five qubit groups. It first trains on 10 million simulated
  shots, then on 300,000 real ones. With the real shots alone, the two tie
  (10.32%) ([details](#pretraining-on-simulated-shots)).
- **Against a much stronger fixed decoder, it only just wins:** 9.61% against
  9.69%, averaged over the groups. It wins in two groups, loses in one and ties in
  two ([details](#against-a-stronger-fixed-decoder)).
- **Properly weighted matching ties or beats the neural network in most
  tests.** In simulation with 5 rounds it wins under independent noise (0.0197
  vs 0.0214), and under crosstalk the two are too close to call (0.0808 vs
  0.0795) ([details](#learn-the-noise-or-learn-the-decoder)).
- **In simulation, the network's clear wins are over weaker baselines:**
  minimum-weight decoding, or matching with equal or poorly estimated weights.

*PyMatching gives every edge equal weight in every section below, up to
[Learn the noise, or learn the decoder?](#learn-the-noise-or-learn-the-decoder).
That section gives it proper weights, which changes some of the conclusions.*

**One round, distance 5:**

- The code works: every decoder gives a logical error rate well below a single
  unprotected qubit (e.g. ~0.002 vs ~0.013 at *p* = 0.01).
- **Learned decoders beat minimum-weight decoding where its assumptions break.**
  Minimum-weight assumes syndromes are measured perfectly and that all qubits
  are equally reliable.
  - Independent noise, low *p*: ~19% fewer logical errors (0.0099 vs 0.0122 at
    *p* = 0.04), because the learned decoders account for errors during syndrome
    measurement itself.
  - One bad qubit, high *p*: up to ~12% fewer logical errors (0.0709 vs 0.0801
    at *p* = 0.10).
  - Correlated crosstalk: small gains (≤ 4%).
  - These gains are over a basic decoder only. With one round, equal-weight
    PyMatching makes the same decisions as minimum-weight, and properly
    weighted matching was not tested. Where it was tested (3 rounds or more),
    it ties or beats the neural network in most cases.
- The neural network tracks the lookup-table decoder closely, but is
  sometimes worse because of training noise: e.g. independent noise at
  *p* = 0.13 (0.0721 vs 0.0691), and one bad qubit at *p* = 0.02 (0.0077 vs
  0.0066, a gap of about 2 standard errors).

### Distance 5 vs distance 7

Theory says a bigger code should help: if only the data qubits fail, a
distance-*d* code fails only when more than half its qubits flip, so the
logical error rate falls like *p*^((*d*+1)/2). In this simulation, **with the
full noise model, d = 7 is not better than d = 5** (same scenarios and 20,000
shots per point; data in `results/d7/`):

| Independent noise | d = 5, min-weight | d = 7, min-weight | d = 5, lookup | d = 7, lookup |
|---|---|---|---|---|
| *p* = 0.01 | 0.00225 | 0.00265 | 0.00175 | 0.00215 |
| *p* = 0.04 | 0.01215 | 0.01560 | 0.00985 | 0.01230 |
| *p* = 0.10 | 0.04585 | 0.04515 | 0.04585 | 0.04300 |

To find out why, `scripts/distance_scaling.py` compares *d* = 3, 5, 7 with
memory noise only against the full model (min-weight decoder, 50,000 shots per
point, `results/distance_scaling/`):

| Logical error rate, *p* = 0.04 | d = 3 | d = 5 | d = 7 |
|---|---|---|---|
| Memory noise only | 0.00440 | 0.00064 | 0.00004 |
| Full noise (adds gate and readout errors at *p*/10) | 0.01102 | 0.01070 | 0.01276 |

![Distance scaling](results/distance_scaling/distance_scaling.png)

- **With memory noise only, the theory holds:** each step up in *d* cuts the
  logical error rate several-fold.
- **Gate errors erase the gain.** The likely culprit is the encoding circuit,
  which is not fault-tolerant: every encoding CNOT is controlled by qubit 0, so
  an X error on qubit 0 early in encoding is copied onto most of the other
  data qubits. One fault becomes a majority error. A rough count (an X or Y on
  qubit 0 after any of the first (*d*-1)/2 CNOTs, probability ≈ *p*/15 each)
  predicts a floor of about (*d*-1)/2 · *p*/15, which *grows* with *d*. At
  *p* = 0.01 that predicts +0.0007 per step in *d*; the measured steps are
  +0.0005 (d=3→5) and +0.0007 (d=5→7). This is a first-order estimate, not a
  full fault analysis.
- **The learned decoders gain more at d = 7**: up to 28% fewer logical errors
  than min-weight (independent noise at *p* = 0.02 and one bad qubit at
  *p* = 0.01), and 15–22% under crosstalk at *p* ≥ 0.04, against ≤ 4% at d = 5.
  More qubits means more ways for the noise to break min-weight's assumptions.
- One exception: with one bad qubit and high *p*, d = 7 does beat d = 5
  (lookup 0.05980 vs 0.07085 at *p* = 0.10), because one bad qubit out of seven
  matters less than one out of five.

Making larger codes pay off would need fault-tolerant state preparation (e.g.
preparing |0_L> directly, which needs no CNOT fan-out, or verifying the
encoding with extra checks).

### Repeated syndrome rounds

Real experiments measure the syndrome many times. `RepetitionCode(d, rounds=r)`
repeats *idle → extract syndrome → measure and reset the ancillas* r times.
The ancillas are reused via a mid-circuit measure-and-reset operation, so the
chip stays at 9 qubits (fresh ancillas would need 25 qubits for r = 5). The
learned decoders and PyMatching see the whole space-time history (r × 4 bits);
minimum-weight sees only the final round. Run with
`python scripts/run_experiment.py --rounds 3` (7 min) or `--rounds 5` (11 min),
d = 5, 20,000 shots per point; data in `results/d5/`, `results/d5_rounds_3/`, `results/d5_rounds_5/`.

| | rounds | Min-weight (last round) | Lookup table | Neural network | Matching (PyMatching) | Lookup coverage |
|---|---|---|---|---|---|---|
| Independent, *p* = 0.02 | 1 | 0.00520 | 0.00420 | 0.00420 | 0.00520 | 100% |
| | 3 | 0.00735 | 0.00590 | 0.00585 | **0.00555** | 99% |
| | 5 | 0.01440 | 0.01220 | 0.00985 | **0.00660** | 97% |
| Independent, *p* = 0.10 | 5 | 0.26160 | 0.21485 | 0.18305 | **0.13880** | 59% |
| Crosstalk, *p* = 0.04 | 1 | 0.02375 | 0.02295 | 0.02295 | 0.02375 | 100% |
| | 3 | 0.08655 | **0.05765** | 0.06185 | 0.07655 | 98% |
| | 5 | 0.15785 | 0.10805 | **0.10785** | 0.12515 | 89% |

*Lookup coverage* is the share of test shots whose full syndrome history
appeared in training; unseen ones fall back to minimum-weight.

- **Logical error rates rise with r** because the data sits through r noisy
  idle steps. Compare decoders within a row, not across rounds.
- **The neural network starts to matter once the lookup table runs out of
  data.** At r = 5 the history has 2^20 possible values and coverage falls
  (to 27% at *p* = 0.16). There the network beats the table by 11–19% for
  independent noise and one bad qubit at *p* = 0.02–0.10. At r = 3 (coverage
  ≥ 95%) the table is about as good or better (the network is never more than
  2% ahead), and at the lowest *p* the network is clearly worse (0.00360 vs 0.00245 at *p* = 0.01), probably because so few
  training shots contain any errors.
- **But matching beats both learned decoders when its assumptions hold.**
  Under independent noise and with one bad qubit at r = 5, PyMatching (no
  training at all) has 5–49% fewer logical errors than the network at every
  *p* ≤ 0.10, e.g. 0.00660 vs 0.00985 (33% fewer) under independent noise at
  *p* = 0.02. The network here is a
  small, untuned MLP trained on 20,000 shots; tuning it and giving it 5× more
  data narrows the gap but doesn't close it (see the machine-learning study
  below).
- **Under correlated crosstalk the learned decoders beat matching** with
  equal weights, whose graph has no edge for a pair flip (a
  [later section](#learn-the-noise-or-learn-the-decoder) adds one and the lead
  disappears): 25% fewer logical errors at r = 3
  (0.05765 vs 0.07655) and 14% at r = 5 (0.10785 vs 0.12515), at *p* = 0.04.
- Using the history matters: at r = 5 and *p* = 0.04 (independent noise),
  minimum-weight on the last round alone makes 2.3× as many logical errors
  as matching (0.06145 vs 0.02650).
- Caveats: matching uses uniform edge weights (not tuned to the actual error
  rates) and assumes a perfect final round. Matching with weights fitted to
  the noise could do better, and the comparison could change.

### Matrix-product-state backend (SVD truncation)

`qchip/mps.py` is a second simulator that stores the state as a chain of small
tensors instead of 2^n amplitudes. A two-qubit gate merges two neighbouring
tensors, applies the gate, and splits them again with an **SVD**, keeping at
most `max_bond` singular values. The discarded squared singular values are
summed as `truncation_error`. The chain is kept in canonical form with QR
steps, so each truncation is the locally optimal one. It is tested amplitude
by amplitude against the exact simulator. Scope: noiseless, nearest-neighbour
gates, no sampling. Run `python scripts/mps_benchmark.py` (45 s); data in
`results/mps/`.

![MPS benchmark](results/mps/mps_benchmark.png)

- **Accuracy (left):** a 16-qubit, 12-layer random circuit needs bond
  dimension 64 to be exact (errors at the 1e-16 floor are zero up to rounding).
  With bond 32 the infidelity is 0.066, and the MPS's own truncation-error
  estimate (0.067) matches it. With heavier truncation the estimate, a sum over
  many truncations, overshoots and even exceeds 1, so it is only a good guide
  when it is small.
- **Runtime (right):** on a shallow 3-layer circuit (bond dimension never
  above 4) the MPS takes 6.5 ms for 50 qubits, while the exact simulator takes
  33 s at 24 qubits and doubles with every qubit after that. This is the
  favourable case on purpose: an MPS is only cheap while entanglement stays
  low. A deep random circuit would need bond dimension up to 2^(n/2).

### Machine-learning study: data, model choice, drift

`scripts/ml_study.py` (11 min) asks the questions an ML reviewer would, in the
setting where learning matters most: d = 5, 5 syndrome rounds (20 input bits),
*p* = 0.04, for independent noise and correlated crosstalk. It uses a 100,000-
shot training pool, a separate 20,000-shot validation set for choosing
hyperparameters, and a 40,000-shot test set used only for the final numbers
(standard error ≈ 0.001 at a 3% error rate, 0.0015 at 10%). Data in
`results/ml_study/`.

![ML study](results/ml_study/ml_study.png)

**Model families** (each tuned on the validation set, trained on 20,000 shots
for the search): the neural network (MLP), logistic regression (a linear
baseline), and gradient-boosted trees (scikit-learn's
`HistGradientBoostingClassifier`).

| Test logical error, 100,000 training shots | Independent | Crosstalk |
|---|---|---|
| Minimum-weight (last round, no training) | 0.0627 | 0.1551 |
| Logistic regression (tuned) | 0.1155 | 0.2202 |
| Lookup table | 0.0341 | 0.0944 |
| Gradient boosting (tuned) | 0.0284 | 0.0938 |
| Neural network (tuned) | 0.0283 | **0.0904** |
| Matching (PyMatching, no training) | **0.0256** | 0.1234 |

- **A linear model cannot do this task.** Logistic regression is worse than
  even minimum-weight. Decoding depends on *parities* of syndrome bits, and no
  linear rule computes a parity (a unit test shows the same thing on two-bit
  XOR).
- **Data needs differ a lot.** Gradient boosting is the best learner with
  little data (0.0499 at 2,000 shots under independent noise, vs 0.0682 for
  the tuned network and 0.0620 for the lookup table). The network overtakes the
  lookup table at about 5,000 shots, and the table keeps improving slowly
  because it has to see each 20-bit history to learn it.
- **Tuning helps modestly.** At 20,000 shots the tuned network makes 10% fewer
  errors than the default one under independent noise (0.0325 vs 0.0361) and
  5% fewer under crosstalk (0.0974 vs 0.1025). The search picked the largest
  network and strongest regularisation on the grid (128×128, α = 0.01), so a
  wider search might help further.
- **More data doesn't close the gap to matching under independent noise.**
  With 100,000 shots the best learned decoders are still about 11% behind
  PyMatching (0.0283 vs 0.0256, about 2 standard errors apart).
- **Under crosstalk, learning wins clearly** against equal-weight matching
  (but see [below](#learn-the-noise-or-learn-the-decoder)). Every learned decoder except
  logistic regression beats PyMatching from about 5,000–10,000 training shots
  on; at 100,000 shots the tuned network makes 27% fewer errors (0.0904 vs
  0.1234).

**Noise drift** (train on 20,000 shots at one *p*, test at another):

- Training on cleaner data than the test data hurts. Under independent noise,
  a network trained at *p* = 0.02 and tested at 0.08 makes 29% more errors
  than one trained at 0.08 (0.1515 vs 0.1178).
- The reverse did not hurt. The network trained at *p* = 0.08 was the best one
  at *every* test noise level, even at 0.02 (0.0075 vs 0.0107 for the network
  trained at 0.02). The likely reason: at low *p* most training shots contain
  no error at all, so a low-noise training set holds little to learn from.
  In this setting, the amount of informative data matters more than
  matching the noise level.
- Under crosstalk all train/test combinations are within about ±8% of each
  other.
- Takeaway for a real device: train on data at least as noisy as the device
  will be, and use the noisiest data you can still label.

### Does the input form matter? (detection events)

The comparison above has a confound. PyMatching works on **detection events**
(where a check's value *changed* from the previous round), while the learned
decoders were given the **raw syndrome history**. In raw form one data error
lights up two checks in every round from then on; in events form it is two
1s in a single round. The two forms carry the same information (a running XOR
over rounds converts events back to the raw history), so any difference is
about how easy each is to *learn* from.

`scripts/ml_study.py` now repeats the hyperparameter search and learning
curves for three input forms: `raw`, `events`, and `both` side by side
(40 bits). `both` is there because the label depends on the final round's
syndrome, which is directly in the raw input but only available as an XOR
over all five rounds in the events form. Each form gets its own search.

**Predictions, written before running:**

1. The lookup table and PyMatching do not change (a one-to-one change of
   input cannot affect a lookup table; this is checked in the tests).
2. The tuned network improves with `events` or `both`, closing some of the
   11% gap to PyMatching under independent noise.
3. Logistic regression improves the most, because in the events form a
   single error is a local pattern rather than a parity spread over rounds.
4. The gain is largest at small training sizes: a better representation
   mostly saves data.
5. `events` alone may be worse than `both`, if recovering the final syndrome
   as a 5-round XOR is hard for the models.

**Results** (test logical error rate; 40,000 test shots, so the standard
error is about 0.0008 at a 3% error rate and 0.0014 at 9%; data in
`results/ml_study/input_forms.csv`):

![Input forms](results/ml_study/input_forms.png)

| Independent noise | raw | events | both |
|---|---|---|---|
| Neural network, 2,000 shots | **0.0682** | 0.1052 | 0.0990 |
| Neural network, 100,000 shots | 0.0283 | 0.0282 | 0.0280 |
| Gradient boosting, 100,000 shots | 0.0284 | 0.0393 | **0.0271** |
| Logistic regression, 100,000 shots | 0.1155 | 0.2087 | **0.0993** |
| *Matching (PyMatching), no training* | | | *0.0256* |

| Correlated crosstalk, 100,000 shots | raw | events | both |
|---|---|---|---|
| Neural network | 0.0904 | **0.0876** | 0.0896 |
| Gradient boosting | 0.0938 | 0.1128 | **0.0877** |
| *Matching (PyMatching), no training* | | | *0.1234* |

How the predictions held up:

1. **Held** (by construction): PyMatching gives the same 0.0256 as before,
   and the raw-input numbers reproduce the earlier run exactly.
2. **Wrong.** With 100,000 shots the network's error is the same in all three
   forms (0.0283 / 0.0282 / 0.0280, well within one standard error). The gap
   to PyMatching under independent noise is still about 10%. **So the
   confound does not explain the gap**: the network gets there without being
   handed detection events.
3. **Wrong, in the opposite direction.** Logistic regression on events alone
   is far *worse* (0.2087 vs 0.1155), worse than minimum-weight decoding.
   `both` helps it a little (0.0993) but it stays worse than minimum-weight.
4. **Wrong.** With little data, events and `both` *hurt*: at 2,000 shots the
   network makes 0.1052 errors on events vs 0.0682 on raw input, and boosting
   is worse on events at every training size.
5. **Held.** Events alone is the worst form for boosting and logistic
   regression; `both` recovers.

**What this says.** Prediction 5 explains the others. The label is defined
relative to the final round's syndrome. In raw form those 4 bits are part of
the input; in events form each one is an XOR of five input bits, which is the
kind of parity a linear model cannot compute and trees and small networks
need data to learn. Events make individual errors local, but hide the final
state, and with little data the second effect wins. With enough data the
network learns whatever it needs from any form.

The best learned decoder, gradient boosting on `both` (0.0271), is still about
6% behind PyMatching under independent noise (about 1.4 standard errors, so
not a clear difference). Under crosstalk the best forms improve slightly on
raw input (0.0876–0.0877 vs 0.0904, about 2 standard errors), and every
learned decoder stays well ahead of matching. The selected network settings
still sit at the edge of the grid for raw input (128×128, α = 0.01).

**Conclusion:** the input form is not why learned decoders trail matching
under independent noise. The next suspects are the model (a flat MLP ignores
that the same error looks the same at every position and every round) and
the comparison itself (matching with uniform weights is not optimal either,
so better-weighted matching could widen the gap further).

### A model with the code's structure built in (PyTorch)

The scikit-learn models see the history as a flat vector: they must learn an
error at each position and round separately, and only accept the length they
were trained on. `qchip/torch_decoder.py` builds the structure in:

- each round is a 1D signal over the 4 checks with two channels, the raw
  syndrome and the detection events (the input-form study above found the
  models need the raw final state, and events make errors local);
- two small convolutions (kernel 3: a check and its neighbours, the area one
  data error touches) are shared by every position and every round;
- a GRU reads the rounds in order, so one model accepts any number of rounds;
- a linear head turns the GRU's memory after the last round into one logit.

Two sizes are in the search grid: about 10,000 and about 41,000 parameters
(16 or 32 filters, GRU memory of 32 or 64; the tuned MLP has about 19,000).
The search picked the larger one under independent noise and the smaller one
under crosstalk. Trained with binary
cross-entropy and Adam, with early stopping on 10% of the training shots held
out, like the scikit-learn MLP. Tests check the input layout, that one model
runs on 1-20 rounds, that it can memorise 64 random labels (a standard check
that the training loop works), that it learns a simple rule, and that a seed
makes training reproducible.

`scripts/structured_study.py` reuses the ML study's seeds, so its 5-round
training pool and test set are the same shots as above.

- **A.** Learning curves at 5 rounds, 3 training seeds per point.
- **B.** Train on 5 rounds, test on 3, 5, 10 and 20. Baselines at each length:
  PyMatching, minimum-weight, the same model retrained at that length, and
  the tuned MLP retrained at that length (it cannot take another length, so
  it gets to train on the test length).

**Predictions, written before the full run** (one timing run had been seen:
0.0275 test error at 20,000 shots under independent noise):

1. It reaches the tuned MLP's error with fewer training shots.
2. Under independent noise it narrows the gap to PyMatching but does not
   close it.
3. Under crosstalk it keeps or extends the learned decoders' lead over
   matching.
4. Trained on 5 rounds, it stays close to PyMatching at 3 and 10 rounds and
   falls behind by 20, because its memory has never run that long.

**Results** (data in `results/structured/`; mean and range over 3 training
seeds; PyMatching gives exactly the same error on these test sets as in the
ML study, 0.02555 and 0.12343, confirming they are the same shots):

![Structured decoder](results/structured/structured.png)

| A. 5 rounds, test error | 2,000 shots | 20,000 shots | 100,000 shots |
|---|---|---|---|
| Independent: CNN+GRU | **0.0461** | **0.0275** | **0.0232** (0.0227–0.0241) |
| Independent: tuned MLP | 0.0682 | 0.0325 | 0.0283 |
| Independent: best earlier model | 0.0499 (boosting, raw) | 0.0310 (boosting, both) | 0.0271 (boosting, both) |
| Independent: PyMatching | | | 0.0256 |
| Crosstalk: CNN+GRU | **0.1182** | **0.0853** | **0.0801** (0.0797–0.0808) |
| Crosstalk: tuned MLP | 0.1432 | 0.0974 | 0.0904 |
| Crosstalk: PyMatching | | | 0.1234 |

| B. Trained on 5 rounds, tested on r rounds | r = 3 | r = 5 | r = 10 | r = 20 |
|---|---|---|---|---|
| Independent: CNN+GRU trained on 5 | **0.0172** | 0.0231 | 0.0591 (0.053–0.069) | 0.200 (0.17–0.23) |
| Independent: CNN+GRU retrained at r | 0.0173 | **0.0219** | **0.0370** | **0.0627** |
| Independent: MLP retrained at r | 0.0177 | 0.0276 | 0.0761 | 0.222 |
| Independent: PyMatching | 0.0196 | 0.0232 | 0.0411 | 0.0672 |
| Crosstalk: CNN+GRU trained on 5 | 0.0555 | 0.0831 | 0.165 | 0.320 |
| Crosstalk: CNN+GRU retrained at r | **0.0535** | **0.0802** | **0.150** | **0.250** |
| Crosstalk: MLP retrained at r | 0.0553 | 0.0916 | 0.219 | 0.411 |
| Crosstalk: PyMatching | 0.0738 | 0.1274 | 0.228 | 0.352 |

Experiment B trains on 50,000 shots and tests on 20,000 new shots per length
(standard error about 0.001 at 2%, 0.003 at 20%).

How the predictions held up:

1. **Held, strongly.** At 20,000 shots the CNN+GRU (0.0275) already beats
   the tuned MLP at 100,000 (0.0283): the same error from 5× less data. At
   2,000 shots it makes 32% fewer errors than the MLP under independent noise.
2. **Wrong, in the good direction.** It does not just narrow the gap to
   PyMatching under independent noise, it passes it: 0.0232 vs 0.0256 at
   100,000 shots (9% fewer errors; all three seeds are below PyMatching, and
   the gap is about 3 standard errors). It is level with PyMatching at
   50,000 shots.
3. **Held.** Under crosstalk it makes 35% fewer errors than PyMatching and
   11% fewer than the tuned MLP at 100,000 shots.
4. **Partly wrong.** Trained on 5 rounds, it beats PyMatching at 3 rounds
   and ties it at 5, but it already falls behind at 10 (0.059 vs 0.041), not
   only at 20 (0.200 vs 0.067). The three seeds also spread apart once the
   length leaves the training range (0.053–0.069 at 10 rounds), a typical
   sign of extrapolating. Under crosstalk it stays ahead of PyMatching at
   every length, but only because PyMatching is so mismatched to that noise.

**What this says.**

- **Structure is what was missing, not data or input form.** Same shots,
  same labels, half to twice the parameters of the MLP, and from 10,000
  training shots on it is the best learned decoder in both scenarios. With
  very little data it is not always ahead: at 500 shots the lookup table is
  better in both scenarios, and gradient boosting is slightly better at
  1,000 shots (crosstalk) and 5,000 shots (independent noise).
- **The architecture can handle long histories; training on 5 rounds can't.**
  Retrained at each length, the same model beats PyMatching at every length
  in both scenarios (e.g. 0.0627 vs 0.0672 at 20 rounds). So the failure in
  B is extrapolation, not capacity: after 10 or 20 rounds the data has had
  more time to collect errors, and the GRU's memory reaches states it never
  saw in training. This is the drift result again, in time instead of in *p*.
  The obvious fix is to train on a mix of lengths.
- **The MLP gets worse with length even when trained at that length**
  (0.222 at 20 rounds, 3.3× PyMatching): 80 flat inputs and no notion of
  "the same thing, one round later". At 10 rounds the CNN+GRU trained only
  on 5 rounds still beats it.

**Caveat on "beats PyMatching".** Our matching graph gives every edge the
same weight. But in this noise model, measurement errors (rate *p*/10) are
much rarer than memory errors (rate *p*), so the time-direction edges should
cost much more than the space-direction ones. Under "independent noise",
PyMatching is therefore not given the true error rates, and the CNN+GRU may
simply have learned that misreads are rare. The
[next section](#learn-the-noise-or-learn-the-decoder) runs the fair comparison,
with weights set from the true or estimated error rates, and **it does reverse
prediction 2**.



### Learn the noise, or learn the decoder?

The matching graph used so far gives every edge the same cost, although a
misread here is about 10× rarer than a memory error, and it has no edges for
crosstalk pairs at all. `qchip/dem.py` gives matching a proper **detector
error model**: a list of every fault, the detection events it causes, and its
probability. An edge with probability *p* then costs log((1 − *p*)/*p*).

- **True weights.** Insert each possible fault into the circuit, run it
  without noise, and record what changes. No fault here causes more than two
  detection events, *crosstalk included* (a pair flip hits the check between
  the two qubits twice, which cancels), so matching can represent all of
  this noise. This uses the exact noise model, which a real chip never gives you.
- **Estimated weights.** Use only training syndromes, without labels: how much
  more often two detectors fire together than chance allows gives the
  probability of the fault they share. This is the fair rival to a learned decoder.
- **Maximum likelihood.** With only 20 detectors, the probability of every
  syndrome can be computed exactly from the true model. This is the best any
  decoder could do, up to one small approximation (see `true_dem`).

`scripts/matching_study.py` compares them with the CNN+GRU on the same shots.

**Predictions, written before the run** (already seen: the error model itself,
which puts the best possible error at about 0.0190 for independent noise and
0.0767 for crosstalk):

1. Matching with true weights beats the CNN+GRU under independent noise.
2. Under crosstalk, matching with the right edges ties or beats the CNN+GRU.
   That would overturn the claim above that crosstalk needs a learned decoder.
3. Estimated weights get as good as true weights within 5,000-10,000 shots.
4. At 100,000 shots the CNN+GRU is within about 5% of matching with true weights.

**Results** (data in `results/matching/`). The first run had only the
syndrome-only estimate. It got *worse* with more data under independent noise,
and checking on validation shots showed why: a fault during encoding fires two
distant checks *and* flips the answer, which the rule used to label edges (by
geometry) cannot know. The "+ labels" version reads that off the training
labels, which the CNN+GRU also uses. Because it was added after seeing test
results, the final comparison was repeated on a **fresh test set** of 40,000 shots:

![Weighted matching](results/matching/matching.png)

| Test logical error, 5 rounds, fresh test set | Independent | Crosstalk |
|---|---|---|
| Matching, equal weights (used in all sections above) | 0.0237 | 0.1249 |
| Matching, weights estimated from syndromes | 0.0243 | 0.0820 |
| Matching, weights estimated, + labels | 0.0197 | 0.0808 |
| CNN+GRU (mean of 3 seeds) | 0.0214 | **0.0795** |
| *Matching, true weights* | *0.0195* | *0.0799* |
| *Maximum likelihood, true noise (best possible)* | *0.0194* | *0.0764* |

(Trained on 100,000 shots; the rows in italics know the true noise.)

How the predictions held up:

1. **Held.** With true weights, matching beats all three CNN+GRU seeds under
   independent noise, by 3.5 to 5.8 standard errors on the same shots.
2. **Held.** Under crosstalk, matching with true weights ties the CNN+GRU
   (within about 1 standard error of every seed).
3. **Wrong for accuracy, right in spirit.** At 5,000-10,000 shots, estimated
   weights are still about 4-17% behind true weights; closing the gap took
   about 50,000. But they need far less data than the network: under
   independent noise, 500 shots already do as well as the CNN+GRU does with 50,000.
4. **Half right.** The CNN+GRU is level with true-weight matching under
   crosstalk, but 10-12% behind it under independent noise.

**What this says.**

- **The CNN+GRU's lead over PyMatching came mostly from an unfairly weak
  baseline.** Given correct weights, matching is within 1% of the best possible
  decoder under independent noise.
- **Crosstalk does not need a learned decoder here.** Plain matching lost
  because its graph had no edge for a pair flip, not because matching cannot
  handle correlated errors. A graph with those edges and proper weights makes
  about 35% fewer errors.
- **Learning the noise beat learning the decoder** with little data and at
  other lengths: weights estimated on 5 rounds, repeated for more rounds, stay
  within 2% of true-weight matching at 20 rounds (0.0519 vs 0.0512 for
  independent noise), where the CNN+GRU trained on 5 rounds reaches 0.200.
  The reason is that a few dozen probabilities, plus the knowledge that every
  round is alike, is much less to learn than a decoder.
- **What the network does have:** with 100,000 shots under crosstalk it edges
  out the matching decoder built from the same data (0.0795 vs 0.0808; 1.1 to
  2.3 standard errors per seed, so suggestive rather than settled), without
  being told anything about graphs or faults. No decoder here reaches the best
  possible 0.0764: matching looks for the single likeliest explanation, while
  the best decoder adds up all of them.

One caveat on the best possible rate: it comes from the error model for a
stored 0. Storing a 1 takes an X gate whose noise no check can see, which adds
about 0.0013 on average to every decoder's error.

### Training on a mix of lengths

The CNN+GRU trained on 5 rounds fails at 10 and 20, yet the same model does
well when retrained at each length. `scripts/mixed_length_study.py` trains one
model on several lengths at once, with the same total of 50,000 shots and the
same hyperparameters: 3, 5 and 10 rounds, or 3, 5, 10 and 20. All are tested up
to 40 rounds, twice the longest training length.

**Predictions, written before the run:**

1. Trained on 3, 5 and 10 rounds, it comes within 10% of the model retrained
   at 10 rounds, and at 20 rounds makes less than half the errors of the
   5-round model under independent noise.
2. Mixing costs little at 5 rounds: less than 10% more errors.
3. With 20 rounds in the mix it also holds up at 40, because by then the
   network has seen that later rounds look like earlier ones.
4. Matching with true weights stays ahead at every length under independent noise.

**Results** (mean of 3 seeds, 20,000 test shots per length; data in
`results/mixed_length/`):

![Mixed lengths](results/mixed_length/mixed.png)

| Independent noise, tested on | 3 | 5 | 10 | 20 | 40 rounds |
|---|---|---|---|---|---|
| Trained on 5 | 0.0172 | 0.0231 | 0.0591 | 0.200 | 0.416 |
| Trained on 3, 5, 10 | **0.0166** | 0.0214 | 0.0418 | 0.0971 | 0.228 |
| Trained on 3, 5, 10, 20 | 0.0169 | **0.0208** | **0.0369** | 0.0695 | **0.142** |
| Retrained at each length (1 seed) | 0.0173 | 0.0219 | 0.0370 | **0.0627** | |
| *Matching, true weights* | *0.0158* | *0.0188* | *0.0312* | *0.0512* | *0.0857* |

How the predictions held up:

1. **Mostly held.** With 3, 5 and 10 rounds in the mix, errors at 20 rounds
   are just under half those of the 5-round model. At 10 rounds it is within 2% of
   the retrained model under crosstalk, but 13% worse under independent noise.
2. **Held, and better than predicted.** Mixing costs nothing at 5 rounds: both
   mixes do better there than the 5-round model, though a third or a quarter
   of their shots have 5 rounds. (Longer shots also contain more rounds, so
   the mixes see 1.2× and 1.9× as many rounds in total.)
3. **Wrong under independent noise.** At 40 rounds even the widest mix makes
   65% more errors than matching (0.142 vs 0.086). Under crosstalk it is 8%
   (0.392 vs 0.363), but there no decoder does well.
4. **Held.**

**What this says.** One model trained on a mix can replace a separate model per
length, inside the range it was trained on. Beyond that range it is better than
before but still drifts. Nothing in training tells a GRU that every round
follows the same rules, so it only learns that as far as its examples go.
Matching has it built in: its 5-round noise estimate can simply be repeated.

### Real hardware: Google's repetition-code data

Every result above comes from our own simulator, whose errors all fit a
matching graph. Real chips are messier. `scripts/hardware_study.py` runs the
same comparison on a distance-25 repetition code measured by Google Quantum AI:
50 rounds, 500,000 shots
([Zenodo 6804040](https://zenodo.org/records/6804040), CC BY 4.0, from
["Suppressing quantum errors by scaling a surface code logical qubit"](https://arxiv.org/abs/2207.06431)).
The data is not in this repository.

- **Five qubit groups.** The full code almost never fails, so it is cut into five
  separate groups of 5 neighbouring data qubits, each a distance-5 code.
- **Split by time.** The first 300,000 shots train, the next 100,000 choose the
  settings, and the last 100,000 are held out for the final numbers.
- **Matching** gets its weights from the training syndromes, without labels.

**Results** (share of held-out shots decoded wrongly, averaged over the five
groups; the CNN+GRU is the mean of 3 training runs per group; data in
`results/hardware_decoding/`):

![Decoding the real chip](results/hardware_decoding/decoding.png)

| Training shots | Matching, estimated weights | CNN+GRU |
|---|---|---|
| 1,000 | **11.7%** | 45.6% |
| 10,000 | **10.5%** | 26.6% |
| 100,000 | **10.3%** | 11.7% |
| 300,000 | 10.28% | 10.32% |

For reference, equal weights give 11.9%, and the weights Google published with
the data 10.6%.

- **With 300,000 real training shots and nothing else, it is a tie on average.**
  The gap is 0.04 percentage points, with a standard error of 0.03.
- **Which decoder is better depends on the qubits.** Network minus matching at
  300,000 shots, in percentage points (negative: the network is better):

  | Data qubits | 0–4 | 5–9 | 10–14 | 15–19 | 20–24 |
  |---|---|---|---|---|---|
  | Mean of 3 runs | −0.69 | −0.68 | +0.86 | +0.30 | +0.39 |
  | Range over runs | −0.70 to −0.68 | −0.71 to −0.64 | +0.66 to +0.98 | +0.18 to +0.45 | +0.34 to +0.43 |

  In every group all three runs agree on the winner, and the mean gap is more than
  3 standard errors. That rule was written down before runs 2 and 3 were trained,
  though after the held-out shots had been used to score run 1.
- **Part of the reason is long streaks,** where one check keeps firing for 8 or
  more rounds in a row. Matching has no way to represent these. They account for
  47% (standard error 4) of the network's lead on qubits 0–9, though that share
  depends on where the cutoff is set. The rest is not explained
  (`results/hardware_wins/`).
- **With less data, matching is clearly ahead.** It is close to its best by
  10,000 shots, while the network is still behind at 100,000.

The predictions, written before any decoder ran, and a study of the chip's noise
are in [HARDWARE_PLAN.md](HARDWARE_PLAN.md). The main prediction, that matching
would still win at 300,000 shots, was wrong.

#### Pretraining on simulated shots

Can the tie become a win? `scripts/hardware_pretrain.py` first trains the network
on 10 million simulated shots, drawn from the error rates that matching estimates
from the same 300,000 training shots, scaled so that each check fires as often as
on the chip. It then fine-tunes on the real shots. What counts as a win was
written down before training.

| Decoder | Held-out shots decoded wrongly | Minus matching, points (standard error) |
|---|---|---|
| Matching, estimated weights | 10.28% | |
| CNN+GRU, simulated shots only | 10.40% | +0.12 (0.02) |
| CNN+GRU, real shots only | 10.32% | +0.04 (0.03) |
| CNN+GRU, real shots, then fine-tuned on them again | 10.10% | −0.18 (0.03) |
| **CNN+GRU, simulated shots, then real** | **9.61%** | **−0.67 (0.03)** |

(Mean of 3 training runs per group; data in `results/hardware_pretraining/`.)

- **It wins in every group.** Pretrained network minus matching, in points:

  | Data qubits | 0–4 | 5–9 | 10–14 | 15–19 | 20–24 |
  |---|---|---|---|---|---|
  | Mean of 3 runs | −1.28 | −1.28 | −0.23 | −0.28 | −0.30 |
  | Range over runs | −1.31 to −1.23 | −1.33 to −1.25 | −0.25 to −0.21 | −0.41 to −0.07 | −0.32 to −0.27 |

- **The simulated shots are what helps most.** Fine-tuning the real-only network
  in the same way gives about 30% of the improvement; the simulated shots give the rest.
- **The two kinds of data seem to teach different things.** Trained on simulated
  shots only, the network has almost no lead over matching on shots with a long
  streak (0.10 points); with real shots it has one of 3.77. What pretraining adds
  is better decoding of the other shots.

The approach is not new.
[AlphaQubit](https://www.nature.com/articles/s41586-024-08148-8) (Google DeepMind)
also pretrained on simulated shots and fine-tuned on real ones.

#### Against a stronger fixed decoder

Matching picks the single likeliest set of errors. A maximum-likelihood decoder adds
up every set that explains the checks, then picks the likelier answer. For a given
list of independent errors and their rates, nothing does better.
`scripts/hardware_likelihood.py` runs one on the same shots, with three sources for
the rates. The rival was the version with the lowest error on the validation shots,
and the rules were written down before it decoded any real shot.

| Decoder | Held-out shots decoded wrongly | Network minus this, points (standard error) |
|---|---|---|
| Matching, estimated weights | 10.28% | −0.67 (0.03) |
| Maximum likelihood, estimated rates | 10.14% | −0.54 (0.03) |
| Maximum likelihood, rates learned from the checks | 9.76% | −0.15 (0.02) |
| Maximum likelihood, rates learned from checks and answers (the rival) | 9.69% | −0.08 (0.02) |
| **CNN+GRU, simulated shots, then real** | **9.61%** | |

(The network is the mean of 3 training runs per group; data in
`results/hardware_likelihood/`.)

- **The network wins narrowly,** by 3.4 standard errors where the rule asked for more
  than 3. That covers the luck of the shots, not of training: all three training runs
  are ahead of the rival, but only one would pass the rule alone.
- **It depends on the qubits.** Network minus rival, in points:

  | Data qubits | 0–4 | 5–9 | 10–14 | 15–19 | 20–24 |
  |---|---|---|---|---|---|
  | Gap | −0.39 | −0.46 | +0.35 | +0.02 | +0.06 |
  | Standard error | 0.07 | 0.05 | 0.06 | 0.05 | 0.05 |

- **Its edge is mostly on long streaks,** which a decoder that assumes independent
  errors cannot represent. On shots without one, the rival is better in all three
  groups from 10 to 24.
- **The rival is far smaller:** about 750 learned numbers per group, against about
  160,000. It still closes 88% of the network's lead over matching.

So the network is not better everywhere, and a fixed decoder that also modelled
streaks might beat it.

### Cross-checks against standard tools

- **Simulator vs Qiskit:** for 10 random circuits (2–5 qubits, 25 gates each,
  including random two-qubit unitaries), the state vector matches Qiskit's
  `Statevector` to 1e-10. Qiskit orders qubits the other way round
  (little-endian), so the test reverses the qubit axes before comparing.
- **Decoders vs PyMatching:** for a single round, the PyMatching decoder gives
  exactly the same decisions as the minimum-weight decoder: identical on
  random syndromes for d = 3, 5, 7, and identical logical error rates at every
  point of the main experiment (the `Matching (PyMatching)` column in
  `results/d5/results.csv`). With several rounds it also uses the time direction
  (see below).

## Limitations (honest scope)

- **The repetition code only protects against bit flips**, not phase flips. It
  is a stepping stone to codes like the surface code, not a full quantum code.
- **With one round and 4 syndrome bits there are only 16 possible syndromes**,
  so the lookup table *is* the optimal decoder for the training noise and the
  neural network cannot beat it. The network only starts to win once the
  syndrome space outgrows the training data (5 rounds, see above), and even
  then matching with well-chosen weights is as good or better in most tests.
- Repeated rounds are covered only at d = 5. The full sweep over *p* stops at
  r = 5; longer histories (up to 40 rounds) are tested at *p* = 0.04 only.
- In simulation, the best possible error was worked out only for 5 rounds. The newer
  round-by-round decoder can go further, but has not been run on the simulator's shots.
- Simulated noise is a Pauli approximation, not a full physical model of a device.
- The hardware results cover one run on one chip, and only five groups of qubits.
  The same held-out shots were used for all of them, though never to choose a setting.
- Differences under ~5% at a single point are within statistical noise
  (standard error ≈ √(rate/20000)).

## Roadmap

- [x] Repeated syndrome rounds (decode in space *and* time)
- [x] Matrix-product-state backend using truncated SVD to scale to 30–50 qubits
- [ ] Distance-3 surface code (corrects bit and phase flips)
- [x] Compare against minimum-weight perfect matching via PyMatching
- [x] Noise drift: train on one noise level, test on another
- [x] Cross-check the simulator against Qiskit
- [x] Space-time (CNN+GRU) decoder in PyTorch, with round generalization
- [x] Matching with edge weights from the true or estimated error rates
- [x] Train the space-time decoder on a mix of history lengths
- [x] Real hardware data: CNN+GRU against weighted matching on Google Quantum AI's distance-25 repetition-code run, cut into distance-5 codes
- [x] Sim-to-real: pretrain on simulated shots, then fine-tune on 300,000 real ones
- [ ] Sim-to-real with less data: does pretraining also help with only 1,000 or 100,000 real shots?
- [x] Compare against a stronger fixed decoder than matching on the real data
- [ ] A fixed decoder that also models long streaks
