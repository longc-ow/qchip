# qchip — a noisy quantum chip simulator with learned error decoding

[![tests](https://github.com/YOUR-USERNAME/qchip/actions/workflows/tests.yml/badge.svg)](https://github.com/YOUR-USERNAME/qchip/actions/workflows/tests.yml)

A from-scratch quantum circuit simulator (NumPy) used to study **how well
machine-learned decoders correct errors on a small noisy quantum chip**,
compared with the textbook decoder.

![Decoder comparison](results/decoder_comparison.png)

## What's in it

| Module | What it does |
|---|---|
| `qchip/statevector.py` | Batched state-vector simulator: gates are tensor contractions, and thousands of noisy shots run in parallel |
| `qchip/noise.py` | Stochastic Pauli noise: gate errors, per-qubit memory errors, correlated crosstalk between neighbours, readout errors |
| `qchip/entanglement.py` | Schmidt decomposition and entanglement entropy via **SVD** of the reshaped state |
| `qchip/repetition.py` | Distance-*d* bit-flip repetition code (encode → idle → syndrome extraction) |
| `qchip/decoders.py` | Minimum-weight decoder, data-driven lookup-table decoder, neural-network (MLP) decoder |
| `scripts/run_experiment.py` | Generates data with the simulator, trains decoders, plots logical error rates |
| `tests/` | Tests: gate correctness, sampling statistics, noise rates, entanglement of known states, code behaviour |

## Quick start

```bash
pip install -r requirements.txt
pytest -q                              # ~1 s
python scripts/run_experiment.py       # ~2 min, writes results/
python scripts/run_experiment.py --quick   # ~10 s smoke run, writes results_quick/
```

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
- The neural network tracks the lookup-table decoder closely, but is
  sometimes worse because of training noise: e.g. independent noise at
  *p* = 0.13 (0.0721 vs 0.0691), and one bad qubit at *p* = 0.02 (0.0077 vs
  0.0066, a gap of about 2 standard errors).

## Limitations (honest scope)

- **The repetition code only protects against bit flips**, not phase flips. It
  is a stepping stone to codes like the surface code, not a full quantum code.
- **With 4 syndrome bits there are only 16 possible syndromes**, so the lookup
  table *is* the optimal decoder for the training noise and the neural network
  cannot beat it. The network matters for larger codes where a table becomes
  impossibly big (2^(number of checks)). This project establishes the pipeline;
  scaling it up is the point of the next stage.
- One round of syndrome measurement; real experiments repeat it many times.
- Noise is a Pauli approximation, not a full physical model of a device.
- Differences under ~5% at a single point are within statistical noise
  (standard error ≈ √(rate/20000)).

## Roadmap

- [ ] Repeated syndrome rounds (decode in space *and* time)
- [ ] Matrix-product-state backend using truncated SVD to scale to 30–50 qubits
- [ ] Distance-3 surface code (corrects bit and phase flips)
- [ ] Compare against minimum-weight perfect matching via PyMatching
- [ ] Noise drift: train on one noise level, test on another
- [ ] Cross-check the simulator against Qiskit
