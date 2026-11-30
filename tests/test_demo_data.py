"""Checks on docs/data.js, the data behind the static demo page.

The page is plain JavaScript, so these tests check the data it is given:
it must match the committed results (so the page can't drift from the
README) and the Python decoders (so the playground decodes correctly).
If a results CSV changes, rerun scripts/export_demo_data.py.
"""

import csv
import json
import os

import numpy as np
import pytest

from qchip.decoders import MinWeightDecoder

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA_JS = os.path.join(ROOT, "docs", "data.js")


@pytest.fixture(scope="module")
def data():
    text = open(DATA_JS, encoding="utf-8").read()
    start = text.index("window.QCHIP_DATA = ") + len("window.QCHIP_DATA = ")
    return json.loads(text[start:].rstrip().rstrip(";"))


def _csv(*parts):
    with open(os.path.join(ROOT, "results", *parts), newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("key,path", [
    ("d5_r1", ("d5", "results.csv")),
    ("d5_r3", ("d5_rounds_3", "results.csv")),
    ("d5_r5", ("d5_rounds_5", "results.csv")),
    ("d7_r1", ("d7", "results.csv")),
])
def test_charts_match_committed_results(data, key, path):
    exported, committed = data["comparison"][key], _csv(*path)
    assert len(exported) == len(committed)
    for e, c in zip(exported, committed):
        assert e["scenario"] == c["scenario"]
        for column, value in c.items():
            if column != "scenario":
                assert e[column] == pytest.approx(float(value))


def test_ml_and_distance_data_match_committed_results(data):
    assert len(data["ml_curves"]) == len(_csv("ml_study", "learning_curves.csv"))
    assert len(data["ml_drift"]) == len(_csv("ml_study", "drift.csv"))
    assert len(data["distance"]) == len(_csv("distance_scaling", "distance_scaling.csv"))


def test_playground_tables_are_consistent(data):
    pg = data["playground"]
    n_checks = pg["d"] - 1
    all_syndromes = (np.arange(2 ** n_checks)[:, None] >> np.arange(n_checks)) & 1
    textbook = MinWeightDecoder().predict_flip(all_syndromes).tolist()
    for scenario, by_p in pg["configs"].items():
        for p, cfg in by_p.items():
            assert cfg["minweight"] == textbook, (scenario, p)
            for k in range(2 ** n_checks):
                seen, votes = cfg["seen"][k], cfg["flip_votes"][k]
                if seen > 0:
                    # Majority vote over training shots, ties going to 0 (as LookupDecoder).
                    assert cfg["lookup"][k] == int(2 * votes > seen), (scenario, p, k)
                else:
                    assert cfg["lookup"][k] == textbook[k]     # unseen: falls back
            assert sum(cfg["seen"]) == pg["train_shots"]
            for data_bits, syndrome, logical in cfg["shots"]:
                assert len(data_bits) == pg["d"] and len(syndrome) == n_checks
                assert logical in (0, 1)
