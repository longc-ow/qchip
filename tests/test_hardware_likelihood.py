"""Tests for scripts/hardware_likelihood.py that need no download."""

import os
import sys

import pytest

pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import hardware_likelihood as hl                                            # noqa: E402


def test_quick_run_never_reads_test_shots():
    assert all(s.stop <= hl.SPLIT["test"].start for s in hl.QUICK["split"].values())


def test_rival_has_the_lowest_average_error():
    def rows(version, start, rate, errors):
        return [{"version": version, "start": start, "rate": rate, "window": w, "error": e}
                for w, e in enumerate(errors)]
    best, rival = hl.pick(rows("A", "scaled", None, [0.10, 0.10]) +
                          rows("A", "unscaled", None, [0.01, 0.15]) +
                          rows("B", "scaled", 0.03, [0.07, 0.11]) +
                          rows("B", "scaled", 0.01, [0.05, 0.14]))
    assert best == {"A": ("unscaled", None), "B": ("scaled", 0.03)} and rival == "A"


def test_every_setting_has_its_own_file():
    names = [hl.path_of("x", v, w, s) for v in "BC" for w in hl.STARTS
             for s in hl.settings(hl.FULL, v)]
    assert len(set(names)) == len(names) == 40
