"""
Tests for Chapter 13 Section 1 - Instrumental variables.

Run from the exercise folder:
    pytest tests/ -v

Tests are grouped by exercise:
    pytest tests/ -v -k "TestExercise1"
"""

import numpy as np
import pytest

from iv_estimation_starter import (
    exclusion_sweep,
    first_stage,
    ols_effect,
    simulate_tenants,
    tsls,
    wald_iv,
    weak_instrument_sweep,
)


@pytest.fixture(scope="module")
def data():
    return simulate_tenants()


class TestExercise1:
    def test_first_stage(self, data):
        diff, a1, a0 = first_stage(data["T"], data["Z"])
        assert a1 == pytest.approx(0.568, abs=0.01)
        assert a0 == pytest.approx(0.392, abs=0.01)
        assert diff == pytest.approx(a1 - a0)

    def test_wald(self, data):
        est, itt, fs = wald_iv(data["y"], data["T"], data["Z"])
        assert itt == pytest.approx(0.66, abs=0.05)
        assert est == pytest.approx(itt / fs)
        assert est == pytest.approx(3.75, abs=0.1)

    def test_regression_is_biased_upward(self, data):
        b, _ = ols_effect(data["y"], data["T"], data["X"])
        assert 4.5 < b < 5.2

    def test_tsls_estimate_and_f(self, data):
        b, se, F = tsls(data["y"], data["T"], data["Z"], data["X"])
        assert b == pytest.approx(3.92, abs=0.1)
        assert se == pytest.approx(0.76, abs=0.1)
        assert F > 150

    def test_tsls_closer_to_truth_than_regression(self, data):
        b, _, _ = tsls(data["y"], data["T"], data["Z"], data["X"])
        r, _ = ols_effect(data["y"], data["T"], data["X"])
        assert abs(b - 4.0) < abs(r - 4.0)

    def test_tsls_less_precise_than_regression(self, data):
        _, se, _ = tsls(data["y"], data["T"], data["Z"], data["X"])
        _, rse = ols_effect(data["y"], data["T"], data["X"])
        assert se > 3 * rse


class TestExercise2:
    def test_weak_sweep_structure(self):
        rows = weak_instrument_sweep([1.2, 0.2], reps=10, n=2000)
        assert len(rows) == 2
        for key in ("nudge", "first_stage", "median_F", "median_est", "p5", "p95"):
            assert key in rows[0]

    def test_weaker_prompt_weaker_first_stage_and_wider_range(self):
        strong, weak = weak_instrument_sweep([1.2, 0.2], reps=20, n=2000)
        assert strong["first_stage"] > 3 * weak["first_stage"]
        assert strong["median_F"] > 10 > weak["median_F"]
        assert (weak["p95"] - weak["p5"]) > 3 * (strong["p95"] - strong["p5"])

    def test_strong_prompt_centered_near_truth(self):
        (row,) = weak_instrument_sweep([1.2], reps=20, n=2000)
        assert row["median_est"] == pytest.approx(4.0, abs=0.5)

    def test_exclusion_violation_inflates_estimate(self):
        out = exclusion_sweep([0.0, 0.3], reps=8)
        assert out[0] == pytest.approx(4.0, abs=0.5)
        assert out[1] > out[0] + 1.0
