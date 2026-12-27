"""
Tests for Chapter 12 Sections 4-5 - Synthetic control and sensitivity analysis.

Run from the exercise folder:
    pytest tests/ -v

Tests are grouped by exercise:
    pytest tests/ -v -k "TestExercise5"
"""

import numpy as np
import pytest

from synthetic_sensitivity_starter import (
    critical_gamma,
    did_equal_weights,
    leave_one_out,
    pair_differences,
    placebo_ratios,
    rosenbaum_pvalue,
    sc_fit,
    sc_weights,
    simulate_regions,
)


@pytest.fixture(scope="module")
def regions():
    return simulate_regions()


@pytest.fixture(scope="module")
def diffs():
    return pair_differences()


# ── Exercise 5 ────────────────────────────────────────────────────────────────

class TestExercise5:
    def test_weights_are_on_the_simplex(self, regions):
        w = sc_weights(regions["Y"][:, :40], regions["y"][:40])
        assert np.all(w >= -1e-9)
        assert w.sum() == pytest.approx(1.0, abs=1e-6)

    def test_weights_recover_an_exact_blend(self):
        rng = np.random.default_rng(0)
        X0 = rng.normal(size=(6, 30))
        w_true = np.array([0.5, 0.3, 0.2, 0, 0, 0])
        w = sc_weights(X0, w_true @ X0)
        assert np.allclose(w, w_true, atol=0.02)

    def test_fit_and_effect(self, regions):
        f = sc_fit(regions["Y"], regions["y"])
        assert (f["weights"] > 0.01).sum() == 8
        assert f["pre_rmspe"] == pytest.approx(0.64, abs=0.02)
        assert f["effect"] == pytest.approx(3.05, abs=0.05)
        assert len(f["gap"]) == 52

    def test_equal_weight_did_overshoots(self, regions):
        assert did_equal_weights(regions["Y"], regions["y"]) == pytest.approx(3.90, abs=0.05)

    def test_placebo_ratios(self, regions):
        r = placebo_ratios(regions["Y"], regions["y"])
        assert len(r) == 25
        assert r[0] == pytest.approx(4.84, abs=0.1)
        assert r[0] == r.max()
        assert np.mean(r >= r[0]) == pytest.approx(0.04)

    def test_leave_one_out(self, regions):
        loo = leave_one_out(regions["Y"], regions["y"])
        assert len(loo) == 8
        assert max(abs(v - 3.05) for v in loo.values()) < 0.3


# ── Exercise 6 ────────────────────────────────────────────────────────────────

class TestExercise6:
    def test_pairs(self, diffs):
        assert len(diffs) == 915
        assert diffs.mean() == pytest.approx(3.88, abs=0.05)

    def test_pvalue_grows_with_gamma(self, diffs):
        ps = [rosenbaum_pvalue(diffs, g) for g in (1.0, 1.5, 2.0, 2.5, 3.0)]
        assert all(a <= b for a, b in zip(ps, ps[1:]))

    def test_known_values(self, diffs):
        assert rosenbaum_pvalue(diffs, 1.0) < 1e-6
        assert rosenbaum_pvalue(diffs, 2.0) == pytest.approx(0.0035, abs=0.0005)
        assert rosenbaum_pvalue(diffs, 2.5) == pytest.approx(0.48, abs=0.02)

    def test_symmetric_data_is_not_significant(self):
        rng = np.random.default_rng(1)
        d = rng.normal(size=400)
        assert rosenbaum_pvalue(d, 1.0) > 0.01

    def test_critical_gamma(self, diffs):
        g = critical_gamma(diffs)
        assert g == pytest.approx(2.18, abs=0.02)
        assert rosenbaum_pvalue(diffs, g) == pytest.approx(0.05, abs=1e-3)
