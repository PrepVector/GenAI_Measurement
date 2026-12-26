"""
Tests for Chapter 11 Sections 1-3 - Difference-in-differences with a comparison group.

Run from the exercise folder:
    pytest tests/ -v

Tests are grouped by exercise:
    pytest tests/ -v -k "TestExercise1"
"""

import numpy as np
import pytest

from did_designs_starter import (
    did_2x2,
    event_study,
    placebo_dids,
    simulate_rollout,
    trend_adjusted_did,
    violation_scenarios,
)


@pytest.fixture(scope="module")
def panel():
    return simulate_rollout()


# ── Exercise 1 ────────────────────────────────────────────────────────────────

class TestExercise1:

    def test_each_tier_change(self, panel):
        r = did_2x2(panel)
        assert r["treated change"] == pytest.approx(1.96, abs=0.02)
        assert r["control change"] == pytest.approx(-0.62, abs=0.02)

    def test_difference_in_differences(self, panel):
        r = did_2x2(panel)
        assert r["did"] == pytest.approx(2.58, abs=0.02)
        assert r["did"] == pytest.approx(r["treated change"] - r["control change"])

    def test_true_effect_and_before_after_error(self, panel):
        r = did_2x2(panel)
        assert r["true effect"] == pytest.approx(2.75, abs=0.001)
        # The before-and-after change alone misses the truth by about 0.8 points.
        assert abs(r["treated change"] - r["true effect"]) > 0.6


# ── Exercise 2 ────────────────────────────────────────────────────────────────

class TestExercise2:

    def test_reference_week_is_zero_and_keys_are_relative(self, panel):
        es = event_study(panel)
        assert es[-1] == pytest.approx(0.0)
        assert min(es) == -9 and max(es) == 3

    def test_pre_launch_coefficients_are_small(self, panel):
        es = event_study(panel)
        assert all(abs(v) < 1.0 for k, v in es.items() if k < 0)

    def test_post_launch_gap_grows(self, panel):
        es = event_study(panel)
        assert es[0] == pytest.approx(1.49, abs=0.03)
        assert es[3] == pytest.approx(3.32, abs=0.03)

    def test_placebo_estimates_stay_near_zero(self, panel):
        pl = placebo_dids(panel)
        assert sorted(pl) == [2, 3, 4, 5, 6]
        assert max(abs(v) for v in pl.values()) == pytest.approx(0.31, abs=0.03)
        assert np.std(list(pl.values()), ddof=1) == pytest.approx(0.17, abs=0.02)

    def test_real_launch_dwarfs_placebos(self, panel):
        real = placebo_dids(panel, fake_weeks=[9])[9]
        assert real == pytest.approx(1.88, abs=0.03)


# ── Exercise 3 ────────────────────────────────────────────────────────────────

class TestExercise3:

    def test_scenario_estimates(self):
        r = violation_scenarios()
        assert r["no violation"]["did"] == pytest.approx(2.70, abs=0.03)
        assert r["differential trend"]["did"] == pytest.approx(3.30, abs=0.03)
        assert r["anticipation"]["did"] == pytest.approx(2.20, abs=0.03)
        assert r["service effect"]["did"] == pytest.approx(3.70, abs=0.03)

    def test_bias_is_difference_from_truth(self):
        r = violation_scenarios()
        assert r["service effect"]["bias"] == pytest.approx(0.95, abs=0.03)
        assert r["anticipation"]["bias"] < 0 < r["differential trend"]["bias"]

    def test_trend_adjustment_moves_toward_truth(self):
        p = simulate_rollout(noise_seed=5, trend=0.15)
        adj = trend_adjusted_did(p)
        assert adj == pytest.approx(2.93, abs=0.03)
        assert abs(adj - 2.75) < abs(3.30 - 2.75)
