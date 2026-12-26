"""
Tests for Chapter 11 Sections 4-5 - Staged rollouts and interrupted time series.

Run from the exercise folder:
    pytest tests/ -v

Tests are grouped by exercise:
    pytest tests/ -v -k "TestExercise4"
"""

import numpy as np
import pytest

from staggered_its_starter import (
    LAUNCH,
    cohort_week_effects,
    compare_methods,
    durbin_watson,
    naive_before_after,
    segmented_fit,
    simulate_group_means,
    simulate_its,
    summarize,
    twfe_estimate,
)


@pytest.fixture(scope="module")
def sim():
    return simulate_group_means()


# ── Exercise 4 ────────────────────────────────────────────────────────────────

class TestExercise4:

    def test_twfe_understates_when_effects_grow(self, sim):
        assert twfe_estimate(sim["M"], 16) == pytest.approx(2.94, abs=0.03)
        assert twfe_estimate(sim["M"], 19) == pytest.approx(2.55, abs=0.03)

    def test_cohort_week_cells(self, sim):
        eff = cohort_week_effects(sim["M"])
        assert len(eff) == 12
        assert all(i in (0, 1) for i, _ in eff)      # Silver has no clean comparison

    def test_overall_and_cohort_averages(self, sim):
        s = summarize(cohort_week_effects(sim["M"]), sim["effect"])
        assert s["overall"][0] == pytest.approx(3.20, abs=0.03)
        assert s["overall"][1] == pytest.approx(3.38, abs=0.01)
        assert s["by cohort"][0][0] == pytest.approx(3.48, abs=0.03)
        assert s["by cohort"][1][0] == pytest.approx(2.62, abs=0.03)

    def test_effects_by_weeks_since_launch(self, sim):
        s = summarize(cohort_week_effects(sim["M"]), sim["effect"])["by weeks since launch"]
        assert s[0][0] == pytest.approx(1.77, abs=0.03)
        assert s[7][0] == pytest.approx(4.97, abs=0.03)
        assert s[7][1] == pytest.approx(5.0, abs=0.001)

    def test_cohort_week_beats_twfe(self, sim):
        s = summarize(cohort_week_effects(sim["M"]), sim["effect"])
        truth = s["overall"][1]
        assert abs(s["overall"][0] - truth) < abs(twfe_estimate(sim["M"], 16) - truth)


# ── Exercise 5 ────────────────────────────────────────────────────────────────

class TestExercise5:

    def test_level_and_slope_change(self):
        r = segmented_fit(simulate_its(0))
        assert r["level change"] == pytest.approx(1.60, abs=0.03)
        assert r["slope change"] == pytest.approx(0.12, abs=0.02)

    def test_seasonal_terms_change_the_estimate(self):
        d = simulate_its(0)
        assert segmented_fit(d, seasonal=False)["level change"] == pytest.approx(2.09, abs=0.03)

    def test_one_series_is_a_noisy_draw(self):
        levels = [segmented_fit(simulate_its(k))["level change"] for k in range(5)]
        assert min(levels) == pytest.approx(0.9, abs=0.1)
        assert max(levels) == pytest.approx(3.1, abs=0.1)

    def test_residuals_are_autocorrelated(self):
        assert durbin_watson(simulate_its(0)) == pytest.approx(0.97, abs=0.03)


# ── Exercise 6 ────────────────────────────────────────────────────────────────

class TestExercise6:

    def test_naive_before_after_includes_the_redesign(self):
        d = simulate_its(0, confound=1.0)
        assert naive_before_after(d) > 2.5

    def test_methods_under_a_same_time_redesign(self):
        r = compare_methods(runs=500)
        assert r["naive four-week"][0] == pytest.approx(3.47, abs=0.05)
        assert r["no seasonal terms"][0] == pytest.approx(3.30, abs=0.05)
        assert r["seasonal terms"][0] == pytest.approx(3.04, abs=0.05)
        assert r["seasonal terms + comparison series"][0] == pytest.approx(2.06, abs=0.05)

    def test_comparison_series_trades_bias_for_variance(self):
        r = compare_methods(runs=500)
        assert r["seasonal terms + comparison series"][1] > r["seasonal terms"][1]

    def test_no_redesign_reference(self):
        m, sd = compare_methods(runs=500, confound=0.0)["seasonal terms"]
        assert m == pytest.approx(2.04, abs=0.05)
        assert sd == pytest.approx(0.80, abs=0.05)
