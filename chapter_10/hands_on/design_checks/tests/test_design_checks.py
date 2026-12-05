"""
Tests for Chapter 10 Sections 5-6 - Selection, endogeneity and diagnostics.

Run from the exercise folder:
    pytest tests/ -v

Tests are grouped by exercise:
    pytest tests/ -v -k "TestExercise4"
"""

import pytest

from design_checks_starter import (
    e_value,
    e_value_from_points,
    intent_to_treat,
    negative_control,
    placebo_dates,
    simulate_adoption,
    simulate_invitation,
)


# ── Exercise 4 ────────────────────────────────────────────────────────────────

class TestExercise4:

    def test_adopters_versus_rest_overstates_the_effect(self):
        r = intent_to_treat(simulate_invitation())
        assert r["naive (adopters vs rest)"] == pytest.approx(7.2, abs=0.4)

    def test_intent_to_treat_is_diluted_by_incomplete_uptake(self):
        r = intent_to_treat(simulate_invitation())
        assert r["adoption rate"] == pytest.approx(0.396, abs=0.01)
        assert r["intent-to-treat"] == pytest.approx(1.5, abs=0.3)

    def test_scaling_by_adoption_recovers_the_effect(self):
        r = intent_to_treat(simulate_invitation())
        assert r["scaled by adoption"] == pytest.approx(3.9, abs=0.4)

    def test_higher_uptake_raises_itt_but_not_the_scaled_estimate(self):
        low = intent_to_treat(simulate_invitation(uptake_shift=0.5))
        high = intent_to_treat(simulate_invitation(uptake_shift=-0.5))
        assert high["intent-to-treat"] > low["intent-to-treat"]
        assert high["scaled by adoption"] == pytest.approx(low["scaled by adoption"], abs=0.4)


# ── Exercise 5 ────────────────────────────────────────────────────────────────

class TestExercise5:

    def test_confounded_outcome_estimate_is_about_double_the_truth(self):
        r = negative_control(simulate_adoption(confounded=True))
        assert r["outcome"] == pytest.approx(8.0, abs=0.5)

    def test_prior_week_control_detects_the_confounding(self):
        r = negative_control(simulate_adoption(confounded=True), "prior")
        assert r["negative control"] == pytest.approx(4.3, abs=0.5)

    def test_unrelated_control_gives_a_false_sense_of_safety(self):
        r = negative_control(simulate_adoption(confounded=True), "noise")
        assert abs(r["negative control"]) < 0.3

    def test_prior_week_control_passes_when_adoption_is_random(self):
        r = negative_control(simulate_adoption(confounded=False), "prior")
        assert abs(r["negative control"]) < 0.3
        assert r["outcome"] == pytest.approx(3.9, abs=0.4)


# ── Exercise 6 ────────────────────────────────────────────────────────────────

class TestExercise6:

    def test_e_value_of_one_is_one(self):
        assert e_value(1.0) == pytest.approx(1.0)

    def test_e_value_known_value(self):
        # RR = 2 gives 2 + sqrt(2) = 3.414...
        assert e_value(2.0) == pytest.approx(3.4142, abs=1e-3)

    def test_e_value_treats_protective_ratios_symmetrically(self):
        assert e_value(0.5) == pytest.approx(e_value(2.0))

    def test_e_value_for_the_chapter_estimates(self):
        assert e_value_from_points(3.9)["e-value"] == pytest.approx(1.30, abs=0.01)
        assert e_value_from_points(8.3)["e-value"] == pytest.approx(1.48, abs=0.01)

    def test_trend_inflates_the_placebo_average(self):
        _, with_trend = placebo_dates(trend=0.15)
        _, no_trend = placebo_dates(trend=0.0)
        mean = lambda d: sum(d.values()) / len(d)
        assert mean(with_trend) == pytest.approx(0.6, abs=0.15)
        assert abs(mean(no_trend)) < 0.15
