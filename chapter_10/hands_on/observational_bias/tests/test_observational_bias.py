"""
Tests for Chapter 10 Sections 1-4 - Confounding, mediators and colliders.

Run from the exercise folder:
    pytest tests/ -v

Tests are grouped by exercise:
    pytest tests/ -v -k "TestExercise1"
"""

import pytest

from observational_bias_starter import (
    adjustment_sets,
    bias_decomposition,
    collider_estimates,
    confounding_sweep,
    feedback_share_by_arm,
    simulate_mediators,
    simulate_opt_in,
)


@pytest.fixture(scope="module")
def mediators():
    return simulate_mediators()


# ── Exercise 1 ────────────────────────────────────────────────────────────────

class TestExercise1:

    def test_naive_estimate_has_the_wrong_sign(self):
        r = bias_decomposition(simulate_opt_in())
        assert r["naive"] == pytest.approx(-0.0685, abs=0.002)

    def test_adjusted_estimate_is_close_to_true_effect(self):
        r = bias_decomposition(simulate_opt_in())
        assert r["adjusted"] == pytest.approx(0.0391, abs=0.002)

    def test_bias_terms(self):
        r = bias_decomposition(simulate_opt_in())
        assert r["gamma"] == pytest.approx(-0.2404, abs=0.002)
        assert r["delta"] == pytest.approx(0.4475, abs=0.005)

    def test_identity_naive_equals_adjusted_plus_bias(self):
        r = bias_decomposition(simulate_opt_in())
        assert r["naive"] == pytest.approx(r["adjusted"] + r["bias"], abs=1e-9)

    def test_sweep_naive_converges_on_adjusted_as_gap_closes(self):
        sweep = confounding_sweep()
        assert sweep[0.40]["naive"] < 0 < sweep[0.0]["naive"]
        assert abs(sweep[0.0]["naive"] - sweep[0.0]["adjusted"]) < 0.002
        assert abs(sweep[0.0]["bias"]) < 0.002

    def test_sweep_adjusted_estimate_does_not_depend_on_the_gap(self):
        sweep = confounding_sweep()
        for gap in (0.40, 0.20, 0.0):
            assert sweep[gap]["adjusted"] == pytest.approx(0.039, abs=0.004)


# ── Exercise 2 ────────────────────────────────────────────────────────────────

class TestExercise2:

    def test_complexity_only_recovers_the_total_effect(self, mediators):
        assert adjustment_sets(mediators)["complexity"] == pytest.approx(3.9, abs=0.3)

    def test_controlling_for_planning_steps_flips_the_sign(self, mediators):
        assert adjustment_sets(mediators)["complexity + steps"] == pytest.approx(-2.1, abs=0.3)

    def test_controlling_for_both_mediators_leaves_about_zero(self, mediators):
        est = adjustment_sets(mediators)["complexity + steps + latency"]
        assert abs(est) < 0.4

    def test_returns_three_adjustment_sets(self, mediators):
        assert len(adjustment_sets(mediators)) == 3


# ── Exercise 3 ────────────────────────────────────────────────────────────────

class TestExercise3:

    def test_failures_leave_feedback_more_often_than_successes(self, mediators):
        s = feedback_share_by_arm(mediators)
        assert s["failure, standard"] > 2 * s["success, standard"]

    def test_agentic_mode_raises_the_feedback_rate_among_successes(self, mediators):
        s = feedback_share_by_arm(mediators)
        assert s["success, agentic"] == pytest.approx(0.110, abs=0.005)
        assert s["success, standard"] == pytest.approx(0.080, abs=0.005)

    def test_feedback_sample_is_unrepresentative(self, mediators):
        c = collider_estimates(mediators)
        assert c["feedback share"] == pytest.approx(0.12, abs=0.005)
        assert c["success, all queries"] == pytest.approx(0.746, abs=0.005)
        assert c["success, feedback only"] == pytest.approx(0.552, abs=0.005)

    def test_adjusted_estimate_among_feedback_givers_is_more_than_double_the_truth(self, mediators):
        assert collider_estimates(mediators)["adjusted, feedback only"] == pytest.approx(8.5, abs=0.6)

    def test_naive_estimate_among_feedback_givers_has_the_wrong_sign(self, mediators):
        assert collider_estimates(mediators)["naive, feedback only"] == pytest.approx(-4.8, abs=0.6)
