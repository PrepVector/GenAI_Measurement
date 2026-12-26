"""
Tests for Chapter 12 Sections 1-3 - Propensity scores, matching, weighting
and doubly robust estimation.

Run from the exercise folder:
    pytest tests/ -v

Tests are grouped by exercise:
    pytest tests/ -v -k "TestExercise1"
"""

import numpy as np
import pytest

from propensity_adjustment_starter import (
    aipw_ate,
    double_robust_grid,
    effective_sample_size,
    hajek_ate,
    ipw_ate_unnormalized,
    ipw_att,
    match_att,
    matched_smd,
    overlap_summary,
    propensity,
    simulate_tenants,
    smd,
    trim,
)


@pytest.fixture(scope="module")
def data():
    d = simulate_tenants()
    d["e"] = propensity(d["X"], d["T"])
    return d


@pytest.fixture(scope="module")
def grid():
    return double_robust_grid(n_rep=20)


# ── Exercise 1 ────────────────────────────────────────────────────────────────

class TestExercise1:
    def test_scores_are_probabilities(self, data):
        e = data["e"]
        assert e.shape == data["T"].shape
        assert np.all((e > 0) & (e < 1))

    def test_scores_separate_the_groups(self, data):
        e, T = data["e"], data["T"]
        assert e[T == 1].mean() > e[T == 0].mean() + 0.3

    def test_average_score_matches_adoption_rate(self, data):
        # logistic regression with an intercept reproduces the overall rate
        assert abs(data["e"].mean() - data["T"].mean()) < 1e-3

    def test_overlap_summary(self, data):
        s = overlap_summary(data["e"], data["T"])
        assert s["median treated"] == pytest.approx(0.76, abs=0.01)
        assert s["median control"] == pytest.approx(0.17, abs=0.01)
        assert s["share below 0.1"] == pytest.approx(0.20, abs=0.01)
        assert s["share above 0.9"] == pytest.approx(0.14, abs=0.01)
        assert s["trimmed"] == 623
        assert s["trimmed treated"] == 297

    def test_trimming_more_removes_more(self, data):
        a = overlap_summary(data["e"], data["T"], 0.02)["trimmed"]
        b = overlap_summary(data["e"], data["T"], 0.10)["trimmed"]
        assert a == 127 and b > a


# ── Exercise 2 ────────────────────────────────────────────────────────────────

class TestExercise2:
    def test_matching_with_replacement(self, data):
        att, pairs = match_att(data["e"], data["T"], data["y"])
        assert len(pairs) == 1741
        assert len(set(pairs[:, 1])) == 590
        assert att == pytest.approx(5.0, abs=0.05)

    def test_matched_controls_are_untreated(self, data):
        _, pairs = match_att(data["e"], data["T"], data["y"])
        assert np.all(data["T"][pairs[:, 0]] == 1)
        assert np.all(data["T"][pairs[:, 1]] == 0)

    def test_without_replacement_uses_each_control_once(self, data):
        att, pairs = match_att(data["e"], data["T"], data["y"], replace=False)
        assert len(pairs) == 915
        assert len(set(pairs[:, 1])) == 915
        assert att == pytest.approx(3.88, abs=0.05)

    def test_tighter_caliper_matches_fewer(self, data):
        _, wide = match_att(data["e"], data["T"], data["y"], caliper_sd=0.2)
        _, tight = match_att(data["e"], data["T"], data["y"], caliper_sd=0.02)
        assert len(tight) < len(wide)

    def test_raw_smd(self, data):
        X, T = data["X"], data["T"]
        assert smd(X[:, 0], T) == pytest.approx(1.59, abs=0.02)
        assert smd(X[:, 4], T) == pytest.approx(0.21, abs=0.02)

    def test_weighted_smd_is_balanced(self, data):
        e, T, X = data["e"], data["T"], data["X"]
        w = np.where(T == 1, 1.0, e / (1 - e))
        assert abs(smd(X[:, 0], T, w)) < 0.1

    def test_matching_balances_complexity(self, data):
        _, pairs = match_att(data["e"], data["T"], data["y"])
        assert abs(matched_smd(data["X"][:, 0], data["T"], pairs)) < 0.05


# ── Exercise 3 ────────────────────────────────────────────────────────────────

class TestExercise3:
    def test_att_weighting(self, data):
        att, w = ipw_att(data["e"], data["T"], data["y"])
        assert att == pytest.approx(5.27, abs=0.05)
        assert np.all(w[data["T"] == 1] == 1.0)
        assert w[data["T"] == 0].max() == pytest.approx(77, abs=1)

    def test_effective_sample_size(self, data):
        _, w = ipw_att(data["e"], data["T"], data["y"])
        n_eff = effective_sample_size(w[data["T"] == 0])
        assert n_eff == pytest.approx(138, abs=2)
        assert effective_sample_size(np.ones(10)) == pytest.approx(10)

    def test_hajek_ate_and_trimming(self, data):
        e, T, y = data["e"], data["T"], data["y"]
        assert hajek_ate(e, T, y) == pytest.approx(5.22, abs=0.05)
        k = trim(e, 0.05)
        assert k.sum() == 3377
        assert hajek_ate(e[k], T[k], y[k]) == pytest.approx(4.41, abs=0.05)

    def test_unnormalized_estimator_is_unstable(self, data):
        e, T, y = data["e"], data["T"], data["y"]
        vals = []
        for lo in (0.0, 0.05, 0.10):
            k = trim(e, lo) if lo else np.ones(len(e), bool)
            vals.append(ipw_ate_unnormalized(e[k], T[k], y[k]))
        assert max(vals) - min(vals) > 3.0


# ── Exercise 4 ────────────────────────────────────────────────────────────────

class TestExercise4:
    def test_aipw_on_opt_in_data(self, data):
        est, se = aipw_ate(data["X"], data["T"], data["y"])
        assert est == pytest.approx(4.94, abs=0.05)
        assert se == pytest.approx(0.24, abs=0.03)

    def test_estimate_is_close_to_truth_without_hidden_confounder(self):
        d = simulate_tenants(hidden=0.0)
        est, _ = aipw_ate(d["X"], d["T"], d["y"])
        assert abs(est - 4.0) < 0.6

    def test_all_correct(self, grid):
        for v in grid["both right"].values():
            assert v == pytest.approx(4.0, abs=0.25)

    def test_one_model_wrong_breaks_only_that_estimator(self, grid):
        assert grid["outcome wrong"]["regression"] < 3.2
        assert grid["outcome wrong"]["weighting"] == pytest.approx(4.0, abs=0.25)
        assert grid["propensity wrong"]["weighting"] < 3.2
        assert grid["propensity wrong"]["regression"] == pytest.approx(4.0, abs=0.25)

    def test_doubly_robust_survives_one_wrong_model(self, grid):
        assert grid["outcome wrong"]["doubly robust"] == pytest.approx(4.0, abs=0.3)
        assert grid["propensity wrong"]["doubly robust"] == pytest.approx(4.0, abs=0.3)

    def test_both_wrong_is_biased(self, grid):
        assert grid["both wrong"]["doubly robust"] < 3.3
