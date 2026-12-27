"""
Tests for Chapter 13 Sections 3-5 - Heterogeneous effects.

Run from the exercise folder:
    pytest tests/ -v

Tests are grouped by exercise:
    pytest tests/ -v -k "TestExercise5"
"""

import numpy as np
import pytest

from heterogeneous_effects_starter import (
    calibration_table,
    crossfit_predictions,
    dr_learner,
    dr_scores,
    fishing_simulation,
    interaction_test,
    policy_value,
    simulate_tenants,
    subgroup_effects,
    targeting_gain,
)


@pytest.fixture(scope="module")
def data():
    d = simulate_tenants()
    d["psi"] = dr_scores(d["X"], d["T"], d["y"])
    return d


@pytest.fixture(scope="module")
def pred(data):
    return crossfit_predictions(data["X"], data["psi"])


class TestExercise5:
    def test_effect_varies(self, data):
        assert data["tau"].mean() == pytest.approx(4.0, abs=0.05)
        assert data["tau"].min() < -2 and data["tau"].max() > 10

    def test_subgroups_by_complexity(self, data):
        rows = subgroup_effects(data["psi"], data["X"][:, 0])
        assert len(rows) == 5 and all(r["n"] == 800 for r in rows)
        assert rows[0]["estimate"] == pytest.approx(1.02, abs=0.05)
        assert rows[4]["estimate"] == pytest.approx(9.12, abs=0.05)
        est = [r["estimate"] for r in rows]
        assert est == sorted(est)

    def test_interaction(self, data):
        b, se = interaction_test(data["y"], data["T"], data["X"])
        assert b == pytest.approx(9.85, abs=0.2)
        assert se == pytest.approx(0.89, abs=0.1)

    def test_fishing_finds_false_subgroups(self):
        out = fishing_simulation(reps=150)
        assert 0.6 < out["mean_significant"] < 1.5
        assert out["p_any"] > 0.5
        assert out["p_any_corrected"] < 0.12
        assert 0.5 < out["mean_max_gap"] < 0.9


class TestExercise6:
    def test_dr_learner_recovers_shape(self, data):
        p = dr_learner(data["X"], data["psi"])
        assert np.corrcoef(p, data["tau"])[0, 1] > 0.85
        assert p.mean() == pytest.approx(4.95, abs=0.1)   # shared upward shift

    def test_crossfit_shape(self, data, pred):
        assert pred.shape == data["tau"].shape
        assert np.corrcoef(pred, data["tau"])[0, 1] > 0.85

    def test_calibration_table(self, data, pred):
        rows = calibration_table(pred, data["psi"], data["tau"])
        assert len(rows) == 5
        assert rows[0]["predicted"] == pytest.approx(1.32, abs=0.1)
        assert rows[4]["measured"] == pytest.approx(8.96, abs=0.2)
        for r in rows:
            assert abs(r["predicted"] - r["measured"]) < 3 * r["se"] + 0.3

    def test_targeting_gain(self, data, pred):
        tau = data["tau"]
        g = targeting_gain(pred, tau, 0.3)
        assert g == pytest.approx(2.13, abs=0.05)
        assert g > 0.3 * tau.mean()
        assert targeting_gain(tau, tau, 0.3) == pytest.approx(2.2, abs=0.05)

    def test_policy_value(self, data, pred):
        everyone = policy_value(pred, data["psi"], data["tau"], 4.0, -99)
        assert everyone["share"] == 1.0
        assert everyone["true"] == pytest.approx(0.0, abs=0.05)
        assert everyone["estimated"] > 0.8
        rule = policy_value(pred, data["psi"], data["tau"], 4.0, 4.0)
        assert rule["share"] == pytest.approx(0.56, abs=0.03)
        assert rule["true"] == pytest.approx(1.04, abs=0.05)
        assert rule["estimated"] > rule["true"]
