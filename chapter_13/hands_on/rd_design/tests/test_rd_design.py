"""
Tests for Chapter 13 Section 2 - Regression discontinuity.

Run from the exercise folder:
    pytest tests/ -v

Tests are grouped by exercise:
    pytest tests/ -v -k "TestExercise3"
"""

import numpy as np
import pytest

from rd_design_starter import (
    CUTOFF,
    bandwidth_table,
    density_jump,
    donut_estimate,
    local_linear,
    placebo_cutoffs,
    simulate_rd,
)


@pytest.fixture(scope="module")
def clean():
    return simulate_rd()


@pytest.fixture(scope="module")
def manipulated():
    return simulate_rd(manipulate=0.5)


class TestExercise3:
    def test_pooled_gap_is_misleading(self, clean):
        gap = clean["y"][clean["T"] == 1].mean() - clean["y"][clean["T"] == 0].mean()
        assert gap > 8

    def test_local_linear_bandwidth_8(self, clean):
        b, se, n = local_linear(clean["x"], clean["y"], CUTOFF, 8)
        assert b == pytest.approx(3.00, abs=0.05)
        assert se == pytest.approx(0.66, abs=0.05)
        assert n == 1001

    def test_window_size_grows_with_bandwidth(self, clean):
        ns = [local_linear(clean["x"], clean["y"], CUTOFF, h)[2] for h in (3, 8, 30)]
        assert ns == sorted(ns) and ns[0] == 349

    def test_bandwidth_table(self, clean):
        rows = bandwidth_table(clean["x"], clean["y"], CUTOFF, [3, 8, 30])
        assert [r["h"] for r in rows] == [3, 8, 30]
        assert rows[0]["estimate"] == pytest.approx(4.37, abs=0.05)
        assert rows[2]["estimate"] == pytest.approx(3.00, abs=0.05)

    def test_standard_error_shrinks_with_bandwidth(self, clean):
        rows = bandwidth_table(clean["x"], clean["y"], CUTOFF, [3, 8, 30])
        assert rows[0]["se"] > rows[1]["se"] > rows[2]["se"]


class TestExercise4:
    def test_density_clean(self, clean):
        below, above, z = density_jump(clean["x"], CUTOFF)
        assert (below, above) == (228, 249)
        assert abs(z) < 1.96

    def test_density_manipulated(self, manipulated):
        below, above, z = density_jump(manipulated["x"], CUTOFF)
        assert (below, above) == (160, 317)
        assert z > 5

    def test_placebo_cutoffs_near_zero(self, clean):
        out = placebo_cutoffs(clean["x"], clean["y"], CUTOFF, [40, 45, 55, 60])
        assert set(out) == {40, 45, 55, 60}
        for b, se in out.values():
            assert abs(b) < 2 * se + 0.3

    def test_manipulation_biases_the_estimate(self, clean, manipulated):
        a = local_linear(clean["x"], clean["y"], CUTOFF, 10)[0]
        b = local_linear(manipulated["x"], manipulated["y"], CUTOFF, 10)[0]
        assert b > a + 1.0

    def test_donut_reduces_bias_and_widens_interval(self, manipulated):
        full = local_linear(manipulated["x"], manipulated["y"], CUTOFF, 10)
        b, se, n = donut_estimate(manipulated["x"], manipulated["y"], CUTOFF, 10, 4)
        assert b == pytest.approx(3.93, abs=0.1)
        assert abs(b - 3.0) < abs(full[0] - 3.0)
        assert se > 2 * full[1]
