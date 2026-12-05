"""
Chapter 10 - Sections 5-6: Selection, endogeneity and diagnostics
Starter file (Exercises 4-6)

Work through the three exercises in the book to implement each function
marked with TODO. Run pytest tests/ to validate your implementation.

Every result is simulated for illustration. The true effect of agentic mode is
+4 points throughout.

No Anthropic API key required - this exercise uses only NumPy.
"""

from typing import Dict, Tuple

import numpy as np

SEED = 10


# ── Provided helpers and simulators ──────────────────────────────────────────

def coef(y, *cols) -> float:
    """OLS coefficient on the first regressor, with an intercept and optional controls."""
    X = np.column_stack([np.ones(len(y))] + [np.asarray(c, float) for c in cols])
    return float(np.linalg.lstsq(X, np.asarray(y, float), rcond=None)[0][1])


def simulate_invitation(n: int = 1_000_000, uptake_shift: float = 0.5,
                        seed: int = SEED) -> Dict[str, np.ndarray]:
    """A random invitation; adoption depends on unobserved motivation u (Section 5.3).
    A lower uptake_shift means more invited tenants adopt."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=n)
    z = rng.random(n) < 0.5
    t = z & (rng.random(n) < 1 / (1 + np.exp(-(u - uptake_shift))))
    y = rng.random(n) < 0.70 + 0.04 * t + 0.05 * u
    return {"z": z, "t": t, "y": y}


def simulate_adoption(n: int = 1_000_000, confounded: bool = True,
                      seed: int = SEED) -> Dict[str, np.ndarray]:
    """Adoption depends on complexity and, when confounded, on motivation u.
    'prior' is last week's success, which adoption cannot have caused, and
    'noise' is a variable unrelated to motivation (Section 6.4)."""
    rng = np.random.default_rng(seed)
    hard = rng.random(n) < 0.40
    u = rng.normal(size=n)
    logit = (-1.2 + 1.2 * hard + 1.0 * u) if confounded else np.full(n, -0.4)
    t = rng.random(n) < 1 / (1 + np.exp(-logit))
    prior = rng.random(n) < np.clip(np.where(hard, .58, .82) + .05 * u, 0, 1)
    y = rng.random(n) < np.clip(np.where(hard, .58, .82) + .04 * t + .05 * u, 0, 1)
    noise = rng.random(n) < 0.5
    return {"hard": hard, "t": t, "y": y, "prior": prior, "noise": noise}


def placebo_dates(trend: float = 0.15, weeks: int = 40, upgrade: int = 30,
                  effect: float = 2.0, sd: float = 0.8, window: int = 4,
                  seed: int = SEED) -> Tuple[float, Dict[int, float]]:
    """Before/after estimates of a weekly success series at the real upgrade week
    and at placebo weeks before it (Section 6.3)."""
    rng = np.random.default_rng(seed)
    wk = np.arange(weeks)
    s = 66 + trend * wk + effect * (wk >= upgrade) + rng.normal(0, sd, weeks)
    est = lambda day: float(s[day:day + window].mean() - s[day - window:day].mean())
    return est(upgrade), {day: est(day) for day in range(window, upgrade - window + 1)}


# ── Exercise 4: Analyze by assignment ────────────────────────────────────────

def intent_to_treat(d: Dict[str, np.ndarray]) -> Dict[str, float]:
    """
    Three readings of a random invitation z, adoption t and success y.

    TODO (Exercise 4):
      Return a dict with these keys:
        "adoption rate"             - share of invited tenants (z) who adopted (t)
        "naive (adopters vs rest)"  - 100 * (mean y among t) - (mean y among not t)
        "intent-to-treat"           - 100 * (mean y among z) - (mean y among not z)
        "scaled by adoption"        - intent-to-treat divided by the adoption rate
      Which estimate is still protected by the random invitation?
    """
    raise NotImplementedError("Implement intent_to_treat() - Exercise 4")


# ── Exercise 5: Test a negative control ──────────────────────────────────────

def negative_control(d: Dict[str, np.ndarray], control: str = "prior") -> Dict[str, float]:
    """
    Effect of treatment on the outcome and on a negative control.

    TODO (Exercise 5):
      Return {"outcome": ..., "negative control": ...}, each 100 * the
      coefficient on d["t"] with d["hard"] as a control. The outcome is d["y"];
      the negative control is d[control]. Run it with control="prior" and with
      control="noise" and explain why only one detects the confounding.
    """
    raise NotImplementedError("Implement negative_control() - Exercise 5")


# ── Exercise 6: E-values ─────────────────────────────────────────────────────

def e_value(rr: float) -> float:
    """
    E-value for a risk ratio.

    TODO (Exercise 6):
      Take rr above 1 (use 1 / rr if it is below 1) and return
        rr + sqrt(rr * (rr - 1))
      Then apply it to the +3.9 and +8.3 point estimates with
      e_value_from_points(), and rerun placebo_dates(trend=0.0).
    """
    raise NotImplementedError("Implement e_value() - Exercise 6")


def e_value_from_points(effect_points: float, baseline: float = 0.70) -> Dict[str, float]:
    """Convert an effect in points on a baseline success rate to a risk ratio and E-value."""
    rr = (baseline + effect_points / 100) / baseline
    return {"risk ratio": rr, "e-value": e_value(rr)}
