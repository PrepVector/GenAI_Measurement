"""
Chapter 10 - Sections 5-6: Selection, endogeneity and diagnostics
Reference solution (Exercises 4-6)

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
    Three readings of an invitation. Comparing adopters with everyone else mixes
    adoption with motivation. Comparing invited with not invited (intent-to-treat)
    keeps the protection of the random invitation. Dividing the intent-to-treat
    estimate by the adoption rate recovers the effect of adoption, provided the
    invitation affects success only through adoption.
    """
    z, t, y = d["z"], d["t"], d["y"]
    uptake = float(t[z].mean())
    itt = float(y[z].mean() - y[~z].mean())
    return {"adoption rate": uptake,
            "naive (adopters vs rest)": 100 * float(y[t].mean() - y[~t].mean()),
            "intent-to-treat": 100 * itt,
            "scaled by adoption": 100 * itt / uptake}


# ── Exercise 5: Test a negative control ──────────────────────────────────────

def negative_control(d: Dict[str, np.ndarray], control: str = "prior") -> Dict[str, float]:
    """
    Effect of treatment on the outcome and on a negative control, with the same
    adjustment. A control that shares the outcome's confounders shows a nonzero
    'effect' when confounding is present. One that does not, passes either way.
    """
    return {"outcome": 100 * coef(d["y"], d["t"], d["hard"]),
            "negative control": 100 * coef(d[control], d["t"], d["hard"])}


# ── Exercise 6: E-values ─────────────────────────────────────────────────────

def e_value(rr: float) -> float:
    """E-value for a risk ratio: RR + sqrt(RR * (RR - 1)), with RR taken above 1."""
    rr = max(rr, 1 / rr)
    return rr + float(np.sqrt(rr * (rr - 1)))


def e_value_from_points(effect_points: float, baseline: float = 0.70) -> Dict[str, float]:
    """Convert an effect in points on a baseline success rate to a risk ratio and E-value."""
    rr = (baseline + effect_points / 100) / baseline
    return {"risk ratio": rr, "e-value": e_value(rr)}


if __name__ == "__main__":
    print("=== Exercise 4: analyze by assignment ===")
    for shift in (0.5, -0.5):
        r = intent_to_treat(simulate_invitation(uptake_shift=shift))
        print(f"adoption {100 * r['adoption rate']:.1f}%   "
              f"adopters vs rest {r['naive (adopters vs rest)']:+.1f}   "
              f"intent-to-treat {r['intent-to-treat']:+.1f}   "
              f"scaled {r['scaled by adoption']:+.1f}")

    print("\n=== Exercise 5: test a negative control ===")
    adoption = simulate_adoption()
    for control in ("prior", "noise"):
        r = negative_control(adoption, control)
        print(f"control = {control:<6} outcome {r['outcome']:+.1f}   "
              f"negative control {r['negative control']:+.1f}")

    print("\n=== Exercise 6: E-values and placebo dates ===")
    for points in (3.9, 8.3):
        r = e_value_from_points(points)
        print(f"+{points} points   risk ratio {r['risk ratio']:.3f}   "
              f"E-value {r['e-value']:.2f}")
    for trend in (0.15, 0.0):
        real, placebos = placebo_dates(trend=trend)
        v = list(placebos.values())
        print(f"trend {trend:.2f}/week   real {real:+.1f}   "
              f"placebo mean {np.mean(v):+.1f}   range {min(v):+.1f} to {max(v):+.1f}")


# Expected output:
#
# === Exercise 4: analyze by assignment ===
# adoption 39.6%   adopters vs rest +7.2   intent-to-treat +1.5   scaled +3.9
# adoption 60.1%   adopters vs rest +6.4   intent-to-treat +2.4   scaled +3.9
#
# === Exercise 5: test a negative control ===
# control = prior  outcome +8.0   negative control +4.3
# control = noise  outcome +8.0   negative control +0.0
#
# === Exercise 6: E-values and placebo dates ===
# +3.9 points   risk ratio 1.056   E-value 1.30
# +8.3 points   risk ratio 1.119   E-value 1.48
# trend 0.15/week   real +1.7   placebo mean +0.6   range -0.3 to +1.5
# trend 0.00/week   real +1.1   placebo mean +0.0   range -0.9 to +0.9
