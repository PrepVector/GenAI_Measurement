"""
Chapter 10 - Sections 1-4: Confounding, mediators and colliders
Reference solution (Exercises 1-3)

Running example: an agentic RAG assistant. Queries opt in to agentic mode, and
answer success is the outcome. The true effect of agentic mode is +4 points.
Every result is simulated for illustration.

No Anthropic API key required - this exercise uses only NumPy.
"""

from typing import Dict, Sequence

import numpy as np

SEED = 10


# ── Provided helpers and simulators ──────────────────────────────────────────

def coef(y, *cols) -> float:
    """OLS coefficient on the first regressor, with an intercept and optional controls."""
    X = np.column_stack([np.ones(len(y))] + [np.asarray(c, float) for c in cols])
    return float(np.linalg.lstsq(X, np.asarray(y, float), rcond=None)[0][1])


def simulate_opt_in(n: int = 200_000, p_treat_hard: float = 0.55,
                    p_treat_easy: float = 0.15, seed: int = SEED) -> Dict[str, np.ndarray]:
    """Opt-in agentic mode: complex queries opt in more often (Sections 1 and 3)."""
    rng = np.random.default_rng(seed)
    hard = rng.random(n) < 0.40
    t = rng.random(n) < np.where(hard, p_treat_hard, p_treat_easy)
    y = rng.random(n) < np.where(hard, 0.58, 0.82) + 0.04 * t
    return {"hard": hard, "t": t, "y": y}


def simulate_mediators(n: int = 1_000_000, seed: int = SEED) -> Dict[str, np.ndarray]:
    """Agentic mode helps through planning steps and hurts through latency (Section 4).
    k marks queries that left feedback, which both failure and agentic mode make likelier."""
    rng = np.random.default_rng(seed)
    hard = rng.random(n) < 0.40
    t = rng.random(n) < np.where(hard, 0.55, 0.15)
    steps = rng.random(n) < np.where(t, 0.80, 0.20)
    slow = rng.random(n) < np.where(t, 0.60, 0.20)
    p = np.where(hard, 0.58, 0.82) + 0.10 * steps - 0.05 * slow
    y = rng.random(n) < p
    k = rng.random(n) < 0.08 + 0.03 * t + 0.12 * (~y)
    return {"hard": hard, "t": t, "steps": steps, "slow": slow, "y": y, "k": k}


# ── Exercise 1: Weaken the confounding ───────────────────────────────────────

def bias_decomposition(d: Dict[str, np.ndarray]) -> Dict[str, float]:
    """
    Naive = adjusted + gamma * delta, where gamma is the effect of complexity on
    success holding treatment fixed, and delta is the gap in the share of complex
    queries between treated and untreated groups. Both are plain regression and
    difference-in-means quantities, so the identity holds exactly.
    """
    naive = coef(d["y"], d["t"])
    adjusted = coef(d["y"], d["t"], d["hard"])
    X = np.column_stack([np.ones(len(d["y"])), d["t"], d["hard"]])
    gamma = float(np.linalg.lstsq(X, d["y"].astype(float), rcond=None)[0][2])
    delta = float(d["hard"][d["t"]].mean() - d["hard"][~d["t"]].mean())
    return {"naive": naive, "adjusted": adjusted, "gamma": gamma, "delta": delta,
            "bias": gamma * delta}


def confounding_sweep(gaps: Sequence[float] = (0.40, 0.20, 0.0)) -> Dict[float, Dict[str, float]]:
    """Shrink the gap between the opt-in rates of complex and easy queries, keeping
    the average opt-in rate near 35%, and decompose the bias at each gap."""
    out = {}
    for gap in gaps:
        d = simulate_opt_in(p_treat_hard=0.35 + gap / 2, p_treat_easy=0.35 - gap / 2)
        out[gap] = bias_decomposition(d)
    return out


# ── Exercise 2: Choose the adjustment set ────────────────────────────────────

def adjustment_sets(d: Dict[str, np.ndarray]) -> Dict[str, float]:
    """
    Effect of agentic mode, in points, under three adjustment sets. Complexity is
    fixed before treatment, so it is a legitimate control. Planning steps and
    latency are caused by treatment: they are mediators, and controlling for them
    removes part of the effect being measured.
    """
    y, t = d["y"], d["t"]
    return {"complexity": 100 * coef(y, t, d["hard"]),
            "complexity + steps": 100 * coef(y, t, d["hard"], d["steps"]),
            "complexity + steps + latency":
                100 * coef(y, t, d["hard"], d["steps"], d["slow"])}


# ── Exercise 3: Find who leaves feedback ─────────────────────────────────────

def feedback_share_by_arm(d: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Share of queries that leave feedback within each outcome-by-arm group."""
    y, t, k = d["y"], d["t"], d["k"]
    return {"success, agentic": float(k[y & t].mean()),
            "success, standard": float(k[y & ~t].mean()),
            "failure, agentic": float(k[~y & t].mean()),
            "failure, standard": float(k[~y & ~t].mean())}


def collider_estimates(d: Dict[str, np.ndarray]) -> Dict[str, float]:
    """
    Estimates computed only among queries that left feedback. Restricting to them
    conditions on a collider: feedback is caused by both the outcome (failures
    prompt complaints) and the treatment (the plan display draws feedback).
    """
    k = d["k"]
    return {"feedback share": float(k.mean()),
            "success, all queries": float(d["y"].mean()),
            "success, feedback only": float(d["y"][k].mean()),
            "adjusted, feedback only": 100 * coef(d["y"][k], d["t"][k], d["hard"][k]),
            "naive, feedback only": 100 * coef(d["y"][k], d["t"][k])}


if __name__ == "__main__":
    print("=== Exercise 1: weaken the confounding ===")
    for gap, v in confounding_sweep().items():
        print(f"opt-in gap {100 * gap:3.0f} pts   naive {100 * v['naive']:+5.1f}   "
              f"adjusted {100 * v['adjusted']:+5.1f}   "
              f"gamma x delta {100 * v['bias']:+6.1f}")

    print("\n=== Exercise 2: choose the adjustment set ===")
    mediators = simulate_mediators()
    for name, value in adjustment_sets(mediators).items():
        print(f"{name:<30}{value:+5.1f} points")

    print("\n=== Exercise 3: find who leaves feedback ===")
    for name, value in feedback_share_by_arm(mediators).items():
        print(f"feedback share, {name:<18}{100 * value:5.1f}%")
    c = collider_estimates(mediators)
    print(f"success: all queries {100 * c['success, all queries']:.1f}%, "
          f"feedback only {100 * c['success, feedback only']:.1f}%")
    print(f"adjusted effect, feedback only: {c['adjusted, feedback only']:+.1f} points   "
          f"naive: {c['naive, feedback only']:+.1f} points")


# Expected output:
#
# === Exercise 1: weaken the confounding ===
# opt-in gap  40 pts   naive  -6.8   adjusted  +3.9   gamma x delta  -10.8
# opt-in gap  20 pts   naive  -1.4   adjusted  +3.9   gamma x delta   -5.2
# opt-in gap   0 pts   naive  +3.8   adjusted  +3.9   gamma x delta   -0.0
#
# === Exercise 2: choose the adjustment set ===
# complexity                     +3.9 points
# complexity + steps             -2.1 points
# complexity + steps + latency   -0.1 points
#
# === Exercise 3: find who leaves feedback ===
# feedback share, success, agentic    11.0%
# feedback share, success, standard   8.0%
# feedback share, failure, agentic   23.3%
# feedback share, failure, standard  19.9%
# success: all queries 74.6%, feedback only 55.2%
# adjusted effect, feedback only: +8.5 points   naive: -4.8 points
