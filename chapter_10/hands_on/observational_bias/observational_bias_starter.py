"""
Chapter 10 - Sections 1-4: Confounding, mediators and colliders
Starter file (Exercises 1-3)

Work through the three exercises in the book to implement each function
marked with TODO. Run pytest tests/ to validate your implementation.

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
    Decompose the naive estimate into the adjusted estimate plus a bias term.

    TODO (Exercise 1):
      Return a dict with these keys:
        naive     - coefficient on d["t"] in a regression of d["y"] on d["t"]
        adjusted  - the same, also controlling for d["hard"]
        gamma     - the coefficient on d["hard"] in the adjusted regression
                    (how much complexity changes success, holding treatment fixed)
        delta     - share of complex queries among treated minus untreated
        bias      - gamma * delta
      The identity naive = adjusted + bias should hold. Use coef() for the
      first two, and np.linalg.lstsq for gamma.
    """
    raise NotImplementedError("Implement bias_decomposition() - Exercise 1")


def confounding_sweep(gaps: Sequence[float] = (0.40, 0.20, 0.0)) -> Dict[float, Dict[str, float]]:
    """
    Decompose the bias as the opt-in gap between complex and easy queries closes.

    TODO (Exercise 1):
      For each gap, call simulate_opt_in with
        p_treat_hard = 0.35 + gap / 2   and   p_treat_easy = 0.35 - gap / 2
      (this keeps the average opt-in rate near 35%), pass the data to
      bias_decomposition(), and return {gap: result}. What happens to the
      naive estimate as the gap reaches zero?
    """
    raise NotImplementedError("Implement confounding_sweep() - Exercise 1")


# ── Exercise 2: Choose the adjustment set ────────────────────────────────────

def adjustment_sets(d: Dict[str, np.ndarray]) -> Dict[str, float]:
    """
    Estimate the effect of agentic mode (in points) under three adjustment sets.

    TODO (Exercise 2):
      Return a dict with three entries, each 100 * the coefficient on d["t"]:
        "complexity"                    - control for d["hard"]
        "complexity + steps"            - also control for d["steps"]
        "complexity + steps + latency"  - also control for d["slow"]
      Then decide which estimate answers "should we keep agentic mode?" and
      which controls are mediators.
    """
    raise NotImplementedError("Implement adjustment_sets() - Exercise 2")


# ── Exercise 3: Find who leaves feedback ─────────────────────────────────────

def feedback_share_by_arm(d: Dict[str, np.ndarray]) -> Dict[str, float]:
    """
    Share of queries that leave feedback (d["k"]) within each outcome-by-arm group.

    TODO (Exercise 3):
      Return a dict with keys "success, agentic", "success, standard",
      "failure, agentic" and "failure, standard". Success is d["y"] and agentic
      is d["t"]. Which group leaves feedback most often, and what does that say
      about who ends up in a feedback-only analysis?
    """
    raise NotImplementedError("Implement feedback_share_by_arm() - Exercise 3")


def collider_estimates(d: Dict[str, np.ndarray]) -> Dict[str, float]:
    """
    Estimates computed only among queries that left feedback.

    TODO (Exercise 3):
      Return a dict with these keys, restricting to rows where d["k"] is True:
        "feedback share"          - share of all queries that left feedback
        "success, all queries"    - mean of d["y"] over all queries
        "success, feedback only"  - mean of d["y"] among feedback-givers
        "adjusted, feedback only" - 100 * coefficient on t, controlling for hard
        "naive, feedback only"    - 100 * coefficient on t, no controls
      Compare the adjusted estimate with the true +4.
    """
    raise NotImplementedError("Implement collider_estimates() - Exercise 3")
