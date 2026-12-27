"""
Chapter 12 - Sections 1-3: Propensity scores, matching, weighting and doubly
robust estimation
Solution file (Exercises 1-4)

Every result is simulated for illustration. 4,000 enterprise tenants choose
whether to turn on an agentic mode. The true effect on task success is +4.0
points for everyone. Tenants with complex queries are far more likely to opt
in, and so are more mature tenants. Maturity is not recorded, so every method
that adjusts for the five recorded covariates is expected to land about one
point above the truth.

No Anthropic API key required - this exercise uses only NumPy.
"""

import bisect
from typing import Dict, Tuple

import numpy as np

SEED = 11
TRUE_EFFECT = 4.0


# ── Provided helpers and simulator ───────────────────────────────────────────

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def logit(p):
    return np.log(p / (1 - p))


def simulate_tenants(n: int = 4000, seed: int = SEED, tau: float = TRUE_EFFECT,
                     hidden: float = 1.0, step: float = 0.0) -> Dict[str, np.ndarray]:
    """Tenants with five recorded covariates, an unrecorded maturity and an
    opt-in choice.

    hidden  strength of the unrecorded maturity (0 removes it)
    step    adds a jump for tenants with under 14 months of tenure, in both
            adoption and success (used in Exercise 4)
    Columns of X: complexity, volume, tenure, size (0/1/2), prior features.
    """
    rng = np.random.default_rng(seed)
    m = rng.normal(size=n)
    c = rng.beta(1.3, 1.5, size=n)
    tenure = np.clip(rng.gamma(3, 8, size=n), 1, 120)
    size = rng.choice([0, 1, 2], size=n, p=[0.5, 0.3, 0.2])
    prior = (rng.random(n) < sigmoid(-0.3 + 0.8 * m)).astype(float)
    vol = 0.7 * m + rng.normal(0, 0.7, size=n)
    young = (tenure < 14).astype(float)
    lt = (-0.5 + 8.0 * (c - 0.5) + 3.0 * (c - 0.5) ** 2 + 0.6 * hidden * m
          + 0.35 * (tenure - 24) / 20 + 0.4 * prior + 0.2 * size + 1.5 * step * young)
    T = (rng.random(n) < sigmoid(lt)).astype(int)
    y = (88 - 32 * c - 6 * c ** 2 + 3.5 * hidden * m + 0.5 * (tenure - 24) / 20
         + 0.8 * size - 7.0 * step * young + rng.normal(0, 3.5, size=n) + tau * T)
    X = np.column_stack([c, vol, tenure, size, prior])
    return {"X": X, "T": T, "y": y}


def design(X: np.ndarray, flexible: bool = True, step: bool = False) -> np.ndarray:
    """Design matrix: intercept, the five covariates (size as two dummies),
    plus complexity squared when `flexible` and a young-tenant indicator when
    `step`."""
    c, vol, ten, size, prior = X.T
    cols = [c, vol, (ten - 24) / 20, (size == 1).astype(float), (size == 2).astype(float), prior]
    if flexible:
        cols.append(c ** 2)
    if step:
        cols.append((ten < 14).astype(float))
    return np.column_stack([np.ones(len(c))] + cols)


def fit_logit(Z: np.ndarray, t: np.ndarray, iters: int = 25) -> np.ndarray:
    """Logistic regression by iteratively reweighted least squares."""
    b = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = sigmoid(Z @ b)
        W = p * (1 - p) + 1e-9
        b = b + np.linalg.solve(Z.T @ (Z * W[:, None]) + 1e-6 * np.eye(Z.shape[1]), Z.T @ (t - p))
    return b


def ols_fit(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(Z, y, rcond=None)[0]


# ── Exercise 1: Propensity score and overlap ─────────────────────────────────

def propensity(X: np.ndarray, T: np.ndarray, flexible: bool = True, step: bool = False) -> np.ndarray:
    """Estimated probability of choosing agentic mode for every tenant."""
    # TODO: implement propensity (see the docstring)
    raise NotImplementedError


def overlap_summary(e: np.ndarray, T: np.ndarray, lo: float = 0.05) -> Dict[str, float]:
    """Median score by group, share of tenants below 0.1 and above 0.9, and
    how many tenants (and how many agentic ones) trimming at `lo` removes."""
    # TODO: implement overlap summary (see the docstring)
    raise NotImplementedError


# ── Exercise 2: Matching and balance ─────────────────────────────────────────

def match_att(e: np.ndarray, T: np.ndarray, y: np.ndarray, caliper_sd: float = 0.2,
              replace: bool = True) -> Tuple[float, np.ndarray]:
    """1:1 nearest-neighbor matching on the logit score with a caliper (in
    standard deviations of the logit score). Treated tenants are visited from
    the highest score to the lowest, which only matters without replacement.
    Returns the effect on the treated and an array of (treated index, control
    index) pairs."""
    # TODO: implement match att (see the docstring)
    raise NotImplementedError


def smd(v: np.ndarray, T: np.ndarray, w: np.ndarray = None) -> float:
    """Standardized difference in means (treated minus control), with optional
    weights, divided by the square root of the average of the two group
    variances."""
    # TODO: implement smd (see the docstring)
    raise NotImplementedError


def matched_smd(v: np.ndarray, T: np.ndarray, pairs: np.ndarray) -> float:
    """Standardized difference after matching: mean gap within pairs divided by
    the same pooled standard deviation as the raw difference."""
    # TODO: implement matched smd (see the docstring)
    raise NotImplementedError


# ── Exercise 3: Weighting ────────────────────────────────────────────────────

def ipw_att(e: np.ndarray, T: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray]:
    """Effect on the treated: treated tenants weigh 1, controls e/(1-e), with
    the control mean normalized by the sum of its weights."""
    # TODO: implement ipw att (see the docstring)
    raise NotImplementedError


def hajek_ate(e: np.ndarray, T: np.ndarray, y: np.ndarray) -> float:
    """Effect on all tenants with weights normalized within each group."""
    # TODO: implement hajek ate (see the docstring)
    raise NotImplementedError


def ipw_ate_unnormalized(e: np.ndarray, T: np.ndarray, y: np.ndarray) -> float:
    """The textbook inverse probability weighted mean difference, with no
    normalization."""
    # TODO: implement ipw ate unnormalized (see the docstring)
    raise NotImplementedError


def effective_sample_size(w: np.ndarray) -> float:
    """(sum of weights)^2 divided by the sum of squared weights."""
    # TODO: implement effective sample size (see the docstring)
    raise NotImplementedError


def trim(e: np.ndarray, lo: float = 0.05) -> np.ndarray:
    """Boolean mask of tenants with a score strictly between lo and 1-lo."""
    # TODO: implement trim (see the docstring)
    raise NotImplementedError


# ── Exercise 4: Doubly robust estimation ─────────────────────────────────────

def aipw_ate(X: np.ndarray, T: np.ndarray, y: np.ndarray, K: int = 5, flex_ps: bool = True,
             flex_out: bool = True, step_ps: bool = False, step_out: bool = False,
             clip: float = 0.02, seed: int = 0) -> Tuple[float, float]:
    """Augmented inverse probability weighted estimate of the effect on all
    tenants, with K-fold cross-fitting. Returns (estimate, standard error).

    For each held-out fold, fit the logistic propensity model and the two
    outcome regressions (treated, control) on the other folds, then average
        m1 - m0 + T*(y - m1)/e - (1-T)*(y - m0)/(1-e)
    over all tenants. Clip the score to [clip, 1-clip]."""
    # TODO: implement aipw ate (see the docstring)
    raise NotImplementedError


def double_robust_grid(n_rep: int = 40, n: int = 4000, seed0: int = 1000) -> Dict[str, Dict[str, float]]:
    """Average estimate of regression, weighting and doubly robust estimation
    over `n_rep` simulated data sets with no hidden confounder and a step in
    tenure (simulate_tenants(hidden=0, step=1)). 'Right' models include the
    squared complexity and the young-tenant indicator; 'wrong' models include
    neither. Returns {scenario: {method: average}} for the four scenarios
    'both right', 'outcome wrong', 'propensity wrong' and 'both wrong'."""
    # TODO: implement double robust grid (see the docstring)
    raise NotImplementedError
