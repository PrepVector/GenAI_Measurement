"""
Chapter 11 - Sections 4-5: Staged rollouts and interrupted time series
Starter file (Exercises 4-6)

Every result is simulated for illustration. Exercise 4 uses the three-tier
reranker rollout from Section 1 (true effect +2.0 growing by 0.5 per week for
six weeks). Exercises 5 and 6 use a 52-week series with an upgrade at week 30
whose true effect is +2.0 points.

No Anthropic API key required - this exercise uses only NumPy.
"""

from typing import Dict, Tuple

import numpy as np

SEED = 11
N_USERS = 600
WEEKS = 20
LAUNCH = [9, 13, 17]          # Platinum, Gold, Silver
N_WEEKS_ITS = 52
UPGRADE_WEEK = 30


# ── Provided helpers and simulators ──────────────────────────────────────────

def simulate_group_means(seed: int = SEED, n_users: int = N_USERS) -> Dict[str, np.ndarray]:
    """Weekly average task completion for three tiers, and the true effect by tier and week."""
    rng = np.random.default_rng(seed)
    n = 3 * n_users
    g = np.repeat(np.arange(3), n_users)
    launch = np.array(LAUNCH)[g]
    base = np.array([0.0, -3.0, -6.0])[g]
    user_effect = rng.normal(0, 3.0, n)
    w = np.arange(WEEKS)
    common = 0.10 * w + 1.5 * np.sin(2 * np.pi * w / 13)
    since = w[None, :] - launch[:, None]
    effect = np.where(since >= 0, 2.0 + 0.5 * np.minimum(since, 6), 0.0)
    y = 68 + base[:, None] + common[None, :] + user_effect[:, None] + effect \
        + rng.normal(0, 6.0, (n, WEEKS))
    M = np.array([y[g == i].mean(axis=0) for i in range(3)])
    E = np.array([effect[g == i][0] for i in range(3)])
    return {"M": M, "effect": E}


def simulate_its(seed: int, confound: float = 0.0, rho: float = 0.5,
                 sd: float = 0.8) -> Dict[str, np.ndarray]:
    """A 52-week series with an upgrade at week 30, and a comparison series that
    shares the seasonal cycle and any same-time change (a redesign) but not the upgrade."""
    rng = np.random.default_rng(seed)
    t = np.arange(N_WEEKS_ITS)

    def ar_noise():
        e = rng.normal(0, sd, N_WEEKS_ITS)
        x = np.zeros(N_WEEKS_ITS)
        for i in range(N_WEEKS_ITS):
            x[i] = (rho * x[i - 1] if i else 0.0) + e[i]
        return x

    season = np.sin(2 * np.pi * t / 13)
    post = (t >= UPGRADE_WEEK).astype(float)
    y = 66 + 0.15 * t + season + 2.0 * post + confound * post + ar_noise()
    comparison = 60 + 0.15 * t + season + confound * post + ar_noise()
    return {"t": t, "post": post, "y": y, "comparison": comparison}


# ── Exercise 4: Two-way fixed effects versus cohort-by-week ─────────────────

def twfe_estimate(M: np.ndarray, last_week: int) -> float:
    """Regress tier-week means on tier effects, week effects and a treated indicator
    that switches on at each tier's launch. Returns the coefficient on the indicator."""
    # TODO: Build a design matrix with tier dummies, week dummies (drop week 0) and a treated indicator; solve with np.linalg.lstsq and return the last coefficient.
    raise NotImplementedError


def cohort_week_effects(M: np.ndarray, last_week: int = 16) -> Dict[Tuple[int, int], float]:
    """ATT(cohort, week): the cohort's change since the week before its launch, minus the
    average change in tiers not yet launched. Cohorts with no such tier are skipped."""
    # TODO: For each cohort and week, subtract the mean change of tiers whose launch is later than that week from the cohort's own change since the week before launch.
    raise NotImplementedError


def summarize(effects: Dict[Tuple[int, int], float], E: np.ndarray) -> Dict[str, object]:
    """Overall, by-cohort and by-weeks-since-launch averages, with the matching truth."""
    # TODO: Average the effects overall, by cohort and by weeks since launch, pairing each with the true effect from E.
    raise NotImplementedError


# ── Exercise 5: Segmented regression ─────────────────────────────────────────

def segmented_fit(series: Dict[str, np.ndarray], values: np.ndarray = None,
                  seasonal: bool = True) -> Dict[str, float]:
    """Regress the series on time, a post-upgrade indicator, time since upgrade, and
    (optionally) a quarterly sine and cosine. Returns the level and slope changes."""
    # TODO: Build columns for the intercept, time, post, post*(t-30) and the optional sine and cosine; solve with lstsq and read coefficients 2 and 3.
    raise NotImplementedError


def durbin_watson(series: Dict[str, np.ndarray]) -> float:
    """Durbin-Watson statistic of the residuals from the segmented regression."""
    # TODO: Fit the same model, take the residuals, and return sum(diff(res)**2) / sum(res**2).
    raise NotImplementedError


# ── Exercise 6: Comparison series and repeated runs ─────────────────────────

def naive_before_after(series: Dict[str, np.ndarray], weeks: int = 4) -> float:
    """Average of the `weeks` weeks after the upgrade minus the `weeks` weeks before."""
    # TODO: Mean of the weeks after the upgrade minus mean of the same number of weeks before it.
    raise NotImplementedError


def compare_methods(runs: int = 500, confound: float = 1.0) -> Dict[str, Tuple[float, float]]:
    """Average and standard deviation of each method's estimate over `runs` simulated series."""
    # TODO: For each seed, compute the four estimates and report the mean and standard deviation over runs; the comparison-series method fits segmented_fit to y minus comparison.
    raise NotImplementedError
