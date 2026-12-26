"""
Chapter 11 - Sections 1-3: Difference-in-differences with a comparison group
Starter file (Exercises 1-3)

Every result is simulated for illustration. A new reranker reaches three
customer tiers in weeks 9 (Platinum), 13 (Gold) and 17 (Silver). Its true
effect is +2.0 points in the first week and grows by 0.5 points per week for
six weeks.

No Anthropic API key required - this exercise uses only NumPy.
"""

from typing import Dict, List, Sequence

import numpy as np

SEED = 11
N_USERS = 600
WEEKS = 20
LAUNCH = {"Platinum": 9, "Gold": 13, "Silver": 17}
TIERS = list(LAUNCH)


# ── Provided helpers and simulators ──────────────────────────────────────────

def simulate_rollout(seed: int = SEED, noise_seed: int = None, trend: float = 0.0,
                     anticipation: int = 0, service: float = 0.0,
                     n_users: int = N_USERS) -> Dict[str, np.ndarray]:
    """Weekly task completion for users in three tiers (Section 1.1).

    trend        extra weekly drift for Platinum only (Section 3.2)
    anticipation weeks before launch in which Platinum users already gain 1 point
    service      points added to Platinum from its launch week onward
    noise_seed   redraw the weekly noise, keeping the same users
    """
    rng = np.random.default_rng(seed)
    n = 3 * n_users
    g = np.repeat(np.arange(3), n_users)
    launch = np.array([9, 13, 17])[g]
    base = np.array([0.0, -3.0, -6.0])[g]
    user_effect = rng.normal(0, 3.0, n)
    w = np.arange(WEEKS)
    common = 0.10 * w + 1.5 * np.sin(2 * np.pi * w / 13)
    since = w[None, :] - launch[:, None]
    effect = np.where(since >= 0, 2.0 + 0.5 * np.minimum(since, 6), 0.0)
    noise_rng = rng if noise_seed is None else np.random.default_rng(noise_seed)
    noise = noise_rng.normal(0, 6.0, (n, WEEKS))
    y = 68 + base[:, None] + common[None, :] + user_effect[:, None] + effect + noise
    plat = (g == 0)[:, None]
    y = y + plat * (trend * w[None, :])
    if anticipation:
        y = y + plat * ((w >= 9 - anticipation) & (w < 9)) * 1.0
    y = y + plat * (w >= 9) * service
    return {"y": y, "g": g, "effect": effect, "launch": launch}


def group_means(panel: Dict[str, np.ndarray]) -> np.ndarray:
    """Average task completion by tier (rows) and week (columns)."""
    return np.array([panel["y"][panel["g"] == i].mean(axis=0) for i in range(3)])


def true_effect(panel: Dict[str, np.ndarray], tier: int, weeks: Sequence[int]) -> float:
    """The average true effect for a tier over the given weeks."""
    return float(panel["effect"][panel["g"] == tier][:, list(weeks)].mean())


# ── Exercise 1: Reproduce the 2x2 ────────────────────────────────────────────

def did_2x2(panel, treated: int = 0, control: int = 1,
            pre: Sequence[int] = range(5, 9), post: Sequence[int] = range(9, 13)) -> Dict[str, float]:
    """Before-and-after change in each tier, their difference, and the truth."""
    # TODO: Average the treated and control tiers over the pre and post weeks, take each change, subtract, and compare with true_effect().
    raise NotImplementedError


# ── Exercise 2: Event study and placebo dates ────────────────────────────────

def event_study(panel, treated: int = 0, control: int = 1, ref_week: int = 8,
                weeks: Sequence[int] = range(0, 13)) -> Dict[int, float]:
    """Treated-minus-control gap in each week, relative to the reference week.
    Keys are weeks relative to the treated tier's launch (week 9 is 0)."""
    # TODO: For each week, (treated - treated at ref_week) - (control - control at ref_week). Key by week minus the launch week.
    raise NotImplementedError


def placebo_dids(panel, fake_weeks: Sequence[int] = range(2, 7), window: int = 2,
                 treated: int = 0, control: int = 1) -> Dict[int, float]:
    """The same comparison at fake launch weeks, with `window` weeks on each side."""
    # TODO: At each fake week k, compare the window before k with the window from k, for both tiers, and take the difference of differences.
    raise NotImplementedError


# ── Exercise 3: Violations of parallel trends ────────────────────────────────

def violation_scenarios(noise_seed: int = 5) -> Dict[str, Dict[str, float]]:
    """Estimate and bias under no violation, a differential trend, anticipation
    and a service effect. Each scenario redraws the weekly noise."""
    # TODO: Simulate each scenario with noise_seed, call did_2x2, and report the estimate and its difference from the true effect.
    raise NotImplementedError


def trend_adjusted_did(panel, treated: int = 0, control: int = 1,
                       fit_weeks: Sequence[int] = range(0, 9),
                       post: Sequence[int] = range(9, 13)) -> float:
    """Fit a line to the treated-minus-control gap before launch, project it
    forward, and average the departures from the projection after launch."""
    # TODO: Fit a line to the treated-minus-control gap in fit_weeks with np.polyfit, project it into post, and average the departures.
    raise NotImplementedError
