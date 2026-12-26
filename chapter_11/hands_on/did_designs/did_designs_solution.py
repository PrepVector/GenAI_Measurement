"""
Chapter 11 - Sections 1-3: Difference-in-differences with a comparison group
Solution file (Exercises 1-3)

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
    M = group_means(panel)
    pre, post = list(pre), list(post)
    t_change = M[treated, post].mean() - M[treated, pre].mean()
    c_change = M[control, post].mean() - M[control, pre].mean()
    return {"treated change": t_change, "control change": c_change,
            "did": t_change - c_change,
            "true effect": true_effect(panel, treated, post)}


# ── Exercise 2: Event study and placebo dates ────────────────────────────────

def event_study(panel, treated: int = 0, control: int = 1, ref_week: int = 8,
                weeks: Sequence[int] = range(0, 13)) -> Dict[int, float]:
    """Treated-minus-control gap in each week, relative to the reference week.
    Keys are weeks relative to the treated tier's launch (week 9 is 0)."""
    M = group_means(panel)
    launch = LAUNCH[TIERS[treated]]
    return {w - launch: float((M[treated, w] - M[treated, ref_week])
                              - (M[control, w] - M[control, ref_week])) for w in weeks}


def placebo_dids(panel, fake_weeks: Sequence[int] = range(2, 7), window: int = 2,
                 treated: int = 0, control: int = 1) -> Dict[int, float]:
    """The same comparison at fake launch weeks, with `window` weeks on each side."""
    M = group_means(panel)
    out = {}
    for k in fake_weeks:
        pre, post = slice(k - window, k), slice(k, k + window)
        out[k] = float((M[treated, post].mean() - M[treated, pre].mean())
                       - (M[control, post].mean() - M[control, pre].mean()))
    return out


# ── Exercise 3: Violations of parallel trends ────────────────────────────────

def violation_scenarios(noise_seed: int = 5) -> Dict[str, Dict[str, float]]:
    """Estimate and bias under no violation, a differential trend, anticipation
    and a service effect. Each scenario redraws the weekly noise."""
    scenarios = {"no violation": {}, "differential trend": {"trend": 0.15},
                 "anticipation": {"anticipation": 2}, "service effect": {"service": 1.0}}
    out = {}
    for name, kw in scenarios.items():
        panel = simulate_rollout(noise_seed=noise_seed, **kw)
        r = did_2x2(panel)
        out[name] = {"did": r["did"], "bias": r["did"] - r["true effect"]}
    return out


def trend_adjusted_did(panel, treated: int = 0, control: int = 1,
                       fit_weeks: Sequence[int] = range(0, 9),
                       post: Sequence[int] = range(9, 13)) -> float:
    """Fit a line to the treated-minus-control gap before launch, project it
    forward, and average the departures from the projection after launch."""
    M = group_means(panel)
    gap = M[treated] - M[control]
    fit_weeks = list(fit_weeks)
    slope, intercept = np.polyfit(fit_weeks, gap[fit_weeks], 1)
    return float(np.mean([gap[t] - (intercept + slope * t) for t in post]))


if __name__ == "__main__":
    panel = simulate_rollout()

    print("=== Exercise 1: the 2x2 ===")
    r = did_2x2(panel)
    print(f"Platinum {r['treated change']:+.2f}   Gold {r['control change']:+.2f}   "
          f"DiD {r['did']:+.2f}   true {r['true effect']:+.2f}")

    print("\n=== Exercise 2: event study and placebo dates ===")
    es = event_study(panel)
    print("event study  " + "  ".join(f"{k:+d}:{v:+.2f}" for k, v in es.items()))
    pl = placebo_dids(panel)
    v = list(pl.values())
    print(f"placebo DiDs {', '.join(f'{x:+.2f}' for x in v)}   sd {np.std(v, ddof=1):.2f}")
    print(f"real two-week DiD {placebo_dids(panel, fake_weeks=[9])[9]:+.2f}")

    print("\n=== Exercise 3: violations ===")
    for name, r in violation_scenarios().items():
        print(f"{name:<20} DiD {r['did']:+.2f}   bias {r['bias']:+.2f}")
    p = simulate_rollout(noise_seed=5, trend=0.15)
    print(f"trend-adjusted estimate {trend_adjusted_did(p):+.2f}")


# Expected output:
#
# === Exercise 1: the 2x2 ===
# Platinum +1.96   Gold -0.62   DiD +2.58   true +2.75
#
# === Exercise 2: event study and placebo dates ===
# event study  -9:-0.70  -8:-0.44  -7:-0.51  -6:-0.32  -5:-0.01  -4:-0.38  -3:+0.00  -2:-0.62  -1:+0.00  +0:+1.49  +1:+1.65  +2:+2.86  +3:+3.32
# placebo DiDs +0.16, +0.31, +0.22, -0.03, -0.11   sd 0.17
# real two-week DiD +1.88
#
# === Exercise 3: violations ===
# no violation         DiD +2.70   bias -0.05
# differential trend   DiD +3.30   bias +0.55
# anticipation         DiD +2.20   bias -0.55
# service effect       DiD +3.70   bias +0.95
# trend-adjusted estimate +2.93
