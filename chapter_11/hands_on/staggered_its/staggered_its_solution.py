"""
Chapter 11 - Sections 4-5: Staged rollouts and interrupted time series
Solution file (Exercises 4-6)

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
    weeks = last_week + 1
    rows, y = [], []
    for i in range(3):
        for t in range(weeks):
            row = np.zeros(3 + (weeks - 1) + 1)
            row[i] = 1.0
            if t > 0:
                row[3 + t - 1] = 1.0
            row[-1] = float(t >= LAUNCH[i])
            rows.append(row)
            y.append(M[i, t])
    return float(np.linalg.lstsq(np.array(rows), np.array(y), rcond=None)[0][-1])


def cohort_week_effects(M: np.ndarray, last_week: int = 16) -> Dict[Tuple[int, int], float]:
    """ATT(cohort, week): the cohort's change since the week before its launch, minus the
    average change in tiers not yet launched. Cohorts with no such tier are skipped."""
    out = {}
    for i, start in enumerate(LAUNCH):
        for t in range(start, last_week + 1):
            controls = [j for j, s in enumerate(LAUNCH) if s > t]
            if not controls:
                continue
            out[(i, t)] = float((M[i, t] - M[i, start - 1])
                                - np.mean([M[j, t] - M[j, start - 1] for j in controls]))
    return out


def summarize(effects: Dict[Tuple[int, int], float], E: np.ndarray) -> Dict[str, object]:
    """Overall, by-cohort and by-weeks-since-launch averages, with the matching truth."""
    truth = {k: float(E[k[0], k[1]]) for k in effects}
    by_cohort, by_since = {}, {}
    for (i, t), a in effects.items():
        by_cohort.setdefault(i, []).append((a, truth[(i, t)]))
        by_since.setdefault(t - LAUNCH[i], []).append((a, truth[(i, t)]))
    mean2 = lambda pairs: tuple(float(np.mean(x)) for x in zip(*pairs))
    return {"overall": mean2(list(zip(effects.values(), truth.values()))),
            "by cohort": {i: mean2(v) for i, v in by_cohort.items()},
            "by weeks since launch": {k: mean2(v) for k, v in sorted(by_since.items())}}


# ── Exercise 5: Segmented regression ─────────────────────────────────────────

def segmented_fit(series: Dict[str, np.ndarray], values: np.ndarray = None,
                  seasonal: bool = True) -> Dict[str, float]:
    """Regress the series on time, a post-upgrade indicator, time since upgrade, and
    (optionally) a quarterly sine and cosine. Returns the level and slope changes."""
    t, post = series["t"], series["post"]
    y = series["y"] if values is None else values
    cols = [np.ones(len(t)), t, post, post * (t - UPGRADE_WEEK)]
    if seasonal:
        cols += [np.sin(2 * np.pi * t / 13), np.cos(2 * np.pi * t / 13)]
    X = np.column_stack(cols)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return {"level change": float(b[2]), "slope change": float(b[3])}


def durbin_watson(series: Dict[str, np.ndarray]) -> float:
    """Durbin-Watson statistic of the residuals from the segmented regression."""
    t, post, y = series["t"], series["post"], series["y"]
    X = np.column_stack([np.ones(len(t)), t, post, post * (t - UPGRADE_WEEK),
                         np.sin(2 * np.pi * t / 13), np.cos(2 * np.pi * t / 13)])
    res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return float(np.sum(np.diff(res) ** 2) / np.sum(res ** 2))


# ── Exercise 6: Comparison series and repeated runs ─────────────────────────

def naive_before_after(series: Dict[str, np.ndarray], weeks: int = 4) -> float:
    """Average of the `weeks` weeks after the upgrade minus the `weeks` weeks before."""
    y = series["y"]
    return float(y[UPGRADE_WEEK:UPGRADE_WEEK + weeks].mean()
                 - y[UPGRADE_WEEK - weeks:UPGRADE_WEEK].mean())


def compare_methods(runs: int = 500, confound: float = 1.0) -> Dict[str, Tuple[float, float]]:
    """Average and standard deviation of each method's estimate over `runs` simulated series."""
    est = {"naive four-week": [], "no seasonal terms": [], "seasonal terms": [],
           "seasonal terms + comparison series": []}
    for s in range(runs):
        d = simulate_its(s, confound=confound)
        est["naive four-week"].append(naive_before_after(d))
        est["no seasonal terms"].append(segmented_fit(d, seasonal=False)["level change"])
        est["seasonal terms"].append(segmented_fit(d)["level change"])
        diff = d["y"] - d["comparison"]
        est["seasonal terms + comparison series"].append(
            segmented_fit(d, values=diff)["level change"])
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in est.items()}


if __name__ == "__main__":
    sim = simulate_group_means()
    M, E = sim["M"], sim["effect"]

    print("=== Exercise 4: staged rollout ===")
    for last in (16, 19):
        treated = [(i, t) for i in range(3) for t in range(last + 1) if t >= LAUNCH[i]]
        truth = np.mean([E[i, t] for i, t in treated])
        print(f"weeks 0-{last}   two-way fixed effects {twfe_estimate(M, last):+.2f}   "
              f"true average {truth:+.2f}")
    s = summarize(cohort_week_effects(M), E)
    print(f"cohort-by-week overall {s['overall'][0]:+.2f}   true {s['overall'][1]:+.2f}")
    for i, (a, tr) in s["by cohort"].items():
        print(f"cohort {['Platinum', 'Gold'][i]:<9} estimate {a:+.2f}   true {tr:+.2f}")
    print("by weeks since launch  " + "  ".join(
        f"{k}:{a:+.2f}" for k, (a, _) in s["by weeks since launch"].items()))

    print("\n=== Exercise 5: segmented regression ===")
    d = simulate_its(0)
    r = segmented_fit(d)
    print(f"seed 0   level {r['level change']:+.2f}   slope {r['slope change']:+.2f}   "
          f"Durbin-Watson {durbin_watson(d):.2f}")
    print(f"seed 0 without seasonal terms   level "
          f"{segmented_fit(d, seasonal=False)['level change']:+.2f}")
    levels = [segmented_fit(simulate_its(k))["level change"] for k in range(5)]
    print(f"seeds 0-4 level change   min {min(levels):+.1f}   max {max(levels):+.1f}")

    print("\n=== Exercise 6: comparison series ===")
    for name, (m, sd) in compare_methods().items():
        print(f"{name:<36} mean {m:+.2f}   sd {sd:.2f}")
    m, sd = compare_methods(confound=0.0)["seasonal terms"]
    print(f"{'seasonal terms, no redesign':<36} mean {m:+.2f}   sd {sd:.2f}")


# Expected output:
#
# === Exercise 4: staged rollout ===
# weeks 0-16   two-way fixed effects +2.94   true average +3.38
# weeks 0-19   two-way fixed effects +2.55   true average +3.64
# cohort-by-week overall +3.20   true +3.38
# cohort Platinum  estimate +3.48   true +3.69
# cohort Gold      estimate +2.62   true +2.75
# by weeks since launch  0:+1.77  1:+2.28  2:+2.89  3:+3.44  4:+3.66  5:+4.38  6:+4.59  7:+4.97
#
# === Exercise 5: segmented regression ===
# seed 0   level +1.60   slope +0.12   Durbin-Watson 0.97
# seed 0 without seasonal terms   level +2.09
# seeds 0-4 level change   min +0.9   max +3.1
#
# === Exercise 6: comparison series ===
# naive four-week                      mean +3.47   sd 0.81
# no seasonal terms                    mean +3.30   sd 0.78
# seasonal terms                       mean +3.04   sd 0.80
# seasonal terms + comparison series   mean +2.06   sd 1.15
# seasonal terms, no redesign          mean +2.04   sd 0.80
