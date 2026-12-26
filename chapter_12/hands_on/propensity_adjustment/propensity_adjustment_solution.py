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
    Z = design(X, flexible, step)
    return sigmoid(Z @ fit_logit(Z, T))


def overlap_summary(e: np.ndarray, T: np.ndarray, lo: float = 0.05) -> Dict[str, float]:
    """Median score by group, share of tenants below 0.1 and above 0.9, and
    how many tenants (and how many agentic ones) trimming at `lo` removes."""
    keep = (e > lo) & (e < 1 - lo)
    return {"median treated": float(np.median(e[T == 1])),
            "median control": float(np.median(e[T == 0])),
            "share below 0.1": float(np.mean(e < 0.1)),
            "share above 0.9": float(np.mean(e > 0.9)),
            "trimmed": int((~keep).sum()),
            "trimmed treated": int(((~keep) & (T == 1)).sum())}


# ── Exercise 2: Matching and balance ─────────────────────────────────────────

def match_att(e: np.ndarray, T: np.ndarray, y: np.ndarray, caliper_sd: float = 0.2,
              replace: bool = True) -> Tuple[float, np.ndarray]:
    """1:1 nearest-neighbor matching on the logit score with a caliper (in
    standard deviations of the logit score). Treated tenants are visited from
    the highest score to the lowest, which only matters without replacement.
    Returns the effect on the treated and an array of (treated index, control
    index) pairs."""
    s = logit(e)
    cal = caliper_sd * s.std()
    ti = np.where(T == 1)[0]
    ti = ti[np.argsort(-s[ti])]
    ci = np.where(T == 0)[0]
    order = np.argsort(s[ci])
    pool_idx = list(ci[order])          # control indices sorted by score
    pool_s = list(s[ci][order])
    pairs = []
    for i in ti:
        k = bisect.bisect_left(pool_s, s[i])
        cands = [j for j in (k - 1, k) if 0 <= j < len(pool_s)]
        if not cands:
            break
        best = min(cands, key=lambda j: abs(pool_s[j] - s[i]))
        if abs(pool_s[best] - s[i]) <= cal:
            pairs.append((i, pool_idx[best]))
            if not replace:
                del pool_idx[best], pool_s[best]
    pairs = np.array(pairs)
    return float(np.mean(y[pairs[:, 0]] - y[pairs[:, 1]])), pairs


def smd(v: np.ndarray, T: np.ndarray, w: np.ndarray = None) -> float:
    """Standardized difference in means (treated minus control), with optional
    weights, divided by the square root of the average of the two group
    variances."""
    w = np.ones(len(v)) if w is None else w
    m1 = np.average(v[T == 1], weights=w[T == 1])
    m0 = np.average(v[T == 0], weights=w[T == 0])
    v1 = np.average((v[T == 1] - m1) ** 2, weights=w[T == 1])
    v0 = np.average((v[T == 0] - m0) ** 2, weights=w[T == 0])
    return float((m1 - m0) / np.sqrt((v1 + v0) / 2))


def matched_smd(v: np.ndarray, T: np.ndarray, pairs: np.ndarray) -> float:
    """Standardized difference after matching: mean gap within pairs divided by
    the same pooled standard deviation as the raw difference."""
    s = np.sqrt((np.var(v[T == 1]) + np.var(v[T == 0])) / 2)
    return float((np.mean(v[pairs[:, 0]]) - np.mean(v[pairs[:, 1]])) / s)


# ── Exercise 3: Weighting ────────────────────────────────────────────────────

def ipw_att(e: np.ndarray, T: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray]:
    """Effect on the treated: treated tenants weigh 1, controls e/(1-e), with
    the control mean normalized by the sum of its weights."""
    w = np.where(T == 1, 1.0, e / (1 - e))
    return float(np.average(y[T == 1]) - np.average(y[T == 0], weights=w[T == 0])), w


def hajek_ate(e: np.ndarray, T: np.ndarray, y: np.ndarray) -> float:
    """Effect on all tenants with weights normalized within each group."""
    w1, w0 = T / e, (1 - T) / (1 - e)
    return float(np.sum(w1 * y) / np.sum(w1) - np.sum(w0 * y) / np.sum(w0))


def ipw_ate_unnormalized(e: np.ndarray, T: np.ndarray, y: np.ndarray) -> float:
    """The textbook inverse probability weighted mean difference, with no
    normalization."""
    return float(np.mean(T * y / e) - np.mean((1 - T) * y / (1 - e)))


def effective_sample_size(w: np.ndarray) -> float:
    """(sum of weights)^2 divided by the sum of squared weights."""
    return float(np.sum(w) ** 2 / np.sum(w ** 2))


def trim(e: np.ndarray, lo: float = 0.05) -> np.ndarray:
    """Boolean mask of tenants with a score strictly between lo and 1-lo."""
    return (e > lo) & (e < 1 - lo)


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
    n = len(y)
    psi = np.zeros(n)
    idx = np.random.default_rng(seed).permutation(n)
    Zp, Zo = design(X, flex_ps, step_ps), design(X, flex_out, step_out)
    for te in np.array_split(idx, K):
        tr = np.setdiff1d(np.arange(n), te)
        e = np.clip(sigmoid(Zp[te] @ fit_logit(Zp[tr], T[tr])), clip, 1 - clip)
        m1 = Zo[te] @ ols_fit(Zo[tr][T[tr] == 1], y[tr][T[tr] == 1])
        m0 = Zo[te] @ ols_fit(Zo[tr][T[tr] == 0], y[tr][T[tr] == 0])
        t, yy = T[te], y[te]
        psi[te] = m1 - m0 + t * (yy - m1) / e - (1 - t) * (yy - m0) / (1 - e)
    return float(psi.mean()), float(psi.std() / np.sqrt(n))


def double_robust_grid(n_rep: int = 40, n: int = 4000, seed0: int = 1000) -> Dict[str, Dict[str, float]]:
    """Average estimate of regression, weighting and doubly robust estimation
    over `n_rep` simulated data sets with no hidden confounder and a step in
    tenure (simulate_tenants(hidden=0, step=1)). 'Right' models include the
    squared complexity and the young-tenant indicator; 'wrong' models include
    neither. Returns {scenario: {method: average}} for the four scenarios
    'both right', 'outcome wrong', 'propensity wrong' and 'both wrong'."""
    scen = {"both right": (True, True), "outcome wrong": (True, False),
            "propensity wrong": (False, True), "both wrong": (False, False)}
    acc = {k: np.zeros(3) for k in scen}
    for r in range(n_rep):
        d = simulate_tenants(n=n, seed=seed0 + r, hidden=0.0, step=1.0)
        X, T, y = d["X"], d["T"], d["y"]
        for k, (ps_ok, out_ok) in scen.items():
            Zo = design(X, out_ok, out_ok)
            reg = np.mean(Zo @ ols_fit(Zo[T == 1], y[T == 1]) - Zo @ ols_fit(Zo[T == 0], y[T == 0]))
            e = propensity(X, T, ps_ok, ps_ok)
            keep = trim(e, 0.02)
            wt = hajek_ate(e[keep], T[keep], y[keep])
            dr = aipw_ate(X, T, y, flex_ps=ps_ok, step_ps=ps_ok, flex_out=out_ok, step_out=out_ok)[0]
            acc[k] += np.array([reg, wt, dr])
    return {k: {"regression": v[0] / n_rep, "weighting": v[1] / n_rep, "doubly robust": v[2] / n_rep}
            for k, v in acc.items()}


if __name__ == "__main__":
    d = simulate_tenants()
    X, T, y = d["X"], d["T"], d["y"]
    naive = y[T == 1].mean() - y[T == 0].mean()
    print(f"tenants {len(y)}  agentic {T.sum()}  standard {(1 - T).sum()}  naive gap {naive:+.2f}")

    print("\n=== Exercise 1: propensity and overlap ===")
    e = propensity(X, T)
    for k, v in overlap_summary(e, T).items():
        print(f"{k:<16} {v:.3f}" if isinstance(v, float) else f"{k:<16} {v}")
    print("trim at 0.02:", overlap_summary(e, T, 0.02)["trimmed"])

    print("\n=== Exercise 2: matching and balance ===")
    att, pairs = match_att(e, T, y)
    print(f"matched {len(pairs)} of {T.sum()}  distinct controls {len(set(pairs[:, 1]))}  ATT {att:+.2f}")
    print(f"without replacement: {len(match_att(e, T, y, replace=False)[1])} pairs")
    print(f"{'covariate':<14}{'raw':>7}{'matched':>9}")
    cols = {"complexity": X[:, 0], "volume": X[:, 1], "tenure": X[:, 2],
            "large tenants": (X[:, 3] == 2).astype(float), "prior": X[:, 4]}
    for name, v in cols.items():
        print(f"{name:<14}{smd(v, T):>7.2f}{matched_smd(v, T, pairs):>9.2f}")

    print("\n=== Exercise 3: weighting ===")
    att_w, w = ipw_att(e, T, y)
    print(f"ATT weighting {att_w:+.2f}  max control weight {w[T == 0].max():.0f}  "
          f"effective n {effective_sample_size(w[T == 0]):.0f} of {(T == 0).sum()}")
    for lo in (0.0, 0.02, 0.05, 0.10):
        k = trim(e, lo) if lo > 0 else np.ones(len(e), bool)
        print(f"trim {lo:.2f}: kept {k.sum():>4}  Hajek ATE {hajek_ate(e[k], T[k], y[k]):+.2f}  "
              f"unnormalized {ipw_ate_unnormalized(e[k], T[k], y[k]):+.2f}")

    print("\n=== Exercise 4: doubly robust ===")
    est, se = aipw_ate(X, T, y)
    print(f"AIPW {est:+.2f} (se {se:.2f})")
    for k, r in double_robust_grid().items():
        print(f"{k:<17} regression {r['regression']:+.2f}  weighting {r['weighting']:+.2f}  "
              f"doubly robust {r['doubly robust']:+.2f}")


# Expected output:
#
# tenants 4000  agentic 1759  standard 2241  naive gap -6.71
#
# === Exercise 1: propensity and overlap ===
# median treated   0.763
# median control   0.165
# share below 0.1  0.205
# share above 0.9  0.138
# trimmed          623
# trimmed treated  297
# trim at 0.02: 127
#
# === Exercise 2: matching and balance ===
# matched 1741 of 1759  distinct controls 590  ATT +5.00
# without replacement: 915 pairs
# covariate         raw  matched
# complexity       1.59     0.00
# volume           0.28    -0.02
# tenure           0.12     0.04
# large tenants    0.06    -0.10
# prior            0.21     0.02
#
# === Exercise 3: weighting ===
# ATT weighting +5.27  max control weight 77  effective n 138 of 2241
# trim 0.00: kept 4000  Hajek ATE +5.22  unnormalized +2.66
# trim 0.02: kept 3873  Hajek ATE +4.85  unnormalized +4.86
# trim 0.05: kept 3377  Hajek ATE +4.41  unnormalized +2.92
# trim 0.10: kept 2628  Hajek ATE +5.04  unnormalized +6.50
#
# === Exercise 4: doubly robust ===
# AIPW +4.94 (se 0.24)
# both right        regression +4.01  weighting +4.04  doubly robust +4.02
# outcome wrong     regression +2.79  weighting +4.04  doubly robust +3.93
# propensity wrong  regression +4.01  weighting +2.65  doubly robust +4.01
# both wrong        regression +2.79  weighting +2.65  doubly robust +2.69
