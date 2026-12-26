"""
Chapter 12 - Sections 4-5: Synthetic control and sensitivity analysis
Solution file (Exercises 5-6)

Every result is simulated for illustration.

Exercise 5: an agentic assistant launches in one region in week 41. Weekly
task success is observed for that region and 24 untreated donor regions over
40 weeks before launch and 12 weeks after. The true effect is +3.0 points.

Exercise 6: Rosenbaum bounds on matched tenant pairs from the opt-in data of
Sections 1-3 (the simulator and matching are repeated here so this folder is
self-contained).

No Anthropic API key required - this exercise uses only NumPy.
"""

import bisect
import math
from typing import Dict, Tuple

import numpy as np

N_DONORS, T0, T1, TAU = 24, 40, 12, 3.0


# ── Provided helpers and simulators ──────────────────────────────────────────

def simulate_regions(seed: int = 4, trend_bump: float = 0.5) -> Dict[str, np.ndarray]:
    """One launch region (`y`) and 24 donor regions (`Y`, donors x weeks).
    Outcomes follow a three-factor model; the launch region trends a little
    faster than any blend of donors (`trend_bump`). The effect is +3.0 from
    week 41 (index 40) on."""
    rng = np.random.default_rng(seed)
    n, T = N_DONORS, T0 + T1
    t = np.arange(T)
    F = np.zeros((3, T))
    F[0] = np.sin(2 * np.pi * t / 13)
    F[1] = (t - T / 2) / T * 4 + np.cumsum(rng.normal(0, 0.04, T))
    a = np.zeros(T)
    for s in range(1, T):
        a[s] = 0.6 * a[s - 1] + rng.normal(0, 0.6)
    F[2] = a
    lam = np.column_stack([rng.normal(1.5, 0.6, n), rng.normal(1.0, 0.6, n), rng.normal(0.8, 0.5, n)])
    mu = rng.normal(75, 4, n)
    Y = mu[:, None] + lam @ F + rng.normal(0, 0.7, (n, T))
    w_true = np.zeros(n)
    w_true[[2, 5, 11, 17, 21]] = [0.40, 0.25, 0.15, 0.12, 0.08]
    lam_t = w_true @ lam + np.array([0.0, trend_bump, 0.0])
    y_cf = w_true @ mu + 1.0 + lam_t @ F + rng.normal(0, 0.7, T)
    y = y_cf + np.where(t >= T0, TAU, 0.0)
    return {"Y": Y, "y": y, "y_cf": y_cf}


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto {w >= 0, sum(w) = 1}."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1
    k = np.arange(1, len(v) + 1)
    rho = np.where(u - css / k > 0)[0][-1]
    return np.maximum(v - css[rho] / (rho + 1), 0)


def rmspe(gap: np.ndarray) -> float:
    return float(np.sqrt(np.mean(gap ** 2)))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def logit(p):
    return np.log(p / (1 - p))


def simulate_tenants(n: int = 4000, seed: int = 11, tau: float = 4.0,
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


def propensity(X: np.ndarray, T: np.ndarray, flexible: bool = True, step: bool = False) -> np.ndarray:
    """Estimated probability of choosing agentic mode for every tenant."""
    Z = design(X, flexible, step)
    return sigmoid(Z @ fit_logit(Z, T))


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


# ── Exercise 5: Synthetic control ────────────────────────────────────────────

def sc_weights(X0: np.ndarray, x1: np.ndarray, iters: int = 4000) -> np.ndarray:
    """Nonnegative weights summing to one that minimize ||x1 - X0.T @ w||^2,
    where X0 is donors x pre-launch weeks. Use accelerated projected gradient
    descent with step 1/L, L = the squared largest singular value of X0.T,
    and `project_simplex` after each step."""
    A = X0.T
    L = np.linalg.norm(A, 2) ** 2
    w = np.ones(A.shape[1]) / A.shape[1]
    z, tk = w.copy(), 1.0
    for _ in range(iters):
        g = A.T @ (A @ z - x1)
        wn = project_simplex(z - g / L)
        tn = (1 + np.sqrt(1 + 4 * tk * tk)) / 2
        z = wn + ((tk - 1) / tn) * (wn - w)
        w, tk = wn, tn
    return w


def sc_fit(Y: np.ndarray, y: np.ndarray, t0: int = T0) -> Dict[str, object]:
    """Fit weights on the pre-launch weeks and return the weights, the
    synthetic series, the weekly gap, the average post-launch gap and the
    pre-launch RMSPE."""
    w = sc_weights(Y[:, :t0], y[:t0])
    synth = w @ Y
    gap = y - synth
    return {"weights": w, "synthetic": synth, "gap": gap,
            "effect": float(gap[t0:].mean()), "pre_rmspe": rmspe(gap[:t0])}


def did_equal_weights(Y: np.ndarray, y: np.ndarray, t0: int = T0) -> float:
    """Difference-in-differences against the simple average of the donors."""
    m = Y.mean(axis=0)
    return float((y[t0:].mean() - y[:t0].mean()) - (m[t0:].mean() - m[:t0].mean()))


def placebo_ratios(Y: np.ndarray, y: np.ndarray, t0: int = T0) -> np.ndarray:
    """Post-to-pre RMSPE ratio for the launch region (row 0) and then for each
    donor treated as if it had launched, using the other 23 donors."""
    allY = np.vstack([y[None, :], Y])
    out = []
    for i in range(allY.shape[0]):
        pool = np.delete(allY, i, axis=0)
        gap = allY[i] - sc_weights(pool[:, :t0], allY[i, :t0]) @ pool
        out.append(rmspe(gap[t0:]) / rmspe(gap[:t0]))
    return np.array(out)


def leave_one_out(Y: np.ndarray, y: np.ndarray, t0: int = T0, min_weight: float = 0.01) -> Dict[int, float]:
    """Estimate after removing, one at a time, each donor whose weight exceeds
    `min_weight`. Keys are donor indices in the original Y."""
    w = sc_fit(Y, y, t0)["weights"]
    return {int(j): sc_fit(np.delete(Y, j, axis=0), y, t0)["effect"] for j in np.where(w > min_weight)[0]}


# ── Exercise 6: Rosenbaum bounds ─────────────────────────────────────────────

def pair_differences(seed: int = 11) -> np.ndarray:
    """Within-pair outcome differences (agentic minus standard) from matching
    without replacement on the propensity score (caliper 0.2 sd)."""
    d = simulate_tenants(seed=seed)
    e = propensity(d["X"], d["T"])
    _, pairs = match_att(e, d["T"], d["y"], replace=False)
    return d["y"][pairs[:, 0]] - d["y"][pairs[:, 1]]


def rosenbaum_pvalue(diffs: np.ndarray, gamma: float) -> float:
    """Largest one-sided p-value of the Wilcoxon signed-rank test of no effect
    when one tenant in each pair may have `gamma` times the odds of choosing
    agentic mode. Drop zero differences; with n pairs and T+ the sum of the
    ranks (of |difference|) of the positive differences, use the normal
    approximation with p+ = gamma/(1+gamma):
        mean = p+ * n(n+1)/2,   var = p+(1-p+) * n(n+1)(2n+1)/6
    and return 1 - Phi((T+ - mean)/sqrt(var))."""
    d = diffs[diffs != 0]
    n = len(d)
    ranks = np.argsort(np.argsort(np.abs(d))) + 1
    t_plus = ranks[d > 0].sum()
    p = gamma / (1 + gamma)
    mean = p * n * (n + 1) / 2
    var = p * (1 - p) * n * (n + 1) * (2 * n + 1) / 6
    return float(0.5 * math.erfc((t_plus - mean) / np.sqrt(var) / math.sqrt(2)))


def critical_gamma(diffs: np.ndarray, alpha: float = 0.05, hi: float = 10.0) -> float:
    """Smallest gamma at which the worst-case p-value reaches `alpha`."""
    lo = 1.0
    for _ in range(60):                  # bisection: the p-value rises with gamma
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if rosenbaum_pvalue(diffs, mid) < alpha else (lo, mid)
    return float((lo + hi) / 2)


if __name__ == "__main__":
    print("=== Exercise 5: synthetic control ===")
    d = simulate_regions()
    Y, y = d["Y"], d["y"]
    fit = sc_fit(Y, y)
    w = fit["weights"]
    print(f"donors with weight > 0.01: {(w > 0.01).sum()}   largest two: "
          f"{', '.join(f'{x:.2f}' for x in np.sort(w)[::-1][:2])}")
    print(f"pre-launch RMSPE {fit['pre_rmspe']:.2f}   synthetic control {fit['effect']:+.2f}   "
          f"equal-weight DiD {did_equal_weights(Y, y):+.2f}   true {TAU:+.2f}")
    r = placebo_ratios(Y, y)
    print(f"launch ratio {r[0]:.2f}   largest donor ratio {r[1:].max():.2f}   "
          f"rank {int((r >= r[0]).sum())} of {len(r)}   p {np.mean(r >= r[0]):.3f}")
    loo = leave_one_out(Y, y)
    print(f"leave-one-out range {min(loo.values()):+.2f} to {max(loo.values()):+.2f}")

    print("\n=== Exercise 6: Rosenbaum bounds ===")
    diffs = pair_differences()
    print(f"pairs {len(diffs)}   mean difference {diffs.mean():+.2f}   share positive {np.mean(diffs > 0):.2f}")
    for g in (1.0, 1.5, 2.0, 2.2, 2.5, 3.0):
        print(f"gamma {g:.1f}   worst-case p {rosenbaum_pvalue(diffs, g):.3g}")
    print(f"critical gamma {critical_gamma(diffs):.2f}")


# Expected output:
#
# === Exercise 5: synthetic control ===
# donors with weight > 0.01: 8   largest two: 0.31, 0.24
# pre-launch RMSPE 0.64   synthetic control +3.05   equal-weight DiD +3.90   true +3.00
# launch ratio 4.84   largest donor ratio 1.92   rank 1 of 25   p 0.040
# leave-one-out range +3.00 to +3.27
#
# === Exercise 6: Rosenbaum bounds ===
# pairs 915   mean difference +3.88   share positive 0.65
# gamma 1.0   worst-case p 8.82e-30
# gamma 1.5   worst-case p 3.69e-10
# gamma 2.0   worst-case p 0.00353
# gamma 2.2   worst-case p 0.0592
# gamma 2.5   worst-case p 0.481
# gamma 3.0   worst-case p 0.983
# critical gamma 2.18
