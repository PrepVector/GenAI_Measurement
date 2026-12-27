"""
Chapter 13 - Sections 3-5: Heterogeneous effects (Exercises 5-6)
Solution file

Every result is simulated for illustration. The 4,000 tenants of Chapter 12
return, but the effect of the agentic mode now varies: it grows with the share
of complex queries and is smaller for tenants under 14 months of tenure. The
average effect is still +4.0. Maturity is not recorded, so every estimate
built on the recorded covariates sits about one point above the truth, while
the shape of the variation is recovered.

No Anthropic API key required - this exercise uses only NumPy.
"""

from typing import Dict, List, Tuple

import numpy as np

SEED = 21
TRUE_EFFECT = 4.0


# ── Provided helpers and simulator ───────────────────────────────────────────

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]


def design(X: np.ndarray) -> np.ndarray:
    c, vol, ten, size, prior = X.T
    return np.column_stack([np.ones(len(c)), c, c ** 2, vol, ten,
                            size == 1, size == 2, prior]).astype(float)


def simulate_tenants(n: int = 4000, seed: int = SEED) -> Dict[str, np.ndarray]:
    """Tenants with opt-in adoption and an effect that varies (tau_i)."""
    rng = np.random.default_rng(seed)
    m = rng.normal(size=n)
    c = rng.beta(1.3, 1.5, size=n)
    tenure = np.clip(rng.gamma(3, 8, size=n), 1, 120)
    size = rng.choice([0, 1, 2], size=n, p=[0.5, 0.3, 0.2])
    prior = (rng.random(n) < sigmoid(-0.3 + 0.8 * m)).astype(float)
    vol = 0.7 * m + rng.normal(0, 0.7, size=n)
    Z = (rng.random(n) < 0.5).astype(int)   # randomized prompt, as in the first half of the chapter
    lt = (-0.85 + (8.0 * (c - 0.5) + 3.0 * (c - 0.5) ** 2) + 0.6 * m
          + 0.35 * (tenure - 24) / 20 + 0.4 * prior + 0.2 * size + 1.2 * Z)
    T = (rng.random(n) < sigmoid(lt)).astype(int)
    tau = 4.74 + 10.0 * (c - 0.46) - 0.03 * (tenure - 24) - 3.0 * (tenure < 14)
    y = (88 - 32 * c - 6 * c ** 2 + 3.5 * m + 0.5 * (tenure - 24) / 20 + 0.8 * size
         + rng.normal(0, 3.5, size=n) + tau * T)
    X = np.column_stack([c, vol, tenure, size, prior])
    return {"X": X, "T": T, "y": y, "tau": tau}


def logit_fit(D: np.ndarray, T: np.ndarray, iters: int = 25) -> np.ndarray:
    b = np.zeros(D.shape[1])
    for _ in range(iters):
        p = sigmoid(D @ b)
        W = p * (1 - p) + 1e-9
        b = b + np.linalg.solve(D.T @ (D * W[:, None]) + 1e-6 * np.eye(D.shape[1]),
                                D.T @ (T - p))
    return b


def dr_scores(X: np.ndarray, T: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 0,
              clip: float = 0.03) -> np.ndarray:
    """Cross-fitted doubly robust (AIPW) score for every tenant (Chapter 12)."""
    D = design(X)
    n = len(y)
    f = np.random.default_rng(seed).permutation(n) % k
    e, m1, m0 = np.zeros(n), np.zeros(n), np.zeros(n)
    for j in range(k):
        tr, te = f != j, f == j
        e[te] = sigmoid(D[te] @ logit_fit(D[tr], T[tr]))
        m1[te] = D[te] @ ols(D[tr & (T == 1)], y[tr & (T == 1)])
        m0[te] = D[te] @ ols(D[tr & (T == 0)], y[tr & (T == 0)])
    e = np.clip(e, clip, 1 - clip)
    return m1 - m0 + T * (y - m1) / e - (1 - T) * (y - m0) / (1 - e)


# ── Exercise 5: subgroups, interaction and fishing ───────────────────────────

def subgroup_effects(psi: np.ndarray, values: np.ndarray, k: int = 5) -> List[Dict[str, float]]:
    """Average score in each of k equal-count groups of `values`.

    Returns rows of n, estimate (mean of psi) and se (sd / sqrt(n)).
    """
    # TODO: cut `values` at its k-quantiles (last group includes the maximum)
    q = np.quantile(values, np.linspace(0, 1, k + 1))
    rows = []
    for i in range(k):
        m = (values >= q[i]) & ((values <= q[i + 1]) if i == k - 1 else (values < q[i + 1]))
        rows.append({"n": int(m.sum()), "estimate": float(psi[m].mean()),
                     "se": float(psi[m].std() / np.sqrt(m.sum()))})
    return rows


def interaction_test(y: np.ndarray, T: np.ndarray, X: np.ndarray) -> Tuple[float, float]:
    """Does the effect change linearly with complexity?

    Regress y on [T, T * (c - mean c), design(X)]. Return the coefficient on the
    product and its robust standard error.
    """
    # TODO: build the regressors, fit by least squares, use a sandwich variance
    cc = X[:, 0] - X[:, 0].mean()
    W = np.column_stack([T, T * cc, design(X)])
    b = ols(W, y)
    res = y - W @ b
    A = np.linalg.inv(W.T @ W)
    V = A @ (W.T * res ** 2) @ W @ A.T
    return float(b[1]), float(np.sqrt(V[1, 1]))


def fishing_simulation(reps: int = 300, n_subgroups: int = 20, n: int = 2000,
                       seed: int = 7) -> Dict[str, float]:
    """What searching many subgroups finds when the effect is the same for all.

    Each repetition is a randomized experiment (true effect +3.0 for everyone).
    For each of `n_subgroups` random binary characteristics, test whether the
    effect inside the subgroup differs from the effect outside it (|t| > 1.96).
    Returns mean_significant, p_any (share of repetitions with at least one
    significant subgroup), p_any_corrected (same, using |t| > 3.02 for 20 tests)
    and mean_max_gap (average of the largest absolute gap).
    """
    # TODO: simulate, test each subgroup, tally across repetitions
    rng = np.random.default_rng(seed)
    hits, any_hit, any_bonf, gaps = [], 0, 0, []
    for _ in range(reps):
        Tz = (rng.random(n) < 0.5).astype(int)
        yy = 3.0 * Tz + rng.normal(0, 3.5, n)
        G = rng.random((n, n_subgroups)) < 0.5
        sig, bonf, best = 0, 0, 0.0
        for g in range(n_subgroups):
            m = G[:, g]
            def eff(mm):
                a, b = yy[mm & (Tz == 1)], yy[mm & (Tz == 0)]
                return a.mean() - b.mean(), a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)
            d1, v1 = eff(m)
            d0, v0 = eff(~m)
            t = (d1 - d0) / np.sqrt(v1 + v0)
            sig += abs(t) > 1.96
            bonf += abs(t) > 3.02
            best = max(best, abs(d1 - d0))
        hits.append(sig)
        any_hit += sig > 0
        any_bonf += bonf > 0
        gaps.append(best)
    return {"mean_significant": float(np.mean(hits)), "p_any": float(any_hit / reps),
            "p_any_corrected": float(any_bonf / reps), "mean_max_gap": float(np.mean(gaps))}


# ── Exercise 6: doubly robust learner, calibration and decisions ─────────────

def dr_learner(X: np.ndarray, psi: np.ndarray, X_new: np.ndarray = None) -> np.ndarray:
    """Regress the scores on design(X) and predict the effect for each tenant."""
    # TODO: ols of psi on design(X); predict on X_new (or X when X_new is None)
    b = ols(design(X), psi)
    return design(X if X_new is None else X_new) @ b


def crossfit_predictions(X: np.ndarray, psi: np.ndarray, k: int = 2,
                         seed: int = 5) -> np.ndarray:
    """Predicted effect for every tenant from a learner fitted on the other folds."""
    # TODO: assign folds with permutation(n) % k; fit dr_learner on the training
    #       folds and predict the held-out fold
    n = len(psi)
    f = np.random.default_rng(seed).permutation(n) % k
    out = np.zeros(n)
    for j in range(k):
        out[f == j] = dr_learner(X[f != j], psi[f != j], X[f == j])
    return out


def calibration_table(pred: np.ndarray, psi: np.ndarray, tau: np.ndarray,
                      k: int = 5) -> List[Dict[str, float]]:
    """Group tenants into k equal-count groups by predicted effect.

    Each row: n, predicted (mean prediction), measured (mean score), se of the
    measured effect, true (mean true effect).
    """
    # TODO: group by quantiles of pred; summarize psi and tau within each group
    q = np.quantile(pred, np.linspace(0, 1, k + 1))
    rows = []
    for i in range(k):
        m = (pred >= q[i]) & ((pred <= q[i + 1]) if i == k - 1 else (pred < q[i + 1]))
        rows.append({"n": int(m.sum()), "predicted": float(pred[m].mean()),
                     "measured": float(psi[m].mean()),
                     "se": float(psi[m].std() / np.sqrt(m.sum())),
                     "true": float(tau[m].mean())})
    return rows


def targeting_gain(pred: np.ndarray, tau: np.ndarray, share: float) -> float:
    """Average true gain per tenant, over ALL tenants, from treating the top
    `share` of tenants ranked by predicted effect."""
    # TODO: sort by pred descending; sum tau over the top share; divide by n
    order = np.argsort(-pred)
    k = int(share * len(pred))
    return float(tau[order][:k].sum() / len(pred))


def policy_value(pred: np.ndarray, psi: np.ndarray, tau: np.ndarray, cost: float,
                 threshold: float) -> Dict[str, float]:
    """Enable the feature where pred >= threshold, at `cost` points per tenant.

    Returns share (enabled), estimated (mean of (psi - cost) * enabled) and
    true (mean of (tau - cost) * enabled) net gain per tenant.
    """
    # TODO: build the 0/1 rule and average the net gain over all tenants
    s = pred >= threshold
    return {"share": float(s.mean()), "estimated": float(((psi - cost) * s).mean()),
            "true": float(((tau - cost) * s).mean())}


if __name__ == "__main__":
    d = simulate_tenants()
    X, T, y, tau = d["X"], d["T"], d["y"], d["tau"]
    psi = dr_scores(X, T, y)
    print(f"True average {tau.mean():.2f}, range {tau.min():.1f} to {tau.max():.1f}, "
          f"negative for {(tau < 0).mean():.0%}")
    print(f"AIPW average {psi.mean():.2f}")
    for i, r in enumerate(subgroup_effects(psi, X[:, 0]), 1):
        print(f"fifth {i}: {r['estimate']:.2f} ({r['se']:.2f}), n={r['n']}")
    b_, s_ = interaction_test(y, T, X)
    print(f"Interaction coefficient {b_:.2f} ({s_:.2f})")
    f_ = fishing_simulation()
    print(f"Fishing (300 experiments, 20 subgroups): {f_['mean_significant']:.2f} significant on average, "
          f"{100 * f_['p_any']:.0f}% find at least one, {100 * f_['p_any_corrected']:.1f}% after correction, "
          f"mean largest gap {f_['mean_max_gap']:.2f}")
    pred = crossfit_predictions(X, psi)
    for i, r in enumerate(calibration_table(pred, psi, tau), 1):
        print(f"group {i}: predicted {r['predicted']:.2f}, measured {r['measured']:.2f} "
              f"({r['se']:.2f}), true {r['true']:.2f}")
    print("Top 30% true gain", round(targeting_gain(pred, tau, 0.3), 2),
          "random", round(0.3 * tau.mean(), 2), "perfect", round(targeting_gain(tau, tau, 0.3), 2))
    for thr in (-99, 2.0, 4.0, 6.0):
        v = policy_value(pred, psi, tau, 4.0, thr)
        print(f"threshold {thr}: {v['share']:.0%} enabled, estimated net gain "
              f"{v['estimated']:.2f}, true {abs(v['true']) if abs(v['true']) < 0.005 else v['true']:.2f}")


# Expected output:
# True average 4.00, range -2.5 to 10.3, negative for 7%
# AIPW average 4.95
# fifth 1: 1.02 (0.54), n=800
# fifth 2: 3.77 (0.43), n=800
# fifth 3: 4.47 (0.32), n=800
# fifth 4: 6.35 (0.34), n=800
# fifth 5: 9.12 (0.53), n=800
# Interaction coefficient 9.85 (0.89)
# Fishing (300 experiments, 20 subgroups): 0.95 significant on average, 63% find at least one, 3.3% after correction, mean largest gap 0.67
# group 1: predicted 1.32, measured 1.44 (0.57), true 0.69
# group 2: predicted 2.91, measured 3.45 (0.38), true 2.29
# group 3: predicted 4.58, measured 4.66 (0.34), true 3.85
# group 4: predicted 6.62, measured 6.23 (0.33), true 5.55
# group 5: predicted 9.39, measured 8.96 (0.53), true 7.61
# Top 30% true gain 2.13 random 1.2 perfect 2.2
# threshold -99: 100% enabled, estimated net gain 0.95, true 0.00
# threshold 2.0: 82% enabled, estimated net gain 1.39, true 0.61
# threshold 4.0: 56% enabled, estimated net gain 1.56, true 1.04
# threshold 6.0: 36% enabled, estimated net gain 1.39, true 0.99
