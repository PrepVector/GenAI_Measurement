"""
Chapter 13 - Sections 3-5: Heterogeneous effects (Exercises 5-6)
Starter file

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
    raise NotImplementedError("Exercise: implement this function")


def interaction_test(y: np.ndarray, T: np.ndarray, X: np.ndarray) -> Tuple[float, float]:
    """Does the effect change linearly with complexity?

    Regress y on [T, T * (c - mean c), design(X)]. Return the coefficient on the
    product and its robust standard error.
    """
    # TODO: build the regressors, fit by least squares, use a sandwich variance
    raise NotImplementedError("Exercise: implement this function")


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
    raise NotImplementedError("Exercise: implement this function")


# ── Exercise 6: doubly robust learner, calibration and decisions ─────────────

def dr_learner(X: np.ndarray, psi: np.ndarray, X_new: np.ndarray = None) -> np.ndarray:
    """Regress the scores on design(X) and predict the effect for each tenant."""
    # TODO: ols of psi on design(X); predict on X_new (or X when X_new is None)
    raise NotImplementedError("Exercise: implement this function")


def crossfit_predictions(X: np.ndarray, psi: np.ndarray, k: int = 2,
                         seed: int = 5) -> np.ndarray:
    """Predicted effect for every tenant from a learner fitted on the other folds."""
    # TODO: assign folds with permutation(n) % k; fit dr_learner on the training
    #       folds and predict the held-out fold
    raise NotImplementedError("Exercise: implement this function")


def calibration_table(pred: np.ndarray, psi: np.ndarray, tau: np.ndarray,
                      k: int = 5) -> List[Dict[str, float]]:
    """Group tenants into k equal-count groups by predicted effect.

    Each row: n, predicted (mean prediction), measured (mean score), se of the
    measured effect, true (mean true effect).
    """
    # TODO: group by quantiles of pred; summarize psi and tau within each group
    raise NotImplementedError("Exercise: implement this function")


def targeting_gain(pred: np.ndarray, tau: np.ndarray, share: float) -> float:
    """Average true gain per tenant, over ALL tenants, from treating the top
    `share` of tenants ranked by predicted effect."""
    # TODO: sort by pred descending; sum tau over the top share; divide by n
    raise NotImplementedError("Exercise: implement this function")


def policy_value(pred: np.ndarray, psi: np.ndarray, tau: np.ndarray, cost: float,
                 threshold: float) -> Dict[str, float]:
    """Enable the feature where pred >= threshold, at `cost` points per tenant.

    Returns share (enabled), estimated (mean of (psi - cost) * enabled) and
    true (mean of (tau - cost) * enabled) net gain per tenant.
    """
    # TODO: build the 0/1 rule and average the net gain over all tenants
    raise NotImplementedError("Exercise: implement this function")


if __name__ == "__main__":
    d = simulate_tenants()
    X, T, y, tau = d["X"], d["T"], d["y"], d["tau"]
    psi = dr_scores(X, T, y)
    print(f"True average {tau.mean():.2f}, range {tau.min():.1f} to {tau.max():.1f}, "
          f"negative for {(tau < 0).mean():.0%}")
    print(f"AIPW average {psi.mean():.2f}")
    for r in subgroup_effects(psi, X[:, 0]):
        print(r)
    print("Interaction", interaction_test(y, T, X))
    print("Fishing", fishing_simulation())
    pred = crossfit_predictions(X, psi)
    for r in calibration_table(pred, psi, tau):
        print(r)
    print("Top 30% true gain", round(targeting_gain(pred, tau, 0.3), 2),
          "random", round(0.3 * tau.mean(), 2), "perfect", round(targeting_gain(tau, tau, 0.3), 2))
    for thr in (-99, 2.0, 4.0, 6.0):
        print(thr, policy_value(pred, psi, tau, 4.0, thr))
