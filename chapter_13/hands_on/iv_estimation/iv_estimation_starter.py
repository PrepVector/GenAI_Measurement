"""
Chapter 13 - Section 1: Instrumental variables (Exercises 1-2)
Starter file

Every result is simulated for illustration. 4,000 enterprise tenants choose
whether to turn on an agentic mode, as in Chapter 12. A randomized in-product
prompt nudges adoption. The true effect on task success is +4.0 points for
everyone, but maturity is not recorded, so regression adjustment lands about
one point too high. The prompt is the instrument: it moves adoption and, by
construction, has no other route to success.

No Anthropic API key required - this exercise uses only NumPy.
"""

from typing import Dict, List, Tuple

import numpy as np

SEED = 12
TRUE_EFFECT = 4.0


# ── Provided helpers and simulator ───────────────────────────────────────────

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]


def design(X: np.ndarray) -> np.ndarray:
    """Intercept, complexity, complexity squared, volume, tenure, size dummies, prior."""
    c, vol, ten, size, prior = X.T
    return np.column_stack([np.ones(len(c)), c, c ** 2, vol, ten,
                            size == 1, size == 2, prior]).astype(float)


def simulate_tenants(n: int = 4000, seed: int = SEED, nudge: float = 1.2,
                     direct: float = 0.0) -> Dict[str, np.ndarray]:
    """Tenants with five recorded covariates, unrecorded maturity, a randomized
    prompt Z and an opt-in choice T.

    nudge   effect of the prompt on the log-odds of adopting (0 = useless prompt)
    direct  effect of the prompt on success that does NOT go through adoption
            (a violation of exclusion, used in Exercise 2)
    Columns of X: complexity, volume, tenure, size (0/1/2), prior features.
    """
    rng = np.random.default_rng(seed)
    m = rng.normal(size=n)
    c = rng.beta(1.3, 1.5, size=n)
    tenure = np.clip(rng.gamma(3, 8, size=n), 1, 120)
    size = rng.choice([0, 1, 2], size=n, p=[0.5, 0.3, 0.2])
    prior = (rng.random(n) < sigmoid(-0.3 + 0.8 * m)).astype(float)
    vol = 0.7 * m + rng.normal(0, 0.7, size=n)
    Z = (rng.random(n) < 0.5).astype(int)
    lt = (-0.85 + (8.0 * (c - 0.5) + 3.0 * (c - 0.5) ** 2) + 0.6 * m
          + 0.35 * (tenure - 24) / 20 + 0.4 * prior + 0.2 * size + nudge * Z)
    T = (rng.random(n) < sigmoid(lt)).astype(int)
    y = (88 - 32 * c - 6 * c ** 2 + 3.5 * m + 0.5 * (tenure - 24) / 20 + 0.8 * size
         + rng.normal(0, 3.5, size=n) + TRUE_EFFECT * T + direct * Z)
    X = np.column_stack([c, vol, tenure, size, prior])
    return {"X": X, "T": T, "Z": Z, "y": y}


def ols_effect(y: np.ndarray, T: np.ndarray, X: np.ndarray) -> Tuple[float, float]:
    """Regression-adjusted effect of T and its robust standard error."""
    W = np.column_stack([T, design(X)])
    b = ols(W, y)
    res = y - W @ b
    A = np.linalg.inv(W.T @ W)
    V = A @ (W.T * res ** 2) @ W @ A.T
    return b[0], float(np.sqrt(V[0, 0]))


# ── Exercise 1: first stage, Wald and two-stage least squares ────────────────

def first_stage(T: np.ndarray, Z: np.ndarray) -> Tuple[float, float, float]:
    """Effect of the prompt on adoption.

    Returns (difference, adoption among prompted, adoption among unprompted).
    """
    # TODO: mean of T where Z == 1 and where Z == 0, and their difference
    raise NotImplementedError("Exercise: implement this function")


def wald_iv(y: np.ndarray, T: np.ndarray, Z: np.ndarray) -> Tuple[float, float, float]:
    """Wald estimator: (effect of Z on y) / (effect of Z on T).

    Returns (estimate, itt, first_stage_difference).
    """
    # TODO: itt = mean(y | Z=1) - mean(y | Z=0); divide by the first-stage difference
    raise NotImplementedError("Exercise: implement this function")


def tsls(y: np.ndarray, T: np.ndarray, Z: np.ndarray,
         X: np.ndarray) -> Tuple[float, float, float]:
    """Two-stage least squares with covariates and a heteroskedasticity-robust SE.

    Returns (estimate, standard_error, first_stage_F), where F tests the
    instrument in the first-stage regression of T on [Z, design(X)].
    """
    # TODO: stage 1: regress T on [Z, D]; keep fitted values That
    #       stage 2: regress y on [That, D]; the coefficient on That is the estimate
    #       standard errors must use residuals y - [T, D] @ b (the real T, not That)
    #       F: compare stage-1 residual sums of squares with and without Z
    raise NotImplementedError("Exercise: implement this function")


# ── Exercise 2: weak instruments and exclusion violations ────────────────────

def weak_instrument_sweep(nudges: List[float], reps: int = 40, n: int = 2000,
                          seed: int = 100) -> List[Dict[str, float]]:
    """For each nudge strength, simulate `reps` data sets and summarize 2SLS.

    Each row: nudge, first_stage (mean difference), median_F,
    median_est, p5, p95 (5th and 95th percentiles of the estimate).
    """
    # TODO: loop over nudges and reps (seed + r), call simulate_tenants and tsls,
    #       collect the estimates, F statistics and first-stage differences
    raise NotImplementedError("Exercise: implement this function")


def exclusion_sweep(directs: List[float], reps: int = 30, n: int = 4000,
                    seed: int = 200) -> List[float]:
    """Mean 2SLS estimate when the prompt has a direct effect on success."""
    # TODO: for each `direct` value average tsls estimates over `reps` data sets
    raise NotImplementedError("Exercise: implement this function")


if __name__ == "__main__":
    d = simulate_tenants()
    y, T, Z, X = d["y"], d["T"], d["Z"], d["X"]
    fs, a1, a0 = first_stage(T, Z)
    print(f"Adoption prompted {a1:.3f}, unprompted {a0:.3f}, first stage {fs:.3f}")
    w, itt, _ = wald_iv(y, T, Z)
    print(f"ITT {itt:.2f}, Wald {w:.2f}")
    ob, ose = ols_effect(y, T, X)
    print(f"Regression {ob:.2f} ({ose:.2f})")
    b, se, F = tsls(y, T, Z, X)
    print(f"2SLS {b:.2f} ({se:.2f}), first-stage F {F:.0f}")
    for r in weak_instrument_sweep([1.2, 0.5, 0.2, 0.1]):
        print(r)
    print(exclusion_sweep([0.0, 0.1, 0.3, 0.5]))
