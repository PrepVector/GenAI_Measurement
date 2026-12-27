"""
Chapter 13 - Section 1: Instrumental variables (Exercises 1-2)
Solution file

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
    a1, a0 = T[Z == 1].mean(), T[Z == 0].mean()
    return a1 - a0, a1, a0


def wald_iv(y: np.ndarray, T: np.ndarray, Z: np.ndarray) -> Tuple[float, float, float]:
    """Wald estimator: (effect of Z on y) / (effect of Z on T).

    Returns (estimate, itt, first_stage_difference).
    """
    # TODO: itt = mean(y | Z=1) - mean(y | Z=0); divide by the first-stage difference
    itt = y[Z == 1].mean() - y[Z == 0].mean()
    fs = first_stage(T, Z)[0]
    return itt / fs, itt, fs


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
    D = design(X)
    W1 = np.column_stack([Z, D])
    g = ols(W1, T)
    That = W1 @ g
    b = ols(np.column_stack([That, D]), y)
    W = np.column_stack([T, D])
    res = y - W @ b
    Wh = W1 @ (np.linalg.inv(W1.T @ W1) @ (W1.T @ W))   # projection of W onto the instruments
    A = np.linalg.inv(Wh.T @ W)
    V = A @ (Wh.T * res ** 2) @ Wh @ A.T
    r0 = T - D @ ols(D, T)
    r1 = T - W1 @ g
    F = (r0 @ r0 - r1 @ r1) / (r1 @ r1 / (len(y) - W1.shape[1]))
    return b[0], float(np.sqrt(V[0, 0])), float(F)


# ── Exercise 2: weak instruments and exclusion violations ────────────────────

def weak_instrument_sweep(nudges: List[float], reps: int = 40, n: int = 2000,
                          seed: int = 100) -> List[Dict[str, float]]:
    """For each nudge strength, simulate `reps` data sets and summarize 2SLS.

    Each row: nudge, first_stage (mean difference), median_F,
    median_est, p5, p95 (5th and 95th percentiles of the estimate).
    """
    # TODO: loop over nudges and reps (seed + r), call simulate_tenants and tsls,
    #       collect the estimates, F statistics and first-stage differences
    rows = []
    for nd in nudges:
        est, Fs, fss = [], [], []
        for r in range(reps):
            d = simulate_tenants(n=n, seed=seed + r, nudge=nd)
            b, se, F = tsls(d["y"], d["T"], d["Z"], d["X"])
            est.append(b)
            Fs.append(F)
            fss.append(first_stage(d["T"], d["Z"])[0])
        rows.append({"nudge": nd, "first_stage": float(np.mean(fss)),
                     "median_F": float(np.median(Fs)), "median_est": float(np.median(est)),
                     "p5": float(np.percentile(est, 5)), "p95": float(np.percentile(est, 95))})
    return rows


def exclusion_sweep(directs: List[float], reps: int = 30, n: int = 4000,
                    seed: int = 200) -> List[float]:
    """Mean 2SLS estimate when the prompt has a direct effect on success."""
    # TODO: for each `direct` value average tsls estimates over `reps` data sets
    out = []
    for dr in directs:
        est = [tsls(*(lambda d: (d["y"], d["T"], d["Z"], d["X"]))(
            simulate_tenants(n=n, seed=seed + r, direct=dr)))[0] for r in range(reps)]
        out.append(float(np.mean(est)))
    return out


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
    print("Weak prompt sweep (40 data sets of 2,000 tenants each)")
    for r in weak_instrument_sweep([1.2, 0.5, 0.2, 0.1]):
        print(f"nudge {r['nudge']}: first stage {100 * r['first_stage']:.1f} points, "
              f"median F {r['median_F']:.1f}, median estimate {r['median_est']:.2f}, "
              f"5th-95th percentile {r['p5']:.1f} to {r['p95']:.1f}")
    print("Direct effect of the prompt on success (30 data sets each)")
    for dv, m in zip([0.0, 0.1, 0.3, 0.5], exclusion_sweep([0.0, 0.1, 0.3, 0.5])):
        print(f"direct {dv}: mean 2SLS estimate {m:.2f}")


# Expected output:
# Adoption prompted 0.568, unprompted 0.392, first stage 0.176
# ITT 0.66, Wald 3.75
# Regression 4.83 (0.17)
# 2SLS 3.92 (0.76), first-stage F 215
# Weak prompt sweep (40 data sets of 2,000 tenants each)
# nudge 1.2: first stage 16.6 points, median F 94.0, median estimate 4.01, 5th-95th percentile 2.1 to 6.2
# nudge 0.5: first stage 6.8 points, median F 16.0, median estimate 4.02, 5th-95th percentile -1.7 to 9.0
# nudge 0.2: first stage 3.0 points, median F 3.0, median estimate 5.02, 5th-95th percentile -18.7 to 19.3
# nudge 0.1: first stage 1.7 points, median F 1.5, median estimate 6.96, 5th-95th percentile -49.5 to 26.2
# Direct effect of the prompt on success (30 data sets each)
# direct 0.0: mean 2SLS estimate 3.86
# direct 0.1: mean 2SLS estimate 4.48
# direct 0.3: mean 2SLS estimate 5.71
# direct 0.5: mean 2SLS estimate 6.93
