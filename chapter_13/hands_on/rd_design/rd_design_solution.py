"""
Chapter 13 - Section 2: Regression discontinuity (Exercises 3-4)
Solution file

Every result is simulated for illustration. 3,000 enterprise tenants are
offered early access to an agentic mode if their prior-month query volume
index is at or above 50. Busier tenants do better anyway, and an unrecorded
maturity also lifts success. The true effect of early access is +3.0 points.
Comparing tenants just on either side of the cutoff recovers it.

No Anthropic API key required - this exercise uses only NumPy.
"""

from typing import Dict, List, Tuple

import numpy as np

SEED = 86
CUTOFF = 50.0
TRUE_EFFECT = 3.0


# ── Provided helpers and simulator ───────────────────────────────────────────

def simulate_rd(n: int = 3000, seed: int = SEED, tau: float = TRUE_EFFECT,
                cutoff: float = CUTOFF, manipulate: float = 0.0) -> Dict[str, np.ndarray]:
    """Running variable x (query volume index), outcome y, and early access T.

    manipulate  share of mature tenants within 4 points below the cutoff that
                push their volume just over it (used in Exercise 4)
    """
    rng = np.random.default_rng(seed)
    x = np.clip(rng.normal(50, 18, size=n), 0, 100)
    u = rng.normal(size=n)          # unrecorded maturity
    if manipulate > 0:
        near = (x < cutoff) & (x > cutoff - 4) & (u > 0) & (rng.random(n) < manipulate)
        x = np.where(near, cutoff + rng.uniform(0, 2, size=n), x)
    T = (x >= cutoff).astype(int)
    ten = np.clip(24 + 0.1 * (x - 50) + rng.normal(0, 8, size=n), 1, 120)
    y = (60 + 0.28 * (x - 50) - 0.0025 * (x - 50) ** 2 + 3.0 * u + 0.04 * (ten - 24)
         + rng.normal(0, 3.5, size=n) + tau * T)
    return {"x": x, "y": y, "T": T, "tenure": ten, "cutoff": cutoff}


# ── Exercise 3: local linear estimate and bandwidth ──────────────────────────

def local_linear(x: np.ndarray, y: np.ndarray, cutoff: float,
                 h: float) -> Tuple[float, float, int]:
    """Jump at the cutoff from a triangular-kernel local linear regression.

    Uses tenants with |x - cutoff| <= h. Fit y on [1, above, xs, xs * above]
    (xs = x - cutoff) with weights 1 - |xs| / h. The coefficient on `above`
    is the estimate. Returns (estimate, robust standard error, tenants used).
    """
    # TODO: select the window, build the four-column design, run weighted least
    #       squares, and use a weighted sandwich variance for the standard error
    m = np.abs(x - cutoff) <= h
    xs, ys = x[m] - cutoff, y[m]
    t = (xs >= 0).astype(float)
    w = 1 - np.abs(xs) / h
    W = np.column_stack([np.ones(len(xs)), t, xs, xs * t])
    sw = np.sqrt(w)
    b = np.linalg.lstsq(W * sw[:, None], ys * sw, rcond=None)[0]
    res = ys - W @ b
    A = np.linalg.inv((W * w[:, None]).T @ W)
    S = W * (w * res)[:, None]
    V = A @ (S.T @ S) @ A.T
    return float(b[1]), float(np.sqrt(V[1, 1])), int(m.sum())


def bandwidth_table(x: np.ndarray, y: np.ndarray, cutoff: float,
                    hs: List[float]) -> List[Dict[str, float]]:
    """Local linear estimate at each bandwidth: rows of h, estimate, se, n."""
    # TODO: call local_linear for each bandwidth
    rows = []
    for h in hs:
        b, se, n = local_linear(x, y, cutoff, h)
        rows.append({"h": h, "estimate": b, "se": se, "n": n})
    return rows


# ── Exercise 4: checks on the design ─────────────────────────────────────────

def density_jump(x: np.ndarray, cutoff: float, width: float = 4.0) -> Tuple[int, int, float]:
    """Count tenants just below and just above the cutoff.

    Returns (below, above, z) with z = (above - below) / sqrt(above + below),
    the z statistic for equal counts.
    """
    # TODO: below = cutoff - width <= x < cutoff; above = cutoff <= x < cutoff + width
    below = int(((x < cutoff) & (x >= cutoff - width)).sum())
    above = int(((x >= cutoff) & (x < cutoff + width)).sum())
    return below, above, (above - below) / float(np.sqrt(above + below))


def placebo_cutoffs(x: np.ndarray, y: np.ndarray, cutoff: float,
                    placebos: List[float], h: float = 8.0) -> Dict[float, Tuple[float, float]]:
    """Estimate a 'jump' at cutoffs where no rule changes.

    For a placebo below the real cutoff use only tenants with x < cutoff; for
    one above it use only tenants with x >= cutoff, so the real jump is never
    inside the window. Returns {placebo: (estimate, se)}.
    """
    # TODO: restrict the sample, then call local_linear at each placebo cutoff
    out = {}
    for c in placebos:
        m = (x < cutoff) if c < cutoff else (x >= cutoff)
        b, se, _ = local_linear(x[m], y[m], c, h)
        out[c] = (b, se)
    return out


def donut_estimate(x: np.ndarray, y: np.ndarray, cutoff: float, h: float,
                   hole: float) -> Tuple[float, float, int]:
    """Local linear estimate after dropping tenants within `hole` of the cutoff."""
    # TODO: drop |x - cutoff| < hole, then call local_linear
    m = np.abs(x - cutoff) >= hole
    return local_linear(x[m], y[m], cutoff, h)


if __name__ == "__main__":
    d = simulate_rd()
    x, y = d["x"], d["y"]
    print(f"Tenants {len(x)}, above cutoff {int(d['T'].sum())}")
    print(f"Pooled gap {y[d['T'] == 1].mean() - y[d['T'] == 0].mean():.1f}")
    for r in bandwidth_table(x, y, CUTOFF, [3, 5, 8, 12, 20, 30]):
        print(f"h={r['h']:>4}: {r['estimate']:.2f} ({r['se']:.2f}), n={r['n']}")
    b_, a_, z_ = density_jump(x, CUTOFF)
    print(f"Counts within 4 points: {b_} below, {a_} above (z = {z_:.2f})")
    for c, (b, se) in placebo_cutoffs(x, y, CUTOFF, [35, 40, 45, 55, 60, 65]).items():
        print(f"placebo {c}: {b:.2f} ({se:.2f})")
    m = simulate_rd(manipulate=0.5)
    b_, a_, z_ = density_jump(m["x"], CUTOFF)
    print(f"Manipulated counts: {b_} below, {a_} above (z = {z_:.2f})")
    e_, s_, _ = local_linear(m["x"], m["y"], CUTOFF, 10)
    print(f"Manipulated estimate (h=10): {e_:.2f} ({s_:.2f})")
    e_, s_, _ = donut_estimate(m["x"], m["y"], CUTOFF, 10, 4)
    print(f"Donut estimate (hole 4): {e_:.2f} ({s_:.2f})")


# Expected output:
# Tenants 3000, above cutoff 1513
# Pooled gap 10.8
# h=   3: 4.37 (1.10), n=349
# h=   5: 3.42 (0.83), n=631
# h=   8: 3.00 (0.66), n=1001
# h=  12: 3.00 (0.53), n=1472
# h=  20: 2.93 (0.42), n=2186
# h=  30: 3.00 (0.35), n=2743
# Counts within 4 points: 228 below, 249 above (z = 0.96)
# placebo 35: -0.41 (0.77)
# placebo 40: -0.51 (0.64)
# placebo 45: 0.36 (0.66)
# placebo 55: -0.43 (0.66)
# placebo 60: -0.14 (0.65)
# placebo 65: -0.17 (0.77)
# Manipulated counts: 160 below, 317 above (z = 7.19)
# Manipulated estimate (h=10): 4.69 (0.59)
# Donut estimate (hole 4): 3.93 (1.67)
