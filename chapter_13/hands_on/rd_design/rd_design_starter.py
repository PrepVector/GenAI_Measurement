"""
Chapter 13 - Section 2: Regression discontinuity (Exercises 3-4)
Starter file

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
    raise NotImplementedError("Exercise: implement this function")


def bandwidth_table(x: np.ndarray, y: np.ndarray, cutoff: float,
                    hs: List[float]) -> List[Dict[str, float]]:
    """Local linear estimate at each bandwidth: rows of h, estimate, se, n."""
    # TODO: call local_linear for each bandwidth
    raise NotImplementedError("Exercise: implement this function")


# ── Exercise 4: checks on the design ─────────────────────────────────────────

def density_jump(x: np.ndarray, cutoff: float, width: float = 4.0) -> Tuple[int, int, float]:
    """Count tenants just below and just above the cutoff.

    Returns (below, above, z) with z = (above - below) / sqrt(above + below),
    the z statistic for equal counts.
    """
    # TODO: below = cutoff - width <= x < cutoff; above = cutoff <= x < cutoff + width
    raise NotImplementedError("Exercise: implement this function")


def placebo_cutoffs(x: np.ndarray, y: np.ndarray, cutoff: float,
                    placebos: List[float], h: float = 8.0) -> Dict[float, Tuple[float, float]]:
    """Estimate a 'jump' at cutoffs where no rule changes.

    For a placebo below the real cutoff use only tenants with x < cutoff; for
    one above it use only tenants with x >= cutoff, so the real jump is never
    inside the window. Returns {placebo: (estimate, se)}.
    """
    # TODO: restrict the sample, then call local_linear at each placebo cutoff
    raise NotImplementedError("Exercise: implement this function")


def donut_estimate(x: np.ndarray, y: np.ndarray, cutoff: float, h: float,
                   hole: float) -> Tuple[float, float, int]:
    """Local linear estimate after dropping tenants within `hole` of the cutoff."""
    # TODO: drop |x - cutoff| < hole, then call local_linear
    raise NotImplementedError("Exercise: implement this function")


if __name__ == "__main__":
    d = simulate_rd()
    x, y = d["x"], d["y"]
    print(f"Tenants {len(x)}, above cutoff {int(d['T'].sum())}")
    print(f"Pooled gap {y[d['T'] == 1].mean() - y[d['T'] == 0].mean():.1f}")
    for r in bandwidth_table(x, y, CUTOFF, [3, 5, 8, 12, 20, 30]):
        print(f"h={r['h']:>4}: {r['estimate']:.2f} ({r['se']:.2f}), n={r['n']}")
    print("Density", density_jump(x, CUTOFF))
    for c, (b, se) in placebo_cutoffs(x, y, CUTOFF, [35, 40, 45, 55, 60, 65]).items():
        print(f"placebo {c}: {b:.2f} ({se:.2f})")
    m = simulate_rd(manipulate=0.5)
    print("Manipulated density", density_jump(m["x"], CUTOFF))
    print("Manipulated estimate", local_linear(m["x"], m["y"], CUTOFF, 10)[:2])
    print("Donut (hole 4)", donut_estimate(m["x"], m["y"], CUTOFF, 10, 4)[:2])
