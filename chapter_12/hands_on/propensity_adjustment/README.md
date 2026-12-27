# Sections 1–3: Propensity scores, matching, weighting and doubly robust estimation

## What you will build

The calculations behind Tables 12.2.1–12.2.2 and 12.3.1 and Figures
12.2.1–12.2.2:

- A logistic propensity score and an overlap summary
- Nearest-neighbor matching on the logit score with a caliper, and
  standardized differences before and after adjustment
- Inverse probability weighting with trimming, normalization and an
  effective sample size
- A cross-fitted doubly robust (AIPW) estimator, and a grid showing what
  happens when the outcome model, the propensity model, or both are wrong

## Why this matters

Tenants that opt in to a feature differ from those that do not, so the raw
comparison can have the wrong sign. Adjusting for recorded differences
works only where the two groups overlap, and no choice among matching,
weighting and doubly robust estimation can remove a difference that was
never recorded. The simulation includes one such unrecorded factor, so
every estimate here lands about one point above the truth.

## Files

| File | Description |
|------|-------------|
| `propensity_adjustment_starter.py` | Start here — stub functions with TODOs and the provided simulator |
| `propensity_adjustment_solution.py` | Reference solution with expected output |
| `tests/test_propensity_adjustment.py` | Pytest tests grouped by exercise |

## Exercises

| Exercise | What to implement | Key concept |
|----------|------------------|-------------|
| 1 | `propensity()`, `overlap_summary()` | Score and overlap (Section 2.1–2.2) |
| 2 | `match_att()`, `smd()`, `matched_smd()` | Matching and balance (Sections 2.3, 2.5) |
| 3 | `ipw_att()`, `hajek_ate()`, `ipw_ate_unnormalized()`, `effective_sample_size()`, `trim()` | Weighting and its instability (Section 2.4) |
| 4 | `aipw_ate()`, `double_robust_grid()` | Double robustness (Section 3) |

## Running the tests

```bash
cd chapter_12/hands_on/propensity_adjustment
pytest tests/ -v

# One exercise at a time
pytest tests/ -v -k "TestExercise2"
```

## Prerequisites

- Python 3.9+
- `pip install numpy pytest`

## Verifying your implementation

```bash
python propensity_adjustment_solution.py
```
