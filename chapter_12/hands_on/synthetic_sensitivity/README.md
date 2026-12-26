# Sections 4–5: Synthetic control and sensitivity analysis

## What you will build

The calculations behind Tables 12.4.1–12.4.2 and 12.5.1 and Figures
12.4.1–12.4.2:

- Simplex-constrained synthetic control weights by projected gradient descent
- The post-launch effect, an equal-weight difference-in-differences
  comparison, placebo-permutation ratios and leave-one-out estimates
- Rosenbaum bounds on matched-pair differences, and the critical value of
  the hidden-difference parameter Γ

## Why this matters

When one unit is treated there is no standard error to compute. The
placebo permutation judges the real gap against what the method produces
for units that were never treated, and leave-one-out shows whether one
donor carries the answer. Rosenbaum bounds then ask how large a hidden
difference between matched tenants would have to be to erase the finding.

## Files

| File | Description |
|------|-------------|
| `synthetic_sensitivity_starter.py` | Start here — stub functions with TODOs and the provided simulators |
| `synthetic_sensitivity_solution.py` | Reference solution with expected output |
| `tests/test_synthetic_sensitivity.py` | Pytest tests grouped by exercise |

## Exercises

| Exercise | What to implement | Key concept |
|----------|------------------|-------------|
| 5 | `sc_weights()`, `sc_fit()`, `did_equal_weights()`, `placebo_ratios()`, `leave_one_out()` | Synthetic control and its checks (Section 4) |
| 6 | `rosenbaum_pvalue()`, `critical_gamma()` | Rosenbaum bounds (Section 5.2) |

## Running the tests

```bash
cd chapter_12/hands_on/synthetic_sensitivity
pytest tests/ -v

# One exercise at a time
pytest tests/ -v -k "TestExercise5"
```

## Prerequisites

- Python 3.9+
- `pip install numpy pytest`

## Verifying your implementation

```bash
python synthetic_sensitivity_solution.py
```
