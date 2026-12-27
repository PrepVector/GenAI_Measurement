# Section 2: Regression discontinuity

## What you will build

The calculations behind Tables 13.2.1–13.2.3 and Figures 13.2.1–13.2.3:

- A triangular-kernel local linear estimate of the jump at a cutoff
- A table of estimates across bandwidths
- A density check, placebo cutoffs and a donut estimate, run on clean data
  and on data where tenants move themselves over the cutoff

## Why this matters

Busier tenants do better anyway, so the raw gap between tenants above and
below the cutoff is several times the true effect. Comparing tenants just on
either side removes that gap, but only if tenants cannot choose their side.
A pile-up just above the cutoff is the sign that they can.

## Files

| File | Description |
|------|-------------|
| `rd_design_starter.py` | Start here — stub functions with TODOs and the provided simulator |
| `rd_design_solution.py` | Reference solution with expected output |
| `tests/test_rd_design.py` | Pytest tests grouped by exercise |

## Exercises

| Exercise | What to implement | Key concept |
|----------|------------------|-------------|
| 3 | `local_linear()`, `bandwidth_table()` | Local estimate and bandwidth choice (Section 2.2) |
| 4 | `density_jump()`, `placebo_cutoffs()`, `donut_estimate()` | Checks and manipulation (Section 2.3) |

## Running the tests

```bash
cd chapter_13/hands_on/rd_design
pytest tests/ -v

# One exercise at a time
pytest tests/ -v -k "TestExercise4"
```

## Prerequisites

- Python 3.9+
- `pip install numpy pytest`

## Verifying your implementation

```bash
python rd_design_solution.py
```
