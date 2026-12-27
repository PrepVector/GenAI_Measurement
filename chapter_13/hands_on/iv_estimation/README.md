# Section 1: Instrumental variables

## What you will build

The calculations behind Tables 13.1.1–13.1.4 and Figures 13.1.1–13.1.2:

- The first stage: how much a randomized prompt moves adoption
- The Wald ratio and two-stage least squares with a robust standard error
  and a first-stage F statistic
- A sweep over prompt strength showing what a weak instrument does
- A sweep over a direct effect of the prompt on success, which breaks exclusion

## Why this matters

Regression adjustment cannot remove the effect of maturity because maturity
is not recorded. A randomized prompt that changes adoption, and affects
success only through adoption, gives variation unrelated to maturity. The
price is a larger standard error, an estimate that describes only the tenants
the prompt moved, and an assumption (exclusion) that no test can confirm.

## Files

| File | Description |
|------|-------------|
| `iv_estimation_starter.py` | Start here — stub functions with TODOs and the provided simulator |
| `iv_estimation_solution.py` | Reference solution with expected output |
| `tests/test_iv_estimation.py` | Pytest tests grouped by exercise |

## Exercises

| Exercise | What to implement | Key concept |
|----------|------------------|-------------|
| 1 | `first_stage()`, `wald_iv()`, `tsls()` | Ratio of two effects, 2SLS (Sections 1.2–1.3) |
| 2 | `weak_instrument_sweep()`, `exclusion_sweep()` | Weak instruments and exclusion (Section 1.5) |

## Running the tests

```bash
cd chapter_13/hands_on/iv_estimation
pytest tests/ -v

# One exercise at a time
pytest tests/ -v -k "TestExercise2"
```

## Prerequisites

- Python 3.9+
- `pip install numpy pytest`

## Verifying your implementation

```bash
python iv_estimation_solution.py
```
