# Sections 4–5: Staged rollouts and interrupted time series

## What you will build

The calculations behind Tables 11.4.1 and 11.5.1 and Figures 11.4.1 and
11.5.1:

- A two-way fixed effects regression for a staged rollout
- Cohort-by-week effects that use only not-yet-treated tiers as comparisons
- A segmented regression with and without seasonal terms
- A comparison of four methods when a redesign lands in the same week as an upgrade

## Why this matters

When an effect grows over time, a regression that uses already-treated
tiers as controls understates it. Comparing each cohort only with tiers
that have not launched yet avoids this. When everyone changes at once, a
segmented regression projects the earlier pattern forward, and it needs
seasonal terms and a comparison series to avoid mistaking a seasonal cycle
or a same-time redesign for the upgrade.

## Files

| File | Description |
|------|-------------|
| `staggered_its_starter.py` | Start here — stub functions with TODOs and provided simulators |
| `staggered_its_solution.py` | Reference solution with expected output |
| `tests/test_staggered_its.py` | Pytest tests grouped by exercise |

## Exercises

| Exercise | What to implement | Key concept |
|----------|------------------|-------------|
| 4 | `twfe_estimate()`, `cohort_week_effects()`, `summarize()` | Clean comparisons in a staged rollout (Sections 4.1–4.2) |
| 5 | `segmented_fit()`, `durbin_watson()` | Level and slope change (Sections 5.1–5.2) |
| 6 | `naive_before_after()`, `compare_methods()` | A comparison series trades bias for variance (Section 5.3) |

## Running the tests

```bash
cd chapter_11/hands_on/staggered_its
pytest tests/ -v

# One exercise at a time
pytest tests/ -v -k "TestExercise5"
```

## Prerequisites

- Python 3.9+
- `pip install numpy pytest`

## Verifying your implementation

```bash
python staggered_its_solution.py
```
