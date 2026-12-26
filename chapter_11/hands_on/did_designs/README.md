# Sections 1–3: Difference-in-differences with a comparison group

## What you will build

The calculations behind Table 11.1.1, Figures 11.2.1 and 11.3.1–11.3.2 and
Table 11.3.1:

- The 2×2 difference-in-differences estimate for a three-tier reranker rollout
- An event study relative to the week before launch
- Difference-in-differences estimates at placebo launch dates
- Estimates under a differential trend, anticipation and a launch-week
  service effect, and a trend-adjusted estimate

## Why this matters

A before-and-after change mixes the treatment effect with everything else
that changed in the same weeks. A comparison group that lived through the
same weeks removes the shared part, but only if the two groups would have
moved together without the treatment. The event study and placebo dates
test what can be tested, and the violation scenarios show what they cannot
see.

## Files

| File | Description |
|------|-------------|
| `did_designs_starter.py` | Start here — stub functions with TODOs and the provided simulator |
| `did_designs_solution.py` | Reference solution with expected output |
| `tests/test_did_designs.py` | Pytest tests grouped by exercise |

## Exercises

| Exercise | What to implement | Key concept |
|----------|------------------|-------------|
| 1 | `did_2x2()` | Two differences (Section 1.3) |
| 2 | `event_study()`, `placebo_dids()` | Evidence for parallel trends (Sections 2.2, 3.1) |
| 3 | `violation_scenarios()`, `trend_adjusted_did()` | What diagnostics can and cannot see (Sections 3.2–3.3) |

## Running the tests

```bash
cd chapter_11/hands_on/did_designs
pytest tests/ -v

# One exercise at a time
pytest tests/ -v -k "TestExercise2"
```

## Prerequisites

- Python 3.9+
- `pip install numpy pytest`

## Verifying your implementation

```bash
python did_designs_solution.py
```
