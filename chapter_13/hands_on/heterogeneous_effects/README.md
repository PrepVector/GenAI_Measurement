# Sections 3–5: Heterogeneous effects

## What you will build

The calculations behind Tables 13.3.1–13.3.2 and 13.5.1–13.5.2 and Figures
13.3.1 and 13.5.1–13.5.2:

- Effects by fifth of complexity from doubly robust scores, and an
  interaction test
- A simulation of what a search over 20 subgroups finds when the effect is
  the same for everyone
- A doubly robust learner with cross-fitted predictions, a calibration table,
  a targeting curve and a net-gain comparison of enabling rules

## Why this matters

An average of +4.0 hid effects from −2.5 to +10.3. Estimating who gains is
useful only if the subgroups were not searched for, the predictions are
calibrated, and the decision does not depend on the level of an estimate that
carries every bias of the adjustment underneath. The ranking can be trusted
more than the size of the gain.

## Files

| File | Description |
|------|-------------|
| `heterogeneous_effects_starter.py` | Start here — stub functions with TODOs and the provided simulator |
| `heterogeneous_effects_solution.py` | Reference solution with expected output |
| `tests/test_heterogeneous_effects.py` | Pytest tests grouped by exercise |

## Exercises

| Exercise | What to implement | Key concept |
|----------|------------------|-------------|
| 5 | `subgroup_effects()`, `interaction_test()`, `fishing_simulation()` | Subgroups and the multiple-comparison trap (Sections 3.3–3.4) |
| 6 | `dr_learner()`, `crossfit_predictions()`, `calibration_table()`, `targeting_gain()`, `policy_value()` | Learning, checking and using effects (Sections 4.3–5.3) |

## Running the tests

```bash
cd chapter_13/hands_on/heterogeneous_effects
pytest tests/ -v

# One exercise at a time
pytest tests/ -v -k "TestExercise6"
```

## Prerequisites

- Python 3.9+
- `pip install numpy pytest`

## Verifying your implementation

```bash
python heterogeneous_effects_solution.py
```
