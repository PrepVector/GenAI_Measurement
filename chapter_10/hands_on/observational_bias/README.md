# Sections 1–4: Confounding, mediators and colliders

## What you will build

The simulations behind Tables 10.1.1, 10.3.1 and 10.4.1 and Figure 10.4.2:

- A decomposition of the naive estimate into the true effect plus a bias term
- A sweep that shrinks the confounding until the naive estimate recovers
- Three adjustment sets, two of which control for mediators
- The feedback-only analysis that conditions on a collider

## Why this matters

Adjustment is not always the remedy. Controlling for a variable fixed before
treatment removes confounding, while controlling for something the treatment
changes removes part of the effect, and restricting to rows the treatment and
outcome both influence creates a difference that was not there. Reproducing
each mistake shows how large the errors are.

## Files

| File | Description |
|------|-------------|
| `observational_bias_starter.py` | Start here — stub functions with TODOs and provided simulators |
| `observational_bias_solution.py` | Reference solution with explanations |
| `tests/test_observational_bias.py` | Pytest tests grouped by exercise |

## Exercises

| Exercise | What to implement | Key concept |
|----------|------------------|-------------|
| 1 | `bias_decomposition()`, `confounding_sweep()` | Naive = adjusted + γ × δ |
| 2 | `adjustment_sets()` | Mediators and the total effect |
| 3 | `feedback_share_by_arm()`, `collider_estimates()` | Conditioning on a collider |

## Running the tests

```bash
cd chapter_10/hands_on/observational_bias
pytest tests/ -v

# One exercise at a time
pytest tests/ -v -k "TestExercise1"
```

## Prerequisites

- Python 3.9+
- `pip install numpy pytest`

## Verifying your implementation

Run the solution to see the expected output:
```bash
python observational_bias_solution.py
```

Expected output is embedded as `# Expected output:` comments at the
bottom of the solution file.
