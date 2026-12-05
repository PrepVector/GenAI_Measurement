# Sections 5–6: Selection, endogeneity and diagnostics

## What you will build

The checks behind Tables 10.5.2 and 10.6.2 and Figure 10.6.1:

- Three readings of a random invitation: adopters versus the rest,
  intent-to-treat, and intent-to-treat scaled by the adoption rate
- A negative-control check, run with a good and a useless control
- An E-value calculator
- A placebo-date comparison with and without a trend

## Why this matters

When treatment is chosen, no regression removes bias from an unobserved
driver of the choice. What helps is finding assignment in the data and
testing assumptions that could fail: a negative control that shares the
outcome's confounders, a sensitivity measure that says how strong a
confounder would need to be, and placebo dates that show what the method
finds when nothing happened.

## Files

| File | Description |
|------|-------------|
| `design_checks_starter.py` | Start here — stub functions with TODOs and provided simulators |
| `design_checks_solution.py` | Reference solution with explanations |
| `tests/test_design_checks.py` | Pytest tests grouped by exercise |

## Exercises

| Exercise | What to implement | Key concept |
|----------|------------------|-------------|
| 4 | `intent_to_treat()` | Analyze by assignment (Section 5.3) |
| 5 | `negative_control()` | A control must share the outcome's confounders (Section 6.4) |
| 6 | `e_value()` | How strong confounding must be (Section 6.5) |

## Running the tests

```bash
cd chapter_10/hands_on/design_checks
pytest tests/ -v

# One exercise at a time
pytest tests/ -v -k "TestExercise4"
```

## Prerequisites

- Python 3.9+
- `pip install numpy pytest`

## Verifying your implementation

Run the solution to see the expected output:
```bash
python design_checks_solution.py
```

Expected output is embedded as `# Expected output:` comments at the bottom
of the solution file.
