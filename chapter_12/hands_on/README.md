# Chapter 12 — Hands-on exercises

## Exercise structure

Each exercise folder contains three things:

1. `*_starter.py` — start here. Functions are stubbed with TODO
   comments explaining what to implement. The simulators are provided.

2. `*_solution.py` — the reference solution. Open this only after
   attempting the exercise. The expected output is embedded as
   `# Expected output:` comments at the bottom of the file.

3. `tests/test_*.py` — pytest tests that validate your implementation.
   Run `pytest tests/ -v` from inside the exercise folder. All tests
   should pass before you consider the exercise complete.

## Running the tests

From inside a specific exercise folder:
```bash
cd chapter_12/hands_on/propensity_adjustment
pytest tests/ -v
```

## Order of exercises

Work through the exercises in the order they appear in the book:

1. `propensity_adjustment/` — Exercises 1–4 (Sections 1–3)
2. `synthetic_sensitivity/` — Exercises 5–6 (Sections 4–5)

Neither exercise requires an Anthropic API key. All results are simulated
for illustration, not measured on a real system. In the opt-in data the
true effect of agentic mode is +4.0 points; in the regional launch it is
+3.0 points.
