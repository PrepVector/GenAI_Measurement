# Chapter 10 — Hands-on exercises

## Exercise structure

Each exercise folder contains three things:

1. `*_starter.py` — start here. Functions are stubbed with TODO
   comments explaining exactly what to implement. The scenario data and
   the simulators are provided.

2. `*_solution.py` — the reference solution. Open this only after
   attempting the exercise. Every non-trivial decision is explained
   in an inline comment, and the expected output is embedded as
   `# Expected output:` comments at the bottom of the file.

3. `tests/test_*.py` — pytest tests that validate your implementation.
   Run `pytest tests/ -v` from inside the exercise folder. All tests
   should pass before you consider the exercise complete.

## Running the tests

From inside a specific exercise folder:
```bash
cd chapter_10/hands_on/observational_bias
pytest tests/ -v
```

## Order of exercises

Work through the exercises in the order they appear in the book:

1. `observational_bias/` — Exercises 1–3 (Sections 1–4)
2. `design_checks/` — Exercises 4–6 (Sections 5–6)

Neither exercise requires an Anthropic API key. All results are
simulated for illustration, not measured on a real system. The true effect
of agentic mode is +4 points in every simulation.
