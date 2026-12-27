# Chapter 13 — Hands-on exercises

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
cd chapter_13/hands_on/iv_estimation
pytest tests/ -v
```

## Order of exercises

Work through the exercises in the order they appear in the book:

1. `iv_estimation/` — Exercises 1–2 (Section 1)
2. `rd_design/` — Exercises 3–4 (Section 2)
3. `heterogeneous_effects/` — Exercises 5–6 (Sections 3–5)

None requires an Anthropic API key. All results are simulated for
illustration, not measured on a real system. The true effect of agentic mode
is +4.0 points in the opt-in data and +3.0 points in the cutoff data.
