# Chapter 11 — Hands-on exercises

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
cd chapter_11/hands_on/did_designs
pytest tests/ -v
```

## Order of exercises

Work through the exercises in the order they appear in the book:

1. `did_designs/` — Exercises 1–3 (Sections 1–3)
2. `staggered_its/` — Exercises 4–6 (Sections 4–5)

Neither exercise requires an Anthropic API key. All results are simulated
for illustration, not measured on a real system. The true effect of the
reranker is +2.0 points in its first week, growing by 0.5 points per week
for six weeks.
