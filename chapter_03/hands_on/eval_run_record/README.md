# Section 5: Versioned evaluation run record and offline gate

## What you will build

A versioned record of each evaluation run, plus a gate that decides whether a change may ship:

- Hashes prompt files and datasets so every run is tied to exact inputs
- Builds an evaluation run record and serializes it to JSON
- Diffs two run records to show what changed between them
- Finds regressions in a run history and attributes them to a change
- Evaluates an offline gate with pass or fail conditions and prints a report

## Why this matters

Without a record of what was evaluated, a score change cannot be explained. Versioned artifacts make a regression traceable to a prompt, dataset or model change, and the gate turns the record into a ship or no-ship decision.

## Files

| File | Description |
|------|-------------|
| `eval_run_record_starter.py` | Start here — stub functions with TODOs |
| `eval_run_record_solution.py` | Reference solution with explanations |
| `tests/test_eval_run_record.py` | Pytest tests grouped by exercise |

## Exercises

| Exercise | What to implement | Key concept |
|----------|------------------|-------------|
| 1 | `hash_file_content()`, `hash_dataset()` | Deterministic content hashing |
| 2 | `build_run_record()`, `run_record_to_dict()` | Dataclass construction, serialization |
| 3 | `diff_run_records()` | Comparing two runs |
| 4 | `find_regression()`, `attribute_regression()` | Run history, regression attribution |
| 5 | `GateCondition`, `evaluate_gate()`, `print_gate_report()`, `gate_and_record()` | Offline gate |

## Running the tests

```bash
cd chapter_03/hands_on/eval_run_record
pytest tests/ -v

# One exercise at a time
pytest tests/ -v -k "TestExercise1"
```

The provided tests cover Exercise 5 (the offline gate). Check Exercises 1 to 4 by running the solution file and comparing against the expected output.

## Prerequisites

- Python 3.9+
- `pip install pytest`
- No API key required; this exercise uses only the Python standard library.

## Verifying your implementation

Run the solution to see expected output:
```bash
python eval_run_record_solution.py
```

Expected output is embedded as `# Expected output:` comments at the bottom of the solution file.
