# Section 2: Freshness monitoring pipeline

## What you will build

A freshness monitor for the indexed documents behind a RAG assistant that:

- Computes how stale each indexed document is relative to its source
- Measures ingestion lag across a set of documents
- Builds a per-domain freshness report against a configurable threshold
- Runs the monitor across all domains in one pass
- Serializes results into the Chapter 2 eval run record format
- Diffs two monitor runs to show what changed

## Why this matters

A RAG system can retrieve the right document and still give a wrong answer if that document is out of date. Freshness is a property of the index, not of the model, so it needs its own measurement that runs alongside the quality metrics.

## Files

| File | Description |
|------|-------------|
| `freshness_pipeline_starter.py` | Start here — stub functions with TODOs |
| `freshness_pipeline_solution.py` | Reference solution with explanations |
| `tests/test_freshness_pipeline.py` | Pytest tests grouped by exercise |

## Exercises

| Exercise | What to implement | Key concept |
|----------|------------------|-------------|
| 1 | `staleness_hours()`, `ingestion_lag_hours()` | Core staleness computation |
| 2 | `domain_report()` | Per-domain aggregation against a threshold |
| 3 | `run_monitor()` | Running the monitor across domains |
| 4 | `to_run_record()` | Serialization |
| 5 | `diff_freshness()` | Comparing two runs |

## Running the tests

```bash
cd chapter_03/hands_on/freshness_pipeline
pytest tests/ -v

# One exercise at a time
pytest tests/ -v -k "TestExercise1"
```

## Prerequisites

- Python 3.9+
- `pip install pytest`
- No API key required; this exercise uses only the Python standard library.

## Verifying your implementation

Run the solution to see expected output:
```bash
python freshness_pipeline_solution.py
```

The script runs the monitor on sample data and prints the results.
