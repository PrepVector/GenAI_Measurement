# Section 3: Agent evaluation pipeline

## What you will build

A two-level judge for agent trajectories that:

- Scores each tool call against a reference call (step-level judge)
- Scores whether the task as a whole met its success criteria (task-level judge)
- Combines both into a single evaluation of a trajectory
- Checks that a wrong retrieval lowers the task score (stress test)
- Serializes evaluations into the Chapter 2 eval run record format
- Summarizes a batch of evaluations into run-level metrics

## Why this matters

An agent can reach a correct final answer through a bad sequence of steps, or fail after a nearly perfect one. Scoring only the final answer hides both cases. Step-level and task-level scores together show where a trajectory went wrong.

## Files

| File | Description |
|------|-------------|
| `agent_evaluator_starter.py` | Start here — stub functions with TODOs |
| `agent_evaluator_solution.py` | Reference solution with explanations |
| `tests/test_agent_evaluator.py` | Pytest tests grouped by exercise |

## Exercises

| Exercise | What to implement | Key concept |
|----------|------------------|-------------|
| 1 | `evaluate_tool_call()` and its system prompt | Step-level LLM judge |
| 2 | `evaluate_task_completion()` and its system prompt | Task-level LLM judge |
| 3 | `evaluate_agent_trajectory()` | Combining step and task scores |
| 4 | No new function; tests run Exercise 3 on a bad trajectory | Stress testing the judges |
| 5 | `to_run_record()`, `summarise_run()` | Serialization, run-level aggregation |

## Running the tests

```bash
cd chapter_03/hands_on/agent_evaluator
pytest tests/ -v

# One exercise at a time
pytest tests/ -v -k "TestExercise1"
```

## Prerequisites

- Python 3.9+
- `pip install anthropic pytest`
- `export ANTHROPIC_API_KEY=your_key_here`

## Verifying your implementation

Run the solution to see expected output:
```bash
python agent_evaluator_solution.py
```

The script evaluates a sample trajectory and prints the scores. Judge responses vary between runs, so exact scores will differ.
