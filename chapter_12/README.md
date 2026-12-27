# Chapter 12: Matching, Propensity Scores, and Synthetic Control

This chapter covers three ways of building a comparison when treatment was
not randomized and a time-based design does not fit. Propensity scores
support matching and weighting among tenants that look alike on recorded
characteristics, doubly robust estimation protects against a misspecified
model, and synthetic control builds a counterfactual for a single treated
unit. It also shows how to ask how wrong an adjusted estimate could be and
how to report the result.

## Hands-on exercises

### Sections 1–3 — Propensity scores and doubly robust estimation (Exercises 1–4)
Folder: `hands_on/propensity_adjustment/`

Estimate a propensity score and check overlap, match with a caliper and
check balance, weight with trimming and normalization, and compare
regression, weighting and doubly robust estimation when the models are
right or wrong.

### Sections 4–5 — Synthetic control and sensitivity analysis (Exercises 5–6)
Folder: `hands_on/synthetic_sensitivity/`

Build a synthetic control for a regional launch with placebo and
leave-one-out checks, and compute Rosenbaum bounds on matched pairs.

## Prerequisites

- Familiarity with regression and the idea of a counterfactual (Chapter 10)
- Python 3.9+
- NumPy (`pip install -r requirements.txt` from the repo root)
- No Anthropic API key required
