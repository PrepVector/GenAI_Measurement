# Chapter 11: Difference-in-Differences and Interrupted Time Series

This chapter covers two designs for learning from changes over time when
randomization was not possible. Difference-in-differences uses customers who
have not been upgraded yet as the comparison group, and interrupted time
series uses the product's own projected history. It shows what each design
assumes, how to test those assumptions, why a standard regression can
mislead in a staged rollout, and how to choose between the designs and
report the result.

## Hands-on exercises

### Sections 1–3 — Difference-in-differences with a comparison group (Exercises 1–3)
Folder: `hands_on/did_designs/`

Reproduce the 2×2 estimate from a three-tier rollout, compute an event study
and placebo-date estimates, and see how a differential trend, anticipation
and a launch-week service effect each bias the estimate.

### Sections 4–5 — Staged rollouts and interrupted time series (Exercises 4–6)
Folder: `hands_on/staggered_its/`

Compare a two-way fixed effects regression with a cohort-by-week estimator
when the effect grows over time, fit a segmented regression with and without
seasonal terms, and use a comparison series to remove a same-time redesign.

## Prerequisites

- Familiarity with linear regression and the idea of a counterfactual (Chapter 10)
- Python 3.9+
- NumPy (`pip install -r requirements.txt` from the repo root)
- No Anthropic API key required
