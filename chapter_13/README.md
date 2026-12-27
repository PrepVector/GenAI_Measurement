# Chapter 13: Instrumental Variables, Regression Discontinuity, and Heterogeneous Effects

This chapter picks up two problems left open by Chapter 12: the bias from an
unrecorded factor, and the fact that every estimate so far was an average.
An instrumental variable uses a randomized prompt to move adoption without
touching success any other way. A regression discontinuity compares tenants
just on either side of a cutoff rule. The second half asks for whom the
effect is larger: estimating by subgroup, why searching many subgroups
misleads, a doubly robust learner, and how to check that predicted effects
are calibrated and useful for a decision.

## Hands-on exercises

### Section 1 — Instrumental variables (Exercises 1–2)
Folder: `hands_on/iv_estimation/`

Estimate the first stage, the Wald ratio and two-stage least squares, then
see what a weak prompt and a prompt with a direct effect do to the estimate.

### Section 2 — Regression discontinuity (Exercises 3–4)
Folder: `hands_on/rd_design/`

Fit a local linear estimate at the cutoff across bandwidths, then run the
density, placebo-cutoff and donut checks, including on data where tenants
move themselves over the cutoff.

### Sections 3–5 — Heterogeneous effects (Exercises 5–6)
Folder: `hands_on/heterogeneous_effects/`

Estimate effects by subgroup, test an interaction, measure how many false
subgroups a search finds, then build a doubly robust learner, check its
calibration, and evaluate a targeting rule against a cost.

## Prerequisites

- Familiarity with propensity scores and doubly robust estimation (Chapter 12)
- Python 3.9+
- NumPy (`pip install -r requirements.txt` from the repo root)
- No Anthropic API key required
