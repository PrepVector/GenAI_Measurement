# Chapter 10: When Randomization Is Not Possible and What Can Go Wrong

This chapter opens the part of the book on observational causal inference.
It shows how an assistant's opt-in data can point the wrong way, how causal
diagrams and adjustment sets protect an estimate, how adjusting for the wrong
variable backfires, how selection and endogeneity defeat a better model, and
which checks to run before trusting an estimate.

## Hands-on exercises

### Sections 1–4 — Confounding, mediators and colliders (Exercises 1–3)
Folder: `hands_on/observational_bias/`

Simulate opt-in agentic mode and decompose the bias in the naive estimate,
compare three adjustment sets that include mediators, and see how
restricting the analysis to queries that left feedback conditions on a
collider.

### Sections 5–6 — Selection, endogeneity and diagnostics (Exercises 4–6)
Folder: `hands_on/design_checks/`

Analyze a random invitation by assignment, test a negative control that
does and does not share the outcome's confounders, and compute E-values and
placebo-date estimates.

## Prerequisites

- Familiarity with linear regression and the idea of a confounder (Section 1)
- Python 3.9+
- NumPy (`pip install -r requirements.txt` from the repo root)
- No Anthropic API key required
