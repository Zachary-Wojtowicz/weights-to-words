# Method calibration summary

_Generated 2026-06-16 22:20 by `calibrate_methods.py` from `data.csv`._

![Calibration sweep](calibration_sweep.png)

## What this is

For each inference method, search over (α, multiplier scheme) to find the combination that maximizes mean LOO accuracy lift (`projection_alpha − projection_only`). Reported with 95% CIs.

**Schemes compared:**

| Scheme | Dim weighting | Category spacing |
|---|---|---|
| `quintile_midpoints` | variance-weighted | quintile-derived (nonlinear) |
| `linear_variance` | variance-weighted | linear |
| `linear_uniform` | uniform | linear |
| `sign_uniform` | uniform | binary (love=like, skip=not_into) |
| `extreme_uniform` | uniform | only love/skip count |

**α grid:** [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 2.0, 5.0]
**λ grid:** [0.01]

Note: post-rescaling, only the *shape* of the prior matters (its L2 norm is normalized). So schemes differ in relative dim weighting and relative category spacing, not absolute magnitude.

## Optimal hyperparameters per method

| Method | N | scheme | α | λ | Δacc | 95% CI |
|---|---|---|---|---|---|---|
| Affirm/remove | 146 | `sign_uniform` | 5.0 | 0.01 | +0.0253 | [+0.0100, +0.0407] |
| Category select | 151 | `linear_uniform` | 0.3 | 0.01 | +0.0222 | [+0.0022, +0.0422] |

## Affirm/remove: top settings

_N = 146. Sorted by mean Δacc, top 8 cells shown._

| scheme | α | λ | Δacc | 95% CI |
|---|---|---|---|---|
| `sign_uniform` | 5.0 | 0.01 | +0.0253 | [+0.0100, +0.0407] |
| `linear_uniform` | 0.3 | 0.01 | +0.0253 | [+0.0112, +0.0395] |
| `linear_uniform` | 1.0 | 0.01 | +0.0253 | [+0.0112, +0.0395] |
| `sign_uniform` | 2.0 | 0.01 | +0.0247 | [+0.0093, +0.0400] |
| `linear_variance` | 0.1 | 0.01 | +0.0243 | [+0.0116, +0.0370] |
| `linear_uniform` | 5.0 | 0.01 | +0.0240 | [+0.0095, +0.0385] |
| `sign_uniform` | 1.0 | 0.01 | +0.0240 | [+0.0084, +0.0396] |
| `linear_variance` | 0.3 | 0.01 | +0.0236 | [+0.0103, +0.0370] |

## Category select: top settings

_N = 151. Sorted by mean Δacc, top 8 cells shown._

| scheme | α | λ | Δacc | 95% CI |
|---|---|---|---|---|
| `linear_uniform` | 0.3 | 0.01 | +0.0222 | [+0.0022, +0.0422] |
| `linear_uniform` | 0.03 | 0.01 | +0.0195 | [+0.0070, +0.0321] |
| `linear_variance` | 0.01 | 0.01 | +0.0189 | [+0.0094, +0.0283] |
| `quintile_midpoints` | 0.01 | 0.01 | +0.0179 | [+0.0090, +0.0268] |
| `linear_uniform` | 1.0 | 0.01 | +0.0172 | [-0.0029, +0.0373] |
| `linear_uniform` | 0.1 | 0.01 | +0.0169 | [-0.0003, +0.0340] |
| `linear_uniform` | 2.0 | 0.01 | +0.0169 | [-0.0034, +0.0372] |
| `sign_uniform` | 0.03 | 0.01 | +0.0169 | [+0.0044, +0.0293] |

## Reading the heatmap

- Rows: α (feedback prior strength). Columns: multiplier scheme.
- Cell color: mean LOO Δacc. Blue = prior helps; red = prior hurts.
- Black box: argmax cell for that condition.
- α=0 row is the post-rescaling sanity check: must be exactly 0.

## Notes

- **Metric:** mean LOO accuracy lift (augmented − baseline) across participants in the condition.
- **CIs:** 95%, t-distribution with df = n−1.
- **Inclusion:** participants who completed all 20 trials, the summary comparison, and both prediction ratings.
- **Caveat:** the argmax over a discrete grid has selection bias relative to the true optimum, especially when many cells have overlapping CIs. The heatmap is more informative than a single-cell winner.
