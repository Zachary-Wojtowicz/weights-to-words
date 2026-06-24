# Method calibration summary

_Generated 2026-06-16 22:23 by `calibrate_methods.py` from `data.csv`._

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
| Affirm/remove | 151 | `quintile_midpoints` | 0.01 | 0.01 | +0.0146 | [+0.0042, +0.0249] |
| Category select | 146 | `quintile_midpoints` | 0.1 | 0.01 | +0.0274 | [+0.0117, +0.0431] |

## Affirm/remove: top settings

_N = 151. Sorted by mean Δacc, top 8 cells shown._

| scheme | α | λ | Δacc | 95% CI |
|---|---|---|---|---|
| `quintile_midpoints` | 0.01 | 0.01 | +0.0146 | [+0.0042, +0.0249] |
| `linear_uniform` | 0.01 | 0.01 | +0.0146 | [+0.0047, +0.0245] |
| `extreme_uniform` | 0.01 | 0.01 | +0.0139 | [+0.0041, +0.0237] |
| `sign_uniform` | 0.01 | 0.01 | +0.0132 | [+0.0031, +0.0234] |
| `linear_variance` | 0.01 | 0.01 | +0.0126 | [+0.0023, +0.0229] |
| `quintile_midpoints` | 0.03 | 0.01 | +0.0060 | [-0.0079, +0.0199] |
| `sign_uniform` | 0.03 | 0.01 | +0.0040 | [-0.0093, +0.0172] |
| `linear_variance` | 0.03 | 0.01 | +0.0040 | [-0.0100, +0.0179] |

## Category select: top settings

_N = 146. Sorted by mean Δacc, top 8 cells shown._

| scheme | α | λ | Δacc | 95% CI |
|---|---|---|---|---|
| `quintile_midpoints` | 0.1 | 0.01 | +0.0274 | [+0.0117, +0.0431] |
| `extreme_uniform` | 0.1 | 0.01 | +0.0260 | [+0.0098, +0.0423] |
| `extreme_uniform` | 0.3 | 0.01 | +0.0243 | [+0.0070, +0.0416] |
| `linear_variance` | 0.1 | 0.01 | +0.0209 | [+0.0049, +0.0369] |
| `linear_uniform` | 0.1 | 0.01 | +0.0205 | [+0.0038, +0.0373] |
| `sign_uniform` | 0.03 | 0.01 | +0.0205 | [+0.0081, +0.0330] |
| `extreme_uniform` | 0.03 | 0.01 | +0.0202 | [+0.0073, +0.0331] |
| `linear_uniform` | 0.03 | 0.01 | +0.0202 | [+0.0072, +0.0332] |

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
