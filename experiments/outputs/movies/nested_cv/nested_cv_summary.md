# Nested-CV hyperparameter selection

_Generated 2026-06-16 23:22 by `calibrate_methods_nested.py` from `data.csv`._

## What this is

Nested participant-level cross-validation (K = 5 outer folds, seed = 0, selection rule = `argmax`).

For each outer fold, the inner grid search picks `(scheme, α, λ)` on the outer-train participants only, and the outer-test participants' per-participant LOO Δacc is recorded at the chosen cell. Pooled stats below are over all participants — each contributes exactly one held-out Δacc, scored at a hyperparameter cell chosen without ever seeing their data.

**α grid:** `[0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 2.0, 5.0]`
**λ grid:** `[0.001, 0.01, 0.1, 1.0]`
**schemes:** `['quintile_midpoints', 'linear_variance', 'linear_uniform', 'sign_uniform', 'extreme_uniform']`

## Pooled per-condition held-out Δacc

| Condition | N | Δacc | 95% CI | t | p (one-sided) | d_z |
|---|---|---|---|---|---|---|
| Choice only | 152 | +0.0678 | [+0.0403, +0.0953] | +4.87 | 0.0000 | +0.39 |
| Affirm/remove | 151 | -0.0070 | [-0.0209, +0.0070] | -0.98 | 0.8362 | -0.08 |
| Category select | 146 | +0.0264 | [+0.0087, +0.0441] | +2.94 | 0.0019 | +0.24 |

## Hyperparameters chosen per outer fold

### Choice only

| Fold | scheme | α | λ | inner-train Δacc | inner SE | n_train | n_test |
|---|---|---|---|---|---|---|---|
| 0 | `none` | 0.0 | 0.1 | +0.0653 | 0.0152 | 121 | 31 |
| 1 | `none` | 0.0 | 0.1 | +0.0669 | 0.0153 | 121 | 31 |
| 2 | `none` | 0.0 | 0.1 | +0.0615 | 0.0161 | 122 | 30 |
| 3 | `none` | 0.0 | 0.1 | +0.0660 | 0.0150 | 122 | 30 |
| 4 | `none` | 0.0 | 0.1 | +0.0791 | 0.0161 | 122 | 30 |

_Modal choice: `scheme=none`, `α=0.0`, `λ=0.1` (5/5 folds)._

### Affirm/remove

| Fold | scheme | α | λ | inner-train Δacc | inner SE | n_train | n_test |
|---|---|---|---|---|---|---|---|
| 0 | `sign_uniform` | 5.0 | 1.0 | +0.0208 | 0.0094 | 120 | 31 |
| 1 | `quintile_midpoints` | 1.0 | 1.0 | +0.0165 | 0.0065 | 121 | 30 |
| 2 | `quintile_midpoints` | 0.01 | 0.01 | +0.0145 | 0.0060 | 121 | 30 |
| 3 | `linear_uniform` | 0.01 | 0.01 | +0.0157 | 0.0053 | 121 | 30 |
| 4 | `linear_variance` | 0.01 | 0.001 | +0.0211 | 0.0091 | 121 | 30 |

_Modal choice: `scheme=sign_uniform`, `α=5.0`, `λ=1.0` (1/5 folds)._

### Category select

| Fold | scheme | α | λ | inner-train Δacc | inner SE | n_train | n_test |
|---|---|---|---|---|---|---|---|
| 0 | `extreme_uniform` | 0.03 | 0.001 | +0.0345 | 0.0100 | 116 | 30 |
| 1 | `extreme_uniform` | 0.03 | 0.001 | +0.0282 | 0.0097 | 117 | 29 |
| 2 | `extreme_uniform` | 0.03 | 0.001 | +0.0389 | 0.0095 | 117 | 29 |
| 3 | `linear_variance` | 0.03 | 0.001 | +0.0312 | 0.0100 | 117 | 29 |
| 4 | `extreme_uniform` | 0.3 | 0.001 | +0.0385 | 0.0112 | 117 | 29 |

_Modal choice: `scheme=extreme_uniform`, `α=0.03`, `λ=0.001` (3/5 folds)._

## Notes

- Each participant contributes exactly one held-out Δacc, scored at the cell chosen on the outer-train participants of its fold. No participant's data influences the cell used to score it.
- The inner cell selection uses the rule `argmax`. `argmax` picks the cell with the largest inner-train mean Δacc. `1se` picks the simplest cell (smallest α, then preferred scheme order, then smallest λ) whose inner-train mean is within 1 SEM of the argmax mean.
- Paired one-sided t-test of pooled Δacc against 0; CIs are 95% t-distribution with df = n − 1.
- For the two inference conditions the inner sweep is over (scheme, α, λ); `choice_only` has no prior, so its inner sweep is over λ only and the scheme/α columns above are sentinels.
