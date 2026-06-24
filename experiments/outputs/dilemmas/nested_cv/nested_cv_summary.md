# Nested-CV hyperparameter selection

_Generated 2026-06-16 22:52 by `calibrate_methods_nested.py` from `data.csv`._

## What this is

Nested participant-level cross-validation (K = 5 outer folds, seed = 0, selection rule = `argmax`).

For each outer fold, the inner grid search picks `(scheme, α, λ)` on the outer-train participants only, and the outer-test participants' per-participant LOO Δacc is recorded at the chosen cell. Pooled stats below are over all participants — each contributes exactly one held-out Δacc, scored at a hyperparameter cell chosen without ever seeing their data.

**α grid:** `[0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 2.0, 5.0]`
**λ grid:** `[0.001, 0.01, 0.1, 1.0]`
**schemes:** `['quintile_midpoints', 'linear_variance', 'linear_uniform', 'sign_uniform', 'extreme_uniform']`

## Pooled per-condition held-out Δacc

| Condition | N | Δacc | 95% CI | t | p (one-sided) | d_z |
|---|---|---|---|---|---|---|
| Choice only | 153 | +0.0810 | [+0.0559, +0.1062] | +6.37 | 0.0000 | +0.51 |
| Affirm/remove | 146 | +0.0452 | [+0.0264, +0.0640] | +4.74 | 0.0000 | +0.39 |
| Category select | 151 | +0.0225 | [+0.0016, +0.0435] | +2.12 | 0.0177 | +0.17 |

## Hyperparameters chosen per outer fold

### Choice only

| Fold | scheme | α | λ | inner-train Δacc | inner SE | n_train | n_test |
|---|---|---|---|---|---|---|---|
| 0 | `none` | 0.0 | 0.1 | +0.0898 | 0.0146 | 122 | 31 |
| 1 | `none` | 0.0 | 0.1 | +0.0828 | 0.0125 | 122 | 31 |
| 2 | `none` | 0.0 | 1.0 | +0.0852 | 0.0145 | 122 | 31 |
| 3 | `none` | 0.0 | 0.1 | +0.0748 | 0.0143 | 123 | 30 |
| 4 | `none` | 0.0 | 0.1 | +0.0817 | 0.0147 | 123 | 30 |

_Modal choice: `scheme=none`, `α=0.0`, `λ=0.1` (4/5 folds)._

### Affirm/remove

| Fold | scheme | α | λ | inner-train Δacc | inner SE | n_train | n_test |
|---|---|---|---|---|---|---|---|
| 0 | `linear_uniform` | 0.3 | 0.001 | +0.0509 | 0.0098 | 116 | 30 |
| 1 | `sign_uniform` | 1.0 | 0.001 | +0.0538 | 0.0104 | 117 | 29 |
| 2 | `sign_uniform` | 1.0 | 0.001 | +0.0389 | 0.0107 | 117 | 29 |
| 3 | `sign_uniform` | 1.0 | 0.001 | +0.0504 | 0.0101 | 117 | 29 |
| 4 | `linear_uniform` | 0.3 | 0.001 | +0.0483 | 0.0104 | 117 | 29 |

_Modal choice: `scheme=sign_uniform`, `α=1.0`, `λ=0.001` (3/5 folds)._

### Category select

| Fold | scheme | α | λ | inner-train Δacc | inner SE | n_train | n_test |
|---|---|---|---|---|---|---|---|
| 0 | `linear_variance` | 5.0 | 0.001 | +0.0271 | 0.0119 | 120 | 31 |
| 1 | `linear_uniform` | 0.3 | 0.001 | +0.0421 | 0.0112 | 121 | 30 |
| 2 | `sign_uniform` | 0.01 | 0.001 | +0.0289 | 0.0075 | 121 | 30 |
| 3 | `linear_uniform` | 0.1 | 0.001 | +0.0355 | 0.0123 | 121 | 30 |
| 4 | `linear_variance` | 5.0 | 0.001 | +0.0401 | 0.0116 | 121 | 30 |

_Modal choice: `scheme=linear_variance`, `α=5.0`, `λ=0.001` (2/5 folds)._

## Notes

- Each participant contributes exactly one held-out Δacc, scored at the cell chosen on the outer-train participants of its fold. No participant's data influences the cell used to score it.
- The inner cell selection uses the rule `argmax`. `argmax` picks the cell with the largest inner-train mean Δacc. `1se` picks the simplest cell (smallest α, then preferred scheme order, then smallest λ) whose inner-train mean is within 1 SEM of the argmax mean.
- Paired one-sided t-test of pooled Δacc against 0; CIs are 95% t-distribution with df = n − 1.
- For the two inference conditions the inner sweep is over (scheme, α, λ); `choice_only` has no prior, so its inner sweep is over λ only and the scheme/α columns above are sentinels.
