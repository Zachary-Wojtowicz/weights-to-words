# Dilemmas analysis summary

_Generated 2026-06-16 22:26 by `analyze.py` from `data.csv` (N=450 responses, 450 analyzed)._

![Main figure](main_figure.png)

## Sample

- **Total responses:** 450
- **Excluded (incomplete):** 0
- **Analyzed:** 450

| Condition | N |
|---|---|
| Choice only | 153 |
| Affirm/remove | 146 |
| Category select | 151 |

## Hyperparameters

| Parameter | Value |
|---|---|
| α affirm/remove | **5.0** |
| α category select | **0.3** |
| λ (L2 regularization) | 0.01 |
| D (number of dimensions) | 10 |
| T (trials per participant) | 20 |
| Inference categories | 5 (per-dim quintile) |

## H1: predictive accuracy lift

Per-participant LOO accuracy (augmented − baseline). Paired one-sided t-test against 0; Holm-Bonferroni across the 3 conditions.

| Condition | N | Δacc | 95% CI | t | p (one-sided) | p_holm | d_z |
|---|---|---|---|---|---|---|---|
| Choice only | 153 | +0.073 | [+0.048, +0.098] | +5.69 | 0.0000 | 0.0000 | +0.46 |
| Affirm/remove | 146 | +0.018 | [+0.003, +0.032] | +2.44 | 0.0079 | 0.0157 | +0.20 |
| Category select | 151 | +0.010 | [-0.011, +0.030] | +0.91 | 0.1810 | 0.1810 | +0.07 |

## H2: summary preference

Signed 6-point Likert (positive = preferred augmented summary). One-sample Wilcoxon, alternative > 0; Holm-Bonferroni across the two inference conditions. `choice_only` is shown as a manipulation check (marked *mc*) and is not part of the H2 family.

| Condition | N | mean | 95% CI | median | W | p (one-sided) | p_holm | r_rb |
|---|---|---|---|---|---|---|---|---|
| Choice only *(mc)* | 153 | +0.80 | [+0.53, +1.08] | +1.0 | 8657.0 | 0.0000 | — | +0.47 |
| Affirm/remove | 146 | +0.47 | [+0.17, +0.78] | +1.0 | 6924.0 | 0.0010 | 0.0010 | +0.29 |
| Category select | 151 | +0.64 | [+0.34, +0.95] | +1.0 | 7853.5 | 0.0000 | 0.0001 | +0.37 |

## H3: prediction endorsement

Per-participant paired difference (augmented − baseline) on a 6-point accuracy rating. One-sample Wilcoxon, alternative > 0; Holm-Bonferroni across the 3 conditions.

| Condition | N | mean Δ | 95% CI | median | W | p (one-sided) | p_holm | r_rb |
|---|---|---|---|---|---|---|---|---|
| Choice only | 153 | +1.46 | [+1.05, +1.87] | +1.0 | 6108.0 | 0.0000 | 0.0000 | +0.63 |
| Affirm/remove | 146 | +0.43 | [-0.01, +0.88] | +0.0 | 3642.0 | 0.0251 | 0.0251 | +0.22 |
| Category select | 151 | +0.81 | [+0.38, +1.25] | +1.0 | 4655.0 | 0.0002 | 0.0005 | +0.37 |

## Notes

- **Sign convention:** positive = preferred augmented model. In `choice_only`, augmented = domain projection (vs random); in inference conditions, augmented = domain projection + feedback prior (vs domain projection alone).
- **Inclusion:** participants who completed all 20 trials, the summary comparison, and both prediction ratings.
- **All p-values are one-sided.** `p_holm` adjusts within each hypothesis family; H2 corrects across the two inference conditions only (`choice_only` H2 is a manipulation check).
- **CIs:** 95%, t-distribution with df = n−1.
- **Effect sizes:** d_z (paired Cohen's d) for H1; r_rb (rank-biserial correlation) for H2 and H3.
