# Dilemmas analysis summary

_Generated 2026-06-16 22:28 by `analyze.py` from `data.csv` (N=449 responses, 449 analyzed)._

![Main figure](main_figure.png)

## Sample

- **Total responses:** 449
- **Excluded (incomplete):** 0
- **Analyzed:** 449

| Condition | N |
|---|---|
| Choice only | 152 |
| Affirm/remove | 151 |
| Category select | 146 |

## Hyperparameters

| Parameter | Value |
|---|---|
| α affirm/remove | **0.01** |
| α category select | **0.1** |
| λ (L2 regularization) | 0.01 |
| D (number of dimensions) | 10 |
| T (trials per participant) | 20 |
| Inference categories | 5 (per-dim quintile) |

## H1: predictive accuracy lift

Per-participant LOO accuracy (augmented − baseline). Paired one-sided t-test against 0; Holm-Bonferroni across the 3 conditions.

| Condition | N | Δacc | 95% CI | t | p (one-sided) | p_holm | d_z |
|---|---|---|---|---|---|---|---|
| Choice only | 152 | +0.061 | [+0.033, +0.088] | +4.39 | 0.0000 | 0.0000 | +0.36 |
| Affirm/remove | 151 | +0.015 | [+0.004, +0.025] | +2.78 | 0.0031 | 0.0031 | +0.23 |
| Category select | 146 | +0.027 | [+0.012, +0.043] | +3.44 | 0.0004 | 0.0008 | +0.28 |

## H2: summary preference

Signed 6-point Likert (positive = preferred augmented summary). One-sample Wilcoxon, alternative > 0; Holm-Bonferroni across the two inference conditions. `choice_only` is shown as a manipulation check (marked *mc*) and is not part of the H2 family.

| Condition | N | mean | 95% CI | median | W | p (one-sided) | p_holm | r_rb |
|---|---|---|---|---|---|---|---|---|
| Choice only *(mc)* | 152 | +0.35 | [+0.05, +0.65] | +1.0 | 7074.0 | 0.0089 | — | +0.22 |
| Affirm/remove | 151 | +1.07 | [+0.79, +1.35] | +2.0 | 9051.5 | 0.0000 | 0.0000 | +0.58 |
| Category select | 146 | +1.37 | [+1.10, +1.64] | +2.0 | 9181.0 | 0.0000 | 0.0000 | +0.71 |

## H3: prediction endorsement

Per-participant paired difference (augmented − baseline) on a 6-point accuracy rating. One-sample Wilcoxon, alternative > 0; Holm-Bonferroni across the 3 conditions.

| Condition | N | mean Δ | 95% CI | median | W | p (one-sided) | p_holm | r_rb |
|---|---|---|---|---|---|---|---|---|
| Choice only | 152 | +2.17 | [+1.83, +2.52] | +2.0 | 7425.5 | 0.0000 | 0.0000 | +0.89 |
| Affirm/remove | 151 | +0.70 | [+0.27, +1.14] | +0.0 | 4296.0 | 0.0010 | 0.0019 | +0.33 |
| Category select | 146 | +0.52 | [+0.12, +0.92] | +0.0 | 4204.5 | 0.0072 | 0.0072 | +0.26 |

## Notes

- **Sign convention:** positive = preferred augmented model. In `choice_only`, augmented = domain projection (vs random); in inference conditions, augmented = domain projection + feedback prior (vs domain projection alone).
- **Inclusion:** participants who completed all 20 trials, the summary comparison, and both prediction ratings.
- **All p-values are one-sided.** `p_holm` adjusts within each hypothesis family; H2 corrects across the two inference conditions only (`choice_only` H2 is a manipulation check).
- **CIs:** 95%, t-distribution with df = n−1.
- **Effect sizes:** d_z (paired Cohen's d) for H1; r_rb (rank-biserial correlation) for H2 and H3.
