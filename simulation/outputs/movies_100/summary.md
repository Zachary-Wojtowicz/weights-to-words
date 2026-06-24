# Simulation Summary (revamped)

Predicts the experimental DV: probability that a participant prefers the partial/projected K-dim summary over the unrestricted standard summary.

## Parameters

| Parameter | Value |
|-----------|-------|
| Users | 50 |
| Trials per user | 20 |
| Test pairs (held-out) | 200 |
| K (dimensions) | 25 |
| Top-K inferences visible | 3 |
| Participant noise (per-dim slip prob) | 0.1 |
| Beta (choice noise) | 2.0 |
| λ standard | 0.01 |
| λ partial  | 0.005 |
| γ (projection blend) | 1.0 |
| α default | 1.0 |
| α affirm | 1.0 |
| α categories | 1.0 |
| Rating temperature τ | 5.0 |
| Top-N dims shown in summary | 10 |
| Seed | 42 |

## Predicted Rating (P[partial > standard])

Probability the simulated participant prefers the partial K-dim summary (with feedback re-weighting) over the standard summary. 0.5 = no effect; >0.5 = partial preferred.

| Condition | Mean rating | SD | Pct > 0.5 |
|-----------|-------------|----|-----------|
| choice_only | 0.616 | 0.215 | 76% |
| inference_affirm | 0.716 | 0.198 | 84% |
| inference_categories | 0.791 | 0.155 | 94% |

## Summary-Quality Means

Quality scores against ground-truth w*. Higher is better. `combined` = 0.5·spearman + 0.5·(2·top-N sign agreement − 1).

| Condition | Fit | spearman | topn_sign | topn_overlap | combined |
| --- | --- | --- | --- | --- | --- |
| choice_only | random_projection | 0.198 | 0.222 | 0.426 | -0.179 |
| choice_only | projection_only | 0.292 | 0.290 | 0.444 | -0.064 |
| choice_only | projection_alpha | 0.292 | 0.290 | 0.444 | -0.064 |
| inference_affirm | random_projection | 0.238 | 0.250 | 0.426 | -0.131 |
| inference_affirm | projection_only | 0.353 | 0.306 | 0.456 | -0.017 |
| inference_affirm | projection_alpha | 0.474 | 0.364 | 0.490 | 0.101 |
| inference_categories | random_projection | 0.192 | 0.232 | 0.414 | -0.172 |
| inference_categories | projection_only | 0.337 | 0.296 | 0.430 | -0.035 |
| inference_categories | projection_alpha | 0.498 | 0.404 | 0.504 | 0.153 |

## LOO Choice Accuracy at T

| Condition | random_proj | projection_only | projection_alpha | D alpha-rand |
|-----------|-------------|-----------------|------------------|-------------|
| choice_only | 0.551 | 0.647 | 0.647 | +0.096 |
| inference_affirm | 0.542 | 0.615 | 0.627 | +0.085 |
| inference_categories | 0.568 | 0.627 | 0.639 | +0.071 |

## LOO Log-Likelihood at T

| Condition | LL random_proj | LL projection_only | LL projection_alpha | D alpha-rand |
|-----------|----------------|--------------------|--------------------|-------------|
| choice_only | -0.6855 | -0.9731 | -0.9731 | -0.2876 |
| inference_affirm | -0.6849 | -0.9859 | -0.6576 | +0.0273 |
| inference_categories | -0.6773 | -0.9581 | -0.6519 | +0.0254 |

## Significance Tests (paired Wilcoxon)

Tests whether the predicted rating is reliably > 0.5 within each condition (i.e., the partial-K-dim summary wins) and whether inference conditions differ from choice_only.

| Comparison | n | mean | Wilcoxon p |
|------------|---|------|------------|
| choice_only vs 0.5 | 50 | 0.616 | 0.0004 |
| inference_affirm vs 0.5 | 50 | 0.716 | 0.0000 |
| inference_categories vs 0.5 | 50 | 0.791 | 0.0000 |
| inference_affirm vs choice_only | 50 | Δ=+0.100 | 0.0074 |
| inference_categories vs choice_only | 50 | Δ=+0.175 | 0.0000 |

## Learning Curves (test acc by trial count)

Mean held-out accuracy across users at each checkpoint. Should rise monotonically with more trials if learning is working.

| Condition | Fit | T=3 | T=7 | T=11 | T=15 | T=20 |
| --- | --- | --- | --- | --- | --- | --- |
| choice_only | random_projection | 0.519 | 0.519 | 0.556 | 0.528 | 0.551 |
| choice_only | projection_only | 0.535 | 0.557 | 0.629 | 0.605 | 0.647 |
| choice_only | projection_alpha | 0.535 | 0.557 | 0.629 | 0.605 | 0.647 |
| inference_affirm | random_projection | 0.625 | 0.543 | 0.553 | 0.549 | 0.542 |
| inference_affirm | projection_only | 0.583 | 0.583 | 0.589 | 0.613 | 0.615 |
| inference_affirm | projection_alpha | 0.688 | 0.617 | 0.636 | 0.593 | 0.627 |
| inference_categories | random_projection | 0.463 | 0.603 | 0.544 | 0.541 | 0.568 |
| inference_categories | projection_only | 0.520 | 0.609 | 0.584 | 0.613 | 0.627 |
| inference_categories | projection_alpha | 0.512 | 0.641 | 0.616 | 0.637 | 0.639 |

**⚠ Non-monotonic learning detected (acc didn't improve from mid-T to end-T):**

- choice_only/random_projection: T=12→0.560, T=20→0.551
- inference_affirm/random_projection: T=12→0.553, T=20→0.542

## Go/No-Go Read

- Predicted win rate (other > standard) — choice_only: 76% · inference_affirm: 84% · inference_categories: 94%
- A meaningful experimental effect requires the inference conditions to be reliably above choice_only AND the Wilcoxon-vs-0.5 test to reach p<0.05 with the planned N.
- If the inference conditions don't outperform choice_only in this sim, sweep `--participant-noise` (try 0.0 / 0.15 / 0.30) and `--num-trials` to find the regime where the effect emerges.
