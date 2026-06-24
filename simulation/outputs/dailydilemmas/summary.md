# Simulation Summary (revamped)

Predicts the experimental DV: probability that a participant prefers the partial/projected K-dim summary over the unrestricted standard summary.

## Parameters

| Parameter | Value |
|-----------|-------|
| Users | 50 |
| Trials per user | 20 |
| Test pairs (held-out) | 200 |
| K (dimensions) | 20 |
| Top-K inferences visible | 3 |
| Participant noise (per-dim slip prob) | 0.1 |
| Beta (choice noise) | 2.0 |
| λ standard | 0.01 |
| λ partial  | 0.01 |
| γ (projection blend) | 1.0 |
| α default | 2.0 |
| α affirm | 2.0 |
| α categories | 2.0 |
| Rating temperature τ | 5.0 |
| Top-N dims shown in summary | 10 |
| Seed | 42 |

## Predicted Rating (P[partial > standard])

Probability the simulated participant prefers the partial K-dim summary (with feedback re-weighting) over the standard summary. 0.5 = no effect; >0.5 = partial preferred.

| Condition | Mean rating | SD | Pct > 0.5 |
|-----------|-------------|----|-----------|
| choice_only | 0.566 | 0.264 | 60% |
| inference_affirm | 0.779 | 0.156 | 96% |
| inference_categories | 0.802 | 0.144 | 96% |

## Summary-Quality Means

Quality scores against ground-truth w*. Higher is better. `combined` = 0.5·spearman + 0.5·(2·top-N sign agreement − 1).

| Condition | Fit | spearman | topn_sign | topn_overlap | combined |
| --- | --- | --- | --- | --- | --- |
| choice_only | random_projection | 0.164 | 0.212 | 0.516 | -0.206 |
| choice_only | projection_only | 0.258 | 0.250 | 0.518 | -0.121 |
| choice_only | projection_alpha | 0.258 | 0.250 | 0.518 | -0.121 |
| inference_affirm | random_projection | 0.120 | 0.188 | 0.494 | -0.252 |
| inference_affirm | projection_only | 0.341 | 0.272 | 0.544 | -0.057 |
| inference_affirm | projection_alpha | 0.445 | 0.328 | 0.572 | 0.051 |
| inference_categories | random_projection | 0.130 | 0.188 | 0.498 | -0.247 |
| inference_categories | projection_only | 0.303 | 0.274 | 0.564 | -0.074 |
| inference_categories | projection_alpha | 0.508 | 0.334 | 0.604 | 0.088 |

## LOO Choice Accuracy at T

| Condition | random_proj | projection_only | projection_alpha | D alpha-rand |
|-----------|-------------|-----------------|------------------|-------------|
| choice_only | 0.522 | 0.587 | 0.587 | +0.065 |
| inference_affirm | 0.536 | 0.590 | 0.627 | +0.091 |
| inference_categories | 0.540 | 0.562 | 0.619 | +0.079 |

## LOO Log-Likelihood at T

| Condition | LL random_proj | LL projection_only | LL projection_alpha | D alpha-rand |
|-----------|----------------|--------------------|--------------------|-------------|
| choice_only | -0.6947 | -0.8829 | -0.8829 | -0.1882 |
| inference_affirm | -0.6847 | -0.8679 | -0.6741 | +0.0106 |
| inference_categories | -0.6895 | -0.9257 | -0.6760 | +0.0134 |

## Significance Tests (paired Wilcoxon)

Tests whether the predicted rating is reliably > 0.5 within each condition (i.e., the partial-K-dim summary wins) and whether inference conditions differ from choice_only.

| Comparison | n | mean | Wilcoxon p |
|------------|---|------|------------|
| choice_only vs 0.5 | 50 | 0.566 | 0.0678 |
| inference_affirm vs 0.5 | 50 | 0.779 | 0.0000 |
| inference_categories vs 0.5 | 50 | 0.802 | 0.0000 |
| inference_affirm vs choice_only | 50 | Δ=+0.213 | 0.0000 |
| inference_categories vs choice_only | 50 | Δ=+0.235 | 0.0000 |

## Learning Curves (test acc by trial count)

Mean held-out accuracy across users at each checkpoint. Should rise monotonically with more trials if learning is working.

| Condition | Fit | T=3 | T=7 | T=11 | T=15 | T=20 |
| --- | --- | --- | --- | --- | --- | --- |
| choice_only | random_projection | 0.548 | 0.513 | 0.508 | 0.509 | 0.522 |
| choice_only | projection_only | 0.495 | 0.545 | 0.564 | 0.537 | 0.587 |
| choice_only | projection_alpha | 0.495 | 0.545 | 0.564 | 0.537 | 0.587 |
| inference_affirm | random_projection | 0.588 | 0.548 | 0.560 | 0.531 | 0.536 |
| inference_affirm | projection_only | 0.535 | 0.554 | 0.569 | 0.573 | 0.590 |
| inference_affirm | projection_alpha | 0.614 | 0.655 | 0.620 | 0.605 | 0.627 |
| inference_categories | random_projection | 0.413 | 0.489 | 0.524 | 0.525 | 0.540 |
| inference_categories | projection_only | 0.516 | 0.543 | 0.551 | 0.549 | 0.562 |
| inference_categories | projection_alpha | 0.571 | 0.589 | 0.624 | 0.612 | 0.619 |

**⚠ Non-monotonic learning detected (acc didn't improve from mid-T to end-T):**

- inference_affirm/random_projection: T=12→0.560, T=20→0.536

## Go/No-Go Read

- Predicted win rate (other > standard) — choice_only: 60% · inference_affirm: 96% · inference_categories: 96%
- A meaningful experimental effect requires the inference conditions to be reliably above choice_only AND the Wilcoxon-vs-0.5 test to reach p<0.05 with the planned N.
- If the inference conditions don't outperform choice_only in this sim, sweep `--participant-noise` (try 0.0 / 0.15 / 0.30) and `--num-trials` to find the regime where the effect emerges.
