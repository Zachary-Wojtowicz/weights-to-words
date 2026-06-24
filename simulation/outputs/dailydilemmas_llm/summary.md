# LLM-Persona Simulation Summary (revamped)

Predicts the experimental DV: probability that an LLM-persona participant prefers the partial/projected K-dim summary over the unrestricted standard summary, after T training trials.

## Parameters

| Parameter | Value |
|-----------|-------|
| Personas | 20 |
| Persona model | Qwen/Qwen3-32B |
| Choice model | Qwen/Qwen3-32B |
| Trials per persona | 20 |
| Test pairs (held-out) | 50 |
| Top-K inferences visible | 3 |
| λ standard | 10.0 |
| λ partial  | 0.05 |
| Rating temperature τ | 20.0 |
| Seed | 42 |

## Predicted Rating (P[partial > standard])

| Condition | Mean | SD | Pct > 0.5 |
|-----------|------|----|-----------|
| choice_only | 0.814 | 0.093 | 100% |
| inference_affirm | 0.818 | 0.085 | 100% |
| inference_categories | 0.802 | 0.094 | 100% |

## Held-Out Log-Likelihood (primary quality signal)

| Condition | LL standard | LL projected | LL partial | Δ proj−std | Δ part−std |
|-----------|-------------|--------------|------------|------------|------------|
| choice_only | -0.6918 | -0.6132 | -0.6132 | +0.0787 | +0.0787 |
| inference_affirm | -0.6918 | -0.6132 | -0.6125 | +0.0787 | +0.0793 |
| inference_categories | -0.6918 | -0.6132 | -0.6170 | +0.0787 | +0.0748 |

## Held-Out Choice Accuracy

| Condition | Acc standard | Acc projected | Acc partial |
|-----------|--------------|---------------|-------------|
| choice_only | 0.686 | 0.708 | 0.708 |
| inference_affirm | 0.686 | 0.708 | 0.703 |
| inference_categories | 0.686 | 0.708 | 0.716 |

## Significance Tests

| Comparison | n | mean Δ rating | Wilcoxon p |
|------------|---|---------------|------------|
| choice_only vs 0.5 | 20 | +0.314 | 0.0000 |
| inference_affirm vs 0.5 | 20 | +0.318 | 0.0000 |
| inference_categories vs 0.5 | 20 | +0.302 | 0.0000 |
| inference_affirm vs choice_only | 20 | +0.004 | 0.5217 |
| inference_categories vs choice_only | 20 | -0.012 | 0.4749 |

## Learning Curves (test acc by trial count)

Mean held-out accuracy across personas at each checkpoint. Should rise with more trials if learning is working.

| Condition | Fit | T=1 | T=5 | T=10 | T=15 | T=20 |
| --- | --- | --- | --- | --- | --- | --- |
| choice_only | standard | 0.611 | 0.619 | 0.668 | 0.679 | 0.686 |
| choice_only | projected | 0.627 | 0.631 | 0.707 | 0.706 | 0.708 |
| choice_only | partial | 0.627 | 0.631 | 0.707 | 0.706 | 0.708 |
| inference_affirm | standard | 0.611 | 0.619 | 0.668 | 0.679 | 0.686 |
| inference_affirm | projected | 0.627 | 0.631 | 0.707 | 0.706 | 0.708 |
| inference_affirm | partial | 0.624 | 0.641 | 0.702 | 0.709 | 0.703 |
| inference_categories | standard | 0.611 | 0.619 | 0.668 | 0.679 | 0.686 |
| inference_categories | projected | 0.627 | 0.631 | 0.707 | 0.706 | 0.708 |
| inference_categories | partial | 0.631 | 0.613 | 0.703 | 0.713 | 0.716 |

