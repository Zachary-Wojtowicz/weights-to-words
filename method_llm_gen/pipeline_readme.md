# LLM-Generated Feature Method (Fork)

This folder implements Method 2 from the project spec, with several enhancements
over the original `method_llm_gen`:

1. Ask an LLM to generate interpretable preference dimensions for a domain.
2. Score options on those dimensions with either:
   - Variant 1: direct per-option scalar judgments on a **0–5 integer scale**
   - Variant 2: pairwise judgments with **swap-test debiasing** followed by Bradley-Terry estimation
3. Write machine-readable outputs and a compact markdown summary including
   **cross-variant consistency diagnostics** (Spearman rho / Kendall tau).

## What changed from `method_llm_gen`

- **Swap-test debiasing**: Each pairwise comparison is evaluated twice with options
  swapped. Only pairs where the LLM gives the same winner both times are kept;
  inconsistent pairs are discarded before BT fitting.
- **Reasoning-before-score**: The direct scoring prompt now asks the LLM to generate
  a justification *before* the numeric score, improving alignment.
- **0–5 integer scale**: Direct scores use integers 0–5 instead of {-1, -0.5, 0, 0.5, 1}.
  All six levels have concrete behavioral anchors. Scores are normalized to [-1, 1]
  internally for comparison with BT scores.
- **Expanded scale anchors**: Every level (0 through 5) now has a detailed description
  in the scoring prompt so the LLM has a stable reference frame.
- **Increased pairwise coverage**: Default `pair_appearances_per_option` raised from
  20 to 30 for tighter BT estimates.
- **`--api-provider` flag**: Convenience flag for routing judge calls through OpenAI
  or Anthropic APIs without manually specifying base URLs.
- **Cross-variant consistency check**: The summary now includes Spearman rho and
  Kendall tau between direct scores and BT scores per dimension, flagging dimensions
  with tau < 0.3 as potentially unreliable.

## Main entry point

```bash
python3 method_llm_gen_fork/pipeline.py --help
```

## Usage examples

### Local vLLM endpoint

```bash
python3 method_llm_gen_fork/pipeline.py run-all \
  --config method_llm_gen_fork/configs/wines.json \
  --base-url http://localhost:8000/v1 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --api-key token-abc123
```

### OpenAI

```bash
python3 method_llm_gen_fork/pipeline.py run-all \
  --config method_llm_gen_fork/configs/wines.json \
  --api-provider openai \
  --model gpt-4o-mini \
  --api-key "$OPENAI_API_KEY"
```

The `--api-provider openai` flag sets the base URL to `https://api.openai.com/v1`
automatically. You can also omit `--api-key` if the `OPENAI_API_KEY` environment
variable is set.

### Anthropic

```bash
python3 method_llm_gen_fork/pipeline.py run-all \
  --config method_llm_gen_fork/configs/wines.json \
  --api-provider anthropic \
  --model claude-sonnet-4-20250514 \
  --api-key "$ANTHROPIC_API_KEY"
```

Uses `https://api.anthropic.com/v1` as the base URL. Falls back to the
`ANTHROPIC_API_KEY` environment variable if `--api-key` is not provided.

### Standalone consistency check

If you already have `direct_scores.csv` and `bt_scores.csv` from a previous run,
you can regenerate the summary with consistency diagnostics without re-running the
full pipeline:

```bash
python3 method_llm_gen_fork/pipeline.py consistency-check \
  --config method_llm_gen_fork/configs/wines.json \
  --output-dir method_llm_gen_fork/outputs/wines
```

## Scoring scale

Direct scores use a 6-point integer scale:

| Score | Meaning |
| ----: | ------- |
| 0 | Strongly and unambiguously at the low pole |
| 1 | Clearly at the low pole but not extreme |
| 2 | Leans toward the low pole with caveats |
| 3 | Leans toward the high pole with caveats |
| 4 | Clearly at the high pole but not extreme |
| 5 | Strongly and unambiguously at the high pole |

For comparison with BT scores (which are normalized to [-1, 1]), direct scores are
mapped via `(score - 2.5) / 2.5`.

## Files produced

- `dimensions.json`: generated preference dimensions
- `direct_scores.csv`: Variant 1 per-option scores (0–5 scale)
- `pairwise_judgments.csv`: Variant 2 comparison data (includes `swap_consistent` column)
- `bt_scores.csv`: Bradley-Terry estimated scores (fitted on consistent pairs only)
- `summary.md`: human-readable examples, top/bottom options, and cross-variant
  consistency diagnostics per dimension

## Input requirements

- A CSV or parquet file containing one row per option
- Preferably one text column describing the option in natural language
- Optional display column for cleaner summaries
- If no text column is configured or it is empty, the pipeline builds a description
  from the remaining row fields and automatically excludes `embedding`-type columns

## Description templates

- Add `template_path` in a domain config to point at a `.txt` file with placeholders
  like `{title}` or `{VALUE}`.
- Placeholder replacement is case-insensitive and skips `embedding`-type fields
  automatically.
- `datasets/wine_prompt.txt` is included as a concrete wine template.


---

## Compute setup

For local vLLM serving, see `embed/server/server.py` and the top-level
`serve.sh` script. `serve.sh` is a generic reference launcher (override the
models, ports, and dtype via environment variables — see the script header);
any OpenAI-compatible server or hosted API works just as well.

A working install needs a HuggingFace token (set `HF_TOKEN` in the
environment) and a writable cache directory (`HF_HOME`, `XDG_CACHE_HOME`,
`TORCH_HOME`). Concrete paths are environment-specific and out of scope here.
