# Natural-Language Preference-Dimension Learning

Replication code and data for **"From Weights to Words: Expressing and Editing
Preference Model Inferences in Natural Language."**

## What this repo contains

A pipeline that uses a large language model to discover an interpretable,
low-dimensional basis of preference dimensions from text descriptions of
options, and a regularized Bradley-Terry-Luce estimator that infers a
participant's preferences on that basis from binary choices and (optionally)
natural-language feedback. We instantiate it across four domains and validate
it in two pre-registered human-subjects experiments:

| Domain          | K  | Status        | N (experiment) |
|-----------------|----|---------------|----------------|
| dailydilemmas   | 10 | full pipeline | 450            |
| movies_100      | 10 | full pipeline | 449            |
| wines_100       | 15 | offline only  | —              |
| coalign_50      | 15 | offline only  | —              |

## Setup

```bash
# Python env (uses uv; pyproject.toml + uv.lock are pinned).
# The `analysis` extra (pandas/matplotlib/scipy) backs the Level-1 analysis
# scripts and the importable `w2w` API, so install it as well:
uv sync --extra analysis
```

**Level 1 (analysis from cached data) needs nothing beyond this Python env.**

For Levels 2 and 3 (simulations and full pipeline), you also need
OpenAI-compatible HTTP endpoints serving:

* `Qwen/Qwen3-Embedding-8B` (the encoder φ, last-token pooling) — for the
  embedding stage
* `Qwen/Qwen3-32B` (instruction-tuned) — for dimension discovery, option
  scoring, and the LLM-persona simulation

Both endpoints are spoken to via the OpenAI Python client. The cluster-
specific launch scripts that produced these endpoints in the original work
are not redistributed here; substitute any OpenAI-compatible vLLM, TGI, or
hosted-API setup. The `run_*.sh` pipeline scripts read the endpoint URLs
from the environment and need to be edited for your local discovery
mechanism.

## Reproducing the paper

There are three replication levels, each more from-scratch than the last.

### Level 1 — analysis only (cached experiment data)

Reproduces the tables and figures in §5 (basis evaluation) and §6 (behavioral
experiment) of the paper from the participant data shipped in
`experiments/{dilemmas,movies}/data.csv`:

```bash
python experiments/pipeline.py all
```

This runs `analyze.py` (H1/H2/H3 tests), `calibrate_methods.py` (the α/λ/
multiplier sweep), `learning_curves.py`, and `analyze_decomposition.py`,
producing all artifacts under `experiments/outputs/`. Joint paper figures
land in `experiments/outputs/paper/`.

### Level 2 — analysis + simulations (cached pipeline outputs)

Re-runs the synthetic and LLM-persona simulations on top of the discovered
basis. Requires a running Qwen3-32B endpoint for the LLM-persona sim.

```bash
python simulation/run_simulation.py        --help
python simulation/run_llm_simulation.py    --help
# Or invoke per-domain via the bash scripts (sections at the end).
```

### Level 3 — full pipeline from scratch

Each per-domain `run_*.sh` script orchestrates the eight pipeline stages
(prepare → embed → select → discover dimensions → score options → fit BTL →
find directions → evaluate). They expect vLLM endpoints to be running and
will exit early if not.

```bash
./run_dailydilemmas.sh
./run_movies_100.sh
./run_wines_100.sh
./run_coalign_50.sh
```

Each script is idempotent: stages skip if their outputs already exist.

The movies corpus (`datasets/movielens-32m-enriched.csv`) is gitignored and can
be regenerated from public sources with `datasets/download_movies.py`
(MovieLens-32M for title/genres, the TMDB API for director/cast, and an LLM for
the plot summaries; needs `TMDB_API_KEY` and an instruct endpoint). This script
is a *reconstruction* of the original enrichment step, which was run outside
version control — see its header for the forensic provenance.

The other corpora are built by `datasets/prepare_<domain>.py` + their
`*_prompt.txt` templates (see the per-domain `configs/*.yaml`). Their raw inputs
are gitignored and obtained separately:

* **wines** — the Kaggle "Wine Reviews" dataset (`zynicide/wine-reviews`,
  `winemag-data-130k-v2.csv`); place it at `datasets/wine-130k.csv`, then run
  `datasets/prepare_wines.py`.
* **coalign (LLM responses)** — a curated ≥10-rater subset of Meta's
  `facebookresearch/community-alignment-dataset`
  (`datasets/coalign_pairwise_comparisons_ge10.parquet`); then run
  `datasets/prepare_coalign.py`.
* **dailydilemmas** — fetched automatically by `datasets/prepare_dailydilemmas.py`
  from the `kellycyy/daily_dilemmas` HuggingFace dataset.

## Apply to your own dataset

The pipeline is domain-agnostic: point it at a CSV of options plus a short text
template and it discovers a labeled preference basis, fits direction vectors,
and emits a ready-to-deploy elicitation experiment. The four paper domains have
bespoke `run_<domain>.sh` scripts; for a **new** dataset use the generic,
config-driven `run_pipeline.sh`.

### 1. Prepare your data

- **Options CSV** — one row per choosable option, an id column plus whatever
  descriptive fields the encoder should see (`datasets/my_domain.csv`):

  ```csv
  item_id,title,blurb,price
  1,"Trail Runner X","Lightweight shoe for fast road runs...",120
  ```

- **Prompt template** — one line that renders a row into the text the encoder
  embeds, with `{column}` placeholders (`datasets/my_domain_prompt.txt`):

  ```
  Product for preference modeling. Name: {title}. Description: {blurb}. Price: {price}.
  ```

### 2. Write a config (`configs/my_domain.yaml`)

```yaml
name: my_domain                 # output namespace: datasets/<name>/, */outputs/<name>/
input_csv: datasets/my_domain.csv
id_column: item_id
template_file: datasets/my_domain_prompt.txt
text_column: blurb              # main text column for the option
display_column: title
domain: outdoor gear            # natural-language domain name (used in prompts)
domain_item: product
choice_context: A person is choosing which product to buy.

num_options: 100                # diverse options chosen by farthest-first traversal
num_dimensions: 15              # size of the discovered basis
n_dims_deployed: 10             # dims surfaced in the experiment (top-by-variance)
embedding_model: Qwen/Qwen3-Embedding-8B
instruct_model: Qwen/Qwen3-32B
```

### 3. Provide model endpoints

Two OpenAI-compatible endpoints are needed — an embedding model and an instruct
model — which the orchestration scripts discover on localhost via
`discover_servers.py`.

- **Local (vLLM):**

  ```bash
  ./serve.sh up        # launches embed :8003 + instruct :8004
  ./serve.sh status    # wait until both report UP
  ```

- **Hosted OpenAI-compatible API:** every Python stage accepts `--base-url` and
  `--api-key`, so you can run a stage directly against any endpoint, e.g.:

  ```bash
  python embed/embedder/embed_csv.py \
      --base-url https://your-host/v1 --api-key "$YOUR_API_KEY" \
      --model Qwen/Qwen3-Embedding-8B \
      --input-csv datasets/my_domain.csv \
      --template-file datasets/my_domain_prompt.txt \
      --output datasets/my_domain-embedded.parquet
  ```

  To drive the whole `run_pipeline.sh` against a hosted API, either expose it on
  a localhost port so `discover_servers.py` finds it, or replace the
  `INSTRUCT_URL=`/`EMBED_URL=` lines near the top of the script with your URLs.
  The method is model-agnostic; the paper used Qwen3-Embedding-8B + Qwen3-32B.

### 4. Run

```bash
./run_pipeline.sh configs/my_domain.yaml
```

This embeds the corpus, selects diverse options, discovers a labeled basis,
scores options and fits per-dimension BTL scores, fits direction vectors,
evaluates the basis (§5 metrics), and generates the deployable experiment
(reduced to `n_dims_deployed` dimensions, with the random-projection baseline).
Outputs land in `method_*/outputs/<name>/` and `web-interface/outputs/<name>/`.
Serve the experiment locally with:

```bash
cd web-interface && python3 -m http.server 8080   # then open index.html?domain=<name>
```

## Directory layout

```
configs/                   YAML pipeline configs (one per offline domain)
datasets/                  prep + selection scripts, embed templates,
                            per-domain selected-and-embedded parquet files
                            (download_movies.py rebuilds the movie corpus)
embed/                     vLLM embedder client + server launch
method_llm_examples/       Pipeline stage 1: pair → reasons → themes →
                            named unipolar dimensions
method_llm_gen/            Pipeline stage 2: LLM-as-judge per-option
                            scoring → Bradley-Terry scores
method_directions/         Pipeline stage 3: ridge regression maps
                            embeddings to dimension scores → V
simulation/                Weight-vector + LLM-persona simulations
web-interface/             The deployed Qualtrics-embedded experiment
                            (single-file HTML app + trial generator)
experiments/               Pre-registered analysis pipeline + raw
                            participant data + pre-registrations + figures
run_<domain>.sh            Per-domain end-to-end pipeline orchestration
discover_servers.py        Find running vLLM endpoints on the cluster
serve.sh                   Launch instruct + embed servers
```

## Method recap

For each domain we discover a basis V ∈ ℝ^(d×K) of K named, interpretable
preference directions. Inference for one participant:

```
(per-trial projections)   u_t = V^T (φ(a_t) − φ(a'_t)) ∈ ℝ^K
(BTL likelihood)          z_t ~ Bernoulli(σ(u_t^T θ))
(estimator)               θ̂ = argmin_θ  −Σ_t log σ((2z_t−1) u_t^T θ)
                                       + λ/2 ‖θ‖²
                                       + μ/2 ‖θ − θ̄‖²
```

θ̄ is a feedback-derived prior built from the participant's natural-language
edits to model inferences (zero in the choice-only condition). The estimator
(Newton's method) is implemented twice — once in Python for offline analysis,
once in JavaScript for the in-browser fit.

## Importable API (`w2w`)

The deterministic, endpoint-free core of the method is also packaged as a small
importable library, so you can reuse the estimator, direction fitting, and basis
metrics without the CLI:

```python
import w2w

# Regularized BTL estimate in the discovered K-dim basis (Eq. in the paper):
theta = w2w.fit_btl(U, y, lam=0.01, beta_prior=theta_bar, mu_prior=1.0)

# Ridge direction fitting and basis-evaluation metrics:
directions, alphas, r2_in, r2_cv = w2w.fit_ridge(X_centered, S)   # (N,K) scores S -> (K,d) directions
eig = w2w.pca_eigenvalues(X_centered)                             # choice-covariance spectrum
var_j, r_j, indep, coverage, pca_cov = w2w.compute_metrics(V, C_proj, eig)
```

These re-export the exact functions used in the paper analysis (single source of
truth — `experiments/analyze.py`, `method_directions/`). Importable when run from
the repository root, or after `pip install -e .` / `uv pip install -e .`; needs
the `analysis` extra. The LLM-driven *discovery* stages remain script-based (see
"Apply to your own dataset").

## Pre-registrations

The pre-registrations for both studies are available locally at
`experiments/{dilemmas,movies}/prereg.md`. External pre-registration links
are withheld during anonymous review.

## Citation

Author and venue information will be added after review.
