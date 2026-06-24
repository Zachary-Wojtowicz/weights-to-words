"""
Unified analysis pipeline for the natural-language preference learning paper.

A single entry point that drives the four existing analysis scripts to produce
all per-domain results and joint paper figures from a single canonical
configuration.

Subcommands
-----------
    calibrate <dataset>          Find optimal (alpha, lambda, scheme) per condition
                                 AND a single-alpha optimum, save to optima.json.
    analyze   <dataset>          Run analyze.py + learning_curves.py at:
                                  - deployed hyperparameters (pre-reg analysis)
                                  - single-alpha optimum (paper headline)
                                  - per-condition optima (appendix)
    decomposition                Compute Coverage / Cov/PCA_K / mean Indep
                                 across all paper datasets, write LaTeX table.
    paper                        Assemble the joint paper figures and tables.
                                 Reads from each dataset's outputs; writes to
                                 outputs/paper/.
    all                          calibrate -> analyze -> decomposition -> paper,
                                 across every dataset flagged include_in_paper.

Examples
--------
    python experiments/pipeline.py all
    python experiments/pipeline.py calibrate dilemmas
    python experiments/pipeline.py analyze dilemmas
    python experiments/pipeline.py decomposition
    python experiments/pipeline.py paper

Design notes
------------
- Driven entirely by experiments/configs.py. Adding a new dataset is one
  edit there; the pipeline picks it up.
- Existing scripts (analyze.py, calibrate_methods.py, learning_curves.py,
  analyze_decomposition.py) are untouched. The pipeline shells out to them
  with appropriate flags rather than importing them directly, so any of the
  per-script commands shown in older docs continue to work standalone.
- Fail-fast: any subprocess error stops the pipeline immediately. Re-run the
  failed command to debug.
- Outputs are organized as:
    experiments/outputs/<dataset>/deployed/        # pre-reg analysis
    experiments/outputs/<dataset>/optimal_single/  # paper headline (one alpha)
    experiments/outputs/<dataset>/optimal_per/     # appendix (per-condition)
    experiments/outputs/<dataset>/calibration/     # sweep + optima.json
    experiments/outputs/decomposition/             # cross-domain Table 1
    experiments/outputs/paper/                     # joint figures + tables
"""

import argparse
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from configs import (  # noqa: E402
    DATASETS, REPO_ROOT, OUTPUTS_DIR,
    paper_datasets, output_dir, paper_output_dir, decomposition_output_dir,
)
from analyze import (t_ci, COND_LABELS, COND_COLORS, CONDITIONS,  # noqa: E402
                     INFERENCE_CONDITIONS, DOMAIN_STYLE)
from palette import MODEL_COLORS  # noqa: E402
import figstyle  # noqa: E402 — shared, portable figure style (figstyle.py + paper.mplstyle)

# Apply the project-wide publication style: bold fonts; large sizes scaled so
# they land at ~6–9pt once the source figure is downscaled to NeurIPS column
# width; Okabe-Ito colourblind-safe cycle; clean spines; 300-DPI tight save.
figstyle.use()

# Explicit element sizes come from figstyle (which mirrors paper.mplstyle) so the
# whole project shares one set of numbers — change them there, not here.
from figstyle import (  # noqa: E402
    FS_SUPTITLE, FS_TITLE, FS_AXLABEL, FS_TICK, FS_LEGEND, FS_SIG,
)
FS_DOMAIN = FS_TITLE   # domain titles in absolute-H1 panels (== title size)


# ============================================================================
# Subprocess helper (fail-fast)
# ============================================================================
def run(cmd, cwd=None, label=None):
    """Run a shell command. On failure, print details and exit immediately."""
    label = label or " ".join(str(c) for c in cmd[:3])
    print(f"\n>>> {label}")
    print(f"    {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(
        [str(c) for c in cmd], cwd=str(cwd) if cwd else None,
        capture_output=False, text=True,
    )
    if result.returncode != 0:
        print(f"\n[FAIL] {label}  (exit={result.returncode})")
        sys.exit(result.returncode)


# ============================================================================
# Subcommand: calibrate
# ============================================================================
def find_single_alpha_optimum(sweep_json):
    """From a calibration_sweep.json, find the single (scheme, alpha, lambda)
    that maximizes mean lift POOLED across affirm + categories.

    The sweep file already has per-(condition, scheme, alpha, lambda) cells.
    We pool by averaging the per-cell mean lifts of affirm and categories at
    each shared (scheme, alpha, lambda).
    """
    cells = sweep_json["cells"]
    pooled = defaultdict(list)  # (scheme, alpha, lambda) -> [(n, mean), ...]
    for key_str, cell in cells.items():
        cond, scheme, alpha, lam = key_str.split("|")
        if cond not in ("inference_affirm", "inference_categories"):
            continue
        pooled[(scheme, float(alpha), float(lam))].append(
            (cell["n"], cell["mean_diff"])
        )
    best = None
    for (scheme, alpha, lam), entries in pooled.items():
        if len(entries) < 2:
            continue  # need both conditions to count as "pooled"
        # Sample-size-weighted mean across conditions
        total_n = sum(n for n, _ in entries)
        if total_n == 0:
            continue
        pooled_mean = sum(n * m for n, m in entries) / total_n
        if best is None or pooled_mean > best["pooled_mean"]:
            best = {
                "scheme": scheme,
                "alpha": alpha,
                "lambda": lam,
                "pooled_mean": pooled_mean,
                "per_condition": [
                    {"n": n, "mean_diff": m} for n, m in entries
                ],
            }
    return best


def cmd_calibrate(dataset_key):
    if dataset_key not in DATASETS:
        sys.exit(f"Unknown dataset: {dataset_key}")
    cfg = DATASETS[dataset_key]
    out = output_dir(dataset_key, "calibration")
    out.mkdir(parents=True, exist_ok=True)

    # 1. Run the calibration sweep into the dataset's calibration/ folder.
    run([
        sys.executable, SCRIPT_DIR / "calibrate_methods.py",
        "--data", cfg["data"],
        "--out-dir", out,
    ], cwd=REPO_ROOT, label=f"calibrate({dataset_key})")

    # 2. Read sweep results, derive both per-condition and single-alpha optima.
    sweep_json_path = out / "calibration_sweep.json"
    if not sweep_json_path.exists():
        sys.exit(f"calibrate_methods did not produce {sweep_json_path}")
    sweep = json.loads(sweep_json_path.read_text())

    per_condition = sweep.get("optimal_per_condition", {}) or {}
    single = find_single_alpha_optimum(sweep)

    optima = {
        "dataset": dataset_key,
        "deployed": cfg["deployed"],
        "per_condition_optimum": per_condition,
        "single_alpha_optimum": single,
    }
    optima_path = out / "optima.json"
    optima_path.write_text(json.dumps(optima, indent=2))
    print(f"\n>>> Wrote: {optima_path}")
    if single is not None:
        print(f"    Single-alpha optimum: scheme={single['scheme']}, "
              f"alpha={single['alpha']}, lambda={single['lambda']}, "
              f"pooled mean Δacc={single['pooled_mean']:+.4f}")
    if per_condition:
        for cond, b in per_condition.items():
            if not b:
                continue
            print(f"    {cond}: alpha={b['alpha']}, lambda={b['lam']}, "
                  f"scheme={b['scheme']}, Δacc={b['mean_diff']:+.4f}")


# ============================================================================
# Subcommand: analyze
# ============================================================================
def cmd_analyze(dataset_key):
    if dataset_key not in DATASETS:
        sys.exit(f"Unknown dataset: {dataset_key}")
    cfg = DATASETS[dataset_key]

    # --- 1. deployed: pre-registered hyperparameters ---
    deployed_out = output_dir(dataset_key, "deployed")
    deployed_out.mkdir(parents=True, exist_ok=True)
    run([
        sys.executable, SCRIPT_DIR / "analyze.py",
        "--data", cfg["data"],
        "--out-dir", deployed_out,
        "--alpha", cfg["deployed"]["alpha"],
        "--lambda-partial", cfg["deployed"]["lambda"],
    ], cwd=REPO_ROOT, label=f"analyze({dataset_key}, deployed)")
    run([
        sys.executable, SCRIPT_DIR / "learning_curves.py",
        "--data", cfg["data"],
        "--out-dir", deployed_out,
    ], cwd=REPO_ROOT, label=f"learning_curves({dataset_key}, deployed)")

    # --- 2 + 3. optimal variants (if calibration has been run) ---
    optima_path = output_dir(dataset_key, "calibration") / "optima.json"
    if not optima_path.exists():
        print(f"\n[WARN] No calibration found for {dataset_key} at {optima_path}.")
        print("       Run `pipeline.py calibrate` first to also produce optimal-config analyses.")
        return
    optima = json.loads(optima_path.read_text())

    # Single-alpha (paper headline)
    single = optima.get("single_alpha_optimum")
    if single is not None:
        single_out = output_dir(dataset_key, "optimal_single")
        single_out.mkdir(parents=True, exist_ok=True)
        run([
            sys.executable, SCRIPT_DIR / "analyze.py",
            "--data", cfg["data"],
            "--out-dir", single_out,
            "--alpha", single["alpha"],
            "--lambda-partial", single["lambda"],
        ], cwd=REPO_ROOT, label=f"analyze({dataset_key}, optimal_single)")

    # Per-condition (appendix)
    per_cond = optima.get("per_condition_optimum") or {}
    aff = per_cond.get("inference_affirm") or {}
    cat = per_cond.get("inference_categories") or {}
    if aff and cat:
        # The two conditions may have different lambdas. analyze.py supports
        # only one lambda per run, so when they differ we bias to the affirm
        # lambda and warn (the alternative would be to invoke analyze.py
        # twice, but the resulting figure splices wouldn't be honest about
        # what mu_prior values the random/projection_only fits actually used).
        per_out = output_dir(dataset_key, "optimal_per")
        per_out.mkdir(parents=True, exist_ok=True)
        if aff.get("lam") != cat.get("lam"):
            print(f"\n[WARN] Per-condition optima have different lambdas: "
                  f"affirm={aff['lam']}, categories={cat['lam']}. "
                  f"Using affirm's lambda for the joint analyze.py run.")
        run([
            sys.executable, SCRIPT_DIR / "analyze.py",
            "--data", cfg["data"],
            "--out-dir", per_out,
            "--alpha-affirm", aff["alpha"],
            "--alpha-categories", cat["alpha"],
            "--lambda-partial", aff.get("lam", cfg["deployed"]["lambda"]),
        ], cwd=REPO_ROOT, label=f"analyze({dataset_key}, optimal_per)")


# ============================================================================
# Subcommand: nested_cv
# ============================================================================
def _holm(pvals):
    """Holm-Bonferroni on a list of p-values. Returns list (same order)."""
    pvals = [float("nan") if p is None else float(p) for p in pvals]
    n = len(pvals)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: pvals[i])
    adj = [None] * n
    running = 0.0
    for rank, idx in enumerate(order):
        if pvals[idx] != pvals[idx]:  # NaN
            adj[idx] = None
            continue
        a = (n - rank) * pvals[idx]
        running = max(running, a)
        adj[idx] = min(running, 1.0)
    return adj


def cmd_nested_cv(dataset_key):
    """Nested participant-level CV: tune (scheme, α, λ) on outer-train
    participants, score held-out per-participant Δacc on outer-test, pool
    across folds. Produces an honest version of the H1 inference-condition
    bars.

    Writes outputs/<dataset>/nested_cv/{nested_cv_summary.json,
    nested_cv_summary.md, nested_cv_per_participant.csv, summary.json}.
    The summary.json is in the same schema as deployed/summary.json so the
    joint paper figure can render it without further changes."""
    if dataset_key not in DATASETS:
        sys.exit(f"Unknown dataset: {dataset_key}")
    cfg = DATASETS[dataset_key]

    # Need the deployed analysis on disk: H2 and H3 are copied verbatim into
    # the nested_cv summary (H2/H3 reflect participants' judgments of
    # summaries that were rendered at the deployed α at the moment of data
    # collection — they cannot be honestly re-fit under post-hoc-tuned
    # hyperparameters). H1 for all three conditions, including choice_only,
    # comes from the nested-CV run.
    deployed_summary_path = output_dir(dataset_key, "deployed") / "summary.json"
    if not deployed_summary_path.exists():
        sys.exit(f"Need {deployed_summary_path}. Run `pipeline.py analyze "
                 f"{dataset_key}` first.")

    out = output_dir(dataset_key, "nested_cv")
    out.mkdir(parents=True, exist_ok=True)

    # 1. Run the nested CV sweep.
    run([
        sys.executable, SCRIPT_DIR / "calibrate_methods_nested.py",
        "--data", cfg["data"],
        "--out-dir", out,
    ], cwd=REPO_ROOT, label=f"nested_cv({dataset_key})")

    # 2. Read the nested CV results.
    nested_json_path = out / "nested_cv_summary.json"
    if not nested_json_path.exists():
        sys.exit(f"calibrate_methods_nested did not produce {nested_json_path}")
    nested = json.loads(nested_json_path.read_text())

    # 3. Build summary.json in analyze.py's schema by splicing nested-CV
    #    pooled stats into the deployed summary's H1 inference-condition cells.
    deployed = json.loads(deployed_summary_path.read_text())
    spliced = json.loads(json.dumps(deployed))  # deep copy
    # analyze.py writes h1 as {cond: cell, ...} directly (not nested under
    # "by_cond"). Splice into that top-level mapping.
    h1_by_cond = spliced.setdefault("h1", {})
    pooled_stats = nested.get("pooled_stats", {}) or {}
    pooled_rows = nested.get("pooled_rows", {}) or {}

    for cond in ("choice_only", "inference_affirm", "inference_categories"):
        s = pooled_stats.get(cond) or {}
        rows = [{"pid": r["pid"], "diff": r["diff"],
                 "aug_acc": r["loo_aug"], "base_acc": r["loo_base"],
                 "outer_fold": r["outer_fold"],
                 "chosen_scheme": r["chosen_scheme"],
                 "chosen_alpha": r["chosen_alpha"],
                 "chosen_lambda": r["chosen_lambda"]}
                for r in (pooled_rows.get(cond) or [])]
        if not s:
            continue  # nested CV didn't run for this condition; leave deployed
        h1_by_cond[cond] = {
            "n": s.get("n", 0),
            "rows": rows,
            "mean_diff": s.get("mean_diff"),
            "sd_diff": s.get("sd_diff"),
            "t": s.get("t"),
            "p_one_sided": s.get("p_one_sided"),
            "d_z": s.get("d_z"),
        }

    # Recompute Holm across the H1 family (all three cells are nested-CV
    # held-out now).
    h1_conds = ["choice_only", "inference_affirm", "inference_categories"]
    pvals = [h1_by_cond.get(c, {}).get("p_one_sided") for c in h1_conds]
    adj = _holm(pvals)
    for c, a in zip(h1_conds, adj):
        if c in h1_by_cond and a is not None:
            h1_by_cond[c]["p_holm"] = a

    # Stamp the schema so downstream consumers can tell which variant they
    # are reading.
    spliced["_variant"] = "nested_cv"
    spliced["_nested_cv_meta"] = {
        "data_path": nested.get("data_path"),
        "args": nested.get("args"),
        "n_per_condition": nested.get("n_per_condition"),
        "chosen_by_cond": nested.get("chosen_by_cond"),
        "note": "h1 (all three conditions) = pooled per-participant held-out "
                "Δacc under nested K-fold CV. choice_only's inner search is "
                "over λ only (no prior); inference conditions search "
                "(scheme, α, λ). H2 and H3 are copied from deployed because "
                "they are participant judgments of summaries that were "
                "actually shown at deployed α and cannot be honestly re-fit.",
    }

    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(spliced, indent=2))
    print(f"\n>>> Wrote: {summary_path}")

    # Print pooled headline so it's visible in the run log.
    print("\nNested-CV pooled H1 (held-out):")
    for c in h1_conds:
        cell = h1_by_cond.get(c, {})
        m = cell.get("mean_diff")
        ci = None
        # Recompute CI from rows for display parity with the figure.
        diffs = [r.get("diff") for r in (cell.get("rows") or [])]
        diffs = [d for d in diffs if d is not None]
        if len(diffs) >= 2:
            arr = np.array(diffs, dtype=float)
            mean, ci_half = t_ci(arr)
            ci = (mean - ci_half, mean + ci_half)
        p = cell.get("p_one_sided")
        ph = cell.get("p_holm")
        if m is None:
            print(f"  {c:<22s}  (no data)")
        else:
            ci_str = (f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "—")
            print(f"  {c:<22s}  N={cell.get('n', 0):<3d}  Δacc={m:+.4f}  "
                  f"95% CI {ci_str}  p={p:.4f}  p_holm={ph:.4f}")


# ============================================================================
# Subcommand: decomposition
# ============================================================================
def cmd_decomposition():
    out = decomposition_output_dir()
    out.mkdir(parents=True, exist_ok=True)
    # Emit all four domains (Table 1 + the per-dimension tables) from the single
    # option-corpus generator. No --domains filter: the generator covers every
    # deployed basis (online domains recomputed, offline read from cache).
    cmd = [
        sys.executable, SCRIPT_DIR / "analyze_decomposition.py",
        "--latex-out", out / "decomposition_table.tex",
        "--perdim-out", out / "perdim_tables.tex",
    ]
    run(cmd, cwd=REPO_ROOT, label="decomposition")


# ============================================================================
# Subcommand: paper (joint figures + tables)
# ============================================================================
def _load_summary(dataset_key, variant):
    """Load summary.json from a given variant dir, or None if absent."""
    p = output_dir(dataset_key, variant) / "summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def _load_learning_curves(dataset_key, variant):
    """Load learning_curves.json from a given variant dir, or None."""
    p = output_dir(dataset_key, variant) / "learning_curves.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def _sig_marker(p):
    if p is None:
        return ""
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return ""


def _bar_panel(ax, datasets_data, ylabel, title, layout, pct=False,
               conditions=None):
    """Render H1/H2/H3 bar panel. layout in {'side_by_side', 'overlaid'}.

    datasets_data: list of (dataset_label, vals_per_cond, p_per_cond) tuples,
    one per dataset to render.

    pct=True scales values by 100 and formats the y-axis as percentages.
    conditions: which condition groups (and their order) to draw along the
    x-axis; defaults to all CONDITIONS. Pass a subset (e.g. INFERENCE_CONDITIONS)
    to drop a group from a single panel.
    """
    if conditions is None:
        conditions = CONDITIONS
    scale = 100.0 if pct else 1.0
    n_ds = len(datasets_data)
    width = 0.85 / max(n_ds, 1) if layout == "side_by_side" else 0.6
    # Keep per-group spacing (1.0) and bar width identical across panels by
    # spanning the full condition set in every panel and CENTERING this panel's
    # groups within it. A panel with fewer conditions (H2) shows its bars
    # centered, leaving a symmetric empty slot rather than stretching.
    n_full = len(CONDITIONS)
    n_sub = len(conditions)
    x_base = (n_full - 1) / 2.0 + (np.arange(n_sub) - (n_sub - 1) / 2.0)

    all_means_for_ylim, all_cis_for_ylim = [], []

    for di, (label, vals_per_cond, p_per_cond) in enumerate(datasets_data):
        means, cis, ns, sigs = [], [], [], []
        for cond in conditions:
            vs = vals_per_cond.get(cond) or []
            mean, ci = t_ci(vs)
            means.append(mean * scale); cis.append(ci * scale); ns.append(len(vs))
            sigs.append(_sig_marker(p_per_cond.get(cond)))
        all_means_for_ylim.extend(means); all_cis_for_ylim.extend(cis)

        style = DOMAIN_STYLE.get(di, DOMAIN_STYLE[0])
        if layout == "side_by_side":
            x = x_base + (di - (n_ds - 1) / 2) * width
            colors = [COND_COLORS[c] for c in conditions]
            ax.bar(x, means, width=width * 0.95, yerr=cis, capsize=4,
                   color=colors, alpha=style["alpha"],
                   hatch=style["hatch"],
                   edgecolor=style["edgecolor"], linewidth=1.1,
                   error_kw={"linewidth": 1.2, "ecolor": "#1a1a1a"},
                   label=label)
        else:  # overlaid
            x = x_base
            face = [COND_COLORS["inference_affirm"], COND_COLORS["inference_categories"]][di % 2]
            ax.bar(x, means, width=width, yerr=cis, capsize=5,
                   color=face, alpha=0.55,
                   hatch=style["hatch"],
                   edgecolor=style["edgecolor"], linewidth=1.0,
                   error_kw={"linewidth": 1.2, "ecolor": "#1a1a1a"},
                   label=label)

        # significance markers
        ymax = max(all_means_for_ylim + [0.01])
        for xi, mean, ci, sig in zip(x, means, cis, sigs):
            if not sig:
                continue
            if mean >= 0:
                y = mean + ci + 0.02 * ymax
                va = "bottom"
            else:
                y = mean - ci - 0.02 * ymax
                va = "top"
            ax.text(xi, y, sig, ha="center", va=va, fontsize=FS_SIG,
                    fontweight="bold", color="#1a1a1a")

    ax.axhline(0, color="black", linewidth=0.9, linestyle="-", alpha=0.6)
    ax.set_xticks(x_base)
    ax.set_xticklabels([COND_LABELS[c] for c in conditions],
                       fontsize=FS_TICK - 5, rotation=30, ha="right",
                       rotation_mode="anchor")
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.set_ylabel(ylabel, fontsize=FS_AXLABEL)
    ax.set_title(title, fontsize=FS_TITLE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if pct:
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda v, _: f"{v:.1f}%"))
    if all_means_for_ylim:
        lows  = [m - c for m, c in zip(all_means_for_ylim, all_cis_for_ylim)] + [0]
        highs = [m + c for m, c in zip(all_means_for_ylim, all_cis_for_ylim)] + [0]
        lo, hi = min(lows), max(highs)
        span = (hi - lo) if hi > lo else 0.1
        ax.set_ylim(lo - span * 0.06, hi + span * 0.32)
    # Span the full condition set in every panel so bars render at the same width
    # regardless of how many conditions the panel draws; modest edge padding.
    ax.set_xlim(-0.55, (len(CONDITIONS) - 1) + 0.55)
    # Legend is drawn once for the whole figure (see _joint_dv_figure), not per panel.


def _joint_dv_figure(variant, layout, out_path):
    """Joint figure with H1/H2/H3 panels covering both paper datasets."""
    datasets = paper_datasets()
    summaries = {ds: _load_summary(ds, variant) for ds in datasets}
    if any(s is None for s in summaries.values()):
        missing = [ds for ds, s in summaries.items() if s is None]
        print(f"[WARN] joint DV ({variant}, {layout}): missing summaries for {missing}; skipping.")
        return False

    fig, axes = plt.subplots(1, 3, figsize=(20, 8.0))

    # H1
    h1_ds_data = []
    for ds in datasets:
        s = summaries[ds]
        h1 = s.get("h1", {})
        vals = {c: [r["diff"] for r in (h1.get(c, {}).get("rows") or [])] for c in CONDITIONS}
        ps = {c: h1.get(c, {}).get("p_one_sided") for c in CONDITIONS}
        h1_ds_data.append((DATASETS[ds]["label"], vals, ps))
    _bar_panel(axes[0], h1_ds_data,
               "LOO Accuracy Δ",
               "H1: predictive accuracy lift", layout, pct=True)

    # H2
    h2_ds_data = []
    for ds in datasets:
        s = summaries[ds]
        h2 = s.get("h2", {})
        vals = {c: [r["signed"] for r in (h2.get(c, {}).get("rows") or [])] for c in CONDITIONS}
        ps = {c: h2.get(c, {}).get("p_one_sided") for c in CONDITIONS}
        h2_ds_data.append((DATASETS[ds]["label"], vals, ps))
    # H2 drops choice_only (no summary-preference contrast for the baseline-only
    # condition); only the inference conditions appear in this panel.
    _bar_panel(axes[1], h2_ds_data,
               "Likert Δ",
               "H2: summary preference", layout,
               conditions=INFERENCE_CONDITIONS)

    # H3
    h3_ds_data = []
    for ds in datasets:
        s = summaries[ds]
        h3 = s.get("h3", {})
        vals = {c: [r["diff"] for r in (h3.get(c, {}).get("rows") or [])] for c in CONDITIONS}
        ps = {c: h3.get(c, {}).get("p_one_sided") for c in CONDITIONS}
        h3_ds_data.append((DATASETS[ds]["label"], vals, ps))
    _bar_panel(axes[2], h3_ds_data,
               "Likert Δ",
               "H3: prediction endorsement", layout)

    # Align the y=0 baseline to the same height across panels. The y-scales
    # differ (pp / Likert / rating), so we equalize the *fraction* of each
    # axis at which zero sits: match the highest baseline (the panel with the
    # most negative headroom, here H1) and extend the others' lower limits
    # down to it — only extending, never cropping data.
    def _zero_frac(lo, hi):
        return (0.0 - lo) / (hi - lo)
    target = max(_zero_frac(*ax.get_ylim()) for ax in axes)
    for ax in axes:
        lo, hi = ax.get_ylim()
        if _zero_frac(lo, hi) < target - 1e-9:
            ax.set_ylim(target * hi / (target - 1.0), hi)

    # Single shared legend (domains) as one row below the three panels.
    # Build transparent proxy swatches so each key reads as the per-domain
    # *hatch* (movies = "////") rather than a filled grey box — the auto-handle
    # from get_legend_handles_labels() inherits the first bar's grey
    # choice_only fill, which is what we want to drop here.
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="none", edgecolor="#1a1a1a",
              hatch=DOMAIN_STYLE.get(di, DOMAIN_STYLE[0])["hatch"],
              linewidth=1.1, label=DATASETS[ds]["label"])
        for di, ds in enumerate(datasets)
    ]
    labels = [h.get_label() for h in handles]
    fig.legend(handles, labels, loc="lower center", ncol=max(1, len(labels)),
               fontsize=FS_LEGEND, framealpha=0.92, bbox_to_anchor=(0.5, -0.04))

    # Two lines so the suptitle doesn't overhang the panel row horizontally —
    # a single line is wider than the panels, which (with bbox_inches="tight")
    # would crop the saved image wider than the panels and shrink them on the
    # page. Wrapping keeps every panel filling the full image width.
    fig.suptitle(
        f"DV results across domains ({variant}, layout={layout})\n"
        f"* p<.05   ** p<.01   *** p<.001   one-sided, unadjusted",
        fontsize=FS_SUPTITLE - 4, y=0.995)
    plt.tight_layout(rect=[0, 0.03, 1, 1.0], w_pad=0.15)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    return True


def _joint_h1_absolute_figure(variant, out_path):
    """Per-domain absolute LOO accuracy: baseline vs augmented per condition.

    One panel per domain, three condition groups along the x-axis, two bars
    per group (baseline | augmented). Y-axis shows absolute LOO accuracy in
    percent. Significance markers above the augmented bar reflect the H1
    one-sided test (paired) of augmented > baseline.
    """
    datasets = paper_datasets()
    summaries = {ds: _load_summary(ds, variant) for ds in datasets}
    if any(s is None for s in summaries.values()):
        missing = [ds for ds, s in summaries.items() if s is None]
        print(f"[WARN] joint H1 absolute ({variant}): missing summaries for {missing}; skipping.")
        return False

    n_ds = len(datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(8.5 * n_ds, 7.5), sharey=True)
    if n_ds == 1:
        axes = [axes]

    # Collect everything first to compute a shared y-axis.
    all_ys = []

    for di, ds in enumerate(datasets):
        ax = axes[di]
        h1 = summaries[ds].get("h1", {})
        x_base = np.arange(len(CONDITIONS))
        bar_w = 0.36

        for ci, cond in enumerate(CONDITIONS):
            rows = h1.get(cond, {}).get("rows") or []
            if not rows:
                continue
            base_vals = np.array([r["base_acc"] for r in rows]) * 100.0
            aug_vals  = np.array([r["aug_acc"]  for r in rows]) * 100.0
            base_mean, base_ci = t_ci(base_vals)
            aug_mean,  aug_ci  = t_ci(aug_vals)
            all_ys.extend([base_mean - base_ci, base_mean + base_ci,
                           aug_mean - aug_ci,  aug_mean + aug_ci])

            color = COND_COLORS[cond]
            x_left = ci - bar_w / 2
            x_right = ci + bar_w / 2

            # Baseline bar: light fill of condition color.
            ax.bar(x_left, base_mean, width=bar_w * 0.95, yerr=base_ci,
                   capsize=4, color=color, alpha=0.35,
                   edgecolor=color, linewidth=1.1,
                   error_kw={"linewidth": 1.2, "ecolor": "#1a1a1a"},
                   label="Baseline" if ci == 0 else None)
            # Augmented bar: solid condition color.
            ax.bar(x_right, aug_mean, width=bar_w * 0.95, yerr=aug_ci,
                   capsize=4, color=color, alpha=1.0,
                   edgecolor="white", linewidth=1.1,
                   error_kw={"linewidth": 1.2, "ecolor": "#1a1a1a"},
                   label="Augmented" if ci == 0 else None)

            # Significance marker above the augmented bar.
            sig = _sig_marker(h1.get(cond, {}).get("p_one_sided"))
            if sig:
                y = aug_mean + aug_ci + 1.0
                ax.text(x_right, y, sig, ha="center", va="bottom",
                        fontsize=FS_SIG, fontweight="bold", color="#1a1a1a")

        # Chance line.
        ax.axhline(50.0, color="black", linewidth=0.8, linestyle="--",
                   alpha=0.45, zorder=0)

        ax.set_xticks(x_base)
        ax.set_xticklabels([COND_LABELS[c] for c in CONDITIONS],
                           fontsize=FS_TICK, rotation=15, ha="right",
                           rotation_mode="anchor")
        ax.tick_params(axis="y", labelsize=FS_TICK)
        ax.set_title(DATASETS[ds]["label"], fontsize=FS_DOMAIN)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
        if di == 0:
            ax.set_ylabel("LOO accuracy", fontsize=FS_AXLABEL)
            ax.legend(loc="upper left", fontsize=FS_LEGEND, framealpha=0.92)

    if all_ys:
        lo = min(all_ys + [50.0]) - 2.0
        hi = max(all_ys) + 5.0
        for ax in axes:
            ax.set_ylim(lo, hi)

    fig.suptitle(
        f"Absolute LOO accuracy by condition and domain ({variant})  "
        f"   * p<.05  ** p<.01  *** p<.001  H1 one-sided, unadjusted",
        fontsize=FS_SUPTITLE, y=1.0)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    return True


def _joint_learning_curves_figure(variant, out_path):
    """Side-by-side learning curves for both paper datasets, three conditions
    each.

    learning_curves.py writes learning_curves_deployed.png and
    learning_curves_optimal.png (and the JSON we read here)."""
    datasets = paper_datasets()
    lcs = {ds: _load_learning_curves(ds, variant) for ds in datasets}
    if any(v is None for v in lcs.values()):
        missing = [ds for ds, v in lcs.items() if v is None]
        print(f"[WARN] joint learning curves ({variant}): missing for {missing}; skipping.")
        return False

    # learning_curves.json structure (per its writer):
    #   summary[config_name][cond][model] = {n_participants, train_sizes, mean, ci_half}
    # The 'config' here in learning_curves' world corresponds to the
    # learning_curves.py CONFIGS dict ('deployed' or 'optimal'); we always
    # read the 'deployed' key from that JSON since that's what learning_curves
    # writes when invoked with default args (regardless of whether THIS
    # pipeline variant is named 'deployed' or 'optimal_single').
    # For per-pipeline-variant differentiation, we rely on the directory.
    n_ds = len(datasets)
    fig, axes = plt.subplots(n_ds, 3, figsize=(22, 6.0 * n_ds), sharey=True,
                             squeeze=False)

    for di, ds in enumerate(datasets):
        lc = lcs[ds]
        # Try 'deployed' first, then 'optimal'; learning_curves writes both
        # when called with --config both, otherwise only the requested one.
        lc_summary = lc.get("summary", {})
        lc_config_name = "deployed" if "deployed" in lc_summary else (
            "optimal" if "optimal" in lc_summary else None)
        if lc_config_name is None:
            print(f"[WARN] learning_curves.json for {ds} has no recognized config keys; "
                  f"got {list(lc_summary.keys())}")
            continue
        per_cond = lc_summary[lc_config_name]
        # Colours from the shared palette (MODEL_COLORS) — gray / blue / green for
        # random / domain-projection / semantic+feedback.
        model_styles = [
            ("random_projection", MODEL_COLORS["random_projection"], "Random projection"),
            ("projection_only",   MODEL_COLORS["projection_only"],   "Domain projection"),
            ("projection_alpha",  MODEL_COLORS["projection_alpha"],  "Domain projection + feedback"),
        ]
        for ci, cond in enumerate(CONDITIONS):
            ax = axes[di][ci]
            cond_data = per_cond.get(cond, {})
            for model, color, label in model_styles:
                m = cond_data.get(model)
                if not m:
                    continue
                xs = m["train_sizes"]
                mean = np.array(m["mean"]) * 100.0
                ci_half = np.array(m["ci_half"]) * 100.0
                ax.plot(xs, mean, marker="o", linewidth=3.6, color=color,
                        markersize=10, markeredgecolor="white",
                        markeredgewidth=1.4, label=label, zorder=3)
                ax.fill_between(xs, mean - ci_half, mean + ci_half,
                                alpha=0.18, color=color, linewidth=0,
                                zorder=2)
            ax.axhline(50.0, color="black", linewidth=1.3, linestyle="--",
                       alpha=0.45, zorder=1)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.yaxis.set_major_formatter(
                plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
            ax.tick_params(labelsize=FS_TICK)
            if di == 0:
                ax.set_title(COND_LABELS[cond], fontsize=FS_TITLE)
            if di == n_ds - 1:
                ax.set_xlabel("Training trials", fontsize=FS_AXLABEL)
            if ci == 0:
                ax.set_ylabel(f"{DATASETS[ds]['label']}\nLOO accuracy",
                              fontsize=FS_AXLABEL)
            # Legend drawn once for the whole figure (below), not per panel.

    # Single shared legend (models) as one row below the grid; dedupe across
    # panels since choice_only shows 2 series and the inference conds show 3.
    seen, handles, labels = set(), [], []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen:
                seen.add(l); handles.append(h); labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=max(1, len(labels)),
               fontsize=FS_LEGEND, framealpha=0.92, bbox_to_anchor=(0.5, -0.02))

    # rect top=1.0: tight_layout already reserves for the suptitle, so an extra
    # top inset here would double-reserve and open a large gap below the title.
    fig.suptitle(f"Learning curves ({variant})", fontsize=FS_SUPTITLE - 4, y=0.995)
    plt.tight_layout(rect=[0, 0.04, 1, 1.0])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    return True


def _joint_dv_table(variant, out_path):
    """LaTeX table summarizing H1/H2/H3 across both paper datasets."""
    datasets = paper_datasets()
    summaries = {ds: _load_summary(ds, variant) for ds in datasets}
    if any(s is None for s in summaries.values()):
        return False

    L = []
    L.append(r"% Joint DV results table — variant=" + variant)
    L.append(r"\begin{table}[t]")
    L.append(r"  \centering")
    L.append(r"  \small")
    L.append(r"  \caption{Pre-registered behavioral results across domains "
             r"(variant: " + variant.replace("_", r"\_") + r"). "
             r"H1: LOO accuracy lift (augmented $-$ baseline); H2: signed "
             r"Likert summary preference; H3: paired prediction-rating "
             r"difference. All $p$-values are one-sided; $p_{\text{holm}}$ "
             r"adjusted within each hypothesis family.}")
    L.append(r"  \label{tab:dv_results_" + variant + r"}")
    L.append(r"  \begin{tabular}{@{}llrrrr@{}}")
    L.append(r"    \toprule")
    L.append(r"    Domain & Condition & $N$ & H1 ($\Delta$acc, $p_{\text{holm}}$) "
             r"& H2 (mean, $p_{\text{holm}}$) & H3 (mean $\Delta$, $p_{\text{holm}}$) \\")
    L.append(r"    \midrule")
    for di, ds in enumerate(datasets):
        s = summaries[ds]
        h1 = s.get("h1", {}); h2 = s.get("h2", {}); h3 = s.get("h3", {})
        for ci, cond in enumerate(CONDITIONS):
            r1 = h1.get(cond, {}); r2 = h2.get(cond, {}); r3 = h3.get(cond, {})
            domain_cell = DATASETS[ds]["label"] if ci == 0 else ""
            n = r1.get("n", r2.get("n", 0))
            h1_str = (f"${r1.get('mean_diff', 0):+.3f}$, "
                      f"${r1.get('p_holm', float('nan')):.3f}$"
                      if r1.get('p_holm') is not None else "—")
            mc = " (mc)" if r2.get("is_manipulation_check") else ""
            h2_str = (f"${r2.get('mean', 0):+.2f}$, "
                      f"${r2.get('p_holm', r2.get('p_one_sided', float('nan'))):.3f}${mc}"
                      if r2.get('p_one_sided') is not None else "—")
            h3_str = (f"${r3.get('mean', 0):+.2f}$, "
                      f"${r3.get('p_holm', float('nan')):.3f}$"
                      if r3.get('p_holm') is not None else "—")
            L.append(f"    {domain_cell} & {COND_LABELS[cond]} & {n} & "
                     f"{h1_str} & {h2_str} & {h3_str} \\\\")
        if di < len(datasets) - 1:
            L.append(r"    \midrule")
    L.append(r"    \bottomrule")
    L.append(r"  \end{tabular}")
    L.append(r"\end{table}")
    out_path.write_text("\n".join(L) + "\n")
    return True


def cmd_paper():
    paper_dir = paper_output_dir()
    paper_dir.mkdir(parents=True, exist_ok=True)
    domain_subdir = paper_dir / "domains"
    domain_subdir.mkdir(parents=True, exist_ok=True)

    # 1. Joint DV bar figures: 2 variants x 2 layouts = 4 figures
    #    (relative: H1/H2/H3 panels, augmented − baseline)
    for variant in ("deployed", "optimal_single", "nested_cv"):
        for layout in ("side_by_side", "overlaid"):
            out = paper_dir / f"dv_bars_{variant}_{layout}.png"
            ok = _joint_dv_figure(variant, layout, out)
            if ok:
                print(f">>> Wrote: {out}")

    # 1b. Absolute H1 figure: per-domain panels, baseline vs augmented LOO acc.
    for variant in ("deployed", "optimal_single", "nested_cv"):
        out = paper_dir / f"dv_h1_absolute_{variant}.png"
        ok = _joint_h1_absolute_figure(variant, out)
        if ok:
            print(f">>> Wrote: {out}")

    # 2. Joint learning curves: 2 variants x 1 layout
    for variant in ("deployed", "optimal_single"):
        out = paper_dir / f"learning_curves_{variant}.png"
        ok = _joint_learning_curves_figure(variant, out)
        if ok:
            print(f">>> Wrote: {out}")

    # 3. DV results tables (LaTeX)
    for variant in ("deployed", "optimal_single", "nested_cv"):
        out = paper_dir / f"dv_results_{variant}.tex"
        ok = _joint_dv_table(variant, out)
        if ok:
            print(f">>> Wrote: {out}")

    # 4. Copy per-domain figures into domains/ (for the appendix)
    for ds in paper_datasets():
        for variant in ("deployed", "optimal_single", "optimal_per", "nested_cv"):
            src_dir = output_dir(ds, variant)
            for fname in ("main_figure.png", "learning_curves_deployed.png",
                          "learning_curves_optimal.png", "summary.md"):
                src = src_dir / fname
                if src.exists():
                    dst = domain_subdir / f"{ds}_{variant}__{fname}"
                    shutil.copy2(src, dst)
        # Per-domain calibration heatmap
        cal_src = output_dir(ds, "calibration") / "calibration_sweep.png"
        if cal_src.exists():
            shutil.copy2(cal_src, domain_subdir / f"{ds}_calibration_sweep.png")

    # 5. Copy decomposition tables (Table 1 + per-dimension tables)
    for fname in ("decomposition_table.tex", "perdim_tables.tex"):
        dec_src = decomposition_output_dir() / fname
        if dec_src.exists():
            shutil.copy2(dec_src, paper_dir / fname)
            print(f">>> Wrote: {paper_dir / fname}")

    print(f"\nPaper artefacts in: {paper_dir}")
    print(f"Per-domain copies in: {domain_subdir}")


# ============================================================================
# Subcommand: all
# ============================================================================
def cmd_all():
    datasets = paper_datasets()
    print(f"\n=== PIPELINE: all ===")
    print(f"Datasets included in paper: {datasets}")

    for ds in datasets:
        print(f"\n--- {ds}: calibrate ---")
        cmd_calibrate(ds)
    for ds in datasets:
        print(f"\n--- {ds}: analyze ---")
        cmd_analyze(ds)
    for ds in datasets:
        print(f"\n--- {ds}: nested_cv ---")
        cmd_nested_cv(ds)
    print(f"\n--- decomposition ---")
    cmd_decomposition()
    print(f"\n--- paper ---")
    cmd_paper()
    print(f"\n=== DONE ===")
    print(f"Outputs: {OUTPUTS_DIR}")


# ============================================================================
# CLI
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate", help="Find optimal hyperparameters for a dataset")
    p_cal.add_argument("dataset", choices=list(DATASETS.keys()))

    p_ana = sub.add_parser("analyze", help="Run analyze.py + learning_curves.py for a dataset")
    p_ana.add_argument("dataset", choices=list(DATASETS.keys()))

    p_nest = sub.add_parser("nested_cv",
        help="Nested participant-level CV: hyperparameter selection on outer-train, "
             "pooled held-out Δacc on outer-test.")
    p_nest.add_argument("dataset", choices=list(DATASETS.keys()))

    sub.add_parser("decomposition", help="Compute per-domain decomposition stats")

    sub.add_parser("paper", help="Assemble joint paper figures + tables")

    sub.add_parser("all", help="calibrate + analyze + decomposition + paper")

    args = parser.parse_args()

    if args.cmd == "calibrate":
        cmd_calibrate(args.dataset)
    elif args.cmd == "analyze":
        cmd_analyze(args.dataset)
    elif args.cmd == "nested_cv":
        cmd_nested_cv(args.dataset)
    elif args.cmd == "decomposition":
        cmd_decomposition()
    elif args.cmd == "paper":
        cmd_paper()
    elif args.cmd == "all":
        cmd_all()


if __name__ == "__main__":
    main()
