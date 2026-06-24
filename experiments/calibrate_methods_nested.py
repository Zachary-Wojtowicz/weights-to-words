"""
Nested participant-level cross-validation for hyperparameter selection.

Why this exists
---------------
`calibrate_methods.py` does an in-sample grid search: each cell's score is mean
LOO Δacc on the whole sample, and the argmax is reported. Plugging that argmax
back into `analyze.py` and reporting its Δacc would double-dip — the same data
that picked the cell would also score it. The optima.json numbers are biased
upward by the selection step (and the bias scales with grid size).

This script does **nested CV at the participant level**:

  Outer loop (K folds, default K=5):
    On the outer-train participants only, run the same (α, λ, scheme) grid and
    pick the best cell (argmax or 1-SE).
    On the outer-test participants, evaluate per-participant LOO Δacc at that
    cell. Record one held-out Δacc per participant.

  After all outer folds: every participant has contributed exactly one held-out
  Δacc, scored at a hyperparameter cell chosen without seeing them. Pool those
  values, compute mean / 95% CI / paired one-sided t / d_z — that's an unbiased
  estimate of "what the method delivers when its hyperparameters are tuned on
  a comparable cohort."

Scope
-----
- All three conditions are tuned by nested CV so the body H1 row is
  uniformly held-out:
    * `inference_affirm`, `inference_categories`: inner sweep over
      (scheme, α, λ).
    * `choice_only`: augmented (projection_only) vs baseline
      (random_projection) at the same λ; inner sweep over λ only (scheme
      and α are irrelevant here — there is no prior).
- H2 and H3 panels of the main figure are participant judgments of summaries
  that were generated at the deployed α, so they cannot be honestly re-fit
  under tuned hyperparameters. Only H1 is nested-CV-replaced; H2/H3 are
  spliced from the deployed analysis by `pipeline.py cmd_nested_cv`.

Outputs (to --out-dir)
----------------------
    nested_cv_per_participant.csv
    nested_cv_summary.json
    nested_cv_summary.md

Usage
-----
    python experiments/calibrate_methods_nested.py
    python experiments/calibrate_methods_nested.py --data path/to/data.csv
    python experiments/calibrate_methods_nested.py --k 10 --selection 1se
    python experiments/calibrate_methods_nested.py --lambda-sweep
"""

import argparse
import json
import sys
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from analyze import (  # noqa: E402
    load_qualtrics_csv, parse_participants, load_domain_assets,
    build_design_matrices, build_beta_prior,
    loo_accuracy, is_complete, t_ci, cohens_dz,
    LAMBDA_PARTIAL, N_CATS,
    DATA_PATH, INFERENCE_CONDITIONS,
)
from calibrate_methods import (  # noqa: E402
    ALPHA_GRID, LAMBDA_GRID_DEFAULT, LAMBDA_GRID_SWEEP, SCHEMES,
    SCHEME_LABELS, midpoints_for_scheme, loo_at_setting,
)


# Display labels for all three conditions (calibrate_methods.COND_LABELS only
# has the inference conditions; add choice_only here to support whole-figure
# reporting).
COND_LABELS = {
    "choice_only":          "Choice only",
    "inference_affirm":     "Affirm/remove",
    "inference_categories": "Category select",
}

ALL_NESTED_CONDS = ["choice_only", "inference_affirm", "inference_categories"]

# Sentinel scheme/alpha used for choice_only inner cells. choice_only's
# contrast has no prior (projection_only vs random_projection at a shared λ),
# so the only free knob is λ; we still serialize as (scheme, α, λ) tuples for
# uniformity with the inference-condition cells.
CHOICE_ONLY_SCHEME = "none"
CHOICE_ONLY_ALPHA = 0.0


# ============================================================================
# Cell selection rules
# ============================================================================
SCHEME_PREFERENCE = {s: i for i, s in enumerate(SCHEMES)}


def _select_argmax(cells):
    """cells: list of (key, mean_diff, sem). Returns the key of the best cell."""
    return max(cells, key=lambda c: c[1])[0]


def _select_1se(cells):
    """1-SE rule: among cells whose mean is within 1 SEM of the argmax mean,
    pick the simplest one. Simpler := smaller α, then preferred scheme by
    SCHEMES order, then smaller λ. Prevents fold-to-fold instability in thin
    parts of the grid."""
    best_key = _select_argmax(cells)
    best_mean = next(m for k, m, _ in cells if k == best_key)
    best_sem  = next(s for k, _, s in cells if k == best_key)
    threshold = best_mean - best_sem
    eligible = [c for c in cells if c[1] >= threshold]

    def simplicity(c):
        scheme, alpha, lam = c[0]
        return (alpha, SCHEME_PREFERENCE.get(scheme, 99), lam)
    eligible.sort(key=simplicity)
    return eligible[0][0]


SELECTORS = {"argmax": _select_argmax, "1se": _select_1se}


# ============================================================================
# Deterministic K-fold partition of participants
# ============================================================================
def kfold_indices(n, k, seed):
    """Return list of (train_idx, test_idx) for each of k folds. Shuffles by
    a seeded permutation so the partition is reproducible without sklearn
    (avoiding any version-dependent shuffling)."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)
    out = []
    all_idx = np.arange(n)
    for i in range(k):
        test = folds[i]
        train = np.array([x for x in all_idx if x not in set(test.tolist())])
        out.append((train, test))
    return out


# ============================================================================
# Inner search on outer-train + outer evaluation — inference conditions
# ============================================================================
def evaluate_grid_on_pids(participants, domain_assets, midpoints_by_scheme,
                          schemes, alpha_grid, lambda_grid):
    """For each (scheme, α, λ), compute mean Δacc and SEM across the given
    inference-condition participants. Returns list of ((scheme, α, λ), mean,
    sem)."""
    cells = []
    for scheme in schemes:
        for alpha in alpha_grid:
            for lam in lambda_grid:
                diffs = []
                for p in participants:
                    d = p.get("domain")
                    if d not in domain_assets:
                        continue
                    base, aug = loo_at_setting(
                        p, domain_assets[d],
                        midpoints_by_scheme[scheme][d],
                        alpha, lam)
                    if base is None:
                        continue
                    diffs.append(aug - base)
                if not diffs:
                    continue
                diffs = np.array(diffs, dtype=float)
                n = len(diffs)
                mean = float(diffs.mean())
                sem = (float(diffs.std(ddof=1) / np.sqrt(n))
                       if n > 1 else 0.0)
                cells.append(((scheme, alpha, lam), mean, sem))
    return cells


def score_pids_at_cell(participants, domain_assets, midpoints_by_scheme,
                       scheme, alpha, lam):
    """Return list of per-participant Δacc rows under the given cell
    (inference-condition contrast: projection_alpha − projection_only)."""
    rows = []
    for p in participants:
        d = p.get("domain")
        if d not in domain_assets:
            continue
        base, aug = loo_at_setting(
            p, domain_assets[d],
            midpoints_by_scheme[scheme][d],
            alpha, lam)
        if base is None:
            continue
        rows.append({
            "pid": p.get("participant_id"),
            "domain": d,
            "loo_base": base,
            "loo_aug": aug,
            "diff": aug - base,
        })
    return rows


# ============================================================================
# Inner search on outer-train + outer evaluation — choice_only
# ============================================================================
def _loo_choice_only(participant, domain_assets, lam):
    """Per-participant LOO Δacc for the choice_only contrast at a given λ:
    augmented = projection_only on the LLM-discovered basis;
    baseline   = random_projection of the same rank.
    Returns (loo_base, loo_aug) or (None, None) if the participant lacks
    required projections."""
    d = participant.get("domain")
    if d not in domain_assets:
        return None, None
    tp = domain_assets[d]["trial_projections"]
    out = build_design_matrices(participant, tp)
    if out is None:
        return None, None
    U, U_rand, y = out
    loo_aug = loo_accuracy(U,      y, lam=lam, beta_prior_fn=None, mu_prior=0.0)
    loo_base = loo_accuracy(U_rand, y, lam=lam, beta_prior_fn=None, mu_prior=0.0)
    return loo_base, loo_aug


def evaluate_lambda_grid_choice_only(participants, domain_assets, lambda_grid):
    """For each λ, compute mean choice_only Δacc and SEM across participants.
    Returns list of ((CHOICE_ONLY_SCHEME, CHOICE_ONLY_ALPHA, λ), mean, sem) so
    callers can use the same cell-tuple machinery as the inference conditions."""
    cells = []
    for lam in lambda_grid:
        diffs = []
        for p in participants:
            base, aug = _loo_choice_only(p, domain_assets, lam)
            if base is None:
                continue
            diffs.append(aug - base)
        if not diffs:
            continue
        diffs = np.array(diffs, dtype=float)
        n = len(diffs)
        mean = float(diffs.mean())
        sem = (float(diffs.std(ddof=1) / np.sqrt(n))
               if n > 1 else 0.0)
        cells.append(((CHOICE_ONLY_SCHEME, CHOICE_ONLY_ALPHA, lam), mean, sem))
    return cells


def score_pids_at_lam_choice_only(participants, domain_assets, lam):
    """Outer-test scoring for choice_only at the chosen λ."""
    rows = []
    for p in participants:
        base, aug = _loo_choice_only(p, domain_assets, lam)
        if base is None:
            continue
        rows.append({
            "pid": p.get("participant_id"),
            "domain": p.get("domain"),
            "loo_base": base,
            "loo_aug": aug,
            "diff": aug - base,
        })
    return rows


# ============================================================================
# Reporting
# ============================================================================
def summarize_pooled(rows):
    """Pooled per-participant stats (paired one-sided t-test against 0)."""
    diffs = np.array([r["diff"] for r in rows], dtype=float)
    n = len(diffs)
    if n < 2 or diffs.std(ddof=1) == 0:
        return {
            "n": n,
            "mean_diff": float(diffs.mean()) if n else None,
            "ci_half": 0.0, "sd_diff": None,
            "t": None, "p_one_sided": None, "d_z": None,
        }
    mean, ci = t_ci(diffs)
    t, p_two = stats.ttest_1samp(diffs, popmean=0.0)
    p_one = float(p_two / 2 if t > 0 else 1 - p_two / 2)
    return {
        "n": n,
        "mean_diff": mean,
        "ci_half": ci,
        "sd_diff": float(diffs.std(ddof=1)),
        "t": float(t),
        "p_one_sided": p_one,
        "d_z": float(cohens_dz(diffs)),
    }


def write_markdown(out_path, data_path, args, schemes, alpha_grid, lambdas,
                   chosen_by_cond, pooled_rows_by_cond, pooled_stats_by_cond):
    L = []
    L.append("# Nested-CV hyperparameter selection")
    L.append("")
    L.append(f"_Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} "
             f"by `calibrate_methods_nested.py` from `{Path(data_path).name}`._")
    L.append("")
    L.append("## What this is")
    L.append("")
    L.append(f"Nested participant-level cross-validation (K = {args.k} outer "
             f"folds, seed = {args.seed}, selection rule = `{args.selection}`).")
    L.append("")
    L.append("For each outer fold, the inner grid search picks "
             "`(scheme, α, λ)` on the outer-train participants only, and the "
             "outer-test participants' per-participant LOO Δacc is recorded at "
             "the chosen cell. Pooled stats below are over all participants — "
             "each contributes exactly one held-out Δacc, scored at a "
             "hyperparameter cell chosen without ever seeing their data.")
    L.append("")
    L.append(f"**α grid:** `{alpha_grid}`")
    L.append(f"**λ grid:** `{list(lambdas)}`")
    L.append(f"**schemes:** `{schemes}`")
    L.append("")
    L.append("## Pooled per-condition held-out Δacc")
    L.append("")
    L.append("| Condition | N | Δacc | 95% CI | t | p (one-sided) | d_z |")
    L.append("|---|---|---|---|---|---|---|")
    for cond in ALL_NESTED_CONDS:
        s = pooled_stats_by_cond.get(cond) or {}
        n = s.get("n", 0)
        m = s.get("mean_diff")
        ci = s.get("ci_half")
        t = s.get("t")
        p = s.get("p_one_sided")
        dz = s.get("d_z")
        if m is None or ci is None or ci == 0:
            ci_str = "—"
        else:
            ci_str = f"[{m - ci:+.4f}, {m + ci:+.4f}]"
        L.append(f"| {COND_LABELS[cond]} | {n} | "
                 f"{('—' if m is None else f'{m:+.4f}')} | "
                 f"{ci_str} | "
                 f"{('—' if t is None else f'{t:+.2f}')} | "
                 f"{('—' if p is None else f'{p:.4f}')} | "
                 f"{('—' if dz is None else f'{dz:+.2f}')} |")
    L.append("")
    L.append("## Hyperparameters chosen per outer fold")
    L.append("")
    for cond in ALL_NESTED_CONDS:
        L.append(f"### {COND_LABELS[cond]}")
        L.append("")
        L.append("| Fold | scheme | α | λ | inner-train Δacc | inner SE | n_train | n_test |")
        L.append("|---|---|---|---|---|---|---|---|")
        for c in chosen_by_cond.get(cond, []):
            im = c.get("inner_mean")
            ise = c.get("inner_sem")
            ntr = c.get("n_train")
            nte = c.get("n_test")
            im_s  = f"{im:+.4f}" if im is not None else "—"
            ise_s = f"{ise:.4f}" if ise is not None else "—"
            ntr_s = f"{ntr}" if ntr is not None else "—"
            nte_s = f"{nte}" if nte is not None else "—"
            L.append(f"| {c['fold']} | `{c['scheme']}` | {c['alpha']} | "
                     f"{c['lam']} | {im_s} | {ise_s} | {ntr_s} | {nte_s} |")
        L.append("")
        # Modal choice
        triples = [(c["scheme"], c["alpha"], c["lam"])
                   for c in chosen_by_cond.get(cond, [])]
        counts = Counter(triples)
        if counts:
            mode_triple, mode_n = counts.most_common(1)[0]
            L.append(f"_Modal choice: `scheme={mode_triple[0]}`, "
                     f"`α={mode_triple[1]}`, `λ={mode_triple[2]}` "
                     f"({mode_n}/{len(triples)} folds)._")
            L.append("")
    L.append("## Notes")
    L.append("")
    L.append("- Each participant contributes exactly one held-out Δacc, scored "
             "at the cell chosen on the outer-train participants of its fold. "
             "No participant's data influences the cell used to score it.")
    L.append("- The inner cell selection uses the rule "
             f"`{args.selection}`. "
             "`argmax` picks the cell with the largest inner-train mean Δacc. "
             "`1se` picks the simplest cell (smallest α, then preferred scheme "
             "order, then smallest λ) whose inner-train mean is within 1 SEM "
             "of the argmax mean.")
    L.append("- Paired one-sided t-test of pooled Δacc against 0; CIs are "
             "95% t-distribution with df = n − 1.")
    L.append("- For the two inference conditions the inner sweep is over "
             "(scheme, α, λ); `choice_only` has no prior, so its inner sweep "
             "is over λ only and the scheme/α columns above are sentinels.")
    L.append("")
    out_path.write_text("\n".join(L))


# ============================================================================
# Main
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DATA_PATH),
                        help=f"Qualtrics CSV path (default: {DATA_PATH})")
    parser.add_argument("--out-dir", default=str(SCRIPT_DIR / "analysis_outputs"),
                        help="Where to write outputs.")
    parser.add_argument("--k", type=int, default=5,
                        help="Number of outer folds (default: 5).")
    parser.add_argument("--seed", type=int, default=0,
                        help="RNG seed for fold partition (default: 0).")
    parser.add_argument("--selection", choices=list(SELECTORS.keys()),
                        default="argmax",
                        help="Inner cell-selection rule "
                             "(argmax | 1se; default: argmax).")
    parser.add_argument("--no-lambda-sweep", action="store_true",
                        dest="no_lambda_sweep",
                        help="Disable the λ sweep and fix λ at "
                             f"{LAMBDA_GRID_DEFAULT[0]} (the default for in-"
                             "sample calibration). Nested CV defaults to "
                             "sweeping λ over [0.001, 0.01, 0.1, 1.0] so all "
                             "hyperparameters get a real held-out test.")
    parser.add_argument("--schemes", nargs="+", default=SCHEMES,
                        choices=SCHEMES,
                        help="Subset of schemes to evaluate.")
    args = parser.parse_args()

    data_path = Path(args.data).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(exist_ok=True, parents=True)
    schemes_to_run = list(args.schemes)
    lambdas = LAMBDA_GRID_DEFAULT if args.no_lambda_sweep else LAMBDA_GRID_SWEEP
    select_fn = SELECTORS[args.selection]

    print(f"Reading {data_path}")
    df = load_qualtrics_csv(data_path)
    participants = [p for p in parse_participants(df) if is_complete(p)]
    nest_p = [p for p in participants if p["condition"] in ALL_NESTED_CONDS]
    print(f"  {len(participants)} complete participants, "
          f"{len(nest_p)} in nested-CV-tunable conditions")

    cond_counts = defaultdict(int)
    for p in nest_p:
        cond_counts[p["condition"]] += 1
    for c in ALL_NESTED_CONDS:
        print(f"    {c}: N = {cond_counts[c]}")

    print(f"\nNested CV settings:")
    print(f"  K folds        : {args.k}")
    print(f"  seed           : {args.seed}")
    print(f"  selection rule : {args.selection}")
    print(f"  α grid         : {ALPHA_GRID}  (inference conds only)")
    print(f"  λ grid         : {list(lambdas)}")
    print(f"  schemes        : {schemes_to_run}  (inference conds only)")
    print()

    # Domain assets and per-(scheme, domain) midpoints
    domains = sorted({p.get("domain") for p in nest_p if p.get("domain")})
    domain_assets = {}
    midpoints_by_scheme = defaultdict(dict)
    for d in domains:
        a = load_domain_assets(d)
        domain_assets[d] = a
        for scheme in schemes_to_run:
            midpoints_by_scheme[scheme][d] = midpoints_for_scheme(
                scheme, a["dim_ids"], a["trial_projections"])

    chosen_by_cond = {c: [] for c in ALL_NESTED_CONDS}
    pooled_rows_by_cond = {c: [] for c in ALL_NESTED_CONDS}

    for cond in ALL_NESTED_CONDS:
        cond_p = [p for p in nest_p if p["condition"] == cond]
        if len(cond_p) < args.k:
            print(f"[WARN] {cond}: N={len(cond_p)} < K={args.k}; skipping.")
            continue
        # Deterministic ordering before the seeded shuffle.
        cond_p_sorted = sorted(cond_p, key=lambda p: p.get("participant_id", ""))
        folds = kfold_indices(len(cond_p_sorted), args.k, args.seed)

        print(f"\n=== {cond}  (N = {len(cond_p_sorted)}, K = {args.k}) ===")
        for fold_i, (train_idx, test_idx) in enumerate(folds):
            train_pids = [cond_p_sorted[i] for i in train_idx]
            test_pids = [cond_p_sorted[i] for i in test_idx]
            print(f"  fold {fold_i}: train N = {len(train_pids)}, "
                  f"test N = {len(test_pids)}  ... ", end="", flush=True)

            # Inner search on outer-train. choice_only searches λ only;
            # inference conditions search (scheme, α, λ).
            if cond == "choice_only":
                cells = evaluate_lambda_grid_choice_only(
                    train_pids, domain_assets, lambdas)
            else:
                cells = evaluate_grid_on_pids(
                    train_pids, domain_assets, midpoints_by_scheme,
                    schemes_to_run, ALPHA_GRID, lambdas)
            if not cells:
                print("(no inner cells; skipping fold)")
                continue
            chosen_key = select_fn(cells)
            scheme_c, alpha_c, lam_c = chosen_key
            inner_mean = next(m for k, m, _ in cells if k == chosen_key)
            inner_sem  = next(s for k, _, s in cells if k == chosen_key)
            print(f"chose scheme={scheme_c}, α={alpha_c}, λ={lam_c} "
                  f"(inner Δacc={inner_mean:+.4f})")

            chosen_by_cond[cond].append({
                "fold": fold_i,
                "scheme": scheme_c, "alpha": alpha_c, "lam": lam_c,
                "inner_mean": inner_mean, "inner_sem": inner_sem,
                "n_train": len(train_pids), "n_test": len(test_pids),
            })

            # Outer scoring on outer-test.
            if cond == "choice_only":
                test_rows = score_pids_at_lam_choice_only(
                    test_pids, domain_assets, lam_c)
            else:
                test_rows = score_pids_at_cell(
                    test_pids, domain_assets, midpoints_by_scheme,
                    scheme_c, alpha_c, lam_c)
            for r in test_rows:
                r["condition"] = cond
                r["outer_fold"] = fold_i
                r["chosen_scheme"] = scheme_c
                r["chosen_alpha"] = alpha_c
                r["chosen_lambda"] = lam_c
                pooled_rows_by_cond[cond].append(r)

    # Pooled stats
    pooled_stats = {c: summarize_pooled(rows)
                    for c, rows in pooled_rows_by_cond.items()}

    # Summary print
    print()
    print("=" * 80)
    print("NESTED-CV HELD-OUT POOLED Δacc")
    print("=" * 80)
    for cond in ALL_NESTED_CONDS:
        s = pooled_stats.get(cond) or {}
        n = s.get("n", 0)
        m = s.get("mean_diff")
        ci = s.get("ci_half")
        t = s.get("t")
        p = s.get("p_one_sided")
        dz = s.get("d_z")
        if m is None:
            print(f"  {cond:<22s}  N={n}  (no data)")
            continue
        print(f"  {cond:<22s}  N={n}  Δacc={m:+.4f}  "
              f"95% CI [{m - ci:+.4f}, {m + ci:+.4f}]  "
              f"t={t:+.2f}  p={p:.4f}  d_z={dz:+.2f}")
        triples = [(c["scheme"], c["alpha"], c["lam"])
                   for c in chosen_by_cond.get(cond, [])]
        counts = Counter(triples)
        if counts:
            mode_triple, mode_n = counts.most_common(1)[0]
            print(f"    modal cell: scheme={mode_triple[0]}, α={mode_triple[1]}, "
                  f"λ={mode_triple[2]}  ({mode_n}/{len(triples)} folds)")

    # Per-participant CSV
    import csv
    csv_path = out_dir / "nested_cv_per_participant.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pid", "condition", "domain", "outer_fold",
                    "chosen_scheme", "chosen_alpha", "chosen_lambda",
                    "loo_base", "loo_aug", "diff"])
        for cond in ALL_NESTED_CONDS:
            for r in pooled_rows_by_cond[cond]:
                w.writerow([r["pid"], r["condition"], r["domain"],
                            r["outer_fold"], r["chosen_scheme"],
                            r["chosen_alpha"], r["chosen_lambda"],
                            r["loo_base"], r["loo_aug"], r["diff"]])
    print(f"\nWrote: {csv_path}")

    # JSON
    json_path = out_dir / "nested_cv_summary.json"
    payload = {
        "data_path": str(data_path),
        "args": {
            "k": args.k, "seed": args.seed, "selection": args.selection,
            "lambda_sweep": not args.no_lambda_sweep,
            "schemes": schemes_to_run,
            "alpha_grid": ALPHA_GRID, "lambda_grid": list(lambdas),
        },
        "n_per_condition": dict(cond_counts),
        "chosen_by_cond": chosen_by_cond,
        "pooled_stats": pooled_stats,
        "pooled_rows": pooled_rows_by_cond,
    }
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote: {json_path}")

    # Markdown
    md_path = out_dir / "nested_cv_summary.md"
    write_markdown(md_path, data_path, args, schemes_to_run,
                   ALPHA_GRID, lambdas,
                   chosen_by_cond, pooled_rows_by_cond, pooled_stats)
    print(f"Wrote: {md_path}")


if __name__ == "__main__":
    main()
