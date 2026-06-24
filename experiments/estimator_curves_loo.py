"""
estimator_curves_loo.py — random / semantic / PCA learning curves under the
*body* protocol (the same evaluation as Figure~\\ref{fig:learning-curves}).

This estimator comparison uses the body learning curve's exact evaluation, so it
is mutually consistent with the body figure. This script reproduces that evaluation
verbatim -- the per-participant leave-one-out loop from
learning_curves.participant_curves, the same fitter (analyze.fit_btl, mu=0,
lam=LAMBDA_PARTIAL), the same train-size grid and n_repeats -- for three frozen
rank-K estimators: a same-rank random projection, our domain projection, and
the rank-K PCA subspace. The semantic and random curves therefore coincide with
the body figure; PCA is evaluated on identical footing.

PCA needs a per-trial `pca_projection` field in trial_projections.json, written
with the same V @ (phi_a - phi_b) convention as random_projection -- add it with
add_pca_projection.py (which needs the embeddings parquet). If the field is
absent, this script plots random + semantic only and says so.

Outputs <out-dir>/estimator_comparison.png and estimator_comparison.json.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from analyze import (  # noqa: E402
    fit_btl, predict_p_a, build_design_matrices,
    load_qualtrics_csv, parse_participants, is_complete,
    load_domain_assets, LAMBDA_PARTIAL,
)
from configs import DATASETS, paper_datasets  # noqa: E402
import palette  # noqa: E402

# Match the body learning curve (learning_curves.DEFAULT_TRAIN_SIZES / N_REPEATS).
TRAIN_SIZES = [1, 3, 5, 10, 15, 19]
N_REPEATS = 3

MODELS = [
    ("random_projection",   palette.GRAY,   "Random projection"),
    ("domain_projection", palette.BLUE,   "Domain projection"),
    # PCA gets its own 4th colour (purple) — matching METHOD_COLORS' pca_projection
    # in the baseline-comparison figures — so green isn't reused for a different
    # series than Figs 2/3 ("+feedback"/inference_categories).
    ("pca_projection",      palette.PURPLE, "PCA (equal dims)"),
]
DOMAIN_LABEL = {"dailydilemmas": "Moral dilemmas", "movies_100": "Movies"}

# Project-wide publication style (figstyle.py + paper.mplstyle): bold fonts,
# Okabe-Ito colourblind-safe cycle, large sizes, 300-DPI tight save.
import figstyle  # noqa: E402
figstyle.use()
from figstyle import FS_TITLE, FS_AXLABEL, FS_TICK, FS_LEGEND  # noqa: E402


def build_pca_matrix(participant, trial_projections):
    """U_pca (T x K) from the per-trial `pca_projection` field; None if absent."""
    responses = participant.get("responses") or []
    rows = []
    for r in responses:
        pi = r.get("pair_index")
        if pi is None:
            try:
                pi = int(r.get("trial_id", "").lstrip("t")) - 1
            except ValueError:
                return None
        if pi < 0 or pi >= len(trial_projections):
            return None
        pc = trial_projections[pi].get("pca_projection")
        if pc is None:
            return None
        rows.append(pc)
    return np.array(rows, dtype=float)


def participant_curve(U_by_model, y, train_sizes, n_repeats, pid):
    """The LOO loop from learning_curves.participant_curves, applied to an
    arbitrary set of models (model -> design matrix)."""
    T = len(y)
    pid_seed = abs(hash(str(pid))) % (2 ** 31)
    correct = {m: np.zeros(len(train_sizes)) for m in U_by_model}
    total = {m: np.zeros(len(train_sizes)) for m in U_by_model}
    for ni, n_train in enumerate(train_sizes):
        rng = np.random.RandomState(pid_seed + 7919 * ni)
        for t in range(T):
            other = np.array([i for i in range(T) if i != t])
            yt = int(y[t])
            if n_train >= len(other):
                subsets = [other]
            else:
                subsets = [rng.choice(other, size=n_train, replace=False)
                           for _ in range(n_repeats)]
            for idx in subsets:
                for m, U in U_by_model.items():
                    beta = fit_btl(U[idx], y[idx], lam=LAMBDA_PARTIAL)
                    ok = int((1 if predict_p_a(beta, U[t]) >= 0.5 else 0) == yt)
                    correct[m][ni] += ok
                    total[m][ni] += 1
    return {m: np.divide(correct[m], total[m],
                         out=np.full(len(train_sizes), np.nan), where=total[m] > 0)
            for m in U_by_model}


def domain_curves(data_path, domain, train_sizes, n_repeats):
    """Pooled per-model (mean, ci_half, n) across all complete participants."""
    assets = load_domain_assets(domain)
    tp = assets["trial_projections"]
    participants = [p for p in parse_participants(load_qualtrics_csv(data_path))
                    if is_complete(p)]
    per_model = defaultdict(list)
    pca_ok_count, pca_total = 0, 0
    for p in participants:
        out = build_design_matrices(p, tp)
        if out is None:
            continue
        U, U_rand, y = out
        if len(y) < 2:
            continue
        U_by = {"random_projection": U_rand, "domain_projection": U}
        pca_total += 1
        U_pca = build_pca_matrix(p, tp)
        if U_pca is not None and len(U_pca) == len(y):
            U_by["pca_projection"] = U_pca
            pca_ok_count += 1
        pid = p.get("participant_id") or id(p)
        for m, acc in participant_curve(U_by, y, train_sizes, n_repeats, pid).items():
            per_model[m].append(acc)
    agg = {}
    for m, arrs in per_model.items():
        A = np.vstack(arrs)
        n = (~np.isnan(A)).sum(0)
        mean = np.nanmean(A, axis=0)
        sd = np.nanstd(A, axis=0, ddof=1)
        ci = stats.t.ppf(0.975, np.maximum(n - 1, 1)) * sd / np.sqrt(np.maximum(n, 1))
        agg[m] = (mean, ci, n)
    has_pca = (pca_total > 0 and pca_ok_count == pca_total)
    if 0 < pca_ok_count < pca_total:
        print(f"  [warn] {domain}: pca_projection present for only "
              f"{pca_ok_count}/{pca_total} participants; omitting PCA.")
    return agg, has_pca


def plot_domain(ax, agg, sizes, domain, show_ylabel=True):
    for key, color, label in MODELS:
        if key not in agg:
            continue
        mean, ci, _ = agg[key]
        mean, ci = np.array(mean) * 100.0, np.array(ci) * 100.0   # percent
        ax.plot(sizes, mean, marker="o", linewidth=3.6, color=color,
                markersize=10, markeredgecolor="white", markeredgewidth=1.4,
                label=label, zorder=3)
        ax.fill_between(sizes, mean - ci, mean + ci, alpha=0.18, color=color,
                        linewidth=0, zorder=2)
    ax.axhline(50.0, color="black", linewidth=1.3, linestyle="--", alpha=0.45, zorder=1)
    ax.set_xlabel("Training trials", fontsize=FS_AXLABEL)
    if show_ylabel:
        ax.set_ylabel("LOO accuracy", fontsize=FS_AXLABEL)
    ax.set_title(DOMAIN_LABEL.get(domain, domain), fontsize=FS_TITLE)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.yaxis.set_major_locator(MultipleLocator(5))   # y-ticks every 5% (match Fig 3)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.tick_params(labelsize=FS_TICK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def render(panels, sizes, out_dir):
    """Draw the figure from per-domain aggregates (model -> (mean, ci, n))."""
    # Per-panel size identical to the body learning-curve figure (pipeline.py:
    # 22 wide over 3 columns => 7.33"/panel, 6" tall), so the two figures match.
    fig, axes = plt.subplots(1, len(panels), figsize=(22.0 / 3 * len(panels), 6.0),
                             sharey=True, squeeze=False)
    for i, (ax, (domain, agg)) in enumerate(zip(axes[0], panels)):
        plot_domain(ax, agg, sizes, domain, show_ylabel=(i == 0))
    # Single shared legend along the bottom, matching the paper's other figures.
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               fontsize=FS_LEGEND, framealpha=0.92, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig_path = out_dir / "estimator_comparison.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {fig_path}")
    return fig_path


def panels_from_json(path):
    """Reconstruct (panels, sizes) from a saved estimator_comparison.json so the
    figure can be re-rendered/restyled locally without recomputing (and without
    the embeddings parquet). Returns ([(domain, {model: (mean, ci, n)})], sizes)."""
    data = json.load(open(path))
    panels, sizes = [], None
    for domain, models in data.items():
        agg = {}
        for m, d in models.items():
            sizes = d["train_sizes"]
            agg[m] = (np.array(d["mean"]), np.array(d["ci_half"]),
                      np.array(d.get("n", [])))
        panels.append((domain, agg))
    return panels, sizes


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(SCRIPT_DIR / "outputs" / "paper"))
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="Dataset keys (default: paper datasets with a known label).")
    ap.add_argument("--train-sizes", nargs="+", type=int, default=TRAIN_SIZES)
    ap.add_argument("--n-repeats", type=int, default=N_REPEATS)
    ap.add_argument("--from-json", default=None,
                    help="Re-render from an existing estimator_comparison.json "
                         "(skips the data load + LOO compute; for local restyling).")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Render-only path: no data, no parquet, no LOO -- just restyle from the data file.
    if args.from_json:
        panels, sizes = panels_from_json(args.from_json)
        render(panels, sizes, out_dir)
        return

    keys = args.datasets or [k for k in paper_datasets()
                             if DATASETS[k]["domain"] in DOMAIN_LABEL]
    sizes = sorted(args.train_sizes)
    summary, panels = {}, []
    for key in keys:
        cfg = DATASETS[key]
        domain = cfg["domain"]
        print(f"== {key} ({domain}) ==")
        agg, has_pca = domain_curves(Path(cfg["data"]), domain, sizes, args.n_repeats)
        if not has_pca:
            print(f"  [note] no pca_projection field — plotting random + semantic only "
                  f"(run add_pca_projection.py to add PCA).")
        panels.append((domain, agg))
        summary[domain] = {m: {"train_sizes": sizes, "mean": agg[m][0].tolist(),
                               "ci_half": agg[m][1].tolist(), "n": agg[m][2].tolist()}
                           for m in agg}

    json.dump(summary, open(out_dir / "estimator_comparison.json", "w"), indent=2)
    render(panels, sizes, out_dir)
    print(f"Wrote {out_dir / 'estimator_comparison.json'}")


if __name__ == "__main__":
    main()
