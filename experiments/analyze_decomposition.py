"""analyze_decomposition.py — single source of truth for the paper's
decomposition-quality tables.

One estimator (the option-corpus estimator, shared with
``method_directions/evaluate_basis.py``) applied to every domain's **deployed**
basis, producing both LaTeX fragments the paper uses:

  * Table 1 (``tab:domains``)           -> ``decomposition_table.tex``
  * Per-dimension tables (``perdim_*``) -> ``perdim_tables.tex``

For each discovered direction we report, exactly as defined in Section
"Evaluating the Discovered Basis":

  - Coverage   = tr(V'CV) / tr(C)                     (fraction of choice var.)
  - r_K        = Coverage / (PCA-K upper bound)       (efficiency vs. rank-K PCA)
  - Indep(v_j) = 1 / ([C_hat^{-1}]_jj * C_hat_jj)     (per-dim independence)
  - var_j      = C_hat_jj / tr(C)                     (per-dim share of choice var.)
  - cum r_j    = sum_{i<=j} var_(i) / sum_{i<=j} lambda_i   (sorted desc.)

where C = E[delta delta'] is the choice covariance (estimated as C = 2*Cov(phi)
over the option corpus) and V is the QR-orthonormalisation of the discovered
ridge directions. C is estimated from the **option embeddings** for every
domain, so the four rows of Table 1 are directly comparable.

Online domains (moral dilemmas, movies) are recomputed from their deployed
directions + option embeddings here. Offline domains (wines, LLM responses)
have no option-embedding parquet checked into the repo, so their metrics are
read from the cached ``basis_metrics.csv`` / ``basis_evaluation.md`` that
``evaluate_basis.py`` wrote for the same deployed basis (identical estimator).

Usage:
    python experiments/analyze_decomposition.py --check          # print numbers
    python experiments/analyze_decomposition.py \
        --latex-out experiments/outputs/decomposition/decomposition_table.tex \
        --perdim-out tables/perdim_tables.tex
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
# The option-corpus estimator lives in evaluate_basis; the basis
# orthonormalisation in find_directions. Import them so there is exactly one
# implementation of each.
sys.path.insert(0, str(REPO / "method_directions"))
from evaluate_basis import compute_metrics, pca_eigenvalues  # noqa: E402
from find_directions import orthogonalize  # noqa: E402

N_EXAMPLE_DIMS = 6
COS_FRAC = 0.10  # top/bottom fraction of options used for the cos sanity check


# ---------------------------------------------------------------------------
# Per-domain configuration.
#   mode "compute": deployed directions npz + option-embedding parquet + names
#                   -> metrics recomputed here (online domains).
#   mode "cached":  read evaluate_basis outputs for the deployed basis
#                   (offline domains whose parquet is not in the repo).
# ---------------------------------------------------------------------------
DOMAINS = [
    {
        "key": "dailydilemmas", "label": "Moral dilemmas", "K": 10, "online": True,
        "mode": "compute",
        "npz": "web-interface/outputs/dailydilemmas/directions.npz",
        "parquet": "datasets/dailydilemmas/selected_actions-embedded.parquet",
        "names": ("config", "web-interface/outputs/dailydilemmas/experiment_config.json"),
        "person": "typical person",
    },
    {
        "key": "movies_100", "label": "Movies", "K": 10, "online": True,
        "mode": "compute",
        "npz": "web-interface/outputs/movies_100/directions.npz",
        "parquet": "datasets/movies_100/movielens-32m-enriched-qwen3emb-100-embedded.parquet",
        "names": ("config", "web-interface/outputs/movies_100/experiment_config.json"),
        "person": "typical viewer",
    },
    {
        "key": "wines_100", "label": "Wines", "K": 15, "online": False,
        "mode": "cached",
        "metrics_dir": "method_directions/outputs/wines_100",
        "dims_json": "method_llm_examples/outputs/wines_100/dimensions.json",
        "person": "typical drinker",
    },
    {
        "key": "coalign_50", "label": "LLM responses", "K": 15, "online": False,
        "mode": "cached",
        "metrics_dir": "method_directions/outputs/coalign_50",
        "dims_json": "method_llm_examples/outputs/coalign_50/dimensions.json",
        "person": "typical person",
    },
]


def _names_in_deployed_order(spec):
    kind, path = spec
    cfg = json.loads((REPO / path).read_text())
    if kind == "config":
        return [d["name"] for d in cfg["dimensions"]]
    raise ValueError(kind)


def _dims_json_names(path):
    p = json.loads((REPO / path).read_text())
    dims = p if isinstance(p, list) else p.get("dimensions", p)
    return [d["name"] for d in dims]


# ---------------------------------------------------------------------------
def metrics_compute(dom):
    """Recompute option-corpus metrics for a deployed basis (online domains)."""
    z = np.load(REPO / dom["npz"])
    raw = z["directions_raw"].astype(np.float64)              # (K, d) ridge dirs
    mu = z["mean_embedding"].astype(np.float64).ravel()
    names = _names_in_deployed_order(dom["names"])
    K = raw.shape[0]
    assert len(names) == K, (dom["key"], len(names), K)

    V = orthogonalize(raw)[0]   # (ortho, cosines) -> orthonormal basis
    X = np.stack(pq.read_table(REPO / dom["parquet"], columns=["embedding"])
                 .column("embedding").to_pylist()).astype(np.float64)
    Xc = X - mu
    N = Xc.shape[0]
    Z = Xc @ V.T
    C_proj = 2.0 * (Z.T @ Z) / N
    eig = pca_eigenvalues(Xc)
    var_j, r_j, indep, coverage, pca_cov = compute_metrics(V, C_proj, eig)

    # cos sanity check: cosine(raw v_k, mean(top options) - mean(bottom options))
    nq = max(3, int(round(N * COS_FRAC)))
    cos = np.zeros(K)
    for k in range(K):
        s = Xc @ raw[k]
        order = np.argsort(s)
        md = X[order[-nq:]].mean(0) - X[order[:nq]].mean(0)
        cos[k] = float(raw[k] @ md / (np.linalg.norm(raw[k]) * np.linalg.norm(md) + 1e-12))

    order = np.argsort(var_j)[::-1]
    perdim = [{
        "rank": i + 1, "name": names[j],
        "var": float(var_j[j]), "indep": float(indep[j]),
        "cum_r": float(r_j[i]), "cos": float(cos[j]),
    } for i, j in enumerate(order)]
    return {
        "coverage": float(coverage), "r_K": float(coverage / pca_cov),
        "mean_indep": float(np.mean(indep)),
        "example_dims": names[:N_EXAMPLE_DIMS], "perdim": perdim,
    }


def metrics_cached(dom):
    """Read evaluate_basis outputs for a deployed basis (offline domains)."""
    mdir = REPO / dom["metrics_dir"]
    rows = list(csv.DictReader(open(mdir / "basis_metrics.csv")))
    names_by_id = _dims_json_names(dom["dims_json"])

    def name_of(r):
        raw = r["name"]
        if raw.startswith("Dimension "):           # generic -> join via dims.json id
            return names_by_id[int(r["dimension"]) - 1]
        return raw

    perdim = [{
        "rank": int(r["rank"]), "name": name_of(r),
        "var": float(r["variance_captured"]), "indep": float(r["independence"]),
        "cum_r": float(r["cumulative_ratio_r_j"]), "cos": None,
    } for r in rows]

    md = (mdir / "basis_evaluation.md").read_text().splitlines()
    cov = float([l for l in md if "Coverage(V)" in l][0].split(":")[-1])
    relcov = float([l for l in md if "Relative coverage" in l][0].split(":")[-1])
    # example dims in discovery (dimensions.json id) order, first N
    example = names_by_id[:N_EXAMPLE_DIMS]
    return {
        "coverage": cov, "r_K": relcov,
        "mean_indep": float(np.mean([p["indep"] for p in perdim])),
        "example_dims": example, "perdim": perdim,
    }


def metrics_for(dom):
    return metrics_compute(dom) if dom["mode"] == "compute" else metrics_cached(dom)


# ---------------------------------------------------------------------------
# LaTeX emitters
# ---------------------------------------------------------------------------
def latex_table1(results):
    L = [r"\begin{table}[t]", r"  \centering", r"  \small",
         r"  \caption{Four example domains where the pipeline was applied: moral "
         r"dilemmas, movies, wines, and LLM responses. Cov.\ is the fraction of "
         r"choice variance captured by the rank-$K$ basis; $r_K$ is the cumulative "
         r"variance ratio against the rank-$K$ PCA optimum; Indep.\ is the mean "
         r"per-dimension independence (\S\ref{sec:decomp}).}",
         r"  \label{tab:domains}",
         r"  \begin{tabularx}{\linewidth}{@{}l c >{\raggedright\arraybackslash}X c c c@{}}",
         r"    \toprule",
         r"    Domain & $K$ & Example dimensions & Cov. & $r_K$ & Indep. \\",
         r"    \midrule"]
    for dom, m in results:
        ex = ", ".join(d.lower() for d in m["example_dims"]) + r", $\ldots$"
        L.append(f"    {dom['label']} & {dom['K']} & {ex} & "
                 f"{m['coverage']:.3f} & {m['r_K']*100:.1f}\\% & {m['mean_indep']:.3f} \\\\")
    L += [r"    \bottomrule", r"  \end{tabularx}", r"\end{table}"]
    return "\n".join(L) + "\n"


def _perdim_caption(dom):
    base = (f"Per-dimension basis evaluation for {dom['label']} (the deployed "
            f"$K{{=}}{dom['K']}$ basis). Rows are ordered by in-corpus projection "
            r"variance. \textit{var.} is the dimension's share of total choice "
            r"variance; \textit{indep.} is per-dimension independence (1 = "
            r"uncorrelated with the rest of $V$, 0 = redundant); \textit{cum.\ "
            r"$r_j$} is the cumulative rank-$j$ ratio against the PCA optimum "
            r"(100\% = full overlap with the top-$j$ PCA subspace).")
    if dom["online"]:
        base += (r" \textit{cos.} is the cosine between the ridge-fit direction "
                 r"$v_k$ and a contrastive mean-difference vector (mean of the "
                 r"top-scoring options minus mean of the bottom-scoring), as a "
                 r"sanity check that ridge fitting recovers the same direction the "
                 r"corpus extremes suggest.")
    return base


def latex_perdim(dom, m):
    online = dom["online"]
    colspec = "r l r r r r" if online else "r l r r r"
    head = r"rank & dimension & var. & indep. & cum.\ $r_j$" + (r" & cos. \\" if online else r" \\")
    L = [r"\begin{table}[H]", r"  \centering", r"  \footnotesize",
         f"  \\caption{{{_perdim_caption(dom)}}}",
         f"  \\label{{tab:perdim-{dom['key'].replace('_','-')}}}",
         rf"  \begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}{colspec}@{{}}}}",
         r"    \toprule", f"    {head}", r"    \midrule"]
    for p in m["perdim"]:
        row = f"    {p['rank']} & {p['name']} & {p['var']*100:.2f}\\% & {p['indep']:.3f} & {p['cum_r']*100:.1f}\\%"
        row += f" & {p['cos']:.2f} \\\\" if online else r" \\"
        L.append(row)
    L += [r"    \bottomrule", r"  \end{tabular*}", r"\end{table}"]
    return "\n".join(L)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domains", nargs="+", default=None,
                    help="Subset of domain keys (default: all four).")
    ap.add_argument("--latex-out", default=None, help="Write Table 1 fragment here.")
    ap.add_argument("--perdim-out", default=None, help="Write per-dimension tables here.")
    ap.add_argument("--check", action="store_true", help="Print numbers and exit.")
    args = ap.parse_args()

    wanted = set(args.domains) if args.domains else None
    results = []
    for dom in DOMAINS:
        if wanted and dom["key"] not in wanted and dom["label"] not in wanted:
            continue
        results.append((dom, metrics_for(dom)))

    if args.check or (not args.latex_out and not args.perdim_out):
        print(f"{'Domain':<16}{'K':>3} {'Cov':>7} {'r_K':>8} {'Indep':>8}")
        print("-" * 46)
        for dom, m in results:
            print(f"{dom['label']:<16}{dom['K']:>3} {m['coverage']:>7.3f} "
                  f"{m['r_K']*100:>6.1f}% {m['mean_indep']:>8.3f}")

    if args.latex_out:
        Path(args.latex_out).write_text(latex_table1(results))
        print(f"Wrote {args.latex_out}")
    if args.perdim_out:
        body = "\n\n".join(latex_perdim(dom, m) for dom, m in results) + "\n"
        Path(args.perdim_out).write_text(body)
        print(f"Wrote {args.perdim_out}")


if __name__ == "__main__":
    main()
