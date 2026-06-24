"""
add_pca_projection.py — add a per-trial `pca_projection` field to a domain's
trial_projections.json, so the body learning-curve pipeline (and
estimator_curves_loo.py) can evaluate a rank-K PCA baseline on the *same*
protocol as the semantic / random projections.

PCA here is the top-K principal directions of the (centered) option-embedding
covariance -- the variance-optimal rank-K linear subspace benchmarked in
\\S decomp. Each trial uses the SAME convention as random_projection in
select_top_dims.py:  pca_projection = V_pca @ (phi_a - phi_b).

Needs the 4096-d option embeddings (the parquet). Additive and idempotent --
existing fields are left untouched, so re-running is safe and the body figure is
unaffected.

    python experiments/add_pca_projection.py \\
      --embeddings-parquet datasets/dailydilemmas/selected_actions-embedded.parquet \\
      --option-id-column action_id \\
      --trial-projections web-interface/outputs/dailydilemmas/trial_projections.json
    # movies: --option-id-column movie_id and the movies parquet / trial_projections
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings-parquet", required=True)
    ap.add_argument("--option-id-column", default="action_id")
    ap.add_argument("--embedding-column", default="embedding")
    ap.add_argument("--trial-projections", required=True,
                    help="The domain's trial_projections.json (edited in place).")
    ap.add_argument("--n-dims", type=int, default=None,
                    help="K (default: length of the existing raw_projection).")
    args = ap.parse_args()

    parq = pd.read_parquet(args.embeddings_parquet)
    emb = np.stack(parq[args.embedding_column].apply(np.array).values).astype(np.float64)
    oid_to_idx = {str(o): i for i, o in enumerate(parq[args.option_id_column].astype(str))}
    d = emb.shape[1]

    tp_path = Path(args.trial_projections)
    trials = json.load(open(tp_path))
    D = args.n_dims or len(trials[0]["raw_projection"])

    # Top-D PCA directions of the centered option embeddings (variance-optimal).
    centered = emb - emb.mean(axis=0)
    _, S, Vt = np.linalg.svd(centered, full_matrices=False)
    V_pca = Vt[:D]                                   # (D, d), orthonormal rows
    var_ratio = float((S[:D] ** 2).sum() / (S ** 2).sum())
    print(f"Loaded {emb.shape[0]} embeddings (d={d}); PCA top-{D} captures "
          f"{var_ratio:.1%} of option-embedding variance")

    n_ok = 0
    for tp in trials:
        oa, ob = str(tp.get("option_a_id", "")), str(tp.get("option_b_id", ""))
        if oa in oid_to_idx and ob in oid_to_idx:
            delta = emb[oid_to_idx[oa]] - emb[oid_to_idx[ob]]
            tp["pca_projection"] = (V_pca @ delta).tolist()
            n_ok += 1
        else:
            tp["pca_projection"] = [0.0] * D
    json.dump(trials, open(tp_path, "w"))
    print(f"Added pca_projection ({D}-d) to {n_ok}/{len(trials)} trials in {tp_path}")


if __name__ == "__main__":
    main()
