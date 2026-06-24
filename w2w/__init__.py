"""w2w — an importable API for the *Weights to Words* preference method.

This package re-exports the core, deterministic, endpoint-free building blocks
of the method so they can be used as a library rather than only through the
command-line pipeline:

* the regularized Bradley–Terry–Luce estimator over a discovered basis
  (``fit_btl`` / ``fit_btl_with_rescaled_prior``) and its leave-one-out
  evaluation (``loo_accuracy``);
* the per-trial design-matrix and feedback-prior construction used by the
  experiments (``build_design_matrices`` / ``build_beta_prior``);
* ridge fitting of dimension directions in encoder space (``fit_ridge``);
* basis-evaluation metrics (``pca_eigenvalues`` / ``compute_metrics``).

Example
-------
>>> import numpy as np, w2w
>>> U = np.random.default_rng(0).normal(size=(40, 5))   # projected trial diffs
>>> theta_true = np.array([2.0, -1.0, 0.0, 0.5, 0.0])
>>> y = (1 / (1 + np.exp(-(U @ theta_true))) > 0.5).astype(int)
>>> theta = w2w.fit_btl(U, y, lam=0.01)                 # MAP estimate in R^K
>>> theta.shape
(5,)

The LLM-driven *discovery* stages (reason elicitation, dimension condensation,
LLM-as-judge scoring) are inherently endpoint-driven and remain script-based;
run them via ``run_pipeline.sh`` (see the README's "Apply to your own dataset").

Importable when run from the repository root, or after ``pip install -e .``.
The estimator/metrics modules pull in pandas/matplotlib at import time, so the
``analysis`` optional dependencies must be installed (``pip install -e
'.[analysis]'`` or ``uv sync``).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The reusable functions live in the pipeline's script directories. Put those
# directories on sys.path so we can import them as top-level modules; each of
# those modules already self-bootstraps any sibling imports it needs.
_ROOT = _Path(__file__).resolve().parent.parent
for _sub in ("experiments", "method_directions"):
    _p = str(_ROOT / _sub)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

# Regularized BTL estimator + feedback-prior construction (experiments/analyze.py).
from analyze import (  # noqa: E402
    fit_btl,
    fit_btl_with_rescaled_prior,
    build_design_matrices,
    build_beta_prior,
    loo_accuracy,
)

# Ridge direction fitting in encoder space (method_directions/find_directions.py).
from find_directions import fit_ridge  # noqa: E402

# Basis-evaluation metrics (method_directions/evaluate_basis.py).
from evaluate_basis import pca_eigenvalues, compute_metrics  # noqa: E402

__all__ = [
    "fit_btl",
    "fit_btl_with_rescaled_prior",
    "build_design_matrices",
    "build_beta_prior",
    "loo_accuracy",
    "fit_ridge",
    "pca_eigenvalues",
    "compute_metrics",
]
