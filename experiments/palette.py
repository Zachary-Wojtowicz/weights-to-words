"""
palette.py — this project's role -> colour maps.

The generic, portable pieces (the colourblind-safe colour names, colormaps,
fonts, sizing, DPI) live in figstyle.py + paper.mplstyle. This file is the thin
project-specific adapter: it maps *this* project's roles (conditions, models,
estimators) onto the shared colour names, so every figure stays consistent and
porting the style elsewhere only means copying figstyle.py + paper.mplstyle and
writing a new palette.py like this one.

    import figstyle; figstyle.use()    # apply fonts / DPI / colour cycle
    from palette import COND_COLORS     # behavioural conditions (bar charts)
    from palette import MODEL_COLORS    # learning-curve models
    from palette import METHOD_COLORS   # baseline-comparison estimators

Colour names are re-exported (palette.GRAY, palette.BLUE, ...) for code that
still reaches for a single role colour. Diverging heatmaps use figstyle.DIVERGING.
"""

# Single source of truth for the actual hexes — the Paul Tol "Muted" colourblind-safe
# palette defined in figstyle.py.
from figstyle import GRAY, BLUE, GREEN, ORANGE, RED, PURPLE  # noqa: F401 (re-exported)

# Behavioural conditions — bars coloured by condition (analyze.py, pipeline.py).
COND_COLORS = {
    "choice_only":          GRAY,
    "inference_affirm":     BLUE,
    "inference_categories": GREEN,
}

# Learning-curve models — random / projection-only / projection+feedback.
MODEL_COLORS = {
    "random_projection": GRAY,
    "projection_only":   BLUE,
    "projection_alpha":  GREEN,
}

# Baseline-comparison estimators (estimator_comparison + method-6 figures).
METHOD_COLORS = {
    "random_projection":   GRAY,
    "domain_projection": BLUE,
    "pca_projection":      PURPLE,
    "lora_full":           RED,
    "lora_projected":      GREEN,
    "lora_subspace":       ORANGE,
}
