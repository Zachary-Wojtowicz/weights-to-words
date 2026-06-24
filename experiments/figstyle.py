"""
figstyle.py — portable publication-figure style for matplotlib.

PORTABLE: this file plus paper.mplstyle are a self-contained, dependency-free
(matplotlib only) drop-in. To reuse in another project:

    1. Copy figstyle.py + paper.mplstyle into the project.
    2. Call figstyle.use() once at the top of each figure script.
    3. (Optional) Add a small palette.py mapping that project's *roles* onto the
       generic colour names below — see this project's palette.py for the shape.

Nothing here knows about this project: it only exposes a colourblind-safe
palette, perceptually-uniform colormaps, font-size constants, and figure-sizing
helpers. Project-specific role→colour maps live in palette.py.

Typical use
-----------
    import figstyle
    figstyle.use()                                  # apply the shared style

    fig, axes = plt.subplots(1, 3, figsize=figstyle.figsize(ncols=3))
    ax.plot(x, y, color=figstyle.BLUE)              # named, never a raw hex
    ax.imshow(M, cmap=figstyle.DIVERGING)           # diverging data
    fig.savefig(path)                               # DPI/bbox come from the style

Because the standard element sizes (title, label, tick, legend, suptitle) live
in paper.mplstyle, you usually do NOT pass fontsize= at all. The two constants
below cover elements matplotlib has no rcParam for.
"""
from pathlib import Path

import matplotlib.pyplot as plt

# Absolute path to the stylesheet beside this file, so use() works regardless of
# the current working directory (key for porting / running from anywhere).
_STYLE_PATH = Path(__file__).resolve().parent / "paper.mplstyle"

# ---------------------------------------------------------------------------
# Paul Tol "Muted" colourblind-safe qualitative palette (SRON). Designed for
# visual harmony as well as colour-vision-deficiency / grayscale separability.
# Role names are kept stable so downstream code reads well; baseline stays a
# neutral gray (Tol's pale grey #DDDDDD is too light for lines/bars).
# ---------------------------------------------------------------------------
GRAY    = "#595959"   # neutral / baseline (kept gray, not a Tol hue)
BLUE    = "#4477AA"   # blue    — primary / "ours" (Tol Bright's blue; pops, and
                      #           separates cleanly from PCA purple, unlike Muted's indigo)
GREEN   = "#117733"   # green   — third series
ORANGE  = "#999933"   # olive   — (Tol Muted has no true orange)
RED     = "#CC6677"   # rose
PURPLE  = "#AA4499"   # purple  — PCA
SKYBLUE = "#88CCEE"   # cyan
YELLOW  = "#DDCC77"   # sand

# Default categorical order (mirrors axes.prop_cycle in paper.mplstyle).
CYCLE = [GRAY, BLUE, GREEN, ORANGE, RED, PURPLE, SKYBLUE, YELLOW]
COLORS = CYCLE  # alias

# ---------------------------------------------------------------------------
# Colormaps — perceptually uniform / colourblind-safe. Reference by name so a
# project-wide change is one edit here.
# ---------------------------------------------------------------------------
SEQUENTIAL    = "viridis"   # ordered magnitude (default image.cmap too)
SEQUENTIAL_CB = "cividis"   # sequential, optimised for colour-vision deficiency
DIVERGING     = "RdBu_r"    # data with a meaningful midpoint (±)

# ---------------------------------------------------------------------------
# Font sizes. The standard ones below mirror paper.mplstyle so that code which
# passes an explicit fontsize= stays consistent with code that relies on the
# stylesheet default. KEEP THESE IN SYNC with paper.mplstyle (axes.titlesize,
# axes.labelsize, xtick/ytick.labelsize, legend.fontsize, figure.titlesize).
# Prefer omitting fontsize= entirely and letting the stylesheet drive it; reach
# for these constants only where you must pass a size explicitly.
# ---------------------------------------------------------------------------
FS_SUPTITLE = 32   # == figure.titlesize
FS_TITLE    = 32   # == axes.titlesize
FS_AXLABEL  = 28   # == axes.labelsize
FS_TICK     = 27   # == x/ytick.labelsize
FS_LEGEND   = 24   # == legend.fontsize

# Sizes for elements matplotlib has no rcParam for:
FS_SIG   = 32   # significance stars / large in-axes callouts
FS_ANNOT = 22   # small point annotations

# ---------------------------------------------------------------------------
# Figure sizing — one physical panel size for the whole project, so every panel
# renders at the same scale no matter how many are in the grid.
# ---------------------------------------------------------------------------
PANEL_W = 7.3   # inches per panel column
PANEL_H = 6.0   # inches per panel row


def figsize(ncols=1, nrows=1, w=PANEL_W, h=PANEL_H):
    """Figure size (inches) for an ncols x nrows panel grid at the fixed
    per-panel scale. Override w/h for the occasional shorter or wider panel."""
    return (w * ncols, h * nrows)


def use(tier="paper"):
    """Apply the shared figure style globally. Call once, early, per script.

    `tier` is reserved for future variants; only the "paper" style exists today.
    """
    if tier != "paper":
        raise ValueError(f"unknown style tier {tier!r}; only 'paper' exists")
    plt.style.use(str(_STYLE_PATH))


def context(tier="paper"):
    """Apply the style only within a `with` block, restoring rcParams on exit.

    Use this inside a library/helper function that should not mutate global
    rcParams for its caller:

        with figstyle.context():
            fig, ax = plt.subplots(...)
            ...
    """
    if tier != "paper":
        raise ValueError(f"unknown style tier {tier!r}; only 'paper' exists")
    return plt.style.context(str(_STYLE_PATH))


__all__ = [
    "use", "context", "figsize",
    "GRAY", "BLUE", "GREEN", "ORANGE", "RED", "PURPLE", "SKYBLUE", "YELLOW",
    "CYCLE", "COLORS",
    "SEQUENTIAL", "SEQUENTIAL_CB", "DIVERGING",
    "FS_SUPTITLE", "FS_TITLE", "FS_AXLABEL", "FS_TICK", "FS_LEGEND",
    "FS_SIG", "FS_ANNOT", "PANEL_W", "PANEL_H",
]
