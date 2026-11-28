"""
fer_viz.py — figure helpers for the FER-2013 study.

All figures draw from one validated token set (see PALETTE below) so the notebook
reads as a single system: sequential blue for magnitude, a warm/cool diverging
pair with a neutral midpoint for signed quantities, hairline chrome, and no
value printed on every mark.
"""
from __future__ import annotations

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Categorical slots, in fixed order. Validated all-pairs for the first three
# (CVD dE 9.2, normal-vision dE 24.0) which is all this notebook ever plots
# together as nominal series.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
BLUE, ORANGE, AQUA = SERIES
CRITICAL = "#d03b3b"
GOOD = "#0ca30c"

# Sequential blue, 100 -> 700, for magnitude (confusion matrices, heatmaps).
SEQ_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
            "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
CMAP_SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff"] + SEQ_BLUE)
# Diverging: blue <-> red poles, neutral gray midpoint.
CMAP_DIV = LinearSegmentedColormap.from_list(
    "div_br", ["#104281", "#2a78d6", "#9ec5f4", "#f0efec", "#eda3a3", "#d03b3b", "#8f2020"])


def use_house_style():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "figure.dpi": 120,
        "savefig.dpi": 120,
        "font.size": 9.5,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 10.5,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.titlepad": 9,
        "axes.labelsize": 9.5,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "legend.labelcolor": INK2,
        "lines.linewidth": 2.0,
        "lines.markersize": 5,
        "lines.solid_capstyle": "round",
    })


def caption(fig, text, y=-0.02):
    fig.text(0.0, y, text, ha="left", va="top", fontsize=8.2, color=MUTED, wrap=True)


def confusion_heatmap(ax, M, classes, title="", fmt="{:.0f}", cmap=CMAP_SEQ,
                      vmax=None, vmin=0.0, highlight=None, cbar_label=None,
                      show_values=True, row_labels=None):
    """Row-normalised or raw confusion matrix as a sequential heatmap.

    `classes` labels the columns; `row_labels` the rows when the matrix is not
    square (e.g. class x region). `highlight` is a list of (i, j) cells to ring,
    used to mark the fear/sad pair without relying on colour alone.
    """
    rows = row_labels if row_labels is not None else classes
    vmax = vmax if vmax is not None else np.nanmax(M)
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(title)
    ax.grid(False)
    ax.set_xticks(np.arange(-.5, len(classes), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(rows), 1), minor=True)
    # 2px surface gap between cells instead of borders around marks
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    if show_values:
        thresh = vmin + 0.62 * (vmax - vmin)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                if np.isnan(v):
                    continue
                # label ink flips on dark fills for contrast
                col = "#ffffff" if v > thresh else INK2
                ax.text(j, i, fmt.format(v), ha="center", va="center",
                        fontsize=7.6, color=col, zorder=6)
    for (i, j) in (highlight or []):
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False,
                                   edgecolor=CRITICAL, linewidth=2.0, zorder=5))
    if cbar_label:
        cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(cbar_label, color=INK2, fontsize=8.5)
        cb.outline.set_visible(False)
        cb.ax.tick_params(color=MUTED, labelcolor=INK2, labelsize=8)
    return im


def hbar(ax, labels, values, color=BLUE, title="", xlabel="", highlight_idx=None,
         fmt="{:.3f}", xlim=None, err=None):
    """Horizontal bars with rounded data-ends and selective direct labels."""
    order = np.argsort(values)
    y = np.arange(len(labels))
    cols = [color] * len(labels)
    if highlight_idx is not None:
        for k in np.atleast_1d(highlight_idx):
            cols[int(k)] = ORANGE
    cols = [cols[i] for i in order]
    ax.barh(y, np.asarray(values)[order], color=cols, height=0.62,
            xerr=None if err is None else np.asarray(err)[:, order],
            error_kw=dict(ecolor=MUTED, elinewidth=1.0, capsize=0))
    ax.set_yticks(y, [labels[i] for i in order])
    ax.set_xlabel(xlabel); ax.set_title(title)
    ax.grid(axis="y", visible=False)
    if xlim:
        ax.set_xlim(*xlim)
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    for yi, v in zip(y, np.asarray(values)[order]):
        ax.text(v + 0.012 * span, yi, fmt.format(v), va="center",
                fontsize=8.2, color=INK2)
    return ax


def image_grid(axes, imgs, titles=None, cams=None, cmap_img="gray", alpha=0.45):
    """Face thumbnails, optionally with a Grad-CAM overlay."""
    for k, ax in enumerate(np.atleast_1d(axes).ravel()):
        if k >= len(imgs):
            ax.axis("off"); continue
        ax.imshow(imgs[k], cmap=cmap_img, vmin=0, vmax=1, interpolation="nearest")
        if cams is not None:
            ax.imshow(cams[k], cmap="inferno", alpha=alpha, vmin=0, vmax=1,
                      interpolation="bilinear")
        if titles is not None:
            ax.set_title(titles[k], fontsize=8, pad=3)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)


def training_curves(ax, history, label=None, color=BLUE, metric="val_acc"):
    ep = [h["epoch"] for h in history]
    ax.plot(ep, [h[metric] for h in history], color=color, label=label)
    ax.set_xlabel("epoch")
    return ax
