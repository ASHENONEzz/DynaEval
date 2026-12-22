"""Render the assembled three-panel Figure 4 directly from the RAS data.

Run ``python plot_paper_figure4.py`` to write figure4.png, figure4.svg,
and figure4.pdf next to this script. The input data stay in the project tree.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors, font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = (
    PROJECT_ROOT
    / "analysis/history_state_heatmap/full_output/agg_math/ras_panel_v7.json"
)

NAVY = "#1f3f66"
BLUE = "#467caf"
ORANGE = "#c5794d"
SPINE = "#a9bad0"
GRID = "#e2eaf3"
FUTURE = "#f3f6fa"
IDENTITY = "#a6b9d0"

BLUE_MAP = colors.LinearSegmentedColormap.from_list(
    "ground_truth", ["#f8fbff", "#dceaf6", "#a9c8e0", "#6e9cc1", "#3e709e"]
)
ORANGE_MAP = colors.LinearSegmentedColormap.from_list(
    "response_applied", ["#fdfbf8", "#f5e9de", "#e7c9af", "#d69d76", "#bf7042"]
)


def load_distributions(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    gt = np.asarray(raw["G_subset"], dtype=float)
    ras = np.asarray(raw["M"], dtype=float)
    if gt.shape != (11, 11) or ras.shape != (11, 11):
        raise ValueError("Figure 4 requires 11 × 11 source-by-current-turn arrays")
    if np.any(gt < 0) or np.any(ras < 0):
        raise ValueError("Source masses must be nonnegative")

    # The plotted heatmaps condition on mass with a known historical source.
    gt_share = gt / np.maximum(gt.sum(axis=0, keepdims=True), 1e-12)
    ras_share = ras / np.maximum(ras.sum(axis=0, keepdims=True), 1e-12)
    source_turns = np.arange(1, 12, dtype=float)
    gt_mean = (gt_share * source_turns[:, None]).sum(axis=0)
    ras_mean = (ras_share * source_turns[:, None]).sum(axis=0)
    return gt_share, ras_share, gt_mean, ras_mean


def style_axes(ax: plt.Axes, *, grid: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE)
        ax.spines[side].set_linewidth(0.65)
    ax.tick_params(axis="both", colors=NAVY, labelsize=7.7, width=0.6, length=2.2)
    if grid:
        ax.grid(color=GRID, linewidth=0.65)
        ax.set_axisbelow(True)


def draw_heatmap(
    fig: plt.Figure,
    position: list[float],
    colorbar_position: list[float],
    shares: np.ndarray,
    means: np.ndarray,
    cmap: colors.Colormap,
    line_color: str,
) -> None:
    ax = fig.add_axes(position)
    ax.set_xlim(0.5, 11.5)
    ax.set_ylim(11.5, 0.5)
    ax.set_xticks([1, 3, 5, 7, 9, 11])
    ax.set_yticks([1, 3, 5, 7, 9, 11])
    ax.set_xlabel("Current turn", fontsize=8.5, fontweight="bold", color=NAVY, labelpad=2)
    ax.set_ylabel("Source turn", fontsize=8.5, fontweight="bold", color=NAVY, labelpad=3)

    for source in range(11):
        for turn in range(11):
            face = FUTURE if source > turn else cmap(shares[source, turn])
            ax.add_patch(
                Rectangle(
                    (turn + 0.5, source + 0.5),
                    1,
                    1,
                    facecolor=face,
                    edgecolor="white",
                    linewidth=0.55,
                )
            )

    turns = np.arange(1, 12)
    ax.plot(turns, means, color="white", linewidth=2.0, zorder=4)
    ax.plot(
        turns,
        means,
        color=line_color,
        linewidth=1.05,
        marker="o",
        markersize=2.7,
        markerfacecolor="white",
        markeredgecolor=line_color,
        markeredgewidth=0.65,
        zorder=5,
    )
    style_axes(ax)

    color_ax = fig.add_axes(colorbar_position)
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap=cmap),
        cax=color_ax,
        ticks=np.linspace(0, 1, 6),
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=NAVY, labelsize=7.1, width=0.5, length=1.8, pad=2)
    bar.set_label("Within-turn source share", fontsize=7.8, color=NAVY, labelpad=4)


def draw_comparison(
    fig: plt.Figure, position: list[float], gt_mean: np.ndarray, ras_mean: np.ndarray
) -> None:
    ax = fig.add_axes(position)
    turns = np.arange(1, 12)
    ax.set_xlim(1, 11)
    ax.set_ylim(1, 11)
    ax.set_xticks([1, 3, 5, 7, 9, 11])
    ax.set_yticks([1, 3, 5, 7, 9, 11])
    ax.set_xlabel("Current turn", fontsize=8.5, fontweight="bold", color=NAVY, labelpad=2)
    ax.set_ylabel("Expected source turn", fontsize=8.5, fontweight="bold", color=NAVY, labelpad=3)
    style_axes(ax, grid=True)

    ax.fill_between(turns, gt_mean, ras_mean, color="#ebd3c4", alpha=0.27, zorder=1)
    ax.plot(turns, turns, color=IDENTITY, linewidth=0.85, dashes=(3, 2.5), label="Identity")
    for values, color, label in (
        (gt_mean, BLUE, "Ground truth"),
        (ras_mean, ORANGE, "Response-applied"),
    ):
        ax.plot(
            turns,
            values,
            color=color,
            linewidth=1.4,
            marker="o",
            markersize=3.0,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=0.7,
            label=label,
            zorder=3,
        )
    handles, labels = ax.get_legend_handles_labels()
    order = (1, 2, 0)  # Ground truth, response-applied, identity.
    legend = ax.legend(
        [handles[index] for index in order],
        [labels[index] for index in order],
        loc="upper left", frameon=False, fontsize=7.6, handlelength=2.0,
        borderpad=0, labelspacing=0.3,
    )
    for label in legend.get_texts():
        label.set_color(NAVY)


def make_figure(data_path: Path) -> plt.Figure:
    gt_share, ras_share, gt_mean, ras_mean = load_distributions(data_path)
    font_manager.findfont(
        font_manager.FontProperties(family="Georgia"), fallback_to_default=False
    )
    plt.rcParams.update(
        {
            "font.family": "Georgia",
            "font.weight": "normal",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )

    # All three panels are placed on one canvas, including the draw.io-style
    # heading rules and vertical separators. The output is fully vectorial.
    fig = plt.figure(figsize=(12.0, 3.0))
    draw_heatmap(fig, [0.045, 0.168, 0.216, 0.70], [0.281, 0.168, 0.014, 0.70],
                 gt_share, gt_mean, BLUE_MAP, BLUE)
    draw_heatmap(fig, [0.381, 0.168, 0.216, 0.70], [0.617, 0.168, 0.014, 0.70],
                 ras_share, ras_mean, ORANGE_MAP, ORANGE)
    draw_comparison(fig, [0.714, 0.168, 0.271, 0.70], gt_mean, ras_mean)

    titles = (
        (0.17, "a) Ground truth source distribution"),
        (0.505, "b) Response-applied source distribution"),
        (0.847, "c) Expected source-turn comparison"),
    )
    for x, title in titles:
        fig.text(x, 0.965, title, ha="center", va="top", color=NAVY,
                 fontsize=10.1, fontweight="bold")
    for start, end in ((0.01, 0.333), (0.346, 0.668), (0.681, 0.99)):
        fig.add_artist(Line2D([start, end], [0.918, 0.918], transform=fig.transFigure,
                              color=GRID, linewidth=0.8))
    for x in (0.339, 0.674):
        fig.add_artist(Line2D([x, x], [0.06, 0.965], transform=fig.transFigure,
                              color=GRID, linewidth=0.8))
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig = make_figure(args.data)
    for suffix in ("png", "svg", "pdf"):
        path = args.output_dir / f"figure4.{suffix}"
        fig.savefig(path, dpi=300, facecolor="white")
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
