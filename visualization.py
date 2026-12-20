"""Matplotlib visualizations for SVD compression trade-off analysis."""

from pathlib import Path
from typing import Dict, Any, List

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend safe on Windows terminals & CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

# Consistent styling across all plots
STYLE_MAP = {
    "Truncated SVD": {
        "color": "#1f77b4",
        "marker": "o",
        "linestyle": "-",
        "markersize": 8,
    },
    "Randomized SVD": {
        "color": "#d62728",
        "marker": "s",
        "linestyle": "--",
        "markersize": 7,
    },
}


def _apply_common_style(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_baseline_training_curves(
    history_path: Path, output_dir: Path
) -> Path | None:
    if not history_path.exists():
        return None

    hist = pd.read_csv(history_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

    ax1.plot(hist["Epoch"], hist["Train Loss"], marker="o", color="#1f77b4", label="Train Loss")
    ax1.plot(hist["Epoch"], hist["Test Loss"], marker="s", color="#ff7f0e", linestyle="--", label="Test Loss")
    ax1.set_title("Baseline CNN: Loss per Epoch", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_xticks(hist["Epoch"])
    ax1.legend()
    _apply_common_style(ax1)

    ax2.plot(hist["Epoch"], hist["Train Accuracy (%)"], marker="o", color="#2ca02c", label="Train Accuracy")
    ax2.plot(hist["Epoch"], hist["Test Accuracy (%)"], marker="s", color="#d62728", linestyle="--", label="Test Accuracy")
    ax2.set_title("Baseline CNN: Accuracy per Epoch", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_xticks(hist["Epoch"])
    ax2.legend()
    _apply_common_style(ax2)

    plt.tight_layout()
    out_path = output_dir / "baseline_training_curves.png"
    fig.savefig(out_path, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_baseline_vs_compressed_accuracy(
    df: pd.DataFrame, baseline_acc: float, output_dir: Path
) -> Path:
    """Plot 1: Baseline accuracy versus compressed model accuracy (grouped bars)."""
    ranks = sorted(df["Target Rank"].unique())
    x = np.arange(len(ranks))
    width = 0.35

    trunc = df[df["Method"] == "Truncated SVD"].sort_values("Target Rank")
    rand = df[df["Method"] == "Randomized SVD"].sort_values("Target Rank")

    fig, ax = plt.subplots(figsize=(9, 5.2))
    bars1 = ax.bar(
        x - width / 2,
        trunc["Test Accuracy (%)"],
        width,
        label="Truncated SVD",
        color=STYLE_MAP["Truncated SVD"]["color"],
        alpha=0.9,
    )
    bars2 = ax.bar(
        x + width / 2,
        rand["Test Accuracy (%)"],
        width,
        label="Randomized SVD",
        color=STYLE_MAP["Randomized SVD"]["color"],
        alpha=0.9,
    )

    ax.axhline(
        baseline_acc,
        color="#2ca02c",
        linestyle=":",
        linewidth=2.2,
        label=f"Baseline CNN ({baseline_acc:.2f}%)",
    )

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    min_acc = float(df["Test Accuracy (%)"].min())
    ax.set_ylim(max(0.0, min_acc - 6.0), min(100.5, baseline_acc + 3.0))
    ax.set_xticks(x)
    ax.set_xticklabels([f"k = {r}" for r in ranks])
    ax.set_xlabel("Target Rank (k)", fontsize=11)
    ax.set_ylabel("MNIST Test Accuracy (%)", fontsize=11)
    ax.set_title(
        "Baseline CNN vs Compressed Model Accuracy",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=3,
        frameon=True,
    )
    _apply_common_style(ax)

    out_path = output_dir / "baseline_vs_compressed_accuracy.png"
    fig.savefig(out_path, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_accuracy_vs_rank(
    df: pd.DataFrame, baseline_acc: float, output_dir: Path
) -> Path:
    """Plot 2: Accuracy versus target rank."""
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for method, style in STYLE_MAP.items():
        sub = df[df["Method"] == method].sort_values("Target Rank")
        ax.plot(
            sub["Target Rank"],
            sub["Test Accuracy (%)"],
            label=method,
            linewidth=2.0,
            **style,
        )

    ax.axhline(
        baseline_acc,
        color="#2ca02c",
        linestyle=":",
        linewidth=2.0,
        label=f"Baseline CNN ({baseline_acc:.2f}%)",
    )
    ax.set_xticks(sorted(df["Target Rank"].unique()))
    ax.set_xlabel("Target Rank (k)", fontsize=11)
    ax.set_ylabel("MNIST Test Accuracy (%)", fontsize=11)
    ax.set_title("Test Accuracy vs Target Rank", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    _apply_common_style(ax)

    out_path = output_dir / "accuracy_vs_rank.png"
    fig.savefig(out_path, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_compression_ratio_vs_rank(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot 3: Compression ratio versus target rank."""
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for method, style in STYLE_MAP.items():
        sub = df[df["Method"] == method].sort_values("Target Rank")
        # Use unfilled marker for Randomized SVD so overlapping curves remain clear
        markerfacecolor = "none" if method == "Randomized SVD" else style["color"]
        ax.plot(
            sub["Target Rank"],
            sub["Compression Ratio"],
            label=method,
            linewidth=2.0,
            markerfacecolor=markerfacecolor,
            markeredgewidth=1.8,
            **style,
        )

    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1.5, label="No Compression (1.0x)")
    ax.set_xticks(sorted(df["Target Rank"].unique()))
    ax.set_xlabel("Target Rank (k)", fontsize=11)
    ax.set_ylabel("Compression Ratio (Original / Compressed Params)", fontsize=11)
    ax.set_title(
        "Compression Ratio vs Target Rank\n(Identical for Both Methods at Same Rank k)",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.legend(loc="upper right")
    _apply_common_style(ax)

    out_path = output_dir / "compression_ratio_vs_rank.png"
    fig.savefig(out_path, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_reconstruction_error_vs_rank(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot 4: Total Frobenius reconstruction error versus target rank."""
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for method, style in STYLE_MAP.items():
        sub = df[df["Method"] == method].sort_values("Target Rank")
        markerfacecolor = "none" if method == "Randomized SVD" else style["color"]
        ax.plot(
            sub["Target Rank"],
            sub["Reconstruction Error"],
            label=method,
            linewidth=2.0,
            markerfacecolor=markerfacecolor,
            markeredgewidth=1.8,
            **style,
        )

    ax.set_xticks(sorted(df["Target Rank"].unique()))
    ax.set_xlabel("Target Rank (k)", fontsize=11)
    ax.set_ylabel("Combined Frobenius Error  ||W - Wk||_F", fontsize=11)
    ax.set_title(
        "Frobenius Reconstruction Error vs Target Rank",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(loc="upper right")
    _apply_common_style(ax)

    out_path = output_dir / "reconstruction_error_vs_rank.png"
    fig.savefig(out_path, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_reconstruction_error_by_layer(
    df: pd.DataFrame, selected_layers: List[str], output_dir: Path
) -> Path | None:
    """Bonus diagnostic plot: per-layer Frobenius reconstruction error."""
    cols = [f"{layer} Reconstruction Error" for layer in selected_layers]
    if not all(c in df.columns for c in cols):
        return None

    fig, axes = plt.subplots(1, len(selected_layers), figsize=(5.8 * len(selected_layers), 4.6))
    if len(selected_layers) == 1:
        axes = [axes]

    for ax, layer, col in zip(axes, selected_layers, cols):
        for method, style in STYLE_MAP.items():
            sub = df[df["Method"] == method].sort_values("Target Rank")
            markerfacecolor = "none" if method == "Randomized SVD" else style["color"]
            ax.plot(
                sub["Target Rank"],
                sub[col],
                label=method,
                linewidth=2.0,
                markerfacecolor=markerfacecolor,
                markeredgewidth=1.8,
                **style,
            )
        ax.set_xticks(sorted(df["Target Rank"].unique()))
        ax.set_xlabel("Target Rank (k)")
        ax.set_ylabel("Frobenius Error")
        ax.set_title(f"Layer '{layer}' Reconstruction Error", fontweight="bold")
        ax.legend()
        _apply_common_style(ax)

    plt.tight_layout()
    out_path = output_dir / "reconstruction_error_by_layer.png"
    fig.savefig(out_path, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_decomposition_time_comparison(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot 5: Truncated SVD versus Randomized SVD decomposition execution time."""
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for method, style in STYLE_MAP.items():
        sub = df[df["Method"] == method].sort_values("Target Rank")
        ax.plot(
            sub["Target Rank"],
            sub["Decomposition Time (s)"] * 1000.0,  # Convert to milliseconds
            label=method,
            linewidth=2.0,
            **style,
        )

    ax.set_xticks(sorted(df["Target Rank"].unique()))
    ax.set_xlabel("Target Rank (k)", fontsize=11)
    ax.set_ylabel("Median Decomposition Time (ms)", fontsize=11)
    ax.set_title(
        "Decomposition Time: Truncated SVD vs Randomized SVD",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(loc="best")
    _apply_common_style(ax)

    out_path = output_dir / "decomposition_time_comparison.png"
    fig.savefig(out_path, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_accuracy_vs_compression_ratio(
    df: pd.DataFrame, baseline_acc: float, output_dir: Path
) -> Path:
    """Plot 6: Accuracy versus compression ratio (Pareto trade-off)."""
    fig, ax = plt.subplots(figsize=(8.4, 5.2))

    for method, style in STYLE_MAP.items():
        sub = df[df["Method"] == method].sort_values("Compression Ratio")
        ax.plot(
            sub["Compression Ratio"],
            sub["Test Accuracy (%)"],
            label=method,
            linewidth=2.0,
            **style,
        )
        # Annotate target rank beside Truncated SVD markers to keep chart clean
        if method == "Truncated SVD":
            for _, row in sub.iterrows():
                ax.annotate(
                    f"k={int(row['Target Rank'])}",
                    xy=(row["Compression Ratio"], row["Test Accuracy (%)"]),
                    xytext=(5, 6),
                    textcoords="offset points",
                    fontsize=8,
                    color=style["color"],
                )

    ax.scatter(
        [1.0],
        [baseline_acc],
        color="#2ca02c",
        marker="*",
        s=220,
        zorder=5,
        label=f"Baseline CNN (1.0x, {baseline_acc:.2f}%)",
    )

    ax.set_xlabel("Compression Ratio (Original / Compressed Params)", fontsize=11)
    ax.set_ylabel("MNIST Test Accuracy (%)", fontsize=11)
    ax.set_title(
        "Accuracy vs Compression Ratio Trade-off", fontsize=13, fontweight="bold"
    )
    ax.legend(loc="lower left")
    _apply_common_style(ax)

    out_path = output_dir / "accuracy_vs_compression_ratio.png"
    fig.savefig(out_path, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_plots(
    results_df: pd.DataFrame,
    baseline_metrics: Dict[str, Any],
    output_dir: Path = config.PLOTS_DIR,
    selected_layers: List[str] = config.SELECTED_LAYERS,
    history_path: Path = config.BASELINE_HISTORY_PATH,
) -> List[Path]:
    """Generate and save all required comparison visualizations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_acc = float(baseline_metrics["Test Accuracy (%)"])

    saved: List[Path] = []

    hist_plot = _plot_baseline_training_curves(history_path, output_dir)
    if hist_plot is not None:
        saved.append(hist_plot)

    saved.append(
        _plot_baseline_vs_compressed_accuracy(results_df, baseline_acc, output_dir)
    )
    saved.append(_plot_accuracy_vs_rank(results_df, baseline_acc, output_dir))
    saved.append(_plot_compression_ratio_vs_rank(results_df, output_dir))
    saved.append(_plot_reconstruction_error_vs_rank(results_df, output_dir))

    per_layer_plot = _plot_reconstruction_error_by_layer(
        results_df, selected_layers, output_dir
    )
    if per_layer_plot is not None:
        saved.append(per_layer_plot)

    saved.append(_plot_decomposition_time_comparison(results_df, output_dir))
    saved.append(
        _plot_accuracy_vs_compression_ratio(results_df, baseline_acc, output_dir)
    )

    return saved
