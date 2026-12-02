"""Exploratory data analysis plots and summary statistics."""

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FEATURE_LABELS, FEATURES, FIGURES_DIR, RESULTS_DIR, YEARS


def plot_nox_distribution(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> None:
    """Plot NOx histogram and yearly boxplots showing the 2014 level shift."""
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.0))
    ax[0].hist(df["NOX"], bins=60, color="tab:blue", alpha=0.8)
    ax[0].set_xlabel("NOx (mg/m³)")
    ax[0].set_ylabel("Number of hours")

    ax[1].boxplot([df[df["year"] == yr]["NOX"] for yr in YEARS], showfliers=False)
    ax[1].set_xticks(range(1, len(YEARS) + 1))
    ax[1].set_xticklabels(YEARS)
    ax[1].set_ylabel("NOx (mg/m³)")
    ax[1].set_xlabel("Year")

    fig.tight_layout()
    fig.savefig(figures_dir / "fig_nox_distribution.png")
    plt.close(fig)


def plot_correlation_matrix(
    df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
    results_dir: Path = RESULTS_DIR,
) -> pd.DataFrame:
    """Compute, save, and plot the Pearson correlation matrix across all variables."""
    corr = df[FEATURES + ["CO", "NOX"]].corr()
    corr.round(3).to_csv(results_dir / "correlation.csv")

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45)
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.columns)
    ax.grid(False)

    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(
                j,
                i,
                f"{corr.iloc[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=6.5,
            )

    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_correlation.png")
    plt.close(fig)
    return corr


def plot_nox_vs_inputs(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> None:
    """Plot NOx against AT, AH, and TIT coloured by operating year."""
    fig, ax = plt.subplots(1, 3, figsize=(7.8, 2.7), sharey=True)
    palette = plt.cm.viridis(np.linspace(0, 1, len(YEARS)))

    for axis, col in zip(ax, ["AT", "AH", "TIT"]):
        for yr, color in zip(YEARS, palette):
            subset = df[df["year"] == yr]
            axis.scatter(
                subset[col], subset["NOX"], s=1, alpha=0.25, color=color, label=str(yr)
            )
        axis.set_xlabel(FEATURE_LABELS[col])

    ax[0].set_ylabel("NOx (mg/m³)")
    ax[2].legend(markerscale=6, fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.savefig(figures_dir / "fig_nox_vs_inputs.png", bbox_inches="tight")
    plt.close(fig)


def run_eda(
    df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Dict:
    """Generate all EDA figures and return yearly means and correlation summaries."""
    plot_nox_distribution(df, figures_dir)
    corr = plot_correlation_matrix(df, figures_dir, results_dir)
    plot_nox_vs_inputs(df, figures_dir)

    return {
        "nox_mean_by_year": df.groupby("year")["NOX"].mean().round(2).to_dict(),
        "input_mean_by_year": df.groupby("year")[FEATURES].mean().round(2).to_dict(),
        "corr_with_nox": corr["NOX"].drop("NOX").round(3).to_dict(),
        "corr_with_co": corr["CO"].drop("CO").round(3).to_dict(),
    }
