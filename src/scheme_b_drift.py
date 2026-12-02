"""Scheme B: Forward-in-time evaluation (2011-2013 -> 2014-2015) and recalibration."""

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone

from .config import FEATURES, FIGURES_DIR, RESULTS_DIR
from .models import compute_metrics


def compute_weekly_recalibration(
    residuals: np.ndarray, block_hours: int = 168, ref_hours: int = 24
) -> np.ndarray:
    """Compute weekly additive offset using the first 24 h of the preceding week."""
    week_idx = np.arange(len(residuals)) // block_hours
    bias = np.zeros(len(residuals))
    for wk in range(1, week_idx.max() + 1):
        bias[week_idx == wk] = residuals[week_idx == wk - 1][:ref_hours].mean()
    return bias


def compute_daily_rolling_correction(
    residuals: np.ndarray, window_hours: int = 24
) -> np.ndarray:
    """Compute causal rolling 24-hour mean residual bias correction."""
    return (
        pd.Series(residuals)
        .shift(1)
        .rolling(window_hours, min_periods=1)
        .mean()
        .fillna(0)
        .values
    )


def plot_residual_drift(
    test_df: pd.DataFrame,
    raw_preds: np.ndarray,
    figures_dir: Path = FIGURES_DIR,
) -> Dict[str, float]:
    """Plot mean XGBoost NOx error across 24 equal blocks of 2014-2015."""
    residuals = test_df["NOX"].values - raw_preds
    n_year = test_df.groupby("year")["hour_index"].transform("size").values
    block = (test_df["year"].values - 2014) * 12 + (
        12 * test_df["hour_index"].values // n_year
    )
    block_means = pd.Series(residuals).groupby(block).mean()

    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.bar(
        block_means.index,
        block_means.values,
        color=np.where(block_means.values > 0, "tab:red", "tab:blue"),
    )
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Block of the test period (1/12 of a year each; 0-11 = 2014, 12-23 = 2015)")
    ax.set_ylabel("Mean error (mg/m³)")

    fig.tight_layout()
    fig.savefig(figures_dir / "fig_residual_drift.png")
    plt.close(fig)

    return {
        "2014": float(residuals[test_df["year"] == 2014].mean()),
        "2015": float(residuals[test_df["year"] == 2015].mean()),
    }


def plot_recalibration_window(
    test_df: pd.DataFrame,
    raw_preds: np.ndarray,
    weekly_preds: np.ndarray,
    figures_dir: Path = FIGURES_DIR,
) -> None:
    """Plot measured vs raw and weekly-recalibrated XGBoost over two weeks in 2015."""
    window = slice(9000, 9336)
    fig, ax = plt.subplots(figsize=(7.8, 2.8))
    ax.plot(test_df["NOX"].values[window], color="black", lw=1.1, label="Measured")
    ax.plot(
        raw_preds[window],
        color="tab:red",
        lw=0.9,
        label="XGBoost (trained on 2011-13)",
    )
    ax.plot(
        weekly_preds[window],
        color="tab:green",
        lw=0.9,
        label="XGBoost + weekly recalibration",
    )
    ax.set_xlabel("Hour (two weeks in 2015)")
    ax.set_ylabel("NOx (mg/m³)")
    ax.legend(fontsize=7, ncol=3, loc="upper center")

    fig.tight_layout()
    fig.savefig(figures_dir / "fig_recalibration.png")
    plt.close(fig)


def run_forward_time_experiment(
    df: pd.DataFrame,
    nox_models: Dict,
    figures_dir: Path = FIGURES_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Tuple[pd.DataFrame, Dict]:
    """Train on 2011-2013, test on 2014-2015, and evaluate drift & recalibration."""
    train_df = df[df["year"] <= 2013]
    test_df = df[df["year"] >= 2014].reset_index(drop=True)

    rows = []
    xgb_curves = {}
    for name in ["Linear regression", "Random forest", "XGBoost"]:
        est = clone(nox_models[name]).fit(train_df[FEATURES], train_df["NOX"])
        raw = est.predict(test_df[FEATURES])
        residuals = test_df["NOX"].values - raw

        b_week = compute_weekly_recalibration(residuals)
        b_day = compute_daily_rolling_correction(residuals)

        for label, preds in [
            ("No correction", raw),
            ("Weekly recalibration", raw + b_week),
            ("Daily rolling correction", raw + b_day),
        ]:
            rows.append(
                {
                    "Model": name,
                    "Scheme": label,
                    **compute_metrics(test_df["NOX"], preds),
                }
            )

        if name == "XGBoost":
            xgb_curves = {"raw": raw, "week": raw + b_week, "day": raw + b_day}

    part_b = pd.DataFrame(rows)
    part_b.round(4).to_csv(results_dir / "partB_forward_in_time.csv", index=False)
    print(part_b.round(3).to_string())

    mean_err = plot_residual_drift(test_df, xgb_curves["raw"], figures_dir)
    plot_recalibration_window(
        test_df, xgb_curves["raw"], xgb_curves["week"], figures_dir
    )

    summary = {
        "partB_sizes": {"train_2011_13": len(train_df), "test_2014_15": len(test_df)},
        "partB": part_b.round(4).to_dict(orient="records"),
        "partB_mean_error_xgb": mean_err,
    }
    return part_b, summary
