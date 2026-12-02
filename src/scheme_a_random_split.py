"""Scheme A: Random 80/20 split evaluation, CV tuning, and feature importance."""

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split

from .config import FEATURES, FIGURES_DIR, RESULTS_DIR, SEED
from .models import build_model_grids, compute_metrics


def split_random_data(
    df: pd.DataFrame, seed: int = SEED
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create the reproducible 80/20 random train-test split."""
    tr_idx, te_idx = train_test_split(df.index, test_size=0.2, random_state=seed)
    return df.loc[tr_idx], df.loc[te_idx]


def evaluate_target_random_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target: str,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, Dict, Dict]:
    """Run 5-fold CV GridSearchCV for all six models on a single emission target."""
    rows, preds, fitted = [], {}, {}
    cv = KFold(5, shuffle=True, random_state=seed)

    for name, (estimator, grid) in build_model_grids(seed).items():
        gs = GridSearchCV(
            estimator,
            grid,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        )
        gs.fit(train_df[FEATURES], train_df[target])

        pred = gs.predict(test_df[FEATURES])
        metrics = compute_metrics(test_df[target], pred)
        setting = (
            ", ".join(f"{k.split('__')[-1]}={v}" for k, v in gs.best_params_.items())
            or "-"
        )

        rows.append(
            {
                "Target": target,
                "Model": name,
                "Best setting": setting,
                "CV RMSE": -gs.best_score_,
                "Test RMSE": metrics["RMSE"],
                "Test MAE": metrics["MAE"],
                "Test R2": metrics["R2"],
                "Train R2": r2_score(
                    train_df[target], gs.predict(train_df[FEATURES])
                ),
            }
        )
        preds[name] = pred
        fitted[name] = gs.best_estimator_
        print(
            f"[A|{target}] {name:30s} {setting:28s} "
            f"RMSE={metrics['RMSE']:.3f} R2={metrics['R2']:.3f}"
        )

    return pd.DataFrame(rows), preds, fitted


def plot_model_comparison(
    nox_res: pd.DataFrame,
    co_res: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> None:
    """Plot side-by-side Test R2 bars for NOx and CO across all six models."""
    names = list(build_model_grids().keys())
    short = ["Linear", "Poly+Ridge", "KNN", "Tree", "Random\nforest", "XGBoost"]
    colors = plt.cm.tab10(np.arange(len(names)))

    fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.0))
    for axis, res, title in [(ax[0], nox_res, "NOx"), (ax[1], co_res, "CO")]:
        values = res.set_index("Model").loc[names, "Test R2"]
        axis.bar(short, values, color=colors)
        for idx, val in enumerate(values):
            axis.text(idx, val + 0.01, f"{val:.2f}", ha="center", fontsize=7)
        axis.set_ylabel(f"Test R² ({title})")
        axis.set_ylim(0, 1)
        axis.tick_params(axis="x", labelsize=7)

    fig.tight_layout()
    fig.savefig(figures_dir / "fig_model_comparison.png")
    plt.close(fig)


def plot_nox_parity(
    test_df: pd.DataFrame,
    nox_preds: Dict,
    figures_dir: Path = FIGURES_DIR,
) -> None:
    """Plot predicted vs measured NOx parity charts for Linear Regression and XGBoost."""
    fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.0))
    for axis, name, color in [
        (ax[0], "Linear regression", "tab:blue"),
        (ax[1], "XGBoost", "tab:orange"),
    ]:
        axis.scatter(test_df["NOX"], nox_preds[name], s=2, alpha=0.25, color=color)
        lim = [test_df["NOX"].min(), test_df["NOX"].max()]
        axis.plot(lim, lim, "k--", lw=1)
        axis.set_xlabel("Measured NOx (mg/m³)")
        axis.set_ylabel("Predicted NOx (mg/m³)")
        r2_val = r2_score(test_df["NOX"], nox_preds[name])
        axis.set_title(f"{name}  (R² = {r2_val:.2f})", fontsize=9)

    fig.tight_layout()
    fig.savefig(figures_dir / "fig_parity.png")
    plt.close(fig)


def compute_and_plot_importance(
    xgb_model,
    test_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
    results_dir: Path = RESULTS_DIR,
    seed: int = SEED,
) -> pd.DataFrame:
    """Compute XGBoost split gain share and permutation RMSE importance."""
    booster_gain = xgb_model.get_booster().get_score(importance_type="gain")
    gain = pd.Series(
        {
            (FEATURES[int(k[1:])] if k[1:].isdigit() else k): v
            for k, v in booster_gain.items()
        }
    )
    gain = gain.reindex(FEATURES).fillna(0)
    gain = gain / gain.sum()

    perm_res = permutation_importance(
        xgb_model,
        test_df[FEATURES],
        test_df["NOX"],
        n_repeats=5,
        random_state=seed,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    perm = pd.Series(perm_res.importances_mean, index=FEATURES)

    imp = pd.DataFrame(
        {
            "XGBoost gain (share)": gain,
            "Permutation (RMSE increase)": perm,
        }
    ).sort_values("Permutation (RMSE increase)")
    imp.round(4).to_csv(results_dir / "feature_importance_nox.csv")

    fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.0), sharey=True)
    ax[0].barh(imp.index, imp["XGBoost gain (share)"], color="tab:green")
    ax[0].set_xlabel("Share of total gain")
    ax[1].barh(imp.index, imp["Permutation (RMSE increase)"], color="tab:purple")
    ax[1].set_xlabel("RMSE increase when shuffled (mg/m³)")

    fig.tight_layout()
    fig.savefig(figures_dir / "fig_feature_importance.png")
    plt.close(fig)
    return imp


def plot_co_diagnostics(
    df: pd.DataFrame,
    test_df: pd.DataFrame,
    co_preds: Dict,
    co_res: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> str:
    """Plot log-scale CO distribution and best-model CO parity plot."""
    best_co = co_res.sort_values("Test RMSE").iloc[0]["Model"]
    fig, ax = plt.subplots(1, 2, figsize=(7.8, 2.9))
    ax[0].hist(df["CO"], bins=80, color="tab:gray")
    ax[0].set_xlabel("CO (mg/m³)")
    ax[0].set_ylabel("Hours")
    ax[0].set_yscale("log")

    ax[1].scatter(test_df["CO"], co_preds[best_co], s=2, alpha=0.25, color="tab:brown")
    lim = [0, test_df["CO"].max()]
    ax[1].plot(lim, lim, "k--", lw=1)
    ax[1].set_xlabel("Measured CO (mg/m³)")
    ax[1].set_ylabel(f"Predicted CO ({best_co})")

    fig.tight_layout()
    fig.savefig(figures_dir / "fig_co.png")
    plt.close(fig)
    return best_co
