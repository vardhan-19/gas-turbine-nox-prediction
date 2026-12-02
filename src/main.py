"""CLI entrypoint for the Gas Turbine NOx & CO Prediction (PEMS) pipeline."""

import argparse
import json

import pandas as pd

from .config import (
    DATA_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    SEED,
    configure_matplotlib,
    ensure_output_dirs,
)
from .data_loader import download_uci_dataset, load_turbine_data
from .eda import run_eda
from .scheme_a_random_split import (
    compute_and_plot_importance,
    evaluate_target_random_split,
    plot_co_diagnostics,
    plot_model_comparison,
    plot_nox_parity,
    split_random_data,
)
from .scheme_b_drift import run_forward_time_experiment


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run the full Gas Turbine NOx & CO PEMS pipeline."
    )
    parser.add_argument(
        "--download-data",
        action="store_true",
        help="Download UCI Gas Turbine CSVs into data/ if not already present.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute data loading, EDA, Scheme A, Scheme B, and save artifacts."""
    args = parse_args()
    configure_matplotlib()
    ensure_output_dirs()

    if args.download_data:
        download_uci_dataset(DATA_DIR)

    df, out = load_turbine_data(DATA_DIR, RESULTS_DIR)
    out.update(run_eda(df, FIGURES_DIR, RESULTS_DIR))

    # Scheme A: Random 80/20 split across all five years
    a_train, a_test = split_random_data(df, SEED)
    out["partA_sizes"] = {"train": len(a_train), "test": len(a_test)}

    nox_res, nox_pred, nox_models = evaluate_target_random_split(
        a_train, a_test, "NOX", SEED
    )
    co_res, co_pred, _ = evaluate_target_random_split(
        a_train, a_test, "CO", SEED
    )

    part_a = pd.concat([nox_res, co_res])
    part_a.round(4).to_csv(RESULTS_DIR / "partA_random_split.csv", index=False)
    out["partA"] = part_a.round(4).to_dict(orient="records")

    plot_model_comparison(nox_res, co_res, FIGURES_DIR)
    plot_nox_parity(a_test, nox_pred, FIGURES_DIR)

    imp = compute_and_plot_importance(
        nox_models["XGBoost"], a_test, FIGURES_DIR, RESULTS_DIR, SEED
    )
    out["importance_nox"] = imp.round(4).to_dict()
    out["best_co_model"] = plot_co_diagnostics(df, a_test, co_pred, co_res, FIGURES_DIR)

    # Scheme B: Forward-in-time evaluation & bias recalibration
    _, part_b_summary = run_forward_time_experiment(
        df, nox_models, FIGURES_DIR, RESULTS_DIR
    )
    out.update(part_b_summary)

    (RESULTS_DIR / "results.json").write_text(json.dumps(out, indent=2, default=str))
    print(part_a.round(3).to_string())
    print(imp.round(4))


if __name__ == "__main__":
    main()
