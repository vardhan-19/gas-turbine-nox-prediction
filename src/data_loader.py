"""Dataset download, loading, and descriptive statistics utilities."""

import io
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .config import DATA_DIR, FEATURES, TARGETS, UCI_DATASET_URL, YEARS


def download_uci_dataset(data_dir: Path = DATA_DIR) -> None:
    """Download and extract the 2011-2015 UCI Gas Turbine CSV files."""
    data_dir.mkdir(parents=True, exist_ok=True)
    expected = [data_dir / f"gt_{yr}.csv" for yr in YEARS]
    if all(path.exists() for path in expected):
        return

    req = urllib.request.Request(
        UCI_DATASET_URL, headers={"User-Agent": "Mozilla/5.0"}
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        payload = response.read()

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(data_dir)


def load_turbine_data(
    data_dir: Path = DATA_DIR,
    results_dir: Path | None = None,
) -> Tuple[pd.DataFrame, Dict]:
    """Load the five yearly CSV files and return the combined DataFrame and metadata."""
    frames = []
    for yr in YEARS:
        csv_path = data_dir / f"gt_{yr}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Missing dataset file: {csv_path}. "
                "Run `python scripts/download_data.py` or pass `--download-data`."
            )
        yearly_df = pd.read_csv(csv_path)
        yearly_df["year"] = yr
        yearly_df["hour_index"] = np.arange(len(yearly_df))
        frames.append(yearly_df)

    df = pd.concat(frames, ignore_index=True)
    metadata = {
        "rows": len(df),
        "rows_per_year": df["year"].value_counts().sort_index().to_dict(),
        "missing": int(df.isna().sum().sum()),
    }

    if results_dir is not None:
        results_dir.mkdir(parents=True, exist_ok=True)
        cols = FEATURES + ["CO", "NOX"]
        df[cols].describe().T.round(3).to_csv(results_dir / "descriptive_stats.csv")

    return df, metadata
