"""Project configuration, paths, feature definitions, and plotting style."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
FIGURES_DIR = ROOT_DIR / "figures"
RESULTS_DIR = ROOT_DIR / "results"

SEED = 7
YEARS = tuple(range(2011, 2016))

FEATURES = ["AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "TEY", "CDP"]
TARGETS = ["NOX", "CO"]

FEATURE_LABELS = {
    "AT": "Ambient temperature (°C)",
    "AH": "Ambient humidity (%)",
    "TIT": "Turbine inlet temperature (°C)",
}

UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/551/"
    "gas+turbine+co+and+nox+emission+data+set.zip"
)


def configure_matplotlib() -> None:
    """Apply consistent publication-style Matplotlib defaults."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "font.family": "serif",
        }
    )


def ensure_output_dirs() -> None:
    """Create figures and results directories if they do not exist."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
