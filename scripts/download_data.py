"""Download the UCI Gas Turbine CO and NOx Emission dataset (2011-2015)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_DIR
from src.data_loader import download_uci_dataset


def main() -> None:
    download_uci_dataset(DATA_DIR)
    csv_files = sorted(DATA_DIR.glob("gt_*.csv"))
    print(f"Dataset ready in {DATA_DIR} ({len(csv_files)} files):")
    for path in csv_files:
        print(f"  - {path.name} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
