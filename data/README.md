# Gas Turbine CO and NOx Emission Dataset (2011–2015)

- **Source:** [UCI Machine Learning Repository (ID 551)](https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set)
- **Authors:** H. Kaya, P. Tüfekci, and E. Uzun (2019)
- **Files:** `gt_2011.csv`, `gt_2012.csv`, `gt_2013.csv`, `gt_2014.csv`, `gt_2015.csv` (36,733 total hourly averaged records, zero missing values)

## Columns

| Symbol | Variable | Unit |
| :--- | :--- | :--- |
| `AT` | Ambient temperature | °C |
| `AP` | Ambient pressure | mbar |
| `AH` | Ambient humidity | % |
| `AFDP` | Air filter difference pressure | mbar |
| `GTEP` | Gas turbine exhaust pressure | mbar |
| `TIT` | Turbine inlet temperature | °C |
| `TAT` | Turbine after temperature | °C |
| `TEY` | Turbine energy yield | MWh |
| `CDP` | Compressor discharge pressure | mbar |
| `CO` | Carbon monoxide (target) | mg/m³ |
| `NOX` | Nitrogen oxides (target) | mg/m³ |

To re-download from UCI if needed:

```bash
python scripts/download_data.py
```
