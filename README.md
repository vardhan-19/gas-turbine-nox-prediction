# Prediction of NOx and CO Emissions from a Gas Turbine Power Plant Using Machine Learning

**GitHub Repository: [https://github.com/vardhan-19/gas-turbine-nox-prediction](https://github.com/vardhan-19/gas-turbine-nox-prediction)**

A Predictive Emission Monitoring System (PEMS) study for an industrial natural-gas turbine using 36,733 hourly averaged sensor records (2011–2015) from the UCI Machine Learning Repository. Developed for the **AI-ML in Chemical Engineering** course project at **Malaviya National Institute of Technology (MNIT) Jaipur**.

---

## Project Team

- **Authors:** Harshvardhan (`2024UCH1034`), Yash Raj (`2024UCH1035`), Naresh Beniwal (`2024UCH1029`), Dhananjay Kumar (`2024UCH1049`)
- **Guidance:** Prof. Kailash Singh, Department of Chemical Engineering, MNIT Jaipur

---

## Repository Structure

```text
gas-turbine-nox-prediction/
├── README.md                              # Project overview, results, and usage instructions
├── requirements.txt                       # Python dependencies
├── LICENSE                                # MIT License
├── .gitignore                             # Excludes Python cache and LaTeX build artifacts
├── data/
│   ├── README.md                          # Dataset schema, units, and UCI source details
│   ├── gt_2011.csv ... gt_2015.csv        # 5 yearly UCI gas turbine CSV files (36,733 rows)
├── src/                                   # Modular Python ML pipeline
│   ├── __init__.py
│   ├── config.py                          # Paths, feature names, random seed, plot styling
│   ├── data_loader.py                     # UCI dataset downloader, loader, descriptive stats
│   ├── eda.py                             # EDA plots (distribution, correlation, scatter)
│   ├── models.py                          # 6 regression estimators, CV grids, error metrics
│   ├── scheme_a_random_split.py           # 80/20 split, 5-fold CV, parity & feature importance
│   ├── scheme_b_drift.py                  # Forward-time split (2011-13 -> 2014-15) & recalibration
│   └── main.py                            # End-to-end CLI pipeline runner
├── scripts/                               # Standalone scripts and instructional listings
│   ├── download_data.py                   # Standalone UCI dataset downloader
│   ├── nox_prediction.py                  # Self-contained single-file pipeline script
│   └── nox_prediction_listing.py          # Clean step-by-step teaching/report listing
├── figures/                               # All 9 publication-ready PNG figures
├── results/                               # Generated CSV metrics and results.json
└── report/
    ├── NOx_Gas_Turbine_Report.tex         # Complete LaTeX report source
    ├── G4_AI_ML_Report.pdf                # Compiled PDF project report
    ├── diagrams/
    │   ├── gas_turbine_schematic.tex      # Standalone TikZ gas turbine process schematic
    │   └── workflow_flowchart.tex         # Standalone TikZ modelling pipeline flowchart
    └── images/
        └── mnit_logo.png                  # Institute emblem used on the title page
```

---

## Key Findings

### 1. Random 80/20 Split (Scheme A)

| Model | NOx RMSE (mg/m³) | NOx $R^2$ | CO RMSE (mg/m³) | CO $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| Linear Regression | 7.95 | 0.529 | 1.48 | 0.559 |
| Polynomial (deg 2) + Ridge | 5.64 | 0.763 | 1.26 | 0.680 |
| KNN ($k=5$) | 4.32 | 0.861 | 1.08 | 0.764 |
| Decision Tree | 5.43 | 0.780 | 1.17 | 0.727 |
| Random Forest | 3.93 | 0.885 | 1.07 | 0.771 |
| **XGBoost** | **3.76** | **0.895** | **1.06** | **0.775** |

### 2. Forward-in-Time Evaluation & Drift Recalibration (Scheme B: Train 2011–2013, Test 2014–2015)

Plant NOx dropped by ~9 mg/m³ from 2014 onward without matching changes in the nine input sensors, causing severe concept drift in uncalibrated models. Periodic additive bias recalibration restores predictive performance:

| Model | No Correction ($R^2$) | Weekly Recalibration ($R^2$) | Daily Rolling Correction ($R^2$) |
| :--- | :---: | :---: | :---: |
| Linear Regression | 0.059 | 0.340 | 0.660 |
| Random Forest | -0.286 | **0.654** | **0.784** |
| XGBoost | -0.443 | 0.600 | 0.736 |

---

## Getting Started

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Machine Learning Pipeline

Run the modular pipeline (generates all figures in `figures/` and metric tables in `results/`):

```bash
python -m src.main
```

If you need to re-download the dataset from the UCI repository:

```bash
python -m src.main --download-data
```

Alternatively, run the standalone single-file script:

```bash
python scripts/nox_prediction.py
```

### 3. Compile the LaTeX Report and Standalone TikZ Diagrams

```bash
cd report
pdflatex NOx_Gas_Turbine_Report.tex
pdflatex NOx_Gas_Turbine_Report.tex
```

To compile the standalone TikZ diagrams individually:

```bash
cd report/diagrams
pdflatex gas_turbine_schematic.tex
pdflatex workflow_flowchart.tex
```

---

## References

1. H. Kaya, P. Tüfekci, and E. Uzun, *"Predicting CO and NOx emissions from gas turbines: novel data and a benchmark PEMS,"* Turkish Journal of Electrical Engineering and Computer Sciences, vol. 27, no. 6, pp. 4783–4796, 2019.
2. UCI Machine Learning Repository, *"Gas Turbine CO and NOx Emission Data Set,"* 2019 ([ID 551](https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set)).
3. T. Chen and C. Guestrin, *"XGBoost: A scalable tree boosting system,"* Proc. 22nd ACM SIGKDD, pp. 785–794, 2016.
