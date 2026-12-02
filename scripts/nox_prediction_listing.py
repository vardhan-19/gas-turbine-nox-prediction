"""
NOx Emission Prediction from Gas Turbine Data
Course Project - AI-ML in Chemical Engineering, MNIT Jaipur

Dataset : UCI Gas Turbine CO and NOx Emission Data (2011-2015)
Run     : python code/nox_prediction_listing.py
"""

# ---- Step 1: Import libraries ----

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from xgboost import XGBRegressor
from pathlib import Path

SEED = 7
ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

# the 9 input features measured by the plant sensors
FEATURES = ["AT", "AP", "AH", "AFDP", "GTEP",
            "TIT", "TAT", "TEY", "CDP"]


# ---- Step 2: Load the five yearly CSV files ----

all_years = []
for year in range(2011, 2016):
    data = pd.read_csv(ROOT / "data" / f"gt_{year}.csv")
    data["year"] = year
    all_years.append(data)

df = pd.concat(all_years, ignore_index=True)
print(f"Total rows: {len(df)}, Missing: {df.isna().sum().sum()}")


# ---- Step 3: Exploratory plots ----

# 3a. NOx histogram and yearly boxplot
fig, axes = plt.subplots(1, 2, figsize=(8, 3))

axes[0].hist(df["NOX"], bins=60, color="steelblue")
axes[0].set_xlabel("NOx (mg/m^3)")
axes[0].set_ylabel("Number of hours")

yearly_nox = [df[df["year"] == y]["NOX"] for y in range(2011, 2016)]
axes[1].boxplot(yearly_nox, labels=range(2011, 2016), showfliers=False)
axes[1].set_ylabel("NOx (mg/m^3)")

fig.tight_layout()
fig.savefig(FIG_DIR / "fig_nox_distribution.png", dpi=200)
plt.close()

# 3b. Correlation heatmap
cols = FEATURES + ["CO", "NOX"]
corr = df[cols].corr()

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(cols)))
ax.set_xticklabels(cols, rotation=45)
ax.set_yticks(range(len(cols)))
ax.set_yticklabels(cols)
for i in range(len(cols)):
    for j in range(len(cols)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}",
                ha="center", va="center", fontsize=6)
fig.colorbar(im)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_correlation.png", dpi=200)
plt.close()

# 3c. NOx vs three key inputs, coloured by year
fig, axes = plt.subplots(1, 3, figsize=(8, 3), sharey=True)
input_cols = ["AT", "AH", "TIT"]
input_labels = ["Ambient temp (deg C)", "Humidity (%)",
                "Turbine inlet temp (deg C)"]

for ax, col, label in zip(axes, input_cols, input_labels):
    for yr in range(2011, 2016):
        subset = df[df["year"] == yr]
        ax.scatter(subset[col], subset["NOX"],
                   s=1, alpha=0.25, label=str(yr))
    ax.set_xlabel(label)

axes[0].set_ylabel("NOx (mg/m^3)")
axes[2].legend(markerscale=6, fontsize=7)
fig.savefig(FIG_DIR / "fig_nox_vs_inputs.png",
            dpi=200, bbox_inches="tight")
plt.close()


# ---- Step 4: Helper function for error metrics ----

def compute_scores(y_true, y_pred):
    """Return RMSE, MAE and R-squared for a prediction."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    return rmse, mae, r2


# ---- Step 5: Define the six models with their grids ----

def get_models():
    """Return a dict of (estimator, param_grid) pairs."""
    return {
        "Linear regression": (
            make_pipeline(StandardScaler(), LinearRegression()),
            {}
        ),
        "Polynomial + Ridge": (
            make_pipeline(StandardScaler(),
                          PolynomialFeatures(2), Ridge()),
            {"ridge__alpha": [0.1, 1, 10]}
        ),
        "KNN": (
            make_pipeline(StandardScaler(), KNeighborsRegressor()),
            {"kneighborsregressor__n_neighbors": [5, 10, 20]}
        ),
        "Decision tree": (
            DecisionTreeRegressor(min_samples_leaf=5,
                                  random_state=SEED),
            {"max_depth": [8, 12, 16]}
        ),
        "Random forest": (
            RandomForestRegressor(n_estimators=300,
                                  random_state=SEED),
            {"min_samples_leaf": [1, 3]}
        ),
        "XGBoost": (
            XGBRegressor(n_estimators=600, subsample=0.8,
                         random_state=SEED),
            {"max_depth": [4, 6, 8],
             "learning_rate": [0.03, 0.1]}
        ),
    }


# ---- Step 6: Scheme A - random 80/20 split ----

X = df[FEATURES]
y_nox = df["NOX"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y_nox, test_size=0.2, random_state=SEED
)
print(f"\nScheme A: {len(X_train)} train, {len(X_test)} test")

# train each model, pick best settings with 5-fold CV
results = []
predictions = {}
fitted_models = {}

for name, (estimator, param_grid) in get_models().items():
    cv = KFold(5, shuffle=True, random_state=SEED)
    search = GridSearchCV(estimator, param_grid, cv=cv,
                          scoring="neg_root_mean_squared_error")
    search.fit(X_train, y_train)

    y_pred = search.predict(X_test)
    rmse, mae, r2 = compute_scores(y_test, y_pred)

    results.append({"Model": name, "RMSE": rmse,
                    "MAE": mae, "R2": r2})
    predictions[name] = y_pred
    fitted_models[name] = search.best_estimator_

    print(f"  {name:25s} RMSE={rmse:.3f}  R2={r2:.3f}")


# ---- Step 7: Scheme A plots ----

# 7a. Parity plot: predicted vs measured NOx
fig, axes = plt.subplots(1, 2, figsize=(8, 3))
for ax, name, c in zip(axes,
        ["Linear regression", "XGBoost"],
        ["steelblue", "darkorange"]):
    ax.scatter(y_test, predictions[name], s=2, alpha=0.25, color=c)
    lim = [y_test.min(), y_test.max()]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("Measured NOx")
    ax.set_ylabel("Predicted NOx")
    r2_val = r2_score(y_test, predictions[name])
    ax.set_title(f"{name} (R^2 = {r2_val:.2f})", fontsize=9)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_parity.png", dpi=200)
plt.close()

# 7b. Feature importance (permutation method)
xgb_model = fitted_models["XGBoost"]
result = permutation_importance(
    xgb_model, X_test, y_test,
    n_repeats=5, random_state=SEED,
    scoring="neg_root_mean_squared_error"
)
importance = pd.Series(result.importances_mean, index=FEATURES)
importance = importance.sort_values()

fig, ax = plt.subplots(figsize=(6, 3))
ax.barh(importance.index, importance.values, color="teal")
ax.set_xlabel("RMSE increase when feature is shuffled")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_feature_importance.png", dpi=200)
plt.close()


# ---- Step 8: Scheme B - train on 2011-2013, test on 2014-2015 ----

train_B = df[df["year"] <= 2013]
test_B  = df[df["year"] >= 2014].reset_index(drop=True)

X_tr_B, y_tr_B = train_B[FEATURES], train_B["NOX"]
X_te_B, y_te_B = test_B[FEATURES],  test_B["NOX"]

# retrain XGBoost on old data only
xgb_B = clone(fitted_models["XGBoost"])
xgb_B.fit(X_tr_B, y_tr_B)
y_pred_B = xgb_B.predict(X_te_B)

rmse_B, _, r2_B = compute_scores(y_te_B, y_pred_B)
print(f"\nScheme B (no correction):  RMSE={rmse_B:.2f}  R2={r2_B:.3f}")


# ---- Step 9: Recalibration ----

error = y_te_B.values - y_pred_B   # measured minus predicted

# 9a. Weekly recalibration
#   At the start of each week, use 24 h of reference readings
#   to compute a correction that is added for the next week.
n = len(test_B)
week = np.arange(n) // 168          # which week each hour belongs to
weekly_fix = np.zeros(n)

for w in range(1, week.max() + 1):
    prev_24h = error[week == w - 1][:24]
    weekly_fix[week == w] = prev_24h.mean()

y_weekly = y_pred_B + weekly_fix
rmse_w, _, r2_w = compute_scores(y_te_B, y_weekly)
print(f"Scheme B (weekly recal):   RMSE={rmse_w:.2f}  R2={r2_w:.3f}")

# 9b. Daily rolling correction
#   Use mean error of the previous 24 hours as correction.
daily_fix = (pd.Series(error)
             .shift(1)
             .rolling(24, min_periods=1)
             .mean()
             .fillna(0)
             .values)

y_daily = y_pred_B + daily_fix
rmse_d, _, r2_d = compute_scores(y_te_B, y_daily)
print(f"Scheme B (daily recal):    RMSE={rmse_d:.2f}  R2={r2_d:.3f}")


# ---- Step 10: Recalibration comparison plot ----

two_weeks = slice(9000, 9336)       # a window in 2015

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(y_te_B.values[two_weeks], "k-",  lw=1.1, label="Measured")
ax.plot(y_pred_B[two_weeks],      "r-",  lw=0.9, label="XGBoost (no fix)")
ax.plot(y_weekly[two_weeks],      "g-",  lw=0.9, label="Weekly recal.")
ax.set_xlabel("Hour (two weeks in 2015)")
ax.set_ylabel("NOx (mg/m^3)")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_recalibration.png", dpi=200)
plt.close()

print("\nAll figures saved. Done.")
