"""
Predicting NOx (and CO) emissions of a gas turbine from process sensor data.

Data   : UCI "Gas Turbine CO and NOx Emission Data Set" (Kaya, Tufekci & Uzun, 2019),
         hourly averages 2011-2015, 9 inputs + CO + NOx.
Part A : random 80/20 split over all five years (5-fold CV for tuning).
Part B : forward in time - train 2011-2013, test 2014-2015 - plus simple recalibration.
Run    : python nox_prediction.py     (from the code folder)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor

SEED = 7
ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
RES = ROOT / "results"; RES.mkdir(exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 200, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "font.family": "serif"})

FEATURES = ["AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "TEY", "CDP"]
LABELS = {"AT": "Ambient temperature (°C)", "AH": "Ambient humidity (%)", "TIT": "Turbine inlet temperature (°C)"}

# ------------------------------------------------------------------ load
frames = []
for yr in range(2011, 2016):
    d = pd.read_csv(ROOT / "data" / f"gt_{yr}.csv")
    d["year"] = yr
    d["hour_index"] = np.arange(len(d))
    frames.append(d)
df = pd.concat(frames, ignore_index=True)
out = {"rows": len(df), "rows_per_year": df.year.value_counts().sort_index().to_dict(),
       "missing": int(df.isna().sum().sum())}
df[FEATURES + ["CO", "NOX"]].describe().T.round(3).to_csv(RES / "descriptive_stats.csv")

# ------------------------------------------------------------------ EDA figures
fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.0))
ax[0].hist(df.NOX, bins=60, color="tab:blue", alpha=0.8)
ax[0].set_xlabel("NOx (mg/m³)"); ax[0].set_ylabel("Number of hours")
ax[1].boxplot([df[df.year == y].NOX for y in range(2011, 2016)], showfliers=False)
ax[1].set_xticks(range(1, 6)); ax[1].set_xticklabels(range(2011, 2016))
ax[1].set_ylabel("NOx (mg/m³)"); ax[1].set_xlabel("Year")
fig.tight_layout(); fig.savefig(FIG / "fig_nox_distribution.png"); plt.close(fig)
out["nox_mean_by_year"] = df.groupby("year").NOX.mean().round(2).to_dict()
out["input_mean_by_year"] = df.groupby("year")[FEATURES].mean().round(2).to_dict()

corr = df[FEATURES + ["CO", "NOX"]].corr()
corr.round(3).to_csv(RES / "correlation.csv")
fig, ax = plt.subplots(figsize=(6.0, 5.0))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=45)
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns); ax.grid(False)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
fig.colorbar(im, fraction=0.046); fig.tight_layout(); fig.savefig(FIG / "fig_correlation.png"); plt.close(fig)
out["corr_with_nox"] = corr["NOX"].drop("NOX").round(3).to_dict()
out["corr_with_co"] = corr["CO"].drop("CO").round(3).to_dict()

fig, ax = plt.subplots(1, 3, figsize=(7.8, 2.7), sharey=True)
for a, col in zip(ax, ["AT", "AH", "TIT"]):
    for yr, c in zip(range(2011, 2016), plt.cm.viridis(np.linspace(0, 1, 5))):
        dd = df[df.year == yr]
        a.scatter(dd[col], dd.NOX, s=1, alpha=0.25, color=c, label=str(yr))
    a.set_xlabel(LABELS[col])
ax[0].set_ylabel("NOx (mg/m³)")
ax[2].legend(markerscale=6, fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
fig.savefig(FIG / "fig_nox_vs_inputs.png", bbox_inches="tight"); plt.close(fig)


def scores(y, p):
    return {"RMSE": float(np.sqrt(mean_squared_error(y, p))), "MAE": float(mean_absolute_error(y, p)),
            "R2": float(r2_score(y, p))}


def models():
    return {
        "Linear regression": (make_pipeline(StandardScaler(), LinearRegression()), {}),
        "Polynomial (degree 2) + Ridge": (make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge()),
                                          {"ridge__alpha": [0.1, 1, 10]}),
        "K-nearest neighbours": (make_pipeline(StandardScaler(), KNeighborsRegressor()),
                                 {"kneighborsregressor__n_neighbors": [5, 10, 20]}),
        "Decision tree": (DecisionTreeRegressor(min_samples_leaf=5, random_state=SEED), {"max_depth": [8, 12, 16]}),
        "Random forest": (RandomForestRegressor(n_estimators=300, max_features=0.5, random_state=SEED, n_jobs=-1),
                          {"min_samples_leaf": [1, 3]}),
        "XGBoost": (XGBRegressor(n_estimators=600, subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1),
                    {"max_depth": [4, 6, 8], "learning_rate": [0.03, 0.1]}),
    }


# ------------------------------------------------------------------ Part A: random split, all years
tr_idx, te_idx = train_test_split(df.index, test_size=0.2, random_state=SEED)
A_tr, A_te = df.loc[tr_idx], df.loc[te_idx]
out["partA_sizes"] = {"train": len(A_tr), "test": len(A_te)}


def run_partA(target):
    rows, preds, fitted = [], {}, {}
    for name, (est, grid) in models().items():
        gs = GridSearchCV(est, grid, cv=KFold(5, shuffle=True, random_state=SEED),
                          scoring="neg_root_mean_squared_error", n_jobs=-1)
        gs.fit(A_tr[FEATURES], A_tr[target])
        p = gs.predict(A_te[FEATURES]); s = scores(A_te[target], p)
        setting = ", ".join(f"{k.split('__')[-1]}={v}" for k, v in gs.best_params_.items()) or "-"
        rows.append({"Target": target, "Model": name, "Best setting": setting, "CV RMSE": -gs.best_score_,
                     "Test RMSE": s["RMSE"], "Test MAE": s["MAE"], "Test R2": s["R2"],
                     "Train R2": r2_score(A_tr[target], gs.predict(A_tr[FEATURES]))})
        preds[name] = p; fitted[name] = gs.best_estimator_
        print(f"[A|{target}] {name:30s} {setting:28s} RMSE={s['RMSE']:.3f} R2={s['R2']:.3f}")
    return pd.DataFrame(rows), preds, fitted


nox_res, nox_pred, nox_models = run_partA("NOX")
co_res, co_pred, co_models = run_partA("CO")
partA = pd.concat([nox_res, co_res]); partA.round(4).to_csv(RES / "partA_random_split.csv", index=False)
out["partA"] = partA.round(4).to_dict(orient="records")

names = list(models())
short = ["Linear", "Poly+Ridge", "KNN", "Tree", "Random\nforest", "XGBoost"]
colors = plt.cm.tab10(np.arange(len(names)))
fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.0))
for a, res, t in [(ax[0], nox_res, "NOx"), (ax[1], co_res, "CO")]:
    v = res.set_index("Model").loc[names, "Test R2"]
    a.bar(short, v, color=colors)
    for i, x in enumerate(v):
        a.text(i, x + 0.01, f"{x:.2f}", ha="center", fontsize=7)
    a.set_ylabel(f"Test R² ({t})"); a.set_ylim(0, 1); a.tick_params(axis="x", labelsize=7)
fig.tight_layout(); fig.savefig(FIG / "fig_model_comparison.png"); plt.close(fig)

xgb = nox_models["XGBoost"]
fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.0))
for a, nm, c in [(ax[0], "Linear regression", "tab:blue"), (ax[1], "XGBoost", "tab:orange")]:
    a.scatter(A_te.NOX, nox_pred[nm], s=2, alpha=0.25, color=c)
    lim = [A_te.NOX.min(), A_te.NOX.max()]; a.plot(lim, lim, "k--", lw=1)
    a.set_xlabel("Measured NOx (mg/m³)"); a.set_ylabel("Predicted NOx (mg/m³)")
    a.set_title(f"{nm}  (R² = {r2_score(A_te.NOX, nox_pred[nm]):.2f})", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "fig_parity.png"); plt.close(fig)

booster_gain = xgb.get_booster().get_score(importance_type="gain")
gain = pd.Series({(FEATURES[int(k[1:])] if k[1:].isdigit() else k): v for k, v in booster_gain.items()})
gain = gain.reindex(FEATURES).fillna(0); gain = gain / gain.sum()
pi = permutation_importance(xgb, A_te[FEATURES], A_te.NOX, n_repeats=5, random_state=SEED,
                            scoring="neg_root_mean_squared_error", n_jobs=-1)
perm = pd.Series(pi.importances_mean, index=FEATURES)
imp = pd.DataFrame({"XGBoost gain (share)": gain, "Permutation (RMSE increase)": perm}).sort_values(
    "Permutation (RMSE increase)")
imp.round(4).to_csv(RES / "feature_importance_nox.csv")
out["importance_nox"] = imp.round(4).to_dict()
fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.0), sharey=True)
ax[0].barh(imp.index, imp["XGBoost gain (share)"], color="tab:green"); ax[0].set_xlabel("Share of total gain")
ax[1].barh(imp.index, imp["Permutation (RMSE increase)"], color="tab:purple")
ax[1].set_xlabel("RMSE increase when shuffled (mg/m³)")
fig.tight_layout(); fig.savefig(FIG / "fig_feature_importance.png"); plt.close(fig)

best_co = co_res.sort_values("Test RMSE").iloc[0].Model
out["best_co_model"] = best_co
fig, ax = plt.subplots(1, 2, figsize=(7.8, 2.9))
ax[0].hist(df.CO, bins=80, color="tab:gray"); ax[0].set_xlabel("CO (mg/m³)"); ax[0].set_ylabel("Hours")
ax[0].set_yscale("log")
ax[1].scatter(A_te.CO, co_pred[best_co], s=2, alpha=0.25, color="tab:brown")
lim = [0, A_te.CO.max()]; ax[1].plot(lim, lim, "k--", lw=1)
ax[1].set_xlabel("Measured CO (mg/m³)"); ax[1].set_ylabel(f"Predicted CO ({best_co})")
fig.tight_layout(); fig.savefig(FIG / "fig_co.png"); plt.close(fig)

# ------------------------------------------------------------------ Part B: forward in time
trv, test = df[df.year <= 2013], df[df.year >= 2014].reset_index(drop=True)
out["partB_sizes"] = {"train_2011_13": len(trv), "test_2014_15": len(test)}
B_rows = []
for name in ["Linear regression", "Random forest", "XGBoost"]:
    est = nox_models[name]
    from sklearn.base import clone
    est = clone(est).fit(trv[FEATURES], trv.NOX)
    p = est.predict(test[FEATURES])
    r = test.NOX.values - p
    # weekly recalibration: 24 h of reference-analyser readings at the start of each week;
    # the mean error of that day is added to the model output for the following week
    wk = np.arange(len(test)) // 168
    b_week = np.zeros(len(test))
    for k in range(1, wk.max() + 1):
        b_week[wk == k] = r[wk == k - 1][:24].mean()
    # daily rolling correction: mean error of the previous 24 hours (needs a working analyser)
    b_day = pd.Series(r).shift(1).rolling(24, min_periods=1).mean().fillna(0).values
    for label, pp in [("No correction", p), ("Weekly recalibration", p + b_week),
                      ("Daily rolling correction", p + b_day)]:
        B_rows.append({"Model": name, "Scheme": label, **scores(test.NOX, pp)})
    if name == "XGBoost":
        B_xgb = {"raw": p, "week": p + b_week, "day": p + b_day}
partB = pd.DataFrame(B_rows); partB.round(4).to_csv(RES / "partB_forward_in_time.csv", index=False)
out["partB"] = partB.round(4).to_dict(orient="records")
print(partB.round(3).to_string())

res_ = test.NOX.values - B_xgb["raw"]
n_year = test.groupby("year").hour_index.transform("size").values
month = (test.year.values - 2014) * 12 + (12 * test.hour_index.values // n_year)
mstats = pd.Series(res_).groupby(month).mean()
out["partB_mean_error_xgb"] = {"2014": float(res_[test.year == 2014].mean()),
                               "2015": float(res_[test.year == 2015].mean())}
fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.bar(mstats.index, mstats.values, color=np.where(mstats.values > 0, "tab:red", "tab:blue"))
ax.axhline(0, color="black", lw=0.8)
ax.set_xlabel("Block of the test period (1/12 of a year each; 0-11 = 2014, 12-23 = 2015)")
ax.set_ylabel("Mean error (mg/m³)")
fig.tight_layout(); fig.savefig(FIG / "fig_residual_drift.png"); plt.close(fig)

w = slice(9000, 9336)                                              # two weeks in 2015
fig, ax = plt.subplots(figsize=(7.8, 2.8))
ax.plot(test.NOX.values[w], color="black", lw=1.1, label="Measured")
ax.plot(B_xgb["raw"][w], color="tab:red", lw=0.9, label="XGBoost (trained on 2011-13)")
ax.plot(B_xgb["week"][w], color="tab:green", lw=0.9, label="XGBoost + weekly recalibration")
ax.set_xlabel("Hour (two weeks in 2015)"); ax.set_ylabel("NOx (mg/m³)")
ax.legend(fontsize=7, ncol=3, loc="upper center")
fig.tight_layout(); fig.savefig(FIG / "fig_recalibration.png"); plt.close(fig)

(RES / "results.json").write_text(json.dumps(out, indent=2, default=str))
print(partA.round(3).to_string())
print(json.dumps({k: out[k] for k in ("corr_with_nox", "nox_mean_by_year", "best_co_model", "partB_mean_error_xgb",
                                       "partA_sizes", "partB_sizes")}, indent=1))
print(imp.round(4))
print(pd.DataFrame(out["input_mean_by_year"]).round(2))
