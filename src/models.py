"""Regression model definitions, hyperparameter grids, and error metrics."""

from typing import Dict, Tuple

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .config import SEED


def compute_metrics(y_true, y_pred) -> Dict[str, float]:
    """Compute RMSE, MAE, and R2 for regression predictions."""
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def build_model_grids(seed: int = SEED) -> Dict[str, Tuple[BaseEstimator, Dict]]:
    """Return the six regression models paired with their CV hyperparameter grids."""
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise ImportError(
            "xgboost is required for build_model_grids(). "
            "Install dependencies via `pip install -r requirements.txt`."
        ) from exc

    return {
        "Linear regression": (
            make_pipeline(StandardScaler(), LinearRegression()),
            {},
        ),
        "Polynomial (degree 2) + Ridge": (
            make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge()),
            {"ridge__alpha": [0.1, 1, 10]},
        ),
        "K-nearest neighbours": (
            make_pipeline(StandardScaler(), KNeighborsRegressor()),
            {"kneighborsregressor__n_neighbors": [5, 10, 20]},
        ),
        "Decision tree": (
            DecisionTreeRegressor(min_samples_leaf=5, random_state=seed),
            {"max_depth": [8, 12, 16]},
        ),
        "Random forest": (
            RandomForestRegressor(
                n_estimators=300, max_features=0.5, random_state=seed, n_jobs=-1
            ),
            {"min_samples_leaf": [1, 3]},
        ),
        "XGBoost": (
            XGBRegressor(
                n_estimators=600,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=seed,
                n_jobs=-1,
            ),
            {"max_depth": [4, 6, 8], "learning_rate": [0.03, 0.1]},
        ),
    }
