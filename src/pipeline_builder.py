"""
Builds ONE sklearn Pipeline containing preprocessing + model.

This is the fix for the original project's train/inference mismatch: because
the ColumnTransformer lives inside the same Pipeline object as the estimator,
saving `pipeline` with joblib and loading it later guarantees identical
preprocessing at inference time — there is no separate encoder/scaler state
that can drift out of sync with the model.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor


def build_preprocessor(categorical_cols: List[str], numerical_cols: List[str],
                        missing_value_strategy: str = "median") -> ColumnTransformer:
    if missing_value_strategy == "knn":
        num_imputer = KNNImputer(n_neighbors=5)
    elif missing_value_strategy == "mean":
        num_imputer = SimpleImputer(strategy="mean")
    else:
        num_imputer = SimpleImputer(strategy="median")

    numeric_pipeline = Pipeline([
        ("imputer", num_imputer),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numerical_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )


def get_model_registry(models_cfg: Dict, random_state: int = 42) -> Dict[str, Tuple[object, Dict]]:
    """Returns {model_name: (estimator, param_grid_for_the_'model__' prefix)}."""
    registry: Dict[str, Tuple[object, Dict]] = {}

    if models_cfg.get("linear_regression", {}).get("enabled"):
        registry["LinearRegression"] = (LinearRegression(), {})

    if models_cfg.get("ridge", {}).get("enabled"):
        registry["Ridge"] = (Ridge(random_state=random_state),
                              {"model__alpha": models_cfg["ridge"]["alpha"]})

    if models_cfg.get("lasso", {}).get("enabled"):
        registry["Lasso"] = (Lasso(random_state=random_state, max_iter=10_000),
                              {"model__alpha": models_cfg["lasso"]["alpha"]})

    if models_cfg.get("elastic_net", {}).get("enabled"):
        registry["ElasticNet"] = (ElasticNet(random_state=random_state, max_iter=10_000), {
            "model__alpha": models_cfg["elastic_net"]["alpha"],
            "model__l1_ratio": models_cfg["elastic_net"]["l1_ratio"],
        })

    if models_cfg.get("decision_tree", {}).get("enabled"):
        registry["DecisionTree"] = (DecisionTreeRegressor(random_state=random_state), {
            "model__max_depth": models_cfg["decision_tree"]["max_depth"],
            "model__min_samples_split": models_cfg["decision_tree"]["min_samples_split"],
        })

    if models_cfg.get("random_forest", {}).get("enabled"):
        registry["RandomForest"] = (RandomForestRegressor(random_state=random_state, n_jobs=-1), {
            "model__n_estimators": models_cfg["random_forest"]["n_estimators"],
            "model__max_depth": models_cfg["random_forest"]["max_depth"],
            "model__min_samples_split": models_cfg["random_forest"]["min_samples_split"],
        })

    if models_cfg.get("xgboost", {}).get("enabled"):
        try:
            from xgboost import XGBRegressor
            registry["XGBoost"] = (XGBRegressor(random_state=random_state, n_jobs=-1, verbosity=0), {
                "model__n_estimators": models_cfg["xgboost"]["n_estimators"],
                "model__max_depth": models_cfg["xgboost"]["max_depth"],
                "model__learning_rate": models_cfg["xgboost"]["learning_rate"],
            })
        except ImportError:
            pass  # xgboost not installed — skip gracefully rather than crash the whole run

    if models_cfg.get("lightgbm", {}).get("enabled"):
        try:
            from lightgbm import LGBMRegressor
            registry["LightGBM"] = (LGBMRegressor(random_state=random_state, verbose=-1), {
                "model__n_estimators": models_cfg["lightgbm"]["n_estimators"],
                "model__num_leaves": models_cfg["lightgbm"]["num_leaves"],
                "model__learning_rate": models_cfg["lightgbm"]["learning_rate"],
            })
        except ImportError:
            pass

    if models_cfg.get("catboost", {}).get("enabled"):
        try:
            from catboost import CatBoostRegressor
            registry["CatBoost"] = (CatBoostRegressor(random_state=random_state, verbose=False), {
                "model__iterations": models_cfg["catboost"]["iterations"],
                "model__depth": models_cfg["catboost"]["depth"],
                "model__learning_rate": models_cfg["catboost"]["learning_rate"],
            })
        except ImportError:
            pass

    return registry


def build_full_pipeline(estimator, categorical_cols: List[str], numerical_cols: List[str],
                         missing_value_strategy: str = "median") -> Pipeline:
    preprocessor = build_preprocessor(categorical_cols, numerical_cols, missing_value_strategy)
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])
