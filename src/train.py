"""
Trains every enabled model (as a full preprocessing+model Pipeline), tunes
hyperparameters, tracks runs in MLflow, and returns a leaderboard plus the
single best fitted Pipeline.
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from src.pipeline_builder import build_full_pipeline, get_model_registry
from src.utils import calculate_metrics, mlflow_tracking_uri

logger = logging.getLogger("used_car_valuation")


def _param_space_size(param_grid: Dict) -> int:
    size = 1
    for v in param_grid.values():
        size *= max(len(v), 1)
    return size


def _tune(pipeline: Pipeline, param_grid: Dict, X_train, y_train, cfg: Dict):
    method = cfg["hyperparameter_tuning"]["method"]
    cv = cfg["hyperparameter_tuning"]["cv"]
    scoring = cfg["hyperparameter_tuning"]["scoring"]

    if not param_grid:
        pipeline.fit(X_train, y_train)
        return pipeline, {}

    if method == "grid_search":
        search = GridSearchCV(pipeline, param_grid, cv=cv, scoring=scoring, n_jobs=-1)
    else:  # randomized_search (default) — also used as the fallback for "optuna" to avoid an extra dependency
        n_iter = min(cfg["hyperparameter_tuning"]["n_iter"], _param_space_size(param_grid))
        search = RandomizedSearchCV(pipeline, param_grid, n_iter=n_iter, cv=cv,
                                     scoring=scoring, n_jobs=-1, random_state=42)

    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


class ModelTrainer:
    def __init__(self, config: Dict, categorical_cols: List[str], numerical_cols: List[str]):
        self.config = config
        self.categorical_cols = categorical_cols
        self.numerical_cols = numerical_cols
        self.fitted: Dict[str, Pipeline] = {}
        self.results: Dict[str, Dict] = {}
        self.mlflow_enabled = config.get("mlflow", {}).get("enabled", True)

        if self.mlflow_enabled:
            try:
                import mlflow
                mlflow.set_tracking_uri(mlflow_tracking_uri())
                mlflow.set_experiment(config["mlflow"]["experiment_name"])
                self._mlflow = mlflow
            except Exception as e:  # pragma: no cover
                logger.warning("MLflow unavailable (%s) — continuing without experiment tracking.", e)
                self.mlflow_enabled = False
                self._mlflow = None
        else:
            self._mlflow = None

    def train_all(self, X_train: pd.DataFrame, y_train: pd.Series,
                  X_val: pd.DataFrame, y_val: pd.Series) -> pd.DataFrame:
        registry = get_model_registry(self.config["models"], self.config["project"]["random_state"])
        if not registry:
            raise RuntimeError("No models are enabled in config.yaml, or none of their packages are installed.")

        leaderboard_rows = []

        for name, (estimator, param_grid) in registry.items():
            logger.info("Training %s ...", name)
            start = time.time()
            pipeline = build_full_pipeline(
                estimator, self.categorical_cols, self.numerical_cols,
                self.config["preprocessing"]["missing_value_strategy"],
            )

            try:
                best_pipeline, best_params = _tune(pipeline, param_grid, X_train, y_train, self.config)
            except Exception as e:
                logger.error("Training failed for %s: %s", name, e)
                continue

            y_pred = best_pipeline.predict(X_val)
            metrics = calculate_metrics(y_val, y_pred)
            elapsed = round(time.time() - start, 2)

            self.fitted[name] = best_pipeline
            self.results[name] = {"metrics": metrics, "best_params": best_params, "train_time": elapsed}

            if self.mlflow_enabled:
                with self._mlflow.start_run(run_name=name):
                    self._mlflow.log_params({k: str(v) for k, v in best_params.items()})
                    self._mlflow.log_metrics(metrics)
                    self._mlflow.log_metric("train_time_seconds", elapsed)

            leaderboard_rows.append({"Model": name, **metrics, "Train_Time_s": elapsed})
            logger.info("%s -> RMSE=%.2f R2=%.3f (%.1fs)", name, metrics["RMSE"], metrics["R2"], elapsed)

        leaderboard = pd.DataFrame(leaderboard_rows).sort_values("RMSE").reset_index(drop=True)
        return leaderboard

    def best_model_name(self, leaderboard: pd.DataFrame) -> str:
        return leaderboard.iloc[0]["Model"]

    def get_pipeline(self, name: str) -> Pipeline:
        return self.fitted[name]

    def save_pipeline(self, pipeline: Pipeline, path) -> None:
        dump(pipeline, path)
        logger.info("Saved pipeline to %s", path)
