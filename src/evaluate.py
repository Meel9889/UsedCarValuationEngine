"""Test-set evaluation and diagnostic plots."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")  # headless-safe on any OS, including Windows without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.utils import calculate_metrics

logger = logging.getLogger("used_car_valuation")


def evaluate_on_test(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
    y_pred = pipeline.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)
    logger.info("Test set metrics: %s", metrics)
    return metrics, y_pred


def plot_residuals(y_test: np.ndarray, y_pred: np.ndarray, output_path: Path) -> None:
    residuals = np.asarray(y_test) - np.asarray(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(y_pred, residuals, alpha=0.4, s=12)
    axes[0].axhline(0, color="red", linestyle="--")
    axes[0].set_xlabel("Predicted price")
    axes[0].set_ylabel("Residual")
    axes[0].set_title("Residuals vs Predicted")

    axes[1].scatter(y_test, y_pred, alpha=0.4, s=12)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    axes[1].plot(lims, lims, "r--")
    axes[1].set_xlabel("Actual price")
    axes[1].set_ylabel("Predicted price")
    axes[1].set_title("Actual vs Predicted")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_leaderboard(leaderboard: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    metrics = ["RMSE", "MAE", "MAPE", "R2"]
    for ax, metric in zip(axes.ravel(), metrics):
        ax.barh(leaderboard["Model"], leaderboard[metric])
        ax.set_title(metric)
        ax.invert_yaxis()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
