"""
Cross-platform utilities: path resolution, config loading, logging, metrics.

Every path in this project is derived from project_root(), which is computed
from this file's own location. That means the project works identically
whether you run it from VS Code's "Run Python File" button, a terminal
`cd`'d into scripts/, PowerShell, or a different drive letter on Windows.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def project_root() -> Path:
    """Absolute path to the project root (parent of src/)."""
    return Path(__file__).resolve().parents[1]


def data_raw_dir() -> Path:
    p = project_root() / "data" / "raw"
    p.mkdir(parents=True, exist_ok=True)
    return p


def data_processed_dir() -> Path:
    p = project_root() / "data" / "processed"
    p.mkdir(parents=True, exist_ok=True)
    return p


def models_dir() -> Path:
    p = project_root() / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def reports_dir() -> Path:
    p = project_root() / "reports"
    (p / "figures").mkdir(parents=True, exist_ok=True)
    (p / "metrics").mkdir(parents=True, exist_ok=True)
    return p


def config_path() -> Path:
    return project_root() / "configs" / "config.yaml"


def load_config(path: Path | None = None) -> Dict[str, Any]:
    path = path or config_path()
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def mlflow_tracking_uri() -> str:
    """Absolute sqlite URI — independent of the current working directory."""
    db_path = project_root() / "mlruns.db"
    return f"sqlite:///{db_path.as_posix()}"


def setup_logging(name: str = "used_car_valuation") -> logging.Logger:
    log_path = reports_dir() / f"{name}.log"
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # avoid duplicate handlers on repeated calls
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    denom = np.where(y_true == 0, 1e-6, y_true)
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)
    r2 = float(r2_score(y_true, y_pred))
    return {"RMSE": round(rmse, 4), "MAE": round(mae, 4), "MAPE": round(mape, 4), "R2": round(r2, 4)}


def save_json(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
