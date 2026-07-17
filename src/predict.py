"""
Inference — loads the single saved Pipeline (preprocessing + model) and
predicts directly from a raw-feature DataFrame. Because preprocessing lives
inside the pipeline, callers never need to encode or scale anything
themselves; that used to be a source of train/inference mismatch bugs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from joblib import load
from sklearn.pipeline import Pipeline

from src.data_prep import FeatureEngineer  # noqa: F401  (needed for joblib to unpickle)


class ValuationPipeline:
    def __init__(self, model_path: Path, feature_engineer_path: Path | None = None):
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"No trained pipeline found at {model_path}. "
                f"Run `python scripts/run_training.py` first."
            )
        self.pipeline: Pipeline = load(model_path)
        self.feature_engineer: FeatureEngineer | None = (
            load(feature_engineer_path) if feature_engineer_path and Path(feature_engineer_path).exists() else None
        )

    def prepare_raw_input(self, raw_row: pd.DataFrame) -> pd.DataFrame:
        """Turn a single raw-field row (brand, year, km_driven, ...) into the
        full engineered feature row the pipeline expects, using the SAME
        fitted FeatureEngineer from training (so market_demand_score etc.
        use the training-time brand-frequency statistics, not stats computed
        from a single row)."""
        if self.feature_engineer is None:
            return raw_row
        return self.feature_engineer.transform(raw_row)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(X)

    def predict_with_interval(self, X: pd.DataFrame, confidence: float = 0.9) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Confidence interval via the ensemble's individual trees when
        available (RandomForest); otherwise a fixed +/-10% heuristic band,
        clearly not a statistically rigorous interval but useful as a UI cue.
        """
        preds = self.predict(X)
        model = self.pipeline.named_steps.get("model")

        if hasattr(model, "estimators_"):
            X_transformed = self.pipeline.named_steps["preprocessor"].transform(X)
            tree_preds = np.array([est.predict(X_transformed) for est in model.estimators_])
            lower_pct = (1 - confidence) / 2 * 100
            upper_pct = (1 + confidence) / 2 * 100
            lower = np.percentile(tree_preds, lower_pct, axis=0)
            upper = np.percentile(tree_preds, upper_pct, axis=0)
        else:
            margin = preds * 0.10
            lower, upper = preds - margin, preds + margin

        return preds, lower, upper
