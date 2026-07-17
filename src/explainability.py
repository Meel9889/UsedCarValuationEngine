"""
SHAP explainability for the fitted Pipeline.

Because preprocessing + model live in one Pipeline, we can't hand raw SHAP a
DataFrame of mixed types — we transform through the `preprocessor` step first
and explain the `model` step alone, using the transformer's own feature
names so plots are labeled meaningfully rather than "feature_0", "feature_1".
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

logger = logging.getLogger("used_car_valuation")


def compute_shap_summary(pipeline: Pipeline, X: pd.DataFrame, output_path: Path,
                          sample_size: int = 300) -> Optional[np.ndarray]:
    try:
        import shap
    except ImportError:
        logger.warning("shap is not installed — skipping explainability step.")
        return None

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    X_sample = X.sample(min(sample_size, len(X)), random_state=42) if len(X) > sample_size else X
    X_transformed = preprocessor.transform(X_sample)
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = [f"feature_{i}" for i in range(X_transformed.shape[1])]

    X_transformed_df = pd.DataFrame(X_transformed, columns=feature_names)

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_transformed_df)
    except Exception:
        # Non-tree models (linear, etc.) — KernelExplainer is much slower, so
        # cap the background sample hard.
        background = shap.sample(X_transformed_df, min(50, len(X_transformed_df)))
        explainer = shap.KernelExplainer(model.predict, background)
        shap_values = explainer.shap_values(X_transformed_df, nsamples=100)

    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_transformed_df, show=False)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("SHAP summary saved to %s", output_path)
    return shap_values
