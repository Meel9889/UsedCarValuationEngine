"""
End-to-end training pipeline.

Run from the project root (or anywhere — paths are resolved from this file's
location, not from the current working directory):

    python scripts/run_training.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make `src` importable regardless of where this script is launched from.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.model_selection import train_test_split

from src.data_ingestion import load_raw_dataset, validate_schema
from src.data_prep import FeatureEngineer, basic_clean, fit_outlier_filter
from src.evaluate import evaluate_on_test, plot_leaderboard, plot_residuals
from src.explainability import compute_shap_summary
from src.genai_assistant import VehicleQAAssistant
from src.pipeline_builder import build_full_pipeline
from src.train import ModelTrainer
from src.utils import (data_processed_dir, load_config, models_dir,
                        reports_dir, save_json, setup_logging)
from joblib import dump


def main() -> None:
    logger = setup_logging()
    config = load_config()
    target = config["features"]["target"]
    random_state = config["project"]["random_state"]

    # ---- 1. Ingest -------------------------------------------------------
    logger.info("STEP 1: Data ingestion")
    df = load_raw_dataset(config["dataset"]["raw_files"])
    report = validate_schema(df, target)
    logger.info("Schema validation: %s", report)
    if not report["has_target"]:
        raise RuntimeError(
            f"Target column '{target}' not found after loading data/raw/*.csv. "
            f"Columns present: {list(df.columns)}"
        )

    # ---- 2. Basic (validity-only) cleaning, THEN split --------------------
    logger.info("STEP 2: Cleaning + split (feature stats fit AFTER split to avoid leakage)")
    df = basic_clean(df, target)

    train_df, temp_df = train_test_split(df, test_size=(1 - 0.7), random_state=random_state)
    val_frac_of_temp = config["preprocessing"]["validation_size"] / (
        config["preprocessing"]["validation_size"] + config["preprocessing"]["test_size"]
    )
    val_df, test_df = train_test_split(temp_df, test_size=(1 - val_frac_of_temp), random_state=random_state)
    logger.info("Split sizes -> train=%d val=%d test=%d", len(train_df), len(val_df), len(test_df))

    # ---- 3. Feature engineering: fit on train, transform on val/test ------
    logger.info("STEP 3: Feature engineering (fit on train only)")
    fe = FeatureEngineer(target)
    train_df = fe.fit_transform(train_df)
    val_df = fe.transform(val_df)
    test_df = fe.transform(test_df)

    # ---- 4. Outlier removal — fit + drop on TRAIN ONLY ---------------------
    logger.info("STEP 4: Outlier filtering (train rows only)")
    numeric_cols = [c for c in config["features"]["numerical"] if c in train_df.columns]
    mask = fit_outlier_filter(
        train_df, numeric_cols,
        config["preprocessing"]["outlier_method"],
        config["preprocessing"]["outlier_contamination"],
    )
    logger.info("Dropping %d outlier rows from training set", (~mask).sum())
    train_df = train_df[mask]

    processed_dir = data_processed_dir()
    train_df.to_csv(processed_dir / "train.csv", index=False)
    val_df.to_csv(processed_dir / "val.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)

    categorical_cols = [c for c in config["features"]["categorical"] if c in train_df.columns]
    numerical_cols = [c for c in config["features"]["numerical"] if c in train_df.columns]
    feature_cols = categorical_cols + numerical_cols

    X_train, y_train = train_df[feature_cols], train_df[target]
    X_val, y_val = val_df[feature_cols], val_df[target]
    X_test, y_test = test_df[feature_cols], test_df[target]

    # ---- 5. Train + tune all models ---------------------------------------
    logger.info("STEP 5: Model training")
    trainer = ModelTrainer(config, categorical_cols, numerical_cols)
    leaderboard = trainer.train_all(X_train, y_train, X_val, y_val)
    logger.info("Leaderboard:\n%s", leaderboard.to_string(index=False))

    reports = reports_dir()
    leaderboard.to_csv(reports / "metrics" / "leaderboard.csv", index=False)
    plot_leaderboard(leaderboard, reports / "figures" / "model_comparison.png")

    if leaderboard.empty:
        raise RuntimeError("No model trained successfully — check the log above for per-model errors.")

    best_name = trainer.best_model_name(leaderboard)
    best_pipeline = trainer.get_pipeline(best_name)
    logger.info("Best model: %s", best_name)

    # Refit best pipeline on train+val before the final, one-shot test evaluation.
    import pandas as pd
    X_trainval = pd.concat([X_train, X_val])
    y_trainval = pd.concat([y_train, y_val])
    best_pipeline.fit(X_trainval, y_trainval)

    # ---- 6. Final test evaluation ------------------------------------------
    logger.info("STEP 6: Final held-out test evaluation")
    metrics, y_pred = evaluate_on_test(best_pipeline, X_test, y_test)
    save_json({"best_model": best_name, "test_metrics": metrics}, reports / "metrics" / "final_test_metrics.json")
    plot_residuals(y_test.values, y_pred, reports / "figures" / "residuals.png")

    model_out = models_dir() / "best_pipeline.joblib"
    trainer.save_pipeline(best_pipeline, model_out)
    save_json({"best_model": best_name, "feature_cols": feature_cols,
               "categorical_cols": categorical_cols, "numerical_cols": numerical_cols},
              models_dir() / "pipeline_metadata.json")

    # Persist the FITTED FeatureEngineer (holds brand-frequency stats learned
    # from the training split) so the Streamlit app derives vehicle_age,
    # market_demand_score, etc. identically at inference time instead of
    # recomputing them from scratch on a single unseen row.
    dump(fe, models_dir() / "feature_engineer.joblib")

    # ---- 7. Explainability --------------------------------------------------
    logger.info("STEP 7: SHAP explainability")
    compute_shap_summary(best_pipeline, X_test, reports / "figures" / "shap_summary.png")

    # ---- 8. Lightweight QA assistant ----------------------------------------
    if config.get("genai_assistant", {}).get("enabled", True):
        logger.info("STEP 8: Building retrieval assistant")
        assistant = VehicleQAAssistant(target, config["genai_assistant"]["top_k"])
        assistant.fit(pd.concat([train_df, val_df]))
        assistant.save(models_dir() / "qa_assistant.joblib")

    logger.info("DONE. Best model=%s | Test metrics=%s", best_name, metrics)
    logger.info("Pipeline saved to: %s", model_out)


if __name__ == "__main__":
    main()
