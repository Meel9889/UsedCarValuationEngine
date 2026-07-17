"""
Data cleaning and feature engineering — designed to avoid data leakage.

Design rule enforced throughout this file:
  - `basic_clean()` only does *validity* filtering (physically impossible
    values). It uses no fitted statistics, so it's safe to run before the
    train/val/test split.
  - `FeatureEngineer` computes anything that depends on the *distribution*
    of the dataset (brand frequency, outlier bounds) via fit()/transform(),
    exactly like an sklearn transformer: fit on train only, transform on
    everything. This is what prevents validation/test information leaking
    into training-time statistics.
  - Nothing in this file is ever computed FROM the target column. The
    original project's `price_per_km` and `depreciation_rate` features
    divided the target by other columns — that's target leakage, and has
    been removed entirely.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

logger = logging.getLogger("used_car_valuation")

CURRENT_YEAR = 2026  # update yearly if you care about exact vehicle_age

BRAND_RELIABILITY = {
    "Maruti": 9.0, "Hyundai": 8.5, "Honda": 8.8, "Toyota": 9.2,
    "Mahindra": 7.8, "Tata": 7.5, "Ford": 7.2, "Volkswagen": 7.0,
    "Renault": 6.8, "Nissan": 7.0, "Chevrolet": 6.5, "Skoda": 7.2,
    "Bmw": 8.0, "Mercedes-Benz": 8.2, "Audi": 8.0, "Jaguar": 7.5,
    "Land": 7.8, "Kia": 8.0, "Mg": 7.5, "Datsun": 6.5, "Volvo": 7.8,
    "Isuzu": 7.0, "Jeep": 7.2, "Fiat": 6.5, "Force": 6.0, "Ambassador": 5.5,
    "Opelcorsa": 6.0, "Daewoo": 6.0,
}
LUXURY_BRANDS = {"Bmw", "Mercedes-Benz", "Audi", "Jaguar", "Land", "Volvo", "Porsche"}


def _extract_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce")


def basic_clean(df: pd.DataFrame, target: str = "selling_price") -> pd.DataFrame:
    """Validity filtering only — no fitted statistics, safe pre-split."""
    df = df.copy()

    for col in ("mileage", "engine", "max_power"):
        if col in df.columns and df[col].dtype == object:
            df[col] = _extract_numeric(df[col])

    # NOTE: these filters only drop rows with a value that is PRESENT and
    # invalid. A missing value (NaN) is left in place for the imputer to
    # handle downstream — dropping on NaN here would silently discard every
    # row from any source file that doesn't have that particular column
    # (e.g. the classic 'car data.csv' has no 'mileage'/'engine' columns at
    # all after merging with a richer schema).
    if "year" in df.columns:
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
        valid_year = df["year"].between(1980, CURRENT_YEAR + 1) | df["year"].isna()
        df = df[valid_year]

    if "km_driven" in df.columns:
        df["km_driven"] = pd.to_numeric(df["km_driven"], errors="coerce")
        valid_km = df["km_driven"].between(0, 2_000_000) | df["km_driven"].isna()
        df = df[valid_km]

    if target in df.columns:
        df[target] = pd.to_numeric(df[target], errors="coerce")
        df = df[df[target] > 0]

    for col in ("fuel", "transmission", "owner", "seller_type"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()

    df = df.drop_duplicates()
    df = df.dropna(subset=[target]) if target in df.columns else df
    logger.info("basic_clean: %d rows remain", len(df))
    return df.reset_index(drop=True)


class FeatureEngineer:
    """
    Stateful, sklearn-style transformer: call fit_transform() on the training
    split, then transform() on validation/test so no distributional
    statistic (like brand frequency) is computed using rows the model isn't
    allowed to see yet.
    """

    def __init__(self, target: str = "selling_price"):
        self.target = target
        self._brand_freq: Optional[pd.Series] = None
        self._global_mode_brand: Optional[str] = None
        self.created_features = [
            "vehicle_age", "ownership_score", "brand_reliability_score",
            "is_luxury_brand", "market_demand_score", "age_km_interaction",
            "power_density",
        ]

    def _deterministic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Features that are a pure function of a single row — safe to
        compute at fit OR transform time, identically."""
        df = df.copy()

        if "year" in df.columns:
            df["vehicle_age"] = (CURRENT_YEAR - df["year"]).clip(lower=0, upper=60)

        if "owner" in df.columns:
            owner_map = {
                "First Owner": 1, "Second Owner": 2, "Third Owner": 3,
                "Fourth & Above Owner": 4, "Test Drive Car": 0,
            }
            owner_numeric = df["owner"].map(owner_map)
            owner_numeric = owner_numeric.fillna(owner_numeric.median() if owner_numeric.notna().any() else 1)
            df["ownership_score"] = 1 / (1 + owner_numeric)

        if "brand" in df.columns:
            df["brand_reliability_score"] = df["brand"].map(BRAND_RELIABILITY).fillna(7.0)
            df["is_luxury_brand"] = df["brand"].isin(LUXURY_BRANDS).astype(int)

        if "vehicle_age" in df.columns and "km_driven" in df.columns:
            df["age_km_interaction"] = df["vehicle_age"] * np.log1p(df["km_driven"].fillna(0))

        if "engine" in df.columns and "max_power" in df.columns:
            df["power_density"] = df["max_power"] / (df["engine"].replace(0, np.nan) + 1)

        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._deterministic_features(df)
        if "brand" in df.columns:
            self._brand_freq = df["brand"].value_counts(normalize=True)
            self._global_mode_brand = df["brand"].mode().iloc[0] if not df["brand"].mode().empty else None
            df["market_demand_score"] = df["brand"].map(self._brand_freq).fillna(self._brand_freq.min())
        logger.info("FeatureEngineer.fit_transform: created %s", self.created_features)
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._deterministic_features(df)
        if "brand" in df.columns:
            if self._brand_freq is None:
                raise RuntimeError("FeatureEngineer.transform called before fit_transform")
            fallback = self._brand_freq.min()
            df["market_demand_score"] = df["brand"].map(self._brand_freq).fillna(fallback)
        return df


def fit_outlier_filter(df: pd.DataFrame, feature_cols: list, method: str, contamination: float):
    """
    Fit an outlier detector on TRAINING rows only, and return a boolean mask
    to drop rows from the training set. Never applied to val/test — you
    don't get to delete inconvenient rows from data you're supposed to be
    evaluated on.
    """
    numeric = df[feature_cols].select_dtypes(include=[np.number]).fillna(0)
    if method == "none" or numeric.empty:
        return pd.Series(True, index=df.index)

    if method == "iqr":
        mask = pd.Series(True, index=df.index)
        for col in numeric.columns:
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            mask &= df[col].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        return mask

    if method == "zscore":
        z = (numeric - numeric.mean()) / numeric.std(ddof=0).replace(0, 1)
        return (z.abs() <= 3).all(axis=1)

    # default: isolation_forest
    iso = IsolationForest(contamination=contamination, random_state=42)
    preds = iso.fit_predict(numeric)
    return pd.Series(preds == 1, index=df.index)
