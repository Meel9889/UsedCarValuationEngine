"""
Data ingestion — loads whatever CSVs already exist in data/raw/.

No network calls, no Kaggle CLI, no Colab assumptions. This module only
reads files that are physically present on disk.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.utils import data_raw_dir

logger = logging.getLogger("used_car_valuation")

# Maps messy real-world column names -> our canonical schema.
COLUMN_ALIASES = {
    "selling_price": "selling_price",
    "sellingprice": "selling_price",
    "sell_price": "selling_price",
    "price": "selling_price",
    "km_driven": "km_driven",
    "kmdriven": "km_driven",
    "kms_driven": "km_driven",       # classic Kaggle "car data.csv"
    "km's_driven": "km_driven",
    "mileage(km/ltr/kg)": "mileage",
    "mileage": "mileage",
    "engine(cc)": "engine",
    "engine": "engine",
    "max_power(bhp)": "max_power",
    "max_power": "max_power",
    "power": "max_power",
    "seats": "seats",
    "year": "year",
    "fuel": "fuel",
    "fuel_type": "fuel",             # classic Kaggle "car data.csv"
    "transmission": "transmission",
    "owner": "owner",
    "seller_type": "seller_type",
    "name": "name",
    "car_name": "name",              # classic Kaggle "car data.csv"
    "brand": "brand",
    "model": "model",
    "torque": "torque",
    "present_price": "present_price",
}

# Some source files encode 'owner' as an integer count (0,1,2,3...) instead
# of the string labels ("First Owner", ...) used elsewhere. Both are valid
# 'owner' data -- the OneHotEncoder in the pipeline treats each distinct
# value as its own category either way, so mixed encodings don't break
# training, but normalizing them here keeps categories human-readable and
# consistent across every source file.
OWNER_INT_TO_LABEL = {
    0: "First Owner", 1: "Second Owner", 2: "Third Owner", 3: "Fourth & Above Owner",
}


def _normalize_owner(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "owner" in df.columns:
        numeric_owner = pd.to_numeric(df["owner"], errors="coerce")
        is_numeric_row = numeric_owner.notna()
        if is_numeric_row.any():
            mapped = numeric_owner[is_numeric_row].clip(upper=3).map(OWNER_INT_TO_LABEL)
            df.loc[is_numeric_row, "owner"] = mapped
    return df


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    new_cols = []
    for c in df.columns:
        key = str(c).strip().lower().replace(" ", "_")
        new_cols.append(COLUMN_ALIASES.get(key, key))
    df.columns = new_cols
    # de-duplicate any resulting duplicate column names by keeping the first
    df = df.loc[:, ~df.columns.duplicated()]
    return df


def _derive_brand(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "brand" not in df.columns and "name" in df.columns:
        df["brand"] = df["name"].astype(str).str.strip().str.split().str[0].str.title()
    if "brand" in df.columns:
        df["brand"] = df["brand"].astype(str).str.strip().str.title()
    return df


def _normalize_price_units(df: pd.DataFrame, filename: str) -> pd.DataFrame:
    """
    Some CarDekho-style exports (notably the classic Kaggle 'car data.csv')
    quote `selling_price` in **lakhs** (e.g. 4.5 meaning Rs 4,50,000), while
    others (e.g. 'CAR DETAILS FROM CAR DEKHO.csv') quote it in plain rupees
    (e.g. 450000). Concatenating both without normalizing silently corrupts
    the target column - most rows would be off by a factor of 100,000. We
    detect the scale per source file using the median value and normalize
    everything to plain rupees.
    """
    df = df.copy()
    if "selling_price" not in df.columns:
        return df
    prices = pd.to_numeric(df["selling_price"], errors="coerce")
    median = prices.median(skipna=True)
    if pd.notna(median) and median < 1000:  # plausible only as lakhs, never as rupees
        logger.info(
            "%s: selling_price looks like it's in lakhs (median=%.2f) -- converting to rupees.",
            filename, median,
        )
        df["selling_price"] = prices * 100_000
    else:
        df["selling_price"] = prices
    return df


def load_raw_dataset(configured_files: List[str] | None = None) -> pd.DataFrame:
    """
    Load every configured CSV that actually exists in data/raw/, standardize
    columns, and combine them with an outer union (missing fields become NaN
    rather than silently dropping whichever file has fewer common columns).
    """
    raw_dir = data_raw_dir()
    candidates = configured_files or [p.name for p in raw_dir.glob("*.csv")]

    frames = []
    for filename in candidates:
        path = raw_dir / filename
        if not path.exists():
            logger.info("Skipping %s (not found in %s)", filename, raw_dir)
            continue
        try:
            df = pd.read_csv(path)
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="latin-1")
        df = _standardize_columns(df)
        df = _derive_brand(df)
        df = _normalize_price_units(df, filename)
        df = _normalize_owner(df)
        df["__source_file__"] = filename
        logger.info("Loaded %s: %d rows, %d columns", filename, len(df), df.shape[1])
        frames.append(df)

    if not frames:
        found = [p.name for p in raw_dir.glob("*.csv")]
        raise FileNotFoundError(
            f"No CSV files found in {raw_dir}. "
            f"Expected one of {candidates}. Files actually present: {found}"
        )

    combined = pd.concat(frames, ignore_index=True, sort=False)
    logger.info("Combined dataset: %d rows, %d columns from %d file(s)", *combined.shape, len(frames))
    return combined


def validate_schema(df: pd.DataFrame, target: str = "selling_price") -> Dict:
    report = {
        "total_rows": int(len(df)),
        "total_columns": int(df.shape[1]),
        "missing_percentage": (df.isnull().mean() * 100).round(2).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "has_target": target in df.columns,
    }
    if not report["has_target"]:
        logger.warning("Target column '%s' not found. Columns present: %s", target, list(df.columns))
    return report
