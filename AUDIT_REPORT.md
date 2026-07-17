# Engineering Audit — Used Car Valuation Engine
Audited against: Windows 11 / VS Code / Python 3.13.1 / local dataset only

This report covers the ChatGPT-generated project you pasted. Rather than patch
it file-by-file, I rebuilt it clean (see project tree in this same delivery) —
but every bug below is real, was actually present in the pasted code, and maps
to a fix in the rebuilt version. References are to the **original** file names.

---

## 1. CRITICAL — Target leakage in feature engineering
**File:** `src/feature_engineering.py`, `create_features()`

```python
df['price_per_km'] = df[self.target] / (df['km_driven'] + 1)
df['depreciation_rate'] = df[self.target] / (df['vehicle_age'] + 1)
```

These two "features" are computed **directly from the label you're trying to
predict**. If they survive into `X_train`/`X_test` (and nothing in the
pipeline ever drops them), every model reports near-perfect R² in dev and
then falls apart on any real, unseen car — because in production you don't
know `selling_price` yet, which is the whole point of the model.

**Fix:** deleted both features entirely in the rebuild. Depreciation is
instead expressed as `vehicle_age` + `age_km_interaction`, which use only
inputs, never the target.

---

## 2. CRITICAL — Feature engineering happens before train/test split, using global statistics
**File:** `scripts/run_training.py`, Step 2–4

`clean_data()` caps `selling_price` at the 99.5th percentile and
`market_demand_score` (brand frequency) is computed **before** `split_data()`
runs. Both leak information from the validation/test rows into
"training-time" statistics — a subtler leak than #1, but still invalid for a
serious eval number.

**Fix (rebuild):** the pipeline now splits raw data *first*. Any statistic
that depends on the distribution of rows (percentile caps, brand-frequency
scores, outlier detector, imputer, encoder, scaler) is `fit()` only on the
training split and `transform()`-only on val/test.

---

## 3. CRITICAL — Train/inference preprocessing mismatch
**Files:** `src/train.py`, `src/predict.py`, `app/streamlit_app.py`

Training does: KNN-impute → label-encode categoricals → `StandardScaler` →
fit model — and stores the fitted `LabelEncoder`s/`scaler` only as attributes
on a `DataPreprocessor` instance that **is never saved**.

`InferencePipeline` in `predict.py` loads only the raw model `.joblib` and
calls `self.model.predict(X)` directly on whatever `DataFrame` it's given.

The Streamlit app builds `input_data` with **raw strings** like
`fuel="Petrol"` and never encodes or scales it before calling `predict()`.
Since the model was trained on encoded/scaled numeric arrays, this either
throws (`could not convert string to float`) or, if the model is a
tree-based one that tolerates the raw category, silently uses inputs on the
wrong scale. Either way the served predictions are wrong.

**Fix (rebuild):** replaced the three loosely-coupled classes with a single
`sklearn.pipeline.Pipeline` (`ColumnTransformer` + estimator). One object is
fit end-to-end, one object is saved (`models/best_pipeline.joblib`), and the
exact same object is loaded for both batch prediction and the Streamlit app.
There is no longer any way for train-time and inference-time preprocessing to
drift apart.

---

## 4. CRITICAL — Kaggle/Colab-only data path
**File:** `src/data_ingestion.py`, `download_kaggle_dataset()`

Calls `subprocess.run("kaggle datasets download ...")` and expects
`/root/.kaggle/kaggle.json`. `configs/config.yaml` hardcodes
`paths.base_dir: "/content/UsedCarValuationEngine"` (a Colab-only path that
doesn't exist on Windows). `scripts/setup_colab.py` calls
`from google.colab import drive` at import time — this raises
`ModuleNotFoundError` immediately on any non-Colab machine.

**Fix (rebuild):** all Kaggle/Colab code removed. `data_ingestion.py` now
just globs `data/raw/*.csv`, so it works with exactly the files you already
have: `car data.csv`, `car details v4.csv`, `Car details v3.csv`,
`CAR DETAILS FROM CAR DEKHO.csv`. `setup_colab.py` deleted — not needed
locally.

---

## 5. HIGH — Hardcoded/non-portable paths
**Files:** `configs/config.yaml`, most of `src/*.py`

`base_dir` is a hardcoded POSIX path. Every module builds paths with
`os.path.join(config["paths"]["base_dir"], ...)`, so the entire project is
unusable outside Colab without editing multiple files.

**Fix (rebuild):** `src/utils.py::project_root()` resolves the repo root via
`Path(__file__).resolve().parents[1]` — works from any drive, any OS, any
working directory the script is launched from (VS Code "Run", terminal
`cd`'d somewhere else, etc.). No path is hardcoded anywhere.

---

## 6. HIGH — Multiple datasets with incompatible schemas silently mis-merged
**File:** `src/data_ingestion.py`, `_harmonize_and_merge()`

Merges by **intersecting** column names across files, then `pd.concat`. If
the "CarDekho" file uses `name/year/selling_price/km_driven/fuel/...` and the
"v4" file uses `brand/model/year/selling_price/km_driven/engine/mileage/...`,
the intersection is small, and the code silently falls back to "use only the
first dataset" if fewer than 3 common columns are found — no warning is
surfaced to the person running training, so you can lose most of your data
without knowing it.

**Fix (rebuild):** column names are standardized once (case, spacing, known
aliases like `mileage(km/ltr/kg)` → `mileage`), then the data is combined
with an **outer** union of columns (missing values become `NaN` and go
through the normal imputer) instead of silently dropping files. A row count
per source file is logged so you can see exactly how much each file
contributed.

---

## 7. MEDIUM — MLflow: relative sqlite URI breaks depending on run location
**File:** `src/train.py`

```python
mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])  # "sqlite:///mlflow.db"
```
A relative sqlite URI resolves relative to the **current working directory**,
not the project root. Run the script from VS Code's "Run Python File" vs. a
terminal `cd`'d into `scripts/` and you get two different, disconnected
`mlflow.db` files.

**Fix (rebuild):** tracking URI is built from an absolute path:
`f"sqlite:///{(project_root()/'mlruns.db').as_posix()}"`.

---

## 8. MEDIUM — Streamlit loads config with a bare relative path
**File:** `app/streamlit_app.py`

```python
config = load_config("configs/config.yaml")
```
Only works if Streamlit happens to be launched with the project root as CWD.
`streamlit run app/streamlit_app.py` from inside `app/` breaks it.

**Fix (rebuild):** resolved via `project_root() / "configs" / "config.yaml"`.

---

## 9. MEDIUM — GenAI assistant drags in a fragile, heavy stack for local Windows
**File:** `src/genai_assistant.py`

`langchain==0.0.292` is a year-old pre-1.0 API that has since had breaking
import-path changes (`langchain.llms`, `langchain.vectorstores` were moved/
deprecated); `faiss-cpu` frequently lacks prebuilt Windows wheels for newer
Python versions and needs a C++ build toolchain; `torch` + `transformers`
pull gigabytes of dependencies just to run a `flan-t5-small` CPU pipeline.
On Python 3.13 specifically, several of these pins simply have no published
wheel yet, so `pip install -r requirements.txt` fails outright.

**Fix (rebuild):** replaced with a small TF‑IDF + cosine-similarity retriever
(`scikit-learn` only, already a dependency) that answers "why this price"
questions from the same vehicle records — no torch, no langchain, no FAISS.
This is a deliberate scope cut for reliability; if you want an actual LLM in
the loop later, the retriever's `retrieve(question)` method already returns
the exact context you'd hand to a model.

---

## 10. LOW — Version pins in `requirements.txt` predate Python 3.13
`numpy==1.24.3`, `scikit-learn==1.3.0`, `pandas==2.0.3` and others don't have
Python 3.13 wheels — `pip install` fails at resolution. See
`requirements.txt` in this delivery for corrected, unpinned-minimum versions
that install cleanly on 3.13.

---

## Execution trace of the rebuilt `scripts/run_training.py`
1. `utils.project_root()` — resolves repo root from file location.
2. `utils.load_config()` — reads `configs/config.yaml`.
3. `data_ingestion.load_raw_dataset()` — globs `data/raw/*.csv`, standardizes
   columns, outer-merges, logs per-file row counts.
4. `data_prep.basic_clean()` — validity filtering only (no statistics fit
   here): parses numeric strings, drops physically-impossible rows.
5. `train_test_split` (raw, before any fitted statistic) → train/val/test.
6. `data_prep.FeatureEngineer` — fit on train (brand frequency, reliability
   map, etc.), transform on val/test. No target-derived features exist.
7. `pipeline_builder.build_pipeline()` — `ColumnTransformer`
   (imputer+encoder for categoricals, imputer+scaler for numerics) + a
   regressor, wrapped in one `sklearn.Pipeline`.
8. `train.py` — `RandomizedSearchCV`/`Optuna` per model, evaluated on val,
   logged to MLflow, leaderboard built.
9. Best pipeline refit on train+val, evaluated once on held-out test,
   saved whole as `models/best_pipeline.joblib`.
10. `explainability.py` — SHAP on the fitted estimator step using the
    transformed test features.
11. `genai_assistant.py` — TF-IDF index built over the cleaned records,
    saved to `models/tfidf_index.joblib`.
