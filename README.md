# 🚗 Used Car Valuation Engine (local, Windows-ready build)

Rebuilt from an AI-generated Colab/Kaggle project into something that runs
entirely on your machine against the CSVs you already have. See
`AUDIT_REPORT.md` for the full list of bugs found in the original version
and how each one was fixed.

## Project layout

```
UsedCarValuationEngine/
├── data/raw/              <- put your CSVs here (already done)
├── data/processed/        <- train/val/test splits get written here
├── src/                    <- all pipeline code
├── configs/config.yaml     <- single source of truth for settings
├── models/                 <- best_pipeline.joblib + metadata get saved here
├── reports/                <- leaderboard, plots, logs
├── app/streamlit_app.py    <- interactive UI
├── scripts/run_training.py <- run this to train
└── requirements.txt
```

## 1. Setup (Windows + VS Code, PowerShell)

```powershell
cd "path\to\UsedCarValuationEngine"

# Create and activate a virtual environment
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1

# If PowerShell blocks the activation script:
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

python -m pip install --upgrade pip
pip install -r requirements.txt
```

In VS Code: `Ctrl+Shift+P` → "Python: Select Interpreter" → choose
`.venv\Scripts\python.exe`.

## 2. Confirm your data is where the code expects it

Put your CSVs directly in `data/raw/`. The loader in
`src/data_ingestion.py` automatically picks up any of these that exist —
you don't need all four:

- `car data.csv`
- `car details v4.csv`
- `Car details v3.csv`
- `CAR DETAILS FROM CAR DEKHO.csv`

No Kaggle account, API key, or internet access is required.

## 3. Train

```powershell
python scripts\run_training.py
```

This will:
1. Load and combine whichever CSVs are present.
2. Clean, split (train/val/test), engineer features **without leaking the
   target or test-set statistics** (see `AUDIT_REPORT.md` items 1–2).
3. Train every model enabled in `configs/config.yaml`, tune hyperparameters,
   and log runs to a local MLflow store (`mlruns.db` in the project root).
4. Pick the best model on validation RMSE, refit on train+val, evaluate once
   on the held-out test set.
5. Save **one** artifact — `models/best_pipeline.joblib` — containing both
   preprocessing and the model, so training and inference can never drift
   out of sync.
6. Save SHAP plots, a leaderboard, and a lightweight retrieval assistant.

Expect several minutes depending on how many models/tuning trials are
enabled — reduce `hyperparameter_tuning.n_iter` and `cv` in
`config.yaml` for a faster first run.

## 4. View MLflow experiments (optional)

```powershell
mlflow ui --backend-store-uri "sqlite:///mlruns.db"
```
Then open the printed local URL in a browser.

## 5. Launch the app

```powershell
streamlit run app\streamlit_app.py
```

## Notes on scope

- The GenAI "assistant" is a scikit-learn TF-IDF retriever, not an LLM. See
  `AUDIT_REPORT.md` item 9 for why the original torch/langchain/faiss stack
  was replaced — it's a reliability trade-off, and `retrieve()` in
  `src/genai_assistant.py` gives you the context you'd need to plug in a
  real LLM later if you want one.
- Confidence intervals in the Streamlit app are a heuristic (percentile
  spread across a random forest's trees, or ±10% for other models) — not a
  calibrated statistical interval. Said explicitly in the UI.
