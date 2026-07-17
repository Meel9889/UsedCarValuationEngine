"""
Streamlit UI for the Used Car Valuation Engine.

Run from the project root:
    streamlit run app/streamlit_app.py

(Works regardless of the terminal's current directory — every path is
resolved relative to this file's location, not the CWD.)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src.genai_assistant import VehicleQAAssistant
from src.predict import ValuationPipeline
from src.utils import load_config, load_json, models_dir

st.set_page_config(page_title="Used Car Valuation Engine", page_icon="🚗", layout="wide")


@st.cache_resource
def load_resources():
    config = load_config()
    meta = load_json(models_dir() / "pipeline_metadata.json")
    pipeline = ValuationPipeline(
        models_dir() / "best_pipeline.joblib",
        models_dir() / "feature_engineer.joblib",
    )
    assistant_path = models_dir() / "qa_assistant.joblib"
    assistant = VehicleQAAssistant.load(assistant_path) if assistant_path.exists() else None
    return config, meta, pipeline, assistant


def main():
    st.title("🚗 Used Car Valuation Engine")
    st.caption("Enter vehicle details in the sidebar to get a predicted market price.")

    try:
        config, meta, pipeline, assistant = load_resources()
    except FileNotFoundError as e:
        st.error(str(e))
        st.info("Train a model first: `python scripts/run_training.py`")
        return

    target = config["features"]["target"]

    st.sidebar.header("Vehicle details")
    brand = st.sidebar.text_input("Brand", value="Maruti")
    year = st.sidebar.number_input("Year of manufacture", min_value=1990, max_value=2027, value=2018)
    km_driven = st.sidebar.number_input("Kilometers driven", min_value=0, max_value=500_000, value=45_000, step=1000)
    fuel = st.sidebar.selectbox("Fuel type", ["Petrol", "Diesel", "Cng", "Lpg", "Electric"])
    transmission = st.sidebar.selectbox("Transmission", ["Manual", "Automatic"])
    owner = st.sidebar.selectbox(
        "Ownership", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner"]
    )
    seller_type = st.sidebar.selectbox("Seller type", ["Individual", "Dealer", "Trustmark Dealer"])
    mileage = st.sidebar.number_input("Mileage (kmpl)", min_value=0.0, max_value=100.0, value=18.0)
    engine = st.sidebar.number_input("Engine (CC)", min_value=600, max_value=6000, value=1200)
    max_power = st.sidebar.number_input("Max power (bhp)", min_value=20.0, max_value=600.0, value=80.0)
    seats = st.sidebar.number_input("Seats", min_value=2, max_value=10, value=5)

    raw_row = pd.DataFrame([{
        "brand": brand, "year": year, "km_driven": km_driven, "fuel": fuel,
        "transmission": transmission, "owner": owner, "seller_type": seller_type,
        "mileage": mileage, "engine": engine, "max_power": max_power, "seats": seats,
    }])

    if st.sidebar.button("Predict price", type="primary"):
        try:
            engineered_row = pipeline.prepare_raw_input(raw_row)
            feature_cols = meta["feature_cols"]
            missing = [c for c in feature_cols if c not in engineered_row.columns]
            for c in missing:
                engineered_row[c] = None  # pipeline's imputers handle this

            pred, lower, upper = pipeline.predict_with_interval(engineered_row[feature_cols])
            price, lo, hi = float(pred[0]), float(lower[0]), float(upper[0])

            col1, col2 = st.columns(2)
            col1.metric("Predicted price", f"₹{price:,.0f}")
            col2.metric("Approx. range", f"₹{lo:,.0f} – ₹{hi:,.0f}")
            st.caption(
                "Range is a heuristic band for ensemble models (or ±10% otherwise), "
                "not a calibrated statistical confidence interval."
            )
        except Exception as e:
            st.error(f"Prediction failed: {e}")

    st.divider()
    st.subheader("Ask about pricing")
    question = st.text_input("e.g. 'What do similar diesel Hyundai cars sell for?'")
    if question:
        if assistant is None:
            st.info("No QA assistant found — retrain with `genai_assistant.enabled: true` in config.yaml.")
        else:
            st.write(assistant.answer(question))


if __name__ == "__main__":
    main()
