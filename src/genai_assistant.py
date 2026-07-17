"""
Lightweight "ask about pricing" assistant.

The original project pulled in langchain + sentence-transformers + faiss-cpu
+ transformers + torch just to retrieve similar vehicle records and paste
them into a small local flan-t5 model. On Windows/Python 3.13 that stack is
fragile (langchain's pre-1.0 API has moved since 0.0.292; faiss-cpu wheels
are inconsistent; torch is a multi-GB dependency for a CPU-only pipeline).

This module does the same *retrieval* job — find the most similar vehicles
in the training data and summarize them — using only scikit-learn's TF-IDF
vectorizer, which is already a dependency of the rest of the project. It
returns the retrieved context as structured data, so if you want to hand
that context to a real LLM (local or via API) later, `retrieve()` gives you
exactly what you'd need for that prompt.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import pandas as pd
from joblib import dump, load
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger("used_car_valuation")


def _row_to_text(row: pd.Series, target: str) -> str:
    parts = []
    for col in ("brand", "model", "year", "fuel", "transmission", "owner", "km_driven",
                "mileage", "engine", "max_power", "seats"):
        if col in row and pd.notna(row[col]):
            parts.append(f"{col}={row[col]}")
    if target in row and pd.notna(row[target]):
        parts.append(f"price={row[target]}")
    return " ".join(parts)


class VehicleQAAssistant:
    def __init__(self, target: str = "selling_price", top_k: int = 3):
        self.target = target
        self.top_k = top_k
        self.vectorizer: TfidfVectorizer | None = None
        self.doc_matrix = None
        self.records: pd.DataFrame | None = None

    def fit(self, df: pd.DataFrame) -> "VehicleQAAssistant":
        docs = df.apply(lambda r: _row_to_text(r, self.target), axis=1)
        self.vectorizer = TfidfVectorizer(max_features=2000)
        self.doc_matrix = self.vectorizer.fit_transform(docs)
        self.records = df.reset_index(drop=True)
        logger.info("VehicleQAAssistant indexed %d records", len(df))
        return self

    def retrieve(self, question: str) -> List[Dict]:
        if self.vectorizer is None:
            raise RuntimeError("Assistant not fitted yet.")
        q_vec = self.vectorizer.transform([question])
        sims = cosine_similarity(q_vec, self.doc_matrix).ravel()
        top_idx = sims.argsort()[::-1][: self.top_k]
        results = []
        for idx in top_idx:
            row = self.records.iloc[idx]
            results.append({
                "similarity": float(sims[idx]),
                "brand": row.get("brand"),
                "year": row.get("year"),
                "km_driven": row.get("km_driven"),
                "fuel": row.get("fuel"),
                "price": row.get(self.target),
            })
        return results

    def answer(self, question: str) -> str:
        hits = self.retrieve(question)
        if not hits or all(h["similarity"] == 0 for h in hits):
            return "I couldn't find closely related vehicles for that question in the training data."
        lines = ["Based on similar vehicles in the dataset:"]
        for h in hits:
            year_str = int(h["year"]) if pd.notna(h.get("year")) else "?"
            price_str = f"₹{h['price']:,.0f}" if pd.notna(h.get("price")) else "unknown"
            lines.append(
                f"- {h.get('brand', 'Unknown')} ({year_str}), {h.get('km_driven', '?')} km, "
                f"{h.get('fuel', '?')} — priced around {price_str}"
            )
        return "\n".join(lines)

    def save(self, path: Path) -> None:
        dump(self, path)

    @staticmethod
    def load(path: Path) -> "VehicleQAAssistant":
        return load(path)
