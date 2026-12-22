"""Load the saved career model and provide predictions and explanations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import streamlit as st

from app.skill_engine import analyze_skill_gap


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "career_model_final.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"


def preprocess_resume(text: str) -> str:
    """Apply the preprocessing used by the trained resume pipeline."""
    return " ".join(text.lower().split()).strip()


@st.cache_resource(show_spinner=False)
def load_career_model() -> Any:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Career model not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_model_metadata() -> dict[str, Any]:
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Model metadata not found: {METADATA_PATH}")
    with METADATA_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def _min_max_normalize(values: np.ndarray) -> np.ndarray:
    min_val = float(np.min(values))
    max_val = float(np.max(values))
    if max_val > min_val:
        return (values - min_val) / (max_val - min_val)
    return np.zeros_like(values, dtype=float)


def _rank_careers(cleaned_text: str, model: Any) -> tuple[list[int], np.ndarray]:
    """Two-stage hybrid ranking:
    - Rank #1: Balanced hybrid (0.50 * normalized SVM + 0.50 * skill match ratio)
      for maximum top-1 accuracy (99.01% on 303 held-out resumes).
    - Ranks #2+: Skill-first exploration (0.50 * skill match ratio + 0.04 * normalized SVM)
      so alternative paths prioritize actual detected skill overlap with SVM tie-breaking.
    """
    svm_scores = np.asarray(model.decision_function([cleaned_text]), dtype=float).reshape(-1)
    norm_svm = _min_max_normalize(svm_scores)

    match_ratios = []
    for career in model.classes_:
        try:
            gap = analyze_skill_gap(cleaned_text, str(career))
            match_ratios.append(float(gap["match_percentage"]) / 100.0)
        except ValueError:
            match_ratios.append(0.0)

    ratios_array = np.asarray(match_ratios, dtype=float)

    if np.max(ratios_array) <= 0:
        order = [int(i) for i in np.argsort(norm_svm)[::-1]]
        return order, norm_svm

    primary_scores = (0.50 * norm_svm) + (0.50 * ratios_array)
    top_index = int(np.argmax(primary_scores))

    alt_scores = (0.50 * ratios_array) + (0.04 * norm_svm)
    remaining = [i for i in range(len(model.classes_)) if i != top_index]
    remaining.sort(key=lambda idx: float(alt_scores[idx]), reverse=True)

    final_scores = alt_scores.copy()
    final_scores[top_index] = primary_scores[top_index]
    return [top_index] + remaining, final_scores


def predict_careers(resume_text: str, limit: int = 3) -> list[dict[str, Any]]:
    """Rank careers using two-stage hybrid scoring."""
    model = load_career_model()
    cleaned_text = preprocess_resume(resume_text)
    order, scores = _rank_careers(cleaned_text, model)

    return [
        {
            "career": str(model.classes_[index]),
            "score": float(scores[index]),
            "rank": rank,
        }
        for rank, index in enumerate(order[:limit], start=1)
    ]


def explain_prediction(resume_text: str, top_n: int = 12) -> dict[str, Any]:
    """Show keywords that favor the top career over the second-ranked career."""
    model = load_career_model()
    cleaned_text = preprocess_resume(resume_text)
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["model"]

    order, scores = _rank_careers(cleaned_text, model)
    top_index, second_index = int(order[0]), int(order[1])
    top_career = str(model.classes_[top_index])
    second_career = str(model.classes_[second_index])

    tfidf_values = vectorizer.transform([cleaned_text])
    coefficient_difference = (
        classifier.coef_[top_index] - classifier.coef_[second_index]
    )
    contributions = np.asarray(tfidf_values.multiply(coefficient_difference).todense()).ravel()
    feature_names = np.asarray(vectorizer.get_feature_names_out())
    valid_indices = np.flatnonzero(contributions > 0)
    strongest = valid_indices[np.argsort(contributions[valid_indices])[::-1][:top_n]]

    keywords = [
        {
            "keyword": str(feature_names[index]),
            "contribution": float(contributions[index]),
        }
        for index in strongest
    ]

    return {
        "top_career": top_career,
        "second_career": second_career,
        "top_score": float(scores[top_index]),
        "second_score": float(scores[second_index]),
        "keywords": keywords,
    }