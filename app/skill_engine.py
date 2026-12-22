"""Skill extraction, gap analysis, and PDF text extraction."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import pdfplumber
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
SKILL_DICTIONARY_PATH = MODELS_DIR / "skill_dictionary.json"
CAREER_PROFILES_PATH = MODELS_DIR / "career_skill_profiles.json"
SKILL_FREQUENCY_PATH = MODELS_DIR / "skill_frequency.csv"


@st.cache_data(show_spinner=False)
def load_skill_dictionary() -> dict[str, list[str]]:
    with SKILL_DICTIONARY_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data(show_spinner=False)
def load_career_profiles() -> dict[str, list[str]]:
    with CAREER_PROFILES_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data(show_spinner=False)
def load_skill_frequency() -> pd.DataFrame:
    return pd.read_csv(SKILL_FREQUENCY_PATH)


def extract_pdf_text(uploaded_file: Any) -> str:
    """Extract text from a user-uploaded, text-based PDF."""
    if uploaded_file is None:
        raise ValueError("Please upload a PDF resume.")

    try:
        raw_bytes = uploaded_file.getvalue()
    except AttributeError:
        raw_bytes = uploaded_file.read()

    if not raw_bytes:
        raise ValueError("The uploaded PDF is empty.")

    try:
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
    except Exception as exc:
        raise ValueError("The file could not be read as a valid PDF.") from exc

    text = "\n".join(pages).strip()
    if not text:
        raise ValueError(
            "No readable text was found. This may be a scanned PDF; "
            "please upload a text-based PDF or paste the resume text."
        )
    return text


def _boundary_pattern(alias: str) -> re.Pattern[str]:
    escaped_alias = re.escape(alias)
    return re.compile(rf"(?<!\w){escaped_alias}(?!\w)", flags=re.IGNORECASE)


def detect_skills(text: str, dictionary: dict[str, list[str]] | None = None) -> list[str]:
    """Detect dictionary skills using case-insensitive, boundary-aware matching."""
    dictionary = dictionary or load_skill_dictionary()
    normalized = " ".join(text.lower().split())
    detected = []
    for skill, aliases in dictionary.items():
        if any(_boundary_pattern(alias.lower()).search(normalized) for alias in aliases):
            detected.append(skill)
    return sorted(detected, key=str.casefold)


def analyze_skill_gap(
    resume_text: str,
    career: str,
    dictionary: dict[str, list[str]] | None = None,
    profiles: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    dictionary = dictionary or load_skill_dictionary()
    profiles = profiles or load_career_profiles()
    if career not in profiles:
        raise ValueError(f"Unknown career category: {career}")

    detected = detect_skills(resume_text, dictionary)
    reference = profiles[career]
    detected_set = set(detected)
    reference_set = set(reference)
    matched = sorted(detected_set & reference_set, key=str.casefold)
    missing = sorted(reference_set - detected_set, key=str.casefold)
    additional = sorted(detected_set - reference_set, key=str.casefold)

    match_percentage = (
        100 * len(matched) / len(reference) if reference else 0.0
    )
    jaccard = (
        len(detected_set & reference_set) / len(detected_set | reference_set)
        if detected_set or reference_set
        else 0.0
    )

    return {
        "career": career,
        "detected_skills": detected,
        "reference_skills": reference,
        "matched_skills": matched,
        "missing_skills": missing,
        "additional_skills": additional,
        "match_percentage": match_percentage,
        "jaccard_similarity": jaccard,
    }


def learning_priorities(
    missing_skills: list[str],
    career: str,
    frequency_data: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    frequency_data = frequency_data if frequency_data is not None else load_skill_frequency()
    career_rows = frequency_data[frequency_data["Category"] == career]
    frequency_lookup = {
        row["Skill"]: {
            "percentage": float(row["Percentage"]),
            "frequency": int(row["Frequency"]),
        }
        for _, row in career_rows.iterrows()
    }
    priorities = []
    for skill in missing_skills:
        observed = frequency_lookup.get(skill, {"percentage": 0.0, "frequency": 0})
        priorities.append(
            {
                "skill": skill,
                "percentage": observed["percentage"],
                "frequency": observed["frequency"],
            }
        )
    return sorted(priorities, key=lambda item: (-item["percentage"], item["skill"]))