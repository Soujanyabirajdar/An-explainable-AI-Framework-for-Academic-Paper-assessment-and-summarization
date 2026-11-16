"""
subjective_grader.py
---------------------
End-to-end pipeline for grading a subjective/descriptive student answer:
    (question, model_answer/rubric keywords, student_answer)
        -> interpretable features (subjective_features.py)
        -> ML score + SHAP explanation (explainability.py, generic Explainer)
        -> plain-English feedback, including specifically which expected
           concepts were missing from the student's answer
"""

from pathlib import Path

from subjective_features import (
    compute_subjective_features, features_to_vector, missing_keywords,
)
from explainability import get_explainer

MODEL_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "subjective_quality_model.joblib"
EXPLAINER_PATH = MODEL_DIR / "subjective_shap_explainer.joblib"


def get_subjective_explainer():
    return get_explainer(MODEL_PATH, EXPLAINER_PATH)


def grade_subjective_answer(question: str, model_answer: str, student_answer: str,
                             extra_keywords: list = None) -> dict:
    features, keywords = compute_subjective_features(
        question, model_answer, student_answer, extra_keywords
    )
    vector = features_to_vector(features)

    explainer = get_subjective_explainer()
    explanation = explainer.explain(vector)

    missing = missing_keywords(student_answer, keywords)
    feedback = generate_feedback(explanation, features, keywords, missing)

    return {
        "features": features,
        "keywords": keywords,
        "missing_keywords": missing,
        "explanation": explanation,
        "feedback": feedback,
    }


def generate_feedback(explanation: dict, features: dict, keywords: list, missing: list) -> str:
    score = explanation["score"]
    parts = []

    if score >= 85:
        parts.append("Excellent answer — closely matches the expected response.")
    elif score >= 70:
        parts.append("Good answer, with room for improvement.")
    elif score >= 50:
        parts.append("Partially correct — several key points are missing or underdeveloped.")
    else:
        parts.append("This answer needs significant improvement to address the question fully.")

    if missing:
        shown = ", ".join(missing[:6])
        parts.append(f"Consider including these concepts: {shown}.")

    if features["answer_word_count"] < 15:
        parts.append("The answer is quite short — try to elaborate with more detail and examples.")

    if features["length_ratio"] > 2.0:
        parts.append("The answer is much longer than expected; try to be more concise and focused.")

    if features["similarity_to_model_answer"] < 0.2 and keywords:
        parts.append("The overall content diverges significantly from what the question is asking.")

    return " ".join(parts)
