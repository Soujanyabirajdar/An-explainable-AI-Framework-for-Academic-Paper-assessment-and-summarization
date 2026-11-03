"""
explainability.py
------------------
Generic wrapper around a trained RandomForest + SHAP TreeExplainer pair.
Used by BOTH the research-paper assessment model and the subjective-answer
grading model (see subjective_grader.py) -- they are separate trained
models with different feature spaces, but share this exact same
explanation machinery.

Turns a feature vector into:
  1. an overall predicted score (0-100)
  2. a per-feature SHAP contribution (how much each feature pushed the
     score up or down relative to the model's average prediction)
  3. a plain-English explanation sentence for the top contributing features

This is the "explainable" core of the framework: every score the user
sees is accompanied by a transparent breakdown of *why* the model gave
that score, in terms of human-readable features.
"""

import joblib
import numpy as np
from pathlib import Path

MODEL_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "rf_quality_model.joblib"
EXPLAINER_PATH = MODEL_DIR / "shap_explainer.joblib"

_FEATURE_DESCRIPTIONS = {
    "word_count": "overall paper length",
    "avg_sentence_length": "average sentence length",
    "flesch_reading_ease": "readability (Flesch reading ease)",
    "flesch_kincaid_grade": "reading grade level",
    "structure_completeness": "presence of standard IMRaD sections",
    "citation_density": "citation density (per 1000 words)",
    "reference_count": "number of references",
    "lexical_diversity": "vocabulary richness (lexical diversity)",
    "rare_word_ratio": "use of specialized/technical vocabulary",
    "passive_voice_ratio": "amount of passive voice",
    "abstract_body_coherence": "how well the abstract reflects the body text",
    "avg_paragraph_length": "average paragraph length",
    # subjective-answer grading features (see subjective_features.py)
    "answer_word_count": "answer length",
    "keyword_coverage": "coverage of expected key concepts",
    "similarity_to_model_answer": "semantic similarity to the model answer",
    "length_ratio": "answer length relative to the model answer",
    "answer_lexical_diversity": "vocabulary richness",
    "answer_reading_ease": "clarity of expression",
    "sentence_count": "number of sentences (elaboration)",
}


class Explainer:
    """Generic explainable-scorer. Pass explicit paths/descriptions to use a
    model other than the default research-paper model (e.g. subjective grading)."""

    def __init__(self, model_path: Path = MODEL_PATH, explainer_path: Path = EXPLAINER_PATH,
                 feature_descriptions: dict = None):
        if not model_path.exists() or not explainer_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run the corresponding train_*.py "
                "script first to train and save the assessment model."
            )
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.feature_names = bundle["feature_names"]
        self.shap_explainer = joblib.load(explainer_path)
        self.feature_descriptions = feature_descriptions or _FEATURE_DESCRIPTIONS

    def predict(self, feature_vector) -> float:
        return float(self.model.predict(feature_vector)[0])

    def explain(self, feature_vector) -> dict:
        """
        Returns:
            {
              "score": float,
              "base_value": float,          # model's average prediction
              "contributions": [{"feature", "value", "shap", "description"}...],
              "top_positive": [...top 3...],
              "top_negative": [...top 3...],
            }
        """
        score = self.predict(feature_vector)
        row_values = feature_vector.iloc[0].to_numpy() if hasattr(feature_vector, "iloc") else np.asarray(feature_vector)[0]

        shap_values = self.shap_explainer.shap_values(feature_vector)
        shap_row = np.array(shap_values[0]) if np.ndim(shap_values) > 1 else np.array(shap_values)
        base_value = float(np.array(self.shap_explainer.expected_value).reshape(-1)[0])

        contributions = []
        for i, name in enumerate(self.feature_names):
            contributions.append(
                {
                    "feature": name,
                    "value": float(row_values[i]),
                    "shap": float(shap_row[i]),
                    "description": self.feature_descriptions.get(name, name),
                }
            )

        contributions_sorted = sorted(contributions, key=lambda c: c["shap"], reverse=True)
        top_positive = [c for c in contributions_sorted if c["shap"] > 0][:3]
        top_negative = [c for c in contributions_sorted if c["shap"] < 0][-3:][::-1]

        return {
            "score": score,
            "base_value": base_value,
            "contributions": contributions,
            "top_positive": top_positive,
            "top_negative": top_negative,
        }


def generate_explanation_text(explanation: dict) -> str:
    """Builds a short natural-language summary of the SHAP explanation."""
    lines = []
    if explanation["top_positive"]:
        pos = ", ".join(
            f"{c['description']}" for c in explanation["top_positive"]
        )
        lines.append(f"Factors that raised the score: {pos}.")
    if explanation["top_negative"]:
        neg = ", ".join(
            f"{c['description']}" for c in explanation["top_negative"]
        )
        lines.append(f"Factors that lowered the score: {neg}.")
    return " ".join(lines) if lines else "No strong contributing factors detected."


_explainer_instances = {}


def get_explainer(model_path: Path = MODEL_PATH, explainer_path: Path = EXPLAINER_PATH,
                   feature_descriptions: dict = None) -> Explainer:
    """Cached factory. Called with no args, returns the research-paper explainer.
    Called with different paths (see subjective_grader.py), returns/caches that model instead."""
    key = str(model_path)
    if key not in _explainer_instances:
        _explainer_instances[key] = Explainer(model_path, explainer_path, feature_descriptions)
    return _explainer_instances[key]
