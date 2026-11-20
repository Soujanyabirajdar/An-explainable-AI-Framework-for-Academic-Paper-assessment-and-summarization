"""
synthetic_data.py
------------------
No labeled corpus of accepted/rejected papers was available, so we bootstrap
the assessment model with a synthetic dataset: feature vectors are sampled
across realistic ranges, and target quality scores are generated from a
transparent, domain-informed weighting function plus noise.

Why train a model on this instead of just using the weighting formula directly?
  1. It gives you a genuine ML artifact (RandomForest) that SHAP can explain,
     which generalizes/interpolates between rules rather than being a rigid formula.
  2. It's a drop-in replacement point: swap `generate_synthetic_dataset()` for a
     loader that reads your real labeled papers (features_df, y = accept/quality
     score) and retrain with the exact same `train_model.py` pipeline.

The weighting function below encodes reviewer heuristics such as:
  - well-structured papers (all IMRaD sections present) score higher
  - moderate sentence length / readability is rewarded; extremely dense or
    extremely simplistic writing is penalized
  - reasonable citation density is rewarded, both under- and over-citing
    are mildly penalized
  - lexical diversity and technical vocabulary contribute positively to novelty
  - excessive passive voice is mildly penalized (clarity)
  - abstract-body coherence is rewarded (the abstract should reflect the paper)
"""

import numpy as np
import pandas as pd

from feature_extractor import FEATURE_NAMES

RNG_SEED = 42


def _sample_features(n: int, rng: np.random.Generator) -> pd.DataFrame:
    data = {
        "word_count": rng.integers(1500, 12000, n),
        "avg_sentence_length": rng.normal(22, 6, n).clip(8, 45),
        "flesch_reading_ease": rng.normal(35, 15, n).clip(-10, 70),
        "flesch_kincaid_grade": rng.normal(14, 3, n).clip(6, 24),
        "structure_completeness": rng.choice(
            [0.14, 0.28, 0.43, 0.57, 0.71, 0.86, 1.0], size=n
        ),
        "citation_density": rng.normal(12, 6, n).clip(0, 40),
        "reference_count": rng.integers(5, 90, n),
        "lexical_diversity": rng.normal(0.42, 0.08, n).clip(0.15, 0.75),
        "rare_word_ratio": rng.normal(0.08, 0.03, n).clip(0.0, 0.25),
        "passive_voice_ratio": rng.normal(0.18, 0.08, n).clip(0.0, 0.6),
        "abstract_body_coherence": rng.normal(0.45, 0.15, n).clip(0.0, 0.9),
        "avg_paragraph_length": rng.normal(120, 40, n).clip(20, 300),
    }
    return pd.DataFrame(data)[FEATURE_NAMES]


def _score_row(row: pd.Series, rng: np.random.Generator) -> float:
    score = 50.0  # baseline out of 100

    # Structure: strongest single driver of perceived quality
    score += (row["structure_completeness"] - 0.5) * 40

    # Readability: reward moderate readability, penalize extremes
    ease_penalty = -abs(row["flesch_reading_ease"] - 40) * 0.25
    score += ease_penalty

    # Sentence length: penalize very long or very short sentences
    sent_len_penalty = -abs(row["avg_sentence_length"] - 20) * 0.4
    score += sent_len_penalty

    # Citation density: sweet spot around 10-20 citations per 1000 words
    citation_penalty = -abs(row["citation_density"] - 15) * 0.35
    score += citation_penalty

    # Lexical diversity & rare words: reward novelty signal, with diminishing returns
    score += (row["lexical_diversity"] - 0.35) * 30
    score += (row["rare_word_ratio"] - 0.05) * 60

    # Passive voice: mild penalty for heavy use (clarity)
    score -= row["passive_voice_ratio"] * 15

    # Abstract-body coherence: reward alignment
    score += (row["abstract_body_coherence"] - 0.3) * 20

    # Reference count: very few references is a red flag
    if row["reference_count"] < 10:
        score -= (10 - row["reference_count"]) * 1.2

    score += rng.normal(0, 4)  # noise, reviewers disagree
    return float(np.clip(score, 0, 100))


def generate_synthetic_dataset(n: int = 4000, seed: int = RNG_SEED):
    """Returns (X: DataFrame[FEATURE_NAMES], y: Series[0-100 quality score])."""
    rng = np.random.default_rng(seed)
    X = _sample_features(n, rng)
    y = X.apply(lambda row: _score_row(row, rng), axis=1)
    return X, y


def sub_scores_from_features(features: dict) -> dict:
    """
    Human-readable sub-scores (0-100) shown alongside the overall model score.
    These are simple, transparent aggregates -- NOT the ML model's output --
    used to give the user a quick multi-dimensional breakdown.
    """
    clarity = np.clip(
        100 - abs(features["flesch_reading_ease"] - 40) * 1.2
        - features["passive_voice_ratio"] * 40,
        0, 100,
    )
    structure = np.clip(features["structure_completeness"] * 100, 0, 100)
    novelty = np.clip(
        features["lexical_diversity"] * 130 + features["rare_word_ratio"] * 200,
        0, 100,
    )
    rigor = np.clip(
        features["abstract_body_coherence"] * 70
        + min(features["reference_count"], 60) / 60 * 30,
        0, 100,
    )
    return {
        "clarity": round(float(clarity), 1),
        "structure": round(float(structure), 1),
        "novelty": round(float(novelty), 1),
        "rigor": round(float(rigor), 1),
    }
