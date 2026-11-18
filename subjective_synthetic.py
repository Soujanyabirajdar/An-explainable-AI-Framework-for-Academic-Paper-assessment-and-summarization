"""
subjective_synthetic.py
------------------------
Same rationale as synthetic_data.py: no labeled corpus of teacher-graded
subjective answers was available, so we bootstrap the grading model with
synthetic feature vectors and a transparent scoring rule encoding common
grading heuristics (keyword/concept coverage matters most, similarity to
the model answer matters, answer length should roughly match expectation,
clarity helps).

Replace `generate_subjective_dataset()` with a loader over real
teacher-graded answers (features via subjective_features.py, y = the
grade actually given) to retrain on ground truth later.
"""

import numpy as np
import pandas as pd

from subjective_features import FEATURE_NAMES

RNG_SEED = 7


def _sample_features(n: int, rng: np.random.Generator) -> pd.DataFrame:
    data = {
        "answer_word_count": rng.integers(5, 400, n),
        "keyword_coverage": rng.beta(2, 2, n),
        "similarity_to_model_answer": rng.beta(2, 2, n),
        "length_ratio": rng.normal(1.0, 0.5, n).clip(0, 3),
        "answer_lexical_diversity": rng.normal(0.55, 0.15, n).clip(0.1, 0.95),
        "answer_reading_ease": rng.normal(55, 20, n).clip(-10, 100),
        "sentence_count": rng.integers(1, 25, n),
    }
    return pd.DataFrame(data)[FEATURE_NAMES]


def _score_row(row: pd.Series, rng: np.random.Generator) -> float:
    score = 0.0

    # Keyword/concept coverage: the single biggest driver of a correct answer
    score += row["keyword_coverage"] * 45

    # Semantic similarity to model answer
    score += row["similarity_to_model_answer"] * 35

    # Length appropriateness: penalize far-too-short or far-too-long answers
    length_penalty = -abs(row["length_ratio"] - 1.0) * 12
    score += length_penalty

    # Very short answers (a few words) are almost always incomplete
    if row["answer_word_count"] < 15:
        score -= (15 - row["answer_word_count"]) * 1.0

    # Clarity: reward moderate readability
    score += max(0, 10 - abs(row["answer_reading_ease"] - 55) * 0.15)

    # Elaboration: some minimum structure expected
    if row["sentence_count"] < 2:
        score -= 5

    score += rng.normal(0, 5)  # grader variance
    return float(np.clip(score, 0, 100))


def generate_subjective_dataset(n: int = 4000, seed: int = RNG_SEED):
    rng = np.random.default_rng(seed)
    X = _sample_features(n, rng)
    y = X.apply(lambda row: _score_row(row, rng), axis=1)
    return X, y
