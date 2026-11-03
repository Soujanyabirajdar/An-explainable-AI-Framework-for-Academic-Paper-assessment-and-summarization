"""
feature_extractor.py
---------------------
Turns raw paper text + detected sections into a fixed-length vector of
human-interpretable features. These are the features the RandomForest
model is trained on, and the same names/order are what SHAP explains
back to the user -- so keep FEATURE_NAMES and compute_features() in sync.

All features are deliberately "explainable by construction": each one
has an obvious plain-English meaning, so a SHAP contribution on
"citation_density" or "structure_completeness" is immediately readable
by a non-technical user, unlike e.g. a raw embedding dimension.
"""

import re
import textstat
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from pdf_processor import count_references

EXPECTED_SECTIONS = [
    "abstract", "introduction", "methodology", "methods",
    "results", "discussion", "conclusion", "conclusions", "references",
]

FEATURE_NAMES = [
    "word_count",
    "avg_sentence_length",
    "flesch_reading_ease",
    "flesch_kincaid_grade",
    "structure_completeness",
    "citation_density",          # citations per 1000 words
    "reference_count",
    "lexical_diversity",         # type-token ratio, proxy for vocabulary richness / novelty
    "rare_word_ratio",           # proxy for domain-specific / novel terminology
    "passive_voice_ratio",
    "abstract_body_coherence",   # TF-IDF cosine similarity between abstract and body
    "avg_paragraph_length",
]

PASSIVE_PATTERN = re.compile(
    r"\b(am|is|are|was|were|be|been|being)\b\s+\w+ed\b", re.IGNORECASE
)


def _lexical_diversity(words: list) -> float:
    if not words:
        return 0.0
    return len(set(w.lower() for w in words)) / len(words)


def _rare_word_ratio(words: list) -> float:
    """Proportion of words longer than 8 characters, used as a cheap, corpus-free
    proxy for technical/novel vocabulary density (no external frequency corpus needed)."""
    if not words:
        return 0.0
    long_words = [w for w in words if len(re.sub(r"[^a-zA-Z]", "", w)) >= 8]
    return len(long_words) / len(words)


def _structure_completeness(sections: dict) -> float:
    found = sum(1 for s in EXPECTED_SECTIONS if s in sections)
    # normalize by the number of *distinct* conceptual slots (methods/methodology counted once,
    # conclusion/conclusions counted once)
    distinct_slots = 7  # abstract, intro, methods, results, discussion, conclusion, references
    return min(found, distinct_slots) / distinct_slots


def _abstract_body_coherence(sections: dict, body_text: str) -> float:
    abstract = sections.get("abstract", "")
    if not abstract or not body_text:
        return 0.0
    try:
        from bert_utils import bert_similarity
        return bert_similarity(abstract, body_text)
    except Exception:
        try:
            vec = TfidfVectorizer(stop_words="english", max_features=2000)
            tfidf = vec.fit_transform([abstract, body_text])
            return float(cosine_similarity(tfidf[0], tfidf[1])[0][0])
        except ValueError:
            return 0.0


def _avg_paragraph_length(body_text: str) -> float:
    paragraphs = [p for p in body_text.split("\n\n") if p.strip()]
    if not paragraphs:
        return 0.0
    lengths = [len(p.split()) for p in paragraphs]
    return float(np.mean(lengths))


def compute_features(raw_text: str, sections: dict, body_text: str) -> dict:
    words = re.findall(r"[A-Za-z']+", body_text)
    sentences = re.split(r"(?<=[.!?])\s+", body_text)
    sentences = [s for s in sentences if len(s.strip()) > 3]

    word_count = len(words)
    avg_sentence_length = (word_count / len(sentences)) if sentences else 0.0

    try:
        flesch_ease = textstat.flesch_reading_ease(body_text) if body_text.strip() else 0.0
        flesch_grade = textstat.flesch_kincaid_grade(body_text) if body_text.strip() else 0.0
    except Exception:
        flesch_ease, flesch_grade = 0.0, 0.0

    ref_count = count_references(sections, raw_text)
    citation_density = (ref_count / word_count * 1000) if word_count else 0.0

    passive_hits = len(PASSIVE_PATTERN.findall(body_text))
    passive_ratio = (passive_hits / len(sentences)) if sentences else 0.0

    features = {
        "word_count": word_count,
        "avg_sentence_length": round(avg_sentence_length, 2),
        "flesch_reading_ease": round(float(flesch_ease), 2),
        "flesch_kincaid_grade": round(float(flesch_grade), 2),
        "structure_completeness": round(_structure_completeness(sections), 3),
        "citation_density": round(citation_density, 3),
        "reference_count": ref_count,
        "lexical_diversity": round(_lexical_diversity(words), 3),
        "rare_word_ratio": round(_rare_word_ratio(words), 3),
        "passive_voice_ratio": round(passive_ratio, 3),
        "abstract_body_coherence": round(_abstract_body_coherence(sections, body_text), 3),
        "avg_paragraph_length": round(_avg_paragraph_length(body_text), 2),
    }
    return features


def features_to_vector(features: dict) -> pd.DataFrame:
    """Returns a single-row DataFrame with FEATURE_NAMES as columns, matching the
    format the model was trained on (avoids sklearn's missing-feature-name warning)."""
    return pd.DataFrame([[features[name] for name in FEATURE_NAMES]], columns=FEATURE_NAMES)
