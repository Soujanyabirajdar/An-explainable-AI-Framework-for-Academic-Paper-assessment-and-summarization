"""
subjective_features.py
------------------------
Turns a (question, model_answer_or_rubric_keywords, student_answer) triple
into a fixed-length vector of interpretable features for the subjective
answer grading model. Mirrors feature_extractor.py's design philosophy:
every feature has an obvious plain-English meaning so SHAP contributions
are directly readable by a student or teacher.
"""

import re
import textstat
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

# Generic academic/filler words that are frequent but not meaningful "concepts" --
# supplements sklearn's English stopword list, which only covers function words.
_EXTRA_STOPWORDS = [
    "process", "processes", "use", "uses", "using", "used", "occur", "occurs",
    "mainly", "produce", "produces", "producing", "provide", "provides", "providing",
    "involve", "involves", "involving", "include", "includes", "including",
    "result", "results", "resulting", "allow", "allows", "allowing", "various",
    "several", "many", "much", "also", "thus", "hence", "therefore", "example",
    "examples", "way", "ways", "form", "forms", "type", "types", "known", "called",
]
_STOPWORDS = list(ENGLISH_STOP_WORDS) + _EXTRA_STOPWORDS

FEATURE_NAMES = [
    "answer_word_count",
    "keyword_coverage",
    "similarity_to_model_answer",
    "length_ratio",
    "answer_lexical_diversity",
    "answer_reading_ease",
    "sentence_count",
]


def extract_keywords(model_answer: str, extra_keywords: list = None, top_k: int = 12) -> list:
    """Derive the expected key concepts for a question. Uses explicit
    extra_keywords (rubric terms provided by the teacher) if given, otherwise
    extracts the top TF-IDF terms from the model answer itself."""
    keywords = set(k.strip().lower() for k in (extra_keywords or []) if k.strip())
    if model_answer and len(keywords) < top_k:
        try:
            vec = TfidfVectorizer(stop_words=_STOPWORDS, max_features=50,
                                   ngram_range=(1, 1), token_pattern=r"(?u)\b[a-zA-Z]{4,}\b")
            tfidf = vec.fit_transform([model_answer])
            scores = tfidf.toarray()[0]
            terms = np.array(vec.get_feature_names_out())
            # prefer longer, more specific terms when scores tie
            order = sorted(range(len(terms)), key=lambda i: (-scores[i], -len(terms[i])))
            for i in order:
                if len(keywords) >= top_k:
                    break
                keywords.add(terms[i])
        except ValueError:
            pass
    return sorted(keywords)


def _keyword_coverage(student_answer: str, keywords: list) -> float:
    if not keywords:
        return 0.5  # neutral if no keywords could be derived
    text_lower = student_answer.lower()
    hits = sum(1 for kw in keywords if kw in text_lower)
    return hits / len(keywords)


def _similarity(a: str, b: str) -> float:
    """Semantic similarity via BERT embeddings (falls back to TF-IDF if BERT
    is unavailable, e.g. no internet to download the model on first run)."""
    if not a.strip() or not b.strip():
        return 0.0
    try:
        from bert_utils import bert_similarity
        return bert_similarity(a, b)
    except Exception:
        try:
            vec = TfidfVectorizer(stop_words="english", max_features=3000)
            tfidf = vec.fit_transform([a, b])
            return float(cosine_similarity(tfidf[0], tfidf[1])[0][0])
        except ValueError:
            return 0.0


def compute_subjective_features(question: str, model_answer: str, student_answer: str,
                                 extra_keywords: list = None) -> dict:
    words = re.findall(r"[A-Za-z']+", student_answer)
    model_words = re.findall(r"[A-Za-z']+", model_answer) if model_answer else []
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", student_answer) if len(s.strip()) > 2]

    keywords = extract_keywords(model_answer, extra_keywords)
    coverage = _keyword_coverage(student_answer, keywords)
    similarity = _similarity(student_answer, model_answer) if model_answer else coverage

    length_ratio = (len(words) / len(model_words)) if model_words else min(len(words) / 60, 2.0)
    length_ratio = float(np.clip(length_ratio, 0, 3))

    lexical_diversity = (len(set(w.lower() for w in words)) / len(words)) if words else 0.0

    try:
        reading_ease = textstat.flesch_reading_ease(student_answer) if student_answer.strip() else 0.0
    except Exception:
        reading_ease = 0.0

    features = {
        "answer_word_count": len(words),
        "keyword_coverage": round(coverage, 3),
        "similarity_to_model_answer": round(similarity, 3),
        "length_ratio": round(length_ratio, 3),
        "answer_lexical_diversity": round(lexical_diversity, 3),
        "answer_reading_ease": round(float(reading_ease), 2),
        "sentence_count": len(sentences),
    }
    return features, keywords


def features_to_vector(features: dict) -> pd.DataFrame:
    return pd.DataFrame([[features[name] for name in FEATURE_NAMES]], columns=FEATURE_NAMES)


def missing_keywords(student_answer: str, keywords: list) -> list:
    text_lower = student_answer.lower()
    return [kw for kw in keywords if kw not in text_lower]
