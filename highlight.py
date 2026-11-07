"""
highlight.py
------------
Explainability layer for the summarizer: since abstractive summaries are
generated text (not direct quotes), we separately identify which source
sentences are most semantically similar to the summary, using BERT sentence
embeddings (falls back to TF-IDF if BERT is unavailable). This gives the
user a way to trace the summary back to evidence in the original paper.
"""

import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _find_supporting_sentences_bert(sentences: list, summary_text: str, top_k: int) -> list:
    from bert_utils import embed_texts, cosine_sim
    embeddings = embed_texts(sentences + [summary_text])
    sentence_embeddings, summary_embedding = embeddings[:-1], embeddings[-1]
    similarities = np.array([cosine_sim(e, summary_embedding) for e in sentence_embeddings])
    ranked = sorted(zip(sentences, similarities), key=lambda x: x[1], reverse=True)
    return [
        {"sentence": s, "similarity": round(float(sim), 3)}
        for s, sim in ranked[:top_k] if sim > 0.3  # BERT similarities run higher than TF-IDF's
    ]


def _find_supporting_sentences_tfidf(sentences: list, summary_text: str, top_k: int) -> list:
    try:
        vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        doc_matrix = vectorizer.fit_transform(sentences + [summary_text])
        sentence_vectors = doc_matrix[:-1]
        summary_vector = doc_matrix[-1]
        similarities = cosine_similarity(sentence_vectors, summary_vector).flatten()
    except ValueError:
        return []
    ranked = sorted(zip(sentences, similarities), key=lambda x: x[1], reverse=True)
    return [
        {"sentence": s, "similarity": round(float(sim), 3)}
        for s, sim in ranked[:top_k] if sim > 0.05
    ]


def find_supporting_sentences(body_text: str, summary_text: str, top_k: int = 5) -> list:
    """Returns the top_k sentences from body_text most similar to summary_text,
    each as {"sentence": str, "similarity": float}, sorted by similarity desc."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body_text) if len(s.strip()) > 25]
    if not sentences or not summary_text.strip():
        return []

    try:
        return _find_supporting_sentences_bert(sentences, summary_text, top_k)
    except Exception:
        return _find_supporting_sentences_tfidf(sentences, summary_text, top_k)
