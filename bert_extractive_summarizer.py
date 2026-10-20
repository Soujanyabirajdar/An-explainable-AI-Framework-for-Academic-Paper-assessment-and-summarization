"""
bert_extractive_summarizer.py
------------------------------
Extractive summarization using BERT sentence embeddings: rather than
generating new text (like the BART abstractive summarizer), this picks the
most representative *actual sentences* from the paper itself.

Approach (standard "embedding centrality" method):
    1. Embed every sentence in the body text with BERT.
    2. Compute the document centroid = mean of all sentence embeddings.
    3. Rank sentences by cosine similarity to the centroid (i.e. how well
       each sentence represents the overall content).
    4. Return the top-N sentences, restored to their original order so the
       summary still reads coherently.

This is a useful complement to the abstractive summary: every sentence it
returns is a verbatim quote from the source, so there is zero risk of the
kind of factual drift that can occur with generated text -- good for
"show me the most important actual sentences" style explainability.
"""

import re
import numpy as np


def _split_sentences(text: str) -> list:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 20]
    return sentences


def bert_extractive_summary(body_text: str, num_sentences: int = 6) -> dict:
    """
    Returns:
        {"summary": str, "selected_sentences": [{"sentence": str, "score": float}, ...], "used_fallback": bool}
    Falls back to TF-IDF centroid ranking if BERT can't be loaded (e.g. no
    internet on first run to download bert-base-uncased).
    """
    sentences = _split_sentences(body_text)
    if not sentences:
        return {"summary": "", "selected_sentences": [], "used_fallback": False}

    if len(sentences) <= num_sentences:
        return {
            "summary": " ".join(sentences),
            "selected_sentences": [{"sentence": s, "score": 1.0} for s in sentences],
            "used_fallback": False,
        }

    try:
        from bert_utils import embed_texts, cosine_sim
        embeddings = embed_texts(sentences)
        centroid = embeddings.mean(axis=0)
        scores = np.array([cosine_sim(e, centroid) for e in embeddings])
        used_fallback = False
    except Exception:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        vec = TfidfVectorizer(stop_words="english", max_features=3000)
        tfidf = vec.fit_transform(sentences)
        centroid = np.asarray(tfidf.mean(axis=0))
        scores = cosine_similarity(tfidf, centroid).flatten()
        used_fallback = True

    top_indices = np.argsort(scores)[::-1][:num_sentences]
    top_indices_sorted = sorted(top_indices)

    selected = [
        {"sentence": sentences[i], "score": round(float(scores[i]), 3)}
        for i in top_indices_sorted
    ]
    summary = " ".join(s["sentence"] for s in selected)

    return {"summary": summary, "selected_sentences": selected, "used_fallback": used_fallback}
