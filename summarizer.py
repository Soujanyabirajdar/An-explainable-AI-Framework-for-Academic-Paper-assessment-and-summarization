"""
summarizer.py
-------------
Abstractive summarization using a local HuggingFace BART/DistilBART model.

Long papers exceed the model's max input length (1024 tokens for BART),
so we chunk the body text into token-bounded pieces, summarize each chunk,
then summarize the concatenation of chunk-summaries (map-reduce style) to
get a single coherent paper-level summary.

The model downloads from HuggingFace Hub the first time it's used, so an
internet connection is required on first run; after that it's cached locally.
If the download fails (no internet, blocked by a firewall, etc.), this
module automatically falls back to a simple TF-IDF extractive summary so
the app never hard-crashes -- you just get a lower-quality but still
useful summary until BART can be downloaded.
"""

import re
from functools import lru_cache

MODEL_NAME = "sshleifer/distilbart-cnn-12-6"  # smaller/faster than facebook/bart-large-cnn


def _tfidf_fallback_summary(body_text: str, num_sentences: int = 5) -> dict:
    """A zero-dependency-beyond-sklearn extractive summary used when the
    BART model can't be loaded (e.g. no internet). Ranks sentences by their
    TF-IDF similarity to the whole document (centroid method)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body_text) if len(s.strip()) > 20]
    if not sentences:
        return {"summary": "", "chunk_summaries": [], "num_chunks": 0}
    if len(sentences) <= num_sentences:
        return {"summary": " ".join(sentences), "chunk_summaries": [], "num_chunks": 0}

    try:
        vec = TfidfVectorizer(stop_words="english", max_features=3000)
        tfidf = vec.fit_transform(sentences)
        centroid = tfidf.mean(axis=0)
        centroid = np.asarray(centroid)
        scores = cosine_similarity(tfidf, centroid).flatten()
        top_idx = sorted(np.argsort(scores)[::-1][:num_sentences])
        summary = " ".join(sentences[i] for i in top_idx)
    except ValueError:
        summary = " ".join(sentences[:num_sentences])

    return {"summary": summary, "chunk_summaries": [], "num_chunks": 0}


@lru_cache(maxsize=1)
def _load_pipeline():
    from transformers import pipeline
    return pipeline("summarization", model=MODEL_NAME, tokenizer=MODEL_NAME)


def _chunk_text(text: str, tokenizer, max_tokens: int = 900) -> list:
    """Split text into chunks that stay under the model's token limit,
    breaking on sentence boundaries so we don't cut mid-sentence."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current, current_len = [], [], 0

    for sent in sentences:
        n_tokens = len(tokenizer.encode(sent, add_special_tokens=False))
        if current_len + n_tokens > max_tokens and current:
            chunks.append(" ".join(current))
            current, current_len = [], 0
        current.append(sent)
        current_len += n_tokens

    if current:
        chunks.append(" ".join(current))
    return chunks


def summarize(body_text: str, max_length: int = 180, min_length: int = 60,
              progress_callback=None) -> dict:
    """
    Produces an abstractive summary of the paper body text.
    Falls back to a TF-IDF extractive summary if BART can't be loaded
    (e.g. no internet on first run to download the model).

    Returns:
        {"summary": str, "chunk_summaries": [str, ...], "num_chunks": int, "used_fallback": bool}
    """
    body_text = body_text.strip()
    if not body_text:
        return {"summary": "", "chunk_summaries": [], "num_chunks": 0, "used_fallback": False}

    try:
        summarizer_pipe = _load_pipeline()
    except Exception:
        result = _tfidf_fallback_summary(body_text)
        result["used_fallback"] = True
        return result

    tokenizer = summarizer_pipe.tokenizer

    chunks = _chunk_text(body_text, tokenizer, max_tokens=900)
    chunk_summaries = []

    for i, chunk in enumerate(chunks):
        if progress_callback:
            progress_callback(i, len(chunks))
        input_tokens = len(tokenizer.encode(chunk, add_special_tokens=False))
        # scale target length down for short chunks so the model isn't forced to pad
        chunk_max = min(max_length, max(30, input_tokens // 2))
        chunk_min = min(min_length, max(15, chunk_max // 3))
        result = summarizer_pipe(
            chunk, max_length=chunk_max, min_length=chunk_min, do_sample=False
        )
        chunk_summaries.append(result[0]["summary_text"].strip())

    if len(chunk_summaries) == 1:
        final_summary = chunk_summaries[0]
    else:
        # Reduce step: summarize the concatenation of chunk summaries
        combined = " ".join(chunk_summaries)
        combined_tokens = len(tokenizer.encode(combined, add_special_tokens=False))
        if combined_tokens > 900:
            # if still too long, chunk again (rare, for very long papers)
            second_pass = _chunk_text(combined, tokenizer, max_tokens=900)
            combined = " ".join(
                summarizer_pipe(c, max_length=max_length, min_length=min_length,
                                 do_sample=False)[0]["summary_text"]
                for c in second_pass
            )
        result = summarizer_pipe(combined, max_length=max_length, min_length=min_length,
                                  do_sample=False)
        final_summary = result[0]["summary_text"].strip()

    if progress_callback:
        progress_callback(len(chunks), len(chunks))

    return {
        "summary": final_summary,
        "chunk_summaries": chunk_summaries,
        "num_chunks": len(chunks),
        "used_fallback": False,
    }
