"""
bert_utils.py
-------------
Shared BERT (bert-base-uncased) embedding utilities used across the framework
for SEMANTIC similarity, replacing TF-IDF's purely lexical (word-overlap)
similarity in four places:
    1. subjective-answer grading  (subjective_features.py)
    2. extractive summarization   (bert_extractive_summarizer.py)
    3. supporting-evidence highlighting (highlight.py)
    4. abstract-body coherence feature  (feature_extractor.py)

We use mean-pooled last-hidden-state token embeddings -- a standard, simple
sentence-embedding technique -- rather than the [CLS] token alone, which is
known to produce weaker sentence representations without fine-tuning.

Note: bert-base-uncased (~440MB) downloads from HuggingFace Hub on first use
and is cached locally afterward, same as the DistilBART summarization model.
"""

import numpy as np
from functools import lru_cache

MODEL_NAME = "bert-base-uncased"


@lru_cache(maxsize=1)
def _load_bert():
    from transformers import BertTokenizer, BertModel
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model = BertModel.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model


def embed_texts(texts: list, batch_size: int = 8) -> np.ndarray:
    """Returns an (n, hidden_dim) array of mean-pooled BERT embeddings for each text."""
    import torch

    texts = [t if t and t.strip() else " " for t in texts]  # BERT can't embed empty strings
    tokenizer, model = _load_bert()
    all_embeddings = []

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            encoded = tokenizer(batch, padding=True, truncation=True,
                                 max_length=256, return_tensors="pt")
            output = model(**encoded)
            token_embeddings = output.last_hidden_state  # (batch, seq_len, hidden)

            # mean-pool over real (non-padding) tokens only
            mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
            summed = torch.sum(token_embeddings * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            mean_pooled = summed / counts
            all_embeddings.append(mean_pooled.cpu().numpy())

    return np.vstack(all_embeddings)


def embed_text(text: str) -> np.ndarray:
    return embed_texts([text])[0]


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def bert_similarity(text_a: str, text_b: str) -> float:
    """Semantic similarity between two texts using BERT embeddings, 0-1 range."""
    if not text_a.strip() or not text_b.strip():
        return 0.0
    embeddings = embed_texts([text_a, text_b])
    return cosine_sim(embeddings[0], embeddings[1])
