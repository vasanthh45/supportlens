"""CPU-only MiniLM embeddings for both documents and questions."""
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from .ingest import CACHE, MODEL, embedding_text

DIM = 384
NAME = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = MODEL.rstrip("/").split("/")[-1]


@lru_cache(maxsize=1)
def load_model():
    local = CACHE / "minilm"
    if (local / "modules.json").exists():
        return SentenceTransformer(str(local), device="cpu", local_files_only=True)
    return SentenceTransformer(NAME, revision=REVISION, device="cpu")


def encode(texts):
    if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Provide non-empty text to embed.")
    model = load_model()
    # Count special tokens too, before Sentence Transformers can truncate.
    lengths = model.tokenizer(texts, truncation=False, padding=False)["input_ids"]
    limit = model.max_seq_length
    if any(len(ids) > limit for ids in lengths):
        raise ValueError(f"Input exceeds {limit} tokens. Shorten the question or chunk.")
    vectors = model.encode(texts, batch_size=8, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False)
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if vectors.shape != (len(texts), DIM) or not np.allclose(
            np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError("Expected unit-length 384-dimensional embeddings.")
    return vectors


def embed_documents(chunks):
    return encode([embedding_text(c["document_title"], c["section_heading"], c["text"])
                   for c in chunks])


def embed_question(question):
    return encode([question])
