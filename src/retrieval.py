"""Build with python -m src.retrieval. Load once and reuse for searches."""
import hashlib
import json
from pathlib import Path

import faiss
import numpy as np

from .embeddings import DIM, NAME, REVISION, embed_documents, embed_question
from .ingest import DATA

INDEX_DIR = DATA / "index"
FIELDS = ("chunk_id", "document_title", "section_heading", "text", "source_url")


def validate_chunks(chunks):
    if not chunks or any(not isinstance(c, dict) or
                         not all(isinstance(c.get(k), str) and c[k].strip() for k in FIELDS)
                         for c in chunks):
        raise ValueError("Missing or incomplete chunk metadata.")
    if len({c["chunk_id"] for c in chunks}) != len(chunks):
        raise ValueError("Duplicate chunk IDs.")


def checksum(index_bytes, chunks):
    # Bind the exact row order and content to the saved vector file.
    records = json.dumps(chunks, sort_keys=True).encode()
    return hashlib.sha256(index_bytes + records).hexdigest()


def build_index(chunks, folder=INDEX_DIR):
    validate_chunks(chunks)
    vectors = embed_documents(chunks)
    index = faiss.IndexFlatIP(DIM)
    index.add(vectors)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    binary = faiss.serialize_index(index).tobytes()
    metadata = dict(model=NAME, revision=REVISION, dimensions=DIM,
                    count=index.ntotal, checksum=checksum(binary, chunks), chunks=chunks)
    (folder / "chunks.faiss").write_bytes(binary)
    (folder / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


class Retriever:
    def __init__(self, folder=INDEX_DIR):
        folder = Path(folder)
        try:
            binary = (folder / "chunks.faiss").read_bytes()
            meta = json.loads((folder / "metadata.json").read_bytes())
        except FileNotFoundError as exc:
            raise FileNotFoundError("Missing index or metadata. Run python -m src.retrieval.") from exc
        self.chunks = meta.get("chunks")
        validate_chunks(self.chunks)
        if (meta.get("model") != NAME or meta.get("revision") != REVISION
                or meta.get("dimensions") != DIM or meta.get("count") != len(self.chunks)
                or meta.get("checksum") != checksum(binary, self.chunks)):
            raise ValueError("Index and metadata mismatch. Rebuild the index.")
        self.index = faiss.deserialize_index(np.frombuffer(binary, dtype=np.uint8))
        if (not isinstance(self.index, faiss.IndexFlatIP) or self.index.d != DIM
                or self.index.ntotal != len(self.chunks)):
            raise ValueError("Unexpected index type, dimensions or count.")

    def search(self, question, top_k=3):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Enter a non-empty question.")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        query = embed_question(question.strip())
        scores, rows = self.index.search(query, min(top_k, self.index.ntotal))
        return [dict(self.chunks[row], score=float(score))
                for score, row in zip(scores[0], rows[0])]


if __name__ == "__main__":
    records = json.loads((DATA / "chunks.json").read_bytes())
    build_index(records)
    saved = Retriever()
    print(f"Saved and reloaded {saved.index.ntotal} vectors of dimension {saved.index.d}.")
