import json

import faiss
import numpy as np
import pytest

from src import retrieval
from src.embeddings import embed_documents, embed_question, load_model
from src.ingest import DATA


@pytest.fixture(scope="module")
def sample():
    return json.loads((DATA / "chunks.json").read_bytes())[::10]


@pytest.fixture
def saved(sample, tmp_path):
    retrieval.build_index(sample, tmp_path)
    return tmp_path


def test_embeddings(sample):
    assert load_model().device.type == "cpu"
    for vectors, size in [(embed_documents(sample), len(sample)), (embed_question("Setup?"), 1)]:
        assert vectors.shape == (size, 384)
        assert vectors.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    with pytest.raises(ValueError, match="tokens"):
        embed_question("router " * 300)


def test_saved_rows(saved, sample, monkeypatch):
    vectors = embed_documents(sample)
    monkeypatch.setattr(retrieval, "embed_documents", lambda _: pytest.fail("Re-embedding"))
    engine = retrieval.Retriever(saved)
    assert isinstance(engine.index, faiss.IndexFlatIP)
    assert engine.index.ntotal == len(sample)
    assert engine.index.d == 384
    assert engine.chunks == sample
    np.testing.assert_allclose(engine.index.reconstruct_n(0, len(sample)), vectors, atol=1e-5)


def test_search(saved, sample):
    engine = retrieval.Retriever(saved)
    question = "How do I install OPNsense?"
    results = engine.search(question)
    assert len(results) == 3
    expected = embed_documents(sample) @ embed_question(question)[0]
    for result, row in zip(results, np.argsort(-expected)):
        assert result["score"] == pytest.approx(expected[row], abs=1e-5)
        assert result == dict(sample[row], score=result["score"])
    assert len(engine.search(question, 1)) == 1
    assert len(engine.search(question, 100)) == len(sample)


def test_invalid_inputs(saved):
    engine = retrieval.Retriever(saved)
    for value in [None, "", "   "]:
        with pytest.raises(ValueError):
            engine.search(value)
    for value in [0, -1, 1.5, True]:
        with pytest.raises(ValueError):
            engine.search("Gateway?", value)


def test_bad_metadata(saved):
    path = saved / "metadata.json"
    meta = json.loads(path.read_bytes())
    for change in [dict(count=0), dict(dimensions=3), dict(chunks=meta["chunks"][::-1])]:
        path.write_text(json.dumps(meta | change), encoding="utf-8")
        with pytest.raises(ValueError, match="mismatch"):
            retrieval.Retriever(saved)


def test_missing_index(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m src.retrieval"):
        retrieval.Retriever(tmp_path)
