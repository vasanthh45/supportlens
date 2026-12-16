import json
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest
from src import generation as gen
from src.limits import Budget


def test_steps():
    chunks = json.loads((gen.DATA / "chunks.json").read_bytes())[:2]
    chunks[1]["text"] = "Only as a last resort, reinstall the appliance."
    steps = [dict(answer=text, citations=[dict(id=c["chunk_id"], quote=c["text"])])
             for c, text in zip(chunks, ["Check settings.", "Reinstall the appliance."])]
    def check():
        return gen.checked_steps(json.dumps(dict(steps=steps, status="answered")), chunks)
    assert [s["warning"] for s in check()["steps"]] == [False, True]
    assert gen.RISK.search("Factory reset")
    assert check()["steps"][1]["text"] == chunks[1]["text"]
    assert check()["steps"][1]["sources"][0]["chunk_id"] == chunks[1]["chunk_id"]
    steps[1]["citations"] = []
    with pytest.raises(ValueError):
        check()


def test_limits():
    for limit in [1, 10]:
        budget = Budget(limit)
        budget.reserve()
        with pytest.raises(gen.GenerationError):
            budget.reserve()


@pytest.mark.parametrize("status", ["answered", "partial", "unsupported", "error"])
def test_ui(monkeypatch, status):
    chunk = json.loads((gen.DATA / "chunks.json").read_bytes())[0]
    result = dict(status=status, answer="Test response", retrieved_chunks=[dict(chunk, score=0.4)],
                  steps=[dict(text="Factory reset", warning=True, sources=[chunk])])
    fake = Mock(return_value=result)
    monkeypatch.setattr(gen, "ask", fake)
    monkeypatch.setattr("src.retrieval.Retriever", Mock())
    app = AppTest.from_file(str(gen.DATA.parent / "app.py"), default_timeout=90).run()
    assert not app.exception
    app.button[3].click().run()
    assert "restarting" in app.text_area[0].value
    app.button[4].click().run()
    app.run()
    assert not app.exception and fake.call_count == 1
    if status in ("answered", "partial"):
        assert app.warning and sum(chunk["source_url"] in m.value for m in app.markdown) == 2
        assert ("Partial" in app.subheader[0].value) == (status == "partial")
    else:
        assert app.error if status == "error" else app.info
