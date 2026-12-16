"""Offline checks against the downloaded snapshot and tokenizer."""
import json
from pathlib import Path

import pytest
from bs4 import BeautifulSoup

from src import ingest


def test_reject_wrong_page():
    with pytest.raises(ValueError):
        ingest.article(b"<html>Service unavailable</html>", "Support")
    with pytest.raises(ValueError):
        ingest.article((ingest.DOCS / "support.html").read_bytes(), "Gateways")


def test_main_content():
    raw = (ingest.DOCS / "install.html").read_bytes()
    page = ingest.article(raw, ingest.PAGES["manual/install.html"])
    text = "\n".join(line for _, _, blocks in ingest.sections(page) for line in blocks)
    assert "Warning:" in text and "openssl sha256" in text
    assert "1. " in text and " | " in text
    assert "Built with Sphinx" not in text and "Previous" not in text
    assert not page.select(".headerlink, nav, footer")


def test_short_overlap_and_large_block():
    fits = lambda text: len(text.split()) <= 4
    assert list(ingest.chunk_section(["a b", "c", "d e"], fits)) == ["a b\nc", "c\nd e"]
    parts = list(ingest.chunk_section(["a b c d e f g h"], fits))
    assert all(fits(part) for part in parts)
    assert " ".join(parts) == "a b c d e f g h"


def test_metadata_and_token_limits():
    chunks, sources = ingest.build()
    tok, limit = ingest.tokenizer()
    assert limit == 256
    assert len(tok.encode("test " * 300).ids) > limit
    assert len(sources) == 5
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)
    assert len({c["text"] for c in chunks}) == len(chunks)
    for path, title in ingest.PAGES.items():
        raw = (ingest.DOCS / Path(path).name).read_bytes()
        soup = BeautifulSoup(raw, "html.parser")
        items = [c for c in chunks if c["document_title"] == title]
        assert items
        for chunk in items:
            url, anchor = chunk["source_url"].split("#")
            assert url == ingest.BASE + path
            section = soup.find("section", id=anchor)
            assert section and section.find(["h1", "h2", "h3"]).text.startswith(chunk["section_heading"])
            assert 0 < len(chunk["text"].split()) <= 200
            full = "\n".join([title, chunk["section_heading"], chunk["text"]])
            assert len(tok.encode(full).ids) <= limit


def test_rerun_overwrites_without_duplicates(tmp_path, monkeypatch):
    notice = "OPNsense-LICENSE.txt"
    (tmp_path / notice).write_bytes((ingest.DATA / notice).read_bytes())
    monkeypatch.setattr(ingest, "DATA", tmp_path)
    ingest.run()
    output = tmp_path / "chunks.json"
    first = output.read_bytes()
    assert json.loads(first)
    ingest.run()
    assert first == output.read_bytes()
