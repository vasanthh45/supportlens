import json
from unittest.mock import Mock

import pytest
from src import generation as g


def reply(text, quote, status="answered"):
    return json.dumps(dict(status=status, steps=[dict(answer=text,
        citations=[dict(id="abc", quote=quote)])]))


def run(raw, evidence):
    engine = Mock()
    engine.search.return_value = [dict(chunk_id="abc", document_title="Test",
        section_heading="Setup", text=evidence, source_url="https://docs.opnsense.org/")]
    codes = []
    result = g.ask("Which key and what price?", engine, lambda _: raw, diagnostic=codes.append)
    return result, codes


@pytest.mark.parametrize("text", ["Press <ESC>", "System->Routes->Status",
    "System > Settings", "Use devmgmt.msc", "See /tmp/[interface]_router",
    "Use the GUI (HTTPS)"])
def test_technical_notation(text):
    result, codes = run(reply(text, text), text)
    assert result["status"] == "answered" and not codes


def test_punctuation():
    assert run(reply("Use the menu", 'Use "Settings"'), 'Use “Settings”')[0]["status"] == "answered"


@pytest.mark.parametrize("raw, code", [
    ("private diagnostic", "invalid_json"),
    ("{}", "invalid_schema"),
    (reply("Press <ESC>", "safe"), "unsafe_link_or_marker"),
    (reply("Visit example.org", "safe"), "unsafe_link_or_marker"),
    (reply("Visit https://bad.invalid", "safe"), "unsafe_link_or_marker"),
    (reply("Use [fake]", "safe"), "unsafe_link_or_marker"),
    (reply("Press Esc", "SAFE"), "quote_mismatch"),
    (reply("Press Esc", "safe").replace("abc","xyz"), "unknown_source")])
def test_safe_rejection(raw, code):
    result, codes = run(raw, "safe")
    assert codes == [code]
    assert result["answer"] == g.INVALID and not result["sources"]
    assert code not in str(result)


def test_partial_gap_has_no_invented_source():
    data = json.loads(reply("Press Esc", "Press Esc", "partial"))
    data["missing"] = ["price", "fabricated claim"]
    result, codes = run(json.dumps(data), "Press Esc")
    assert result["status"] == "partial" and not codes
    assert result["steps"][0]["sources"] and not result["steps"][1]["sources"]
    assert "price" in result["answer"] and "fabricated" not in result["answer"]
