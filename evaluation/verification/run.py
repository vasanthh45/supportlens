"""One live pass using the Stage 8 runner, separate inputs and separate output."""
import json
from pathlib import Path
from unittest.mock import patch

from evaluation import evaluate
from src import generation

HERE = Path(__file__).parent
original = generation.ask
diagnostics = []


def checked_ask(question, engine):
    codes = []
    result = original(question, engine, diagnostic=codes.append)
    diagnostics.append(codes)
    return result


if __name__ == "__main__":
    evaluate.QUESTIONS = json.loads((HERE / "questions.json").read_bytes())
    assert len(evaluate.QUESTIONS) == 10
    evaluate.OUTPUT = HERE / "results.json"
    with patch.object(generation, "ask", checked_ask):
        evaluate.run()
    rows = json.loads(evaluate.OUTPUT.read_bytes())
    for row, codes in zip(rows, diagnostics, strict=True):
        row["validation_codes"] = codes
    evaluate.OUTPUT.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf8")
