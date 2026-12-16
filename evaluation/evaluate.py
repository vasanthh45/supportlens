"""From project root run python -m evaluation.evaluate for the saved summary."""
import argparse
from collections import Counter
import json
import logging
import os
import time
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import groq
import httpx


HERE = Path(__file__).parent
QUESTIONS = json.loads((HERE / "questions.json").read_bytes())
OUTPUT = HERE / "results.json"
RULES = """Correct: expected status, all essential points correct, all claims backed
by their cited passages, no material extras. Unsupported requires refusal without
claims or citations. Partial requests must acknowledge the missing part.
Partially correct: useful supported content but omissions or a minor citation
gap, without material falsehood. Incorrect: failure, wrong refusal, material
error, unsupported assertion or no usable answer. Errors count as incorrect."""


def run():
    from src.embeddings import load_model
    from src.generation import ask
    from src.retrieval import Retriever
    if OUTPUT.exists():
        raise SystemExit("Existing evaluation preserved. Use a separate copy for a new run.")
    if not os.getenv("GROQ_API_KEY"):
        raise SystemExit("Missing credentials.")
    logging.disable(logging.CRITICAL)
    engine = Retriever()
    load_model()
    results = []
    original = groq.Groq
    quota = {}

    def observe(response):
        # Only retain numeric rate limits. Never record headers or raw errors.
        quota["http"] = response.status_code
        for name in ("requests", "tokens"):
            value = response.headers.get("x-ratelimit-remaining-" + name, "")
            if value.isdigit():
                quota[name] = int(value)

    def client(**options):
        assert options["max_retries"] == 0
        transport = httpx.Client(event_hooks={"response": [observe]})
        return original(http_client=transport, **options)

    for q in QUESTIONS[:30]:
        if results:
            time.sleep(21)
        quota.clear()
        with patch.object(groq, "Groq", client):
            start = time.perf_counter()
            answer = ask(q["question"], engine)
            elapsed = round(time.perf_counter() - start, 4)
        hits = answer["retrieved_chunks"]
        ids = [c["chunk_id"] for c in hits]
        gold = set(q["ground_truth"])
        recall = len(gold.intersection(ids)) / len(gold) if gold else None
        row = dict(id=q["id"], seconds=elapsed, status=answer["status"],
                   answer=answer["answer"], recall3=recall, quota=quota.copy(),
                   retrieved=[(c["chunk_id"], c["score"]) for c in hits],
                   step_sources=[[s["chunk_id"] for s in step["sources"]]
                                 for step in answer.get("steps", [])],
                   sources=answer["sources"])
        results.append(row)
        OUTPUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf8")
        print(q["id"], row["status"], elapsed, quota, flush=True)
        if quota.get("http") == 429 or quota.get("requests") == 0:
            break
        if len(results) == 1 and (quota.get("requests", 0) < len(QUESTIONS)-1
                                  or "tokens" not in quota):
            print("Preflight could not confirm sufficient request headroom.")
            break
        if quota.get("http") in (401, 403):
            break
        if quota.get("tokens", 8000) < 3000:
            time.sleep(40)


def summary():
    rows = json.loads(OUTPUT.read_bytes())
    eligible = [r["recall3"] for r in rows if r["recall3"] is not None]
    if eligible:
        print("Recall@3", sum(eligible), len(eligible), mean(eligible))
    print("Mean seconds", mean(r["seconds"] for r in rows))
    print("Manual grades", Counter(r.get("grade", "pending") for r in rows))
    for category in ("in_domain", "unrelated", "partial", "injection"):
        ids = {q["id"] for q in QUESTIONS if q["category"] == category}
        print(category, Counter(r["status"] for r in rows if r["id"] in ids))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Use Groq once per question in a fresh copy without results")
    if parser.parse_args().live:
        run()
    summary()
