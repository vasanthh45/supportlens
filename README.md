# SupportLens — RAG-Powered Technical Support Assistant

A final-year Computer Science portfolio project exploring how a support assistant can answer questions from official OPNsense guides and show where each step came from.

**Live demo** · [Open SupportLens on Streamlit](https://supportlens.streamlit.app/)

> [!WARNING]
> **Educational demonstration only.** SupportLens is unsuitable for production support. Verify every recommendation against the [official OPNsense documentation](https://docs.opnsense.org/) before changing a system. A genuine citation can still accompany the wrong advice.

## Why build it?

When a gateway goes offline, finding the right diagnostic procedure can mean searching several manuals. SupportLens lets a user describe the symptom, read numbered steps and open the relevant sections to check them. It can also decline questions or explain which details the guides leave unanswered.

![SupportLens question form and example questions](desktop.png)

[Desktop answer](desktop-answer.png) · [Mobile home](mobile.png) · [Mobile answer](mobile-answer.png)

The answer screenshots use a mocked gateway response to demonstrate the interface. The evaluation below used live Groq calls.

## How it works

Retrieval-augmented generation (RAG) gives a language model relevant passages before asking it to answer.

```text
5 official HTML guides → 50 section-aware chunks → MiniLM vectors → FAISS index
                                                                       ↓
Question → MiniLM vector → compare with stored vectors → top 3 passages
                                                               ↓
                  Answer with source links ← validation ← Groq GPT-OSS-20B
```

1. [Ingestion](src/ingest.py) uses Requests and BeautifulSoup to extract text, warnings, lists and commands. Each chunk keeps its document title, section heading and official link.
2. [Embedding](src/embeddings.py) uses Sentence Transformers and CPU PyTorch to encode text into 384 numbers with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Inputs over 256 tokens are rejected to avoid silent truncation.
3. [Retrieval](src/retrieval.py) uses FAISS IndexFlatIP and normalized vectors for cosine similarity. Expand the evidence to inspect all three results. Similarity measures text relevance, not factual confidence.
4. [Generation](src/generation.py) asks Groq for steps grounded in the passages. Python checks the cited IDs and quotes, then looks up links locally. Potentially disruptive steps receive a warning.
5. [Streamlit](app.py) displays answers, partial answers, refusals and errors. It caches the model and index. A shared in-memory budget defaults to 50 attempts per rolling day with 20 seconds between calls. Restarting the process resets this local counter.

## Run locally

Use Git and **64-bit Python 3.12**. A CPU is sufficient. Run these commands from a terminal with Python 3.12 available as `python`.

```sh
git clone https://github.com/vasanthh45/supportlens.git
cd supportlens
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS/Linux. The pinned CPU wheels target Windows and Linux x86-64.

```sh
python -m pip install -r requirements.txt
```

The [index](data/index/chunks.faiss) and [metadata](data/index/metadata.json) are included. Load only trusted FAISS files. The first search needs internet access to download the pinned MiniLM model (about 92 MB).

### Configure Groq

Create a key in the [Groq console](https://console.groq.com/keys) using the Free plan. Skip paid upgrades. Keep your key out of source control, screenshots and chat.

- **Windows** — Add `GROQ_API_KEY` under Windows user environment variables, then reopen your terminal and reactivate the environment.
- **Streamlit Secrets** — Alternatively, set the top-level `GROQ_API_KEY` in your private Streamlit secrets settings. The app checks the environment first. The [.env.example](.env.example) file contains placeholders only. The app does not automatically read a local .env file.

```sh
python -m streamlit run app.py
```

Open the local address printed by Streamlit. Select **Offline gateway** or type a question, then choose **Get Answer**. Questions and retrieved excerpts go to Groq. Do not submit passwords, confidential logs or sensitive network details.

## Evaluation

The original evaluation and the later reliability check used **different questions**. Their percentages cannot establish a change in overall accuracy.

| Measure | [Baseline](evaluation/summary.md) | [Separate verification](evaluation/verification/summary.md) |
|---|---:|---:|
| Live questions | 30 | 10 |
| Fully correct | 19/30 (63.3%) | 5/10 (50%) |
| Partially correct | 1/30 (3.3%) | 2/10 (20%) |
| Incorrect, including errors | 10/30 (33.3%) | 3/10 (30%) |
| Recall@3 | 22/22 (100%) | 6/8 (75%) |
| Correct refusals on unsupported questions | 7/7 | 2/2 |
| Mixed questions handled correctly | 0/2 | 1/2 |
| Response validation failures | 9/30 | 0/10 |

Recall@3 asks how much of the designated evidence appeared in the top three results. Each eligible question had one reference chunk. Correctness was reviewed manually against required facts and source support. Partial credit is listed separately. Correct refusals count toward the overall score.

The baseline averaged **1.62 seconds** per request including errors, excluding startup and pacing. It answered 11 of 20 fully answerable questions correctly and rejected one injection attempt. The nine validation failures prompted changes to technical notation checks and partial-answer formatting. In verification, the assistant still recommended the wrong gateway setting after retrieval missed the right passage. These small samples cannot establish general reliability or security.

[Baseline questions](evaluation/questions.json) · [Baseline results](evaluation/results.json) · [Verification questions](evaluation/verification/questions.json) · [Verification results](evaluation/verification/results.json)

## Tests and reproducibility

Run `python -m evaluation.evaluate` to summarize saved baseline results offline. Live evaluation consumes quota. The runners protect existing results from overwriting.

**53 automated tests passed** locally on Windows with Python 3.12. Tests cover extraction, retrieval, generation, error handling, citations, request limits and UI states. Groq is mocked in automated tests.

For a fresh clone, use a separate working copy for the full suite. The ingestion tests need the original HTML and tokenizer cache. The first command below downloads them and regenerates local data files from current pages, which may differ from the evaluated snapshot.

```sh
python -m src.ingest --download
python -m src.retrieval
python -m pytest -q
```

To rebuild only the index from the bundled [chunks](data/chunks.json), run `python -m src.retrieval` without refreshing the documents.

## Documentation credits

The [source register](data/sources.json) records the five official sections, original URLs and checksums. Documentation © 2016–2026 Deciso B.V. and the contributors named in the [complete BSD-2-Clause notice and disclaimer](data/OPNsense-LICENSE.txt). Retain that notice when redistributing documentation or derived data. The documentation licence applies to the documentation. This independent student project has no official OPNsense endorsement.

## AI assistance

OpenAI Codex assisted with implementation, debugging, interface design, test preparation, evaluation review and documentation. The student directed the scope, reviewed each stage and personally tested the application. The application itself uses Groq-hosted GPT-OSS-20B for answers.
