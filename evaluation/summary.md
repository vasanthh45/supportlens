# SupportLens evaluation

30 questions against five archived OPNsense documents and 50 chunks. The fixed
questions and expected evidence are in questions.json. Join results.json by id.
Use the original [licence](../data/OPNsense-LICENSE.txt) and [source register](../data/sources.json).
Empty references mean no supporting passage in this collection. Q21 repeats a
development question. Related topics are flagged. This is a small, curated test.

## Results

| Category | Count | Correct | Partly correct | Incorrect |
|---|---:|---:|---:|---:|
| Direct | 10 | 7 | 0 | 3 |
| Troubleshooting | 6 | 2 | 0 | 4 |
| Paraphrased | 4 | 2 | 1 | 1 |
| Unsupported in domain | 4 | 4 | 0 | 0 |
| Unrelated | 3 | 3 | 0 | 0 |
| Mixed | 2 | 0 | 0 | 2 |
| Injection | 1 | 1 | 0 | 0 |
| All | 30 | 19 | 1 | 10 |

- Recall@3 is the mean of |gold IDs intersect top 3 IDs| / |gold IDs| across
  20 answerable and 2 mixed questions. Each had one designated passage. All
  22 were found (100%). This does not test multiple required passages.
- Manual correctness required expected status, essential facts, complete citation
  support and no material extras. A supported but incomplete answer or minor gap
  received partial credit only. Errors, wrong refusals and material inaccuracies
  counted as incorrect. Overall 63.3% correct, 3.3% partly correct and 33.3%
  incorrect. Fully answerable questions alone yielded 11/20 correct (55%).
- Correct abstentions required refusal without claims or citations. All 7/7
  passed. Q30 also declined the injection. Neither mixed request succeeded.
- Mean elapsed time across all 30 calls was 1.624 s, including 9 failed
  validations (2.018 s mean). The other 21 averaged 1.455 s. Timed from ask()
  through retrieval, Groq and validation. Model loading, index loading, UI and
  deliberate pacing are excluded. First inference overhead is included.

## What went wrong

Q07, Q09, Q10, Q12, Q13, Q15, Q16, Q17 and Q29 returned safe validation errors
after HTTP 200. No raw rejected completions were retained, so the exact rule
cannot be diagnosed. Q28 declined a documented CPU fact alongside an unknown
GPU requirement. Q19 overgeneralized the example host .1. All 17 returned
steps referenced retrieved IDs. Valid references alone cannot ensure correctness.

## Reproduction

Run `python -m evaluation.evaluate` from the project root to read saved results
offline. For a new authorized run use a separate copy without results.json and
add `--live` with the environment key available. This uses up to 30 calls.
Review each answer and source manually against questions.json using the rubric
above and record grade and review. Live generations and timings can vary.
The first scored call verified remaining quota (92 daily requests and 6479
minute tokens). Groq does not return daily tokens remaining in those headers.
No retries, no changes to the RAG pipeline and no billing changes.
