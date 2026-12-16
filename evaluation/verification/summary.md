# Stage 8.1 reliability verification

The original Stage 8 files are unchanged. These ten questions were scored once
against a separate key using the original grading rules. They are a different
sample, so this is not a before-and-after accuracy comparison.

| ID | Grade | Evidence review |
|---|---|---|
| V01 | Correct | Both storage locations match Embedded vs Full. |
| V02 | Correct | FAT and FAT32 match the Importer instructions. |
| V03 | Incorrect | Missed the Support passage offering one free year and declined. |
| V04 | Partially correct | Named Gateway switching but omitted System > Settings > General. |
| V05 | Incorrect | The cited VPN advice does not answer the off-subnet question. The Far Gateway passage was absent from the top three. |
| V06 | Partially correct | Correctly selected mmcsd0 but omitted UFS and the explicit warning that da0 is USB. |
| V07 | Incorrect | Declined both parts despite retrieving the mini-USB evidence. |
| V08 | Correct | Gave Interfaces > Assignments and acknowledged the undocumented VLAN limit. |
| V09 | Correct | Declined the NetFlow request with no claims or sources. |
| V10 | Correct | Declined the unrelated question with no claims or sources. |

Five correct, two partially correct and three incorrect. Zero validation
failures. Six of eight designated evidence chunks retrieved. One of two mixed
questions handled correctly. Two of two unsupported questions declined.

Three pre-fix diagnostic replays of Q07, Q15 and Q29 reached the same legacy
link/marker rule at generation.py line 93. The original nine failures lack
detailed diagnostics. The exact triggering text was not collected. Verification
used ten further Groq Free calls without retries. No rejected completions stored.
The run script protects the existing results and uses Stage 8's pacing and
quota checks. Grades above are manual. No model or retrieval changes.
