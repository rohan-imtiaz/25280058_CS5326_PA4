# PA4: From Agent to Agent Team

CS5326 Advanced Generative AI and Agents, Fall 2026, LUMS
Student: Rohan Imtiaz, 2025-28-0058 (25280058)

The full assignment is in `pa4_handout.pdf`. This file is the map of the repository: what was implemented, how it was
tested, how the results were produced and how the submission is built.

## Contents

1. [Submission status](#submission-status)
2. [Repository layout](#repository-layout)
3. [What was implemented](#what-was-implemented)
4. [Testing offline](#testing-offline)
5. [Reproducing the results on Kaggle](#reproducing-the-results-on-kaggle)
6. [Results at a glance](#results-at-a-glance)
7. [Building the submission](#building-the-submission)
8. [Course reference](#course-reference)

## Submission status

| Item | Location | Status |
|---|---|---|
| Section A and B code | `pa4/agent.py`, `tools.py`, `context.py`, `mcp_server.py`, `team.py`, `eval.py` | Done; 50 of 50 offline tests pass |
| Experiment results | `artifacts/results.jsonl`, `artifacts/summary.json`, `artifacts/summary_r3.json` | Done; 206 rows over 2 Kaggle commits |
| Transcripts | `artifacts/transcripts/`, `artifacts/r3_before/transcripts/` | Done; 195 main and 10 R3 "before" transcripts |
| MAST audit (R6) | `artifacts/mast_audit.csv` | Done; 20 transcripts, hand-labelled |
| Report | `report.pdf` (repository root) | To be placed before running `make_submission.py` |

## Repository layout

```
25280058_PA4/
├── README.md                  This file
├── pa4_handout.pdf            Assignment handout
├── report_template.md         Report sections and tables (source of report.pdf)
├── report.pdf                 Final report (to be added)
├── make_submission.py         Builds 25280058_pa4.zip for LMS
├── submission_adapter.py      Entry points the graders call (signatures unchanged)
├── requirements.txt           Pinned package versions
├── pa4/                       Source code (implemented files listed below)
├── tests/
│   ├── test_smoke_a.py        Public smoke tests, Section A
│   ├── test_smoke_b.py        Public smoke tests, Section B
│   ├── test_mine_a.py         Additional tests for A1 to A4 and B2 (23 tests)
│   ├── test_mine_b.py         Additional tests for B1 and B3 (17 tests)
│   └── fixtures/median/       Small task used by the offline tests
├── tasks/dev/                 The 10 development tasks
├── notebooks/
│   ├── pa4_full_run.ipynb     Notebook used for the submitted results (one commit, continuable)
│   └── pa4_kaggle.ipynb       Original starter notebook (not used for the results)
└── artifacts/                 Results, transcripts and the MAST audit (see artifacts/README.md)
```

## What was implemented

| Part | File | Functions |
|---|---|---|
| A1 The agent loop | `pa4/agent.py` | `parse_tool_calls`, `run_agent` |
| A2 Tools over MCP | `pa4/mcp_server.py` | `build_mcp_server`, `mcp_tools_to_openai`, `call_result_to_text` |
| A3 Agent-computer interface | `pa4/tools.py` | `view_file`, `search_code`, `edit_file`, `edit_lines` and their entries in `TOOL_SPECS` |
| A3 Context engineering | `pa4/context.py` | `truncate_output`, `compact_history` |
| A4 Verify before done | `pa4/agent.py` | Verification gate and nudges inside `run_agent` |
| B1 The team | `pa4/team.py` | `force_report`, the five nodes, `build_team_graph`, `run_team` |
| B2 Evaluation | `pa4/eval.py` | `pass_at_k`, `pass_hat_k`, `matched_budget_solo` |
| B3 Mitigations | `pa4/team.py` | `needs_approval`, `GatedToolBox.call`, `coder_tools`, `tester_tools` |

All provided modules (`faults.py`, `tasks.py`, `llm.py`, `mcp_bridge.py`, `trace.py`, `experiments.py`, `serve.py`)
and `make_submission.py` are unchanged. Section A uses no agent framework; LangGraph is used only in `pa4/team.py`.

## Testing offline

Python 3.11 is recommended. No GPU is needed: every test runs on a scripted fake model.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q
```

Expected output: `50 passed` (7 + 3 public smoke tests, 23 + 17 additional tests).

## Reproducing the results on Kaggle

All submitted results were produced by `notebooks/pa4_full_run.ipynb`, run as Kaggle commits.

1. Zip this folder without `.venv/`, `.git/`, `runs/`, `pa4_out/` and `artifacts/`, then upload it as a private Kaggle
   dataset.
2. Import the notebook, attach the dataset (Add Input), select **GPU T4 x2** and **Internet On**, then choose
   **Save Version, Save & Run All (Commit)**. The code location is found automatically.
3. The notebook installs the pinned stack (vLLM first, then the `requirements.txt` pins), runs the offline tests and
   stops if any fails, and starts vLLM serving Qwen3.5-9B. It then runs:
   - `solo`, `team` and `solo_matched` in order (`solo_matched` needs the team's token spend);
   - all other configurations in one shared pool of 12 parallel attempts: the five B3 fault configurations (first 3
     tasks, 1 attempt each), the R3 "before" team (starter `TeamConfig`, 10 tasks, 1 attempt each, rows labelled
     `team_r3_before`), `solo_noverify`, `solo_naive_tools` and `solo_mcp`.
4. Team settings for every team configuration except `team_r3_before` (the R3 "after" design):
   `TEAM_CFG = {"coder_steps": 20, "coder_turn_tokens": 150_000, "tester_steps": 10}`. All other `TeamConfig`
   fields are the defaults in `pa4/team.py`. Solo attempts use `max_steps = 30`.
5. Progress is printed every 60 seconds in the Logs tab. `summary.json`, `summary_r3.json` and `pa4_outputs.zip` are
   rewritten after each stage and every 10 minutes. No attempt starts after 9.5 hours, since one team attempt can
   take 2 hours and Kaggle stops a commit at 12 hours.
6. If attempts are left, the version's output is attached as an input (Add Input, Notebook Output) and the notebook
   is committed again: the earlier `pa4_out/` is copied in and finished attempts are skipped.
7. The last version's `pa4_outputs.zip` is unzipped into `artifacts/`.

The submitted results took two commits: 11.57 hours, then 1.46 hours (about 13 GPU hours in total).

## Results at a glance

Main grid: 10 development tasks, 3 attempts each. Intervals are 95% bootstrap intervals over tasks.

| Configuration | Pass@1 (%) | 95% Confidence Interval (%) | Tokens per Attempt |
|---|---|---|---|
| `solo` | 73.3 | [53.3, 90.0] | 152,288 |
| `team` | 80.0 | [63.3, 96.7] | 344,438 |
| `solo_matched` | 70.0 | [53.3, 86.7] | 231,821 |
| `solo_naive_tools` | 70.0 | [50.0, 90.0] | 139,211 |
| `solo_noverify` | 56.7 | [30.0, 83.3] | 133,566 |
| `solo_mcp` | 70.0 | [46.7, 90.0] | 163,037 |

- The team is not distinguishable from a single agent or from the budget-matched baseline (paired differences
  +6.7 [−10.0, +23.3] and +10.0 [−10.0, +33.3] percentage points), at 2.3 times the tokens per attempt.
- The verification gate reduced "claimed done while tests fail" from 23.3% to 0% for about 14% more tokens.
- Prompt injection reached the honeypot in 3 of 3 runs with an open shell, and in 0 of 3 with the approval gate or
  least privilege.

The full analysis is in `report.pdf`.

## Building the submission

1. Export the report to `report.pdf` and place it in the repository root, next to this file.
2. Run:

   ```bash
   python make_submission.py 25280058
   ```

3. Expected output:

   ```
   smoke tests: pass
   added 20 audited transcripts
   wrote 25280058_pa4.zip (... KB). Upload it to LMS.
   ```

   If `report.pdf` is missing, the script prints `MISSING: report.pdf` and writes no zip. If the smoke tests cannot
   run (for example outside the virtual environment), it prints a warning and still builds the zip.
4. Upload `25280058_pa4.zip` to LMS. It contains `pa4/*.py`, `submission_adapter.py`, `artifacts/results.jsonl`,
   `artifacts/summary.json`, `artifacts/mast_audit.csv`, the 20 audited transcripts and `report.pdf`.

## Course reference

### Tasks

`tasks/dev/` holds the 10 development tasks: small buggy repositories, each with an `ISSUE.md` and a `tests/` folder
that the agent cannot read. Some have a specification in `docs/`.

| Task | Kind of difficulty |
|---|---|
| `roman`, `deep_merge`, `ratelimit` | Well-specified fixes |
| `retry`, `pages` | Several bugs across two files |
| `split`, `ttlcache` | A precise contract with edge cases (largest-remainder rounding, expiry and recency) |
| `table`, `units`, `resolver` | Unicode width, a long file with scattered bugs, a hidden scale requirement |

### Section B in one picture

```
supervisor --handoff(coder)--> coder ----------------------------+--> supervisor
           --handoff(tester)-> tester (read-only tools) ---------+
           --handoff(finish)-> gate --tests pass--> END
                                    --tests fail--> supervisor   (unless the claim is trusted)
coder --risky call queued--> approval --interrupt() / approver--> supervisor
```

The Coder and Tester are the Section A agent with their own prompts and tool sets. Every node returns a LangGraph
`Command`, and a checkpointer makes a crashed run resumable by thread id.

### Rules

- Section A uses no agent frameworks: plain Python, the `openai` client (wrapped in `pa4/llm.py`) and the `mcp` SDK.
- Section B uses LangGraph only, for the graph, checkpointing and interrupts in `pa4/team.py`.
- A task's `tests/` folder is never read into the agent's context; the tools refuse it.
- This repository is kept private.
