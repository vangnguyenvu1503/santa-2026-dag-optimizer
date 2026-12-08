# Santa 2026 - Project Progress

## Current Milestone
- **Git Anchor:** `0bfbcd6` (scaffold + rules + verified baseline)
- **Best Local Score:** **388,183** (1,000/1,000 valid, max 730 instructions, max 10,818 bytes; `sample_submission.csv` = 1,490,379)
- **Best Kaggle LB:** **388,183** (ref `59496082`, `SubmissionStatus.COMPLETE` — local `verifier.py` matches Kaggle scoring)
- **Tests:** 33/33 `pytest` passed
- **Deadlines:** Merger Jan 21, 2027 | Final Jan 28, 2027 (max 100 subs/day)

## Core Architecture Map
- `docs/problem.md` — Competition specification, schemas, and key rules
- `src/verifier.py` — Exact 48-register simulator & strict submission validator
- `src/solvers/base.py` — Unified `BaseSolver` interface
- `src/solvers/baseline.py` — Adaptive power-of-two radix Horner solver (1.01s runtime)
- `src/solvers/search_template.py` — Templates for Beam Search, DP/DAG chains, and C++ binary adapter
- `src/merger.py` — Atomic case-by-case merger into `submissions/best_merged.csv`
- `src/run_exp.py` — Experiment CLI with verification, `runs/history.jsonl` logging, and `--merge`
- `tests/test_verifier.py` — Edge-case and contract test suite

## Experiment Log
| Date | Run / Solver | Practice Score | Puzzles Score | LB | Status / Takeaway |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-07 | `baseline` (radix Horner) | - | 388,183 | 388,183 | Verified exact parity between local `verifier.py` and Kaggle LB |

## Failed / Discarded Ideas
- _(None yet — record failed approaches and root causes here to avoid repeating them)_

## Next Priority Steps (Post-Dec 29)
1. Run EDA on `data/practice_puzzles.csv` (200 rows) and `data/puzzles.csv` (1,000 rows): measure gap between `baseline` and `lower_bound` per `family`, target count, bit-length, and `value_limit`.
2. Target the highest-cost families first with specialized solvers (shared-subexpression DAG / addition-multiplication chains / beam search) merged via `src/merger.py`.
3. Move bottleneck search loops to C++ via `CppSolverAdapter` once algorithm design stabilizes.
