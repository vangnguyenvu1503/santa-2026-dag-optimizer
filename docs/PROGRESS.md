# Santa 2026 - Project Progress

## Current Milestone
- **Git Anchor:** `0bfbcd6` (scaffold + rules + verified baseline)
- **Best Local Score:** **388,183** (1,000/1,000 valid, max 730 instructions, max 10,818 bytes; `sample_submission.csv` = 1,490,379)
- **Best Kaggle LB:** **388,183** (ref `59496082`, `SubmissionStatus.COMPLETE` — local `verifier.py` matches Kaggle scoring)
- **Tests:** 49/49 `pytest` passed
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
| 2026-12-07 | `baseline` (radix Horner) | 78,755 | 388,183 | 388,183 | Verified exact parity between local `verifier.py` and Kaggle LB |
| 2026-12-16 | `cpp_dict_beam` (C++17 OpenMP) | 40,127 | - | - | 200/200 practice valid (`-49.0%` vs baseline, `7.59x` LB, `130.6s`) |
| 2026-12-16 | `cpp_rel_dag` (C++17 OpenMP) | 39,571 | - | - | 200/200 practice valid (`-49.8%` vs baseline, `-556` vs `cpp_dict_beam`, `7.48x` LB, `138.8s`) |

## Failed / Discarded Ideas
- _(None yet — record failed approaches and root causes here to avoid repeating them)_

## Next Priority Steps (Post-Dec 29)
1. Run EDA on `data/practice_puzzles.csv` (200 rows) and `data/puzzles.csv` (1,000 rows): measure gap between `baseline` and `lower_bound` per `family`, target count, bit-length, and `value_limit`.
2. Target the highest-cost families first with specialized solvers (shared-subexpression DAG / addition-multiplication chains / beam search) merged via `src/merger.py`.
3. Move bottleneck search loops to C++ via `CppSolverAdapter` once algorithm design stabilizes.

## EDA Summary (2026-12-16)
- Added `scripts/eda.py` and verified `BaselineSolver` (`200/200` valid on `practice_puzzles.csv`, `78,755` total vs `5,288` lower bound = `14.89x`, gap `73,467`; `1,000/1,000` valid on `puzzles.csv`, `388,183` total, top cost `730` on `scored_0051` & `scored_0729`).
- Largest practice gaps are in `independent` (`23,896`, `19.28x`), `mixed` (`21,386`, `16.77x`), and `shared` (`18,730`, `14.12x`), vs `multiplicative` (`9,406`, `9.10x`); `hard` tier accounts for `72,195` of the `73,467` total gap.
- On `puzzles.csv` (`26,902` targets, median `30` targets, median `47` max bits), `99.6%` (`996/1,000`) lack `1` in `starting_values` and `43.6%` (`436/1,000`) have tight `value_limit < 2 * max(targets)`; `11.3%` of targets are 1000-smooth, `57.8%` are `a*b ± c` (smooth `a,b>1`, `|c|<=64`), and `74.0%` (`739/998`) of multi-target puzzles share pairs (`gcd>1000` or `|Ti-Tj|<=1000`).
- Regression check: `python -m pytest` passed `33/33` tests (`4.91s`).

## Solver #1: `cpp_dict_beam` (2026-12-16)
- Implemented OpenMP-parallel C++17 dictionary + backward beam search solver (`src/cpp/dict_beam_solver.cpp` -> `bin/dict_beam_solver.exe`) with `__int128` safety, internal self-verifier, `R1`/`R2` tables, 1/2/3-op backward beam search, rolling target cache linking, and adaptive `(K, max_d)` sweep; added `BaseSolver.solve_batch`, `CppDictBeamSolver` (`src/solvers/cpp_dict_beam.py`), and `run_exp.py` batch integration.
- Verified `200/200` valid on `data/practice_puzzles.csv` in `130.64s` (max `354` ops, max `5,193` bytes): total instructions dropped from `78,755` to **`40,127`** (`-38,628`, **`-49.0%`**, `7.59x` LB vs baseline `14.89x`).
- Per-family savings vs baseline: `independent` `25,203 -> 12,510` (`-50.4%`), `mixed` `22,742 -> 11,665` (`-48.7%`), `multiplicative` `10,567 -> 5,941` (`-43.8%`), `shared` `20,158 -> 9,953` (`-50.6%`), `tiny` `85 -> 58` (`-31.8%`); spot checks: `practice_0004` `319 -> 162` (`-49.2%`), `scored_0051` `730 -> 355` (`-51.4%`).
- Added `tests/test_cpp_dict_beam.py` and verified `.venv\Scripts\python.exe -m pytest`: **`41/41` passed** (`38.95s`).

## Solver #2: `cpp_rel_dag` (2026-12-16)
- Implemented OpenMP-parallel C++17 Relation-DAG + Smooth-Factor solver (`src/cpp/rel_dag_solver.cpp` -> `bin/rel_dag_solver.exe`) with `__int128` safety, exact internal self-verifier, memoized `MiniBeam` (`R1`/`R2`/`R1 op R1` + 1000-smooth trial division + segmented `±256` sieve), pairwise additive/multiplicative/divisor/rational (Order A & B) + shared near-GCD virtual nodes, exact Edmonds' Chu-Liu arborescence, liveness-aware 48-register allocator, and exact tiny BFS; added `CppRelDagSolver` (`src/solvers/cpp_rel_dag.py`) and registered `cpp_rel_dag`.
- Verified `200/200` valid on `data/practice_puzzles.csv` in `138.78s` (max `363` ops, max `5,295` bytes): total instructions dropped to **`39,571`** (`-49.8%` vs baseline `78,755`, **`-556`** vs `cpp_dict_beam`'s `40,127`, `7.48x` LB).
- Per-family vs `baseline` / `cpp_dict_beam`: `shared` `20,158 / 9,953 -> 9,397` (`-556` vs `cpp_dict_beam`), `multiplicative` `10,567 / 5,941 -> 5,866` (`-75`), `tiny` `85 / 58 -> 50` (`-8`), `mixed` `22,742 / 11,665 -> 11,703` (`+38`), `independent` `25,203 / 12,510 -> 12,555` (`+45`); spot checks: `practice_0001` `325 -> 175`, `practice_0002` `568 -> 293`, `practice_0004` `319 -> 153`.
- Added `tests/test_cpp_rel_dag.py` and verified `.venv\Scripts\python.exe -m pytest`: **`49/49` passed** (`45.18s`).
