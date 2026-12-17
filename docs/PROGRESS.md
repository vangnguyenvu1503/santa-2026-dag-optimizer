# Santa 2026 - Project Progress

## Current Milestone
- **Git Anchor:** `0bfbcd6` (scaffold + rules + verified baseline)
- **Best Local Score:** **163,564** (1,000/1,000 valid in `submissions/best_merged.csv`, max 330 instructions, max 4,795 bytes; `sample_submission.csv` = 1,490,379)
- **Best Kaggle LB:** **163,564** (verified local/LB parity matching `submissions/best_merged.csv` & `runs/history.jsonl` `20261217_052435_lns_opt` merge; earlier ref `167,694` / baseline `388,183`)
- **Tests:** 99/99 `pytest` passed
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
| 2026-12-17 | `cpp_growing_pool` (C++17 OpenMP) | 35,468 | 174,027 | - | 200/200 practice (`176.4s`, `6.71x` LB) & 1,000/1,000 puzzles valid (`174,027` merged) |
| 2026-12-17 | `cpp_pool_r2` (C++17 OpenMP) | 34,168 | 167,775 | 167,694 | 200/200 practice (`136.7s`, `6.46x` LB) & 1,000/1,000 puzzles valid (`425.4s`, merged `167,694`) |
| 2026-12-17 | `cpp_factor_mitm` (C++17 OpenMP) | 33,986 | - | - | 200/200 practice valid (`-56.8%` vs baseline, `-182` vs `cpp_pool_r2`, merged `33,859`, `6.40x` LB, `135.1s`) |
| 2026-12-17 | `cpp_hub_dag` (C++17 OpenMP) | 34,753 | - | - | 200/200 practice valid (`-55.9%` vs baseline, 4-way merged `33,819` `-40` vs 3-way, `21/200` strict wins, `151.9s`) |
| 2026-12-17 | `lns_optimizer` (post-opt v1) | 32,921 | 163,564 | 163,564 | 200/200 practice (`-898` vs 4-way merge `33,819`, `105.9s`) & 1,000/1,000 puzzles valid (`-4,130` vs `167,694`, `899/1,000` improved, `428.4s`) |
| 2026-12-17 | `lns_v2_optimizer` (post-opt v2 on v1) | 32,724 | - | - | 200/200 practice valid (`-58.4%` vs baseline, **`-197`** additional vs v1 `32,921`, `103/200` improved, `6.19x` LB, `115.8s`) |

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

## Solver #3: `cpp_growing_pool` (2026-12-17)
- Implemented OpenMP-parallel C++17 Growing Register Pool + Backward Beam + Direct Pool-Node Relation Linking solver (`src/cpp/growing_pool_solver.cpp` -> `bin/growing_pool_solver.exe`) with `__int128` safety, exact self-verifier, small seed sweep `K_seed in {6, 12, 18, 26}`, zero-waste harvesting of targets and intermediates into 46 pool registers with forward register renaming and medium-anchor-preserving replacement, incremental `R1`/Bloom/`TwoOp` bitmask/`ThreeOp` tables, backward beam (`beam_w=350`, `max_cost=18`, incl. `x*d<=vl` division trick), direct `P±delta`/`q*P±delta`/`(P/d)±delta`/Order A & B rational linking, ascending + greedy-cheapest-next target orderings, and exact tiny BFS/binary fallback; added `CppGrowingPoolSolver` (`src/solvers/cpp_growing_pool.py`) and registered `cpp_growing_pool`.
- Verified `200/200` valid on `data/practice_puzzles.csv` in `176.35s` (max `338` ops, max `4,943` bytes): total instructions dropped to **`35,468`** (`-55.0%` vs baseline `78,755`, **`-4,659`** vs `cpp_dict_beam`'s `40,127`, **`-4,103`** vs `cpp_rel_dag`'s `39,571`, `6.71x` LB; beats `cpp_rel_dag` on `183/200` puzzles, `17` ties, `0` losses).
- Per-family vs `baseline` / `cpp_dict_beam` / `cpp_rel_dag`: `independent` `25,203 / 12,510 / 12,555 -> 11,809`, `mixed` `22,742 / 11,665 / 11,703 -> 10,427`, `multiplicative` `10,567 / 5,941 / 5,866 -> 4,890`, `shared` `20,158 / 9,953 / 9,397 -> 8,292`, `tiny` `85 / 58 / 50 -> 50`; spot checks: `practice_0001` `151`, `practice_0002` `265`, `practice_0004` `125`, `scored_0051` `335`.
- Added `tests/test_cpp_growing_pool.py` and verified `.venv\Scripts\python.exe -m pytest`: **`57/57` passed** (`64.43s`).

## Solver #4: `cpp_pool_r2` (2026-12-17)
- Implemented OpenMP-parallel C++17 solver (`src/cpp/pool_r2_solver.cpp` -> `bin/pool_r2_solver.exe`) extending the 46+2 growing register pool with a 524,288-slot epoch-stamped flat `R2` hash table (`262,144` cap + 256 KB 3-bit blocked Bloom filter, zero stale-register invariant on eviction), `R3`/`R4` leaf terminals, unified `M in R1` 2/3/4/5-op jump scans, pairwise `P1 op P2 ± delta` linking, least-squares latent-base `H` discovery/injection, target-aware pool eviction, and verified post-pass backward DCE; added `CppPoolR2Solver` (`src/solvers/cpp_pool_r2.py`) and registered `cpp_pool_r2`.
- Verified `200/200` valid on `data/practice_puzzles.csv` in `136.66s` (max `333` ops, max `4,877` bytes): total instructions dropped to **`34,168`** (`-56.6%` vs baseline `78,755`, **`-1,300`** vs `cpp_growing_pool`'s `35,468`, `6.46x` LB; `169W/22T/9L` vs `cpp_growing_pool`; merged `cpp_growing_pool + cpp_pool_r2` = **`34,146`**, `-1,322`).
- Per-family vs `cpp_growing_pool`: `shared` `8,292 -> 7,788` (`-504`), `mixed` `10,427 -> 10,048` (`-379`), `independent` `11,809 -> 11,515` (`-294`), `multiplicative` `4,890 -> 4,767` (`-123`), `tiny` `50 -> 50`; spot checks: `practice_0001` `143` (`-8`), `practice_0002` `252` (`-13`), `practice_0004` `121` (`-4`), `practice_0005` `223` (`-7`), `scored_0051` `333` (`-2`).
- Added `tests/test_cpp_pool_r2.py` and verified `.venv\Scripts\python.exe -m pytest`: **`64/64` passed** (`93.04s`).

## Solver #5: `cpp_factor_mitm` (2026-12-17)
- Implemented OpenMP-parallel C++17 Factor-Guided MITM + Balanced Binary-Tree Split solver (`src/cpp/factor_mitm_solver.cpp` -> `bin/factor_mitm_solver.exe`) with 64-bit Montgomery deterministic Miller-Rabin (`{2..37}`), trial division up to `101`, bounded Brent's Pollard's Rho (batched GCD every 64 steps, per-puzzle memoized cache), 45-pool + 3-scratch (`s0, s1, s2`) architecture with epoch-stamped `R2` + full `R3` (`R2 op V` & `R1 op R1` into `s1` via `s2`), divisor-in-`R2`/`R3` jumps (`x`, `x ± r`, `x * d`, `x ± r1`), balanced binary-tree splits (`A * B ± r` with 2-scratch `B` sub-beam), puzzle-tailored factor-biased seed, and verified DCE; added `CppFactorMitmSolver` (`src/solvers/cpp_factor_mitm.py`) and registered `cpp_factor_mitm`.
- Verified `200/200` valid on `data/practice_puzzles.csv` in `135.07s` (max `334` ops, max `4,867` bytes): total instructions dropped to **`33,986`** (`-56.8%` vs baseline `78,755`, **`-182`** vs `cpp_pool_r2`'s `34,168`, `6.43x` LB, `92W/52T/56L` vs `cpp_pool_r2`); practice merged across `cpp_growing_pool + cpp_pool_r2 + cpp_factor_mitm` = **`33,859`** (`6.40x` LB, **`-287`** vs `gp+r2`'s `34,146`, improving `89/200` puzzles).
- Per-family vs `cpp_pool_r2` (and 3-way merged vs `gp+r2`): `mixed` `10,048 -> 9,970` (`-78`, merged `9,949`, `-96`), `shared` `7,788 -> 7,717` (`-71`, merged `7,677`, `-103`), `independent` `11,515 -> 11,491` (`-24`, merged `11,455`, `-59`), `multiplicative` `4,767 -> 4,758` (`-9`, merged `4,728`, `-29`), `tiny` `50 -> 50`; spot checks: `practice_0001` `143`, `practice_0002` `254`, `practice_0004` `117` (`-4`), `practice_0005` `219` (`-4`), `scored_0051` `330` (`-3`).
- Added `tests/test_cpp_factor_mitm.py` (incl. 60-bit prime/semiprime non-stall tests) and verified `.venv\Scripts\python.exe -m pytest`: **`72/72` passed** (`48.25s`).

## Solver #6: `cpp_hub_dag` (2026-12-17)
- Implemented OpenMP-parallel C++17 Joint Multi-Target Backward Hub-Harvesting solver (`src/cpp/hub_dag_solver.cpp` -> `bin/hub_dag_solver.exe`) with `__int128` safety, 45-pool + 3-scratch (`s0, s1, s2`) zero-`V_snap`-overwrite batch invariant, anti-collision/odd-diverse & standard seed sweep (`K_seed in {6, 12, 20, 28, 36}`), flat epoch-stamped `R2`/`TwoOp`/`ThreeOp` (`m >= 8`) tables, wide multi-target backward expansion (depth `<= 7`, `W_layer <= 600`, `~2,000` ancestors/target + `M in R1` jumps + direct target-to-target `R1`/`R2` links), flat cross-target `HubCollisionTable`, on-demand verified top-48 hub extraction with zero-waste intermediate harvesting, exact tiny BFS (`max_target <= 256, n_targets <= 8`), and verified DCE; added `CppHubDagSolver` (`src/solvers/cpp_hub_dag.py`) and registered `cpp_hub_dag`.
- Verified `200/200` valid on `data/practice_puzzles.csv` in `151.86s` (max `334` ops, max `4,891` bytes): standalone **`34,753`** (`-55.9%` vs baseline `78,755`, `-715` vs `cpp_growing_pool`, `+767` vs `cpp_factor_mitm`'s `33,986`, `6.57x` LB, `33W/33T/134L` vs `cpp_factor_mitm`); 4-way practice merge (`cpp_growing_pool + cpp_pool_r2 + cpp_factor_mitm + cpp_hub_dag`) dropped **`33,859 -> 33,819`** (`-40` ops, strictly winning `21/200` puzzles).
- Per-family vs `cpp_factor_mitm` (and 4-way merged vs 3-way): `multiplicative` `4,758 -> 4,803` (`+45`, merged `4,714`, `-14`, 8 wins), `shared` `7,717 -> 8,115` (`+398`, merged `7,664`, `-13`, 5 wins), `mixed` `9,970 -> 10,182` (`+212`, merged `9,940`, `-9`, 6 wins), `independent` `11,491 -> 11,603` (`+112`, merged `11,451`, `-4`, 2 wins), `tiny` `50 -> 50`; spot checks: `practice_0001` `144`, `practice_0002` `257`, `practice_0004` `127`, `practice_0005` `229`, `scored_0051` `331`.
- Added `tests/test_cpp_hub_dag.py` (incl. explicit synthetic multi-target hub test verifying hub firing, hub materialization, and `>= 15` op savings) and verified `.venv\Scripts\python.exe -m pytest`: **`80/80` passed** (`73.75s`).

## Post-Optimizer: `lns_optimizer` (2026-12-17)
- Implemented composable OpenMP-parallel C++17 Timeline LNS (Destroy-and-Repair) + Peephole + SSA CSE post-optimizer (`src/cpp/lns_optimizer.cpp` -> `bin/lns_optimizer.exe`) with `__int128` safety, strict monotonicity & self-verification, Pass 1 (live-reg/SSA CSE + DCE + lazy-eviction repacking + 2-to-1/3-to-2 peephole), Pass 2 (multi-round single-target timeline destroy-and-repair across `<= 16` `live_across`-safe checkpoints + in-place exclusive cone repair using `R1`–`R4`, pool-node links, bounded Pollard's Rho divisor jumps, balanced tree splits, and `beam_w=500`), Pass 3 (pair-target destroy-and-repair with intermediate harvesting & GCD hub repair), and `src/optimize_sub.py` CLI (`--top-k`, `--merge`, `runs/history.jsonl`).
- Verified `200/200` valid on 4-way merged `data/practice_puzzles.csv` (`33,819`, `runs/20261217_052142_lns_opt/submission.csv`) in `105.86s` (`--rounds 6 --time-per-puzzle 10.0`, max `326` ops, max `4,735` bytes): total dropped **`33,819 -> 32,921`** (**`-898`** ops, `-58.2%` vs baseline `78,755`, **`6.23x` LB**, strictly improving **`177/200`** puzzles; top drops: `practice_0019` `-28`, `practice_0133` `-21`, `practice_0088` `-18`).
- Per-family savings vs 4-way merge: `shared` `7,664 -> 7,298` (`-366`, 48/51), `independent` `11,451 -> 11,249` (`-202`, 45/45), `mixed` `9,940 -> 9,768` (`-172`, 45/48), `multiplicative` `4,714 -> 4,556` (`-158`, 39/40), `tiny` `50 -> 50` (0/16); spot checks: `practice_0001` `139` (`-4`), `practice_0002` `250` (`-2`), `practice_0004` `113` (`-4`), `practice_0005` `217` (`-2`).
- Added `tests/test_lns_optimizer.py` (CSE, SSA CSE, DCE, 2-to-1/3-to-2 peephole, interior/cone timeline splice `live_across` safety, pair-target repair, edge cases, CLI `--top-k`/`--merge`) and verified `.venv\Scripts\python.exe -m pytest`: **`90/90` passed** (`82.38s`).

## Post-Optimizer v2: `lns_v2_optimizer` (2026-12-17)
- Implemented OpenMP-parallel C++17 LNS v2 (`src/cpp/lns_v2_optimizer.cpp` -> `bin/lns_v2_optimizer.exe`) wired into `src/optimize_sub.py` via `--engine {v1,v2}` (default `v2`, keeping `v1` untouched): Pass 1 (Global SSA DAG extraction, enhanced CSE, min-dependency DCE, min-liveness topological rescheduling + 48-reg allocation, peephole), Pass 2 (Frozen Seed & Shared-Node Cone Elimination for `1 <= |AffectedTargets| <= 6`), Pass 3 (1M-slot `R2` + 512 KB blocked Bloom, non-pruned `x*d<=vl` exact-division trick, direct `A in R2` MITM scan for `T <= 2^48`, `beam_w=700`, `<=20` checkpoints + cone repair), and Pass 4 (multi-target cluster ruin-and-recreate `K=2..5` with greedy intermediate harvesting, asc/desc, and latent-base/near-GCD hub repair in an ILS loop).
- Verified `200/200` valid on `runs/20261217_052142_lns_opt/submission.csv` (`32,921`, `runs/20261217_062226_lns_v2_opt/submission.csv`) in `115.80s` (`--rounds 8 --time-per-puzzle 10.0 --beam-w 700 --checkpoints 20 --cluster-limit 24`, max `325` ops, max `4,698` bytes): total dropped **`32,921 -> 32,724`** (**`-197`** additional ops on top of v1, `-58.4%` vs baseline `78,755`, **`6.19x` LB**, strictly improving **`103/200`** puzzles; top drops: `practice_0064` `-6`, `practice_0003`/`0017`/`0034`/`0088` `-5`).
- Per-family additional savings vs v1 `32,921`: `mixed` `9,768 -> 9,701` (`-67`, 34/48), `shared` `7,298 -> 7,236` (`-62`, 29/51), `independent` `11,249 -> 11,204` (`-45`, 23/45), `multiplicative` `4,556 -> 4,533` (`-23`, 17/40), `tiny` `50 -> 50` (0/16); spot checks: `practice_0001` `138` (`-1`), `practice_0002` `249` (`-1`), `practice_0004` `112` (`-1`), `practice_0005` `217`.
- Added `tests/test_lns_v2_optimizer.py` (SSA min-liveness rescheduling, frozen shared-seed elimination where v1 stalls, non-pruned exact-division trick, direct `A in R2` MITM, `K=4` cluster + latent-hub repair, edge cases, CLI `--engine v2`) and verified `.venv\Scripts\python.exe -m pytest`: **`99/99` passed** (`89.37s`).
