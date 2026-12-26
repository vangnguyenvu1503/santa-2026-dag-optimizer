# Technical Case Study: 48-Register DAG Optimization Pipeline (Kaggle Santa 2026)

> **TL;DR:** Designed and engineered a 3-layer **C++17 (OpenMP) + OR-Tools CP-SAT** combinatorial optimization pipeline for exact integer arithmetic circuit synthesis on a 48-register machine. Reduced total instruction count across 1,000 puzzles from **`145,412` to `142,202` (`-3,210` ops / `-2.21%`)**, with **100% independent verification (`1,000/1,000` valid, Kaggle ref `60506514`)** and **0 compiler warnings**.

---

## 1. The Problem & The Real Bottleneck

Each puzzle specifies a set of starting integers and target integers (up to 60-bit) to be synthesized using exact integer operations `{+, -, *, /}` on a **48-register machine** (`value_limit` bounds and exact divisibility required for `/`).

Forensic profiling of the heavy 50-bit and 60-bit puzzles revealed that **raw algebraic length was only half the problem**:
- Heavy puzzles spend **20 to 70+ consecutive steps saturated at `peak_live == 48` registers**.
- Standard greedy schedulers routinely **reject shorter, valid DAG rewrites** because they trigger a `49`-register spill inside the bottleneck window `[peak_lo, peak_hi]`.
- Roughly **59.5% of total instructions (`~85k` ops)** sit inside the shared multi-target core (`core_fan3+` and `fan2_shared`), which leaf-only optimizers never touch.

---

## 2. Three-Layer System Architecture

```mermaid
flowchart LR
    A["Incumbent Best<br/>(best_merged.csv)"] --> B["Layer 1: Orthogonal C++17 Solvers<br/>core_rewire v2 / mmgb v3 /<br/>chokepoint v2 / deep_cong v3 / r1cong v2"]
    B --> C["Layer 2: Embedded 48-Reg Compiler<br/>(dag_scheduler v2)<br/>Anchored Trials + 8ms Window-Shift + Remat"]
    C -->|"Strict Improvement<br/>(__int128 verified)"| D["Independent Verifier<br/>(src/verifier.py + pytest)"]
    C -->|"Neutral Diverse Basins<br/>(delta == 0 / decongested)"| E["Basin Archive<br/>(JSONL)"]
    E --> F["Layer 3: Super CP-SAT v4<br/>AND/OR Hypergraph Recombination<br/>(Lazy Cycle-Elimination Cuts)"]
    F --> C
    D -->|"Monotonic Merge"| A
```

### Layer 1 — Orthogonal C++17 Rewriters (`-O3 -march=native -fopenmp`)
| Engine | Target Surface | Core Algorithmic Technique |
| :--- | :--- | :--- |
| **`cpp_core_rewire v2`** | Shared core (`~60%` of ops) | Multi-child fanout severing (`out_deg = 2..5`), `od = 2/3 -> 1` cascade collapse, **`0-op` associative peak-folding**, new-value associative rotation ILS (`rot_ils`), and `k >= 4` multi-term shortcuts. |
| **`cpp_massive_mitm_gb v3`** | Internal 1-exit cones & heavy leaves | Memory-bounded Meet-in-the-Middle (`< 600 MB` RAM with `--no-r4`) over full non-descendant pools (`V_non_desc`) + balanced 5-op `(2+2)` `R2 op R2` trees. |
| **`cpp_chokepoint v2` & `cpp_deep_cong_v2 v3`** | Parasitic hubs & mid-depth chains | `R1-Div` congruence, Mode A/B chokepoint severing, shifted-factorization bridges, pair post-dominator collapse. |
| **`cpp_r1cong v2` & `cpp_backbone v4`** | 3-step chains & shared backbones | Double-`R1` exact congruence, 3-step V-congruence, backbone restructuring. |

### Layer 2 — In-Process 48-Register Compiler (`dag_scheduler v2`)
Embedded directly into every C++17 solver so search moves are evaluated against real register feasibility:
1. **Incumbent-Anchored Priority Trials:** 4 deterministic topological schedules anchored to the incumbent's register lifetime profile.
2. **Stage 2.5 & 2.6 Local Search:** Bottleneck squeezing plus a time-capped (`<= 8 ms`) topological window-shift search focused strictly on `[peak_lo, peak_hi]`.
3. **Bounded Rematerialization Fallback:** Controlled cloning (up to 4 nodes) committed strictly when compiled length beats the incumbent.

### Layer 3 — Hypergraph Recombination (`Super CP-SAT v4`)
- Pools up to `32` structurally diverse programs/basins per puzzle into a single AND/OR value hypergraph.
- Solves exact minimum-cost DAG selection via **OR-Tools CP-SAT** with **lazy cycle-elimination cuts** (`acyclicity_mode="lazy"`), avoiding quadratic cycle constraints while keeping solve times under `12 s/puzzle`.

---

## 3. Deep Dive: Breaking the `48/48` Saturation Wall (`0-op` Peak-Folding)

On saturated `60b-bigSV` puzzles, deleting a redundant or rematerialized core node often failed because an operand that died before `peak_lo` had to stay alive across `[peak_lo, peak_hi]`.

**Solution (`cpp_core_rewire v2`):** Rotate associative chains `(early op late) op c -> (early op c) op late` when both `early` and `c` are already live before `peak_lo` and `late` is born inside/after the peak window:

```mermaid
flowchart TB
    subgraph Before["Before Rotation (2 registers crossing peak_lo)"]
        E1["early (born < peak_lo)"] --> U1["u = early op late (in peak)"]
        L1["late (born >= peak_lo)"] --> U1
        U1 --> W1["w = u op c"]
        C1["c (born < peak_lo)"] --> W1
    end
    subgraph After["After 0-op Peak-Folding (1 register crossing peak_lo)"]
        E2["early (born < peak_lo)"] --> Z2["z = early op c (scheduled BEFORE peak_lo)"]
        C2["c (born < peak_lo)"] --> Z2
        Z2 --> W2["w = z op late"]
        L2["late (born >= peak_lo)"] --> W2
    end
```

- **Cost:** `0` extra instructions (exact intermediate bounds & divisibility verified in `__int128`).
- **Impact:** Freed 1 register across the bottleneck window on `90 / 134` saturated `50b/60b-bigSV` puzzles, immediately unlocking blocked drops on the heaviest puzzles in the dataset (`scored_0069: 305 -> 303`, `scored_0183: 303 -> 302`, `scored_0774: 299 -> 298`, `scored_0167: 268 -> 267`) and driving `-83` ops in a single pass.

---

## 4. Data-Driven Engineering & Go/No-Go Discipline

Every major engineering investment was preceded by a fast (< 10 s) forensic probe across the live dataset to measure empirical hit rates before writing C++ code:

| Hypothesis / Audit | Empirical Signal | Decision | Outcome |
| :--- | :--- | :--- | :--- |
| **`R4` Table Expansion (`~158M` entries)** | `0` hits across 3 full runs (`157.8M` max entries) | **NO-GO (Pruned)** | Saved GBs of RAM & hours of runtime; `--no-r4` kept peak RAM `< 600 MB`. |
| **Factorized Shift `\|T +- v\| = d_R1 * q`** | `0 / 53` heavy leaves (`excl >= 6`) matched | **NO-GO (Pruned)** | Avoided building a low-ROI solver. |
| **Core `out_deg = 2..3` Fanout Severing** | `36,671` core nodes; `647` `od=2 -> 1` collapses + `10` instant deletions | **GO (`cpp_core_rewire v1`)** | **`-235` ops** across 140+ puzzles (`142,520 -> 142,285`). |
| **`0-op` Associative Peak-Folding + Rot-ILS** | `140` peak-folding moves across `90 / 134` saturated `bigSV` puzzles | **GO (`cpp_core_rewire v2`)** | **`-83` ops** (`142,285 -> 142,202`), breaking frozen `60b-bigSV` wall. |

---

## 5. Verified Milestone Progression

| Stage | Primary Driver | Verified Total Ops | Saved |
| :--- | :--- | ---: | ---: |
| Baseline | Initial valid submission | `145,412` | — |
| Register-Aware Wave | `dag_scheduler v2` across `r1cong v2`, `deep_cong_v2 v3`, `backbone v4` | `142,692` | `-2,720` |
| Chokepoints Wave | `cpp_chokepoint v2` + `Super CP-SAT v4` | `142,581` | `-111` |
| Core & Balanced MITM | `cpp_massive_mitm_gb v3` (`core_1exit` + `(2+2)` `bal_r2r2`) | `142,520` | `-61` |
| Core Rewiring v1 | `cpp_core_rewire v1` + multi-hop ILS + CP-SAT v4 | `142,285` | `-235` |
| Peak-Folding & Rot-ILS v2 | `cpp_core_rewire v2` (`peak_fold` + `rot_ils`) + CP-SAT v4 | **`142,202`** | **`-83`** |
| **Cumulative Verified Result** | **1,000 / 1,000 valid (`src/verifier.py` + `pytest`), 0 warnings** | **`142,202`** | **`-3,210 (-2.21%)`** |

---

## 6. Correctness Guarantees & Engineering Post-Mortem

### Three-Layer Verification Safety
1. **In-Solver Exact Math:** Every intermediate value and exact division is checked in `__int128` against `[1, value_limit]`.
2. **Acyclicity Guard:** Simultaneous multi-child DAG rewrites undergo exact **Kahn topological sorting** before compilation, eliminating cross-branch cycles.
3. **Automated Regression Suite:** Full `pytest` suite (adversarial cycle-rejection graphs, 48-register saturation cases, remat bounds, seed determinism) plus independent `src/verifier.py` validation before any merge into `submissions/best_merged.csv`.

### Honest Post-Mortem: Why I Stopped at `142,202`
While the pipeline reliably extracted `-3,210` ops (`-2.21%`) via local rewriting and hypergraph splicing, top leaderboard solutions (`~118k–122k`) reveal a **~20,000-op global structural gap** rooted in the initial constructive synthesis rather than local DAG density. Continuing to polish a `145k` skeleton yields diminishing returns; freezing the codebase cleanly at `142,202` as a verified, well-tested Stage-2 optimizer was the highest-ROI engineering call.
