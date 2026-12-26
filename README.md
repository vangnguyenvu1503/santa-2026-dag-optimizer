# Santa 2026 — High-Performance 48-Register DAG Optimization Pipeline

A C++17 & Python combinatorial optimization suite built for the **Kaggle Santa 2026** arithmetic circuit synthesis challenge (1,000 puzzles, 48-register machine, exact integer arithmetic `{+, -, *, /}`).

Starting from a `145,412`-instruction baseline, this pipeline systematically reduced the verified solution to **`142,202` instructions** (**`-3,210` ops / `-2.21%`**, `1,000/1,000` verified valid, Kaggle submission `60506514`) through register-aware DAG scheduling, orthogonal C++17 algebraic/MITM/structural rewriters, and CP-SAT hypergraph recombination.

---

## Key Results & Milestone Progression

| Milestone | Key Engine / Upgrade | Verified Score | Delta |
| :--- | :--- | ---: | ---: |
| Baseline | Initial merged submission | `145,412` | — |
| Register-Aware Wave | Embedded `dag_scheduler v2` across `r1cong v2`, `deep_cong_v2 v3`, `backbone v4` | `142,692` | `-2,720` |
| Parasitic Chokepoints | `cpp_chokepoint v2` (`R1-Div` + Mode A/B severing + de-congestion basins) + aftershock | `142,581` | `-111` |
| Core & Balanced MITM | `cpp_massive_mitm_gb v3` (Internal 1-exit core MITM over `V_non_desc` + balanced `(2+2)` `R2 op R2`) | `142,520` | `-61` |
| Core Fanout Rewiring v1 | `cpp_core_rewire v1` (`out_deg = 2..5` fanout severing, cascade collapse, multi-hop ILS) + CP-SAT v4 | `142,285` | `-235` |
| Peak-Folding & Rot-ILS v2 | `cpp_core_rewire v2` (`0-op` associative peak-folding, new-value rotation ILS, `k >= 4` shortcuts) | **`142,202`** | **`-83`** |
| **Total Verified Gain** | **1,000 / 1,000 puzzles valid (`0` errors, `0` compiler warnings, Kaggle ref `60506514`)** | **`142,202`** | **`-3,210`** |

---

## System Architecture

### 1. In-Process 48-Register Compiler (`dag_scheduler v2`)
Most heavy 50-bit and 60-bit puzzles saturate all 48 machine registers (`peak_live == 48` for 20+ consecutive steps). Embedding `dag_scheduler v2` directly into every C++17 engine unlocked hundreds of previously uncompilable moves:
- **Incumbent-Anchored Priority Trials:** 4 deterministic trials anchoring topological order to the incumbent schedule.
- **Stage 2.5 & Stage 2.6 Local Search:** Bottleneck squeezing + deterministic, time-capped (`<= 8 ms`) topological window-shift search over `[peak_lo, peak_hi]`.
- **Bounded Rematerialization Fallback:** Up to 4 controlled clones, strictly committed only when compiled length `< best_len`.
- **Register-Aware Top-K Selection:** Ranks candidate rewrites by `(new_dag_len, dead_before_peak_pulls, max_span_extension)`.

### 2. Orthogonal C++17 Post-Optimizers (`-O3 -march=native -fopenmp`)
All solvers enforce exact `__int128` verification (`[1, value_limit]`, exact divisibility for `/`) and export diverse near-optimal basins (`--export-basins`):
- **`cpp_core_rewire v2` (`src/cpp/core_rewire_opt.cpp`):** Targets the `shared_core` (`~60%` of total ops) via `out_deg = 2..5` fanout severing, `od = 2/3 -> od = 1` cascade collapse, `0-op` associative peak-folding across `[peak_lo, peak_hi]`, new-value associative rotation ILS, and `k >= 4` chain shortcuts.
- **`cpp_massive_mitm_gb v3` (`src/cpp/massive_mitm_gb.cpp`):** Meet-in-the-Middle synthesis (`< 600 MB` RAM with `--no-r4`) over internal 1-exit cones (`V_non_desc`) and balanced 5-op `(2+2)` `R2 op R2` trees.
- **`cpp_chokepoint v2`, `cpp_deep_cong_v2 v3`, `cpp_r1cong v2`, `cpp_backbone v4`:** Multi-step congruence, `R1-Div`, shifted-factorization bridges, pair post-dominator collapse, and 3-step V-congruence.

### 3. Hypergraph Recombination (`Super CP-SAT v4`)
- **`src/recombine_cpsat.py`:** Merges up to 32 diverse programs/basins per puzzle into an AND/OR value hypergraph and solves minimum-cost DAG selection with **OR-Tools CP-SAT** using lazy cycle-elimination cuts (`acyclicity_mode="lazy"`).

---

## Engineering Post-Mortem & Key Takeaways

1. **Local Post-Optimization vs. Constructive Ceiling:** Post-optimization and hypergraph splicing extracted `-3,210` ops (`-2.21%`), while top leaderboard scores (`~118k–122k`) reflect a ~20k-op global constructive gap that local rewrites on a `145k` skeleton cannot close.
2. **Compiler Coupling Matters as Much as Search:** On 48-register saturated DAGs (`60b-bigSV`), coupling `dag_scheduler v2` and `0-op` associative peak-folding unlocked more heavy-puzzle wins than deeper algebraic search alone.
3. **Basin Diversity Fuels CP-SAT:** Exporting neutral (`delta == 0`) structurally distinct basins drove over 85% of `Super CP-SAT v4` wins.

---

## Quick Start

```bash
# 1. Run full verification & unit test suite
python -m pytest

# 2. Compile cpp_core_rewire v2 (0 warnings)
g++ -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra \
    src/cpp/core_rewire_opt.cpp -o bin/core_rewire_opt

# 3. Optimize a subset and export diverse basins
python -m src.optimize_sub --engine core_rewire \
    --input submissions/best_merged.csv --puzzles data/puzzles.csv \
    --time-per-puzzle 12.0 --sa-iters 240 \
    --export-basins runs/basins_core_rewire.jsonl --merge

# 4. Recombine archived basins with CP-SAT v4
python -m src.recombine_cpsat --puzzles data/puzzles.csv \
    --auto-runs --extra-basins runs/basins_core_rewire.jsonl \
    --workers 4 --cp-workers 4 --time-per-puzzle 12.0 --merge
```
