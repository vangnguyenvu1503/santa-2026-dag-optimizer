# Santa 2026 - The Elf Calculator (`santa-2026`)

## Competition Specification

- **Competition**: Santa 2026 - The Elf Calculator (`santa-2026`), 1,000 scored puzzles (`scored_0001`..`scored_1000`), score = total instruction count across all 1,000 programs (lower is better), no public/private split, any invalid program invalidates the whole submission.
- **Machine**: 48 registers (`0..47`). `starting_values` load into `0..len-1`; others undefined. Instruction format: `["op", i, j, d]` with `op` in `{"+", "-", "*", "/"}`, `i, j, d` in `0..47`.
- **Rules**: Both sources `i, j` must be defined (`i == j` allowed), read BEFORE writing `d` (`d` may overwrite `i`, `j`, or initial values). Every result must be an integer in `[1, value_limit]`. `"-"` requires `reg[i] > reg[j]`. `"/"` requires exact division (`reg[i] % reg[j] == 0`). Every target in `targets` must appear in at least one register at least once (staying covered even if overwritten later).
- **Limits**: Max `4,096` instructions and max `131,072` bytes per `program` cell.
- **Submission**: UTF-8 CSV with columns `id,program` (JSON array of instruction arrays).

## Dataset Schemas (`data/`)

- `data/puzzles.csv` (1,000 rows: `scored_0001`..`scored_1000`):
  - `id`: Puzzle identifier string.
  - `starting_values`: JSON array of 1..8 positive integers (`1..1,998`).
  - `targets`: JSON array of 1..32 positive integers (`1..999,940,663,716,834,356`).
  - `value_limit`: Positive integer upper bound (`7..999,983,866,824,517,514`).
  - `registers`: Number of machine registers (`48` for all rows).
- `data/practice_puzzles.csv` (200 rows: `practice_0001`..`practice_0200`):
  - Same columns as `puzzles.csv`, plus:
  - `family`: Puzzle family (`independent`, `mixed`, `multiplicative`, `shared`, `tiny`).
  - `design_tier`: Difficulty tier (`easy`, `medium`, `hard`).
  - `lower_bound`: Known instruction count lower bound.
- `data/sample_submission.csv` (1,000 rows: `scored_0001`..`scored_1000`):
  - `id`: Puzzle identifier matching `puzzles.csv`.
  - `program`: Compact JSON array of `["op", i, j, d]` instructions.
  - Baseline sample submission total instructions: `1,490,379` (min `3`, max `2,873`, max cell size `34,477` bytes).

## Competition Rules (Key Constraints)
- **Team & Account:** Max 5 members/team; mergers allowed until Team Merger Deadline (combined subs <= 100 * days elapsed). Single Kaggle account only; no private sharing outside team.
- **Submissions:** Max 100/day; up to 2 Final Submissions; ties broken by earlier submission timestamp; no hand-labeling.
- **Data Security:** Open-source use allowed, but NEVER redistribute raw competition data (`data/` must stay in `.gitignore`).
- **External Tools/Solvers/LLMs:** Allowed if publicly available free of charge or meeting Reasonableness Standard (commercial software cost <= prize amount, no geo-restrictions).
- **Winner Requirements:** Must provide reproducible code + environment under **CC BY 4.0** or **Apache 2.0** (commercial tools <= prize cost only require disclosure of name/parameters).
- **Prizes:** $50,000 total ($12k / $10k / $10k / $8k + $10k Rudolph Prize for longest 1st place from Nov 17, 2026 to Jan 28, 2027 UTC); awards Kaggle points & medals.
