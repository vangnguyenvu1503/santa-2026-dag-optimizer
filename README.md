# Santa 2026 — The Elf Calculator

Workspace for Kaggle competition `santa-2026` (1,000 scored puzzles, minimize total instruction count across all programs). See [docs/problem.md](docs/problem.md) for the exact machine specification and rules.

## Project Structure

- `docs/problem.md` — Competition specification and dataset schemas.
- `src/verifier.py` — Exact simulator, rule validator, and submission CSV checker.
- `src/solvers/base.py` — `BaseSolver` abstract interface.
- `src/solvers/baseline.py` — Working adaptive radix-Horner `BaselineSolver` for all 1,000 puzzles.
- `src/solvers/search_template.py` — Templates for Beam Search, DP / DAG chains, and external C++ solver binaries.
- `src/merger.py` — Case-by-case atomic merger updating `submissions/best_merged.csv` only with verified strictly shorter programs.
- `src/run_exp.py` — Experiment runner CLI (solve, verify, log to `runs/`, optionally merge).
- `tests/test_verifier.py` — `pytest` suite covering all machine rules, limits, baseline, merger, and `data/sample_submission.csv`.

## Setup (Windows PowerShell)

```powershell
# Activate the Python 3.13 virtual environment
.\.venv\Scripts\Activate.ps1

# Install dependencies (if setting up fresh)
python -m pip install -r requirements.txt
```

## Common Commands (PowerShell)

```powershell
# Run the full pytest test suite
.\.venv\Scripts\python.exe -m pytest -v

# Verify data/sample_submission.csv against data/puzzles.csv
.\.venv\Scripts\python.exe -m src.verifier --submission data/sample_submission.csv --puzzles data/puzzles.csv

# Run BaselineSolver on all 1,000 puzzles, log stats to runs/, and merge into submissions/best_merged.csv
.\.venv\Scripts\python.exe -m src.run_exp --solver baseline --merge

# Quick experiment on first 20 practice puzzles
.\.venv\Scripts\python.exe -m src.run_exp --solver baseline --puzzles data/practice_puzzles.csv --limit 20

# Merge any candidate CSV case-by-case into submissions/best_merged.csv
.\.venv\Scripts\python.exe -m src.merger --candidate runs/<run_id>/submission.csv --best submissions/best_merged.csv
```
