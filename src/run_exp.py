"""CLI to run solvers, verify outputs, log stats to runs/, and optionally merge."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.merger import DEFAULT_BEST_CSV, merge_programs
from src.solvers import SOLVER_REGISTRY, get_solver
from src.verifier import (
    Puzzle,
    load_puzzles,
    serialize_program,
    verify_program,
)


def _select_puzzles(
    puzzles: list[Puzzle],
    ids_arg: str | None,
    limit: int | None,
) -> list[Puzzle]:
    selected = puzzles
    if ids_arg:
        wanted = {tok.strip() for tok in ids_arg.split(",") if tok.strip()}
        selected = [p for p in selected if p.id in wanted]
        found = {p.id for p in selected}
        missing = sorted(wanted - found)
        if missing:
            raise ValueError(f"Requested puzzle ID(s) not found: {missing}")
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be >= 1")
        selected = selected[:limit]
    return selected


def _write_csv(path: Path, rows: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "program"])
        writer.writerows(rows)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a Santa 2026 solver, verify outputs, log stats to runs/, and optionally merge."
    )
    parser.add_argument(
        "--solver",
        default="baseline",
        choices=sorted(SOLVER_REGISTRY.keys()),
        help="Solver name from registry (default: baseline).",
    )
    parser.add_argument(
        "--puzzles",
        default="data/puzzles.csv",
        help="Path to puzzles CSV (default: data/puzzles.csv).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of puzzles to solve (for quick experiments).",
    )
    parser.add_argument(
        "--ids",
        default=None,
        help="Optional comma-separated list of puzzle IDs to solve.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional output CSV path (default: runs/<run_id>/submission.csv).",
    )
    parser.add_argument(
        "--runs-dir",
        default="runs",
        help="Directory for experiment logs and artifacts (default: runs).",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge verified strictly shorter programs into --best.",
    )
    parser.add_argument(
        "--best",
        default=str(DEFAULT_BEST_CSV),
        help="Path to best merged submission CSV (default: submissions/best_merged.csv).",
    )
    parser.add_argument(
        "--seed",
        default=None,
        help="Optional seed submission CSV if --merge is used on a partial run before --best exists.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    all_puzzles = load_puzzles(args.puzzles)
    selected = _select_puzzles(all_puzzles, args.ids, args.limit)
    if not selected:
        print("No puzzles selected.", file=sys.stderr)
        return 1

    solver = get_solver(args.solver)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"{timestamp}_{solver.name}"
    runs_dir = Path(args.runs_dir)
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    serialized_programs: dict[str, str] = {}
    csv_rows: list[tuple[str, str]] = []
    valid_counts: list[int] = []
    max_bytes = 0
    invalid_records: list[dict[str, str]] = []
    per_puzzle_stats: dict[str, dict[str, Any]] = {}

    batch_t0 = time.perf_counter()
    programs = solver.solve_batch(selected)
    batch_solve_ms = (time.perf_counter() - batch_t0) * 1000.0
    if len(programs) != len(selected):
        raise RuntimeError(
            f"Solver {solver.name!r} returned {len(programs)} program(s) for {len(selected)} puzzle(s)."
        )
    avg_solve_ms = batch_solve_ms / len(selected)

    for puzzle, prog in zip(selected, programs):
        prog_str = serialize_program(prog)
        res = verify_program(puzzle, prog_str)
        max_bytes = max(max_bytes, res.byte_length)

        serialized_programs[puzzle.id] = prog_str
        csv_rows.append((puzzle.id, prog_str))
        per_puzzle_stats[puzzle.id] = {
            "valid": res.valid,
            "instructions": res.instruction_count,
            "bytes": res.byte_length,
            "solve_ms": round(avg_solve_ms, 3),
            "error": res.error,
        }
        if res.valid:
            valid_counts.append(res.instruction_count)
        else:
            invalid_records.append({"id": puzzle.id, "error": res.error or "Unknown error"})

    elapsed_sec = time.perf_counter() - t0
    out_csv = Path(args.out) if args.out else run_dir / "submission.csv"
    _write_csv(out_csv, csv_rows)

    total_instructions = sum(valid_counts)
    summary: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "solver": solver.name,
        "puzzles_csv": str(args.puzzles),
        "num_selected": len(selected),
        "is_full_dataset": len(selected) == len(all_puzzles),
        "num_valid": len(valid_counts),
        "num_invalid": len(invalid_records),
        "total_instructions": total_instructions,
        "mean_instructions": round(statistics.mean(valid_counts), 2) if valid_counts else 0.0,
        "median_instructions": round(statistics.median(valid_counts), 2) if valid_counts else 0.0,
        "min_instructions": min(valid_counts) if valid_counts else 0,
        "max_instructions": max(valid_counts) if valid_counts else 0,
        "max_bytes": max_bytes,
        "elapsed_sec": round(elapsed_sec, 3),
        "submission_csv": str(out_csv),
    }

    merge_summary: dict[str, Any] | None = None
    if args.merge:
        merge_report = merge_programs(
            puzzles_csv=args.puzzles,
            candidate_programs=serialized_programs,
            best_csv=args.best,
            seed_csv=args.seed,
        )
        merge_summary = {
            "best_csv": str(merge_report.best_csv),
            "bootstrapped": merge_report.bootstrapped,
            "improved_count": merge_report.improved_count,
            "total_saved": merge_report.total_saved,
            "old_total": merge_report.old_total,
            "new_total": merge_report.new_total,
            "skipped_invalid": merge_report.skipped_invalid,
            "skipped_not_shorter": merge_report.skipped_not_shorter,
            "wrote_file": merge_report.wrote_file,
        }
        summary["merge"] = merge_summary

    stats_payload = {
        "summary": summary,
        "invalid": invalid_records,
        "per_puzzle": per_puzzle_stats,
    }
    stats_path = run_dir / "stats.json"
    stats_path.write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")

    history_path = runs_dir / "history.jsonl"
    with history_path.open("a", encoding="utf-8") as hf:
        hf.write(json.dumps(summary) + "\n")

    print(f"Run ID: {run_id}")
    print(f"Solver: {solver.name} | Puzzles: {len(valid_counts)}/{len(selected)} valid")
    print(
        f"Total instructions: {total_instructions:,} "
        f"(mean={summary['mean_instructions']}, median={summary['median_instructions']}, "
        f"min={summary['min_instructions']}, max={summary['max_instructions']})"
    )
    print(f"Max cell bytes: {max_bytes:,} | Elapsed: {elapsed_sec:.2f}s")
    print(f"Saved submission: {out_csv}")
    print(f"Saved stats: {stats_path}")

    if merge_summary is not None:
        if merge_summary["old_total"] is not None:
            print(
                f"Merged into {merge_summary['best_csv']}: "
                f"{merge_summary['old_total']:,} -> {merge_summary['new_total']:,} "
                f"(saved {merge_summary['total_saved']:,} across {merge_summary['improved_count']} puzzles)"
            )
        else:
            print(
                f"Bootstrapped {merge_summary['best_csv']}: "
                f"score={merge_summary['new_total']:,}"
            )

    if invalid_records:
        print(f"\nERROR: {len(invalid_records)} invalid program(s) produced:", file=sys.stderr)
        for rec in invalid_records[:10]:
            print(f"  - {rec['id']}: {rec['error']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
