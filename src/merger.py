"""Case-by-case merger updating submissions/best_merged.csv with verified strictly shorter programs."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.verifier import (
    load_puzzles,
    serialize_program,
    verify_program,
    verify_submission_csv,
)

DEFAULT_PUZZLES_CSV = Path("data/puzzles.csv")
DEFAULT_BEST_CSV = Path("submissions/best_merged.csv")


@dataclass(frozen=True)
class MergeReport:
    """Summary of a merge operation."""

    best_csv: Path
    bootstrapped: bool
    num_puzzles: int
    improved_count: int
    total_saved: int
    old_total: int | None
    new_total: int
    skipped_invalid: int
    skipped_not_shorter: int
    invalid_details: tuple[tuple[str, str], ...]
    improvements: tuple[tuple[str, int, int], ...]  # (puzzle_id, old_len, new_len)
    wrote_file: bool


def load_submission_csv(csv_path: str | Path) -> dict[str, str]:
    """Read a submission CSV into an `{id: raw_program_json}` dict."""
    programs: dict[str, str] = {}
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["id", "program"]:
            raise ValueError(
                f"Invalid header in {csv_path}: expected ['id', 'program'], got {reader.fieldnames!r}"
            )
        for row in reader:
            pid = row["id"]
            if pid in programs:
                raise ValueError(f"Duplicate puzzle ID {pid!r} in {csv_path}")
            programs[pid] = row["program"]
    return programs


def write_submission_csv_atomic(
    output_path: str | Path,
    puzzle_ids: Sequence[str],
    programs: Mapping[str, str],
    puzzles_csv: str | Path | None = None,
) -> None:
    """Write a UTF-8 `id,program` CSV atomically, optionally verifying before replace."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_sub_", suffix=".csv", dir=str(out.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["id", "program"])
            for pid in puzzle_ids:
                writer.writerow([pid, programs[pid]])

        if puzzles_csv is not None:
            report = verify_submission_csv(puzzles_csv, tmp_path)
            if not report.valid:
                sample_err = report.errors[0] if report.errors else ("?", "Unknown error")
                raise ValueError(
                    f"Refusing to write invalid merged submission ({report.num_invalid} invalid); "
                    f"first error: {sample_err}"
                )

        os.replace(tmp_path, out)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def merge_programs(
    puzzles_csv: str | Path,
    candidate_programs: Mapping[str, str | Sequence[Sequence[Any]]],
    best_csv: str | Path = DEFAULT_BEST_CSV,
    *,
    seed_csv: str | Path | None = None,
    dry_run: bool = False,
) -> MergeReport:
    """Merge verified strictly shorter candidate programs into `best_csv`."""
    puzzles = load_puzzles(puzzles_csv)
    puzzle_ids = [p.id for p in puzzles]
    best_path = Path(best_csv)

    best_programs: dict[str, str] = {}
    best_counts: dict[str, int] = {}
    bootstrapped = False
    old_total: int | None = None

    base_source: Path | None = None
    if best_path.exists():
        base_source = best_path
    elif seed_csv is not None and Path(seed_csv).exists():
        base_source = Path(seed_csv)
        bootstrapped = True
    else:
        bootstrapped = True

    if base_source is not None:
        raw_base = load_submission_csv(base_source)
        for puzzle in puzzles:
            if puzzle.id not in raw_base:
                raise ValueError(f"Base submission {base_source} is missing puzzle {puzzle.id!r}")
            res = verify_program(puzzle, raw_base[puzzle.id])
            if not res.valid:
                raise ValueError(
                    f"Base submission {base_source} has invalid program for {puzzle.id}: {res.error}"
                )
            best_programs[puzzle.id] = raw_base[puzzle.id]
            best_counts[puzzle.id] = res.instruction_count
        old_total = sum(best_counts.values())

    improved_count = 0
    total_saved = 0
    skipped_invalid = 0
    skipped_not_shorter = 0
    invalid_details: list[tuple[str, str]] = []
    improvements: list[tuple[str, int, int]] = []

    for puzzle in puzzles:
        if puzzle.id not in candidate_programs:
            continue
        raw_cand = candidate_programs[puzzle.id]
        cand_str = raw_cand if isinstance(raw_cand, str) else serialize_program(raw_cand)
        res = verify_program(puzzle, cand_str)
        if not res.valid:
            skipped_invalid += 1
            invalid_details.append((puzzle.id, res.error or "Invalid program"))
            continue

        if puzzle.id not in best_counts:
            best_programs[puzzle.id] = cand_str
            best_counts[puzzle.id] = res.instruction_count
        elif res.instruction_count < best_counts[puzzle.id]:
            old_len = best_counts[puzzle.id]
            new_len = res.instruction_count
            best_programs[puzzle.id] = cand_str
            best_counts[puzzle.id] = new_len
            improved_count += 1
            total_saved += old_len - new_len
            improvements.append((puzzle.id, old_len, new_len))
        else:
            skipped_not_shorter += 1

    missing_after = [pid for pid in puzzle_ids if pid not in best_programs]
    if missing_after:
        raise ValueError(
            f"Cannot create {best_path}: missing valid programs for {len(missing_after)} puzzle(s) "
            f"(e.g. {missing_after[:5]}). Provide a full candidate set or pass --seed."
        )

    new_total = sum(best_counts.values())
    should_write = (not dry_run) and (bootstrapped or improved_count > 0 or not best_path.exists())
    if should_write:
        write_submission_csv_atomic(
            best_path,
            puzzle_ids,
            best_programs,
            puzzles_csv=puzzles_csv,
        )

    improvements.sort(key=lambda item: item[1] - item[2], reverse=True)
    return MergeReport(
        best_csv=best_path,
        bootstrapped=bootstrapped,
        num_puzzles=len(puzzles),
        improved_count=improved_count,
        total_saved=total_saved,
        old_total=old_total,
        new_total=new_total,
        skipped_invalid=skipped_invalid,
        skipped_not_shorter=skipped_not_shorter,
        invalid_details=tuple(invalid_details),
        improvements=tuple(improvements),
        wrote_file=should_write,
    )


def merge_submissions(
    puzzles_csv: str | Path,
    candidate_csv: str | Path,
    best_csv: str | Path = DEFAULT_BEST_CSV,
    *,
    seed_csv: str | Path | None = None,
    dry_run: bool = False,
) -> MergeReport:
    """Load `candidate_csv` and merge verified strictly shorter programs into `best_csv`."""
    candidates = load_submission_csv(candidate_csv)
    return merge_programs(
        puzzles_csv,
        candidates,
        best_csv=best_csv,
        seed_csv=seed_csv,
        dry_run=dry_run,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Merge verified strictly shorter programs into submissions/best_merged.csv."
    )
    parser.add_argument(
        "--candidate",
        "-c",
        required=True,
        help="Path to candidate submission CSV.",
    )
    parser.add_argument(
        "--best",
        "-b",
        default=str(DEFAULT_BEST_CSV),
        help="Path to best merged submission CSV (default: submissions/best_merged.csv).",
    )
    parser.add_argument(
        "--puzzles",
        "-p",
        default=str(DEFAULT_PUZZLES_CSV),
        help="Path to puzzles CSV (default: data/puzzles.csv).",
    )
    parser.add_argument(
        "--seed",
        default=None,
        help="Optional seed submission CSV if --best does not exist yet and candidate is partial.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute merge report without writing --best.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    report = merge_submissions(
        puzzles_csv=args.puzzles,
        candidate_csv=args.candidate,
        best_csv=args.best,
        seed_csv=args.seed,
        dry_run=args.dry_run,
    )
    print(f"Best CSV: {report.best_csv} ({'updated' if report.wrote_file else 'unchanged'})")
    if report.old_total is not None:
        print(
            f"Score: {report.old_total:,} -> {report.new_total:,} "
            f"(saved {report.total_saved:,} across {report.improved_count} puzzles)"
        )
    else:
        print(f"Bootstrapped score: {report.new_total:,} across {report.num_puzzles} puzzles")
    print(
        f"Skipped: {report.skipped_not_shorter} not shorter, {report.skipped_invalid} invalid"
    )
    if report.improvements:
        print("Top improvements:")
        for pid, old_len, new_len in report.improvements[:10]:
            print(f"  - {pid}: {old_len} -> {new_len} (-{old_len - new_len})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
