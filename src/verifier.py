"""Exact simulator and validator for Santa 2026 - The Elf Calculator."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Raise CSV field size limit to safely read large program cells (up to 131,072+ bytes).
csv.field_size_limit(max(csv.field_size_limit(), 10_000_000))

NUM_REGISTERS = 48
VALID_OPS = frozenset({"+", "-", "*", "/"})
MAX_INSTRUCTIONS = 4096
MAX_PROGRAM_BYTES = 131072


@dataclass(frozen=True)
class Puzzle:
    """Single Elf Calculator puzzle specification."""

    id: str
    starting_values: tuple[int, ...]
    targets: tuple[int, ...]
    value_limit: int
    registers: int = NUM_REGISTERS
    family: str | None = None
    design_tier: str | None = None
    lower_bound: int | None = None


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of verifying one program against a puzzle."""

    valid: bool
    instruction_count: int
    byte_length: int
    error: str | None = None
    missing_targets: tuple[int, ...] = ()
    final_registers: tuple[int | None, ...] | None = None


@dataclass(frozen=True)
class SubmissionVerificationReport:
    """Aggregate verification report for a full submission CSV."""

    valid: bool
    total_instructions: int
    num_puzzles: int
    num_valid: int
    num_invalid: int
    max_instructions: int
    max_bytes: int
    errors: tuple[tuple[str, str], ...]
    per_puzzle_counts: dict[str, int]


def serialize_program(program: Sequence[Sequence[Any]]) -> str:
    """Serialize an instruction list to compact UTF-8 JSON."""
    return json.dumps(program, separators=(",", ":"))


def load_puzzles(csv_path: str | Path) -> list[Puzzle]:
    """Load puzzles from a competition CSV file (`puzzles.csv` or `practice_puzzles.csv`)."""
    puzzles: list[Puzzle] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            starting_values = tuple(int(x) for x in json.loads(row["starting_values"]))
            targets = tuple(int(x) for x in json.loads(row["targets"]))
            value_limit = int(row["value_limit"])
            registers = int(row.get("registers") or NUM_REGISTERS)
            lb_raw = row.get("lower_bound")
            lower_bound = int(lb_raw) if lb_raw not in (None, "") else None
            puzzles.append(
                Puzzle(
                    id=row["id"],
                    starting_values=starting_values,
                    targets=targets,
                    value_limit=value_limit,
                    registers=registers,
                    family=row.get("family") or None,
                    design_tier=row.get("design_tier") or None,
                    lower_bound=lower_bound,
                )
            )
    return puzzles


def load_puzzles_dict(csv_path: str | Path) -> dict[str, Puzzle]:
    """Load puzzles indexed by puzzle ID."""
    return {p.id: p for p in load_puzzles(csv_path)}


def _is_strict_int(val: Any) -> bool:
    return type(val) is int


def verify_program(
    puzzle: Puzzle,
    program: Sequence[Any] | str,
    *,
    return_registers: bool = False,
) -> VerificationResult:
    """Simulate and strictly validate a program against all competition rules.

    Accepts either a raw JSON string (as stored in the CSV `program` cell) or a
    parsed sequence of `["op", i, j, d]` instructions.
    """
    if isinstance(program, str):
        byte_length = len(program.encode("utf-8"))
        if byte_length > MAX_PROGRAM_BYTES:
            return VerificationResult(
                valid=False,
                instruction_count=0,
                byte_length=byte_length,
                error=f"Program cell exceeds byte limit: {byte_length} > {MAX_PROGRAM_BYTES}",
            )
        try:
            parsed = json.loads(program)
        except json.JSONDecodeError as exc:
            return VerificationResult(
                valid=False,
                instruction_count=0,
                byte_length=byte_length,
                error=f"Invalid JSON in program cell: {exc}",
            )
        if not isinstance(parsed, list):
            return VerificationResult(
                valid=False,
                instruction_count=0,
                byte_length=byte_length,
                error=f"Program JSON must be a list, got {type(parsed).__name__}",
            )
        instructions: Sequence[Any] = parsed
    elif isinstance(program, (list, tuple)):
        instructions = program
        try:
            serialized = serialize_program(instructions)
        except (TypeError, ValueError) as exc:
            return VerificationResult(
                valid=False,
                instruction_count=len(instructions),
                byte_length=0,
                error=f"Program is not JSON-serializable: {exc}",
            )
        byte_length = len(serialized.encode("utf-8"))
        if byte_length > MAX_PROGRAM_BYTES:
            return VerificationResult(
                valid=False,
                instruction_count=len(instructions),
                byte_length=byte_length,
                error=f"Serialized program exceeds byte limit: {byte_length} > {MAX_PROGRAM_BYTES}",
            )
    else:
        return VerificationResult(
            valid=False,
            instruction_count=0,
            byte_length=0,
            error=f"Program must be a list or JSON string, got {type(program).__name__}",
        )

    instr_count = len(instructions)
    if instr_count > MAX_INSTRUCTIONS:
        return VerificationResult(
            valid=False,
            instruction_count=instr_count,
            byte_length=byte_length,
            error=f"Program exceeds instruction limit: {instr_count} > {MAX_INSTRUCTIONS}",
        )

    num_regs = puzzle.registers
    if len(puzzle.starting_values) > num_regs:
        return VerificationResult(
            valid=False,
            instruction_count=instr_count,
            byte_length=byte_length,
            error=f"Too many starting values ({len(puzzle.starting_values)}) for {num_regs} registers",
        )

    regs: list[int | None] = [None] * num_regs
    for idx, val in enumerate(puzzle.starting_values):
        regs[idx] = val

    remaining_targets = set(puzzle.targets)
    remaining_targets.difference_update(puzzle.starting_values)
    value_limit = puzzle.value_limit

    for step, instr in enumerate(instructions):
        if not isinstance(instr, (list, tuple)) or len(instr) != 4:
            return VerificationResult(
                valid=False,
                instruction_count=instr_count,
                byte_length=byte_length,
                error=f"Step {step}: instruction must be a 4-element array ['op', i, j, d]",
            )

        op, i, j, d = instr
        if type(op) is not str or op not in VALID_OPS:
            return VerificationResult(
                valid=False,
                instruction_count=instr_count,
                byte_length=byte_length,
                error=f"Step {step}: invalid operator {op!r}",
            )

        if not (_is_strict_int(i) and _is_strict_int(j) and _is_strict_int(d)):
            return VerificationResult(
                valid=False,
                instruction_count=instr_count,
                byte_length=byte_length,
                error=f"Step {step}: register indices must be integers, got ({i!r}, {j!r}, {d!r})",
            )

        if not (0 <= i < num_regs and 0 <= j < num_regs and 0 <= d < num_regs):
            return VerificationResult(
                valid=False,
                instruction_count=instr_count,
                byte_length=byte_length,
                error=f"Step {step}: register index out of range 0..{num_regs - 1}: ({i}, {j}, {d})",
            )

        # Read both source registers BEFORE writing destination d.
        a = regs[i]
        b = regs[j]
        if a is None:
            return VerificationResult(
                valid=False,
                instruction_count=instr_count,
                byte_length=byte_length,
                error=f"Step {step}: source register i={i} is undefined",
            )
        if b is None:
            return VerificationResult(
                valid=False,
                instruction_count=instr_count,
                byte_length=byte_length,
                error=f"Step {step}: source register j={j} is undefined",
            )

        if op == "+":
            res = a + b
        elif op == "-":
            if a <= b:
                return VerificationResult(
                    valid=False,
                    instruction_count=instr_count,
                    byte_length=byte_length,
                    error=f"Step {step}: subtraction requires reg[{i}] ({a}) > reg[{j}] ({b})",
                )
            res = a - b
        elif op == "*":
            res = a * b
        else:  # op == "/"
            if b <= 0 or a % b != 0:
                return VerificationResult(
                    valid=False,
                    instruction_count=instr_count,
                    byte_length=byte_length,
                    error=f"Step {step}: division requires exact divisibility: {a} % {b} != 0",
                )
            res = a // b

        if res < 1 or res > value_limit:
            return VerificationResult(
                valid=False,
                instruction_count=instr_count,
                byte_length=byte_length,
                error=f"Step {step}: result {res} out of bounds [1, {value_limit}]",
            )

        regs[d] = res
        if res in remaining_targets:
            remaining_targets.discard(res)

    if remaining_targets:
        missing = tuple(sorted(remaining_targets))
        return VerificationResult(
            valid=False,
            instruction_count=instr_count,
            byte_length=byte_length,
            error=f"Uncovered targets ({len(missing)}): {missing[:5]}{'...' if len(missing) > 5 else ''}",
            missing_targets=missing,
            final_registers=tuple(regs) if return_registers else None,
        )

    return VerificationResult(
        valid=True,
        instruction_count=instr_count,
        byte_length=byte_length,
        final_registers=tuple(regs) if return_registers else None,
    )


def verify_submission_csv(
    puzzles_csv: str | Path,
    submission_csv: str | Path,
) -> SubmissionVerificationReport:
    """Validate an entire submission CSV against a puzzles CSV."""
    puzzles = load_puzzles_dict(puzzles_csv)
    errors: list[tuple[str, str]] = []
    per_puzzle_counts: dict[str, int] = {}
    seen_ids: set[str] = set()
    total_instructions = 0
    num_valid = 0
    num_invalid = 0
    max_instructions = 0
    max_bytes = 0

    sub_path = Path(submission_csv)
    try:
        with sub_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != ["id", "program"]:
                return SubmissionVerificationReport(
                    valid=False,
                    total_instructions=0,
                    num_puzzles=len(puzzles),
                    num_valid=0,
                    num_invalid=len(puzzles),
                    max_instructions=0,
                    max_bytes=0,
                    errors=(
                        (
                            "__header__",
                            f"Expected columns ['id', 'program'], got {reader.fieldnames!r}",
                        ),
                    ),
                    per_puzzle_counts={},
                )

            for row_num, row in enumerate(reader, start=2):
                pid = row.get("id")
                raw_program = row.get("program")
                if pid is None or raw_program is None:
                    num_invalid += 1
                    errors.append((f"row_{row_num}", "Missing 'id' or 'program' column value"))
                    continue
                if pid in seen_ids:
                    num_invalid += 1
                    errors.append((pid, f"Duplicate puzzle ID at row {row_num}"))
                    continue
                seen_ids.add(pid)

                puzzle = puzzles.get(pid)
                if puzzle is None:
                    num_invalid += 1
                    errors.append((pid, "Unknown puzzle ID not present in puzzles CSV"))
                    continue

                res = verify_program(puzzle, raw_program)
                max_bytes = max(max_bytes, res.byte_length)
                if res.valid:
                    num_valid += 1
                    total_instructions += res.instruction_count
                    max_instructions = max(max_instructions, res.instruction_count)
                    per_puzzle_counts[pid] = res.instruction_count
                else:
                    num_invalid += 1
                    errors.append((pid, res.error or "Unknown verification failure"))
    except UnicodeDecodeError as exc:
        return SubmissionVerificationReport(
            valid=False,
            total_instructions=0,
            num_puzzles=len(puzzles),
            num_valid=0,
            num_invalid=len(puzzles),
            max_instructions=0,
            max_bytes=0,
            errors=(("__encoding__", f"Submission must be valid UTF-8: {exc}"),),
            per_puzzle_counts={},
        )

    missing_ids = sorted(set(puzzles.keys()) - seen_ids)
    for pid in missing_ids:
        num_invalid += 1
        errors.append((pid, "Missing puzzle ID in submission"))

    is_valid = len(errors) == 0 and num_valid == len(puzzles)
    return SubmissionVerificationReport(
        valid=is_valid,
        total_instructions=total_instructions,
        num_puzzles=len(puzzles),
        num_valid=num_valid,
        num_invalid=num_invalid,
        max_instructions=max_instructions,
        max_bytes=max_bytes,
        errors=tuple(errors),
        per_puzzle_counts=per_puzzle_counts,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify a Santa 2026 submission CSV against puzzles.csv."
    )
    parser.add_argument(
        "submission_pos",
        nargs="?",
        help="Path to submission CSV (positional alternative to --submission).",
    )
    parser.add_argument(
        "--submission",
        "-s",
        dest="submission_opt",
        help="Path to submission CSV to validate.",
    )
    parser.add_argument(
        "--puzzles",
        "-p",
        default="data/puzzles.csv",
        help="Path to puzzles CSV (default: data/puzzles.csv).",
    )
    parser.add_argument(
        "--max-errors",
        type=int,
        default=20,
        help="Maximum number of errors to print (default: 20).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    submission_path = args.submission_opt or args.submission_pos
    if not submission_path:
        parser.error("Provide a submission CSV path via positional argument or --submission.")

    report = verify_submission_csv(args.puzzles, submission_path)
    status = "VALID" if report.valid else "INVALID"
    print(f"Status: {status}")
    print(f"Puzzles: {report.num_valid}/{report.num_puzzles} valid ({report.num_invalid} invalid)")
    print(f"Total instructions (score): {report.total_instructions:,}")
    print(f"Max program instructions: {report.max_instructions} / {MAX_INSTRUCTIONS}")
    print(f"Max program cell bytes: {report.max_bytes:,} / {MAX_PROGRAM_BYTES:,}")

    if report.errors:
        print(f"\nFirst {min(len(report.errors), args.max_errors)} error(s):")
        for pid, msg in report.errors[: args.max_errors]:
            print(f"  - {pid}: {msg}")
        if len(report.errors) > args.max_errors:
            print(f"  ... and {len(report.errors) - args.max_errors} more.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
