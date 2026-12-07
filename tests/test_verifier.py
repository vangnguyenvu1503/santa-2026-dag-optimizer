"""Comprehensive pytest suite for verifier edge cases, sample submission, baseline, and merger."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.merger import merge_programs
from src.solvers.baseline import BaselineSolver
from src.verifier import (
    MAX_INSTRUCTIONS,
    MAX_PROGRAM_BYTES,
    NUM_REGISTERS,
    Puzzle,
    load_puzzles,
    verify_program,
    verify_submission_csv,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def _make_puzzle(
    starting_values: tuple[int, ...] = (3, 5),
    targets: tuple[int, ...] = (8,),
    value_limit: int = 100,
    registers: int = NUM_REGISTERS,
) -> Puzzle:
    return Puzzle(
        id="test_puzzle",
        starting_values=starting_values,
        targets=targets,
        value_limit=value_limit,
        registers=registers,
    )


class TestVerifierBasicRules:
    def test_all_four_ops_valid(self) -> None:
        puzzle = _make_puzzle(starting_values=(6, 2), targets=(8, 4, 12, 3), value_limit=20)
        prog = [
            ["+", 0, 1, 2],  # 8
            ["-", 0, 1, 3],  # 4
            ["*", 0, 1, 4],  # 12
            ["/", 0, 1, 5],  # 3
        ]
        res = verify_program(puzzle, prog, return_registers=True)
        assert res.valid, res.error
        assert res.instruction_count == 4
        assert res.final_registers is not None
        assert res.final_registers[:6] == (6, 2, 8, 4, 12, 3)

    def test_same_source_register_allowed(self) -> None:
        puzzle = _make_puzzle(starting_values=(7,), targets=(1, 14, 49), value_limit=100)
        prog = [
            ["/", 0, 0, 1],  # 1
            ["+", 0, 0, 2],  # 14
            ["*", 0, 0, 3],  # 49
        ]
        res = verify_program(puzzle, prog)
        assert res.valid, res.error

    def test_read_before_write_overwriting_sources_and_initial_values(self) -> None:
        puzzle = _make_puzzle(starting_values=(4, 9), targets=(13, 26, 1), value_limit=100)
        prog = [
            ["+", 0, 1, 0],  # reads reg[0]=4, reg[1]=9 -> writes reg[0]=13
            ["+", 0, 0, 0],  # reads reg[0]=13, reg[0]=13 -> writes reg[0]=26
            ["/", 0, 0, 0],  # reads reg[0]=26 -> writes reg[0]=1
        ]
        res = verify_program(puzzle, prog, return_registers=True)
        assert res.valid, res.error
        assert res.final_registers is not None
        assert res.final_registers[0] == 1

    def test_targets_covered_persist_after_overwrite(self) -> None:
        puzzle = _make_puzzle(starting_values=(2,), targets=(4, 8), value_limit=100)
        prog = [
            ["+", 0, 0, 0],  # reg[0]=4 (covers 4)
            ["+", 0, 0, 0],  # reg[0]=8 (overwrites 4, covers 8)
            ["/", 0, 0, 0],  # reg[0]=1 (overwrites 8)
        ]
        res = verify_program(puzzle, prog)
        assert res.valid, res.error

    def test_targets_already_in_starting_values(self) -> None:
        puzzle = _make_puzzle(starting_values=(5, 11), targets=(5, 11), value_limit=20)
        res = verify_program(puzzle, [])
        assert res.valid, res.error
        assert res.instruction_count == 0

    def test_partial_starting_value_target_still_counts_if_overwritten(self) -> None:
        puzzle = _make_puzzle(starting_values=(5,), targets=(5, 10), value_limit=20)
        prog = [["+", 0, 0, 0]]  # overwrites initial 5 with 10
        res = verify_program(puzzle, prog)
        assert res.valid, res.error

    def test_missing_targets_rejected(self) -> None:
        puzzle = _make_puzzle(starting_values=(2,), targets=(4, 6, 8), value_limit=20)
        prog = [["+", 0, 0, 1]]  # produces 4 only
        res = verify_program(puzzle, prog)
        assert not res.valid
        assert res.missing_targets == (6, 8)


class TestVerifierArithmeticConstraints:
    def test_subtraction_equal_rejected(self) -> None:
        puzzle = _make_puzzle(starting_values=(5,), targets=(5,), value_limit=20)
        res = verify_program(puzzle, [["-", 0, 0, 1]])
        assert not res.valid
        assert "subtraction" in (res.error or "").lower()

    def test_subtraction_negative_rejected(self) -> None:
        puzzle = _make_puzzle(starting_values=(3, 5), targets=(3,), value_limit=20)
        res = verify_program(puzzle, [["-", 0, 1, 2]])
        assert not res.valid

    def test_subtraction_result_one_allowed(self) -> None:
        puzzle = _make_puzzle(starting_values=(6, 5), targets=(1,), value_limit=20)
        res = verify_program(puzzle, [["-", 0, 1, 2]])
        assert res.valid, res.error

    def test_division_non_exact_rejected(self) -> None:
        puzzle = _make_puzzle(starting_values=(7, 3), targets=(2,), value_limit=20)
        res = verify_program(puzzle, [["/", 0, 1, 2]])
        assert not res.valid
        assert "division" in (res.error or "").lower()

    def test_result_at_value_limit_allowed(self) -> None:
        puzzle = _make_puzzle(starting_values=(5, 2), targets=(10,), value_limit=10)
        res = verify_program(puzzle, [["*", 0, 1, 2]])
        assert res.valid, res.error

    def test_result_exceeding_value_limit_rejected(self) -> None:
        puzzle = _make_puzzle(starting_values=(5, 3), targets=(5,), value_limit=14)
        res = verify_program(puzzle, [["*", 0, 1, 2]])  # 15 > 14
        assert not res.valid
        assert "out of bounds" in (res.error or "").lower()

    def test_large_64bit_overflow_detection(self) -> None:
        limit = 999_983_866_824_517_514
        puzzle = _make_puzzle(
            starting_values=(1_000_000_000, 1_000_000_000),
            targets=(1_000_000_000,),
            value_limit=limit,
        )
        # 10^18 > limit
        res = verify_program(puzzle, [["*", 0, 1, 2]])
        assert not res.valid


class TestVerifierRegisterAndFormatValidation:
    def test_undefined_source_i_rejected(self) -> None:
        puzzle = _make_puzzle(starting_values=(4,), targets=(4,), value_limit=20)
        res = verify_program(puzzle, [["+", 1, 0, 2]])
        assert not res.valid
        assert "undefined" in (res.error or "").lower()

    def test_undefined_source_j_rejected(self) -> None:
        puzzle = _make_puzzle(starting_values=(4,), targets=(4,), value_limit=20)
        res = verify_program(puzzle, [["+", 0, 47, 2]])
        assert not res.valid
        assert "undefined" in (res.error or "").lower()

    def test_register_47_allowed_and_48_rejected(self) -> None:
        puzzle = _make_puzzle(starting_values=(3,), targets=(6,), value_limit=20)
        assert verify_program(puzzle, [["+", 0, 0, 47]]).valid
        assert not verify_program(puzzle, [["+", 0, 0, 48]]).valid
        assert not verify_program(puzzle, [["+", -1, 0, 1]]).valid

    def test_boolean_register_index_rejected(self) -> None:
        puzzle = _make_puzzle(starting_values=(3, 4), targets=(7,), value_limit=20)
        # In Python isinstance(True, int) is True, so strict int check is essential.
        res = verify_program(puzzle, [["+", False, True, 2]])
        assert not res.valid

    def test_float_register_index_rejected(self) -> None:
        puzzle = _make_puzzle(starting_values=(3, 4), targets=(7,), value_limit=20)
        res = verify_program(puzzle, [["+", 0.0, 1, 2]])
        assert not res.valid

    @pytest.mark.parametrize("bad_op", ["%", "//", "^", "**", "", 1, None])
    def test_invalid_operator_rejected(self, bad_op: object) -> None:
        puzzle = _make_puzzle(starting_values=(4, 2), targets=(4,), value_limit=20)
        res = verify_program(puzzle, [[bad_op, 0, 1, 2]])
        assert not res.valid

    def test_malformed_instruction_length_and_json(self) -> None:
        puzzle = _make_puzzle(starting_values=(2,), targets=(2,), value_limit=20)
        assert not verify_program(puzzle, [["+", 0, 0]]).valid
        assert not verify_program(puzzle, [["+", 0, 0, 1, 2]]).valid
        assert not verify_program(puzzle, "{not valid json").valid
        assert not verify_program(puzzle, '{"op":"+"}').valid


class TestVerifierLimits:
    def test_instruction_count_boundary(self) -> None:
        puzzle = _make_puzzle(starting_values=(1,), targets=(1,), value_limit=10)
        exact_limit_prog = [["*", 0, 0, 1]] * MAX_INSTRUCTIONS
        over_limit_prog = [["*", 0, 0, 1]] * (MAX_INSTRUCTIONS + 1)
        assert verify_program(puzzle, exact_limit_prog).valid
        res_over = verify_program(puzzle, over_limit_prog)
        assert not res_over.valid
        assert "instruction limit" in (res_over.error or "").lower()

    def test_byte_limit_boundary(self) -> None:
        puzzle = _make_puzzle(starting_values=(1,), targets=(1,), value_limit=10)
        base = "[]"
        exact_bytes_str = base + (" " * (MAX_PROGRAM_BYTES - len(base)))
        over_bytes_str = base + (" " * (MAX_PROGRAM_BYTES - len(base) + 1))

        res_exact = verify_program(puzzle, exact_bytes_str)
        assert res_exact.valid, res_exact.error
        assert res_exact.byte_length == MAX_PROGRAM_BYTES

        res_over = verify_program(puzzle, over_bytes_str)
        assert not res_over.valid
        assert res_over.byte_length == MAX_PROGRAM_BYTES + 1
        assert "byte limit" in (res_over.error or "").lower()


class TestSampleSubmissionAndBaseline:
    def test_sample_submission_is_completely_valid(self) -> None:
        puzzles_csv = DATA_DIR / "puzzles.csv"
        sample_csv = DATA_DIR / "sample_submission.csv"
        report = verify_submission_csv(puzzles_csv, sample_csv)
        assert report.valid, f"Sample submission errors: {report.errors[:5]}"
        assert report.num_puzzles == 1000
        assert report.num_valid == 1000
        assert report.num_invalid == 0
        assert report.total_instructions == 1_490_379
        assert report.max_instructions <= MAX_INSTRUCTIONS
        assert report.max_bytes <= MAX_PROGRAM_BYTES

    def test_baseline_solver_valid_on_all_scored_puzzles(self) -> None:
        puzzles = load_puzzles(DATA_DIR / "puzzles.csv")
        solver = BaselineSolver()
        total = 0
        for puzzle in puzzles:
            prog = solver.solve(puzzle)
            res = verify_program(puzzle, prog)
            assert res.valid, f"Baseline failed on {puzzle.id}: {res.error}"
            total += res.instruction_count
        # Baseline radix solver should strictly beat sample_submission (1,490,379).
        assert total < 1_490_379

    def test_baseline_solver_edge_cases(self) -> None:
        solver = BaselineSolver()
        edge_puzzles = [
            _make_puzzle(starting_values=(1,), targets=(1,), value_limit=1),
            _make_puzzle(starting_values=(5,), targets=(1,), value_limit=5),
            _make_puzzle(starting_values=(1,), targets=(1, 2, 5), value_limit=7),
            _make_puzzle(starting_values=(11,), targets=(4, 7), value_limit=12),
            _make_puzzle(starting_values=(3, 7), targets=(2, 5), value_limit=10, registers=2),
        ]
        for p in edge_puzzles:
            prog = solver.solve(p)
            res = verify_program(p, prog)
            assert res.valid, f"Edge case failed ({p}): {res.error}"


class TestMerger:
    def test_merger_only_accepts_verified_strictly_shorter(self, tmp_path: Path) -> None:
        puzzles_csv = tmp_path / "puzzles.csv"
        with puzzles_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
            writer.writerow(["p1", "[2]", "[4, 8]", "20", "48"])
            writer.writerow(["p2", "[3]", "[6]", "20", "48"])

        best_csv = tmp_path / "best_merged.csv"
        # Bootstrap with valid 3-op (p1) and 1-op (p2) programs.
        init_candidates = {
            "p1": [["+", 0, 0, 1], ["+", 1, 1, 2], ["+", 2, 2, 3]],  # 4, 8, 16 (3 ops)
            "p2": [["+", 0, 0, 1]],  # 6 (1 op)
        }
        # Note: 16 <= 20 so valid!
        r1 = merge_programs(puzzles_csv, init_candidates, best_csv=best_csv)
        assert r1.wrote_file
        assert r1.new_total == 4

        # Second merge: p1 gets strictly shorter (2 ops), p2 gets invalid (0 ops, misses target).
        next_candidates = {
            "p1": [["+", 0, 0, 1], ["+", 1, 1, 2]],  # 2 ops (strictly shorter)
            "p2": [],  # invalid!
        }
        r2 = merge_programs(puzzles_csv, next_candidates, best_csv=best_csv)
        assert r2.wrote_file
        assert r2.improved_count == 1
        assert r2.total_saved == 1
        assert r2.skipped_invalid == 1
        assert r2.new_total == 3

        # Third merge: equal length for p1, longer for p2 -> should NOT overwrite.
        tie_candidates = {
            "p1": [["+", 0, 0, 0], ["+", 0, 0, 0]],  # 2 ops (tie)
            "p2": [["+", 0, 0, 1], ["*", 1, 0, 2]],  # 2 ops (longer)
        }
        r3 = merge_programs(puzzles_csv, tie_candidates, best_csv=best_csv)
        assert not r3.wrote_file
        assert r3.improved_count == 0
        assert r3.skipped_not_shorter == 2
        assert r3.new_total == 3

        # Verify persisted CSV is completely valid.
        final_report = verify_submission_csv(puzzles_csv, best_csv)
        assert final_report.valid
        assert final_report.total_instructions == 3
