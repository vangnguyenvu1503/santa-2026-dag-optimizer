"""Unit and integration tests for Solver #2 (cpp_rel_dag)."""

from __future__ import annotations

from pathlib import Path

from src.solvers import get_solver
from src.solvers.baseline import BaselineSolver
from src.solvers.cpp_rel_dag import CppRelDagSolver
from src.verifier import NUM_REGISTERS, Puzzle, load_puzzles, load_puzzles_dict, verify_program

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def _make_puzzle(
    pid: str,
    starting_values: tuple[int, ...],
    targets: tuple[int, ...],
    value_limit: int,
    registers: int = NUM_REGISTERS,
) -> Puzzle:
    return Puzzle(
        id=pid,
        starting_values=starting_values,
        targets=targets,
        value_limit=value_limit,
        registers=registers,
    )


class TestCppRelDagEdgeCases:
    def test_registry_lookup(self) -> None:
        solver = get_solver("cpp_rel_dag")
        assert isinstance(solver, CppRelDagSolver)
        assert solver.name == "cpp_rel_dag"

    def test_value_limit_equals_max_target(self) -> None:
        solver = CppRelDagSolver()
        puzzles = [
            _make_puzzle("tight_small", (3, 7), (19, 43, 127), value_limit=127),
            _make_puzzle(
                "tight_rational_order_b",
                (5, 11),
                (120000, 150000, 180000),  # (5/4)*120000 and (3/2)*120000; Order B needed at tight vl
                value_limit=180000,
            ),
            _make_puzzle(
                "tight_medium",
                (5, 11),
                (12345, 98765, 999983),
                value_limit=999983,
            ),
            _make_puzzle(
                "tight_large",
                (13, 29),
                (1234567890123, 987654321098765),
                value_limit=987654321098765,
            ),
            _make_puzzle(
                "tight_60bit",
                (17, 41),
                (999_983_866_824_517_514,),
                value_limit=999_983_866_824_517_514,
            ),
        ]
        progs = solver.solve_batch(puzzles)
        assert len(progs) == len(puzzles)
        for p, prog in zip(puzzles, progs):
            res = verify_program(p, prog)
            assert res.valid, f"{p.id} invalid: {res.error}"

    def test_missing_one_in_starting_values(self) -> None:
        solver = CppRelDagSolver()
        puzzles = [
            _make_puzzle("no_one_target_one", (7,), (1,), value_limit=7),
            _make_puzzle("no_one_multi", (11, 23), (1, 100, 10007, 500009), value_limit=500009),
            _make_puzzle("no_one_dups", (5, 5, 9), (1, 17, 251), value_limit=300),
            _make_puzzle(
                "no_one_shared_gcd",
                (7, 13),
                (98765 * 3 + 2, 98765 * 5 - 1, 98765 * 7 + 3),
                value_limit=98765 * 8,
            ),
        ]
        for p, prog in zip(puzzles, solver.solve_batch(puzzles)):
            res = verify_program(p, prog)
            assert res.valid, f"{p.id} invalid: {res.error}"

    def test_targets_in_starting_values_and_small_regs(self) -> None:
        solver = CppRelDagSolver()
        all_covered = _make_puzzle("all_sv", (4, 15, 27), (4, 27), value_limit=27)
        prog_empty = solver.solve(all_covered)
        assert prog_empty == []
        assert verify_program(all_covered, prog_empty).valid

        puzzles = [
            _make_puzzle("vl_one", (1,), (1,), value_limit=1),
            _make_puzzle("regs_2", (3, 7), (2, 5), value_limit=10, registers=2),
            _make_puzzle("regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
        ]
        for p, prog in zip(puzzles, solver.solve_batch(puzzles)):
            res = verify_program(p, prog)
            assert res.valid, f"{p.id} invalid: {res.error}"


class TestCppRelDagCompetitionPuzzles:
    def test_tiny_practice_puzzles(self) -> None:
        practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
        tiny = [p for p in practice if p.family == "tiny"]
        assert len(tiny) > 0

        solver = CppRelDagSolver()
        progs = solver.solve_batch(tiny)
        assert len(progs) == len(tiny)
        for p, prog in zip(tiny, progs):
            res = verify_program(p, prog)
            assert res.valid, f"{p.id} invalid: {res.error}"

    def test_multiplicative_practice_0001_beats_baseline(self) -> None:
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        p = practice["practice_0001"]
        assert p.family == "multiplicative"

        base_prog = BaselineSolver().solve(p)
        rel_prog = CppRelDagSolver().solve(p)

        res = verify_program(p, rel_prog)
        assert res.valid, res.error
        assert len(rel_prog) < len(base_prog)

    def test_mixed_practice_0002_beats_baseline(self) -> None:
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        p = practice["practice_0002"]
        assert p.family == "mixed"

        base_prog = BaselineSolver().solve(p)
        rel_prog = CppRelDagSolver().solve(p)

        res = verify_program(p, rel_prog)
        assert res.valid, res.error
        assert len(rel_prog) < len(base_prog)

    def test_shared_practice_0004_beats_baseline(self) -> None:
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        p = practice["practice_0004"]
        assert p.family == "shared"

        base_prog = BaselineSolver().solve(p)
        rel_prog = CppRelDagSolver().solve(p)

        res = verify_program(p, rel_prog)
        assert res.valid, res.error
        assert len(rel_prog) < len(base_prog)
