"""Unit and integration tests for Solver #1 (cpp_dict_beam)."""

from __future__ import annotations

from pathlib import Path

from src.solvers import get_solver
from src.solvers.baseline import BaselineSolver
from src.solvers.cpp_dict_beam import CppDictBeamSolver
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


class TestCppDictBeamEdgeCases:
    def test_registry_lookup(self) -> None:
        solver = get_solver("cpp_dict_beam")
        assert isinstance(solver, CppDictBeamSolver)
        assert solver.name == "cpp_dict_beam"

    def test_value_limit_equals_max_target(self) -> None:
        solver = CppDictBeamSolver()
        puzzles = [
            _make_puzzle("tight_small", (3, 7), (19, 43, 127), value_limit=127),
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
        solver = CppDictBeamSolver()
        puzzles = [
            _make_puzzle("no_one_target_one", (7,), (1,), value_limit=7),
            _make_puzzle("no_one_multi", (11, 23), (1, 100, 10007, 500009), value_limit=500009),
            _make_puzzle("no_one_dups", (5, 5, 9), (1, 17, 251), value_limit=300),
        ]
        for p, prog in zip(puzzles, solver.solve_batch(puzzles)):
            res = verify_program(p, prog)
            assert res.valid, f"{p.id} invalid: {res.error}"

    def test_targets_in_starting_values(self) -> None:
        solver = CppDictBeamSolver()
        all_covered = _make_puzzle("all_sv", (4, 15, 27), (4, 27), value_limit=27)
        prog_empty = solver.solve(all_covered)
        assert prog_empty == []
        assert verify_program(all_covered, prog_empty).valid

        partial = _make_puzzle("partial_sv", (1, 6, 13), (6, 13, 19, 777), value_limit=800)
        prog_partial = solver.solve(partial)
        res = verify_program(partial, prog_partial)
        assert res.valid, res.error

    def test_small_registers_and_minimal_value_limit(self) -> None:
        solver = CppDictBeamSolver()
        puzzles = [
            _make_puzzle("vl_one", (1,), (1,), value_limit=1),
            _make_puzzle("regs_2", (3, 7), (2, 5), value_limit=10, registers=2),
            _make_puzzle("regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
        ]
        for p, prog in zip(puzzles, solver.solve_batch(puzzles)):
            res = verify_program(p, prog)
            assert res.valid, f"{p.id} invalid: {res.error}"


class TestCppDictBeamCompetitionPuzzles:
    def test_tiny_practice_puzzles(self) -> None:
        practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
        tiny = [p for p in practice if p.family == "tiny"]
        assert len(tiny) > 0

        solver = CppDictBeamSolver()
        progs = solver.solve_batch(tiny)
        assert len(progs) == len(tiny)
        for p, prog in zip(tiny, progs):
            res = verify_program(p, prog)
            assert res.valid, f"{p.id} invalid: {res.error}"

    def test_practice_0004_beats_baseline(self) -> None:
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        p = practice["practice_0004"]

        base_prog = BaselineSolver().solve(p)
        cpp_prog = CppDictBeamSolver().solve(p)

        res = verify_program(p, cpp_prog)
        assert res.valid, res.error
        assert len(cpp_prog) < len(base_prog)

    def test_scored_0051_beats_baseline(self) -> None:
        scored = load_puzzles_dict(DATA_DIR / "puzzles.csv")
        p = scored["scored_0051"]

        base_prog = BaselineSolver().solve(p)
        cpp_prog = CppDictBeamSolver().solve(p)

        res = verify_program(p, cpp_prog)
        assert res.valid, res.error
        assert len(cpp_prog) < len(base_prog)
