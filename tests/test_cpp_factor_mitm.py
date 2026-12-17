"""Unit and integration tests for Solver #5 (cpp_factor_mitm)."""

from __future__ import annotations

import time
from pathlib import Path

from src.solvers import get_solver
from src.solvers.baseline import BaselineSolver
from src.solvers.cpp_factor_mitm import CppFactorMitmSolver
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


class TestCppFactorMitmEdgeCases:
    def test_registry_lookup(self) -> None:
        solver = get_solver("cpp_factor_mitm")
        assert isinstance(solver, CppFactorMitmSolver)
        assert solver.name == "cpp_factor_mitm"

    def test_value_limit_equals_max_target(self) -> None:
        solver = CppFactorMitmSolver()
        puzzles = [
            _make_puzzle("tight_small", (3, 7), (19, 43, 127), value_limit=127),
            _make_puzzle(
                "tight_rational_order_b",
                (5, 11),
                (120000, 150000, 180000),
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
        solver = CppFactorMitmSolver()
        puzzles = [
            _make_puzzle("no_one_target_one", (7,), (1,), value_limit=7),
            _make_puzzle("no_one_multi", (11, 23), (1, 100, 10007, 500009), value_limit=500009),
            _make_puzzle("no_one_dups", (5, 5, 9), (1, 17, 251), value_limit=300),
            _make_puzzle(
                "no_one_latent_cluster",
                (7, 13),
                (98765 * 3 + 2, 98765 * 5 - 1, 98765 * 7 + 3, 98765 * 11 - 5),
                value_limit=98765 * 12,
            ),
        ]
        for p, prog in zip(puzzles, solver.solve_batch(puzzles)):
            res = verify_program(p, prog)
            assert res.valid, f"{p.id} invalid: {res.error}"

    def test_large_primes_and_semiprimes_never_hang(self) -> None:
        """Verify Miller-Rabin + bounded Brent Pollard's Rho never stall on 60-bit primes/semiprimes."""
        solver = CppFactorMitmSolver(timeout_sec=30.0)
        # Two 30-bit primes whose product is a hard ~60-bit semiprime, plus a ~60-bit prime
        p1 = 999_999_937
        p2 = 999_999_929
        semiprime_60b = p1 * p2  # 999,999,866,000,004,473 (hard semiprime)
        prime_60b = 999_999_999_999_999_989  # prime
        prime_sq = 999_999_893 * 999_999_893  # prime square
        bal_prod = 123_456_791 * 8_100_007  # balanced product + small shift
        vl = max(semiprime_60b, prime_60b, prime_sq)

        puzzles = [
            _make_puzzle(
                "hard_primes_semiprimes",
                (7, 13, 29),
                (prime_60b, semiprime_60b, prime_sq, bal_prod + 7, bal_prod - 13),
                value_limit=vl,
            ),
            _make_puzzle(
                "hard_semiprime_tight",
                (11, 19),
                (semiprime_60b,),
                value_limit=semiprime_60b,
            ),
        ]
        t0 = time.perf_counter()
        progs = solver.solve_batch(puzzles)
        elapsed = time.perf_counter() - t0
        assert elapsed < 20.0, f"Factorization stalled on hard semiprimes: {elapsed:.2f}s"
        for p, prog in zip(puzzles, progs):
            res = verify_program(p, prog)
            assert res.valid, f"{p.id} invalid: {res.error}"

    def test_targets_in_starting_values_and_small_regs(self) -> None:
        solver = CppFactorMitmSolver()
        all_covered = _make_puzzle("all_sv", (4, 15, 27), (4, 27), value_limit=27)
        prog_empty = solver.solve(all_covered)
        assert prog_empty == []
        assert verify_program(all_covered, prog_empty).valid

        puzzles = [
            _make_puzzle("vl_one", (1,), (1,), value_limit=1),
            _make_puzzle("regs_2", (3, 7), (2, 5), value_limit=10, registers=2),
            _make_puzzle("regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
            _make_puzzle("regs_5", (5,), (1, 7, 19), value_limit=20, registers=5),
        ]
        for p, prog in zip(puzzles, solver.solve_batch(puzzles)):
            res = verify_program(p, prog)
            assert res.valid, f"{p.id} invalid: {res.error}"


class TestCppFactorMitmCompetitionPuzzles:
    def test_tiny_practice_puzzles(self) -> None:
        practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
        tiny = [p for p in practice if p.family == "tiny"]
        assert len(tiny) > 0

        solver = CppFactorMitmSolver()
        progs = solver.solve_batch(tiny)
        assert len(progs) == len(tiny)
        for p, prog in zip(tiny, progs):
            res = verify_program(p, prog)
            assert res.valid, f"{p.id} invalid: {res.error}"

    def test_practice_0001_0002_0004_0005_beat_baseline(self) -> None:
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        pids = ("practice_0001", "practice_0002", "practice_0004", "practice_0005")
        puzzles = [practice[pid] for pid in pids]

        base_solver = BaselineSolver()
        fm_progs = CppFactorMitmSolver().solve_batch(puzzles)
        assert len(fm_progs) == len(puzzles)

        for p, prog in zip(puzzles, fm_progs):
            base_prog = base_solver.solve(p)
            res = verify_program(p, prog)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(prog) < len(base_prog), (
                f"{p.id}: cpp_factor_mitm ({len(prog)}) did not beat baseline ({len(base_prog)})"
            )

    def test_scored_0051_beats_baseline(self) -> None:
        puzzles = load_puzzles_dict(DATA_DIR / "puzzles.csv")
        p = puzzles["scored_0051"]

        base_prog = BaselineSolver().solve(p)
        fm_prog = CppFactorMitmSolver().solve(p)

        res = verify_program(p, fm_prog)
        assert res.valid, res.error
        assert len(fm_prog) < len(base_prog)
