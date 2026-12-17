"""Unit and integration tests for Solver #7 (cpp_dense_mitm)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from src.solvers import get_solver
from src.solvers.baseline import BaselineSolver
from src.solvers.cpp_dense_mitm import CppDenseMitmSolver, _build_subprocess_env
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


def _run_binary_debug(puzzle: Puzzle, extra_flags: tuple[str, ...]) -> tuple[list[list[object]], str]:
    solver = CppDenseMitmSolver()
    payload = json.dumps(
        {
            "id": puzzle.id,
            "starting_values": list(puzzle.starting_values),
            "targets": list(puzzle.targets),
            "value_limit": puzzle.value_limit,
            "registers": puzzle.registers,
        },
        separators=(",", ":"),
    )
    proc = subprocess.run(
        [str(solver.binary_path), "--debug", *extra_flags],
        input=payload + "\n",
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=_build_subprocess_env(),
        timeout=60.0,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    rec = json.loads(proc.stdout.strip())
    return rec["program"], proc.stderr


class TestCppDenseMitmSymmetricEngine:
    def test_direction1_rem_in_r2_q_in_r3_r4_3scratch_reconstruction(self) -> None:
        """Explicitly verify Direction 1 (rem in R2, q in R3/R4) 3-scratch emit passes verifier.py."""
        sv = (7, 11, 17, 23, 31, 43, 59, 83)
        # A in R2: (83 * 59) + 43 = 4940
        A = (83 * 59) + 43
        # rem in R2: (31 * 23) + 17 = 730 (< A)
        rem = (31 * 23) + 17
        # q_r3 in R3: ((83 * 59) * 43) + 31 = 210602 (R2 + V)
        q_r3 = ((83 * 59) * 43) + 31
        # q_r4 in R4: ((83 * 59) * 43) * (59 * 31) + 0 -> 385,134,359 (R2 * R1)
        q_r4 = ((83 * 59) * 43) * (59 * 31)

        t_r3_plus = q_r3 * A + rem
        t_r3_minus = q_r3 * A - rem
        t_r4_plus = q_r4 * A + rem
        t_r4_minus = q_r4 * A - rem
        vl = q_r4 * A + A + 1000

        puzzle = _make_puzzle(
            "mitm_dir1_r3_r4",
            sv,
            (t_r3_plus, t_r3_minus, t_r4_plus, t_r4_minus),
            value_limit=vl,
        )

        prog, stderr = _run_binary_debug(puzzle, ("--mitm-only-dir1",))
        vr = verify_program(puzzle, prog)
        assert vr.valid, f"Direction 1 program invalid: {vr.error} | stderr={stderr}"

        m_r3 = re.search(r"dir1_r3=(\d+)", stderr)
        m_r4 = re.search(r"dir1_r4=(\d+)", stderr)
        assert m_r3 is not None and m_r4 is not None, f"Missing Dir1 stats: {stderr}"
        assert int(m_r3.group(1)) >= 1, f"Expected dir1_r3 >= 1, got stderr={stderr}"
        assert int(m_r4.group(1)) >= 1, f"Expected dir1_r4 >= 1, got stderr={stderr}"

        # Also verify full solver mode produces a valid program
        full_prog = CppDenseMitmSolver().solve(puzzle)
        assert verify_program(puzzle, full_prog).valid

    def test_direction2_q_in_r2_rem_in_r3_r4_3scratch_reconstruction(self) -> None:
        """Explicitly verify Direction 2 (q in R2, rem in R3/R4) 3-scratch emit passes verifier.py."""
        sv = (7, 11, 17, 23, 31, 43, 59, 83)
        # Large A in R2: (83 * 83)^2 = 47,458,321 (R1 self-square -> R2)
        A = (83 * 83) * (83 * 83)
        # q in R2: (43 * 31) + 23 = 1,356
        q = (43 * 31) + 23
        # rem_r3 in R3: ((83 * 59) * 43) + 31 = 210,602 (< A)
        rem_r3 = ((83 * 59) * 43) + 31
        # rem_r4 in R4: ((59 * 43) * 31) * (23 * 17) = 30,750,977 (< A)
        rem_r4 = ((59 * 43) * 31) * (23 * 17)

        t_r3_plus = q * A + rem_r3
        t_r3_minus = q * A - rem_r3
        t_r4_plus = q * A + rem_r4
        t_r4_minus = q * A - rem_r4
        vl = q * A + A + 1000

        puzzle = _make_puzzle(
            "mitm_dir2_r3_r4",
            sv,
            (t_r3_plus, t_r3_minus, t_r4_plus, t_r4_minus),
            value_limit=vl,
        )

        prog, stderr = _run_binary_debug(puzzle, ("--mitm-only-dir2",))
        vr = verify_program(puzzle, prog)
        assert vr.valid, f"Direction 2 program invalid: {vr.error} | stderr={stderr}"

        m_r3 = re.search(r"dir2_r3=(\d+)", stderr)
        m_r4 = re.search(r"dir2_r4=(\d+)", stderr)
        assert m_r3 is not None and m_r4 is not None, f"Missing Dir2 stats: {stderr}"
        assert int(m_r3.group(1)) >= 1, f"Expected dir2_r3 >= 1, got stderr={stderr}"
        assert int(m_r4.group(1)) >= 1, f"Expected dir2_r4 >= 1, got stderr={stderr}"

        # Also verify full solver mode produces a valid program
        full_prog = CppDenseMitmSolver().solve(puzzle)
        assert verify_program(puzzle, full_prog).valid


class TestCppDenseMitmEdgeCases:
    def test_registry_lookup(self) -> None:
        solver = get_solver("cpp_dense_mitm")
        assert isinstance(solver, CppDenseMitmSolver)
        assert solver.name == "cpp_dense_mitm"

    def test_value_limit_equals_max_target(self) -> None:
        solver = CppDenseMitmSolver()
        puzzles = [
            _make_puzzle("tight_small", (3, 7), (19, 43, 127), value_limit=127),
            _make_puzzle(
                "tight_rational",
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
        solver = CppDenseMitmSolver()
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

    def test_targets_in_starting_values_and_small_regs(self) -> None:
        solver = CppDenseMitmSolver()
        all_covered = _make_puzzle("all_sv", (4, 15, 27), (4, 27), value_limit=27)
        prog_empty = solver.solve(all_covered)
        assert prog_empty == []
        assert verify_program(all_covered, prog_empty).valid

        puzzles = [
            _make_puzzle("vl_one", (1,), (1,), value_limit=1),
            _make_puzzle("regs_2", (3, 7), (2, 5), value_limit=10, registers=2),
            _make_puzzle("regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
            _make_puzzle("regs_5", (5,), (1, 7, 19), value_limit=20, registers=5),
            _make_puzzle("tiny_256", (3, 7), (25, 100, 199, 250), value_limit=256),
        ]
        for p, prog in zip(puzzles, solver.solve_batch(puzzles)):
            res = verify_program(p, prog)
            assert res.valid, f"{p.id} invalid: {res.error}"


class TestCppDenseMitmCompetitionPuzzles:
    def test_tiny_practice_puzzles(self) -> None:
        practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
        tiny = [p for p in practice if p.family == "tiny"]
        assert len(tiny) > 0

        solver = CppDenseMitmSolver()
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
        dm_progs = CppDenseMitmSolver().solve_batch(puzzles)
        assert len(dm_progs) == len(puzzles)

        for p, prog in zip(puzzles, dm_progs):
            base_prog = base_solver.solve(p)
            res = verify_program(p, prog)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(prog) < len(base_prog), (
                f"{p.id}: cpp_dense_mitm ({len(prog)}) did not beat baseline ({len(base_prog)})"
            )

    def test_scored_0051_beats_baseline(self) -> None:
        puzzles = load_puzzles_dict(DATA_DIR / "puzzles.csv")
        p = puzzles["scored_0051"]

        base_prog = BaselineSolver().solve(p)
        dm_prog = CppDenseMitmSolver().solve(p)

        res = verify_program(p, dm_prog)
        assert res.valid, res.error
        assert len(dm_prog) < len(base_prog)
