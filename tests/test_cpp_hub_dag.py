"""Unit and integration tests for Solver #6 (cpp_hub_dag)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from src.solvers import get_solver
from src.solvers.baseline import BaselineSolver
from src.solvers.cpp_hub_dag import CppHubDagSolver, _build_subprocess_env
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


class TestCppHubDagEdgeCases:
    def test_registry_lookup(self) -> None:
        solver = get_solver("cpp_hub_dag")
        assert isinstance(solver, CppHubDagSolver)
        assert solver.name == "cpp_hub_dag"

    def test_value_limit_equals_max_target(self) -> None:
        solver = CppHubDagSolver()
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
        solver = CppHubDagSolver()
        puzzles = [
            _make_puzzle("no_one_target_one", (7,), (1,), value_limit=7),
            _make_puzzle("no_one_multi", (11, 23), (1, 100, 10007, 500009), value_limit=500009),
            _make_puzzle("no_one_dups", (5, 5, 9), (1, 17, 251), value_limit=300),
        ]
        for p, prog in zip(puzzles, solver.solve_batch(puzzles)):
            res = verify_program(p, prog)
            assert res.valid, f"{p.id} invalid: {res.error}"

    def test_targets_in_starting_values_and_small_regs(self) -> None:
        solver = CppHubDagSolver()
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

    def test_synthetic_shared_hub_fires_and_saves_ops(self) -> None:
        """Explicitly verify that shared hubs fire and substantially save ops on a multi-target hub puzzle."""
        H = 987_654_321
        sv = (7, 13, 19)
        targets = (
            H * 3 + 7,
            H * 5 - 13,
            H * 7 + 19,
            H * 11 - 7,
            H * 13 + 13,
            H * 19 - 19,
        )
        vl = H * 20
        joint_puzzle = _make_puzzle("synthetic_hub_cluster", sv, targets, value_limit=vl)

        solver = CppHubDagSolver()
        # Run binary with --debug to explicitly verify hub harvesting counters fire.
        payload = json.dumps(
            {
                "id": joint_puzzle.id,
                "starting_values": list(joint_puzzle.starting_values),
                "targets": list(joint_puzzle.targets),
                "value_limit": joint_puzzle.value_limit,
                "registers": joint_puzzle.registers,
            },
            separators=(",", ":"),
        )
        proc = subprocess.run(
            [str(solver.binary_path), "--debug"],
            input=payload + "\n",
            text=True,
            encoding="utf-8",
            capture_output=True,
            env=_build_subprocess_env(),
            timeout=30.0,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        rec = json.loads(proc.stdout.strip())
        joint_prog = rec["program"]

        vr = verify_program(joint_puzzle, joint_prog)
        assert vr.valid, f"Synthetic hub program invalid: {vr.error}"

        # 1. Explicitly verify hub extraction fired with positive savings in --debug telemetry.
        m = re.search(r"hubs=(\d+)\s+hub_saved=(\d+)", proc.stderr)
        assert m is not None, f"Missing debug hub stats in stderr: {proc.stderr!r}"
        hubs_fired = int(m.group(1))
        hub_saved = int(m.group(2))
        assert hubs_fired >= 1, f"Expected >= 1 shared hub to fire, got {hubs_fired}"
        assert hub_saved >= 10, f"Expected substantial hub op savings, got {hub_saved}"

        # 2. Verify the actual joint program beats summing independent single-target solves by a wide margin.
        single_puzzles = [
            _make_puzzle(f"single_{idx}", sv, (t,), value_limit=vl)
            for idx, t in enumerate(targets)
        ]
        single_progs = solver.solve_batch(single_puzzles)
        sum_independent = sum(len(sp) for sp in single_progs)
        for sp_puz, sp in zip(single_puzzles, single_progs):
            assert verify_program(sp_puz, sp).valid

        assert len(joint_prog) <= sum_independent - 15, (
            f"Joint hub solve ({len(joint_prog)} ops) did not save >= 15 ops vs "
            f"independent sum ({sum_independent} ops)"
        )

        # 3. Verify the shared hub H itself was materialized in a register during execution.
        regs: list[int | None] = [None] * joint_puzzle.registers
        for i, v in enumerate(sv):
            regs[i] = v
        produced_vals: set[int] = set(sv)
        for op, i, j, d in joint_prog:
            a = regs[i]
            b = regs[j]
            assert a is not None and b is not None
            if op == "+":
                val = a + b
            elif op == "-":
                val = a - b
            elif op == "*":
                val = a * b
            else:
                val = a // b
            regs[d] = val
            produced_vals.add(val)
        assert H in produced_vals, f"Shared hub H={H} was not materialized during program execution"


class TestCppHubDagCompetitionPuzzles:
    def test_tiny_practice_puzzles(self) -> None:
        practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
        tiny = [p for p in practice if p.family == "tiny"]
        assert len(tiny) > 0

        solver = CppHubDagSolver()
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
        hd_progs = CppHubDagSolver().solve_batch(puzzles)
        assert len(hd_progs) == len(puzzles)

        for p, prog in zip(puzzles, hd_progs):
            base_prog = base_solver.solve(p)
            res = verify_program(p, prog)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(prog) < len(base_prog), (
                f"{p.id}: cpp_hub_dag ({len(prog)}) did not beat baseline ({len(base_prog)})"
            )

    def test_scored_0051_beats_baseline(self) -> None:
        puzzles = load_puzzles_dict(DATA_DIR / "puzzles.csv")
        p = puzzles["scored_0051"]

        base_prog = BaselineSolver().solve(p)
        hd_prog = CppHubDagSolver().solve(p)

        res = verify_program(p, hd_prog)
        assert res.valid, res.error
        assert len(hd_prog) < len(base_prog)
