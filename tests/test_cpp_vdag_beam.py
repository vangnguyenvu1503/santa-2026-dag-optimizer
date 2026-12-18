"""Unit and integration tests for Solver #9 (cpp_vdag_beam)."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pytest

from src.solvers import SOLVER_REGISTRY, get_solver
from src.solvers.baseline import BaselineSolver
from src.solvers.cpp_vdag_beam import (
    DEFAULT_BINARY_PATH,
    CppVdagBeamSolver,
    _build_subprocess_env,
)
from src.verifier import Puzzle, load_puzzles_dict, verify_program

PRACTICE_CSV = Path("data/practice_puzzles.csv")
PUZZLES_CSV = Path("data/puzzles.csv")


def test_registry_exports_cpp_vdag_beam() -> None:
    assert "cpp_vdag_beam" in SOLVER_REGISTRY
    solver = get_solver("cpp_vdag_beam")
    assert isinstance(solver, CppVdagBeamSolver)
    assert solver.name == "cpp_vdag_beam"

    seeded = CppVdagBeamSolver(beam_w=12, seed=123)
    args = seeded._build_cli_args()
    assert "--beam-w" in args and "12" in args
    assert "--seed" in args and "123" in args


def _run_scheduler_unit(
    puzzle: Puzzle,
    dag_nodes: list[list[object]],
    seed: int = 42,
) -> dict[str, object]:
    payload = {
        "id": puzzle.id,
        "starting_values": list(puzzle.starting_values),
        "targets": list(puzzle.targets),
        "value_limit": puzzle.value_limit,
        "registers": puzzle.registers,
        "dag_nodes": dag_nodes,
    }
    proc = subprocess.run(
        [str(DEFAULT_BINARY_PATH), "--test-scheduler", "--seed", str(seed)],
        input=json.dumps(payload, separators=(",", ":")) + "\n",
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=_build_subprocess_env(),
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"Scheduler test failed: {proc.stderr}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1
    return json.loads(lines[0])


def test_scheduler_compiles_large_shared_dag_into_48_regs_no_spill() -> None:
    """Compile a >48-node (75-node) Value DAG with heavy sharing cleanly into <=48 registers."""
    sv = (2, 3, 5)
    # Build a 75-node DAG:
    # - 3 starting values (indices 0,1,2)
    # - 6 shared hub nodes (indices 3..8)
    # - 66 computed nodes arranged in 6 sequential chains of length 11 referencing shared hubs
    #   and earlier chain elements (heavy sharing across >48 nodes, schedulable in <=48 regs!).
    dag: list[list[object]] = [
        [2, 0, 0, "in"],
        [3, 0, 0, "in"],
        [5, 0, 0, "in"],
    ]
    vals = [2, 3, 5]

    def add_op(p1: int, p2: int, op: str) -> int:
        a, b = vals[p1], vals[p2]
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        else:
            v = a // b
        dag.append([v, p1, p2, op])
        vals.append(v)
        return len(vals) - 1

    # Shared hubs (indices 3..8)
    h0 = add_op(0, 1, "*")  # 6
    h1 = add_op(1, 2, "*")  # 15
    h2 = add_op(0, 2, "*")  # 10
    h3 = add_op(h0, h1, "+")  # 21
    h4 = add_op(h1, h2, "+")  # 25
    h5 = add_op(h3, h4, "+")  # 46
    hubs = [h0, h1, h2, h3, h4, h5]

    targets: list[int] = []
    # 6 chains of 11 nodes each = 66 nodes -> total 75 DAG nodes (> 48!)
    for c_idx in range(6):
        cur = hubs[c_idx]
        for step in range(11):
            partner = hubs[(c_idx + step + 1) % len(hubs)]
            op = "+" if (step % 3 != 1) else "*"
            if op == "*" and vals[cur] * vals[partner] > 10**15:
                op = "+"
            cur = add_op(cur, partner, op)
            if step in (5, 10):
                targets.append(vals[cur])

    assert len(dag) == 75
    puzzle = Puzzle(
        id="sched_75node_shared",
        starting_values=sv,
        targets=tuple(sorted(set(targets))),
        value_limit=max(vals) * 2,
        registers=48,
    )

    rec = _run_scheduler_unit(puzzle, dag)
    assert rec["valid"] is True
    assert rec["used_spill"] is False
    assert int(rec["peak_live"]) <= 48
    prog = rec["program"]
    assert isinstance(prog, list)
    assert len(prog) <= len(dag) - len(sv)

    vres = verify_program(puzzle, prog)
    assert vres.valid, f"Compiled 48-reg program failed verifier: {vres.error}"


def test_scheduler_high_live_width_spill_recompute_stress() -> None:
    """Force theoretical min live-width >= 53 (> 48 regs) and verify safe spill/recompute."""
    # Starting values: 8 primes large enough to produce >= 52 distinct 1-op values u_0..u_51.
    # Then build cumulative sum S = sum(u_0..u_51), and targets T_k = S + u_k for ALL k=0..51.
    # At the moment S is completed, ALL 52 nodes u_0..u_51 must be live in ANY topological order
    # (peak live >= 53 > 48), forcing the spill/recompute fallback!
    sv = (11, 17, 23, 31, 41, 53, 67, 83)
    dag: list[list[object]] = [[v, 0, 0, "in"] for v in sv]
    vals = list(sv)
    seen = set(sv)

    def add_op(p1: int, p2: int, op: str) -> int:
        a, b = vals[p1], vals[p2]
        v = a + b if op == "+" else a * b
        dag.append([v, p1, p2, op])
        vals.append(v)
        seen.add(v)
        return len(vals) - 1

    # Build 52 distinct 1-op values from sv pairs (+ and *)
    u_nodes: list[int] = []
    for i in range(len(sv)):
        for j in range(i, len(sv)):
            for op in ("+", "*"):
                v = sv[i] + sv[j] if op == "+" else sv[i] * sv[j]
                if v not in seen:
                    u_nodes.append(add_op(i, j, op))
                    if len(u_nodes) == 52:
                        break
            if len(u_nodes) == 52:
                break
        if len(u_nodes) == 52:
            break
    assert len(u_nodes) == 52

    # Cumulative sum S over all 52 u_nodes
    acc = u_nodes[0]
    for k in range(1, len(u_nodes)):
        acc = add_op(acc, u_nodes[k], "+")

    # Targets T_k = S + u_k (every u_k is consumed AFTER S finishes -> min live width >= 53!)
    targets: list[int] = []
    for u in u_nodes:
        t_node = add_op(acc, u, "+")
        targets.append(vals[t_node])

    puzzle = Puzzle(
        id="sched_spill_stress_53live",
        starting_values=sv,
        targets=tuple(sorted(set(targets))),
        value_limit=max(vals) * 2,
        registers=48,
    )

    rec = _run_scheduler_unit(puzzle, dag)
    assert rec["valid"] is True
    assert rec["used_spill"] is True
    assert int(rec["peak_live"]) > 48
    prog = rec["program"]
    assert isinstance(prog, list)

    vres = verify_program(puzzle, prog)
    assert vres.valid, f"Spilled 48-reg program failed verifier: {vres.error}"


def test_hidden_atom_bilinear_with_large_noise_beats_independent() -> None:
    """Synthetic T_k = m_k * a1 * a2 + e_k with |e_k| ~ 500: solver must share hidden atom."""
    a1 = 1009
    a2 = 1511
    H = a1 * a2  # 1,524,599
    pairs = [
        (1, -523),
        (2, +487),
        (3, -419),
        (5, +541),
        (7, -389),
        (11, +613),
        (13, -491),
        (17, +509),
        (19, -467),
        (23, +577),
    ]
    targets = tuple(sorted(m * H + e for m, e in pairs))
    puzzle = Puzzle(
        id="syn_hidden_atom_e500",
        starting_values=(3, 5, 7),
        targets=targets,
        value_limit=max(targets) * 2,
        registers=48,
    )

    solver = CppVdagBeamSolver(beam_w=16, seed=42)
    prog = solver.solve(puzzle)
    res = verify_program(puzzle, prog)
    assert res.valid, res.error

    # Solve each target independently and sum costs
    ind_puzzles = [
        Puzzle(
            id=f"syn_atom_ind_{k}",
            starting_values=puzzle.starting_values,
            targets=(t,),
            value_limit=puzzle.value_limit,
            registers=48,
        )
        for k, t in enumerate(targets)
    ]
    ind_progs = solver.solve_batch(ind_puzzles)
    ind_total = 0
    for ip, iprog in zip(ind_puzzles, ind_progs):
        ires = verify_program(ip, iprog)
        assert ires.valid, ires.error
        ind_total += ires.instruction_count

    assert res.instruction_count < ind_total - 15, (
        f"Expected joint V-DAG beam ({res.instruction_count}) to beat independent ({ind_total}) "
        "by >= 15 ops via shared hidden atom H = a1 * a2"
    )


def test_edge_cases_and_60bit_semiprime() -> None:
    """Test tight value_limit, missing 1, already-covered target, tiny, and 60-bit semiprime."""
    p1 = 1073741789
    p2 = 1073741783
    semi60 = p1 * p2

    cases = [
        Puzzle(
            id="edge_tight_vl",
            starting_values=(3, 5),
            targets=(17, 99, 1000003),
            value_limit=1000003,
            registers=48,
        ),
        Puzzle(
            id="edge_missing_one",
            starting_values=(17, 29),
            targets=(1, 46, 493),
            value_limit=10000,
            registers=48,
        ),
        Puzzle(
            id="edge_already_covered",
            starting_values=(4, 9, 25),
            targets=(4, 25),
            value_limit=25,
            registers=48,
        ),
        Puzzle(
            id="edge_tiny_256",
            starting_values=(2, 3),
            targets=(5, 11, 25, 125, 250),
            value_limit=256,
            registers=48,
        ),
        Puzzle(
            id="edge_semiprime_60bit",
            starting_values=(3, 7, 13),
            targets=(semi60, semi60 - 17),
            value_limit=semi60,
            registers=48,
        ),
    ]

    solver = CppVdagBeamSolver(beam_w=16, seed=42)
    t0 = time.perf_counter()
    progs = solver.solve_batch(cases)
    elapsed = time.perf_counter() - t0

    assert elapsed < 20.0, f"Edge cases stalled: took {elapsed:.2f}s"
    for puz, prog in zip(cases, progs):
        res = verify_program(puz, prog)
        assert res.valid, f"{puz.id} invalid: {res.error}"
    assert len(progs[2]) == 0


@pytest.mark.skipif(not PRACTICE_CSV.exists(), reason="data/practice_puzzles.csv not available")
def test_competition_spot_checks() -> None:
    """Verify tiny, practice_0001, practice_0004, practice_0002, practice_0005, and scored_0051."""
    pdict = load_puzzles_dict(PRACTICE_CSV)
    tiny_puz = next(p for p in pdict.values() if p.family == "tiny")
    selected = [
        tiny_puz,
        pdict["practice_0001"],
        pdict["practice_0004"],
        pdict["practice_0002"],
        pdict["practice_0005"],
    ]
    if PUZZLES_CSV.exists():
        scored = load_puzzles_dict(PUZZLES_CSV)
        if "scored_0051" in scored:
            selected.append(scored["scored_0051"])

    solver = CppVdagBeamSolver(seed=42)
    progs = solver.solve_batch(selected)
    for puz, prog in zip(selected, progs):
        res = verify_program(puz, prog)
        assert res.valid, f"{puz.id}: {res.error}"
        base_res = verify_program(puz, BaselineSolver().solve(puz))
        assert res.instruction_count <= base_res.instruction_count, (
            f"{puz.id}: expected <= baseline ({base_res.instruction_count}), got {res.instruction_count}"
        )
