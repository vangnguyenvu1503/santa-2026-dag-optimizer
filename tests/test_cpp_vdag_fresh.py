"""Unit and integration tests for Solver #10 (cpp_vdag_fresh)."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pytest

from src.solvers import SOLVER_REGISTRY, get_solver
from src.solvers.baseline import BaselineSolver
from src.solvers.cpp_vdag_fresh import (
    DEFAULT_BINARY_PATH,
    CppVdagFreshSolver,
    _build_subprocess_env,
)
from src.verifier import Puzzle, load_puzzles_dict, verify_program

PRACTICE_CSV = Path("data/practice_puzzles.csv")
PUZZLES_CSV = Path("data/puzzles.csv")


def _compute_peak_live(puzzle: Puzzle, prog: list[list[object]]) -> int:
    """Compute exact peak live register count of a verified program."""
    if not prog:
        return 0
    n = len(prog)
    future_read = [False] * puzzle.registers
    peak = 0
    for k in range(n - 1, -1, -1):
        _, i, j, d = prog[k]
        f_before = future_read[:]
        f_before[int(d)] = False
        f_before[int(i)] = True
        f_before[int(j)] = True
        peak = max(peak, sum(f_before), sum(future_read))
        future_read = f_before
    return peak


def _run_cli_json(puzzle: Puzzle, extra_args: list[str]) -> dict[str, object]:
    payload = {
        "id": puzzle.id,
        "starting_values": list(puzzle.starting_values),
        "targets": list(puzzle.targets),
        "value_limit": puzzle.value_limit,
        "registers": puzzle.registers,
    }
    proc = subprocess.run(
        [str(DEFAULT_BINARY_PATH), *extra_args],
        input=json.dumps(payload, separators=(",", ":")) + "\n",
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=_build_subprocess_env(),
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed: {proc.stderr}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1
    return json.loads(lines[0])


def test_registry_exports_cpp_vdag_fresh() -> None:
    assert "cpp_vdag_fresh" in SOLVER_REGISTRY
    solver = get_solver("cpp_vdag_fresh")
    assert isinstance(solver, CppVdagFreshSolver)
    assert solver.name == "cpp_vdag_fresh"

    seeded = CppVdagFreshSolver(beam_w=6, seed=123)
    args = seeded._build_cli_args()
    assert "--beam-w" in args and "6" in args
    assert "--seed" in args and "123" in args


def test_exact_bfs_bootstrap_constants_missing_one() -> None:
    """Verify exact BFS bootstrap finds minimal constant recipes from sv=(17,) lacking 1, with zero bloat."""
    puzzle = Puzzle(
        id="syn_bootstrap_missing_one",
        starting_values=(17,),
        targets=(16, 32, 64),
        value_limit=10000,
        registers=48,
    )

    rec = _run_cli_json(puzzle, ["--test-bootstrap"])
    costs = rec["costs"]
    assert isinstance(costs, dict)
    # 1 = 17/17 (1 op), 16 = 17 - 1 (2 ops), 2 = 1 + 1 (2 ops), 32 = 16 + 16 (3 ops), 64 = 32 + 32 (4 ops)
    assert costs["1"] == 1
    assert costs["2"] == 2
    assert costs["16"] == 2
    assert costs["32"] == 3
    assert costs["64"] == 4
    assert "3" in costs and int(costs["3"]) == 3
    assert "4" in costs and int(costs["4"]) == 3
    assert "8" in costs and int(costs["8"]) == 4

    # Full solve on (16, 32, 64) from (17,) must use exact 4 ops (1=17/17, 16=17-1, 32=16+16, 64=32+32) — zero bloat!
    solver = CppVdagFreshSolver(seed=42)
    prog = solver.solve(puzzle)
    vres = verify_program(puzzle, prog)
    assert vres.valid, vres.error
    assert vres.instruction_count <= 4, f"Expected <=4 ops with no unused bootstrap bloat, got {vres.instruction_count}"


def test_cluster_first_anchor_forest_affine_nearmul_bilinear() -> None:
    """Synthetic multi-cluster puzzle with affine m_i*H+R, near-multiple k*T_j+-e, and bilinear atoms."""
    # Cluster A: Affine m_i * H + R with large 20-bit R
    H = 104729  # prime
    R = 765433  # 20-bit offset
    affine_targets = [m * H + R for m in (2, 3, 5, 7, 11)]

    # Cluster B: Direct near-multiples k * T_root +- e
    root_b = 9876543
    nearmul_targets = [
        root_b,
        3 * root_b + 17,
        7 * root_b - 29,
        13 * root_b + 41,
        19 * root_b - 53,
    ]

    # Cluster C: Bilinear atoms m * a1 * a2 + e
    a1, a2 = 1009, 1511
    B = a1 * a2  # 1,524,599
    bilinear_targets = [
        2 * B + 131,
        5 * B - 197,
        9 * B + 211,
        14 * B - 163,
    ]

    all_targets = tuple(sorted(set(affine_targets + nearmul_targets + bilinear_targets)))
    puzzle = Puzzle(
        id="syn_anchor_forest_multi",
        starting_values=(3, 5, 11),
        targets=all_targets,
        value_limit=max(all_targets) * 2,
        registers=48,
    )

    # 1. Verify anchor forest discovers hubs (including affine H and bilinear B) and merges targets into < NT clusters
    anc = _run_cli_json(puzzle, ["--test-anchors"])
    assert int(anc["num_hubs"]) >= 2
    assert int(anc["num_clusters"]) < len(all_targets) - 4, f"Expected clustered forest, got {anc}"
    hub_vals = {int(h["val"]) for h in anc["hubs"]}  # type: ignore[union-attr]
    assert H in hub_vals or any(int(h["affine_R"]) == R for h in anc["hubs"]), f"Affine hub not detected: {anc}"  # type: ignore[union-attr]

    # 2. Verify full solve beats independent per-target solving by a huge margin AND keeps peak_live very low!
    solver = CppVdagFreshSolver(beam_w=6, seed=42)
    prog = solver.solve(puzzle)
    vres = verify_program(puzzle, prog)
    assert vres.valid, vres.error

    peak = _compute_peak_live(puzzle, prog)
    assert peak <= 36, f"Expected low peak_live from cluster-first ordering, got {peak}"

    ind_puzzles = [
        Puzzle(
            id=f"syn_anc_ind_{k}",
            starting_values=puzzle.starting_values,
            targets=(t,),
            value_limit=puzzle.value_limit,
            registers=48,
        )
        for k, t in enumerate(all_targets)
    ]
    ind_progs = solver.solve_batch(ind_puzzles)
    ind_total = sum(verify_program(ip, pr).instruction_count for ip, pr in zip(ind_puzzles, ind_progs))
    assert vres.instruction_count + 20 <= ind_total, (
        f"Expected >= 20 op savings from anchor clusters: joint={vres.instruction_count} vs ind={ind_total}"
    )


def test_prefix_wash_startup_tax_removal() -> None:
    """Verify Prefix Wash reduces ops when an early high-cost target becomes cheap over the full DAG."""
    # Construct a synthetic puzzle where T_early = T_late1 + T_late2 (or similar reverse dependency)
    # and run Trajectory 7 (hardest-first) or Trajectory 1 with vs without Prefix Wash:
    # Even simpler: T_0 is small-ish but tricky to build early, while later targets build huge shared components
    # whose 1-op combination yields T_0!
    # Starting values: (7, 13, 29)
    # Suppose target A = 1234567891, target B = 9876543211, target C = B - A = 8641975320,
    # plus 8 other independent 36-bit targets so C is built early (ascending / cheapest) with high startup tax,
    # OR A is built early when V is tiny, then after B and C exist, A = B - C costs 1 op!
    rng_targets = [
        104729 * 10007 + 31,      # T0
        104729 * 10007 + 31 + 9876543211,  # T1 = T0 + B
        9876543211,               # B
        5432198761,
        7123456789,
        8234567893,
        6345678917,
        4567891231,
        3456789127,
        2345678911,
        1987654327,
        8912345677,
    ]
    puzzle = Puzzle(
        id="syn_prefix_wash_tax",
        starting_values=(7, 13, 29),
        targets=tuple(sorted(set(rng_targets))),
        value_limit=max(rng_targets) * 2,
        registers=48,
    )

    # Compare single-trajectory greedy (trajectories=1) WITH vs WITHOUT Prefix Wash
    no_wash_solver = CppVdagFreshSolver(
        beam_w=4, seed=42, trajectories=1, extra_args=("--no-prefix-wash",)
    )
    wash_solver = CppVdagFreshSolver(beam_w=4, seed=42, trajectories=1)

    p_no = no_wash_solver.solve(puzzle)
    p_yes = wash_solver.solve(puzzle)
    r_no = verify_program(puzzle, p_no)
    r_yes = verify_program(puzzle, p_yes)
    assert r_no.valid, r_no.error
    assert r_yes.valid, r_yes.error
    assert r_yes.instruction_count < r_no.instruction_count, (
        f"Expected Prefix Wash to strictly reduce startup tax: with={r_yes.instruction_count} vs without={r_no.instruction_count}"
    )


def test_seed_reproducibility() -> None:
    """Same --seed must produce bit-identical valid programs."""
    puzzles = load_puzzles_dict(PRACTICE_CSV)
    p = puzzles["practice_0004"]

    s1 = CppVdagFreshSolver(beam_w=6, seed=777, time_per_puzzle=25.0)
    s2 = CppVdagFreshSolver(beam_w=6, seed=777, time_per_puzzle=25.0)
    prog1 = s1.solve(p)
    prog2 = s2.solve(p)
    assert verify_program(p, prog1).valid
    assert prog1 == prog2


def test_edge_cases_and_60bit_semiprime_non_stall() -> None:
    """Verify edge cases: value_limit == max(targets), missing 1, already covered, tiny, 60-bit semiprime."""
    solver = CppVdagFreshSolver(beam_w=6, seed=42)

    # 1. Target already in starting_values -> 0 ops
    p_cov = Puzzle(id="edge_covered", starting_values=(5, 11, 23), targets=(5, 23), value_limit=23)
    prog_cov = solver.solve(p_cov)
    assert prog_cov == []
    assert verify_program(p_cov, prog_cov).valid

    # 2. Tight value_limit == max(targets) & missing 1
    p_tight = Puzzle(
        id="edge_tight_vl",
        starting_values=(13, 19, 31),
        targets=(1, 100003, 999983, 1000000007),
        value_limit=1000000007,
        registers=48,
    )
    prog_tight = solver.solve(p_tight)
    r_tight = verify_program(p_tight, prog_tight)
    assert r_tight.valid, r_tight.error

    # 3. Tiny puzzle (exact tiny BFS path)
    p_tiny = Puzzle(id="edge_tiny", starting_values=(3, 7), targets=(1, 5, 29, 100), value_limit=200)
    prog_tiny = solver.solve(p_tiny)
    r_tiny = verify_program(p_tiny, prog_tiny)
    assert r_tiny.valid, r_tiny.error
    assert r_tiny.instruction_count <= 8

    # 4. 60-bit hard semiprime non-stall test (product of two 30-bit primes)
    p1 = 1073741789
    p2 = 1073741827
    semi = p1 * p2  # ~1.15e18? Keep < 2^60: use 29-bit * 30-bit = 59-bit
    p1 = 536870909
    p2 = 1073741789
    semi = p1 * p2  # 576,460,729,886,030,601 (60-bit)
    p_semi = Puzzle(
        id="edge_60bit_semiprime",
        starting_values=(17, 23, 37),
        targets=(semi, semi - 1, semi - 1234567),
        value_limit=semi,
        registers=48,
    )
    t0 = time.perf_counter()
    prog_semi = solver.solve(p_semi)
    dt = time.perf_counter() - t0
    r_semi = verify_program(p_semi, prog_semi)
    assert r_semi.valid, r_semi.error
    assert dt < 20.0, f"60-bit semiprime stalled: {dt:.2f}s"


@pytest.mark.skipif(
    not (PRACTICE_CSV.exists() and PUZZLES_CSV.exists()),
    reason="Competition data CSVs not present",
)
def test_competition_spot_checks() -> None:
    """Verify strong valid solutions on practice_0001/0002/0004/0005 and scored_0051."""
    prac = load_puzzles_dict(PRACTICE_CSV)
    comp = load_puzzles_dict(PUZZLES_CSV)
    selected = [
        prac["practice_0001"],
        prac["practice_0002"],
        prac["practice_0004"],
        prac["practice_0005"],
        comp["scored_0051"],
    ]

    solver = CppVdagFreshSolver(seed=42)
    baseline = BaselineSolver()
    progs = solver.solve_batch(selected)
    assert len(progs) == len(selected)

    for p, prog in zip(selected, progs):
        res = verify_program(p, prog)
        assert res.valid, f"{p.id}: {res.error}"
        base_len = verify_program(p, baseline.solve(p)).instruction_count
        assert res.instruction_count < base_len * 0.55, (
            f"{p.id}: fresh={res.instruction_count} not < 55% of baseline={base_len}"
        )
