"""Unit and structural integration tests for Solver #8 (cpp_struct_dag)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from src.solvers import SOLVER_REGISTRY, get_solver
from src.solvers.baseline import BaselineSolver
from src.solvers.cpp_struct_dag import CppStructDagSolver
from src.verifier import Puzzle, load_puzzles_dict, verify_program

PRACTICE_CSV = Path("data/practice_puzzles.csv")


def test_registry_exports_cpp_struct_dag() -> None:
    assert "cpp_struct_dag" in SOLVER_REGISTRY
    solver = get_solver("cpp_struct_dag")
    assert isinstance(solver, CppStructDagSolver)
    assert solver.name == "cpp_struct_dag"


def test_global_factor_exponent_cse_saves_ops() -> None:
    """Synthetic multiplicative puzzle where 12 targets share heavy prime-power subproducts."""
    # Shared core subproduct S = 3^4 * 5^3 * 7^2 * 11^2 = 81 * 125 * 49 * 121 = 60,031,125
    # Targets are S * small_primes / squares so global factor-exponent CSE should share S cleanly!
    S = (3**4) * (5**3) * (7**2) * (11**2)
    multipliers = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
    targets = tuple(S * m for m in multipliers)
    puzzle = Puzzle(
        id="syn_factor_cse",
        starting_values=(2, 3, 5),
        targets=targets,
        value_limit=max(targets) * 4,
        registers=48,
    )
    solver = CppStructDagSolver()
    prog = solver.solve(puzzle)
    res = verify_program(puzzle, prog)
    assert res.valid, res.error

    # Compare against solving each target independently with the same solver (sum of individual costs)
    ind_total = sum(
        verify_program(
            Puzzle(
                id=f"syn_ind_{k}",
                starting_values=puzzle.starting_values,
                targets=(t,),
                value_limit=puzzle.value_limit,
                registers=48,
            ),
            solver.solve(
                Puzzle(
                    id=f"syn_ind_{k}",
                    starting_values=puzzle.starting_values,
                    targets=(t,),
                    value_limit=puzzle.value_limit,
                    registers=48,
                )
            ),
        ).instruction_count
        for k, t in enumerate(targets)
    )
    # Global CSE shares S across all 12 targets: joint should be dramatically shorter!
    assert res.instruction_count <= 40, f"Expected <=40 ops with CSE, got {res.instruction_count}"
    assert res.instruction_count < ind_total - 40, (
        f"Expected >=40 op saving vs independent chains ({ind_total}), got {res.instruction_count}"
    )


def test_difference_gcd_affine_large_25bit_offset() -> None:
    """Synthetic affine cluster T_i = m_i * H + R with a large 25-bit shared offset R."""
    H = 9876543  # ~24-bit hidden modulus
    R = 27654321  # 25-bit arbitrary shared offset
    ms = [1, 2, 4, 5, 8, 9, 12, 15, 16, 20]
    targets = tuple(m * H + R for m in ms)
    puzzle = Puzzle(
        id="syn_diff_gcd_large_R",
        starting_values=(3, 7, 11),
        targets=targets,
        value_limit=max(targets) * 2,
        registers=48,
    )
    solver = CppStructDagSolver()
    prog = solver.solve(puzzle)
    res = verify_program(puzzle, prog)
    assert res.valid, res.error

    base_res = verify_program(puzzle, BaselineSolver().solve(puzzle))
    # Independent 29-bit targets would cost ~70-90 ops; Diff-GCD builds H & anchor once + 1-2 ops/step!
    assert res.instruction_count <= 34, (
        f"Expected <=34 ops via Diff-GCD affine stepping, got {res.instruction_count}"
    )
    assert res.instruction_count < base_res.instruction_count * 0.25


def test_continued_fraction_rational_links_respect_value_limit() -> None:
    """Synthetic rational chain T_{k+1} = (p * T_k + e) / q with tight value_limit."""
    # Build a rational chain where T0 is large, and subsequent targets satisfy
    # 7 * T1 = 11 * T0 + 3, 5 * T2 = 9 * T1 - 2, 13 * T3 = 8 * T2 + 5 (respecting tight value_limit!)
    T0 = 7 * 13 * 1234567 + 2  # ~1.12e8
    # Pick exact integer rational links:
    # T1 = (11 * T0 + e1) // 7 where (11 * T0 + e1) % 7 == 0
    rem1 = (11 * T0) % 7
    e1 = (7 - rem1) % 7
    T1 = (11 * T0 + e1) // 7
    rem2 = (9 * T1) % 5
    e2 = -rem2
    T2 = (9 * T1 + e2) // 5
    rem3 = (8 * T2) % 13
    e3 = (13 - rem3) % 13
    T3 = (8 * T2 + e3) // 13
    # Tight value_limit: allows divide-first Order B or tight Order A, never overflows!
    targets = tuple(sorted({T0, T1, T2, T3}))
    # Test BOTH generous limit (allows multiply-first) and tight limit (value_limit == max(targets))!
    for suffix, vl in [("generous", max(targets) * 16), ("tight", max(targets))]:
        puzzle = Puzzle(
            id=f"syn_cf_rational_{suffix}",
            starting_values=(2, 5, 7),
            targets=targets,
            value_limit=vl,
            registers=48,
        )
        solver = CppStructDagSolver()
        prog = solver.solve(puzzle)
        res = verify_program(puzzle, prog)
        assert res.valid, f"{suffix}: {res.error}"
        assert res.instruction_count <= 32, (
            f"{suffix}: expected compact rational chain (<=32 ops), got {res.instruction_count}"
        )


def test_edge_cases_and_60bit_semiprime_non_stall() -> None:
    """Test value_limit==max(targets), missing 1, target in starting_values, and 60-bit semiprime."""
    # Two 30-bit primes whose product is ~60-bit semiprime (must not stall Pollard's Rho!)
    p1 = 1073741789
    p2 = 1073741783
    semi60 = p1 * p2  # 1,152,921,422,953,241,987 > 2^59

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

    solver = CppStructDagSolver()
    t0 = time.perf_counter()
    progs = solver.solve_batch(cases)
    elapsed = time.perf_counter() - t0

    assert elapsed < 15.0, f"60-bit semiprime stalled: took {elapsed:.2f}s"
    for puz, prog in zip(cases, progs):
        res = verify_program(puz, prog)
        assert res.valid, f"{puz.id} invalid: {res.error}"
    # Already-covered puzzle should produce 0 instructions
    assert len(progs[2]) == 0


@pytest.mark.skipif(not PRACTICE_CSV.exists(), reason="data/practice_puzzles.csv not available")
def test_practice_spot_checks() -> None:
    """Verify practice_0001 (mult), practice_0002 (mixed), practice_0004 (shared), and a tiny puzzle."""
    pdict = load_puzzles_dict(PRACTICE_CSV)
    tiny_puz = next(p for p in pdict.values() if p.family == "tiny")
    selected = [tiny_puz, pdict["practice_0001"], pdict["practice_0004"], pdict["practice_0002"]]

    solver = CppStructDagSolver()
    progs = solver.solve_batch(selected)
    for puz, prog in zip(selected, progs):
        res = verify_program(puz, prog)
        assert res.valid, f"{puz.id}: {res.error}"
        base_res = verify_program(puz, BaselineSolver().solve(puz))
        assert res.instruction_count <= base_res.instruction_count, (
            f"{puz.id}: expected <= baseline ({base_res.instruction_count}), got {res.instruction_count}"
        )
