"""Unit and integration tests for LNS v5 ILS:
  - Pass 1A: SSA Distributive Factoring (a*c + b*c -> (a+b)*c) & Re-association
  - Pass 1B: 3-to-2 & 4-to-3 Exclusive Cone Superoptimizer (targets & shared non-targets)
  - Pass 2A: Unrestricted v1 % M (v1 > M) Residue Bucket Jumps
  - Pass 2B: In-Beam Exact-Division Transitions (x * d <= vl)
  - Pass 3:  True ILS Heavy-Ruin -> Temporary +1..+3 Rebuild -> Polish -> Strictly Shorter P_best
             & Strict Global-Best Monotonicity Guarantee
  - Edge Cases, 60-bit Semiprime Non-Stall, Practice Monotonicity, and CLI --engine v5
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from src.optimize_sub import main as optimize_sub_main
from src.optimize_sub import optimize_programs
from src.solvers.baseline import BaselineSolver
from src.solvers.cpp_factor_mitm import CppFactorMitmSolver
from src.verifier import (
    NUM_REGISTERS,
    Puzzle,
    load_puzzles,
    load_puzzles_dict,
    serialize_program,
    verify_program,
    verify_submission_csv,
)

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


def _write_sub_csv(path: Path, rows: list[tuple[str, list]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid, prog in rows:
            w.writerow([pid, serialize_program(prog)])


class TestPass1AlgebraicAndConeSuperoptimizer:
    def test_ssa_distributive_factoring_and_reassociation(self) -> None:
        """Verify SSA Distributive Factoring (a*c + b*c -> (a+b)*c) and Re-association (-1 op).

        Part 1 (Distributive):
          sv = (101, 103, 107).
          Compute T1 = 101*107 + 103*107 = 21,828 in 3 ops (two products + add).
          Distributive factoring rewrites to (101 + 103) * 107 = 2 ops (strict -1).

        Part 2 (SSA Re-association across non-descendant nodes):
          sv = (3, 7, 1009).
          Program computes:
            r3 = 1009 + 3 = 1012
            r4 = r3 + 7   = 1019  (T1)
            r5 = 3 + 7    = 10    (T2, computed AFTER T1!)
          Because 10 is not live when r4 runs, local peephole cannot shorten it (stays 3 ops
          under --no-algebraic). SSA Re-association rewrites r4 = 1009 + r5 and topologically
          schedules r5 before r4 -> strict 3 -> 2 ops (-1)!
        """
        # Part 1: Distributive a*c + b*c -> (a+b)*c
        p_dist = _make_puzzle(
            "v5_distributive_add",
            (101, 103, 107),
            (101 * 107 + 103 * 107,),
            value_limit=100000,
        )
        prog_dist = [
            ["*", 0, 2, 3],  # r3 = 101 * 107 = 10807 (fanout 1)
            ["*", 1, 2, 4],  # r4 = 103 * 107 = 11021 (fanout 1)
            ["+", 3, 4, 5],  # r5 = 21828 (T1)
        ]
        assert verify_program(p_dist, prog_dist).valid

        opt_dist = optimize_programs(
            [p_dist],
            [prog_dist],
            engine="v5",
            rounds=1,
            ils_kicks=0,
            time_per_puzzle=2.0,
            extra_args=("--no-superopt", "--no-pass1", "--no-pass2", "--no-ils"),
        )[0]
        res_dist = verify_program(p_dist, opt_dist)
        assert res_dist.valid, res_dist.error
        assert len(opt_dist) == 2, f"Expected distributive 3 -> 2 ops, got {len(opt_dist)}: {opt_dist}"

        # Part 2: SSA Re-association (x + c1) + c2 -> x + (c1 + c2) when c1 + c2 is in SSA DAG
        p_reassoc = _make_puzzle(
            "v5_ssa_reassoc_add",
            (3, 7, 1009),
            (1019, 10),
            value_limit=10000,
        )
        prog_reassoc = [
            ["+", 2, 0, 3],  # r3 = 1009 + 3 = 1012 (fanout 1)
            ["+", 3, 1, 4],  # r4 = 1012 + 7 = 1019 (T1)
            ["+", 0, 1, 5],  # r5 = 3 + 7 = 10 (T2, computed AFTER T1!)
        ]
        assert verify_program(p_reassoc, prog_reassoc).valid

        # Control: with --no-algebraic (and no search passes), stays 3 ops
        opt_ctrl = optimize_programs(
            [p_reassoc],
            [prog_reassoc],
            engine="v5",
            rounds=1,
            ils_kicks=0,
            time_per_puzzle=2.0,
            extra_args=("--no-algebraic", "--no-superopt", "--no-pass1", "--no-pass2", "--no-ils"),
        )[0]
        assert verify_program(p_reassoc, opt_ctrl).valid
        assert len(opt_ctrl) == 3

        # With SSA algebraic rewriter enabled: strictly drops 3 -> 2 ops!
        opt_reassoc = optimize_programs(
            [p_reassoc],
            [prog_reassoc],
            engine="v5",
            rounds=1,
            ils_kicks=0,
            time_per_puzzle=2.0,
            extra_args=("--no-superopt", "--no-pass1", "--no-pass2", "--no-ils"),
        )[0]
        res_ra = verify_program(p_reassoc, opt_reassoc)
        assert res_ra.valid, res_ra.error
        assert len(opt_reassoc) == 2, f"Expected SSA re-association 3 -> 2 ops, got {len(opt_reassoc)}: {opt_reassoc}"

    def test_3to2_and_4to3_cone_superoptimizer_on_shared_non_target(self) -> None:
        """Verify 4-to-3 Exclusive Cone Superoptimizer on a SHARED non-target node!

        sv = (2, 7, 13, 19).
        Shared non-target H = 44 = (19 + 19) + (13 - 7) is strictly 3 ops (R1 + R1; unreachable
        in <= 2 ops from sv).
        Input program computes H via a 4-op exclusive cone where every prefix is optimal:
          r4 = 2 / 2 = 1       (optimal 1 op)
          r5 = 19 - 1 = 18     (optimal 2 ops)
          r6 = 18 + 19 = 37    (optimal 3 ops)
          r7 = 37 + 7 = 44     (shared non-target, 4-op exclusive cone, fanout 2!)
          r8 = r7 * 13 = 572   (T1)
          r9 = r7 * 19 = 836   (T2)
        Classic peephole (2-to-1 / 3-to-2 / 4-to-2) CANNOT reduce 4 -> 3 ops, so with
        --no-superopt it stays 6 ops. With 4-to-3 cone superoptimizer enabled, H's 4-op
        exclusive cone is replaced in-place by 3 ops -> total strictly drops 6 -> 5 ops!
        """
        p = _make_puzzle(
            "v5_4to3_shared_cone",
            (2, 7, 13, 19),
            (44 * 13, 44 * 19),
            value_limit=10000,
        )
        prog = [
            ["/", 0, 0, 4],  # r4 = 1
            ["-", 3, 4, 5],  # r5 = 18
            ["+", 5, 3, 6],  # r6 = 37
            ["+", 6, 1, 7],  # r7 = 44 (shared non-target, 4-op exclusive cone)
            ["*", 7, 2, 8],  # r8 = 572 (T1)
            ["*", 7, 3, 9],  # r9 = 836 (T2)
        ]
        assert verify_program(p, prog).valid
        assert len(prog) == 6

        # Control: without cone superoptimizer (and without Pass 1A/2/ILS), stays 6 ops
        opt_ctrl = optimize_programs(
            [p],
            [prog],
            engine="v5",
            rounds=1,
            ils_kicks=0,
            time_per_puzzle=2.0,
            extra_args=("--no-algebraic", "--no-superopt", "--no-pass1", "--no-pass2", "--no-ils"),
        )[0]
        assert verify_program(p, opt_ctrl).valid
        assert len(opt_ctrl) == 6

        # With 4-to-3 cone superoptimizer ONLY (no algebraic, no pass1/2/ils): drops 6 -> 5!
        opt_sup = optimize_programs(
            [p],
            [prog],
            engine="v5",
            rounds=1,
            ils_kicks=0,
            time_per_puzzle=2.0,
            extra_args=("--no-algebraic", "--no-pass1", "--no-pass2", "--no-ils"),
        )[0]
        res = verify_program(p, opt_sup)
        assert res.valid, res.error
        assert len(opt_sup) == 5, f"Expected 4-to-3 cone superopt 6 -> 5 ops, got {len(opt_sup)}: {opt_sup}"


class TestPass2ModBucketsAndInBeamDivision:
    def test_unrestricted_v1_mod_m_jump_with_v1_gt_m(self) -> None:
        """Unrestricted v1 % M jump where v1 > M (missed by standard rem = x % M < M lookups).

        sv = (2, 5, 97, 101, 997, 1009, 1013).
          M  = 101 + 2 = 103 (in R1, 16 <= M <= 250,000)
          v1 = 997 * 1009 = 1,005,973 (in R1, v1 >> M!)
          q  = 97 * 1013 = 98,261 (in R1)
          T  = q * M + v1 = 11,126,856
        Notice T % M = 74 is NOT in V or R1. Only unrestricted v1 % M residue buckets match
        v1 = 1,005,973 (1,005,973 % 103 == 74) and jump directly to q = (T - v1) / M = 98,261
        -> exact 5-op solution!
        """
        m = 101 + 2          # 103 (in R1)
        v1 = 997 * 1009      # 1,005,973 (in R1, v1 >> M)
        q = 97 * 1013        # 98,261 (in R1)
        t = q * m + v1       # 11,126,856
        assert v1 > m
        assert (t % m) == (v1 % m)
        assert (t % m) not in (2, 5, 97, 101, 997, 1009, 1013)

        p = _make_puzzle(
            "v5_unrestricted_mod_m",
            (2, 5, 97, 101, 997, 1009, 1013),
            (t,),
            value_limit=t * 2,
        )
        prog = BaselineSolver().solve(p)
        assert verify_program(p, prog).valid
        assert len(prog) >= 15

        opt = optimize_programs(
            [p],
            [prog],
            engine="v5",
            rounds=1,
            ils_kicks=0,
            time_per_puzzle=4.0,
            extra_args=("--no-pass1", "--no-ils", "--no-inbeam-div"),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) <= 5, f"Expected unrestricted v1 % M jump to find <=5 ops, got {len(opt)}: {opt}"

    def test_in_beam_exact_division_transition(self) -> None:
        """In-beam x * d <= vl exact-division transition at depth g = 2 (when root T * d > vl!).

        sv = (5, 7, 11, 13, 197, 199).
          N = (197 * 199) * 197 + 11 = 7,722,991 + 11 = 7,723,002 = 7 * 1,103,286!
          Wait: check exact divisibility by 7: 7,722,991 % 7 = 3, 11 % 7 = 4 -> 3 + 4 = 7 | N!
          x = N // 7 = 1,103,286
          T = x * 13 + 5 = 14,342,723
          Set value_limit = 15,000,000:
            - T * 7 = 100,399,061 > value_limit (so root T * 7 is FORBIDDEN!)
            - From T, g = 2 step (x = (T - 5) / 13) reaches x = 1,103,286.
            - At g = 2, in-beam x * 7 = 7,723,002 <= value_limit hits R3 directly!
            -> Exact 6-op solution using OP_DIV by 7!
        """
        base = (197 * 199) * 197  # 7,722,991 (R2)
        n_val = base + 11         # 7,723,002 (R3)
        assert n_val % 7 == 0
        x_val = n_val // 7        # 1,103,286
        t_val = x_val * 13 + 5    # 14,342,723
        vl = 15_000_000
        assert t_val < vl
        assert n_val < vl
        assert t_val * 7 > vl     # Root-level T * 7 is impossible!

        p = _make_puzzle(
            "v5_inbeam_div_g2",
            (5, 7, 11, 13, 197, 199),
            (t_val,),
            value_limit=vl,
        )
        prog = BaselineSolver().solve(p)
        assert verify_program(p, prog).valid
        assert len(prog) >= 15

        opt = optimize_programs(
            [p],
            [prog],
            engine="v5",
            rounds=1,
            ils_kicks=0,
            time_per_puzzle=4.0,
            extra_args=("--no-pass1", "--no-ils", "--no-mod-buckets"),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) <= 6, f"Expected in-beam x*7<=vl at g=2 to find <=6 ops, got {len(opt)}: {opt}"
        assert any(ins[0] == "/" for ins in opt), f"Expected '/' op from in-beam division, got {opt}"


class TestPass3TrueILSAndMonotonicity:
    def test_ils_heavy_ruin_rebuild_polish_strict_improvement(self) -> None:
        """Explicit ILS Heavy-Ruin -> Rebuild (within +4 slack) -> Polish -> Strictly Shorter P_best!

        Construct a 6-target puzzle where the first 3 targets (T1, T2, T3) are built via an
        expensive 11-op tangled prefix chain (locking each other via shared intermediates),
        while the last 3 targets (T4, T5, T6) establish a clean anchor H = 100,000 in 3 ops
        that makes T1, T2, T3 trivial (1 op each!) once ILS ruins the early prefix and rebuilds
        it at the end of P_base (or polishes P_work)!
        """
        p = _make_puzzle(
            "v5_ils_heavy_ruin",
            (3, 5, 10),
            (100003, 100006, 100011, 100000, 100010, 200000),
            value_limit=500000,
        )
        prog = [
            # Tangled 10-op prefix building T1=100003, T2=100006, T3=100011 without ever hitting 100000:
            ["*", 1, 1, 3],   # r3 = 25
            ["*", 3, 3, 3],   # r3 = 625
            ["*", 3, 1, 3],   # r3 = 3125
            ["*", 3, 2, 4],   # r4 = 31250
            ["*", 4, 0, 4],   # r4 = 93750
            ["+", 4, 3, 4],   # r4 = 96875
            ["+", 3, 0, 5],   # r5 = 3128
            ["+", 4, 5, 6],   # r6 = 100003 (T1, locked by T2)
            ["+", 6, 0, 7],   # r7 = 100006 (T2, locked by T3)
            ["+", 7, 1, 8],   # r8 = 100011 (T3)
            # Clean independent 5-op suffix building T4=100000, T5=100010, T6=200000:
            ["*", 2, 2, 9],   # r9 = 100
            ["*", 9, 9, 9],   # r9 = 10000
            ["*", 9, 2, 9],   # r9 = 100000 (T4)
            ["+", 9, 2, 10],  # r10 = 100010 (T5)
            ["+", 9, 9, 11],  # r11 = 200000 (T6)
        ]
        assert verify_program(p, prog).valid
        assert len(prog) == 15

        # Run ONLY ILS Pass 3 (--skip-initial-polish) so ILS heavy ruin + rebuild + polish does the work!
        opt = optimize_programs(
            [p],
            [prog],
            engine="v5",
            rounds=2,
            ils_kicks=4,
            time_per_puzzle=4.0,
            extra_args=("--skip-initial-polish",),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) <= 8, f"Expected ILS heavy ruin + polish 15 -> <=8 ops, got {len(opt)}: {opt}"

    def test_ils_temporary_longer_rebuild_unlocks_polish_win(self) -> None:
        """ILS destroys downstream readers {T2, T3} (saved=2), rebuilds them at L_base with
        +1..+2 temporary extra ops (since T1 was overwritten by T4=10000), unlocking T1's
        bloated 8-op chain so fast local polish collapses total length 11 -> <=5!
        """
        p = _make_puzzle(
            "v5_ils_temp_plus_unlock",
            (3, 7, 100),
            (10003, 10006, 10010, 10000),
            value_limit=500000,
        )
        prog = [
            ["*", 1, 1, 3],   # r3 = 49
            ["*", 3, 1, 4],   # r4 = 343
            ["*", 4, 1, 5],   # r5 = 2401
            ["*", 5, 0, 6],   # r6 = 7203
            ["+", 6, 5, 6],   # r6 = 9604
            ["+", 6, 4, 6],   # r6 = 9947
            ["+", 6, 3, 6],   # r6 = 9996
            ["+", 6, 1, 6],   # r6 = 10003 (T1, locked excl==0 by T2 & T3!)
            ["+", 6, 0, 7],   # r7 = 10006 (T2)
            ["+", 6, 1, 8],   # r8 = 10010 (T3)
            ["*", 2, 2, 6],   # r6 = 10000 (T4, overwrites r6 so T1 is NOT live at L_base!)
        ]
        assert verify_program(p, prog).valid
        assert len(prog) == 11

        opt = optimize_programs(
            [p],
            [prog],
            engine="v5",
            rounds=2,
            ils_kicks=6,
            time_per_puzzle=4.0,
            extra_args=("--skip-initial-polish",),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) <= 5, f"Expected ILS temp-longer + polish 11 -> <=5 ops, got {len(opt)}: {opt}"

    def test_global_best_monotonicity_under_ils_temp_slack(self) -> None:
        """Verify output is ALWAYS valid and <= input_len even when ILS explores +1..+4 P_work states."""
        puzzles = [
            _make_puzzle("v5_opt_2op", (3, 5), (8, 64), value_limit=100),
            _make_puzzle("v5_tight_shared", (2, 3, 5), (15, 17, 18, 30, 35, 45), value_limit=200),
        ]
        progs = [
            [["+", 0, 1, 2], ["*", 2, 2, 3]],
            [
                ["*", 1, 2, 3],  # 15
                ["+", 3, 0, 4],  # 17
                ["+", 3, 1, 5],  # 18
                ["+", 3, 3, 6],  # 30
                ["+", 6, 2, 7],  # 35
                ["+", 6, 3, 8],  # 45
            ],
        ]
        for p, prog in zip(puzzles, progs):
            assert verify_program(p, prog).valid

        opt = optimize_programs(
            puzzles, progs, engine="v5", rounds=2, ils_kicks=6, time_per_puzzle=3.0
        )
        for p, old_p, new_p in zip(puzzles, progs, opt):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"{p.id} grew: {len(old_p)} -> {len(new_p)}"


class TestEdgeCasesPracticeAndCli:
    def test_edge_cases_and_60bit_semiprime_non_stall(self) -> None:
        """Test value_limit==max(targets), missing 1, 1-target, already-covered, small regs, 60-bit semiprime."""
        p1 = 900_000_041
        p2 = 950_000_023
        semi60 = p1 * p2  # 855,000,059,650,000,943 (~60 bits)

        puzzles = [
            _make_puzzle("v5_vl_eq_max", (5, 11), (12345, 98765, 999983), value_limit=999983),
            _make_puzzle("v5_missing_one_single", (7,), (1,), value_limit=7),
            _make_puzzle("v5_missing_one_multi", (13, 29), (1, 100, 10007), value_limit=10007),
            _make_puzzle("v5_single_target", (3, 11), (123456789,), value_limit=123456789),
            _make_puzzle("v5_already_covered", (4, 15, 27), (4, 27), value_limit=27),
            _make_puzzle("v5_small_regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
            _make_puzzle("v5_60bit_semiprime", (3, 7, 11, 19), (semi60,), value_limit=semi60),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]
        in_progs[4] = [["+", 0, 1, 3]]
        for p, prog in zip(puzzles, in_progs):
            assert verify_program(p, prog).valid

        t0 = time.perf_counter()
        opt_progs = optimize_programs(
            puzzles, in_progs, engine="v5", rounds=2, ils_kicks=3, time_per_puzzle=2.0
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 15.0, f"LNS v5 stalled on edge cases / 60-bit semiprime ({elapsed:.2f}s)"

        for p, old_p, new_p in zip(puzzles, in_progs, opt_progs):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"{p.id} grew: {len(old_p)} -> {len(new_p)}"
        assert opt_progs[4] == []

    def test_v5_monotonicity_on_practice_puzzles(self) -> None:
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        pids = ("practice_0001", "practice_0004", "practice_0005")
        puzzles = [practice[pid] for pid in pids]

        fm_progs = CppFactorMitmSolver().solve_batch(puzzles)
        opt_v5 = optimize_programs(
            puzzles, fm_progs, engine="v5", rounds=2, ils_kicks=3, time_per_puzzle=4.0
        )
        for p, old_p, new_p in zip(puzzles, fm_progs, opt_v5):
            res = verify_program(p, new_p)
            assert res.valid, f"v5 on {p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"Monotonicity violated on {p.id}: {len(old_p)} -> {len(new_p)}"

    def test_cli_engine_v5_and_history_logging(self, tmp_path: Path) -> None:
        practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")[:4]
        puzzles_csv = tmp_path / "mini_puzzles.csv"
        with puzzles_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "starting_values", "targets", "value_limit", "registers", "family"])
            for p in practice:
                w.writerow([
                    p.id,
                    json.dumps(list(p.starting_values)),
                    json.dumps(list(p.targets)),
                    p.value_limit,
                    p.registers,
                    p.family or "",
                ])

        base = BaselineSolver()
        base_rows = [(p.id, base.solve(p)) for p in practice]
        input_csv = tmp_path / "input_sub.csv"
        best_csv = tmp_path / "best_merged.csv"
        _write_sub_csv(input_csv, base_rows)
        _write_sub_csv(best_csv, base_rows)

        runs_dir = tmp_path / "runs"
        out_csv = tmp_path / "out_sub.csv"

        rc = optimize_sub_main([
            "--input", str(input_csv),
            "--puzzles", str(puzzles_csv),
            "--engine", "v5",
            "--rounds", "2",
            "--ils-kicks", "3",
            "--time-per-puzzle", "3.0",
            "--top-k", "2",
            "--out", str(out_csv),
            "--runs-dir", str(runs_dir),
            "--best", str(best_csv),
            "--merge",
        ])
        assert rc == 0

        rep_out = verify_submission_csv(puzzles_csv, out_csv)
        rep_best = verify_submission_csv(puzzles_csv, best_csv)
        rep_in = verify_submission_csv(puzzles_csv, input_csv)
        assert rep_out.valid
        assert rep_best.valid
        assert rep_out.total_instructions < rep_in.total_instructions
        assert rep_best.total_instructions == rep_out.total_instructions

        history_path = runs_dir / "history.jsonl"
        assert history_path.exists()
        lines = [json.loads(ln) for ln in history_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 1
        assert lines[0]["solver"] == "lns_v5_ils"
        assert lines[0]["params"]["engine"] == "v5"
        assert lines[0]["params"]["beam_w"] == 1400
        assert lines[0]["params"]["ils_kicks"] == 3
        assert lines[0]["num_selected"] == 2
        assert lines[0]["total_saved"] > 0
        assert "per_family" in lines[0]
        assert "merge" in lines[0]
        assert lines[0]["merge"]["improved_count"] >= 1
