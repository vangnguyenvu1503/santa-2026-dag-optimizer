"""Unit and integration tests for LNS v4 Deep:
  - Pass 1A: Locked-Target (excl==0) & Shared-Node Cone Unfreezing
  - Pass 1B: Reroute-to-Unlock (1..2 downstream readers)
  - Pass 2: Multi-Root Wide Bidirectional Beam (T*d<=vl up to d<=2048, unpruned |T-P|,
            composite diversity) + 5-op R2*R2 Pollard's Rho Factor Terminal + 8-op M in R1
  - Pass 3: Prefix/Early-Heavy Ruin & Large-Cluster Ruin-and-Recreate
  - Strict Monotonicity, Rollback, Edge Cases, 60-bit Semiprime Non-Stall, and CLI --engine v4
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


class TestPass1LockedTargetUnfreezingAndReroute:
    def test_locked_target_excl0_cone_unfreezing(self) -> None:
        """Target T1 has excl == 0 because downstream target T2 reads T1 directly.

        - T1 = 100003 is built early via a bloated 8-op chain (and T2 = T1 + 3 reads T1).
        - T3 = 100000 is built later in 3 ops (10*10=100, 100*100=10000, 10000*10=100000).
        - Because T2 depends on T1, excl(T1) == 0 and excl(T2) == 1.
        - LNS v4 Pass 1A scans target nodes (INCLUDING T1 with excl == 0!), destroys
          C(T1) = {T1, T2} (saved = 9), and rebuilds {T1, T2} at the end of P_base (which
          contains T3 = 100000) in just 2 ops: T1 = T3 + 3, T2 = T1 + 3 -> total 5 ops!
        """
        p = _make_puzzle("v4_locked_t1_cone", (3, 5, 10), (100003, 100006, 100000), value_limit=500000)
        # Bloated 8-op chain for T1 = 100003 using only r3, r4 (not sharing intermediates with T3's r5..r7):
        # r3 = 5 + 3 = 8
        # r3 = 8 * 8 = 64
        # r3 = 64 * 64 = 4096
        # r4 = 4096 * 10 = 40960
        # r4 = 40960 + 40960 = 81920
        # r3 = 4096 * 5 = 20480
        # r4 = 81920 + 20480 = 102400 -> too far from 100003; let's build T1 = 100003 via BaselineSolver shifted to r3..r6!
        # Wait: make a clean deterministic 8-op chain for T1 = 100003:
        # 5*5=25, 25*25=625, 625*5=3125, 3125*10=31250, 31250*3=93750, 93750+3125=96875, 96875+3125=100000, 100000+3=100003!
        # Avoid producing 100000 inside T1's chain so T3 is distinct:
        # 5*5=25, 25*25=625, 625*5=3125, 3125*10=31250, 31250*3=93750, 93750+3125=96875,
        # 96875+3125 -> use 3125+3=3128, 96875+3128=100003! (8 ops, never hits 100000!)
        prog = [
            ["*", 1, 1, 3],  # r3 = 25
            ["*", 3, 3, 3],  # r3 = 625
            ["*", 3, 1, 3],  # r3 = 3125
            ["*", 3, 2, 4],  # r4 = 31250
            ["*", 4, 0, 4],  # r4 = 93750
            ["+", 4, 3, 4],  # r4 = 96875
            ["+", 3, 0, 5],  # r5 = 3128
            ["+", 4, 5, 6],  # r6 = 100003 (T1, excl == 0 because T2 reads r6!)
            ["+", 6, 0, 7],  # r7 = 100006 (T2, excl == 1)
            # Independent clean 3-op chain for T3 = 100000:
            ["*", 2, 2, 8],  # r8 = 100
            ["*", 8, 8, 8],  # r8 = 10000
            ["*", 8, 2, 8],  # r8 = 100000 (T3)
        ]
        assert verify_program(p, prog).valid
        assert len(prog) == 12

        # Run ONLY Pass 1A (--no-pass1b --no-pass2 --no-pass3)
        opt = optimize_programs(
            [p],
            [prog],
            engine="v4",
            rounds=2,
            time_per_puzzle=4.0,
            extra_args=("--no-pass1b", "--no-pass2", "--no-pass3"),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) <= 5, f"Expected Pass 1A locked-target cone unfreezing 12 -> <=5, got {len(opt)}"

    def test_reroute_to_unlock_with_temporary_reader_overhead(self) -> None:
        """Heavy locked target T1 (excl==0) has 1 downstream reader T2 = T1 + 3.

        - T1 = 10007 is computed via a bloated 8-op chain; T2 = T1 + 3 = 10010 reads T1 (1 op).
        - T3 = 10000 is computed later via 100*100 (1 op).
        - Rebuilding D={T2=10010} WITHOUT T1's chain on P_base={T3=10000} needs 2 ops
          (3+7=10, 10000+10=10010) -- a +1 temporary op on D!
        - Once T1 is unlocked, T1 = 10000 + 7 takes 1 op -> total shrinks 10 -> <= 4 ops!
        """
        p = _make_puzzle(
            "v4_reroute_unlock",
            (3, 7, 100),
            (10007, 10010, 10000),
            value_limit=500000,
        )
        # Bloated 8-op chain for T1 = 10007 (never hitting 10000 or 10010):
        # 7*7=49, 49*7=343, 343*7=2401, 2401*3=7203, 7203+2401=9604, 9604+343=9947, 9947+49=9996, 9996+11?
        # Even simpler: 3+7=10? Avoid 10 so D takes +1 op (2 ops):
        # 7*7=49, 49*7=343, 343*7=2401, 2401*3=7203, 7203+2401=9604, 9604+343=9947, 9947+49=9996,
        # Wait 10007 - 9996 = 11. Make 9996+7=10003, wait use 10003 + 4?
        # Let's use T1 = 9996 + 7 = 10003, T2 = T1 + 3 = 10006, sv=(3, 7, 100), T3 = 10000!
        # Wait: 10003 = 10000 + 3 (1 op!), 10006 = 10000 + (3+3) (2 ops without T1!).
        # Let's verify:
        #   r3 = 7*7 = 49
        #   r4 = 49*7 = 343
        #   r5 = 343*7 = 2401
        #   r6 = 2401*3 = 7203
        #   r6 = 7203+2401 = 9604
        #   r6 = 9604+343 = 9947
        #   r6 = 9947+49 = 9996
        #   r6 = 9996+7 = 10003 (T1, 8 ops, excl == 0!)
        #   r7 = 10003+3 = 10006 (T2, 1 op reading T1, excl == 1!)
        #   r8 = 100*100 = 10000 (T3, 1 op!)
        p = _make_puzzle(
            "v4_reroute_unlock",
            (3, 7, 100),
            (10003, 10006, 10000),
            value_limit=500000,
        )
        prog = [
            ["*", 1, 1, 3],  # r3 = 49
            ["*", 3, 1, 4],  # r4 = 343
            ["*", 4, 1, 5],  # r5 = 2401
            ["*", 5, 0, 6],  # r6 = 7203
            ["+", 6, 5, 6],  # r6 = 9604
            ["+", 6, 4, 6],  # r6 = 9947
            ["+", 6, 3, 6],  # r6 = 9996
            ["+", 6, 1, 6],  # r6 = 10003 (T1, locked excl==0, unlocked_excl==8!)
            ["+", 6, 0, 7],  # r7 = 10006 (T2, sole downstream reader)
            ["*", 2, 2, 8],  # r8 = 10000 (T3)
        ]
        assert verify_program(p, prog).valid
        assert len(prog) == 10

        # Run ONLY Pass 1B Reroute-to-Unlock (--no-pass1a --no-pass2 --no-pass3)
        opt = optimize_programs(
            [p],
            [prog],
            engine="v4",
            rounds=2,
            time_per_puzzle=4.0,
            extra_args=("--no-pass1a", "--no-pass2", "--no-pass3"),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) <= 4, f"Expected Pass 1B Reroute-to-Unlock 10 -> <=4, got {len(opt)}"


class TestPass2R2MulR2AndMultiRootDivisionBeam:
    def test_r2_mul_r2_5op_pollard_rho_factor_terminal(self) -> None:
        """Semiprime T = A * B where A, B are primes strictly in R2 -> 5 ops using s0, s1 only!

        With sv = (2, 101, 103, 107, 109, 113, 127, 131):
          A = 127 * 131 - 2 = 16635? No, pick primes:
          A = 109 * 131 + 2 = 14281 (prime! 14281 = 109*131 + 2 -> strictly R2)
          B = 113 * 127 + 2 = 14353 -> wait 14353 = 19*755? Let's check exact primes:
          101*103 + 2 = 10405 (div 5)
          101*107 + 2 = 10809 (div 3)
          101*109 + 2 = 11011 (div 7)
          103*107 + 2 = 11023 -> 73*151
          107*113 + 2 = 12093 (div 3)
          109*113 + 2 = 12319 -> 97*127
          103*127 + 2 = 13083 (div 3)
          107*127 + 2 = 13591 (prime! Let's verify via trial div in test)
          109*131 + 2 = 14281 (prime!)
          T = 13591 * 14281 = 194,093,071 (semiprime, 28 bits, > max(R2), unreachable in <= 4 ops!)
        """
        a = 107 * 127 + 2  # 13591
        b = 109 * 131 + 2  # 14281
        for x in (a, b):
            for d in range(2, int(x**0.5) + 1):
                assert x % d != 0, f"{x} not prime (div by {d})"
        t = a * b  # 194,093,071

        p = _make_puzzle(
            "v4_r2_mul_r2_5op",
            (2, 101, 103, 107, 109, 113, 127, 131),
            (t,),
            value_limit=t * 2,
        )
        prog = BaselineSolver().solve(p)
        assert verify_program(p, prog).valid
        assert len(prog) >= 20

        opt = optimize_programs(
            [p],
            [prog],
            engine="v4",
            rounds=2,
            time_per_puzzle=5.0,
            extra_args=("--no-pass1", "--no-pass3"),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) == 5, f"Expected R2*R2 factor terminal to find exact 5-op solution, got {len(opt)}"

    def test_multi_root_exact_division_trick_large_d(self) -> None:
        """Multi-Root T * d <= vl seeding with d = 211 (> 64, missed by v2's d <= 64 cutoff!).

        With sv = (161, 197, 199, 211):
          (197 * 199)^2 = 39203^2 = 1,536,875,209
          1,536,875,209 % 211 = 161 -> N = (197 * 199)^2 - 161 = 1,536,875,048 = 7,283,768 * 211
          T = 7,283,768 -> built in 4 ops:
            r4 = 197*199, r4 = r4*r4, r4 = r4 - 161, r4 = r4 / 211!
        """
        n_sq = (197 * 199) ** 2
        rem = n_sq % 211
        assert rem == 161
        t = (n_sq - rem) // 211
        assert t * 211 == n_sq - rem

        p = _make_puzzle(
            "v4_multi_root_div211",
            (161, 197, 199, 211),
            (t,),
            value_limit=n_sq + 1000,
        )
        prog = BaselineSolver().solve(p)
        assert verify_program(p, prog).valid
        assert len(prog) >= 18

        opt = optimize_programs(
            [p],
            [prog],
            engine="v4",
            rounds=2,
            time_per_puzzle=4.0,
            extra_args=("--no-pass1", "--no-pass3"),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) <= 4, f"Expected multi-root T*211<=vl beam to find <=4 ops, got {len(opt)}"
        assert any(ins[0] == "/" for ins in opt), f"Expected '/' op in solution, got {opt}"

    def test_m_in_r1_plus_r2_mul_r2_8op_jump(self) -> None:
        """Unified M in R1 jump combined with q in R2*R2 -> 8-op solution for a >3e12 target."""
        a = 107 * 127 + 2  # 13591 (prime in R2)
        b = 109 * 131 + 2  # 14281 (prime in R2)
        q = a * b          # 194,093,071 (5 ops via R2*R2, <= 10^13)
        m = 127 * 131      # 16,637 (in R1)
        r = 101            # in V
        t = q * m + r      # 3,229,126,422,328 (42-bit)

        p = _make_puzzle(
            "v4_r1m_r2r2_8op",
            (2, 101, 103, 107, 109, 113, 127, 131),
            (t,),
            value_limit=t * 2,
        )
        prog = BaselineSolver().solve(p)
        assert verify_program(p, prog).valid
        assert len(prog) >= 25

        opt = optimize_programs(
            [p],
            [prog],
            engine="v4",
            rounds=2,
            time_per_puzzle=5.0,
            extra_args=("--no-pass1", "--no-pass3"),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) <= 8, f"Expected M-in-R1 + R2*R2 to find <=8 ops, got {len(opt)}"


class TestMonotonicityEdgeCasesAndCli:
    def test_lateral_move_rollback_monotonicity(self) -> None:
        """Verify output is ALWAYS <= input_len and valid, even on already-optimal programs."""
        puzzles = [
            # Already optimal 2-op program (impossible to shorten; lateral moves must not grow it)
            _make_puzzle("v4_opt_2op", (3, 5), (8, 64), value_limit=100),
            # Tight shared program where lateral moves may explore equal-length states
            _make_puzzle("v4_tight_shared", (2, 3, 5), (15, 17, 18, 30), value_limit=100),
        ]
        progs = [
            [["+", 0, 1, 2], ["*", 2, 2, 3]],
            [
                ["*", 1, 2, 3],  # 15
                ["+", 3, 0, 4],  # 17
                ["+", 3, 1, 5],  # 18
                ["+", 3, 3, 6],  # 30
            ],
        ]
        for p, prog in zip(puzzles, progs):
            assert verify_program(p, prog).valid

        opt = optimize_programs(puzzles, progs, engine="v4", rounds=4, time_per_puzzle=3.0)
        for p, old_p, new_p in zip(puzzles, progs, opt):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"{p.id} grew: {len(old_p)} -> {len(new_p)}"

    def test_edge_cases_and_60bit_semiprime_non_stall(self) -> None:
        """Test value_limit==max(targets), missing 1, 1-target, small regs, and 60-bit semiprime non-stall."""
        # Two 30-bit primes -> 60-bit semiprime (~8.6e17)
        p1 = 900_000_041
        p2 = 950_000_023
        semi60 = p1 * p2  # 855,000,059,650,000,943 (< 10^18, ~60 bits)

        puzzles = [
            _make_puzzle("v4_vl_eq_max", (5, 11), (12345, 98765, 999983), value_limit=999983),
            _make_puzzle("v4_missing_one_single", (7,), (1,), value_limit=7),
            _make_puzzle("v4_missing_one_multi", (13, 29), (1, 100, 10007), value_limit=10007),
            _make_puzzle("v4_single_target", (3, 11), (123456789,), value_limit=123456789),
            _make_puzzle("v4_already_covered", (4, 15, 27), (4, 27), value_limit=27),
            _make_puzzle("v4_small_regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
            _make_puzzle("v4_60bit_semiprime", (3, 7, 11, 19), (semi60,), value_limit=semi60),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]
        in_progs[4] = [["+", 0, 1, 3]]  # redundant op for already-covered puzzle
        for p, prog in zip(puzzles, in_progs):
            assert verify_program(p, prog).valid

        t0 = time.perf_counter()
        opt_progs = optimize_programs(puzzles, in_progs, engine="v4", rounds=3, time_per_puzzle=2.0)
        elapsed = time.perf_counter() - t0
        # 7 puzzles with 2.0s/puzzle parallel must finish quickly and NEVER stall on 60-bit semiprime!
        assert elapsed < 15.0, f"LNS v4 stalled on edge cases / 60-bit semiprime ({elapsed:.2f}s)"

        for p, old_p, new_p in zip(puzzles, in_progs, opt_progs):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"{p.id} grew: {len(old_p)} -> {len(new_p)}"
        assert opt_progs[4] == []

    def test_v4_monotonicity_on_practice_puzzles(self) -> None:
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        pids = ("practice_0001", "practice_0004", "practice_0005")
        puzzles = [practice[pid] for pid in pids]

        fm_progs = CppFactorMitmSolver().solve_batch(puzzles)
        opt_v4 = optimize_programs(puzzles, fm_progs, engine="v4", rounds=3, time_per_puzzle=4.0)
        for p, old_p, new_p in zip(puzzles, fm_progs, opt_v4):
            res = verify_program(p, new_p)
            assert res.valid, f"v4 on {p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"Monotonicity violated on {p.id}: {len(old_p)} -> {len(new_p)}"

    def test_cli_engine_v4_and_history_logging(self, tmp_path: Path) -> None:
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
            "--engine", "v4",
            "--rounds", "2",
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
        assert lines[0]["solver"] == "lns_v4_deep"
        assert lines[0]["params"]["engine"] == "v4"
        assert lines[0]["params"]["beam_w"] == 1400
        assert lines[0]["params"]["cluster_limit"] == 28
        assert lines[0]["num_selected"] == 2
        assert lines[0]["total_saved"] > 0
        assert "per_family" in lines[0]
        assert "merge" in lines[0]
        assert lines[0]["merge"]["improved_count"] >= 1
