"""Unit and integration tests for LNS v6 Super:
  - Upgrade 1: 3-Operand Linear & Rational Pool Relations (T = 3*P1 + 5*P2 +- delta and (a*P1 + b*P2) / d)
  - Upgrade 2: Scale-Filtered Q2 = R1 op R1 Balanced-Tree MITM (5-op Q2 op R1, 6-op Q2 op R2, 7-op Q2 op Q2)
  - Upgrade 3: Bottom-Up Shared-Prefix Backward Collision Cluster Repair
  - Upgrade 4: Seed Reproducibility, Adaptive ILS, Strict Monotonicity, Edge Cases & CLI --engine v6 --seed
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


class TestUpgrade1ThreeOperandLinearAndRational:
    def test_linear_3p1_plus_5p2_minus_delta(self) -> None:
        """Explicit 3-Operand Linear Pool Relation: T = 3*P1 + 5*P2 - delta (4 ops).

        sv = (3, 5, 17, 1_000_000_007, 1_000_000_033).
          T = 3 * 1_000_000_007 + 5 * 1_000_000_033 - 17 = 8_000_000_169.
        With Upgrade 1 enabled (and Q2/ILS disabled), LNS v6 finds exact 4-op solution:
          s0 = 3 * P1; s1 = 5 * P2; s0 = s0 + s1; s0 = s0 - 17.
        """
        p1 = 1_000_000_007
        p2 = 1_000_000_033
        delta = 17
        t_val = 3 * p1 + 5 * p2 - delta
        assert t_val == 8_000_000_169

        p = _make_puzzle(
            "v6_linear3_add_delta",
            (3, 5, delta, p1, p2),
            (t_val,),
            value_limit=t_val * 2,
        )
        prog = BaselineSolver().solve(p)
        assert verify_program(p, prog).valid
        assert len(prog) >= 12

        opt = optimize_programs(
            [p],
            [prog],
            engine="v6",
            rounds=1,
            ils_kicks=0,
            time_per_puzzle=4.0,
            seed=42,
            extra_args=("--no-pass1", "--no-ils", "--no-q2"),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) <= 4, f"Expected 3-operand linear relation <=4 ops, got {len(opt)}: {opt}"

    def test_rational_3p1_plus_5p2_div_d(self) -> None:
        """Explicit 3-Operand Rational Pool Relation: T = (3*P1 + 5*P2) / 7 (4 ops).

        sv = (3, 5, 7, 1_000_000_009, 1_000_000_027).
          3 * 1_000_000_009 + 5 * 1_000_000_027 = 8_000_000_162 = 7 * 1_142_857_166.
        Upgrade 1 scans L[i] + L[j] == T * d (d = 7) and emits exact 4-op solution with '/'.
        """
        p1 = 1_000_000_009
        p2 = 1_000_000_027
        num = 3 * p1 + 5 * p2
        assert num % 7 == 0
        t_val = num // 7
        assert t_val == 1_142_857_166

        p = _make_puzzle(
            "v6_rational3_div7",
            (3, 5, 7, p1, p2),
            (t_val,),
            value_limit=num + 1000,
        )
        prog = BaselineSolver().solve(p)
        assert verify_program(p, prog).valid
        assert len(prog) >= 12

        opt = optimize_programs(
            [p],
            [prog],
            engine="v6",
            rounds=1,
            ils_kicks=0,
            time_per_puzzle=4.0,
            seed=42,
            extra_args=("--no-pass1", "--no-ils", "--no-q2"),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) <= 4, f"Expected (3*P1+5*P2)/7 in <=4 ops, got {len(opt)}: {opt}"
        assert any(ins[0] == "/" for ins in opt), f"Expected '/' op in rational relation: {opt}"


class TestUpgrade2ScaleFilteredQ2BalancedTreeMITM:
    def test_q2_5op_6op_7op_exact_3scratch_verification(self) -> None:
        """Explicit Scale-Filtered Q2 = R1 op R1 MITM verification for 5-op, 6-op, and 7-op forms.

        sv = (197, 199, 211, 223, 227, 229, 233, 239):
          r1_a = 197 * 199 = 39,203
          r1_b = 211 * 223 = 47,053
          q2_1 = r1_a * r1_b = 1,844,618,759  (3 ops, in Q2)
          r1_c = 227 * 229 = 51,983           (1 op, in R1)
          r2_c = (227 * 229) * 233 = 12,112,039 (2 ops, in R2)
          r1_d = 233 * 239 = 55,687           (1 op, in R1)
          q2_2 = r1_c * r1_d = 2,894,777,321  (3 ops, in Q2)

        Targets (all >= 2^28):
          - 5-op (Q2 + R1): T5 = q2_1 + r1_c = 1,844,670,742
          - 6-op (Q2 + R2): T6 = q2_1 + r2_c = 1,856,730,798
          - 7-op (Q2 + Q2): T7 = q2_1 + q2_2 = 4,739,396,080 (requires 3 scratch regs s0,s1,s2!)
        """
        sv = (197, 199, 211, 223, 227, 229, 233, 239)
        r1_a = 197 * 199
        r1_b = 211 * 223
        q2_1 = r1_a * r1_b
        r1_c = 227 * 229
        r2_c = r1_c * 233
        r1_d = 233 * 239
        q2_2 = r1_c * r1_d

        t5 = q2_1 + r1_c
        t6 = q2_1 + r2_c
        t7 = q2_1 + q2_2
        assert t5 >= (1 << 28)
        assert t6 >= (1 << 28)
        assert t7 >= (1 << 28)

        cases = [
            ("v6_q2_5op_r1", t5, 5),
            ("v6_q2_6op_r2", t6, 6),
            ("v6_q2_7op_q2", t7, 7),
        ]
        base = BaselineSolver()
        for pid, t_val, max_ops in cases:
            p = _make_puzzle(pid, sv, (t_val,), value_limit=t_val * 2)
            prog = base.solve(p)
            assert verify_program(p, prog).valid
            assert len(prog) >= 15

            opt = optimize_programs(
                [p],
                [prog],
                engine="v6",
                rounds=1,
                ils_kicks=0,
                time_per_puzzle=5.0,
                seed=42,
                extra_args=("--no-pass1", "--no-ils", "--no-linear3"),
            )[0]
            res = verify_program(p, opt)
            assert res.valid, f"{pid} invalid: {res.error}"
            assert len(opt) <= max_ops, (
                f"{pid}: expected Q2 balanced-tree MITM <= {max_ops} ops, got {len(opt)}: {opt}"
            )


class TestUpgrade3BottomUpSharedPrefixClusterRepair:
    def test_shared_prefix_backward_collision_cluster_repair(self) -> None:
        """Explicit Bottom-Up Shared-Prefix Cluster Repair where targets share a hidden 4-op hub H
        offset by LARGE pool registers (> 64, invisible to small-shift GCD!).

        sv = (3, 7, 11, 13, 1009, 2003, 3001).
        Hidden 4-op hub:
          H = (1009 * 11 + 7) * 13 + 3 = 144,381
        Three targets sharing H at backward distance 2 via large pool registers:
          T1 = H * 3 + 1009 = 434,152
          T2 = H * 7 + 2003 = 1,012,670
          T3 = H * 11 - 3001 = 1,585,190
        Input program computes T1, T2, T3 via bloated independent BaselineSolver chains (> 30 ops).
        With Upgrade 3 enabled, cluster repair discovers H via backward collision, materializes H
        in 4 ops, and completes T1, T2, T3 in 2 ops each -> <= 10 ops total!
        """
        sv = (3, 7, 11, 13, 1009, 2003, 3001)
        h = (1009 * 11 + 7) * 13 + 3  # 144,381 (4 ops)
        t1 = h * 3 + 1009
        t2 = h * 7 + 2003
        t3 = h * 11 - 3001
        p = _make_puzzle("v6_shared_prefix_hub", sv, (t1, t2, t3), value_limit=t3 * 2)

        prog = BaselineSolver().solve(p)
        assert verify_program(p, prog).valid
        assert len(prog) >= 30

        opt = optimize_programs(
            [p],
            [prog],
            engine="v6",
            rounds=2,
            ils_kicks=4,
            time_per_puzzle=5.0,
            seed=42,
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) <= 10, (
            f"Expected shared-prefix cluster repair to collapse >=30 -> <=10 ops, got {len(opt)}: {opt}"
        )


class TestUpgrade4SeedReproducibilityMonotonicityAndCli:
    def test_seed_reproducibility_and_strict_monotonicity(self) -> None:
        """Same --seed yields bit-for-bit identical output when not wall-clock truncated;
        different seeds maintain strict monotonicity on hard practice puzzles."""
        # Part 1: Exact bit-for-bit reproducibility on multi-target puzzles completing well within budget
        repro_puzzles = [
            _make_puzzle(
                "v6_repro_multi_1",
                (3, 5, 11),
                (1003, 1019, 2027, 3041, 5059, 7079),
                value_limit=100000,
            ),
            _make_puzzle(
                "v6_repro_multi_2",
                (2, 7, 13, 19),
                (5003, 10007, 15013, 25031, 40063),
                value_limit=200000,
            ),
        ]
        base = BaselineSolver()
        repro_in = [base.solve(p) for p in repro_puzzles]

        run_a = optimize_programs(
            repro_puzzles,
            repro_in,
            engine="v6",
            rounds=2,
            ils_kicks=4,
            beam_w=200,
            time_per_puzzle=15.0,
            seed=12345,
        )
        run_b = optimize_programs(
            repro_puzzles,
            repro_in,
            engine="v6",
            rounds=2,
            ils_kicks=4,
            beam_w=200,
            time_per_puzzle=15.0,
            seed=12345,
        )
        assert run_a == run_b, "Same --seed must produce bit-for-bit identical output!"
        for p, old_p, new_p in zip(repro_puzzles, repro_in, run_a):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) < len(old_p), f"Expected strict improvement on {p.id}"

        # Part 2: Strict monotonicity across distinct seeds on hard practice puzzles
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        pids = ("practice_0001", "practice_0004", "practice_0005")
        puzzles = [practice[pid] for pid in pids]
        in_progs = CppFactorMitmSolver().solve_batch(puzzles)

        opt_s42 = optimize_programs(
            puzzles, in_progs, engine="v6", rounds=2, ils_kicks=3, time_per_puzzle=4.0, seed=42
        )
        opt_s999 = optimize_programs(
            puzzles, in_progs, engine="v6", rounds=2, ils_kicks=3, time_per_puzzle=4.0, seed=999
        )
        for p, old_p, p42, p999 in zip(puzzles, in_progs, opt_s42, opt_s999):
            res_42 = verify_program(p, p42)
            res_999 = verify_program(p, p999)
            assert res_42.valid, f"seed=42 {p.id} invalid: {res_42.error}"
            assert res_999.valid, f"seed=999 {p.id} invalid: {res_999.error}"
            assert len(p42) <= len(old_p), f"Monotonicity violated (seed=42) on {p.id}"
            assert len(p999) <= len(old_p), f"Monotonicity violated (seed=999) on {p.id}"

    def test_edge_cases_and_60bit_semiprime_non_stall(self) -> None:
        """Test value_limit==max(targets), missing 1, 1-target, already-covered, small regs, 60-bit semiprime."""
        p1 = 900_000_041
        p2 = 950_000_023
        semi60 = p1 * p2  # 855,000,059,650,000,943 (~60 bits)

        puzzles = [
            _make_puzzle("v6_vl_eq_max", (5, 11), (12345, 98765, 999983), value_limit=999983),
            _make_puzzle("v6_missing_one_single", (7,), (1,), value_limit=7),
            _make_puzzle("v6_missing_one_multi", (13, 29), (1, 100, 10007), value_limit=10007),
            _make_puzzle("v6_single_target", (3, 11), (123456789,), value_limit=123456789),
            _make_puzzle("v6_already_covered", (4, 15, 27), (4, 27), value_limit=27),
            _make_puzzle("v6_small_regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
            _make_puzzle("v6_60bit_semiprime", (3, 7, 11, 19), (semi60,), value_limit=semi60),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]
        in_progs[4] = [["+", 0, 1, 3]]
        for p, prog in zip(puzzles, in_progs):
            assert verify_program(p, prog).valid

        t0 = time.perf_counter()
        opt_progs = optimize_programs(
            puzzles, in_progs, engine="v6", rounds=2, ils_kicks=3, time_per_puzzle=2.0, seed=42
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 15.0, f"LNS v6 stalled on edge cases / 60-bit semiprime ({elapsed:.2f}s)"

        for p, old_p, new_p in zip(puzzles, in_progs, opt_progs):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"{p.id} grew: {len(old_p)} -> {len(new_p)}"
        assert opt_progs[4] == []

    def test_cli_engine_v6_seed_and_history_logging(self, tmp_path: Path) -> None:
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
            "--engine", "v6",
            "--seed", "77",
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
        assert lines[0]["solver"] == "lns_v6_super"
        assert lines[0]["seed"] == 77
        assert lines[0]["params"]["engine"] == "v6"
        assert lines[0]["params"]["seed"] == 77
        assert lines[0]["params"]["beam_w"] == 1400
        assert lines[0]["params"]["ils_kicks"] == 3
        assert lines[0]["num_selected"] == 2
        assert lines[0]["total_saved"] > 0
        assert "per_family" in lines[0]
        assert "merge" in lines[0]
        assert lines[0]["merge"]["improved_count"] >= 1
