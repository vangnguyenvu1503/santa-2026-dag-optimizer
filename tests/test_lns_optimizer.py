"""Unit and integration tests for the C++17 Timeline LNS + Peephole + CSE Post-Optimizer."""

from __future__ import annotations

import csv
import json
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


class TestPass1CseDcePeephole:
    def test_explicit_live_register_cse(self) -> None:
        p = _make_puzzle("cse_live", (3, 5), (64,), value_limit=100)
        prog = [
            ["+", 0, 1, 2],  # r2 = 8
            ["+", 0, 1, 3],  # r3 = 8 (redundant live duplicate of r2)
            ["*", 2, 3, 4],  # r4 = 64
        ]
        assert verify_program(p, prog).valid
        opt = optimize_programs([p], [prog], extra_args=("--no-pass2", "--no-pass3"))[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) <= 2

    def test_explicit_ssa_cse_across_register_overwrite(self) -> None:
        p = _make_puzzle("cse_ssa_overwrite", (3, 5), (24, 15, 64), value_limit=100)
        prog = [
            ["+", 0, 1, 2],  # r2 = 8
            ["*", 2, 0, 3],  # r3 = 24
            ["*", 0, 1, 2],  # r2 = 15 (overwrites 8!)
            ["+", 0, 1, 2],  # r2 = 8 (recomputed!)
            ["*", 2, 2, 4],  # r4 = 64
        ]
        assert verify_program(p, prog).valid
        opt = optimize_programs([p], [prog], extra_args=("--no-pass2", "--no-pass3"))[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) <= 4

    def test_explicit_backward_dce(self) -> None:
        p = _make_puzzle("dce_explicit", (2, 7), (14,), value_limit=100)
        prog = [
            ["+", 0, 1, 2],  # dead
            ["+", 2, 1, 3],  # dead
            ["*", 0, 1, 4],  # target 14
            ["+", 4, 0, 5],  # dead
        ]
        assert verify_program(p, prog).valid
        opt = optimize_programs([p], [prog], extra_args=("--no-pass2", "--no-pass3"))[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) == 1

    def test_explicit_peephole_2_to_1_and_3_to_2(self) -> None:
        # 2-to-1: 21 computed via 7+7=14, 14+7=21 -> replaced by 3*7=21 (1 op).
        p21 = _make_puzzle("peephole_2to1", (3, 7), (21,), value_limit=50)
        prog21 = [
            ["+", 1, 1, 2],  # 14
            ["+", 2, 1, 3],  # 21
        ]
        assert verify_program(p21, prog21).valid
        opt21 = optimize_programs([p21], [prog21], extra_args=("--no-pass2", "--no-pass3"))[0]
        res21 = verify_program(p21, opt21)
        assert res21.valid, res21.error
        assert len(opt21) == 1

        # 3-to-2: 36 is NOT in R1({2,5,11}), IS in R2({2,5,11}) via 5*5+11=36.
        p32 = _make_puzzle("peephole_3to2", (2, 5, 11), (36,), value_limit=100)
        prog32 = [
            ["+", 1, 0, 3],  # 7
            ["+", 3, 2, 4],  # 18
            ["+", 4, 4, 5],  # 36
        ]
        assert verify_program(p32, prog32).valid
        opt32 = optimize_programs([p32], [prog32], extra_args=("--no-pass2", "--no-pass3"))[0]
        res32 = verify_program(p32, opt32)
        assert res32.valid, res32.error
        assert len(opt32) == 2


class TestPass2TimelineSpliceAndPass3PairRepair:
    def test_single_target_timeline_splice_preserves_live_across(self) -> None:
        """T1 is built via a long chain early, while T2 = T1 - 7 is built later and r10 is live across T2.

        Pass 2 must destroy T1, splice a 1-op repair (T2 + 7) at checkpoint after T2,
        and NEVER clobber r10 which is live across the splice point and needed for T3.
        """
        t2 = 11 * 13 * 17 * 19  # 46189
        t1 = t2 + 7             # 46196
        r10_val = 11 * 19       # 209 (live across T2!)
        t3 = t2 + r10_val       # 46398
        p = _make_puzzle("timeline_splice_live", (7, 11, 13, 17, 19), (t1, t2, t3), value_limit=100000)

        # Build T1 slowly using baseline-style ops, then compute r10, then T2, then T3 = T2 + r10.
        base_t1 = BaselineSolver().solve(
            _make_puzzle("tmp", (7, 11, 13, 17, 19), (t1,), value_limit=100000)
        )
        # Shift base_t1 destinations into registers >= 15 so they don't collide with r10..r14.
        # Actually baseline uses r5..rN; let's just place r10 at reg 40, T2 at reg 41, T3 at reg 42!
        prog = list(base_t1) + [
            ["*", 1, 4, 40],   # r40 = 11 * 19 = 209 (MUST stay live across T2!)
            ["*", 1, 2, 41],   # r41 = 143
            ["*", 41, 3, 41],  # r41 = 2431
            ["*", 41, 4, 41],  # r41 = 46189 = T2
            ["+", 41, 40, 42], # r42 = T2 + r40 = T3 (reads r40 across T2!)
        ]
        assert verify_program(p, prog).valid
        orig_len = len(prog)

        opt = optimize_programs(
            [p], [prog], rounds=4, time_per_puzzle=5.0, extra_args=("--no-pass3",)
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        # Optimal should drop T1's entire baseline chain (~14+ ops) and compute T1 = T2 + 7 in 1 op -> <= 6 ops!
        assert len(opt) <= 6, f"Expected timeline splice to shrink {orig_len} -> <=6, got {len(opt)}"
        assert len(opt) < orig_len

    def test_interior_checkpoint_splice_ephemeral_intermediate_and_live_across(self) -> None:
        """Intermediate 46189 exists ONLY at interior checkpoint t=4 (overwritten at t=5).

        r40 and r41 are both in live_across[4]. Pass 2 must splice T1 = 46189 + 7 at t=4
        without clobbering r40 or r41!
        """
        mid = 11 * 13 * 17 * 19  # 46189 (ephemeral intermediate, NOT a target!)
        r40_val = 11 * 19        # 209 (live across t=4!)
        t2 = mid + r40_val       # 46398
        t3 = t2 + r40_val        # 46607
        t1 = mid + 7             # 46196
        p = _make_puzzle(
            "interior_ephemeral", (7, 11, 13, 17, 19), (t1, t2, t3), value_limit=100000
        )

        # Build T1 at the end with baseline (15+ ops), AFTER mid has been overwritten!
        base_t1 = BaselineSolver().solve(
            _make_puzzle("tmp", (7, 11, 13, 17, 19), (t1,), value_limit=100000)
        )
        prog = [
            ["*", 1, 4, 40],   # r40 = 209 (live across t=4!)
            ["*", 1, 2, 41],   # r41 = 143
            ["*", 41, 3, 41],  # r41 = 2431
            ["*", 41, 4, 41],  # r41 = 46189 (t=4: mid is live here!)
            ["+", 41, 40, 41], # r41 = 46398 = T2 (OVERWRITES mid!)
            ["+", 41, 40, 42], # r42 = 46607 = T3 (reads r40 & r41!)
        ] + list(base_t1)
        assert verify_program(p, prog).valid
        orig_len = len(prog)

        opt = optimize_programs(
            [p], [prog], rounds=4, time_per_puzzle=5.0, extra_args=("--no-pass3",)
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) <= 8, f"Expected interior splice to shrink {orig_len} -> <=8, got {len(opt)}"
        assert len(opt) < orig_len

    def test_pair_target_destroy_and_repair(self) -> None:
        """Pass 3 destroys BOTH T1 and T2 together and repairs T1 -> T2 via harvesting."""
        t1 = 104729  # prime
        t2 = t1 + 7  # 104736 = T1 + 7
        p = _make_puzzle("pair_repair", (3, 7), (t1, t2), value_limit=500000)

        # Build T1 and T2 independently with baseline (lots of ops, no sharing between them).
        prog = BaselineSolver().solve(p)
        assert verify_program(p, prog).valid
        orig_len = len(prog)

        # Run Pass 1 + Pass 3 ONLY (--no-pass2) to explicitly verify Pass 3 pair-target repair!
        opt = optimize_programs(
            [p], [prog], rounds=0, time_per_puzzle=5.0, pair_limit=6, extra_args=("--no-pass2",)
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) < orig_len - 5, (
            f"Expected Pass 3 pair repair to significantly shorten {orig_len}, got {len(opt)}"
        )


class TestEdgeCasesAndMonotonicity:
    def test_edge_cases_tight_vl_missing_one_single_target(self) -> None:
        puzzles = [
            _make_puzzle("tight_vl_eq_max", (5, 11), (12345, 98765, 999983), value_limit=999983),
            _make_puzzle("missing_one_target_one", (7,), (1,), value_limit=7),
            _make_puzzle("missing_one_multi", (13, 29), (1, 100, 10007), value_limit=10007),
            _make_puzzle("single_target_large", (3, 11), (999_983_866_824_517,), value_limit=999_983_866_824_517),
            _make_puzzle("already_covered", (4, 15, 27), (4, 27), value_limit=27),
            _make_puzzle("small_regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]
        # Add a redundant op to already_covered so Pass 1 DCE shrinks it to 0.
        in_progs[4] = [["+", 0, 1, 3]]
        for p, prog in zip(puzzles, in_progs):
            assert verify_program(p, prog).valid

        opt_progs = optimize_programs(puzzles, in_progs, rounds=4, time_per_puzzle=3.0)
        assert len(opt_progs) == len(puzzles)
        for p, old_p, new_p in zip(puzzles, in_progs, opt_progs):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"{p.id} grew: {len(old_p)} -> {len(new_p)}"
        assert opt_progs[4] == []

    def test_monotonicity_on_baseline_and_factor_mitm_programs(self) -> None:
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        pids = ("practice_0001", "practice_0004", "practice_0005")
        puzzles = [practice[pid] for pid in pids]

        # 1. Baseline programs -> should see massive strictly valid shortening!
        base_progs = [BaselineSolver().solve(p) for p in puzzles]
        opt_base = optimize_programs(puzzles, base_progs, rounds=3, time_per_puzzle=4.0)
        for p, old_p, new_p in zip(puzzles, base_progs, opt_base):
            res = verify_program(p, new_p)
            assert res.valid, f"baseline {p.id} invalid: {res.error}"
            assert len(new_p) < len(old_p), (
                f"Expected strict improvement on baseline {p.id}: {len(old_p)} -> {len(new_p)}"
            )

        # 2. cpp_factor_mitm programs -> must stay 100% valid and never grow (strict monotonicity)!
        fm_progs = CppFactorMitmSolver().solve_batch(puzzles)
        opt_fm = optimize_programs(puzzles, fm_progs, rounds=3, time_per_puzzle=4.0)
        for p, old_p, new_p in zip(puzzles, fm_progs, opt_fm):
            res = verify_program(p, new_p)
            assert res.valid, f"factor_mitm {p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), (
                f"Monotonicity violated on {p.id}: {len(old_p)} -> {len(new_p)}"
            )


class TestOptimizeSubCli:
    def test_cli_top_k_and_merge_and_history(self, tmp_path: Path) -> None:
        practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")[:5]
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
            "--engine", "v1",
            "--input", str(input_csv),
            "--puzzles", str(puzzles_csv),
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
        assert lines[0]["solver"] == "lns_optimizer"
        assert lines[0]["num_selected"] == 2
        assert lines[0]["total_saved"] > 0
        assert "merge" in lines[0]
        assert lines[0]["merge"]["improved_count"] >= 1
