"""Unit and integration tests for LNS v2 (SSA Min-Liveness Rescheduling, Frozen Seed/Shared-Node
Cone Elimination, Expanded R2 / Exact-Division Trick / A-in-R2 MITM, and Multi-Target Cluster LNS).
"""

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


class TestPass1SsaDagAndMinLiveness:
    def test_ssa_cse_min_dependency_dce_and_peephole(self) -> None:
        p = _make_puzzle("v2_ssa_cse_dce", (3, 5), (24, 15, 64), value_limit=100)
        prog = [
            ["+", 0, 1, 2],  # r2 = 8
            ["*", 2, 0, 3],  # r3 = 24 (target)
            ["*", 0, 1, 2],  # r2 = 15 (target, overwrites 8)
            ["+", 0, 1, 2],  # r2 = 8 (redundant recomputation across overwrite)
            ["*", 2, 2, 4],  # r4 = 64 (target)
            ["+", 4, 0, 5],  # dead op
        ]
        assert verify_program(p, prog).valid
        opt = optimize_programs(
            [p],
            [prog],
            engine="v2",
            rounds=1,
            time_per_puzzle=3.0,
            extra_args=("--no-pass2", "--no-pass3", "--no-pass4"),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) <= 4, f"Expected SSA CSE + DCE to shrink 6 -> <=4, got {len(opt)}"

    def test_min_liveness_topological_rescheduling_unlocks_free_regs(self) -> None:
        """Interleaved independent chains saturate 7 registers at interior checkpoints.

        Min-liveness topological rescheduling serializes the independent chains, reducing
        peak live_across so Pass 3 has free scratch registers to splice a shorter repair
        for the bloated final target without spills!
        """
        # 5 independent 2-op chains interleaved: all 5 intermediate values held live across
        # the middle of the program, plus a bloated chain for T6 = 50000 - 3 = 49997
        # where 50000 is an ephemeral value only available in the middle!
        # Let's build on registers=8 with sv=(2, 3, 5).
        # Chain A: a1=2+3=5(dup)-> avoid dup: sv=(3, 5, 7)
        # a1 = 3*3 = 9,   T_a = 9*9 = 81
        # b1 = 5*5 = 25,  T_b = 25*25 = 625
        # c1 = 7*7 = 49,  T_c = 49*49 = 2401
        # d1 = 3*5 = 15,  T_d = 15*15 = 225
        # e1 = 5*7 = 35,  T_e = 35*35 = 1225
        # Interleaving all 5 first steps keeps r0,r1,r2,r3,r4,r5,r6,r7 ALL live simultaneously!
        # Plus a bloated T_f computed via 10 ops at the end while T_f = 2401 + 3 = 2404.
        p = _make_puzzle(
            "v2_min_liveness_resched",
            (3, 5, 7),
            (81, 625, 2401, 225, 1225, 2404),
            value_limit=10000,
            registers=8,
        )
        prog = [
            ["*", 0, 0, 3],  # r3 = 9
            ["*", 1, 1, 4],  # r4 = 25
            ["*", 2, 2, 5],  # r5 = 49
            ["*", 0, 1, 6],  # r6 = 15
            ["*", 1, 2, 7],  # r7 = 35 (all 5 intermediates live at once!)
            ["*", 3, 3, 3],  # r3 = 81 (T_a)
            ["*", 4, 4, 4],  # r4 = 625 (T_b)
            ["*", 5, 5, 5],  # r5 = 2401 (T_c)
            ["*", 6, 6, 6],  # r6 = 225 (T_d)
            ["*", 7, 7, 7],  # r7 = 1225 (T_e)
            # Bloated chain for T_f = 2404 using only r3/r4/r5 overwritten cleanly:
            ["+", 0, 1, 3],  # 8
            ["*", 3, 3, 3],  # 64
            ["*", 3, 3, 3],  # 4096
            ["-", 3, 7, 3],  # 2871
            ["-", 3, 6, 3],  # 2646
            ["-", 3, 4, 3],  # 2021
            ["+", 3, 6, 3],  # 2246
            ["+", 3, 0, 3],  # 2249
            ["+", 3, 0, 3],  # 2252 (not hitting 2404 yet)
        ]
        # Replace bloated tail cleanly with BaselineSolver for 2404 shifted into r3..r4
        base_tf = BaselineSolver().solve(_make_puzzle("tmp", (3, 5, 7), (2404,), value_limit=10000, registers=8))
        # Build clean valid program where r0,r1,r2 are untouched by base_tf (baseline only writes >= n_sv=3)
        prog = [
            ["*", 0, 0, 3],  # r3 = 9
            ["*", 1, 1, 4],  # r4 = 25
            ["*", 2, 2, 5],  # r5 = 49
            ["*", 0, 1, 6],  # r6 = 15
            ["*", 1, 2, 7],  # r7 = 35
            ["*", 3, 3, 3],  # r3 = 81
            ["*", 4, 4, 4],  # r4 = 625
            ["*", 5, 5, 5],  # r5 = 2401
            ["*", 6, 6, 6],  # r6 = 225
            ["*", 7, 7, 7],  # r7 = 1225
        ] + list(base_tf)
        assert verify_program(p, prog).valid
        orig_len = len(prog)

        opt = optimize_programs(
            [p],
            [prog],
            engine="v2",
            rounds=2,
            time_per_puzzle=4.0,
            extra_args=("--no-pass2", "--no-pass4"),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        # Rescheduled + Pass 3 should shrink 2404 to 1 op (2401 + 3) -> total <= 11 ops!
        assert len(opt) <= 11, f"Expected <=11 ops after rescheduling + Pass 3, got {len(opt)}"
        assert len(opt) < orig_len


class TestPass2FrozenSeedSharedNodeElimination:
    def test_frozen_seed_eliminated_where_v1_cannot(self) -> None:
        """Shared 4-op optimal seed B = 7*11*13*17*19 = 323323 feeds 3 targets via 1 op each.

        - Every single target has excl(T_i) == 1 -> v1 Pass 2 skips all targets!
        - Every pair has excl(T_i, T_j) == 2 (3rd target keeps B alive) -> v1 Pass 3 skips all pairs!
        - B = 323323 strictly requires >= 4 ops -> v1 Sub-pass 2B cannot shorten B!
        - LNS v2 Pass 2 destroys B's entire forward cone (AffectedTargets = {T1, T2, T3}, saved = 7)
          and repairs {T1, T2, T3} in 6 ops via shared intermediates (17*19=323, 13*323=4199)!
        """
        t1 = 11 * 13 * 17 * 19  # 46189 = B / 7
        t2 = 7 * 13 * 17 * 19   # 29393 = B / 11
        t3 = 7 * 11 * 17 * 19   # 24871 = B / 13
        p = _make_puzzle("v2_frozen_seed", (7, 11, 13, 17, 19), (t1, t2, t3), value_limit=500000)

        prog = [
            ["*", 0, 1, 5],   # r5 = 77
            ["*", 5, 2, 6],   # r6 = 1001
            ["*", 6, 3, 7],   # r7 = 17017
            ["*", 7, 4, 8],   # r8 = 323323 (frozen shared seed B!)
            ["/", 8, 0, 9],   # r9 = 46189 (T1)
            ["/", 8, 1, 10],  # r10 = 29393 (T2)
            ["/", 8, 2, 11],  # r11 = 24871 (T3)
        ]
        assert verify_program(p, prog).valid
        assert len(prog) == 7

        # Verify LNS v1 is completely stuck on this frozen shared seed!
        opt_v1 = optimize_programs([p], [prog], engine="v1", rounds=4, time_per_puzzle=3.0)[0]
        assert verify_program(p, opt_v1).valid
        assert len(opt_v1) == 7, f"Expected v1 to be stuck at 7 ops, got {len(opt_v1)}"

        # Verify LNS v2 Pass 2 ALONE (--no-pass3 --no-pass4) eliminates the frozen seed -> <= 6 ops!
        opt_v2 = optimize_programs(
            [p],
            [prog],
            engine="v2",
            rounds=2,
            time_per_puzzle=4.0,
            extra_args=("--no-pass3", "--no-pass4"),
        )[0]
        res_v2 = verify_program(p, opt_v2)
        assert res_v2.valid, res_v2.error
        assert len(opt_v2) <= 6, f"Expected v2 Pass 2 to eliminate frozen seed (7 -> <=6), got {len(opt_v2)}"


class TestPass3DeepRepairExactDivAndR2Mitm:
    def test_exact_division_trick_non_pruned(self) -> None:
        """T = 3253 (prime), 47 * 3253 = 152891 = (17 * 23)^2 + 10 (in R3 -> 4 ops with /47!)."""
        p = _make_puzzle("v2_exact_div", (10, 17, 23, 47), (3253,), value_limit=200000)
        prog = BaselineSolver().solve(p)
        assert verify_program(p, prog).valid
        assert len(prog) >= 10

        opt = optimize_programs(
            [p],
            [prog],
            engine="v2",
            rounds=2,
            time_per_puzzle=4.0,
            extra_args=("--no-pass2", "--no-pass4"),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) <= 4, f"Expected non-pruned exact-division trick to find <=4 ops, got {len(opt)}"

    def test_direct_a_in_r2_mitm_scan(self) -> None:
        """Prime T = 153609457 = 7429 * 20677 + 24 where q=19*23*17 (R2), A=29*31*23 (R2), rem=11+13 (R1)."""
        p = _make_puzzle(
            "v2_r2_mitm",
            (7, 11, 13, 17, 19, 23, 29, 31),
            (153609457,),
            value_limit=300000000,
        )
        prog = BaselineSolver().solve(p)
        assert verify_program(p, prog).valid
        orig_len = len(prog)
        assert orig_len >= 18

        opt = optimize_programs(
            [p],
            [prog],
            engine="v2",
            rounds=2,
            time_per_puzzle=5.0,
            extra_args=("--no-pass2", "--no-pass4"),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) <= 7, f"Expected A-in-R2 MITM to shrink {orig_len} -> <=7 ops, got {len(opt)}"


class TestPass4MultiTargetClusterAndLatentHub:
    def test_cluster_ruin_and_recreate_k4_latent_hub(self) -> None:
        """4 targets sharing latent base H = 50021: 2H+3, 3H+5, 5H-3, 7H+7.

        Running Pass 4 ONLY (--no-pass2 --no-pass3) must destroy a K=3/4 cluster,
        build the shared latent hub H once, and derive all targets with huge savings!
        """
        h = 50021
        targets = (2 * h + 3, 3 * h + 5, 5 * h - 3, 7 * h + 7)
        p = _make_puzzle("v2_cluster_k4_hub", (2, 3, 5, 7), targets, value_limit=1000000)

        prog = BaselineSolver().solve(p)
        assert verify_program(p, prog).valid
        orig_len = len(prog)

        opt = optimize_programs(
            [p],
            [prog],
            engine="v2",
            rounds=3,
            time_per_puzzle=5.0,
            cluster_limit=16,
            extra_args=("--no-pass2", "--no-pass3"),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        # Independent baseline is ~50+ ops; latent hub H (~6-8 ops) + 4 targets (~2 ops each) <= 22 ops!
        assert len(opt) <= orig_len - 20, (
            f"Expected Pass 4 cluster+hub repair to save >=20 ops from {orig_len}, got {len(opt)}"
        )


class TestV2EdgeCasesMonotonicityAndCli:
    def test_v2_edge_cases_and_monotonicity(self) -> None:
        puzzles = [
            _make_puzzle("v2_tight_vl_eq_max", (5, 11), (12345, 98765, 999983), value_limit=999983),
            _make_puzzle("v2_missing_one_target_one", (7,), (1,), value_limit=7),
            _make_puzzle("v2_missing_one_multi", (13, 29), (1, 100, 10007), value_limit=10007),
            _make_puzzle("v2_single_target_large", (3, 11), (999_983_866_824_517,), value_limit=999_983_866_824_517),
            _make_puzzle("v2_already_covered", (4, 15, 27), (4, 27), value_limit=27),
            _make_puzzle("v2_small_regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]
        in_progs[4] = [["+", 0, 1, 3]]
        for p, prog in zip(puzzles, in_progs):
            assert verify_program(p, prog).valid

        opt_progs = optimize_programs(
            puzzles, in_progs, engine="v2", rounds=4, time_per_puzzle=3.0
        )
        assert len(opt_progs) == len(puzzles)
        for p, old_p, new_p in zip(puzzles, in_progs, opt_progs):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"{p.id} grew: {len(old_p)} -> {len(new_p)}"
        assert opt_progs[4] == []

    def test_v2_monotonicity_on_practice_puzzles(self) -> None:
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        pids = ("practice_0001", "practice_0004", "practice_0005")
        puzzles = [practice[pid] for pid in pids]

        fm_progs = CppFactorMitmSolver().solve_batch(puzzles)
        opt_v2 = optimize_programs(puzzles, fm_progs, engine="v2", rounds=3, time_per_puzzle=4.0)
        for p, old_p, new_p in zip(puzzles, fm_progs, opt_v2):
            res = verify_program(p, new_p)
            assert res.valid, f"v2 on factor_mitm {p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), (
                f"Monotonicity violated on {p.id}: {len(old_p)} -> {len(new_p)}"
            )

    def test_cli_default_v2_engine_and_history_logging(self, tmp_path: Path) -> None:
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

        # Default CLI --engine is v2!
        rc = optimize_sub_main([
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
        assert lines[0]["solver"] == "lns_v2_optimizer"
        assert lines[0]["params"]["engine"] == "v2"
        assert "cluster_limit" in lines[0]["params"]
        assert lines[0]["num_selected"] == 2
        assert lines[0]["total_saved"] > 0
        assert "per_family" in lines[0]
        assert "merge" in lines[0]
        assert lines[0]["merge"]["improved_count"] >= 1
