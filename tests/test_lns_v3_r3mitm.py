"""Unit and integration tests for LNS v3 (2-Branch R3 Two-Pointer Meet-in-the-Middle).

Covers:
  - Exact 3-scratch (s0, s1, s2) reconstruction of R3 forms (R1 op R1, R2 op V),
    6-op (R2 op R3), 7-op (R3 +- R3, R3 * R3), 8-op (R3 +- c*R3, (R3 +- R3)/d,
    R3 +- R3 +- c, R3 * R3 +- c), and 9-op ((R3 op R3) +- R1), verified via src/verifier.py
  - Explicit leaf-batch partial-commit safety (unimproved leaves never lose dependencies)
  - Mode 2 scale-engineered standalone R3-MITM basin restart
  - Edge cases (value_limit == max(targets), missing 1, 1-target puzzle, small registers,
    strict monotonicity)
  - CLI --engine v3 and --r3-cap logging to runs/history.jsonl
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


class TestR3ExactReconstructionAndMitmForms:
    """Verify exact 3-scratch (s0, s1, s2) reconstruction across all R3-MITM forms."""

    SV = (7, 11, 13, 17, 19, 23, 1009, 1013)

    def _run_v3_mode1(self, pid: str, target: int, vl: int) -> tuple[list, int]:
        p = _make_puzzle(pid, self.SV, (target,), value_limit=vl)
        orig = BaselineSolver().solve(p)
        assert verify_program(p, orig).valid
        opt = optimize_programs(
            [p],
            [orig],
            engine="v3",
            rounds=1,
            time_per_puzzle=5.0,
            r3_cap=2_000_000,
            extra_args=("--no-mode2",),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, f"{pid} invalid: {res.error}"
        return opt, len(orig)

    def test_r3_r1_op_r1_and_r2_op_v(self) -> None:
        # R1 * R1: (1013 * 1009) * (1013 * 23) = 23,814,303,983 (exact 3 ops)
        t_r1r1 = (1013 * 1009) * (1013 * 23)
        opt1, orig1 = self._run_v3_mode1("v3_r1_op_r1", t_r1r1, t_r1r1 * 2)
        assert orig1 >= 15
        assert len(opt1) <= 3, f"Expected <=3 ops for R1*R1, got {len(opt1)}"

        # R2 * V: ((1013 * 1009) + 17) * 23 = 23,509,082 (exact 3 ops)
        t_r2v = ((1013 * 1009) + 17) * 23
        opt2, orig2 = self._run_v3_mode1("v3_r2_op_v", t_r2v, t_r2v * 2)
        assert orig2 >= 12
        assert len(opt2) <= 3, f"Expected <=3 ops for R2*V, got {len(opt2)}"

    def test_6op_r2_op_r3(self) -> None:
        # X in R3 (R1*R1): (1013*23)*(1009+17) = 23,904,774 (3 ops)
        # v2 in R2: (1009*19) + 11 = 19,182 (2 ops)
        # T = X * v2 = 458,541,374,868 (6 ops!)
        x = (1013 * 23) * (1009 + 17)
        v2 = (1009 * 19) + 11
        t = x * v2
        opt, orig = self._run_v3_mode1("v3_6op_r2_r3", t, t * 2)
        assert orig >= 20
        assert len(opt) <= 6, f"Expected <=6 ops for R2*R3, got {len(opt)}"

    def test_7op_r3_add_sub_mul_r3(self) -> None:
        x = (1013 * 1009) * (1013 * 23)  # 23,814,303,983 (R3)
        z = (1013 * 1013) * (1009 * 19)  # 19,672,685,899 (R3)

        # 7-op R3 + R3
        t_add = x + z
        opt_add, orig_add = self._run_v3_mode1("v3_7op_add", t_add, t_add * 2)
        assert orig_add >= 20
        assert len(opt_add) <= 7, f"Expected <=7 ops for R3+R3, got {len(opt_add)}"

        # 7-op R3 - R3
        t_sub = x - z
        opt_sub, orig_sub = self._run_v3_mode1("v3_7op_sub", t_sub, x * 2)
        assert orig_sub >= 20
        assert len(opt_sub) <= 7, f"Expected <=7 ops for R3-R3, got {len(opt_sub)}"

        # 7-op R3 * R3
        p_val = (1013 * 23) * (1009 + 17)  # 23,904,774 (R3)
        q_val = (1009 * 19) * (1013 - 13)  # 19,171,000 (R3)
        t_mul = p_val * q_val  # 458,278,422,354,000 (~49 bits)
        opt_mul, orig_mul = self._run_v3_mode1("v3_7op_mul", t_mul, t_mul * 2)
        assert orig_mul >= 25
        assert len(opt_mul) <= 7, f"Expected <=7 ops for R3*R3, got {len(opt_mul)}"

    def test_8op_scaled_exactdiv_and_shifts(self) -> None:
        x = (1013 * 1009) * (1013 * 23)  # R3
        z = (1013 * 1013) * (1009 * 19)  # R3

        # 8-op R3 + c * R3
        t_scaled = z + 17 * x
        opt_sc, orig_sc = self._run_v3_mode1("v3_8op_scaled", t_scaled, t_scaled * 2)
        assert orig_sc >= 22
        assert len(opt_sc) <= 8, f"Expected <=8 ops for R3 + c*R3, got {len(opt_sc)}"

        # 8-op (R3 + R3) / d (exact division trick):
        # Find exact multiple of d=7 among (x + z_cand)
        z_cand = (1013 * 1009) * (19 * 17)  # R3
        # Check (x + z_cand) mod 7 -> adjust factor if needed so (x + z_div) % 7 == 0
        z_div = None
        for a, b in ((19, 17), (19, 13), (23, 17), (23, 13), (17, 13), (19, 11)):
            zc = (1013 * 1013) * (1009 * a + b)
            if (x + zc) % 7 == 0:
                z_div = zc
                break
        assert z_div is not None
        t_div = (x + z_div) // 7
        opt_div, orig_div = self._run_v3_mode1("v3_8op_exactdiv", t_div, (x + z_div) + 100)
        assert orig_div >= 20
        assert len(opt_div) <= 8, f"Expected <=8 ops for (R3+R3)/d, got {len(opt_div)}"

        # 8-op R3 + R3 + c
        t_add_c = x + z + 13
        opt_ac, orig_ac = self._run_v3_mode1("v3_8op_add_c", t_add_c, t_add_c * 2)
        assert orig_ac >= 20
        assert len(opt_ac) <= 8, f"Expected <=8 ops for R3+R3+c, got {len(opt_ac)}"

        # 8-op R3 * R3 - c
        p_val = (1013 * 23) * (1009 + 17)
        q_val = (1009 * 19) * (1013 - 13)
        t_mul_c = p_val * q_val - 11
        opt_mc, orig_mc = self._run_v3_mode1("v3_8op_mul_c", t_mul_c, p_val * q_val + 100)
        assert orig_mc >= 25
        assert len(opt_mc) <= 8, f"Expected <=8 ops for R3*R3-c, got {len(opt_mc)}"

    def test_9op_r3_mul_r3_plus_r1(self) -> None:
        # (R3 * R3) + R1 where R1 = 1009 * 17 = 17,153
        p_val = (1013 * 23) * (1009 + 17)
        q_val = (1009 * 19) * (1013 - 13)
        r1_val = 1009 * 17
        t = p_val * q_val + r1_val
        opt, orig = self._run_v3_mode1("v3_9op_r3mul_r1", t, t * 2)
        assert orig >= 25
        assert len(opt) <= 9, f"Expected <=9 ops for (R3*R3)+R1, got {len(opt)}"


class TestLeafBatchPartialCommitSafety:
    def test_partial_batch_commit_preserves_unimproved_leaf_dependencies(self) -> None:
        """Two leaf targets T_unimp (optimal 6-op chain overwriting r6=1009) and T_bloat (25-op
        bloated leaf shrinkable to <=7 ops via R3-MITM), plus a non-leaf anchor target T_anchor.

        Only T_bloat improves -> partial-batch commit MUST keep T_unimp and T_anchor 100% valid
        even though T_unimp's chain overwrites a register that was live in P_base!
        """
        sv = (7, 11, 13, 17, 19, 23, 1009, 1013)
        # Non-leaf anchor target computed early: 1009 + 1013 = 2022
        t_anchor = 2022
        # Unimproved leaf T_unimp: tight 6-op chain using r6=1009 and OVERWRITING r6 mid-chain!
        # Let's build a 6-op prime-like target that cannot be shortened below 6 ops easily, or at
        # minimum tests overwriting r6 in the kept unimproved branch.
        # Steps for T_unimp:
        #   r10 = r7 * r7 = 1026169
        #   r10 = r10 * r6 = 1035404521
        #   r6  = r10 + r5 = 1035404544  <-- OVERWRITES r6 (1009)!
        #   r10 = r6 * r4 = 19672686336
        #   r10 = r10 + r3 = 19672686353
        #   r10 = r10 * r2 = 255744922589
        #   r10 = r10 + r0 = 255744922596 (7 ops exclusive, wait: make it 6 ops using r0..r7)
        # Actually make T_unimp a 6-op leaf with an unreachable/harder value AND T_bloat a 30-op leaf!
        t_unimp = (((((1013 * 1013) * 1009) + 23) * 19) + 17) * 13 + 7  # 7 ops exclusive!
        # Bloated leaf T_bloat: R3 + R3 (shrinkable from ~30+ ops to <=7 ops!)
        x = (1013 * 1009) * (1013 * 23)
        z = (1013 * 1013) * (1009 * 19)
        t_bloat = x + z

        vl = max(t_unimp, t_bloat) * 4
        p = _make_puzzle("v3_partial_commit", sv, (t_anchor, t_unimp, t_bloat), value_limit=vl)

        # Build bloated chain for t_bloat using only regs 12..15 (disjoint from r0..r7)
        # First solve t_bloat with BaselineSolver (uses regs >= 8)
        base_bloat = BaselineSolver().solve(_make_puzzle("tmp", sv, (t_bloat,), value_limit=vl))
        # Shift baseline regs >= 8 up by +4 so they use regs >= 12
        shifted_bloat = []
        for op, i, j, d in base_bloat:
            ni = i + 4 if i >= 8 else i
            nj = j + 4 if j >= 8 else j
            nd = d + 4 if d >= 8 else d
            shifted_bloat.append([op, ni, nj, nd])

        prog = [
            ["+", 6, 7, 8],    # r8 = 2022 (T_anchor)
        ] + shifted_bloat + [
            # T_unimp chain (7 ops, explicitly overwrites r6 = 1009!):
            ["*", 7, 7, 10],   # 1026169
            ["*", 10, 6, 10],  # 1035404521
            ["+", 10, 5, 6],   # 1035404544 (overwrites r6!)
            ["*", 6, 4, 10],   # 19672686336
            ["+", 10, 3, 10],  # 19672686353
            ["*", 10, 2, 10],  # 255744922589
            ["+", 10, 0, 10],  # 255744922596 (T_unimp)
        ]
        assert verify_program(p, prog).valid
        orig_len = len(prog)

        opt = optimize_programs(
            [p],
            [prog],
            engine="v3",
            rounds=2,
            time_per_puzzle=6.0,
            r3_cap=2_000_000,
            extra_args=("--no-mode2",),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, f"Partial batch commit produced invalid program: {res.error}"
        assert len(opt) <= orig_len - 15, (
            f"Expected partial batch commit to shrink {orig_len} by >=15 ops, got {len(opt)}"
        )


class TestMode2EdgeCasesAndCli:
    def test_mode2_basin_restart_improves_heavy_bloated_program(self) -> None:
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        p = practice["practice_0001"]
        orig = BaselineSolver().solve(p)
        assert verify_program(p, orig).valid
        assert len(orig) >= 100

        opt = optimize_programs(
            [p],
            [orig],
            engine="v3",
            rounds=1,
            time_per_puzzle=8.0,
            r3_cap=1_500_000,
            extra_args=("--no-mode1",),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) < len(orig) - 50, (
            f"Expected Mode 2 basin restart to drastically beat baseline {len(orig)}, got {len(opt)}"
        )

    def test_v3_edge_cases_and_monotonicity(self) -> None:
        puzzles = [
            _make_puzzle("v3_tight_vl_eq_max", (5, 11), (12345, 98765, 999983), value_limit=999983),
            _make_puzzle("v3_missing_one_target_one", (7,), (1,), value_limit=7),
            _make_puzzle("v3_missing_one_multi", (13, 29), (1, 100, 10007), value_limit=10007),
            _make_puzzle(
                "v3_single_target_large",
                (3, 11),
                (999_983_866_824_517,),
                value_limit=999_983_866_824_517,
            ),
            _make_puzzle("v3_already_covered", (4, 15, 27), (4, 27), value_limit=27),
            _make_puzzle("v3_small_regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]
        in_progs[4] = [["+", 0, 1, 3]]
        for p, prog in zip(puzzles, in_progs):
            assert verify_program(p, prog).valid

        opt_progs = optimize_programs(
            puzzles,
            in_progs,
            engine="v3",
            rounds=2,
            time_per_puzzle=4.0,
            r3_cap=1_000_000,
        )
        assert len(opt_progs) == len(puzzles)
        for p, old_p, new_p in zip(puzzles, in_progs, opt_progs):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"{p.id} grew: {len(old_p)} -> {len(new_p)}"
        assert opt_progs[4] == []

    def test_v3_monotonicity_on_practice_puzzles(self) -> None:
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        pids = ("practice_0001", "practice_0004", "practice_0005")
        puzzles = [practice[pid] for pid in pids]

        fm_progs = CppFactorMitmSolver().solve_batch(puzzles)
        opt_v3 = optimize_programs(
            puzzles,
            fm_progs,
            engine="v3",
            rounds=2,
            time_per_puzzle=5.0,
            r3_cap=2_000_000,
        )
        for p, old_p, new_p in zip(puzzles, fm_progs, opt_v3):
            res = verify_program(p, new_p)
            assert res.valid, f"v3 on factor_mitm {p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), (
                f"Monotonicity violated on {p.id}: {len(old_p)} -> {len(new_p)}"
            )

    def test_cli_engine_v3_and_history_logging(self, tmp_path: Path) -> None:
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
            "--engine", "v3",
            "--r3-cap", "1000000",
            "--rounds", "2",
            "--time-per-puzzle", "4.0",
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
        lines = [
            json.loads(ln)
            for ln in history_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert len(lines) == 1
        assert lines[0]["solver"] == "lns_v3_r3mitm"
        assert lines[0]["params"]["engine"] == "v3"
        assert lines[0]["params"]["r3_cap"] == 1000000
        assert lines[0]["num_selected"] == 2
        assert lines[0]["total_saved"] > 0
        assert "per_family" in lines[0]
        assert "merge" in lines[0]
        assert lines[0]["merge"]["improved_count"] >= 1
