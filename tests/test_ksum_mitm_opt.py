"""Unit and integration tests for Modular-Bucket 3-SUM / 4-SUM Value-DAG MITM (cpp_ksum_mitm)."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from src.merger import load_submission_csv
from src.optimize_sub import (
    main as optimize_sub_main,
    optimize_programs,
)
from src.solvers.baseline import BaselineSolver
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


def _append_binary_chain(
    prog: list[list[object]],
    target: int,
    reg_one: int,
    reg_acc: int,
) -> None:
    """Append a valid bloated binary-expansion chain building `target` in `reg_acc`."""
    assert target >= 2
    bits = bin(target)[2:]
    prog.append(["+", reg_one, reg_one, reg_acc])
    if bits[1] == "1":
        prog.append(["+", reg_acc, reg_one, reg_acc])
    for b in bits[2:]:
        prog.append(["+", reg_acc, reg_acc, reg_acc])
        if b == "1":
            prog.append(["+", reg_acc, reg_one, reg_acc])


class TestKsumMitmExactDiscovery:
    """Explicit 4-op, 5-op, 6-op, and 7-op Modular-Bucket MITM discovery on 45-59 bit targets."""

    def test_4op_5op_6op_7op_ksum_targets(self) -> None:
        # 8 starting values ~28 bits -> R1 products are ~56-57 bits!
        sv = (
            200_000_003,
            200_000_033,
            200_000_039,
            200_000_051,
            200_000_069,
            200_000_081,
            200_000_093,
            200_000_113,
        )
        r1 = sv[0] * sv[1]  # ~55 bits
        r2 = sv[2] * sv[3]
        r3 = sv[4] * sv[5]
        r4 = sv[6] * sv[7]

        # Also a 45-bit case using smaller starting values
        sv45 = (
            3_000_017,
            3_000_029,
            3_000_043,
            3_000_047,
            3_000_073,
            3_000_077,
            3_000_089,
            3_000_119,
        )
        q1 = sv45[0] * sv45[1]
        q2 = sv45[2] * sv45[3]
        q3 = sv45[4] * sv45[5]

        t_4op = r1 + r2 - sv[4]
        t_5op = r1 + r2 - r3
        t_6op = r1 + r2 - r3 + sv[6]
        t_7op = r1 + r2 - r3 + r4
        t_45b_5op = q1 + q2 - q3

        cases = [
            ("4op_r1_r2_v", sv, t_4op, 4, t_4op * 2),
            ("5op_r1_r2_r3", sv, t_5op, 5, (r1 + r2) + 10000),
            ("6op_r1_r2_r3_v", sv, t_6op, 6, (r1 + r2 + sv[6]) + 10000),
            ("7op_r1_r2_r3_r4", sv, t_7op, 7, (r1 + r2 + r4) + 10000),
            ("5op_45bit", sv45, t_45b_5op, 5, (q1 + q2) + 10000),
        ]

        for name, cur_sv, t_val, max_ops, vl in cases:
            bl = t_val.bit_length()
            assert 43 <= bl <= 59, f"{name} bitlen={bl}"
            prog: list[list[object]] = [["/", 0, 0, 47]]
            _append_binary_chain(prog, t_val, reg_one=47, reg_acc=46)
            assert len(prog) > 60
            puzzle = _make_puzzle(f"ksum_{name}", cur_sv, (t_val,), value_limit=vl)
            assert verify_program(puzzle, prog).valid

            opt = optimize_programs(
                [puzzle],
                [prog],
                engine="ksum_mitm",
                rounds=1,
                s_cap=4096,
                k_residues=8,
                time_per_puzzle=8.0,
                seed=42,
                extra_args=("--no-beam", "--no-locked"),
            )[0]
            res = verify_program(puzzle, opt)
            assert res.valid, f"{name}: {res.error}"
            assert len(opt) <= max_ops, (
                f"{name}: expected <= {max_ops} ops, got {len(opt)}: {opt}"
            )


class TestMixedSignAndTightValueLimit:
    """Verify build_valid_addsub_chain finds valid [1, vl] orderings under tight bounds."""

    def test_plus_plus_minus_minus_both_sums_exceed_vl(self) -> None:
        # r1 ~ 0.65e16, r2 ~ 0.65e16, r3 ~ 0.55e16, r4 ~ 0.55e16
        # vl = 1.0e16 => r1 + r2 > vl AND r3 + r4 > vl!
        sv = (
            80_000_009,
            81_000_001,
            80_000_023,
            81_000_019,
            74_000_003,
            74_000_027,
            74_000_041,
            74_000_057,
        )
        r1 = sv[0] * sv[1]  # ~6.48e15
        r2 = sv[2] * sv[3]  # ~6.48e15
        r3 = sv[4] * sv[5]  # ~5.48e15
        r4 = sv[6] * sv[7]  # ~5.48e15
        vl = 10_000_000_000_000_000  # 1.0e16
        assert r1 + r2 > vl and r3 + r4 > vl
        t_val = r1 + r2 - r3 - r4
        assert 1 < t_val < vl

        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=46)
        puzzle = _make_puzzle("ksum_ppmm_tight", sv, (t_val,), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="ksum_mitm",
            rounds=1,
            s_cap=4096,
            k_residues=8,
            time_per_puzzle=8.0,
            seed=42,
            extra_args=("--no-beam", "--no-locked"),
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) <= 7, f"Expected <= 7 ops for (+ + - -) tight vl, got {len(opt)}: {opt}"

    def test_plus_minus_minus_minus_no_addition_allowed_with_r1(self) -> None:
        # r1 ~ 9.9e15, vl = r1 + 100 => r1 + ANY r_i > vl!
        sv = (
            99_000_007,
            100_000_007,
            40_000_003,
            40_000_009,
            35_000_003,
            35_000_023,
            30_000_001,
            30_000_017,
        )
        r1 = sv[0] * sv[1]
        r2 = sv[2] * sv[3]
        r3 = sv[4] * sv[5]
        r4 = sv[6] * sv[7]
        vl = r1 + 100
        assert r1 + r4 > vl
        t_val = r1 - r2 - r3 - r4
        assert 1 < t_val < vl

        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=46)
        puzzle = _make_puzzle("ksum_pmmm_tight", sv, (t_val,), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="ksum_mitm",
            rounds=1,
            s_cap=4096,
            k_residues=8,
            time_per_puzzle=8.0,
            seed=42,
            extra_args=("--no-beam", "--no-locked"),
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) <= 7, f"Expected <= 7 ops for (+ - - -) tight vl, got {len(opt)}: {opt}"

    def test_plus_plus_minus_signed_accumulator_order(self) -> None:
        # r1 ~ 6e15, r2 ~ 6e15, r3 ~ 8e15, vl = 1.0e16
        # r1 + r2 > vl, r1 < r3, r2 < r3 => ONLY valid via r2 - (r3 - r1)!
        sv = (
            77_000_017,
            78_000_001,
            77_000_029,
            78_000_011,
            89_000_009,
            90_000_011,
        )
        r1 = sv[0] * sv[1]
        r2 = sv[2] * sv[3]
        r3 = sv[4] * sv[5]
        vl = 10_000_000_000_000_000
        assert r1 + r2 > vl and r1 < r3 and r2 < r3
        t_val = r1 + r2 - r3
        assert 1 < t_val < vl

        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=46)
        puzzle = _make_puzzle("ksum_ppm_signed_acc", sv, (t_val,), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="ksum_mitm",
            rounds=1,
            s_cap=4096,
            k_residues=8,
            time_per_puzzle=8.0,
            seed=42,
            extra_args=("--no-beam", "--no-locked"),
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) <= 5, f"Expected <= 5 ops via signed-acc order, got {len(opt)}: {opt}"


class TestExactDivisionAndLockedUnfreezing:
    """Exact-Division Pre-Transform (T * d <= vl) and Locked-Target Batch Unfreezing."""

    def test_exact_division_pretransform_t_mul_7(self) -> None:
        sv = (
            7,
            200_000_003,
            200_000_033,
            200_000_039,
            200_000_051,
            200_000_069,
            200_000_081,
            1_000_003,
        )
        r1 = sv[1] * sv[2]
        r2 = sv[3] * sv[4]
        r3 = sv[5] * sv[6]
        base_x = r1 + r2 - r3
        # Pick v from sv so (base_x +- v) % 7 == 0 (all terms individually coprime to 7!)
        t_val = None
        vl = 0
        for v in sv[1:]:
            if v % 7 == 0:
                continue
            if (base_x + v) % 7 == 0:
                t_val = (base_x + v) // 7
                vl = (r1 + r2 + v) + 10000
                break
            if (base_x - v) % 7 == 0 and base_x > v:
                t_val = (base_x - v) // 7
                vl = (r1 + r2) + 10000
                break
        assert t_val is not None and 50 <= t_val.bit_length() <= 58

        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=46)
        puzzle = _make_puzzle("ksum_exact_div_7", sv, (t_val,), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="ksum_mitm",
            rounds=1,
            s_cap=4096,
            k_residues=8,
            time_per_puzzle=8.0,
            seed=42,
            extra_args=("--no-beam", "--no-locked"),
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        # r1(1) + r2(1) + r3(1) + 3 add/sub(3) + /7(1) = 7 ops!
        assert len(opt) <= 7, f"Expected <= 7 ops via T*7 pre-transform, got {len(opt)}: {opt}"

    def test_locked_target_batch_unfreezing(self) -> None:
        sv = (
            200_000_003,
            200_000_033,
            200_000_039,
            200_000_051,
            200_000_069,
            200_000_081,
            200_000_093,
            200_000_113,
        )
        r1 = sv[0] * sv[1]
        r2 = sv[2] * sv[3]
        r3 = sv[4] * sv[5]
        r4 = sv[6] * sv[7]
        t_locked = r1 + r2 + r3 - r4
        t_r1 = t_locked + sv[0]
        t_r2 = t_locked + sv[1]
        vl = (r1 + r2 + r3 + sv[1]) + 10000

        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, t_locked, reg_one=47, reg_acc=40)
        prog.append(["+", 40, 0, 41])
        prog.append(["+", 40, 1, 42])
        assert len(prog) >= 80

        puzzle = _make_puzzle("ksum_locked_batch", sv, (t_locked, t_r1, t_r2), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        opt_nolock = optimize_programs(
            [puzzle],
            [prog],
            engine="ksum_mitm",
            rounds=1,
            s_cap=4096,
            k_residues=8,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-locked", "--no-beam"),
        )[0]
        assert verify_program(puzzle, opt_nolock).valid
        assert len(opt_nolock) >= len(prog) - 5

        opt_lock = optimize_programs(
            [puzzle],
            [prog],
            engine="ksum_mitm",
            rounds=2,
            s_cap=4096,
            k_residues=8,
            time_per_puzzle=8.0,
            seed=42,
            extra_args=("--no-beam",),
        )[0]
        res = verify_program(puzzle, opt_lock)
        assert res.valid, res.error
        assert len(opt_lock) <= 10, (
            f"Expected locked-target unfreezing <= 10 ops, got {len(opt_lock)}: {opt_lock}"
        )


class TestRobustnessEdgeCasesAndCli:
    """Seed reproducibility, monotonicity, edge cases, 60-bit semiprime, and CLI integration."""

    def test_seed_reproducibility_and_strict_monotonicity(self) -> None:
        sv = (3_000_017, 3_000_029, 3_000_043, 3_000_047, 3_000_073, 3_000_077)
        t1 = sv[0] * sv[1] + sv[2] * sv[3] - sv[4] * sv[5]
        t2 = sv[0] * sv[2] + sv[1] * sv[4] + sv[3]
        puzzles = [_make_puzzle("ksum_repro", sv, (t1, t1 + sv[0], t2), value_limit=max(t1, t2) * 3)]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]

        run_a = optimize_programs(
            puzzles, in_progs, engine="ksum_mitm", rounds=2, s_cap=4096, k_residues=4,
            time_per_puzzle=6.0, seed=777,
        )
        run_b = optimize_programs(
            puzzles, in_progs, engine="ksum_mitm", rounds=2, s_cap=4096, k_residues=4,
            time_per_puzzle=6.0, seed=777,
        )
        assert run_a == run_b
        for p, old_p, new_p in zip(puzzles, in_progs, run_a):
            res = verify_program(p, new_p)
            assert res.valid and len(new_p) < len(old_p)

        # Real practice monotonicity check
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        real_p = [practice["practice_0001"], practice["practice_0004"]]
        ref_csv = REPO_ROOT / "runs/20261219_004433_cpp_massive_mitm/submission.csv"
        if ref_csv.exists():
            sub_map = load_submission_csv(ref_csv)
            real_in = [json.loads(sub_map[p.id]) for p in real_p]
        else:
            real_in = [base.solve(p) for p in real_p]

        opt = optimize_programs(
            real_p, real_in, engine="ksum_mitm", rounds=1, s_cap=16384, k_residues=2,
            time_per_puzzle=3.0, seed=42,
        )
        for p, old_p, new_p in zip(real_p, real_in, opt):
            res = verify_program(p, new_p)
            assert res.valid and len(new_p) <= len(old_p)

    def test_edge_cases_and_60bit_semiprime_non_stall(self) -> None:
        semi60 = 900_000_041 * 950_000_023
        puzzles = [
            _make_puzzle("ksum_vl_eq_max", (5, 11), (12345, 98765, 999983), value_limit=999983),
            _make_puzzle("ksum_missing_one_single", (7,), (1,), value_limit=7),
            _make_puzzle("ksum_missing_one_multi", (13, 29), (1, 100, 10007), value_limit=10007),
            _make_puzzle("ksum_single_target", (3, 11), (123456789,), value_limit=123456789),
            _make_puzzle("ksum_already_covered", (4, 15, 27), (4, 27), value_limit=27),
            _make_puzzle("ksum_small_regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
            _make_puzzle("ksum_60bit_semiprime", (3, 7, 11, 19), (semi60,), value_limit=semi60),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]
        in_progs[4] = [["+", 0, 1, 3]]
        for p, prog in zip(puzzles, in_progs):
            assert verify_program(p, prog).valid

        t0 = time.perf_counter()
        opt_progs = optimize_programs(
            puzzles, in_progs, engine="ksum_mitm", rounds=2, s_cap=8192, k_residues=2,
            time_per_puzzle=2.0, seed=42,
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 12.0, f"ksum_mitm stalled on edge cases ({elapsed:.2f}s)"

        for p, old_p, new_p in zip(puzzles, in_progs, opt_progs):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id}: {res.error}"
            assert len(new_p) <= len(old_p)
        assert opt_progs[4] == []

    def test_cli_engine_ksum_mitm_and_history_logging(self, tmp_path: Path) -> None:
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
            "--engine", "ksum_mitm",
            "--rounds", "1",
            "--s-cap", "8192",
            "--k-residues", "2",
            "--seed", "123",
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
        assert rep_out.valid and rep_best.valid
        assert rep_out.total_instructions < rep_in.total_instructions
        assert rep_best.total_instructions == rep_out.total_instructions

        history_path = runs_dir / "history.jsonl"
        assert history_path.exists()
        lines = [json.loads(ln) for ln in history_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 1
        assert lines[0]["solver"] == "cpp_ksum_mitm"
        assert lines[0]["seed"] == 123
        assert lines[0]["params"]["engine"] == "ksum_mitm"
        assert lines[0]["params"]["s_cap"] == 8192
        assert lines[0]["params"]["k_residues"] == 2
        assert "per_family" in lines[0]
