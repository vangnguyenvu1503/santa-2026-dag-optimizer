"""Unit and integration tests for Shared-Memory Parallel Massive-MITM Optimizer (cpp_massive_mitm)."""

from __future__ import annotations

import csv
import json
import subprocess
import time
from pathlib import Path

from src.merger import load_submission_csv
from src.optimize_sub import (
    MASSIVE_MITM_BINARY_PATH,
    _build_subprocess_env,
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


def _run_roundtrip_info(puzzle: Puzzle, prog: list[list[object]]) -> dict:
    payload = json.dumps(
        {
            "id": puzzle.id,
            "starting_values": list(puzzle.starting_values),
            "targets": list(puzzle.targets),
            "value_limit": puzzle.value_limit,
            "registers": puzzle.registers,
            "program": prog,
        },
        separators=(",", ":"),
    )
    proc = subprocess.run(
        [str(MASSIVE_MITM_BINARY_PATH), "--test-roundtrip", "--seed", "42"],
        input=payload + "\n",
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=_build_subprocess_env(),
        timeout=30.0,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def _build_pinned_48reg_barrier_dag(
    sv: tuple[int, ...],
) -> tuple[list[list[object]], list[int]]:
    """Build a mathematically guaranteed peak_live == 48 barrier program where all 8 sv remain
    unmodified in regs 0..7 at the end of P_base (so all 8 sv are guaranteed present in V_45!).
    """
    assert len(sv) == 8
    prog: list[list[object]] = []
    targets: list[int] = []

    # Straddling node u_straddle = sv[0] + sv[1] in reg 46
    u_straddle = sv[0] + sv[1]
    prog.append(["+", 0, 1, 46])

    # 38 distinct wall nodes L_0..L_37 in regs 8..45
    wall_vals: list[int] = []
    for k in range(38):
        reg_d = 8 + k
        if k == 0:
            val = sv[2] + sv[3]
            prog.append(["+", 2, 3, reg_d])
        else:
            s_idx = (k + 2) % 8
            val = wall_vals[-1] + sv[s_idx]
            prog.append(["+", reg_d - 1, s_idx, reg_d])
        wall_vals.append(val)

    # Barrier accumulator B in reg 47: live at final step = 8(sv) + 38(wall) + 1(u_straddle) + 1(B) = 48!
    b_val = u_straddle + wall_vals[0]
    prog.append(["+", 46, 8, 47])
    for k in range(1, 38):
        b_val += wall_vals[k]
        prog.append(["+", 47, 8 + k, 47])

    # Consume all 38 wall nodes after B_37 (overwrite in place in regs 8..45)
    for k in range(38):
        reg_k = 8 + k
        prog.append(["+", 47, reg_k, reg_k])
        targets.append(b_val + wall_vals[k])

    # Consume all 8 sv after B_37 (into regs 8..15, keeping sv in regs 0..7 untouched!)
    for j in range(8):
        prog.append(["+", 47, j, 8 + j])
        targets.append(b_val + sv[j])

    # Consume u_straddle after B_37
    prog.append(["+", 47, 46, 46])
    targets.append(b_val + u_straddle)

    return prog, targets


class TestEngine1MassiveLowPressureR2:
    """Engine 1: Massive Low-Pressure Value-DAG R2 = R1 op V_lp (5-op, 6-op, 7-op on 55-58 bit targets)."""

    def test_5op_6op_7op_r2_op_r2_57bit_targets(self) -> None:
        sv = (20011, 20021, 20023, 20029, 1009, 1013, 307, 311)
        # a, b are strictly R2 (2 ops each, ~29 bits); prod = a * b is ~57 bits (5 ops!)
        a = sv[0] * sv[1] + sv[6]
        b = sv[2] * sv[3] - sv[7]
        prod = a * b
        e_v = sv[4]
        e_r1 = sv[4] * sv[5]

        cases = [
            ("5op_r2_mul_r2", prod, 5, prod + 10000),
            ("6op_r2_mul_r2_plus_v", prod + e_v, 6, prod + e_v + 10000),
            ("7op_r2_mul_r2_minus_r1", prod - e_r1, 7, prod + 10000),
        ]
        for name, t_val, max_ops, vl in cases:
            assert 55 <= t_val.bit_length() <= 58, f"{name} bitlen={t_val.bit_length()}"
            prog: list[list[object]] = [["/", 0, 0, 47]]
            _append_binary_chain(prog, t_val, reg_one=47, reg_acc=46)
            assert len(prog) > 80
            puzzle = _make_puzzle(f"mm_e1_{name}", sv, (t_val,), value_limit=vl)
            assert verify_program(puzzle, prog).valid

            opt = optimize_programs(
                [puzzle],
                [prog],
                engine="massive_mitm",
                rounds=0,
                r2_massive_cap=1000000,
                r3_massive_cap=200000,
                time_per_puzzle=8.0,
                seed=42,
                extra_args=("--no-engine2", "--no-beam"),
            )[0]
            res = verify_program(puzzle, opt)
            assert res.valid, f"{name}: {res.error}"
            assert len(opt) <= max_ops, (
                f"{name}: expected <= {max_ops} ops via Engine 1, got {len(opt)}: {opt}"
            )


class TestEngine2ZeroSpill45RegR3:
    """Engine 2: Zero-Spill 45-Reg Massive R3 (6/7/8/9-op on peak_live == 48 55-60 bit targets)."""

    def test_6op_7op_8op_9op_zero_spill_on_peak_live_48_58bit(self) -> None:
        sv = (131, 137, 139, 149, 257, 263, 269, 271)
        prog_base, targets_base = _build_pinned_48reg_barrier_dag(sv)
        vl_pin = max(targets_base) * 4 + 10000
        puzzle_pin = _make_puzzle(
            "mm_e2_peak48_check", sv, tuple(targets_base), value_limit=vl_pin, registers=48
        )
        assert verify_program(puzzle_pin, prog_base).valid
        rt = _run_roundtrip_info(puzzle_pin, prog_base)
        assert rt["valid"] and rt["peak_live"] == 48, f"Expected peak_live == 48, got {rt}"

        # Construct strictly 55-60 bit targets from sv[0..7] (guaranteed in V_45!):
        r2_a = (sv[5] * sv[6]) * sv[7]                  # 25b, strictly R2 = 2 ops
        r3_big = ((sv[4] * sv[5]) * sv[6]) * sv[7]      # 33b, strictly R3 = 3 ops
        t_6op = r2_a * r3_big                           # 57b, 6-op R2 * R3!

        r3_1 = ((sv[0] * sv[1]) * sv[2]) * sv[3]        # 29b, strictly R3 = 3 ops
        r3_2 = ((sv[1] * sv[2]) * sv[3]) * sv[4]        # 30b, strictly R3 = 3 ops
        prod_r3 = r3_1 * r3_2                           # 58b, 7-op R3 * R3!
        t_7op = prod_r3
        t_8op = prod_r3 + sv[7]                         # 58b, 8-op (R3 * R3) + V_45!
        t_9op = prod_r3 - (sv[5] * sv[7])               # 58b, 9-op (R3 * R3) - R1(V_45)!

        cases = [
            ("6op_r2_mul_r3", t_6op, 6, t_6op + 10000),
            ("7op_r3_mul_r3", t_7op, 7, t_7op + 10000),
            ("8op_r3_mul_r3_plus_v45", t_8op, 8, t_8op + 10000),
            ("9op_r3_mul_r3_minus_r1", t_9op, 9, prod_r3 + 10000),
        ]
        for name, t_val, max_extra_ops, vl in cases:
            assert 55 <= t_val.bit_length() <= 60, f"{name} bitlen={t_val.bit_length()}"
            prog = [list(ins) for ins in prog_base]
            prog.append(["/", 0, 0, 45])
            _append_binary_chain(prog, t_val, reg_one=45, reg_acc=44)
            puzzle = _make_puzzle(
                f"mm_e2_{name}",
                sv,
                tuple(targets_base) + (t_val,),
                value_limit=vl,
                registers=48,
            )
            assert verify_program(puzzle, prog).valid

            opt = optimize_programs(
                [puzzle],
                [prog],
                engine="massive_mitm",
                rounds=0,
                r2_massive_cap=100000,
                r3_massive_cap=24000000,
                time_per_puzzle=12.0,
                seed=42,
                extra_args=("--no-engine1", "--no-beam"),
            )[0]
            res = verify_program(puzzle, opt)
            assert res.valid, f"{name}: {res.error}"
            assert len(opt) <= len(prog_base) + max_extra_ops, (
                f"{name}: expected <= {len(prog_base) + max_extra_ops} ops (0-spill Engine 2), "
                f"got {len(opt)} (base={len(prog_base)}, orig={len(prog)})"
            )


class TestExactDivisionAndLockedUnfreezing:
    """Exact-Division Pre-Transform (T * d <= vl) and Locked-Target Batch Unfreezing."""

    def test_exact_division_pretransform_t_mul_d(self) -> None:
        # d = 7 in sv; X = a * b + v == T * 7 with 7 not dividing a, b, or v!
        sv = (7, 20011, 20021, 20023, 20029, 307, 311, 1009)
        a = sv[1] * sv[2] + sv[5]  # R2
        b = sv[3] * sv[4] - sv[6]  # R2
        # Pick v from sv so (a * b + v) % 7 == 0 (or a * b - v)
        prod = a * b
        rem = prod % 7
        t_val = None
        for v in sv[1:]:
            if v % 7 == 0:
                continue
            if (prod + v) % 7 == 0:
                t_val = (prod + v) // 7
                vl = prod + v + 10000
                break
            if (prod - v) % 7 == 0:
                t_val = (prod - v) // 7
                vl = prod + 10000
                break
        assert t_val is not None
        assert 53 <= t_val.bit_length() <= 58

        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=46)
        assert len(prog) > 75
        puzzle = _make_puzzle("mm_exact_div_7", sv, (t_val,), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="massive_mitm",
            rounds=0,
            r2_massive_cap=1500000,
            r3_massive_cap=200000,
            time_per_puzzle=8.0,
            seed=42,
            extra_args=("--no-engine2", "--no-beam"),
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        # 5 ops (R2 * R2) + 1 op (+- v) + 1 op (/ 7) = 7 ops!
        assert len(opt) <= 7, f"Expected <= 7 ops via T*7 exact-div pre-transform, got {len(opt)}: {opt}"

    def test_locked_target_batch_unfreezing(self) -> None:
        """T_locked is locked (excl == 0) because two readers T_r1, T_r2 depend on it.
        Round 0 alone cannot touch T_locked; Round 1 (Locked-Target Batch Ruin) unfreezes
        {T_locked, T_r1, T_r2} together and cuts >= 50 ops!
        """
        sv = (20011, 20021, 20023, 20029, 307, 311)
        a = sv[0] * sv[1] + sv[4]   # R2 (~29b)
        b = sv[2] * sv[3] - sv[5]   # R2 (~29b)
        t_locked = a * b            # 57b (5-op R2 * R2!)
        t_r1 = t_locked + sv[4]
        t_r2 = t_locked + sv[5]
        vl = t_r2 + 10000

        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, t_locked, reg_one=47, reg_acc=40)
        # Downstream readers locking t_locked (making t_locked excl == 0!)
        prog.append(["+", 40, 4, 41])
        prog.append(["+", 40, 5, 42])
        assert len(prog) >= 80

        puzzle = _make_puzzle("mm_locked_batch", sv, (t_locked, t_r1, t_r2), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        # Round 0 only (locked target cannot be touched!)
        opt_r0 = optimize_programs(
            [puzzle],
            [prog],
            engine="massive_mitm",
            rounds=0,
            r2_massive_cap=1000000,
            r3_massive_cap=200000,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-engine2",),
        )[0]
        assert verify_program(puzzle, opt_r0).valid
        assert len(opt_r0) >= len(prog) - 5, "Round 0 should not unfreeze locked target"

        # With Round 1 (Locked-Target Batch Ruin): unfreezes & collapses from 85+ -> <= 7 ops!
        opt_r1 = optimize_programs(
            [puzzle],
            [prog],
            engine="massive_mitm",
            rounds=2,
            r2_massive_cap=1000000,
            r3_massive_cap=200000,
            time_per_puzzle=8.0,
            seed=42,
            extra_args=("--no-engine2",),
        )[0]
        res = verify_program(puzzle, opt_r1)
        assert res.valid, res.error
        assert len(opt_r1) <= 10, (
            f"Expected Locked-Target Batch Unfreezing to collapse <= 10 ops, got {len(opt_r1)}"
        )
        assert len(opt_r1) <= len(prog) - 70


class TestRobustnessEdgeCasesAndCli:
    """Seed reproducibility, monotonicity, edge cases, 60-bit semiprime, and CLI integration."""

    def test_seed_reproducibility_and_strict_monotonicity(self) -> None:
        sv = (311, 313, 1009, 1013, 2003, 2011)
        t1 = (sv[0] * sv[1] + sv[2]) * (sv[3] * sv[4] - sv[5])
        t2 = (sv[0] * sv[2] + sv[3]) * (sv[1] * sv[5] + sv[4])
        puzzles = [
            _make_puzzle("mm_repro_1", sv, (t1, t1 + sv[0], t2), value_limit=max(t1, t2) * 2),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]

        run_a = optimize_programs(
            puzzles,
            in_progs,
            engine="massive_mitm",
            rounds=2,
            r2_massive_cap=500000,
            r3_massive_cap=500000,
            time_per_puzzle=10.0,
            seed=777,
        )
        run_b = optimize_programs(
            puzzles,
            in_progs,
            engine="massive_mitm",
            rounds=2,
            r2_massive_cap=500000,
            r3_massive_cap=500000,
            time_per_puzzle=10.0,
            seed=777,
        )
        assert run_a == run_b, "Same --seed must produce bit-for-bit identical output!"
        for p, old_p, new_p in zip(puzzles, in_progs, run_a):
            res = verify_program(p, new_p)
            assert res.valid, res.error
            assert len(new_p) < len(old_p)

        # Real practice monotonicity check
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        real_p = [practice["practice_0001"], practice["practice_0004"]]
        v5_best = REPO_ROOT / "runs/20261218_145858_cpp_vdag_sa_v5/submission.csv"
        if v5_best.exists():
            sub_map = load_submission_csv(v5_best)
            real_in = [json.loads(sub_map[p.id]) for p in real_p]
        else:
            real_in = [base.solve(p) for p in real_p]

        opt = optimize_programs(
            real_p,
            real_in,
            engine="massive_mitm",
            rounds=1,
            r2_massive_cap=500000,
            r3_massive_cap=500000,
            time_per_puzzle=3.0,
            seed=42,
        )
        for p, old_p, new_p in zip(real_p, real_in, opt):
            r = verify_program(p, new_p)
            assert r.valid and len(new_p) <= len(old_p)

    def test_edge_cases_and_60bit_semiprime_non_stall(self) -> None:
        p1 = 900_000_041
        p2 = 950_000_023
        semi60 = p1 * p2

        puzzles = [
            _make_puzzle("mm_vl_eq_max", (5, 11), (12345, 98765, 999983), value_limit=999983),
            _make_puzzle("mm_missing_one_single", (7,), (1,), value_limit=7),
            _make_puzzle("mm_missing_one_multi", (13, 29), (1, 100, 10007), value_limit=10007),
            _make_puzzle("mm_single_target", (3, 11), (123456789,), value_limit=123456789),
            _make_puzzle("mm_already_covered", (4, 15, 27), (4, 27), value_limit=27),
            _make_puzzle("mm_small_regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
            _make_puzzle("mm_60bit_semiprime", (3, 7, 11, 19), (semi60,), value_limit=semi60),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]
        in_progs[4] = [["+", 0, 1, 3]]
        for p, prog in zip(puzzles, in_progs):
            assert verify_program(p, prog).valid

        t0 = time.perf_counter()
        opt_progs = optimize_programs(
            puzzles,
            in_progs,
            engine="massive_mitm",
            rounds=2,
            r2_massive_cap=400000,
            r3_massive_cap=400000,
            time_per_puzzle=2.0,
            seed=42,
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 12.0, f"massive_mitm stalled on edge cases / 60-bit semiprime ({elapsed:.2f}s)"

        for p, old_p, new_p in zip(puzzles, in_progs, opt_progs):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"{p.id} grew: {len(old_p)} -> {len(new_p)}"
        assert opt_progs[4] == []

    def test_cli_engine_massive_mitm_and_history_logging(self, tmp_path: Path) -> None:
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
            "--engine", "massive_mitm",
            "--rounds", "2",
            "--r2-massive-cap", "400000",
            "--r3-massive-cap", "400000",
            "--seed", "91",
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
        assert lines[0]["solver"] == "cpp_massive_mitm"
        assert lines[0]["seed"] == 91
        assert lines[0]["params"]["engine"] == "massive_mitm"
        assert lines[0]["params"]["r2_massive_cap"] == 400000
        assert lines[0]["params"]["r3_massive_cap"] == 400000
        assert "per_family" in lines[0]
