"""Unit and integration tests for Whole-DAG SA v3 (cpp_vdag_sa_v3)."""

from __future__ import annotations

import csv
import json
import subprocess
import time
from pathlib import Path

from src.merger import load_submission_csv
from src.optimize_sub import (
    VDAG_SA_V3_BINARY_PATH,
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
    prog.append(["+", reg_one, reg_one, reg_acc])  # 2
    if bits[1] == "1":
        prog.append(["+", reg_acc, reg_one, reg_acc])
    for b in bits[2:]:
        prog.append(["+", reg_acc, reg_acc, reg_acc])
        if b == "1":
            prog.append(["+", reg_acc, reg_one, reg_acc])


def _run_roundtrip_v3(
    puzzles: list[Puzzle],
    programs: list[list],
    *,
    seed: int = 42,
    force_stage25_only: bool = False,
) -> list[dict[str, object]]:
    lines = []
    for p, prog in zip(puzzles, programs):
        lines.append(
            json.dumps(
                {
                    "id": p.id,
                    "starting_values": list(p.starting_values),
                    "targets": list(p.targets),
                    "value_limit": p.value_limit,
                    "registers": p.registers,
                    "program": prog,
                },
                separators=(",", ":"),
            )
        )
    cmd = [str(VDAG_SA_V3_BINARY_PATH), "--test-roundtrip", "--seed", str(seed)]
    if force_stage25_only:
        cmd.append("--force-stage25-only")
    proc = subprocess.run(
        cmd,
        input="\n".join(lines) + "\n",
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=_build_subprocess_env(),
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"Roundtrip v3 failed: {proc.stderr}"
    return [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]


class TestR2TwoPointerMitm:
    """Explicit R2 op R2 +- R2 Two-Pointer MITM tests (5/6/7/8-op, additive, exact-div)."""

    def _run_r2_only(self, puzzle: Puzzle, prog: list[list[object]], r2_cap: int = 200000) -> list:
        """Isolate Batch Leaf-R2 Sweep + Move 7 ONLY (disabling Moves 1..6 and 8)."""
        return optimize_programs(
            [puzzle],
            [prog],
            engine="vdag_sa_v3",
            sa_iters=5,
            rounds=1,
            r2_cap=r2_cap,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=(
                "--no-move1",
                "--no-move2",
                "--no-move3",
                "--no-move4",
                "--no-move5",
                "--no-move6",
                "--no-move8",
            ),
        )[0]

    def test_r2_mitm_5op_x_mul_y_50bit(self) -> None:
        """5-op exact X * Y where X, Y are strictly in R2 (~26 bits each -> ~52-bit target)."""
        sv = (5003, 6007, 4001, 7001, 1009, 2017)
        x_val = sv[0] * sv[1] + sv[4]  # 30,054,030 (strictly 2 ops, in R2)
        y_val = sv[2] * sv[3] + sv[5]  # 28,013,018 (strictly 2 ops, in R2)
        t_val = x_val * y_val          # ~50 bits!
        assert t_val.bit_length() >= 49

        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=46)
        puzzle = _make_puzzle("v3_r2_5op_mul", sv, (t_val,), value_limit=t_val + 1000)
        assert verify_program(puzzle, prog).valid

        opt = self._run_r2_only(puzzle, prog)
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) <= 5, f"Expected 5-op R2*R2 hit, got {len(opt)}: {opt}"

    def test_r2_mitm_6op_x_mul_y_pm_v(self) -> None:
        """6-op X * Y +- V where X, Y in R2 and V in starting_values (~50-bit target)."""
        sv = (5009, 6011, 4003, 7013, 1013, 2027, 997)
        x_val = sv[0] * sv[1] + sv[4]
        y_val = sv[2] * sv[3] - sv[5]
        t_val = x_val * y_val + sv[6]
        assert t_val.bit_length() >= 49

        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=46)
        puzzle = _make_puzzle("v3_r2_6op_mul_v", sv, (t_val,), value_limit=t_val + 10000)
        assert verify_program(puzzle, prog).valid

        opt = self._run_r2_only(puzzle, prog)
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) <= 6, f"Expected 6-op R2*R2 + V hit, got {len(opt)}: {opt}"

    def test_r2_mitm_7op_x_mul_y_pm_r1(self) -> None:
        """7-op X * Y - R1 where X, Y in R2 and R1 in R1 (~51-bit target)."""
        sv = (6007, 7001, 5003, 8009, 1009, 2017, 311, 613)
        x_val = sv[0] * sv[1] + sv[4]   # ~26 bits (R2)
        y_val = sv[2] * sv[3] + sv[5]   # ~26 bits (R2)
        r1_val = sv[6] * sv[7]          # 190,643 (R1, < X)
        t_val = x_val * y_val - r1_val  # ~51 bits!
        assert 50 <= t_val.bit_length() <= 53

        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=46)
        puzzle = _make_puzzle("v3_r2_7op_mul_r1", sv, (t_val,), value_limit=x_val * y_val + 1000)
        assert verify_program(puzzle, prog).valid

        opt = self._run_r2_only(puzzle, prog)
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) <= 7, f"Expected 7-op R2*R2 - R1 hit, got {len(opt)}: {opt}"

    def test_r2_mitm_8op_x_mul_y_pm_r2_52bit(self) -> None:
        """8-op X * Y + Z on a 50-55 bit target where X, Y, Z are ALL strictly in R2!"""
        sv = (8191, 9001, 7919, 8887, 313, 521, 101, 211)
        x_val = sv[0] * sv[1] + sv[4]   # 73,727,504 (~27 bits, R2)
        y_val = sv[2] * sv[3] + sv[5]   # 70,376,674 (~27 bits, R2)
        z_val = sv[6] * sv[7] + sv[4]   # 21,624     (~15 bits, strictly R2, < X)
        t_val = x_val * y_val + z_val   # ~53 bits!
        assert 50 <= t_val.bit_length() <= 55

        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=46)
        assert len(prog) >= 65
        puzzle = _make_puzzle("v3_r2_8op_53bit", sv, (t_val,), value_limit=t_val + 10000)
        assert verify_program(puzzle, prog).valid

        opt = self._run_r2_only(puzzle, prog)
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) <= 8, f"Expected 8-op R2*R2 + R2 hit on 53-bit target, got {len(opt)}: {opt}"

    def test_r2_mitm_additive_x_add_y_pm_r2(self) -> None:
        """Additive Two-Pointer: X + Y - Z where X, Y, Z are ALL in R2 (<= 8 ops)."""
        sv = (10007, 20011, 30013, 15013, 25013, 35023, 401, 709)
        # X = sv[0]*sv[1]*sv[2] (~43 bits, 2 ops in R2)
        # Y = sv[3]*sv[4]*sv[5] (~44 bits, 2 ops in R2)
        # Z = sv[6]*sv[7] + sv[0] (~19 bits, 2 ops in R2)
        x_val = (sv[0] * sv[1]) * sv[2]
        y_val = (sv[3] * sv[4]) * sv[5]
        z_val = (sv[6] * sv[7]) + sv[0]
        t_val = x_val + y_val - z_val
        assert t_val.bit_length() >= 43

        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=46)
        puzzle = _make_puzzle("v3_r2_add_r2", sv, (t_val,), value_limit=x_val + y_val + 1000)
        assert verify_program(puzzle, prog).valid

        opt = self._run_r2_only(puzzle, prog)
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) <= 8, f"Expected additive R2+R2-R2 in <=8 ops, got {len(opt)}: {opt}"

    def test_r2_mitm_exact_division_pre_transform_td_eq_xy_pm_r1(self) -> None:
        """Exact-Division Pre-Transform: T * d = X * Y + R1 <= vl (d in V_avail, 2 <= d <= 16)."""
        d = 7
        # Pick primes so (X * Y + R1) % 7 == 0:
        sv = (d, 5003, 6007, 4001, 7001, 1009, 2017, 307)
        x_val = sv[1] * sv[2] + sv[5]  # in R2
        y_val = sv[3] * sv[4] + sv[6]  # in R2
        # Pick r1_val = sv[7] * sv[1] or adjust so (x_val * y_val + r1_val) % 7 == 0
        # Let's pick a clean pair from sv whose product has the exact needed residue mod 7!
        need = (-x_val * y_val) % d
        r1_val = None
        for i in range(1, len(sv)):
            for j in range(i, len(sv)):
                cand = sv[i] * sv[j]
                if cand % d == need and cand < x_val:
                    r1_val = cand
                    break
            if r1_val is not None:
                break
        assert r1_val is not None
        x_total = x_val * y_val + r1_val
        assert x_total % d == 0
        t_val = x_total // d
        assert t_val.bit_length() >= 47

        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=46)
        puzzle = _make_puzzle("v3_r2_exact_div", sv, (t_val,), value_limit=x_total + 1000)
        assert verify_program(puzzle, prog).valid

        opt = self._run_r2_only(puzzle, prog)
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) <= 8, (
            f"Expected Exact-Div R2 MITM T*7 = R2*R2 + R1 in <=8 ops, got {len(opt)}: {opt}"
        )


class TestStage25SqueezeAndNewMoves:
    def test_stage25_bottleneck_live_range_squeezing_52_to_48_zero_spill(self) -> None:
        """Stage 2.5 Stress Test: a 48-reg DAG with chronological peak_live in [50, 54]
        is squeezed down to peak_live <= 48 with 0 spills and passes src/verifier.py!
        """
        sv = (2, 3, 1000)
        prog: list[list[object]] = []
        targets: list[int] = []

        # Step 1: Build 40 distinct base nodes b_0..b_39 in regs 3..42 (values 1003, 1005, ..., 1081).
        prog.append(["+", 2, 1, 3])  # b_0 = 1003 in reg 3 (reg 2 = 1000 is now dead)
        b_vals = [1003]
        for k in range(1, 40):
            prog.append(["+", 3 + k - 1, 0, 3 + k])  # b_k = b_{k-1} + 2
            b_vals.append(b_vals[-1] + 2)

        # Step 2: Build 10 distinct nodes c_j = b_39 + b_j (values 2084..2102) into reg 43
        # and emit first target T1_j = c_j * 3 (values 6252..6306) into reg 44 (45 regs used!).
        c_vals: list[int] = []
        for j in range(10):
            c_v = b_vals[39] + b_vals[j]
            c_vals.append(c_v)
            prog.append(["+", 42, 3 + j, 43])   # c_j
            prog.append(["*", 43, 1, 44])       # T1_j = c_j * 3
            targets.append(c_v * 3)

        # Step 3: Emit targets TB_k = b_k * 3 (values 3009..3243) for k = 0..39 (all 40 b_k live!)
        for k in range(40):
            prog.append(["*", 3 + k, 1, 45])
            targets.append(b_vals[k] * 3)

        # Step 4: Recompute c_j = b_39 + b_j into reg 43 and emit T2_j = c_j * 2 (4168..4204) into reg 46.
        # Once lifted with dedup=true, c_0..c_9 are defined in Step 2 and kept live until Step 4,
        # forcing chronological peak_live = 2 (sv 2,3) + 40 (b_0..b_39) + 10 (c_0..c_9) + 1 = 53!
        for j in range(10):
            prog.append(["+", 42, 3 + j, 43])
            prog.append(["*", 43, 0, 46])
            targets.append(c_vals[j] * 2)

        puzzle = _make_puzzle(
            "v3_squeeze_52_to_48",
            sv,
            tuple(sorted(set(targets))),
            value_limit=10000,
            registers=48,
        )
        assert verify_program(puzzle, prog).valid

        # Force Stage 2.5 directly from the peak_live=53 chronological order!
        recs_sq = _run_roundtrip_v3([puzzle], [prog], seed=42, force_stage25_only=True)
        assert len(recs_sq) == 1
        r = recs_sq[0]
        assert r["valid"] is True
        assert 50 <= int(r["pre_squeeze_peak"]) <= 54, (
            f"Expected pre_squeeze_peak in [50, 54], got {r['pre_squeeze_peak']}"
        )
        assert int(r["peak_live"]) <= 48, f"Expected squeezed peak_live <= 48, got {r['peak_live']}"
        assert r["used_squeeze"] is True
        assert r["used_spill"] is False
        ver = verify_program(puzzle, r["program"])
        assert ver.valid, ver.error
        # Deduped DAG has 0 recomputations, strictly shorter than input program (which recomputed c_0..c_9)!
        assert len(r["program"]) < len(prog)

        # Also check full end-to-end schedule_dag_to_48 passes with 0 spills!
        recs_full = _run_roundtrip_v3([puzzle], [prog], seed=42, force_stage25_only=False)
        rf = recs_full[0]
        assert rf["valid"] is True
        assert rf["used_spill"] is False
        assert int(rf["peak_live"]) <= 48
        assert verify_program(puzzle, rf["program"]).valid

    def test_move7_batch_heavy_target_r2_ruin_and_repair(self) -> None:
        """Move 7 (Batch Heavy-Target R2 Ruin): builds R2(D_base) ONCE and repairs 4 heavy
        50-bit targets in one batch (disabling Moves 1..6, 8, and initial Batch Leaf-R2 Sweep!).
        """
        sv = (5003, 6007, 4001, 7001, 1009, 2017, 307, 613)
        x1 = sv[0] * sv[1] + sv[4]
        y1 = sv[2] * sv[3] + sv[5]
        x2 = sv[0] * sv[2] + sv[6]
        y2 = sv[1] * sv[3] + sv[7]
        t_list = [
            x1 * y1 + sv[6],
            x1 * y1 - sv[7],
            x2 * y2 + sv[4],
            x2 * y2 - sv[5],
        ]
        prog: list[list[object]] = [["/", 0, 0, 47]]
        for idx, tv in enumerate(t_list):
            _append_binary_chain(prog, tv, reg_one=47, reg_acc=40 + idx)
        assert len(prog) >= 200

        puzzle = _make_puzzle(
            "v3_move7_batch_4tgts",
            sv,
            tuple(t_list),
            value_limit=max(t_list) + 100000,
        )
        assert verify_program(puzzle, prog).valid

        # Isolate Move 7 ONLY (disable Moves 1..6, 8, AND Phase 0B batch_r2)!
        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="vdag_sa_v3",
            sa_iters=8,
            rounds=1,
            r2_cap=200000,
            time_per_puzzle=8.0,
            seed=42,
            extra_args=(
                "--no-batch-r2",
                "--no-move1",
                "--no-move2",
                "--no-move3",
                "--no-move4",
                "--no-move5",
                "--no-move6",
                "--no-move8",
            ),
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        # 4 targets sharing (x1*y1) and (x2*y2) -> <= 14 ops total (vs >= 200 ops input)!
        assert len(opt) <= 16, f"Expected Move 7 batch R2 repair <= 16 ops, got {len(opt)}: {opt}"

    def test_move8_shared_node_value_perturbation(self) -> None:
        """Move 8 (Shared-Node Value Perturbation): a non-target shared node u (fanout=3)
        is perturbed to an algebraic/nearby R1 hub u' = gcd(T1, T2, T3), saving >= 3 ops!
        """
        # sv = (100, 103, 7, 11, 13, 17):
        # Better shared hub u' = 100 * 103 = 10,300 (1 op in R1(D_base)!)
        # Targets: T1 = 10,300 * 7 = 72,100; T2 = 10,300 * 11 = 113,300; T3 = 10,300 * 13 = 133,900
        # Optimal via u' = 10,300: 1 + 3 = 4 ops!
        # Suboptimal input builds wrong shared node u = 103 * 17 = 1,751? No, use a bloated
        # nearby shared node u = 10,400 = (103 + 1) * 100? Even cleaner:
        # u = 100 * 103 + 100 = 10,400 (2 ops, shared fanout=3):
        #   T1 = u * 7 - 700 (needs 700 = 100*7 -> extra ops!) -> 2 + 2*3 = 8 ops!
        # Perturbing u=10,400 -> u'=10,300 (in R1(D_base) AND gcd(T1,T2,T3)!) drops 8 -> 4 ops!
        sv = (100, 103, 7, 11, 13)
        t1 = 10300 * 7   # 72,100
        t2 = 10300 * 11  # 113,300
        t3 = 10300 * 13  # 133,900

        # Suboptimal valid program using shared non-target node u = 10,400 (fanout = 3):
        prog = [
            ["*", 0, 1, 10],   # 10,300? Wait: avoid putting 10,300 in DAG! Build u = 10,400 cleanly:
        ]
        # Let sv = (100, 103, 104, 7, 11, 13):
        # u = 100 * 104 = 10,400 (1 op, non-target, fanout=3!)
        #   c1 = 100 * 7 = 700   -> m1 = u * 7 = 72,800   -> T1 = m1 - c1 = 72,100
        #   c2 = 100 * 11 = 1100 -> m2 = u * 11 = 114,400 -> T2 = m2 - c2 = 113,300
        #   c3 = 100 * 13 = 1300 -> m3 = u * 13 = 135,200 -> T3 = m3 - c3 = 133,900
        # Total = 10 ops! Notice u = 10,400 is 1 op (cannot be shortened by itself!), fanout = 3,
        # and T1, T2, T3 are all affected by u. Perturbing u=10,400 -> u'=10,300=100*103 (in R1!)
        # drops 10 -> 4 ops!
        sv = (100, 103, 104, 7, 11, 13)
        prog = [
            ["*", 0, 2, 10],   # u = 100 * 104 = 10,400 (fanout = 3!)
            ["*", 0, 3, 11],   # 700
            ["*", 10, 3, 12],  # 72,800
            ["-", 12, 11, 13], # T1 = 72,100
            ["*", 0, 4, 14],   # 1,100
            ["*", 10, 4, 15],  # 114,400
            ["-", 15, 14, 16], # T2 = 113,300
            ["*", 0, 5, 17],   # 1,300
            ["*", 10, 5, 18],  # 135,200
            ["-", 18, 17, 19], # T3 = 133,900
        ]
        puzzle = _make_puzzle("v3_move8_perturb", sv, (t1, t2, t3), value_limit=500000)
        assert verify_program(puzzle, prog).valid

        # Isolate Move 8 ONLY!
        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="vdag_sa_v3",
            sa_iters=15,
            rounds=1,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=(
                "--no-batch-r2",
                "--no-move1",
                "--no-move2",
                "--no-move3",
                "--no-move4",
                "--no-move5",
                "--no-move6",
                "--no-move7",
            ),
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) == 4, f"Expected Move 8 perturbation 10 -> 4 ops, got {len(opt)}: {opt}"


class TestV3ReproMonotonicityEdgeCasesAndCli:
    def test_seed_reproducibility_and_strict_monotonicity(self) -> None:
        """Identical --seed yields bit-for-bit identical output; output length <= input_len."""
        puzzles = [
            _make_puzzle(
                "v3_repro_1",
                (3, 5, 11),
                (1003, 1019, 2027, 3041, 5059, 7079),
                value_limit=100000,
            ),
            _make_puzzle(
                "v3_repro_2",
                (2, 7, 13, 19),
                (5003, 10007, 15013, 25031, 40063),
                value_limit=200000,
            ),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]

        run_a = optimize_programs(
            puzzles,
            in_progs,
            engine="vdag_sa_v3",
            sa_iters=50,
            beam_w=350,
            r2_cap=100000,
            time_per_puzzle=10.0,
            seed=777,
        )
        run_b = optimize_programs(
            puzzles,
            in_progs,
            engine="vdag_sa_v3",
            sa_iters=50,
            beam_w=350,
            r2_cap=100000,
            time_per_puzzle=10.0,
            seed=777,
        )
        assert run_a == run_b, "Same --seed must produce bit-for-bit identical output!"
        for p, old_p, new_p in zip(puzzles, in_progs, run_a):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) < len(old_p), f"Expected strict improvement on {p.id}"

        # Real practice monotonicity check
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        real_p = [practice["practice_0001"], practice["practice_0004"]]
        cpsat_best = REPO_ROOT / "runs/20261218_044800_cpsat_recombiner/submission.csv"
        if cpsat_best.exists():
            sub_map = load_submission_csv(cpsat_best)
            real_in = [json.loads(sub_map[p.id]) for p in real_p]
        else:
            real_in = [base.solve(p) for p in real_p]

        opt = optimize_programs(
            real_p,
            real_in,
            engine="vdag_sa_v3",
            sa_iters=60,
            r2_cap=200000,
            time_per_puzzle=3.0,
            seed=42,
        )
        for p, old_p, new_p in zip(real_p, real_in, opt):
            r = verify_program(p, new_p)
            assert r.valid and len(new_p) <= len(old_p)

    def test_edge_cases_and_60bit_semiprime_non_stall(self) -> None:
        """Edge cases: value_limit==max(targets), missing 1, 1-target, already-covered, 4-reg, 60-bit semiprime."""
        p1 = 900_000_041
        p2 = 950_000_023
        semi60 = p1 * p2

        puzzles = [
            _make_puzzle("v3_vl_eq_max", (5, 11), (12345, 98765, 999983), value_limit=999983),
            _make_puzzle("v3_missing_one_single", (7,), (1,), value_limit=7),
            _make_puzzle("v3_missing_one_multi", (13, 29), (1, 100, 10007), value_limit=10007),
            _make_puzzle("v3_single_target", (3, 11), (123456789,), value_limit=123456789),
            _make_puzzle("v3_already_covered", (4, 15, 27), (4, 27), value_limit=27),
            _make_puzzle("v3_small_regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
            _make_puzzle("v3_60bit_semiprime", (3, 7, 11, 19), (semi60,), value_limit=semi60),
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
            engine="vdag_sa_v3",
            sa_iters=40,
            r2_cap=100000,
            time_per_puzzle=2.0,
            seed=42,
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 18.0, f"vdag_sa_v3 stalled on edge cases / 60-bit semiprime ({elapsed:.2f}s)"

        for p, old_p, new_p in zip(puzzles, in_progs, opt_progs):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"{p.id} grew: {len(old_p)} -> {len(new_p)}"
        assert opt_progs[4] == []

    def test_cli_engine_vdag_sa_v3_r2_cap_seed_and_history_logging(self, tmp_path: Path) -> None:
        """Verify optimize_sub.py CLI --engine vdag_sa_v3 --r2-cap --sa-iters --seed and history.jsonl."""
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
            "--engine", "vdag_sa_v3",
            "--sa-iters", "40",
            "--r2-cap", "120000",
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
        assert lines[0]["solver"] == "cpp_vdag_sa_v3"
        assert lines[0]["seed"] == 91
        assert lines[0]["params"]["engine"] == "vdag_sa_v3"
        assert lines[0]["params"]["sa_iters"] == 40
        assert lines[0]["params"]["r2_cap"] == 120000
        assert "per_family" in lines[0]
