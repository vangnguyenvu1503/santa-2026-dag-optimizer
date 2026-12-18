"""Unit and integration tests for Whole-DAG SA v4 (cpp_vdag_sa_v4)."""

from __future__ import annotations

import csv
import json
import math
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
    prog.append(["+", reg_one, reg_one, reg_acc])  # 2
    if bits[1] == "1":
        prog.append(["+", reg_acc, reg_one, reg_acc])
    for b in bits[2:]:
        prog.append(["+", reg_acc, reg_acc, reg_acc])
        if b == "1":
            prog.append(["+", reg_acc, reg_one, reg_acc])


class TestUpgrade1UnrestrictedVModCongruence:
    """Upgrade 1: V_mod[d] 2-op unrestricted congruence (T +- v) / d where v >> d (large 45-bit v)."""

    def test_2op_unrestricted_congruence_large_v_gt_d(self) -> None:
        """All 3 forms (T - v)/d, (v - T)/d, (T + v)/d with 45-bit v >> 17-bit d,
        plus strict reduction where v < d congruence (--no-cong-v) fails!
        """
        sv = (10007, 10009, 10037, 29, 5003, 6007, 313, 319)
        n1 = sv[0] * sv[1]
        n2 = n1 * sv[2]
        v_big = n2 * sv[3]  # ~2.91e13 (45 bits!)
        assert 44 <= v_big.bit_length() <= 46

        d_med = sv[6] * sv[7]  # 99,847 (~17 bits; v_big >> d_med!)
        assert v_big > d_med * 100_000_000
        assert (v_big % d_med) not in sv

        q_val = sv[4] * sv[5]  # 30,053,021 (in R1, ~25 bits)
        q_sub = sv[4] * n1     # ~5e11 (in R1 since n1 in D_base)

        cases = [
            ("add", q_val * d_med + v_big, q_val * d_med + v_big + 1000),
            ("rsub", v_big - q_val * d_med, v_big + 1000),
            ("sub", q_sub * d_med - v_big, q_sub * d_med + 1000),
        ]
        iso_u1_args = (
            "--no-cong-r1",
            "--no-shift-factor",
            "--no-r1-mitm",
            "--no-batch-r2",
            "--no-move2",
            "--no-move3",
            "--no-move4",
            "--no-move5",
            "--no-move6",
            "--no-move7",
            "--no-move8",
        )
        for name, t_val, vl in cases:
            assert t_val > 0
            prog: list[list[object]] = [
                ["*", 0, 1, 10],   # n1
                ["*", 10, 2, 11],  # n2
                ["*", 11, 3, 12],  # v_big (45-bit target pinned in D_base!)
                ["*", 6, 7, 13],   # d_med (17-bit target pinned in D_base!)
                ["/", 0, 0, 47],   # 1
            ]
            _append_binary_chain(prog, t_val, reg_one=47, reg_acc=40)
            assert len(prog) >= 65
            puzzle = _make_puzzle(f"v4_u1_{name}", sv, (v_big, d_med, t_val), value_limit=vl)
            assert verify_program(puzzle, prog).valid

            opt_u1 = optimize_programs(
                [puzzle],
                [prog],
                engine="vdag_sa_v4",
                sa_iters=0,
                rounds=1,
                time_per_puzzle=5.0,
                seed=42,
                extra_args=iso_u1_args,
            )[0]
            res = verify_program(puzzle, opt_u1)
            assert res.valid, f"{name}: {res.error}"
            # 4 base ops + 3 congruence ops (q, q*d_med, +-v_big) = 7 ops!
            assert len(opt_u1) <= 7, f"{name}: expected <=7 ops, got {len(opt_u1)}: {opt_u1}"

        # Strict contrast proving Upgrade 1 beats --no-cong-v when v >> d in a chained reduction
        sv2 = (10007, 10009, 10037, 10039, 2003, 2011, 313, 317)
        c_n1 = sv2[0] * sv2[1]
        c_v2 = c_n1 * sv2[6]
        c_n2 = c_n1 * sv2[2]
        c_v1 = c_n2 * sv2[3]
        c_d1 = sv2[6] * sv2[7]
        c_d2 = sv2[7] * sv2[7]
        c_q0 = sv2[4] * sv2[5] + sv2[6]
        c_t = (c_q0 * c_d2 - c_v2) * c_d1 + c_v1
        prog2: list[list[object]] = [
            ["*", 0, 1, 10],
            ["*", 10, 6, 11],
            ["*", 10, 2, 12],
            ["*", 12, 3, 13],
            ["*", 6, 7, 14],
            ["*", 7, 7, 15],
            ["/", 0, 0, 47],
        ]
        _append_binary_chain(prog2, c_t, reg_one=47, reg_acc=40)
        p2 = _make_puzzle("v4_u1_strict_win", sv2, (c_v2, c_v1, c_d1, c_d2, c_t), value_limit=c_t + c_v1 + 10000)
        assert verify_program(p2, prog2).valid

        opt_with = optimize_programs(
            [p2], [prog2], engine="vdag_sa_v4", sa_iters=0, rounds=1, time_per_puzzle=5.0, seed=42,
            extra_args=iso_u1_args,
        )[0]
        opt_without = optimize_programs(
            [p2], [prog2], engine="vdag_sa_v4", sa_iters=0, rounds=1, time_per_puzzle=3.0, seed=42,
            extra_args=("--no-cong-v",) + iso_u1_args,
        )[0]
        assert verify_program(p2, opt_with).valid
        assert verify_program(p2, opt_without).valid
        assert len(opt_with) <= 12
        assert len(opt_with) < len(opt_without), (
            f"Expected Upgrade 1 ({len(opt_with)}) strictly better than --no-cong-v ({len(opt_without)})"
        )


class TestUpgrade2ZeroTableR1Congruence:
    """Upgrade 2: Zero-Table 3-Op Unrestricted R1 Congruence (T +- (a op b)) / d for +, -, * (incl. gcd>1)."""

    def _run_u2_only(self, puzzle: Puzzle, prog: list[list[object]]) -> list:
        return optimize_programs(
            [puzzle],
            [prog],
            engine="vdag_sa_v4",
            sa_iters=0,
            rounds=1,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=(
                "--no-cong-v",
                "--no-shift-factor",
                "--no-r1-mitm",
                "--no-batch-r2",
                "--no-move2",
                "--no-move3",
                "--no-move4",
                "--no-move5",
                "--no-move6",
                "--no-move7",
                "--no-move8",
            ),
        )[0]

    def test_3op_r1_congruence_additive_and_subtractive(self) -> None:
        """T_add = q*d + (a + b) and T_sub = q*d - (a - b) where a, b are 45-bit nodes in D_base >> d."""
        sv = (10007, 10009, 10037, 29, 37, 5003, 6007, 313)
        n1 = sv[0] * sv[1]
        n2 = n1 * sv[2]
        a_big = n2 * sv[3]  # ~2.91e13 (45 bits)
        b_big = n2 * sv[4]  # ~3.72e13 (46 bits)
        d_med = sv[7] * sv[7]  # 97,969 (~17 bits)
        q_val = sv[5] * sv[6]  # 30,053,021 (~25 bits, in R1)

        r1_add = a_big + b_big  # ~6.63e13 (46 bits, NOT in V_avail!)
        r1_sub = b_big - a_big  # ~8.04e12 (43 bits, NOT in V_avail!)

        t1 = q_val * d_med + r1_add  # 4 ops from D_base: r1_add, q_val, q_val*d_med, t1
        t2 = q_val * d_med - r1_sub  # wait: q_val * d_med = 2.94e12 < r1_sub, so use r1_sub - q_val*d_med!
        t2 = r1_sub - q_val * d_med
        assert t1 > 0 and t2 > 0

        # Also test (T + r1) / d -> T3 = q_hi * d_med - r1_add with q_hi = n1 * sv[5] (~5e11, in R1)
        q_hi = n1 * sv[5]
        t3 = q_hi * d_med - r1_add
        assert t3 > 0

        prog: list[list[object]] = [
            ["*", 0, 1, 10],   # n1
            ["*", 10, 2, 11],  # n2
            ["*", 11, 3, 12],  # a_big (target)
            ["*", 11, 4, 13],  # b_big (target)
            ["*", 7, 7, 14],   # d_med (target)
            ["/", 0, 0, 47],   # 1
        ]
        _append_binary_chain(prog, t1, reg_one=47, reg_acc=40)
        _append_binary_chain(prog, t2, reg_one=47, reg_acc=41)
        _append_binary_chain(prog, t3, reg_one=47, reg_acc=42)
        assert len(prog) >= 180

        vl = q_hi * d_med + 1000
        puzzle = _make_puzzle("v4_u2_add_sub", sv, (a_big, b_big, d_med, t1, t2, t3), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        opt = self._run_u2_only(puzzle, prog)
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        # 5 base ops + <=4 (t1) + <=2 (t2 reuses q*d) + <=3 (t3 reuses r1_add) <= 15 ops!
        assert len(opt) <= 16, f"Expected Upgrade 2 additive/subtractive <=16 ops, got {len(opt)}: {opt}"

    def test_3op_r1_congruence_multiplicative_coprime_and_noncoprime(self) -> None:
        """T = q * d +- (a * b) testing:
        1) coprime gcd(a, d) == 1,
        2) small non-coprime gcd(a, d) == 6 (<= 24 lift path),
        3) large non-coprime gcd(a, d) == 60 (> 24 scan path),
        with 50-bit r1 = a * b >> d (and verifying both +r1 and -r1)!
        """
        sv = (60, 1667, 1000003, 6, 20000003, 5003, 6007)
        d_val = sv[0] * sv[1]        # 100,020
        a_g6 = sv[3] * sv[2]         # 6,000,018
        a_g60 = sv[0] * sv[2]        # 60,000,180
        b_val = sv[4]                # 20,000,003
        assert math.gcd(sv[2], d_val) == 1
        assert math.gcd(a_g6, d_val) == 6
        assert math.gcd(a_g60, d_val) == 60

        q_val = sv[5] * sv[6]        # 30,053,021 (in R1)
        t_cop = q_val * d_val + sv[2] * b_val         # gcd = 1, ~45 bits
        t_g6 = q_val * d_val + a_g6 * b_val           # gcd = 6, ~47 bits
        t_g60 = q_val * d_val + a_g60 * b_val         # gcd = 60, ~51 bits!
        t_g60_rsub = a_g60 * b_val - q_val * d_val    # gcd = 60, r1 > T (~51 bits)
        assert t_g60.bit_length() >= 50 and t_g60_rsub > 0

        for name, t_val in [("cop", t_cop), ("g6", t_g6), ("g60_add", t_g60), ("g60_rsub", t_g60_rsub)]:
            prog: list[list[object]] = [
                ["*", 0, 1, 10],  # d_val (target)
                ["*", 3, 2, 11],  # a_g6 (target)
                ["*", 0, 2, 12],  # a_g60 (target)
                ["/", 0, 0, 47],  # 1
            ]
            _append_binary_chain(prog, t_val, reg_one=47, reg_acc=40)
            assert len(prog) >= 65
            puzzle = _make_puzzle(f"v4_u2_mul_{name}", sv, (d_val, a_g6, a_g60, t_val), value_limit=t_g60 + 10000)
            assert verify_program(puzzle, prog).valid

            opt = self._run_u2_only(puzzle, prog)
            res = verify_program(puzzle, opt)
            assert res.valid, f"{name}: {res.error}"
            # 3 base ops + 4 congruence ops (a*b, q_val, q_val*d_val, +-a*b) = 7 ops!
            assert len(opt) <= 7, f"{name}: expected <=7 ops, got {len(opt)}: {opt}"


class TestUpgrade3UnrestrictedShiftedFactorization:
    """Upgrade 3: Unrestricted Shifted-Target Factorization |T +- v| = q * m with large 50-bit v."""

    def _run_u3_only(self, puzzle: Puzzle, prog: list[list[object]]) -> list:
        return optimize_programs(
            [puzzle],
            [prog],
            engine="vdag_sa_v4",
            sa_iters=0,
            rounds=1,
            time_per_puzzle=6.0,
            seed=42,
            extra_args=(
                "--no-cong-v",
                "--no-cong-r1",
                "--no-r1-mitm",
                "--no-batch-r2",
                "--no-move2",
                "--no-move3",
                "--no-move4",
                "--no-move5",
                "--no-move6",
                "--no-move7",
                "--no-move8",
            ),
        )[0]

    def test_4op_r1_mul_r1_pm_large_50bit_v(self) -> None:
        """4-op R1 * R1 + V with a 50-bit v in D_base."""
        sv = (5003, 6007, 4001, 7001, 1009, 1013, 1019, 1021)
        # Build 50-bit target v in D_base: 1009 * 1013 * 1019 * 1021 * 1009 (~50 bits)
        a1 = sv[4] * sv[5]
        a2 = a1 * sv[6]
        a3 = a2 * sv[7]
        v50 = a3 * sv[4]  # ~1.07e15 (50 bits!)
        assert 49 <= v50.bit_length() <= 51

        m_r1 = sv[0] * sv[1]  # 30,053,021 (in R1)
        q_r1 = sv[2] * sv[3]  # 28,011,001 (in R1)
        t_val = q_r1 * m_r1 + v50  # ~1.91e15 (~51 bits!)
        assert t_val.bit_length() >= 50

        prog: list[list[object]] = [
            ["*", 4, 5, 10],
            ["*", 10, 6, 11],
            ["*", 11, 7, 12],
            ["*", 12, 4, 13],  # v50 (target pinned in D_base)
            ["/", 0, 0, 47],
        ]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=40)
        assert len(prog) >= 70

        puzzle = _make_puzzle("v4_u3_4op_r1r1_v50", sv, (v50, t_val), value_limit=t_val + 10000)
        assert verify_program(puzzle, prog).valid

        opt = self._run_u3_only(puzzle, prog)
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        # 4 ops for v50 + 4 ops (m_r1, q_r1, q_r1*m_r1, +v50) = 8 ops!
        assert len(opt) <= 8, f"Expected 4+4=8 ops for R1*R1 + V50, got {len(opt)}: {opt}"

    def test_5op_r2_mul_r1_pm_large_50bit_v(self) -> None:
        """5-op R2 * R1 - V with a 50-bit v in D_base (T + v = R2 * R1 <= vl)."""
        sv = (5009, 6011, 4003, 7013, 1009, 1013, 1019, 1021)
        a1 = sv[4] * sv[5]
        a2 = a1 * sv[6]
        a3 = a2 * sv[7]
        v50 = a3 * sv[4]  # ~1.07e15 (50 bits!)
        assert 49 <= v50.bit_length() <= 51

        m_r1 = sv[0] * sv[1]          # 30,109,099 (strictly R1)
        q_r2 = sv[2] * sv[3] + sv[5]  # 28,074,052 (strictly R2 = R1 + V!)
        prod = q_r2 * m_r1            # ~8.45e14 < v50, so use v50 - prod OR double q_r2!
        # Let's make prod > v50: pick q_r2 = (sv[2] * sv[3]) * 2? Better: use larger primes for sv[0..3]!
        sv = (8009, 9001, 7001, 8011, 1009, 1013, 1019, 1021)
        a1 = sv[4] * sv[5]
        a2 = a1 * sv[6]
        a3 = a2 * sv[7]
        v50 = a3 * sv[4]  # ~1.07e15 (50 bits!)
        m_r1 = sv[0] * sv[1]          # 72,089,009 (R1)
        q_r2 = sv[2] * sv[3] + sv[5]  # 56,086,024 (strictly R2 = R1 + V)
        prod = q_r2 * m_r1            # ~4.04e15 (~52 bits)
        t_val = prod - v50            # ~2.97e15 (~52 bits; T + v50 = q_r2 * m_r1!)
        assert t_val > 0 and t_val.bit_length() >= 51

        prog: list[list[object]] = [
            ["*", 4, 5, 10],
            ["*", 10, 6, 11],
            ["*", 11, 7, 12],
            ["*", 12, 4, 13],  # v50 (pinned target)
            ["/", 0, 0, 47],
        ]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=40)
        assert len(prog) >= 70

        puzzle = _make_puzzle("v4_u3_5op_r2r1_v50", sv, (v50, t_val), value_limit=prod + 10000)
        assert verify_program(puzzle, prog).valid

        opt = self._run_u3_only(puzzle, prog)
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        # 4 ops for v50 + 5 ops (r1_part, q_r2, m_r1, q_r2*m_r1, -v50) = 9 ops!
        assert len(opt) <= 9, f"Expected 4+5=9 ops for R2*R1 - V50, got {len(opt)}: {opt}"


class TestMultiStepCongruenceChainAndRobustness:
    def test_multistep_congruence_chain_6_7_ops_57bit(self) -> None:
        """Multi-step unrestricted congruence chain (6 ops on a 57-bit target!):
        q0 = sv[4]*sv[5] + sv[6] (2 ops, ~22b R2),
        x1 = q0 * d2 - v2        (2 ops, ~39b, v2 >> d2),
        T  = x1 * d1 + v1        (2 ops, ~57b, v1 >> d1).
        """
        sv = (10007, 10009, 10037, 10039, 2003, 2011, 313, 317)
        # Pin v1 (~54 bits), v2 (~36 bits), d1 (~17 bits), d2 (~17 bits) as targets in D_base:
        n1 = sv[0] * sv[1]       # ~1.00e8 (27b)
        v2 = n1 * sv[6]          # ~3.13e10 (35b)
        n2 = n1 * sv[2]          # ~1.00e12 (40b)
        v1 = n2 * sv[3]          # ~1.01e16 (54b)
        d1 = sv[6] * sv[7]       # 99,221 (17b)
        d2 = sv[7] * sv[7]       # 100,489 (17b)

        q0 = sv[4] * sv[5] + sv[6]  # 4,028,346 (22b, strictly R2 = 2 ops)
        x1 = q0 * d2 - v2           # ~3.73e11 (39b, 2 ops from q0, v2 >> d2)
        t_val = x1 * d1 + v1        # ~4.71e16 (56b, 2 ops from x1, v1 >> d1)
        assert x1 > 0 and 55 <= t_val.bit_length() <= 60

        prog: list[list[object]] = [
            ["*", 0, 1, 10],   # n1
            ["*", 10, 6, 11],  # v2 (target)
            ["*", 10, 2, 12],  # n2
            ["*", 12, 3, 13],  # v1 (target)
            ["*", 6, 7, 14],   # d1 (target)
            ["*", 7, 7, 15],   # d2 (target)
            ["/", 0, 0, 47],
        ]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=40)
        assert len(prog) >= 75

        puzzle = _make_puzzle(
            "v4_multistep_6op_57bit",
            sv,
            (v2, v1, d1, d2, t_val),
            value_limit=t_val + v1 + 10000,
        )
        assert verify_program(puzzle, prog).valid

        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="vdag_sa_v4",
            sa_iters=10,
            rounds=1,
            beam_w=1200,
            time_per_puzzle=6.0,
            seed=42,
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        # 6 base ops + 6 chain ops = 12 ops (vs 75+ input)!
        assert len(opt) <= 13, (
            f"Expected 6-op multi-step congruence chain (<=13 total ops), got {len(opt)}: {opt}"
        )

    def test_seed_reproducibility_and_strict_monotonicity(self) -> None:
        """Identical --seed yields bit-for-bit identical output; output length <= input_len."""
        puzzles = [
            _make_puzzle(
                "v4_repro_1",
                (3, 5, 11),
                (1003, 1019, 2027, 3041, 5059, 7079),
                value_limit=100000,
            ),
            _make_puzzle(
                "v4_repro_2",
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
            engine="vdag_sa_v4",
            sa_iters=40,
            beam_w=400,
            r2_cap=100000,
            time_per_puzzle=10.0,
            seed=777,
        )
        run_b = optimize_programs(
            puzzles,
            in_progs,
            engine="vdag_sa_v4",
            sa_iters=40,
            beam_w=400,
            r2_cap=100000,
            time_per_puzzle=10.0,
            seed=777,
        )
        assert run_a == run_b, "Same --seed must produce bit-for-bit identical output!"
        for p, old_p, new_p in zip(puzzles, in_progs, run_a):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) < len(old_p), f"Expected strict improvement on {p.id}"

        # Real practice monotonicity check starting from vdag_sa_v3 best
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        real_p = [practice["practice_0001"], practice["practice_0004"]]
        v3_best = REPO_ROOT / "runs/20261218_083633_cpp_vdag_sa_v3/submission.csv"
        if v3_best.exists():
            sub_map = load_submission_csv(v3_best)
            real_in = [json.loads(sub_map[p.id]) for p in real_p]
        else:
            real_in = [base.solve(p) for p in real_p]

        opt = optimize_programs(
            real_p,
            real_in,
            engine="vdag_sa_v4",
            sa_iters=50,
            r2_cap=200000,
            time_per_puzzle=3.0,
            seed=42,
        )
        for p, old_p, new_p in zip(real_p, real_in, opt):
            r = verify_program(p, new_p)
            assert r.valid and len(new_p) <= len(old_p)

    def test_edge_cases_and_60bit_semiprime_non_stall(self) -> None:
        """Edge cases: value_limit==max(targets), missing 1, single target, already-covered, 4-reg, 60-bit semiprime."""
        p1 = 900_000_041
        p2 = 950_000_023
        semi60 = p1 * p2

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
        in_progs[4] = [["+", 0, 1, 3]]
        for p, prog in zip(puzzles, in_progs):
            assert verify_program(p, prog).valid

        t0 = time.perf_counter()
        opt_progs = optimize_programs(
            puzzles,
            in_progs,
            engine="vdag_sa_v4",
            sa_iters=40,
            r2_cap=100000,
            time_per_puzzle=2.0,
            seed=42,
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 18.0, f"vdag_sa_v4 stalled on edge cases / 60-bit semiprime ({elapsed:.2f}s)"

        for p, old_p, new_p in zip(puzzles, in_progs, opt_progs):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"{p.id} grew: {len(old_p)} -> {len(new_p)}"
        assert opt_progs[4] == []

    def test_cli_engine_vdag_sa_v4_seed_and_history_logging(self, tmp_path: Path) -> None:
        """Verify optimize_sub.py CLI --engine vdag_sa_v4 --r2-cap --sa-iters --seed and history.jsonl."""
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
            "--engine", "vdag_sa_v4",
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
        assert lines[0]["solver"] == "cpp_vdag_sa_v4"
        assert lines[0]["seed"] == 91
        assert lines[0]["params"]["engine"] == "vdag_sa_v4"
        assert lines[0]["params"]["sa_iters"] == 40
        assert lines[0]["params"]["r2_cap"] == 120000
        assert "per_family" in lines[0]
