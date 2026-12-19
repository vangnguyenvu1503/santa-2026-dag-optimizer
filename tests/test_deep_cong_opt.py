"""Unit and integration tests for Deep Multi-Step Linear-Order Congruence & Post-Dominator Collapse (cpp_deep_cong)."""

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


class TestDeepLinearOrderCongruence:
    """Upgrade 1: 2-Step Linear-Order Congruence (3+3+0 and 3+3+1) on 58-59 bit targets with a + b > vl."""

    def test_2step_linear_order_3plus3_with_a_plus_b_gt_vl(self) -> None:
        """Both 3+3+0 (6-op) and 3+3+1 (7-op) chains on 58-59 bit targets where a1 + b1 > vl!
        Verifies build_valid_3term_chain keeps every intermediate strictly in [1, vl] and beats --no-linear-3term.
        """
        # Starting values (small-medium primes)
        sv = (1009, 1013, 1019, 1021, 503, 509, 701, 709)
        # Build base nodes pinned as targets in D_base:
        # d1 (~20 bits), d2 (~19 bits), a1 (~59 bits), b1 (~59 bits) with a1 + b1 > vl!
        n1 = sv[0] * sv[1]          # 1,022,117 (~20b) -> d1
        d1 = n1
        d2 = sv[4] * sv[5]          # 256,027 (~18b)
        n2 = n1 * sv[2]             # ~1.04e9 (~30b)
        n3 = n2 * sv[3]             # ~1.06e12 (~40b)
        n4 = n3 * sv[6]             # ~7.45e14 (~50b)
        a1 = n4 * sv[5]             # ~3.79e17 (~59b!)
        b1 = n4 * sv[4]             # ~3.75e17 (~59b!)
        a2 = n2 * sv[4]             # ~5.24e11 (~39b)
        b2 = n2 * sv[5]             # ~5.30e11 (~39b)

        # Case A (3+3+0 = 6 ops): q2_a = sv[6] (in V_avail!)
        #   q1_a = q2_a * d2 + a2 - b2? Let's make q1_a ~ 2.4e11 so P1_a = q1_a * d1 ~ 2.5e17
        #   Wait: q2_a * d2 = 701 * 256,027 = 1.79e8; let q2_a = d1 (~1.02e6, in V_avail!):
        #   q2_a * d2 = 1.022e6 * 256,027 = 2.6169e11 (~38b)
        #   q1_a = q2_a * d2 + b2 - a2 = 2.6169e11 + 5.30e11 - 5.24e11 ~ 2.68e11 (~38b)
        #   P1_a = q1_a * d1 ~ 2.74e17 (~58b)
        #   T_a = a1 + b1 - P1_a ~ 3.79e17 + 3.75e17 - 2.74e17 = 4.80e17 (~59b!)
        #   Choose vl = 5.0e17:
        #     - a1 + b1 = 7.54e17 > vl (REJECTED by any solver requiring a + b <= vl!)
        #     - Linear order: M = a1 - P1_a = 1.05e17 in [1, vl], then M + b1 = 4.80e17 = T_a in [1, vl]!
        q2_a = d1  # in V_avail (cost 0!)
        q1_a = q2_a * d2 + b2 - a2
        p1_a = q1_a * d1
        t_a = a1 + b1 - p1_a
        vl = 500_000_000_000_000_000  # 5e17 (~59 bits)
        assert a1 + b1 > vl
        assert 1 <= p1_a <= vl and 1 <= t_a <= vl
        assert 58 <= t_a.bit_length() <= 59
        assert 1 <= (a1 - p1_a) <= vl

        # Case B (3+3+1 = 7 ops): q2_b = sv[6] * sv[7] + ... wait: q2_b in R1 = sv[0] * sv[6] (707,309, strictly R1!)
        q2_b = sv[0] * sv[6]  # 707,309 (strictly R1, 1 op!)
        q1_b = q2_b * d2 + a2 - b2  # ~1.75e11 (~38b)
        p1_b = q1_b * d1            # ~1.79e17 (~58b)
        # Wait: a1 + b1 - p1_b = 5.75e17 > vl=5e17; let's check t_b = p1_b + a1 - b1? Wait p1_b + a1 = 5.58e17 > vl!
        # Perfect!! For t_b = p1_b + a1 - b1 = 1.84e17:
        #   - p1_b + a1 > vl, YET linear order (p1_b - b1) -> |p1_b - b1| = b1 - p1_b = 1.96e17 in [1, vl],
        #     then a1 - (b1 - p1_b) = 1.84e17 = t_b!
        # Let's make t_b 58-59 bit too: use q2_b = sv[2] * sv[3] (1,040,399, strictly R1!) ->
        #   q1_b = q2_b * d2 + b2 - a2 ~ 2.72e11, p1_b = q1_b * d1 ~ 2.78e17,
        #   t_b = a1 + b1 - p1_b ~ 4.76e17 (59 bits, with a1 + b1 > vl)!
        q2_b = sv[2] * sv[3]  # 1,040,399 (strictly R1, 1 op!)
        q1_b = q2_b * d2 + b2 - a2
        p1_b = q1_b * d1
        t_b = a1 + b1 - p1_b
        assert 1 <= p1_b <= vl and 1 <= t_b <= vl
        assert 58 <= t_b.bit_length() <= 59

        iso_args = (
            "--no-dom-collapse",
            "--no-shift-factor",
            "--no-mul-cong",
            "--no-res-bridge",
            "--no-r2-small",
            "--no-cluster-ruin",
        )

        for label, t_val, max_chain_ops in [("3plus3plus0", t_a, 6), ("3plus3plus1", t_b, 7)]:
            prog: list[list[object]] = [
                ["*", 0, 1, 10],   # n1 = d1
                ["*", 4, 5, 11],   # d2
                ["*", 10, 2, 12],  # n2
                ["*", 12, 3, 13],  # n3
                ["*", 13, 6, 14],  # n4
                ["*", 14, 5, 15],  # a1 (~3.79e17)
                ["*", 14, 4, 16],  # b1 (~3.75e17)
                ["*", 12, 4, 17],  # a2
                ["*", 12, 5, 18],  # b2
                ["/", 0, 0, 47],   # 1
            ]
            _append_binary_chain(prog, t_val, reg_one=47, reg_acc=40)
            assert len(prog) >= 90
            puzzle = _make_puzzle(
                f"dc_lin_{label}",
                sv,
                (d1, d2, a1, b1, a2, b2, t_val),
                value_limit=vl,
            )
            assert verify_program(puzzle, prog).valid

            opt_with = optimize_programs(
                [puzzle],
                [prog],
                engine="deep_cong",
                sa_iters=0,
                time_per_puzzle=6.0,
                seed=42,
                extra_args=iso_args,
            )[0]
            res = verify_program(puzzle, opt_with)
            assert res.valid, f"{label}: {res.error}"
            # 9 base ops + max_chain_ops (6 or 7) <= 15 or 16 ops (vs 90+ input)!
            assert len(opt_with) <= 9 + max_chain_ops, (
                f"{label}: expected <= {9 + max_chain_ops} ops, got {len(opt_with)}: {opt_with}"
            )

            opt_without = optimize_programs(
                [puzzle],
                [prog],
                engine="deep_cong",
                sa_iters=0,
                time_per_puzzle=3.0,
                seed=42,
                extra_args=("--no-linear-3term",) + iso_args,
            )[0]
            assert verify_program(puzzle, opt_without).valid
            assert len(opt_with) < len(opt_without), (
                f"{label}: expected linear 3-term ({len(opt_with)}) strictly better than --no-linear-3term ({len(opt_without)})"
            )


class TestMulCongAndShiftedFactorBridge:
    """Non-Coprime Multiplicative Congruence (gcd(a, d) > 1) and Shifted-Factorization Bridge into Step-2."""

    def test_noncoprime_mul_congruence_gcd_gt_1_two_step(self) -> None:
        """2-step multiplicative congruence with gcd(a1, d1) == 60 (> 24 scan path)
        and gcd(a2, d2) == 6 (<= 24 lift path) on a 55+ bit target!
        """
        sv = (60, 1667, 1000003, 6, 20000003, 5003, 6007, 1699)
        d1 = sv[0] * sv[1]       # 100,020 (~17b)
        d2 = sv[3] * sv[7]       # 10,194 (~14b)
        a1 = sv[0] * sv[2]       # 60,000,180 (gcd(a1, d1) == 60!)
        a2 = sv[3] * sv[5]       # 30,018 (gcd(a2, d2) == 6!)
        b1 = sv[4]               # 20,000,003
        b2 = sv[6]               # 6,007
        assert math.gcd(a1, d1) == 60
        assert math.gcd(a2, d2) == 6

        # Step 2: q2 = sv[5] * sv[6] (in R1, 1 op) -> q1 = q2 * d2 + a2 * b2 (~3.06e11)
        # Step 1: T = q1 * d1 + a1 * b1 (~3.06e16, 55 bits!)
        q2 = sv[5] * sv[6]
        q1 = q2 * d2 + a2 * b2
        t_val = q1 * d1 + a1 * b1
        assert t_val.bit_length() >= 54
        vl = t_val + a1 * b1 + 10000

        prog: list[list[object]] = [
            ["*", 0, 1, 10],  # d1
            ["*", 3, 7, 11],  # d2
            ["*", 0, 2, 12],  # a1
            ["*", 3, 5, 13],  # a2
            ["/", 0, 0, 47],  # 1
        ]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=40)
        assert len(prog) >= 75

        puzzle = _make_puzzle("dc_mul_noncop_2step", sv, (d1, d2, a1, a2, t_val), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        iso_args = (
            "--no-dom-collapse",
            "--no-linear-3term",
            "--no-shift-factor",
            "--no-res-bridge",
            "--no-r2-small",
            "--no-cluster-ruin",
        )
        opt = optimize_programs(
            [puzzle], [prog], engine="deep_cong", sa_iters=0, time_per_puzzle=6.0, seed=42,
            extra_args=iso_args,
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        # 4 base ops + 1 (q2) + 3 (q1) + 3 (t_val) = 11 ops (vs 75+ input)!
        assert len(opt) <= 11, f"Expected <= 11 ops for 2-step non-coprime mul cong, got {len(opt)}: {opt}"

        opt_no_mul = optimize_programs(
            [puzzle], [prog], engine="deep_cong", sa_iters=0, time_per_puzzle=3.0, seed=42,
            extra_args=("--no-mul-cong",) + iso_args,
        )[0]
        assert verify_program(puzzle, opt_no_mul).valid
        assert len(opt) < len(opt_no_mul)

    def test_shifted_factorization_bridge_into_step2_congruence(self) -> None:
        """Shifted-Factorization Bridge Y = T - v_shift = q1 * m (m in R1, m not in V_avail)
        pushing q1 into Step-1 frontier, where Step-2 solves q1 = q2 * d2 + a2 + b2!
        """
        sv = (5003, 6007, 1009, 1013, 1019, 1021, 313, 317)
        # Pinned base nodes in V_avail:
        n1 = sv[2] * sv[3]        # 1,022,117 (~20b)
        n2 = n1 * sv[4]           # ~1.04e9 (~30b)
        n3 = n2 * sv[5]           # ~1.06e12 (~40b)
        v_shift = n3 * sv[6]      # ~3.33e14 (~49b)
        d2 = sv[6] * sv[7]        # 99,221 (~17b)
        a2 = n1 * sv[6]           # ~3.20e8 (~29b)
        b2 = n1 * sv[7]           # ~3.24e8 (~29b)

        # m = sv[0] * sv[1] = 30,053,021 (~25b, strictly R1, NOT in V_avail!)
        # q2 = sv[4] * sv[5] (in R1 -> 1 op; or sv[4] in V -> 0 op)
        # Let q2 = n1 (~1e6, in V_avail, 0 op):
        #   q1 = q2 * d2 + a2 + b2 ~ 1.02e11 (~37b)
        #   Y = q1 * m ~ 3.06e18? Too big (> 2^60)! Let q2 = sv[4] (1019, in V_avail!):
        #   q1 = 1019 * 99,221 + a2 + b2 ~ 7.45e8 (~30b)
        #   Y = q1 * m ~ 2.24e16 (~55b!)
        #   T = Y + v_shift ~ 2.27e16 (~55b!)
        m_r1 = sv[0] * sv[1]
        q2 = sv[4]
        q1 = q2 * d2 + a2 + b2
        y_val = q1 * m_r1
        t_val = y_val + v_shift
        assert 54 <= t_val.bit_length() <= 57
        vl = t_val + v_shift + 10000

        prog: list[list[object]] = [
            ["*", 2, 3, 10],   # n1
            ["*", 10, 4, 11],  # n2
            ["*", 11, 5, 12],  # n3
            ["*", 12, 6, 13],  # v_shift
            ["*", 6, 7, 14],   # d2
            ["*", 10, 6, 15],  # a2
            ["*", 10, 7, 16],  # b2
            ["/", 0, 0, 47],   # 1
        ]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=40)
        assert len(prog) >= 75

        puzzle = _make_puzzle(
            "dc_sf_bridge_step2",
            sv,
            (v_shift, d2, a2, b2, t_val),
            value_limit=vl,
        )
        assert verify_program(puzzle, prog).valid

        iso_args = (
            "--no-dom-collapse",
            "--no-mul-cong",
            "--no-res-bridge",
            "--no-r2-small",
            "--no-cluster-ruin",
        )
        opt = optimize_programs(
            [puzzle], [prog], engine="deep_cong", sa_iters=0, time_per_puzzle=6.0, seed=42,
            extra_args=iso_args,
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        # 7 base ops + 3 (q1 via step2 linear cong) + 3 (m_r1, q1*m_r1, +v_shift) = 13 ops (vs 75+ input)!
        assert len(opt) <= 13, f"Expected <= 13 ops for SF-Bridge + Step-2, got {len(opt)}: {opt}"

        opt_no_sf = optimize_programs(
            [puzzle], [prog], engine="deep_cong", sa_iters=0, time_per_puzzle=3.0, seed=42,
            extra_args=("--no-shift-factor",) + iso_args,
        )[0]
        assert verify_program(puzzle, opt_no_sf).valid
        assert len(opt) < len(opt_no_sf), (
            f"Expected SF-Bridge ({len(opt)}) strictly better than --no-shift-factor ({len(opt_no_sf)})"
        )


class TestExactPostDominatorCollapse:
    """Upgrade 2: Single DomCone(u) on locked early hub (excl==0, deps==20) & Pair DomCone({u,v})."""

    def test_single_post_dominator_collapse_20_downstream_targets(self) -> None:
        """Locked early target/hub u with deps(u) == 20 (excl(u) == 0) and dom_gain(u) == 8:
        u = 999 = 37 * 27 (2 ops via sv[0]*sv[1] + ... actually 1 op: 37 * 27 = 999!),
        built via a bloated 8-op private addition chain from sv[2]=111, feeding 20 downstream targets!
        All prior single-target optimizers ignore u because excl(u) == 0 and deps == 20.
        """
        # sv = (37, 27, 111, 1009, 1013, 1019, 1021, 1031)
        # Bloated private chain for u = 999 (8 ops, 7 private ancestors!):
        #   222 = 111+111, 333 = 222+111, 444 = 333+111, 555 = 444+111,
        #   666 = 555+111, 777 = 666+111, 888 = 777+111, u = 999 = 888+111 (8 ops!)
        # Yet u = 37 * 27 is 1 op (or 2 ops if u = 37*27 + 1009 = 2008)!
        # Let's make u = 37 * 27 + 1009 = 2008 (2 ops from sv!), built via 8-op bloated chain:
        #   p1 = 111+111 = 222, p2 = 222+111 = 333, p3 = 333+111 = 444, p4 = 444+111 = 555,
        #   p5 = 555+111 = 666, p6 = 666+111 = 777, p7 = 777+222 = 999, u = 999 + 1009 = 2008 (8 ops!)
        # All 7 private ancestors (p1..p7) are STRICTLY post-dominated by u -> dom_gain(u) == 8!
        sv = (37, 27, 111, 1009, 1013, 1019, 1021, 1031)
        u_val = 37 * 27 + 1009  # 2008

        prog: list[list[object]] = [
            ["+", 2, 2, 10],    # 222 (priv 1)
            ["+", 10, 2, 11],   # 333 (priv 2)
            ["+", 11, 2, 12],   # 444 (priv 3)
            ["+", 12, 2, 13],   # 555 (priv 4)
            ["+", 13, 2, 14],   # 666 (priv 5)
            ["+", 14, 2, 15],   # 777 (priv 6)
            ["+", 15, 10, 16],  # 999 (priv 7)
            ["+", 16, 3, 17],   # u = 2008 (locked early hub & target!)
        ]
        # Attach 20 distinct downstream targets depending on u (reg 17)!
        targets = [u_val]
        # 5 direct products u * sv[3..7] (regs 18..22)
        for idx, r_sv in enumerate([3, 4, 5, 6, 7]):
            dst = 18 + idx
            prog.append(["*", 17, r_sv, dst])
            targets.append(u_val * sv[r_sv])
        # 15 more downstream targets derived from regs 18..22 (+ sv[0..2]) -> 20 downstream targets total!
        r_cur = 23
        for bi in range(5):
            base_reg = 18 + bi
            base_val = u_val * sv[3 + bi]
            for s_idx in range(3):
                prog.append(["+", base_reg, s_idx, r_cur])
                targets.append(base_val + sv[s_idx])
                r_cur += 1
        assert len(targets) == 21  # u + 20 downstream targets (deps(u) == 21, excl(u) == 0!)
        assert len(prog) == 28     # 8 ops for u + 20 downstream ops

        vl = max(targets) + 10000
        puzzle = _make_puzzle("dc_dom_collapse_20deps", sv, tuple(targets), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="deep_cong",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-cluster-ruin",),
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        # Collapsing u (8 -> 2 ops) saves 6 ops -> 28 -> 22 ops while keeping ALL 20 downstream targets intact!
        assert len(opt) <= 22, f"Expected <= 22 ops after Post-Dominator Collapse, got {len(opt)}: {opt}"

        opt_no_dom = optimize_programs(
            [puzzle],
            [prog],
            engine="deep_cong",
            sa_iters=0,
            time_per_puzzle=3.0,
            seed=42,
            extra_args=("--no-dom-collapse", "--no-cluster-ruin"),
        )[0]
        assert verify_program(puzzle, opt_no_dom).valid
        assert len(opt) < len(opt_no_dom), (
            f"Expected DomCone collapse ({len(opt)}) strictly better than --no-dom-collapse ({len(opt_no_dom)})"
        )

    def test_pair_post_dominator_collapse_shared_private_ancestors(self) -> None:
        """Pair Post-Dominator Collapse DomCone({u, v}) where u and v are BOTH locked early hubs
        sharing a 6-op private ancestor chain (so single-node dom_gain(u)==1, dom_gain(v)==1,
        while pair_gain({u, v}) == 8!), proving super-additive pair collapse strictly beats --no-pair-dom!
        """
        # sv = (37, 27, 111, 1009, 1013, 1019, 1021, 1031)
        # Shared private chain building s6 = 777 in 6 ops:
        #   222, 333, 444, 555, 666, 777
        # u = 777 + 222 = 999 (= 37 * 27, 1 op!)
        # v = 777 + 1009 = 1786 (= 999 + 787? No, make v = 999 + 1009 = 2008? Wait if v uses u then
        #   single-node u wouldn't free 777 either! Make BOTH u and v directly read s6=777 AND s1=222):
        #   u = 777 + 222 = 999  (= 37 * 27: 1 op from sv!)
        #   v = 777 + 1013 = 1790? Wait let's make v also 2 ops from sv (or 1 op from u!):
        #   v = 777 + 333 = 1110? Wait: 999 + 111 = 1110 (1 op from u!!)!
        # Check:
        #   In the bloated DAG:
        #     p1=222, p2=333, p3=444, p4=555, p5=666, p6=777 (6 ops)
        #     u = p6 + p1 = 999 (reads p6 and p1)
        #     v = p6 + p2 = 1110 (reads p6 and p2)
        #   Single-node DomCone(u): cutting u leaves v -> p6 -> p5 -> p4 -> p3 -> p2 -> p1 ALL alive!
        #     So PrivateAnc(u) = {} -> dom_gain(u) == 1 (< 3, skipped by single collapse!)
        #   Single-node DomCone(v): cutting v leaves u -> p6 -> p5 -> p4 -> p3 -> p2 -> p1 ALL alive!
        #     So PrivateAnc(v) = {} -> dom_gain(v) == 1 (< 3, skipped by single collapse!)
        #   Pair DomCone({u, v}): cutting BOTH u and v makes p1..p6 ALL dead -> pair_gain == 8!
        #   Joint re-derivation with intermediate harvesting:
        #     u = 37 * 27 = 999 (1 op), v = u + 111 = 1110 (1 op) -> 2 ops total (saves 6 ops!!)!
        sv = (37, 27, 111, 1009, 1013, 1019, 1021, 1031)
        u_val = 999
        v_val = 1110

        prog: list[list[object]] = [
            ["+", 2, 2, 10],    # p1 = 222
            ["+", 10, 2, 11],   # p2 = 333
            ["+", 11, 2, 12],   # p3 = 444
            ["+", 12, 2, 13],   # p4 = 555
            ["+", 13, 2, 14],   # p5 = 666
            ["+", 14, 2, 15],   # p6 = 777
            ["+", 15, 10, 16],  # u = 999
            ["+", 15, 11, 17],  # v = 1110
        ]
        # Attach 10 downstream targets to u and 10 downstream targets to v so BOTH are locked!
        targets = [u_val, v_val]
        r_cur = 18
        for idx, r_sv in enumerate([3, 4, 5, 6, 7]):
            prog.append(["*", 16, r_sv, r_cur])
            targets.append(u_val * sv[r_sv])
            r_cur += 1
            prog.append(["*", 17, r_sv, r_cur])
            targets.append(v_val * sv[r_sv])
            r_cur += 1
        # Add 10 more downstream targets (5 from u-children, 5 from v-children)
        for bi in range(10):
            src_r = 18 + bi
            src_v = targets[2 + bi]
            prog.append(["+", src_r, 0, r_cur])
            targets.append(src_v + sv[0])
            r_cur += 1

        assert len(prog) == 28  # 8 ops for {u,v} + 20 downstream ops
        vl = max(targets) + 10000
        puzzle = _make_puzzle("dc_pair_dom_collapse", sv, tuple(targets), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="deep_cong",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-cluster-ruin",),
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        # Collapsing {u, v} (8 -> 2 ops) saves 6 ops -> 28 -> 22 ops!
        assert len(opt) <= 23, f"Expected <= 23 ops after Pair DomCone Collapse, got {len(opt)}: {opt}"

        opt_no_pair = optimize_programs(
            [puzzle],
            [prog],
            engine="deep_cong",
            sa_iters=0,
            time_per_puzzle=3.0,
            seed=42,
            extra_args=("--no-pair-dom", "--no-cluster-ruin"),
        )[0]
        assert verify_program(puzzle, opt_no_pair).valid
        assert len(opt) < len(opt_no_pair), (
            f"Expected Pair DomCone ({len(opt)}) strictly better than --no-pair-dom ({len(opt_no_pair)})"
        )


class TestRobustnessAndCliIntegration:
    """Seed reproducibility, monotonicity, edge cases, 60-bit semiprime non-stall, and CLI history logging."""

    def test_seed_reproducibility_and_strict_monotonicity(self) -> None:
        puzzles = [
            _make_puzzle(
                "dc_repro_1",
                (3, 5, 11),
                (1003, 1019, 2027, 3041, 5059, 7079),
                value_limit=100000,
            ),
            _make_puzzle(
                "dc_repro_2",
                (2, 7, 13, 19),
                (5003, 10007, 15013, 25031, 40063),
                value_limit=200000,
            ),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]

        run_a = optimize_programs(
            puzzles, in_progs, engine="deep_cong", sa_iters=40, time_per_puzzle=5.0, seed=777,
        )
        run_b = optimize_programs(
            puzzles, in_progs, engine="deep_cong", sa_iters=40, time_per_puzzle=5.0, seed=777,
        )
        assert run_a == run_b, "Same --seed must produce bit-for-bit identical output!"
        for p, old_p, new_p in zip(puzzles, in_progs, run_a):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) < len(old_p), f"Expected strict improvement on {p.id}"

        # Real practice monotonicity check
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        real_p = [practice["practice_0001"], practice["practice_0004"]]
        vhub_best = REPO_ROOT / "runs/20261219_075700_cpp_vhub_opt/submission.csv"
        if vhub_best.exists():
            sub_map = load_submission_csv(vhub_best)
            real_in = [json.loads(sub_map[p.id]) for p in real_p]
        else:
            real_in = [base.solve(p) for p in real_p]

        opt = optimize_programs(
            real_p, real_in, engine="deep_cong", sa_iters=30, time_per_puzzle=3.0, seed=42,
        )
        for p, old_p, new_p in zip(real_p, real_in, opt):
            r = verify_program(p, new_p)
            assert r.valid and len(new_p) <= len(old_p)

    def test_edge_cases_and_60bit_semiprime_non_stall(self) -> None:
        p1 = 900_000_041
        p2 = 950_000_023
        semi60 = p1 * p2

        puzzles = [
            _make_puzzle("dc_vl_eq_max", (5, 11), (12345, 98765, 999983), value_limit=999983),
            _make_puzzle("dc_missing_one_single", (7,), (1,), value_limit=7),
            _make_puzzle("dc_missing_one_multi", (13, 29), (1, 100, 10007), value_limit=10007),
            _make_puzzle("dc_single_target", (3, 11), (123456789,), value_limit=123456789),
            _make_puzzle("dc_already_covered", (4, 15, 27), (4, 27), value_limit=27),
            _make_puzzle("dc_small_regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
            _make_puzzle("dc_60bit_semiprime", (3, 7, 11, 19), (semi60,), value_limit=semi60),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]
        in_progs[4] = [["+", 0, 1, 3]]
        for p, prog in zip(puzzles, in_progs):
            assert verify_program(p, prog).valid

        t0 = time.perf_counter()
        opt_progs = optimize_programs(
            puzzles, in_progs, engine="deep_cong", sa_iters=30, time_per_puzzle=2.0, seed=42,
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 18.0, f"deep_cong stalled on edge cases / 60-bit semiprime ({elapsed:.2f}s)"

        for p, old_p, new_p in zip(puzzles, in_progs, opt_progs):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"{p.id} grew: {len(old_p)} -> {len(new_p)}"
        assert opt_progs[4] == []

    def test_cli_engine_deep_cong_seed_and_history_logging(self, tmp_path: Path) -> None:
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
            "--engine", "deep_cong",
            "--sa-iters", "30",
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
        assert lines[0]["solver"] == "cpp_deep_cong"
        assert lines[0]["seed"] == 91
        assert lines[0]["params"]["engine"] == "deep_cong"
        assert lines[0]["params"]["sa_iters"] == 30
        assert "per_family" in lines[0]
