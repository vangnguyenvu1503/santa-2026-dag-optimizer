"""Unit and integration tests for Amortized Bilinear Quotient-Probe MITM &
Hidden GCD-of-GCDs Trunk Decoder (src/cpp/bilin_mitm_opt.cpp -> --engine bilin_mitm).
"""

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
    prog.append(["+", reg_one, reg_one, reg_acc])
    if bits[1] == "1":
        prog.append(["+", reg_acc, reg_one, reg_acc])
    for b in bits[2:]:
        prog.append(["+", reg_acc, reg_acc, reg_acc])
        if b == "1":
            prog.append(["+", reg_acc, reg_one, reg_acc])


class TestBilinearQuotientProbeMITM:
    """Upgrade 1: Amortized Bilinear Quotient-Probe MITM (2*2+2, 2*1+2, 2*2+1, shared-R1 8->7)."""

    def test_bilin_2x2_plus_2_and_2x1_plus_2_and_2x2_plus_1_58_59bit(self) -> None:
        """Pure Bilinear Quotient-Probe MITM (--no-cong-fallback) discovers:
        - 2*2+2 (8 ops): T1 = A * B + C with A, B in R2_mid (~29b), C in R2_small (~20b)
        - 2*1+2 (7 ops): T2 = A * B_r1 - C with A in R2_mid, B_r1 in R1, C in R2_small
        - 2*2+1 (7 ops): T3 = A * B + C_r1 with A, B in R2_mid, C_r1 in R1
        All on 58-59 bit targets, strictly beating --no-bilin!
        """
        # Base values (~10-bit primes -> R1 products ~20b -> R2 products ~29-30b!)
        sv = (503, 509, 521, 523, 541, 547, 557, 563)
        # Base DAG computes two ~20b nodes v8, v9 so B_r1 (~29b) is in R1!
        v8 = sv[0] * sv[1]  # 256,027 (~18b)
        v9 = sv[2] * sv[3]  # 272,483 (~19b)

        # Case 1 (2*2+2 = 8 ops):
        #   r1_a = sv[0]*sv[4] (272,123), A = r1_a * sv[5] + ... -> use pure R2:
        #   A = (sv[0]*sv[4]) * sv[5] + ... wait: (r1_a * sv[5]) IS cost 2 (R2_mid)!
        #   Wait: r1_a = sv[0] * sv[4] (1 op), A = r1_a * sv[5] (~28b, 2 ops!)
        #   Wait: make A = (sv[0]*sv[4] + sv[6])? No, ~29b via mul:
        #   A = (sv[0]*sv[4]) * sv[5] = 148,851,281 (~28b, cost 2 in H_mid!)
        #   Wait: 148e6 * 165e6 ~ 2.45e16 (~55b). To hit 58-59 bits (~3e17..5e17),
        #   we want A, B ~ 6e8 (~30b): use 850..997 primes!
        sv = (853, 857, 859, 863, 877, 881, 883, 887)
        v8 = sv[0] * sv[1]  # 731,021 (~20b)
        v9 = sv[2] * sv[3]  # 741,317 (~20b)

        # A1 = (sv[0] * sv[4]) * sv[5] = 748,081 * 881 = 659,059,361 (~30b, cost 2!)
        r1_a1 = sv[0] * sv[4]
        A1 = r1_a1 * sv[5]
        # B1 = (sv[2] * sv[6]) * sv[7] = 758,497 * 887 = 672,786,839 (~30b, cost 2!)
        r1_b1 = sv[2] * sv[6]
        B1 = r1_b1 * sv[7]
        # C1 = (sv[1] * sv[3]) + sv[7] = 739,591 + 887 = 740,478 (~20b, cost 2 in H_small!)
        C1 = sv[1] * sv[3] + sv[7]
        T1 = A1 * B1 + C1  # ~4.43e17 (59 bits!)
        assert T1.bit_length() == 59

        # Case 2 (2*1+2 = 7 ops):
        #   A2 = (v8 + sv[4]) * sv[6] -> cost 2 (~30b!)
        A2 = (v8 + sv[4]) * sv[6]
        #   B2 = v9 * sv[5] -> cost 1 (R1, ~30b!)
        B2 = v9 * sv[5]
        #   C2 = (sv[3] * sv[5]) - sv[0] -> cost 2 (H_small, ~20b!)
        C2 = sv[3] * sv[5] - sv[0]
        T2 = A2 * B2 - C2  # ~4.22e17 (59 bits!)
        assert T2.bit_length() == 59

        # Case 3 (2*2+1 = 7 ops):
        #   A3 = (v8 - sv[2]) * sv[7] -> cost 2 (~30b!)
        A3 = (v8 - sv[2]) * sv[7]
        #   B3 = (v9 + sv[1]) * sv[4] -> cost 2 (~30b!)
        B3 = (v9 + sv[1]) * sv[4]
        #   C3 = sv[4] * sv[6] -> cost 1 (R1, ~20b!)
        C3 = sv[4] * sv[6]
        T3 = A3 * B3 + C3  # ~4.21e17 (59 bits!)
        assert T3.bit_length() == 59

        vl = max(T1, T2, T3) + 10_000_000

        # Build bloated input program (2 base ops + 1 op for '1' + 3 * ~85-op binary chains = ~260 ops)
        prog: list[list[object]] = [
            ["*", 0, 1, 8],    # v8
            ["*", 2, 3, 9],    # v9
            ["/", 0, 0, 47],   # 1
        ]
        _append_binary_chain(prog, T1, reg_one=47, reg_acc=40)
        _append_binary_chain(prog, T2, reg_one=47, reg_acc=41)
        _append_binary_chain(prog, T3, reg_one=47, reg_acc=42)
        assert len(prog) >= 240

        puzzle = _make_puzzle("bilin_59bit_forms", sv, (v8, v9, T1, T2, T3), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        iso_args = (
            "--no-skip-tiny",
            "--no-cong-fallback",
            "--no-dom-collapse",
            "--no-detach-flip",
            "--no-gcd-trunks",
            "--no-cluster-ruin",
        )
        opt_with = optimize_programs(
            [puzzle], [prog],
            engine="bilin_mitm", sa_iters=0, time_per_puzzle=6.0, seed=42,
            extra_args=iso_args,
        )[0]
        res = verify_program(puzzle, opt_with)
        assert res.valid, res.error
        # Optimal: 2 base ops + 8 (T1) + 7 (T2) + 7 (T3) = 24 ops (vs 240+ input)!
        assert len(opt_with) <= 24, f"Expected <= 24 ops via 2*2+2 / 2*1+2 / 2*2+1, got {len(opt_with)}"

        opt_without = optimize_programs(
            [puzzle], [prog],
            engine="bilin_mitm", sa_iters=0, time_per_puzzle=3.0, seed=42,
            extra_args=("--no-bilin",) + iso_args,
        )[0]
        assert verify_program(puzzle, opt_without).valid
        assert len(opt_with) < len(opt_without) - 100

    def test_shared_r1_intermediate_discount_8_to_7_ops(self) -> None:
        """Shared-R1 intermediate overlap discount turns an apparent 8-op (2*2+2) bilinear hit
        into 7 ops when A and B share the exact same R1 intermediate `r1_shared`,
        even when the input DAG already has an 8-op chain (so budget = 7 requires +1 slack)!
        """
        sv = (853, 857, 859, 863, 877, 881, 883, 887)
        # r1_shared = sv[0] * sv[1] = 731,021 (NOT in V_avail!)
        # A = r1_shared * sv[2] = 627,947,039 (~30b, cost 2!)
        # B = r1_shared * sv[3] = 630,871,123 (~30b, cost 2, SHARES r1_shared!)
        # C = (sv[4] * sv[5]) + sv[6] = 773,520 (~20b, cost 2!)
        # True unique ops = 7: r1_shared, A, B, P=A*B, r1_c, C, T=P+C!
        r1_sh = sv[0] * sv[1]
        A = r1_sh * sv[2]
        B = r1_sh * sv[3]
        r1_c = sv[4] * sv[5]
        C = r1_c + sv[6]
        T = A * B + C  # ~3.96e17 (59 bits!)
        assert T.bit_length() == 59
        vl = T + 10_000_000

        # Give input program an ALREADY-GOOD 8-op solution for T (not sharing r1_sh, using 8 ops)
        # Wait: build an 8-op valid chain for T explicitly so excl(T) == 8 -> budget == 7!
        # Let's add 1 harmless redundant op inside T's exclusive cone (different intermediate):
        #   r1_sh = sv[0] * sv[1]   (1)
        #   A = r1_sh * sv[2]       (2)
        #   tmp = sv[0] * sv[3]     (3)  <-- doesn't share r1_sh!
        #   B = tmp * sv[1]         (4)
        #   P = A * B               (5)
        #   r1_c = sv[4] * sv[5]    (6)
        #   C = r1_c + sv[6]        (7)
        #   T = P + C               (8 ops! excl(T) == 8 -> budget = 7!)
        prog: list[list[object]] = [
            ["*", 0, 1, 10],   # r1_sh
            ["*", 10, 2, 11],  # A
            ["*", 0, 3, 12],   # tmp (unshared)
            ["*", 12, 1, 13],  # B
            ["*", 11, 13, 14], # P
            ["*", 4, 5, 15],   # r1_c
            ["+", 15, 6, 16],  # C
            ["+", 14, 16, 17], # T
        ]
        assert len(prog) == 8
        puzzle = _make_puzzle("bilin_shared_r1_8to7", sv, (T,), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        opt = optimize_programs(
            [puzzle], [prog],
            engine="bilin_mitm", sa_iters=0, time_per_puzzle=5.0, seed=42,
            extra_args=(
                "--no-skip-tiny",
                "--no-cong-fallback",
                "--no-dom-collapse",
                "--no-detach-flip",
                "--no-gcd-trunks",
                "--no-cluster-ruin",
            ),
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) == 7, f"Expected shared-R1 overlap discount 8 -> 7 ops, got {len(opt)}: {opt}"


class TestExactDivAndAcyclicityGuard:
    """Exact-Div Pre-Transform (T * d_pre = A * B +- C) & 3-Leaf Acyclicity Guard on Amortized Snapshot."""

    def test_exact_div_pre_transform_t_times_d_pre(self) -> None:
        """T * 7 = A * B + C (where T itself has no cheap direct bilinear split, but X = T * 7
        equals A * B + C in 7 ops -> T = X / 7 in 8 ops), strictly beating --no-pre-div!
        """
        sv = (7, 853, 857, 859, 863, 877, 881, 883)
        # Pick A, B, C so (A * B + C) is divisible by d_pre = 7!
        A = (sv[1] * sv[2]) * sv[3]   # cost 2 (~30b)
        B = (sv[4] * sv[5]) * sv[6]   # cost 2 (~30b)
        # Find C = (sv[i] * sv[j]) +- sv[k] such that (A * B + C) % 7 == 0
        c_found = None
        for i in range(1, 8):
            for j in range(i, 8):
                r1 = sv[i] * sv[j]
                for k in range(1, 8):
                    for c_cand in (r1 + sv[k], abs(r1 - sv[k])):
                        if c_cand > 0 and (A * B + c_cand) % 7 == 0:
                            c_found = c_cand
                            break
                    if c_found is not None:
                        break
                if c_found is not None:
                    break
            if c_found is not None:
                break
        assert c_found is not None
        X = A * B + c_found
        assert X % 7 == 0
        T = X // 7  # ~56-57 bits, X = 7 * T <= vl!
        vl = X + 10_000_000

        prog: list[list[object]] = [
            ["/", 0, 0, 47],  # 1
        ]
        _append_binary_chain(prog, T, reg_one=47, reg_acc=40)
        assert len(prog) >= 75

        puzzle = _make_puzzle("bilin_exact_div_pre7", sv, (T,), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        iso_args = (
            "--no-skip-tiny",
            "--no-cong-fallback",
            "--no-dom-collapse",
            "--no-detach-flip",
            "--no-gcd-trunks",
            "--no-cluster-ruin",
        )
        opt_with = optimize_programs(
            [puzzle], [prog],
            engine="bilin_mitm", sa_iters=0, time_per_puzzle=5.0, seed=42,
            extra_args=iso_args,
        )[0]
        res = verify_program(puzzle, opt_with)
        assert res.valid, res.error
        # 2 (A) + 2 (B) + 1 (A*B) + 2 (C) + 1 (X) + 1 (T = X / 7) = 9 ops (vs 75+ input)!
        assert len(opt_with) <= 9, f"Expected <= 9 ops via T*7 exact-div pre-transform, got {len(opt_with)}"

        opt_no_pre = optimize_programs(
            [puzzle], [prog],
            engine="bilin_mitm", sa_iters=0, time_per_puzzle=3.0, seed=42,
            extra_args=("--no-pre-div",) + iso_args,
        )[0]
        assert verify_program(puzzle, opt_no_pre).valid
        assert len(opt_with) < len(opt_no_pre)

    def test_3leaf_acyclicity_guard_blocks_forbidden_snapshot_cycles(self) -> None:
        """Amortized BilinSnap contains ALL live DAG nodes (including u's ForwardCone(u)
        descendants AND target's exclusive ancestors). Construct a trap DAG where:
        - Node u has a bloated 10-op private chain, AND a ForwardCone(u) descendant `fwd = u + sv[0]`
          plus a tempting cyclic 2-op shortcut `u = (fwd - sv[0])` / `u = A_fwd * B - C` that
          exists in H_mid/H_small, while the TRUE acyclic repair uses only V_safe(u) in 6 ops!
        Verify the 3-leaf acyclicity guard rejects every cyclic slot and commits a 100% valid
        acyclic program strictly shorter than the input!
        """
        sv = (853, 857, 859, 863, 877, 881, 883, 887)
        # True acyclic Bilinear formula for u (6 ops from sv only):
        #   A = sv[0] * sv[1] (1), B = sv[2] * sv[3] (2), P = A*B (3),
        #   C = sv[4] * sv[5] + sv[6] (5), u = P + C (6 ops, ~39b!)
        A = sv[0] * sv[1]
        B = sv[2] * sv[3]
        C = sv[4] * sv[5] + sv[6]
        u_val = A * B + C
        # Downstream descendant in ForwardCone(u):
        #   fwd1 = u_val + sv[7]
        #   fwd2 = fwd1 * sv[0]   (Target 2! Depends on u!)
        fwd1 = u_val + sv[7]
        fwd2 = fwd1 * sv[0]
        vl = fwd2 + 10_000_000

        # Input DAG builds u via a bloated 55-op binary chain (private ancestors -> dom_gain(u) >= 55!)
        # AND computes fwd1, fwd2 from u -> u is LOCKED (excl(u) == 0, ForwardCone(u) = {fwd1, fwd2})!
        # In BilinSnap, fwd1 is in V_all and `u = fwd1 - sv[7]` is a 1-op CYCLIC trap in R1/H_mid!
        prog: list[list[object]] = [
            ["/", 0, 0, 47],  # 1
        ]
        _append_binary_chain(prog, u_val, reg_one=47, reg_acc=20)
        prog.append(["+", 20, 7, 21])  # fwd1 = u + sv[7]
        prog.append(["*", 21, 0, 22])  # fwd2 = fwd1 * sv[0]
        assert len(prog) >= 55

        puzzle = _make_puzzle("bilin_acyclicity_guard_trap", sv, (u_val, fwd2), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        opt = optimize_programs(
            [puzzle], [prog],
            engine="bilin_mitm", sa_iters=0, time_per_puzzle=5.0, seed=42,
            extra_args=(
                "--no-skip-tiny",
                "--no-cong-fallback",
                "--no-detach-flip",
                "--no-gcd-trunks",
                "--no-cluster-ruin",
            ),
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, f"Acyclicity guard failed: {res.error}"
        # True acyclic solution: 6 ops (u) + 2 ops (fwd1, fwd2) = 8 ops (vs 55+ input)!
        assert len(opt) <= 9, f"Expected <= 9 acyclic ops via PostDom + BilinSnap, got {len(opt)}: {opt}"


class TestMove5DetachFlipBilin:
    """Upgrade 2: Move 5 Forward-Edge Detachment & Chronological Target-Order Inversion powered by Bilin MITM."""

    def test_move5_detach_and_flip_powered_by_bilin_mitm(self) -> None:
        """Early locked target u (excl == 0, Readers(u) = {R1, R2}) is built in 45+ bloated ops,
        while R1 and R2 can be built cleanly on D_base via Bilinear MITM and u = R1 * R2 + sv[7]
        collapses to 2 ops once flipped to the end!
        Single-node PostDom CANNOT collapse u using R1, R2 (since R1, R2 are in ForwardCone(u)),
        so disabling Move 5 leaves u bloated while Move 5 unlocks the full drop!
        """
        sv = (2, 853, 857, 859, 863, 877, 881, 883)
        # R1 = (sv[1]*sv[2])*sv[3] + sv[4] (~30b, 3 ops via Bilinear MITM on sv)
        # R2 = (sv[4]*sv[5])*sv[6] + sv[7] (~30b, 3 ops via Bilinear MITM on sv)
        # u  = R1 + R2 (~31b, 1 op AFTER R1 & R2!)
        A1 = sv[1] * sv[2]
        R1 = A1 * sv[3] + sv[4]  # 627,947,902 (even)
        A2 = sv[4] * sv[5]
        R2 = A2 * sv[6] + sv[7]  # 666,786,526 (even)
        assert R2 > R1 and (R2 - R1) % 2 == 0
        diff = R2 - R1
        u_val = R1 + R2
        vl = u_val + diff + 100_000

        # Input program:
        #   1) Build diff via binary chain (target so D_base has diff!)
        #   2) Build u via bloated binary chain (~40 ops -> dom_gain(u) >= 40!)
        #   3) Derive R2 = (u + diff) / 2 and R1 = u - R2 (so Readers(u) = {R1, R2}, excl(u) == 0!)
        prog: list[list[object]] = [
            ["/", 0, 0, 47],   # reg 47 = 1
        ]
        _append_binary_chain(prog, diff, reg_one=47, reg_acc=15)   # reg 15 = diff (target!)
        _append_binary_chain(prog, u_val, reg_one=47, reg_acc=16)  # reg 16 = u_val (locked!)
        prog.append(["+", 16, 15, 17])  # u + diff = 2 * R2
        prog.append(["/", 17, 0, 18])   # R2 = (u + diff) / 2
        prog.append(["-", 16, 18, 19])  # R1 = u - R2
        in_len = len(prog)
        assert in_len >= 70

        puzzle = _make_puzzle("bilin_move5_locked_u", sv, (diff, u_val, R1, R2), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        # Without Move 5 (and without DomCone/cluster), u stays locked at ~45+ ops!
        opt_no_m5 = optimize_programs(
            [puzzle], [prog],
            engine="bilin_mitm", sa_iters=0, time_per_puzzle=3.0, seed=42,
            extra_args=("--no-skip-tiny", "--no-dom-collapse", "--no-detach-flip", "--no-gcd-trunks", "--no-cluster-ruin"),
        )[0]
        assert verify_program(puzzle, opt_no_m5).valid

        # With Move 5 enabled (DomCone off so ONLY Move 5 can uncement u!):
        opt_m5 = optimize_programs(
            [puzzle], [prog],
            engine="bilin_mitm", sa_iters=0, time_per_puzzle=6.0, seed=42,
            extra_args=("--no-skip-tiny", "--no-dom-collapse", "--no-gcd-trunks", "--no-cluster-ruin"),
        )[0]
        res = verify_program(puzzle, opt_m5)
        assert res.valid, res.error
        # Move 5 detaches {R1, R2}, rebuilds R1 (3 ops) & R2 (3 ops), flips u = R1 + R2 (1 op) -> huge drop!
        assert len(opt_m5) <= len(opt_no_m5) - 25, (
            f"Expected Move 5 to save >= 25 ops over no-M5 ({len(opt_no_m5)}), got {len(opt_m5)}"
        )


class TestGcdOfGcdsTrunkDecoder:
    """Upgrade 3: Hidden GCD-of-GCDs Trunk Decoder (Move 6 & Move 7) modeled on practice_0016."""

    def test_practice_0016_style_gcd_of_gcds_move6_and_move7(self) -> None:
        """Modeled on practice_0016 (`sv = (3, 4, 15, 16, 21)`, 2nd-level root trunk `9,180`
        synthesizable in 5 ops via `1,020 -> 9,180` directly from `sv`, bypassing an 18-op
        bloated startup prefix!). Verifies BOTH Move 6 (`--no-fresh-reset`) AND Move 7!
        """
        sv = (3, 4, 15, 16, 21)
        # 2nd-level root trunk: G = 9,180 = 2^2 * 3^3 * 5 * 17 = 1,020 * 9!
        # Notice pairwise GCDs of pairs below are:
        #   gcd(T0, T1) = 9,180 * 7 = 64,260
        #   gcd(T2, T3) = 9,180 * 11 = 100,980
        #   gcd(T4, T5) = 9,180 * 13 = 119,340
        #   and 2nd-level GCD-of-GCDs: gcd(64,260, 100,980) = 9,180!
        # Plus a second trunk G2 = 1,020 dividing T6, T7, T8 (so 2 trunks cov >= 3 triggers Move 7 too!).
        G = 9180
        G2 = 1020
        targets = (
            G * 7 * 19,    # 1,220,940
            G * 7 * 23,    # 1,477,980
            G * 11 * 17,   # 1,716,660
            G * 11 * 29,   # 2,928,420
            G * 13 * 19,   # 2,267,460
            G * 13 * 31,   # 3,699,540
            G2 * 37,       # 37,740
            G2 * 41,       # 41,820
            G2 * 43,       # 43,860
        )
        vl = max(targets) * 2 + 100_000
        puzzle = _make_puzzle("bilin_p0016_gcd_of_gcds", sv, targets, value_limit=vl)

        # Build a bloated input program with an 18+ op wasteful binary prefix building G = 9,180
        # and each target independently!
        prog: list[list[object]] = [
            ["/", 0, 0, 47],  # reg 47 = 1
        ]
        # 18-op bloated startup prefix building G = 9,180 via binary expansion!
        _append_binary_chain(prog, G, reg_one=47, reg_acc=10)
        assert len(prog) >= 18
        # Build each target via bloated binary chain (so input is ~160+ ops!)
        for idx, t in enumerate(targets):
            _append_binary_chain(prog, t, reg_one=47, reg_acc=11 + idx)
        assert verify_program(puzzle, prog).valid
        in_len = len(prog)
        assert in_len >= 150

        # 1. Test Move 6 ONLY (--no-fresh-reset, --no-bilin, --no-dom-collapse, --no-detach-flip, --no-cluster-ruin)
        opt_m6 = optimize_programs(
            [puzzle], [prog],
            engine="bilin_mitm", sa_iters=0, time_per_puzzle=5.0, seed=42,
            extra_args=(
                "--no-skip-tiny",
                "--no-fresh-reset",
                "--no-bilin",
                "--no-cong-fallback",
                "--no-dom-collapse",
                "--no-detach-flip",
                "--no-cluster-ruin",
            ),
        )[0]
        res6 = verify_program(puzzle, opt_m6)
        assert res6.valid, res6.error
        # Move 6 uncements the 9,180 & 1,020 clusters, synthesizes 1,020 -> 9,180 in 5 ops,
        # and drops 150+ ops down to <= 35 ops!
        assert len(opt_m6) <= 35, f"Expected Move 6 to crush 150+ -> <= 35 ops, got {len(opt_m6)}"

        # 2. Test Move 7 Full Trunk-First Fresh Reset (full pipeline)
        opt_m7 = optimize_programs(
            [puzzle], [prog],
            engine="bilin_mitm", sa_iters=20, time_per_puzzle=5.0, seed=42,
            extra_args=("--no-skip-tiny",),
        )[0]
        res7 = verify_program(puzzle, opt_m7)
        assert res7.valid, res7.error
        assert len(opt_m7) <= 32, f"Expected Move 7 + pipeline <= 32 ops, got {len(opt_m7)}"


class TestRobustnessAndCliIntegration:
    """Seed reproducibility, strict monotonicity, edge cases, 60-bit semiprime non-stall, and CLI logging."""

    def test_seed_reproducibility_and_strict_monotonicity(self) -> None:
        puzzles = [
            _make_puzzle("bm_repro_1", (3, 5, 11), (1003, 1019, 2027, 3041, 5059, 7079), value_limit=100000),
            _make_puzzle("bm_repro_2", (2, 7, 13, 19), (5003, 10007, 15013, 25031, 40063), value_limit=200000),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]

        run_a = optimize_programs(
            puzzles, in_progs, engine="bilin_mitm", sa_iters=30, time_per_puzzle=4.0, seed=777,
        )
        run_b = optimize_programs(
            puzzles, in_progs, engine="bilin_mitm", sa_iters=30, time_per_puzzle=4.0, seed=777,
        )
        assert run_a == run_b, "Same --seed must produce bit-for-bit identical output!"
        for p, old_p, new_p in zip(puzzles, in_progs, run_a):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) < len(old_p), f"Expected strict improvement on {p.id}"

        # Real practice monotonicity check
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        real_p = [practice["practice_0001"], practice["practice_0004"]]
        dc2_best = REPO_ROOT / "runs/20261219_140228_cpp_deep_cong_v2/submission.csv"
        if dc2_best.exists():
            sub_map = load_submission_csv(dc2_best)
            real_in = [json.loads(sub_map[p.id]) for p in real_p]
        else:
            real_in = [base.solve(p) for p in real_p]

        opt = optimize_programs(
            real_p, real_in, engine="bilin_mitm", sa_iters=20, time_per_puzzle=3.0, seed=42,
        )
        for p, old_p, new_p in zip(real_p, real_in, opt):
            r = verify_program(p, new_p)
            assert r.valid and len(new_p) <= len(old_p)

    def test_edge_cases_and_60bit_semiprime_non_stall(self) -> None:
        p1 = 900_000_041
        p2 = 950_000_023
        semi60 = p1 * p2

        puzzles = [
            _make_puzzle("bm_vl_eq_max", (5, 11), (12345, 98765, 999983), value_limit=999983),
            _make_puzzle("bm_missing_one_single", (7,), (1,), value_limit=7),
            _make_puzzle("bm_missing_one_multi", (13, 29), (1, 100, 10007), value_limit=10007),
            _make_puzzle("bm_already_covered", (4, 15, 27), (4, 27), value_limit=27),
            _make_puzzle("bm_tiny", (3, 7), (1, 17, 43, 120), value_limit=200),
            _make_puzzle("bm_small_regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
            _make_puzzle("bm_60bit_semiprime", (3, 7, 11, 19), (semi60,), value_limit=semi60),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]
        in_progs[3] = [["+", 0, 1, 3]]  # redundant op on already-covered puzzle
        for p, prog in zip(puzzles, in_progs):
            assert verify_program(p, prog).valid

        t0 = time.perf_counter()
        opt_progs = optimize_programs(
            puzzles, in_progs, engine="bilin_mitm", sa_iters=20, time_per_puzzle=2.0, seed=42,
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 18.0, f"bilin_mitm stalled ({elapsed:.2f}s)"
        for p, old_p, new_p in zip(puzzles, in_progs, opt_progs):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"{p.id} grew: {len(old_p)} -> {len(new_p)}"
        assert opt_progs[3] == []

    def test_cli_engine_bilin_mitm_history_logging(self, tmp_path: Path) -> None:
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

        runs_dir_opt = tmp_path / "runs_opt"
        out_opt = tmp_path / "opt_sub.csv"
        rc_opt = optimize_sub_main([
            "--input", str(input_csv),
            "--puzzles", str(puzzles_csv),
            "--engine", "bilin_mitm",
            "--sa-iters", "25",
            "--seed", "91",
            "--time-per-puzzle", "3.0",
            "--top-k", "2",
            "--out", str(out_opt),
            "--runs-dir", str(runs_dir_opt),
            "--best", str(best_csv),
            "--merge",
        ])
        assert rc_opt == 0

        rep_out = verify_submission_csv(puzzles_csv, out_opt)
        rep_best = verify_submission_csv(puzzles_csv, best_csv)
        rep_in = verify_submission_csv(puzzles_csv, input_csv)
        assert rep_out.valid
        assert rep_best.valid
        assert rep_out.total_instructions < rep_in.total_instructions
        assert rep_best.total_instructions == rep_out.total_instructions

        history_path = runs_dir_opt / "history.jsonl"
        assert history_path.exists()
        lines = [json.loads(ln) for ln in history_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 1
        assert lines[0]["solver"] == "cpp_bilin_mitm"
        assert lines[0]["seed"] == 91
        assert lines[0]["params"]["engine"] == "bilin_mitm"
        assert lines[0]["params"]["sa_iters"] == 25
        assert "per_family" in lines[0]
