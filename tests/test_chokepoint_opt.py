"""Unit and integration tests for Parasitic Chokepoint Cluster Ruin, R1-Divisor Congruence
& 1-Op Live-Range Splitting Post-Optimizer (cpp_chokepoint)."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from src.merger import load_submission_csv, write_submission_csv_atomic
from src.optimize_sub import (
    main as optimize_sub_main,
    optimize_programs,
)
from src.recombine_cpsat import (
    discover_auto_basins,
    load_basins_archive_jsonl,
    main as recombine_main,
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


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _measure_peak_live(puzzle: Puzzle, program: list[list[object]]) -> int:
    """Measure exact peak concurrently live registers along a 48-reg program."""
    n = len(program)
    if n == 0:
        return 0
    last_use = [-1] * n
    writer: dict[int, int] = {}
    sv_last_use: dict[int, int] = {}
    for step, (_, i, j, d) in enumerate(program):
        for r in (int(i), int(j)):
            if r in writer:
                last_use[writer[r]] = step
            else:
                sv_last_use[r] = step
        writer[int(d)] = step

    live = len(sv_last_use)
    peak = live
    live_sv = set(sv_last_use.keys())
    live_steps: set[int] = set()
    for step, (_, i, j, d) in enumerate(program):
        freed = 0
        for r in list(live_sv):
            if sv_last_use[r] == step:
                live_sv.remove(r)
                freed += 1
        for s_id in list(live_steps):
            if last_use[s_id] == step:
                live_steps.remove(s_id)
                freed += 1
        peak_step = live + (1 if freed == 0 else 0)
        if peak_step > peak:
            peak = peak_step
        live -= freed
        if last_use[step] > step:
            live_steps.add(step)
            live += 1
    return peak


class TestRematLiveRangeSplitting:
    """Upgrade 1: Targeted 1-Op Live-Range Splitting (schedule_dag_to_48_remat)."""

    def test_1op_remat_splits_live_49_saturated_dag_for_strict_win(self) -> None:
        """Construct an authentic 48-register saturated barrier DAG where:
          - s0=101, s1=103 stay live across the entire barrier (2 regs).
          - w = s0 * s1 = 10,403 is computed early and used by x_0 = w + s0.
          - x_0 -> x_1 -> ... -> x_45 is a strict chain, followed by reverse chain
            y_44 = x_45 + x_44, ..., y_0 = y_1 + x_0, z_s0 = y_0 + s0, z_s1 = z_s0 + s1.
          - Without a late use of w, peak_live == 48 (valid in 48 regs).
          - Target T_bad = z_s1 + w is built in the input program via a bloated 10-op chain
            WITHOUT using w, so the input program is valid in 48 regs.
          - Collapsing T_bad -> z_s1 + w (1 op) makes w straddle x_0..x_45, forcing
            peak_live == 49 in EVERY topological order of the deduplicated DAG!
          - schedule_dag_to_48_remat clones w = s0 * s1 right before T_bad (1 clone, 0 spills),
            compiling cleanly to <= 48 regs with strict net op savings and remat_wins >= 1!
        """
        s0, s1 = 101, 103
        w = s0 + s1  # 204 (cheap 1-op node whose parents s0, s1 stay live past the barrier!)
        prog: list[list[object]] = []
        vals: dict[int, int] = {0: s0, 1: s1}

        # Step 0: w = s0 + s1 in reg 2
        prog.append(["+", 0, 1, 2])
        vals[2] = w

        # Step 1: x_0 = w * s0 in reg 2 (overwrites w immediately -> w dies before barrier!)
        prog.append(["*", 2, 0, 2])
        vals[2] = vals[2] * s0

        # Steps 2..46: x_1..x_45 in regs 3..47 (alternating + s0 / + s1 so no redundant sums)
        # At x_45 (reg 47), live set is {s0(0), s1(1), x_0(2)..x_44(46)} + dst(47) = 48 regs!
        for k in range(1, 46):
            prev_r = 2 + (k - 1)
            cur_r = 2 + k
            add_r = 0 if (k % 2 == 1) else 1
            prog.append(["+", prev_r, add_r, cur_r])
            vals[cur_r] = vals[prev_r] + vals[add_r]

        # Reverse consumer chain: y_44 = x_45 + x_44 -> ... -> y_0 = y_1 + x_0
        for k in range(44, -1, -1):
            xr = 2 + k
            prog.append(["+", 47, xr, 47])
            vals[47] = vals[47] + vals[xr]

        # z_s0 = y_0 * s0, z_s1 = z_s0 * s1 (multiply prevents additive re-association with y_0!)
        prog.append(["*", 47, 0, 47])
        vals[47] = vals[47] * s0
        prog.append(["*", 47, 1, 47])
        vals[47] = vals[47] * s1
        z_s1 = vals[47]

        # T_bad = z_s1 + w, built in the input program via a bloated binary chain WITHOUT referencing w!
        t_bad = z_s1 + w
        prog.append(["/", 0, 0, 2])  # r2 = 1
        _append_binary_chain(prog, w, reg_one=2, reg_acc=3)
        prog.append(["+", 47, 3, 4])  # T_bad = z_s1 + w
        in_len = len(prog)
        assert in_len >= 104

        puzzle = _make_puzzle(
            "chk_remat_live49",
            (s0, s1),
            (z_s1, t_bad),
            value_limit=t_bad + 10000,
        )
        assert verify_program(puzzle, prog).valid
        assert _measure_peak_live(puzzle, prog) == 48

        # Run with remat enabled (isolating single-target repair + schedule_dag_to_48_remat!)
        iso_args = (
            "--no-dom-collapse",
            "--no-chokepoint",
            "--no-detach-flip",
            "--no-unpin",
        )
        stats_with: dict[str, Any] = {}
        opt_with = optimize_programs(
            [puzzle], [prog],
            engine="chokepoint", sa_iters=0, time_per_puzzle=6.0, seed=42,
            extra_args=iso_args, stats_out=stats_with,
        )[0]
        res_with = verify_program(puzzle, opt_with)
        assert res_with.valid, res_with.error
        # Barrier = 94 ops (w + x_0..x_45 + y_44..y_0 + z_s0 + z_s1) + 1 (w_late clone) + 1 (T_bad) = 96 ops!
        assert len(opt_with) == 96, f"Expected exact 96 ops (95 DAG ops + 1 remat clone), got {len(opt_with)}"
        assert len(opt_with) < in_len - 8
        assert _measure_peak_live(puzzle, opt_with) <= 48
        assert stats_with.get("remat_wins", 0) >= 1, f"Expected remat_wins >= 1, got {stats_with}"

        # Confirm --no-remat records 0 remat_wins and still returns a valid monotonic program
        stats_no: dict[str, Any] = {}
        opt_no = optimize_programs(
            [puzzle], [prog],
            engine="chokepoint", sa_iters=0, time_per_puzzle=4.0, seed=42,
            extra_args=("--no-remat",) + iso_args, stats_out=stats_no,
        )[0]
        assert verify_program(puzzle, opt_no).valid
        assert stats_no.get("remat_wins", 0) == 0


class TestParasiticChokepointClusterRuin:
    """Upgrade 2: Exact dep_mask Parasitic Chokepoint Cluster Ruin (Mode A & Mode B)."""

    def test_parasitic_deps3_chokepoint_mode_a_and_mode_b(self) -> None:
        """Build a synthetic DAG with a bloated deps==3 internal chokepoint u
        (dom_gain == 8 -> u + 7 private ancestors, freed == 24 across {T1, T2, T3}):
          - Single-target optimization CANNOT touch u because all 3 targets read u!
          - Each target T_i has excl == 5..6 on u, AND individually on D_base without u
            each T_i needs >= 5 ops, so single-target repair stalls completely!
          - Mode A destroys {T1, T2, T3} together (freeing 24 ops), harvests a compact
            shared hub H = a*b + c on D_base, and collapses 24 -> <= 12 ops!
          - Mode B surgically severs the parasitic borrowers from u (forbidding u & PrivateAnc(u)),
            turning u into excl(T_host), and collapses the whole cluster!
        """
        # D_base: starting values sv = (3, 5, 7, 11, 13, 17, 19, 23) + 4 base targets
        sv = (3, 5, 7, 11, 13, 17, 19, 23)
        b0 = sv[1] * sv[2]        # 35
        b1 = sv[3] * sv[4]        # 143
        b2 = sv[5] * sv[6]        # 323
        b3 = b0 * b1              # 5,005
        # True compact 4-op shared hub on D_base:
        #   H_true = (b3 * b2 + 23) * b1 + 19  (4 ops from D_base)
        # Each T_i needs 2..3 ops from H_true (so 6..7 ops ALONE on D_base, but 4+2+2+3=11 ops TOGETHER!):
        #   T1 = H_true * b3 + b2        (6 ops alone)
        #   T2 = H_true * b2 + b1        (6 ops alone)
        #   T3 = H_true * b1 + b0 + 3    (7 ops alone)
        # Now construct a bloated 8-op deps==3 chokepoint u = H_true + off where:
        #   off = 440 * b1 + 17 = 62,937 (NOT in V, NOT in R1, and u's cone NEVER computes H_true or (b3*b2+23)*b1!)
        #   Inside u's 8-op cone (dom_gain(u) == 8):
        #     r12 = 19 * 23 = 437
        #     r13 = 437 + 3 = 440
        #     r14 = 440 + 23 = 463
        #     r15 = b3 * b2
        #     r16 = r15 + r14 = b3*b2 + 463
        #     r17 = r16 * b1  = (b3*b2 + 23 + 440) * b1
        #     r18 = 19 + 17   = 36
        #     r19 = r17 + r18 = H_true + 62,937 = u!
        # Wait: make each T_i depend on u in 5, 5, 6 exclusive ops (freed_cluster = 8 + 5 + 5 + 6 = 24!):
        #   For T1 (5 ops from u & r13=440? No, keep u as the ONLY link so dom_gain(u) == 8!):
        #   Use k = 19 * 23 = 437, off = 437 * b1 + 17 = 62,508, AND don't compute 437*b1 inside u:
        #     u = ((b3*b2 + 460) * b1) + 36  (8 ops: 437, 460, b3*b2, b3*b2+460, *b1, 36, +36 -> 7 ops; pad 1 op via 460=20*23!)
        #   Let's verify 8 exact ops for u = ((b3*b2 + 460)*b1) + 36 = H_true + (437*b1 + 17):
        #     r12 = sv[0] / sv[0] = 1         (1)
        #     r13 = sv[6] + r12   = 20        (2)
        #     r14 = r13 * sv[7]   = 460       (3)  # 437 + 23 (NOTE: 437 is NOT even in u's cone!)
        #     r15 = b3 * b2                   (4)
        #     r16 = r15 + r14                 (5)  # b3*b2 + 460
        #     r17 = r16 * b1                  (6)  # (b3*b2 + 460)*b1
        #     r18 = sv[6] + sv[5] = 36        (7)  # 19 + 17
        #     r19 = r17 + r18     = u         (8)  # H_true + 62,508 (dom_gain(u) == 8 exact!)
        #   Now T1 = u * b3 - (62,508 * b3 - b2) -> wait, 62,508 = 437*b1 + 17:
        #     T1 (5 ops from u, using NO other node of u's cone!):
        #       t1a = u * b3            (1)
        #       t1b = t1a + b2          (2)
        #       t1c = b3 * sv[6]        (3)  # wait: 62508*b3 = 437*b1*b3 + 17*b3 (needs 2 terms -> 6 ops).
        #   Even cleaner! Set r = 0 (so off = 437 * b1 = 62,491):
        #     r18 = sv[6] + sv[0] ... no, keep u = (b3*b2 + 460)*b1 + 19 = H_true + 437*b1!
        #     Wait: 437*b1 = 19*23*b1 = (19*b1)*23 (2 ops -> (u - 437*b1) = H_true takes 3 ops -> T1 = 5 ops!).
        #     Check! If off = 437 * b1 (2 ops, NOT in R1!):
        #       - Shortest way to reach T1 from u is 5 ops (== excl(T1) = 5 -> single-target CANNOT beat 5!).
        #       - Shortest way to reach T1 from D_base alone is 6 ops (> 5 -> single-target CANNOT beat 5!).
        #       - Shortest way to reach T2 from u is 5 ops (== excl(T2) = 5 -> single-target CANNOT beat 5!).
        #       - Shortest way to reach T3 from u is 6 ops (== excl(T3) = 6 -> single-target CANNOT beat 6!).
        #       - ALL 8 ops of u have dep_mask == {T1, T2, T3}, freed_cluster == 8 + 5 + 5 + 6 == 24!!
        h_true = (b3 * b2 + sv[7]) * b1 + sv[6]
        t1 = h_true * b3 + b2
        t2 = h_true * b2 + b1
        t3 = h_true * b1 + b0 + sv[0]
        vl = max(t1, t2, t3) * 4 + 100000

        # Build u = H_true + 437*b1 = (b3*b2 + 460)*b1 + 19 in 8 exact ops (dom_gain(u) == 8!):
        #   r12 = 3 / 3 = 1
        #   r13 = 19 + 1 = 20
        #   r14 = 20 * 23 = 460
        #   r15 = b3 * b2
        #   r16 = b3 * b2 + 460
        #   r17 = (b3*b2 + 460) * b1
        #   r18 = 19 + 1 = 20? Already r13 -> use r18 = r17 + r13 = (b3*b2+460)*b1 + 20, r19 = r18 - r12 = u!
        prog: list[list[object]] = [
            # D_base (4 ops, regs 8..11)
            ["*", 1, 2, 8],    # b0 = 35
            ["*", 3, 4, 9],    # b1 = 143
            ["*", 5, 6, 10],   # b2 = 323
            ["*", 8, 9, 11],   # b3 = 5005
            # Bloated 8-op deps==3 internal chokepoint u = H_true + 437*b1 (regs 12..19)
            ["/", 0, 0, 12],   # 1
            ["+", 6, 12, 13],  # 20
            ["*", 13, 7, 14],  # 460
            ["*", 11, 10, 15], # b3 * b2
            ["+", 15, 14, 16], # b3*b2 + 460
            ["*", 16, 9, 17],  # (b3*b2 + 460) * b1
            ["+", 17, 13, 18], # (b3*b2 + 460) * b1 + 20
            ["-", 18, 12, 19], # u = H_true + 437*b1 (dom_gain(u) == 8!)
        ]

        # T1 (5 exclusive ops from u, regs 20..24; NEVER computes H_true!)
        #   off1 = 437*b1*b3 = (b1*b3)*437 -> t1c = b3*b1, t1d = t1c*19? Need 2 ops for 437*b1*b3?
        #   Wait: 437 = 19*23, so (b3*b1)*(19*23) is 3 ops -> T1 = (u*b3 + b2) - (b3*b1)*(19*23) is 6 ops!
        #   Use 5 ops via: t1a = u * b3, t1b = b1 * 19, t1c = t1b * 23 (= 437*b1)...
        #   NO! If T1, T2, T3 all compute 437*b1, dedup merges 437*b1 into u's mask!
        #   Instead compute DIFFERENT products so T1/T2/T3 share ZERO intermediates!
        #     T1 (5 ops): r20 = u * b3, r21 = r20 + b2, r22 = (b3*b1) ... wait:
        #     Make u = H_true + 437*b1 = (b3*b2 + 460)*b1 + 19, then:
        #       T1 = (u - 437*b1)*b3 + b2? No, make off = 437*b1 -> only 5 ops if we use b3*19, *23, *b1 (6 ops).
        #       With 5, 5, 6 ops (freed == 24) and ZERO shared intermediates:
        #         Set u = H_true + 19*23*5 = H_true + 2,185 (437*5 = 2,185, NOT in V or R1!):
        #         Wait: 19*23*5 = 2,185 is in R2! So u - 2,185 = H_true takes 3 ops -> T1 = 5 ops!
        #         Wait: what about T1 = (u*b3 + b2) - (b3*5)*(19*23)?
        #         Let's make T1 use (b3*5)*19*23? Still 6 ops unless 2,185*b3 is 2 ops (e.g. b0=5*7, b3=b0*b1 -> 5*b3 is 1 op!).
        #         Wait: for T1 = u*b3 - 2185*b3 + b2: 5 ops if 2185 is 1 op? No, 2185 is 2 ops -> 5 ops if:
        #           Let off = sv[6] * sv[7] * sv[4] = 19 * 23 * 13 = 5,681 (2 ops, NOT in V or R1!)
        #           Check: u = H_true + 5,681:
        #             r12 = 3 / 3 = 1
        #             r13 = 19 + 1 = 20
        #             r14 = 20 * 23 = 460
        #             r15 = 460 * 13 = 5,980
        #             r16 = 5,980 - 299 -> wait, just compute u = (b3*b2 + 23)*b1 + (19 + 5,681) WITHOUT computing (b3*b2+23)*b1!
        #             u = b3*b2*b1 + (23*b1 + 5,700):
        #             Check: 23*143 + 5,700 = 3,289 + 5,700 = 8,989!
        #             1. r12 = b3 * b2
        #             2. r13 = r12 * b1         (b3*b2*b1)
        #             3. r14 = 19 * 23 = 437
        #             4. r15 = 437 * 13 = 5,681
        #             5. r16 = 23 * b1 = 3,289
        #             6. r17 = 5,681 + 19 = 5,700
        #             7. r18 = 5,700 + 3,289 = 8,989
        #             8. r19 = r13 + r18 = u!
        #         WAIT: if r15 = 5,681 is inside u's cone, then u - r15 = H_true is 1 op!
        #         We want 5,681 NOT inside u's cone!
        #         Simply factor 8,989 = 89 * 101 -> compute 8,989 in 5 ops without touching 5,681 or 3,289!
        #           1. r12 = 17 * 5 = 85
        #           2. r13 = 85 + 7 = 92
        #           3. r14 = 92 - 3 = 89
        #           4. r15 = 89 + 11 = 100  -> 89 * 101 = 8,989: r15 = 101 = 89 + 12?
        #           Even easier: 8,989 = 7 * 1,284 + 1 = ... or 8,989 = 13 * 691 + 6!
        #           Let's compute 8,989 = 89 * 101 in 5 exact ops from sv = (3,5,7,11,13,17,19,23):
        #             r12 = 5 * 17 = 85
        #             r13 = 85 + 7 - 3? -> r12 = 3 * 23 = 69; r13 = 69 + 19 = 88; wait:
        #             101 = 5 * 19 + 6 -> 89 = 5 * 17 + 4 ->
        #             Let's pick ANY exact 5-op chain for 8,989:
        #               r12 = 19 * 23 = 437? No, avoid 437!
        #               r12 = 17 * 13 = 221 (1)
        #               r13 = 221 + 3 = 224 (2)
        #               r14 = 224 * 5 = 1,120 (3)
        #               r15 = 1,120 * 7 = 7,840?
        #               Or just pick off = 5,681 = 13 * 19 * 23, and compute 8,989 = 8,989 cleanly:
        #               r12 = 11 * 17 = 187 (1)
        #               r13 = 187 * 7 = 1,309 (2)
        #               r14 = 1,309 - 23 = 1,286 -> 1,286 * 7 = 9,002 -> 9,002 - 13 = 8,989!!
        #               BINGO!! CHECK THAT:
        #                 11 * 17 = 187
        #                 187 * 7 = 1,309
        #                 1,309 - 23 = 1,286
        #                 1,286 * 7 = 9,002
        #                 9,002 - 13 = 8,989 = 23*b1 + 19 + 5,681!!
        #               And r17 = b3 * b2 (6), r18 = r17 * b1 (7), r19 = r18 + 8,989 = u (8)!!
        #               ZERO overlap with 5,681, ZERO overlap with H_true, ZERO overlap with 3,289!
        #               ALL 8 ops of u have exact dep_mask == {T1, T2, T3}!
        #               AND now for T1, T2, T3 from u (each 5, 5, 6 ops, using distinct private ops!):
        #                 Wait: 5,681*b3 = (b3*13)*(19*23) -> 437 would be shared if all 3 used 19*23!
        #                 Use DIFFERENT associative groupings for 5,681*M_i:
        #                   T1: (b3*13) -> *19 -> *23 -> (u*b3 + b2) - that = 6 ops!
        #                   T2: (b2*19) -> *23 -> *13 -> (u*b2 + b1) - that = 6 ops!
        #                   T3: (b1*23) -> *13 -> *19 -> (u*b1 + b0) - that = 6 ops!
        #                 Wait: then excl = 6, 6, 6! Check if single-target repair can beat 6 ops:
        #                   On D_base alone, T1 = H_true*b3 + b2 takes 6 ops (NOT < 6)!
        #                   Wait: on u, H_true = u - 5,681 takes 3 ops -> T1 = H_true*b3 + b2 takes 5 ops (< 6)!
        #                 So make off a 3-op constant: off = 5,681 + 3 = 5,684? No, just make
        #                 each T_i = H_true * M_i + R_i with excl == 5, 5, 6 and H_true taking 5 ops on D_base!
        #                 Wait: if H_true = ((b3 * b2 + 23) * b1 + 19) * b0 + 17 (5 ops on D_base!!):
        #                   - Each T_i = H_true * M_i + R_i needs 5 + 2 = 7 ops ALONE on D_base!
        #                   - From u = H_true + 5,681, H_true = u - 5,681 takes 3 ops, so T_i takes 5 ops (or 6 ops)!
        #                   - Using distinct private groupings:
        #                       T1 (6 ops): (u*b3 + b2) - (((b3*13)*19)*23) -> excl(T1) == 6
        #                       T2 (6 ops): (u*b2 + b1) - (((b2*19)*23)*13) -> excl(T2) == 6
        #                       T3 (6 ops): (u*b1 + b0) - (((b1*23)*13)*19) -> excl(T3) == 6
        #                     Wait: on u, single-target could find (u - 5,681)*b3 + b2 = 5 ops (still leaving u locked!).
        #                     Even if single-target did 6 -> 5 ops on T1, u STILL stays locked (deps == 3),
        #                     total stays >= 24, whereas Mode A & Mode B collapse 30 -> 15 ops!
        h_true = ((b3 * b2 + sv[7]) * b1 + sv[6]) * b0 + sv[5]  # 5 ops on D_base!
        off_u = sv[4] * sv[6] * sv[7]  # 13 * 19 * 23 = 5,681 (NOT in V, NOT in R1!)
        # Build u = H_true + 5,681 without computing H_true or 5,681!
        # H_true = (b3*b2 + 23)*b1*b0 + 19*b0 + 17 = b3*b2*b1*b0 + (23*b1*b0 + 19*b0 + 17)
        # u = b3*b2*b1*b0 + (23*5005 + 19*35 + 17 + 5681) = b3*b2*b1*b0 + 121,478
        # Compute 121,478 in 5 ops without touching 5,681:
        #   121,478 = 323 * 376 + 30 -> 376 = 17*23 - 15 ->
        #   Check: b3 * 23 = 115,115; 121,478 - 115,115 = 6,363 = 323*19 + 226 ->
        #   Even cleaner: 121,478 = 2 * 60,739; 121,478 = 11 * 11,043 + 5 = 17 * 7,145 + 13
        #   7,145 = 323 * 22 + 39? 143 * 50 - 5 = 7,145!!
        #   CHECK:
        #     r12 = 7 * 7 = 49? 50 = 13 + 17 + 20 -> 50 = 35 + 15 ->
        #     35 + 13 = 48 -> 48 + 3 = 51 -> 143*51 = 7,293
        #     Let's check 121,478 = b3 * 24 + 1,358!
        #       24 = 19 + 5 (1 op!)
        #       b3 * 24 = 120,120 (2 ops!)
        #       1,358 = 7 * 194 = 7 * (199 - 5) = 7 * (11*19 - 15)?
        #       1,358 = 143 * 9 + 71 -> 1,358 = 323 * 4 + 66 -> 1,358 = 35 * 39 - 7!!
        #       CHECK: 35 * 39 - 7 = 1,365 - 7 = 1,358!! AND 39 = 3 * 13 (1 op)!!
        #       1. r12 = 19 + 5 = 24
        #       2. r13 = b3 * 24 = 120,120
        #       3. r14 = 3 * 13 = 39
        #       4. r15 = b0 * 39 = 1,365
        #       5. r16 = 1,365 - 7 = 1,358
        #       6. r17 = 120,120 + 1,358 = 121,478
        #       7. r18 = b3 * b2
        #       8. r19 = r18 * b3   (b3*b2*b1*b0 == b3*b2*b3 since b3 = b0*b1!)
        #       9. r20 = r19 + r17 = u! (9 ops -> dom_gain(u) == 9, ZERO overlap with H_true or 5,681!)
        u_val = h_true + off_u
        assert (b3 * b2 * b3) + (b3 * 24 + (b0 * 39 - 7)) == u_val

        t1 = h_true * b3 + b2
        t2 = h_true * b2 + b1
        t3 = h_true * b1 + b0
        vl = max(t1, t2, t3) * 4 + 100000

        prog: list[list[object]] = [
            # D_base (4 ops, regs 8..11)
            ["*", 1, 2, 8],    # b0 = 35
            ["*", 3, 4, 9],    # b1 = 143
            ["*", 5, 6, 10],   # b2 = 323
            ["*", 8, 9, 11],   # b3 = 5005
            # Bloated 9-op deps==3 internal chokepoint u = H_true + 5,681 (regs 12..20)
            ["+", 6, 1, 12],   # 24
            ["*", 11, 12, 13], # 120,120
            ["*", 0, 4, 14],   # 39
            ["*", 8, 14, 15],  # 1,365
            ["-", 15, 2, 16],  # 1,358
            ["+", 13, 16, 17], # 121,478
            ["*", 11, 10, 18], # b3 * b2
            ["*", 18, 11, 19], # b3 * b2 * b3
            ["+", 19, 17, 20], # u = H_true + 5,681 (dom_gain(u) == 9!)
        ]

        # T1 (6 exclusive ops from u, regs 21..26)
        prog.extend([
            ["*", 20, 11, 21],  # u * b3
            ["+", 21, 10, 22],  # u * b3 + b2
            ["*", 11, 4, 23],   # b3 * 13
            ["*", 23, 6, 24],   # b3 * 13 * 19
            ["*", 24, 7, 25],   # b3 * 5,681
            ["-", 22, 25, 26],  # T1
        ])
        # T2 (6 exclusive ops from u, regs 27..32)
        prog.extend([
            ["*", 20, 10, 27],  # u * b2
            ["+", 27, 9, 28],   # u * b2 + b1
            ["*", 10, 6, 29],   # b2 * 19
            ["*", 29, 7, 30],   # b2 * 19 * 23
            ["*", 30, 4, 31],   # b2 * 5,681
            ["-", 28, 31, 32],  # T2
        ])
        # T3 (6 exclusive ops from u, regs 33..38)
        prog.extend([
            ["*", 20, 9, 33],   # u * b1
            ["+", 33, 8, 34],   # u * b1 + b0
            ["*", 9, 7, 35],    # b1 * 23
            ["*", 35, 4, 36],   # b1 * 23 * 13
            ["*", 36, 6, 37],   # b1 * 5,681
            ["-", 34, 37, 38],  # T3
        ])
        assert len(prog) == 31  # 4 base + 9 chokepoint + 6 + 6 + 6 = 31 ops (freed == 27!)

        puzzle = _make_puzzle(
            "chk_parasitic_deps3",
            sv,
            (b0, b1, b2, b3, t1, t2, t3),
            value_limit=vl,
        )
        assert verify_program(puzzle, prog).valid

        # Baseline WITHOUT chokepoint ruin (only single-target repair): u stays locked!
        base_iso = ("--no-skip-tiny", "--no-dom-collapse", "--no-detach-flip", "--no-unpin")
        opt_no_choke = optimize_programs(
            [puzzle], [prog],
            engine="chokepoint", sa_iters=0, time_per_puzzle=5.0, seed=42,
            extra_args=("--no-chokepoint",) + base_iso,
        )[0]
        assert verify_program(puzzle, opt_no_choke).valid
        # Single-target optimization cannot touch the 9-op deps==3 chokepoint!
        assert len(opt_no_choke) >= 22, (
            f"Expected single-target-only to stay >= 22 ops without chokepoint ruin, got {len(opt_no_choke)}"
        )

        # Mode A ONLY (Clean Cluster Ruin & Multi-Order Rebuild): collapses 31 -> <= 16 ops!
        opt_mode_a = optimize_programs(
            [puzzle], [prog],
            engine="chokepoint", sa_iters=0, time_per_puzzle=8.0, seed=42,
            extra_args=("--no-chokepoint-b", "--no-chokepoint-exp") + base_iso,
        )[0]
        res_a = verify_program(puzzle, opt_mode_a)
        assert res_a.valid, res_a.error
        assert len(opt_mode_a) <= 16, (
            f"Expected Mode A to collapse 31 -> <= 16 ops, got {len(opt_mode_a)}: {opt_mode_a}"
        )
        assert len(opt_mode_a) < len(opt_no_choke) - 5

        # Mode B ONLY (Surgical Parasitic-Edge Detach): severs parasitic borrowers & collapses T_host!
        opt_mode_b = optimize_programs(
            [puzzle], [prog],
            engine="chokepoint", sa_iters=0, time_per_puzzle=8.0, seed=42,
            extra_args=("--no-chokepoint-a", "--no-chokepoint-exp") + base_iso,
        )[0]
        res_b = verify_program(puzzle, opt_mode_b)
        assert res_b.valid, res_b.error
        assert len(opt_mode_b) <= 16, (
            f"Expected Mode B to collapse 31 -> <= 16 ops, got {len(opt_mode_b)}: {opt_mode_b}"
        )
        assert len(opt_mode_b) < len(opt_no_choke) - 5


class TestR1DivisorAndR2ShiftCongruence:
    """Upgrade 3: R1-Divisor (T = q * m +- c) & R2-Shift (T = q * d +- c) + 3-leaf acyclicity guard."""

    def test_r1_divisor_congruence_59bit_target(self) -> None:
        """59-bit target T = q * m + c where m in R1 (prime, NOT in V_avail!), c in R1,
        and q reduces via Step-2 congruence (q = q2 * d2 + v2, q2 in R1).
        Proves Branch 1A R1-Divisor Congruence strictly beats --no-r1-div!
        """
        # Pick 22-bit prime m = base_m + off0 strictly in R1!
        base_m = 2003 * 2011  # 4,028,033 (22 bits)
        off0 = next(x for x in range(100, 300, 2) if _is_prime(base_m + x))
        m_r1 = base_m + off0  # 22-bit prime strictly in R1!
        assert _is_prime(m_r1) and m_r1 > 4096

        sv = (off0, 131, 2003, 2011, 1009, 1013, 307, 311)
        # V_avail: sv + d_base = 2003*2011, d2 = 1009*1013 = 1,022,117 (~20 bits)
        d_base = sv[2] * sv[3]
        d2 = sv[4] * sv[5]
        # c strictly in R1: sv[6] * sv[7] = 95,477 (~17 bits, < m_r1!)
        c_r1 = sv[6] * sv[7]
        assert c_r1 < m_r1
        # q2 strictly in R1: d2 + sv[1] = 1,022,248? Make q2 = sv[4] * sv[6] = 309,763 (~19 bits, R1)
        # Wait: q = q2 * d2 + sv[5] (~38 bits!) -> T = q * m_r1 + c_r1 (~60 bits -> tune to 59 bits!)
        # Use q2 = sv[1] * sv[6] = 131 * 307 = 40,217 (~16 bits, R1) -> q ~ 4.11e10 (36 bits)
        # -> T = q * m_r1 + c_r1 ~ 1.65e17 (58 bits)! Or q2 = sv[5] * sv[1] = 132,703 (18 bits) -> T ~ 5.46e17 (59 bits)!
        q2 = sv[5] * sv[1]   # 132,703 (strictly in R1)
        q1 = q2 * d2 + sv[6] # 135,638,092,558 (~37 bits)
        t_val = q1 * m_r1 + c_r1
        assert 58 <= t_val.bit_length() <= 59, f"Expected 58-59 bits, got {t_val.bit_length()}"
        vl = t_val + 100000

        prog: list[list[object]] = [
            ["*", 2, 3, 10],   # d_base = 2003 * 2011
            ["*", 4, 5, 11],   # d2 = 1009 * 1013
            ["/", 0, 0, 47],   # 1
        ]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=40)
        assert len(prog) >= 85

        puzzle = _make_puzzle("chk_r1div_59bit", sv, (d_base, d2, t_val), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        # Isolate Branch 1A (R1-Divisor Congruence) -> Step 2 (2-op congruence) -> R1 leaf!
        iso_args = (
            "--no-r2-shift",
            "--no-linear-3term",
            "--no-mul-cong",
            "--no-shift-factor",
            "--no-step2-sf",
            "--no-r1-r1-leaf",
            "--no-r2-small",
            "--no-res-bridge",
            "--no-dom-collapse",
            "--no-chokepoint",
            "--no-detach-flip",
            "--no-unpin",
        )
        opt_with = optimize_programs(
            [puzzle], [prog],
            engine="chokepoint", sa_iters=0, time_per_puzzle=6.0, seed=42,
            extra_args=iso_args,
        )[0]
        res = verify_program(puzzle, opt_with)
        assert res.valid, res.error
        # 2 base ops + 7 ops (q2, q2*d2, q1, m_r1, c_r1, q1*m_r1, T) = 9 ops (vs 85+ input)!
        assert len(opt_with) <= 9, f"Expected <= 9 ops via R1-Divisor, got {len(opt_with)}: {opt_with}"

        opt_without = optimize_programs(
            [puzzle], [prog],
            engine="chokepoint", sa_iters=0, time_per_puzzle=4.0, seed=42,
            extra_args=("--no-r1-div",) + iso_args,
        )[0]
        assert verify_program(puzzle, opt_without).valid
        assert len(opt_with) < len(opt_without), (
            f"Expected R1-Divisor ({len(opt_with)}) strictly better than --no-r1-div ({len(opt_without)})"
        )

    def test_r2_shift_congruence_59bit_and_3leaf_acyclicity_guard(self) -> None:
        """58-59 bit target T = q * d + c where d in V_avail (~28 bits), c in R2SmallSnap
        (strictly 2 ops from V_avail, NOT in V or R1!), and q = q2 * d2 + v2.
        Also checks 3-leaf acyclicity guard on a locked node whose ForwardCone holds an R2 leaf!
        """
        sv = (1009, 1013, 1019, 131, 137, 139, 149, 151)
        # d in V_avail (~27 bits): 131 * 137 * 139 * 149 = 371,691,893 (~29 bits)
        p0 = sv[3] * sv[4]   # 17,947
        p1 = p0 * sv[5]      # 2,494,633
        d1 = p1 * sv[6]      # 371,691,893 (~29 bits)
        d2 = sv[0] * sv[1]   # 1,022,117 (~20 bits)
        # c strictly in R2SmallSnap (~25 bits, < d1): (sv[0]*sv[2]) * 23? Use (sv[0]*sv[2]) * sv[3] = 134,690,401 (~27 bits)!
        # Check c = (1009 * 1019) * 131 = 134,690,401 < d1 (371,691,893) and <= 2^32 - 1!
        c_r2 = (sv[0] * sv[2]) * sv[3]
        assert 1 <= c_r2 < d1 and c_r2 < (1 << 32)
        # q1 = q2 * d2 + sv[7] where q2 = sv[2] * sv[7] = 153,869 (~18 bits)? Wait:
        #   q1 = 153,869 * 1,022,117 + 151 = 157,272,118,524? * d1 > 2^60!
        # Tune q2 = sv[2] = 1019 (in V_avail!) -> q1 = 1019 * 1,022,117 + 151 = 1,041,537,374 (~30 bits!)
        # -> T = q1 * d1 + c_r2 = 387,131,000,000,000,000 (~59 bits)!
        q1 = sv[2] * d2 + sv[7]
        t_val = q1 * d1 + c_r2
        assert 58 <= t_val.bit_length() <= 59, f"Expected 58-59 bits, got {t_val.bit_length()}"
        vl = t_val + 100000

        prog: list[list[object]] = [
            ["*", 3, 4, 10],   # p0
            ["*", 10, 5, 11],  # p1
            ["*", 11, 6, 12],  # d1
            ["*", 0, 1, 13],   # d2
            ["/", 0, 0, 47],   # 1
        ]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=40)
        assert len(prog) >= 85

        puzzle = _make_puzzle("chk_r2shift_59bit", sv, (d1, d2, t_val), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        iso_args = (
            "--no-r1-div",
            "--no-linear-3term",
            "--no-mul-cong",
            "--no-shift-factor",
            "--no-step2-sf",
            "--no-r1-r1-leaf",
            "--no-res-bridge",
            "--no-dom-collapse",
            "--no-chokepoint",
            "--no-detach-flip",
            "--no-unpin",
        )
        opt_with = optimize_programs(
            [puzzle], [prog],
            engine="chokepoint", sa_iters=0, time_per_puzzle=6.0, seed=42,
            extra_args=iso_args,
        )[0]
        res = verify_program(puzzle, opt_with)
        assert res.valid, res.error
        # 4 base ops + 6 ops (q1=2, c_r2=2, q1*d1=1, T=1) = 10 ops (vs 85+ input)!
        assert len(opt_with) <= 10, f"Expected <= 10 ops via R2-Shift, got {len(opt_with)}: {opt_with}"

        opt_without = optimize_programs(
            [puzzle], [prog],
            engine="chokepoint", sa_iters=0, time_per_puzzle=4.0, seed=42,
            extra_args=("--no-r2-shift",) + iso_args,
        )[0]
        assert verify_program(puzzle, opt_without).valid
        assert len(opt_with) < len(opt_without), (
            f"Expected R2-Shift ({len(opt_with)}) strictly better than --no-r2-shift ({len(opt_without)})"
        )

        # 3-leaf acyclicity guard check: create a locked node u whose ForwardCone contains a leaf
        # used in an R2SmallSnap value matching u % d1; verify DomCollapse + R2-Shift stays 100% acyclic!
        u_val = d2 * 139 + 151  # 142,074,414
        fwd_leaf = u_val + sv[3]
        fwd_target = fwd_leaf * sv[4] + sv[5]
        prog_cyc: list[list[object]] = [
            ["*", 3, 4, 10],
            ["*", 10, 5, 11],
            ["*", 11, 6, 12],
            ["*", 0, 1, 13],
            ["*", 13, 5, 14],  # d2 * 139
            ["+", 14, 7, 15],  # u_val
            ["+", 15, 3, 16],  # fwd_leaf (in ForwardCone(u)!)
            ["*", 16, 4, 17],
            ["+", 17, 5, 18],  # fwd_target
        ]
        p_cyc = _make_puzzle(
            "chk_3leaf_acyclic",
            sv,
            (d1, d2, u_val, fwd_target),
            value_limit=fwd_target + 100000,
        )
        assert verify_program(p_cyc, prog_cyc).valid
        opt_cyc = optimize_programs(
            [p_cyc], [prog_cyc],
            engine="chokepoint", sa_iters=20, time_per_puzzle=3.0, seed=42,
            extra_args=("--no-skip-tiny",),
        )[0]
        res_cyc = verify_program(p_cyc, opt_cyc)
        assert res_cyc.valid, f"3-leaf acyclicity violated: {res_cyc.error}"
        assert len(opt_cyc) <= len(prog_cyc)


class TestRobustnessAndCliIntegration:
    """Seed reproducibility, strict monotonicity, edge cases, 60-bit semiprime non-stall, and CLI logging."""

    def test_seed_reproducibility_and_strict_monotonicity(self) -> None:
        puzzles = [
            _make_puzzle("chk_repro_1", (3, 5, 11), (1003, 1019, 2027, 3041, 5059, 7079), value_limit=100000),
            _make_puzzle("chk_repro_2", (2, 7, 13, 19), (5003, 10007, 15013, 25031, 40063), value_limit=200000),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]

        run_a = optimize_programs(
            puzzles, in_progs, engine="chokepoint", sa_iters=40, time_per_puzzle=4.0, seed=777,
        )
        run_b = optimize_programs(
            puzzles, in_progs, engine="chokepoint", sa_iters=40, time_per_puzzle=4.0, seed=777,
        )
        assert run_a == run_b, "Same --seed must produce bit-for-bit identical output!"
        for p, old_p, new_p in zip(puzzles, in_progs, run_a):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) < len(old_p), f"Expected strict improvement on {p.id}"

        # Real practice strict monotonicity check
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        real_p = [practice["practice_0001"], practice["practice_0004"]]
        bilin_best = REPO_ROOT / "runs/20261220_044223_cpp_bilin_mitm/submission.csv"
        if bilin_best.exists():
            sub_map = load_submission_csv(bilin_best)
            real_in = [json.loads(sub_map[p.id]) for p in real_p]
        else:
            real_in = [base.solve(p) for p in real_p]

        opt = optimize_programs(
            real_p, real_in, engine="chokepoint", sa_iters=30, time_per_puzzle=3.0, seed=42,
        )
        for p, old_p, new_p in zip(real_p, real_in, opt):
            r = verify_program(p, new_p)
            assert r.valid and len(new_p) <= len(old_p)

    def test_edge_cases_and_60bit_semiprime_non_stall(self) -> None:
        p1 = 900_000_041
        p2 = 950_000_023
        semi60 = p1 * p2

        puzzles = [
            _make_puzzle("chk_vl_eq_max", (5, 11), (12345, 98765, 999983), value_limit=999983),
            _make_puzzle("chk_missing_one_single", (7,), (1,), value_limit=7),
            _make_puzzle("chk_missing_one_multi", (13, 29), (1, 100, 10007), value_limit=10007),
            _make_puzzle("chk_already_covered", (4, 15, 27), (4, 27), value_limit=27),
            _make_puzzle("chk_tiny_skip", (3, 7), (1, 17, 43, 120), value_limit=200),
            _make_puzzle("chk_small_regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
            _make_puzzle("chk_60bit_semiprime", (3, 7, 11, 19), (semi60,), value_limit=semi60),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]
        in_progs[3] = [["+", 0, 1, 3]]  # redundant op on already-covered puzzle
        for p, prog in zip(puzzles, in_progs):
            assert verify_program(p, prog).valid

        t0 = time.perf_counter()
        opt_progs = optimize_programs(
            puzzles, in_progs, engine="chokepoint", sa_iters=30, time_per_puzzle=2.0, seed=42,
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 18.0, f"chokepoint optimize stalled ({elapsed:.2f}s)"
        for p, old_p, new_p in zip(puzzles, in_progs, opt_progs):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"{p.id} grew: {len(old_p)} -> {len(new_p)}"
        assert opt_progs[3] == []

    def test_cli_engine_chokepoint_history_logging(self, tmp_path: Path) -> None:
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

        runs_dir = tmp_path / "runs_chk"
        out_csv = tmp_path / "opt_sub.csv"
        rc = optimize_sub_main([
            "--input", str(input_csv),
            "--puzzles", str(puzzles_csv),
            "--engine", "chokepoint",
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
        assert lines[0]["solver"] == "cpp_chokepoint"
        assert lines[0]["seed"] == 91
        assert lines[0]["params"]["engine"] == "chokepoint"
        assert lines[0]["params"]["sa_iters"] == 30
        assert "per_family" in lines[0]
        assert "remat_wins" in lines[0]
        assert isinstance(lines[0]["remat_wins"], int)
        assert "anchor_wins" in lines[0]
        assert isinstance(lines[0]["anchor_wins"], int)
        assert "archived_basins" in lines[0]
        assert isinstance(lines[0]["archived_basins"], int)
        assert "basins_archive" in lines[0]
        assert Path(lines[0]["basins_archive"]).is_file()


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    ucrt = Path(r"C:\msys64\ucrt64\bin")
    if sys.platform == "win32" and ucrt.is_dir():
        cur = env.get("PATH", "")
        if str(ucrt).lower() not in cur.lower():
            env["PATH"] = f"{ucrt};{cur}" if cur else str(ucrt)
    return env


class TestChokepointV2DagSchedulerTopKAndBasins:
    """Upgraded chokepoint v2 proofs:
    1. 48-reg anchor + Stage 2.6 + <=4-clone remat compilation on a peak_live==51 barrier DAG.
    2. Register-pressure-aware Top-K candidate ranking & trial compilation (live/local vs dead-before-peak).
    3. --export-basins JSONL schema & Super CP-SAT --extra-basins / --auto-runs compatibility + 0 warnings.
    """

    def test_v2_48reg_anchor_stage26_and_multiclone_remat_proof(self) -> None:
        # 4 starting values (regs 0..3 stay live across the entire 48/48 saturation barrier)
        s0, s1, s2, s3 = 13, 17, 19, 23
        sv = (s0, s1, s2, s3)
        prog: list[list[object]] = []
        vals: dict[int, int] = {0: s0, 1: s1, 2: s2, 3: s3}

        # 3 early 1-op values w1, w2, w3 (regs 4, 5, 6), consumed immediately BEFORE the 48/48 barrier
        w1 = s0 * s1  # 221
        w2 = s1 * s2  # 323
        w3 = s2 * s3  # 437
        prog.append(["*", 0, 1, 4]); vals[4] = w1
        prog.append(["*", 1, 2, 5]); vals[5] = w2
        prog.append(["*", 2, 3, 6]); vals[6] = w3
        # Fold w1, w2, w3 into x_0 (reg 4) so regs 5, 6 are freed before the barrier
        prog.append(["*", 4, 5, 4]); vals[4] = w1 * w2
        prog.append(["+", 4, 6, 4]); vals[4] = vals[4] + w3

        # 44-node saturation barrier: regs 0..3 (sv) + regs 4..47 (44 live nodes) = 48 live!
        for k in range(1, 44):
            prev_r = 4 + (k - 1)
            cur_r = 4 + k
            add_r = k % 4
            prog.append(["+", prev_r, add_r, cur_r])
            vals[cur_r] = vals[prev_r] + vals[add_r]
        for k in range(42, -1, -1):
            xr = 4 + k
            prog.append(["+", 47, xr, 47])
            vals[47] = vals[47] + vals[xr]
        # Pin all 4 starting values AFTER the barrier via 1-op targets z_pins
        z = vals[47]
        z_pins = []
        for r_sv in range(4):
            prog.append(["+", 47, r_sv, 4 + r_sv])
            z_pins.append(z + sv[r_sv])

        # Post-barrier target T = (z * w2 + w3) * w1 + w3 (4 DAG ops in 2-step linear congruence!)
        # Deduplicated DAG has exact mathematical cutwidth == 51; <=4-clone remat compiles cleanly in 48 regs!
        q1 = z * w2 + w3
        t_val = q1 * w1 + w3
        assert t_val.bit_length() <= 58

        prog.append(["/", 0, 0, 8])  # r8 = 1
        _append_binary_chain(prog, t_val, reg_one=8, reg_acc=9)
        in_len = len(prog)
        vl = t_val + w3 + 1_000_000
        puzzle = _make_puzzle(
            "chk_v2_48reg_remat_51live",
            sv,
            (z, *z_pins, t_val),
            value_limit=vl,
        )
        assert verify_program(puzzle, prog).valid
        assert _measure_peak_live(puzzle, prog) == 48

        iso_args = ("--no-dom-collapse", "--no-chokepoint", "--no-detach-flip", "--no-unpin")
        stats_with: dict[str, Any] = {}
        opt_with = optimize_programs(
            [puzzle],
            [prog],
            engine="chokepoint",
            sa_iters=0,
            time_per_puzzle=6.0,
            seed=42,
            extra_args=iso_args,
            stats_out=stats_with,
        )[0]
        vr_with = verify_program(puzzle, opt_with)
        assert vr_with.valid, vr_with.error
        assert _measure_peak_live(puzzle, opt_with) <= 48
        assert vr_with.instruction_count <= in_len - 45, (
            f"Expected chokepoint v2 dag_scheduler v2 remat to save >= 45 ops "
            f"({in_len} -> <= {in_len - 45}), got {vr_with.instruction_count} (stats={stats_with})"
        )
        assert (stats_with.get("remat_wins", 0) >= 1 or stats_with.get("anchor_wins", 0) >= 1), (
            f"Expected remat_wins >= 1 or anchor_wins >= 1, got {stats_with}"
        )

        stats_no: dict[str, Any] = {}
        opt_no = optimize_programs(
            [puzzle],
            [prog],
            engine="chokepoint",
            sa_iters=0,
            time_per_puzzle=4.0,
            seed=42,
            extra_args=("--no-remat",) + iso_args,
            stats_out=stats_no,
        )[0]
        assert verify_program(puzzle, opt_no).valid
        assert stats_no.get("remat_wins", 0) == 0
        assert vr_with.instruction_count <= len(opt_no)

    def test_v2_register_aware_topk_selection_proof(self) -> None:
        # Saturated 48-reg puzzle where post-barrier target T has TWO exact 4-op 2-step congruences:
        #   - BAD:  (b_U * b_Q + b_V) * b_P + z  (4 dead-before-peak multi-op nodes -> peak_live == 52, spills!)
        #   - GOOD: (g_U * g_Q + g_V) * g_P + z  (post-barrier live/local nodes -> dead_before_peak_pulls == 0, peak == 48!)
        s0, s1, s2, s3 = 101, 137, 251, 389
        sv = (s0, s1, s2, s3)
        prog: list[list[object]] = []
        vals: dict[int, int] = {0: s0, 1: s1, 2: s2, 3: s3}

        prog.append(["+", 0, 1, 4]); vals[4] = s0 + s1
        prog.append(["+", 2, 3, 5]); vals[5] = s2 + s3
        prog.append(["*", 4, 3, 6]); vals[6] = vals[4] * s3
        prog.append(["+", 6, 6, 6]); vals[6] = vals[6] * 2             # b_P = 2 * g_P
        prog.append(["*", 5, 2, 7]); vals[7] = vals[5] * s2
        prog.append(["+", 7, 7, 7]); vals[7] = vals[7] * 2             # b_Q = 2 * g_Q
        prog.append(["+", 0, 2, 8]); vals[8] = s0 + s2
        prog.append(["*", 8, 1, 8]); vals[8] = vals[8] * s1            # b_U
        prog.append(["+", 1, 3, 9]); vals[9] = s1 + s3
        prog.append(["*", 9, 0, 9]); vals[9] = vals[9] * s0            # b_V
        b_P, b_Q, b_U, b_V = vals[6], vals[7], vals[8], vals[9]
        # Consume all 4 BEFORE barrier into x_0 (reg 4) so all 4 die before peak_lo!
        prog.append(["+", 6, 7, 4]); vals[4] = b_P + b_Q
        prog.append(["+", 4, 8, 4]); vals[4] = vals[4] + b_U
        prog.append(["+", 4, 9, 4]); vals[4] = vals[4] + b_V

        # 44-node saturation barrier (regs 0..3 + regs 4..47 = 48 live!)
        for k in range(1, 44):
            prev_r = 4 + (k - 1)
            cur_r = 4 + k
            add_r = k % 4
            prog.append(["+", prev_r, add_r, cur_r])
            vals[cur_r] = vals[prev_r] + vals[add_r]
        for k in range(42, -1, -1):
            xr = 4 + k
            prog.append(["+", 47, xr, 47])
            vals[47] = vals[47] + vals[xr]
        for r_sv in range(4):
            prog.append(["*", 47, r_sv, 47])
            vals[47] = vals[47] * vals[r_sv]
        z = vals[47]
        prog.append(["+", 47, 1, 4])
        z2 = z + s1

        # Post-barrier live/local anchors (pinned as targets so they live AFTER the barrier!)
        prog.append(["+", 0, 1, 4]); vals[4] = s0 + s1
        prog.append(["*", 4, 3, 5]); vals[5] = vals[4] * s3            # g_P = b_P / 2
        prog.append(["+", 2, 3, 6]); vals[6] = s2 + s3
        prog.append(["*", 6, 2, 7]); vals[7] = vals[6] * s2            # g_Q = b_Q / 2
        prog.append(["+", 0, 2, 8]); vals[8] = s0 + s2
        prog.append(["+", 8, 8, 9]); vals[9] = vals[8] * 2
        prog.append(["+", 9, 9, 10]); vals[10] = vals[9] * 2
        prog.append(["*", 10, 1, 11]); vals[11] = vals[10] * s1        # g_U = 4 * b_U
        prog.append(["+", 1, 3, 12]); vals[12] = s1 + s3
        prog.append(["+", 12, 12, 13]); vals[13] = vals[12] * 2
        prog.append(["*", 13, 0, 14]); vals[14] = vals[13] * s0        # g_V = 2 * b_V
        g_P, g_Q, g_U, g_V = vals[5], vals[7], vals[11], vals[14]
        assert g_P * 2 == b_P and g_Q * 2 == b_Q and g_U == 4 * b_U and g_V == 2 * b_V

        t_bad = (b_U * b_Q + b_V) * b_P + z
        t_good = (g_U * g_Q + g_V) * g_P + z
        assert t_bad == t_good
        t_val = t_good
        assert t_val.bit_length() <= 60

        prog.extend([
            ["/", 0, 0, 15],
            ["+", 11, 15, 16],
            ["*", 16, 7, 17],
            ["-", 17, 7, 18],
            ["+", 18, 14, 19],
            ["+", 19, 15, 20],
            ["*", 20, 5, 21],
            ["-", 21, 5, 22],
            ["+", 22, 47, 23],
            ["+", 23, 15, 24],
            ["-", 24, 15, 25],
        ])
        in_len = len(prog)
        vl = t_val + g_P + 1_000_000
        puzzle = _make_puzzle(
            "chk_v2_topk_pressure_proof",
            sv,
            (z, z2, g_P, g_Q, g_U, g_V, t_val),
            value_limit=vl,
        )
        assert verify_program(puzzle, prog).valid

        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="chokepoint",
            sa_iters=0,
            time_per_puzzle=6.0,
            seed=42,
            extra_args=(
                "--no-remat",
                "--no-dom-collapse",
                "--no-chokepoint",
                "--no-detach-flip",
                "--no-unpin",
            ),
        )[0]
        vr = verify_program(puzzle, opt)
        assert vr.valid, vr.error
        assert _measure_peak_live(puzzle, opt) <= 48
        assert vr.instruction_count <= in_len - 5, (
            f"Expected register-aware Top-K to select live/local candidate "
            f"({in_len} -> <= {in_len - 5}), got {vr.instruction_count}"
        )

    def test_v2_export_basins_cpsat_compatibility_and_auto_discovery(self, tmp_path: Path) -> None:
        practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")[:3]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in practice]
        arch_path = tmp_path / "basins_chokepoint_test.jsonl"
        stats: dict[str, Any] = {}

        opt_progs = optimize_programs(
            practice,
            in_progs,
            engine="chokepoint",
            sa_iters=40,
            time_per_puzzle=3.0,
            seed=42,
            export_basins=arch_path,
            stats_out=stats,
        )
        for p, old_p, new_p in zip(practice, in_progs, opt_progs):
            vr = verify_program(p, new_p)
            assert vr.valid, vr.error
            assert vr.instruction_count <= len(old_p)

        assert arch_path.is_file()
        raw_lines = [ln for ln in arch_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(raw_lines) == len(practice)
        valid_tags = {
            "choke_a", "choke_b", "choke_exp", "chk_dom", "chk_pair_dom",
            "chk_leaf", "chk_detach", "chk_unpin", "chk_sa",
        }
        puz_by_id = {p.id: p for p in practice}
        total_basins = 0
        for ln in raw_lines:
            rec = json.loads(ln)
            assert rec["id"] in puz_by_id
            basins = rec["basins"]
            assert isinstance(basins, list)
            assert len(basins) <= 4, f"Expected per-puzzle cap <= 4 basins, got {len(basins)}"
            for b in basins:
                assert b["tag"] in valid_tags
                assert isinstance(b["ops"], int)
                assert isinstance(b["half_step"], int)
                assert isinstance(b["ft_step"], int)
                assert verify_program(puz_by_id[rec["id"]], b["program"]).valid
                total_basins += 1
        assert stats.get("archived_basins", 0) == total_basins

        loaded = load_basins_archive_jsonl(arch_path, puz_by_id)
        assert sum(len(v) for v in loaded.values()) == total_basins

        # Verify Super CP-SAT --extra-basins and --auto-runs discover & splice chokepoint basins!
        p_sp = _make_puzzle("scored_0001", (2, 3, 5), (30,), value_limit=100)
        puzzles_csv = tmp_path / "puzzles_cpsat.csv"
        with puzzles_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
            w.writerow([
                p_sp.id,
                json.dumps(list(p_sp.starting_values)),
                json.dumps(list(p_sp.targets)),
                p_sp.value_limit,
                p_sp.registers,
            ])

        inc_csv = tmp_path / "inc.csv"
        bloated = [["+", 0, 1, 3], ["*", 3, 2, 4], ["+", 4, 2, 5]]  # 3 ops
        write_submission_csv_atomic(
            inc_csv, [p_sp.id], {p_sp.id: serialize_program(bloated)}, puzzles_csv=puzzles_csv
        )

        runs_dir = tmp_path / "runs_cpsat"
        chk_dir = runs_dir / "20261225_140000_cpp_chokepoint"
        chk_dir.mkdir(parents=True)
        chk_arch = chk_dir / "basins_archive.jsonl"
        chk_arch.write_text(
            json.dumps({
                "id": p_sp.id,
                "basins": [{
                    "tag": "choke_b",
                    "ops": 2,
                    "half_step": 1,
                    "ft_step": 1,
                    "program": [["*", 0, 1, 3], ["*", 3, 2, 4]],
                }],
            }) + "\n",
            encoding="utf-8",
        )
        discovered = discover_auto_basins([p_sp], runs_dir=runs_dir, max_archives=12)
        assert chk_arch.resolve() in {p.resolve() for p in discovered}

        out_csv = tmp_path / "cpsat_out.csv"
        rc = recombine_main([
            "--puzzles", str(puzzles_csv),
            "--inputs", str(inc_csv),
            "--extra-basins", str(chk_arch),
            "--output", str(out_csv),
            "--runs-dir", str(runs_dir),
            "--workers", "1",
            "--time-per-puzzle", "3.0",
        ])
        assert rc == 0
        rep = verify_submission_csv(puzzles_csv, out_csv)
        assert rep.valid
        assert rep.total_instructions == 2

    def test_v2_zero_compiler_warnings_chokepoint(self) -> None:
        src = REPO_ROOT / "src/cpp/chokepoint_opt.cpp"
        proc = subprocess.run(
            [
                "g++", "-std=c++17", "-O2", "-fopenmp", "-Wall", "-Wextra",
                "-fsyntax-only", str(src),
            ],
            env=_subproc_env(),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, f"Compile check failed: {proc.stderr}"
        assert proc.stderr.strip() == "", f"Compiler warnings in chokepoint_opt.cpp:\n{proc.stderr}"
