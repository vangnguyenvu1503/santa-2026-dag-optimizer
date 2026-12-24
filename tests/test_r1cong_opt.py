"""Comprehensive tests for Double-R_1 Exact Congruence, 3-Step V-Congruence,
1-Exit Bottleneck Hub Compressor & Heavy-Deferral Engine
(`src/cpp/r1cong_opt.cpp` -> `bin/r1cong_opt.exe`):
1. Exact Barrett Fastmod & Overflow-Guard Verification (tight value_limit == max(targets) + 50)
2. Double-R_1 Leaf Compression Proof (d0, d1, d2 in R_1, 58-60 bit, beating --no-double-r1 ablation)
3. 1-Exit Bottleneck Hub Compression Proof (Cycle-Safe, 10-op hub feeding 5 downstream targets, hub_r1 >= 1)
4. 3-Step V-Congruence Proof (step3_R1 on 58-bit target beating 9-op naive leaf & --no-step3 ablation)
5. 1-Op Rematerialization (live == 49 barrier DAG) + Heavy-Deferral + Tier-1/Tier-2 --export-basins
   + Super CP-SAT --auto-runs Discovery integration test
6. Seed Reproducibility, Strict Monotonicity, Edge Cases (tiny, 0-op, missing 1, tight vl),
   CLI --engine r1cong logging, and 0 compiler warnings.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from src.merger import write_submission_csv_atomic
from src.optimize_sub import R1CONG_BINARY_PATH, main as opt_main, optimize_programs
from src.recombine_cpsat import discover_auto_basins, main as recombine_main
from src.verifier import (
    NUM_REGISTERS,
    Puzzle,
    serialize_program,
    verify_program,
    verify_submission_csv,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MSYS2_UCRT64_BIN = Path(r"C:\msys64\ucrt64\bin")


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    if sys.platform == "win32" and MSYS2_UCRT64_BIN.is_dir():
        env["PATH"] = f"{MSYS2_UCRT64_BIN};{env.get('PATH', '')}"
    return env


def _write_puzzles_csv(path: Path, puzzles: list[Puzzle]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "starting_values", "targets", "value_limit", "registers", "family"])
        for p in puzzles:
            w.writerow([
                p.id,
                json.dumps(list(p.starting_values)),
                json.dumps(list(p.targets)),
                str(p.value_limit),
                str(p.registers),
                p.family or "independent",
            ])


def _append_binary_chain(
    prog: list[list[object]],
    target: int,
    reg_one: int,
    reg_acc: int,
) -> None:
    bits = bin(target)[2:]
    prog.append(["+", reg_one, reg_one, reg_acc])
    if bits[1] == "1":
        prog.append(["+", reg_acc, reg_one, reg_acc])
    for b in bits[2:]:
        prog.append(["+", reg_acc, reg_acc, reg_acc])
        if b == "1":
            prog.append(["+", reg_acc, reg_one, reg_acc])


def _build_base_v_anchors() -> tuple[tuple[int, ...], list[list[object]], dict[str, int]]:
    """Build a small, rich 12-op anchor DAG producing 17..22-bit V_avail values
    plus crisp R_1 values (not in V_avail) for synthetic 58-60 bit proofs."""
    # Starting values (6 prime-like values in [101..1997], missing 1)
    sv = (101, 137, 251, 389, 733, 1481)
    # r0=101, r1=137, r2=251, r3=389, r4=733, r5=1481
    prog: list[list[object]] = [
        ["*", 0, 5, 6],    # r6  = 149,581          (18b) -> m1
        ["*", 1, 5, 7],    # r7  = 202,897          (18b) -> m2
        ["*", 2, 4, 8],    # r8  = 183,983          (18b) -> m3
        ["*", 3, 5, 9],    # r9  = 576,109          (20b)
        ["*", 4, 5, 10],   # r10 = 1,085,573        (21b)
        ["*", 6, 7, 11],   # r11 = 30,349,536,157   (35b)
        ["*", 8, 9, 12],   # r12 = 105,994,262,147  (37b)
        ["*", 2, 3, 13],   # r13 = 97,639           (17b)
        ["*", 0, 4, 14],   # r14 = 74,033           (17b)
        ["*", 1, 3, 15],   # r15 = 53,293           (16b)
        ["*", 2, 5, 16],   # r16 = 371,731          (19b)
        ["+", 9, 10, 17],  # r17 = 1,661,682        (21b)
    ]
    vals = {
        "m1": 101 * 1481,
        "m2": 137 * 1481,
        "m3": 251 * 733,
        "r9": 389 * 1481,
        "r10": 733 * 1481,
        "r11": (101 * 1481) * (137 * 1481),
        "r12": (251 * 733) * (389 * 1481),
        "r13": 251 * 389,
        "r14": 101 * 733,
        "r15": 137 * 389,
        "r16": 251 * 1481,
        "r17": 389 * 1481 + 733 * 1481,
    }
    return sv, prog, vals


def _build_double_r1_leaf_fixture(tight_vl: bool = False) -> tuple[Puzzle, list[list[object]], int]:
    """Synthetic 59-bit puzzle with a target T = ((d2*m2 + d1)*m1 - d0) (or +d0 when tight_vl)
    where d0, d1, d2 are strictly in R_1 \\ V_avail, starting from a bloated >= 10-op naive leaf."""
    sv, base_prog, v = _build_base_v_anchors()
    # All 3 residues strictly in R_1 \ V_avail:
    # d2 = r9 * r13   (36b? wait: m2=18b, m1=18b -> need d2 ~ 23b so T is 59b!)
    # Let's pick d2 = r16 * 137 = 50,927,147 (~26b -> d2*m2 ~ 44b, *m1 ~ 62b too big!)
    # Pick d2 = r14 * 101 = 7,477,333 (23b!) -> d2*m2 = 1.517e12 (41b) -> *m1 = 2.269e17 (58b)!
    # Better: d2 = r14 * 137 = 10,142,521 (24b!) -> d2*m2 = 2.0578e12 (41b) -> *m1 = 3.078e17 (59b!)
    d2 = v["r14"] * 137              # in R_1 (r14 * r1), 24 bits!
    d1 = v["r10"] * 389              # in R_1 (r10 * r3), 29 bits!
    d0 = v["r12"] + v["r11"]         # in R_1 (r12 + r11), 38 bits!
    m1 = v["m1"]                     # 18 bits (r6)
    m2 = v["m2"]                     # 18 bits (r7)
    q1 = d2 * m2 + d1
    p1 = q1 * m1
    T = (p1 + d0) if tight_vl else (p1 - d0)
    assert T.bit_length() == 59, f"Expected 59-bit T, got {T.bit_length()}b"

    # Keep all base anchor values as targets so they stay pinned in V_avail!
    anchor_targets = [v["m1"], v["m2"], v["m3"], v["r9"], v["r10"], v["r11"],
                      v["r12"], v["r13"], v["r14"], v["r15"], v["r16"], v["r17"]]
    targets = tuple(anchor_targets + [T])
    vl = (max(targets) + 50) if tight_vl else (p1 + d0 + 1_000_000)

    # Construct a valid, bloated >= 10-op exclusive leaf for T (using 11 ops via arbitrary split!)
    prog = [list(ins) for ins in base_prog]
    # Bloated 11-op derivation of T (using d2, d1, d0 via slow multi-op detours so excl == 11 ops!)
    # Actually: build 1 = r0 / r0, then build a bloated 11-op chain to T:
    # r18 = r14 * 137 (=d2) -> NO, don't share d2 directly; make 11 distinct exclusive nodes!
    # Easiest valid 11-op exclusive leaf: split d2 = r14*100 + r14*37? Even cleaner:
    # r18 = r0 / r0 (1)
    # r19 = r1 + r18 (138)
    # r20 = r14 * r19 (d2 + r14)
    # r21 = r20 - r14 (= d2, 4 ops instead of 1!)
    # r22 = r21 * r7 (= d2 * m2)
    # r23 = r10 * r3 (= d1)
    # r24 = r22 + r23 (= q1)
    # r25 = r24 * r6 (= p1)
    # r26 = r12 + r11 (= d0)
    # r27 = r26 + r18 (d0 + 1)
    # if tight_vl (T = p1 + d0): r28 = r25 + r27 (T + 1 <= vl!), r29 = r28 - r18 (T) -> 12 ops!
    # if not tight_vl (T = p1 - d0): r28 = r25 - r27 (T - 1), r29 = r28 + r18 (T) -> 12 ops!
    prog.extend([
        ["/", 0, 0, 18],      # 1
        ["+", 1, 18, 19],     # 138
        ["*", 14, 19, 20],    # r14 * 138
        ["-", 20, 14, 21],    # d2
        ["*", 21, 7, 22],     # d2 * m2
        ["*", 10, 3, 23],     # d1
        ["+", 22, 23, 24],    # q1
        ["*", 24, 6, 25],     # p1
        ["+", 12, 11, 26],    # d0
        ["+", 26, 18, 27],    # d0 + 1
    ])
    if tight_vl:
        prog.append(["+", 25, 27, 28])  # p1 + d0 + 1 = T + 1 <= T + 50
        prog.append(["-", 28, 18, 29])  # T
    else:
        prog.append(["-", 25, 27, 28])  # p1 - d0 - 1 = T - 1
        prog.append(["+", 28, 18, 29])  # T

    # Pad to >= 32 ops total? We pass --no-skip-tiny OR add 12 harmless 1-op targets!
    # Adding 12 harmless 1-op targets makes total len == 36 > 30 so tiny-skip doesn't even trigger!
    extra_targets = []
    next_r = 30
    for i in range(6):
        for j in range(i + 1, 6):
            if len(extra_targets) >= 10:
                break
            val_ij = sv[i] + sv[j]
            prog.append(["+", i, j, next_r])
            extra_targets.append(val_ij)
            next_r += 1
        if len(extra_targets) >= 10:
            break

    puzzle = Puzzle(
        id="r1cong_double_r1_tight" if tight_vl else "r1cong_double_r1_59b_leaf",
        starting_values=sv,
        targets=tuple(anchor_targets + extra_targets + [T]),
        value_limit=vl,
        registers=NUM_REGISTERS,
        family="independent",
    )
    vr = verify_program(puzzle, prog)
    assert vr.valid, f"Fixture invalid: {vr.error}"
    # Base anchors (12) + 10 extra (10) + 12 bloated leaf = 34 ops; optimal Double-R1 leaf = 7 ops -> <= 29 ops!
    base_non_leaf_ops = 12 + len(extra_targets)
    return puzzle, prog, base_non_leaf_ops


class TestBarrettFastmodAndOverflowGuard:
    """Test 1: Exact Barrett fastmod self-test & tight value_limit == max(targets) + 50 overflow guard."""

    def test_barrett_fastmod_exact_selftest(self) -> None:
        proc = subprocess.run(
            [str(R1CONG_BINARY_PATH), "--self-test-fastmod"],
            env=_subproc_env(),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, f"Fastmod self-test failed: {proc.stderr}"
        rec = json.loads(proc.stdout.strip())
        assert rec.get("fastmod_ok") is True

    def test_tight_value_limit_overflow_guard(self) -> None:
        puzzle, prog, base_ops = _build_double_r1_leaf_fixture(tight_vl=True)
        assert puzzle.value_limit == max(puzzle.targets) + 50
        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="r1cong",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-step3", "--no-defer", "--no-polish"),
        )[0]
        vr = verify_program(puzzle, opt)
        assert vr.valid, f"Overflow-guard failed verifier: {vr.error}"
        # 12-op bloated leaf -> 7-op Double-R1 leaf without overflowing vl = T + 50!
        assert vr.instruction_count <= base_ops + 7, (
            f"Expected Double-R1 under tight vl to reach <= {base_ops + 7}, got {vr.instruction_count}"
        )


class TestDoubleR1LeafCompressionProof:
    """Test 2: Synthetic 59-bit leaf T = ((d2*m2 + d1)*m1 - d0) with d0, d1, d2 in R_1,
    proving r1cong compresses 12-op bloated leaf -> <= 7 ops and beats --no-double-r1 ablation."""

    def test_double_r1_compresses_59bit_leaf_and_beats_ablation(self) -> None:
        puzzle, prog, base_ops = _build_double_r1_leaf_fixture(tight_vl=False)
        in_len = len(prog)
        stats_with: dict[str, Any] = {}
        opt_with = optimize_programs(
            [puzzle],
            [prog],
            engine="r1cong",
            sa_iters=0,
            time_per_puzzle=6.0,
            seed=42,
            extra_args=("--no-step3", "--no-defer", "--no-polish"),
            stats_out=stats_with,
        )[0]
        vr_with = verify_program(puzzle, opt_with)
        assert vr_with.valid, vr_with.error
        assert vr_with.instruction_count <= base_ops + 7, (
            f"Expected Double-R1 leaf <= {base_ops + 7} (from {in_len}), got {vr_with.instruction_count}"
        )
        assert stats_with.get("r1cong_wins", {}).get("leaf_r1", 0) >= 1

        # Ablation: --no-double-r1 (with no step3/defer/polish) cannot compress the 12-op leaf!
        opt_no = optimize_programs(
            [puzzle],
            [prog],
            engine="r1cong",
            sa_iters=0,
            time_per_puzzle=4.0,
            seed=42,
            extra_args=("--no-double-r1", "--no-step3", "--no-defer", "--no-polish"),
        )[0]
        vr_no = verify_program(puzzle, opt_no)
        assert vr_no.valid, vr_no.error
        assert vr_with.instruction_count < vr_no.instruction_count, (
            f"Expected Double-R1 ({vr_with.instruction_count}) to strictly beat --no-double-r1 ({vr_no.instruction_count})"
        )


class TestOneExitBottleneckHubCompressionProof:
    """Test 3: Synthetic puzzle where a 10+-op internal 1-exit hub H feeds 5 downstream targets,
    proving r1cong compresses H's cone cleanly with zero cycles (hub_r1 >= 1)."""

    def test_1exit_hub_compresses_cycle_safe_preserving_5_targets(self) -> None:
        sv, base_prog, v = _build_base_v_anchors()
        # Construct 59-bit hub H = ((d2*m2 + d1)*m1 - d0) with d0, d1, d2 in R_1
        d2 = v["r14"] * 137
        d1 = v["r10"] * 389
        d0 = v["r12"] + v["r11"]
        m1 = v["m1"]
        m2 = v["m2"]
        H = (d2 * m2 + d1) * m1 - d0
        assert H.bit_length() == 59

        # 5 downstream targets directly fed by hub H!
        t_down = [H + sv[0], H + sv[1], H + sv[2], H - sv[3], H - sv[4]]

        prog = [list(ins) for ins in base_prog]
        # 12-op bloated private cone producing H (in reg 29), NOT itself a target!
        prog.extend([
            ["/", 0, 0, 18],      # 1
            ["+", 1, 18, 19],     # 138
            ["*", 14, 19, 20],    # r14 * 138
            ["-", 20, 14, 21],    # d2
            ["*", 21, 7, 22],     # d2 * m2
            ["*", 10, 3, 23],     # d1
            ["+", 22, 23, 24],    # q1
            ["*", 24, 6, 25],     # p1
            ["+", 12, 11, 26],    # d0
            ["+", 26, 18, 27],    # d0 + 1
            ["-", 25, 27, 28],    # H - 1
            ["+", 28, 18, 29],    # H (1-exit bottleneck hub, priv = 12, deps = 5!)
            ["+", 29, 0, 30],     # H + sv[0]
            ["+", 29, 1, 31],     # H + sv[1]
            ["+", 29, 2, 32],     # H + sv[2]
            ["-", 29, 3, 33],     # H - sv[3]
            ["-", 29, 4, 34],     # H - sv[4]
        ])
        # Add 4 harmless 1-op targets so total len == 33 > 30
        extra_targets = []
        for idx, (a, b) in enumerate(((0, 1), (0, 2), (1, 2), (2, 3))):
            prog.append(["+", a, b, 35 + idx])
            extra_targets.append(sv[a] + sv[b])

        anchor_targets = [v["m1"], v["m2"], v["m3"], v["r9"], v["r10"], v["r11"],
                          v["r12"], v["r13"], v["r14"], v["r15"], v["r16"], v["r17"]]
        all_targets = tuple(anchor_targets + extra_targets + t_down)
        vl = H + d0 + 1_000_000
        puzzle = Puzzle(
            id="r1cong_1exit_hub_dep5",
            starting_values=sv,
            targets=all_targets,
            value_limit=vl,
            registers=NUM_REGISTERS,
            family="shared",
        )
        vr_in = verify_program(puzzle, prog)
        assert vr_in.valid, vr_in.error
        in_len = len(prog)

        stats: dict[str, Any] = {}
        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="r1cong",
            sa_iters=0,
            time_per_puzzle=6.0,
            seed=42,
            extra_args=("--no-step3", "--no-defer", "--no-polish"),
            stats_out=stats,
        )[0]
        vr_out = verify_program(puzzle, opt)
        assert vr_out.valid, vr_out.error
        # Hub cone drops from 12 -> 7 (-5 ops!) while preserving all 5 downstream targets cleanly!
        assert vr_out.instruction_count <= in_len - 4, (
            f"Expected 1-exit hub compression to save >= 4 ops ({in_len} -> <= {in_len - 4}), got {vr_out.instruction_count}"
        )
        assert stats.get("r1cong_wins", {}).get("hub_r1", 0) >= 1, (
            f"Expected hub_r1 >= 1, got {stats}"
        )


class TestStep3VCongruenceProof:
    """Test 4: Synthetic 58-bit puzzle solvable via 3-Step V-Congruence ending in R_1 (<= 7 ops)
    beating a >= 9-op naive leaf and beating --no-step3 ablation."""

    def test_step3_vcong_compresses_58bit_leaf(self) -> None:
        sv, base_prog, v = _build_base_v_anchors()
        # Construct T = (((q3 * m3 + d2) * m2 - d1) * m1 + d0) where:
        #   q3 in R_1 \ V_avail (small/medium: 251 + 1481 = 1732 -> 11b!)
        #   Wait: 11b + 18b (m3) + 18b (m2) + 18b (m1) = 65b -> too big for 60b!
        # Let's use smaller V_avail multipliers:
        #   m3 = 251 (8b, r2), m2 = 1481 (11b, r5), m1 = r6 = 149,581 (18b)
        #   q3 = r10 + r9? No, q3 = r14 + r13 = 171,672 (18b) -> 18+8+11+18 = 55b!
        #   Or m3 = 733 (10b, r4), m2 = 1481 (11b, r5), m1 = r6 = 149,581 (18b), q3 = r14 + r13 = 171,672 (18b)
        #   -> q2 = 171672 * 733 + 389 = 125,835,965 (27b)
        #   -> q1 = q2 * 1481 - 137 = 186,363,064,028 (38b)
        #   -> T  = q1 * 149581 + 101 = 27,876,373,480,372,269 (55b)
        #   To make T 58-bit: use q3 = r16 * 3 = no; q3 = r10 + r17? r10=1,085,573, r17=1,661,682 -> q3=2,747,255 (22b!)
        #   -> q2 = 2,747,255 * 733 + 389 = 2,013,738,304 (31b)
        #   -> q1 = q2 * 1481 - 137 = 2,982,346,428,087 (42b)
        #   -> T  = q1 * 149581 + 101 = 446,102,361,059,681,348 (59b, < 2^59!)
        #   Wait: let's check if 58-bit fits cleanly: use q3 = r17 - r13 = 1,564,043 (21b)
        #   -> q2 = 1,564,043 * 733 + 389 = 1,146,443,908 (31b)
        #   -> q1 = q2 * 1481 - 137 = 1,697,883,427,611 (41b)
        #   -> T  = q1 * 149581 + 101 = 253,971,100,985,481,092 (58b!)
        q3 = v["r17"] - v["r13"]  # in R_1 \ V_avail (r17 - r13)
        m3, d2 = 733, 389         # r4, r3
        m2, d1 = 1481, 137        # r5, r1
        m1, d0 = v["m1"], 101     # r6, r0
        q2 = q3 * m3 + d2
        q1 = q2 * m2 - d1
        T = q1 * m1 + d0
        assert T.bit_length() == 58, f"Expected 58-bit T, got {T.bit_length()}b"

        prog = [list(ins) for ins in base_prog]
        # Build bloated 10-op naive leaf for T (3 ops heavier than the 7-op step3_R1 derivation!)
        prog.extend([
            ["/", 0, 0, 18],      # 1
            ["-", 17, 13, 19],    # q3
            ["+", 19, 18, 20],    # q3 + 1
            ["*", 20, 4, 21],     # q3*m3 + m3
            ["-", 21, 4, 22],     # q3*m3
            ["+", 22, 3, 23],     # q2
            ["*", 23, 5, 24],     # q2*m2
            ["-", 24, 1, 25],     # q1
            ["*", 25, 6, 26],     # q1*m1
            ["+", 26, 0, 27],     # T  (10-op exclusive leaf!)
        ])
        extra_targets = []
        next_r = 28
        for i in range(6):
            for j in range(i + 1, 6):
                if len(extra_targets) >= 10:
                    break
                prog.append(["+", i, j, next_r])
                extra_targets.append(sv[i] + sv[j])
                next_r += 1
            if len(extra_targets) >= 10:
                break

        anchor_targets = [v["m1"], v["m2"], v["m3"], v["r9"], v["r10"], v["r11"],
                          v["r12"], v["r13"], v["r14"], v["r15"], v["r16"], v["r17"]]
        vl = T * 2 + 100000
        puzzle = Puzzle(
            id="r1cong_step3_58b_leaf",
            starting_values=sv,
            targets=tuple(anchor_targets + extra_targets + [T]),
            value_limit=vl,
            registers=NUM_REGISTERS,
            family="independent",
        )
        vr_in = verify_program(puzzle, prog)
        assert vr_in.valid, vr_in.error
        base_ops = 12 + len(extra_targets)

        stats: dict[str, Any] = {}
        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="r1cong",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-double-r1", "--no-defer", "--no-polish"),
            stats_out=stats,
        )[0]
        vr = verify_program(puzzle, opt)
        assert vr.valid, vr.error
        assert vr.instruction_count <= base_ops + 7, (
            f"Expected step3_vcong to reach <= {base_ops + 7} (from {len(prog)}), got {vr.instruction_count}"
        )
        assert stats.get("r1cong_wins", {}).get("step3", 0) >= 1

        # Ablation: --no-step3 with --no-double-r1 cannot compress it
        opt_no = optimize_programs(
            [puzzle],
            [prog],
            engine="r1cong",
            sa_iters=0,
            time_per_puzzle=3.0,
            seed=42,
            extra_args=("--no-double-r1", "--no-step3", "--no-defer", "--no-polish"),
        )[0]
        assert verify_program(puzzle, opt_no).valid
        assert vr.instruction_count < len(opt_no)


class TestRematDeferralExportAndCpsatDiscovery:
    """Test 5: 1-Op Rematerialization (live == 49 barrier DAG) + Heavy-Deferral
    + Tier-1/Tier-2 --export-basins + Super CP-SAT --auto-runs Discovery."""

    def test_1op_rematerialization_live49_barrier_dag(self) -> None:
        s0, s1 = 101, 103
        w = s0 + s1  # 204
        prog: list[list[object]] = []
        vals: dict[int, int] = {0: s0, 1: s1}
        prog.append(["+", 0, 1, 2])
        vals[2] = w
        prog.append(["*", 2, 0, 2])
        vals[2] = vals[2] * s0
        for k in range(1, 46):
            prev_r = 2 + (k - 1)
            cur_r = 2 + k
            add_r = 0 if (k % 2 == 1) else 1
            prog.append(["+", prev_r, add_r, cur_r])
            vals[cur_r] = vals[prev_r] + vals[add_r]
        for k in range(44, -1, -1):
            xr = 2 + k
            prog.append(["+", 47, xr, 47])
            vals[47] = vals[47] + vals[xr]
        prog.append(["*", 47, 0, 47])
        vals[47] = vals[47] * s0
        prog.append(["*", 47, 1, 47])
        vals[47] = vals[47] * s1
        z_s1 = vals[47]
        t_bad = z_s1 + w
        prog.append(["/", 0, 0, 2])
        _append_binary_chain(prog, w, reg_one=2, reg_acc=3)
        prog.append(["+", 47, 3, 4])
        assert len(prog) >= 104

        puzzle = Puzzle(
            id="r1cong_live49_remat_test",
            starting_values=(s0, s1),
            targets=(z_s1, t_bad),
            value_limit=t_bad + 10000,
            registers=NUM_REGISTERS,
            family="independent",
        )
        assert verify_program(puzzle, prog).valid

        iso_args = ("--no-double-r1", "--no-step3", "--no-hubs", "--no-defer", "--no-polish")
        stats_with: dict[str, Any] = {}
        opt_with = optimize_programs(
            [puzzle],
            [prog],
            engine="r1cong",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=iso_args,
            stats_out=stats_with,
        )[0]
        vr = verify_program(puzzle, opt_with)
        assert vr.valid, vr.error
        assert vr.instruction_count == 96, f"Expected 96 ops (95 DAG + 1 remat clone), got {vr.instruction_count}"
        assert stats_with.get("remat_wins", 0) >= 1

        stats_no: dict[str, Any] = {}
        opt_no = optimize_programs(
            [puzzle],
            [prog],
            engine="r1cong",
            sa_iters=0,
            time_per_puzzle=3.0,
            seed=42,
            extra_args=("--no-remat",) + iso_args,
            stats_out=stats_no,
        )[0]
        assert verify_program(puzzle, opt_no).valid
        assert stats_no.get("remat_wins", 0) == 0

    def test_heavy_deferral_export_basins_and_cpsat_auto_discovery(self, tmp_path: Path) -> None:
        # 1. Build a >= 120-op puzzle where 3 early heavy targets have bloated 12-op chains
        #    before 20 later anchor targets populate V_avail, so Pass B Heavy-Deferral fires,
        #    improves the puzzle, and exports valid Tier-1/Tier-2 basins!
        sv, base_prog, v = _build_base_v_anchors()
        d2 = v["r14"] * 137
        d1 = v["r10"] * 389
        d0 = v["r12"] + v["r11"]
        m1, m2 = v["m1"], v["m2"]
        t_early1 = (d2 * m2 + d1) * m1 - d0
        t_early2 = (d2 * m2 - d1) * m1 + d0
        # Build bloated early binary-like chains for t_early1 & t_early2 BEFORE base_prog anchors!
        prog: list[list[object]] = [["/", 0, 0, 6]]  # r6 = 1
        _append_binary_chain(prog, t_early1, reg_one=6, reg_acc=7)
        _append_binary_chain(prog, t_early2, reg_one=6, reg_acc=8)
        # Shift base_prog destination regs by +4 so they don't overwrite sv[0..5]
        # Actually sv are regs 0..5, and t_early1/2 are already hit in regs 7 & 8!
        # So we can append base_prog verbatim right after (it uses regs 6..17 cleanly!).
        prog.extend([list(ins) for ins in base_prog])
        # Keep >= 130 ops total so cur_len >= 120 triggers Pass B Heavy-Deferral naturally!
        assert len(prog) >= 130

        anchor_targets = [v["m1"], v["m2"], v["m3"], v["r9"], v["r10"], v["r11"],
                          v["r12"], v["r13"], v["r14"], v["r15"], v["r16"], v["r17"]]
        all_targets = tuple([t_early1, t_early2] + anchor_targets)
        vl = max(all_targets) * 2 + 1_000_000
        puzzle = Puzzle(
            id="r1cong_heavy_defer_test",
            starting_values=sv,
            targets=all_targets,
            value_limit=vl,
            registers=NUM_REGISTERS,
            family="independent",
        )
        assert verify_program(puzzle, prog).valid

        arch_path = tmp_path / "basins_r1cong_test.jsonl"
        stats: dict[str, Any] = {}
        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="r1cong",
            sa_iters=10,
            time_per_puzzle=6.0,
            seed=42,
            export_basins=arch_path,
            stats_out=stats,
        )[0]
        vr = verify_program(puzzle, opt)
        assert vr.valid, vr.error
        assert vr.instruction_count < len(prog) - 80, (
            f"Expected massive compression from {len(prog)}, got {vr.instruction_count}"
        )
        assert arch_path.is_file()
        lines = [ln for ln in arch_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["id"] == puzzle.id
        valid_tags = {"r1cong_hub", "r1cong_leaf", "r1cong_defer", "polish"}
        for b in rec["basins"]:
            assert b["tag"] in valid_tags
            assert isinstance(b["ops"], int)
            assert isinstance(b["half_step"], int)
            assert isinstance(b["ft_step"], int)
            assert verify_program(puzzle, b["program"]).valid

        # 2. Verify Super CP-SAT discover_auto_basins scans r1cong archives, stays dataset-safe, cap <= 12!
        scored_puzzles = [
            Puzzle(id="scored_0001", starting_values=(2, 3), targets=(6,), value_limit=100),
            Puzzle(id="scored_0002", starting_values=(2, 5), targets=(10,), value_limit=100),
        ]
        runs_dir = tmp_path / "runs"
        runs_dir.mkdir()

        r1_dir = runs_dir / "20261224_100000_cpp_r1cong"
        r1_dir.mkdir()
        r1_arch1 = r1_dir / "basins_archive.jsonl"
        r1_arch1.write_text(
            json.dumps({"id": "scored_0001", "basins": [{"tag": "r1cong_leaf", "ops": 1, "program": [["*", 0, 1, 2]]}]}) + "\n",
            encoding="utf-8",
        )
        r1_arch2 = runs_dir / "basins_r1cong_s42.jsonl"
        r1_arch2.write_text(
            json.dumps({"id": "scored_0002", "basins": [{"tag": "r1cong_hub", "ops": 1, "program": [["*", 0, 1, 2]]}]}) + "\n",
            encoding="utf-8",
        )
        # Practice r1cong archive MUST be ignored on scored puzzles!
        prac_dir = runs_dir / "20261224_235959_cpp_r1cong"
        prac_dir.mkdir()
        prac_arch = prac_dir / "basins_archive.jsonl"
        prac_arch.write_text(
            json.dumps({"id": "practice_0001", "basins": [{"tag": "r1cong_defer", "ops": 1, "program": [["*", 0, 1, 2]]}]}) + "\n",
            encoding="utf-8",
        )

        found = discover_auto_basins(scored_puzzles, runs_dir=runs_dir, max_archives=12)
        found_res = {p.resolve() for p in found}
        assert r1_arch1.resolve() in found_res
        assert r1_arch2.resolve() in found_res
        assert prac_arch.resolve() not in found_res

        # Verify cap <= 12 when > 12 scored archives exist
        for idx in range(12):
            extra = runs_dir / f"basins_r1cong_s{100 + idx}.jsonl"
            extra.write_text(json.dumps({"id": "scored_0001", "basins": []}) + "\n", encoding="utf-8")
        found_cap = discover_auto_basins(scored_puzzles, runs_dir=runs_dir, max_archives=12)
        assert len(found_cap) == 12

        # End-to-end --auto-runs CLI check with r1cong archive spliced by CP-SAT!
        puzzles_csv = tmp_path / "puzzles_auto.csv"
        p_sp = Puzzle(id="scored_0001", starting_values=(2, 3, 5), targets=(30,), value_limit=100)
        _write_puzzles_csv(puzzles_csv, [p_sp])
        inc_csv = tmp_path / "inc_auto.csv"
        bloated_sp = [["+", 0, 1, 3], ["*", 3, 2, 4], ["+", 4, 2, 5]]  # 3 ops
        write_submission_csv_atomic(inc_csv, [p_sp.id], {p_sp.id: serialize_program(bloated_sp)}, puzzles_csv=puzzles_csv)
        runs2 = tmp_path / "runs2"
        rd2 = runs2 / "20261224_120000_cpp_r1cong"
        rd2.mkdir(parents=True)
        (rd2 / "basins_archive.jsonl").write_text(
            json.dumps({
                "id": p_sp.id,
                "basins": [{"tag": "r1cong_hub", "ops": 2, "half_step": 1, "ft_step": 1, "program": [["*", 0, 1, 3], ["*", 3, 2, 4]]}],
            }) + "\n",
            encoding="utf-8",
        )
        out_csv = tmp_path / "out_auto.csv"
        rc = recombine_main([
            "--puzzles", str(puzzles_csv),
            "--inputs", str(inc_csv),
            "--auto-runs",
            "--output", str(out_csv),
            "--runs-dir", str(runs2),
            "--workers", "1",
            "--time-per-puzzle", "3.0",
        ])
        assert rc == 0
        rep = verify_submission_csv(puzzles_csv, out_csv)
        assert rep.valid
        assert rep.total_instructions == 2


class TestReproducibilityMonotonicityEdgeCasesAndCli:
    """Test 6: Seed reproducibility, strict monotonicity, edge cases (tiny, 0-op, missing 1,
    tight vl), CLI --engine r1cong logging, and 0 compiler warnings."""

    def test_seed_reproducibility_and_strict_monotonicity(self) -> None:
        puzzle, prog, _ = _build_double_r1_leaf_fixture(tight_vl=False)
        run1 = optimize_programs([puzzle], [prog], engine="r1cong", sa_iters=10, time_per_puzzle=3.0, seed=777)[0]
        run2 = optimize_programs([puzzle], [prog], engine="r1cong", sa_iters=10, time_per_puzzle=3.0, seed=777)[0]
        assert verify_program(puzzle, run1).valid
        assert verify_program(puzzle, run2).valid
        assert len(run1) <= len(prog)
        assert run1 == run2, "r1cong_opt must be deterministic for identical --seed"

    def test_edge_cases_tiny_zero_op_missing_one_tight_vl(self) -> None:
        p_zero = Puzzle(id="edge_zero", starting_values=(7, 11), targets=(7, 11), value_limit=11)
        p_tight = Puzzle(id="edge_tight", starting_values=(6, 9), targets=(15, 54), value_limit=54)
        prog_tight = [["+", 0, 1, 2], ["*", 0, 1, 3]]
        p_tiny = Puzzle(id="edge_tiny", starting_values=(3, 5), targets=(8, 15, 23), value_limit=100)
        prog_tiny = [["+", 0, 1, 2], ["*", 0, 1, 3], ["+", 2, 3, 4]]

        puzzles = [p_zero, p_tight, p_tiny]
        progs = [[], prog_tight, prog_tiny]

        t0 = time.perf_counter()
        out = optimize_programs(puzzles, progs, engine="r1cong", sa_iters=10, time_per_puzzle=2.0, seed=42)
        elapsed = time.perf_counter() - t0
        assert elapsed < 15.0
        for puz, orig, cand in zip(puzzles, progs, out):
            vr = verify_program(puz, cand)
            assert vr.valid, f"{puz.id}: {vr.error}"
            assert vr.instruction_count <= len(orig)

    def test_cli_engine_r1cong_history_logging(self, tmp_path: Path) -> None:
        puzzle, prog, _ = _build_double_r1_leaf_fixture(tight_vl=False)
        puzzles_csv = tmp_path / "puzzles.csv"
        _write_puzzles_csv(puzzles_csv, [puzzle])
        in_csv = tmp_path / "in.csv"
        write_submission_csv_atomic(
            in_csv, [puzzle.id], {puzzle.id: serialize_program(prog)}, puzzles_csv=puzzles_csv
        )
        runs_dir = tmp_path / "runs"
        rc = opt_main([
            "--input", str(in_csv),
            "--puzzles", str(puzzles_csv),
            "--engine", "r1cong",
            "--sa-iters", "10",
            "--time-per-puzzle", "4.0",
            "--seed", "42",
            "--runs-dir", str(runs_dir),
        ])
        assert rc == 0
        hist = [
            json.loads(ln)
            for ln in (runs_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert len(hist) == 1
        rec = hist[0]
        assert rec["solver"] == "cpp_r1cong"
        assert rec["seed"] == 42
        assert "remat_wins" in rec
        assert "r1cong_wins" in rec
        assert set(rec["r1cong_wins"].keys()) == {"leaf_r1", "hub_r1", "step3", "defer", "polish"}
        assert "archived_basins" in rec
        assert "basins_archive" in rec
        assert Path(rec["basins_archive"]).is_file()
        assert "per_family" in rec
        assert rec["total_instructions"] < len(prog)

    def test_zero_compiler_warnings_r1cong_opt(self) -> None:
        src = REPO_ROOT / "src/cpp/r1cong_opt.cpp"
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
        assert proc.stderr.strip() == "", f"Compiler warnings in r1cong_opt.cpp:\n{proc.stderr}"
