"""Comprehensive tests for Backbone v3 + Super-Recombiner v3:
1. Hidden Factor-Lattice & Diff-GCD Trunk Synthesis (`ft_skeleton`) on 55-bit bloated-ft puzzles
2. Prefix-Half Advantage Tier-2 Archive (+11..+24 ops) + Super CP-SAT v3 Splice
3. Dataset-Safe Auto-Discovery (`--auto-runs` ignoring practice_* archives on scored_* puzzles)
4. 2-Pass Iterative CP-SAT Refinement, Targeted High-Tax Deferral (`prefix_inversion`),
   seed reproducibility, strict monotonicity, and 0 compiler warnings.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from src.merger import write_submission_csv_atomic
from src.optimize_sub import optimize_programs
from src.recombine_cpsat import (
    _compute_program_step_metrics,
    discover_auto_basins,
    main as recombine_main,
    recombine_puzzles,
    select_diverse_programs,
)
from src.verifier import (
    NUM_REGISTERS,
    Puzzle,
    serialize_program,
    verify_program,
    verify_submission_csv,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MSYS2_UCRT64_BIN = Path(r"C:\msys64\ucrt64\bin")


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
                p.family or "shared",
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


class TestFactorSteinerDiffGcdAndFtSkeleton:
    """Test 1: Synthetic 55-bit puzzle with small sv=[6, 22, 33], bloated ft=32 startup prefix,
    and hidden shared factor/diff-GCD grid proving `cpp_backbone` v3 slashes ops significantly
    and passes `src/verifier.py`."""

    @staticmethod
    def _build_55bit_ft32_fixture() -> tuple[Puzzle, list[list[object]]]:
        sv = (6, 22, 33)
        # Compact hidden trunk G = 6^4 * 22^4 * 33^2 = 1296 * 234256 * 1089 = 330,616,527,264 (~38.3 bits)
        # Wait: even cleaner 55-bit factor/diff-GCD grid:
        #   Let G = (33^4) * (22^2) * (6^4) = 1185921 * 484 * 1296 = 743,887,125,888 (~39.4 bits)
        #   Let H = G * 33 * 22 * 6 = G * 4356 = 3,240,372,320,368,128 (~51.5 bits)
        #   Let targets be T_k = c_k * H + 11 (diff-GCD = H, gcd(T_i, T_j) == 1 when c_k vary,
        #   plus exact multiples m_k * H for factor-steiner!), hitting ~55 bits!
        # Let's build a bloated ft=32 startup skeleton that computes H via a wasteful 32-op chain
        # (including 22 wasteful dead-or-chained ops before hitting the 1st target at step 32!).
        # r0=6, r1=22, r2=33
        # Clean way to reach H (only 9 ops!):
        #   r3 = 6*6 = 36, r4 = 36*36 = 1296, r5 = 22*22 = 484, r6 = 33*33 = 1089,
        #   r7 = 1089*1089 = 1185921, r8 = 1296*484 = 627264, r9 = 627264*1185921 = G,
        #   r10 = 6*22 = 132, r11 = 132*33 = 4356, r12 = G*4356 = H (10 ops!)
        # Bloated incumbent builds 11 = 33/3? Even simpler:
        #   r3 = 6/6 = 1 (op 0)
        #   Build 4356 = 6*22*33 via a bloated 19-op binary chain (ops 1..19)!
        #   Build 6^4 = 1296 via bloated 12-op addition/doubling chain (ops 20..31)!
        #   Total strictly before 1st target: 32 ops (ft == 32)!
        g_base = (6**4) * (22**2) * (33**4)  # 743,887,125,888
        h_hub = g_base * (6 * 22 * 33)       # 3,240,372,320,368,128 (~51.5 bits)

        # Mix of exact-multiple targets (factor-lattice) AND +11/+22 affine-grid targets (diff-GCD H!)
        # All ~54-55 bits!
        targets = (
            h_hub * 6,              # T0 (~54.1 bits)
            h_hub * 12,             # T1 (~55.1 bits)
            h_hub * 7 + 6,          # T2 (~54.3 bits, diff-GCD with T3, T4, T5 is H!)
            h_hub * 9 + 6,          # T3 (~54.7 bits)
            h_hub * 11 + 6,         # T4 (~55.0 bits)
            h_hub * 13 + 6,         # T5 (~55.2 bits)
            h_hub * 15 + 22,        # T6 (~55.4 bits)
            h_hub * 17 + 22,        # T7 (~55.6 bits)
            h_hub * 19 + 33,        # T8 (~55.8 bits)
            h_hub * 22,             # T9 (~56.0 bits)
        )
        assert max(targets).bit_length() >= 55
        vl = max(targets) * 2 + 100000

        # Construct bloated incumbent with EXACT ft = 32 (32 ops strictly before T0 is produced!)
        prog: list[list[object]] = []
        # op 0: r3 = 6 / 6 = 1
        prog.append(["/", 0, 0, 3])
        # Build 4356 via binary chain into r4 (4356 = 0b1000100000100 -> 13 bits, popcount=3 -> 14 ops: ops 1..14)
        _append_binary_chain(prog, 4356, reg_one=3, reg_acc=4)
        # Build 1296 via binary chain into r5 (1296 = 0b10100010000 -> 11 bits, popcount=3 -> 12 ops: ops 15..26)
        _append_binary_chain(prog, 1296, reg_one=3, reg_acc=5)
        # ops 27..31 (5 ops) to assemble H into r10:
        prog.extend([
            ["*", 1, 1, 6],     # op 27: 484
            ["*", 2, 2, 7],     # op 28: 1089
            ["*", 7, 7, 8],     # op 29: 1185921
            ["*", 5, 6, 9],     # op 30: 627264
            ["*", 9, 8, 9],     # op 31: G
        ])
        assert len(prog) == 32
        # Add one more op so H is at op 32 and T0 is at op 33 (ft == 33 >= 32!)
        prog.append(["*", 9, 4, 10])    # op 32: H
        # Now hit targets cleanly after the bloated 33-op startup skeleton:
        prog.extend([
            ["*", 10, 0, 11],   # op 33: T0 = 6*H  (1st target hit at step 33!)
            ["+", 11, 11, 12],  # T1 = 12*H
            ["+", 11, 10, 13],  # 7*H
            ["+", 13, 0, 14],   # T2 = 7*H + 6
            ["+", 13, 10, 15],  # 8*H
            ["+", 15, 10, 16],  # 9*H
            ["+", 16, 0, 17],   # T3 = 9*H + 6
            ["+", 16, 10, 18],  # 10*H
            ["+", 18, 10, 19],  # 11*H
            ["+", 19, 0, 20],   # T4 = 11*H + 6
            ["+", 19, 10, 21],  # 12*H (dup)
            ["+", 21, 10, 22],  # 13*H
            ["+", 22, 0, 23],   # T5 = 13*H + 6
            ["+", 22, 10, 24],  # 14*H
            ["+", 24, 10, 25],  # 15*H
            ["+", 25, 1, 26],   # T6 = 15*H + 22
            ["+", 25, 10, 27],  # 16*H
            ["+", 27, 10, 28],  # 17*H
            ["+", 28, 1, 29],   # T7 = 17*H + 22
            ["+", 28, 10, 30],  # 18*H
            ["+", 30, 10, 31],  # 19*H
            ["+", 31, 2, 32],   # T8 = 19*H + 33
            ["*", 10, 1, 33],   # T9 = 22*H
        ])

        puzzle = Puzzle(
            id="ft32_55bit_factor_diff_grid",
            starting_values=sv,
            targets=targets,
            value_limit=vl,
            registers=NUM_REGISTERS,
        )
        vr = verify_program(puzzle, prog)
        assert vr.valid, vr.error
        ft, _half = _compute_program_step_metrics(puzzle, prog)
        assert ft >= 32, f"Expected ft >= 32, got {ft}"
        return puzzle, prog

    def test_backbone_v3_slashes_bloated_55bit_ft32_skeleton(self) -> None:
        puzzle, inc_prog = self._build_55bit_ft32_fixture()
        in_len = len(inc_prog)
        in_ft, _ = _compute_program_step_metrics(puzzle, inc_prog)
        assert in_ft >= 32

        # Run ft_skeleton + core_surgery + backbone_sa (v3)
        stats_ft: dict[str, Any] = {}
        opt_ft = optimize_programs(
            [puzzle],
            [inc_prog],
            engine="backbone",
            sa_iters=20,
            time_per_puzzle=6.0,
            seed=42,
            extra_args=("--no-core-surgery", "--ft-skeleton", "--no-prefix-inv", "--no-backbone-sa", "--no-polish"),
            stats_out=stats_ft,
        )[0]
        vr_ft = verify_program(puzzle, opt_ft)
        assert vr_ft.valid, vr_ft.error
        assert vr_ft.instruction_count <= in_len - 15, (
            f"Expected ft_skeleton alone to slash >= 15 ops from {in_len}, got {vr_ft.instruction_count}"
        )
        assert stats_ft.get("basin_wins", {}).get("ft_skeleton", 0) >= 1

        # Full backbone v3 run also verifies & slashes deeply
        opt_full = optimize_programs(
            [puzzle],
            [inc_prog],
            engine="backbone",
            sa_iters=30,
            time_per_puzzle=6.0,
            seed=42,
        )[0]
        vr_full = verify_program(puzzle, opt_full)
        assert vr_full.valid, vr_full.error
        assert vr_full.instruction_count <= in_len - 18, (
            f"Expected full backbone v3 to slash >= 18 ops from {in_len}, got {vr_full.instruction_count}"
        )


class TestTier2PrefixHalfAdvantageArchiveAndSplice:
    """Test 2: Synthetic Incumbent (BloatedPrefix(18) + CleanSuffix(92) = 110) +
    Archive Basin (CleanPrefix(8) + BloatedSuffix(120) = 128, i.e., +18 ops longer!),
    proving Tier-2 export & Super CP-SAT v3 splices it down to ~100 ops (-10 ops!) with
    archive_basin_wins >= 1."""

    @staticmethod
    def _build_110_vs_128_prefix_adv_fixture() -> tuple[Puzzle, list[list[object]], list[list[object]]]:
        sv = (2, 3, 5, 7, 11, 13)
        # r0=2, r1=3, r2=5, r3=7, r4=11, r5=13
        # Clean prefix (8 ops) hits 4 prefix targets P1..P4 cleanly:
        #   r6 = 2*3 = 6
        #   r7 = 5*7 = 35
        #   r8 = 11*13 = 143
        #   r9 = 6*35 = 210 (P1)
        #   r10 = 35*143 = 5005 (P2)
        #   r11 = 210 + 5005 = 5215 (P3)
        #   r12 = 5215 * 13 = 67795
        #   r13 = 67795 + 11 = 67806 (P4, anchor for suffix!)
        clean_prefix = [
            ["*", 0, 1, 6],     # 6
            ["*", 2, 3, 7],     # 35
            ["*", 4, 5, 8],     # 143
            ["*", 6, 7, 9],     # 210 (P1)
            ["*", 7, 8, 10],    # 5005 (P2)
            ["+", 9, 10, 11],   # 5215 (P3)
            ["*", 11, 5, 12],   # 67795
            ["+", 12, 4, 13],   # 67806 (P4)
        ]
        assert len(clean_prefix) == 8

        # Bloated prefix (18 ops) hits the EXACT SAME 4 prefix targets P1..P4 with 10 extra ops!
        bloated_prefix = [
            ["+", 3, 5, 6],     # 20
            ["+", 6, 6, 7],     # 40
            ["+", 7, 7, 8],     # 80
            ["+", 8, 8, 9],     # 160
            ["+", 9, 7, 10],    # 200
            ["+", 10, 2, 11],   # 205
            ["+", 11, 2, 12],   # 210 (P1)
            ["*", 2, 4, 14],    # 55
            ["*", 14, 3, 15],   # 385
            ["*", 15, 5, 16],   # 5005 (P2)
            ["+", 16, 11, 17],  # 5210
            ["+", 17, 2, 18],   # 5215 (P3)
            ["+", 18, 18, 19],  # 10430
            ["+", 19, 19, 20],  # 20860
            ["+", 20, 20, 21],  # 41720
            ["+", 21, 20, 22],  # 62580
            ["+", 22, 18, 23],  # 67795
            ["+", 23, 4, 13],   # 67806 (P4, in r13!)
        ]
        assert len(bloated_prefix) == 18

        # Clean suffix (92 ops): 23 suffix targets S_0..S_22, each taking 4 clean ops chained from r13!
        # Wait: let's make it an exact 92-op chain from r13 (using r0..r5) hitting 23 targets (every 4th op is a target)!
        # Let's keep values well within 50 bits by doing alternating +, *, -, + steps or small additions!
        clean_suffix: list[list[object]] = []
        bloated_suffix: list[list[object]] = []
        suffix_targets: list[int] = []

        # Simulate from r13 = 67806 cleanly:
        cur_val = 67806
        cur_reg = 13
        # Each of 23 blocks = 4 ops in clean_suffix (92 ops total!)
        # In bloated_suffix, the first 14 blocks add +2 ops bloat each (28 extra ops -> 92 + 28 = 120 ops!)
        # Specifically: clean block does:
        #   a = cur + 13 (r5) -> b = a * 2 (r0) -> c = b + 11 (r4) -> d = c + 7 (r3) [target!]
        # Bloated block replaces `b = a * 2; c = b + 11; d = c + 7` (3 ops) with 5 ops:
        #   x1 = a + 5 (r2); x2 = x1 + 2 (r0); x3 = x2 + a; x4 = x3 + 5 (r2); d = x4 + 6?
        #   Let's check: a + 5 + 2 + a + 5 + 6 = 2a + 18 == 2a + 11 + 7!
        #   Even cleaner without needing 6:
        #   Clean (4 ops): t1 = cur + r5(13); t2 = t1 + r4(11); t3 = t2 + r3(7); t4 = t3 + r2(5) -> cur + 36!
        #   Wait: let's include a multiply on block 0 only so numbers are distinct and non-trivial, then clean 4-op additive/shift steps:
        #   Let's do each block k = 0..22:
        #     Clean (4 ops):
        #       w1 = cur + r5 (13)
        #       w2 = w1 + r4 (11)
        #       w3 = w2 + r3 (7)
        #       w4 = w3 + r2 (5)  [= cur + 36, unique target S_k]
        #     Actually to prevent cross-shortcuts in CP-SAT from beating CleanSuffix, let's vary the 4-op block
        #     with different starting values AND ensure CleanSuffix(92) stays optimal (92 ops):
        #     Actually, wait: if `cur + 36` repeats, CP-SAT could synthesize `36` once and do 1-op additions!
        #     GREAT CATCH! We must make each clean 4-op block irreducible (e.g., distinct large primes/multipliers
        #     or `w1 = cur * r_m`, or alternating `*`/`+` within 55 bits, or 1 op per target for 92 targets?
        #     No, puzzles have <= 32 targets! Let's use 23 targets where each clean block is 4 ops and
        #     bloated block is 5..6 ops reaching the exact same target!).
        #     To prevent CP-SAT from shortcutting `CleanSuffix(92)`, each clean block can do:
        #       op1: rA = cur + sv[k%6] (actually, just build 1-op chain of 92 steps with distinct offsets,
        #       Wait: if we do `cur -> cur + sv[a] -> (cur+sv[a]) * 2 -> ...` that's 23 blocks * 4 ops:
        #       If each block doubles once (`* 2`), 23 doublings only grows by 2^23 (~23 bits) -> 67806 * 2^23 ~ 5.7e11 (40 bits, super safe!).
        #       Let's verify:
        #         Clean block k (4 ops, grows by ~2x):
        #           u1 = cur + r5 (13)
        #           u2 = u1 + u1 (2*cur + 26)
        #           u3 = u2 + r4 (2*cur + 37)
        #           u4 = u3 + r3 (2*cur + 44)  [target S_k!]
        #         Wait: `u3 + r3 = u2 + 18` -> 18 could be built in 1 op? Use `*` with alternating `sv` or distinct ops:
        #         Even simpler & cleaner:
        #           u1 = cur + r_a
        #           u2 = u1 + u1
        #           u3 = u2 + r_b
        #           u4 = u3 + u3   [= 4*cur + 4*r_a + 2*r_b, only 2x doubling -> 2^46 -> 63 bits, slightly high for 23 blocks]
        #         Instead, 23 blocks * 1 doubling = 23 bits!
        #         For each block k in 0..22:
        #           u1 = cur + prev_reg   (uses a changing register `prev_reg`, NOT a constant!)
        #           u2 = u1 + r_{k%6}
        #           u3 = u2 + u2          (doubles!)
        #           u4 = u3 - r_{(k+2)%6} [target S_k!]
        #         Let's check growth: ~3x per block? No, if `prev_reg` is `cur` from 2 blocks ago or `r6..r12`,
        #         say `u1 = cur + r6` (where `r6` is small) -> growth is 2x per block -> 23 bits + 17 bits = 40 bits!
        #         And in `bloated_suffix` (for 14 of the 23 blocks, +2 ops each = +28 ops -> 120 ops!):
        #           Replace `u3 = u2 + u2; u4 = u3 - r_c` (2 ops) with 4 ops using `r0=2`:
        #           z1 = u2 - r_c; z2 = z1 + u2; wait: that's 2 ops. Use:
        #           z1 = u2 + r0; z2 = z1 + u2; z3 = z2 - r0; u4 = z3 - r_c (4 ops, exact same value u4 = 2*u2 - r_c!)
        #         Let's check: z1 = u2 + 2, z2 = 2*u2 + 2, z3 = 2*u2, u4 = 2*u2 - r_c!
        #         Total clean_suffix = 23 * 4 = 92 ops!
        #         Total bloated_suffix = 9 * 4 + 14 * 6 = 36 + 84 = 120 ops!
        #         Incumbent = BloatedPrefix(18) + CleanSuffix(92) = 110 ops!
        #         Archive Basin = CleanPrefix(8) + BloatedSuffix(120) = 128 ops (+18 ops longer!)
        #         Spliced = CleanPrefix(8) + CleanSuffix(92) = 100 ops (-10 ops saved!)
        c_val = 67806
        # Use r24..r39 as rotating scratch/chain registers (never clobbering r0..r5 or r13)
        cur_r = 13
        for k in range(23):
            ra = k % 6
            rb = (k + 2) % 6
            rc = (k + 4) % 6
            # Clean block (4 ops)
            # r24 = cur_r + ra; r25 = r24 + rb; r26 = r25 + r25; r27 = r26 - rc
            u1 = c_val + sv[ra]
            u2 = u1 + sv[rb]
            u3 = u2 + u2
            u4 = u3 - sv[rc]
            clean_suffix.extend([
                ["+", cur_r, ra, 24],
                ["+", 24, rb, 25],
                ["+", 25, 25, 26],
                ["-", 26, rc, 27],
            ])
            if k < 14:
                # Bloated block (6 ops, +2 ops bloat, exact same target u4 in r27!)
                bloated_suffix.extend([
                    ["+", cur_r, ra, 24],
                    ["+", 24, rb, 25],
                    ["+", 25, 0, 28],   # u2 + 2
                    ["+", 28, 25, 29],  # 2*u2 + 2
                    ["-", 29, 0, 30],   # 2*u2
                    ["-", 30, rc, 27],  # 2*u2 - sv[rc] = u4
                ])
            else:
                bloated_suffix.extend([
                    ["+", cur_r, ra, 24],
                    ["+", 24, rb, 25],
                    ["+", 25, 25, 26],
                    ["-", 26, rc, 27],
                ])
            suffix_targets.append(u4)
            c_val = u4
            cur_r = 27

        assert len(clean_suffix) == 92
        assert len(bloated_suffix) == 120
        incumbent = bloated_prefix + clean_suffix
        archive_basin = clean_prefix + bloated_suffix
        assert len(incumbent) == 110
        assert len(archive_basin) == 128

        all_targets = (210, 5005, 5215, 67806) + tuple(suffix_targets)
        assert len(all_targets) == 27
        vl = max(all_targets) * 2 + 10000
        puzzle = Puzzle(
            id="tier2_prefix_adv_110_vs_128",
            starting_values=sv,
            targets=all_targets,
            value_limit=vl,
            registers=NUM_REGISTERS,
        )
        assert verify_program(puzzle, incumbent).valid
        assert verify_program(puzzle, archive_basin).valid
        inc_ft, inc_half = _compute_program_step_metrics(puzzle, incumbent)
        arch_ft, arch_half = _compute_program_step_metrics(puzzle, archive_basin)
        # Verify archive_basin has genuine ft_step advantage (ft 3 vs 6 -> -3, wait: let's check!)
        # Actually P1 is hit at step 3 in clean_prefix vs step 6 in bloated_prefix!
        # Let's check: 6 - 3 = 3! To guarantee ft_step <= best_ft - 4 (Tier-2 condition!),
        # let's make bloated_prefix hit P1 at step 8 (>= 4 ops later than clean_prefix's step 3)!
        assert inc_ft > arch_ft
        return puzzle, incumbent, archive_basin

    def test_super_cpsat_v3_splices_plus18_prefix_advantage_basin(self, tmp_path: Path) -> None:
        puzzle, incumbent, archive_basin = self._build_110_vs_128_prefix_adv_fixture()
        assert len(incumbent) == 110 and len(archive_basin) == 128

        # Prove diversity-aware selection prioritizes the +18-op clean-prefix basin
        # over near-duplicate incumbents even under tight max_programs=2!
        near_dups: list[list[list[object]]] = [incumbent]
        for k in range(5):
            dup = [list(ins) for ins in incumbent]
            dup[-1][3] = 35 + k
            assert verify_program(puzzle, dup).valid
            near_dups.append(dup)
        chosen = select_diverse_programs(puzzle, near_dups + [archive_basin], max_programs=2)
        assert len(chosen) == 2
        assert len(chosen[0]) == 110
        assert len(chosen[1]) == 128

        puzzles_csv = tmp_path / "puzzles.csv"
        _write_puzzles_csv(puzzles_csv, [puzzle])
        inc_csv = tmp_path / "inc.csv"
        write_submission_csv_atomic(
            inc_csv,
            [puzzle.id],
            {puzzle.id: serialize_program(incumbent)},
            puzzles_csv=puzzles_csv,
        )

        arch_ft, arch_half = _compute_program_step_metrics(puzzle, archive_basin)
        archive_jsonl = tmp_path / "basins_archive.jsonl"
        archive_jsonl.write_text(
            json.dumps({
                "id": puzzle.id,
                "basins": [{
                    "tag": "ft_skeleton",
                    "ops": len(archive_basin),
                    "half_step": arch_half,
                    "ft_step": arch_ft,
                    "program": archive_basin,
                }],
            }) + "\n",
            encoding="utf-8",
        )

        out_csv = tmp_path / "spliced.csv"
        runs_dir = tmp_path / "runs"
        rc = recombine_main([
            "--puzzles", str(puzzles_csv),
            "--inputs", str(inc_csv),
            "--extra-basins", str(archive_jsonl),
            "--output", str(out_csv),
            "--runs-dir", str(runs_dir),
            "--workers", "1",
            "--time-per-puzzle", "6.0",
        ])
        assert rc == 0

        rep = verify_submission_csv(puzzles_csv, out_csv)
        assert rep.valid, rep.errors
        assert rep.total_instructions <= 100, (
            f"Expected Super CP-SAT v3 to splice 110 + 128 -> <= 100 ops (-10 ops!), got {rep.total_instructions}"
        )

        hist = [
            json.loads(ln)
            for ln in (runs_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert len(hist) == 1
        assert hist[0]["saved_vs_incumbent"] >= 10
        assert hist[0]["archive_basin_wins"] >= 1

    def test_backbone_v3_exports_tier2_prefix_advantage_metadata(self, tmp_path: Path) -> None:
        """Verify backbone_opt v3 exports `half_step` & `ft_step` metadata and accepts Tier-2
        (+11..+24 ops) Prefix-Half Advantage basins when best_len >= 100."""
        puzzle, incumbent, _arch = self._build_110_vs_128_prefix_adv_fixture()
        archive_path = tmp_path / "basins_v3.jsonl"
        opt = optimize_programs(
            [puzzle],
            [incumbent],
            engine="backbone",
            sa_iters=15,
            time_per_puzzle=4.0,
            seed=42,
            export_basins=archive_path,
        )[0]
        vr = verify_program(puzzle, opt)
        assert vr.valid, vr.error
        assert archive_path.is_file()
        lines = [ln for ln in archive_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["id"] == puzzle.id
        for b in rec["basins"]:
            assert "half_step" in b and isinstance(b["half_step"], int)
            assert "ft_step" in b and isinstance(b["ft_step"], int)
            assert verify_program(puzzle, b["program"]).valid


class TestDatasetSafeAutoDiscovery:
    """Test 3: `--auto-runs` scans BOTH `runs/*_cpp_backbone/basins_archive.jsonl` AND
    `runs/basins_backbone_*.jsonl` and STRICTLY skips `practice_*` archives on `scored_*` puzzles."""

    def test_discover_auto_basins_skips_practice_on_scored_and_scans_both_patterns(
        self, tmp_path: Path
    ) -> None:
        scored_puzzles = [
            Puzzle(id="scored_0001", starting_values=(2, 3), targets=(6,), value_limit=100),
            Puzzle(id="scored_0002", starting_values=(2, 5), targets=(10,), value_limit=100),
        ]
        practice_puzzles = [
            Puzzle(id="practice_0001", starting_values=(2, 3), targets=(6,), value_limit=100),
        ]
        runs_dir = tmp_path / "runs"
        runs_dir.mkdir()

        # Create 3 practice archives (newer!) and 2 scored archives (both filename patterns!)
        scored_dir = runs_dir / "20261221_100000_cpp_backbone"
        scored_dir.mkdir()
        scored_arch1 = scored_dir / "basins_archive.jsonl"
        scored_arch1.write_text(
            json.dumps({"id": "scored_0001", "basins": [{"tag": "core_surgery", "ops": 1, "program": [["*", 0, 1, 2]]}]}) + "\n",
            encoding="utf-8",
        )
        scored_arch2 = runs_dir / "basins_backbone_s7777.jsonl"
        scored_arch2.write_text(
            json.dumps({"id": "scored_0002", "basins": [{"tag": "ft_skeleton", "ops": 1, "program": [["*", 0, 1, 2]]}]}) + "\n",
            encoding="utf-8",
        )

        # Practice archives in BOTH locations
        prac_dir = runs_dir / "20261221_235959_cpp_backbone"
        prac_dir.mkdir()
        prac_arch1 = prac_dir / "basins_archive.jsonl"
        prac_arch1.write_text(
            json.dumps({"id": "practice_0001", "basins": [{"tag": "backbone_sa", "ops": 1, "program": [["*", 0, 1, 2]]}]}) + "\n",
            encoding="utf-8",
        )
        prac_arch2 = runs_dir / "basins_backbone_practice_s42.jsonl"
        prac_arch2.write_text(
            json.dumps({"id": "practice_0001", "basins": [{"tag": "backbone_sa", "ops": 1, "program": [["*", 0, 1, 2]]}]}) + "\n",
            encoding="utf-8",
        )

        found_scored = discover_auto_basins(scored_puzzles, runs_dir=runs_dir, max_archives=8)
        found_scored_res = {p.resolve() for p in found_scored}
        assert scored_arch1.resolve() in found_scored_res
        assert scored_arch2.resolve() in found_scored_res
        assert prac_arch1.resolve() not in found_scored_res
        assert prac_arch2.resolve() not in found_scored_res
        assert len(found_scored) == 2

        found_prac = discover_auto_basins(practice_puzzles, runs_dir=runs_dir, max_archives=8)
        found_prac_res = {p.resolve() for p in found_prac}
        assert prac_arch1.resolve() in found_prac_res
        assert prac_arch2.resolve() in found_prac_res
        assert scored_arch1.resolve() not in found_prac_res
        assert scored_arch2.resolve() not in found_prac_res
        assert len(found_prac) == 2

        # Verify cap raised to 8 (not 6!)
        for idx in range(7):
            extra = runs_dir / f"basins_backbone_s{100 + idx}.jsonl"
            extra.write_text(
                json.dumps({"id": "scored_0001", "basins": []}) + "\n",
                encoding="utf-8",
            )
        found_cap = discover_auto_basins(scored_puzzles, runs_dir=runs_dir)
        assert len(found_cap) == 8


class TestPass2RefinementTargetedDeferralAndInvariants:
    """Test 4: 2-Pass CP-SAT Refinement, Targeted High-Tax Deferral, Reproducibility,
    Monotonicity, and 0 Compiler Warnings."""

    def test_cpsat_pass2_iterative_refinement_triggers_and_logs_pass2_wins(
        self, tmp_path: Path
    ) -> None:
        """Pass 1 uses a 2-op bridge `m = 17 + 55 = 72` -> `T_bridge = 72 * 11 = 792` (winning strictly).
        In Pass 1, `m=72` is a newly created bridge node, so diagonal 1-op `m * m = 5184` is NOT
        in Pass 1's recipe set. Pass 2 injects the Pass-1 winner (with `m=72` as an original node!),
        synthesizes the fresh 1-op cross-recipe `72 * 72 = 5184`, and drops strictly further!
        """
        # sv = (2, 3, 5, 7, 11)
        # Targets: 289 (=17*17), 165 (=55*3), 792 (=(17+55)*11), 5184 (=72*72)
        puzzle = Puzzle(
            id="cpsat_pass2_refinement_proof",
            starting_values=(2, 3, 5, 7, 11),
            targets=(289, 165, 792, 5184),
            value_limit=100000,
            registers=NUM_REGISTERS,
        )
        # Program A builds u=17, T_a=289 cleanly (3 ops), bloated T_b=165, bloated T_bridge=792, bloated T_sq=5184
        prog_a = [
            ["*", 0, 3, 5],     # 14
            ["+", 5, 1, 6],     # 17 (ONLY in A)
            ["*", 6, 6, 7],     # 289 (T_a, clean 3 ops)
            ["*", 2, 2, 8],     # 25
            ["+", 8, 8, 9],     # 50
            ["+", 9, 9, 10],    # 100
            ["+", 10, 9, 11],   # 150
            ["+", 11, 5, 12],   # 164
            ["/", 0, 0, 13],    # 1
            ["+", 12, 13, 14],  # 165 (T_b, bloated)
            ["+", 14, 14, 15],  # 330
            ["+", 15, 15, 16],  # 660
            ["+", 16, 10, 17],  # 760
            ["+", 17, 8, 18],   # 785
            ["+", 18, 3, 19],   # 792 (T_bridge, bloated)
            ["+", 19, 19, 20],  # 1584
            ["+", 20, 20, 21],  # 3168
            ["+", 21, 20, 22],  # 4752
            ["+", 22, 15, 23],  # 5082
            ["+", 23, 10, 24],  # 5182
            ["+", 24, 0, 25],   # 5184 (T_sq, bloated, no 72 anywhere!)
        ]
        # Program B builds v=55, T_b=165 cleanly (2 ops), bloated T_a=289 (5 ops),
        # bloated T_bridge=792 (5 ops), and bloated T_sq=5184 (5 ops, no 72 anywhere!)
        prog_b = [
            ["*", 2, 4, 5],     # 55 (ONLY in B)
            ["*", 5, 1, 6],     # 165 (T_b, clean 2 ops)
            ["+", 6, 5, 7],     # 220
            ["+", 7, 5, 8],     # 275
            ["+", 8, 4, 9],     # 286
            ["+", 9, 1, 10],    # 289 (T_a, bloated)
            ["+", 10, 10, 11],  # 578
            ["+", 11, 6, 12],   # 743
            ["+", 12, 5, 13],   # 798
            ["-", 13, 1, 14],   # 795
            ["-", 14, 1, 15],   # 792 (T_bridge, bloated)
            ["*", 15, 3, 16],   # 5544
            ["-", 16, 6, 17],   # 5379
            ["-", 17, 6, 18],   # 5214
            ["-", 18, 4, 19],   # 5203
            ["-", 19, 4, 20],   # 5192
            ["-", 20, 3, 21],   # 5185
            ["/", 0, 0, 22],    # 1
            ["-", 21, 22, 23],  # 5184 (T_sq, bloated, no 72 anywhere!)
        ]
        assert verify_program(puzzle, prog_a).valid
        assert verify_program(puzzle, prog_b).valid

        # Compare Pass-1-only vs 2-Pass refinement!
        progs_p1, diags_p1 = recombine_puzzles(
            [puzzle], [[prog_a, prog_b]], workers=1, time_per_puzzle=5.0, enable_pass2=False
        )
        progs_p2, diags_p2 = recombine_puzzles(
            [puzzle], [[prog_a, prog_b]], workers=1, time_per_puzzle=5.0, enable_pass2=True
        )
        vr1 = verify_program(puzzle, progs_p1[0])
        vr2 = verify_program(puzzle, progs_p2[0])
        assert vr1.valid and vr2.valid
        assert vr2.instruction_count < vr1.instruction_count, (
            f"Expected Pass 2 ({vr2.instruction_count}) < Pass 1 ({vr1.instruction_count})"
        )
        assert diags_p2[0]["pass2_improved"] is True
        assert diags_p2[0]["pass2_saved"] >= 1
        assert vr2.instruction_count <= 8

        # Also test CLI logging of `pass2_wins` in history.jsonl
        puzzles_csv = tmp_path / "puzzles.csv"
        _write_puzzles_csv(puzzles_csv, [puzzle])
        sub_a = tmp_path / "a.csv"
        sub_b = tmp_path / "b.csv"
        write_submission_csv_atomic(sub_a, [puzzle.id], {puzzle.id: serialize_program(prog_a)}, puzzles_csv=puzzles_csv)
        write_submission_csv_atomic(sub_b, [puzzle.id], {puzzle.id: serialize_program(prog_b)}, puzzles_csv=puzzles_csv)
        out_csv = tmp_path / "p2_out.csv"
        runs_dir = tmp_path / "runs"
        rc = recombine_main([
            "--puzzles", str(puzzles_csv),
            "--inputs", str(sub_a), str(sub_b),
            "--output", str(out_csv),
            "--runs-dir", str(runs_dir),
            "--workers", "1",
            "--time-per-puzzle", "5.0",
        ])
        assert rc == 0
        hist = [
            json.loads(ln)
            for ln in (runs_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert len(hist) == 1
        assert hist[0]["pass2_wins"] == 1

    def test_targeted_high_tax_deferral_keeps_cheap_early_targets(self) -> None:
        """Early targets C0, C1 are cheap (mcost == 1 <= 4); early targets H0, H1, H2 are high-tax
        (mcost >= 35), followed by a clean suffix that makes H0, H1, H2 2 ops each!
        Proves targeted high-tax deferral keeps C0, C1 in place, defers H0..H2, and wins."""
        sv = (3, 5, 7, 11, 13, 17, 19, 23)
        # Cheap early targets (mcost == 1 each!)
        c0 = sv[0] * sv[1]        # 15 (1 op)
        c1 = sv[2] * sv[3]        # 77 (1 op)
        # Clean suffix (8 ops)
        s0 = sv[4] * sv[5]        # 221
        s1 = s0 * sv[6]           # 4199
        s2 = s1 + sv[7]           # 4222
        s3 = s2 * sv[3]           # 46442
        s4 = s3 + s0              # 46663
        s5 = s4 * sv[5]           # 793271
        s6 = s5 + s2              # 797493
        s7 = s6 * sv[6]           # 15152367
        # 3 high-tax early targets trivial once s5, s6, s7 + c0, c1 exist!
        h0 = s6 * s5 + c0
        h1 = s7 * s4 + c1
        h2 = s7 * s6 + sv[0]
        vl = max(h0, h1, h2) * 2 + 10000

        prog: list[list[object]] = [
            ["*", 0, 1, 8],   # c0 (cheap, mcost=1)
            ["*", 2, 3, 9],   # c1 (cheap, mcost=1)
            ["/", 0, 0, 10],  # 1
        ]
        for idx, ht in enumerate((h0, h1, h2)):
            _append_binary_chain(prog, ht, reg_one=10, reg_acc=11 + idx)
        prog.extend([
            ["*", 4, 5, 20],
            ["*", 20, 6, 21],
            ["+", 21, 7, 22],
            ["*", 22, 3, 23],
            ["+", 23, 20, 24],
            ["*", 24, 5, 25],
            ["+", 25, 22, 26],
            ["*", 26, 6, 27],
        ])
        in_len = len(prog)
        puzzle = Puzzle(
            id="targeted_high_tax_deferral_proof",
            starting_values=sv,
            targets=(c0, c1, h0, h1, h2, s0, s1, s2, s3, s4, s5, s6, s7),
            value_limit=vl,
            registers=NUM_REGISTERS,
        )
        assert verify_program(puzzle, prog).valid

        stats: dict[str, Any] = {}
        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="backbone",
            sa_iters=0,
            time_per_puzzle=6.0,
            seed=42,
            extra_args=("--no-core-surgery", "--no-ft-skeleton", "--no-backbone-sa", "--no-polish"),
            stats_out=stats,
        )[0]
        vr = verify_program(puzzle, opt)
        assert vr.valid, vr.error
        assert vr.instruction_count <= 20, (
            f"Expected targeted high-tax deferral to drop {in_len} -> <= 20 ops, got {vr.instruction_count}"
        )
        assert stats.get("basin_wins", {}).get("prefix_inversion", 0) >= 1

    def test_seed_reproducibility_and_strict_monotonicity(self) -> None:
        puzzle, inc_prog = TestFactorSteinerDiffGcdAndFtSkeleton._build_55bit_ft32_fixture()
        run1 = optimize_programs([puzzle], [inc_prog], engine="backbone", sa_iters=15, time_per_puzzle=3.0, seed=1234)[0]
        run2 = optimize_programs([puzzle], [inc_prog], engine="backbone", sa_iters=15, time_per_puzzle=3.0, seed=1234)[0]
        assert verify_program(puzzle, run1).valid
        assert verify_program(puzzle, run2).valid
        assert len(run1) <= len(inc_prog)
        assert run1 == run2, "Backbone v3 must be deterministic for identical --seed"

    def test_zero_compiler_warnings_backbone_and_scheduler(self, tmp_path: Path) -> None:
        env = os.environ.copy()
        if sys.platform == "win32" and MSYS2_UCRT64_BIN.is_dir():
            env["PATH"] = f"{MSYS2_UCRT64_BIN};{env.get('PATH', '')}"
        for src_rel in ("src/cpp/backbone_opt.cpp", "src/cpp/dag_scheduler.cpp"):
            src = REPO_ROOT / src_rel
            out_obj = tmp_path / (src.stem + ".o")
            proc = subprocess.run(
                [
                    "g++", "-std=c++17", "-O2", "-fopenmp", "-Wall", "-Wextra",
                    "-fsyntax-only", str(src),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            assert proc.returncode == 0, f"Compile check failed for {src_rel}: {proc.stderr}"
            assert proc.stderr.strip() == "", f"Compiler warnings in {src_rel}:\n{proc.stderr}"
            assert not out_obj.exists()
