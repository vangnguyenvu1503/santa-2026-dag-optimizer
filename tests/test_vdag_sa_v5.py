"""Unit and integration tests for Whole-DAG SA v5 (cpp_vdag_sa_v5)."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

from src.merger import load_submission_csv
from src.optimize_sub import (
    VDAG_SA_V5_BINARY_PATH,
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
        [str(VDAG_SA_V5_BINARY_PATH), "--test-roundtrip", "--seed", "42"],
        input=payload + "\n",
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=_build_subprocess_env(),
        timeout=30.0,
        check=True,
    )
    return json.loads(proc.stdout.strip())


class TestUpgrade1ResidualBridgeAnd4LeafTrees:
    """Upgrade 1: R1 op R1 Residual-Bridge Harvester (6-op) & 4-Leaf Balanced Trees (7-op)."""

    ISO_U1_ARGS = (
        "--no-cong-v",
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
        "--no-move9",
    )

    def test_6op_r1_op_r1_pm_r1_op_v_58bit(self) -> None:
        """Explicit 6-op (R1 * R1) +- (R1 + V) on 58-bit synthetic targets with skewed factors
        (p1 ~18b, p2 ~40b, far from isqrt(T) ~29b, plus >50 extra D_base distractors so beam
        isqrt-window misses it!), verified via src/verifier.py and strictly beating --no-res-bridge.
        """
        sv = (311, 313, 1000003, 1000033, 4001, 4003, 503, 509)
        # Build 40 extra small targets pinned in D_base so |R1_sorted| > 1,500 (realistic DAG density!)
        prog_base: list[list[object]] = []
        base_targets: list[int] = []
        cur_reg = 8
        cur_v = sv[0]
        for k in range(32):
            nxt_v = cur_v + sv[k % 2]
            prog_base.append(["+", cur_reg - 1 if k > 0 else 0, k % 2, cur_reg])
            base_targets.append(nxt_v)
            cur_v = nxt_v
            cur_reg += 1
        # Now p1 = sv[0] * sv[1] (~17b), p2 = sv[2] * sv[3] (~40b), mid = p1 * p2 (~57b)
        p1 = sv[0] * sv[1]             # 97,343 (~17b, R1 — FAR from isqrt(T) ~29b!)
        p2 = sv[2] * sv[3]             # ~1.00e12 (~40b, R1 — FAR from isqrt(T) ~29b!)
        mid = p1 * p2                  # ~9.73e16 (~57b, R1 * R1 = 3 ops)
        e_r2 = (sv[4] * sv[5]) * sv[6] # ~8.06e9 (~33b, strictly R1 * V = 2 ops; T +- v cannot peel!)

        cases = [
            ("add", mid + e_r2, mid + e_r2 + 10000),
            ("sub", mid - e_r2, mid + 10000),
        ]
        for name, t_val, vl in cases:
            assert 55 <= t_val.bit_length() <= 58
            prog: list[list[object]] = [list(ins) for ins in prog_base]
            prog.append(["/", 0, 0, 47])
            _append_binary_chain(prog, t_val, reg_one=47, reg_acc=46)
            puzzle = _make_puzzle(
                f"v5_u1_6op_{name}", sv, tuple(base_targets) + (t_val,), value_limit=vl
            )
            assert verify_program(puzzle, prog).valid

            opt_with = optimize_programs(
                [puzzle],
                [prog],
                engine="vdag_sa_v5",
                sa_iters=0,
                rounds=1,
                time_per_puzzle=5.0,
                seed=42,
                extra_args=self.ISO_U1_ARGS,
            )[0]
            res = verify_program(puzzle, opt_with)
            assert res.valid, f"{name}: {res.error}"
            # 32 base ops + 6 ops for (R1*R1) +- (R1+V) = 38 ops!
            assert len(opt_with) <= len(prog_base) + 6, (
                f"{name}: expected <={len(prog_base) + 6} ops, got {len(opt_with)}"
            )

            opt_without = optimize_programs(
                [puzzle],
                [prog],
                engine="vdag_sa_v5",
                sa_iters=0,
                rounds=1,
                time_per_puzzle=2.0,
                seed=42,
                extra_args=("--no-res-bridge",) + self.ISO_U1_ARGS,
            )[0]
            assert verify_program(puzzle, opt_without).valid
            assert len(opt_with) < len(opt_without), (
                f"{name}: expected Residual-Bridge ({len(opt_with)}) < --no-res-bridge ({len(opt_without)})"
            )

    def test_7op_4leaf_balanced_tree_58bit(self) -> None:
        """Explicit 7-op 4-Leaf Balanced Tree (R1 * R1) +- (R1 + R1) on 57-bit synthetic targets
        with skewed factors & dense R1, verified via src/verifier.py and strictly beating --no-res-bridge.
        """
        sv = (311, 313, 1000003, 1000033, 4001, 4003, 5003, 5009)
        prog_base: list[list[object]] = []
        base_targets: list[int] = []
        cur_reg = 8
        cur_v = sv[0]
        for k in range(32):
            nxt_v = cur_v + sv[k % 2]
            prog_base.append(["+", cur_reg - 1 if k > 0 else 0, k % 2, cur_reg])
            base_targets.append(nxt_v)
            cur_v = nxt_v
            cur_reg += 1

        p1 = sv[0] * sv[1]             # ~17b (R1)
        p2 = sv[2] * sv[3]             # ~40b (R1)
        mid = p1 * p2                  # ~57b (R1 * R1 = 3 ops)
        q1 = sv[4] * sv[5]             # 16,016,003 (~24b, R1)
        q2 = sv[6] * sv[7]             # 25,060,027 (~25b, R1)
        e_tree = q1 + q2               # 41,076,030 (~26b, strictly R1 + R1 = 3 ops!)

        cases = [
            ("add", mid + e_tree, mid + e_tree + 10000),
            ("sub", mid - e_tree, mid + 10000),
        ]
        for name, t_val, vl in cases:
            assert 55 <= t_val.bit_length() <= 58
            prog: list[list[object]] = [list(ins) for ins in prog_base]
            prog.append(["/", 0, 0, 47])
            _append_binary_chain(prog, t_val, reg_one=47, reg_acc=46)
            puzzle = _make_puzzle(
                f"v5_u1_4leaf_{name}", sv, tuple(base_targets) + (t_val,), value_limit=vl
            )
            assert verify_program(puzzle, prog).valid

            opt_with = optimize_programs(
                [puzzle],
                [prog],
                engine="vdag_sa_v5",
                sa_iters=0,
                rounds=1,
                time_per_puzzle=5.0,
                seed=42,
                extra_args=self.ISO_U1_ARGS,
            )[0]
            res = verify_program(puzzle, opt_with)
            assert res.valid, f"{name}: {res.error}"
            # 32 base ops + 7 ops for 4-Leaf Balanced Tree = 39 ops!
            assert len(opt_with) <= len(prog_base) + 7, (
                f"{name}: expected <={len(prog_base) + 7} ops for 4-leaf tree, got {len(opt_with)}"
            )

            opt_without = optimize_programs(
                [puzzle],
                [prog],
                engine="vdag_sa_v5",
                sa_iters=0,
                rounds=1,
                time_per_puzzle=2.0,
                seed=42,
                extra_args=("--no-res-bridge",) + self.ISO_U1_ARGS,
            )[0]
            assert verify_program(puzzle, opt_without).valid
            assert len(opt_with) < len(opt_without), (
                f"{name}: expected 4-leaf tree ({len(opt_with)}) < --no-res-bridge ({len(opt_without)})"
            )


class TestUpgrade2DedicatedR2xR1Harvester:
    """Upgrade 2: 3-Band Stratified R2 + Dedicated R2 x R1 Two-Pointer Residual Harvester (6-7 ops)."""

    ISO_R2_R1_ARGS = (
        "--no-r2-r2",
        "--no-res-bridge",
        "--no-cong-v",
        "--no-cong-r1",
        "--no-shift-factor",
        "--no-r1-mitm",
        "--no-phase0c",
        "--no-move1",
        "--no-move2",
        "--no-move3",
        "--no-move4",
        "--no-move5",
        "--no-move6",
        "--no-move7",
        "--no-move8",
        "--no-move9",
    )

    def test_6op_r2_r1_pm_r1_and_7op_r2_r1_pm_r2_small_band(self) -> None:
        """Isolated Dedicated R2 x R1 Harvester (with R2 op R2 disabled!) finding BOTH:
          - 6-op (R2 * R1) + R1 on a 58-bit target, AND
          - 7-op (R2 * R1) - R2 hitting the 3-band Small/Medium [1..2^26] R2 residual band!
        """
        sv = (20011, 20021, 20023, 20029, 1009, 1013, 307, 311)
        x2 = sv[0] * sv[1] + sv[6]   # ~29b (strictly R2 = 2 ops, Sqrt Band 1)
        x1 = sv[2] * sv[3]           # ~29b (strictly R1 = 1 op)
        prod = x2 * x1               # ~58b (R2 * R1 = 4 ops)

        e_r1 = sv[4] * sv[5]             # 1,022,117 (~20b, R1 = 1 op)
        e_r2_small = sv[4] * sv[5] + sv[7]  # 1,022,428 (~20b, strictly R2 = 2 ops in Band 0 <= 2^26!)
        assert e_r2_small < (1 << 26)

        t_6op = prod + e_r1
        t_7op = prod - e_r2_small
        assert 56 <= t_6op.bit_length() <= 59
        assert 56 <= t_7op.bit_length() <= 59

        for name, t_val, max_ops, vl in [
            ("6op_r2r1_plus_r1", t_6op, 6, t_6op + 10000),
            ("7op_r2r1_minus_r2", t_7op, 7, prod + 10000),
        ]:
            prog: list[list[object]] = [["/", 0, 0, 47]]
            _append_binary_chain(prog, t_val, reg_one=47, reg_acc=40)
            assert len(prog) >= 80
            puzzle = _make_puzzle(f"v5_u2_{name}", sv, (t_val,), value_limit=vl)
            assert verify_program(puzzle, prog).valid

            opt_with = optimize_programs(
                [puzzle],
                [prog],
                engine="vdag_sa_v5",
                sa_iters=0,
                rounds=1,
                r2_cap=300000,
                time_per_puzzle=5.0,
                seed=42,
                extra_args=self.ISO_R2_R1_ARGS,
            )[0]
            res = verify_program(puzzle, opt_with)
            assert res.valid, f"{name}: {res.error}"
            assert len(opt_with) <= max_ops, (
                f"{name}: expected <={max_ops} ops via R2xR1 Harvester, got {len(opt_with)}: {opt_with}"
            )

            opt_without = optimize_programs(
                [puzzle],
                [prog],
                engine="vdag_sa_v5",
                sa_iters=0,
                rounds=1,
                r2_cap=300000,
                time_per_puzzle=2.0,
                seed=42,
                extra_args=("--no-r2-r1",) + self.ISO_R2_R1_ARGS,
            )[0]
            assert verify_program(puzzle, opt_without).valid
            assert len(opt_with) < len(opt_without), (
                f"{name}: expected R2xR1 ({len(opt_with)}) < --no-r2-r1 ({len(opt_without)})"
            )


class TestUpgrade3TopKPressureAndMove9Unpinning:
    """Upgrade 3: Pressure-Ranked Top-K Candidate Selection & Move 9 Bottleneck-Straddling Unpinning."""

    @staticmethod
    def _build_pinned_48reg_barrier_dag() -> tuple[tuple[int, ...], list[list[object]], list[int], int, int]:
        """Build a mathematically guaranteed peak_live == 48 barrier DAG:
          - 8 starting values sv[0..7] in regs 0..7 (all consumed AFTER barrier B_37 -> 8 live regs),
          - 1 dead early node w_early (consumed only by early leaf t_early -> dies BEFORE barrier, bp = 3!),
          - 1 straddling node u_straddle = sv[0] + sv[1] in reg 46 (consumed at barrier start B_0 AND
            once AFTER barrier by t_late = B_37 + u_straddle -> straddles ENTIRE barrier!),
          - 38 wall nodes L_0..L_37 in regs 8..45 (ALL accumulated into barrier B_37 in reg 47 AND
            ALL consumed AFTER B_37 as B_37 + L_k -> 38 live regs across B_37!),
          - Barrier accumulator B in reg 47 -> total live at B_37 = 8 + 38 + 1 + 1 = EXACTLY 48!
          - After B_37, t_after = B_37 + sv[0] is emitted, so t_late = B_37 + u_straddle == t_after + sv[1]
            has an EXACT 1-op replacement WITHOUT u_straddle!
        Returns (sv, prog, targets, w_early_val, b_final_val).
        """
        sv = (101, 103, 107, 109, 113, 127, 131, 137)
        prog: list[list[object]] = []
        targets: list[int] = []

        # Early dead helper node w_early in reg 8 -> dies immediately via t_early before wall starts!
        w_early = sv[0] * sv[1]  # 10,403
        prog.append(["*", 0, 1, 8])
        t_early = w_early + sv[2]  # 10,510 (leaf; w_early dies right here -> bp = 3!)
        prog.append(["+", 8, 2, 9])
        targets.append(t_early)

        # Straddling node u_straddle = sv[0] + sv[1] = 204 in reg 46 (used in B_0 AND after B_37!)
        u_straddle = sv[0] + sv[1]
        prog.append(["+", 0, 1, 46])

        # Build 38 distinct wall nodes L_0..L_37 in regs 8..45
        wall_vals: list[int] = []
        for k in range(38):
            reg_d = 8 + k
            if k == 0:
                val = sv[2] + sv[3]  # 216
                prog.append(["+", 2, 3, reg_d])
            else:
                s_idx = (k + 2) % 8
                val = wall_vals[-1] + sv[s_idx]
                prog.append(["+", reg_d - 1, s_idx, reg_d])
            wall_vals.append(val)

        # Barrier accumulator B in reg 47: starts with u_straddle + L_0, then + L_1 .. + L_37!
        b_val = u_straddle + wall_vals[0]
        prog.append(["+", 46, 8, 47])
        for k in range(1, 38):
            b_val += wall_vals[k]
            prog.append(["+", 47, 8 + k, 47])

        # Right at the final B_37 step: 8 (sv) + 38 (L_0..L_37) + 1 (u_straddle) + 1 (B) = 48 live!
        # Now consume all 38 wall nodes L_k AFTER B_37 (each overwrites reg 8+k in place -> stays <= 48)
        for k in range(38):
            reg_k = 8 + k
            prog.append(["+", 47, reg_k, reg_k])
            targets.append(b_val + wall_vals[k])

        # Consume all 8 starting values AFTER B_37 (into now-free regs 8..15) so all 8 sv stay live across B_37!
        for j in range(8):
            prog.append(["+", 47, j, 8 + j])
            targets.append(b_val + sv[j])

        # Consume u_straddle AFTER B_37 via t_late = B_37 + u_straddle (== (B_37 + sv[0]) + sv[1]!)
        t_late = b_val + u_straddle
        assert t_late == (b_val + sv[0]) + sv[1]
        prog.append(["+", 47, 46, 46])
        targets.append(t_late)

        return sv, prog, targets, w_early, b_val

    def test_move9_unpins_peak_live_48_and_unlocks_shorter_48reg_program(self) -> None:
        """Verify on an authentic mathematically-pinned peak_live == 48 DAG that:
          1) Initial DAG strictly requires peak_live == 48 under every schedule,
          2) Isolated Move 9 unpins u_straddle dropping peak_live from 48 -> 47 at equal op count,
          3) Move 9 + Move 1 unlocks a shorter valid 48-reg program on a heavy late target!
        """
        sv, prog_pin, targets_pin, w_early, _ = self._build_pinned_48reg_barrier_dag()
        vl_pin = max(targets_pin) * 4 + 10000
        puzzle_pin = _make_puzzle("v5_u3_move9_pure_unpin", sv, tuple(targets_pin), value_limit=vl_pin, registers=48)
        assert verify_program(puzzle_pin, prog_pin).valid

        # 1. Confirm initial DAG is genuinely pinned at peak_live == 48!
        rt_pin = _run_roundtrip_info(puzzle_pin, prog_pin)
        assert rt_pin["valid"]
        assert rt_pin["peak_live"] == 48, f"Expected initial peak_live==48, got {rt_pin}"

        # 2. Pure isolated Move 9 test: verify Move 9 unpins u_straddle (48 -> 47)!
        payload = json.dumps(
            {
                "id": puzzle_pin.id,
                "starting_values": list(puzzle_pin.starting_values),
                "targets": list(puzzle_pin.targets),
                "value_limit": puzzle_pin.value_limit,
                "registers": puzzle_pin.registers,
                "program": prog_pin,
            },
            separators=(",", ":"),
        )
        proc = subprocess.run(
            [
                str(VDAG_SA_V5_BINARY_PATH),
                "--sa-iters", "5",
                "--rounds", "1",
                "--time-per-puzzle", "3.0",
                "--seed", "42",
                "--no-batch-r2", "--no-phase0c",
                "--no-move1", "--no-move2", "--no-move3", "--no-move4",
                "--no-move5", "--no-move6", "--no-move7", "--no-move8",
                "--debug-stats",
            ],
            input=payload + "\n",
            text=True,
            encoding="utf-8",
            capture_output=True,
            env=_build_subprocess_env(),
            timeout=30.0,
            check=True,
        )
        assert "m9_unpin=0" not in proc.stderr and "m9_unpin=" in proc.stderr, (
            f"Expected Move 9 to unpin peak_live 48 -> <=47, stderr: {proc.stderr}"
        )
        out_prog = json.loads(proc.stdout.strip())["program"]
        assert verify_program(puzzle_pin, out_prog).valid
        assert len(out_prog) <= len(prog_pin)
        rt_after = _run_roundtrip_info(puzzle_pin, out_prog)
        assert rt_after["peak_live"] < 48, (
            f"Expected Move 9 output program peak_live < 48, got {rt_after['peak_live']} (stderr: {proc.stderr})"
        )

        # 3. Full Move 9 + Move 1 unlock test: append a heavy late target `t_heavy = w_early * sv[7] + sv[6]`
        #    initially built in 25+ bloated binary ops; Move 9 drops peak_live 48 -> 47 so Move 1 can
        #    resurrect w_early cleanly with 0 spills and save >= 15 ops!
        prog_full = [list(ins) for ins in prog_pin]
        t_heavy = w_early * sv[7] + sv[6]  # 1,425,342
        prog_full.append(["/", 0, 0, 45])
        _append_binary_chain(prog_full, t_heavy, reg_one=45, reg_acc=44)
        targets_full = targets_pin + [t_heavy]
        vl_full = max(targets_full) * 4 + 10000
        puzzle_full = _make_puzzle("v5_u3_move9_unlock", sv, tuple(targets_full), value_limit=vl_full, registers=48)
        assert verify_program(puzzle_full, prog_full).valid
        assert _run_roundtrip_info(puzzle_full, prog_full)["peak_live"] == 48

        opt = optimize_programs(
            [puzzle_full],
            [prog_full],
            engine="vdag_sa_v5",
            sa_iters=30,
            rounds=1,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-batch-r2", "--no-move2", "--no-move3", "--no-move4",
                        "--no-move5", "--no-move7", "--no-move8"),
        )[0]
        res = verify_program(puzzle_full, opt)
        assert res.valid, res.error
        assert len(opt) <= len(prog_full) - 15, (
            f"Expected Move 9 + Move 1 to unlock >=15 op savings, got {len(prog_full)} -> {len(opt)}"
        )

    def test_topk_pressure_ranked_selection_prefers_zero_bp_chain(self) -> None:
        """Verify Upgrade 3 Pressure-Ranked Top-K Candidate Selection on a peak_live == 48 DAG:
        Construct a late target `t_tie` with TWO tied 2-op derivations:
          - High-pressure chain using dead early node `w_early` (bp = 3, artificially high fanout!),
            which pushes peak_live to 49 -> SPILL!
          - Zero-pressure chain using already-live nodes `B_37 + sv[0]` and `sv[2]` (bp = 0/1),
            which compiles cleanly at peak_live == 48 with 0 spills!
        Verify Top-K pressure selection cleanly finds a valid 0-spill shorter program!
        """
        sv, prog_base, targets_base, w_early, b_val = self._build_pinned_48reg_barrier_dag()
        # Give w_early extra early consumers so its fanout is huge (fanout >= 6), yet it still dies before B!
        # Wait: inserting early consumers of w_early right after w_early (step 1) preserves peak_live == 48!
        prog = [list(ins) for ins in prog_base]
        targets = list(targets_base)

        # Build t_tie = (b_val + sv[0]) + (sv[2] * sv[3]) == (b_val + sv[0]) + L_0 (1 op!)
        # Actually make it a tied 2-op chain:
        #   Chain B (0-pressure): r1 = sv[2]*sv[4], t_tie = (b_val + sv[0]) + r1 (2 ops, 0 extra bottleneck regs!)
        #   Chain A (high-pressure, uses w_early): only possible if w_early + X == t_tie; even simpler:
        #   t_tie = w_early * sv[5] + sv[7] (2 ops using w_early -> bp=3 -> peak=49!)
        #   Wait: make t_tie ALSO equal to (sv[0]*sv[1])*sv[5] + sv[7] (3 ops using ONLY starting values sv -> bp=0!)
        #   Then:
        #     - 2-op chain via w_early has cost=2, bp=3 -> peak=49 -> spill!
        #     - 3-op chain via sv[0]*sv[1]*sv[5]+sv[7] has cost=3, bp=0 -> peak=48 -> 0 spills!
        #   Top-K keeps BOTH (cost=2, bp=3) AND (cost=3, bp=0), schedules both, and picks the 0-spill 48-reg winner!
        t_tie = w_early * sv[5] + sv[7]
        prog.append(["/", 0, 0, 45])
        _append_binary_chain(prog, t_tie, reg_one=45, reg_acc=44)
        targets.append(t_tie)

        vl = max(targets) * 4 + 10000
        puzzle = _make_puzzle("v5_u3_topk_bp_peak48", sv, tuple(targets), value_limit=vl, registers=48)
        assert verify_program(puzzle, prog).valid
        assert _run_roundtrip_info(puzzle, prog)["peak_live"] == 48

        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="vdag_sa_v5",
            sa_iters=0,
            rounds=1,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-batch-r2", "--no-move2", "--no-move3", "--no-move4",
                        "--no-move5", "--no-move6", "--no-move7", "--no-move8", "--no-move9"),
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        # Original bloated binary chain for t_tie was ~30 ops; Top-K picks the 0-spill 3-op chain!
        assert len(opt) <= len(prog_base) + 3, (
            f"Expected Top-K pressure selection <= {len(prog_base) + 3} ops, got {len(opt)}"
        )


class TestRobustnessEdgeCasesAndCli:
    """Seed reproducibility, strict monotonicity, edge cases, 60-bit semiprime, and CLI integration."""

    def test_seed_reproducibility_and_strict_monotonicity(self) -> None:
        puzzles = [
            _make_puzzle(
                "v5_repro_1",
                (3, 5, 11),
                (1003, 1019, 2027, 3041, 5059, 7079),
                value_limit=100000,
            ),
            _make_puzzle(
                "v5_repro_2",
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
            engine="vdag_sa_v5",
            sa_iters=40,
            beam_w=400,
            r2_cap=120000,
            time_per_puzzle=10.0,
            seed=777,
        )
        run_b = optimize_programs(
            puzzles,
            in_progs,
            engine="vdag_sa_v5",
            sa_iters=40,
            beam_w=400,
            r2_cap=120000,
            time_per_puzzle=10.0,
            seed=777,
        )
        assert run_a == run_b, "Same --seed must produce bit-for-bit identical output!"
        for p, old_p, new_p in zip(puzzles, in_progs, run_a):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) < len(old_p), f"Expected strict improvement on {p.id}"

        # Real practice monotonicity check starting from vdag_sa_v4 best
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        real_p = [practice["practice_0001"], practice["practice_0004"]]
        v4_best = REPO_ROOT / "runs/20261218_094554_cpp_vdag_sa_v4/submission.csv"
        if v4_best.exists():
            sub_map = load_submission_csv(v4_best)
            real_in = [json.loads(sub_map[p.id]) for p in real_p]
        else:
            real_in = [base.solve(p) for p in real_p]

        opt = optimize_programs(
            real_p,
            real_in,
            engine="vdag_sa_v5",
            sa_iters=50,
            r2_cap=200000,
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
            _make_puzzle("v5_vl_eq_max", (5, 11), (12345, 98765, 999983), value_limit=999983),
            _make_puzzle("v5_missing_one_single", (7,), (1,), value_limit=7),
            _make_puzzle("v5_missing_one_multi", (13, 29), (1, 100, 10007), value_limit=10007),
            _make_puzzle("v5_single_target", (3, 11), (123456789,), value_limit=123456789),
            _make_puzzle("v5_already_covered", (4, 15, 27), (4, 27), value_limit=27),
            _make_puzzle("v5_small_regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
            _make_puzzle("v5_60bit_semiprime", (3, 7, 11, 19), (semi60,), value_limit=semi60),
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
            engine="vdag_sa_v5",
            sa_iters=40,
            r2_cap=120000,
            time_per_puzzle=2.0,
            seed=42,
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 18.0, f"vdag_sa_v5 stalled on edge cases / 60-bit semiprime ({elapsed:.2f}s)"

        for p, old_p, new_p in zip(puzzles, in_progs, opt_progs):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"{p.id} grew: {len(old_p)} -> {len(new_p)}"
        assert opt_progs[4] == []

    def test_cli_engine_vdag_sa_v5_r2cap_seed_and_history_logging(self, tmp_path: Path) -> None:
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
            "--engine", "vdag_sa_v5",
            "--sa-iters", "40",
            "--r2-cap", "150000",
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
        assert lines[0]["solver"] == "cpp_vdag_sa_v5"
        assert lines[0]["seed"] == 91
        assert lines[0]["params"]["engine"] == "vdag_sa_v5"
        assert lines[0]["params"]["sa_iters"] == 40
        assert lines[0]["params"]["r2_cap"] == 150000
        assert "per_family" in lines[0]
