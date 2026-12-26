"""Unit and integration tests for Internal Core Fanout Severing & Cascade Collapse
Post-Optimizer (cpp_core_rewire / --engine core_rewire)."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from src.optimize_sub import (
    CORE_REWIRE_BINARY_PATH,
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


class TestMove1DirectAnnihilation:
    """Move 1: Exact Multi-Child Core Annihilation (od = 2 & 3, 1-op and 2-op)."""

    def test_direct_annihilate_od2_1op_high_deps(self) -> None:
        """Non-target internal core node u (od=2, deps=4) whose both children have
        exact 1-op replacements in V_safe(c) is annihilated immediately (-1 op)."""
        sv = (7, 13, 19, 29, 37, 41, 69, 83)
        # r8 = u = 7*13 = 91 (non-target core, od=2, deps=4)
        # r9 = c1 = u + 19 = 110 (= 41 + 69 in 1 op)
        # r10 = c2 = u + 29 = 120 (= 37 + 83 in 1 op)
        # Targets: c1*7=770, c1*13=1430, c2*7=840, c2*13=1560
        prog = [
            ["*", 0, 1, 8],   # u = 91
            ["+", 8, 2, 9],   # c1 = 110
            ["+", 8, 3, 10],  # c2 = 120
            ["*", 9, 0, 11],  # T1 = 770
            ["*", 9, 1, 12],  # T2 = 1430
            ["*", 10, 0, 13], # T3 = 840
            ["*", 10, 1, 14], # T4 = 1560
        ]
        puzzle = _make_puzzle("cr_m1_od2_1op", sv, (770, 1430, 840, 1560), 10000)
        assert verify_program(puzzle, prog).valid

        stats: dict[str, Any] = {}
        out = optimize_programs(
            [puzzle],
            [prog],
            engine="core_rewire",
            time_per_puzzle=2.0,
            sa_iters=10,
            seed=42,
            extra_args=["--no-cascade", "--no-decongest", "--no-ils"],
            stats_out=stats,
        )[0]
        res = verify_program(puzzle, out)
        assert res.valid, res.error
        assert res.instruction_count < len(prog), f"Expected drop from {len(prog)}, got {res.instruction_count}"
        assert res.instruction_count <= 6
        assert stats["core_rewire_wins"]["direct_annihilate"] >= 1

    def test_direct_annihilate_od3_1op_high_deps(self) -> None:
        """Non-target internal core node u (od=3, deps=6) annihilated by 3 simultaneous 1-op rewires."""
        sv = (11, 13, 17, 19, 37, 71, 89, 91)
        # u = 11*13 = 143 (od=3, deps=6)
        # c1 = u + 17 = 160 (= 71 + 89)
        # c2 = u + 19 = 162 (= 71 + 91)
        # c3 = u + 37 = 180 (= 89 + 91)
        prog = [
            ["*", 0, 1, 8],   # u = 143
            ["+", 8, 2, 9],   # c1 = 160
            ["+", 8, 3, 10],  # c2 = 162
            ["+", 8, 4, 11],  # c3 = 180
            ["*", 9, 0, 12],  # 1760
            ["*", 9, 1, 13],  # 2080
            ["*", 10, 0, 14], # 1782
            ["*", 10, 1, 15], # 2106
            ["*", 11, 0, 16], # 1980
            ["*", 11, 1, 17], # 2340
        ]
        targets = (1760, 2080, 1782, 2106, 1980, 2340)
        puzzle = _make_puzzle("cr_m1_od3_1op", sv, targets, 20000)
        assert verify_program(puzzle, prog).valid

        stats: dict[str, Any] = {}
        out = optimize_programs(
            [puzzle],
            [prog],
            engine="core_rewire",
            time_per_puzzle=2.0,
            sa_iters=10,
            seed=42,
            extra_args=["--no-cascade", "--no-decongest", "--no-ils"],
            stats_out=stats,
        )[0]
        res = verify_program(puzzle, out)
        assert res.valid, res.error
        assert res.instruction_count < len(prog)
        assert res.instruction_count <= 9
        assert stats["core_rewire_wins"]["direct_annihilate"] >= 1

    def test_direct_annihilate_od2_2op_with_dom_gain_ge_2(self) -> None:
        """Non-target core node u (od=2, dom_gain=3, deps=4) where c1 requires a 2-op
        replacement ((53+67)*19 = 2280) and c2 has a 1-op replacement (67-11 = 56),
        yielding net -2 op drop (dom_gain=3 > extra=1)."""
        sv = (7, 11, 19, 29, 40, 53, 67, 79)
        # D(u): u0 = 7*11 = 77, u1 = 77*29 = 2233, u = 2233+7 = 2240 (dom_gain=3)
        # c1 = u + 40 = 2280 (requires 2 ops: (53+67)*19)
        # c2 = u / 40 = 56 (= 67 - 11 in 1 op)
        # Targets: c1*7=15960, c1*11=25080, c2*79=4424, c2*53=2968
        prog = [
            ["*", 0, 1, 8],   # u0 = 77
            ["*", 8, 3, 9],   # u1 = 2233
            ["+", 9, 0, 10],  # u = 2240
            ["+", 10, 4, 11], # c1 = 2280
            ["/", 10, 4, 12], # c2 = 56
            ["*", 11, 0, 13], # T1 = 15960
            ["*", 11, 1, 14], # T2 = 25080
            ["*", 12, 7, 15], # T3 = 4424
            ["*", 12, 5, 16], # T4 = 2968
        ]
        targets = (15960, 25080, 4424, 2968)
        puzzle = _make_puzzle("cr_m1_od2_2op", sv, targets, 100000)
        assert verify_program(puzzle, prog).valid

        stats: dict[str, Any] = {}
        out = optimize_programs(
            [puzzle],
            [prog],
            engine="core_rewire",
            time_per_puzzle=2.0,
            sa_iters=10,
            seed=42,
            extra_args=["--no-cascade", "--no-decongest", "--no-ils"],
            stats_out=stats,
        )[0]
        res = verify_program(puzzle, out)
        assert res.valid, res.error
        assert res.instruction_count <= len(prog) - 2, f"Expected <= {len(prog)-2}, got {res.instruction_count}"
        assert stats["core_rewire_wins"]["direct_annihilate"] >= 1


class TestMove2CascadeCollapse:
    """Move 2: od = 2 -> od = 1 Cascade Detach & Enlarged-Cone Collapse."""

    def test_od2_to_od1_cascade_merges_dom_cone_and_collapses(self) -> None:
        """Internal core node u (od=2, dom_gain=3, deps=4) feeds c1 and c2:
          - c1 has an exact 1-op detachment (extra=0) using a live anchor node `alt`,
          - c2 feeds a 1-exit chain `c2 -> e1 -> e_top` where e_top can be computed in 3 ops
            from V_non_desc_new(e_top) (so WITHOUT detaching c1, dom_gain(e_top)=3 gives 0 saving,
            and c2 itself has no cheap replacement for Move 1),
          - Detaching c1 merges D(u) (3 ops) into e_top (dom_gain_new=6), so DeepCong/R1
            collapses the enlarged cone from 6 -> 3 ops (-3 net ops, cascade_collapse >= 1)!
        """
        sv = (5, 7, 11, 13, 17, 19, 23, 29)
        # Separate live anchor `alt` used by its own target T_alt:
        # q0 = 11*13 = 143, q1 = q0*29 = 4147, alt = q1 + 19 = 4166, T_alt = alt * 23 = 95818
        # Private D(u) (3 ops):
        # u0 = 17*19 = 323, u1 = u0*13 = 4199, u = u1 - 11 = 4188 (dom_gain=3)
        # Notice u - alt = 4188 - 4166 = 22 -> c1 = u - 5 = 4183 = alt + 17 (1-op detach!)
        # c2 = u * 29 = 121452
        # e1 = c2 + 17 = 121469
        # e_top = e1 - 19 = 121450
        # Wait: make e_top = (alt + 17) * 29 + 19? Even cleaner:
        # Let u = 4188, alt = 4166 => c1 = u - 5 = 4183 = alt + 17 (1 op!)
        # Make e_top = (alt + 23) * 29 + 13 = 4189 * 29 + 13 = 121494 (3 ops from V_safe!)
        # Delta from c2 = u*29 = 121452 to 121494 is +42 = +23 + 19 (2 ops: e1 = c2 + 23, e_top = e1 + 19)!
        # Check: without detaching c1, {c2, e1, e_top} has dom_gain=3 and replacement costs 3 -> 0 save!
        # With c1 detached (extra=0), D(u)={u0,u1,u} merges -> dom_gain_new(e_top)=6 -> 3 ops saves -3!
        prog = [
            ["*", 2, 3, 8],    # q0 = 143
            ["*", 8, 7, 9],    # q1 = 4147
            ["+", 9, 5, 10],   # alt = 4166
            ["*", 10, 6, 11],  # T_alt = 95818
            ["*", 4, 5, 12],   # u0 = 323
            ["*", 12, 3, 13],  # u1 = 4199
            ["-", 13, 2, 14],  # u = 4188 (non-target core, od=2, dom_gain=3)
            ["-", 14, 0, 15],  # c1 = 4183 (= alt + 17 in 1 op!)
            ["*", 15, 1, 16],  # T_c1a = 29281
            ["*", 15, 2, 17],  # T_c1b = 46013
            ["*", 14, 7, 18],  # c2 = 121452
            ["+", 18, 6, 19],  # e1 = 121475
            ["+", 19, 5, 20],  # e_top = 121494 (= (alt + 23) * 29 + 13 in 3 ops!)
            ["*", 20, 0, 21],  # T_ea = 607470
            ["*", 20, 1, 22],  # T_eb = 850458
        ]
        targets = (95818, 29281, 46013, 607470, 850458)
        puzzle = _make_puzzle("cr_m2_cascade", sv, targets, 2000000)
        assert verify_program(puzzle, prog).valid

        stats: dict[str, Any] = {}
        out = optimize_programs(
            [puzzle],
            [prog],
            engine="core_rewire",
            time_per_puzzle=3.0,
            sa_iters=10,
            seed=42,
            extra_args=["--no-direct", "--no-decongest", "--no-ils"],
            stats_out=stats,
        )[0]
        res = verify_program(puzzle, out)
        assert res.valid, res.error
        assert res.instruction_count < len(prog), f"Expected cascade drop from {len(prog)}, got {res.instruction_count}"
        assert stats["core_rewire_wins"]["cascade_collapse"] >= 1


class TestMove3DecongestAndAcyclicityGuard:
    """Move 3: Bottleneck Live-Range De-Congestion on saturated 48-reg DAG +
    Adversarial Mutual-Cycle Acyclicity Guard."""

    def test_decongest_unlock_on_saturated_48reg_dag(self, tmp_path: Path) -> None:
        """Construct a saturated 48-reg barrier DAG (peak_live == 48) where:
          - Inputs s0=101, s1=103, s2=107, s3=109 stay live past the barrier (4 regs).
          - Pre-peak core node u = s0 + s1 = 204 straddles the entire 43-node barrier
            ONLY because of 1 post-peak consumer c_late = u + s2 = 311 (total 48 live!).
          - A second pre-peak node w = s2 * s3 = 11663 dies BEFORE the barrier (used by x_0).
          - Post-peak: local node v_loc = s1 + s2 = 210 is computed, so c_late = v_loc + s0
            is a 0-op local re-wire that kills u BEFORE peak_lo (peak_live: 48 -> 47)!
          - Post-peak target T_bad = z_end + w is built via a bloated binary chain without w;
            before de-congesting u, collapsing T_bad -> z_end + w hits peak_live == 49 and
            fails under --no-remat; AFTER Move 3 de-congests u, it compiles cleanly at <= 48
            regs with strict op drop and decongest_unlock >= 1 (and exports decongested basin)!
        """
        s0, s1, s2, s3 = 101, 103, 107, 109
        prog: list[list[object]] = []
        vals: dict[int, int] = {0: s0, 1: s1, 2: s2, 3: s3}

        # Step 0: u = s0 + s1 = 204 in reg 4 (straddles barrier due to c_late!)
        prog.append(["+", 0, 1, 4])
        vals[4] = s0 + s1
        # Step 1: w = s2 * s3 = 11663 in reg 5 (dies before barrier at step 2!)
        prog.append(["*", 2, 3, 5])
        vals[5] = s2 * s3
        w_val = vals[5]
        # Step 2: x_0 = w + u in reg 5 (overwrites w immediately -> w dies before barrier!)
        prog.append(["+", 5, 4, 5])
        vals[5] = vals[5] + vals[4]

        # Steps 3..44: x_1..x_42 in regs 6..47
        # At x_42 (reg 47): live set = {s0..s3 (4), u (1), x_0..x_41 (42)} + dst(47) = 48 regs!
        for k in range(1, 43):
            prev_r = 5 + (k - 1)
            cur_r = 5 + k
            add_r = k % 4
            prog.append(["+", prev_r, add_r, cur_r])
            vals[cur_r] = vals[prev_r] + vals[add_r]

        # Reverse consumer chain: consume x_41..x_0 into reg 47
        for k in range(41, -1, -1):
            xr = 5 + k
            prog.append(["+", 47, xr, 47])
            vals[47] = vals[47] + vals[xr]

        # Multiply by s0..s3 so all 4 inputs stay live past barrier
        for r in range(4):
            prog.append(["*", 47, r, 47])
            vals[47] = vals[47] * vals[r]
        z_end = vals[47]

        # Post-peak local node v_loc = s1 + s2 = 210 (reg 5) and target T_v = z_end + v_loc (reg 6)
        prog.append(["+", 1, 2, 5])
        vals[5] = s1 + s2
        prog.append(["+", 47, 5, 6])
        t_v = z_end + vals[5]

        # Post-peak consumer of u: c_late = u + s2 = 311 (reg 7) -> local 1-op = v_loc + s0!
        prog.append(["+", 4, 2, 7])
        c_late = vals[4] + s2
        prog.append(["*", 7, 3, 8])  # T_late = c_late * s3
        t_late = c_late * s3

        # Bloated binary chain computing w_val in reg 10 WITHOUT referencing w, then T_bad = z_end + w_val
        prog.append(["/", 0, 0, 9])  # r9 = 1
        _append_binary_chain(prog, w_val, reg_one=9, reg_acc=10)
        prog.append(["+", 47, 10, 11])
        t_bad = z_end + w_val

        puzzle = _make_puzzle(
            "cr_m3_decongest_48",
            (s0, s1, s2, s3),
            (z_end, t_v, t_late, t_bad),
            value_limit=t_bad + 100000,
        )
        in_res = verify_program(puzzle, prog)
        assert in_res.valid, in_res.error
        assert _measure_peak_live(puzzle, prog) == 48

        basins_file = tmp_path / "decong_basins.jsonl"
        stats: dict[str, Any] = {}
        out = optimize_programs(
            [puzzle],
            [prog],
            engine="core_rewire",
            time_per_puzzle=4.0,
            sa_iters=10,
            seed=42,
            export_basins=basins_file,
            extra_args=["--no-remat", "--no-direct", "--no-cascade", "--no-ils"],
            stats_out=stats,
        )[0]
        res = verify_program(puzzle, out)
        assert res.valid, res.error
        assert res.instruction_count < len(prog), f"Expected decongest unlock drop from {len(prog)}, got {res.instruction_count}"
        assert stats["core_rewire_wins"]["decongest_unlock"] >= 1
        assert basins_file.exists()

    def test_adversarial_mutual_cycle_simultaneous_detach_rejected(self) -> None:
        """Adversarial acyclicity test: internal core node u (od=2, children={c1, c2}) where:
          - c1's ONLY 1-op replacement in V_safe(c1) is c2 - 6,
          - c2's ONLY 1-op replacement in V_safe(c2) is c1 + 6.
        Individually both are valid in V_safe(c_i), yet simultaneously they form a cycle c1 <-> c2!
        Prove core_rewire_opt rejects the mutual cycle cleanly and returns a 100% valid program."""
        sv = (6, 7, 11, 13, 19)
        # r5 = u = 7 * 11 = 77 (non-target core, od=2, deps=4)
        # r6 = c1 = u + 13 = 90 (only 1-op in V_safe(c1): c2 - 6)
        # r7 = c2 = u + 19 = 96 (only 1-op in V_safe(c2): c1 + 6)
        prog = [
            ["*", 1, 2, 5],   # u = 77
            ["+", 5, 3, 6],   # c1 = 90
            ["+", 5, 4, 7],   # c2 = 96
            ["*", 6, 2, 8],   # T1 = 990
            ["*", 6, 3, 9],   # T2 = 1170
            ["*", 7, 2, 10],  # T3 = 1056
            ["*", 7, 3, 11],  # T4 = 1248
        ]
        puzzle = _make_puzzle("cr_mutual_cycle", sv, (990, 1170, 1056, 1248), 50000)
        assert verify_program(puzzle, prog).valid

        out = optimize_programs(
            [puzzle],
            [prog],
            engine="core_rewire",
            time_per_puzzle=2.0,
            sa_iters=20,
            seed=42,
        )[0]
        res = verify_program(puzzle, out)
        assert res.valid, f"Cycle slipped through! Verifier error: {res.error}"
        assert res.instruction_count <= len(prog)


class TestCliBasinsReproAndCompilerHygiene:
    """CLI --engine core_rewire, --export-basins CP-SAT compatibility, seed reproducibility,
    strict monotonicity, and 0 compiler warnings."""

    def test_cli_export_basins_cpsat_repro_and_monotonicity(self, tmp_path: Path) -> None:
        """Run CLI --engine core_rewire on a mix of practice puzzles + synthetic puzzle,
        verify history.jsonl telemetry, CP-SAT --extra-basins + auto-discovery compatibility,
        seed reproducibility, and strict monotonicity."""
        practice_puzzles = load_puzzles(DATA_DIR / "practice_puzzles.csv")[:3]
        baseline = BaselineSolver()
        in_rows = [(p.id, baseline.solve(p)) for p in practice_puzzles]

        # Also add a synthetic Move 1 puzzle into a mini CSV to guarantee telemetry + basin export
        syn_sv = (7, 13, 19, 29, 37, 41, 69, 83)
        syn_p = _make_puzzle("practice_syn1", syn_sv, (770, 1430, 840, 1560), 10000)
        syn_prog = [
            ["*", 0, 1, 8],
            ["+", 8, 2, 9],
            ["+", 8, 3, 10],
            ["*", 9, 0, 11],
            ["*", 9, 1, 12],
            ["*", 10, 0, 13],
            ["*", 10, 1, 14],
        ]
        all_p = list(practice_puzzles) + [syn_p]
        all_rows = in_rows + [(syn_p.id, syn_prog)]

        puz_csv = tmp_path / "mini_puzzles.csv"
        with puz_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
            for p in all_p:
                w.writerow([
                    p.id,
                    json.dumps(list(p.starting_values)),
                    json.dumps(list(p.targets)),
                    p.value_limit,
                    p.registers,
                ])

        in_csv = tmp_path / "input_sub.csv"
        _write_sub_csv(in_csv, all_rows)

        runs_dir = tmp_path / "runs"
        out_csv1 = tmp_path / "out1.csv"
        basins1 = tmp_path / "runs" / "20261226_000001_cpp_core_rewire" / "basins_archive.jsonl"

        rc1 = optimize_sub_main([
            "--input", str(in_csv),
            "--puzzles", str(puz_csv),
            "--engine", "core_rewire",
            "--time-per-puzzle", "1.5",
            "--sa-iters", "20",
            "--seed", "42",
            "--runs-dir", str(runs_dir),
            "--out", str(out_csv1),
            "--export-basins", str(basins1),
        ])
        assert rc1 == 0
        rep1 = verify_submission_csv(puz_csv, out_csv1)
        assert rep1.valid, rep1.errors

        # Strict monotonicity check vs input
        in_rep = verify_submission_csv(puz_csv, in_csv)
        assert in_rep.valid
        for p in all_p:
            assert rep1.per_puzzle_counts[p.id] <= in_rep.per_puzzle_counts[p.id]
        assert rep1.per_puzzle_counts[syn_p.id] <= 6

        # History JSONL schema & telemetry verification
        hist_lines = (runs_dir / "history.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(hist_lines) == 1
        h = json.loads(hist_lines[0])
        assert h["solver"] == "cpp_core_rewire"
        assert set(h["core_rewire_wins"].keys()) == {
            "direct_annihilate",
            "cascade_collapse",
            "decongest_unlock",
            "ils_multihop",
            "peak_fold",
            "rot_ils",
        }
        assert h["core_rewire_wins"]["direct_annihilate"] >= 1
        assert "remat_wins" in h
        assert "anchor_wins" in h
        assert "archived_basins" in h
        assert h["basins_archive"] == str(basins1)

        # Basin archive schema, <= 6/puzzle cap, 100% valid programs, auto-discovery & CP-SAT load!
        assert basins1.exists()
        puz_map = {p.id: p for p in all_p}
        loaded = load_basins_archive_jsonl(basins1, puz_map)
        for pid, blist in loaded.items():
            assert pid in puz_map
            assert len(blist) <= 6
            for prog in blist:
                assert verify_program(puz_map[pid], prog).valid

        discovered = discover_auto_basins(all_p, runs_dir=runs_dir, max_archives=4)
        assert any(d.resolve() == basins1.resolve() for d in discovered)

        # Run recombine_cpsat with --extra-basins cleanly!
        cpsat_out = tmp_path / "cpsat_out.csv"
        rc_cp = recombine_main([
            "--puzzles", str(puz_csv),
            "--inputs", str(in_csv), str(out_csv1),
            "--extra-basins", str(basins1),
            "--time-per-puzzle", "1.0",
            "--seed", "42",
            "--runs-dir", str(tmp_path / "cpsat_runs"),
            "--out", str(cpsat_out),
        ])
        assert rc_cp == 0
        assert verify_submission_csv(puz_csv, cpsat_out).valid

        # Deterministic seed reproducibility check on iteration-bound puzzles (no wall-clock cutoff)
        repro_puzzles = [
            syn_p,
            _make_puzzle("practice_syn2", (11, 13, 17, 19, 37, 71, 89, 91), (1760, 2080, 1782, 2106, 1980, 2340), 20000),
        ]
        repro_progs = [
            syn_prog,
            [
                ["*", 0, 1, 8],
                ["+", 8, 2, 9],
                ["+", 8, 3, 10],
                ["+", 8, 4, 11],
                ["*", 9, 0, 12],
                ["*", 9, 1, 13],
                ["*", 10, 0, 14],
                ["*", 10, 1, 15],
                ["*", 11, 0, 16],
                ["*", 11, 1, 17],
            ],
        ]
        r_a = optimize_programs(
            repro_puzzles, repro_progs, engine="core_rewire", time_per_puzzle=8.0, sa_iters=15, seed=123
        )
        r_b = optimize_programs(
            repro_puzzles, repro_progs, engine="core_rewire", time_per_puzzle=8.0, sa_iters=15, seed=123
        )
        assert r_a == r_b

    def test_zero_compiler_warnings(self) -> None:
        """Verify src/cpp/core_rewire_opt.cpp compiles with 0 warnings under -Wall -Wextra."""
        assert CORE_REWIRE_BINARY_PATH.exists(), f"Missing binary: {CORE_REWIRE_BINARY_PATH}"
        env = os.environ.copy()
        if sys.platform == "win32":
            ucrt = r"C:\msys64\ucrt64\bin"
            if os.path.isdir(ucrt) and ucrt.lower() not in env.get("PATH", "").lower():
                env["PATH"] = f"{ucrt};{env.get('PATH', '')}"
        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-fopenmp",
            "-Wall",
            "-Wextra",
            "-fsyntax-only",
            str(REPO_ROOT / "src" / "cpp" / "core_rewire_opt.cpp"),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120, check=False)
        assert proc.returncode == 0, f"Compile check failed:\n{proc.stderr}"
        assert proc.stderr.strip() == "", f"Expected 0 compiler warnings, got:\n{proc.stderr}"


class TestCoreRewireV2Upgrades:
    """v2 Proofs: Move 3B Associative Peak-Folding, Move 1B k >= 4 Chain Shortcuts,
    Move 4B 2-Chain Rotation CSE + Rotation ILS, and Sign/Bounds Safety."""

    def test_move3b_associative_peak_folding_unlocks_saturated_48reg_dag(
        self, tmp_path: Path
    ) -> None:
        """Saturated 48-reg barrier DAG where:
          - s0..s3 stay live past the barrier (4 regs),
          - e1 = s0 + s1 and e2 = s2 + s3 are computed BEFORE peak_lo and used ONLY post-peak
            inside u = e1 + z_end (od=1, !target) and w = u + e2 (target), holding 2 regs across peak,
          - w_dead = s0 * s3 dies BEFORE peak_lo,
          - 42 barrier nodes x_0..x_41 push peak_live to EXACTLY 48 (4 + 2 + 41 + 1 = 48),
          - Post-peak target T_bad = z_end + w_dead is computed via a bloated binary chain.
        With --no-peak-fold (and --no-remat --no-decongest --no-direct --no-cascade --no-ils),
        peak_live stays locked at 48 and T_bad cannot collapse (0 ops saved).
        With Move 3B enabled, folding (e1 + z_end) + e2 -> (e1 + e2) + z_end BEFORE peak_lo
        drops peak_live from 48 -> 47 and unlocks collapsing T_bad (peak_fold >= 1, verifier pass)."""
        s0, s1, s2, s3 = 101, 103, 107, 109
        prog: list[list[object]] = []
        vals: dict[int, int] = {0: s0, 1: s1, 2: s2, 3: s3}

        # Steps 0..1: 2-op pre-barrier e1 = (s0 * s1) + s0 in reg 4 (straddles barrier until u)
        prog.append(["*", 0, 1, 4])
        vals[4] = s0 * s1
        prog.append(["+", 4, 0, 4])
        vals[4] = vals[4] + s0
        # Steps 2..3: 2-op pre-barrier e2 = (s2 * s3) + s2 in reg 5 (straddles barrier until w)
        prog.append(["*", 2, 3, 5])
        vals[5] = s2 * s3
        prog.append(["+", 5, 2, 5])
        vals[5] = vals[5] + s2
        # Step 4: 1-op pre-barrier value w_dead = s0 * s3 (dies BEFORE barrier at x_0!)
        prog.append(["*", 0, 3, 6])
        vals[6] = s0 * s3
        w_dead_val = vals[6]
        # Step 5: x_0 = w_dead + e1 in reg 6 (pins e1 BEFORE barrier and kills w_dead!)
        prog.append(["+", 6, 4, 6])
        vals[6] = vals[6] + vals[4]
        # Step 6: x_1 = x_0 + e2 in reg 7 (pins e2 BEFORE barrier!)
        prog.append(["+", 6, 5, 7])
        vals[7] = vals[6] + vals[5]

        # Steps 7..46: x_2..x_41 in regs 8..47
        # At x_41 (reg 47): live set = {s0..s3 (4), e1 (1), e2 (1), x_0..x_40 (41)} + dst(47) = 48 regs!
        for k in range(2, 42):
            prev_r = 6 + (k - 1)
            cur_r = 6 + k
            add_r = k % 4
            prog.append(["+", prev_r, add_r, cur_r])
            vals[cur_r] = vals[prev_r] + vals[add_r]

        # Reverse consumer chain: consume x_40..x_0 into reg 47
        for k in range(40, -1, -1):
            xr = 6 + k
            prog.append(["+", 47, xr, 47])
            vals[47] = vals[47] + vals[xr]

        # Multiply by s0..s3 so all 4 inputs stay live past barrier
        for r in range(4):
            prog.append(["*", 47, r, 47])
            vals[47] = vals[47] * vals[r]
        z_end = vals[47]

        # Post-barrier 2-op chain: u = e1 + z_end (reg 7, non-target, od=1), w = u + e2 (reg 8, target)
        prog.append(["+", 4, 47, 7])
        u_val = vals[4] + z_end
        prog.append(["+", 7, 5, 8])
        t_fold = u_val + vals[5]

        # Post-barrier 1-op remat clone of w_dead = s0 * s3 (forced because peak_live == 48!),
        # then T_bad = z_end + w_dead_val
        prog.append(["*", 0, 3, 9])
        prog.append(["+", 47, 9, 10])
        t_bad = z_end + w_dead_val

        puzzle = _make_puzzle(
            "cr_m3b_peak_fold_48",
            (s0, s1, s2, s3),
            (z_end, t_fold, t_bad),
            value_limit=max(t_fold, t_bad) + 100000,
        )
        in_res = verify_program(puzzle, prog)
        assert in_res.valid, in_res.error
        assert _measure_peak_live(puzzle, prog) == 48

        # Ablation: with --no-peak-fold (and Move 1/2/3/4 + remat off), cannot unlock!
        stats_off: dict[str, Any] = {}
        out_off = optimize_programs(
            [puzzle],
            [prog],
            engine="core_rewire",
            time_per_puzzle=3.0,
            sa_iters=10,
            seed=42,
            no_peak_fold=True,
            extra_args=["--no-remat", "--no-direct", "--no-cascade", "--no-decongest", "--no-ils"],
            stats_out=stats_off,
        )[0]
        res_off = verify_program(puzzle, out_off)
        assert res_off.valid, res_off.error
        assert res_off.instruction_count == len(prog)
        assert stats_off["core_rewire_wins"]["peak_fold"] == 0

        # Active Move 3B: folds (e1 + e2) BEFORE peak_lo (peak 48 -> 47) and unlocks T_bad collapse!
        basins_file = tmp_path / "peak_fold_basins.jsonl"
        stats_on: dict[str, Any] = {}
        out_on = optimize_programs(
            [puzzle],
            [prog],
            engine="core_rewire",
            time_per_puzzle=4.0,
            sa_iters=10,
            seed=42,
            export_basins=basins_file,
            extra_args=["--no-remat", "--no-direct", "--no-cascade", "--no-decongest", "--no-ils"],
            stats_out=stats_on,
        )[0]
        res_on = verify_program(puzzle, out_on)
        assert res_on.valid, res_on.error
        assert res_on.instruction_count < len(prog), (
            f"Expected Peak-Folding unlock drop from {len(prog)}, got {res_on.instruction_count}"
        )
        assert stats_on["core_rewire_wins"]["peak_fold"] >= 1
        assert basins_file.exists()

    def test_move1b_flattened_k4_chain_shortcut_addsub_and_mul(self) -> None:
        """Flattened k >= 4 multi-term +/- and * chains where a non-adjacent pair exists in
        V_non_desc(w) yield strict -1 op reduction and pass src/verifier.py."""
        # Case A: 4-term +/- chain: ((101 + 107) - 43) + 131 = 296, with non-adjacent y = 101 + 131 = 232!
        sv_add = (101, 107, 43, 131, 211)
        prog_add = [
            ["+", 0, 3, 5],   # y = 232
            ["*", 5, 4, 6],   # T_y = 48952
            ["+", 0, 1, 7],   # u1 = 208 (od=1, !target)
            ["-", 7, 2, 8],   # u2 = 165 (od=1, !target)
            ["+", 8, 3, 9],   # w = 296 (T_w)
        ]
        puz_add = _make_puzzle("cr_m1b_k4_addsub", sv_add, (48952, 296), 100000)
        assert verify_program(puz_add, prog_add).valid

        stats_add: dict[str, Any] = {}
        out_add = optimize_programs(
            [puz_add],
            [prog_add],
            engine="core_rewire",
            time_per_puzzle=2.0,
            sa_iters=5,
            seed=42,
            no_peak_fold=True,
            extra_args=["--no-cascade", "--no-decongest", "--no-ils"],
            stats_out=stats_add,
        )[0]
        res_add = verify_program(puz_add, out_add)
        assert res_add.valid, res_add.error
        assert res_add.instruction_count <= len(prog_add) - 1, (
            f"Expected k=4 +/- shortcut from {len(prog_add)}, got {res_add.instruction_count}"
        )
        assert stats_add["core_rewire_wins"]["direct_annihilate"] >= 1

        # Case B: 4-term * chain: ((11 * 13) * 17) * 19 = 46189, with non-adjacent y = 11 * 19 = 209!
        sv_mul = (11, 13, 17, 19, 23)
        prog_mul = [
            ["*", 0, 3, 5],   # y = 209
            ["*", 5, 4, 6],   # T_y = 4807
            ["*", 0, 1, 7],   # u1 = 143 (od=1, !target)
            ["*", 7, 2, 8],   # u2 = 2431 (od=1, !target)
            ["*", 8, 3, 9],   # w = 46189 (T_w)
        ]
        puz_mul = _make_puzzle("cr_m1b_k4_mul", sv_mul, (4807, 46189), 100000)
        assert verify_program(puz_mul, prog_mul).valid

        stats_mul: dict[str, Any] = {}
        out_mul = optimize_programs(
            [puz_mul],
            [prog_mul],
            engine="core_rewire",
            time_per_puzzle=2.0,
            sa_iters=5,
            seed=42,
            no_peak_fold=True,
            extra_args=["--no-cascade", "--no-decongest", "--no-ils"],
            stats_out=stats_mul,
        )[0]
        res_mul = verify_program(puz_mul, out_mul)
        assert res_mul.valid, res_mul.error
        assert res_mul.instruction_count <= len(prog_mul) - 1, (
            f"Expected k=4 * shortcut from {len(prog_mul)}, got {res_mul.instruction_count}"
        )
        assert stats_mul["core_rewire_wins"]["direct_annihilate"] >= 1

    def test_move4b_two_chain_rot_cse_and_sign_bounds_safety(self) -> None:
        """Move 4B 2-Chain Rotation CSE finds brand-new shared z = 101 + 173 = 274 across two
        disjoint chains for an instant -1 op win (rot_ils >= 1; fails with --no-rot-ils),
        and adversarial tight-value_limit / mixed sign / non-exact-div chains remain 100% valid."""
        # Part A: 2-Chain Rotation CSE
        sv = (101, 109, 137, 151, 173)
        prog = [
            ["+", 0, 1, 5],  # u1 = 210
            ["+", 5, 4, 6],  # w1 = 383 (T1)
            ["+", 0, 2, 7],  # u2 = 238
            ["+", 7, 4, 8],  # w2 = 411 (T2)
        ]
        puz = _make_puzzle("cr_m4b_2chain_cse", sv, (383, 411), 10000)
        assert verify_program(puz, prog).valid

        stats_off: dict[str, Any] = {}
        out_off = optimize_programs(
            [puz],
            [prog],
            engine="core_rewire",
            time_per_puzzle=2.0,
            sa_iters=20,
            seed=42,
            no_peak_fold=True,
            no_rot_ils=True,
            extra_args=["--no-direct", "--no-cascade", "--no-decongest"],
            stats_out=stats_off,
        )[0]
        assert verify_program(puz, out_off).valid
        assert len(out_off) == len(prog)
        assert stats_off["core_rewire_wins"]["rot_ils"] == 0

        stats_on: dict[str, Any] = {}
        out_on = optimize_programs(
            [puz],
            [prog],
            engine="core_rewire",
            time_per_puzzle=2.0,
            sa_iters=20,
            seed=42,
            no_peak_fold=True,
            extra_args=["--no-direct", "--no-cascade", "--no-decongest"],
            stats_out=stats_on,
        )[0]
        res_on = verify_program(puz, out_on)
        assert res_on.valid, res_on.error
        assert res_on.instruction_count <= 3, f"Expected 2-chain CSE drop 4 -> 3, got {res_on.instruction_count}"
        assert stats_on["core_rewire_wins"]["rot_ils"] >= 1

        # Part B: Sign, Zero, Overflow & Non-Exact Division Safety under tight value_limit!
        # Chains where naive rotations would produce 0, negative, > value_limit, or non-exact /:
        #   - (60 - 15) - 15 = 30 (naive 15 - 15 = 0!)
        #   - 120 - (60 - 15) = 75 (sign-flipped!)
        #   - (14 * 15) / 6 = 35 (neither 14 % 6 == 0 nor 15 % 6 == 0! Only (14*15)=210 <= 240 works!)
        #   - (120 / 6) * 12 = 240 (120 * 12 = 1440 > vl=240, but (12 / 6) * 120 = 240 IS valid!)
        sv_safe = (6, 12, 14, 15, 60, 120)
        prog_safe = [
            ["-", 4, 3, 6],   # 60 - 15 = 45
            ["-", 6, 3, 7],   # 45 - 15 = 30 (T1)
            ["-", 4, 3, 8],   # 60 - 15 = 45
            ["-", 5, 8, 9],   # 120 - 45 = 75 (T2)
            ["*", 2, 3, 10],  # 14 * 15 = 210
            ["/", 10, 0, 11], # 210 / 6 = 35 (T3)
            ["/", 5, 0, 12],  # 120 / 6 = 20
            ["*", 12, 1, 13], # 20 * 12 = 240 (T4, right at value_limit!)
        ]
        puz_safe = _make_puzzle("cr_m4b_sign_bounds_safe", sv_safe, (30, 75, 35, 240), 240)
        assert verify_program(puz_safe, prog_safe).valid

        out_safe = optimize_programs(
            [puz_safe],
            [prog_safe],
            engine="core_rewire",
            time_per_puzzle=2.0,
            sa_iters=40,
            seed=42,
        )[0]
        res_safe = verify_program(puz_safe, out_safe)
        assert res_safe.valid, f"Sign/bounds violation slipped through: {res_safe.error}"
        assert res_safe.instruction_count <= len(prog_safe)
