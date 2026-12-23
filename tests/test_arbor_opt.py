"""Comprehensive tests for Target-to-Target Arborescence, Hidden-Ancestor p/q Peeling
& Edge-Residual Circuit Re-Synthesizer (`src/cpp/arbor_opt.cpp` -> `bin/arbor_opt.exe`):
1. Mode 1 Full Arborescence + Edge-Residual Steiner Skeleton Proof (55-bit `shared`, sv=[5,14,15,17], 16 targets sharing {218, 292, 25})
2. Hidden Common Ancestor (`RAT` p/q Peeling) Proof (4 targets around ungiven 36-bit H with q_k in {3,5,11,17})
3. Mode 2 Surgical Arborescence-Cluster Injection on `mixed` Puzzle Proof (6 linked + 6 tight independent)
4. 3-Target Linear (`TRI`) + 1-Op Rematerialization + Tier-1/Tier-2 `--export-basins` + Super CP-SAT v3 Auto-Discovery
5. Seed Reproducibility, Strict Monotonicity, Edge Cases (tight vl, missing 1, 0-op, tiny, 60-bit zero-edge non-stall),
   CLI `--engine arbor` logging, and 0 compiler warnings.
"""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from src.merger import write_submission_csv_atomic
from src.optimize_sub import main as opt_main, optimize_programs
from src.recombine_cpsat import discover_auto_basins, main as recombine_main
from src.solvers.baseline import BaselineSolver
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


def _build_55bit_shared_arbor_fixture() -> tuple[Puzzle, list[list[object]]]:
    """Synthetic 55-bit shared puzzle with sv=[5,14,15,17] and 16 targets linked via
    ADD/MUL arborescence sharing hidden residuals {218, 292, 25}, starting from a bloated
    radix-Horner baseline program."""
    sv = (5, 14, 15, 17)
    # Build a 38-bit root target T0 cleanly (~10 ops from sv) then cascade 15 ADD/MUL edges
    # using hidden residuals {25, 218, 292} and small multipliers {5, 14, 15, 17, 3} up to ~55 bits!
    t0 = (17**5) * (15**3) * 14 + 218            # 1419857 * 3375 * 14 + 218 = 67,088,243,468 (~36 bits)
    t1 = t0 + 25
    t2 = t1 + 292
    t3 = t2 + 218
    t4 = t3 * 5 + 25
    t5 = t4 + 292
    t6 = t5 * 14 - 218
    t7 = t6 + 25
    t8 = t7 + 292
    t9 = t8 * 15 + 218
    t10 = t9 + 25
    t11 = t10 + 292
    t12 = t11 * 17 - 25
    t13 = t12 + 218
    t14 = t13 + 292
    t15 = t14 * 15 + 218                         # ~55 bits!
    targets = (t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15)
    assert max(targets).bit_length() >= 54
    vl = max(targets) * 2 + 100000
    puzzle = Puzzle(
        id="arbor_mode1_55bit_shared",
        starting_values=sv,
        targets=targets,
        value_limit=vl,
        registers=NUM_REGISTERS,
        family="shared",
    )
    bloated = BaselineSolver().solve(puzzle)
    assert verify_program(puzzle, bloated).valid
    assert len(bloated) >= 220
    return puzzle, bloated


class TestArborMode1SteinerResidualSkeleton:
    """Test 1: Mode 1 Full Arborescence + Edge-Residual Steiner Skeleton recovers {218, 292, 25}
    and slashes a bloated 55-bit 16-target shared puzzle dramatically."""

    def test_mode1_recovers_shared_residuals_and_slashes_ops(self) -> None:
        puzzle, bloated = _build_55bit_shared_arbor_fixture()
        in_len = len(bloated)
        stats: dict[str, Any] = {}
        opt = optimize_programs(
            [puzzle],
            [bloated],
            engine="arbor",
            sa_iters=20,
            time_per_puzzle=6.0,
            seed=42,
            extra_args=("--no-mode2", "--no-polish"),
            stats_out=stats,
        )[0]
        vr = verify_program(puzzle, opt)
        assert vr.valid, vr.error
        # True arborescence circuit needs only ~35-55 ops vs >= 220 naive baseline!
        assert vr.instruction_count <= 75, (
            f"Expected Mode 1 arbor_fresh to slash {in_len} -> <= 75 ops, got {vr.instruction_count}"
        )
        assert stats.get("arbor_wins", {}).get("arbor_fresh", 0) >= 1


class TestHiddenAncestorRatPeeling:
    """Test 2: Hidden Common Ancestor (`RAT` p/q Peeling) on 4 targets T_k = q_k * H +- r_k
    (q_k in {3, 5, 11, 17}) around an ungiven 36-bit hidden ancestor H."""

    def test_rat_peeling_recovers_hidden_ancestor_h(self) -> None:
        sv = (3, 5, 11, 17)
        # Ungiven 36-bit hidden ancestor H (not a target, not trivial 1-op):
        h_hidden = (17**6) * 2843 + 1291  # 24137569 * 2843 + 1291 = 68,623,110,000 (~36 bits!)
        assert h_hidden.bit_length() == 36
        targets = (
            3 * h_hidden + 47,
            5 * h_hidden - 83,
            11 * h_hidden + 19,
            17 * h_hidden - 61,
        )
        vl = max(targets) * 2 + 100000
        puzzle = Puzzle(
            id="arbor_rat_peeling_36bit_h",
            starting_values=sv,
            targets=targets,
            value_limit=vl,
            registers=NUM_REGISTERS,
            family="shared",
        )
        bloated = BaselineSolver().solve(puzzle)
        assert verify_program(puzzle, bloated).valid
        in_len = len(bloated)

        # Compare WITHOUT RAT peeling vs WITH RAT peeling (Mode 1 only, no polish)
        opt_no_rat = optimize_programs(
            [puzzle],
            [bloated],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=4.0,
            seed=42,
            extra_args=("--no-rat", "--no-mode2", "--no-polish"),
        )[0]
        opt_rat = optimize_programs(
            [puzzle],
            [bloated],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-mode2", "--no-polish"),
        )[0]
        vr_rat = verify_program(puzzle, opt_rat)
        vr_no = verify_program(puzzle, opt_no_rat)
        assert vr_rat.valid, vr_rat.error
        assert vr_no.valid, vr_no.error
        # With H peeled, all 4 targets collapse cleanly (<= 40 ops vs >= 90 baseline!)
        assert vr_rat.instruction_count <= 42, (
            f"Expected RAT peeling to compress {in_len} -> <= 42 ops, got {vr_rat.instruction_count}"
        )
        assert vr_rat.instruction_count < vr_no.instruction_count, (
            f"Expected RAT peeling ({vr_rat.instruction_count}) to beat no-RAT ({vr_no.instruction_count})"
        )


class TestMode2SurgicalClusterInjection:
    """Test 3: Mode 2 Surgical Arborescence-Cluster Injection on a `mixed` puzzle with
    6 algebraic-linked targets (bloated in incumbent) + 6 already-tight independent targets."""

    def test_mode2_collapses_linked_cluster_preserving_independent_targets(self) -> None:
        sv = (3, 7, 11, 13, 19, 23)
        # 6 already-tight independent targets (built in 2 ops each = 12 ops total!)
        # r0=3, r1=7, r2=11, r3=13, r4=19, r5=23
        indep_prog: list[list[object]] = [
            ["*", 0, 4, 6],    # 57
            ["*", 6, 5, 7],    # 1311 (I0)
            ["*", 1, 5, 8],    # 161
            ["*", 8, 3, 9],    # 2093 (I1)
            ["*", 2, 4, 10],   # 209
            ["*", 10, 1, 11],  # 1463 (I2)
            ["*", 3, 5, 12],   # 299
            ["*", 12, 4, 13],  # 5681 (I3)
            ["*", 7, 9, 14],   # 2,743,923
            ["+", 14, 1, 15],  # 2,743,930 (I4)
            ["*", 11, 13, 16], # 8,311,303
            ["+", 16, 2, 17],  # 8,311,314 (I5)
        ]
        indep_targets = (1311, 2093, 1463, 5681, 2743930, 8311314)

        # 6 algebraic-linked targets (40..47 bits) sharing an ADD/MUL arborescence with residual 317!
        c0 = 23**6 * 19 * 7 + 317      # 148035889 * 133 + 317 = 19,688,773,554 (~35 bits)
        c1 = c0 + 317
        c2 = c1 * 7 + 317
        c3 = c2 + 317
        c4 = c3 * 11 - 317
        c5 = c4 + 317
        linked_targets = (c0, c1, c2, c3, c4, c5)

        all_targets = indep_targets + linked_targets
        vl = max(all_targets) * 2 + 100000
        puzzle = Puzzle(
            id="arbor_mode2_mixed_surgical",
            starting_values=sv,
            targets=all_targets,
            value_limit=vl,
            registers=NUM_REGISTERS,
            family="mixed",
        )

        # Build incumbent = tight 12-op independent prefix + bloated binary chains for linked_targets
        inc_prog = [list(ins) for ins in indep_prog]
        inc_prog.append(["/", 0, 0, 18])  # r18 = 1
        for idx, ct in enumerate(linked_targets):
            _append_binary_chain(inc_prog, ct, reg_one=18, reg_acc=19 + idx)
        assert verify_program(puzzle, inc_prog).valid
        in_len = len(inc_prog)
        assert in_len >= 250

        stats: dict[str, Any] = {}
        opt = optimize_programs(
            [puzzle],
            [inc_prog],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=6.0,
            seed=42,
            extra_args=("--no-mode1", "--no-polish"),
            stats_out=stats,
        )[0]
        vr = verify_program(puzzle, opt)
        assert vr.valid, vr.error
        # Surgical injection keeps the 12-op independent targets intact and collapses the 6-target cluster!
        assert vr.instruction_count <= 50, (
            f"Expected Mode 2 surgical injection to slash {in_len} -> <= 50 ops, got {vr.instruction_count}"
        )
        aw = stats.get("arbor_wins", {})
        assert aw.get("arbor_inject", 0) + aw.get("arbor_hybrid", 0) >= 1


class TestTriRematExportAndCpsatAutoDiscovery:
    """Test 4: 3-Target Linear (`TRI`) + 1-Op Rematerialization + Tier-1/Tier-2 `--export-basins`
    + Super CP-SAT v3 dataset-safe auto-discovery for arbor archives."""

    def test_tri_3target_linear_relation_compresses(self) -> None:
        sv = (5, 7, 11, 13)
        # 3 independent base targets (36-bit) + 3 TRI targets T_k = T_i + T_j +- r
        a = (13**7) * 511 + 19      # 62748517 * 511 + 19 = 32,064,492,206 (~35b)
        b = (11**8) * 193 + 29      # 214358881 * 193 + 29 = 41,371,264,062 (~36b)
        c = a + b + 37              # TRI #1
        d = b + c - 19              # TRI #2
        e = a + d + 37              # TRI #3
        targets = (a, b, c, d, e)
        vl = max(targets) * 2 + 100000
        puzzle = Puzzle(
            id="arbor_tri_linear_proof",
            starting_values=sv,
            targets=targets,
            value_limit=vl,
            registers=NUM_REGISTERS,
            family="shared",
        )
        bloated = BaselineSolver().solve(puzzle)
        assert verify_program(puzzle, bloated).valid
        in_len = len(bloated)

        opt = optimize_programs(
            [puzzle],
            [bloated],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-mode2", "--no-polish"),
        )[0]
        vr = verify_program(puzzle, opt)
        assert vr.valid, vr.error
        assert vr.instruction_count <= 45, (
            f"Expected TRI Mode 1 to compress {in_len} -> <= 45 ops, got {vr.instruction_count}"
        )

    def test_1op_rematerialization_on_live49_barrier_dag(self) -> None:
        """Authentic live==49 barrier DAG where 1-op live-range splitting saves ops cleanly
        and records `remat_wins >= 1` under `--engine arbor`."""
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
        in_len = len(prog)
        assert in_len >= 104

        puzzle = Puzzle(
            id="arbor_live49_remat_test",
            starting_values=(s0, s1),
            targets=(z_s1, t_bad),
            value_limit=t_bad + 10000,
            registers=NUM_REGISTERS,
            family="independent",
        )
        assert verify_program(puzzle, prog).valid

        iso_args = ("--no-mode1", "--no-mode2", "--no-dom-collapse", "--no-chokepoint", "--no-detach-flip")
        stats_with: dict[str, Any] = {}
        opt_with = optimize_programs(
            [puzzle],
            [prog],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=iso_args,
            stats_out=stats_with,
        )[0]
        vr = verify_program(puzzle, opt_with)
        assert vr.valid, vr.error
        assert vr.instruction_count == 96, f"Expected exact 96 ops (95 DAG ops + 1 remat clone), got {vr.instruction_count}"
        assert stats_with.get("remat_wins", 0) >= 1, f"Expected remat_wins >= 1, got {stats_with}"

        stats_no: dict[str, Any] = {}
        opt_no = optimize_programs(
            [puzzle],
            [prog],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=3.0,
            seed=42,
            extra_args=("--no-remat",) + iso_args,
            stats_out=stats_no,
        )[0]
        assert verify_program(puzzle, opt_no).valid
        assert stats_no.get("remat_wins", 0) == 0

    def test_export_basins_metadata_and_cpsat_auto_discovery_arbor(self, tmp_path: Path) -> None:
        # 1. Verify --export-basins produces valid Tier-1/Tier-2 JSONL with half_step & ft_step
        puzzle, bloated = _build_55bit_shared_arbor_fixture()
        arch_path = tmp_path / "basins_arbor_test.jsonl"
        opt = optimize_programs(
            [puzzle],
            [bloated],
            engine="arbor",
            sa_iters=15,
            time_per_puzzle=4.0,
            seed=42,
            export_basins=arch_path,
        )[0]
        assert verify_program(puzzle, opt).valid
        assert arch_path.is_file()
        lines = [ln for ln in arch_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["id"] == puzzle.id
        valid_tags = {"arbor_fresh", "arbor_inject", "arbor_hybrid", "polish"}
        for b in rec["basins"]:
            assert b["tag"] in valid_tags
            assert isinstance(b["ops"], int)
            assert isinstance(b["half_step"], int)
            assert isinstance(b["ft_step"], int)
            assert verify_program(puzzle, b["program"]).valid

        # 2. Verify recombine_cpsat discover_auto_basins scans arbor archives & stays dataset-safe (cap <= 10!)
        scored_puzzles = [
            Puzzle(id="scored_0001", starting_values=(2, 3), targets=(6,), value_limit=100),
            Puzzle(id="scored_0002", starting_values=(2, 5), targets=(10,), value_limit=100),
        ]
        runs_dir = tmp_path / "runs"
        runs_dir.mkdir()

        arbor_dir = runs_dir / "20261223_100000_cpp_arbor"
        arbor_dir.mkdir()
        arbor_arch1 = arbor_dir / "basins_archive.jsonl"
        arbor_arch1.write_text(
            json.dumps({"id": "scored_0001", "basins": [{"tag": "arbor_fresh", "ops": 1, "program": [["*", 0, 1, 2]]}]}) + "\n",
            encoding="utf-8",
        )
        arbor_arch2 = runs_dir / "basins_arbor_s42.jsonl"
        arbor_arch2.write_text(
            json.dumps({"id": "scored_0002", "basins": [{"tag": "arbor_inject", "ops": 1, "program": [["*", 0, 1, 2]]}]}) + "\n",
            encoding="utf-8",
        )
        # Practice arbor archive MUST be ignored on scored puzzles!
        prac_dir = runs_dir / "20261223_235959_cpp_arbor"
        prac_dir.mkdir()
        prac_arch = prac_dir / "basins_archive.jsonl"
        prac_arch.write_text(
            json.dumps({"id": "practice_0001", "basins": [{"tag": "arbor_fresh", "ops": 1, "program": [["*", 0, 1, 2]]}]}) + "\n",
            encoding="utf-8",
        )

        found = discover_auto_basins(scored_puzzles, runs_dir=runs_dir, max_archives=10)
        found_res = {p.resolve() for p in found}
        assert arbor_arch1.resolve() in found_res
        assert arbor_arch2.resolve() in found_res
        assert prac_arch.resolve() not in found_res

        # Verify cap <= 10 when > 10 scored archives exist (mix of backbone + arbor)
        for idx in range(10):
            extra = runs_dir / f"basins_arbor_s{100 + idx}.jsonl"
            extra.write_text(json.dumps({"id": "scored_0001", "basins": []}) + "\n", encoding="utf-8")
        found_cap = discover_auto_basins(scored_puzzles, runs_dir=runs_dir, max_archives=10)
        assert len(found_cap) == 10

        # End-to-end --auto-runs CLI check with arbor archive spliced by CP-SAT!
        puzzles_csv = tmp_path / "puzzles_auto.csv"
        p_sp = Puzzle(id="scored_0001", starting_values=(2, 3, 5), targets=(30,), value_limit=100)
        _write_puzzles_csv(puzzles_csv, [p_sp])
        inc_csv = tmp_path / "inc_auto.csv"
        bloated_sp = [["+", 0, 1, 3], ["*", 3, 2, 4], ["+", 4, 2, 5]]  # 5*5+5=30 (3 ops)
        write_submission_csv_atomic(inc_csv, [p_sp.id], {p_sp.id: serialize_program(bloated_sp)}, puzzles_csv=puzzles_csv)
        runs2 = tmp_path / "runs2"
        ad2 = runs2 / "20261223_120000_cpp_arbor"
        ad2.mkdir(parents=True)
        # Clean 2-op basin: 2*3=6, 6*5=30
        (ad2 / "basins_archive.jsonl").write_text(
            json.dumps({
                "id": p_sp.id,
                "basins": [{"tag": "arbor_fresh", "ops": 2, "half_step": 1, "ft_step": 1, "program": [["*", 0, 1, 3], ["*", 3, 2, 4]]}],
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
    """Test 5: Reproducibility, strict monotonicity, edge cases (tight vl, missing 1, 0-op,
    tiny, 60-bit pure-independent zero-edge non-stall), CLI `--engine arbor`, and 0 warnings."""

    def test_seed_reproducibility_and_strict_monotonicity(self) -> None:
        puzzle, bloated = _build_55bit_shared_arbor_fixture()
        run1 = optimize_programs([puzzle], [bloated], engine="arbor", sa_iters=15, time_per_puzzle=3.0, seed=777)[0]
        run2 = optimize_programs([puzzle], [bloated], engine="arbor", sa_iters=15, time_per_puzzle=3.0, seed=777)[0]
        assert verify_program(puzzle, run1).valid
        assert verify_program(puzzle, run2).valid
        assert len(run1) <= len(bloated)
        assert run1 == run2, "arbor_opt must be deterministic for identical --seed"

    def test_edge_cases_and_60bit_zero_edge_non_stall(self) -> None:
        # 1. 0-op already covered
        p_zero = Puzzle(id="edge_zero", starting_values=(7, 11), targets=(7, 11), value_limit=11)
        # 2. Tight value_limit == max(targets) & missing 1
        p_tight = Puzzle(id="edge_tight", starting_values=(6, 9), targets=(15, 54), value_limit=54)
        prog_tight = [["+", 0, 1, 2], ["*", 0, 1, 3]]
        # 3. Tiny puzzle (cur_len <= 25)
        p_tiny = Puzzle(id="edge_tiny", starting_values=(3, 5), targets=(8, 15, 23), value_limit=100)
        prog_tiny = [["+", 0, 1, 2], ["*", 0, 1, 3], ["+", 2, 3, 4]]
        # 4. 60-bit pure-independent zero-edge puzzle (2 large unrelated primes -> 0 arbor edges!)
        p1 = 1000000000000000003   # 60-bit prime
        p2 = 777777777777777777    # unrelated 60-bit integer (ratio ~1.28, huge diff & huge err!)
        p3 = 543210987654321097    # unrelated 59-bit integer
        p_ind = Puzzle(
            id="edge_60bit_zero_edge",
            starting_values=(5, 11, 17, 23),
            targets=(p3, p2, p1),
            value_limit=p1,  # tight value_limit == max(targets)!
            registers=NUM_REGISTERS,
            family="independent",
        )
        prog_ind = BaselineSolver().solve(p_ind)
        assert verify_program(p_ind, prog_ind).valid

        puzzles = [p_zero, p_tight, p_tiny, p_ind]
        progs = [[], prog_tight, prog_tiny, prog_ind]

        t0 = time.perf_counter()
        out = optimize_programs(puzzles, progs, engine="arbor", sa_iters=10, time_per_puzzle=2.0, seed=42)
        elapsed = time.perf_counter() - t0
        assert elapsed < 20.0, f"60-bit zero-edge puzzle stalled ({elapsed:.2f}s)"
        for puz, orig, cand in zip(puzzles, progs, out):
            vr = verify_program(puz, cand)
            assert vr.valid, f"{puz.id}: {vr.error}"
            assert vr.instruction_count <= len(orig)

    def test_cli_engine_arbor_history_and_basins_archive(self, tmp_path: Path) -> None:
        puzzle, bloated = _build_55bit_shared_arbor_fixture()
        puzzles_csv = tmp_path / "puzzles.csv"
        _write_puzzles_csv(puzzles_csv, [puzzle])
        in_csv = tmp_path / "in.csv"
        write_submission_csv_atomic(
            in_csv, [puzzle.id], {puzzle.id: serialize_program(bloated)}, puzzles_csv=puzzles_csv
        )
        runs_dir = tmp_path / "runs"
        rc = opt_main([
            "--input", str(in_csv),
            "--puzzles", str(puzzles_csv),
            "--engine", "arbor",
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
        assert rec["solver"] == "cpp_arbor"
        assert rec["seed"] == 42
        assert "remat_wins" in rec
        assert "arbor_wins" in rec
        assert set(rec["arbor_wins"].keys()) == {"arbor_fresh", "arbor_inject", "arbor_hybrid", "polish"}
        assert "archived_basins" in rec
        assert "basins_archive" in rec
        assert Path(rec["basins_archive"]).is_file()
        assert "per_family" in rec
        assert rec["total_instructions"] < len(bloated)

    def test_zero_compiler_warnings_arbor_opt(self) -> None:
        env = os.environ.copy()
        if sys.platform == "win32" and MSYS2_UCRT64_BIN.is_dir():
            env["PATH"] = f"{MSYS2_UCRT64_BIN};{env.get('PATH', '')}"
        src = REPO_ROOT / "src/cpp/arbor_opt.cpp"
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
        assert proc.returncode == 0, f"Compile check failed: {proc.stderr}"
        assert proc.stderr.strip() == "", f"Compiler warnings in arbor_opt.cpp:\n{proc.stderr}"


class TestArborV2CfRatMultiHopDiffGcdAndSurgicalMasks:
    """Arbor v2 dedicated unit tests:
    1. Extended CF-RAT Peeling (2 <= p, q <= 4096) invisible to v1 (p <= 14, q <= 28)
    2. 2-Layer Recursive Multi-Hop Peeling (T -> H -> H_grand) with zero cycles
    3. Affine Diff-GCD Grid (Signal C, G_diff = 25788, coprime targets, diffs > 2^12)
    4. Multi-Cluster Surgical Injection (Mask_TopAncestor) on a heavy mixed puzzle.
    """

    def test_v2_extended_cf_rat_peeling_beyond_v1_bounds(self) -> None:
        """6 targets T_k = q_k * H + r_k with q_k in {53, 86, 140, 195, 397, 583}, |r_k| <= 64
        around an ungiven 34-bit hidden ancestor H (54-bit value limit). Completely invisible
        to v1's p <= 14, q <= 28 bound."""
        sv = (7, 17, 29)
        h_hidden = 12345678913  # 34-bit ungiven hidden ancestor
        assert h_hidden.bit_length() == 34
        qs = (53, 86, 140, 195, 397, 583)
        rs = (17, -29, 43, -51, 31, -19)
        targets = tuple(q * h_hidden + r for q, r in zip(qs, rs))
        # Ensure all reduced non-integer ratios have p > 14 and q > 28!
        for i in range(len(qs)):
            for j in range(i + 1, len(qs)):
                g = math.gcd(qs[i], qs[j])
                p_red, q_red = qs[i] // g, qs[j] // g
                if p_red >= 2:
                    assert p_red > 14 and q_red > 28
        vl = max(max(targets) * 2, 1 << 54)
        puzzle = Puzzle(
            id="arbor_v2_cf_rat_34bit_h",
            starting_values=sv,
            targets=targets,
            value_limit=vl,
            registers=NUM_REGISTERS,
            family="shared",
        )
        bloated = BaselineSolver().solve(puzzle)
        assert verify_program(puzzle, bloated).valid
        in_len = len(bloated)

        opt_v1_bound = optimize_programs(
            [puzzle],
            [bloated],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-cf-ext", "--no-mode2", "--no-polish"),
        )[0]
        opt_v2_cf = optimize_programs(
            [puzzle],
            [bloated],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-mode2", "--no-polish"),
        )[0]

        vr_v1 = verify_program(puzzle, opt_v1_bound)
        vr_v2 = verify_program(puzzle, opt_v2_cf)
        assert vr_v1.valid, vr_v1.error
        assert vr_v2.valid, vr_v2.error
        # With CF-RAT peeling H, all 6 targets collapse dramatically vs both baseline & v1-bound!
        assert vr_v2.instruction_count <= 42, (
            f"Expected CF-RAT v2 to compress {in_len} -> <= 42 ops, got {vr_v2.instruction_count}"
        )
        assert vr_v2.instruction_count <= vr_v1.instruction_count - 5, (
            f"Expected CF-RAT v2 ({vr_v2.instruction_count}) to beat v1-bound ({vr_v1.instruction_count}) by >= 5 ops"
        )

    def test_v2_two_layer_recursive_multihop_peeling(self) -> None:
        """2-layer hierarchy: G (38-bit) -> H1 = 37*G + 5, H2 = 59*G - 3 -> 6 targets
        T_k = m_k * H_i +- r_k where m_k*37 > 4096 so ONLY Layer-2 can recover G."""
        sv = (7, 13, 19)
        g_grand = (1 << 37) + 13579247891  # 38-bit ungiven grandparent (>= 2^14)
        assert g_grand.bit_length() == 38
        h1 = 37 * g_grand + 5
        h2 = 59 * g_grand - 3
        targets = (
            113 * h1 + 7,
            157 * h1 - 11,
            211 * h1 + 19,
            101 * h2 - 9,
            149 * h2 + 13,
            197 * h2 - 23,
        )
        vl = max(targets) * 2 + 100000
        puzzle = Puzzle(
            id="arbor_v2_layer2_multihop",
            starting_values=sv,
            targets=targets,
            value_limit=vl,
            registers=NUM_REGISTERS,
            family="shared",
        )
        bloated = BaselineSolver().solve(puzzle)
        assert verify_program(puzzle, bloated).valid
        in_len = len(bloated)

        opt_l1_only = optimize_programs(
            [puzzle],
            [bloated],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-layer2", "--no-mode2", "--no-polish"),
        )[0]
        opt_l2 = optimize_programs(
            [puzzle],
            [bloated],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-mode2", "--no-polish"),
        )[0]

        vr_l1 = verify_program(puzzle, opt_l1_only)
        vr_l2 = verify_program(puzzle, opt_l2)
        assert vr_l1.valid, vr_l1.error
        assert vr_l2.valid, vr_l2.error
        assert vr_l2.instruction_count <= 52, (
            f"Expected 2-layer peeling to compress {in_len} -> <= 52 ops, got {vr_l2.instruction_count}"
        )
        assert vr_l2.instruction_count < vr_l1.instruction_count, (
            f"Expected 2-layer peeling ({vr_l2.instruction_count}) to strictly beat L1-only ({vr_l1.instruction_count})"
        )

    def test_v2_affine_diff_gcd_grid_signal_c(self) -> None:
        """50-bit puzzles with 6 pairwise-coprime targets (gcd(T_i, T_j) == 1, no ADD <= 2^12)
        sharing G_diff: (A) G_diff = 25788 collapses cluster tightly; (B) large-step
        G_diff = 25788 * 200 (diffs > 2^26, zero AE_ADD edges!) strictly crushes --no-diff-gcd."""
        sv = (11, 17, 23)

        # Part A: exact G_diff = 25788 with 6 strictly pairwise-coprime 50-bit targets
        g_diff_a = 25788
        offsets_a = (0, 1, 4, 11, 24, 43)
        base_a = (1 << 49) + 123456789101
        targets_a: tuple[int, ...] = ()
        for step in range(10000):
            cand = tuple(base_a + 2 * step + c * g_diff_a for c in offsets_a)
            if all(
                math.gcd(cand[i], cand[j]) == 1
                for i in range(len(cand))
                for j in range(i + 1, len(cand))
            ):
                targets_a = cand
                break
        assert len(targets_a) == 6 and max(targets_a).bit_length() == 50
        for i in range(len(targets_a) - 1):
            assert targets_a[i + 1] - targets_a[i] >= g_diff_a > (1 << 12)
        puz_a = Puzzle(
            id="arbor_v2_affine_diff_gcd_25788",
            starting_values=sv,
            targets=targets_a,
            value_limit=max(targets_a) * 2 + 100000,
            registers=NUM_REGISTERS,
            family="shared",
        )
        bloated_a = BaselineSolver().solve(puz_a)
        assert verify_program(puz_a, bloated_a).valid
        opt_a = optimize_programs(
            [puz_a],
            [bloated_a],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-mode2", "--no-polish"),
        )[0]
        vr_a = verify_program(puz_a, opt_a)
        assert vr_a.valid, vr_a.error
        assert vr_a.instruction_count <= 40, (
            f"Expected Diff-GCD (25788) to compress {len(bloated_a)} -> <= 40 ops, got {vr_a.instruction_count}"
        )

        # Part B: large-step G_diff = 25788 * 200 = 5,157,600 where consecutive diffs > 2^26 (0 AE_ADD edges!)
        g_diff_b = 25788 * 200
        offsets_b = (0, 14, 29, 46, 65, 86)  # consecutive k = 14, 15, 17, 19, 21 (all > 2^26!)
        base_b = (1 << 49) + 234567891013
        targets_b: tuple[int, ...] = ()
        for step in range(10000):
            cand = tuple(base_b + 2 * step + c * g_diff_b for c in offsets_b)
            if all(
                math.gcd(cand[i], cand[j]) == 1
                for i in range(len(cand))
                for j in range(i + 1, len(cand))
            ):
                targets_b = cand
                break
        assert len(targets_b) == 6 and max(targets_b).bit_length() == 50
        for i in range(len(targets_b) - 1):
            assert targets_b[i + 1] - targets_b[i] > (1 << 26)
        puz_b = Puzzle(
            id="arbor_v2_affine_diff_gcd_large_step",
            starting_values=sv,
            targets=targets_b,
            value_limit=max(targets_b) * 2 + 100000,
            registers=NUM_REGISTERS,
            family="shared",
        )
        bloated_b = BaselineSolver().solve(puz_b)
        assert verify_program(puz_b, bloated_b).valid

        opt_no_dg = optimize_programs(
            [puz_b],
            [bloated_b],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-diff-gcd", "--no-mode2", "--no-polish"),
        )[0]
        opt_dg = optimize_programs(
            [puz_b],
            [bloated_b],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-mode2", "--no-polish"),
        )[0]

        vr_no = verify_program(puz_b, opt_no_dg)
        vr_dg = verify_program(puz_b, opt_dg)
        assert vr_no.valid, vr_no.error
        assert vr_dg.valid, vr_dg.error
        assert vr_dg.instruction_count <= 45, (
            f"Expected large-step Diff-GCD to compress {len(bloated_b)} -> <= 45 ops, got {vr_dg.instruction_count}"
        )
        assert vr_dg.instruction_count <= vr_no.instruction_count - 15, (
            f"Expected Diff-GCD ({vr_dg.instruction_count}) to crush no-Diff-GCD ({vr_no.instruction_count}) by >= 15 ops"
        )

    def test_v2_surgical_mask_top_ancestor_on_heavy_mixed_puzzle(self) -> None:
        """Heavy mixed puzzle: 12 already-tight independent targets (2 ops each = 24 ops)
        + 6 bloated CF-RAT targets sharing a 34-bit hidden ancestor H. Mode 2 Mask_TopAncestor
        collapses ONLY the CF-RAT cluster with zero damage to independent targets."""
        sv = (3, 5, 7, 11, 13, 17, 19, 23)
        # 12 already-tight independent targets (2 ops each = 24 ops total, distinct registers 8..31)
        indep_prog: list[list[object]] = []
        indep_targets_list: list[int] = []
        pairs = [
            (0, 7, 6), (1, 6, 5), (2, 5, 4), (3, 4, 7),
            (0, 6, 5), (1, 7, 4), (2, 6, 7), (3, 5, 6),
            (4, 7, 2), (5, 6, 3), (4, 5, 7), (6, 7, 1),
        ]
        # Build 12 distinct 2-op values (a*b + c)
        seen_vals = set(sv)
        reg_cursor = len(sv)
        for a_i, b_i, c_i in pairs:
            prod = sv[a_i] * sv[b_i]
            val = prod + sv[c_i]
            assert val not in seen_vals
            seen_vals.add(val)
            indep_prog.append(["*", a_i, b_i, reg_cursor])
            indep_prog.append(["+", reg_cursor, c_i, reg_cursor + 1])
            indep_targets_list.append(val)
            reg_cursor += 2
        assert len(indep_prog) == 24

        # 6 CF-RAT targets sharing 34-bit H with q_k in {53, 86, 140, 195, 397, 583}
        h_hidden = 12345678913
        cf_targets = (
            53 * h_hidden + 11,
            86 * h_hidden - 17,
            140 * h_hidden + 23,
            195 * h_hidden - 31,
            397 * h_hidden + 19,
            583 * h_hidden - 13,
        )
        all_targets = tuple(indep_targets_list) + cf_targets
        vl = max(all_targets) * 2 + 100000
        puzzle = Puzzle(
            id="arbor_v2_mixed_surgical_top_ancestor",
            starting_values=sv,
            targets=all_targets,
            value_limit=vl,
            registers=NUM_REGISTERS,
            family="mixed",
        )

        # Incumbent = tight 24-op independent prefix + bloated binary chains for the 6 CF-RAT targets
        inc_prog = [list(ins) for ins in indep_prog]
        inc_prog.append(["/", 0, 0, 34])  # r34 = 1
        for idx, ct in enumerate(cf_targets):
            _append_binary_chain(inc_prog, ct, reg_one=34, reg_acc=35 + idx)
        assert verify_program(puzzle, inc_prog).valid
        in_len = len(inc_prog)
        assert in_len >= 320

        stats: dict[str, Any] = {}
        opt = optimize_programs(
            [puzzle],
            [inc_prog],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=6.0,
            seed=42,
            extra_args=("--no-mode1", "--no-polish"),
            stats_out=stats,
        )[0]
        vr = verify_program(puzzle, opt)
        assert vr.valid, vr.error
        # Keeps 24-op independent targets intact + collapses 6 CF-RAT targets into ~30-45 ops!
        assert vr.instruction_count <= 78, (
            f"Expected Mode 2 Mask_TopAncestor to slash {in_len} -> <= 78 ops, got {vr.instruction_count}"
        )
        aw = stats.get("arbor_wins", {})
        assert aw.get("arbor_inject", 0) + aw.get("arbor_hybrid", 0) >= 1


class TestArborV3WtriOverflowSafeDivAnd3dLll:
    """Arbor v3 dedicated unit tests:
    1. Overflow-Safe Difference-Factor W-TRI Proof (6*T_j - 5*T_i + r & 2*T_j - T_i + r near value_limit)
    2. Exact-Division Orientation WTRI_DIV Proof (T_k = (4*T_j - T_i - 4) / 3)
    3. Bounded 3D-LLL Scaled-Sum Proof (T_k = 8*(T_i + T_j) +- 48 outside 1 <= a, b <= 6)
    4. Heavy mixed Mask_WTRI_Cluster Surgical Injection Proof.
    """

    def test_v3_wtri_overflow_safe_difference_factor_near_vl(self) -> None:
        """59-bit puzzle with value_limit = max(targets) + 1000 so 6*T_j and 2*T_j STRICTLY
        overflow vl! Proves arbor v3 materializes T_j + 5*(T_j - T_i) + r and
        T_j + (T_j - T_i) + r cleanly, beats --no-wtri, and passes verifier.py."""
        sv = (5, 7, 11, 13)
        t0 = (1 << 58) + 123456789012345
        delta = 1000000000000007
        t1 = t0 + delta
        t2 = 2 * t1 - t0 + 17         # T_j + (T_j - T_i) + 17 (2*t1 > vl!)
        t3 = 6 * t2 - 5 * t1 + 1      # T_j + 5*(T_j - T_i) + 1 (6*t2 > vl!)
        t4 = 2 * t3 - t2 - 19         # T_j + (T_j - T_i) - 19 (2*t3 > vl!)
        t5 = 6 * t4 - 5 * t3 + 17     # T_j + 5*(T_j - T_i) + 17 (6*t4 > vl!)
        targets = (t0, t1, t2, t3, t4, t5)
        vl = max(targets) + 1000
        assert max(targets).bit_length() == 59
        assert 2 * t1 > vl and 6 * t2 > vl and 2 * t3 > vl and 6 * t4 > vl

        puzzle = Puzzle(
            id="arbor_v3_wtri_overflow_safe_59b",
            starting_values=sv,
            targets=targets,
            value_limit=vl,
            registers=NUM_REGISTERS,
            family="shared",
        )
        bloated = BaselineSolver().solve(puzzle)
        assert verify_program(puzzle, bloated).valid

        opt_no = optimize_programs(
            [puzzle],
            [bloated],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-wtri", "--no-mode2", "--no-polish"),
            timeout_sec=30.0,
        )[0]
        opt_wtri = optimize_programs(
            [puzzle],
            [bloated],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-mode2", "--no-polish"),
            timeout_sec=30.0,
        )[0]
        vr_no = verify_program(puzzle, opt_no)
        vr_w = verify_program(puzzle, opt_wtri)
        assert vr_no.valid, vr_no.error
        assert vr_w.valid, vr_w.error
        assert vr_w.instruction_count <= 58, (
            f"Expected W-TRI difference-factor to compress {len(bloated)} -> <= 58 ops, got {vr_w.instruction_count}"
        )
        assert vr_w.instruction_count <= vr_no.instruction_count - 20, (
            f"Expected W-TRI ({vr_w.instruction_count}) to crush --no-wtri ({vr_no.instruction_count}) by >= 20 ops"
        )

    def test_v3_wtri_exact_division_orientation_div3(self) -> None:
        """56-bit puzzle where the tightest weighted relations have c = 3 on the largest target:
        T_k = (4*T_j - T_i - r) / 3 (e.g. T_2 = (4*T_1 - T_0 - 4) / 3). Proves value-ordered
        exact-division materialization with zero cycles and strict savings vs --no-wtri."""
        sv = (3, 7, 11, 17)
        t0 = (1 << 55) + 98765432101234
        t1 = t0 + 300000000000017
        while (4 * t1 - t0 - 4) % 3 != 0:
            t1 += 1
        assert (4 * t1 - t0 - 4) % 3 == 0
        t2 = (4 * t1 - t0 - 4) // 3

        def _next_div3(a: int, b: int) -> int:
            for r in (4, 5, 6):
                if (4 * b - a - r) % 3 == 0:
                    return (4 * b - a - r) // 3
            raise AssertionError("unreachable")

        t3 = _next_div3(t1, t2)
        t4 = _next_div3(t2, t3)
        t5 = _next_div3(t3, t4)
        targets = (t0, t1, t2, t3, t4, t5)
        assert targets == tuple(sorted(targets)) and len(set(targets)) == 6
        assert max(targets).bit_length() == 56
        vl = 5 * max(targets) + 10000

        puzzle = Puzzle(
            id="arbor_v3_wtri_div3_56b",
            starting_values=sv,
            targets=targets,
            value_limit=vl,
            registers=NUM_REGISTERS,
            family="shared",
        )
        bloated = BaselineSolver().solve(puzzle)
        assert verify_program(puzzle, bloated).valid

        opt_no = optimize_programs(
            [puzzle],
            [bloated],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-wtri", "--no-mode2", "--no-polish"),
            timeout_sec=30.0,
        )[0]
        opt_wtri = optimize_programs(
            [puzzle],
            [bloated],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-mode2", "--no-polish"),
            timeout_sec=30.0,
        )[0]
        vr_no = verify_program(puzzle, opt_no)
        vr_w = verify_program(puzzle, opt_wtri)
        assert vr_no.valid, vr_no.error
        assert vr_w.valid, vr_w.error
        assert vr_w.instruction_count <= 66, (
            f"Expected WTRI_DIV to compress {len(bloated)} -> <= 66 ops, got {vr_w.instruction_count}"
        )
        assert vr_w.instruction_count <= vr_no.instruction_count - 15, (
            f"Expected WTRI_DIV ({vr_w.instruction_count}) to crush --no-wtri ({vr_no.instruction_count}) by >= 15 ops"
        )

    def test_v3_wtri_bounded_3d_lll_scaled_sum(self) -> None:
        """58-bit 12-target puzzle with scaled-sum relations T_k = 8*(T_i + T_j) +- 48
        strictly outside 1 <= a, b <= 6. Proves bounded 3D-LLL recovers them cleanly."""
        sv = (5, 7, 11, 13)
        # Irrational-like non-AP 53..54-bit base targets (zero CF-RAT/AE_MUL/AE_TRI shortcuts)
        b0 = 4503599627370497 + 17392846102937
        b1 = 6180339887498949 + 38291047561823
        b2 = 8618033988749893 + 91827364501927
        b3 = 11928374651928371 + 47192837465193
        # 6 scaled-sum 57..58-bit targets outside 1 <= a, b <= 6: 8*(b_i + b_j) +- 48
        s0 = 8 * (b0 + b1) + 48
        s1 = 8 * (b0 + b2) - 48
        s2 = 8 * (b0 + b3) + 48
        s3 = 8 * (b1 + b2) - 48
        s4 = 8 * (b1 + b3) + 48
        s5 = 8 * (b2 + b3) - 48
        # 2 small independent targets to make NT = 12 (heavy puzzle condition ops >= 130, n >= 12)
        e0 = 5 * 7 * 11 + 13
        e1 = 7 * 11 * 13 + 5
        targets = tuple(sorted((e0, e1, b0, b1, b2, b3, s0, s1, s2, s3, s4, s5)))
        assert len(targets) == 12
        assert max(targets).bit_length() == 58
        vl = max(targets) * 2 + 100000

        puzzle = Puzzle(
            id="arbor_v3_3d_lll_scaled_sum_58b",
            starting_values=sv,
            targets=targets,
            value_limit=vl,
            registers=NUM_REGISTERS,
            family="shared",
        )
        bloated = BaselineSolver().solve(puzzle)
        assert verify_program(puzzle, bloated).valid
        assert len(bloated) >= 200

        opt_no = optimize_programs(
            [puzzle],
            [bloated],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-wtri", "--no-mode2", "--no-polish"),
            timeout_sec=30.0,
        )[0]
        opt_lll = optimize_programs(
            [puzzle],
            [bloated],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-mode2", "--no-polish"),
            timeout_sec=30.0,
        )[0]
        vr_no = verify_program(puzzle, opt_no)
        vr_lll = verify_program(puzzle, opt_lll)
        assert vr_no.valid, vr_no.error
        assert vr_lll.valid, vr_lll.error
        assert vr_lll.instruction_count <= vr_no.instruction_count - 15, (
            f"Expected 3D-LLL W-TRI ({vr_lll.instruction_count}) to crush --no-wtri ({vr_no.instruction_count}) by >= 15 ops"
        )

    def test_v3_mixed_mask_wtri_cluster_surgical_injection(self) -> None:
        """Heavy mixed puzzle: 12 already-tight spread-out independent targets (zero arbor edges)
        + 6 bloated 56..59-bit 2D W-TRI targets near value_limit. Mode 2 Mask_WTRI_Cluster
        surgically collapses ONLY the W-TRI cluster preserving independent targets and crushes --no-wtri."""
        sv = (3, 5, 7, 11, 13, 17, 19, 23)
        # Build 12 tight, pairwise-unrelated 35..44-bit independent targets (diffs >> 2^26, no CF-RAT/MUL!)
        # r8..r15 hold powers/products; each independent target uses <= 3 ops.
        indep_prog: list[list[object]] = [
            ["*", 7, 7, 8],      # r8  = 23^2 = 529
            ["*", 8, 8, 9],      # r9  = 23^4 = 279,841
            ["*", 9, 9, 10],     # r10 = 23^8 = 78,310,985,281 (~37b)
            ["*", 6, 6, 11],     # r11 = 19^2 = 361
            ["*", 11, 11, 12],   # r12 = 19^4 = 130,321
            ["*", 12, 12, 13],   # r13 = 19^8 = 16,983,563,041 (~34b)
            ["*", 5, 5, 14],     # r14 = 17^2 = 289
            ["*", 14, 14, 15],   # r15 = 17^4 = 83,521
            ["*", 15, 15, 16],   # r16 = 17^8 = 6,975,757,441 (~33b)
            ["*", 4, 4, 17],     # r17 = 13^2 = 169
            ["*", 17, 17, 18],   # r18 = 13^4 = 28,561
            ["*", 18, 18, 19],   # r19 = 13^8 = 815,730,721 (~30b)
        ]
        # 12 independent targets built cleanly in 2 ops each from {r10, r13, r16, r19} with large spread
        # Values: 815M, 2.4B, 6.97B, 16.98B, 34.8B, 78.3B, 118.8B, 234.9B, 391.5B, 548.1B, 861.4B, 1.33T
        reg_vals: dict[int, int] = {i: sv[i] for i in range(len(sv))}
        for op, i, j, d in indep_prog:
            reg_vals[int(d)] = reg_vals[int(i)] * reg_vals[int(j)]
        indep_specs = [
            (19, 1, 2),   # 13^8 * 5 + 7
            (16, 0, 1),   # 17^8 * 3 + 5
            (13, 2, 0),   # 19^8 * 7 + 3
            (10, 3, 4),   # 23^8 * 11 + 13
            (19, 11, 5),  # 13^8 * 19^2 + 17
            (16, 17, 6),  # 17^8 * 13^2 + 19
            (13, 14, 7),  # 19^8 * 17^2 + 23
            (10, 17, 1),  # 23^8 * 13^2 + 5
            (19, 12, 3),  # 13^8 * 19^4 + 11
            (16, 18, 2),  # 17^8 * 13^4 + 7
            (13, 15, 4),  # 19^8 * 17^4 + 13
            (10, 11, 6),  # 23^8 * 19^2 + 19
        ]
        indep_targets_list: list[int] = []
        for idx, (ra, rb, rc) in enumerate(indep_specs):
            tmp_r = 20 + (idx % 2) * 2
            dst_r = tmp_r + 1
            indep_prog.append(["*", ra, rb, tmp_r])
            indep_prog.append(["+", tmp_r, rc, dst_r])
            indep_targets_list.append(reg_vals[ra] * reg_vals[rb] + reg_vals[rc])
        assert len(indep_prog) == 36

        # 6-target 2D W-TRI cluster (56..59-bit, near value_limit; zero CF-RAT/1D-affine shortcuts!)
        w0 = 36028797018963968 + 12345678901234
        w1 = 49182736450192837
        w2 = 2 * w0 + 3 * w1 + 19      # 2D WTRI_ADD
        w3 = w0 + 4 * w1 - 11          # 2D WTRI_ADD
        w4 = 2 * w3 - w2 + 19          # WTRI_SUB near vl (2*w3 > vl!)
        w5 = 6 * w4 - 5 * w3 - 7       # WTRI_SUB near vl (6*w4 > vl!)
        wtri_targets = (w0, w1, w2, w3, w4, w5)
        all_targets = tuple(indep_targets_list) + wtri_targets
        vl = max(all_targets) + 1000
        assert 2 * w3 > vl and 6 * w4 > vl

        puzzle = Puzzle(
            id="arbor_v3_mixed_mask_wtri_cluster",
            starting_values=sv,
            targets=all_targets,
            value_limit=vl,
            registers=NUM_REGISTERS,
            family="mixed",
        )

        # Incumbent = tight 36-op independent prefix + bloated binary chains for the 6 W-TRI targets
        inc_prog = [list(ins) for ins in indep_prog]
        inc_prog.append(["/", 0, 0, 34])  # r34 = 1
        for idx, wt in enumerate(wtri_targets):
            _append_binary_chain(inc_prog, wt, reg_one=34, reg_acc=35 + idx)
        assert verify_program(puzzle, inc_prog).valid
        in_len = len(inc_prog)
        assert in_len >= 430

        stats_wtri: dict[str, Any] = {}
        opt_no = optimize_programs(
            [puzzle],
            [inc_prog],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-wtri", "--no-mode1", "--no-polish"),
            timeout_sec=30.0,
        )[0]
        opt_wtri = optimize_programs(
            [puzzle],
            [inc_prog],
            engine="arbor",
            sa_iters=0,
            time_per_puzzle=6.0,
            seed=42,
            extra_args=("--no-mode1", "--no-polish"),
            timeout_sec=30.0,
            stats_out=stats_wtri,
        )[0]
        vr_no = verify_program(puzzle, opt_no)
        vr_w = verify_program(puzzle, opt_wtri)
        assert vr_no.valid, vr_no.error
        assert vr_w.valid, vr_w.error
        assert vr_w.instruction_count <= 95, (
            f"Expected Mode 2 Mask_WTRI_Cluster to slash {in_len} -> <= 95 ops, got {vr_w.instruction_count}"
        )
        assert vr_w.instruction_count <= vr_no.instruction_count - 12, (
            f"Expected Mask_WTRI_Cluster ({vr_w.instruction_count}) to crush --no-wtri ({vr_no.instruction_count}) by >= 12 ops"
        )
        aw = stats_wtri.get("arbor_wins", {})
        assert aw.get("arbor_inject", 0) + aw.get("arbor_hybrid", 0) >= 1
