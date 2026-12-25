"""Unit and integration tests for Global Core-Backbone (deps >= 16) & Target-Order
Re-Synthesizer (cpp_backbone)."""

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


class TestCoreTrunkReplacement:
    """Upgrade 1 (Move A): Surgical Core-Trunk (deps >= 16) Replacement."""

    def test_core_trunk_deps20_prefix_replacement(self) -> None:
        """Build a synthetic puzzle with 20 targets ALL locked behind a bloated
        18-op deps==20 startup prefix (producing u_core = 5,005 via binary doubling,
        whereas 5*7*11*13 = 5,005 is just 3 ops from starting_values!).
        - Every op in the 18-op prefix has deps == 20 and excl == 0.
        - Single-target and deps 2..4 chokepoint optimizers CANNOT touch the prefix!
        - Phase 1 Core-Trunk Surgery replaces the bloated deps==20 core trunk and
          drops total ops dramatically while passing src/verifier.py!
        """
        sv = (3, 5, 7, 11, 13, 17, 19, 23)
        u_core = 5 * 7 * 11 * 13  # 5,005 (3 ops directly from sv[1..4]!)

        prog: list[list[object]] = []
        # Bloated 18-op deps==20 startup prefix building u_core = 5,005 via binary doubling!
        # (Every step is strictly needed by u_core, and u_core is read by all 20 targets!)
        prog.append(["/", 0, 0, 8])  # reg 8 = 1
        _append_binary_chain(prog, u_core, reg_one=8, reg_acc=9)
        prefix_len = len(prog)
        assert prefix_len >= 18, f"Expected >= 18-op bloated prefix, got {prefix_len}"

        # 20 targets ALL reading u_core (reg 9) with small offsets/multipliers
        # T_0..T_7: u_core * sv[k] (1 op each from u_core)
        # T_8..T_15: u_core * sv[k] + sv[(k+1)%8] (2 ops each from u_core -> 1 op from T_0..T_7)
        # T_16..T_19: u_core + sv[k] (1 op each from u_core)
        targets: list[int] = []
        for k in range(8):
            tk = u_core * sv[k]
            targets.append(tk)
            prog.append(["*", 9, k, 10 + k])
        for k in range(8):
            tk = u_core * sv[k] + sv[(k + 1) % 8]
            targets.append(tk)
            prog.append(["+", 10 + k, (k + 1) % 8, 18 + k])
        for k in range(4):
            tk = u_core + sv[k]
            targets.append(tk)
            prog.append(["+", 9, k, 26 + k])

        assert len(targets) == 20
        in_len = len(prog)  # >= 38 ops (18+ prefix + 20 target ops)
        vl = max(targets) * 2 + 1000

        puzzle = _make_puzzle("bb_core_deps20", sv, tuple(targets), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        # Isolate Phase 1 Core-Trunk Surgery (disable prefix_inv, backbone_sa, polish!)
        stats_iso: dict[str, Any] = {}
        opt_iso = optimize_programs(
            [puzzle], [prog],
            engine="backbone", sa_iters=0, time_per_puzzle=6.0, seed=42,
            extra_args=("--no-prefix-inv", "--no-backbone-sa", "--no-polish"),
            stats_out=stats_iso,
        )[0]
        res_iso = verify_program(puzzle, opt_iso)
        assert res_iso.valid, res_iso.error
        # Expected drop: 18+ op bloated prefix -> 3 ops (5*7, *11, *13) + 20 target ops = 23 ops!
        assert len(opt_iso) <= 25, (
            f"Expected Core-Trunk Surgery to drop {in_len} -> <= 25 ops, got {len(opt_iso)}"
        )
        assert in_len - len(opt_iso) >= 13
        assert stats_iso.get("basin_wins", {}).get("core_surgery", 0) >= 1

        # Full backbone engine also verifies cleanly and achieves <= 25 ops
        opt_full = optimize_programs(
            [puzzle], [prog],
            engine="backbone", sa_iters=40, time_per_puzzle=6.0, seed=42,
        )[0]
        res_full = verify_program(puzzle, opt_full)
        assert res_full.valid, res_full.error
        assert len(opt_full) <= 25


class TestEarlyPrefixInversionAndOrderSA:
    """Upgrade 1 (Move B) & Upgrade 2 (BackboneOrderSA): Target Re-Ordering."""

    def test_early_prefix_inversion_and_target_order_sa(self) -> None:
        """Input program starts with 4 expensive hard targets (first_tg_step >= 20,
        built via bloated binary chains!) and ends with 8 smooth/cheap targets whose
        values make the 4 hard targets trivial (2 ops each!).
        Proves BOTH Early-Prefix Inversion (Move B) AND BackboneOrderSA (Phase 2)
        re-order cheap targets first / heavy targets last and save >= 80 ops!
        """
        sv = (3, 5, 7, 11, 13, 17, 19, 23)

        # 8 smooth/cheap targets built cleanly from sv in 10 ops total!
        s0 = sv[4] * sv[5]       # 13 * 17 = 221
        s1 = sv[6] * sv[7]       # 19 * 23 = 437
        s2 = s0 * sv[6]          # 4,199
        s3 = s1 * sv[5]          # 7,429
        s4 = s2 * sv[3]          # 46,189
        s5 = s3 * sv[4]          # 96,577
        s6 = s4 * sv[7]          # 1,062,347
        s7 = s5 * sv[6]          # 1,834,963
        smooth_targets = (s0, s1, s2, s3, s4, s5, s6, s7)

        # 4 hard ~40-bit targets that are just 2 ops each ONCE s4..s7 exist!
        h0 = s6 * s5 + sv[2]     # ~1.026e11
        h1 = s7 * s4 + sv[3]     # ~8.475e10
        h2 = s6 * s7 + sv[4]     # ~1.949e12
        h3 = s5 * s4 + sv[6]     # ~4.461e9
        hard_targets = (h0, h1, h2, h3)

        vl = max(hard_targets) * 2 + 10000

        # Build bloated input program: 4 hard targets FIRST (first_tg_step >= 40!), 8 smooth LAST!
        prog: list[list[object]] = []
        prog.append(["/", 0, 0, 8])  # reg 8 = 1
        first_tg_step = -1
        for idx, ht in enumerate(hard_targets):
            _append_binary_chain(prog, ht, reg_one=8, reg_acc=9 + idx)
            if first_tg_step < 0:
                first_tg_step = len(prog) - 1
        assert first_tg_step >= 25, f"Expected first_tg_step >= 25, got {first_tg_step}"

        # Append the 8 smooth targets at the tail
        prog.extend([
            ["*", 4, 5, 20],   # s0
            ["*", 6, 7, 21],   # s1
            ["*", 20, 6, 22],  # s2
            ["*", 21, 5, 23],  # s3
            ["*", 22, 3, 24],  # s4
            ["*", 23, 4, 25],  # s5
            ["*", 24, 7, 26],  # s6
            ["*", 25, 6, 27],  # s7
        ])
        in_len = len(prog)
        assert in_len >= 150

        puzzle = _make_puzzle(
            "bb_prefix_inv_order",
            sv,
            hard_targets + smooth_targets,
            value_limit=vl,
        )
        assert verify_program(puzzle, prog).valid

        # Test 1: Isolate Early-Prefix Inversion (Phase 1 Move B only!)
        stats_inv: dict[str, Any] = {}
        opt_inv = optimize_programs(
            [puzzle], [prog],
            engine="backbone", sa_iters=0, time_per_puzzle=6.0, seed=42,
            extra_args=("--no-core-surgery", "--no-backbone-sa", "--no-polish"),
            stats_out=stats_inv,
        )[0]
        res_inv = verify_program(puzzle, opt_inv)
        assert res_inv.valid, res_inv.error
        # 8 smooth ops + 4*2 hard ops = 16 ops optimal (allow <= 22)!
        assert len(opt_inv) <= 22, (
            f"Expected Early-Prefix Inversion to drop {in_len} -> <= 22 ops, got {len(opt_inv)}"
        )
        assert stats_inv.get("basin_wins", {}).get("prefix_inversion", 0) >= 1

        # Test 2: Isolate BackboneOrderSA (Phase 2 only!)
        stats_sa: dict[str, Any] = {}
        opt_sa = optimize_programs(
            [puzzle], [prog],
            engine="backbone", sa_iters=0, time_per_puzzle=6.0, seed=42,
            extra_args=("--no-core-surgery", "--no-prefix-inv", "--no-polish"),
            stats_out=stats_sa,
        )[0]
        res_sa = verify_program(puzzle, opt_sa)
        assert res_sa.valid, res_sa.error
        assert len(opt_sa) <= 24, (
            f"Expected BackboneOrderSA to drop {in_len} -> <= 24 ops, got {len(opt_sa)}"
        )
        assert stats_sa.get("basin_wins", {}).get("backbone_sa", 0) >= 1


class TestGcdTrunkR1DivAndRemat:
    """GCD-of-GCDs Root Backbone + R1-Div + 1-Op Rematerialization (zero cycles)."""

    def test_gcd_of_gcds_root_and_r1_div_59bit(self) -> None:
        """Combine a hidden GCD-of-GCDs trunk G = 1,020 (covering 6 targets) with
        a 59-bit R1-Div target T = q * m + c (m in R1 prime), verifying backbone
        exploits both cleanly with huge savings and 0 cycles!
        """
        base_m = 2003 * 2011  # 4,028,033 (22 bits)
        off0 = next(x for x in range(100, 300, 2) if _is_prime(base_m + x))
        m_r1 = base_m + off0
        assert _is_prime(m_r1)

        sv = (off0, 131, 2003, 2011, 1009, 1013, 307, 311)
        d_base = sv[2] * sv[3]
        d2 = sv[4] * sv[5]
        c_r1 = sv[6] * sv[7]
        q2 = sv[5] * sv[1]
        q1 = q2 * d2 + sv[6]
        t_r1div = q1 * m_r1 + c_r1
        assert 58 <= t_r1div.bit_length() <= 59

        # 6 targets sharing hidden GCD trunk G = 131 * 307 = 40,217 (1 op from sv!)
        # Wait: make trunk G = 131 * 307 * 311 = 12,507,487 (2 ops from sv!),
        # with multiples G * m_k where gcd of pairs yields G via L1/L2 GCD-of-GCDs!
        g_trunk = sv[1] * sv[6] * sv[7]  # 12,507,487
        gcd_targets = (
            g_trunk * 2,
            g_trunk * 3,
            g_trunk * 5,
            g_trunk * 7,
            g_trunk * 11,
            g_trunk * 13,
        )
        vl = max(t_r1div, max(gcd_targets)) + 100000

        # Bloated binary input program for all targets
        prog: list[list[object]] = [
            ["*", 2, 3, 10],   # d_base
            ["*", 4, 5, 11],   # d2
            ["/", 0, 0, 47],   # 1
        ]
        _append_binary_chain(prog, t_r1div, reg_one=47, reg_acc=40)
        for idx, gt in enumerate(gcd_targets):
            _append_binary_chain(prog, gt, reg_one=47, reg_acc=20 + idx)
        in_len = len(prog)
        assert in_len >= 200

        puzzle = _make_puzzle(
            "bb_gcd_r1div_59bit",
            sv,
            (d_base, d2, t_r1div) + gcd_targets,
            value_limit=vl,
        )
        assert verify_program(puzzle, prog).valid

        opt = optimize_programs(
            [puzzle], [prog],
            engine="backbone", sa_iters=60, time_per_puzzle=8.0, seed=42,
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        # Optimal is ~2 (base) + 7 (R1-Div) + 2 (G) + ~10 (multiples) <= 28 ops (vs 200+ input!)
        assert len(opt) <= 32, f"Expected <= 32 ops via GCD-trunk + R1-Div, got {len(opt)}"
        assert len(opt) < in_len - 160

    def test_1op_remat_live_49_barrier_dag(self) -> None:
        """Verify 1-Op Live-Range Splitting (remat) inside backbone_opt on a
        48-register saturated barrier DAG (live == 49 in deduplicated DAG),
        proving clean 48-reg compilation with remat_wins >= 1 and strict savings!
        """
        s0, s1 = 101, 103
        w = s0 + s1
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

        puzzle = _make_puzzle(
            "bb_remat_live49",
            (s0, s1),
            (z_s1, t_bad),
            value_limit=t_bad + 10000,
        )
        assert verify_program(puzzle, prog).valid
        assert _measure_peak_live(puzzle, prog) == 48

        stats_rm: dict[str, Any] = {}
        opt = optimize_programs(
            [puzzle], [prog],
            engine="backbone", sa_iters=0, time_per_puzzle=6.0, seed=42,
            extra_args=("--no-core-surgery", "--no-prefix-inv", "--no-backbone-sa"),
            stats_out=stats_rm,
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) == 96, f"Expected exact 96 ops (95 DAG ops + 1 remat clone), got {len(opt)}"
        assert _measure_peak_live(puzzle, opt) <= 48
        assert stats_rm.get("remat_wins", 0) >= 1


class TestRobustnessAndCliIntegration:
    """Seed reproducibility, monotonicity, edge cases, 60-bit semiprime & CLI history logging."""

    def test_seed_reproducibility_and_strict_monotonicity(self) -> None:
        puzzles = [
            _make_puzzle("bb_repro_1", (3, 5, 11), (1003, 1019, 2027, 3041, 5059, 7079), value_limit=100000),
            _make_puzzle("bb_repro_2", (2, 7, 13, 19), (5003, 10007, 15013, 25031, 40063), value_limit=200000),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]

        run_a = optimize_programs(
            puzzles, in_progs, engine="backbone", sa_iters=30, time_per_puzzle=4.0, seed=777,
        )
        run_b = optimize_programs(
            puzzles, in_progs, engine="backbone", sa_iters=30, time_per_puzzle=4.0, seed=777,
        )
        assert run_a == run_b, "Same --seed must produce bit-for-bit identical output!"
        for p, old_p, new_p in zip(puzzles, in_progs, run_a):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) < len(old_p), f"Expected strict improvement on {p.id}"

        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        real_p = [practice["practice_0001"], practice["practice_0004"]]
        chk_best = REPO_ROOT / "runs/20261220_134049_cpp_chokepoint/submission.csv"
        if chk_best.exists():
            sub_map = load_submission_csv(chk_best)
            real_in = [json.loads(sub_map[p.id]) for p in real_p]
        else:
            real_in = [base.solve(p) for p in real_p]

        opt = optimize_programs(
            real_p, real_in, engine="backbone", sa_iters=25, time_per_puzzle=3.0, seed=42,
        )
        for p, old_p, new_p in zip(real_p, real_in, opt):
            r = verify_program(p, new_p)
            assert r.valid and len(new_p) <= len(old_p)

    def test_edge_cases_and_60bit_semiprime_non_stall(self) -> None:
        p1 = 900_000_041
        p2 = 950_000_023
        semi60 = p1 * p2

        puzzles = [
            _make_puzzle("bb_vl_eq_max", (5, 11), (12345, 98765, 999983), value_limit=999983),
            _make_puzzle("bb_missing_one_single", (7,), (1,), value_limit=7),
            _make_puzzle("bb_missing_one_multi", (13, 29), (1, 100, 10007), value_limit=10007),
            _make_puzzle("bb_already_covered", (4, 15, 27), (4, 27), value_limit=27),
            _make_puzzle("bb_tiny_skip", (3, 7), (1, 17, 43, 120), value_limit=200),
            _make_puzzle("bb_small_regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
            _make_puzzle("bb_60bit_semiprime", (3, 7, 11, 19), (semi60,), value_limit=semi60),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]
        in_progs[3] = [["+", 0, 1, 3]]  # redundant op on already-covered puzzle
        for p, prog in zip(puzzles, in_progs):
            assert verify_program(p, prog).valid

        t0 = time.perf_counter()
        opt_progs = optimize_programs(
            puzzles, in_progs, engine="backbone", sa_iters=20, time_per_puzzle=2.0, seed=42,
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 18.0, f"backbone optimize stalled ({elapsed:.2f}s)"
        for p, old_p, new_p in zip(puzzles, in_progs, opt_progs):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"{p.id} grew: {len(old_p)} -> {len(new_p)}"
        assert opt_progs[3] == []

    def test_cli_engine_backbone_history_logging(self, tmp_path: Path) -> None:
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
                    p.family or "mixed",
                ])

        base = BaselineSolver()
        in_csv = tmp_path / "in_sub.csv"
        _write_sub_csv(in_csv, [(p.id, base.solve(p)) for p in practice])

        out_csv = tmp_path / "out_sub.csv"
        runs_dir = tmp_path / "runs"
        rc = optimize_sub_main([
            "--input", str(in_csv),
            "--puzzles", str(puzzles_csv),
            "--engine", "backbone",
            "--sa-iters", "20",
            "--time-per-puzzle", "2.5",
            "--seed", "99",
            "--out", str(out_csv),
            "--runs-dir", str(runs_dir),
        ])
        assert rc == 0
        rep = verify_submission_csv(puzzles_csv, out_csv)
        assert rep.valid, rep.errors

        hist_path = runs_dir / "history.jsonl"
        assert hist_path.exists()
        recs = [json.loads(ln) for ln in hist_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(recs) == 1
        rec = recs[0]
        assert rec["solver"] == "cpp_backbone"
        assert rec["seed"] == 99
        assert "per_family" in rec
        assert "remat_wins" in rec and isinstance(rec["remat_wins"], int)
        assert "anchor_wins" in rec and isinstance(rec["anchor_wins"], int)
        assert "archived_basins" in rec and isinstance(rec["archived_basins"], int)
        assert "basins_archive" in rec and Path(rec["basins_archive"]).is_file()
        assert "basin_wins" in rec and isinstance(rec["basin_wins"], dict)
        for key in ("core_surgery", "prefix_inversion", "backbone_sa", "polish"):
            assert key in rec["basin_wins"]
        assert rec["total_saved"] > 0


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    ucrt = Path(r"C:\msys64\ucrt64\bin")
    if sys.platform == "win32" and ucrt.is_dir():
        cur = env.get("PATH", "")
        if str(ucrt).lower() not in cur.lower():
            env["PATH"] = f"{ucrt};{cur}" if cur else str(ucrt)
    return env


class TestBackboneV4DagSchedulerTopKAndBasins:
    """cpp_backbone v4 proofs:
    1. 48-reg anchor + Stage 2.6 + <=4-clone remat compilation on a peak_live==51 barrier DAG.
    2. Register-pressure-aware Top-K candidate ranking & trial compilation (live/local vs dead-before-peak).
    3. --export-basins (<=4/puzzle) CP-SAT compatibility, anchor_wins/remat_wins/archived_basins
       telemetry, seed reproducibility, strict monotonicity & 0 compiler warnings.
    """

    def test_v4_48reg_anchor_and_multiclone_remat_compilation_proof(self) -> None:
        s0, s1, s2, s3 = 13, 17, 19, 23
        sv = (s0, s1, s2, s3)
        prog: list[list[object]] = []
        vals: dict[int, int] = {0: s0, 1: s1, 2: s2, 3: s3}

        # 3 early 1-op values w1, w2, w3 consumed BEFORE the 48/48 saturation barrier
        w1 = s0 * s1  # 221
        w2 = s1 * s2  # 323
        w3 = s2 * s3  # 437
        prog.append(["*", 0, 1, 4]); vals[4] = w1
        prog.append(["*", 1, 2, 5]); vals[5] = w2
        prog.append(["*", 2, 3, 6]); vals[6] = w3
        prog.append(["*", 4, 5, 4]); vals[4] = w1 * w2
        prog.append(["+", 4, 6, 4]); vals[4] = vals[4] + w3

        # 44-node saturation barrier: regs 0..3 (sv) + regs 4..47 = 48 live!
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

        z = vals[47]
        z_pins = []
        for r_sv in range(4):
            prog.append(["+", 47, r_sv, 4 + r_sv])
            z_pins.append(z + sv[r_sv])

        # Post-barrier target T = (z * w2 + w3) * w1 + w3:
        # 4 DAG ops, exact cutwidth == 51; 3-clone remat of {w1, w2, w3} compiles cleanly in 7 ops!
        q1 = z * w2 + w3
        t_val = q1 * w1 + w3
        assert t_val.bit_length() <= 58

        prog.append(["/", 0, 0, 8])  # r8 = 1
        _append_binary_chain(prog, t_val, reg_one=8, reg_acc=9)
        in_len = len(prog)
        vl = t_val + w3 + 1_000_000
        puzzle = _make_puzzle(
            "bb_v4_48reg_remat_51live",
            sv,
            (z, *z_pins, t_val),
            value_limit=vl,
        )
        assert verify_program(puzzle, prog).valid
        assert _measure_peak_live(puzzle, prog) == 48

        iso_args = (
            "--no-core-surgery",
            "--no-ft-skeleton",
            "--no-prefix-inv",
            "--no-backbone-sa",
            "--no-dom-collapse",
            "--no-detach-flip",
            "--no-chokepoint",
        )
        stats_with: dict[str, Any] = {}
        opt_with = optimize_programs(
            [puzzle],
            [prog],
            engine="backbone",
            sa_iters=0,
            time_per_puzzle=6.0,
            seed=42,
            extra_args=iso_args,
            stats_out=stats_with,
        )[0]
        vr_with = verify_program(puzzle, opt_with)
        assert vr_with.valid, vr_with.error
        assert vr_with.instruction_count <= in_len - 45, (
            f"Expected backbone v4 dag_scheduler v2 remat to save >= 45 ops "
            f"({in_len} -> <= {in_len - 45}), got {vr_with.instruction_count} (stats={stats_with})"
        )
        assert _measure_peak_live(puzzle, opt_with) <= 48
        assert (stats_with.get("remat_wins", 0) >= 1 or stats_with.get("anchor_wins", 0) >= 1), (
            f"Expected remat_wins >= 1 or anchor_wins >= 1, got {stats_with}"
        )

        # Ablation: --no-remat must report remat_wins == 0 and cannot beat upgraded remat
        stats_no: dict[str, Any] = {}
        opt_no = optimize_programs(
            [puzzle],
            [prog],
            engine="backbone",
            sa_iters=0,
            time_per_puzzle=4.0,
            seed=42,
            extra_args=("--no-remat",) + iso_args,
            stats_out=stats_no,
        )[0]
        assert verify_program(puzzle, opt_no).valid
        assert stats_no.get("remat_wins", 0) == 0
        assert vr_with.instruction_count <= len(opt_no)

    def test_v4_register_aware_topk_selection_proof(self) -> None:
        # Saturated 48-reg puzzle where post-barrier target T has TWO exact 4-op 2-step congruences:
        #   - BAD:  (b_U * b_Q + b_V) * b_P + z (4 dead-before-peak multi-op nodes -> spills!)
        #   - GOOD: (g_U * g_Q + g_V) * g_P + z (post-barrier live/local nodes -> 0 pulls, peak == 48!)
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

        # Post-barrier live/local anchors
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
            "bb_v4_topk_pressure_proof",
            sv,
            (z, z2, g_P, g_Q, g_U, g_V, t_val),
            value_limit=vl,
        )
        assert verify_program(puzzle, prog).valid

        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="backbone",
            sa_iters=0,
            time_per_puzzle=6.0,
            seed=42,
            extra_args=(
                "--no-remat",
                "--no-core-surgery",
                "--no-ft-skeleton",
                "--no-prefix-inv",
                "--no-backbone-sa",
                "--no-dom-collapse",
                "--no-detach-flip",
                "--no-chokepoint",
            ),
        )[0]
        vr = verify_program(puzzle, opt)
        assert vr.valid, vr.error
        assert vr.instruction_count <= in_len - 5, (
            f"Expected register-aware Top-K to select live/local candidate "
            f"({in_len} -> <= {in_len - 5}), got {vr.instruction_count}"
        )
        assert _measure_peak_live(puzzle, opt) <= 48

    def test_v4_export_basins_cap4_cpsat_compatibility_and_zero_warnings(self, tmp_path: Path) -> None:
        practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")[:3]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in practice]
        arch_path = tmp_path / "basins_backbone_v4_test.jsonl"
        stats: dict[str, Any] = {}

        opt_progs = optimize_programs(
            practice,
            in_progs,
            engine="backbone",
            sa_iters=30,
            time_per_puzzle=3.0,
            seed=42,
            export_basins=arch_path,
            stats_out=stats,
        )
        for p, old_p, new_p in zip(practice, in_progs, opt_progs):
            vr = verify_program(p, new_p)
            assert vr.valid, vr.error
            assert vr.instruction_count <= len(old_p)

        assert "anchor_wins" in stats and isinstance(stats["anchor_wins"], int)
        assert "remat_wins" in stats and isinstance(stats["remat_wins"], int)
        assert "archived_basins" in stats and isinstance(stats["archived_basins"], int)

        assert arch_path.is_file()
        raw_lines = [ln for ln in arch_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(raw_lines) == len(practice)
        valid_tags = {"core_surgery", "ft_skeleton", "prefix_inversion", "backbone_sa", "polish"}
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
        assert stats["archived_basins"] == total_basins

        loaded = load_basins_archive_jsonl(arch_path, puz_by_id)
        assert sum(len(v) for v in loaded.values()) == total_basins

        # Verify Super CP-SAT --extra-basins and --auto-runs compatibility
        p_sp = _make_puzzle("scored_0001", (2, 3, 5), (30,), value_limit=100)
        puzzles_csv = tmp_path / "puzzles_cpsat.csv"
        with puzzles_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
            w.writerow([p_sp.id, json.dumps(list(p_sp.starting_values)), json.dumps(list(p_sp.targets)), p_sp.value_limit, p_sp.registers])

        inc_csv = tmp_path / "inc.csv"
        bloated = [["+", 0, 1, 3], ["*", 3, 2, 4], ["+", 4, 2, 5]]
        write_submission_csv_atomic(inc_csv, [p_sp.id], {p_sp.id: serialize_program(bloated)}, puzzles_csv=puzzles_csv)

        runs_dir = tmp_path / "runs_cpsat"
        bb_dir = runs_dir / "20261225_100000_cpp_backbone"
        bb_dir.mkdir(parents=True)
        bb_arch = bb_dir / "basins_archive.jsonl"
        bb_arch.write_text(
            json.dumps({
                "id": p_sp.id,
                "basins": [{"tag": "core_surgery", "ops": 2, "half_step": 1, "ft_step": 1, "program": [["*", 0, 1, 3], ["*", 3, 2, 4]]}],
            }) + "\n",
            encoding="utf-8",
        )
        discovered = discover_auto_basins([p_sp], runs_dir=runs_dir, max_archives=12)
        assert bb_arch.resolve() in {p.resolve() for p in discovered}

        out_csv = tmp_path / "cpsat_out.csv"
        rc = recombine_main([
            "--puzzles", str(puzzles_csv),
            "--inputs", str(inc_csv),
            "--extra-basins", str(bb_arch),
            "--output", str(out_csv),
            "--runs-dir", str(runs_dir),
            "--workers", "1",
            "--time-per-puzzle", "3.0",
        ])
        assert rc == 0
        rep = verify_submission_csv(puzzles_csv, out_csv)
        assert rep.valid
        assert rep.total_instructions == 2

        # Verify 0 compiler warnings on backbone_opt.cpp
        src = REPO_ROOT / "src/cpp/backbone_opt.cpp"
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
        assert proc.stderr.strip() == "", f"Compiler warnings in backbone_opt.cpp:\n{proc.stderr}"
