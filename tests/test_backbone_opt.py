"""Unit and integration tests for Global Core-Backbone (deps >= 16) & Target-Order
Re-Synthesizer (cpp_backbone)."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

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
        assert "basin_wins" in rec and isinstance(rec["basin_wins"], dict)
        for key in ("core_surgery", "prefix_inversion", "backbone_sa", "polish"):
            assert key in rec["basin_wins"]
        assert rec["total_saved"] > 0
