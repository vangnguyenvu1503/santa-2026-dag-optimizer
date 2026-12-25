"""Unit and integration tests for Dual-Mode Deep Congruence v2 (cpp_deep_cong_v2 & cpp_deep_fresh)."""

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
from src.run_exp import main as run_exp_main
from src.solvers import SOLVER_REGISTRY, get_solver
from src.solvers.baseline import BaselineSolver
from src.solvers.cpp_deep_fresh import CppDeepFreshSolver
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


def _measure_peak_live(puzzle: Puzzle, program: list[list[object]]) -> int:
    """Measure exact peak number of concurrently live registers needed along `program`."""
    n = len(program)
    if n == 0:
        return 0
    # Simulate to find last read of each register write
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


class TestForwardEdgeDetachmentMove5:
    """Upgrade 2: Move 5 Forward-Edge Detachment & Chronological Target-Order Inversion."""

    def test_move5_detach_and_flip_unlocks_starved_locked_target(self) -> None:
        """Early locked target u (excl==0, deps==3, dom_gain==9) CANNOT be collapsed by
        single-node Post-Dominator Collapse (V_safe(u) lacks R1 and R2), yet Move 5 detaches
        Readers(u)={R1, R2}, rebuilds them first on D_base, and flips u = R1 + R2 to the end!
        """
        # Build D_base with coprime components so d1 does NOT divide a1, m1, or b1:
        #   d1 = sv2[1] * sv2[2]   (~20b)
        #   d2 = sv2[5] * sv2[6]   (~18b)
        #   a2 = sv2[1] * sv2[7]   (~19b, coprime to d2!)
        #   a1 = sv2[4] * sv2[7]   (~20b, coprime to d1!)
        #   m1 = a1 * sv2[5]       (~29b, odd, coprime to d1!)
        #   b1 = a1 * sv2[6]       (~29b, odd, coprime to d1; b1 - m1 is EVEN!)
        sv2 = (2, 1009, 1013, 1019, 1021, 503, 509, 701)
        d1 = sv2[1] * sv2[2]        # 1,022,117
        d2 = sv2[5] * sv2[6]        # 256,027
        a2 = sv2[1] * sv2[7]        # 707,309
        a1 = sv2[4] * sv2[7]        # 715,721
        m1 = a1 * sv2[5]            # 360,007,663 (odd)
        b1 = a1 * sv2[6]            # 364,301,989 (odd)
        assert b1 > m1 and (b1 - m1) % 2 == 0
        assert math.gcd(d1, a1) == 1 and math.gcd(d2, a2) == 1

        # q2 = sv2[3] * sv2[7] + sv2[4] -> 2 ops (R2_small) so optimal u on V_safe(u)=D_base needs >= 10 ops!
        # Wait: keep q2 = sv2[3] * sv2[7] (1 op, R1) and build u in 9 ops (dom_gain(u) == 9, NO h_val or p1!):
        #   q2 = sv2[3] * sv2[7]   (1)
        #   q2_d2 = q2 * d2        (2)
        #   q1 = q2_d2 + a2        (3)
        #   two_q1 = q1 + q1       (4)
        #   two_p1 = two_q1 * d1   (5)
        #   two_a1 = a1 + a1       (6)
        #   s0 = two_p1 + two_a1   (7)
        #   s1 = s0 + m1           (8)
        #   u  = s1 + b1           (9 ops -> dom_gain(u) == 9, u % d1 != 0!)
        # Readers R2, R1 from u (4 ops -> deps(u) == 3, excl(u) == 0):
        #   diff = b1 - m1, num = u + diff, r2 = num / 2, r1 = u - r2!
        # Move 5 detaches {R1, R2}, rebuilds R1 = (q1*d1 + a1) + m1 FIRST (6 ops, harvesting h_val!),
        # rebuilds R2 = h_val + b1 (1 op!), flips u = R1 + R2 LAST (1 op!) -> 6 + 6 + 1 + 1 = 14 ops (vs 19)!
        q2 = sv2[3] * sv2[7]
        q1 = q2 * d2 + a2
        p1 = q1 * d1
        h_val = p1 + a1
        r1_val = h_val + m1
        r2_val = h_val + b1
        u_val = r1_val + r2_val
        assert u_val % d1 != 0 and u_val % d2 != 0
        vl2 = u_val + (b1 - m1) + 100000

        prog2: list[list[object]] = [
            # D_base (6 ops, regs 8..13)
            ["*", 1, 2, 8],    # d1
            ["*", 5, 6, 9],    # d2
            ["*", 1, 7, 10],   # a2
            ["*", 4, 7, 11],   # a1
            ["*", 11, 5, 12],  # m1
            ["*", 11, 6, 13],  # b1
            # u in 9 ops (8 private ancestors -> dom_gain(u) == 9, NEVER computes h_val or p1!)
            ["*", 3, 7, 14],   # q2 = sv2[3]*sv2[7]
            ["*", 14, 9, 15],  # q2*d2
            ["+", 15, 10, 16], # q1
            ["+", 16, 16, 17], # two_q1
            ["*", 17, 8, 18],  # two_p1
            ["+", 11, 11, 19], # two_a1
            ["+", 18, 19, 20], # two_p1 + two_a1 = 2*h_val
            ["+", 20, 12, 21], # 2*h_val + m1
            ["+", 21, 13, 22], # u = 2*h_val + m1 + b1
            # Readers R2, R1 reading u (4 ops -> deps(u) == 3, excl(u) == 0!)
            ["-", 13, 12, 23], # diff = b1 - m1
            ["+", 22, 23, 24], # u + diff = 2*r2
            ["/", 24, 0, 25],  # r2 = (u + diff) / 2
            ["-", 22, 25, 26], # r1 = u - r2
        ]
        assert len(prog2) == 19
        puzzle2 = _make_puzzle(
            "dc2_move5_starved_u",
            sv2,
            (d1, d2, a2, a1, m1, b1, u_val, r1_val, r2_val),
            value_limit=vl2,
        )
        assert verify_program(puzzle2, prog2).valid

        # Test WITHOUT Move 5 (--no-detach-flip, single-node DomCone ENABLED, PairDom off):
        opt_no_m5 = optimize_programs(
            [puzzle2], [prog2],
            engine="deep_cong_v2", sa_iters=0, time_per_puzzle=5.0, seed=42,
            extra_args=("--no-skip-tiny", "--no-pair-dom", "--no-detach-flip", "--no-cluster-ruin"),
        )[0]
        assert verify_program(puzzle2, opt_no_m5).valid
        # Single-node Post-Dominator Collapse CANNOT collapse u (V_safe(u) lacks R1 & R2) or r2 (lacks h_val)!
        assert len(opt_no_m5) >= 18, (
            f"Expected single-node DomCone to stall at >= 18 ops without Move 5, got {len(opt_no_m5)}: {opt_no_m5}"
        )

        # Test WITH Move 5 enabled:
        opt_with_m5 = optimize_programs(
            [puzzle2], [prog2],
            engine="deep_cong_v2", sa_iters=0, time_per_puzzle=6.0, seed=42,
            extra_args=("--no-skip-tiny", "--no-pair-dom", "--no-cluster-ruin"),
        )[0]
        res_m5 = verify_program(puzzle2, opt_with_m5)
        assert res_m5.valid, res_m5.error
        # Move 5 detaches {R1, R2}, rebuilds them first (6+1=7 ops), flips u=R1+R2 to the end (1 op) -> 14 ops!
        assert len(opt_with_m5) <= 14, (
            f"Expected Move 5 to collapse 19 -> <= 14 ops, got {len(opt_with_m5)}: {opt_with_m5}"
        )
        assert len(opt_with_m5) < len(opt_no_m5)


class TestStep2ShiftedFactorAnd1MR2:
    """Upgrade 1: Step-2 Shifted-Factorization Bridge (|q1 +- v| = m * q2) and 1M R2SmallSnap (2^29..2^31)."""

    def test_step2_shifted_factorization_bridge(self) -> None:
        """Step 1 congruence reduces T -> q1 (2^22 < q1 < 2^44), then Step-2 Shifted-Factorization
        Bridge factors |q1 - v2| = m * q2 (m in R1, NOT in V_avail; q2 in V_avail), strictly beating --no-step2-sf!
        """
        # Make m_r1 and q2 BOTH prime sums in R1 (NOT in V_avail and coprime to ALL V_avail!):
        #   d1 = 1009 * 1013 = 1,022,117
        #   v2 = 313 * 317   = 99,221
        #   m_r1 = d1 + 1019 = 1,023,136? Check primes:
        #     1,022,117 + 5006 -> use sv[0]=5006? Even simpler: pick sv so d1+sv[0] and v2+sv[1] are PRIME!
        #     1,022,117 + 5004 = 1,027,121? Check primality with quick helper!
        def _is_prime(n: int) -> bool:
            if n < 2:
                return False
            for k in range(2, int(n**0.5) + 1):
                if n % k == 0:
                    return False
            return True

        # Find exact even offsets so d1 + off0 (20-bit prime) and v2 + off1 (15-bit prime) are both prime!
        d1_base = 1009 * 1013  # 1,022,117
        v2_base = 101 * 103    # 10,403
        off0 = next(x for x in range(5000, 5200, 2) if _is_prime(d1_base + x))
        off1 = next(x for x in range(6000, 6200, 2) if _is_prime(v2_base + x))
        sv = (off0, off1, 1009, 1013, 1019, 1021, 101, 103)
        d1 = sv[2] * sv[3]
        n1 = d1 * sv[4]
        v1 = n1 * sv[5]
        v2 = sv[6] * sv[7]
        m_r1 = d1 + sv[0]  # 20-bit prime strictly in R1!
        q2 = v2 + sv[1]    # 15-bit prime strictly in R1!
        assert _is_prime(m_r1) and _is_prime(q2)
        q1 = m_r1 * q2 + v2  # ~35-bit number in (2^22 .. 2^44), |q1 - v2| = prime * prime!
        assert (1 << 22) < q1 < (1 << 44)
        t_val = q1 * d1 + v1
        assert 53 <= t_val.bit_length() <= 60
        vl = t_val + v1 + 10000

        prog: list[list[object]] = [
            ["*", 2, 3, 10],   # d1
            ["*", 10, 4, 11],  # n1
            ["*", 11, 5, 12],  # v1
            ["*", 6, 7, 13],   # v2
            ["/", 0, 0, 47],   # 1
        ]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=40)
        assert len(prog) >= 75

        puzzle = _make_puzzle("dc2_step2_sf_bridge", sv, (d1, v1, v2, t_val), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        # Isolate Step-1 2-op congruence -> Step-2 Shifted-Factorization Bridge!
        iso_args = (
            "--no-dom-collapse",
            "--no-detach-flip",
            "--no-linear-3term",
            "--no-mul-cong",
            "--no-shift-factor",
            "--no-r1-r1-leaf",
            "--no-res-bridge",
            "--no-r2-small",
            "--no-cluster-ruin",
        )
        opt_with = optimize_programs(
            [puzzle], [prog], engine="deep_cong_v2", sa_iters=0, time_per_puzzle=6.0, seed=42,
            extra_args=iso_args,
        )[0]
        res = verify_program(puzzle, opt_with)
        assert res.valid, res.error
        # 4 base ops + 4 (m_r1, q2, m_r1*q2, +v2) + 2 (q1*d1, +v1) = 10 ops (vs 75+ input)!
        assert len(opt_with) <= 10, f"Expected <= 10 ops via Step-2 SF Bridge, got {len(opt_with)}: {opt_with}"

        opt_without = optimize_programs(
            [puzzle], [prog], engine="deep_cong_v2", sa_iters=0, time_per_puzzle=3.0, seed=42,
            extra_args=("--no-step2-sf",) + iso_args,
        )[0]
        assert verify_program(puzzle, opt_without).valid
        assert len(opt_with) < len(opt_without), (
            f"Expected Step-2 SF Bridge ({len(opt_with)}) strictly better than --no-step2-sf ({len(opt_without)})"
        )

    def test_1m_r2_small_snap_29_to_31_bit_q3(self) -> None:
        """Double-size 1M R2SmallSnap caches 2^29..2^31-bit values (strictly > old 2^28 cap!)
        and catches a 30-bit Step-3 quotient q3 via R2SmallSnap, strictly beating --no-r2-small!
        """
        # Starting values: 3 small primes whose product is ~30 bits (~2^30 = 1.07e9)!
        # 1009 * 1013 * 1019 = 1,041,537,223 (~30 bits, strictly in (2^29 .. 2^31) and > 2^28!)
        # This is R2_small: r1 = 1009 * 1013 (1,022,117), q3 = r1 * 1019 = 1,041,537,223 (2 ops!)
        sv = (1009, 1013, 1019, 131, 137, 139, 149, 151)
        q3 = sv[0] * sv[1] * sv[2]   # 1,041,537,223 (30 bits: 2^29 < q3 < 2^31!)
        assert (1 << 29) < q3 < (1 << 31)
        assert q3 > (1 << 28)

        # Build a clean 3-step 2-op congruence chain down to q3 (so Step 3 terminates via R2SmallSnap!):
        #   d3 = sv[3] (131), d2 = sv[4] (137), d1 = sv[5] * sv[6] (20,711)
        #   q2 = q3 * d3 + sv[7]       (~1.36e11, 38 bits)
        #   q1 = q2 * d2 + sv[6]       (~1.87e13, 45 bits)
        #   T  = q1 * d1 + sv[5]       (~3.87e17, 59 bits!)
        d1 = sv[5] * sv[6]           # 20,711
        d2 = sv[4]                   # 137
        d3 = sv[3]                   # 131
        q2 = q3 * d3 + sv[7]
        q1 = q2 * d2 + sv[6]
        t_val = q1 * d1 + sv[5]
        assert 57 <= t_val.bit_length() <= 59
        vl = t_val + 100000

        prog: list[list[object]] = [
            ["*", 5, 6, 10],   # d1
            ["/", 0, 0, 47],   # 1
        ]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=40)
        assert len(prog) >= 80

        puzzle = _make_puzzle("dc2_r2_30bit_q3", sv, (d1, t_val), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        # Isolate 2-op congruence Steps 1-3 + R2SmallSnap (disable 3-term, mul-cong, SF, R1 op R1 leaf)
        iso_args = (
            "--no-dom-collapse",
            "--no-detach-flip",
            "--no-linear-3term",
            "--no-mul-cong",
            "--no-shift-factor",
            "--no-step2-sf",
            "--no-r1-r1-leaf",
            "--no-res-bridge",
            "--no-cluster-ruin",
        )
        opt_with = optimize_programs(
            [puzzle], [prog], engine="deep_cong_v2", sa_iters=0, time_per_puzzle=6.0, seed=42,
            extra_args=iso_args,
        )[0]
        res = verify_program(puzzle, opt_with)
        assert res.valid, res.error
        # 1 base op (d1) + 2 (q3 in R2SmallSnap) + 2 (q2) + 2 (q1) + 2 (T) = 9 ops (vs 80+ input)!
        assert len(opt_with) <= 9, f"Expected <= 9 ops via 30-bit R2SmallSnap, got {len(opt_with)}: {opt_with}"

        opt_without = optimize_programs(
            [puzzle], [prog], engine="deep_cong_v2", sa_iters=0, time_per_puzzle=3.0, seed=42,
            extra_args=("--no-r2-small",) + iso_args,
        )[0]
        assert verify_program(puzzle, opt_without).valid
        assert len(opt_with) < len(opt_without), (
            f"Expected 30-bit R2SmallSnap ({len(opt_with)}) strictly better than --no-r2-small ({len(opt_without)})"
        )


class TestCppDeepFreshConstructor:
    """Upgrade 3: Mode 1 (--mode fresh) Solver #12 cpp_deep_fresh Smooth-First + Shared-Trunk Constructor."""

    def test_registry_and_smooth_shared_trunk_near_multiple(self) -> None:
        assert "cpp_deep_fresh" in SOLVER_REGISTRY
        solver = get_solver("cpp_deep_fresh", seed=42, time_per_puzzle=6.0)
        assert isinstance(solver, CppDeepFreshSolver)
        assert solver.name == "cpp_deep_fresh"

        # Synthetic shared-like puzzle:
        #   - Huge smooth shared GCD G = 3^4 * 5^3 * 7^2 * 11 * 13 = 70,965,225 (~26 bits!)
        #   - 6 targets sharing G: G * {17, 19, 23, 29, 31, 37}
        #   - 4 smooth targets (< 1e6 factors)
        #   - 5 near-multiple anchor targets: T_j = q * T_i +- e (q in [3..400], |e| <= 1000)
        sv = (3, 5, 7, 11, 13, 17, 19, 23)
        g = (3**4) * (5**3) * (7**2) * 11 * 13
        gcd_targets = [g * m for m in (17, 19, 23, 29, 31, 37)]
        smooth_targets = [
            (3**5) * (7**4) * (13**2),
            (5**4) * (11**3) * (17**2),
            (7**5) * (13**3) * 19,
            (3**6) * (5**4) * (23**2),
        ]
        anchor_targets = [
            gcd_targets[0] * 17 + 19,
            gcd_targets[1] * 23 - 13,
            gcd_targets[2] * 37 + 11,
            smooth_targets[0] * 121 + 7,
            smooth_targets[1] * 64 - 5,
        ]
        all_targets = tuple(sorted(set(gcd_targets + smooth_targets + anchor_targets)))
        vl = max(all_targets) * 2 + 10000
        puzzle = _make_puzzle("df_shared_smooth_anchor", sv, all_targets, value_limit=vl)

        base_prog = BaselineSolver().solve(puzzle)
        assert verify_program(puzzle, base_prog).valid

        fresh_prog = solver.solve(puzzle)
        res = verify_program(puzzle, fresh_prog)
        assert res.valid, res.error
        peak = _measure_peak_live(puzzle, fresh_prog)
        # Huge savings vs baseline (< 25% of baseline ops, <= 52 ops for 15 big targets!) and low peak_live!
        assert len(fresh_prog) < len(base_prog) * 0.25, (
            f"Expected huge savings vs baseline ({len(base_prog)}), got {len(fresh_prog)}"
        )
        assert len(fresh_prog) <= 52, f"Expected <= 52 ops for 15 shared/smooth/anchor targets, got {len(fresh_prog)}"
        assert peak <= 36, f"Expected low peak_live <= 36 on shared/smooth puzzle, got {peak}"

        # Deterministic seed reproducibility for cpp_deep_fresh
        fresh_prog_b = CppDeepFreshSolver(seed=42, time_per_puzzle=6.0).solve(puzzle)
        assert fresh_prog == fresh_prog_b


class TestRobustnessAndCliIntegration:
    """Seed reproducibility, monotonicity, edge cases, 60-bit semiprime non-stall, and dual CLI tests."""

    def test_seed_reproducibility_and_strict_monotonicity(self) -> None:
        puzzles = [
            _make_puzzle("dc2_repro_1", (3, 5, 11), (1003, 1019, 2027, 3041, 5059, 7079), value_limit=100000),
            _make_puzzle("dc2_repro_2", (2, 7, 13, 19), (5003, 10007, 15013, 25031, 40063), value_limit=200000),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]

        run_a = optimize_programs(
            puzzles, in_progs, engine="deep_cong_v2", sa_iters=40, time_per_puzzle=4.0, seed=777,
        )
        run_b = optimize_programs(
            puzzles, in_progs, engine="deep_cong_v2", sa_iters=40, time_per_puzzle=4.0, seed=777,
        )
        assert run_a == run_b, "Same --seed must produce bit-for-bit identical output!"
        for p, old_p, new_p in zip(puzzles, in_progs, run_a):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) < len(old_p), f"Expected strict improvement on {p.id}"

        # Real practice monotonicity check
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        real_p = [practice["practice_0001"], practice["practice_0004"]]
        dc1_best = REPO_ROOT / "runs/20261219_120431_cpp_deep_cong/submission.csv"
        if dc1_best.exists():
            sub_map = load_submission_csv(dc1_best)
            real_in = [json.loads(sub_map[p.id]) for p in real_p]
        else:
            real_in = [base.solve(p) for p in real_p]

        opt = optimize_programs(
            real_p, real_in, engine="deep_cong_v2", sa_iters=30, time_per_puzzle=3.0, seed=42,
        )
        for p, old_p, new_p in zip(real_p, real_in, opt):
            r = verify_program(p, new_p)
            assert r.valid and len(new_p) <= len(old_p)

    def test_edge_cases_and_60bit_semiprime_non_stall_both_modes(self) -> None:
        p1 = 900_000_041
        p2 = 950_000_023
        semi60 = p1 * p2

        puzzles = [
            _make_puzzle("dc2_vl_eq_max", (5, 11), (12345, 98765, 999983), value_limit=999983),
            _make_puzzle("dc2_missing_one_single", (7,), (1,), value_limit=7),
            _make_puzzle("dc2_missing_one_multi", (13, 29), (1, 100, 10007), value_limit=10007),
            _make_puzzle("dc2_already_covered", (4, 15, 27), (4, 27), value_limit=27),
            _make_puzzle("dc2_tiny_bfs", (3, 7), (1, 17, 43, 120), value_limit=200),
            _make_puzzle("dc2_small_regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
            _make_puzzle("dc2_60bit_semiprime", (3, 7, 11, 19), (semi60,), value_limit=semi60),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]
        in_progs[3] = [["+", 0, 1, 3]]  # redundant op on already-covered puzzle
        for p, prog in zip(puzzles, in_progs):
            assert verify_program(p, prog).valid

        # Mode 2: optimize
        t0 = time.perf_counter()
        opt_progs = optimize_programs(
            puzzles, in_progs, engine="deep_cong_v2", sa_iters=30, time_per_puzzle=2.0, seed=42,
        )
        el_opt = time.perf_counter() - t0
        assert el_opt < 18.0, f"deep_cong_v2 optimize stalled ({el_opt:.2f}s)"
        for p, old_p, new_p in zip(puzzles, in_progs, opt_progs):
            res = verify_program(p, new_p)
            assert res.valid, f"opt {p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"opt {p.id} grew: {len(old_p)} -> {len(new_p)}"
        assert opt_progs[3] == []

        # Mode 1: fresh
        t1 = time.perf_counter()
        fresh_progs = CppDeepFreshSolver(seed=42, time_per_puzzle=2.0).solve_batch(puzzles)
        el_fresh = time.perf_counter() - t1
        assert el_fresh < 18.0, f"cpp_deep_fresh stalled ({el_fresh:.2f}s)"
        for p, new_p in zip(puzzles, fresh_progs):
            res = verify_program(p, new_p)
            assert res.valid, f"fresh {p.id} invalid: {res.error}"
        assert fresh_progs[3] == []
        assert len(fresh_progs[1]) == 1  # 7/7 = 1

    def test_cli_both_cpp_deep_fresh_and_engine_deep_cong_v2(self, tmp_path: Path) -> None:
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

        # 1. CLI test for Solver #12: src.run_exp --solver cpp_deep_fresh
        runs_dir_fresh = tmp_path / "runs_fresh"
        out_fresh = tmp_path / "fresh_sub.csv"
        rc_fresh = run_exp_main([
            "--solver", "cpp_deep_fresh",
            "--puzzles", str(puzzles_csv),
            "--out", str(out_fresh),
            "--runs-dir", str(runs_dir_fresh),
        ])
        assert rc_fresh == 0
        rep_fresh = verify_submission_csv(puzzles_csv, out_fresh)
        assert rep_fresh.valid

        # 2. CLI test for --engine deep_cong_v2 in src.optimize_sub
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
            "--engine", "deep_cong_v2",
            "--sa-iters", "30",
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
        assert lines[0]["solver"] == "cpp_deep_cong_v2"
        assert lines[0]["seed"] == 91
        assert lines[0]["params"]["engine"] == "deep_cong_v2"
        assert lines[0]["params"]["sa_iters"] == 30
        assert "per_family" in lines[0]
        assert "remat_wins" in lines[0]
        assert "anchor_wins" in lines[0]
        assert "archived_basins" in lines[0]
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


class TestDagSchedulerV2TopKAndBasinsExport:
    """Upgraded deep_cong_v2 proofs:
    1. 48-reg anchor + <=4-clone remat compilation on a peak_live==51 barrier DAG.
    2. Register-pressure-aware Top-K candidate ranking & trial compilation (live/local vs dead-before-peak).
    3. --export-basins JSONL schema & Super CP-SAT --extra-basins / --auto-runs compatibility + 0 warnings.
    """

    def test_v2_48reg_anchor_and_multiclone_remat_compilation_proof(self) -> None:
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
        # Pin all 4 starting values AFTER the barrier via 1-op targets z2..z5 (cannot be reassociated!)
        z = vals[47]
        z_pins = []
        for r_sv in range(4):
            prog.append(["+", 47, r_sv, 4 + r_sv])
            z_pins.append(z + sv[r_sv])

        # Post-barrier target T = (z * w2 + w3) * w1 + w3 (4 DAG ops in 2-step linear congruence!)
        # Because z is post-barrier, {s0..s3} are pinned post-barrier by z_pins, and {w1, w2, w3} all died
        # pre-barrier, deduplicated DAG has exact mathematical cutwidth == 51!
        # With 3-clone remat of {w1, w2, w3} from always-live {s0..s3}, compiles to 4 + 3 = 7 ops!
        q1 = z * w2 + w3
        t_val = q1 * w1 + w3
        assert t_val.bit_length() <= 58

        # Bloated post-barrier binary chain for T (uses only regs 8, 9 -> peak_live == 48)
        prog.append(["/", 0, 0, 8])  # r8 = 1
        _append_binary_chain(prog, t_val, reg_one=8, reg_acc=9)
        in_len = len(prog)
        vl = t_val + w3 + 1_000_000
        puzzle = _make_puzzle(
            "dc2_v2_48reg_remat_51live",
            sv,
            (z, *z_pins, t_val),
            value_limit=vl,
        )
        assert verify_program(puzzle, prog).valid

        iso_args = ("--no-dom-collapse", "--no-detach-flip", "--no-unpin", "--no-cluster-ruin")
        stats_with: dict[str, Any] = {}
        opt_with = optimize_programs(
            [puzzle],
            [prog],
            engine="deep_cong_v2",
            sa_iters=0,
            time_per_puzzle=6.0,
            seed=42,
            extra_args=iso_args,
            stats_out=stats_with,
        )[0]
        vr_with = verify_program(puzzle, opt_with)
        assert vr_with.valid, vr_with.error
        assert vr_with.instruction_count <= in_len - 45, (
            f"Expected upgraded dag_scheduler v2 remat to save >= 45 ops "
            f"({in_len} -> <= {in_len - 45}), got {vr_with.instruction_count} (stats={stats_with})"
        )
        assert (stats_with.get("remat_wins", 0) >= 1 or stats_with.get("anchor_wins", 0) >= 1), (
            f"Expected remat_wins >= 1 or anchor_wins >= 1, got {stats_with}"
        )

        # Ablation: with --no-remat, remat_wins must be 0 and upgraded remat compiler must not be worse
        stats_no: dict[str, Any] = {}
        opt_no = optimize_programs(
            [puzzle],
            [prog],
            engine="deep_cong_v2",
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
        #           with b_P = 2*g_P > g_P and b_Q = 2*g_Q > g_Q so unranked descending-divisor scan hits BAD first!
        #   - GOOD: (g_U * g_Q + g_V) * g_P + z  (post-barrier live/local nodes -> dead_before_peak_pulls == 0, peak == 48!)
        # Exact identity: ((4*b_U) * (b_Q/2) + (2*b_V)) * (b_P/2) + z == (b_U * b_Q + b_V) * b_P + z!
        s0, s1, s2, s3 = 101, 137, 251, 389
        sv = (s0, s1, s2, s3)
        prog: list[list[object]] = []
        vals: dict[int, int] = {0: s0, 1: s1, 2: s2, 3: s3}

        # Pre-barrier dead-before-peak multi-op nodes (none 1-op rematerializable from sv!)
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

        # Bloated 10-op post-barrier exclusive leaf for T (peak_live == 48)
        prog.extend([
            ["/", 0, 0, 15],       # 1
            ["+", 11, 15, 16],     # g_U + 1
            ["*", 16, 7, 17],      # (g_U + 1) * g_Q
            ["-", 17, 7, 18],      # g_U * g_Q
            ["+", 18, 14, 19],     # g_U * g_Q + g_V
            ["+", 19, 15, 20],     # q1 + 1
            ["*", 20, 5, 21],      # (q1 + 1) * g_P
            ["-", 21, 5, 22],      # q1 * g_P
            ["+", 22, 47, 23],     # T (Wait: make it 10 ops cleanly with +1 / -1)
            ["+", 23, 15, 24],     # T + 1
            ["-", 24, 15, 25],     # T (11 ops!)
        ])
        in_len = len(prog)
        vl = t_val + g_P + 1_000_000
        puzzle = _make_puzzle(
            "dc2_v2_topk_pressure_proof",
            sv,
            (z, z2, g_P, g_Q, g_U, g_V, t_val),
            value_limit=vl,
        )
        assert verify_program(puzzle, prog).valid

        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="deep_cong_v2",
            sa_iters=0,
            time_per_puzzle=6.0,
            seed=42,
            extra_args=(
                "--no-remat",
                "--no-dom-collapse",
                "--no-detach-flip",
                "--no-unpin",
                "--no-cluster-ruin",
            ),
        )[0]
        vr = verify_program(puzzle, opt)
        assert vr.valid, vr.error
        # Even with --no-remat, register-aware Top-K picks GOOD live/local (11 -> 4 ops, -7 ops!)
        assert vr.instruction_count <= in_len - 5, (
            f"Expected register-aware Top-K to select live/local candidate "
            f"({in_len} -> <= {in_len - 5}), got {vr.instruction_count}"
        )

    def test_v2_export_basins_cpsat_compatibility_and_auto_discovery(self, tmp_path: Path) -> None:
        practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")[:3]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in practice]
        arch_path = tmp_path / "basins_deep_cong_v2_test.jsonl"
        stats: dict[str, Any] = {}

        opt_progs = optimize_programs(
            practice,
            in_progs,
            engine="deep_cong_v2",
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
        valid_tags = {"dc2_dom", "dc2_detach", "dc2_leaf", "dc2_cluster", "dc2_unpin", "dc2_sa"}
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

        # Verify CP-SAT load_basins_archive_jsonl loads cleanly
        loaded = load_basins_archive_jsonl(arch_path, puz_by_id)
        assert sum(len(v) for v in loaded.values()) == total_basins

        # Verify Super CP-SAT --extra-basins and --auto-runs discover & splice deep_cong_v2 basins!
        p_sp = _make_puzzle("scored_0001", (2, 3, 5), (30,), value_limit=100)
        puzzles_csv = tmp_path / "puzzles_cpsat.csv"
        with puzzles_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
            w.writerow([p_sp.id, json.dumps(list(p_sp.starting_values)), json.dumps(list(p_sp.targets)), p_sp.value_limit, p_sp.registers])

        inc_csv = tmp_path / "inc.csv"
        bloated = [["+", 0, 1, 3], ["*", 3, 2, 4], ["+", 4, 2, 5]]  # 3 ops
        write_submission_csv_atomic(inc_csv, [p_sp.id], {p_sp.id: serialize_program(bloated)}, puzzles_csv=puzzles_csv)

        runs_dir = tmp_path / "runs_cpsat"
        dc2_dir = runs_dir / "20261225_100000_cpp_deep_cong_v2"
        dc2_dir.mkdir(parents=True)
        dc2_arch = dc2_dir / "basins_archive.jsonl"
        dc2_arch.write_text(
            json.dumps({
                "id": p_sp.id,
                "basins": [{"tag": "dc2_dom", "ops": 2, "half_step": 1, "ft_step": 1, "program": [["*", 0, 1, 3], ["*", 3, 2, 4]]}],
            }) + "\n",
            encoding="utf-8",
        )
        discovered = discover_auto_basins([p_sp], runs_dir=runs_dir, max_archives=12)
        assert dc2_arch.resolve() in {p.resolve() for p in discovered}

        out_csv = tmp_path / "cpsat_out.csv"
        rc = recombine_main([
            "--puzzles", str(puzzles_csv),
            "--inputs", str(inc_csv),
            "--extra-basins", str(dc2_arch),
            "--output", str(out_csv),
            "--runs-dir", str(runs_dir),
            "--workers", "1",
            "--time-per-puzzle", "3.0",
        ])
        assert rc == 0
        rep = verify_submission_csv(puzzles_csv, out_csv)
        assert rep.valid
        assert rep.total_instructions == 2

    def test_v2_zero_compiler_warnings_deep_cong_v2(self) -> None:
        src = REPO_ROOT / "src/cpp/deep_cong_v2.cpp"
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
        assert proc.stderr.strip() == "", f"Compiler warnings in deep_cong_v2.cpp:\n{proc.stderr}"
