"""Unit and integration tests for GB-Scale Massive-MITM + Joint Fan=2..4 Cluster Ruin Engine (cpp_massive_mitm_gb)."""

from __future__ import annotations

import csv
import json
import subprocess
import time
from pathlib import Path

from src.optimize_sub import (
    MASSIVE_MITM_GB_BINARY_PATH,
    _build_subprocess_env,
    main as optimize_sub_main,
    optimize_programs,
)
from src.recombine_cpsat import load_basins_archive_jsonl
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


def _run_roundtrip_info(
    puzzle: Puzzle,
    prog: list[list[object]],
    extra_args: tuple[str, ...] = (),
) -> dict:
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
        [str(MASSIVE_MITM_GB_BINARY_PATH), "--test-roundtrip", "--seed", "42", *extra_args],
        input=payload + "\n",
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=_build_subprocess_env(),
        timeout=30.0,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def _build_pinned_48reg_barrier_dag(
    sv: tuple[int, ...],
) -> tuple[list[list[object]], list[int]]:
    """Build a mathematically guaranteed peak_live == 48 barrier program where all 8 sv remain
    unmodified in regs 0..7 at the end of P_base (so all 8 sv are guaranteed present in V_45!).
    """
    assert len(sv) == 8
    prog: list[list[object]] = []
    targets: list[int] = []

    u_straddle = sv[0] + sv[1]
    prog.append(["+", 0, 1, 46])

    wall_vals: list[int] = []
    for k in range(38):
        reg_d = 8 + k
        if k == 0:
            val = sv[2] + sv[3]
            prog.append(["+", 2, 3, reg_d])
        else:
            s_idx = (k + 2) % 8
            val = wall_vals[-1] + sv[s_idx]
            prog.append(["+", reg_d - 1, s_idx, reg_d])
        wall_vals.append(val)

    b_val = u_straddle + wall_vals[0]
    prog.append(["+", 46, 8, 47])
    for k in range(1, 38):
        b_val += wall_vals[k]
        prog.append(["+", 47, 8 + k, 47])

    for k in range(38):
        reg_k = 8 + k
        prog.append(["+", 47, reg_k, reg_k])
        targets.append(b_val + wall_vals[k])

    for j in range(8):
        prog.append(["+", 47, j, 8 + j])
        targets.append(b_val + sv[j])

    prog.append(["+", 47, 46, 46])
    targets.append(b_val + u_straddle)

    return prog, targets


class TestR3R4ReconstructionAndSafety:
    """Test 1: Exact R_3 / R_4 packed 13-byte reconstruction & __int128 tight value_limit safety."""

    def test_exact_r4_reconstruction_and_tight_value_limit(self) -> None:
        sv = (131, 137, 139, 149, 257, 263, 269, 271)
        # Construct targets requiring 4-op R_4 (+, -, *, reverse-sub) and 5-op R_4 op V_45 under tight vl!
        r3_a = ((sv[4] * sv[5]) * sv[6]) * sv[7]          # 33b, R_3
        r4_mul = r3_a * sv[3]                              # 40b, R_4 (*)
        r4_sub = r4_mul - sv[0]                            # 40b, R_4 - V_45 (5 ops)
        r4_add_big = r3_a * sv[2] + sv[1]                  # 40b, R_4 + V_45 (5 ops)
        # Also a 57-bit target near tight value_limit to stress __int128 overflow checks
        r3_b = ((sv[0] * sv[1]) * sv[2]) * sv[3]           # 29b, R_3
        t_57b = r3_a * r3_b - sv[6]                        # 61b? Let's check exact bitlen: 33+29=61b -> keep <= 59b
        r3_c = ((sv[0] * sv[1]) * sv[2]) + sv[3]           # 22b, R_3
        t_55b = r3_a * r3_c                                # 55b, exact 7-op R_3 * R_3

        targets = (r4_sub, r4_add_big, t_55b)
        vl = max(targets) + 50  # Tight value_limit!
        prog: list[list[object]] = [["/", 0, 0, 47]]
        for idx, tv in enumerate(targets):
            _append_binary_chain(prog, tv, reg_one=47, reg_acc=40 + idx)

        puzzle = _make_puzzle("mmgb_r4_exact_vl", sv, targets, value_limit=vl)
        assert verify_program(puzzle, prog).valid

        stats: dict = {}
        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="massive_mitm_gb",
            rounds=1,
            r2_cap=100000,
            r3_cap=200000,
            r4_cap=500000,
            max_ram_gb=1.0,
            time_per_puzzle=6.0,
            seed=42,
            extra_args=("--no-engine1", "--no-beam", "--no-cluster-ruin"),
            stats_out=stats,
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        # 5 + 5 + 7 = 17 ops max (often even fewer with CSE!) vs 180+ binary chain!
        assert len(opt) <= 18, f"Expected <= 18 ops via exact R3/R4 reconstruction, got {len(opt)}"
        assert stats["r3_entries"] > 0
        assert stats["r4_entries"] > 0


class TestMemorySafetyGuard:
    """Test 2: Hard --max-ram-gb auto-scaling guard under tiny RAM ceiling."""

    def test_tiny_max_ram_gb_auto_scales_caps_safely(self) -> None:
        sv = (13, 19, 29, 37, 53, 71)
        t1 = (sv[0] * sv[1] + sv[2]) * (sv[3] * sv[4] - sv[5])
        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, t1, reg_one=47, reg_acc=46)
        puzzle = _make_puzzle("mmgb_ram_guard", sv, (t1,), value_limit=t1 * 2)
        assert verify_program(puzzle, prog).valid

        # Request giant caps (64M R3, 220M R4) but enforce tiny 0.12 GB ceiling!
        rt = _run_roundtrip_info(
            puzzle,
            prog,
            extra_args=("--max-ram-gb", "0.12", "--r3-cap", "64000000", "--r4-cap", "220000000"),
        )
        assert rt["valid"]
        assert rt["eff_r3_cap"] < 64000000, f"Expected eff_r3_cap auto-scaled down, got {rt['eff_r3_cap']}"
        assert rt["eff_r4_cap"] < 220000000, f"Expected eff_r4_cap auto-scaled down, got {rt['eff_r4_cap']}"
        # Must strictly respect the memory ceiling: 12*r3 + 13*r4 <= 0.12 GiB
        est_bytes = rt["eff_r3_cap"] * 12 + rt["eff_r4_cap"] * 13
        assert est_bytes < int(0.12 * 1024**3), f"Estimated table bytes {est_bytes} exceeded 0.12 GiB!"

        # Also run full optimize_programs under the tight 0.12 GB guard without crashing!
        stats: dict = {}
        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="massive_mitm_gb",
            rounds=1,
            r2_cap=24000000,
            r3_cap=64000000,
            r4_cap=220000000,
            max_ram_gb=0.12,
            time_per_puzzle=4.0,
            seed=42,
            stats_out=stats,
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) < len(prog)
        assert stats["peak_ram_mb"] < 512.0


class TestR4HitAblationProof:
    """Test 3: Stratified R_4 hit proof strictly beating --no-r4 ablation."""

    def test_r4_hit_strictly_beats_no_r4_ablation(self) -> None:
        # 8 starting values -> R_3 (~50K) and R_4 (~500K) fit losslessly under fast pytest caps!
        # r4_prime = (((257*263) + 269) * 271) + 139 = 18,390,199 is PRIME (25-bit, strictly 4 ops in R_4!).
        # r1_val = 131 * 137 = 17,947 (1 op in R_1!).
        # Target = r4_prime * r1_val = 330,048,901,453 (39-bit):
        #   - WITH R_4: exact 6-op hit via R_4 * R_1 (mmgb_wins["r4_hit"] >= 1)!
        #   - WITHOUT R_4 (--no-r4): r4_prime is prime and not in R_3, so R_3*R_3 cannot factor it!
        sv = (131, 137, 139, 149, 257, 263, 269, 271)
        r4_prime = (((sv[4] * sv[5]) + sv[6]) * sv[7]) + sv[2]
        assert r4_prime == 18_390_199
        r1_val = sv[0] * sv[1]
        t_r4 = r4_prime * r1_val
        assert 38 <= t_r4.bit_length() <= 40

        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, t_r4, reg_one=47, reg_acc=46)
        vl = t_r4 * 2 + 10000
        puzzle = _make_puzzle(
            "mmgb_r4_ablation",
            sv,
            (t_r4,),
            value_limit=vl,
            registers=48,
        )
        assert verify_program(puzzle, prog).valid

        stats_r4: dict = {}
        opt_r4 = optimize_programs(
            [puzzle],
            [prog],
            engine="massive_mitm_gb",
            rounds=0,
            r2_cap=100000,
            r3_cap=200000,
            r4_cap=1000000,
            max_ram_gb=1.0,
            time_per_puzzle=6.0,
            seed=42,
            no_r4=False,
            no_cluster_ruin=True,
            extra_args=("--no-engine1", "--no-beam"),
            stats_out=stats_r4,
        )[0]

        stats_no_r4: dict = {}
        opt_no_r4 = optimize_programs(
            [puzzle],
            [prog],
            engine="massive_mitm_gb",
            rounds=0,
            r2_cap=100000,
            r3_cap=200000,
            r4_cap=1000000,
            max_ram_gb=1.0,
            time_per_puzzle=6.0,
            seed=42,
            no_r4=True,
            no_cluster_ruin=True,
            extra_args=("--no-engine1", "--no-beam"),
            stats_out=stats_no_r4,
        )[0]

        res_r4 = verify_program(puzzle, opt_r4)
        res_no = verify_program(puzzle, opt_no_r4)
        assert res_r4.valid, res_r4.error
        assert res_no.valid, res_no.error
        assert len(opt_r4) <= 6, f"Expected R_4 * R_1 in <= 6 ops, got {len(opt_r4)}: {opt_r4}"
        assert len(opt_r4) < len(opt_no_r4), (
            f"Expected default R_4 ({len(opt_r4)}) to strictly beat --no-r4 ({len(opt_no_r4)})!"
        )
        assert stats_r4["mmgb_wins"]["r4_hit"] >= 1
        assert stats_no_r4["r4_entries"] == 0


class TestJointFan2ClusterRuinProof:
    """Test 4: Joint fan=2 Cluster Ruin strictly beating --no-cluster-ruin ablation."""

    def test_joint_fan2_cluster_ruin_beats_no_cluster_ruin(self) -> None:
        # Both T1 and T2 share a bloated 15-op fan=2 dead-weight chain H!
        # Individually, excl(T1) == 1 and excl(T2) == 1 -> single-target leaf ruin CANNOT touch H!
        # Joint fan=2 cluster ruin drops {T1, T2} together (freeing 17 ops!) and rebuilds in 4 ops!
        sv = (131, 137, 139, 149, 257, 263)
        h_val = sv[0] * sv[1] + sv[4]  # 18,204 (truly 2 ops!)
        t1 = h_val + sv[2]             # 1 op from h_val
        t2 = h_val + sv[3]             # 1 op from h_val
        vl = t2 * 4 + 1000

        # Build bloated binary chain for h_val into reg 40, then derive T1 & T2 from reg 40!
        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, h_val, reg_one=47, reg_acc=40)
        prog.append(["+", 40, 2, 41])  # T1 (excl == 1!)
        prog.append(["+", 40, 3, 42])  # T2 (excl == 1!)
        assert len(prog) >= 18

        puzzle = _make_puzzle("mmgb_fan2_cluster", sv, (t1, t2), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        # Ablation: --no-cluster-ruin (with rounds=1 & --no-core-1exit so only single-leaf Round 0 runs!)
        opt_no_cl = optimize_programs(
            [puzzle],
            [prog],
            engine="massive_mitm_gb",
            rounds=1,
            r2_cap=100000,
            r3_cap=200000,
            r4_cap=200000,
            max_ram_gb=1.0,
            time_per_puzzle=5.0,
            seed=42,
            no_cluster_ruin=True,
            no_core_1exit=True,
            stats_out={},
        )[0]

        # Joint fan=2 Cluster Ruin + Hub Injection enabled (isolated from core_1exit)!
        stats_cl: dict = {}
        opt_cl = optimize_programs(
            [puzzle],
            [prog],
            engine="massive_mitm_gb",
            rounds=2,
            r2_cap=100000,
            r3_cap=200000,
            r4_cap=200000,
            max_ram_gb=1.0,
            time_per_puzzle=5.0,
            seed=42,
            no_cluster_ruin=False,
            no_core_1exit=True,
            stats_out=stats_cl,
        )[0]

        res_no = verify_program(puzzle, opt_no_cl)
        res_cl = verify_program(puzzle, opt_cl)
        assert res_no.valid, res_no.error
        assert res_cl.valid, res_cl.error
        assert len(opt_no_cl) >= len(prog) - 2, (
            f"Single-target leaf ruin should not break fan=2 dead weight, got {len(opt_no_cl)} vs {len(prog)}"
        )
        assert len(opt_cl) <= 5, f"Expected Joint fan=2 Cluster Ruin <= 5 ops, got {len(opt_cl)}: {opt_cl}"
        assert len(opt_cl) <= len(opt_no_cl) - 10
        assert (stats_cl["mmgb_wins"]["cluster_fan2"] + stats_cl["mmgb_wins"]["hub_inject"]) >= 1


class TestSchedulerV2BasinsReproAndCli:
    """Test 5: 48-reg anchor + <= 4-clone remat, --export-basins CP-SAT compat, repro, CLI & 0 warnings."""

    def test_48reg_remat_compilation_on_live49_barrier(self) -> None:
        # Construct a valid 48-reg program whose lifted SSA DAG has a peak_live == 49 barrier
        # because a 1-op node w = sv[0] + sv[1] is used early and again after a 48-live wall!
        sv = (13, 17, 19, 23, 29, 31, 37, 41)
        prog: list[list[object]] = []
        targets: list[int] = []

        # Early use of w = sv[0] + sv[1] (so SSA lifting merges early w & late w -> live 49!)
        w_val = sv[0] + sv[1]
        prog.append(["+", 0, 1, 46])
        early_t = w_val + sv[2]
        prog.append(["+", 46, 2, 46])
        targets.append(early_t)

        # Build 38 wall nodes in regs 8..45 (with sv in 0..7 -> 46 live)
        wall_vals: list[int] = []
        for k in range(38):
            reg_d = 8 + k
            if k == 0:
                val = sv[3] + sv[4]
                prog.append(["+", 3, 4, reg_d])
            else:
                s_idx = (k + 3) % 8
                val = wall_vals[-1] + sv[s_idx]
                prog.append(["+", reg_d - 1, s_idx, reg_d])
            wall_vals.append(val)

        # Extra live straddle u2 in reg 46 (47 live) and barrier B in reg 47 (48 live!)
        u2_val = sv[5] + sv[6]
        prog.append(["+", 5, 6, 46])
        b_val = u2_val + wall_vals[0]
        prog.append(["+", 46, 8, 47])
        for k in range(1, 38):
            b_val += wall_vals[k]
            prog.append(["+", 47, 8 + k, 47])

        # Consume wall, sv, u2
        for k in range(38):
            prog.append(["+", 47, 8 + k, 8 + k])
            targets.append(b_val + wall_vals[k])
        for j in range(8):
            prog.append(["+", 47, j, 8 + j])
            targets.append(b_val + sv[j])
        prog.append(["+", 47, 46, 46])
        targets.append(b_val + u2_val)

        # Rematerialize w = sv[0] + sv[1] AFTER the barrier and use it!
        prog.append(["+", 0, 1, 45])
        prog.append(["+", 47, 45, 45])
        targets.append(b_val + w_val)

        puzzle = _make_puzzle(
            "mmgb_remat_live49",
            sv,
            tuple(targets),
            value_limit=max(targets) * 4 + 1000,
            registers=48,
        )
        assert verify_program(puzzle, prog).valid

        rt = _run_roundtrip_info(puzzle, prog)
        assert rt["valid"], f"dag_scheduler v2 failed on live-49 remat barrier: {rt}"
        assert verify_program(puzzle, rt["program"]).valid
        # Either anchor/Stage 2.6 squeezed it to <= 48 without spill OR <= 4-clone remat broke live-49!
        assert not rt["used_spill"], f"Expected 0-spill compile via anchor/remat, got {rt}"
        assert len(rt["program"]) <= len(prog)

    def test_export_basins_cpsat_compatibility_repro_and_cli_logging(self, tmp_path: Path) -> None:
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

        # Seed reproducibility & strict monotonicity check (generous time budget to avoid wall-clock jitter)
        sv_r = (311, 313, 1009, 1013, 2003, 2011)
        t1 = (sv_r[0] * sv_r[1] + sv_r[2]) * (sv_r[3] * sv_r[4] - sv_r[5])
        t2 = (sv_r[0] * sv_r[2] + sv_r[3]) * (sv_r[1] * sv_r[5] + sv_r[4])
        repro_puzzles = [
            _make_puzzle("mmgb_repro_1", sv_r, (t1, t1 + sv_r[0], t2), value_limit=max(t1, t2) * 2),
        ]
        in_progs = [base.solve(p) for p in repro_puzzles]
        run_a = optimize_programs(
            repro_puzzles,
            in_progs,
            engine="massive_mitm_gb",
            rounds=2,
            r2_cap=150000,
            r3_cap=200000,
            r4_cap=400000,
            max_ram_gb=1.0,
            time_per_puzzle=10.0,
            seed=777,
        )
        run_b = optimize_programs(
            repro_puzzles,
            in_progs,
            engine="massive_mitm_gb",
            rounds=2,
            r2_cap=150000,
            r3_cap=200000,
            r4_cap=400000,
            max_ram_gb=1.0,
            time_per_puzzle=10.0,
            seed=777,
        )
        assert run_a == run_b, "Same --seed must produce bit-for-bit identical output!"
        for p, old_p, new_p in zip(repro_puzzles, in_progs, run_a):
            vr = verify_program(p, new_p)
            assert vr.valid and len(new_p) < len(old_p)

        # Full CLI --engine massive_mitm_gb + --export-basins + runs/history.jsonl verification
        runs_dir = tmp_path / "runs"
        out_csv = tmp_path / "out_sub.csv"
        basins_jsonl = tmp_path / "mmgb_basins.jsonl"

        rc = optimize_sub_main([
            "--input", str(input_csv),
            "--puzzles", str(puzzles_csv),
            "--engine", "massive_mitm_gb",
            "--rounds", "2",
            "--max-ram-gb", "1.0",
            "--r2-cap", "150000",
            "--r3-cap", "200000",
            "--r4-cap", "400000",
            "--export-basins", str(basins_jsonl),
            "--seed", "91",
            "--time-per-puzzle", "3.0",
            "--out", str(out_csv),
            "--runs-dir", str(runs_dir),
            "--best", str(best_csv),
            "--merge",
        ])
        assert rc == 0

        rep_out = verify_submission_csv(puzzles_csv, out_csv)
        rep_best = verify_submission_csv(puzzles_csv, best_csv)
        rep_in = verify_submission_csv(puzzles_csv, input_csv)
        assert rep_out.valid and rep_best.valid
        assert rep_out.total_instructions < rep_in.total_instructions
        assert rep_best.total_instructions == rep_out.total_instructions

        # Verify --export-basins JSONL schema compatibility with src/recombine_cpsat.py!
        assert basins_jsonl.exists()
        puzzle_by_id = {p.id: p for p in practice}
        loaded_basins = load_basins_archive_jsonl(basins_jsonl, puzzle_by_id)
        for pid, progs in loaded_basins.items():
            for pr in progs:
                assert verify_program(puzzle_by_id[pid], pr).valid
        raw_lines = [json.loads(ln) for ln in basins_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(raw_lines) == len(practice)
        for rec in raw_lines:
            assert "id" in rec and isinstance(rec["basins"], list)
            for b in rec["basins"]:
                assert {"tag", "ops", "half_step", "ft_step", "program"} <= set(b.keys())

        # Verify runs/history.jsonl logging
        history_path = runs_dir / "history.jsonl"
        assert history_path.exists()
        hlines = [json.loads(ln) for ln in history_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(hlines) == 1
        h0 = hlines[0]
        assert h0["solver"] == "cpp_massive_mitm_gb"
        assert h0["seed"] == 91
        assert h0["params"]["engine"] == "massive_mitm_gb"
        assert h0["params"]["max_ram_gb"] == 1.0
        assert h0["params"]["r3_cap"] == 200000
        assert h0["params"]["r4_cap"] == 400000
        assert set(h0["mmgb_wins"].keys()) == {
            "leaf_r3", "r4_hit", "cluster_fan2", "hub_inject", "anchor_or_remat",
            "core_1exit", "bal_r2r2",
        }
        assert "peak_ram_mb" in h0 and h0["peak_ram_mb"] > 0.0
        assert "r3_entries" in h0 and "r4_entries" in h0 and "archived_basins" in h0
        assert "per_family" in h0

    def test_edge_cases_and_60bit_semiprime_non_stall(self) -> None:
        semi60 = 900_000_041 * 950_000_023
        puzzles = [
            _make_puzzle("mmgb_vl_eq_max", (5, 11), (12345, 98765, 999983), value_limit=999983),
            _make_puzzle("mmgb_missing_one", (7,), (1,), value_limit=7),
            _make_puzzle("mmgb_already_cov", (4, 15, 27), (4, 27), value_limit=27),
            _make_puzzle("mmgb_small_regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
            _make_puzzle("mmgb_60bit_semi", (3, 7, 11, 19), (semi60,), value_limit=semi60),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]
        in_progs[2] = [["+", 0, 1, 3]]
        for p, prog in zip(puzzles, in_progs):
            assert verify_program(p, prog).valid

        t0 = time.perf_counter()
        opt_progs = optimize_programs(
            puzzles,
            in_progs,
            engine="massive_mitm_gb",
            rounds=2,
            r2_cap=100000,
            r3_cap=200000,
            r4_cap=400000,
            max_ram_gb=1.0,
            time_per_puzzle=2.0,
            seed=42,
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 15.0, f"massive_mitm_gb stalled on edge cases ({elapsed:.2f}s)"
        for p, old_p, new_p in zip(puzzles, in_progs, opt_progs):
            vr = verify_program(p, new_p)
            assert vr.valid and len(new_p) <= len(old_p)
        assert opt_progs[2] == []

    def test_zero_compiler_warnings(self, tmp_path: Path) -> None:
        tmp_obj = tmp_path / "massive_mitm_gb_warncheck.o"
        proc = subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-fopenmp",
                "-Wall",
                "-Wextra",
                "-c",
                str(REPO_ROOT / "src" / "cpp" / "massive_mitm_gb.cpp"),
                "-o",
                str(tmp_obj),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=_build_subprocess_env(),
            timeout=120.0,
            check=False,
        )
        assert proc.returncode == 0, f"Compilation failed:\n{proc.stderr}"
        assert proc.stderr.strip() == "", f"Expected 0 compiler warnings, got:\n{proc.stderr}"


class TestSuperClusterV2Upgrades:
    """Super-Cluster v2 proofs: --no-r4 E1_R3 decoupling, 2-op new-node bridge, algebraic-affinity + 2-op hub."""

    def test_no_r4_keeps_engine1_r3_active_and_low_ram(self) -> None:
        # Target = e1_r3_a * e1_r3_b (exact 7-op E1_R3 * E1_R3).
        # With --no-r4 --no-engine2 --no-beam --no-cluster-ruin, ONLY decoupled Engine 1 R_3 can solve it!
        sv = (131, 137, 139, 149, 257, 263)
        e1_r3_a = ((sv[0] * sv[1]) + sv[2]) * sv[3]  # 3 ops (E1_R3)
        e1_r3_b = ((sv[4] * sv[5]) - sv[0]) + sv[1]  # 3 ops (E1_R3)
        t_val = e1_r3_a * e1_r3_b                    # 7 ops (E1_R3 * E1_R3)
        vl = t_val * 2 + 1000

        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=46)
        puzzle = _make_puzzle("mmgb_v2_no_r4_e1_r3", sv, (t_val,), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        stats: dict = {}
        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="massive_mitm_gb",
            rounds=0,
            r2_cap=100000,
            r3_cap=200000,
            r4_cap=200000,
            max_ram_gb=1.0,
            time_per_puzzle=6.0,
            seed=42,
            no_r4=True,
            no_cluster_ruin=True,
            extra_args=("--no-engine2", "--no-beam"),
            stats_out=stats,
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert stats["r4_entries"] == 0, f"Expected r4_entries == 0 under --no-r4, got {stats['r4_entries']}"
        assert stats["e1_r3_entries"] > 0, f"Expected Engine 1 R_3 active under --no-r4, got {stats}"
        assert stats["peak_ram_mb"] < 750.0, f"Expected RAM-lean < 750 MB, got {stats['peak_ram_mb']}"
        assert len(opt) <= 7, f"Expected decoupled E1_R3 * E1_R3 in <= 7 ops, got {len(opt)}: {opt}"
        assert stats["mmgb_wins"]["leaf_r3"] >= 1

    def test_2op_new_node_bridge_cluster_rebuild(self) -> None:
        # T_0 = sv[4]*sv[5] + sv[6] (2 ops in static cr2).
        # T_1 = (T_0 * sv[7]) + sv[0] (4 ops from sv, NOT in static cr2, NOT 1-op from N_new,
        #       but exact 2-op bridge anchored on T_0 in N_new!).
        # Initial program builds T_0 via a bloated 16+ op chain and derives T_1 in 2 ops from T_0,
        # locking T_0 (excl(T_0) == 0, excl(T_1) == 2). With --no-engine1 --no-engine2 --no-beam,
        # ONLY Step 2A + Upgrade 3A (probe_2op_new_node_bridge) can compress {T_0, T_1} to 4 ops!
        sv = (131, 137, 139, 149, 257, 263, 269, 271)
        t0 = sv[4] * sv[5] + sv[6]        # 67,860 (2 ops from sv)
        t1 = t0 * sv[7] + sv[0]           # 18,390,191 (2 ops from t0, 4 ops from sv)
        vl = t1 * 2 + 1000

        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, t0, reg_one=47, reg_acc=40)
        prog.append(["*", 40, 7, 41])
        prog.append(["+", 41, 0, 41])
        assert len(prog) >= 18

        puzzle = _make_puzzle("mmgb_v2_2op_bridge", sv, (t0, t1), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        stats: dict = {}
        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="massive_mitm_gb",
            rounds=2,
            r2_cap=100000,
            r3_cap=100000,
            r4_cap=100000,
            max_ram_gb=1.0,
            time_per_puzzle=5.0,
            seed=42,
            no_r4=True,
            no_cluster_ruin=False,
            extra_args=("--no-engine1", "--no-engine2", "--no-beam"),
            stats_out=stats,
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) <= 4, f"Expected 2-op new-node bridge cluster rebuild <= 4 ops, got {len(opt)}: {opt}"
        assert stats["mmgb_wins"]["cluster_fan2"] >= 1
        assert stats["cluster_bridge_hits"] >= 1

    def test_algebraic_affinity_virtual_pair_and_common_quotient_2op_hub(self) -> None:
        # Disjoint targets (shared_cnt == 0!) sharing a 2-op common-quotient congruence hub:
        #   h = sv[4]*sv[5] + sv[6] = 1,023,136 (2 ops in R_2(d_base))
        #   T_1 = h * sv[7] + sv[0]  (q_1 = 1997 in V_base)
        #   T_2 = h * sv[3] - sv[1]  (q_2 = 1999 in V_base; bitlen(T_2-T_1) <= max_bl - 10!)
        # Built initially as completely disjoint binary chains (shared_cnt == 0, excl >= 20 each).
        # Algebraic-Affinity Virtual Pair detects {T_1, T_2}, Step 2B recovers h = round(T_1 / 1997)
        # as a 2-op hub from cr2, and rebuilds {T_1, T_2} jointly in 6 ops, strictly beating --no-cluster-ruin!
        sv = (131, 137, 139, 1999, 1009, 1013, 1019, 1997)
        h_val = sv[4] * sv[5] + sv[6]       # 1,023,136 (2 ops in R_2)
        t1 = h_val * sv[7] + sv[0]          # 2,043,202,723 (31-bit)
        t2 = h_val * sv[3] - sv[1]          # 2,045,248,727 (31-bit; diff = 2,046,004 -> 21-bit, gap == 10!)
        assert max(t1.bit_length(), t2.bit_length()) - (t2 - t1).bit_length() >= 10
        vl = t2 * 2 + 1000

        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, t1, reg_one=47, reg_acc=40)
        _append_binary_chain(prog, t2, reg_one=47, reg_acc=41)
        puzzle = _make_puzzle("mmgb_v2_affinity_hub", sv, (t1, t2), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        stats_no_cl: dict = {}
        opt_no_cl = optimize_programs(
            [puzzle],
            [prog],
            engine="massive_mitm_gb",
            rounds=2,
            r2_cap=100000,
            r3_cap=150000,
            r4_cap=150000,
            max_ram_gb=1.0,
            time_per_puzzle=5.0,
            seed=42,
            no_r4=True,
            no_cluster_ruin=True,
            extra_args=("--no-engine1", "--no-engine2", "--no-beam"),
            stats_out=stats_no_cl,
        )[0]

        stats_v2: dict = {}
        opt_v2 = optimize_programs(
            [puzzle],
            [prog],
            engine="massive_mitm_gb",
            rounds=2,
            r2_cap=100000,
            r3_cap=150000,
            r4_cap=150000,
            max_ram_gb=1.0,
            time_per_puzzle=5.0,
            seed=42,
            no_r4=True,
            no_cluster_ruin=False,
            extra_args=("--no-engine1", "--no-engine2", "--no-beam"),
            stats_out=stats_v2,
        )[0]

        res_no = verify_program(puzzle, opt_no_cl)
        res_v2 = verify_program(puzzle, opt_v2)
        assert res_no.valid, res_no.error
        assert res_v2.valid, res_v2.error
        assert len(opt_v2) <= 6, f"Expected common-quotient 2-op hub rebuild <= 6 ops, got {len(opt_v2)}: {opt_v2}"
        assert len(opt_v2) < len(opt_no_cl)
        assert (stats_v2["mmgb_wins"]["hub_inject"] + stats_v2["mmgb_wins"]["cluster_fan2"]) >= 1


class TestMassiveMitmGbV3Upgrades:
    """v3 proofs: Internal 1-Exit Core MITM (core_1exit), Balanced (2+2) bal_r2r2, Neutral Core-Swap Basin Export."""

    def test_core_1exit_internal_cone_uses_post_u_non_descendant_cycle_free(self) -> None:
        # Internal shared_core node u (NOT a target, reach == 3 >= 2, dom_gain >= 12):
        #   - Built initially via a bloated binary chain BEFORE z_late in linear order.
        #   - z_late = sv[6]*sv[7] + sv[5] is built AFTER u for an independent target T_other = z_late + sv[4],
        #     so z_late is in V_non_desc(u) even though it appears AFTER u in linear order!
        #   - u = ((sv[0]*sv[1]) + sv[2]) * z_late has an exact 3-op R_2 * V_non_desc(u) synthesis!
        #   - Targets T1=u+sv[0], T2=u+sv[1], T3=u+sv[2] each have excl == 1, so leaf ruin cannot touch u!
        sv = (131, 137, 139, 149, 257, 263, 269, 271)
        z_late = sv[6] * sv[7] + sv[5]         # 73,162 (built AFTER u!)
        t_other = z_late + sv[4]               # 73,419
        r2_part = sv[0] * sv[1] + sv[2]        # 18,086 (2 ops in R_2)
        u_val = r2_part * z_late               # 1,323,207,932 (31-bit internal shared_core!)
        t1 = u_val + sv[0]
        t2 = u_val + sv[1]
        t3 = u_val + sv[2]
        targets = (t_other, t1, t2, t3)
        vl = max(targets) * 2 + 1000

        # Build bloated binary chain for internal u FIRST (reg 40), then z_late & T_other AFTER u, then T1..T3!
        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, u_val, reg_one=47, reg_acc=40)
        prog.append(["*", 6, 7, 41])           # sv[6]*sv[7] (AFTER u!)
        prog.append(["+", 41, 5, 41])          # z_late (AFTER u, NOT a descendant of u!)
        prog.append(["+", 41, 4, 42])          # T_other
        prog.append(["+", 40, 0, 43])          # T1 (excl == 1)
        prog.append(["+", 40, 1, 44])          # T2 (excl == 1)
        prog.append(["+", 40, 2, 45])          # T3 (excl == 1)
        assert len(prog) >= 40

        puzzle = _make_puzzle("mmgb_v3_core_1exit", sv, targets, value_limit=vl)
        assert verify_program(puzzle, prog).valid

        # Isolate core_1exit: disable engine2, cluster_ruin, beam, bal_r2r2
        stats_core: dict = {}
        opt_core = optimize_programs(
            [puzzle],
            [prog],
            engine="massive_mitm_gb",
            rounds=0,
            r2_cap=200000,
            r3_cap=200000,
            r4_cap=200000,
            max_ram_gb=1.0,
            time_per_puzzle=6.0,
            seed=42,
            no_r4=True,
            no_cluster_ruin=True,
            no_core_1exit=False,
            no_bal_r2r2=True,
            extra_args=("--no-engine2", "--no-beam"),
            stats_out=stats_core,
        )[0]

        stats_no_core: dict = {}
        opt_no_core = optimize_programs(
            [puzzle],
            [prog],
            engine="massive_mitm_gb",
            rounds=0,
            r2_cap=200000,
            r3_cap=200000,
            r4_cap=200000,
            max_ram_gb=1.0,
            time_per_puzzle=6.0,
            seed=42,
            no_r4=True,
            no_cluster_ruin=True,
            no_core_1exit=True,
            no_bal_r2r2=True,
            extra_args=("--no-engine2", "--no-beam"),
            stats_out=stats_no_core,
        )[0]

        res_c = verify_program(puzzle, opt_core)
        res_nc = verify_program(puzzle, opt_no_core)
        assert res_c.valid, res_c.error
        assert res_nc.valid, res_nc.error
        assert stats_core["mmgb_wins"]["core_1exit"] >= 1, f"Expected core_1exit >= 1, got {stats_core}"
        # Optimal DAG: z_late (2) + T_other (1) + r2_part (2) + u (1) + T1..T3 (3) = 9 ops!
        assert len(opt_core) <= 10, f"Expected core_1exit splice <= 10 ops, got {len(opt_core)}: {opt_core}"
        assert len(opt_core) <= len(opt_no_core) - 20

    def test_balanced_2plus2_r2r2_5op_proof(self) -> None:
        # Leaf target T = r2_a * r2_b where BOTH r2_a = 18,077 and r2_b = 67,843 are PRIME!
        # Exact balanced (2+2) 5-op synthesis: ((sv0*sv1)+sv2) * ((sv4*sv5)+sv6).
        # Not reachable in <= 4 ops because neither prime factor is in V or R_1!
        sv = (131, 137, 130, 149, 257, 263, 252, 271)
        r2_a = sv[0] * sv[1] + sv[2]   # 18,077 (prime, exact 2 ops in R_2)
        r2_b = sv[4] * sv[5] + sv[6]   # 67,843 (prime, exact 2 ops in R_2)
        t_bal = r2_a * r2_b            # 1,226,397,911 (31-bit semiprime, exact 5 ops!)
        vl = t_bal * 2 + 1000

        prog: list[list[object]] = [["/", 0, 0, 47]]
        _append_binary_chain(prog, t_bal, reg_one=47, reg_acc=46)
        assert len(prog) >= 35

        puzzle = _make_puzzle("mmgb_v3_bal_r2r2", sv, (t_bal,), value_limit=vl)
        assert verify_program(puzzle, prog).valid

        stats_bal: dict = {}
        opt_bal = optimize_programs(
            [puzzle],
            [prog],
            engine="massive_mitm_gb",
            rounds=0,
            r2_cap=300000,
            r3_cap=200000,
            r4_cap=200000,
            max_ram_gb=1.0,
            time_per_puzzle=6.0,
            seed=42,
            no_r4=True,
            no_cluster_ruin=True,
            no_core_1exit=True,
            no_bal_r2r2=False,
            extra_args=("--no-engine2", "--no-beam"),
            stats_out=stats_bal,
        )[0]

        stats_no_bal: dict = {}
        opt_no_bal = optimize_programs(
            [puzzle],
            [prog],
            engine="massive_mitm_gb",
            rounds=0,
            r2_cap=300000,
            r3_cap=200000,
            r4_cap=200000,
            max_ram_gb=1.0,
            time_per_puzzle=6.0,
            seed=42,
            no_r4=True,
            no_cluster_ruin=True,
            no_core_1exit=True,
            no_bal_r2r2=True,
            extra_args=("--no-engine2", "--no-beam"),
            stats_out=stats_no_bal,
        )[0]

        res_b = verify_program(puzzle, opt_bal)
        res_nb = verify_program(puzzle, opt_no_bal)
        assert res_b.valid, res_b.error
        assert res_nb.valid, res_nb.error
        assert len(opt_bal) <= 5, f"Expected balanced (2+2) R_2*R_2 in <= 5 ops, got {len(opt_bal)}: {opt_bal}"
        assert stats_bal["mmgb_wins"]["bal_r2r2"] >= 1, f"Expected bal_r2r2 >= 1, got {stats_bal}"
        assert len(opt_bal) < len(opt_no_bal), (
            f"Expected bal_r2r2 ({len(opt_bal)}) to strictly beat --no-bal-r2r2 ({len(opt_no_bal)})!"
        )

    def test_neutral_core_swap_basin_export_monotonicity_and_no_r4_ram_guard(self, tmp_path: Path) -> None:
        # Internal shared_core node u = 2,497,657 (dom_gain == 4, reach == 2, NOT a target):
        #   Chain A (initial, 4 ops): ((131*137)*139 + 1997) + 1027 -> intermediates {17947, 2494633, 2496630}
        #   Chain B (neutral 4 ops):  ((149*151)*111 + 131) + 137   -> intermediates {22499, 2497389, 2497520}
        # Both chains have identical length (delta == 0) and 3 completely distinct non-start values!
        # Proves: neutral core-cone swap archived via --export-basins, strict monotonicity, and peak_ram < 1.5 GB!
        sv = (131, 137, 139, 1997, 1027, 149, 151, 111)
        u_a = ((sv[0] * sv[1]) * sv[2] + sv[3]) + sv[4]
        u_b = ((sv[5] * sv[6]) * sv[7] + sv[0]) + sv[1]
        assert u_a == u_b == 2_497_657
        t1 = u_a + sv[3]
        t2 = u_a + sv[4]
        t3 = u_a + sv[5]
        # Pad with 4 more simple independent targets so program length > 10 (doesn't skip_tiny!)
        t4 = sv[0] * sv[6] + sv[2]
        t5 = sv[1] * sv[5] + sv[7]
        t6 = sv[2] * sv[7] + sv[0]
        t7 = sv[3] * sv[6] + sv[4]
        targets = (t1, t2, t3, t4, t5, t6, t7)
        vl = max(targets) * 2 + 1000

        prog: list[list[object]] = [
            ["*", 0, 1, 20],      # 17947
            ["*", 20, 2, 20],     # 2494633
            ["+", 20, 3, 20],     # 2496630
            ["+", 20, 4, 20],     # u = 2497657 (internal shared_core, dom_gain == 4, reach == 3)
            ["+", 20, 3, 21],     # t1
            ["+", 20, 4, 22],     # t2
            ["+", 20, 5, 23],     # t3
            ["*", 0, 6, 24],      # t4 part
            ["+", 24, 2, 24],     # t4
            ["*", 1, 5, 25],      # t5 part
            ["+", 25, 7, 25],     # t5
            ["*", 2, 7, 26],      # t6 part
            ["+", 26, 0, 26],     # t6
            ["*", 3, 6, 27],      # t7 part
            ["+", 27, 4, 27],     # t7
        ]
        puzzle = _make_puzzle("mmgb_v3_neutral_core_basin", sv, targets, value_limit=vl)
        assert verify_program(puzzle, prog).valid

        basins_jsonl = tmp_path / "neutral_core_basins.jsonl"
        stats: dict = {}
        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="massive_mitm_gb",
            rounds=2,
            r2_cap=300000,
            r3_cap=300000,
            r4_cap=300000,
            max_ram_gb=1.5,
            time_per_puzzle=6.0,
            seed=42,
            no_r4=True,
            no_cluster_ruin=True,
            extra_args=("--no-engine2", "--no-beam"),
            export_basins=basins_jsonl,
            stats_out=stats,
        )[0]

        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) <= len(prog), "Strict monotonicity violated!"
        assert stats["peak_ram_mb"] < 1536.0, f"Peak RAM under --no-r4 exceeded 1.5 GB: {stats['peak_ram_mb']} MB"
        assert stats["archived_basins"] >= 1, f"Expected >= 1 archived neutral core basin, got {stats}"
        assert basins_jsonl.exists()

        loaded = load_basins_archive_jsonl(basins_jsonl, {puzzle.id: puzzle})
        assert puzzle.id in loaded and len(loaded[puzzle.id]) >= 1
        for bp in loaded[puzzle.id]:
            assert verify_program(puzzle, bp).valid
        raw_recs = [json.loads(ln) for ln in basins_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert any(b["tag"] in ("core_1exit", "bal_r2r2") for b in raw_recs[0]["basins"]), (
            f"Expected core_1exit/bal_r2r2 archived basin, got {raw_recs[0]['basins']}"
        )
