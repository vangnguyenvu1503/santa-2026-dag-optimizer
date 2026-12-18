"""Unit and integration tests for Mốc 2: Whole-DAG SA & Unbounded Value-DAG Optimizer (cpp_vdag_sa)."""

from __future__ import annotations

import csv
import json
import subprocess
import time
from pathlib import Path

from src.merger import load_submission_csv
from src.optimize_sub import (
    VDAG_SA_BINARY_PATH,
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


def _run_roundtrip_unit(
    puzzles: list[Puzzle],
    programs: list[list],
    seed: int = 42,
) -> list[dict[str, object]]:
    lines = []
    for p, prog in zip(puzzles, programs):
        lines.append(
            json.dumps(
                {
                    "id": p.id,
                    "starting_values": list(p.starting_values),
                    "targets": list(p.targets),
                    "value_limit": p.value_limit,
                    "registers": p.registers,
                    "program": prog,
                },
                separators=(",", ":"),
            )
        )
    proc = subprocess.run(
        [str(VDAG_SA_BINARY_PATH), "--test-roundtrip", "--seed", str(seed)],
        input="\n".join(lines) + "\n",
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=_build_subprocess_env(),
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"Roundtrip failed: {proc.stderr}"
    return [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]


class TestProgramToDagRoundtrip:
    def test_lift_and_schedule_roundtrip_large_shared_dags(self) -> None:
        """Exact Program -> Value-DAG -> schedule_dag_to_48 roundtrip on >48-node shared DAGs."""
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        pids = ["practice_0001", "practice_0002", "practice_0004", "practice_0005"]
        puzzles = [practice[pid] for pid in pids]

        # Prefer real >100-op shared programs from cpp_vdag_beam if present, else BaselineSolver.
        vdag_sub_path = REPO_ROOT / "runs/20261218_015018_cpp_vdag_beam/submission.csv"
        if vdag_sub_path.exists():
            sub_map = load_submission_csv(vdag_sub_path)
            progs = [json.loads(sub_map[pid]) for pid in pids]
        else:
            base = BaselineSolver()
            progs = [base.solve(p) for p in puzzles]

        recs = _run_roundtrip_unit(puzzles, progs, seed=42)
        assert len(recs) == len(puzzles)
        for p, in_prog, rec in zip(puzzles, progs, recs):
            assert rec["id"] == p.id
            assert rec["valid"] is True, f"{p.id} roundtrip invalid"
            assert int(rec["dag_nodes"]) > 48, f"Expected >48 DAG nodes on {p.id}, got {rec['dag_nodes']}"
            out_prog = rec["program"]
            assert isinstance(out_prog, list)
            vres = verify_program(p, out_prog)
            assert vres.valid, f"{p.id} roundtrip failed src/verifier.py: {vres.error}"
            # Roundtrip should not blow up length
            assert len(out_prog) <= len(in_prog) + 12


class TestUnboundedR1OpR1BalancedTreeRepair:
    def test_r1_op_r1_3op_balanced_tree_on_large_v_avail_gt_50(self) -> None:
        """Explicit R1 op R1 3-op balanced-tree repair on a >50-node Value-DAG.

        Construct a valid 48-reg program whose Value-DAG has >55 surviving nodes:
          - sv = (3, 5, 7, 11, 13, 17)
          - Build 54 distinct chain targets covering >55 DAG nodes (reusing registers so it runs
            in 48 regs while the lifted Value-DAG has >55 nodes in V_avail!).
          - Pick 4 distinct surviving DAG nodes v_a, v_b, v_c, v_d (including EARLY nodes already
            overwritten in physical registers!) so:
              r1_1 = v_a * v_b
              r1_2 = v_c * v_d
              T_star = r1_1 + r1_2   (exact 3-op balanced tree in R1 op R1!)
          - Append a bloated >=14-op chain for T_star.
        vdag_sa lifts the entire program into V_avail (>55 nodes), discovers the 3-op balanced
        tree T_star = (v_a*v_b) + (v_c*v_d) via R1_sorted two-pointer scan, and compiles cleanly
        back into <=48 registers strictly shorter than the input!
        """
        sv = (3, 5, 7, 11, 13, 17)
        prog: list[list[object]] = []
        regs: list[int | None] = [None] * 48
        for i, v in enumerate(sv):
            regs[i] = v

        # Keep regs 0..5 pinned as starting values; emit 54 distinct sequential targets across
        # cycling scratch registers 6..45 so physical regs are overwritten (>48 values total!)
        # while ALL 54 targets survive in D_base -> |V_avail| = 60 > 50!
        targets: list[int] = []
        produced: list[int] = list(sv)
        seen = set(sv)

        # Build 54 distinct targets using small steps from sv & previous values
        prev_reg = 5  # starts at 17
        for step in range(54):
            dst = 6 + (step % 40)
            src_sv = step % 6
            val = regs[prev_reg] + regs[src_sv]
            while val in seen:
                src_sv = (src_sv + 1) % 6
                val = regs[prev_reg] + regs[src_sv]
            prog.append(["+", prev_reg, src_sv, dst])
            regs[dst] = val
            seen.add(val)
            targets.append(val)
            produced.append(val)
            prev_reg = dst

        # Pick 4 nodes from V_avail: two EARLY nodes (overwritten in physical regs 6, 7!) and two
        # LATER nodes so physical-timeline LNS cannot even see them live together, only Value-DAG can!
        v_a = targets[0]   # early node (was in reg 6, overwritten by step 40!)
        v_b = targets[1]   # early node (was in reg 7, overwritten by step 41!)
        v_c = targets[45]  # late node
        v_d = targets[46]  # late node
        r1_1 = v_a * v_b
        r1_2 = v_c * v_d
        t_star = r1_1 + r1_2
        assert t_star not in seen

        # Build a bloated >=14-op binary chain for t_star in regs 46, 47
        base_single = BaselineSolver().solve(
            _make_puzzle("tmp_star", sv, (t_star,), value_limit=t_star * 2)
        )
        # Remap base_single regs >= 6 to scratch regs 40..47? Simpler: construct exact binary chain
        # in reg 46 (acc) and reg 47 (one = sv[0]/sv[0]) without touching earlier targets.
        prog.append(["/", 0, 0, 47])  # reg 47 = 1
        regs[47] = 1
        bits = bin(t_star)[2:]
        prog.append(["+", 47, 47, 46])  # acc = 2 (wait: handle bit 1)
        if bits[1] == "1":
            prog.append(["+", 46, 47, 46])
        for b in bits[2:]:
            prog.append(["+", 46, 46, 46])
            if b == "1":
                prog.append(["+", 46, 47, 46])
        bloat_ops = len(prog) - 54
        assert bloat_ops >= 14

        all_targets = tuple(sorted(set(targets + [t_star])))
        puzzle = _make_puzzle(
            "vdag_sa_r1r1_gt50",
            sv,
            all_targets,
            value_limit=max(all_targets) * 2,
        )
        in_res = verify_program(puzzle, prog)
        assert in_res.valid, in_res.error
        assert len(all_targets) == 55

        # Isolate Move 1 (single-target repair with R1 op R1!) so it specifically exercises R1 op R1
        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="vdag_sa",
            sa_iters=15,
            rounds=1,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-move2", "--no-move3", "--no-move4"),
        )[0]
        out_res = verify_program(puzzle, opt)
        assert out_res.valid, out_res.error
        # Original = 54 + bloat_ops (>= 68); replacing T_star with 3-op R1 op R1 yields <= 54 + 3 = 57!
        assert len(opt) <= 54 + 3, (
            f"Expected 3-op R1 op R1 balanced tree on >50-node V_avail (<=57 ops), "
            f"got {len(opt)} (input was {len(prog)})"
        )


class TestDagMoves:
    def test_shared_node_and_locked_target_cone_ruin_move2(self) -> None:
        """Locked target T1 read by T2 (excl(T1)==0): Move 2 ruins shared cone and collapses both!

        sv = (3, 7, 11, 13)
        T1 = 3 * 7 + 11 = 32  (optimal 2 ops)
        T2 = 32 * 13 = 416    (optimal 1 more op -> 3 ops total!)
        Bloated input builds T1 in 6 ops via a convoluted chain, and T2 = T1 * 13 (so T1 is a
        LOCKED target with excl(T1) == 0; Move 1 cannot touch T1 at all!).
        Move 2 drops T1 + its forward cone {T1, T2} and rebuilds both in <= 3 ops!
        """
        sv = (3, 7, 11, 13)
        t1 = 32
        t2 = 416
        # Bloated valid program: build 1=3/3, 2=1+1, 4=2+2, 8=4+4, 16=8+8, 32=16+16 (6 ops), 416=32*13 (1 op) = 7 ops
        prog = [
            ["/", 0, 0, 10],   # 1
            ["+", 10, 10, 11], # 2
            ["+", 11, 11, 12], # 4
            ["+", 12, 12, 13], # 8
            ["+", 13, 13, 14], # 16
            ["+", 14, 14, 15], # 32 = T1 (locked by T2!)
            ["*", 15, 3, 16],  # 416 = T2
        ]
        p = _make_puzzle("vdag_sa_locked_cone", sv, (t1, t2), value_limit=10000)
        assert verify_program(p, prog).valid

        # Disable Move 1, Move 3, Move 4, Move 5 so ONLY Move 2 runs!
        opt = optimize_programs(
            [p],
            [prog],
            engine="vdag_sa",
            sa_iters=20,
            rounds=1,
            time_per_puzzle=4.0,
            seed=42,
            extra_args=("--no-move1", "--no-move3", "--no-move4", "--no-move5"),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) <= 3, f"Expected Move 2 locked-target cone ruin <=3 ops, got {len(opt)}: {opt}"

    def test_global_hub_insertion_move3(self) -> None:
        """Global Multi-Target Hub Insertion (Move 3) discovers hidden 4-op hub H shared by 3 targets.

        sv = (3, 7, 11, 13, 1009, 2003, 3001)
        H  = (1009 * 11 + 7) * 13 + 3 = 144,381 (4 ops)
        T1 = H * 3 + 1009  = 434,152
        T2 = H * 7 + 2003  = 1,012,670
        T3 = H * 11 - 3001 = 1,585,190
        Input is bloated BaselineSolver (>=30 ops). Move 3 discovers H via backward collision map,
        materializes H in 4 ops, and finishes T1, T2, T3 in 2 ops each -> <= 10 ops total!
        """
        sv = (3, 7, 11, 13, 1009, 2003, 3001)
        h = (1009 * 11 + 7) * 13 + 3
        t1 = h * 3 + 1009
        t2 = h * 7 + 2003
        t3 = h * 11 - 3001
        p = _make_puzzle("vdag_sa_hub_move3", sv, (t1, t2, t3), value_limit=t3 * 2)

        prog = BaselineSolver().solve(p)
        assert verify_program(p, prog).valid
        assert len(prog) >= 30

        opt = optimize_programs(
            [p],
            [prog],
            engine="vdag_sa",
            sa_iters=30,
            rounds=1,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-move1", "--no-move2", "--no-move4", "--no-move5"),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) <= 10, (
            f"Expected Move 3 global hub insertion to collapse >=30 -> <=10 ops, got {len(opt)}: {opt}"
        )

    def test_algebraic_dag_rewrite_distributive_move5(self) -> None:
        """Move 5 distributive factoring: a*c + b*c -> (a+b)*c saves 1 op deterministically."""
        sv = (101, 103, 1009)
        t_val = 101 * 1009 + 103 * 1009  # 204 * 1009 = 205,836
        # Input: 3 ops (x = 101*1009, y = 103*1009, t = x+y)
        prog = [
            ["*", 0, 2, 10],
            ["*", 1, 2, 11],
            ["+", 10, 11, 12],
        ]
        p = _make_puzzle("vdag_sa_distrib_move5", sv, (t_val,), value_limit=t_val * 2)
        assert verify_program(p, prog).valid

        opt = optimize_programs(
            [p],
            [prog],
            engine="vdag_sa",
            sa_iters=0,
            rounds=1,
            time_per_puzzle=2.0,
            seed=42,
            extra_args=("--no-move1", "--no-move2", "--no-move3", "--no-move4"),
        )[0]
        res = verify_program(p, opt)
        assert res.valid, res.error
        assert len(opt) == 2, f"Expected Move 5 distributive rewrite 3 -> 2 ops, got {len(opt)}: {opt}"


class TestMonotonicityReproducibilityEdgeCasesAndCli:
    def test_seed_reproducibility_and_strict_monotonicity(self) -> None:
        """Identical --seed yields bit-for-bit identical output; output length <= input_len."""
        puzzles = [
            _make_puzzle(
                "vdag_sa_repro_1",
                (3, 5, 11),
                (1003, 1019, 2027, 3041, 5059, 7079),
                value_limit=100000,
            ),
            _make_puzzle(
                "vdag_sa_repro_2",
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
            engine="vdag_sa",
            sa_iters=40,
            beam_w=300,
            time_per_puzzle=15.0,
            seed=777,
        )
        run_b = optimize_programs(
            puzzles,
            in_progs,
            engine="vdag_sa",
            sa_iters=40,
            beam_w=300,
            time_per_puzzle=15.0,
            seed=777,
        )
        assert run_a == run_b, "Same --seed must produce bit-for-bit identical output!"
        for p, old_p, new_p in zip(puzzles, in_progs, run_a):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) < len(old_p), f"Expected strict improvement on {p.id}"

        # Also check strict monotonicity on real practice puzzles with different seeds
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        real_p = [practice["practice_0001"], practice["practice_0004"]]
        real_in = [base.solve(p) for p in real_p]
        opt_42 = optimize_programs(
            real_p, real_in, engine="vdag_sa", sa_iters=30, time_per_puzzle=3.0, seed=42
        )
        opt_99 = optimize_programs(
            real_p, real_in, engine="vdag_sa", sa_iters=30, time_per_puzzle=3.0, seed=99
        )
        for p, old_p, p42, p99 in zip(real_p, real_in, opt_42, opt_99):
            r42 = verify_program(p, p42)
            r99 = verify_program(p, p99)
            assert r42.valid and len(p42) <= len(old_p)
            assert r99.valid and len(p99) <= len(old_p)

    def test_edge_cases_and_60bit_semiprime_non_stall(self) -> None:
        """Test value_limit==max(targets), missing 1, 1-target, already-covered, small regs, 60-bit semiprime."""
        p1 = 900_000_041
        p2 = 950_000_023
        semi60 = p1 * p2  # ~60-bit semiprime

        puzzles = [
            _make_puzzle("sa_vl_eq_max", (5, 11), (12345, 98765, 999983), value_limit=999983),
            _make_puzzle("sa_missing_one_single", (7,), (1,), value_limit=7),
            _make_puzzle("sa_missing_one_multi", (13, 29), (1, 100, 10007), value_limit=10007),
            _make_puzzle("sa_single_target", (3, 11), (123456789,), value_limit=123456789),
            _make_puzzle("sa_already_covered", (4, 15, 27), (4, 27), value_limit=27),
            _make_puzzle("sa_small_regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
            _make_puzzle("sa_60bit_semiprime", (3, 7, 11, 19), (semi60,), value_limit=semi60),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]
        in_progs[4] = [["+", 0, 1, 3]]  # redundant 1-op program on already-covered targets
        for p, prog in zip(puzzles, in_progs):
            assert verify_program(p, prog).valid

        t0 = time.perf_counter()
        opt_progs = optimize_programs(
            puzzles,
            in_progs,
            engine="vdag_sa",
            sa_iters=30,
            time_per_puzzle=2.0,
            seed=42,
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 15.0, f"vdag_sa stalled on edge cases / 60-bit semiprime ({elapsed:.2f}s)"

        for p, old_p, new_p in zip(puzzles, in_progs, opt_progs):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"{p.id} grew: {len(old_p)} -> {len(new_p)}"
        assert opt_progs[4] == []

    def test_cli_engine_vdag_sa_seed_and_history_logging(self, tmp_path: Path) -> None:
        """Verify optimize_sub.py CLI --engine vdag_sa --sa-iters --seed and history.jsonl logging."""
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
            "--engine", "vdag_sa",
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
        assert lines[0]["solver"] == "cpp_vdag_sa"
        assert lines[0]["seed"] == 91
        assert lines[0]["params"]["engine"] == "vdag_sa"
        assert lines[0]["params"]["sa_iters"] == 30
        assert "per_family" in lines[0]
