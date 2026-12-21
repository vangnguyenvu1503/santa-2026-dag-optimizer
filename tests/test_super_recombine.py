"""Comprehensive tests for Multi-Basin Archive Export (`cpp_backbone --export-basins`),
Donor-Guided Prefix Inversion, Supercharged CP-SAT Cross-Basin Splicing,
Fast 2-Op Bridge Synthesis, and CP-SAT 1-Op Live-Range Splitting (Rematerialization)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.merger import load_submission_csv, write_submission_csv_atomic
from src.optimize_sub import main as optimize_sub_main, optimize_programs
from src.recombine_cpsat import (
    augment_puzzles,
    discover_auto_basins,
    main as recombine_main,
    recombine_puzzles,
    schedule_dag,
    select_diverse_programs,
    solve_recipe_graph_cpsat,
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
                p.family or "mixed",
            ])


def _extract_non_target_internal_values(puzzle: Puzzle, prog: list[list[object]]) -> set[int]:
    regs: list[int | None] = [None] * puzzle.registers
    for idx, sv in enumerate(puzzle.starting_values):
        regs[idx] = sv
    excluded = set(puzzle.starting_values) | set(puzzle.targets)
    vals: set[int] = set()
    for op, i, j, d in prog:
        a = regs[int(i)]
        b = regs[int(j)]
        assert a is not None and b is not None
        if op == "+":
            res = a + b
        elif op == "-":
            res = a - b
        elif op == "*":
            res = a * b
        else:
            res = a // b
        regs[int(d)] = res
        if res not in excluded:
            vals.add(res)
    return vals


def _jaccard_distance(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 0.0
    uni = len(a | b)
    if uni == 0:
        return 0.0
    return 1.0 - (len(a & b) / uni)


def _measure_peak_live(puzzle: Puzzle, program: list[list[object]]) -> int:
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


class TestBackboneBasinArchiveExport:
    """Requirement 1: `cpp_backbone --export-basins` produces valid, Jaccard-diverse
    48-register verified programs within `<= best + 10`."""

    def test_export_basins_valid_jaccard_diverse_within_best_plus_10(self, tmp_path: Path) -> None:
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        test_ids = ["practice_0001", "practice_0004", "practice_0002", "practice_0005"]
        puzzles = [practice[pid] for pid in test_ids]

        chk_csv = REPO_ROOT / "runs/20261220_134049_cpp_chokepoint/submission.csv"
        if chk_csv.exists():
            sub_map = load_submission_csv(chk_csv)
            in_progs = [json.loads(sub_map[p.id]) for p in puzzles]
        else:
            base = BaselineSolver()
            in_progs = [base.solve(p) for p in puzzles]

        archive_path = tmp_path / "basins_archive.jsonl"
        stats_out: dict[str, Any] = {}
        opt_progs = optimize_programs(
            puzzles,
            in_progs,
            engine="backbone",
            sa_iters=30,
            time_per_puzzle=5.0,
            seed=42,
            export_basins=archive_path,
            stats_out=stats_out,
        )

        assert archive_path.is_file(), "--export-basins must write basins_archive.jsonl"
        lines = [ln for ln in archive_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == len(puzzles)

        total_exported = 0
        valid_tags = {"core_surgery", "ft_skeleton", "prefix_inversion", "backbone_sa", "polish"}
        for puzzle, best_prog, raw_ln in zip(puzzles, opt_progs, lines):
            best_vr = verify_program(puzzle, best_prog)
            assert best_vr.valid
            best_len = best_vr.instruction_count
            v_best = _extract_non_target_internal_values(puzzle, best_prog)

            # Compute incumbent ft_step and half_step for Tier-2 validation
            rem_t = set(puzzle.targets) - set(puzzle.starting_values)
            nt_rem = len(rem_t)
            half_need = (nt_rem + 1) // 2
            regs_b: list[int | None] = [None] * puzzle.registers
            for idx_s, sv in enumerate(puzzle.starting_values):
                regs_b[idx_s] = sv
            best_ft, best_half, hits_b = len(best_prog), len(best_prog), 0
            for st_i, (op, ri, rj, rd) in enumerate(best_prog):
                a_v, b_v = regs_b[int(ri)], regs_b[int(rj)]
                assert a_v is not None and b_v is not None
                rv = a_v + b_v if op == "+" else (a_v - b_v if op == "-" else (a_v * b_v if op == "*" else a_v // b_v))
                regs_b[int(rd)] = rv
                if rv in rem_t:
                    rem_t.remove(rv)
                    hits_b += 1
                    if hits_b == 1:
                        best_ft = st_i
                    if hits_b == half_need:
                        best_half = st_i

            rec = json.loads(raw_ln)
            assert rec["id"] == puzzle.id
            basins = rec["basins"]
            assert isinstance(basins, list)
            assert len(basins) <= 6

            basin_vsets: list[set[int]] = []
            tier1_cnt = 0
            tier2_cnt = 0
            for b in basins:
                total_exported += 1
                assert b["tag"] in valid_tags
                assert "half_step" in b and "ft_step" in b
                b_prog = b["program"]
                vr = verify_program(puzzle, b_prog)
                assert vr.valid, f"Archived basin invalid for {puzzle.id}: {vr.error}"
                assert vr.instruction_count == b["ops"]
                if b["ops"] <= best_len + 10:
                    tier1_cnt += 1
                else:
                    tier2_cnt += 1
                    assert best_len >= 100, (
                        f"{puzzle.id} Tier-2 basin exported when best_len={best_len} < 100"
                    )
                    assert b["ops"] <= best_len + 24, (
                        f"{puzzle.id} Tier-2 basin ops={b['ops']} exceeds best+24={best_len + 24}"
                    )
                    assert (
                        int(b["half_step"]) <= best_half - 3
                        or int(b["ft_step"]) <= best_ft - 4
                    ), (
                        f"{puzzle.id} Tier-2 basin lacks prefix advantage: "
                        f"half={b['half_step']} vs {best_half}, ft={b['ft_step']} vs {best_ft}"
                    )
                v_b = _extract_non_target_internal_values(puzzle, b_prog)
                j_vs_best = _jaccard_distance(v_b, v_best)
                assert j_vs_best >= 0.20 - 1e-9, (
                    f"{puzzle.id} archived basin Jaccard vs P_best={j_vs_best:.3f} < 0.20"
                )
                for prev_v in basin_vsets:
                    j_pair = _jaccard_distance(v_b, prev_v)
                    assert j_pair >= 0.20 - 1e-9, (
                        f"{puzzle.id} archived basins pairwise Jaccard={j_pair:.3f} < 0.20"
                    )
                basin_vsets.append(v_b)
            assert tier1_cnt <= 4 and tier2_cnt <= 2

        assert total_exported >= 1, "Expected at least 1 diverse verified basin archived across 4 puzzles"
        assert stats_out.get("archived_basins", 0) == total_exported

    def test_cli_backbone_auto_exports_basins_archive(self, tmp_path: Path) -> None:
        practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")[:3]
        puzzles_csv = tmp_path / "puzzles.csv"
        _write_puzzles_csv(puzzles_csv, practice)

        base = BaselineSolver()
        in_csv = tmp_path / "in.csv"
        write_submission_csv_atomic(
            in_csv,
            [p.id for p in practice],
            {p.id: serialize_program(base.solve(p)) for p in practice},
            puzzles_csv=puzzles_csv,
        )

        out_csv = tmp_path / "out.csv"
        runs_dir = tmp_path / "runs"
        rc = optimize_sub_main([
            "--input", str(in_csv),
            "--puzzles", str(puzzles_csv),
            "--engine", "backbone",
            "--sa-iters", "20",
            "--time-per-puzzle", "2.5",
            "--seed", "42",
            "--out", str(out_csv),
            "--runs-dir", str(runs_dir),
        ])
        assert rc == 0
        hist = [
            json.loads(ln)
            for ln in (runs_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert len(hist) == 1
        assert "basins_archive" in hist[0]
        arch_path = Path(hist[0]["basins_archive"])
        assert arch_path.is_file()
        assert arch_path.name == "basins_archive.jsonl"


class TestCoreCrossBasinSpliceProof:
    """Requirement 2: Core Cross-Basin Splice Proof!
    Incumbent = BloatedPrefix(12) + CleanSuffix(8) = 20 ops
    Archive Basin = CleanPrefix(6) + BloatedSuffix(16) = 22 ops (longer than incumbent!)
    Proves `recombine_cpsat --extra-basins` splices CleanPrefix(6) + CleanSuffix(8) = 14 ops (-6 ops!)
    and passes src/verifier.py, logging `archive_basin_wins == 1`.
    """

    @staticmethod
    def _build_splice_fixture() -> tuple[Puzzle, list[list[object]], list[list[object]]]:
        sv = (2, 3, 5, 7, 11, 13)
        # Prefix targets: P1=210, P2=5005, P3=5215
        # Suffix targets: S1=67806, S2=474642, S3=542437, S4=2712188, S5=5424383
        targets = (210, 5005, 5215, 67806, 474642, 542437, 2712188, 5424383)
        vl = 10_000_000
        puzzle = Puzzle(
            id="cross_basin_splice_proof",
            starting_values=sv,
            targets=targets,
            value_limit=vl,
            registers=NUM_REGISTERS,
        )

        # Incumbent = BloatedPrefix(12) + CleanSuffix(8) = 20 ops
        # Registers: r0=2, r1=3, r2=5, r3=7, r4=11, r5=13
        bloated_prefix = [
            ["+", 3, 5, 6],     # r6 = 20
            ["+", 6, 6, 7],     # r7 = 40
            ["+", 7, 7, 8],     # r8 = 80
            ["+", 8, 8, 9],     # r9 = 160
            ["+", 9, 7, 10],    # r10 = 200
            ["+", 10, 2, 11],   # r11 = 205
            ["+", 11, 2, 12],   # r12 = 210 (P1)
            ["*", 2, 4, 13],    # r13 = 55
            ["*", 13, 3, 14],   # r14 = 385
            ["*", 14, 5, 15],   # r15 = 5005 (P2)
            ["+", 15, 11, 16],  # r16 = 5210
            ["+", 16, 2, 17],   # r17 = 5215 (P3)
        ]
        clean_suffix = [
            ["*", 17, 5, 20],   # r20 = 67795
            ["+", 20, 4, 21],   # r21 = 67806 (S1)
            ["*", 21, 3, 22],   # r22 = 474642 (S2)
            ["+", 22, 20, 23],  # r23 = 542437 (S3)
            ["*", 23, 2, 24],   # r24 = 2712185
            ["+", 24, 1, 25],   # r25 = 2712188 (S4)
            ["*", 25, 0, 26],   # r26 = 5424376
            ["+", 26, 3, 27],   # r27 = 5424383 (S5)
        ]
        incumbent = bloated_prefix + clean_suffix
        assert len(bloated_prefix) == 12 and len(clean_suffix) == 8 and len(incumbent) == 20
        assert verify_program(puzzle, incumbent).valid

        # Archive Basin = CleanPrefix(6) + BloatedSuffix(16) = 22 ops (longer than 20-op incumbent!)
        clean_prefix = [
            ["*", 0, 1, 6],     # r6 = 6
            ["*", 2, 3, 7],     # r7 = 35
            ["*", 4, 5, 8],     # r8 = 143
            ["*", 6, 7, 9],     # r9 = 210 (P1)
            ["*", 7, 8, 10],    # r10 = 5005 (P2)
            ["+", 9, 10, 11],   # r11 = 5215 (P3)
        ]
        bloated_suffix = [
            ["*", 11, 4, 20],   # r20 = 57365
            ["+", 20, 11, 21],  # r21 = 62580
            ["+", 21, 4, 22],   # r22 = 62591
            ["+", 22, 11, 23],  # r23 = 67806 (S1)
            ["+", 23, 23, 24],  # r24 = 135612
            ["+", 24, 24, 25],  # r25 = 271224
            ["+", 25, 24, 26],  # r26 = 406836
            ["+", 26, 23, 27],  # r27 = 474642 (S2)
            ["+", 27, 21, 28],  # r28 = 537222
            ["+", 28, 11, 29],  # r29 = 542437 (S3)
            ["+", 29, 29, 30],  # r30 = 1084874
            ["+", 30, 30, 31],  # r31 = 2169748
            ["+", 31, 1, 32],   # r32 = 2169751
            ["+", 32, 29, 33],  # r33 = 2712188 (S4)
            ["+", 33, 3, 34],   # r34 = 2712195
            ["+", 34, 33, 35],  # r35 = 5424383 (S5)
        ]
        archive_basin = clean_prefix + bloated_suffix
        assert len(clean_prefix) == 6 and len(bloated_suffix) == 16 and len(archive_basin) == 22
        assert verify_program(puzzle, archive_basin).valid
        return puzzle, incumbent, archive_basin

    def test_cpsat_extra_basins_splices_clean_prefix_and_clean_suffix(self, tmp_path: Path) -> None:
        puzzle, incumbent, archive_basin = self._build_splice_fixture()

        puzzles_csv = tmp_path / "puzzles.csv"
        _write_puzzles_csv(puzzles_csv, [puzzle])

        inc_csv = tmp_path / "incumbent.csv"
        write_submission_csv_atomic(
            inc_csv,
            [puzzle.id],
            {puzzle.id: serialize_program(incumbent)},
            puzzles_csv=puzzles_csv,
        )

        # Write Archive Basin (22 ops > 20 ops!) to basins_archive.jsonl
        archive_jsonl = tmp_path / "basins_archive.jsonl"
        archive_jsonl.write_text(
            json.dumps({
                "id": puzzle.id,
                "basins": [{"tag": "backbone_sa", "ops": len(archive_basin), "program": archive_basin}],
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
            "--time-per-puzzle", "5.0",
        ])
        assert rc == 0

        rep = verify_submission_csv(puzzles_csv, out_csv)
        assert rep.valid, rep.errors
        # Splicing CleanPrefix(6) + CleanSuffix(8) = 14 ops (-6 ops saved!)
        assert rep.total_instructions == 14, (
            f"Expected exact 14 ops (CleanPrefix 6 + CleanSuffix 8), got {rep.total_instructions}"
        )

        hist = [
            json.loads(ln)
            for ln in (runs_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert len(hist) == 1
        assert hist[0]["saved_vs_incumbent"] == 6
        assert hist[0]["archive_basin_wins"] == 1
        assert hist[0]["num_archive_basins_loaded"] == 1

    def test_diversity_aware_selection_and_auto_discover_basins(self, tmp_path: Path) -> None:
        puzzle, incumbent, archive_basin = self._build_splice_fixture()

        # Build 6 near-duplicate copies of incumbent (same values, slightly tweaked reg slots)
        near_dups: list[list[list[object]]] = [incumbent]
        for k in range(5):
            # Shift destination register of last op (same value set, length 20)
            dup = [list(ins) for ins in incumbent]
            dup[-1][3] = 28 + k
            assert verify_program(puzzle, dup).valid
            near_dups.append(dup)

        # Even with max_programs=2, diversity-aware selection MUST pick the +2-op diverse archive basin
        # over the +0-op near-duplicate copies!
        chosen = select_diverse_programs(puzzle, near_dups + [archive_basin], max_programs=2)
        assert len(chosen) == 2
        assert len(chosen[0]) == 20
        assert len(chosen[1]) == 22

        # Also test auto-discovery of runs/*_cpp_backbone/basins_archive.jsonl with --auto-runs
        puzzles_csv = tmp_path / "puzzles.csv"
        _write_puzzles_csv(puzzles_csv, [puzzle])
        runs_dir = tmp_path / "runs"
        bb_dir = runs_dir / "20261221_120000_cpp_backbone"
        bb_dir.mkdir(parents=True, exist_ok=True)
        write_submission_csv_atomic(
            bb_dir / "submission.csv",
            [puzzle.id],
            {puzzle.id: serialize_program(incumbent)},
            puzzles_csv=puzzles_csv,
        )
        (bb_dir / "basins_archive.jsonl").write_text(
            json.dumps({
                "id": puzzle.id,
                "basins": [{"tag": "core_surgery", "ops": 22, "program": archive_basin}],
            }) + "\n",
            encoding="utf-8",
        )

        found = discover_auto_basins([puzzle], runs_dir=runs_dir, max_archives=6)
        assert len(found) == 1 and found[0].resolve() == (bb_dir / "basins_archive.jsonl").resolve()

        out_csv = tmp_path / "auto_spliced.csv"
        rc = recombine_main([
            "--puzzles", str(puzzles_csv),
            "--auto-runs",
            "--runs-dir", str(runs_dir),
            "--best", str(tmp_path / "no_best.csv"),
            "--output", str(out_csv),
            "--workers", "1",
            "--time-per-puzzle", "5.0",
        ])
        assert rc == 0
        rep = verify_submission_csv(puzzles_csv, out_csv)
        assert rep.valid and rep.total_instructions == 14


class TestCpsat1OpRematerializationProof:
    """Requirement 3: CP-SAT 1-Op Rematerialization Proof!
    A synthetic supergraph solution hits live == 49 without remat and compiles strictly
    shorter to <= 48 registers with 1 clone, passing src/verifier.py and logging remat_compiled_wins >= 1.
    """

    @staticmethod
    def _build_live49_cpsat_fixture() -> tuple[Puzzle, list[list[object]], list[list[object]]]:
        s0, s1 = 101, 103
        w = s0 + s1
        prog: list[list[object]] = []
        vals: dict[int, int] = {0: s0, 1: s1}

        # Barrier DAG identical in structure to the 48-reg saturation proof:
        # w = s0 + s1 is used at step 1 AND again at the very end after 46 simultaneously live values!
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

        # Incumbent recomputes w via bloated 10-op binary chain at tail -> total 105 ops, peak_live == 48!
        t_bad = z_s1 + w
        inc_prog = list(prog)
        inc_prog.append(["/", 0, 0, 2])
        _append_binary_chain(inc_prog, w, reg_one=2, reg_acc=3)
        inc_prog.append(["+", 47, 3, 4])

        puzzle = Puzzle(
            id="cpsat_remat_live49",
            starting_values=(s0, s1),
            targets=(z_s1, t_bad),
            value_limit=t_bad + 10000,
            registers=48,
        )
        assert verify_program(puzzle, inc_prog).valid
        assert len(inc_prog) >= 104
        assert _measure_peak_live(puzzle, inc_prog) == 48

        # Build the exact 95-op deduplicated Value-DAG nodes where w is shared (peak_live == 49!)
        # Node 0 = s0, Node 1 = s1, Node 2 = w = s0 + s1, ...
        dag_nodes: list[list[object]] = [[s0, 0, 0, "in"], [s1, 0, 0, "in"]]
        dag_nodes.append([w, 0, 1, "+"])               # id 2 = w
        v_cur = w * s0
        dag_nodes.append([v_cur, 2, 0, "*"])           # id 3 = x0
        x_ids = [3]
        for k in range(1, 46):
            add_id = 0 if (k % 2 == 1) else 1
            v_cur = v_cur + (s0 if add_id == 0 else s1)
            nid = len(dag_nodes)
            dag_nodes.append([v_cur, x_ids[-1], add_id, "+"])
            x_ids.append(nid)
        acc_id = x_ids[-1]
        acc_v = v_cur
        for k in range(44, -1, -1):
            acc_v = acc_v + int(dag_nodes[x_ids[k]][0])
            nid = len(dag_nodes)
            dag_nodes.append([acc_v, acc_id, x_ids[k], "+"])
            acc_id = nid
        acc_v *= s0
        nid = len(dag_nodes)
        dag_nodes.append([acc_v, acc_id, 0, "*"])
        acc_id = nid
        acc_v *= s1
        nid = len(dag_nodes)
        dag_nodes.append([acc_v, acc_id, 1, "*"])
        acc_id = nid
        assert acc_v == z_s1
        # Final op reuses node 2 (w) directly -> 95 DAG ops total, live == 49!
        dag_nodes.append([t_bad, acc_id, 2, "+"])
        assert len(dag_nodes) - 2 == 95
        return puzzle, inc_prog, dag_nodes

    def test_dag_scheduler_remat_compiles_live49_with_1_clone(self) -> None:
        puzzle, inc_prog, dag_nodes = self._build_live49_cpsat_fixture()

        # Without remat (max_remat_clones=0), standard scheduler must spill (used_spill=True, remat_clones=0)
        sr_no_remat = schedule_dag(puzzle, dag_nodes, trials=64, seed=42, max_remat_clones=0)
        assert sr_no_remat["valid"] is True
        assert sr_no_remat["used_spill"] is True
        assert sr_no_remat["remat_clones"] == 0

        # With 1-op remat (max_remat_clones=3), compiles cleanly with 1 clone to EXACT 96 ops!
        sr_remat = schedule_dag(puzzle, dag_nodes, trials=64, seed=42, max_remat_clones=3)
        assert sr_remat["valid"] is True
        assert sr_remat["used_spill"] is False
        assert sr_remat["remat_clones"] == 1
        assert sr_remat["instruction_count"] == 96
        vr = verify_program(puzzle, sr_remat["program"])
        assert vr.valid, vr.error
        assert vr.instruction_count == 96
        assert _measure_peak_live(puzzle, sr_remat["program"]) <= 48

    def test_cpsat_end_to_end_remat_win_and_history_logging(self, tmp_path: Path) -> None:
        puzzle, inc_prog, _dag_nodes = self._build_live49_cpsat_fixture()

        # Run CP-SAT with --max-cross-per-node 0 so CP-SAT cannot shortcut the 46-wide barrier chain
        # and MUST pick the exact 95-op deduplicated DAG (which hits live == 49!).
        puzzles_csv = tmp_path / "puzzles.csv"
        _write_puzzles_csv(puzzles_csv, [puzzle])
        inc_csv = tmp_path / "inc.csv"
        write_submission_csv_atomic(
            inc_csv,
            [puzzle.id],
            {puzzle.id: serialize_program(inc_prog)},
            puzzles_csv=puzzles_csv,
        )

        # Also prove directly via solve_recipe_graph_cpsat that allow_remat=True uses 1 clone
        # while allow_remat=False falls back to spilling (used_spill=True, remat_clones=0).
        g = augment_puzzles([puzzle], [[inc_prog]], max_cross_per_node=0)[0]
        res_no_rm = solve_recipe_graph_cpsat(puzzle, g, time_limit=5.0, allow_remat=False)
        res_rm = solve_recipe_graph_cpsat(puzzle, g, time_limit=5.0, allow_remat=True)
        assert res_rm["improved"] is True
        assert res_rm["used_remat"] is True
        assert res_rm["remat_clones"] == 1
        assert res_rm["new_len"] == 96
        assert res_no_rm["used_remat"] is False
        assert res_rm["new_len"] <= res_no_rm["new_len"]

        out_csv = tmp_path / "remat_out.csv"
        runs_dir = tmp_path / "runs"
        rc = recombine_main([
            "--puzzles", str(puzzles_csv),
            "--inputs", str(inc_csv),
            "--output", str(out_csv),
            "--runs-dir", str(runs_dir),
            "--max-cross-per-node", "0",
            "--workers", "1",
            "--time-per-puzzle", "5.0",
        ])
        assert rc == 0

        rep = verify_submission_csv(puzzles_csv, out_csv)
        assert rep.valid, rep.errors
        assert rep.total_instructions == 96, (
            f"Expected CP-SAT + 1-op remat to drop {len(inc_prog)} -> 96 ops, got {rep.total_instructions}"
        )

        hist = [
            json.loads(ln)
            for ln in (runs_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert len(hist) == 1
        assert hist[0]["remat_compiled_wins"] == 1


class TestTwoOpBridgeAndDonorPrefixInversion:
    """Requirement 4: Fast 2-Op Bridge Recipes & Upgraded Donor-Guided Prefix Inversion."""

    def test_2op_bridge_recipe_synthesis_links_two_basins(self) -> None:
        """Two programs A and B have NO 1-op cross-recipe to target T, but a 2-op bridge
        `(u op1 v) op2 z = T` using an intermediate `m` NOT in either program links them!
        """
        # sv = (3, 5, 7, 11)
        # Program A builds u = 3*7 = 21 -> T1 = 21*21 = 441, and builds T2 = 1000 via bloated 5-op chain
        # Program B builds v = 5*11 = 55 -> T2 = 55*18+10? Simpler:
        #   Let u = 17 (in A: 3*5+2? sv=(2,3,5,7,11): u=2*7+3=17 in A, v=5*11=55 in B, z=7 in sv)
        #   Target T_bridge = (17 + 55) * 11 = 72 * 11 = 792 (where 72 is in NEITHER A nor B!)
        #   Program A builds T_a = 17*2 = 34 (3 ops) + T_b = 55*3 = 165 (bloated 5 ops) + T_bridge = 792 (bloated 5 ops) = 13 ops
        #   Program B builds T_b = 55*3 = 165 (2 ops) + T_a = 34 (bloated 5 ops) + T_bridge = 792 (bloated 5 ops) = 12 ops
        #   With 2-op bridge m = 17 + 55 = 72, T_bridge = 72 * 11 = 792:
        #     u=17 (2 ops), T_a=34 (1 op), v=55 (1 op), T_b=165 (1 op), m=72 (1 op), T_bridge=792 (1 op) = 7 ops!
        puzzle = Puzzle(
            id="two_op_bridge_proof",
            starting_values=(2, 3, 5, 7, 11),
            targets=(34, 165, 792),
            value_limit=10000,
            registers=48,
        )
        # r0=2, r1=3, r2=5, r3=7, r4=11
        prog_a = [
            ["*", 0, 3, 5],   # 14
            ["+", 5, 1, 6],   # 17 (ONLY in A)
            ["*", 6, 0, 7],   # 34 (T_a)
            ["*", 2, 2, 8],   # 25
            ["+", 8, 8, 9],   # 50
            ["+", 9, 9, 10],  # 100
            ["+", 10, 9, 11], # 150
            ["+", 11, 5, 12], # 164
            ["/", 0, 0, 13],  # 1
            ["+", 12, 13, 14],# 165 (T_b, bloated)
            ["+", 14, 14, 15],# 330
            ["+", 15, 15, 16],# 660
            ["+", 16, 10, 17],# 760
            ["+", 17, 7, 18], # 794
            ["-", 18, 0, 19], # 792 (T_bridge, bloated)
        ]
        prog_b = [
            ["*", 2, 4, 5],   # 55 (ONLY in B)
            ["*", 5, 1, 6],   # 165 (T_b)
            ["+", 4, 4, 7],   # 22
            ["+", 7, 3, 8],   # 29
            ["+", 8, 2, 9],   # 34 (T_a)
            ["*", 6, 2, 10],  # 825
            ["-", 10, 9, 11], # 791
            ["/", 0, 0, 12],  # 1
            ["+", 11, 12, 13],# 792 (T_bridge)
        ]
        assert verify_program(puzzle, prog_a).valid
        assert verify_program(puzzle, prog_b).valid
        assert len(prog_a) == 15 and len(prog_b) == 9

        graphs = augment_puzzles([puzzle], [[prog_a, prog_b]])
        assert graphs[0]["valid"] is True
        assert graphs[0]["stats"]["num_bridge_nodes"] >= 1
        assert graphs[0]["stats"]["num_bridge_recipes"] >= 2

        recombined, diags = recombine_puzzles(
            [puzzle], [[prog_a, prog_b]], workers=1, time_per_puzzle=5.0
        )
        vr = verify_program(puzzle, recombined[0])
        assert vr.valid, vr.error
        assert vr.instruction_count <= 7, f"Expected <= 7 ops via 2-op bridge, got {vr.instruction_count}"
        assert diags[0]["improved"] is True

    def test_donor_guided_prefix_inversion_inherits_clean_suffix(self) -> None:
        """Bloated early prefix (3 expensive hard targets built via binary chains) followed by
        a clean 10-op dependent suffix chain of 8 targets that makes the 3 hard targets 2 ops each!
        Proves upgraded Donor-Guided Prefix Inversion inherits the clean suffix sub-DAG and
        wins strictly in isolation (`--no-core-surgery --no-backbone-sa --no-polish`).
        """
        sv = (3, 5, 7, 11, 13, 17, 19, 23)
        # Clean 10-op dependent suffix building 8 targets
        s0 = sv[4] * sv[5]        # 221
        s1 = s0 * sv[6]           # 4199
        s2 = s1 + sv[7]           # 4222
        s3 = s2 * sv[3]           # 46442
        s4 = s3 + s0              # 46663
        s5 = s4 * sv[5]           # 793271
        s6 = s5 + s2              # 797493
        s7 = s6 * sv[6]           # 15152367
        suffix_targets = (s0, s1, s2, s3, s4, s5, s6, s7)

        # 3 hard early targets trivial (2 ops each) once s5, s6, s7 exist!
        h0 = s6 * s5 + sv[1]
        h1 = s7 * s4 + sv[2]
        h2 = s7 * s6 + sv[0]
        early_targets = (h0, h1, h2)
        vl = max(early_targets) * 2 + 10000

        prog: list[list[object]] = [["/", 0, 0, 8]]
        for idx, ht in enumerate(early_targets):
            _append_binary_chain(prog, ht, reg_one=8, reg_acc=9 + idx)
        # Append clean 8-op suffix chain (s0..s7)
        prog.extend([
            ["*", 4, 5, 20],   # s0
            ["*", 20, 6, 21],  # s1
            ["+", 21, 7, 22],  # s2
            ["*", 22, 3, 23],  # s3
            ["+", 23, 20, 24], # s4
            ["*", 24, 5, 25],  # s5
            ["+", 25, 22, 26], # s6
            ["*", 26, 6, 27],  # s7
        ])
        in_len = len(prog)
        assert in_len >= 130

        puzzle = Puzzle(
            id="donor_prefix_inv_proof",
            starting_values=sv,
            targets=early_targets + suffix_targets,
            value_limit=vl,
            registers=48,
        )
        assert verify_program(puzzle, prog).valid

        stats_inv: dict[str, Any] = {}
        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="backbone",
            sa_iters=0,
            time_per_puzzle=6.0,
            seed=42,
            extra_args=("--no-core-surgery", "--no-backbone-sa", "--no-polish"),
            stats_out=stats_inv,
        )[0]
        vr = verify_program(puzzle, opt)
        assert vr.valid, vr.error
        # 8 clean suffix ops + 3*2 hard target ops = 14 ops optimal (allow <= 18)!
        assert vr.instruction_count <= 18, (
            f"Expected Donor-Guided Prefix Inversion to drop {in_len} -> <= 18 ops, got {vr.instruction_count}"
        )
        assert stats_inv.get("basin_wins", {}).get("prefix_inversion", 0) >= 1
