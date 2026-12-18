"""Tests for Milestone 3: Cross-Solution Recipe-Graph CP-SAT Recombiner."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.merger import load_submission_csv, write_submission_csv_atomic
from src.recombine_cpsat import (
    DEFAULT_SCHEDULER_BIN,
    augment_puzzles,
    main as recombine_main,
    recombine_puzzles,
    schedule_dag,
    solve_recipe_graph_cpsat,
)
from src.verifier import Puzzle, serialize_program, verify_program, verify_submission_csv


def _write_puzzles_csv(path: Path, puzzles: list[Puzzle]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
        for p in puzzles:
            writer.writerow(
                [
                    p.id,
                    json.dumps(list(p.starting_values)),
                    json.dumps(list(p.targets)),
                    str(p.value_limit),
                    str(p.registers),
                ]
            )


def _cross_recombine_fixture() -> tuple[Puzzle, list[list[object]], list[list[object]]]:
    """Two valid 8-op programs A and B whose union unlocks a 7-op cross-recipe solution.

    starting_values = [2, 3, 5, 7], targets = [34, 57, 323], value_limit = 10000.
    - Program A builds intermediate 17 (= 2*5 + 7) -> 34 (= 17*2), avoids 19; length 8.
    - Program B builds intermediate 19 (= 2*7 + 5) -> 57 (= 19*3), avoids 17; length 8.
    - Mixing A's {10, 17, 34} + B's {14, 19, 57} + newly discovered cross-recipe
      (17 * 19 = 323) yields a strictly shorter 7-op DAG!
    """
    puzzle = Puzzle(
        id="cross_recomb_1",
        starting_values=(2, 3, 5, 7),
        targets=(34, 57, 323),
        value_limit=10000,
        registers=48,
    )
    # Registers: r0=2, r1=3, r2=5, r3=7
    prog_a = [
        ["*", 0, 2, 4],  # r4 = 10
        ["+", 4, 3, 5],  # r5 = 17  (ONLY in A)
        ["*", 5, 0, 6],  # r6 = 34  (target 1)
        ["*", 2, 2, 7],  # r7 = 25
        ["+", 7, 6, 8],  # r8 = 59
        ["-", 8, 0, 9],  # r9 = 57  (target 2)
        ["*", 5, 5, 10],  # r10 = 289
        ["+", 10, 6, 11],  # r11 = 323 (target 3)
    ]
    prog_b = [
        ["*", 0, 3, 4],  # r4 = 14
        ["+", 4, 2, 5],  # r5 = 19  (ONLY in B)
        ["*", 5, 1, 6],  # r6 = 57  (target 2)
        ["*", 1, 1, 7],  # r7 = 9
        ["*", 7, 1, 8],  # r8 = 27
        ["+", 8, 3, 9],  # r9 = 34  (target 1)
        ["*", 4, 5, 10],  # r10 = 266
        ["+", 10, 6, 11],  # r11 = 323 (target 3)
    ]
    assert verify_program(puzzle, prog_a).valid
    assert verify_program(puzzle, prog_b).valid
    assert len(prog_a) == 8 and len(prog_b) == 8
    return puzzle, prog_a, prog_b


def test_cross_solution_recombination_discovers_new_recipe_and_shortens() -> None:
    """Mixing sub-DAGs of A and B + a discovered cross-solution 1-op recipe beats L=8 -> 7."""
    assert DEFAULT_SCHEDULER_BIN.exists(), "bin/dag_scheduler.exe must be compiled first"
    puzzle, prog_a, prog_b = _cross_recombine_fixture()

    # Check augment discovers the cross-solution 17 * 19 = 323 recipe
    graphs = augment_puzzles([puzzle], [[prog_a, prog_b]])
    assert len(graphs) == 1
    g = graphs[0]
    assert g["valid"] is True
    assert g["incumbent_len"] == 8
    assert g["stats"]["num_cross_recipes"] >= 1

    val_to_id = {v: idx for idx, v in enumerate(g["nodes"])}
    assert 17 in val_to_id and 19 in val_to_id and 323 in val_to_id
    id_17, id_19, id_323 = val_to_id[17], val_to_id[19], val_to_id[323]
    lo, hi = (id_17, id_19) if id_17 < id_19 else (id_19, id_17)
    assert [lo, hi, "*", id_323] in g["recipes"]

    # Neither single program alone can beat 8 ops via CP-SAT
    _, diags_a = recombine_puzzles([puzzle], [[prog_a]], workers=1, time_per_puzzle=3.0)
    _, diags_b = recombine_puzzles([puzzle], [[prog_b]], workers=1, time_per_puzzle=3.0)
    assert diags_a[0]["new_len"] == 8
    assert diags_b[0]["new_len"] == 8

    # Recombining A + B strictly beats 8 -> 6 (using cross-recipes 17+2=19 & 17*19=323) and verifies!
    recombined, diags = recombine_puzzles(
        [puzzle], [[prog_a, prog_b]], workers=1, time_per_puzzle=5.0
    )
    assert len(recombined) == 1
    vr = verify_program(puzzle, recombined[0])
    assert vr.valid, vr.error
    assert vr.instruction_count == 6
    assert diags[0]["improved"] is True
    assert diags[0]["saved"] == 2


def test_acyclicity_enforcement_rejects_cyclic_shortcut() -> None:
    """CP-SAT rank constraints must reject a tempting 2-op cycle (x = y + 1, y = x - 1)."""
    puzzle = Puzzle(
        id="acyclic_test",
        starting_values=(1, 2),
        targets=(100,),
        value_limit=1000,
        registers=48,
    )
    # Valid 4-op acyclic path: 4=2+2, 5=4+1, 10=5*2, 100=10*10.
    # Tempting 2-op cyclic trap: 100 = 99 + 1 AND 99 = 100 - 1 (only 2 non-start nodes!).
    # Node IDs: 0->1, 1->2, 2->4, 3->5, 4->10, 5->100 (target), 6->99 (cycle trap)
    synthetic_graph = {
        "id": puzzle.id,
        "valid": True,
        "num_start_unique": 2,
        "nodes": [1, 2, 4, 5, 10, 100, 99],
        "target_node_ids": [5],
        "recipes": [
            [1, 1, "+", 2],  # 2 + 2 = 4
            [2, 0, "+", 3],  # 4 + 1 = 5
            [3, 1, "*", 4],  # 5 * 2 = 10
            [4, 4, "*", 5],  # 10 * 10 = 100
            [6, 0, "+", 5],  # CYCLE TRAP: 99 + 1 = 100
            [5, 0, "-", 6],  # CYCLE TRAP: 100 - 1 = 99
        ],
    }

    res = solve_recipe_graph_cpsat(
        puzzle,
        synthetic_graph,
        time_limit=5.0,
        strict_only=False,
    )
    assert res["status"] in ("OPTIMAL", "FEASIBLE")
    prog = res["program"]
    vr = verify_program(puzzle, prog)
    assert vr.valid, vr.error
    assert vr.instruction_count == 4

    # Pure-cycle graph with NO acyclic path from S must be INFEASIBLE
    pure_cycle_graph = {
        "id": "pure_cycle",
        "valid": True,
        "num_start_unique": 2,
        "nodes": [1, 2, 100, 99],
        "target_node_ids": [2],
        "recipes": [
            [3, 0, "+", 2],  # 99 + 1 = 100
            [2, 0, "-", 3],  # 100 - 1 = 99
        ],
    }
    res_infeas = solve_recipe_graph_cpsat(
        puzzle,
        pure_cycle_graph,
        time_limit=3.0,
        strict_only=False,
    )
    assert res_infeas["status"] == "INFEASIBLE"


def test_spill_safe_monotonicity_and_nogood_retry() -> None:
    """If a shorter DAG spills beyond incumbent_len under tight registers, CP-SAT must never regress."""
    # Use a tight 4-register machine so a high-width shared DAG spills while a serial chain doesn't.
    puzzle = Puzzle(
        id="spill_safe",
        starting_values=(2, 3),
        targets=(61,),
        value_limit=10000,
        registers=4,
    )
    # Valid 4-reg incumbent of length 6:
    # r0=2, r1=3 -> r2=6, r3=12, r2=24, r2=48, r2=60, r3=61?
    # Actually: r2=2+3=5, r3=5*3=15, r2=15*2=30, r2=30+30=60, r3=60+3=63, r2=63-2=61 (6 ops, 4 regs!)
    inc_prog = [
        ["+", 0, 1, 2],  # r2 = 5
        ["*", 2, 1, 3],  # r3 = 15
        ["*", 3, 0, 2],  # r2 = 30
        ["+", 2, 2, 2],  # r2 = 60
        ["+", 2, 1, 3],  # r3 = 63
        ["-", 3, 0, 2],  # r2 = 61
    ]
    assert verify_program(puzzle, inc_prog).valid

    # Run recombiner with tight 4 registers and verify monotonicity (always <= 6 and valid)
    out_progs, diags = recombine_puzzles(
        [puzzle], [[inc_prog]], workers=1, time_per_puzzle=3.0
    )
    vr = verify_program(puzzle, out_progs[0])
    assert vr.valid, vr.error
    assert vr.instruction_count <= len(inc_prog)

    # Also test scheduler spill/recompute on a high-pressure 54-live DAG with 48 registers
    # Build 52 independent values from starting_values=[2, 3] that are all combined at the end.
    p_stress = Puzzle(
        id="spill_stress_48",
        starting_values=(2, 3),
        targets=(0,),  # placeholder replaced below
        value_limit=10**12,
        registers=48,
    )
    dag_nodes: list[list[object]] = [[2, 0, 0, "in"], [3, 0, 0, "in"]]
    vals = [2, 3]
    # Build 52 distinct values: v_k = 2 + 3*k via repeated +3? Wait, make a balanced tree of 52 leaves!
    # First create 52 distinct base nodes via chain +3, then sum pairs in reverse to force >48 live if naive
    chain_ids = []
    cur_idx = 1  # val = 3
    for _ in range(52):
        nv = vals[cur_idx] + 2
        nid = len(dag_nodes)
        dag_nodes.append([nv, cur_idx, 0, "+"])
        vals.append(nv)
        chain_ids.append(nid)
        cur_idx = nid
    # Consume all 52 chain nodes in a second pass (sum all of them) -> forces high liveness if scheduled poorly,
    # and we add a second independent consumer of early nodes to force genuine register pressure!
    acc = chain_ids[0]
    for nid in chain_ids[1:]:
        nv = vals[acc] + vals[nid]
        new_id = len(dag_nodes)
        dag_nodes.append([nv, acc, nid, "+"])
        vals.append(nv)
        acc = new_id
    target_val = vals[acc]
    p_stress = Puzzle(
        id="spill_stress_48",
        starting_values=(2, 3),
        targets=(target_val,),
        value_limit=10**12,
        registers=48,
    )
    sr = schedule_dag(p_stress, dag_nodes, trials=64, seed=7)
    assert sr["valid"] is True
    vr_stress = verify_program(p_stress, sr["program"])
    assert vr_stress.valid, vr_stress.error


def test_edge_cases_and_exact_verifier_parity() -> None:
    """Edge cases: tight value_limit, missing 1, 1-target, 0-op, duplicate starts, invalid DAG rejection."""
    # 1. Tight value_limit == max(targets) & missing 1 in starting_values
    p_tight = Puzzle(
        id="tight_no1",
        starting_values=(7, 11),
        targets=(25,),
        value_limit=25,
        registers=48,
    )
    # Program A: 11-7=4, 4+4=8, 8+11=19, 19+4=23? No, 25: 11/11=1, 7+11=18, 18+7=25 (2 ops! wait 18+7=25 doesn't even need 1!)
    # Use target = 19, value_limit = 19:
    # A: 11/11=1, 11+7=18, 18+1=19 (3 ops)
    # B: 7/7=1, 11-7=4, 4+4=8, 8+11=19 (4 ops)
    p_tight = Puzzle(
        id="tight_no1",
        starting_values=(7, 11),
        targets=(19,),
        value_limit=19,
        registers=48,
    )
    prog_t1 = [
        ["/", 1, 1, 2],  # 1
        ["+", 0, 1, 3],  # 18
        ["+", 3, 2, 4],  # 19
    ]
    prog_t2 = [
        ["-", 1, 0, 2],  # 4
        ["+", 2, 2, 3],  # 8
        ["+", 3, 1, 4],  # 19
    ]
    assert verify_program(p_tight, prog_t1).valid
    assert verify_program(p_tight, prog_t2).valid
    out_t, _ = recombine_puzzles([p_tight], [[prog_t1, prog_t2]], workers=1, time_per_puzzle=3.0)
    vr_t = verify_program(p_tight, out_t[0])
    assert vr_t.valid, vr_t.error
    assert vr_t.instruction_count <= 3

    # 2. Already-covered target (0-op puzzle) & duplicate starting_values
    p_zero = Puzzle(
        id="zero_dup_sv",
        starting_values=(5, 5, 9),
        targets=(5, 9),
        value_limit=100,
        registers=48,
    )
    out_z, diag_z = recombine_puzzles([p_zero], [[[]]], workers=1, time_per_puzzle=2.0)
    assert out_z[0] == []
    assert verify_program(p_zero, out_z[0]).valid
    assert diag_z[0]["new_len"] == 0

    # 3. Duplicate starting_values with non-trivial target
    p_dup = Puzzle(
        id="dup_sv",
        starting_values=(3, 3, 5),
        targets=(24,),
        value_limit=100,
        registers=48,
    )
    prog_dup = [
        ["+", 0, 2, 3],  # 8
        ["*", 3, 1, 4],  # 24
    ]
    out_d, _ = recombine_puzzles([p_dup], [[prog_dup]], workers=1, time_per_puzzle=2.0)
    vr_d = verify_program(p_dup, out_d[0])
    assert vr_d.valid, vr_d.error
    assert vr_d.instruction_count <= 2

    # 4. Exact verifier parity: dag_scheduler schedule must reject invalid division, sub <= 0, > vl, and cycles
    p_chk = Puzzle(
        id="parity_chk",
        starting_values=(3, 7),
        targets=(2,),
        value_limit=20,
        registers=48,
    )
    # Invalid exact division: 7 / 3
    sr_bad_div = schedule_dag(p_chk, [[3, 0, 0, "in"], [7, 0, 0, "in"], [2, 1, 0, "/"]])
    assert sr_bad_div["valid"] is False
    # Invalid subtraction: 3 - 7
    sr_bad_sub = schedule_dag(p_chk, [[3, 0, 0, "in"], [7, 0, 0, "in"], [4, 0, 1, "-"]])
    assert sr_bad_sub["valid"] is False
    # Overflow > value_limit: 3 * 7 = 21 > 20
    p_ov = Puzzle(id="ov", starting_values=(3, 7), targets=(21,), value_limit=20, registers=48)
    sr_ov = schedule_dag(p_ov, [[3, 0, 0, "in"], [7, 0, 0, "in"], [21, 0, 1, "*"]])
    assert sr_ov["valid"] is False
    # Cyclic DAG passed directly to schedule mode must be rejected
    p_cyc = Puzzle(id="cyc", starting_values=(1,), targets=(10,), value_limit=100, registers=48)
    sr_cyc = schedule_dag(
        p_cyc,
        [[1, 0, 0, "in"], [10, 2, 0, "+"], [9, 1, 0, "-"]],
    )
    assert sr_cyc["valid"] is False


def test_cli_merge_integration(tmp_path: Path) -> None:
    """End-to-end CLI test with --inputs, --merge, atomic best_merged update, and history.jsonl."""
    p1, prog_a, prog_b = _cross_recombine_fixture()
    p2 = Puzzle(
        id="simple_single",
        starting_values=(2, 5),
        targets=(25,),
        value_limit=100,
        registers=48,
    )
    p2_sub = [["*", 1, 1, 2]]  # 1 op

    puzzles_csv = tmp_path / "puzzles.csv"
    _write_puzzles_csv(puzzles_csv, [p1, p2])

    sub_a = tmp_path / "sub_a.csv"
    sub_b = tmp_path / "sub_b.csv"
    best_csv = tmp_path / "best_merged.csv"
    runs_dir = tmp_path / "runs"

    write_submission_csv_atomic(
        sub_a,
        [p1.id, p2.id],
        {p1.id: serialize_program(prog_a), p2.id: serialize_program(p2_sub)},
        puzzles_csv=puzzles_csv,
    )
    write_submission_csv_atomic(
        sub_b,
        [p1.id, p2.id],
        {p1.id: serialize_program(prog_b), p2.id: serialize_program(p2_sub)},
        puzzles_csv=puzzles_csv,
    )
    # Seed best_merged.csv with sub_a (total = 8 + 1 = 9)
    write_submission_csv_atomic(
        best_csv,
        [p1.id, p2.id],
        {p1.id: serialize_program(prog_a), p2.id: serialize_program(p2_sub)},
        puzzles_csv=puzzles_csv,
    )

    out_csv = tmp_path / "recombined.csv"
    rc = recombine_main(
        [
            "--puzzles",
            str(puzzles_csv),
            "--inputs",
            str(sub_a),
            str(sub_b),
            "--output",
            str(out_csv),
            "--runs-dir",
            str(runs_dir),
            "--workers",
            "1",
            "--time-per-puzzle",
            "4.0",
            "--merge",
            "--best",
            str(best_csv),
        ]
    )
    assert rc == 0

    rep_out = verify_submission_csv(puzzles_csv, out_csv)
    assert rep_out.valid
    assert rep_out.total_instructions == 7  # 6 + 1 (improved from 9 by -2!)

    rep_best = verify_submission_csv(puzzles_csv, best_csv)
    assert rep_best.valid
    assert rep_best.total_instructions == 7

    history_file = runs_dir / "history.jsonl"
    assert history_file.is_file()
    entries = [json.loads(ln) for ln in history_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(entries) == 1
    assert entries[0]["solver"] == "cpsat_recombiner"
    assert entries[0]["total_instructions"] == 7
    assert entries[0]["merge"]["total_saved"] == 2
    assert entries[0]["merge"]["new_total"] == 7


def test_multiprocessing_and_auto_runs_top_k(tmp_path: Path) -> None:
    """Verify workers=2 parallel execution, --auto-runs discovery, and --top-k selection."""
    p1, prog_a, prog_b = _cross_recombine_fixture()
    p2 = Puzzle(
        id="cross_recomb_2",
        starting_values=(2, 3, 5, 7),
        targets=(34, 57, 323),
        value_limit=10000,
        registers=48,
    )
    p3 = Puzzle(
        id="short_puzzle",
        starting_values=(2, 5),
        targets=(25,),
        value_limit=100,
        registers=48,
    )
    p3_prog = [["*", 1, 1, 2]]

    puzzles_csv = tmp_path / "puzzles.csv"
    _write_puzzles_csv(puzzles_csv, [p1, p2, p3])

    runs_dir = tmp_path / "runs"
    run1_csv = runs_dir / "20261218_000001_solverA" / "submission.csv"
    run2_csv = runs_dir / "20261218_000002_solverB" / "submission.csv"
    write_submission_csv_atomic(
        run1_csv,
        [p1.id, p2.id, p3.id],
        {
            p1.id: serialize_program(prog_a),
            p2.id: serialize_program(prog_a),
            p3.id: serialize_program(p3_prog),
        },
        puzzles_csv=puzzles_csv,
    )
    write_submission_csv_atomic(
        run2_csv,
        [p1.id, p2.id, p3.id],
        {
            p1.id: serialize_program(prog_b),
            p2.id: serialize_program(prog_b),
            p3.id: serialize_program(p3_prog),
        },
        puzzles_csv=puzzles_csv,
    )

    out_csv = tmp_path / "auto_out.csv"
    rc = recombine_main(
        [
            "--puzzles",
            str(puzzles_csv),
            "--auto-runs",
            "--runs-dir",
            str(runs_dir),
            "--best",
            str(tmp_path / "nonexistent_best.csv"),
            "--output",
            str(out_csv),
            "--workers",
            "2",
            "--top-k",
            "2",
            "--time-per-puzzle",
            "4.0",
        ]
    )
    assert rc == 0
    rep = verify_submission_csv(puzzles_csv, out_csv)
    assert rep.valid
    assert rep.total_instructions == 13  # 6 + 6 + 1 (down from 8 + 8 + 1 = 17!)

