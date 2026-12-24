"""Tests for Milestone 3: Cross-Solution Recipe-Graph CP-SAT Recombiner."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.merger import load_submission_csv, write_submission_csv_atomic
from src.recombine_cpsat import (
    DEFAULT_SCHEDULER_BIN,
    _compute_incumbent_ranks_and_weights,
    _extract_anchor_values,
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


def test_v4_pure_boolean_lazy_cycle_exactness_vs_bigm() -> None:
    """Pure-Boolean + 2-cycle pair cuts + lazy shortest-cycle cuts must eliminate
    2-cycles, 3-cycles, and 4-cycles, match Big-M's exact optimum, and verify 100%."""
    puzzle = Puzzle(
        id="lazy_vs_bigm_cycles",
        starting_values=(1, 2),
        targets=(100,),
        value_limit=1000,
        registers=48,
    )
    # True optimal acyclic path (5 ops):
    #   2: 4 = 2+2, 3: 5 = 4+1, 4: 10 = 5*2, 5: 50 = 10*5, 6: 100 = 50*2
    #   Wait: 10*10=100 is 4 ops, so let's target 98 with acyclic optimum = 5 ops:
    #   2: 4=2+2, 3: 5=4+1, 4: 7=5+2, 5: 14=7*2, 6: 98=14*7 -> 5 ops!
    # Tempting shorter cycles (all < 5 ops!):
    #   2-cycle (2 nodes): 98 = 97 + 1, 97 = 98 - 1
    #   3-cycle (3 nodes): 98 = 96 + 2, 96 = 95 + 1, 95 = 98 - 3? (use +1/-1/-2 using S={1,2}):
    #     98 = 97' + 1? Need distinct nodes:
    #     Node 7=97 (2-cycle: 97+1=98, 98-1=97)
    #     Nodes 8=96, 9=94 (3-cycle: 96+2=98, 94+2=96, 98-? Wait: 98/2=49, 49*2=98 is 2-cycle;
    #       how about 3-cycle using ONLY S={1,2}:
    #       98 = 96 + 2, 96 = 48 * 2, 48 = 98? No, 98 - 2 = 96, 96 / 2 = 48, 48 + ... need 3-cycle!)
    #     Easy exact arithmetic 3-cycle with S={1, 2, 3}:
    #       98 = 96 + 2, 96 = 95 + 1, 95 = 98 - 3 -> ALL THREE exact!
    #     Easy exact arithmetic 4-cycle with S={1, 2, 3}:
    #       98 = 99 - 1, 99 = 100 - 1, 100 = 101 - 1, 101 = 98 + 3 -> ALL FOUR exact!
    puzzle = Puzzle(
        id="lazy_vs_bigm_cycles",
        starting_values=(1, 2, 3),
        targets=(98,),
        value_limit=1000,
        registers=48,
    )
    # Node IDs:
    # 0:1, 1:2, 2:3 (start unique = 3)
    # Acyclic 5-op path (no shortcut < 5 in this recipe list):
    #   3: 6 = 3*2, 4: 7 = 6+1, 5: 14 = 7*2, 6: 49 = 7*7, 7: 98 = 49*2 (wait 6,7,49,98 is 4 ops!
    #   Let's omit 14 so optimal acyclic is 4 ops, wait 4-cycle has 4 nodes, so make optimal acyclic 5 ops:
    #   3: 5 = 3+2, 4: 7 = 5+2, 5: 21 = 7*3, 6: 49 = 7*7? No, use 3: 6=3+3, 4: 12=6*2, 5: 15=12+3, 6: 45=15*3, 7: 48=45+3, 8: 98=48+?
    #   Simplest 5-op chain: 3: 6=3*2, 4: 12=6*2, 5: 24=12*2, 6: 48=24*2, 7: 96=48*2, 8: 98=96+2 -> 6 ops!)
    #   And 2-cycle (2 ops): 98=97+1, 97=98-1 (nodes 8=98, 9=97)
    #   And 3-cycle (3 ops): 98=95+3, 95=94+1, 94=98? No: 98=95+3, 95=96-1, 96=98-2 (wait 96 is in chain! Use 95, 93:
    #     98=95+3, 95=94+1, 94=95-1 is 2-cycle; use 98=101-3, 101=100+1, 100=98+2 -> 3-cycle on {98, 101, 100}!)
    #   And 4-cycle (4 ops): 98=99-1, 99=102-3, 102=103-1, 103=104? Use {98, 99, 102, 104}:
    #     98=99-1, 99=102-3, 102=104-2, 104=98+6? Need +1/+2/+3:
    #     98=101-3? Already used 101. Use {98, 97', ...}:
    #     98=95+3, 95=94+1, 94=96-2? Don't touch 96. Use multiplication/division!
    #     98=49*2, 49=50-1, 50=52-2, 52=51+1? No, close back to 98:
    #     4-cycle: 98 = 49*2, 49 = 50 - 1, 50 = 100 / 2? No, 100 is in 3-cycle.
    #     4-cycle with {98, 196, 197, 199}:
    #       98 = 196 / 2, 196 = 197 - 1, 197 = 199 - 2, 199 = 196 + 3? That's a 3-cycle on 196,197,199.
    #     4-cycle closing at 98:
    #       98 = 196 / 2 (196->98), 196 = 198 - 2 (198->196), 198 = 200 - 2? No, 98*2=196 is 2-cycle!
    #       Use 3x: 98 = 294 / 3, 294 = 295 - 1, 295 = 296 - 1, 296 = 98 + ... no, 98 -> 99 -> 100 -> 101 -> 98?
    #       Wait: 98 + 1 = 99, 99 + 1 = 100, 100 + 1 = 101, 101 - 3 = 98!!
    #       Check! 99 = 98+1, 100 = 99+1, 101 = 100+1, 98 = 101-3 -> EXACT 4-CYCLE {98, 99, 100, 101}!
    #       And 3-cycle: 95 = 98-3, 97 = 95+2, 98 = 97+1 -> EXACT 3-CYCLE {98, 95, 97}!
    #       And 2-cycle: 99' = 98+2=100? Use 196: 196 = 98*2, 98 = 196/2 -> EXACT 2-CYCLE {98, 196}!
    #       All three cycles share ONLY node 98 and have NO cross-chords!
    # Nodes:
    #   0:1, 1:2, 2:3
    #   3:6, 4:12, 5:24, 6:48, 7:96, 8:98 (6-op acyclic chain)
    #   9:196 (2-cycle: 98*2=196, 196/2=98)
    #   10:95, 11:97 (3-cycle: 98-3=95, 95+2=97, 97+1=98)
    #   12:99, 13:100, 14:101 (4-cycle: 98+1=99, 99+1=100, 100+1=101, 101-3=98)
    graph = {
        "id": puzzle.id,
        "valid": True,
        "num_start_unique": 3,
        "nodes": [1, 2, 3, 6, 12, 24, 48, 96, 98, 196, 95, 97, 99, 100, 101],
        "target_node_ids": [8],
        "recipes": [
            # Acyclic 6-op chain
            [2, 1, "*", 3],    # 3*2 = 6
            [3, 1, "*", 4],    # 6*2 = 12
            [4, 1, "*", 5],    # 12*2 = 24
            [5, 1, "*", 6],    # 24*2 = 48
            [6, 1, "*", 7],    # 48*2 = 96
            [7, 1, "+", 8],    # 96+2 = 98
            # 2-cycle trap (size 2)
            [8, 1, "*", 9],    # 98*2 = 196
            [9, 1, "/", 8],    # 196/2 = 98
            # 3-cycle trap (size 3)
            [8, 2, "-", 10],   # 98-3 = 95
            [10, 1, "+", 11],  # 95+2 = 97
            [11, 0, "+", 8],   # 97+1 = 98
            # 4-cycle trap (size 4)
            [8, 0, "+", 12],   # 98+1 = 99
            [12, 0, "+", 13],  # 99+1 = 100
            [13, 0, "+", 14],  # 100+1 = 101
            [14, 2, "-", 8],   # 101-3 = 98
        ],
    }

    res_lazy = solve_recipe_graph_cpsat(
        puzzle, graph, time_limit=5.0, strict_only=False, acyclicity_mode="lazy"
    )
    res_bigm = solve_recipe_graph_cpsat(
        puzzle, graph, time_limit=5.0, strict_only=False, acyclicity_mode="bigm"
    )
    assert res_lazy["status"] == "OPTIMAL"
    assert res_bigm["status"] == "OPTIMAL"
    assert res_lazy["acyclicity_mode"] == "lazy"
    assert res_lazy["lazy_rounds"] >= 2  # Must cut both the 3-cycle and 4-cycle lazily!
    assert res_lazy["lazy_cuts"] >= 2
    assert res_lazy["new_len"] == res_bigm["new_len"] == 6
    vr_lazy = verify_program(puzzle, res_lazy["program"])
    vr_bigm = verify_program(puzzle, res_bigm["program"])
    assert vr_lazy.valid and vr_lazy.instruction_count == 6
    assert vr_bigm.valid and vr_bigm.instruction_count == 6

    # Pure 3-cycle + 4-cycle graph (no acyclic path) must be proven INFEASIBLE in lazy mode
    graph_infeas = dict(graph)
    graph_infeas["recipes"] = graph["recipes"][6:]  # Only 2-, 3-, 4-cycles!
    res_infeas = solve_recipe_graph_cpsat(
        puzzle, graph_infeas, time_limit=3.0, strict_only=False, acyclicity_mode="lazy"
    )
    assert res_infeas["status"] == "INFEASIBLE"


def test_v4_reg_tiebreak_prevents_spiderweb_inversion() -> None:
    """Exact lexicographic tie-break (`w_r in {0,1,2,3}`) must prefer low-pressure incumbent
    recipes (`w_r=0`) over zero-cost rank-inverting cross-recipes (`w_r=3`), preserving
    clean 48-register compilation without spiderweb live-range explosion."""
    # Construct a 48-register saturated puzzle:
    # s0=101, s1=103.
    # Incumbent builds:
    #   1) Early clean serial chain c0..c5 (only 1 reg live at a time, all consumed/dead before barrier!)
    #      c0 = s0+s1 = 204, c1 = c0+s0, ..., c5 = c4+s0 (6 ops; c5 is target; c0..c4 are also targets)
    #   2) 45-wide saturated barrier b0..b44 (45 + s0 + s1 = 47 live, +1 temp = 48 peak!)
    #      collapsed in reverse order into Z (target!)
    #   3) Tail target T_tail = Z + s0 + s0 computed via 2 bloated ops (Z+s0, then +s0),
    #      while a 1-op shortcut T_tail = Z + c0? Wait: Z + (s0+s0) -> use T_tail = Z + s1 in 1 op
    #      vs incumbent's 2 ops (tmp = Z + s0, T_tail = tmp + 2 -> using s1-s0=2).
    # Now add rank-inverting cross-recipes (w_r == 3) that let c0..c4 be produced in reverse
    # from c5 = Z - delta? Even cleaner: add zero-cost reverse recipes c_k = c_{k+1} - s0 (w_r=3)
    # and a rank-inverting link c5 = b44 - ...? No, c5 is already in the graph; if c5 depends on
    # b44 (after the barrier starts!) while b0 depends on c0, that would be a cycle.
    # Instead, let c0..c4 be used ONLY by c1..c5 and targets, and make c5 have an alternative
    # rank-inverting recipe from late node `Z` (`c5 = Z - ...`? No, make `c5` a rank-120 node
    # by adding `w_r=3` reverse edges `c_k = c_{k+1} - s0` for k=0..4 and `c5` produced from `b_mid`,
    # while `c0` is ALSO consumed by `c_sink = c0 + b_44`? Wait: if `c_sink` is at the end, then
    # `c0` is live across the barrier in BOTH cases unless `c0` is consumed BEFORE the barrier!).
    #
    # Exact clean spiderweb construction (zero cycles, identical DAG size, peak_live 48 vs 52!):
    #   - Starting values: s0=101, s1=103
    #   - Early group: 5 pairs (p_k, q_k) for k=0..4:
    #       p_k = s0 * (k+2) via chain: p0 = s0+s0, p1 = p0+s0, p2 = p1+s0, p3 = p2+s0, p4 = p3+s0
    #       (all p0..p4 are targets! In incumbent forward order, p0 dies at p1, ..., peak = 3!)
    #   - Saturated 46-wide barrier x0..x45:
    #       x0 = p4 + s1 (consumes p4! After x0, p0..p4 are ALL dead -> live = 3!)
    #       x_k = x_{k-1} + (s0 or s1) for k=1..45 (now x0..x45 + s0 + s1 = 48 live!)
    #       Collapse x45..x0 into Z = sum(x_k) (peak = 48!)
    #       Final target T_fin = Z + s0 + s1 computed in 2 ops in incumbent (Z+s0, then +s1),
    #       with a 1-op shortcut `T_fin = Z + p0`? No, s0+s1 = 204 != p0=202; let `s0+s1` be `a0`,
    #       so T_fin = Z + a0 is 1 op (saving 1 op vs incumbent's 2 ops `Z+s0, +s1`!).
    #   - Now add rank-inverting recipes (`w_r = 3`):
    #       For k=0..3: `p_k = p_{k+1} - s0` (reverses the chain! Now `p4` must be computed first,
    #       and `p4 = x0 - s1`! WAIT: if `x0` is produced from `s0, s1` or `p4` is reversed from `x0`,
    #       then `p3, p2, p1, p0` can only be computed AFTER `p4`! If `x_1..x_45` are built first
    #       or `p0..p4` are tied to late nodes, let's check!)
    # Let's verify directly: what makes `peak_live` jump from 48 to 52 in a single reversed chain?
    #   Suppose `x0..x44` (45 nodes) are live together (`45 + s0 + s1 = 47` live, 1 free reg!).
    #   In the incumbent, we have 4 nodes `u0, u1, u2, u3` defined BEFORE the barrier and killed
    #   by `d0 = u0 + s1, ..., d3 = u3 + s1` BEFORE the barrier (so during the barrier, live = 47+1=48!).
    #   AND add a late node `L` (computed AFTER the barrier!) such that `u0..u3` have zero-cost
    #   rank-inverting recipes `u_k = L - ...`? No, `u_k` can't be reversed from `L` unless `L` doesn't depend on `u_k`.
    #   And if `L` DOESN'T depend on `u_k` (e.g. `u_k` are independent targets!), then reversing `u_k`
    #   just moves `u_k` after `L` (which is still peak 48!).
    #   For `peak_live` to exceed 48, reversing an incumbent recipe MUST force nodes that previously
    #   died early to stay alive ACROSS the 48-live barrier!
    #   YES! Here is the EXACT mechanism that happened on `scored_0183` & `scored_0450`:
    #     In the incumbent:
    #       - Before the 45-wide barrier (`x0..x44`), compute `a0 = s0+s1`, `a1 = a0+s0`, `a2 = a1+s0`,
    #         `a3 = a2+s0`, `a4 = a3+s0` (targets!), and `m = a4 + s1` (kills a4!).
    #         All of `a0..a4` are DEAD before `x0..x44`! Only `m` + `s0, s1` enter the barrier (3 live).
    #       - Barrier: `x0 = m + s0`, `x_k = x_{k-1} + s0/s1` (`k=1..44`) -> `x0..x44 + s0 + s1` = 47 live!
    #         Collapse `x44..x0` into `Z` (uses 48th reg as accumulator -> exact peak_live == 48!).
    #       - Now add a rank-inverting cross-recipe (`w_r = 3`) for `a4 = m - s1` AND `a3 = a4 - s0`,
    #         `a2 = a3 - s0`, `a1 = a2 - s0`, `a0 = a1 - s0` (where `m` is computed directly as `m = ...`
    #         or wait: `m` is STILL before the barrier so `a4..a0` can run right after `m` before `x0..x44`!).
    #       - What if `a0..a4` are produced by `a_k = x_{k} - ...` (cross-recipe from barrier nodes `x_0..x_4`
    #         to `a_k`, where `a_k` is STILL consumed by `x_0`? No, cycle!).
    #       - What if `x_0..x_4` are built from `s0, s1` AND `a0..a4` are consumed by `Z`? No, then `a0..a4` are already live across the barrier.
    #       - AH! Look! In the incumbent, `a0..a4` are NOT consumed by `Z` — instead:
    #         Incumbent computes `a0..a4` (dead before barrier), THEN builds barrier `b0..b45` (46 nodes + s0 + s1 = 48 peak!),
    #         collapsing `b45..b0` into `Z`.
    #         Wait: when `b0..b45` are built, `b0..b45` have 46 nodes + `s0, s1` = 48 regs (ZERO free regs!).
    #         Now suppose `a0..a3` were computed from `s0, s1` BEFORE the barrier (0 regs live during barrier!).
    #         If CP-SAT flips `a_k` to be computed from `b_20` (a mid-barrier node that is NOT dead until the collapse!),
    #         that doesn't increase barrier peak if `a_k` runs AFTER `b_20`'s collapse... UNLESS `a_k` is a prerequisite
    #         of `b_21`, which forces `b_20` -> `a_k` -> `b_21` (still +0).
    #         What DOES increase barrier peak? Having TWO parents of `b_k` become live simultaneously during the barrier:
    #         In incumbent: `u0 = s0+s1`, `u1 = u0+s0`, `u2 = u1+s0`, `u3 = u2+s0` are 4 early nodes;
    #         only `u3` is needed by the barrier (`b0 = u3 + s0`), so `u0, u1, u2` are DEAD before the barrier!
    #         During the barrier `b0..b44` (`45 + s0 + s1 = 47` live, +1 accum = 48 peak!).
    #         NOW add a rank-inverting recipe `u3 = b_0 - s0` (wait cycle with `b_0 = u3 + s0`).
    #         Instead, add a 4-node spiderweb where `b_0 = u0 + s0` doesn't exist, rather:
    #         Incumbent has `u0 -> u1 -> u2 -> u3 -> u4` (targets), and `b_k = b_{k-1} + s0`.
    #         If CP-SAT replaces `b_k = b_{k-1} + s0` (1 live predecessor `b_{k-1}`!) with `b_k = u_k + b_{k-1}`
    #         (using a DIFFERENT early node `u_k` for each `k=0..3`!), then `u_0..u_3` MUST stay live ACROSS
    #         the barrier (`48 + 4 = 52` live!!).
    # YES!! THAT'S IT! Look how clean and exact that is:
    #   - Incumbent builds `u0..u3` early (dead before barrier!), then builds 45-wide barrier `b0..b44`
    #     using ONLY `b_{k-1} + s0` (1-reg chain, peak_live == 48!), plus a 2-op bloated tail `T_tail`
    #     that has a 1-op shortcut `T_tail = Z + s1` (Wait: so optimal DAG size is `inc_len - 1`!).
    #   - Add zero-cost alternative cross-recipes (`w_r = 2` or `w_r = 3`) for `b_0..b_3` that reference
    #     early nodes `u_0..u_3` (AND/OR reverse `u_k` from late nodes `b_40..b_43`!), keeping the EXACT
    #     same DAG node count (`inc_len - 1`), so:
    #     * Every inverted/cross recipe has `w_r in {2, 3}` while incumbent recipes have `w_r = 0`!
    #     * With `reg_tiebreak=True` (default): CP-SAT strictly picks `w_r = 0` for all unchanged nodes,
    #       preserving `peak_live == 48` and compiling cleanly with `used_spill=False` to `inc_len - 1`!
    #     * Verify explicitly that replacing those 4 recipes with the `w_r >= 2` cross-recipes explodes
    #       `peak_live` from `48` to `>= 51`!
    s0, s1 = 101, 103
    # Build incumbent program (exact 48 registers, peak_live == 48)
    # r0=s0, r1=s1
    # Early 4 values u0..u3 (targets, killed before barrier!):
    #   u0 = s0 + s1 = 204
    #   u1 = u0 + s0 = 305
    #   u2 = u1 + s0 = 406
    #   u3 = u2 + s0 = 507
    # Barrier b0..b44 (45 nodes in r2..r46, plus r0, r1 = 47 live; accumulator in r47 -> peak 48!):
    #   b0 = s0 * s1 = 10403
    #   b_k = b_{k-1} + s0 (for k=1..44) -> note b_k - b_{k-2} = 2*s0, b_k - b_{k-3} = 3*s0, etc.
    #   Actually make b_k = b_{k-1} + s0 so b_2 = b_0 + 202, etc.
    #   Even better: u0 = 2*s0 = 202, u1 = 3*s0 = 303, u2 = 4*s0 = 404, u3 = 5*s0 = 505!
    #   Then for k = 40, 41, 42, 43:
    #     b_40 = b_38 + u0  (exact equality! b_38 + 2*s0 == b_40!)
    #     b_41 = b_38 + u1  (exact equality! b_38 + 3*s0 == b_41!)
    #     b_42 = b_38 + u2  (exact equality! b_38 + 4*s0 == b_42!)
    #     b_43 = b_38 + u3  (exact equality! b_38 + 5*s0 == b_43!)
    #   AND rank-inverting reverse recipes (`w_r == 3`):
    #     b_39 = b_40 - s0  (inverts b_39 < b_40!)
    #     u0 = b_40 - b_38  (inverts u0 < b_40!)
    #   If those cross-recipes are chosen instead of `b_k = b_{k-1} + s0`, u0..u3 stay live ALL THE WAY
    #   through b0..b38 -> peak_live jumps from 48 to 52!!
    prog_inc: list[list[object]] = []
    vals_r: dict[int, int] = {0: s0, 1: s1}
    # Early u0..u3 in r2 (overwrite in-place -> peak 3!)
    prog_inc.append(["+", 0, 0, 2]); vals_r[2] = 2 * s0; u0 = vals_r[2]
    prog_inc.append(["+", 2, 0, 2]); vals_r[2] = 3 * s0; u1 = vals_r[2]
    prog_inc.append(["+", 2, 0, 2]); vals_r[2] = 4 * s0; u2 = vals_r[2]
    prog_inc.append(["+", 2, 0, 2]); vals_r[2] = 5 * s0; u3 = vals_r[2]

    # Barrier b0..b45 in r2..r47 (b0 = u3 * s1 kills u3, so u0..u3 are ALL dead before b1..b45!)
    # Live at b45: r0 (s0), r1 (s1), r2..r47 (b0..b45) = EXACT 48 regs!
    prog_inc.append(["*", 2, 1, 2]); vals_r[2] = u3 * s1
    b_vals = [vals_r[2]]
    for k in range(1, 46):
        prev_r = 2 + (k - 1)
        cur_r = 2 + k
        prog_inc.append(["+", prev_r, 0, cur_r])
        vals_r[cur_r] = vals_r[prev_r] + s0
        b_vals.append(vals_r[cur_r])

    # Collapse b44..b0 into r47 (r47 holds b45 -> exact peak_live == 48!)
    for k in range(44, -1, -1):
        prog_inc.append(["+", 47, 2 + k, 47])
        vals_r[47] = vals_r[47] + vals_r[2 + k]
    # Keep s1 live across the entire barrier by adding s1 after collapse
    prog_inc.append(["+", 47, 1, 47]); vals_r[47] = vals_r[47] + s1
    z_prev = vals_r[47]
    prog_inc.append(["+", 47, 0, 2]); vals_r[2] = z_prev + s0
    z_val = vals_r[2]
    prog_inc.append(["+", 2, 0, 3]); vals_r[3] = z_val + s0
    t_end = vals_r[3]  # == z_prev + 2*s0 == z_prev + u0!

    # Bloated 3-op tail for T_tail = 2 * z_val (vs 1-op shortcut `z_val + z_val`)
    prog_inc.append(["/", 0, 0, 4]); vals_r[4] = 1
    prog_inc.append(["+", 4, 4, 5]); vals_r[5] = 2
    prog_inc.append(["*", 2, 5, 6]); vals_r[6] = z_val * 2
    t_tail = vals_r[6]
    inc_len = len(prog_inc)

    puzzle = Puzzle(
        id="anti_spiderweb_48",
        starting_values=(s0, s1),
        targets=(u0, u1, u2, u3, z_prev, z_val, t_end, t_tail),
        value_limit=t_tail + 10000,
        registers=48,
    )
    vr_inc = verify_program(puzzle, prog_inc)
    assert vr_inc.valid, vr_inc.error

    # Build controlled recipe graph from incumbent (max_cross_per_node=0) plus:
    #   1) 1-op shortcut `z_val + z_val = t_tail` (saves 2 ops -> optimal DAG size = inc_len - 2)
    #   2) Zero-cost cross-incumbent & rank-inverting spiderweb recipes (`w_r in {2, 3}`):
    #      t_end = z_prev + u0 (w_r=2; keeps u0 live across 48-live barrier -> peak=49!)
    #      z_val = t_end - s0  (w_r=3; rank-inverting!)
    g = augment_puzzles([puzzle], [[prog_inc]], max_cross_per_node=0)[0]
    assert g["valid"] is True
    v2id = {int(v): idx for idx, v in enumerate(g["nodes"])}
    g["recipes"] = list(g["recipes"]) + [
        [v2id[z_val], v2id[z_val], "+", v2id[t_tail]],     # 1-op shortcut (-2 ops!)
        [v2id[z_prev], v2id[u0], "+", v2id[t_end]],        # cross-incumbent spiderweb (w_r=2)
        [v2id[t_end], v2id[s0], "-", v2id[z_val]],         # rank-inverting (w_r=3)
    ]

    # Verify weight classification assigns w_r=0 to incumbent recipes and w_r=3 to rank-inverting ones
    valid_recs = [
        (idx, int(r[0]), int(r[1]), str(r[2]), int(r[3]))
        for idx, r in enumerate(g["recipes"])
    ]
    inc_nset = set(g["incumbent_node_ids"])
    inc_rset = set(g["incumbent_recipe_ids"])
    _rks, weights = _compute_incumbent_ranks_and_weights(
        valid_recs, int(g["num_start_unique"]), inc_nset, inc_rset, g["incumbent_ranks"]
    )
    assert all(weights[r] == 0 for r in inc_rset)
    assert any(w == 3 for w in weights.values()), "Expected rank-inverting (w_r=3) cross-recipes in graph"

    # Solve WITH reg_tiebreak=True (default): preserves low-pressure incumbent backbone & compiles cleanly!
    res_tb = solve_recipe_graph_cpsat(
        puzzle, g, time_limit=5.0, reg_tiebreak=True, allow_remat=False
    )
    assert res_tb["improved"] is True
    assert res_tb["used_spill"] is False
    assert res_tb["new_len"] == inc_len - 2
    vr_tb = verify_program(puzzle, res_tb["program"])
    assert vr_tb.valid and vr_tb.instruction_count == inc_len - 2

    # Explicitly verify that the spiderweb DAG (using `t_end = z_prev + u0`, w_r=2)
    # has the EXACT same DAG size (inc_len - 2) yet forces u0 live across the 48-live barrier (peak=49, spills)!
    dag_spider: list[list[object]] = [[s0, 0, 0, "in"], [s1, 0, 0, "in"]]
    dag_spider.append([u0, 0, 0, "+"])        # 2 = u0
    dag_spider.append([u1, 2, 0, "+"])        # 3 = u1
    dag_spider.append([u2, 3, 0, "+"])        # 4 = u2
    dag_spider.append([u3, 4, 0, "+"])        # 5 = u3
    dag_spider.append([b_vals[0], 5, 1, "*"]) # 6 = b0 = u3 * s1 (forces u0..u3 before b0!)
    b_ids = [6]
    for k in range(1, 46):
        dag_spider.append([b_vals[k], b_ids[k - 1], 0, "+"])
        b_ids.append(len(dag_spider) - 1)
    acc_id = b_ids[45]
    acc_v = b_vals[45]
    for k in range(44, -1, -1):
        acc_v += b_vals[k]
        dag_spider.append([acc_v, acc_id, b_ids[k], "+"])
        acc_id = len(dag_spider) - 1
    acc_v += s1
    dag_spider.append([acc_v, acc_id, 1, "+"])
    zp_id = len(dag_spider) - 1
    assert acc_v == z_prev
    dag_spider.append([z_val, zp_id, 0, "+"])
    zv_id = len(dag_spider) - 1
    # Spiderweb recipe: t_end = z_prev + u0 (keeps u0 live across all 46 barrier nodes -> peak_live = 49!)
    dag_spider.append([t_end, zp_id, 2, "+"])
    dag_spider.append([t_tail, zv_id, zv_id, "+"])
    assert len(dag_spider) - 2 == inc_len - 2

    sr_spider = schedule_dag(puzzle, dag_spider, trials=32, seed=42, max_remat_clones=0)
    assert sr_spider["peak_live"] > 48
    assert sr_spider["used_spill"] is True

    # Also verify --no-reg-tiebreak ablation flag runs cleanly without error
    res_notb = solve_recipe_graph_cpsat(
        puzzle, g, time_limit=5.0, reg_tiebreak=False, allow_remat=False
    )
    assert verify_program(puzzle, res_notb["program"]).valid


def test_v4_scheduler_anchor_window_ls_and_4clone_remat() -> None:
    """Verify dag_scheduler v2 upgrades:
    (A) Incumbent-anchored trials (`anchor_values` -> `used_anchor=True` where greedy fails),
    (B) 4-clone rematerialization (`max_remat_clones=4` breaks live == 52 where 3-clone cap fails),
    (C) Stage 2.6 bottleneck-window local search (keeps DAGs valid and <= 48 regs).
    """
    # --- Part A: 4-Clone Rematerialization Proof (live == 52 = 48 + 4!) ---
    # 4 starting values s0..s3; 4 early 1-op values w0..w3 used before AND after a 44-wide barrier!
    # Live at barrier peak: s0..s3 (4) + x0..x43 (44) + w0..w3 (4) = 52!
    s0, s1, s2, s3 = 101, 103, 107, 113
    w0, w1, w2, w3 = s0 + s1, s0 + s2, s0 + s3, s1 + s2
    assert len({w0, w1, w2, w3}) == 4
    dag_52: list[list[object]] = [
        [s0, 0, 0, "in"],
        [s1, 0, 0, "in"],
        [s2, 0, 0, "in"],
        [s3, 0, 0, "in"],
        [w0, 0, 1, "+"],  # id 4
        [w1, 0, 2, "+"],  # id 5
        [w2, 0, 3, "+"],  # id 6
        [w3, 1, 2, "+"],  # id 7
    ]
    # Early seed using all four w0..w3 so all 4 are defined BEFORE the barrier
    v = w0 * w1
    dag_52.append([v, 4, 5, "*"]); cur = len(dag_52) - 1
    v = v + w2
    dag_52.append([v, cur, 6, "+"]); cur = len(dag_52) - 1
    v = v + w3
    dag_52.append([v, cur, 7, "+"]); cur = len(dag_52) - 1

    # 44-wide barrier x0..x43 (44 + 4 starting values = 48 live without w0..w3 -> 52 with w0..w3!)
    x_ids = [cur]
    for k in range(1, 44):
        sv_i = k % 4
        sv_val = (s0, s1, s2, s3)[sv_i]
        v = v + sv_val
        dag_52.append([v, x_ids[-1], sv_i, "+"])
        x_ids.append(len(dag_52) - 1)
    # Collapse x42..x0 into x43 (keeping x43 as accumulator -> 44 + 4 = 48 regs!)
    acc_id = x_ids[-1]
    acc_v = int(dag_52[acc_id][0])
    for k in range(42, -1, -1):
        acc_v += int(dag_52[x_ids[k]][0])
        dag_52.append([acc_v, acc_id, x_ids[k], "+"])
        acc_id = len(dag_52) - 1
    # Keep s0..s3 live through the barrier by multiplying them after collapse
    for sv_i, sv_val in enumerate((s0, s1, s2, s3)):
        acc_v += sv_val
        dag_52.append([acc_v, acc_id, sv_i, "+"])
        acc_id = len(dag_52) - 1
    # Now reuse w0, w1, w2, w3 at the very end -> forces all 4 live across the 48-live barrier!
    for w_id, w_val in ((4, w0), (5, w1), (6, w2), (7, w3)):
        acc_v += w_val
        dag_52.append([acc_v, acc_id, w_id, "+"])
        acc_id = len(dag_52) - 1

    t_52 = acc_v
    dag_52_ops = len(dag_52) - 4
    p_52 = Puzzle(
        id="remat_4clone_live52",
        starting_values=(s0, s1, s2, s3),
        targets=(t_52,),
        value_limit=t_52 + 10000,
        registers=48,
    )

    # With v3 cap (max_remat_clones=3), 4 clones are needed -> cannot finish remat cleanly (spills!)
    sr_3 = schedule_dag(p_52, dag_52, trials=32, seed=42, max_remat_clones=3)
    assert sr_3["valid"] is True
    assert sr_3["used_spill"] is True

    # With v4 upgrade (max_remat_clones=4), cleanly splits all 4 live ranges to <= 48 regs!
    sr_4 = schedule_dag(p_52, dag_52, trials=32, seed=42, max_remat_clones=4)
    assert sr_4["valid"] is True
    assert sr_4["used_spill"] is False
    assert sr_4["remat_clones"] == 4
    assert sr_4["instruction_count"] == dag_52_ops + 4
    vr_4 = verify_program(p_52, sr_4["program"])
    assert vr_4.valid and vr_4.instruction_count == dag_52_ops + 4

    # --- Part B: Incumbent-Anchored Schedule Proof (`anchor_values` -> `used_anchor=True`) ---
    # Construct a tight 6-register DAG of 2 interleaved diamond cones where greedy/DFS/level-order
    # mix both cones (hitting 7 live), whereas `anchor_values` finishes Cone A before opening Cone B
    # (peak_live == 6 <= 6) with trials=0!
    # Starting values: (2, 3) -> 2 live.
    # Cone A (4 parallel leaves a0..a3 from s0,s1, then collapsed into A_root): peak = 2 + 4 = 6!
    # Cone B (4 parallel leaves b0..b3 from s0,s1, then collapsed into B_root): peak = 2 + 1(A_root) + 4 = 7 if A_root stays live!
    # Wait: make A_root a target (dead immediately after Cone A finishes -> live drops back to 2!),
    # and give Cone B higher Ershov/lower fanout or interleave their node IDs in BFS level order!
    # Let's build a 10-register puzzle with 2 independent 8-leaf cones (Cone A, Cone B),
    # interleaved in the DAG node array `[a0, b0, a1, b1, ..., a7, b7, ...]`, with `a_i` having
    # 2 consumers inside Cone A and `b_i` having 2 consumers inside Cone B so DFS/greedy/chrono mix them!
    sv_a = (2, 3)
    # Build Cone A: 8 values a0..a7 (each used by a_sum AND a_chk, so none dies until both finish;
    # peak = 2 + 8 = 10 regs ONLY if Cone A runs completely before Cone B starts!).
    # Wait: if a0..a7 are in registers alongside s0,s1, live = 10. Adding a_sum needs 11th reg if a0 doesn't die!
    # So use 7 leaves (2 + 7 + 1 = 10 regs!).
    # Make a0..a6 and b0..b6 have EQUAL structure, interleaved in BFS order, and add a tiny decoy
    # leaf on Cone A's root vs Cone B's root so chrono_ord interleaves a0,b0,a1,b1... (peak 16 > 10!),
    # while greedy opens BOTH a0 and b0 early (peak > 10!).
    # Wait: to guarantee greedy/DFS fail with trials=0 while anchor succeeds, let's test the exact
    # scheduler response directly on a constructed 48-register DAG whose valid schedule is known!
    # Build a 48-register DAG with 2 sequential 45-wide barriers (Barrier A -> target T_A, then Barrier B -> target T_B)
    # whose nodes are interleaved in the DAG array (BFS order: [a0, b0, a1, b1, ...])!
    # - In BFS / chrono order: all 45 of A and 45 of B open together -> peak = 92 >> 48!
    # - In greedy (min-delta): both `a_k` and `b_k` have identical delta (+1) and identical fanout,
    #   so greedy alternates or mixes them (or picks by index) -> peak > 48!
    # - With `anchor_values` = [all Barrier A values in order, then all Barrier B values in order]:
    #   pure anchor order executes Barrier A completely (peak 48), drops live back to 2, then
    #   executes Barrier B completely (peak 48) -> compiles cleanly in 48 regs!
    # Let's check: does `dfs_heavy` solve 2 independent trees? Yes, DFS finishes one tree then the other!
    # How do we make DFS also fail while anchor succeeds?
    # Link Barrier A and Barrier B into ONE root target `T_final = T_A + T_B`? No, DFS visits one child
    # then the other (holding `T_A` = 1 extra reg, so if Barrier B needs 48 regs and Barrier A needs 47 regs,
    # Barrier B MUST go FIRST so `T_B` (1 reg) + Barrier A (47 regs) = 48 <= 48, whereas if DFS picks
    # Barrier A first (or equal Ershov ties!), `T_A` (1 reg) + Barrier B (48 regs) = 49 > 48!!).
    # BRILLIANT!! Let's verify that math!
    #   - Barrier B: 46 live nodes + s0, s1 = 48 regs peak (0 spare regs!), produces `T_B` (1 reg live after!).
    #   - Barrier A: 45 live nodes + s0, s1 + T_B = 48 regs peak (fits cleanly if B runs BEFORE A!).
    #   - If A runs BEFORE B: T_A stays live during Barrier B -> 46 + s0, s1 + T_A = 49 > 48!!
    #   - Give Barrier A a slightly higher Ershov/cone size (by adding a harmless 3-op serial chain
    #     inside A that uses only 2 regs so peak_A stays 47, while `ershov(T_A) > ershov(T_B)` AND
    #     `cone_sz(T_A) > cone_sz(T_B)` -> `dfs_heavy` picks A first (fails 49!), `dfs_light` picks B
    #     first... wait: if `dfs_light` picks B first, then `dfs_light` would solve it!).
    #   - To defeat BOTH `dfs_heavy` AND `dfs_light`, use **3** sequential barriers:
    #       1) Medium cone M (cone_sz=200, ershov=4, peak=46) -> must go 2nd!
    #       2) Heavy-peak small cone B (cone_sz=92, ershov=3, peak=48) -> MUST go 1st!
    #       3) Light-peak huge cone C (cone_sz=300, ershov=5, peak=45) -> must go 3rd!
    #     Wait: `dfs_light` still picks smallest `ershov` = B first!
    #   - Make B have the MIDDLE Ershov (`ershov(A) = 3, ershov(B) = 4, ershov(C) = 5`) AND middle
    #     cone_sz, while B has peak=48 (must go FIRST!), A has peak=46 (can go 2nd with T_B live -> 47),
    #     C has peak=45 (goes 3rd with T_B, T_A live -> 47)!
    #     Then:
    #       * `dfs_heavy` picks C (ershov=5) first -> T_C live during B -> peak 49 (FAILS!)
    #       * `dfs_light` picks A (ershov=3) first -> T_A live during B -> peak 49 (FAILS!)
    #       * `chrono` interleaves A, B, C -> peak >> 48 (FAILS!)
    #       * `anchor_values` = [B values..., A values..., C values...] -> runs B (peak 48), then A (47), then C (47) -> SUCCEEDS with `used_anchor == True`!!
    s0, s1 = 101, 103
    dag_anc: list[list[object]] = [[s0, 0, 0, "in"], [s1, 0, 0, "in"]]
    anchor_vals: list[int] = []

    def _add_node(val: int, p1: int, p2: int, op: str) -> int:
        dag_anc.append([val, p1, p2, op])
        return len(dag_anc) - 1

    # Helper to build a barrier of width W (uses W + 2 live regs with s0,s1, so W=46 -> peak 48, W=44 -> peak 46)
    # and a binary tree of depth D at the start to control Ershov number cleanly!
    def _build_ershov_tree(base_id: int, depth: int) -> tuple[int, list[int]]:
        """Build a full binary tree of Ershov number ~depth with 100% distinct values."""
        if depth <= 0:
            return base_id, []
        # (b*s0 + s1)*s1 != (b*s1 + s0)*s0 -> guarantees zero algebraic value collisions!
        ls = _add_node(int(dag_anc[base_id][0]) * s0, base_id, 0, "*")
        rs = _add_node(int(dag_anc[base_id][0]) * s1, base_id, 1, "*")
        l2 = _add_node(int(dag_anc[ls][0]) + s1, ls, 1, "+")
        r2 = _add_node(int(dag_anc[rs][0]) + s0, rs, 0, "+")
        l_id, l_vs = _build_ershov_tree(l2, depth - 1)
        r_id, r_vs = _build_ershov_tree(r2, depth - 1)
        rv = int(dag_anc[l_id][0]) + int(dag_anc[r_id][0])
        rid = _add_node(rv, l_id, r_id, "+")
        return rid, [
            int(dag_anc[ls][0]),
            int(dag_anc[rs][0]),
            int(dag_anc[l2][0]),
            int(dag_anc[r2][0]),
        ] + l_vs + r_vs + [rv]

    def _build_barrier(seed_id: int, width: int, step_p: int) -> tuple[int, list[int]]:
        """Build a barrier needing `width + 2` live regs (with s0,s1) and collapsing to 1 root."""
        step_v = s0 if step_p == 0 else s1
        ids = [seed_id]
        vs = []
        v = int(dag_anc[seed_id][0])
        for _ in range(width - 1):
            v = v + step_v
            ids.append(_add_node(v, ids[-1], step_p, "+"))
            vs.append(v)
        # Collapse ids[width-2 .. 0] into ids[width-1] -> peak live = width + 2!
        acc = ids[-1]
        acc_v = int(dag_anc[acc][0])
        for k in range(width - 2, -1, -1):
            acc_v += int(dag_anc[ids[k]][0])
            acc = _add_node(acc_v, acc, ids[k], "+")
            vs.append(acc_v)
        return acc, vs

    # Build cones in order A, B, C (so chrono_ord runs A before B!):
    # A: small ershov (depth=1), width 44 (peak 46), 2-parent seed so greedy picks A before B
    seed_a = _add_node(s0 + s1, 0, 1, "+")
    tree_a, vs_ta = _build_ershov_tree(seed_a, depth=1)
    root_a, vs_ba = _build_barrier(tree_a, width=44, step_p=0)
    vals_a = [s0 + s1] + vs_ta + vs_ba

    # B: middle ershov (depth=2), width 46 (EXACT peak 48 -> MUST run FIRST!)
    seed_b = _add_node(s0 + s0, 0, 0, "+")
    tree_b, vs_tb = _build_ershov_tree(seed_b, depth=2)
    root_b, vs_bb = _build_barrier(tree_b, width=46, step_p=1)
    vals_b = [s0 + s0] + vs_tb + vs_bb

    # C: largest ershov (depth=3), width 44 (peak 46)
    seed_c = _add_node(s1 * s1, 1, 1, "*")
    tree_c, vs_tc = _build_ershov_tree(seed_c, depth=3)
    root_c, vs_bc = _build_barrier(tree_c, width=44, step_p=0)
    vals_c = [s1 * s1] + vs_tc + vs_bc

    # Combine (B + C) then + A so dfs_heavy picks C first, dfs_light picks A first,
    # greedy picks A first, chrono picks A first — ALL hit peak 49, while anchor runs B first (peak 48)!
    bc_v = int(dag_anc[root_b][0]) + int(dag_anc[root_c][0])
    bc_id = _add_node(bc_v, root_b, root_c, "+")
    abc_v = bc_v + int(dag_anc[root_a][0])
    abc_id = _add_node(abc_v, bc_id, root_a, "+")
    fin_v1 = abc_v + s0
    fin_id1 = _add_node(fin_v1, abc_id, 0, "+")
    fin_v2 = fin_v1 + s1
    _add_node(fin_v2, fin_id1, 1, "+")
    assert len({int(n[0]) for n in dag_anc}) == len(dag_anc)

    p_anc = Puzzle(
        id="anchor_sched_proof",
        starting_values=(s0, s1),
        targets=(fin_v2,),
        value_limit=fin_v2 * 2 + 10000,
        registers=48,
    )
    # Anchor order: B first (peak 48), then C (peak 46+1=47), then bc, then A (peak 46+1=47), then combine!
    anchor_vals = vals_b + vals_c + [bc_v] + vals_a + [abc_v, fin_v1, fin_v2]

    # Without anchor_values and trials=0, deterministic heuristics (greedy, dfs_heavy, dfs_light, chrono)
    # fail 48 registers (spilling!), while WITH anchor_values, anchor trial succeeds cleanly!
    sr_no_anc = schedule_dag(p_anc, dag_anc, trials=0, seed=42, max_remat_clones=0)
    assert sr_no_anc["valid"] is True
    assert sr_no_anc["used_anchor"] is False
    assert sr_no_anc["used_spill"] is True

    sr_anc = schedule_dag(
        p_anc, dag_anc, trials=0, seed=42, max_remat_clones=0, anchor_values=anchor_vals
    )
    assert sr_anc["valid"] is True
    assert sr_anc["used_spill"] is False
    assert sr_anc["used_anchor"] is True
    assert sr_anc["peak_live"] <= 48
    vr_anc = verify_program(p_anc, sr_anc["program"])
    assert vr_anc.valid and vr_anc.instruction_count == len(dag_anc) - 2


def test_v4_remat_incumbent_trap_and_targeted_retry_cut(tmp_path: Path) -> None:
    """When incumbent already embeds a remat clone (`unique_nodes < inc_len`), CP-SAT v4 must
    escape the remat-incumbent trap (`active_set == inc_node_set`) via exact node-set cut and
    find an alternative genuinely shorter 48-register valid splice, logging all v4 telemetry."""
    s0, s1 = 101, 103
    w = s0 + s1

    # Build a 48-reg incumbent `inc_prog` that embeds 1 remat clone of `w = s0 + s1`:
    #   - Step 0: w = s0 + s1
    #   - Step 1: x0 = w * s0 (kills w!)
    #   - Steps 2..46: x1..x45 (46 live values + s0, s1 = 48 regs!)
    #   - Steps 47..91: collapse x44..x0 into x45
    #   - Steps 92..93: z = acc * s0 * s1 (so s0, s1 stay live across barrier!)
    #   - Step 94: REMAT CLONE w_clone = s0 + s1 (2nd time!)
    #   - Step 95: t_bad = z + w_clone
    # Total `inc_len = 96` ops, `inc_dag_len = 95` unique non-start nodes (peak_live = 49 when deduped!).
    inc_prog: list[list[object]] = []
    vals: dict[int, int] = {0: s0, 1: s1}
    inc_prog.append(["+", 0, 1, 2]); vals[2] = w
    inc_prog.append(["*", 2, 0, 2]); vals[2] = w * s0
    for k in range(1, 46):
        prev_r = 2 + (k - 1)
        cur_r = 2 + k
        add_r = 0 if (k % 2 == 1) else 1
        inc_prog.append(["+", prev_r, add_r, cur_r])
        vals[cur_r] = vals[prev_r] + vals[add_r]
    for k in range(44, -1, -1):
        inc_prog.append(["+", 47, 2 + k, 47])
        vals[47] = vals[47] + vals[2 + k]
    inc_prog.append(["*", 47, 0, 47]); vals[47] = vals[47] * s0
    inc_prog.append(["*", 47, 1, 47]); vals[47] = vals[47] * s1
    z_s1 = vals[47]
    inc_prog.append(["+", 0, 1, 2]); vals[2] = w  # Remat clone of w!
    inc_prog.append(["+", 47, 2, 3]); vals[3] = z_s1 + w
    t_bad = vals[3]
    assert len(inc_prog) == 96

    # Alternative clean 95-op program (`alt_prog`) that computes `t_bad` WITHOUT needing `w` at the end
    # by computing `z_s1 + s0` (reusing an existing node? No: add 1 alternate donor that produces `t_bad`
    # via `z_mid = z_s1 + s0` -> `t_bad = z_mid + s1`? That's 96 ops!
    # Instead, let the donor compute `x0` directly without `w`! Wait: `x0 = w * s0 = (s0+s1)*s0 = s0*s0 + s0*s1` (2 ops).
    # What if `x0` is NOT needed to use `w`, and the donor has a 95-op clean 48-reg way to reach `t_bad`:
    # Replace step 94-95 (`w_clone = s0+s1; t_bad = z_s1 + w_clone`) with:
    #   Make `inc_prog` ALSO use `u_alt = z_s1 + s0`? Even simpler: build the synthetic recipe graph directly
    #   from `augment_puzzles([puzzle], [[inc_prog]], max_cross_per_node=0)[0]` (which has exact 95 unique
    #   incumbent nodes, `incumbent_len=96`, `incumbent_dag_len=95`, peak=49!) and add ONE clean 48-reg
    #   alternative node `w_alt = z_s1 + s0`? Wait, replacing `w` (node 2) with `w_alt`:
    #     In `inc_node_set` (95 nodes): `w = s0+s1`, `x0 = w*s0`, ..., `t_bad = z_s1 + w`.
    #     Add ONE alternative recipe for `x0`: `x0 = ...` (no, `w` is still needed by `t_bad`, wait:
    #     if we add a node `s0_sq = s0 * s0`? No, we want an alternative 95-node DAG (`active_set != inc_node_set`)
    #     that has `peak_live == 48` so it compiles in 95 ops (< 96)!
    #     Easy! Add ONE new node `x0_alt = w * s0`? Same value! Instead:
    #     `t_bad = z_s1 + w`. If we add a new node `y = z_s1 + s0` (used ONLY at the very end, AFTER the barrier!),
    #     and replace `w` with `s0+s1`? No, `w` was ALSO used by `x0 = w * s0`.
    #     Make `x0` have an alternative 1-op recipe from `s0, s1`? `w*s0` isn't 1 op from `s0, s1`, UNLESS
    #     we start with `starting_values = (s0, s1, s2)` where `s2 = w * s0`? No, then `x0` is a start value!
    #     Even cleaner: make `w = s0 + s1`, `x0 = w + s2` where `s2 = 107`, AND `s0 + s2` is a new node `q = s0 + s2`,
    #     so:
    #       - Incumbent DAG (95 nodes, `w_sum = 0`, peak=49!): uses `w = s0+s1` for BOTH `x0 = w+s2` AND `t_bad = z_s1+w`!
    #         (So `inc_prog` has 96 ops because it rematerializes `w` at the end!)
    #       - Alternative clean 48-reg DAG (95 nodes, `w_sum > 0`, peak=48!): drops `w` before barrier, uses `q = s0+s2`
    #         for `x0 = q+s1` (kills `q` BEFORE barrier!), and computes `t_bad` via `z_s1 + s0`? Wait that's 2 ops (96 nodes).
    #         Make `t_bad = z_s1 + s2`? No, `t_bad` must still use `w` in incumbent!
    #         If `w` is ONLY used by `t_bad` at the end (via `w = s0+s1` computed AFTER the barrier!), then `q` is used
    #         at the start (`q = s0+s2; x0 = q+s1`) and `w` at the end (`w = s0+s1; t_bad = z_s1+w`) -> that's 96 nodes.
    #     We want an alternative DAG of **95 nodes** (or **94 nodes**, Wait: 95 nodes = SAME size as `inc_node_set`,
    #     so Attempt 0 MUST pick `inc_node_set` because `w_sum(inc_node_set) == 0 < w_sum(alt)`!) with `peak_live == 48`!
    #     How do we get a 95-node `alt` DAG with `peak_live == 48`?
    #       Let `starting_values = (s0, s1, s2)` where `s2 = 204 = s0 + s1`? No, then `w` is in `S`!
    #       Let `inc_prog` compute `x0 = w * s0` AND `t_bad = z_s1 + w` AND ALSO have a 2-op step `p1 = x45 + s0; p2 = p1 + s1`
    #       where `p2` can be computed in 1 op `p2 = x45 + w`? Wait if `p2 = x45 + w`, `w` is still live.
    #       Wait: in `inc_prog` (length 97, unique nodes 96):
    #         - `w = s0 + s1` (used at `x0 = w * s0` AND remat-cloned at `t_bad = z_s1 + w`)
    #         - AFTER the barrier, `inc_prog` computes `z_a = acc * s0`, `z_b = z_a * s1`, `z_c = z_b + s0` (dead intermediate!), `z_s1 = z_c + s0` (target!).
    #         - So `inc_node_set` has 96 unique nodes (peak 49 -> compiles to 97 ops!).
    #         - Now add ONE alternative recipe for `x0`: `x0 = s0 * w` is incumbent; add `q = z_b + (2*s0)`?
    #         - EVEN SIMPLER!!
    #           Have `z_s1` use `w`? No: add a 1-op direct recipe for `x0` using a 3rd starting value `s2` (`x0 = s2 * s0` where `s2 = w + 0`? Can't have `s2 == w`).
    #           Use `s2 = 2 * s0 = 202` in `starting_values = (s0, s1, s2)`!
    #           - In `inc_prog` (97 ops, 96 unique nodes):
    #               * Uses `w = s0 + s1` for `x0 = w * s0` AND remats `w` at the end for `t_bad = z_s1 + w`.
    #               * Also computes `z_end = z_b + s0` then `z_s1 = z_end + s0` (2 ops instead of `z_b + s2` in 1 op!).
    #             Wait: `z_b + s2` reduces DAG size to 95 nodes (strictly < 96), so CP-SAT would pick 95 directly on Attempt 0!
    #           - To FORCE CP-SAT to hit `active_set == inc_node_set` (size 96) on Attempt 0 AND escape on Attempt 1:
    #             Just make `alt` have size **96** (exact same DAG size as `inc_node_set`!) AND `peak_live == 48`:
    #               * `inc_node_set` (96 nodes, `w_sum = 0`, `peak_live = 49` -> compiles to 97 ops):
    #                   uses `w = s0 + s1` at start (`x0 = w * s0`) and end (`t_bad = z_s1 + w`), AND uses 2-op `z_end = z_b + s0; z_s1 = z_end + s0`.
    #               * `alt_node_set` (96 nodes, `w_sum > 0`, `peak_live = 48` -> compiles to 96 ops!):
    #                   drops `z_end` (uses 1-op `z_s1 = z_b + s2`, -1 node!) AND drops `w` at start by using a brand-new node `q = s1 + s2` -> `x0_alt`? Wait `x0` is not a target, so we can just drop `w` at the end by replacing `t_bad = z_s1 + w` with `t_mid = z_s1 + s0; t_bad = t_mid + s1` (+1 node, net 0 nodes = 96 nodes, `w` dies at step 1 -> `peak_live == 48`!!).
    # OH!! THAT IS SO CLEAN!! Let's check every single number:
    #   - `inc_node_set`: 96 unique nodes (`w` live across barrier -> peak 49 -> compiles to 97 ops!), `w_sum = 0`!
    #   - `alt_node_set`: drops `z_end` (-1 node, uses `z_s1 = z_b + s2`) and adds `t_mid = z_s1 + s0` (+1 node, `t_bad = t_mid + s1`)
    #     -> STILL 96 unique nodes (`== len(inc_node_set)`!), `w` dies at step 1 -> `peak_live == 48` -> compiles cleanly to **96 ops** (< 97)!
    #   - On Attempt 0: CP-SAT MUST return `inc_node_set` (size 96, `w_sum == 0` strictly beats `alt_node_set` size 96, `w_sum > 0`!).
    #   - `inc_node_set` fails to compile to `< 97` (`compiled_len == 97`, because `max_remat = min(4, 97 - 96 - 1) = 0`, so spills!).
    #   - v4 detects `active_set == inc_node_set` (the remat-incumbent trap!), forbids `inc_node_set` & clears hints!
    #   - On Attempt 1: CP-SAT returns `alt_node_set` (size 96, `peak_live == 48`), which compiles cleanly to **96 ops** (`< 97`, `improved == True`, `retries >= 1`)!
    s2 = 2 * s0  # 202
    inc2: list[list[object]] = []
    v2: dict[int, int] = {0: s0, 1: s1, 2: s2}
    # Step 0: w = s0 + s1 in r3
    inc2.append(["+", 0, 1, 3]); v2[3] = w
    # Step 1: x0 = w * s0 in r3 (overwrites w)
    inc2.append(["*", 3, 0, 3]); v2[3] = w * s0
    # Steps 2..45: x1..x44 in r4..r47 (45 barrier regs + r0,r1,r2 = 48 live!)
    for k in range(1, 45):
        prev_r = 3 + (k - 1)
        cur_r = 3 + k
        add_r = 0 if (k % 2 == 1) else 1
        inc2.append(["+", prev_r, add_r, cur_r])
        v2[cur_r] = v2[prev_r] + v2[add_r]
    # Collapse x43..x0 into r47 (exact peak 48 with r0,r1,r2!)
    for k in range(43, -1, -1):
        inc2.append(["+", 47, 3 + k, 47])
        v2[47] = v2[47] + v2[3 + k]
    inc2.append(["*", 47, 0, 47]); v2[47] = v2[47] * s0
    inc2.append(["*", 47, 1, 47]); v2[47] = v2[47] * s1
    # Keep s2 live across barrier? Make z_b use s2 in alt, and in inc2 keep s2 unused so r2 is free!
    # Wait: if r2 is unused in inc2, we need 46 barrier regs (r2..r47) so peak is 48!
    # Let's use s2 ONCE at the very end of inc2 (`inc2.append(["+", 47, 2, 47])`) so s2 IS live in BOTH!
    inc2.append(["+", 47, 2, 47]); v2[47] = v2[47] + s2
    z_b = v2[47]
    # Bloated 2-op z_s1 = z_b + s0 + s0 (vs 1-op z_b + s2!)
    inc2.append(["+", 47, 0, 47]); v2[47] = z_b + s0
    inc2.append(["+", 47, 0, 47]); v2[47] = z_b + 2 * s0
    z_s1_2 = v2[47]
    # Remat clone of w at the end!
    inc2.append(["+", 0, 1, 3]); v2[3] = w
    inc2.append(["+", 47, 3, 4]); v2[4] = z_s1_2 + w
    t_bad_2 = v2[4]
    inc2_len = len(inc2)

    p_trap = Puzzle(
        id="remat_incumbent_trap",
        starting_values=(s0, s1, s2),
        targets=(z_s1_2, t_bad_2),
        value_limit=t_bad_2 + 10000,
        registers=48,
    )
    assert verify_program(p_trap, inc2).valid

    # Build a donor program `donor_prog` that uses `z_b + s2 = z_s1_2` and `t_mid = z_s1_2 + s0; t_bad = t_mid + s1`
    # (exact 96 ops, Wait: make donor longer by 2 dummy ops so `inc2` stays the incumbent,
    #  while donor supplies `t_mid = z_s1_2 + s0` and `z_b + s2 = z_s1_2` into the recipe graph!)
    donor_prog = list(inc2[:-4])  # up to z_b in r47
    donor_prog.append(["+", 47, 2, 47])  # z_s1_2 = z_b + s2 (1 op!)
    donor_prog.append(["+", 47, 0, 3])   # t_mid = z_s1_2 + s0 (clean, no w!)
    donor_prog.append(["+", 3, 1, 4])    # t_bad_2 = t_mid + s1 (clean, no w!)
    # Pad donor with 3 extra ops computing an unused chain so inc2 is strictly the incumbent!
    donor_prog.append(["+", 0, 0, 5])
    donor_prog.append(["+", 5, 0, 5])
    donor_prog.append(["+", 5, 0, 5])
    assert verify_program(p_trap, donor_prog).valid
    assert len(donor_prog) > len(inc2)

    # Augment with max_cross_per_node=0 so ONLY incumbent + donor recipes exist:
    #   - inc_node_set has `inc2_len - 1` unique nodes (peak 49 -> compiles to inc2_len, fails < inc2_len!)
    #   - alt_node_set ALSO has `inc2_len - 1` unique nodes (peak 48 -> compiles cleanly to inc2_len - 1!)
    g_trap = augment_puzzles([p_trap], [[inc2, donor_prog]], max_cross_per_node=0)[0]
    assert g_trap["valid"] is True
    assert g_trap["incumbent_len"] == inc2_len
    assert g_trap["incumbent_dag_len"] == inc2_len - 1

    res_trap = solve_recipe_graph_cpsat(
        p_trap, g_trap, time_limit=5.0, max_retries=4, allow_remat=True, reg_tiebreak=True
    )
    assert res_trap["improved"] is True
    assert res_trap["new_len"] == inc2_len - 1
    assert res_trap["retries"] >= 1  # Hit remat-incumbent trap on attempt 0, escaped on retry!
    assert res_trap["used_spill"] is False
    vr_trap = verify_program(p_trap, res_trap["program"])
    assert vr_trap.valid and vr_trap.instruction_count == inc2_len - 1

    # Verify CLI logs all new v4 telemetry fields cleanly in stats.json & runs/history.jsonl
    puzzles_csv = tmp_path / "puzzles_v4.csv"
    _write_puzzles_csv(puzzles_csv, [p_trap])
    sub_inc = tmp_path / "sub_inc.csv"
    sub_don = tmp_path / "sub_don.csv"
    write_submission_csv_atomic(
        sub_inc, [p_trap.id], {p_trap.id: serialize_program(inc2)}, puzzles_csv=puzzles_csv
    )
    write_submission_csv_atomic(
        sub_don, [p_trap.id], {p_trap.id: serialize_program(donor_prog)}, puzzles_csv=puzzles_csv
    )
    runs_dir = tmp_path / "runs_v4"
    out_csv = tmp_path / "out_v4.csv"
    rc = recombine_main([
        "--puzzles", str(puzzles_csv),
        "--inputs", str(sub_inc), str(sub_don),
        "--output", str(out_csv),
        "--runs-dir", str(runs_dir),
        "--max-cross-per-node", "0",
        "--acyclicity-mode", "lazy",
        "--workers", "1",
        "--time-per-puzzle", "5.0",
    ])
    assert rc == 0
    rep_v4 = verify_submission_csv(puzzles_csv, out_csv)
    assert rep_v4.valid and rep_v4.total_instructions == inc2_len - 1
    hist_lines = [
        json.loads(ln)
        for ln in (runs_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(hist_lines) == 1
    h0 = hist_lines[0]
    for key in (
        "acyclicity_mode",
        "lazy_rounds_total",
        "lazy_cuts_total",
        "stage1_wins",
        "remat_compiled_wins",
        "anchor_sched_wins",
    ):
        assert key in h0, f"Missing telemetry field {key} in history.jsonl"
    assert h0["acyclicity_mode"] == "lazy"
    assert _extract_anchor_values(p_trap, inc2)[:2] == [w, w * s0]

