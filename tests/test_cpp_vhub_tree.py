"""Unit and CLI integration tests for Dual-Mode Virtual-Hub Tree Engine (cpp_vhub_tree & vhub_opt)."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import time
from pathlib import Path

from src import optimize_sub, run_exp
from src.solvers import SOLVER_REGISTRY, get_solver
from src.solvers.baseline import BaselineSolver
from src.solvers.cpp_vhub_tree import (
    DEFAULT_BINARY_PATH,
    CppVhubTreeSolver,
    _build_subprocess_env,
)
from src.verifier import Puzzle, load_puzzles_dict, serialize_program, verify_program

PRACTICE_CSV = Path("data/practice_puzzles.csv")


def _run_vhub_diag(puzzle: Puzzle, extra_args: list[str]) -> dict[str, object]:
    payload = {
        "id": puzzle.id,
        "starting_values": list(puzzle.starting_values),
        "targets": list(puzzle.targets),
        "value_limit": puzzle.value_limit,
        "registers": puzzle.registers,
    }
    proc = subprocess.run(
        [str(DEFAULT_BINARY_PATH), *extra_args],
        input=json.dumps(payload, separators=(",", ":")) + "\n",
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=_build_subprocess_env(),
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed: {proc.stderr}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1
    return json.loads(lines[0])


def _write_mini_puzzles_csv(path: Path, puzzles: list[Puzzle]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "starting_values", "targets", "value_limit", "registers", "family"])
        for p in puzzles:
            writer.writerow(
                [
                    p.id,
                    json.dumps(list(p.starting_values), separators=(",", ":")),
                    json.dumps(list(p.targets), separators=(",", ":")),
                    p.value_limit,
                    p.registers,
                    p.family or "shared",
                ]
            )


def _compute_excl_zero_count(puzzle: Puzzle, prog: list[list[object]]) -> int:
    """Count targets with zero exclusive ancestors in the lifted DAG."""
    n_sv = len(puzzle.starting_values)
    regs: list[int | None] = [None] * puzzle.registers
    rnode = [-1] * puzzle.registers
    nodes: list[tuple[int, int, int]] = []
    for i, v in enumerate(puzzle.starting_values):
        regs[i] = v
        rnode[i] = len(nodes)
        nodes.append((v, -1, -1))
    v2n: dict[int, int] = {}
    for i, v in enumerate(puzzle.starting_values):
        v2n.setdefault(v, i)
    for op, i, j, d in prog:
        ii, jj, dd = int(i), int(j), int(d)
        a, b = regs[ii], regs[jj]
        assert a is not None and b is not None
        res = a + b if op == "+" else (a - b if op == "-" else (a * b if op == "*" else a // b))
        nid = len(nodes)
        nodes.append((res, rnode[ii], rnode[jj]))
        regs[dd] = res
        rnode[dd] = nid
        v2n.setdefault(res, nid)
    t_nodes = [v2n[t] for t in sorted(set(puzzle.targets) - set(puzzle.starting_values))]
    anc_cnt = [0] * len(nodes)
    t_ancs: list[set[int]] = []
    for tn in t_nodes:
        vis: set[int] = set()
        stk = [tn]
        while stk:
            u = stk.pop()
            if u < n_sv or u in vis:
                continue
            vis.add(u)
            _, p1, p2 = nodes[u]
            if p1 >= n_sv:
                stk.append(p1)
            if p2 >= n_sv:
                stk.append(p2)
        t_ancs.append(vis)
        for u in vis:
            anc_cnt[u] += 1
    return sum(1 for vis in t_ancs if sum(1 for u in vis if anc_cnt[u] == 1) == 0)


def test_registry_exports_cpp_vhub_tree() -> None:
    assert "cpp_vhub_tree" in SOLVER_REGISTRY
    solver = get_solver("cpp_vhub_tree")
    assert isinstance(solver, CppVhubTreeSolver)
    assert solver.name == "cpp_vhub_tree"

    seeded = CppVhubTreeSolver(beam_w=6, seed=123, trajectories=3)
    args = seeded._build_cli_args()
    assert "--mode" in args and "fresh" in args
    assert "--beam-w" in args and "6" in args
    assert "--seed" in args and "123" in args
    assert "--trajectories" in args and "3" in args


def test_generator_a_hidden_true_hub_large_residual_coprime() -> None:
    """Generator A discovers hidden 38-bit prime hub H with |e_i| ~ 15,000 and pairwise gcd(Ti,Tj)==1."""
    H = 200000000077  # 38-bit prime
    ms = [3, 7, 11, 17, 23, 29]
    es = [12348, -14106, 15218, -16300, 17124, -17988]  # even shifts -> all odd targets!
    # Tweak any residual by +2 to guarantee strict pairwise gcd == 1
    vals: list[int] = []
    for m, e in zip(ms, es):
        cand = m * H + e
        while any(math.gcd(cand, prev) > 1 for prev in vals):
            cand += 2
        vals.append(cand)
    targets = tuple(sorted(vals))
    for i in range(len(targets)):
        for j in range(i + 1, len(targets)):
            assert math.gcd(targets[i], targets[j]) == 1

    puzzle = Puzzle(
        id="syn_gen_a_hub_15k",
        starting_values=(3, 5, 11),
        targets=targets,
        value_limit=max(targets) * 2,
        registers=48,
    )

    diag = _run_vhub_diag(puzzle, ["--test-vhubs", "--no-gen-b"])
    primary = diag["primary"]
    assert isinstance(primary, list) and len(primary) >= 1
    found_H = any(int(h["k"]) == 6 and abs(int(h["H"]) - H) <= 15000 for h in primary)  # type: ignore[index]
    assert found_H, f"Expected Generator A to discover hidden hub H={H} (k=6), got {primary[:5]}"

    solver = CppVhubTreeSolver(seed=42, time_per_puzzle=12.0)
    joint_prog = solver.solve(puzzle)
    jres = verify_program(puzzle, joint_prog)
    assert jres.valid, jres.error

    ind_puzzles = [
        Puzzle(
            id=f"syn_gen_a_ind_{k}",
            starting_values=puzzle.starting_values,
            targets=(t,),
            value_limit=puzzle.value_limit,
            registers=48,
        )
        for k, t in enumerate(targets)
    ]
    ind_progs = solver.solve_batch(ind_puzzles)
    ind_total = sum(verify_program(ip, pr).instruction_count for ip, pr in zip(ind_puzzles, ind_progs))
    assert jres.instruction_count + 25 <= ind_total, (
        f"Expected >= 25 op savings from hidden hub H={H}: joint={jres.instruction_count} vs ind={ind_total}"
    )


def test_generator_b_two_level_virtual_hub_tree() -> None:
    """2-Level Virtual-Hub Tree G -> H_r -> T_i on 50-56 bit targets using R1 multipliers."""
    G = 100000007  # 27-bit prime root
    a_vals = [101, 137, 193, 257]
    u_vals = [131, -223, 307, -419]
    H_list = [a * G + u for a, u in zip(a_vals, u_vals)]  # ~34-35 bit Level-1 hubs

    # Multipliers in R1(starting_values) so Generator B birthday-paradox scan finds H_r!
    sv = (3, 5, 257, 311, 419, 509, 613, 709)
    m_pairs = [
        (257 * 311, 257 * 419),  # ~17-18 bits, all in R1(sv)
        (257 * 509, 311 * 419),
        (311 * 509, 419 * 509),
        (509 * 613, 613 * 709),
    ]
    e_pairs = [(3, -5), (5, -3), (257, -311), (419, -509)]  # residuals in V!
    targets_raw: list[int] = []
    for H, (m1, m2), (e1, e2) in zip(H_list, m_pairs, e_pairs):
        targets_raw.append(m1 * H + e1)
        targets_raw.append(m2 * H + e2)
    targets = tuple(sorted(set(targets_raw)))
    assert len(targets) == 8
    assert all(50 <= t.bit_length() <= 56 for t in targets)

    puzzle = Puzzle(
        id="syn_2lvl_vhub_tree",
        starting_values=sv,
        targets=targets,
        value_limit=max(targets) * 2,
        registers=48,
    )

    diag = _run_vhub_diag(puzzle, ["--test-vhubs"])
    assert int(diag["level1_count"]) >= 4, f"Expected >= 4 Level-1 hubs for recursion, got {diag}"
    two_lvl = diag["two_level"]
    assert isinstance(two_lvl, list) and len(two_lvl) >= 1, f"Expected Level-2 G hub discovered, got {diag}"
    assert any(
        any(abs(k * int(gg["G"]) - G) <= 500 for k in (1, 2, 3, 4))  # type: ignore[index]
        and float(gg["gain"]) >= 10.0  # type: ignore[index]
        for gg in two_lvl
    ), f"Expected G={G} (or G/k with k in 1..4) with gain>=10 in two_level, got {two_lvl}"

    solver = CppVhubTreeSolver(seed=42, time_per_puzzle=12.0)
    joint_prog = solver.solve(puzzle)
    jres = verify_program(puzzle, joint_prog)
    assert jres.valid, jres.error

    ind_puzzles = [
        Puzzle(
            id=f"syn_2lvl_ind_{k}",
            starting_values=puzzle.starting_values,
            targets=(t,),
            value_limit=puzzle.value_limit,
            registers=48,
        )
        for k, t in enumerate(targets)
    ]
    ind_progs = solver.solve_batch(ind_puzzles)
    ind_total = sum(verify_program(ip, pr).instruction_count for ip, pr in zip(ind_puzzles, ind_progs))
    assert jres.instruction_count + 15 <= ind_total, (
        f"Expected >= 15 op savings from 2-level tree: joint={jres.instruction_count} vs ind={ind_total}"
    )


def test_vhub_opt_uncements_locked_excl_zero_spaghetti() -> None:
    """Mode 2 (--engine vhub_opt) smashes locked excl==0 spaghetti and strictly slashes ops."""
    H = 200000000077
    ms = [3, 7, 11, 17, 23]
    es = [12347, -14107, 15217, -16301, 17123]
    hub_targets = [m * H + e for m, e in zip(ms, es)]
    # Add 5 downstream readers formed directly from hub_targets so all 5 hub_targets have excl==0!
    extra_targets = [hub_targets[i] + 3 for i in range(5)]
    targets = tuple(sorted(set(hub_targets + extra_targets)))

    puzzle = Puzzle(
        id="syn_locked_spaghetti",
        starting_values=(3, 5, 11),
        targets=targets,
        value_limit=max(targets) * 2,
        registers=48,
    )

    # Baseline builds every hub_target independently via bloated radix Horner,
    # then append extra_targets as +3 so each hub_target is a strict ancestor -> excl==0!
    base_prog = BaselineSolver().solve(
        Puzzle(
            id="tmp",
            starting_values=(3, 5, 11),
            targets=tuple(hub_targets),
            value_limit=puzzle.value_limit,
            registers=48,
        )
    )
    # Find register holding each hub_target and emit t + 3 into fresh high regs
    regs: list[int | None] = [None] * 48
    for i, v in enumerate(puzzle.starting_values):
        regs[i] = v
    for op, i, j, d in base_prog:
        a, b = regs[i], regs[j]
        assert a is not None and b is not None
        regs[d] = a + b if op == "+" else (a - b if op == "-" else (a * b if op == "*" else a // b))

    # Build a clean valid bloated program: recompute each hub_target via independent binary Horner
    # into a dedicated register 10..14, then emit 15..19 = reg[10..14] + reg[0] (3)!
    bloated: list[list[object]] = []
    # r_one = 30, r_two = 31, r_tmp = 32
    bloated.append(["/", 0, 0, 30])  # 1
    bloated.append(["+", 30, 30, 31])  # 2
    for idx, ht in enumerate(hub_targets):
        dest = 10 + idx
        msb = ht.bit_length() - 1
        bloated.append(["+", 30, 30, dest] if ((ht >> (msb - 1)) & 1) == 0 else ["+", 31, 30, dest])
        for b in range(msb - 2, -1, -1):
            bloated.append(["+", dest, dest, dest])
            if (ht >> b) & 1:
                bloated.append(["+", dest, 30, dest])
        # Parasitic fanout == 2 downstream reader locking ht!
        bloated.append(["+", dest, 0, 20 + idx])

    in_res = verify_program(puzzle, bloated)
    assert in_res.valid, in_res.error
    excl0 = _compute_excl_zero_count(puzzle, bloated)
    assert excl0 >= 5, f"Expected all 5 hub targets locked (excl==0), got excl0={excl0}"

    opt_prog = optimize_sub.optimize_programs(
        [puzzle],
        [bloated],
        engine="vhub_opt",
        sa_iters=60,
        time_per_puzzle=6.0,
        seed=42,
    )[0]
    out_res = verify_program(puzzle, opt_prog)
    assert out_res.valid, out_res.error
    assert out_res.instruction_count <= in_res.instruction_count - 10, (
        f"Expected vhub_opt to cut >= 10 ops on locked spaghetti: {in_res.instruction_count} -> {out_res.instruction_count}"
    )


def test_seed_reproducibility_and_monotonicity() -> None:
    puzzles = load_puzzles_dict(PRACTICE_CSV)
    p = puzzles["practice_0004"]

    s1 = CppVhubTreeSolver(beam_w=6, seed=777, time_per_puzzle=20.0)
    s2 = CppVhubTreeSolver(beam_w=6, seed=777, time_per_puzzle=20.0)
    prog1 = s1.solve(p)
    prog2 = s2.solve(p)
    assert verify_program(p, prog1).valid
    assert prog1 == prog2

    # Mode 2 seed reproducibility + strict monotonicity
    opt1 = optimize_sub.optimize_programs([p], [prog1], engine="vhub_opt", sa_iters=40, time_per_puzzle=5.0, seed=777)[0]
    opt2 = optimize_sub.optimize_programs([p], [prog1], engine="vhub_opt", sa_iters=40, time_per_puzzle=5.0, seed=777)[0]
    assert verify_program(p, opt1).valid
    assert opt1 == opt2
    assert len(opt1) <= len(prog1)

    # Optimal 1-op tiny program never grows
    tiny = Puzzle(id="mono_tiny", starting_values=(3, 5), targets=(8,), value_limit=8)
    tiny_in = [["+", 0, 1, 2]]
    tiny_out = optimize_sub.optimize_programs([tiny], [tiny_in], engine="vhub_opt", sa_iters=20, time_per_puzzle=2.0, seed=42)[0]
    assert len(tiny_out) == 1
    assert verify_program(tiny, tiny_out).valid


def test_edge_cases_and_60bit_semiprime_non_stall() -> None:
    solver = CppVhubTreeSolver(beam_w=6, seed=42)

    # Already covered -> 0 ops
    p_cov = Puzzle(id="edge_cov", starting_values=(5, 11, 23), targets=(5, 23), value_limit=23)
    prog_cov = solver.solve(p_cov)
    assert prog_cov == []
    assert verify_program(p_cov, prog_cov).valid

    # Tight value_limit == max(targets) & missing 1
    p_tight = Puzzle(id="edge_tight", starting_values=(7, 13), targets=(1, 14, 27, 91), value_limit=91)
    prog_tight = solver.solve(p_tight)
    assert verify_program(p_tight, prog_tight).valid

    # Tiny puzzle
    p_tiny = Puzzle(id="edge_tiny", starting_values=(3, 5), targets=(1, 2, 15, 24), value_limit=64)
    prog_tiny = solver.solve(p_tiny)
    assert verify_program(p_tiny, prog_tiny).valid

    # 60-bit semiprime non-stall in BOTH fresh and optimize modes
    semi = 1000000007 * 1000000009  # ~60 bits
    p_semi = Puzzle(
        id="edge_60bit_semi",
        starting_values=(3, 7, 11),
        targets=(semi, semi + 17),
        value_limit=semi + 1000,
    )
    t0 = time.perf_counter()
    prog_semi = solver.solve(p_semi)
    dt_fresh = time.perf_counter() - t0
    assert dt_fresh < 10.0, f"Fresh mode stalled on 60-bit semiprime: {dt_fresh:.2f}s"
    assert verify_program(p_semi, prog_semi).valid

    t1 = time.perf_counter()
    opt_semi = optimize_sub.optimize_programs([p_semi], [prog_semi], engine="vhub_opt", sa_iters=30, time_per_puzzle=4.0, seed=42)[0]
    dt_opt = time.perf_counter() - t1
    assert dt_opt < 10.0, f"Optimize mode stalled on 60-bit semiprime: {dt_opt:.2f}s"
    assert verify_program(p_semi, opt_semi).valid
    assert len(opt_semi) <= len(prog_semi)


def test_cli_integration_fresh_and_vhub_opt(tmp_path: Path) -> None:
    practice = load_puzzles_dict(PRACTICE_CSV)
    subset = [practice["practice_0004"], practice["practice_0166"]]
    puz_csv = tmp_path / "mini_puzzles.csv"
    _write_mini_puzzles_csv(puz_csv, subset)
    runs_dir = tmp_path / "runs"
    fresh_out = tmp_path / "fresh.csv"

    rc1 = run_exp.main(
        [
            "--solver",
            "cpp_vhub_tree",
            "--puzzles",
            str(puz_csv),
            "--out",
            str(fresh_out),
            "--runs-dir",
            str(runs_dir),
        ]
    )
    assert rc1 == 0
    assert fresh_out.exists()

    # Optimize the fresh output via CLI --engine vhub_opt
    opt_out = tmp_path / "opt.csv"
    rc2 = optimize_sub.main(
        [
            "--engine",
            "vhub_opt",
            "--input",
            str(fresh_out),
            "--puzzles",
            str(puz_csv),
            "--out",
            str(opt_out),
            "--runs-dir",
            str(runs_dir),
            "--sa-iters",
            "30",
            "--time-per-puzzle",
            "3.0",
            "--seed",
            "42",
        ]
    )
    assert rc2 == 0
    assert opt_out.exists()

    hist_lines = (runs_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(hist_lines) == 2
    h1 = json.loads(hist_lines[0])
    h2 = json.loads(hist_lines[1])
    assert h1["solver"] == "cpp_vhub_tree"
    assert h1["num_valid"] == 2
    assert h2["solver"] == "cpp_vhub_opt"
    assert h2["seed"] == 42
    assert "per_family" in h2
    assert h2["num_valid"] == 2
    assert h2["total_instructions"] <= h1["total_instructions"]
