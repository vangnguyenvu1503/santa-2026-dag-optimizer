"""Milestone 3: Cross-Solution Recipe-Graph CP-SAT Recombiner.

Combines multiple valid solutions per puzzle into an augmented Value-DAG Recipe
Graph (via `bin/dag_scheduler.exe augment`), solves the exact cycle-free Minimum
Value-DAG with Google OR-Tools CP-SAT, compiles the resulting DAG back to a
48-register program (via `bin/dag_scheduler.exe schedule`), and strictly verifies
100% of outputs against `src/verifier.py`.
"""

from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ortools.sat.python import cp_model

from src.merger import (
    DEFAULT_BEST_CSV,
    load_submission_csv,
    merge_programs,
    write_submission_csv_atomic,
)
from src.solvers.base import Program
from src.verifier import (
    Puzzle,
    load_puzzles,
    serialize_program,
    verify_program,
    verify_submission_csv,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCHEDULER_NAME = "dag_scheduler.exe" if sys.platform == "win32" else "dag_scheduler"
DEFAULT_SCHEDULER_BIN = REPO_ROOT / "bin" / DEFAULT_SCHEDULER_NAME
MSYS2_UCRT64_BIN = Path(r"C:\msys64\ucrt64\bin")


def _build_subprocess_env() -> dict[str, str]:
    """Ensure MSYS2 UCRT64 runtime DLLs are discoverable on Windows."""
    env = os.environ.copy()
    if sys.platform == "win32" and MSYS2_UCRT64_BIN.is_dir():
        cur_path = env.get("PATH", "")
        ucrt_str = str(MSYS2_UCRT64_BIN)
        if ucrt_str.lower() not in cur_path.lower():
            env["PATH"] = f"{ucrt_str};{cur_path}" if cur_path else ucrt_str
    return env


def _resolve_binary(binary_path: str | Path | None = None) -> Path:
    bin_path = Path(binary_path) if binary_path is not None else DEFAULT_SCHEDULER_BIN
    if not bin_path.exists():
        raise FileNotFoundError(
            f"C++ dag_scheduler binary not found at {bin_path}. "
            "Compile src/cpp/dag_scheduler.cpp with: "
            "g++ -std=c++17 -O3 -march=native src/cpp/dag_scheduler.cpp -o bin/dag_scheduler.exe"
        )
    return bin_path


def _parse_program_value(raw: str | Program) -> Program:
    if isinstance(raw, str):
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise ValueError(f"Expected JSON array for program, got {type(parsed).__name__}")
        return parsed
    return list(raw)


class DagSchedulerClient:
    """Persistent streaming JSONL client for `bin/dag_scheduler.exe schedule`."""

    def __init__(
        self,
        binary_path: str | Path | None = None,
        *,
        trials: int = 128,
        seed: int = 42,
    ) -> None:
        self.bin_path = _resolve_binary(binary_path)
        self.trials = trials
        self.seed = seed
        self._proc: subprocess.Popen[str] | None = None

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                [
                    str(self.bin_path),
                    "schedule",
                    "--trials",
                    str(self.trials),
                    "--seed",
                    str(self.seed),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=_build_subprocess_env(),
            )
        return self._proc

    def schedule(
        self,
        puzzle: Puzzle,
        dag_nodes: Sequence[Sequence[Any]],
        *,
        trials: int | None = None,
        seed: int | None = None,
        max_remat_clones: int = 0,
    ) -> dict[str, Any]:
        proc = self._ensure_started()
        assert proc.stdin is not None and proc.stdout is not None
        payload: dict[str, Any] = {
            "id": puzzle.id,
            "starting_values": list(puzzle.starting_values),
            "targets": list(puzzle.targets),
            "value_limit": puzzle.value_limit,
            "registers": puzzle.registers,
            "nodes": [list(n) for n in dag_nodes],
            "trials": self.trials if trials is None else trials,
            "seed": self.seed if seed is None else seed,
            "max_remat_clones": max(0, int(max_remat_clones)),
        }
        proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        proc.stdin.flush()
        resp_line = proc.stdout.readline()
        if not resp_line:
            stderr_out = proc.stderr.read() if proc.stderr is not None else ""
            self.close()
            raise RuntimeError(f"dag_scheduler schedule closed unexpectedly: {stderr_out.strip()}")
        return json.loads(resp_line)

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except OSError:
                pass
            try:
                self._proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            finally:
                self._proc = None

    def __enter__(self) -> DagSchedulerClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def schedule_dag(
    puzzle: Puzzle,
    dag_nodes: Sequence[Sequence[Any]],
    *,
    trials: int = 128,
    seed: int = 42,
    max_remat_clones: int = 0,
    binary_path: str | Path | None = None,
) -> dict[str, Any]:
    """One-shot compilation of a Value-DAG into a 48-register program."""
    with DagSchedulerClient(binary_path=binary_path, trials=trials, seed=seed) as client:
        return client.schedule(
            puzzle,
            dag_nodes,
            trials=trials,
            seed=seed,
            max_remat_clones=max_remat_clones,
        )


def _simulate_program_values(puzzle: Puzzle, prog: Program) -> set[int]:
    """Simulate a valid program and return all produced non-starting values."""
    regs: list[int | None] = [None] * puzzle.registers
    for idx, sv in enumerate(puzzle.starting_values):
        regs[idx] = sv
    start_set = set(puzzle.starting_values)
    vals: set[int] = set()
    for op, i, j, d in prog:
        a = regs[int(i)]
        b = regs[int(j)]
        if a is None or b is None:
            return set()
        if op == "+":
            res = a + b
        elif op == "-":
            res = a - b
        elif op == "*":
            res = a * b
        elif op == "/":
            if b <= 0 or a % b != 0:
                return set()
            res = a // b
        else:
            return set()
        if res < 1 or res > puzzle.value_limit:
            return set()
        regs[int(d)] = res
        if res not in start_set:
            vals.add(res)
    return vals


def _compute_program_step_metrics(puzzle: Puzzle, prog: Program) -> tuple[int, int]:
    """Return `(ft_step, half_step)` for a valid program.

    `ft_step` is the 0-indexed instruction step when the first non-starting target is hit;
    `half_step` is the 0-indexed step when `ceil(NT / 2)` distinct non-starting targets are hit.
    """
    rem = set(puzzle.targets) - set(puzzle.starting_values)
    nt = len(rem)
    if nt == 0:
        return 0, 0
    half_need = (nt + 1) // 2
    regs: list[int | None] = [None] * puzzle.registers
    for idx, sv in enumerate(puzzle.starting_values):
        regs[idx] = sv
    ft_step = len(prog)
    half_step = len(prog)
    hits = 0
    for step, (op, i, j, d) in enumerate(prog):
        a = regs[int(i)]
        b = regs[int(j)]
        if a is None or b is None:
            break
        if op == "+":
            res = a + b
        elif op == "-":
            res = a - b
        elif op == "*":
            res = a * b
        elif op == "/":
            if b <= 0 or a % b != 0:
                break
            res = a // b
        else:
            break
        regs[int(d)] = res
        if res in rem:
            rem.remove(res)
            hits += 1
            if hits == 1:
                ft_step = step
            if hits == half_need:
                half_step = step
    return ft_step, half_step


class DagAugmentClient:
    """Persistent streaming JSONL client for `bin/dag_scheduler.exe augment` (used for Pass 2)."""

    def __init__(
        self,
        binary_path: str | Path | None = None,
        *,
        max_nodes: int = 1800,
        max_recipes: int = 9500,
        max_programs: int = 24,
        max_cross_per_node: int = 16,
    ) -> None:
        self.bin_path = _resolve_binary(binary_path)
        self.max_nodes = max_nodes
        self.max_recipes = max_recipes
        self.max_programs = max_programs
        self.max_cross_per_node = max_cross_per_node
        self._proc: subprocess.Popen[str] | None = None

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                [
                    str(self.bin_path),
                    "augment",
                    "--max-nodes",
                    str(self.max_nodes),
                    "--max-recipes",
                    str(self.max_recipes),
                    "--max-programs",
                    str(self.max_programs),
                    "--max-cross-per-node",
                    str(self.max_cross_per_node),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=_build_subprocess_env(),
            )
        return self._proc

    def augment(
        self,
        puzzle: Puzzle,
        programs: Sequence[Program | str],
        *,
        max_nodes: int | None = None,
        max_recipes: int | None = None,
        max_programs: int | None = None,
        max_cross_per_node: int | None = None,
    ) -> dict[str, Any]:
        proc = self._ensure_started()
        assert proc.stdin is not None and proc.stdout is not None
        eff_mp = self.max_programs if max_programs is None else max_programs
        if len(programs) > eff_mp:
            parsed_progs = select_diverse_programs(puzzle, programs, max_programs=eff_mp)
        else:
            parsed_progs = [_parse_program_value(p) for p in programs]
        payload = {
            "id": puzzle.id,
            "starting_values": list(puzzle.starting_values),
            "targets": list(puzzle.targets),
            "value_limit": puzzle.value_limit,
            "registers": puzzle.registers,
            "programs": parsed_progs,
            "max_nodes": self.max_nodes if max_nodes is None else max_nodes,
            "max_recipes": self.max_recipes if max_recipes is None else max_recipes,
            "max_programs": eff_mp,
            "max_cross_per_node": (
                self.max_cross_per_node if max_cross_per_node is None else max_cross_per_node
            ),
        }
        proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        proc.stdin.flush()
        resp_line = proc.stdout.readline()
        if not resp_line:
            stderr_out = proc.stderr.read() if proc.stderr is not None else ""
            self.close()
            raise RuntimeError(f"dag_scheduler augment closed unexpectedly: {stderr_out.strip()}")
        return json.loads(resp_line)

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except OSError:
                pass
            try:
                self._proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            finally:
                self._proc = None

    def __enter__(self) -> DagAugmentClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def select_diverse_programs(
    puzzle: Puzzle,
    programs: Sequence[Program | str],
    *,
    max_programs: int = 24,
) -> list[Program]:
    """Select up to `max_programs` valid candidates: always keep shortest incumbent first,
    then greedily maximize value-set novelty with a `+0.35` prefix-advantage bonus for
    clean-prefix donors (`half_step < inc_half_step` or `ft_step < inc_ft_step`)."""
    if not programs:
        return []
    parsed: list[tuple[Program, int, set[int], int, int]] = []
    seen_str: set[str] = set()
    for raw in programs:
        prog = _parse_program_value(raw)
        ps = serialize_program(prog)
        if ps in seen_str:
            continue
        vr = verify_program(puzzle, prog)
        if not vr.valid:
            continue
        seen_str.add(ps)
        ft_s, half_s = _compute_program_step_metrics(puzzle, prog)
        parsed.append((prog, vr.instruction_count, _simulate_program_values(puzzle, prog), ft_s, half_s))

    if not parsed:
        return []
    if len(parsed) <= max_programs:
        parsed.sort(key=lambda x: x[1])
        return [x[0] for x in parsed]

    # Always keep the shortest valid incumbent first
    best_idx = min(range(len(parsed)), key=lambda i: parsed[i][1])
    best_len = parsed[best_idx][1]
    best_ft = parsed[best_idx][3]
    best_half = parsed[best_idx][4]
    selected: list[Program] = [parsed[best_idx][0]]
    chosen = [False] * len(parsed)
    chosen[best_idx] = True
    union_vals: set[int] = set(parsed[best_idx][2])

    while len(selected) < max_programs:
        pick = -1
        best_sc = -1e18
        for i, (_prog, plen, vset, ft_s, half_s) in enumerate(parsed):
            if chosen[i]:
                continue
            novel = len(vset - union_vals)
            prefix_adv = novel > 0 and (half_s < best_half or ft_s < best_ft)
            bonus = 0.35 * float(max(1, len(vset))) if prefix_adv else 0.0
            len_pen = (0.05 if prefix_adv else 0.15) * float(max(0, plen - best_len))
            sc = float(novel) + bonus - len_pen
            if sc > best_sc + 1e-9 or (
                abs(sc - best_sc) <= 1e-9 and pick >= 0 and plen < parsed[pick][1]
            ):
                best_sc = sc
                pick = i
        if pick < 0:
            break
        chosen[pick] = True
        selected.append(parsed[pick][0])
        union_vals.update(parsed[pick][2])
    return selected


def augment_puzzles(
    puzzles: Sequence[Puzzle],
    programs_per_puzzle: Sequence[Sequence[Program | str]],
    *,
    max_nodes: int = 1800,
    max_recipes: int = 9500,
    max_programs: int = 24,
    max_cross_per_node: int = 16,
    binary_path: str | Path | None = None,
    timeout_sec: float | None = None,
) -> list[dict[str, Any]]:
    """Batch-lift and augment K valid programs per puzzle into Recipe Graphs."""
    if len(puzzles) != len(programs_per_puzzle):
        raise ValueError(
            f"Length mismatch: {len(puzzles)} puzzle(s) vs {len(programs_per_puzzle)} program lists."
        )
    if not puzzles:
        return []

    bin_path = _resolve_binary(binary_path)
    lines: list[str] = []
    for puzzle, progs in zip(puzzles, programs_per_puzzle):
        if len(progs) > max_programs:
            parsed_progs = select_diverse_programs(puzzle, progs, max_programs=max_programs)
        else:
            parsed_progs = [_parse_program_value(p) for p in progs]
        payload = {
            "id": puzzle.id,
            "starting_values": list(puzzle.starting_values),
            "targets": list(puzzle.targets),
            "value_limit": puzzle.value_limit,
            "registers": puzzle.registers,
            "programs": parsed_progs,
            "max_nodes": max_nodes,
            "max_recipes": max_recipes,
            "max_programs": max_programs,
            "max_cross_per_node": max_cross_per_node,
        }
        lines.append(json.dumps(payload, separators=(",", ":")))
    stdin_text = "\n".join(lines) + "\n"

    cmd = [
        str(bin_path),
        "augment",
        "--max-nodes",
        str(max_nodes),
        "--max-recipes",
        str(max_recipes),
        "--max-programs",
        str(max_programs),
        "--max-cross-per-node",
        str(max_cross_per_node),
    ]
    eff_timeout = timeout_sec if timeout_sec is not None else max(60.0, len(puzzles) * 2.0 + 30.0)
    proc = subprocess.run(
        cmd,
        input=stdin_text,
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=_build_subprocess_env(),
        timeout=eff_timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"dag_scheduler augment exited with code {proc.returncode}: {proc.stderr.strip()}"
        )

    out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if len(out_lines) != len(puzzles):
        raise RuntimeError(
            f"dag_scheduler augment returned {len(out_lines)} line(s) for {len(puzzles)} puzzle(s)."
        )

    graphs: list[dict[str, Any]] = []
    for puzzle, raw_line in zip(puzzles, out_lines):
        rec = json.loads(raw_line)
        if rec.get("id") != puzzle.id:
            raise RuntimeError(
                f"dag_scheduler augment ID mismatch: expected {puzzle.id!r}, got {rec.get('id')!r}"
            )
        graphs.append(rec)
    return graphs


def _build_dag_nodes_from_cpsat(
    puzzle: Puzzle,
    nodes_vals: Sequence[int],
    num_start_unique: int,
    active_nodes: Sequence[int],
    active_recipe_for_node: dict[int, tuple[int, int, str]],
    ranks: dict[int, int],
) -> list[list[Any]]:
    """Convert an acyclic CP-SAT node/recipe selection into a Value-DAG aligned to `starting_values`."""
    dag_nodes: list[list[Any]] = []
    sv_first_idx: dict[int, int] = {}
    for idx, sv in enumerate(puzzle.starting_values):
        dag_nodes.append([int(sv), 0, 0, "in"])
        if sv not in sv_first_idx:
            sv_first_idx[int(sv)] = idx

    graph_id_to_dag_idx: dict[int, int] = {}
    for s_id in range(num_start_unique):
        val = int(nodes_vals[s_id])
        if val not in sv_first_idx:
            raise ValueError(f"Starting value {val} not found in puzzle.starting_values")
        graph_id_to_dag_idx[s_id] = sv_first_idx[val]

    # Sort active non-starting nodes strictly by topological rank (guaranteed valid DAG order).
    ordered = sorted(active_nodes, key=lambda v: (ranks[v], v))
    for v in ordered:
        a, b, op = active_recipe_for_node[v]
        if a not in graph_id_to_dag_idx or b not in graph_id_to_dag_idx:
            raise ValueError(
                f"Topological ordering violation at node {v} (parents {a}, {b} not materialized yet)"
            )
        p1 = graph_id_to_dag_idx[a]
        p2 = graph_id_to_dag_idx[b]
        graph_id_to_dag_idx[v] = len(dag_nodes)
        dag_nodes.append([int(nodes_vals[v]), p1, p2, op])
    return dag_nodes


def solve_recipe_graph_cpsat(
    puzzle: Puzzle,
    graph: dict[str, Any],
    *,
    time_limit: float = 5.0,
    strict_only: bool = True,
    max_retries: int = 2,
    cp_workers: int = 4,
    seed: int = 42,
    trials: int = 128,
    allow_remat: bool = True,
    scheduler: DagSchedulerClient | None = None,
    binary_path: str | Path | None = None,
) -> dict[str, Any]:
    """Solve exact Minimum Acyclic Value-DAG over `graph` with OR-Tools CP-SAT + 48-reg compile."""
    t0 = time.perf_counter()
    deadline = t0 + max(0.05, float(time_limit))

    inc_prog: Program | None = graph.get("incumbent_program")
    inc_len: int | None = graph.get("incumbent_len")
    if inc_prog is not None:
        vr_inc = verify_program(puzzle, inc_prog)
        if vr_inc.valid:
            inc_len = vr_inc.instruction_count
        else:
            inc_prog = None
            inc_len = None

    nodes_vals: list[int] = [int(v) for v in graph["nodes"]]
    n_nodes = len(nodes_vals)
    n_s = int(graph["num_start_unique"])
    target_node_ids = sorted({int(t) for t in graph["target_node_ids"]})
    target_non_start = [t for t in target_node_ids if t >= n_s]
    target_set = set(target_non_start)

    stats_in = graph.get("stats", {})
    base_diag: dict[str, Any] = {
        "id": puzzle.id,
        "status": "SKIPPED",
        "orig_len": inc_len,
        "new_len": inc_len,
        "dag_len": None,
        "saved": 0,
        "improved": False,
        "retries": 0,
        "used_spill": False,
        "used_remat": False,
        "remat_clones": 0,
        "num_nodes": n_nodes,
        "num_orig_recipes": stats_in.get("num_orig_recipes", 0),
        "num_cross_recipes": stats_in.get("num_cross_recipes", 0),
        "num_bridge_nodes": stats_in.get("num_bridge_nodes", 0),
        "num_bridge_recipes": stats_in.get("num_bridge_recipes", 0),
        "num_total_recipes": len(graph["recipes"]),
    }

    # Trivial 0-op puzzle (all targets already in starting_values)
    if not target_non_start:
        vr_empty = verify_program(puzzle, [])
        if vr_empty.valid:
            base_diag.update(
                {
                    "status": "TRIVIAL_ZERO",
                    "new_len": 0,
                    "dag_len": 0,
                    "saved": (inc_len - 0) if inc_len is not None else 0,
                    "improved": inc_len is not None and inc_len > 0,
                    "elapsed_sec": round(time.perf_counter() - t0, 4),
                    "program": [],
                }
            )
            return base_diag

    # Trivial lower bound: cannot solve non-start targets in 0 ops
    if strict_only and inc_len is not None and inc_len <= 1:
        base_diag.update(
            {
                "status": "OPTIMAL_INCUMBENT",
                "elapsed_sec": round(time.perf_counter() - t0, 4),
                "program": inc_prog if inc_prog is not None else [],
            }
        )
        return base_diag

    raw_recipes = graph["recipes"]
    non_start_nodes = list(range(n_s, n_nodes))

    # Build CP-SAT model
    model = cp_model.CpModel()
    use: dict[int, cp_model.IntVar] = {}
    for v in non_start_nodes:
        use[v] = model.NewBoolVar(f"u_{v}")

    for t in target_non_start:
        if t in use:
            model.Add(use[t] == 1)

    valid_recipes: list[tuple[int, int, int, str, int]] = []  # (orig_idx, a, b, op, out)
    recipes_by_out: dict[int, list[int]] = defaultdict(list)
    consumers_of: dict[int, list[int]] = defaultdict(list)
    rec: dict[int, cp_model.IntVar] = {}

    for r_idx, r_item in enumerate(raw_recipes):
        a, b, op, out = int(r_item[0]), int(r_item[1]), str(r_item[2]), int(r_item[3])
        if out < n_s or out >= n_nodes or a < 0 or a >= n_nodes or b < 0 or b >= n_nodes:
            continue
        if a == out or b == out:
            continue
        rv = model.NewBoolVar(f"r_{r_idx}")
        rec[r_idx] = rv
        valid_recipes.append((r_idx, a, b, op, out))
        recipes_by_out[out].append(r_idx)
        if a >= n_s:
            consumers_of[a].append(r_idx)
        if b >= n_s and b != a:
            consumers_of[b].append(r_idx)

    # Every active non-starting node MUST be produced by exactly one active recipe
    for v in non_start_nodes:
        prods = recipes_by_out.get(v)
        if not prods:
            model.Add(use[v] == 0)
        else:
            model.Add(sum(rec[r_idx] for r_idx in prods) == use[v])

    # Sound dead-leaf pruning: non-target active nodes must be consumed by at least one active recipe
    for v in non_start_nodes:
        if v in target_set:
            continue
        cons = consumers_of.get(v)
        if not cons:
            model.Add(use[v] == 0)
        else:
            model.AddBoolOr([use[v].Not()] + [rec[r_idx] for r_idx in cons])

    # Every active recipe requires its parent operands
    for r_idx, a, b, _op, _out in valid_recipes:
        rv = rec[r_idx]
        if a >= n_s:
            model.AddImplication(rv, use[a])
        if b >= n_s and b != a:
            model.AddImplication(rv, use[b])

    # STRICT ACYCLICITY: integer topological rank[v] in [1 .. max_rank] (rank[s] = 0 for s in S).
    # When an incumbent warm-start hint is provided, keep `total_used <= inc_len` so CP-SAT
    # validates the incumbent at t=0 and immediately activates LNS/RINS neighborhood search
    # around it (while Minimize(total_used) automatically tightens the internal bound to <= inc_len - 1).
    inc_node_ids = graph.get("incumbent_node_ids")
    inc_recipe_ids = graph.get("incumbent_recipe_ids")
    inc_ranks = graph.get("incumbent_ranks")
    has_inc_hint = inc_node_ids is not None and inc_recipe_ids is not None

    if strict_only and inc_len is not None:
        upper_obj = inc_len if has_inc_hint else max(1, inc_len - 1)
        max_rank = max(1, upper_obj)
    elif inc_len is not None:
        upper_obj = None
        max_rank = max(1, inc_len, len(non_start_nodes))
    else:
        upper_obj = None
        max_rank = max(1, len(non_start_nodes))

    rank: dict[int, cp_model.IntVar] = {}
    for v in non_start_nodes:
        rank[v] = model.NewIntVar(1, max_rank, f"rk_{v}")

    for r_idx, a, b, _op, out in valid_recipes:
        rv = rec[r_idx]
        if a >= n_s:
            model.Add(rank[out] >= rank[a] + 1).OnlyEnforceIf(rv)
        if b >= n_s and b != a:
            model.Add(rank[out] >= rank[b] + 1).OnlyEnforceIf(rv)

    total_used = sum(use[v] for v in non_start_nodes)
    if upper_obj is not None:
        model.Add(total_used <= upper_obj)
    model.Minimize(total_used)

    # Incumbent warm-start hint
    if has_inc_hint:
        inc_node_set = {int(v) for v in inc_node_ids}
        inc_rec_set = {int(r) for r in inc_recipe_ids}
        for v in non_start_nodes:
            model.AddHint(use[v], 1 if v in inc_node_set else 0)
            if inc_ranks is not None and v < len(inc_ranks) and inc_ranks[v] >= 1:
                rk_hint = min(max_rank, max(1, int(inc_ranks[v])))
            else:
                rk_hint = 1
            model.AddHint(rank[v], rk_hint)
        for r_idx, _a, _b, _op, _out in valid_recipes:
            model.AddHint(rec[r_idx], 1 if r_idx in inc_rec_set else 0)

    # Solve with spill-safe multi-solution retry + automatic 1-op remat fallback
    best_prog: Program | None = list(inc_prog) if inc_prog is not None else None
    best_len: int | None = inc_len
    best_dag_len: int | None = None
    best_used_spill = False
    best_used_remat = False
    best_remat_clones = 0
    final_status = "UNKNOWN"
    retries_used = 0

    own_scheduler = scheduler is None
    eff_scheduler = (
        DagSchedulerClient(binary_path=binary_path, trials=trials, seed=seed)
        if own_scheduler
        else scheduler
    )
    assert eff_scheduler is not None

    try:
        for attempt in range(max_retries + 1):
            rem_time = deadline - time.perf_counter()
            if rem_time <= 0.05:
                if final_status == "UNKNOWN":
                    final_status = "TIMEOUT"
                break

            solver = cp_model.CpSolver()
            solver.parameters.num_search_workers = max(1, int(cp_workers))
            solver.parameters.max_time_in_seconds = rem_time
            solver.parameters.random_seed = int(seed + attempt * 997)

            status = solver.Solve(model)
            status_name = solver.StatusName(status)
            final_status = status_name

            if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                break

            active_nodes = [v for v in non_start_nodes if solver.BooleanValue(use[v])]
            active_set = set(active_nodes)
            dag_len = len(active_nodes)

            # If warm-start feasible search did not beat current best_len, keep incumbent.
            if strict_only and best_len is not None and dag_len >= best_len:
                break

            active_recipe_for_node: dict[int, tuple[int, int, str]] = {}
            for r_idx, a, b, op, out in valid_recipes:
                if solver.BooleanValue(rec[r_idx]):
                    active_recipe_for_node[out] = (a, b, op)

            ranks_sol = {v: int(solver.Value(rank[v])) for v in active_nodes}

            # Compile Value-DAG to 48 registers (with automatic 1-op remat fallback if live >= 49!)
            dag_nodes = _build_dag_nodes_from_cpsat(
                puzzle,
                nodes_vals,
                n_s,
                active_nodes,
                active_recipe_for_node,
                ranks_sol,
            )
            max_remat = 0
            if allow_remat:
                if best_len is not None:
                    max_remat = max(0, min(3, best_len - dag_len - 1))
                else:
                    max_remat = 3
            sched_res = eff_scheduler.schedule(
                puzzle,
                dag_nodes,
                trials=trials,
                seed=seed + attempt * 131,
                max_remat_clones=max_remat,
            )

            compiled_valid = False
            compiled_len = 10**9
            compiled_prog: Program = []
            remat_clones = int(sched_res.get("remat_clones", 0))
            if sched_res.get("valid"):
                compiled_prog = sched_res["program"]
                vr = verify_program(puzzle, compiled_prog)
                if vr.valid:
                    compiled_valid = True
                    compiled_len = vr.instruction_count

            if compiled_valid and (best_len is None or compiled_len < best_len):
                best_prog = compiled_prog
                best_len = compiled_len
                best_dag_len = dag_len
                best_used_spill = bool(sched_res.get("used_spill", False))
                best_used_remat = remat_clones > 0
                best_remat_clones = remat_clones

                # Zero-spill, zero-remat solution matches CP-SAT objective -> done!
                if compiled_len <= dag_len:
                    break

                # Rematerialized or spilled but still improved over incumbent: try forbidding
                # this exact node-set to see if an even shorter DAG exists within budget.
                if attempt < max_retries:
                    retries_used += 1
                    model.AddBoolOr(
                        [use[v].Not() for v in active_nodes]
                        + [use[v] for v in non_start_nodes if v not in active_set]
                    )
                    model.Add(total_used <= best_len - 1)
                    continue
                break

            # Candidate spilled to >= best_len or failed compilation -> forbid exact node-set & retry
            if attempt < max_retries:
                retries_used += 1
                model.AddBoolOr(
                    [use[v].Not() for v in active_nodes]
                    + [use[v] for v in non_start_nodes if v not in active_set]
                )
            else:
                break
    finally:
        if own_scheduler:
            eff_scheduler.close()

    # Final strict monotonicity & verification guard
    if best_prog is not None:
        vr_final = verify_program(puzzle, best_prog)
        if not vr_final.valid or (
            inc_prog is not None
            and inc_len is not None
            and vr_final.instruction_count >= inc_len
        ):
            best_prog = inc_prog
            best_len = inc_len
            best_used_spill = False
            best_used_remat = False
            best_remat_clones = 0
        else:
            best_len = vr_final.instruction_count
    else:
        best_prog = inc_prog if inc_prog is not None else []
        best_len = inc_len

    saved = (inc_len - best_len) if (inc_len is not None and best_len is not None) else 0
    improved = saved > 0
    base_diag.update(
        {
            "status": final_status,
            "new_len": best_len,
            "dag_len": best_dag_len,
            "saved": saved,
            "improved": improved,
            "retries": retries_used,
            "used_spill": best_used_spill,
            "used_remat": best_used_remat,
            "remat_clones": best_remat_clones,
            "elapsed_sec": round(time.perf_counter() - t0, 4),
            "program": best_prog,
        }
    )
    return base_diag


# Per-worker persistent scheduler & augment clients (avoids spawning C++ process per puzzle)
_WORKER_SCHEDULER: DagSchedulerClient | None = None
_WORKER_SCHEDULER_KEY: tuple[str, int, int] | None = None
_WORKER_AUGMENTER: DagAugmentClient | None = None
_WORKER_AUGMENTER_KEY: tuple[str, int, int, int, int] | None = None


def _cleanup_worker_scheduler() -> None:
    global _WORKER_SCHEDULER, _WORKER_AUGMENTER
    if _WORKER_SCHEDULER is not None:
        _WORKER_SCHEDULER.close()
        _WORKER_SCHEDULER = None
    if _WORKER_AUGMENTER is not None:
        _WORKER_AUGMENTER.close()
        _WORKER_AUGMENTER = None


atexit.register(_cleanup_worker_scheduler)


def _solve_puzzle_two_pass(
    puzzle: Puzzle,
    graph: dict[str, Any],
    cand_programs: Sequence[Program | str],
    *,
    time_limit: float,
    strict_only: bool,
    max_retries: int,
    cp_workers: int,
    seed: int,
    trials: int,
    allow_remat: bool,
    max_nodes: int,
    max_recipes: int,
    max_programs: int,
    max_cross_per_node: int,
    enable_pass2: bool,
    scheduler: DagSchedulerClient,
    augmenter: DagAugmentClient | None,
    binary_path: str | Path,
) -> dict[str, Any]:
    """Run Pass 1 CP-SAT, and on a strict win with >= 35% budget left, inject the new winner,
    synthesize fresh cross-recipes around its nodes, and run Pass 2 iterative CP-SAT refinement."""
    t_start = time.perf_counter()
    res = solve_recipe_graph_cpsat(
        puzzle,
        graph,
        time_limit=time_limit,
        strict_only=strict_only,
        max_retries=max_retries,
        cp_workers=cp_workers,
        seed=seed,
        trials=trials,
        allow_remat=allow_remat,
        scheduler=scheduler,
        binary_path=binary_path,
    )
    res["pass2_improved"] = False
    res["pass2_saved"] = 0

    if not enable_pass2 or not res.get("improved"):
        return res

    rem_time = float(time_limit) - (time.perf_counter() - t_start)
    if rem_time < max(0.15, 0.35 * float(time_limit)):
        return res

    pass1_prog = res.get("program")
    pass1_len = res.get("new_len")
    orig_len = res.get("orig_len")
    if not pass1_prog or pass1_len is None or pass1_len <= 1:
        return res

    # Inject the new winner as the new incumbent alongside all puzzle candidates & re-augment
    new_cands: list[Program | str] = [pass1_prog] + list(cand_programs)
    if augmenter is not None:
        graph2 = augmenter.augment(
            puzzle,
            new_cands,
            max_nodes=max_nodes,
            max_recipes=max_recipes,
            max_programs=max_programs,
            max_cross_per_node=max_cross_per_node,
        )
    else:
        graph2 = augment_puzzles(
            [puzzle],
            [new_cands],
            max_nodes=max_nodes,
            max_recipes=max_recipes,
            max_programs=max_programs,
            max_cross_per_node=max_cross_per_node,
            binary_path=binary_path,
        )[0]

    if not graph2.get("valid"):
        return res

    rem_time2 = float(time_limit) - (time.perf_counter() - t_start)
    if rem_time2 <= 0.08:
        return res

    res2 = solve_recipe_graph_cpsat(
        puzzle,
        graph2,
        time_limit=rem_time2,
        strict_only=True,
        max_retries=max_retries,
        cp_workers=cp_workers,
        seed=seed + 7919,
        trials=trials,
        allow_remat=allow_remat,
        scheduler=scheduler,
        binary_path=binary_path,
    )
    if res2.get("improved") and res2.get("new_len") is not None and res2["new_len"] < pass1_len:
        vr2 = verify_program(puzzle, res2["program"])
        if vr2.valid and vr2.instruction_count < pass1_len:
            p2_len = vr2.instruction_count
            res["program"] = res2["program"]
            res["new_len"] = p2_len
            res["dag_len"] = res2.get("dag_len")
            res["saved"] = (orig_len - p2_len) if orig_len is not None else res["saved"]
            res["used_spill"] = bool(res2.get("used_spill", False))
            res["used_remat"] = bool(res.get("used_remat", False) or res2.get("used_remat", False))
            res["remat_clones"] = int(res2.get("remat_clones", 0))
            res["pass2_improved"] = True
            res["pass2_saved"] = pass1_len - p2_len
            res["elapsed_sec"] = round(time.perf_counter() - t_start, 4)
    return res


def _worker_solve_one(task: tuple[Any, ...]) -> dict[str, Any]:
    global _WORKER_SCHEDULER, _WORKER_SCHEDULER_KEY, _WORKER_AUGMENTER, _WORKER_AUGMENTER_KEY
    (
        puzzle,
        graph,
        cand_programs,
        time_limit,
        strict_only,
        max_retries,
        cp_workers,
        seed,
        trials,
        allow_remat,
        max_nodes,
        max_recipes,
        max_programs,
        max_cross_per_node,
        enable_pass2,
        bin_path_str,
    ) = task
    key = (bin_path_str, trials, seed)
    if _WORKER_SCHEDULER is None or _WORKER_SCHEDULER_KEY != key:
        if _WORKER_SCHEDULER is not None:
            _WORKER_SCHEDULER.close()
        _WORKER_SCHEDULER = DagSchedulerClient(
            binary_path=bin_path_str, trials=trials, seed=seed
        )
        _WORKER_SCHEDULER_KEY = key

    aug_key = (bin_path_str, max_nodes, max_recipes, max_programs, max_cross_per_node)
    if enable_pass2 and (_WORKER_AUGMENTER is None or _WORKER_AUGMENTER_KEY != aug_key):
        if _WORKER_AUGMENTER is not None:
            _WORKER_AUGMENTER.close()
        _WORKER_AUGMENTER = DagAugmentClient(
            binary_path=bin_path_str,
            max_nodes=max_nodes,
            max_recipes=max_recipes,
            max_programs=max_programs,
            max_cross_per_node=max_cross_per_node,
        )
        _WORKER_AUGMENTER_KEY = aug_key

    return _solve_puzzle_two_pass(
        puzzle,
        graph,
        cand_programs,
        time_limit=time_limit,
        strict_only=strict_only,
        max_retries=max_retries,
        cp_workers=cp_workers,
        seed=seed,
        trials=trials,
        allow_remat=allow_remat,
        max_nodes=max_nodes,
        max_recipes=max_recipes,
        max_programs=max_programs,
        max_cross_per_node=max_cross_per_node,
        enable_pass2=enable_pass2,
        scheduler=_WORKER_SCHEDULER,
        augmenter=_WORKER_AUGMENTER if enable_pass2 else None,
        binary_path=bin_path_str,
    )


def recombine_puzzles(
    puzzles: Sequence[Puzzle],
    programs_per_puzzle: Sequence[Sequence[Program | str]],
    *,
    time_per_puzzle: float = 5.0,
    workers: int | None = None,
    cp_workers: int | None = None,
    max_nodes: int = 1800,
    max_recipes: int = 9500,
    max_programs: int = 24,
    max_cross_per_node: int = 16,
    strict_only: bool = True,
    max_retries: int = 2,
    seed: int = 42,
    trials: int = 128,
    allow_remat: bool = True,
    enable_pass2: bool = True,
    binary_path: str | Path | None = None,
) -> tuple[list[Program], list[dict[str, Any]]]:
    """Run full augment -> CP-SAT (with Pass-2 refinement on wins) -> schedule -> verify pipeline."""
    if not puzzles:
        return [], []
    bin_path = _resolve_binary(binary_path)
    graphs = augment_puzzles(
        puzzles,
        programs_per_puzzle,
        max_nodes=max_nodes,
        max_recipes=max_recipes,
        max_programs=max_programs,
        max_cross_per_node=max_cross_per_node,
        binary_path=bin_path,
    )

    n_cpu = os.cpu_count() or 4
    if cp_workers is not None:
        eff_cp_workers = max(1, int(cp_workers))
    elif workers is not None:
        eff_cp_workers = max(1, min(4, n_cpu // max(1, int(workers))))
    else:
        eff_cp_workers = 4 if n_cpu >= 8 else max(1, min(2, n_cpu))

    if workers is not None:
        eff_workers = max(1, int(workers))
    else:
        eff_workers = max(1, min(n_cpu // eff_cp_workers, 8))
    eff_workers = max(1, min(eff_workers, len(puzzles)))

    results: list[dict[str, Any]] = []
    if eff_workers == 1:
        with (
            DagSchedulerClient(binary_path=bin_path, trials=trials, seed=seed) as sched,
            DagAugmentClient(
                binary_path=bin_path,
                max_nodes=max_nodes,
                max_recipes=max_recipes,
                max_programs=max_programs,
                max_cross_per_node=max_cross_per_node,
            ) as aug_client,
        ):
            for idx, (puzzle, graph, cand_progs) in enumerate(
                zip(puzzles, graphs, programs_per_puzzle)
            ):
                if not graph.get("valid"):
                    raise RuntimeError(
                        f"Augment failed for {puzzle.id}: {graph.get('error', 'unknown')}"
                    )
                res = _solve_puzzle_two_pass(
                    puzzle,
                    graph,
                    cand_progs,
                    time_limit=time_per_puzzle,
                    strict_only=strict_only,
                    max_retries=max_retries,
                    cp_workers=eff_cp_workers,
                    seed=seed + idx,
                    trials=trials,
                    allow_remat=allow_remat,
                    max_nodes=max_nodes,
                    max_recipes=max_recipes,
                    max_programs=max_programs,
                    max_cross_per_node=max_cross_per_node,
                    enable_pass2=enable_pass2,
                    scheduler=sched,
                    augmenter=aug_client if enable_pass2 else None,
                    binary_path=bin_path,
                )
                results.append(res)
    else:
        tasks = []
        for idx, (puzzle, graph, cand_progs) in enumerate(
            zip(puzzles, graphs, programs_per_puzzle)
        ):
            if not graph.get("valid"):
                raise RuntimeError(
                    f"Augment failed for {puzzle.id}: {graph.get('error', 'unknown')}"
                )
            tasks.append(
                (
                    puzzle,
                    graph,
                    list(cand_progs),
                    time_per_puzzle,
                    strict_only,
                    max_retries,
                    eff_cp_workers,
                    seed + idx,
                    trials,
                    allow_remat,
                    max_nodes,
                    max_recipes,
                    max_programs,
                    max_cross_per_node,
                    enable_pass2,
                    str(bin_path),
                )
            )
        with concurrent.futures.ProcessPoolExecutor(max_workers=eff_workers) as pool:
            results = list(pool.map(_worker_solve_one, tasks))

    final_programs: list[Program] = []
    for puzzle, res in zip(puzzles, results):
        prog = res["program"]
        vr = verify_program(puzzle, prog)
        if not vr.valid:
            raise RuntimeError(f"Post-recombination verification failed for {puzzle.id}: {vr.error}")
        final_programs.append(prog)
    return final_programs, results


def _csv_matches_puzzles(csv_path: Path, expected_ids: set[str]) -> bool:
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header != ["id", "program"]:
                return False
            found_ids: set[str] = set()
            for row in reader:
                if len(row) < 2:
                    return False
                found_ids.add(row[0])
            return found_ids == expected_ids
    except (OSError, UnicodeDecodeError, csv.Error):
        return False


def discover_auto_runs(
    puzzles: Sequence[Puzzle],
    *,
    runs_dir: str | Path = "runs",
    best_csv: str | Path = DEFAULT_BEST_CSV,
    max_files: int = 12,
) -> list[Path]:
    """Auto-select diverse valid runs matching the puzzle dataset, best file first."""
    expected_ids = {p.id for p in puzzles}
    runs_path = Path(runs_dir)
    candidates: list[tuple[int, str, Path]] = []  # (score, solver_key, path)
    seen_resolved: set[Path] = set()

    def register_csv(path: Path, solver_key: str, hinted_score: int | None = None) -> None:
        if not path.is_file():
            return
        res_p = path.resolve()
        if res_p in seen_resolved:
            return
        if not _csv_matches_puzzles(path, expected_ids):
            return
        if hinted_score is None:
            rep = verify_submission_csv_fast_score(puzzles, path)
            if rep is None:
                return
            hinted_score = rep
        seen_resolved.add(res_p)
        candidates.append((hinted_score, solver_key, path))

    # 1. Check best_merged.csv first if it matches this dataset
    best_path = Path(best_csv)
    if best_path.is_file():
        register_csv(best_path, "__best_merged__", hinted_score=None)

    # 2. Read runs/history.jsonl for fast metadata & solver diversity
    history_file = runs_path / "history.jsonl"
    if history_file.is_file():
        for line in history_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("num_valid") != len(puzzles) or rec.get("num_invalid", 0) != 0:
                continue
            sub_str = rec.get("submission_csv")
            if not sub_str:
                continue
            sub_p = Path(sub_str)
            if not sub_p.is_absolute():
                if not sub_p.exists() and (REPO_ROOT / sub_p).exists():
                    sub_p = REPO_ROOT / sub_p
            solver_key = str(rec.get("solver") or sub_p.parent.name)
            total_ins = rec.get("total_instructions")
            register_csv(
                sub_p,
                solver_key,
                hinted_score=int(total_ins) if isinstance(total_ins, int) else None,
            )

    # 3. Also scan any runs/*/submission.csv not in history.jsonl
    if runs_path.is_dir():
        for sub_p in sorted(runs_path.glob("*/submission.csv")):
            solver_key = sub_p.parent.name.split("_", 2)[-1]
            register_csv(sub_p, solver_key, hinted_score=None)

    if not candidates:
        return []

    candidates.sort(key=lambda item: (item[0], str(item[2])))

    # Always pick the single best file first, then best per distinct solver family,
    # then fill remaining slots up to max_files with next-best runs.
    selected: list[Path] = []
    selected_set: set[Path] = set()
    used_solvers: set[str] = set()

    # Best overall always first
    selected.append(candidates[0][2])
    selected_set.add(candidates[0][2].resolve())
    used_solvers.add(candidates[0][1])

    # Best per distinct solver family
    for _score, solver_key, path in candidates[1:]:
        if len(selected) >= max_files:
            break
        if solver_key not in used_solvers:
            used_solvers.add(solver_key)
            selected.append(path)
            selected_set.add(path.resolve())

    # Fill any remaining slots with runner-up strong runs (e.g. different seeds)
    for _score, _solver_key, path in candidates[1:]:
        if len(selected) >= max_files:
            break
        if path.resolve() not in selected_set:
            selected.append(path)
            selected_set.add(path.resolve())

    return selected


def load_basins_archive_jsonl(
    archive_path: str | Path,
    puzzle_by_id: dict[str, Puzzle],
) -> dict[str, list[Program]]:
    """Load and strictly verify candidate programs from a `basins_archive.jsonl` file."""
    out: dict[str, list[Program]] = defaultdict(list)
    p = Path(archive_path)
    if not p.is_file():
        return out
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            pid = rec.get("id")
            if not isinstance(pid, str) or pid not in puzzle_by_id:
                continue
            puzzle = puzzle_by_id[pid]
            basins = rec.get("basins")
            if not isinstance(basins, list):
                continue
            for item in basins:
                if not isinstance(item, dict) or "program" not in item:
                    continue
                prog = item["program"]
                if not isinstance(prog, list):
                    continue
                vr = verify_program(puzzle, prog)
                if vr.valid:
                    out[pid].append(prog)
    return out


def _dataset_prefix_of_id(pid: str) -> str | None:
    """Return canonical dataset prefix ('practice_' or 'scored_') when present."""
    if pid.startswith("practice_"):
        return "practice_"
    if pid.startswith("scored_"):
        return "scored_"
    return None


def discover_auto_basins(
    puzzles: Sequence[Puzzle],
    *,
    runs_dir: str | Path = "runs",
    max_archives: int = 8,
) -> list[Path]:
    """Dataset-safe auto-discovery of up to `max_archives` most recent backbone/arbor/r1cong basin archives
    scanning `runs/*_cpp_backbone/basins_archive.jsonl`, `runs/basins_backbone_*.jsonl`,
    `runs/*_cpp_arbor/basins_archive.jsonl`, `runs/basins_arbor_*.jsonl`,
    `runs/*_cpp_r1cong/basins_archive.jsonl`, and `runs/basins_r1cong_*.jsonl`.

    Peeks at the first line's `"id"` and strictly skips archives belonging to a different dataset
    (e.g., never loads `practice_*` archives when running on `scored_*` puzzles).
    """
    expected_ids = {p.id for p in puzzles}
    if not expected_ids:
        return []
    expected_prefixes = {
        pref for pid in expected_ids if (pref := _dataset_prefix_of_id(pid)) is not None
    }
    runs_path = Path(runs_dir)
    if not runs_path.is_dir():
        return []

    raw_candidates: list[Path] = []
    seen_res: set[Path] = set()
    for pat in (
        "*_cpp_backbone/basins_archive.jsonl",
        "basins_backbone_*.jsonl",
        "*_cpp_arbor/basins_archive.jsonl",
        "basins_arbor_*.jsonl",
        "*_cpp_r1cong/basins_archive.jsonl",
        "basins_r1cong_*.jsonl",
    ):
        for p in runs_path.glob(pat):
            if p.is_file():
                rp = p.resolve()
                if rp not in seen_res:
                    seen_res.add(rp)
                    raw_candidates.append(p)

    # Sort newest first (mtime descending, tie-break by path name descending)
    candidates = sorted(
        raw_candidates,
        key=lambda p: (p.stat().st_mtime_ns, p.parent.name, p.name),
        reverse=True,
    )

    selected: list[Path] = []
    for arch_p in candidates:
        if len(selected) >= max_archives:
            break
        try:
            first_id: str | None = None
            matched = False
            dataset_conflict = False
            with arch_p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    rid = rec.get("id")
                    if not isinstance(rid, str):
                        continue
                    if first_id is None:
                        first_id = rid
                        first_pref = _dataset_prefix_of_id(first_id)
                        if expected_prefixes and first_pref is not None and first_pref not in expected_prefixes:
                            dataset_conflict = True
                            break
                        if expected_prefixes and first_pref is None and first_id not in expected_ids:
                            dataset_conflict = True
                            break
                    if rid in expected_ids:
                        matched = True
                        break
            if not dataset_conflict and matched:
                selected.append(arch_p)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
    return selected


def verify_submission_csv_fast_score(puzzles: Sequence[Puzzle], csv_path: Path) -> int | None:
    """Verify a submission CSV against `puzzles` and return total instructions or None."""
    try:
        raw = load_submission_csv(csv_path)
    except (OSError, ValueError):
        return None
    if len(raw) != len(puzzles):
        return None
    total = 0
    for p in puzzles:
        if p.id not in raw:
            return None
        vr = verify_program(p, raw[p.id])
        if not vr.valid:
            return None
        total += vr.instruction_count
    return total


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Milestone 3: Cross-Solution Recipe-Graph CP-SAT Recombiner for Santa 2026."
        )
    )
    parser.add_argument(
        "--puzzles",
        "-p",
        default="data/puzzles.csv",
        help="Path to puzzles CSV (default: data/puzzles.csv).",
    )
    parser.add_argument(
        "--inputs",
        "-i",
        nargs="+",
        default=None,
        help="Two or more (or 1+) input submission CSVs to recombine.",
    )
    parser.add_argument(
        "--extra-basins",
        nargs="+",
        default=None,
        help="One or more `basins_archive.jsonl` files from `cpp_backbone --export-basins`.",
    )
    parser.add_argument(
        "--auto-runs",
        action="store_true",
        help="Auto-select diverse valid runs in runs/ matching the puzzle dataset (best first), plus up to 12 recent dataset-matched backbone/arbor/r1cong basin archives.",
    )
    parser.add_argument(
        "--output",
        "--out",
        "-o",
        dest="output",
        default=None,
        help="Optional output submission CSV path (default: runs/<run_id>/submission.csv).",
    )
    parser.add_argument(
        "--time-per-puzzle",
        type=float,
        default=5.0,
        help="CP-SAT wall-clock budget in seconds per puzzle (default: 5.0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel puzzle worker processes (default: auto-balanced with --cp-workers for zero oversubscription).",
    )
    parser.add_argument(
        "--cp-workers",
        type=int,
        default=None,
        help="CP-SAT internal search workers per puzzle (default: auto up to 4 to enable LNS with workers*cp_workers <= cpu_count).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Optional: recombine only the K longest puzzles (leaving others at best input).",
    )
    parser.add_argument(
        "--ids",
        default=None,
        help="Optional comma-separated puzzle IDs to recombine.",
    )
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=1800,
        help="Max unique union values per puzzle Recipe Graph (default: 1800, hard cap 3000).",
    )
    parser.add_argument(
        "--max-recipes",
        type=int,
        default=9500,
        help="Max recipes per puzzle Recipe Graph (default: 9500).",
    )
    parser.add_argument(
        "--max-programs",
        type=int,
        default=24,
        help="Max diverse input programs selected per puzzle in augment mode (default: 24).",
    )
    parser.add_argument(
        "--max-cross-per-node",
        type=int,
        default=16,
        help="Max newly discovered cross-recipes kept per output node (default: 16).",
    )
    parser.add_argument(
        "--strict-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Constrain CP-SAT to sum(use) <= best_len - 1 (default: True).",
    )
    parser.add_argument(
        "--remat",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable automatic 1-op live-range-splitting rematerialization fallback when DAG hits live >= 49 (default: True).",
    )
    parser.add_argument(
        "--pass2",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable automatic 2-Pass iterative CP-SAT refinement on strict wins when >= 35%% budget remains (default: True).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Max no-good-cut retries if a shorter DAG spills to >= best_len (default: 2).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=128,
        help="Max randomized scheduler trials in dag_scheduler schedule mode (default: 128).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic PRNG seed (default: 42).",
    )
    parser.add_argument(
        "--runs-dir",
        default="runs",
        help="Directory for experiment artifacts and history.jsonl (default: runs).",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Atomically merge improved valid programs into --best via src/merger.py.",
    )
    parser.add_argument(
        "--best",
        default=str(DEFAULT_BEST_CSV),
        help="Path to best merged submission CSV for --merge (default: submissions/best_merged.csv).",
    )
    parser.add_argument(
        "--binary",
        default=None,
        help="Optional explicit path to compiled dag_scheduler binary.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    all_puzzles = load_puzzles(args.puzzles)
    puzzle_by_id = {p.id: p for p in all_puzzles}

    input_paths: list[Path] = []
    seen_paths: set[Path] = set()
    if args.inputs:
        for raw_p in args.inputs:
            p = Path(raw_p)
            if not p.is_file():
                print(f"ERROR: Input CSV not found: {p}", file=sys.stderr)
                return 1
            rp = p.resolve()
            if rp not in seen_paths:
                seen_paths.add(rp)
                input_paths.append(p)
    if args.auto_runs:
        for p in discover_auto_runs(all_puzzles, runs_dir=args.runs_dir, best_csv=args.best):
            rp = p.resolve()
            if rp not in seen_paths:
                seen_paths.add(rp)
                input_paths.append(p)

    # Collect extra multi-basin archives (--extra-basins + auto-discovery when --auto-runs)
    basin_archive_paths: list[Path] = []
    seen_archive_paths: set[Path] = set()
    if args.extra_basins:
        for raw_bp in args.extra_basins:
            bp = Path(raw_bp)
            if not bp.is_file():
                print(f"ERROR: Extra basins archive not found: {bp}", file=sys.stderr)
                return 1
            rbp = bp.resolve()
            if rbp not in seen_archive_paths:
                seen_archive_paths.add(rbp)
                basin_archive_paths.append(bp)
    if args.auto_runs:
        for bp in discover_auto_basins(all_puzzles, runs_dir=args.runs_dir, max_archives=12):
            rbp = bp.resolve()
            if rbp not in seen_archive_paths:
                seen_archive_paths.add(rbp)
                basin_archive_paths.append(bp)

    if not input_paths:
        print("ERROR: Provide --inputs <csv...> and/or --auto-runs.", file=sys.stderr)
        return 1

    # Load and strictly verify every input CSV; track primary best CSV and per-puzzle incumbent best
    loaded_subs: list[tuple[Path, dict[str, str], dict[str, int], int]] = []
    for path in input_paths:
        raw_sub = load_submission_csv(path)
        counts: dict[str, int] = {}
        valid_sub = True
        for puzzle in all_puzzles:
            if puzzle.id not in raw_sub:
                print(f"WARNING: Skipping {path} (missing {puzzle.id}).", file=sys.stderr)
                valid_sub = False
                break
            vr = verify_program(puzzle, raw_sub[puzzle.id])
            if not vr.valid:
                print(
                    f"WARNING: Skipping {path} (invalid program for {puzzle.id}: {vr.error}).",
                    file=sys.stderr,
                )
                valid_sub = False
                break
            counts[puzzle.id] = vr.instruction_count
        if valid_sub:
            loaded_subs.append((path, raw_sub, counts, sum(counts.values())))

    if not loaded_subs:
        print("ERROR: No valid input submissions matching puzzles CSV.", file=sys.stderr)
        return 1

    # Sort loaded inputs so the best single input file is always index 0
    loaded_subs.sort(key=lambda x: x[3])
    primary_path, primary_sub, primary_counts, primary_total = loaded_subs[0]

    # Load verified candidate basins from all basins_archive.jsonl files
    archive_progs_by_id: dict[str, list[Program]] = defaultdict(list)
    total_archive_basins_loaded = 0
    for arch_path in basin_archive_paths:
        loaded_arch = load_basins_archive_jsonl(arch_path, puzzle_by_id)
        for pid, plist in loaded_arch.items():
            archive_progs_by_id[pid].extend(plist)
            total_archive_basins_loaded += len(plist)

    # Per-puzzle min-of-inputs incumbent before CP-SAT recombination
    incumbent_str: dict[str, str] = {}
    incumbent_counts: dict[str, int] = {}
    programs_by_id: dict[str, list[str]] = {}
    csv_only_vals_by_id: dict[str, set[int]] = {}
    archive_only_vals_by_id: dict[str, set[int]] = {}
    for puzzle in all_puzzles:
        best_s = primary_sub[puzzle.id]
        best_c = primary_counts[puzzle.id]
        progs_list: list[str] = []
        seen_prog_str: set[str] = set()
        for _path, raw_sub, counts, _tot in loaded_subs:
            ps = raw_sub[puzzle.id]
            c = counts[puzzle.id]
            if c < best_c:
                best_c = c
                best_s = ps
            if ps not in seen_prog_str:
                seen_prog_str.add(ps)
                progs_list.append(ps)
        arch_list = archive_progs_by_id.get(puzzle.id, [])
        if arch_list:
            csv_vals: set[int] = set()
            for ps in progs_list:
                csv_vals.update(_simulate_program_values(puzzle, _parse_program_value(ps)))
            csv_only_vals_by_id[puzzle.id] = csv_vals
            arch_vals: set[int] = set()
            for aprog in arch_list:
                aps = serialize_program(aprog)
                arch_vals.update(_simulate_program_values(puzzle, aprog))
                if aps not in seen_prog_str:
                    seen_prog_str.add(aps)
                    progs_list.append(aps)
            archive_only_vals_by_id[puzzle.id] = arch_vals - csv_vals
        incumbent_str[puzzle.id] = best_s
        incumbent_counts[puzzle.id] = best_c
        programs_by_id[puzzle.id] = progs_list

    input_merge_total = sum(incumbent_counts.values())

    # Select puzzle subset
    selected: list[Puzzle] = list(all_puzzles)
    if args.ids:
        wanted = {tok.strip() for tok in args.ids.split(",") if tok.strip()}
        missing = sorted(wanted - set(puzzle_by_id.keys()))
        if missing:
            raise ValueError(f"Requested puzzle ID(s) not found: {missing}")
        selected = [p for p in selected if p.id in wanted]
    if args.top_k is not None:
        if args.top_k < 1:
            raise ValueError("--top-k must be >= 1")
        selected = sorted(selected, key=lambda p: (-incumbent_counts[p.id], p.id))[: args.top_k]

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"{timestamp}_cpsat_recombiner"
    runs_dir = Path(args.runs_dir)
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    selected_progs_lists = [programs_by_id[p.id] for p in selected]
    recombined_progs, diags = recombine_puzzles(
        selected,
        selected_progs_lists,
        time_per_puzzle=args.time_per_puzzle,
        workers=args.workers,
        cp_workers=args.cp_workers,
        max_nodes=args.max_nodes,
        max_recipes=args.max_recipes,
        max_programs=args.max_programs,
        max_cross_per_node=args.max_cross_per_node,
        strict_only=args.strict_only,
        max_retries=args.max_retries,
        seed=args.seed,
        trials=args.trials,
        allow_remat=args.remat,
        enable_pass2=args.pass2,
        binary_path=args.binary,
    )
    elapsed_sec = time.perf_counter() - t0

    # Assemble full output submission (strictly monotonic vs incumbent_counts!)
    out_serialized: dict[str, str] = dict(incumbent_str)
    cpsat_improved: list[tuple[str, int, int]] = []
    vs_primary_improved: list[tuple[str, int, int]] = []
    per_puzzle_stats: dict[str, dict[str, Any]] = {}
    remat_compiled_wins = 0
    archive_basin_wins = 0
    pass2_wins = 0

    for puzzle, new_prog, diag in zip(selected, recombined_progs, diags):
        inc_len = incumbent_counts[puzzle.id]
        prim_len = primary_counts[puzzle.id]
        cand_str = serialize_program(new_prog)
        vr = verify_program(puzzle, cand_str)
        used_archive_basin = False
        if vr.valid and vr.instruction_count < inc_len:
            out_serialized[puzzle.id] = cand_str
            new_len = vr.instruction_count
            cpsat_improved.append((puzzle.id, inc_len, new_len))
            if diag.get("used_remat"):
                remat_compiled_wins += 1
            if diag.get("pass2_improved"):
                pass2_wins += 1
            arch_only = archive_only_vals_by_id.get(puzzle.id)
            if arch_only:
                win_vals = _simulate_program_values(puzzle, new_prog)
                if win_vals & arch_only:
                    used_archive_basin = True
                    archive_basin_wins += 1
        else:
            new_len = inc_len
        if new_len < prim_len:
            vs_primary_improved.append((puzzle.id, prim_len, new_len))
        per_puzzle_stats[puzzle.id] = {
            "primary_instructions": prim_len,
            "incumbent_instructions": inc_len,
            "new_instructions": new_len,
            "saved_vs_incumbent": inc_len - new_len,
            "saved_vs_primary": prim_len - new_len,
            "status": diag["status"],
            "dag_len": diag["dag_len"],
            "num_nodes": diag["num_nodes"],
            "num_orig_recipes": diag["num_orig_recipes"],
            "num_cross_recipes": diag["num_cross_recipes"],
            "num_bridge_nodes": diag.get("num_bridge_nodes", 0),
            "num_bridge_recipes": diag.get("num_bridge_recipes", 0),
            "retries": diag["retries"],
            "used_spill": diag["used_spill"],
            "used_remat": diag.get("used_remat", False),
            "remat_clones": diag.get("remat_clones", 0),
            "pass2_improved": bool(diag.get("pass2_improved", False)),
            "pass2_saved": int(diag.get("pass2_saved", 0)),
            "used_archive_basin": used_archive_basin,
            "elapsed_sec": diag["elapsed_sec"],
            "family": puzzle.family,
        }

    # Include any unselected puzzles that improved via input merge vs primary
    selected_ids = {p.id for p in selected}
    for puzzle in all_puzzles:
        if puzzle.id in selected_ids:
            continue
        if incumbent_counts[puzzle.id] < primary_counts[puzzle.id]:
            vs_primary_improved.append(
                (puzzle.id, primary_counts[puzzle.id], incumbent_counts[puzzle.id])
            )

    out_csv = Path(args.output) if args.output else run_dir / "submission.csv"
    write_submission_csv_atomic(
        out_csv,
        [p.id for p in all_puzzles],
        out_serialized,
        puzzles_csv=args.puzzles,
    )

    report = verify_submission_csv(args.puzzles, out_csv)
    if not report.valid:
        print(f"ERROR: Output CSV failed verification: {report.errors[:5]}", file=sys.stderr)
        return 1

    new_total = report.total_instructions
    saved_vs_primary = primary_total - new_total
    saved_vs_incumbent = input_merge_total - new_total
    final_counts = [report.per_puzzle_counts[p.id] for p in all_puzzles]

    family_stats: dict[str, dict[str, int]] = {}
    if any(p.family for p in all_puzzles):
        fam_agg: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
        for p in all_puzzles:
            fam = p.family or "unknown"
            pl = primary_counts[p.id]
            il = incumbent_counts[p.id]
            nl = report.per_puzzle_counts[p.id]
            fam_agg[fam][0] += pl
            fam_agg[fam][1] += il
            fam_agg[fam][2] += nl
            fam_agg[fam][3] += 1 if nl < pl else 0
            fam_agg[fam][4] += 1 if nl < il else 0
            fam_agg[fam][5] += 1
        for fam in sorted(fam_agg.keys()):
            pl, il, nl, imp_p, imp_i, cnt = fam_agg[fam]
            family_stats[fam] = {
                "puzzles": cnt,
                "primary_instructions": pl,
                "incumbent_instructions": il,
                "new_instructions": nl,
                "saved_vs_primary": pl - nl,
                "saved_vs_incumbent": il - nl,
                "improved_vs_primary": imp_p,
                "improved_vs_incumbent": imp_i,
            }

    summary: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "solver": "cpsat_recombiner",
        "puzzles_csv": str(args.puzzles),
        "input_csvs": [str(x[0]) for x in loaded_subs],
        "extra_basins": [str(p) for p in basin_archive_paths],
        "num_archive_basins_loaded": total_archive_basins_loaded,
        "primary_input_csv": str(primary_path),
        "num_inputs": len(loaded_subs),
        "num_selected": len(selected),
        "is_full_dataset": len(selected) == len(all_puzzles),
        "num_valid": report.num_valid,
        "num_invalid": report.num_invalid,
        "primary_total_instructions": primary_total,
        "input_merge_total_instructions": input_merge_total,
        "old_total_instructions": primary_total,
        "total_instructions": new_total,
        "total_saved": saved_vs_primary,
        "saved_vs_incumbent": saved_vs_incumbent,
        "improved_count": len(vs_primary_improved),
        "cpsat_improved_count": len(cpsat_improved),
        "remat_compiled_wins": remat_compiled_wins,
        "archive_basin_wins": archive_basin_wins,
        "pass2_wins": pass2_wins,
        "mean_instructions": round(statistics.mean(final_counts), 2) if final_counts else 0.0,
        "median_instructions": round(statistics.median(final_counts), 2) if final_counts else 0.0,
        "min_instructions": min(final_counts) if final_counts else 0,
        "max_instructions": report.max_instructions,
        "max_bytes": report.max_bytes,
        "elapsed_sec": round(elapsed_sec, 3),
        "seed": args.seed,
        "params": {
            "time_per_puzzle": args.time_per_puzzle,
            "workers": args.workers,
            "cp_workers": args.cp_workers,
            "top_k": args.top_k,
            "max_nodes": args.max_nodes,
            "max_recipes": args.max_recipes,
            "max_programs": args.max_programs,
            "max_cross_per_node": args.max_cross_per_node,
            "strict_only": args.strict_only,
            "remat": args.remat,
            "pass2": args.pass2,
            "max_retries": args.max_retries,
            "trials": args.trials,
            "seed": args.seed,
        },
        "submission_csv": str(out_csv),
    }
    if family_stats:
        summary["per_family"] = family_stats

    if args.merge:
        merge_report = merge_programs(
            puzzles_csv=args.puzzles,
            candidate_programs=out_serialized,
            best_csv=args.best,
        )
        summary["merge"] = {
            "best_csv": str(merge_report.best_csv),
            "bootstrapped": merge_report.bootstrapped,
            "improved_count": merge_report.improved_count,
            "total_saved": merge_report.total_saved,
            "old_total": merge_report.old_total,
            "new_total": merge_report.new_total,
            "skipped_invalid": merge_report.skipped_invalid,
            "skipped_not_shorter": merge_report.skipped_not_shorter,
            "wrote_file": merge_report.wrote_file,
        }

    stats_payload = {
        "summary": summary,
        "top_cpsat_improvements": [
            {"id": pid, "old": ol, "new": nl, "saved": ol - nl}
            for pid, ol, nl in sorted(cpsat_improved, key=lambda x: -(x[1] - x[2]))[:50]
        ],
        "top_vs_primary_improvements": [
            {"id": pid, "old": ol, "new": nl, "saved": ol - nl}
            for pid, ol, nl in sorted(vs_primary_improved, key=lambda x: -(x[1] - x[2]))[:50]
        ],
        "per_puzzle": per_puzzle_stats,
    }
    (run_dir / "stats.json").write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")

    history_path = runs_dir / "history.jsonl"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as hf:
        hf.write(json.dumps(summary) + "\n")

    print(f"Run ID: {run_id}")
    print(f"Inputs ({len(loaded_subs)}): primary={primary_path} ({primary_total:,})")
    print(f"Verified: {report.num_valid}/{report.num_puzzles} valid | Elapsed: {elapsed_sec:.2f}s")
    print(
        f"Score: primary {primary_total:,} -> input-merge {input_merge_total:,} -> "
        f"CP-SAT {new_total:,} (total saved -{saved_vs_primary:,} across {len(vs_primary_improved)} puzzles; "
        f"CP-SAT saved -{saved_vs_incumbent:,} beyond input-merge across {len(cpsat_improved)}/{len(selected)} puzzles)"
    )
    print(
        f"Archive basins loaded: {total_archive_basins_loaded} ({len(basin_archive_paths)} file(s)) | "
        f"archive_basin_wins={archive_basin_wins} | pass2_wins={pass2_wins} | remat_compiled_wins={remat_compiled_wins}"
    )
    print(
        f"Max ops: {report.max_instructions} | Max bytes: {report.max_bytes:,} | Out: {out_csv}"
    )
    if family_stats:
        print("Per-family breakdown (primary -> input-merge -> CP-SAT):")
        for fam, fs in family_stats.items():
            print(
                f"  - {fam:14s}: {fs['primary_instructions']:6,} -> "
                f"{fs['incumbent_instructions']:6,} -> {fs['new_instructions']:6,} "
                f"(vs primary -{fs['saved_vs_primary']}, {fs['improved_vs_primary']}/{fs['puzzles']}; "
                f"CP-SAT -{fs['saved_vs_incumbent']}, {fs['improved_vs_incumbent']}/{fs['puzzles']})"
            )
    if cpsat_improved:
        print("Top CP-SAT improvements (beyond input-merge):")
        for pid, ol, nl in sorted(cpsat_improved, key=lambda x: -(x[1] - x[2]))[:15]:
            print(f"  - {pid}: {ol} -> {nl} (-{ol - nl})")
    if args.merge:
        m = summary["merge"]
        print(
            f"Merged into {m['best_csv']}: {m['old_total']} -> {m['new_total']} "
            f"(saved {m['total_saved']:,} across {m['improved_count']} puzzles)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
