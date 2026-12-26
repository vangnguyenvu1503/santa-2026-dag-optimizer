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
from collections import defaultdict, deque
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
        anchor_values: Sequence[int] | None = None,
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
        if anchor_values:
            payload["anchor_values"] = [int(v) for v in anchor_values]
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
    anchor_values: Sequence[int] | None = None,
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
            anchor_values=anchor_values,
        )


def _extract_anchor_values(puzzle: Puzzle, prog: Program | None) -> list[int]:
    """Simulate a valid program and return unique non-starting values in chronological order."""
    if not prog:
        return []
    regs: list[int | None] = [None] * puzzle.registers
    for idx, sv in enumerate(puzzle.starting_values):
        regs[idx] = sv
    start_set = set(puzzle.starting_values)
    seen: set[int] = set()
    ordered: list[int] = []
    for op, i, j, d in prog:
        a = regs[int(i)]
        b = regs[int(j)]
        if a is None or b is None:
            return []
        if op == "+":
            res = a + b
        elif op == "-":
            if a <= b:
                return []
            res = a - b
        elif op == "*":
            res = a * b
        elif op == "/":
            if b <= 0 or a % b != 0:
                return []
            res = a // b
        else:
            return []
        if res < 1 or res > puzzle.value_limit:
            return []
        regs[int(d)] = res
        if res not in start_set and res not in seen:
            seen.add(res)
            ordered.append(res)
    return ordered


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
        max_programs: int = 32,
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
    max_programs: int = 32,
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
    max_programs: int = 32,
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


def _find_active_cycles_and_ranks(
    active_nodes: Sequence[int],
    active_rec_by_node: dict[int, tuple[int, int, int, str]],
    n_s: int,
) -> tuple[list[list[int]], dict[int, int]]:
    """Run O(V) Kahn topological sort on the active recipe graph.

    If acyclic, returns `([], ranks_sol)` with exact longest-path ranks (`>= 1`).
    If cyclic, returns `(cycle_recipe_lists, {})` containing distinct chordless
    shortest directed cycles (each represented by its active recipe IDs).
    """
    active_set = set(active_nodes)
    indeg: dict[int, int] = {v: 0 for v in active_nodes}
    children: dict[int, list[int]] = defaultdict(list)

    for v in active_nodes:
        _r_idx, a, b, _op = active_rec_by_node[v]
        if a >= n_s and a in active_set:
            children[a].append(v)
            indeg[v] += 1
        if b >= n_s and b != a and b in active_set:
            children[b].append(v)
            indeg[v] += 1

    ranks: dict[int, int] = {}
    q: deque[int] = deque()
    for v in active_nodes:
        if indeg[v] == 0:
            ranks[v] = 1
            q.append(v)

    topo_count = 0
    while q:
        u = q.popleft()
        topo_count += 1
        ru = ranks[u]
        for nxt in children.get(u, ()):
            nr = ru + 1
            if nr > ranks.get(nxt, 0):
                ranks[nxt] = nr
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)

    if topo_count == len(active_nodes):
        return [], ranks

    # Cyclic active subgraph: every node in rem_set has at least one parent in rem_set.
    rem_nodes = [v for v in active_nodes if indeg[v] > 0]
    rem_set = set(rem_nodes)
    dep_adj: dict[int, list[int]] = {}
    for v in rem_nodes:
        _r_idx, a, b, _op = active_rec_by_node[v]
        deps: list[int] = []
        if a >= n_s and a in rem_set:
            deps.append(a)
        if b >= n_s and b != a and b in rem_set:
            deps.append(b)
        dep_adj[v] = deps

    found_cycles: list[list[int]] = []
    seen_sigs: set[frozenset[int]] = set()
    covered_nodes: set[int] = set()

    for start in rem_nodes:
        if start in covered_nodes:
            continue
        if len(found_cycles) >= 16:
            break

        # BFS in depends-on graph (out-degree <= 2) for shortest directed cycle through `start`
        parent_map: dict[int, int] = {}
        bq: deque[int] = deque()
        hit_end: int | None = None
        for nxt in dep_adj.get(start, ()):
            if nxt == start:
                hit_end = start
                break
            if nxt not in parent_map:
                parent_map[nxt] = start
                bq.append(nxt)

        while bq and hit_end is None:
            u = bq.popleft()
            for nxt in dep_adj.get(u, ()):
                if nxt == start:
                    hit_end = u
                    break
                if nxt not in parent_map:
                    parent_map[nxt] = u
                    bq.append(nxt)

        if hit_end is None:
            continue

        # Reconstruct directed cycle [start, ..., hit_end] with edges cyc[i] -> cyc[(i+1)%k]
        if hit_end == start:
            cyc = [start]
        else:
            rev = [hit_end]
            cur = hit_end
            while cur != start:
                cur = parent_map[cur]
                rev.append(cur)
            rev.reverse()
            cyc = rev

        # Tighten to strictly chordless elementary cycle
        while len(cyc) > 2:
            pos_map = {node: idx for idx, node in enumerate(cyc)}
            k = len(cyc)
            shortened = False
            for i, u in enumerate(cyc):
                nxt_i = (i + 1) % k
                for nbr in dep_adj.get(u, ()):
                    j = pos_map.get(nbr)
                    if j is not None and j != nxt_i:
                        if j == i:
                            cyc = [u]
                        elif j < i:
                            cyc = cyc[j : i + 1]
                        else:
                            cyc = cyc[j:] + cyc[: i + 1]
                        shortened = True
                        break
                if shortened:
                    break
            if not shortened:
                break

        cyc_recs = [active_rec_by_node[u][0] for u in cyc]
        sig = frozenset(cyc_recs)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            found_cycles.append(cyc_recs)
            covered_nodes.update(cyc)

    return found_cycles, {}


def _compute_incumbent_ranks_and_weights(
    valid_recipes: Sequence[tuple[int, int, int, str, int]],
    n_s: int,
    inc_node_set: set[int],
    inc_rec_set: set[int],
    inc_ranks_raw: Sequence[int] | dict[int, int] | None,
) -> tuple[dict[int, int], dict[int, int]]:
    """Compute incumbent rank map and per-recipe disruption weights `w_r in {0, 1, 2, 3}`.

    - `w_r = 0`: exact incumbent recipe (`r_idx in inc_rec_set`),
    - `w_r = 1`: non-incumbent recipe forward-compatible with incumbent ranks,
    - `w_r = 2`: cross-recipe introducing a brand-new dependency between two existing
                 incumbent nodes with `inc_rank[p] < inc_rank[out]`,
    - `w_r = 3`: rank-inverting recipe (`a` or `b` in `inc_node_set`, `out` in `inc_node_set`,
                 and `inc_rank[p] >= inc_rank[out]`).
    """
    inc_ranks_map: dict[int, int] = {}
    if isinstance(inc_ranks_raw, dict):
        for k, v in inc_ranks_raw.items():
            if int(v) >= 1:
                inc_ranks_map[int(k)] = int(v)
    elif inc_ranks_raw is not None:
        for idx, rv in enumerate(inc_ranks_raw):
            if int(rv) >= 1:
                inc_ranks_map[idx] = int(rv)

    inc_parents_of: dict[int, set[int]] = defaultdict(set)
    inc_rec_by_out: dict[int, tuple[int, int, int, str]] = {}
    for r_idx, a, b, op, out in valid_recipes:
        if r_idx in inc_rec_set:
            inc_parents_of[out].add(a)
            inc_parents_of[out].add(b)
            inc_rec_by_out[out] = (r_idx, a, b, op)

    # Derive exact Kahn ranks if incumbent_ranks were omitted (e.g. synthetic tests)
    if inc_node_set and len(inc_ranks_map) < len(inc_node_set):
        present_inc = [v for v in inc_node_set if v in inc_rec_by_out]
        if len(present_inc) == len(inc_node_set):
            cycs, kahn_rks = _find_active_cycles_and_ranks(present_inc, inc_rec_by_out, n_s)
            if not cycs:
                inc_ranks_map = kahn_rks

    weights: dict[int, int] = {}
    for r_idx, a, b, _op, out in valid_recipes:
        if r_idx in inc_rec_set:
            weights[r_idx] = 0
        elif out in inc_node_set:
            rk_out = inc_ranks_map.get(out, 0)
            inv_a = a in inc_node_set and inc_ranks_map.get(a, 0) >= rk_out > 0
            inv_b = b in inc_node_set and inc_ranks_map.get(b, 0) >= rk_out > 0
            if inv_a or inv_b:
                weights[r_idx] = 3
            else:
                inc_ps = inc_parents_of.get(out, ())
                new_dep_a = a in inc_node_set and a not in inc_ps
                new_dep_b = b in inc_node_set and b not in inc_ps
                weights[r_idx] = 2 if (new_dep_a or new_dep_b) else 1
        else:
            weights[r_idx] = 1
    return inc_ranks_map, weights


class _LazyCycleStopCallback(cp_model.CpSolverSolutionCallback):
    """Immediately halts a lazy CP-SAT round the instant a cyclic incumbent is found.

    Because CP-SAT tightens its internal upper bound to `obj(x_cyc) - 1`, any time spent
    after finding a cyclic incumbent `x_cyc` cannot improve over `x_cyc` with a higher-cost
    acyclic DAG. Stopping immediately extracts all chordless cycle cuts in milliseconds
    while letting acyclic solutions run uninterrupted to prove optimality.
    """

    def __init__(
        self,
        non_start_nodes: Sequence[int],
        stage_recipes: Sequence[tuple[int, int, int, str, int]],
        use_vars: dict[int, cp_model.IntVar],
        rec_vars: dict[int, cp_model.IntVar],
        n_s: int,
    ) -> None:
        super().__init__()
        self._non_start_nodes = non_start_nodes
        self._stage_recipes = stage_recipes
        self._use = use_vars
        self._rec = rec_vars
        self._n_s = n_s
        self.found_cycles: list[list[int]] = []
        self.last_acyclic: tuple[list[int], dict[int, tuple[int, int, int, str]], list[int], dict[int, int]] | None = None
        self.stopped_on_cycle: bool = False

    def on_solution_callback(self) -> None:
        active_nodes = [v for v in self._non_start_nodes if self.BooleanValue(self._use[v])]
        active_rec_by_node: dict[int, tuple[int, int, int, str]] = {}
        active_rec_ids: list[int] = []
        for r_idx, a, b, op, out in self._stage_recipes:
            if self.BooleanValue(self._rec[r_idx]):
                active_rec_by_node[out] = (r_idx, a, b, op)
                active_rec_ids.append(r_idx)

        cycles_recs, ranks_sol = _find_active_cycles_and_ranks(
            active_nodes, active_rec_by_node, self._n_s
        )
        if cycles_recs:
            self.found_cycles = cycles_recs
            self.stopped_on_cycle = True
            self.StopSearch()
        else:
            self.last_acyclic = (active_nodes, active_rec_by_node, active_rec_ids, ranks_sol)


def _solve_cpsat_stage(
    puzzle: Puzzle,
    nodes_vals: Sequence[int],
    n_s: int,
    non_start_nodes: Sequence[int],
    target_non_start: Sequence[int],
    target_set: set[int],
    stage_recipes: Sequence[tuple[int, int, int, str, int]],
    *,
    inc_node_set: set[int],
    inc_rec_set: set[int],
    inc_ranks_map: dict[int, int],
    recipe_weights: dict[int, int],
    best_prog: Program | None,
    best_len: int | None,
    anchor_values: list[int],
    deadline: float,
    strict_only: bool,
    max_retries: int,
    cp_workers: int,
    seed: int,
    trials: int,
    allow_remat: bool,
    acyclicity_mode: str,
    reg_tiebreak: bool,
    eff_scheduler: DagSchedulerClient,
    initial_upper_obj: int | None,
    allow_inc_hint: bool,
) -> dict[str, Any]:
    """Run one CP-SAT stage (Pure-Boolean Lazy + 2-Cycle Pair Cuts, or Big-M) with retries."""
    model = cp_model.CpModel()
    use: dict[int, cp_model.IntVar] = {}
    for v in non_start_nodes:
        use[v] = model.NewBoolVar(f"u_{v}")

    for t in target_non_start:
        if t in use:
            model.Add(use[t] == 1)

    recipes_by_out: dict[int, list[int]] = defaultdict(list)
    consumers_of: dict[int, list[int]] = defaultdict(list)
    pair_recs: dict[tuple[int, int], list[int]] = defaultdict(list)
    rec: dict[int, cp_model.IntVar] = {}

    for r_idx, a, b, _op, out in stage_recipes:
        rv = model.NewBoolVar(f"r_{r_idx}")
        rec[r_idx] = rv
        recipes_by_out[out].append(r_idx)
        if a >= n_s:
            consumers_of[a].append(r_idx)
            pair_recs[(a, out)].append(r_idx)
        if b >= n_s and b != a:
            consumers_of[b].append(r_idx)
            pair_recs[(b, out)].append(r_idx)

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
    for r_idx, a, b, _op, _out in stage_recipes:
        rv = rec[r_idx]
        if a >= n_s:
            model.AddImplication(rv, use[a])
        if b >= n_s and b != a:
            model.AddImplication(rv, use[b])

    total_used = sum(use[v] for v in non_start_nodes)
    if initial_upper_obj is not None:
        model.Add(total_used <= initial_upper_obj)

    max_rank = (
        max(1, initial_upper_obj)
        if initial_upper_obj is not None
        else max(1, best_len or 0, len(non_start_nodes))
    )

    rank: dict[int, cp_model.IntVar] = {}
    switched_to_bigm = False

    def _attach_bigm_ranks(add_rank_hints: bool) -> None:
        nonlocal switched_to_bigm
        if rank:
            return
        for v in non_start_nodes:
            rank[v] = model.NewIntVar(1, max_rank, f"rk_{v}")
        for r_idx, a, b, _op, out in stage_recipes:
            rv = rec[r_idx]
            if a >= n_s:
                model.Add(rank[out] >= rank[a] + 1).OnlyEnforceIf(rv)
            if b >= n_s and b != a:
                model.Add(rank[out] >= rank[b] + 1).OnlyEnforceIf(rv)
        if add_rank_hints and inc_node_set:
            for v in non_start_nodes:
                rk_h = inc_ranks_map.get(v, 1)
                model.AddHint(rank[v], min(max_rank, max(1, int(rk_h))))
        switched_to_bigm = True

    if acyclicity_mode == "lazy":
        # Pre-eliminate ALL 2-cycles compactly per unordered mutual node pair (u, v)
        for (u, v), fwd_list in pair_recs.items():
            if u < v:
                rev_list = pair_recs.get((v, u))
                if rev_list:
                    model.Add(
                        sum(rec[r] for r in fwd_list) + sum(rec[r] for r in rev_list) <= 1
                    )
    else:
        _attach_bigm_ranks(add_rank_hints=False)

    # Upgrade 1B: Exact Lexicographic Register-Friendly Objective
    use_tiebreak = bool(reg_tiebreak and inc_rec_set)
    if use_tiebreak:
        w_big = max(10000, 4 * (max(1, best_len or 0, len(non_start_nodes)) + 16))
        tie_terms = [
            recipe_weights[r_idx] * rec[r_idx]
            for r_idx, _a, _b, _op, _out in stage_recipes
            if recipe_weights.get(r_idx, 0) > 0
        ]
        if tie_terms:
            model.Minimize(w_big * total_used + sum(tie_terms))
        else:
            model.Minimize(total_used)
    else:
        model.Minimize(total_used)

    # Incumbent warm-start hint (only when every incumbent recipe exists in this stage & fits bound)
    hint_active = (
        allow_inc_hint
        and bool(inc_node_set)
        and bool(inc_rec_set)
        and all(r in rec for r in inc_rec_set)
        and (initial_upper_obj is None or len(inc_node_set) <= initial_upper_obj)
    )
    if hint_active:
        for v in non_start_nodes:
            model.AddHint(use[v], 1 if v in inc_node_set else 0)
            if rank:
                rk_h = inc_ranks_map.get(v, 1)
                model.AddHint(rank[v], min(max_rank, max(1, int(rk_h))))
        for r_idx, _a, _b, _op, _out in stage_recipes:
            model.AddHint(rec[r_idx], 1 if r_idx in inc_rec_set else 0)

    cur_best_prog: Program | None = list(best_prog) if best_prog is not None else None
    cur_best_len: int | None = best_len
    cur_best_dag_len: int | None = None
    cur_used_spill = False
    cur_used_remat = False
    cur_remat_clones = 0
    cur_used_anchor = False
    cur_anchor_values = list(anchor_values)
    best_active_nodes: list[int] = []
    best_active_rec_ids: list[int] = []
    best_ranks_sol: dict[int, int] = {}

    final_status = "UNKNOWN"
    retries_used = 0
    lazy_rounds = 0
    lazy_cuts = 0
    used_bigm_fallback = False
    added_cycle_cuts: set[frozenset[int]] = set()
    attempt = 0
    stage_t0 = time.perf_counter()
    stage_total_budget = max(0.05, deadline - stage_t0)

    while attempt <= max_retries:
        rem_time = deadline - time.perf_counter()
        if rem_time <= 0.05:
            if final_status == "UNKNOWN":
                final_status = "TIMEOUT"
            break

        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = max(1, int(cp_workers))
        solver.parameters.max_time_in_seconds = rem_time
        solver.parameters.random_seed = int(seed + attempt * 997 + lazy_rounds * 31)

        if acyclicity_mode == "lazy" and not switched_to_bigm:
            cb = _LazyCycleStopCallback(non_start_nodes, stage_recipes, use, rec, n_s)
            status = solver.Solve(model, cb)
            status_name = solver.StatusName(status)
            final_status = status_name

            if cb.stopped_on_cycle and cb.found_cycles:
                lazy_rounds += 1
                added_any = False
                for cyc_r in cb.found_cycles:
                    sig = frozenset(cyc_r)
                    if sig not in added_cycle_cuts:
                        added_cycle_cuts.add(sig)
                        model.Add(sum(rec[r] for r in cyc_r) <= len(cyc_r) - 1)
                        lazy_cuts += 1
                        added_any = True
                # Hybrid Exactness Guard: seamlessly switch to exact Big-M if many lazy rounds/cuts
                # or if lazy cycling consumes >= 35% of the stage budget with >= 0.4s remaining
                now = time.perf_counter()
                rem_after = deadline - now
                lazy_elapsed = now - stage_t0
                if (
                    lazy_rounds >= 16
                    or lazy_cuts >= 80
                    or not added_any
                    or (lazy_rounds >= 4 and lazy_elapsed >= 0.35 * stage_total_budget)
                ) and rem_after >= 0.4:
                    _attach_bigm_ranks(add_rank_hints=hint_active)
                    used_bigm_fallback = True
                continue

            if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                break

            if cb.last_acyclic is not None:
                active_nodes, active_rec_by_node, active_rec_ids, ranks_sol = cb.last_acyclic
                active_set = set(active_nodes)
                dag_len = len(active_nodes)
            else:
                active_nodes = [v for v in non_start_nodes if solver.BooleanValue(use[v])]
                active_set = set(active_nodes)
                dag_len = len(active_nodes)
                active_rec_by_node = {}
                active_rec_ids = []
                for r_idx, a, b, op, out in stage_recipes:
                    if solver.BooleanValue(rec[r_idx]):
                        active_rec_by_node[out] = (r_idx, a, b, op)
                        active_rec_ids.append(r_idx)
                cycles_recs, ranks_sol = _find_active_cycles_and_ranks(
                    active_nodes, active_rec_by_node, n_s
                )
                if cycles_recs:
                    lazy_rounds += 1
                    for cyc_r in cycles_recs:
                        sig = frozenset(cyc_r)
                        if sig not in added_cycle_cuts:
                            added_cycle_cuts.add(sig)
                            model.Add(sum(rec[r] for r in cyc_r) <= len(cyc_r) - 1)
                            lazy_cuts += 1
                    rem_after = deadline - time.perf_counter()
                    if (lazy_rounds >= 16 or lazy_cuts >= 80) and rem_after >= 0.4:
                        _attach_bigm_ranks(add_rank_hints=hint_active)
                        used_bigm_fallback = True
                    continue
        else:
            status = solver.Solve(model)
            status_name = solver.StatusName(status)
            final_status = status_name

            if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                break

            active_nodes = [v for v in non_start_nodes if solver.BooleanValue(use[v])]
            active_set = set(active_nodes)
            dag_len = len(active_nodes)

            active_rec_by_node = {}
            active_rec_ids = []
            for r_idx, a, b, op, out in stage_recipes:
                if solver.BooleanValue(rec[r_idx]):
                    active_rec_by_node[out] = (r_idx, a, b, op)
                    active_rec_ids.append(r_idx)
            ranks_sol = {v: int(solver.Value(rank[v])) for v in active_nodes}

        # Acyclic DAG found! If warm-start feasible search did not beat current best_len, stop.
        if strict_only and cur_best_len is not None and dag_len >= cur_best_len:
            break

        active_recipe_for_node = {
            out: (a, b, op) for out, (_r_idx, a, b, op) in active_rec_by_node.items()
        }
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
            if cur_best_len is not None:
                max_remat = max(0, min(4, cur_best_len - dag_len - 1))
            else:
                max_remat = 4
        sched_res = eff_scheduler.schedule(
            puzzle,
            dag_nodes,
            trials=trials,
            seed=seed + attempt * 131,
            max_remat_clones=max_remat,
            anchor_values=cur_anchor_values if cur_anchor_values else None,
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

        if compiled_valid and (cur_best_len is None or compiled_len < cur_best_len):
            cur_best_prog = compiled_prog
            cur_best_len = compiled_len
            cur_best_dag_len = dag_len
            cur_used_spill = bool(sched_res.get("used_spill", False))
            cur_used_remat = remat_clones > 0
            cur_remat_clones = remat_clones
            cur_used_anchor = bool(sched_res.get("used_anchor", False))
            cur_anchor_values = _extract_anchor_values(puzzle, compiled_prog)
            best_active_nodes = list(active_nodes)
            best_active_rec_ids = list(active_rec_ids)
            best_ranks_sol = dict(ranks_sol)

            # Zero-spill, zero-remat solution matches CP-SAT objective -> done!
            if compiled_len <= dag_len:
                break

            # Rematerialized or spilled but still improved over incumbent: forbid & seek shorter DAG
            if attempt < max_retries:
                retries_used += 1
                attempt += 1
                if inc_node_set and active_set == inc_node_set:
                    model.AddBoolOr(
                        [use[v].Not() for v in active_nodes]
                        + [use[v] for v in non_start_nodes if v not in active_set]
                    )
                    model.ClearHints()
                    hint_active = False
                else:
                    changed_recs = [r for r in active_rec_ids if r not in inc_rec_set]
                    if changed_recs and len(changed_recs) <= 32:
                        model.Add(sum(rec[r] for r in changed_recs) <= len(changed_recs) - 1)
                    else:
                        model.AddBoolOr(
                            [use[v].Not() for v in active_nodes]
                            + [use[v] for v in non_start_nodes if v not in active_set]
                        )
                model.Add(total_used <= cur_best_len - 1)
                continue
            break

        # Candidate failed to compile to < cur_best_len -> add targeted retry cut
        if attempt < max_retries:
            retries_used += 1
            attempt += 1
            if inc_node_set and active_set == inc_node_set:
                # Remat-collapsed incumbent trap: forbid exact incumbent node-set!
                model.AddBoolOr(
                    [use[v].Not() for v in active_nodes]
                    + [use[v] for v in non_start_nodes if v not in active_set]
                )
                model.ClearHints()
                hint_active = False
                if strict_only and cur_best_len is not None:
                    model.Add(total_used <= cur_best_len - 1)
            else:
                changed_recs = [r for r in active_rec_ids if r not in inc_rec_set]
                if changed_recs and len(changed_recs) <= 32:
                    model.Add(sum(rec[r] for r in changed_recs) <= len(changed_recs) - 1)
                else:
                    model.AddBoolOr(
                        [use[v].Not() for v in active_nodes]
                        + [use[v] for v in non_start_nodes if v not in active_set]
                    )
        else:
            break

    return {
        "status": final_status,
        "best_prog": cur_best_prog,
        "best_len": cur_best_len,
        "best_dag_len": cur_best_dag_len,
        "used_spill": cur_used_spill,
        "used_remat": cur_used_remat,
        "remat_clones": cur_remat_clones,
        "used_anchor": cur_used_anchor,
        "anchor_values": cur_anchor_values,
        "retries": retries_used,
        "lazy_rounds": lazy_rounds,
        "lazy_cuts": lazy_cuts,
        "used_bigm_fallback": used_bigm_fallback,
        "best_active_nodes": best_active_nodes,
        "best_active_rec_ids": best_active_rec_ids,
        "best_ranks_sol": best_ranks_sol,
    }


def solve_recipe_graph_cpsat(
    puzzle: Puzzle,
    graph: dict[str, Any],
    *,
    time_limit: float = 5.0,
    strict_only: bool = True,
    max_retries: int = 4,
    cp_workers: int = 4,
    seed: int = 42,
    trials: int = 128,
    allow_remat: bool = True,
    acyclicity_mode: str = "lazy",
    reg_tiebreak: bool = True,
    scheduler: DagSchedulerClient | None = None,
    binary_path: str | Path | None = None,
) -> dict[str, Any]:
    """Solve exact Minimum Acyclic Value-DAG over `graph` with Super CP-SAT v4 + 48-reg compile."""
    if acyclicity_mode not in ("lazy", "bigm"):
        raise ValueError(f"Invalid acyclicity_mode={acyclicity_mode!r}; expected 'lazy' or 'bigm'")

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
        "used_anchor": False,
        "acyclicity_mode": acyclicity_mode,
        "lazy_rounds": 0,
        "lazy_cuts": 0,
        "used_bigm_fallback": False,
        "stage1_win": False,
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

    valid_recipes: list[tuple[int, int, int, str, int]] = []  # (orig_idx, a, b, op, out)
    for r_idx, r_item in enumerate(raw_recipes):
        a, b, op, out = int(r_item[0]), int(r_item[1]), str(r_item[2]), int(r_item[3])
        if out < n_s or out >= n_nodes or a < 0 or a >= n_nodes or b < 0 or b >= n_nodes:
            continue
        if a == out or b == out:
            continue
        valid_recipes.append((r_idx, a, b, op, out))

    inc_node_ids = graph.get("incumbent_node_ids")
    inc_recipe_ids = graph.get("incumbent_recipe_ids")
    inc_ranks_raw = graph.get("incumbent_ranks")
    has_inc_hint = inc_node_ids is not None and inc_recipe_ids is not None
    inc_node_set = {int(v) for v in inc_node_ids} if has_inc_hint else set()
    inc_rec_set = {int(r) for r in inc_recipe_ids} if has_inc_hint else set()
    inc_ranks_map, base_weights = _compute_incumbent_ranks_and_weights(
        valid_recipes,
        n_s,
        inc_node_set,
        inc_rec_set,
        inc_ranks_raw,
    )

    anchor_values = _extract_anchor_values(puzzle, inc_prog)

    best_prog: Program | None = list(inc_prog) if inc_prog is not None else None
    best_len: int | None = inc_len
    best_dag_len: int | None = None
    best_used_spill = False
    best_used_remat = False
    best_remat_clones = 0
    best_used_anchor = False
    final_status = "UNKNOWN"
    retries_used = 0
    lazy_rounds_total = 0
    lazy_cuts_total = 0
    used_bigm_fallback = False
    stage1_win = False

    def _compute_upper_obj(cur_len: int | None, cur_inc_nodes: set[int], use_hint: bool) -> int | None:
        if not strict_only or cur_len is None:
            return None
        if use_hint and cur_inc_nodes:
            # If incumbent already has remat duplicates (len(inc_nodes) < cur_len),
            # tighten directly to cur_len - 1 while keeping the warm-start hint feasible!
            if len(cur_inc_nodes) <= cur_len - 1:
                return max(1, cur_len - 1)
            return cur_len
        return max(1, cur_len - 1)

    own_scheduler = scheduler is None
    eff_scheduler = (
        DagSchedulerClient(binary_path=binary_path, trials=trials, seed=seed)
        if own_scheduler
        else scheduler
    )
    assert eff_scheduler is not None

    try:
        s2_inc_node_set = inc_node_set
        s2_inc_rec_set = inc_rec_set
        s2_inc_ranks_map = inc_ranks_map
        s2_weights = base_weights
        s2_allow_hint = has_inc_hint

        # Upgrade 1C: 2-Stage Fast Core Solve for large super-graphs (> 3000 recipes, >= 2.5s budget)
        if len(valid_recipes) > 3000 and float(time_limit) >= 2.5 and has_inc_hint:
            orig_bridge_cutoff = int(stats_in.get("num_orig_recipes", 0)) + int(
                stats_in.get("num_bridge_recipes", 0)
            )
            stage1_recipes = [
                item
                for item in valid_recipes
                if item[0] < orig_bridge_cutoff or base_weights.get(item[0], 1) <= 2
            ]
            if len(stage1_recipes) < len(valid_recipes):
                stage1_budget = min(3.0, 0.30 * float(time_limit))
                stage1_deadline = min(deadline, time.perf_counter() + stage1_budget)
                s1_upper = _compute_upper_obj(best_len, inc_node_set, has_inc_hint)
                s1 = _solve_cpsat_stage(
                    puzzle,
                    nodes_vals,
                    n_s,
                    non_start_nodes,
                    target_non_start,
                    target_set,
                    stage1_recipes,
                    inc_node_set=inc_node_set,
                    inc_rec_set=inc_rec_set,
                    inc_ranks_map=inc_ranks_map,
                    recipe_weights=base_weights,
                    best_prog=best_prog,
                    best_len=best_len,
                    anchor_values=anchor_values,
                    deadline=stage1_deadline,
                    strict_only=strict_only,
                    max_retries=max_retries,
                    cp_workers=cp_workers,
                    seed=seed,
                    trials=trials,
                    allow_remat=allow_remat,
                    acyclicity_mode=acyclicity_mode,
                    reg_tiebreak=reg_tiebreak,
                    eff_scheduler=eff_scheduler,
                    initial_upper_obj=s1_upper,
                    allow_inc_hint=has_inc_hint,
                )
                final_status = s1["status"]
                retries_used += s1["retries"]
                lazy_rounds_total += s1["lazy_rounds"]
                lazy_cuts_total += s1["lazy_cuts"]
                used_bigm_fallback = used_bigm_fallback or bool(s1["used_bigm_fallback"])

                if (
                    s1["best_prog"] is not None
                    and s1["best_len"] is not None
                    and (best_len is None or s1["best_len"] < best_len)
                ):
                    stage1_win = True
                    best_prog = s1["best_prog"]
                    best_len = s1["best_len"]
                    best_dag_len = s1["best_dag_len"]
                    best_used_spill = bool(s1["used_spill"])
                    best_used_remat = bool(s1["used_remat"])
                    best_remat_clones = int(s1["remat_clones"])
                    best_used_anchor = bool(s1["used_anchor"])
                    anchor_values = list(s1["anchor_values"])
                    if s1["best_active_nodes"] and s1["best_active_rec_ids"]:
                        s2_inc_node_set = set(s1["best_active_nodes"])
                        s2_inc_rec_set = set(s1["best_active_rec_ids"])
                        s2_inc_ranks_map, s2_weights = _compute_incumbent_ranks_and_weights(
                            valid_recipes,
                            n_s,
                            s2_inc_node_set,
                            s2_inc_rec_set,
                            s1["best_ranks_sol"],
                        )
                        s2_allow_hint = True

        # Stage 2 (or sole stage on smaller graphs): Full super-graph solve
        rem_stage2 = deadline - time.perf_counter()
        if rem_stage2 > 0.05 and not (strict_only and best_len is not None and best_len <= 1):
            if stage1_win and strict_only and best_len is not None:
                # Tighten Stage 2 strictly to <= best_len - 1 (unless reg_tiebreak keeps hint at best_len)
                if len(s2_inc_node_set) <= best_len - 1:
                    s2_upper: int | None = max(1, best_len - 1)
                elif reg_tiebreak and s2_allow_hint:
                    s2_upper = best_len
                else:
                    s2_upper = max(1, best_len - 1)
                    s2_allow_hint = False
            else:
                s2_upper = _compute_upper_obj(best_len, s2_inc_node_set, s2_allow_hint)

            s2 = _solve_cpsat_stage(
                puzzle,
                nodes_vals,
                n_s,
                non_start_nodes,
                target_non_start,
                target_set,
                valid_recipes,
                inc_node_set=s2_inc_node_set,
                inc_rec_set=s2_inc_rec_set,
                inc_ranks_map=s2_inc_ranks_map,
                recipe_weights=s2_weights,
                best_prog=best_prog,
                best_len=best_len,
                anchor_values=anchor_values,
                deadline=deadline,
                strict_only=strict_only,
                max_retries=max_retries,
                cp_workers=cp_workers,
                seed=seed + (3571 if stage1_win else 0),
                trials=trials,
                allow_remat=allow_remat,
                acyclicity_mode=acyclicity_mode,
                reg_tiebreak=reg_tiebreak,
                eff_scheduler=eff_scheduler,
                initial_upper_obj=s2_upper,
                allow_inc_hint=s2_allow_hint,
            )
            final_status = s2["status"]
            retries_used += s2["retries"]
            lazy_rounds_total += s2["lazy_rounds"]
            lazy_cuts_total += s2["lazy_cuts"]
            used_bigm_fallback = used_bigm_fallback or bool(s2["used_bigm_fallback"])

            if (
                s2["best_prog"] is not None
                and s2["best_len"] is not None
                and (best_len is None or s2["best_len"] < best_len)
            ):
                best_prog = s2["best_prog"]
                best_len = s2["best_len"]
                best_dag_len = s2["best_dag_len"]
                best_used_spill = bool(s2["used_spill"])
                best_used_remat = bool(s2["used_remat"])
                best_remat_clones = int(s2["remat_clones"])
                best_used_anchor = bool(s2["used_anchor"])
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
            best_used_anchor = False
            stage1_win = False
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
            "used_anchor": best_used_anchor,
            "acyclicity_mode": acyclicity_mode,
            "lazy_rounds": lazy_rounds_total,
            "lazy_cuts": lazy_cuts_total,
            "used_bigm_fallback": used_bigm_fallback,
            "stage1_win": stage1_win,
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
    acyclicity_mode: str,
    reg_tiebreak: bool,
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
        acyclicity_mode=acyclicity_mode,
        reg_tiebreak=reg_tiebreak,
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
        acyclicity_mode=acyclicity_mode,
        reg_tiebreak=reg_tiebreak,
        scheduler=scheduler,
        binary_path=binary_path,
    )
    res["lazy_rounds"] = int(res.get("lazy_rounds", 0)) + int(res2.get("lazy_rounds", 0))
    res["lazy_cuts"] = int(res.get("lazy_cuts", 0)) + int(res2.get("lazy_cuts", 0))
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
            res["used_anchor"] = bool(res.get("used_anchor", False) or res2.get("used_anchor", False))
            res["stage1_win"] = bool(res.get("stage1_win", False) or res2.get("stage1_win", False))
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
        acyclicity_mode,
        reg_tiebreak,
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
        acyclicity_mode=acyclicity_mode,
        reg_tiebreak=reg_tiebreak,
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
    max_programs: int = 32,
    max_cross_per_node: int = 16,
    strict_only: bool = True,
    max_retries: int = 4,
    seed: int = 42,
    trials: int = 128,
    allow_remat: bool = True,
    enable_pass2: bool = True,
    acyclicity_mode: str = "lazy",
    reg_tiebreak: bool = True,
    binary_path: str | Path | None = None,
) -> tuple[list[Program], list[dict[str, Any]]]:
    """Run full augment -> Super CP-SAT v4 (with Pass-2 refinement on wins) -> schedule -> verify pipeline."""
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
                    acyclicity_mode=acyclicity_mode,
                    reg_tiebreak=reg_tiebreak,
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
                    acyclicity_mode,
                    reg_tiebreak,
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
        "*_cpp_deep_cong_v2/basins_archive.jsonl",
        "basins_deep_cong_v2_*.jsonl",
        "*_cpp_chokepoint/basins_archive.jsonl",
        "basins_chokepoint_*.jsonl",
        "*_cpp_core_rewire/basins_archive.jsonl",
        "basins_core_rewire_*.jsonl",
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
        default=32,
        help="Max diverse input programs selected per puzzle in augment mode (default: 32).",
    )
    parser.add_argument(
        "--max-cross-per-node",
        type=int,
        default=16,
        help="Max newly discovered cross-recipes kept per output node (default: 16).",
    )
    parser.add_argument(
        "--acyclicity-mode",
        choices=("lazy", "bigm"),
        default="lazy",
        help="Acyclicity encoding: pure-Boolean 2-cycle+lazy shortest-cycle cuts ('lazy', default) or Big-M rank ('bigm').",
    )
    parser.add_argument(
        "--reg-tiebreak",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable exact lexicographic register-friendly recipe tie-break objective (default: True; use --no-reg-tiebreak to disable).",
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
        default=4,
        help="Max targeted no-good-cut retries if a shorter DAG spills to >= best_len (default: 4).",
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
        acyclicity_mode=args.acyclicity_mode,
        reg_tiebreak=args.reg_tiebreak,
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
    stage1_wins = 0
    anchor_sched_wins = 0
    lazy_rounds_total = 0
    lazy_cuts_total = 0

    for puzzle, new_prog, diag in zip(selected, recombined_progs, diags):
        inc_len = incumbent_counts[puzzle.id]
        prim_len = primary_counts[puzzle.id]
        cand_str = serialize_program(new_prog)
        vr = verify_program(puzzle, cand_str)
        used_archive_basin = False
        lazy_rounds_total += int(diag.get("lazy_rounds", 0))
        lazy_cuts_total += int(diag.get("lazy_cuts", 0))
        if vr.valid and vr.instruction_count < inc_len:
            out_serialized[puzzle.id] = cand_str
            new_len = vr.instruction_count
            cpsat_improved.append((puzzle.id, inc_len, new_len))
            if diag.get("used_remat"):
                remat_compiled_wins += 1
            if diag.get("pass2_improved"):
                pass2_wins += 1
            if diag.get("stage1_win"):
                stage1_wins += 1
            if diag.get("used_anchor"):
                anchor_sched_wins += 1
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
            "used_anchor": bool(diag.get("used_anchor", False)),
            "acyclicity_mode": diag.get("acyclicity_mode", args.acyclicity_mode),
            "lazy_rounds": int(diag.get("lazy_rounds", 0)),
            "lazy_cuts": int(diag.get("lazy_cuts", 0)),
            "used_bigm_fallback": bool(diag.get("used_bigm_fallback", False)),
            "stage1_win": bool(diag.get("stage1_win", False)),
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
        "acyclicity_mode": args.acyclicity_mode,
        "lazy_rounds_total": lazy_rounds_total,
        "lazy_cuts_total": lazy_cuts_total,
        "stage1_wins": stage1_wins,
        "remat_compiled_wins": remat_compiled_wins,
        "anchor_sched_wins": anchor_sched_wins,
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
            "acyclicity_mode": args.acyclicity_mode,
            "reg_tiebreak": args.reg_tiebreak,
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
        f"archive_basin_wins={archive_basin_wins} | pass2_wins={pass2_wins} | "
        f"remat_compiled_wins={remat_compiled_wins} | anchor_sched_wins={anchor_sched_wins} | "
        f"stage1_wins={stage1_wins} | mode={args.acyclicity_mode} "
        f"(lazy_rounds={lazy_rounds_total}, lazy_cuts={lazy_cuts_total})"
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
