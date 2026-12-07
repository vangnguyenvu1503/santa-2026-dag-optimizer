"""Templates for advanced solvers: Beam Search, DP / Meet-in-the-Middle, and C++ binaries."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.solvers.base import BaseSolver, Instruction, Program
from src.solvers.baseline import BaselineSolver
from src.verifier import Puzzle, verify_program


@dataclass(frozen=True)
class SearchState:
    """Immutable state representation for forward search / beam search solvers."""

    values: tuple[int, ...]
    covered_mask: int
    program: tuple[Instruction, ...]
    score: float = 0.0


class BeamSearchSolverTemplate(BaseSolver):
    """Skeleton for a beam search solver with safe fallback to BaselineSolver.

    Customize `score_state` and `expand_state` to guide search toward shared
    intermediates, multiplicative factors, and register-efficient chains.
    """

    name: str = "beam_template"

    def __init__(
        self,
        beam_width: int = 32,
        max_depth: int = 12,
        fallback_solver: BaseSolver | None = None,
    ) -> None:
        self.beam_width = beam_width
        self.max_depth = max_depth
        self.fallback = fallback_solver or BaselineSolver()

    def solve(self, puzzle: Puzzle) -> Program:
        target_index = {t: idx for idx, t in enumerate(puzzle.targets)}
        full_mask = (1 << len(puzzle.targets)) - 1

        init_mask = 0
        for val in puzzle.starting_values:
            if val in target_index:
                init_mask |= 1 << target_index[val]
        if init_mask == full_mask:
            return []

        beam: list[SearchState] = [
            SearchState(
                values=puzzle.starting_values,
                covered_mask=init_mask,
                program=(),
                score=0.0,
            )
        ]

        for _depth in range(self.max_depth):
            next_states: list[SearchState] = []
            seen_keys: set[tuple[frozenset[int], int]] = set()

            for state in beam:
                for child in self.expand_state(puzzle, state, target_index):
                    if child.covered_mask == full_mask:
                        return list(child.program)
                    dedup_key = (frozenset(child.values), child.covered_mask)
                    if dedup_key in seen_keys:
                        continue
                    seen_keys.add(dedup_key)
                    next_states.append(child)

            if not next_states:
                break
            next_states.sort(key=lambda s: s.score, reverse=True)
            beam = next_states[: self.beam_width]

        # Fall back to guaranteed-valid baseline if search budget is exhausted.
        return self.fallback.solve(puzzle)

    def score_state(
        self,
        puzzle: Puzzle,
        values: tuple[int, ...],
        covered_mask: int,
    ) -> float:
        """Heuristic score (higher is better). Override with domain-specific heuristics."""
        covered_count = covered_mask.bit_count()
        # Placeholder heuristic: reward covered targets and proximity to uncovered targets.
        closeness = 0.0
        for idx, target in enumerate(puzzle.targets):
            if covered_mask & (1 << idx):
                continue
            best_ratio = max(
                min(v / target, target / v) for v in values if v > 0
            )
            closeness += best_ratio
        return covered_count * 100.0 + closeness

    def expand_state(
        self,
        puzzle: Puzzle,
        state: SearchState,
        target_index: dict[int, int],
    ) -> list[SearchState]:
        """Generate valid next states by appending into the next free register.

        Override to include register overwriting when `len(state.values) == puzzle.registers`,
        operator pruning, or symmetry breaking.
        """
        n = len(state.values)
        if n >= puzzle.registers:
            return []

        dest = n
        children: list[SearchState] = []
        limit = puzzle.value_limit
        existing = set(state.values)

        for i in range(n):
            a = state.values[i]
            for j in range(n):
                b = state.values[j]
                candidates: list[tuple[str, int]] = []
                if i <= j:
                    s = a + b
                    if s <= limit:
                        candidates.append(("+", s))
                    p = a * b
                    if p <= limit:
                        candidates.append(("*", p))
                if a > b:
                    candidates.append(("-", a - b))
                if b > 0 and a % b == 0:
                    candidates.append(("/", a // b))

                for op, res in candidates:
                    if res < 1 or res > limit or res in existing:
                        continue
                    new_vals = state.values + (res,)
                    new_mask = state.covered_mask
                    if res in target_index:
                        new_mask |= 1 << target_index[res]
                    score = self.score_state(puzzle, new_vals, new_mask)
                    children.append(
                        SearchState(
                            values=new_vals,
                            covered_mask=new_mask,
                            program=state.program + ([op, i, j, dest],),
                            score=score,
                        )
                    )
        return children


class DPChainSolverTemplate(BaseSolver):
    """Template for dynamic programming / backward factorization & shared-DAG solvers.

    Intended workflow:
      1. Factorize / decompose targets into a shared arithmetic DAG (e.g., prime
         factorization, base-k decomposition, difference chains, or meet-in-the-middle).
      2. Optimize DAG topological order and register allocation (graph coloring /
         Sethi-Ullman / liveness spilling) within 48 registers.
      3. Emit `['op', i, j, d]` instructions and verify against `puzzle.value_limit`.
    """

    name: str = "dp_template"

    def __init__(self, fallback_solver: BaseSolver | None = None) -> None:
        self.fallback = fallback_solver or BaselineSolver()

    def solve(self, puzzle: Puzzle) -> Program:
        # TODO: Replace with DP / shared-DAG synthesis + register allocator.
        return self.fallback.solve(puzzle)


class CppSolverAdapter(BaseSolver):
    """Adapter for running an external compiled C++ solver binary per puzzle.

    Expected binary protocol:
      - stdin:  JSON object {"id", "starting_values", "targets", "value_limit", "registers"}
      - stdout: JSON array of instructions [["op", i, j, d], ...]
    """

    name: str = "cpp_adapter"

    def __init__(
        self,
        binary_path: str | Path,
        timeout_sec: float = 10.0,
        extra_args: tuple[str, ...] = (),
        fallback_solver: BaseSolver | None = None,
    ) -> None:
        self.binary_path = Path(binary_path)
        self.timeout_sec = timeout_sec
        self.extra_args = extra_args
        self.fallback = fallback_solver or BaselineSolver()

    def solve(self, puzzle: Puzzle) -> Program:
        if not self.binary_path.exists():
            raise FileNotFoundError(f"C++ solver binary not found: {self.binary_path}")

        payload: dict[str, Any] = {
            "id": puzzle.id,
            "starting_values": list(puzzle.starting_values),
            "targets": list(puzzle.targets),
            "value_limit": puzzle.value_limit,
            "registers": puzzle.registers,
        }
        proc = subprocess.run(
            [str(self.binary_path), *self.extra_args],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=self.timeout_sec,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            candidate = json.loads(proc.stdout)
            if verify_program(puzzle, candidate).valid:
                return candidate

        return self.fallback.solve(puzzle)
