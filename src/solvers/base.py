"""Abstract base class for Santa 2026 solvers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from src.verifier import Puzzle

Instruction = list[Any]
Program = list[Instruction]


class BaseSolver(ABC):
    """Base interface implemented by all puzzle solvers."""

    name: str = "base"

    @abstractmethod
    def solve(self, puzzle: Puzzle) -> Program:
        """Return a valid program (list of `['op', i, j, d]`) for `puzzle`."""

    def solve_batch(self, puzzles: Sequence[Puzzle]) -> list[Program]:
        """Solve a batch of puzzles in order. Override for batch/parallel backends."""
        return [self.solve(puzzle) for puzzle in puzzles]

    def solve_all(
        self,
        puzzles: Sequence[Puzzle],
    ) -> dict[str, Program]:
        """Solve a sequence of puzzles and return a mapping `puzzle.id -> program`."""
        programs = self.solve_batch(puzzles)
        return {puzzle.id: prog for puzzle, prog in zip(puzzles, programs)}
