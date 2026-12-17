"""OpenMP-parallel C++17 Factor-Guided MITM + Balanced Tree Split + 45-Pool + 3-Scratch solver wrapper."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.solvers.base import BaseSolver, Program
from src.solvers.baseline import BaselineSolver
from src.verifier import Puzzle, verify_program

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BINARY_NAME = (
    "factor_mitm_solver.exe" if sys.platform == "win32" else "factor_mitm_solver"
)
DEFAULT_BINARY_PATH = REPO_ROOT / "bin" / DEFAULT_BINARY_NAME
MSYS2_UCRT64_BIN = Path(r"C:\msys64\ucrt64\bin")


def _build_subprocess_env() -> dict[str, str]:
    """Ensure MSYS2 UCRT64 runtime DLLs (e.g. libgomp) are discoverable on Windows."""
    env = os.environ.copy()
    if sys.platform == "win32" and MSYS2_UCRT64_BIN.is_dir():
        cur_path = env.get("PATH", "")
        ucrt_str = str(MSYS2_UCRT64_BIN)
        if ucrt_str.lower() not in cur_path.lower():
            env["PATH"] = f"{ucrt_str};{cur_path}" if cur_path else ucrt_str
    return env


class CppFactorMitmSolver(BaseSolver):
    """Solver #5: OpenMP-parallel C++17 Pollard's Rho factor-guided MITM + balanced binary-tree split solver."""

    name: str = "cpp_factor_mitm"

    def __init__(
        self,
        binary_path: str | Path | None = None,
        timeout_sec: float = 600.0,
        extra_args: tuple[str, ...] = (),
        fallback_solver: BaseSolver | None = None,
    ) -> None:
        self.binary_path = Path(binary_path) if binary_path is not None else DEFAULT_BINARY_PATH
        self.timeout_sec = timeout_sec
        self.extra_args = extra_args
        self.fallback = fallback_solver or BaselineSolver()

    def solve(self, puzzle: Puzzle) -> Program:
        return self.solve_batch([puzzle])[0]

    def solve_batch(self, puzzles: Sequence[Puzzle]) -> list[Program]:
        if not puzzles:
            return []
        if not self.binary_path.exists():
            raise FileNotFoundError(
                f"C++ solver binary not found at {self.binary_path}. "
                "Compile src/cpp/factor_mitm_solver.cpp with g++ -std=c++17 -O3 -march=native -fopenmp."
            )

        lines: list[str] = []
        for puzzle in puzzles:
            payload: dict[str, Any] = {
                "id": puzzle.id,
                "starting_values": list(puzzle.starting_values),
                "targets": list(puzzle.targets),
                "value_limit": puzzle.value_limit,
                "registers": puzzle.registers,
            }
            lines.append(json.dumps(payload, separators=(",", ":")))
        stdin_text = "\n".join(lines) + "\n"

        proc = subprocess.run(
            [str(self.binary_path), *self.extra_args],
            input=stdin_text,
            text=True,
            encoding="utf-8",
            capture_output=True,
            env=_build_subprocess_env(),
            timeout=self.timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"C++ solver exited with code {proc.returncode}: {proc.stderr.strip()}"
            )

        out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if len(out_lines) != len(puzzles):
            raise RuntimeError(
                f"C++ solver returned {len(out_lines)} line(s) for {len(puzzles)} puzzle(s)."
            )

        programs: list[Program] = []
        for puzzle, raw_line in zip(puzzles, out_lines):
            rec = json.loads(raw_line)
            if rec.get("id") != puzzle.id:
                raise RuntimeError(
                    f"C++ solver output ID mismatch: expected {puzzle.id!r}, got {rec.get('id')!r}"
                )
            cand: Program = rec["program"]
            if verify_program(puzzle, cand).valid:
                programs.append(cand)
            else:
                programs.append(self.fallback.solve(puzzle))
        return programs
