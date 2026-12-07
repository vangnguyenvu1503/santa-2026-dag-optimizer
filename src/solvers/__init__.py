"""Solver registry and exports for Santa 2026."""

from __future__ import annotations

from src.solvers.base import BaseSolver
from src.solvers.baseline import BaselineSolver
from src.solvers.search_template import (
    BeamSearchSolverTemplate,
    CppSolverAdapter,
    DPChainSolverTemplate,
)

SOLVER_REGISTRY: dict[str, type[BaseSolver]] = {
    "baseline": BaselineSolver,
    "beam_template": BeamSearchSolverTemplate,
    "dp_template": DPChainSolverTemplate,
}


def get_solver(name: str, **kwargs) -> BaseSolver:
    """Instantiate a registered solver by name."""
    if name not in SOLVER_REGISTRY:
        available = ", ".join(sorted(SOLVER_REGISTRY))
        raise ValueError(f"Unknown solver {name!r}. Available: {available}")
    return SOLVER_REGISTRY[name](**kwargs)


__all__ = [
    "BaseSolver",
    "BaselineSolver",
    "BeamSearchSolverTemplate",
    "CppSolverAdapter",
    "DPChainSolverTemplate",
    "SOLVER_REGISTRY",
    "get_solver",
]
