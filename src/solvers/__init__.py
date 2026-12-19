"""Solver registry and exports for Santa 2026."""

from __future__ import annotations

from src.solvers.base import BaseSolver
from src.solvers.baseline import BaselineSolver
from src.solvers.cpp_deep_fresh import CppDeepFreshSolver
from src.solvers.cpp_dense_mitm import CppDenseMitmSolver
from src.solvers.cpp_dict_beam import CppDictBeamSolver
from src.solvers.cpp_factor_mitm import CppFactorMitmSolver
from src.solvers.cpp_growing_pool import CppGrowingPoolSolver
from src.solvers.cpp_hub_dag import CppHubDagSolver
from src.solvers.cpp_pool_r2 import CppPoolR2Solver
from src.solvers.cpp_rel_dag import CppRelDagSolver
from src.solvers.cpp_struct_dag import CppStructDagSolver
from src.solvers.cpp_vdag_beam import CppVdagBeamSolver
from src.solvers.cpp_vdag_fresh import CppVdagFreshSolver
from src.solvers.cpp_vhub_tree import CppVhubTreeSolver
from src.solvers.search_template import (
    BeamSearchSolverTemplate,
    CppSolverAdapter,
    DPChainSolverTemplate,
)

SOLVER_REGISTRY: dict[str, type[BaseSolver]] = {
    "baseline": BaselineSolver,
    "beam_template": BeamSearchSolverTemplate,
    "cpp_deep_fresh": CppDeepFreshSolver,
    "cpp_dense_mitm": CppDenseMitmSolver,
    "cpp_dict_beam": CppDictBeamSolver,
    "cpp_factor_mitm": CppFactorMitmSolver,
    "cpp_growing_pool": CppGrowingPoolSolver,
    "cpp_hub_dag": CppHubDagSolver,
    "cpp_pool_r2": CppPoolR2Solver,
    "cpp_rel_dag": CppRelDagSolver,
    "cpp_struct_dag": CppStructDagSolver,
    "cpp_vdag_beam": CppVdagBeamSolver,
    "cpp_vdag_fresh": CppVdagFreshSolver,
    "cpp_vhub_tree": CppVhubTreeSolver,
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
    "CppDeepFreshSolver",
    "CppDenseMitmSolver",
    "CppDictBeamSolver",
    "CppFactorMitmSolver",
    "CppGrowingPoolSolver",
    "CppHubDagSolver",
    "CppPoolR2Solver",
    "CppRelDagSolver",
    "CppStructDagSolver",
    "CppVdagBeamSolver",
    "CppVdagFreshSolver",
    "CppVhubTreeSolver",
    "CppSolverAdapter",
    "DPChainSolverTemplate",
    "SOLVER_REGISTRY",
    "get_solver",
]
