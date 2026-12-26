"""CLI & Python API for the OpenMP C++17 Timeline LNS + Peephole + CSE Post-Optimizer."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
DEFAULT_BINARY_NAME = "lns_optimizer.exe" if sys.platform == "win32" else "lns_optimizer"
DEFAULT_BINARY_PATH = REPO_ROOT / "bin" / DEFAULT_BINARY_NAME
V2_BINARY_NAME = "lns_v2_optimizer.exe" if sys.platform == "win32" else "lns_v2_optimizer"
V2_BINARY_PATH = REPO_ROOT / "bin" / V2_BINARY_NAME
V3_BINARY_NAME = "lns_v3_r3mitm.exe" if sys.platform == "win32" else "lns_v3_r3mitm"
V3_BINARY_PATH = REPO_ROOT / "bin" / V3_BINARY_NAME
V4_BINARY_NAME = "lns_v4_deep.exe" if sys.platform == "win32" else "lns_v4_deep"
V4_BINARY_PATH = REPO_ROOT / "bin" / V4_BINARY_NAME
V5_BINARY_NAME = "lns_v5_ils.exe" if sys.platform == "win32" else "lns_v5_ils"
V5_BINARY_PATH = REPO_ROOT / "bin" / V5_BINARY_NAME
V6_BINARY_NAME = "lns_v6_super.exe" if sys.platform == "win32" else "lns_v6_super"
V6_BINARY_PATH = REPO_ROOT / "bin" / V6_BINARY_NAME
VDAG_SA_BINARY_NAME = "vdag_sa_optimizer.exe" if sys.platform == "win32" else "vdag_sa_optimizer"
VDAG_SA_BINARY_PATH = REPO_ROOT / "bin" / VDAG_SA_BINARY_NAME
VDAG_SA_V2_BINARY_NAME = "vdag_sa_v2.exe" if sys.platform == "win32" else "vdag_sa_v2"
VDAG_SA_V2_BINARY_PATH = REPO_ROOT / "bin" / VDAG_SA_V2_BINARY_NAME
VDAG_SA_V3_BINARY_NAME = "vdag_sa_v3.exe" if sys.platform == "win32" else "vdag_sa_v3"
VDAG_SA_V3_BINARY_PATH = REPO_ROOT / "bin" / VDAG_SA_V3_BINARY_NAME
VDAG_SA_V4_BINARY_NAME = "vdag_sa_v4.exe" if sys.platform == "win32" else "vdag_sa_v4"
VDAG_SA_V4_BINARY_PATH = REPO_ROOT / "bin" / VDAG_SA_V4_BINARY_NAME
VDAG_SA_V5_BINARY_NAME = "vdag_sa_v5.exe" if sys.platform == "win32" else "vdag_sa_v5"
VDAG_SA_V5_BINARY_PATH = REPO_ROOT / "bin" / VDAG_SA_V5_BINARY_NAME
MASSIVE_MITM_BINARY_NAME = "massive_mitm_opt.exe" if sys.platform == "win32" else "massive_mitm_opt"
MASSIVE_MITM_BINARY_PATH = REPO_ROOT / "bin" / MASSIVE_MITM_BINARY_NAME
MASSIVE_MITM_GB_BINARY_NAME = "massive_mitm_gb.exe" if sys.platform == "win32" else "massive_mitm_gb"
MASSIVE_MITM_GB_BINARY_PATH = REPO_ROOT / "bin" / MASSIVE_MITM_GB_BINARY_NAME
KSUM_MITM_BINARY_NAME = "ksum_mitm_opt.exe" if sys.platform == "win32" else "ksum_mitm_opt"
KSUM_MITM_BINARY_PATH = REPO_ROOT / "bin" / KSUM_MITM_BINARY_NAME
VHUB_TREE_BINARY_NAME = "vhub_tree_solver.exe" if sys.platform == "win32" else "vhub_tree_solver"
VHUB_TREE_BINARY_PATH = REPO_ROOT / "bin" / VHUB_TREE_BINARY_NAME
DEEP_CONG_BINARY_NAME = "deep_cong_opt.exe" if sys.platform == "win32" else "deep_cong_opt"
DEEP_CONG_BINARY_PATH = REPO_ROOT / "bin" / DEEP_CONG_BINARY_NAME
DEEP_CONG_V2_BINARY_NAME = "deep_cong_v2.exe" if sys.platform == "win32" else "deep_cong_v2"
DEEP_CONG_V2_BINARY_PATH = REPO_ROOT / "bin" / DEEP_CONG_V2_BINARY_NAME
BILIN_MITM_BINARY_NAME = "bilin_mitm_opt.exe" if sys.platform == "win32" else "bilin_mitm_opt"
BILIN_MITM_BINARY_PATH = REPO_ROOT / "bin" / BILIN_MITM_BINARY_NAME
CHOKEPOINT_BINARY_NAME = "chokepoint_opt.exe" if sys.platform == "win32" else "chokepoint_opt"
CHOKEPOINT_BINARY_PATH = REPO_ROOT / "bin" / CHOKEPOINT_BINARY_NAME
BACKBONE_BINARY_NAME = "backbone_opt.exe" if sys.platform == "win32" else "backbone_opt"
BACKBONE_BINARY_PATH = REPO_ROOT / "bin" / BACKBONE_BINARY_NAME
ARBOR_BINARY_NAME = "arbor_opt.exe" if sys.platform == "win32" else "arbor_opt"
ARBOR_BINARY_PATH = REPO_ROOT / "bin" / ARBOR_BINARY_NAME
R1CONG_BINARY_NAME = "r1cong_opt.exe" if sys.platform == "win32" else "r1cong_opt"
R1CONG_BINARY_PATH = REPO_ROOT / "bin" / R1CONG_BINARY_NAME
CORE_REWIRE_BINARY_NAME = "core_rewire_opt.exe" if sys.platform == "win32" else "core_rewire_opt"
CORE_REWIRE_BINARY_PATH = REPO_ROOT / "bin" / CORE_REWIRE_BINARY_NAME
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


def _parse_program_value(raw: str | Program) -> Program:
    if isinstance(raw, str):
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise ValueError(f"Expected JSON array for program, got {type(parsed).__name__}")
        return parsed
    return list(raw)


def optimize_programs(
    puzzles: Sequence[Puzzle],
    programs: Sequence[Program | str],
    *,
    engine: str = "v1",
    rounds: int | None = None,
    time_per_puzzle: float | None = None,
    beam_w: int | None = None,
    checkpoints: int | None = None,
    pair_limit: int | None = None,
    cluster_limit: int | None = None,
    r2_cap: int | None = None,
    r3_cap: int | None = None,
    r4_cap: int | None = None,
    max_ram_gb: float | None = None,
    threads: int | None = None,
    no_r4: bool = False,
    no_cluster_ruin: bool = False,
    no_core_1exit: bool = False,
    no_bal_r2r2: bool = False,
    no_peak_fold: bool = False,
    no_rot_ils: bool = False,
    r2_massive_cap: int | None = None,
    r3_massive_cap: int | None = None,
    s_cap: int | None = None,
    k_residues: int | None = None,
    ils_kicks: int | None = None,
    sa_iters: int | None = None,
    seed: int | None = None,
    export_basins: str | Path | None = None,
    extra_args: Sequence[str] = (),
    binary_path: str | Path | None = None,
    timeout_sec: float | None = None,
    stats_out: dict[str, Any] | None = None,
) -> list[Program]:
    """Post-optimize a batch of valid programs with strict monotonicity & verification.

    Every output program is verified with `src.verifier.verify_program` and only replaces
    the input program if it is valid AND strictly shorter (`new_len < old_len`).
    """
    if engine not in ("v1", "v2", "v3", "v4", "v5", "v6", "vdag_sa", "vdag_sa_v2", "vdag_sa_v3", "vdag_sa_v4", "vdag_sa_v5", "massive_mitm", "massive_mitm_gb", "ksum_mitm", "vhub_opt", "deep_cong", "deep_cong_v2", "bilin_mitm", "chokepoint", "backbone", "arbor", "r1cong", "core_rewire"):
        raise ValueError(
            f"Unsupported engine {engine!r}; expected 'v1', 'v2', 'v3', 'v4', 'v5', 'v6', 'vdag_sa', 'vdag_sa_v2', 'vdag_sa_v3', 'vdag_sa_v4', 'vdag_sa_v5', 'massive_mitm', 'massive_mitm_gb', 'ksum_mitm', 'vhub_opt', 'deep_cong', 'deep_cong_v2', 'bilin_mitm', 'chokepoint', 'backbone', 'arbor', 'r1cong', or 'core_rewire'."
        )
    if len(puzzles) != len(programs):
        raise ValueError(
            f"Length mismatch: {len(puzzles)} puzzle(s) vs {len(programs)} program(s)."
        )
    if not puzzles:
        return []

    is_v2 = engine == "v2"
    is_v3 = engine == "v3"
    is_v4 = engine == "v4"
    is_v5 = engine == "v5"
    is_v6 = engine == "v6"
    is_vdag_sa = engine == "vdag_sa"
    is_vdag_sa_v2 = engine == "vdag_sa_v2"
    is_vdag_sa_v3 = engine == "vdag_sa_v3"
    is_vdag_sa_v4 = engine == "vdag_sa_v4"
    is_vdag_sa_v5 = engine == "vdag_sa_v5"
    is_massive_mitm = engine == "massive_mitm"
    is_massive_mitm_gb = engine == "massive_mitm_gb"
    is_ksum_mitm = engine == "ksum_mitm"
    is_vhub_opt = engine == "vhub_opt"
    is_deep_cong = engine == "deep_cong"
    is_deep_cong_v2 = engine == "deep_cong_v2"
    is_bilin_mitm = engine == "bilin_mitm"
    is_chokepoint = engine == "chokepoint"
    is_backbone = engine == "backbone"
    is_arbor = engine == "arbor"
    is_r1cong = engine == "r1cong"
    is_core_rewire = engine == "core_rewire"
    eff_rounds = (
        rounds
        if rounds is not None
        else (
            1
            if (is_vhub_opt or is_deep_cong or is_deep_cong_v2 or is_bilin_mitm or is_chokepoint or is_backbone or is_arbor or is_r1cong or is_core_rewire)
            else (
            3
            if is_ksum_mitm
            else (
                4
                if (is_massive_mitm or is_massive_mitm_gb)
                else (
                    1
                    if (is_vdag_sa or is_vdag_sa_v2 or is_vdag_sa_v3 or is_vdag_sa_v4 or is_vdag_sa_v5)
                    else (4 if (is_v5 or is_v6) else (8 if is_v4 else (3 if is_v3 else (8 if is_v2 else 6))))
                )
            )
            )
        )
    )
    eff_tpp = (
        time_per_puzzle
        if time_per_puzzle is not None
        else (
            20.0
            if is_r1cong
            else (
            18.0
            if (is_backbone or is_arbor)
            else (
            16.0
            if (is_bilin_mitm or is_chokepoint)
            else (
            14.0
            if (is_vhub_opt or is_deep_cong or is_deep_cong_v2 or is_core_rewire)
            else (
            14.0
            if is_ksum_mitm
            else (
                12.0
                if (is_massive_mitm or is_massive_mitm_gb)
                else (
                    14.0
                    if (is_vdag_sa_v3 or is_vdag_sa_v4 or is_vdag_sa_v5)
                    else (
                        15.0
                        if is_vdag_sa_v2
                        else (
                            12.0
                            if (is_v4 or is_v5 or is_v6 or is_vdag_sa)
                            else (8.0 if is_v3 else (10.0 if is_v2 else 8.0))
                        )
                    )
                )
            )
            )
            )
            )
            )
        )
    )
    eff_beam_w = (
        beam_w
        if beam_w is not None
        else (
            600
            if is_vhub_opt
            else (
            400
            if (is_massive_mitm or is_massive_mitm_gb)
            else (
                1200
                if (is_vdag_sa_v4 or is_vdag_sa_v5)
                else (
                    1000
                    if (is_vdag_sa_v2 or is_vdag_sa_v3)
                    else (
                        800
                        if is_vdag_sa
                        else (1400 if (is_v4 or is_v5 or is_v6) else (300 if is_v3 else (700 if is_v2 else 500)))
                    )
                )
            )
            )
        )
    )
    eff_checkpoints = (
        checkpoints
        if checkpoints is not None
        else (20 if (is_v2 or is_v4 or is_v5 or is_v6) else 16)
    )
    eff_cluster_limit = (
        cluster_limit
        if cluster_limit is not None
        else (
            pair_limit
            if pair_limit is not None
            else (28 if (is_v4 or is_v5 or is_v6) else (24 if is_v2 else 12))
        )
    )
    eff_r2_cap = r2_cap if r2_cap is not None else (24000000 if is_massive_mitm_gb else (1200000 if is_vdag_sa_v5 else 1000000))
    eff_r3_cap = r3_cap if r3_cap is not None else (64000000 if is_massive_mitm_gb else 6000000)
    eff_r4_cap = r4_cap if r4_cap is not None else 220000000
    eff_max_ram_gb = max_ram_gb if max_ram_gb is not None else 6.5
    eff_r2_massive_cap = r2_massive_cap if r2_massive_cap is not None else 20000000
    eff_r3_massive_cap = r3_massive_cap if r3_massive_cap is not None else 24000000
    eff_s_cap = s_cap if s_cap is not None else 65536
    eff_k_residues = k_residues if k_residues is not None else 8
    eff_ils_kicks = ils_kicks if ils_kicks is not None else (8 if is_v6 else 6)
    eff_sa_iters = (
        sa_iters
        if sa_iters is not None
        else (
            120
            if (is_backbone or is_arbor or is_r1cong)
            else (
            240
            if is_chokepoint
            else (160 if (is_bilin_mitm or is_core_rewire) else (600 if (is_vdag_sa_v2 or is_vdag_sa_v3 or is_vdag_sa_v4 or is_vdag_sa_v5) else 250))
            )
        )
    )
    eff_seed = (
        (42 if seed is None else seed)
        if (is_v6 or is_vdag_sa or is_vdag_sa_v2 or is_vdag_sa_v3 or is_vdag_sa_v4 or is_vdag_sa_v5 or is_massive_mitm or is_massive_mitm_gb or is_ksum_mitm or is_vhub_opt or is_deep_cong or is_deep_cong_v2 or is_bilin_mitm or is_chokepoint or is_backbone or is_arbor or is_r1cong or is_core_rewire)
        else seed
    )

    default_bin = (
        CORE_REWIRE_BINARY_PATH
        if is_core_rewire
        else (
        R1CONG_BINARY_PATH
        if is_r1cong
        else (
        ARBOR_BINARY_PATH
        if is_arbor
        else (
        BACKBONE_BINARY_PATH
        if is_backbone
        else (
        CHOKEPOINT_BINARY_PATH
        if is_chokepoint
        else (
        BILIN_MITM_BINARY_PATH
        if is_bilin_mitm
        else (
        DEEP_CONG_V2_BINARY_PATH
        if is_deep_cong_v2
        else (
        DEEP_CONG_BINARY_PATH
        if is_deep_cong
        else (
        VHUB_TREE_BINARY_PATH
        if is_vhub_opt
        else (
        KSUM_MITM_BINARY_PATH
        if is_ksum_mitm
        else (
            MASSIVE_MITM_GB_BINARY_PATH
            if is_massive_mitm_gb
        else (
            MASSIVE_MITM_BINARY_PATH
            if is_massive_mitm
        else (
            VDAG_SA_V5_BINARY_PATH
            if is_vdag_sa_v5
            else (
                VDAG_SA_V4_BINARY_PATH
                if is_vdag_sa_v4
                else (
                    VDAG_SA_V3_BINARY_PATH
                    if is_vdag_sa_v3
                    else (
                        VDAG_SA_V2_BINARY_PATH
                        if is_vdag_sa_v2
                        else (
                            VDAG_SA_BINARY_PATH
                            if is_vdag_sa
                            else (
                                V6_BINARY_PATH
                                if is_v6
                                else (
                                    V5_BINARY_PATH
                                    if is_v5
                                    else (
                                        V4_BINARY_PATH
                                        if is_v4
                                        else (
                                            V3_BINARY_PATH
                                            if is_v3
                                            else (V2_BINARY_PATH if is_v2 else DEFAULT_BINARY_PATH)
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
        )
        )
        )
        )
        )
        )
        )
        )
        )
        )
        )
    )
    bin_path = Path(binary_path) if binary_path is not None else default_bin
    if not bin_path.exists():
        src_cpp = (
            "src/cpp/core_rewire_opt.cpp"
            if is_core_rewire
            else (
            "src/cpp/r1cong_opt.cpp"
            if is_r1cong
            else (
            "src/cpp/arbor_opt.cpp"
            if is_arbor
            else (
            "src/cpp/backbone_opt.cpp"
            if is_backbone
            else (
            "src/cpp/chokepoint_opt.cpp"
            if is_chokepoint
            else (
            "src/cpp/bilin_mitm_opt.cpp"
            if is_bilin_mitm
            else (
            "src/cpp/deep_cong_v2.cpp"
            if is_deep_cong_v2
            else (
            "src/cpp/deep_cong_opt.cpp"
            if is_deep_cong
            else (
            "src/cpp/vhub_tree_solver.cpp"
            if is_vhub_opt
            else (
            "src/cpp/ksum_mitm_opt.cpp"
            if is_ksum_mitm
            else (
                "src/cpp/massive_mitm_gb.cpp"
                if is_massive_mitm_gb
            else (
                "src/cpp/massive_mitm_opt.cpp"
                if is_massive_mitm
            else (
                "src/cpp/vdag_sa_v5.cpp"
                if is_vdag_sa_v5
                else (
                    "src/cpp/vdag_sa_v4.cpp"
                    if is_vdag_sa_v4
                    else (
                        "src/cpp/vdag_sa_v3.cpp"
                        if is_vdag_sa_v3
                        else (
                            "src/cpp/vdag_sa_v2.cpp"
                            if is_vdag_sa_v2
                            else (
                                "src/cpp/vdag_sa_optimizer.cpp"
                                if is_vdag_sa
                                else (
                                    "src/cpp/lns_v6_super.cpp"
                                    if is_v6
                                    else (
                                        "src/cpp/lns_v5_ils.cpp"
                                        if is_v5
                                        else (
                                            "src/cpp/lns_v4_deep.cpp"
                                            if is_v4
                                            else (
                                                "src/cpp/lns_v3_r3mitm.cpp"
                                                if is_v3
                                                else (
                                                    "src/cpp/lns_v2_optimizer.cpp"
                                                    if is_v2
                                                    else "src/cpp/lns_optimizer.cpp"
                                                )
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
            )
        )
        )
        )
        )
        )
        )
        )
        )
        )
        )
        )
        raise FileNotFoundError(
            f"C++ LNS optimizer binary not found at {bin_path}. "
            f"Compile {src_cpp} with g++ -std=c++17 -O3 -march=native -fopenmp."
        )

    parsed_inputs: list[Program] = [_parse_program_value(p) for p in programs]
    lines: list[str] = []
    for puzzle, prog in zip(puzzles, parsed_inputs):
        payload: dict[str, Any] = {
            "id": puzzle.id,
            "starting_values": list(puzzle.starting_values),
            "targets": list(puzzle.targets),
            "value_limit": puzzle.value_limit,
            "registers": puzzle.registers,
            "program": prog,
        }
        lines.append(json.dumps(payload, separators=(",", ":")))
    stdin_text = "\n".join(lines) + "\n"

    if is_core_rewire or is_r1cong or is_arbor or is_backbone or is_chokepoint or is_bilin_mitm:
        cmd = [
            str(bin_path),
            "--sa-iters",
            str(eff_sa_iters),
            "--time-per-puzzle",
            f"{eff_tpp:.4f}",
            "--seed",
            str(eff_seed),
        ]
        if (is_core_rewire or is_backbone or is_arbor or is_r1cong or is_chokepoint) and export_basins is not None:
            exp_p = Path(export_basins)
            exp_p.parent.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--export-basins", str(exp_p)])
        if is_core_rewire:
            if no_peak_fold:
                cmd.append("--no-peak-fold")
            if no_rot_ils:
                cmd.append("--no-rot-ils")
    elif is_deep_cong_v2:
        cmd = [
            str(bin_path),
            "--mode",
            "optimize",
            "--sa-iters",
            str(eff_sa_iters),
            "--time-per-puzzle",
            f"{eff_tpp:.4f}",
            "--seed",
            str(eff_seed),
        ]
        if export_basins is not None:
            exp_p = Path(export_basins)
            exp_p.parent.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--export-basins", str(exp_p)])
    elif is_deep_cong:
        cmd = [
            str(bin_path),
            "--sa-iters",
            str(eff_sa_iters),
            "--time-per-puzzle",
            f"{eff_tpp:.4f}",
            "--seed",
            str(eff_seed),
        ]
    elif is_vhub_opt:
        cmd = [
            str(bin_path),
            "--mode",
            "optimize",
            "--sa-iters",
            str(eff_sa_iters),
            "--time-per-puzzle",
            f"{eff_tpp:.4f}",
            "--beam-w",
            str(eff_beam_w),
            "--seed",
            str(eff_seed),
        ]
    elif is_ksum_mitm:
        cmd = [
            str(bin_path),
            "--rounds",
            str(eff_rounds),
            "--time-per-puzzle",
            f"{eff_tpp:.4f}",
            "--s-cap",
            str(eff_s_cap),
            "--k-residues",
            str(eff_k_residues),
            "--seed",
            str(eff_seed),
        ]
    elif is_massive_mitm_gb:
        cmd = [
            str(bin_path),
            "--rounds",
            str(eff_rounds),
            "--time-per-puzzle",
            f"{eff_tpp:.4f}",
            "--max-ram-gb",
            f"{eff_max_ram_gb:.4f}",
            "--r2-cap",
            str(eff_r2_cap),
            "--r3-cap",
            str(eff_r3_cap),
            "--r4-cap",
            str(eff_r4_cap),
            "--beam-w",
            str(eff_beam_w),
            "--seed",
            str(eff_seed),
        ]
        if threads is not None:
            cmd.extend(["--threads", str(threads)])
        if no_r4:
            cmd.append("--no-r4")
        if no_cluster_ruin:
            cmd.append("--no-cluster-ruin")
        if no_core_1exit:
            cmd.append("--no-core-1exit")
        if no_bal_r2r2:
            cmd.append("--no-bal-r2r2")
        if export_basins is not None:
            exp_p = Path(export_basins)
            exp_p.parent.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--export-basins", str(exp_p)])
    elif is_massive_mitm:
        cmd = [
            str(bin_path),
            "--rounds",
            str(eff_rounds),
            "--time-per-puzzle",
            f"{eff_tpp:.4f}",
            "--r2-massive-cap",
            str(eff_r2_massive_cap),
            "--r3-massive-cap",
            str(eff_r3_massive_cap),
            "--beam-w",
            str(eff_beam_w),
            "--seed",
            str(eff_seed),
        ]
    elif is_vdag_sa or is_vdag_sa_v2 or is_vdag_sa_v3 or is_vdag_sa_v4 or is_vdag_sa_v5:
        cmd = [
            str(bin_path),
            "--sa-iters",
            str(eff_sa_iters),
            "--rounds",
            str(eff_rounds),
            "--time-per-puzzle",
            f"{eff_tpp:.4f}",
            "--beam-w",
            str(eff_beam_w),
            "--seed",
            str(eff_seed),
        ]
        if is_vdag_sa_v3 or is_vdag_sa_v4 or is_vdag_sa_v5:
            cmd.extend(["--r2-cap", str(eff_r2_cap)])
    elif is_v3:
        cmd = [
            str(bin_path),
            "--rounds",
            str(eff_rounds),
            "--time-per-puzzle",
            f"{eff_tpp:.4f}",
            "--r3-cap",
            str(eff_r3_cap),
            "--beam-w",
            str(eff_beam_w),
        ]
        if seed is not None:
            cmd.extend(["--seed", str(seed)])
    else:
        cmd = [
            str(bin_path),
            "--rounds",
            str(eff_rounds),
            "--time-per-puzzle",
            f"{eff_tpp:.4f}",
            "--beam-w",
            str(eff_beam_w),
            "--checkpoints",
            str(eff_checkpoints),
            "--cluster-limit" if (is_v2 or is_v4 or is_v5 or is_v6) else "--pair-limit",
            str(eff_cluster_limit),
        ]
        if is_v5 or is_v6:
            cmd.extend(["--ils-kicks", str(eff_ils_kicks)])
        if (is_v2 or is_v4 or is_v5 or is_v6) and eff_seed is not None:
            cmd.extend(["--seed", str(eff_seed)])
    cmd.extend(extra_args)

    if timeout_sec is None:
        # Generous upper bound accounting for serial or parallel execution.
        timeout_sec = max(120.0, len(puzzles) * max(1.0, eff_tpp) * 2.0 + 60.0)

    proc = subprocess.run(
        cmd,
        input=stdin_text,
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=_build_subprocess_env(),
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"C++ LNS optimizer exited with code {proc.returncode}: {proc.stderr.strip()}"
        )

    out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if len(out_lines) != len(puzzles):
        raise RuntimeError(
            f"C++ LNS optimizer returned {len(out_lines)} line(s) for {len(puzzles)} puzzle(s)."
        )

    optimized: list[Program] = []
    total_remat_wins = 0
    total_anchor_wins = 0
    total_archived_basins = 0
    basin_wins: dict[str, int] = {
        "core_surgery": 0,
        "ft_skeleton": 0,
        "prefix_inversion": 0,
        "backbone_sa": 0,
        "polish": 0,
    }
    arbor_wins: dict[str, int] = {
        "arbor_fresh": 0,
        "arbor_inject": 0,
        "arbor_hybrid": 0,
        "polish": 0,
    }
    r1cong_wins: dict[str, int] = {
        "leaf_r1": 0,
        "hub_r1": 0,
        "step3": 0,
        "defer": 0,
        "polish": 0,
    }
    core_rewire_wins: dict[str, int] = {
        "direct_annihilate": 0,
        "cascade_collapse": 0,
        "decongest_unlock": 0,
        "ils_multihop": 0,
        "peak_fold": 0,
        "rot_ils": 0,
    }
    mmgb_wins: dict[str, int] = {
        "leaf_r3": 0,
        "r4_hit": 0,
        "cluster_fan2": 0,
        "hub_inject": 0,
        "anchor_or_remat": 0,
        "core_1exit": 0,
        "bal_r2r2": 0,
    }
    max_peak_ram_mb = 0.0
    max_r3_entries = 0
    max_r4_entries = 0
    max_e1_r3_entries = 0
    total_cluster_bridge_hits = 0
    for puzzle, orig_prog, raw_line in zip(puzzles, parsed_inputs, out_lines):
        rec = json.loads(raw_line)
        if rec.get("id") != puzzle.id:
            raise RuntimeError(
                f"LNS optimizer output ID mismatch: expected {puzzle.id!r}, got {rec.get('id')!r}"
            )
        if "archived_basins" in rec:
            total_archived_basins += int(rec["archived_basins"])
        if "peak_ram_mb" in rec:
            max_peak_ram_mb = max(max_peak_ram_mb, float(rec["peak_ram_mb"]))
        if "r3_entries" in rec:
            max_r3_entries = max(max_r3_entries, int(rec["r3_entries"]))
        if "r4_entries" in rec:
            max_r4_entries = max(max_r4_entries, int(rec["r4_entries"]))
        if "e1_r3_entries" in rec:
            max_e1_r3_entries = max(max_e1_r3_entries, int(rec["e1_r3_entries"]))
        cand: Program = rec["program"]
        orig_res = verify_program(puzzle, orig_prog)
        cand_res = verify_program(puzzle, cand)
        if cand_res.valid and (
            not orig_res.valid or cand_res.instruction_count < orig_res.instruction_count
        ):
            optimized.append(cand)
            if "remat_wins" in rec:
                total_remat_wins += int(rec["remat_wins"])
            if "anchor_wins" in rec:
                total_anchor_wins += int(rec["anchor_wins"])
            if "cluster_bridge_hits" in rec:
                total_cluster_bridge_hits += int(rec["cluster_bridge_hits"])
            bwin = rec.get("basin_win")
            if isinstance(bwin, str) and bwin in basin_wins:
                basin_wins[bwin] += 1
            awin = rec.get("arbor_win")
            if isinstance(awin, str) and awin in arbor_wins:
                arbor_wins[awin] += 1
            rwin = rec.get("r1cong_wins")
            if isinstance(rwin, dict):
                for rk in r1cong_wins:
                    r1cong_wins[rk] += int(rwin.get(rk, 0))
            crwin = rec.get("core_rewire_wins")
            if isinstance(crwin, dict):
                for crk in core_rewire_wins:
                    core_rewire_wins[crk] += int(crwin.get(crk, 0))
            mwin = rec.get("mmgb_wins")
            if isinstance(mwin, dict):
                for mk in mmgb_wins:
                    mmgb_wins[mk] += int(mwin.get(mk, 0))
        else:
            optimized.append(orig_prog)
    if stats_out is not None:
        stats_out["remat_wins"] = total_remat_wins
        if is_backbone:
            stats_out["basin_wins"] = basin_wins
            stats_out["anchor_wins"] = total_anchor_wins
            stats_out["archived_basins"] = total_archived_basins
        if is_arbor:
            stats_out["arbor_wins"] = arbor_wins
            stats_out["archived_basins"] = total_archived_basins
        if is_r1cong:
            stats_out["r1cong_wins"] = r1cong_wins
            stats_out["anchor_wins"] = total_anchor_wins
            stats_out["archived_basins"] = total_archived_basins
        if is_core_rewire:
            stats_out["core_rewire_wins"] = core_rewire_wins
            stats_out["anchor_wins"] = total_anchor_wins
            stats_out["archived_basins"] = total_archived_basins
        if is_deep_cong_v2 or is_chokepoint:
            stats_out["anchor_wins"] = total_anchor_wins
            stats_out["archived_basins"] = total_archived_basins
        if is_massive_mitm_gb:
            stats_out["mmgb_wins"] = mmgb_wins
            stats_out["peak_ram_mb"] = round(max_peak_ram_mb, 2)
            stats_out["r3_entries"] = max_r3_entries
            stats_out["r4_entries"] = max_r4_entries
            stats_out["e1_r3_entries"] = max_e1_r3_entries
            stats_out["cluster_bridge_hits"] = total_cluster_bridge_hits
            stats_out["archived_basins"] = total_archived_basins
    return optimized


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Post-optimize any valid Santa 2026 submission CSV with OpenMP Timeline LNS "
            "(Destroy-and-Repair) + Peephole + SSA CSE."
        )
    )
    parser.add_argument(
        "--input",
        "-i",
        default=str(DEFAULT_BEST_CSV),
        help="Input submission CSV to optimize (default: submissions/best_merged.csv).",
    )
    parser.add_argument(
        "--puzzles",
        "-p",
        default="data/puzzles.csv",
        help="Path to puzzles CSV (default: data/puzzles.csv).",
    )
    parser.add_argument(
        "--engine",
        choices=("v1", "v2", "v3", "v4", "v5", "v6", "vdag_sa", "vdag_sa_v2", "vdag_sa_v3", "vdag_sa_v4", "vdag_sa_v5", "massive_mitm", "massive_mitm_gb", "ksum_mitm", "vhub_opt", "deep_cong", "deep_cong_v2", "bilin_mitm", "chokepoint", "backbone", "arbor", "r1cong", "core_rewire"),
        default="v2",
        help="Optimizer engine: 'v2' (default), 'v1', 'v3' (R3 MITM), 'v4' (LNS v4 Deep), 'v5' (LNS v5 ILS), 'v6' (LNS v6 Super), 'vdag_sa'..'vdag_sa_v5', 'massive_mitm', 'massive_mitm_gb' (GB-scale R3/R4 + fan=2..4 cluster ruin + dag_scheduler v2), 'ksum_mitm', 'vhub_opt', 'deep_cong', 'deep_cong_v2', 'bilin_mitm', 'chokepoint', 'backbone', 'arbor', 'r1cong', or 'core_rewire' (Internal Core Fanout Severing & Cascade Collapse).",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=None,
        help="Maximum LNS rounds per puzzle (default: 8 for v2/v4, 6 for v1, 4 for v5/v6, 3 for v3, 1 for vdag_sa).",
    )
    parser.add_argument(
        "--ils-kicks",
        type=int,
        default=None,
        help="Number of heavy ILS ruin-rebuild-polish kicks (default: 8 for v6, 6 for v5).",
    )
    parser.add_argument(
        "--sa-iters",
        type=int,
        default=None,
        help="Number of Whole-DAG Simulated Annealing iterations for vdag_sa (default: 250).",
    )
    parser.add_argument(
        "--time-per-puzzle",
        type=float,
        default=None,
        help="Wall-clock time budget in seconds per puzzle (default: 12.0 for v4, 10.0 for v2, 8.0 for v1/v3).",
    )
    parser.add_argument(
        "--beam-w",
        type=int,
        default=None,
        help="Backward beam width for repair search (default: 1400 for v4, 700 for v2, 500 for v1, 300 for v3).",
    )
    parser.add_argument(
        "--r2-cap",
        type=int,
        default=None,
        help="Max stratified R2 values per thread (default: 1200000 for vdag_sa_v5, 1000000 for vdag_sa_v3/v4).",
    )
    parser.add_argument(
        "--r3-cap",
        type=int,
        default=None,
        help="Max sorted R3 entries (default: 64000000 for massive_mitm_gb, 6000000 for v3).",
    )
    parser.add_argument(
        "--r4-cap",
        type=int,
        default=None,
        help="Max stratified R4 entries for massive_mitm_gb (default: 220000000).",
    )
    parser.add_argument(
        "--max-ram-gb",
        type=float,
        default=None,
        help="Hard memory safety ceiling in GB for massive_mitm_gb (default: 6.5).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Optional OpenMP thread count override for massive_mitm_gb.",
    )
    parser.add_argument(
        "--no-r4",
        action="store_true",
        help="Ablation flag for massive_mitm_gb: disable R4 table and R4 MITM queries.",
    )
    parser.add_argument(
        "--no-cluster-ruin",
        action="store_true",
        help="Ablation flag for massive_mitm_gb: disable joint fan=2..4 cluster ruin and hub injection.",
    )
    parser.add_argument(
        "--no-core-1exit",
        action="store_true",
        help="Ablation flag for massive_mitm_gb: disable internal 1-exit shared-core cone MITM.",
    )
    parser.add_argument(
        "--no-bal-r2r2",
        action="store_true",
        help="Ablation flag for massive_mitm_gb: disable balanced (2+2) R_2 op R_2 5-op MITM probe.",
    )
    parser.add_argument(
        "--no-peak-fold",
        action="store_true",
        help="Ablation flag for core_rewire: disable Move 3B associative peak-folding de-congestion.",
    )
    parser.add_argument(
        "--no-rot-ils",
        action="store_true",
        help="Ablation flag for core_rewire: disable Move 4B associative new-value rotation ILS and 2-chain CSE.",
    )
    parser.add_argument(
        "--r2-massive-cap",
        type=int,
        default=None,
        help="Max shared sorted R2 entries for massive_mitm Engine 1 (default: 20000000).",
    )
    parser.add_argument(
        "--r3-massive-cap",
        type=int,
        default=None,
        help="Max shared sorted R3 entries for massive_mitm Engine 2 (default: 24000000).",
    )
    parser.add_argument(
        "--s-cap",
        type=int,
        default=None,
        help="Max source set |S| = |V U R1| for ksum_mitm (default: 65536).",
    )
    parser.add_argument(
        "--k-residues",
        type=int,
        default=None,
        help="Number of modular residues per batch for ksum_mitm (default: 8).",
    )
    parser.add_argument(
        "--checkpoints",
        type=int,
        default=None,
        help="Max timeline checkpoints per target (default: 20 for v2, 16 for v1).",
    )
    parser.add_argument(
        "--pair-limit",
        type=int,
        default=None,
        help="Max target pairs (v1) or alias for --cluster-limit (v2).",
    )
    parser.add_argument(
        "--cluster-limit",
        type=int,
        default=None,
        help="Max multi-target clusters in Pass 4 for v2 (default: 24).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Deterministic PRNG seed (default: 42 for v6; optional for v2/v3/v4/v5).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Optional: optimize only the K longest puzzles (leaving others unchanged).",
    )
    parser.add_argument(
        "--ids",
        default=None,
        help="Optional comma-separated puzzle IDs to optimize (leaving others unchanged).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional output CSV path (default: runs/<run_id>/submission.csv).",
    )
    parser.add_argument(
        "--runs-dir",
        default="runs",
        help="Directory for experiment logs and artifacts (default: runs).",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Atomically merge verified strictly shorter programs into --best.",
    )
    parser.add_argument(
        "--best",
        default=str(DEFAULT_BEST_CSV),
        help="Path to best merged submission CSV for --merge (default: submissions/best_merged.csv).",
    )
    parser.add_argument(
        "--binary",
        default=None,
        help="Optional explicit path to compiled LNS optimizer binary.",
    )
    parser.add_argument(
        "--export-basins",
        default=None,
        help=(
            "Optional JSONL output path for verified diverse near-best basins "
            "(backbone/arbor/r1cong/massive_mitm_gb/deep_cong_v2/chokepoint/core_rewire engines; defaults to <run_dir>/basins_archive.jsonl)."
        ),
    )
    return parser


def _write_csv(path: Path, rows: Sequence[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "program"])
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    all_puzzles = load_puzzles(args.puzzles)
    puzzle_by_id = {p.id: p for p in all_puzzles}
    raw_input_sub = load_submission_csv(args.input)

    # Verify all input puzzles exist and are valid.
    input_counts: dict[str, int] = {}
    for p in all_puzzles:
        if p.id not in raw_input_sub:
            print(f"ERROR: Input CSV {args.input} is missing puzzle {p.id!r}.", file=sys.stderr)
            return 1
        res = verify_program(p, raw_input_sub[p.id])
        if not res.valid:
            print(
                f"ERROR: Input CSV {args.input} has invalid program for {p.id}: {res.error}",
                file=sys.stderr,
            )
            return 1
        input_counts[p.id] = res.instruction_count

    # Select target subset for optimization.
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
        selected = sorted(selected, key=lambda p: (-input_counts[p.id], p.id))[: args.top_k]

    is_v2 = args.engine == "v2"
    is_v3 = args.engine == "v3"
    is_v4 = args.engine == "v4"
    is_v5 = args.engine == "v5"
    is_v6 = args.engine == "v6"
    is_vdag_sa = args.engine == "vdag_sa"
    is_vdag_sa_v2 = args.engine == "vdag_sa_v2"
    is_vdag_sa_v3 = args.engine == "vdag_sa_v3"
    is_vdag_sa_v4 = args.engine == "vdag_sa_v4"
    is_vdag_sa_v5 = args.engine == "vdag_sa_v5"
    is_massive_mitm = args.engine == "massive_mitm"
    is_massive_mitm_gb = args.engine == "massive_mitm_gb"
    is_ksum_mitm = args.engine == "ksum_mitm"
    is_vhub_opt = args.engine == "vhub_opt"
    is_deep_cong = args.engine == "deep_cong"
    is_deep_cong_v2 = args.engine == "deep_cong_v2"
    is_bilin_mitm = args.engine == "bilin_mitm"
    is_chokepoint = args.engine == "chokepoint"
    is_backbone = args.engine == "backbone"
    is_arbor = args.engine == "arbor"
    is_r1cong = args.engine == "r1cong"
    is_core_rewire = args.engine == "core_rewire"
    eff_rounds = (
        args.rounds
        if args.rounds is not None
        else (
            1
            if (is_vhub_opt or is_deep_cong or is_deep_cong_v2 or is_bilin_mitm or is_chokepoint or is_backbone or is_arbor or is_r1cong or is_core_rewire)
            else (
            3
            if is_ksum_mitm
            else (
                4
                if (is_massive_mitm or is_massive_mitm_gb)
                else (
                    1
                    if (is_vdag_sa or is_vdag_sa_v2 or is_vdag_sa_v3 or is_vdag_sa_v4 or is_vdag_sa_v5)
                    else (4 if (is_v5 or is_v6) else (8 if is_v4 else (3 if is_v3 else (8 if is_v2 else 6))))
                )
            )
            )
        )
    )
    eff_tpp = (
        args.time_per_puzzle
        if args.time_per_puzzle is not None
        else (
            20.0
            if is_r1cong
            else (
            18.0
            if (is_backbone or is_arbor)
            else (
            16.0
            if (is_bilin_mitm or is_chokepoint)
            else (
            14.0
            if (is_vhub_opt or is_deep_cong or is_deep_cong_v2 or is_core_rewire)
            else (
            14.0
            if is_ksum_mitm
            else (
                12.0
                if (is_massive_mitm or is_massive_mitm_gb)
                else (
                    14.0
                    if (is_vdag_sa_v3 or is_vdag_sa_v4 or is_vdag_sa_v5)
                    else (
                        15.0
                        if is_vdag_sa_v2
                        else (
                            12.0
                            if (is_v4 or is_v5 or is_v6 or is_vdag_sa)
                            else (8.0 if is_v3 else (10.0 if is_v2 else 8.0))
                        )
                    )
                )
            )
            )
            )
            )
            )
        )
    )
    eff_beam_w = (
        args.beam_w
        if args.beam_w is not None
        else (
            600
            if is_vhub_opt
            else (
            400
            if (is_massive_mitm or is_massive_mitm_gb)
            else (
                1200
                if (is_vdag_sa_v4 or is_vdag_sa_v5)
                else (
                    1000
                    if (is_vdag_sa_v2 or is_vdag_sa_v3)
                    else (
                        800
                        if is_vdag_sa
                        else (1400 if (is_v4 or is_v5 or is_v6) else (300 if is_v3 else (700 if is_v2 else 500)))
                    )
                )
            )
            )
        )
    )
    eff_checkpoints = (
        args.checkpoints
        if args.checkpoints is not None
        else (20 if (is_v2 or is_v4 or is_v5 or is_v6) else 16)
    )
    eff_cluster_limit = (
        args.cluster_limit
        if args.cluster_limit is not None
        else (
            args.pair_limit
            if args.pair_limit is not None
            else (28 if (is_v4 or is_v5 or is_v6) else (24 if is_v2 else 12))
        )
    )
    eff_r2_cap = args.r2_cap if args.r2_cap is not None else (24000000 if is_massive_mitm_gb else (1200000 if is_vdag_sa_v5 else 1000000))
    eff_r3_cap = args.r3_cap if args.r3_cap is not None else (64000000 if is_massive_mitm_gb else 6000000)
    eff_r4_cap = args.r4_cap if args.r4_cap is not None else 220000000
    eff_max_ram_gb = args.max_ram_gb if args.max_ram_gb is not None else 6.5
    eff_r2_massive_cap = args.r2_massive_cap if args.r2_massive_cap is not None else 20000000
    eff_r3_massive_cap = args.r3_massive_cap if args.r3_massive_cap is not None else 24000000
    eff_s_cap = args.s_cap if args.s_cap is not None else 65536
    eff_k_residues = args.k_residues if args.k_residues is not None else 8
    eff_ils_kicks = args.ils_kicks if args.ils_kicks is not None else (8 if is_v6 else 6)
    eff_sa_iters = (
        args.sa_iters
        if args.sa_iters is not None
        else (
            120
            if (is_backbone or is_arbor or is_r1cong)
            else (
            240
            if is_chokepoint
            else (160 if (is_bilin_mitm or is_core_rewire) else (600 if (is_vdag_sa_v2 or is_vdag_sa_v3 or is_vdag_sa_v4 or is_vdag_sa_v5) else 250))
            )
        )
    )
    eff_seed = (
        (42 if args.seed is None else args.seed)
        if (is_v6 or is_vdag_sa or is_vdag_sa_v2 or is_vdag_sa_v3 or is_vdag_sa_v4 or is_vdag_sa_v5 or is_massive_mitm or is_massive_mitm_gb or is_ksum_mitm or is_vhub_opt or is_deep_cong or is_deep_cong_v2 or is_bilin_mitm or is_chokepoint or is_backbone or is_arbor or is_r1cong or is_core_rewire)
        else args.seed
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if is_core_rewire:
        run_id = f"{timestamp}_cpp_core_rewire"
    elif is_r1cong:
        run_id = f"{timestamp}_cpp_r1cong"
    elif is_arbor:
        run_id = f"{timestamp}_cpp_arbor"
    elif is_backbone:
        run_id = f"{timestamp}_cpp_backbone"
    elif is_chokepoint:
        run_id = f"{timestamp}_cpp_chokepoint"
    elif is_bilin_mitm:
        run_id = f"{timestamp}_cpp_bilin_mitm"
    elif is_deep_cong_v2:
        run_id = f"{timestamp}_cpp_deep_cong_v2"
    elif is_deep_cong:
        run_id = f"{timestamp}_cpp_deep_cong"
    elif is_vhub_opt:
        run_id = f"{timestamp}_cpp_vhub_opt"
    elif is_ksum_mitm:
        run_id = f"{timestamp}_cpp_ksum_mitm"
    elif is_massive_mitm_gb:
        run_id = f"{timestamp}_cpp_massive_mitm_gb"
    elif is_massive_mitm:
        run_id = f"{timestamp}_cpp_massive_mitm"
    elif is_vdag_sa_v5:
        run_id = f"{timestamp}_cpp_vdag_sa_v5"
    elif is_vdag_sa_v4:
        run_id = f"{timestamp}_cpp_vdag_sa_v4"
    elif is_vdag_sa_v3:
        run_id = f"{timestamp}_cpp_vdag_sa_v3"
    elif is_vdag_sa_v2:
        run_id = f"{timestamp}_cpp_vdag_sa_v2"
    elif is_vdag_sa:
        run_id = f"{timestamp}_cpp_vdag_sa"
    elif is_v6:
        run_id = f"{timestamp}_lns_v6_super"
    elif is_v5:
        run_id = f"{timestamp}_lns_v5_ils"
    elif is_v4:
        run_id = f"{timestamp}_lns_v4_deep"
    elif is_v3:
        run_id = f"{timestamp}_lns_v3_r3mitm"
    elif is_v2:
        run_id = f"{timestamp}_lns_v2_opt"
    else:
        run_id = f"{timestamp}_lns_opt"
    runs_dir = Path(args.runs_dir)
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    selected_in_progs = [raw_input_sub[p.id] for p in selected]
    opt_extra_stats: dict[str, Any] = {}
    export_basins_path: Path | None = None
    if is_backbone or is_arbor or is_r1cong or is_massive_mitm_gb or is_deep_cong_v2 or is_chokepoint or is_core_rewire:
        export_basins_path = (
            Path(args.export_basins)
            if args.export_basins
            else (run_dir / "basins_archive.jsonl")
        )
    opt_progs = optimize_programs(
        selected,
        selected_in_progs,
        engine=args.engine,
        rounds=eff_rounds,
        time_per_puzzle=eff_tpp,
        beam_w=eff_beam_w,
        checkpoints=eff_checkpoints,
        pair_limit=eff_cluster_limit,
        cluster_limit=eff_cluster_limit,
        r2_cap=eff_r2_cap,
        r3_cap=eff_r3_cap,
        r4_cap=eff_r4_cap,
        max_ram_gb=eff_max_ram_gb,
        threads=args.threads,
        no_r4=args.no_r4,
        no_cluster_ruin=args.no_cluster_ruin,
        no_core_1exit=args.no_core_1exit,
        no_bal_r2r2=args.no_bal_r2r2,
        no_peak_fold=args.no_peak_fold,
        no_rot_ils=args.no_rot_ils,
        r2_massive_cap=eff_r2_massive_cap,
        r3_massive_cap=eff_r3_massive_cap,
        s_cap=eff_s_cap,
        k_residues=eff_k_residues,
        ils_kicks=eff_ils_kicks,
        sa_iters=eff_sa_iters,
        seed=eff_seed,
        export_basins=export_basins_path,
        binary_path=args.binary,
        stats_out=opt_extra_stats,
    )
    elapsed_sec = time.perf_counter() - t0

    # Assemble full output submission mapping (keeping unselected puzzles unchanged).
    out_serialized: dict[str, str] = dict(raw_input_sub)
    improved_list: list[tuple[str, int, int]] = []
    per_puzzle_stats: dict[str, dict[str, Any]] = {}

    for puzzle, new_prog in zip(selected, opt_progs):
        old_len = input_counts[puzzle.id]
        cand_str = serialize_program(new_prog)
        res = verify_program(puzzle, cand_str)
        if res.valid and res.instruction_count < old_len:
            out_serialized[puzzle.id] = cand_str
            new_len = res.instruction_count
            improved_list.append((puzzle.id, old_len, new_len))
        else:
            new_len = old_len
        per_puzzle_stats[puzzle.id] = {
            "old_instructions": old_len,
            "new_instructions": new_len,
            "saved": old_len - new_len,
            "family": puzzle.family,
        }

    out_csv = Path(args.out) if args.out else run_dir / "submission.csv"
    write_submission_csv_atomic(
        out_csv,
        [p.id for p in all_puzzles],
        out_serialized,
        puzzles_csv=args.puzzles,
    )

    # Full end-to-end verification of written CSV.
    report = verify_submission_csv(args.puzzles, out_csv)
    if not report.valid:
        print(f"ERROR: Output CSV failed verification: {report.errors[:5]}", file=sys.stderr)
        return 1

    old_total = sum(input_counts.values())
    new_total = report.total_instructions
    total_saved = old_total - new_total
    final_counts = [report.per_puzzle_counts[p.id] for p in all_puzzles]

    # Per-family breakdown (when family column is present, e.g. practice_puzzles.csv).
    family_stats: dict[str, dict[str, int]] = {}
    if any(p.family for p in all_puzzles):
        fam_agg: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])  # old, new, improved, n
        for p in all_puzzles:
            fam = p.family or "unknown"
            ol = input_counts[p.id]
            nl = report.per_puzzle_counts[p.id]
            fam_agg[fam][0] += ol
            fam_agg[fam][1] += nl
            fam_agg[fam][2] += 1 if nl < ol else 0
            fam_agg[fam][3] += 1
        for fam in sorted(fam_agg.keys()):
            ol, nl, imp, cnt = fam_agg[fam]
            family_stats[fam] = {
                "puzzles": cnt,
                "old_instructions": ol,
                "new_instructions": nl,
                "saved": ol - nl,
                "improved_count": imp,
            }

    params_dict: dict[str, Any] = {
        "engine": args.engine,
        "rounds": eff_rounds,
        "time_per_puzzle": eff_tpp,
        "beam_w": eff_beam_w,
        "top_k": args.top_k,
    }
    if is_core_rewire or is_r1cong or is_arbor or is_backbone or is_chokepoint or is_bilin_mitm or is_deep_cong_v2 or is_deep_cong:
        params_dict["sa_iters"] = eff_sa_iters
        params_dict["seed"] = eff_seed
    elif is_vhub_opt:
        params_dict["sa_iters"] = eff_sa_iters
        params_dict["seed"] = eff_seed
    elif is_ksum_mitm:
        params_dict["s_cap"] = eff_s_cap
        params_dict["k_residues"] = eff_k_residues
        params_dict["seed"] = eff_seed
    elif is_massive_mitm_gb:
        params_dict["max_ram_gb"] = eff_max_ram_gb
        params_dict["r2_cap"] = eff_r2_cap
        params_dict["r3_cap"] = eff_r3_cap
        params_dict["r4_cap"] = eff_r4_cap
        params_dict["no_r4"] = bool(args.no_r4)
        params_dict["no_cluster_ruin"] = bool(args.no_cluster_ruin)
        params_dict["no_core_1exit"] = bool(args.no_core_1exit)
        params_dict["no_bal_r2r2"] = bool(args.no_bal_r2r2)
        if args.threads is not None:
            params_dict["threads"] = args.threads
        params_dict["seed"] = eff_seed
    elif is_massive_mitm:
        params_dict["r2_massive_cap"] = eff_r2_massive_cap
        params_dict["r3_massive_cap"] = eff_r3_massive_cap
        params_dict["seed"] = eff_seed
    elif is_vdag_sa or is_vdag_sa_v2 or is_vdag_sa_v3 or is_vdag_sa_v4 or is_vdag_sa_v5:
        params_dict["sa_iters"] = eff_sa_iters
        if is_vdag_sa_v3 or is_vdag_sa_v4 or is_vdag_sa_v5:
            params_dict["r2_cap"] = eff_r2_cap
        params_dict["seed"] = eff_seed
    elif is_v3:
        params_dict["r3_cap"] = eff_r3_cap
        if args.seed is not None:
            params_dict["seed"] = args.seed
    elif is_v6:
        params_dict["checkpoints"] = eff_checkpoints
        params_dict["cluster_limit"] = eff_cluster_limit
        params_dict["ils_kicks"] = eff_ils_kicks
        params_dict["seed"] = eff_seed
    elif is_v5:
        params_dict["checkpoints"] = eff_checkpoints
        params_dict["cluster_limit"] = eff_cluster_limit
        params_dict["ils_kicks"] = eff_ils_kicks
        if args.seed is not None:
            params_dict["seed"] = args.seed
    elif is_v2 or is_v4:
        params_dict["checkpoints"] = eff_checkpoints
        params_dict["cluster_limit"] = eff_cluster_limit
        if args.seed is not None:
            params_dict["seed"] = args.seed
    else:
        params_dict["checkpoints"] = eff_checkpoints
        params_dict["pair_limit"] = eff_cluster_limit

    solver_name = (
        "cpp_core_rewire"
        if is_core_rewire
        else (
        "cpp_r1cong"
        if is_r1cong
        else (
        "cpp_arbor"
        if is_arbor
        else (
        "cpp_backbone"
        if is_backbone
        else (
        "cpp_chokepoint"
        if is_chokepoint
        else (
        "cpp_bilin_mitm"
        if is_bilin_mitm
        else (
        "cpp_deep_cong_v2"
        if is_deep_cong_v2
        else (
        "cpp_deep_cong"
        if is_deep_cong
        else (
        "cpp_vhub_opt"
        if is_vhub_opt
        else (
        "cpp_ksum_mitm"
        if is_ksum_mitm
        else (
            "cpp_massive_mitm_gb"
            if is_massive_mitm_gb
        else (
            "cpp_massive_mitm"
            if is_massive_mitm
        else (
            "cpp_vdag_sa_v5"
            if is_vdag_sa_v5
            else (
                "cpp_vdag_sa_v4"
                if is_vdag_sa_v4
                else (
                    "cpp_vdag_sa_v3"
                    if is_vdag_sa_v3
                    else (
                        "cpp_vdag_sa_v2"
                        if is_vdag_sa_v2
                        else (
                            "cpp_vdag_sa"
                            if is_vdag_sa
                            else (
                                "lns_v6_super"
                                if is_v6
                                else (
                                    "lns_v5_ils"
                                    if is_v5
                                    else (
                                        "lns_v4_deep"
                                        if is_v4
                                        else (
                                            "lns_v3_r3mitm"
                                            if is_v3
                                            else ("lns_v2_optimizer" if is_v2 else "lns_optimizer")
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
        )
        )
        )
        )
        )
        )
        )
        )
        )
        )
        )
    )

    summary: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "solver": solver_name,
        "input_csv": str(args.input),
        "puzzles_csv": str(args.puzzles),
        "num_selected": len(selected),
        "is_full_dataset": len(selected) == len(all_puzzles),
        "num_valid": report.num_valid,
        "num_invalid": report.num_invalid,
        "old_total_instructions": old_total,
        "total_instructions": new_total,
        "total_saved": total_saved,
        "improved_count": len(improved_list),
        "mean_instructions": round(statistics.mean(final_counts), 2) if final_counts else 0.0,
        "median_instructions": round(statistics.median(final_counts), 2) if final_counts else 0.0,
        "min_instructions": min(final_counts) if final_counts else 0,
        "max_instructions": report.max_instructions,
        "max_bytes": report.max_bytes,
        "elapsed_sec": round(elapsed_sec, 3),
        "params": params_dict,
        "submission_csv": str(out_csv),
    }
    if is_v6 or is_vdag_sa or is_vdag_sa_v2 or is_vdag_sa_v3 or is_vdag_sa_v4 or is_vdag_sa_v5 or is_massive_mitm or is_massive_mitm_gb or is_ksum_mitm or is_vhub_opt or is_deep_cong or is_deep_cong_v2 or is_bilin_mitm or is_chokepoint or is_backbone or is_arbor or is_r1cong:
        summary["seed"] = eff_seed
    if is_chokepoint or is_backbone or is_arbor or is_r1cong or is_deep_cong_v2 or is_core_rewire:
        summary["remat_wins"] = int(opt_extra_stats.get("remat_wins", 0))
    if is_massive_mitm_gb:
        summary["mmgb_wins"] = dict(opt_extra_stats.get("mmgb_wins", {}))
        summary["peak_ram_mb"] = float(opt_extra_stats.get("peak_ram_mb", 0.0))
        summary["r3_entries"] = int(opt_extra_stats.get("r3_entries", 0))
        summary["r4_entries"] = int(opt_extra_stats.get("r4_entries", 0))
        summary["e1_r3_entries"] = int(opt_extra_stats.get("e1_r3_entries", 0))
        summary["cluster_bridge_hits"] = int(opt_extra_stats.get("cluster_bridge_hits", 0))
        summary["archived_basins"] = int(opt_extra_stats.get("archived_basins", 0))
        if export_basins_path is not None:
            summary["basins_archive"] = str(export_basins_path)
    if is_backbone:
        summary["basin_wins"] = dict(opt_extra_stats.get("basin_wins", {}))
        summary["anchor_wins"] = int(opt_extra_stats.get("anchor_wins", 0))
        summary["archived_basins"] = int(opt_extra_stats.get("archived_basins", 0))
        if export_basins_path is not None:
            summary["basins_archive"] = str(export_basins_path)
    if is_arbor:
        summary["arbor_wins"] = dict(opt_extra_stats.get("arbor_wins", {}))
        summary["archived_basins"] = int(opt_extra_stats.get("archived_basins", 0))
        if export_basins_path is not None:
            summary["basins_archive"] = str(export_basins_path)
    if is_r1cong:
        summary["r1cong_wins"] = dict(opt_extra_stats.get("r1cong_wins", {}))
        summary["anchor_wins"] = int(opt_extra_stats.get("anchor_wins", 0))
        summary["archived_basins"] = int(opt_extra_stats.get("archived_basins", 0))
        if export_basins_path is not None:
            summary["basins_archive"] = str(export_basins_path)
    if is_core_rewire:
        summary["core_rewire_wins"] = dict(opt_extra_stats.get("core_rewire_wins", {}))
        summary["anchor_wins"] = int(opt_extra_stats.get("anchor_wins", 0))
        summary["archived_basins"] = int(opt_extra_stats.get("archived_basins", 0))
        if export_basins_path is not None:
            summary["basins_archive"] = str(export_basins_path)
    if is_deep_cong_v2 or is_chokepoint:
        summary["anchor_wins"] = int(opt_extra_stats.get("anchor_wins", 0))
        summary["archived_basins"] = int(opt_extra_stats.get("archived_basins", 0))
        if export_basins_path is not None:
            summary["basins_archive"] = str(export_basins_path)
    if family_stats:
        summary["per_family"] = family_stats

    merge_summary: dict[str, Any] | None = None
    if args.merge:
        merge_report = merge_programs(
            puzzles_csv=args.puzzles,
            candidate_programs=out_serialized,
            best_csv=args.best,
        )
        merge_summary = {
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
        summary["merge"] = merge_summary

    stats_payload = {
        "summary": summary,
        "top_improvements": [
            {"id": pid, "old": ol, "new": nl, "saved": ol - nl}
            for pid, ol, nl in sorted(improved_list, key=lambda x: -(x[1] - x[2]))[:50]
        ],
        "per_puzzle": per_puzzle_stats,
    }
    stats_path = run_dir / "stats.json"
    stats_path.write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")

    history_path = runs_dir / "history.jsonl"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as hf:
        hf.write(json.dumps(summary) + "\n")

    print(f"Run ID: {run_id}")
    print(f"Input: {args.input} | Verified: {report.num_valid}/{report.num_puzzles} valid")
    print(
        f"Score: {old_total:,} -> {new_total:,} "
        f"(saved {total_saved:,} across {len(improved_list)}/{len(selected)} selected puzzles)"
    )
    print(
        f"Stats: mean={summary['mean_instructions']}, median={summary['median_instructions']}, "
        f"min={summary['min_instructions']}, max={report.max_instructions} ops, "
        f"max_bytes={report.max_bytes:,}, elapsed={elapsed_sec:.2f}s"
    )
    if is_chokepoint or is_backbone or is_arbor or is_r1cong or is_deep_cong_v2 or is_core_rewire:
        print(f"Rematerialization wins: {summary['remat_wins']}")
    if is_backbone:
        print(
            f"Basin wins: {summary['basin_wins']} | "
            f"Anchor wins: {summary['anchor_wins']} | "
            f"Archived diverse basins: {summary['archived_basins']} "
            f"({summary.get('basins_archive', '')})"
        )
    if is_arbor:
        print(
            f"Arbor wins: {summary['arbor_wins']} | "
            f"Archived diverse basins: {summary['archived_basins']} "
            f"({summary.get('basins_archive', '')})"
        )
    if is_massive_mitm_gb:
        print(
            f"MMGB wins: {summary['mmgb_wins']} | "
            f"r3_entries={summary['r3_entries']:,} | r4_entries={summary['r4_entries']:,} | "
            f"e1_r3_entries={summary['e1_r3_entries']:,} | bridge_hits={summary['cluster_bridge_hits']} | "
            f"peak_ram_mb={summary['peak_ram_mb']:.2f} | "
            f"Archived diverse basins: {summary['archived_basins']} "
            f"({summary.get('basins_archive', '')})"
        )
    if is_r1cong:
        print(
            f"R1Cong wins: {summary['r1cong_wins']} | "
            f"Anchor wins: {summary['anchor_wins']} | "
            f"Archived diverse basins: {summary['archived_basins']} "
            f"({summary.get('basins_archive', '')})"
        )
    if is_core_rewire:
        print(
            f"CoreRewire wins: {summary['core_rewire_wins']} | "
            f"Anchor wins: {summary['anchor_wins']} | "
            f"Archived diverse basins: {summary['archived_basins']} "
            f"({summary.get('basins_archive', '')})"
        )
    if is_deep_cong_v2 or is_chokepoint:
        print(
            f"Anchor wins: {summary['anchor_wins']} | "
            f"Archived diverse basins: {summary['archived_basins']} "
            f"({summary.get('basins_archive', '')})"
        )
    if family_stats:
        print("Per-family breakdown:")
        for fam, st in family_stats.items():
            print(
                f"  - {fam:15s}: {st['old_instructions']:6,} -> {st['new_instructions']:6,} "
                f"(-{st['saved']:,}, {st['improved_count']}/{st['puzzles']} improved)"
            )
    if improved_list:
        print("Top improvements:")
        for pid, ol, nl in sorted(improved_list, key=lambda x: -(x[1] - x[2]))[:10]:
            print(f"  - {pid}: {ol} -> {nl} (-{ol - nl})")
    print(f"Saved submission: {out_csv}")
    print(f"Saved stats: {stats_path}")

    if merge_summary is not None:
        if merge_summary["old_total"] is not None:
            print(
                f"Merged into {merge_summary['best_csv']}: "
                f"{merge_summary['old_total']:,} -> {merge_summary['new_total']:,} "
                f"(saved {merge_summary['total_saved']:,} across {merge_summary['improved_count']} puzzles)"
            )
        else:
            print(
                f"Bootstrapped {merge_summary['best_csv']}: score={merge_summary['new_total']:,}"
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
