"""Unit and integration tests for Whole-DAG SA v2 (cpp_vdag_sa_v2)."""

from __future__ import annotations

import csv
import json
import subprocess
import time
from pathlib import Path

from src.merger import load_submission_csv
from src.optimize_sub import (
    VDAG_SA_V2_BINARY_PATH,
    _build_subprocess_env,
    main as optimize_sub_main,
    optimize_programs,
)
from src.solvers.baseline import BaselineSolver
from src.verifier import (
    NUM_REGISTERS,
    Puzzle,
    load_puzzles,
    load_puzzles_dict,
    serialize_program,
    verify_program,
    verify_submission_csv,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def _make_puzzle(
    pid: str,
    starting_values: tuple[int, ...],
    targets: tuple[int, ...],
    value_limit: int,
    registers: int = NUM_REGISTERS,
) -> Puzzle:
    return Puzzle(
        id=pid,
        starting_values=starting_values,
        targets=targets,
        value_limit=value_limit,
        registers=registers,
    )


def _write_sub_csv(path: Path, rows: list[tuple[str, list]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid, prog in rows:
            w.writerow([pid, serialize_program(prog)])


def _append_binary_chain(
    prog: list[list[object]],
    target: int,
    reg_one: int,
    reg_acc: int,
) -> None:
    """Append a valid bloated binary-expansion chain building `target` in `reg_acc`."""
    assert target >= 2
    bits = bin(target)[2:]
    prog.append(["+", reg_one, reg_one, reg_acc])  # 2
    if bits[1] == "1":
        prog.append(["+", reg_acc, reg_one, reg_acc])
    for b in bits[2:]:
        prog.append(["+", reg_acc, reg_acc, reg_acc])
        if b == "1":
            prog.append(["+", reg_acc, reg_one, reg_acc])


def _run_roundtrip_v2(
    puzzles: list[Puzzle],
    programs: list[list],
    seed: int = 42,
) -> list[dict[str, object]]:
    lines = []
    for p, prog in zip(puzzles, programs):
        lines.append(
            json.dumps(
                {
                    "id": p.id,
                    "starting_values": list(p.starting_values),
                    "targets": list(p.targets),
                    "value_limit": p.value_limit,
                    "registers": p.registers,
                    "program": prog,
                },
                separators=(",", ":"),
            )
        )
    proc = subprocess.run(
        [str(VDAG_SA_V2_BINARY_PATH), "--test-roundtrip", "--seed", str(seed)],
        input="\n".join(lines) + "\n",
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=_build_subprocess_env(),
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"Roundtrip v2 failed: {proc.stderr}"
    return [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]


class TestTwoStageR1Mitm:
    def test_two_stage_r1_mitm_50bit_dir_a_q_in_r1_op_v_and_rem_in_r1(self) -> None:
        """Two-Stage M in R1 MITM (Direction A): 50-bit T = q * M + rem with q in R1 op V, rem in R1.

        Starting values include medium ~13-bit anchors so:
          - M = sv[0] * sv[1] (~25 bits, in R1)
          - q = sv[2] * sv[3] + sv[4] (~25 bits, in R1 op V, 2 ops!)
          - rem = sv[5] * sv[6] (~20 bits, in R1, 1 op, < M)
          - T = q * M + rem (~50 bits!) -> exact 6-op synthesis on D_base!
        Input program uses a bloated binary chain (>= 60 ops). Move 1 alone must discover the
        6-op Two-Stage MITM solution and pass src/verifier.py!
        """
        sv = (5003, 6007, 4001, 7001, 1009, 307, 613)
        m_val = sv[0] * sv[1]               # 30,053,021 (~25 bits)
        q_val = sv[2] * sv[3] + sv[4]       # 28,012,010 (~25 bits)
        rem_val = sv[5] * sv[6]             # 188,191    (~18 bits, < M)
        t_val = q_val * m_val + rem_val     # 841,845,519,708,401 (~50 bits!)
        assert 49 <= t_val.bit_length() <= 51

        prog: list[list[object]] = []
        prog.append(["/", 0, 0, 47])  # reg 47 = 1
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=46)
        assert len(prog) >= 60

        puzzle = _make_puzzle("v2_mitm_50bit_dir_a", sv, (t_val,), value_limit=t_val + 1000)
        assert verify_program(puzzle, prog).valid

        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="vdag_sa_v2",
            sa_iters=10,
            rounds=1,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-move2", "--no-move3", "--no-move4", "--no-move5", "--no-move6"),
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) <= 6, (
            f"Expected Two-Stage MITM (Dir A) 50-bit target in <=6 ops, got {len(opt)}: {opt}"
        )

    def test_two_stage_r1_mitm_dir_b_q_in_r1_and_rem_in_r1_op_v(self) -> None:
        """Direction B (q in R1, rem in R1 op V): T = q * M - rem2 (and floor + rem) in 6 ops.

        Here rem2 = (sv[4] * sv[5]) + sv[6] is strictly 2 ops (NOT in V U R1), so Direction A
        cannot fire on rem2; Direction B hits q in R1 and probes rem2 in R1 op V!
        """
        sv = (5009, 6011, 3001, 4003, 211, 317, 97)
        m_val = sv[0] * sv[1]                # 30,109,099 (~25 bits)
        q_val = sv[2] * sv[3]                # 12,013,003 (~24 bits)
        rem2_val = sv[4] * sv[5] + sv[6]     # 66,984     (~17 bits, in R1 op V, NOT in V U R1)
        t_val = q_val * m_val - rem2_val     # 361,700,692,431,313 (~49 bits!)
        assert t_val.bit_length() >= 48

        prog: list[list[object]] = []
        prog.append(["/", 0, 0, 47])  # reg 47 = 1
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=46)
        assert len(prog) >= 60

        puzzle = _make_puzzle(
            "v2_mitm_dir_b_ceil",
            sv,
            (t_val,),
            value_limit=q_val * m_val + 1000,  # allows T + rem2 == q * M <= vl
        )
        assert verify_program(puzzle, prog).valid

        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="vdag_sa_v2",
            sa_iters=10,
            rounds=1,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-move2", "--no-move3", "--no-move4", "--no-move5", "--no-move6"),
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) <= 6, (
            f"Expected Direction B (q in R1, rem in R1 op V) in <=6 ops, got {len(opt)}: {opt}"
        )

    def test_two_stage_r1_mitm_exact_division_pre_transform(self) -> None:
        """Exact-Division Pre-Transform: T * d = q * M + rem <= vl (d in V_avail).

        Choose d = 7 in sv, M = sv[1]*sv[2] in R1, q = sv[3]*sv[4] in R1, rem = sv[5]*sv[6] in R1
        such that X = q * M + rem is divisible by 7 and T = X // 7 (~46 bits).
        Exact synthesis: M (1) + q (1) + q*M (1) + rem (1) + X (1) + T=X/7 (1) = 6 ops!
        """
        d = 7
        # Pick primes so (q * M + rem) % 7 == 0:
        # 5003 % 7 == 5, 6007 % 7 == 1 => M % 7 == 5
        # 4001 % 7 == 4, 7001 % 7 == 1 => q % 7 == 4 => (q*M) % 7 == 20 % 7 == 6
        # Need rem % 7 == 1: 307 % 7 == 6, 615 -> use 601 % 7 == 6 => 6*6 = 36 % 7 == 1!
        sv = (d, 5003, 6007, 4001, 7001, 307, 601)
        m_val = sv[1] * sv[2]
        q_val = sv[3] * sv[4]
        rem_val = sv[5] * sv[6]
        x_val = q_val * m_val + rem_val
        assert x_val % d == 0
        t_val = x_val // d
        assert t_val.bit_length() >= 45

        prog: list[list[object]] = []
        prog.append(["/", 0, 0, 47])  # reg 47 = 1
        _append_binary_chain(prog, t_val, reg_one=47, reg_acc=46)
        assert len(prog) >= 55

        puzzle = _make_puzzle(
            "v2_mitm_exact_div",
            sv,
            (t_val,),
            value_limit=x_val + 1000,  # T * 7 = X <= vl!
        )
        assert verify_program(puzzle, prog).valid

        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="vdag_sa_v2",
            sa_iters=10,
            rounds=1,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-move2", "--no-move3", "--no-move4", "--no-move5", "--no-move6"),
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) <= 6, (
            f"Expected Exact-Division Pre-Transform T*7 = q*M + rem in <=6 ops, got {len(opt)}: {opt}"
        )


class TestV2StructuralMovesAndGating:
    def test_move4_two_for_one_internal_node_replacement(self) -> None:
        """Move 4 (2-for-1 Internal Node Replacement): two separate non-target nodes (u, v)
        feeding T1 and T2 are merged into a single replacement hub w in R1(D_base)!

        sv = (101, 103, 7, 11, 13)
        Single shared hub w = 101 * 103 = 10,403 (1 op, in R1(D_base)!)
        T1 = w + 11 = 10,414 (1 op from w)
        T2 = w - 13 = 10,390 (1 op from w)
        Optimal = 3 ops!
        Input builds T1 and T2 via TWO separate bloated non-target intermediates (u, v) = 6 ops:
          u1 = 101 * 103 = 10403? No, keep u != v != w so CSE doesn't trivialize it!
          u  = 101 * 7 = 707? Better:
          Use sv = (101, 103, 7, 11, 13, 19):
          Optimal w = 101 * 103 = 10,403 (1 op)
          T1 = w + 7 = 10,410  |  T2 = w + 19 = 10,422 -> 3 ops total!
          Suboptimal input uses TWO distinct non-target internal nodes u and v:
            u = 103 + 7 = 110 -> u2 = 101 * 110 = 11110 -> T1 = 11110 - 700? Keep clean:
            Build u = 101 * 103 + 11? No, u = 10403 + 11 = 10414 is 2 ops.
            Even cleaner:
            sv = (100, 103, 7, 11, 13, 19)
            w = 100 * 103 = 10,300 (1 op in R1)
            T1 = 10,300 + 7  = 10,307 (total 3 ops via w!)
            T2 = 10,300 + 19 = 10,319
            Suboptimal input (4 ops, using TWO non-target nodes u != v):
              a = 103 + 7 = 110 ... wait 100*103 = 10300.
              Let sv = (100, 103, 3, 7, 11, 13):
              w = 100 * 103 = 10,300 (1 op!)
              T1 = 10,300 + 300 = 10,600? Better:
              u = 103 + 3 = 106 (non-target) -> T1 = 100 * 106 = 10,600  (2 ops)
              v = 103 + 7 = 110 (non-target) -> T2 = 100 * 110 = 11,000  (2 ops)
              Wait: via w = 100*103 = 10300, T1 needs +300 (not 1 op).
              Instead make T1 = 10,400 = (103 + 1)*100 and T2 = 10,200 = (103 - 1)*100!
              Wait: if 1 is NOT in sv, u = 103 + 1 takes 2 ops!
              Even cleaner:
              sv = (100, 103, 1, 1000) -> NO! Make w = 100 * 103 = 10,300 (1 op),
              and sv = (100, 103, 101, 105, 200):
              - Suboptimal input (4 ops via 2 distinct non-target internal nodes u, v):
                  u = 101 * 100 = 10,100 (non-target!) -> T1 = u + 200 = 10,300? No, T1 = u + 100 = 10,200!
                  v = 105 * 100 = 10,500 (non-target!) -> T2 = v - 100 = 10,400!
                Check via SINGLE hub w = 103 * 100 = 10,300 (1 op in R1(D_base)!):
                  T1 = w - 100 = 10,200 (1 op!)
                  T2 = w + 100 = 10,400 (1 op!)
                Total = 3 ops (strictly < 4 ops!), and NEITHER T1 nor T2 can improve alone in Move 1
                (each has excl_cost = 2, and alone T1=10200 needs 2 ops, T2=10400 needs 2 ops)!
                ONLY replacing the pair (u, v) with the single hub w = 10,300 drops 4 -> 3 ops!
        """
        sv = (100, 103, 101, 105)
        t1 = 10200
        t2 = 10400
        # 4-op valid program with two distinct non-target internal nodes u=10100, v=10500
        prog = [
            ["*", 2, 0, 10],   # u = 101 * 100 = 10,100 (non-target)
            ["+", 10, 0, 11],  # T1 = 10,100 + 100 = 10,200
            ["*", 3, 0, 12],   # v = 105 * 100 = 10,500 (non-target)
            ["-", 12, 0, 13],  # T2 = 10,500 - 100 = 10,400
        ]
        puzzle = _make_puzzle("v2_move4_2for1", sv, (t1, t2), value_limit=50000)
        assert verify_program(puzzle, prog).valid

        # Isolate Move 4 ONLY!
        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="vdag_sa_v2",
            sa_iters=15,
            rounds=1,
            time_per_puzzle=4.0,
            seed=42,
            extra_args=("--no-move1", "--no-move2", "--no-move3", "--no-move5", "--no-move6"),
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) == 3, f"Expected Move 4 2-for-1 merge 4 -> 3 ops, got {len(opt)}: {opt}"

    def test_move2_expanded_shared_backbone_11_targets(self) -> None:
        """Move 2 (Expanded Shared-Backbone Cone Ruin <= 14 targets): unfreezes a bloated node
        feeding 11 targets (> v1's cap of 8!).

        sv = (3, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43) -> 12 starting values (regs 0..11)
        Bloated root node u = 32 built in 6 ops (1, 2, 4, 8, 16, 32), while 3*7+11 = 32 is 2 ops!
        11 distinct targets: T_k = 32 * sv[k+1] for k=0..10 (wait: all 11 depend on u=32, so
        aff(u) == 11 > 8!).
        Isolating Move 2 ONLY must unfreeze the 11-target backbone and cut 17 -> <= 13 ops!
        """
        sv = (3, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43)
        prog: list[list[object]] = [
            ["/", 0, 0, 20],   # 1
            ["+", 20, 20, 21], # 2
            ["+", 21, 21, 22], # 4
            ["+", 22, 22, 23], # 8
            ["+", 23, 23, 24], # 16
            ["+", 24, 24, 25], # u = 32 (6 ops, feeds 11 targets!)
        ]
        targets = []
        for idx in range(1, 12):  # 11 targets!
            prog.append(["*", 25, idx, 26 + idx])
            targets.append(32 * sv[idx])
        assert len(targets) == 11
        assert len(prog) == 17

        puzzle = _make_puzzle("v2_move2_11_targets", sv, tuple(targets), value_limit=10000)
        assert verify_program(puzzle, prog).valid

        # Isolate Move 2 ONLY!
        opt = optimize_programs(
            [puzzle],
            [prog],
            engine="vdag_sa_v2",
            sa_iters=15,
            rounds=1,
            time_per_puzzle=5.0,
            seed=42,
            extra_args=("--no-move1", "--no-move3", "--no-move4", "--no-move5", "--no-move6"),
        )[0]
        res = verify_program(puzzle, opt)
        assert res.valid, res.error
        assert len(opt) <= 13, (
            f"Expected Move 2 expanded 11-target backbone ruin 17 -> <=13 ops, got {len(opt)}: {opt}"
        )

    def test_two_stage_scheduler_gating_fast_path_and_spill_fallback(self) -> None:
        """Verify 2-Stage Scheduler Gating:
        1) Normal practice DAGs hit Stage 1 fast 0-spill path (`used_fast_path == True`, `used_spill == False`).
        2) High-pressure >R-live DAG falls back to Stage 2 spill/recompute (`used_fast_path == False`, `used_spill == True`)
           and still produces a 100% src/verifier.py-valid program!
        """
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        p_norm = practice["practice_0001"]
        base = BaselineSolver()
        prog_norm = base.solve(p_norm)

        # Build a valid 6-register puzzle whose deduped Value-DAG forces > 6 simultaneously live
        # values if all leaves must remain live together:
        # Actually construct a valid 8-register program that computes a complete binary tree of
        # depth 4 (needs Ershov weight 5) + 5 starting values live across -> let's use registers=6
        # where 4 starting values are used at the very end AND 5 intermediates are simultaneously live!
        # Even cleaner: build a 48-register wide-live DAG or 6-register DAG:
        # In a 6-register machine with sv = (3, 5):
        # Compute 8 distinct values v0..v7 in regs 2..5 (reusing regs by recomputing), then sum them!
        # Wait: once lifted with dedup=true, if 7 distinct nodes are ALL used in pairs after being
        # created, let's construct a binary tree of Ershov weight 5 on a 4-register machine (registers=4)!
        # A full binary tree of 16 distinct leaves? With sv=(2, 3), a full balanced tree of 8 leaves
        # with distinct leaf values requires Ershov weight 4; if sv[0]=2 is ALSO needed at the root,
        # peak live >= 5 > 4 registers -> Stage 1 MUST fail and Stage 2 Spill/Recompute MUST succeed!
        sv_sp = (2, 3)
        # Valid 4-register program that builds 4 distinct values a,b,c,d and combines them with sv[0], sv[1]
        # Wait: let's build 10 distinct values and combine them in a way that requires > 4 live regs in dedup DAG:
        # On registers=5, sv=(2, 3):
        #   a = 2+3 = 5, b = 5+2 = 7, c = 7+3 = 10, d = 10+2 = 12, e = 12+3 = 15, f = 15+2 = 17
        #   Now targets require: t1 = a*f, t2 = b*e, t3 = c*d, t4 = a*e, t5 = b*d, t6 = c*f!
        #   Look at that bipartite graph between {a,b,c} and {d,e,f} + sv={2,3} pinned:
        #   Every node in {a,b,c,d,e,f} has fanout >= 2 across interlocking pairs, so >= 6 nodes
        #   must stay live simultaneously in the deduped DAG! On a 5-register machine, peak_live >= 6 > 5!
        #   Yet we can easily write a valid 5-register input program by recomputing a,b,c,d,e,f as needed!
        #   Let's verify: regs 0=2, 1=3 (pinned!). Regs 2, 3, 4 are scratch (only 3 scratch regs!).
        #   We can compute each target t_k using scratch regs 2, 3, 4 by building its two factors!
        def emit_val_into(p_list: list[list[object]], steps: list[int], dst: int) -> None:
            # steps: sequence of 0 (+2) or 1 (+3) starting from 2+3=5
            p_list.append(["+", 0, 1, dst])  # 5
            for s in steps:
                p_list.append(["+", dst, s, dst])

        # Values:
        #   a=5  ([])       b=7  ([0])        c=10 ([0,1])
        #   d=12 ([0,1,0])  e=15 ([0,1,0,1])  f=17 ([0,1,0,1,0])
        recipes = {
            "a": (5, []),
            "b": (7, [0]),
            "c": (10, [0, 1]),
            "d": (12, [0, 1, 0]),
            "e": (15, [0, 1, 0, 1]),
            "f": (17, [0, 1, 0, 1, 0]),
        }
        pairs = [("a", "f"), ("b", "e"), ("c", "d"), ("a", "e"), ("b", "d"), ("c", "f"), ("a", "d"), ("b", "f")]
        prog_spill: list[list[object]] = []
        spill_targets: list[int] = []
        for k1, k2 in pairs:
            v1, s1 = recipes[k1]
            v2, s2 = recipes[k2]
            emit_val_into(prog_spill, s1, 2)
            emit_val_into(prog_spill, s2, 3)
            prog_spill.append(["*", 2, 3, 4])
            spill_targets.append(v1 * v2)

        p_spill = _make_puzzle(
            "v2_spill_gate_5reg",
            sv_sp,
            tuple(sorted(set(spill_targets))),
            value_limit=1000,
            registers=5,
        )
        assert verify_program(p_spill, prog_spill).valid

        recs = _run_roundtrip_v2([p_norm, p_spill], [prog_norm, prog_spill], seed=42)
        assert len(recs) == 2

        # 1. Normal DAG hits Stage 1 0-spill fast path
        r0 = recs[0]
        assert r0["valid"] is True
        assert r0["used_fast_path"] is True
        assert r0["used_spill"] is False
        assert verify_program(p_norm, r0["program"]).valid

        # 2. High-pressure 5-register DAG triggers Stage 2 spill/recompute fallback cleanly
        r1 = recs[1]
        assert r1["valid"] is True
        assert r1["used_fast_path"] is False
        assert r1["used_spill"] is True
        assert int(r1["peak_live"]) > 5
        assert verify_program(p_spill, r1["program"]).valid


class TestV2ReproMonotonicityEdgeCasesAndCli:
    def test_seed_reproducibility_and_strict_monotonicity(self) -> None:
        """Identical --seed yields bit-for-bit identical output; output length <= input_len."""
        puzzles = [
            _make_puzzle(
                "v2_repro_1",
                (3, 5, 11),
                (1003, 1019, 2027, 3041, 5059, 7079),
                value_limit=100000,
            ),
            _make_puzzle(
                "v2_repro_2",
                (2, 7, 13, 19),
                (5003, 10007, 15013, 25031, 40063),
                value_limit=200000,
            ),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]

        run_a = optimize_programs(
            puzzles,
            in_progs,
            engine="vdag_sa_v2",
            sa_iters=50,
            beam_w=350,
            time_per_puzzle=15.0,
            seed=777,
        )
        run_b = optimize_programs(
            puzzles,
            in_progs,
            engine="vdag_sa_v2",
            sa_iters=50,
            beam_w=350,
            time_per_puzzle=15.0,
            seed=777,
        )
        assert run_a == run_b, "Same --seed must produce bit-for-bit identical output!"
        for p, old_p, new_p in zip(puzzles, in_progs, run_a):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) < len(old_p), f"Expected strict improvement on {p.id}"

        # Real practice monotonicity check
        practice = load_puzzles_dict(DATA_DIR / "practice_puzzles.csv")
        real_p = [practice["practice_0001"], practice["practice_0004"]]
        vdag_sa_v1 = REPO_ROOT / "runs/20261218_024355_cpp_vdag_sa/submission.csv"
        if vdag_sa_v1.exists():
            sub_map = load_submission_csv(vdag_sa_v1)
            real_in = [json.loads(sub_map[p.id]) for p in real_p]
        else:
            real_in = [base.solve(p) for p in real_p]

        opt = optimize_programs(
            real_p, real_in, engine="vdag_sa_v2", sa_iters=60, time_per_puzzle=3.0, seed=42
        )
        for p, old_p, new_p in zip(real_p, real_in, opt):
            r = verify_program(p, new_p)
            assert r.valid and len(new_p) <= len(old_p)

    def test_edge_cases_and_60bit_semiprime_non_stall(self) -> None:
        """Edge cases: value_limit==max(targets), missing 1, 1-target, already-covered, 4-reg, 60-bit semiprime."""
        p1 = 900_000_041
        p2 = 950_000_023
        semi60 = p1 * p2

        puzzles = [
            _make_puzzle("v2_vl_eq_max", (5, 11), (12345, 98765, 999983), value_limit=999983),
            _make_puzzle("v2_missing_one_single", (7,), (1,), value_limit=7),
            _make_puzzle("v2_missing_one_multi", (13, 29), (1, 100, 10007), value_limit=10007),
            _make_puzzle("v2_single_target", (3, 11), (123456789,), value_limit=123456789),
            _make_puzzle("v2_already_covered", (4, 15, 27), (4, 27), value_limit=27),
            _make_puzzle("v2_small_regs_4", (5,), (1, 7, 19), value_limit=20, registers=4),
            _make_puzzle("v2_60bit_semiprime", (3, 7, 11, 19), (semi60,), value_limit=semi60),
        ]
        base = BaselineSolver()
        in_progs = [base.solve(p) for p in puzzles]
        in_progs[4] = [["+", 0, 1, 3]]
        for p, prog in zip(puzzles, in_progs):
            assert verify_program(p, prog).valid

        t0 = time.perf_counter()
        opt_progs = optimize_programs(
            puzzles,
            in_progs,
            engine="vdag_sa_v2",
            sa_iters=40,
            time_per_puzzle=2.0,
            seed=42,
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 15.0, f"vdag_sa_v2 stalled on edge cases / 60-bit semiprime ({elapsed:.2f}s)"

        for p, old_p, new_p in zip(puzzles, in_progs, opt_progs):
            res = verify_program(p, new_p)
            assert res.valid, f"{p.id} invalid: {res.error}"
            assert len(new_p) <= len(old_p), f"{p.id} grew: {len(old_p)} -> {len(new_p)}"
        assert opt_progs[4] == []

    def test_cli_engine_vdag_sa_v2_seed_and_history_logging(self, tmp_path: Path) -> None:
        """Verify optimize_sub.py CLI --engine vdag_sa_v2 --sa-iters --seed and history.jsonl logging."""
        practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")[:4]
        puzzles_csv = tmp_path / "mini_puzzles.csv"
        with puzzles_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "starting_values", "targets", "value_limit", "registers", "family"])
            for p in practice:
                w.writerow([
                    p.id,
                    json.dumps(list(p.starting_values)),
                    json.dumps(list(p.targets)),
                    p.value_limit,
                    p.registers,
                    p.family or "",
                ])

        base = BaselineSolver()
        base_rows = [(p.id, base.solve(p)) for p in practice]
        input_csv = tmp_path / "input_sub.csv"
        best_csv = tmp_path / "best_merged.csv"
        _write_sub_csv(input_csv, base_rows)
        _write_sub_csv(best_csv, base_rows)

        runs_dir = tmp_path / "runs"
        out_csv = tmp_path / "out_sub.csv"

        rc = optimize_sub_main([
            "--input", str(input_csv),
            "--puzzles", str(puzzles_csv),
            "--engine", "vdag_sa_v2",
            "--sa-iters", "40",
            "--seed", "91",
            "--time-per-puzzle", "3.0",
            "--top-k", "2",
            "--out", str(out_csv),
            "--runs-dir", str(runs_dir),
            "--best", str(best_csv),
            "--merge",
        ])
        assert rc == 0

        rep_out = verify_submission_csv(puzzles_csv, out_csv)
        rep_best = verify_submission_csv(puzzles_csv, best_csv)
        rep_in = verify_submission_csv(puzzles_csv, input_csv)
        assert rep_out.valid
        assert rep_best.valid
        assert rep_out.total_instructions < rep_in.total_instructions
        assert rep_best.total_instructions == rep_out.total_instructions

        history_path = runs_dir / "history.jsonl"
        assert history_path.exists()
        lines = [json.loads(ln) for ln in history_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 1
        assert lines[0]["solver"] == "cpp_vdag_sa_v2"
        assert lines[0]["seed"] == 91
        assert lines[0]["params"]["engine"] == "vdag_sa_v2"
        assert lines[0]["params"]["sa_iters"] == 40
        assert "per_family" in lines[0]
