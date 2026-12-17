"""Exploratory data analysis for Santa 2026 practice and scored puzzles."""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.solvers.baseline import BaselineSolver  # noqa: E402
from src.verifier import Puzzle, load_puzzles, verify_program  # noqa: E402


def _build_smooth_checker(max_prime: int = 1000) -> tuple[set[int], int]:
    """Return (prime_set, primorial) for primes <= max_prime."""
    sieve = [True] * (max_prime + 1)
    sieve[0] = False
    if max_prime >= 1:
        sieve[1] = False
    primes: list[int] = []
    for p in range(2, max_prime + 1):
        if sieve[p]:
            primes.append(p)
            for mult in range(p * p, max_prime + 1, p):
                sieve[mult] = False
    return set(primes), math.prod(primes)


PRIME_SET_1000, PRIMORIAL_1000 = _build_smooth_checker(1000)


def is_1000_smooth(n: int) -> bool:
    """Return True if all prime factors of positive integer n are <= 1000."""
    if n <= 1:
        return n == 1
    while True:
        g = math.gcd(n, PRIMORIAL_1000)
        if g == 1:
            return n == 1
        n //= g


def is_composite_1000_smooth(n: int) -> bool:
    """Return True if n = a * b for 1000-smooth integers a, b > 1."""
    if n < 4 or not is_1000_smooth(n):
        return False
    return n > 1000 or n not in PRIME_SET_1000


def is_smooth_product_offset(t: int, max_c: int = 64) -> bool:
    """Return True if t = a * b + c for 1000-smooth a, b > 1 and |c| <= max_c."""
    for c in range(-max_c, max_c + 1):
        if is_composite_1000_smooth(t + c):
            return True
    return False


def format_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    alignments: Sequence[str],
) -> str:
    """Render a compact, aligned ASCII table."""
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            if len(cell) > widths[idx]:
                widths[idx] = len(cell)

    def _fmt_row(cells: Sequence[str]) -> str:
        parts: list[str] = []
        for idx, cell in enumerate(cells):
            w = widths[idx]
            parts.append(cell.ljust(w) if alignments[idx] == "l" else cell.rjust(w))
        return "  ".join(parts)

    sep = "  ".join("-" * w for w in widths)
    lines = [_fmt_row(headers), sep]
    lines.extend(_fmt_row(row) for row in rows)
    return "\n".join(lines)


def evaluate_baseline(puzzles: Sequence[Puzzle]) -> dict[str, int]:
    """Solve all puzzles with BaselineSolver, verify every program, and return costs."""
    solver = BaselineSolver()
    costs: dict[str, int] = {}
    for puzzle in puzzles:
        prog = solver.solve(puzzle)
        res = verify_program(puzzle, prog)
        if not res.valid:
            raise RuntimeError(f"Baseline produced invalid program for {puzzle.id}: {res.error}")
        costs[puzzle.id] = res.instruction_count
    return costs


def _quantile(sorted_vals: Sequence[float | int], q: float) -> float:
    """Compute linear-interpolated quantile q in [0, 1] on a non-empty sorted sequence."""
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _summarize_group(
    puzzles: Sequence[Puzzle],
    costs: dict[str, int],
) -> tuple[int, int, float, int, float, float, int]:
    """Return (count, total_cost, mean_cost, total_lb, agg_ratio, mean_ratio, total_gap)."""
    n = len(puzzles)
    total_cost = sum(costs[p.id] for p in puzzles)
    total_lb = 0
    ratios: list[float] = []
    for p in puzzles:
        if p.lower_bound is None or p.lower_bound <= 0:
            raise ValueError(f"Puzzle {p.id} has invalid lower_bound={p.lower_bound!r}")
        total_lb += p.lower_bound
        ratios.append(costs[p.id] / p.lower_bound)
    mean_cost = total_cost / n
    agg_ratio = total_cost / total_lb
    mean_ratio = statistics.mean(ratios)
    total_gap = total_cost - total_lb
    return n, total_cost, mean_cost, total_lb, agg_ratio, mean_ratio, total_gap


def _print_grouped_baseline(
    title: str,
    groups: Sequence[tuple[tuple[str, ...], Sequence[Puzzle]]],
    key_headers: Sequence[str],
    all_puzzles: Sequence[Puzzle],
    costs: dict[str, int],
) -> None:
    print(f"\n=== {title} ===")
    headers = [
        *key_headers,
        "puzzles",
        "total_cost",
        "mean_cost",
        "total_lb",
        "cost/lb",
        "mean(c/lb)",
        "total_gap",
    ]
    alignments = ["l"] * len(key_headers) + ["r"] * 7
    rows: list[list[str]] = []

    def _row(labels: Sequence[str], plist: Sequence[Puzzle]) -> list[str]:
        n, tot_c, mean_c, tot_lb, agg_r, mean_r, gap = _summarize_group(plist, costs)
        return [
            *labels,
            f"{n:,}",
            f"{tot_c:,}",
            f"{mean_c:.2f}",
            f"{tot_lb:,}",
            f"{agg_r:.2f}x",
            f"{mean_r:.2f}x",
            f"{gap:,}",
        ]

    for labels, plist in groups:
        rows.append(_row(labels, plist))
    rows.append(_row(("TOTAL", *([""] * (len(key_headers) - 1))), all_puzzles))
    print(format_table(headers, rows, alignments))


def report_practice_baseline(puzzles: Sequence[Puzzle], costs: dict[str, int]) -> None:
    """Print practice baseline vs lower_bound grouped by family, design_tier, and both."""
    by_family: dict[str, list[Puzzle]] = defaultdict(list)
    by_tier: dict[str, list[Puzzle]] = defaultdict(list)
    by_pair: dict[tuple[str, str], list[Puzzle]] = defaultdict(list)

    for p in puzzles:
        fam = p.family or "<missing>"
        tier = p.design_tier or "<missing>"
        by_family[fam].append(p)
        by_tier[tier].append(p)
        by_pair[(fam, tier)].append(p)

    fam_groups = [((k,), by_family[k]) for k in sorted(by_family)]
    _print_grouped_baseline(
        "1A. Practice Baseline vs Lower Bound by Family (200/200 valid)",
        fam_groups,
        ["family"],
        puzzles,
        costs,
    )

    tier_order = {"easy": 0, "medium": 1, "hard": 2}
    tier_groups = [
        ((k,), by_tier[k]) for k in sorted(by_tier, key=lambda t: (tier_order.get(t, 99), t))
    ]
    _print_grouped_baseline(
        "1B. Practice Baseline vs Lower Bound by Design Tier",
        tier_groups,
        ["design_tier"],
        puzzles,
        costs,
    )

    pair_groups = [
        ((fam, tier), plist)
        for (fam, tier), plist in sorted(
            by_pair.items(),
            key=lambda kv: (kv[0][0], tier_order.get(kv[0][1], 99), kv[0][1]),
        )
    ]
    _print_grouped_baseline(
        "1C. Practice Baseline vs Lower Bound by (Family, Design Tier)",
        pair_groups,
        ["family", "design_tier"],
        puzzles,
        costs,
    )


def report_distributions(
    datasets: Sequence[tuple[str, Sequence[Puzzle], dict[str, int]]],
) -> None:
    """Print distributions of target count, max bit-length, missing 1, and tight bounds."""
    print("\n=== 2. Dataset Distributions & Bound/Starting-Value Summary ===")
    summary_headers = [
        "dataset",
        "puzzles",
        "valid",
        "total_cost",
        "mean_cost",
        "missing_1",
        "tight_limit(<2*max)",
        "min_lim/max",
        "med_lim/max",
    ]
    summary_align = ["l"] + ["r"] * 8
    summary_rows: list[list[str]] = []

    dist_headers = ["dataset", "metric", "min", "p25", "median", "mean", "p75", "p90", "max"]
    dist_align = ["l", "l"] + ["r"] * 7
    dist_rows: list[list[str]] = []

    for name, puzzles, costs in datasets:
        n = len(puzzles)
        tot_cost = sum(costs[p.id] for p in puzzles)
        missing_one = sum(1 for p in puzzles if 1 not in p.starting_values)

        target_counts = sorted(len(p.targets) for p in puzzles)
        max_bits = sorted(max(t.bit_length() for t in p.targets) for p in puzzles)
        ratios = sorted(p.value_limit / max(p.targets) for p in puzzles)
        tight_count = sum(1 for p in puzzles if p.value_limit < 2 * max(p.targets))

        summary_rows.append(
            [
                name,
                f"{n:,}",
                f"{n}/{n}",
                f"{tot_cost:,}",
                f"{tot_cost / n:.2f}",
                f"{missing_one} ({100.0 * missing_one / n:.1f}%)",
                f"{tight_count} ({100.0 * tight_count / n:.1f}%)",
                f"{ratios[0]:.3f}",
                f"{_quantile(ratios, 0.50):.2f}",
            ]
        )

        for metric_name, vals in (("target_count", target_counts), ("max_bit_len", max_bits)):
            dist_rows.append(
                [
                    name,
                    metric_name,
                    f"{vals[0]}",
                    f"{_quantile(vals, 0.25):.1f}",
                    f"{_quantile(vals, 0.50):.1f}",
                    f"{statistics.mean(vals):.2f}",
                    f"{_quantile(vals, 0.75):.1f}",
                    f"{_quantile(vals, 0.90):.1f}",
                    f"{vals[-1]}",
                ]
            )

    print(format_table(summary_headers, summary_rows, summary_align))
    print()
    print(format_table(dist_headers, dist_rows, dist_align))


def _analyze_target_structure(
    puzzles: Sequence[Puzzle],
) -> tuple[int, int, int, int]:
    """Return (total_targets, smooth_count, near_prod_count, either_count)."""
    total = 0
    smooth = 0
    near_prod = 0
    either = 0
    for p in puzzles:
        for t in p.targets:
            total += 1
            s = is_1000_smooth(t)
            np = is_smooth_product_offset(t, max_c=64)
            if s:
                smooth += 1
            if np:
                near_prod += 1
            if s or np:
                either += 1
    return total, smooth, near_prod, either


def report_target_structure(
    datasets: Sequence[tuple[str, Sequence[Puzzle]]],
    practice_puzzles: Sequence[Puzzle],
) -> None:
    """Print 1000-smooth and a*b +- c (|c|<=64) target structure statistics."""
    print("\n=== 3. Target Arithmetic Structure (1000-Smooth & Smooth Product +- 64) ===")
    headers = [
        "dataset_or_family",
        "targets",
        "1000-smooth",
        "a*b+-c (|c|<=64)",
        "smooth_or_a*b+-c",
    ]
    align = ["l"] + ["r"] * 4
    rows: list[list[str]] = []

    def _fmt(count: int, total: int) -> str:
        return f"{count:,} ({100.0 * count / total:.1f}%)"

    for name, puzzles in datasets:
        tot, sm, np, both = _analyze_target_structure(puzzles)
        rows.append([name, f"{tot:,}", _fmt(sm, tot), _fmt(np, tot), _fmt(both, tot)])

    by_fam: dict[str, list[Puzzle]] = defaultdict(list)
    for p in practice_puzzles:
        by_fam[p.family or "<missing>"].append(p)
    for fam in sorted(by_fam):
        tot, sm, np, both = _analyze_target_structure(by_fam[fam])
        rows.append([f"  practice:{fam}", f"{tot:,}", _fmt(sm, tot), _fmt(np, tot), _fmt(both, tot)])

    print(format_table(headers, rows, align))
    print(
        "Note: a, b > 1 are restricted to 1000-smooth factors (unrestricted integers "
        "trivially satisfy 2*floor(T/2) + (T%2) for 100% of targets)."
    )


def _analyze_sharing(
    puzzles: Sequence[Puzzle],
) -> tuple[int, int, int, int, int, int, float]:
    """Compute pairwise sharing metrics across puzzles."""
    total_pairs = 0
    gcd_pairs = 0
    diff_pairs = 0
    either_pairs = 0
    puzzles_multi = 0
    puzzles_with_share = 0
    per_puzzle_fracs: list[float] = []

    for p in puzzles:
        ts = p.targets
        k = len(ts)
        if k < 2:
            continue
        puzzles_multi += 1
        p_pairs = k * (k - 1) // 2
        p_either = 0
        for i in range(k):
            ti = ts[i]
            for j in range(i + 1, k):
                tj = ts[j]
                total_pairs += 1
                g_hit = math.gcd(ti, tj) > 1000
                d_hit = abs(ti - tj) <= 1000
                if g_hit:
                    gcd_pairs += 1
                if d_hit:
                    diff_pairs += 1
                if g_hit or d_hit:
                    either_pairs += 1
                    p_either += 1
        if p_either > 0:
            puzzles_with_share += 1
        per_puzzle_fracs.append(p_either / p_pairs)

    mean_puz_frac = statistics.mean(per_puzzle_fracs) if per_puzzle_fracs else 0.0
    return (
        total_pairs,
        gcd_pairs,
        diff_pairs,
        either_pairs,
        puzzles_multi,
        puzzles_with_share,
        mean_puz_frac,
    )


def report_inter_target_sharing(
    datasets: Sequence[tuple[str, Sequence[Puzzle]]],
    practice_puzzles: Sequence[Puzzle],
) -> None:
    """Print inter-target gcd(>1000) and difference(<=1000) sharing metrics."""
    print("\n=== 4. Inter-Target Sharing Within Puzzles ===")
    headers = [
        "dataset_or_family",
        "pairs",
        "gcd>1000",
        "|Ti-Tj|<=1000",
        "either_pair",
        "puzzles_w/_share",
        "mean_puz_frac",
    ]
    align = ["l"] + ["r"] * 6
    rows: list[list[str]] = []

    def _add_row(label: str, puzzles: Sequence[Puzzle]) -> None:
        tot_p, gcd_p, diff_p, eith_p, p_multi, p_share, mean_f = _analyze_sharing(puzzles)
        denom = tot_p if tot_p > 0 else 1
        rows.append(
            [
                label,
                f"{tot_p:,}",
                f"{gcd_p:,} ({100.0 * gcd_p / denom:.2f}%)",
                f"{diff_p:,} ({100.0 * diff_p / denom:.2f}%)",
                f"{eith_p:,} ({100.0 * eith_p / denom:.2f}%)",
                f"{p_share}/{p_multi} ({100.0 * p_share / max(1, p_multi):.1f}%)",
                f"{100.0 * mean_f:.2f}%",
            ]
        )

    for name, puzzles in datasets:
        _add_row(name, puzzles)

    by_fam: dict[str, list[Puzzle]] = defaultdict(list)
    for p in practice_puzzles:
        by_fam[p.family or "<missing>"].append(p)
    for fam in sorted(by_fam):
        _add_row(f"  practice:{fam}", by_fam[fam])

    print(format_table(headers, rows, align))


def report_top_k_puzzles(
    puzzles: Sequence[Puzzle],
    costs: dict[str, int],
    top_k: int,
) -> None:
    """Print the top-K highest-cost puzzles on puzzles.csv."""
    print(f"\n=== 5. Top {top_k} Highest-Cost Puzzles on puzzles.csv ===")
    ranked = sorted(puzzles, key=lambda p: (-costs[p.id], p.id))[:top_k]
    headers = ["rank", "id", "targets", "max_bits", "baseline_cost"]
    align = ["r", "l", "r", "r", "r"]
    rows = [
        [
            str(idx),
            p.id,
            str(len(p.targets)),
            str(max(t.bit_length() for t in p.targets)),
            f"{costs[p.id]:,}",
        ]
        for idx, p in enumerate(ranked, start=1)
    ]
    print(format_table(headers, rows, align))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run EDA on Santa 2026 practice and scored puzzle datasets."
    )
    parser.add_argument(
        "--practice",
        type=Path,
        default=REPO_ROOT / "data/practice_puzzles.csv",
        help="Path to practice_puzzles.csv",
    )
    parser.add_argument(
        "--puzzles",
        type=Path,
        default=REPO_ROOT / "data/puzzles.csv",
        help="Path to puzzles.csv",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=15,
        help="Number of highest-cost scored puzzles to display (default: 15)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)

    practice = load_puzzles(args.practice)
    scored = load_puzzles(args.puzzles)

    practice_costs = evaluate_baseline(practice)
    scored_costs = evaluate_baseline(scored)

    report_practice_baseline(practice, practice_costs)
    report_distributions(
        [
            ("practice_puzzles.csv", practice, practice_costs),
            ("puzzles.csv", scored, scored_costs),
        ]
    )
    report_target_structure(
        [
            ("practice_puzzles.csv", practice),
            ("puzzles.csv", scored),
        ],
        practice,
    )
    report_inter_target_sharing(
        [
            ("practice_puzzles.csv", practice),
            ("puzzles.csv", scored),
        ],
        practice,
    )
    report_top_k_puzzles(scored, scored_costs, args.top_k)

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted EDA in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
