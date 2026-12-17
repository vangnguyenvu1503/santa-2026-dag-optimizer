"""Fast forensic algebraic analysis of data/practice_puzzles.csv by family."""

from __future__ import annotations

import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.verifier import Puzzle, load_puzzles

SMALL_PRIMES = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
    73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
    157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233,
    239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317,
    331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419,
    421, 431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503,
    509, 521, 523, 541, 547, 557, 563, 569, 571, 577, 587, 593, 599, 601, 607,
    613, 617, 619, 631, 641, 643, 647, 653, 659, 661, 673, 677, 683, 691, 701,
    709, 719, 727, 733, 739, 743, 751, 757, 761, 769, 773, 787, 797, 809, 811,
    821, 823, 827, 829, 839, 853, 857, 859, 863, 877, 881, 883, 887, 907, 911,
    919, 929, 937, 941, 947, 953, 967, 971, 977, 983, 991, 997,
]
MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in MR_BASES:
        if n == p:
            return True
        if n % p == 0:
            return False
    if n < 37 * 37:
        return True
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in MR_BASES:
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pollard_brent(n: int, max_steps: int = 8000) -> int:
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    sr = math.isqrt(n)
    if sr * sr == n:
        return sr
    steps = 0
    for c in (1, 2, 3, 5, 7):
        if steps >= max_steps:
            break
        y = (2 + c) % n
        r = 1
        q = 1
        g = 1
        x = y
        ys = y
        while g == 1 and steps < max_steps:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
                steps += 1
                if steps >= max_steps:
                    break
            k = 0
            while k < r and g == 1 and steps < max_steps:
                ys = y
                lim = min(64, r - k)
                for _ in range(lim):
                    y = (y * y + c) % n
                    q = (q * abs(x - y)) % n
                    steps += 1
                    if steps >= max_steps:
                        break
                g = math.gcd(q, n)
                k += lim
            r <<= 1
        if g == n:
            bt = 0
            while g == 1 or g == n:
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
                bt += 1
                if bt > 128:
                    break
        if 1 < g < n:
            return g
    return n


_FACT_CACHE: dict[int, tuple[dict[int, int], bool]] = {}


def factorize(n: int, max_rho_steps: int = 8000) -> tuple[dict[int, int], bool]:
    if n <= 1:
        return {}, True
    if n in _FACT_CACHE:
        return _FACT_CACHE[n]
    factors: dict[int, int] = {}
    rem = n
    for p in SMALL_PRIMES:
        if p * p > rem:
            break
        if rem % p == 0:
            e = 0
            while rem % p == 0:
                rem //= p
                e += 1
            factors[p] = e
    fully = True
    if rem > 1:
        stack = [rem]
        budget = max_rho_steps
        while stack:
            cur = stack.pop()
            if cur <= 1:
                continue
            if cur < 1009 * 1009 or is_prime(cur):
                factors[cur] = factors.get(cur, 0) + 1
                continue
            if budget <= 0:
                fully = False
                factors[cur] = factors.get(cur, 0) + 1
                continue
            d = pollard_brent(cur, budget)
            if d == cur or d <= 1:
                fully = False
                budget = 0
                factors[cur] = factors.get(cur, 0) + 1
            else:
                budget = max(0, budget - 1000)
                stack.append(d)
                stack.append(cur // d)
    res = (factors, fully)
    _FACT_CACHE[n] = res
    return res


def simulate_pair_cse(multisets: list[Counter[int]]) -> tuple[int, int, int]:
    """Return (naive_muls, cse_muls, shared_nodes_created) via iterative pair contraction."""
    # Filter to valid multisets of factors
    ms = [Counter(m) for m in multisets if sum(m.values()) >= 2]
    if not ms:
        return 0, 0, 0
    naive_muls = sum(sum(m.values()) - 1 for m in ms)
    cur = [Counter(m) for m in ms]
    next_id = -1
    created = 0
    while True:
        pair_counts: Counter[tuple[int, int]] = Counter()
        for m in cur:
            items = sorted(m.items())
            # Squares (f, f)
            for f, e in items:
                if e >= 2:
                    pair_counts[(f, f)] += e // 2
            # Distinct pairs (fa, fb)
            L = len(items)
            for i in range(L):
                fa, ea = items[i]
                for j in range(i + 1, L):
                    fb, eb = items[j]
                    pair_counts[(fa, fb)] += min(ea, eb)
        if not pair_counts:
            break
        best_pair, best_freq = pair_counts.most_common(1)[0]
        if best_freq < 2:
            break
        fa, fb = best_pair
        new_sym = next_id
        next_id -= 1
        created += 1
        for m in cur:
            if fa == fb:
                k = m[fa] // 2
                if k > 0:
                    m[fa] -= 2 * k
                    if m[fa] == 0:
                        del m[fa]
                    m[new_sym] += k
            else:
                k = min(m[fa], m[fb])
                if k > 0:
                    m[fa] -= k
                    m[fb] -= k
                    if m[fa] == 0:
                        del m[fa]
                    if m[fb] == 0:
                        del m[fb]
                    m[new_sym] += k
    cse_muls = created + sum(max(0, sum(m.values()) - 1) for m in cur)
    return naive_muls, cse_muls, created


def cf_convergents(a: int, b: int, max_pq: int = 128) -> list[tuple[int, int]]:
    """Return convergents + semiconvergents p/q ~ a/b with 1 <= p, q <= max_pq."""
    res: list[tuple[int, int]] = []
    p0, p1 = 0, 1
    q0, q1 = 1, 0
    x, y = a, b
    while y != 0:
        q = x // y
        p2 = q * p1 + p0
        q2 = q * q1 + q0
        if p2 > max_pq or q2 > max_pq:
            # Check largest valid semiconvergent k*p1 + p0 <= max_pq, k*q1 + q0 <= max_pq
            kmax = q
            if p1 > 0:
                kmax = min(kmax, (max_pq - p0) // p1)
            if q1 > 0:
                kmax = min(kmax, (max_pq - q0) // q1)
            if kmax >= 1:
                ps, qs = kmax * p1 + p0, kmax * q1 + q0
                if 1 <= ps <= max_pq and 1 <= qs <= max_pq:
                    res.append((ps, qs))
            break
        if p2 >= 1 and q2 >= 1:
            res.append((p2, q2))
        p0, p1 = p1, p2
        q0, q1 = q1, q2
        x, y = y, x - q * y
    return res


def analyze_multiplicative_family(puzzles: list[Puzzle]) -> dict:
    total_targets = 0
    exact_smooth_100 = 0
    exact_smooth_1000 = 0
    exact_smooth_1e5 = 0
    exact_fully_factored = 0
    shifted_smooth_1000 = 0
    shifted_improved = 0
    shared_prime_targets = 0
    exact_div_pairs_puzzles = 0
    exact_div_targets = 0
    power_targets = 0  # any prime exponent >= 2
    high_power_targets = 0  # any prime exponent >= 4
    pure_power_targets = 0  # T = b^k with k >= 2
    max_primes: list[int] = []
    distinct_primes_per_puzzle: list[int] = []
    total_naive_muls = 0
    total_cse_muls = 0
    total_cse_nodes = 0
    shifted_naive_muls = 0
    shifted_cse_muls = 0
    sample_details: list[str] = []

    for idx, p in enumerate(puzzles):
        ts = sorted(set(p.targets) - set(p.starting_values))
        if not ts:
            continue
        prime_target_cnt: Counter[int] = Counter()
        puzzle_multisets: list[Counter[int]] = []
        shifted_multisets: list[Counter[int]] = []
        puzzle_max_p: list[int] = []
        div_hit = 0
        for i, t in enumerate(ts):
            total_targets += 1
            fac, fully = factorize(t, max_rho_steps=6000)
            if fully:
                exact_fully_factored += 1
            mp = max(fac.keys()) if fac else 1
            max_primes.append(mp)
            puzzle_max_p.append(mp)
            if mp <= 100:
                exact_smooth_100 += 1
            if mp <= 1000:
                exact_smooth_1000 += 1
            if mp <= 100_000:
                exact_smooth_1e5 += 1
            exps = list(fac.values())
            if exps and max(exps) >= 2:
                power_targets += 1
            if exps and max(exps) >= 4:
                high_power_targets += 1
            if exps:
                g_exp = exps[0]
                for e in exps[1:]:
                    g_exp = math.gcd(g_exp, e)
                if g_exp >= 2:
                    pure_power_targets += 1
            for pr in fac:
                prime_target_cnt[pr] += 1
            puzzle_multisets.append(Counter(fac))

            # Check shifted T +/- d (|d| <= 64) when mp > 1000
            best_mp = mp
            best_fac = fac
            if mp > 1000:
                for d in range(1, 65):
                    for cand in (t - d, t + d):
                        if cand < 2:
                            continue
                        # Quick small trial check first
                        rem = cand
                        for sp in SMALL_PRIMES[:25]:
                            while rem % sp == 0:
                                rem //= sp
                        if rem < best_mp:
                            cfac, _ = factorize(cand, max_rho_steps=1500)
                            cmp_ = max(cfac.keys()) if cfac else 1
                            if cmp_ < best_mp:
                                best_mp = cmp_
                                best_fac = cfac
                if best_mp < mp:
                    shifted_improved += 1
            if best_mp <= 1000:
                shifted_smooth_1000 += 1
            shifted_multisets.append(Counter(best_fac))

            # Check exact divisibility against other targets
            if any((t % tj == 0 and tj < t) for tj in ts[:i]):
                div_hit += 1

        distinct_primes_per_puzzle.append(len(prime_target_cnt))
        for m in puzzle_multisets:
            if any(prime_target_cnt[pr] >= 2 for pr in m):
                shared_prime_targets += 1
        if div_hit > 0:
            exact_div_pairs_puzzles += 1
            exact_div_targets += div_hit

        nm, cm, cn = simulate_pair_cse(puzzle_multisets)
        total_naive_muls += nm
        total_cse_muls += cm
        total_cse_nodes += cn

        snm, scm, _ = simulate_pair_cse(shifted_multisets)
        shifted_naive_muls += snm
        shifted_cse_muls += scm

        if idx < 4:
            top_p = prime_target_cnt.most_common(6)
            sample_details.append(
                f"{p.id} (n={len(ts)}, tier={p.design_tier}, lb={p.lower_bound}): "
                f"distinct_primes={len(prime_target_cnt)}, max_p_med={int(statistics.median(puzzle_max_p))}, "
                f"CSE {nm}->{cm} (-{nm-cm}), top_p={top_p}"
            )

    max_primes.sort()
    p50 = max_primes[len(max_primes) // 2] if max_primes else 0
    p90 = max_primes[int(len(max_primes) * 0.9)] if max_primes else 0
    return {
        "n_puzzles": len(puzzles),
        "total_targets": total_targets,
        "exact_fully_factored": exact_fully_factored,
        "exact_smooth_100": exact_smooth_100,
        "exact_smooth_1000": exact_smooth_1000,
        "exact_smooth_1e5": exact_smooth_1e5,
        "shifted_smooth_1000": shifted_smooth_1000,
        "shifted_improved": shifted_improved,
        "shared_prime_targets": shared_prime_targets,
        "power_targets": power_targets,
        "high_power_targets": high_power_targets,
        "pure_power_targets": pure_power_targets,
        "exact_div_pairs_puzzles": exact_div_pairs_puzzles,
        "exact_div_targets": exact_div_targets,
        "max_p_median": p50,
        "max_p_p90": p90,
        "median_distinct_primes": statistics.median(distinct_primes_per_puzzle) if distinct_primes_per_puzzle else 0,
        "naive_muls": total_naive_muls,
        "cse_muls": total_cse_muls,
        "cse_saved": total_naive_muls - total_cse_muls,
        "cse_nodes": total_cse_nodes,
        "shifted_cse_saved": shifted_naive_muls - shifted_cse_muls,
        "samples": sample_details,
    }


def analyze_relational_family(puzzles: list[Puzzle], fam_name: str) -> dict:
    n_puzzles = len(puzzles)
    total_targets = 0
    puzzles_with_gcd100 = 0
    targets_in_gcd100 = 0
    puzzles_with_shifted_gcd100 = 0
    puzzles_with_diff_gcd = 0
    targets_in_diff_gcd = 0
    diff_gcd_large_R_puzzles = 0  # R >= 1000
    diff_gcd_R_bits: list[int] = []
    diff_gcd_H_bits: list[int] = []
    diff_gcd_cluster_sizes: list[int] = []

    puzzles_with_cf_exact = 0
    targets_with_cf_exact = 0
    puzzles_with_cf_near64 = 0
    targets_with_cf_near64 = 0

    puzzles_with_lin3_exact = 0
    targets_with_lin3_exact = 0
    puzzles_with_lin3_near64 = 0
    targets_with_lin3_near64 = 0

    puzzles_with_small_diff = 0
    targets_with_small_diff = 0
    puzzles_with_exact_div = 0
    targets_with_exact_div = 0

    sample_findings: list[str] = []

    for idx, p in enumerate(puzzles):
        ts = sorted(set(p.targets) - set(p.starting_values))
        m = len(ts)
        total_targets += m
        if m < 2:
            continue

        # 1. Exact pairwise GCD >= 100, exact divisibility, small diff <= 1000
        gcd_hit = [False] * m
        div_hit = [False] * m
        sdiff_hit = [False] * m
        best_gcd = 1
        for i in range(m):
            for j in range(i + 1, m):
                g = math.gcd(ts[i], ts[j])
                if g >= 100:
                    gcd_hit[i] = gcd_hit[j] = True
                    if g > best_gcd:
                        best_gcd = g
                if ts[j] % ts[i] == 0:
                    div_hit[j] = True
                if ts[j] - ts[i] <= 1000:
                    sdiff_hit[j] = True
        if any(gcd_hit):
            puzzles_with_gcd100 += 1
            targets_in_gcd100 += sum(gcd_hit)
        if any(div_hit):
            puzzles_with_exact_div += 1
            targets_with_exact_div += sum(div_hit)
        if any(sdiff_hit):
            puzzles_with_small_diff += 1
            targets_with_small_diff += sum(sdiff_hit)

        # Shifted GCD |s1|,|s2| <= 4
        has_sgcd = any(gcd_hit)
        if not has_sgcd:
            for i in range(m):
                if has_sgcd:
                    break
                for j in range(i + 1, m):
                    for s1 in range(-4, 5):
                        a = ts[i] + s1
                        if a < 100:
                            continue
                        for s2 in range(-4, 5):
                            b = ts[j] + s2
                            if b >= 100 and math.gcd(a, b) >= 100:
                                has_sgcd = True
                                break
                        if has_sgcd:
                            break
                    if has_sgcd:
                        break
        if has_sgcd:
            puzzles_with_shifted_gcd100 += 1

        # 2. Difference-GCD: gcd(|Ti - Tj|, |Tk - Tl|) >= 100
        diffs: list[int] = []
        for i in range(m):
            for j in range(i + 1, min(m, i + 8)):
                d = ts[j] - ts[i]
                if d >= 100:
                    diffs.append(d)
        cand_H: Counter[int] = Counter()
        nd = len(diffs)
        for a in range(nd):
            da = diffs[a]
            for b in range(a + 1, min(nd, a + 24)):
                g = math.gcd(da, diffs[b])
                if g >= 100:
                    cand_H[g] += 1
        # Evaluate top candidate H values
        best_dg_cov = set()
        best_H = 0
        best_R = 0
        best_cluster_sz = 0
        for H, _ in cand_H.most_common(12):
            by_rem: dict[int, list[int]] = defaultdict(list)
            for ti, t in enumerate(ts):
                by_rem[t % H].append(ti)
            for R, idxs in by_rem.items():
                if len(idxs) >= 3:
                    if len(idxs) > best_cluster_sz or (len(idxs) == best_cluster_sz and H > best_H):
                        best_cluster_sz = len(idxs)
                        best_H = H
                        best_R = R
                    best_dg_cov.update(idxs)
        if best_dg_cov:
            puzzles_with_diff_gcd += 1
            targets_in_diff_gcd += len(best_dg_cov)
            diff_gcd_cluster_sizes.append(best_cluster_sz)
            diff_gcd_H_bits.append(best_H.bit_length())
            diff_gcd_R_bits.append(best_R.bit_length())
            if best_R >= 1000:
                diff_gcd_large_R_puzzles += 1

        # 3. Continued-Fraction rational links |q*Ti - p*Tj| <= 64 (1 <= p, q <= 128)
        cf_exact_hit = [False] * m
        cf_near_hit = [False] * m
        cf_ex_pairs = 0
        for i in range(m):
            for j in range(i + 1, m):
                # ts[j] / ts[i] ~ p / q => q * ts[j] ~ p * ts[i]
                for p_num, q_den in cf_convergents(ts[j], ts[i], max_pq=128):
                    err = abs(q_den * ts[j] - p_num * ts[i])
                    if err == 0:
                        cf_exact_hit[i] = cf_exact_hit[j] = True
                        cf_near_hit[i] = cf_near_hit[j] = True
                        cf_ex_pairs += 1
                    elif err <= 64:
                        cf_near_hit[i] = cf_near_hit[j] = True
        if any(cf_exact_hit):
            puzzles_with_cf_exact += 1
            targets_with_cf_exact += sum(cf_exact_hit)
        if any(cf_near_hit):
            puzzles_with_cf_near64 += 1
            targets_with_cf_near64 += sum(cf_near_hit)

        # 4. 3-target linear relations a*Ti + b*Tj + c*Tk = e, |a|,|b|,|c| <= 16, |e| <= 64
        # Fast MITM: for |a|,|b| <= 8 (and <= 16 for exact) build sorted list of a*Ti + b*Tj
        lin3_ex = [False] * m
        lin3_nr = [False] * m
        if m >= 3:
            # First check exact with |a|,|b|,|c| <= 16 via hash of c*Tk
            c_map: dict[int, list[tuple[int, int]]] = defaultdict(list)
            for k in range(m):
                tk = ts[k]
                for c in range(1, 17):
                    c_map[c * tk].append((k, c))
            for i in range(m):
                ti = ts[i]
                for j in range(i + 1, m):
                    tj = ts[j]
                    for a in range(1, 17):
                        ati = a * ti
                        for b in range(1, 17):
                            btj = b * tj
                            for val in (ati + btj, abs(ati - btj)):
                                if val in c_map:
                                    for k, c in c_map[val]:
                                        if k != i and k != j:
                                            lin3_ex[i] = lin3_ex[j] = lin3_ex[k] = True
                                            lin3_nr[i] = lin3_nr[j] = lin3_nr[k] = True
            # Near |e| <= 64 with |a|,|b|,|c| <= 8 using bucket width 128
            c_buckets: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
            for k in range(m):
                tk = ts[k]
                for c in range(1, 9):
                    v = c * tk
                    c_buckets[v >> 7].append((v, k, c))
            for i in range(m):
                ti = ts[i]
                for j in range(i + 1, m):
                    tj = ts[j]
                    for a in range(1, 9):
                        ati = a * ti
                        for b in range(1, 9):
                            btj = b * tj
                            for val in (ati + btj, abs(ati - btj)):
                                bk = val >> 7
                                for nb in (bk - 1, bk, bk + 1):
                                    lst = c_buckets.get(nb)
                                    if not lst:
                                        continue
                                    for cv, k, c in lst:
                                        if k != i and k != j and abs(val - cv) <= 64:
                                            lin3_nr[i] = lin3_nr[j] = lin3_nr[k] = True
        if any(lin3_ex):
            puzzles_with_lin3_exact += 1
            targets_with_lin3_exact += sum(lin3_ex)
        if any(lin3_nr):
            puzzles_with_lin3_near64 += 1
            targets_with_lin3_near64 += sum(lin3_nr)

        if idx < 4:
            sample_findings.append(
                f"{p.id} (n={m}, tier={p.design_tier}, lb={p.lower_bound}): "
                f"max_gcd={best_gcd}, diffGCD(H={best_H}, R={best_R}, cl={best_cluster_sz}), "
                f"cf_ex={sum(cf_exact_hit)}/{m}, cf_near={sum(cf_near_hit)}/{m}, "
                f"lin3_ex={sum(lin3_ex)}/{m}, lin3_nr={sum(lin3_nr)}/{m}, sdiff={sum(sdiff_hit)}"
            )

    return {
        "family": fam_name,
        "n_puzzles": n_puzzles,
        "total_targets": total_targets,
        "puzzles_with_gcd100": puzzles_with_gcd100,
        "targets_in_gcd100": targets_in_gcd100,
        "puzzles_with_shifted_gcd100": puzzles_with_shifted_gcd100,
        "puzzles_with_diff_gcd": puzzles_with_diff_gcd,
        "targets_in_diff_gcd": targets_in_diff_gcd,
        "diff_gcd_large_R_puzzles": diff_gcd_large_R_puzzles,
        "diff_gcd_med_H_bits": round(statistics.median(diff_gcd_H_bits), 1) if diff_gcd_H_bits else 0,
        "diff_gcd_med_R_bits": round(statistics.median(diff_gcd_R_bits), 1) if diff_gcd_R_bits else 0,
        "diff_gcd_med_cluster": round(statistics.median(diff_gcd_cluster_sizes), 1) if diff_gcd_cluster_sizes else 0,
        "puzzles_with_cf_exact": puzzles_with_cf_exact,
        "targets_with_cf_exact": targets_with_cf_exact,
        "puzzles_with_cf_near64": puzzles_with_cf_near64,
        "targets_with_cf_near64": targets_with_cf_near64,
        "puzzles_with_lin3_exact": puzzles_with_lin3_exact,
        "targets_with_lin3_exact": targets_with_lin3_exact,
        "puzzles_with_lin3_near64": puzzles_with_lin3_near64,
        "targets_with_lin3_near64": targets_with_lin3_near64,
        "puzzles_with_small_diff": puzzles_with_small_diff,
        "targets_with_small_diff": targets_with_small_diff,
        "puzzles_with_exact_div": puzzles_with_exact_div,
        "targets_with_exact_div": targets_with_exact_div,
        "samples": sample_findings,
    }


def main() -> None:
    t0 = time.perf_counter()
    puzzles = load_puzzles(Path("data/practice_puzzles.csv"))
    by_fam: dict[str, list[Puzzle]] = defaultdict(list)
    for p in puzzles:
        by_fam[p.family or "unknown"].append(p)

    print(f"Loaded {len(puzzles)} practice puzzles:")
    for fam in sorted(by_fam):
        print(f"  {fam:15s}: {len(by_fam[fam]):3d} puzzles, {sum(len(p.targets) for p in by_fam[fam]):4d} targets")

    print("\n=== 1. MULTIPLICATIVE FAMILY FORENSICS ===")
    mult = analyze_multiplicative_family(by_fam["multiplicative"])
    for k, v in mult.items():
        if k != "samples":
            print(f"  {k}: {v}")
    print("  Samples:")
    for s in mult["samples"]:
        print(f"    {s}")

    # Also run multiplicative factorization analysis on mixed & shared for comparison
    print("\n=== 1b. FACTORIZATION ACROSS OTHER FAMILIES ===")
    for fam in ("mixed", "shared", "independent"):
        m_other = analyze_multiplicative_family(by_fam[fam])
        tt = m_other["total_targets"]
        print(
            f"  {fam:12s}: n_t={tt:4d}, smooth<=1000={m_other['exact_smooth_1000']}/{tt} "
            f"({100*m_other['exact_smooth_1000']/tt:.1f}%), shift_smooth<=1000={m_other['shifted_smooth_1000']}/{tt} "
            f"({100*m_other['shifted_smooth_1000']/tt:.1f}%), shared_p={m_other['shared_prime_targets']}/{tt} "
            f"({100*m_other['shared_prime_targets']/tt:.1f}%), CSE_saved={m_other['cse_saved']}"
        )

    print("\n=== 2. RELATIONAL FORENSICS BY FAMILY ===")
    for fam in ("shared", "mixed", "multiplicative", "independent"):
        rel = analyze_relational_family(by_fam[fam], fam)
        np = rel["n_puzzles"]
        tt = rel["total_targets"]
        print(f"\n[{fam}] ({np} puzzles, {tt} uncovered targets):")
        print(f"  Exact GCD>=100:       {rel['puzzles_with_gcd100']}/{np} puzzles, {rel['targets_in_gcd100']}/{tt} targets ({100*rel['targets_in_gcd100']/tt:.1f}%)")
        print(f"  Shifted GCD>=100:     {rel['puzzles_with_shifted_gcd100']}/{np} puzzles")
        print(f"  Diff-GCD (cl>=3):     {rel['puzzles_with_diff_gcd']}/{np} puzzles, {rel['targets_in_diff_gcd']}/{tt} targets ({100*rel['targets_in_diff_gcd']/tt:.1f}%), large_R(>=1000)={rel['diff_gcd_large_R_puzzles']}, med_H_bits={rel['diff_gcd_med_H_bits']}, med_R_bits={rel['diff_gcd_med_R_bits']}, med_cl={rel['diff_gcd_med_cluster']}")
        print(f"  CF rational exact:    {rel['puzzles_with_cf_exact']}/{np} puzzles, {rel['targets_with_cf_exact']}/{tt} targets ({100*rel['targets_with_cf_exact']/tt:.1f}%)")
        print(f"  CF rational |e|<=64:  {rel['puzzles_with_cf_near64']}/{np} puzzles, {rel['targets_with_cf_near64']}/{tt} targets ({100*rel['targets_with_cf_near64']/tt:.1f}%)")
        print(f"  3-tgt lin exact(<=16):{rel['puzzles_with_lin3_exact']}/{np} puzzles, {rel['targets_with_lin3_exact']}/{tt} targets ({100*rel['targets_with_lin3_exact']/tt:.1f}%)")
        print(f"  3-tgt lin |e|<=64(<=8):{rel['puzzles_with_lin3_near64']}/{np} puzzles, {rel['targets_with_lin3_near64']}/{tt} targets ({100*rel['targets_with_lin3_near64']/tt:.1f}%)")
        print(f"  Small diff (<=1000):  {rel['puzzles_with_small_diff']}/{np} puzzles, {rel['targets_with_small_diff']}/{tt} targets")
        print(f"  Exact div (Tj|Ti):    {rel['puzzles_with_exact_div']}/{np} puzzles, {rel['targets_with_exact_div']}/{tt} targets")
        for s in rel["samples"]:
            print(f"    {s}")

    print(f"\nElapsed: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
