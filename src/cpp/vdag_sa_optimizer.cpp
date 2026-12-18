// OpenMP-parallel C++17 Whole-DAG Simulated Annealing & Unbounded Value-DAG Post-Optimizer
// Mốc 2: cpp_vdag_sa (Santa 2026 - The Elf Calculator)
//
// Architecture:
//   1. Strict Global-Best Monotonicity, Reproducible --seed & Exact Self-Verification:
//      - __int128 for EVERY arithmetic op (+, -, *, /, mulmod) before checking 1 <= val <= vl.
//      - Per-puzzle RNG deterministically seeded from (global_seed, puzzle_hash).
//      - Working DAG D_work accepts neutral or slightly worse moves (delta <= +3) via Metropolis
//        exp(-delta / T); P_best updated ONLY when schedule_dag_to_48(D_work) passes exact
//        internal C++ self-verification AND is strictly shorter (< best_len).
//   2. Program -> Value-DAG Lifting (lift_program_to_dag) & Upgraded schedule_dag_to_48:
//      - Canonical SSA Value-DAG with deduplication (keep earliest node) + exact backward DCE.
//      - Multi-heuristic 48-reg scheduler: (1) Greedy Min-Live-Delta, (2) Sethi-Ullman / Ershov
//        heavy-subtree-first DFS, (3) Consumer-pulling / tight-live-range order, (4) Chronological,
//        (5) up to 64 deterministic randomized tie-breaking trials, (6) minimum-recomputation-cost
//        Spill/Recompute fallback pinning live starting values, + post-schedule SSA CSE & DCE.
//   3. Unbounded V_avail Rich Repair Kernel (|V_avail| = 100..250, |R1| up to 110,000):
//      - 262,144-slot flat R1 hash table (4 MB/thread, 10b+10b+2b packed recipe) + 64 KB L1 Bloom
//        + sorted R1_sorted (<= 65,536 stratified values) + V_core (top 45 high-reuse nodes).
//      - 0-op (V_avail), 1-op (R1), 2-op (R1 op V_avail), 3-op (R1 op R1 two-pointer scan for
//        +, -, *, / + crossing 4-op (R1 op R1) +- V and 5-op (R1 op R1) +- R1 + divisor T*d/T/d),
//        4..6-op bounded Miller-Rabin + Brent Pollard's Rho factor splits & wide V_avail backward
//        beam (beam_w = 800) with M-in-R1 jumps + Dual-Tier Spill Protection (V_core fallback).
//   4. Whole-DAG Simulated Annealing + 5 High-Leverage DAG Moves:
//      - Move 1: Single-Target DAG Ruin & Repair
//      - Move 2: Shared-Node & Locked-Target (excl==0) Cone Ruin (2 <= |affected| <= 8)
//      - Move 3: Global Multi-Target Hub Insertion (2..5 heavy targets: backward collision map,
//                pairwise |Ti-Tj|, shifted gcd, least-squares latent bases Ti ~= mi*H + ei)
//      - Move 4: Heavy Cluster Ruin (K = 5..12 targets, Early-Prefix or Random + 1 polish pass)
//      - Move 5: Algebraic DAG Rewrite (CSE, DCE, distributive factoring, 1/2-op shared replacement)
//
// Compiled with:
//   g++ -std=c++17 -O3 -march=native -fopenmp src/cpp/vdag_sa_optimizer.cpp -o bin/vdag_sa_optimizer.exe

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using i128 = __int128_t;
using u128 = __uint128_t;
using u64 = uint64_t;
using i64 = int64_t;

static constexpr int MAX_INSTRUCTIONS = 4096;
static constexpr int MAX_PROGRAM_BYTES = 131072;
static constexpr int INF_INT = 1000000000;
static constexpr uint8_t OP_ADD = 0;
static constexpr uint8_t OP_SUB = 1;
static constexpr uint8_t OP_MUL = 2;
static constexpr uint8_t OP_DIV = 3;
static constexpr uint8_t OP_INPUT = 255;
static constexpr char OP_CHARS[4] = {'+', '-', '*', '/'};

struct Instr {
    uint8_t op = 0;
    uint8_t i = 0;
    uint8_t j = 0;
    uint8_t d = 0;
};

struct Puzzle {
    std::string id;
    std::vector<i64> starting_values;
    std::vector<i64> targets;
    i64 value_limit = 0;
    int registers = 48;
};

struct DagNode {
    uint64_t val = 0;
    uint16_t p1 = 0;
    uint16_t p2 = 0;
    uint8_t op = OP_INPUT;
};

struct SaOpts {
    int sa_iters = 250;
    double time_per_puzzle = 12.0;
    int beam_w = 800;
    int rounds = 1;
    u64 seed = 42ULL;
    bool test_roundtrip = false;
    bool enable_move1 = true;
    bool enable_move2 = true;
    bool enable_move3 = true;
    bool enable_move4 = true;
    bool enable_move5 = true;
    bool debug_stats = false;
};

// ============================================================================
// 1. Core Math, Hashing, Deterministic PRNG & Exact __int128 Self-Verification
// ============================================================================

static inline u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline u64 hash_string_u64(const std::string& s) {
    u64 h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h ^= static_cast<u64>(c);
        h *= 1099511628211ULL;
    }
    return splitmix64(h);
}

static inline u64 hash_i64_vec(const std::vector<i64>& v) {
    u64 h = splitmix64(static_cast<u64>(v.size()) ^ 0x517cc1b727220a95ULL);
    for (i64 x : v) h = splitmix64(h ^ splitmix64(static_cast<u64>(x)));
    return h;
}

static inline u64 hash_puzzle_u64(const Puzzle& p) {
    u64 h = hash_string_u64(p.id);
    h = splitmix64(h ^ hash_i64_vec(p.starting_values));
    h = splitmix64(h ^ hash_i64_vec(p.targets));
    h = splitmix64(h ^ static_cast<u64>(p.value_limit));
    h = splitmix64(h ^ static_cast<u64>(p.registers));
    return h;
}

struct FastRng {
    u64 state;
    explicit FastRng(u64 s) : state(s ? s : 0x9e3779b97f4a7c15ULL) {}
    inline u64 next() { return splitmix64(state += 0x9e3779b97f4a7c15ULL); }
    inline int randint(int lo, int hi) {
        if (hi <= lo) return lo;
        return lo + static_cast<int>(next() % static_cast<u64>(hi - lo + 1));
    }
    inline double uniform01() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
};

static inline int bitlen64(i64 x) {
    if (x <= 0) return 0;
    return 64 - __builtin_clzll(static_cast<u64>(x));
}

static inline i128 abs_i128(i128 x) { return x < 0 ? -x : x; }

static inline i64 exact_isqrt(i64 x) {
    if (x <= 0) return 0;
    i64 r = static_cast<i64>(std::sqrt(static_cast<long double>(x)));
    while (static_cast<i128>(r + 1) * (r + 1) <= static_cast<i128>(x)) ++r;
    while (static_cast<i128>(r) * r > static_cast<i128>(x)) --r;
    return r;
}

static inline u64 fast_ugcd(u64 a, u64 b) {
    if (a == 0) return b;
    if (b == 0) return a;
    int shift = __builtin_ctzll(a | b);
    a >>= __builtin_ctzll(a);
    do {
        b >>= __builtin_ctzll(b);
        if (a > b) std::swap(a, b);
        b -= a;
    } while (b != 0);
    return a << shift;
}

static inline i64 fast_gcd(i64 a, i64 b) {
    u64 ua = static_cast<u64>(a < 0 ? -a : a);
    u64 ub = static_cast<u64>(b < 0 ? -b : b);
    return static_cast<i64>(fast_ugcd(ua, ub));
}

static inline bool eval_op_safe(uint8_t op, i64 a, i64 b, i64 vl, i64& out) {
    i128 res = 0;
    if (op == OP_ADD) {
        res = static_cast<i128>(a) + static_cast<i128>(b);
    } else if (op == OP_SUB) {
        if (a <= b) return false;
        res = static_cast<i128>(a) - static_cast<i128>(b);
    } else if (op == OP_MUL) {
        res = static_cast<i128>(a) * static_cast<i128>(b);
    } else if (op == OP_DIV) {
        if (b <= 0 || (a % b) != 0) return false;
        res = static_cast<i128>(a / b);
    } else {
        return false;
    }
    if (res < 1 || res > static_cast<i128>(vl)) return false;
    out = static_cast<i64>(res);
    return true;
}

static int estimate_program_bytes(const std::vector<Instr>& prog) {
    int bytes = 2;
    for (size_t k = 0; k < prog.size(); ++k) {
        if (k > 0) bytes += 1;
        bytes += 8;
        bytes += (prog[k].i >= 10) ? 2 : 1;
        bytes += (prog[k].j >= 10) ? 2 : 1;
        bytes += (prog[k].d >= 10) ? 2 : 1;
    }
    return bytes;
}

static bool verify_program_exact(const Puzzle& p, const std::vector<Instr>& prog) {
    if (static_cast<int>(prog.size()) > MAX_INSTRUCTIONS) return false;
    if (estimate_program_bytes(prog) > MAX_PROGRAM_BYTES) return false;
    const int R = p.registers;
    if (R <= 0 || R > 64 || static_cast<int>(p.starting_values.size()) > R) return false;

    std::array<i64, 64> regs{};
    std::array<bool, 64> def{};
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        regs[i] = p.starting_values[i];
        def[i] = true;
    }

    std::vector<i64> rem;
    rem.reserve(p.targets.size());
    for (i64 t : p.targets) {
        bool already = false;
        for (i64 s : p.starting_values) {
            if (s == t) {
                already = true;
                break;
            }
        }
        if (!already) rem.push_back(t);
    }
    std::sort(rem.begin(), rem.end());
    rem.erase(std::unique(rem.begin(), rem.end()), rem.end());
    std::vector<uint8_t> hit(rem.size(), 0);
    size_t remaining = rem.size();

    for (const Instr& ins : prog) {
        if (ins.op > 3) return false;
        if (ins.i >= R || ins.j >= R || ins.d >= R) return false;
        if (!def[ins.i] || !def[ins.j]) return false;
        i64 a = regs[ins.i];
        i64 b = regs[ins.j];
        i64 res = 0;
        if (!eval_op_safe(ins.op, a, b, p.value_limit, res)) return false;
        regs[ins.d] = res;
        def[ins.d] = true;
        if (remaining > 0) {
            auto it = std::lower_bound(rem.begin(), rem.end(), res);
            if (it != rem.end() && *it == res) {
                size_t idx = static_cast<size_t>(it - rem.begin());
                if (!hit[idx]) {
                    hit[idx] = 1;
                    --remaining;
                }
            }
        }
    }
    return remaining == 0;
}

// ============================================================================
// 2. Bounded 64-bit Factorization (Montgomery64 MR + Brent Pollard's Rho)
// ============================================================================

static inline u64 mulmod64(u64 a, u64 b, u64 m) {
    return static_cast<u64>((static_cast<u128>(a) * static_cast<u128>(b)) % static_cast<u128>(m));
}

static inline u64 powmod64(u64 base, u64 exp, u64 mod) {
    u64 res = 1;
    base %= mod;
    while (exp > 0) {
        if (exp & 1ULL) res = mulmod64(res, base, mod);
        base = mulmod64(base, base, mod);
        exp >>= 1;
    }
    return res;
}

struct Mont64 {
    u64 n, n_inv, one, r2;
    explicit Mont64(u64 mod) : n(mod) {
        u64 inv = mod;
        for (int i = 0; i < 5; ++i) inv *= 2ULL - mod * inv;
        n_inv = ~inv + 1ULL;
        one = (0ULL - mod) % mod;
        r2 = static_cast<u64>((static_cast<u128>(one) * static_cast<u128>(one)) % mod);
    }
    inline u64 reduce(u128 t) const {
        u64 m = static_cast<u64>(t) * n_inv;
        u64 res = static_cast<u64>((t + static_cast<u128>(m) * n) >> 64);
        return (res >= n) ? (res - n) : res;
    }
    inline u64 to_mont(u64 x) const { return reduce(static_cast<u128>(x) * r2); }
    inline u64 mul(u64 a, u64 b) const { return reduce(static_cast<u128>(a) * b); }
    inline u64 add(u64 a, u64 b) const {
        u64 s = a + b;
        return (s >= n) ? (s - n) : s;
    }
    inline u64 pow(u64 base_mont, u64 exp) const {
        u64 res = one;
        while (exp > 0) {
            if (exp & 1ULL) res = mul(res, base_mont);
            base_mont = mul(base_mont, base_mont);
            exp >>= 1;
        }
        return res;
    }
};

static bool is_prime64(u64 n) {
    if (n < 2) return false;
    static constexpr u64 MR_BASES[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (u64 p : MR_BASES) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    if (n < 37ULL * 37ULL) return true;

    u64 d = n - 1;
    int s = __builtin_ctzll(d);
    d >>= s;

    if (n < (1ULL << 63)) {
        Mont64 M(n);
        const u64 m_one = M.one;
        const u64 m_neg1 = (n - m_one == n) ? 0 : (n - m_one);
        for (u64 a : MR_BASES) {
            u64 am = a % n;
            if (am == 0) continue;
            u64 x = M.pow(M.to_mont(am), d);
            if (x == m_one || x == m_neg1) continue;
            bool comp = true;
            for (int r = 1; r < s; ++r) {
                x = M.mul(x, x);
                if (x == m_neg1) {
                    comp = false;
                    break;
                }
            }
            if (comp) return false;
        }
        return true;
    }

    for (u64 a : MR_BASES) {
        if (a % n == 0) continue;
        u64 x = powmod64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int r = 1; r < s; ++r) {
            x = mulmod64(x, x, n);
            if (x == n - 1) {
                comp = false;
                break;
            }
        }
        if (comp) return false;
    }
    return true;
}

static u64 pollard_rho_bounded(u64 n, int max_steps) {
    if ((n & 1ULL) == 0) return 2;
    if (n % 3ULL == 0) return 3;
    if (n >= (1ULL << 63)) return 0;

    Mont64 M(n);
    for (u64 c_raw : {1ULL, 3ULL, 5ULL, 7ULL}) {
        u64 c = M.to_mont(c_raw % n);
        u64 y = M.to_mont(2ULL % n);
        u64 q = M.one;
        u64 r = 1;
        u64 g = 1;
        u64 x = y, ys = y;
        int steps = 0;
        while (g == 1 && steps < max_steps) {
            x = y;
            for (u64 i = 0; i < r && steps < max_steps; ++i, ++steps) {
                y = M.add(M.mul(y, y), c);
            }
            u64 k = 0;
            while (k < r && g == 1 && steps < max_steps) {
                ys = y;
                u64 lim = std::min<u64>(32ULL, r - k);
                for (u64 i = 0; i < lim && steps < max_steps; ++i, ++steps) {
                    y = M.add(M.mul(y, y), c);
                    u64 diff = (x > y) ? (x - y) : (y - x);
                    if (diff != 0) q = M.mul(q, diff);
                }
                g = fast_ugcd(M.reduce(q), n);
                k += lim;
            }
            r <<= 1;
        }
        if (g == n) {
            int back_steps = 0;
            do {
                ys = M.add(M.mul(ys, ys), c);
                u64 diff = (x > ys) ? (x - ys) : (ys - x);
                g = fast_ugcd(diff, n);
                ++back_steps;
            } while (g == 1 && back_steps < 64);
        }
        if (g > 1 && g < n) return g;
    }
    return 0;
}

struct FactorCache {
    std::unordered_map<u64, std::vector<u64>> cache;

    const std::vector<u64>& factor(u64 n, int rho_steps = 180) {
        auto it = cache.find(n);
        if (it != cache.end()) return it->second;
        std::vector<u64> out;
        if (n <= 1) {
            return cache.emplace(n, std::move(out)).first->second;
        }
        u64 rem = n;
        static constexpr u64 SMALL_P[] = {
            2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
            59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127
        };
        for (u64 p : SMALL_P) {
            if (p * p > rem) break;
            while (rem % p == 0) {
                out.push_back(p);
                rem /= p;
            }
        }
        if (rem > 1) {
            std::vector<u64> stk = {rem};
            int splits = 0;
            while (!stk.empty() && splits < 12) {
                u64 cur = stk.back();
                stk.pop_back();
                if (cur <= 1) continue;
                if (is_prime64(cur)) {
                    out.push_back(cur);
                    continue;
                }
                u64 d = pollard_rho_bounded(cur, rho_steps);
                if (d == 0 || d == cur) {
                    out.push_back(cur);
                } else {
                    ++splits;
                    stk.push_back(d);
                    stk.push_back(cur / d);
                }
            }
            for (u64 left : stk) {
                if (left > 1) out.push_back(left);
            }
        }
        std::sort(out.begin(), out.end());
        if (cache.size() > 8192) cache.clear();
        return cache.emplace(n, std::move(out)).first->second;
    }
};

// ============================================================================
// 3. Post-Schedule SSA CSE + Backward DCE & Program -> Value-DAG Lifting
// ============================================================================

static std::vector<Instr> post_cse_dce_program(const Puzzle& p, const std::vector<Instr>& prog) {
    if (prog.empty()) return prog;
    const int R = p.registers;

    std::vector<i64> targets_sorted = p.targets;
    std::sort(targets_sorted.begin(), targets_sorted.end());
    targets_sorted.erase(std::unique(targets_sorted.begin(), targets_sorted.end()), targets_sorted.end());

    auto run_dce = [&](const std::vector<Instr>& in_prog) -> std::vector<Instr> {
        const size_t m = in_prog.size();
        std::array<i64, 64> rval{};
        std::array<int, 64> last_writer{};
        last_writer.fill(-1);
        std::vector<std::pair<int, int>> parents(m, {-1, -1});

        std::unordered_set<i64> covered;
        for (i64 s : p.starting_values) covered.insert(s);
        for (size_t i = 0; i < p.starting_values.size(); ++i) rval[i] = p.starting_values[i];

        std::vector<uint8_t> needed(m, 0);
        for (size_t k = 0; k < m; ++k) {
            const Instr& ins = in_prog[k];
            i64 res = 0;
            if (!eval_op_safe(ins.op, rval[ins.i], rval[ins.j], p.value_limit, res)) {
                return in_prog;
            }
            parents[k] = {last_writer[ins.i], last_writer[ins.j]};
            rval[ins.d] = res;
            last_writer[ins.d] = static_cast<int>(k);
            if (std::binary_search(targets_sorted.begin(), targets_sorted.end(), res) &&
                covered.find(res) == covered.end()) {
                covered.insert(res);
                needed[k] = 1;
            }
        }
        for (int k = static_cast<int>(m) - 1; k >= 0; --k) {
            if (!needed[k]) continue;
            if (parents[k].first >= 0) needed[parents[k].first] = 1;
            if (parents[k].second >= 0) needed[parents[k].second] = 1;
        }

        std::vector<Instr> pruned;
        pruned.reserve(m);
        for (size_t k = 0; k < m; ++k) {
            if (needed[k]) pruned.push_back(in_prog[k]);
        }
        if (pruned.size() < in_prog.size() && verify_program_exact(p, pruned)) {
            return pruned;
        }
        return in_prog;
    };

    std::vector<Instr> cur = prog;
    for (int iter = 0; iter < 2; ++iter) {
        std::array<i64, 64> rval{};
        std::array<bool, 64> rdef{};
        for (size_t i = 0; i < p.starting_values.size(); ++i) {
            rval[i] = p.starting_values[i];
            rdef[i] = true;
        }
        std::array<int, 64> alias{};
        for (int r = 0; r < R; ++r) alias[r] = r;

        std::vector<Instr> cand;
        cand.reserve(cur.size());
        std::unordered_set<i64> covered;
        for (i64 s : p.starting_values) covered.insert(s);

        for (size_t k = 0; k < cur.size(); ++k) {
            Instr ins = cur[k];
            uint8_t ri = static_cast<uint8_t>(alias[ins.i]);
            uint8_t rj = static_cast<uint8_t>(alias[ins.j]);
            i64 res = 0;
            if (!rdef[ri] || !rdef[rj] || !eval_op_safe(ins.op, rval[ri], rval[rj], p.value_limit, res)) {
                cand = cur;
                break;
            }
            int r_exist = -1;
            for (int r = 0; r < R; ++r) {
                if (rdef[r] && rval[r] == res) {
                    r_exist = r;
                    break;
                }
            }
            bool needs_emit = (r_exist == -1) ||
                              (std::binary_search(targets_sorted.begin(), targets_sorted.end(), res) &&
                               covered.find(res) == covered.end());
            if (!needs_emit) {
                alias[ins.d] = r_exist;
                continue;
            }
            bool conflict = false;
            for (int r = 0; r < R; ++r) {
                if (r != ins.d && alias[r] == ins.d) {
                    conflict = true;
                    break;
                }
            }
            if (conflict) {
                std::array<bool, 64> used_phys{};
                for (int r = 0; r < R; ++r) {
                    if (rdef[alias[r]]) used_phys[alias[r]] = true;
                }
                int free_r = -1;
                for (int r = 0; r < R; ++r) {
                    if (!used_phys[r]) {
                        free_r = r;
                        break;
                    }
                }
                if (free_r == -1) {
                    cand = cur;
                    break;
                }
                ins.i = ri;
                ins.j = rj;
                ins.d = static_cast<uint8_t>(free_r);
                cand.push_back(ins);
                rval[free_r] = res;
                rdef[free_r] = true;
                alias[cur[k].d] = free_r;
                covered.insert(res);
            } else {
                ins.i = ri;
                ins.j = rj;
                cand.push_back(ins);
                rval[ins.d] = res;
                rdef[ins.d] = true;
                alias[ins.d] = ins.d;
                covered.insert(res);
            }
        }
        if (cand.size() < cur.size() && verify_program_exact(p, cand)) {
            cur = std::move(cand);
        }
        std::vector<Instr> dced = run_dce(cur);
        if (dced.size() < cur.size()) {
            cur = std::move(dced);
        } else {
            break;
        }
    }
    return cur;
}

static std::vector<DagNode> prune_and_dedup_dag(const Puzzle& p, const std::vector<DagNode>& raw) {
    const size_t n_sv = p.starting_values.size();
    if (raw.size() < n_sv) return {};

    std::vector<DagNode> dedup;
    dedup.reserve(raw.size());
    std::vector<uint16_t> remap(raw.size(), 0);
    std::unordered_map<uint64_t, uint16_t> val_first;
    val_first.reserve(raw.size() * 2 + 16);

    for (size_t i = 0; i < n_sv; ++i) {
        DagNode dn;
        dn.val = static_cast<uint64_t>(p.starting_values[i]);
        dn.p1 = 0;
        dn.p2 = 0;
        dn.op = OP_INPUT;
        dedup.push_back(dn);
        auto it = val_first.find(dn.val);
        if (it == val_first.end()) {
            val_first[dn.val] = static_cast<uint16_t>(i);
            remap[i] = static_cast<uint16_t>(i);
        } else {
            remap[i] = it->second;
        }
    }

    for (size_t i = n_sv; i < raw.size(); ++i) {
        const DagNode& src = raw[i];
        if (src.op > 3 || src.p1 >= i || src.p2 >= i) return {};
        uint16_t np1 = remap[src.p1];
        uint16_t np2 = remap[src.p2];
        i64 chk = 0;
        if (!eval_op_safe(src.op, static_cast<i64>(dedup[np1].val),
                          static_cast<i64>(dedup[np2].val), p.value_limit, chk)) {
            return {};
        }
        uint64_t uval = static_cast<uint64_t>(chk);
        auto it = val_first.find(uval);
        if (it != val_first.end()) {
            remap[i] = it->second;
            continue;
        }
        if ((src.op == OP_ADD || src.op == OP_MUL) && np1 > np2) std::swap(np1, np2);
        uint16_t nid = static_cast<uint16_t>(dedup.size());
        dedup.push_back(DagNode{uval, np1, np2, src.op});
        val_first[uval] = nid;
        remap[i] = nid;
    }

    std::vector<uint8_t> needed(dedup.size(), 0);
    for (size_t i = 0; i < n_sv; ++i) needed[i] = 1;
    for (i64 t : p.targets) {
        auto it = val_first.find(static_cast<uint64_t>(t));
        if (it == val_first.end()) return {};
        needed[it->second] = 1;
    }
    for (int i = static_cast<int>(dedup.size()) - 1; i >= static_cast<int>(n_sv); --i) {
        if (!needed[i]) continue;
        needed[dedup[i].p1] = 1;
        needed[dedup[i].p2] = 1;
    }

    std::vector<DagNode> pruned;
    pruned.reserve(dedup.size());
    std::vector<uint16_t> compact_map(dedup.size(), 0);
    for (size_t i = 0; i < dedup.size(); ++i) {
        if (!needed[i]) continue;
        compact_map[i] = static_cast<uint16_t>(pruned.size());
        DagNode dn = dedup[i];
        if (i >= n_sv) {
            dn.p1 = compact_map[dn.p1];
            dn.p2 = compact_map[dn.p2];
        }
        pruned.push_back(dn);
    }
    return pruned;
}

static std::vector<DagNode> prune_dag_only_dce(const Puzzle& p, const std::vector<DagNode>& raw) {
    const size_t n_sv = p.starting_values.size();
    if (raw.size() < n_sv) return {};

    std::unordered_map<uint64_t, uint16_t> first_val;
    first_val.reserve(raw.size() * 2 + 16);
    for (size_t i = 0; i < raw.size(); ++i) {
        if (i >= n_sv) {
            if (raw[i].op > 3 || raw[i].p1 >= i || raw[i].p2 >= i) return {};
            i64 chk = 0;
            if (!eval_op_safe(raw[i].op, static_cast<i64>(raw[raw[i].p1].val),
                              static_cast<i64>(raw[raw[i].p2].val), p.value_limit, chk) ||
                static_cast<uint64_t>(chk) != raw[i].val) {
                return {};
            }
        }
        if (first_val.find(raw[i].val) == first_val.end()) {
            first_val[raw[i].val] = static_cast<uint16_t>(i);
        }
    }

    std::vector<uint8_t> needed(raw.size(), 0);
    for (size_t i = 0; i < n_sv; ++i) needed[i] = 1;
    for (i64 t : p.targets) {
        auto it = first_val.find(static_cast<uint64_t>(t));
        if (it == first_val.end()) return {};
        needed[it->second] = 1;
    }
    for (int i = static_cast<int>(raw.size()) - 1; i >= static_cast<int>(n_sv); --i) {
        if (!needed[i]) continue;
        needed[raw[i].p1] = 1;
        needed[raw[i].p2] = 1;
    }

    std::vector<DagNode> pruned;
    pruned.reserve(raw.size());
    std::vector<uint16_t> compact_map(raw.size(), 0);
    for (size_t i = 0; i < raw.size(); ++i) {
        if (!needed[i]) continue;
        compact_map[i] = static_cast<uint16_t>(pruned.size());
        DagNode dn = raw[i];
        if (i >= n_sv) {
            dn.p1 = compact_map[dn.p1];
            dn.p2 = compact_map[dn.p2];
        }
        pruned.push_back(dn);
    }
    return pruned;
}

// Lift any valid 48-register program into a canonical Value-DAG
static std::vector<DagNode> lift_program_to_dag(const Puzzle& p, const std::vector<Instr>& prog,
                                                bool dedup = true) {
    const int R = p.registers;
    const size_t n_sv = p.starting_values.size();
    if (R <= 0 || R > 64 || static_cast<int>(n_sv) > R) return {};

    std::vector<DagNode> raw;
    raw.reserve(n_sv + prog.size());
    std::array<int, 64> reg_node;
    reg_node.fill(-1);
    std::array<i64, 64> reg_val{};

    for (size_t i = 0; i < n_sv; ++i) {
        raw.push_back(DagNode{static_cast<uint64_t>(p.starting_values[i]), 0, 0, OP_INPUT});
        reg_node[i] = static_cast<int>(i);
        reg_val[i] = p.starting_values[i];
    }

    for (const Instr& ins : prog) {
        if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R) return {};
        int n1 = reg_node[ins.i];
        int n2 = reg_node[ins.j];
        if (n1 < 0 || n2 < 0) return {};
        i64 res = 0;
        if (!eval_op_safe(ins.op, reg_val[ins.i], reg_val[ins.j], p.value_limit, res)) return {};
        uint16_t nid = static_cast<uint16_t>(raw.size());
        raw.push_back(DagNode{static_cast<uint64_t>(res), static_cast<uint16_t>(n1),
                              static_cast<uint16_t>(n2), ins.op});
        reg_node[ins.d] = nid;
        reg_val[ins.d] = res;
    }
    return dedup ? prune_and_dedup_dag(p, raw) : prune_dag_only_dce(p, raw);
}

// ============================================================================
// 4. Upgraded Register-Pressure-Aware 48-Reg Scheduler (schedule_dag_to_48)
// ============================================================================

struct ScheduleResult {
    bool valid = false;
    std::vector<Instr> program;
    int peak_live = 0;
    bool used_spill = false;
};

static ScheduleResult schedule_pruned_dag(const Puzzle& p, const std::vector<DagNode>& dag,
                                          u64 rng_seed, bool allow_spill) {
    ScheduleResult out;
    if (dag.empty()) return out;

    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int R = p.registers;

    if (N == n_sv) {
        out.valid = verify_program_exact(p, {});
        out.peak_live = 0;
        return out;
    }

    std::vector<std::vector<int>> consumers(N);
    std::vector<int> init_rem_consumers(N, 0);
    for (int u = n_sv; u < N; ++u) {
        int p1 = dag[u].p1;
        int p2 = dag[u].p2;
        consumers[p1].push_back(u);
        ++init_rem_consumers[p1];
        if (p2 != p1) {
            consumers[p2].push_back(u);
            ++init_rem_consumers[p2];
        }
    }

    // Ershov / Sethi-Ullman register weight & subtree size
    std::vector<int> ershov(N, 1);
    std::vector<int> cone_sz(N, 0);
    for (int u = n_sv; u < N; ++u) {
        int e1 = ershov[dag[u].p1];
        int e2 = ershov[dag[u].p2];
        ershov[u] = (e1 == e2) ? (e1 + 1) : std::max(e1, e2);
        cone_sz[u] = 1 + cone_sz[dag[u].p1] + ((dag[u].p2 != dag[u].p1) ? cone_sz[dag[u].p2] : 0);
        if (cone_sz[u] > 10000) cone_sz[u] = 10000;
    }

    // Distance to nearest leaf (for Consumer-Pulling / Tight-Live-Range heuristic)
    std::vector<int> dist_to_leaf(N, INF_INT);
    for (int u = N - 1; u >= 0; --u) {
        if (init_rem_consumers[u] == 0) {
            dist_to_leaf[u] = 0;
        } else {
            int md = INF_INT;
            for (int c : consumers[u]) {
                if (dist_to_leaf[c] + 1 < md) md = dist_to_leaf[c] + 1;
            }
            dist_to_leaf[u] = md;
        }
    }

    auto simulate_order_no_spill = [&](const std::vector<int>& order,
                                       std::vector<Instr>& prog_out) -> int {
        std::vector<int> rem_c = init_rem_consumers;
        std::vector<int> reg_of(N, -1);
        std::array<int, 64> node_in_reg;
        node_in_reg.fill(-1);

        int live = 0;
        for (int i = 0; i < n_sv; ++i) {
            if (rem_c[i] > 0) {
                reg_of[i] = i;
                node_in_reg[i] = i;
                ++live;
            }
        }
        int peak = live;
        prog_out.clear();
        prog_out.reserve(order.size());

        for (int u : order) {
            int p1 = dag[u].p1;
            int p2 = dag[u].p2;
            int r1 = reg_of[p1];
            int r2 = reg_of[p2];

            int freed = 0;
            int dead_reg = -1;
            --rem_c[p1];
            if (rem_c[p1] == 0) {
                ++freed;
                dead_reg = r1;
            }
            if (p2 != p1) {
                --rem_c[p2];
                if (rem_c[p2] == 0) {
                    ++freed;
                    if (dead_reg == -1) dead_reg = r2;
                }
            }

            int peak_u = live + (freed == 0 ? 1 : 0);
            if (peak_u > peak) peak = peak_u;

            if (peak <= R) {
                int dst = dead_reg;
                if (dst == -1) {
                    for (int r = 0; r < R; ++r) {
                        if (node_in_reg[r] == -1) {
                            dst = r;
                            break;
                        }
                    }
                }
                if (dst == -1 || r1 < 0 || r2 < 0) {
                    peak = std::max(peak, R + 1);
                } else {
                    prog_out.push_back(Instr{dag[u].op, static_cast<uint8_t>(r1),
                                             static_cast<uint8_t>(r2), static_cast<uint8_t>(dst)});
                    if (rem_c[p1] == 0 && r1 >= 0) {
                        node_in_reg[r1] = -1;
                        reg_of[p1] = -1;
                    }
                    if (p2 != p1 && rem_c[p2] == 0 && r2 >= 0) {
                        node_in_reg[r2] = -1;
                        reg_of[p2] = -1;
                    }
                    if (rem_c[u] > 0) {
                        reg_of[u] = dst;
                        node_in_reg[dst] = u;
                    } else {
                        node_in_reg[dst] = -1;
                        reg_of[u] = -1;
                    }
                }
            }
            live = live - freed + (rem_c[u] > 0 ? 1 : 0);
        }
        return peak;
    };

    // Modes:
    //   0 = Greedy Min-Live-Delta (freeing parents on last consumer; ties by min rem_c / fanout)
    //   1 = Consumer-Pulling / Tight-Live-Range (pull leaf chains immediately after last dep ready)
    //   2 = Ershov-pressure hybrid
    //   3 = Randomized pressure-aware tie-breaking
    auto build_greedy_order = [&](int mode, FastRng& rng, double noise_scale) -> std::vector<int> {
        std::vector<int> indeg(N, 0);
        std::vector<int> rem_c = init_rem_consumers;
        std::vector<int> ready_age(N, 0);
        std::vector<int> ready;
        ready.reserve(N);

        int live = 0;
        for (int i = 0; i < n_sv; ++i) {
            if (rem_c[i] > 0) ++live;
        }
        for (int u = n_sv; u < N; ++u) {
            indeg[u] = (dag[u].p1 >= n_sv ? 1 : 0) +
                       ((dag[u].p2 != dag[u].p1 && dag[u].p2 >= n_sv) ? 1 : 0);
            if (indeg[u] == 0) ready.push_back(u);
        }

        std::vector<double> rand_tie(N, 0.0);
        if (noise_scale > 0.0) {
            for (int u = n_sv; u < N; ++u) rand_tie[u] = rng.uniform01() * noise_scale;
        }

        std::vector<int> order;
        order.reserve(N - n_sv);
        int step_tick = 1;

        while (!ready.empty()) {
            int best_pos = 0;
            double best_key = 1e30;

            for (size_t idx = 0; idx < ready.size(); ++idx) {
                int u = ready[idx];
                int p1 = dag[u].p1;
                int p2 = dag[u].p2;
                int freed = (rem_c[p1] == 1 ? 1 : 0) + ((p2 != p1 && rem_c[p2] == 1) ? 1 : 0);
                int stays = (rem_c[u] > 0 ? 1 : 0);
                int delta = stays - freed;  // -2..+1
                int peak_u = live + (freed == 0 ? 1 : 0);
                int min_prem = std::min(rem_c[p1], rem_c[p2]);
                int sum_prem = rem_c[p1] + ((p2 != p1) ? rem_c[p2] : 0);
                int parent_fanout = init_rem_consumers[p1] + ((p2 != p1) ? init_rem_consumers[p2] : 0);

                double key = 0.0;
                if (peak_u > R) key += 100000.0 * (peak_u - R);

                if (mode == 0) {
                    // Heuristic 1: Greedy Min-Live-Delta (ties by min rem_c / highest live fanout)
                    key += delta * 1000.0 + min_prem * 14.0 + sum_prem * 2.0 -
                           static_cast<double>(parent_fanout) * 0.4 +
                           static_cast<double>(rem_c[u]) * 1.5;
                } else if (mode == 1) {
                    // Heuristic 3: Consumer-Pulling / Tight-Live-Range
                    // Immediately pull leaf targets and freshly-unblocked tight chains!
                    bool is_leaf = (rem_c[u] == 0);
                    double leaf_bonus = is_leaf ? -1600.0 : 0.0;
                    double chain_pull = static_cast<double>(std::min(dist_to_leaf[u], 16)) * 28.0;
                    double recency_pull = -static_cast<double>(ready_age[u]) * 1.8;
                    key += delta * 1200.0 + leaf_bonus + chain_pull + recency_pull + min_prem * 12.0;
                } else if (mode == 2) {
                    // Heavy-Ershov first while live is low, freeing-first when live is high
                    double pressure = (live >= R - 8) ? 2200.0 : 450.0;
                    key += delta * pressure - static_cast<double>(ershov[u]) * 45.0 +
                           min_prem * 8.0 + static_cast<double>(rem_c[u]) * 1.0;
                } else {
                    // Randomized pressure-aware tie-breaking
                    double pressure = (live >= R - 6) ? 2600.0 : 900.0;
                    key += delta * pressure + min_prem * 10.0 +
                           static_cast<double>(std::min(dist_to_leaf[u], 12)) * 6.0 +
                           static_cast<double>(rem_c[u]) * 1.2 + rand_tie[u] * 140.0;
                }

                if (key < best_key) {
                    best_key = key;
                    best_pos = static_cast<int>(idx);
                }
            }

            int u = ready[best_pos];
            ready[best_pos] = ready.back();
            ready.pop_back();
            order.push_back(u);

            int p1 = dag[u].p1;
            int p2 = dag[u].p2;
            int freed = 0;
            --rem_c[p1];
            if (rem_c[p1] == 0) ++freed;
            if (p2 != p1) {
                --rem_c[p2];
                if (rem_c[p2] == 0) ++freed;
            }
            live = live - freed + (rem_c[u] > 0 ? 1 : 0);

            ++step_tick;
            for (int v : consumers[u]) {
                if (--indeg[v] == 0) {
                    ready_age[v] = step_tick;
                    ready.push_back(v);
                }
            }
        }
        return order;
    };

    // Heuristic 2: Sethi-Ullman / Ershov heavy-subtree-first (and light-first) iterative DFS
    auto build_dfs_order = [&](bool heavy_first) -> std::vector<int> {
        std::vector<int> roots;
        for (int u = n_sv; u < N; ++u) {
            if (init_rem_consumers[u] == 0) roots.push_back(u);
        }
        std::sort(roots.begin(), roots.end(), [&](int a, int b) {
            if (ershov[a] != ershov[b]) {
                return heavy_first ? (ershov[a] > ershov[b]) : (ershov[a] < ershov[b]);
            }
            return heavy_first ? (cone_sz[a] > cone_sz[b]) : (cone_sz[a] < cone_sz[b]);
        });
        std::vector<uint8_t> vis(N, 0);
        for (int i = 0; i < n_sv; ++i) vis[i] = 1;
        std::vector<int> order;
        order.reserve(N - n_sv);

        std::vector<std::pair<int, uint8_t>> stk;
        stk.reserve(N);
        auto run_dfs = [&](int start) {
            if (vis[start]) return;
            stk.push_back({start, 0});
            while (!stk.empty()) {
                auto [u, state] = stk.back();
                stk.pop_back();
                if (state == 0) {
                    if (vis[u]) continue;
                    stk.push_back({u, 1});
                    int p1 = dag[u].p1;
                    int p2 = dag[u].p2;
                    if (p1 != p2) {
                        bool p1_first = heavy_first ? (ershov[p1] >= ershov[p2]) : (ershov[p1] <= ershov[p2]);
                        // Push second-to-visit first so first-to-visit pops first!
                        if (p1_first) {
                            if (!vis[p2]) stk.push_back({p2, 0});
                            if (!vis[p1]) stk.push_back({p1, 0});
                        } else {
                            if (!vis[p1]) stk.push_back({p1, 0});
                            if (!vis[p2]) stk.push_back({p2, 0});
                        }
                    } else {
                        if (!vis[p1]) stk.push_back({p1, 0});
                    }
                } else {
                    if (!vis[u]) {
                        vis[u] = 1;
                        order.push_back(u);
                    }
                }
            }
        };
        for (int r : roots) run_dfs(r);
        for (int u = n_sv; u < N; ++u) if (!vis[u]) run_dfs(u);
        return order;
    };

    int best_peak = INF_INT;
    std::vector<int> best_order;
    std::vector<int> pull_order;
    std::vector<Instr> cand_prog;

    auto try_order = [&](const std::vector<int>& ord) -> bool {
        if (static_cast<int>(ord.size()) != N - n_sv) return false;
        int pk = simulate_order_no_spill(ord, cand_prog);
        if (pk < best_peak) {
            best_peak = pk;
            best_order = ord;
        }
        if (pk <= R && verify_program_exact(p, cand_prog)) {
            out.valid = true;
            out.program = std::move(cand_prog);
            out.peak_live = pk;
            out.used_spill = false;
            return true;
        }
        return false;
    };

    FastRng rng(rng_seed ^ splitmix64(static_cast<u64>(N * 131 + p.targets.size())));
    if (try_order(build_greedy_order(0, rng, 0.0))) return out;
    if (try_order(build_dfs_order(true))) return out;
    pull_order = build_greedy_order(1, rng, 0.0);
    if (try_order(pull_order)) return out;
    if (try_order(build_dfs_order(false))) return out;
    if (try_order(build_greedy_order(2, rng, 0.0))) return out;
    {
        std::vector<int> chrono_ord;
        chrono_ord.reserve(N - n_sv);
        for (int u = n_sv; u < N; ++u) chrono_ord.push_back(u);
        if (try_order(chrono_ord)) return out;
    }

    // Up to 64 deterministic randomized tie-breaking trials if deterministic orders exceeded R
    for (int trial = 0; trial < 64; ++trial) {
        double noise = 0.20 + 0.14 * static_cast<double>(trial % 10);
        if (try_order(build_greedy_order(3, rng, noise))) return out;
    }

    out.peak_live = best_peak;
    if (!allow_spill) return out;

    // Minimum-recomputation-cost Spill/Recompute fallback (pinning live starting values)
    auto run_spill_on_order = [&](const std::vector<int>& order) -> std::vector<Instr> {
        if (static_cast<int>(order.size()) != N - n_sv) return {};

        std::vector<std::vector<int>> use_steps(N);
        for (int step = 0; step < static_cast<int>(order.size()); ++step) {
            int u = order[step];
            use_steps[dag[u].p1].push_back(step);
            if (dag[u].p2 != dag[u].p1) use_steps[dag[u].p2].push_back(step);
        }
        std::vector<int> use_ptr(N, 0);

        auto next_use_after = [&](int node, int cur_step) -> int {
            auto& v = use_steps[node];
            while (use_ptr[node] < static_cast<int>(v.size()) && v[use_ptr[node]] <= cur_step) {
                ++use_ptr[node];
            }
            return (use_ptr[node] < static_cast<int>(v.size())) ? v[use_ptr[node]] : INF_INT;
        };

        auto rem_uses_after = [&](int node, int cur_step) -> int {
            auto& v = use_steps[node];
            while (use_ptr[node] < static_cast<int>(v.size()) && v[use_ptr[node]] <= cur_step) {
                ++use_ptr[node];
            }
            return static_cast<int>(v.size()) - use_ptr[node];
        };

        std::vector<int> reg_of(N, -1);
        std::array<int, 64> node_in_reg;
        node_in_reg.fill(-1);
        u64 base_pinned = 0ULL;
        for (int i = 0; i < n_sv; ++i) {
            if (!use_steps[i].empty()) {
                reg_of[i] = i;
                node_in_reg[i] = i;
                base_pinned |= (1ULL << i);
            }
        }

        int spill_ok = 1;
        std::vector<Instr> spill_prog;
        spill_prog.reserve(order.size() + 64);

        auto dynamic_recompute_cost = [&](int start_nd) -> int {
            int stk[16];
            int seen[16];
            int top = 0, nseen = 0, cost = 0;
            stk[top++] = start_nd;
            while (top > 0 && cost < 12) {
                int cur = stk[--top];
                if (cur < n_sv) continue;
                bool dup = false;
                for (int k = 0; k < nseen; ++k) if (seen[k] == cur) { dup = true; break; }
                if (dup) continue;
                if (nseen < 16) seen[nseen++] = cur;
                ++cost;
                int p1 = dag[cur].p1, p2 = dag[cur].p2;
                if (reg_of[p1] < 0 && top < 16) stk[top++] = p1;
                if (p2 != p1 && reg_of[p2] < 0 && top < 16) stk[top++] = p2;
            }
            return cost;
        };

        auto pick_victim_reg = [&](u64 pinned_mask, int cur_step) -> int {
            for (int r = 0; r < R; ++r) {
                if (node_in_reg[r] == -1 && !(pinned_mask & (1ULL << r))) return r;
            }
            for (int r = 0; r < R; ++r) {
                if (pinned_mask & (1ULL << r)) continue;
                int nd = node_in_reg[r];
                if (nd >= n_sv && next_use_after(nd, cur_step) == INF_INT) return r;
            }
            int best_r = -1;
            double best_evict_score = 1e30;
            for (int r = 0; r < R; ++r) {
                if (pinned_mask & (1ULL << r)) continue;
                int nd = node_in_reg[r];
                if (nd < n_sv) continue;
                int nu = next_use_after(nd, cur_step);
                int ru = std::max(1, rem_uses_after(nd, cur_step));
                int rc = dynamic_recompute_cost(nd);
                double sc = static_cast<double>(rc) * (1.0 + 0.35 * static_cast<double>(std::min(ru, 8))) * 1000.0 -
                            static_cast<double>(nu) * 3.0;
                if (sc < best_evict_score) {
                    best_evict_score = sc;
                    best_r = r;
                }
            }
            return best_r;
        };

        std::function<int(int, u64, int, int)> ensure_in_reg = [&](int u, u64 pinned_mask,
                                                                   int cur_step, int depth) -> int {
            if (!spill_ok) return -1;
            if (reg_of[u] >= 0) return reg_of[u];
            if (u < n_sv || depth > 42 || static_cast<int>(spill_prog.size()) >= MAX_INSTRUCTIONS - 32) {
                spill_ok = 0;
                return -1;
            }
            int p1 = dag[u].p1;
            int p2 = dag[u].p2;
            int first_p = p1, second_p = p2;
            if (p1 != p2 && ershov[p2] > ershov[p1]) std::swap(first_p, second_p);

            int r_first = ensure_in_reg(first_p, pinned_mask, cur_step, depth + 1);
            if (r_first < 0) return -1;
            u64 pin2 = pinned_mask | (1ULL << r_first);

            int r_second = r_first;
            if (second_p != first_p) {
                r_second = ensure_in_reg(second_p, pin2, cur_step, depth + 1);
                if (r_second < 0) return -1;
            }
            int r1 = (first_p == p1) ? r_first : r_second;
            int r2 = (first_p == p1) ? r_second : r_first;

            int dst = -1;
            if (!(pinned_mask & (1ULL << r1)) && next_use_after(p1, cur_step) == INF_INT) {
                dst = r1;
            } else if (!(pinned_mask & (1ULL << r2)) && next_use_after(p2, cur_step) == INF_INT) {
                dst = r2;
            } else {
                u64 pin_both = pinned_mask | (1ULL << r1) | (1ULL << r2);
                dst = pick_victim_reg(pin_both, cur_step);
                if (dst < 0) {
                    if (!(pinned_mask & (1ULL << r1)) && p1 >= n_sv) dst = r1;
                    else if (!(pinned_mask & (1ULL << r2)) && p2 >= n_sv) dst = r2;
                    else dst = pick_victim_reg(pinned_mask, cur_step);
                }
            }
            if (dst < 0) {
                spill_ok = 0;
                return -1;
            }
            spill_prog.push_back(Instr{dag[u].op, static_cast<uint8_t>(r1),
                                       static_cast<uint8_t>(r2), static_cast<uint8_t>(dst)});
            int old_nd = node_in_reg[dst];
            if (old_nd >= 0) reg_of[old_nd] = -1;
            node_in_reg[dst] = u;
            reg_of[u] = dst;
            return dst;
        };

        for (int step = 0; step < static_cast<int>(order.size()) && spill_ok; ++step) {
            int u = order[step];
            if (reg_of[u] >= 0) continue;
            int d = ensure_in_reg(u, base_pinned, step, 0);
            if (d < 0) break;
            if (next_use_after(u, step) == INF_INT) {
                node_in_reg[d] = -1;
                reg_of[u] = -1;
            }
        }
        if (spill_ok && verify_program_exact(p, spill_prog)) return spill_prog;
        return {};
    };

    std::vector<Instr> sp1 = run_spill_on_order(best_order);
    std::vector<Instr> sp2 = (pull_order != best_order) ? run_spill_on_order(pull_order) : std::vector<Instr>{};
    if (!sp2.empty() && (sp1.empty() || sp2.size() < sp1.size())) sp1 = std::move(sp2);
    if (!sp1.empty()) {
        out.valid = true;
        out.program = std::move(sp1);
        out.peak_live = best_peak;
        out.used_spill = true;
    }
    return out;
}

static ScheduleResult schedule_dag_to_48(const Puzzle& p, const std::vector<DagNode>& raw_dag,
                                         u64 rng_seed = 42) {
    auto finalize = [&](ScheduleResult sr) -> ScheduleResult {
        if (!sr.valid) return sr;
        auto opt = post_cse_dce_program(p, sr.program);
        if (opt.size() < sr.program.size() && verify_program_exact(p, opt)) {
            sr.program = std::move(opt);
        }
        return sr;
    };

    auto dedup = prune_and_dedup_dag(p, raw_dag);
    if (dedup.empty()) return {};
    auto r1 = schedule_pruned_dag(p, dedup, rng_seed, false);
    if (r1.valid) return finalize(std::move(r1));

    auto nodedup = prune_dag_only_dce(p, raw_dag);
    if (!nodedup.empty() && nodedup.size() != dedup.size()) {
        auto r2 = schedule_pruned_dag(p, nodedup, rng_seed ^ 0x55AA55AAULL, false);
        if (r2.valid) return finalize(std::move(r2));
    }

    auto s1 = schedule_pruned_dag(p, dedup, rng_seed, true);
    if (!nodedup.empty() && nodedup.size() != dedup.size()) {
        auto s2 = schedule_pruned_dag(p, nodedup, rng_seed ^ 0x55AA55AAULL, true);
        if (s2.valid && (!s1.valid || s2.program.size() < s1.program.size())) {
            return finalize(std::move(s2));
        }
    }
    return finalize(std::move(s1));
}

// ============================================================================
// 5. Unbounded V_avail Flat R1 Table (262,144 slots = 4 MB) + 64 KB L1 Bloom
// ============================================================================

static inline uint32_t pack_r1_recipe(uint16_t u, uint16_t v, uint8_t op, uint8_t qual = 0) {
    return (static_cast<uint32_t>(u) & 1023U) |
           ((static_cast<uint32_t>(v) & 1023U) << 10) |
           ((static_cast<uint32_t>(op) & 3U) << 20) |
           ((static_cast<uint32_t>(qual) & 15U) << 22);
}

static inline void unpack_r1_recipe(uint32_t packed, uint16_t& u, uint16_t& v, uint8_t& op) {
    u = static_cast<uint16_t>(packed & 1023U);
    v = static_cast<uint16_t>((packed >> 10) & 1023U);
    op = static_cast<uint8_t>((packed >> 20) & 3U);
}

struct R1Workspace {
    static constexpr size_t HT_SIZE = 262144;  // 262,144 * 16 B = 4.0 MB / thread
    static constexpr size_t HT_MASK = HT_SIZE - 1;
    static constexpr size_t R1_CAP = 110000;
    static constexpr size_t R1_SORTED_CAP = 65536;
    static constexpr size_t BLOOM_WORDS = 8192;  // 8192 * 8 B = 64 KB L1 Bloom

    struct Slot {
        uint64_t val = 0;
        uint32_t packed = 0;
        uint32_t epoch = 0;
    };

    std::vector<Slot> slots;
    std::vector<uint64_t> bloom_vr1;
    std::vector<uint64_t> bloom_v;
    uint32_t cur_epoch = 1;

    // Indexed V_avail (<= 1024 nodes)
    std::vector<uint16_t> avail_dag_ids;  // avail idx -> D_base node index
    std::vector<i64> avail_vals;          // avail idx -> node val
    std::vector<int> avail_fanout;        // avail idx -> fanout weight (for low-pressure tie-break)
    std::vector<uint16_t> core_avail_ids; // V_core subset (<= 45 avail indices)
    std::vector<i64> v_sorted;
    std::unordered_map<i64, uint16_t> val_to_avail;

    std::vector<i64> r1_raw;
    std::vector<i64> r1_sorted;

    R1Workspace() : slots(HT_SIZE), bloom_vr1(BLOOM_WORDS, 0ULL), bloom_v(BLOOM_WORDS, 0ULL) {
        r1_raw.reserve(R1_CAP + 64);
        r1_sorted.reserve(R1_SORTED_CAP + 64);
        val_to_avail.reserve(2048);
    }

    inline void bloom_add_vr1(u64 x) {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 12) & (BLOOM_WORDS - 1));
        u64 mask = (1ULL << (h & 63ULL)) | (1ULL << ((h >> 6) & 63ULL));
        bloom_vr1[w] |= mask;
    }

    inline bool bloom_may_have_vr1(u64 x) const {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 12) & (BLOOM_WORDS - 1));
        u64 mask = (1ULL << (h & 63ULL)) | (1ULL << ((h >> 6) & 63ULL));
        return (bloom_vr1[w] & mask) == mask;
    }

    inline void bloom_add_v(u64 x) {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 12) & (BLOOM_WORDS - 1));
        u64 mask = (1ULL << (h & 63ULL)) | (1ULL << ((h >> 6) & 63ULL));
        bloom_v[w] |= mask;
    }

    inline bool bloom_may_have_v(u64 x) const {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 12) & (BLOOM_WORDS - 1));
        u64 mask = (1ULL << (h & 63ULL)) | (1ULL << ((h >> 6) & 63ULL));
        return (bloom_v[w] & mask) == mask;
    }

    inline bool has_v(i64 x) const {
        if (x < 1) return false;
        if (!bloom_may_have_v(static_cast<u64>(x))) return false;
        return val_to_avail.find(x) != val_to_avail.end();
    }

    inline int find_v_avail(i64 x) const {
        if (x < 1) return -1;
        if (!bloom_may_have_v(static_cast<u64>(x))) return -1;
        auto it = val_to_avail.find(x);
        return (it != val_to_avail.end()) ? static_cast<int>(it->second) : -1;
    }

    inline bool insert_r1(i64 val, uint16_t u, uint16_t v, uint8_t op, uint8_t qual) {
        if (r1_raw.size() >= R1_CAP) return false;
        u64 uv = static_cast<u64>(val);
        size_t idx = static_cast<size_t>(splitmix64(uv)) & HT_MASK;
        for (size_t probe = 0; probe < 16; ++probe) {
            Slot& s = slots[(idx + probe) & HT_MASK];
            if (s.epoch != cur_epoch) {
                s.epoch = cur_epoch;
                s.val = uv;
                s.packed = pack_r1_recipe(u, v, op, qual);
                r1_raw.push_back(val);
                bloom_add_vr1(uv);
                return true;
            }
            if (s.val == uv) {
                uint8_t old_q = static_cast<uint8_t>((s.packed >> 22) & 15U);
                if (qual > old_q) {
                    s.packed = pack_r1_recipe(u, v, op, qual);
                }
                return false;
            }
        }
        return false;
    }

    inline bool find_r1(i64 val, uint32_t& packed_out) const {
        if (val < 1) return false;
        u64 uv = static_cast<u64>(val);
        if (!bloom_may_have_vr1(uv)) return false;
        size_t idx = static_cast<size_t>(splitmix64(uv)) & HT_MASK;
        for (size_t probe = 0; probe < 16; ++probe) {
            const Slot& s = slots[(idx + probe) & HT_MASK];
            if (s.epoch != cur_epoch) return false;
            if (s.val == uv) {
                packed_out = s.packed;
                return true;
            }
        }
        return false;
    }

    inline bool contains_r1(i64 val) const {
        uint32_t dummy = 0;
        return find_r1(val, dummy);
    }

    void build_from_dag(const Puzzle& p, const std::vector<DagNode>& dag, bool core_only = false) {
        ++cur_epoch;
        if (cur_epoch == 0) {
            for (auto& s : slots) s.epoch = 0;
            cur_epoch = 1;
        }
        std::fill(bloom_vr1.begin(), bloom_vr1.end(), 0ULL);
        std::fill(bloom_v.begin(), bloom_v.end(), 0ULL);
        avail_dag_ids.clear();
        avail_vals.clear();
        avail_fanout.clear();
        core_avail_ids.clear();
        v_sorted.clear();
        val_to_avail.clear();
        r1_raw.clear();
        r1_sorted.clear();

        const int N = static_cast<int>(dag.size());
        const int n_sv = static_cast<int>(p.starting_values.size());
        const i64 vl = p.value_limit;

        // Compute fanout & target membership in D_base
        std::vector<int> fanout(N, 0);
        for (int i = n_sv; i < N; ++i) {
            ++fanout[dag[i].p1];
            if (dag[i].p2 != dag[i].p1) ++fanout[dag[i].p2];
        }
        std::unordered_set<i64> tset(p.targets.begin(), p.targets.end());

        // Compute node priority score (high fanout, starting values, small values, targets, recency)
        std::vector<std::pair<double, int>> scored;
        scored.reserve(N);
        std::array<int, 64> bcnt{};
        for (int i = 0; i < N; ++i) {
            i64 v = static_cast<i64>(dag[i].val);
            double sc = 0.0;
            if (i < n_sv) sc += 10000.0;
            if (tset.count(v)) sc += 300.0;
            sc += static_cast<double>(fanout[i]) * 180.0;
            if (v <= 64) sc += 250.0;
            else if (v <= 4096) sc += 120.0;
            int b = bitlen64(v);
            if (b < 64 && bcnt[b] < 3) {
                sc += 160.0;
                ++bcnt[b];
            }
            sc += static_cast<double>(i) * 0.25;
            scored.push_back({sc, i});
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });

        const int core_cap = std::min(45, std::max(4, p.registers - 3));
        const int max_avail = core_only ? core_cap : 1024;
        const int take = std::min<int>(N, max_avail);

        for (int k = 0; k < take; ++k) {
            int nid = scored[k].second;
            i64 v = static_cast<i64>(dag[nid].val);
            if (val_to_avail.find(v) != val_to_avail.end()) continue;
            uint16_t aidx = static_cast<uint16_t>(avail_dag_ids.size());
            avail_dag_ids.push_back(static_cast<uint16_t>(nid));
            avail_vals.push_back(v);
            int fw = fanout[nid] + ((nid < n_sv) ? 4 : 0);
            avail_fanout.push_back(fw);
            val_to_avail[v] = aidx;
            v_sorted.push_back(v);
            bloom_add_v(static_cast<u64>(v));
            bloom_add_vr1(static_cast<u64>(v));
            if (static_cast<int>(core_avail_ids.size()) < core_cap) {
                core_avail_ids.push_back(aidx);
            }
        }
        std::sort(v_sorted.begin(), v_sorted.end());

        // Populate R1 in priority order:
        // Notice avail_vals is ALREADY sorted by priority (starting values, targets, high-fanout
        // hubs, small values, log-stratified scales first)!
        const size_t M = avail_vals.size();
        auto pair_qual = [&](size_t a, size_t b) -> uint8_t {
            int q = std::min(15, (avail_fanout[a] + avail_fanout[b]) / 2);
            return static_cast<uint8_t>(q);
        };

        // 1. Self-ops for all V_avail
        for (size_t a = 0; a < M; ++a) {
            i64 va = avail_vals[a];
            uint16_t ua = static_cast<uint16_t>(a);
            uint8_t q = pair_qual(a, a);
            i64 out = 0;
            if (eval_op_safe(OP_ADD, va, va, vl, out) && !has_v(out)) {
                insert_r1(out, ua, ua, OP_ADD, q);
            }
            if (eval_op_safe(OP_MUL, va, va, vl, out) && !has_v(out)) {
                insert_r1(out, ua, ua, OP_MUL, q);
            }
            if (!has_v(1)) {
                insert_r1(1, ua, ua, OP_DIV, q);
            }
        }

        // 2. Pairwise ops (a < b), naturally prioritizing Tier-0 hubs/SV/targets/log-scales first
        for (size_t a = 0; a < M && r1_raw.size() < R1_CAP; ++a) {
            i64 va = avail_vals[a];
            uint16_t ua = static_cast<uint16_t>(a);
            for (size_t b = a + 1; b < M && r1_raw.size() < R1_CAP; ++b) {
                i64 vb = avail_vals[b];
                uint16_t ub = static_cast<uint16_t>(b);
                uint8_t q = pair_qual(a, b);
                i64 out = 0;
                if (eval_op_safe(OP_ADD, va, vb, vl, out) && !has_v(out)) {
                    insert_r1(out, ua, ub, OP_ADD, q);
                }
                if (va > vb) {
                    if (eval_op_safe(OP_SUB, va, vb, vl, out) && !has_v(out)) {
                        insert_r1(out, ua, ub, OP_SUB, q);
                    }
                    if (vb > 1 && (va % vb) == 0 && !has_v(va / vb)) {
                        insert_r1(va / vb, ua, ub, OP_DIV, q);
                    }
                } else if (vb > va) {
                    if (eval_op_safe(OP_SUB, vb, va, vl, out) && !has_v(out)) {
                        insert_r1(out, ub, ua, OP_SUB, q);
                    }
                    if (va > 1 && (vb % va) == 0 && !has_v(vb / va)) {
                        insert_r1(vb / va, ub, ua, OP_DIV, q);
                    }
                }
                if (va > 1 && vb > 1 && eval_op_safe(OP_MUL, va, vb, vl, out) && !has_v(out)) {
                    insert_r1(out, ua, ub, OP_MUL, q);
                }
            }
        }

        // Build R1_sorted (<= 65,536 stratified values if larger)
        if (r1_raw.size() <= R1_SORTED_CAP) {
            r1_sorted = r1_raw;
            std::sort(r1_sorted.begin(), r1_sorted.end());
        } else {
            // Stratify by bit-length so every magnitude band stays dense
            std::array<std::vector<i64>, 64> buckets;
            for (i64 v : r1_raw) {
                int b = bitlen64(v);
                if (b < 64) buckets[b].push_back(v);
            }
            size_t total_selected = 0;
            size_t per_bucket_quota = R1_SORTED_CAP / 32;  // ~2048 per active band
            for (int b = 0; b < 64; ++b) {
                auto& bk = buckets[b];
                if (bk.empty()) continue;
                if (bk.size() <= per_bucket_quota) {
                    for (i64 v : bk) r1_sorted.push_back(v);
                    total_selected += bk.size();
                } else {
                    size_t stride = std::max<size_t>(1, bk.size() / per_bucket_quota);
                    for (size_t i = 0; i < bk.size() && total_selected < R1_SORTED_CAP; i += stride) {
                        r1_sorted.push_back(bk[i]);
                        ++total_selected;
                    }
                }
            }
            std::sort(r1_sorted.begin(), r1_sorted.end());
        }
    }
};

// ============================================================================
// 6. Rich Unbounded V_avail Target Repair Kernel (repair_target_on_dag)
// ============================================================================

struct RepairStep {
    i64 val = 0;
    i64 p1_val = 0;
    i64 p2_val = 0;
    uint8_t op = 0;
};

struct RepairResult {
    bool found = false;
    int cost = INF_INT;
    std::vector<RepairStep> steps;
};

struct TwoOpHit {
    bool found = false;
    uint32_t r1_packed = 0;
    i64 r1_val = 0;
    int v_avail = -1;  // -1 = self-op (u op u)
    uint8_t op2 = 0;
    bool u_is_left = true;
    int fanout_score = -1;
};

static inline TwoOpHit check_2op_on_ws(i64 T, const R1Workspace& ws, i64 vl) {
    TwoOpHit best;
    uint32_t pk = 0;

    auto eval_r1_fanout = [&](uint32_t packed) -> int {
        uint16_t u, v;
        uint8_t op;
        unpack_r1_recipe(packed, u, v, op);
        return ws.avail_fanout[u] + ws.avail_fanout[v];
    };

    // Self-ops on R1: u + u = T, u * u = T
    if ((T & 1LL) == 0 && ws.find_r1(T / 2, pk)) {
        best = TwoOpHit{true, pk, T / 2, -1, OP_ADD, true, eval_r1_fanout(pk) + 4};
    }
    i64 sq = exact_isqrt(T);
    if (sq > 1 && static_cast<i128>(sq) * sq == T && ws.find_r1(sq, pk)) {
        int sc = eval_r1_fanout(pk) + 4;
        if (!best.found || sc > best.fanout_score) {
            best = TwoOpHit{true, pk, sq, -1, OP_MUL, true, sc};
        }
    }

    const size_t M = ws.avail_vals.size();
    for (size_t vi = 0; vi < M; ++vi) {
        i64 v = ws.avail_vals[vi];
        int vf = ws.avail_fanout[vi];
        // u + v = T -> u = T - v
        if (T > v && ws.find_r1(T - v, pk)) {
            int sc = vf + eval_r1_fanout(pk);
            if (!best.found || sc > best.fanout_score) {
                best = TwoOpHit{true, pk, T - v, static_cast<int>(vi), OP_ADD, true, sc};
            }
        }
        // u - v = T -> u = T + v <= vl
        if (static_cast<i128>(T) + v <= vl && ws.find_r1(T + v, pk)) {
            int sc = vf + eval_r1_fanout(pk);
            if (!best.found || sc > best.fanout_score) {
                best = TwoOpHit{true, pk, T + v, static_cast<int>(vi), OP_SUB, true, sc};
            }
        }
        // v - u = T -> u = v - T
        if (v > T && ws.find_r1(v - T, pk)) {
            int sc = vf + eval_r1_fanout(pk);
            if (!best.found || sc > best.fanout_score) {
                best = TwoOpHit{true, pk, v - T, static_cast<int>(vi), OP_SUB, false, sc};
            }
        }
        // u * v = T -> u = T / v
        if (v > 1 && (T % v) == 0 && ws.find_r1(T / v, pk)) {
            int sc = vf + eval_r1_fanout(pk);
            if (!best.found || sc > best.fanout_score) {
                best = TwoOpHit{true, pk, T / v, static_cast<int>(vi), OP_MUL, true, sc};
            }
        }
        // u / v = T -> u = T * v <= vl
        if (v > 1 && static_cast<i128>(T) * v <= vl && ws.find_r1(T * v, pk)) {
            int sc = vf + eval_r1_fanout(pk);
            if (!best.found || sc > best.fanout_score) {
                best = TwoOpHit{true, pk, T * v, static_cast<int>(vi), OP_DIV, true, sc};
            }
        }
        // v / u = T -> u = v / T
        if (v > T && (v % T) == 0 && ws.find_r1(v / T, pk)) {
            int sc = vf + eval_r1_fanout(pk);
            if (!best.found || sc > best.fanout_score) {
                best = TwoOpHit{true, pk, v / T, static_cast<int>(vi), OP_DIV, false, sc};
            }
        }
    }
    return best;
}

static inline void emit_r1_step(const R1Workspace& ws, uint32_t packed, i64 val,
                                std::vector<RepairStep>& out) {
    uint16_t u, v;
    uint8_t op;
    unpack_r1_recipe(packed, u, v, op);
    out.push_back(RepairStep{val, ws.avail_vals[u], ws.avail_vals[v], op});
}

static inline void emit_2op_steps(const R1Workspace& ws, i64 T, const TwoOpHit& hit,
                                  std::vector<RepairStep>& out) {
    emit_r1_step(ws, hit.r1_packed, hit.r1_val, out);
    if (hit.v_avail < 0) {
        out.push_back(RepairStep{T, hit.r1_val, hit.r1_val, hit.op2});
    } else {
        i64 vv = ws.avail_vals[hit.v_avail];
        if (hit.u_is_left) out.push_back(RepairStep{T, hit.r1_val, vv, hit.op2});
        else out.push_back(RepairStep{T, vv, hit.r1_val, hit.op2});
    }
}

// Validate & deduplicate a repair chain against D_base (strict acyclicity & exact op count)
static int finalize_and_verify_chain(const R1Workspace& ws, i64 T, i64 vl,
                                     const std::vector<RepairStep>& raw,
                                     std::vector<RepairStep>& clean_out) {
    clean_out.clear();
    if (ws.has_v(T)) return 0;
    std::unordered_set<i64> have;
    have.reserve(raw.size() * 2 + 16);
    for (const auto& st : raw) {
        if (ws.has_v(st.val) || have.count(st.val)) continue;
        if (!ws.has_v(st.p1_val) && !have.count(st.p1_val)) return INF_INT;
        if (!ws.has_v(st.p2_val) && !have.count(st.p2_val)) return INF_INT;
        i64 chk = 0;
        if (!eval_op_safe(st.op, st.p1_val, st.p2_val, vl, chk) || chk != st.val) return INF_INT;
        clean_out.push_back(st);
        have.insert(st.val);
        if (st.val == T) return static_cast<int>(clean_out.size());
    }
    return have.count(T) ? static_cast<int>(clean_out.size()) : INF_INT;
}

// Append verified RepairSteps onto a DAG (returns false if any step fails)
static bool append_repair_to_dag(std::vector<DagNode>& dag, const std::vector<RepairStep>& steps,
                                 i64 vl) {
    std::unordered_map<i64, uint16_t> val_to_node;
    val_to_node.reserve(dag.size() * 2 + steps.size() * 2 + 16);
    for (size_t i = 0; i < dag.size(); ++i) {
        i64 v = static_cast<i64>(dag[i].val);
        if (val_to_node.find(v) == val_to_node.end()) {
            val_to_node[v] = static_cast<uint16_t>(i);
        }
    }
    for (const auto& st : steps) {
        if (val_to_node.find(st.val) != val_to_node.end()) continue;
        auto it1 = val_to_node.find(st.p1_val);
        auto it2 = val_to_node.find(st.p2_val);
        if (it1 == val_to_node.end() || it2 == val_to_node.end()) return false;
        i64 chk = 0;
        if (!eval_op_safe(st.op, st.p1_val, st.p2_val, vl, chk) || chk != st.val) return false;
        uint16_t nid = static_cast<uint16_t>(dag.size());
        dag.push_back(DagNode{static_cast<uint64_t>(st.val), it1->second, it2->second, st.op});
        val_to_node[st.val] = nid;
    }
    return true;
}

// Fast two-pointer R1 op R1 scan (3-op exact + crossing 4-op (R1 op R1) +- V & 5-op (R1 op R1) +- R1)
static void scan_r1_op_r1_mitm(i64 T, const R1Workspace& ws, i64 vl, int& best_cost,
                               std::vector<RepairStep>& best_steps, bool allow_cross_45 = true) {
    if (best_cost <= 3 || ws.r1_sorted.empty()) return;
    const auto& R1s = ws.r1_sorted;
    const int M = static_cast<int>(R1s.size());

    auto commit_raw = [&](const std::vector<RepairStep>& raw) {
        if (static_cast<int>(raw.size()) >= best_cost) return;
        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
        if (c < best_cost) {
            best_cost = c;
            best_steps = std::move(clean);
        }
    };

    auto check_crossing_residual = [&](i64 a, i64 b, uint8_t op_ab, i64 ab_val) {
        if (!allow_cross_45 || best_cost <= 4) return;
        if (ab_val < 1 || ab_val > vl || ab_val == T) return;
        i64 rem = (ab_val > T) ? (ab_val - T) : (T - ab_val);
        uint8_t fix_op = (ab_val > T) ? OP_SUB : OP_ADD;

        // 4-op: (a op b) +- v
        if (ws.has_v(rem)) {
            uint32_t pka = 0, pkb = 0;
            if (ws.find_r1(a, pka) && ws.find_r1(b, pkb)) {
                std::vector<RepairStep> raw;
                raw.reserve(4);
                emit_r1_step(ws, pka, a, raw);
                if (b != a) emit_r1_step(ws, pkb, b, raw);
                raw.push_back(RepairStep{ab_val, a, b, op_ab});
                raw.push_back(RepairStep{T, ab_val, rem, fix_op});
                commit_raw(raw);
            }
            return;
        }
        // 5-op: (a op b) +- r1
        if (best_cost > 5 && ws.contains_r1(rem)) {
            uint32_t pka = 0, pkb = 0, pkr = 0;
            if (ws.find_r1(a, pka) && ws.find_r1(b, pkb) && ws.find_r1(rem, pkr)) {
                std::vector<RepairStep> raw;
                raw.reserve(5);
                emit_r1_step(ws, pka, a, raw);
                if (b != a) emit_r1_step(ws, pkb, b, raw);
                raw.push_back(RepairStep{ab_val, a, b, op_ab});
                emit_r1_step(ws, pkr, rem, raw);
                raw.push_back(RepairStep{T, ab_val, rem, fix_op});
                commit_raw(raw);
            }
        }
    };

    // 1. Addition: a + b == T (with crossing check for (a+b) +- V / R1)
    {
        auto it = std::lower_bound(R1s.begin(), R1s.end(), T);
        int hi = static_cast<int>(it - R1s.begin()) - 1;
        if (allow_cross_45 && hi + 1 < M) ++hi;
        int lo = 0;
        int prev_sign = 0;
        while (lo <= hi && best_cost > 3) {
            i128 s128 = static_cast<i128>(R1s[lo]) + static_cast<i128>(R1s[hi]);
            if (s128 == T) {
                uint32_t pka = 0, pkb = 0;
                if (ws.find_r1(R1s[lo], pka) && ws.find_r1(R1s[hi], pkb)) {
                    std::vector<RepairStep> raw;
                    emit_r1_step(ws, pka, R1s[lo], raw);
                    if (R1s[hi] != R1s[lo]) emit_r1_step(ws, pkb, R1s[hi], raw);
                    raw.push_back(RepairStep{T, R1s[lo], R1s[hi], OP_ADD});
                    commit_raw(raw);
                    if (best_cost <= 3) return;
                }
                ++lo;
                --hi;
                prev_sign = 0;
            } else if (s128 < T) {
                if (allow_cross_45 && best_cost > 4 && prev_sign > 0) {
                    check_crossing_residual(R1s[lo], R1s[hi], OP_ADD, static_cast<i64>(s128));
                }
                prev_sign = -1;
                ++lo;
            } else {
                if (allow_cross_45 && best_cost > 4 && prev_sign < 0 && s128 <= vl) {
                    check_crossing_residual(R1s[lo], R1s[hi], OP_ADD, static_cast<i64>(s128));
                }
                prev_sign = 1;
                --hi;
            }
        }
    }
    if (best_cost <= 3) return;

    // 2. Subtraction: a - b == T (a = R1s[hi], b = R1s[lo])
    {
        int lo = 0;
        auto it = std::lower_bound(R1s.begin(), R1s.end(), T);
        int hi = static_cast<int>(it - R1s.begin());
        int prev_sign = 0;
        while (lo < M && hi < M && best_cost > 3) {
            if (hi <= lo) {
                hi = lo + 1;
                if (hi >= M) break;
            }
            i64 diff = R1s[hi] - R1s[lo];
            if (diff == T) {
                uint32_t pka = 0, pkb = 0;
                if (ws.find_r1(R1s[hi], pka) && ws.find_r1(R1s[lo], pkb)) {
                    std::vector<RepairStep> raw;
                    emit_r1_step(ws, pka, R1s[hi], raw);
                    emit_r1_step(ws, pkb, R1s[lo], raw);
                    raw.push_back(RepairStep{T, R1s[hi], R1s[lo], OP_SUB});
                    commit_raw(raw);
                    if (best_cost <= 3) return;
                }
                ++lo;
                ++hi;
                prev_sign = 0;
            } else if (diff < T) {
                if (allow_cross_45 && best_cost > 4 && prev_sign > 0 && diff > 0) {
                    check_crossing_residual(R1s[hi], R1s[lo], OP_SUB, diff);
                }
                prev_sign = -1;
                ++hi;
            } else {
                if (allow_cross_45 && best_cost > 4 && prev_sign < 0 && diff <= vl) {
                    check_crossing_residual(R1s[hi], R1s[lo], OP_SUB, diff);
                }
                prev_sign = 1;
                ++lo;
            }
        }
    }
    if (best_cost <= 3) return;

    // 3. Multiplication: a * b == T (with crossing check for a*b +- V / R1!)
    {
        auto it = std::lower_bound(R1s.begin(), R1s.end(), T);
        int hi = std::min(M - 1, static_cast<int>(it - R1s.begin()));
        int lo = 0;
        while (lo <= hi && best_cost > 3) {
            i64 a = R1s[lo];
            if (a < 2) {
                ++lo;
                continue;
            }
            while (hi >= lo && static_cast<i128>(a) * R1s[hi] > T) {
                --hi;
            }
            if (hi < lo) break;
            // Now a * R1s[hi] <= T, and if hi + 1 < M then a * R1s[hi + 1] > T!
            i128 p_lo = static_cast<i128>(a) * R1s[hi];
            if (p_lo == T) {
                uint32_t pka = 0, pkb = 0;
                if (ws.find_r1(a, pka) && ws.find_r1(R1s[hi], pkb)) {
                    std::vector<RepairStep> raw;
                    emit_r1_step(ws, pka, a, raw);
                    if (R1s[hi] != a) emit_r1_step(ws, pkb, R1s[hi], raw);
                    raw.push_back(RepairStep{T, a, R1s[hi], OP_MUL});
                    commit_raw(raw);
                    if (best_cost <= 3) return;
                }
            } else if (allow_cross_45 && best_cost > 4) {
                if (p_lo <= vl) {
                    check_crossing_residual(a, R1s[hi], OP_MUL, static_cast<i64>(p_lo));
                }
                if (hi + 1 < M) {
                    i128 p_hi = static_cast<i128>(a) * R1s[hi + 1];
                    if (p_hi <= vl) {
                        check_crossing_residual(a, R1s[hi + 1], OP_MUL, static_cast<i64>(p_hi));
                    }
                }
            }
            ++lo;
        }
    }
    if (best_cost <= 3) return;

    // 4. Exact Division: a / b == T -> a = b * T <= vl (b in R1_sorted, a in R1)
    for (int i = 0; i < M; ++i) {
        i64 b = R1s[i];
        if (b < 2) continue;
        i128 a128 = static_cast<i128>(b) * T;
        if (a128 > vl) break;
        i64 a = static_cast<i64>(a128);
        uint32_t pka = 0, pkb = 0;
        if (ws.find_r1(a, pka) && ws.find_r1(b, pkb)) {
            std::vector<RepairStep> raw;
            emit_r1_step(ws, pka, a, raw);
            emit_r1_step(ws, pkb, b, raw);
            raw.push_back(RepairStep{T, a, b, OP_DIV});
            commit_raw(raw);
            if (best_cost <= 3) return;
        }
    }
}

enum RepairBackType : uint8_t {
    RBT_ROOT = 0,
    RBT_ADD_V,
    RBT_SUB_V,
    RBT_RSUB_V,
    RBT_MUL_V,
    RBT_DIV_V,
    RBT_RDIV_V,
    RBT_DBL,
    RBT_SQR,
    RBT_ADD_R1,
    RBT_SUB_R1,
    RBT_RSUB_R1,
    RBT_MUL_R1,
    RBT_DIV_R1,
    RBT_QMUL_ADD_V,
    RBT_QMUL_SUB_V,
    RBT_R2_ADD_X,
    RBT_R2_SUB_X,
    RBT_QMUL_ADD_R1,
    RBT_QMUL_SUB_R1,
    RBT_R1MUL_ADD_V,
    RBT_R1MUL_SUB_V,
    RBT_R1MUL_ADD_R1,
    RBT_R1MUL_SUB_R1,
    RBT_R1R1_ADD_X,
    RBT_R1R1_SUB_X,
};

struct RepairBackNode {
    i64 val = 0;
    int g = 0;
    double f = 0.0;
    int parent_idx = -1;
    uint8_t btype = RBT_ROOT;
    uint16_t a1 = 0, a2 = 0;
    i64 r1_val = 0, r1b_val = 0;
    uint32_t r1_pk = 0, r1b_pk = 0;
};

static inline double approx_val_cost_ws(i64 d, const R1Workspace& ws) {
    if (d <= 0) return 0.0;
    if (ws.has_v(d)) return 0.0;
    if (ws.contains_r1(d)) return 1.0;
    if (d <= 32) return 2.0;
    return std::max(2.0, static_cast<double>(bitlen64(d)) / 5.4);
}

static RepairResult repair_target_on_dag(
    i64 T, const R1Workspace& ws, i64 vl, int budget, FactorCache& fcache,
    int beam_w = 800,
    std::chrono::steady_clock::time_point deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10)) {
    RepairResult res;
    if (T < 1 || T > vl || budget < 0) return res;

    // 0-op: T in V_avail
    if (ws.has_v(T)) {
        res.found = true;
        res.cost = 0;
        return res;
    }
    if (budget == 0) return res;

    // 1-op: T in R1
    uint32_t pk1 = 0;
    if (ws.find_r1(T, pk1)) {
        std::vector<RepairStep> raw;
        emit_r1_step(ws, pk1, T, raw);
        int c = finalize_and_verify_chain(ws, T, vl, raw, res.steps);
        if (c <= budget) {
            res.found = true;
            res.cost = c;
            return res;
        }
    }
    if (budget == 1) return res;

    // 2-op: R1 op V_avail (high-fanout tie-break)
    TwoOpHit hit2 = check_2op_on_ws(T, ws, vl);
    if (hit2.found) {
        std::vector<RepairStep> raw;
        emit_2op_steps(ws, T, hit2, raw);
        int c = finalize_and_verify_chain(ws, T, vl, raw, res.steps);
        if (c <= budget) {
            res.found = true;
            res.cost = c;
            return res;
        }
    }
    if (budget == 2) return res;

    int best_cost = budget + 1;
    std::vector<RepairStep> best_steps;

    auto try_commit = [&](const std::vector<RepairStep>& raw) {
        if (static_cast<int>(raw.size()) >= best_cost) return;
        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
        if (c < best_cost) {
            best_cost = c;
            best_steps = std::move(clean);
        }
    };

    // 3-op: (a) R1 op R1 Balanced Tree two-pointer scan (+ crossing 4/5-op residuals!)
    scan_r1_op_r1_mitm(T, ws, vl, best_cost, best_steps, budget >= 4);
    if (best_cost <= 3) {
        res.found = true;
        res.cost = best_cost;
        res.steps = std::move(best_steps);
        return res;
    }

    // 3-op / 4-op: (b) Exact division / divisor pre-transform T*d <= vl and T/d (d in V_avail)
    //                  tested against R1 op V_avail (3-op) and R1 op R1 (4-op)
    {
        const size_t M = ws.avail_vals.size();
        int r1r1_div_checks = 0;
        for (size_t di = 0; di < M && best_cost > 3; ++di) {
            i64 d = ws.avail_vals[di];
            if (d < 2) continue;
            // T * d <= vl -> build X = T * d, then T = X / d
            if (static_cast<i128>(T) * d <= vl) {
                i64 X = T * d;
                TwoOpHit h2 = check_2op_on_ws(X, ws, vl);
                if (h2.found) {
                    std::vector<RepairStep> raw;
                    emit_2op_steps(ws, X, h2, raw);
                    raw.push_back(RepairStep{T, X, d, OP_DIV});
                    try_commit(raw);
                    if (best_cost <= 3) break;
                } else if (best_cost > 4 && r1r1_div_checks < 6 && d <= 64) {
                    int sub_best = 4;  // want exact 3-op for X -> 4-op for T
                    std::vector<RepairStep> sub_steps;
                    scan_r1_op_r1_mitm(X, ws, vl, sub_best, sub_steps, false);
                    ++r1r1_div_checks;
                    if (sub_best <= 3) {
                        sub_steps.push_back(RepairStep{T, X, d, OP_DIV});
                        try_commit(sub_steps);
                    }
                }
            }
            // Exact T / d -> build X = T / d, then T = X * d
            if ((T % d) == 0) {
                i64 X = T / d;
                TwoOpHit h2 = check_2op_on_ws(X, ws, vl);
                if (h2.found) {
                    std::vector<RepairStep> raw;
                    emit_2op_steps(ws, X, h2, raw);
                    raw.push_back(RepairStep{T, X, d, OP_MUL});
                    try_commit(raw);
                    if (best_cost <= 3) break;
                } else if (best_cost > 4 && r1r1_div_checks < 10) {
                    int sub_best = 4;
                    std::vector<RepairStep> sub_steps;
                    scan_r1_op_r1_mitm(X, ws, vl, sub_best, sub_steps, false);
                    ++r1r1_div_checks;
                    if (sub_best <= 3) {
                        sub_steps.push_back(RepairStep{T, X, d, OP_MUL});
                        try_commit(sub_steps);
                    }
                }
            }
        }
        // Also 3-op check: T +- v hits 2-op (R1 op V) for v in V_avail
        if (best_cost > 3) {
            for (size_t vi = 0; vi < M && best_cost > 3; ++vi) {
                i64 v = ws.avail_vals[vi];
                if (T > v) {
                    TwoOpHit h2 = check_2op_on_ws(T - v, ws, vl);
                    if (h2.found) {
                        std::vector<RepairStep> raw;
                        emit_2op_steps(ws, T - v, h2, raw);
                        raw.push_back(RepairStep{T, T - v, v, OP_ADD});
                        try_commit(raw);
                        if (best_cost <= 3) break;
                    }
                }
                if (static_cast<i128>(T) + v <= vl) {
                    TwoOpHit h2 = check_2op_on_ws(T + v, ws, vl);
                    if (h2.found) {
                        std::vector<RepairStep> raw;
                        emit_2op_steps(ws, T + v, h2, raw);
                        raw.push_back(RepairStep{T, T + v, v, OP_SUB});
                        try_commit(raw);
                        if (best_cost <= 3) break;
                    }
                }
                if (v > T) {
                    TwoOpHit h2 = check_2op_on_ws(v - T, ws, vl);
                    if (h2.found) {
                        std::vector<RepairStep> raw;
                        emit_2op_steps(ws, v - T, h2, raw);
                        raw.push_back(RepairStep{T, v, v - T, OP_SUB});
                        try_commit(raw);
                        if (best_cost <= 3) break;
                    }
                }
            }
        }
    }

    if (best_cost <= 3 || budget == 3) {
        if (best_cost <= budget) {
            res.found = true;
            res.cost = best_cost;
            res.steps = std::move(best_steps);
        }
        return res;
    }

    // 4..6-op (a): Bounded Miller-Rabin + Brent Pollard's Rho Factor Splits on T, T+-v (V_core), T*d<=vl
    {
        auto factor_split_check = [&](i64 X, int extra_cost, i64 post_v, uint8_t post_op,
                                      bool x_is_left) {
            if (extra_cost + 3 >= best_cost || X < 16 || X > (1LL << 58)) return;
            const auto& pf = fcache.factor(static_cast<u64>(X), 150);
            if (pf.size() < 2 || pf.size() > 16) return;

            std::vector<i64> divs = {1};
            divs.reserve(64);
            for (u64 pr : pf) {
                size_t sz = divs.size();
                for (size_t k = 0; k < sz && divs.size() < 64; ++k) {
                    i128 nv = static_cast<i128>(divs[k]) * pr;
                    if (nv <= X && nv <= vl) divs.push_back(static_cast<i64>(nv));
                }
            }
            std::sort(divs.begin(), divs.end());
            divs.erase(std::unique(divs.begin(), divs.end()), divs.end());

            auto cheap_val = [&](i64 val, int max_c, std::vector<RepairStep>& out) -> int {
                out.clear();
                if (ws.has_v(val)) return 0;
                if (max_c < 1) return INF_INT;
                uint32_t pk = 0;
                if (ws.find_r1(val, pk)) {
                    emit_r1_step(ws, pk, val, out);
                    return 1;
                }
                if (max_c < 2) return INF_INT;
                TwoOpHit h2 = check_2op_on_ws(val, ws, vl);
                if (h2.found) {
                    emit_2op_steps(ws, val, h2, out);
                    return 2;
                }
                return INF_INT;
            };

            std::vector<RepairStep> sa, sb;
            for (i64 A : divs) {
                if (A <= 1 || static_cast<i128>(A) * A > X) continue;
                i64 B = X / A;
                if (B <= 1 || A * B != X) continue;
                int rem_b = best_cost - 1 - extra_cost - 1;
                if (rem_b < 0) break;
                int ca = cheap_val(A, std::min(2, rem_b), sa);
                if (ca > rem_b) continue;
                int cb = cheap_val(B, std::min(2, rem_b - ca), sb);
                if (ca + cb + 1 + extra_cost >= best_cost) continue;

                std::vector<RepairStep> raw = sa;
                raw.insert(raw.end(), sb.begin(), sb.end());
                raw.push_back(RepairStep{X, A, B, OP_MUL});
                if (extra_cost == 1) {
                    if (x_is_left) raw.push_back(RepairStep{T, X, post_v, post_op});
                    else raw.push_back(RepairStep{T, post_v, X, post_op});
                }
                try_commit(raw);
            }
        };

        factor_split_check(T, 0, 0, 0, true);
        if (best_cost > 4 && std::chrono::steady_clock::now() < deadline) {
            int checked = 0;
            for (uint16_t ci : ws.core_avail_ids) {
                if (checked >= 20 || best_cost <= 4) break;
                i64 v = ws.avail_vals[ci];
                if (T > v) {
                    factor_split_check(T - v, 1, v, OP_ADD, true);
                }
                if (static_cast<i128>(T) + v <= vl) {
                    factor_split_check(T + v, 1, v, OP_SUB, true);
                }
                if (v >= 2 && v <= 64 && static_cast<i128>(T) * v <= vl) {
                    factor_split_check(T * v, 1, v, OP_DIV, true);
                }
                ++checked;
            }
        }
    }

    if (best_cost <= 4 || std::chrono::steady_clock::now() >= deadline) {
        if (best_cost <= budget) {
            res.found = true;
            res.cost = best_cost;
            res.steps = std::move(best_steps);
        }
        return res;
    }

    // 4..budget-op (b): Multi-Root Wide V_avail Backward Beam (beam_w = 800 default)
    std::vector<RepairBackNode> pool;
    pool.reserve(4096);

    auto fast_h = [&](i64 x) -> double {
        if (ws.has_v(x)) return 0.0;
        if (ws.contains_r1(x)) return 1.0;
        double h = std::max(2.0, static_cast<double>(bitlen64(x)) / 5.7);
        auto it = std::lower_bound(ws.v_sorted.begin(), ws.v_sorted.end(), x);
        if (it != ws.v_sorted.end()) {
            double c = 1.0 + approx_val_cost_ws(*it - x, ws);
            if (c < h) h = c;
        }
        if (it != ws.v_sorted.begin()) {
            --it;
            double c = 1.0 + approx_val_cost_ws(x - *it, ws);
            if (c < h) h = c;
        }
        if (!ws.r1_sorted.empty()) {
            auto rit = std::lower_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), x);
            if (rit != ws.r1_sorted.end()) {
                double c = 2.0 + approx_val_cost_ws(*rit - x, ws);
                if (c < h) h = c;
            }
            if (rit != ws.r1_sorted.begin()) {
                --rit;
                double c = 2.0 + approx_val_cost_ws(x - *rit, ws);
                if (c < h) h = c;
            }
        }
        return h;
    };

    auto reconstruct_from = [&](int bidx, const std::vector<RepairStep>& term_steps) -> std::vector<RepairStep> {
        std::vector<RepairStep> chain = term_steps;
        int cur = bidx;
        while (cur >= 0 && pool[cur].parent_idx >= 0) {
            const RepairBackNode& bn = pool[cur];
            i64 x = bn.val;
            i64 pv = pool[bn.parent_idx].val;
            switch (bn.btype) {
                case RBT_ADD_V:
                    chain.push_back(RepairStep{pv, x, ws.avail_vals[bn.a1], OP_ADD});
                    break;
                case RBT_SUB_V:
                    chain.push_back(RepairStep{pv, x, ws.avail_vals[bn.a1], OP_SUB});
                    break;
                case RBT_RSUB_V:
                    chain.push_back(RepairStep{pv, ws.avail_vals[bn.a1], x, OP_SUB});
                    break;
                case RBT_MUL_V:
                    chain.push_back(RepairStep{pv, x, ws.avail_vals[bn.a1], OP_MUL});
                    break;
                case RBT_DIV_V:
                    chain.push_back(RepairStep{pv, x, ws.avail_vals[bn.a1], OP_DIV});
                    break;
                case RBT_RDIV_V:
                    chain.push_back(RepairStep{pv, ws.avail_vals[bn.a1], x, OP_DIV});
                    break;
                case RBT_DBL:
                    chain.push_back(RepairStep{pv, x, x, OP_ADD});
                    break;
                case RBT_SQR:
                    chain.push_back(RepairStep{pv, x, x, OP_MUL});
                    break;
                case RBT_ADD_R1:
                    emit_r1_step(ws, bn.r1_pk, bn.r1_val, chain);
                    chain.push_back(RepairStep{pv, x, bn.r1_val, OP_ADD});
                    break;
                case RBT_SUB_R1:
                    emit_r1_step(ws, bn.r1_pk, bn.r1_val, chain);
                    chain.push_back(RepairStep{pv, x, bn.r1_val, OP_SUB});
                    break;
                case RBT_RSUB_R1:
                    emit_r1_step(ws, bn.r1_pk, bn.r1_val, chain);
                    chain.push_back(RepairStep{pv, bn.r1_val, x, OP_SUB});
                    break;
                case RBT_MUL_R1:
                    emit_r1_step(ws, bn.r1_pk, bn.r1_val, chain);
                    chain.push_back(RepairStep{pv, x, bn.r1_val, OP_MUL});
                    break;
                case RBT_DIV_R1:
                    emit_r1_step(ws, bn.r1_pk, bn.r1_val, chain);
                    chain.push_back(RepairStep{pv, x, bn.r1_val, OP_DIV});
                    break;
                case RBT_QMUL_ADD_V: {
                    i64 v1 = ws.avail_vals[bn.a1], v2 = ws.avail_vals[bn.a2];
                    i64 mid = x * v1;
                    chain.push_back(RepairStep{mid, x, v1, OP_MUL});
                    chain.push_back(RepairStep{pv, mid, v2, OP_ADD});
                    break;
                }
                case RBT_QMUL_SUB_V: {
                    i64 v1 = ws.avail_vals[bn.a1], v2 = ws.avail_vals[bn.a2];
                    i64 mid = x * v1;
                    chain.push_back(RepairStep{mid, x, v1, OP_MUL});
                    chain.push_back(RepairStep{pv, mid, v2, OP_SUB});
                    break;
                }
                case RBT_R2_ADD_X: {
                    emit_r1_step(ws, bn.r1_pk, bn.r1_val, chain);
                    i64 v1 = ws.avail_vals[bn.a1];
                    i64 mid = bn.r1_val * v1;
                    chain.push_back(RepairStep{mid, bn.r1_val, v1, OP_MUL});
                    chain.push_back(RepairStep{pv, mid, x, OP_ADD});
                    break;
                }
                case RBT_R2_SUB_X: {
                    emit_r1_step(ws, bn.r1_pk, bn.r1_val, chain);
                    i64 v1 = ws.avail_vals[bn.a1];
                    i64 mid = bn.r1_val * v1;
                    chain.push_back(RepairStep{mid, bn.r1_val, v1, OP_MUL});
                    chain.push_back(RepairStep{pv, mid, x, OP_SUB});
                    break;
                }
                case RBT_QMUL_ADD_R1: {
                    emit_r1_step(ws, bn.r1_pk, bn.r1_val, chain);
                    i64 v1 = ws.avail_vals[bn.a1];
                    i64 mid = x * v1;
                    chain.push_back(RepairStep{mid, x, v1, OP_MUL});
                    chain.push_back(RepairStep{pv, mid, bn.r1_val, OP_ADD});
                    break;
                }
                case RBT_QMUL_SUB_R1: {
                    emit_r1_step(ws, bn.r1_pk, bn.r1_val, chain);
                    i64 v1 = ws.avail_vals[bn.a1];
                    i64 mid = x * v1;
                    chain.push_back(RepairStep{mid, x, v1, OP_MUL});
                    chain.push_back(RepairStep{pv, mid, bn.r1_val, OP_SUB});
                    break;
                }
                case RBT_R1MUL_ADD_V: {
                    emit_r1_step(ws, bn.r1_pk, bn.r1_val, chain);
                    i64 v1 = ws.avail_vals[bn.a1];
                    i64 mid = x * bn.r1_val;
                    chain.push_back(RepairStep{mid, x, bn.r1_val, OP_MUL});
                    chain.push_back(RepairStep{pv, mid, v1, OP_ADD});
                    break;
                }
                case RBT_R1MUL_SUB_V: {
                    emit_r1_step(ws, bn.r1_pk, bn.r1_val, chain);
                    i64 v1 = ws.avail_vals[bn.a1];
                    i64 mid = x * bn.r1_val;
                    chain.push_back(RepairStep{mid, x, bn.r1_val, OP_MUL});
                    chain.push_back(RepairStep{pv, mid, v1, OP_SUB});
                    break;
                }
                case RBT_R1MUL_ADD_R1: {
                    emit_r1_step(ws, bn.r1_pk, bn.r1_val, chain);
                    emit_r1_step(ws, bn.r1b_pk, bn.r1b_val, chain);
                    i64 mid = x * bn.r1_val;
                    chain.push_back(RepairStep{mid, x, bn.r1_val, OP_MUL});
                    chain.push_back(RepairStep{pv, mid, bn.r1b_val, OP_ADD});
                    break;
                }
                case RBT_R1MUL_SUB_R1: {
                    emit_r1_step(ws, bn.r1_pk, bn.r1_val, chain);
                    emit_r1_step(ws, bn.r1b_pk, bn.r1b_val, chain);
                    i64 mid = x * bn.r1_val;
                    chain.push_back(RepairStep{mid, x, bn.r1_val, OP_MUL});
                    chain.push_back(RepairStep{pv, mid, bn.r1b_val, OP_SUB});
                    break;
                }
                case RBT_R1R1_ADD_X: {
                    emit_r1_step(ws, bn.r1_pk, bn.r1_val, chain);
                    emit_r1_step(ws, bn.r1b_pk, bn.r1b_val, chain);
                    i64 mid = bn.r1_val * bn.r1b_val;
                    chain.push_back(RepairStep{mid, bn.r1_val, bn.r1b_val, OP_MUL});
                    chain.push_back(RepairStep{pv, mid, x, OP_ADD});
                    break;
                }
                case RBT_R1R1_SUB_X: {
                    emit_r1_step(ws, bn.r1_pk, bn.r1_val, chain);
                    emit_r1_step(ws, bn.r1b_pk, bn.r1b_val, chain);
                    i64 mid = bn.r1_val * bn.r1b_val;
                    chain.push_back(RepairStep{mid, bn.r1_val, bn.r1b_val, OP_MUL});
                    chain.push_back(RepairStep{pv, mid, x, OP_SUB});
                    break;
                }
                default:
                    break;
            }
            cur = bn.parent_idx;
        }
        return chain;
    };

    auto try_terminal = [&](int bidx, bool allow_3op) {
        const RepairBackNode& bn = pool[bidx];
        i64 x = bn.val;
        if (bn.g >= best_cost) return;

        if (ws.has_v(x)) {
            try_commit(reconstruct_from(bidx, {}));
            return;
        }
        uint32_t pk = 0;
        if (bn.g + 1 < best_cost && ws.find_r1(x, pk)) {
            std::vector<RepairStep> ts;
            emit_r1_step(ws, pk, x, ts);
            try_commit(reconstruct_from(bidx, ts));
            return;
        }
        if (bn.g + 2 < best_cost) {
            TwoOpHit h2 = check_2op_on_ws(x, ws, vl);
            if (h2.found) {
                std::vector<RepairStep> ts;
                emit_2op_steps(ws, x, h2, ts);
                try_commit(reconstruct_from(bidx, ts));
                return;
            }
        }
        if (allow_3op && bn.g + 3 < best_cost && !ws.r1_sorted.empty()) {
            // Fast closest-R1 check for x = r1_a +- r1_b
            auto it = std::lower_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), x);
            for (int dir = 0; dir < 2; ++dir) {
                auto jt = it;
                for (int stp = 0; stp < 4; ++stp) {
                    if (dir == 0) {
                        if (jt == ws.r1_sorted.end()) break;
                    } else {
                        if (jt == ws.r1_sorted.begin()) break;
                        --jt;
                    }
                    i64 a = *jt;
                    i64 d = (a > x) ? (a - x) : (x - a);
                    uint32_t pka = 0, pkd = 0;
                    if (d > 0 && ws.find_r1(d, pkd) && ws.find_r1(a, pka)) {
                        std::vector<RepairStep> ts;
                        emit_r1_step(ws, pka, a, ts);
                        emit_r1_step(ws, pkd, d, ts);
                        ts.push_back(RepairStep{x, a, d, (a > x) ? OP_SUB : OP_ADD});
                        try_commit(reconstruct_from(bidx, ts));
                        return;
                    }
                    if (dir == 0) ++jt;
                }
            }
        }
    };

    std::unordered_map<i64, int> best_g;
    best_g.reserve(4096);

    pool.push_back(RepairBackNode{T, 0, fast_h(T), -1, RBT_ROOT});
    best_g[T] = 0;
    std::vector<int> frontier = {0};

    auto push_node = [&](std::vector<int>& dst, i64 nx, int ng, int pidx, uint8_t bt,
                         uint16_t a1, uint16_t a2, i64 r1v, uint32_t r1pk,
                         i64 r1bv = 0, uint32_t r1bpk = 0, bool check_3op = false) {
        if (nx < 1 || nx > vl || ng >= best_cost) return;
        auto it = best_g.find(nx);
        if (it != best_g.end() && it->second <= ng) return;
        best_g[nx] = ng;
        double f = static_cast<double>(ng) + fast_h(nx);
        if (f >= static_cast<double>(best_cost) + 0.2) return;
        int nid = static_cast<int>(pool.size());
        pool.push_back(RepairBackNode{nx, ng, f, pidx, bt, a1, a2, r1v, r1bv, r1pk, r1bpk});
        try_terminal(nid, check_3op);
        if (ng + 1 < best_cost) dst.push_back(nid);
    };

    // Multi-root seeding: T*d <= vl, T/d, and unpruned |T - v| / T + v for V_avail
    {
        const size_t M = ws.avail_vals.size();
        for (size_t vi = 0; vi < M; ++vi) {
            i64 v = ws.avail_vals[vi];
            uint16_t ua = static_cast<uint16_t>(vi);
            if (v >= 2 && v <= 256 && static_cast<i128>(T) * v <= vl) {
                push_node(frontier, T * v, 1, 0, RBT_DIV_V, ua, 0, 0, 0, 0, 0, true);
            }
            if (v >= 2 && (T % v) == 0) {
                push_node(frontier, T / v, 1, 0, RBT_MUL_V, ua, 0, 0, 0, 0, 0, true);
            }
            if (T > v) {
                push_node(frontier, T - v, 1, 0, RBT_ADD_V, ua, 0, 0, 0, 0, 0, false);
            } else if (v > T) {
                push_node(frontier, v - T, 1, 0, RBT_RSUB_V, ua, 0, 0, 0, 0, 0, false);
            }
            if (static_cast<i128>(T) + v <= vl) {
                push_node(frontier, T + v, 1, 0, RBT_SUB_V, ua, 0, 0, 0, 0, 0, false);
            }
        }
    }

    // Pre-select log-stratified M in R1 across all bit-bands (~720 moduli)
    std::vector<i64> r1_moduli;
    if (!ws.r1_sorted.empty()) {
        static constexpr i64 BANDS[7] = {
            16LL, 256LL, 4096LL, 65536LL, 1048576LL, 16777216LL, 268435456LL
        };
        static constexpr size_t QUOTA[6] = {80, 120, 150, 150, 120, 80};
        r1_moduli.reserve(720);
        for (int b = 0; b < 6; ++b) {
            i64 lo = BANDS[b];
            i64 hi = std::min<i64>(BANDS[b + 1], T / 2);
            if (lo >= hi) break;
            auto lo_it = std::lower_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), lo);
            auto hi_it = std::upper_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), hi);
            size_t span = (hi_it > lo_it) ? static_cast<size_t>(hi_it - lo_it) : 0;
            if (span == 0) continue;
            size_t step = std::max<size_t>(1, span / QUOTA[b]);
            for (size_t off = 0; off < span; off += step) {
                r1_moduli.push_back(*(lo_it + static_cast<ptrdiff_t>(off)));
            }
        }
    }

    // Small V_avail indices for parity shifts
    std::vector<uint16_t> small_v;
    for (size_t i = 0; i < ws.avail_vals.size(); ++i) {
        if (ws.avail_vals[i] <= 4096) small_v.push_back(static_cast<uint16_t>(i));
    }

    const int max_depth = std::min(budget - 1, 9);
    const int eff_beam_w = std::max(64, beam_w);

    // Trim initial multi-root frontier to eff_beam_w
    if (static_cast<int>(frontier.size()) > eff_beam_w) {
        std::sort(frontier.begin(), frontier.end(), [&](int a, int b) {
            if (pool[a].f != pool[b].f) return pool[a].f < pool[b].f;
            return pool[a].val < pool[b].val;
        });
        frontier.resize(static_cast<size_t>(eff_beam_w));
    }

    for (int depth = 0; depth < max_depth && !frontier.empty(); ++depth) {
        if (best_cost <= depth + 2 || std::chrono::steady_clock::now() >= deadline) break;

        std::vector<int> next_frontier;
        next_frontier.reserve(frontier.size() * 8);

        for (size_t fi = 0; fi < frontier.size(); ++fi) {
            if ((fi & 63ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
            int bidx = frontier[fi];
            if (pool[bidx].g + 1 >= best_cost) continue;
            const i64 x = pool[bidx].val;
            const int g = pool[bidx].g;

            // 3-op R1 op R1 check on top frontier nodes
            if (fi < 16 && g + 3 < best_cost) {
                try_terminal(bidx, true);
                if (best_cost <= g + 3) continue;
            }

            // 1. Halving & exact square root
            if ((x & 1LL) == 0 && x > 2) {
                push_node(next_frontier, x / 2, g + 1, bidx, RBT_DBL, 0, 0, 0, 0);
            }
            i64 sq = exact_isqrt(x);
            if (sq > 1 && static_cast<i128>(sq) * sq == x) {
                push_node(next_frontier, sq, g + 1, bidx, RBT_SQR, 0, 0, 0, 0);
            }

            // 2. Closest V_avail +-
            {
                auto vit = std::lower_bound(ws.v_sorted.begin(), ws.v_sorted.end(), x);
                auto jt = vit;
                for (int k = 0; k < 3 && jt != ws.v_sorted.end(); ++k, ++jt) {
                    i64 v = *jt;
                    if (v > x) {
                        uint16_t ua = ws.val_to_avail.at(v);
                        push_node(next_frontier, v - x, g + 1, bidx, RBT_RSUB_V, ua, 0, 0, 0);
                        if (v % x == 0) {
                            push_node(next_frontier, v / x, g + 1, bidx, RBT_RDIV_V, ua, 0, 0, 0);
                        }
                    }
                }
                jt = vit;
                for (int k = 0; k < 3 && jt != ws.v_sorted.begin(); ++k) {
                    --jt;
                    i64 v = *jt;
                    if (v < x) {
                        uint16_t ua = ws.val_to_avail.at(v);
                        push_node(next_frontier, x - v, g + 1, bidx, RBT_ADD_V, ua, 0, 0, 0);
                    }
                }
            }

            // 3. Closest R1 +- (top 40 frontier nodes)
            if (fi < 40 && !ws.r1_sorted.empty() && g + 2 < best_cost) {
                auto rit = std::lower_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), x);
                auto jt = rit;
                for (int k = 0; k < 2 && jt != ws.r1_sorted.end(); ++k, ++jt) {
                    i64 rv = *jt;
                    uint32_t pk = 0;
                    if (rv > x && ws.find_r1(rv, pk)) {
                        push_node(next_frontier, rv - x, g + 2, bidx, RBT_RSUB_R1, 0, 0, rv, pk);
                    }
                }
                jt = rit;
                for (int k = 0; k < 2 && jt != ws.r1_sorted.begin(); ++k) {
                    --jt;
                    i64 rv = *jt;
                    uint32_t pk = 0;
                    if (rv < x && ws.find_r1(rv, pk)) {
                        push_node(next_frontier, x - rv, g + 2, bidx, RBT_ADD_R1, 0, 0, rv, pk);
                    }
                }
            }

            struct QMove {
                double rank;
                i64 nx;
                int ng;
                uint8_t bt;
                uint16_t a1, a2;
                i64 r1v, r1bv;
                uint32_t r1pk, r1bpk;
            };
            std::vector<QMove> qmoves;
            qmoves.reserve(40);

            // 4. V_avail divisors & near-multiples x = q*u +- rem (rem in V U R1)
            const size_t v_scan_lim = (fi < 48) ? ws.avail_vals.size()
                                                : std::min<size_t>(ws.avail_vals.size(), 64);
            for (size_t ui = 0; ui < v_scan_lim; ++ui) {
                i64 u = ws.avail_vals[ui];
                if (u < 2) continue;
                uint16_t u16 = static_cast<uint16_t>(ui);
                if (x > u && (x % u) == 0) {
                    push_node(next_frontier, x / u, g + 1, bidx, RBT_MUL_V, u16, 0, 0, 0);
                }
                if (u < x) {
                    i64 q0 = x / u;
                    i64 r0 = x - q0 * u;
                    if (r0 > 0) {
                        int ra = ws.find_v_avail(r0);
                        if (ra >= 0) {
                            qmoves.push_back({static_cast<double>(g + 2) + bitlen64(q0) / 5.7, q0,
                                              g + 2, RBT_QMUL_ADD_V, u16, static_cast<uint16_t>(ra),
                                              0, 0, 0, 0});
                        } else if (g + 3 < best_cost) {
                            uint32_t rpk = 0;
                            if (ws.find_r1(r0, rpk)) {
                                qmoves.push_back({static_cast<double>(g + 3) + bitlen64(q0) / 5.7, q0,
                                                  g + 3, RBT_QMUL_ADD_R1, u16, 0, r0, 0, rpk, 0});
                            }
                        }
                        i64 q1 = q0 + 1;
                        i64 r1_rem = u - r0;
                        if (static_cast<i128>(q1) * u <= vl) {
                            int ra2 = ws.find_v_avail(r1_rem);
                            if (ra2 >= 0) {
                                qmoves.push_back({static_cast<double>(g + 2) + bitlen64(q1) / 5.7, q1,
                                                  g + 2, RBT_QMUL_SUB_V, u16, static_cast<uint16_t>(ra2),
                                                  0, 0, 0, 0});
                            } else if (g + 3 < best_cost) {
                                uint32_t rpk = 0;
                                if (ws.find_r1(r1_rem, rpk)) {
                                    qmoves.push_back({static_cast<double>(g + 3) + bitlen64(q1) / 5.7, q1,
                                                      g + 3, RBT_QMUL_SUB_R1, u16, 0, r1_rem, 0, rpk, 0});
                                }
                            }
                        }
                        // Branch to small remainder if q in R1
                        if (g + 3 < best_cost) {
                            uint32_t qpk = 0;
                            if (r0 < x / 2 && ws.find_r1(q0, qpk)) {
                                qmoves.push_back({static_cast<double>(g + 3) + bitlen64(r0) / 5.7, r0,
                                                  g + 3, RBT_R2_ADD_X, u16, 0, q0, 0, qpk, 0});
                            }
                            if (r1_rem < x / 2 && static_cast<i128>(q1) * u <= vl && ws.find_r1(q1, qpk)) {
                                qmoves.push_back({static_cast<double>(g + 3) + bitlen64(r1_rem) / 5.7,
                                                  r1_rem, g + 3, RBT_R2_SUB_X, u16, 0, q1, 0, qpk, 0});
                            }
                        }
                    }
                }
                if (fi < 32 && u <= 32 && g <= 2 && static_cast<i128>(x) * u <= vl) {
                    i64 xu = x * u;
                    auto it = std::lower_bound(ws.v_sorted.begin(), ws.v_sorted.end(), xu);
                    bool near = (it != ws.v_sorted.end() && (*it - xu) < x / 8) ||
                                (it != ws.v_sorted.begin() && (xu - *std::prev(it)) < x / 8);
                    if (near) push_node(next_frontier, xu, g + 1, bidx, RBT_DIV_V, u16, 0, 0, 0);
                }
            }

            // 5. Unified M-in-R1 Residue Jumps (top 16 frontier nodes per layer)
            if (fi < 16 && x > 256 && g + 3 < best_cost && !r1_moduli.empty()) {
                for (i64 M : r1_moduli) {
                    if (M >= x) break;
                    i64 q0 = x / M;
                    if (q0 < 2) continue;
                    i64 r0 = x - q0 * M;
                    if (r0 == 0) {
                        uint32_t mpk = 0;
                        if (ws.find_r1(M, mpk)) {
                            qmoves.push_back({static_cast<double>(g + 2) + bitlen64(q0) / 5.7, q0,
                                              g + 2, RBT_MUL_R1, 0, 0, M, 0, mpk, 0});
                        }
                        continue;
                    }
                    int ra0 = ws.find_v_avail(r0);
                    if (ra0 >= 0) {
                        uint32_t mpk = 0;
                        if (ws.find_r1(M, mpk)) {
                            qmoves.push_back({static_cast<double>(g + 3) + bitlen64(q0) / 5.7, q0,
                                              g + 3, RBT_R1MUL_ADD_V, static_cast<uint16_t>(ra0), 0,
                                              M, 0, mpk, 0});
                        }
                    } else if (g + 4 < best_cost && ws.bloom_may_have_vr1(static_cast<u64>(r0))) {
                        uint32_t mpk = 0, rpk = 0;
                        if (ws.find_r1(r0, rpk) && ws.find_r1(M, mpk)) {
                            qmoves.push_back({static_cast<double>(g + 4) + bitlen64(q0) / 5.7, q0,
                                              g + 4, RBT_R1MUL_ADD_R1, 0, 0, M, r0, mpk, rpk});
                        }
                    }
                    i64 q1 = q0 + 1;
                    i64 r1_rem = M - r0;
                    if (static_cast<i128>(q1) * M <= vl) {
                        int ra1 = ws.find_v_avail(r1_rem);
                        if (ra1 >= 0) {
                            uint32_t mpk = 0;
                            if (ws.find_r1(M, mpk)) {
                                qmoves.push_back({static_cast<double>(g + 3) + bitlen64(q1) / 5.7, q1,
                                                  g + 3, RBT_R1MUL_SUB_V, static_cast<uint16_t>(ra1), 0,
                                                  M, 0, mpk, 0});
                            }
                        } else if (g + 4 < best_cost && ws.bloom_may_have_vr1(static_cast<u64>(r1_rem))) {
                            uint32_t mpk = 0, rpk = 0;
                            if (ws.find_r1(r1_rem, rpk) && ws.find_r1(M, mpk)) {
                                qmoves.push_back({static_cast<double>(g + 4) + bitlen64(q1) / 5.7, q1,
                                                  g + 4, RBT_R1MUL_SUB_R1, 0, 0, M, r1_rem, mpk, rpk});
                            }
                        }
                    }
                }
            }

            // 6. Symmetric R1*R1 +- rem MITM Jump around isqrt(x) (top 10 frontier nodes)
            if (fi < 10 && x >= (1LL << 24) && g + 4 < best_cost && !ws.r1_sorted.empty()) {
                i64 rt = exact_isqrt(x);
                auto it = std::lower_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), rt);
                auto check_mitm_M = [&](i64 M) {
                    if (M < 16 || M >= x) return;
                    i64 q = (x + M / 2) / M;
                    if (q < 2) return;
                    i128 prod = static_cast<i128>(q) * M;
                    if (prod > vl) return;
                    i64 rem = static_cast<i64>(prod > x ? (prod - x) : (x - prod));
                    if (rem == 0) {
                        uint32_t mpk = 0;
                        if (ws.find_r1(M, mpk)) {
                            qmoves.push_back({static_cast<double>(g + 2), q, g + 2, RBT_MUL_R1,
                                              0, 0, M, 0, mpk, 0});
                        }
                        return;
                    }
                    if (rem >= x / 64) return;
                    int qa = ws.find_v_avail(q);
                    if (qa >= 0) {
                        uint32_t mpk = 0;
                        if (ws.find_r1(M, mpk)) {
                            uint8_t bt = (prod < x) ? RBT_R2_ADD_X : RBT_R2_SUB_X;
                            qmoves.push_back({static_cast<double>(g + 3) + bitlen64(rem) / 5.7, rem,
                                              g + 3, bt, static_cast<uint16_t>(qa), 0, M, 0, mpk, 0});
                        }
                    } else if (ws.bloom_may_have_vr1(static_cast<u64>(q))) {
                        uint32_t mpk = 0, qpk = 0;
                        if (ws.find_r1(q, qpk) && ws.find_r1(M, mpk)) {
                            uint8_t bt = (prod < x) ? RBT_R1R1_ADD_X : RBT_R1R1_SUB_X;
                            qmoves.push_back({static_cast<double>(g + 4) + bitlen64(rem) / 5.7, rem,
                                              g + 4, bt, 0, 0, M, q, mpk, qpk});
                        }
                    }
                };
                auto jt = it;
                for (int k = 0; k < 40 && jt != ws.r1_sorted.end(); ++k, ++jt) check_mitm_M(*jt);
                jt = it;
                for (int k = 0; k < 40 && jt != ws.r1_sorted.begin(); ++k) {
                    --jt;
                    check_mitm_M(*jt);
                }
            }

            // 7. Small parity shifts x +- v when x is odd
            if ((x & 1LL) != 0 && fi < 64) {
                int scnt = 0;
                for (uint16_t si : small_v) {
                    if (++scnt > 24) break;
                    i64 sv = ws.avail_vals[si];
                    if (sv >= x) continue;
                    if (((x - sv) & 1LL) == 0) {
                        push_node(next_frontier, x - sv, g + 1, bidx, RBT_ADD_V, si, 0, 0, 0);
                    }
                    if (static_cast<i128>(x) + sv <= vl && (((x + sv) & 1LL) == 0)) {
                        push_node(next_frontier, x + sv, g + 1, bidx, RBT_SUB_V, si, 0, 0, 0);
                    }
                }
            }

            // 8. Pollard's Rho divisor jump x / d (d in R1) on top 8 frontier nodes
            if (fi < 8 && x > 64 && x < (1LL << 54) && g + 2 < best_cost) {
                const auto& pf = fcache.factor(static_cast<u64>(x), 80);
                if (pf.size() >= 2 && pf.size() <= 14) {
                    std::vector<i64> divs = {1};
                    for (u64 pr : pf) {
                        size_t sz = divs.size();
                        for (size_t k = 0; k < sz && divs.size() < 40; ++k) {
                            i128 nv = static_cast<i128>(divs[k]) * pr;
                            if (nv <= x && nv <= vl) divs.push_back(static_cast<i64>(nv));
                        }
                    }
                    for (i64 d : divs) {
                        if (d <= 2 || d >= x) continue;
                        uint32_t dpk = 0;
                        if (ws.find_r1(d, dpk)) {
                            qmoves.push_back({static_cast<double>(g + 2) + bitlen64(x / d) / 5.7,
                                              x / d, g + 2, RBT_MUL_R1, 0, 0, d, 0, dpk, 0});
                        }
                    }
                }
            }

            if (qmoves.size() > 16) {
                std::nth_element(qmoves.begin(), qmoves.begin() + 16, qmoves.end(),
                                 [](const QMove& a, const QMove& b) { return a.rank < b.rank; });
                qmoves.resize(16);
            }
            for (const auto& qm : qmoves) {
                push_node(next_frontier, qm.nx, qm.ng, bidx, qm.bt, qm.a1, qm.a2,
                          qm.r1v, qm.r1pk, qm.r1bv, qm.r1bpk);
            }
        }

        if (next_frontier.empty()) break;
        std::sort(next_frontier.begin(), next_frontier.end(), [&](int a, int b) {
            if (pool[a].f != pool[b].f) return pool[a].f < pool[b].f;
            return pool[a].val < pool[b].val;
        });
        if (static_cast<int>(next_frontier.size()) > eff_beam_w) {
            next_frontier.resize(static_cast<size_t>(eff_beam_w));
        }
        frontier = std::move(next_frontier);
    }

    if (best_cost <= budget) {
        res.found = true;
        res.cost = best_cost;
        res.steps = std::move(best_steps);
    }
    return res;
}

// ============================================================================
// 7. DAG Cone Analysis, Topological Utilities & 5 High-Leverage SA Moves
// ============================================================================

struct DagInfo {
    int n_sv = 0;
    int N = 0;
    std::vector<i64> targets;                 // unique non-starting targets
    std::vector<int> tnode;                   // target idx -> DAG node idx
    std::vector<int> node_to_target;          // DAG node idx -> target idx (or -1)
    std::vector<std::vector<int>> consumers;
    std::vector<int> excl_cost;               // per-target exclusive cone size (0 if locked!)
    std::vector<int> node_aff_count;          // per-node |affected_targets(u)|
};

static DagInfo analyze_dag(const Puzzle& p, const std::vector<DagNode>& dag) {
    DagInfo info;
    info.n_sv = static_cast<int>(p.starting_values.size());
    info.N = static_cast<int>(dag.size());
    info.consumers.assign(info.N, {});
    info.node_to_target.assign(info.N, -1);

    std::unordered_set<i64> sv_set(p.starting_values.begin(), p.starting_values.end());
    for (i64 t : p.targets) {
        if (!sv_set.count(t)) info.targets.push_back(t);
    }
    std::sort(info.targets.begin(), info.targets.end());
    info.targets.erase(std::unique(info.targets.begin(), info.targets.end()), info.targets.end());

    std::unordered_map<i64, int> val_to_node;
    val_to_node.reserve(info.N * 2 + 16);
    for (int i = 0; i < info.N; ++i) {
        i64 v = static_cast<i64>(dag[i].val);
        if (val_to_node.find(v) == val_to_node.end()) val_to_node[v] = i;
    }

    info.tnode.assign(info.targets.size(), -1);
    for (size_t k = 0; k < info.targets.size(); ++k) {
        auto it = val_to_node.find(info.targets[k]);
        if (it != val_to_node.end()) {
            info.tnode[k] = it->second;
            info.node_to_target[it->second] = static_cast<int>(k);
        }
    }

    for (int u = info.n_sv; u < info.N; ++u) {
        info.consumers[dag[u].p1].push_back(u);
        if (dag[u].p2 != dag[u].p1) info.consumers[dag[u].p2].push_back(u);
    }

    // Compute bitmask of targets reachable forward from each node (supports <= 64 targets, exact
    // for all competition puzzles where |targets| <= 32!)
    std::vector<u64> reach_mask(info.N, 0ULL);
    for (int u = info.N - 1; u >= 0; --u) {
        u64 m = 0ULL;
        int tk = info.node_to_target[u];
        if (tk >= 0 && tk < 64) m |= (1ULL << tk);
        for (int c : info.consumers[u]) m |= reach_mask[c];
        reach_mask[u] = m;
    }

    info.node_aff_count.assign(info.N, 0);
    for (int u = 0; u < info.N; ++u) {
        info.node_aff_count[u] = __builtin_popcountll(reach_mask[u]);
    }

    info.excl_cost.assign(info.targets.size(), 0);
    for (size_t k = 0; k < info.targets.size(); ++k) {
        int nd = info.tnode[k];
        if (nd < info.n_sv || k >= 64) continue;
        u64 solo = (1ULL << k);
        if (reach_mask[nd] != solo) {
            // Locked target (its output is consumed by another target!)
            info.excl_cost[k] = 0;
            continue;
        }
        int cnt = 0;
        for (int u = info.n_sv; u < info.N; ++u) {
            if (reach_mask[u] == solo) ++cnt;
        }
        info.excl_cost[k] = cnt;
    }
    return info;
}

// Drop a set of DAG nodes (plus their forward closure), keep starting_values + backward closure
// of all surviving targets, and output D_base + exact list of dropped targets!
static void drop_nodes_and_prune(const std::vector<DagNode>& dag,
                                 const DagInfo& info, const std::vector<int>& drop_seeds,
                                 std::vector<DagNode>& d_base_out,
                                 std::vector<i64>& missing_targets_out) {
    const int N = static_cast<int>(dag.size());
    if (info.N != N) {
        d_base_out.clear();
        missing_targets_out.clear();
        return;
    }
    const int n_sv = info.n_sv;
    std::vector<uint8_t> dead(N, 0);
    std::vector<int> q;
    q.reserve(N);
    for (int s : drop_seeds) {
        if (s >= n_sv && s < N && !dead[s]) {
            dead[s] = 1;
            q.push_back(s);
        }
    }
    for (size_t head = 0; head < q.size(); ++head) {
        int u = q[head];
        for (int c : info.consumers[u]) {
            if (!dead[c]) {
                dead[c] = 1;
                q.push_back(c);
            }
        }
    }

    missing_targets_out.clear();
    std::vector<uint8_t> keep(N, 0);
    for (int i = 0; i < n_sv; ++i) keep[i] = 1;
    for (size_t k = 0; k < info.targets.size(); ++k) {
        int nd = info.tnode[k];
        if (nd < 0 || dead[nd]) {
            missing_targets_out.push_back(info.targets[k]);
        } else {
            keep[nd] = 1;
        }
    }
    for (int u = N - 1; u >= n_sv; --u) {
        if (!keep[u]) continue;
        keep[dag[u].p1] = 1;
        keep[dag[u].p2] = 1;
    }

    d_base_out.clear();
    d_base_out.reserve(N);
    std::vector<uint16_t> cmap(N, 0);
    for (int u = 0; u < N; ++u) {
        if (!keep[u]) continue;
        cmap[u] = static_cast<uint16_t>(d_base_out.size());
        DagNode dn = dag[u];
        if (u >= n_sv) {
            dn.p1 = cmap[dn.p1];
            dn.p2 = cmap[dn.p2];
        }
        d_base_out.push_back(dn);
    }
}

// Topological sort for arbitrary acyclic DagNode list (nodes 0..n_sv-1 fixed as inputs)
static std::vector<DagNode> topo_sort_dag(int n_sv, const std::vector<DagNode>& raw) {
    const int N = static_cast<int>(raw.size());
    std::vector<int> indeg(N, 0);
    std::vector<std::vector<int>> adj(N);
    for (int u = n_sv; u < N; ++u) {
        int p1 = raw[u].p1, p2 = raw[u].p2;
        if (p1 >= N || p2 >= N) return {};
        if (p1 >= n_sv) {
            adj[p1].push_back(u);
            ++indeg[u];
        }
        if (p2 != p1 && p2 >= n_sv) {
            adj[p2].push_back(u);
            ++indeg[u];
        }
    }
    std::vector<int> order;
    order.reserve(N);
    for (int i = 0; i < n_sv; ++i) order.push_back(i);
    std::vector<int> q;
    q.reserve(N);
    for (int u = n_sv; u < N; ++u) {
        if (indeg[u] == 0) q.push_back(u);
    }
    for (size_t head = 0; head < q.size(); ++head) {
        int u = q[head];
        order.push_back(u);
        for (int v : adj[u]) {
            if (--indeg[v] == 0) q.push_back(v);
        }
    }
    if (static_cast<int>(order.size()) != N) return {};  // Cycle detected -> reject safely!

    std::vector<uint16_t> remap(N, 0);
    for (int pos = 0; pos < N; ++pos) remap[order[pos]] = static_cast<uint16_t>(pos);

    std::vector<DagNode> out(N);
    for (int pos = 0; pos < N; ++pos) {
        DagNode dn = raw[order[pos]];
        if (pos >= n_sv) {
            dn.p1 = remap[dn.p1];
            dn.p2 = remap[dn.p2];
        }
        out[pos] = dn;
    }
    return out;
}

// Quick remaining-cost estimate for ordering targets during cluster rebuild
static double quick_est_target_cost(i64 T, const R1Workspace& ws, i64 vl) {
    if (ws.has_v(T)) return 0.0;
    if (ws.contains_r1(T)) return 1.0;
    if (check_2op_on_ws(T, ws, vl).found) return 2.0;
    double best = std::max(3.0, static_cast<double>(bitlen64(T)) / 5.7);
    auto it = std::lower_bound(ws.v_sorted.begin(), ws.v_sorted.end(), T);
    if (it != ws.v_sorted.end()) best = std::min(best, 1.0 + approx_val_cost_ws(*it - T, ws));
    if (it != ws.v_sorted.begin()) best = std::min(best, 1.0 + approx_val_cost_ws(T - *std::prev(it), ws));
    for (i64 u : ws.avail_vals) {
        if (u < 2 || u >= T) continue;
        i64 q = (T + u / 2) / u;
        if (q >= 2 && static_cast<i128>(q) * u <= vl) {
            i64 rem = std::abs(T - q * u);
            double c = approx_val_cost_ws(q, ws) + 1.0 + (rem ? (1.0 + approx_val_cost_ws(rem, ws)) : 0.0);
            if (c < best) best = c;
        }
    }
    return best;
}

// Rebuild a list of missing targets sequentially on D_base with immediate DAG harvesting!
// order_mode: 0 = greedy cheapest-next, 1 = ascending, 2 = descending, 3 = random
static bool rebuild_cluster_on_dag(
    const Puzzle& p, const std::vector<DagNode>& d_base, const std::vector<i64>& missing,
    int max_total_new_ops, int order_mode, bool core_only, int beam_w,
    FastRng& rng, FactorCache& fcache, R1Workspace& ws,
    std::chrono::steady_clock::time_point deadline, std::vector<DagNode>& out_dag) {
    if (missing.empty()) {
        out_dag = d_base;
        return true;
    }
    std::vector<DagNode> cur = d_base;
    std::vector<i64> rem = missing;
    if (order_mode == 1) {
        std::sort(rem.begin(), rem.end());
    } else if (order_mode == 2) {
        std::sort(rem.begin(), rem.end(), std::greater<i64>());
    } else if (order_mode == 3) {
        for (size_t i = rem.size(); i > 1; --i) {
            size_t j = static_cast<size_t>(rng.next() % i);
            std::swap(rem[i - 1], rem[j]);
        }
    }

    int spent = 0;
    const size_t base_sz = d_base.size();
    while (!rem.empty()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        ws.build_from_dag(p, cur, core_only);

        // First absorb any target already covered in cur (0-op)
        bool absorbed = false;
        for (size_t i = 0; i < rem.size();) {
            if (ws.has_v(rem[i])) {
                rem[i] = rem.back();
                rem.pop_back();
                absorbed = true;
            } else {
                ++i;
            }
        }
        if (rem.empty()) break;

        size_t pick_idx = 0;
        if (order_mode == 0 && rem.size() > 1) {
            double best_est = 1e30;
            for (size_t i = 0; i < rem.size(); ++i) {
                double e = quick_est_target_cost(rem[i], ws, p.value_limit);
                if (e < best_est) {
                    best_est = e;
                    pick_idx = i;
                }
            }
        }

        i64 T = rem[pick_idx];
        rem.erase(rem.begin() + static_cast<ptrdiff_t>(pick_idx));

        int remaining_budget = max_total_new_ops - spent;
        if (remaining_budget <= 0) return false;
        int per_t_budget = std::min(remaining_budget, 14);

        auto rr = repair_target_on_dag(T, ws, p.value_limit, per_t_budget, fcache, beam_w, deadline);
        if (!rr.found) return false;
        if (!append_repair_to_dag(cur, rr.steps, p.value_limit)) return false;
        spent = static_cast<int>(cur.size() - base_sz);
        if (spent > max_total_new_ops) return false;
        (void)absorbed;
    }

    auto pruned = prune_and_dedup_dag(p, cur);
    if (pruned.empty()) return false;
    out_dag = std::move(pruned);
    return true;
}

// ============================================================================
// Move 5: Algebraic DAG Rewrite (Fast Deterministic Polish)
// ============================================================================
static std::vector<DagNode> apply_algebraic_dag_rewrite(
    const Puzzle& p, const std::vector<DagNode>& in_dag, R1Workspace& ws,
    std::chrono::steady_clock::time_point deadline) {
    std::vector<DagNode> cur = prune_and_dedup_dag(p, in_dag);
    if (cur.empty()) return in_dag;
    const int n_sv = static_cast<int>(p.starting_values.size());
    const i64 vl = p.value_limit;

    // Pass 5a: Distributive Factoring: a*c +- b*c -> (a +- b)*c, and a*c +- c -> (a +- 1)*c
    for (int pass = 0; pass < 3; ++pass) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        const int N = static_cast<int>(cur.size());
        std::vector<int> use_cnt(N, 0);
        for (int u = n_sv; u < N; ++u) {
            ++use_cnt[cur[u].p1];
            if (cur[u].p2 != cur[u].p1) ++use_cnt[cur[u].p2];
        }
        std::unordered_map<i64, int> val_to_idx;
        val_to_idx.reserve(N * 2 + 16);
        for (int u = 0; u < N; ++u) val_to_idx[static_cast<i64>(cur[u].val)] = u;
        std::unordered_set<i64> tset(p.targets.begin(), p.targets.end());

        bool improved = false;
        for (int u = n_sv; u < N && !improved; ++u) {
            if (cur[u].op != OP_ADD && cur[u].op != OP_SUB) continue;
            int x = cur[u].p1;
            int y = cur[u].p2;
            if (x == y) continue;

            // Collect (a, c) decompositions of x and (b, c) decompositions of y
            std::vector<std::pair<int, int>> dx, dy;  // (other, common)
            if (x >= n_sv && cur[x].op == OP_MUL) {
                dx.push_back({cur[x].p1, cur[x].p2});
                if (cur[x].p1 != cur[x].p2) dx.push_back({cur[x].p2, cur[x].p1});
            }
            if (y >= n_sv && cur[y].op == OP_MUL) {
                dy.push_back({cur[y].p1, cur[y].p2});
                if (cur[y].p1 != cur[y].p2) dy.push_back({cur[y].p2, cur[y].p1});
            }
            // Also handle x = a*c, y = c (or x = c, y = b*c) when 1 exists in DAG
            auto it1 = val_to_idx.find(1);
            if (it1 != val_to_idx.end()) {
                dx.push_back({it1->second, x});
                dy.push_back({it1->second, y});
            }

            for (auto [a, cx] : dx) {
                for (auto [b, cy] : dy) {
                    if (cx != cy) continue;
                    // Skip trivial (1, x) + (1, y)
                    if (a == b && cur[u].op == OP_SUB) continue;
                    i64 ab_val = 0;
                    if (!eval_op_safe(cur[u].op, static_cast<i64>(cur[a].val),
                                      static_cast<i64>(cur[b].val), vl, ab_val)) {
                        continue;
                    }
                    i64 prod_chk = 0;
                    if (!eval_op_safe(OP_MUL, ab_val, static_cast<i64>(cur[cx].val), vl, prod_chk) ||
                        static_cast<uint64_t>(prod_chk) != cur[u].val) {
                        continue;
                    }
                    // Check if rewriting u -> (a op b) * cx reduces DAG size!
                    // Gain if x and/or y become dead, or if ab_val already exists!
                    bool x_dead = (x >= n_sv && use_cnt[x] == 1 && !tset.count(static_cast<i64>(cur[x].val)));
                    bool y_dead = (y >= n_sv && use_cnt[y] == 1 && !tset.count(static_cast<i64>(cur[y].val)));
                    bool ab_exists = (val_to_idx.find(ab_val) != val_to_idx.end());
                    int net_delta = (ab_exists ? 0 : 1) - (x_dead ? 1 : 0) - (y_dead ? 1 : 0);
                    if (net_delta >= 0) continue;

                    // Perform acyclic rewrite!
                    std::vector<DagNode> cand = cur;
                    int ab_id = -1;
                    if (ab_exists) {
                        ab_id = val_to_idx[ab_val];
                    } else {
                        ab_id = static_cast<int>(cand.size());
                        cand.push_back(DagNode{static_cast<uint64_t>(ab_val),
                                               static_cast<uint16_t>(a), static_cast<uint16_t>(b),
                                               cur[u].op});
                    }
                    cand[u].p1 = static_cast<uint16_t>(ab_id);
                    cand[u].p2 = static_cast<uint16_t>(cx);
                    cand[u].op = OP_MUL;

                    auto sorted = topo_sort_dag(n_sv, cand);
                    if (!sorted.empty()) {
                        auto pruned = prune_and_dedup_dag(p, sorted);
                        if (!pruned.empty() && pruned.size() < cur.size()) {
                            cur = std::move(pruned);
                            improved = true;
                            break;
                        }
                    }
                }
                if (improved) break;
            }
        }
        if (!improved) break;
    }

    // Pass 5b: 1-op / 2-op Node Replacement on Shared Nodes whose exclusive upstream cone >= 2 ops
    for (int round = 0; round < 2; ++round) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        DagInfo info = analyze_dag(p, cur);
        const int N = info.N;
        bool changed = false;

        // Collect internal nodes sorted by descending exclusive-upstream-cone potential
        for (int u = n_sv; u < N; ++u) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            if (info.consumers[u].empty()) continue;  // Leaf targets handled by Move 1

            // Forward cone F(u) (includes u)
            std::vector<uint8_t> in_fwd(N, 0);
            std::vector<int> fq = {u};
            in_fwd[u] = 1;
            for (size_t h = 0; h < fq.size(); ++h) {
                for (int c : info.consumers[fq[h]]) {
                    if (!in_fwd[c]) {
                        in_fwd[c] = 1;
                        fq.push_back(c);
                    }
                }
            }

            // Determine which nodes are still needed if we replace u's recipe (without touching F(u)\{u})
            // A node w < N (not in F(u)) is needed externally if it's a starting value, a target not in F(u),
            // or directly consumed by a node in F(u)\{u} or by another externally needed node.
            std::vector<uint8_t> ext_need(N, 0);
            for (int i = 0; i < n_sv; ++i) ext_need[i] = 1;
            for (size_t k = 0; k < info.targets.size(); ++k) {
                int tn = info.tnode[k];
                if (tn >= 0 && !in_fwd[tn]) ext_need[tn] = 1;
            }
            for (int f : fq) {
                if (f == u) continue;
                if (!in_fwd[cur[f].p1]) ext_need[cur[f].p1] = 1;
                if (!in_fwd[cur[f].p2]) ext_need[cur[f].p2] = 1;
            }
            for (int w = N - 1; w >= n_sv; --w) {
                if (!ext_need[w]) continue;
                ext_need[cur[w].p1] = 1;
                ext_need[cur[w].p2] = 1;
            }

            // Exclusive upstream cone of u = {u} U {w >= n_sv : !in_fwd[w] && !ext_need[w]}
            int excl_up = 1;
            for (int w = n_sv; w < N; ++w) {
                if (!in_fwd[w] && !ext_need[w]) ++excl_up;
            }
            if (excl_up < 2) continue;

            // Build safe acyclic base = all nodes w where !in_fwd[w] && ext_need[w]
            std::vector<DagNode> safe_dag;
            std::vector<int> safe_to_orig;
            std::vector<uint16_t> orig_to_safe(N, 0xFFFF);
            safe_dag.reserve(N);
            for (int w = 0; w < N; ++w) {
                if (!in_fwd[w] && ext_need[w]) {
                    orig_to_safe[w] = static_cast<uint16_t>(safe_dag.size());
                    DagNode dn = cur[w];
                    if (w >= n_sv) {
                        dn.p1 = orig_to_safe[dn.p1];
                        dn.p2 = orig_to_safe[dn.p2];
                    }
                    safe_dag.push_back(dn);
                    safe_to_orig.push_back(w);
                }
            }

            ws.build_from_dag(p, safe_dag, false);
            i64 uval = static_cast<i64>(cur[u].val);
            std::vector<DagNode> cand = cur;
            bool replaced = false;

            // 1-op check (saves >= 1 op since excl_up >= 2)
            uint32_t pk = 0;
            if (ws.find_r1(uval, pk)) {
                uint16_t a, b;
                uint8_t op;
                unpack_r1_recipe(pk, a, b, op);
                int oa = safe_to_orig[ws.avail_dag_ids[a]];
                int ob = safe_to_orig[ws.avail_dag_ids[b]];
                cand[u].p1 = static_cast<uint16_t>(oa);
                cand[u].p2 = static_cast<uint16_t>(ob);
                cand[u].op = op;
                replaced = true;
            } else if (excl_up >= 3) {
                // 2-op check (saves >= 1 op since excl_up >= 3)
                TwoOpHit h2 = check_2op_on_ws(uval, ws, vl);
                if (h2.found) {
                    uint16_t a, b;
                    uint8_t op1;
                    unpack_r1_recipe(h2.r1_packed, a, b, op1);
                    int oa = safe_to_orig[ws.avail_dag_ids[a]];
                    int ob = safe_to_orig[ws.avail_dag_ids[b]];
                    uint16_t mid_id = static_cast<uint16_t>(cand.size());
                    cand.push_back(DagNode{static_cast<uint64_t>(h2.r1_val),
                                           static_cast<uint16_t>(oa), static_cast<uint16_t>(ob), op1});
                    if (h2.v_avail < 0) {
                        cand[u].p1 = mid_id;
                        cand[u].p2 = mid_id;
                        cand[u].op = h2.op2;
                    } else {
                        int ov = safe_to_orig[ws.avail_dag_ids[h2.v_avail]];
                        cand[u].p1 = h2.u_is_left ? mid_id : static_cast<uint16_t>(ov);
                        cand[u].p2 = h2.u_is_left ? static_cast<uint16_t>(ov) : mid_id;
                        cand[u].op = h2.op2;
                    }
                    replaced = true;
                }
            }

            if (replaced) {
                auto sorted = topo_sort_dag(n_sv, cand);
                if (!sorted.empty()) {
                    auto pruned = prune_and_dedup_dag(p, sorted);
                    if (!pruned.empty() && pruned.size() < cur.size()) {
                        cur = std::move(pruned);
                        changed = true;
                        break;
                    }
                }
            }
        }
        if (!changed) break;
    }

    return cur;
}

// ============================================================================
// Move 3 Helper: Global Multi-Target Hub Discovery on (C, D_base)
// ============================================================================
static std::vector<i64> discover_candidate_hubs_for_cluster(
    const Puzzle& p, const std::vector<i64>& C, const R1Workspace& ws,
    std::chrono::steady_clock::time_point deadline) {
    const int K = static_cast<int>(C.size());
    if (K < 2) return {};
    const i64 vl = p.value_limit;

    struct HubScore {
        u64 mask = 0;
        double score = 0.0;
    };
    std::unordered_map<i64, HubScore> cand_map;
    cand_map.reserve(4096);

    auto record_hub = [&](i64 h, u64 msk, double bonus) {
        if (h < 2 || h > vl || ws.has_v(h)) return;
        auto& hs = cand_map[h];
        hs.mask |= msk;
        if (bonus > hs.score) hs.score = bonus;
    };

    // 1. Backward 1-3 step collision map across targets in C
    std::unordered_map<i64, std::pair<u64, int>> back_hits;  // val -> (target_mask, sum_dist)
    back_hits.reserve(4096);
    const size_t v_lim = std::min<size_t>(ws.avail_vals.size(), 96);

    for (int i = 0; i < K; ++i) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        i64 T = C[i];
        u64 bit = (i < 64) ? (1ULL << i) : 0ULL;
        std::vector<std::pair<i64, int>> layer1;
        layer1.reserve(320);
        std::unordered_set<i64> seen_t;
        seen_t.reserve(512);

        auto add_anc = [&](i64 val, int dist, bool expand_l2) {
            if (val < 2 || val > vl || ws.has_v(val)) return;
            if (!seen_t.insert(val).second) return;
            auto& entry = back_hits[val];
            entry.first |= bit;
            entry.second += dist;
            if (expand_l2 && layer1.size() < 260) layer1.push_back({val, dist});
        };

        // Step 1 backward from T using V_avail
        if ((T & 1LL) == 0) add_anc(T / 2, 1, true);
        i64 sq = exact_isqrt(T);
        if (sq > 1 && static_cast<i128>(sq) * sq == T) add_anc(sq, 1, true);

        for (size_t vi = 0; vi < v_lim; ++vi) {
            i64 v = ws.avail_vals[vi];
            if (T > v) add_anc(T - v, 1, true);
            if (v > T) add_anc(v - T, 1, true);
            if (static_cast<i128>(T) + v <= vl) add_anc(T + v, 1, true);
            if (v > 1 && (T % v) == 0) add_anc(T / v, 1, true);
            if (v > 1 && v <= 64 && static_cast<i128>(T) * v <= vl) add_anc(T * v, 1, true);
            // Near-quotient: q = round(T / v) when residual is in V or R1!
            if (v >= 2 && v < T) {
                i64 q0 = T / v;
                i64 r0 = T - q0 * v;
                if (q0 >= 2 && r0 > 0) {
                    if (ws.has_v(r0)) add_anc(q0, 2, true);
                    else if (ws.contains_r1(r0)) add_anc(q0, 3, false);
                }
                i64 q1 = q0 + 1;
                i64 r1 = v - r0;
                if (q1 >= 2 && static_cast<i128>(q1) * v <= vl) {
                    if (ws.has_v(r1)) add_anc(q1, 2, true);
                    else if (ws.contains_r1(r1)) add_anc(q1, 3, false);
                }
            }
        }

        // Step 2 backward from layer1 (catches T_i = H * v1 +- v2 with large v2!)
        const size_t v_small_lim = std::min<size_t>(ws.avail_vals.size(), 48);
        for (const auto& [x, d1] : layer1) {
            if ((x & 1LL) == 0) add_anc(x / 2, d1 + 1, false);
            for (size_t vi = 0; vi < v_small_lim; ++vi) {
                i64 v = ws.avail_vals[vi];
                if (v > 1 && (x % v) == 0) add_anc(x / v, d1 + 1, false);
                if (v <= 2048) {
                    if (x > v) add_anc(x - v, d1 + 1, false);
                    if (static_cast<i128>(x) + v <= vl) add_anc(x + v, d1 + 1, false);
                }
            }
        }
    }

    for (const auto& [h, info] : back_hits) {
        int hits = __builtin_popcountll(info.first);
        if (hits >= 2) {
            double avg_d = static_cast<double>(info.second) / static_cast<double>(hits);
            double sc = static_cast<double>(hits - 1) * static_cast<double>(bitlen64(h)) * 2.2 - avg_d * 2.0;
            if (ws.contains_r1(h)) sc += 25.0;
            record_hub(h, info.first, sc);
        }
    }

    // 2. Pairwise |Ti - Tj|, exact & shifted gcd(Ti +- s1, Tj +- s2), and Least-Squares Latent Bases
    std::vector<i64> Cs = C;
    std::sort(Cs.begin(), Cs.end());
    std::vector<i64> latent_seeds;
    latent_seeds.reserve(64);

    for (int i = 0; i < K; ++i) {
        for (int j = i + 1; j < K; ++j) {
            i64 ti = Cs[i], tj = Cs[j];
            u64 pair_m = ((i < 64) ? (1ULL << i) : 0ULL) | ((j < 64) ? (1ULL << j) : 0ULL);
            i64 diff = tj - ti;
            if (diff >= 16) {
                record_hub(diff, pair_m, static_cast<double>(bitlen64(diff)) * 0.9);
                latent_seeds.push_back(diff);
            }
            i64 g = fast_gcd(ti, tj);
            if (g >= 16) {
                record_hub(g, pair_m, static_cast<double>(bitlen64(g)) * 1.6);
                latent_seeds.push_back(g);
            }
            // Small shifted GCDs: gcd(ti +- s1, tj +- s2) for s in small V_avail / {-4..4}
            static constexpr int SH[5] = {-2, -1, 0, 1, 2};
            for (int s1 : SH) {
                for (int s2 : SH) {
                    if (s1 == 0 && s2 == 0) continue;
                    i64 a = ti + s1, b = tj + s2;
                    if (a < 2 || b < 2) continue;
                    i64 gs = fast_gcd(a, b);
                    if (gs >= 64) {
                        record_hub(gs, pair_m, static_cast<double>(bitlen64(gs)) * 1.3);
                        latent_seeds.push_back(gs);
                    }
                }
            }
            // Near-multiple / small rational ratio p/q -> latent base H
            if (ti >= 64) {
                i64 q = (tj + ti / 2) / ti;
                if (q >= 1 && q <= 128) {
                    i128 err = abs_i128(static_cast<i128>(tj) - static_cast<i128>(q) * ti);
                    if (err <= static_cast<i128>(2048) * (q + 1)) {
                        latent_seeds.push_back((tj + q / 2) / q);
                    }
                }
                for (i64 q2 = 2; q2 <= 16; ++q2) {
                    i64 p2 = static_cast<i64>((static_cast<i128>(q2) * ti + tj / 2) / tj);
                    if (p2 < 1 || p2 >= q2 || fast_gcd(p2, q2) != 1) continue;
                    i128 err = abs_i128(static_cast<i128>(q2) * ti - static_cast<i128>(p2) * tj);
                    if (err <= static_cast<i128>(2048) * (p2 + q2)) {
                        latent_seeds.push_back((tj + q2 / 2) / q2);
                        break;
                    }
                }
            }
        }
    }

    // Difference-GCD across pairs
    if (K >= 3) {
        std::vector<i64> diffs;
        for (int i = 0; i < K; ++i) {
            for (int j = i + 1; j < K; ++j) {
                if (Cs[j] > Cs[i] + 16) diffs.push_back(Cs[j] - Cs[i]);
            }
        }
        for (size_t a = 0; a < diffs.size(); ++a) {
            for (size_t b = a + 1; b < diffs.size(); ++b) {
                i64 dg = fast_gcd(diffs[a], diffs[b]);
                if (dg >= 32 && dg <= vl) latent_seeds.push_back(dg);
            }
        }
    }

    // Refine latent seeds via least-squares H_opt = round(sum(m_i * T_i) / sum(m_i^2))
    std::sort(latent_seeds.begin(), latent_seeds.end());
    std::vector<i64> uniq_seeds;
    for (i64 s : latent_seeds) {
        if (s >= 32 && s <= vl && (uniq_seeds.empty() || s - uniq_seeds.back() > 32)) {
            uniq_seeds.push_back(s);
        }
    }
    if (uniq_seeds.size() > 32) uniq_seeds.resize(32);

    for (i64 H0 : uniq_seeds) {
        std::vector<std::pair<int, i64>> hits;
        for (int i = 0; i < K; ++i) {
            i64 T = Cs[i];
            if (T + 2048 < H0) continue;
            i64 m = (T + H0 / 2) / H0;
            if (m < 1 || m > 4096) continue;
            i128 err = abs_i128(static_cast<i128>(T) - static_cast<i128>(m) * H0);
            if (err <= 2048) hits.push_back({i, m});
        }
        if (hits.size() < 2) continue;
        i128 num = 0, den = 0;
        u64 msk = 0;
        for (auto [i, m] : hits) {
            num += static_cast<i128>(m) * Cs[i];
            den += static_cast<i128>(m) * m;
            if (i < 64) msk |= (1ULL << i);
        }
        if (den <= 0) continue;
        i64 H_opt = static_cast<i64>((num + den / 2) / den);
        if (H_opt >= 32 && H_opt <= vl) {
            double sc = static_cast<double>(hits.size() - 1) * static_cast<double>(bitlen64(H_opt)) * 2.0;
            record_hub(H_opt, msk, sc);
            // Also check +/-1..4 local snap if it hits R1 or exact divisor
            for (int off = -4; off <= 4; ++off) {
                if (off == 0) continue;
                i64 Hc = H_opt + off;
                if (Hc >= 32 && Hc <= vl && ws.contains_r1(Hc)) {
                    record_hub(Hc, msk, sc + 20.0);
                }
            }
        }
    }

    // 3. Sort and return top 8 highest-scoring candidate hubs
    std::vector<std::pair<double, i64>> ranked;
    ranked.reserve(cand_map.size());
    for (const auto& [h, hs] : cand_map) {
        int sup = __builtin_popcountll(hs.mask);
        if (sup >= 2) ranked.push_back({hs.score, h});
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    std::vector<i64> out;
    const size_t lim = std::min<size_t>(ranked.size(), 8);
    for (size_t i = 0; i < lim; ++i) out.push_back(ranked[i].second);
    return out;
}

// ============================================================================
// 8. Whole-DAG Simulated Annealing Optimizer (optimize_vdag_sa)
// ============================================================================

static std::vector<Instr> optimize_vdag_sa(const Puzzle& p, const std::vector<Instr>& input_prog,
                                           const SaOpts& opts) {
    // Immediate 0-op check if all targets already in starting_values
    {
        bool all_in = true;
        for (i64 t : p.targets) {
            bool has = false;
            for (i64 s : p.starting_values) if (s == t) { has = true; break; }
            if (!has) { all_in = false; break; }
        }
        if (all_in) return {};
    }

    if (!verify_program_exact(p, input_prog)) return input_prog;

    const auto start_tp = std::chrono::steady_clock::now();
    const auto deadline = start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                         std::chrono::duration<double>(opts.time_per_puzzle));

    const u64 p_seed = splitmix64(opts.seed ^ hash_puzzle_u64(p));
    FastRng rng(p_seed);

    std::vector<Instr> P_best = input_prog;
    int best_len = static_cast<int>(P_best.size());

    // Lift input program to canonical Value-DAG
    std::vector<DagNode> D_work = lift_program_to_dag(p, input_prog, true);
    if (D_work.empty()) return P_best;
    std::vector<DagNode> D_best = D_work;

    const int n_sv = static_cast<int>(p.starting_values.size());
    int cur_compiled_len = best_len;

    auto try_update_best_only = [&](const std::vector<DagNode>& cand_dag,
                                    int& compiled_out, bool& used_spill_out) -> bool {
        compiled_out = INF_INT;
        used_spill_out = false;
        if (cand_dag.empty()) return false;
        auto sr = schedule_dag_to_48(p, cand_dag, rng.next());
        if (!sr.valid) return false;
        compiled_out = static_cast<int>(sr.program.size());
        used_spill_out = sr.used_spill;
        if (compiled_out < best_len && verify_program_exact(p, sr.program)) {
            P_best = std::move(sr.program);
            best_len = compiled_out;
            D_best = cand_dag;
            return true;
        }
        return false;
    };

    // Initial schedule check on lifted DAG (may immediately save ops via dedup + DCE + upgraded scheduler!)
    {
        int init_len = INF_INT;
        bool sp = false;
        try_update_best_only(D_work, init_len, sp);
        if (init_len < INF_INT) cur_compiled_len = init_len;
        // If dedup caused a spill worse than input_prog, also check no-dedup lifted DAG
        if (init_len > best_len) {
            auto d_nd = lift_program_to_dag(p, input_prog, false);
            if (!d_nd.empty()) {
                int nd_len = INF_INT;
                bool sp2 = false;
                try_update_best_only(d_nd, nd_len, sp2);
                if (nd_len < init_len) {
                    D_work = std::move(d_nd);
                    D_best = D_work;
                    cur_compiled_len = nd_len;
                }
            }
        }
    }

    R1Workspace ws;
    FactorCache fcache;
    uint64_t dag_version = 0;

    auto commit_dag = [&](const std::vector<DagNode>& raw_cand, double T_temp, bool allow_sa,
                          bool& improved_global_out, bool& spilled_worse_out) -> bool {
        improved_global_out = false;
        spilled_worse_out = false;
        auto pruned = prune_and_dedup_dag(p, raw_cand);
        if (pruned.empty()) return false;

        int dag_ops = static_cast<int>(pruned.size()) - n_sv;
        int cur_dag_ops = static_cast<int>(D_work.size()) - n_sv;
        int max_allowed = allow_sa ? (cur_compiled_len + 3) : cur_compiled_len;
        if (dag_ops > max_allowed) return false;

        int new_len = INF_INT;
        bool used_spill = false;
        improved_global_out = try_update_best_only(pruned, new_len, used_spill);
        if (new_len >= INF_INT) return false;

        if (used_spill && dag_ops < cur_dag_ops && new_len > cur_compiled_len) {
            spilled_worse_out = true;
        }

        int delta = new_len - cur_compiled_len;
        bool accept = false;
        if (delta < 0) {
            accept = true;
        } else if (delta == 0) {
            if (dag_ops < cur_dag_ops) accept = true;
            else if (allow_sa && rng.uniform01() < 0.30) accept = true;
        } else if (allow_sa && delta <= 3 && new_len <= best_len + 4) {
            double prob = std::exp(-static_cast<double>(delta) / std::max(0.02, T_temp));
            if (rng.uniform01() < prob) accept = true;
        }

        if (accept) {
            D_work = std::move(pruned);
            cur_compiled_len = new_len;
            ++dag_version;
        }
        return accept;
    };

    // Move 5 wrapper
    auto run_move5_polish = [&]() -> bool {
        if (!opts.enable_move5 || std::chrono::steady_clock::now() >= deadline) return false;
        auto rw = apply_algebraic_dag_rewrite(p, D_work, ws, deadline);
        if (rw.size() < D_work.size()) {
            bool imp = false, spw = false;
            commit_dag(rw, 0.0, false, imp, spw);
            return imp;
        }
        return false;
    };

    // Move 1: Single-Target DAG Ruin & Repair (with Dual-Tier Spill Protection!)
    auto run_move1_target = [&](int tidx, const DagInfo& info, double T_temp, bool allow_sa,
                                int bw, std::chrono::steady_clock::time_point move_dl) -> bool {
        if (tidx < 0 || tidx >= static_cast<int>(info.targets.size())) return false;
        int excl = info.excl_cost[tidx];
        if (excl <= 0) return false;  // Locked target -> handled by Move 2!

        std::vector<DagNode> d_base;
        std::vector<i64> missing;
        drop_nodes_and_prune(D_work, info, {info.tnode[tidx]}, d_base, missing);
        if (missing.size() != 1) return false;
        i64 T = missing[0];

        int slack = (allow_sa && T_temp > 0.25) ? 2 : 0;
        int budget = std::min(excl + slack, 14);
        if (budget <= 0) return false;

        // Tier 1: Full unbounded V_avail
        ws.build_from_dag(p, d_base, false);
        auto rr = repair_target_on_dag(T, ws, p.value_limit, budget, fcache, bw, move_dl);
        bool imp = false, spilled_worse = false;
        bool accepted = false;
        if (rr.found && (rr.cost < excl || (allow_sa && rr.cost <= excl + slack))) {
            std::vector<DagNode> cand = d_base;
            if (append_repair_to_dag(cand, rr.steps, p.value_limit)) {
                accepted = commit_dag(cand, T_temp, allow_sa, imp, spilled_worse);
            }
        }

        // Tier 2: Dual-Tier Spill Protection (if full V_avail spilled above cur_compiled_len, retry V_core!)
        if (spilled_worse && !accepted && std::chrono::steady_clock::now() < move_dl) {
            ws.build_from_dag(p, d_base, true);
            auto rr_core = repair_target_on_dag(T, ws, p.value_limit, excl, fcache,
                                                std::min(bw, 400), move_dl);
            if (rr_core.found && rr_core.cost <= excl) {
                std::vector<DagNode> cand = d_base;
                if (append_repair_to_dag(cand, rr_core.steps, p.value_limit)) {
                    bool imp2 = false, sp2 = false;
                    accepted = commit_dag(cand, T_temp, allow_sa, imp2, sp2);
                    imp = imp || imp2;
                }
            }
        }
        return imp;
    };

    // Move 2: Shared-Node & Locked-Target (excl==0) Cone Ruin (2 <= |affected| <= 8)
    auto run_move2_node = [&](int u_node, const DagInfo& info, double T_temp, bool allow_sa,
                              int bw, std::chrono::steady_clock::time_point move_dl) -> bool {
        if (u_node < n_sv || u_node >= info.N) return false;
        int aff = info.node_aff_count[u_node];
        if (aff < 2 || aff > 8) return false;

        std::vector<DagNode> d_base;
        std::vector<i64> missing;
        drop_nodes_and_prune(D_work, info, {u_node}, d_base, missing);
        if (missing.size() < 2 || missing.size() > 8) return false;

        int freed = static_cast<int>(D_work.size()) - static_cast<int>(d_base.size());
        int slack = (allow_sa && T_temp > 0.25) ? 2 : 0;
        int max_new = freed + slack;

        std::vector<DagNode> best_cand;
        int best_cand_sz = INF_INT;

        // Try cheapest-next, ascending, and randomized orderings
        int orders[3] = {0, 1, 3};
        int n_ord = (missing.size() <= 4) ? 3 : 2;
        for (int oi = 0; oi < n_ord; ++oi) {
            if (std::chrono::steady_clock::now() >= move_dl) break;
            std::vector<DagNode> cand;
            if (rebuild_cluster_on_dag(p, d_base, missing, max_new, orders[oi], false,
                                       bw, rng, fcache, ws, move_dl, cand)) {
                int sz = static_cast<int>(cand.size());
                if (sz < best_cand_sz) {
                    best_cand_sz = sz;
                    best_cand = std::move(cand);
                    max_new = std::min(max_new, sz - static_cast<int>(d_base.size()));
                }
            }
        }

        bool imp = false, spilled_worse = false;
        bool accepted = false;
        if (!best_cand.empty()) {
            accepted = commit_dag(best_cand, T_temp, allow_sa, imp, spilled_worse);
        }
        // Dual-Tier Spill Protection on V_core if spilled
        if (spilled_worse && !accepted && std::chrono::steady_clock::now() < move_dl) {
            std::vector<DagNode> cand_core;
            if (rebuild_cluster_on_dag(p, d_base, missing, freed, 0, true,
                                       std::min(bw, 400), rng, fcache, ws, move_dl, cand_core)) {
                bool imp2 = false, sp2 = false;
                commit_dag(cand_core, T_temp, allow_sa, imp2, sp2);
                imp = imp || imp2;
            }
        }
        return imp;
    };

    // Move 3: Global Multi-Target Hub Insertion (2..5 heavy targets)
    auto run_move3_hub = [&](const DagInfo& info, double T_temp, bool allow_sa, int bw,
                             std::chrono::steady_clock::time_point move_dl,
                             int force_strategy = -1) -> bool {
        const int NT = static_cast<int>(info.targets.size());
        if (NT < 2) return false;

        int K = rng.randint(2, std::min(5, NT));
        std::vector<int> picked;
        picked.reserve(K);

        int strat = (force_strategy >= 0) ? force_strategy : rng.randint(0, 2);
        if (strat == 0) {
            // Strategy A: Adjacent in magnitude / ratio (info.targets is already sorted ascending!)
            int start = rng.randint(0, NT - K);
            for (int i = 0; i < K; ++i) picked.push_back(start + i);
        } else if (strat == 1) {
            // Strategy B: Share largest pairwise gcd or small ratio with a heavy anchor target
            int anchor = rng.randint(0, NT - 1);
            // Bias toward heavier targets
            for (int tries = 0; tries < 3; ++tries) {
                int c = rng.randint(0, NT - 1);
                if (info.excl_cost[c] > info.excl_cost[anchor]) anchor = c;
            }
            std::vector<std::pair<double, int>> sims;
            i64 ta = info.targets[anchor];
            for (int j = 0; j < NT; ++j) {
                if (j == anchor) continue;
                i64 tj = info.targets[j];
                i64 g = fast_gcd(ta, tj);
                double sc = static_cast<double>(bitlen64(g)) * 2.0;
                double ratio = (ta > tj) ? (static_cast<double>(ta) / static_cast<double>(tj))
                                         : (static_cast<double>(tj) / static_cast<double>(ta));
                sc += 6.0 / (1.0 + std::log2(std::max(1.0, ratio)));
                sims.push_back({sc, j});
            }
            std::sort(sims.begin(), sims.end(), std::greater<>());
            picked.push_back(anchor);
            for (int i = 0; i < K - 1 && i < static_cast<int>(sims.size()); ++i) {
                picked.push_back(sims[i].second);
            }
        } else {
            // Strategy C: Random heavy targets
            std::vector<int> order(NT);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                int sa = info.excl_cost[a] * 3 + bitlen64(info.targets[a]);
                int sb = info.excl_cost[b] * 3 + bitlen64(info.targets[b]);
                return sa > sb;
            });
            int pool_n = std::min(NT, std::max(K + 3, (NT * 2) / 3));
            std::vector<uint8_t> used(NT, 0);
            while (static_cast<int>(picked.size()) < K) {
                int idx = order[rng.randint(0, pool_n - 1)];
                if (!used[idx]) {
                    used[idx] = 1;
                    picked.push_back(idx);
                }
            }
        }

        std::vector<int> drop_seeds;
        for (int ti : picked) {
            if (info.tnode[ti] >= n_sv) drop_seeds.push_back(info.tnode[ti]);
        }
        if (drop_seeds.empty()) return false;

        std::vector<DagNode> d_base;
        std::vector<i64> missing;
        drop_nodes_and_prune(D_work, info, drop_seeds, d_base, missing);
        if (missing.size() < 2 || missing.size() > 10) return false;

        int freed = static_cast<int>(D_work.size()) - static_cast<int>(d_base.size());
        int slack = (allow_sa && T_temp > 0.25) ? 2 : 0;
        int max_new = freed + slack;

        ws.build_from_dag(p, d_base, false);
        auto hub_cands = discover_candidate_hubs_for_cluster(p, missing, ws, move_dl);

        std::vector<DagNode> best_cand;
        int best_sz = INF_INT;

        // Evaluate top candidate hubs by materializing h into D_base then rebuilding missing!
        int tried_hubs = 0;
        for (i64 h : hub_cands) {
            if (tried_hubs >= 3 || std::chrono::steady_clock::now() >= move_dl) break;
            ws.build_from_dag(p, d_base, false);
            int h_budget = std::min(10, std::max(2, max_new - static_cast<int>(missing.size())));
            auto rh = repair_target_on_dag(h, ws, p.value_limit, h_budget, fcache,
                                           std::min(bw, 500), move_dl);
            if (!rh.found || rh.cost <= 0) continue;
            ++tried_hubs;

            std::vector<DagNode> d_hub = d_base;
            if (!append_repair_to_dag(d_hub, rh.steps, p.value_limit)) continue;
            int rem_budget = max_new - static_cast<int>(d_hub.size() - d_base.size());
            if (rem_budget <= 0) continue;

            std::vector<DagNode> cand;
            if (rebuild_cluster_on_dag(p, d_hub, missing, rem_budget, 0, false,
                                       std::min(bw, 500), rng, fcache, ws, move_dl, cand)) {
                int sz = static_cast<int>(cand.size());
                if (sz < best_sz) {
                    best_sz = sz;
                    best_cand = std::move(cand);
                    max_new = std::min(max_new, sz - static_cast<int>(d_base.size()));
                }
            }
        }

        // Also test direct rebuild without explicit hub (intermediate harvesting alone)
        if (best_cand.empty() && std::chrono::steady_clock::now() < move_dl) {
            std::vector<DagNode> cand;
            if (rebuild_cluster_on_dag(p, d_base, missing, max_new, 0, false,
                                       std::min(bw, 500), rng, fcache, ws, move_dl, cand)) {
                best_cand = std::move(cand);
            }
        }

        if (!best_cand.empty()) {
            bool imp = false, spw = false;
            commit_dag(best_cand, T_temp, allow_sa, imp, spw);
            return imp;
        }
        return false;
    };

    // Move 4: Heavy Cluster Ruin (K = 5..12 targets, Early-Prefix or Random + 1 deterministic polish!)
    auto run_move4_heavy = [&](const DagInfo& info, double T_temp, int bw,
                               std::chrono::steady_clock::time_point move_dl) -> bool {
        const int NT = static_cast<int>(info.targets.size());
        if (NT < 4) return false;

        int lo_k = std::min(5, NT);
        int hi_k = std::min(12, std::max(lo_k, (NT * 2) / 5));
        int K = rng.randint(lo_k, hi_k);

        std::vector<int> drop_seeds;
        bool early_prefix = (rng.next() & 1ULL) == 0;
        if (early_prefix) {
            // Pick K targets appearing earliest in D_work (breaks early-basin lock-in!)
            std::vector<std::pair<int, int>> by_pos;
            for (int k = 0; k < NT; ++k) {
                if (info.tnode[k] >= n_sv) by_pos.push_back({info.tnode[k], k});
            }
            std::sort(by_pos.begin(), by_pos.end());
            int take = std::min<int>(K, static_cast<int>(by_pos.size()));
            for (int i = 0; i < take; ++i) drop_seeds.push_back(by_pos[i].first);
        } else {
            // Random subset weighted toward heavy targets
            std::vector<int> idx(NT);
            std::iota(idx.begin(), idx.end(), 0);
            for (size_t i = idx.size(); i > 1; --i) {
                size_t j = static_cast<size_t>(rng.next() % i);
                std::swap(idx[i - 1], idx[j]);
            }
            for (int i = 0; i < K && i < NT; ++i) {
                if (info.tnode[idx[i]] >= n_sv) drop_seeds.push_back(info.tnode[idx[i]]);
            }
        }
        if (drop_seeds.empty()) return false;

        std::vector<DagNode> d_base;
        std::vector<i64> missing;
        drop_nodes_and_prune(D_work, info, drop_seeds, d_base, missing);
        if (missing.size() < 2) return false;

        int freed = static_cast<int>(D_work.size()) - static_cast<int>(d_base.size());
        int max_new = freed + 3;

        // Check quick hub for large cluster before greedy rebuild
        std::vector<DagNode> start_dag = d_base;
        ws.build_from_dag(p, d_base, false);
        auto hubs = discover_candidate_hubs_for_cluster(p, missing, ws, move_dl);
        if (!hubs.empty() && std::chrono::steady_clock::now() < move_dl) {
            auto rh = repair_target_on_dag(hubs[0], ws, p.value_limit, 6, fcache, 300, move_dl);
            if (rh.found && rh.cost > 0 && rh.cost <= 6) {
                append_repair_to_dag(start_dag, rh.steps, p.value_limit);
            }
        }

        int rem_budget = max_new - static_cast<int>(start_dag.size() - d_base.size());
        std::vector<DagNode> cand;
        int ord = (rng.next() % 3 == 0) ? 3 : 0;
        if (!rebuild_cluster_on_dag(p, start_dag, missing, rem_budget, ord, false,
                                    std::min(bw, 450), rng, fcache, ws, move_dl, cand)) {
            // Fallback without hub if hub consumed too much budget
            if (start_dag.size() != d_base.size() && std::chrono::steady_clock::now() < move_dl) {
                if (!rebuild_cluster_on_dag(p, d_base, missing, max_new, 0, false,
                                            std::min(bw, 450), rng, fcache, ws, move_dl, cand)) {
                    return false;
                }
            } else {
                return false;
            }
        }

        // 1 fast deterministic polish pass (Move 5 Algebraic Rewrite) BEFORE SA acceptance!
        if (opts.enable_move5 && std::chrono::steady_clock::now() < move_dl) {
            cand = apply_algebraic_dag_rewrite(p, cand, ws, move_dl);
        }
        bool imp = false, spw = false;
        commit_dag(cand, T_temp, true, imp, spw);
        return imp;
    };

    // ------------------------------------------------------------------------
    // Phase 0: Fast Deterministic Initial Polish (Move 5 + Sweep of Move 1/2/3)
    // ------------------------------------------------------------------------
    run_move5_polish();

    const auto init_sweep_dl = start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                              std::chrono::duration<double>(opts.time_per_puzzle * 0.35));

    for (int r = 0; r < std::max(1, opts.rounds); ++r) {
        if (std::chrono::steady_clock::now() >= init_sweep_dl) break;
        bool any_imp = false;

        // Deterministic Move 1 sweep over all unlocked targets sorted by excl desc
        if (opts.enable_move1) {
            DagInfo info = analyze_dag(p, D_work);
            std::vector<int> tord(info.targets.size());
            std::iota(tord.begin(), tord.end(), 0);
            std::sort(tord.begin(), tord.end(), [&](int a, int b) {
                if (info.excl_cost[a] != info.excl_cost[b]) return info.excl_cost[a] > info.excl_cost[b];
                return info.targets[a] > info.targets[b];
            });
            for (int ti : tord) {
                if (std::chrono::steady_clock::now() >= init_sweep_dl) break;
                if (ti >= static_cast<int>(info.excl_cost.size()) || info.excl_cost[ti] < 2) continue;
                uint64_t ver_before = dag_version;
                bool imp = run_move1_target(ti, info, 0.0, false, opts.beam_w, init_sweep_dl);
                if (imp) any_imp = true;
                if (dag_version != ver_before) {
                    info = analyze_dag(p, D_work);
                }
            }
        }

        // Deterministic Move 2 sweep on top shared / locked nodes
        if (opts.enable_move2 && std::chrono::steady_clock::now() < init_sweep_dl) {
            DagInfo info = analyze_dag(p, D_work);
            std::vector<std::pair<int, int>> shared_nodes;
            for (int u = n_sv; u < info.N; ++u) {
                int aff = info.node_aff_count[u];
                if (aff >= 2 && aff <= 8) {
                    int prio = (info.node_to_target[u] >= 0 ? 50 : 0) + (10 - aff);
                    shared_nodes.push_back({prio, u});
                }
            }
            std::sort(shared_nodes.begin(), shared_nodes.end(), std::greater<>());
            int lim = std::min<int>(static_cast<int>(shared_nodes.size()), 8);
            for (int k = 0; k < lim; ++k) {
                if (std::chrono::steady_clock::now() >= init_sweep_dl) break;
                uint64_t ver_before = dag_version;
                if (run_move2_node(shared_nodes[k].second, info, 0.0, false,
                                   std::min(opts.beam_w, 500), init_sweep_dl)) {
                    any_imp = true;
                    break;
                }
                if (dag_version != ver_before) break;  // Node IDs changed; re-analyze on next pass
            }
        }

        // Quick deterministic Move 3 check (try all 3 cluster strategies once!)
        if (opts.enable_move3 && std::chrono::steady_clock::now() < init_sweep_dl) {
            DagInfo info = analyze_dag(p, D_work);
            for (int st = 0; st < 3; ++st) {
                if (std::chrono::steady_clock::now() >= init_sweep_dl) break;
                uint64_t ver_before = dag_version;
                if (run_move3_hub(info, 0.0, false, std::min(opts.beam_w, 500), init_sweep_dl, st)) {
                    any_imp = true;
                }
                if (dag_version != ver_before) {
                    info = analyze_dag(p, D_work);
                }
            }
        }

        if (any_imp) run_move5_polish();
        if (!any_imp) break;
    }

    // ------------------------------------------------------------------------
    // Phase 1: Adaptive Whole-DAG Simulated Annealing Loop
    // ------------------------------------------------------------------------
    const double T_init = 1.2;
    const double T_min = 0.05;
    const int total_iters = std::max(0, opts.sa_iters);
    const double cool = (total_iters > 0) ? std::pow(T_min / T_init, 1.0 / static_cast<double>(total_iters)) : 1.0;

    double T_temp = T_init;
    int no_improve = 0;
    int reheat_threshold = std::max(30, total_iters / 4);

    for (int iter = 0; iter < total_iters; ++iter) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        if (best_len <= 1) break;

        DagInfo info = analyze_dag(p, D_work);
        const int NT = static_cast<int>(info.targets.size());
        if (NT == 0) break;

        // Per-iteration soft slice so no single move monopolizes remaining time
        auto now = std::chrono::steady_clock::now();
        auto move_dl = std::min(deadline, now + std::chrono::milliseconds(600));

        double r = rng.uniform01();
        bool improved_best = false;

        if (r < 0.35 && opts.enable_move1) {
            // Move 1: Single-Target DAG Ruin & Repair (biased toward highest excl_cost)
            int pick = -1;
            int best_w = -1;
            for (int s = 0; s < 4; ++s) {
                int c = rng.randint(0, NT - 1);
                int w = info.excl_cost[c] * 4 + bitlen64(info.targets[c]);
                if (w > best_w) {
                    best_w = w;
                    pick = c;
                }
            }
            if (pick >= 0) {
                if (info.excl_cost[pick] > 0) {
                    improved_best = run_move1_target(pick, info, T_temp, true, opts.beam_w, move_dl);
                } else if (opts.enable_move2 && info.tnode[pick] >= n_sv) {
                    improved_best = run_move2_node(info.tnode[pick], info, T_temp, true,
                                                   std::min(opts.beam_w, 600), move_dl);
                }
            }
        } else if (r < 0.60 && opts.enable_move2) {
            // Move 2: Shared-Node & Locked-Target Cone Ruin (2 <= |affected| <= 8)
            std::vector<int> cands;
            cands.reserve(info.N);
            for (int u = n_sv; u < info.N; ++u) {
                if (info.node_aff_count[u] >= 2 && info.node_aff_count[u] <= 8) {
                    cands.push_back(u);
                }
            }
            if (!cands.empty()) {
                // Tournament pick favoring locked targets and medium-size cones
                int u_pick = cands[rng.randint(0, static_cast<int>(cands.size()) - 1)];
                int u_score = (info.node_to_target[u_pick] >= 0 ? 10 : 0) +
                              (9 - info.node_aff_count[u_pick]);
                for (int s = 0; s < 2; ++s) {
                    int uc = cands[rng.randint(0, static_cast<int>(cands.size()) - 1)];
                    int sc = (info.node_to_target[uc] >= 0 ? 10 : 0) + (9 - info.node_aff_count[uc]);
                    if (sc > u_score) {
                        u_score = sc;
                        u_pick = uc;
                    }
                }
                improved_best = run_move2_node(u_pick, info, T_temp, true,
                                               std::min(opts.beam_w, 600), move_dl);
            } else if (opts.enable_move1) {
                int c = rng.randint(0, NT - 1);
                improved_best = run_move1_target(c, info, T_temp, true, opts.beam_w, move_dl);
            }
        } else if (r < 0.80 && opts.enable_move3) {
            // Move 3: Global Multi-Target Hub Insertion
            improved_best = run_move3_hub(info, T_temp, true, std::min(opts.beam_w, 600), move_dl);
        } else if (r < 0.92 && opts.enable_move4) {
            // Move 4: Heavy Cluster Ruin (K = 5..12 targets + 1 polish pass)
            improved_best = run_move4_heavy(info, T_temp, std::min(opts.beam_w, 500), move_dl);
        } else {
            // Move 5: Algebraic DAG Rewrite
            improved_best = run_move5_polish();
        }

        if (improved_best) {
            no_improve = 0;
            run_move5_polish();
        } else {
            ++no_improve;
        }

        T_temp = std::max(T_min, T_temp * cool);

        // Adaptive reheating when stuck
        if (no_improve >= reheat_threshold) {
            T_temp = std::min(T_init, std::max(T_temp * 2.5, 0.70));
            no_improve = 0;
            // Reset working DAG to best if it drifted too far above global best
            if (cur_compiled_len > best_len + 2) {
                D_work = D_best;
                cur_compiled_len = best_len;
            }
        }
    }

    // Final deterministic Move 5 + quick Move 1 polish on D_best if time remains
    if (std::chrono::steady_clock::now() < deadline && best_len > 1) {
        D_work = D_best;
        cur_compiled_len = best_len;
        run_move5_polish();
    }

    // Strict monotonicity guarantee: P_best is ALWAYS verified and <= input_prog.size()
    if (!verify_program_exact(p, P_best) || P_best.size() > input_prog.size()) {
        return input_prog;
    }
    return P_best;
}

// ============================================================================
// 9. Strict JSONL Parser & Serializer (+ --test-roundtrip Unit Test Mode)
// ============================================================================

static void skip_ws(const std::string& s, size_t& pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
        ++pos;
    }
}

static bool parse_string(const std::string& s, size_t& pos, std::string& out) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') return true;
        if (c == '\\') {
            if (pos >= s.size()) return false;
            char esc = s[pos++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default: out.push_back(esc); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

static bool parse_i64(const std::string& s, size_t& pos, i64& out) {
    skip_ws(s, pos);
    if (pos >= s.size()) return false;
    bool neg = false;
    if (s[pos] == '-') {
        neg = true;
        ++pos;
    }
    if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
    u64 v = 0;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        v = v * 10ULL + static_cast<u64>(s[pos] - '0');
        ++pos;
    }
    out = neg ? -static_cast<i64>(v) : static_cast<i64>(v);
    return true;
}

static bool parse_i64_array(const std::string& s, size_t& pos, std::vector<i64>& out) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') return false;
    ++pos;
    out.clear();
    skip_ws(s, pos);
    if (pos < s.size() && s[pos] == ']') {
        ++pos;
        return true;
    }
    while (pos < s.size()) {
        i64 v = 0;
        if (!parse_i64(s, pos, v)) return false;
        out.push_back(v);
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < s.size() && s[pos] == ']') {
            ++pos;
            return true;
        }
        return false;
    }
    return false;
}

static bool parse_program_array(const std::string& s, size_t& pos, std::vector<Instr>& out) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') return false;
    ++pos;
    out.clear();
    skip_ws(s, pos);
    if (pos < s.size() && s[pos] == ']') {
        ++pos;
        return true;
    }
    while (pos < s.size()) {
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != '[') return false;
        ++pos;
        std::string op_str;
        i64 ri = 0, rj = 0, rd = 0;
        if (!parse_string(s, pos, op_str)) return false;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos++] != ',') return false;
        if (!parse_i64(s, pos, ri)) return false;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos++] != ',') return false;
        if (!parse_i64(s, pos, rj)) return false;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos++] != ',') return false;
        if (!parse_i64(s, pos, rd)) return false;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos++] != ']') return false;

        uint8_t op = 255;
        if (op_str == "+") op = OP_ADD;
        else if (op_str == "-") op = OP_SUB;
        else if (op_str == "*") op = OP_MUL;
        else if (op_str == "/") op = OP_DIV;
        if (op > 3) return false;
        out.push_back(Instr{op, static_cast<uint8_t>(ri), static_cast<uint8_t>(rj),
                            static_cast<uint8_t>(rd)});

        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < s.size() && s[pos] == ']') {
            ++pos;
            return true;
        }
        return false;
    }
    return false;
}

static void skip_json_value(const std::string& s, size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size()) return;
    char c = s[pos];
    if (c == '"') {
        std::string tmp;
        parse_string(s, pos, tmp);
    } else if (c == '[' || c == '{') {
        char open = c, close = (c == '[') ? ']' : '}';
        int depth = 0;
        bool in_str = false;
        while (pos < s.size()) {
            char ch = s[pos++];
            if (in_str) {
                if (ch == '\\' && pos < s.size()) ++pos;
                else if (ch == '"') in_str = false;
            } else {
                if (ch == '"') in_str = true;
                else if (ch == open) ++depth;
                else if (ch == close && --depth == 0) break;
            }
        }
    } else {
        while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
               s[pos] != ' ' && s[pos] != '\t' && s[pos] != '\r' && s[pos] != '\n') ++pos;
    }
}

static bool parse_input_json(const std::string& line, Puzzle& p, std::vector<Instr>& prog) {
    size_t pos = 0;
    skip_ws(line, pos);
    if (pos >= line.size() || line[pos] != '{') return false;
    ++pos;
    p = Puzzle{};
    prog.clear();
    while (pos < line.size()) {
        skip_ws(line, pos);
        if (pos < line.size() && line[pos] == '}') {
            ++pos;
            return true;
        }
        std::string key;
        if (!parse_string(line, pos, key)) return false;
        skip_ws(line, pos);
        if (pos >= line.size() || line[pos] != ':') return false;
        ++pos;

        if (key == "id") {
            if (!parse_string(line, pos, p.id)) return false;
        } else if (key == "starting_values") {
            if (!parse_i64_array(line, pos, p.starting_values)) return false;
        } else if (key == "targets") {
            if (!parse_i64_array(line, pos, p.targets)) return false;
        } else if (key == "value_limit") {
            if (!parse_i64(line, pos, p.value_limit)) return false;
        } else if (key == "registers") {
            i64 r = 48;
            if (!parse_i64(line, pos, r)) return false;
            p.registers = static_cast<int>(r);
        } else if (key == "program") {
            if (!parse_program_array(line, pos, prog)) return false;
        } else {
            skip_json_value(line, pos);
        }

        skip_ws(line, pos);
        if (pos < line.size() && line[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < line.size() && line[pos] == '}') {
            ++pos;
            return true;
        }
        return false;
    }
    return false;
}

static std::string escape_json_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else {
            out.push_back(c);
        }
    }
    return out;
}

static std::string serialize_program_json(const std::vector<Instr>& prog) {
    std::string out;
    out.reserve(prog.size() * 14 + 4);
    out.push_back('[');
    char buf[32];
    for (size_t i = 0; i < prog.size(); ++i) {
        if (i > 0) out.push_back(',');
        int n = std::snprintf(buf, sizeof(buf), "[\"%c\",%u,%u,%u]",
                              OP_CHARS[prog[i].op],
                              static_cast<unsigned>(prog[i].i),
                              static_cast<unsigned>(prog[i].j),
                              static_cast<unsigned>(prog[i].d));
        out.append(buf, static_cast<size_t>(n));
    }
    out.push_back(']');
    return out;
}

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    SaOpts opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--sa-iters" && i + 1 < argc) {
            opts.sa_iters = std::atoi(argv[++i]);
        } else if (arg == "--time-per-puzzle" && i + 1 < argc) {
            opts.time_per_puzzle = std::atof(argv[++i]);
        } else if (arg == "--beam-w" && i + 1 < argc) {
            opts.beam_w = std::atoi(argv[++i]);
        } else if (arg == "--rounds" && i + 1 < argc) {
            opts.rounds = std::atoi(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            opts.seed = static_cast<u64>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--test-roundtrip") {
            opts.test_roundtrip = true;
        } else if (arg == "--no-move1") {
            opts.enable_move1 = false;
        } else if (arg == "--no-move2") {
            opts.enable_move2 = false;
        } else if (arg == "--no-move3") {
            opts.enable_move3 = false;
        } else if (arg == "--no-move4") {
            opts.enable_move4 = false;
        } else if (arg == "--no-move5") {
            opts.enable_move5 = false;
        } else if (arg == "--debug-stats") {
            opts.debug_stats = true;
        }
    }

    std::vector<Puzzle> puzzles;
    std::vector<std::vector<Instr>> input_progs;
    std::string line;
    while (std::getline(std::cin, line)) {
        size_t pos = 0;
        skip_ws(line, pos);
        if (pos >= line.size()) continue;
        Puzzle p;
        std::vector<Instr> prog;
        if (!parse_input_json(line, p, prog)) {
            std::cerr << "Failed to parse JSON line: " << line << "\n";
            return 1;
        }
        puzzles.push_back(std::move(p));
        input_progs.push_back(std::move(prog));
    }

    const size_t N = puzzles.size();

    if (opts.test_roundtrip) {
        for (size_t idx = 0; idx < N; ++idx) {
            auto dag = lift_program_to_dag(puzzles[idx], input_progs[idx], true);
            auto sr = schedule_dag_to_48(puzzles[idx], dag, splitmix64(opts.seed ^ idx));
            std::string out = "{\"id\":\"" + escape_json_str(puzzles[idx].id) +
                              "\",\"valid\":" + (sr.valid ? "true" : "false") +
                              ",\"dag_nodes\":" + std::to_string(dag.size()) +
                              ",\"peak_live\":" + std::to_string(sr.peak_live) +
                              ",\"used_spill\":" + (sr.used_spill ? "true" : "false") +
                              ",\"program\":" + serialize_program_json(sr.program) + "}\n";
            std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
        }
        std::cout.flush();
        return 0;
    }

    std::vector<std::vector<Instr>> results(N);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int64_t idx = 0; idx < static_cast<int64_t>(N); ++idx) {
        results[static_cast<size_t>(idx)] =
            optimize_vdag_sa(puzzles[static_cast<size_t>(idx)],
                             input_progs[static_cast<size_t>(idx)], opts);
    }

    for (size_t idx = 0; idx < N; ++idx) {
        std::string out = "{\"id\":\"" + escape_json_str(puzzles[idx].id) +
                          "\",\"program\":" + serialize_program_json(results[idx]) + "}\n";
        std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
    }
    std::cout.flush();
    return 0;
}
