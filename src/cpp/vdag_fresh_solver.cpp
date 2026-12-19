// OpenMP-parallel C++17 Structure-First + Rich-Kernel Unbounded Value-DAG Beam Constructor
// Solver #10: cpp_vdag_fresh (Santa 2026 - The Elf Calculator)
//
// Architecture:
//   1. Strict __int128 arithmetic safety, exact a % b == 0 division, deterministic --seed,
//      and exact internal C++ self-verifier matching src/verifier.py on EVERY candidate.
//   2. Component 1 - Exact BFS Bootstrap Constants (bootstrap_small_constants):
//      Depth-limited BFS (depth <= 4, values <= 4096) from starting_values finding minimum-step
//      recipes for high-utility small constants {1..100}; minimal seed (<= 8 ops) + lazy
//      materialization ONLY when a derivation actually uses them (verified via backward DCE).
//   3. Component 2 - Full Target-Anchor & Hidden-Atom Graph (build_anchor_forest):
//      Direct target-to-target anchors (additive |Ti-Tj| <= 2^20, near-multiples k*Tj +- e
//      for 1 <= k <= 128, |e| <= 8192, CF rational links q*Ti = p*Tj +- e for 1 <= p,q <= 64,
//      exact division Ti = Tj / k), hidden shared bases (pairwise gcd >= 64, Difference-GCD
//      H >= 100 catching affine m_i*H + R with large R, +/-256 segmented smooth sieve +
//      bounded Brent Pollard's Rho bilinear atoms m*a_i*a_j + e), partitioned into Anchor
//      Clusters ordered to kill cluster-local intermediates immediately (slashing peak_live).
//   4. Component 3 - Rich-Kernel Unbounded Value-DAG Derivation Engine (derive_on_vdag):
//      Incremental FreshWorkspace (<= 320 V_avail nodes, R1 + V_mod[d]): 0/1/2-op hits,
//      3-op R1 op R1 balanced trees + top-32 Residual-Bridge Harvester (4/5/6-op) + exact-div
//      pre-transforms X = T * d <= vl (2 <= d <= 16), unrestricted 2-op V_mod[d] congruence
//      (ANY v <= vl) & 3-op zero-table R1 congruence (incl. gcd(a,d) > 1), unrestricted
//      shifted-target factorization (trial div + bounded Brent Pollard's Rho on T, |T +- v|),
//      multi-root congruence backward beam (beam_w = 500), and register-pressure tie-breaking.
//   5. Component 4 - Multi-Trajectory Parallel Value-DAG Beam + Built-In Prefix Wash:
//      8 diverse trajectories (Cluster-First Atom-Seeded Beams, Greedy-Cheapest-Next Beams,
//      Low-Pressure Live-Capped Trajectory, Hardest-First/Descending, Ascending Anchor-Follow,
//      Seeded Randomized Basin), algebraic DAG rewrite + 2-pass Startup-Tax Prefix Wash
//      (re-deriving 10..14 earliest/highest-marginal targets incl. locked excl==0 targets with
//      <= 4 downstream readers over the full DAG), and upgraded schedule_dag_to_48 (Stage 1
//      fast greedy, Stage 2 multi-heuristic + 64 trials, Stage 2.5 Bottleneck Squeezing,
//      spill/recompute fallback, post-schedule SSA CSE + DCE).
//
// Compiled with:
//   g++ -std=c++17 -O3 -march=native -fopenmp src/cpp/vdag_fresh_solver.cpp -o bin/vdag_fresh_solver.exe
//
// Protocol (stdin -> stdout):
//   Reads JSONL: {"id":"...", "starting_values":[...], "targets":[...], "value_limit":N, "registers":48}
//   Writes JSONL: {"id":"...", "program":[["+",0,1,2],...]}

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

struct FreshOpts {
    int beam_w = 8;
    u64 seed = 42ULL;
    double time_per_puzzle = 9.5;
    int trajectories = 8;
    bool enable_bootstrap = true;
    bool enable_anchors = true;
    bool enable_prefix_wash = true;
    bool debug_stats = false;
    bool test_bootstrap = false;
    bool test_anchors = false;
};

struct ChainStep {
    i64 val = 0;
    i64 p1_val = 0;
    i64 p2_val = 0;
    uint8_t op = 0;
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

static inline u64 modinv_u64(u64 a, u64 m) {
    if (m <= 1) return 0;
    i64 t = 0, newt = 1;
    i64 r = static_cast<i64>(m), newr = static_cast<i64>(a % m);
    while (newr != 0) {
        i64 q = r / newr;
        i64 tmp_t = t - q * newt;
        t = newt;
        newt = tmp_t;
        i64 tmp_r = r - q * newr;
        r = newr;
        newr = tmp_r;
    }
    if (r != 1) return 0;
    if (t < 0) t += static_cast<i64>(m);
    return static_cast<u64>(t);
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
    int total_steps = 0;
    static constexpr u64 C_VALS[4] = {1ULL, 3ULL, 5ULL, 7ULL};
    for (int ci = 0; ci < 4 && total_steps < max_steps; ++ci) {
        int rem_budget = max_steps - total_steps;
        int c_limit = (ci == 0) ? std::max(64, (max_steps * 55) / 100)
                                : ((ci == 1) ? std::max(48, (max_steps * 25) / 100)
                                             : std::max(32, rem_budget));
        c_limit = std::min(c_limit, rem_budget);

        u64 c = M.to_mont(C_VALS[ci] % n);
        u64 y = M.to_mont((2ULL + static_cast<u64>(ci)) % n);
        u64 q = M.one;
        u64 r = 1;
        u64 g = 1;
        u64 x = y, ys = y;
        int steps = 0;
        while (g == 1 && steps < c_limit) {
            x = y;
            for (u64 i = 0; i < r && steps < c_limit; ++i, ++steps, ++total_steps) {
                y = M.add(M.mul(y, y), c);
            }
            u64 k = 0;
            while (k < r && g == 1 && steps < c_limit) {
                ys = y;
                u64 lim = std::min<u64>(32ULL, r - k);
                for (u64 i = 0; i < lim && steps < c_limit; ++i, ++steps, ++total_steps) {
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

static const std::vector<int>& small_primes_4096() {
    static const std::vector<int> primes = []() {
        std::vector<uint8_t> comp(4097, 0);
        std::vector<int> out;
        for (int i = 2; i <= 4096; ++i) {
            if (!comp[i]) {
                out.push_back(i);
                for (int j = i * i; j <= 4096; j += i) comp[j] = 1;
            }
        }
        return out;
    }();
    return primes;
}

struct FactorCache {
    struct Entry {
        std::vector<u64> factors;
        uint16_t tried_rho = 0;
        bool complete = true;
    };
    std::unordered_map<u64, Entry> cache;

    const std::vector<u64>& factor(u64 n, int rho_steps = 180) {
        auto it = cache.find(n);
        if (it != cache.end() && (it->second.complete || static_cast<int>(it->second.tried_rho) >= rho_steps)) {
            return it->second.factors;
        }
        Entry ent;
        ent.tried_rho = static_cast<uint16_t>(std::min(rho_steps, 65535));
        ent.complete = true;
        if (n <= 1) {
            auto& slot = cache[n];
            slot = std::move(ent);
            return slot.factors;
        }
        u64 rem = n;
        static constexpr u64 SMALL_P[] = {
            2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
            59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127,
            131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199
        };
        for (u64 p : SMALL_P) {
            if (p * p > rem) break;
            while (rem % p == 0) {
                ent.factors.push_back(p);
                rem /= p;
            }
        }
        if (rem > 1) {
            if (rem < 200ULL * 200ULL) {
                ent.factors.push_back(rem);
            } else {
                std::vector<u64> stk = {rem};
                int splits = 0;
                int step_budget = rho_steps;
                while (!stk.empty() && splits < 16) {
                    u64 cur = stk.back();
                    stk.pop_back();
                    if (cur <= 1) continue;
                    if (cur < 200ULL * 200ULL || is_prime64(cur)) {
                        ent.factors.push_back(cur);
                        continue;
                    }
                    if (step_budget <= 0) {
                        ent.factors.push_back(cur);
                        ent.complete = false;
                        continue;
                    }
                    u64 d = pollard_rho_bounded(cur, step_budget);
                    if (d == 0 || d == cur) {
                        ent.factors.push_back(cur);
                        ent.complete = false;
                        step_budget = 0;
                    } else {
                        ++splits;
                        step_budget = std::max(100, (step_budget * 3) / 4);
                        stk.push_back(d);
                        stk.push_back(cur / d);
                    }
                }
                for (u64 left : stk) {
                    if (left > 1) {
                        ent.factors.push_back(left);
                        if (!is_prime64(left)) ent.complete = false;
                    }
                }
            }
        }
        std::sort(ent.factors.begin(), ent.factors.end());
        if (cache.size() > 32768) cache.clear();
        auto& slot = cache[n];
        slot = std::move(ent);
        return slot.factors;
    }
};

// ============================================================================
// 3. Post-Schedule SSA CSE + DCE, Value-DAG Prune/Rewrite & 48-Reg Scheduler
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

static std::vector<Instr> build_binary_fallback(const Puzzle& p) {
    std::vector<Instr> prog;
    std::vector<i64> rem;
    for (i64 t : p.targets) {
        bool has = false;
        for (i64 s : p.starting_values) if (s == t) has = true;
        if (!has) rem.push_back(t);
    }
    std::sort(rem.begin(), rem.end());
    rem.erase(std::unique(rem.begin(), rem.end()), rem.end());
    if (rem.empty()) return prog;

    const int R = p.registers;
    const int r_acc = R - 1;
    const int r_one = R - 2;
    const int r_two = R - 3;

    int reg_of_1 = -1;
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        if (p.starting_values[i] == 1) reg_of_1 = static_cast<int>(i);
    }
    if (reg_of_1 == -1) {
        prog.push_back({OP_DIV, 0, 0, static_cast<uint8_t>(r_one)});
        reg_of_1 = r_one;
    }

    int reg_of_2 = -1;
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        if (p.starting_values[i] == 2) reg_of_2 = static_cast<int>(i);
    }
    if (reg_of_2 == -1 && p.value_limit >= 2) {
        prog.push_back({OP_ADD, static_cast<uint8_t>(reg_of_1), static_cast<uint8_t>(reg_of_1),
                        static_cast<uint8_t>(r_two)});
        reg_of_2 = r_two;
    }

    for (i64 t : rem) {
        if (t == 1) continue;
        if (t == 2 && reg_of_2 >= 0) continue;
        int msb = bitlen64(t) - 1;
        if (msb == 1) {
            prog.push_back({OP_ADD, static_cast<uint8_t>(reg_of_2), static_cast<uint8_t>(reg_of_1),
                            static_cast<uint8_t>(r_acc)});
            continue;
        }
        if ((t >> (msb - 1)) & 1LL) {
            prog.push_back({OP_ADD, static_cast<uint8_t>(reg_of_2), static_cast<uint8_t>(reg_of_1),
                            static_cast<uint8_t>(r_acc)});
        } else {
            prog.push_back({OP_ADD, static_cast<uint8_t>(reg_of_1), static_cast<uint8_t>(reg_of_1),
                            static_cast<uint8_t>(r_acc)});
        }
        for (int b = msb - 2; b >= 0; --b) {
            prog.push_back({OP_ADD, static_cast<uint8_t>(r_acc), static_cast<uint8_t>(r_acc),
                            static_cast<uint8_t>(r_acc)});
            if ((t >> b) & 1LL) {
                prog.push_back({OP_ADD, static_cast<uint8_t>(r_acc), static_cast<uint8_t>(reg_of_1),
                                static_cast<uint8_t>(r_acc)});
            }
        }
    }
    return prog;
}

static std::vector<DagNode> prune_and_dedup_dag(const Puzzle& p, const std::vector<DagNode>& raw,
                                                bool require_all_targets = true) {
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
        if (it == val_first.end()) {
            if (require_all_targets) return {};
            continue;
        }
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

// Algebraic DAG Rewrite: distributive factoring (a*c +- b*c -> (a+-b)*c) + associative CSE + DCE
static std::vector<DagNode> algebraic_rewrite_dag(const Puzzle& p, const std::vector<DagNode>& in_dag) {
    std::vector<DagNode> cur = prune_and_dedup_dag(p, in_dag);
    if (cur.empty()) return {};
    const int n_sv = static_cast<int>(p.starting_values.size());
    const i64 vl = p.value_limit;

    std::unordered_set<uint64_t> tset;
    for (i64 t : p.targets) tset.insert(static_cast<uint64_t>(t));

    for (int pass = 0; pass < 3; ++pass) {
        const int N = static_cast<int>(cur.size());
        std::vector<int> fanout(N, 0);
        for (int u = n_sv; u < N; ++u) {
            ++fanout[cur[u].p1];
            if (cur[u].p2 != cur[u].p1) ++fanout[cur[u].p2];
        }
        std::unordered_map<uint64_t, int> val_pos;
        val_pos.reserve(static_cast<size_t>(N) * 2 + 16);
        for (int u = 0; u < N; ++u) val_pos[cur[u].val] = u;

        bool improved = false;
        for (int u = n_sv; u < N && !improved; ++u) {
            const DagNode& dn = cur[u];
            // 1. Distributive factoring: u = (a*c) +- (b*c) -> (a +- b) * c
            if (dn.op == OP_ADD || dn.op == OP_SUB) {
                int p1 = dn.p1, p2 = dn.p2;
                if (p1 >= n_sv && p2 >= n_sv && cur[p1].op == OP_MUL && cur[p2].op == OP_MUL) {
                    bool p1_free = (fanout[p1] == 1 && !tset.count(cur[p1].val));
                    bool p2_free = (fanout[p2] == 1 && !tset.count(cur[p2].val));
                    if (p1_free || p2_free) {
                        int a1[2] = {cur[p1].p1, cur[p1].p2};
                        int a2[2] = {cur[p2].p1, cur[p2].p2};
                        for (int i = 0; i < 2 && !improved; ++i) {
                            for (int j = 0; j < 2 && !improved; ++j) {
                                if (a1[i] != a2[j]) continue;
                                int c = a1[i];
                                int a = a1[1 - i];
                                int b = a2[1 - j];
                                i64 ab_val = 0;
                                if (!eval_op_safe(dn.op, static_cast<i64>(cur[a].val),
                                                  static_cast<i64>(cur[b].val), vl, ab_val)) {
                                    continue;
                                }
                                i64 prod = 0;
                                if (!eval_op_safe(OP_MUL, ab_val, static_cast<i64>(cur[c].val), vl, prod) ||
                                    static_cast<uint64_t>(prod) != dn.val) {
                                    continue;
                                }
                                auto it_ab = val_pos.find(static_cast<uint64_t>(ab_val));
                                bool ab_exists_before = (it_ab != val_pos.end() && it_ab->second < u);
                                // Saves >= 1 op if both p1,p2 become dead, OR if ab already exists and >= 1 dies!
                                if ((p1_free && p2_free) || (ab_exists_before && (p1_free || p2_free))) {
                                    std::vector<DagNode> cand;
                                    cand.reserve(cur.size() + 1);
                                    for (int k = 0; k < u; ++k) cand.push_back(cur[k]);
                                    uint16_t ab_idx = 0;
                                    if (ab_exists_before) {
                                        ab_idx = static_cast<uint16_t>(it_ab->second);
                                    } else {
                                        ab_idx = static_cast<uint16_t>(cand.size());
                                        cand.push_back(DagNode{static_cast<uint64_t>(ab_val),
                                                               static_cast<uint16_t>(a),
                                                               static_cast<uint16_t>(b), dn.op});
                                    }
                                    uint16_t new_u = static_cast<uint16_t>(cand.size());
                                    cand.push_back(DagNode{dn.val, ab_idx, static_cast<uint16_t>(c), OP_MUL});
                                    int shift = static_cast<int>(new_u) - u;
                                    for (int k = u + 1; k < N; ++k) {
                                        DagNode nk = cur[k];
                                        if (nk.p1 >= u) nk.p1 = static_cast<uint16_t>(nk.p1 + shift);
                                        if (nk.p2 >= u) nk.p2 = static_cast<uint16_t>(nk.p2 + shift);
                                        cand.push_back(nk);
                                    }
                                    auto pruned = prune_and_dedup_dag(p, cand);
                                    if (!pruned.empty() && pruned.size() < cur.size()) {
                                        cur = std::move(pruned);
                                        improved = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (improved) break;

            // 2. Associative CSE: u = (x op y) op z where (x op z) or (y op z) already exists before u
            if (dn.op == OP_ADD || dn.op == OP_MUL) {
                int sides[2] = {dn.p1, dn.p2};
                for (int s = 0; s < 2 && !improved; ++s) {
                    int m = sides[s];
                    int z = sides[1 - s];
                    if (m < n_sv || cur[m].op != dn.op) continue;
                    if (fanout[m] != 1 || tset.count(cur[m].val)) continue;
                    int x = cur[m].p1, y = cur[m].p2;
                    int xy[2] = {x, y};
                    for (int t = 0; t < 2 && !improved; ++t) {
                        int a = xy[t], b = xy[1 - t];
                        i64 az = 0;
                        if (!eval_op_safe(dn.op, static_cast<i64>(cur[a].val),
                                          static_cast<i64>(cur[z].val), vl, az)) continue;
                        auto it = val_pos.find(static_cast<uint64_t>(az));
                        if (it != val_pos.end() && it->second < u && it->second != m) {
                            i64 chk = 0;
                            if (!eval_op_safe(dn.op, az, static_cast<i64>(cur[b].val), vl, chk) ||
                                static_cast<uint64_t>(chk) != dn.val) continue;
                            std::vector<DagNode> cand = cur;
                            cand[u].p1 = static_cast<uint16_t>(it->second);
                            cand[u].p2 = static_cast<uint16_t>(b);
                            auto pruned = prune_and_dedup_dag(p, cand);
                            if (!pruned.empty() && pruned.size() < cur.size()) {
                                cur = std::move(pruned);
                                improved = true;
                            }
                        }
                    }
                }
            }
        }
        if (!improved) break;
    }
    return cur;
}

// Upgraded 48-Reg Scheduler (Stage 1 Fast Greedy + Stage 2 Multi-Heuristic + Stage 2.5 Squeezing + Spill)
struct ScheduleResult {
    bool valid = false;
    std::vector<Instr> program;
    std::vector<int> topo_order;
    int peak_live = 0;
    bool used_spill = false;
};

static bool fast_greedy_schedule_no_spill(const Puzzle& p, const std::vector<DagNode>& dag,
                                          std::vector<Instr>& prog_out, int& peak_out,
                                          std::vector<int>* order_out = nullptr) {
    peak_out = INF_INT;
    prog_out.clear();
    if (order_out) order_out->clear();
    if (dag.empty()) return false;

    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int R = p.registers;

    if (N == n_sv) {
        peak_out = 0;
        return verify_program_exact(p, prog_out);
    }

    std::vector<int> rem_c(N, 0);
    std::vector<int> indeg(N, 0);
    int total_edges = 0;
    for (int u = n_sv; u < N; ++u) {
        int p1 = dag[u].p1;
        int p2 = dag[u].p2;
        ++rem_c[p1];
        ++total_edges;
        if (p1 >= n_sv) ++indeg[u];
        if (p2 != p1) {
            ++rem_c[p2];
            ++total_edges;
            if (p2 >= n_sv) ++indeg[u];
        }
    }
    std::vector<int> init_fanout = rem_c;

    std::vector<int> off(N + 1, 0);
    for (int i = 0; i < N; ++i) off[i + 1] = off[i] + rem_c[i];
    std::vector<int> csr(static_cast<size_t>(total_edges));
    std::vector<int> cur_pos = off;
    for (int u = n_sv; u < N; ++u) {
        int p1 = dag[u].p1;
        int p2 = dag[u].p2;
        csr[cur_pos[p1]++] = u;
        if (p2 != p1) csr[cur_pos[p2]++] = u;
    }

    std::vector<int> ready;
    ready.reserve(N);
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
    if (peak > R) {
        peak_out = peak;
        return false;
    }

    for (int u = n_sv; u < N; ++u) {
        if (indeg[u] == 0) ready.push_back(u);
    }

    prog_out.reserve(static_cast<size_t>(N - n_sv));
    if (order_out) order_out->reserve(static_cast<size_t>(N - n_sv));

    while (!ready.empty()) {
        int best_pos = 0;
        double best_key = 1e30;
        const size_t rsz = ready.size();

        for (size_t idx = 0; idx < rsz; ++idx) {
            int u = ready[idx];
            int p1 = dag[u].p1;
            int p2 = dag[u].p2;
            int freed = (rem_c[p1] == 1 ? 1 : 0) + ((p2 != p1 && rem_c[p2] == 1) ? 1 : 0);
            int stays = (rem_c[u] > 0 ? 1 : 0);
            int delta = stays - freed;
            int peak_u = live + (freed == 0 ? 1 : 0);
            int min_prem = (rem_c[p1] < rem_c[p2]) ? rem_c[p1] : rem_c[p2];
            int sum_prem = rem_c[p1] + ((p2 != p1) ? rem_c[p2] : 0);
            int pfan = init_fanout[p1] + ((p2 != p1) ? init_fanout[p2] : 0);

            double key = delta * 1000.0 + min_prem * 14.0 + sum_prem * 2.0 -
                         static_cast<double>(pfan) * 0.4 + static_cast<double>(rem_c[u]) * 1.5;
            if (peak_u > R) key += 100000.0 * (peak_u - R);

            if (key < best_key) {
                best_key = key;
                best_pos = static_cast<int>(idx);
            }
        }

        int u = ready[best_pos];
        ready[best_pos] = ready.back();
        ready.pop_back();
        if (order_out) order_out->push_back(u);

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
        if (peak > R) {
            peak_out = peak;
            prog_out.clear();
            return false;
        }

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
            peak_out = std::max(peak, R + 1);
            prog_out.clear();
            return false;
        }

        prog_out.push_back(Instr{dag[u].op, static_cast<uint8_t>(r1),
                                 static_cast<uint8_t>(r2), static_cast<uint8_t>(dst)});
        if (rem_c[p1] == 0) {
            node_in_reg[r1] = -1;
            reg_of[p1] = -1;
        }
        if (p2 != p1 && rem_c[p2] == 0) {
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
        live = live - freed + (rem_c[u] > 0 ? 1 : 0);

        for (int e = off[u]; e < off[u + 1]; ++e) {
            int v = csr[e];
            if (--indeg[v] == 0) ready.push_back(v);
        }
    }

    peak_out = peak;
    if (static_cast<int>(prog_out.size()) != N - n_sv) {
        prog_out.clear();
        return false;
    }
    return true;
}

static ScheduleResult schedule_pruned_dag_stage2(const Puzzle& p, const std::vector<DagNode>& dag,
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

    {
        std::vector<Instr> fast_prog;
        std::vector<int> fast_ord;
        int fast_peak = INF_INT;
        if (fast_greedy_schedule_no_spill(p, dag, fast_prog, fast_peak, &fast_ord) &&
            verify_program_exact(p, fast_prog)) {
            out.valid = true;
            out.program = std::move(fast_prog);
            out.topo_order = std::move(fast_ord);
            out.peak_live = fast_peak;
            out.used_spill = false;
            return out;
        }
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

    std::vector<int> ershov(N, 1);
    std::vector<int> cone_sz(N, 0);
    for (int u = n_sv; u < N; ++u) {
        int e1 = ershov[dag[u].p1];
        int e2 = ershov[dag[u].p2];
        ershov[u] = (e1 == e2) ? (e1 + 1) : std::max(e1, e2);
        cone_sz[u] = 1 + cone_sz[dag[u].p1] + ((dag[u].p2 != dag[u].p1) ? cone_sz[dag[u].p2] : 0);
        if (cone_sz[u] > 10000) cone_sz[u] = 10000;
    }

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
                int delta = stays - freed;
                int peak_u = live + (freed == 0 ? 1 : 0);
                int min_prem = std::min(rem_c[p1], rem_c[p2]);
                int sum_prem = rem_c[p1] + ((p2 != p1) ? rem_c[p2] : 0);
                int parent_fanout = init_rem_consumers[p1] + ((p2 != p1) ? init_rem_consumers[p2] : 0);

                double key = 0.0;
                if (peak_u > R) key += 100000.0 * (peak_u - R);

                if (mode == 0) {
                    key += delta * 1000.0 + min_prem * 14.0 + sum_prem * 2.0 -
                           static_cast<double>(parent_fanout) * 0.4 +
                           static_cast<double>(rem_c[u]) * 1.5;
                } else if (mode == 1) {
                    bool is_leaf = (rem_c[u] == 0);
                    double leaf_bonus = is_leaf ? -1600.0 : 0.0;
                    double chain_pull = static_cast<double>(std::min(dist_to_leaf[u], 16)) * 28.0;
                    double recency_pull = -static_cast<double>(ready_age[u]) * 1.8;
                    key += delta * 1200.0 + leaf_bonus + chain_pull + recency_pull + min_prem * 12.0;
                } else if (mode == 2) {
                    double pressure = (live >= R - 8) ? 2200.0 : 450.0;
                    key += delta * pressure - static_cast<double>(ershov[u]) * 45.0 +
                           min_prem * 8.0 + static_cast<double>(rem_c[u]) * 1.0;
                } else {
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
    int second_best_peak = INF_INT;
    std::vector<int> best_order;
    std::vector<int> second_best_order;
    std::vector<int> pull_order;
    std::vector<Instr> cand_prog;

    auto try_order = [&](const std::vector<int>& ord) -> bool {
        if (static_cast<int>(ord.size()) != N - n_sv) return false;
        int pk = simulate_order_no_spill(ord, cand_prog);
        if (pk < best_peak) {
            if (!best_order.empty()) {
                second_best_peak = best_peak;
                second_best_order = std::move(best_order);
            }
            best_peak = pk;
            best_order = ord;
        } else if (pk < second_best_peak && ord != best_order) {
            second_best_peak = pk;
            second_best_order = ord;
        }
        if (pk <= R && verify_program_exact(p, cand_prog)) {
            out.valid = true;
            out.program = std::move(cand_prog);
            out.topo_order = ord;
            out.peak_live = pk;
            out.used_spill = false;
            return true;
        }
        return false;
    };

    FastRng rng(rng_seed ^ splitmix64(static_cast<u64>(N * 131 + p.targets.size())));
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
    if (try_order(build_greedy_order(0, rng, 0.0))) return out;

    for (int trial = 0; trial < 16; ++trial) {
        double noise = 0.20 + 0.14 * static_cast<double>(trial % 10);
        if (try_order(build_greedy_order(3, rng, noise))) return out;
    }

    // Stage 2.5: Bottleneck Live-Range Squeezing (49..60 -> <= 48)
    auto run_stage25_squeeze = [&](int p1_passes, int p2_passes) -> bool {
        if (best_peak <= R || best_peak > R + 12 || best_order.empty()) return false;
        const int M = N - n_sv;
        struct OrderProfile {
            int peak = INF_INT;
            int peak_cnt = INF_INT;
            int excess_sum = INF_INT;
            bool valid_topo = false;
        };

        std::vector<int> rem_tmp(N);
        std::vector<int> pos_tmp(N);
        std::vector<int> peak_at(M);
        std::vector<int> first_use(N);
        std::vector<int> last_use(N);

        auto eval_profile = [&](const std::vector<int>& ord, bool fill_peak_at) -> OrderProfile {
            OrderProfile prof;
            for (int i = 0; i < N; ++i) {
                rem_tmp[i] = init_rem_consumers[i];
                pos_tmp[i] = (i < n_sv) ? -1 : -2;
            }
            int live = 0;
            for (int i = 0; i < n_sv; ++i) if (rem_tmp[i] > 0) ++live;
            int pk = live, pk_cnt = 0, ex_sum = 0;
            for (int t = 0; t < M; ++t) {
                int u = ord[t];
                int p1 = dag[u].p1, p2 = dag[u].p2;
                if (pos_tmp[p1] == -2 || pos_tmp[p2] == -2) {
                    prof.valid_topo = false;
                    return prof;
                }
                int freed = 0;
                if (--rem_tmp[p1] == 0) ++freed;
                if (p2 != p1 && --rem_tmp[p2] == 0) ++freed;
                int pk_t = live + (freed == 0 ? 1 : 0);
                if (fill_peak_at) peak_at[t] = pk_t;
                if (pk_t > pk) {
                    pk = pk_t;
                    pk_cnt = 1;
                } else if (pk_t == pk) {
                    ++pk_cnt;
                }
                if (pk_t > R) ex_sum += (pk_t - R);
                pos_tmp[u] = t;
                live = live - freed + (init_rem_consumers[u] > 0 ? 1 : 0);
            }
            prof.peak = pk;
            prof.peak_cnt = pk_cnt;
            prof.excess_sum = ex_sum;
            prof.valid_topo = true;
            return prof;
        };

        auto is_better_prof = [](const OrderProfile& a, const OrderProfile& b) -> bool {
            if (!a.valid_topo) return false;
            if (!b.valid_topo) return true;
            if (a.peak != b.peak) return a.peak < b.peak;
            if (a.peak_cnt != b.peak_cnt) return a.peak_cnt < b.peak_cnt;
            return a.excess_sum < b.excess_sum;
        };

        auto squeeze_order = [&](std::vector<int>& ord, int max_passes) -> int {
            OrderProfile cur_p = eval_profile(ord, true);
            if (!cur_p.valid_topo) return INF_INT;

            std::vector<int> cand(M);
            std::vector<int> best_move_ord(M);
            std::vector<int> pos_of(N);
            std::vector<uint8_t> in_sub(N, 0);

            for (int pass = 0; pass < max_passes && cur_p.peak > R; ++pass) {
                for (int i = 0; i < n_sv; ++i) pos_of[i] = -1;
                for (int t = 0; t < M; ++t) pos_of[ord[t]] = t;
                for (int i = 0; i < N; ++i) {
                    first_use[i] = INF_INT;
                    last_use[i] = -1;
                }
                for (int t = 0; t < M; ++t) {
                    int u = ord[t];
                    int p1 = dag[u].p1, p2 = dag[u].p2;
                    if (t < first_use[p1]) first_use[p1] = t;
                    if (t > last_use[p1]) last_use[p1] = t;
                    if (p2 != p1) {
                        if (t < first_use[p2]) first_use[p2] = t;
                        if (t > last_use[p2]) last_use[p2] = t;
                    }
                }

                std::vector<std::pair<int, int>> windows;
                int w1_lo = -1, w1_hi = -1;
                for (int t = 0; t < M; ++t) {
                    if (peak_at[t] == cur_p.peak) {
                        w1_lo = t;
                        w1_hi = t;
                        while (w1_hi + 1 < M && peak_at[w1_hi + 1] == cur_p.peak) ++w1_hi;
                        break;
                    }
                }
                if (w1_lo < 0) break;
                windows.push_back({w1_lo, w1_hi});
                int w2_hi = -1, w2_lo = -1;
                for (int t = M - 1; t > w1_hi; --t) {
                    if (peak_at[t] == cur_p.peak) {
                        w2_hi = t;
                        w2_lo = t;
                        while (w2_lo > 0 && peak_at[w2_lo - 1] == cur_p.peak) --w2_lo;
                        break;
                    }
                }
                if (w2_lo >= 0) windows.push_back({w2_lo, w2_hi});

                OrderProfile best_move_p = cur_p;
                bool found_imp = false;
                int evals = 0;
                const int max_evals_per_pass = 48;

                auto test_cand = [&]() {
                    ++evals;
                    OrderProfile cp = eval_profile(cand, false);
                    if (is_better_prof(cp, best_move_p)) {
                        best_move_p = cp;
                        best_move_ord = cand;
                        found_imp = true;
                    }
                };

                for (auto [w_lo, w_hi] : windows) {
                    if (best_move_p.peak <= R || evals >= max_evals_per_pass) break;

                    // Move A: Pull Last-Consumer Earlier
                    std::vector<std::pair<int, int>> pull_cands;
                    pull_cands.reserve(32);
                    for (int u = 0; u < N; ++u) {
                        if (init_rem_consumers[u] == 0) continue;
                        int def_t = pos_of[u];
                        int lu = last_use[u];
                        if (def_t < w_lo && lu > w_lo) {
                            pull_cands.push_back({lu - w_lo, ord[lu]});
                        }
                    }
                    std::sort(pull_cands.begin(), pull_cands.end());
                    int prev_c = -1;
                    for (auto [dist, c] : pull_cands) {
                        if (c == prev_c) continue;
                        prev_c = c;
                        if (evals >= max_evals_per_pass || best_move_p.peak <= R) break;
                        int c_pos = pos_of[c];
                        int min_pos = std::max(pos_of[dag[c].p1], pos_of[dag[c].p2]) + 1;
                        if (min_pos <= w_lo) {
                            cand = ord;
                            std::rotate(cand.begin() + w_lo, cand.begin() + c_pos, cand.begin() + c_pos + 1);
                            test_cand();
                            if (min_pos < w_lo && best_move_p.peak > R && evals < max_evals_per_pass) {
                                cand = ord;
                                std::rotate(cand.begin() + min_pos, cand.begin() + c_pos, cand.begin() + c_pos + 1);
                                test_cand();
                            }
                        } else if (dist <= 24) {
                            std::vector<int> sub = {c};
                            in_sub[c] = 1;
                            bool ok_sub = true;
                            for (size_t qh = 0; qh < sub.size() && ok_sub; ++qh) {
                                int x = sub[qh];
                                int xp[2] = {dag[x].p1, dag[x].p2};
                                for (int k = 0; k < 2; ++k) {
                                    int pr = xp[k];
                                    if (pr >= n_sv && pos_of[pr] >= w_lo && !in_sub[pr]) {
                                        if (sub.size() >= 4) {
                                            ok_sub = false;
                                            break;
                                        }
                                        in_sub[pr] = 1;
                                        sub.push_back(pr);
                                    }
                                }
                            }
                            if (ok_sub && sub.size() >= 2 && sub.size() <= 4) {
                                std::sort(sub.begin(), sub.end(), [&](int a, int b) { return pos_of[a] < pos_of[b]; });
                                cand.clear();
                                for (int t = 0; t < w_lo; ++t) cand.push_back(ord[t]);
                                for (int x : sub) cand.push_back(x);
                                for (int t = w_lo; t < M; ++t) if (!in_sub[ord[t]]) cand.push_back(ord[t]);
                                test_cand();
                            }
                            for (int x : sub) in_sub[x] = 0;
                        }
                    }

                    // Move B: Defer Live-Range Opener Later
                    std::vector<std::pair<int, int>> defer_cands;
                    defer_cands.reserve(32);
                    for (int t = 0; t <= w_hi; ++t) {
                        int v = ord[t];
                        if (init_rem_consumers[v] == 0) {
                            if (t >= w_lo && w_hi + 1 < M) defer_cands.push_back({-1000 + (t - w_lo), t});
                        } else if (t < w_lo && first_use[v] > w_lo) {
                            int prio = (first_use[v] > w_hi ? -500 : 0) + (w_lo - t);
                            defer_cands.push_back({prio, t});
                        }
                    }
                    std::sort(defer_cands.begin(), defer_cands.end());
                    for (auto [prio, v_pos] : defer_cands) {
                        (void)prio;
                        if (evals >= max_evals_per_pass || best_move_p.peak <= R) break;
                        int v = ord[v_pos];
                        int max_pos = (init_rem_consumers[v] == 0) ? (M - 1) : (first_use[v] - 1);
                        if (max_pos > v_pos) {
                            int dest1 = std::min(max_pos, std::max(w_hi, v_pos + 1));
                            if (dest1 > v_pos && dest1 <= max_pos) {
                                cand = ord;
                                std::rotate(cand.begin() + v_pos, cand.begin() + v_pos + 1, cand.begin() + dest1 + 1);
                                test_cand();
                            }
                            if (max_pos > dest1 && best_move_p.peak > R && evals < max_evals_per_pass) {
                                cand = ord;
                                std::rotate(cand.begin() + v_pos, cand.begin() + v_pos + 1, cand.begin() + max_pos + 1);
                                test_cand();
                            }
                        }
                    }
                }
                if (!found_imp) break;
                ord = best_move_ord;
                cur_p = eval_profile(ord, true);
            }
            return cur_p.peak;
        };

        int sq_peak = squeeze_order(best_order, p1_passes);
        if (sq_peak < best_peak) best_peak = sq_peak;
        if (best_peak <= R) {
            int pk = simulate_order_no_spill(best_order, cand_prog);
            if (pk <= R && verify_program_exact(p, cand_prog)) {
                out.valid = true;
                out.program = std::move(cand_prog);
                out.topo_order = best_order;
                out.peak_live = pk;
                out.used_spill = false;
                return true;
            }
        }
        if (best_peak > R && p2_passes > 0 && !second_best_order.empty() && second_best_peak <= R + 12) {
            int sq2 = squeeze_order(second_best_order, p2_passes);
            if (sq2 < best_peak) {
                best_peak = sq2;
                best_order = std::move(second_best_order);
                if (best_peak <= R) {
                    int pk = simulate_order_no_spill(best_order, cand_prog);
                    if (pk <= R && verify_program_exact(p, cand_prog)) {
                        out.valid = true;
                        out.program = std::move(cand_prog);
                        out.topo_order = best_order;
                        out.peak_live = pk;
                        out.used_spill = false;
                        return true;
                    }
                }
            }
        }
        return false;
    };

    if (run_stage25_squeeze(120, 60)) return out;
    for (int trial = 16; trial < 64; ++trial) {
        double noise = 0.20 + 0.14 * static_cast<double>(trial % 10);
        if (try_order(build_greedy_order(3, rng, noise))) return out;
    }
    if (run_stage25_squeeze(200, 100)) return out;

    out.peak_live = best_peak;
    if (!allow_spill) return out;

    // Min-recompute Spill/Recompute fallback pinning live starting values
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
            while (use_ptr[node] < static_cast<int>(v.size()) && v[use_ptr[node]] <= cur_step) ++use_ptr[node];
            return (use_ptr[node] < static_cast<int>(v.size())) ? v[use_ptr[node]] : INF_INT;
        };
        auto rem_uses_after = [&](int node, int cur_step) -> int {
            auto& v = use_steps[node];
            while (use_ptr[node] < static_cast<int>(v.size()) && v[use_ptr[node]] <= cur_step) ++use_ptr[node];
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
            int stk[16], seen[16];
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
            int p1 = dag[u].p1, p2 = dag[u].p2;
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
            if (!(pinned_mask & (1ULL << r1)) && next_use_after(p1, cur_step) == INF_INT) dst = r1;
            else if (!(pinned_mask & (1ULL << r2)) && next_use_after(p2, cur_step) == INF_INT) dst = r2;
            else {
                dst = pick_victim_reg(pinned_mask | (1ULL << r1) | (1ULL << r2), cur_step);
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
    bool used_pull = false;
    if (!sp2.empty() && (sp1.empty() || sp2.size() < sp1.size())) {
        sp1 = std::move(sp2);
        used_pull = true;
    }
    if (!sp1.empty()) {
        out.valid = true;
        out.program = std::move(sp1);
        out.topo_order = used_pull ? pull_order : best_order;
        out.peak_live = best_peak;
        out.used_spill = true;
    }
    return out;
}

static ScheduleResult schedule_dag_to_48(const Puzzle& p, const std::vector<DagNode>& raw_dag,
                                         u64 rng_seed = 42, bool already_pruned = false) {
    auto finalize = [&](ScheduleResult sr) -> ScheduleResult {
        if (!sr.valid) return sr;
        auto opt = post_cse_dce_program(p, sr.program);
        if (opt.size() < sr.program.size() && verify_program_exact(p, opt)) {
            sr.program = std::move(opt);
        }
        return sr;
    };

    std::vector<DagNode> dedup_owned;
    const std::vector<DagNode>* dedup_ptr = &raw_dag;
    if (!already_pruned) {
        dedup_owned = prune_and_dedup_dag(p, raw_dag);
        if (dedup_owned.empty()) return {};
        dedup_ptr = &dedup_owned;
    } else if (raw_dag.empty()) {
        return {};
    }

    auto r1 = schedule_pruned_dag_stage2(p, *dedup_ptr, rng_seed, false);
    if (r1.valid) return finalize(std::move(r1));

    std::vector<DagNode> nodedup;
    if (!already_pruned) {
        nodedup = prune_dag_only_dce(p, raw_dag);
        if (!nodedup.empty() && nodedup.size() != dedup_ptr->size()) {
            auto r2 = schedule_pruned_dag_stage2(p, nodedup, rng_seed ^ 0x55AA55AAULL, false);
            if (r2.valid) return finalize(std::move(r2));
        }
    }

    auto s1 = schedule_pruned_dag_stage2(p, *dedup_ptr, rng_seed, true);
    if (!nodedup.empty() && nodedup.size() != dedup_ptr->size()) {
        auto s2 = schedule_pruned_dag_stage2(p, nodedup, rng_seed ^ 0x55AA55AAULL, true);
        if (s2.valid && (!s1.valid || s2.program.size() < s1.program.size())) {
            return finalize(std::move(s2));
        }
    }
    return finalize(std::move(s1));
}

// ============================================================================
// 4. Component 1: Exact BFS Bootstrap Constants (depth <= 4, values <= 4096)
// ============================================================================

struct BootstrapCatalog {
    static constexpr int MAX_VAL = 4096;
    std::array<int, MAX_VAL + 1> depth_of{};     // 0..4, or 99 if unreached
    std::array<int, MAX_VAL + 1> dag_cost_of{};  // exact DAG op count, or 99 if unreached
    std::array<i64, MAX_VAL + 1> p1_of{};
    std::array<i64, MAX_VAL + 1> p2_of{};
    std::array<uint8_t, MAX_VAL + 1> op_of{};
    std::unordered_map<i64, std::vector<ChainStep>> key_recipes;

    BootstrapCatalog() {
        depth_of.fill(99);
        dag_cost_of.fill(99);
        p1_of.fill(0);
        p2_of.fill(0);
        op_of.fill(OP_INPUT);
    }

    bool has(i64 v) const {
        return v >= 1 && v <= MAX_VAL && depth_of[static_cast<size_t>(v)] <= 4;
    }

    int cost_est(i64 v) const {
        if (v < 1 || v > MAX_VAL) return 99;
        auto it = key_recipes.find(v);
        if (it != key_recipes.end()) return static_cast<int>(it->second.size());
        return depth_of[static_cast<size_t>(v)];
    }

    bool extract_recipe(i64 target, std::vector<ChainStep>& out) const {
        out.clear();
        if (target < 1 || target > MAX_VAL) return false;
        if (depth_of[static_cast<size_t>(target)] == 0) return true;
        if (depth_of[static_cast<size_t>(target)] > 4) return false;

        std::unordered_set<i64> visited;
        std::function<bool(i64, int)> dfs = [&](i64 v, int guard) -> bool {
            if (guard > 16) return false;
            if (v < 1 || v > MAX_VAL) return true;  // starting_value > MAX_VAL
            int d = depth_of[static_cast<size_t>(v)];
            if (d == 0) return true;
            if (d > 4) return false;
            if (visited.count(v)) return true;
            i64 a = p1_of[static_cast<size_t>(v)];
            i64 b = p2_of[static_cast<size_t>(v)];
            if (!dfs(a, guard + 1)) return false;
            if (b != a && !dfs(b, guard + 1)) return false;
            visited.insert(v);
            out.push_back(ChainStep{v, a, b, op_of[static_cast<size_t>(v)]});
            return true;
        };
        return dfs(target, 0);
    }
};

static BootstrapCatalog bootstrap_small_constants(const Puzzle& p) {
    BootstrapCatalog cat;
    const i64 vl = p.value_limit;
    const i64 cap = std::min<i64>(vl, BootstrapCatalog::MAX_VAL);

    std::vector<i64> sv_uniq;
    std::unordered_set<i64> sv_set;
    for (i64 s : p.starting_values) {
        if (sv_set.insert(s).second) sv_uniq.push_back(s);
        if (s >= 1 && s <= cap) {
            cat.depth_of[static_cast<size_t>(s)] = 0;
            cat.dag_cost_of[static_cast<size_t>(s)] = 0;
            cat.op_of[static_cast<size_t>(s)] = OP_INPUT;
        }
    }

    std::vector<i64> all_vals;
    std::vector<i64> layer_prev;
    all_vals.reserve(4096);
    for (i64 s : sv_uniq) {
        all_vals.push_back(s);
        layer_prev.push_back(s);
    }

    auto compute_pair_dag_cost = [&](i64 a, i64 b) -> int {
        // Count unique computed ancestors of {a, b} + 1 for the new node (depth <= 3 => <= 15 nodes!)
        i64 seen[24];
        int nseen = 0;
        i64 stk[24];
        int top = 0;
        stk[top++] = a;
        if (b != a) stk[top++] = b;
        while (top > 0) {
            i64 cur = stk[--top];
            if (cur < 1 || cur > cap) continue;
            if (cat.depth_of[static_cast<size_t>(cur)] == 0) continue;
            bool dup = false;
            for (int k = 0; k < nseen; ++k) if (seen[k] == cur) { dup = true; break; }
            if (dup) continue;
            if (nseen < 24) seen[nseen++] = cur;
            i64 pa = cat.p1_of[static_cast<size_t>(cur)];
            i64 pb = cat.p2_of[static_cast<size_t>(cur)];
            if (top < 23) stk[top++] = pa;
            if (pb != pa && top < 23) stk[top++] = pb;
        }
        return nseen + 1;
    };

    auto try_record = [&](i64 a, i64 b, uint8_t op, int new_d, std::vector<i64>& next_layer) {
        i64 res = 0;
        if (!eval_op_safe(op, a, b, cap, res)) return;
        if (res < 1 || res > cap) return;
        int old_d = cat.depth_of[static_cast<size_t>(res)];
        if (old_d == 0) return;
        if (old_d < new_d && cat.dag_cost_of[static_cast<size_t>(res)] <= old_d) return;
        int new_c = compute_pair_dag_cost(a, b);
        if (old_d > new_d) {
            cat.depth_of[static_cast<size_t>(res)] = new_d;
            cat.dag_cost_of[static_cast<size_t>(res)] = new_c;
            cat.p1_of[static_cast<size_t>(res)] = a;
            cat.p2_of[static_cast<size_t>(res)] = b;
            cat.op_of[static_cast<size_t>(res)] = op;
            next_layer.push_back(res);
        } else if (old_d == new_d && new_c < cat.dag_cost_of[static_cast<size_t>(res)]) {
            cat.dag_cost_of[static_cast<size_t>(res)] = new_c;
            cat.p1_of[static_cast<size_t>(res)] = a;
            cat.p2_of[static_cast<size_t>(res)] = b;
            cat.op_of[static_cast<size_t>(res)] = op;
        }
    };

    // Exact depth-limited BFS up to depth 4 (capped cleanly for < 0.6 ms/puzzle)
    for (int d = 1; d <= 4; ++d) {
        std::vector<i64> next_layer;
        next_layer.reserve(1024);

        // On depth 4, prioritize smaller operands (<= 256) + all_vals <= 1024 so runtime stays < 0.4 ms
        const size_t prev_lim = (d <= 3) ? layer_prev.size() : std::min<size_t>(layer_prev.size(), 320);
        const size_t all_lim = (d <= 3) ? all_vals.size() : std::min<size_t>(all_vals.size(), 640);

        // Sort layer_prev ascending on d >= 3 so small high-utility values expand first
        if (d >= 3) {
            std::sort(layer_prev.begin(), layer_prev.end());
            std::sort(all_vals.begin(), all_vals.end());
        }

        for (size_t i = 0; i < prev_lim; ++i) {
            i64 a = layer_prev[i];
            // Self-ops
            try_record(a, a, OP_ADD, d, next_layer);
            try_record(a, a, OP_MUL, d, next_layer);
            try_record(a, a, OP_DIV, d, next_layer);

            for (size_t j = 0; j < all_lim; ++j) {
                i64 b = all_vals[j];
                try_record(a, b, OP_ADD, d, next_layer);
                if (a > 1 && b > 1 && static_cast<i128>(a) * b <= cap) {
                    try_record(a, b, OP_MUL, d, next_layer);
                }
                if (a > b) {
                    try_record(a, b, OP_SUB, d, next_layer);
                    if (b > 1 && (a % b) == 0) try_record(a, b, OP_DIV, d, next_layer);
                } else if (b > a) {
                    try_record(b, a, OP_SUB, d, next_layer);
                    if (a > 1 && (b % a) == 0) try_record(b, a, OP_DIV, d, next_layer);
                }
            }
        }

        // On depth 4, also do exact O(|all_vals|) lookup for KEY_CONSTS not yet reached!
        static constexpr i64 KEY_CONSTS[] = {
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 20, 24, 32, 64, 100
        };
        if (d == 4) {
            for (i64 kc : KEY_CONSTS) {
                if (kc > cap || cat.depth_of[static_cast<size_t>(kc)] <= 4) continue;
                bool found = false;
                for (i64 a : all_vals) {
                    if (found) break;
                    // a + b = kc
                    if (a < kc && cat.depth_of[static_cast<size_t>(kc - a)] <= 3) {
                        try_record(a, kc - a, OP_ADD, 4, next_layer);
                        found = true;
                        break;
                    }
                    // a - b = kc => b = a - kc
                    if (a > kc && a - kc <= cap && cat.depth_of[static_cast<size_t>(a - kc)] <= 3) {
                        try_record(a, a - kc, OP_SUB, 4, next_layer);
                        found = true;
                        break;
                    }
                    // a * b = kc
                    if (a > 1 && (kc % a) == 0 && cat.depth_of[static_cast<size_t>(kc / a)] <= 3) {
                        try_record(a, kc / a, OP_MUL, 4, next_layer);
                        found = true;
                        break;
                    }
                    // a / b = kc => a = kc * b
                    if (a > 1 && static_cast<i128>(kc) * a <= cap &&
                        cat.depth_of[static_cast<size_t>(kc * a)] <= 3) {
                        try_record(kc * a, a, OP_DIV, 4, next_layer);
                        found = true;
                        break;
                    }
                }
            }
        }

        if (next_layer.empty()) break;
        for (i64 v : next_layer) all_vals.push_back(v);
        layer_prev = std::move(next_layer);
    }

    static constexpr i64 KEY_CONSTS[] = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 20, 24, 32, 64, 100
    };
    for (i64 kc : KEY_CONSTS) {
        if (kc <= cap && cat.depth_of[static_cast<size_t>(kc)] <= 4) {
            std::vector<ChainStep> rec;
            if (cat.extract_recipe(kc, rec)) {
                cat.key_recipes[kc] = std::move(rec);
            }
        }
    }
    return cat;
}

// ============================================================================
// 5. Component 2: Full Target-Anchor & Hidden-Atom Graph (build_anchor_forest)
// ============================================================================

enum AnchorEdgeType : uint8_t {
    AE_ADD = 0,     // T_i = T_j +- d
    AE_MUL = 1,     // T_i = k * T_j +- e
    AE_DIV = 2,     // T_i = T_j / k
    AE_CF_A = 3,    // T_i = (p * T_j +- e) / q
    AE_CF_B = 4,    // T_i = (T_j / q) * p +- e
};

struct AnchorEdge {
    int from = -1;  // j (source target index)
    int to = -1;    // i (child target index)
    AnchorEdgeType type = AE_ADD;
    i64 p = 1;      // k or p
    i64 q = 1;      // 1 or q
    i64 e = 0;      // |offset|
    int8_t sign = 0; // +1 or -1
    double est_cost = 1e9;
};

struct HiddenHub {
    i64 hub_val = 0;
    i64 affine_R = 0;    // > 0 if affine m_i * H + R cluster!
    double gain = 0.0;
    int support = 0;
    u64 mask = 0;
    bool is_affine = false;
    bool is_bilinear = false;
    std::vector<int> members;  // target indices in increasing multiplier order
};

struct AnchorCluster {
    i64 hub_val = 0;      // 0 if target-rooted cluster
    i64 affine_R = 0;     // > 0 if affine cluster
    int root_tidx = -1;   // target index of cluster root (if hub_val == 0)
    std::vector<int> members;  // topological order of target indices in cluster
    double priority = 0.0;
};

struct AnchorForest {
    std::vector<i64> targets;  // sorted unique uncovered targets
    std::vector<AnchorEdge> best_in_edge;  // size NT, best direct anchor into i
    std::vector<std::vector<AnchorEdge>> adj_out;  // directed anchor edges j -> i
    std::vector<HiddenHub> hubs;
    std::vector<AnchorCluster> clusters;
};

static inline double est_small_const_cost(i64 c, const BootstrapCatalog& boot) {
    if (c <= 0) return 0.0;
    if (c <= BootstrapCatalog::MAX_VAL && boot.has(c)) {
        return static_cast<double>(boot.cost_est(c));
    }
    if (c <= 64) return 2.5;
    if (c <= 4096) return 3.8;
    return 1.5 + static_cast<double>(bitlen64(c)) / 4.2;
}

static inline double est_standalone_target_cost(i64 T, const BootstrapCatalog& boot) {
    if (T <= BootstrapCatalog::MAX_VAL && boot.has(T)) {
        return static_cast<double>(boot.cost_est(T));
    }
    return std::max(3.0, static_cast<double>(bitlen64(T)) / 4.6 + 1.5);
}

static AnchorForest build_anchor_forest(const Puzzle& p, const std::vector<i64>& targets,
                                        const BootstrapCatalog& boot, FactorCache& fcache,
                                        bool enable_anchors) {
    AnchorForest af;
    af.targets = targets;
    const int NT = static_cast<int>(targets.size());
    af.best_in_edge.resize(NT);
    af.adj_out.resize(NT);
    if (!enable_anchors || NT < 2) {
        for (int i = 0; i < NT; ++i) {
            AnchorCluster cl;
            cl.root_tidx = i;
            cl.members = {i};
            cl.priority = est_standalone_target_cost(targets[i], boot);
            af.clusters.push_back(std::move(cl));
        }
        return af;
    }

    const i64 vl = p.value_limit;
    std::unordered_set<i64> sv_set(p.starting_values.begin(), p.starting_values.end());

    std::vector<double> stand_cost(NT);
    for (int i = 0; i < NT; ++i) stand_cost[i] = est_standalone_target_cost(targets[i], boot);

    auto consider_edge = [&](const AnchorEdge& e) {
        if (e.from == e.to || e.from < 0 || e.to < 0) return;
        // Require genuine saving over standalone cost to avoid noise on independent puzzles
        if (e.est_cost >= stand_cost[e.to] - 1.5) return;
        if (e.est_cost < af.best_in_edge[e.to].est_cost) {
            af.best_in_edge[e.to] = e;
        }
        af.adj_out[e.from].push_back(e);
    };

    // ------------------------------------------------------------------------
    // 1. Direct Target-to-Target Anchors (add, near-mul, exact-div, CF rational)
    // ------------------------------------------------------------------------
    for (int j = 0; j < NT; ++j) {
        i64 Tj = targets[j];
        for (int i = 0; i < NT; ++i) {
            if (i == j) continue;
            i64 Ti = targets[i];

            // (a) Tight & medium additive offset |Ti - Tj| <= 2^20
            i64 diff = (Ti > Tj) ? (Ti - Tj) : (Tj - Ti);
            if (diff <= (1LL << 20)) {
                double c = 1.0 + est_small_const_cost(diff, boot);
                if (diff <= 4096 || c < stand_cost[i] - 2.0) {
                    consider_edge(AnchorEdge{j, i, AE_ADD, 1, 1, diff, (Ti > Tj) ? int8_t(1) : int8_t(-1), c});
                }
            }

            // (b) Exact multiples & near-multiples Ti = k * Tj +- e (1 <= k <= 128, |e| <= 8192)
            if (Ti > Tj) {
                i64 k_near = (Ti + Tj / 2) / Tj;
                for (i64 k = std::max<i64>(2, k_near - 1); k <= std::min<i64>(128, k_near + 1); ++k) {
                    i128 prod = static_cast<i128>(k) * Tj;
                    if (prod > vl) continue;
                    i128 err = static_cast<i128>(Ti) - prod;
                    i64 abse = static_cast<i64>(err < 0 ? -err : err);
                    if (abse <= 8192) {
                        double ck = (k == 2) ? 0.0 : est_small_const_cost(k, boot);
                        double ce = (abse == 0) ? 0.0 : (1.0 + est_small_const_cost(abse, boot));
                        double c = ck + 1.0 + ce;
                        consider_edge(AnchorEdge{j, i, AE_MUL, k, 1, abse, (err >= 0) ? int8_t(1) : int8_t(-1), c});
                    }
                }
            }

            // (c) Exact division Ti = Tj / k (2 <= k <= 128)
            if (Tj > Ti && (Tj % Ti) == 0) {
                i64 k = Tj / Ti;
                if (k >= 2 && k <= 128) {
                    double c = est_small_const_cost(k, boot) + 1.0;
                    consider_edge(AnchorEdge{j, i, AE_DIV, 1, k, 0, 1, c});
                }
            }

            // (d) Continued-fraction rational links q * Ti = p * Tj +- e (1 <= p, q <= 64, |e| <= 2048)
            {
                i64 a = Ti, b = Tj;
                i64 p_prev = 0, p_cur = 1;
                i64 q_prev = 1, q_cur = 0;
                for (int step = 0; step < 12 && b > 0; ++step) {
                    i64 quot = a / b;
                    i64 r = a % b;
                    i64 p_next = quot * p_cur + p_prev;
                    i64 q_next = quot * q_cur + q_prev;
                    if (p_next > 64 || q_next > 64) {
                        // Also check last valid semi-convergent
                        i64 max_t = 64;
                        if (p_cur > 0) max_t = std::min(max_t, (64 - p_prev) / p_cur);
                        if (q_cur > 0) max_t = std::min(max_t, (64 - q_prev) / q_cur);
                        if (max_t >= 1) {
                            i64 ps = max_t * p_cur + p_prev;
                            i64 qs = max_t * q_cur + q_prev;
                            if (ps >= 2 && qs >= 2 && ps <= 64 && qs <= 64 && ps != qs) {
                                i128 lhs = static_cast<i128>(qs) * Ti;
                                i128 rhs = static_cast<i128>(ps) * Tj;
                                i128 diff128 = lhs - rhs;
                                i128 abse = diff128 < 0 ? -diff128 : diff128;
                                if (abse <= 2048 && rhs <= vl && lhs <= vl) {
                                    double ce = (abse == 0) ? 0.0 : (1.0 + est_small_const_cost(static_cast<i64>(abse), boot));
                                    double c = est_small_const_cost(ps, boot) + est_small_const_cost(qs, boot) + 2.0 + ce;
                                    consider_edge(AnchorEdge{j, i, AE_CF_A, ps, qs, static_cast<i64>(abse),
                                                             (diff128 >= 0) ? int8_t(1) : int8_t(-1), c});
                                }
                            }
                        }
                        break;
                    }
                    if (p_next >= 2 && q_next >= 2 && p_next != q_next) {
                        // Order A: (p * Tj +- e) / q = Ti
                        i128 lhs = static_cast<i128>(q_next) * Ti;
                        i128 rhs = static_cast<i128>(p_next) * Tj;
                        i128 diff128 = lhs - rhs;
                        i128 abse = diff128 < 0 ? -diff128 : diff128;
                        if (abse <= 2048 && rhs <= vl && lhs <= vl) {
                            double ce = (abse == 0) ? 0.0 : (1.0 + est_small_const_cost(static_cast<i64>(abse), boot));
                            double c = est_small_const_cost(p_next, boot) + est_small_const_cost(q_next, boot) + 2.0 + ce;
                            consider_edge(AnchorEdge{j, i, AE_CF_A, p_next, q_next, static_cast<i64>(abse),
                                                     (diff128 >= 0) ? int8_t(1) : int8_t(-1), c});
                        }
                        // Order B: (Tj / q) * p +- e = Ti
                        if ((Tj % q_next) == 0) {
                            i128 prod = static_cast<i128>(Tj / q_next) * p_next;
                            if (prod <= vl) {
                                i128 d2 = static_cast<i128>(Ti) - prod;
                                i128 abse2 = d2 < 0 ? -d2 : d2;
                                if (abse2 <= 2048) {
                                    double ce = (abse2 == 0) ? 0.0 : (1.0 + est_small_const_cost(static_cast<i64>(abse2), boot));
                                    double c = est_small_const_cost(p_next, boot) + est_small_const_cost(q_next, boot) + 2.0 + ce;
                                    consider_edge(AnchorEdge{j, i, AE_CF_B, p_next, q_next, static_cast<i64>(abse2),
                                                             (d2 >= 0) ? int8_t(1) : int8_t(-1), c});
                                }
                            }
                        }
                    }
                    p_prev = p_cur; p_cur = p_next;
                    q_prev = q_cur; q_cur = q_next;
                    a = b; b = r;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 2. Hidden Shared Bases, Difference-GCD Affine Hubs & Bilinear Atoms
    // ------------------------------------------------------------------------
    std::unordered_map<i64, HiddenHub> hub_map;
    hub_map.reserve(512);

    auto register_hub = [&](i64 H, i64 R_aff, double gain, u64 mask, bool is_aff, bool is_bilin) {
        if (H < 8 || H > vl || sv_set.count(H)) return;
        int sup = __builtin_popcountll(mask);
        if (sup < 2) return;
        auto it = hub_map.find(H);
        if (it == hub_map.end() || gain > it->second.gain) {
            HiddenHub hh;
            hh.hub_val = H;
            hh.affine_R = R_aff;
            hh.gain = gain;
            hh.support = sup;
            hh.mask = mask;
            hh.is_affine = is_aff;
            hh.is_bilinear = is_bilin;
            hub_map[H] = hh;
        } else {
            it->second.mask |= mask;
            it->second.support = __builtin_popcountll(it->second.mask);
        }
    };

    auto score_near_multiple_hub = [&](i64 H_init) {
        if (H_init < 64 || H_init > vl) return;
        std::vector<std::pair<int, i64>> hits;
        hits.reserve(NT);
        for (int k = 0; k < NT; ++k) {
            i64 T = targets[k];
            if (T + 2048 < H_init) continue;
            i64 m = (T + H_init / 2) / H_init;
            if (m < 1 || m > 4096) continue;
            i128 diff = static_cast<i128>(T) - static_cast<i128>(m) * H_init;
            if (diff < 0) diff = -diff;
            if (diff <= 2048) hits.push_back({k, m});
        }
        if (hits.size() < 2) return;
        // Least-squares refinement of H
        i128 num = 0, den = 0;
        for (auto [k, m] : hits) {
            num += static_cast<i128>(m) * targets[k];
            den += static_cast<i128>(m) * m;
        }
        i64 H_ref = (den > 0) ? static_cast<i64>((num + den / 2) / den) : H_init;
        for (i64 H : {H_init, H_ref}) {
            if (H < 64 || H > vl) continue;
            u64 msk = 0;
            int cnt = 0;
            double exact_bonus = 0.0;
            for (int k = 0; k < NT; ++k) {
                i64 T = targets[k];
                if (T + 2048 < H) continue;
                i64 m = (T + H / 2) / H;
                if (m < 1 || m > 4096) continue;
                i128 diff = static_cast<i128>(T) - static_cast<i128>(m) * H;
                if (diff < 0) diff = -diff;
                if (diff <= 2048) {
                    if (k < 64) msk |= (1ULL << k);
                    ++cnt;
                    if (diff == 0) exact_bonus += 2.0;
                    else if (diff <= 64) exact_bonus += 1.0;
                }
            }
            if (cnt >= 2) {
                double g = static_cast<double>(cnt - 1) * static_cast<double>(bitlen64(H)) * 0.22 + exact_bonus;
                register_hub(H, 0, g, msk, false, false);
            }
        }
    };

    // (2a) Pairwise GCD >= 64
    std::unordered_set<i64> tested_H;
    tested_H.reserve(1024);
    for (int i = 0; i < NT; ++i) {
        for (int j = i + 1; j < NT; ++j) {
            i64 g = fast_gcd(targets[i], targets[j]);
            if (g >= 64 && tested_H.insert(g).second) {
                score_near_multiple_hub(g);
            }
        }
    }

    // (2b) Difference-GCD H = gcd(|Ti - Tj|, |Tk - Tl|) >= 100 catching affine m_i * H + R!
    std::unordered_set<i64> diff_gcds;
    diff_gcds.reserve(1024);
    for (int i = 0; i < NT; ++i) {
        for (int j = i + 1; j < NT; ++j) {
            i64 d1 = targets[j] - targets[i];
            if (d1 < 100) continue;
            for (int k = j + 1; k < NT; ++k) {
                i64 d2 = targets[k] - targets[i];
                i64 g = fast_gcd(d1, d2);
                if (g >= 100 && g <= vl && diff_gcds.size() < 512) {
                    diff_gcds.insert(g);
                }
            }
        }
    }
    for (i64 H : diff_gcds) {
        if (tested_H.insert(H).second) score_near_multiple_hub(H);
        // Group targets by residue T_k % H (exact or within +-64) to catch affine m_k * H + R with large R!
        std::unordered_map<i64, u64> res_groups;
        for (int k = 0; k < NT && k < 64; ++k) {
            i64 r = targets[k] % H;
            res_groups[r] |= (1ULL << k);
        }
        for (const auto& [R, msk] : res_groups) {
            int sup = __builtin_popcountll(msk);
            if (sup >= 3 && (H >= 1000 || sup >= 4)) {
                double g = static_cast<double>(sup - 1) * static_cast<double>(bitlen64(H)) * 0.25 +
                           (R > 0 ? 3.0 : 4.0);
                register_hub(H, R, g, msk, R > 0, false);
            }
        }
    }

    // (2c) Shifted-target segmented smooth sieve (|e| <= 256) + bounded Pollard's Rho bilinear atoms
    std::unordered_map<i64, u64> factor_support;
    factor_support.reserve(2048);

    auto record_factors = [&](u64 val, u64 tmask) {
        if (val < 6) return;
        const auto& pf = fcache.factor(val, 220);
        if (pf.empty()) return;
        std::vector<i64> atoms;
        atoms.reserve(16);
        for (size_t i = 0; i < pf.size();) {
            size_t j = i + 1;
            while (j < pf.size() && pf[j] == pf[i]) ++j;
            u64 p_val = pf[i];
            int mult = static_cast<int>(j - i);
            i128 cur = 1;
            for (int e = 1; e <= std::min(mult, 4); ++e) {
                cur *= p_val;
                if (cur > vl) break;
                if (cur >= 5) atoms.push_back(static_cast<i64>(cur));
            }
            i = j;
        }
        std::sort(atoms.begin(), atoms.end());
        atoms.erase(std::unique(atoms.begin(), atoms.end()), atoms.end());
        for (i64 a : atoms) factor_support[a] |= tmask;
        const int lim = std::min<int>(static_cast<int>(atoms.size()), 8);
        for (int a = 0; a < lim; ++a) {
            for (int b = a + 1; b < lim; ++b) {
                i128 prod = static_cast<i128>(atoms[a]) * atoms[b];
                if (prod >= 35 && prod <= static_cast<i128>(vl)) {
                    factor_support[static_cast<i64>(prod)] |= tmask;
                }
            }
        }
    };

    const auto& sp4096 = small_primes_4096();
    static constexpr int SIEVE_RAD = 256;
    std::vector<u64> sieve_rem(2 * SIEVE_RAD + 1);

    for (int k = 0; k < NT && k < 64; ++k) {
        u64 tmask = (1ULL << k);
        i64 T = targets[k];
        record_factors(static_cast<u64>(T), tmask);

        i64 lo = std::max<i64>(2, T - SIEVE_RAD);
        i64 hi = std::min<i64>(vl, T + SIEVE_RAD);
        int len = static_cast<int>(hi - lo + 1);
        for (int i = 0; i < len; ++i) sieve_rem[i] = static_cast<u64>(lo + i);
        for (int pr : sp4096) {
            i64 first = ((lo + pr - 1) / pr) * pr;
            for (i64 x = first; x <= hi; x += pr) {
                u64& v = sieve_rem[static_cast<size_t>(x - lo)];
                while (v % static_cast<u64>(pr) == 0) v /= static_cast<u64>(pr);
            }
        }
        std::vector<std::pair<u64, i64>> smooth_shifts;
        smooth_shifts.reserve(16);
        for (int i = 0; i < len; ++i) {
            i64 x = lo + i;
            if (x == T) continue;
            i64 abse = std::abs(x - T);
            u64 cof = sieve_rem[i];
            if (cof == 1 || (abse <= 64 && cof <= 65536ULL) || (abse <= 256 && cof <= 4096ULL)) {
                u64 rank = cof * 16ULL + static_cast<u64>(abse / 16);
                smooth_shifts.push_back({rank, x});
            }
        }
        std::sort(smooth_shifts.begin(), smooth_shifts.end());
        int take = std::min<int>(static_cast<int>(smooth_shifts.size()), 3);
        for (int s = 0; s < take; ++s) {
            record_factors(static_cast<u64>(smooth_shifts[s].second), tmask);
        }
    }

    for (const auto& [atom, msk] : factor_support) {
        int sup = __builtin_popcountll(msk);
        if (sup >= 3 && atom >= 16) {
            double g = static_cast<double>(sup - 1) * static_cast<double>(bitlen64(atom)) * 0.24;
            register_hub(atom, 0, g, msk, false, true);
        }
    }

    // Collect top 16 hubs
    af.hubs.reserve(hub_map.size());
    for (auto& [val, hh] : hub_map) {
        for (int k = 0; k < NT && k < 64; ++k) {
            if (hh.mask & (1ULL << k)) hh.members.push_back(k);
        }
        af.hubs.push_back(std::move(hh));
    }
    std::sort(af.hubs.begin(), af.hubs.end(), [](const HiddenHub& a, const HiddenHub& b) {
        if (a.gain != b.gain) return a.gain > b.gain;
        return a.hub_val < b.hub_val;
    });
    if (af.hubs.size() > 16) af.hubs.resize(16);

    // ------------------------------------------------------------------------
    // 3. Partition Targets into Anchor Clusters (topological parent-before-child)
    // ------------------------------------------------------------------------
    std::vector<uint8_t> assigned(NT, 0);

    // First form clusters around high-gain hidden hubs (support >= 3 and gain >= 6.0)
    for (const auto& hh : af.hubs) {
        if (hh.gain < 6.0) break;
        std::vector<int> free_m;
        for (int k : hh.members) {
            if (!assigned[k]) free_m.push_back(k);
        }
        if (static_cast<int>(free_m.size()) >= 3) {
            std::sort(free_m.begin(), free_m.end(), [&](int a, int b) {
                return targets[a] < targets[b];
            });
            AnchorCluster cl;
            cl.hub_val = hh.hub_val;
            cl.affine_R = hh.affine_R;
            cl.root_tidx = -1;
            cl.members = free_m;
            cl.priority = -hh.gain;  // high gain clusters first!
            for (int k : free_m) assigned[k] = 1;
            af.clusters.push_back(std::move(cl));
        }
    }

    // Next form target-rooted anchor trees from remaining strong directed edges
    // Pick best root iteratively: unassigned target with lowest standalone cost that has outgoing anchor edges
    while (true) {
        int best_root = -1;
        double best_score = 1e30;
        for (int i = 0; i < NT; ++i) {
            if (assigned[i]) continue;
            // Prefer roots that don't have a much cheaper unassigned parent
            bool has_unassigned_parent = (af.best_in_edge[i].from >= 0 && !assigned[af.best_in_edge[i].from]);
            double sc = stand_cost[i] + (has_unassigned_parent ? 100.0 : 0.0);
            if (sc < best_score) {
                best_score = sc;
                best_root = i;
            }
        }
        if (best_root < 0) break;

        // BFS/Prim grow anchor tree from best_root over unassigned targets
        AnchorCluster cl;
        cl.hub_val = 0;
        cl.root_tidx = best_root;
        cl.priority = stand_cost[best_root];
        std::vector<int> q = {best_root};
        assigned[best_root] = 1;
        for (size_t head = 0; head < q.size(); ++head) {
            int u = q[head];
            cl.members.push_back(u);
            // Sort outgoing edges by est_cost ascending
            auto outs = af.adj_out[u];
            std::sort(outs.begin(), outs.end(), [](const AnchorEdge& a, const AnchorEdge& b) {
                return a.est_cost < b.est_cost;
            });
            for (const auto& e : outs) {
                if (!assigned[e.to] && e.est_cost <= af.best_in_edge[e.to].est_cost + 1.0) {
                    assigned[e.to] = 1;
                    q.push_back(e.to);
                }
            }
        }
        af.clusters.push_back(std::move(cl));
    }

    return af;
}

// ============================================================================
// 6. Component 3: Incremental FreshWorkspace (R1 + V_mod[d]) & Rich-Kernel Engine
// ============================================================================

static inline uint32_t pack_r1(uint16_t u, uint16_t v, uint8_t op, uint8_t qual = 0) {
    return (static_cast<uint32_t>(u) & 511U) |
           ((static_cast<uint32_t>(v) & 511U) << 9) |
           ((static_cast<uint32_t>(op) & 3U) << 18) |
           ((static_cast<uint32_t>(qual) & 15U) << 20);
}

static inline void unpack_r1(uint32_t packed, uint16_t& u, uint16_t& v, uint8_t& op) {
    u = static_cast<uint16_t>(packed & 511U);
    v = static_cast<uint16_t>((packed >> 9) & 511U);
    op = static_cast<uint8_t>((packed >> 18) & 3U);
}

struct VModIndex {
    static constexpr size_t MAX_VMOD_NODES = 320;
    static constexpr i64 MAX_VMOD_DIV = 1000000000LL;
    static constexpr size_t FILTER_WORDS = 32;  // 2048 bits

    bool valid = false;
    u64 built_sig = 0;
    size_t v_count = 0;

    std::vector<uint16_t> div_aidx;
    std::vector<i64> div_vals;
    std::vector<int> div_fanout;
    std::vector<uint32_t> div_off;
    std::vector<uint64_t> entries;
    std::vector<uint64_t> filters;

    VModIndex() {
        div_aidx.reserve(MAX_VMOD_NODES);
        div_vals.reserve(MAX_VMOD_NODES);
        div_fanout.reserve(MAX_VMOD_NODES);
        div_off.reserve(MAX_VMOD_NODES + 1);
        entries.reserve(MAX_VMOD_NODES * MAX_VMOD_NODES);
        filters.reserve(MAX_VMOD_NODES * FILTER_WORDS);
    }

    inline void invalidate() { valid = false; built_sig = 0; }

    inline bool may_have_rem(size_t di, uint32_t rem) const {
        const uint64_t* bf = filters.data() + di * FILTER_WORDS;
        if (div_vals[di] <= 2048) {
            return ((bf[rem >> 6] >> (rem & 63U)) & 1ULL) != 0ULL;
        }
        uint32_t h1 = (rem * 2654435761U) >> 21;
        uint32_t h2 = ((rem ^ (rem >> 11)) * 2246822519U) >> 21;
        return (((bf[h1 >> 6] >> (h1 & 63U)) & 1ULL) &
                ((bf[h2 >> 6] >> (h2 & 63U)) & 1ULL)) != 0ULL;
    }

    template <typename Fn>
    inline void for_each_rem(size_t di, uint32_t rem, Fn&& fn) const {
        if (!may_have_rem(di, rem)) return;
        const uint64_t* base = entries.data() + div_off[di];
        const uint64_t* end = base + v_count;
        const uint64_t key = static_cast<uint64_t>(rem) << 16;
        const uint64_t* lo = base;
        size_t len = v_count;
        while (len > 0) {
            size_t half = len >> 1;
            const uint64_t* mid = lo + half;
            if (*mid < key) {
                lo = mid + 1;
                len -= half + 1;
            } else {
                len = half;
            }
        }
        while (lo < end && (*lo >> 16) == static_cast<uint64_t>(rem)) {
            fn(static_cast<uint16_t>(*lo & 0xFFFFU));
            ++lo;
        }
    }

    void build(const std::vector<i64>& avail_vals, const std::vector<int>& avail_fanout, u64 sig) {
        if (valid && built_sig == sig) return;
        div_aidx.clear();
        div_vals.clear();
        div_fanout.clear();
        div_off.clear();
        entries.clear();
        filters.clear();

        v_count = std::min<size_t>(avail_vals.size(), MAX_VMOD_NODES);
        for (size_t i = 0; i < v_count; ++i) {
            i64 d = avail_vals[i];
            if (d >= 2 && d <= MAX_VMOD_DIV) {
                div_aidx.push_back(static_cast<uint16_t>(i));
                div_vals.push_back(d);
                div_fanout.push_back(avail_fanout[i]);
            }
        }
        const size_t nd = div_vals.size();
        div_off.resize(nd + 1, 0U);
        entries.resize(nd * v_count);
        filters.assign(nd * FILTER_WORDS, 0ULL);

        for (size_t di = 0; di < nd; ++di) {
            const uint32_t off = static_cast<uint32_t>(di * v_count);
            div_off[di] = off;
            const i64 d = div_vals[di];
            uint64_t* slice = entries.data() + off;
            uint64_t* bf = filters.data() + di * FILTER_WORDS;
            const bool exact_bs = (d <= 2048);

            for (size_t vi = 0; vi < v_count; ++vi) {
                uint32_t rem = static_cast<uint32_t>(avail_vals[vi] % d);
                slice[vi] = (static_cast<uint64_t>(rem) << 16) | static_cast<uint64_t>(vi);
                if (exact_bs) {
                    bf[rem >> 6] |= (1ULL << (rem & 63U));
                } else {
                    uint32_t h1 = (rem * 2654435761U) >> 21;
                    uint32_t h2 = ((rem ^ (rem >> 11)) * 2246822519U) >> 21;
                    bf[h1 >> 6] |= (1ULL << (h1 & 63U));
                    bf[h2 >> 6] |= (1ULL << (h2 & 63U));
                }
            }
            std::sort(slice, slice + v_count);
        }
        div_off[nd] = static_cast<uint32_t>(nd * v_count);
        built_sig = sig;
        valid = true;
    }
};

struct FreshWorkspace {
    static constexpr size_t HT_SIZE = 262144;       // 4.0 MB / thread
    static constexpr size_t HT_MASK = HT_SIZE - 1;
    static constexpr size_t R1_CAP = 130000;
    static constexpr size_t MAX_V_AVAIL = 320;
    static constexpr size_t BLOOM_VR1_WORDS = 16384; // 128 KB
    static constexpr size_t BLOOM_V_WORDS = 2048;    // 16 KB

    struct Slot {
        uint64_t val = 0;
        uint32_t packed = 0;
        uint32_t epoch = 0;
    };

    std::vector<Slot> slots;
    std::vector<uint64_t> bloom_vr1;
    std::vector<uint64_t> bloom_v;
    uint32_t cur_epoch = 1;
    u64 state_sig = 0;

    std::vector<i64> avail_vals;
    std::vector<int> avail_fanout;
    std::vector<uint8_t> avail_flags;  // bit 0: is_sv, bit 1: is_active_cluster
    std::vector<int> avail_birth;      // DAG node index (recency!)
    std::vector<i64> v_sorted;
    std::unordered_map<i64, uint16_t> val_to_avail;

    std::vector<i64> r1_raw;
    mutable std::vector<i64> r1_sorted;
    mutable std::vector<i64> r1_scan;
    mutable bool sorted_dirty = true;
    mutable size_t last_sorted_cap = 0;
    mutable VModIndex vmod;
    i64 vl = 0;

    FreshWorkspace()
        : slots(HT_SIZE),
          bloom_vr1(BLOOM_VR1_WORDS, 0ULL),
          bloom_v(BLOOM_V_WORDS, 0ULL) {
        r1_raw.reserve(R1_CAP + 64);
        r1_sorted.reserve(60000);
        r1_scan.reserve(24000);
        val_to_avail.reserve(1024);
    }

    inline void bloom_add_vr1(u64 x) {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 18) & (BLOOM_VR1_WORDS - 1));
        u64 mask = (1ULL << (h & 63ULL)) | (1ULL << ((h >> 6) & 63ULL)) | (1ULL << ((h >> 12) & 63ULL));
        bloom_vr1[w] |= mask;
    }

    inline bool bloom_may_have_vr1(u64 x) const {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 18) & (BLOOM_VR1_WORDS - 1));
        u64 mask = (1ULL << (h & 63ULL)) | (1ULL << ((h >> 6) & 63ULL)) | (1ULL << ((h >> 12) & 63ULL));
        return (bloom_vr1[w] & mask) == mask;
    }

    inline void bloom_add_v(u64 x) {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 12) & (BLOOM_V_WORDS - 1));
        u64 mask = (1ULL << (h & 63ULL)) | (1ULL << ((h >> 6) & 63ULL));
        bloom_v[w] |= mask;
    }

    inline bool bloom_may_have_v(u64 x) const {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 12) & (BLOOM_V_WORDS - 1));
        u64 mask = (1ULL << (h & 63ULL)) | (1ULL << ((h >> 6) & 63ULL));
        return (bloom_v[w] & mask) == mask;
    }

    inline bool has_v(i64 x) const {
        if (x < 1) return false;
        if (!bloom_may_have_v(static_cast<u64>(x))) return false;
        return val_to_avail.find(x) != val_to_avail.end();
    }

    inline int find_v(i64 x) const {
        if (x < 1) return -1;
        if (!bloom_may_have_v(static_cast<u64>(x))) return -1;
        auto it = val_to_avail.find(x);
        return (it != val_to_avail.end()) ? static_cast<int>(it->second) : -1;
    }

    inline uint8_t pair_qual(size_t a, size_t b) const {
        int q = std::min(6, (avail_fanout[a] + avail_fanout[b]) / 2);
        if ((avail_flags[a] & 3U) != 0) q += 3;
        if ((avail_flags[b] & 3U) != 0) q += 3;
        if (a == b) q += 2;
        return static_cast<uint8_t>(std::min(15, q));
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
                s.packed = pack_r1(u, v, op, qual);
                r1_raw.push_back(val);
                bloom_add_vr1(uv);
                sorted_dirty = true;
                return true;
            }
            if (s.val == uv) {
                uint8_t old_q = static_cast<uint8_t>((s.packed >> 20) & 15U);
                if (qual > old_q) s.packed = pack_r1(u, v, op, qual);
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
        uint32_t d = 0;
        return find_r1(val, d);
    }

    inline void add_r1_for_pair(size_t a, size_t b) {
        i64 va = avail_vals[a];
        i64 vb = avail_vals[b];
        uint16_t ua = static_cast<uint16_t>(a);
        uint16_t ub = static_cast<uint16_t>(b);
        uint8_t q = pair_qual(a, b);
        i64 out = 0;

        if (a == b) {
            if (eval_op_safe(OP_ADD, va, va, vl, out) && !has_v(out)) insert_r1(out, ua, ua, OP_ADD, q);
            if (va > 1 && eval_op_safe(OP_MUL, va, va, vl, out) && !has_v(out)) insert_r1(out, ua, ua, OP_MUL, q);
            if (!has_v(1)) insert_r1(1, ua, ua, OP_DIV, q);
            return;
        }
        if (eval_op_safe(OP_ADD, va, vb, vl, out) && !has_v(out)) insert_r1(out, ua, ub, OP_ADD, q);
        if (va > vb) {
            i64 d = va - vb;
            if (!has_v(d)) insert_r1(d, ua, ub, OP_SUB, q);
            if (vb > 1 && (va % vb) == 0 && !has_v(va / vb)) insert_r1(va / vb, ua, ub, OP_DIV, q);
        } else if (vb > va) {
            i64 d = vb - va;
            if (!has_v(d)) insert_r1(d, ub, ua, OP_SUB, q);
            if (va > 1 && (vb % va) == 0 && !has_v(vb / va)) insert_r1(vb / va, ub, ua, OP_DIV, q);
        }
        if (va > 1 && vb > 1 && eval_op_safe(OP_MUL, va, vb, vl, out) && !has_v(out)) {
            insert_r1(out, ua, ub, OP_MUL, q);
        }
    }

    void reset(i64 value_limit) {
        vl = value_limit;
        ++cur_epoch;
        if (cur_epoch == 0) {
            for (auto& s : slots) s.epoch = 0;
            cur_epoch = 1;
        }
        std::fill(bloom_vr1.begin(), bloom_vr1.end(), 0ULL);
        std::fill(bloom_v.begin(), bloom_v.end(), 0ULL);
        avail_vals.clear();
        avail_fanout.clear();
        avail_flags.clear();
        avail_birth.clear();
        v_sorted.clear();
        val_to_avail.clear();
        r1_raw.clear();
        r1_sorted.clear();
        r1_scan.clear();
        sorted_dirty = true;
        last_sorted_cap = 0;
        vmod.invalidate();
        state_sig = splitmix64(static_cast<u64>(vl) ^ 0x123456789ABCDEF0ULL);
    }

    // Incrementally add ONE new value to V_avail and update R1 in O(|V_avail|) time!
    void add_value_incremental(i64 v, int fanout, uint8_t flags, int birth) {
        if (v < 1 || v > vl) return;
        auto it = val_to_avail.find(v);
        if (it != val_to_avail.end()) {
            uint16_t idx = it->second;
            avail_fanout[idx] = std::max(avail_fanout[idx], fanout);
            avail_flags[idx] |= flags;
            return;
        }
        if (avail_vals.size() >= MAX_V_AVAIL) return;
        uint16_t aidx = static_cast<uint16_t>(avail_vals.size());
        avail_vals.push_back(v);
        avail_fanout.push_back(fanout);
        avail_flags.push_back(flags);
        avail_birth.push_back(birth);
        val_to_avail[v] = aidx;
        auto pos = std::lower_bound(v_sorted.begin(), v_sorted.end(), v);
        v_sorted.insert(pos, v);
        bloom_add_v(static_cast<u64>(v));
        bloom_add_vr1(static_cast<u64>(v));
        state_sig = splitmix64(state_sig ^ splitmix64(static_cast<u64>(v)));
        vmod.invalidate();

        add_r1_for_pair(aidx, aidx);
        for (size_t prev = 0; prev < aidx && r1_raw.size() < R1_CAP; ++prev) {
            add_r1_for_pair(prev, aidx);
        }
    }

    void build_from_dag(const Puzzle& p, const std::vector<DagNode>& dag,
                        const std::vector<uint16_t>* subset_ids = nullptr,
                        const std::unordered_set<i64>* active_cluster_vals = nullptr,
                        size_t max_v_override = 0) {
        reset(p.value_limit);
        const int N = static_cast<int>(dag.size());
        const int n_sv = static_cast<int>(p.starting_values.size());
        const size_t v_cap = (max_v_override > 0 && max_v_override < MAX_V_AVAIL) ? max_v_override : MAX_V_AVAIL;

        std::vector<int> fanout(N, 0);
        for (int i = n_sv; i < N; ++i) {
            ++fanout[dag[i].p1];
            if (dag[i].p2 != dag[i].p1) ++fanout[dag[i].p2];
        }

        std::vector<int> ids;
        if (subset_ids) {
            ids.reserve(subset_ids->size());
            for (uint16_t id : *subset_ids) if (id < N) ids.push_back(id);
        } else if (N <= static_cast<int>(v_cap)) {
            ids.resize(N);
            std::iota(ids.begin(), ids.end(), 0);
        } else {
            std::vector<std::pair<double, int>> sc;
            sc.reserve(N);
            std::array<int, 64> bcnt{};
            for (int i = 0; i < N; ++i) {
                i64 v = static_cast<i64>(dag[i].val);
                double s = static_cast<double>(fanout[i]) * 180.0 + static_cast<double>(i) * 0.4;
                if (i < n_sv) s += 10000.0;
                if (active_cluster_vals && active_cluster_vals->count(v)) s += 600.0;
                if (v <= 64) s += 250.0;
                else if (v <= 4096) s += 120.0;
                int b = bitlen64(v);
                if (b < 64 && bcnt[b] < 4) { s += 160.0; ++bcnt[b]; }
                sc.push_back({s, i});
            }
            std::sort(sc.begin(), sc.end(), std::greater<>());
            int take = std::min<int>(N, static_cast<int>(v_cap));
            ids.reserve(take);
            for (int k = 0; k < take; ++k) ids.push_back(sc[k].second);
            std::sort(ids.begin(), ids.end());
        }

        for (int nid : ids) {
            i64 v = static_cast<i64>(dag[nid].val);
            if (val_to_avail.count(v)) continue;
            uint8_t fl = (nid < n_sv ? 1U : 0U);
            if (active_cluster_vals && active_cluster_vals->count(v)) fl |= 2U;
            int fw = fanout[nid] + (nid < n_sv ? 4 : 0);
            uint16_t aidx = static_cast<uint16_t>(avail_vals.size());
            avail_vals.push_back(v);
            avail_fanout.push_back(fw);
            avail_flags.push_back(fl);
            avail_birth.push_back(nid);
            val_to_avail[v] = aidx;
            v_sorted.push_back(v);
            bloom_add_v(static_cast<u64>(v));
            bloom_add_vr1(static_cast<u64>(v));
            state_sig = splitmix64(state_sig ^ splitmix64(static_cast<u64>(v)));
            if (avail_vals.size() >= v_cap) break;
        }
        std::sort(v_sorted.begin(), v_sorted.end());

        const size_t M = avail_vals.size();
        for (size_t a = 0; a < M; ++a) add_r1_for_pair(a, a);
        for (size_t a = 0; a < M && r1_raw.size() < R1_CAP; ++a) {
            for (size_t b = a + 1; b < M && r1_raw.size() < R1_CAP; ++b) {
                add_r1_for_pair(a, b);
            }
        }
        sorted_dirty = true;
    }

    void ensure_sorted(size_t sorted_cap, size_t scan_cap) const {
        if (!sorted_dirty && last_sorted_cap >= sorted_cap) return;
        r1_sorted.clear();
        r1_scan.clear();

        if (r1_raw.size() <= sorted_cap) {
            r1_sorted = r1_raw;
            std::sort(r1_sorted.begin(), r1_sorted.end());
        } else {
            // Log-stratified selection across 64 bit-length buckets
            std::array<std::vector<i64>, 64> buckets;
            for (i64 v : r1_raw) {
                int b = bitlen64(v);
                if (b < 64) buckets[b].push_back(v);
            }
            int non_empty = 0;
            for (int b = 0; b < 64; ++b) if (!buckets[b].empty()) ++non_empty;
            size_t quota = std::max<size_t>(256, sorted_cap / std::max(1, non_empty));
            r1_sorted.reserve(sorted_cap + 64);
            for (int b = 0; b < 64; ++b) {
                auto& bk = buckets[b];
                if (bk.empty()) continue;
                if (bk.size() <= quota) {
                    r1_sorted.insert(r1_sorted.end(), bk.begin(), bk.end());
                } else {
                    size_t stride = bk.size() / quota;
                    if (stride < 1) stride = 1;
                    for (size_t i = 0; i < bk.size() && r1_sorted.size() < sorted_cap; i += stride) {
                        r1_sorted.push_back(bk[i]);
                    }
                }
            }
            std::sort(r1_sorted.begin(), r1_sorted.end());
        }

        // Build stratified r1_scan (M >= 16)
        auto it16 = std::lower_bound(r1_sorted.begin(), r1_sorted.end(), 16LL);
        size_t avail_m = static_cast<size_t>(r1_sorted.end() - it16);
        if (avail_m <= scan_cap) {
            r1_scan.assign(it16, r1_sorted.end());
        } else {
            r1_scan.reserve(scan_cap + 16);
            size_t stride = (avail_m + scan_cap - 1) / scan_cap;
            for (auto jt = it16; jt < r1_sorted.end(); jt += stride) {
                r1_scan.push_back(*jt);
            }
        }
        sorted_dirty = false;
        last_sorted_cap = sorted_cap;
    }

    inline const VModIndex& ensure_vmod() const {
        if (!vmod.valid || vmod.built_sig != state_sig) {
            vmod.build(avail_vals, avail_fanout, state_sig);
        }
        return vmod;
    }
};

static inline void emit_r1_step(const FreshWorkspace& ws, uint32_t packed, i64 val,
                                std::vector<ChainStep>& out) {
    uint16_t u = 0, v = 0;
    uint8_t op = 0;
    unpack_r1(packed, u, v, op);
    out.push_back(ChainStep{val, ws.avail_vals[u], ws.avail_vals[v], op});
}

// Verify, deduplicate, and backward-DCE a candidate chain against ws.avail_vals
static int finalize_chain(const FreshWorkspace& ws, i64 target, i64 vl,
                          const std::vector<ChainStep>& raw, std::vector<ChainStep>& out) {
    out.clear();
    if (ws.has_v(target)) return 0;
    if (raw.empty()) return INF_INT;

    std::unordered_map<i64, int> val_step;
    val_step.reserve(raw.size() * 2 + 8);
    std::vector<ChainStep> clean;
    clean.reserve(raw.size());

    for (const auto& st : raw) {
        if (ws.has_v(st.val) || val_step.count(st.val)) continue;
        bool ok1 = ws.has_v(st.p1_val) || val_step.count(st.p1_val);
        bool ok2 = ws.has_v(st.p2_val) || val_step.count(st.p2_val);
        if (!ok1 || !ok2) return INF_INT;
        i64 chk = 0;
        if (!eval_op_safe(st.op, st.p1_val, st.p2_val, vl, chk) || chk != st.val) return INF_INT;
        val_step[st.val] = static_cast<int>(clean.size());
        clean.push_back(st);
    }
    auto tit = val_step.find(target);
    if (tit == val_step.end()) return INF_INT;

    // Backward DCE inside the chain
    std::vector<uint8_t> needed(clean.size(), 0);
    needed[static_cast<size_t>(tit->second)] = 1;
    for (int i = tit->second; i >= 0; --i) {
        if (!needed[static_cast<size_t>(i)]) continue;
        auto it1 = val_step.find(clean[i].p1_val);
        if (it1 != val_step.end()) needed[static_cast<size_t>(it1->second)] = 1;
        auto it2 = val_step.find(clean[i].p2_val);
        if (it2 != val_step.end()) needed[static_cast<size_t>(it2->second)] = 1;
    }
    out.reserve(clean.size());
    for (size_t i = 0; i < clean.size(); ++i) {
        if (needed[i]) out.push_back(clean[i]);
    }
    return static_cast<int>(out.size());
}

// Compute register-pressure tie-breaking score for a verified chain (lower is better!)
static double chain_pressure_score(const FreshWorkspace& ws, const std::vector<ChainStep>& chain,
                                   const std::unordered_map<i64, uint8_t>* bp_by_val = nullptr) {
    if (chain.empty()) return 0.0;
    const int cur_max_birth = ws.avail_birth.empty() ? 1 : ws.avail_birth.back();
    std::unordered_set<i64> ext_used;
    double score = 0.0;
    for (const auto& cs : chain) {
        i64 ps[2] = {cs.p1_val, cs.p2_val};
        for (int k = 0; k < 2; ++k) {
            i64 pv = ps[k];
            int idx = ws.find_v(pv);
            if (idx >= 0 && ext_used.insert(pv).second) {
                if (bp_by_val) {
                    auto bit = bp_by_val->find(pv);
                    if (bit != bp_by_val->end()) score += static_cast<double>(bit->second) * 10.0;
                }
                uint8_t fl = ws.avail_flags[static_cast<size_t>(idx)];
                int fan = ws.avail_fanout[static_cast<size_t>(idx)];
                if (fl & 1U) {
                    score += 0.0;  // Starting value = zero extra pressure
                } else if (fl & 2U) {
                    score += 0.5;  // Active cluster node = very low pressure
                } else if (fan >= 3) {
                    score += 1.0;  // High-fanout backbone node = already live
                } else {
                    // Old low-fanout node from another cluster = stretches live range!
                    int age = std::max(0, cur_max_birth - ws.avail_birth[static_cast<size_t>(idx)]);
                    score += 4.0 + 0.05 * static_cast<double>(age);
                }
            }
        }
    }
    return score;
}

struct BestChainTracker {
    int best_cost = INF_INT;
    double best_press = 1e30;
    std::vector<ChainStep> best_chain;
    const std::unordered_map<i64, uint8_t>* bp_by_val = nullptr;

    void consider_raw(const FreshWorkspace& ws, i64 target, i64 vl, int budget,
                      const std::vector<ChainStep>& raw) {
        std::vector<ChainStep> clean;
        int c = finalize_chain(ws, target, vl, raw, clean);
        if (c > budget) return;
        if (c < best_cost) {
            best_cost = c;
            best_press = chain_pressure_score(ws, clean, bp_by_val);
            best_chain = std::move(clean);
        } else if (c == best_cost) {
            double ps = chain_pressure_score(ws, clean, bp_by_val);
            if (ps < best_press - 1e-6) {
                best_press = ps;
                best_chain = std::move(clean);
            }
        }
    }
};

struct TwoOpHit {
    bool found = false;
    uint32_t r1_pk = 0;
    i64 r1_val = 0;
    i64 v_val = 0;
    uint8_t op2 = 0;
    bool r1_left = true;
    bool is_self = false;
};

static TwoOpHit check_2op_on_ws(i64 x, const FreshWorkspace& ws, i64 vl) {
    TwoOpHit hit;
    uint32_t pk = 0;
    if ((x & 1LL) == 0 && ws.find_r1(x / 2, pk)) {
        return TwoOpHit{true, pk, x / 2, x / 2, OP_ADD, true, true};
    }
    i64 sq = exact_isqrt(x);
    if (sq > 1 && static_cast<i128>(sq) * sq == x && ws.find_r1(sq, pk)) {
        return TwoOpHit{true, pk, sq, sq, OP_MUL, true, true};
    }

    const size_t M = ws.avail_vals.size();
    for (size_t i = 0; i < M; ++i) {
        i64 v = ws.avail_vals[i];
        if (x > v && ws.find_r1(x - v, pk)) {
            return TwoOpHit{true, pk, x - v, v, OP_ADD, true, false};
        }
        if (static_cast<i128>(x) + v <= vl && ws.find_r1(x + v, pk)) {
            return TwoOpHit{true, pk, x + v, v, OP_SUB, true, false};
        }
        if (v > x && ws.find_r1(v - x, pk)) {
            return TwoOpHit{true, pk, v - x, v, OP_SUB, false, false};
        }
        if (v > 1 && (x % v) == 0 && ws.find_r1(x / v, pk)) {
            return TwoOpHit{true, pk, x / v, v, OP_MUL, true, false};
        }
        if (v > 1 && static_cast<i128>(x) * v <= vl && ws.find_r1(x * v, pk)) {
            return TwoOpHit{true, pk, x * v, v, OP_DIV, true, false};
        }
        if (v > x && (v % x) == 0 && ws.find_r1(v / x, pk)) {
            return TwoOpHit{true, pk, v / x, v, OP_DIV, false, false};
        }
    }
    return hit;
}

static inline void emit_2op_steps(const FreshWorkspace& ws, i64 x, const TwoOpHit& h,
                                  std::vector<ChainStep>& out) {
    emit_r1_step(ws, h.r1_pk, h.r1_val, out);
    if (h.is_self) {
        out.push_back(ChainStep{x, h.r1_val, h.r1_val, h.op2});
    } else if (h.r1_left) {
        out.push_back(ChainStep{x, h.r1_val, h.v_val, h.op2});
    } else {
        out.push_back(ChainStep{x, h.v_val, h.r1_val, h.op2});
    }
}

struct PreSeed {
    i64 val = 0;
    int base_cost = 0;
    std::vector<ChainStep> suffix;
};

struct DeriveOpts {
    int beam_w = 500;
    size_t r1_sorted_cap = 45000;
    size_t r1_scan_cap = 12000;
    int r1_cong_divs_root = 48;
    int r1_cong_divs_beam = 24;
    int r1_cong_beam_nodes = 8;
    int shift_fac_v_lim = 56;
    int rho_steps = 150;
    bool enable_res_bridge = true;
    bool enable_cong_r1 = true;
    bool enable_shift_factor = true;
    const BootstrapCatalog* boot = nullptr;
    const std::unordered_map<i64, uint8_t>* bp_by_val = nullptr;
};

static std::vector<size_t> select_cong_divisors(const VModIndex& vmod, i64 x, int max_divs) {
    std::vector<size_t> all_ge16;
    all_ge16.reserve(vmod.div_vals.size());
    for (size_t di = 0; di < vmod.div_vals.size(); ++di) {
        if (vmod.div_vals[di] >= 16 && vmod.div_vals[di] <= VModIndex::MAX_VMOD_DIV) {
            all_ge16.push_back(di);
        }
    }
    if (static_cast<int>(all_ge16.size()) <= max_divs) {
        std::sort(all_ge16.begin(), all_ge16.end(), [&](size_t a, size_t b) {
            return vmod.div_vals[a] > vmod.div_vals[b];
        });
        return all_ge16;
    }
    const i64 hi_pref = std::min<i64>(VModIndex::MAX_VMOD_DIV,
                                      std::max<i64>(256LL, exact_isqrt(std::max<i64>(16, x)) * 4LL));
    std::array<std::vector<size_t>, 32> bands;
    std::vector<size_t> hi_extra;
    for (size_t di : all_ge16) {
        i64 d = vmod.div_vals[di];
        if (d <= hi_pref) bands[std::min(31, bitlen64(d))].push_back(di);
        else hi_extra.push_back(di);
    }
    for (int b = 0; b < 32; ++b) {
        std::sort(bands[b].begin(), bands[b].end(), [&](size_t a, size_t c) {
            if (vmod.div_fanout[a] != vmod.div_fanout[c]) return vmod.div_fanout[a] > vmod.div_fanout[c];
            return vmod.div_vals[a] > vmod.div_vals[c];
        });
    }
    std::vector<size_t> out;
    out.reserve(static_cast<size_t>(max_divs));
    const int extra_q = hi_extra.empty() ? 0 : std::min<int>(static_cast<int>(hi_extra.size()), std::max(6, max_divs / 5));
    const int pref_q = max_divs - extra_q;
    std::array<size_t, 32> bpos{};
    bool any = true;
    while (any && static_cast<int>(out.size()) < pref_q) {
        any = false;
        for (int b = 31; b >= 4 && static_cast<int>(out.size()) < pref_q; --b) {
            if (bpos[b] < bands[b].size()) {
                out.push_back(bands[b][bpos[b]++]);
                if (bpos[b] < bands[b].size()) any = true;
            }
        }
    }
    for (size_t i = 0; i < hi_extra.size() && static_cast<int>(out.size()) < max_divs; ++i) {
        out.push_back(hi_extra[i]);
    }
    std::sort(out.begin(), out.end(), [&](size_t a, size_t b) {
        return vmod.div_vals[a] > vmod.div_vals[b];
    });
    return out;
}

// Guaranteed fallback chain relative to ws.avail_vals (radix-16 / binary Horner)
static std::vector<ChainStep> build_fallback_chain(i64 T, const FreshWorkspace& ws, i64 vl) {
    std::vector<ChainStep> out;
    if (ws.has_v(T)) return out;
    std::unordered_set<i64> have(ws.avail_vals.begin(), ws.avail_vals.end());

    auto push = [&](i64 a, i64 b, uint8_t op) -> i64 {
        i64 r = 0;
        if (!eval_op_safe(op, a, b, vl, r)) return -1;
        if (!have.count(r)) {
            out.push_back(ChainStep{r, a, b, op});
            have.insert(r);
        }
        return r;
    };

    if (!have.count(1)) push(ws.avail_vals[0], ws.avail_vals[0], OP_DIV);
    if (T == 1) return out;
    if (!have.count(2)) push(1, 1, OP_ADD);
    if (T == 2) return out;

    if (T >= 1024 && vl >= 16) {
        if (!have.count(4)) push(2, 2, OP_ADD);
        if (!have.count(8)) push(4, 4, OP_ADD);
        if (!have.count(16)) push(8, 8, OP_ADD);
        auto ensure_d = [&](i64 d) -> bool {
            if (d <= 0 || have.count(d)) return true;
            i64 acc = 0;
            for (int bit = 3; bit >= 0; --bit) {
                i64 pw = 1LL << bit;
                if (d & pw) {
                    if (acc == 0) acc = pw;
                    else { acc = push(acc, pw, OP_ADD); if (acc < 0) return false; }
                }
            }
            return acc == d;
        };
        std::vector<int> nibs;
        i64 tmp = T;
        while (tmp > 0) { nibs.push_back(static_cast<int>(tmp & 15LL)); tmp >>= 4; }
        std::reverse(nibs.begin(), nibs.end());
        if (ensure_d(nibs[0])) {
            i64 cur = nibs[0];
            bool ok = true;
            for (size_t i = 1; i < nibs.size(); ++i) {
                cur = push(cur, 16, OP_MUL);
                if (cur < 0) { ok = false; break; }
                if (nibs[i] > 0) {
                    if (!ensure_d(nibs[i])) { ok = false; break; }
                    cur = push(cur, nibs[i], OP_ADD);
                    if (cur < 0) { ok = false; break; }
                }
            }
            if (ok && cur == T) return out;
        }
        out.clear();
        have.clear();
        have.insert(ws.avail_vals.begin(), ws.avail_vals.end());
        if (!have.count(1)) push(ws.avail_vals[0], ws.avail_vals[0], OP_DIV);
        if (!have.count(2)) push(1, 1, OP_ADD);
    }

    int msb = bitlen64(T) - 1;
    i64 cur = 1;
    for (int b = msb - 1; b >= 0; --b) {
        cur = push(cur, cur, OP_ADD);
        if (cur < 0) return {};
        if ((T >> b) & 1LL) {
            cur = push(cur, 1, OP_ADD);
            if (cur < 0) return {};
        }
    }
    return out;
}

// Fast exact 3-op check x = r1_a +- r1_b (closest 6 in R1_sorted) or x = A * B (A, B in R1)
static bool check_3op_leaf_fast(i64 x, const FreshWorkspace& ws, i64 vl,
                                FactorCache& fcache, std::vector<ChainStep>& out) {
    out.clear();
    if (x < 2 || x > vl || ws.r1_sorted.empty()) return false;
    auto it = std::lower_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), x);
    for (int dir = 0; dir < 2; ++dir) {
        auto jt = it;
        for (int step = 0; step < 4; ++step) {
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
                emit_r1_step(ws, pka, a, out);
                if (d != a) emit_r1_step(ws, pkd, d, out);
                out.push_back(ChainStep{x, a, d, (a > x) ? OP_SUB : OP_ADD});
                return true;
            }
            if (dir == 0) ++jt;
        }
    }
    if (x > 16 && x < (1LL << 54)) {
        const auto& pf = fcache.factor(static_cast<u64>(x), 72);
        if (pf.size() >= 2 && pf.size() <= 14) {
            std::vector<i64> divs = {1};
            divs.reserve(40);
            for (u64 pr : pf) {
                size_t sz = divs.size();
                for (size_t k = 0; k < sz && divs.size() < 40; ++k) {
                    i128 nv = static_cast<i128>(divs[k]) * pr;
                    if (nv <= x && nv <= vl) divs.push_back(static_cast<i64>(nv));
                }
            }
            for (i64 d : divs) {
                if (d <= 1 || static_cast<i128>(d) * d > x) continue;
                i64 q = x / d;
                uint32_t pkd = 0, pkq = 0;
                if (ws.find_r1(d, pkd) && ws.find_r1(q, pkq)) {
                    emit_r1_step(ws, pkd, d, out);
                    if (q != d) emit_r1_step(ws, pkq, q, out);
                    out.push_back(ChainStep{x, d, q, OP_MUL});
                    return true;
                }
            }
        }
    }
    return false;
}

// Component 3 Main Engine: Rich-Kernel Unbounded Value-DAG Derivation for target T
static std::vector<ChainStep> derive_on_vdag(
    i64 T, const FreshWorkspace& ws, i64 vl, int budget,
    FactorCache& fcache, const DeriveOpts& opts,
    std::chrono::steady_clock::time_point deadline) {
    if (ws.has_v(T)) return {};

    // Deterministic work budgeting: pre_deadline = deadline (only fires on outer puzzle safety timeout!)
    const auto pre_deadline = deadline;

    BestChainTracker best;
    best.bp_by_val = opts.bp_by_val;

    // ------------------------------------------------------------------------
    // Stage 0: Instant 1-op (R1), 2-op (R1 op V), and Lazy BootstrapConstant hits
    // ------------------------------------------------------------------------
    {
        uint32_t pk = 0;
        if (ws.find_r1(T, pk)) {
            std::vector<ChainStep> raw;
            emit_r1_step(ws, pk, T, raw);
            best.consider_raw(ws, T, vl, budget, raw);
            if (best.best_cost <= 1) return best.best_chain;
        }
        if (budget >= 2) {
            TwoOpHit h2 = check_2op_on_ws(T, ws, vl);
            if (h2.found) {
                std::vector<ChainStep> raw;
                emit_2op_steps(ws, T, h2, raw);
                best.consider_raw(ws, T, vl, budget, raw);
                if (best.best_cost <= 2) return best.best_chain;
            }
        }
        // Lazy BootstrapConstant direct hit or 1-op bridge (e.g. T = v +- c, T = v * c, T = v / c)
        if (opts.boot != nullptr) {
            if (T <= BootstrapCatalog::MAX_VAL && opts.boot->has(T)) {
                std::vector<ChainStep> rec;
                if (opts.boot->extract_recipe(T, rec)) {
                    best.consider_raw(ws, T, vl, budget, rec);
                }
            }
            if (best.best_cost > 2) {
                for (i64 v : ws.avail_vals) {
                    i64 diff = (T > v) ? (T - v) : (v - T);
                    if (diff >= 1 && diff <= BootstrapCatalog::MAX_VAL && opts.boot->has(diff) &&
                        opts.boot->cost_est(diff) + 1 < best.best_cost) {
                        std::vector<ChainStep> rec;
                        if (opts.boot->extract_recipe(diff, rec)) {
                            rec.push_back(ChainStep{T, (T > v) ? v : v, diff, (T > v) ? OP_ADD : OP_SUB});
                            best.consider_raw(ws, T, vl, budget, rec);
                        }
                    }
                    if (v > 1 && (T % v) == 0) {
                        i64 q = T / v;
                        if (q >= 2 && q <= BootstrapCatalog::MAX_VAL && opts.boot->has(q) &&
                            opts.boot->cost_est(q) + 1 < best.best_cost) {
                            std::vector<ChainStep> rec;
                            if (opts.boot->extract_recipe(q, rec)) {
                                rec.push_back(ChainStep{T, v, q, OP_MUL});
                                best.consider_raw(ws, T, vl, budget, rec);
                            }
                        }
                    }
                }
            }
        }
    }

    if (best.best_cost <= 2 || std::chrono::steady_clock::now() >= deadline) {
        return best.best_chain;
    }

    ws.ensure_sorted(opts.r1_sorted_cap, opts.r1_scan_cap);
    std::vector<PreSeed> pre_seeds;
    pre_seeds.reserve(64);

    // ------------------------------------------------------------------------
    // Stage 1: 3-op R1 op R1 Balanced Trees + Top-32 Residual-Bridge Harvester
    //          (4-op V, 5-op R1, 6-op R1 op V) + Exact-Div Pre-Transforms T*d
    // ------------------------------------------------------------------------
    if (opts.enable_res_bridge && !ws.r1_sorted.empty() && best.best_cost > 3) {
        const auto& R1s = ws.r1_sorted;
        const int M = static_cast<int>(R1s.size());

        struct ResRec {
            i64 ek = 0;
            i64 a = 0, b = 0, mid = 0, X = 0, d = 1;
            uint8_t op_mid = 0, sign = 0;
        };
        std::vector<ResRec> top_res;
        top_res.reserve(64);
        i64 max_ek_kept = std::numeric_limits<i64>::max();

        auto push_res = [&](i64 ek, i64 a, i64 b, i64 mid, i64 X, i64 d, uint8_t op_m, uint8_t sign) {
            if (ek <= 0) return;
            if (top_res.size() >= 32 && ek >= max_ek_kept) return;
            top_res.push_back(ResRec{ek, a, b, mid, X, d, op_m, sign});
            if (top_res.size() >= 64) {
                std::nth_element(top_res.begin(), top_res.begin() + 32, top_res.end(),
                                 [](const ResRec& x, const ResRec& y) { return x.ek < y.ek; });
                top_res.resize(32);
                max_ek_kept = 0;
                for (const auto& r : top_res) if (r.ek > max_ek_kept) max_ek_kept = r.ek;
            }
        };

        auto commit_r1r1_exact = [&](i64 a, i64 b, uint8_t op_ab, i64 X, i64 d) {
            uint32_t pka = 0, pkb = 0;
            if (!ws.find_r1(a, pka) || !ws.find_r1(b, pkb)) return;
            std::vector<ChainStep> raw;
            raw.reserve(4);
            emit_r1_step(ws, pka, a, raw);
            if (b != a) emit_r1_step(ws, pkb, b, raw);
            raw.push_back(ChainStep{X, a, b, op_ab});
            if (d > 1) raw.push_back(ChainStep{T, X, d, OP_DIV});
            best.consider_raw(ws, T, vl, budget, raw);
        };

        auto handle_cross = [&](i64 a, i64 b, uint8_t op_ab, i64 ab_val, i64 X, i64 d) {
            if (ab_val < 1 || ab_val > vl || ab_val == X) return;
            i64 ek = (ab_val > X) ? (ab_val - X) : (X - ab_val);
            uint8_t sign = (ab_val > X) ? 1 : 0;
            int div_op = (d > 1) ? 1 : 0;
            push_res(ek, a, b, ab_val, X, d, op_ab, sign);

            if (best.best_cost > 4 + div_op && ws.bloom_may_have_vr1(static_cast<u64>(ek))) {
                if (ws.has_v(ek)) {
                    uint32_t pka = 0, pkb = 0;
                    if (ws.find_r1(a, pka) && ws.find_r1(b, pkb)) {
                        std::vector<ChainStep> raw;
                        raw.reserve(5);
                        emit_r1_step(ws, pka, a, raw);
                        if (b != a) emit_r1_step(ws, pkb, b, raw);
                        raw.push_back(ChainStep{ab_val, a, b, op_ab});
                        raw.push_back(ChainStep{X, ab_val, ek, sign ? OP_SUB : OP_ADD});
                        if (d > 1) raw.push_back(ChainStep{T, X, d, OP_DIV});
                        best.consider_raw(ws, T, vl, budget, raw);
                    }
                } else if (best.best_cost > 5 + div_op) {
                    uint32_t pkr = 0;
                    if (ws.find_r1(ek, pkr)) {
                        uint32_t pka = 0, pkb = 0;
                        if (ws.find_r1(a, pka) && ws.find_r1(b, pkb)) {
                            std::vector<ChainStep> raw;
                            raw.reserve(6);
                            emit_r1_step(ws, pka, a, raw);
                            if (b != a) emit_r1_step(ws, pkb, b, raw);
                            raw.push_back(ChainStep{ab_val, a, b, op_ab});
                            emit_r1_step(ws, pkr, ek, raw);
                            raw.push_back(ChainStep{X, ab_val, ek, sign ? OP_SUB : OP_ADD});
                            if (d > 1) raw.push_back(ChainStep{T, X, d, OP_DIV});
                            best.consider_raw(ws, T, vl, budget, raw);
                        }
                    }
                }
            }
        };

        std::vector<std::pair<i64, i64>> x_cands = {{T, 1}};
        if (budget >= 5) {
            for (i64 d : ws.v_sorted) {
                if (d < 2) continue;
                if (d > 16) break;
                i128 xd = static_cast<i128>(T) * d;
                if (xd > vl) break;
                x_cands.push_back({static_cast<i64>(xd), d});
                if (x_cands.size() >= 4) break;
            }
        }

        for (size_t xi = 0; xi < x_cands.size(); ++xi) {
            if (std::chrono::steady_clock::now() >= pre_deadline) break;
            i64 X = x_cands[xi].first;
            i64 d = x_cands[xi].second;
            int div_op = (d > 1) ? 1 : 0;
            if (best.best_cost <= 3 + div_op) break;

            // 1. Mul two-pointer: a * b ~= X
            {
                auto it = std::upper_bound(R1s.begin(), R1s.end(), X);
                int hi = std::min(M - 1, static_cast<int>(it - R1s.begin()) - 1);
                int lo = 0;
                while (lo <= hi && best.best_cost > 3 + div_op) {
                    i64 a = R1s[lo];
                    if (a < 2) { ++lo; continue; }
                    while (hi >= lo && static_cast<i128>(a) * R1s[hi] > X) --hi;
                    if (hi < lo) {
                        i128 sq = static_cast<i128>(a) * a;
                        if (sq <= vl) handle_cross(a, a, OP_MUL, static_cast<i64>(sq), X, d);
                        break;
                    }
                    i128 p_lo = static_cast<i128>(a) * R1s[hi];
                    if (p_lo == X) commit_r1r1_exact(a, R1s[hi], OP_MUL, X, d);
                    else {
                        if (p_lo <= vl) handle_cross(a, R1s[hi], OP_MUL, static_cast<i64>(p_lo), X, d);
                        if (hi + 1 < M) {
                            i128 p_hi = static_cast<i128>(a) * R1s[hi + 1];
                            if (p_hi <= vl) handle_cross(a, R1s[hi + 1], OP_MUL, static_cast<i64>(p_hi), X, d);
                        }
                    }
                    ++lo;
                }
            }
            if (xi >= 2 && M > 20000) continue;

            // 2. Add two-pointer: a + b ~= X
            if (best.best_cost > 3 + div_op) {
                auto it = std::upper_bound(R1s.begin(), R1s.end(), X);
                int hi = std::min(M - 1, static_cast<int>(it - R1s.begin()) - 1);
                int lo = 0;
                while (lo <= hi && best.best_cost > 3 + div_op) {
                    i64 a = R1s[lo];
                    while (hi >= lo && static_cast<i128>(a) + R1s[hi] > X) --hi;
                    if (hi < lo) {
                        i128 s2 = static_cast<i128>(a) + a;
                        if (s2 <= vl) handle_cross(a, a, OP_ADD, static_cast<i64>(s2), X, d);
                        break;
                    }
                    i128 s_lo = static_cast<i128>(a) + R1s[hi];
                    if (s_lo == X) commit_r1r1_exact(a, R1s[hi], OP_ADD, X, d);
                    else {
                        if (s_lo <= vl) handle_cross(a, R1s[hi], OP_ADD, static_cast<i64>(s_lo), X, d);
                        if (hi + 1 < M) {
                            i128 s_hi = static_cast<i128>(a) + R1s[hi + 1];
                            if (s_hi <= vl) handle_cross(a, R1s[hi + 1], OP_ADD, static_cast<i64>(s_hi), X, d);
                        }
                    }
                    ++lo;
                }
            }

            // 3. Sub two-pointer: a - b ~= X
            if (best.best_cost > 3 + div_op) {
                auto it = std::lower_bound(R1s.begin(), R1s.end(), X);
                int hi = static_cast<int>(it - R1s.begin());
                int lo = 0;
                while (lo < M && hi < M && best.best_cost > 3 + div_op) {
                    i128 need = static_cast<i128>(R1s[lo]) + X;
                    while (hi < M && static_cast<i128>(R1s[hi]) < need) ++hi;
                    if (hi >= M) break;
                    if (static_cast<i128>(R1s[hi]) == need) {
                        commit_r1r1_exact(R1s[hi], R1s[lo], OP_SUB, X, d);
                    } else {
                        if (hi > lo && R1s[hi] > R1s[lo]) handle_cross(R1s[hi], R1s[lo], OP_SUB, R1s[hi] - R1s[lo], X, d);
                        if (hi > 0 && hi - 1 > lo && R1s[hi - 1] > R1s[lo]) {
                            handle_cross(R1s[hi - 1], R1s[lo], OP_SUB, R1s[hi - 1] - R1s[lo], X, d);
                        }
                    }
                    ++lo;
                }
            }

            // 4. Exact division a / b == X on xi == 0
            if (xi == 0 && best.best_cost > 3) {
                for (int i = 0; i < M && best.best_cost > 3; ++i) {
                    i64 b = R1s[i];
                    if (b < 2) continue;
                    i128 a128 = static_cast<i128>(b) * X;
                    if (a128 > vl) break;
                    if (ws.contains_r1(static_cast<i64>(a128))) commit_r1r1_exact(static_cast<i64>(a128), b, OP_DIV, X, d);
                }
            }
        }

        // Bridge top 32 smallest unique residuals via V (4-op), R1 (5-op), R1 op V (6-op), Bootstrap, & PreSeeds!
        std::sort(top_res.begin(), top_res.end(), [](const ResRec& a, const ResRec& b) { return a.ek < b.ek; });
        std::unordered_set<i64> seen_ek;
        int bridged = 0;
        for (const auto& rec : top_res) {
            if (!seen_ek.insert(rec.ek).second) continue;
            if (++bridged > 32) break;
            int div_op = (rec.d > 1) ? 1 : 0;
            uint32_t pka = 0, pkb = 0;
            if (!ws.find_r1(rec.a, pka) || !ws.find_r1(rec.b, pkb)) continue;

            auto try_bridge = [&](const std::vector<ChainStep>& es) {
                std::vector<ChainStep> raw;
                raw.reserve(es.size() + 6);
                emit_r1_step(ws, pka, rec.a, raw);
                if (rec.b != rec.a) emit_r1_step(ws, pkb, rec.b, raw);
                raw.push_back(ChainStep{rec.mid, rec.a, rec.b, rec.op_mid});
                raw.insert(raw.end(), es.begin(), es.end());
                raw.push_back(ChainStep{rec.X, rec.mid, rec.ek, rec.sign ? OP_SUB : OP_ADD});
                if (rec.d > 1) raw.push_back(ChainStep{T, rec.X, rec.d, OP_DIV});
                best.consider_raw(ws, T, vl, budget, raw);
            };

            if (ws.has_v(rec.ek)) {
                try_bridge({});
                continue;
            }
            uint32_t pk1 = 0;
            if (ws.find_r1(rec.ek, pk1)) {
                std::vector<ChainStep> es;
                emit_r1_step(ws, pk1, rec.ek, es);
                try_bridge(es);
                continue;
            }
            if (6 + div_op <= budget && 6 + div_op <= best.best_cost) {
                TwoOpHit h2 = check_2op_on_ws(rec.ek, ws, vl);
                if (h2.found) {
                    std::vector<ChainStep> es;
                    emit_2op_steps(ws, rec.ek, h2, es);
                    try_bridge(es);
                }
            }
            if (opts.boot && rec.ek <= BootstrapCatalog::MAX_VAL && opts.boot->has(rec.ek) &&
                4 + div_op + opts.boot->cost_est(rec.ek) <= std::min(budget, best.best_cost)) {
                std::vector<ChainStep> es;
                if (opts.boot->extract_recipe(rec.ek, es)) try_bridge(es);
            }
            if (bridged <= 12 && rec.ek < T / 2 && 4 + div_op < std::min(budget, best.best_cost)) {
                PreSeed ps;
                ps.val = rec.ek;
                ps.base_cost = (rec.a == rec.b ? 3 : 4) + div_op;
                emit_r1_step(ws, pka, rec.a, ps.suffix);
                if (rec.b != rec.a) emit_r1_step(ws, pkb, rec.b, ps.suffix);
                ps.suffix.push_back(ChainStep{rec.mid, rec.a, rec.b, rec.op_mid});
                ps.suffix.push_back(ChainStep{rec.X, rec.mid, rec.ek, rec.sign ? OP_SUB : OP_ADD});
                if (rec.d > 1) ps.suffix.push_back(ChainStep{T, rec.X, rec.d, OP_DIV});
                pre_seeds.push_back(std::move(ps));
            }
        }
    }

    if (best.best_cost <= 3 || std::chrono::steady_clock::now() >= deadline) {
        return best.best_chain;
    }

    // ------------------------------------------------------------------------
    // Stage 2: Unrestricted V_mod[d] 2-op & Zero-Table R1 3-op Congruence at Root
    // ------------------------------------------------------------------------
    const VModIndex& vmod = ws.ensure_vmod();
    if (!vmod.div_vals.empty()) {
        // 2a. Unrestricted 2-op V_mod[d]: (T +- v) / d for ALL v in V_avail (ANY magnitude <= vl!)
        for (size_t di = 0; di < vmod.div_vals.size(); ++di) {
            i64 d = vmod.div_vals[di];
            uint32_t tm = static_cast<uint32_t>(static_cast<u64>(T) % static_cast<u64>(d));
            uint32_t neg_tm = (tm == 0U) ? 0U : static_cast<uint32_t>(static_cast<u64>(d) - tm);

            auto handle_2op_cong = [&](i64 xp, i64 v, uint8_t mode) {
                if (xp < 1 || xp > vl) return;
                auto build_suf = [&](std::vector<ChainStep>& out) {
                    if (xp == 1) {
                        if (mode == 0) out.push_back(ChainStep{T, d, v, OP_ADD});
                        else if (mode == 1) out.push_back(ChainStep{T, v, d, OP_SUB});
                        else out.push_back(ChainStep{T, d, v, OP_SUB});
                    } else {
                        i64 mid = xp * d;
                        out.push_back(ChainStep{mid, xp, d, OP_MUL});
                        if (mode == 0) out.push_back(ChainStep{T, mid, v, OP_ADD});
                        else if (mode == 1) out.push_back(ChainStep{T, v, mid, OP_SUB});
                        else out.push_back(ChainStep{T, mid, v, OP_SUB});
                    }
                };
                if (xp == 1 || ws.has_v(xp)) {
                    std::vector<ChainStep> raw;
                    build_suf(raw);
                    best.consider_raw(ws, T, vl, budget, raw);
                } else {
                    uint32_t xpk = 0;
                    if (best.best_cost > 3 && ws.find_r1(xp, xpk)) {
                        std::vector<ChainStep> raw;
                        emit_r1_step(ws, xpk, xp, raw);
                        build_suf(raw);
                        best.consider_raw(ws, T, vl, budget, raw);
                    } else if (best.best_cost > 4 && xp < T / 4) {
                        TwoOpHit h2 = check_2op_on_ws(xp, ws, vl);
                        if (h2.found) {
                            std::vector<ChainStep> raw;
                            emit_2op_steps(ws, xp, h2, raw);
                            build_suf(raw);
                            best.consider_raw(ws, T, vl, budget, raw);
                        }
                    }
                    if (xp < T / 2 && pre_seeds.size() < 96) {
                        PreSeed ps;
                        ps.val = xp;
                        ps.base_cost = 2;
                        build_suf(ps.suffix);
                        pre_seeds.push_back(std::move(ps));
                    }
                }
            };

            vmod.for_each_rem(di, tm, [&](uint16_t vi) {
                i64 v = ws.avail_vals[vi];
                if (T > v) handle_2op_cong((T - v) / d, v, 0);
                else if (v > T) handle_2op_cong((v - T) / d, v, 1);
            });
            vmod.for_each_rem(di, neg_tm, [&](uint16_t vi) {
                i64 v = ws.avail_vals[vi];
                i128 s = static_cast<i128>(T) + v;
                if (s <= vl) handle_2op_cong(static_cast<i64>(s / d), v, 2);
            });
        }

        // 2b. Zero-Table 3-op Unrestricted R1 Congruence (T +- (a op b)) / d
        if (opts.enable_cong_r1 && best.best_cost > 3 && std::chrono::steady_clock::now() < pre_deadline) {
            auto sel_divs = select_cong_divisors(vmod, T, opts.r1_cong_divs_root);
            const size_t v_cnt = vmod.v_count;
            const size_t a_lim = std::min<size_t>(v_cnt, 110);
            const i64* av = ws.avail_vals.data();
            int cong_seeds_added = 0;

            auto handle_r1_cong = [&](i64 r1, uint16_t u_idx, uint16_t v_idx, uint8_t op1,
                                      i64 d, uint8_t want_mode) {
                if (r1 < 1 || r1 > vl || r1 == T) return;
                i64 xp = 0;
                uint8_t eff = 0;
                if (want_mode == 0) {
                    if (T > r1) { if ((T - r1) % d != 0) return; xp = (T - r1) / d; eff = 0; }
                    else { if ((r1 - T) % d != 0) return; xp = (r1 - T) / d; eff = 1; }
                } else {
                    i128 s128 = static_cast<i128>(T) + r1;
                    if (s128 > vl || (s128 % d) != 0) return;
                    xp = static_cast<i64>(s128 / d);
                    eff = 2;
                }
                if (xp < 1 || xp > vl) return;

                auto build_suf = [&](std::vector<ChainStep>& out) {
                    out.push_back(ChainStep{r1, av[u_idx], av[v_idx], op1});
                    if (xp == 1) {
                        if (eff == 0) out.push_back(ChainStep{T, d, r1, OP_ADD});
                        else if (eff == 1) out.push_back(ChainStep{T, r1, d, OP_SUB});
                        else out.push_back(ChainStep{T, d, r1, OP_SUB});
                    } else {
                        i64 mid = xp * d;
                        out.push_back(ChainStep{mid, xp, d, OP_MUL});
                        if (eff == 0) out.push_back(ChainStep{T, mid, r1, OP_ADD});
                        else if (eff == 1) out.push_back(ChainStep{T, r1, mid, OP_SUB});
                        else out.push_back(ChainStep{T, mid, r1, OP_SUB});
                    }
                };

                if (xp == 1 || ws.has_v(xp)) {
                    std::vector<ChainStep> raw;
                    build_suf(raw);
                    best.consider_raw(ws, T, vl, budget, raw);
                } else if (best.best_cost > 4 && ws.bloom_may_have_vr1(static_cast<u64>(xp))) {
                    uint32_t xpk = 0;
                    if (ws.find_r1(xp, xpk)) {
                        std::vector<ChainStep> raw;
                        emit_r1_step(ws, xpk, xp, raw);
                        build_suf(raw);
                        best.consider_raw(ws, T, vl, budget, raw);
                    }
                } else if (xp < T / 8 && cong_seeds_added < 24 && 4 < std::min(budget, best.best_cost)) {
                    ++cong_seeds_added;
                    PreSeed ps;
                    ps.val = xp;
                    ps.base_cost = 3;
                    build_suf(ps.suffix);
                    pre_seeds.push_back(std::move(ps));
                }
            };

            const u64 T_u = static_cast<u64>(T);
            for (size_t si = 0; si < sel_divs.size(); ++si) {
                if ((si & 3ULL) == 0 && std::chrono::steady_clock::now() >= pre_deadline) break;
                if (best.best_cost <= 3) break;
                size_t di = sel_divs[si];
                i64 d = vmod.div_vals[di];
                u64 d_u = static_cast<u64>(d);
                uint32_t tm = static_cast<uint32_t>(T_u % d_u);
                uint32_t neg_tm = (tm == 0U) ? 0U : static_cast<uint32_t>(d_u - tm);

                for (size_t ai = 0; ai < a_lim; ++ai) {
                    i64 a = av[ai];
                    uint32_t am = static_cast<uint32_t>(static_cast<u64>(a) % d_u);
                    uint16_t a16 = static_cast<uint16_t>(ai);

                    // a + b
                    uint32_t n_sub = (tm >= am) ? (tm - am) : static_cast<uint32_t>(tm + d_u - am);
                    vmod.for_each_rem(di, n_sub, [&](uint16_t bi) {
                        if (bi < a16 && bi < a_lim) return;
                        i128 r1 = static_cast<i128>(a) + av[bi];
                        if (r1 <= vl) handle_r1_cong(static_cast<i64>(r1), a16, bi, OP_ADD, d, 0);
                    });
                    uint32_t n_add = (neg_tm >= am) ? (neg_tm - am) : static_cast<uint32_t>(neg_tm + d_u - am);
                    vmod.for_each_rem(di, n_add, [&](uint16_t bi) {
                        if (bi < a16 && bi < a_lim) return;
                        i128 r1 = static_cast<i128>(a) + av[bi];
                        if (r1 <= vl) handle_r1_cong(static_cast<i64>(r1), a16, bi, OP_ADD, d, 2);
                    });

                    // |a - b|
                    uint32_t s1 = (am >= tm) ? (am - tm) : static_cast<uint32_t>(am + d_u - tm);
                    vmod.for_each_rem(di, s1, [&](uint16_t bi) {
                        if (bi == a16 || (bi < a16 && bi < a_lim)) return;
                        i64 b = av[bi];
                        if (a > b) handle_r1_cong(a - b, a16, bi, OP_SUB, d, 0);
                        else handle_r1_cong(b - a, bi, a16, OP_SUB, d, 2);
                    });
                    uint32_t s2 = static_cast<uint32_t>((static_cast<u64>(am) + tm) % d_u);
                    vmod.for_each_rem(di, s2, [&](uint16_t bi) {
                        if (bi == a16 || (bi < a16 && bi < a_lim)) return;
                        i64 b = av[bi];
                        if (a > b) handle_r1_cong(a - b, a16, bi, OP_SUB, d, 2);
                        else handle_r1_cong(b - a, bi, a16, OP_SUB, d, 0);
                    });

                    // a * b (handles both gcd(a,d) == 1 AND gcd(a,d) > 1!)
                    if (a >= 2 && static_cast<i128>(a) * 2 <= vl) {
                        u64 g = (am == 0U) ? d_u : fast_ugcd(static_cast<u64>(am), d_u);
                        if ((static_cast<u64>(tm) % g) == 0ULL) {
                            u64 dp = d_u / g;
                            if (dp == 1ULL) {
                                i64 approx_b = T / a;
                                auto it = std::lower_bound(ws.v_sorted.begin(), ws.v_sorted.end(), approx_b);
                                for (int k = 0; k < 2 && it != ws.v_sorted.end(); ++k, ++it) {
                                    i64 b = *it;
                                    if (b >= 2 && static_cast<i128>(a) * b <= vl) {
                                        int bi = ws.find_v(b);
                                        if (bi >= 0) {
                                            handle_r1_cong(a * b, a16, static_cast<uint16_t>(bi), OP_MUL, d, 0);
                                            handle_r1_cong(a * b, a16, static_cast<uint16_t>(bi), OP_MUL, d, 2);
                                        }
                                    }
                                }
                            } else {
                                u64 inv_ap = modinv_u64((static_cast<u64>(am) / g) % dp, dp);
                                if (inv_ap != 0ULL) {
                                    u64 b0_sub = mulmod64(static_cast<u64>(tm) / g, inv_ap, dp);
                                    u64 b0_add = (b0_sub == 0ULL) ? 0ULL : (dp - b0_sub);
                                    if (g <= 16ULL) {
                                        for (u64 k = 0; k < g; ++k) {
                                            uint32_t rsub = static_cast<uint32_t>(b0_sub + k * dp);
                                            vmod.for_each_rem(di, rsub, [&](uint16_t bi) {
                                                if (bi < a16 && bi < a_lim) return;
                                                i64 b = av[bi];
                                                if (b >= 2 && static_cast<i128>(a) * b <= vl) {
                                                    handle_r1_cong(a * b, a16, bi, OP_MUL, d, 0);
                                                }
                                            });
                                            uint32_t radd = static_cast<uint32_t>(b0_add + k * dp);
                                            vmod.for_each_rem(di, radd, [&](uint16_t bi) {
                                                if (bi < a16 && bi < a_lim) return;
                                                i64 b = av[bi];
                                                if (b >= 2 && static_cast<i128>(a) * b <= vl) {
                                                    handle_r1_cong(a * b, a16, bi, OP_MUL, d, 2);
                                                }
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (best.best_cost <= 3 || std::chrono::steady_clock::now() >= deadline) {
        return best.best_chain;
    }

    // ------------------------------------------------------------------------
    // Stage 3: Unrestricted Shifted-Target Factorization (T, T*d, |T +- v|)
    // ------------------------------------------------------------------------
    if (opts.enable_shift_factor && T >= 16 && std::chrono::steady_clock::now() < pre_deadline) {
        struct ShiftTask {
            i64 Y = 0;
            i64 shift_v = 0;  // 0 if unshifted
            i64 div_d = 1;
            uint8_t mode = 0; // 0: T=Y, 1: T=Y+v, 2: T=v-Y, 3: T=Y-v, 4: T=Y/d
        };
        std::vector<ShiftTask> stasks;
        stasks.reserve(static_cast<size_t>(opts.shift_fac_v_lim) * 2 + 8);
        stasks.push_back(ShiftTask{T, 0, 1, 0});
        // Up to 2 small exact-div pre-transforms T * d <= vl
        int d_added = 0;
        for (i64 d : ws.v_sorted) {
            if (d < 2 || d > 12) continue;
            i128 xd = static_cast<i128>(T) * d;
            if (xd > vl) break;
            stasks.push_back(ShiftTask{static_cast<i64>(xd), 0, d, 4});
            if (++d_added >= 2) break;
        }
        // Unrestricted |T +- v| across up to shift_fac_v_lim nodes in V_avail (ANY magnitude <= vl!)
        const size_t v_lim = std::min<size_t>(ws.avail_vals.size(), static_cast<size_t>(opts.shift_fac_v_lim));
        for (size_t i = 0; i < v_lim; ++i) {
            i64 v = ws.avail_vals[i];
            if (T > v) stasks.push_back(ShiftTask{T - v, v, 1, 1});
            else if (v > T) stasks.push_back(ShiftTask{v - T, v, 1, 2});
            if (static_cast<i128>(T) + v <= vl) stasks.push_back(ShiftTask{T + v, v, 1, 3});
        }

        int fac_seeds = 0;
        for (const auto& st : stasks) {
            if (std::chrono::steady_clock::now() >= pre_deadline) break;
            if (st.Y < 16) continue;
            int base_shift_op = (st.mode == 0) ? 0 : 1;
            if (best.best_cost <= 2 + base_shift_op) continue;

            // Fast trial-division pre-filter on large 46..60 bit shifts to avoid burning Rho on random 60-bit primes!
            int rho_lim = (st.mode == 0) ? opts.rho_steps : (opts.rho_steps / 2);
            if (st.mode != 0 && st.Y >= (1LL << 46)) {
                u64 y = static_cast<u64>(st.Y);
                static constexpr u64 QUICK_P[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
                u64 rem = y;
                for (u64 qp : QUICK_P) {
                    while ((rem % qp) == 0ULL) rem /= qp;
                }
                if (rem == y) continue;  // No small factor on huge 46..60 bit shift -> skip slow Rho
                rho_lim = 48;
            }
            const auto& pf = fcache.factor(static_cast<u64>(st.Y), rho_lim);
            if (pf.size() < 2 || pf.size() > 20) continue;

            // Enumerate up to 64 divisors of Y
            std::vector<i64> divs = {1};
            divs.reserve(64);
            for (u64 pr : pf) {
                size_t sz = divs.size();
                for (size_t k = 0; k < sz && divs.size() < 64; ++k) {
                    i128 nv = static_cast<i128>(divs[k]) * pr;
                    if (nv <= st.Y && nv <= vl) divs.push_back(static_cast<i64>(nv));
                }
            }
            std::sort(divs.begin(), divs.end());
            divs.erase(std::unique(divs.begin(), divs.end()), divs.end());

            auto append_shift_op = [&](std::vector<ChainStep>& out) {
                if (st.mode == 1) out.push_back(ChainStep{T, st.Y, st.shift_v, OP_ADD});
                else if (st.mode == 2) out.push_back(ChainStep{T, st.shift_v, st.Y, OP_SUB});
                else if (st.mode == 3) out.push_back(ChainStep{T, st.Y, st.shift_v, OP_SUB});
                else if (st.mode == 4) out.push_back(ChainStep{T, st.Y, st.div_d, OP_DIV});
            };

            for (i64 A : divs) {
                if (A <= 1 || static_cast<i128>(A) * A > st.Y) continue;
                i64 B = st.Y / A;
                if (B <= 1 || static_cast<i128>(A) * B != st.Y) continue;

                // Check A in V/R1 and B in V/R1/R1 op V (and symmetric B in V/R1, A in R1 op V)
                int ca = ws.has_v(A) ? 0 : (ws.contains_r1(A) ? 1 : 9);
                int cb = ws.has_v(B) ? 0 : (ws.contains_r1(B) ? 1 : 9);

                if (ca <= 1 && cb <= 1) {
                    if (ca + cb + 1 + base_shift_op <= std::min(budget, best.best_cost)) {
                        std::vector<ChainStep> raw;
                        uint32_t pk = 0;
                        if (ca == 1 && ws.find_r1(A, pk)) emit_r1_step(ws, pk, A, raw);
                        if (cb == 1 && B != A && ws.find_r1(B, pk)) emit_r1_step(ws, pk, B, raw);
                        raw.push_back(ChainStep{st.Y, A, B, OP_MUL});
                        append_shift_op(raw);
                        best.consider_raw(ws, T, vl, budget, raw);
                    }
                } else if (ca <= 1 && ca + 3 + base_shift_op <= std::min(budget, best.best_cost)) {
                    TwoOpHit h2 = check_2op_on_ws(B, ws, vl);
                    if (h2.found) {
                        std::vector<ChainStep> raw;
                        uint32_t pk = 0;
                        if (ca == 1 && ws.find_r1(A, pk)) emit_r1_step(ws, pk, A, raw);
                        emit_2op_steps(ws, B, h2, raw);
                        raw.push_back(ChainStep{st.Y, A, B, OP_MUL});
                        append_shift_op(raw);
                        best.consider_raw(ws, T, vl, budget, raw);
                    } else if (fac_seeds < 24 && B < T / 4) {
                        ++fac_seeds;
                        PreSeed ps;
                        ps.val = B;
                        ps.base_cost = ca + 1 + base_shift_op;
                        uint32_t pk = 0;
                        if (ca == 1 && ws.find_r1(A, pk)) emit_r1_step(ws, pk, A, ps.suffix);
                        ps.suffix.push_back(ChainStep{st.Y, A, B, OP_MUL});
                        append_shift_op(ps.suffix);
                        pre_seeds.push_back(std::move(ps));
                    }
                } else if (cb <= 1 && cb + 3 + base_shift_op <= std::min(budget, best.best_cost)) {
                    TwoOpHit h2 = check_2op_on_ws(A, ws, vl);
                    if (h2.found) {
                        std::vector<ChainStep> raw;
                        uint32_t pk = 0;
                        if (cb == 1 && ws.find_r1(B, pk)) emit_r1_step(ws, pk, B, raw);
                        emit_2op_steps(ws, A, h2, raw);
                        raw.push_back(ChainStep{st.Y, A, B, OP_MUL});
                        append_shift_op(raw);
                        best.consider_raw(ws, T, vl, budget, raw);
                    } else if (fac_seeds < 24 && A < T / 4) {
                        ++fac_seeds;
                        PreSeed ps;
                        ps.val = A;
                        ps.base_cost = cb + 1 + base_shift_op;
                        uint32_t pk = 0;
                        if (cb == 1 && ws.find_r1(B, pk)) emit_r1_step(ws, pk, B, ps.suffix);
                        ps.suffix.push_back(ChainStep{st.Y, A, B, OP_MUL});
                        append_shift_op(ps.suffix);
                        pre_seeds.push_back(std::move(ps));
                    }
                }
            }
        }
    }

    // Quick M in R1_scan jump scan at root T (catches 4/5-op q*M +- rem where M in R1!)
    if (best.best_cost > 3 && !ws.r1_scan.empty() && std::chrono::steady_clock::now() < pre_deadline) {
        const auto& R1sc = ws.r1_scan;
        auto ub = std::upper_bound(R1sc.begin(), R1sc.end(), T);
        int hi = static_cast<int>(ub - R1sc.begin()) - 1;
        int stride = (hi + 1 > 6000) ? ((hi + 1) / 6000) : 1;
        int m_seeds = 0;
        for (int idx = hi; idx >= 0 && best.best_cost > 3; idx -= stride) {
            i64 M = R1sc[static_cast<size_t>(idx)];
            i64 q = T / M;
            if (q < 2) continue;
            i64 rem = T - q * M;

            auto try_qm = [&](i64 qv, i64 rv, bool is_sub) {
                if (rv == 0) {
                    if (ws.has_v(qv) || qv == 2) {
                        uint32_t mpk = 0;
                        if (ws.find_r1(M, mpk)) {
                            std::vector<ChainStep> raw;
                            emit_r1_step(ws, mpk, M, raw);
                            if (qv == 2 && !ws.has_v(2)) raw.push_back(ChainStep{T, M, M, OP_ADD});
                            else raw.push_back(ChainStep{T, qv, M, OP_MUL});
                            best.consider_raw(ws, T, vl, budget, raw);
                        }
                    }
                    return;
                }
                if (is_sub && static_cast<i128>(T) + rv > vl) return;
                if (!ws.bloom_may_have_vr1(static_cast<u64>(rv))) return;
                int cr = ws.has_v(rv) ? 0 : (ws.contains_r1(rv) ? 1 : 9);
                if (cr > 1) return;
                uint32_t mpk = 0, rpk = 0;
                if (!ws.find_r1(M, mpk)) return;
                if (cr == 1 && !ws.find_r1(rv, rpk)) return;

                auto build_qm = [&](std::vector<ChainStep>& out) {
                    emit_r1_step(ws, mpk, M, out);
                    i64 prod = qv * M;
                    if (qv == 2 && !ws.has_v(2)) out.push_back(ChainStep{prod, M, M, OP_ADD});
                    else out.push_back(ChainStep{prod, qv, M, OP_MUL});
                    if (cr == 1) emit_r1_step(ws, rpk, rv, out);
                    out.push_back(ChainStep{T, prod, rv, is_sub ? OP_SUB : OP_ADD});
                };

                if (qv == 2 || ws.has_v(qv)) {
                    std::vector<ChainStep> raw;
                    build_qm(raw);
                    best.consider_raw(ws, T, vl, budget, raw);
                } else if (ws.bloom_may_have_vr1(static_cast<u64>(qv))) {
                    uint32_t qpk = 0;
                    if (ws.find_r1(qv, qpk)) {
                        std::vector<ChainStep> raw;
                        if (qv != M) emit_r1_step(ws, qpk, qv, raw);
                        build_qm(raw);
                        best.consider_raw(ws, T, vl, budget, raw);
                    }
                } else if (m_seeds < 24 && qv < T / 16 && 3 + cr < std::min(budget, best.best_cost)) {
                    ++m_seeds;
                    PreSeed ps;
                    ps.val = qv;
                    ps.base_cost = 3 + cr;
                    build_qm(ps.suffix);
                    pre_seeds.push_back(std::move(ps));
                }
            };
            try_qm(q, rem, false);
            if (rem > 0) try_qm(q + 1, M - rem, true);
        }
    }

    if (best.best_cost <= 3 || std::chrono::steady_clock::now() >= deadline) {
        return best.best_chain;
    }

    // ------------------------------------------------------------------------
    // Stage 4: Fast Multi-Root Congruence + M-in-R1 + R1*R1 MITM Backward Beam
    // ------------------------------------------------------------------------
    struct BNode {
        i64 val = 0;
        int g = 0;
        double f = 0.0;
        int parent = -1;
        int preseed_idx = -1;
        uint8_t btype = 0;
        // 0:root, 1:preseed, 2:x+v, 3:x-v, 4:v-x, 5:x*v, 6:x/v, 7:v/x, 8:x+x, 9:x*x,
        // 10:x*d+v, 11:v-x*d, 12:x*d-v, 13:x+r1, 14:x-r1, 15:r1-x,
        // 16:x*d+r1, 17:x*d-r1, 18:r1*d+x, 19:r1*d-x,
        // 20:x*r1, 21:x*r1+v, 22:x*r1-v, 23:x*r1+r1b, 24:x*r1-r1b,
        // 25:r1*r1b+x, 26:r1*r1b-x
        i64 aux1 = 0;
        i64 aux2 = 0;
        uint32_t r1_pk = 0;
        uint32_t r1b_pk = 0;
    };

    auto approx_h = [&](i64 x) -> double {
        if (x <= 0) return 0.0;
        if (ws.has_v(x)) return 0.0;
        if (ws.contains_r1(x)) return 1.0;
        if (opts.boot && x <= BootstrapCatalog::MAX_VAL && opts.boot->has(x)) {
            return static_cast<double>(opts.boot->cost_est(x));
        }
        double h = std::max(2.0, static_cast<double>(bitlen64(x)) / 5.6);
        if (!ws.v_sorted.empty()) {
            auto it = std::lower_bound(ws.v_sorted.begin(), ws.v_sorted.end(), x);
            if (it != ws.v_sorted.end()) {
                i64 d = *it - x;
                double c = 1.0 + (ws.has_v(d) ? 0.0 : (ws.contains_r1(d) ? 1.0 : std::max(2.0, static_cast<double>(bitlen64(d)) / 5.4)));
                if (c < h) h = c;
            }
            if (it != ws.v_sorted.begin()) {
                --it;
                i64 d = x - *it;
                double c = 1.0 + (ws.has_v(d) ? 0.0 : (ws.contains_r1(d) ? 1.0 : std::max(2.0, static_cast<double>(bitlen64(d)) / 5.4)));
                if (c < h) h = c;
            }
        }
        return h;
    };

    std::vector<BNode> pool;
    pool.reserve(static_cast<size_t>(opts.beam_w) * 16 + 256);

    auto reconstruct_bnode = [&](int idx, const std::vector<ChainStep>& leaf_prefix) -> std::vector<ChainStep> {
        std::vector<ChainStep> raw = leaf_prefix;
        int cur = idx;
        while (cur >= 0) {
            const BNode& bn = pool[static_cast<size_t>(cur)];
            if (bn.btype == 0) break;
            if (bn.btype == 1) {
                const auto& suf = pre_seeds[static_cast<size_t>(bn.preseed_idx)].suffix;
                raw.insert(raw.end(), suf.begin(), suf.end());
                break;
            }
            i64 pval = pool[static_cast<size_t>(bn.parent)].val;
            i64 x = bn.val;
            switch (bn.btype) {
                case 2: raw.push_back(ChainStep{pval, x, bn.aux1, OP_ADD}); break;
                case 3: raw.push_back(ChainStep{pval, x, bn.aux1, OP_SUB}); break;
                case 4: raw.push_back(ChainStep{pval, bn.aux1, x, OP_SUB}); break;
                case 5: raw.push_back(ChainStep{pval, x, bn.aux1, OP_MUL}); break;
                case 6: raw.push_back(ChainStep{pval, x, bn.aux1, OP_DIV}); break;
                case 7: raw.push_back(ChainStep{pval, bn.aux1, x, OP_DIV}); break;
                case 8: raw.push_back(ChainStep{pval, x, x, OP_ADD}); break;
                case 9: raw.push_back(ChainStep{pval, x, x, OP_MUL}); break;
                case 10: {
                    i64 mid = x * bn.aux1;
                    raw.push_back(ChainStep{mid, x, bn.aux1, OP_MUL});
                    raw.push_back(ChainStep{pval, mid, bn.aux2, OP_ADD});
                    break;
                }
                case 11: {
                    i64 mid = x * bn.aux1;
                    raw.push_back(ChainStep{mid, x, bn.aux1, OP_MUL});
                    raw.push_back(ChainStep{pval, bn.aux2, mid, OP_SUB});
                    break;
                }
                case 12: {
                    i64 mid = x * bn.aux1;
                    raw.push_back(ChainStep{mid, x, bn.aux1, OP_MUL});
                    raw.push_back(ChainStep{pval, mid, bn.aux2, OP_SUB});
                    break;
                }
                case 13:
                    emit_r1_step(ws, bn.r1_pk, bn.aux1, raw);
                    raw.push_back(ChainStep{pval, x, bn.aux1, OP_ADD});
                    break;
                case 14:
                    emit_r1_step(ws, bn.r1_pk, bn.aux1, raw);
                    raw.push_back(ChainStep{pval, x, bn.aux1, OP_SUB});
                    break;
                case 15:
                    emit_r1_step(ws, bn.r1_pk, bn.aux1, raw);
                    raw.push_back(ChainStep{pval, bn.aux1, x, OP_SUB});
                    break;
                case 16: {
                    emit_r1_step(ws, bn.r1_pk, bn.aux2, raw);
                    i64 mid = x * bn.aux1;
                    raw.push_back(ChainStep{mid, x, bn.aux1, OP_MUL});
                    raw.push_back(ChainStep{pval, mid, bn.aux2, OP_ADD});
                    break;
                }
                case 17: {
                    emit_r1_step(ws, bn.r1_pk, bn.aux2, raw);
                    i64 mid = x * bn.aux1;
                    raw.push_back(ChainStep{mid, x, bn.aux1, OP_MUL});
                    raw.push_back(ChainStep{pval, mid, bn.aux2, OP_SUB});
                    break;
                }
                case 18: {
                    emit_r1_step(ws, bn.r1_pk, bn.aux2, raw);
                    i64 mid = bn.aux2 * bn.aux1;
                    raw.push_back(ChainStep{mid, bn.aux2, bn.aux1, OP_MUL});
                    raw.push_back(ChainStep{pval, mid, x, OP_ADD});
                    break;
                }
                case 19: {
                    emit_r1_step(ws, bn.r1_pk, bn.aux2, raw);
                    i64 mid = bn.aux2 * bn.aux1;
                    raw.push_back(ChainStep{mid, bn.aux2, bn.aux1, OP_MUL});
                    raw.push_back(ChainStep{pval, mid, x, OP_SUB});
                    break;
                }
                case 20:
                    emit_r1_step(ws, bn.r1_pk, bn.aux1, raw);
                    raw.push_back(ChainStep{pval, x, bn.aux1, OP_MUL});
                    break;
                case 21: {
                    emit_r1_step(ws, bn.r1_pk, bn.aux1, raw);
                    i64 mid = x * bn.aux1;
                    raw.push_back(ChainStep{mid, x, bn.aux1, OP_MUL});
                    raw.push_back(ChainStep{pval, mid, bn.aux2, OP_ADD});
                    break;
                }
                case 22: {
                    emit_r1_step(ws, bn.r1_pk, bn.aux1, raw);
                    i64 mid = x * bn.aux1;
                    raw.push_back(ChainStep{mid, x, bn.aux1, OP_MUL});
                    raw.push_back(ChainStep{pval, mid, bn.aux2, OP_SUB});
                    break;
                }
                case 23: {
                    emit_r1_step(ws, bn.r1_pk, bn.aux1, raw);
                    emit_r1_step(ws, bn.r1b_pk, bn.aux2, raw);
                    i64 mid = x * bn.aux1;
                    raw.push_back(ChainStep{mid, x, bn.aux1, OP_MUL});
                    raw.push_back(ChainStep{pval, mid, bn.aux2, OP_ADD});
                    break;
                }
                case 24: {
                    emit_r1_step(ws, bn.r1_pk, bn.aux1, raw);
                    emit_r1_step(ws, bn.r1b_pk, bn.aux2, raw);
                    i64 mid = x * bn.aux1;
                    raw.push_back(ChainStep{mid, x, bn.aux1, OP_MUL});
                    raw.push_back(ChainStep{pval, mid, bn.aux2, OP_SUB});
                    break;
                }
                case 25: {
                    emit_r1_step(ws, bn.r1_pk, bn.aux1, raw);
                    emit_r1_step(ws, bn.r1b_pk, bn.aux2, raw);
                    i64 mid = bn.aux1 * bn.aux2;
                    raw.push_back(ChainStep{mid, bn.aux1, bn.aux2, OP_MUL});
                    raw.push_back(ChainStep{pval, mid, x, OP_ADD});
                    break;
                }
                case 26: {
                    emit_r1_step(ws, bn.r1_pk, bn.aux1, raw);
                    emit_r1_step(ws, bn.r1b_pk, bn.aux2, raw);
                    i64 mid = bn.aux1 * bn.aux2;
                    raw.push_back(ChainStep{mid, bn.aux1, bn.aux2, OP_MUL});
                    raw.push_back(ChainStep{pval, mid, x, OP_SUB});
                    break;
                }
                default: break;
            }
            cur = bn.parent;
        }
        return raw;
    };

    const int max_g = std::min(budget, 20);
    std::vector<std::vector<int>> layers(static_cast<size_t>(max_g + 1));
    std::unordered_map<i64, int> best_g_seen;
    best_g_seen.reserve(static_cast<size_t>(opts.beam_w) * 16 + 256);

    auto push_node = [&](const BNode& bn) {
        if (bn.val < 1 || bn.val > vl || bn.g >= std::min(budget, best.best_cost) || bn.g > max_g) return;
        auto it = best_g_seen.find(bn.val);
        if (it != best_g_seen.end() && it->second <= bn.g) return;
        best_g_seen[bn.val] = bn.g;

        int id = static_cast<int>(pool.size());
        pool.push_back(bn);

        // O(1) instant leaf completion check ONLY (V, R1, Bootstrap) — keep push_node ~10 ns!
        if (ws.has_v(bn.val)) {
            best.consider_raw(ws, T, vl, budget, reconstruct_bnode(id, {}));
            return;
        }
        if (bn.g + 1 <= std::min(budget, best.best_cost) && ws.bloom_may_have_vr1(static_cast<u64>(bn.val))) {
            uint32_t pk = 0;
            if (ws.find_r1(bn.val, pk)) {
                std::vector<ChainStep> pref;
                emit_r1_step(ws, pk, bn.val, pref);
                best.consider_raw(ws, T, vl, budget, reconstruct_bnode(id, pref));
                return;
            }
        }
        if (opts.boot && bn.val <= BootstrapCatalog::MAX_VAL && opts.boot->has(bn.val) &&
            bn.g + opts.boot->cost_est(bn.val) <= std::min(budget, best.best_cost)) {
            std::vector<ChainStep> pref;
            if (opts.boot->extract_recipe(bn.val, pref)) {
                best.consider_raw(ws, T, vl, budget, reconstruct_bnode(id, pref));
            }
        }
        layers[static_cast<size_t>(bn.g)].push_back(id);
    };

    // Pre-select log-stratified medium/large M in R1 across 7 bit-length bands (or ALL R1 when <= 1600!)
    std::vector<i64> r1_moduli;
    if (!ws.r1_sorted.empty()) {
        if (ws.r1_sorted.size() <= 1600) {
            auto lo_it = std::lower_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), 16LL);
            auto hi_it = std::upper_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), T / 2);
            if (hi_it > lo_it) r1_moduli.assign(lo_it, hi_it);
        } else {
            static constexpr i64 BANDS[8] = {16LL, 256LL, 4096LL, 65536LL, 1048576LL, 16777216LL, 268435456LL, 4294967296LL};
            static constexpr size_t QUOTA[7] = {80, 110, 140, 140, 120, 96, 80};
            r1_moduli.reserve(800);
            for (int b = 0; b < 7; ++b) {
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
    }

    // Seed root T + exact-div roots T*d + pre_seeds
    push_node(BNode{T, 0, approx_h(T), -1, -1, 0, 0, 0, 0, 0});
    int root_idx = 0;
    int div_roots = 0;
    for (i64 d : ws.v_sorted) {
        if (d < 2 || d > 32) continue;
        i128 xd = static_cast<i128>(T) * d;
        if (xd > vl) break;
        i64 xv = static_cast<i64>(xd);
        push_node(BNode{xv, 1, 1.0 + approx_h(xv), root_idx, -1, 6, d, 0, 0, 0});
        if (++div_roots >= 4) break;
    }
    std::sort(pre_seeds.begin(), pre_seeds.end(), [&](const PreSeed& a, const PreSeed& b) {
        return (static_cast<double>(a.base_cost) + approx_h(a.val)) <
               (static_cast<double>(b.base_cost) + approx_h(b.val));
    });
    for (size_t i = 0; i < pre_seeds.size() && i < 48; ++i) {
        const auto& ps = pre_seeds[i];
        push_node(BNode{ps.val, ps.base_cost, static_cast<double>(ps.base_cost) + approx_h(ps.val),
                        -1, static_cast<int>(i), 1, 0, 0, 0, 0});
    }

    for (int g = 0; g < max_g && g + 1 < std::min(budget, best.best_cost); ++g) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        auto& cur_layer = layers[static_cast<size_t>(g)];
        if (cur_layer.empty()) continue;

        if (static_cast<int>(cur_layer.size()) > opts.beam_w) {
            std::vector<int> kept;
            kept.reserve(static_cast<size_t>(opts.beam_w));
            std::unordered_set<int> used_ids;
            used_ids.reserve(static_cast<size_t>(opts.beam_w) * 2);

            int q_f = (opts.beam_w * 70) / 100;
            int q_s = (opts.beam_w * 20) / 100;
            std::sort(cur_layer.begin(), cur_layer.end(), [&](int a, int b) {
                if (pool[a].f != pool[b].f) return pool[a].f < pool[b].f;
                return pool[a].val < pool[b].val;
            });
            for (int id : cur_layer) {
                if (static_cast<int>(kept.size()) >= q_f) break;
                if (used_ids.insert(id).second) kept.push_back(id);
            }
            std::sort(cur_layer.begin(), cur_layer.end(), [&](int a, int b) {
                return pool[a].val < pool[b].val;
            });
            int added_s = 0;
            for (int id : cur_layer) {
                if (added_s >= q_s || static_cast<int>(kept.size()) >= opts.beam_w) break;
                if (used_ids.insert(id).second) { kept.push_back(id); ++added_s; }
            }
            std::array<int, 64> bcnt{};
            for (int id : cur_layer) {
                if (static_cast<int>(kept.size()) >= opts.beam_w) break;
                int b = bitlen64(pool[id].val);
                if (b < 64 && bcnt[b] < 3 && used_ids.insert(id).second) {
                    kept.push_back(id);
                    ++bcnt[b];
                }
            }
            cur_layer = std::move(kept);
        }

        const size_t nv = ws.avail_vals.size();
        // Run 2-op (R1 op V) & 3-op (R1 op R1) leaf probes ONLY on pruned layer survivors!
        for (size_t li = 0; li < cur_layer.size(); ++li) {
            if ((li & 31ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
            if (g + 2 > std::min(budget, best.best_cost)) break;
            int pid = cur_layer[li];
            i64 x = pool[static_cast<size_t>(pid)].val;
            if (li < 140) {
                TwoOpHit h2 = check_2op_on_ws(x, ws, vl);
                if (h2.found) {
                    std::vector<ChainStep> pref;
                    emit_2op_steps(ws, x, h2, pref);
                    best.consider_raw(ws, T, vl, budget, reconstruct_bnode(pid, pref));
                }
            }
            if (li < 16 && g + 3 < std::min(budget, best.best_cost) && x < (1LL << 46)) {
                std::vector<ChainStep> pref3;
                if (check_3op_leaf_fast(x, ws, vl, fcache, pref3)) {
                    best.consider_raw(ws, T, vl, budget, reconstruct_bnode(pid, pref3));
                }
            }
        }

        for (size_t li = 0; li < cur_layer.size(); ++li) {
            if ((li & 31ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
            if (g + 1 >= std::min(budget, best.best_cost)) break;
            int pid = cur_layer[li];
            i64 x = pool[static_cast<size_t>(pid)].val;

            // 1. Self-ops: x/2, isqrt(x)
            if ((x & 1LL) == 0 && x >= 2) {
                i64 h = x / 2;
                push_node(BNode{h, g + 1, static_cast<double>(g + 1) + approx_h(h), pid, -1, 8, 0, 0, 0, 0});
            }
            if (x >= 4) {
                i64 sq = exact_isqrt(x);
                if (sq > 1 && static_cast<i128>(sq) * sq == x) {
                    push_node(BNode{sq, g + 1, static_cast<double>(g + 1) + approx_h(sq), pid, -1, 9, 0, 0, 0, 0});
                }
            }

            // 2. Direct V_avail neighbors + small parity shifts
            if (!ws.v_sorted.empty()) {
                auto it = std::lower_bound(ws.v_sorted.begin(), ws.v_sorted.end(), x);
                auto try_v_addsub = [&](i64 v) {
                    if (x > v) push_node(BNode{x - v, g + 1, static_cast<double>(g + 1) + approx_h(x - v), pid, -1, 2, v, 0, 0, 0});
                    else if (v > x) push_node(BNode{v - x, g + 1, static_cast<double>(g + 1) + approx_h(v - x), pid, -1, 4, v, 0, 0, 0});
                    if (static_cast<i128>(x) + v <= vl) {
                        i64 xv = x + v;
                        if (xv <= x * 2) push_node(BNode{xv, g + 1, static_cast<double>(g + 1) + approx_h(xv), pid, -1, 3, v, 0, 0, 0});
                    }
                };
                if (it != ws.v_sorted.end()) {
                    try_v_addsub(*it);
                    if (it + 1 != ws.v_sorted.end()) try_v_addsub(*(it + 1));
                }
                if (it != ws.v_sorted.begin()) {
                    --it;
                    try_v_addsub(*it);
                    if (it != ws.v_sorted.begin()) try_v_addsub(*(it - 1));
                }
                for (size_t i = 0; i < ws.v_sorted.size() && ws.v_sorted[i] <= 256 && i < 14; ++i) {
                    i64 sv = ws.v_sorted[i];
                    if (sv < x && (((x - sv) & 1LL) == 0 || sv <= 16)) try_v_addsub(sv);
                }
            }

            // 3. All V_avail exact divisors + q*u +- rem (rem in R1 at g+3, or q in R1 -> rem at g+3!)
            for (size_t i = 0; i < nv; ++i) {
                i64 u = ws.avail_vals[i];
                if (u < 2) continue;
                if ((x % u) == 0 && x > u) {
                    i64 q = x / u;
                    push_node(BNode{q, g + 1, static_cast<double>(g + 1) + approx_h(q), pid, -1, 5, u, 0, 0, 0});
                } else if (u > x && (u % x) == 0) {
                    i64 q = u / x;
                    push_node(BNode{q, g + 1, static_cast<double>(g + 1) + approx_h(q), pid, -1, 7, u, 0, 0, 0});
                } else if (u < x && li < 64 && g + 3 < std::min(budget, best.best_cost)) {
                    i64 q0 = x / u;
                    i64 r0 = x - q0 * u;
                    uint32_t pk = 0;
                    if (r0 > 0) {
                        if (ws.find_r1(r0, pk)) {
                            push_node(BNode{q0, g + 3, static_cast<double>(g + 3) + approx_h(q0), pid, -1, 16, u, r0, pk, 0});
                        }
                        if (r0 < x / 2 && ws.find_r1(q0, pk)) {
                            push_node(BNode{r0, g + 3, static_cast<double>(g + 3) + approx_h(r0), pid, -1, 18, u, q0, pk, 0});
                        }
                        i64 q1 = q0 + 1;
                        i64 r1_rem = u - r0;
                        if (static_cast<i128>(q1) * u <= vl) {
                            if (ws.find_r1(r1_rem, pk)) {
                                push_node(BNode{q1, g + 3, static_cast<double>(g + 3) + approx_h(q1), pid, -1, 17, u, r1_rem, pk, 0});
                            }
                            if (r1_rem < x / 2 && ws.find_r1(q1, pk)) {
                                push_node(BNode{r1_rem, g + 3, static_cast<double>(g + 3) + approx_h(r1_rem), pid, -1, 19, u, q1, pk, 0});
                            }
                        }
                    }
                }
                if (li < 24 && g <= 3 && u <= 16 && static_cast<i128>(x) * u <= vl) {
                    i64 xu = x * u;
                    push_node(BNode{xu, g + 1, static_cast<double>(g + 1) + approx_h(xu) + 0.3, pid, -1, 6, u, 0, 0, 0});
                }
            }

            // 4. Unrestricted 2-op V_mod[d] Congruence inside beam! (g + 2, top 64 nodes per layer)
            if (li < 64 && g + 2 < std::min(budget, best.best_cost) && !vmod.div_vals.empty()) {
                const size_t d_lim = (li < 24) ? vmod.div_vals.size() : std::min<size_t>(vmod.div_vals.size(), 48);
                for (size_t di = 0; di < d_lim; ++di) {
                    i64 d = vmod.div_vals[di];
                    if (d < 2 || d > x) continue;
                    uint32_t xm = static_cast<uint32_t>(static_cast<u64>(x) % static_cast<u64>(d));
                    uint32_t neg_xm = (xm == 0U) ? 0U : static_cast<uint32_t>(static_cast<u64>(d) - xm);

                    vmod.for_each_rem(di, xm, [&](uint16_t vi) {
                        i64 v = ws.avail_vals[vi];
                        if (x > v) {
                            i64 xp = (x - v) / d;
                            if (xp >= 1 && xp < x) {
                                push_node(BNode{xp, g + 2, static_cast<double>(g + 2) + approx_h(xp), pid, -1, 10, d, v, 0, 0});
                            }
                        } else if (v > x) {
                            i64 xp = (v - x) / d;
                            if (xp >= 1 && xp < x) {
                                push_node(BNode{xp, g + 2, static_cast<double>(g + 2) + approx_h(xp), pid, -1, 11, d, v, 0, 0});
                            }
                        }
                    });
                    vmod.for_each_rem(di, neg_xm, [&](uint16_t vi) {
                        i64 v = ws.avail_vals[vi];
                        i128 s = static_cast<i128>(x) + v;
                        if (s <= vl) {
                            i64 xp = static_cast<i64>(s / d);
                            if (xp >= 1 && xp < x) {
                                push_node(BNode{xp, g + 2, static_cast<double>(g + 2) + approx_h(xp), pid, -1, 12, d, v, 0, 0});
                            }
                        }
                    });
                }
            }

            // 5. Unified M-in-R1 Residue Jumps (top 12 frontier nodes -> shrinks 60-bit by 20-28 bits/step!)
            if (li < 12 && x > 256 && g + 3 < std::min(budget, best.best_cost) && !r1_moduli.empty()) {
                for (i64 M : r1_moduli) {
                    if (M >= x) break;
                    i64 q0 = x / M;
                    if (q0 < 2) continue;
                    i64 r0 = x - q0 * M;
                    uint32_t mpk = 0, rpk = 0;
                    if (r0 == 0) {
                        if (ws.find_r1(M, mpk)) {
                            push_node(BNode{q0, g + 2, static_cast<double>(g + 2) + approx_h(q0), pid, -1, 20, M, 0, mpk, 0});
                        }
                        continue;
                    }
                    if (ws.has_v(r0)) {
                        if (ws.find_r1(M, mpk)) {
                            push_node(BNode{q0, g + 3, static_cast<double>(g + 3) + approx_h(q0), pid, -1, 21, M, r0, mpk, 0});
                        }
                    } else if (g + 4 < std::min(budget, best.best_cost) && ws.find_r1(r0, rpk) && ws.find_r1(M, mpk)) {
                        push_node(BNode{q0, g + 4, static_cast<double>(g + 4) + approx_h(q0), pid, -1, 23, M, r0, mpk, rpk});
                    }
                    i64 q1 = q0 + 1;
                    i64 r1_rem = M - r0;
                    if (static_cast<i128>(q1) * M <= vl) {
                        if (ws.has_v(r1_rem)) {
                            if (ws.find_r1(M, mpk)) {
                                push_node(BNode{q1, g + 3, static_cast<double>(g + 3) + approx_h(q1), pid, -1, 22, M, r1_rem, mpk, 0});
                            }
                        } else if (g + 4 < std::min(budget, best.best_cost) && ws.find_r1(r1_rem, rpk) && ws.find_r1(M, mpk)) {
                            push_node(BNode{q1, g + 4, static_cast<double>(g + 4) + approx_h(q1), pid, -1, 24, M, r1_rem, mpk, rpk});
                        }
                    }
                }
            }

            // 6. 60-bit Symmetric R1 * R1 +/- rem MITM Jump around isqrt(x) (top 8 frontier nodes!)
            if (li < 8 && x >= (1LL << 24) && g + 4 < std::min(budget, best.best_cost) && !ws.r1_sorted.empty()) {
                i64 rt = exact_isqrt(x);
                auto it = std::lower_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), rt);
                auto check_m = [&](i64 M) {
                    if (M < 16 || M >= x) return;
                    i64 q = (x + M / 2) / M;
                    if (q < 2) return;
                    i128 prod = static_cast<i128>(q) * M;
                    if (prod > vl) return;
                    i64 rem = static_cast<i64>(prod > x ? (prod - x) : (x - prod));
                    if (rem == 0) {
                        uint32_t mpk = 0;
                        if (ws.find_r1(M, mpk)) {
                            push_node(BNode{q, g + 2, static_cast<double>(g + 2) + approx_h(q), pid, -1, 20, M, 0, mpk, 0});
                        }
                        return;
                    }
                    if (rem >= x / 64) return;
                    uint32_t mpk = 0, qpk = 0;
                    if (ws.has_v(q)) {
                        if (ws.find_r1(M, mpk)) {
                            uint8_t bt = (prod < x) ? 18 : 19;
                            push_node(BNode{rem, g + 3, static_cast<double>(g + 3) + approx_h(rem), pid, -1, bt, q, M, mpk, 0});
                        }
                    } else if (ws.find_r1(q, qpk) && ws.find_r1(M, mpk)) {
                        uint8_t bt = (prod < x) ? 25 : 26;
                        push_node(BNode{rem, g + 4, static_cast<double>(g + 4) + approx_h(rem), pid, -1, bt, M, q, mpk, qpk});
                    }
                };
                auto jt = it;
                for (int k = 0; k < 36 && jt != ws.r1_sorted.end(); ++k, ++jt) check_m(*jt);
                jt = it;
                for (int k = 0; k < 36 && jt != ws.r1_sorted.begin(); ++k) { --jt; check_m(*jt); }
            }

            // 7. Closest R1 neighbors (g + 2) for top 40 nodes
            if (li < 40 && g + 2 < std::min(budget, best.best_cost) && !ws.r1_sorted.empty()) {
                auto it = std::lower_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), x);
                auto try_r1_nb = [&](i64 r1) {
                    if (r1 == x) return;
                    uint32_t pk = 0;
                    if (!ws.find_r1(r1, pk)) return;
                    if (x > r1) {
                        i64 d = x - r1;
                        if (d < x / 2) push_node(BNode{d, g + 2, static_cast<double>(g + 2) + approx_h(d), pid, -1, 13, r1, 0, pk, 0});
                    } else {
                        i64 d = r1 - x;
                        if (d < x / 2) push_node(BNode{d, g + 2, static_cast<double>(g + 2) + approx_h(d), pid, -1, 15, r1, 0, pk, 0});
                    }
                };
                if (it != ws.r1_sorted.end()) {
                    try_r1_nb(*it);
                    if (it + 1 != ws.r1_sorted.end()) try_r1_nb(*(it + 1));
                }
                if (it != ws.r1_sorted.begin()) {
                    --it;
                    try_r1_nb(*it);
                    if (it != ws.r1_sorted.begin()) try_r1_nb(*(it - 1));
                }
            }
        }
    }

    if (best.best_chain.empty()) {
        auto fb = build_fallback_chain(T, ws, vl);
        std::vector<ChainStep> clean;
        int c = finalize_chain(ws, T, vl, fb, clean);
        if (c < INF_INT) return clean;
    }
    return best.best_chain;
}

// Fast V-wide estimator for greedy-cheapest-next ordering
static double fast_est_target_cost(i64 T, const FreshWorkspace& ws, i64 vl,
                                   const BootstrapCatalog& boot) {
    if (ws.has_v(T)) return 0.0;
    if (ws.contains_r1(T)) return 1.0;
    if (check_2op_on_ws(T, ws, vl).found) return 2.0;

    double best = std::max(3.0, static_cast<double>(bitlen64(T)) / 5.5);
    if (T <= BootstrapCatalog::MAX_VAL && boot.has(T)) {
        best = std::min(best, static_cast<double>(boot.cost_est(T)));
    }
    auto approx_d = [&](i64 d) -> double {
        if (d <= 0) return 0.0;
        if (ws.has_v(d)) return 0.0;
        if (ws.contains_r1(d)) return 1.0;
        if (d <= BootstrapCatalog::MAX_VAL && boot.has(d)) return static_cast<double>(boot.cost_est(d));
        return std::max(2.0, static_cast<double>(bitlen64(d)) / 5.2);
    };

    if (!ws.v_sorted.empty()) {
        auto it = std::lower_bound(ws.v_sorted.begin(), ws.v_sorted.end(), T);
        if (it != ws.v_sorted.end()) best = std::min(best, 1.0 + approx_d(*it - T));
        if (it != ws.v_sorted.begin()) {
            --it;
            best = std::min(best, 1.0 + approx_d(T - *it));
        }
    }
    for (i64 u : ws.avail_vals) {
        if (u < 2) continue;
        if (u < T) {
            i64 q = (T + u / 2) / u;
            if (q >= 2 && static_cast<i128>(q) * u <= vl) {
                i64 rem = std::abs(T - q * u);
                double c = approx_d(q) + 1.0 + (rem == 0 ? 0.0 : (1.0 + approx_d(rem)));
                if (c < best) best = c;
            }
        } else if (u > T && (u % T) == 0) {
            double c = approx_d(u / T) + 1.0;
            if (c < best) best = c;
        }
    }
    return best;
}

// ============================================================================
// 7. Component 4: Multi-Trajectory Beam Constructor + Built-In Prefix Wash
// ============================================================================

struct PartialDagState {
    std::vector<DagNode> dag;
    std::unordered_map<i64, uint16_t> val_to_node;
    std::vector<uint16_t> active_ids;  // used when live_cap > 0
    u64 covered_mask = 0;
    u64 val_hash = 0;
    double score = 0.0;

    bool has_val(i64 v) const { return val_to_node.find(v) != val_to_node.end(); }

    void init(const Puzzle& p, const std::vector<i64>& targets) {
        dag.clear();
        val_to_node.clear();
        active_ids.clear();
        covered_mask = 0;
        val_hash = 0;
        for (size_t i = 0; i < p.starting_values.size(); ++i) {
            i64 v = p.starting_values[i];
            dag.push_back(DagNode{static_cast<uint64_t>(v), 0, 0, OP_INPUT});
            if (!val_to_node.count(v)) {
                val_to_node[v] = static_cast<uint16_t>(i);
                active_ids.push_back(static_cast<uint16_t>(i));
                val_hash ^= splitmix64(static_cast<u64>(v));
            }
            auto it = std::lower_bound(targets.begin(), targets.end(), v);
            if (it != targets.end() && *it == v) {
                size_t k = static_cast<size_t>(it - targets.begin());
                if (k < 64) covered_mask |= (1ULL << k);
            }
        }
    }

    bool apply_chain(const std::vector<ChainStep>& chain, const std::vector<i64>& targets,
                     i64 vl, int live_cap = 0, int n_sv = 0,
                     const std::vector<HiddenHub>* hubs = nullptr) {
        const int NT = static_cast<int>(targets.size());
        const u64 all_m = (NT >= 64) ? ~0ULL : ((1ULL << NT) - 1ULL);
        for (size_t ci = 0; ci < chain.size(); ++ci) {
            const auto& cs = chain[ci];
            if (has_val(cs.val)) continue;
            auto it1 = val_to_node.find(cs.p1_val);
            auto it2 = val_to_node.find(cs.p2_val);
            if (it1 == val_to_node.end() || it2 == val_to_node.end()) return false;
            i64 chk = 0;
            if (!eval_op_safe(cs.op, cs.p1_val, cs.p2_val, vl, chk) || chk != cs.val) return false;
            uint16_t n1 = it1->second, n2 = it2->second;
            uint16_t nid = static_cast<uint16_t>(dag.size());
            dag.push_back(DagNode{static_cast<uint64_t>(cs.val), n1, n2, cs.op});

            auto tit = std::lower_bound(targets.begin(), targets.end(), cs.val);
            bool is_t = (tit != targets.end() && *tit == cs.val);
            if (is_t) {
                size_t k = static_cast<size_t>(tit - targets.begin());
                if (k < 64) covered_mask |= (1ULL << k);
            }

            if (live_cap > 0) {
                const u64 uncov_m = all_m & ~covered_mask;
                // Check if cs.val is pinned by a later step in this chain
                bool cs_pinned = false;
                for (size_t cj = ci + 1; cj < chain.size(); ++cj) {
                    if (chain[cj].p1_val == cs.val || chain[cj].p2_val == cs.val) { cs_pinned = true; break; }
                }
                // Leaf-bypass: large finished target not near any uncovered target skips active set!
                bool skip_act = false;
                if (static_cast<int>(active_ids.size()) >= live_cap && is_t && !cs_pinned && cs.val > (1LL << 22)) {
                    bool near_u = false;
                    for (int k = 0; k < NT; ++k) {
                        if (k < 64 && (covered_mask & (1ULL << k))) continue;
                        i64 T = targets[k];
                        i64 diff = (T > cs.val) ? (T - cs.val) : (cs.val - T);
                        if (diff <= std::max<i64>(4096, T / 24)) { near_u = true; break; }
                    }
                    if (!near_u) skip_act = true;
                }

                if (!skip_act) {
                    if (static_cast<int>(active_ids.size()) >= live_cap) {
                        // Smart bit-stratified + hub/target-aware eviction (keeps dense R1 across 1..60 bits!)
                        std::array<int, 64> bocc{};
                        for (uint16_t aid : active_ids) {
                            int b = bitlen64(static_cast<i64>(dag[aid].val));
                            if (b < 64) ++bocc[b];
                        }
                        int best_pos = -1;
                        double worst_u = 1e30;
                        for (size_t pos = 0; pos < active_ids.size(); ++pos) {
                            uint16_t aid = active_ids[pos];
                            if (static_cast<int>(aid) < n_sv) continue;
                            i64 av = static_cast<i64>(dag[aid].val);
                            bool pinned = false;
                            for (size_t cj = ci + 1; cj < chain.size(); ++cj) {
                                if (chain[cj].p1_val == av || chain[cj].p2_val == av) { pinned = true; break; }
                            }
                            if (pinned) continue;

                            double u = 0.0;
                            if (av == 1 || av == 2) u += 95.0;
                            else if (av <= 64) u += 44.0;
                            else if (av <= 4096) u += 34.0;
                            else if (av <= (1LL << 22)) u += 24.0;
                            else if (av <= (1LL << 32)) u += 14.0;

                            int b = bitlen64(av);
                            if (b < 64) {
                                if (bocc[b] <= 1) u += 28.0;
                                else if (bocc[b] == 2) u += 12.0;
                                else if (bocc[b] >= 5) u -= 8.0;
                            }

                            if (hubs) {
                                for (const auto& hh : *hubs) {
                                    if (hh.hub_val == av && __builtin_popcountll(hh.mask & uncov_m) >= 2) {
                                        u += 60.0;
                                        break;
                                    }
                                }
                            }

                            bool near_u = false;
                            for (int k = 0; k < NT; ++k) {
                                if (k < 64 && (covered_mask & (1ULL << k))) continue;
                                i64 T = targets[k];
                                i64 diff = (T > av) ? (T - av) : (av - T);
                                if (diff <= std::max<i64>(4096, T / 24)) { u += 32.0; near_u = true; break; }
                            }
                            bool is_av_t = std::binary_search(targets.begin(), targets.end(), av);
                            if (is_av_t && !near_u && av > (1LL << 22)) u -= 38.0;
                            u += static_cast<double>(aid) * 0.006;

                            if (u < worst_u) { worst_u = u; best_pos = static_cast<int>(pos); }
                        }
                        if (best_pos >= 0) {
                            i64 vic_v = static_cast<i64>(dag[active_ids[best_pos]].val);
                            val_to_node.erase(vic_v);
                            active_ids[best_pos] = active_ids.back();
                            active_ids.pop_back();
                        }
                    }
                    active_ids.push_back(nid);
                    val_to_node[cs.val] = nid;
                    val_hash ^= splitmix64(static_cast<u64>(cs.val));
                }
            } else {
                active_ids.push_back(nid);
                val_to_node[cs.val] = nid;
                val_hash ^= splitmix64(static_cast<u64>(cs.val));
            }
        }
        return true;
    }
};

// Materialize minimal bootstrap seed (<= 8 ops) into state; unused constants get stripped by DCE!
static void apply_bootstrap_seed(PartialDagState& st, const Puzzle& p, const std::vector<i64>& targets,
                                 const BootstrapCatalog& boot, int seed_mode) {
    if (seed_mode == 0) {
        // Minimal: just {1} (<= 1 op)
        std::vector<ChainStep> rec;
        if (!st.has_val(1) && boot.extract_recipe(1, rec)) {
            st.apply_chain(rec, targets, p.value_limit);
        }
        return;
    }
    int ops_added = 0;
    if (seed_mode == 1) {
        // Small powers + log-scale ladder (<= 7 ops total, all unused stripped by DCE!)
        std::vector<i64> want = {1, 2, 4, 8, 16};
        for (i64 c : want) {
            if (c > p.value_limit || st.has_val(c)) continue;
            std::vector<ChainStep> rec;
            if (boot.extract_recipe(c, rec) && ops_added + static_cast<int>(rec.size()) <= 5) {
                size_t before = st.dag.size();
                st.apply_chain(rec, targets, p.value_limit);
                ops_added += static_cast<int>(st.dag.size() - before);
            }
        }
        // For >= 36-bit puzzles, add 2-3 squarings from max starting_value up to isqrt(max_T)
        if (!targets.empty() && bitlen64(targets.back()) >= 36) {
            i64 sq_lim = exact_isqrt(targets.back());
            i64 cur = 0;
            for (i64 s : p.starting_values) if (s > cur) cur = s;
            if (cur < 16 && st.has_val(16)) cur = 16;
            while (ops_added < 8 && cur >= 4 && cur < sq_lim) {
                i128 sq = static_cast<i128>(cur) * cur;
                if (sq > p.value_limit || sq > static_cast<i128>(targets.back())) break;
                i64 nv = static_cast<i64>(sq);
                if (!st.has_val(nv)) {
                    st.apply_chain({ChainStep{nv, cur, cur, OP_MUL}}, targets, p.value_limit);
                    ++ops_added;
                }
                cur = nv;
            }
        }
    } else {
        // Compact dense: {1, 2, 3, 5, 7, 10} (<= 7 ops)
        std::vector<i64> want = {1, 2, 3, 5, 7, 10};
        for (i64 c : want) {
            if (c > p.value_limit || st.has_val(c)) continue;
            std::vector<ChainStep> rec;
            if (boot.extract_recipe(c, rec) && ops_added + static_cast<int>(rec.size()) <= 8) {
                size_t before = st.dag.size();
                st.apply_chain(rec, targets, p.value_limit);
                ops_added += static_cast<int>(st.dag.size() - before);
            }
        }
    }
}

// Compute DagPressureProfile bp(u) in {0, 1, 3} for Prefix Wash pressure-awareness
static std::unordered_map<i64, uint8_t> compute_bp_map(const Puzzle& p, const std::vector<DagNode>& dag,
                                                       const std::vector<int>& topo_order) {
    std::unordered_map<i64, uint8_t> bp_map;
    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int M = N - n_sv;
    if (N <= n_sv || static_cast<int>(topo_order.size()) != M) return bp_map;

    std::vector<int> pos_of(N, -1), fanout(N, 0), rem_c(N, 0), last_use(N, -1);
    for (int t = 0; t < M; ++t) pos_of[topo_order[t]] = t;
    for (int t = 0; t < M; ++t) {
        int u = topo_order[t];
        int p1 = dag[u].p1, p2 = dag[u].p2;
        ++fanout[p1]; ++rem_c[p1];
        if (t > last_use[p1]) last_use[p1] = t;
        if (p2 != p1) {
            ++fanout[p2]; ++rem_c[p2];
            if (t > last_use[p2]) last_use[p2] = t;
        }
    }
    int live = 0;
    for (int i = 0; i < n_sv; ++i) if (rem_c[i] > 0) ++live;
    int pk = live;
    std::vector<int> live_at(M, 0);
    for (int t = 0; t < M; ++t) {
        int u = topo_order[t];
        int p1 = dag[u].p1, p2 = dag[u].p2;
        int freed = 0;
        if (--rem_c[p1] == 0) ++freed;
        if (p2 != p1 && --rem_c[p2] == 0) ++freed;
        int pt = live + (freed == 0 ? 1 : 0);
        live_at[t] = pt;
        if (pt > pk) pk = pt;
        live = live - freed + (fanout[u] > 0 ? 1 : 0);
    }
    int thresh = std::max(std::max(1, p.registers - 4), pk - 2);
    int w_lo = -1, w_hi = -1;
    if (pk >= thresh) {
        for (int t = 0; t < M; ++t) {
            if (live_at[t] >= thresh) {
                if (w_lo < 0) w_lo = t;
                w_hi = t;
            }
        }
    }
    if (w_lo >= 0 && w_hi >= w_lo) {
        for (int u = 0; u < N; ++u) {
            int dt = pos_of[u], lu = last_use[u], et = (lu >= 0) ? lu : dt;
            uint8_t bp = 1;
            if (u < n_sv || (dt <= w_lo && lu >= w_hi)) bp = 0;
            else if (et < w_lo) bp = 3;
            bp_map[static_cast<i64>(dag[u].val)] = bp;
        }
    }
    return bp_map;
}

// Built-In Startup-Tax Prefix Wash (2 fast passes):
// Re-derives the 10-14 earliest / highest-marginal targets (including locked excl==0 targets
// with <= 4 downstream readers!) over the NOW-FULL V_avail DAG, preserving 0-spill feasibility!
static std::vector<DagNode> prefix_wash_dag(
    const Puzzle& p, const std::vector<DagNode>& init_dag, const BootstrapCatalog& boot,
    FreshWorkspace& ws, FactorCache& fcache, bool enable_wash,
    std::chrono::steady_clock::time_point deadline) {
    std::vector<DagNode> cur = algebraic_rewrite_dag(p, init_dag);
    if (cur.empty() || !enable_wash) return cur;

    const int n_sv = static_cast<int>(p.starting_values.size());
    const i64 vl = p.value_limit;
    std::unordered_set<uint64_t> tset;
    for (i64 t : p.targets) tset.insert(static_cast<uint64_t>(t));

    // Check if cur is already 0-spill schedulable; if so, protect 0-spill feasibility during wash!
    auto is_zero_spill_ok = [&](const std::vector<DagNode>& d) -> bool {
        std::vector<Instr> fp;
        int fpk = INF_INT;
        if (fast_greedy_schedule_no_spill(p, d, fp, fpk)) return true;
        if (fpk <= p.registers + 6) {
            auto sr = schedule_pruned_dag_stage2(p, d, 42, false);
            return sr.valid;
        }
        return false;
    };
    bool cur_zero_spill = is_zero_spill_ok(cur);

    auto accept_washed_cand = [&](std::vector<DagNode>&& cand_dag) -> bool {
        if (cand_dag.empty() || cand_dag.size() >= cur.size()) return false;
        if (cur_zero_spill && !is_zero_spill_ok(cand_dag)) return false;
        cur = std::move(cand_dag);
        if (!cur_zero_spill && is_zero_spill_ok(cur)) cur_zero_spill = true;
        return true;
    };

    for (int pass = 0; pass < 2; ++pass) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        bool pass_improved = false;

        // Compute fast schedule pressure map for tie-breaking if peak_live is high
        std::unordered_map<i64, uint8_t> bp_map;
        {
            std::vector<Instr> fp;
            std::vector<int> ford;
            int fpk = INF_INT;
            if (fast_greedy_schedule_no_spill(p, cur, fp, fpk, &ford) && fpk >= p.registers - 4) {
                bp_map = compute_bp_map(p, cur, ford);
            }
        }

        const int N = static_cast<int>(cur.size());
        std::vector<std::vector<int>> consumers(N);
        for (int u = n_sv; u < N; ++u) {
            consumers[cur[u].p1].push_back(u);
            if (cur[u].p2 != cur[u].p1) consumers[cur[u].p2].push_back(u);
        }

        // Gather all target nodes in cur (nid >= n_sv) with their exclusive cone size & downstream target count
        struct WashCand {
            int nid = -1;
            int excl_sz = 0;
            int affected_tgts = 1;
            double prio = 0.0;
        };
        std::vector<WashCand> cands;
        for (int u = n_sv; u < N; ++u) {
            if (!tset.count(cur[u].val)) continue;
            // Forward BFS to find all descendants (and affected targets)
            std::vector<uint8_t> is_desc(N, 0);
            std::vector<int> q = {u};
            is_desc[u] = 1;
            int aff_t = 0;
            for (size_t h = 0; h < q.size(); ++h) {
                int x = q[h];
                if (tset.count(cur[x].val)) ++aff_t;
                for (int c : consumers[x]) {
                    if (!is_desc[c]) { is_desc[c] = 1; q.push_back(c); }
                }
            }
            if (aff_t > 4) continue;  // Only unlock targets with <= 4 downstream affected targets!

            // Compute total nodes removed if we remove `is_desc` + newly dead ancestors
            std::vector<uint8_t> keep(N, 0);
            for (int i = 0; i < n_sv; ++i) keep[i] = 1;
            for (int i = n_sv; i < N; ++i) {
                if (!is_desc[i] && tset.count(cur[i].val)) keep[i] = 1;
            }
            for (int i = N - 1; i >= n_sv; --i) {
                if (!keep[i]) continue;
                keep[cur[i].p1] = 1;
                keep[cur[i].p2] = 1;
            }
            int removed = 0;
            for (int i = n_sv; i < N; ++i) if (!keep[i]) ++removed;
            if (removed <= 2) continue;  // Already <= 2 ops total

            // Prioritize early prefix targets (startup tax!) AND high marginal cost targets
            double early_bonus = (u < n_sv + (N - n_sv) / 2) ? 6.0 : 0.0;
            double prio = static_cast<double>(removed) / static_cast<double>(aff_t) + early_bonus -
                          0.03 * static_cast<double>(u);
            cands.push_back(WashCand{u, removed, aff_t, prio});
        }
        std::sort(cands.begin(), cands.end(), [](const WashCand& a, const WashCand& b) {
            return a.prio > b.prio;
        });

        int tried = 0;
        const int max_try = (pass == 0) ? 14 : 10;
        for (const auto& wc : cands) {
            if (tried >= max_try || std::chrono::steady_clock::now() >= deadline) break;
            // Re-verify wc.nid still valid in cur (since cur may have shrunk!)
            if (pass_improved) break;  // Restart fresh index scan on next inner step if cur changed!
            ++tried;

            // Rebuild D_base = cur minus descendants of wc.nid and dead ancestors
            const int curN = static_cast<int>(cur.size());
            std::vector<std::vector<int>> cur_cons(curN);
            for (int u = n_sv; u < curN; ++u) {
                cur_cons[cur[u].p1].push_back(u);
                if (cur[u].p2 != cur[u].p1) cur_cons[cur[u].p2].push_back(u);
            }
            std::vector<uint8_t> is_desc(curN, 0);
            std::vector<int> q = {wc.nid};
            is_desc[wc.nid] = 1;
            std::vector<i64> removed_targets;
            for (size_t h = 0; h < q.size(); ++h) {
                int x = q[h];
                if (tset.count(cur[x].val)) removed_targets.push_back(static_cast<i64>(cur[x].val));
                for (int c : cur_cons[x]) {
                    if (!is_desc[c]) { is_desc[c] = 1; q.push_back(c); }
                }
            }
            std::sort(removed_targets.begin(), removed_targets.end());
            removed_targets.erase(std::unique(removed_targets.begin(), removed_targets.end()), removed_targets.end());
            if (removed_targets.empty() || removed_targets.size() > 4) continue;

            std::vector<uint8_t> keep(curN, 0);
            for (int i = 0; i < n_sv; ++i) keep[i] = 1;
            for (int i = n_sv; i < curN; ++i) {
                if (!is_desc[i] && tset.count(cur[i].val)) keep[i] = 1;
            }
            for (int i = curN - 1; i >= n_sv; --i) {
                if (!keep[i]) continue;
                keep[cur[i].p1] = 1;
                keep[cur[i].p2] = 1;
            }

            std::vector<DagNode> base_dag;
            base_dag.reserve(curN);
            std::vector<uint16_t> remap(curN, 0);
            for (int i = 0; i < curN; ++i) {
                if (!keep[i]) continue;
                remap[i] = static_cast<uint16_t>(base_dag.size());
                DagNode dn = cur[i];
                if (i >= n_sv) {
                    dn.p1 = remap[dn.p1];
                    dn.p2 = remap[dn.p2];
                }
                base_dag.push_back(dn);
            }
            const int old_ops = curN - static_cast<int>(base_dag.size());
            if (old_ops <= 1) continue;

            // Re-derive removed_targets over the NOW-FULL base_dag!
            auto try_rebuild_order = [&](const std::vector<i64>& order_tgts) -> std::vector<DagNode> {
                std::vector<DagNode> work = base_dag;
                std::unordered_map<i64, uint16_t> v2n;
                v2n.reserve(work.size() * 2 + 32);
                for (size_t i = 0; i < work.size(); ++i) v2n[static_cast<i64>(work[i].val)] = static_cast<uint16_t>(i);

                ws.build_from_dag(p, work);
                int ops_spent = 0;
                for (size_t ti = 0; ti < order_tgts.size(); ++ti) {
                    i64 T = order_tgts[ti];
                    if (v2n.count(T)) continue;
                    int rem_budget = old_ops - 1 - ops_spent;
                    if (rem_budget <= 0) return {};

                    DeriveOpts dopts;
                    dopts.beam_w = 420;
                    dopts.r1_sorted_cap = 32000;
                    dopts.r1_scan_cap = 8000;
                    dopts.r1_cong_divs_root = 32;
                    dopts.shift_fac_v_lim = 40;
                    dopts.boot = &boot;
                    dopts.bp_by_val = bp_map.empty() ? nullptr : &bp_map;

                    auto chain = derive_on_vdag(T, ws, vl, rem_budget, fcache, dopts, deadline);
                    if (chain.empty() || static_cast<int>(chain.size()) > rem_budget) return {};

                    for (const auto& cs : chain) {
                        if (v2n.count(cs.val)) continue;
                        auto it1 = v2n.find(cs.p1_val);
                        auto it2 = v2n.find(cs.p2_val);
                        if (it1 == v2n.end() || it2 == v2n.end()) return {};
                        uint16_t nid = static_cast<uint16_t>(work.size());
                        work.push_back(DagNode{static_cast<uint64_t>(cs.val), it1->second, it2->second, cs.op});
                        v2n[cs.val] = nid;
                        ++ops_spent;
                        if (ti + 1 < order_tgts.size()) {
                            ws.add_value_incremental(cs.val, 1, 2U, static_cast<int>(nid));
                        }
                    }
                }
                return algebraic_rewrite_dag(p, work);
            };

            auto cand_dag = try_rebuild_order(removed_targets);
            if (accept_washed_cand(std::move(cand_dag))) {
                pass_improved = true;
            } else if (removed_targets.size() >= 2 && std::chrono::steady_clock::now() < deadline) {
                std::vector<i64> rev = removed_targets;
                std::reverse(rev.begin(), rev.end());
                auto cand2 = try_rebuild_order(rev);
                if (accept_washed_cand(std::move(cand2))) {
                    pass_improved = true;
                }
            }
        }
        // If we broke early due to pass_improved, run another quick sweep on the updated DAG inside the same pass!
        if (pass_improved && std::chrono::steady_clock::now() < deadline) {
            // Re-run up to 8 more targets in a second inner sweep
            const int N2 = static_cast<int>(cur.size());
            std::vector<std::vector<int>> cons2(N2);
            for (int u = n_sv; u < N2; ++u) {
                cons2[cur[u].p1].push_back(u);
                if (cur[u].p2 != cur[u].p1) cons2[cur[u].p2].push_back(u);
            }
            int inner_tried = 0;
            for (int u = n_sv; u < N2 && inner_tried < 12 && std::chrono::steady_clock::now() < deadline; ++u) {
                if (u >= static_cast<int>(cur.size())) break;
                if (!tset.count(cur[u].val)) continue;
                // Only simple fanout==0 targets in fast inner sweep
                bool has_c = false;
                for (int k = u + 1; k < static_cast<int>(cur.size()); ++k) {
                    if (cur[k].p1 == u || cur[k].p2 == u) { has_c = true; break; }
                }
                if (has_c) continue;
                const int cN = static_cast<int>(cur.size());
                std::vector<uint8_t> keep(cN, 0);
                for (int i = 0; i < n_sv; ++i) keep[i] = 1;
                for (int i = n_sv; i < cN; ++i) if (i != u && tset.count(cur[i].val)) keep[i] = 1;
                for (int i = cN - 1; i >= n_sv; --i) {
                    if (!keep[i]) continue;
                    keep[cur[i].p1] = 1;
                    keep[cur[i].p2] = 1;
                }
                std::vector<DagNode> base_dag;
                std::vector<uint16_t> remap(cN, 0);
                for (int i = 0; i < cN; ++i) {
                    if (!keep[i]) continue;
                    remap[i] = static_cast<uint16_t>(base_dag.size());
                    DagNode dn = cur[i];
                    if (i >= n_sv) { dn.p1 = remap[dn.p1]; dn.p2 = remap[dn.p2]; }
                    base_dag.push_back(dn);
                }
                int old_ops = cN - static_cast<int>(base_dag.size());
                if (old_ops <= 3) continue;
                ++inner_tried;
                ws.build_from_dag(p, base_dag, nullptr, nullptr, 200);
                DeriveOpts dopts;
                dopts.beam_w = 360;
                dopts.r1_sorted_cap = 28000;
                dopts.r1_scan_cap = 7000;
                dopts.r1_cong_divs_root = 28;
                dopts.shift_fac_v_lim = 36;
                dopts.boot = &boot;
                auto chain = derive_on_vdag(static_cast<i64>(cur[u].val), ws, vl, old_ops - 1, fcache, dopts, deadline);
                if (!chain.empty() && static_cast<int>(chain.size()) < old_ops) {
                    std::unordered_map<i64, uint16_t> v2n;
                    for (size_t i = 0; i < base_dag.size(); ++i) v2n[static_cast<i64>(base_dag[i].val)] = static_cast<uint16_t>(i);
                    bool ok = true;
                    for (const auto& cs : chain) {
                        if (v2n.count(cs.val)) continue;
                        auto it1 = v2n.find(cs.p1_val), it2 = v2n.find(cs.p2_val);
                        if (it1 == v2n.end() || it2 == v2n.end()) { ok = false; break; }
                        uint16_t nid = static_cast<uint16_t>(base_dag.size());
                        base_dag.push_back(DagNode{static_cast<uint64_t>(cs.val), it1->second, it2->second, cs.op});
                        v2n[cs.val] = nid;
                    }
                    if (ok) {
                        auto pruned = algebraic_rewrite_dag(p, base_dag);
                        if (accept_washed_cand(std::move(pruned))) {
                            u = std::max(n_sv - 1, u - 2);
                        }
                    }
                }
            }
        }
        if (!pass_improved) break;
    }
    return cur;
}

// ============================================================================
// 8. Trajectory Runners (Cluster-First Beam, Greedy-Cheapest Beam, Specialized)
// ============================================================================

// Helper: execute a single sequential or cluster-ordered trajectory with incremental FreshWorkspace
static std::vector<DagNode> run_ordered_trajectory(
    const Puzzle& p, const std::vector<i64>& targets, const BootstrapCatalog& boot,
    const AnchorForest& af, FreshWorkspace& ws, FactorCache& fcache,
    int seed_mode, int mode, int live_cap, u64 rng_seed,
    std::chrono::steady_clock::time_point deadline) {
    // mode:
    //   0 = Cluster-First (cheapest cluster next, materializing hub + affine R first)
    //   1 = Cluster-First (largest/highest-gain cluster first)
    //   2 = Greedy-Cheapest-Next (unbounded or live_cap)
    //   3 = Hardest-Root-First / Descending
    //   4 = Ascending + Anchor-Follow
    //   5 = Randomized Seeded Basin
    const int NT = static_cast<int>(targets.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const i64 vl = p.value_limit;
    const u64 full_mask = (NT >= 64) ? ~0ULL : ((1ULL << NT) - 1ULL);
    FastRng rng(rng_seed);

    PartialDagState st;
    st.init(p, targets);
    apply_bootstrap_seed(st, p, targets, boot, seed_mode);

    auto sync_ws = [&](const std::unordered_set<i64>* active_cl_vals) {
        if (live_cap > 0) ws.build_from_dag(p, st.dag, &st.active_ids, active_cl_vals);
        else ws.build_from_dag(p, st.dag, nullptr, active_cl_vals, 180);
    };

    sync_ws(nullptr);

    auto derive_and_commit = [&](i64 val, bool is_full, const std::unordered_set<i64>* cl_vals) {
        if (st.has_val(val)) return;
        const bool is_compact = (live_cap > 0 || ws.avail_vals.size() <= 56);
        DeriveOpts dopts;
        dopts.beam_w = is_compact ? 450 : (is_full ? 280 : 180);
        dopts.r1_sorted_cap = is_compact ? 24000 : (is_full ? 20000 : 14000);
        dopts.r1_scan_cap = is_compact ? 6000 : (is_full ? 4500 : 3000);
        dopts.r1_cong_divs_root = is_compact ? 32 : (is_full ? 16 : 10);
        dopts.shift_fac_v_lim = is_compact ? 28 : (is_full ? 18 : 10);
        dopts.enable_cong_r1 = true;
        dopts.enable_shift_factor = true;
        dopts.rho_steps = is_compact ? 120 : 80;
        dopts.boot = &boot;

        int budget = std::max(18, bitlen64(val) / 2 + 8);
        auto chain = derive_on_vdag(val, ws, vl, budget, fcache, dopts, deadline);
        if (chain.empty()) chain = build_fallback_chain(val, ws, vl);

        size_t old_sz = st.dag.size();
        if (!st.apply_chain(chain, targets, vl, live_cap, n_sv, &af.hubs)) {
            sync_ws(cl_vals);
            chain = build_fallback_chain(val, ws, vl);
            st.apply_chain(chain, targets, vl, live_cap, n_sv, &af.hubs);
        }
        if (live_cap > 0) {
            sync_ws(cl_vals);
        } else {
            for (size_t i = old_sz; i < st.dag.size(); ++i) {
                i64 nv = static_cast<i64>(st.dag[i].val);
                uint8_t fl = (cl_vals && cl_vals->count(nv)) ? 2U : 0U;
                ws.add_value_incremental(nv, 1, fl, static_cast<int>(i));
            }
        }
    };

    if (mode == 0 || mode == 1) {
        // Cluster-First execution!
        std::vector<uint8_t> cl_done(af.clusters.size(), 0);
        // Optional: materialize top 1..2 global high-gain hubs first if mode == 1
        if (mode == 1) {
            int hubs_done = 0;
            for (const auto& hh : af.hubs) {
                if (hh.gain < 8.0 || hubs_done >= 2) break;
                if (!st.has_val(hh.hub_val)) {
                    derive_and_commit(hh.hub_val, true, nullptr);
                    ++hubs_done;
                }
            }
        }
        while (st.covered_mask != full_mask) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            int best_ci = -1;
            double best_sc = 1e30;
            for (size_t ci = 0; ci < af.clusters.size(); ++ci) {
                if (cl_done[ci]) continue;
                const auto& cl = af.clusters[ci];
                int uncov = 0;
                for (int k : cl.members) if (k < 64 && !(st.covered_mask & (1ULL << k))) ++uncov;
                if (uncov == 0) { cl_done[ci] = 1; continue; }
                i64 root_v = (cl.hub_val > 0) ? cl.hub_val : targets[cl.members[0]];
                double sc = fast_est_target_cost(root_v, ws, vl, boot);
                if (mode == 1 && uncov >= 2) sc -= 4.0 * static_cast<double>(uncov);
                else if (uncov >= 2) sc -= 1.2 * static_cast<double>(uncov);
                if (sc < best_sc) { best_sc = sc; best_ci = static_cast<int>(ci); }
            }
            if (best_ci < 0) break;
            cl_done[best_ci] = 1;
            const auto& cl = af.clusters[best_ci];

            std::unordered_set<i64> cl_vals;
            if (cl.hub_val > 0) cl_vals.insert(cl.hub_val);
            if (cl.affine_R > 0) cl_vals.insert(cl.affine_R);
            for (int k : cl.members) cl_vals.insert(targets[k]);

            // Materialize cluster hub (and affine R if large) before cluster members!
            if (cl.hub_val > 0 && !st.has_val(cl.hub_val)) {
                derive_and_commit(cl.hub_val, true, &cl_vals);
            }
            if (cl.affine_R >= 16 && !st.has_val(cl.affine_R)) {
                derive_and_commit(cl.affine_R, true, &cl_vals);
            }
            // Finish ALL cluster members consecutively in topological dependency order!
            for (int k : cl.members) {
                if (k < 64 && (st.covered_mask & (1ULL << k))) continue;
                derive_and_commit(targets[k], true, &cl_vals);
            }
        }
    } else if (mode == 2 || mode == 5) {
        // Greedy-Cheapest-Next (or Randomized Seeded Greedy)
        while (st.covered_mask != full_mask) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            std::vector<std::pair<double, int>> cands;
            cands.reserve(NT);
            for (int k = 0; k < NT; ++k) {
                if (k < 64 && (st.covered_mask & (1ULL << k))) continue;
                double c = fast_est_target_cost(targets[k], ws, vl, boot);
                if (mode == 5) c += rng.uniform01() * 3.5;
                cands.push_back({c, k});
            }
            if (cands.empty()) break;
            std::sort(cands.begin(), cands.end());
            int pick_k = cands[0].second;
            if (mode == 5 && cands.size() >= 3 && rng.uniform01() < 0.35) {
                pick_k = cands[static_cast<size_t>(rng.randint(0, std::min<int>(2, static_cast<int>(cands.size()) - 1)))].second;
            }
            derive_and_commit(targets[pick_k], true, nullptr);
        }
    } else if (mode == 3) {
        // Hardest-Root-First / Descending
        for (int k = NT - 1; k >= 0; --k) {
            if (k < 64 && (st.covered_mask & (1ULL << k))) continue;
            derive_and_commit(targets[k], true, nullptr);
        }
    } else {
        // Mode 4: Ascending + Anchor-Follow (finish direct anchor children immediately!)
        for (int k = 0; k < NT; ++k) {
            if (k < 64 && (st.covered_mask & (1ULL << k))) continue;
            std::unordered_set<i64> cl_vals = {targets[k]};
            derive_and_commit(targets[k], true, &cl_vals);
            // Immediately derive any cheap uncovered anchor children of k
            auto outs = af.adj_out[k];
            std::sort(outs.begin(), outs.end(), [](const AnchorEdge& a, const AnchorEdge& b) {
                return a.est_cost < b.est_cost;
            });
            for (const auto& e : outs) {
                if (e.to < 64 && !(st.covered_mask & (1ULL << e.to))) {
                    cl_vals.insert(targets[e.to]);
                    derive_and_commit(targets[e.to], true, &cl_vals);
                }
            }
        }
    }

    // Ensure 100% coverage using fast rich-kernel if trajectory hit soft deadline mid-way!
    for (int k = 0; k < NT; ++k) {
        if (!st.has_val(targets[k])) {
            DeriveOpts dopts;
            dopts.beam_w = 200;
            dopts.r1_sorted_cap = 16000;
            dopts.r1_scan_cap = 4000;
            dopts.enable_cong_r1 = false;
            dopts.enable_shift_factor = false;
            dopts.boot = &boot;
            auto ch = derive_on_vdag(targets[k], ws, vl, 22, fcache, dopts,
                                     std::chrono::steady_clock::now() + std::chrono::milliseconds(25));
            if (ch.empty()) ch = build_fallback_chain(targets[k], ws, vl);
            size_t old_sz = st.dag.size();
            if (!st.apply_chain(ch, targets, vl, live_cap, n_sv, &af.hubs)) {
                sync_ws(nullptr);
                ch = build_fallback_chain(targets[k], ws, vl);
                st.apply_chain(ch, targets, vl, live_cap, n_sv, &af.hubs);
            }
            if (live_cap > 0) sync_ws(nullptr);
            else {
                for (size_t i = old_sz; i < st.dag.size(); ++i) {
                    ws.add_value_incremental(static_cast<i64>(st.dag[i].val), 1, 0, static_cast<int>(i));
                }
            }
        }
    }
    return (live_cap > 0) ? st.dag : prune_and_dedup_dag(p, st.dag);
}

// Parallel Multi-Branch Value-DAG Beam Search (width = beam_w, unbounded or smart live_cap!)
static std::vector<DagNode> run_vdag_beam_trajectory(
    const Puzzle& p, const std::vector<i64>& targets, const BootstrapCatalog& boot,
    const AnchorForest& af, FreshWorkspace& ws, FactorCache& fcache,
    int beam_w, int seed_mode, bool cluster_guided, int live_cap, u64 rng_seed,
    std::chrono::steady_clock::time_point deadline) {
    const int NT = static_cast<int>(targets.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const i64 vl = p.value_limit;
    const u64 full_mask = (NT >= 64) ? ~0ULL : ((1ULL << NT) - 1ULL);
    FastRng rng(rng_seed);

    PartialDagState root;
    root.init(p, targets);
    apply_bootstrap_seed(root, p, targets, boot, seed_mode);

    auto sync_state_ws = [&](const PartialDagState& st) {
        if (live_cap > 0) ws.build_from_dag(p, st.dag, &st.active_ids);
        else ws.build_from_dag(p, st.dag, nullptr, nullptr, 108);
    };

    // For cluster-guided beam, optionally seed top 1 highest-gain hub if gain >= 8.0
    if (cluster_guided && !af.hubs.empty() && af.hubs[0].gain >= 8.0 && !root.has_val(af.hubs[0].hub_val)) {
        sync_state_ws(root);
        DeriveOpts dopts;
        dopts.beam_w = 260;
        dopts.r1_sorted_cap = 20000;
        dopts.r1_scan_cap = 5000;
        dopts.enable_cong_r1 = false;
        dopts.enable_shift_factor = false;
        dopts.boot = &boot;
        auto chain = derive_on_vdag(af.hubs[0].hub_val, ws, vl, 18, fcache, dopts,
                                    std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(80)));
        if (!chain.empty()) root.apply_chain(chain, targets, vl, live_cap, n_sv, &af.hubs);
    }

    std::vector<PartialDagState> beam = {root};
    std::vector<DagNode> best_completed;

    auto eval_beam_state = [&](PartialDagState& st) {
        double rem = 0.0;
        for (int k = 0; k < NT; ++k) {
            if (k < 64 && (st.covered_mask & (1ULL << k))) continue;
            rem += fast_est_target_cost(targets[k], ws, vl, boot);
        }
        st.score = static_cast<double>(st.dag.size() - n_sv) + 1.12 * rem;
    };

    for (int step = 0; step < NT + 4 && !beam.empty(); ++step) {
        if (std::chrono::steady_clock::now() >= deadline) break;

        std::vector<PartialDagState> next_cands;
        next_cands.reserve(beam.size() * 3 + 4);
        std::unordered_set<u64> seen_states;
        seen_states.reserve(beam.size() * 8 + 16);

        for (size_t bi = 0; bi < beam.size(); ++bi) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            const auto& st = beam[bi];
            if (st.covered_mask == full_mask) {
                auto pr = prune_and_dedup_dag(p, st.dag);
                if (!pr.empty() && (best_completed.empty() || pr.size() < best_completed.size())) {
                    best_completed = std::move(pr);
                }
                continue;
            }
            sync_state_ws(st);

            std::vector<std::pair<double, int>> choices;
            if (cluster_guided) {
                for (size_t ci = 0; ci < af.clusters.size(); ++ci) {
                    const auto& cl = af.clusters[ci];
                    int first_uncov = -1, uncov_cnt = 0;
                    for (int k : cl.members) {
                        if (k < 64 && !(st.covered_mask & (1ULL << k))) {
                            if (first_uncov < 0) first_uncov = k;
                            ++uncov_cnt;
                        }
                    }
                    if (first_uncov < 0) continue;
                    i64 rv = (cl.hub_val > 0 && !st.has_val(cl.hub_val)) ? cl.hub_val : targets[first_uncov];
                    double sc = fast_est_target_cost(rv, ws, vl, boot) - 1.1 * static_cast<double>(uncov_cnt - 1);
                    choices.push_back({sc, static_cast<int>(ci)});
                }
            } else {
                for (int k = 0; k < NT; ++k) {
                    if (k < 64 && (st.covered_mask & (1ULL << k))) continue;
                    double sc = fast_est_target_cost(targets[k], ws, vl, boot);
                    choices.push_back({sc, k});
                }
            }
            if (choices.empty()) continue;
            std::sort(choices.begin(), choices.end());

            int branch_k = (bi == 0 && step < 4) ? 3 : ((bi < 2 || step < 3) ? 2 : 1);
            branch_k = std::min<int>(branch_k, static_cast<int>(choices.size()));

            for (int b = 0; b < branch_k; ++b) {
                if (std::chrono::steady_clock::now() >= deadline) break;
                PartialDagState child = st;
                int chosen_id = choices[b].second;
                if (b > 0) sync_state_ws(child);

                DeriveOpts dopts;
                dopts.beam_w = (live_cap > 0) ? 180 : 110;
                dopts.r1_sorted_cap = 10000;
                dopts.r1_scan_cap = 2500;
                dopts.enable_cong_r1 = false;
                dopts.enable_shift_factor = false;
                dopts.boot = &boot;

                auto commit_one = [&](i64 val) {
                    if (child.has_val(val)) return;
                    int bdg = std::max(18, bitlen64(val) / 2 + 8);
                    auto ch = derive_on_vdag(val, ws, vl, bdg, fcache, dopts, deadline);
                    if (ch.empty()) ch = build_fallback_chain(val, ws, vl);
                    size_t old_sz = child.dag.size();
                    if (!child.apply_chain(ch, targets, vl, live_cap, n_sv, &af.hubs)) {
                        sync_state_ws(child);
                        ch = build_fallback_chain(val, ws, vl);
                        child.apply_chain(ch, targets, vl, live_cap, n_sv, &af.hubs);
                    }
                    if (live_cap > 0) sync_state_ws(child);
                    else {
                        for (size_t i = old_sz; i < child.dag.size(); ++i) {
                            ws.add_value_incremental(static_cast<i64>(child.dag[i].val), 1, 2U, static_cast<int>(i));
                        }
                    }
                };

                if (cluster_guided) {
                    const auto& cl = af.clusters[static_cast<size_t>(chosen_id)];
                    if (cl.hub_val > 0) commit_one(cl.hub_val);
                    if (cl.affine_R >= 16) commit_one(cl.affine_R);
                    for (int k : cl.members) {
                        if (k < 64 && !(child.covered_mask & (1ULL << k))) commit_one(targets[k]);
                    }
                } else {
                    commit_one(targets[chosen_id]);
                }

                if (child.covered_mask == full_mask) {
                    auto pr = (live_cap > 0) ? prune_dag_only_dce(p, child.dag) : prune_and_dedup_dag(p, child.dag);
                    if (!pr.empty() && (best_completed.empty() || pr.size() < best_completed.size())) {
                        best_completed = std::move(pr);
                    }
                    continue;
                }

                u64 sh = splitmix64(child.covered_mask ^ splitmix64(child.val_hash));
                if (!seen_states.insert(sh).second) continue;
                eval_beam_state(child);
                child.score += rng.uniform01() * 0.02;
                next_cands.push_back(std::move(child));
            }
        }

        if (next_cands.empty()) break;
        std::sort(next_cands.begin(), next_cands.end(), [](const PartialDagState& a, const PartialDagState& b) {
            return a.score < b.score;
        });

        std::vector<PartialDagState> next_beam;
        next_beam.reserve(static_cast<size_t>(beam_w));
        std::unordered_map<u64, int> mask_cnt;
        std::vector<size_t> overflow;
        for (size_t i = 0; i < next_cands.size(); ++i) {
            u64 cm = next_cands[i].covered_mask;
            if (mask_cnt[cm] < 2) {
                ++mask_cnt[cm];
                next_beam.push_back(std::move(next_cands[i]));
                if (static_cast<int>(next_beam.size()) >= beam_w) break;
            } else {
                overflow.push_back(i);
            }
        }
        for (size_t idx : overflow) {
            if (static_cast<int>(next_beam.size()) >= beam_w) break;
            next_beam.push_back(std::move(next_cands[idx]));
        }
        beam = std::move(next_beam);
    }

    if (best_completed.empty() && !beam.empty()) {
        PartialDagState st = std::move(beam[0]);
        sync_state_ws(st);
        for (int k = 0; k < NT; ++k) {
            if (st.has_val(targets[k])) continue;
            DeriveOpts dopts;
            dopts.beam_w = 220;
            dopts.r1_sorted_cap = 18000;
            dopts.r1_scan_cap = 4000;
            dopts.enable_cong_r1 = false;
            dopts.enable_shift_factor = false;
            dopts.boot = &boot;
            auto ch = derive_on_vdag(targets[k], ws, vl, 22, fcache, dopts,
                                     std::chrono::steady_clock::now() + std::chrono::milliseconds(32));
            if (ch.empty()) ch = build_fallback_chain(targets[k], ws, vl);
            size_t old_sz = st.dag.size();
            if (!st.apply_chain(ch, targets, vl, live_cap, n_sv, &af.hubs)) {
                sync_state_ws(st);
                ch = build_fallback_chain(targets[k], ws, vl);
                st.apply_chain(ch, targets, vl, live_cap, n_sv, &af.hubs);
            }
            if (live_cap > 0) sync_state_ws(st);
            else {
                for (size_t i = old_sz; i < st.dag.size(); ++i) {
                    ws.add_value_incremental(static_cast<i64>(st.dag[i].val), 1, 0, static_cast<int>(i));
                }
            }
        }
        best_completed = (live_cap > 0) ? prune_dag_only_dce(p, st.dag) : prune_and_dedup_dag(p, st.dag);
    }
    return best_completed;
}

// ============================================================================
// 9. Exact Tiny BFS (max_target <= 256, n_targets <= 8)
// ============================================================================

static std::vector<Instr> solve_tiny_bfs(const Puzzle& p) {
    std::vector<i64> targets = p.targets;
    std::sort(targets.begin(), targets.end());
    targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
    if (targets.empty() || targets.size() > 8 || targets.back() > 256) return {};

    std::unordered_set<i64> init_set(p.starting_values.begin(), p.starting_values.end());
    bool all_cov = true;
    for (i64 t : targets) if (!init_set.count(t)) all_cov = false;
    if (all_cov) return {};

    const int NT = static_cast<int>(targets.size());
    const uint8_t full_mask = static_cast<uint8_t>((1U << NT) - 1U);
    const i64 cap = std::min<i64>(p.value_limit, 512);

    struct TinyState {
        std::vector<DagNode> dag;
        uint8_t mask = 0;
        u64 hash = 0;
    };

    TinyState root;
    for (i64 v : p.starting_values) {
        root.dag.push_back(DagNode{static_cast<uint64_t>(v), 0, 0, OP_INPUT});
        root.hash ^= splitmix64(static_cast<u64>(v));
        for (int k = 0; k < NT; ++k) if (targets[k] == v) root.mask |= (1U << k);
    }

    std::vector<TinyState> layer = {root};
    std::unordered_set<u64> visited;
    visited.reserve(16384);
    visited.insert(root.hash);

    for (int depth = 1; depth <= 14 && !layer.empty(); ++depth) {
        std::vector<TinyState> next;
        for (const auto& st : layer) {
            const int N = static_cast<int>(st.dag.size());
            std::array<uint8_t, 513> has{};
            for (const auto& dn : st.dag) if (dn.val <= 512) has[dn.val] = 1;

            for (int a = 0; a < N; ++a) {
                i64 va = static_cast<i64>(st.dag[a].val);
                for (int b = a; b < N; ++b) {
                    i64 vb = static_cast<i64>(st.dag[b].val);
                    i64 cands[6];
                    uint8_t ops[6];
                    uint16_t p1s[6], p2s[6];
                    int nc = 0;
                    auto try_push = [&](uint8_t op, int ia, int ib, i64 x, i64 y) {
                        i64 r = 0;
                        if (eval_op_safe(op, x, y, cap, r) && r <= 512 && !has[r]) {
                            cands[nc] = r; ops[nc] = op;
                            p1s[nc] = static_cast<uint16_t>(ia);
                            p2s[nc] = static_cast<uint16_t>(ib);
                            ++nc;
                        }
                    };
                    try_push(OP_ADD, a, b, va, vb);
                    try_push(OP_MUL, a, b, va, vb);
                    if (va > vb) { try_push(OP_SUB, a, b, va, vb); try_push(OP_DIV, a, b, va, vb); }
                    else if (vb > va) { try_push(OP_SUB, b, a, vb, va); try_push(OP_DIV, b, a, vb, va); }
                    else { try_push(OP_DIV, a, a, va, va); }

                    for (int c = 0; c < nc; ++c) {
                        i64 nv = cands[c];
                        u64 nh = st.hash ^ splitmix64(static_cast<u64>(nv));
                        if (!visited.insert(nh).second) continue;
                        TinyState ns = st;
                        ns.dag.push_back(DagNode{static_cast<uint64_t>(nv), p1s[c], p2s[c], ops[c]});
                        ns.hash = nh;
                        for (int k = 0; k < NT; ++k) if (targets[k] == nv) ns.mask |= (1U << k);
                        if (ns.mask == full_mask) {
                            auto sr = schedule_dag_to_48(p, ns.dag, 1);
                            if (sr.valid) return sr.program;
                        }
                        next.push_back(std::move(ns));
                    }
                }
            }
        }
        if (next.size() > 600) {
            std::sort(next.begin(), next.end(), [](const TinyState& a, const TinyState& b) {
                return __builtin_popcount(a.mask) > __builtin_popcount(b.mask);
            });
            next.resize(600);
        }
        layer = std::move(next);
    }
    return {};
}

// ============================================================================
// 10. Top-Level Portfolio Solver (solve_fresh_portfolio)
// ============================================================================

struct SolveOutcome {
    std::vector<Instr> program;
    int peak_live = 0;
    int pre_wash_ops = 0;
    int post_wash_ops = 0;
    int num_clusters = 0;
    int num_hubs = 0;
};

static SolveOutcome solve_fresh_portfolio(const Puzzle& p, const FreshOpts& opts,
                                          FreshWorkspace& ws, FactorCache& fcache) {
    SolveOutcome res;
    // Check already covered
    {
        std::unordered_set<i64> sv_s(p.starting_values.begin(), p.starting_values.end());
        bool all_cov = true;
        for (i64 t : p.targets) if (!sv_s.count(t)) { all_cov = false; break; }
        if (all_cov) return res;
    }

    // Deduplicate sorted targets (all targets, including ones not in sv)
    std::vector<i64> targets;
    {
        std::unordered_set<i64> sv_s(p.starting_values.begin(), p.starting_values.end());
        for (i64 t : p.targets) if (!sv_s.count(t)) targets.push_back(t);
        std::sort(targets.begin(), targets.end());
        targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
    }

    // Early stop via Exact Tiny BFS
    if (targets.size() <= 8 && targets.back() <= 256) {
        auto tiny = solve_tiny_bfs(p);
        if (!tiny.empty() && verify_program_exact(p, tiny)) {
            res.program = post_cse_dce_program(p, tiny);
            return res;
        }
    }

    const auto t_start = std::chrono::steady_clock::now();
    const auto puzzle_deadline = t_start + std::chrono::milliseconds(static_cast<int64_t>(opts.time_per_puzzle * 1000.0));
    const u64 pseed = splitmix64(opts.seed ^ hash_puzzle_u64(p));

    // Component 1: Exact BFS Bootstrap Constants
    BootstrapCatalog boot = opts.enable_bootstrap ? bootstrap_small_constants(p) : BootstrapCatalog{};

    // Component 2: Full Target-Anchor & Hidden-Atom Graph
    AnchorForest af = build_anchor_forest(p, targets, boot, fcache, opts.enable_anchors);
    res.num_clusters = static_cast<int>(af.clusters.size());
    res.num_hubs = static_cast<int>(af.hubs.size());

    const int bw = std::max(2, opts.beam_w);
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int cap_46 = std::max(16, p.registers - 2);  // 46 for 48-reg -> guaranteed 0-spill!
    const int cap_47 = std::max(16, p.registers - 1);  // 47 for 48-reg -> near-zero spill!

    // Collect finished DAGs from 8 diverse trajectories (mix of unbounded + smart live-capped 46/47!)
    std::vector<std::pair<std::vector<DagNode>, bool>> raw_dags;  // (dag, is_live_capped)
    raw_dags.reserve(10);

    const int n_traj = std::max(1, std::min(8, opts.trajectories));

    // Trajectory 1: Smart Live-Capped 46 Greedy-Cheapest-Next (Full Rich-Kernel, SEED_SMALL_POW -> fast 0-spill!)
    if (n_traj >= 1 && std::chrono::steady_clock::now() < puzzle_deadline) {
        auto d1 = run_ordered_trajectory(p, targets, boot, af, ws, fcache, 1, 2, cap_46,
                                         splitmix64(pseed + 3), puzzle_deadline);
        if (!d1.empty()) raw_dags.push_back({std::move(d1), true});
    }
    // Trajectory 2: Cluster-First Heavy-Cluster-First (Full Rich-Kernel, unbounded, SEED_SMALL_POW + ladder)
    if (n_traj >= 2 && std::chrono::steady_clock::now() < puzzle_deadline) {
        auto d2 = run_ordered_trajectory(p, targets, boot, af, ws, fcache, 1, 1, 0,
                                         splitmix64(pseed + 2), puzzle_deadline);
        if (!d2.empty()) raw_dags.push_back({std::move(d2), false});
    }
    // Trajectory 3: Smart Live-Capped 47 Cluster-First + Atom-Seeded (Full Rich-Kernel, SEED_COMPACT_DENSE)
    if (n_traj >= 3 && std::chrono::steady_clock::now() < puzzle_deadline) {
        auto d3 = run_ordered_trajectory(p, targets, boot, af, ws, fcache, 2, 0, cap_47,
                                         splitmix64(pseed + 5), puzzle_deadline);
        if (!d3.empty()) raw_dags.push_back({std::move(d3), true});
    }
    // Trajectory 4: Cluster-First + Atom-Seeded Beam (beam_w, unbounded, SEED_MINIMAL)
    if (n_traj >= 4 && std::chrono::steady_clock::now() < puzzle_deadline) {
        auto d4 = run_vdag_beam_trajectory(p, targets, boot, af, ws, fcache, bw, 0, true, 0,
                                           splitmix64(pseed + 1), puzzle_deadline);
        if (!d4.empty()) raw_dags.push_back({std::move(d4), false});
    }
    // Trajectory 5: Smart Live-Capped 46 Value-DAG Beam (beam_w, SEED_SMALL_POW -> wide 0-spill beam!)
    if (n_traj >= 5 && std::chrono::steady_clock::now() < puzzle_deadline) {
        auto d5 = run_vdag_beam_trajectory(p, targets, boot, af, ws, fcache, bw, 1, false, cap_46,
                                           splitmix64(pseed + 4), puzzle_deadline);
        if (!d5.empty()) raw_dags.push_back({std::move(d5), true});
    }
    // Trajectory 6: Greedy-Cheapest-Next Full Rich-Kernel (Unbounded, SEED_MINIMAL)
    if (n_traj >= 6 && std::chrono::steady_clock::now() < puzzle_deadline) {
        auto d6 = run_ordered_trajectory(p, targets, boot, af, ws, fcache, 0, 2, 0,
                                         splitmix64(pseed + 6), puzzle_deadline);
        if (!d6.empty()) raw_dags.push_back({std::move(d6), false});
    }
    // Trajectory 7: Hardest-Root-First / Descending + Smart Live-Cap 46 (SEED_SMALL_POW)
    if (n_traj >= 7 && std::chrono::steady_clock::now() < puzzle_deadline) {
        auto d7 = run_ordered_trajectory(p, targets, boot, af, ws, fcache, 1, 3, cap_46,
                                         splitmix64(pseed + 7), puzzle_deadline);
        if (!d7.empty()) raw_dags.push_back({std::move(d7), true});
    }
    // Trajectory 8: Seeded Randomized Basin + Smart Live-Cap 47 (SEED_COMPACT_DENSE)
    if (n_traj >= 8 && std::chrono::steady_clock::now() < puzzle_deadline) {
        auto d8 = run_ordered_trajectory(p, targets, boot, af, ws, fcache, 2, 5, cap_47,
                                         splitmix64(pseed + 8), puzzle_deadline);
        if (!d8.empty()) raw_dags.push_back({std::move(d8), true});
    }

    // Sort: evaluate BOTH shortest unbounded DAGs AND shortest live-capped (0-spill!) DAGs!
    std::sort(raw_dags.begin(), raw_dags.end(), [](const auto& a, const auto& b) {
        return a.first.size() < b.first.size();
    });
    if (!raw_dags.empty()) {
        res.pre_wash_ops = static_cast<int>(raw_dags[0].first.size()) - n_sv;
    }

    bool has_best = false;
    int best_len = INF_INT;
    int best_peak = INF_INT;

    auto eval_and_update = [&](const std::vector<DagNode>& dag, u64 sseed, bool already_pruned) {
        if (dag.empty()) return;
        int dag_ops = static_cast<int>(dag.size()) - n_sv;
        if (already_pruned && has_best && dag_ops > best_len) return;
        auto sr = schedule_dag_to_48(p, dag, sseed, already_pruned);
        if (!sr.valid) return;
        int plen = static_cast<int>(sr.program.size());
        if (!has_best || plen < best_len || (plen == best_len && sr.peak_live < best_peak)) {
            res.program = std::move(sr.program);
            best_len = plen;
            best_peak = sr.peak_live;
            res.peak_live = sr.peak_live;
            has_best = true;
        }
    };

    // Always wash the top 2 unbounded AND top 3 live-capped DAGs (guaranteeing 0-spill winners get washed!)
    int unb_washed = 0, lc_washed = 0;
    for (size_t i = 0; i < raw_dags.size(); ++i) {
        bool is_lc = raw_dags[i].second;
        bool do_wash = opts.enable_prefix_wash && ((is_lc && lc_washed < 3) || (!is_lc && unb_washed < 2));
        if (is_lc) eval_and_update(raw_dags[i].first, splitmix64(pseed + 50 + i), false);
        std::vector<DagNode> pre_dag = algebraic_rewrite_dag(p, raw_dags[i].first);
        eval_and_update(pre_dag, splitmix64(pseed + 100 + i), true);

        if (do_wash && !pre_dag.empty()) {
            if (is_lc) ++lc_washed; else ++unb_washed;
            auto washed = prefix_wash_dag(p, pre_dag, boot, ws, fcache, true, puzzle_deadline + std::chrono::milliseconds(1500));
            if (!washed.empty()) {
                int w_ops = static_cast<int>(washed.size()) - n_sv;
                if (res.post_wash_ops == 0 || w_ops < res.post_wash_ops) res.post_wash_ops = w_ops;
                eval_and_update(washed, splitmix64(pseed + 200 + i), true);
            }
        }
    }

    if (!has_best || !verify_program_exact(p, res.program)) {
        res.program = build_binary_fallback(p);
        res.peak_live = std::min(p.registers, static_cast<int>(p.starting_values.size()) + 3);
    }

    if (opts.debug_stats) {
        std::cerr << "[" << p.id << "] len=" << res.program.size()
                  << " peak=" << res.peak_live
                  << " pre_wash=" << res.pre_wash_ops
                  << " post_wash=" << res.post_wash_ops
                  << " clusters=" << res.num_clusters
                  << " hubs=" << res.num_hubs << "\n";
    }
    return res;
}

// ============================================================================
// 11. Minimal Strict JSONL Parser & Serializer
// ============================================================================

static void skip_ws(const std::string& s, size_t& pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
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
    if (s[pos] == '-') { neg = true; ++pos; }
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
    if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
    while (pos < s.size()) {
        i64 v = 0;
        if (!parse_i64(s, pos, v)) return false;
        out.push_back(v);
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
        if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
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

static bool parse_puzzle_json(const std::string& line, Puzzle& p) {
    size_t pos = 0;
    skip_ws(line, pos);
    if (pos >= line.size() || line[pos] != '{') return false;
    ++pos;
    p = Puzzle{};
    while (pos < line.size()) {
        skip_ws(line, pos);
        if (pos < line.size() && line[pos] == '}') { ++pos; return true; }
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
        } else {
            skip_json_value(line, pos);
        }
        skip_ws(line, pos);
        if (pos < line.size() && line[pos] == ',') { ++pos; continue; }
        if (pos < line.size() && line[pos] == '}') { ++pos; return true; }
        return false;
    }
    return false;
}

static std::string escape_json_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else out.push_back(c);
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

    FreshOpts opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--beam-w" && i + 1 < argc) opts.beam_w = std::atoi(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) opts.seed = static_cast<u64>(std::strtoull(argv[++i], nullptr, 10));
        else if (arg == "--time-per-puzzle" && i + 1 < argc) opts.time_per_puzzle = std::atof(argv[++i]);
        else if (arg == "--trajectories" && i + 1 < argc) opts.trajectories = std::atoi(argv[++i]);
        else if (arg == "--no-bootstrap") opts.enable_bootstrap = false;
        else if (arg == "--no-anchors") opts.enable_anchors = false;
        else if (arg == "--no-prefix-wash") opts.enable_prefix_wash = false;
        else if (arg == "--debug-stats") opts.debug_stats = true;
        else if (arg == "--test-bootstrap") opts.test_bootstrap = true;
        else if (arg == "--test-anchors") opts.test_anchors = true;
    }

    std::vector<Puzzle> puzzles;
    std::string line;
    while (std::getline(std::cin, line)) {
        size_t pos = 0;
        skip_ws(line, pos);
        if (pos >= line.size()) continue;
        Puzzle p;
        if (!parse_puzzle_json(line, p)) {
            std::cerr << "Failed to parse JSON line: " << line << "\n";
            return 1;
        }
        puzzles.push_back(std::move(p));
    }

    if (opts.test_bootstrap) {
        for (const auto& p : puzzles) {
            auto cat = bootstrap_small_constants(p);
            std::string out = "{\"id\":\"" + escape_json_str(p.id) + "\",\"costs\":{";
            bool first = true;
            static constexpr i64 KEY_CONSTS[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 20, 24, 32, 64, 100};
            for (i64 kc : KEY_CONSTS) {
                if (cat.has(kc)) {
                    if (!first) out += ",";
                    first = false;
                    out += "\"" + std::to_string(kc) + "\":" + std::to_string(cat.cost_est(kc));
                }
            }
            out += "}}\n";
            std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
        }
        std::cout.flush();
        return 0;
    }

    if (opts.test_anchors) {
        FactorCache fc;
        for (const auto& p : puzzles) {
            auto cat = bootstrap_small_constants(p);
            std::vector<i64> targets = p.targets;
            std::sort(targets.begin(), targets.end());
            targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
            auto af = build_anchor_forest(p, targets, cat, fc, true);
            std::string out = "{\"id\":\"" + escape_json_str(p.id) +
                              "\",\"num_clusters\":" + std::to_string(af.clusters.size()) +
                              ",\"num_hubs\":" + std::to_string(af.hubs.size()) +
                              ",\"hubs\":[";
            for (size_t i = 0; i < af.hubs.size(); ++i) {
                if (i > 0) out += ",";
                out += "{\"val\":" + std::to_string(af.hubs[i].hub_val) +
                       ",\"affine_R\":" + std::to_string(af.hubs[i].affine_R) +
                       ",\"support\":" + std::to_string(af.hubs[i].support) + "}";
            }
            out += "]}\n";
            std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
        }
        std::cout.flush();
        return 0;
    }

    const size_t N = puzzles.size();
    std::vector<SolveOutcome> results(N);

    // Parallelize across puzzles with persistent per-thread FreshWorkspace & FactorCache (< 8 MB/thread)
#ifdef _OPENMP
    int max_t = std::min(omp_get_max_threads(), 16);
    omp_set_num_threads(max_t);
#pragma omp parallel
    {
        FreshWorkspace ws;
        FactorCache fcache;
#pragma omp for schedule(dynamic, 1)
        for (int64_t idx = 0; idx < static_cast<int64_t>(N); ++idx) {
            results[static_cast<size_t>(idx)] = solve_fresh_portfolio(puzzles[static_cast<size_t>(idx)], opts, ws, fcache);
        }
    }
#else
    FreshWorkspace ws;
    FactorCache fcache;
    for (size_t idx = 0; idx < N; ++idx) {
        results[idx] = solve_fresh_portfolio(puzzles[idx], opts, ws, fcache);
    }
#endif

    for (size_t idx = 0; idx < N; ++idx) {
        std::string out = "{\"id\":\"" + escape_json_str(puzzles[idx].id) +
                          "\",\"program\":" + serialize_program_json(results[idx].program) + "}\n";
        std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
    }
    std::cout.flush();
    return 0;
}
