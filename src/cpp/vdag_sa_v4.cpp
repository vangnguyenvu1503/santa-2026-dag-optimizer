// OpenMP-parallel C++17 Whole-DAG Simulated Annealing v4 (cpp_vdag_sa_v4)
// Santa 2026 - The Elf Calculator
//
// Upgrades over cpp_vdag_sa_v3:
//   1. Strict Global-Best Monotonicity, RAM-Safe Thread Cap (<= 8 threads, < 600 MB),
//      Deterministic --seed & Exact __int128 Self-Verification.
//   2. Upgrade 1 - V_mod[d] Index & 2-Op Unrestricted Congruence (x +- v) / d:
//      - Compact per-divisor sorted residue index V_mod[d_idx] for all d in V_avail (<= 320 nodes,
//        2 <= d <= 10^9) storing packed ((v % d) << 16) | v_idx + 2048-bit exact-bitset/Bloom (< 1 MB/thread,
//        cached via D_base signature).
//      - Instant binary-search enumeration of ALL v in V_avail (ANY size up to vl, NOT restricted to v < d)
//        yielding x' = (x - v)/d, (v - x)/d, and (x + v)/d fed into backward beam at cost + 2.
//   3. Upgrade 2 - Zero-Table 3-Op Unrestricted R1 Congruence (x +- (a op b)) / d:
//      - Searches ALL R1(V_avail) values (a + b, |a - b|, a * b <= vl, including gcd(a, d) > 1) via V_mod[d]
//        across top ~80 divisors d in [16..10^9] (at root T and top 16 smallest beam nodes with cost <= 2).
//      - Checks x' against V_avail (3-op), R1 (4-op), R1 op V (5-op), and R2 (5-op), and pushes best
//        shrinking x' states into backward beam at cost + 3.
//   4. Upgrade 3 - Unrestricted Shifted-Target Factorization Y = |T +- v| = q * m (v in V_avail, m in R1 U R2):
//      - Trial division (primes <= 199) + bounded Brent's Pollard's Rho (<= 1,500 steps, batched GCD every 32,
//        per-puzzle memoized FactorCache) on |T +- v| (<= 256 v in V_avail) + up to 4 T*d <= vl pre-transforms.
//      - Bounded DFS enumerating up to 128 divisors (16 <= m <= Y/2) probing V_avail, R1, R2, R1 op V,
//        catching 3/4/5/6-op V*R1+-V, R1*R1+-V, R2*R1+-V, R2*R2+-V for 60-bit v, and seeding top ~48
//        pre-shrunk quotients into the Unrestricted Congruence Backward Beam (beam_w = 1,200).
//   5. Upgrade 4 - Complete vdag_sa_v3 Backbone (Stage 2.5 Register Squeezing, Dual-Tier V_core, Amortized R2
//      Two-Pointer MITM, SA Moves 1-8) + Phase 0C Full-Puzzle Congruence & Shifted-Factor Sweep.
//
// Compiled with:
//   g++ -std=c++17 -O3 -march=native -fopenmp src/cpp/vdag_sa_v4.cpp -o bin/vdag_sa_v4.exe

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

struct SaV4Opts {
    int sa_iters = 600;
    double time_per_puzzle = 14.0;
    int beam_w = 1200;
    int rounds = 1;
    int r2_cap = 1000000;
    u64 seed = 42ULL;
    bool test_roundtrip = false;
    bool force_stage25_only = false;
    bool enable_move1 = true;
    bool enable_move2 = true;
    bool enable_move3 = true;
    bool enable_move4 = true;
    bool enable_move5 = true;
    bool enable_move6 = true;
    bool enable_move7 = true;
    bool enable_move8 = true;
    bool enable_batch_r2 = true;
    bool enable_phase0c = true;
    bool enable_cong_v = true;
    bool enable_cong_r1 = true;
    bool enable_shift_factor = true;
    bool enable_r1_mitm = true;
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

static inline int popcount128(u128 m) {
    return __builtin_popcountll(static_cast<u64>(m)) +
           __builtin_popcountll(static_cast<u64>(m >> 64));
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
                        // Keep generous budget for remaining factors without exceeding overall cap
                        step_budget = std::max(120, (step_budget * 3) / 4);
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
        if (cache.size() > 65536) cache.clear();
        auto& slot = cache[n];
        slot = std::move(ent);
        return slot.factors;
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
// 4. Upgrade 2: 2-Stage Scheduler Gating (Fast 0-Spill Path + Full Fallback)
// ============================================================================

struct ScheduleResult {
    bool valid = false;
    std::vector<Instr> program;
    int peak_live = 0;
    int pre_squeeze_peak = 0;
    bool used_spill = false;
    bool used_fast_path = false;
    bool used_squeeze = false;
};

// Stage 1: Ultra-fast single-pass Greedy Min-Live-Delta (< 30 us for >90% of DAGs!)
// Returns true iff peak_live <= p.registers AND prog_out is valid with 0 spills.
static bool fast_greedy_schedule_no_spill(const Puzzle& p, const std::vector<DagNode>& dag,
                                          std::vector<Instr>& prog_out, int& peak_out) {
    peak_out = INF_INT;
    prog_out.clear();
    if (dag.empty()) return false;

    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int R = p.registers;

    if (N == n_sv) {
        peak_out = 0;
        return verify_program_exact(p, prog_out);
    }

    // Flat CSR adjacency for zero per-node vector heap allocations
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

// Stage 2 + Stage 2.5 (Bottleneck Live-Range Squeezing Pass) + Spill/Recompute Fallback
// Stage 2: Full Multi-Heuristic (Sethi-Ullman/Ershov DFS, Consumer-Pulling, 64 Randomized Trials)
// Stage 2.5: Triggered whenever R < best_peak <= R + 12 (49..60 for R=48); up to 200 local passes
//            (Move A pull last-consumer earlier, Move B defer live-range opener later) < 0.5 ms.
static ScheduleResult schedule_pruned_dag_stage2(const Puzzle& p, const std::vector<DagNode>& dag,
                                                 u64 rng_seed, bool allow_spill,
                                                 bool force_stage25_only = false) {
    ScheduleResult out;
    if (dag.empty()) return out;

    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int R = p.registers;

    if (N == n_sv) {
        out.valid = verify_program_exact(p, {});
        out.peak_live = 0;
        out.pre_squeeze_peak = 0;
        out.used_fast_path = true;
        return out;
    }

    // Try Stage 1 fast path first (unless forcing Stage 2.5 unit-test mode)!
    if (!force_stage25_only) {
        std::vector<Instr> fast_prog;
        int fast_peak = INF_INT;
        if (fast_greedy_schedule_no_spill(p, dag, fast_prog, fast_peak) &&
            verify_program_exact(p, fast_prog)) {
            out.valid = true;
            out.program = std::move(fast_prog);
            out.peak_live = fast_peak;
            out.pre_squeeze_peak = fast_peak;
            out.used_spill = false;
            out.used_fast_path = true;
            return out;
        }
    }

    // Stage 2: Stage 1 exceeded R -> run full multi-heuristic scheduler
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
            out.peak_live = pk;
            out.pre_squeeze_peak = pk;
            out.used_spill = false;
            out.used_fast_path = false;
            return true;
        }
        return false;
    };

    FastRng rng(rng_seed ^ splitmix64(static_cast<u64>(N * 131 + p.targets.size())));
    if (force_stage25_only) {
        // Start directly from chronological order to unit-test Stage 2.5 squeezing in isolation
        std::vector<int> chrono_ord;
        chrono_ord.reserve(N - n_sv);
        for (int u = n_sv; u < N; ++u) chrono_ord.push_back(u);
        if (try_order(chrono_ord)) return out;
    } else {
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
    }

    out.pre_squeeze_peak = best_peak;

    // ------------------------------------------------------------------------
    // Stage 2.5: Bottleneck Live-Range Squeezing Pass (R < best_peak <= R + 12)
    //   Run fast squeezing right after 16 randomized trials so 49..60 peak DAGs
    //   succeed in < 0.3 ms without burning 48 extra randomized trials!
    // ------------------------------------------------------------------------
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
            for (int i = 0; i < n_sv; ++i) {
                if (rem_tmp[i] > 0) ++live;
            }
            int pk = live;
            int pk_cnt = 0;
            int ex_sum = 0;

            for (int t = 0; t < M; ++t) {
                int u = ord[t];
                int p1 = dag[u].p1;
                int p2 = dag[u].p2;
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
                    int p1 = dag[u].p1;
                    int p2 = dag[u].p2;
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
                            int c = ord[lu];
                            pull_cands.push_back({lu - w_lo, c});
                        }
                    }
                    std::sort(pull_cands.begin(), pull_cands.end());
                    int prev_c = -1;
                    for (auto [dist, c] : pull_cands) {
                        if (c == prev_c) continue;
                        prev_c = c;
                        if (evals >= max_evals_per_pass || best_move_p.peak <= R) break;
                        int c_pos = pos_of[c];
                        int p1 = dag[c].p1;
                        int p2 = dag[c].p2;
                        int min_pos = std::max(pos_of[p1], pos_of[p2]) + 1;
                        if (min_pos <= w_lo) {
                            cand = ord;
                            std::rotate(cand.begin() + w_lo, cand.begin() + c_pos,
                                        cand.begin() + c_pos + 1);
                            test_cand();
                            if (min_pos < w_lo && best_move_p.peak > R && evals < max_evals_per_pass) {
                                cand = ord;
                                std::rotate(cand.begin() + min_pos, cand.begin() + c_pos,
                                            cand.begin() + c_pos + 1);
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
                                std::sort(sub.begin(), sub.end(), [&](int a, int b) {
                                    return pos_of[a] < pos_of[b];
                                });
                                cand.clear();
                                for (int t = 0; t < w_lo; ++t) cand.push_back(ord[t]);
                                for (int x : sub) cand.push_back(x);
                                for (int t = w_lo; t < M; ++t) {
                                    if (!in_sub[ord[t]]) cand.push_back(ord[t]);
                                }
                                test_cand();
                            }
                            for (int x : sub) in_sub[x] = 0;
                        }
                    }

                    // Move B: Defer Live-Range Opener Later + Defer 0-free leaf inside peak window
                    std::vector<std::pair<int, int>> defer_cands;
                    defer_cands.reserve(32);
                    for (int t = 0; t <= w_hi; ++t) {
                        int v = ord[t];
                        if (init_rem_consumers[v] == 0) {
                            if (t >= w_lo && w_hi + 1 < M) {
                                defer_cands.push_back({-1000 + (t - w_lo), t});
                            }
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
                                std::rotate(cand.begin() + v_pos, cand.begin() + v_pos + 1,
                                            cand.begin() + dest1 + 1);
                                test_cand();
                            }
                            if (max_pos > dest1 && best_move_p.peak > R && evals < max_evals_per_pass) {
                                cand = ord;
                                std::rotate(cand.begin() + v_pos, cand.begin() + v_pos + 1,
                                            cand.begin() + max_pos + 1);
                                test_cand();
                            }
                        } else if (v_pos < w_lo && first_use[v] <= w_hi) {
                            std::vector<int> sub = {v};
                            in_sub[v] = 1;
                            bool ok_sub = true;
                            for (size_t qh = 0; qh < sub.size() && ok_sub; ++qh) {
                                int x = sub[qh];
                                for (int z : consumers[x]) {
                                    if (pos_of[z] <= w_hi && !in_sub[z]) {
                                        if (sub.size() >= 4) {
                                            ok_sub = false;
                                            break;
                                        }
                                        in_sub[z] = 1;
                                        sub.push_back(z);
                                    }
                                }
                            }
                            if (ok_sub && sub.size() >= 2 && sub.size() <= 4) {
                                std::sort(sub.begin(), sub.end(), [&](int a, int b) {
                                    return pos_of[a] < pos_of[b];
                                });
                                cand.clear();
                                for (int t = 0; t <= w_hi; ++t) {
                                    if (!in_sub[ord[t]]) cand.push_back(ord[t]);
                                }
                                for (int x : sub) cand.push_back(x);
                                for (int t = w_hi + 1; t < M; ++t) cand.push_back(ord[t]);
                                test_cand();
                            }
                            for (int x : sub) in_sub[x] = 0;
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
                out.peak_live = pk;
                out.used_spill = false;
                out.used_fast_path = false;
                out.used_squeeze = true;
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
                        out.peak_live = pk;
                        out.used_spill = false;
                        out.used_fast_path = false;
                        out.used_squeeze = true;
                        return true;
                    }
                }
            }
        }
        return false;
    };

    if (force_stage25_only) {
        if (run_stage25_squeeze(200, 0)) return out;
    } else {
        // Fast Stage 2.5 attempt after 16 randomized trials
        if (run_stage25_squeeze(120, 60)) return out;
        // Remaining 48 randomized trials only if still > R
        for (int trial = 16; trial < 64; ++trial) {
            double noise = 0.20 + 0.14 * static_cast<double>(trial % 10);
            if (try_order(build_greedy_order(3, rng, noise))) return out;
        }
        if (run_stage25_squeeze(200, 100)) return out;
    }

    out.peak_live = best_peak;
    if (!allow_spill) return out;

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
        out.used_fast_path = false;
    }
    return out;
}

static ScheduleResult schedule_dag_to_48(const Puzzle& p, const std::vector<DagNode>& raw_dag,
                                         u64 rng_seed = 42, bool already_pruned = false,
                                         bool run_post_opt = true, bool force_stage25_only = false) {
    auto finalize = [&](ScheduleResult sr) -> ScheduleResult {
        if (!sr.valid) return sr;
        if (run_post_opt && sr.used_spill) {
            auto opt = post_cse_dce_program(p, sr.program);
            if (opt.size() < sr.program.size() && verify_program_exact(p, opt)) {
                sr.program = std::move(opt);
            }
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

    // Stage 1 fast gate (< 30 us for > 90% of DAGs!)
    if (!force_stage25_only) {
        std::vector<Instr> fast_prog;
        int fast_peak = INF_INT;
        if (fast_greedy_schedule_no_spill(p, *dedup_ptr, fast_prog, fast_peak)) {
            if (verify_program_exact(p, fast_prog)) {
                ScheduleResult sr;
                sr.valid = true;
                sr.program = std::move(fast_prog);
                sr.peak_live = fast_peak;
                sr.pre_squeeze_peak = fast_peak;
                sr.used_spill = false;
                sr.used_fast_path = true;
                return sr;
            }
        }
    }

    // Stage 2 + Stage 2.5: Full multi-heuristic + Bottleneck Live-Range Squeezing (0 spills)
    auto r1 = schedule_pruned_dag_stage2(p, *dedup_ptr, rng_seed, false, force_stage25_only);
    if (r1.valid) return finalize(std::move(r1));

    // Try no-dedup DCE DAG if raw_dag wasn't already pruned
    std::vector<DagNode> nodedup;
    if (!already_pruned && !force_stage25_only) {
        nodedup = prune_dag_only_dce(p, raw_dag);
        if (!nodedup.empty() && nodedup.size() != dedup_ptr->size()) {
            auto r2 = schedule_pruned_dag_stage2(p, nodedup, rng_seed ^ 0x55AA55AAULL, false, false);
            if (r2.valid) return finalize(std::move(r2));
        }
    }

    // Spill/Recompute fallback
    auto s1 = schedule_pruned_dag_stage2(p, *dedup_ptr, rng_seed, true, force_stage25_only);
    if (!nodedup.empty() && nodedup.size() != dedup_ptr->size()) {
        auto s2 = schedule_pruned_dag_stage2(p, nodedup, rng_seed ^ 0x55AA55AAULL, true, false);
        if (s2.valid && (!s1.valid || s2.program.size() < s1.program.size())) {
            return finalize(std::move(s2));
        }
    }
    return finalize(std::move(s1));
}

// ============================================================================
// 5. Upgrade 1 & 2: Expanded 524,288-Slot Flat R1 (8 MB) + 128 KB Blocked Bloom
//                   + R1_sorted (90k) + R1_scan (65k) + Batch R1 Signature Reuse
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

static inline u64 compute_dag_signature(const std::vector<DagNode>& dag, bool core_only) {
    u64 h = splitmix64(static_cast<u64>(dag.size()) ^ (core_only ? 0xA5A5A5A5A5A5A5A5ULL : 0x3C3C3C3C3C3C3C3CULL));
    for (const DagNode& dn : dag) {
        u64 w = dn.val ^ (static_cast<u64>(dn.p1) << 17) ^ (static_cast<u64>(dn.p2) << 33) ^
                (static_cast<u64>(dn.op) << 51);
        h = splitmix64(h ^ w);
    }
    return h;
}

struct VModIndex {
    static constexpr size_t MAX_VMOD_NODES = 320;
    static constexpr i64 MAX_VMOD_DIV = 1000000000LL;
    static constexpr size_t FILTER_WORDS = 32;  // 2048 bits = 256 B per divisor (<= 80 KB total)

    bool valid = false;
    u64 built_sig = 0;
    bool built_core_only = false;
    size_t v_count = 0;
    u64 build_count = 0;

    std::vector<uint16_t> div_aidx;
    std::vector<i64> div_vals;
    std::vector<int> div_fanout;
    std::vector<uint32_t> div_off;
    std::vector<uint64_t> entries;  // packed ((uint64_t(v % d) << 16) | v_idx), <= 320*320 = 819 KB
    std::vector<uint64_t> filters;  // num_divs * 32 uint64s (exact bitset for d<=2048, 2-hash Bloom for d>2048)

    VModIndex() {
        div_aidx.reserve(MAX_VMOD_NODES);
        div_vals.reserve(MAX_VMOD_NODES);
        div_fanout.reserve(MAX_VMOD_NODES);
        div_off.reserve(MAX_VMOD_NODES + 1);
        entries.reserve(MAX_VMOD_NODES * MAX_VMOD_NODES);
        filters.reserve(MAX_VMOD_NODES * FILTER_WORDS);
    }

    inline void invalidate() {
        valid = false;
        built_sig = 0;
    }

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
        // Fast branchless lower_bound on L1-resident <= 320-element slice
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

    void build(const std::vector<i64>& avail_vals, const std::vector<int>& avail_fanout,
               u64 sig, bool core_only) {
        if (valid && built_sig == sig && built_core_only == core_only) return;
        ++build_count;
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
        built_core_only = core_only;
        valid = true;
    }
};

struct R1Workspace {
    static constexpr size_t HT_SIZE = 524288;      // 524,288 * 16 B = 8.0 MB / thread
    static constexpr size_t HT_MASK = HT_SIZE - 1;
    static constexpr size_t R1_CAP = 220000;       // Up to 220,000 unique R1 entries
    static constexpr size_t R1_SORTED_CAP = 90000; // Up to 90,000 stratified sorted values
    static constexpr size_t R1_SCAN_CAP = 65536;   // Up to 65,536 stratified M >= 16 for MITM
    static constexpr size_t BLOOM_VR1_WORDS = 16384; // 16,384 * 8 B = 128 KB blocked Bloom (V U R1)
    static constexpr size_t BLOOM_V_WORDS = 2048;    // 2,048 * 8 B = 16 KB L1 Bloom (V_avail)

    struct Slot {
        uint64_t val = 0;
        uint32_t packed = 0;
        uint32_t epoch = 0;
    };

    std::vector<Slot> slots;
    std::vector<uint64_t> bloom_vr1;
    std::vector<uint64_t> bloom_v;
    uint32_t cur_epoch = 1;

    // Batch R1 Snapshot Reuse metadata
    u64 cached_sig = 0;
    bool cached_valid = false;
    bool cached_core_only = false;
    u64 cache_hits = 0;
    u64 cache_builds = 0;

    // Indexed V_avail (<= 1024 nodes)
    std::vector<uint16_t> avail_dag_ids;
    std::vector<i64> avail_vals;
    std::vector<int> avail_fanout;
    std::vector<uint16_t> core_avail_ids;
    std::vector<i64> v_sorted;
    std::unordered_map<i64, uint16_t> val_to_avail;

    std::vector<i64> r1_raw;
    std::vector<i64> r1_sorted;
    std::vector<i64> r1_scan;  // Stratified M >= 16 (up to 65,536, sorted ascending)
    mutable VModIndex vmod;    // Lazy cached V_mod[d] index (< 1 MB/thread, cached via cached_sig)

    R1Workspace()
        : slots(HT_SIZE),
          bloom_vr1(BLOOM_VR1_WORDS, 0ULL),
          bloom_v(BLOOM_V_WORDS, 0ULL) {
        r1_raw.reserve(R1_CAP + 64);
        r1_sorted.reserve(R1_SORTED_CAP + 64);
        r1_scan.reserve(R1_SCAN_CAP + 64);
        val_to_avail.reserve(2048);
    }

    inline void invalidate_cache() {
        cached_valid = false;
        cached_sig = 0;
        vmod.invalidate();
    }

    inline const VModIndex& ensure_vmod() const {
        if (!vmod.valid || vmod.built_sig != cached_sig || vmod.built_core_only != cached_core_only) {
            vmod.build(avail_vals, avail_fanout, cached_sig, cached_core_only);
        }
        return vmod;
    }

    // 3-bit single-word blocked Bloom for V U R1 (128 KB)
    inline void bloom_add_vr1(u64 x) {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 18) & (BLOOM_VR1_WORDS - 1));
        u64 mask = (1ULL << (h & 63ULL)) |
                   (1ULL << ((h >> 6) & 63ULL)) |
                   (1ULL << ((h >> 12) & 63ULL));
        bloom_vr1[w] |= mask;
    }

    inline bool bloom_may_have_vr1(u64 x) const {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 18) & (BLOOM_VR1_WORDS - 1));
        u64 mask = (1ULL << (h & 63ULL)) |
                   (1ULL << ((h >> 6) & 63ULL)) |
                   (1ULL << ((h >> 12) & 63ULL));
        return (bloom_vr1[w] & mask) == mask;
    }

    // 2-bit L1-resident blocked Bloom for V_avail (16 KB)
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
        const u64 sig = compute_dag_signature(dag, core_only);
        if (cached_valid && cached_sig == sig && cached_core_only == core_only) {
            ++cache_hits;
            return;
        }
        ++cache_builds;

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
        r1_scan.clear();

        const int N = static_cast<int>(dag.size());
        const int n_sv = static_cast<int>(p.starting_values.size());
        const i64 vl = p.value_limit;

        std::vector<int> fanout(N, 0);
        for (int i = n_sv; i < N; ++i) {
            ++fanout[dag[i].p1];
            if (dag[i].p2 != dag[i].p1) ++fanout[dag[i].p2];
        }
        std::unordered_set<i64> tset(p.targets.begin(), p.targets.end());

        // Prioritize starting values, targets, high-fanout hubs, small values, and log-stratified scales
        std::vector<std::pair<double, int>> scored;
        scored.reserve(N);
        std::array<int, 64> bcnt{};
        for (int i = 0; i < N; ++i) {
            i64 v = static_cast<i64>(dag[i].val);
            double sc = 0.0;
            if (i < n_sv) sc += 10000.0;
            if (tset.count(v)) sc += 320.0;
            sc += static_cast<double>(fanout[i]) * 185.0;
            if (v <= 64) sc += 250.0;
            else if (v <= 4096) sc += 120.0;
            int b = bitlen64(v);
            if (b < 64 && bcnt[b] < 4) {
                sc += 180.0;
                ++bcnt[b];
            }
            sc += static_cast<double>(i) * 0.25;
            scored.push_back({sc, i});
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });

        const int core_cap = std::min(46, std::max(4, p.registers - 2));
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

        const size_t M = avail_vals.size();
        // Fanout-biased recipe tie-breaking: prefer high-fanout backbone parents (0 marginal reg pressure)
        auto pair_qual = [&](size_t a, size_t b) -> uint8_t {
            int q = avail_fanout[a] + avail_fanout[b] + ((a == b) ? 2 : 0);
            return static_cast<uint8_t>(std::min(15, q));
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

        // 2. Pairwise ops (a < b), prioritizing starting values, targets, high-fanout hubs & log-scales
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

        // 3. Build R1_sorted (<= 90,000 log-stratified sorted values)
        if (r1_raw.size() <= R1_SORTED_CAP) {
            r1_sorted = r1_raw;
            std::sort(r1_sorted.begin(), r1_sorted.end());
        } else {
            std::array<std::vector<i64>, 64> buckets;
            int active_bands = 0;
            for (i64 v : r1_raw) {
                int b = bitlen64(v);
                if (b < 64) {
                    if (buckets[b].empty()) ++active_bands;
                    buckets[b].push_back(v);
                }
            }
            size_t per_bucket_quota = std::max<size_t>(
                1200, R1_SORTED_CAP / static_cast<size_t>(std::max(1, active_bands)));
            size_t total_selected = 0;
            for (int b = 0; b < 64; ++b) {
                auto& bk = buckets[b];
                if (bk.empty()) continue;
                if (bk.size() <= per_bucket_quota) {
                    for (i64 v : bk) {
                        if (total_selected < R1_SORTED_CAP) {
                            r1_sorted.push_back(v);
                            ++total_selected;
                        }
                    }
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

        // 4. Build R1_scan (up to 65,536 stratified multipliers M >= 16, sorted ascending)
        auto first_16 = std::lower_bound(r1_sorted.begin(), r1_sorted.end(), 16LL);
        size_t avail_ge16 = static_cast<size_t>(r1_sorted.end() - first_16);
        if (avail_ge16 <= R1_SCAN_CAP) {
            r1_scan.assign(first_16, r1_sorted.end());
        } else {
            std::array<std::vector<i64>, 64> sbuckets;
            int active = 0;
            for (auto it = first_16; it != r1_sorted.end(); ++it) {
                int b = bitlen64(*it);
                if (b < 64) {
                    if (sbuckets[b].empty()) ++active;
                    sbuckets[b].push_back(*it);
                }
            }
            size_t q_per = std::max<size_t>(
                1000, R1_SCAN_CAP / static_cast<size_t>(std::max(1, active)));
            for (int b = 0; b < 64 && r1_scan.size() < R1_SCAN_CAP; ++b) {
                auto& bk = sbuckets[b];
                if (bk.empty()) continue;
                if (bk.size() <= q_per) {
                    for (i64 v : bk) {
                        if (r1_scan.size() < R1_SCAN_CAP) r1_scan.push_back(v);
                    }
                } else {
                    size_t stride = std::max<size_t>(1, bk.size() / q_per);
                    for (size_t i = 0; i < bk.size() && r1_scan.size() < R1_SCAN_CAP; i += stride) {
                        r1_scan.push_back(bk[i]);
                    }
                }
            }
            std::sort(r1_scan.begin(), r1_scan.end());
        }

        cached_sig = sig;
        cached_core_only = core_only;
        cached_valid = true;
        vmod.invalidate();
    }
};

// ============================================================================
// 6. Upgrade 1: Rich Unbounded V_avail Target Repair Kernel +
//               Full 65k M in R1 Two-Stage Value-DAG MITM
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
    if (T < 1 || T > vl) return best;
    uint32_t pk = 0;

    auto eval_r1_fanout = [&](uint32_t packed) -> int {
        uint16_t u, v;
        uint8_t op;
        unpack_r1_recipe(packed, u, v, op);
        return ws.avail_fanout[u] + ws.avail_fanout[v];
    };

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
        if (T > v && ws.find_r1(T - v, pk)) {
            int sc = vf + eval_r1_fanout(pk);
            if (!best.found || sc > best.fanout_score) {
                best = TwoOpHit{true, pk, T - v, static_cast<int>(vi), OP_ADD, true, sc};
            }
        }
        if (static_cast<i128>(T) + v <= vl && ws.find_r1(T + v, pk)) {
            int sc = vf + eval_r1_fanout(pk);
            if (!best.found || sc > best.fanout_score) {
                best = TwoOpHit{true, pk, T + v, static_cast<int>(vi), OP_SUB, true, sc};
            }
        }
        if (v > T && ws.find_r1(v - T, pk)) {
            int sc = vf + eval_r1_fanout(pk);
            if (!best.found || sc > best.fanout_score) {
                best = TwoOpHit{true, pk, v - T, static_cast<int>(vi), OP_SUB, false, sc};
            }
        }
        if (v > 1 && (T % v) == 0 && ws.find_r1(T / v, pk)) {
            int sc = vf + eval_r1_fanout(pk);
            if (!best.found || sc > best.fanout_score) {
                best = TwoOpHit{true, pk, T / v, static_cast<int>(vi), OP_MUL, true, sc};
            }
        }
        if (v > 1 && static_cast<i128>(T) * v <= vl && ws.find_r1(T * v, pk)) {
            int sc = vf + eval_r1_fanout(pk);
            if (!best.found || sc > best.fanout_score) {
                best = TwoOpHit{true, pk, T * v, static_cast<int>(vi), OP_DIV, true, sc};
            }
        }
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

// ============================================================================
// 5.5. Upgrade 1: Amortized R2 = R1 op V Workspace + 4-Pass 16-bit LSB Radix
//                 Sort + O(|S_r2|) Two-Pointer X op Y +- Z MITM Engine
// ============================================================================

static inline uint32_t pack_r2_recipe(uint16_t r1_idx, uint8_t v_idx, uint8_t op2_code,
                                      uint8_t fan_q) {
    return static_cast<uint32_t>(r1_idx) |
           (static_cast<uint32_t>(v_idx) << 16) |
           ((static_cast<uint32_t>(op2_code) & 7U) << 24) |
           ((static_cast<uint32_t>(fan_q) & 31U) << 27);
}

static inline void unpack_r2_recipe(uint32_t pk, uint16_t& r1_idx, uint8_t& v_idx,
                                    uint8_t& op2_code, uint8_t& fan_q) {
    r1_idx = static_cast<uint16_t>(pk & 0xFFFFU);
    v_idx = static_cast<uint8_t>((pk >> 16) & 0xFFU);
    op2_code = static_cast<uint8_t>((pk >> 24) & 7U);
    fan_q = static_cast<uint8_t>((pk >> 27) & 31U);
}

static void radix_sort_u64(std::vector<uint64_t>& a, std::vector<uint64_t>& tmp,
                           std::vector<uint32_t>& cnt) {
    const size_t n = a.size();
    if (n <= 1) return;
    if (n <= 64) {
        std::sort(a.begin(), a.end());
        return;
    }

    uint64_t max_v = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] > max_v) max_v = a[i];
    }
    tmp.resize(n);
    if (cnt.size() < 65536) cnt.assign(65536, 0U);

    uint64_t* src = a.data();
    uint64_t* dst = tmp.data();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = pass * 16;
        if (pass > 0 && (max_v >> shift) == 0ULL) break;
        std::memset(cnt.data(), 0, 65536 * sizeof(uint32_t));
        for (size_t i = 0; i < n; ++i) {
            ++cnt[(src[i] >> shift) & 0xFFFFU];
        }
        uint32_t sum = 0;
        for (size_t b = 0; b < 65536; ++b) {
            uint32_t c = cnt[b];
            cnt[b] = sum;
            sum += c;
        }
        for (size_t i = 0; i < n; ++i) {
            uint64_t v = src[i];
            dst[cnt[(v >> shift) & 0xFFFFU]++] = v;
        }
        std::swap(src, dst);
    }
    if (src != a.data()) {
        a.swap(tmp);
    }
}

struct R1CompactEntry {
    uint64_t val = 0;
    uint8_t u = 0;
    uint8_t v = 0;
    uint8_t op = 0;
    uint8_t fan_q = 0;
};

struct R2Workspace {
    static constexpr size_t BLOOM_WORDS = 262144;  // 262,144 * 8 B = 2.0 MB L2 blocked Bloom
    static constexpr size_t R1_COMPACT_CAP = 65536;

    size_t ht_size = 0;
    size_t ht_mask = 0;
    std::vector<uint64_t> ht_val;   // 0 = empty slot
    std::vector<uint32_t> ht_pk;    // packed(r1_idx:16, v_idx:8, op2:3, fan_q:5)
    std::vector<uint32_t> touched_slots;
    bool full_clear_needed = false;

    std::vector<uint64_t> bloom;    // 2 MB L2-resident 3-bit blocked Bloom for V U R1 U R2
    std::vector<R1CompactEntry> r1_compact;
    std::vector<uint64_t> s_r2;     // Sorted V_avail U R1_compact U R2
    std::vector<uint64_t> s_tmp;    // Radix sort scratch
    std::vector<uint32_t> radix_cnt;

    size_t r2_count = 0;
    size_t v_count = 0;

    // Snapshot cache metadata
    u64 cached_sig = 0;
    bool cached_core_only = false;
    int cached_max_t_band = -1;
    int cached_r2_cap = -1;
    bool cached_valid = false;
    u64 build_count = 0;
    u64 cache_hits = 0;

    R2Workspace() : bloom(BLOOM_WORDS, 0ULL), radix_cnt(65536, 0U) {
        r1_compact.reserve(R1_COMPACT_CAP);
    }

    void ensure_capacity(int r2_cap) {
        size_t need = 32768;
        size_t target = static_cast<size_t>(std::max(16384, r2_cap)) * 2ULL;
        while (need < target && need < (1ULL << 23)) need <<= 1;
        if (ht_size != need) {
            ht_size = need;
            ht_mask = need - 1;
            ht_val.assign(ht_size, 0ULL);
            ht_pk.assign(ht_size, 0U);
            touched_slots.clear();
            touched_slots.reserve(std::min<size_t>(ht_size / 16 + 16, 131072));
            full_clear_needed = false;
            s_r2.reserve(static_cast<size_t>(r2_cap) + R1_COMPACT_CAP + 512);
            s_tmp.reserve(static_cast<size_t>(r2_cap) + R1_COMPACT_CAP + 512);
            cached_valid = false;
        }
    }

    inline void invalidate_cache() {
        cached_valid = false;
        cached_sig = 0;
    }

    // 3-bit single-word blocked Bloom for V U R1 U R2 (2 MB)
    inline void bloom_add(u64 x) {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 18) & (BLOOM_WORDS - 1));
        u64 mask = (1ULL << (h & 63ULL)) |
                   (1ULL << ((h >> 6) & 63ULL)) |
                   (1ULL << ((h >> 12) & 63ULL));
        bloom[w] |= mask;
    }

    inline bool bloom_may_have(u64 x) const {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 18) & (BLOOM_WORDS - 1));
        u64 mask = (1ULL << (h & 63ULL)) |
                   (1ULL << ((h >> 6) & 63ULL)) |
                   (1ULL << ((h >> 12) & 63ULL));
        return (bloom[w] & mask) == mask;
    }

    inline bool find_r2(i64 val, uint32_t& pk_out) const {
        if (val < 1 || ht_size == 0) return false;
        u64 uv = static_cast<u64>(val);
        if (!bloom_may_have(uv)) return false;
        size_t idx = static_cast<size_t>(splitmix64(uv)) & ht_mask;
        for (size_t probe = 0; probe < 24; ++probe) {
            size_t slot = (idx + probe) & ht_mask;
            uint64_t sv = ht_val[slot];
            if (sv == 0ULL) return false;
            if (sv == uv) {
                pk_out = ht_pk[slot];
                return true;
            }
        }
        return false;
    }

    void build_from_r1(const R1Workspace& ws, i64 vl, i64 max_T, int r2_cap, int n_sv,
                       std::chrono::steady_clock::time_point deadline) {
        if (r2_cap <= 0) r2_cap = 1000000;
        const int max_t_band = std::max(1, bitlen64(std::max<i64>(2, max_T)));
        if (cached_valid && cached_sig == ws.cached_sig &&
            cached_core_only == ws.cached_core_only &&
            cached_max_t_band == max_t_band && cached_r2_cap == r2_cap) {
            ++cache_hits;
            return;
        }
        ++build_count;
        ensure_capacity(r2_cap);

        // Fast reset of R2 hash table
        if (full_clear_needed) {
            std::memset(ht_val.data(), 0, ht_size * sizeof(uint64_t));
            full_clear_needed = false;
        } else {
            for (uint32_t sl : touched_slots) ht_val[sl] = 0ULL;
        }
        touched_slots.clear();
        std::memset(bloom.data(), 0, BLOOM_WORDS * sizeof(uint64_t));
        r1_compact.clear();
        s_r2.clear();
        r2_count = 0;

        v_count = std::min<size_t>(ws.avail_vals.size(), 256);
        for (size_t i = 0; i < v_count; ++i) {
            u64 uv = static_cast<u64>(ws.avail_vals[i]);
            s_r2.push_back(uv);
            bloom_add(uv);
        }

        // Build compact R1 (<= 65,536 entries with both parents in 0..v_count-1),
        // stratified and round-robin interleaved across bit-length bands!
        std::array<std::vector<R1CompactEntry>, 64> r1_bands;
        for (i64 val : ws.r1_raw) {
            uint32_t pk = 0;
            if (!ws.find_r1(val, pk)) continue;
            uint16_t u = 0, v = 0;
            uint8_t op = 0;
            unpack_r1_recipe(pk, u, v, op);
            if (u >= v_count || v >= v_count) continue;
            int fq = std::min(15, ws.avail_fanout[u] + ws.avail_fanout[v] + ((u == v) ? 2 : 0));
            int b = bitlen64(val);
            if (b < 64) {
                r1_bands[b].push_back(R1CompactEntry{static_cast<uint64_t>(val),
                                                     static_cast<uint8_t>(u),
                                                     static_cast<uint8_t>(v), op,
                                                     static_cast<uint8_t>(fq)});
            }
        }
        for (int b = 0; b < 64; ++b) {
            auto& bk = r1_bands[b];
            if (bk.size() > 1) {
                std::sort(bk.begin(), bk.end(), [](const R1CompactEntry& a, const R1CompactEntry& b) {
                    if (a.fan_q != b.fan_q) return a.fan_q > b.fan_q;
                    return a.val < b.val;
                });
            }
        }
        // Round-robin interleave across bit-length bands up to R1_COMPACT_CAP
        std::array<size_t, 64> bpos{};
        bool any_left = true;
        while (any_left && r1_compact.size() < R1_COMPACT_CAP) {
            any_left = false;
            for (int b = 0; b < 64 && r1_compact.size() < R1_COMPACT_CAP; ++b) {
                if (bpos[b] < r1_bands[b].size()) {
                    const auto& e = r1_bands[b][bpos[b]++];
                    r1_compact.push_back(e);
                    s_r2.push_back(e.val);
                    bloom_add(e.val);
                    if (bpos[b] < r1_bands[b].size()) any_left = true;
                }
            }
        }

        // Compute log-stratified per-bit-band quotas for R2 across [1..vl]:
        // Extra density in [1..4*isqrt(max_T)] (multiplicative) AND [max_T/16..vl] (additive/subtractive)!
        const int b_vl = std::min(63, std::max(1, bitlen64(vl)));
        const int b_sqrt = (max_t_band + 1) / 2;
        std::array<double, 64> bw{};
        double sum_w = 0.0;
        for (int b = 1; b <= b_vl; ++b) {
            double w = 1.0;
            if (b <= b_sqrt + 2) w += 3.0;
            if (b >= std::max(1, b_sqrt - 6) && b <= b_sqrt + 2) w += 3.0;
            if (b >= std::max(1, max_t_band - 4) && b <= b_vl) w += 3.5;
            if (b <= 20) w += 1.5;
            bw[b] = w;
            sum_w += w;
        }
        std::array<size_t, 64> band_cap{};
        std::array<size_t, 64> band_cnt{};
        const size_t cap_u = static_cast<size_t>(r2_cap);
        for (int b = 1; b <= b_vl; ++b) {
            size_t q = static_cast<size_t>(
                static_cast<double>(cap_u) * (bw[b] / std::max(1.0, sum_w)) * 1.45);
            band_cap[b] = std::min(cap_u, std::max<size_t>(2048, q));
        }

        const size_t touched_lim = ht_size / 16;
        auto try_insert_r2 = [&](i64 val, uint16_t r1_idx, uint8_t v_idx, uint8_t op2,
                                 uint8_t fan_q, bool enforce_band) {
            if (val < 1 || val > vl || r2_count >= cap_u) return;
            int b = bitlen64(val);
            if (enforce_band && b < 64 && band_cnt[b] >= band_cap[b]) return;
            if (ws.has_v(val) || ws.contains_r1(val)) return;

            u64 uv = static_cast<u64>(val);
            size_t idx = static_cast<size_t>(splitmix64(uv)) & ht_mask;
            for (size_t probe = 0; probe < 24; ++probe) {
                size_t slot = (idx + probe) & ht_mask;
                uint64_t sv = ht_val[slot];
                if (sv == 0ULL) {
                    if (r2_count >= cap_u) return;
                    ht_val[slot] = uv;
                    ht_pk[slot] = pack_r2_recipe(r1_idx, v_idx, op2, fan_q);
                    if (!full_clear_needed) {
                        if (touched_slots.size() < touched_lim) {
                            touched_slots.push_back(static_cast<uint32_t>(slot));
                        } else {
                            full_clear_needed = true;
                        }
                    }
                    ++r2_count;
                    if (b < 64) ++band_cnt[b];
                    s_r2.push_back(uv);
                    bloom_add(uv);
                    return;
                }
                if (sv == uv) {
                    // Fanout-biased recipe tie-breaking in R2
                    uint8_t old_fq = static_cast<uint8_t>((ht_pk[slot] >> 27) & 31U);
                    if (fan_q > old_fq) {
                        ht_pk[slot] = pack_r2_recipe(r1_idx, v_idx, op2, fan_q);
                    }
                    return;
                }
            }
        };

        const size_t r1_n = r1_compact.size();

        // 1. Self-ops on R1: r1 + r1 (op2=6) and r1 * r1 (op2=7)
        for (size_t ri = 0; ri < r1_n && r2_count < cap_u; ++ri) {
            i64 a = static_cast<i64>(r1_compact[ri].val);
            uint8_t fq = static_cast<uint8_t>(std::min(31, static_cast<int>(r1_compact[ri].fan_q) + 6));
            uint16_t r1i = static_cast<uint16_t>(ri);
            i128 dbl = static_cast<i128>(a) + static_cast<i128>(a);
            if (dbl <= vl) try_insert_r2(static_cast<i64>(dbl), r1i, 0, 6, fq, true);
            if (a > 1) {
                i128 sq = static_cast<i128>(a) * static_cast<i128>(a);
                if (sq <= vl) try_insert_r2(static_cast<i64>(sq), r1i, 0, 7, fq, true);
            }
        }

        // 2. Stratified binary R1 op V pass (v_idx outer loop so starting values & top hubs go first!)
        const size_t max_pair_iters = std::max<size_t>(3500000ULL, cap_u * 4ULL);
        size_t pair_iters = 0;
        const size_t must_v = std::min<size_t>(v_count, static_cast<size_t>(std::max(1, n_sv)));

        for (size_t vi = 0; vi < v_count && r2_count < cap_u; ++vi) {
            if (vi >= must_v && pair_iters >= max_pair_iters) break;
            if ((vi & 3ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;

            const i64 vb = ws.avail_vals[vi];
            const int vf = ws.avail_fanout[vi];
            const uint8_t v8 = static_cast<uint8_t>(vi);

            for (size_t ri = 0; ri < r1_n && r2_count < cap_u; ++ri) {
                if (vi >= must_v && ++pair_iters >= max_pair_iters) break;
                const auto& e = r1_compact[ri];
                const i64 va = static_cast<i64>(e.val);
                const uint16_t r1i = static_cast<uint16_t>(ri);
                const uint8_t fq = static_cast<uint8_t>(std::min(31, static_cast<int>(e.fan_q) + vf));

                i128 add128 = static_cast<i128>(va) + static_cast<i128>(vb);
                if (add128 <= vl) {
                    try_insert_r2(static_cast<i64>(add128), r1i, v8, 0, fq, true);
                }
                if (va > vb) {
                    try_insert_r2(va - vb, r1i, v8, 1, fq, true);
                    if (vb > 1 && (va % vb) == 0) {
                        try_insert_r2(va / vb, r1i, v8, 4, fq, true);
                    }
                } else if (vb > va) {
                    try_insert_r2(vb - va, r1i, v8, 2, fq, true);
                    if (va > 1 && (vb % va) == 0) {
                        try_insert_r2(vb / va, r1i, v8, 5, fq, true);
                    }
                }
                if (va > 1 && vb > 1) {
                    i128 mul128 = static_cast<i128>(va) * static_cast<i128>(vb);
                    if (mul128 <= vl) {
                        try_insert_r2(static_cast<i64>(mul128), r1i, v8, 3, fq, true);
                    }
                }
            }
        }

        // 3. Spill-fill pass (relax band caps if R2 is still below cap and time remains)
        if (r2_count < (cap_u * 85ULL) / 100ULL && pair_iters < max_pair_iters &&
            std::chrono::steady_clock::now() < deadline) {
            for (size_t vi = 0; vi < v_count && r2_count < cap_u && pair_iters < max_pair_iters; ++vi) {
                if ((vi & 3ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                const i64 vb = ws.avail_vals[vi];
                const int vf = ws.avail_fanout[vi];
                const uint8_t v8 = static_cast<uint8_t>(vi);
                for (size_t ri = 0; ri < r1_n && r2_count < cap_u && pair_iters < max_pair_iters; ++ri) {
                    ++pair_iters;
                    const auto& e = r1_compact[ri];
                    const i64 va = static_cast<i64>(e.val);
                    const uint16_t r1i = static_cast<uint16_t>(ri);
                    const uint8_t fq = static_cast<uint8_t>(std::min(31, static_cast<int>(e.fan_q) + vf));

                    i128 add128 = static_cast<i128>(va) + static_cast<i128>(vb);
                    if (add128 <= vl) try_insert_r2(static_cast<i64>(add128), r1i, v8, 0, fq, false);
                    if (va > vb) {
                        try_insert_r2(va - vb, r1i, v8, 1, fq, false);
                        if (vb > 1 && (va % vb) == 0) try_insert_r2(va / vb, r1i, v8, 4, fq, false);
                    } else if (vb > va) {
                        try_insert_r2(vb - va, r1i, v8, 2, fq, false);
                        if (va > 1 && (vb % va) == 0) try_insert_r2(vb / va, r1i, v8, 5, fq, false);
                    }
                    if (va > 1 && vb > 1) {
                        i128 mul128 = static_cast<i128>(va) * static_cast<i128>(vb);
                        if (mul128 <= vl) try_insert_r2(static_cast<i64>(mul128), r1i, v8, 3, fq, false);
                    }
                }
            }
        }

        // 4. 4-Pass 16-bit LSB Radix Sort on S_r2
        radix_sort_u64(s_r2, s_tmp, radix_cnt);
        s_r2.erase(std::unique(s_r2.begin(), s_r2.end()), s_r2.end());

        cached_sig = ws.cached_sig;
        cached_core_only = ws.cached_core_only;
        cached_max_t_band = max_t_band;
        cached_r2_cap = r2_cap;
        cached_valid = true;
    }
};

// Exact acyclic 0/1/2-op reconstruction of any x in V_avail U R1 U R2
static inline bool emit_vr1r2_steps(i64 val, const R1Workspace& ws, const R2Workspace& r2,
                                    std::vector<RepairStep>& out) {
    if (ws.has_v(val)) return true;
    uint32_t pk1 = 0;
    if (ws.find_r1(val, pk1)) {
        emit_r1_step(ws, pk1, val, out);
        return true;
    }
    uint32_t pk2 = 0;
    if (r2.find_r2(val, pk2)) {
        uint16_t r1_idx = 0;
        uint8_t v_idx = 0, op2 = 0, fq = 0;
        unpack_r2_recipe(pk2, r1_idx, v_idx, op2, fq);
        if (r1_idx >= r2.r1_compact.size()) return false;
        const auto& e = r2.r1_compact[r1_idx];
        i64 r1_v = static_cast<i64>(e.val);
        out.push_back(RepairStep{r1_v, ws.avail_vals[e.u], ws.avail_vals[e.v], e.op});
        if (op2 == 6) {
            out.push_back(RepairStep{val, r1_v, r1_v, OP_ADD});
        } else if (op2 == 7) {
            out.push_back(RepairStep{val, r1_v, r1_v, OP_MUL});
        } else {
            if (v_idx >= r2.v_count) return false;
            i64 vv = ws.avail_vals[v_idx];
            if (op2 == 0) out.push_back(RepairStep{val, r1_v, vv, OP_ADD});
            else if (op2 == 1) out.push_back(RepairStep{val, r1_v, vv, OP_SUB});
            else if (op2 == 2) out.push_back(RepairStep{val, vv, r1_v, OP_SUB});
            else if (op2 == 3) out.push_back(RepairStep{val, r1_v, vv, OP_MUL});
            else if (op2 == 4) out.push_back(RepairStep{val, r1_v, vv, OP_DIV});
            else if (op2 == 5) out.push_back(RepairStep{val, vv, r1_v, OP_DIV});
            else return false;
        }
        return true;
    }
    return false;
}

// Fast O(|S_r2|) Two-Pointer X op Y +- Z MITM Search (5..8 ops for 36..60 bit targets!)
// Runs on X = T AND up to 4 small exact-division pre-transforms X = T * d <= vl (d in V_avail, 2..16).
static void search_r2_mitm(i64 T, const R1Workspace& ws, const R2Workspace& r2, i64 vl,
                           int budget, int& best_cost, std::vector<RepairStep>& best_steps,
                           std::chrono::steady_clock::time_point deadline) {
    if (T < 1 || T > vl || budget < 3 || r2.s_r2.empty()) return;
    if (best_cost > budget + 1) best_cost = budget + 1;

    // Quick 0/1/2-op direct check in V U R1 U R2
    if (r2.bloom_may_have(static_cast<u64>(T))) {
        std::vector<RepairStep> raw;
        if (emit_vr1r2_steps(T, ws, r2, raw)) {
            std::vector<RepairStep> clean;
            int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
            if (c < best_cost) {
                best_cost = c;
                best_steps = std::move(clean);
            }
            if (best_cost <= 2) return;
        }
    }

    const auto& S = r2.s_r2;
    const int M = static_cast<int>(S.size());

    auto commit_exact = [&](i64 a, i64 b, uint8_t op_ab, i64 X, i64 d) {
        std::vector<RepairStep> raw;
        raw.reserve(8);
        if (!emit_vr1r2_steps(a, ws, r2, raw)) return;
        if (b != a && !emit_vr1r2_steps(b, ws, r2, raw)) return;
        raw.push_back(RepairStep{X, a, b, op_ab});
        if (d > 1) raw.push_back(RepairStep{T, X, d, OP_DIV});
        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
        if (c < best_cost) {
            best_cost = c;
            best_steps = std::move(clean);
        }
    };

    auto probe_residual = [&](i64 a, i64 b, uint8_t op_ab, i64 ab_val, i64 X, i64 d) {
        if (ab_val < 1 || ab_val > vl || ab_val == X) return;
        const i64 rem = (ab_val > X) ? (ab_val - X) : (X - ab_val);
        // Ultra-fast 2 MB L2 Bloom filter rejection (>99.5% filtered in ~3 ns!)
        if (!r2.bloom_may_have(static_cast<u64>(rem))) return;

        // Verify exact membership in V U R1 U R2
        int c_rem = -1;
        uint32_t dummy_pk = 0;
        if (ws.has_v(rem)) c_rem = 0;
        else if (ws.find_r1(rem, dummy_pk)) c_rem = 1;
        else if (r2.find_r2(rem, dummy_pk)) c_rem = 2;
        if (c_rem < 0) return;

        const int div_op = (d > 1) ? 1 : 0;
        if (c_rem + 2 + div_op >= best_cost) return;

        std::vector<RepairStep> raw;
        raw.reserve(10);
        if (!emit_vr1r2_steps(a, ws, r2, raw)) return;
        if (b != a && !emit_vr1r2_steps(b, ws, r2, raw)) return;
        raw.push_back(RepairStep{ab_val, a, b, op_ab});
        if (!emit_vr1r2_steps(rem, ws, r2, raw)) return;
        raw.push_back(RepairStep{X, ab_val, rem, (ab_val > X) ? OP_SUB : OP_ADD});
        if (d > 1) raw.push_back(RepairStep{T, X, d, OP_DIV});

        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
        if (c < best_cost) {
            best_cost = c;
            best_steps = std::move(clean);
        }
    };

    // Build X candidates: X = T + up to 4 small exact-division pre-transforms X = T * d <= vl (d in 2..16)
    std::vector<std::pair<i64, i64>> x_cands;
    x_cands.reserve(5);
    x_cands.push_back({T, 1});
    if (budget >= 6 && best_cost > 4) {
        for (i64 d : ws.v_sorted) {
            if (d < 2) continue;
            if (d > 16) break;
            i128 xd = static_cast<i128>(T) * static_cast<i128>(d);
            if (xd > static_cast<i128>(vl)) break;
            x_cands.push_back({static_cast<i64>(xd), d});
            if (x_cands.size() >= 5) break;
        }
    }

    const bool extra_neighbor_probe = (M <= 8192);

    for (size_t xi = 0; xi < x_cands.size(); ++xi) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        const i64 X = x_cands[xi].first;
        const i64 d = x_cands[xi].second;
        const int div_op = (d > 1) ? 1 : 0;
        if (best_cost <= 3 + div_op) break;
        const u128 X128 = static_cast<u128>(X);
        const u128 vl128 = static_cast<u128>(vl);

        // 1. Multiplicative Two-Pointer: S[i] * S[j] ~= X (i up, j down)
        {
            auto ub = std::upper_bound(S.begin(), S.end(), static_cast<uint64_t>(X));
            int j = static_cast<int>(ub - S.begin()) - 1;
            if (j >= M) j = M - 1;
            int i = 0;
            while (i <= j && best_cost > 3 + div_op) {
                if ((i & 8191) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                const uint64_t si = S[i];
                if (si < 2ULL) {
                    ++i;
                    continue;
                }
                const u128 si128 = static_cast<u128>(si);
                while (j >= i && si128 * static_cast<u128>(S[j]) > X128) {
                    --j;
                }
                if (j < i) {
                    u128 psq = si128 * si128;
                    if (psq <= vl128) {
                        probe_residual(static_cast<i64>(si), static_cast<i64>(si), OP_MUL,
                                       static_cast<i64>(psq), X, d);
                    }
                    break;
                }
                const u128 p_lo = si128 * static_cast<u128>(S[j]);
                if (p_lo == X128) {
                    commit_exact(static_cast<i64>(si), static_cast<i64>(S[j]), OP_MUL, X, d);
                } else {
                    probe_residual(static_cast<i64>(si), static_cast<i64>(S[j]), OP_MUL,
                                   static_cast<i64>(p_lo), X, d);
                    if (j + 1 < M) {
                        const u128 p_hi = si128 * static_cast<u128>(S[j + 1]);
                        if (p_hi <= vl128) {
                            probe_residual(static_cast<i64>(si), static_cast<i64>(S[j + 1]), OP_MUL,
                                           static_cast<i64>(p_hi), X, d);
                        }
                    }
                }
                ++i;
            }
        }
        if (best_cost <= 3 + div_op || std::chrono::steady_clock::now() >= deadline) continue;
        // For exact-div pre-transforms (xi >= 2), skip additive/subtractive when S_r2 is huge
        if (xi >= 2 && M > 100000) continue;

        // 2. Additive Two-Pointer: S[i] + S[j] ~= X (i up, j down)
        {
            auto ub = std::upper_bound(S.begin(), S.end(), static_cast<uint64_t>(X));
            int j = static_cast<int>(ub - S.begin()) - 1;
            if (j >= M) j = M - 1;
            int i = 0;
            while (i <= j && best_cost > 3 + div_op) {
                if ((i & 8191) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                const uint64_t si = S[i];
                const u128 si128 = static_cast<u128>(si);
                while (j >= i && si128 + static_cast<u128>(S[j]) > X128) {
                    --j;
                }
                if (j < i) {
                    u128 s2 = si128 + si128;
                    if (s2 <= vl128) {
                        probe_residual(static_cast<i64>(si), static_cast<i64>(si), OP_ADD,
                                       static_cast<i64>(s2), X, d);
                    }
                    if (i + 1 < M) {
                        u128 s2n = si128 + static_cast<u128>(S[i + 1]);
                        if (s2n <= vl128) {
                            probe_residual(static_cast<i64>(si), static_cast<i64>(S[i + 1]), OP_ADD,
                                           static_cast<i64>(s2n), X, d);
                        }
                    }
                    break;
                }
                const u128 s_lo = si128 + static_cast<u128>(S[j]);
                if (s_lo == X128) {
                    commit_exact(static_cast<i64>(si), static_cast<i64>(S[j]), OP_ADD, X, d);
                } else {
                    probe_residual(static_cast<i64>(si), static_cast<i64>(S[j]), OP_ADD,
                                   static_cast<i64>(s_lo), X, d);
                    if (j + 1 < M) {
                        const u128 s_hi = si128 + static_cast<u128>(S[j + 1]);
                        if (s_hi <= vl128) {
                            probe_residual(static_cast<i64>(si), static_cast<i64>(S[j + 1]), OP_ADD,
                                           static_cast<i64>(s_hi), X, d);
                        }
                    }
                    if (extra_neighbor_probe) {
                        if (j - 1 >= i) {
                            probe_residual(static_cast<i64>(si), static_cast<i64>(S[j - 1]), OP_ADD,
                                           static_cast<i64>(si128 + static_cast<u128>(S[j - 1])), X, d);
                        }
                        if (j + 2 < M) {
                            u128 sh2 = si128 + static_cast<u128>(S[j + 2]);
                            if (sh2 <= vl128) {
                                probe_residual(static_cast<i64>(si), static_cast<i64>(S[j + 2]),
                                               OP_ADD, static_cast<i64>(sh2), X, d);
                            }
                        }
                    }
                }
                ++i;
            }
        }
        if (best_cost <= 3 + div_op || std::chrono::steady_clock::now() >= deadline) continue;

        // 3. Subtractive Two-Pointer: S[j] - S[i] ~= X (i up, j up)
        {
            auto lb = std::lower_bound(S.begin(), S.end(), static_cast<uint64_t>(X));
            int j = static_cast<int>(lb - S.begin());
            int i = 0;
            while (i < M && j < M && best_cost > 3 + div_op) {
                if ((i & 8191) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                const u128 need = static_cast<u128>(S[i]) + X128;
                while (j < M && static_cast<u128>(S[j]) < need) {
                    ++j;
                }
                if (j >= M) {
                    if (M - 1 > i && S[M - 1] > S[i]) {
                        probe_residual(static_cast<i64>(S[M - 1]), static_cast<i64>(S[i]), OP_SUB,
                                       static_cast<i64>(S[M - 1] - S[i]), X, d);
                    }
                    break;
                }
                if (static_cast<u128>(S[j]) == need) {
                    commit_exact(static_cast<i64>(S[j]), static_cast<i64>(S[i]), OP_SUB, X, d);
                } else {
                    if (S[j] > S[i]) {
                        probe_residual(static_cast<i64>(S[j]), static_cast<i64>(S[i]), OP_SUB,
                                       static_cast<i64>(S[j] - S[i]), X, d);
                    }
                    if (j > 0 && j - 1 > i && S[j - 1] > S[i]) {
                        probe_residual(static_cast<i64>(S[j - 1]), static_cast<i64>(S[i]), OP_SUB,
                                       static_cast<i64>(S[j - 1] - S[i]), X, d);
                    }
                }
                ++i;
            }
        }
    }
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

    // 1. Addition: a + b == T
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

    // 2. Subtraction: a - b == T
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

    // 3. Multiplication: a * b == T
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

    // 4. Exact Division: a / b == T -> a = b * T <= vl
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

// ============================================================================
// Upgrade 1 Core: Full 65k M in R1 Two-Stage Value-DAG MITM Scan
// ============================================================================

struct MitmPreSeed {
    i64 seed_val = 0;
    int base_cost = 0;
    std::vector<RepairStep> suffix;  // Forward steps assuming seed_val is available -> T
};

static void scan_two_stage_r1_mitm(
    i64 T, const R1Workspace& ws, i64 vl, int budget, int& best_cost,
    std::vector<RepairStep>& best_steps, std::vector<MitmPreSeed>& pre_seeds_out,
    FactorCache& fcache, std::chrono::steady_clock::time_point deadline) {
    pre_seeds_out.clear();
    if (best_cost <= 3 || budget < 4 || ws.r1_scan.empty()) return;

    struct HitCand {
        i64 seed_val = 0;
        i64 M = 0;
        i64 other = 0;
        i64 d = 1;
        uint32_t m_pk = 0;
        uint32_t other_pk = 0;
        uint8_t other_in_r1 = 0;
        uint8_t is_sub = 0;
        uint8_t is_dir_b = 0;
        uint8_t q_is_two_add = 0;
        uint8_t checked_2op = 0;
        int base_cost = 0;
        double rank = 0.0;
    };

    auto commit_raw = [&](const std::vector<RepairStep>& raw) {
        if (static_cast<int>(raw.size()) >= best_cost) return;
        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
        if (c < best_cost) {
            best_cost = c;
            best_steps = std::move(clean);
        }
    };

    auto build_suffix = [&](const HitCand& h, std::vector<RepairStep>& out) {
        out.clear();
        out.reserve(6);
        emit_r1_step(ws, h.m_pk, h.M, out);
        i64 q = h.is_dir_b ? h.other : h.seed_val;
        i64 rem = h.is_dir_b ? h.seed_val : h.other;

        if (h.is_dir_b) {
            if (h.other_in_r1 && !h.q_is_two_add && q != h.M) {
                emit_r1_step(ws, h.other_pk, q, out);
            }
        } else {
            if (rem > 0 && h.other_in_r1) {
                emit_r1_step(ws, h.other_pk, rem, out);
            }
        }

        i64 prod = 0;
        if (h.q_is_two_add) {
            prod = h.M + h.M;
            out.push_back(RepairStep{prod, h.M, h.M, OP_ADD});
        } else {
            prod = q * h.M;
            out.push_back(RepairStep{prod, q, h.M, OP_MUL});
        }

        i64 X = prod;
        if (rem > 0) {
            if (!h.is_sub) {
                X = prod + rem;
                out.push_back(RepairStep{X, prod, rem, OP_ADD});
            } else {
                X = prod - rem;
                out.push_back(RepairStep{X, prod, rem, OP_SUB});
            }
        }
        if (h.d > 1) {
            out.push_back(RepairStep{X / h.d, X, h.d, OP_DIV});
        }
    };

    auto commit_hit_with_prefix = [&](const HitCand& h, const std::vector<RepairStep>& prefix) {
        std::vector<RepairStep> raw = prefix;
        std::vector<RepairStep> suf;
        build_suffix(h, suf);
        raw.insert(raw.end(), suf.begin(), suf.end());
        commit_raw(raw);
    };

    // Build X candidates: X = T AND up to 6 best exact-division pre-transforms X = T * d <= vl
    std::vector<std::pair<i64, i64>> x_cands;
    x_cands.reserve(7);
    x_cands.push_back({T, 1});
    if (budget >= 4 && best_cost > 4) {
        for (i64 d : ws.v_sorted) {
            if (d < 2) continue;
            i128 xd = static_cast<i128>(T) * d;
            if (xd > vl) break;  // v_sorted is ascending!
            x_cands.push_back({static_cast<i64>(xd), d});
            if (x_cands.size() >= 7) break;
        }
    }

    std::vector<HitCand> hit_qs;
    std::vector<HitCand> hit_rems;
    hit_qs.reserve(512);
    hit_rems.reserve(256);

    const auto& R1scan = ws.r1_scan;

    for (size_t xi = 0; xi < x_cands.size(); ++xi) {
        if (best_cost <= 3 || std::chrono::steady_clock::now() >= deadline) break;
        const i64 X = x_cands[xi].first;
        const i64 d = x_cands[xi].second;
        const int div_op = (d > 1) ? 1 : 0;
        if (div_op && best_cost <= 4) break;

        auto ub = std::upper_bound(R1scan.begin(), R1scan.end(), X);
        int hi_idx = static_cast<int>(ub - R1scan.begin()) - 1;
        if (hi_idx < 0) continue;

        // Primary X = T scans ALL <= 65,536 M in R1_scan; pre-transforms scan all if <= 36k else stride
        int stride = 1;
        if (xi > 0) {
            int max_m = (xi <= 2) ? 36000 : 24000;
            if (hi_idx + 1 > max_m) stride = (hi_idx + 1 + max_m - 1) / max_m;
        }

        int dir_a_2op_budget = (xi == 0) ? 360 : 90;
        int dir_b_2op_budget = (xi == 0) ? 240 : 60;

        // Iterate descending M so largest M (smallest q, highest shrinkage, lowest noise) come FIRST!
        for (int idx = hi_idx; idx >= 0; idx -= stride) {
            if ((idx & 4095) == 0 && std::chrono::steady_clock::now() >= deadline) break;
            if (best_cost <= 3 + div_op) break;

            const i64 M = R1scan[static_cast<size_t>(idx)];
            const i64 q = X / M;
            if (q < 1) continue;
            const i64 rem = X - q * M;

            // --- Case 1: Exact multiple rem == 0 (X = q * M) ---
            if (rem == 0) {
                if (q >= 2) {
                    int base_c = 1 + 1 + div_op;
                    if (base_c < best_cost) {
                        uint32_t mpk = 0;
                        if (ws.find_r1(M, mpk)) {
                            HitCand hc{q, M, 0, d, mpk, 0, 0, 0, 0, 0, 0, base_c,
                                       static_cast<double>(base_c) + bitlen64(q) / 5.5};
                            if (q == 2) {
                                hc.q_is_two_add = 1;
                                commit_hit_with_prefix(hc, {});
                            } else if (ws.has_v(q)) {
                                commit_hit_with_prefix(hc, {});
                            } else {
                                uint32_t qpk = 0;
                                if (base_c + (q == M ? 0 : 1) < best_cost && ws.find_r1(q, qpk)) {
                                    std::vector<RepairStep> pref;
                                    if (q != M) emit_r1_step(ws, qpk, q, pref);
                                    commit_hit_with_prefix(hc, pref);
                                } else if (base_c + 2 < best_cost && dir_a_2op_budget > 0) {
                                    --dir_a_2op_budget;
                                    hc.checked_2op = 1;
                                    TwoOpHit h2 = check_2op_on_ws(q, ws, vl);
                                    if (h2.found) {
                                        std::vector<RepairStep> pref;
                                        emit_2op_steps(ws, q, h2, pref);
                                        commit_hit_with_prefix(hc, pref);
                                    }
                                }
                                if (base_c + 3 <= budget && hit_qs.size() < 2048) {
                                    hit_qs.push_back(hc);
                                }
                            }
                        }
                    }
                }
                continue;
            }

            // --- Case 2: Direction A (floor: X = q * M + rem, rem in V U R1) ---
            if (q >= 2 && ws.bloom_may_have_vr1(static_cast<u64>(rem))) {
                int c_r = -1;
                uint32_t rpk = 0;
                if (ws.has_v(rem)) c_r = 0;
                else if (ws.find_r1(rem, rpk)) c_r = 1;

                if (c_r >= 0) {
                    int base_c = 1 + 1 + c_r + 1 + div_op;
                    if (base_c < best_cost) {
                        uint32_t mpk = 0;
                        if (ws.find_r1(M, mpk)) {
                            HitCand hc{q, M, rem, d, mpk, rpk, static_cast<uint8_t>(c_r), 0, 0, 0, 0,
                                       base_c, static_cast<double>(base_c) + bitlen64(q) / 5.5};
                            if (q == 2) {
                                hc.q_is_two_add = 1;
                                commit_hit_with_prefix(hc, {});
                            } else if (ws.has_v(q)) {
                                commit_hit_with_prefix(hc, {});
                            } else {
                                uint32_t qpk = 0;
                                if (base_c + (q == M ? 0 : 1) < best_cost && ws.find_r1(q, qpk)) {
                                    std::vector<RepairStep> pref;
                                    if (q != M) emit_r1_step(ws, qpk, q, pref);
                                    commit_hit_with_prefix(hc, pref);
                                } else if (base_c + 2 < best_cost && dir_a_2op_budget > 0) {
                                    --dir_a_2op_budget;
                                    hc.checked_2op = 1;
                                    TwoOpHit h2 = check_2op_on_ws(q, ws, vl);
                                    if (h2.found) {
                                        std::vector<RepairStep> pref;
                                        emit_2op_steps(ws, q, h2, pref);
                                        commit_hit_with_prefix(hc, pref);
                                    }
                                }
                                if (base_c + 3 <= budget && hit_qs.size() < 2048) {
                                    hit_qs.push_back(hc);
                                }
                            }
                        }
                    }
                }
            }

            // --- Case 3: Direction A (ceil: X = q2 * M - rem2, X + rem2 <= vl, rem2 in V U R1) ---
            const i64 q2 = q + 1;
            const i64 rem2 = M - rem;
            const bool ceil_ok = (static_cast<i128>(X) + static_cast<i128>(rem2) <= vl);
            if (ceil_ok && ws.bloom_may_have_vr1(static_cast<u64>(rem2))) {
                int c_r2 = -1;
                uint32_t rpk2 = 0;
                if (ws.has_v(rem2)) c_r2 = 0;
                else if (ws.find_r1(rem2, rpk2)) c_r2 = 1;

                if (c_r2 >= 0) {
                    int base_c = 1 + 1 + c_r2 + 1 + div_op;
                    if (base_c < best_cost) {
                        uint32_t mpk = 0;
                        if (ws.find_r1(M, mpk)) {
                            HitCand hc{q2, M, rem2, d, mpk, rpk2, static_cast<uint8_t>(c_r2), 1, 0, 0, 0,
                                       base_c, static_cast<double>(base_c) + bitlen64(q2) / 5.5};
                            if (q2 == 2) {
                                hc.q_is_two_add = 1;
                                commit_hit_with_prefix(hc, {});
                            } else if (ws.has_v(q2)) {
                                commit_hit_with_prefix(hc, {});
                            } else {
                                uint32_t qpk2 = 0;
                                if (base_c + (q2 == M ? 0 : 1) < best_cost && ws.find_r1(q2, qpk2)) {
                                    std::vector<RepairStep> pref;
                                    if (q2 != M) emit_r1_step(ws, qpk2, q2, pref);
                                    commit_hit_with_prefix(hc, pref);
                                } else if (base_c + 2 < best_cost && dir_a_2op_budget > 0) {
                                    --dir_a_2op_budget;
                                    hc.checked_2op = 1;
                                    TwoOpHit h2 = check_2op_on_ws(q2, ws, vl);
                                    if (h2.found) {
                                        std::vector<RepairStep> pref;
                                        emit_2op_steps(ws, q2, h2, pref);
                                        commit_hit_with_prefix(hc, pref);
                                    }
                                }
                                if (base_c + 3 <= budget && hit_qs.size() < 2048) {
                                    hit_qs.push_back(hc);
                                }
                            }
                        }
                    }
                }
            }

            // --- Case 4: Direction B (floor: q in V U R1 -> check rem in V, R1, R1 op V) ---
            if (q >= 2 && (q == 2 || ws.bloom_may_have_vr1(static_cast<u64>(q)))) {
                int c_q = -1;
                uint32_t qpk = 0;
                uint8_t two_add = 0;
                if (q == 2 && !ws.has_v(2)) {
                    c_q = 0;
                    two_add = 1;
                } else if (ws.has_v(q)) {
                    c_q = 0;
                } else if (ws.find_r1(q, qpk)) {
                    c_q = (q == M) ? 0 : 1;
                }

                if (c_q >= 0) {
                    int base_c = 1 + c_q + 1 + 1 + div_op;
                    if (base_c < best_cost) {
                        uint32_t mpk = 0;
                        if (ws.find_r1(M, mpk)) {
                            HitCand hc{rem, M, q, d, mpk, qpk, static_cast<uint8_t>(c_q), 0, 1,
                                       two_add, 0, base_c,
                                       static_cast<double>(base_c) + bitlen64(rem) / 5.5};
                            if (ws.has_v(rem)) {
                                commit_hit_with_prefix(hc, {});
                            } else {
                                uint32_t rpk = 0;
                                if (base_c + 1 < best_cost && ws.find_r1(rem, rpk)) {
                                    std::vector<RepairStep> pref;
                                    emit_r1_step(ws, rpk, rem, pref);
                                    commit_hit_with_prefix(hc, pref);
                                } else if (base_c + 2 < best_cost && dir_b_2op_budget > 0) {
                                    --dir_b_2op_budget;
                                    hc.checked_2op = 1;
                                    TwoOpHit h2 = check_2op_on_ws(rem, ws, vl);
                                    if (h2.found) {
                                        std::vector<RepairStep> pref;
                                        emit_2op_steps(ws, rem, h2, pref);
                                        commit_hit_with_prefix(hc, pref);
                                    }
                                }
                                if (rem < X / 4 && base_c + 3 <= budget && hit_rems.size() < 512) {
                                    hit_rems.push_back(hc);
                                }
                            }
                        }
                    }
                }
            }

            // --- Case 5: Direction B (ceil: q2 in V U R1, X + rem2 <= vl -> check rem2 in V, R1, R1 op V) ---
            if (ceil_ok && (q2 == 2 || ws.bloom_may_have_vr1(static_cast<u64>(q2)))) {
                int c_q2 = -1;
                uint32_t qpk2 = 0;
                uint8_t two_add = 0;
                if (q2 == 2 && !ws.has_v(2)) {
                    c_q2 = 0;
                    two_add = 1;
                } else if (ws.has_v(q2)) {
                    c_q2 = 0;
                } else if (ws.find_r1(q2, qpk2)) {
                    c_q2 = (q2 == M) ? 0 : 1;
                }

                if (c_q2 >= 0) {
                    int base_c = 1 + c_q2 + 1 + 1 + div_op;
                    if (base_c < best_cost) {
                        uint32_t mpk = 0;
                        if (ws.find_r1(M, mpk)) {
                            HitCand hc{rem2, M, q2, d, mpk, qpk2, static_cast<uint8_t>(c_q2), 1, 1,
                                       two_add, 0, base_c,
                                       static_cast<double>(base_c) + bitlen64(rem2) / 5.5};
                            if (ws.has_v(rem2)) {
                                commit_hit_with_prefix(hc, {});
                            } else {
                                uint32_t rpk2 = 0;
                                if (base_c + 1 < best_cost && ws.find_r1(rem2, rpk2)) {
                                    std::vector<RepairStep> pref;
                                    emit_r1_step(ws, rpk2, rem2, pref);
                                    commit_hit_with_prefix(hc, pref);
                                } else if (base_c + 2 < best_cost && dir_b_2op_budget > 0) {
                                    --dir_b_2op_budget;
                                    hc.checked_2op = 1;
                                    TwoOpHit h2 = check_2op_on_ws(rem2, ws, vl);
                                    if (h2.found) {
                                        std::vector<RepairStep> pref;
                                        emit_2op_steps(ws, rem2, h2, pref);
                                        commit_hit_with_prefix(hc, pref);
                                    }
                                }
                                if (rem2 < X / 4 && base_c + 3 <= budget && hit_rems.size() < 512) {
                                    hit_rems.push_back(hc);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // ========================================================================
    // Stage 2: Top ~40 Hit Quotients (R1 op R1 / Pollard's Rho + Beam Seeding)
    // ========================================================================
    auto dedup_top = [](std::vector<HitCand>& vec, size_t max_keep) {
        std::sort(vec.begin(), vec.end(), [](const HitCand& a, const HitCand& b) {
            if (a.rank != b.rank) return a.rank < b.rank;
            if (a.base_cost != b.base_cost) return a.base_cost < b.base_cost;
            return a.seed_val < b.seed_val;
        });
        std::vector<HitCand> out;
        out.reserve(max_keep);
        std::unordered_set<i64> seen_sv;
        seen_sv.reserve(max_keep * 2 + 8);
        for (const auto& h : vec) {
            if (seen_sv.insert(h.seed_val).second) {
                out.push_back(h);
                if (out.size() >= max_keep) break;
            }
        }
        vec = std::move(out);
    };

    dedup_top(hit_qs, 40);
    dedup_top(hit_rems, 16);

    for (size_t i = 0; i < hit_qs.size(); ++i) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        const HitCand& hq = hit_qs[i];
        i64 q = hq.seed_val;
        if (hq.base_cost + 2 >= best_cost) continue;

        // Ensure 2-op check was run on every top-40 hit_q
        if (!hq.checked_2op) {
            TwoOpHit h2 = check_2op_on_ws(q, ws, vl);
            if (h2.found) {
                std::vector<RepairStep> pref;
                emit_2op_steps(ws, q, h2, pref);
                commit_hit_with_prefix(hq, pref);
                if (hq.base_cost + 3 >= best_cost) continue;
            }
        }

        if (hq.base_cost + 3 < best_cost && hq.base_cost + 3 <= budget) {
            // 2a. Fast neighbor check in R1_sorted for q = r1_a +- r1_b
            bool hit_3op = false;
            if (!ws.r1_sorted.empty()) {
                auto it = std::lower_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), q);
                for (int dir = 0; dir < 2 && !hit_3op; ++dir) {
                    auto jt = it;
                    for (int stp = 0; stp < 6; ++stp) {
                        if (dir == 0) {
                            if (jt == ws.r1_sorted.end()) break;
                        } else {
                            if (jt == ws.r1_sorted.begin()) break;
                            --jt;
                        }
                        i64 a = *jt;
                        i64 dval = (a > q) ? (a - q) : (q - a);
                        uint32_t pka = 0, pkd = 0;
                        if (dval > 0 && ws.find_r1(dval, pkd) && ws.find_r1(a, pka)) {
                            std::vector<RepairStep> pref;
                            emit_r1_step(ws, pka, a, pref);
                            if (dval != a) emit_r1_step(ws, pkd, dval, pref);
                            pref.push_back(RepairStep{q, a, dval, (a > q) ? OP_SUB : OP_ADD});
                            commit_hit_with_prefix(hq, pref);
                            hit_3op = true;
                            break;
                        }
                        if (dir == 0) ++jt;
                    }
                }
            }

            // 2b. Pollard's Rho factor pair A * B = q with A, B in V U R1
            if (!hit_3op && hq.base_cost + 3 < best_cost && q >= 16 && q < (1LL << 54)) {
                const auto& pf = fcache.factor(static_cast<u64>(q), 100);
                if (pf.size() >= 2 && pf.size() <= 14) {
                    std::vector<i64> divs = {1};
                    divs.reserve(48);
                    for (u64 pr : pf) {
                        size_t sz = divs.size();
                        for (size_t k = 0; k < sz && divs.size() < 48; ++k) {
                            i128 nv = static_cast<i128>(divs[k]) * pr;
                            if (nv <= q && nv <= vl) divs.push_back(static_cast<i64>(nv));
                        }
                    }
                    for (i64 A : divs) {
                        if (A <= 1 || static_cast<i128>(A) * A > q) continue;
                        i64 B = q / A;
                        if (B <= 1 || A * B != q) continue;
                        int ca = ws.has_v(A) ? 0 : (ws.contains_r1(A) ? 1 : 9);
                        int cb = ws.has_v(B) ? 0 : (ws.contains_r1(B) ? 1 : 9);
                        if (ca + cb + 1 + hq.base_cost < best_cost) {
                            std::vector<RepairStep> pref;
                            uint32_t pk = 0;
                            if (ca == 1 && ws.find_r1(A, pk)) emit_r1_step(ws, pk, A, pref);
                            if (cb == 1 && B != A && ws.find_r1(B, pk)) emit_r1_step(ws, pk, B, pref);
                            pref.push_back(RepairStep{q, A, B, OP_MUL});
                            commit_hit_with_prefix(hq, pref);
                            hit_3op = true;
                            break;
                        }
                    }
                }
            }

            // 2c. Full exact R1 op R1 two-pointer scan on top 6 smallest hit_qs
            if (!hit_3op && i < 6 && hq.base_cost + 3 < best_cost &&
                std::chrono::steady_clock::now() < deadline) {
                int sub_best = 4;
                std::vector<RepairStep> sub_steps;
                scan_r1_op_r1_mitm(q, ws, vl, sub_best, sub_steps, false);
                if (sub_best <= 3) {
                    commit_hit_with_prefix(hq, sub_steps);
                }
            }
        }

        // Export as pre-shrunk multi-root seed for backward beam!
        if (hq.base_cost + 1 < best_cost) {
            MitmPreSeed ps;
            ps.seed_val = hq.seed_val;
            ps.base_cost = hq.base_cost;
            build_suffix(hq, ps.suffix);
            pre_seeds_out.push_back(std::move(ps));
        }
    }

    for (const auto& hr : hit_rems) {
        if (hr.base_cost + 1 < best_cost) {
            MitmPreSeed ps;
            ps.seed_val = hr.seed_val;
            ps.base_cost = hr.base_cost;
            build_suffix(hr, ps.suffix);
            pre_seeds_out.push_back(std::move(ps));
        }
    }
}

enum RepairBackType : uint8_t {
    RBT_ROOT = 0,
    RBT_MITM_SEED,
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
    RBT_V_SUB_QMUL,
    RBT_CONG_R1_ADD,
    RBT_CONG_R1_RSUB,
    RBT_CONG_R1_SUB,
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

struct RepairOpts {
    int beam_w = 1200;
    bool enable_cong_v = true;
    bool enable_cong_r1 = true;
    bool enable_shift_factor = false;
    bool enable_r1_mitm = true;
    int r1_cong_divs_root = 80;
    int r1_cong_divs_beam = 40;
    int r1_cong_beam_nodes = 16;
    const R2Workspace* r2_ws = nullptr;
};

static inline double approx_val_cost_ws(i64 d, const R1Workspace& ws) {
    if (d <= 0) return 0.0;
    if (ws.has_v(d)) return 0.0;
    if (ws.contains_r1(d)) return 1.0;
    if (d <= 32) return 2.0;
    return std::max(2.0, static_cast<double>(bitlen64(d)) / 5.4);
}

// ============================================================================
// Upgrade 2 Helper: Select up to ~80 best divisors d in V_mod (16 <= d <= 10^9)
//                   spanning [16 .. isqrt(x)*4] + large divisors up to 10^9
// ============================================================================
static std::vector<size_t> select_r1_cong_divisors(const VModIndex& vmod, i64 x, int max_divs) {
    std::vector<size_t> all_ge16;
    all_ge16.reserve(vmod.div_vals.size());
    for (size_t di = 0; di < vmod.div_vals.size(); ++di) {
        if (vmod.div_vals[di] >= 16 && vmod.div_vals[di] <= VModIndex::MAX_VMOD_DIV) {
            all_ge16.push_back(di);
        }
    }
    if (static_cast<int>(all_ge16.size()) <= max_divs) {
        std::sort(all_ge16.begin(), all_ge16.end(), [&](size_t a, size_t b) {
            if (vmod.div_vals[a] != vmod.div_vals[b]) return vmod.div_vals[a] > vmod.div_vals[b];
            return a < b;
        });
        return all_ge16;
    }

    const i64 hi_pref = std::min<i64>(VModIndex::MAX_VMOD_DIV,
                                      std::max<i64>(256LL, exact_isqrt(std::max<i64>(16, x)) * 4LL));
    std::array<std::vector<size_t>, 32> pref_bands;
    std::vector<size_t> hi_extra;
    int active_pref = 0;
    for (size_t di : all_ge16) {
        i64 d = vmod.div_vals[di];
        if (d <= hi_pref) {
            int b = std::min(31, bitlen64(d));
            if (pref_bands[b].empty()) ++active_pref;
            pref_bands[b].push_back(di);
        } else {
            hi_extra.push_back(di);
        }
    }
    for (int b = 0; b < 32; ++b) {
        auto& bk = pref_bands[b];
        if (bk.size() > 1) {
            std::sort(bk.begin(), bk.end(), [&](size_t a, size_t c) {
                if (vmod.div_fanout[a] != vmod.div_fanout[c]) return vmod.div_fanout[a] > vmod.div_fanout[c];
                return vmod.div_vals[a] > vmod.div_vals[c];
            });
        }
    }
    if (hi_extra.size() > 1) {
        std::sort(hi_extra.begin(), hi_extra.end(), [&](size_t a, size_t c) {
            if (vmod.div_fanout[a] != vmod.div_fanout[c]) return vmod.div_fanout[a] > vmod.div_fanout[c];
            return vmod.div_vals[a] > vmod.div_vals[c];
        });
    }

    std::vector<size_t> out;
    out.reserve(static_cast<size_t>(max_divs));
    const int extra_quota = hi_extra.empty() ? 0 : std::min<int>(static_cast<int>(hi_extra.size()), std::max(8, max_divs / 5));
    const int pref_quota = max_divs - extra_quota;

    std::array<size_t, 32> bpos{};
    bool any = true;
    while (any && static_cast<int>(out.size()) < pref_quota) {
        any = false;
        for (int b = 31; b >= 4 && static_cast<int>(out.size()) < pref_quota; --b) {
            if (bpos[b] < pref_bands[b].size()) {
                out.push_back(pref_bands[b][bpos[b]++]);
                if (bpos[b] < pref_bands[b].size()) any = true;
            }
        }
    }
    for (size_t i = 0; i < hi_extra.size() && static_cast<int>(out.size()) < max_divs; ++i) {
        out.push_back(hi_extra[i]);
    }
    // Fill any remaining slots from pref_bands if hi_extra was smaller than extra_quota
    any = true;
    while (any && static_cast<int>(out.size()) < max_divs) {
        any = false;
        for (int b = 31; b >= 4 && static_cast<int>(out.size()) < max_divs; --b) {
            if (bpos[b] < pref_bands[b].size()) {
                out.push_back(pref_bands[b][bpos[b]++]);
                if (bpos[b] < pref_bands[b].size()) any = true;
            }
        }
    }

    std::sort(out.begin(), out.end(), [&](size_t a, size_t b) {
        if (vmod.div_vals[a] != vmod.div_vals[b]) return vmod.div_vals[a] > vmod.div_vals[b];
        return a < b;
    });
    return out;
}

// ============================================================================
// Upgrade 2: Zero-Table 3-Op Unrestricted R1 Congruence (x +- (a op b)) / d
//   Searches ALL a+b, |a-b|, a*b <= vl (including gcd(a, d) > 1) via V_mod[d]
// ============================================================================
struct CongR1Cand {
    i64 xp = 0;
    i64 r1_val = 0;
    uint32_t r1_pk = 0;
    uint16_t d_aidx = 0;
    uint8_t sign = 0;  // 0: x = xp*d + r1, 1: x = r1 - xp*d, 2: x = xp*d - r1
    double score = 0.0;
};

template <typename CommitFn>
static void scan_r1_congruence_on_state(
    i64 x, int g_base, const R1Workspace& ws, const R2Workspace* r2_active, i64 vl,
    int& best_cost, int max_divs, size_t max_a, size_t max_keep_shrink,
    std::chrono::steady_clock::time_point deadline, CommitFn&& on_direct_steps,
    std::vector<CongR1Cand>& shrink_out) {
    shrink_out.clear();
    if (x < 2 || g_base + 3 >= best_cost) return;

    const VModIndex& vmod = ws.ensure_vmod();
    if (vmod.div_vals.empty() || vmod.v_count < 2) return;

    const auto sel_divs = select_r1_cong_divisors(vmod, x, max_divs);
    if (sel_divs.empty()) return;

    const size_t a_lim = std::min<size_t>(vmod.v_count, max_a);
    const size_t v_cnt = vmod.v_count;
    const i64* av = ws.avail_vals.data();
    const bool use_r2 = (r2_active != nullptr && r2_active->cached_valid &&
                         r2_active->cached_sig == ws.cached_sig &&
                         r2_active->cached_core_only == ws.cached_core_only);

    auto emit_cong_suffix = [&](i64 xp, i64 d_val, i64 r1_val, uint32_t r1_pk, uint8_t sign,
                                std::vector<RepairStep>& out) {
        emit_r1_step(ws, r1_pk, r1_val, out);
        if (xp == 1) {
            if (sign == 0) out.push_back(RepairStep{x, d_val, r1_val, OP_ADD});
            else if (sign == 1) out.push_back(RepairStep{x, r1_val, d_val, OP_SUB});
            else out.push_back(RepairStep{x, d_val, r1_val, OP_SUB});
        } else {
            i64 mid = xp * d_val;
            out.push_back(RepairStep{mid, xp, d_val, OP_MUL});
            if (sign == 0) out.push_back(RepairStep{x, mid, r1_val, OP_ADD});
            else if (sign == 1) out.push_back(RepairStep{x, r1_val, mid, OP_SUB});
            else out.push_back(RepairStep{x, mid, r1_val, OP_SUB});
        }
    };

    std::vector<CongR1Cand> shrink_buf;
    shrink_buf.reserve(max_keep_shrink * 4 + 32);

    auto process_r1_hit = [&](i64 r1, uint16_t u_idx, uint16_t v_idx, uint8_t op1,
                              uint16_t d_aidx, i64 d, uint8_t want_mode) {
        // want_mode: 0 => |x - r1| % d == 0; 2 => (x + r1) % d == 0
        if (r1 < 1 || r1 > vl) return;

        if (want_mode == 0 && r1 == x) {
            // Instant 1-op hit: x = u op1 v!
            std::vector<RepairStep> raw;
            raw.push_back(RepairStep{x, av[u_idx], av[v_idx], op1});
            on_direct_steps(raw);
            return;
        }

        i64 xp = 0;
        uint8_t eff_sign = 0;
        if (want_mode == 0) {
            if (x > r1) {
                i64 diff = x - r1;
                if ((diff % d) != 0) return;
                xp = diff / d;
                eff_sign = 0;
            } else {
                i64 diff = r1 - x;
                if ((diff % d) != 0) return;
                xp = diff / d;
                eff_sign = 1;
            }
        } else {
            i128 s128 = static_cast<i128>(x) + static_cast<i128>(r1);
            if (s128 > static_cast<i128>(vl)) return;
            if ((s128 % static_cast<i128>(d)) != 0) return;
            xp = static_cast<i64>(s128 / static_cast<i128>(d));
            eff_sign = 2;
        }
        if (xp < 1 || xp > vl) return;

        const uint32_t r1_pk = pack_r1_recipe(u_idx, v_idx, op1, 0);

        // Immediate 2-op (xp==1) or 3-op (xp in V_avail) hit!
        if (xp == 1 || ws.has_v(xp)) {
            std::vector<RepairStep> raw;
            raw.reserve(4);
            emit_cong_suffix(xp, d, r1, r1_pk, eff_sign, raw);
            on_direct_steps(raw);
            return;
        }

        // Immediate 4-op hit (xp in R1)!
        if (g_base + 4 < best_cost && ws.bloom_may_have_vr1(static_cast<u64>(xp))) {
            uint32_t xpk = 0;
            if (ws.find_r1(xp, xpk)) {
                std::vector<RepairStep> raw;
                raw.reserve(5);
                emit_r1_step(ws, xpk, xp, raw);
                emit_cong_suffix(xp, d, r1, r1_pk, eff_sign, raw);
                on_direct_steps(raw);
                return;
            }
        }

        // Immediate 5-op hit (xp in active R2)!
        if (use_r2 && g_base + 5 < best_cost && r2_active->bloom_may_have(static_cast<u64>(xp))) {
            uint32_t pk2 = 0;
            if (r2_active->find_r2(xp, pk2)) {
                std::vector<RepairStep> raw;
                raw.reserve(6);
                if (emit_vr1r2_steps(xp, ws, *r2_active, raw)) {
                    emit_cong_suffix(xp, d, r1, r1_pk, eff_sign, raw);
                    on_direct_steps(raw);
                    return;
                }
            }
        }

        // Collect shrinking xp for 5-op R1 op V probe AND beam injection at cost + 3
        if (xp < x && g_base + 4 < best_cost) {
            double sc = static_cast<double>(bitlen64(xp)) -
                        0.08 * static_cast<double>(std::max(0, bitlen64(x) - bitlen64(xp)));
            if (shrink_buf.size() < max_keep_shrink * 4) {
                shrink_buf.push_back(CongR1Cand{xp, r1, r1_pk, d_aidx, eff_sign, sc});
            } else if (sc < shrink_buf.back().score) {
                shrink_buf.back() = CongR1Cand{xp, r1, r1_pk, d_aidx, eff_sign, sc};
            }
        }
    };

    const u64 x_u = static_cast<u64>(x);
    for (size_t si = 0; si < sel_divs.size(); ++si) {
        if ((si & 7ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
        if (g_base + 3 >= best_cost) break;

        const size_t di = sel_divs[si];
        const i64 d = vmod.div_vals[di];
        const u64 d_u = static_cast<u64>(d);
        const uint16_t d_aidx = vmod.div_aidx[di];
        const uint32_t xm = static_cast<uint32_t>(x_u % d_u);
        const uint32_t neg_xm = (xm == 0U) ? 0U : static_cast<uint32_t>(d_u - xm);
        int large_g_scans = 0;

        for (size_t ai = 0; ai < a_lim; ++ai) {
            const i64 a = av[ai];
            const uint32_t am = static_cast<uint32_t>(static_cast<u64>(a) % d_u);
            const uint16_t a16 = static_cast<uint16_t>(ai);

            // --- 1. Additive r1 = a + b <= vl ---
            {
                // |x - (a + b)| % d == 0  <=>  b % d == (x - a) % d
                uint32_t need_sub = (xm >= am) ? (xm - am) : static_cast<uint32_t>(xm + d_u - am);
                vmod.for_each_rem(di, need_sub, [&](uint16_t bi) {
                    if (bi < a16 && bi < a_lim) return;
                    i128 r1 = static_cast<i128>(a) + static_cast<i128>(av[bi]);
                    if (r1 <= static_cast<i128>(vl)) {
                        process_r1_hit(static_cast<i64>(r1), a16, bi, OP_ADD, d_aidx, d, 0);
                    }
                });
                // (x + (a + b)) % d == 0  <=>  b % d == (-x - a) % d
                uint32_t need_add = (neg_xm >= am) ? (neg_xm - am) : static_cast<uint32_t>(neg_xm + d_u - am);
                vmod.for_each_rem(di, need_add, [&](uint16_t bi) {
                    if (bi < a16 && bi < a_lim) return;
                    i128 r1 = static_cast<i128>(a) + static_cast<i128>(av[bi]);
                    if (r1 <= static_cast<i128>(vl)) {
                        process_r1_hit(static_cast<i64>(r1), a16, bi, OP_ADD, d_aidx, d, 2);
                    }
                });
            }

            // --- 2. Subtractive r1 = |a - b| ---
            {
                // b % d == (a - x) % d  =>  if a > b: |x - (a-b)| % d == 0; if b > a: (x + (b-a)) % d == 0
                uint32_t need1 = (am >= xm) ? (am - xm) : static_cast<uint32_t>(am + d_u - xm);
                vmod.for_each_rem(di, need1, [&](uint16_t bi) {
                    if (bi == a16 || (bi < a16 && bi < a_lim)) return;
                    i64 b = av[bi];
                    if (a > b) {
                        process_r1_hit(a - b, a16, bi, OP_SUB, d_aidx, d, 0);
                    } else if (b > a) {
                        process_r1_hit(b - a, bi, a16, OP_SUB, d_aidx, d, 2);
                    }
                });
                // b % d == (a + x) % d  =>  if a > b: (x + (a-b)) % d == 0; if b > a: |x - (b-a)| % d == 0
                uint32_t need2 = static_cast<uint32_t>((static_cast<u64>(am) + xm) % d_u);
                if (need2 != need1) {
                    vmod.for_each_rem(di, need2, [&](uint16_t bi) {
                        if (bi == a16 || (bi < a16 && bi < a_lim)) return;
                        i64 b = av[bi];
                        if (a > b) {
                            process_r1_hit(a - b, a16, bi, OP_SUB, d_aidx, d, 2);
                        } else if (b > a) {
                            process_r1_hit(b - a, bi, a16, OP_SUB, d_aidx, d, 0);
                        }
                    });
                } else {
                    // When need2 == need1 (i.e. 2*x % d == 0), ALSO check the opposite mode!
                    vmod.for_each_rem(di, need1, [&](uint16_t bi) {
                        if (bi == a16 || (bi < a16 && bi < a_lim)) return;
                        i64 b = av[bi];
                        if (a > b) {
                            process_r1_hit(a - b, a16, bi, OP_SUB, d_aidx, d, 2);
                        } else if (b > a) {
                            process_r1_hit(b - a, bi, a16, OP_SUB, d_aidx, d, 0);
                        }
                    });
                }
            }

            // --- 3. Multiplicative r1 = a * b <= vl (handles gcd(a, d) == 1 AND gcd(a, d) > 1!) ---
            if (a >= 2 && static_cast<i128>(a) * 2 <= static_cast<i128>(vl)) {
                const u64 g = (am == 0U) ? d_u : fast_ugcd(static_cast<u64>(am), d_u);
                if ((static_cast<u64>(xm) % g) == 0ULL) {
                    const u64 dp = d_u / g;
                    if (dp == 1ULL) {
                        // d | a and d | x: check 2 closest b in v_sorted around x / a
                        i64 approx_b = x / a;
                        auto it = std::lower_bound(ws.v_sorted.begin(), ws.v_sorted.end(), approx_b);
                        for (int k = 0; k < 2 && it != ws.v_sorted.end(); ++k, ++it) {
                            i64 b = *it;
                            if (b >= 2 && static_cast<i128>(a) * b <= vl) {
                                int bi = ws.find_v_avail(b);
                                if (bi >= 0 && bi < static_cast<int>(v_cnt)) {
                                    process_r1_hit(a * b, a16, static_cast<uint16_t>(bi), OP_MUL, d_aidx, d, 0);
                                }
                            }
                        }
                        if (it != ws.v_sorted.begin()) {
                            auto jt = std::lower_bound(ws.v_sorted.begin(), ws.v_sorted.end(), approx_b);
                            for (int k = 0; k < 2 && jt != ws.v_sorted.begin(); ++k) {
                                --jt;
                                i64 b = *jt;
                                if (b >= 2 && static_cast<i128>(a) * b <= vl) {
                                    int bi = ws.find_v_avail(b);
                                    if (bi >= 0 && bi < static_cast<int>(v_cnt)) {
                                        process_r1_hit(a * b, a16, static_cast<uint16_t>(bi), OP_MUL, d_aidx, d, 0);
                                    }
                                }
                            }
                        }
                    } else {
                        const u64 ap = (static_cast<u64>(am) / g) % dp;
                        const u64 xp_mod = (static_cast<u64>(xm) / g) % dp;
                        const u64 inv_a = modinv_u64(ap, dp);
                        const u64 b_sub = mulmod64(xp_mod, inv_a, dp);
                        const u64 b_add = (b_sub == 0ULL) ? 0ULL : (dp - b_sub);

                        if (g == 1ULL) {
                            // Fast path: single binary search in V_mod[d]!
                            vmod.for_each_rem(di, static_cast<uint32_t>(b_sub), [&](uint16_t bi) {
                                if (bi < a16 && bi < a_lim && (static_cast<u64>(av[bi]) % d_u) != 0ULL) return;
                                i64 b = av[bi];
                                if (b < 2) return;
                                i128 r1 = static_cast<i128>(a) * static_cast<i128>(b);
                                if (r1 <= static_cast<i128>(vl)) {
                                    process_r1_hit(static_cast<i64>(r1), a16, bi, OP_MUL, d_aidx, d, 0);
                                }
                            });
                            vmod.for_each_rem(di, static_cast<uint32_t>(b_add), [&](uint16_t bi) {
                                if (bi < a16 && bi < a_lim && (static_cast<u64>(av[bi]) % d_u) != 0ULL) return;
                                i64 b = av[bi];
                                if (b < 2) return;
                                i128 r1 = static_cast<i128>(a) * static_cast<i128>(b);
                                if (r1 <= static_cast<i128>(vl)) {
                                    process_r1_hit(static_cast<i64>(r1), a16, bi, OP_MUL, d_aidx, d, 2);
                                }
                            });
                        } else if (g <= 24ULL) {
                            // Small non-coprime gcd(a, d): enumerate all g lifts mod d via V_mod[d]
                            for (u64 k = 0; k < g; ++k) {
                                uint32_t r_sub = static_cast<uint32_t>(b_sub + k * dp);
                                vmod.for_each_rem(di, r_sub, [&](uint16_t bi) {
                                    if (bi < a16 && bi < a_lim && (static_cast<u64>(av[bi]) % d_u) != 0ULL) return;
                                    i64 b = av[bi];
                                    if (b < 2) return;
                                    i128 r1 = static_cast<i128>(a) * static_cast<i128>(b);
                                    if (r1 <= static_cast<i128>(vl)) {
                                        process_r1_hit(static_cast<i64>(r1), a16, bi, OP_MUL, d_aidx, d, 0);
                                    }
                                });
                                uint32_t r_add = static_cast<uint32_t>(b_add + k * dp);
                                vmod.for_each_rem(di, r_add, [&](uint16_t bi) {
                                    if (bi < a16 && bi < a_lim && (static_cast<u64>(av[bi]) % d_u) != 0ULL) return;
                                    i64 b = av[bi];
                                    if (b < 2) return;
                                    i128 r1 = static_cast<i128>(a) * static_cast<i128>(b);
                                    if (r1 <= static_cast<i128>(vl)) {
                                        process_r1_hit(static_cast<i64>(r1), a16, bi, OP_MUL, d_aidx, d, 2);
                                    }
                                });
                            }
                        } else if (large_g_scans < 12) {
                            // Large non-coprime gcd(a, d) > 24 (rare since g | x already passed!): scan V_avail
                            ++large_g_scans;
                            for (size_t bi = 0; bi < v_cnt; ++bi) {
                                if (bi < ai && bi < a_lim && (static_cast<u64>(av[bi]) % d_u) != 0ULL) continue;
                                i64 b = av[bi];
                                if (b < 2) continue;
                                u64 bm = static_cast<u64>(b) % dp;
                                if (bm != b_sub && bm != b_add) continue;
                                i128 r1 = static_cast<i128>(a) * static_cast<i128>(b);
                                if (r1 > static_cast<i128>(vl)) continue;
                                if (bm == b_sub) {
                                    process_r1_hit(static_cast<i64>(r1), a16, static_cast<uint16_t>(bi), OP_MUL, d_aidx, d, 0);
                                }
                                if (bm == b_add) {
                                    process_r1_hit(static_cast<i64>(r1), a16, static_cast<uint16_t>(bi), OP_MUL, d_aidx, d, 2);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (shrink_buf.empty()) return;

    std::sort(shrink_buf.begin(), shrink_buf.end(), [](const CongR1Cand& a, const CongR1Cand& b) {
        if (a.score != b.score) return a.score < b.score;
        return a.xp < b.xp;
    });
    std::unordered_set<i64> seen_xp;
    seen_xp.reserve(max_keep_shrink * 2 + 8);
    shrink_out.reserve(max_keep_shrink);
    for (const auto& c : shrink_buf) {
        if (seen_xp.insert(c.xp).second) {
            shrink_out.push_back(c);
            if (shrink_out.size() >= max_keep_shrink) break;
        }
    }

    // Immediate 5-op R1 op V check on the top shrinking x' states!
    if (g_base + 5 < best_cost) {
        for (const auto& c : shrink_out) {
            if (g_base + 5 >= best_cost || std::chrono::steady_clock::now() >= deadline) break;
            TwoOpHit h2 = check_2op_on_ws(c.xp, ws, vl);
            if (h2.found) {
                std::vector<RepairStep> raw;
                raw.reserve(6);
                emit_2op_steps(ws, c.xp, h2, raw);
                emit_cong_suffix(c.xp, av[c.d_aidx], c.r1_val, c.r1_pk, c.sign, raw);
                on_direct_steps(raw);
            }
        }
    }
}

// ============================================================================
// Upgrade 3: Unrestricted Shifted-Target Factorization Y = |T +- v| = q * m
//   v in V_avail (<= 256 nodes, ANY size up to 60 bits!) + up to 4 T*d <= vl
//   Catches 3/4/5/6-op V*R1+-V, R1*R1+-V, R2*R1+-V, R2*R2+-V + seeds top ~48
//   pre-shrunk quotients into the Unrestricted Congruence Backward Beam!
// ============================================================================
static void scan_shifted_factorization(
    i64 T, const R1Workspace& ws, const R2Workspace* r2_active, i64 vl, int budget,
    int& best_cost, std::vector<RepairStep>& best_steps,
    std::vector<MitmPreSeed>& pre_seeds_out, FactorCache& fcache,
    std::chrono::steady_clock::time_point deadline) {
    if (T < (1LL << 24) || budget < 4 || best_cost <= 3) return;

    const bool use_r2 = (r2_active != nullptr && r2_active->cached_valid &&
                         r2_active->cached_sig == ws.cached_sig &&
                         r2_active->cached_core_only == ws.cached_core_only);

    auto commit_raw = [&](const std::vector<RepairStep>& raw) {
        if (static_cast<int>(raw.size()) >= best_cost) return;
        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
        if (c < best_cost) {
            best_cost = c;
            best_steps = std::move(clean);
        }
    };

    auto emit_val_cost = [&](i64 val, int cost_class, std::vector<RepairStep>& out) -> bool {
        if (cost_class == 0) return true;
        if (cost_class == 1) {
            uint32_t pk = 0;
            if (!ws.find_r1(val, pk)) return false;
            emit_r1_step(ws, pk, val, out);
            return true;
        }
        if (cost_class == 2 && use_r2) {
            return emit_vr1r2_steps(val, ws, *r2_active, out);
        }
        return false;
    };

    auto classify_val = [&](i64 val) -> int {
        if (ws.has_v(val)) return 0;
        if (ws.bloom_may_have_vr1(static_cast<u64>(val)) && ws.contains_r1(val)) return 1;
        if (use_r2 && r2_active->bloom_may_have(static_cast<u64>(val))) {
            uint32_t dummy = 0;
            if (r2_active->find_r2(val, dummy)) return 2;
        }
        return -1;
    };

    struct ShiftSeedCand {
        i64 q = 0;
        i64 m = 0;
        i64 v = 0;
        i64 d = 1;
        int cm = 0;
        int base_cost = 0;
        uint8_t sign = 0;  // 0: X = Y + v, 1: X = v - Y, 2: X = Y - v, 3: X = Y (unshifted)
        double rank = 0.0;
    };
    std::vector<ShiftSeedCand> seed_cands;
    seed_cands.reserve(256);

    auto build_shift_suffix = [&](const ShiftSeedCand& sc, std::vector<RepairStep>& out) -> bool {
        out.clear();
        out.reserve(6);
        if (!emit_val_cost(sc.m, sc.cm, out)) return false;
        i64 Y = sc.q * sc.m;
        out.push_back(RepairStep{Y, sc.q, sc.m, OP_MUL});
        i64 X = Y;
        if (sc.sign == 0) {
            X = Y + sc.v;
            out.push_back(RepairStep{X, Y, sc.v, OP_ADD});
        } else if (sc.sign == 1) {
            X = sc.v - Y;
            out.push_back(RepairStep{X, sc.v, Y, OP_SUB});
        } else if (sc.sign == 2) {
            X = Y - sc.v;
            out.push_back(RepairStep{X, Y, sc.v, OP_SUB});
        }
        if (sc.d > 1) {
            out.push_back(RepairStep{T, X, sc.d, OP_DIV});
        }
        return true;
    };

    // Build X candidates: X = T AND up to 4 exact-division pre-transforms T * d <= vl (2 <= d <= 16)
    std::vector<std::pair<i64, i64>> x_cands;
    x_cands.reserve(5);
    x_cands.push_back({T, 1});
    if (budget >= 5 && best_cost > 4) {
        for (i64 d : ws.v_sorted) {
            if (d < 2) continue;
            if (d > 16) break;
            i128 xd = static_cast<i128>(T) * static_cast<i128>(d);
            if (xd > static_cast<i128>(vl)) break;
            x_cands.push_back({static_cast<i64>(xd), d});
            if (x_cands.size() >= 5) break;
        }
    }

    std::vector<std::pair<u64, int>> pgroups;
    pgroups.reserve(24);
    std::vector<i64> divs;
    divs.reserve(128);

    auto process_y = [&](i64 Y, i64 v, i64 d, uint8_t sign, int shift_op, int div_op) {
        if (Y < 32 || Y > (1LL << 62)) return;
        const auto& pf = fcache.factor(static_cast<u64>(Y), 1500);
        if (pf.size() < 2) return;

        // Group prime factors sorted descending so large prime factors are explored FIRST in DFS!
        pgroups.clear();
        for (size_t i = 0; i < pf.size();) {
            size_t j = i + 1;
            while (j < pf.size() && pf[j] == pf[i]) ++j;
            pgroups.push_back({pf[i], static_cast<int>(j - i)});
            i = j;
        }
        std::sort(pgroups.begin(), pgroups.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });

        divs.clear();
        const i64 max_m = Y / 2;
        std::function<void(size_t, i128)> dfs = [&](size_t idx, i128 cur) {
            if (divs.size() >= 128) return;
            if (idx == pgroups.size()) {
                if (cur >= 16 && cur <= static_cast<i128>(max_m)) {
                    divs.push_back(static_cast<i64>(cur));
                }
                return;
            }
            u64 pr = pgroups[idx].first;
            int cnt = pgroups[idx].second;
            // Visit non-zero exponents first when pr >= 16 so large factors surface immediately!
            if (pr >= 16) {
                i128 pw = cur;
                for (int e = 1; e <= cnt; ++e) {
                    pw *= static_cast<i128>(pr);
                    if (pw > static_cast<i128>(max_m)) break;
                    dfs(idx + 1, pw);
                    if (divs.size() >= 128) return;
                }
                dfs(idx + 1, cur);
            } else {
                i128 pw = cur;
                for (int e = 0; e <= cnt; ++e) {
                    if (pw > static_cast<i128>(max_m)) break;
                    dfs(idx + 1, pw);
                    if (divs.size() >= 128) return;
                    pw *= static_cast<i128>(pr);
                }
            }
        };
        dfs(0, 1);

        auto check_pair = [&](i64 m, i64 q) {
            if (m < 16 || q < 2) return;
            int cm = classify_val(m);
            if (cm < 0) return;
            int base_c = cm + 1 + shift_op + div_op;
            if (base_c >= best_cost) return;

            int cq = classify_val(q);
            if (cq >= 0 && base_c + cq < best_cost) {
                std::vector<RepairStep> raw;
                raw.reserve(8);
                if (emit_val_cost(m, cm, raw) && (q == m || emit_val_cost(q, cq, raw))) {
                    raw.push_back(RepairStep{Y, q, m, OP_MUL});
                    i64 X = Y;
                    if (sign == 0) {
                        X = Y + v;
                        raw.push_back(RepairStep{X, Y, v, OP_ADD});
                    } else if (sign == 1) {
                        X = v - Y;
                        raw.push_back(RepairStep{X, v, Y, OP_SUB});
                    } else if (sign == 2) {
                        X = Y - v;
                        raw.push_back(RepairStep{X, Y, v, OP_SUB});
                    }
                    if (d > 1) raw.push_back(RepairStep{T, X, d, OP_DIV});
                    commit_raw(raw);
                    return;
                }
            }

            // Collect pre-shrunk quotient seeds (q < T / 16) for R1 op V check & beam seeding!
            if (q < T / 16 && base_c + 1 < best_cost && seed_cands.size() < 1024) {
                double rnk = static_cast<double>(base_c) + static_cast<double>(bitlen64(q)) / 5.5;
                seed_cands.push_back(ShiftSeedCand{q, m, v, d, cm, base_c, sign, rnk});
            }
        };

        for (i64 m : divs) {
            i64 q = Y / m;
            check_pair(m, q);
            if (q != m && q >= 16) check_pair(q, m);
        }
    };

    for (size_t xi = 0; xi < x_cands.size(); ++xi) {
        if (std::chrono::steady_clock::now() >= deadline || best_cost <= 3) break;
        const i64 X = x_cands[xi].first;
        const i64 d = x_cands[xi].second;
        const int div_op = (d > 1) ? 1 : 0;
        if (div_op && best_cost <= 4) break;

        // 1. Unshifted exact factorization of X (v = 0)
        process_y(X, 0, d, 3, 0, div_op);

        // 2. Shifted Y = |X +- v| across v in V_avail (<= 256 for X=T, <= 96 for T*d)
        const size_t v_lim = (xi == 0) ? std::min<size_t>(ws.avail_vals.size(), 256)
                                       : std::min<size_t>(ws.avail_vals.size(), 96);
        for (size_t vi = 0; vi < v_lim; ++vi) {
            if ((vi & 15ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
            if (best_cost <= 3 + div_op) break;
            const i64 v = ws.avail_vals[vi];
            if (X > v) {
                process_y(X - v, v, d, 0, 1, div_op);
            } else if (v > X) {
                process_y(v - X, v, d, 1, 1, div_op);
            }
            if (static_cast<i128>(X) + static_cast<i128>(v) <= static_cast<i128>(vl)) {
                process_y(X + v, v, d, 2, 1, div_op);
            }
        }
    }

    if (seed_cands.empty()) return;

    std::sort(seed_cands.begin(), seed_cands.end(), [](const ShiftSeedCand& a, const ShiftSeedCand& b) {
        if (a.rank != b.rank) return a.rank < b.rank;
        if (a.base_cost != b.base_cost) return a.base_cost < b.base_cost;
        return a.q < b.q;
    });
    std::unordered_set<i64> seen_q;
    seen_q.reserve(128);
    size_t pushed = 0;

    for (const auto& sc : seed_cands) {
        if (pushed >= 48 || std::chrono::steady_clock::now() >= deadline) break;
        if (!seen_q.insert(sc.q).second) continue;

        // Check q against R1 op V (+2 ops -> catches 5-op R2*R1+-V & 6-op R2*R2+-V even without R2 table!)
        if (sc.base_cost + 2 < best_cost) {
            TwoOpHit h2 = check_2op_on_ws(sc.q, ws, vl);
            if (h2.found) {
                std::vector<RepairStep> raw;
                raw.reserve(10);
                emit_2op_steps(ws, sc.q, h2, raw);
                std::vector<RepairStep> suf;
                if (build_shift_suffix(sc, suf)) {
                    raw.insert(raw.end(), suf.begin(), suf.end());
                    commit_raw(raw);
                }
            }
        }

        if (sc.base_cost + 1 < best_cost) {
            MitmPreSeed ps;
            ps.seed_val = sc.q;
            ps.base_cost = sc.base_cost;
            if (build_shift_suffix(sc, ps.suffix)) {
                pre_seeds_out.push_back(std::move(ps));
                ++pushed;
            }
        }
    }
}

static RepairResult repair_target_on_dag(
    i64 T, const R1Workspace& ws, i64 vl, int budget, FactorCache& fcache,
    const RepairOpts& ropts,
    std::chrono::steady_clock::time_point deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10)) {
    const int beam_w = ropts.beam_w;
    const R2Workspace* r2_active = (ropts.r2_ws != nullptr && ropts.r2_ws->cached_valid &&
                                    ropts.r2_ws->cached_sig == ws.cached_sig &&
                                    ropts.r2_ws->cached_core_only == ws.cached_core_only)
                                       ? ropts.r2_ws
                                       : nullptr;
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

    // 2-op: R1 op V_avail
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

    // 3-op: (a) R1 op R1 Balanced Tree two-pointer scan (+ crossing 4/5-op residuals)
    scan_r1_op_r1_mitm(T, ws, vl, best_cost, best_steps, budget >= 4);
    if (best_cost <= 3) {
        res.found = true;
        res.cost = best_cost;
        res.steps = std::move(best_steps);
        return res;
    }

    // 3-op / 4-op: (b) Exact division / divisor pre-transform T*d <= vl and T/d + T +- v
    {
        const size_t M = ws.avail_vals.size();
        int r1r1_div_checks = 0;
        for (size_t di = 0; di < M && best_cost > 3; ++di) {
            i64 d = ws.avail_vals[di];
            if (d < 2) continue;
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
                    int sub_best = 4;
                    std::vector<RepairStep> sub_steps;
                    scan_r1_op_r1_mitm(X, ws, vl, sub_best, sub_steps, false);
                    ++r1r1_div_checks;
                    if (sub_best <= 3) {
                        sub_steps.push_back(RepairStep{T, X, d, OP_DIV});
                        try_commit(sub_steps);
                    }
                }
            }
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

    // Upgrade 1 (at root T): V_mod[d] 2-Op Unrestricted Congruence (T +- v) / d for ALL v, d in V_avail!
    struct RootVModSeed {
        i64 xp = 0;
        uint16_t d_aidx = 0;
        uint16_t v_aidx = 0;
        uint8_t bt = RBT_QMUL_ADD_V;
        double rank = 0.0;
    };
    std::vector<RootVModSeed> root_vmod_seeds;
    if (ropts.enable_cong_v && best_cost > 3 && std::chrono::steady_clock::now() < deadline) {
        const VModIndex& vmod = ws.ensure_vmod();
        const i64* av = ws.avail_vals.data();
        const u64 T_u = static_cast<u64>(T);
        root_vmod_seeds.reserve(256);

        auto handle_root_vmod = [&](i64 xp, uint16_t d_aidx, uint16_t v_aidx, i64 d, i64 v, uint8_t bt) {
            if (xp < 1 || xp > vl) return;
            auto emit_vmod_tail = [&](std::vector<RepairStep>& raw) {
                if (xp == 1) {
                    if (bt == RBT_QMUL_ADD_V) raw.push_back(RepairStep{T, d, v, OP_ADD});
                    else if (bt == RBT_V_SUB_QMUL) raw.push_back(RepairStep{T, v, d, OP_SUB});
                    else raw.push_back(RepairStep{T, d, v, OP_SUB});
                } else {
                    i64 mid = xp * d;
                    raw.push_back(RepairStep{mid, xp, d, OP_MUL});
                    if (bt == RBT_QMUL_ADD_V) raw.push_back(RepairStep{T, mid, v, OP_ADD});
                    else if (bt == RBT_V_SUB_QMUL) raw.push_back(RepairStep{T, v, mid, OP_SUB});
                    else raw.push_back(RepairStep{T, mid, v, OP_SUB});
                }
            };

            if (xp == 1 || ws.has_v(xp)) {
                std::vector<RepairStep> raw;
                emit_vmod_tail(raw);
                try_commit(raw);
                return;
            }
            if (best_cost > 3 && ws.bloom_may_have_vr1(static_cast<u64>(xp))) {
                uint32_t xpk = 0;
                if (ws.find_r1(xp, xpk)) {
                    std::vector<RepairStep> raw;
                    raw.reserve(3);
                    emit_r1_step(ws, xpk, xp, raw);
                    emit_vmod_tail(raw);
                    try_commit(raw);
                    return;
                }
            }
            if (r2_active && best_cost > 4 && r2_active->bloom_may_have(static_cast<u64>(xp))) {
                uint32_t pk2 = 0;
                if (r2_active->find_r2(xp, pk2)) {
                    std::vector<RepairStep> raw;
                    raw.reserve(5);
                    if (emit_vr1r2_steps(xp, ws, *r2_active, raw)) {
                        emit_vmod_tail(raw);
                        try_commit(raw);
                        return;
                    }
                }
            }
            if (xp < T && budget >= 4) {
                double rnk = 2.0 + static_cast<double>(bitlen64(xp)) / 5.7 -
                             0.06 * static_cast<double>(std::max(0, bitlen64(T) - bitlen64(xp)));
                if (root_vmod_seeds.size() < 512) {
                    root_vmod_seeds.push_back(RootVModSeed{xp, d_aidx, v_aidx, bt, rnk});
                } else if (rnk < root_vmod_seeds.back().rank) {
                    root_vmod_seeds.back() = RootVModSeed{xp, d_aidx, v_aidx, bt, rnk};
                }
            }
        };

        for (size_t di = 0; di < vmod.div_vals.size(); ++di) {
            if (best_cost <= 3) break;
            const i64 d = vmod.div_vals[di];
            const u64 d_u = static_cast<u64>(d);
            const uint16_t d_aidx = vmod.div_aidx[di];
            const uint32_t rem = static_cast<uint32_t>(T_u % d_u);
            const uint32_t rem_comp = (rem == 0U) ? 0U : static_cast<uint32_t>(d_u - rem);

            vmod.for_each_rem(di, rem, [&](uint16_t vi) {
                i64 v = av[vi];
                if (T > v) {
                    handle_root_vmod((T - v) / d, d_aidx, vi, d, v, RBT_QMUL_ADD_V);
                } else if (v > T) {
                    handle_root_vmod((v - T) / d, d_aidx, vi, d, v, RBT_V_SUB_QMUL);
                }
            });
            vmod.for_each_rem(di, rem_comp, [&](uint16_t vi) {
                i64 v = av[vi];
                i128 s128 = static_cast<i128>(T) + static_cast<i128>(v);
                if (s128 <= static_cast<i128>(vl)) {
                    handle_root_vmod(static_cast<i64>(s128 / static_cast<i128>(d)), d_aidx, vi, d, v, RBT_QMUL_SUB_V);
                }
            });
        }

        if (!root_vmod_seeds.empty()) {
            std::sort(root_vmod_seeds.begin(), root_vmod_seeds.end(),
                      [](const RootVModSeed& a, const RootVModSeed& b) {
                          if (a.rank != b.rank) return a.rank < b.rank;
                          return a.xp < b.xp;
                      });
            std::vector<RootVModSeed> dedup;
            dedup.reserve(128);
            std::unordered_set<i64> seen_x;
            seen_x.reserve(256);
            for (const auto& s : root_vmod_seeds) {
                if (seen_x.insert(s.xp).second) {
                    dedup.push_back(s);
                    if (dedup.size() >= 128) break;
                }
            }
            root_vmod_seeds = std::move(dedup);
            // Immediate 4-op R1 op V check on top 48 root_vmod_seeds!
            if (best_cost > 4) {
                size_t chk_lim = std::min<size_t>(root_vmod_seeds.size(), 48);
                for (size_t i = 0; i < chk_lim && best_cost > 4; ++i) {
                    const auto& s = root_vmod_seeds[i];
                    TwoOpHit h2 = check_2op_on_ws(s.xp, ws, vl);
                    if (h2.found) {
                        std::vector<RepairStep> raw;
                        raw.reserve(4);
                        emit_2op_steps(ws, s.xp, h2, raw);
                        i64 d = av[s.d_aidx];
                        i64 v = av[s.v_aidx];
                        i64 mid = s.xp * d;
                        raw.push_back(RepairStep{mid, s.xp, d, OP_MUL});
                        if (s.bt == RBT_QMUL_ADD_V) raw.push_back(RepairStep{T, mid, v, OP_ADD});
                        else if (s.bt == RBT_V_SUB_QMUL) raw.push_back(RepairStep{T, v, mid, OP_SUB});
                        else raw.push_back(RepairStep{T, mid, v, OP_SUB});
                        try_commit(raw);
                    }
                }
            }
        }
    }

    // Upgrade 2 (at root T): Zero-Table 3-Op Unrestricted R1 Congruence (T +- (a op b)) / d
    std::vector<CongR1Cand> root_r1_cong_seeds;
    if (ropts.enable_cong_r1 && best_cost > 3 && std::chrono::steady_clock::now() < deadline) {
        scan_r1_congruence_on_state(
            T, 0, ws, r2_active, vl, best_cost, ropts.r1_cong_divs_root, 256, 48, deadline,
            [&](const std::vector<RepairStep>& raw) { try_commit(raw); }, root_r1_cong_seeds);
    }

    if (best_cost <= 3 || budget == 3) {
        if (best_cost <= budget) {
            res.found = true;
            res.cost = best_cost;
            res.steps = std::move(best_steps);
        }
        return res;
    }

    // Two-Stage 65k M in R1 Value-DAG MITM Scan (Direction A + Direction B + T*d<=vl)
    std::vector<MitmPreSeed> mitm_seeds;
    if (ropts.enable_r1_mitm && std::chrono::steady_clock::now() < deadline) {
        scan_two_stage_r1_mitm(T, ws, vl, budget, best_cost, best_steps, mitm_seeds, fcache, deadline);
    }

    // Upgrade 3: Unrestricted Shifted-Target Factorization Y = |T +- v| = q * m (heavy targets >= 2^24)
    if (ropts.enable_shift_factor && budget >= 4 && T >= (1LL << 24) && best_cost > 3 &&
        std::chrono::steady_clock::now() < deadline) {
        scan_shifted_factorization(T, ws, r2_active, vl, budget, best_cost, best_steps,
                                   mitm_seeds, fcache, deadline);
    }
    if (best_cost <= 4) {
        res.found = true;
        res.cost = best_cost;
        res.steps = std::move(best_steps);
        return res;
    }

    // Legacy 4..6-op factor splits for smaller targets (< 2^24) or when Upgrade 3 is disabled
    if ((!ropts.enable_shift_factor || T < (1LL << 24)) && std::chrono::steady_clock::now() < deadline) {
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
                if (T > v) factor_split_check(T - v, 1, v, OP_ADD, true);
                if (static_cast<i128>(T) + v <= vl) factor_split_check(T + v, 1, v, OP_SUB, true);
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

    // Multi-Root Wide V_avail Backward Beam (beam_w = 1,000 default + MITM Pre-Shrunk Seeds!)
    std::vector<RepairBackNode> pool;
    pool.reserve(5120);

    auto fast_h = [&](i64 x) -> double {
        if (ws.has_v(x)) return 0.0;
        if (ws.contains_r1(x)) return 1.0;
        double h = std::max(2.0, static_cast<double>(bitlen64(x)) / 8.0);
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
        while (cur >= 0) {
            const RepairBackNode& bn = pool[cur];
            if (bn.btype == RBT_MITM_SEED) {
                const auto& suf = mitm_seeds[bn.a1].suffix;
                chain.insert(chain.end(), suf.begin(), suf.end());
                break;
            }
            if (bn.parent_idx < 0) break;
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
                    if (x == 1) {
                        chain.push_back(RepairStep{pv, v1, v2, OP_ADD});
                    } else {
                        i64 mid = x * v1;
                        chain.push_back(RepairStep{mid, x, v1, OP_MUL});
                        chain.push_back(RepairStep{pv, mid, v2, OP_ADD});
                    }
                    break;
                }
                case RBT_QMUL_SUB_V: {
                    i64 v1 = ws.avail_vals[bn.a1], v2 = ws.avail_vals[bn.a2];
                    if (x == 1) {
                        chain.push_back(RepairStep{pv, v1, v2, OP_SUB});
                    } else {
                        i64 mid = x * v1;
                        chain.push_back(RepairStep{mid, x, v1, OP_MUL});
                        chain.push_back(RepairStep{pv, mid, v2, OP_SUB});
                    }
                    break;
                }
                case RBT_V_SUB_QMUL: {
                    i64 v1 = ws.avail_vals[bn.a1], v2 = ws.avail_vals[bn.a2];
                    if (x == 1) {
                        chain.push_back(RepairStep{pv, v2, v1, OP_SUB});
                    } else {
                        i64 mid = x * v1;
                        chain.push_back(RepairStep{mid, x, v1, OP_MUL});
                        chain.push_back(RepairStep{pv, v2, mid, OP_SUB});
                    }
                    break;
                }
                case RBT_CONG_R1_ADD: {
                    emit_r1_step(ws, bn.r1_pk, bn.r1_val, chain);
                    i64 d = ws.avail_vals[bn.a1];
                    if (x == 1) {
                        chain.push_back(RepairStep{pv, d, bn.r1_val, OP_ADD});
                    } else {
                        i64 mid = x * d;
                        chain.push_back(RepairStep{mid, x, d, OP_MUL});
                        chain.push_back(RepairStep{pv, mid, bn.r1_val, OP_ADD});
                    }
                    break;
                }
                case RBT_CONG_R1_RSUB: {
                    emit_r1_step(ws, bn.r1_pk, bn.r1_val, chain);
                    i64 d = ws.avail_vals[bn.a1];
                    if (x == 1) {
                        chain.push_back(RepairStep{pv, bn.r1_val, d, OP_SUB});
                    } else {
                        i64 mid = x * d;
                        chain.push_back(RepairStep{mid, x, d, OP_MUL});
                        chain.push_back(RepairStep{pv, bn.r1_val, mid, OP_SUB});
                    }
                    break;
                }
                case RBT_CONG_R1_SUB: {
                    emit_r1_step(ws, bn.r1_pk, bn.r1_val, chain);
                    i64 d = ws.avail_vals[bn.a1];
                    if (x == 1) {
                        chain.push_back(RepairStep{pv, d, bn.r1_val, OP_SUB});
                    } else {
                        i64 mid = x * d;
                        chain.push_back(RepairStep{mid, x, d, OP_MUL});
                        chain.push_back(RepairStep{pv, mid, bn.r1_val, OP_SUB});
                    }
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
            if (r2_active && r2_active->bloom_may_have(static_cast<u64>(x))) {
                uint32_t pk2 = 0;
                if (r2_active->find_r2(x, pk2)) {
                    std::vector<RepairStep> ts;
                    if (emit_vr1r2_steps(x, ws, *r2_active, ts)) {
                        try_commit(reconstruct_from(bidx, ts));
                        return;
                    }
                }
            }
            TwoOpHit h2 = check_2op_on_ws(x, ws, vl);
            if (h2.found) {
                std::vector<RepairStep> ts;
                emit_2op_steps(ws, x, h2, ts);
                try_commit(reconstruct_from(bidx, ts));
                return;
            }
        }
        if (allow_3op && bn.g + 3 < best_cost && !ws.r1_sorted.empty()) {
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
                        if (d != a) emit_r1_step(ws, pkd, d, ts);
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
    best_g.reserve(6144);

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
        int nid = static_cast<int>(pool.size());
        pool.push_back(RepairBackNode{nx, ng, f, pidx, bt, a1, a2, r1v, r1bv, r1pk, r1bpk});
        try_terminal(nid, check_3op);
        if (ng + 1 < best_cost) dst.push_back(nid);
    };

    // Push ALL MITM Stage-2 + Shifted-Factorization pre-shrunk seeds into the beam!
    for (size_t si = 0; si < mitm_seeds.size(); ++si) {
        const auto& ms = mitm_seeds[si];
        if (ms.base_cost + 1 < best_cost) {
            push_node(frontier, ms.seed_val, ms.base_cost, -1, RBT_MITM_SEED,
                      static_cast<uint16_t>(si), 0, 0, 0, 0, 0, true);
        }
    }

    // Push Upgrade 1 root V_mod[d] 2-op unrestricted congruence seeds (g = 2) into the beam!
    for (const auto& rs : root_vmod_seeds) {
        if (2 + 1 < best_cost) {
            push_node(frontier, rs.xp, 2, 0, rs.bt, rs.d_aidx, rs.v_aidx, 0, 0, 0, 0, true);
        }
    }

    // Push Upgrade 2 root R1 congruence seeds (g = 3) into the beam!
    for (const auto& cs : root_r1_cong_seeds) {
        if (3 + 1 < best_cost) {
            uint8_t bt = (cs.sign == 0) ? RBT_CONG_R1_ADD
                                        : ((cs.sign == 1) ? RBT_CONG_R1_RSUB : RBT_CONG_R1_SUB);
            push_node(frontier, cs.xp, 3, 0, bt, cs.d_aidx, 0, cs.r1_val, cs.r1_pk, 0, 0, true);
        }
    }

    // Standard multi-root seeding: T*d <= vl, T/d, and unpruned |T - v| / T + v for V_avail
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

    // Pre-select log-stratified M in R1 for deeper beam layers (~720 moduli)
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

    std::vector<uint16_t> small_v;
    for (size_t i = 0; i < ws.avail_vals.size(); ++i) {
        if (ws.avail_vals[i] <= 4096) small_v.push_back(static_cast<uint16_t>(i));
    }

    const int max_depth = std::min(budget - 1, 9);
    const int eff_beam_w = std::max(64, beam_w);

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

        // Upgrade 2 inside early beam layers: top 16 smallest nodes with cost <= 2
        if (ropts.enable_cong_r1 && ropts.r1_cong_beam_nodes > 0 && depth <= 2 &&
            std::chrono::steady_clock::now() < deadline) {
            std::vector<int> small_early;
            small_early.reserve(frontier.size());
            for (int bidx : frontier) {
                if (bidx > 0 && pool[bidx].g <= 2 && pool[bidx].g + 3 < best_cost && pool[bidx].val >= 16) {
                    small_early.push_back(bidx);
                }
            }
            if (!small_early.empty()) {
                std::sort(small_early.begin(), small_early.end(), [&](int a, int b) {
                    if (pool[a].val != pool[b].val) return pool[a].val < pool[b].val;
                    return pool[a].g < pool[b].g;
                });
                size_t lim = std::min<size_t>(small_early.size(), static_cast<size_t>(ropts.r1_cong_beam_nodes));
                std::vector<CongR1Cand> b_shrink;
                for (size_t si = 0; si < lim; ++si) {
                    if (std::chrono::steady_clock::now() >= deadline) break;
                    int bidx = small_early[si];
                    const int g = pool[bidx].g;
                    if (g + 3 >= best_cost) continue;
                    scan_r1_congruence_on_state(
                        pool[bidx].val, g, ws, r2_active, vl, best_cost, ropts.r1_cong_divs_beam,
                        192, 12, deadline,
                        [&](const std::vector<RepairStep>& direct) {
                            try_commit(reconstruct_from(bidx, direct));
                        },
                        b_shrink);
                    for (const auto& cs : b_shrink) {
                        if (g + 3 < best_cost) {
                            uint8_t bt = (cs.sign == 0) ? RBT_CONG_R1_ADD
                                                        : ((cs.sign == 1) ? RBT_CONG_R1_RSUB : RBT_CONG_R1_SUB);
                            push_node(next_frontier, cs.xp, g + 3, bidx, bt, cs.d_aidx, 0,
                                      cs.r1_val, cs.r1_pk, 0, 0, false);
                        }
                    }
                }
            }
        }

        for (size_t fi = 0; fi < frontier.size(); ++fi) {
            if ((fi & 63ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
            int bidx = frontier[fi];
            if (pool[bidx].g + 1 >= best_cost) continue;
            const i64 x = pool[bidx].val;
            const int g = pool[bidx].g;

            if (fi < 20 && g + 3 < best_cost) {
                try_terminal(bidx, true);
                if (best_cost <= g + 3) continue;
            }

            if ((x & 1LL) == 0 && x > 2) {
                push_node(next_frontier, x / 2, g + 1, bidx, RBT_DBL, 0, 0, 0, 0);
            }
            i64 sq = exact_isqrt(x);
            if (sq > 1 && static_cast<i128>(sq) * sq == x) {
                push_node(next_frontier, sq, g + 1, bidx, RBT_SQR, 0, 0, 0, 0);
            }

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

            if (fi < 44 && !ws.r1_sorted.empty() && g + 2 < best_cost) {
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

            // Upgrade 1 inside every beam layer: V_mod[d] 2-op unrestricted congruence (x +- v) / d
            // (ANY magnitude v in V_avail up to vl, NOT restricted to v < d!)
            if (ropts.enable_cong_v && g + 2 < best_cost && fi < 160) {
                const VModIndex& vmod = ws.ensure_vmod();
                const i64* av = ws.avail_vals.data();
                const u64 x_u = static_cast<u64>(x);
                const size_t d_lim = (fi < 32) ? vmod.div_vals.size()
                                               : std::min<size_t>(vmod.div_vals.size(), 96);

                auto emit_vmod_beam = [&](i64 xp, uint16_t d_aidx, uint16_t v_aidx, uint8_t bt) {
                    if (xp < 1 || xp > vl) return;
                    if (xp == 1 || ws.has_v(xp) ||
                        (g + 3 < best_cost && ws.bloom_may_have_vr1(static_cast<u64>(xp)))) {
                        push_node(next_frontier, xp, g + 2, bidx, bt, d_aidx, v_aidx, 0, 0, 0, 0, false);
                    } else if (xp < x) {
                        double rnk = static_cast<double>(g + 2) + static_cast<double>(bitlen64(xp)) / 5.7 -
                                     0.06 * static_cast<double>(std::max(0, bitlen64(x) - bitlen64(xp)));
                        qmoves.push_back({rnk, xp, g + 2, bt, d_aidx, v_aidx, 0, 0, 0, 0});
                    }
                };

                for (size_t di = 0; di < d_lim; ++di) {
                    const i64 d = vmod.div_vals[di];
                    const u64 d_u = static_cast<u64>(d);
                    const uint16_t d_aidx = vmod.div_aidx[di];
                    const uint32_t rem = static_cast<uint32_t>(x_u % d_u);
                    const uint32_t rem_comp = (rem == 0U) ? 0U : static_cast<uint32_t>(d_u - rem);

                    vmod.for_each_rem(di, rem, [&](uint16_t vi) {
                        i64 v = av[vi];
                        if (x > v) {
                            emit_vmod_beam((x - v) / d, d_aidx, vi, RBT_QMUL_ADD_V);
                        } else if (v > x) {
                            emit_vmod_beam((v - x) / d, d_aidx, vi, RBT_V_SUB_QMUL);
                        }
                    });
                    vmod.for_each_rem(di, rem_comp, [&](uint16_t vi) {
                        i64 v = av[vi];
                        i128 s128 = static_cast<i128>(x) + static_cast<i128>(v);
                        if (s128 <= static_cast<i128>(vl)) {
                            emit_vmod_beam(static_cast<i64>(s128 / static_cast<i128>(d)),
                                           d_aidx, vi, RBT_QMUL_SUB_V);
                        }
                    });
                }
            }

            if (qmoves.size() > 32) {
                std::nth_element(qmoves.begin(), qmoves.begin() + 32, qmoves.end(),
                                 [](const QMove& a, const QMove& b) { return a.rank < b.rank; });
                qmoves.resize(32);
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
// 7. DAG Cone Analysis, Topological Utilities, Algebraic Polish & Hub Discovery
// ============================================================================

struct DagInfo {
    int n_sv = 0;
    int N = 0;
    std::vector<i64> targets;                 // unique non-starting targets (sorted)
    std::vector<int> tnode;                   // target idx -> DAG node idx
    std::vector<int> node_to_target;          // DAG node idx -> target idx (or -1)
    std::vector<std::vector<int>> consumers;
    std::vector<u128> reach_mask;             // bitmask of targets reachable forward from u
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

    // 128-bit target reachability mask (supports up to 128 unique targets!)
    info.reach_mask.assign(info.N, static_cast<u128>(0));
    for (int u = info.N - 1; u >= 0; --u) {
        u128 m = 0;
        int tk = info.node_to_target[u];
        if (tk >= 0 && tk < 128) m |= (static_cast<u128>(1) << tk);
        for (int c : info.consumers[u]) m |= info.reach_mask[c];
        info.reach_mask[u] = m;
    }

    info.node_aff_count.assign(info.N, 0);
    for (int u = 0; u < info.N; ++u) {
        info.node_aff_count[u] = popcount128(info.reach_mask[u]);
    }

    info.excl_cost.assign(info.targets.size(), 0);
    for (size_t k = 0; k < info.targets.size(); ++k) {
        int nd = info.tnode[k];
        if (nd < info.n_sv || k >= 128) continue;
        u128 solo = (static_cast<u128>(1) << k);
        if (info.reach_mask[nd] != solo) {
            info.excl_cost[k] = 0;
            continue;
        }
        int cnt = 0;
        for (int u = info.n_sv; u < info.N; ++u) {
            if (info.reach_mask[u] == solo) ++cnt;
        }
        info.excl_cost[k] = cnt;
    }
    return info;
}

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
    if (static_cast<int>(order.size()) != N) return {};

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

// Rebuild missing targets sequentially on d_base using Dual-Workspace R1 Snapshot Reuse:
// Step 0 uses ws_base directly (ZERO rebuild across multiple orderings / hub trials on same d_base!),
// and subsequent steps use ws_sub as intermediates are harvested!
// order_mode: 0 = greedy cheapest-next, 1 = ascending, 2 = descending, 3 = random
static bool rebuild_cluster_on_dag(
    const Puzzle& p, const std::vector<DagNode>& d_base, const std::vector<i64>& missing,
    int max_total_new_ops, int order_mode, bool core_only, int beam_w,
    FastRng& rng, FactorCache& fcache, R1Workspace& ws_base, R1Workspace& ws_sub,
    const SaV4Opts& opts, std::chrono::steady_clock::time_point deadline,
    std::vector<DagNode>& out_dag) {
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
    bool on_base = true;
    while (!rem.empty()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        R1Workspace& ws_cur = on_base ? ws_base : ws_sub;
        ws_cur.build_from_dag(p, cur, core_only);

        // Absorb any target already covered in cur (0-op)
        for (size_t i = 0; i < rem.size();) {
            if (ws_cur.has_v(rem[i])) {
                rem[i] = rem.back();
                rem.pop_back();
            } else {
                ++i;
            }
        }
        if (rem.empty()) break;

        size_t pick_idx = 0;
        if (order_mode == 0 && rem.size() > 1) {
            double best_est = 1e30;
            for (size_t i = 0; i < rem.size(); ++i) {
                double e = quick_est_target_cost(rem[i], ws_cur, p.value_limit);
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

        RepairOpts ropts;
        ropts.beam_w = beam_w;
        ropts.enable_cong_v = opts.enable_cong_v;
        ropts.enable_cong_r1 = opts.enable_cong_r1;
        ropts.enable_shift_factor = false;
        ropts.enable_r1_mitm = opts.enable_r1_mitm;
        ropts.r1_cong_divs_root = 36;
        ropts.r1_cong_divs_beam = 24;
        ropts.r1_cong_beam_nodes = 6;
        ropts.r2_ws = nullptr;

        auto rr = repair_target_on_dag(T, ws_cur, p.value_limit, per_t_budget, fcache, ropts, deadline);
        if (!rr.found) return false;
        if (!append_repair_to_dag(cur, rr.steps, p.value_limit)) return false;
        spent = static_cast<int>(cur.size() - base_sz);
        if (spent > max_total_new_ops) return false;
        if (cur.size() != base_sz) on_base = false;
    }

    auto pruned = prune_and_dedup_dag(p, cur);
    if (pruned.empty()) return false;
    out_dag = std::move(pruned);
    return true;
}

// ============================================================================
// Move 6: Deterministic Algebraic DAG Polish (CSE, DCE, Distributive Factoring,
//         Additive & Multiplicative Re-Association, 1/2-op Internal Shortcutting)
// ============================================================================
static std::vector<DagNode> apply_algebraic_dag_rewrite(
    const Puzzle& p, const std::vector<DagNode>& in_dag, R1Workspace& ws,
    std::chrono::steady_clock::time_point deadline) {
    std::vector<DagNode> cur = prune_and_dedup_dag(p, in_dag);
    if (cur.empty()) return in_dag;
    const int n_sv = static_cast<int>(p.starting_values.size());
    const i64 vl = p.value_limit;

    // Pass 6a: Distributive Factoring: a*c +- b*c -> (a +- b)*c, and a*c +- c -> (a +- 1)*c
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

            std::vector<std::pair<int, int>> dx, dy;
            if (x >= n_sv && cur[x].op == OP_MUL) {
                dx.push_back({cur[x].p1, cur[x].p2});
                if (cur[x].p1 != cur[x].p2) dx.push_back({cur[x].p2, cur[x].p1});
            }
            if (y >= n_sv && cur[y].op == OP_MUL) {
                dy.push_back({cur[y].p1, cur[y].p2});
                if (cur[y].p1 != cur[y].p2) dy.push_back({cur[y].p2, cur[y].p1});
            }
            auto it1 = val_to_idx.find(1);
            if (it1 != val_to_idx.end()) {
                dx.push_back({it1->second, x});
                dy.push_back({it1->second, y});
            }

            for (auto [a, cx] : dx) {
                for (auto [b, cy] : dy) {
                    if (cx != cy) continue;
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
                    bool x_dead = (x >= n_sv && use_cnt[x] == 1 && !tset.count(static_cast<i64>(cur[x].val)));
                    bool y_dead = (y >= n_sv && use_cnt[y] == 1 && !tset.count(static_cast<i64>(cur[y].val)));
                    bool ab_exists = (val_to_idx.find(ab_val) != val_to_idx.end());
                    int net_delta = (ab_exists ? 0 : 1) - (x_dead ? 1 : 0) - (y_dead ? 1 : 0);
                    if (net_delta >= 0) continue;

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

    // Pass 6b: Additive & Multiplicative Re-Association (when new intermediate already exists!)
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
        auto try_reassoc = [&](int u, int dead_mid, i64 w_val, uint8_t new_op,
                               int other_id, bool w_is_left) -> bool {
            if (w_val < 1 || w_val > vl) return false;
            auto it = val_to_idx.find(w_val);
            if (it == val_to_idx.end()) return false;
            int w_id = it->second;
            if (w_id == u || w_id == dead_mid) return false;
            int lp = w_is_left ? w_id : other_id;
            int rp = w_is_left ? other_id : w_id;
            i64 chk = 0;
            if (!eval_op_safe(new_op, static_cast<i64>(cur[lp].val),
                              static_cast<i64>(cur[rp].val), vl, chk) ||
                static_cast<uint64_t>(chk) != cur[u].val) {
                return false;
            }
            std::vector<DagNode> cand = cur;
            cand[u].p1 = static_cast<uint16_t>(lp);
            cand[u].p2 = static_cast<uint16_t>(rp);
            cand[u].op = new_op;
            auto sorted = topo_sort_dag(n_sv, cand);
            if (!sorted.empty()) {
                auto pruned = prune_and_dedup_dag(p, sorted);
                if (!pruned.empty() && pruned.size() < cur.size()) {
                    cur = std::move(pruned);
                    return true;
                }
            }
            return false;
        };

        for (int u = n_sv; u < N && !improved; ++u) {
            uint8_t uop = cur[u].op;
            int x = cur[u].p1;
            int y = cur[u].p2;
            i64 vx = static_cast<i64>(cur[x].val);
            i64 vy = static_cast<i64>(cur[y].val);

            bool x_sole = (x >= n_sv && x != y && use_cnt[x] == 1 && !tset.count(vx));
            bool y_sole = (y >= n_sv && y != x && use_cnt[y] == 1 && !tset.count(vy));

            if (x_sole && (uop == OP_ADD || uop == OP_SUB) &&
                (cur[x].op == OP_ADD || cur[x].op == OP_SUB)) {
                int a = cur[x].p1, b = cur[x].p2;
                i64 va = static_cast<i64>(cur[a].val), vb = static_cast<i64>(cur[b].val);
                if (cur[x].op == OP_ADD && uop == OP_ADD) {
                    // (a + b) + y -> (a + y) + b or (b + y) + a
                    if (try_reassoc(u, x, va + vy, OP_ADD, b, true) ||
                        try_reassoc(u, x, vb + vy, OP_ADD, a, true)) improved = true;
                } else if (cur[x].op == OP_ADD && uop == OP_SUB) {
                    // (a + b) - y -> (a - y) + b, (b - y) + a, b - (y - a), a - (y - b)
                    if ((va > vy && try_reassoc(u, x, va - vy, OP_ADD, b, true)) ||
                        (vb > vy && try_reassoc(u, x, vb - vy, OP_ADD, a, true)) ||
                        (vy > va && try_reassoc(u, x, vy - va, OP_SUB, b, false)) ||
                        (vy > vb && try_reassoc(u, x, vy - vb, OP_SUB, a, false))) improved = true;
                } else if (cur[x].op == OP_SUB && uop == OP_ADD) {
                    // (a - b) + y -> (a + y) - b, a + (y - b), a - (b - y)
                    if ((static_cast<i128>(va) + vy <= vl && try_reassoc(u, x, va + vy, OP_SUB, b, true)) ||
                        (vy > vb && try_reassoc(u, x, vy - vb, OP_ADD, a, false)) ||
                        (vb > vy && try_reassoc(u, x, vb - vy, OP_SUB, a, false))) improved = true;
                } else if (cur[x].op == OP_SUB && uop == OP_SUB) {
                    // (a - b) - y -> a - (b + y), (a - y) - b
                    if ((static_cast<i128>(vb) + vy <= vl && try_reassoc(u, x, vb + vy, OP_SUB, a, false)) ||
                        (va > vy && try_reassoc(u, x, va - vy, OP_SUB, b, true))) improved = true;
                }
            }
            if (!improved && y_sole && (uop == OP_ADD || uop == OP_SUB) &&
                (cur[y].op == OP_ADD || cur[y].op == OP_SUB)) {
                int a = cur[y].p1, b = cur[y].p2;
                i64 va = static_cast<i64>(cur[a].val), vb = static_cast<i64>(cur[b].val);
                if (cur[y].op == OP_ADD && uop == OP_ADD) {
                    if (try_reassoc(u, y, vx + va, OP_ADD, b, true) ||
                        try_reassoc(u, y, vx + vb, OP_ADD, a, true)) improved = true;
                } else if (cur[y].op == OP_SUB && uop == OP_ADD) {
                    if ((static_cast<i128>(vx) + va <= vl && try_reassoc(u, y, vx + va, OP_SUB, b, true)) ||
                        (vx > vb && try_reassoc(u, y, vx - vb, OP_ADD, a, true)) ||
                        (vb > vx && try_reassoc(u, y, vb - vx, OP_SUB, a, false))) improved = true;
                } else if (cur[y].op == OP_ADD && uop == OP_SUB) {
                    // x - (a + b) -> (x - a) - b or (x - b) - a
                    if ((vx > va && try_reassoc(u, y, vx - va, OP_SUB, b, true)) ||
                        (vx > vb && try_reassoc(u, y, vx - vb, OP_SUB, a, true))) improved = true;
                } else if (cur[y].op == OP_SUB && uop == OP_SUB) {
                    // x - (a - b) -> (x + b) - a, (x - a) + b, b - (a - x)
                    if ((static_cast<i128>(vx) + vb <= vl && try_reassoc(u, y, vx + vb, OP_SUB, a, true)) ||
                        (vx > va && try_reassoc(u, y, vx - va, OP_ADD, b, true)) ||
                        (va > vx && try_reassoc(u, y, va - vx, OP_SUB, b, false))) improved = true;
                }
            }

            // Multiplicative re-association
            if (!improved && x_sole && (uop == OP_MUL || uop == OP_DIV) &&
                (cur[x].op == OP_MUL || cur[x].op == OP_DIV)) {
                int a = cur[x].p1, b = cur[x].p2;
                i64 va = static_cast<i64>(cur[a].val), vb = static_cast<i64>(cur[b].val);
                if (cur[x].op == OP_MUL && uop == OP_MUL) {
                    if ((static_cast<i128>(va) * vy <= vl && try_reassoc(u, x, va * vy, OP_MUL, b, true)) ||
                        (static_cast<i128>(vb) * vy <= vl && try_reassoc(u, x, vb * vy, OP_MUL, a, true))) {
                        improved = true;
                    }
                } else if (cur[x].op == OP_MUL && uop == OP_DIV) {
                    if ((vy > 0 && (va % vy) == 0 && try_reassoc(u, x, va / vy, OP_MUL, b, true)) ||
                        (vy > 0 && (vb % vy) == 0 && try_reassoc(u, x, vb / vy, OP_MUL, a, true))) {
                        improved = true;
                    }
                } else if (cur[x].op == OP_DIV && uop == OP_MUL) {
                    if ((static_cast<i128>(va) * vy <= vl && try_reassoc(u, x, va * vy, OP_DIV, b, true)) ||
                        (vb > 0 && (vy % vb) == 0 && try_reassoc(u, x, vy / vb, OP_MUL, a, false))) {
                        improved = true;
                    }
                } else if (cur[x].op == OP_DIV && uop == OP_DIV) {
                    if ((static_cast<i128>(vb) * vy <= vl && try_reassoc(u, x, vb * vy, OP_DIV, a, false)) ||
                        (vy > 0 && (va % vy) == 0 && try_reassoc(u, x, va / vy, OP_DIV, b, true))) {
                        improved = true;
                    }
                }
            }
            if (!improved && y_sole && uop == OP_MUL && cur[y].op == OP_MUL) {
                int a = cur[y].p1, b = cur[y].p2;
                i64 va = static_cast<i64>(cur[a].val), vb = static_cast<i64>(cur[b].val);
                if ((static_cast<i128>(vx) * va <= vl && try_reassoc(u, y, vx * va, OP_MUL, b, true)) ||
                    (static_cast<i128>(vx) * vb <= vl && try_reassoc(u, y, vx * vb, OP_MUL, a, true))) {
                    improved = true;
                }
            }
        }
        if (!improved) break;
    }

    // Pass 6c: 1-op / 2-op Internal Node Shortcutting on Shared Nodes (excl_up >= 2)
    for (int round = 0; round < 2; ++round) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        DagInfo info = analyze_dag(p, cur);
        const int N = info.N;
        bool changed = false;

        for (int u = n_sv; u < N; ++u) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            if (info.consumers[u].empty()) continue;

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

            int excl_up = 1;
            for (int w = n_sv; w < N; ++w) {
                if (!in_fwd[w] && !ext_need[w]) ++excl_up;
            }
            if (excl_up < 2) continue;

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
// Upgrade 3 Helper: Expanded Global Multi-Target Hub Discovery on (C, D_base)
//   Adds: 2-target linear/rational hubs (Ti/d, (Ti +- Tj)/d) AND
//         shared smooth-factor subproducts (ai * aj from Pollard's Rho)!
// ============================================================================
static std::vector<i64> discover_candidate_hubs_for_cluster(
    const Puzzle& p, const std::vector<i64>& C, const R1Workspace& ws, FactorCache& fcache,
    std::chrono::steady_clock::time_point deadline, bool r1_only_filter = false) {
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
        if (r1_only_filter && !ws.contains_r1(h)) return;
        auto& hs = cand_map[h];
        hs.mask |= msk;
        if (bonus > hs.score) hs.score = bonus;
    };

    // 1. Backward 1-3 step collision map across targets in C
    std::unordered_map<i64, std::pair<u64, int>> back_hits;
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
            if (ws.contains_r1(h)) sc += 28.0;
            record_hub(h, info.first, sc);
        }
    }

    // 2. Pairwise |Ti - Tj|, exact & shifted gcd, 2-target linear/rational hubs (Ti/d, (Ti +- Tj)/d),
    //    and Least-Squares Latent Bases
    std::vector<i64> Cs = C;
    std::sort(Cs.begin(), Cs.end());
    std::vector<i64> latent_seeds;
    latent_seeds.reserve(96);

    for (int i = 0; i < K; ++i) {
        i64 ti = Cs[i];
        // Exact divisors Ti / d (for small d in 2..16 or small V_avail)
        for (i64 d = 2; d <= 16; ++d) {
            if ((ti % d) == 0 && ti / d >= 16) latent_seeds.push_back(ti / d);
        }
        for (int j = i + 1; j < K; ++j) {
            i64 tj = Cs[j];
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
            // 2-target linear/rational hubs: (tj +- ti) / d for exact small d in 2..24 and V_avail
            i128 sum128 = static_cast<i128>(ti) + static_cast<i128>(tj);
            for (i64 d = 2; d <= 24; ++d) {
                if (diff > d * 15 && (diff % d) == 0) {
                    i64 h = diff / d;
                    if (h >= 16 && h <= vl) {
                        if (ws.contains_r1(h)) record_hub(h, pair_m, static_cast<double>(bitlen64(h)) * 1.5 + 18.0);
                        latent_seeds.push_back(h);
                    }
                }
                if (sum128 <= static_cast<i128>(vl) * d && (sum128 % d) == 0) {
                    i64 h = static_cast<i64>(sum128 / d);
                    if (h >= 16 && h <= vl) {
                        if (ws.contains_r1(h)) record_hub(h, pair_m, static_cast<double>(bitlen64(h)) * 1.5 + 18.0);
                        latent_seeds.push_back(h);
                    }
                }
            }
            // Small shifted GCDs: gcd(ti +- s1, tj +- s2)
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
        if (s >= 32 && s <= vl && (uniq_seeds.empty() || s - uniq_seeds.back() > 24)) {
            uniq_seeds.push_back(s);
        }
    }
    if (uniq_seeds.size() > 40) uniq_seeds.resize(40);

    for (i64 H0 : uniq_seeds) {
        i128 max_err = std::min<i128>(2048, std::max<i128>(8, H0 / 8));
        std::vector<std::pair<int, i64>> hits;
        i128 sum_err = 0;
        for (int i = 0; i < K; ++i) {
            i64 T = Cs[i];
            if (T + max_err < H0) continue;
            i64 m = (T + H0 / 2) / H0;
            if (m < 1 || m > 4096) continue;
            i128 err = abs_i128(static_cast<i128>(T) - static_cast<i128>(m) * H0);
            if (err <= max_err) {
                hits.push_back({i, m});
                sum_err += err;
            }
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
            double exact_bonus = (sum_err == 0) ? 25.0 : 0.0;
            double sc = static_cast<double>(hits.size() - 1) * static_cast<double>(bitlen64(H_opt)) * 2.0 +
                        exact_bonus;
            if (ws.contains_r1(H_opt)) sc += 28.0;
            record_hub(H_opt, msk, sc);
            for (int off = -4; off <= 4; ++off) {
                if (off == 0) continue;
                i64 Hc = H_opt + off;
                if (Hc >= 32 && Hc <= vl && ws.contains_r1(Hc)) {
                    record_hub(Hc, msk, sc + 20.0);
                }
            }
        }
    }

    // 3. Shared Smooth-Factor Subproducts (a_i * a_j from Pollard's Rho!)
    if (std::chrono::steady_clock::now() < deadline) {
        std::unordered_map<i64, u64> subprod_mask;
        subprod_mask.reserve(1024);

        for (int i = 0; i < K; ++i) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            i64 T = Cs[i];
            if (T < 16 || T > (1LL << 58)) continue;
            u64 bit = (i < 64) ? (1ULL << i) : 0ULL;
            const auto& pf = fcache.factor(static_cast<u64>(T), 110);
            if (pf.size() < 2) continue;

            // Collect prime powers + pairwise subproducts a_x * a_y (<= 48 per target)
            std::vector<i64> atoms;
            atoms.reserve(24);
            for (size_t a = 0; a < pf.size();) {
                size_t b = a;
                i128 pw = 1;
                while (b < pf.size() && pf[b] == pf[a]) {
                    pw *= static_cast<i128>(pf[a]);
                    if (pw <= vl && atoms.size() < 24) atoms.push_back(static_cast<i64>(pw));
                    ++b;
                }
                a = b;
            }
            std::unordered_set<i64> seen_sp;
            seen_sp.reserve(64);
            for (size_t a = 0; a < atoms.size(); ++a) {
                if (atoms[a] >= 6 && seen_sp.insert(atoms[a]).second) {
                    subprod_mask[atoms[a]] |= bit;
                }
                for (size_t b = a + 1; b < atoms.size() && seen_sp.size() < 64; ++b) {
                    i128 pr = static_cast<i128>(atoms[a]) * static_cast<i128>(atoms[b]);
                    if (pr >= 6 && pr <= T && (T % static_cast<i64>(pr)) == 0 && pr <= vl) {
                        i64 sp = static_cast<i64>(pr);
                        if (seen_sp.insert(sp).second) subprod_mask[sp] |= bit;
                    }
                }
            }
        }
        for (const auto& [sp, msk] : subprod_mask) {
            int sup = __builtin_popcountll(msk);
            if (sup >= 2) {
                double sc = static_cast<double>(sup - 1) * static_cast<double>(bitlen64(sp)) * 1.9;
                if (ws.contains_r1(sp)) sc += 22.0;
                record_hub(sp, msk, sc);
            }
        }
    }

    // 4. Sort and return top 10 highest-scoring candidate hubs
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
    const size_t lim = std::min<size_t>(ranked.size(), 10);
    for (size_t i = 0; i < lim; ++i) out.push_back(ranked[i].second);
    return out;
}

// ============================================================================
// 8. Per-Thread Context & Whole-DAG Simulated Annealing v4 (optimize_vdag_sa_v4)
// ============================================================================

struct ThreadContext {
    R1Workspace ws_base;
    R1Workspace ws_sub;
    R2Workspace r2_ws;
    FactorCache fcache;

    void reset_for_puzzle() {
        ws_base.invalidate_cache();
        ws_sub.invalidate_cache();
        r2_ws.invalidate_cache();
        fcache.cache.clear();
    }
};

static std::vector<Instr> optimize_vdag_sa_v4(const Puzzle& p, const std::vector<Instr>& input_prog,
                                              const SaV4Opts& opts, ThreadContext& ctx) {
    ctx.reset_for_puzzle();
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
    const auto hard_deadline =
        start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                       std::chrono::duration<double>(opts.time_per_puzzle));
    const auto soft_deadline =
        start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                       std::chrono::duration<double>(opts.time_per_puzzle * 0.46));

    const u64 p_seed = splitmix64(opts.seed ^ hash_puzzle_u64(p));
    FastRng rng(p_seed);

    std::vector<Instr> P_best = input_prog;
    int best_len = static_cast<int>(P_best.size());

    std::vector<DagNode> D_work = lift_program_to_dag(p, input_prog, true);
    if (D_work.empty()) return P_best;
    std::vector<DagNode> D_best = D_work;

    const int n_sv = static_cast<int>(p.starting_values.size());
    int cur_compiled_len = best_len;

    // 2-Stage Scheduler Gating Helper:
    //   Stage 1: Ultra-fast Greedy Min-Live-Delta (< 30 us for > 90% of DAGs!)
    //   Stage 2: Full multi-heuristic + spill fallback ONLY when peak_live > R
    auto schedule_and_maybe_update_best = [&](const std::vector<DagNode>& pruned_dag,
                                              int& compiled_out, bool& used_spill_out) -> bool {
        compiled_out = INF_INT;
        used_spill_out = false;
        if (pruned_dag.empty()) return false;

        // Stage 1: Fast 0-spill gate
        std::vector<Instr> fast_prog;
        int fast_peak = INF_INT;
        if (fast_greedy_schedule_no_spill(p, pruned_dag, fast_prog, fast_peak)) {
            compiled_out = static_cast<int>(fast_prog.size());
            used_spill_out = false;
            if (compiled_out < best_len && verify_program_exact(p, fast_prog)) {
                auto opt = post_cse_dce_program(p, fast_prog);
                if (opt.size() < fast_prog.size() && verify_program_exact(p, opt)) {
                    fast_prog = std::move(opt);
                    compiled_out = static_cast<int>(fast_prog.size());
                }
                P_best = std::move(fast_prog);
                best_len = compiled_out;
                D_best = pruned_dag;
                return true;
            }
            return false;
        }

        // Stage 2: Full multi-heuristic + spill fallback (ONLY when Stage 1 exceeded R!)
        auto sr = schedule_dag_to_48(p, pruned_dag, rng.next(), /*already_pruned=*/true, true);
        if (!sr.valid) return false;
        compiled_out = static_cast<int>(sr.program.size());
        used_spill_out = sr.used_spill;
        if (compiled_out < best_len && verify_program_exact(p, sr.program)) {
            P_best = std::move(sr.program);
            best_len = compiled_out;
            D_best = pruned_dag;
            return true;
        }
        return false;
    };

    // Initial schedule check on lifted DAG
    {
        int init_len = INF_INT;
        bool sp = false;
        schedule_and_maybe_update_best(D_work, init_len, sp);
        if (init_len < INF_INT) cur_compiled_len = init_len;
        if (init_len > best_len) {
            auto d_nd = lift_program_to_dag(p, input_prog, false);
            if (!d_nd.empty()) {
                int nd_len = INF_INT;
                bool sp2 = false;
                auto sr = schedule_dag_to_48(p, d_nd, rng.next(), false, true);
                if (sr.valid) {
                    nd_len = static_cast<int>(sr.program.size());
                    if (nd_len < best_len && verify_program_exact(p, sr.program)) {
                        P_best = std::move(sr.program);
                        best_len = nd_len;
                        D_best = d_nd;
                    }
                }
                if (nd_len < init_len) {
                    D_work = std::move(d_nd);
                    D_best = D_work;
                    cur_compiled_len = nd_len;
                }
                (void)sp2;
            }
        }
    }

    // Persistent per-thread workspaces (reused across puzzles -> zero large per-puzzle reallocs!)
    R1Workspace& ws_base = ctx.ws_base;
    R1Workspace& ws_sub = ctx.ws_sub;
    R2Workspace& r2_ws = ctx.r2_ws;
    FactorCache& fcache = ctx.fcache;
    uint64_t dag_version = 0;

    auto commit_dag = [&](const std::vector<DagNode>& raw_cand, double T_temp, bool allow_sa,
                          bool& improved_global_out, bool& spilled_worse_out) -> bool {
        improved_global_out = false;
        spilled_worse_out = false;
        auto pruned = prune_and_dedup_dag(p, raw_cand);
        if (pruned.empty()) return false;

        int dag_ops = static_cast<int>(pruned.size()) - n_sv;
        int cur_dag_ops = static_cast<int>(D_work.size()) - n_sv;
        // Stage 0 Pre-Gate: immediately reject without scheduling if dag_ops > cur_compiled_len + 4!
        int max_allowed = allow_sa ? (cur_compiled_len + 3) : cur_compiled_len;
        if (dag_ops > cur_compiled_len + 4 || dag_ops > max_allowed) return false;

        int new_len = INF_INT;
        bool used_spill = false;
        improved_global_out = schedule_and_maybe_update_best(pruned, new_len, used_spill);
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

    // Move 6: Deterministic Algebraic DAG Polish
    auto run_move6_polish = [&]() -> bool {
        if (!opts.enable_move6 || std::chrono::steady_clock::now() >= hard_deadline) return false;
        auto rw = apply_algebraic_dag_rewrite(p, D_work, ws_sub, hard_deadline);
        if (rw.size() < D_work.size()) {
            bool imp = false, spw = false;
            commit_dag(rw, 0.0, false, imp, spw);
            return imp;
        }
        return false;
    };

    // Move 1: Single-Target Ruin & Unrestricted Congruence + Shifted-Factor + MITM Repair
    auto run_move1_target = [&](int tidx, const DagInfo& info, double T_temp, bool allow_sa,
                                int bw, std::chrono::steady_clock::time_point move_dl,
                                bool use_shift_factor = true) -> bool {
        if (tidx < 0 || tidx >= static_cast<int>(info.targets.size())) return false;
        int excl = info.excl_cost[tidx];
        if (excl <= 0) return false;

        std::vector<DagNode> d_base;
        std::vector<i64> missing;
        drop_nodes_and_prune(D_work, info, {info.tnode[tidx]}, d_base, missing);
        if (missing.size() != 1) return false;
        i64 T = missing[0];

        int slack = (allow_sa && T_temp > 0.25) ? 2 : 0;
        int budget = std::min(excl + slack, 14);
        if (budget <= 0) return false;

        ws_base.build_from_dag(p, d_base, false);
        RepairOpts ropts;
        ropts.beam_w = bw;
        ropts.enable_cong_v = opts.enable_cong_v;
        ropts.enable_cong_r1 = opts.enable_cong_r1;
        ropts.enable_shift_factor = use_shift_factor && opts.enable_shift_factor &&
                                    (budget >= 4) && (T >= (1LL << 24));
        ropts.enable_r1_mitm = opts.enable_r1_mitm;
        ropts.r1_cong_divs_root = 80;
        ropts.r1_cong_divs_beam = 40;
        ropts.r1_cong_beam_nodes = 16;
        ropts.r2_ws = nullptr;

        auto rr = repair_target_on_dag(T, ws_base, p.value_limit, budget, fcache, ropts, move_dl);
        bool imp = false, spilled_worse = false;
        bool accepted = false;
        if (rr.found && (rr.cost < excl || (allow_sa && rr.cost <= excl + slack))) {
            std::vector<DagNode> cand = d_base;
            if (append_repair_to_dag(cand, rr.steps, p.value_limit)) {
                accepted = commit_dag(cand, T_temp, allow_sa, imp, spilled_worse);
            }
        }

        // Dual-Tier V_core spill fallback
        if (spilled_worse && !accepted && std::chrono::steady_clock::now() < move_dl) {
            ws_sub.build_from_dag(p, d_base, true);
            RepairOpts core_ropts = ropts;
            core_ropts.beam_w = std::min(bw, 550);
            core_ropts.r1_cong_divs_root = 48;
            core_ropts.r1_cong_beam_nodes = 8;
            auto rr_core = repair_target_on_dag(T, ws_sub, p.value_limit, excl, fcache,
                                                core_ropts, move_dl);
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

    // Move 2: Expanded Shared-Node & Locked-Target Cone Ruin (2 <= |affected| <= 14)
    auto run_move2_node = [&](int u_node, const DagInfo& info, double T_temp, bool allow_sa,
                              int bw, std::chrono::steady_clock::time_point move_dl) -> bool {
        if (u_node < n_sv || u_node >= info.N) return false;
        int aff = info.node_aff_count[u_node];
        if (aff < 2 || aff > 14) return false;

        std::vector<DagNode> d_base;
        std::vector<i64> missing;
        drop_nodes_and_prune(D_work, info, {u_node}, d_base, missing);
        if (missing.size() < 2 || missing.size() > 14) return false;

        int freed = static_cast<int>(D_work.size()) - static_cast<int>(d_base.size());
        int slack = (allow_sa && T_temp > 0.25) ? 2 : 0;
        int max_new = freed + slack;

        // Pre-build ws_base once on d_base (reused across all orderings & hub check!)
        ws_base.build_from_dag(p, d_base, false);

        std::vector<DagNode> best_cand;
        int best_cand_sz = INF_INT;

        // Try greedy-cheapest, ascending, descending, and randomized orderings
        int orders[4] = {0, 1, 2, 3};
        int n_ord = (missing.size() <= 5) ? 4 : ((missing.size() <= 9) ? 3 : 2);
        int sub_bw = (missing.size() <= 6) ? bw : std::min(bw, 600);
        for (int oi = 0; oi < n_ord; ++oi) {
            if (std::chrono::steady_clock::now() >= move_dl) break;
            std::vector<DagNode> cand;
            if (rebuild_cluster_on_dag(p, d_base, missing, max_new, orders[oi], false,
                                       sub_bw, rng, fcache, ws_base, ws_sub, opts, move_dl, cand)) {
                int sz = static_cast<int>(cand.size());
                if (sz < best_cand_sz) {
                    best_cand_sz = sz;
                    best_cand = std::move(cand);
                    max_new = std::min(max_new, sz - static_cast<int>(d_base.size()));
                }
            }
        }

        // For heavier shared backbones (4..14 targets), also try top 2 discovered hubs!
        if (missing.size() >= 4 && std::chrono::steady_clock::now() < move_dl) {
            auto hubs = discover_candidate_hubs_for_cluster(p, missing, ws_base, fcache, move_dl);
            int tried_h = 0;
            for (i64 h : hubs) {
                if (tried_h >= 2 || std::chrono::steady_clock::now() >= move_dl) break;
                RepairOpts h_ropts;
                h_ropts.beam_w = std::min(sub_bw, 400);
                h_ropts.enable_cong_v = opts.enable_cong_v;
                h_ropts.enable_cong_r1 = opts.enable_cong_r1;
                h_ropts.enable_shift_factor = false;
                h_ropts.enable_r1_mitm = opts.enable_r1_mitm;
                h_ropts.r1_cong_divs_root = 32;
                h_ropts.r1_cong_beam_nodes = 4;
                auto rh = repair_target_on_dag(h, ws_base, p.value_limit, 6, fcache, h_ropts, move_dl);
                if (!rh.found || rh.cost <= 0 || rh.cost > 6) continue;
                ++tried_h;
                std::vector<DagNode> d_hub = d_base;
                if (!append_repair_to_dag(d_hub, rh.steps, p.value_limit)) continue;
                int rem_b = max_new - static_cast<int>(d_hub.size() - d_base.size());
                if (rem_b <= 0) continue;
                std::vector<DagNode> cand;
                if (rebuild_cluster_on_dag(p, d_hub, missing, rem_b, 0, false,
                                           std::min(sub_bw, 500), rng, fcache,
                                           ws_sub, ws_sub, opts, move_dl, cand)) {
                    int sz = static_cast<int>(cand.size());
                    if (sz < best_cand_sz) {
                        best_cand_sz = sz;
                        best_cand = std::move(cand);
                        max_new = std::min(max_new, sz - static_cast<int>(d_base.size()));
                    }
                }
            }
        }

        bool imp = false, spilled_worse = false;
        bool accepted = false;
        if (!best_cand.empty()) {
            accepted = commit_dag(best_cand, T_temp, allow_sa, imp, spilled_worse);
        }
        if (spilled_worse && !accepted && std::chrono::steady_clock::now() < move_dl) {
            std::vector<DagNode> cand_core;
            if (rebuild_cluster_on_dag(p, d_base, missing, freed, 0, true,
                                       std::min(bw, 450), rng, fcache, ws_sub, ws_sub, opts, move_dl, cand_core)) {
                bool imp2 = false, sp2 = false;
                commit_dag(cand_core, T_temp, allow_sa, imp2, sp2);
                imp = imp || imp2;
            }
        }
        return imp;
    };

    // Move 3: Upgraded Global Multi-Target Hub Insertion (K = 2..6)
    auto run_move3_hub = [&](const DagInfo& info, double T_temp, bool allow_sa, int bw,
                             std::chrono::steady_clock::time_point move_dl,
                             int force_strategy = -1) -> bool {
        const int NT = static_cast<int>(info.targets.size());
        if (NT < 2) return false;

        int K = rng.randint(2, std::min(6, NT));
        std::vector<int> picked;
        picked.reserve(K);

        int strat = (force_strategy >= 0) ? force_strategy : rng.randint(0, 3);
        if (strat == 0) {
            // Adjacent in magnitude / ratio
            int start = rng.randint(0, NT - K);
            for (int i = 0; i < K; ++i) picked.push_back(start + i);
        } else if (strat == 1) {
            // Largest pairwise gcd / small ratio with heavy anchor
            int anchor = rng.randint(0, NT - 1);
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
                double sc = static_cast<double>(bitlen64(g)) * 2.2;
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
        } else if (strat == 2) {
            // Random heavy targets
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
        } else {
            // Difference-GCD / shared small factor cluster around anchor
            int anchor = rng.randint(0, NT - 1);
            i64 ta = info.targets[anchor];
            std::vector<std::pair<double, int>> sims;
            for (int j = 0; j < NT; ++j) {
                if (j == anchor) continue;
                i64 tj = info.targets[j];
                i64 diff = (ta > tj) ? (ta - tj) : (tj - ta);
                i64 g = fast_gcd(ta, tj);
                double sc = static_cast<double>(bitlen64(g)) * 1.8;
                if (diff > 0) {
                    // Reward differences with small prime factors / small bitlen
                    int tz = __builtin_ctzll(static_cast<u64>(diff));
                    sc += static_cast<double>(tz) * 0.8 + 10.0 / (1.0 + static_cast<double>(bitlen64(diff)));
                }
                sims.push_back({sc, j});
            }
            std::sort(sims.begin(), sims.end(), std::greater<>());
            picked.push_back(anchor);
            for (int i = 0; i < K - 1 && i < static_cast<int>(sims.size()); ++i) {
                picked.push_back(sims[i].second);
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
        if (missing.size() < 2 || missing.size() > 12) return false;

        int freed = static_cast<int>(D_work.size()) - static_cast<int>(d_base.size());
        int slack = (allow_sa && T_temp > 0.25) ? 2 : 0;
        int max_new = freed + slack;

        ws_base.build_from_dag(p, d_base, false);
        auto hub_cands = discover_candidate_hubs_for_cluster(p, missing, ws_base, fcache, move_dl);

        std::vector<DagNode> best_cand;
        int best_sz = INF_INT;

        int tried_hubs = 0;
        for (i64 h : hub_cands) {
            if (tried_hubs >= 4 || std::chrono::steady_clock::now() >= move_dl) break;
            // Batch R1 reuse: ws_base is ALREADY built for d_base!
            int h_budget = std::min(10, std::max(2, max_new - static_cast<int>(missing.size())));
            RepairOpts h_ropts;
            h_ropts.beam_w = std::min(bw, 550);
            h_ropts.enable_cong_v = opts.enable_cong_v;
            h_ropts.enable_cong_r1 = opts.enable_cong_r1;
            h_ropts.enable_shift_factor = false;
            h_ropts.enable_r1_mitm = opts.enable_r1_mitm;
            h_ropts.r1_cong_divs_root = 36;
            h_ropts.r1_cong_beam_nodes = 6;
            auto rh = repair_target_on_dag(h, ws_base, p.value_limit, h_budget, fcache, h_ropts, move_dl);
            if (!rh.found || rh.cost <= 0) continue;
            ++tried_hubs;

            std::vector<DagNode> d_hub = d_base;
            if (!append_repair_to_dag(d_hub, rh.steps, p.value_limit)) continue;
            int rem_budget = max_new - static_cast<int>(d_hub.size() - d_base.size());
            if (rem_budget <= 0) continue;

            std::vector<DagNode> cand;
            if (rebuild_cluster_on_dag(p, d_hub, missing, rem_budget, 0, false,
                                       std::min(bw, 550), rng, fcache, ws_sub, ws_sub, opts, move_dl, cand)) {
                int sz = static_cast<int>(cand.size());
                if (sz < best_sz) {
                    best_sz = sz;
                    best_cand = std::move(cand);
                    max_new = std::min(max_new, sz - static_cast<int>(d_base.size()));
                }
            }
        }

        // Direct rebuild on d_base (reuses ws_base on step 0!)
        if (best_cand.empty() && std::chrono::steady_clock::now() < move_dl) {
            std::vector<DagNode> cand;
            if (rebuild_cluster_on_dag(p, d_base, missing, max_new, 0, false,
                                       std::min(bw, 550), rng, fcache, ws_base, ws_sub, opts, move_dl, cand)) {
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

    // Move 4 (NEW): 2-for-1 Internal Node Replacement
    //   Pick either:
    //     (A) a non-target shared node u with exclusive upstream cone >= 2 ops (affected <= 8), OR
    //     (B) a pair of close/related non-target nodes (u, v) with combined |affected| <= 8;
    //   Remove their forward cones -> D_base, and test rebuilding AffectedTargets directly on D_base
    //   OR via a single replacement hub w in R1(D_base)!
    auto run_move4_2for1 = [&](const DagInfo& info, double T_temp, bool allow_sa, int bw,
                               std::chrono::steady_clock::time_point move_dl,
                               int force_mode = -1) -> bool {
        // Collect non-target internal nodes with 1 <= affected <= 8
        std::vector<int> non_targets;
        non_targets.reserve(info.N);
        for (int u = n_sv; u < info.N; ++u) {
            if (info.node_to_target[u] < 0 && info.node_aff_count[u] >= 1 &&
                info.node_aff_count[u] <= 8) {
                non_targets.push_back(u);
            }
        }
        if (non_targets.empty()) return false;

        std::vector<int> drop_seeds;
        std::vector<i64> dropped_vals;

        int mode = (force_mode >= 0) ? force_mode : ((non_targets.size() >= 2 && (rng.next() % 3 != 0)) ? 1 : 0);

        if (mode == 1 && non_targets.size() >= 2) {
            // Mode 4B: Pair of close/related non-target nodes (u, v) with combined affected <= 8
            std::vector<std::tuple<double, int, int>> pairs;
            // Sort non_targets by value to find close pairs quickly
            std::vector<int> by_val = non_targets;
            std::sort(by_val.begin(), by_val.end(), [&](int a, int b) {
                return D_work[a].val < D_work[b].val;
            });
            const int M = static_cast<int>(by_val.size());
            // Check value-adjacent pairs + shared-parent / shared-target pairs
            for (int i = 0; i < M; ++i) {
                int u = by_val[i];
                for (int j = i + 1; j < std::min(M, i + 6); ++j) {
                    int v = by_val[j];
                    int comb_aff = popcount128(info.reach_mask[u] | info.reach_mask[v]);
                    if (comb_aff < 2 || comb_aff > 8) continue;
                    bool same_par = (D_work[u].p1 == D_work[v].p1 || D_work[u].p1 == D_work[v].p2 ||
                                     D_work[u].p2 == D_work[v].p1 || D_work[u].p2 == D_work[v].p2);
                    bool share_tgt = (info.reach_mask[u] & info.reach_mask[v]) != 0;
                    i64 vu = static_cast<i64>(D_work[u].val);
                    i64 vv = static_cast<i64>(D_work[v].val);
                    double ratio = static_cast<double>(vv) / static_cast<double>(std::max<i64>(1, vu));
                    i64 g = fast_gcd(vu, vv);
                    double sc = 0.0;
                    if (share_tgt) sc += 20.0;
                    if (same_par) sc += 14.0;
                    if (ratio <= 2.0) sc += 12.0 / ratio;
                    if (g >= 8) sc += static_cast<double>(bitlen64(g)) * 1.5;
                    sc += static_cast<double>(9 - comb_aff) * 1.5;
                    if (sc > 4.0) pairs.push_back({sc, u, v});
                }
            }
            if (pairs.empty()) {
                // Fallback: sample up to 24 random pairs of non-targets with combined aff <= 8
                for (int tries = 0; tries < 24; ++tries) {
                    int u = non_targets[rng.randint(0, static_cast<int>(non_targets.size()) - 1)];
                    int v = non_targets[rng.randint(0, static_cast<int>(non_targets.size()) - 1)];
                    if (u == v) continue;
                    int comb_aff = popcount128(info.reach_mask[u] | info.reach_mask[v]);
                    if (comb_aff >= 2 && comb_aff <= 8) {
                        pairs.push_back({static_cast<double>(9 - comb_aff), u, v});
                    }
                }
            }
            if (!pairs.empty()) {
                std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
                    return std::get<0>(a) > std::get<0>(b);
                });
                int top_k = std::min<int>(static_cast<int>(pairs.size()), 8);
                int pick = (force_mode >= 0) ? 0 : rng.randint(0, top_k - 1);
                int u = std::get<1>(pairs[pick]);
                int v = std::get<2>(pairs[pick]);
                drop_seeds = {u, v};
                dropped_vals = {static_cast<i64>(D_work[u].val), static_cast<i64>(D_work[v].val)};
            }
        }

        if (drop_seeds.empty()) {
            // Mode 4A: Single non-target shared node u with exclusive upstream cone >= 2 ops
            std::vector<std::pair<int, int>> heavy_u;
            for (int u : non_targets) {
                if (info.node_aff_count[u] < 1 || info.node_aff_count[u] > 8) continue;
                std::vector<DagNode> db_chk;
                std::vector<i64> miss_chk;
                drop_nodes_and_prune(D_work, info, {u}, db_chk, miss_chk);
                int freed_u = static_cast<int>(D_work.size()) - static_cast<int>(db_chk.size());
                // Exclusive cone size >= 2 + |miss| implies u's cone has fat to trim
                if (freed_u >= static_cast<int>(miss_chk.size()) + 2 && !miss_chk.empty() && miss_chk.size() <= 8) {
                    heavy_u.push_back({freed_u - static_cast<int>(miss_chk.size()), u});
                }
            }
            if (heavy_u.empty()) return false;
            std::sort(heavy_u.begin(), heavy_u.end(), std::greater<>());
            int top_k = std::min<int>(static_cast<int>(heavy_u.size()), 8);
            int pick = (force_mode >= 0) ? 0 : rng.randint(0, top_k - 1);
            int u = heavy_u[pick].second;
            drop_seeds = {u};
            dropped_vals = {static_cast<i64>(D_work[u].val)};
        }

        std::vector<DagNode> d_base;
        std::vector<i64> missing;
        drop_nodes_and_prune(D_work, info, drop_seeds, d_base, missing);
        if (missing.empty() || missing.size() > 8) return false;

        int freed = static_cast<int>(D_work.size()) - static_cast<int>(d_base.size());
        int slack = (allow_sa && T_temp > 0.25) ? 2 : 0;
        int max_new = freed + slack;

        ws_base.build_from_dag(p, d_base, false);

        std::vector<DagNode> best_cand;
        int best_sz = INF_INT;

        // Option 1: Direct rebuild on D_base (no replacement hub; reuses ws_base!)
        {
            std::vector<DagNode> cand;
            if (rebuild_cluster_on_dag(p, d_base, missing, max_new, 0, false,
                                       std::min(bw, 550), rng, fcache, ws_base, ws_sub, opts, move_dl, cand)) {
                best_sz = static_cast<int>(cand.size());
                best_cand = std::move(cand);
                max_new = std::min(max_new, best_sz - static_cast<int>(d_base.size()));
            }
        }

        // Option 2: Single replacement hub w in R1(D_base) (1-op replacement for 2-for-1 merge!)
        if (missing.size() >= 2 && std::chrono::steady_clock::now() < move_dl) {
            std::vector<i64> r1_hubs =
                discover_candidate_hubs_for_cluster(p, missing, ws_base, fcache, move_dl, /*r1_only_filter=*/true);

            // Also probe R1 neighbors around dropped_vals, their midpoint, gcd, and |u - v|
            std::unordered_set<i64> seen_w(r1_hubs.begin(), r1_hubs.end());
            auto add_r1_neighbors = [&](i64 anchor) {
                if (anchor < 2 || ws_base.r1_sorted.empty()) return;
                auto it = std::lower_bound(ws_base.r1_sorted.begin(), ws_base.r1_sorted.end(), anchor);
                auto jt = it;
                for (int k = 0; k < 2 && jt != ws_base.r1_sorted.end(); ++k, ++jt) {
                    if (seen_w.insert(*jt).second && r1_hubs.size() < 12) r1_hubs.push_back(*jt);
                }
                jt = it;
                for (int k = 0; k < 2 && jt != ws_base.r1_sorted.begin(); ++k) {
                    --jt;
                    if (seen_w.insert(*jt).second && r1_hubs.size() < 12) r1_hubs.push_back(*jt);
                }
            };
            for (i64 dv : dropped_vals) add_r1_neighbors(dv);
            if (dropped_vals.size() == 2) {
                add_r1_neighbors((dropped_vals[0] + dropped_vals[1]) / 2);
                add_r1_neighbors(fast_gcd(dropped_vals[0], dropped_vals[1]));
            }

            int tried_w = 0;
            for (i64 w : r1_hubs) {
                if (tried_w >= 4 || std::chrono::steady_clock::now() >= move_dl) break;
                uint32_t wpk = 0;
                if (!ws_base.find_r1(w, wpk)) continue;
                std::vector<RepairStep> wstep;
                emit_r1_step(ws_base, wpk, w, wstep);
                std::vector<DagNode> d_w = d_base;
                if (!append_repair_to_dag(d_w, wstep, p.value_limit)) continue;
                int rem_b = max_new - static_cast<int>(d_w.size() - d_base.size());
                if (rem_b <= 0) continue;
                ++tried_w;

                std::vector<DagNode> cand;
                if (rebuild_cluster_on_dag(p, d_w, missing, rem_b, 0, false,
                                           std::min(bw, 500), rng, fcache, ws_sub, ws_sub, opts, move_dl, cand)) {
                    int sz = static_cast<int>(cand.size());
                    if (sz < best_sz) {
                        best_sz = sz;
                        best_cand = std::move(cand);
                        max_new = std::min(max_new, sz - static_cast<int>(d_base.size()));
                    }
                }
            }
        }

        if (!best_cand.empty()) {
            bool imp = false, spw = false;
            commit_dag(best_cand, T_temp, allow_sa, imp, spw);
            return imp;
        }
        return false;
    };

    // Move 5: Heavy Basin Ruin (K = 6..14, 20-45% of targets: early-prefix, random, or ratio-cluster)
    //         + Hub Detection + Fast Algebraic & Single-Target Polish BEFORE Metropolis Acceptance!
    auto run_move5_heavy = [&](const DagInfo& info, double T_temp, int bw,
                               std::chrono::steady_clock::time_point move_dl) -> bool {
        const int NT = static_cast<int>(info.targets.size());
        if (NT < 4) return false;

        int lo_k = std::min(6, std::max(2, (NT + 4) / 5));
        int hi_k = std::min(14, std::max(lo_k, (NT * 9) / 20));
        int K = rng.randint(lo_k, hi_k);

        std::vector<int> drop_seeds;
        int ruin_type = rng.randint(0, 2);
        if (ruin_type == 0) {
            // Early-prefix targets (lowest DAG node indices -> breaks early setup lock-in)
            std::vector<std::pair<int, int>> by_pos;
            for (int k = 0; k < NT; ++k) {
                if (info.tnode[k] >= n_sv) by_pos.push_back({info.tnode[k], k});
            }
            std::sort(by_pos.begin(), by_pos.end());
            int take = std::min<int>(K, static_cast<int>(by_pos.size()));
            for (int i = 0; i < take; ++i) drop_seeds.push_back(by_pos[i].first);
        } else if (ruin_type == 1) {
            // Ratio-clustered contiguous window in sorted targets
            int start = rng.randint(0, std::max(0, NT - K));
            for (int i = start; i < std::min(NT, start + K); ++i) {
                if (info.tnode[i] >= n_sv) drop_seeds.push_back(info.tnode[i]);
            }
        } else {
            // Random subset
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

        std::vector<DagNode> start_dag = d_base;
        ws_base.build_from_dag(p, d_base, false);
        auto hubs = discover_candidate_hubs_for_cluster(p, missing, ws_base, fcache, move_dl);
        if (!hubs.empty() && std::chrono::steady_clock::now() < move_dl) {
            RepairOpts h_ropts;
            h_ropts.beam_w = 350;
            h_ropts.enable_cong_v = opts.enable_cong_v;
            h_ropts.enable_cong_r1 = opts.enable_cong_r1;
            h_ropts.enable_shift_factor = false;
            h_ropts.enable_r1_mitm = opts.enable_r1_mitm;
            h_ropts.r1_cong_divs_root = 32;
            h_ropts.r1_cong_beam_nodes = 4;
            auto rh = repair_target_on_dag(hubs[0], ws_base, p.value_limit, 6, fcache, h_ropts, move_dl);
            if (rh.found && rh.cost > 0 && rh.cost <= 6) {
                append_repair_to_dag(start_dag, rh.steps, p.value_limit);
            }
        }

        int rem_budget = max_new - static_cast<int>(start_dag.size() - d_base.size());
        std::vector<DagNode> cand;
        int ord = (rng.next() % 3 == 0) ? 3 : 0;
        bool used_hub = (start_dag.size() != d_base.size());
        if (!rebuild_cluster_on_dag(p, start_dag, missing, rem_budget, ord, false,
                                    std::min(bw, 500), rng, fcache,
                                    used_hub ? ws_sub : ws_base, ws_sub, opts, move_dl, cand)) {
            if (used_hub && std::chrono::steady_clock::now() < move_dl) {
                if (!rebuild_cluster_on_dag(p, d_base, missing, max_new, 0, false,
                                            std::min(bw, 500), rng, fcache,
                                            ws_base, ws_sub, opts, move_dl, cand)) {
                    return false;
                }
            } else {
                return false;
            }
        }

        // Fast deterministic polish: Move 6 algebraic rewrite + quick 1-target polish on top 3 excl
        if (opts.enable_move6 && std::chrono::steady_clock::now() < move_dl) {
            cand = apply_algebraic_dag_rewrite(p, cand, ws_sub, move_dl);
        }
        if (opts.enable_move1 && std::chrono::steady_clock::now() < move_dl) {
            DagInfo cinfo = analyze_dag(p, cand);
            std::vector<std::pair<int, int>> top_t;
            for (size_t k = 0; k < cinfo.targets.size(); ++k) {
                if (cinfo.excl_cost[k] >= 3) top_t.push_back({cinfo.excl_cost[k], static_cast<int>(k)});
            }
            std::sort(top_t.begin(), top_t.end(), std::greater<>());
            int p_lim = std::min<int>(static_cast<int>(top_t.size()), 3);
            for (int k = 0; k < p_lim && std::chrono::steady_clock::now() < move_dl; ++k) {
                int ti = top_t[k].second;
                if (ti >= static_cast<int>(cinfo.targets.size()) || cinfo.excl_cost[ti] < 3) continue;
                std::vector<DagNode> cb;
                std::vector<i64> cm;
                drop_nodes_and_prune(cand, cinfo, {cinfo.tnode[ti]}, cb, cm);
                if (cm.size() != 1) continue;
                ws_sub.build_from_dag(p, cb, false);
                RepairOpts p_ropts;
                p_ropts.beam_w = 400;
                p_ropts.enable_cong_v = opts.enable_cong_v;
                p_ropts.enable_cong_r1 = opts.enable_cong_r1;
                p_ropts.enable_shift_factor = false;
                p_ropts.enable_r1_mitm = opts.enable_r1_mitm;
                p_ropts.r1_cong_divs_root = 32;
                p_ropts.r1_cong_beam_nodes = 4;
                auto rr = repair_target_on_dag(cm[0], ws_sub, p.value_limit,
                                               cinfo.excl_cost[ti] - 1, fcache, p_ropts, move_dl);
                if (rr.found && rr.cost < cinfo.excl_cost[ti]) {
                    std::vector<DagNode> nc = cb;
                    if (append_repair_to_dag(nc, rr.steps, p.value_limit)) {
                        auto pr = prune_and_dedup_dag(p, nc);
                        if (!pr.empty() && pr.size() < cand.size()) {
                            cand = std::move(pr);
                            cinfo = analyze_dag(p, cand);
                        }
                    }
                }
            }
        }

        bool imp = false, spw = false;
        commit_dag(cand, T_temp, true, imp, spw);
        return imp;
    };

    // Batch Leaf-R2 Sweep Helper: builds R2(D_base) ONCE and fires search_r2_mitm across
    // all heavy unlocked leaf targets (excl >= min_excl, up to max_batch) simultaneously!
    auto run_batch_leaf_r2_sweep = [&](int min_excl, int max_batch, double T_temp, bool allow_sa,
                                       bool core_only,
                                       std::chrono::steady_clock::time_point move_dl) -> bool {
        if (std::chrono::steady_clock::now() >= move_dl) return false;
        DagInfo info = analyze_dag(p, D_work);
        std::vector<std::pair<int, int>> heavy;  // (excl, tidx)
        for (size_t k = 0; k < info.targets.size(); ++k) {
            if (info.excl_cost[k] >= min_excl && info.tnode[k] >= n_sv) {
                heavy.push_back({info.excl_cost[k], static_cast<int>(k)});
            }
        }
        if (heavy.empty()) return false;
        std::sort(heavy.begin(), heavy.end(), [&](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return info.targets[a.second] > info.targets[b.second];
        });
        if (static_cast<int>(heavy.size()) > max_batch) {
            heavy.resize(static_cast<size_t>(max_batch));
        }

        std::vector<int> drop_seeds;
        drop_seeds.reserve(heavy.size());
        for (auto [ex, tk] : heavy) drop_seeds.push_back(info.tnode[tk]);

        std::vector<DagNode> d_base;
        std::vector<i64> missing;
        drop_nodes_and_prune(D_work, info, drop_seeds, d_base, missing);
        if (missing.empty()) return false;

        i64 max_T = 1;
        for (i64 mv : missing) if (mv > max_T) max_T = mv;

        ws_base.build_from_dag(p, d_base, core_only);
        r2_ws.build_from_r1(ws_base, p.value_limit, max_T, opts.r2_cap, n_sv, move_dl);

        // Fire search_r2_mitm + Active-R2 Upgrade 2 (R1 Congruence) + Active-R2 Upgrade 3 (Shifted Factorization)!
        auto run_batch_target_r2 = [&](i64 T, const R1Workspace& ws_use, int budget,
                                       int& best_c, std::vector<RepairStep>& best_st) {
            search_r2_mitm(T, ws_use, r2_ws, p.value_limit, budget, best_c, best_st, move_dl);

            auto commit_batch_raw = [&](const std::vector<RepairStep>& raw) {
                if (static_cast<int>(raw.size()) >= best_c) return;
                std::vector<RepairStep> clean;
                int c = finalize_and_verify_chain(ws_use, T, p.value_limit, raw, clean);
                if (c < best_c) {
                    best_c = c;
                    best_st = std::move(clean);
                }
            };

            if (opts.enable_cong_r1 && best_c > 3 && std::chrono::steady_clock::now() < move_dl) {
                std::vector<CongR1Cand> dummy_sh;
                scan_r1_congruence_on_state(T, 0, ws_use, &r2_ws, p.value_limit, best_c,
                                            80, 256, 32, move_dl, commit_batch_raw, dummy_sh);
            }
            if (opts.enable_shift_factor && budget >= 4 && T >= (1LL << 24) && best_c > 3 &&
                std::chrono::steady_clock::now() < move_dl) {
                std::vector<MitmPreSeed> dummy_seeds;
                scan_shifted_factorization(T, ws_use, &r2_ws, p.value_limit, budget, best_c,
                                           best_st, dummy_seeds, fcache, move_dl);
            }
        };

        std::vector<int> improved_nodes;
        std::vector<std::vector<RepairStep>> improved_steps;
        int total_saved_est = 0;

        for (auto [ex, tk] : heavy) {
            if (std::chrono::steady_clock::now() >= move_dl) break;
            i64 T = info.targets[tk];
            int budget = std::min(ex - 1, 9);
            if (budget < 3) continue;
            int best_c = budget + 1;
            std::vector<RepairStep> best_st;
            run_batch_target_r2(T, ws_base, budget, best_c, best_st);
            if (best_c <= budget && best_c < ex) {
                improved_nodes.push_back(info.tnode[tk]);
                improved_steps.push_back(std::move(best_st));
                total_saved_est += (ex - best_c);
            }
        }

        if (improved_nodes.empty()) return false;

        // Partial-batch commit: drop ONLY the improved leaf targets from D_work -> d_keep.
        // Since d_base is a subset of d_keep, all R2 steps on d_base are 100% valid on d_keep!
        std::vector<DagNode> d_keep;
        std::vector<i64> rem_imp;
        drop_nodes_and_prune(D_work, info, improved_nodes, d_keep, rem_imp);

        bool all_ok = true;
        for (const auto& st : improved_steps) {
            if (!append_repair_to_dag(d_keep, st, p.value_limit)) {
                all_ok = false;
                break;
            }
        }
        if (!all_ok) return false;

        bool imp = false, spilled_worse = false;
        bool accepted = commit_dag(d_keep, T_temp, allow_sa, imp, spilled_worse);
        (void)total_saved_est;

        // Zero-spill V_core (46-node) fallback if full V_avail spilled worse!
        if (spilled_worse && !accepted && !core_only && std::chrono::steady_clock::now() < move_dl) {
            ws_sub.build_from_dag(p, d_base, true);
            r2_ws.build_from_r1(ws_sub, p.value_limit, max_T, opts.r2_cap, n_sv, move_dl);
            std::vector<int> imp_nodes_c;
            std::vector<std::vector<RepairStep>> imp_steps_c;
            for (auto [ex, tk] : heavy) {
                if (std::chrono::steady_clock::now() >= move_dl) break;
                i64 T = info.targets[tk];
                int budget = std::min(ex - 1, 9);
                if (budget < 3) continue;
                int best_c = budget + 1;
                std::vector<RepairStep> best_st;
                run_batch_target_r2(T, ws_sub, budget, best_c, best_st);
                if (best_c <= budget && best_c < ex) {
                    imp_nodes_c.push_back(info.tnode[tk]);
                    imp_steps_c.push_back(std::move(best_st));
                }
            }
            if (!imp_nodes_c.empty()) {
                std::vector<DagNode> d_keep_c;
                std::vector<i64> rem_c;
                drop_nodes_and_prune(D_work, info, imp_nodes_c, d_keep_c, rem_c);
                bool ok_c = true;
                for (const auto& st : imp_steps_c) {
                    if (!append_repair_to_dag(d_keep_c, st, p.value_limit)) {
                        ok_c = false;
                        break;
                    }
                }
                if (ok_c) {
                    bool imp2 = false, sp2 = false;
                    commit_dag(d_keep_c, T_temp, allow_sa, imp2, sp2);
                    imp = imp || imp2;
                }
            }
        }
        return imp;
    };

    // Move 7 (NEW): Batch Heavy-Target R2 op R2 +- R2 Ruin & Repair
    //   Destroys 4..12 highest-excl targets (or >= 1 on small puzzles), builds R2(D_base) ONCE,
    //   repairs via search_r2_mitm + greedy intermediate harvesting (with V_core zero-spill fallback).
    auto run_move7_batch_r2 = [&](const DagInfo& info, double T_temp, bool allow_sa, int bw,
                                  std::chrono::steady_clock::time_point move_dl,
                                  int force_mode = -1) -> bool {
        const int NT = static_cast<int>(info.targets.size());
        if (NT == 0 || std::chrono::steady_clock::now() >= move_dl) return false;

        int mode = (force_mode >= 0) ? force_mode : ((rng.next() % 2 == 0) ? 0 : 1);

        // Mode 7A: Disjoint heavy leaf batch (4..12 targets, or >= 1 if fewer heavy leaves exist)
        if (mode == 0) {
            bool core_first = (rng.next() % 5 == 0);
            int k_max = rng.randint(4, 12);
            if (run_batch_leaf_r2_sweep(4, k_max, T_temp, allow_sa, core_first, move_dl)) {
                return true;
            }
            // Fall through to Mode 7B if no disjoint leaf win and time remains
            if (force_mode == 0 || std::chrono::steady_clock::now() >= move_dl) return false;
        }

        // Mode 7B: Full batch ruin of 4..10 heavy targets -> R2 MITM first + greedy harvesting rebuild!
        std::vector<std::pair<int, int>> ranked;
        ranked.reserve(NT);
        for (int k = 0; k < NT; ++k) {
            if (info.tnode[k] < n_sv) continue;
            int sc = info.excl_cost[k] * 6 + bitlen64(info.targets[k]);
            ranked.push_back({sc, k});
        }
        if (ranked.empty()) return false;
        std::sort(ranked.begin(), ranked.end(), std::greater<>());

        int K = std::min<int>(static_cast<int>(ranked.size()), rng.randint(4, 10));
        if (K < 1) return false;

        // Slight randomization within top pool so repeated SA calls explore different batches
        std::vector<int> drop_seeds;
        drop_seeds.reserve(K);
        int pool_lim = std::min<int>(static_cast<int>(ranked.size()), std::max(K, K + 4));
        std::vector<int> pick_idx(pool_lim);
        std::iota(pick_idx.begin(), pick_idx.end(), 0);
        if (force_mode < 0 && pool_lim > K) {
            for (int i = 0; i < K; ++i) {
                int j = rng.randint(i, pool_lim - 1);
                std::swap(pick_idx[i], pick_idx[j]);
            }
        }
        for (int i = 0; i < K; ++i) {
            drop_seeds.push_back(info.tnode[ranked[pick_idx[i]].second]);
        }

        std::vector<DagNode> d_base;
        std::vector<i64> missing;
        drop_nodes_and_prune(D_work, info, drop_seeds, d_base, missing);
        if (missing.empty() || missing.size() > 14) return false;

        int freed = static_cast<int>(D_work.size()) - static_cast<int>(d_base.size());
        int slack = (allow_sa && T_temp > 0.25) ? 2 : 0;
        int max_new = freed + slack;

        i64 max_T = 1;
        for (i64 mv : missing) if (mv > max_T) max_T = mv;

        auto attempt_r2_batch_rebuild = [&](bool core_only, std::vector<DagNode>& cand_out) -> bool {
            R1Workspace& ws_use = core_only ? ws_sub : ws_base;
            ws_use.build_from_dag(p, d_base, core_only);
            r2_ws.build_from_r1(ws_use, p.value_limit, max_T, opts.r2_cap, n_sv, move_dl);

            struct R2BatchHit {
                int cost;
                i64 target;
                std::vector<RepairStep> steps;
            };
            std::vector<R2BatchHit> r2_hits;
            std::vector<i64> leftover;

            for (i64 T : missing) {
                if (std::chrono::steady_clock::now() >= move_dl) return false;
                int best_c = 10;
                std::vector<RepairStep> best_st;
                search_r2_mitm(T, ws_use, r2_ws, p.value_limit, 9, best_c, best_st, move_dl);
                auto commit_m7_raw = [&](const std::vector<RepairStep>& raw) {
                    if (static_cast<int>(raw.size()) >= best_c) return;
                    std::vector<RepairStep> clean;
                    int c = finalize_and_verify_chain(ws_use, T, p.value_limit, raw, clean);
                    if (c < best_c) {
                        best_c = c;
                        best_st = std::move(clean);
                    }
                };
                if (opts.enable_cong_r1 && best_c > 3 && std::chrono::steady_clock::now() < move_dl) {
                    std::vector<CongR1Cand> dummy_sh;
                    scan_r1_congruence_on_state(T, 0, ws_use, &r2_ws, p.value_limit, best_c,
                                                64, 256, 24, move_dl, commit_m7_raw, dummy_sh);
                }
                if (opts.enable_shift_factor && T >= (1LL << 24) && best_c > 3 &&
                    std::chrono::steady_clock::now() < move_dl) {
                    std::vector<MitmPreSeed> dummy_seeds;
                    scan_shifted_factorization(T, ws_use, &r2_ws, p.value_limit, 9, best_c,
                                               best_st, dummy_seeds, fcache, move_dl);
                }
                if (best_c <= 8) {
                    r2_hits.push_back(R2BatchHit{best_c, T, std::move(best_st)});
                } else {
                    leftover.push_back(T);
                }
            }
            if (r2_hits.empty()) return false;

            std::sort(r2_hits.begin(), r2_hits.end(), [](const R2BatchHit& a, const R2BatchHit& b) {
                if (a.cost != b.cost) return a.cost < b.cost;
                return a.target < b.target;
            });

            std::vector<DagNode> cur = d_base;
            for (const auto& h : r2_hits) {
                if (!append_repair_to_dag(cur, h.steps, p.value_limit)) return false;
            }
            int spent = static_cast<int>(cur.size() - d_base.size());
            if (spent > max_new) return false;

            if (!leftover.empty()) {
                int rem_b = max_new - spent;
                if (rem_b <= 0) return false;
                if (!rebuild_cluster_on_dag(p, cur, leftover, rem_b, 0, core_only,
                                            std::min(bw, 550), rng, fcache, ws_sub, ws_sub,
                                            opts, move_dl, cand_out)) {
                    return false;
                }
            } else {
                auto pruned = prune_and_dedup_dag(p, cur);
                if (pruned.empty()) return false;
                cand_out = std::move(pruned);
            }
            return true;
        };

        std::vector<DagNode> cand;
        bool imp = false, spilled_worse = false, accepted = false;
        if (attempt_r2_batch_rebuild(false, cand)) {
            accepted = commit_dag(cand, T_temp, allow_sa, imp, spilled_worse);
        }
        if (spilled_worse && !accepted && std::chrono::steady_clock::now() < move_dl) {
            std::vector<DagNode> cand_core;
            if (attempt_r2_batch_rebuild(true, cand_core)) {
                bool imp2 = false, sp2 = false;
                commit_dag(cand_core, T_temp, allow_sa, imp2, sp2);
                imp = imp || imp2;
            }
        }
        return imp;
    };

    // Move 8 (NEW): Shared-Node Value Perturbation (targets shared & multiplicative families!)
    //   Picks a non-target shared node u (fanout >= 2, 2 <= |affected| <= 10), removes its forward
    //   cone -> D_base, proposes alternative nearby / algebraic hub values u' in R1(D_base) (closest
    //   to u, gcd/shifted-gcd of affected targets, u/d), materializes u', and rebuilds AffectedTargets!
    auto run_move8_perturb = [&](int u_node, const DagInfo& info, double T_temp, bool allow_sa,
                                 int bw, std::chrono::steady_clock::time_point move_dl) -> bool {
        if (u_node < n_sv || u_node >= info.N) return false;
        if (info.node_to_target[u_node] >= 0) return false;
        if (info.consumers[u_node].size() < 2) return false;
        int aff = info.node_aff_count[u_node];
        if (aff < 2 || aff > 10) return false;

        const i64 u_val = static_cast<i64>(D_work[u_node].val);
        std::vector<DagNode> d_base;
        std::vector<i64> missing;
        drop_nodes_and_prune(D_work, info, {u_node}, d_base, missing);
        if (missing.size() < 2 || missing.size() > 10) return false;

        int freed = static_cast<int>(D_work.size()) - static_cast<int>(d_base.size());
        int slack = (allow_sa && T_temp > 0.25) ? 2 : 0;
        int max_new = freed + slack;

        ws_base.build_from_dag(p, d_base, false);

        // Propose candidate replacement values u' != u_val
        struct PerturbCand {
            double score;
            i64 val;
            bool in_r1;
        };
        std::unordered_map<i64, PerturbCand> cands;
        cands.reserve(64);

        auto add_cand = [&](i64 w, double base_bonus) {
            if (w < 2 || w > p.value_limit || w == u_val || ws_base.has_v(w)) return;
            bool in_r1 = ws_base.contains_r1(w);
            double sc = base_bonus + (in_r1 ? 35.0 : 0.0);
            int div_hits = 0, near_hits = 0;
            for (i64 T : missing) {
                if (T >= w) {
                    if ((T % w) == 0) {
                        ++div_hits;
                    } else {
                        i64 q = (T + w / 2) / w;
                        if (q >= 1 && q <= 1024) {
                            i64 rem = std::abs(T - q * w);
                            if (rem <= 2048 || ws_base.has_v(rem) || ws_base.contains_r1(rem)) {
                                ++near_hits;
                            }
                        }
                    }
                }
            }
            sc += static_cast<double>(div_hits) * 16.0 + static_cast<double>(near_hits) * 8.0;
            auto it = cands.find(w);
            if (it == cands.end() || sc > it->second.score) {
                cands[w] = PerturbCand{sc, w, in_r1};
            }
        };

        // 1. Closest R1(D_base) neighbors to u_val
        if (!ws_base.r1_sorted.empty()) {
            auto it = std::lower_bound(ws_base.r1_sorted.begin(), ws_base.r1_sorted.end(), u_val);
            auto jt = it;
            for (int k = 0; k < 3 && jt != ws_base.r1_sorted.end(); ++k, ++jt) {
                add_cand(*jt, 14.0 - k * 2.0);
            }
            jt = it;
            for (int k = 0; k < 3 && jt != ws_base.r1_sorted.begin(); ++k) {
                --jt;
                add_cand(*jt, 14.0 - k * 2.0);
            }
        }

        // 2. Exact divisors u_val / d (and small multiples u_val * d <= vl)
        for (i64 d = 2; d <= 16; ++d) {
            if ((u_val % d) == 0) add_cand(u_val / d, 18.0);
            if (d <= 8 && static_cast<i128>(u_val) * d <= p.value_limit) {
                add_cand(u_val * d, 12.0);
            }
        }
        for (i64 v : ws_base.v_sorted) {
            if (v < 2) continue;
            if (v > u_val) break;
            if ((u_val % v) == 0) add_cand(u_val / v, 18.0);
        }

        // 3. Pairwise gcd, shifted-gcd, and Diff-GCD of AffectedTargets(u)
        std::vector<i64> ms = missing;
        std::sort(ms.begin(), ms.end());
        static constexpr int SH[5] = {-2, -1, 0, 1, 2};
        for (size_t i = 0; i < ms.size(); ++i) {
            for (size_t j = i + 1; j < ms.size(); ++j) {
                i64 g = fast_gcd(ms[i], ms[j]);
                if (g >= 4) add_cand(g, 22.0);
                i64 diff = ms[j] - ms[i];
                if (diff >= 4) add_cand(diff, 10.0);
                for (int s1 : SH) {
                    for (int s2 : SH) {
                        if (s1 == 0 && s2 == 0) continue;
                        i64 a = ms[i] + s1, b = ms[j] + s2;
                        if (a >= 4 && b >= 4) {
                            i64 gs = fast_gcd(a, b);
                            if (gs >= 8) add_cand(gs, 16.0);
                        }
                    }
                }
            }
        }
        if (ms.size() >= 3) {
            for (size_t i = 0; i + 2 < ms.size(); ++i) {
                i64 dg = fast_gcd(ms[i + 1] - ms[i], ms[i + 2] - ms[i + 1]);
                if (dg >= 4) add_cand(dg, 20.0);
            }
        }

        // 4. R1-filtered hubs from cluster hub discovery (backward collisions + smooth subproducts)
        auto r1_hubs =
            discover_candidate_hubs_for_cluster(p, missing, ws_base, fcache, move_dl, true);
        for (i64 h : r1_hubs) add_cand(h, 24.0);

        std::vector<PerturbCand> ranked;
        ranked.reserve(cands.size());
        for (const auto& [val, pc] : cands) ranked.push_back(pc);
        std::sort(ranked.begin(), ranked.end(), [](const PerturbCand& a, const PerturbCand& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.val < b.val;
        });

        std::vector<DagNode> best_cand;
        int best_sz = INF_INT;
        int tried = 0;

        for (const auto& pc : ranked) {
            if (tried >= 4 || std::chrono::steady_clock::now() >= move_dl) break;
            std::vector<RepairStep> u_steps;
            if (pc.in_r1) {
                uint32_t pk = 0;
                if (!ws_base.find_r1(pc.val, pk)) continue;
                emit_r1_step(ws_base, pk, pc.val, u_steps);
            } else {
                TwoOpHit h2 = check_2op_on_ws(pc.val, ws_base, p.value_limit);
                if (!h2.found) continue;
                emit_2op_steps(ws_base, pc.val, h2, u_steps);
            }

            std::vector<DagNode> d_u = d_base;
            if (!append_repair_to_dag(d_u, u_steps, p.value_limit)) continue;
            int rem_b = max_new - static_cast<int>(d_u.size() - d_base.size());
            if (rem_b <= 0) continue;
            ++tried;

            std::vector<DagNode> cand;
            if (rebuild_cluster_on_dag(p, d_u, missing, rem_b, 0, false,
                                       std::min(bw, 550), rng, fcache, ws_sub, ws_sub,
                                       opts, move_dl, cand)) {
                int sz = static_cast<int>(cand.size());
                if (sz < best_sz) {
                    best_sz = sz;
                    best_cand = std::move(cand);
                    max_new = std::min(max_new, sz - static_cast<int>(d_base.size()));
                }
            }
        }

        if (!best_cand.empty()) {
            bool imp = false, spilled_worse = false;
            bool accepted = commit_dag(best_cand, T_temp, allow_sa, imp, spilled_worse);
            if (spilled_worse && !accepted && std::chrono::steady_clock::now() < move_dl) {
                std::vector<DagNode> cand_core;
                if (rebuild_cluster_on_dag(p, d_base, missing, freed, 0, true,
                                           std::min(bw, 450), rng, fcache, ws_sub, ws_sub,
                                           opts, move_dl, cand_core)) {
                    bool imp2 = false, sp2 = false;
                    commit_dag(cand_core, T_temp, allow_sa, imp2, sp2);
                    imp = imp || imp2;
                }
            }
            return imp;
        }
        return false;
    };

    // ------------------------------------------------------------------------
    // Phase 0: Fast Deterministic Initial Polish
    //          (Move 6 + Phase 0C Full-Puzzle Congruence/Shifted-Factor Sweep
    //           + Phase 0B Batch R2+Congruence+Factor Sweep + Move 1/2/3/4/8)
    // ------------------------------------------------------------------------
    run_move6_polish();

    const auto init_sweep_dl =
        start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                       std::chrono::duration<double>(opts.time_per_puzzle * 0.36));

    // Phase 0C: Full-Puzzle Congruence + Shifted-Factor Sweep at startup over ALL targets with excl >= 4!
    uint64_t ver_after_phase0c = dag_version;
    bool ran_phase0c = false;
    if (opts.enable_phase0c && std::chrono::steady_clock::now() < init_sweep_dl) {
        ran_phase0c = true;
        DagInfo info = analyze_dag(p, D_work);
        std::vector<int> heavy_ord;
        heavy_ord.reserve(info.targets.size());
        for (size_t k = 0; k < info.targets.size(); ++k) {
            if (info.excl_cost[k] >= 4 && info.tnode[k] >= n_sv) {
                heavy_ord.push_back(static_cast<int>(k));
            }
        }
        std::sort(heavy_ord.begin(), heavy_ord.end(), [&](int a, int b) {
            if (info.excl_cost[a] != info.excl_cost[b]) return info.excl_cost[a] > info.excl_cost[b];
            return info.targets[a] > info.targets[b];
        });
        const int p0c_bw = std::max(opts.beam_w, 1200);
        bool p0c_imp = false;
        for (int ti : heavy_ord) {
            if (std::chrono::steady_clock::now() >= init_sweep_dl) break;
            if (ti >= static_cast<int>(info.excl_cost.size()) || info.excl_cost[ti] < 4) continue;
            uint64_t ver_before = dag_version;
            if (run_move1_target(ti, info, 0.0, false, p0c_bw, init_sweep_dl, true)) {
                p0c_imp = true;
            }
            if (dag_version != ver_before) info = analyze_dag(p, D_work);
        }
        if (p0c_imp) run_move6_polish();
        ver_after_phase0c = dag_version;
    }

    for (int r = 0; r < std::max(1, opts.rounds); ++r) {
        if (std::chrono::steady_clock::now() >= init_sweep_dl) break;
        bool any_imp = false;

        // Phase 0B: Amortized Batch Leaf-R2 + Active-R2 Congruence/Shifted-Factor Sweep (excl >= 4)
        if (opts.enable_batch_r2 && std::chrono::steady_clock::now() < init_sweep_dl) {
            if (run_batch_leaf_r2_sweep(4, 16, 0.0, false, false, init_sweep_dl)) {
                any_imp = true;
            }
        }

        // Deterministic Move 1 sweep over unlocked targets sorted by excl desc
        // (skip redundant excl>=4 re-check on round 0 if Phase 0C already swept unchanged DAG!)
        if (opts.enable_move1) {
            DagInfo info = analyze_dag(p, D_work);
            std::vector<int> tord(info.targets.size());
            std::iota(tord.begin(), tord.end(), 0);
            std::sort(tord.begin(), tord.end(), [&](int a, int b) {
                if (info.excl_cost[a] != info.excl_cost[b]) return info.excl_cost[a] > info.excl_cost[b];
                return info.targets[a] > info.targets[b];
            });
            const bool skip_already_p0c = (r == 0 && ran_phase0c && dag_version == ver_after_phase0c);
            for (int ti : tord) {
                if (std::chrono::steady_clock::now() >= init_sweep_dl) break;
                if (ti >= static_cast<int>(info.excl_cost.size()) || info.excl_cost[ti] < 2) continue;
                if (skip_already_p0c && info.excl_cost[ti] >= 4) continue;
                uint64_t ver_before = dag_version;
                bool imp = run_move1_target(ti, info, 0.0, false, opts.beam_w, init_sweep_dl, true);
                if (imp) any_imp = true;
                if (dag_version != ver_before) info = analyze_dag(p, D_work);
            }
        }

        // Deterministic Move 2 sweep on top shared / locked nodes (2 <= aff <= 14)
        if (opts.enable_move2 && std::chrono::steady_clock::now() < init_sweep_dl) {
            DagInfo info = analyze_dag(p, D_work);
            std::vector<std::pair<int, int>> shared_nodes;
            for (int u = n_sv; u < info.N; ++u) {
                int aff = info.node_aff_count[u];
                if (aff >= 2 && aff <= 14) {
                    int prio = (info.node_to_target[u] >= 0 ? 60 : 0) + (16 - aff);
                    shared_nodes.push_back({prio, u});
                }
            }
            std::sort(shared_nodes.begin(), shared_nodes.end(), std::greater<>());
            int lim = std::min<int>(static_cast<int>(shared_nodes.size()), 8);
            for (int k = 0; k < lim; ++k) {
                if (std::chrono::steady_clock::now() >= init_sweep_dl) break;
                uint64_t ver_before = dag_version;
                if (run_move2_node(shared_nodes[k].second, info, 0.0, false,
                                   std::min(opts.beam_w, 600), init_sweep_dl)) {
                    any_imp = true;
                    break;
                }
                if (dag_version != ver_before) break;
            }
        }

        // Quick deterministic Move 3 check (all 4 strategies once)
        if (opts.enable_move3 && std::chrono::steady_clock::now() < init_sweep_dl) {
            DagInfo info = analyze_dag(p, D_work);
            for (int st = 0; st < 4; ++st) {
                if (std::chrono::steady_clock::now() >= init_sweep_dl) break;
                uint64_t ver_before = dag_version;
                if (run_move3_hub(info, 0.0, false, std::min(opts.beam_w, 600), init_sweep_dl, st)) {
                    any_imp = true;
                }
                if (dag_version != ver_before) info = analyze_dag(p, D_work);
            }
        }

        // Quick deterministic Move 4 check (both Mode 4B pair & Mode 4A single heavy non-target)
        if (opts.enable_move4 && std::chrono::steady_clock::now() < init_sweep_dl) {
            DagInfo info = analyze_dag(p, D_work);
            for (int fm = 1; fm >= 0; --fm) {
                if (std::chrono::steady_clock::now() >= init_sweep_dl) break;
                uint64_t ver_before = dag_version;
                if (run_move4_2for1(info, 0.0, false, std::min(opts.beam_w, 600), init_sweep_dl, fm)) {
                    any_imp = true;
                }
                if (dag_version != ver_before) info = analyze_dag(p, D_work);
            }
        }

        // Quick deterministic Move 8 check (Shared-Node Value Perturbation on top 4 shared nodes)
        if (opts.enable_move8 && std::chrono::steady_clock::now() < init_sweep_dl) {
            DagInfo info = analyze_dag(p, D_work);
            std::vector<std::pair<int, int>> sh_nodes;
            for (int u = n_sv; u < info.N; ++u) {
                if (info.node_to_target[u] < 0 && info.consumers[u].size() >= 2 &&
                    info.node_aff_count[u] >= 2 && info.node_aff_count[u] <= 10) {
                    int prio = static_cast<int>(info.consumers[u].size()) * 10 + (12 - info.node_aff_count[u]);
                    sh_nodes.push_back({prio, u});
                }
            }
            std::sort(sh_nodes.begin(), sh_nodes.end(), std::greater<>());
            int lim = std::min<int>(static_cast<int>(sh_nodes.size()), 4);
            for (int k = 0; k < lim; ++k) {
                if (std::chrono::steady_clock::now() >= init_sweep_dl) break;
                uint64_t ver_before = dag_version;
                if (run_move8_perturb(sh_nodes[k].second, info, 0.0, false,
                                      std::min(opts.beam_w, 550), init_sweep_dl)) {
                    any_imp = true;
                    break;
                }
                if (dag_version != ver_before) break;
            }
        }

        if (any_imp) run_move6_polish();
        if (!any_imp) break;
    }

    // ------------------------------------------------------------------------
    // Phase 1: Adaptive Whole-DAG Simulated Annealing v3 Loop
    //   Geometric cooling 1.5 -> 0.04 + reheating + bonus iters/time when improving
    //   Moves 1..6 + Move 7 (Batch Heavy-Target R2 Ruin) + Move 8 (Shared-Node Perturb)
    // ------------------------------------------------------------------------
    const double T_init = 1.5;
    const double T_min = 0.04;
    const int base_iters = std::max(0, opts.sa_iters);
    int eff_total_iters = base_iters;
    const int max_bonus_iters = base_iters + std::min(180, base_iters / 2);
    const double cool = (base_iters > 0) ? std::pow(T_min / T_init, 1.0 / static_cast<double>(base_iters)) : 1.0;

    double T_temp = T_init;
    int no_improve = 0;
    int last_imp_iter = -1000;
    auto last_imp_tp = start_tp;
    int last_move7_iter = -100;
    int move7_runs = 0;
    const bool only_move7 = opts.enable_move7 && !opts.enable_move1 && !opts.enable_move2 &&
                            !opts.enable_move3 && !opts.enable_move4 && !opts.enable_move5 &&
                            !opts.enable_move6 && !opts.enable_move8;
    int reheat_threshold = std::max(45, base_iters / 5);

    for (int iter = 0; iter < eff_total_iters; ++iter) {
        auto now = std::chrono::steady_clock::now();
        if (now >= hard_deadline) break;
        if (now >= soft_deadline && (iter - last_imp_iter) > 35 &&
            std::chrono::duration<double>(now - last_imp_tp).count() >= 2.2) {
            break;
        }
        if (best_len <= 1) break;

        DagInfo info = analyze_dag(p, D_work);
        const int NT = static_cast<int>(info.targets.size());
        if (NT == 0) break;

        auto move_dl = std::min(hard_deadline, now + std::chrono::milliseconds(550));
        auto move7_dl = std::min(hard_deadline, now + std::chrono::milliseconds(1100));

        double r = rng.uniform01();
        bool improved_best = false;

        auto pick_and_run_move8 = [&]() -> bool {
            std::vector<int> sh_cands;
            sh_cands.reserve(info.N);
            for (int u = n_sv; u < info.N; ++u) {
                if (info.node_to_target[u] < 0 && info.consumers[u].size() >= 2 &&
                    info.node_aff_count[u] >= 2 && info.node_aff_count[u] <= 10) {
                    sh_cands.push_back(u);
                }
            }
            if (sh_cands.empty()) return false;
            int u_pick = sh_cands[rng.randint(0, static_cast<int>(sh_cands.size()) - 1)];
            int u_sc = static_cast<int>(info.consumers[u_pick].size()) * 6 + (12 - info.node_aff_count[u_pick]);
            for (int s = 0; s < 2; ++s) {
                int uc = sh_cands[rng.randint(0, static_cast<int>(sh_cands.size()) - 1)];
                int sc = static_cast<int>(info.consumers[uc].size()) * 6 + (12 - info.node_aff_count[uc]);
                if (sc > u_sc) {
                    u_sc = sc;
                    u_pick = uc;
                }
            }
            return run_move8_perturb(u_pick, info, T_temp, true, std::min(opts.beam_w, 600), move_dl);
        };

        if (r < 0.22 && opts.enable_move1) {
            // Move 1: Fast Single-Target Ruin & 2-Stage MITM Repair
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
                    improved_best = run_move1_target(pick, info, T_temp, true,
                                                     std::min(opts.beam_w, 750), move_dl);
                } else if (opts.enable_move2 && info.tnode[pick] >= n_sv) {
                    improved_best = run_move2_node(info.tnode[pick], info, T_temp, true,
                                                   std::min(opts.beam_w, 650), move_dl);
                }
            }
        } else if (r < 0.40 && opts.enable_move2) {
            // Move 2: Expanded Shared-Node & Locked-Target Cone Ruin (2 <= |affected| <= 14)
            std::vector<int> cands;
            cands.reserve(info.N);
            for (int u = n_sv; u < info.N; ++u) {
                if (info.node_aff_count[u] >= 2 && info.node_aff_count[u] <= 14) {
                    cands.push_back(u);
                }
            }
            if (!cands.empty()) {
                int u_pick = cands[rng.randint(0, static_cast<int>(cands.size()) - 1)];
                int u_score = (info.node_to_target[u_pick] >= 0 ? 12 : 0) +
                              (15 - info.node_aff_count[u_pick]);
                for (int s = 0; s < 2; ++s) {
                    int uc = cands[rng.randint(0, static_cast<int>(cands.size()) - 1)];
                    int sc = (info.node_to_target[uc] >= 0 ? 12 : 0) + (15 - info.node_aff_count[uc]);
                    if (sc > u_score) {
                        u_score = sc;
                        u_pick = uc;
                    }
                }
                improved_best = run_move2_node(u_pick, info, T_temp, true,
                                               std::min(opts.beam_w, 700), move_dl);
            } else if (opts.enable_move1) {
                int c = rng.randint(0, NT - 1);
                improved_best = run_move1_target(c, info, T_temp, true, opts.beam_w, move_dl);
            }
        } else if (r < 0.54 && opts.enable_move3) {
            // Move 3: Upgraded Global Multi-Target Hub Insertion (K = 2..6)
            improved_best = run_move3_hub(info, T_temp, true, std::min(opts.beam_w, 700), move_dl);
        } else if (r < 0.65 && opts.enable_move4) {
            // Move 4: 2-for-1 Internal Node Replacement
            improved_best = run_move4_2for1(info, T_temp, true, std::min(opts.beam_w, 650), move_dl);
        } else if (r < 0.73 && opts.enable_move5) {
            // Move 5: Heavy Basin Ruin (K = 6..14) + Polish
            improved_best = run_move5_heavy(info, T_temp, std::min(opts.beam_w, 600), move_dl);
        } else if (r < 0.78 && opts.enable_move6) {
            // Move 6: Deterministic Algebraic DAG Polish
            improved_best = run_move6_polish();
        } else if (r < 0.88 && opts.enable_move7 &&
                   (only_move7 || (move7_runs < 10 && iter - last_move7_iter >= 22))) {
            // Move 7: Batch Heavy-Target R2 op R2 +- R2 Ruin & Repair
            last_move7_iter = iter;
            ++move7_runs;
            improved_best = run_move7_batch_r2(info, T_temp, true, std::min(opts.beam_w, 600), move7_dl);
        } else if (opts.enable_move8) {
            // Move 8: Shared-Node Value Perturbation
            improved_best = pick_and_run_move8();
            if (!improved_best && opts.enable_move1) {
                int c = rng.randint(0, NT - 1);
                if (info.excl_cost[c] > 0) {
                    improved_best = run_move1_target(c, info, T_temp, true, opts.beam_w, move_dl);
                }
            }
        } else {
            // Fallback when specific moves are disabled in unit tests
            if (opts.enable_move7) {
                improved_best = run_move7_batch_r2(info, T_temp, true, std::min(opts.beam_w, 600), move7_dl);
            } else if (opts.enable_move8) {
                improved_best = pick_and_run_move8();
            } else if (opts.enable_move1) {
                int c = rng.randint(0, NT - 1);
                improved_best = run_move1_target(c, info, T_temp, true, opts.beam_w, move_dl);
            } else if (opts.enable_move2) {
                std::vector<int> cands;
                for (int u = n_sv; u < info.N; ++u) {
                    if (info.node_aff_count[u] >= 2 && info.node_aff_count[u] <= 14) cands.push_back(u);
                }
                if (!cands.empty()) {
                    int uc = cands[rng.randint(0, static_cast<int>(cands.size()) - 1)];
                    improved_best = run_move2_node(uc, info, T_temp, true, std::min(opts.beam_w, 700), move_dl);
                }
            } else if (opts.enable_move3) {
                improved_best = run_move3_hub(info, T_temp, true, std::min(opts.beam_w, 700), move_dl);
            } else if (opts.enable_move4) {
                improved_best = run_move4_2for1(info, T_temp, true, std::min(opts.beam_w, 650), move_dl);
            } else if (opts.enable_move5) {
                improved_best = run_move5_heavy(info, T_temp, std::min(opts.beam_w, 600), move_dl);
            } else if (opts.enable_move6) {
                improved_best = run_move6_polish();
            }
        }

        if (improved_best) {
            no_improve = 0;
            last_imp_iter = iter;
            last_imp_tp = std::chrono::steady_clock::now();
            if (eff_total_iters < max_bonus_iters) {
                eff_total_iters = std::min(max_bonus_iters, eff_total_iters + 25);
            }
            run_move6_polish();
        } else {
            ++no_improve;
        }

        T_temp = std::max(T_min, T_temp * cool);

        if (no_improve >= reheat_threshold) {
            T_temp = std::min(T_init, std::max(T_temp * 2.6, 0.75));
            no_improve = 0;
            if (cur_compiled_len > best_len + 2) {
                D_work = D_best;
                cur_compiled_len = best_len;
            }
        }
    }

    // Final deterministic Batch Leaf-R2 Sweep + Move 6 polish on D_best if time remains
    if (std::chrono::steady_clock::now() < hard_deadline && best_len > 1) {
        D_work = D_best;
        cur_compiled_len = best_len;
        if (opts.enable_batch_r2) {
            auto fin_dl = std::min(hard_deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(600));
            run_batch_leaf_r2_sweep(5, 14, 0.0, false, false, fin_dl);
        }
        run_move6_polish();
    }

    if (opts.debug_stats) {
        std::cerr << "[vdag_sa_v4] " << p.id << ": " << input_prog.size() << " -> " << P_best.size()
                  << " | ws_base hits=" << ws_base.cache_hits << "/" << (ws_base.cache_hits + ws_base.cache_builds)
                  << " | vmod=" << ws_base.vmod.build_count
                  << " | r2 builds=" << r2_ws.build_count << " hits=" << r2_ws.cache_hits
                  << " | m7=" << move7_runs << "\n";
    }

    if (!verify_program_exact(p, P_best) || P_best.size() > input_prog.size()) {
        return input_prog;
    }
    return P_best;
}

// ============================================================================
// 9. Strict JSONL Parser & Serializer (+ --test-roundtrip Scheduler Gating Mode)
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

    SaV4Opts opts;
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
        } else if (arg == "--r2-cap" && i + 1 < argc) {
            opts.r2_cap = std::max(1024, std::atoi(argv[++i]));
        } else if (arg == "--seed" && i + 1 < argc) {
            opts.seed = static_cast<u64>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--test-roundtrip") {
            opts.test_roundtrip = true;
        } else if (arg == "--force-stage25-only") {
            opts.force_stage25_only = true;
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
        } else if (arg == "--no-move6") {
            opts.enable_move6 = false;
        } else if (arg == "--no-move7") {
            opts.enable_move7 = false;
        } else if (arg == "--no-move8") {
            opts.enable_move8 = false;
        } else if (arg == "--no-batch-r2") {
            opts.enable_batch_r2 = false;
        } else if (arg == "--no-phase0c") {
            opts.enable_phase0c = false;
        } else if (arg == "--no-cong-v") {
            opts.enable_cong_v = false;
        } else if (arg == "--no-cong-r1") {
            opts.enable_cong_r1 = false;
        } else if (arg == "--no-shift-factor") {
            opts.enable_shift_factor = false;
        } else if (arg == "--no-r1-mitm") {
            opts.enable_r1_mitm = false;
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
            auto sr = schedule_dag_to_48(puzzles[idx], dag, splitmix64(opts.seed ^ idx),
                                         true, true, opts.force_stage25_only);
            std::string out = "{\"id\":\"" + escape_json_str(puzzles[idx].id) +
                              "\",\"valid\":" + (sr.valid ? "true" : "false") +
                              ",\"dag_nodes\":" + std::to_string(dag.size()) +
                              ",\"pre_squeeze_peak\":" + std::to_string(sr.pre_squeeze_peak) +
                              ",\"peak_live\":" + std::to_string(sr.peak_live) +
                              ",\"used_fast_path\":" + (sr.used_fast_path ? "true" : "false") +
                              ",\"used_squeeze\":" + (sr.used_squeeze ? "true" : "false") +
                              ",\"used_spill\":" + (sr.used_spill ? "true" : "false") +
                              ",\"program\":" + serialize_program_json(sr.program) + "}\n";
            std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
        }
        std::cout.flush();
        return 0;
    }

    std::vector<std::vector<Instr>> results(N);

    // RAM-safe OpenMP thread cap: min(omp_get_max_threads(), 8), scaled further if r2_cap > 1M
    int max_threads = 1;
#ifdef _OPENMP
    max_threads = std::min(omp_get_max_threads(), 8);
    if (opts.r2_cap > 1000000) {
        double est_mb_per_t = 20.0 + 40.0 * (static_cast<double>(opts.r2_cap) / 1000000.0);
        int ram_cap_t = std::max(1, static_cast<int>(540.0 / est_mb_per_t));
        max_threads = std::min(max_threads, ram_cap_t);
    }
    max_threads = std::min<int>(max_threads, static_cast<int>(std::max<size_t>(1, N)));
#endif

#ifdef _OPENMP
#pragma omp parallel num_threads(max_threads)
    {
        ThreadContext ctx;
#pragma omp for schedule(dynamic, 1)
        for (int64_t idx = 0; idx < static_cast<int64_t>(N); ++idx) {
            results[static_cast<size_t>(idx)] =
                optimize_vdag_sa_v4(puzzles[static_cast<size_t>(idx)],
                                    input_progs[static_cast<size_t>(idx)], opts, ctx);
        }
    }
#else
    {
        ThreadContext ctx;
        for (size_t idx = 0; idx < N; ++idx) {
            results[idx] = optimize_vdag_sa_v4(puzzles[idx], input_progs[idx], opts, ctx);
        }
    }
#endif

    for (size_t idx = 0; idx < N; ++idx) {
        std::string out = "{\"id\":\"" + escape_json_str(puzzles[idx].id) +
                          "\",\"program\":" + serialize_program_json(results[idx]) + "}\n";
        std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
    }
    std::cout.flush();
    return 0;
}
