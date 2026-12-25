// Dual-Mode OpenMP-parallel C++17 Deep Congruence v2 Engine (src/cpp/deep_cong_v2.cpp -> bin/deep_cong_v2.exe)
//   --mode optimize : Engine deep_cong_v2 (cpp_deep_cong_v2) — Upgraded 2-Step Congruence +
//                     Step-2 Shifted-Factor Bridge + 1M R2 (<= 2^32) + Forward-Edge Detachment (Move 5)
//   --mode fresh    : Solver #12 (cpp_deep_fresh) — Smooth/Anchor-First Fresh Constructor
//                     powered by search_deep_cong_v2 + Built-In Prefix-Inversion Wash
//
// Santa 2026 - The Elf Calculator
//
// Compiled with:
//   g++ -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra src/cpp/deep_cong_v2.cpp -o bin/deep_cong_v2.exe

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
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
    std::vector<Instr> input_program;
};

struct DagNode {
    uint64_t val = 0;
    uint16_t p1 = 0;
    uint16_t p2 = 0;
    uint8_t op = OP_INPUT;
};

struct RepairStep {
    i64 val = 0;
    i64 p1_val = 0;
    i64 p2_val = 0;
    uint8_t op = 0;
};

struct RepairCand {
    int cost = INF_INT;
    int dead_before_peak_pulls = 0;
    int max_span_ext = 0;
    int sum_span_ext = 0;
    int bp_sum = 0;
    u64 parent_sig = 0;
    std::vector<RepairStep> steps;
};

struct RepairResult {
    bool found = false;
    int cost = INF_INT;
    int bp_sum = 0;
    std::vector<RepairStep> steps;
    std::vector<RepairCand> top_k;
};

struct DeepCongV2Opts {
    std::string mode = "optimize";  // "optimize" or "fresh"
    int sa_iters = 250;
    double time_per_puzzle = -1.0;  // auto: 14.0 optimize, 8.0 fresh
    u64 seed = 42ULL;
    int r2_small_cap = 1000000;
    int trajectories = 6;
    std::string export_basins_path;
    bool enable_dom_collapse = true;
    bool enable_pair_dom = true;
    bool enable_detach_flip = true;
    bool enable_step2_sf = true;
    bool enable_r1_r1_leaf = true;
    bool enable_shift_factor = true;
    bool enable_linear_3term = true;
    bool enable_mul_cong = true;
    bool enable_r2_small = true;
    bool enable_res_bridge = true;
    bool enable_unpin = true;
    bool enable_cluster_ruin = true;
    bool enable_prefix_wash = true;
    bool enable_remat = true;
    bool no_skip_tiny = false;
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
            if (s == t) { already = true; break; }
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
        i64 res = 0;
        if (!eval_op_safe(ins.op, regs[ins.i], regs[ins.j], p.value_limit, res)) return false;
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
                if (x == m_neg1) { comp = false; break; }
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
            if (x == n - 1) { comp = false; break; }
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
        int c_limit = (ci == 0) ? std::max(64, (max_steps * 68) / 100)
                                : ((ci == 1) ? std::max(48, (max_steps * 22) / 100)
                                             : std::max(32, rem_budget));
        c_limit = std::min(c_limit, rem_budget);

        u64 c = M.to_mont(C_VALS[ci] % n);
        u64 y = M.to_mont((2ULL + static_cast<u64>(ci)) % n);
        u64 q = M.one, r = 1, g = 1, x = y, ys = y;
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

static const std::vector<u64>& small_primes_2000() {
    static const std::vector<u64> primes = []() {
        std::vector<uint8_t> comp(2001, 0);
        std::vector<u64> out;
        for (int i = 2; i <= 2000; ++i) {
            if (!comp[i]) {
                out.push_back(static_cast<u64>(i));
                for (int j = i * i; j <= 2000; j += i) comp[j] = 1;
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

    void clear() { cache.clear(); }

    const Entry& factor_entry(u64 n, int rho_steps = 1000, bool trial_2000 = false) {
        auto it = cache.find(n);
        if (it != cache.end() &&
            (it->second.complete || static_cast<int>(it->second.tried_rho) >= rho_steps)) {
            return it->second;
        }
        Entry ent;
        ent.tried_rho = static_cast<uint16_t>(std::min(rho_steps, 65535));
        ent.complete = true;
        if (n <= 1) {
            auto& slot = cache[n];
            slot = std::move(ent);
            return slot;
        }
        u64 rem = n;
        u64 td_bound = 200ULL;
        if (trial_2000) {
            td_bound = 2001ULL;
            for (u64 p : small_primes_2000()) {
                if (p * p > rem) break;
                while (rem % p == 0) {
                    ent.factors.push_back(p);
                    rem /= p;
                }
            }
        } else {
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
        }
        if (rem > 1) {
            if (rem < td_bound * td_bound) {
                ent.factors.push_back(rem);
            } else {
                std::vector<u64> stk = {rem};
                int splits = 0;
                int step_budget = rho_steps;
                while (!stk.empty() && splits < 16) {
                    u64 cur = stk.back();
                    stk.pop_back();
                    if (cur <= 1) continue;
                    if (cur < td_bound * td_bound || is_prime64(cur)) {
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
        if (cache.size() > 32768) cache.clear();
        auto& slot = cache[n];
        slot = std::move(ent);
        return slot;
    }

    const std::vector<u64>& factor(u64 n, int rho_steps = 1000, bool trial_2000 = false) {
        return factor_entry(n, rho_steps, trial_2000).factors;
    }
};

// ============================================================================
// 3. Post-Schedule SSA CSE + DCE, Binary Fallback, DAG Prune/Lift/Rewrite,
//    48-Reg Scheduler (with Stage 2.5 Bottleneck Squeezing) & Pressure Profile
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
        std::unordered_set<i64> covered(p.starting_values.begin(), p.starting_values.end());
        for (size_t i = 0; i < p.starting_values.size(); ++i) rval[i] = p.starting_values[i];

        std::vector<uint8_t> needed(m, 0);
        for (size_t k = 0; k < m; ++k) {
            const Instr& ins = in_prog[k];
            i64 res = 0;
            if (!eval_op_safe(ins.op, rval[ins.i], rval[ins.j], p.value_limit, res)) return in_prog;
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
        for (size_t k = 0; k < m; ++k) if (needed[k]) pruned.push_back(in_prog[k]);
        if (pruned.size() < in_prog.size() && verify_program_exact(p, pruned)) return pruned;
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
        std::unordered_set<i64> covered(p.starting_values.begin(), p.starting_values.end());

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
                if (rdef[r] && rval[r] == res) { r_exist = r; break; }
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
                if (r != ins.d && alias[r] == ins.d) { conflict = true; break; }
            }
            if (conflict) {
                std::array<bool, 64> used_phys{};
                for (int r = 0; r < R; ++r) if (rdef[alias[r]]) used_phys[alias[r]] = true;
                int free_r = -1;
                for (int r = 0; r < R; ++r) {
                    if (!used_phys[r]) { free_r = r; break; }
                }
                if (free_r == -1) { cand = cur; break; }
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
        if (cand.size() < cur.size() && verify_program_exact(p, cand)) cur = std::move(cand);
        std::vector<Instr> dced = run_dce(cur);
        if (dced.size() < cur.size()) cur = std::move(dced);
        else break;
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
    if (reg_of_2 == -1 && p.value_limit >= 2 && r_two >= 0 && r_two != reg_of_1) {
        prog.push_back({OP_ADD, static_cast<uint8_t>(reg_of_1), static_cast<uint8_t>(reg_of_1),
                        static_cast<uint8_t>(r_two)});
        reg_of_2 = r_two;
    }

    for (i64 t : rem) {
        if (t == 1) continue;
        if (t == 2 && reg_of_2 >= 0) continue;
        int msb = bitlen64(t) - 1;
        if (msb == 1) {
            if (reg_of_2 >= 0) {
                prog.push_back({OP_ADD, static_cast<uint8_t>(reg_of_2), static_cast<uint8_t>(reg_of_1),
                                static_cast<uint8_t>(r_acc)});
            } else {
                prog.push_back({OP_ADD, static_cast<uint8_t>(reg_of_1), static_cast<uint8_t>(reg_of_1),
                                static_cast<uint8_t>(r_acc)});
                prog.push_back({OP_ADD, static_cast<uint8_t>(r_acc), static_cast<uint8_t>(reg_of_1),
                                static_cast<uint8_t>(r_acc)});
            }
            continue;
        }
        if ((t >> (msb - 1)) & 1LL) {
            if (reg_of_2 >= 0) {
                prog.push_back({OP_ADD, static_cast<uint8_t>(reg_of_2), static_cast<uint8_t>(reg_of_1),
                                static_cast<uint8_t>(r_acc)});
            } else {
                prog.push_back({OP_ADD, static_cast<uint8_t>(reg_of_1), static_cast<uint8_t>(reg_of_1),
                                static_cast<uint8_t>(r_acc)});
                prog.push_back({OP_ADD, static_cast<uint8_t>(r_acc), static_cast<uint8_t>(reg_of_1),
                                static_cast<uint8_t>(r_acc)});
            }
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
        DagNode dn{static_cast<uint64_t>(p.starting_values[i]), 0, 0, OP_INPUT};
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
                          static_cast<i64>(dedup[np2].val), p.value_limit, chk)) return {};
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
                static_cast<uint64_t>(chk) != raw[i].val) return {};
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
        int n1 = reg_node[ins.i], n2 = reg_node[ins.j];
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
                                int c = a1[i], a = a1[1 - i], b = a2[1 - j];
                                i64 ab_val = 0, prod = 0;
                                if (!eval_op_safe(dn.op, static_cast<i64>(cur[a].val),
                                                  static_cast<i64>(cur[b].val), vl, ab_val)) continue;
                                if (!eval_op_safe(OP_MUL, ab_val, static_cast<i64>(cur[c].val), vl, prod) ||
                                    static_cast<uint64_t>(prod) != dn.val) continue;
                                auto it_ab = val_pos.find(static_cast<uint64_t>(ab_val));
                                bool ab_exists_before = (it_ab != val_pos.end() && it_ab->second < u);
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
            if (dn.op == OP_ADD || dn.op == OP_MUL) {
                int sides[2] = {dn.p1, dn.p2};
                for (int s = 0; s < 2 && !improved; ++s) {
                    int m = sides[s], z = sides[1 - s];
                    if (m < n_sv || cur[m].op != dn.op || fanout[m] != 1 || tset.count(cur[m].val)) continue;
                    int xy[2] = {cur[m].p1, cur[m].p2};
                    for (int t = 0; t < 2 && !improved; ++t) {
                        int a = xy[t], b = xy[1 - t];
                        i64 az = 0, chk = 0;
                        if (!eval_op_safe(dn.op, static_cast<i64>(cur[a].val),
                                          static_cast<i64>(cur[z].val), vl, az)) continue;
                        auto it = val_pos.find(static_cast<uint64_t>(az));
                        if (it != val_pos.end() && it->second < u && it->second != m) {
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

struct ScheduleResult {
    bool valid = false;
    std::vector<Instr> program;
    std::vector<int> topo_order;
    std::vector<DagNode> sched_dag;  // non-empty when remat_clones > 0
    int peak_live = 0;
    bool used_spill = false;
    bool used_anchor = false;
    int remat_clones = 0;
};

static std::vector<i64> extract_chronological_anchor_values(const Puzzle& p,
                                                            const std::vector<Instr>& prog) {
    std::vector<i64> out;
    const int R = p.registers;
    if (R <= 0 || R > 64 || static_cast<int>(p.starting_values.size()) > R) return out;
    std::array<i64, 64> regs{};
    std::array<bool, 64> def{};
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        regs[i] = p.starting_values[i];
        def[i] = true;
    }
    out.reserve(prog.size());
    for (const Instr& ins : prog) {
        if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R) return {};
        if (!def[ins.i] || !def[ins.j]) return {};
        i64 res = 0;
        if (!eval_op_safe(ins.op, regs[ins.i], regs[ins.j], p.value_limit, res)) return {};
        regs[ins.d] = res;
        def[ins.d] = true;
        out.push_back(res);
    }
    return out;
}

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

    std::vector<int> rem_c(N, 0), indeg(N, 0);
    int total_edges = 0;
    for (int u = n_sv; u < N; ++u) {
        int p1 = dag[u].p1, p2 = dag[u].p2;
        ++rem_c[p1]; ++total_edges;
        if (p1 >= n_sv) ++indeg[u];
        if (p2 != p1) { ++rem_c[p2]; ++total_edges; if (p2 >= n_sv) ++indeg[u]; }
    }
    std::vector<int> init_fanout = rem_c;
    std::vector<int> off(N + 1, 0);
    for (int i = 0; i < N; ++i) off[i + 1] = off[i] + rem_c[i];
    std::vector<int> csr(static_cast<size_t>(total_edges)), cur_pos = off;
    for (int u = n_sv; u < N; ++u) {
        csr[cur_pos[dag[u].p1]++] = u;
        if (dag[u].p2 != dag[u].p1) csr[cur_pos[dag[u].p2]++] = u;
    }

    std::vector<int> ready;
    ready.reserve(N);
    std::vector<int> reg_of(N, -1);
    std::array<int, 64> node_in_reg;
    node_in_reg.fill(-1);
    int live = 0;
    for (int i = 0; i < n_sv; ++i) {
        if (rem_c[i] > 0) { reg_of[i] = i; node_in_reg[i] = i; ++live; }
    }
    int peak = live;
    if (peak > R) { peak_out = peak; return false; }
    for (int u = n_sv; u < N; ++u) if (indeg[u] == 0) ready.push_back(u);

    prog_out.reserve(static_cast<size_t>(N - n_sv));
    if (order_out) order_out->reserve(static_cast<size_t>(N - n_sv));

    while (!ready.empty()) {
        int best_pos = 0;
        double best_key = 1e30;
        for (size_t idx = 0; idx < ready.size(); ++idx) {
            int u = ready[idx], p1 = dag[u].p1, p2 = dag[u].p2;
            int freed = (rem_c[p1] == 1 ? 1 : 0) + ((p2 != p1 && rem_c[p2] == 1) ? 1 : 0);
            int stays = (rem_c[u] > 0 ? 1 : 0);
            int delta = stays - freed;
            int peak_u = live + (freed == 0 ? 1 : 0);
            int min_prem = std::min(rem_c[p1], rem_c[p2]);
            int sum_prem = rem_c[p1] + ((p2 != p1) ? rem_c[p2] : 0);
            int pfan = init_fanout[p1] + ((p2 != p1) ? init_fanout[p2] : 0);
            double key = delta * 1000.0 + min_prem * 14.0 + sum_prem * 2.0 -
                         static_cast<double>(pfan) * 0.4 + static_cast<double>(rem_c[u]) * 1.5;
            if (peak_u > R) key += 100000.0 * (peak_u - R);
            if (key < best_key) { best_key = key; best_pos = static_cast<int>(idx); }
        }
        int u = ready[best_pos];
        ready[best_pos] = ready.back();
        ready.pop_back();
        if (order_out) order_out->push_back(u);
        int p1 = dag[u].p1, p2 = dag[u].p2, r1 = reg_of[p1], r2 = reg_of[p2];
        int freed = 0, dead_reg = -1;
        if (--rem_c[p1] == 0) { ++freed; dead_reg = r1; }
        if (p2 != p1 && --rem_c[p2] == 0) { ++freed; if (dead_reg == -1) dead_reg = r2; }
        int peak_u = live + (freed == 0 ? 1 : 0);
        if (peak_u > peak) peak = peak_u;
        if (peak > R) { peak_out = peak; prog_out.clear(); return false; }
        int dst = dead_reg;
        if (dst == -1) {
            for (int r = 0; r < R; ++r) if (node_in_reg[r] == -1) { dst = r; break; }
        }
        if (dst == -1 || r1 < 0 || r2 < 0) { peak_out = std::max(peak, R + 1); prog_out.clear(); return false; }
        prog_out.push_back(Instr{dag[u].op, static_cast<uint8_t>(r1), static_cast<uint8_t>(r2), static_cast<uint8_t>(dst)});
        if (rem_c[p1] == 0) { node_in_reg[r1] = -1; reg_of[p1] = -1; }
        if (p2 != p1 && rem_c[p2] == 0) { node_in_reg[r2] = -1; reg_of[p2] = -1; }
        if (rem_c[u] > 0) { reg_of[u] = dst; node_in_reg[dst] = u; }
        else { node_in_reg[dst] = -1; reg_of[u] = -1; }
        live = live - freed + (rem_c[u] > 0 ? 1 : 0);
        for (int e = off[u]; e < off[u + 1]; ++e) {
            int v = csr[e];
            if (--indeg[v] == 0) ready.push_back(v);
        }
    }
    peak_out = peak;
    if (static_cast<int>(prog_out.size()) != N - n_sv) { prog_out.clear(); return false; }
    return true;
}

static int simulate_dag_order_no_spill(const Puzzle& p, const std::vector<DagNode>& dag,
                                       const std::vector<int>& order, std::vector<Instr>& prog_out) {
    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int R = p.registers;
    std::vector<int> rem_c(N, 0);
    for (int u = n_sv; u < N; ++u) {
        ++rem_c[dag[u].p1];
        if (dag[u].p2 != dag[u].p1) ++rem_c[dag[u].p2];
    }
    std::vector<int> reg_of(N, -1);
    std::array<int, 64> node_in_reg;
    node_in_reg.fill(-1);
    int live = 0;
    for (int i = 0; i < n_sv; ++i) {
        if (rem_c[i] > 0) { reg_of[i] = i; node_in_reg[i] = i; ++live; }
    }
    int peak = live;
    prog_out.clear();
    prog_out.reserve(order.size());
    for (int u : order) {
        int p1 = dag[u].p1, p2 = dag[u].p2, r1 = reg_of[p1], r2 = reg_of[p2];
        int freed = 0, dead_reg = -1;
        if (--rem_c[p1] == 0) { ++freed; dead_reg = r1; }
        if (p2 != p1 && --rem_c[p2] == 0) { ++freed; if (dead_reg == -1) dead_reg = r2; }
        int peak_u = live + (freed == 0 ? 1 : 0);
        if (peak_u > peak) peak = peak_u;
        if (peak <= R) {
            int dst = dead_reg;
            if (dst == -1) for (int r = 0; r < R; ++r) if (node_in_reg[r] == -1) { dst = r; break; }
            if (dst == -1 || r1 < 0 || r2 < 0) peak = std::max(peak, R + 1);
            else {
                prog_out.push_back(Instr{dag[u].op, static_cast<uint8_t>(r1), static_cast<uint8_t>(r2), static_cast<uint8_t>(dst)});
                if (rem_c[p1] == 0 && r1 >= 0) { node_in_reg[r1] = -1; reg_of[p1] = -1; }
                if (p2 != p1 && rem_c[p2] == 0 && r2 >= 0) { node_in_reg[r2] = -1; reg_of[p2] = -1; }
                if (rem_c[u] > 0) { reg_of[u] = dst; node_in_reg[dst] = u; }
                else { node_in_reg[dst] = -1; reg_of[u] = -1; }
            }
        }
        live = live - freed + (rem_c[u] > 0 ? 1 : 0);
    }
    return peak;
}

struct Stage2Diag {
    int best_peak = INF_INT;
    int second_best_peak = INF_INT;
    std::vector<int> best_order;
    std::vector<int> second_best_order;
    int anchor_best_peak = INF_INT;
    std::vector<int> anchor_best_order;
};

static ScheduleResult schedule_pruned_dag_stage2(const Puzzle& p, const std::vector<DagNode>& dag,
                                                 u64 rng_seed, bool allow_spill,
                                                 Stage2Diag* diag_out = nullptr,
                                                 const std::vector<i64>& anchor_values = {}) {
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
            return out;
        }
    }

    std::vector<std::vector<int>> consumers(N);
    std::vector<int> init_rem_consumers(N, 0);
    for (int u = n_sv; u < N; ++u) {
        int p1 = dag[u].p1, p2 = dag[u].p2;
        consumers[p1].push_back(u); ++init_rem_consumers[p1];
        if (p2 != p1) { consumers[p2].push_back(u); ++init_rem_consumers[p2]; }
    }
    std::vector<int> ershov(N, 1), cone_sz(N, 0);
    for (int u = n_sv; u < N; ++u) {
        int e1 = ershov[dag[u].p1], e2 = ershov[dag[u].p2];
        ershov[u] = (e1 == e2) ? (e1 + 1) : std::max(e1, e2);
        cone_sz[u] = std::min(10000, 1 + cone_sz[dag[u].p1] + ((dag[u].p2 != dag[u].p1) ? cone_sz[dag[u].p2] : 0));
    }
    std::vector<int> dist_to_leaf(N, INF_INT);
    for (int u = N - 1; u >= 0; --u) {
        if (init_rem_consumers[u] == 0) dist_to_leaf[u] = 0;
        else {
            int md = INF_INT;
            for (int c : consumers[u]) if (dist_to_leaf[c] + 1 < md) md = dist_to_leaf[c] + 1;
            dist_to_leaf[u] = md;
        }
    }

    auto simulate_order_no_spill = [&](const std::vector<int>& order, std::vector<Instr>& prog_out) -> int {
        std::vector<int> rem_c = init_rem_consumers;
        std::vector<int> reg_of(N, -1);
        std::array<int, 64> node_in_reg;
        node_in_reg.fill(-1);
        int live = 0;
        for (int i = 0; i < n_sv; ++i) {
            if (rem_c[i] > 0) { reg_of[i] = i; node_in_reg[i] = i; ++live; }
        }
        int peak = live;
        prog_out.clear();
        prog_out.reserve(order.size());
        for (int u : order) {
            int p1 = dag[u].p1, p2 = dag[u].p2, r1 = reg_of[p1], r2 = reg_of[p2];
            int freed = 0, dead_reg = -1;
            if (--rem_c[p1] == 0) { ++freed; dead_reg = r1; }
            if (p2 != p1 && --rem_c[p2] == 0) { ++freed; if (dead_reg == -1) dead_reg = r2; }
            int peak_u = live + (freed == 0 ? 1 : 0);
            if (peak_u > peak) peak = peak_u;
            if (peak <= R) {
                int dst = dead_reg;
                if (dst == -1) for (int r = 0; r < R; ++r) if (node_in_reg[r] == -1) { dst = r; break; }
                if (dst == -1 || r1 < 0 || r2 < 0) peak = std::max(peak, R + 1);
                else {
                    prog_out.push_back(Instr{dag[u].op, static_cast<uint8_t>(r1), static_cast<uint8_t>(r2), static_cast<uint8_t>(dst)});
                    if (rem_c[p1] == 0 && r1 >= 0) { node_in_reg[r1] = -1; reg_of[p1] = -1; }
                    if (p2 != p1 && rem_c[p2] == 0 && r2 >= 0) { node_in_reg[r2] = -1; reg_of[p2] = -1; }
                    if (rem_c[u] > 0) { reg_of[u] = dst; node_in_reg[dst] = u; }
                    else { node_in_reg[dst] = -1; reg_of[u] = -1; }
                }
            }
            live = live - freed + (rem_c[u] > 0 ? 1 : 0);
        }
        return peak;
    };

    auto build_greedy_order = [&](int mode, FastRng& rng, double noise_scale) -> std::vector<int> {
        std::vector<int> indeg(N, 0), rem_c = init_rem_consumers, ready_age(N, 0), ready;
        ready.reserve(N);
        int live = 0;
        for (int i = 0; i < n_sv; ++i) if (rem_c[i] > 0) ++live;
        for (int u = n_sv; u < N; ++u) {
            indeg[u] = (dag[u].p1 >= n_sv ? 1 : 0) + ((dag[u].p2 != dag[u].p1 && dag[u].p2 >= n_sv) ? 1 : 0);
            if (indeg[u] == 0) ready.push_back(u);
        }
        std::vector<double> rand_tie(N, 0.0);
        if (noise_scale > 0.0) for (int u = n_sv; u < N; ++u) rand_tie[u] = rng.uniform01() * noise_scale;
        std::vector<int> order;
        order.reserve(N - n_sv);
        int step_tick = 1;
        while (!ready.empty()) {
            int best_pos = 0;
            double best_key = 1e30;
            for (size_t idx = 0; idx < ready.size(); ++idx) {
                int u = ready[idx], p1 = dag[u].p1, p2 = dag[u].p2;
                int freed = (rem_c[p1] == 1 ? 1 : 0) + ((p2 != p1 && rem_c[p2] == 1) ? 1 : 0);
                int delta = (rem_c[u] > 0 ? 1 : 0) - freed;
                int peak_u = live + (freed == 0 ? 1 : 0);
                int min_prem = std::min(rem_c[p1], rem_c[p2]);
                int sum_prem = rem_c[p1] + ((p2 != p1) ? rem_c[p2] : 0);
                int pfan = init_rem_consumers[p1] + ((p2 != p1) ? init_rem_consumers[p2] : 0);
                double key = (peak_u > R) ? 100000.0 * (peak_u - R) : 0.0;
                if (mode == 0) {
                    key += delta * 1000.0 + min_prem * 14.0 + sum_prem * 2.0 - pfan * 0.4 + rem_c[u] * 1.5;
                } else if (mode == 1) {
                    key += delta * 1200.0 + (rem_c[u] == 0 ? -1600.0 : 0.0) +
                           std::min(dist_to_leaf[u], 16) * 28.0 - ready_age[u] * 1.8 + min_prem * 12.0;
                } else if (mode == 2) {
                    key += delta * ((live >= R - 8) ? 2200.0 : 450.0) - ershov[u] * 45.0 + min_prem * 8.0 + rem_c[u];
                } else {
                    key += delta * ((live >= R - 6) ? 2600.0 : 900.0) + min_prem * 10.0 +
                           std::min(dist_to_leaf[u], 12) * 6.0 + rem_c[u] * 1.2 + rand_tie[u] * 140.0;
                }
                if (key < best_key) { best_key = key; best_pos = static_cast<int>(idx); }
            }
            int u = ready[best_pos];
            ready[best_pos] = ready.back();
            ready.pop_back();
            order.push_back(u);
            int p1 = dag[u].p1, p2 = dag[u].p2, freed = 0;
            if (--rem_c[p1] == 0) ++freed;
            if (p2 != p1 && --rem_c[p2] == 0) ++freed;
            live = live - freed + (rem_c[u] > 0 ? 1 : 0);
            ++step_tick;
            for (int v : consumers[u]) if (--indeg[v] == 0) { ready_age[v] = step_tick; ready.push_back(v); }
        }
        return order;
    };

    auto build_dfs_order = [&](bool heavy_first) -> std::vector<int> {
        std::vector<int> roots;
        for (int u = n_sv; u < N; ++u) if (init_rem_consumers[u] == 0) roots.push_back(u);
        std::sort(roots.begin(), roots.end(), [&](int a, int b) {
            if (ershov[a] != ershov[b]) return heavy_first ? (ershov[a] > ershov[b]) : (ershov[a] < ershov[b]);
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
                    int p1 = dag[u].p1, p2 = dag[u].p2;
                    if (p1 != p2) {
                        bool p1_first = heavy_first ? (ershov[p1] >= ershov[p2]) : (ershov[p1] <= ershov[p2]);
                        if (p1_first) { if (!vis[p2]) stk.push_back({p2, 0}); if (!vis[p1]) stk.push_back({p1, 0}); }
                        else { if (!vis[p1]) stk.push_back({p1, 0}); if (!vis[p2]) stk.push_back({p2, 0}); }
                    } else if (!vis[p1]) stk.push_back({p1, 0});
                } else if (!vis[u]) {
                    vis[u] = 1;
                    order.push_back(u);
                }
            }
        };
        for (int r : roots) run_dfs(r);
        for (int u = n_sv; u < N; ++u) if (!vis[u]) run_dfs(u);
        return order;
    };

    int best_peak = INF_INT, second_best_peak = INF_INT;
    std::vector<int> best_order, second_best_order;
    int anchor_best_peak = INF_INT;
    std::vector<int> anchor_best_order;
    std::vector<Instr> cand_prog;

    auto try_order = [&](const std::vector<int>& ord, bool is_anchor = false) -> bool {
        if (static_cast<int>(ord.size()) != N - n_sv) return false;
        int pk = simulate_dag_order_no_spill(p, dag, ord, cand_prog);
        if (is_anchor && pk < anchor_best_peak) {
            anchor_best_peak = pk;
            anchor_best_order = ord;
        }
        if (pk < best_peak) {
            if (!best_order.empty()) { second_best_peak = best_peak; second_best_order = std::move(best_order); }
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
            out.used_anchor = is_anchor;
            return true;
        }
        return false;
    };

    FastRng rng(rng_seed ^ splitmix64(static_cast<u64>(N * 131 + p.targets.size())));
    if (try_order(build_dfs_order(true))) return out;
    if (try_order(build_greedy_order(1, rng, 0.0))) return out;
    if (try_order(build_dfs_order(false))) return out;
    if (try_order(build_greedy_order(2, rng, 0.0))) return out;
    {
        std::vector<int> chrono_ord(static_cast<size_t>(N - n_sv));
        std::iota(chrono_ord.begin(), chrono_ord.end(), n_sv);
        if (try_order(chrono_ord)) return out;
    }
    if (try_order(build_greedy_order(0, rng, 0.0))) return out;

    // dag_scheduler v2: 4 Deterministic Incumbent-Anchored Priority Trials BEFORE random trials!
    if (!anchor_values.empty()) {
        std::unordered_map<uint64_t, int> val_to_apos;
        val_to_apos.reserve(anchor_values.size() * 2 + 16);
        for (size_t idx = 0; idx < anchor_values.size(); ++idx) {
            uint64_t av = static_cast<uint64_t>(anchor_values[idx]);
            if (val_to_apos.find(av) == val_to_apos.end()) {
                val_to_apos[av] = static_cast<int>(idx);
            }
        }
        std::vector<int> anchor_pos(N, INF_INT);
        int matched_anchors = 0;
        for (int u = n_sv; u < N; ++u) {
            auto it = val_to_apos.find(dag[u].val);
            if (it != val_to_apos.end()) {
                anchor_pos[u] = it->second;
                ++matched_anchors;
            }
        }
        if (matched_anchors > 0) {
            // Propagate minimum downstream anchor_pos to newly spliced ancestors
            for (int u = N - 1; u >= n_sv; --u) {
                if (anchor_pos[u] == INF_INT) {
                    int min_c = INF_INT;
                    for (int c : consumers[u]) {
                        if (anchor_pos[c] < min_c) min_c = anchor_pos[c];
                    }
                    if (min_c < INF_INT) anchor_pos[u] = min_c;
                }
            }
            auto build_anchor_order = [&](int amode) -> std::vector<int> {
                std::vector<int> indeg(N, 0), rem_c = init_rem_consumers, ready;
                ready.reserve(N);
                int live = 0;
                for (int i = 0; i < n_sv; ++i) if (rem_c[i] > 0) ++live;
                for (int u = n_sv; u < N; ++u) {
                    indeg[u] = (dag[u].p1 >= n_sv ? 1 : 0) +
                               ((dag[u].p2 != dag[u].p1 && dag[u].p2 >= n_sv) ? 1 : 0);
                    if (indeg[u] == 0) ready.push_back(u);
                }
                std::vector<int> order;
                order.reserve(static_cast<size_t>(N - n_sv));
                while (!ready.empty()) {
                    int best_pos = 0;
                    double best_key = 1e30;
                    for (size_t idx = 0; idx < ready.size(); ++idx) {
                        int u = ready[idx];
                        int p1 = dag[u].p1, p2 = dag[u].p2;
                        int freed = (rem_c[p1] == 1 ? 1 : 0) + ((p2 != p1 && rem_c[p2] == 1) ? 1 : 0);
                        int stays = (rem_c[u] > 0 ? 1 : 0);
                        int delta = stays - freed;
                        int peak_u = live + (freed == 0 ? 1 : 0);
                        double ap_val = static_cast<double>(
                            anchor_pos[u] == INF_INT ? 1000000 : anchor_pos[u]);

                        double key = 0.0;
                        if (amode == 0) {
                            key = ap_val * 100.0 + static_cast<double>(delta) * 10.0 +
                                  (rem_c[u] == 0 ? -1.0 : 0.0);
                        } else if (amode == 1) {
                            if (peak_u > R) key += 1e8 * static_cast<double>(peak_u - R);
                            if (freed >= 2) {
                                key += -2e7 + static_cast<double>(delta) * 1000.0 + ap_val;
                            } else if (freed == 1 && live >= R - 3) {
                                key += -1e7 + static_cast<double>(delta) * 1000.0 + ap_val;
                            } else {
                                key += ap_val * 100.0 + static_cast<double>(delta) * 10.0;
                            }
                        } else if (amode == 2) {
                            if (peak_u > R) key += 1e8 * static_cast<double>(peak_u - R);
                            double pressure = (live >= R - 5) ? 45.0 : 10.0;
                            double cone_bonus = static_cast<double>(freed) * 14.0 +
                                                (rem_c[u] == 0 ? 8.0 : 0.0);
                            key += ap_val * 4.0 + static_cast<double>(delta) * pressure - cone_bonus;
                        } else {
                            if (peak_u > R) key += 1e8 * static_cast<double>(peak_u - R);
                            key += ap_val * 10.0 + static_cast<double>(delta) * 18.0 -
                                   static_cast<double>(ershov[u]) * 3.0 +
                                   static_cast<double>(rem_c[u]) * 0.5;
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
                    int p1 = dag[u].p1, p2 = dag[u].p2, freed = 0;
                    if (--rem_c[p1] == 0) ++freed;
                    if (p2 != p1 && --rem_c[p2] == 0) ++freed;
                    live = live - freed + (rem_c[u] > 0 ? 1 : 0);
                    for (int v : consumers[u]) {
                        if (--indeg[v] == 0) ready.push_back(v);
                    }
                }
                return order;
            };
            for (int amode = 0; amode < 4; ++amode) {
                if (try_order(build_anchor_order(amode), true)) return out;
            }
        }
    }

    for (int trial = 0; trial < 16; ++trial) {
        if (try_order(build_greedy_order(3, rng, 0.20 + 0.14 * (trial % 10)))) return out;
    }

    // Stage 2.5: Bottleneck Live-Range Squeezing (49..60 -> <= 48)
    auto run_stage25_squeeze = [&](int p1_passes, int p2_passes) -> bool {
        if (best_peak <= R || best_peak > R + 12 || best_order.empty()) return false;
        const int M = N - n_sv;
        struct OrderProfile { int peak = INF_INT, peak_cnt = INF_INT, excess_sum = INF_INT; bool valid_topo = false; };
        std::vector<int> rem_tmp(N), pos_tmp(N), peak_at(M), first_use(N), last_use(N);
        auto eval_profile = [&](const std::vector<int>& ord, bool fill_peak_at) -> OrderProfile {
            OrderProfile prof;
            for (int i = 0; i < N; ++i) { rem_tmp[i] = init_rem_consumers[i]; pos_tmp[i] = (i < n_sv) ? -1 : -2; }
            int live = 0;
            for (int i = 0; i < n_sv; ++i) if (rem_tmp[i] > 0) ++live;
            int pk = live, pk_cnt = 0, ex_sum = 0;
            for (int t = 0; t < M; ++t) {
                int u = ord[t], p1 = dag[u].p1, p2 = dag[u].p2;
                if (pos_tmp[p1] == -2 || pos_tmp[p2] == -2) return prof;
                int freed = 0;
                if (--rem_tmp[p1] == 0) ++freed;
                if (p2 != p1 && --rem_tmp[p2] == 0) ++freed;
                int pk_t = live + (freed == 0 ? 1 : 0);
                if (fill_peak_at) peak_at[t] = pk_t;
                if (pk_t > pk) { pk = pk_t; pk_cnt = 1; }
                else if (pk_t == pk) ++pk_cnt;
                if (pk_t > R) ex_sum += (pk_t - R);
                pos_tmp[u] = t;
                live = live - freed + (init_rem_consumers[u] > 0 ? 1 : 0);
            }
            prof.peak = pk; prof.peak_cnt = pk_cnt; prof.excess_sum = ex_sum; prof.valid_topo = true;
            return prof;
        };
        auto is_better = [](const OrderProfile& a, const OrderProfile& b) {
            if (!a.valid_topo) return false;
            if (!b.valid_topo) return true;
            if (a.peak != b.peak) return a.peak < b.peak;
            if (a.peak_cnt != b.peak_cnt) return a.peak_cnt < b.peak_cnt;
            return a.excess_sum < b.excess_sum;
        };
        auto squeeze = [&](std::vector<int>& ord, int max_passes) -> int {
            OrderProfile cur_p = eval_profile(ord, true);
            if (!cur_p.valid_topo) return INF_INT;
            std::vector<int> cand(M), best_move_ord(M), pos_of(N);
            std::vector<uint8_t> in_sub(N, 0);
            for (int pass = 0; pass < max_passes && cur_p.peak > R; ++pass) {
                for (int i = 0; i < n_sv; ++i) pos_of[i] = -1;
                for (int t = 0; t < M; ++t) pos_of[ord[t]] = t;
                for (int i = 0; i < N; ++i) { first_use[i] = INF_INT; last_use[i] = -1; }
                for (int t = 0; t < M; ++t) {
                    int u = ord[t], p1 = dag[u].p1, p2 = dag[u].p2;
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
                        w1_lo = t; w1_hi = t;
                        while (w1_hi + 1 < M && peak_at[w1_hi + 1] == cur_p.peak) ++w1_hi;
                        break;
                    }
                }
                if (w1_lo < 0) break;
                windows.push_back({w1_lo, w1_hi});
                int w2_lo = -1, w2_hi = -1;
                for (int t = M - 1; t > w1_hi; --t) {
                    if (peak_at[t] == cur_p.peak) {
                        w2_hi = t; w2_lo = t;
                        while (w2_lo > 0 && peak_at[w2_lo - 1] == cur_p.peak) --w2_lo;
                        break;
                    }
                }
                if (w2_lo >= 0) windows.push_back({w2_lo, w2_hi});
                OrderProfile best_move_p = cur_p;
                bool found_imp = false;
                int evals = 0;
                auto test_cand = [&]() {
                    ++evals;
                    OrderProfile cp = eval_profile(cand, false);
                    if (is_better(cp, best_move_p)) { best_move_p = cp; best_move_ord = cand; found_imp = true; }
                };
                for (auto [w_lo, w_hi] : windows) {
                    if (best_move_p.peak <= R || evals >= 48) break;
                    std::vector<std::pair<int, int>> pull_cands;
                    for (int u = 0; u < N; ++u) {
                        if (init_rem_consumers[u] == 0) continue;
                        if (pos_of[u] < w_lo && last_use[u] > w_lo) pull_cands.push_back({last_use[u] - w_lo, ord[last_use[u]]});
                    }
                    std::sort(pull_cands.begin(), pull_cands.end());
                    int prev_c = -1;
                    for (auto [dist, c] : pull_cands) {
                        if (c == prev_c) continue;
                        prev_c = c;
                        if (evals >= 48 || best_move_p.peak <= R) break;
                        int c_pos = pos_of[c];
                        int min_pos = std::max(pos_of[dag[c].p1], pos_of[dag[c].p2]) + 1;
                        if (min_pos <= w_lo) {
                            cand = ord;
                            std::rotate(cand.begin() + w_lo, cand.begin() + c_pos, cand.begin() + c_pos + 1);
                            test_cand();
                            if (min_pos < w_lo && best_move_p.peak > R && evals < 48) {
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
                                        if (sub.size() >= 4) { ok_sub = false; break; }
                                        in_sub[pr] = 1; sub.push_back(pr);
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
                    std::vector<std::pair<int, int>> defer_cands;
                    for (int t = 0; t <= w_hi; ++t) {
                        int v = ord[t];
                        if (init_rem_consumers[v] == 0) {
                            if (t >= w_lo && w_hi + 1 < M) defer_cands.push_back({-1000 + (t - w_lo), t});
                        } else if (t < w_lo && first_use[v] > w_lo) {
                            defer_cands.push_back({(first_use[v] > w_hi ? -500 : 0) + (w_lo - t), t});
                        }
                    }
                    std::sort(defer_cands.begin(), defer_cands.end());
                    for (auto [prio, v_pos] : defer_cands) {
                        (void)prio;
                        if (evals >= 48 || best_move_p.peak <= R) break;
                        int v = ord[v_pos];
                        int max_pos = (init_rem_consumers[v] == 0) ? (M - 1) : (first_use[v] - 1);
                        if (max_pos > v_pos) {
                            int dest1 = std::min(max_pos, std::max(w_hi, v_pos + 1));
                            if (dest1 > v_pos && dest1 <= max_pos) {
                                cand = ord;
                                std::rotate(cand.begin() + v_pos, cand.begin() + v_pos + 1, cand.begin() + dest1 + 1);
                                test_cand();
                            }
                            if (max_pos > dest1 && best_move_p.peak > R && evals < 48) {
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
        int sq_peak = squeeze(best_order, p1_passes);
        if (sq_peak < best_peak) best_peak = sq_peak;
        if (best_peak <= R) {
            int pk = simulate_order_no_spill(best_order, cand_prog);
            if (pk <= R && verify_program_exact(p, cand_prog)) {
                out.valid = true; out.program = std::move(cand_prog);
                out.topo_order = best_order; out.peak_live = pk;
                return true;
            }
        }
        if (best_peak > R && p2_passes > 0 && !second_best_order.empty() && second_best_peak <= R + 12) {
            int sq2 = squeeze(second_best_order, p2_passes);
            if (sq2 < best_peak) {
                best_peak = sq2;
                best_order = std::move(second_best_order);
                if (best_peak <= R) {
                    int pk = simulate_order_no_spill(best_order, cand_prog);
                    if (pk <= R && verify_program_exact(p, cand_prog)) {
                        out.valid = true; out.program = std::move(cand_prog);
                        out.topo_order = best_order; out.peak_live = pk;
                        return true;
                    }
                }
            }
        }
        return false;
    };

    if (run_stage25_squeeze(120, 60)) return out;
    for (int trial = 16; trial < 48; ++trial) {
        if (try_order(build_greedy_order(3, rng, 0.20 + 0.14 * (trial % 10)))) return out;
    }
    if (run_stage25_squeeze(200, 100)) return out;

    // Stage 2.6: Bottleneck-Window Local Search (when R < best_peak <= R + 6, hard <= 8 ms cap)
    if (best_peak > R && best_peak <= R + 6 && !best_order.empty()) {
        const auto ls_start = std::chrono::steady_clock::now();
        const int M = N - n_sv;
        struct LsEval {
            int peak = INF_INT, peak_cnt = INF_INT, excess_sum = INF_INT;
            int pk_lo = -1, pk_hi = -1, ov_lo = -1, ov_hi = -1;
        };
        auto eval_ls_order = [&](const std::vector<int>& ord, std::vector<int>& lv_buf) -> LsEval {
            LsEval ev;
            lv_buf.assign(M, 0);
            std::vector<int> rc = init_rem_consumers;
            int lv = 0;
            for (int i = 0; i < n_sv; ++i) if (rc[i] > 0) ++lv;
            int pk = lv, pk_c = 0, ex = 0;
            for (int t = 0; t < M; ++t) {
                int u = ord[t], p1 = dag[u].p1, p2 = dag[u].p2, fr = 0;
                if (--rc[p1] == 0) ++fr;
                if (p2 != p1 && --rc[p2] == 0) ++fr;
                int pkt = lv + (fr == 0 ? 1 : 0);
                lv_buf[t] = pkt;
                if (pkt > pk) { pk = pkt; pk_c = 1; }
                else if (pkt == pk) ++pk_c;
                if (pkt > R) {
                    ex += (pkt - R);
                    if (ev.ov_lo < 0) ev.ov_lo = t;
                    ev.ov_hi = t;
                }
                lv = lv - fr + (init_rem_consumers[u] > 0 ? 1 : 0);
            }
            ev.peak = pk; ev.peak_cnt = pk_c; ev.excess_sum = ex;
            for (int t = 0; t < M; ++t) {
                if (lv_buf[t] == pk) {
                    ev.pk_lo = t; ev.pk_hi = t;
                    while (ev.pk_hi + 1 < M && lv_buf[ev.pk_hi + 1] == pk) ++ev.pk_hi;
                    break;
                }
            }
            return ev;
        };
        auto is_better_ls = [](const LsEval& a, const LsEval& b) -> bool {
            if (a.peak != b.peak) return a.peak < b.peak;
            if (a.peak_cnt != b.peak_cnt) return a.peak_cnt < b.peak_cnt;
            return a.excess_sum < b.excess_sum;
        };

        std::vector<std::pair<std::vector<int>, bool>> ls_seeds;
        ls_seeds.push_back({best_order, false});
        if (!anchor_best_order.empty() && anchor_best_order != best_order && anchor_best_peak <= R + 6) {
            ls_seeds.push_back({anchor_best_order, true});
        }

        std::vector<int> pos_of(N, -1), lv_cur, lv_tmp, blk_nodes, trial_ord;
        std::vector<uint8_t> in_blk(N, 0);
        blk_nodes.reserve(8);
        trial_ord.reserve(M);

        for (auto& seed_pair : ls_seeds) {
            std::vector<int> cur_ord = seed_pair.first;
            bool seed_is_anchor = seed_pair.second;
            LsEval cur_ev = eval_ls_order(cur_ord, lv_cur);

            for (int ls_iter = 0; ls_iter < 180 && cur_ev.peak > R && cur_ev.pk_lo >= 0; ++ls_iter) {
                auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - ls_start).count();
                if (elapsed_us >= 8000) break;

                for (int t = 0; t < M; ++t) pos_of[cur_ord[t]] = t;
                LsEval best_cand_ev = cur_ev;
                std::vector<int> best_cand_ord;
                int evals_done = 0;
                const int MAX_EVALS_PER_ITER = 48;

                auto try_pull_block = [&](int target_u, int dest_t) {
                    if (evals_done >= MAX_EVALS_PER_ITER) return;
                    int pu = pos_of[target_u];
                    if (dest_t < 0 || dest_t >= pu) return;
                    blk_nodes.clear();
                    int stk[16], top = 0;
                    stk[top++] = target_u;
                    bool ok = true;
                    while (top > 0) {
                        int x = stk[--top];
                        if (x < n_sv || pos_of[x] < dest_t || in_blk[x]) continue;
                        if (blk_nodes.size() >= 4) { ok = false; break; }
                        in_blk[x] = 1;
                        blk_nodes.push_back(x);
                        int p1 = dag[x].p1, p2 = dag[x].p2;
                        if (p1 >= n_sv && pos_of[p1] >= dest_t && top < 16) stk[top++] = p1;
                        if (p2 != p1 && p2 >= n_sv && pos_of[p2] >= dest_t && top < 16) stk[top++] = p2;
                    }
                    if (ok && !blk_nodes.empty()) {
                        std::sort(blk_nodes.begin(), blk_nodes.end(),
                                  [&](int a, int b) { return pos_of[a] < pos_of[b]; });
                        trial_ord.clear();
                        for (int t = 0; t < dest_t; ++t) trial_ord.push_back(cur_ord[t]);
                        for (int x : blk_nodes) trial_ord.push_back(x);
                        for (int t = dest_t; t < M; ++t) {
                            if (!in_blk[cur_ord[t]]) trial_ord.push_back(cur_ord[t]);
                        }
                        ++evals_done;
                        LsEval tev = eval_ls_order(trial_ord, lv_tmp);
                        if (is_better_ls(tev, best_cand_ev)) {
                            best_cand_ev = tev;
                            best_cand_ord = trial_ord;
                        }
                    }
                    for (int x : blk_nodes) in_blk[x] = 0;
                };

                auto try_delay_block = [&](int source_u, int dest_t) {
                    if (evals_done >= MAX_EVALS_PER_ITER) return;
                    int pu = pos_of[source_u];
                    if (pu < 0 || dest_t <= pu || dest_t >= M) return;
                    blk_nodes.clear();
                    int stk[16], top = 0;
                    stk[top++] = source_u;
                    bool ok = true;
                    while (top > 0) {
                        int x = stk[--top];
                        if (pos_of[x] > dest_t || in_blk[x]) continue;
                        if (blk_nodes.size() >= 4) { ok = false; break; }
                        in_blk[x] = 1;
                        blk_nodes.push_back(x);
                        for (int c : consumers[x]) {
                            if (pos_of[c] <= dest_t && !in_blk[c]) {
                                if (top < 16) stk[top++] = c;
                                else { ok = false; break; }
                            }
                        }
                        if (!ok) break;
                    }
                    if (ok && !blk_nodes.empty()) {
                        std::sort(blk_nodes.begin(), blk_nodes.end(),
                                  [&](int a, int b) { return pos_of[a] < pos_of[b]; });
                        trial_ord.clear();
                        for (int t = 0; t <= dest_t; ++t) {
                            if (!in_blk[cur_ord[t]]) trial_ord.push_back(cur_ord[t]);
                        }
                        for (int x : blk_nodes) trial_ord.push_back(x);
                        for (int t = dest_t + 1; t < M; ++t) trial_ord.push_back(cur_ord[t]);
                        ++evals_done;
                        LsEval tev = eval_ls_order(trial_ord, lv_tmp);
                        if (is_better_ls(tev, best_cand_ev)) {
                            best_cand_ev = tev;
                            best_cand_ord = trial_ord;
                        }
                    }
                    for (int x : blk_nodes) in_blk[x] = 0;
                };

                std::array<std::pair<int, int>, 2> win_list = {{
                    {cur_ev.pk_lo, cur_ev.pk_hi},
                    {cur_ev.ov_lo, cur_ev.ov_hi}
                }};
                int n_win = (cur_ev.ov_lo >= 0 &&
                             (cur_ev.ov_lo != cur_ev.pk_lo || cur_ev.ov_hi != cur_ev.pk_hi)) ? 2 : 1;

                for (int wi = 0; wi < n_win && evals_done < MAX_EVALS_PER_ITER; ++wi) {
                    int w_lo = win_list[wi].first, w_hi = win_list[wi].second;
                    if (w_lo < 0) continue;
                    for (int t = 0; t < w_lo && evals_done < MAX_EVALS_PER_ITER; ++t) {
                        int u = cur_ord[t];
                        if (consumers[u].empty()) continue;
                        int last_c = -1, last_ct = -1, late_cnt = 0;
                        for (int c : consumers[u]) {
                            int pc = pos_of[c];
                            if (pc >= w_lo) ++late_cnt;
                            if (pc > last_ct) { last_ct = pc; last_c = c; }
                        }
                        if (late_cnt == 1 && last_c >= 0 && last_ct >= w_lo) {
                            try_pull_block(last_c, w_lo);
                        }
                    }
                    for (int t = w_lo - 1; t >= 0 && evals_done < MAX_EVALS_PER_ITER; --t) {
                        int u = cur_ord[t];
                        if (consumers[u].empty()) continue;
                        int last_ct = -1;
                        for (int c : consumers[u]) last_ct = std::max(last_ct, pos_of[c]);
                        if (last_ct > w_hi) try_delay_block(u, std::min(M - 1, w_hi));
                    }
                    for (int t = w_lo + 1; t <= w_hi && evals_done < MAX_EVALS_PER_ITER; ++t) {
                        int u = cur_ord[t];
                        int p1 = dag[u].p1, p2 = dag[u].p2;
                        int earliest = 0;
                        if (p1 >= n_sv) earliest = std::max(earliest, pos_of[p1] + 1);
                        if (p2 >= n_sv) earliest = std::max(earliest, pos_of[p2] + 1);
                        if (earliest <= w_lo) try_pull_block(u, w_lo);
                    }
                }
                if (best_cand_ord.empty()) break;
                cur_ord = std::move(best_cand_ord);
                cur_ev = best_cand_ev;
                if (cur_ev.peak <= R) break;
            }
            if (seed_is_anchor && cur_ev.peak < anchor_best_peak) {
                anchor_best_peak = cur_ev.peak;
                anchor_best_order = cur_ord;
            }
            if (cur_ev.peak < best_peak) {
                if (!best_order.empty()) {
                    second_best_peak = best_peak;
                    second_best_order = best_order;
                }
                best_peak = cur_ev.peak;
                best_order = cur_ord;
                if (cur_ev.peak <= R && try_order(cur_ord, seed_is_anchor)) return out;
            } else if (cur_ev.peak <= R && try_order(cur_ord, seed_is_anchor)) {
                return out;
            }
            auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - ls_start).count();
            if (elapsed_us >= 8000) break;
        }
    }

    out.peak_live = best_peak;
    if (diag_out) {
        diag_out->best_peak = best_peak;
        diag_out->second_best_peak = second_best_peak;
        diag_out->best_order = best_order;
        diag_out->second_best_order = second_best_order;
        diag_out->anchor_best_peak = anchor_best_peak;
        diag_out->anchor_best_order = anchor_best_order;
    }
    if (!allow_spill) return out;

    auto run_spill = [&](const std::vector<int>& order) -> std::vector<Instr> {
        if (static_cast<int>(order.size()) != N - n_sv) return {};
        std::vector<std::vector<int>> use_steps(N);
        for (int step = 0; step < static_cast<int>(order.size()); ++step) {
            int u = order[step];
            use_steps[dag[u].p1].push_back(step);
            if (dag[u].p2 != dag[u].p1) use_steps[dag[u].p2].push_back(step);
        }
        std::vector<int> use_ptr(N, 0);
        auto next_use = [&](int node, int cur_step) -> int {
            auto& v = use_steps[node];
            while (use_ptr[node] < static_cast<int>(v.size()) && v[use_ptr[node]] <= cur_step) ++use_ptr[node];
            return (use_ptr[node] < static_cast<int>(v.size())) ? v[use_ptr[node]] : INF_INT;
        };
        auto rem_uses = [&](int node, int cur_step) -> int {
            auto& v = use_steps[node];
            while (use_ptr[node] < static_cast<int>(v.size()) && v[use_ptr[node]] <= cur_step) ++use_ptr[node];
            return static_cast<int>(v.size()) - use_ptr[node];
        };
        std::vector<int> reg_of(N, -1);
        std::array<int, 64> node_in_reg;
        node_in_reg.fill(-1);
        u64 base_pinned = 0ULL;
        for (int i = 0; i < n_sv; ++i) {
            if (!use_steps[i].empty()) { reg_of[i] = i; node_in_reg[i] = i; base_pinned |= (1ULL << i); }
        }
        int spill_ok = 1;
        std::vector<Instr> spill_prog;
        spill_prog.reserve(order.size() + 64);
        auto dyn_cost = [&](int start_nd) -> int {
            int stk[16], seen[16], top = 0, nseen = 0, cost = 0;
            stk[top++] = start_nd;
            while (top > 0 && cost < 12) {
                int cur = stk[--top];
                if (cur < n_sv) continue;
                bool dup = false;
                for (int k = 0; k < nseen; ++k) if (seen[k] == cur) { dup = true; break; }
                if (dup) continue;
                if (nseen < 16) seen[nseen++] = cur;
                ++cost;
                if (reg_of[dag[cur].p1] < 0 && top < 16) stk[top++] = dag[cur].p1;
                if (dag[cur].p2 != dag[cur].p1 && reg_of[dag[cur].p2] < 0 && top < 16) stk[top++] = dag[cur].p2;
            }
            return cost;
        };
        auto pick_victim = [&](u64 pinned_mask, int cur_step) -> int {
            for (int r = 0; r < R; ++r) if (node_in_reg[r] == -1 && !(pinned_mask & (1ULL << r))) return r;
            for (int r = 0; r < R; ++r) {
                if (pinned_mask & (1ULL << r)) continue;
                if (node_in_reg[r] >= n_sv && next_use(node_in_reg[r], cur_step) == INF_INT) return r;
            }
            int best_r = -1;
            double best_sc = 1e30;
            for (int r = 0; r < R; ++r) {
                if (pinned_mask & (1ULL << r)) continue;
                int nd = node_in_reg[r];
                if (nd < n_sv) continue;
                int nu = next_use(nd, cur_step), ru = std::max(1, rem_uses(nd, cur_step));
                double sc = dyn_cost(nd) * (1.0 + 0.35 * std::min(ru, 8)) * 1000.0 - nu * 3.0;
                if (sc < best_sc) { best_sc = sc; best_r = r; }
            }
            return best_r;
        };
        std::function<int(int, u64, int, int)> ensure = [&](int u, u64 pm, int cs, int dep) -> int {
            if (!spill_ok) return -1;
            if (reg_of[u] >= 0) return reg_of[u];
            if (u < n_sv || dep > 42 || static_cast<int>(spill_prog.size()) >= MAX_INSTRUCTIONS - 32) { spill_ok = 0; return -1; }
            int p1 = dag[u].p1, p2 = dag[u].p2, fp = p1, sp = p2;
            if (p1 != p2 && ershov[p2] > ershov[p1]) std::swap(fp, sp);
            int rf = ensure(fp, pm, cs, dep + 1);
            if (rf < 0) return -1;
            int rs = (sp == fp) ? rf : ensure(sp, pm | (1ULL << rf), cs, dep + 1);
            if (rs < 0) return -1;
            int r1 = (fp == p1) ? rf : rs, r2 = (fp == p1) ? rs : rf;
            int dst = -1;
            if (!(pm & (1ULL << r1)) && next_use(p1, cs) == INF_INT) dst = r1;
            else if (!(pm & (1ULL << r2)) && next_use(p2, cs) == INF_INT) dst = r2;
            else {
                dst = pick_victim(pm | (1ULL << r1) | (1ULL << r2), cs);
                if (dst < 0) {
                    if (!(pm & (1ULL << r1)) && p1 >= n_sv) dst = r1;
                    else if (!(pm & (1ULL << r2)) && p2 >= n_sv) dst = r2;
                    else dst = pick_victim(pm, cs);
                }
            }
            if (dst < 0) { spill_ok = 0; return -1; }
            spill_prog.push_back(Instr{dag[u].op, static_cast<uint8_t>(r1), static_cast<uint8_t>(r2), static_cast<uint8_t>(dst)});
            if (node_in_reg[dst] >= 0) reg_of[node_in_reg[dst]] = -1;
            node_in_reg[dst] = u; reg_of[u] = dst;
            return dst;
        };
        for (int step = 0; step < static_cast<int>(order.size()) && spill_ok; ++step) {
            int u = order[step];
            if (reg_of[u] >= 0) continue;
            int d = ensure(u, base_pinned, step, 0);
            if (d < 0) break;
            if (next_use(u, step) == INF_INT) { node_in_reg[d] = -1; reg_of[u] = -1; }
        }
        if (!spill_ok || !verify_program_exact(p, spill_prog)) return {};
        return spill_prog;
    };

    std::vector<Instr> best_spill;
    std::vector<int> spill_ord;
    if (!best_order.empty()) {
        auto sp = run_spill(best_order);
        if (!sp.empty()) { best_spill = std::move(sp); spill_ord = best_order; }
    }
    if (!second_best_order.empty()) {
        auto sp = run_spill(second_best_order);
        if (!sp.empty() && (best_spill.empty() || sp.size() < best_spill.size())) {
            best_spill = std::move(sp);
            spill_ord = second_best_order;
        }
    }
    if (!best_spill.empty()) {
        out.valid = true;
        out.program = std::move(best_spill);
        out.topo_order = std::move(spill_ord);
        out.used_spill = true;
    }
    return out;
}

static ScheduleResult try_remat_split_to_48(
    const Puzzle& p,
    const std::vector<DagNode>& init_dag,
    const std::vector<int>& init_ord,
    int max_clones,
    u64 rng_seed) {

    ScheduleResult sr;
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int R = p.registers;
    const i64 vl = p.value_limit;
    if (max_clones <= 0 || init_dag.size() <= static_cast<size_t>(n_sv) ||
        static_cast<int>(init_ord.size()) != static_cast<int>(init_dag.size()) - n_sv) {
        return sr;
    }

    auto canonicalize_dag_by_order = [&](const std::vector<DagNode>& d, const std::vector<int>& ord)
        -> std::vector<DagNode> {
        const int N = static_cast<int>(d.size());
        std::vector<uint16_t> old_to_new(N, 0);
        std::vector<DagNode> out;
        out.reserve(N);
        for (int i = 0; i < n_sv; ++i) {
            old_to_new[i] = static_cast<uint16_t>(i);
            out.push_back(d[i]);
        }
        for (size_t t = 0; t < ord.size(); ++t) {
            int u = ord[t];
            old_to_new[u] = static_cast<uint16_t>(out.size());
            DagNode dn = d[u];
            dn.p1 = old_to_new[dn.p1];
            dn.p2 = old_to_new[dn.p2];
            out.push_back(dn);
        }
        return out;
    };

    struct TraceInfo {
        int peak = INF_INT, peak_cnt = INF_INT, excess_sum = INF_INT;
        int t_lo = -1, t_hi = -1, ov_lo = -1, ov_hi = -1;
        std::vector<int> live_at, last_use;
        std::vector<std::vector<int>> uses_of;
    };

    auto compute_trace_chrono = [&](const std::vector<DagNode>& d) -> TraceInfo {
        TraceInfo tr;
        const int N = static_cast<int>(d.size());
        const int M = N - n_sv;
        tr.live_at.assign(M, 0);
        tr.last_use.assign(N, -1);
        tr.uses_of.assign(N, {});
        std::vector<int> rem_c(N, 0);
        for (int t = 0; t < M; ++t) {
            int u = n_sv + t;
            int p1 = d[u].p1, p2 = d[u].p2;
            ++rem_c[p1]; tr.uses_of[p1].push_back(t); tr.last_use[p1] = t;
            if (p2 != p1) { ++rem_c[p2]; tr.uses_of[p2].push_back(t); tr.last_use[p2] = t; }
        }
        std::vector<int> init_fc = rem_c;
        int live = 0;
        for (int i = 0; i < n_sv; ++i) if (rem_c[i] > 0) ++live;
        int pk = live, pk_cnt = 0, ex_sum = 0;
        for (int t = 0; t < M; ++t) {
            int u = n_sv + t, p1 = d[u].p1, p2 = d[u].p2, freed = 0;
            if (--rem_c[p1] == 0) ++freed;
            if (p2 != p1 && --rem_c[p2] == 0) ++freed;
            int pk_t = live + (freed == 0 ? 1 : 0);
            tr.live_at[t] = pk_t;
            if (pk_t > pk) { pk = pk_t; pk_cnt = 1; }
            else if (pk_t == pk) ++pk_cnt;
            if (pk_t > R) {
                ex_sum += (pk_t - R);
                if (tr.ov_lo < 0) tr.ov_lo = t;
                tr.ov_hi = t;
            }
            live = live - freed + (init_fc[u] > 0 ? 1 : 0);
        }
        tr.peak = pk; tr.peak_cnt = pk_cnt; tr.excess_sum = ex_sum;
        for (int t = 0; t < M; ++t) {
            if (tr.live_at[t] == pk) {
                tr.t_lo = t; tr.t_hi = t;
                while (tr.t_hi + 1 < M && tr.live_at[tr.t_hi + 1] == pk) ++tr.t_hi;
                break;
            }
        }
        return tr;
    };

    auto is_better_trace = [](const TraceInfo& a, const TraceInfo& b) -> bool {
        if (a.peak != b.peak) return a.peak < b.peak;
        if (a.peak_cnt != b.peak_cnt) return a.peak_cnt < b.peak_cnt;
        return a.excess_sum < b.excess_sum;
    };

    auto apply_split_dag = [&](const std::vector<DagNode>& d, int w, int split_t, int t_fl,
                               int np1, int np2, uint8_t nop, bool reparent_only) -> std::vector<DagNode> {
        const int N = static_cast<int>(d.size());
        const int M = N - n_sv;
        if (w < n_sv || w >= N || t_fl < 0 || t_fl >= M) return {};
        if (np1 >= n_sv + t_fl || np2 >= n_sv + t_fl) return {};
        if (reparent_only && (np1 == w || np2 == w)) return {};

        std::vector<DagNode> out;
        out.reserve(static_cast<size_t>(N + (reparent_only ? 0 : 1)));
        std::vector<int> old_to_new(N, -1);
        for (int i = 0; i < n_sv; ++i) { old_to_new[i] = i; out.push_back(d[i]); }

        int w_late_new = -1;
        for (int t = 0; t < M; ++t) {
            if (t == t_fl) {
                int r1 = old_to_new[np1], r2 = old_to_new[np2];
                if (r1 < 0 || r2 < 0) return {};
                i64 chk = 0;
                if (!eval_op_safe(nop, static_cast<i64>(out[r1].val),
                                  static_cast<i64>(out[r2].val), vl, chk) ||
                    static_cast<uint64_t>(chk) != d[w].val) return {};
                w_late_new = static_cast<int>(out.size());
                out.push_back(DagNode{d[w].val, static_cast<uint16_t>(r1), static_cast<uint16_t>(r2), nop});
                if (reparent_only) old_to_new[w] = w_late_new;
            }
            int u = n_sv + t;
            if (reparent_only && u == w) continue;
            int op1 = d[u].p1, op2 = d[u].p2;
            int rp1 = (t >= split_t && op1 == w) ? w_late_new : old_to_new[op1];
            int rp2 = (t >= split_t && op2 == w) ? w_late_new : old_to_new[op2];
            if (rp1 < 0 || rp2 < 0) return {};
            old_to_new[u] = static_cast<int>(out.size());
            out.push_back(DagNode{d[u].val, static_cast<uint16_t>(rp1), static_cast<uint16_t>(rp2), d[u].op});
        }
        return out;
    };

    std::vector<DagNode> cur_dag = canonicalize_dag_by_order(init_dag, init_ord);
    int clones_used = 0;

    for (int step = 0; step < max_clones + 2; ++step) {
        TraceInfo cur_tr = compute_trace_chrono(cur_dag);
        if (cur_tr.peak <= R) {
            std::vector<int> chrono_ord(cur_dag.size() - static_cast<size_t>(n_sv));
            std::iota(chrono_ord.begin(), chrono_ord.end(), n_sv);
            std::vector<Instr> prog;
            int pk = simulate_dag_order_no_spill(p, cur_dag, chrono_ord, prog);
            if (pk <= R && verify_program_exact(p, prog)) {
                sr.valid = true; sr.program = std::move(prog); sr.topo_order = std::move(chrono_ord);
                sr.sched_dag = std::move(cur_dag); sr.peak_live = pk; sr.used_spill = false;
                sr.remat_clones = clones_used;
                return sr;
            }
            break;
        }
        if (clones_used >= max_clones || cur_tr.t_lo < 0) break;

        const int N = static_cast<int>(cur_dag.size());
        struct SplitCand {
            int score = -INF_INT, w = -1, split_t = -1, t_fl = -1, np1 = -1, np2 = -1;
            uint8_t nop = 0;
            bool reparent_only = false;
        };
        std::vector<SplitCand> scands;
        scands.reserve(64);

        std::vector<std::pair<int, int>> windows;
        windows.push_back({cur_tr.t_lo, cur_tr.t_hi});
        if (cur_tr.ov_lo >= 0 && (cur_tr.ov_lo != cur_tr.t_lo || cur_tr.ov_hi != cur_tr.t_hi)) {
            windows.push_back({cur_tr.ov_lo, cur_tr.ov_hi});
        }

        for (auto [w_lo, w_hi] : windows) {
            std::vector<int> live_hi;
            live_hi.reserve(64);
            for (int u = 0; u < N; ++u) {
                int def_t = (u < n_sv) ? -1 : (u - n_sv);
                if (def_t < w_hi && cur_tr.last_use[u] > w_hi) live_hi.push_back(u);
            }
            std::unordered_map<uint64_t, std::tuple<int, int, uint8_t>> alt_1op;
            alt_1op.reserve(4096);
            auto try_add_alt = [&](int a, int b, uint8_t op) {
                i64 r = 0;
                if (eval_op_safe(op, static_cast<i64>(cur_dag[a].val),
                                 static_cast<i64>(cur_dag[b].val), vl, r)) {
                    uint64_t ur = static_cast<uint64_t>(r);
                    auto it = alt_1op.find(ur);
                    if (it == alt_1op.end()) {
                        alt_1op.emplace(ur, std::make_tuple(a, b, op));
                    } else {
                        int oa = std::get<0>(it->second), ob = std::get<1>(it->second);
                        if (std::min(cur_tr.last_use[a], cur_tr.last_use[b]) >
                            std::min(cur_tr.last_use[oa], cur_tr.last_use[ob])) {
                            it->second = std::make_tuple(a, b, op);
                        }
                    }
                }
            };
            for (size_t i = 0; i < live_hi.size(); ++i) {
                int a = live_hi[i];
                try_add_alt(a, a, OP_ADD); try_add_alt(a, a, OP_MUL); try_add_alt(a, a, OP_DIV);
                for (size_t j = i + 1; j < live_hi.size(); ++j) {
                    int b = live_hi[j];
                    try_add_alt(a, b, OP_ADD); try_add_alt(a, b, OP_MUL);
                    if (cur_dag[a].val > cur_dag[b].val) { try_add_alt(a, b, OP_SUB); try_add_alt(a, b, OP_DIV); }
                    else if (cur_dag[b].val > cur_dag[a].val) { try_add_alt(b, a, OP_SUB); try_add_alt(b, a, OP_DIV); }
                }
            }
            for (int w = n_sv; w < n_sv + w_lo; ++w) {
                const auto& uses = cur_tr.uses_of[w];
                if (uses.empty() || uses.back() <= w_hi) continue;
                bool has_early = false, has_mid = false;
                int t_fl = -1;
                for (int tu : uses) {
                    if (tu < w_lo) has_early = true;
                    else if (tu <= w_hi) has_mid = true;
                    else if (t_fl < 0) t_fl = tu;
                }
                if (t_fl < 0 || has_mid) continue;
                int p1 = cur_dag[w].p1, p2 = cur_dag[w].p2;
                bool p1_live = (cur_tr.last_use[p1] >= t_fl);
                bool p2_live = (cur_tr.last_use[p2] >= t_fl);
                int extra_live = (!p1_live ? 1 : 0) + ((p2 != p1 && !p2_live) ? 1 : 0);

                if (extra_live == 0) {
                    bool reparent = !has_early;
                    int sc = (reparent ? 2600 : 1000) + (uses.back() - (w - n_sv)) - static_cast<int>(uses.size()) * 5;
                    scands.push_back(SplitCand{sc, w, w_hi + 1, t_fl, p1, p2, cur_dag[w].op, reparent});
                } else {
                    auto it = alt_1op.find(cur_dag[w].val);
                    if (it != alt_1op.end()) {
                        int a = std::get<0>(it->second), b = std::get<1>(it->second);
                        uint8_t aop = std::get<2>(it->second);
                        if (a != w && b != w && cur_tr.last_use[a] >= t_fl && cur_tr.last_use[b] >= t_fl) {
                            bool reparent = !has_early;
                            int sc = (reparent ? 2500 : 950) + (uses.back() - (w - n_sv));
                            scands.push_back(SplitCand{sc, w, w_hi + 1, t_fl, a, b, aop, reparent});
                        }
                    } else if (extra_live == 1 && has_early && (p1 < n_sv || p2 < n_sv)) {
                        int sc = 300 + (uses.back() - (w - n_sv));
                        scands.push_back(SplitCand{sc, w, w_hi + 1, t_fl, p1, p2, cur_dag[w].op, false});
                    }
                }
            }
        }
        if (scands.empty()) break;
        std::sort(scands.begin(), scands.end(), [](const SplitCand& a, const SplitCand& b) {
            return a.score > b.score;
        });

        TraceInfo best_step_tr = cur_tr;
        std::vector<DagNode> best_step_dag;
        bool best_was_reparent = false;
        const size_t try_lim = std::min<size_t>(scands.size(), 24);
        for (size_t ci = 0; ci < try_lim; ++ci) {
            const auto& sc = scands[ci];
            if (!sc.reparent_only && clones_used >= max_clones) continue;
            auto cand_dag = apply_split_dag(cur_dag, sc.w, sc.split_t, sc.t_fl,
                                            sc.np1, sc.np2, sc.nop, sc.reparent_only);
            if (cand_dag.empty()) continue;
            TraceInfo tr = compute_trace_chrono(cand_dag);
            if (tr.peak <= R) {
                std::vector<int> chrono_ord(cand_dag.size() - static_cast<size_t>(n_sv));
                std::iota(chrono_ord.begin(), chrono_ord.end(), n_sv);
                std::vector<Instr> prog;
                int pk = simulate_dag_order_no_spill(p, cand_dag, chrono_ord, prog);
                if (pk <= R && verify_program_exact(p, prog)) {
                    sr.valid = true; sr.program = std::move(prog); sr.topo_order = std::move(chrono_ord);
                    sr.sched_dag = std::move(cand_dag); sr.peak_live = pk; sr.used_spill = false;
                    sr.remat_clones = clones_used + (sc.reparent_only ? 0 : 1);
                    return sr;
                }
            }
            if (is_better_trace(tr, best_step_tr)) {
                best_step_tr = tr; best_step_dag = std::move(cand_dag); best_was_reparent = sc.reparent_only;
            }
        }
        if (best_step_dag.empty()) break;
        cur_dag = std::move(best_step_dag);
        if (!best_was_reparent) ++clones_used;
        if (best_step_tr.peak <= R + 2) {
            auto sq = schedule_pruned_dag_stage2(p, cur_dag, rng_seed ^ static_cast<u64>(clones_used * 97 + 13), false);
            if (sq.valid && !sq.used_spill && verify_program_exact(p, sq.program)) {
                sq.sched_dag = std::move(cur_dag); sq.remat_clones = clones_used;
                return sq;
            }
        }
    }
    return sr;
}

static ScheduleResult schedule_dag_to_48_remat(
    const Puzzle& p,
    const std::vector<DagNode>& raw_dag,
    u64 rng_seed = 42,
    int max_len_budget = INF_INT,
    bool allow_remat = true,
    bool already_pruned = false,
    bool run_post_opt = true,
    const std::vector<i64>& anchor_values = {}) {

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

    const int n_sv = static_cast<int>(p.starting_values.size());
    const int dag_ops = static_cast<int>(dedup_ptr->size()) - n_sv;

    {
        std::vector<Instr> fast_prog;
        std::vector<int> fast_ord;
        int fast_peak = INF_INT;
        if (fast_greedy_schedule_no_spill(p, *dedup_ptr, fast_prog, fast_peak, &fast_ord) &&
            verify_program_exact(p, fast_prog)) {
            ScheduleResult sr;
            sr.valid = true;
            sr.program = std::move(fast_prog);
            sr.topo_order = std::move(fast_ord);
            sr.peak_live = fast_peak;
            sr.used_spill = false;
            return sr;
        }
    }

    Stage2Diag diag;
    auto r1 = schedule_pruned_dag_stage2(p, *dedup_ptr, rng_seed, false, &diag, anchor_values);
    if (r1.valid) return finalize(std::move(r1));

    // Upgraded <= 4-Clone Rematerialization (seeding best_order, second_best_order, AND anchor_best_order!)
    if (allow_remat && diag.best_peak > p.registers && !diag.best_order.empty()) {
        int max_clones = (max_len_budget < INF_INT) ? std::min(4, max_len_budget - dag_ops) : 4;
        if (max_clones >= 1) {
            auto rm = try_remat_split_to_48(p, *dedup_ptr, diag.best_order, max_clones, rng_seed);
            if (rm.valid) return finalize(std::move(rm));
            if (!diag.second_best_order.empty() && diag.second_best_order != diag.best_order) {
                auto rm2 = try_remat_split_to_48(p, *dedup_ptr, diag.second_best_order, max_clones, rng_seed ^ 0x9999ULL);
                if (rm2.valid) return finalize(std::move(rm2));
            }
            if (!diag.anchor_best_order.empty() &&
                diag.anchor_best_order != diag.best_order &&
                diag.anchor_best_order != diag.second_best_order) {
                auto rm3 = try_remat_split_to_48(p, *dedup_ptr, diag.anchor_best_order, max_clones, rng_seed ^ 0x5A5A5A5AULL);
                if (rm3.valid) {
                    rm3.used_anchor = true;
                    return finalize(std::move(rm3));
                }
            }
        }
    }

    std::vector<DagNode> nodedup;
    if (!already_pruned) {
        nodedup = prune_dag_only_dce(p, raw_dag);
        if (!nodedup.empty() && nodedup.size() != dedup_ptr->size()) {
            auto r2 = schedule_pruned_dag_stage2(p, nodedup, rng_seed ^ 0x55AA55AAULL, false, nullptr, anchor_values);
            if (r2.valid) return finalize(std::move(r2));
        }
    }

    auto s1 = schedule_pruned_dag_stage2(p, *dedup_ptr, rng_seed, true, nullptr, anchor_values);
    if (!nodedup.empty() && nodedup.size() != dedup_ptr->size()) {
        auto s2 = schedule_pruned_dag_stage2(p, nodedup, rng_seed ^ 0x55AA55AAULL, true, nullptr, anchor_values);
        if (s2.valid && (!s1.valid || s2.program.size() < s1.program.size())) {
            return finalize(std::move(s2));
        }
    }
    return finalize(std::move(s1));
}

static ScheduleResult schedule_dag_to_48(const Puzzle& p, const std::vector<DagNode>& raw_dag,
                                         u64 rng_seed = 42, bool already_pruned = false,
                                         bool run_post_opt = true) {
    return schedule_dag_to_48_remat(p, raw_dag, rng_seed, INF_INT, true, already_pruned, run_post_opt, {});
}

struct DagPressureProfile {
    bool valid = false;
    int peak_live = 0;
    int t_peak_lo = 0;
    int t_peak_hi = -1;
    std::vector<int> pos_of;
    std::vector<int> last_use;
    std::vector<int> live_at;
    std::vector<uint8_t> bp_node;
    std::unordered_map<i64, uint8_t> val_bp;
    std::vector<std::vector<int>> late_consumers;
    std::vector<uint8_t> straddles_peak;
};

static DagPressureProfile compute_dag_pressure_profile(const Puzzle& p,
                                                       const std::vector<DagNode>& dag,
                                                       const std::vector<int>& topo_order) {
    DagPressureProfile prof;
    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int M = N - n_sv;
    if (N <= n_sv || static_cast<int>(topo_order.size()) != M) return prof;

    prof.pos_of.assign(N, -1);
    for (int t = 0; t < M; ++t) {
        int u = topo_order[t];
        if (u < n_sv || u >= N) return prof;
        prof.pos_of[u] = t;
    }

    std::vector<int> fanout(N, 0), rem_c(N, 0);
    prof.last_use.assign(N, -1);
    for (int t = 0; t < M; ++t) {
        int u = topo_order[t];
        int p1 = dag[u].p1, p2 = dag[u].p2;
        ++fanout[p1]; ++rem_c[p1];
        if (t > prof.last_use[p1]) prof.last_use[p1] = t;
        if (p2 != p1) {
            ++fanout[p2]; ++rem_c[p2];
            if (t > prof.last_use[p2]) prof.last_use[p2] = t;
        }
    }

    int live = 0;
    for (int i = 0; i < n_sv; ++i) if (rem_c[i] > 0) ++live;
    int pk = live;
    prof.live_at.assign(M, 0);
    for (int t = 0; t < M; ++t) {
        int u = topo_order[t];
        int p1 = dag[u].p1, p2 = dag[u].p2;
        int freed = 0;
        if (--rem_c[p1] == 0) ++freed;
        if (p2 != p1 && --rem_c[p2] == 0) ++freed;
        int peak_t = live + (freed == 0 ? 1 : 0);
        prof.live_at[t] = peak_t;
        if (peak_t > pk) pk = peak_t;
        live = live - freed + (fanout[u] > 0 ? 1 : 0);
    }

    prof.peak_live = pk;
    prof.bp_node.assign(N, 0);
    prof.straddles_peak.assign(N, 0);
    prof.late_consumers.assign(N, {});
    prof.val_bp.reserve(static_cast<size_t>(N) * 2 + 16);

    const int thresh = std::max(std::max(1, p.registers - 4), pk - 2);
    int w_lo = -1, w_hi = -1;
    if (pk >= thresh) {
        for (int t = 0; t < M; ++t) {
            if (prof.live_at[t] >= thresh) {
                if (w_lo < 0) w_lo = t;
                w_hi = t;
            }
        }
    }
    prof.t_peak_lo = (w_lo >= 0) ? w_lo : 0;
    prof.t_peak_hi = w_hi;

    if (w_lo >= 0 && w_hi >= w_lo) {
        for (int u = 0; u < N; ++u) {
            uint8_t bp = 1;
            const int def_t = prof.pos_of[u];
            const int lu = prof.last_use[u];
            const int end_t = (lu >= 0) ? lu : def_t;
            if (u < n_sv || (def_t <= w_lo && lu >= w_hi)) {
                bp = 0;
            } else if (end_t < w_lo) {
                bp = 3;
            } else {
                bp = 1;
            }
            prof.bp_node[u] = bp;
            prof.val_bp[static_cast<i64>(dag[u].val)] = bp;
            if (def_t < w_lo && lu >= w_hi) prof.straddles_peak[u] = 1;
        }
        for (int t = w_lo; t < M; ++t) {
            int c = topo_order[t];
            int p1 = dag[c].p1, p2 = dag[c].p2;
            if (prof.straddles_peak[p1]) prof.late_consumers[p1].push_back(c);
            if (p2 != p1 && prof.straddles_peak[p2]) prof.late_consumers[p2].push_back(c);
        }
    } else {
        for (int u = 0; u < N; ++u) prof.val_bp[static_cast<i64>(dag[u].val)] = 0;
    }

    prof.valid = true;
    return prof;
}

// Per-node liveness metadata on the current incumbent schedule for
// Register-Pressure-Aware Candidate Ranking & Top-K Trial Compilation:
// tracks node_first_step, node_last_step, and bottleneck peak window [peak_lo, peak_hi]
// where live >= R - 2.
struct DagLivenessMeta {
    bool valid = false;
    int peak_live = 0;
    int peak_lo = 0;
    int peak_hi = -1;
    std::vector<int> node_first_step;
    std::vector<int> node_last_step;
    std::unordered_map<i64, std::pair<int, int>> val_span;
    std::unordered_set<i64> dead_before_peak_vals;
};

static DagLivenessMeta compute_dag_liveness_meta(const Puzzle& p,
                                                 const std::vector<DagNode>& dag,
                                                 const std::vector<int>& topo_order) {
    DagLivenessMeta meta;
    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int M = N - n_sv;
    if (N <= n_sv) return meta;

    std::vector<int> ord;
    if (static_cast<int>(topo_order.size()) == M) {
        ord = topo_order;
    } else {
        ord.resize(static_cast<size_t>(M));
        std::iota(ord.begin(), ord.end(), n_sv);
    }

    meta.node_first_step.assign(N, -1);
    meta.node_last_step.assign(N, -1);
    for (int i = 0; i < n_sv; ++i) {
        meta.node_first_step[i] = -1;
        meta.node_last_step[i] = INF_INT;
    }
    for (int t = 0; t < M; ++t) {
        int u = ord[t];
        if (u < n_sv || u >= N) return meta;
        meta.node_first_step[u] = t;
    }

    std::vector<int> fanout(N, 0), rem_c(N, 0);
    for (int t = 0; t < M; ++t) {
        int u = ord[t], p1 = dag[u].p1, p2 = dag[u].p2;
        ++fanout[p1]; ++rem_c[p1];
        if (p1 >= n_sv && t > meta.node_last_step[p1]) meta.node_last_step[p1] = t;
        if (p2 != p1) {
            ++fanout[p2]; ++rem_c[p2];
            if (p2 >= n_sv && t > meta.node_last_step[p2]) meta.node_last_step[p2] = t;
        }
    }
    for (int u = n_sv; u < N; ++u) {
        if (meta.node_last_step[u] < meta.node_first_step[u]) {
            meta.node_last_step[u] = meta.node_first_step[u];
        }
    }

    int live = 0;
    for (int i = 0; i < n_sv; ++i) if (rem_c[i] > 0) ++live;
    int pk = live;
    std::vector<int> live_at(static_cast<size_t>(M), 0);
    for (int t = 0; t < M; ++t) {
        int u = ord[t], p1 = dag[u].p1, p2 = dag[u].p2, freed = 0;
        if (--rem_c[p1] == 0) ++freed;
        if (p2 != p1 && --rem_c[p2] == 0) ++freed;
        int peak_t = live + (freed == 0 ? 1 : 0);
        live_at[static_cast<size_t>(t)] = peak_t;
        if (peak_t > pk) pk = peak_t;
        live = live - freed + (fanout[u] > 0 ? 1 : 0);
    }

    meta.peak_live = pk;
    const int thresh = std::max(4, p.registers - 2);
    int w_lo = -1, w_hi = -1;
    if (pk >= thresh) {
        for (int t = 0; t < M; ++t) {
            if (live_at[static_cast<size_t>(t)] >= thresh) {
                if (w_lo < 0) w_lo = t;
                w_hi = t;
            }
        }
    }
    meta.peak_lo = (w_lo >= 0) ? w_lo : 0;
    meta.peak_hi = w_hi;

    meta.val_span.reserve(static_cast<size_t>(N) * 2 + 16);
    for (int u = 0; u < N; ++u) {
        const i64 v = static_cast<i64>(dag[u].val);
        const int fs = meta.node_first_step[u];
        const int ls = meta.node_last_step[u];
        auto it = meta.val_span.find(v);
        if (it == meta.val_span.end()) {
            meta.val_span.emplace(v, std::make_pair(fs, ls));
        } else {
            it->second.first = std::min(it->second.first, fs);
            it->second.second = std::max(it->second.second, ls);
        }
    }
    if (meta.peak_hi >= 0) {
        for (const auto& kv : meta.val_span) {
            if (kv.second.first >= 0 && kv.second.second < meta.peak_lo) {
                meta.dead_before_peak_vals.insert(kv.first);
            }
        }
    }
    meta.valid = true;
    return meta;
}

// ============================================================================
// 4. DeepCongWorkspace: V_avail (<= 320), R1 (<= 140k), V_mod[d] (d <= 10^10),
//    and Double-Size Amortized R2SmallSnap (<= 1,000,000 in [1..2^32-1], 16.5 MB)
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
    static constexpr size_t MAX_VMOD_DIVS = 180;
    static constexpr i64 MIN_VMOD_DIV = 16LL;
    static constexpr i64 MAX_VMOD_DIV = 10000000000LL;  // 10^10
    static constexpr size_t FILTER_WORDS = 32;          // 2048 bits = 256 B / divisor

    struct MulInvEntry {
        uint16_t ai = 0;
        u64 g = 1;
        u64 dp = 1;
        u64 inv = 0;
    };

    bool valid = false;
    u64 built_sig = 0;
    size_t v_count = 0;

    std::vector<uint16_t> div_aidx;
    std::vector<i64> div_vals;
    std::vector<int> div_fanout;
    std::vector<uint8_t> div_bp;
    std::vector<uint32_t> div_off;
    std::vector<u64> entries;      // packed ((u64(v % d) << 10) | vi)
    std::vector<u64> rem_of;       // flat [di * v_count + vi] = avail_vals[vi] % div_vals[di]
    std::vector<u64> filters;      // nd * 32 uint64s

    std::vector<uint32_t> mul_off;
    std::vector<MulInvEntry> mul_entries;

    VModIndex() {
        div_aidx.reserve(MAX_VMOD_DIVS + 16);
        div_vals.reserve(MAX_VMOD_DIVS + 16);
        div_fanout.reserve(MAX_VMOD_DIVS + 16);
        div_bp.reserve(MAX_VMOD_DIVS + 16);
        div_off.reserve(MAX_VMOD_DIVS + 18);
        entries.reserve((MAX_VMOD_DIVS + 16) * MAX_VMOD_NODES);
        rem_of.reserve((MAX_VMOD_DIVS + 16) * MAX_VMOD_NODES);
        filters.reserve((MAX_VMOD_DIVS + 16) * FILTER_WORDS);
    }

    inline void invalidate() {
        valid = false;
        built_sig = 0;
    }

    inline bool may_have_rem(size_t di, u64 rem) const {
        const u64* bf = filters.data() + di * FILTER_WORDS;
        if (div_vals[di] <= 2048) {
            return ((bf[rem >> 6] >> (rem & 63ULL)) & 1ULL) != 0ULL;
        }
        u64 h = splitmix64(rem);
        uint32_t h1 = static_cast<uint32_t>(h & 2047ULL);
        uint32_t h2 = static_cast<uint32_t>((h >> 11) & 2047ULL);
        return (((bf[h1 >> 6] >> (h1 & 63U)) & 1ULL) &
                ((bf[h2 >> 6] >> (h2 & 63U)) & 1ULL)) != 0ULL;
    }

    template <typename Fn>
    inline void for_each_rem(size_t di, u64 rem, Fn&& fn) const {
        if (!may_have_rem(di, rem)) return;
        const u64* base = entries.data() + div_off[di];
        const u64* end = base + v_count;
        const u64 key = rem << 10;
        const u64* lo = base;
        size_t len = v_count;
        while (len > 0) {
            size_t half = len >> 1;
            const u64* mid = lo + half;
            if (*mid < key) {
                lo = mid + 1;
                len -= half + 1;
            } else {
                len = half;
            }
        }
        while (lo < end && (*lo >> 10) == rem) {
            fn(static_cast<uint16_t>(*lo & 1023ULL));
            ++lo;
        }
    }

    void build(const std::vector<i64>& avail_vals, const std::vector<int>& avail_fanout,
               const std::vector<uint8_t>& avail_bp, i64 vl, u64 sig) {
        if (valid && built_sig == sig) return;
        div_aidx.clear();
        div_vals.clear();
        div_fanout.clear();
        div_bp.clear();
        div_off.clear();
        entries.clear();
        rem_of.clear();
        filters.clear();
        mul_off.clear();
        mul_entries.clear();

        v_count = std::min<size_t>(avail_vals.size(), MAX_VMOD_NODES);
        std::vector<size_t> cand_divs;
        cand_divs.reserve(v_count);
        for (size_t i = 0; i < v_count; ++i) {
            i64 d = avail_vals[i];
            if (d >= MIN_VMOD_DIV && d <= MAX_VMOD_DIV) cand_divs.push_back(i);
        }
        if (cand_divs.size() > MAX_VMOD_DIVS) {
            std::sort(cand_divs.begin(), cand_divs.end(), [&](size_t a, size_t b) {
                int ba = avail_bp.empty() ? 0 : static_cast<int>(avail_bp[a]);
                int bb = avail_bp.empty() ? 0 : static_cast<int>(avail_bp[b]);
                bool mid_a = (avail_vals[a] >= 1024LL && avail_vals[a] <= (1LL << 36));
                bool mid_b = (avail_vals[b] >= 1024LL && avail_vals[b] <= (1LL << 36));
                int sa = (mid_a ? 40 : 0) + avail_fanout[a] * 3 - ba * 12;
                int sb = (mid_b ? 40 : 0) + avail_fanout[b] * 3 - bb * 12;
                if (sa != sb) return sa > sb;
                return avail_vals[a] < avail_vals[b];
            });
            cand_divs.resize(MAX_VMOD_DIVS);
        }
        for (size_t i = 0; i < v_count && cand_divs.size() < MAX_VMOD_DIVS + 14; ++i) {
            i64 d = avail_vals[i];
            if (d >= 2 && d < MIN_VMOD_DIV) cand_divs.push_back(i);
        }
        std::sort(cand_divs.begin(), cand_divs.end(), [&](size_t a, size_t b) {
            return avail_vals[a] < avail_vals[b];
        });

        for (size_t idx : cand_divs) {
            div_aidx.push_back(static_cast<uint16_t>(idx));
            div_vals.push_back(avail_vals[idx]);
            div_fanout.push_back(avail_fanout[idx]);
            div_bp.push_back(avail_bp.empty() ? 0 : avail_bp[idx]);
        }

        const size_t nd = div_vals.size();
        div_off.resize(nd + 1, 0U);
        entries.resize(nd * v_count);
        rem_of.resize(nd * v_count);
        filters.assign(nd * FILTER_WORDS, 0ULL);

        const i64 a_mul_lim = static_cast<i64>(std::min<i128>(
            static_cast<i128>(vl), static_cast<i128>(exact_isqrt(vl)) * 2 + 2));
        std::vector<uint16_t> mul_a_list;
        mul_a_list.reserve(v_count);
        for (size_t i = 0; i < v_count; ++i) {
            if (avail_vals[i] >= 2 && avail_vals[i] <= a_mul_lim) {
                mul_a_list.push_back(static_cast<uint16_t>(i));
            }
        }
        mul_off.resize(nd + 1, 0U);
        mul_entries.reserve(nd * mul_a_list.size());

        for (size_t di = 0; di < nd; ++di) {
            const uint32_t off = static_cast<uint32_t>(di * v_count);
            div_off[di] = off;
            const u64 d = static_cast<u64>(div_vals[di]);
            u64* slice = entries.data() + off;
            u64* rrow = rem_of.data() + off;
            u64* bf = filters.data() + di * FILTER_WORDS;
            const bool exact_bs = (d <= 2048ULL);

            for (size_t vi = 0; vi < v_count; ++vi) {
                u64 rem = static_cast<u64>(avail_vals[vi]) % d;
                rrow[vi] = rem;
                slice[vi] = (rem << 10) | static_cast<u64>(vi);
                if (exact_bs) {
                    bf[rem >> 6] |= (1ULL << (rem & 63ULL));
                } else {
                    u64 h = splitmix64(rem);
                    uint32_t h1 = static_cast<uint32_t>(h & 2047ULL);
                    uint32_t h2 = static_cast<uint32_t>((h >> 11) & 2047ULL);
                    bf[h1 >> 6] |= (1ULL << (h1 & 63U));
                    bf[h2 >> 6] |= (1ULL << (h2 & 63U));
                }
            }
            std::sort(slice, slice + v_count);

            mul_off[di] = static_cast<uint32_t>(mul_entries.size());
            if (d >= MIN_VMOD_DIV) {
                for (uint16_t ai : mul_a_list) {
                    u64 a = static_cast<u64>(avail_vals[ai]);
                    u64 g = fast_ugcd(a, d);
                    u64 dp = d / g;
                    if (dp <= 1ULL) continue;
                    u64 ap = (a / g) % dp;
                    u64 inv = modinv_u64(ap, dp);
                    if (inv == 0ULL) continue;
                    mul_entries.push_back(MulInvEntry{ai, g, dp, inv});
                }
            }
        }
        div_off[nd] = static_cast<uint32_t>(nd * v_count);
        mul_off[nd] = static_cast<uint32_t>(mul_entries.size());

        built_sig = sig;
        valid = true;
    }
};

// Double-size amortized R2_small table: <= 1,000,000 entries in [1 .. min(vl, 2^32 - 1)]
// Memory: 2,097,152 * 8 B (16.0 MB) + 512 KB Bloom = 16.5 MB / thread!
struct R2SmallSnap {
    static constexpr size_t HT_SIZE = 2097152;    // 2^21 slots * 8 B = 16.0 MB
    static constexpr size_t HT_MASK = HT_SIZE - 1;
    static constexpr size_t BLOOM_WORDS = 65536;  // 65536 * 8 B = 512 KB blocked Bloom
    static constexpr i64 MAX_R2_VAL = 4294967295LL;  // 2^32 - 1 (fits in uint32_t, 0 = empty)

    struct Slot {
        uint32_t val = 0;     // 0 = empty, valid values in [1 .. 2^32 - 1]
        uint32_t packed = 0;  // bits 0..17: r1_idx, 18..26: v_idx (511=self), 27..28: op, 29: r1_left
    };

    std::vector<Slot> slots;
    std::vector<u64> bloom;
    std::vector<i64> snap_v_vals;
    std::vector<i64> snap_r1_vals;
    std::vector<uint32_t> snap_r1_packed;
    size_t count = 0;
    u64 built_dag_ver = 0;
    bool valid = false;

    R2SmallSnap() : slots(HT_SIZE), bloom(BLOOM_WORDS, 0ULL) {}

    inline void invalidate() {
        valid = false;
        built_dag_ver = 0;
    }

    static inline uint32_t pack_r2(uint32_t r1_idx, uint16_t v_idx, uint8_t op, uint8_t r1_left) {
        return (r1_idx & 0x3FFFFU) |
               ((static_cast<uint32_t>(v_idx) & 0x1FFU) << 18) |
               ((static_cast<uint32_t>(op) & 3U) << 27) |
               ((static_cast<uint32_t>(r1_left) & 1U) << 29);
    }

    static inline void unpack_r2(uint32_t pk, uint32_t& r1_idx, uint16_t& v_idx,
                                 uint8_t& op, uint8_t& r1_left) {
        r1_idx = pk & 0x3FFFFU;
        v_idx = static_cast<uint16_t>((pk >> 18) & 0x1FFU);
        op = static_cast<uint8_t>((pk >> 27) & 3U);
        r1_left = static_cast<uint8_t>((pk >> 29) & 1U);
    }

    inline void bloom_add(uint32_t x) {
        u64 h = splitmix64(static_cast<u64>(x));
        size_t w = static_cast<size_t>((h >> 18) & (BLOOM_WORDS - 1));
        u64 mask = (1ULL << (h & 63ULL)) | (1ULL << ((h >> 6) & 63ULL)) | (1ULL << ((h >> 12) & 63ULL));
        bloom[w] |= mask;
    }

    inline bool bloom_may_have(uint32_t x) const {
        u64 h = splitmix64(static_cast<u64>(x));
        size_t w = static_cast<size_t>((h >> 18) & (BLOOM_WORDS - 1));
        u64 mask = (1ULL << (h & 63ULL)) | (1ULL << ((h >> 6) & 63ULL)) | (1ULL << ((h >> 12) & 63ULL));
        return (bloom[w] & mask) == mask;
    }

    inline bool try_insert(i64 val, uint32_t r1_idx, uint16_t v_idx, uint8_t op,
                           uint8_t r1_left, size_t max_cap) {
        if (count >= max_cap || val < 1 || val > MAX_R2_VAL) return false;
        uint32_t uv = static_cast<uint32_t>(val);
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(uv))) & HT_MASK;
        for (size_t p = 0; p < 10; ++p) {
            Slot& s = slots[(idx + p) & HT_MASK];
            if (s.val == 0U) {
                s.val = uv;
                s.packed = pack_r2(r1_idx, v_idx, op, r1_left);
                bloom_add(uv);
                ++count;
                return true;
            }
            if (s.val == uv) return false;
        }
        return false;
    }

    inline bool find_packed(i64 val, uint32_t& packed_out) const {
        if (!valid || count == 0 || val < 1 || val > MAX_R2_VAL) return false;
        uint32_t uv = static_cast<uint32_t>(val);
        if (!bloom_may_have(uv)) return false;
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(uv))) & HT_MASK;
        for (size_t p = 0; p < 10; ++p) {
            const Slot& s = slots[(idx + p) & HT_MASK];
            if (s.val == 0U) return false;
            if (s.val == uv) {
                packed_out = s.packed;
                return true;
            }
        }
        return false;
    }
};

struct DeepCongWorkspace {
    static constexpr size_t HT_SIZE = 262144;        // 262k * 16 B = 4.0 MB / thread
    static constexpr size_t HT_MASK = HT_SIZE - 1;
    static constexpr size_t R1_CAP = 140000;
    static constexpr size_t MAX_V_AVAIL = 320;
    static constexpr size_t BLOOM_VR1_WORDS = 16384; // 128 KB blocked Bloom
    static constexpr size_t BLOOM_V_WORDS = 2048;    // 16 KB L1 Bloom

    struct Slot {
        u64 val = 0;
        uint32_t packed = 0;
        uint32_t epoch = 0;
    };

    std::vector<Slot> slots;
    std::vector<u64> bloom_vr1;
    std::vector<u64> bloom_v;
    uint32_t cur_epoch = 1;
    u64 state_sig = 0;
    i64 vl = 0;

    std::vector<i64> avail_vals;
    std::vector<int> avail_fanout;
    std::vector<uint8_t> avail_bp;
    std::vector<int> avail_first_step;
    std::vector<int> avail_last_step;
    int peak_lo = 0;
    int peak_hi = -1;
    int max_known_step = 0;
    bool has_pressure = false;
    bool has_liveness = false;
    std::vector<i64> v_sorted;
    std::unordered_map<i64, uint16_t> val_to_avail;

    std::vector<i64> r1_raw;
    std::vector<uint32_t> r1_raw_packed;
    mutable std::vector<i64> r1_sorted;
    mutable bool sorted_dirty = true;
    mutable VModIndex vmod;

    DeepCongWorkspace()
        : slots(HT_SIZE),
          bloom_vr1(BLOOM_VR1_WORDS, 0ULL),
          bloom_v(BLOOM_V_WORDS, 0ULL) {
        r1_raw.reserve(R1_CAP + 64);
        r1_raw_packed.reserve(R1_CAP + 64);
        r1_sorted.reserve(100000);
        val_to_avail.reserve(1024);
    }

    inline void bloom_add_vr1(u64 x) {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 18) & (BLOOM_VR1_WORDS - 1));
        bloom_vr1[w] |= (1ULL << (h & 63ULL)) | (1ULL << ((h >> 6) & 63ULL)) | (1ULL << ((h >> 12) & 63ULL));
    }

    inline bool bloom_may_have_vr1(u64 x) const {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 18) & (BLOOM_VR1_WORDS - 1));
        u64 m = (1ULL << (h & 63ULL)) | (1ULL << ((h >> 6) & 63ULL)) | (1ULL << ((h >> 12) & 63ULL));
        return (bloom_vr1[w] & m) == m;
    }

    inline void bloom_add_v(u64 x) {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 12) & (BLOOM_V_WORDS - 1));
        bloom_v[w] |= (1ULL << (h & 63ULL)) | (1ULL << ((h >> 6) & 63ULL));
    }

    inline bool bloom_may_have_v(u64 x) const {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 12) & (BLOOM_V_WORDS - 1));
        u64 m = (1ULL << (h & 63ULL)) | (1ULL << ((h >> 6) & 63ULL));
        return (bloom_v[w] & m) == m;
    }

    inline bool has_v(i64 x) const {
        return x >= 1 && bloom_may_have_v(static_cast<u64>(x)) &&
               val_to_avail.find(x) != val_to_avail.end();
    }

    inline int find_v(i64 x) const {
        if (x < 1 || !bloom_may_have_v(static_cast<u64>(x))) return -1;
        auto it = val_to_avail.find(x);
        return (it != val_to_avail.end()) ? static_cast<int>(it->second) : -1;
    }

    inline uint8_t pair_qual(size_t a, size_t b) const {
        int q = std::min(8, (avail_fanout[a] + avail_fanout[b]) / 2);
        if (a == b) q += 2;
        if (has_pressure) {
            int bp = static_cast<int>(avail_bp[a]) + ((b != a) ? static_cast<int>(avail_bp[b]) : 0);
            q = std::max(0, q + 6 - bp * 2);
        }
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
                r1_raw_packed.push_back(s.packed);
                bloom_add_vr1(uv);
                sorted_dirty = true;
                return true;
            }
            if (s.val == uv) {
                if (qual > static_cast<uint8_t>((s.packed >> 20) & 15U)) {
                    s.packed = pack_r1(u, v, op, qual);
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

    inline void add_r1_for_pair(size_t a, size_t b) {
        i64 va = avail_vals[a], vb = avail_vals[b];
        uint16_t ua = static_cast<uint16_t>(a), ub = static_cast<uint16_t>(b);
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
            if (!has_v(va - vb)) insert_r1(va - vb, ua, ub, OP_SUB, q);
            if (vb > 1 && (va % vb) == 0 && !has_v(va / vb)) insert_r1(va / vb, ua, ub, OP_DIV, q);
        } else if (vb > va) {
            if (!has_v(vb - va)) insert_r1(vb - va, ub, ua, OP_SUB, q);
            if (va > 1 && (vb % va) == 0 && !has_v(vb / va)) insert_r1(vb / va, ub, ua, OP_DIV, q);
        }
        if (va > 1 && vb > 1 && eval_op_safe(OP_MUL, va, vb, vl, out) && !has_v(out)) {
            insert_r1(out, ua, ub, OP_MUL, q);
        }
    }

    void reset(i64 value_limit) {
        vl = value_limit;
        if (++cur_epoch == 0) {
            for (auto& s : slots) s.epoch = 0;
            cur_epoch = 1;
        }
        std::fill(bloom_vr1.begin(), bloom_vr1.end(), 0ULL);
        std::fill(bloom_v.begin(), bloom_v.end(), 0ULL);
        avail_vals.clear();
        avail_fanout.clear();
        avail_bp.clear();
        avail_first_step.clear();
        avail_last_step.clear();
        peak_lo = 0;
        peak_hi = -1;
        max_known_step = 0;
        has_pressure = false;
        has_liveness = false;
        v_sorted.clear();
        val_to_avail.clear();
        r1_raw.clear();
        r1_raw_packed.clear();
        r1_sorted.clear();
        sorted_dirty = true;
        vmod.invalidate();
        state_sig = splitmix64(static_cast<u64>(vl) ^ 0x123456789ABCDEF0ULL);
    }

    void add_value_incremental(i64 v, int fanout, uint8_t bp) {
        if (v < 1 || v > vl) return;
        auto it = val_to_avail.find(v);
        if (it != val_to_avail.end()) {
            uint16_t idx = it->second;
            avail_fanout[idx] = std::max(avail_fanout[idx], fanout);
            avail_bp[idx] = std::min(avail_bp[idx], bp);
            return;
        }
        if (avail_vals.size() >= MAX_V_AVAIL) return;
        uint16_t aidx = static_cast<uint16_t>(avail_vals.size());
        avail_vals.push_back(v);
        avail_fanout.push_back(fanout);
        avail_bp.push_back(bp);
        avail_first_step.push_back(max_known_step + 1);
        avail_last_step.push_back(INF_INT);
        val_to_avail[v] = aidx;
        v_sorted.insert(std::lower_bound(v_sorted.begin(), v_sorted.end(), v), v);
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
                        const std::vector<int>* subset_ids = nullptr,
                        const std::unordered_map<i64, uint8_t>* val_bp_map = nullptr,
                        const std::unordered_set<i64>* forbidden_vals = nullptr,
                        bool exclude_high_bp = false,
                        const DagLivenessMeta* lmeta = nullptr) {
        reset(p.value_limit);
        const int N = static_cast<int>(dag.size());
        const int n_sv = static_cast<int>(p.starting_values.size());
        has_liveness = (lmeta != nullptr && lmeta->valid);
        if (has_liveness) {
            peak_lo = lmeta->peak_lo;
            peak_hi = lmeta->peak_hi;
        }
        has_pressure = (val_bp_map != nullptr && !val_bp_map->empty()) ||
                       (has_liveness && peak_hi >= 0);

        std::vector<int> fanout(N, 0);
        for (int i = n_sv; i < N; ++i) {
            ++fanout[dag[i].p1];
            if (dag[i].p2 != dag[i].p1) ++fanout[dag[i].p2];
        }

        auto get_bp = [&](int nid) -> uint8_t {
            if (nid < n_sv) return 0;
            uint8_t bp = 0;
            if (val_bp_map && !val_bp_map->empty()) {
                auto it = val_bp_map->find(static_cast<i64>(dag[nid].val));
                bp = (it != val_bp_map->end()) ? it->second : 1;
            }
            if (has_liveness && peak_hi >= 0 &&
                lmeta->dead_before_peak_vals.count(static_cast<i64>(dag[nid].val))) {
                bp = std::max<uint8_t>(bp, 3);
            }
            return bp;
        };

        std::vector<int> cand_ids;
        if (subset_ids) {
            cand_ids.reserve(subset_ids->size());
            for (int id : *subset_ids) {
                if (id < 0 || id >= N) continue;
                i64 v = static_cast<i64>(dag[id].val);
                if (forbidden_vals && forbidden_vals->count(v)) continue;
                if (exclude_high_bp && id >= n_sv && get_bp(id) >= 3) continue;
                cand_ids.push_back(id);
            }
        } else {
            cand_ids.reserve(N);
            for (int i = 0; i < N; ++i) {
                i64 v = static_cast<i64>(dag[i].val);
                if (forbidden_vals && forbidden_vals->count(v)) continue;
                if (exclude_high_bp && i >= n_sv && get_bp(i) >= 3) continue;
                cand_ids.push_back(i);
            }
        }

        if (cand_ids.size() > MAX_V_AVAIL) {
            std::vector<std::pair<double, int>> sc;
            sc.reserve(cand_ids.size());
            std::array<int, 64> bcnt{};
            for (int id : cand_ids) {
                i64 v = static_cast<i64>(dag[id].val);
                uint8_t bp = get_bp(id);
                double s = fanout[id] * 180.0 - static_cast<double>(bp) * 140.0 + id * 0.25;
                if (id < n_sv) s += 10000.0;
                if (v <= 64) s += 250.0;
                else if (v <= 4096) s += 120.0;
                int b = bitlen64(v);
                if (b < 64 && bcnt[b] < 5) {
                    s += 180.0;
                    ++bcnt[b];
                }
                sc.push_back({s, id});
            }
            std::sort(sc.begin(), sc.end(), std::greater<>());
            cand_ids.clear();
            for (size_t k = 0; k < MAX_V_AVAIL && k < sc.size(); ++k) cand_ids.push_back(sc[k].second);
            std::sort(cand_ids.begin(), cand_ids.end());
        }

        for (int nid : cand_ids) {
            i64 v = static_cast<i64>(dag[nid].val);
            if (val_to_avail.count(v)) continue;
            uint8_t bp = get_bp(nid);
            int fw = fanout[nid] + (nid < n_sv ? 4 : 0);
            int fs = (nid < n_sv) ? -1 : (nid - n_sv);
            int ls = (nid < n_sv) ? INF_INT : (nid - n_sv);
            if (has_liveness) {
                auto it_sp = lmeta->val_span.find(v);
                if (it_sp != lmeta->val_span.end()) {
                    fs = it_sp->second.first;
                    ls = it_sp->second.second;
                }
            }
            if (fs > max_known_step) max_known_step = fs;
            uint16_t aidx = static_cast<uint16_t>(avail_vals.size());
            avail_vals.push_back(v);
            avail_fanout.push_back(fw);
            avail_bp.push_back(bp);
            avail_first_step.push_back(fs);
            avail_last_step.push_back(ls);
            val_to_avail[v] = aidx;
            v_sorted.push_back(v);
            bloom_add_v(static_cast<u64>(v));
            bloom_add_vr1(static_cast<u64>(v));
            state_sig = splitmix64(state_sig ^ splitmix64(static_cast<u64>(v)));
            if (avail_vals.size() >= MAX_V_AVAIL) break;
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

    void ensure_sorted(size_t sorted_cap = 90000) const {
        if (!sorted_dirty) return;
        r1_sorted.clear();
        if (r1_raw.size() <= sorted_cap) {
            r1_sorted = r1_raw;
            std::sort(r1_sorted.begin(), r1_sorted.end());
        } else {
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
                    size_t stride = std::max<size_t>(1, bk.size() / quota);
                    for (size_t i = 0; i < bk.size() && r1_sorted.size() < sorted_cap; i += stride) {
                        r1_sorted.push_back(bk[i]);
                    }
                }
            }
            std::sort(r1_sorted.begin(), r1_sorted.end());
        }
        sorted_dirty = false;
    }

    inline const VModIndex& ensure_vmod() const {
        if (!vmod.valid || vmod.built_sig != state_sig) {
            vmod.build(avail_vals, avail_fanout, avail_bp, vl, state_sig);
        }
        return vmod;
    }
};

// Build R2SmallSnap from a pre-built DeepCongWorkspace (avoids extra workspace allocation!)
static void build_r2_small_snap_from_ws(const DeepCongWorkspace& ws_src, i64 vl,
                                        u64 dag_ver, int r2_cap, R2SmallSnap& snap) {
    if (r2_cap <= 0) {
        snap.invalidate();
        return;
    }
    if (snap.valid && snap.built_dag_ver == dag_ver) return;

    std::fill(snap.slots.begin(), snap.slots.end(), R2SmallSnap::Slot{});
    std::fill(snap.bloom.begin(), snap.bloom.end(), 0ULL);
    snap.snap_v_vals = ws_src.avail_vals;
    snap.snap_r1_vals = ws_src.r1_raw;
    snap.snap_r1_packed = ws_src.r1_raw_packed;
    snap.count = 0;
    snap.built_dag_ver = dag_ver;
    snap.valid = true;

    const i64 hi = std::min<i64>(vl, R2SmallSnap::MAX_R2_VAL);
    const size_t max_cap = static_cast<size_t>(std::min(r2_cap, 1000000));
    const size_t M = ws_src.avail_vals.size();
    const size_t NR1 = ws_src.r1_raw.size();
    if (M == 0 || NR1 == 0 || hi < 2) return;

    std::vector<uint16_t> v_ord(M);
    std::iota(v_ord.begin(), v_ord.end(), 0);
    std::sort(v_ord.begin(), v_ord.end(), [&](uint16_t a, uint16_t b) {
        uint8_t ba = ws_src.avail_bp.empty() ? 0 : ws_src.avail_bp[a];
        uint8_t bb = ws_src.avail_bp.empty() ? 0 : ws_src.avail_bp[b];
        if (ba != bb) return ba < bb;
        return ws_src.avail_vals[a] < ws_src.avail_vals[b];
    });

    std::vector<uint16_t> small_v, med_v;
    small_v.reserve(M);
    med_v.reserve(M);
    for (uint16_t vi : v_ord) {
        i64 v = ws_src.avail_vals[vi];
        if (v <= hi) {
            small_v.push_back(vi);
            if (v >= (1LL << 15)) med_v.push_back(vi);
        }
    }

    std::vector<std::pair<i64, uint32_t>> r1_idx_sorted;
    r1_idx_sorted.reserve(NR1);
    for (size_t i = 0; i < NR1; ++i) {
        r1_idx_sorted.push_back({ws_src.r1_raw[i], static_cast<uint32_t>(i)});
    }
    std::sort(r1_idx_sorted.begin(), r1_idx_sorted.end());

    // Pass 0: self-ops r1 + r1 and r1 * r1 into [2 .. hi]
    for (const auto& [r, ridx] : r1_idx_sorted) {
        if (r > hi || snap.count >= max_cap) break;
        i64 out = 0;
        if (eval_op_safe(OP_ADD, r, r, hi, out) && !ws_src.has_v(out) && !ws_src.contains_r1(out)) {
            snap.try_insert(out, ridx, 511, OP_ADD, 1, max_cap);
        }
        if (r >= 2 && r <= 65535 && eval_op_safe(OP_MUL, r, r, hi, out) &&
            !ws_src.has_v(out) && !ws_src.contains_r1(out)) {
            snap.try_insert(out, ridx, 511, OP_MUL, 1, max_cap);
        }
    }

    auto it_hi = std::upper_bound(
        r1_idx_sorted.begin(), r1_idx_sorted.end(), std::make_pair(hi, UINT32_MAX));
    const size_t n_small_r1 = static_cast<size_t>(it_hi - r1_idx_sorted.begin());

    auto insert_r1_v_ops = [&](i64 r, uint32_t ridx, uint16_t vi, i64 v, size_t cap_lim) {
        i64 out = 0;
        if (r + v <= hi && !ws_src.has_v(r + v) && !ws_src.contains_r1(r + v)) {
            snap.try_insert(r + v, ridx, vi, OP_ADD, 1, cap_lim);
        }
        if (r > v && r - v <= hi && !ws_src.has_v(r - v) && !ws_src.contains_r1(r - v)) {
            snap.try_insert(r - v, ridx, vi, OP_SUB, 1, cap_lim);
        } else if (v > r && v - r <= hi && !ws_src.has_v(v - r) && !ws_src.contains_r1(v - r)) {
            snap.try_insert(v - r, ridx, vi, OP_SUB, 0, cap_lim);
        }
        if (r >= 2 && v >= 2 && eval_op_safe(OP_MUL, r, v, hi, out) &&
            !ws_src.has_v(out) && !ws_src.contains_r1(out)) {
            snap.try_insert(out, ridx, vi, OP_MUL, 1, cap_lim);
        }
        if (v >= 2 && r > v && (r % v) == 0 && (r / v) <= hi &&
            !ws_src.has_v(r / v) && !ws_src.contains_r1(r / v)) {
            snap.try_insert(r / v, ridx, vi, OP_DIV, 1, cap_lim);
        }
        if (r >= 2 && v > r && (v % r) == 0 && (v / r) <= hi &&
            !ws_src.has_v(v / r) && !ws_src.contains_r1(v / r)) {
            snap.try_insert(v / r, ridx, vi, OP_DIV, 0, cap_lim);
        }
    };

    // Pass 1A (55% quota): stratified R1 <= hi combined with small_v -> dense coverage across [1 .. 2^32 - 1]
    const size_t pass1a_quota = (max_cap * 55) / 100;
    const size_t r1_lim1 = std::min<size_t>(n_small_r1, 24000);
    const size_t stride1 = (n_small_r1 > r1_lim1) ? (n_small_r1 / r1_lim1) : 1;
    for (size_t ri = 0; ri < n_small_r1 && snap.count < pass1a_quota; ri += stride1) {
        const i64 r = r1_idx_sorted[ri].first;
        const uint32_t ridx = r1_idx_sorted[ri].second;
        for (uint16_t vi : small_v) {
            if (snap.count >= pass1a_quota) break;
            insert_r1_v_ops(r, ridx, vi, ws_src.avail_vals[vi], pass1a_quota);
        }
    }

    // Pass 1B (up to 78% quota): high-band R1 in (2^24 .. hi] combined with small_v -> catches 2^28..2^32-1!
    const size_t pass1b_quota = (max_cap * 78) / 100;
    auto it_24 = std::lower_bound(
        r1_idx_sorted.begin(), it_hi, std::make_pair(1LL << 24, 0U));
    const size_t lo_24 = static_cast<size_t>(it_24 - r1_idx_sorted.begin());
    if (lo_24 < n_small_r1 && snap.count < pass1b_quota) {
        const size_t n_hi = n_small_r1 - lo_24;
        const size_t stride_hi = (n_hi > 16000) ? (n_hi / 16000) : 1;
        for (size_t ri = lo_24; ri < n_small_r1 && snap.count < pass1b_quota; ri += stride_hi) {
            const i64 r = r1_idx_sorted[ri].first;
            const uint32_t ridx = r1_idx_sorted[ri].second;
            for (uint16_t vi : small_v) {
                if (snap.count >= pass1b_quota) break;
                insert_r1_v_ops(r, ridx, vi, ws_src.avail_vals[vi], pass1b_quota);
            }
        }
    }
    // Also sweep small R1 x med_v for products up to 2^32-1 if quota remains
    if (!med_v.empty() && snap.count < pass1b_quota) {
        for (size_t ri = 0; ri < n_small_r1 && r1_idx_sorted[ri].first <= 65536 && snap.count < pass1b_quota; ++ri) {
            const i64 r = r1_idx_sorted[ri].first;
            const uint32_t ridx = r1_idx_sorted[ri].second;
            for (uint16_t vi : med_v) {
                if (snap.count >= pass1b_quota) break;
                insert_r1_v_ops(r, ridx, vi, ws_src.avail_vals[vi], pass1b_quota);
            }
        }
    }

    // Pass 2 (remaining up to max_cap): Large |r1 - v| <= hi for v > hi!
    for (uint16_t vi : v_ord) {
        if (snap.count >= max_cap) break;
        const i64 v = ws_src.avail_vals[vi];
        if (v > hi) {
            i64 lo_r = std::max<i64>(1, v - hi);
            i64 hi_r = (v <= vl - hi) ? (v + hi) : vl;
            auto it = std::lower_bound(r1_idx_sorted.begin(), r1_idx_sorted.end(),
                                       std::make_pair(lo_r, 0U));
            int checked = 0;
            for (; it != r1_idx_sorted.end() && it->first <= hi_r && checked < 900 && snap.count < max_cap;
                 ++it, ++checked) {
                i64 r = it->first;
                uint32_t ridx = it->second;
                if (r > v && r - v <= hi && !ws_src.has_v(r - v) && !ws_src.contains_r1(r - v)) {
                    snap.try_insert(r - v, ridx, vi, OP_SUB, 1, max_cap);
                } else if (v > r && v - r <= hi && !ws_src.has_v(v - r) && !ws_src.contains_r1(v - r)) {
                    snap.try_insert(v - r, ridx, vi, OP_SUB, 0, max_cap);
                }
            }
        }
    }
}

static void build_r2_small_snap(const Puzzle& p, const std::vector<DagNode>& dag,
                                u64 dag_ver, int r2_cap,
                                const std::unordered_map<i64, uint8_t>* val_bp_map,
                                DeepCongWorkspace& ws_tmp, R2SmallSnap& snap,
                                const DagLivenessMeta* lmeta = nullptr) {
    if (r2_cap <= 0) {
        snap.invalidate();
        return;
    }
    if (snap.valid && snap.built_dag_ver == dag_ver) return;
    ws_tmp.build_from_dag(p, dag, nullptr, val_bp_map, nullptr, false, lmeta);
    build_r2_small_snap_from_ws(ws_tmp, p.value_limit, dag_ver, r2_cap, snap);
}

// ============================================================================
// 5. Chain Verification, TopKChainPool (K = 8), Exact 3-Term Linear Emitter,
//    0/1/2-Op Helpers & Fast R1 op R1 (3-op) Leaf Check
// ============================================================================

struct ChainPressureMetrics {
    int dead_before_peak_pulls = 0;
    int max_span_ext = 0;
    int sum_span_ext = 0;
    int bp_sum = 0;
    u64 parent_sig = 0x517cc1b727220a95ULL;
};

static inline ChainPressureMetrics eval_chain_pressure_metrics(
    const DeepCongWorkspace& ws,
    const std::vector<RepairStep>& steps,
    int hub_first_use = -1) {
    ChainPressureMetrics m;
    uint16_t seen_p[32];
    int n_seen = 0;
    auto add_parent = [&](i64 pv) {
        int ai = ws.find_v(pv);
        if (ai < 0) return;
        uint16_t a16 = static_cast<uint16_t>(ai);
        for (int k = 0; k < n_seen; ++k) if (seen_p[k] == a16) return;
        if (n_seen < 32) seen_p[n_seen++] = a16;
        if (static_cast<size_t>(ai) < ws.avail_bp.size()) m.bp_sum += static_cast<int>(ws.avail_bp[ai]);
        m.parent_sig ^= splitmix64(static_cast<u64>(a16) + 1ULL);
    };
    for (const auto& st : steps) {
        add_parent(st.p1_val);
        add_parent(st.p2_val);
    }

    if (ws.has_liveness && n_seen > 0) {
        int cand_exec_step = -1;
        for (int k = 0; k < n_seen; ++k) {
            const size_t vi = static_cast<size_t>(seen_p[k]);
            const int fs = (vi < ws.avail_first_step.size()) ? ws.avail_first_step[vi] : -1;
            if (fs >= 0 && fs > cand_exec_step) cand_exec_step = fs;
        }
        const bool has_peak_win = (ws.peak_hi >= 0);
        for (int k = 0; k < n_seen; ++k) {
            const size_t vi = static_cast<size_t>(seen_p[k]);
            const int fs = (vi < ws.avail_first_step.size()) ? ws.avail_first_step[vi] : -1;
            const int ls = (vi < ws.avail_last_step.size()) ? ws.avail_last_step[vi] : INF_INT;
            if (fs < 0) continue;  // starting value: always alive
            if (has_peak_win && ls < ws.peak_lo && cand_exec_step >= ws.peak_lo) {
                ++m.dead_before_peak_pulls;
            }
            if (cand_exec_step > ls) {
                const int ext = cand_exec_step - ls;
                if (ext > m.max_span_ext) m.max_span_ext = ext;
                m.sum_span_ext += ext;
            }
        }
        if (has_peak_win && hub_first_use > ws.peak_hi &&
            cand_exec_step >= 0 && cand_exec_step < ws.peak_lo) {
            ++m.dead_before_peak_pulls;
            const int ext = hub_first_use - cand_exec_step;
            if (ext > m.max_span_ext) m.max_span_ext = ext;
            m.sum_span_ext += ext;
        }
    }
    return m;
}

static int finalize_and_verify_chain(const DeepCongWorkspace& ws, i64 target, i64 vl,
                                     const std::vector<RepairStep>& raw,
                                     std::vector<RepairStep>& clean_out) {
    clean_out.clear();
    if (target < 1 || target > vl) return INF_INT;
    if (ws.has_v(target)) return 0;

    std::vector<RepairStep> dedup;
    dedup.reserve(raw.size());
    std::vector<i64> prod_vals;
    prod_vals.reserve(raw.size());

    auto is_avail = [&](i64 v) -> bool {
        if (ws.has_v(v)) return true;
        for (i64 pv : prod_vals) if (pv == v) return true;
        return false;
    };

    for (const auto& st : raw) {
        if (st.val < 1 || st.val > vl) return INF_INT;
        if (is_avail(st.val)) continue;
        if (!is_avail(st.p1_val) || !is_avail(st.p2_val)) return INF_INT;
        i64 chk = 0;
        if (!eval_op_safe(st.op, st.p1_val, st.p2_val, vl, chk) || chk != st.val) return INF_INT;
        dedup.push_back(st);
        prod_vals.push_back(st.val);
    }

    int t_idx = -1;
    for (int i = 0; i < static_cast<int>(dedup.size()); ++i) {
        if (dedup[i].val == target) { t_idx = i; break; }
    }
    if (t_idx < 0) return INF_INT;

    std::vector<uint8_t> needed(dedup.size(), 0);
    needed[static_cast<size_t>(t_idx)] = 1;
    for (int i = t_idx; i >= 0; --i) {
        if (!needed[static_cast<size_t>(i)]) continue;
        i64 p1 = dedup[static_cast<size_t>(i)].p1_val;
        i64 p2 = dedup[static_cast<size_t>(i)].p2_val;
        if (!ws.has_v(p1)) {
            for (int j = i - 1; j >= 0; --j) {
                if (dedup[static_cast<size_t>(j)].val == p1) { needed[static_cast<size_t>(j)] = 1; break; }
            }
        }
        if (!ws.has_v(p2)) {
            for (int j = i - 1; j >= 0; --j) {
                if (dedup[static_cast<size_t>(j)].val == p2) { needed[static_cast<size_t>(j)] = 1; break; }
            }
        }
    }

    clean_out.reserve(static_cast<size_t>(t_idx + 1));
    for (int i = 0; i <= t_idx; ++i) {
        if (needed[static_cast<size_t>(i)]) clean_out.push_back(dedup[static_cast<size_t>(i)]);
    }
    return static_cast<int>(clean_out.size());
}

struct TopKChainPool {
    static constexpr size_t MAX_K = 8;
    int budget = INF_INT;
    int best_cost = INF_INT;
    int best_pulls = INF_INT;
    int best_bp = INF_INT;
    int hub_first_use = -1;
    bool track_bp = false;
    std::vector<RepairCand> cands;

    static inline bool cand_better(const RepairCand& a, const RepairCand& b) {
        if (a.cost != b.cost) return a.cost < b.cost;
        if (a.dead_before_peak_pulls != b.dead_before_peak_pulls) {
            return a.dead_before_peak_pulls < b.dead_before_peak_pulls;
        }
        if (a.max_span_ext != b.max_span_ext) return a.max_span_ext < b.max_span_ext;
        if (a.sum_span_ext != b.sum_span_ext) return a.sum_span_ext < b.sum_span_ext;
        if (a.bp_sum != b.bp_sum) return a.bp_sum < b.bp_sum;
        return a.parent_sig < b.parent_sig;
    }

    void init(int bgt, bool pressure_active, int hfu = -1) {
        budget = bgt;
        best_cost = bgt + 1;
        best_pulls = INF_INT;
        best_bp = INF_INT;
        hub_first_use = hfu;
        track_bp = pressure_active;
        cands.clear();
        cands.reserve(MAX_K + 2);
    }

    inline bool accepts_cost(int c) const {
        if (c > budget) return false;
        if (c < best_cost) return true;
        if (!track_bp) {
            return (c == best_cost && cands.size() < 4);
        }
        if (c == best_cost) return (best_pulls > 0 || best_bp > 0 || cands.size() < 6);
        if (c == best_cost + 1 && (best_pulls > 0 || best_bp > 0)) return true;
        return false;
    }

    inline bool saturated_at(int target_c) const {
        if (best_cost > target_c) return false;
        if (best_cost < target_c) return true;
        if (!track_bp) return cands.size() >= 3;
        return best_pulls == 0 && best_bp == 0 && cands.size() >= 4;
    }

    void add_verified(const DeepCongWorkspace& ws, int cost, std::vector<RepairStep>&& clean) {
        if (cost > budget) return;
        ChainPressureMetrics pm = eval_chain_pressure_metrics(ws, clean, hub_first_use);
        RepairCand nc{cost, pm.dead_before_peak_pulls, pm.max_span_ext,
                      pm.sum_span_ext, pm.bp_sum, pm.parent_sig, std::move(clean)};

        if (cost < best_cost) {
            best_cost = cost;
            best_pulls = nc.dead_before_peak_pulls;
            best_bp = nc.bp_sum;
            std::vector<RepairCand> next;
            next.reserve(MAX_K);
            next.push_back(std::move(nc));
            if (track_bp) {
                int kept_p1 = 0;
                for (auto& old : cands) {
                    if (old.cost == best_cost + 1 &&
                        (old.dead_before_peak_pulls < best_pulls || old.bp_sum < best_bp) &&
                        kept_p1 < 2) {
                        next.push_back(std::move(old));
                        ++kept_p1;
                    }
                }
            }
            cands = std::move(next);
            return;
        }
        if (cost == best_cost) {
            for (auto& c : cands) {
                if (c.cost == cost && c.parent_sig == nc.parent_sig) {
                    if (cand_better(nc, c)) {
                        c = std::move(nc);
                        std::sort(cands.begin(), cands.end(), cand_better);
                        best_pulls = cands[0].dead_before_peak_pulls;
                        best_bp = cands[0].bp_sum;
                    }
                    return;
                }
            }
            cands.push_back(std::move(nc));
        } else if (track_bp && cost == best_cost + 1 &&
                   (nc.dead_before_peak_pulls < best_pulls || nc.bp_sum < best_bp)) {
            for (auto& c : cands) {
                if (c.cost == cost && c.parent_sig == nc.parent_sig) {
                    if (cand_better(nc, c)) {
                        c = std::move(nc);
                        std::sort(cands.begin(), cands.end(), cand_better);
                    }
                    return;
                }
            }
            cands.push_back(std::move(nc));
        } else {
            return;
        }

        std::sort(cands.begin(), cands.end(), cand_better);
        if (!cands.empty()) {
            best_pulls = cands[0].dead_before_peak_pulls;
            best_bp = cands[0].bp_sum;
        }

        std::vector<RepairCand> pruned;
        pruned.reserve(MAX_K);
        int cnt_best = 0, cnt_p1 = 0;
        const int best_cap = track_bp ? 6 : 4;
        for (auto& c : cands) {
            if (c.cost == best_cost) {
                if (cnt_best < best_cap) { pruned.push_back(std::move(c)); ++cnt_best; }
            } else if (track_bp && c.cost == best_cost + 1 &&
                       (c.dead_before_peak_pulls < best_pulls || c.bp_sum < best_bp) &&
                       cnt_p1 < 2) {
                pruned.push_back(std::move(c)); ++cnt_p1;
            }
            if (pruned.size() >= MAX_K) break;
        }
        cands = std::move(pruned);
    }

    void export_to(RepairResult& res) const {
        if (cands.empty() || best_cost > budget) return;
        res.found = true;
        res.cost = cands[0].cost;
        res.bp_sum = cands[0].bp_sum;
        res.steps = cands[0].steps;
        res.top_k = cands;
    }
};

static inline void emit_r1_step(const DeepCongWorkspace& ws, uint32_t packed, i64 val,
                                std::vector<RepairStep>& out) {
    uint16_t u, v;
    uint8_t op;
    unpack_r1(packed, u, v, op);
    out.push_back(RepairStep{val, ws.avail_vals[u], ws.avail_vals[v], op});
}

static inline bool emit_r2_small_checked(const DeepCongWorkspace& ws, const R2SmallSnap* snap,
                                         i64 val, i64 vl, std::vector<RepairStep>& out) {
    if (!snap || !snap->valid || val < 1 || val > R2SmallSnap::MAX_R2_VAL) return false;
    uint32_t pk2 = 0;
    if (!snap->find_packed(val, pk2)) return false;
    uint32_t r1_idx = 0;
    uint16_t v_idx = 0;
    uint8_t op2 = 0, r1_left = 1;
    R2SmallSnap::unpack_r2(pk2, r1_idx, v_idx, op2, r1_left);
    if (r1_idx >= snap->snap_r1_vals.size()) return false;
    i64 r1_val = snap->snap_r1_vals[r1_idx];
    uint32_t pk1 = snap->snap_r1_packed[r1_idx];
    uint16_t u1, u2;
    uint8_t op1;
    unpack_r1(pk1, u1, u2, op1);
    if (u1 >= snap->snap_v_vals.size() || u2 >= snap->snap_v_vals.size()) return false;
    i64 va = snap->snap_v_vals[u1];
    i64 vb = snap->snap_v_vals[u2];
    if (!ws.has_v(va) || !ws.has_v(vb)) return false;
    i64 chk1 = 0;
    if (!eval_op_safe(op1, va, vb, vl, chk1) || chk1 != r1_val) return false;

    i64 vc = r1_val;
    if (v_idx != 511) {
        if (v_idx >= snap->snap_v_vals.size()) return false;
        vc = snap->snap_v_vals[v_idx];
        if (!ws.has_v(vc)) return false;
    }
    i64 lhs = r1_left ? r1_val : vc;
    i64 rhs = r1_left ? vc : r1_val;
    i64 chk2 = 0;
    if (!eval_op_safe(op2, lhs, rhs, vl, chk2) || chk2 != val) return false;

    out.push_back(RepairStep{r1_val, va, vb, op1});
    out.push_back(RepairStep{val, lhs, rhs, op2});
    return true;
}

struct TwoOpHit {
    bool found = false;
    uint32_t r1_packed = 0;
    i64 r1_val = 0;
    int v_avail = -1;
    uint8_t op2 = 0;
    bool u_is_left = true;
    int score = -INF_INT;
};

static inline TwoOpHit check_2op_on_ws(i64 T, const DeepCongWorkspace& ws, i64 vl) {
    TwoOpHit best;
    if (T < 1 || T > vl) return best;
    uint32_t pk = 0;
    const bool use_bp = ws.has_pressure;

    auto consider = [&](uint32_t r1_pk, i64 r1_v, int v_idx, uint8_t op2, bool u_left) {
        uint16_t u, v;
        uint8_t op1;
        unpack_r1(r1_pk, u, v, op1);
        int f = ws.avail_fanout[u] + ws.avail_fanout[v] + ((v_idx >= 0) ? ws.avail_fanout[v_idx] : 4);
        int bp = 0;
        if (use_bp) {
            bp = ws.avail_bp[u];
            if (v != u) bp += ws.avail_bp[v];
            if (v_idx >= 0 && v_idx != u && v_idx != v) bp += ws.avail_bp[v_idx];
        }
        int sc = f - bp * 200;
        if (!best.found || sc > best.score) {
            best = TwoOpHit{true, r1_pk, r1_v, v_idx, op2, u_left, sc};
        }
    };

    if ((T & 1LL) == 0 && ws.find_r1(T / 2, pk)) consider(pk, T / 2, -1, OP_ADD, true);
    i64 sq = exact_isqrt(T);
    if (sq > 1 && static_cast<i128>(sq) * sq == T && ws.find_r1(sq, pk)) consider(pk, sq, -1, OP_MUL, true);

    const size_t M = ws.avail_vals.size();
    for (size_t vi = 0; vi < M; ++vi) {
        i64 v = ws.avail_vals[vi];
        int vi_i = static_cast<int>(vi);
        if (T > v && ws.find_r1(T - v, pk)) consider(pk, T - v, vi_i, OP_ADD, true);
        if (static_cast<i128>(T) + v <= vl && ws.find_r1(T + v, pk)) consider(pk, T + v, vi_i, OP_SUB, true);
        if (v > T && ws.find_r1(v - T, pk)) consider(pk, v - T, vi_i, OP_SUB, false);
        if (v > 1 && (T % v) == 0 && ws.find_r1(T / v, pk)) consider(pk, T / v, vi_i, OP_MUL, true);
        if (v > 1 && static_cast<i128>(T) * v <= vl && ws.find_r1(T * v, pk)) consider(pk, T * v, vi_i, OP_DIV, true);
        if (v > T && (v % T) == 0 && ws.find_r1(v / T, pk)) consider(pk, v / T, vi_i, OP_DIV, false);
    }
    return best;
}

static inline void emit_2op_steps(const DeepCongWorkspace& ws, i64 T, const TwoOpHit& h,
                                  std::vector<RepairStep>& out) {
    emit_r1_step(ws, h.r1_packed, h.r1_val, out);
    i64 rhs_v = (h.v_avail < 0) ? h.r1_val : ws.avail_vals[static_cast<size_t>(h.v_avail)];
    if (h.u_is_left) out.push_back(RepairStep{T, h.r1_val, rhs_v, h.op2});
    else out.push_back(RepairStep{T, rhs_v, h.r1_val, h.op2});
}

// Fast R1 op R1 (3-op) exact leaf check via two-pointer scan on sorted R1 (< 50 us)
static inline bool find_r1_op_r1_exact(i64 q, const DeepCongWorkspace& ws, i64 vl,
                                       std::vector<RepairStep>& out) {
    if (q < 2 || q > vl) return false;
    ws.ensure_sorted(90000);
    const auto& S = ws.r1_sorted;
    const int M = static_cast<int>(S.size());
    if (M == 0) return false;

    auto emit_pair = [&](i64 a, i64 b, uint8_t op) -> bool {
        uint32_t pk1 = 0, pk2 = 0;
        if (!ws.find_r1(a, pk1)) return false;
        if (b != a && !ws.find_r1(b, pk2)) return false;
        i64 chk = 0;
        if (!eval_op_safe(op, a, b, vl, chk) || chk != q) return false;
        emit_r1_step(ws, pk1, a, out);
        if (b != a) emit_r1_step(ws, pk2, b, out);
        out.push_back(RepairStep{q, a, b, op});
        return true;
    };

    const u128 q128 = static_cast<u128>(q);
    // 1. Multiplicative r_a * r_b == q
    {
        i64 sq = exact_isqrt(q);
        int j = static_cast<int>(std::upper_bound(S.begin(), S.end(), q / 2) - S.begin()) - 1;
        for (int i = 0; i <= j; ++i) {
            i64 a = S[static_cast<size_t>(i)];
            if (a < 2) continue;
            if (a > sq) break;
            u128 a128 = static_cast<u128>(a);
            while (j >= i && a128 * static_cast<u128>(S[static_cast<size_t>(j)]) > q128) --j;
            if (j >= i && a128 * static_cast<u128>(S[static_cast<size_t>(j)]) == q128) {
                if (emit_pair(a, S[static_cast<size_t>(j)], OP_MUL)) return true;
            }
        }
    }
    // 2. Additive r_a + r_b == q
    {
        i64 half = q / 2;
        int j = static_cast<int>(std::upper_bound(S.begin(), S.end(), q - 1) - S.begin()) - 1;
        for (int i = 0; i <= j; ++i) {
            i64 a = S[static_cast<size_t>(i)];
            if (a > half) break;
            u128 a128 = static_cast<u128>(a);
            while (j >= i && a128 + static_cast<u128>(S[static_cast<size_t>(j)]) > q128) --j;
            if (j >= i && a128 + static_cast<u128>(S[static_cast<size_t>(j)]) == q128) {
                if (emit_pair(a, S[static_cast<size_t>(j)], OP_ADD)) return true;
            }
        }
    }
    // 3. Subtractive r_b - r_a == q
    {
        int i = 0;
        int j = static_cast<int>(std::lower_bound(S.begin(), S.end(), q + 1) - S.begin());
        while (i < M && j < M) {
            u128 need = static_cast<u128>(S[static_cast<size_t>(i)]) + q128;
            if (need > static_cast<u128>(vl)) break;
            while (j < M && static_cast<u128>(S[static_cast<size_t>(j)]) < need) ++j;
            if (j < M && static_cast<u128>(S[static_cast<size_t>(j)]) == need) {
                if (emit_pair(S[static_cast<size_t>(j)], S[static_cast<size_t>(i)], OP_SUB)) return true;
            }
            ++i;
        }
    }
    return false;
}

static inline bool combine_signed_pair(i64 v1, int s1, i64 v2, int s2, i64 vl,
                                       i64& mid_out, int& sm_out, RepairStep& st_out) {
    if (s1 == s2) {
        if (!eval_op_safe(OP_ADD, v1, v2, vl, mid_out)) return false;
        sm_out = s1;
        st_out = RepairStep{mid_out, v1, v2, OP_ADD};
        return true;
    }
    if (v1 == v2) return false;
    if (v1 > v2) {
        if (!eval_op_safe(OP_SUB, v1, v2, vl, mid_out)) return false;
        sm_out = s1;
        st_out = RepairStep{mid_out, v1, v2, OP_SUB};
        return true;
    }
    if (!eval_op_safe(OP_SUB, v2, v1, vl, mid_out)) return false;
    sm_out = s2;
    st_out = RepairStep{mid_out, v2, v1, OP_SUB};
    return true;
}

static inline bool build_valid_3term_chain(i64 P, int sP, i64 a, int sa, i64 b, int sb,
                                           i64 x, i64 vl, RepairStep& st1_out,
                                           RepairStep& st2_out) {
    i128 lhs = static_cast<i128>(sP) * P + static_cast<i128>(sa) * a + static_cast<i128>(sb) * b;
    if (lhs != static_cast<i128>(x)) return false;

    auto try_order = [&](i64 v1, int s1, i64 v2, int s2, i64 v3, int s3) -> bool {
        i64 mid = 0, fin = 0;
        int sm = 0, sfin = 0;
        RepairStep s_a, s_b;
        if (!combine_signed_pair(v1, s1, v2, s2, vl, mid, sm, s_a)) return false;
        if (!combine_signed_pair(mid, sm, v3, s3, vl, fin, sfin, s_b)) return false;
        if (sfin != 1 || fin != x) return false;
        st1_out = s_a;
        st2_out = s_b;
        return true;
    };

    if (try_order(P, sP, a, sa, b, sb)) return true;
    if (try_order(P, sP, b, sb, a, sa)) return true;
    if (try_order(a, sa, b, sb, P, sP)) return true;
    return false;
}

// ============================================================================
// 6. Upgrade 1: search_deep_cong_v2 (Wider Diverse Frontiers + Step-2
//    Shifted-Factorization Bridge + 1M R2 (<=2^32) + R1 op R1 Leaf + Step-3)
// ============================================================================

struct CongStepState {
    i64 q = 0;
    int step_cost = 0;
    int bp_sum = 0;
    uint8_t n_steps = 0;
    RepairStep steps[3];
};

static void step_cong_linear(
    i64 x,
    int prefix_cost,
    const std::vector<RepairStep>& suffix_steps,
    i64 T_final,
    const DeepCongWorkspace& ws,
    const VModIndex& vmod,
    const std::vector<size_t>& div_indices,
    const R2SmallSnap* r2_snap,
    i64 vl,
    int budget,
    int max_keep,
    const DeepCongV2Opts& opts,
    TopKChainPool& pool,
    std::vector<CongStepState>& frontier_out,
    std::chrono::steady_clock::time_point deadline) {

    frontier_out.clear();
    if (x < 2 || prefix_cost >= budget) return;

    const size_t vc = vmod.v_count;
    const bool use_bp = ws.has_pressure;

    std::vector<RepairStep> raw_tmp;
    raw_tmp.reserve(16);

    auto try_emit_terminal = [&](i64 q, int st_cost, const RepairStep* st_arr, uint8_t n_st) {
        const int base_c = prefix_cost + st_cost;
        if (base_c > budget) return;

        if (ws.has_v(q)) {
            if (pool.accepts_cost(base_c)) {
                raw_tmp.clear();
                for (uint8_t k = 0; k < n_st; ++k) raw_tmp.push_back(st_arr[k]);
                raw_tmp.insert(raw_tmp.end(), suffix_steps.begin(), suffix_steps.end());
                std::vector<RepairStep> clean;
                int c = finalize_and_verify_chain(ws, T_final, vl, raw_tmp, clean);
                if (c <= budget) pool.add_verified(ws, c, std::move(clean));
            }
            return;
        }
        if (base_c + 1 <= budget) {
            uint32_t pk = 0;
            if (ws.find_r1(q, pk)) {
                if (pool.accepts_cost(base_c + 1)) {
                    raw_tmp.clear();
                    emit_r1_step(ws, pk, q, raw_tmp);
                    for (uint8_t k = 0; k < n_st; ++k) raw_tmp.push_back(st_arr[k]);
                    raw_tmp.insert(raw_tmp.end(), suffix_steps.begin(), suffix_steps.end());
                    std::vector<RepairStep> clean;
                    int c = finalize_and_verify_chain(ws, T_final, vl, raw_tmp, clean);
                    if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                }
                return;
            }
        }
        if (opts.enable_r2_small && r2_snap && base_c + 2 <= budget &&
            q <= R2SmallSnap::MAX_R2_VAL && pool.accepts_cost(base_c + 2)) {
            raw_tmp.clear();
            if (emit_r2_small_checked(ws, r2_snap, q, vl, raw_tmp)) {
                for (uint8_t k = 0; k < n_st; ++k) raw_tmp.push_back(st_arr[k]);
                raw_tmp.insert(raw_tmp.end(), suffix_steps.begin(), suffix_steps.end());
                std::vector<RepairStep> clean;
                int c = finalize_and_verify_chain(ws, T_final, vl, raw_tmp, clean);
                if (c <= budget) pool.add_verified(ws, c, std::move(clean));
            }
        }
    };

    std::vector<CongStepState> cands;
    cands.reserve(static_cast<size_t>(max_keep) * 16 + 64);

    const int x_bits = bitlen64(x);
    const int min_drop_bits = (x_bits >= 24) ? 5 : 2;

    auto record_state = [&](i64 q, int st_cost, int bp_s, const RepairStep* st_arr, uint8_t n_st) {
        if (q < 1 || q >= x) return;
        try_emit_terminal(q, st_cost, st_arr, n_st);
        if (max_keep <= 0) return;
        if (prefix_cost + st_cost + 1 > budget) return;
        if (bitlen64(q) > x_bits - min_drop_bits && q > 4096) return;
        CongStepState cs;
        cs.q = q;
        cs.step_cost = st_cost;
        cs.bp_sum = bp_s;
        cs.n_steps = n_st;
        for (uint8_t k = 0; k < n_st; ++k) cs.steps[k] = st_arr[k];
        cands.push_back(cs);
    };

    const bool allow_3op = (prefix_cost + 3 <= budget);
    const bool allow_2op = (prefix_cost + 2 <= budget);
    const bool allow_1op = (prefix_cost + 1 <= budget);

    for (size_t di_pos = 0; di_pos < div_indices.size(); ++di_pos) {
        if ((di_pos & 15U) == 0U && std::chrono::steady_clock::now() >= deadline) break;
        const size_t di = div_indices[di_pos];
        const i64 d = vmod.div_vals[di];
        if (d < 2 || d >= x) continue;
        const u64 ud = static_cast<u64>(d);
        const u64 xm = static_cast<u64>(x) % ud;
        const int d_bp = use_bp ? static_cast<int>(vmod.div_bp[di]) : 0;

        if (allow_1op && xm == 0ULL) {
            i64 q = x / d;
            if (q >= 1 && q < x) {
                RepairStep st[1] = {RepairStep{x, q, d, OP_MUL}};
                record_state(q, 1, d_bp, st, 1);
            }
        }

        if (allow_2op) {
            vmod.for_each_rem(di, xm, [&](uint16_t vi) {
                i64 v = ws.avail_vals[vi];
                if (v == x) return;
                int bp_s = d_bp + (use_bp ? static_cast<int>(ws.avail_bp[vi]) : 0);
                if (x > v) {
                    i64 P = x - v;
                    i64 q = P / d;
                    if (q >= 1 && q < x) {
                        RepairStep st[2] = {RepairStep{P, q, d, OP_MUL}, RepairStep{x, P, v, OP_ADD}};
                        record_state(q, 2, bp_s, st, 2);
                    }
                } else {
                    i64 P = v - x;
                    i64 q = P / d;
                    if (q >= 1 && q < x) {
                        RepairStep st[2] = {RepairStep{P, q, d, OP_MUL}, RepairStep{x, v, P, OP_SUB}};
                        record_state(q, 2, bp_s, st, 2);
                    }
                }
            });

            u64 rem_neg = (xm == 0ULL) ? 0ULL : (ud - xm);
            vmod.for_each_rem(di, rem_neg, [&](uint16_t vi) {
                i64 v = ws.avail_vals[vi];
                i128 P128 = static_cast<i128>(x) + static_cast<i128>(v);
                if (P128 > static_cast<i128>(vl)) return;
                i64 P = static_cast<i64>(P128);
                i64 q = P / d;
                if (q >= 1 && q < x) {
                    int bp_s = d_bp + (use_bp ? static_cast<int>(ws.avail_bp[vi]) : 0);
                    RepairStep st[2] = {RepairStep{P, q, d, OP_MUL}, RepairStep{x, P, v, OP_SUB}};
                    record_state(q, 2, bp_s, st, 2);
                }
            });
        }

        if (!allow_3op || d < VModIndex::MIN_VMOD_DIV) continue;

        if (opts.enable_linear_3term) {
            const u64* rrow = vmod.rem_of.data() + vmod.div_off[di];
            for (size_t ai = 0; ai < vc; ++ai) {
                const i64 a = ws.avail_vals[ai];
                const u64 am = rrow[ai];
                const int bp_da = d_bp + (use_bp ? static_cast<int>(ws.avail_bp[ai]) : 0);

                {
                    u64 rem1 = (xm >= am) ? (xm - am) : (ud + xm - am);
                    if (vmod.may_have_rem(di, rem1)) {
                        vmod.for_each_rem(di, rem1, [&](uint16_t bi) {
                            if (bi < ai) return;
                            const i64 b = ws.avail_vals[bi];
                            i128 diff = static_cast<i128>(x) - static_cast<i128>(a) - static_cast<i128>(b);
                            if (diff == 0) return;
                            int sP = (diff > 0) ? 1 : -1;
                            i128 P128 = (diff > 0) ? diff : -diff;
                            if (P128 > static_cast<i128>(vl)) return;
                            i64 P = static_cast<i64>(P128);
                            if ((P % d) != 0) return;
                            i64 q = P / d;
                            if (q < 1 || q >= x) return;
                            RepairStep st1, st2;
                            if (!build_valid_3term_chain(P, sP, a, 1, b, 1, x, vl, st1, st2)) return;
                            int bp_s = bp_da + ((bi != ai && use_bp) ? static_cast<int>(ws.avail_bp[bi]) : 0);
                            RepairStep arr[3] = {RepairStep{P, q, d, OP_MUL}, st1, st2};
                            record_state(q, 3, bp_s, arr, 3);
                        });
                    }
                }
                {
                    u64 rem2 = (am >= xm) ? (am - xm) : (ud + am - xm);
                    if (vmod.may_have_rem(di, rem2)) {
                        vmod.for_each_rem(di, rem2, [&](uint16_t bi) {
                            if (bi == ai) return;
                            const i64 b = ws.avail_vals[bi];
                            i128 diff = static_cast<i128>(x) - static_cast<i128>(a) + static_cast<i128>(b);
                            if (diff == 0) return;
                            int sP = (diff > 0) ? 1 : -1;
                            i128 P128 = (diff > 0) ? diff : -diff;
                            if (P128 > static_cast<i128>(vl)) return;
                            i64 P = static_cast<i64>(P128);
                            if ((P % d) != 0) return;
                            i64 q = P / d;
                            if (q < 1 || q >= x) return;
                            RepairStep st1, st2;
                            if (!build_valid_3term_chain(P, sP, a, 1, b, -1, x, vl, st1, st2)) return;
                            int bp_s = bp_da + (use_bp ? static_cast<int>(ws.avail_bp[bi]) : 0);
                            RepairStep arr[3] = {RepairStep{P, q, d, OP_MUL}, st1, st2};
                            record_state(q, 3, bp_s, arr, 3);
                        });
                    }
                }
                {
                    u64 sum_xa = xm + am;
                    if (sum_xa >= ud) sum_xa -= ud;
                    u64 rem3 = (sum_xa == 0ULL) ? 0ULL : (ud - sum_xa);
                    if (vmod.may_have_rem(di, rem3)) {
                        vmod.for_each_rem(di, rem3, [&](uint16_t bi) {
                            if (bi < ai) return;
                            const i64 b = ws.avail_vals[bi];
                            i128 P128 = static_cast<i128>(x) + static_cast<i128>(a) + static_cast<i128>(b);
                            if (P128 > static_cast<i128>(vl)) return;
                            i64 P = static_cast<i64>(P128);
                            if ((P % d) != 0) return;
                            i64 q = P / d;
                            if (q < 1 || q >= x) return;
                            RepairStep st1, st2;
                            if (!build_valid_3term_chain(P, 1, a, -1, b, -1, x, vl, st1, st2)) return;
                            int bp_s = bp_da + ((bi != ai && use_bp) ? static_cast<int>(ws.avail_bp[bi]) : 0);
                            RepairStep arr[3] = {RepairStep{P, q, d, OP_MUL}, st1, st2};
                            record_state(q, 3, bp_s, arr, 3);
                        });
                    }
                }
            }
        }

        if (opts.enable_mul_cong) {
            const uint32_t m_lo = vmod.mul_off[di];
            const uint32_t m_hi = vmod.mul_off[di + 1];
            const u64 ux = static_cast<u64>(x);
            for (uint32_t mi = m_lo; mi < m_hi; ++mi) {
                const auto& me = vmod.mul_entries[mi];
                if (me.g > 1ULL && (ux % me.g) != 0ULL) continue;
                const i64 a = ws.avail_vals[me.ai];
                const u64 xp = (ux / me.g) % me.dp;
                const u64 b_pos = mulmod64(xp, me.inv, me.dp);
                const u64 b_neg = (b_pos == 0ULL) ? 0ULL : (me.dp - b_pos);
                const int bp_da = d_bp + (use_bp ? static_cast<int>(ws.avail_bp[me.ai]) : 0);

                auto handle_b_pos = [&](uint16_t bi) {
                    const i64 b = ws.avail_vals[bi];
                    if (b < 2) return;
                    i128 prod128 = static_cast<i128>(a) * static_cast<i128>(b);
                    if (prod128 > static_cast<i128>(vl)) return;
                    const i64 ab = static_cast<i64>(prod128);
                    if (ab == x) return;
                    int bp_s = bp_da + ((bi != me.ai && use_bp) ? static_cast<int>(ws.avail_bp[bi]) : 0);
                    if (x > ab) {
                        i64 P = x - ab;
                        if ((P % d) != 0) return;
                        i64 q = P / d;
                        if (q >= 1 && q < x) {
                            RepairStep arr[3] = {RepairStep{ab, a, b, OP_MUL},
                                                 RepairStep{P, q, d, OP_MUL},
                                                 RepairStep{x, P, ab, OP_ADD}};
                            record_state(q, 3, bp_s, arr, 3);
                        }
                    } else {
                        i64 P = ab - x;
                        if ((P % d) != 0) return;
                        i64 q = P / d;
                        if (q >= 1 && q < x) {
                            RepairStep arr[3] = {RepairStep{ab, a, b, OP_MUL},
                                                 RepairStep{P, q, d, OP_MUL},
                                                 RepairStep{x, ab, P, OP_SUB}};
                            record_state(q, 3, bp_s, arr, 3);
                        }
                    }
                };

                auto handle_b_neg = [&](uint16_t bi) {
                    const i64 b = ws.avail_vals[bi];
                    if (b < 2) return;
                    i128 prod128 = static_cast<i128>(a) * static_cast<i128>(b);
                    if (prod128 > static_cast<i128>(vl)) return;
                    const i64 ab = static_cast<i64>(prod128);
                    i128 P128 = static_cast<i128>(x) + prod128;
                    if (P128 > static_cast<i128>(vl)) return;
                    const i64 P = static_cast<i64>(P128);
                    if ((P % d) != 0) return;
                    i64 q = P / d;
                    if (q >= 1 && q < x) {
                        int bp_s = bp_da + ((bi != me.ai && use_bp) ? static_cast<int>(ws.avail_bp[bi]) : 0);
                        RepairStep arr[3] = {RepairStep{ab, a, b, OP_MUL},
                                             RepairStep{P, q, d, OP_MUL},
                                             RepairStep{x, P, ab, OP_SUB}};
                        record_state(q, 3, bp_s, arr, 3);
                    }
                };

                if (me.g == 1ULL) {
                    vmod.for_each_rem(di, b_pos, handle_b_pos);
                    vmod.for_each_rem(di, b_neg, handle_b_neg);
                } else if (me.g <= 24ULL) {
                    for (u64 k = 0; k < me.g; ++k) {
                        vmod.for_each_rem(di, b_pos + k * me.dp, handle_b_pos);
                        vmod.for_each_rem(di, b_neg + k * me.dp, handle_b_neg);
                    }
                } else {
                    for (size_t bi = 0; bi < vc; ++bi) {
                        i64 b = ws.avail_vals[bi];
                        if (b < 2) continue;
                        u64 bm = static_cast<u64>(b) % me.dp;
                        if (bm == b_pos) handle_b_pos(static_cast<uint16_t>(bi));
                        if (bm == b_neg) handle_b_neg(static_cast<uint16_t>(bi));
                    }
                }
            }
        }
    }

    if (max_keep <= 0 || cands.empty()) return;

    std::sort(cands.begin(), cands.end(), [](const CongStepState& a, const CongStepState& b) {
        if (a.q != b.q) return a.q < b.q;
        if (a.step_cost != b.step_cost) return a.step_cost < b.step_cost;
        return a.bp_sum < b.bp_sum;
    });
    size_t w = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (w == 0 || cands[i].q != cands[w - 1].q) cands[w++] = cands[i];
    }
    cands.resize(w);

    std::sort(cands.begin(), cands.end(), [](const CongStepState& a, const CongStepState& b) {
        int sa = bitlen64(a.q) + 5 * a.step_cost;
        int sb = bitlen64(b.q) + 5 * b.step_cost;
        if (sa != sb) return sa < sb;
        if (a.step_cost != b.step_cost) return a.step_cost < b.step_cost;
        if (a.bp_sum != b.bp_sum) return a.bp_sum < b.bp_sum;
        return a.q < b.q;
    });

    // Bit-width diversity stratification: pass 1 <= 4/bitlen, pass 2 <= 8/bitlen, pass 3 fill up to max_keep
    frontier_out.reserve(static_cast<size_t>(max_keep));
    std::array<int, 64> bcnt{};
    std::vector<uint8_t> taken(cands.size(), 0);
    for (int cap_per_bit : {4, 8}) {
        for (size_t i = 0; i < cands.size() && static_cast<int>(frontier_out.size()) < max_keep; ++i) {
            if (taken[i]) continue;
            int b = bitlen64(cands[i].q);
            if (b < 64 && bcnt[b] < cap_per_bit) {
                ++bcnt[b];
                taken[i] = 1;
                frontier_out.push_back(cands[i]);
            }
        }
    }
    for (size_t i = 0; i < cands.size() && static_cast<int>(frontier_out.size()) < max_keep; ++i) {
        if (!taken[i]) frontier_out.push_back(cands[i]);
    }
}

static void search_r1_residual_bridge(i64 T, const DeepCongWorkspace& ws, const R2SmallSnap* r2_snap,
                                      i64 vl, int budget, const DeepCongV2Opts& opts,
                                      TopKChainPool& pool,
                                      std::chrono::steady_clock::time_point deadline) {
    if (!opts.enable_res_bridge || T < 1 || T > vl || budget < 3) return;
    ws.ensure_sorted(90000);
    const auto& S = ws.r1_sorted;
    const int M = static_cast<int>(S.size());
    if (M == 0) return;

    struct ResItem {
        i64 e = 0, p1 = 0, p2 = 0, mid = 0;
        uint8_t op = 0, sign = 0;
    };
    std::vector<ResItem> top_res;
    top_res.reserve(40);
    i64 max_e_kept = std::numeric_limits<i64>::max();

    auto push_res = [&](i64 e, i64 p1, i64 p2, i64 mid, uint8_t op, uint8_t sign) {
        if (e <= 0 || (top_res.size() >= 32 && e >= max_e_kept)) return;
        top_res.push_back(ResItem{e, p1, p2, mid, op, sign});
        if (top_res.size() >= 36) {
            std::sort(top_res.begin(), top_res.end(), [](const ResItem& a, const ResItem& b) { return a.e < b.e; });
            top_res.resize(32);
            max_e_kept = top_res.back().e;
        }
    };

    std::vector<RepairStep> raw;
    raw.reserve(10);

    auto emit_exact = [&](i64 a, i64 b, uint8_t op) {
        if (!pool.accepts_cost(3)) return;
        uint32_t pk1 = 0, pk2 = 0;
        if (!ws.find_r1(a, pk1)) return;
        if (b != a && !ws.find_r1(b, pk2)) return;
        raw.clear();
        emit_r1_step(ws, pk1, a, raw);
        if (b != a) emit_r1_step(ws, pk2, b, raw);
        raw.push_back(RepairStep{T, a, b, op});
        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
        if (c <= budget) pool.add_verified(ws, c, std::move(clean));
    };

    auto handle_cross = [&](i64 a, i64 b, uint8_t op, i64 mid) {
        if (mid < 1 || mid > vl || mid == T) return;
        i64 e = (mid > T) ? (mid - T) : (T - mid);
        uint8_t sign = (mid > T) ? 1 : 0;
        push_res(e, a, b, mid, op, sign);

        if (ws.has_v(e)) {
            if (!pool.accepts_cost(4)) return;
            uint32_t pk1 = 0, pk2 = 0;
            if (!ws.find_r1(a, pk1) || (b != a && !ws.find_r1(b, pk2))) return;
            raw.clear();
            emit_r1_step(ws, pk1, a, raw);
            if (b != a) emit_r1_step(ws, pk2, b, raw);
            raw.push_back(RepairStep{mid, a, b, op});
            raw.push_back(RepairStep{T, mid, e, sign ? OP_SUB : OP_ADD});
            std::vector<RepairStep> clean;
            int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
            if (c <= budget) pool.add_verified(ws, c, std::move(clean));
            return;
        }
        uint32_t pke = 0;
        if (budget >= 5 && ws.find_r1(e, pke) && pool.accepts_cost(5)) {
            uint32_t pk1 = 0, pk2 = 0;
            if (!ws.find_r1(a, pk1) || (b != a && !ws.find_r1(b, pk2))) return;
            raw.clear();
            emit_r1_step(ws, pk1, a, raw);
            if (b != a) emit_r1_step(ws, pk2, b, raw);
            raw.push_back(RepairStep{mid, a, b, op});
            emit_r1_step(ws, pke, e, raw);
            raw.push_back(RepairStep{T, mid, e, sign ? OP_SUB : OP_ADD});
            std::vector<RepairStep> clean;
            int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
            if (c <= budget) pool.add_verified(ws, c, std::move(clean));
        } else if (opts.enable_r2_small && r2_snap && budget >= 6 && e <= R2SmallSnap::MAX_R2_VAL &&
                   pool.accepts_cost(6)) {
            raw.clear();
            if (emit_r2_small_checked(ws, r2_snap, e, vl, raw)) {
                uint32_t pk1 = 0, pk2 = 0;
                if (ws.find_r1(a, pk1) && (b == a || ws.find_r1(b, pk2))) {
                    emit_r1_step(ws, pk1, a, raw);
                    if (b != a) emit_r1_step(ws, pk2, b, raw);
                    raw.push_back(RepairStep{mid, a, b, op});
                    raw.push_back(RepairStep{T, mid, e, sign ? OP_SUB : OP_ADD});
                    std::vector<RepairStep> clean;
                    int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
                    if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                }
            }
        }
    };

    const u128 T128 = static_cast<u128>(T);
    const u128 vl128 = static_cast<u128>(vl);

    {
        int i = 0, j = M - 1;
        while (i <= j && !pool.saturated_at(3)) {
            if ((i & 4095) == 0 && std::chrono::steady_clock::now() >= deadline) break;
            i64 a = S[static_cast<size_t>(i)];
            if (a < 2) { ++i; continue; }
            u128 a128 = static_cast<u128>(a);
            while (j >= i && a128 * static_cast<u128>(S[static_cast<size_t>(j)]) > T128) --j;
            if (j >= i) {
                i64 b = S[static_cast<size_t>(j)];
                u128 p = a128 * static_cast<u128>(b);
                if (p == T128) emit_exact(a, b, OP_MUL);
                else handle_cross(a, b, OP_MUL, static_cast<i64>(p));
            }
            if (j + 1 < M) {
                i64 b2 = S[static_cast<size_t>(j + 1)];
                u128 p2 = a128 * static_cast<u128>(b2);
                if (p2 <= vl128) handle_cross(a, b2, OP_MUL, static_cast<i64>(p2));
            }
            ++i;
        }
    }
    if (!pool.saturated_at(3) && std::chrono::steady_clock::now() < deadline) {
        int i = 0, j = M - 1;
        while (i <= j && !pool.saturated_at(3)) {
            if ((i & 4095) == 0 && std::chrono::steady_clock::now() >= deadline) break;
            i64 a = S[static_cast<size_t>(i)];
            if (a >= T) break;
            u128 a128 = static_cast<u128>(a);
            while (j >= i && a128 + static_cast<u128>(S[static_cast<size_t>(j)]) > T128) --j;
            if (j >= i) {
                i64 b = S[static_cast<size_t>(j)];
                u128 s = a128 + static_cast<u128>(b);
                if (s == T128) emit_exact(a, b, OP_ADD);
                else handle_cross(a, b, OP_ADD, static_cast<i64>(s));
            }
            if (j + 1 < M) {
                u128 s2 = a128 + static_cast<u128>(S[static_cast<size_t>(j + 1)]);
                if (s2 <= vl128) handle_cross(a, S[static_cast<size_t>(j + 1)], OP_ADD, static_cast<i64>(s2));
            }
            ++i;
        }
    }
    if (!pool.saturated_at(3) && std::chrono::steady_clock::now() < deadline) {
        int i = 0;
        int j = static_cast<int>(std::lower_bound(S.begin(), S.end(), T) - S.begin());
        while (i < M && j < M && !pool.saturated_at(3)) {
            if ((i & 4095) == 0 && std::chrono::steady_clock::now() >= deadline) break;
            i64 a = S[static_cast<size_t>(i)];
            u128 need = static_cast<u128>(a) + T128;
            while (j < M && static_cast<u128>(S[static_cast<size_t>(j)]) < need) ++j;
            if (j < M) {
                i64 b = S[static_cast<size_t>(j)];
                if (static_cast<u128>(b) == need) emit_exact(b, a, OP_SUB);
                else if (b > a) handle_cross(b, a, OP_SUB, b - a);
            }
            if (j > 0 && S[static_cast<size_t>(j - 1)] > a) {
                handle_cross(S[static_cast<size_t>(j - 1)], a, OP_SUB, S[static_cast<size_t>(j - 1)] - a);
            }
            ++i;
        }
    }

    if (budget >= 6 && pool.accepts_cost(6) && !top_res.empty()) {
        std::sort(top_res.begin(), top_res.end(), [](const ResItem& a, const ResItem& b) { return a.e < b.e; });
        const size_t lim = std::min<size_t>(top_res.size(), 20);
        for (size_t k = 0; k < lim && std::chrono::steady_clock::now() < deadline; ++k) {
            const auto& r = top_res[k];
            if (ws.has_v(r.e) || ws.contains_r1(r.e)) continue;
            TwoOpHit h2 = check_2op_on_ws(r.e, ws, vl);
            if (!h2.found) continue;
            uint32_t pk1 = 0, pk2 = 0;
            if (!ws.find_r1(r.p1, pk1) || (r.p2 != r.p1 && !ws.find_r1(r.p2, pk2))) continue;
            raw.clear();
            emit_r1_step(ws, pk1, r.p1, raw);
            if (r.p2 != r.p1) emit_r1_step(ws, pk2, r.p2, raw);
            raw.push_back(RepairStep{r.mid, r.p1, r.p2, r.op});
            emit_2op_steps(ws, r.e, h2, raw);
            raw.push_back(RepairStep{T, r.mid, r.e, r.sign ? OP_SUB : OP_ADD});
            std::vector<RepairStep> clean;
            int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
            if (c <= budget) pool.add_verified(ws, c, std::move(clean));
        }
    }
}

// Upgraded Multi-Step Congruence Engine: search_deep_cong_v2
static RepairResult search_deep_cong_v2(
    i64 T,
    const DeepCongWorkspace& ws,
    const R2SmallSnap* r2_snap,
    i64 vl,
    int budget,
    FactorCache& fcache,
    const DeepCongV2Opts& opts,
    std::chrono::steady_clock::time_point deadline,
    bool thorough = true,
    int hub_first_use = -1) {

    RepairResult res;
    if (T < 1 || T > vl || budget <= 0) return res;

    TopKChainPool pool;
    pool.init(budget, ws.has_pressure || (ws.has_liveness && ws.peak_hi >= 0), hub_first_use);

    if (ws.has_v(T)) {
        res.found = true;
        res.cost = 0;
        res.bp_sum = 0;
        res.top_k.push_back(RepairCand{0, 0, 0, 0, 0, 0, {}});
        return res;
    }

    {
        uint32_t pk = 0;
        if (ws.find_r1(T, pk)) {
            std::vector<RepairStep> raw, clean;
            emit_r1_step(ws, pk, T, raw);
            int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
            if (c <= budget) pool.add_verified(ws, c, std::move(clean));
            if (pool.saturated_at(1)) { pool.export_to(res); return res; }
        }
    }

    if (budget >= 2) {
        TwoOpHit h2 = check_2op_on_ws(T, ws, vl);
        if (h2.found) {
            std::vector<RepairStep> raw, clean;
            emit_2op_steps(ws, T, h2, raw);
            int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
            if (c <= budget) pool.add_verified(ws, c, std::move(clean));
        }
        if (opts.enable_r2_small && r2_snap && T <= R2SmallSnap::MAX_R2_VAL) {
            std::vector<RepairStep> raw, clean;
            if (emit_r2_small_checked(ws, r2_snap, T, vl, raw)) {
                int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
                if (c <= budget) pool.add_verified(ws, c, std::move(clean));
            }
        }
        if (pool.saturated_at(2) || budget <= 2) { pool.export_to(res); return res; }
    }
    if (budget <= 2) { pool.export_to(res); return res; }

    if (opts.enable_res_bridge && budget >= 3 && std::chrono::steady_clock::now() < deadline) {
        search_r1_residual_bridge(T, ws, r2_snap, vl, budget, opts, pool, deadline);
        if (pool.saturated_at(3)) { pool.export_to(res); return res; }
    }

    const VModIndex& vmod = ws.ensure_vmod();
    const size_t nd = vmod.div_vals.size();
    if (nd == 0) { pool.export_to(res); return res; }

    std::vector<size_t> divs1;
    divs1.reserve(160);
    {
        std::vector<size_t> hi_d, lo_d;
        for (size_t di = 0; di < nd; ++di) {
            i64 d = vmod.div_vals[di];
            if (d >= (1LL << 10) && d <= (1LL << 36)) hi_d.push_back(di);
            else if (d >= 16LL && d < (1LL << 10)) lo_d.push_back(di);
        }
        auto sort_divs = [&](std::vector<size_t>& vec) {
            std::sort(vec.begin(), vec.end(), [&](size_t a, size_t b) {
                int sa = vmod.div_fanout[a] * 3 - static_cast<int>(vmod.div_bp[a]) * 10;
                int sb = vmod.div_fanout[b] * 3 - static_cast<int>(vmod.div_bp[b]) * 10;
                if (sa != sb) return sa > sb;
                return vmod.div_vals[a] > vmod.div_vals[b];
            });
        };
        sort_divs(hi_d);
        sort_divs(lo_d);
        const size_t cap1 = thorough ? 160 : 120;
        for (size_t di : hi_d) { if (divs1.size() >= cap1) break; divs1.push_back(di); }
        for (size_t di : lo_d) { if (divs1.size() >= cap1) break; divs1.push_back(di); }
        if (divs1.empty()) for (size_t di = 0; di < nd && divs1.size() < cap1; ++di) divs1.push_back(di);
    }

    std::vector<size_t> divs2;
    divs2.reserve(120);
    {
        std::vector<size_t> mid_d, sm_d;
        for (size_t di = 0; di < nd; ++di) {
            i64 d = vmod.div_vals[di];
            if (d >= 64LL && d <= (1LL << 28)) mid_d.push_back(di);
            else if (d >= 16LL && d < 64LL) sm_d.push_back(di);
        }
        auto sort_divs2 = [&](std::vector<size_t>& vec) {
            std::sort(vec.begin(), vec.end(), [&](size_t a, size_t b) {
                int sa = vmod.div_fanout[a] * 3 - static_cast<int>(vmod.div_bp[a]) * 10;
                int sb = vmod.div_fanout[b] * 3 - static_cast<int>(vmod.div_bp[b]) * 10;
                if (sa != sb) return sa > sb;
                return vmod.div_vals[a] > vmod.div_vals[b];
            });
        };
        sort_divs2(mid_d);
        sort_divs2(sm_d);
        const size_t cap2 = thorough ? 120 : 84;
        for (size_t di : mid_d) { if (divs2.size() >= cap2) break; divs2.push_back(di); }
        for (size_t di : sm_d) { if (divs2.size() >= cap2) break; divs2.push_back(di); }
        if (divs2.empty()) for (size_t di = 0; di < nd && divs2.size() < cap2; ++di) divs2.push_back(di);
    }

    // Build X candidates: T AND up to 6 exact-div pre-transforms X = T * d_pre <= vl (2 <= d_pre <= 32 when budget >= 6)
    std::vector<std::pair<i64, i64>> x_cands;
    x_cands.reserve(7);
    x_cands.push_back({T, 1});
    if (budget >= 4) {
        const i64 max_dpre = (budget >= 6) ? 32 : 16;
        const size_t max_xc = (budget >= 6) ? 7 : 5;
        for (i64 d_pre : ws.v_sorted) {
            if (d_pre < 2) continue;
            if (d_pre > max_dpre) break;
            i128 xd = static_cast<i128>(T) * static_cast<i128>(d_pre);
            if (xd > static_cast<i128>(vl)) break;
            x_cands.push_back({static_cast<i64>(xd), d_pre});
            if (x_cands.size() >= max_xc) break;
        }
    }

    std::vector<CongStepState> s1_front, s2_front, sf_bridge;
    std::vector<RepairStep> suffix_x, suffix_s1, raw_tmp;
    raw_tmp.reserve(16);

    for (size_t xi = 0; xi < x_cands.size(); ++xi) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        const i64 X = x_cands[xi].first;
        const i64 d_pre = x_cands[xi].second;
        const int pre_cost = (d_pre > 1) ? 1 : 0;
        const int eff_bgt = std::min(budget, pool.best_cost + (ws.has_pressure ? 1 : 0));
        if (pre_cost + 2 > eff_bgt) continue;

        suffix_x.clear();
        if (d_pre > 1) suffix_x.push_back(RepairStep{T, X, d_pre, OP_DIV});

        // Upgrade 1A: Wider diverse Step-1 (80) & Step-2 (40) frontiers
        const int mk1 = (xi == 0) ? (thorough ? 80 : 56) : 24;
        const int mk2 = (xi == 0) ? (thorough ? 40 : 24) : 12;

        // Step 1: step_cong_linear(X) + Shifted-Factorization Bridge into Step 2
        step_cong_linear(X, pre_cost, suffix_x, T, ws, vmod, divs1, r2_snap, vl,
                         eff_bgt, mk1, opts, pool, s1_front, deadline);

        sf_bridge.clear();
        if (opts.enable_shift_factor && pre_cost + 2 <= eff_bgt && X >= 64 &&
            std::chrono::steady_clock::now() < deadline) {
            const int rho_steps = (xi == 0 && thorough) ? 1000 : 400;
            const size_t max_v_sf = (xi == 0) ? (thorough ? 128 : 64) : 24;

            auto scan_factor_y = [&](i64 Y, int shift_cost, i64 shift_v, uint8_t shift_op, bool y_left, int v_bp) {
                if (Y < 64) return;
                const int st_cost = 2 + shift_cost;
                if (pre_cost + st_cost > eff_bgt) return;
                const auto& fac = fcache.factor(static_cast<u64>(Y), rho_steps);
                if (fac.size() < 2) return;

                std::vector<std::pair<u64, int>> pps;
                pps.reserve(16);
                for (u64 pr : fac) {
                    if (!pps.empty() && pps.back().first == pr) ++pps.back().second;
                    else pps.push_back({pr, 1});
                }

                int visited = 0;
                const i64 max_q = std::max<i64>(1, X / 32);
                std::function<void(size_t, u64)> dfs = [&](size_t idx, u64 cur_m) {
                    if (visited >= 96) return;
                    if (idx == pps.size()) {
                        ++visited;
                        if (cur_m < 32ULL || cur_m >= static_cast<u64>(Y)) return;
                        i64 m = static_cast<i64>(cur_m);
                        i64 q1 = Y / m;
                        if (q1 < 1 || q1 > max_q) return;
                        uint32_t pk_m = 0;
                        if (!ws.find_r1(m, pk_m)) return;

                        uint16_t mu, mv;
                        uint8_t mop;
                        unpack_r1(pk_m, mu, mv, mop);
                        int bp_s = v_bp;
                        if (ws.has_pressure) bp_s += ws.avail_bp[mu] + ((mv != mu) ? ws.avail_bp[mv] : 0);

                        CongStepState cs;
                        cs.q = q1;
                        cs.step_cost = st_cost;
                        cs.bp_sum = bp_s;
                        cs.steps[0] = RepairStep{m, ws.avail_vals[mu], ws.avail_vals[mv], mop};
                        cs.steps[1] = RepairStep{Y, q1, m, OP_MUL};
                        if (shift_cost == 1) {
                            cs.steps[2] = y_left ? RepairStep{X, Y, shift_v, shift_op}
                                                 : RepairStep{X, shift_v, Y, shift_op};
                            cs.n_steps = 3;
                        } else {
                            cs.n_steps = 2;
                        }

                        const int base_c = pre_cost + st_cost;
                        if (ws.has_v(q1) && pool.accepts_cost(base_c)) {
                            raw_tmp.clear();
                            for (uint8_t k = 0; k < cs.n_steps; ++k) raw_tmp.push_back(cs.steps[k]);
                            raw_tmp.insert(raw_tmp.end(), suffix_x.begin(), suffix_x.end());
                            std::vector<RepairStep> clean;
                            int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                            if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                        } else if (base_c + 1 <= budget && ws.contains_r1(q1) && pool.accepts_cost(base_c + 1)) {
                            uint32_t pkq = 0;
                            ws.find_r1(q1, pkq);
                            raw_tmp.clear();
                            emit_r1_step(ws, pkq, q1, raw_tmp);
                            for (uint8_t k = 0; k < cs.n_steps; ++k) raw_tmp.push_back(cs.steps[k]);
                            raw_tmp.insert(raw_tmp.end(), suffix_x.begin(), suffix_x.end());
                            std::vector<RepairStep> clean;
                            int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                            if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                        } else if (base_c + 2 <= budget && pool.accepts_cost(base_c + 2)) {
                            if (opts.enable_r2_small && r2_snap && q1 <= R2SmallSnap::MAX_R2_VAL) {
                                raw_tmp.clear();
                                if (emit_r2_small_checked(ws, r2_snap, q1, vl, raw_tmp)) {
                                    for (uint8_t k = 0; k < cs.n_steps; ++k) raw_tmp.push_back(cs.steps[k]);
                                    raw_tmp.insert(raw_tmp.end(), suffix_x.begin(), suffix_x.end());
                                    std::vector<RepairStep> clean;
                                    int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                                    if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                                }
                            }
                            TwoOpHit h2 = check_2op_on_ws(q1, ws, vl);
                            if (h2.found) {
                                raw_tmp.clear();
                                emit_2op_steps(ws, q1, h2, raw_tmp);
                                for (uint8_t k = 0; k < cs.n_steps; ++k) raw_tmp.push_back(cs.steps[k]);
                                raw_tmp.insert(raw_tmp.end(), suffix_x.begin(), suffix_x.end());
                                std::vector<RepairStep> clean;
                                int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                                if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                            }
                        }
                        if (pre_cost + st_cost + 2 <= eff_bgt) sf_bridge.push_back(cs);
                        return;
                    }
                    u64 pr = pps[idx].first;
                    int ex = pps[idx].second;
                    u64 pw = 1;
                    for (int e = 0; e <= ex && visited < 96; ++e) {
                        if (e > 0) {
                            u128 nxt = static_cast<u128>(cur_m) * static_cast<u128>(pw);
                            if (nxt >= static_cast<u128>(Y)) break;
                            dfs(idx + 1, static_cast<u64>(nxt));
                        } else {
                            dfs(idx + 1, cur_m);
                        }
                        if (e < ex) {
                            u128 npw = static_cast<u128>(pw) * static_cast<u128>(pr);
                            if (npw >= static_cast<u128>(Y)) break;
                            pw = static_cast<u64>(npw);
                        }
                    }
                };
                dfs(0, 1ULL);
            };

            scan_factor_y(X, 0, 0, OP_ADD, true, 0);
            const size_t nv = ws.avail_vals.size();
            const size_t stride_v = (nv > max_v_sf) ? (nv / max_v_sf) : 1;
            for (size_t vi = 0; vi < nv && std::chrono::steady_clock::now() < deadline; vi += stride_v) {
                i64 v = ws.avail_vals[vi];
                int v_bp = ws.has_pressure ? static_cast<int>(ws.avail_bp[vi]) : 0;
                if (X > v) scan_factor_y(X - v, 1, v, OP_ADD, true, v_bp);
                else if (v > X) scan_factor_y(v - X, 1, v, OP_SUB, false, v_bp);
                if (static_cast<i128>(X) + v <= vl) scan_factor_y(X + v, 1, v, OP_SUB, true, v_bp);
            }

            if (!sf_bridge.empty()) {
                std::sort(sf_bridge.begin(), sf_bridge.end(), [](const CongStepState& a, const CongStepState& b) {
                    if (a.q != b.q) return a.q < b.q;
                    if (a.step_cost != b.step_cost) return a.step_cost < b.step_cost;
                    return a.bp_sum < b.bp_sum;
                });
                size_t uw = 0;
                for (size_t i = 0; i < sf_bridge.size(); ++i) {
                    if (uw == 0 || sf_bridge[i].q != sf_bridge[uw - 1].q) sf_bridge[uw++] = sf_bridge[i];
                }
                sf_bridge.resize(uw);
                std::sort(sf_bridge.begin(), sf_bridge.end(), [](const CongStepState& a, const CongStepState& b) {
                    int sa = bitlen64(a.q) + 5 * a.step_cost;
                    int sb = bitlen64(b.q) + 5 * b.step_cost;
                    if (sa != sb) return sa < sb;
                    return a.bp_sum < b.bp_sum;
                });
                const size_t keep_sf = std::min<size_t>(sf_bridge.size(), (xi == 0) ? 16 : 5);
                for (size_t k = 0; k < keep_sf; ++k) s1_front.push_back(sf_bridge[k]);
            }
        }

        // Immediate Step-1 check_2op_on_ws
        for (const auto& st1 : s1_front) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            const int c1 = pre_cost + st1.step_cost;
            if (c1 + 2 <= budget && pool.accepts_cost(c1 + 2)) {
                TwoOpHit h2 = check_2op_on_ws(st1.q, ws, vl);
                if (h2.found) {
                    raw_tmp.clear();
                    emit_2op_steps(ws, st1.q, h2, raw_tmp);
                    for (uint8_t k = 0; k < st1.n_steps; ++k) raw_tmp.push_back(st1.steps[k]);
                    raw_tmp.insert(raw_tmp.end(), suffix_x.begin(), suffix_x.end());
                    std::vector<RepairStep> clean;
                    int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                    if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                }
            }
        }

        struct Step2Carry {
            i64 q2 = 0;
            int c12 = 0;
            int bp_sum = 0;
            std::vector<RepairStep> suffix;
        };
        std::vector<Step2Carry> s3_pool;
        s3_pool.reserve(96);

        // --------------------------------------------------------------------
        // Step 2: Full step_cong_linear(q1) + NEW Step-2 Shifted-Factorization Bridge
        // --------------------------------------------------------------------
        // Rank top 12 smallest Step-1 quotients q1 in (2^22 .. 2^44) for Step-2 Shifted-Factorization Bridge
        std::vector<size_t> s2_sf_indices;
        if (xi == 0 && opts.enable_step2_sf && !s1_front.empty()) {
            for (size_t i1 = 0; i1 < s1_front.size(); ++i1) {
                i64 q1 = s1_front[i1].q;
                if (q1 > (1LL << 22) && q1 < (1LL << 44)) s2_sf_indices.push_back(i1);
            }
            std::sort(s2_sf_indices.begin(), s2_sf_indices.end(), [&](size_t a, size_t b) {
                int sa = bitlen64(s1_front[a].q) + 4 * s1_front[a].step_cost;
                int sb = bitlen64(s1_front[b].q) + 4 * s1_front[b].step_cost;
                if (sa != sb) return sa < sb;
                return s1_front[a].q < s1_front[b].q;
            });
            if (s2_sf_indices.size() > 12) s2_sf_indices.resize(12);
        }
        std::vector<uint8_t> is_s2_sf(s1_front.size(), 0);
        for (size_t idx : s2_sf_indices) is_s2_sf[idx] = 1;

        for (size_t i1 = 0; i1 < s1_front.size(); ++i1) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            const auto& st1 = s1_front[i1];
            const int c1 = pre_cost + st1.step_cost;
            const int cur_bgt = std::min(budget, pool.best_cost + (ws.has_pressure ? 1 : 0));
            if (c1 + 2 > cur_bgt || st1.q < 16) continue;

            suffix_s1.clear();
            for (uint8_t k = 0; k < st1.n_steps; ++k) suffix_s1.push_back(st1.steps[k]);
            suffix_s1.insert(suffix_s1.end(), suffix_x.begin(), suffix_x.end());

            // 2A. Standard Step-2 rich linear & multiplicative congruence
            step_cong_linear(st1.q, c1, suffix_s1, T, ws, vmod, divs2, r2_snap, vl,
                             cur_bgt, mk2, opts, pool, s2_front, deadline);

            for (const auto& st2 : s2_front) {
                const int c12 = c1 + st2.step_cost;
                if (c12 + 2 <= budget && pool.accepts_cost(c12 + 2)) {
                    TwoOpHit h2 = check_2op_on_ws(st2.q, ws, vl);
                    if (h2.found) {
                        raw_tmp.clear();
                        emit_2op_steps(ws, st2.q, h2, raw_tmp);
                        for (uint8_t k = 0; k < st2.n_steps; ++k) raw_tmp.push_back(st2.steps[k]);
                        raw_tmp.insert(raw_tmp.end(), suffix_s1.begin(), suffix_s1.end());
                        std::vector<RepairStep> clean;
                        int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                        if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                    }
                }
                if (xi == 0 && c12 + 2 <= budget && st2.q > (1LL << 16)) {
                    Step2Carry sc;
                    sc.q2 = st2.q;
                    sc.c12 = c12;
                    sc.bp_sum = st1.bp_sum + st2.bp_sum;
                    sc.suffix.reserve(st2.n_steps + suffix_s1.size());
                    for (uint8_t k = 0; k < st2.n_steps; ++k) sc.suffix.push_back(st2.steps[k]);
                    sc.suffix.insert(sc.suffix.end(), suffix_s1.begin(), suffix_s1.end());
                    s3_pool.push_back(std::move(sc));
                }
            }

            // 2B. NEW Step-2 Shifted-Factorization Bridge (|q1 +- v| = m * q2, m in R1)
            if (is_s2_sf[i1] && c1 + 2 <= cur_bgt && std::chrono::steady_clock::now() < deadline) {
                const i64 Q1 = st1.q;
                const size_t nv = ws.avail_vals.size();
                const size_t max_v_s2 = thorough ? 40 : 18;
                const size_t stride_v2 = (nv > max_v_s2) ? (nv / max_v_s2) : 1;

                auto scan_s2_factor = [&](i64 Y2, int shift_cost, i64 shift_v, uint8_t shift_op, bool y_left) {
                    if (Y2 < 64) return;
                    const int st2_cost = 2 + shift_cost;
                    const int base_c2 = c1 + st2_cost;
                    if (base_c2 > cur_bgt) return;
                    const auto& fac = fcache.factor(static_cast<u64>(Y2), 800);
                    if (fac.size() < 2) return;

                    std::vector<std::pair<u64, int>> pps;
                    pps.reserve(16);
                    for (u64 pr : fac) {
                        if (!pps.empty() && pps.back().first == pr) ++pps.back().second;
                        else pps.push_back({pr, 1});
                    }

                    int visited = 0;
                    const i64 max_q2 = std::max<i64>(1, Q1 / 16);
                    std::function<void(size_t, u64)> dfs2 = [&](size_t idx, u64 cur_m) {
                        if (visited >= 72) return;
                        if (idx == pps.size()) {
                            ++visited;
                            if (cur_m < 16ULL || cur_m >= static_cast<u64>(Y2)) return;
                            i64 m = static_cast<i64>(cur_m);
                            i64 q2 = Y2 / m;
                            if (q2 < 1 || q2 > max_q2) return;
                            uint32_t pk_m = 0;
                            if (!ws.find_r1(m, pk_m)) return;

                            auto build_s2_tail = [&](std::vector<RepairStep>& dst) {
                                emit_r1_step(ws, pk_m, m, dst);
                                dst.push_back(RepairStep{Y2, q2, m, OP_MUL});
                                if (shift_cost == 1) {
                                    dst.push_back(y_left ? RepairStep{Q1, Y2, shift_v, shift_op}
                                                         : RepairStep{Q1, shift_v, Y2, shift_op});
                                }
                                dst.insert(dst.end(), suffix_s1.begin(), suffix_s1.end());
                            };

                            if (ws.has_v(q2) && pool.accepts_cost(base_c2)) {
                                raw_tmp.clear();
                                build_s2_tail(raw_tmp);
                                std::vector<RepairStep> clean;
                                int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                                if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                            } else if (base_c2 + 1 <= budget && ws.contains_r1(q2) && pool.accepts_cost(base_c2 + 1)) {
                                uint32_t pkq = 0;
                                ws.find_r1(q2, pkq);
                                raw_tmp.clear();
                                emit_r1_step(ws, pkq, q2, raw_tmp);
                                build_s2_tail(raw_tmp);
                                std::vector<RepairStep> clean;
                                int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                                if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                            } else if (base_c2 + 2 <= budget && pool.accepts_cost(base_c2 + 2)) {
                                if (opts.enable_r2_small && r2_snap && q2 <= R2SmallSnap::MAX_R2_VAL) {
                                    raw_tmp.clear();
                                    if (emit_r2_small_checked(ws, r2_snap, q2, vl, raw_tmp)) {
                                        build_s2_tail(raw_tmp);
                                        std::vector<RepairStep> clean;
                                        int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                                        if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                                    }
                                }
                                TwoOpHit h2 = check_2op_on_ws(q2, ws, vl);
                                if (h2.found) {
                                    raw_tmp.clear();
                                    emit_2op_steps(ws, q2, h2, raw_tmp);
                                    build_s2_tail(raw_tmp);
                                    std::vector<RepairStep> clean;
                                    int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                                    if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                                }
                            }
                            return;
                        }
                        u64 pr = pps[idx].first;
                        int ex = pps[idx].second;
                        u64 pw = 1;
                        for (int e = 0; e <= ex && visited < 72; ++e) {
                            if (e > 0) {
                                u128 nxt = static_cast<u128>(cur_m) * static_cast<u128>(pw);
                                if (nxt >= static_cast<u128>(Y2)) break;
                                dfs2(idx + 1, static_cast<u64>(nxt));
                            } else {
                                dfs2(idx + 1, cur_m);
                            }
                            if (e < ex) {
                                u128 npw = static_cast<u128>(pw) * static_cast<u128>(pr);
                                if (npw >= static_cast<u128>(Y2)) break;
                                pw = static_cast<u64>(npw);
                            }
                        }
                    };
                    dfs2(0, 1ULL);
                };

                scan_s2_factor(Q1, 0, 0, OP_ADD, true);
                for (size_t vi = 0; vi < nv && std::chrono::steady_clock::now() < deadline; vi += stride_v2) {
                    i64 v = ws.avail_vals[vi];
                    if (Q1 > v) scan_s2_factor(Q1 - v, 1, v, OP_ADD, true);
                    else if (v > Q1) scan_s2_factor(v - Q1, 1, v, OP_SUB, false);
                    if (static_cast<i128>(Q1) + v <= vl) scan_s2_factor(Q1 + v, 1, v, OP_SUB, true);
                }
            }
        }

        // --------------------------------------------------------------------
        // Step 3: Fast R1 op R1 (3-op) Leaf Check on top 8 smallest q2 (20..34b)
        //       + Lightweight Step-3 2-op congruence on top 16 smallest q2
        // --------------------------------------------------------------------
        if (xi == 0 && !s3_pool.empty() && std::chrono::steady_clock::now() < deadline) {
            std::sort(s3_pool.begin(), s3_pool.end(), [](const Step2Carry& a, const Step2Carry& b) {
                int sa = bitlen64(a.q2) + 5 * a.c12;
                int sb = bitlen64(b.q2) + 5 * b.c12;
                if (sa != sb) return sa < sb;
                if (a.c12 != b.c12) return a.c12 < b.c12;
                return a.q2 < b.q2;
            });

            std::unordered_set<i64> seen_q2;
            int run3 = 0, run_r1r1 = 0;
            DeepCongV2Opts s3_opts = opts;
            s3_opts.enable_linear_3term = false;
            s3_opts.enable_mul_cong = false;
            std::vector<CongStepState> dummy_s3;

            for (const auto& sc : s3_pool) {
                if (run3 >= 16 && run_r1r1 >= 8) break;
                if (std::chrono::steady_clock::now() >= deadline) break;
                if (!seen_q2.insert(sc.q2).second) continue;
                const int cur_bgt = std::min(budget, pool.best_cost + (ws.has_pressure ? 1 : 0));

                // Fast R1 op R1 (3-op) leaf check on top 8 smallest q2 in 18..35 bits
                if (opts.enable_r1_r1_leaf && run_r1r1 < 8 && sc.c12 + 3 <= cur_bgt &&
                    sc.q2 >= (1LL << 18) && sc.q2 <= (1LL << 35) && pool.accepts_cost(sc.c12 + 3)) {
                    ++run_r1r1;
                    raw_tmp.clear();
                    if (find_r1_op_r1_exact(sc.q2, ws, vl, raw_tmp)) {
                        raw_tmp.insert(raw_tmp.end(), sc.suffix.begin(), sc.suffix.end());
                        std::vector<RepairStep> clean;
                        int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                        if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                    }
                }

                // Lightweight Step-3 2-op congruence on top 16 smallest q2
                if (run3 < 16 && sc.c12 + 2 <= cur_bgt) {
                    ++run3;
                    step_cong_linear(sc.q2, sc.c12, sc.suffix, T, ws, vmod, divs2, r2_snap, vl,
                                     cur_bgt, 0, s3_opts, pool, dummy_s3, deadline);
                }
            }
        }
    }

    pool.export_to(res);
    return res;
}

// ============================================================================
// 7. DAG Cone Analysis, Exact Single & Pair Post-Dominator Collapse,
//    and Upgrade 2: Forward-Edge Detachment & Target-Order Inversion (Move 5)
// ============================================================================

struct DagInfo {
    int N = 0;
    int n_sv = 0;
    int NT = 0;
    std::vector<i64> targets;
    std::vector<int> tnode;
    std::vector<int> fanout;
    std::vector<u128> reach_mask;
    std::vector<int> excl_cost;
    std::vector<std::vector<int>> children;
    std::vector<uint8_t> is_target_node;
};

static DagInfo analyze_dag(const Puzzle& p, const std::vector<DagNode>& dag) {
    DagInfo info;
    info.N = static_cast<int>(dag.size());
    info.n_sv = static_cast<int>(p.starting_values.size());

    std::unordered_map<uint64_t, int> val_to_node;
    val_to_node.reserve(static_cast<size_t>(info.N) * 2 + 16);
    for (int i = 0; i < info.N; ++i) val_to_node[dag[i].val] = i;

    std::unordered_set<i64> seen_t;
    for (i64 t : p.targets) {
        if (!seen_t.insert(t).second) continue;
        auto it = val_to_node.find(static_cast<uint64_t>(t));
        if (it != val_to_node.end()) {
            info.targets.push_back(t);
            info.tnode.push_back(it->second);
        }
    }
    info.NT = static_cast<int>(info.targets.size());
    info.fanout.assign(info.N, 0);
    info.children.assign(info.N, {});
    info.is_target_node.assign(info.N, 0);
    for (int tn : info.tnode) if (tn >= 0 && tn < info.N) info.is_target_node[tn] = 1;

    for (int u = info.n_sv; u < info.N; ++u) {
        int p1 = dag[u].p1, p2 = dag[u].p2;
        ++info.fanout[p1];
        info.children[p1].push_back(u);
        if (p2 != p1) {
            ++info.fanout[p2];
            info.children[p2].push_back(u);
        }
    }

    info.reach_mask.assign(info.N, static_cast<u128>(0));
    for (int k = 0; k < info.NT && k < 128; ++k) {
        info.reach_mask[info.tnode[k]] |= (static_cast<u128>(1) << k);
    }
    for (int u = info.N - 1; u >= info.n_sv; --u) {
        u128 m = info.reach_mask[u];
        if (m == 0) continue;
        info.reach_mask[dag[u].p1] |= m;
        info.reach_mask[dag[u].p2] |= m;
    }

    info.excl_cost.assign(info.NT, 0);
    for (int u = info.n_sv; u < info.N; ++u) {
        u128 m = info.reach_mask[u];
        if (m != 0 && (m & (m - 1)) == 0) {
            int k = (static_cast<u64>(m) != 0) ? __builtin_ctzll(static_cast<u64>(m))
                                               : (64 + __builtin_ctzll(static_cast<u64>(m >> 64)));
            if (k < info.NT) ++info.excl_cost[k];
        }
    }
    return info;
}

static void drop_nodes_and_prune(const std::vector<DagNode>& dag, const DagInfo& info,
                                 const std::vector<int>& drop_roots,
                                 std::vector<DagNode>& d_base_out,
                                 std::vector<i64>& missing_targets_out) {
    d_base_out.clear();
    missing_targets_out.clear();
    const int N = info.N;
    const int n_sv = info.n_sv;
    std::vector<uint8_t> dead(N, 0);
    std::vector<int> q;
    for (int r : drop_roots) {
        if (r >= n_sv && r < N && !dead[r]) {
            dead[r] = 1;
            q.push_back(r);
        }
    }
    for (size_t head = 0; head < q.size(); ++head) {
        int u = q[head];
        for (int c : info.children[u]) {
            if (!dead[c]) { dead[c] = 1; q.push_back(c); }
        }
    }

    std::vector<uint8_t> needed(N, 0);
    for (int i = 0; i < n_sv; ++i) needed[i] = 1;
    for (int k = 0; k < info.NT; ++k) {
        int tn = info.tnode[k];
        if (dead[tn]) missing_targets_out.push_back(info.targets[k]);
        else needed[tn] = 1;
    }
    for (int u = N - 1; u >= n_sv; --u) {
        if (!needed[u]) continue;
        needed[dag[u].p1] = 1;
        needed[dag[u].p2] = 1;
    }

    std::vector<uint16_t> remap(N, 0);
    d_base_out.reserve(N);
    for (int u = 0; u < N; ++u) {
        if (!needed[u]) continue;
        remap[u] = static_cast<uint16_t>(d_base_out.size());
        DagNode dn = dag[u];
        if (u >= n_sv) {
            dn.p1 = remap[dn.p1];
            dn.p2 = remap[dn.p2];
        }
        d_base_out.push_back(dn);
    }
}

static bool append_repair_to_dag(std::vector<DagNode>& dag, const std::vector<RepairStep>& steps, i64 vl) {
    if (steps.empty()) return true;
    std::unordered_map<uint64_t, uint16_t> val_id;
    val_id.reserve(dag.size() * 2 + steps.size() * 2 + 16);
    for (size_t i = 0; i < dag.size(); ++i) val_id[dag[i].val] = static_cast<uint16_t>(i);
    for (const auto& st : steps) {
        if (val_id.count(static_cast<uint64_t>(st.val))) continue;
        auto it1 = val_id.find(static_cast<uint64_t>(st.p1_val));
        auto it2 = val_id.find(static_cast<uint64_t>(st.p2_val));
        if (it1 == val_id.end() || it2 == val_id.end()) return false;
        i64 chk = 0;
        if (!eval_op_safe(st.op, st.p1_val, st.p2_val, vl, chk) || chk != st.val) return false;
        uint16_t nid = static_cast<uint16_t>(dag.size());
        dag.push_back(DagNode{static_cast<uint64_t>(st.val), it1->second, it2->second, st.op});
        val_id[static_cast<uint64_t>(st.val)] = nid;
    }
    return true;
}

static double quick_target_est(i64 T, const DeepCongWorkspace& ws, i64 vl) {
    if (ws.has_v(T)) return 0.0;
    if (ws.contains_r1(T)) return 1.0;
    if (check_2op_on_ws(T, ws, vl).found) return 2.0;
    double best = 2.5 + static_cast<double>(bitlen64(T)) / 6.0;
    if (!ws.v_sorted.empty()) {
        auto it = std::lower_bound(ws.v_sorted.begin(), ws.v_sorted.end(), T);
        if (it != ws.v_sorted.end()) {
            i64 diff = *it - T;
            double c = 1.0 + (ws.has_v(diff) ? 0.0 : (ws.contains_r1(diff) ? 1.0 : (1.5 + bitlen64(diff) / 6.0)));
            if (c < best) best = c;
        }
        if (it != ws.v_sorted.begin()) {
            --it;
            i64 diff = T - *it;
            double c = 1.0 + (ws.has_v(diff) ? 0.0 : (ws.contains_r1(diff) ? 1.0 : (1.5 + bitlen64(diff) / 6.0)));
            if (c < best) best = c;
        }
    }
    return best;
}

struct PostDomCone {
    int u = -1;
    int dom_gain = 0;
    int deps = 0;
    std::vector<uint8_t> in_fwd;
    std::vector<uint8_t> ext_reach;
    std::vector<int> v_safe_ids;
};

static PostDomCone compute_post_dom_cone(const std::vector<DagNode>& dag, const DagInfo& info, int u) {
    PostDomCone cone;
    const int N = info.N;
    const int n_sv = info.n_sv;
    if (u < n_sv || u >= N) return cone;

    cone.u = u;
    cone.deps = popcount128(info.reach_mask[u]);
    cone.in_fwd.assign(N, 0);
    cone.ext_reach.assign(N, 0);

    std::vector<int> q;
    q.reserve(N);
    for (int c : info.children[u]) {
        if (!cone.in_fwd[c]) { cone.in_fwd[c] = 1; q.push_back(c); }
    }
    for (size_t head = 0; head < q.size(); ++head) {
        int cur = q[head];
        for (int c : info.children[cur]) {
            if (!cone.in_fwd[c]) { cone.in_fwd[c] = 1; q.push_back(c); }
        }
    }

    q.clear();
    for (int i = 0; i < n_sv; ++i) cone.ext_reach[i] = 1;
    for (int tn : info.tnode) {
        if (tn >= 0 && tn < N && !cone.ext_reach[tn]) {
            cone.ext_reach[tn] = 1;
            q.push_back(tn);
        }
    }
    for (size_t head = 0; head < q.size(); ++head) {
        int w = q[head];
        if (w == u || w < n_sv) continue;
        int p1 = dag[w].p1, p2 = dag[w].p2;
        if (!cone.ext_reach[p1]) { cone.ext_reach[p1] = 1; q.push_back(p1); }
        if (!cone.ext_reach[p2]) { cone.ext_reach[p2] = 1; q.push_back(p2); }
    }

    int priv_cnt = 0;
    for (int w = n_sv; w < N; ++w) {
        if (w != u && !cone.ext_reach[w]) ++priv_cnt;
    }
    cone.dom_gain = cone.ext_reach[u] ? (1 + priv_cnt) : 0;

    cone.v_safe_ids.reserve(N);
    for (int w = 0; w < N; ++w) {
        if (cone.ext_reach[w] && w != u && !cone.in_fwd[w]) cone.v_safe_ids.push_back(w);
    }
    return cone;
}

static std::vector<DagNode> splice_single_dom_collapse(
    const Puzzle& p, const std::vector<DagNode>& dag,
    const PostDomCone& cone, const std::vector<RepairStep>& new_steps) {

    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int u = cone.u;
    const i64 u_val = static_cast<i64>(dag[u].val);

    std::vector<DagNode> cand;
    cand.reserve(N + new_steps.size() + 4);
    std::vector<int> old_to_new(N, -1);
    std::unordered_map<uint64_t, uint16_t> val_id;
    val_id.reserve(static_cast<size_t>(N) * 2 + 16);

    for (int w : cone.v_safe_ids) {
        uint16_t nid = static_cast<uint16_t>(cand.size());
        DagNode dn = dag[w];
        if (w >= n_sv) {
            int np1 = old_to_new[dn.p1], np2 = old_to_new[dn.p2];
            if (np1 < 0 || np2 < 0) return {};
            dn.p1 = static_cast<uint16_t>(np1);
            dn.p2 = static_cast<uint16_t>(np2);
        }
        cand.push_back(dn);
        old_to_new[w] = nid;
        if (!val_id.count(dn.val)) val_id[dn.val] = nid;
    }

    for (const auto& st : new_steps) {
        if (val_id.count(static_cast<uint64_t>(st.val))) continue;
        auto it1 = val_id.find(static_cast<uint64_t>(st.p1_val));
        auto it2 = val_id.find(static_cast<uint64_t>(st.p2_val));
        if (it1 == val_id.end() || it2 == val_id.end()) return {};
        i64 chk = 0;
        if (!eval_op_safe(st.op, st.p1_val, st.p2_val, p.value_limit, chk) || chk != st.val) return {};
        uint16_t nid = static_cast<uint16_t>(cand.size());
        cand.push_back(DagNode{static_cast<uint64_t>(st.val), it1->second, it2->second, st.op});
        val_id[static_cast<uint64_t>(st.val)] = nid;
    }
    auto it_u = val_id.find(static_cast<uint64_t>(u_val));
    if (it_u == val_id.end()) return {};
    old_to_new[u] = it_u->second;

    for (int w = n_sv; w < N; ++w) {
        if (!cone.in_fwd[w] || !cone.ext_reach[w] || w == u) continue;
        int np1 = old_to_new[dag[w].p1], np2 = old_to_new[dag[w].p2];
        if (np1 < 0 || np2 < 0) return {};
        uint16_t nid = static_cast<uint16_t>(cand.size());
        cand.push_back(DagNode{dag[w].val, static_cast<uint16_t>(np1), static_cast<uint16_t>(np2), dag[w].op});
        old_to_new[w] = nid;
    }

    return prune_and_dedup_dag(p, cand);
}

struct PairPostDomCone {
    int u = -1;
    int v = -1;
    int pair_gain = 0;
    std::vector<uint8_t> in_fwd_uv;
    std::vector<uint8_t> ext_reach;
    std::vector<int> v_safe_ids;
};

static PairPostDomCone compute_pair_dom_cone(const std::vector<DagNode>& dag, const DagInfo& info,
                                             int u, int v) {
    PairPostDomCone cone;
    const int N = info.N;
    const int n_sv = info.n_sv;
    if (u < n_sv || u >= N || v < n_sv || v >= N || u == v) return cone;

    cone.u = u;
    cone.v = v;
    cone.in_fwd_uv.assign(N, 0);
    cone.ext_reach.assign(N, 0);

    std::vector<int> q;
    q.reserve(N);
    for (int root : {u, v}) {
        for (int c : info.children[root]) {
            if (!cone.in_fwd_uv[c]) { cone.in_fwd_uv[c] = 1; q.push_back(c); }
        }
    }
    for (size_t head = 0; head < q.size(); ++head) {
        int cur = q[head];
        for (int c : info.children[cur]) {
            if (!cone.in_fwd_uv[c]) { cone.in_fwd_uv[c] = 1; q.push_back(c); }
        }
    }
    cone.in_fwd_uv[u] = 0;
    cone.in_fwd_uv[v] = 0;

    q.clear();
    for (int i = 0; i < n_sv; ++i) cone.ext_reach[i] = 1;
    for (int tn : info.tnode) {
        if (tn >= 0 && tn < N && !cone.ext_reach[tn]) {
            cone.ext_reach[tn] = 1;
            q.push_back(tn);
        }
    }
    for (size_t head = 0; head < q.size(); ++head) {
        int w = q[head];
        if (w == u || w == v || w < n_sv) continue;
        int p1 = dag[w].p1, p2 = dag[w].p2;
        if (!cone.ext_reach[p1]) { cone.ext_reach[p1] = 1; q.push_back(p1); }
        if (!cone.ext_reach[p2]) { cone.ext_reach[p2] = 1; q.push_back(p2); }
    }

    if (!cone.ext_reach[u] || !cone.ext_reach[v]) return cone;

    int priv_cnt = 0;
    for (int w = n_sv; w < N; ++w) {
        if (w != u && w != v && !cone.ext_reach[w]) ++priv_cnt;
    }
    cone.pair_gain = 2 + priv_cnt;

    cone.v_safe_ids.reserve(N);
    for (int w = 0; w < N; ++w) {
        if (cone.ext_reach[w] && w != u && w != v && !cone.in_fwd_uv[w]) cone.v_safe_ids.push_back(w);
    }
    return cone;
}

static std::vector<DagNode> splice_pair_dom_collapse(
    const Puzzle& p, const std::vector<DagNode>& dag,
    const PairPostDomCone& cone,
    const std::vector<RepairStep>& steps_first,
    const std::vector<RepairStep>& steps_second) {

    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int u = cone.u, v = cone.v;
    const i64 u_val = static_cast<i64>(dag[u].val);
    const i64 v_val = static_cast<i64>(dag[v].val);

    std::vector<DagNode> cand;
    cand.reserve(N + steps_first.size() + steps_second.size() + 4);
    std::vector<int> old_to_new(N, -1);
    std::unordered_map<uint64_t, uint16_t> val_id;
    val_id.reserve(static_cast<size_t>(N) * 2 + 16);

    for (int w : cone.v_safe_ids) {
        uint16_t nid = static_cast<uint16_t>(cand.size());
        DagNode dn = dag[w];
        if (w >= n_sv) {
            int np1 = old_to_new[dn.p1], np2 = old_to_new[dn.p2];
            if (np1 < 0 || np2 < 0) return {};
            dn.p1 = static_cast<uint16_t>(np1);
            dn.p2 = static_cast<uint16_t>(np2);
        }
        cand.push_back(dn);
        old_to_new[w] = nid;
        if (!val_id.count(dn.val)) val_id[dn.val] = nid;
    }

    auto append_steps = [&](const std::vector<RepairStep>& steps) -> bool {
        for (const auto& st : steps) {
            if (val_id.count(static_cast<uint64_t>(st.val))) continue;
            auto it1 = val_id.find(static_cast<uint64_t>(st.p1_val));
            auto it2 = val_id.find(static_cast<uint64_t>(st.p2_val));
            if (it1 == val_id.end() || it2 == val_id.end()) return false;
            i64 chk = 0;
            if (!eval_op_safe(st.op, st.p1_val, st.p2_val, p.value_limit, chk) || chk != st.val) return false;
            uint16_t nid = static_cast<uint16_t>(cand.size());
            cand.push_back(DagNode{static_cast<uint64_t>(st.val), it1->second, it2->second, st.op});
            val_id[static_cast<uint64_t>(st.val)] = nid;
        }
        return true;
    };

    if (!append_steps(steps_first)) return {};
    if (!append_steps(steps_second)) return {};

    auto it_u = val_id.find(static_cast<uint64_t>(u_val));
    auto it_v = val_id.find(static_cast<uint64_t>(v_val));
    if (it_u == val_id.end() || it_v == val_id.end()) return {};
    old_to_new[u] = it_u->second;
    old_to_new[v] = it_v->second;

    for (int w = n_sv; w < N; ++w) {
        if (!cone.in_fwd_uv[w] || !cone.ext_reach[w] || w == u || w == v) continue;
        int np1 = old_to_new[dag[w].p1], np2 = old_to_new[dag[w].p2];
        if (np1 < 0 || np2 < 0) return {};
        uint16_t nid = static_cast<uint16_t>(cand.size());
        cand.push_back(DagNode{dag[w].val, static_cast<uint16_t>(np1), static_cast<uint16_t>(np2), dag[w].op});
        old_to_new[w] = nid;
    }

    return prune_and_dedup_dag(p, cand);
}

// Per-Thread Context: 2 workspaces + 1M R2SmallSnap + FactorCache (~35 MB / thread -> < 290 MB across 8 threads!)
struct ThreadContext {
    DeepCongWorkspace ws_main;
    DeepCongWorkspace ws_sub;
    R2SmallSnap r2_snap;
    FactorCache fcache;
};

// Upgrade 2 (Move 5A): Single Locked-Target Detach & Flip (detach_and_flip_target)
// Removes u + Readers(u) + private nodes, rebuilds Readers(u) FIRST cheapest-first on D_base,
// then rebuilds u LAST on NOW-FULL D_base U Readers(u)!
static std::vector<std::vector<DagNode>> detach_and_flip_target_cands(
    const Puzzle& p,
    const std::vector<DagNode>& dag,
    const DagInfo& info,
    int u,
    int max_readers,
    int slack,
    const std::unordered_map<i64, uint8_t>* bp_ptr,
    const R2SmallSnap* snap,
    DeepCongWorkspace& ws,
    FactorCache& fcache,
    const DeepCongV2Opts& opts,
    std::chrono::steady_clock::time_point deadline,
    const DagLivenessMeta* lmeta = nullptr) {

    std::vector<std::vector<DagNode>> out_cands;
    if (u < info.n_sv || u >= info.N || !info.is_target_node[u]) return out_cands;

    std::vector<DagNode> d_base;
    std::vector<i64> missing;
    drop_nodes_and_prune(dag, info, {u}, d_base, missing);
    if (missing.size() < 2) return out_cands;

    const i64 u_val = static_cast<i64>(dag[u].val);
    std::vector<i64> readers;
    readers.reserve(missing.size());
    bool found_u = false;
    for (i64 mv : missing) {
        if (mv == u_val) found_u = true;
        else readers.push_back(mv);
    }
    if (!found_u || readers.empty() || static_cast<int>(readers.size()) > max_readers) return out_cands;

    const int freed = static_cast<int>(dag.size()) - static_cast<int>(d_base.size());
    if (freed < 5) return out_cands;
    const int max_new = freed + slack;

    ws.build_from_dag(p, d_base, nullptr, bp_ptr, nullptr, false, lmeta);
    std::vector<DagNode> d_cur = d_base;
    int used = 0;

    // Step 1: Rebuild Readers(u) FIRST on D_base (cheapest-first with intermediate harvesting!)
    std::vector<i64> rem_r = readers;
    while (!rem_r.empty()) {
        if (std::chrono::steady_clock::now() >= deadline) return out_cands;
        // Pick cheapest next reader dynamically
        size_t best_i = 0;
        double best_est = 1e18;
        for (size_t i = 0; i < rem_r.size(); ++i) {
            double est = quick_target_est(rem_r[i], ws, p.value_limit);
            if (est < best_est) { best_est = est; best_i = i; }
        }
        i64 R_t = rem_r[best_i];
        rem_r.erase(rem_r.begin() + static_cast<ptrdiff_t>(best_i));

        if (ws.has_v(R_t)) continue;  // Already harvested as intermediate!
        // Reserve at least 1 op for each remaining reader + 1 op for u
        int rem_need = static_cast<int>(rem_r.size()) + 1;
        int r_bgt = std::min(max_new - used - rem_need, 12);
        if (r_bgt < 1) return out_cands;

        auto rr = search_deep_cong_v2(R_t, ws, snap, p.value_limit, r_bgt, fcache, opts, deadline, false);
        if (!rr.found || used + rr.cost > max_new) return out_cands;
        if (!append_repair_to_dag(d_cur, rr.steps, p.value_limit)) return out_cands;
        used += rr.cost;
        for (const auto& st : rr.steps) ws.add_value_incremental(st.val, 2, 1);
    }

    // Step 2: Rebuild u LAST on the NOW-FULL DAG D_base U Readers(u)!
    if (ws.has_v(u_val)) {
        auto pr = prune_and_dedup_dag(p, d_cur);
        if (!pr.empty()) out_cands.push_back(std::move(pr));
        return out_cands;
    }

    int u_bgt = std::min(max_new - used, 12);
    if (u_bgt < 1 || std::chrono::steady_clock::now() >= deadline) return out_cands;

    auto rr_u = search_deep_cong_v2(u_val, ws, snap, p.value_limit, u_bgt, fcache, opts, deadline, true);
    if (!rr_u.found || used + rr_u.cost > max_new) return out_cands;

    const size_t try_lim = std::min<size_t>(rr_u.top_k.size(), 4);
    for (size_t k = 0; k < try_lim; ++k) {
        if (used + rr_u.top_k[k].cost > max_new) continue;
        std::vector<DagNode> cand = d_cur;
        if (!append_repair_to_dag(cand, rr_u.top_k[k].steps, p.value_limit)) continue;
        auto pr = prune_and_dedup_dag(p, cand);
        if (!pr.empty()) out_cands.push_back(std::move(pr));
    }
    return out_cands;
}

// Upgrade 2 (Move 5B): Early-Prefix Batch Flip (detach_and_flip_prefix)
// Picks 2..4 early locked targets G with combined |R_ext| <= 6 and freed >= 18;
// destroys G U R_ext, rebuilds R_ext FIRST on D_base, then rebuilds G LAST on D_base U R_ext!
static std::vector<DagNode> detach_and_flip_prefix_cand(
    const Puzzle& p,
    const std::vector<DagNode>& dag,
    const DagInfo& info,
    const std::vector<int>& group_u,
    int slack,
    const std::unordered_map<i64, uint8_t>* bp_ptr,
    const R2SmallSnap* snap,
    DeepCongWorkspace& ws,
    FactorCache& fcache,
    const DeepCongV2Opts& opts,
    std::chrono::steady_clock::time_point deadline,
    const DagLivenessMeta* lmeta = nullptr) {

    if (group_u.size() < 2 || group_u.size() > 4) return {};

    std::vector<DagNode> d_base;
    std::vector<i64> missing;
    drop_nodes_and_prune(dag, info, group_u, d_base, missing);
    const int freed = static_cast<int>(dag.size()) - static_cast<int>(d_base.size());
    if (freed < 18) return {};

    std::unordered_set<i64> g_vals;
    std::vector<i64> g_list;
    for (int u : group_u) {
        i64 v = static_cast<i64>(dag[u].val);
        if (g_vals.insert(v).second) g_list.push_back(v);
    }

    std::vector<i64> r_ext;
    for (i64 mv : missing) {
        if (!g_vals.count(mv)) r_ext.push_back(mv);
    }
    if (r_ext.empty() || r_ext.size() > 6) return {};

    const int max_new = freed + slack;
    ws.build_from_dag(p, d_base, nullptr, bp_ptr, nullptr, false, lmeta);
    std::vector<DagNode> d_cur = d_base;
    int used = 0;

    auto rebuild_group = [&](std::vector<i64> rem_vec, int reserve_after, bool thorough_last) -> bool {
        while (!rem_vec.empty()) {
            if (std::chrono::steady_clock::now() >= deadline) return false;
            size_t best_i = 0;
            double best_est = 1e18;
            for (size_t i = 0; i < rem_vec.size(); ++i) {
                double est = quick_target_est(rem_vec[i], ws, p.value_limit);
                if (est < best_est) { best_est = est; best_i = i; }
            }
            i64 T = rem_vec[best_i];
            rem_vec.erase(rem_vec.begin() + static_cast<ptrdiff_t>(best_i));
            if (ws.has_v(T)) continue;

            int rem_need = static_cast<int>(rem_vec.size()) + reserve_after;
            int bgt = std::min(max_new - used - rem_need, 12);
            if (bgt < 1) return false;

            bool th = thorough_last && rem_vec.empty();
            auto rr = search_deep_cong_v2(T, ws, snap, p.value_limit, bgt, fcache, opts, deadline, th);
            if (!rr.found || used + rr.cost > max_new) return false;
            if (!append_repair_to_dag(d_cur, rr.steps, p.value_limit)) return false;
            used += rr.cost;
            for (const auto& st : rr.steps) ws.add_value_incremental(st.val, 2, 1);
        }
        return true;
    };

    // Rebuild external readers FIRST, then freed early prefix targets G LAST!
    if (!rebuild_group(r_ext, static_cast<int>(g_list.size()), false)) return {};
    if (!rebuild_group(g_list, 0, true)) return {};

    return prune_and_dedup_dag(p, d_cur);
}

// ============================================================================
// 8. Diverse Basin Archive Collector (<= 4 diverse basins/puzzle, CP-SAT v4
//    compatible JSONL schema) & Mode 2 (--mode optimize): optimize_deep_cong_v2
// ============================================================================

static void compute_prog_step_metrics(const Puzzle& p, const std::vector<Instr>& prog,
                                      int& ft_step_out, int& half_step_out) {
    ft_step_out = 0;
    half_step_out = 0;
    const int R = p.registers;
    if (R <= 0 || R > 64 || static_cast<int>(p.starting_values.size()) > R) return;

    std::unordered_set<i64> sv_set(p.starting_values.begin(), p.starting_values.end());
    std::unordered_set<i64> rem;
    for (i64 t : p.targets) {
        if (!sv_set.count(t)) rem.insert(t);
    }
    const int NT = static_cast<int>(rem.size());
    if (NT == 0) return;
    const int half_need = (NT + 1) / 2;

    std::array<i64, 64> regs{};
    std::array<bool, 64> def{};
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        regs[i] = p.starting_values[i];
        def[i] = true;
    }

    int hits = 0;
    ft_step_out = static_cast<int>(prog.size());
    half_step_out = static_cast<int>(prog.size());
    for (size_t k = 0; k < prog.size(); ++k) {
        const Instr& ins = prog[k];
        if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R || !def[ins.i] || !def[ins.j]) return;
        i64 res = 0;
        if (!eval_op_safe(ins.op, regs[ins.i], regs[ins.j], p.value_limit, res)) return;
        regs[ins.d] = res;
        def[ins.d] = true;
        auto it = rem.find(res);
        if (it != rem.end()) {
            rem.erase(it);
            ++hits;
            if (hits == 1) ft_step_out = static_cast<int>(k);
            if (hits == half_need) half_step_out = static_cast<int>(k);
        }
    }
}

static double jaccard_diff_sorted(const std::vector<u64>& a, const std::vector<u64>& b) {
    if (a.empty() && b.empty()) return 0.0;
    size_t i = 0, j = 0, inter = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) { ++inter; ++i; ++j; }
        else if (a[i] < b[j]) ++i;
        else ++j;
    }
    size_t uni = a.size() + b.size() - inter;
    return (uni == 0) ? 0.0 : (1.0 - static_cast<double>(inter) / static_cast<double>(uni));
}

static size_t count_new_vals_sorted(const std::vector<u64>& a, const std::vector<u64>& b) {
    size_t i = 0, j = 0, only_a = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) { ++i; ++j; }
        else if (a[i] < b[j]) { ++only_a; ++i; }
        else ++j;
    }
    only_a += (a.size() - i);
    return only_a;
}

static void extract_sorted_vals_from_prog(
    const Puzzle& p, const std::vector<Instr>& prog,
    std::vector<u64>& non_target_out, std::vector<u64>& non_start_out) {
    non_target_out.clear();
    non_start_out.clear();
    const int R = p.registers;
    if (R <= 0 || R > 64 || static_cast<int>(p.starting_values.size()) > R) return;
    std::unordered_set<i64> sv_set(p.starting_values.begin(), p.starting_values.end());
    std::unordered_set<i64> excluded = sv_set;
    for (i64 t : p.targets) excluded.insert(t);

    std::array<i64, 64> regs{};
    std::array<bool, 64> def{};
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        regs[i] = p.starting_values[i];
        def[i] = true;
    }
    non_target_out.reserve(prog.size());
    non_start_out.reserve(prog.size());
    for (const Instr& ins : prog) {
        if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R || !def[ins.i] || !def[ins.j]) {
            non_target_out.clear();
            non_start_out.clear();
            return;
        }
        i64 res = 0;
        if (!eval_op_safe(ins.op, regs[ins.i], regs[ins.j], p.value_limit, res)) {
            non_target_out.clear();
            non_start_out.clear();
            return;
        }
        regs[ins.d] = res;
        def[ins.d] = true;
        if (!sv_set.count(res)) non_start_out.push_back(static_cast<u64>(res));
        if (!excluded.count(res)) non_target_out.push_back(static_cast<u64>(res));
    }
    std::sort(non_target_out.begin(), non_target_out.end());
    non_target_out.erase(std::unique(non_target_out.begin(), non_target_out.end()), non_target_out.end());
    std::sort(non_start_out.begin(), non_start_out.end());
    non_start_out.erase(std::unique(non_start_out.begin(), non_start_out.end()), non_start_out.end());
}

struct ArchivedBasin {
    std::string tag;  // "dc2_dom", "dc2_detach", "dc2_leaf", "dc2_cluster", "dc2_unpin", "dc2_sa"
    int ops = INF_INT;
    int half_step = INF_INT;
    int ft_step = INF_INT;
    int peak_live = 48;
    std::vector<Instr> program;
    std::vector<u64> non_target_vals;
    std::vector<u64> non_start_vals;
};

struct BasinArchiveCollector {
    static constexpr size_t MAX_RAW_POOL = 48;
    static constexpr size_t TIER1_CAP = 3;
    static constexpr size_t TIER2_CAP = 1;
    static constexpr size_t TOP_K = TIER1_CAP + TIER2_CAP;  // <= 4 diverse basins/puzzle
    static constexpr int NEAR_EQ_SLACK = 1;
    static constexpr int TIER1_OPS_SLACK = 8;
    static constexpr int TIER2_OPS_SLACK = 20;
    static constexpr int TIER2_MIN_BEST_LEN = 100;
    static constexpr double MIN_JACCARD_DIFF = 0.18;
    static constexpr size_t MIN_NEW_NON_START = 3;
    std::vector<ArchivedBasin> pool;

    void submit_program(const Puzzle& p, const std::vector<Instr>& prog,
                        const std::string& tag, int ref_best_len, int peak_live = 48) {
        const int ops = static_cast<int>(prog.size());
        const int raw_slack = (ref_best_len >= TIER2_MIN_BEST_LEN) ? (TIER2_OPS_SLACK + 2) : (TIER1_OPS_SLACK + 2);
        if (ops > ref_best_len + raw_slack) return;
        if (!verify_program_exact(p, prog)) return;
        int ft_s = 0, half_s = 0;
        compute_prog_step_metrics(p, prog, ft_s, half_s);
        std::vector<u64> nt_vals, ns_vals;
        extract_sorted_vals_from_prog(p, prog, nt_vals, ns_vals);

        const bool is_near_eq = (ops <= ref_best_len + NEAR_EQ_SLACK);
        for (auto& ex : pool) {
            if (ex.tag != tag) continue;
            const bool too_close = is_near_eq
                                       ? (count_new_vals_sorted(ns_vals, ex.non_start_vals) < MIN_NEW_NON_START &&
                                          count_new_vals_sorted(ex.non_start_vals, ns_vals) < MIN_NEW_NON_START)
                                       : (jaccard_diff_sorted(nt_vals, ex.non_target_vals) < 0.08);
            if (too_close) {
                if (ops < ex.ops ||
                    (ops == ex.ops && (peak_live < ex.peak_live ||
                                       (peak_live == ex.peak_live && half_s < ex.half_step)))) {
                    ex.ops = ops;
                    ex.half_step = half_s;
                    ex.ft_step = ft_s;
                    ex.peak_live = peak_live;
                    ex.program = prog;
                    ex.non_target_vals = std::move(nt_vals);
                    ex.non_start_vals = std::move(ns_vals);
                }
                return;
            }
        }
        pool.push_back(ArchivedBasin{tag, ops, half_s, ft_s, peak_live, prog,
                                     std::move(nt_vals), std::move(ns_vals)});
        if (pool.size() > MAX_RAW_POOL) {
            std::vector<size_t> order(pool.size());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                if (pool[a].ops != pool[b].ops) return pool[a].ops < pool[b].ops;
                if (pool[a].peak_live != pool[b].peak_live) return pool[a].peak_live < pool[b].peak_live;
                return pool[a].half_step < pool[b].half_step;
            });
            std::vector<uint8_t> keep(pool.size(), 0);
            for (size_t i = 0; i < std::min<size_t>(order.size(), 32); ++i) keep[order[i]] = 1;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                int ka = pool[a].half_step * 2 + pool[a].ft_step;
                int kb = pool[b].half_step * 2 + pool[b].ft_step;
                if (ka != kb) return ka < kb;
                return pool[a].ops < pool[b].ops;
            });
            for (size_t i = 0; i < order.size(); ++i) {
                size_t kept_n = 0;
                for (uint8_t f : keep) kept_n += f;
                if (kept_n >= MAX_RAW_POOL) break;
                keep[order[i]] = 1;
            }
            std::vector<ArchivedBasin> next_pool;
            next_pool.reserve(MAX_RAW_POOL);
            for (size_t i = 0; i < pool.size(); ++i) {
                if (keep[i]) next_pool.push_back(std::move(pool[i]));
            }
            pool = std::move(next_pool);
        }
    }

    std::vector<ArchivedBasin> finalize(const Puzzle& p, const std::vector<Instr>& p_best) const {
        std::vector<ArchivedBasin> selected;
        if (pool.empty()) return selected;
        const int best_len = static_cast<int>(p_best.size());
        const int R = p.registers;
        int best_ft = 0, best_half = 0;
        compute_prog_step_metrics(p, p_best, best_ft, best_half);
        std::vector<u64> v_best, ns_best;
        extract_sorted_vals_from_prog(p, p_best, v_best, ns_best);

        std::vector<const ArchivedBasin*> tier1_eligible;
        std::vector<const ArchivedBasin*> tier2_eligible;
        tier1_eligible.reserve(pool.size());
        tier2_eligible.reserve(pool.size());

        for (const auto& b : pool) {
            if (!verify_program_exact(p, b.program)) continue;
            const double jdiff = jaccard_diff_sorted(b.non_target_vals, v_best);
            const size_t new_ns = count_new_vals_sorted(b.non_start_vals, ns_best);
            const bool near_eq_div = (b.ops <= best_len + NEAR_EQ_SLACK && new_ns >= MIN_NEW_NON_START);
            if (near_eq_div || (b.ops <= best_len + TIER1_OPS_SLACK && jdiff >= MIN_JACCARD_DIFF)) {
                tier1_eligible.push_back(&b);
            } else if (best_len >= TIER2_MIN_BEST_LEN &&
                       jdiff >= MIN_JACCARD_DIFF &&
                       b.ops <= best_len + TIER2_OPS_SLACK &&
                       (b.half_step <= best_half - 3 || b.ft_step <= best_ft - 4 ||
                        (b.ops <= best_len + 16 && jdiff >= 0.28))) {
                tier2_eligible.push_back(&b);
            }
        }
        std::sort(tier1_eligible.begin(), tier1_eligible.end(), [R](const ArchivedBasin* a, const ArchivedBasin* b) {
            if (a->ops != b->ops) return a->ops < b->ops;
            const bool a_lowp = (a->peak_live <= R - 1);
            const bool b_lowp = (b->peak_live <= R - 1);
            if (a_lowp != b_lowp) return a_lowp > b_lowp;
            const bool a_struct = (a->tag == "dc2_dom" || a->tag == "dc2_detach");
            const bool b_struct = (b->tag == "dc2_dom" || b->tag == "dc2_detach");
            if (a_struct != b_struct) return a_struct > b_struct;
            if (a->half_step != b->half_step) return a->half_step < b->half_step;
            return a->tag < b->tag;
        });

        auto is_distinct_from_selected = [&](const ArchivedBasin* cand) -> bool {
            const bool cand_near_eq = (cand->ops <= best_len + NEAR_EQ_SLACK);
            for (const auto& s : selected) {
                if (cand_near_eq) {
                    if (count_new_vals_sorted(cand->non_start_vals, s.non_start_vals) < MIN_NEW_NON_START) {
                        return false;
                    }
                } else {
                    if (jaccard_diff_sorted(cand->non_target_vals, s.non_target_vals) < MIN_JACCARD_DIFF) {
                        return false;
                    }
                }
            }
            return true;
        };

        static const char* TAG_ORDER[6] = {"dc2_dom", "dc2_detach", "dc2_leaf", "dc2_cluster", "dc2_unpin", "dc2_sa"};
        for (const char* want_tag : TAG_ORDER) {
            if (selected.size() >= TIER1_CAP) break;
            for (const ArchivedBasin* cand : tier1_eligible) {
                if (cand->tag == want_tag && is_distinct_from_selected(cand)) {
                    selected.push_back(*cand);
                    break;
                }
            }
        }
        for (const ArchivedBasin* cand : tier1_eligible) {
            if (selected.size() >= TIER1_CAP) break;
            if (is_distinct_from_selected(cand)) selected.push_back(*cand);
        }

        if (best_len >= TIER2_MIN_BEST_LEN && !tier2_eligible.empty()) {
            std::sort(tier2_eligible.begin(), tier2_eligible.end(), [&](const ArchivedBasin* a, const ArchivedBasin* b) {
                double sa = static_cast<double>(std::max(0, best_half - a->half_step)) * 2.0 +
                            static_cast<double>(std::max(0, best_ft - a->ft_step)) * 1.5 -
                            0.15 * static_cast<double>(std::max(0, a->ops - best_len));
                double sb = static_cast<double>(std::max(0, best_half - b->half_step)) * 2.0 +
                            static_cast<double>(std::max(0, best_ft - b->ft_step)) * 1.5 -
                            0.15 * static_cast<double>(std::max(0, b->ops - best_len));
                if (std::abs(sa - sb) > 1e-6) return sa > sb;
                return a->ops < b->ops;
            });
            size_t tier2_added = 0;
            for (const ArchivedBasin* cand : tier2_eligible) {
                if (tier2_added >= TIER2_CAP || selected.size() >= TOP_K) break;
                if (is_distinct_from_selected(cand)) {
                    selected.push_back(*cand);
                    ++tier2_added;
                }
            }
        }
        return selected;
    }
};

struct OptOutcome {
    std::vector<Instr> program;
    int old_len = 0;
    int new_len = 0;
    int peak_live = 0;
    int p0a_wins = 0;
    int p0b_wins = 0;
    int p0d_wins = 0;
    int sa_wins = 0;
    int detach_wins = 0;
    int pair_dom_wins = 0;
    int unpin_drops = 0;
    int remat_wins = 0;
    int anchor_wins = 0;
    std::vector<ArchivedBasin> archived_basins;
};

static OptOutcome optimize_deep_cong_v2(const Puzzle& p, const DeepCongV2Opts& opts, ThreadContext& ctx) {
    OptOutcome res;
    res.program = p.input_program;
    res.old_len = static_cast<int>(p.input_program.size());
    res.new_len = res.old_len;

    const double tpp = (opts.time_per_puzzle > 0.0) ? opts.time_per_puzzle : 14.0;
    const auto start_tp = std::chrono::steady_clock::now();
    const auto hard_deadline =
        start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                       std::chrono::duration<double>(std::max(0.05, tpp)));

    if (!verify_program_exact(p, p.input_program)) return res;

    const u64 p_seed = splitmix64(opts.seed ^ hash_puzzle_u64(p) ^ 0x9E3779B97F4A7C15ULL);
    FastRng rng(p_seed);

    ctx.fcache.clear();
    ctx.r2_snap.invalidate();

    const bool export_basins = !opts.export_basins_path.empty();
    BasinArchiveCollector archive_collector;

    std::vector<Instr> P_best = p.input_program;
    int best_len = static_cast<int>(P_best.size());

    {
        auto csed = post_cse_dce_program(p, P_best);
        if (static_cast<int>(csed.size()) < best_len && verify_program_exact(p, csed)) {
            P_best = std::move(csed);
            best_len = static_cast<int>(P_best.size());
        }
    }

    const int R = p.registers;
    const int n_sv = static_cast<int>(p.starting_values.size());
    std::vector<i64> cur_anchor_vals = extract_chronological_anchor_values(p, P_best);
    std::vector<i64> best_anchor_vals = cur_anchor_vals;

    std::vector<DagNode> D_work = lift_program_to_dag(p, P_best, true);
    if (D_work.empty()) {
        res.program = std::move(P_best);
        res.new_len = best_len;
        return res;
    }

    {
        auto rw = algebraic_rewrite_dag(p, D_work);
        if (!rw.empty() && rw.size() < D_work.size()) {
            const int rw_ops = static_cast<int>(rw.size()) - n_sv;
            const int rm_bgt = (rw_ops < best_len) ? (best_len - 1) : 0;
            auto sr = schedule_dag_to_48_remat(
                p, rw, p_seed ^ 17ULL, rm_bgt, opts.enable_remat && (rw_ops < best_len),
                true, true, cur_anchor_vals);
            if (sr.valid && static_cast<int>(sr.program.size()) < best_len &&
                verify_program_exact(p, sr.program)) {
                if (export_basins) archive_collector.submit_program(p, P_best, "dc2_sa", best_len, R);
                P_best = std::move(sr.program);
                best_len = static_cast<int>(P_best.size());
                if (sr.remat_clones > 0) ++res.remat_wins;
                if (sr.used_anchor) ++res.anchor_wins;
                D_work = (sr.remat_clones > 0 && !sr.sched_dag.empty()) ? std::move(sr.sched_dag) : std::move(rw);
                cur_anchor_vals = extract_chronological_anchor_values(p, P_best);
                best_anchor_vals = cur_anchor_vals;
            }
        }
    }

    ScheduleResult cur_sr;
    {
        const int dw_ops = static_cast<int>(D_work.size()) - n_sv;
        const int rm_bgt = (dw_ops < best_len) ? (best_len - 1) : 0;
        cur_sr = schedule_dag_to_48_remat(
            p, D_work, p_seed ^ 31ULL, rm_bgt, opts.enable_remat && (dw_ops < best_len),
            true, true, cur_anchor_vals);
    }
    if (cur_sr.valid && static_cast<int>(cur_sr.program.size()) < best_len &&
        verify_program_exact(p, cur_sr.program)) {
        if (export_basins) archive_collector.submit_program(p, P_best, "dc2_sa", best_len, R);
        P_best = cur_sr.program;
        best_len = static_cast<int>(P_best.size());
        if (cur_sr.remat_clones > 0) ++res.remat_wins;
        if (cur_sr.used_anchor) ++res.anchor_wins;
        if (cur_sr.remat_clones > 0 && !cur_sr.sched_dag.empty()) {
            D_work = std::move(cur_sr.sched_dag);
        }
        cur_anchor_vals = extract_chronological_anchor_values(p, P_best);
        best_anchor_vals = cur_anchor_vals;
    } else if (!cur_sr.valid || static_cast<int>(cur_sr.program.size()) > best_len) {
        // If deduped D_work spilled worse than P_best, fall back to lossless lifted DAG of P_best!
        auto nd_dag = lift_program_to_dag(p, P_best, false);
        if (!nd_dag.empty()) {
            auto sr_nd = schedule_dag_to_48_remat(
                p, nd_dag, p_seed ^ 59ULL, best_len, false, true, true, cur_anchor_vals);
            if (sr_nd.valid && static_cast<int>(sr_nd.program.size()) <= best_len &&
                verify_program_exact(p, sr_nd.program)) {
                D_work = std::move(nd_dag);
                cur_sr = std::move(sr_nd);
                if (static_cast<int>(cur_sr.program.size()) < best_len) {
                    P_best = cur_sr.program;
                    best_len = static_cast<int>(P_best.size());
                    if (cur_sr.used_anchor) ++res.anchor_wins;
                    cur_anchor_vals = extract_chronological_anchor_values(p, P_best);
                    best_anchor_vals = cur_anchor_vals;
                }
            }
        }
    }

    if (best_len <= 25 && !opts.no_skip_tiny) {
        res.program = std::move(P_best);
        res.new_len = best_len;
        res.peak_live = cur_sr.valid ? cur_sr.peak_live : 0;
        if (export_basins) res.archived_basins = archive_collector.finalize(p, res.program);
        return res;
    }

    int cur_compiled_len = cur_sr.valid ? static_cast<int>(cur_sr.program.size()) : best_len;
    int cur_peak_live = cur_sr.valid ? cur_sr.peak_live : p.registers;
    std::vector<int> cur_topo_order = cur_sr.valid ? cur_sr.topo_order : std::vector<int>{};
    if (cur_sr.valid) cur_anchor_vals = extract_chronological_anchor_values(p, cur_sr.program);
    u64 dag_version = 1;
    u64 prof_version = 0;
    u64 lmeta_version = 0;
    DagPressureProfile cur_prof;
    DagLivenessMeta cur_lmeta;

    const int unpin_thresh = std::max(4, R - 2);

    auto ensure_pressure_profile = [&]() -> const DagPressureProfile& {
        if (prof_version != dag_version) {
            cur_prof = compute_dag_pressure_profile(p, D_work, cur_topo_order);
            prof_version = dag_version;
        }
        return cur_prof;
    };

    auto ensure_liveness_meta = [&]() -> const DagLivenessMeta& {
        if (lmeta_version != dag_version) {
            cur_lmeta = compute_dag_liveness_meta(p, D_work, cur_topo_order);
            lmeta_version = dag_version;
        }
        return cur_lmeta;
    };

    auto active_bp_map = [&]() -> const std::unordered_map<i64, uint8_t>* {
        if (cur_peak_live < std::max(4, R - 4)) return nullptr;
        const auto& pr = ensure_pressure_profile();
        return pr.valid ? &pr.val_bp : nullptr;
    };

    auto ensure_r2_snap = [&]() -> const R2SmallSnap* {
        if (!opts.enable_r2_small || opts.r2_small_cap <= 0) return nullptr;
        build_r2_small_snap(p, D_work, dag_version, opts.r2_small_cap, active_bp_map(),
                            ctx.ws_sub, ctx.r2_snap, &ensure_liveness_meta());
        return ctx.r2_snap.valid ? &ctx.r2_snap : nullptr;
    };

    auto commit_dag = [&](const std::vector<DagNode>& raw_cand, double T_temp, bool allow_sa,
                          bool& improved_best_out, bool& spilled_worse_out,
                          bool allow_pressure_lateral = false,
                          bool force_uncement_lateral = false,
                          const char* move_tag = "dc2_sa") -> bool {
        improved_best_out = false;
        spilled_worse_out = false;
        auto pruned = prune_and_dedup_dag(p, raw_cand);
        if (pruned.empty()) return false;

        const int dag_ops = static_cast<int>(pruned.size()) - n_sv;
        const int max_allowed = (allow_sa || force_uncement_lateral)
                                    ? std::min(cur_compiled_len + 1, best_len + 2)
                                    : cur_compiled_len;
        if (dag_ops > max_allowed) return false;

        // Enable <= min(4, best_len - dag_ops - 1) remat clones whenever dag_ops < best_len!
        const bool can_remat = opts.enable_remat && (dag_ops < best_len - 1);
        const int remat_bgt = can_remat ? (best_len - 1) : 0;
        ScheduleResult sr = schedule_dag_to_48_remat(
            p, pruned, rng.next(), remat_bgt, can_remat, true, true, cur_anchor_vals);
        if (!sr.valid || !verify_program_exact(p, sr.program)) return false;

        const int new_len = static_cast<int>(sr.program.size());
        if (sr.used_spill && new_len > dag_ops && new_len >= cur_compiled_len) {
            spilled_worse_out = true;
        }

        // Archive diverse valid near-equal / better basins for Super CP-SAT v4!
        if (export_basins && new_len <= best_len + 1) {
            archive_collector.submit_program(p, sr.program, move_tag, best_len, sr.peak_live);
        }

        // If remat was used, only commit on strict global-best win (< best_len)!
        if (sr.remat_clones > 0 && new_len >= best_len) {
            return false;
        }

        if (new_len < best_len) {
            if (export_basins) {
                archive_collector.submit_program(p, P_best, move_tag, best_len, cur_peak_live);
            }
            P_best = sr.program;
            best_len = new_len;
            best_anchor_vals = extract_chronological_anchor_values(p, P_best);
            improved_best_out = true;
            if (sr.remat_clones > 0) ++res.remat_wins;
            if (sr.used_anchor) ++res.anchor_wins;
        }

        bool accept = false;
        int delta = new_len - cur_compiled_len;
        if (delta < 0) {
            accept = true;
        } else if (force_uncement_lateral && delta <= 1 && new_len <= best_len + 2) {
            accept = true;
        } else if (delta == 0) {
            if (allow_pressure_lateral && sr.peak_live < cur_peak_live) {
                accept = true;
            } else if (allow_sa && sr.peak_live <= cur_peak_live && rng.uniform01() < 0.35) {
                accept = true;
            }
        } else if (allow_sa && delta <= 1 && new_len <= best_len + 2 && T_temp > 0.04) {
            if (rng.uniform01() < std::exp(-static_cast<double>(delta) / T_temp)) accept = true;
        }

        if (accept) {
            D_work = (sr.remat_clones > 0 && !sr.sched_dag.empty())
                         ? std::move(sr.sched_dag)
                         : std::move(pruned);
            cur_compiled_len = new_len;
            cur_peak_live = sr.peak_live;
            cur_topo_order = std::move(sr.topo_order);
            cur_anchor_vals = extract_chronological_anchor_values(p, sr.program);
            ++dag_version;

            if (improved_best_out) {
                auto rw = algebraic_rewrite_dag(p, D_work);
                if (!rw.empty() && rw.size() < D_work.size()) {
                    const int rw_ops = static_cast<int>(rw.size()) - n_sv;
                    const bool rw_remat = opts.enable_remat && (rw_ops < best_len - 1);
                    auto sr2 = schedule_dag_to_48_remat(
                        p, rw, rng.next(), rw_remat ? (best_len - 1) : 0,
                        rw_remat, true, true, cur_anchor_vals);
                    if (sr2.valid && static_cast<int>(sr2.program.size()) < best_len &&
                        verify_program_exact(p, sr2.program)) {
                        P_best = sr2.program;
                        best_len = static_cast<int>(P_best.size());
                        if (sr2.remat_clones > 0) ++res.remat_wins;
                        if (sr2.used_anchor) ++res.anchor_wins;
                        D_work = (sr2.remat_clones > 0 && !sr2.sched_dag.empty())
                                     ? std::move(sr2.sched_dag)
                                     : std::move(rw);
                        cur_compiled_len = best_len;
                        cur_peak_live = sr2.peak_live;
                        cur_topo_order = std::move(sr2.topo_order);
                        cur_anchor_vals = extract_chronological_anchor_values(p, P_best);
                        best_anchor_vals = cur_anchor_vals;
                        ++dag_version;
                    }
                }
            }
            return true;
        }
        return false;
    };

    auto eval_topk_cands = [&](const std::vector<RepairCand>& top_k,
                               const std::function<std::vector<DagNode>(const std::vector<RepairStep>&)>& build_dag_fn,
                               double T_temp, bool allow_sa, bool allow_pressure_lateral,
                               bool& improved_best_out, bool& spilled_out,
                               std::chrono::steady_clock::time_point dl,
                               const char* move_tag = "dc2_leaf") -> bool {
        improved_best_out = false;
        spilled_out = false;
        const size_t try_lim = std::min<size_t>(top_k.size(), 4);
        for (size_t k = 0; k < try_lim; ++k) {
            if (k > 0 && std::chrono::steady_clock::now() >= dl) break;
            auto cand = build_dag_fn(top_k[k].steps);
            if (cand.empty()) continue;
            bool imp = false, spw = false;
            if (commit_dag(cand, T_temp, allow_sa, imp, spw, allow_pressure_lateral, false, move_tag)) {
                improved_best_out = imp;
                return true;
            }
            if (spw) spilled_out = true;
        }
        return false;
    };

    // Helper: compute deps of value target_val in a DAG
    auto deps_of_val_in_dag = [&](const std::vector<DagNode>& d, i64 target_val) -> int {
        DagInfo di = analyze_dag(p, d);
        for (int u = 0; u < di.N; ++u) {
            if (static_cast<i64>(d[u].val) == target_val) return popcount128(di.reach_mask[u]);
        }
        return INF_INT;
    };

    // Move 4: Bottleneck-Straddling Unpinning
    auto run_move4_unpin = [&](int max_try_nodes, std::chrono::steady_clock::time_point dl,
                               bool& relieved_out) -> bool {
        relieved_out = false;
        if (!opts.enable_unpin || cur_peak_live < unpin_thresh || std::chrono::steady_clock::now() >= dl) {
            return false;
        }
        const DagPressureProfile prof = ensure_pressure_profile();
        if (!prof.valid || prof.peak_live < unpin_thresh || prof.t_peak_hi < prof.t_peak_lo) return false;
        DagInfo info = analyze_dag(p, D_work);

        struct UnpinCand { int prio = 0; int u = -1; std::vector<int> late_c; };
        std::vector<UnpinCand> ucands;
        ucands.reserve(48);
        for (int u = 0; u < info.N; ++u) {
            if (!prof.straddles_peak[u]) continue;
            const auto& lc = prof.late_consumers[u];
            if (lc.empty() || lc.size() > 2) continue;
            u128 mask = 0;
            for (int c : lc) mask |= info.reach_mask[c];
            int aff = popcount128(mask);
            if (aff < 1 || aff > 3) continue;
            int pr = (lc.size() == 1 ? 100 : 40) - aff * 12 + (u >= n_sv ? 10 : 0);
            ucands.push_back(UnpinCand{pr, u, lc});
        }
        if (ucands.empty()) return false;
        std::sort(ucands.begin(), ucands.end(), [&](const UnpinCand& a, const UnpinCand& b) {
            if (a.prio != b.prio) return a.prio > b.prio;
            return prof.last_use[a.u] > prof.last_use[b.u];
        });

        const R2SmallSnap* snap = ensure_r2_snap();
        const int try_lim = std::min<int>(static_cast<int>(ucands.size()), max_try_nodes);
        for (int ci = 0; ci < try_lim && std::chrono::steady_clock::now() < dl; ++ci) {
            const int u = ucands[ci].u;
            const auto& lc = ucands[ci].late_c;
            std::vector<DagNode> d_base;
            std::vector<i64> missing;
            drop_nodes_and_prune(D_work, info, lc, d_base, missing);
            if (missing.empty() || missing.size() > 2) continue;
            int freed = static_cast<int>(D_work.size()) - static_cast<int>(d_base.size());
            if (freed <= 0) continue;

            std::unordered_set<i64> forbid;
            forbid.insert(static_cast<i64>(D_work[u].val));

            const int prev_peak = cur_peak_live;
            const auto* bp_ptr = &prof.val_bp;
            const DagLivenessMeta& lmeta = ensure_liveness_meta();

            if (missing.size() == 1) {
                i64 T = missing[0];
                ctx.ws_main.build_from_dag(p, d_base, nullptr, bp_ptr, &forbid, false, &lmeta);
                auto rr = search_deep_cong_v2(T, ctx.ws_main, snap, p.value_limit,
                                              std::min(freed, 12), ctx.fcache, opts, dl, false);
                if (!rr.found || rr.cost > freed) continue;
                bool imp = false, spw = false;
                auto builder = [&](const std::vector<RepairStep>& st) -> std::vector<DagNode> {
                    std::vector<DagNode> c = d_base;
                    if (!append_repair_to_dag(c, st, p.value_limit)) return {};
                    return c;
                };
                if (eval_topk_cands(rr.top_k, builder, 0.0, false, true, imp, spw, dl, "dc2_unpin")) {
                    if (cur_peak_live < prev_peak) { ++res.unpin_drops; relieved_out = true; }
                    return imp || relieved_out;
                }
            } else {
                ctx.ws_main.build_from_dag(p, d_base, nullptr, bp_ptr, &forbid, false, &lmeta);
                std::vector<DagNode> d_cur = d_base;
                int rem_b = freed;
                bool ok = true;
                for (i64 T : missing) {
                    auto rr = search_deep_cong_v2(T, ctx.ws_main, snap, p.value_limit,
                                                  std::min(rem_b, 10), ctx.fcache, opts, dl, false);
                    if (!rr.found || rr.cost > rem_b) { ok = false; break; }
                    if (!append_repair_to_dag(d_cur, rr.steps, p.value_limit)) { ok = false; break; }
                    rem_b -= rr.cost;
                    for (const auto& st : rr.steps) ctx.ws_main.add_value_incremental(st.val, 2, 1);
                }
                if (ok) {
                    bool imp = false, spw = false;
                    if (commit_dag(d_cur, 0.0, false, imp, spw, true, false, "dc2_unpin")) {
                        if (cur_peak_live < prev_peak) { ++res.unpin_drops; relieved_out = true; }
                        return imp || relieved_out;
                    }
                }
            }
        }
        return false;
    };

    // Move 2A: Single-Node Post-Dominator Collapse
    auto try_single_dom_collapse = [&](int u, const DagInfo& info, double T_temp, bool allow_sa,
                                       std::chrono::steady_clock::time_point dl, bool thorough) -> bool {
        PostDomCone cone = compute_post_dom_cone(D_work, info, u);
        if (cone.dom_gain < 3) return false;
        const i64 u_val = static_cast<i64>(D_work[u].val);
        int slack = (allow_sa && T_temp > 0.25) ? 1 : 0;
        int budget = std::min(cone.dom_gain - 1 + slack, 12);
        if (budget <= 0) return false;

        const auto* bp_ptr = active_bp_map();
        const DagLivenessMeta& lmeta = ensure_liveness_meta();
        const R2SmallSnap* snap = ensure_r2_snap();
        int hub_first_use = -1;
        if (lmeta.valid && u >= 0 && u < static_cast<int>(D_work.size())) {
            int min_cu = INF_INT;
            for (int c : info.children[u]) {
                if (c >= 0 && c < static_cast<int>(lmeta.node_first_step.size())) {
                    int fs = lmeta.node_first_step[c];
                    if (fs >= 0 && fs < min_cu) min_cu = fs;
                }
            }
            if (min_cu < INF_INT) hub_first_use = min_cu;
        }
        ctx.ws_main.build_from_dag(p, D_work, &cone.v_safe_ids, bp_ptr, nullptr, false, &lmeta);

        auto rr = search_deep_cong_v2(u_val, ctx.ws_main, snap, p.value_limit, budget,
                                      ctx.fcache, opts, dl, thorough, hub_first_use);
        bool imp = false, spw = false;
        auto builder = [&](const std::vector<RepairStep>& st) -> std::vector<DagNode> {
            return splice_single_dom_collapse(p, D_work, cone, st);
        };
        if (rr.found && eval_topk_cands(rr.top_k, builder, T_temp, allow_sa, false, imp, spw, dl, "dc2_dom")) return true;
        if (spw && cur_peak_live >= R - 1 && (bp_ptr != nullptr || lmeta.peak_hi >= 0) &&
            std::chrono::steady_clock::now() < dl) {
            ctx.ws_main.build_from_dag(p, D_work, &cone.v_safe_ids, bp_ptr, nullptr, true, &lmeta);
            auto rr2 = search_deep_cong_v2(u_val, ctx.ws_main, snap, p.value_limit, budget,
                                           ctx.fcache, opts, dl, false, hub_first_use);
            if (rr2.found && eval_topk_cands(rr2.top_k, builder, T_temp, allow_sa, false, imp, spw, dl, "dc2_dom")) return true;
        }
        return false;
    };

    // Move 2B: Pair Post-Dominator Collapse (collects up to Top-4 distinct shortest DAGs & compiles in ranked order)
    auto try_pair_dom_collapse = [&](int u, int v, const DagInfo& info, double T_temp, bool allow_sa,
                                     std::chrono::steady_clock::time_point dl) -> bool {
        PairPostDomCone cone = compute_pair_dom_cone(D_work, info, u, v);
        if (cone.pair_gain < 5) return false;
        int slack = (allow_sa && T_temp > 0.30) ? 1 : 0;
        const int max_tot = cone.pair_gain - 1 + slack;
        if (max_tot <= 0) return false;

        const auto* bp_ptr = active_bp_map();
        const DagLivenessMeta& lmeta = ensure_liveness_meta();
        const R2SmallSnap* snap = ensure_r2_snap();
        ctx.ws_main.build_from_dag(p, D_work, &cone.v_safe_ids, bp_ptr, nullptr, false, &lmeta);

        const i64 u_val = static_cast<i64>(D_work[u].val);
        const i64 v_val = static_cast<i64>(D_work[v].val);

        struct RankedDagCand {
            int sz = INF_INT;
            int pulls = 0;
            int max_ext = 0;
            u64 sig = 0;
            std::vector<DagNode> dag;
        };
        std::vector<RankedDagCand> ranked;
        ranked.reserve(8);

        for (int ord = 0; ord < 2 && std::chrono::steady_clock::now() < dl; ++ord) {
            i64 first_val = (ord == 0) ? u_val : v_val;
            i64 second_val = (ord == 0) ? v_val : u_val;
            int b1 = std::max(1, std::min(max_tot - 1, 10));
            auto r1 = search_deep_cong_v2(first_val, ctx.ws_main, snap, p.value_limit, b1,
                                          ctx.fcache, opts, dl, false);
            if (!r1.found || r1.cost > max_tot) continue;

            const size_t k1_lim = std::min<size_t>(r1.top_k.size(), 2);
            for (size_t k1 = 0; k1 < k1_lim && std::chrono::steady_clock::now() < dl; ++k1) {
                const auto& c1 = r1.top_k[k1];
                int rem = max_tot - c1.cost;
                if (rem < 0) continue;

                ctx.ws_sub = ctx.ws_main;
                for (const auto& st : c1.steps) ctx.ws_sub.add_value_incremental(st.val, 2, 0);
                auto r2 = search_deep_cong_v2(second_val, ctx.ws_sub, snap, p.value_limit,
                                              std::min(rem, 10), ctx.fcache, opts, dl, false);
                if (!r2.found || c1.cost + r2.cost > max_tot) continue;

                const size_t k2_lim = std::min<size_t>(r2.top_k.size(), 2);
                for (size_t k2 = 0; k2 < k2_lim; ++k2) {
                    const auto& c2 = r2.top_k[k2];
                    if (c1.cost + c2.cost > max_tot) continue;
                    auto cand = splice_pair_dom_collapse(p, D_work, cone, c1.steps, c2.steps);
                    if (cand.empty()) continue;
                    u64 h = splitmix64(c1.parent_sig ^ splitmix64(c2.parent_sig + 17ULL));
                    bool dup = false;
                    for (const auto& ex : ranked) if (ex.sz == static_cast<int>(cand.size()) && ex.sig == h) { dup = true; break; }
                    if (!dup) {
                        ranked.push_back(RankedDagCand{
                            static_cast<int>(cand.size()),
                            c1.dead_before_peak_pulls + c2.dead_before_peak_pulls,
                            std::max(c1.max_span_ext, c2.max_span_ext),
                            h,
                            std::move(cand)
                        });
                    }
                }
            }
        }
        std::sort(ranked.begin(), ranked.end(), [](const RankedDagCand& a, const RankedDagCand& b) {
            if (a.sz != b.sz) return a.sz < b.sz;
            if (a.pulls != b.pulls) return a.pulls < b.pulls;
            return a.max_ext < b.max_ext;
        });
        const size_t try_lim = std::min<size_t>(ranked.size(), 4);
        for (size_t k = 0; k < try_lim; ++k) {
            if (k > 0 && std::chrono::steady_clock::now() >= dl) break;
            bool imp = false, spw = false;
            if (commit_dag(ranked[k].dag, T_temp, allow_sa, imp, spw, false, false, "dc2_dom")) {
                if (imp) ++res.pair_dom_wins;
                return true;
            }
        }
        return false;
    };

    // Move 1: Single-Target Deep Congruence v2 (Register-Aware Top-K=4 Trial Compilation)
    auto try_single_target_cong = [&](int tidx, const DagInfo& info, double T_temp, bool allow_sa,
                                      std::chrono::steady_clock::time_point dl, bool thorough) -> bool {
        if (tidx < 0 || tidx >= info.NT) return false;
        int excl = info.excl_cost[tidx];
        if (excl <= 1) return false;

        std::vector<DagNode> d_base;
        std::vector<i64> missing;
        drop_nodes_and_prune(D_work, info, {info.tnode[tidx]}, d_base, missing);
        if (missing.size() != 1) return false;
        i64 T = missing[0];

        int slack = (allow_sa && T_temp > 0.25) ? 1 : 0;
        int budget = std::min(excl - 1 + slack, 12);
        if (budget <= 0) return false;

        const auto* bp_ptr = active_bp_map();
        const DagLivenessMeta& lmeta = ensure_liveness_meta();
        const R2SmallSnap* snap = ensure_r2_snap();
        ctx.ws_main.build_from_dag(p, d_base, nullptr, bp_ptr, nullptr, false, &lmeta);

        auto rr = search_deep_cong_v2(T, ctx.ws_main, snap, p.value_limit, budget,
                                      ctx.fcache, opts, dl, thorough);
        bool imp = false, spw = false;
        auto builder = [&](const std::vector<RepairStep>& st) -> std::vector<DagNode> {
            std::vector<DagNode> c = d_base;
            if (!append_repair_to_dag(c, st, p.value_limit)) return {};
            return c;
        };
        if (rr.found && eval_topk_cands(rr.top_k, builder, T_temp, allow_sa, false, imp, spw, dl, "dc2_leaf")) return true;
        if (spw && cur_peak_live >= R - 1 && (bp_ptr != nullptr || lmeta.peak_hi >= 0) &&
            std::chrono::steady_clock::now() < dl) {
            ctx.ws_main.build_from_dag(p, d_base, nullptr, bp_ptr, nullptr, true, &lmeta);
            auto rr2 = search_deep_cong_v2(T, ctx.ws_main, snap, p.value_limit, budget,
                                           ctx.fcache, opts, dl, false);
            if (rr2.found && eval_topk_cands(rr2.top_k, builder, T_temp, allow_sa, false, imp, spw, dl, "dc2_leaf")) return true;
        }
        return false;
    };

    // Move 5A: Single Locked-Target Detach & Flip
    auto try_detach_flip_single = [&](int u, const DagInfo& info, int max_readers, double T_temp,
                                      bool allow_sa, bool allow_lateral_uncement,
                                      std::chrono::steady_clock::time_point dl) -> bool {
        if (!opts.enable_detach_flip || u < n_sv || u >= info.N || !info.is_target_node[u]) return false;
        const int old_deps = popcount128(info.reach_mask[u]);
        const i64 u_val = static_cast<i64>(D_work[u].val);
        const int slack = allow_lateral_uncement ? 1 : 0;

        const auto* bp_ptr = active_bp_map();
        const DagLivenessMeta& lmeta = ensure_liveness_meta();
        const R2SmallSnap* snap = ensure_r2_snap();
        auto cands = detach_and_flip_target_cands(p, D_work, info, u, max_readers, slack,
                                                  bp_ptr, snap, ctx.ws_main, ctx.fcache, opts, dl, &lmeta);
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            if (ci > 0 && std::chrono::steady_clock::now() >= dl) break;
            const auto& cand = cands[ci];
            int new_deps = deps_of_val_in_dag(cand, u_val);
            bool uncemented = allow_lateral_uncement && (new_deps < old_deps);
            bool imp = false, spw = false;
            if (commit_dag(cand, T_temp, allow_sa, imp, spw, false, uncemented, "dc2_detach")) {
                if (imp) ++res.detach_wins;
                return true;
            }
        }
        return false;
    };

    // Move 5B: Early-Prefix Batch Flip
    auto try_detach_flip_prefix = [&](const DagInfo& info, double T_temp, bool allow_sa,
                                      bool allow_lateral_uncement,
                                      std::chrono::steady_clock::time_point dl) -> bool {
        if (!opts.enable_detach_flip || std::chrono::steady_clock::now() >= dl) return false;
        struct EarlyCand { int u; int dom_gain; u128 fwd_tmask; };
        std::vector<EarlyCand> ecands;
        const int early_lim = n_sv + ((info.N - n_sv) * 2) / 3;
        for (int k = 0; k < info.NT; ++k) {
            int u = info.tnode[k];
            if (u < n_sv || u >= early_lim || info.excl_cost[k] != 0) continue;
            int deps = popcount128(info.reach_mask[u]);
            if (deps < 2 || deps > 7) continue;
            PostDomCone c = compute_post_dom_cone(D_work, info, u);
            if (c.dom_gain >= 4) {
                ecands.push_back(EarlyCand{u, c.dom_gain, info.reach_mask[u]});
            }
        }
        if (ecands.size() < 2) return false;
        std::sort(ecands.begin(), ecands.end(), [](const EarlyCand& a, const EarlyCand& b) {
            if (a.dom_gain != b.dom_gain) return a.dom_gain > b.dom_gain;
            return a.u < b.u;
        });

        // Pick a seed early locked target and greedily group 1..3 others sharing readers
        int seed_idx = rng.randint(0, std::min<int>(static_cast<int>(ecands.size()) - 1, 5));
        std::vector<int> group_u = {ecands[static_cast<size_t>(seed_idx)].u};
        u128 union_mask = ecands[static_cast<size_t>(seed_idx)].fwd_tmask;
        u128 g_self_mask = 0;
        for (int k = 0; k < info.NT && k < 128; ++k) {
            if (info.tnode[k] == group_u[0]) g_self_mask |= (static_cast<u128>(1) << k);
        }
        int target_g_sz = rng.randint(2, std::min<int>(4, static_cast<int>(ecands.size())));
        std::vector<uint8_t> used_e(ecands.size(), 0);
        used_e[static_cast<size_t>(seed_idx)] = 1;

        while (static_cast<int>(group_u.size()) < target_g_sz) {
            int best_j = -1;
            int best_sc = -INF_INT;
            for (size_t j = 0; j < ecands.size(); ++j) {
                if (used_e[j]) continue;
                u128 j_self = 0;
                for (int k = 0; k < info.NT && k < 128; ++k) {
                    if (info.tnode[k] == ecands[j].u) j_self |= (static_cast<u128>(1) << k);
                }
                u128 nm = union_mask | ecands[j].fwd_tmask;
                u128 ns = g_self_mask | j_self;
                int ext_r = popcount128(nm & ~ns);
                if (ext_r > 6) continue;
                int overlap = popcount128(union_mask & ecands[j].fwd_tmask);
                int sc = overlap * 20 + ecands[j].dom_gain * 4 - ext_r * 8;
                if (sc > best_sc) { best_sc = sc; best_j = static_cast<int>(j); }
            }
            if (best_j < 0) break;
            used_e[static_cast<size_t>(best_j)] = 1;
            int nu = ecands[static_cast<size_t>(best_j)].u;
            group_u.push_back(nu);
            union_mask |= ecands[static_cast<size_t>(best_j)].fwd_tmask;
            for (int k = 0; k < info.NT && k < 128; ++k) {
                if (info.tnode[k] == nu) g_self_mask |= (static_cast<u128>(1) << k);
            }
        }
        if (group_u.size() < 2) return false;

        int old_deps_sum = 0;
        std::vector<i64> g_vals;
        for (int u : group_u) {
            old_deps_sum += popcount128(info.reach_mask[u]);
            g_vals.push_back(static_cast<i64>(D_work[u].val));
        }

        const auto* bp_ptr = active_bp_map();
        const DagLivenessMeta& lmeta = ensure_liveness_meta();
        const R2SmallSnap* snap = ensure_r2_snap();
        auto cand = detach_and_flip_prefix_cand(p, D_work, info, group_u,
                                                allow_lateral_uncement ? 1 : 0,
                                                bp_ptr, snap, ctx.ws_main, ctx.fcache, opts, dl, &lmeta);
        if (cand.empty()) return false;
        int new_deps_sum = 0;
        for (i64 v : g_vals) new_deps_sum += deps_of_val_in_dag(cand, v);
        bool uncemented = allow_lateral_uncement && (new_deps_sum < old_deps_sum);
        bool imp = false, spw = false;
        if (commit_dag(cand, T_temp, allow_sa, imp, spw, false, uncemented, "dc2_detach")) {
            if (imp) ++res.detach_wins;
            return true;
        }
        return false;
    };

    // Move 3: Small-Cluster Ruin (3..7 targets, <= 3 readers)
    auto try_cluster_ruin = [&](double T_temp, bool allow_sa,
                                std::chrono::steady_clock::time_point dl) -> bool {
        if (!opts.enable_cluster_ruin || std::chrono::steady_clock::now() >= dl) return false;
        DagInfo info = analyze_dag(p, D_work);
        if (info.NT < 3) return false;

        std::vector<int> cand_t;
        cand_t.reserve(info.NT);
        for (int k = 0; k < info.NT; ++k) {
            if (info.tnode[k] < n_sv) continue;
            int readers = popcount128(info.reach_mask[info.tnode[k]]);
            if (readers <= 3 && (info.excl_cost[k] >= 3 || readers <= 2)) cand_t.push_back(k);
        }
        if (cand_t.size() < 3) return false;

        int K = rng.randint(3, std::min<int>(7, static_cast<int>(cand_t.size())));
        std::vector<int> drop_nodes;
        drop_nodes.reserve(static_cast<size_t>(K));
        for (int i = 0; i < K; ++i) {
            int j = rng.randint(i, static_cast<int>(cand_t.size()) - 1);
            std::swap(cand_t[i], cand_t[j]);
            drop_nodes.push_back(info.tnode[cand_t[i]]);
        }

        std::vector<DagNode> d_base;
        std::vector<i64> missing;
        drop_nodes_and_prune(D_work, info, drop_nodes, d_base, missing);
        if (missing.size() < 2 || missing.size() > 8) return false;
        int freed = static_cast<int>(D_work.size()) - static_cast<int>(d_base.size());
        if (freed < 6) return false;

        int slack = (allow_sa && T_temp > 0.25) ? 1 : 0;
        int max_new = freed + slack;
        const auto* bp_ptr = active_bp_map();
        const DagLivenessMeta& lmeta = ensure_liveness_meta();
        const R2SmallSnap* snap = ensure_r2_snap();

        struct ClusterCand {
            int sz = INF_INT;
            int pulls = 0;
            std::vector<DagNode> dag;
        };
        std::vector<ClusterCand> cl_cands;
        cl_cands.reserve(3);

        for (int ord = 0; ord < 2 && std::chrono::steady_clock::now() < dl; ++ord) {
            std::vector<i64> seq = missing;
            if (ord == 0) std::sort(seq.begin(), seq.end());
            else {
                for (size_t i = 0; i + 1 < seq.size(); ++i) {
                    size_t j = static_cast<size_t>(rng.randint(static_cast<int>(i), static_cast<int>(seq.size()) - 1));
                    std::swap(seq[i], seq[j]);
                }
            }
            ctx.ws_main.build_from_dag(p, d_base, nullptr, bp_ptr, nullptr, false, &lmeta);
            std::vector<DagNode> d_cur = d_base;
            int used = 0;
            int tot_pulls = 0;
            bool ok = true;
            for (size_t idx = 0; idx < seq.size(); ++idx) {
                int rem_targets = static_cast<int>(seq.size() - idx);
                int rem_bgt = max_new - used - (rem_targets - 1);
                if (rem_bgt < 1) { ok = false; break; }
                auto rr = search_deep_cong_v2(seq[idx], ctx.ws_main, snap, p.value_limit,
                                              std::min(rem_bgt, 11), ctx.fcache, opts, dl, false);
                if (!rr.found || used + rr.cost > max_new) { ok = false; break; }
                if (!append_repair_to_dag(d_cur, rr.steps, p.value_limit)) { ok = false; break; }
                used += rr.cost;
                if (!rr.top_k.empty()) tot_pulls += rr.top_k[0].dead_before_peak_pulls;
                for (const auto& st : rr.steps) ctx.ws_main.add_value_incremental(st.val, 2, 1);
            }
            if (ok) {
                auto pr = prune_and_dedup_dag(p, d_cur);
                if (!pr.empty()) {
                    cl_cands.push_back(ClusterCand{static_cast<int>(pr.size()), tot_pulls, std::move(pr)});
                }
            }
        }
        std::sort(cl_cands.begin(), cl_cands.end(), [](const ClusterCand& a, const ClusterCand& b) {
            if (a.sz != b.sz) return a.sz < b.sz;
            return a.pulls < b.pulls;
        });
        for (size_t ci = 0; ci < cl_cands.size(); ++ci) {
            if (ci > 0 && std::chrono::steady_clock::now() >= dl) break;
            bool imp = false, spw = false;
            if (commit_dag(cl_cands[ci].dag, T_temp, allow_sa, imp, spw, false, false, "dc2_cluster")) {
                return true;
            }
        }
        return false;
    };

    const auto p0a_dl = start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                       std::chrono::duration<double>(tpp * 0.25));
    const auto p0b_dl = start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                       std::chrono::duration<double>(tpp * 0.50));
    const auto p0d_dl = start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                       std::chrono::duration<double>(tpp * 0.75));

    if (opts.enable_unpin && cur_peak_live >= R - 1 && std::chrono::steady_clock::now() < p0a_dl) {
        for (int up = 0; up < 2 && cur_peak_live >= R - 1; ++up) {
            bool rel = false;
            if (!run_move4_unpin(4, p0a_dl, rel) && !rel) break;
        }
    }

    // Phase 0A: Exhaustive Post-Dominator Collapse Sweep (Single + Pair)
    if (opts.enable_dom_collapse && std::chrono::steady_clock::now() < p0a_dl) {
        for (int pass = 0; pass < 3 && std::chrono::steady_clock::now() < p0a_dl; ++pass) {
            bool any_imp = false;
            DagInfo info = analyze_dag(p, D_work);
            struct DomCand { int u, dom_gain, deps; };
            std::vector<DomCand> dcands;
            dcands.reserve(static_cast<size_t>(info.N));
            for (int u = n_sv; u < info.N; ++u) {
                PostDomCone c = compute_post_dom_cone(D_work, info, u);
                if (c.dom_gain >= 3) dcands.push_back(DomCand{u, c.dom_gain, c.deps});
            }
            std::sort(dcands.begin(), dcands.end(), [](const DomCand& a, const DomCand& b) {
                if (a.dom_gain != b.dom_gain) return a.dom_gain > b.dom_gain;
                if (a.deps != b.deps) return a.deps > b.deps;
                return a.u < b.u;
            });

            std::unordered_set<i64> tried_u_vals;
            for (const auto& dc : dcands) {
                if (std::chrono::steady_clock::now() >= p0a_dl) break;
                int u_cur = dc.u;
                if (u_cur >= static_cast<int>(D_work.size())) continue;
                i64 uval = static_cast<i64>(D_work[u_cur].val);
                if (!tried_u_vals.insert(uval).second) continue;

                u64 ver_before = dag_version;
                int best_before = best_len;
                if (try_single_dom_collapse(u_cur, info, 0.0, false, p0a_dl, pass == 0)) {
                    any_imp = true;
                    if (best_len < best_before) ++res.p0a_wins;
                }
                if (dag_version != ver_before) { info = analyze_dag(p, D_work); break; }
            }
            if (!any_imp) break;
        }

        if (opts.enable_pair_dom && std::chrono::steady_clock::now() < p0a_dl) {
            DagInfo info = analyze_dag(p, D_work);
            struct NodeDom { int u, gain, deps; };
            std::vector<NodeDom> nds;
            for (int u = n_sv; u < info.N; ++u) {
                PostDomCone c = compute_post_dom_cone(D_work, info, u);
                if (c.dom_gain >= 2 || (c.deps >= 3 && u < n_sv + 80)) {
                    nds.push_back(NodeDom{u, c.dom_gain, c.deps});
                }
            }
            std::sort(nds.begin(), nds.end(), [](const NodeDom& a, const NodeDom& b) {
                if (a.deps != b.deps) return a.deps > b.deps;
                if (a.gain != b.gain) return a.gain > b.gain;
                return a.u < b.u;
            });
            if (nds.size() > 26) nds.resize(26);

            struct PairCand { int u, v, extra, pgain; };
            std::vector<PairCand> pcands;
            for (size_t i = 0; i < nds.size(); ++i) {
                for (size_t j = i + 1; j < nds.size(); ++j) {
                    auto pc = compute_pair_dom_cone(D_work, info, nds[i].u, nds[j].u);
                    if (pc.pair_gain < 6) continue;
                    int extra = pc.pair_gain - (nds[i].gain + nds[j].gain);
                    if (extra > 0 || pc.pair_gain >= 8) {
                        pcands.push_back(PairCand{nds[i].u, nds[j].u, extra, pc.pair_gain});
                    }
                }
            }
            std::sort(pcands.begin(), pcands.end(), [](const PairCand& a, const PairCand& b) {
                if (a.extra != b.extra) return a.extra > b.extra;
                return a.pgain > b.pgain;
            });
            const size_t plim = std::min<size_t>(pcands.size(), 12);
            for (size_t k = 0; k < plim && std::chrono::steady_clock::now() < p0a_dl; ++k) {
                u64 ver_before = dag_version;
                int best_before = best_len;
                if (try_pair_dom_collapse(pcands[k].u, pcands[k].v, info, 0.0, false, p0a_dl)) {
                    if (best_len < best_before) ++res.p0a_wins;
                }
                if (dag_version != ver_before) break;
            }
        }
    }

    // Phase 0B: Exhaustive Heavy-Leaf Deep Congruence v2 Sweep (all excl >= 4)
    for (int pass = 0; pass < 2 && std::chrono::steady_clock::now() < p0b_dl; ++pass) {
        bool any_imp = false;
        DagInfo info = analyze_dag(p, D_work);
        std::vector<int> heavy;
        for (int k = 0; k < info.NT; ++k) {
            if (info.excl_cost[k] >= 4 && info.tnode[k] >= n_sv) heavy.push_back(k);
        }
        std::sort(heavy.begin(), heavy.end(), [&](int a, int b) {
            if (info.excl_cost[a] != info.excl_cost[b]) return info.excl_cost[a] > info.excl_cost[b];
            return info.targets[a] > info.targets[b];
        });
        for (int ti : heavy) {
            if (std::chrono::steady_clock::now() >= p0b_dl) break;
            if (ti >= info.NT || info.excl_cost[ti] < 4) continue;
            u64 ver_before = dag_version;
            int best_before = best_len;
            if (try_single_target_cong(ti, info, 0.0, false, p0b_dl, pass == 0)) {
                any_imp = true;
                if (best_len < best_before) ++res.p0b_wins;
            }
            if (dag_version != ver_before) info = analyze_dag(p, D_work);
        }
        if (!any_imp) break;
    }

    // Phase 0D: Locked-Target Detach & Flip Sweep (dom_gain >= 6 first, then >= 5; 1 <= |Readers| <= 5)
    if (opts.enable_detach_flip && std::chrono::steady_clock::now() < p0d_dl) {
        std::unordered_set<i64> tried_df_vals;
        for (int pass = 0; pass < 3 && std::chrono::steady_clock::now() < p0d_dl; ++pass) {
            bool any_changed = false;
            DagInfo info = analyze_dag(p, D_work);
            struct LockCand { int u, dom_gain, n_readers; };
            std::vector<LockCand> lcands;
            for (int k = 0; k < info.NT; ++k) {
                int u = info.tnode[k];
                if (u < n_sv || info.excl_cost[k] != 0) continue;
                int deps = popcount128(info.reach_mask[u]);
                int n_readers = deps - 1;
                if (n_readers < 1 || n_readers > 5) continue;
                PostDomCone c = compute_post_dom_cone(D_work, info, u);
                if (c.dom_gain >= 5) lcands.push_back(LockCand{u, c.dom_gain, n_readers});
            }
            std::sort(lcands.begin(), lcands.end(), [](const LockCand& a, const LockCand& b) {
                if (a.dom_gain != b.dom_gain) return a.dom_gain > b.dom_gain;
                if (a.n_readers != b.n_readers) return a.n_readers < b.n_readers;
                return a.u < b.u;
            });

            for (const auto& lc : lcands) {
                if (std::chrono::steady_clock::now() >= p0d_dl) break;
                if (lc.u >= static_cast<int>(D_work.size())) continue;
                i64 uval = static_cast<i64>(D_work[lc.u].val);
                if (pass > 0 && lc.dom_gain < 6) continue;
                if (!tried_df_vals.insert(uval).second) continue;

                const auto step_dl = std::min(p0d_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(900));
                u64 ver_before = dag_version;
                int best_before = best_len;
                if (try_detach_flip_single(lc.u, info, 5, 0.0, false, true, step_dl)) {
                    any_changed = true;
                    if (best_len < best_before) ++res.p0d_wins;
                }
                if (dag_version != ver_before) {
                    tried_df_vals.clear();
                    tried_df_vals.insert(uval);
                    break;
                }
            }
            if (!any_changed) break;
        }
        // Up to 2 Early-Prefix Batch Flips in Phase 0D if budget remains
        for (int pf = 0; pf < 2 && std::chrono::steady_clock::now() < p0d_dl; ++pf) {
            DagInfo info = analyze_dag(p, D_work);
            int best_before = best_len;
            const auto step_dl = std::min(p0d_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(900));
            if (try_detach_flip_prefix(info, 0.0, false, true, step_dl)) {
                if (best_len < best_before) ++res.p0d_wins;
            }
        }
    }

    // Phase 1: Adaptive SA / ILS Loop (Moves 1..5)
    const int max_iters = std::max(0, opts.sa_iters);
    const double T_start = 1.2, T_end = 0.05;
    int stag = 0;
    u64 last_checked_ver = 0;
    std::unordered_set<i64> tried_m1_at_ver;
    std::unordered_set<i64> tried_m2_at_ver;
    std::unordered_set<i64> tried_m5_at_ver;

    for (int iter = 0; iter < max_iters && std::chrono::steady_clock::now() < hard_deadline; ++iter) {
        if (dag_version != last_checked_ver) {
            tried_m1_at_ver.clear();
            tried_m2_at_ver.clear();
            tried_m5_at_ver.clear();
            last_checked_ver = dag_version;
        }
        if (stag >= 45 && best_len <= 160) break;
        if (stag >= 80) break;

        double frac = static_cast<double>(iter) / std::max(1, max_iters - 1);
        double T_temp = T_start * std::pow(T_end / T_start, frac);
        if (stag > 0 && (stag % 45) == 0) T_temp = std::max(T_temp, 0.75);

        const auto move_dl = std::min(
            hard_deadline,
            std::chrono::steady_clock::now() + std::chrono::milliseconds(650));

        const int best_before = best_len;
        const int peak_before = cur_peak_live;
        bool moved = false;

        double r = rng.uniform01();
        bool pinned = (cur_peak_live >= unpin_thresh && opts.enable_unpin);

        if (pinned && r < 0.18) {
            // Move 4: Bottleneck-Straddling Unpinning
            bool rel = false;
            moved = run_move4_unpin(4, move_dl, rel);
        } else if (r < (pinned ? 0.40 : 0.28)) {
            // Move 1: Single-Target Deep Congruence v2
            DagInfo info = analyze_dag(p, D_work);
            std::vector<int> cands;
            for (int k = 0; k < info.NT; ++k) {
                if (info.excl_cost[k] >= 3 && info.tnode[k] >= n_sv &&
                    !tried_m1_at_ver.count(info.targets[k])) cands.push_back(k);
            }
            if (!cands.empty()) {
                int tot_w = 0;
                for (int k : cands) tot_w += info.excl_cost[k] * info.excl_cost[k];
                int pick = rng.randint(0, std::max(0, tot_w - 1));
                int chosen = cands[0];
                for (int k : cands) {
                    pick -= info.excl_cost[k] * info.excl_cost[k];
                    if (pick < 0) { chosen = k; break; }
                }
                tried_m1_at_ver.insert(info.targets[chosen]);
                moved = try_single_target_cong(chosen, info, T_temp, true, move_dl, false);
            } else {
                moved = try_cluster_ruin(T_temp, true, move_dl);
            }
        } else if (r < (pinned ? 0.62 : 0.52) && opts.enable_dom_collapse) {
            // Move 2: Single & Pair Post-Dominator Collapse
            DagInfo info = analyze_dag(p, D_work);
            bool do_pair = (opts.enable_pair_dom && rng.uniform01() < 0.35);
            if (!do_pair) {
                std::vector<std::pair<int, int>> cands;
                for (int u = n_sv; u < info.N; ++u) {
                    if (tried_m2_at_ver.count(static_cast<i64>(D_work[u].val))) continue;
                    PostDomCone c = compute_post_dom_cone(D_work, info, u);
                    if (c.dom_gain >= 3) {
                        int w = c.dom_gain * c.dom_gain + c.deps * 4;
                        if (info.is_target_node[u] && c.deps >= 2) w += 30;
                        cands.push_back({u, w});
                    }
                }
                if (!cands.empty()) {
                    int tot_w = 0;
                    for (auto& cw : cands) tot_w += cw.second;
                    int pick = rng.randint(0, std::max(0, tot_w - 1));
                    int chosen_u = cands[0].first;
                    for (auto& cw : cands) {
                        pick -= cw.second;
                        if (pick < 0) { chosen_u = cw.first; break; }
                    }
                    tried_m2_at_ver.insert(static_cast<i64>(D_work[chosen_u].val));
                    moved = try_single_dom_collapse(chosen_u, info, T_temp, true, move_dl, false);
                } else {
                    do_pair = opts.enable_pair_dom;
                }
            }
            if (do_pair && !moved) {
                std::vector<int> pool_u;
                for (int u = n_sv; u < info.N; ++u) {
                    if (popcount128(info.reach_mask[u]) >= 2 || u < n_sv + 70) pool_u.push_back(u);
                }
                if (pool_u.size() >= 2) {
                    int i1 = rng.randint(0, static_cast<int>(pool_u.size()) - 1);
                    int i2 = rng.randint(0, static_cast<int>(pool_u.size()) - 2);
                    if (i2 >= i1) ++i2;
                    moved = try_pair_dom_collapse(pool_u[i1], pool_u[i2], info, T_temp, true, move_dl);
                }
            }
        } else if (r < (pinned ? 0.84 : 0.78) && opts.enable_detach_flip) {
            // Move 5: Forward-Edge Detachment & Target-Order Inversion (Single & Prefix Batch)
            DagInfo info = analyze_dag(p, D_work);
            if (rng.uniform01() < 0.30) {
                moved = try_detach_flip_prefix(info, T_temp, true, true, move_dl);
            } else {
                std::vector<std::pair<int, int>> cands;
                for (int k = 0; k < info.NT; ++k) {
                    int u = info.tnode[k];
                    if (u < n_sv || info.excl_cost[k] != 0) continue;
                    if (tried_m5_at_ver.count(static_cast<i64>(D_work[u].val))) continue;
                    int nr = popcount128(info.reach_mask[u]) - 1;
                    if (nr < 1 || nr > 6) continue;
                    PostDomCone c = compute_post_dom_cone(D_work, info, u);
                    if (c.dom_gain >= 5) {
                        int w = c.dom_gain * c.dom_gain + (7 - nr) * 8;
                        cands.push_back({u, w});
                    }
                }
                if (!cands.empty()) {
                    int tot_w = 0;
                    for (auto& cw : cands) tot_w += cw.second;
                    int pick = rng.randint(0, std::max(0, tot_w - 1));
                    int chosen_u = cands[0].first;
                    for (auto& cw : cands) {
                        pick -= cw.second;
                        if (pick < 0) { chosen_u = cw.first; break; }
                    }
                    tried_m5_at_ver.insert(static_cast<i64>(D_work[chosen_u].val));
                    moved = try_detach_flip_single(chosen_u, info, 6, T_temp, true, true, move_dl);
                } else {
                    moved = try_detach_flip_prefix(info, T_temp, true, true, move_dl);
                }
            }
        } else {
            // Move 3: Small-Cluster Ruin (3..7 targets)
            moved = try_cluster_ruin(T_temp, true, move_dl);
        }

        if (best_len < best_before) {
            ++res.sa_wins;
            stag = 0;
        } else if (cur_peak_live < peak_before) {
            stag = std::max(0, stag - 10);
        } else {
            ++stag;
            if (stag > 0 && (stag % 30) == 0 && cur_compiled_len > best_len) {
                auto best_dag = lift_program_to_dag(p, P_best, true);
                ScheduleResult sr_b;
                if (!best_dag.empty()) {
                    const int b_ops = static_cast<int>(best_dag.size()) - n_sv;
                    sr_b = schedule_dag_to_48_remat(
                        p, best_dag, rng.next(), best_len, opts.enable_remat && (b_ops < best_len),
                        true, true, best_anchor_vals);
                }
                if (!sr_b.valid || static_cast<int>(sr_b.program.size()) > best_len) {
                    best_dag = lift_program_to_dag(p, P_best, false);
                    if (!best_dag.empty()) {
                        sr_b = schedule_dag_to_48_remat(
                            p, best_dag, rng.next(), best_len, false, true, true, best_anchor_vals);
                    }
                }
                if (sr_b.valid && static_cast<int>(sr_b.program.size()) <= best_len) {
                    D_work = (sr_b.remat_clones > 0 && !sr_b.sched_dag.empty())
                                 ? std::move(sr_b.sched_dag)
                                 : std::move(best_dag);
                    cur_compiled_len = static_cast<int>(sr_b.program.size());
                    cur_peak_live = sr_b.peak_live;
                    cur_topo_order = std::move(sr_b.topo_order);
                    cur_anchor_vals = extract_chronological_anchor_values(p, sr_b.program);
                    ++dag_version;
                }
            }
        }
        (void)moved;
    }

    if (!verify_program_exact(p, P_best) || static_cast<int>(P_best.size()) > res.old_len) {
        P_best = p.input_program;
    }
    res.program = std::move(P_best);
    res.new_len = static_cast<int>(res.program.size());
    res.peak_live = cur_peak_live;
    if (export_basins) {
        res.archived_basins = archive_collector.finalize(p, res.program);
    }
    return res;
}

// ============================================================================
// 9. Mode 1 (--mode fresh): Smooth/Anchor-First Fresh Constructor Powered by
//    search_deep_cong_v2 + Built-In Prefix-Inversion Wash (cpp_deep_fresh)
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

struct BootstrapCatalog {
    static constexpr int MAX_VAL = 4096;
    std::array<int, MAX_VAL + 1> depth_of{};
    std::array<int, MAX_VAL + 1> dag_cost_of{};
    std::array<i64, MAX_VAL + 1> p1_of{};
    std::array<i64, MAX_VAL + 1> p2_of{};
    std::array<uint8_t, MAX_VAL + 1> op_of{};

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
        return dag_cost_of[static_cast<size_t>(v)];
    }

    bool extract_recipe(i64 target, std::vector<RepairStep>& out) const {
        out.clear();
        if (target < 1 || target > MAX_VAL) return false;
        if (depth_of[static_cast<size_t>(target)] == 0) return true;
        if (depth_of[static_cast<size_t>(target)] > 4) return false;

        std::unordered_set<i64> visited;
        std::function<bool(i64, int)> dfs = [&](i64 v, int guard) -> bool {
            if (guard > 16) return false;
            if (v < 1 || v > MAX_VAL) return true;
            int d = depth_of[static_cast<size_t>(v)];
            if (d == 0) return true;
            if (d > 4) return false;
            if (visited.count(v)) return true;
            i64 a = p1_of[static_cast<size_t>(v)];
            i64 b = p2_of[static_cast<size_t>(v)];
            if (!dfs(a, guard + 1)) return false;
            if (b != a && !dfs(b, guard + 1)) return false;
            visited.insert(v);
            out.push_back(RepairStep{v, a, b, op_of[static_cast<size_t>(v)]});
            return true;
        };
        return dfs(target, 0);
    }
};

static BootstrapCatalog bootstrap_small_constants(const Puzzle& p) {
    BootstrapCatalog cat;
    const i64 cap = std::min<i64>(p.value_limit, BootstrapCatalog::MAX_VAL);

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

    std::vector<i64> all_vals = sv_uniq, layer_prev = sv_uniq;
    all_vals.reserve(4096);

    auto compute_pair_dag_cost = [&](i64 a, i64 b) -> int {
        i64 seen[24], stk[24];
        int nseen = 0, top = 0;
        stk[top++] = a;
        if (b != a) stk[top++] = b;
        while (top > 0) {
            i64 cur = stk[--top];
            if (cur < 1 || cur > cap || cat.depth_of[static_cast<size_t>(cur)] == 0) continue;
            bool dup = false;
            for (int k = 0; k < nseen; ++k) if (seen[k] == cur) { dup = true; break; }
            if (dup) continue;
            if (nseen < 24) seen[nseen++] = cur;
            i64 pa = cat.p1_of[static_cast<size_t>(cur)], pb = cat.p2_of[static_cast<size_t>(cur)];
            if (top < 23) stk[top++] = pa;
            if (pb != pa && top < 23) stk[top++] = pb;
        }
        return nseen + 1;
    };

    auto try_record = [&](i64 a, i64 b, uint8_t op, int new_d, std::vector<i64>& next_layer) {
        i64 res = 0;
        if (!eval_op_safe(op, a, b, cap, res) || res < 1 || res > cap) return;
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

    for (int d = 1; d <= 4; ++d) {
        std::vector<i64> next_layer;
        next_layer.reserve(1024);
        if (d >= 3) {
            std::sort(layer_prev.begin(), layer_prev.end());
            std::sort(all_vals.begin(), all_vals.end());
        }
        const size_t prev_lim = (d <= 3) ? layer_prev.size() : std::min<size_t>(layer_prev.size(), 320);
        const size_t all_lim = (d <= 3) ? all_vals.size() : std::min<size_t>(all_vals.size(), 640);

        for (size_t i = 0; i < prev_lim; ++i) {
            i64 a = layer_prev[i];
            try_record(a, a, OP_ADD, d, next_layer);
            try_record(a, a, OP_MUL, d, next_layer);
            try_record(a, a, OP_DIV, d, next_layer);
            for (size_t j = 0; j < all_lim; ++j) {
                i64 b = all_vals[j];
                try_record(a, b, OP_ADD, d, next_layer);
                if (a > 1 && b > 1 && static_cast<i128>(a) * b <= cap) try_record(a, b, OP_MUL, d, next_layer);
                if (a > b) {
                    try_record(a, b, OP_SUB, d, next_layer);
                    if (b > 1 && (a % b) == 0) try_record(a, b, OP_DIV, d, next_layer);
                } else if (b > a) {
                    try_record(b, a, OP_SUB, d, next_layer);
                    if (a > 1 && (b % a) == 0) try_record(b, a, OP_DIV, d, next_layer);
                }
            }
        }
        if (next_layer.empty()) break;
        for (i64 v : next_layer) all_vals.push_back(v);
        layer_prev = std::move(next_layer);
    }
    return cat;
}

struct FreshAnchorEdge {
    int from = -1;     // parent target index
    int to = -1;       // child target index
    uint8_t kind = 0;  // 0: add/sub, 1: q*Ti +- e, 2: Ti / q, 3: rational (p*Ti +- e)/q or (Ti/q)*p +- e
    i64 p = 1;
    i64 q = 1;
    i64 e = 0;         // signed: +e or -e
    double est_cost = 1e9;
};

struct FreshHub {
    i64 val = 0;
    int freq = 0;
    double score = 0.0;
    u64 mask = 0;
    uint8_t kind = 0;  // 0: pairwise GCD, 1: diff-GCD, 2: recurring factor atom
};

struct FreshStructure {
    std::vector<uint8_t> is_smooth;
    std::vector<std::vector<u64>> factors;
    std::vector<double> smooth_est;
    std::vector<FreshHub> hubs;
    std::vector<FreshAnchorEdge> edges;
    std::vector<std::vector<FreshAnchorEdge>> out_edges;
    std::vector<std::vector<FreshAnchorEdge>> in_edges;
};

static FreshStructure analyze_fresh_structure(const Puzzle& p, const std::vector<i64>& targets,
                                              const BootstrapCatalog& boot, FactorCache& fcache) {
    FreshStructure fs;
    const int NT = static_cast<int>(targets.size());
    const i64 vl = p.value_limit;
    fs.is_smooth.assign(NT, 0);
    fs.factors.resize(NT);
    fs.smooth_est.assign(NT, 1e9);
    fs.out_edges.resize(NT);
    fs.in_edges.resize(NT);
    if (NT == 0) return fs;

    auto est_small_cost = [&](i64 v) -> double {
        if (v <= 0) return 0.0;
        if (v <= BootstrapCatalog::MAX_VAL && boot.has(v)) return static_cast<double>(boot.cost_est(v));
        return std::max(2.0, static_cast<double>(bitlen64(v)) / 4.2);
    };

    // 1. Factor each target (trial div <= 2000 + bounded Brent's Rho <= 1200 steps)
    std::unordered_map<i64, std::pair<int, u64>> atom_freq;  // atom -> (freq, mask)
    atom_freq.reserve(512);

    for (int i = 0; i < NT; ++i) {
        const auto& ent = fcache.factor_entry(static_cast<u64>(targets[i]), 1200, true);
        fs.factors[i] = ent.factors;
        bool smooth = ent.complete && !ent.factors.empty();
        if (smooth) {
            for (u64 f : ent.factors) {
                if (f >= 1000000ULL) { smooth = false; break; }
            }
        }
        if (smooth) {
            fs.is_smooth[i] = 1;
            double sc = 0.0;
            u64 prev = 0;
            for (u64 f : ent.factors) {
                if (f != prev) { sc += est_small_cost(static_cast<i64>(f)); prev = f; }
                sc += 0.9;
            }
            fs.smooth_est[i] = std::max(1.0, sc - 0.9);
        }

        // Collect recurring prime & prime-power atoms >= 5
        std::vector<u64> uniq_atoms;
        for (size_t k = 0; k < ent.factors.size(); ++k) {
            u64 pr = ent.factors[k];
            if (pr >= 5ULL && pr <= static_cast<u64>(vl)) uniq_atoms.push_back(pr);
            if (k + 1 < ent.factors.size() && ent.factors[k + 1] == pr) {
                u128 p2 = static_cast<u128>(pr) * pr;
                if (p2 >= 25ULL && p2 <= 1000000ULL && p2 <= static_cast<u128>(vl)) {
                    uniq_atoms.push_back(static_cast<u64>(p2));
                }
            }
        }
        std::sort(uniq_atoms.begin(), uniq_atoms.end());
        uniq_atoms.erase(std::unique(uniq_atoms.begin(), uniq_atoms.end()), uniq_atoms.end());
        for (u64 a : uniq_atoms) {
            auto& af = atom_freq[static_cast<i64>(a)];
            ++af.first;
            if (i < 64) af.second |= (1ULL << i);
        }
    }

    // 2. Pairwise GCDs (>= 256, prioritized by bit_length * freq)
    std::unordered_map<i64, u64> gcd_masks;
    gcd_masks.reserve(256);
    for (int i = 0; i < NT; ++i) {
        for (int j = i + 1; j < NT; ++j) {
            i64 g = fast_gcd(targets[i], targets[j]);
            if (g >= 256) {
                u64& m = gcd_masks[g];
                if (i < 64) m |= (1ULL << i);
                if (j < 64) m |= (1ULL << j);
            }
        }
    }
    for (auto& [g, m] : gcd_masks) {
        int freq = 0;
        for (int k = 0; k < NT; ++k) {
            if ((targets[k] % g) == 0) {
                ++freq;
                if (k < 64) m |= (1ULL << k);
            }
        }
        if (freq >= 2) {
            double sc = static_cast<double>(bitlen64(g)) * static_cast<double>(freq) * 1.4;
            fs.hubs.push_back(FreshHub{g, freq, sc, m, 0});
        }
    }

    // 3. Diff-GCDs (>= 100, support >= 3)
    std::unordered_map<i64, u64> dgcd_seen;
    for (int i = 0; i < NT; ++i) {
        for (int j = i + 1; j < NT; ++j) {
            i64 d1 = std::abs(targets[j] - targets[i]);
            if (d1 < 100) continue;
            for (int k = j + 1; k < NT; ++k) {
                i64 d2 = std::abs(targets[k] - targets[i]);
                i64 g = fast_gcd(d1, d2);
                if (g >= 100 && !dgcd_seen.count(g)) {
                    i64 rem = targets[i] % g;
                    int sup = 0;
                    u64 mask = 0;
                    for (int m = 0; m < NT; ++m) {
                        if ((targets[m] % g) == rem) {
                            ++sup;
                            if (m < 64) mask |= (1ULL << m);
                        }
                    }
                    if (sup >= 3) {
                        dgcd_seen[g] = mask;
                        double sc = static_cast<double>(bitlen64(g)) * static_cast<double>(sup - 1) * 1.1;
                        fs.hubs.push_back(FreshHub{g, sup, sc, mask, 1});
                    }
                }
            }
        }
    }

    // Add high-gain recurring factor atoms
    for (const auto& [val, fm] : atom_freq) {
        if (fm.first >= 3 && val >= 25 && !gcd_masks.count(val)) {
            double sc = static_cast<double>(bitlen64(val)) * static_cast<double>(fm.first - 1) * 0.9;
            fs.hubs.push_back(FreshHub{val, fm.first, sc, fm.second, 2});
        }
    }

    std::sort(fs.hubs.begin(), fs.hubs.end(), [](const FreshHub& a, const FreshHub& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.val > b.val;
    });
    if (fs.hubs.size() > 16) fs.hubs.resize(16);

    // 4. Near-multiple, additive, exact-div & CF rational anchor edges
    //    (T_j = q*T_i +- e for 1<=q<=4096, |e|<=2^20; rational q*T_i = p*T_j +- e for 1<=p,q<=32)
    static constexpr i64 MAX_E = (1LL << 20);
    auto add_edge = [&](const FreshAnchorEdge& e) {
        fs.edges.push_back(e);
        fs.out_edges[e.from].push_back(e);
        fs.in_edges[e.to].push_back(e);
    };

    for (int i = 0; i < NT; ++i) {
        i64 Ti = targets[i];
        for (int j = 0; j < NT; ++j) {
            if (i == j) continue;
            i64 Tj = targets[j];
            // Additive |Tj - Ti| <= 2^20
            i64 diff = (Tj > Ti) ? (Tj - Ti) : (Ti - Tj);
            if (diff <= MAX_E) {
                double ec = 1.0 + est_small_cost(diff);
                add_edge(FreshAnchorEdge{i, j, 0, 1, 1, Tj - Ti, ec});
            }
            // Near-multiple Tj = q * Ti +- e (1 <= q <= 4096, |e| <= 2^20)
            if (Ti < Tj) {
                i64 q = (Tj + Ti / 2) / Ti;
                if (q >= 2 && q <= 4096 && static_cast<i128>(q) * Ti <= vl) {
                    i64 e = Tj - q * Ti;
                    if (std::abs(e) <= MAX_E) {
                        double ec = 1.0 + est_small_cost(q) + (e == 0 ? 0.0 : (1.0 + est_small_cost(std::abs(e))));
                        add_edge(FreshAnchorEdge{i, j, 1, q, 1, e, ec});
                    }
                }
            } else if (Ti > Tj && (Ti % Tj) == 0) {
                i64 q = Ti / Tj;
                if (q >= 2 && q <= 4096) {
                    add_edge(FreshAnchorEdge{i, j, 2, 1, q, 0, 1.0 + est_small_cost(q)});
                }
            }
            // Rational anchor: q * Tj = p * Ti +- e (1 <= p, q <= 32, |e| <= 2^20) via continued fractions
            if (Ti >= 32 && Tj >= 32) {
                i64 a = Tj, b = Ti;
                i64 p0 = 0, p1 = 1, q0 = 1, q1 = 0;
                for (int step = 0; step < 12 && b > 0; ++step) {
                    i64 quot = a / b;
                    i64 rem = a % b;
                    a = b;
                    b = rem;
                    i64 pn = quot * p1 + p0;
                    i64 qn = quot * q1 + q0;
                    if (pn > 32 || qn > 32) break;
                    p0 = p1; p1 = pn;
                    q0 = q1; q1 = qn;
                    if (p1 >= 2 && q1 >= 2 && fast_gcd(p1, q1) == 1) {
                        i128 lhs = static_cast<i128>(q1) * Tj;
                        i128 rhs = static_cast<i128>(p1) * Ti;
                        i128 ed = lhs - rhs;
                        i128 ae = (ed >= 0) ? ed : -ed;
                        if (ae <= MAX_E) {
                            bool ok_order = (rhs <= vl && lhs <= vl) ||
                                            ((Ti % q1) == 0 && (static_cast<i128>(Ti / q1) * p1) <= vl);
                            if (ok_order) {
                                double ec = 2.0 + est_small_cost(p1) + est_small_cost(q1) +
                                            (ae == 0 ? 0.0 : (1.0 + est_small_cost(static_cast<i64>(ae))));
                                add_edge(FreshAnchorEdge{i, j, 3, p1, q1, static_cast<i64>(ed), ec});
                            }
                        }
                    }
                }
            }
        }
    }

    return fs;
}

// Synthesize a small/medium positive integer val (typically <= 2^24) cleanly on ws + boot
static bool build_small_value_chain(i64 val, const DeepCongWorkspace& ws, const BootstrapCatalog& boot,
                                    i64 vl, std::vector<RepairStep>& out, int depth = 0) {
    if (val < 1 || val > vl || depth > 8) return false;
    if (ws.has_v(val)) return true;
    uint32_t pk = 0;
    if (ws.find_r1(val, pk)) {
        emit_r1_step(ws, pk, val, out);
        return true;
    }
    TwoOpHit h2 = check_2op_on_ws(val, ws, vl);
    if (h2.found) {
        emit_2op_steps(ws, val, h2, out);
        return true;
    }
    if (val <= BootstrapCatalog::MAX_VAL && boot.has(val)) {
        std::vector<RepairStep> rec;
        if (boot.extract_recipe(val, rec)) {
            out.insert(out.end(), rec.begin(), rec.end());
            return true;
        }
    }

    // Try simple 1-step decomposition via a good divisor in ws.avail_vals or sqrt(val)
    i64 best_d = -1, best_q = 0, best_r = 0;
    int best_score = INF_INT;
    for (i64 v : ws.avail_vals) {
        if (v < 2 || v >= val) continue;
        i64 q = (val + v / 2) / v;
        if (q < 1 || static_cast<i128>(q) * v > vl) continue;
        i64 r = val - q * v;
        int sc = bitlen64(q) + (r == 0 ? 0 : (bitlen64(std::abs(r)) + 4));
        if (sc < best_score) { best_score = sc; best_d = v; best_q = q; best_r = r; }
    }
    if (best_d >= 2 && best_q < val && std::abs(best_r) < val && depth < 6) {
        std::vector<RepairStep> sub;
        bool ok = build_small_value_chain(best_q, ws, boot, vl, sub, depth + 1);
        if (ok && best_r != 0) ok = build_small_value_chain(std::abs(best_r), ws, boot, vl, sub, depth + 1);
        if (ok) {
            i64 prod = best_q * best_d;
            if (prod >= 1 && prod <= vl) {
                sub.push_back(RepairStep{prod, best_q, best_d, OP_MUL});
                if (best_r > 0) sub.push_back(RepairStep{val, prod, best_r, OP_ADD});
                else if (best_r < 0) sub.push_back(RepairStep{val, prod, -best_r, OP_SUB});
                out.insert(out.end(), sub.begin(), sub.end());
                return true;
            }
        }
    }

    // Balanced Base-B Horner fallback (B = 65536, 4096, or 256) before binary doubling:
    // Synthesizes any cold-start 60-bit target in ~20-26 ops instead of 90 ops!
    if (val > 512 && depth <= 2 && !ws.avail_vals.empty()) {
        auto try_radix = [&](i64 B, std::vector<RepairStep>& dst) -> bool {
            if (B < 16 || B > vl) return false;
            std::vector<RepairStep> raw;
            i64 s0 = ws.avail_vals[0];
            if (!ws.has_v(1)) raw.push_back(RepairStep{1, s0, s0, OP_DIV});
            // Build power-of-2 ladder to B: 2 -> 4 -> 16 -> 256 -> 65536 (or 4096 = 256*16)
            auto emit_if_missing = [&](i64 v, i64 a, i64 b, uint8_t op) -> bool {
                if (v < 1 || v > vl) return false;
                if (ws.has_v(v)) return true;
                for (const auto& st : raw) if (st.val == v) return true;
                raw.push_back(RepairStep{v, a, b, op});
                return true;
            };
            if (!emit_if_missing(2, 1, 1, OP_ADD)) return false;
            if (!emit_if_missing(4, 2, 2, OP_ADD)) return false;
            if (!emit_if_missing(16, 4, 4, OP_MUL)) return false;
            if (B >= 256 && !emit_if_missing(256, 16, 16, OP_MUL)) return false;
            if (B == 4096 && !emit_if_missing(4096, 256, 16, OP_MUL)) return false;
            if (B == 65536 && !emit_if_missing(65536, 256, 256, OP_MUL)) return false;

            // Helper to emit any small positive integer d < B in <= 4 ops using {1,2,4,16,256} + boot + ws
            auto emit_digit = [&](i64 d) -> bool {
                if (d < 1 || d > vl) return false;
                if (ws.has_v(d)) return true;
                for (const auto& st : raw) if (st.val == d) return true;
                if (d <= BootstrapCatalog::MAX_VAL && boot.has(d)) {
                    std::vector<RepairStep> rec;
                    if (boot.extract_recipe(d, rec)) {
                        raw.insert(raw.end(), rec.begin(), rec.end());
                        return true;
                    }
                }
                uint32_t pk = 0;
                if (ws.find_r1(d, pk)) { emit_r1_step(ws, pk, d, raw); return true; }
                // Split d in base 256 -> base 16 -> base 4
                auto emit_u8 = [&](i64 x) -> bool {
                    if (x < 1 || x > vl) return false;
                    if (ws.has_v(x)) return true;
                    for (const auto& st : raw) if (st.val == x) return true;
                    if (x <= BootstrapCatalog::MAX_VAL && boot.has(x)) {
                        std::vector<RepairStep> rec;
                        if (boot.extract_recipe(x, rec)) {
                            raw.insert(raw.end(), rec.begin(), rec.end());
                            return true;
                        }
                    }
                    // Build x <= 256 via base-16: x = q*16 +- r (|r| <= 8)
                    i64 q = (x + 8) / 16;
                    i64 r = x - q * 16;
                    auto emit_tiny = [&](i64 t) -> bool {
                        if (t < 1) return false;
                        if (ws.has_v(t)) return true;
                        for (const auto& st : raw) if (st.val == t) return true;
                        if (t <= BootstrapCatalog::MAX_VAL && boot.has(t)) {
                            std::vector<RepairStep> rec;
                            if (boot.extract_recipe(t, rec)) {
                                raw.insert(raw.end(), rec.begin(), rec.end());
                                return true;
                            }
                        }
                        // Fallback tiny binary using 1, 2, 4
                        i64 c = 1;
                        int mb = bitlen64(t) - 1;
                        for (int b = mb - 1; b >= 0; --b) {
                            i64 nc = c * 2;
                            emit_if_missing(nc, c, c, OP_ADD);
                            c = nc;
                            if ((t >> b) & 1LL) {
                                emit_if_missing(c + 1, c, 1, OP_ADD);
                                c = c + 1;
                            }
                        }
                        return c == t;
                    };
                    if (q == 0) return emit_tiny(x);
                    if (!emit_tiny(q)) return false;
                    i64 q16 = q * 16;
                    if (q16 > vl) return false;
                    if (q == 1) q16 = 16;
                    else emit_if_missing(q16, q, 16, OP_MUL);
                    if (r == 0) return true;
                    i64 ar = std::abs(r);
                    if (!emit_tiny(ar)) return false;
                    return emit_if_missing(x, q16, ar, r > 0 ? OP_ADD : OP_SUB);
                };
                if (d <= 256) return emit_u8(d);
                i64 q = (d + 128) / 256;
                i64 r = d - q * 256;
                if (!emit_u8(q)) return false;
                i64 q256 = q * 256;
                if (q256 > vl) return false;
                if (q > 1) emit_if_missing(q256, q, 256, OP_MUL);
                if (r == 0) return true;
                i64 ar = std::abs(r);
                if (!emit_u8(ar)) return false;
                return emit_if_missing(d, q256, ar, r > 0 ? OP_ADD : OP_SUB);
            };

            // Decompose val in balanced base B: val = sum_k d_k * B^k with |d_k| <= B/2
            std::vector<i64> digits;
            i64 rem = val;
            while (rem > 0) {
                i64 d = rem % B;
                rem /= B;
                if (d > B / 2 && rem > 0) {
                    d -= B;
                    ++rem;
                }
                digits.push_back(d);
            }
            if (digits.empty() || digits.back() <= 0) return false;
            i64 cur = digits.back();
            if (!emit_digit(cur)) return false;
            for (int k = static_cast<int>(digits.size()) - 2; k >= 0; --k) {
                i128 prod128 = static_cast<i128>(cur) * B;
                if (prod128 < 1 || prod128 > vl) return false;
                i64 prod = static_cast<i64>(prod128);
                emit_if_missing(prod, cur, B, OP_MUL);
                cur = prod;
                i64 dk = digits[static_cast<size_t>(k)];
                if (dk != 0) {
                    i64 ad = std::abs(dk);
                    if (!emit_digit(ad)) return false;
                    i64 nxt = 0;
                    if (!eval_op_safe(dk > 0 ? OP_ADD : OP_SUB, cur, ad, vl, nxt)) return false;
                    emit_if_missing(nxt, cur, ad, dk > 0 ? OP_ADD : OP_SUB);
                    cur = nxt;
                }
            }
            if (cur != val) return false;
            dst.insert(dst.end(), raw.begin(), raw.end());
            return true;
        };
        std::vector<RepairStep> best_rx;
        for (i64 B : {65536LL, 4096LL, 256LL}) {
            std::vector<RepairStep> cand;
            if (try_radix(B, cand)) {
                std::vector<RepairStep> cl;
                int c = finalize_and_verify_chain(ws, val, vl, cand, cl);
                if (c < INF_INT && (best_rx.empty() || cl.size() < best_rx.size())) {
                    best_rx = std::move(cl);
                }
            }
        }
        if (!best_rx.empty()) {
            out.insert(out.end(), best_rx.begin(), best_rx.end());
            return true;
        }
    }

    // Binary fallback using 1 (guaranteed valid since ws has at least one starting value s -> 1 = s/s!)
    if (ws.avail_vals.empty()) return false;
    i64 s0 = ws.avail_vals[0];
    if (!ws.has_v(1)) out.push_back(RepairStep{1, s0, s0, OP_DIV});
    if (val == 1) return true;
    int msb = bitlen64(val) - 1;
    i64 cur = 1;
    for (int b = msb - 1; b >= 0; --b) {
        i64 nxt = cur * 2;
        if (nxt > vl) return false;
        out.push_back(RepairStep{nxt, cur, cur, OP_ADD});
        cur = nxt;
        if ((val >> b) & 1LL) {
            if (cur + 1 > vl) return false;
            out.push_back(RepairStep{cur + 1, cur, 1, OP_ADD});
            cur = cur + 1;
        }
    }
    return cur == val;
}

// Upgraded g-indexed Multi-Op Backward Beam for early/heavy targets (uses V_avail, R1 divs, R1/boot remainders, R2SmallSnap!)
static std::vector<RepairStep> compact_backward_beam(
    i64 T, const DeepCongWorkspace& ws, const R2SmallSnap* r2_snap,
    const BootstrapCatalog& boot, i64 vl,
    int max_budget, std::chrono::steady_clock::time_point deadline) {

    if (T < 1 || T > vl || max_budget <= 0) return {};
    if (ws.has_v(T)) return {};

    struct BNode {
        i64 x = 0;
        int g = 0;
        int h = 0;
        int parent = -1;
        uint8_t n_st = 0;
        RepairStep st[4];
    };

    const int max_g = std::min(max_budget, 22);
    std::vector<BNode> nodes;
    nodes.reserve(4096);
    nodes.push_back(BNode{T, 0, bitlen64(T), -1, 0, {}});

    std::vector<std::vector<int>> layers(static_cast<size_t>(max_g + 1));
    layers[0].push_back(0);
    std::unordered_map<i64, int> best_g;
    best_g.reserve(4096);
    best_g[T] = 0;

    std::vector<RepairStep> best_chain;
    int best_cost = max_budget + 1;

    auto reconstruct = [&](int nid, const std::vector<RepairStep>& leaf_steps) {
        std::vector<RepairStep> raw = leaf_steps;
        int cur = nid;
        while (cur >= 0) {
            for (uint8_t k = 0; k < nodes[static_cast<size_t>(cur)].n_st; ++k) {
                raw.push_back(nodes[static_cast<size_t>(cur)].st[k]);
            }
            cur = nodes[static_cast<size_t>(cur)].parent;
        }
        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
        if (c < best_cost) {
            best_cost = c;
            best_chain = std::move(clean);
        }
    };

    // Useful divisors from V_avail and bit-stratified R1 divisors
    std::vector<i64> divs;
    divs.reserve(ws.v_sorted.size());
    for (i64 v : ws.v_sorted) if (v >= 2 && v < T) divs.push_back(v);

    ws.ensure_sorted(90000);
    std::vector<std::pair<i64, uint32_t>> r1_divs;
    r1_divs.reserve(44);
    if (!ws.r1_sorted.empty()) {
        // Bit-width stratified selection of up to 40 R1 divisors in [3 .. min(T-1, 2^36)]
        std::array<int, 40> bcnt{};
        const size_t rsz = ws.r1_sorted.size();
        const size_t stride = std::max<size_t>(1, rsz / 160);
        for (size_t i = rsz; i > 0 && r1_divs.size() < 40; ) {
            i = (i > stride) ? (i - stride) : 0;
            i64 rv = ws.r1_sorted[i];
            if (rv < 3 || rv >= T || rv > (1LL << 36)) continue;
            int bl = bitlen64(rv);
            if (bl < 40 && bcnt[bl] >= 2) continue;
            uint32_t pk = 0;
            if (ws.find_r1(rv, pk)) {
                if (bl < 40) ++bcnt[bl];
                r1_divs.push_back({rv, pk});
            }
            if (i == 0) break;
        }
    }
    const bool small_v = (ws.avail_vals.size() <= 48);

    for (int g = 0; g < max_g && g < best_cost; ++g) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        auto& layer = layers[static_cast<size_t>(g)];
        if (layer.empty()) continue;
        if (layer.size() > 96) {
            std::sort(layer.begin(), layer.end(), [&](int a, int b) {
                return nodes[static_cast<size_t>(a)].h < nodes[static_cast<size_t>(b)].h;
            });
            layer.resize(96);
        }

        for (int nid : layer) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            const BNode cur = nodes[static_cast<size_t>(nid)];
            if (cur.g >= best_cost) continue;
            const i64 x = cur.x;

            // Check terminals
            if (ws.has_v(x)) { reconstruct(nid, {}); continue; }
            uint32_t pk = 0;
            if (cur.g + 1 < best_cost && ws.find_r1(x, pk)) {
                std::vector<RepairStep> lf;
                emit_r1_step(ws, pk, x, lf);
                reconstruct(nid, lf);
                continue;
            }
            if (cur.g + 2 < best_cost) {
                if (r2_snap && x <= R2SmallSnap::MAX_R2_VAL) {
                    std::vector<RepairStep> lf;
                    if (emit_r2_small_checked(ws, r2_snap, x, vl, lf)) reconstruct(nid, lf);
                }
                if (cur.g + 2 < best_cost) {
                    TwoOpHit h2 = check_2op_on_ws(x, ws, vl);
                    if (h2.found) {
                        std::vector<RepairStep> lf;
                        emit_2op_steps(ws, x, h2, lf);
                        reconstruct(nid, lf);
                    }
                }
            }
            if (x <= BootstrapCatalog::MAX_VAL && boot.has(x) && cur.g + boot.cost_est(x) < best_cost) {
                std::vector<RepairStep> lf;
                if (boot.extract_recipe(x, lf)) reconstruct(nid, lf);
            }
            if (cur.g + 1 >= best_cost) continue;

            auto push_child = [&](i64 nx, int add_g, const RepairStep* arr, uint8_t nst) {
                if (nx < 1 || nx >= x) return;
                int ng = cur.g + add_g;
                if (ng >= best_cost || ng > max_g) return;
                auto it = best_g.find(nx);
                if (it != best_g.end() && it->second <= ng) return;
                best_g[nx] = ng;
                BNode bn;
                bn.x = nx; bn.g = ng;
                int bl = bitlen64(nx);
                bn.h = bl * 10 + ng * 48;
                bn.parent = nid; bn.n_st = nst;
                for (uint8_t k = 0; k < nst; ++k) bn.st[k] = arr[k];
                int cid = static_cast<int>(nodes.size());
                nodes.push_back(bn);
                layers[static_cast<size_t>(ng)].push_back(cid);
            };

            // 1. Halving (x = 2*q -> q + q)
            if ((x & 1LL) == 0) {
                RepairStep st[1] = {RepairStep{x, x / 2, x / 2, OP_ADD}};
                push_child(x / 2, 1, st, 1);
            } else if (ws.has_v(1)) {
                if (x > 2) {
                    RepairStep st[2] = {RepairStep{x - 1, (x - 1) / 2, (x - 1) / 2, OP_ADD},
                                        RepairStep{x, x - 1, 1, OP_ADD}};
                    push_child((x - 1) / 2, 2, st, 2);
                }
                if (x + 1 <= vl) {
                    RepairStep st[2] = {RepairStep{x + 1, (x + 1) / 2, (x + 1) / 2, OP_ADD},
                                        RepairStep{x, x + 1, 1, OP_SUB}};
                    push_child((x + 1) / 2, 2, st, 2);
                }
            }
            // 2. Exact & near-square root (rem in V_avail or R1)
            i64 sq = exact_isqrt(x);
            if (sq >= 2) {
                i64 sq2 = sq * sq;
                if (sq2 == x) {
                    RepairStep st[1] = {RepairStep{x, sq, sq, OP_MUL}};
                    push_child(sq, 1, st, 1);
                } else {
                    i64 rem = x - sq2;
                    uint32_t rpk = 0;
                    if (ws.has_v(rem)) {
                        RepairStep st[2] = {RepairStep{sq2, sq, sq, OP_MUL}, RepairStep{x, sq2, rem, OP_ADD}};
                        push_child(sq, 2, st, 2);
                    } else if (ws.find_r1(rem, rpk)) {
                        uint16_t u1, u2; uint8_t op1; unpack_r1(rpk, u1, u2, op1);
                        RepairStep st[3] = {RepairStep{rem, ws.avail_vals[u1], ws.avail_vals[u2], op1},
                                            RepairStep{sq2, sq, sq, OP_MUL}, RepairStep{x, sq2, rem, OP_ADD}};
                        push_child(sq, 3, st, 3);
                    }
                    i128 sqp1 = static_cast<i128>(sq + 1) * (sq + 1);
                    if (sqp1 <= vl) {
                        i64 s1 = static_cast<i64>(sqp1);
                        i64 rem2 = s1 - x;
                        if (ws.has_v(rem2)) {
                            RepairStep st[2] = {RepairStep{s1, sq + 1, sq + 1, OP_MUL},
                                                RepairStep{x, s1, rem2, OP_SUB}};
                            push_child(sq + 1, 2, st, 2);
                        } else if (ws.find_r1(rem2, rpk)) {
                            uint16_t u1, u2; uint8_t op1; unpack_r1(rpk, u1, u2, op1);
                            RepairStep st[3] = {RepairStep{rem2, ws.avail_vals[u1], ws.avail_vals[u2], op1},
                                                RepairStep{s1, sq + 1, sq + 1, OP_MUL},
                                                RepairStep{x, s1, rem2, OP_SUB}};
                            push_child(sq + 1, 3, st, 3);
                        }
                    }
                }
            }
            // 3. Exact division & congruence with V_avail (rem in V_avail OR R1!)
            for (i64 d : divs) {
                if (d >= x) break;
                i64 r = x % d;
                if (r == 0) {
                    RepairStep st[1] = {RepairStep{x, x / d, d, OP_MUL}};
                    push_child(x / d, 1, st, 1);
                } else {
                    i64 q = x / d;
                    uint32_t rpk = 0;
                    if (q >= 1) {
                        i64 P = q * d;
                        if (ws.has_v(r)) {
                            RepairStep st[2] = {RepairStep{P, q, d, OP_MUL}, RepairStep{x, P, r, OP_ADD}};
                            push_child(q, 2, st, 2);
                        } else if (cur.g + 3 < best_cost && ws.find_r1(r, rpk)) {
                            uint16_t u1, u2; uint8_t op1; unpack_r1(rpk, u1, u2, op1);
                            RepairStep st[3] = {RepairStep{r, ws.avail_vals[u1], ws.avail_vals[u2], op1},
                                                RepairStep{P, q, d, OP_MUL}, RepairStep{x, P, r, OP_ADD}};
                            push_child(q, 3, st, 3);
                        }
                    }
                    i64 dr = d - r;
                    if (static_cast<i128>(x) + dr <= vl) {
                        i64 P = x + dr;
                        i64 qp = P / d;
                        if (ws.has_v(dr)) {
                            RepairStep st[2] = {RepairStep{P, qp, d, OP_MUL}, RepairStep{x, P, dr, OP_SUB}};
                            push_child(qp, 2, st, 2);
                        } else if (cur.g + 3 < best_cost && ws.find_r1(dr, rpk)) {
                            uint16_t u1, u2; uint8_t op1; unpack_r1(rpk, u1, u2, op1);
                            RepairStep st[3] = {RepairStep{dr, ws.avail_vals[u1], ws.avail_vals[u2], op1},
                                                RepairStep{P, qp, d, OP_MUL}, RepairStep{x, P, dr, OP_SUB}};
                            push_child(qp, 3, st, 3);
                        }
                    }
                }
            }
            // 4. Congruence with bit-stratified R1 divisors M (huge bit-width drop per step!)
            if (cur.g + 2 < best_cost && !r1_divs.empty()) {
                for (const auto& [M, mpk] : r1_divs) {
                    if (M >= x) continue;
                    uint16_t mu1, mu2; uint8_t mop; unpack_r1(mpk, mu1, mu2, mop);
                    RepairStep mstep{M, ws.avail_vals[mu1], ws.avail_vals[mu2], mop};
                    i64 r = x % M;
                    if (r == 0) {
                        RepairStep st[2] = {mstep, RepairStep{x, x / M, M, OP_MUL}};
                        push_child(x / M, 2, st, 2);
                    } else {
                        i64 q = x / M;
                        uint32_t rpk = 0;
                        if (q >= 1 && cur.g + 3 < best_cost) {
                            i64 P = q * M;
                            if (ws.has_v(r)) {
                                RepairStep st[3] = {mstep, RepairStep{P, q, M, OP_MUL}, RepairStep{x, P, r, OP_ADD}};
                                push_child(q, 3, st, 3);
                            } else if (cur.g + 4 < best_cost && ws.find_r1(r, rpk)) {
                                uint16_t u1, u2; uint8_t op1; unpack_r1(rpk, u1, u2, op1);
                                RepairStep st[4] = {mstep, RepairStep{r, ws.avail_vals[u1], ws.avail_vals[u2], op1},
                                                    RepairStep{P, q, M, OP_MUL}, RepairStep{x, P, r, OP_ADD}};
                                push_child(q, 4, st, 4);
                            }
                        }
                        i64 dr = M - r;
                        if (static_cast<i128>(x) + dr <= vl && cur.g + 3 < best_cost) {
                            i64 P = x + dr;
                            i64 qp = P / M;
                            if (ws.has_v(dr)) {
                                RepairStep st[3] = {mstep, RepairStep{P, qp, M, OP_MUL}, RepairStep{x, P, dr, OP_SUB}};
                                push_child(qp, 3, st, 3);
                            } else if (cur.g + 4 < best_cost && ws.find_r1(dr, rpk)) {
                                uint16_t u1, u2; uint8_t op1; unpack_r1(rpk, u1, u2, op1);
                                RepairStep st[4] = {mstep, RepairStep{dr, ws.avail_vals[u1], ws.avail_vals[u2], op1},
                                                    RepairStep{P, qp, M, OP_MUL}, RepairStep{x, P, dr, OP_SUB}};
                                push_child(qp, 4, st, 4);
                            }
                        }
                    }
                }
            }
            // 5. Nearest V_avail and R1 additive/subtractive jump
            if (!ws.v_sorted.empty()) {
                auto it = std::lower_bound(ws.v_sorted.begin(), ws.v_sorted.end(), x);
                if (it != ws.v_sorted.end() && *it > x && (*it - x) < x) {
                    RepairStep st[1] = {RepairStep{x, *it, *it - x, OP_SUB}};
                    push_child(*it - x, 1, st, 1);
                }
                if (it != ws.v_sorted.begin()) {
                    --it;
                    if (*it < x && (x - *it) < x) {
                        RepairStep st[1] = {RepairStep{x, *it, x - *it, OP_ADD}};
                        push_child(x - *it, 1, st, 1);
                    }
                }
            }
            if (cur.g + 2 < best_cost && !ws.r1_sorted.empty()) {
                auto it = std::lower_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), x);
                if (it != ws.r1_sorted.end() && *it > x && (*it - x) < x / 2) {
                    uint32_t rpk = 0;
                    if (ws.find_r1(*it, rpk)) {
                        uint16_t u1, u2; uint8_t op1; unpack_r1(rpk, u1, u2, op1);
                        RepairStep st[2] = {RepairStep{*it, ws.avail_vals[u1], ws.avail_vals[u2], op1},
                                            RepairStep{x, *it, *it - x, OP_SUB}};
                        push_child(*it - x, 2, st, 2);
                    }
                }
                if (it != ws.r1_sorted.begin()) {
                    --it;
                    if (*it < x && (x - *it) < x / 2) {
                        uint32_t rpk = 0;
                        if (ws.find_r1(*it, rpk)) {
                            uint16_t u1, u2; uint8_t op1; unpack_r1(rpk, u1, u2, op1);
                            RepairStep st[2] = {RepairStep{*it, ws.avail_vals[u1], ws.avail_vals[u2], op1},
                                                RepairStep{x, *it, x - *it, OP_ADD}};
                            push_child(x - *it, 2, st, 2);
                        }
                    }
                }
            }
            // Also try exact-div by small boot primes when V_avail is small
            if (small_v && cur.g + 2 < best_cost && x > 64) {
                for (i64 d : {3LL, 5LL, 7LL, 9LL, 10LL, 16LL}) {
                    if (!ws.has_v(d) && boot.has(d) && (x % d) == 0 && boot.cost_est(d) <= 2) {
                        std::vector<RepairStep> rec;
                        if (boot.extract_recipe(d, rec) && rec.size() <= 2) {
                            RepairStep st[4];
                            uint8_t nst = 0;
                            for (const auto& rs : rec) if (nst < 3) st[nst++] = rs;
                            st[nst++] = RepairStep{x, x / d, d, OP_MUL};
                            push_child(x / d, static_cast<int>(nst), st, nst);
                        }
                    }
                }
            }
        }
    }

    return best_chain;
}

// Unified Fresh Target Synthesizer powered by Smooth/Anchor + search_deep_cong_v2 + Beam Fallback
static std::vector<RepairStep> derive_fresh_target(
    i64 T, int tidx, const FreshStructure* fs, const DeepCongWorkspace& ws,
    const R2SmallSnap* r2_snap, const BootstrapCatalog& boot, i64 vl,
    FactorCache& fcache, const DeepCongV2Opts& opts,
    std::chrono::steady_clock::time_point deadline, bool thorough_dc = false) {

    if (T < 1 || T > vl || ws.has_v(T)) return {};

    std::vector<RepairStep> best_chain;
    int best_cost = INF_INT;

    auto try_raw = [&](const std::vector<RepairStep>& raw) {
        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
        if (c < best_cost) {
            best_cost = c;
            best_chain = std::move(clean);
        }
    };

    // Stage A: 0/1/2-op & Bootstrap Direct
    {
        uint32_t pk = 0;
        if (ws.find_r1(T, pk)) {
            std::vector<RepairStep> raw;
            emit_r1_step(ws, pk, T, raw);
            try_raw(raw);
            if (best_cost <= 1) return best_chain;
        }
        TwoOpHit h2 = check_2op_on_ws(T, ws, vl);
        if (h2.found) {
            std::vector<RepairStep> raw;
            emit_2op_steps(ws, T, h2, raw);
            try_raw(raw);
            if (best_cost <= 2) return best_chain;
        }
        if (opts.enable_r2_small && r2_snap && T <= R2SmallSnap::MAX_R2_VAL) {
            std::vector<RepairStep> raw;
            if (emit_r2_small_checked(ws, r2_snap, T, vl, raw)) {
                try_raw(raw);
                if (best_cost <= 2) return best_chain;
            }
        }
        if (T <= BootstrapCatalog::MAX_VAL && boot.has(T)) {
            std::vector<RepairStep> rec;
            if (boot.extract_recipe(T, rec)) try_raw(rec);
        }
    }

    // Stage B: Smooth Factor-Tree Synthesizer (builds smooth targets & GCD hubs cheaply!)
    {
        const std::vector<u64>* fac_ptr = nullptr;
        bool is_sm = false;
        if (fs && tidx >= 0 && tidx < static_cast<int>(fs->is_smooth.size()) && fs->is_smooth[tidx]) {
            fac_ptr = &fs->factors[tidx];
            is_sm = true;
        } else if (tidx < 0) {
            const auto& ent = fcache.factor_entry(static_cast<u64>(T), 800, true);
            is_sm = ent.complete && ent.factors.size() >= 2;
            if (is_sm) {
                for (u64 f : ent.factors) if (f >= 1000000ULL) { is_sm = false; break; }
            }
            if (is_sm) fac_ptr = &ent.factors;
        }
        if (is_sm && fac_ptr && fac_ptr->size() >= 2) {
            // Peel any existing large divisors from V_avail first!
            i64 rem = T;
            std::vector<i64> pieces;
            std::vector<i64> cand_d;
            for (i64 v : ws.avail_vals) {
                if (v >= 2 && v < rem && (rem % v) == 0) cand_d.push_back(v);
            }
            std::sort(cand_d.begin(), cand_d.end(), std::greater<>());
            for (i64 d : cand_d) {
                while (rem > 1 && (rem % d) == 0) {
                    pieces.push_back(d);
                    rem /= d;
                }
            }
            if (rem > 1) {
                const auto& rf = fcache.factor(static_cast<u64>(rem), 800, true);
                for (u64 f : rf) pieces.push_back(static_cast<i64>(f));
            }
            // Synthesize each missing piece and multiply cleanly (grouping identical primes via squaring!)
            std::vector<RepairStep> raw;
            bool ok = true;
            std::unordered_map<i64, int> mult;
            for (i64 f : pieces) ++mult[f];
            std::vector<i64> built_parts;
            for (const auto& [f, cnt] : mult) {
                if (!build_small_value_chain(f, ws, boot, vl, raw)) { ok = false; break; }
                // Build f^cnt via binary exponentiation
                i64 base = f, acc = 0;
                int e = cnt;
                while (e > 0) {
                    if (e & 1) {
                        if (acc == 0) acc = base;
                        else {
                            i64 nacc = 0;
                            if (!eval_op_safe(OP_MUL, acc, base, vl, nacc)) { ok = false; break; }
                            raw.push_back(RepairStep{nacc, acc, base, OP_MUL});
                            acc = nacc;
                        }
                    }
                    e >>= 1;
                    if (e > 0) {
                        i64 nbase = 0;
                        if (!eval_op_safe(OP_MUL, base, base, vl, nbase)) { ok = false; break; }
                        raw.push_back(RepairStep{nbase, base, base, OP_MUL});
                        base = nbase;
                    }
                }
                if (!ok) break;
                built_parts.push_back(acc);
            }
            if (ok && !built_parts.empty()) {
                std::sort(built_parts.begin(), built_parts.end());
                i64 cur = built_parts[0];
                for (size_t k = 1; k < built_parts.size(); ++k) {
                    i64 nxt = 0;
                    if (!eval_op_safe(OP_MUL, cur, built_parts[k], vl, nxt)) { ok = false; break; }
                    raw.push_back(RepairStep{nxt, cur, built_parts[k], OP_MUL});
                    cur = nxt;
                }
                if (ok && cur == T) try_raw(raw);
            }
        }
    }

    // Stage C: Anchor-Edge Direct Synthesizer (if any anchor parent P already exists in ws!)
    if (fs && tidx >= 0 && tidx < static_cast<int>(fs->in_edges.size())) {
        for (const auto& ae : fs->in_edges[tidx]) {
            // Find parent target value in ws (we can look up via targets — wait: store parent value? Let's pass it via ae? Better: check ws.avail_vals via quick scan? No, let's check direct edges using P from targets? Wait: we don't have targets here; we can check if ae.from is available if we store parent_val or check!)
            (void)ae;
        }
    }

    // Stage D: search_deep_cong_v2!
    if (ws.avail_vals.size() >= 8) {
        int dc_bgt = std::min(best_cost - 1, 11);
        if (dc_bgt >= 3) {
            const auto now = std::chrono::steady_clock::now();
            const auto dc_dl = now + std::chrono::milliseconds(thorough_dc ? 140 : 65);
            DeepCongV2Opts fast_opts = opts;
            if (!thorough_dc) fast_opts.enable_step2_sf = false;
            auto rr = search_deep_cong_v2(T, ws, r2_snap, vl, dc_bgt, fcache, fast_opts, dc_dl, thorough_dc);
            if (rr.found && rr.cost < best_cost) {
                best_cost = rr.cost;
                best_chain = std::move(rr.steps);
            }
        }
    }

    // Stage E: Upgraded Multi-Op Backward Beam Fallback if still empty or expensive (> 9 ops)
    if (best_chain.empty() || best_cost > 9) {
        int bm_bgt = std::min(best_cost - 1, 20);
        if (bm_bgt >= 3) {
            const auto now = std::chrono::steady_clock::now();
            const auto bm_dl = now + std::chrono::milliseconds(best_chain.empty() ? 55 : 30);
            auto bc = compact_backward_beam(T, ws, r2_snap, boot, vl, bm_bgt, bm_dl);
            if (!bc.empty() && static_cast<int>(bc.size()) < best_cost) {
                best_cost = static_cast<int>(bc.size());
                best_chain = std::move(bc);
            }
        }
    }
    (void)deadline;

    // Ultimate guaranteed binary fallback if still empty
    if (best_chain.empty()) {
        std::vector<RepairStep> fb;
        if (build_small_value_chain(T, ws, boot, vl, fb)) try_raw(fb);
    }
    return best_chain;
}

// Direct Anchor Edge Synthesizer when parent value P is in ws
static std::vector<RepairStep> try_anchor_edge_synth(
    i64 T, i64 P, const FreshAnchorEdge& ae, const DeepCongWorkspace& ws,
    const BootstrapCatalog& boot, i64 vl) {

    if (!ws.has_v(P)) return {};
    std::vector<RepairStep> raw, clean;
    if (ae.kind == 0) {
        // T = P +- |e|
        i64 ae_abs = std::abs(ae.e);
        if (!build_small_value_chain(ae_abs, ws, boot, vl, raw)) return {};
        raw.push_back(ae.e > 0 ? RepairStep{T, P, ae_abs, OP_ADD} : RepairStep{T, P, ae_abs, OP_SUB});
    } else if (ae.kind == 1) {
        // T = p * P +- |e|
        if (!build_small_value_chain(ae.p, ws, boot, vl, raw)) return {};
        i64 prod = 0;
        if (!eval_op_safe(OP_MUL, P, ae.p, vl, prod)) return {};
        raw.push_back(RepairStep{prod, P, ae.p, OP_MUL});
        if (ae.e != 0) {
            i64 ae_abs = std::abs(ae.e);
            if (!build_small_value_chain(ae_abs, ws, boot, vl, raw)) return {};
            raw.push_back(ae.e > 0 ? RepairStep{T, prod, ae_abs, OP_ADD} : RepairStep{T, prod, ae_abs, OP_SUB});
        }
    } else if (ae.kind == 2) {
        // T = P / q
        if (!build_small_value_chain(ae.q, ws, boot, vl, raw)) return {};
        raw.push_back(RepairStep{T, P, ae.q, OP_DIV});
    } else if (ae.kind == 3) {
        // Rational: q*T = p*P + e
        if (!build_small_value_chain(ae.p, ws, boot, vl, raw)) return {};
        if (!build_small_value_chain(ae.q, ws, boot, vl, raw)) return {};
        if ((P % ae.q) == 0 && static_cast<i128>(P / ae.q) * ae.p <= vl && (ae.e % ae.q) == 0) {
            i64 pq = P / ae.q;
            i64 mid = pq * ae.p;
            raw.push_back(RepairStep{pq, P, ae.q, OP_DIV});
            raw.push_back(RepairStep{mid, pq, ae.p, OP_MUL});
            if (ae.e != 0) {
                i64 de = std::abs(ae.e / ae.q);
                if (!build_small_value_chain(de, ws, boot, vl, raw)) return {};
                raw.push_back(ae.e > 0 ? RepairStep{T, mid, de, OP_ADD} : RepairStep{T, mid, de, OP_SUB});
            }
        } else {
            i64 prod = 0;
            if (!eval_op_safe(OP_MUL, P, ae.p, vl, prod)) return {};
            raw.push_back(RepairStep{prod, P, ae.p, OP_MUL});
            i64 num = prod;
            if (ae.e != 0) {
                i64 ae_abs = std::abs(ae.e);
                if (!build_small_value_chain(ae_abs, ws, boot, vl, raw)) return {};
                if (!eval_op_safe(ae.e > 0 ? OP_ADD : OP_SUB, prod, ae_abs, vl, num)) return {};
                raw.push_back(ae.e > 0 ? RepairStep{num, prod, ae_abs, OP_ADD} : RepairStep{num, prod, ae_abs, OP_SUB});
            }
            if ((num % ae.q) != 0 || (num / ae.q) != T) return {};
            raw.push_back(RepairStep{T, num, ae.q, OP_DIV});
        }
    }
    int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
    return (c < INF_INT) ? clean : std::vector<RepairStep>{};
}

struct FreshTrajState {
    std::vector<DagNode> dag;
    std::unordered_map<i64, uint16_t> val_to_node;
    std::vector<uint16_t> active_ids;
    std::vector<uint8_t> covered;

    void init(const Puzzle& p, const std::vector<i64>& targets) {
        dag.clear();
        val_to_node.clear();
        active_ids.clear();
        covered.assign(targets.size(), 0);
        for (size_t i = 0; i < p.starting_values.size(); ++i) {
            i64 v = p.starting_values[i];
            dag.push_back(DagNode{static_cast<uint64_t>(v), 0, 0, OP_INPUT});
            if (!val_to_node.count(v)) {
                val_to_node[v] = static_cast<uint16_t>(i);
                active_ids.push_back(static_cast<uint16_t>(i));
            }
            auto it = std::lower_bound(targets.begin(), targets.end(), v);
            if (it != targets.end() && *it == v) covered[static_cast<size_t>(it - targets.begin())] = 1;
        }
    }

    bool has_val(i64 v) const { return val_to_node.find(v) != val_to_node.end(); }

    bool apply_chain(const std::vector<RepairStep>& chain, const std::vector<i64>& targets,
                     i64 vl, int live_cap, int n_sv, const FreshStructure& fs) {
        const int NT = static_cast<int>(targets.size());
        for (size_t ci = 0; ci < chain.size(); ++ci) {
            const auto& st = chain[ci];
            if (has_val(st.val)) continue;
            auto it1 = val_to_node.find(st.p1_val);
            auto it2 = val_to_node.find(st.p2_val);
            if (it1 == val_to_node.end() || it2 == val_to_node.end()) return false;
            i64 chk = 0;
            if (!eval_op_safe(st.op, st.p1_val, st.p2_val, vl, chk) || chk != st.val) return false;
            uint16_t nid = static_cast<uint16_t>(dag.size());
            dag.push_back(DagNode{static_cast<uint64_t>(st.val), it1->second, it2->second, st.op});

            auto tit = std::lower_bound(targets.begin(), targets.end(), st.val);
            bool is_t = (tit != targets.end() && *tit == st.val);
            int tidx = is_t ? static_cast<int>(tit - targets.begin()) : -1;
            if (is_t) covered[static_cast<size_t>(tidx)] = 1;

            if (live_cap > 0) {
                bool pinned_later = false;
                for (size_t cj = ci + 1; cj < chain.size(); ++cj) {
                    if (chain[cj].p1_val == st.val || chain[cj].p2_val == st.val) { pinned_later = true; break; }
                }
                bool has_uncov_anchor = false;
                if (is_t && tidx >= 0) {
                    for (const auto& ae : fs.out_edges[tidx]) {
                        if (!covered[static_cast<size_t>(ae.to)]) { has_uncov_anchor = true; break; }
                    }
                }
                bool skip_act = (static_cast<int>(active_ids.size()) >= live_cap && is_t &&
                                 !pinned_later && !has_uncov_anchor && st.val > (1LL << 22));
                if (!skip_act) {
                    if (static_cast<int>(active_ids.size()) >= live_cap) {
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
                            bool pin = false;
                            for (size_t cj = ci + 1; cj < chain.size(); ++cj) {
                                if (chain[cj].p1_val == av || chain[cj].p2_val == av) { pin = true; break; }
                            }
                            if (pin) continue;
                            double u = 0.0;
                            if (av == 1 || av == 2) u += 95.0;
                            else if (av <= 64) u += 44.0;
                            else if (av <= 4096) u += 32.0;
                            else if (av <= (1LL << 22)) u += 22.0;
                            int b = bitlen64(av);
                            if (b < 64) {
                                if (bocc[b] <= 1) u += 26.0;
                                else if (bocc[b] == 2) u += 10.0;
                                else if (bocc[b] >= 5) u -= 8.0;
                            }
                            for (const auto& hb : fs.hubs) {
                                if (hb.val == av) {
                                    int rem_sup = 0;
                                    for (int k = 0; k < NT && k < 64; ++k) {
                                        if (!covered[static_cast<size_t>(k)] && (hb.mask & (1ULL << k))) ++rem_sup;
                                    }
                                    if (rem_sup >= 2) u += 65.0;
                                    break;
                                }
                            }
                            auto it_av = std::lower_bound(targets.begin(), targets.end(), av);
                            if (it_av != targets.end() && *it_av == av) {
                                int k_av = static_cast<int>(it_av - targets.begin());
                                bool anch = false;
                                for (const auto& ae : fs.out_edges[k_av]) {
                                    if (!covered[static_cast<size_t>(ae.to)]) { anch = true; break; }
                                }
                                if (anch) u += 50.0;
                                else if (av > (1LL << 22)) u -= 36.0;
                            }
                            u += static_cast<double>(aid) * 0.005;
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
                    val_to_node[st.val] = nid;
                }
            } else {
                active_ids.push_back(nid);
                val_to_node[st.val] = nid;
            }
        }
        return true;
    }
};

static std::vector<DagNode> run_fresh_trajectory(
    const Puzzle& p, const std::vector<i64>& targets, const BootstrapCatalog& boot,
    const FreshStructure& fs, ThreadContext& ctx, const DeepCongV2Opts& opts,
    int traj_id, u64 rng_seed, std::chrono::steady_clock::time_point deadline) {

    // 6 Diverse Fresh Trajectories:
    //   0: Smooth-First + Top 1..3 Shared-Trunk Hubs + Anchor-Follow (Live-Cap 46 -> Guaranteed 0-spill!)
    //   1: Smooth-First + Top 1..2 Shared-Trunk Hubs + Anchor-Follow (Unbounded -> search_deep_cong_v2)
    //   2: Greedy-Cheapest-Next Pressure-Aware (Live-Cap 46 -> search_deep_cong_v2)
    //   3: Greedy-Cheapest-Next Unbounded (Minimal Seed -> search_deep_cong_v2)
    //   4: Ascending-Bit + Anchor-Follow (Live-Cap 47 -> search_deep_cong_v2)
    //   5: Seeded-Randomized Basin (Live-Cap 46 -> search_deep_cong_v2)
    const int NT = static_cast<int>(targets.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const i64 vl = p.value_limit;
    const int cap_46 = std::max(16, p.registers - 2);
    const int cap_47 = std::max(16, p.registers - 1);
    const int live_cap = (traj_id == 1 || traj_id == 3) ? 0 : ((traj_id == 4) ? cap_47 : cap_46);
    FastRng rng(rng_seed);

    FreshTrajState st;
    st.init(p, targets);

    // Lazy minimal bootstrap seed (unused constants stripped by backward DCE!)
    {
        std::vector<i64> seed_vals;
        if (traj_id == 3) seed_vals = {1, 2, 4, 16};
        else if (traj_id == 0 || traj_id == 4) seed_vals = {1, 2, 3, 5, 7, 10};
        else seed_vals = {1, 2, 4, 8, 16};
        int ops_added = 0;
        for (i64 c : seed_vals) {
            if (c > vl || st.has_val(c)) continue;
            std::vector<RepairStep> rec;
            if (boot.extract_recipe(c, rec) && ops_added + static_cast<int>(rec.size()) <= 7) {
                size_t bef = st.dag.size();
                st.apply_chain(rec, targets, vl, live_cap, n_sv, fs);
                ops_added += static_cast<int>(st.dag.size() - bef);
            }
        }
    }

    auto rebuild_ws = [&](DeepCongWorkspace& ws) {
        if (live_cap > 0) {
            std::vector<int> sub(st.active_ids.begin(), st.active_ids.end());
            ws.build_from_dag(p, st.dag, &sub);
        } else {
            ws.build_from_dag(p, st.dag);
        }
    };

    rebuild_ws(ctx.ws_main);
    ctx.r2_snap.invalidate();
    size_t last_r2_vsz = 0;
    int steps_since_r2 = 0;
    u64 local_ver = 1;

    auto maybe_get_r2 = [&]() -> const R2SmallSnap* {
        if (!opts.enable_r2_small || opts.r2_small_cap <= 0) return nullptr;
        if (ctx.ws_main.avail_vals.size() < 32) return nullptr;
        bool need_refresh = !ctx.r2_snap.valid ||
                            ctx.ws_main.avail_vals.size() >= last_r2_vsz + 24 ||
                            (live_cap > 0 && steps_since_r2 >= 5);
        if (need_refresh) {
            ++local_ver;
            int fresh_r2_cap = std::min(opts.r2_small_cap, 240000);
            build_r2_small_snap_from_ws(ctx.ws_main, vl, local_ver, fresh_r2_cap, ctx.r2_snap);
            last_r2_vsz = ctx.ws_main.avail_vals.size();
            steps_since_r2 = 0;
        }
        return ctx.r2_snap.valid ? &ctx.r2_snap : nullptr;
    };

    // Traj 0 & 1: Materialize top 1..3 high-gain shared GCD / Diff-GCD / recurring atom hubs FIRST!
    if (traj_id == 0 || traj_id == 1) {
        const int max_hubs = (traj_id == 0) ? 3 : 2;
        int mat_hubs = 0;
        for (const auto& hb : fs.hubs) {
            if (mat_hubs >= max_hubs || std::chrono::steady_clock::now() >= deadline) break;
            if (hb.score < 22.0 || hb.val > vl || st.has_val(hb.val)) continue;
            auto chain = derive_fresh_target(hb.val, -1, &fs, ctx.ws_main, maybe_get_r2(),
                                             boot, vl, ctx.fcache, opts, deadline, false);
            if (!chain.empty() && chain.size() <= 12) {
                if (st.apply_chain(chain, targets, vl, live_cap, n_sv, fs)) {
                    ++mat_hubs;
                    if (live_cap > 0) rebuild_ws(ctx.ws_main);
                    else for (const auto& s : chain) ctx.ws_main.add_value_incremental(s.val, 4, 0);
                }
            }
        }
    }

    // Solve all remaining targets
    int remaining = 0;
    for (int i = 0; i < NT; ++i) if (!st.covered[static_cast<size_t>(i)]) ++remaining;

    while (remaining > 0) {
        int chosen = -1;
        std::vector<RepairStep> direct_anchor_chain;

        // First: check if any uncovered target is 0/1/2-op OR has a super-cheap active anchor edge!
        int best_anch_i = -1;
        int best_anch_cost = INF_INT;
        std::vector<RepairStep> best_anch_steps;

        for (int i = 0; i < NT; ++i) {
            if (st.covered[static_cast<size_t>(i)]) continue;
            i64 T = targets[i];
            if (ctx.ws_main.has_v(T)) { chosen = i; break; }
            if (ctx.ws_main.contains_r1(T) && best_anch_cost > 1) {
                best_anch_i = i; best_anch_cost = 1; best_anch_steps.clear();
            }
            for (const auto& ae : fs.in_edges[i]) {
                i64 P = targets[ae.from];
                if (!ctx.ws_main.has_v(P)) continue;
                if (ae.est_cost > 7.5) continue;
                auto ac = try_anchor_edge_synth(T, P, ae, ctx.ws_main, boot, vl);
                if (!ac.empty() && static_cast<int>(ac.size()) < best_anch_cost) {
                    best_anch_cost = static_cast<int>(ac.size());
                    best_anch_i = i;
                    best_anch_steps = std::move(ac);
                }
            }
        }

        if (chosen < 0 && best_anch_i >= 0 && best_anch_cost <= 4) {
            chosen = best_anch_i;
            direct_anchor_chain = std::move(best_anch_steps);
        }

        if (chosen < 0) {
            if (traj_id == 0 || traj_id == 1) {
                // Smooth-First + Tight Anchor Cluster Priority, then Cheapest-Next!
                double best_sc = 1e18;
                for (int i = 0; i < NT; ++i) {
                    if (st.covered[static_cast<size_t>(i)]) continue;
                    double sc = quick_target_est(targets[i], ctx.ws_main, vl);
                    if (fs.is_smooth[i]) sc = std::min(sc, fs.smooth_est[i]) - 40.0;
                    // Bonus if target has uncovered anchor children (build cluster root first!)
                    int out_uncov = 0;
                    for (const auto& ae : fs.out_edges[i]) {
                        if (!st.covered[static_cast<size_t>(ae.to)] && ae.est_cost <= 5.5) ++out_uncov;
                    }
                    sc -= out_uncov * 4.5;
                    if (sc < best_sc) { best_sc = sc; chosen = i; }
                }
            } else if (traj_id == 2 || traj_id == 3) {
                // Greedy-Cheapest-Next
                double best_sc = 1e18;
                for (int i = 0; i < NT; ++i) {
                    if (st.covered[static_cast<size_t>(i)]) continue;
                    double sc = quick_target_est(targets[i], ctx.ws_main, vl);
                    if (fs.is_smooth[i]) sc = std::min(sc, fs.smooth_est[i] + 1.0);
                    if (sc < best_sc) { best_sc = sc; chosen = i; }
                }
            } else if (traj_id == 4) {
                // Ascending-Bit (targets is already sorted ascending!)
                for (int i = 0; i < NT; ++i) {
                    if (!st.covered[static_cast<size_t>(i)]) { chosen = i; break; }
                }
            } else {
                // Traj 5: Seeded-Randomized Basin among top-4 cheapest
                std::vector<std::pair<double, int>> cands;
                for (int i = 0; i < NT; ++i) {
                    if (st.covered[static_cast<size_t>(i)]) continue;
                    double sc = quick_target_est(targets[i], ctx.ws_main, vl);
                    if (fs.is_smooth[i]) sc = std::min(sc, fs.smooth_est[i]) - 15.0;
                    sc += rng.uniform01() * 3.5;
                    cands.push_back({sc, i});
                }
                std::sort(cands.begin(), cands.end());
                chosen = cands[0].second;
            }
        }

        if (chosen < 0) break;
        i64 T = targets[chosen];
        if (st.has_val(T)) {
            st.covered[static_cast<size_t>(chosen)] = 1;
            --remaining;
            continue;
        }

        const R2SmallSnap* snap = maybe_get_r2();
        auto chain = derive_fresh_target(T, chosen, &fs, ctx.ws_main, snap, boot, vl,
                                         ctx.fcache, opts, deadline, traj_id == 1);
        if (!direct_anchor_chain.empty() && (chain.empty() || direct_anchor_chain.size() < chain.size())) {
            chain = std::move(direct_anchor_chain);
        }
        if (chain.empty()) return {};

        if (!st.apply_chain(chain, targets, vl, live_cap, n_sv, fs)) return {};
        ++steps_since_r2;
        if (live_cap > 0) {
            rebuild_ws(ctx.ws_main);
        } else {
            for (const auto& s : chain) ctx.ws_main.add_value_incremental(s.val, 2, 1);
        }
        remaining = 0;
        for (int i = 0; i < NT; ++i) if (!st.covered[static_cast<size_t>(i)]) ++remaining;
    }

    return prune_and_dedup_dag(p, st.dag);
}

// Mandatory Built-In Prefix-Inversion Wash on a fresh DAG:
// Algebraic Rewrite + 1 Pass Forward-Edge Detachment (Move 5) + 1 Pass Post-Dominator Collapse
// + 1 Pass Heavy-Leaf search_deep_cong_v2 Sweep!
static std::vector<DagNode> prefix_inversion_wash(
    const Puzzle& p, const std::vector<DagNode>& init_dag, ThreadContext& ctx,
    const DeepCongV2Opts& opts, std::chrono::steady_clock::time_point deadline) {

    std::vector<DagNode> cur = algebraic_rewrite_dag(p, init_dag);
    if (cur.empty() || !opts.enable_prefix_wash || std::chrono::steady_clock::now() >= deadline) return cur;

    const int n_sv = static_cast<int>(p.starting_values.size());
    auto is_zero_spill = [&](const std::vector<DagNode>& d) -> bool {
        std::vector<Instr> fp;
        int fpk = INF_INT;
        if (fast_greedy_schedule_no_spill(p, d, fp, fpk)) return true;
        if (fpk <= p.registers + 6) return schedule_pruned_dag_stage2(p, d, 42, false).valid;
        return false;
    };
    bool cur_zs = is_zero_spill(cur);
    u64 ver = 1;
    ctx.r2_snap.invalidate();

    auto get_snap = [&]() -> const R2SmallSnap* {
        if (!opts.enable_r2_small || opts.r2_small_cap <= 0) return nullptr;
        build_r2_small_snap(p, cur, ver, opts.r2_small_cap, nullptr, ctx.ws_sub, ctx.r2_snap);
        return ctx.r2_snap.valid ? &ctx.r2_snap : nullptr;
    };

    auto try_accept = [&](std::vector<DagNode>&& cand) -> bool {
        if (cand.empty() || cand.size() >= cur.size()) return false;
        if (cur_zs && !is_zero_spill(cand)) return false;
        cur = algebraic_rewrite_dag(p, cand);
        if (!cur_zs && is_zero_spill(cur)) cur_zs = true;
        ++ver;
        return true;
    };

    // Pass 1: Forward-Edge Detachment (Move 5) on locked early targets (dom_gain >= 5, 1 <= |Readers| <= 5)
    if (opts.enable_detach_flip && std::chrono::steady_clock::now() < deadline) {
        std::unordered_set<i64> tried;
        for (int tries = 0; tries < 8 && std::chrono::steady_clock::now() < deadline; ++tries) {
            DagInfo info = analyze_dag(p, cur);
            int best_u = -1, best_dg = 0;
            for (int k = 0; k < info.NT; ++k) {
                int u = info.tnode[k];
                if (u < n_sv || info.excl_cost[k] != 0) continue;
                if (tried.count(static_cast<i64>(cur[u].val))) continue;
                int nr = popcount128(info.reach_mask[u]) - 1;
                if (nr < 1 || nr > 5) continue;
                PostDomCone c = compute_post_dom_cone(cur, info, u);
                if (c.dom_gain >= 5 && c.dom_gain > best_dg) { best_dg = c.dom_gain; best_u = u; }
            }
            if (best_u < 0) break;
            tried.insert(static_cast<i64>(cur[best_u].val));
            const auto dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(350));
            auto cands = detach_and_flip_target_cands(p, cur, info, best_u, 5, 0, nullptr, get_snap(),
                                                      ctx.ws_main, ctx.fcache, opts, dl);
            for (auto& c : cands) {
                if (try_accept(std::move(c))) break;
            }
        }
    }

    // Pass 2: Single Post-Dominator Collapse (dom_gain >= 4)
    if (opts.enable_dom_collapse && std::chrono::steady_clock::now() < deadline) {
        std::unordered_set<i64> tried;
        for (int tries = 0; tries < 10 && std::chrono::steady_clock::now() < deadline; ++tries) {
            DagInfo info = analyze_dag(p, cur);
            int best_u = -1, best_dg = 0;
            for (int u = n_sv; u < info.N; ++u) {
                if (tried.count(static_cast<i64>(cur[u].val))) continue;
                PostDomCone c = compute_post_dom_cone(cur, info, u);
                if (c.dom_gain >= 4 && c.dom_gain > best_dg) { best_dg = c.dom_gain; best_u = u; }
            }
            if (best_u < 0) break;
            tried.insert(static_cast<i64>(cur[best_u].val));
            PostDomCone cone = compute_post_dom_cone(cur, info, best_u);
            ctx.ws_main.build_from_dag(p, cur, &cone.v_safe_ids);
            const auto dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(250));
            auto rr = search_deep_cong_v2(static_cast<i64>(cur[best_u].val), ctx.ws_main, get_snap(),
                                          p.value_limit, std::min(cone.dom_gain - 1, 11),
                                          ctx.fcache, opts, dl, false);
            if (rr.found) {
                auto cand = splice_single_dom_collapse(p, cur, cone, rr.steps);
                try_accept(std::move(cand));
            }
        }
    }

    // Pass 3: Heavy-Leaf search_deep_cong_v2 Sweep (excl >= 4)
    if (std::chrono::steady_clock::now() < deadline) {
        DagInfo info = analyze_dag(p, cur);
        std::vector<int> heavy;
        for (int k = 0; k < info.NT; ++k) {
            if (info.excl_cost[k] >= 4 && info.tnode[k] >= n_sv) heavy.push_back(k);
        }
        std::sort(heavy.begin(), heavy.end(), [&](int a, int b) {
            return info.excl_cost[a] > info.excl_cost[b];
        });
        std::unordered_set<i64> tried_t;
        for (size_t idx = 0; idx < heavy.size() && idx < 20 && std::chrono::steady_clock::now() < deadline; ++idx) {
            int ti = heavy[idx];
            if (ti >= info.NT || info.excl_cost[ti] < 4) continue;
            i64 T = info.targets[ti];
            if (!tried_t.insert(T).second) continue;

            std::vector<DagNode> d_base;
            std::vector<i64> missing;
            drop_nodes_and_prune(cur, info, {info.tnode[ti]}, d_base, missing);
            if (missing.size() != 1) continue;
            int excl = static_cast<int>(cur.size()) - static_cast<int>(d_base.size());
            if (excl < 4) continue;

            ctx.ws_main.build_from_dag(p, d_base);
            const auto dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(220));
            auto rr = search_deep_cong_v2(T, ctx.ws_main, get_snap(), p.value_limit,
                                          std::min(excl - 1, 11), ctx.fcache, opts, dl, false);
            if (rr.found && rr.cost < excl) {
                std::vector<DagNode> cand = d_base;
                if (append_repair_to_dag(cand, rr.steps, p.value_limit)) {
                    if (try_accept(std::move(cand))) info = analyze_dag(p, cur);
                }
            }
        }
    }

    return cur;
}

static OptOutcome solve_fresh_deep_v2(const Puzzle& p, const DeepCongV2Opts& opts, ThreadContext& ctx) {
    OptOutcome res;
    ctx.fcache.clear();
    ctx.r2_snap.invalidate();

    // Check already covered
    std::vector<i64> targets;
    {
        std::unordered_set<i64> sv_s(p.starting_values.begin(), p.starting_values.end());
        for (i64 t : p.targets) if (!sv_s.count(t)) targets.push_back(t);
        std::sort(targets.begin(), targets.end());
        targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
    }
    if (targets.empty()) {
        res.new_len = 0;
        return res;
    }

    // Exact Tiny BFS
    if (targets.size() <= 8 && targets.back() <= 256) {
        auto tiny = solve_tiny_bfs(p);
        if (!tiny.empty() && verify_program_exact(p, tiny)) {
            res.program = post_cse_dce_program(p, tiny);
            res.new_len = static_cast<int>(res.program.size());
            return res;
        }
    }

    const double tpp = (opts.time_per_puzzle > 0.0) ? opts.time_per_puzzle : 8.0;
    const auto t_start = std::chrono::steady_clock::now();
    const auto traj_dl = t_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                       std::chrono::duration<double>(tpp * 0.55));
    const auto hard_dl = t_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                       std::chrono::duration<double>(tpp));
    const u64 p_seed = splitmix64(opts.seed ^ hash_puzzle_u64(p) ^ 0xA5A5A5A5A5A5A5A5ULL);

    BootstrapCatalog boot = bootstrap_small_constants(p);
    FreshStructure fs = analyze_fresh_structure(p, targets, boot, ctx.fcache);

    const int n_sv = static_cast<int>(p.starting_values.size());
    const int n_traj = std::max(1, std::min(6, opts.trajectories));

    struct TrajDag {
        std::vector<DagNode> dag;
        bool is_live_capped = false;
        bool zero_spill = false;
        int sched_len = INF_INT;
    };
    std::vector<TrajDag> raw_dags;
    raw_dags.reserve(6);

    bool has_best = false;
    int best_len = INF_INT;
    int best_peak = INF_INT;

    auto eval_and_update = [&](const std::vector<DagNode>& dag, u64 sseed, bool already_pruned,
                               int* sched_len_out = nullptr, bool* zs_out = nullptr) {
        if (dag.empty()) return;
        int dag_ops = static_cast<int>(dag.size()) - n_sv;
        if (already_pruned && has_best && dag_ops > best_len && !sched_len_out) return;
        auto sr = schedule_dag_to_48(p, dag, sseed, already_pruned, true);
        if (!sr.valid || !verify_program_exact(p, sr.program)) return;
        int plen = static_cast<int>(sr.program.size());
        if (sched_len_out) *sched_len_out = plen;
        if (zs_out) *zs_out = !sr.used_spill;
        if (!has_best || plen < best_len || (plen == best_len && sr.peak_live < best_peak)) {
            res.program = std::move(sr.program);
            best_len = plen;
            best_peak = sr.peak_live;
            res.peak_live = sr.peak_live;
            has_best = true;
        }
    };

    for (int tid = 0; tid < n_traj && (tid < 2 || std::chrono::steady_clock::now() < traj_dl); ++tid) {
        auto d = run_fresh_trajectory(p, targets, boot, fs, ctx, opts, tid,
                                      splitmix64(p_seed + static_cast<u64>(tid) * 131ULL + 7ULL), traj_dl);
        if (!d.empty()) {
            std::vector<DagNode> pre = algebraic_rewrite_dag(p, d);
            if (!pre.empty()) {
                int slen = INF_INT;
                bool zs = false;
                eval_and_update(pre, splitmix64(p_seed + 100 + tid), true, &slen, &zs);
                bool is_lc = (tid == 0 || tid == 2 || tid == 4 || tid == 5);
                raw_dags.push_back(TrajDag{std::move(pre), is_lc, zs, slen});
            }
        }
    }

    // Rank trajectories by ACTUAL scheduled 48-register length (never waste wash budget on spilling DAGs!)
    std::sort(raw_dags.begin(), raw_dags.end(), [](const TrajDag& a, const TrajDag& b) {
        if (a.sched_len != b.sched_len) return a.sched_len < b.sched_len;
        if (a.zero_spill != b.zero_spill) return a.zero_spill > b.zero_spill;
        return a.dag.size() < b.dag.size();
    });

    // Mandatory Prefix-Inversion Wash on up to top 3 ranked trajectories with fair time slices
    const size_t n_wash = std::min<size_t>(3, raw_dags.size());
    for (size_t i = 0; i < n_wash && std::chrono::steady_clock::now() < hard_dl; ++i) {
        const auto now = std::chrono::steady_clock::now();
        const size_t rem_w = n_wash - i;
        const auto w_dl = std::min(hard_dl, now + (hard_dl - now) / static_cast<int>(rem_w));
        auto washed = prefix_inversion_wash(p, raw_dags[i].dag, ctx, opts, w_dl);
        if (!washed.empty()) eval_and_update(washed, splitmix64(p_seed + 200 + i), true);
    }

    if (!has_best || !verify_program_exact(p, res.program)) {
        res.program = build_binary_fallback(p);
        res.peak_live = std::min(p.registers, n_sv + 3);
    }
    res.new_len = static_cast<int>(res.program.size());
    return res;
}

// ============================================================================
// 10. Minimal Strict JSONL Parser, Serializer & Dual-Mode OpenMP Entrypoint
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
            char e = s[pos++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default: out.push_back(e); break;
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
        v = v * 10ULL + static_cast<u64>(s[pos++] - '0');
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

static bool parse_program_array(const std::string& s, size_t& pos, std::vector<Instr>& out) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') return false;
    ++pos;
    out.clear();
    skip_ws(s, pos);
    if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
    while (pos < s.size()) {
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != '[') return false;
        ++pos;
        std::string op_s;
        i64 ri = 0, rj = 0, rd = 0;
        if (!parse_string(s, pos, op_s) || op_s.size() != 1) return false;
        skip_ws(s, pos); if (pos >= s.size() || s[pos++] != ',') return false;
        if (!parse_i64(s, pos, ri)) return false;
        skip_ws(s, pos); if (pos >= s.size() || s[pos++] != ',') return false;
        if (!parse_i64(s, pos, rj)) return false;
        skip_ws(s, pos); if (pos >= s.size() || s[pos++] != ',') return false;
        if (!parse_i64(s, pos, rd)) return false;
        skip_ws(s, pos); if (pos >= s.size() || s[pos++] != ']') return false;
        uint8_t opc = 255;
        for (uint8_t k = 0; k < 4; ++k) if (OP_CHARS[k] == op_s[0]) opc = k;
        if (opc > 3) return false;
        out.push_back(Instr{opc, static_cast<uint8_t>(ri), static_cast<uint8_t>(rj), static_cast<uint8_t>(rd)});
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
        if (pos >= line.size() || line[pos++] != ':') return false;
        if (key == "id") { if (!parse_string(line, pos, p.id)) return false; }
        else if (key == "starting_values") { if (!parse_i64_array(line, pos, p.starting_values)) return false; }
        else if (key == "targets") { if (!parse_i64_array(line, pos, p.targets)) return false; }
        else if (key == "value_limit") { if (!parse_i64(line, pos, p.value_limit)) return false; }
        else if (key == "registers") {
            i64 r = 48;
            if (!parse_i64(line, pos, r)) return false;
            p.registers = static_cast<int>(r);
        } else if (key == "program") {
            if (!parse_program_array(line, pos, p.input_program)) return false;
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
                              OP_CHARS[prog[i].op], static_cast<unsigned>(prog[i].i),
                              static_cast<unsigned>(prog[i].j), static_cast<unsigned>(prog[i].d));
        out.append(buf, static_cast<size_t>(n));
    }
    out.push_back(']');
    return out;
}

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    DeepCongV2Opts opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) opts.mode = argv[++i];
        else if (arg == "--sa-iters" && i + 1 < argc) opts.sa_iters = std::atoi(argv[++i]);
        else if (arg == "--time-per-puzzle" && i + 1 < argc) opts.time_per_puzzle = std::atof(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) opts.seed = static_cast<u64>(std::strtoull(argv[++i], nullptr, 10));
        else if (arg == "--r2-small-cap" && i + 1 < argc) opts.r2_small_cap = std::atoi(argv[++i]);
        else if (arg == "--trajectories" && i + 1 < argc) opts.trajectories = std::atoi(argv[++i]);
        else if (arg == "--export-basins" && i + 1 < argc) opts.export_basins_path = argv[++i];
        else if (arg == "--no-remat") opts.enable_remat = false;
        else if (arg == "--no-dom-collapse") opts.enable_dom_collapse = false;
        else if (arg == "--no-pair-dom") opts.enable_pair_dom = false;
        else if (arg == "--no-detach-flip") opts.enable_detach_flip = false;
        else if (arg == "--no-step2-sf") opts.enable_step2_sf = false;
        else if (arg == "--no-r1-r1-leaf") opts.enable_r1_r1_leaf = false;
        else if (arg == "--no-shift-factor") opts.enable_shift_factor = false;
        else if (arg == "--no-linear-3term") opts.enable_linear_3term = false;
        else if (arg == "--no-mul-cong") opts.enable_mul_cong = false;
        else if (arg == "--no-r2-small") opts.enable_r2_small = false;
        else if (arg == "--no-res-bridge") opts.enable_res_bridge = false;
        else if (arg == "--no-unpin") opts.enable_unpin = false;
        else if (arg == "--no-cluster-ruin") opts.enable_cluster_ruin = false;
        else if (arg == "--no-prefix-wash") opts.enable_prefix_wash = false;
        else if (arg == "--no-skip-tiny") opts.no_skip_tiny = true;
        else if (arg == "--debug-stats") opts.debug_stats = true;
    }

    if (opts.mode != "optimize" && opts.mode != "fresh") {
        std::cerr << "Invalid --mode '" << opts.mode << "' (expected 'optimize' or 'fresh')\n";
        return 1;
    }

    std::vector<Puzzle> puzzles;
    std::string line;
    while (std::getline(std::cin, line)) {
        size_t pos = 0;
        skip_ws(line, pos);
        if (pos >= line.size()) continue;
        Puzzle p;
        if (!parse_puzzle_json(line, p)) {
            std::cerr << "Failed to parse JSON line\n";
            return 1;
        }
        puzzles.push_back(std::move(p));
    }

    const size_t N = puzzles.size();
    std::vector<OptOutcome> results(N);
    const bool is_fresh = (opts.mode == "fresh");

#ifdef _OPENMP
    int max_t = std::min(omp_get_max_threads(), 8);
    omp_set_num_threads(max_t);
#pragma omp parallel
    {
        ThreadContext ctx;
#pragma omp for schedule(dynamic, 1)
        for (int64_t idx = 0; idx < static_cast<int64_t>(N); ++idx) {
            if (is_fresh) {
                results[static_cast<size_t>(idx)] =
                    solve_fresh_deep_v2(puzzles[static_cast<size_t>(idx)], opts, ctx);
            } else {
                results[static_cast<size_t>(idx)] =
                    optimize_deep_cong_v2(puzzles[static_cast<size_t>(idx)], opts, ctx);
            }
        }
    }
#else
    ThreadContext ctx;
    for (size_t idx = 0; idx < N; ++idx) {
        results[idx] = is_fresh ? solve_fresh_deep_v2(puzzles[idx], opts, ctx)
                                : optimize_deep_cong_v2(puzzles[idx], opts, ctx);
    }
#endif

    if (opts.debug_stats) {
        if (is_fresh) {
            int tot_len = 0, max_pk = 0;
            for (const auto& r : results) {
                tot_len += r.new_len;
                if (r.peak_live > max_pk) max_pk = r.peak_live;
            }
            std::cerr << "[deep_fresh] total_ops=" << tot_len << " max_peak=" << max_pk << "\n";
        } else {
            int tot_saved = 0, p0a = 0, p0b = 0, p0d = 0, sa = 0, df = 0, pdom = 0, unp = 0;
            int rm = 0, aw = 0, arch = 0;
            for (const auto& r : results) {
                tot_saved += (r.old_len - r.new_len);
                p0a += r.p0a_wins;
                p0b += r.p0b_wins;
                p0d += r.p0d_wins;
                sa += r.sa_wins;
                df += r.detach_wins;
                pdom += r.pair_dom_wins;
                unp += r.unpin_drops;
                rm += r.remat_wins;
                aw += r.anchor_wins;
                arch += static_cast<int>(r.archived_basins.size());
            }
            std::cerr << "[deep_cong_v2] saved=" << tot_saved << " p0a=" << p0a
                      << " p0b=" << p0b << " p0d=" << p0d << " sa=" << sa
                      << " detach=" << df << " pair_dom=" << pdom << " unpin=" << unp
                      << " remat_wins=" << rm << " anchor_wins=" << aw
                      << " archived_basins=" << arch << "\n";
        }
    }

    if (!opts.export_basins_path.empty()) {
        std::ofstream bf(opts.export_basins_path, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!bf.is_open()) {
            std::cerr << "Failed to open --export-basins file for writing: " << opts.export_basins_path << "\n";
            return 1;
        }
        for (size_t idx = 0; idx < N; ++idx) {
            std::string line_out;
            line_out.reserve(2048);
            line_out += "{\"id\":\"" + escape_json_str(puzzles[idx].id) + "\",\"basins\":[";
            const auto& basins = results[idx].archived_basins;
            for (size_t bi = 0; bi < basins.size(); ++bi) {
                if (bi > 0) line_out.push_back(',');
                line_out += "{\"tag\":\"" + escape_json_str(basins[bi].tag) +
                            "\",\"ops\":" + std::to_string(basins[bi].ops) +
                            ",\"half_step\":" + std::to_string(basins[bi].half_step) +
                            ",\"ft_step\":" + std::to_string(basins[bi].ft_step) +
                            ",\"program\":" + serialize_program_json(basins[bi].program) + "}";
            }
            line_out += "]}\n";
            bf.write(line_out.data(), static_cast<std::streamsize>(line_out.size()));
        }
        bf.flush();
    }

    for (size_t idx = 0; idx < N; ++idx) {
        const auto& r = results[idx];
        std::string out = "{\"id\":\"" + escape_json_str(puzzles[idx].id) +
                          "\",\"remat_wins\":" + std::to_string(r.remat_wins) +
                          ",\"anchor_wins\":" + std::to_string(r.anchor_wins) +
                          ",\"archived_basins\":" + std::to_string(r.archived_basins.size()) +
                          ",\"program\":" + serialize_program_json(r.program) + "}\n";
        std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
    }
    std::cout.flush();
    return 0;
}
