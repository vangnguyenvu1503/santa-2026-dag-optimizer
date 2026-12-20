// Amortized Bilinear Quotient-Probe MITM (T = A * B +- C) &
// Hidden GCD-of-GCDs Trunk Decoder Post-Optimizer (cpp_bilin_mitm)
// Santa 2026 - The Elf Calculator
//
// Compiled with:
//   g++ -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra src/cpp/bilin_mitm_opt.cpp -o bin/bilin_mitm_opt.exe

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

struct BilinOpts {
    int sa_iters = 160;
    double time_per_puzzle = 16.0;
    u64 seed = 42ULL;
    size_t mid_cap = 2600000;
    size_t small_cap = 2600000;
    bool enable_bilin = true;
    bool enable_pre_div = true;
    bool enable_dom_collapse = true;
    bool enable_pair_dom = true;
    bool enable_detach_flip = true;
    bool enable_gcd_trunks = true;
    bool enable_fresh_reset = true;
    bool enable_unpin = true;
    bool enable_cluster_ruin = true;
    bool enable_cong_fallback = true;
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

static inline int bitlen_u64(u64 x) {
    if (x == 0) return 0;
    return 64 - __builtin_clzll(x);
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

    const Entry& factor_entry(u64 n, int rho_steps = 1000, bool trial_2000 = true) {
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
        u64 td_bound = trial_2000 ? 2001ULL : 200ULL;
        if (trial_2000) {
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
        if (cache.size() > 16384) cache.clear();
        auto& slot = cache[n];
        slot = std::move(ent);
        return slot;
    }

    const std::vector<u64>& factor(u64 n, int rho_steps = 1000, bool trial_2000 = true) {
        return factor_entry(n, rho_steps, trial_2000).factors;
    }
};

// ============================================================================
// 3. Post-Schedule SSA CSE + DCE, Binary Fallback, DAG Operations,
//    48-Reg Scheduler (with Stage 2.5 Bottleneck Squeezing), Pressure & Cones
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
    std::vector<Instr> cand_prog;

    auto try_order = [&](const std::vector<int>& ord) -> bool {
        if (static_cast<int>(ord.size()) != N - n_sv) return false;
        int pk = simulate_order_no_spill(ord, cand_prog);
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
    out.peak_live = best_peak;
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

static ScheduleResult schedule_dag_to_48(const Puzzle& p, const std::vector<DagNode>& raw_dag,
                                         u64 rng_seed = 42, bool already_pruned = false,
                                         bool run_post_opt = true) {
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

struct DagPressureProfile {
    bool valid = false;
    int peak_live = 0;
    int t_peak_lo = 0;
    int t_peak_hi = -1;
    int exact_peak_lo = 0;
    int exact_peak_hi = -1;
    std::vector<int> pos_of;
    std::vector<int> last_use;
    std::vector<int> live_at;
    std::vector<uint8_t> bp_node;
    std::unordered_map<i64, uint8_t> val_bp;
    std::unordered_map<i64, std::pair<int, int>> val_span;  // val -> (def_t, end_t)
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
    int ex_lo = -1, ex_hi = -1;
    if (pk >= thresh) {
        for (int t = 0; t < M; ++t) {
            if (prof.live_at[t] >= thresh) {
                if (w_lo < 0) w_lo = t;
                w_hi = t;
            }
            if (prof.live_at[t] >= p.registers) {
                if (ex_lo < 0) ex_lo = t;
                ex_hi = t;
            }
        }
    }
    prof.t_peak_lo = (w_lo >= 0) ? w_lo : 0;
    prof.t_peak_hi = w_hi;
    prof.exact_peak_lo = (ex_lo >= 0) ? ex_lo : prof.t_peak_lo;
    prof.exact_peak_hi = (ex_hi >= 0) ? ex_hi : prof.t_peak_hi;
    prof.val_span.reserve(static_cast<size_t>(N) * 2 + 16);

    for (int u = 0; u < N; ++u) {
        const int def_t = prof.pos_of[u];
        const int lu = prof.last_use[u];
        const int end_t = (lu >= 0) ? lu : def_t;
        prof.val_span[static_cast<i64>(dag[u].val)] = {def_t, end_t};
    }

    if (w_lo >= 0 && w_hi >= w_lo) {
        for (int u = 0; u < N; ++u) {
            uint8_t bp = 1;
            const int def_t = prof.pos_of[u];
            const int lu = prof.last_use[u];
            const int end_t = (lu >= 0) ? lu : def_t;
            if (u < n_sv || (def_t <= w_lo && lu >= w_hi) || def_t > prof.exact_peak_hi) {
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

// Insert repair steps RIGHT AFTER the latest referenced parent in d_base so chrono_ord
// evaluates the repaired leaf target IMMEDIATELY without stretching early parents across peak!
static std::vector<DagNode> insert_repair_eager_in_dag(const std::vector<DagNode>& d_base,
                                                       const std::vector<RepairStep>& steps,
                                                       i64 vl, int n_sv) {
    if (steps.empty()) return d_base;
    std::unordered_map<uint64_t, uint16_t> base_id;
    base_id.reserve(d_base.size() * 2 + 16);
    for (size_t i = 0; i < d_base.size(); ++i) base_id[d_base[i].val] = static_cast<uint16_t>(i);

    size_t ins_pos = static_cast<size_t>(n_sv);
    for (const auto& st : steps) {
        auto it1 = base_id.find(static_cast<uint64_t>(st.p1_val));
        if (it1 != base_id.end()) ins_pos = std::max(ins_pos, static_cast<size_t>(it1->second) + 1);
        auto it2 = base_id.find(static_cast<uint64_t>(st.p2_val));
        if (it2 != base_id.end()) ins_pos = std::max(ins_pos, static_cast<size_t>(it2->second) + 1);
    }
    if (ins_pos >= d_base.size()) {
        std::vector<DagNode> out = d_base;
        if (!append_repair_to_dag(out, steps, vl)) return {};
        return out;
    }

    std::vector<DagNode> out;
    out.reserve(d_base.size() + steps.size());
    std::unordered_map<uint64_t, uint16_t> val_id;
    val_id.reserve((d_base.size() + steps.size()) * 2 + 16);
    for (size_t i = 0; i < ins_pos; ++i) {
        out.push_back(d_base[i]);
        if (!val_id.count(d_base[i].val)) val_id[d_base[i].val] = static_cast<uint16_t>(i);
    }
    size_t added = 0;
    for (const auto& st : steps) {
        if (val_id.count(static_cast<uint64_t>(st.val))) continue;
        auto it1 = val_id.find(static_cast<uint64_t>(st.p1_val));
        auto it2 = val_id.find(static_cast<uint64_t>(st.p2_val));
        if (it1 == val_id.end() || it2 == val_id.end()) return {};
        i64 chk = 0;
        if (!eval_op_safe(st.op, st.p1_val, st.p2_val, vl, chk) || chk != st.val) return {};
        uint16_t nid = static_cast<uint16_t>(out.size());
        out.push_back(DagNode{static_cast<uint64_t>(st.val), it1->second, it2->second, st.op});
        val_id[static_cast<uint64_t>(st.val)] = nid;
        ++added;
    }
    for (size_t i = ins_pos; i < d_base.size(); ++i) {
        DagNode dn = d_base[i];
        if (dn.p1 >= ins_pos) dn.p1 = static_cast<uint16_t>(dn.p1 + added);
        if (dn.p2 >= ins_pos) dn.p2 = static_cast<uint16_t>(dn.p2 + added);
        out.push_back(dn);
    }
    return out;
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

// ============================================================================
// 4. Compact 16-Byte BilinSlot, Amortized BilinSnap & search_bilin_mitm
// ============================================================================

struct BilinSlot {
    uint64_t val;      // 8B
    uint32_t recipe;   // 4B packed: bits[0..1]=cost(0/1/2), bits[2..4]=op_dir(0..5),
                       //            bits[5..13]=v_idx(0..511), bits[14..31]=r1_idx(0..262143)
    uint16_t gen;      // 2B generation stamp (zero memset on reset; clear only on 65535 wrap)
    uint16_t bp_score; // 2B register-pressure tie-break score
};
static_assert(sizeof(BilinSlot) == 16, "BilinSlot must be 16 bytes");

static constexpr uint8_t BDIR_R1_ADD_V = 0;
static constexpr uint8_t BDIR_R1_SUB_V = 1;
static constexpr uint8_t BDIR_V_SUB_R1 = 2;
static constexpr uint8_t BDIR_R1_MUL_V = 3;
static constexpr uint8_t BDIR_R1_DIV_V = 4;
static constexpr uint8_t BDIR_V_DIV_R1 = 5;

static inline uint32_t pack_bilin_recipe(uint32_t cost, uint32_t op_dir,
                                         uint32_t v_idx, uint32_t r1_idx) {
    return (cost & 3U) |
           ((op_dir & 7U) << 2) |
           ((v_idx & 511U) << 5) |
           ((r1_idx & 262143U) << 14);
}

struct R1Entry {
    uint64_t val = 0;
    uint16_t p1 = 0;
    uint16_t p2 = 0;
    uint8_t op = 0;
    uint8_t bp = 0;
    uint16_t qual = 0;  // excl_count * 16 + bp (lower is better!)
};
static_assert(sizeof(R1Entry) == 16, "R1Entry must be 16 bytes");

struct BilinHashTable {
    static constexpr size_t SZ = 1ULL << 22;          // 4,194,304 slots * 16B = 64 MB
    static constexpr size_t MASK = SZ - 1;
    static constexpr size_t MAX_CAP = 2600000;        // 62% LF
    static constexpr size_t BLOOM_WORDS = 1ULL << 18; // 262,144 * 8B = 2 MB (optional)
    static constexpr size_t BLOOM_MASK = BLOOM_WORDS - 1;

    std::vector<BilinSlot> slots;
    std::vector<uint32_t> slot_indices;  // Only populated for H_mid (<= 2.6M * 4B = 10.4 MB)
    std::vector<u64> bloom;              // Only allocated for H_mid (2 MB)
    bool use_indices = false;
    bool use_bloom = false;
    uint16_t cur_gen = 0;
    size_t count = 0;
    size_t c0_end = 0;
    size_t c1_end = 0;
    size_t c2_end = 0;

    BilinHashTable(bool with_indices, bool with_bloom)
        : slots(SZ, BilinSlot{0ULL, 0U, 0U, 0U}),
          use_indices(with_indices),
          use_bloom(with_bloom) {
        if (use_indices) slot_indices.reserve(MAX_CAP);
        if (use_bloom) bloom.assign(BLOOM_WORDS, 0ULL);
    }

    inline void reset() {
        if (cur_gen >= 65534U) {
            std::memset(slots.data(), 0, slots.size() * sizeof(BilinSlot));
            cur_gen = 1U;
        } else {
            ++cur_gen;
        }
        if (use_indices) slot_indices.clear();
        if (use_bloom) std::memset(bloom.data(), 0, bloom.size() * sizeof(u64));
        count = 0;
        c0_end = 0;
        c1_end = 0;
        c2_end = 0;
    }

    inline void bloom_add(u64 x) {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 18) & BLOOM_MASK);
        bloom[w] |= (1ULL << (h & 63ULL)) |
                    (1ULL << ((h >> 6) & 63ULL)) |
                    (1ULL << ((h >> 12) & 63ULL));
    }

    inline bool bloom_may_have(u64 x) const {
        u64 h = splitmix64(x);
        size_t w = static_cast<size_t>((h >> 18) & BLOOM_MASK);
        u64 m = (1ULL << (h & 63ULL)) |
                (1ULL << ((h >> 6) & 63ULL)) |
                (1ULL << ((h >> 12) & 63ULL));
        return (bloom[w] & m) == m;
    }

    inline void finalize_cost_slices() {
        if (!use_indices) return;
        slot_indices.clear();
        std::vector<uint32_t> c1_tmp, c2_tmp;
        c1_tmp.reserve(32768);
        c2_tmp.reserve(count);
        for (size_t pos = 0; pos < SZ; ++pos) {
            const BilinSlot& s = slots[pos];
            if (s.gen != cur_gen) continue;
            uint32_t c = s.recipe & 3U;
            if (c == 0U) slot_indices.push_back(static_cast<uint32_t>(pos));
            else if (c == 1U) c1_tmp.push_back(static_cast<uint32_t>(pos));
            else c2_tmp.push_back(static_cast<uint32_t>(pos));
        }
        c0_end = slot_indices.size();
        slot_indices.insert(slot_indices.end(), c1_tmp.begin(), c1_tmp.end());
        c1_end = slot_indices.size();
        slot_indices.insert(slot_indices.end(), c2_tmp.begin(), c2_tmp.end());
        c2_end = slot_indices.size();
    }

    // Strict cost-ascending insertion: replaces existing slot ONLY when
    // (new_cost < old_cost) || (new_cost == old_cost && new_bp < old_bp).
    inline bool insert(u64 val, uint32_t recipe, uint16_t bp_score, size_t cap) {
        size_t idx = static_cast<size_t>(splitmix64(val)) & MASK;
        const uint32_t new_cost = recipe & 3U;
        for (size_t p = 0; p < 12; ++p) {
            size_t pos = (idx + p) & MASK;
            BilinSlot& s = slots[pos];
            if (s.gen != cur_gen) {
                if (count >= cap) return false;
                s.val = val;
                s.recipe = recipe;
                s.gen = cur_gen;
                s.bp_score = bp_score;
                ++count;
                if (use_bloom) bloom_add(val);
                return true;
            }
            if (s.val == val) {
                uint32_t old_cost = s.recipe & 3U;
                if (new_cost < old_cost || (new_cost == old_cost && bp_score < s.bp_score)) {
                    s.recipe = recipe;
                    s.bp_score = bp_score;
                }
                return false;
            }
        }
        return false;
    }

    inline const BilinSlot* find(u64 val) const {
        if (count == 0) return nullptr;
        if (use_bloom && !bloom_may_have(val)) return nullptr;
        size_t idx = static_cast<size_t>(splitmix64(val)) & MASK;
        for (size_t p = 0; p < 12; ++p) {
            const BilinSlot& s = slots[(idx + p) & MASK];
            if (s.gen != cur_gen) return nullptr;
            if (s.val == val) return &s;
        }
        return nullptr;
    }
};

struct BilinSnap {
    static constexpr size_t MAX_V = 384;       // < 512 (9-bit v_idx)
    static constexpr size_t MAX_R1 = 200000;   // < 262,144 (18-bit r1_idx)

    bool valid = false;
    u64 built_ver = 0;
    i64 vl = 0;
    u64 mid_lo = 2;
    u64 mid_hi = 2;
    u64 small_hi = 2;

    std::vector<u64> v_vals;
    std::vector<uint8_t> v_bp;
    std::vector<uint8_t> v_is_excl;
    std::vector<int> v_dag_id;
    std::vector<std::pair<u64, uint16_t>> v_sorted;
    std::unordered_map<u64, uint16_t> val_to_vidx;

    std::vector<R1Entry> r1_list;  // Sorted ascending by val, deduplicated, size <= MAX_R1
    BilinHashTable h_mid;
    BilinHashTable h_small;

    BilinSnap() : h_mid(true, true), h_small(false, false) {
        v_vals.reserve(MAX_V);
        v_bp.reserve(MAX_V);
        v_is_excl.reserve(MAX_V);
        v_dag_id.reserve(MAX_V);
        v_sorted.reserve(MAX_V);
        val_to_vidx.reserve(1024);
        r1_list.reserve(MAX_R1);
    }

    inline void invalidate() {
        valid = false;
        built_ver = 0;
    }

    // O(1) 3-Leaf Acyclicity Guard:
    // Checks ALL leaves of a slot (cost 0: 1 leaf; cost 1: 2 leaves; cost 2: 3 leaves)
    // against allowed_v[] before accepting ANY hit!
    inline bool is_slot_allowed(const BilinSlot& s, const uint8_t* allowed_v) const {
        const uint32_t rec = s.recipe;
        const uint32_t cost = rec & 3U;
        if (cost == 0U) {
            return allowed_v[(rec >> 5) & 511U] != 0;
        }
        const uint32_t r1i = rec >> 14;
        const R1Entry& e = r1_list[r1i];
        if (!allowed_v[e.p1] || !allowed_v[e.p2]) return false;
        if (cost == 2U) {
            if (!allowed_v[(rec >> 5) & 511U]) return false;
        }
        return true;
    }

    inline int find_v_idx(u64 val) const {
        auto it = val_to_vidx.find(val);
        return (it != val_to_vidx.end()) ? static_cast<int>(it->second) : -1;
    }

    inline int find_r1_idx(u64 val) const {
        size_t lo = 0, hi = r1_list.size();
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (r1_list[mid].val < val) lo = mid + 1;
            else hi = mid;
        }
        if (lo < r1_list.size() && r1_list[lo].val == val) return static_cast<int>(lo);
        return -1;
    }

    inline void make_allowed_from_dag_vals(const std::vector<DagNode>& sub_dag,
                                           std::array<uint8_t, MAX_V>& allowed) const {
        allowed.fill(0);
        for (const auto& dn : sub_dag) {
            auto it = val_to_vidx.find(dn.val);
            if (it != val_to_vidx.end()) allowed[it->second] = 1;
        }
    }

    inline void make_allowed_from_val_set(const std::unordered_set<u64>& vset,
                                          std::array<uint8_t, MAX_V>& allowed) const {
        allowed.fill(0);
        for (size_t i = 0; i < v_vals.size(); ++i) {
            if (vset.count(v_vals[i])) allowed[i] = 1;
        }
    }

    inline void make_allowed_from_node_ids(const std::vector<DagNode>& full_dag,
                                           const std::vector<int>& safe_ids,
                                           std::array<uint8_t, MAX_V>& allowed) const {
        allowed.fill(0);
        for (int nid : safe_ids) {
            if (nid >= 0 && nid < static_cast<int>(full_dag.size())) {
                auto it = val_to_vidx.find(full_dag[static_cast<size_t>(nid)].val);
                if (it != val_to_vidx.end()) allowed[it->second] = 1;
            }
        }
    }
};

static int compute_heavy_target_bitlen(const Puzzle& p, const DagInfo& info) {
    std::vector<int> bits;
    bits.reserve(static_cast<size_t>(info.NT));
    for (int k = 0; k < info.NT; ++k) {
        if (info.excl_cost[k] >= 4) bits.push_back(bitlen64(info.targets[k]));
    }
    if (bits.empty()) {
        for (i64 t : p.targets) bits.push_back(bitlen64(t));
    }
    if (bits.empty()) return 40;
    std::sort(bits.begin(), bits.end());
    int med = bits[bits.size() / 2];
    int mx = bits.back();
    int tb = std::max(med, mx - 2);
    return std::max(16, std::min(60, tb));
}

static void build_bilin_snap(const Puzzle& p, const std::vector<DagNode>& dag,
                             const DagInfo& info,
                             const std::unordered_map<i64, uint8_t>* bp_map,
                             int tb, const BilinOpts& opts, u64 dag_ver,
                             BilinSnap& snap,
                             const std::vector<uint8_t>* include_node_mask = nullptr) {
    if (snap.valid && snap.built_ver == dag_ver) return;

    snap.vl = p.value_limit;
    snap.v_vals.clear();
    snap.v_bp.clear();
    snap.v_is_excl.clear();
    snap.v_dag_id.clear();
    snap.v_sorted.clear();
    snap.val_to_vidx.clear();
    snap.r1_list.clear();
    snap.h_mid.reset();
    snap.h_small.reset();

    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());

    // 1. Collect unique live DAG nodes V_all (<= 384)
    struct NodeCand {
        int id;
        u64 val;
        uint8_t bp;
        uint8_t is_excl;
        int prio;
    };
    std::vector<NodeCand> cands;
    cands.reserve(static_cast<size_t>(N));
    std::unordered_set<u64> seen_v;
    seen_v.reserve(static_cast<size_t>(N) * 2 + 16);

    for (int u = 0; u < N; ++u) {
        if (include_node_mask && u < static_cast<int>(include_node_mask->size()) &&
            !(*include_node_mask)[static_cast<size_t>(u)]) continue;
        u64 v = dag[static_cast<size_t>(u)].val;
        if (!seen_v.insert(v).second) continue;
        uint8_t bp = 0;
        if (bp_map) {
            auto it = bp_map->find(static_cast<i64>(v));
            if (it != bp_map->end()) bp = it->second;
        }
        uint8_t is_excl = 0;
        if (u >= n_sv && u < static_cast<int>(info.reach_mask.size())) {
            u128 rm = info.reach_mask[static_cast<size_t>(u)];
            if (rm != 0 && (rm & (rm - 1)) == 0) is_excl = 1;
        }
        int fan = (u < static_cast<int>(info.fanout.size())) ? info.fanout[static_cast<size_t>(u)] : 0;
        int prio = (u < n_sv ? 10000 : 0) + (is_excl ? -200 : 300) + fan * 10 - static_cast<int>(bp) * 30;
        if (u < static_cast<int>(info.is_target_node.size()) && info.is_target_node[static_cast<size_t>(u)]) {
            prio += 150;
        }
        cands.push_back(NodeCand{u, v, bp, is_excl, prio});
    }

    if (cands.size() > BilinSnap::MAX_V) {
        std::sort(cands.begin(), cands.end(), [](const NodeCand& a, const NodeCand& b) {
            if (a.prio != b.prio) return a.prio > b.prio;
            return a.id < b.id;
        });
        cands.resize(BilinSnap::MAX_V);
        std::sort(cands.begin(), cands.end(), [](const NodeCand& a, const NodeCand& b) {
            return a.id < b.id;
        });
    }

    const size_t nv = cands.size();
    for (size_t i = 0; i < nv; ++i) {
        snap.v_vals.push_back(cands[i].val);
        snap.v_bp.push_back(cands[i].bp);
        snap.v_is_excl.push_back(cands[i].is_excl);
        snap.v_dag_id.push_back(cands[i].id);
        snap.v_sorted.push_back({cands[i].val, static_cast<uint16_t>(i)});
        snap.val_to_vidx[cands[i].val] = static_cast<uint16_t>(i);
    }
    std::sort(snap.v_sorted.begin(), snap.v_sorted.end());

    // 2. Build sorted deduplicated R1 (<= 200,000), preferring non-excl & lowest bp on value collision
    const i64 vl = p.value_limit;
    std::vector<R1Entry> raw_r1;
    raw_r1.reserve(std::min<size_t>(nv * nv * 2 + 64, 420000));

    auto push_r1 = [&](u64 res, uint16_t i, uint16_t j, uint8_t op) {
        if (snap.val_to_vidx.count(res)) return;
        uint8_t bp = static_cast<uint8_t>(snap.v_bp[i] + ((i == j) ? 0U : snap.v_bp[j]));
        uint16_t ex = static_cast<uint16_t>(snap.v_is_excl[i] + ((i == j) ? 0U : snap.v_is_excl[j]));
        uint16_t hi_bp = static_cast<uint16_t>((snap.v_bp[i] >= 3U ? 1U : 0U) +
                                               ((i != j && snap.v_bp[j] >= 3U) ? 1U : 0U));
        uint16_t qual = static_cast<uint16_t>(ex * 32U + hi_bp * 8U + bp);
        raw_r1.push_back(R1Entry{res, i, j, op, bp, qual});
    };

    for (size_t i = 0; i < nv; ++i) {
        i64 a = static_cast<i64>(snap.v_vals[i]);
        i64 r = 0;
        if (eval_op_safe(OP_ADD, a, a, vl, r)) push_r1(static_cast<u64>(r), static_cast<uint16_t>(i), static_cast<uint16_t>(i), OP_ADD);
        if (a > 1 && eval_op_safe(OP_MUL, a, a, vl, r)) push_r1(static_cast<u64>(r), static_cast<uint16_t>(i), static_cast<uint16_t>(i), OP_MUL);
        if (a > 1 && eval_op_safe(OP_DIV, a, a, vl, r)) push_r1(static_cast<u64>(r), static_cast<uint16_t>(i), static_cast<uint16_t>(i), OP_DIV);

        for (size_t j = i + 1; j < nv; ++j) {
            i64 b = static_cast<i64>(snap.v_vals[j]);
            if (eval_op_safe(OP_ADD, a, b, vl, r)) {
                push_r1(static_cast<u64>(r), static_cast<uint16_t>(i), static_cast<uint16_t>(j), OP_ADD);
            }
            if (a > 1 && b > 1 && eval_op_safe(OP_MUL, a, b, vl, r)) {
                push_r1(static_cast<u64>(r), static_cast<uint16_t>(i), static_cast<uint16_t>(j), OP_MUL);
            }
            if (a > b) {
                if (eval_op_safe(OP_SUB, a, b, vl, r)) {
                    push_r1(static_cast<u64>(r), static_cast<uint16_t>(i), static_cast<uint16_t>(j), OP_SUB);
                }
                if (b > 1 && (a % b) == 0) {
                    push_r1(static_cast<u64>(a / b), static_cast<uint16_t>(i), static_cast<uint16_t>(j), OP_DIV);
                }
            } else if (b > a) {
                if (eval_op_safe(OP_SUB, b, a, vl, r)) {
                    push_r1(static_cast<u64>(r), static_cast<uint16_t>(j), static_cast<uint16_t>(i), OP_SUB);
                }
                if (a > 1 && (b % a) == 0) {
                    push_r1(static_cast<u64>(b / a), static_cast<uint16_t>(j), static_cast<uint16_t>(i), OP_DIV);
                }
            }
        }
    }

    std::sort(raw_r1.begin(), raw_r1.end(), [](const R1Entry& a, const R1Entry& b) {
        if (a.val != b.val) return a.val < b.val;
        if (a.qual != b.qual) return a.qual < b.qual;
        if (a.bp != b.bp) return a.bp < b.bp;
        return a.p1 < b.p1;
    });

    size_t uniq_w = 0;
    for (size_t i = 0; i < raw_r1.size(); ++i) {
        if (uniq_w == 0 || raw_r1[i].val != raw_r1[uniq_w - 1].val) {
            raw_r1[uniq_w++] = raw_r1[i];
        }
    }
    raw_r1.resize(uniq_w);

    if (raw_r1.size() > BilinSnap::MAX_R1) {
        // Keep lowest-qual entries evenly across bit-length buckets
        std::array<std::vector<size_t>, 64> bkts;
        for (size_t i = 0; i < raw_r1.size(); ++i) {
            int bl = std::min(63, bitlen_u64(raw_r1[i].val));
            bkts[static_cast<size_t>(bl)].push_back(i);
        }
        for (int b = 0; b < 64; ++b) {
            auto& bk = bkts[static_cast<size_t>(b)];
            std::sort(bk.begin(), bk.end(), [&](size_t a, size_t c) {
                if (raw_r1[a].qual != raw_r1[c].qual) return raw_r1[a].qual < raw_r1[c].qual;
                return raw_r1[a].val < raw_r1[c].val;
            });
        }
        std::vector<uint8_t> keep(raw_r1.size(), 0);
        size_t kept = 0;
        std::array<size_t, 64> ptr{};
        while (kept < BilinSnap::MAX_R1) {
            bool any = false;
            for (int b = 0; b < 64 && kept < BilinSnap::MAX_R1; ++b) {
                auto& bk = bkts[static_cast<size_t>(b)];
                if (ptr[static_cast<size_t>(b)] < bk.size()) {
                    keep[bk[ptr[static_cast<size_t>(b)]++]] = 1;
                    ++kept;
                    any = true;
                }
            }
            if (!any) break;
        }
        snap.r1_list.clear();
        for (size_t i = 0; i < raw_r1.size(); ++i) {
            if (keep[i]) snap.r1_list.push_back(raw_r1[i]);
        }
    } else {
        snap.r1_list = std::move(raw_r1);
    }

    // 3. Puzzle-adaptive bands from tb
    const int half = tb / 2;
    const u64 uvl = static_cast<u64>(vl);
    u64 mid_lo = (half > 8) ? (1ULL << (half - 8)) : 2ULL;
    u64 mid_hi = (half + 8 < 63) ? std::min<u64>(uvl, 1ULL << (half + 8)) : uvl;
    if (mid_lo > mid_hi) mid_lo = 2ULL;
    u64 small_hi = (half + 5 < 35) ? std::min<u64>(uvl, 1ULL << (half + 5))
                                   : std::min<u64>(uvl, 1ULL << 34);
    if (small_hi < 2ULL) small_hi = std::min<u64>(uvl, 2ULL);
    snap.mid_lo = mid_lo;
    snap.mid_hi = mid_hi;
    snap.small_hi = small_hi;

    const size_t mid_cap = std::min(opts.mid_cap, BilinHashTable::MAX_CAP);
    const size_t small_cap = std::min(opts.small_cap, BilinHashTable::MAX_CAP);

    // 4. Populate H_mid & H_small in strict cost-ascending order (cost 0 -> cost 1 -> cost 2)
    // Cost 0: V_all
    for (size_t i = 0; i < nv; ++i) {
        u64 val = snap.v_vals[i];
        uint16_t bsc = static_cast<uint16_t>(snap.v_is_excl[i] * 32U + (snap.v_bp[i] >= 3U ? 8U : 0U) + snap.v_bp[i]);
        uint32_t rec = pack_bilin_recipe(0U, 0U, static_cast<uint32_t>(i), 0U);
        if (val >= mid_lo && val <= mid_hi) snap.h_mid.insert(val, rec, bsc, mid_cap);
        if (val >= 1ULL && val <= small_hi) snap.h_small.insert(val, rec, bsc, small_cap);
    }

    // Cost 1: R1
    const size_t nr1 = snap.r1_list.size();
    for (size_t i = 0; i < nr1; ++i) {
        const R1Entry& e = snap.r1_list[i];
        uint32_t rec = pack_bilin_recipe(1U, 0U, 0U, static_cast<uint32_t>(i));
        if (e.val >= mid_lo && e.val <= mid_hi) snap.h_mid.insert(e.val, rec, e.qual, mid_cap);
        if (e.val >= 1ULL && e.val <= small_hi) snap.h_small.insert(e.val, rec, e.qual, small_cap);
    }

    // Build scale-interleaved, quality-prioritized R1 iteration order for Cost 2:
    // Phase 0: non-excl & low-bp (qual < 8: ZERO bp==3 leaves!)
    // Phase 1: non-excl & high-bp (8 <= qual < 32)
    // Phase 2: excl (qual >= 32)
    std::vector<uint32_t> r1_order;
    r1_order.reserve(nr1);
    {
        std::array<std::vector<uint32_t>, 64> bkts;
        for (size_t i = 0; i < nr1; ++i) {
            int bl = std::min(63, bitlen_u64(snap.r1_list[i].val));
            bkts[static_cast<size_t>(bl)].push_back(static_cast<uint32_t>(i));
        }
        for (int b = 0; b < 64; ++b) {
            auto& bk = bkts[static_cast<size_t>(b)];
            std::sort(bk.begin(), bk.end(), [&](uint32_t a, uint32_t c) {
                if (snap.r1_list[a].qual != snap.r1_list[c].qual) {
                    return snap.r1_list[a].qual < snap.r1_list[c].qual;
                }
                return splitmix64(a) < splitmix64(c);
            });
        }
        std::array<size_t, 64> ptr{};
        const uint16_t phase_lim[3] = {8U, 32U, 65535U};
        for (int phase = 0; phase < 3; ++phase) {
            bool progress = true;
            while (progress) {
                progress = false;
                for (int b = 0; b < 64; ++b) {
                    auto& bk = bkts[static_cast<size_t>(b)];
                    size_t& p_idx = ptr[static_cast<size_t>(b)];
                    if (p_idx < bk.size() && snap.r1_list[bk[p_idx]].qual < phase_lim[phase]) {
                        r1_order.push_back(bk[p_idx++]);
                        progress = true;
                    }
                }
            }
        }
    }

    auto v_lb = [&](u64 key) -> size_t {
        size_t lo = 0, hi = snap.v_sorted.size();
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (snap.v_sorted[mid].first < key) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    };

    // Cost 2 for H_mid: ~50% multiplicative r1*v in [mid_lo..mid_hi], ~50% additive/subtractive r1+-v
    const size_t mid_mul_target = std::min(mid_cap, snap.h_mid.count + (mid_cap - snap.h_mid.count) / 2);
    size_t mul_resume_idx = nr1;

    auto populate_mid_mul = [&](size_t start_idx, size_t cap_lim) {
        for (size_t oi = start_idx; oi < nr1; ++oi) {
            if (snap.h_mid.count >= cap_lim) {
                mul_resume_idx = oi;
                return;
            }
            const uint32_t r1i = r1_order[oi];
            const R1Entry& e = snap.r1_list[r1i];
            const u64 r1v = e.val;
            if (r1v > mid_hi) continue;
            u64 v_lo = (mid_lo + r1v - 1ULL) / r1v;
            if (v_lo < 2ULL) v_lo = 2ULL;
            u64 v_hi = mid_hi / r1v;
            if (v_lo > v_hi) continue;
            size_t idx = v_lb(v_lo);
            while (idx < nv && snap.v_sorted[idx].first <= v_hi) {
                u64 vv = snap.v_sorted[idx].first;
                uint16_t vi = snap.v_sorted[idx].second;
                u128 prod = static_cast<u128>(r1v) * static_cast<u128>(vv);
                if (prod >= mid_lo && prod <= mid_hi && prod <= uvl) {
                    uint16_t bsc = static_cast<uint16_t>(e.qual + snap.v_is_excl[vi] * 16U + snap.v_bp[vi]);
                    snap.h_mid.insert(static_cast<u64>(prod),
                                      pack_bilin_recipe(2U, BDIR_R1_MUL_V, vi, r1i),
                                      bsc, cap_lim);
                    if (snap.h_mid.count >= cap_lim) {
                        mul_resume_idx = oi + 1;
                        return;
                    }
                }
                ++idx;
            }
        }
        mul_resume_idx = nr1;
    };

    populate_mid_mul(0, mid_mul_target);

    // Additive/Subtractive (and exact div) for H_mid up to mid_cap
    for (size_t oi = 0; oi < nr1 && snap.h_mid.count < mid_cap; ++oi) {
        const uint32_t r1i = r1_order[oi];
        const R1Entry& e = snap.r1_list[r1i];
        const u64 r1v = e.val;

        // r1 + v in [mid_lo..mid_hi]
        if (r1v < mid_hi) {
            u64 v_lo = (r1v < mid_lo) ? (mid_lo - r1v) : 1ULL;
            u64 v_hi = mid_hi - r1v;
            size_t idx = v_lb(v_lo);
            while (idx < nv && snap.v_sorted[idx].first <= v_hi && snap.h_mid.count < mid_cap) {
                u64 vv = snap.v_sorted[idx].first;
                uint16_t vi = snap.v_sorted[idx].second;
                u64 val = r1v + vv;
                if (val <= uvl) {
                    uint16_t bsc = static_cast<uint16_t>(e.qual + snap.v_is_excl[vi] * 16U + snap.v_bp[vi]);
                    snap.h_mid.insert(val, pack_bilin_recipe(2U, BDIR_R1_ADD_V, vi, r1i), bsc, mid_cap);
                }
                ++idx;
            }
        }
        // r1 - v in [mid_lo..mid_hi]
        if (r1v > mid_lo && snap.h_mid.count < mid_cap) {
            u64 v_lo = (r1v > mid_hi) ? (r1v - mid_hi) : 1ULL;
            u64 v_hi = r1v - mid_lo;
            size_t idx = v_lb(v_lo);
            while (idx < nv && snap.v_sorted[idx].first <= v_hi && snap.h_mid.count < mid_cap) {
                u64 vv = snap.v_sorted[idx].first;
                uint16_t vi = snap.v_sorted[idx].second;
                u64 val = r1v - vv;
                uint16_t bsc = static_cast<uint16_t>(e.qual + snap.v_is_excl[vi] * 16U + snap.v_bp[vi]);
                snap.h_mid.insert(val, pack_bilin_recipe(2U, BDIR_R1_SUB_V, vi, r1i), bsc, mid_cap);
                ++idx;
            }
        }
        // v - r1 in [mid_lo..mid_hi]
        if (r1v < uvl && snap.h_mid.count < mid_cap) {
            u128 v_lo128 = static_cast<u128>(mid_lo) + r1v;
            if (v_lo128 <= uvl) {
                u64 v_lo = static_cast<u64>(v_lo128);
                u128 v_hi128 = static_cast<u128>(mid_hi) + r1v;
                u64 v_hi = (v_hi128 > uvl) ? uvl : static_cast<u64>(v_hi128);
                size_t idx = v_lb(v_lo);
                while (idx < nv && snap.v_sorted[idx].first <= v_hi && snap.h_mid.count < mid_cap) {
                    u64 vv = snap.v_sorted[idx].first;
                    uint16_t vi = snap.v_sorted[idx].second;
                    u64 val = vv - r1v;
                    uint16_t bsc = static_cast<uint16_t>(e.qual + snap.v_is_excl[vi] * 16U + snap.v_bp[vi]);
                    snap.h_mid.insert(val, pack_bilin_recipe(2U, BDIR_V_SUB_R1, vi, r1i), bsc, mid_cap);
                    ++idx;
                }
            }
        }
        // Exact r1 / v in [mid_lo..mid_hi]
        if (r1v >= 2ULL * mid_lo && snap.h_mid.count < mid_cap) {
            u64 v_lo = std::max<u64>(2ULL, (r1v + mid_hi - 1ULL) / mid_hi);
            u64 v_hi = r1v / mid_lo;
            if (v_lo <= v_hi) {
                size_t idx = v_lb(v_lo);
                int checked = 0;
                while (idx < nv && snap.v_sorted[idx].first <= v_hi && checked < 16 &&
                       snap.h_mid.count < mid_cap) {
                    u64 vv = snap.v_sorted[idx].first;
                    ++checked;
                    if (r1v % vv == 0) {
                        uint16_t vi = snap.v_sorted[idx].second;
                        uint16_t bsc = static_cast<uint16_t>(e.qual + snap.v_is_excl[vi] * 16U + snap.v_bp[vi]);
                        snap.h_mid.insert(r1v / vv, pack_bilin_recipe(2U, BDIR_R1_DIV_V, vi, r1i), bsc, mid_cap);
                    }
                    ++idx;
                }
            }
        }
    }

    // If H_mid still has room and multiplicative had leftover entries, fill them!
    if (snap.h_mid.count < mid_cap && mul_resume_idx < nr1) {
        populate_mid_mul(mul_resume_idx, mid_cap);
    }
    // Build memory-sequential cost slices [0..c0_end), [c0_end..c1_end), [c1_end..c2_end) for cache-prefetch streaming!
    snap.h_mid.finalize_cost_slices();

    // Cost 2 for H_small:
    // Balanced 3-band population prioritizing multiplicative + additive/subtractive/div:
    //   Band 1: [1 .. min(small_hi, 2^22)] (~35% budget)
    //   Band 2: [1 .. min(small_hi, 2^30)] (~40% budget — sweet spot for 50-60b bilinear residuals!)
    //   Band 3: [1 .. small_hi] (remaining up to small_cap)
    auto populate_small_mul = [&](u64 band_hi, size_t cap_lim) {
        for (size_t oi = 0; oi < nr1 && snap.h_small.count < cap_lim; ++oi) {
            const uint32_t r1i = r1_order[oi];
            const R1Entry& e = snap.r1_list[r1i];
            const u64 r1v = e.val;
            if (r1v > band_hi / 2ULL) continue;
            u64 v_hi = band_hi / r1v;
            size_t idx = v_lb(2ULL);
            while (idx < nv && snap.v_sorted[idx].first <= v_hi && snap.h_small.count < cap_lim) {
                u64 vv = snap.v_sorted[idx].first;
                uint16_t vi = snap.v_sorted[idx].second;
                uint16_t bsc = static_cast<uint16_t>(e.qual + snap.v_is_excl[vi] * 32U + (snap.v_bp[vi] >= 3U ? 8U : 0U) + snap.v_bp[vi]);
                snap.h_small.insert(r1v * vv, pack_bilin_recipe(2U, BDIR_R1_MUL_V, vi, r1i), bsc, cap_lim);
                ++idx;
            }
        }
    };

    auto populate_small_band = [&](u64 band_hi, size_t cap_lim) {
        size_t mul_cap = std::min(cap_lim, snap.h_small.count + (cap_lim - snap.h_small.count) * 2 / 5);
        populate_small_mul(band_hi, mul_cap);
        for (size_t oi = 0; oi < nr1 && snap.h_small.count < cap_lim; ++oi) {
            const uint32_t r1i = r1_order[oi];
            const R1Entry& e = snap.r1_list[r1i];
            const u64 r1v = e.val;

            // 1. r1 + v <= band_hi
            if (r1v < band_hi) {
                u64 v_hi = band_hi - r1v;
                for (size_t idx = 0; idx < nv && snap.v_sorted[idx].first <= v_hi && snap.h_small.count < cap_lim; ++idx) {
                    u64 vv = snap.v_sorted[idx].first;
                    uint16_t vi = snap.v_sorted[idx].second;
                    uint16_t bsc = static_cast<uint16_t>(e.qual + snap.v_is_excl[vi] * 32U + (snap.v_bp[vi] >= 3U ? 8U : 0U) + snap.v_bp[vi]);
                    snap.h_small.insert(r1v + vv, pack_bilin_recipe(2U, BDIR_R1_ADD_V, vi, r1i), bsc, cap_lim);
                }
            }
            // 2. |r1 - v| in [1..band_hi]
            if (snap.h_small.count < cap_lim) {
                u64 v_lo = (r1v > band_hi) ? (r1v - band_hi) : 1ULL;
                u128 v_hi128 = static_cast<u128>(r1v) + band_hi;
                u64 v_hi = (v_hi128 > uvl) ? uvl : static_cast<u64>(v_hi128);
                size_t idx = v_lb(v_lo);
                while (idx < nv && snap.v_sorted[idx].first <= v_hi && snap.h_small.count < cap_lim) {
                    u64 vv = snap.v_sorted[idx].first;
                    if (vv != r1v) {
                        uint16_t vi = snap.v_sorted[idx].second;
                        uint16_t bsc = static_cast<uint16_t>(e.qual + snap.v_is_excl[vi] * 32U + (snap.v_bp[vi] >= 3U ? 8U : 0U) + snap.v_bp[vi]);
                        if (r1v > vv) {
                            snap.h_small.insert(r1v - vv, pack_bilin_recipe(2U, BDIR_R1_SUB_V, vi, r1i), bsc, cap_lim);
                        } else {
                            snap.h_small.insert(vv - r1v, pack_bilin_recipe(2U, BDIR_V_SUB_R1, vi, r1i), bsc, cap_lim);
                        }
                    }
                    ++idx;
                }
            }
            // 3. Exact r1 / v <= band_hi
            if (r1v >= 2ULL && snap.h_small.count < cap_lim) {
                u64 v_lo = std::max<u64>(2ULL, (r1v + band_hi - 1ULL) / band_hi);
                u64 v_hi = r1v / 2ULL;
                if (v_lo <= v_hi) {
                    size_t idx = v_lb(v_lo);
                    int checked = 0;
                    while (idx < nv && snap.v_sorted[idx].first <= v_hi && checked < 16 &&
                           snap.h_small.count < cap_lim) {
                        u64 vv = snap.v_sorted[idx].first;
                        ++checked;
                        if (r1v % vv == 0) {
                            uint16_t vi = snap.v_sorted[idx].second;
                            uint16_t bsc = static_cast<uint16_t>(e.qual + snap.v_is_excl[vi] * 32U + (snap.v_bp[vi] >= 3U ? 8U : 0U) + snap.v_bp[vi]);
                            snap.h_small.insert(r1v / vv, pack_bilin_recipe(2U, BDIR_R1_DIV_V, vi, r1i), bsc, cap_lim);
                        }
                        ++idx;
                    }
                }
            }
            // 4. Exact v / r1 <= band_hi (when r1v >= 2)
            if (r1v >= 2ULL && snap.h_small.count < cap_lim) {
                u64 v_lo = 2ULL * r1v;
                if (v_lo <= uvl) {
                    u128 v_hi128 = static_cast<u128>(r1v) * band_hi;
                    u64 v_hi = (v_hi128 > uvl) ? uvl : static_cast<u64>(v_hi128);
                    size_t idx = v_lb(v_lo);
                    int checked = 0;
                    while (idx < nv && snap.v_sorted[idx].first <= v_hi && checked < 12 &&
                           snap.h_small.count < cap_lim) {
                        u64 vv = snap.v_sorted[idx].first;
                        ++checked;
                        if (vv % r1v == 0) {
                            uint16_t vi = snap.v_sorted[idx].second;
                            uint16_t bsc = static_cast<uint16_t>(e.qual + snap.v_is_excl[vi] * 32U + (snap.v_bp[vi] >= 3U ? 8U : 0U) + snap.v_bp[vi]);
                            snap.h_small.insert(vv / r1v, pack_bilin_recipe(2U, BDIR_V_DIV_R1, vi, r1i), bsc, cap_lim);
                        }
                        ++idx;
                    }
                }
            }
        }
    };

    const size_t rem_sm = (small_cap > snap.h_small.count) ? (small_cap - snap.h_small.count) : 0;
    const u64 small_band1 = std::min<u64>(small_hi, 1ULL << 22);
    const u64 small_band2 = std::min<u64>(small_hi, 1ULL << 30);
    populate_small_band(small_band1, std::min(small_cap, snap.h_small.count + (rem_sm * 35) / 100));
    if (small_band2 > small_band1 && snap.h_small.count < small_cap) {
        populate_small_band(small_band2, std::min(small_cap, snap.h_small.count + (rem_sm * 40) / 100));
    }
    if (snap.h_small.count < small_cap) {
        populate_small_band(small_hi, small_cap);
    }

    snap.built_ver = dag_ver;
    snap.valid = true;
}

struct TopKChainPool {
    static constexpr size_t K = 10;
    int budget = 0;
    int best_cost = INF_INT;
    std::vector<RepairCand> cands;      // Best-cost chains (ranked by bp_sum)
    std::vector<RepairCand> backup_lp;  // Lowest-bp chains at cost <= budget (never evicted by high-bp shorter hit!)

    explicit TopKChainPool(int bgt) : budget(bgt) {
        cands.reserve(K + 2);
        backup_lp.reserve(6);
    }

    inline bool accepts_cost(int c) const {
        if (c > budget) return false;
        if (c < best_cost) return true;
        if (c == best_cost) return true;
        return c <= best_cost + 1 && backup_lp.size() < 4;
    }

    void add_cand(int cost, int bp_sum, u64 psig, std::vector<RepairStep>&& steps) {
        if (cost > budget) return;
        // Always track lowest-bp candidate overall (protects peak_live==48 from spilling shorter hit!)
        bool dup_bk = false;
        for (const auto& ex : backup_lp) {
            if (ex.parent_sig == psig && ex.cost <= cost && ex.bp_sum <= bp_sum) { dup_bk = true; break; }
        }
        if (!dup_bk) {
            backup_lp.push_back(RepairCand{cost, bp_sum, psig, steps});
            std::sort(backup_lp.begin(), backup_lp.end(), [](const RepairCand& a, const RepairCand& b) {
                if (a.bp_sum != b.bp_sum) return a.bp_sum < b.bp_sum;
                if (a.cost != b.cost) return a.cost < b.cost;
                return a.parent_sig < b.parent_sig;
            });
            if (backup_lp.size() > 4) backup_lp.resize(4);
        }

        if (cost > best_cost) return;
        if (cost < best_cost) {
            best_cost = cost;
            cands.clear();
        }
        for (const auto& ex : cands) {
            if (ex.parent_sig == psig && ex.bp_sum <= bp_sum) return;
        }
        cands.push_back(RepairCand{cost, bp_sum, psig, std::move(steps)});
        std::sort(cands.begin(), cands.end(), [](const RepairCand& a, const RepairCand& b) {
            if (a.cost != b.cost) return a.cost < b.cost;
            if (a.bp_sum != b.bp_sum) return a.bp_sum < b.bp_sum;
            return a.parent_sig < b.parent_sig;
        });
        if (cands.size() > K) cands.resize(K);
    }

    void export_to(RepairResult& res) {
        if (cands.empty()) {
            res.found = false;
            res.cost = INF_INT;
            res.steps.clear();
            res.top_k.clear();
            return;
        }
        res.found = true;
        res.cost = cands[0].cost;
        res.bp_sum = cands[0].bp_sum;
        res.steps = cands[0].steps;
        res.top_k = cands;
        // Append up to 3 lowest-bp backup chains (in case best_cost spills on peak_live==48!)
        for (const auto& bk : backup_lp) {
            bool dup = false;
            for (const auto& ex : res.top_k) {
                if (ex.parent_sig == bk.parent_sig && ex.cost == bk.cost) { dup = true; break; }
            }
            if (!dup) res.top_k.push_back(bk);
        }
    }
};

// Reconstruct & verify a deduplicated mini-DAG for a Bilinear hit:
//   X = T (if d_pre_vidx < 0) or X = T * V[d_pre_vidx] (if d_pre_vidx >= 0)
//   P = A * B; X = P (if rem==0) or P + C or P - C; T = X / d_pre (if d_pre >= 0).
// Automatically counts TRUE unique new ops (giving exact -1/-2 shared-R1 overlap discount!).
static bool reconstruct_bilin_hit(
    const BilinSnap& snap, const uint8_t* allowed_v,
    i64 T, int d_pre_vidx,
    const BilinSlot& slotA, const BilinSlot& slotB,
    bool has_c, const BilinSlot* slotC, u64 rem_val,
    int max_cost, TopKChainPool& pool) {

    const i64 vl = snap.vl;
    const u64 A = slotA.val;
    const u64 B = slotB.val;
    const u64 d_pre = (d_pre_vidx >= 0) ? snap.v_vals[static_cast<size_t>(d_pre_vidx)] : 0ULL;
    const u64 X = (d_pre > 0) ? (static_cast<u64>(T) * d_pre) : static_cast<u64>(T);

    u128 P128 = static_cast<u128>(A) * static_cast<u128>(B);
    if (P128 < 1 || P128 > static_cast<u128>(vl)) return false;
    const u64 P = static_cast<u64>(P128);

    if (has_c) {
        u64 diff = (P > X) ? (P - X) : (X - P);
        if (diff != rem_val || rem_val == 0) return false;
    } else if (P != X) {
        return false;
    }

    // Track locally computed values (max ~12 steps) + unique leaf v_indices for bp_sum
    std::array<u64, 16> local_vals{};
    int n_local = 0;
    std::array<uint16_t, 16> used_leaves{};
    int n_leaves = 0;

    auto record_leaf = [&](uint16_t vi) {
        for (int k = 0; k < n_leaves; ++k) if (used_leaves[static_cast<size_t>(k)] == vi) return;
        if (n_leaves < 16) used_leaves[static_cast<size_t>(n_leaves++)] = vi;
    };

    auto has_avail = [&](u64 val) -> bool {
        int vi = snap.find_v_idx(val);
        if (vi >= 0 && allowed_v[vi]) {
            record_leaf(static_cast<uint16_t>(vi));
            return true;
        }
        for (int k = 0; k < n_local; ++k) {
            if (local_vals[static_cast<size_t>(k)] == val) return true;
        }
        return false;
    };

    std::vector<RepairStep> steps;
    steps.reserve(12);

    auto push_step = [&](u64 val, u64 p1, u64 p2, uint8_t op) -> bool {
        if (has_avail(val)) return true;
        if (!has_avail(p1) || !has_avail(p2)) return false;
        i64 chk = 0;
        if (!eval_op_safe(op, static_cast<i64>(p1), static_cast<i64>(p2), vl, chk) ||
            static_cast<u64>(chk) != val) return false;
        if (static_cast<int>(steps.size()) >= max_cost || n_local >= 16) return false;
        steps.push_back(RepairStep{static_cast<i64>(val), static_cast<i64>(p1), static_cast<i64>(p2), op});
        local_vals[static_cast<size_t>(n_local++)] = val;
        return true;
    };

    auto emit_slot = [&](const BilinSlot& s) -> bool {
        if (has_avail(s.val)) return true;
        const uint32_t rec = s.recipe;
        const uint32_t cost = rec & 3U;
        if (cost == 0U) return false;  // Should have been in allowed_v
        const uint32_t r1i = rec >> 14;
        const R1Entry& e = snap.r1_list[r1i];
        if (!allowed_v[e.p1] || !allowed_v[e.p2]) return false;
        if (!push_step(e.val, snap.v_vals[e.p1], snap.v_vals[e.p2], e.op)) return false;
        if (cost == 1U) return (e.val == s.val);

        const uint32_t vi = (rec >> 5) & 511U;
        if (!allowed_v[vi]) return false;
        const u64 vv = snap.v_vals[vi];
        const uint8_t dir = static_cast<uint8_t>((rec >> 2) & 7U);
        switch (dir) {
            case BDIR_R1_ADD_V: return push_step(s.val, e.val, vv, OP_ADD);
            case BDIR_R1_SUB_V: return push_step(s.val, e.val, vv, OP_SUB);
            case BDIR_V_SUB_R1: return push_step(s.val, vv, e.val, OP_SUB);
            case BDIR_R1_MUL_V: return push_step(s.val, e.val, vv, OP_MUL);
            case BDIR_R1_DIV_V: return push_step(s.val, e.val, vv, OP_DIV);
            case BDIR_V_DIV_R1: return push_step(s.val, vv, e.val, OP_DIV);
            default: return false;
        }
    };

    if (!emit_slot(slotA)) return false;
    if (!emit_slot(slotB)) return false;
    if (!push_step(P, A, B, OP_MUL)) return false;

    if (has_c) {
        if (!has_avail(rem_val)) {
            if (!slotC || !emit_slot(*slotC)) return false;
        }
        if (P < X) {
            if (!push_step(X, P, rem_val, OP_ADD)) return false;
        } else {
            if (!push_step(X, P, rem_val, OP_SUB)) return false;
        }
    }
    if (d_pre_vidx >= 0) {
        if (!allowed_v[d_pre_vidx]) return false;
        if (!push_step(static_cast<u64>(T), X, d_pre, OP_DIV)) return false;
    }

    if (!has_avail(static_cast<u64>(T))) return false;

    const int true_cost = static_cast<int>(steps.size());
    if (true_cost > max_cost || !pool.accepts_cost(true_cost)) return false;

    int bp_sum = 0;
    u64 psig = 0ULL;
    for (int k = 0; k < n_leaves; ++k) {
        uint16_t vi = used_leaves[static_cast<size_t>(k)];
        bp_sum += static_cast<int>(snap.v_bp[vi]);
        psig ^= splitmix64(snap.v_vals[vi]);
    }
    pool.add_cand(true_cost, bp_sum, psig, std::move(steps));
    return true;
}

// Reconstruct a single slot (0/1/2 ops) or slot +- V (2/3 ops) directly
static bool reconstruct_single_slot_target(
    const BilinSnap& snap, const uint8_t* allowed_v,
    i64 T, const BilinSlot& slot, int max_cost, TopKChainPool& pool) {

    const i64 vl = snap.vl;
    if (slot.val != static_cast<u64>(T)) return false;
    if (!snap.is_slot_allowed(slot, allowed_v)) return false;

    std::vector<RepairStep> steps;
    steps.reserve(3);
    int bp_sum = 0;
    u64 psig = 0ULL;
    const uint32_t rec = slot.recipe;
    const uint32_t cost = rec & 3U;

    auto add_leaf = [&](uint16_t vi) {
        bp_sum += static_cast<int>(snap.v_bp[vi]);
        psig ^= splitmix64(snap.v_vals[vi]);
    };

    if (cost == 0U) {
        pool.add_cand(0, 0, 0ULL, std::move(steps));
        return true;
    }
    const uint32_t r1i = rec >> 14;
    const R1Entry& e = snap.r1_list[r1i];
    i64 chk = 0;
    if (!eval_op_safe(e.op, static_cast<i64>(snap.v_vals[e.p1]), static_cast<i64>(snap.v_vals[e.p2]), vl, chk) ||
        static_cast<u64>(chk) != e.val) return false;
    steps.push_back(RepairStep{static_cast<i64>(e.val), static_cast<i64>(snap.v_vals[e.p1]),
                               static_cast<i64>(snap.v_vals[e.p2]), e.op});
    add_leaf(e.p1);
    if (e.p2 != e.p1) add_leaf(e.p2);

    if (cost == 2U) {
        const uint16_t vi = static_cast<uint16_t>((rec >> 5) & 511U);
        const u64 vv = snap.v_vals[vi];
        const uint8_t dir = static_cast<uint8_t>((rec >> 2) & 7U);
        u64 p1 = e.val, p2 = vv;
        uint8_t op = OP_ADD;
        if (dir == BDIR_R1_ADD_V) { op = OP_ADD; }
        else if (dir == BDIR_R1_SUB_V) { op = OP_SUB; }
        else if (dir == BDIR_V_SUB_R1) { op = OP_SUB; p1 = vv; p2 = e.val; }
        else if (dir == BDIR_R1_MUL_V) { op = OP_MUL; }
        else if (dir == BDIR_R1_DIV_V) { op = OP_DIV; }
        else if (dir == BDIR_V_DIV_R1) { op = OP_DIV; p1 = vv; p2 = e.val; }
        else return false;
        if (!eval_op_safe(op, static_cast<i64>(p1), static_cast<i64>(p2), vl, chk) ||
            static_cast<u64>(chk) != slot.val) return false;
        steps.push_back(RepairStep{static_cast<i64>(slot.val), static_cast<i64>(p1), static_cast<i64>(p2), op});
        if (vi != e.p1 && vi != e.p2) add_leaf(vi);
    }

    int c = static_cast<int>(steps.size());
    if (c <= max_cost) {
        pool.add_cand(c, bp_sum, psig, std::move(steps));
        return true;
    }
    return false;
}

// Fast Quotient-Probe Bilinear MITM Query: T = (A * B +- C) [/ d_pre]
// A, B in V U R1 U R2_mid; C in V U R1 U R2_small (plus Asymmetric V/R1 x R2 check)
static RepairResult search_bilin_mitm(
    i64 T, const std::array<uint8_t, BilinSnap::MAX_V>& allowed_arr,
    int budget, const BilinSnap& snap, const BilinOpts& opts,
    std::chrono::steady_clock::time_point deadline) {

    RepairResult res;
    if (!snap.valid || T < 1 || T > snap.vl || budget < 0) return res;

    const uint8_t* allowed_v = allowed_arr.data();
    const u64 uT = static_cast<u64>(T);
    const i64 vl = snap.vl;
    const u64 uvl = static_cast<u64>(vl);
    TopKChainPool pool(budget);

    // 0. Exact 0-op check
    {
        int vi = snap.find_v_idx(uT);
        if (vi >= 0 && allowed_v[vi]) {
            pool.add_cand(0, 0, 0ULL, {});
            pool.export_to(res);
            return res;
        }
    }
    if (budget == 0) return res;

    // 1. Exact 1-op check in R1
    {
        int r1i = snap.find_r1_idx(uT);
        if (r1i >= 0) {
            const R1Entry& e = snap.r1_list[static_cast<size_t>(r1i)];
            if (allowed_v[e.p1] && allowed_v[e.p2]) {
                BilinSlot s{e.val, pack_bilin_recipe(1U, 0U, 0U, static_cast<uint32_t>(r1i)), 1U, e.qual};
                reconstruct_single_slot_target(snap, allowed_v, T, s, budget, pool);
                if (pool.best_cost <= 1) {
                    pool.export_to(res);
                    return res;
                }
            }
        }
    }
    if (budget <= 1) {
        pool.export_to(res);
        return res;
    }

    // 2. Exact 2-op check in H_mid / H_small
    if (const BilinSlot* sm = snap.h_mid.find(uT)) {
        reconstruct_single_slot_target(snap, allowed_v, T, *sm, budget, pool);
    }
    if (const BilinSlot* ss = snap.h_small.find(uT)) {
        reconstruct_single_slot_target(snap, allowed_v, T, *ss, budget, pool);
    }
    if (pool.best_cost <= 2) {
        pool.export_to(res);
        return res;
    }

    // Build pre-transform list: X = T (offset 0) + up to 3 small d_pre in [2..12] (offset 1)
    struct QueryX {
        u64 X;
        int d_pre_vidx;  // -1 if none
        int offset;
    };
    std::vector<QueryX> queries;
    queries.reserve(4);
    queries.push_back(QueryX{uT, -1, 0});

    if (opts.enable_pre_div && budget >= 5) {
        int added_pre = 0;
        for (const auto& vp : snap.v_sorted) {
            u64 dv = vp.first;
            if (dv < 2ULL) continue;
            if (dv > 12ULL) break;
            uint16_t vi = vp.second;
            if (!allowed_v[vi]) continue;
            if (static_cast<u128>(uT) * static_cast<u128>(dv) <= static_cast<u128>(uvl)) {
                queries.push_back(QueryX{uT * dv, static_cast<int>(vi), 1});
                if (++added_pre >= 3) break;
            }
        }
    }

    const u64 mid_lo = snap.mid_lo;
    const u64 mid_hi = snap.mid_hi;
    const u64 small_hi = snap.small_hi;

    // Helper: lookup arbitrary value in V U R1 U H_small U H_mid -> returns BilinSlot if allowed
    auto lookup_any_allowed = [&](u64 val, BilinSlot& out_slot) -> bool {
        int vi = snap.find_v_idx(val);
        if (vi >= 0 && allowed_v[vi]) {
            out_slot = BilinSlot{val, pack_bilin_recipe(0U, 0U, static_cast<uint32_t>(vi), 0U), 1U, snap.v_bp[static_cast<size_t>(vi)]};
            return true;
        }
        int r1i = snap.find_r1_idx(val);
        if (r1i >= 0) {
            const R1Entry& e = snap.r1_list[static_cast<size_t>(r1i)];
            if (allowed_v[e.p1] && allowed_v[e.p2]) {
                out_slot = BilinSlot{val, pack_bilin_recipe(1U, 0U, 0U, static_cast<uint32_t>(r1i)), 1U, e.qual};
                return true;
            }
        }
        if (val <= small_hi) {
            if (const BilinSlot* ss = snap.h_small.find(val)) {
                if (snap.is_slot_allowed(*ss, allowed_v)) {
                    out_slot = *ss;
                    return true;
                }
            }
        }
        if (val >= mid_lo && val <= mid_hi) {
            if (const BilinSlot* sm = snap.h_mid.find(val)) {
                if (snap.is_slot_allowed(*sm, allowed_v)) {
                    out_slot = *sm;
                    return true;
                }
            }
        }
        return false;
    };

    // 3. Fast (< 0.5 ms) Asymmetric V/R1 x {V, R1, R2} check + additive R2 +- V check
    {
        const size_t nv = snap.v_vals.size();
        for (const auto& qx : queries) {
            const int cur_best = std::min(budget, pool.best_cost);
            if (qx.offset + 2 > cur_best + 1) continue;
            const u64 X = qx.X;

            for (size_t vi = 0; vi < nv; ++vi) {
                if (!allowed_v[vi]) continue;
                const u64 A = snap.v_vals[vi];
                if (A < 2ULL) continue;
                const BilinSlot slotA{A, pack_bilin_recipe(0U, 0U, static_cast<uint32_t>(vi), 0U), 1U, snap.v_bp[vi]};

                u64 B0 = X / A;
                for (int db = 0; db <= 1; ++db) {
                    u64 B = B0 + static_cast<u64>(db);
                    if (B < 2ULL) continue;
                    u128 P128 = static_cast<u128>(A) * static_cast<u128>(B);
                    if (P128 > static_cast<u128>(uvl)) continue;
                    u64 P = static_cast<u64>(P128);
                    u64 rem = (P >= X) ? (P - X) : (X - P);
                    if (rem > small_hi && rem != A && rem != B) continue;

                    BilinSlot slotB{};
                    if (!lookup_any_allowed(B, slotB)) continue;
                    int cB = static_cast<int>(slotB.recipe & 3U);
                    int base = qx.offset + ((A == B) ? 0 : cB);

                    const int cb_now = std::min(budget, pool.best_cost);
                    if (rem == 0ULL) {
                        if (base + 1 <= cb_now + 1) {
                            reconstruct_bilin_hit(snap, allowed_v, T, qx.d_pre_vidx,
                                                  slotA, slotB, false, nullptr, 0ULL, cb_now, pool);
                        }
                    } else if (base + 2 <= cb_now + 1) {
                        if (rem == A || rem == B) {
                            reconstruct_bilin_hit(snap, allowed_v, T, qx.d_pre_vidx,
                                                  slotA, slotB, true, nullptr, rem, cb_now, pool);
                        } else {
                            BilinSlot slotC{};
                            if (lookup_any_allowed(rem, slotC)) {
                                int raw = base + static_cast<int>(slotC.recipe & 3U) + 2;
                                if (raw <= cb_now + 1) {
                                    reconstruct_bilin_hit(snap, allowed_v, T, qx.d_pre_vidx,
                                                          slotA, slotB, true, &slotC, rem, cb_now, pool);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Fast two-pointer R1 * R1 +- C check (catches asymmetric R1 * R1 outside [mid_lo..mid_hi] in < 0.4 ms!)
        if (snap.r1_list.size() >= 2 && std::chrono::steady_clock::now() < deadline) {
            const size_t nr1 = snap.r1_list.size();
            for (const auto& qx : queries) {
                const int cb_init = std::min(budget, pool.best_cost);
                if (qx.offset + 3 > cb_init + 1) continue;
                const u64 X = qx.X;
                size_t lo = 0, hi = nr1 - 1;
                while (lo <= hi) {
                    const R1Entry& ea = snap.r1_list[lo];
                    const R1Entry& eb = snap.r1_list[hi];
                    u128 prod = static_cast<u128>(ea.val) * static_cast<u128>(eb.val);
                    if (prod <= static_cast<u128>(uvl)) {
                        u64 P = static_cast<u64>(prod);
                        u64 rem = (P >= X) ? (P - X) : (X - P);
                        if (rem == 0ULL || rem <= small_hi) {
                            if (allowed_v[ea.p1] && allowed_v[ea.p2] &&
                                allowed_v[eb.p1] && allowed_v[eb.p2]) {
                                int cb_now = std::min(budget, pool.best_cost);
                                int base = qx.offset + ((lo == hi) ? 1 : 2);
                                BilinSlot sA{ea.val, pack_bilin_recipe(1U, 0U, 0U, static_cast<uint32_t>(lo)), 1U, ea.qual};
                                BilinSlot sB{eb.val, pack_bilin_recipe(1U, 0U, 0U, static_cast<uint32_t>(hi)), 1U, eb.qual};
                                if (rem == 0ULL) {
                                    if (base + 1 <= cb_now + 1) {
                                        reconstruct_bilin_hit(snap, allowed_v, T, qx.d_pre_vidx,
                                                              sA, sB, false, nullptr, 0ULL, cb_now, pool);
                                    }
                                } else if (base + 2 <= cb_now + 1) {
                                    if (const BilinSlot* sC = snap.h_small.find(rem)) {
                                        if (snap.is_slot_allowed(*sC, allowed_v)) {
                                            int raw = base + static_cast<int>(sC->recipe & 3U) + 2;
                                            if (raw <= cb_now + 1) {
                                                reconstruct_bilin_hit(snap, allowed_v, T, qx.d_pre_vidx,
                                                                      sA, sB, true, sC, rem, cb_now, pool);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (prod < static_cast<u128>(X)) ++lo;
                    else {
                        if (hi == 0) break;
                        --hi;
                    }
                }
            }
        }
    }

    // 4. Main Amortized Bilinear Quotient-Probe MITM:
    //    Stream A through H_mid in strict cost-ascending slices (cost 0 -> cost 1 -> cost 2)
    if (opts.enable_bilin && !snap.h_mid.slot_indices.empty()) {
        const BilinSlot* mid_slots = snap.h_mid.slots.data();
        const uint32_t* mid_idx = snap.h_mid.slot_indices.data();
        const size_t n_mid = snap.h_mid.slot_indices.size();
        const size_t slice_ends[3] = {snap.h_mid.c0_end, snap.h_mid.c1_end, n_mid};

        for (const auto& qx : queries) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            const u64 X = qx.X;
            const int offset = qx.offset;
            const u64 a_min = (mid_hi < X) ? (X / (mid_hi + 1ULL)) : 1ULL;
            const u64 a_max = (mid_lo > 0ULL) ? std::min<u64>(mid_hi, X / mid_lo + 1ULL) : mid_hi;

            size_t start = 0;
            for (int cA = 0; cA <= 2; ++cA) {
                const size_t end = slice_ends[cA];
                int cur_best = std::min(budget, pool.best_cost);
                // Early skip whole cost slice!
                if (cA + offset + 1 > cur_best + 1) break;

                for (size_t k = start; k < end; ++k) {
                    if ((k & 32767ULL) == 0ULL) {
                        if (std::chrono::steady_clock::now() >= deadline) break;
                        cur_best = std::min(budget, pool.best_cost);
                        if (cA + offset + 1 > cur_best + 1) break;
                    }
                    const BilinSlot& slotA = mid_slots[mid_idx[k]];
                    const u64 A = slotA.val;
                    if (A < a_min || A > a_max) continue;
                    if (!snap.is_slot_allowed(slotA, allowed_v)) continue;
                    const u64 B0 = X / A;
                    if (B0 + 1ULL < mid_lo || B0 > mid_hi) continue;

                    const uint32_t r1A = (cA >= 1) ? (slotA.recipe >> 14) : 0xFFFFFFFFU;

                    for (int db = 0; db <= 1; ++db) {
                        const u64 B = B0 + static_cast<u64>(db);
                        if (B < mid_lo || B > mid_hi) continue;
                        const u128 P128 = static_cast<u128>(A) * static_cast<u128>(B);
                        if (P128 > static_cast<u128>(uvl)) continue;

                        const BilinSlot* slotB = snap.h_mid.find(B);
                        if (!slotB) continue;
                        const int cB = static_cast<int>(slotB->recipe & 3U);
                        const uint32_t r1B = (cB >= 1) ? (slotB->recipe >> 14) : 0xFFFFFFFEU;
                        const int shared_ab = (A != B && r1A == r1B) ? 1 : 0;
                        const int base = offset + ((A == B) ? cA : (cA + cB - shared_ab));

                        if (base + 1 > cur_best + 1) continue;
                        if (!snap.is_slot_allowed(*slotB, allowed_v)) continue;

                        const u64 P = static_cast<u64>(P128);
                        const u64 rem = (P >= X) ? (P - X) : (X - P);

                        if (rem == 0ULL) {
                            reconstruct_bilin_hit(snap, allowed_v, T, qx.d_pre_vidx,
                                                  slotA, *slotB, false, nullptr, 0ULL, cur_best, pool);
                            cur_best = std::min(budget, pool.best_cost);
                        } else if (base + 2 <= cur_best + 1) {
                            if (rem == A || rem == B) {
                                reconstruct_bilin_hit(snap, allowed_v, T, qx.d_pre_vidx,
                                                      slotA, *slotB, true, nullptr, rem, cur_best, pool);
                                cur_best = std::min(budget, pool.best_cost);
                            } else {
                                const BilinSlot* slotC = (rem <= small_hi)
                                                             ? snap.h_small.find(rem)
                                                             : ((rem >= mid_lo && rem <= mid_hi) ? snap.h_mid.find(rem) : nullptr);
                                if (slotC) {
                                    const int cC = static_cast<int>(slotC->recipe & 3U);
                                    const int raw_cost = base + cC + 2;
                                    if (raw_cost <= cur_best + 1 && snap.is_slot_allowed(*slotC, allowed_v)) {
                                        reconstruct_bilin_hit(snap, allowed_v, T, qx.d_pre_vidx,
                                                              slotA, *slotB, true, slotC, rem, cur_best, pool);
                                        cur_best = std::min(budget, pool.best_cost);
                                    }
                                }
                            }
                        }
                    }
                }
                start = end;
            }
        }
    }

    pool.export_to(res);
    return res;
}

// ============================================================================
// 5. Lightweight Fast Congruence Fallback Workspace (< 2.5 MB / thread)
//    Used for small/detached targets (Move 5/6/7, small-cluster ruin)
// ============================================================================

struct FastCongWorkspace {
    static constexpr size_t HT_SIZE = 131072;   // 131k * 16B = 2.0 MB
    static constexpr size_t HT_MASK = HT_SIZE - 1;
    static constexpr size_t R1_CAP = 75000;
    static constexpr size_t MAX_V = 384;

    struct Slot {
        u64 val = 0;
        uint32_t packed = 0;  // bits 0..8: p1, 9..17: p2, 18..19: op
        uint32_t epoch = 0;
    };

    std::vector<Slot> slots;
    uint32_t cur_epoch = 1;
    i64 vl = 0;

    std::vector<i64> avail_vals;
    std::vector<i64> v_sorted;
    std::vector<i64> r1_m_cands;  // Up to 512 medium-scale R1 values for M in R1 modular jumps
    std::unordered_map<i64, uint16_t> val_to_idx;

    FastCongWorkspace() : slots(HT_SIZE) {
        avail_vals.reserve(MAX_V);
        v_sorted.reserve(MAX_V);
        r1_m_cands.reserve(512);
        val_to_idx.reserve(1024);
    }

    static inline uint32_t pack(uint16_t u, uint16_t v, uint8_t op) {
        return (static_cast<uint32_t>(u) & 511U) |
               ((static_cast<uint32_t>(v) & 511U) << 9) |
               ((static_cast<uint32_t>(op) & 3U) << 18);
    }

    static inline void unpack(uint32_t pk, uint16_t& u, uint16_t& v, uint8_t& op) {
        u = static_cast<uint16_t>(pk & 511U);
        v = static_cast<uint16_t>((pk >> 9) & 511U);
        op = static_cast<uint8_t>((pk >> 18) & 3U);
    }

    inline bool has_v(i64 x) const { return val_to_idx.find(x) != val_to_idx.end(); }

    inline bool insert_r1(i64 val, uint16_t u, uint16_t v, uint8_t op) {
        if (has_v(val)) return false;
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(val))) & HT_MASK;
        for (size_t p = 0; p < 10; ++p) {
            Slot& s = slots[(idx + p) & HT_MASK];
            if (s.epoch != cur_epoch) {
                s.val = static_cast<u64>(val);
                s.packed = pack(u, v, op);
                s.epoch = cur_epoch;
                if (val >= 256 && val <= (1LL << 32) && r1_m_cands.size() < 512) {
                    r1_m_cands.push_back(val);
                }
                return true;
            }
            if (s.val == static_cast<u64>(val)) return false;
        }
        return false;
    }

    inline bool find_r1(i64 val, uint32_t& pk_out) const {
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(val))) & HT_MASK;
        for (size_t p = 0; p < 10; ++p) {
            const Slot& s = slots[(idx + p) & HT_MASK];
            if (s.epoch != cur_epoch) return false;
            if (s.val == static_cast<u64>(val)) {
                pk_out = s.packed;
                return true;
            }
        }
        return false;
    }

    void build_from_dag(const Puzzle& p, const std::vector<DagNode>& dag,
                        const std::vector<int>* subset_ids = nullptr) {
        vl = p.value_limit;
        if (++cur_epoch == 0U) {
            std::fill(slots.begin(), slots.end(), Slot{});
            cur_epoch = 1U;
        }
        avail_vals.clear();
        v_sorted.clear();
        r1_m_cands.clear();
        val_to_idx.clear();

        auto add_node = [&](i64 v) {
            if (avail_vals.size() >= MAX_V || val_to_idx.count(v)) return;
            uint16_t id = static_cast<uint16_t>(avail_vals.size());
            avail_vals.push_back(v);
            v_sorted.push_back(v);
            val_to_idx[v] = id;
        };

        if (subset_ids) {
            for (int id : *subset_ids) {
                if (id >= 0 && id < static_cast<int>(dag.size())) {
                    add_node(static_cast<i64>(dag[static_cast<size_t>(id)].val));
                }
            }
        } else {
            for (const auto& dn : dag) add_node(static_cast<i64>(dn.val));
        }
        std::sort(v_sorted.begin(), v_sorted.end());

        size_t r1_cnt = 0;
        const size_t nv = avail_vals.size();
        for (size_t i = 0; i < nv && r1_cnt < R1_CAP; ++i) {
            i64 a = avail_vals[i], r = 0;
            if (eval_op_safe(OP_ADD, a, a, vl, r)) r1_cnt += insert_r1(r, static_cast<uint16_t>(i), static_cast<uint16_t>(i), OP_ADD);
            if (a > 1 && eval_op_safe(OP_MUL, a, a, vl, r)) r1_cnt += insert_r1(r, static_cast<uint16_t>(i), static_cast<uint16_t>(i), OP_MUL);
            if (a > 1 && eval_op_safe(OP_DIV, a, a, vl, r)) r1_cnt += insert_r1(r, static_cast<uint16_t>(i), static_cast<uint16_t>(i), OP_DIV);
            for (size_t j = i + 1; j < nv && r1_cnt < R1_CAP; ++j) {
                i64 b = avail_vals[j];
                if (eval_op_safe(OP_ADD, a, b, vl, r)) r1_cnt += insert_r1(r, static_cast<uint16_t>(i), static_cast<uint16_t>(j), OP_ADD);
                if (a > 1 && b > 1 && eval_op_safe(OP_MUL, a, b, vl, r)) r1_cnt += insert_r1(r, static_cast<uint16_t>(i), static_cast<uint16_t>(j), OP_MUL);
                if (a > b) {
                    if (eval_op_safe(OP_SUB, a, b, vl, r)) r1_cnt += insert_r1(r, static_cast<uint16_t>(i), static_cast<uint16_t>(j), OP_SUB);
                    if (b > 1 && (a % b) == 0) r1_cnt += insert_r1(a / b, static_cast<uint16_t>(i), static_cast<uint16_t>(j), OP_DIV);
                } else if (b > a) {
                    if (eval_op_safe(OP_SUB, b, a, vl, r)) r1_cnt += insert_r1(r, static_cast<uint16_t>(j), static_cast<uint16_t>(i), OP_SUB);
                    if (a > 1 && (b % a) == 0) r1_cnt += insert_r1(b / a, static_cast<uint16_t>(j), static_cast<uint16_t>(i), OP_DIV);
                }
            }
        }
    }

    void add_value_incremental(i64 v) {
        if (v < 1 || v > vl || avail_vals.size() >= MAX_V || has_v(v)) return;
        uint16_t ni = static_cast<uint16_t>(avail_vals.size());
        avail_vals.push_back(v);
        val_to_idx[v] = ni;
        v_sorted.insert(std::lower_bound(v_sorted.begin(), v_sorted.end(), v), v);

        i64 r = 0;
        if (eval_op_safe(OP_ADD, v, v, vl, r)) insert_r1(r, ni, ni, OP_ADD);
        if (v > 1 && eval_op_safe(OP_MUL, v, v, vl, r)) insert_r1(r, ni, ni, OP_MUL);
        if (v > 1 && eval_op_safe(OP_DIV, v, v, vl, r)) insert_r1(r, ni, ni, OP_DIV);
        for (uint16_t j = 0; j < ni; ++j) {
            i64 b = avail_vals[j];
            if (eval_op_safe(OP_ADD, v, b, vl, r)) insert_r1(r, ni, j, OP_ADD);
            if (v > 1 && b > 1 && eval_op_safe(OP_MUL, v, b, vl, r)) insert_r1(r, ni, j, OP_MUL);
            if (v > b) {
                if (eval_op_safe(OP_SUB, v, b, vl, r)) insert_r1(r, ni, j, OP_SUB);
                if (b > 1 && (v % b) == 0) insert_r1(v / b, ni, j, OP_DIV);
            } else if (b > v) {
                if (eval_op_safe(OP_SUB, b, v, vl, r)) insert_r1(r, j, ni, OP_SUB);
                if (v > 1 && (b % v) == 0) insert_r1(b / v, j, ni, OP_DIV);
            }
        }
    }
};

static int verify_and_compact_steps(const FastCongWorkspace& ws, i64 T,
                                    const std::vector<RepairStep>& raw,
                                    std::vector<RepairStep>& out) {
    out.clear();
    if (ws.has_v(T)) return 0;
    std::unordered_set<i64> have;
    have.reserve(raw.size() * 2 + 8);
    std::vector<RepairStep> clean;
    clean.reserve(raw.size());
    for (const auto& st : raw) {
        if (ws.has_v(st.val) || have.count(st.val)) continue;
        if ((!ws.has_v(st.p1_val) && !have.count(st.p1_val)) ||
            (!ws.has_v(st.p2_val) && !have.count(st.p2_val))) return INF_INT;
        i64 chk = 0;
        if (!eval_op_safe(st.op, st.p1_val, st.p2_val, ws.vl, chk) || chk != st.val) return INF_INT;
        clean.push_back(st);
        have.insert(st.val);
        if (st.val == T) break;
    }
    if (!have.count(T)) return INF_INT;

    // Backward slice from T
    std::unordered_set<i64> need = {T};
    std::vector<uint8_t> keep(clean.size(), 0);
    for (int i = static_cast<int>(clean.size()) - 1; i >= 0; --i) {
        if (need.count(clean[static_cast<size_t>(i)].val)) {
            keep[static_cast<size_t>(i)] = 1;
            need.insert(clean[static_cast<size_t>(i)].p1_val);
            need.insert(clean[static_cast<size_t>(i)].p2_val);
        }
    }
    for (size_t i = 0; i < clean.size(); ++i) {
        if (keep[i]) out.push_back(clean[i]);
    }
    return static_cast<int>(out.size());
}

static bool emit_ws_r1(const FastCongWorkspace& ws, i64 val, std::vector<RepairStep>& dst) {
    if (ws.has_v(val)) return true;
    uint32_t pk = 0;
    if (!ws.find_r1(val, pk)) return false;
    uint16_t u, v;
    uint8_t op;
    FastCongWorkspace::unpack(pk, u, v, op);
    dst.push_back(RepairStep{val, ws.avail_vals[u], ws.avail_vals[v], op});
    return true;
}

static bool emit_ws_le2(const FastCongWorkspace& ws, i64 val, std::vector<RepairStep>& dst) {
    if (ws.has_v(val)) return true;
    if (emit_ws_r1(ws, val, dst)) return true;
    const i64 vl = ws.vl;
    for (i64 v : ws.avail_vals) {
        uint32_t pk = 0;
        if (val > v && ws.find_r1(val - v, pk)) {
            emit_ws_r1(ws, val - v, dst);
            dst.push_back(RepairStep{val, val - v, v, OP_ADD});
            return true;
        }
        if (static_cast<i128>(val) + v <= vl && ws.find_r1(val + v, pk)) {
            emit_ws_r1(ws, val + v, dst);
            dst.push_back(RepairStep{val, val + v, v, OP_SUB});
            return true;
        }
        if (v > val && ws.find_r1(v - val, pk)) {
            emit_ws_r1(ws, v - val, dst);
            dst.push_back(RepairStep{val, v, v - val, OP_SUB});
            return true;
        }
        if (v > 1 && (val % v) == 0 && ws.find_r1(val / v, pk)) {
            emit_ws_r1(ws, val / v, dst);
            dst.push_back(RepairStep{val, val / v, v, OP_MUL});
            return true;
        }
        if (v > 1 && static_cast<i128>(val) * v <= vl && ws.find_r1(val * v, pk)) {
            emit_ws_r1(ws, val * v, dst);
            dst.push_back(RepairStep{val, val * v, v, OP_DIV});
            return true;
        }
    }
    return false;
}

// Fast 2-op / 3-op Congruence + Lightweight Beam Fallback on FastCongWorkspace
static RepairResult fast_cong_search(
    i64 T, const FastCongWorkspace& ws, int budget,
    std::chrono::steady_clock::time_point deadline) {

    RepairResult res;
    if (T < 1 || T > ws.vl || budget < 0) return res;
    if (ws.has_v(T)) {
        res.found = true;
        res.cost = 0;
        res.top_k.push_back(RepairCand{0, 0, 0ULL, {}});
        return res;
    }
    if (budget == 0) return res;

    const i64 vl = ws.vl;
    int best_c = budget + 1;
    std::vector<RepairStep> best_steps;

    auto try_raw = [&](const std::vector<RepairStep>& raw) {
        std::vector<RepairStep> clean;
        int c = verify_and_compact_steps(ws, T, raw, clean);
        if (c < best_c && c <= budget) {
            best_c = c;
            best_steps = std::move(clean);
        }
    };

    // 1-op / 2-op
    {
        std::vector<RepairStep> tmp;
        if (emit_ws_r1(ws, T, tmp)) {
            try_raw(tmp);
            if (best_c <= 1) {
                res.found = true; res.cost = best_c; res.steps = best_steps;
                res.top_k.push_back(RepairCand{best_c, 0, 0ULL, best_steps});
                return res;
            }
        }
        tmp.clear();
        if (budget >= 2 && emit_ws_le2(ws, T, tmp)) {
            try_raw(tmp);
            if (best_c <= 2) {
                res.found = true; res.cost = best_c; res.steps = best_steps;
                res.top_k.push_back(RepairCand{best_c, 0, 0ULL, best_steps});
                return res;
            }
        }
    }

    if (budget <= 2) return res;

    // 2-step lightweight backward congruence beam (fast, < 2 ms)
    struct Node {
        i64 x;
        int g;
        std::vector<RepairStep> suf;  // steps to reach T from x
    };
    std::vector<Node> cur;
    cur.push_back(Node{T, 0, {}});

    // Pre-transforms: T * d <= vl (2 <= d <= 12)
    for (i64 dv : ws.v_sorted) {
        if (dv < 2) continue;
        if (dv > 12) break;
        if (static_cast<i128>(T) * dv <= vl && 1 < best_c) {
            i64 X = T * dv;
            cur.push_back(Node{X, 1, {RepairStep{T, X, dv, OP_DIV}}});
            if (cur.size() >= 4) break;
        }
    }

    // Collect candidate divisors d in V (prefer medium-large divisors)
    std::vector<i64> divs;
    divs.reserve(ws.v_sorted.size());
    for (i64 d : ws.v_sorted) {
        if (d >= 2 && d <= (1LL << 36)) divs.push_back(d);
    }
    if (divs.size() > 96) {
        // Keep smallest 16 + largest 80
        std::vector<i64> sel;
        sel.reserve(96);
        for (size_t i = 0; i < 16; ++i) sel.push_back(divs[i]);
        for (size_t i = divs.size() - 80; i < divs.size(); ++i) sel.push_back(divs[i]);
        divs = std::move(sel);
    }

    const size_t nv = ws.avail_vals.size();
    std::unordered_map<i64, int> visited;
    visited.reserve(512);
    visited[T] = 0;

    for (int depth = 0; depth < 6 && !cur.empty() && std::chrono::steady_clock::now() < deadline; ++depth) {
        std::vector<Node> next;
        next.reserve(320);

        for (const auto& nd : cur) {
            if (nd.g + 1 >= best_c) continue;
            const i64 X = nd.x;

            // Check direct close-to-V / R1 / le2 closure
            if (nd.g + 2 < best_c) {
                std::vector<RepairStep> tmp;
                if (emit_ws_le2(ws, X, tmp)) {
                    tmp.insert(tmp.end(), nd.suf.begin(), nd.suf.end());
                    try_raw(tmp);
                }
            }

            // Fast M in R1 modular jumps (X = q * M +- r, r in V U R1 or q in V U R1)
            if (nd.g + 3 < best_c && X > 1024 && !ws.r1_m_cands.empty()) {
                for (i64 M : ws.r1_m_cands) {
                    if (M >= X) continue;
                    i64 q0 = X / M;
                    for (int dq = 0; dq <= 1; ++dq) {
                        i64 q = q0 + dq;
                        if (q < 2 || static_cast<i128>(q) * M > vl) continue;
                        i64 P = q * M;
                        i64 rem = std::abs(X - P);
                        if (rem == 0) {
                            std::vector<RepairStep> tmp;
                            if (ws.has_v(q) || emit_ws_r1(ws, q, tmp)) {
                                emit_ws_r1(ws, M, tmp);
                                tmp.push_back(RepairStep{X, q, M, OP_MUL});
                                tmp.insert(tmp.end(), nd.suf.begin(), nd.suf.end());
                                try_raw(tmp);
                            }
                            continue;
                        }
                        uint32_t pk_r = 0, pk_q = 0;
                        bool r_in_v = ws.has_v(rem);
                        bool r_in_r1 = !r_in_v && ws.find_r1(rem, pk_r);
                        bool q_in_v = ws.has_v(q);
                        bool q_in_r1 = !q_in_v && ws.find_r1(q, pk_q);
                        if ((r_in_v || r_in_r1) && (q_in_v || q_in_r1)) {
                            std::vector<RepairStep> tmp;
                            if (!q_in_v) emit_ws_r1(ws, q, tmp);
                            emit_ws_r1(ws, M, tmp);
                            tmp.push_back(RepairStep{P, q, M, OP_MUL});
                            if (!r_in_v) emit_ws_r1(ws, rem, tmp);
                            tmp.push_back(RepairStep{X, P, rem, (X > P) ? OP_ADD : OP_SUB});
                            tmp.insert(tmp.end(), nd.suf.begin(), nd.suf.end());
                            try_raw(tmp);
                        } else if (r_in_v && nd.g + 3 < best_c && q < X / 64) {
                            int ng = nd.g + 3;
                            auto it = visited.find(q);
                            if (it == visited.end() || ng < it->second) {
                                visited[q] = ng;
                                std::vector<RepairStep> ns;
                                emit_ws_r1(ws, M, ns);
                                ns.push_back(RepairStep{P, q, M, OP_MUL});
                                ns.push_back(RepairStep{X, P, rem, (X > P) ? OP_ADD : OP_SUB});
                                ns.insert(ns.end(), nd.suf.begin(), nd.suf.end());
                                next.push_back(Node{q, ng, std::move(ns)});
                            }
                        } else if (q_in_v && rem < X / 64 && nd.g + 3 < best_c) {
                            int ng = nd.g + 3;
                            auto it = visited.find(rem);
                            if (it == visited.end() || ng < it->second) {
                                visited[rem] = ng;
                                std::vector<RepairStep> ns;
                                emit_ws_r1(ws, M, ns);
                                ns.push_back(RepairStep{P, q, M, OP_MUL});
                                ns.push_back(RepairStep{X, P, rem, (X > P) ? OP_ADD : OP_SUB});
                                ns.insert(ns.end(), nd.suf.begin(), nd.suf.end());
                                next.push_back(Node{rem, ng, std::move(ns)});
                            }
                        }
                    }
                }
            }

            // 1-op exact div & additive shift by V
            for (i64 v : ws.avail_vals) {
                if (v > 1 && (X % v) == 0) {
                    i64 q = X / v;
                    int ng = nd.g + 1;
                    if (ng < best_c) {
                        auto it = visited.find(q);
                        if (it == visited.end() || ng < it->second) {
                            visited[q] = ng;
                            std::vector<RepairStep> ns = {RepairStep{X, q, v, OP_MUL}};
                            ns.insert(ns.end(), nd.suf.begin(), nd.suf.end());
                            if (ws.has_v(q)) try_raw(ns);
                            else next.push_back(Node{q, ng, std::move(ns)});
                        }
                    }
                }
            }

            // 2-op unrestricted congruence: (X +- v) / d
            if (nd.g + 2 < best_c) {
                for (i64 d : divs) {
                    if (d >= X && X > 64) continue;
                    u64 ud = static_cast<u64>(d);
                    u64 rx = static_cast<u64>(X) % ud;
                    for (size_t vi = 0; vi < nv; ++vi) {
                        i64 v = ws.avail_vals[vi];
                        u64 rv = static_cast<u64>(v) % ud;
                        if (rv == rx) {
                            // (X - v) / d or (v - X) / d
                            if (X > v) {
                                i64 q = (X - v) / d;
                                int ng = nd.g + 2;
                                if (q >= 1 && ng < best_c) {
                                    i64 P = q * d;
                                    auto emit_c = [&]() {
                                        std::vector<RepairStep> ns = {
                                            RepairStep{P, q, d, OP_MUL},
                                            RepairStep{X, P, v, OP_ADD}
                                        };
                                        ns.insert(ns.end(), nd.suf.begin(), nd.suf.end());
                                        return ns;
                                    };
                                    if (ws.has_v(q)) {
                                        try_raw(emit_c());
                                    } else if (ng + 1 < best_c) {
                                        std::vector<RepairStep> tmp;
                                        if (emit_ws_r1(ws, q, tmp)) {
                                            auto ns = emit_c();
                                            tmp.insert(tmp.end(), ns.begin(), ns.end());
                                            try_raw(tmp);
                                        }
                                        auto it = visited.find(q);
                                        if (it == visited.end() || ng < it->second) {
                                            visited[q] = ng;
                                            next.push_back(Node{q, ng, emit_c()});
                                        }
                                    }
                                }
                            } else if (v > X) {
                                i64 q = (v - X) / d;
                                int ng = nd.g + 2;
                                if (q >= 1 && ng < best_c) {
                                    i64 P = q * d;
                                    auto emit_c = [&]() {
                                        std::vector<RepairStep> ns = {
                                            RepairStep{P, q, d, OP_MUL},
                                            RepairStep{X, v, P, OP_SUB}
                                        };
                                        ns.insert(ns.end(), nd.suf.begin(), nd.suf.end());
                                        return ns;
                                    };
                                    if (ws.has_v(q)) {
                                        try_raw(emit_c());
                                    } else if (ng + 1 < best_c) {
                                        auto it = visited.find(q);
                                        if (it == visited.end() || ng < it->second) {
                                            visited[q] = ng;
                                            next.push_back(Node{q, ng, emit_c()});
                                        }
                                    }
                                }
                            }
                        }
                        if ((rx + rv) % ud == 0ULL && static_cast<i128>(X) + v <= vl) {
                            i64 P = X + v;
                            i64 q = P / d;
                            int ng = nd.g + 2;
                            if (q >= 1 && ng < best_c) {
                                auto emit_c = [&]() {
                                    std::vector<RepairStep> ns = {
                                        RepairStep{P, q, d, OP_MUL},
                                        RepairStep{X, P, v, OP_SUB}
                                    };
                                    ns.insert(ns.end(), nd.suf.begin(), nd.suf.end());
                                    return ns;
                                };
                                if (ws.has_v(q)) {
                                    try_raw(emit_c());
                                } else if (ng + 1 < best_c) {
                                    std::vector<RepairStep> tmp;
                                    if (emit_ws_r1(ws, q, tmp)) {
                                        auto ns = emit_c();
                                        tmp.insert(tmp.end(), ns.begin(), ns.end());
                                        try_raw(tmp);
                                    }
                                    auto it = visited.find(q);
                                    if (it == visited.end() || ng < it->second) {
                                        visited[q] = ng;
                                        next.push_back(Node{q, ng, emit_c()});
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (next.empty()) break;
        std::sort(next.begin(), next.end(), [](const Node& a, const Node& b) {
            int sa = bitlen64(a.x) + a.g * 5;
            int sb = bitlen64(b.x) + b.g * 5;
            if (sa != sb) return sa < sb;
            if (a.g != b.g) return a.g < b.g;
            return a.x < b.x;
        });
        if (next.size() > 36) next.resize(36);
        cur = std::move(next);
    }

    if (best_c <= budget) {
        res.found = true;
        res.cost = best_c;
        res.steps = std::move(best_steps);
        res.top_k.push_back(RepairCand{best_c, 0, 0ULL, res.steps});
    }
    return res;
}

static double quick_est_ws(i64 T, const FastCongWorkspace& ws) {
    if (ws.has_v(T)) return 0.0;
    uint32_t pk = 0;
    if (ws.find_r1(T, pk)) return 1.0;
    double best = 2.0 + static_cast<double>(bitlen64(T)) / 6.0;
    if (!ws.v_sorted.empty()) {
        auto it = std::lower_bound(ws.v_sorted.begin(), ws.v_sorted.end(), T);
        if (it != ws.v_sorted.end()) {
            i64 d = *it - T;
            double c = 1.0 + (ws.has_v(d) ? 0.0 : (ws.find_r1(d, pk) ? 1.0 : (1.5 + bitlen64(d) / 6.0)));
            if (c < best) best = c;
        }
        if (it != ws.v_sorted.begin()) {
            --it;
            i64 d = T - *it;
            double c = 1.0 + (ws.has_v(d) ? 0.0 : (ws.find_r1(d, pk) ? 1.0 : (1.5 + bitlen64(d) / 6.0)));
            if (c < best) best = c;
        }
    }
    return best;
}

// ============================================================================
// 6. Upgrade 3: Hidden GCD-of-GCDs Trunk Decoder (Bootstrap, Divisor-DP
//    Trunk Synthesizer, extract_gcd_trunks, Move 6 & Move 7 Fresh Reset)
// ============================================================================

struct BootstrapCatalog {
    static constexpr int MAX_VAL = 4096;
    std::array<int, MAX_VAL + 1> depth_of{};
    std::array<int, MAX_VAL + 1> dag_cost_of{};
    std::array<i64, MAX_VAL + 1> p1_of{};
    std::array<i64, MAX_VAL + 1> p2_of{};
    std::array<uint8_t, MAX_VAL + 1> op_of{};
    std::vector<i64> reached_vals;

    BootstrapCatalog() {
        depth_of.fill(99);
        dag_cost_of.fill(99);
        p1_of.fill(0);
        p2_of.fill(0);
        op_of.fill(OP_INPUT);
    }

    inline bool has(i64 v) const {
        return v >= 1 && v <= MAX_VAL && depth_of[static_cast<size_t>(v)] <= 4;
    }

    inline int cost_est(i64 v) const {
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
        const size_t prev_lim = (d <= 3) ? layer_prev.size() : std::min<size_t>(layer_prev.size(), 280);
        const size_t all_lim = (d <= 3) ? all_vals.size() : std::min<size_t>(all_vals.size(), 560);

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
    cat.reached_vals.clear();
    for (int v = 1; v <= static_cast<int>(cap); ++v) {
        if (cat.depth_of[static_cast<size_t>(v)] <= 4) cat.reached_vals.push_back(v);
    }
    return cat;
}

// Guaranteed valid binary/radix fallback chain for a single target on ws (using boot for 1 & 2)
static std::vector<RepairStep> build_single_binary_steps(i64 target, const FastCongWorkspace& ws,
                                                         const BootstrapCatalog& boot) {
    if (ws.has_v(target)) return {};
    std::vector<RepairStep> raw;
    if (!ws.has_v(1)) {
        if (boot.has(1)) {
            boot.extract_recipe(1, raw);
        } else if (!ws.avail_vals.empty()) {
            i64 s0 = ws.avail_vals[0];
            raw.push_back(RepairStep{1, s0, s0, OP_DIV});
        }
    }
    if (target == 1) {
        std::vector<RepairStep> clean;
        if (verify_and_compact_steps(ws, target, raw, clean) < INF_INT) return clean;
        return {};
    }
    // Try base-B Horner with best small available base or binary
    auto build_bin = [&](i64 val) -> std::vector<RepairStep> {
        std::vector<RepairStep> r = raw;
        if (val == 1) return r;
        int msb = bitlen64(val) - 1;
        i64 cur = 1;
        for (int b = msb - 1; b >= 0; --b) {
            i64 dbl = cur + cur;
            r.push_back(RepairStep{dbl, cur, cur, OP_ADD});
            cur = dbl;
            if ((val >> b) & 1LL) {
                i64 nxt = cur + 1;
                r.push_back(RepairStep{nxt, cur, 1, OP_ADD});
                cur = nxt;
            }
        }
        std::vector<RepairStep> clean;
        if (verify_and_compact_steps(ws, val, r, clean) < INF_INT) return clean;
        return {};
    };
    return build_bin(target);
}

// Minimal synthesizer for a trunk or smooth quotient on `ws` (or pure `sv` when ws only has sv):
// Uses exact BFS `boot`, `ws` V/R1/R2, exact Divisor-Lattice DP over factors of `val` (and `val +- c`),
// plus greedy prime-power synthesis!
static std::vector<RepairStep> synthesize_value_minimal(
    i64 val, const FastCongWorkspace& ws, const BootstrapCatalog& boot,
    FactorCache& fcache, bool allow_shift_c = true, bool allow_binary_fallback = false) {

    const i64 vl = ws.vl;
    if (val < 1 || val > vl) return {};
    if (ws.has_v(val)) return {};

    int best_c = INF_INT;
    std::vector<RepairStep> best_steps;

    auto try_raw = [&](const std::vector<RepairStep>& raw) {
        std::vector<RepairStep> clean;
        int c = verify_and_compact_steps(ws, val, raw, clean);
        if (c < best_c) {
            best_c = c;
            best_steps = std::move(clean);
        }
    };

    // 1. Direct ws 1-op / 2-op
    {
        std::vector<RepairStep> tmp;
        if (emit_ws_r1(ws, val, tmp)) {
            try_raw(tmp);
            if (best_c <= 1) return best_steps;
        }
        tmp.clear();
        if (emit_ws_le2(ws, val, tmp)) {
            try_raw(tmp);
            if (best_c <= 2) return best_steps;
        }
    }

    // 2. Direct boot lookup
    if (boot.has(val)) {
        std::vector<RepairStep> tmp;
        if (boot.extract_recipe(val, tmp)) {
            try_raw(tmp);
            if (best_c <= 2) return best_steps;
        }
    }

    // Helper: synthesize any exact multiplicative value `X` via Divisor-Lattice DP!
    auto synth_exact_mul = [&](i64 X, std::vector<RepairStep>& out_raw) -> int {
        out_raw.clear();
        if (X < 1 || X > vl) return INF_INT;
        if (ws.has_v(X)) return 0;
        {
            std::vector<RepairStep> tmp;
            if (emit_ws_r1(ws, X, tmp)) { out_raw = std::move(tmp); return 1; }
            if (boot.has(X) && boot.extract_recipe(X, tmp)) {
                std::vector<RepairStep> cl;
                int c = verify_and_compact_steps(ws, X, tmp, cl);
                if (c <= 2) { out_raw = std::move(cl); return c; }
            }
        }

        const auto& ent = fcache.factor_entry(static_cast<u64>(X), 1200, true);
        if (ent.factors.empty()) return INF_INT;

        std::vector<std::pair<u64, int>> pps;
        for (u64 pr : ent.factors) {
            if (!pps.empty() && pps.back().first == pr) ++pps.back().second;
            else pps.push_back({pr, 1});
        }

        // Count divisors
        u64 n_divs = 1;
        for (auto& pp : pps) {
            n_divs = std::min<u64>(10000ULL, n_divs * static_cast<u64>(pp.second + 1));
        }

        if (n_divs <= 512ULL) {
            std::vector<i64> divs = {1};
            divs.reserve(static_cast<size_t>(n_divs));
            for (auto& [pr, ex] : pps) {
                size_t cur_sz = divs.size();
                u64 pw = 1;
                for (int e = 1; e <= ex; ++e) {
                    pw *= pr;
                    for (size_t i = 0; i < cur_sz; ++i) {
                        u128 nv = static_cast<u128>(divs[i]) * pw;
                        if (nv <= static_cast<u128>(X)) divs.push_back(static_cast<i64>(nv));
                    }
                }
            }
            std::sort(divs.begin(), divs.end());
            divs.erase(std::unique(divs.begin(), divs.end()), divs.end());
            const size_t D = divs.size();

            // DP over divisor lattice:
            // dp[i] = min ops to build divs[i]; parent_a[i] >= 0 means divs[parent_a] * divs[parent_b]
            // parent_a[i] == -1 means base atom from ws/boot/r1!
            std::vector<int> dp(D, INF_INT);
            std::vector<int> pa(D, -1), pb(D, -1);
            std::vector<std::vector<RepairStep>> atom_steps(D);

            for (size_t i = 0; i < D; ++i) {
                i64 dv = divs[i];
                if (dv == 1) continue;
                if (ws.has_v(dv)) {
                    dp[i] = 0;
                    continue;
                }
                uint32_t pk = 0;
                if (ws.find_r1(dv, pk)) {
                    std::vector<RepairStep> tmp;
                    if (emit_ws_r1(ws, dv, tmp)) {
                        dp[i] = 1;
                        atom_steps[i] = std::move(tmp);
                        continue;
                    }
                }
                if (boot.has(dv)) {
                    std::vector<RepairStep> tmp, cl;
                    if (boot.extract_recipe(dv, tmp)) {
                        int c = verify_and_compact_steps(ws, dv, tmp, cl);
                        if (c < dp[i]) {
                            dp[i] = c;
                            atom_steps[i] = std::move(cl);
                        }
                    }
                }
                // Check 2-op on ws for medium divisors
                if (dp[i] > 2) {
                    std::vector<RepairStep> tmp, cl;
                    if (emit_ws_le2(ws, dv, tmp)) {
                        int c = verify_and_compact_steps(ws, dv, tmp, cl);
                        if (c < dp[i]) {
                            dp[i] = c;
                            atom_steps[i] = std::move(cl);
                        }
                    }
                }
                // Check dv +- c in boot for prime divisors > 4096 or high-cost primes
                if (dp[i] >= 4 && dv <= 2000000LL) {
                    // Check exact 2-factor or small shift if prime
                    for (i64 sh = 1; sh <= 24; ++sh) {
                        if (!ws.has_v(sh) && !boot.has(sh)) continue;
                        int sh_c = ws.has_v(sh) ? 0 : boot.cost_est(sh);
                        if (sh_c > 2) continue;
                        for (int sgn : {-1, 1}) {
                            i64 y = dv + sgn * sh;
                            if (y < 2 || y > vl) continue;
                            if (ws.has_v(y) || boot.has(y)) {
                                std::vector<RepairStep> tmp, cl;
                                if (!ws.has_v(y)) {
                                    std::vector<RepairStep> ty;
                                    if (boot.extract_recipe(y, ty)) tmp.insert(tmp.end(), ty.begin(), ty.end());
                                }
                                if (!ws.has_v(sh)) {
                                    std::vector<RepairStep> ts;
                                    if (boot.extract_recipe(sh, ts)) tmp.insert(tmp.end(), ts.begin(), ts.end());
                                }
                                tmp.push_back(RepairStep{dv, y, sh, (sgn == -1) ? OP_ADD : OP_SUB});
                                int c = verify_and_compact_steps(ws, dv, tmp, cl);
                                if (c < dp[i]) {
                                    dp[i] = c;
                                    atom_steps[i] = std::move(cl);
                                }
                            }
                        }
                    }
                }
            }

            // Bottom-up divisor multiplication DP (including squaring divs[j] * divs[j] -> cost dp[j] + 1!)
            std::unordered_map<i64, size_t> div_idx;
            div_idx.reserve(D * 2 + 8);
            for (size_t i = 0; i < D; ++i) div_idx[divs[i]] = i;

            for (size_t i = 1; i < D; ++i) {
                i64 dv = divs[i];
                for (size_t j = 1; j < i; ++j) {
                    if (dp[j] >= INF_INT) continue;
                    i64 dj = divs[j];
                    if (dj * dj > dv) break;
                    if (dv % dj != 0) continue;
                    i64 dk = dv / dj;
                    auto it = div_idx.find(dk);
                    if (it == div_idx.end()) continue;
                    size_t k = it->second;
                    if (dp[k] >= INF_INT) continue;
                    // If j == k (squaring), only pay dp[j] ONCE + 1!
                    int cand_c = (j == k) ? (dp[j] + 1) : (dp[j] + dp[k] + 1);
                    if (cand_c < dp[i]) {
                        dp[i] = cand_c;
                        pa[i] = static_cast<int>(j);
                        pb[i] = static_cast<int>(k);
                    }
                }
            }

            if (dp[D - 1] < INF_INT) {
                std::vector<uint8_t> emitted(D, 0);
                std::function<void(size_t)> emit_dp = [&](size_t idx) {
                    if (emitted[idx] || divs[idx] == 1) return;
                    emitted[idx] = 1;
                    if (pa[idx] < 0) {
                        out_raw.insert(out_raw.end(), atom_steps[idx].begin(), atom_steps[idx].end());
                    } else {
                        size_t ia = static_cast<size_t>(pa[idx]);
                        size_t ib = static_cast<size_t>(pb[idx]);
                        emit_dp(ia);
                        if (ib != ia) emit_dp(ib);
                        out_raw.push_back(RepairStep{divs[idx], divs[ia], divs[ib], OP_MUL});
                    }
                };
                emit_dp(D - 1);
                std::vector<RepairStep> cl;
                int true_c = verify_and_compact_steps(ws, X, out_raw, cl);
                if (true_c < INF_INT) {
                    out_raw = std::move(cl);
                    return true_c;
                }
            }
        }

        // Greedy factor-chain fallback (when n_divs > 512, e.g., very smooth huge number)
        {
            std::vector<i64> factors;
            for (u64 f : ent.factors) factors.push_back(static_cast<i64>(f));
            // Greedily merge pairs whose product is in ws or boot with lower cost
            bool merged = true;
            while (merged && factors.size() > 1) {
                merged = false;
                size_t bi = 0, bj = 0;
                int best_save = 0;
                for (size_t i = 0; i < factors.size(); ++i) {
                    for (size_t j = i + 1; j < factors.size(); ++j) {
                        i128 prod = static_cast<i128>(factors[i]) * factors[j];
                        if (prod > BootstrapCatalog::MAX_VAL && !ws.has_v(static_cast<i64>(prod))) continue;
                        i64 pv = static_cast<i64>(prod);
                        int ci = ws.has_v(factors[i]) ? 0 : (boot.has(factors[i]) ? boot.cost_est(factors[i]) : 8);
                        int cj = ws.has_v(factors[j]) ? 0 : (boot.has(factors[j]) ? boot.cost_est(factors[j]) : 8);
                        int cp = ws.has_v(pv) ? 0 : (boot.has(pv) ? boot.cost_est(pv) : 99);
                        int save = (ci + cj + 1) - cp;
                        if (save > best_save) {
                            best_save = save;
                            bi = i; bj = j;
                            merged = true;
                        }
                    }
                }
                if (merged) {
                    factors[bi] *= factors[bj];
                    factors.erase(factors.begin() + static_cast<ptrdiff_t>(bj));
                }
            }

            // Build each remaining factor and multiply via binary-tree / squaring
            std::vector<RepairStep> raw;
            bool ok = true;
            for (i64 f : factors) {
                if (ws.has_v(f)) continue;
                std::vector<RepairStep> tmp;
                if (emit_ws_le2(ws, f, tmp)) {
                    raw.insert(raw.end(), tmp.begin(), tmp.end());
                } else if (boot.has(f) && boot.extract_recipe(f, tmp)) {
                    raw.insert(raw.end(), tmp.begin(), tmp.end());
                } else {
                    auto bin_s = build_single_binary_steps(f, ws, boot);
                    if (bin_s.empty()) { ok = false; break; }
                    raw.insert(raw.end(), bin_s.begin(), bin_s.end());
                }
            }
            if (ok && !factors.empty()) {
                // Sort factors so duplicates can be squared!
                std::sort(factors.begin(), factors.end());
                while (factors.size() > 1) {
                    std::vector<i64> nxt;
                    size_t i = 0;
                    while (i < factors.size()) {
                        if (i + 1 < factors.size()) {
                            i64 a = factors[i], b = factors[i + 1];
                            i64 pr = a * b;
                            raw.push_back(RepairStep{pr, a, b, OP_MUL});
                            nxt.push_back(pr);
                            i += 2;
                        } else {
                            nxt.push_back(factors[i]);
                            ++i;
                        }
                    }
                    factors = std::move(nxt);
                }
                std::vector<RepairStep> cl;
                int c = verify_and_compact_steps(ws, X, raw, cl);
                if (c < INF_INT) {
                    out_raw = std::move(cl);
                    return c;
                }
            }
        }
        return INF_INT;
    };

    // 3. Exact divisor-DP on val itself
    {
        std::vector<RepairStep> tmp;
        int c = synth_exact_mul(val, tmp);
        if (c < best_c) { best_c = c; best_steps = std::move(tmp); }
    }

    // 4. Shifted smooth synthesis: val = Y +- c (c in ws.v_sorted <= 64 or boot <= 64)
    if (allow_shift_c && best_c > 4 && val > 64) {
        std::vector<i64> shifts;
        shifts.reserve(32);
        for (i64 v : ws.v_sorted) {
            if (v >= 1 && v <= 64) shifts.push_back(v);
            else if (v > 64) break;
        }
        for (i64 c = 1; c <= 32 && shifts.size() < 24; ++c) {
            if (boot.has(c) && boot.cost_est(c) <= 2 && !ws.has_v(c)) shifts.push_back(c);
        }
        std::sort(shifts.begin(), shifts.end());
        shifts.erase(std::unique(shifts.begin(), shifts.end()), shifts.end());

        for (i64 c : shifts) {
            for (int sgn : {-1, 1}) {
                i128 y128 = static_cast<i128>(val) + sgn * c;
                if (y128 < 2 || y128 > vl) continue;
                i64 Y = static_cast<i64>(y128);
                // Quick smoothness filter: only try if Y has small prime factor <= 37
                if (Y % 2 != 0 && Y % 3 != 0 && Y % 5 != 0 && Y % 7 != 0 && Y % 11 != 0) continue;
                std::vector<RepairStep> tmp;
                int cy = synth_exact_mul(Y, tmp);
                if (cy < best_c - 1) {
                    if (!ws.has_v(c) && boot.has(c)) {
                        std::vector<RepairStep> tc;
                        if (boot.extract_recipe(c, tc)) tmp.insert(tmp.end(), tc.begin(), tc.end());
                    }
                    tmp.push_back(RepairStep{val, Y, c, (sgn == -1) ? OP_ADD : OP_SUB});
                    try_raw(tmp);
                }
            }
        }
    }

    // 5. Optional guaranteed binary fallback (for Move 7 fresh constructor)
    if (allow_binary_fallback && best_c == INF_INT) {
        auto bs = build_single_binary_steps(val, ws, boot);
        if (!bs.empty()) return bs;
    }

    return (best_c < INF_INT) ? best_steps : std::vector<RepairStep>{};
}

struct GcdTrunk {
    i64 val = 0;
    int exact_cov = 0;
    int near_cov = 0;
    int total_cov = 0;
    int synth_cost = INF_INT;
    i64 parent_root = 0;   // If > 0, val % parent_root == 0 (chain G_root -> G_child)
    double score = 0.0;
    std::vector<int> covered_tidx;   // Indices into unique targets
    std::vector<RepairStep> sv_steps;
};

struct NearMulEdge {
    int from = -1;
    int to = -1;
    i64 q = 1;
    i64 e = 0;   // T_to = q * T_from + e
    double est_cost = 1e9;
};

struct GcdTrunkAnalysis {
    std::vector<i64> targets;
    std::vector<uint8_t> is_smooth_1e6;
    std::vector<GcdTrunk> trunks;
    std::vector<NearMulEdge> near_mul_edges;
    std::vector<std::vector<NearMulEdge>> in_edges;
    std::vector<std::vector<NearMulEdge>> out_edges;
    int num_trunks_cov3 = 0;
    int num_smooth_1e6 = 0;
    int num_near_mul_pairs = 0;
    bool trigger_fresh_reset = false;
};

static GcdTrunkAnalysis extract_gcd_trunks(const Puzzle& p, const BootstrapCatalog& boot,
                                           FactorCache& fcache) {
    GcdTrunkAnalysis out;
    const i64 vl = p.value_limit;

    // Unique targets not in starting_values
    {
        std::unordered_set<i64> sv_s(p.starting_values.begin(), p.starting_values.end());
        for (i64 t : p.targets) if (!sv_s.count(t)) out.targets.push_back(t);
        std::sort(out.targets.begin(), out.targets.end());
        out.targets.erase(std::unique(out.targets.begin(), out.targets.end()), out.targets.end());
    }
    const int NT = static_cast<int>(out.targets.size());
    out.is_smooth_1e6.assign(static_cast<size_t>(NT), 0);
    out.in_edges.resize(static_cast<size_t>(NT));
    out.out_edges.resize(static_cast<size_t>(NT));
    if (NT < 2) return out;

    // 1. Check <1e6-smoothness per target
    for (int i = 0; i < NT; ++i) {
        const auto& ent = fcache.factor_entry(static_cast<u64>(out.targets[static_cast<size_t>(i)]), 1000, true);
        bool sm = ent.complete && !ent.factors.empty();
        if (sm) {
            for (u64 f : ent.factors) if (f >= 1000000ULL) { sm = false; break; }
        }
        if (sm) {
            out.is_smooth_1e6[static_cast<size_t>(i)] = 1;
            ++out.num_smooth_1e6;
        }
    }

    // 2. Near-multiple pairs: T_j = q * T_i +- e (1 <= q <= 4096, |e| <= 2^20)
    static constexpr i64 MAX_NM_E = (1LL << 20);
    std::unordered_set<u64> nm_pair_seen;
    for (int i = 0; i < NT; ++i) {
        i64 Ti = out.targets[static_cast<size_t>(i)];
        for (int j = 0; j < NT; ++j) {
            if (i == j) continue;
            i64 Tj = out.targets[static_cast<size_t>(j)];
            if (Ti > Tj) continue;
            i64 q = (Tj + Ti / 2) / Ti;
            if (q >= 1 && q <= 4096 && static_cast<i128>(q) * Ti <= vl) {
                i64 e = Tj - q * Ti;
                if (std::abs(e) <= MAX_NM_E) {
                    u64 pk = (static_cast<u64>(std::min(i, j)) << 16) | static_cast<u64>(std::max(i, j));
                    if (nm_pair_seen.insert(pk).second) ++out.num_near_mul_pairs;
                    double qc = (q == 1) ? 0.0 : (boot.has(q) ? boot.cost_est(q) : bitlen64(q) / 4.0);
                    double ec = (e == 0) ? 0.0 : (boot.has(std::abs(e)) ? boot.cost_est(std::abs(e)) : bitlen64(std::abs(e)) / 4.0);
                    NearMulEdge ed{i, j, q, e, (q > 1 ? 1.0 + qc : 0.0) + (e != 0 ? 1.0 + ec : 0.0)};
                    out.near_mul_edges.push_back(ed);
                    out.out_edges[static_cast<size_t>(i)].push_back(ed);
                    out.in_edges[static_cast<size_t>(j)].push_back(ed);
                }
            }
        }
    }

    // 3. Recursive GCD-of-GCDs + Diff-GCD Extractor
    std::unordered_set<i64> cand_set;
    cand_set.reserve(512);

    // Level 1: Pairwise GCDs >= 64
    std::vector<std::pair<double, i64>> lvl1;
    std::unordered_set<i64> lvl1_seen;
    for (int i = 0; i < NT; ++i) {
        for (int j = i + 1; j < NT; ++j) {
            i64 g = fast_gcd(out.targets[static_cast<size_t>(i)], out.targets[static_cast<size_t>(j)]);
            if (g >= 64 && lvl1_seen.insert(g).second) {
                int cov = 0;
                for (int k = 0; k < NT; ++k) if (out.targets[static_cast<size_t>(k)] % g == 0) ++cov;
                lvl1.push_back({static_cast<double>(bitlen64(g)) * cov, g});
                cand_set.insert(g);
            }
        }
    }
    std::sort(lvl1.begin(), lvl1.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (lvl1.size() > 80) lvl1.resize(80);

    // Level 2: GCD-of-GCDs (gg = gcd(g_a, g_b) >= 32)
    std::vector<i64> lvl2_new;
    for (size_t a = 0; a < lvl1.size(); ++a) {
        for (size_t b = a + 1; b < lvl1.size(); ++b) {
            i64 gg = fast_gcd(lvl1[a].second, lvl1[b].second);
            if (gg >= 32 && cand_set.insert(gg).second) {
                lvl2_new.push_back(gg);
            }
        }
    }

    // Level 3: 3rd-level GCD-of-GCDs if Level 2 found new roots
    if (!lvl2_new.empty()) {
        std::sort(lvl2_new.begin(), lvl2_new.end(), std::greater<i64>());
        if (lvl2_new.size() > 40) lvl2_new.resize(40);
        for (size_t a = 0; a < lvl2_new.size(); ++a) {
            for (size_t b = a + 1; b < lvl2_new.size(); ++b) {
                i64 ggg = fast_gcd(lvl2_new[a], lvl2_new[b]);
                if (ggg >= 32) cand_set.insert(ggg);
            }
            for (size_t b = 0; b < std::min<size_t>(lvl1.size(), 30); ++b) {
                i64 ggg = fast_gcd(lvl2_new[a], lvl1[b].second);
                if (ggg >= 32) cand_set.insert(ggg);
            }
        }
    }

    // Diff-GCDs >= 64 (support >= 3)
    const int diff_lim = std::min(NT, 32);
    for (int i = 0; i < diff_lim; ++i) {
        for (int j = i + 1; j < diff_lim; ++j) {
            i64 d1 = std::abs(out.targets[static_cast<size_t>(j)] - out.targets[static_cast<size_t>(i)]);
            if (d1 < 64) continue;
            for (int k = j + 1; k < diff_lim; ++k) {
                i64 d2 = std::abs(out.targets[static_cast<size_t>(k)] - out.targets[static_cast<size_t>(i)]);
                i64 g = fast_gcd(d1, d2);
                if (g >= 64 && g <= vl) cand_set.insert(g);
            }
        }
    }

    // Build pure-sv workspace to measure minimal synthesis cost from starting_values
    FastCongWorkspace sv_ws;
    std::vector<DagNode> sv_dag;
    for (i64 s : p.starting_values) sv_dag.push_back(DagNode{static_cast<u64>(s), 0, 0, OP_INPUT});
    sv_ws.build_from_dag(p, sv_dag);

    // Evaluate all candidate trunks with bit_length >= 7 (val >= 64) and coverage >= 3
    std::vector<GcdTrunk> raw_trunks;
    raw_trunks.reserve(cand_set.size());

    for (i64 G : cand_set) {
        if (G < 64 || G > vl || bitlen64(G) < 7) continue;
        GcdTrunk tr;
        tr.val = G;
        for (int k = 0; k < NT; ++k) {
            i64 Tk = out.targets[static_cast<size_t>(k)];
            if (Tk % G == 0) {
                ++tr.exact_cov;
                tr.covered_tidx.push_back(k);
            } else if (G >= 128 && Tk > G) {
                i64 q = (Tk + G / 2) / G;
                i64 rem = std::abs(Tk - q * G);
                if (q >= 1 && rem <= 65536 && (q <= 4096 || (rem <= 2048 && q <= 1000000))) {
                    ++tr.near_cov;
                    tr.covered_tidx.push_back(k);
                }
            }
        }
        tr.total_cov = tr.exact_cov + tr.near_cov;
        if (tr.total_cov < 3) continue;

        auto steps = synthesize_value_minimal(G, sv_ws, boot, fcache, false, false);
        if (steps.empty() && !sv_ws.has_v(G)) continue;
        tr.synth_cost = static_cast<int>(steps.size());
        if (tr.synth_cost > 14) continue;
        tr.sv_steps = std::move(steps);
        tr.score = (tr.exact_cov * static_cast<double>(bitlen64(G)) +
                    0.6 * tr.near_cov * static_cast<double>(bitlen64(G))) -
                   4.0 * tr.synth_cost;
        if (tr.score > 10.0) raw_trunks.push_back(std::move(tr));
    }

    std::sort(raw_trunks.begin(), raw_trunks.end(), [](const GcdTrunk& a, const GcdTrunk& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.exact_cov != b.exact_cov) return a.exact_cov > b.exact_cov;
        return a.synth_cost < b.synth_cost;
    });

    // Detect cheap parent->child chains (G_root -> G_child) and keep top <= 8 non-redundant trunks
    for (auto& tr : raw_trunks) {
        // Check if a cheap root divides tr.val
        for (const auto& rt : raw_trunks) {
            if (rt.val < tr.val && (tr.val % rt.val) == 0 && rt.synth_cost <= tr.synth_cost) {
                tr.parent_root = rt.val;
                break;
            }
        }
        bool dup = false;
        for (const auto& kept : out.trunks) {
            if (kept.covered_tidx == tr.covered_tidx && (kept.val % tr.val != 0) && (tr.val % kept.val != 0)) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            out.trunks.push_back(std::move(tr));
            if (out.trunks.size() >= 8) break;
        }
    }

    out.num_trunks_cov3 = static_cast<int>(out.trunks.size());
    out.trigger_fresh_reset = (out.num_trunks_cov3 >= 2) ||
                              (out.num_smooth_1e6 >= 6) ||
                              (out.num_near_mul_pairs >= 5);
    return out;
}

// Helper: derive target T on incremental FastCongWorkspace using trunk G if applicable,
// minimal smooth/divisor synthesis, fast_cong_search, and optional binary fallback.
static std::vector<RepairStep> derive_target_with_trunks(
    i64 T, const std::vector<i64>& active_trunks,
    const std::vector<NearMulEdge>* in_edges, const std::vector<i64>* all_targets,
    const FastCongWorkspace& ws, const BootstrapCatalog& boot,
    FactorCache& fcache, int max_bgt, bool allow_binary,
    std::chrono::steady_clock::time_point deadline) {

    const i64 vl = ws.vl;
    if (ws.has_v(T)) return {};

    int best_c = max_bgt + 1;
    std::vector<RepairStep> best_steps;

    auto consider_raw = [&](const std::vector<RepairStep>& raw) {
        std::vector<RepairStep> cl;
        int c = verify_and_compact_steps(ws, T, raw, cl);
        if (c < best_c) {
            best_c = c;
            best_steps = std::move(cl);
        }
    };

    // 1. Direct ws 1-op / 2-op
    {
        std::vector<RepairStep> tmp;
        if (emit_ws_r1(ws, T, tmp)) {
            consider_raw(tmp);
            if (best_c <= 1) return best_steps;
        }
        tmp.clear();
        if (emit_ws_le2(ws, T, tmp)) {
            consider_raw(tmp);
            if (best_c <= 2) return best_steps;
        }
    }

    // 2. Trunk derivation: T = Q * G or T = q * G +- e for any active trunk G already in ws
    for (i64 G : active_trunks) {
        if (!ws.has_v(G) || T < G) continue;
        if (T % G == 0) {
            i64 Q = T / G;
            if (Q == 1) continue;
            auto qs = synthesize_value_minimal(Q, ws, boot, fcache, true, false);
            if (!qs.empty() || ws.has_v(Q)) {
                qs.push_back(RepairStep{T, Q, G, OP_MUL});
                consider_raw(qs);
            }
            if (best_c > 3 && std::chrono::steady_clock::now() < deadline) {
                auto qr = fast_cong_search(Q, ws, std::min(best_c - 2, 7), deadline);
                if (qr.found) {
                    qr.steps.push_back(RepairStep{T, Q, G, OP_MUL});
                    consider_raw(qr.steps);
                }
            }
        } else {
            i64 q = (T + G / 2) / G;
            if (q >= 1 && static_cast<i128>(q) * G <= vl) {
                i64 P = q * G;
                i64 e = std::abs(T - P);
                if (e > 0 && e <= 65536) {
                    std::vector<RepairStep> raw;
                    bool ok_q = (q == 1) || ws.has_v(q);
                    if (!ok_q) {
                        auto qs = synthesize_value_minimal(q, ws, boot, fcache, false, false);
                        if (!qs.empty()) { raw.insert(raw.end(), qs.begin(), qs.end()); ok_q = true; }
                    }
                    if (ok_q) {
                        if (q > 1) raw.push_back(RepairStep{P, q, G, OP_MUL});
                        bool ok_e = ws.has_v(e);
                        if (!ok_e) {
                            auto es = synthesize_value_minimal(e, ws, boot, fcache, false, false);
                            if (!es.empty()) { raw.insert(raw.end(), es.begin(), es.end()); ok_e = true; }
                        }
                        if (ok_e) {
                            raw.push_back(RepairStep{T, P, e, (T > P) ? OP_ADD : OP_SUB});
                            consider_raw(raw);
                        }
                    }
                }
            }
        }
    }

    // 3. Active near-multiple anchor edges from already-built targets
    if (in_edges && all_targets) {
        for (const auto& ed : *in_edges) {
            i64 P_src = (*all_targets)[static_cast<size_t>(ed.from)];
            if (!ws.has_v(P_src)) continue;
            std::vector<RepairStep> raw;
            i64 prod = P_src;
            bool ok = true;
            if (ed.q > 1) {
                if (static_cast<i128>(ed.q) * P_src > vl) continue;
                if (!ws.has_v(ed.q)) {
                    auto qs = synthesize_value_minimal(ed.q, ws, boot, fcache, false, false);
                    if (qs.empty()) ok = false;
                    else raw.insert(raw.end(), qs.begin(), qs.end());
                }
                if (ok) {
                    prod = ed.q * P_src;
                    raw.push_back(RepairStep{prod, ed.q, P_src, OP_MUL});
                }
            }
            if (ok && ed.e != 0) {
                i64 ae = std::abs(ed.e);
                if (!ws.has_v(ae)) {
                    auto es = synthesize_value_minimal(ae, ws, boot, fcache, false, false);
                    if (es.empty()) ok = false;
                    else raw.insert(raw.end(), es.begin(), es.end());
                }
                if (ok) {
                    raw.push_back(RepairStep{T, prod, ae, (ed.e > 0) ? OP_ADD : OP_SUB});
                }
            }
            if (ok) consider_raw(raw);
        }
    }

    // 4. Smooth / Divisor-DP direct synthesis
    {
        auto ms = synthesize_value_minimal(T, ws, boot, fcache, true, false);
        if (!ms.empty()) consider_raw(ms);
    }

    // 5. Fast congruence search on ws
    if (best_c > 3 && std::chrono::steady_clock::now() < deadline) {
        auto cr = fast_cong_search(T, ws, std::min(best_c - 1, max_bgt), deadline);
        if (cr.found) consider_raw(cr.steps);
    }

    // 6. Guaranteed valid fallback (only for Move 7 fresh constructor)
    if (allow_binary && best_steps.empty()) {
        best_c = INF_INT;
        // Try greedy multi-step division/remainder reduction on existing ws nodes (10..16 ops vs 45-op binary!)
        {
            std::vector<RepairStep> gr_raw;
            i64 cur_x = T;
            bool ok_gr = true;
            std::vector<std::tuple<i64, i64, i64, i64, bool>> chain;  // (target_x, q, d, rem, is_add)
            for (int st = 0; st < 8 && cur_x > 4096 && !ws.has_v(cur_x); ++st) {
                // Pick largest d in ws with d <= cur_x / 2
                i64 best_d = 0;
                i64 best_rem = cur_x;
                bool best_add = true;
                for (i64 d : ws.v_sorted) {
                    if (d < 4 || d > cur_x / 2) continue;
                    i64 q0 = cur_x / d;
                    i64 r0 = cur_x - q0 * d;
                    if (r0 < best_rem && (r0 == 0 || ws.has_v(r0) || boot.has(r0))) {
                        best_rem = r0; best_d = d; best_add = true;
                    }
                    if (static_cast<i128>(q0 + 1) * d <= vl) {
                        i64 r1 = (q0 + 1) * d - cur_x;
                        if (r1 < best_rem && (r1 == 0 || ws.has_v(r1) || boot.has(r1))) {
                            best_rem = r1; best_d = d; best_add = false;
                        }
                    }
                }
                if (best_d == 0) { ok_gr = false; break; }
                i64 q = best_add ? (cur_x / best_d) : (cur_x / best_d + 1);
                chain.push_back({cur_x, q, best_d, best_rem, best_add});
                cur_x = q;
            }
            if (ok_gr && !chain.empty()) {
                if (!ws.has_v(cur_x)) {
                    auto base_s = synthesize_value_minimal(cur_x, ws, boot, fcache, false, true);
                    if (base_s.empty()) ok_gr = false;
                    else gr_raw.insert(gr_raw.end(), base_s.begin(), base_s.end());
                }
                for (int i = static_cast<int>(chain.size()) - 1; i >= 0 && ok_gr; --i) {
                    auto [tx, q, d, rem, is_add] = chain[static_cast<size_t>(i)];
                    i64 P = q * d;
                    gr_raw.push_back(RepairStep{P, q, d, OP_MUL});
                    if (rem > 0) {
                        if (!ws.has_v(rem)) {
                            std::vector<RepairStep> rs;
                            if (boot.has(rem) && boot.extract_recipe(rem, rs)) {
                                gr_raw.insert(gr_raw.end(), rs.begin(), rs.end());
                            } else {
                                ok_gr = false;
                            }
                        }
                        gr_raw.push_back(RepairStep{tx, P, rem, is_add ? OP_ADD : OP_SUB});
                    }
                }
                if (ok_gr) consider_raw(gr_raw);
            }
        }
        i64 best_diff = T;
        i64 best_anchor = 0;
        for (i64 v : ws.avail_vals) {
            i64 d = std::abs(T - v);
            if (d > 0 && d < best_diff) { best_diff = d; best_anchor = v; }
        }
        auto bs = build_single_binary_steps(T, ws, boot);
        consider_raw(bs);
        if (best_anchor > 0 && best_diff < T / 2) {
            auto ds = build_single_binary_steps(best_diff, ws, boot);
            if (!ds.empty()) {
                ds.push_back(RepairStep{T, best_anchor, best_diff, (T > best_anchor) ? OP_ADD : OP_SUB});
                consider_raw(ds);
            }
        }
    }

    return best_steps;
}

// ============================================================================
// 7. ThreadContext, Move 5 (Detach-and-Flip), Move 6 (GCD-Trunk Surgery),
//    Move 7 (Trunk-First Fresh Reset), and Multi-Phase optimize_bilin_mitm
// ============================================================================

// Per-Thread Context: ONE BilinSnap (~144 MB) + FastCongWorkspace (~2 MB) + FactorCache (~2 MB)
// Across 4 OpenMP threads: ~592 MB < 620 MB RAM budget!
struct ThreadContext {
    BilinSnap snap;
    FastCongWorkspace fws;
    FactorCache fcache;
};

struct OptOutcome {
    std::vector<Instr> program;
    int old_len = 0;
    int new_len = 0;
    int peak_live = 0;
    int p0b_wins = 0;
    int p0c_wins = 0;
    int p0d_wins = 0;
    int m6_wins = 0;
    int m7_wins = 0;
    int sa_wins = 0;
    int unpin_drops = 0;
};

static int estimate_first8_ops(const Puzzle& p, const std::vector<DagNode>& dag) {
    const int n_sv = static_cast<int>(p.starting_values.size());
    std::unordered_set<u64> tset;
    for (i64 t : p.targets) tset.insert(static_cast<u64>(t));
    int seen_t = 0;
    for (int i = n_sv; i < static_cast<int>(dag.size()); ++i) {
        if (tset.count(dag[static_cast<size_t>(i)].val)) {
            ++seen_t;
            if (seen_t >= 8) return i - n_sv + 1;
        }
    }
    return static_cast<int>(dag.size()) - n_sv;
}

// Helper: combine search_bilin_mitm (using amortized snap + allowed_v) with lightweight fast_cong_search
static RepairResult combined_bilin_and_cong_search(
    i64 T, const std::vector<DagNode>& d_cur,
    const BilinSnap& snap, FastCongWorkspace& fws,
    int budget, const BilinOpts& opts,
    std::chrono::steady_clock::time_point deadline,
    bool rebuild_fws = true) {

    RepairResult best;
    if (budget < 0) return best;

    if (snap.valid && opts.enable_bilin) {
        std::array<uint8_t, BilinSnap::MAX_V> allowed{};
        snap.make_allowed_from_dag_vals(d_cur, allowed);
        best = search_bilin_mitm(T, allowed, budget, snap, opts, deadline);
    }

    if (opts.enable_cong_fallback && std::chrono::steady_clock::now() < deadline) {
        int cb = best.found ? (best.cost - 1) : budget;
        if (cb >= 0) {
            if (rebuild_fws) fws.build_from_dag(Puzzle{"", {}, {}, snap.vl, 48, {}}, d_cur);
            auto cr = fast_cong_search(T, fws, cb, deadline);
            if (cr.found && (!best.found || cr.cost < best.cost)) {
                best = std::move(cr);
            }
        }
    }
    return best;
}

// Move 5: Forward-Edge Detachment & Chronological Target-Order Inversion powered by search_bilin_mitm
static std::vector<std::vector<DagNode>> detach_and_flip_bilin_cands(
    const Puzzle& p, const std::vector<DagNode>& dag, const DagInfo& info,
    int u, int max_readers, int slack,
    const BilinSnap& snap, FastCongWorkspace& fws,
    const BilinOpts& opts, std::chrono::steady_clock::time_point deadline) {

    std::vector<std::vector<DagNode>> out_cands;
    if (u < info.n_sv || u >= info.N || !info.is_target_node[static_cast<size_t>(u)]) return out_cands;

    std::vector<DagNode> d_base;
    std::vector<i64> missing;
    drop_nodes_and_prune(dag, info, {u}, d_base, missing);
    if (missing.size() < 2) return out_cands;

    const i64 u_val = static_cast<i64>(dag[static_cast<size_t>(u)].val);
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

    fws.build_from_dag(p, d_base);
    std::vector<DagNode> d_cur = d_base;
    int used = 0;

    // Step 1: Rebuild Readers(u) FIRST on D_base (cheapest-first, using search_bilin_mitm + fast_cong)
    std::vector<i64> rem_r = readers;
    while (!rem_r.empty()) {
        if (std::chrono::steady_clock::now() >= deadline) return out_cands;
        size_t best_i = 0;
        double best_est = 1e18;
        for (size_t i = 0; i < rem_r.size(); ++i) {
            double est = quick_est_ws(rem_r[i], fws);
            if (est < best_est) { best_est = est; best_i = i; }
        }
        i64 R_t = rem_r[best_i];
        rem_r.erase(rem_r.begin() + static_cast<ptrdiff_t>(best_i));
        if (fws.has_v(R_t)) continue;

        int rem_need = static_cast<int>(rem_r.size()) + 1;
        int r_bgt = std::min(max_new - used - rem_need, 12);
        if (r_bgt < 1) return out_cands;

        const auto step_dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(160));
        auto rr = combined_bilin_and_cong_search(R_t, d_cur, snap, fws, r_bgt, opts, step_dl, false);
        if (!rr.found || used + rr.cost > max_new) return out_cands;
        if (!append_repair_to_dag(d_cur, rr.steps, p.value_limit)) return out_cands;
        used += rr.cost;
        for (const auto& st : rr.steps) fws.add_value_incremental(st.val);
    }

    // Step 2: Rebuild u LAST on NOW-FULL D_cur = D_base U Readers(u) via search_bilin_mitm!
    if (fws.has_v(u_val)) {
        auto pr = prune_and_dedup_dag(p, d_cur);
        if (!pr.empty()) out_cands.push_back(std::move(pr));
        return out_cands;
    }

    int u_bgt = std::min(max_new - used, 12);
    if (u_bgt < 1 || std::chrono::steady_clock::now() >= deadline) return out_cands;

    const auto u_dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(260));
    auto rr_u = combined_bilin_and_cong_search(u_val, d_cur, snap, fws, u_bgt, opts, u_dl, false);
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

// Move 6: Destructive GCD-Trunk Cluster Uncementing
static std::vector<DagNode> try_move6_gcd_trunk_cand(
    const Puzzle& p, const std::vector<DagNode>& dag, const DagInfo& info,
    const GcdTrunk& trunk, const GcdTrunkAnalysis& gca,
    const BootstrapCatalog& boot, const BilinSnap& snap,
    FastCongWorkspace& fws, FactorCache& fcache,
    int slack, const BilinOpts& opts,
    std::chrono::steady_clock::time_point deadline) {

    const i64 G = trunk.val;
    if (G < 64 || trunk.covered_tidx.size() < 3 || trunk.covered_tidx.size() > 14) return {};

    // Map covered targets to current DAG node indices
    std::unordered_map<i64, int> tval_to_node;
    for (int k = 0; k < info.NT; ++k) tval_to_node[info.targets[static_cast<size_t>(k)]] = info.tnode[static_cast<size_t>(k)];

    std::vector<int> drop_roots;
    std::unordered_set<i64> cg_vals;
    std::vector<i64> cg_list;
    for (int tidx : trunk.covered_tidx) {
        i64 tv = gca.targets[static_cast<size_t>(tidx)];
        auto it = tval_to_node.find(tv);
        if (it != tval_to_node.end() && it->second >= info.n_sv) {
            drop_roots.push_back(it->second);
            if (cg_vals.insert(tv).second) cg_list.push_back(tv);
        }
    }
    if (cg_list.size() < 3) return {};

    std::vector<DagNode> d_base;
    std::vector<i64> missing;
    drop_nodes_and_prune(dag, info, drop_roots, d_base, missing);

    std::vector<i64> ext_readers;
    for (i64 mv : missing) {
        if (!cg_vals.count(mv)) ext_readers.push_back(mv);
    }
    if (ext_readers.size() > 8) return {};

    const int freed = static_cast<int>(dag.size()) - static_cast<int>(d_base.size());
    if (freed < 6) return {};
    const int max_new = freed + slack;

    fws.build_from_dag(p, d_base);
    std::vector<DagNode> d_cur = d_base;
    int used = 0;

    // 1. Materialize trunk G (and optional parent_root) on d_base via cheapest of sv-synthesis / ws-minimal / bilin
    std::vector<i64> active_trunks;
    if (trunk.parent_root > 0 && trunk.parent_root < G && (G % trunk.parent_root) == 0) {
        active_trunks.push_back(trunk.parent_root);
    }
    active_trunks.push_back(G);

    for (i64 tv : active_trunks) {
        if (fws.has_v(tv)) continue;
        std::vector<RepairStep> best_s = synthesize_value_minimal(tv, fws, boot, fcache, false, false);
        if (tv == G && !trunk.sv_steps.empty()) {
            std::vector<RepairStep> cl;
            int c = verify_and_compact_steps(fws, G, trunk.sv_steps, cl);
            if (c < INF_INT && (best_s.empty() || c < static_cast<int>(best_s.size()))) {
                best_s = std::move(cl);
            }
        }
        int cur_b = best_s.empty() ? std::min(12, max_new - used) : (static_cast<int>(best_s.size()) - 1);
        if (cur_b >= 1 && std::chrono::steady_clock::now() < deadline) {
            auto br = combined_bilin_and_cong_search(tv, d_cur, snap, fws, cur_b, opts,
                                                     std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(100)),
                                                     false);
            if (br.found && (best_s.empty() || br.cost < static_cast<int>(best_s.size()))) {
                best_s = std::move(br.steps);
            }
        }
        if (best_s.empty() || used + static_cast<int>(best_s.size()) > max_new) {
            if (tv == G) return {};
            continue;
        }
        if (!append_repair_to_dag(d_cur, best_s, p.value_limit)) {
            if (tv == G) return {};
            continue;
        }
        used += static_cast<int>(best_s.size());
        for (const auto& st : best_s) fws.add_value_incremental(st.val);
    }

    // 2. Rebuild T in C_G (sorted ascending by quotient T/G so small quotients build intermediates for larger ones!)
    std::sort(cg_list.begin(), cg_list.end());
    for (size_t idx = 0; idx < cg_list.size(); ++idx) {
        if (std::chrono::steady_clock::now() >= deadline) return {};
        i64 T = cg_list[idx];
        if (fws.has_v(T)) continue;
        int rem_need = static_cast<int>(cg_list.size() - idx - 1 + ext_readers.size());
        int bgt = std::min(max_new - used - rem_need, 14);
        if (bgt < 1) return {};

        const auto sdl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(160));
        auto s_tr = derive_target_with_trunks(T, active_trunks, nullptr, nullptr, fws, boot, fcache, bgt, false, sdl);
        int cur_b = s_tr.empty() ? bgt : (static_cast<int>(s_tr.size()) - 1);
        if (cur_b >= 1 && snap.valid && opts.enable_bilin && std::chrono::steady_clock::now() < sdl) {
            std::array<uint8_t, BilinSnap::MAX_V> allowed{};
            snap.make_allowed_from_dag_vals(d_cur, allowed);
            auto br = search_bilin_mitm(T, allowed, cur_b, snap, opts, sdl);
            if (br.found && (s_tr.empty() || br.cost < static_cast<int>(s_tr.size()))) {
                s_tr = std::move(br.steps);
                cur_b = static_cast<int>(s_tr.size()) - 1;
            }
            // Also search Q = T / G via search_bilin_mitm when T % G == 0 and Q is large!
            if (cur_b >= 2 && (T % G) == 0 && T / G >= 64 && std::chrono::steady_clock::now() < sdl) {
                i64 Q = T / G;
                auto bq = search_bilin_mitm(Q, allowed, cur_b - 1, snap, opts, sdl);
                if (bq.found && bq.cost + 1 <= cur_b) {
                    bq.steps.push_back(RepairStep{T, Q, G, OP_MUL});
                    std::vector<RepairStep> cl;
                    int c = verify_and_compact_steps(fws, T, bq.steps, cl);
                    if (c < INF_INT && (s_tr.empty() || c < static_cast<int>(s_tr.size()))) {
                        s_tr = std::move(cl);
                    }
                }
            }
        }
        if (s_tr.empty() || used + static_cast<int>(s_tr.size()) > max_new) return {};
        if (!append_repair_to_dag(d_cur, s_tr, p.value_limit)) return {};
        used += static_cast<int>(s_tr.size());
        for (const auto& st : s_tr) fws.add_value_incremental(st.val);
    }

    // 3. Rebuild lightly-coupled external readers
    for (size_t idx = 0; idx < ext_readers.size(); ++idx) {
        if (std::chrono::steady_clock::now() >= deadline) return {};
        i64 R_t = ext_readers[idx];
        if (fws.has_v(R_t)) continue;
        int rem_need = static_cast<int>(ext_readers.size() - idx - 1);
        int bgt = std::min(max_new - used - rem_need, 12);
        if (bgt < 1) return {};

        const auto sdl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(140));
        auto rr = combined_bilin_and_cong_search(R_t, d_cur, snap, fws, bgt, opts, sdl, false);
        auto s_tr = derive_target_with_trunks(R_t, active_trunks, nullptr, nullptr, fws, boot, fcache,
                                              rr.found ? (rr.cost - 1) : bgt, false, sdl);
        std::vector<RepairStep> chosen = rr.found ? rr.steps : std::vector<RepairStep>{};
        if (!s_tr.empty() && (chosen.empty() || s_tr.size() < chosen.size())) chosen = std::move(s_tr);
        if (chosen.empty() || used + static_cast<int>(chosen.size()) > max_new) return {};
        if (!append_repair_to_dag(d_cur, chosen, p.value_limit)) return {};
        used += static_cast<int>(chosen.size());
        for (const auto& st : chosen) fws.add_value_incremental(st.val);
    }

    return prune_and_dedup_dag(p, d_cur);
}

// Move 7 (Phase 0F): Full Trunk-First Fresh Reset (4 diverse trajectories + 1 pass polish)
struct FreshResetResult {
    bool valid = false;
    std::vector<DagNode> dag;
    std::vector<Instr> program;
    std::vector<int> topo_order;
    int len = INF_INT;
    int peak_live = INF_INT;
    int first8 = INF_INT;
};

static FreshResetResult run_move7_fresh_reset(
    const Puzzle& p, const GcdTrunkAnalysis& gca, const BootstrapCatalog& boot,
    ThreadContext& ctx, const BilinOpts& opts, u64 rng_seed,
    std::chrono::steady_clock::time_point deadline) {

    FreshResetResult best_res;
    const int NT = static_cast<int>(gca.targets.size());
    if (NT == 0) return best_res;
    const int n_sv = static_cast<int>(p.starting_values.size());
    const i64 vl = p.value_limit;

    const auto traj_dl = std::chrono::steady_clock::now() +
                         ((deadline - std::chrono::steady_clock::now()) * 55) / 100;

    // Helper: run 1 fresh trajectory (traj_id in 0..3)
    auto run_traj = [&](int traj_id) -> std::vector<DagNode> {
        const int live_cap = (traj_id == 1) ? 45 : ((traj_id == 3) ? 46 : 0);
        std::vector<DagNode> dag;
        dag.reserve(256);
        std::unordered_map<u64, uint16_t> val_id;
        val_id.reserve(512);
        std::vector<int> active_ids;

        for (i64 s : p.starting_values) {
            uint16_t id = static_cast<uint16_t>(dag.size());
            dag.push_back(DagNode{static_cast<u64>(s), 0, 0, OP_INPUT});
            if (!val_id.count(static_cast<u64>(s))) val_id[static_cast<u64>(s)] = id;
            active_ids.push_back(id);
        }

        std::vector<uint8_t> covered(static_cast<size_t>(NT), 0);
        auto sync_covered = [&]() {
            for (int k = 0; k < NT; ++k) {
                if (!covered[static_cast<size_t>(k)] && val_id.count(static_cast<u64>(gca.targets[static_cast<size_t>(k)]))) {
                    covered[static_cast<size_t>(k)] = 1;
                }
            }
        };

        auto rebuild_fws = [&]() {
            if (live_cap > 0) ctx.fws.build_from_dag(p, dag, &active_ids);
            else ctx.fws.build_from_dag(p, dag);
        };

        std::unordered_set<i64> trunk_val_set;
        for (const auto& tr : gca.trunks) trunk_val_set.insert(tr.val);

        auto apply_steps = [&](const std::vector<RepairStep>& steps) -> bool {
            for (const auto& st : steps) {
                if (val_id.count(static_cast<u64>(st.val))) continue;
                auto it1 = val_id.find(static_cast<u64>(st.p1_val));
                auto it2 = val_id.find(static_cast<u64>(st.p2_val));
                if (it1 == val_id.end() || it2 == val_id.end()) return false;
                i64 chk = 0;
                if (!eval_op_safe(st.op, st.p1_val, st.p2_val, vl, chk) || chk != st.val) return false;
                uint16_t nid = static_cast<uint16_t>(dag.size());
                dag.push_back(DagNode{static_cast<u64>(st.val), it1->second, it2->second, st.op});
                val_id[static_cast<u64>(st.val)] = nid;
                if (live_cap > 0) {
                    active_ids.push_back(nid);
                    if (static_cast<int>(active_ids.size()) > live_cap) {
                        // Evict non-sv, non-trunk node furthest from remaining targets
                        int ev_pos = -1;
                        for (int pos = n_sv; pos < static_cast<int>(active_ids.size()) - 1; ++pos) {
                            i64 av = static_cast<i64>(dag[static_cast<size_t>(active_ids[static_cast<size_t>(pos)])].val);
                            if (trunk_val_set.count(av)) continue;
                            ev_pos = pos;
                            break;
                        }
                        if (ev_pos >= 0) active_ids.erase(active_ids.begin() + ev_pos);
                    }
                } else {
                    ctx.fws.add_value_incremental(st.val);
                }
            }
            if (live_cap > 0) rebuild_fws();
            sync_covered();
            return true;
        };

        rebuild_fws();
        std::vector<i64> active_trunks;

        // Traj 0, 1, 3: Materialize top root->child GCD trunks directly from sv FIRST!
        if ((traj_id == 0 || traj_id == 1 || traj_id == 3) && !gca.trunks.empty()) {
            const size_t max_tr = (traj_id == 0) ? 3 : 2;
            size_t added_tr = 0;
            for (const auto& tr : gca.trunks) {
                if (added_tr >= max_tr || std::chrono::steady_clock::now() >= traj_dl) break;
                if (tr.parent_root > 0 && !ctx.fws.has_v(tr.parent_root)) {
                    auto ps = synthesize_value_minimal(tr.parent_root, ctx.fws, boot, ctx.fcache, false, false);
                    if (!ps.empty() && ps.size() <= 8) {
                        if (apply_steps(ps)) active_trunks.push_back(tr.parent_root);
                    }
                }
                if (!ctx.fws.has_v(tr.val)) {
                    auto ts = synthesize_value_minimal(tr.val, ctx.fws, boot, ctx.fcache, false, false);
                    if (!ts.empty() && ts.size() <= 10) {
                        if (apply_steps(ts)) {
                            active_trunks.push_back(tr.val);
                            ++added_tr;
                        }
                    }
                } else {
                    active_trunks.push_back(tr.val);
                    ++added_tr;
                }
            }
        }

        // Precompute trunk membership for priority scoring
        std::vector<uint8_t> in_any_trunk(static_cast<size_t>(NT), 0);
        for (const auto& tr : gca.trunks) {
            for (int ti : tr.covered_tidx) in_any_trunk[static_cast<size_t>(ti)] = 1;
        }

        // Cover all remaining targets
        int rem_cnt = 0;
        for (int k = 0; k < NT; ++k) if (!covered[static_cast<size_t>(k)]) ++rem_cnt;

        while (rem_cnt > 0) {
            int chosen = -1;
            double best_sc = 1e18;
            for (int k = 0; k < NT; ++k) {
                if (covered[static_cast<size_t>(k)]) continue;
                i64 Tk = gca.targets[static_cast<size_t>(k)];
                double sc = quick_est_ws(Tk, ctx.fws);

                // Check if Tk is directly divisible by an active trunk -> huge priority!
                for (i64 G : active_trunks) {
                    if (ctx.fws.has_v(G) && Tk >= G && (Tk % G) == 0) {
                        double q_est = static_cast<double>(bitlen64(Tk / G)) / 4.5 + 1.0;
                        sc = std::min(sc, q_est) - ((traj_id == 0 || traj_id == 1) ? 35.0 : 12.0);
                    }
                }
                // Check active near-multiple parent already built!
                for (const auto& ed : gca.in_edges[static_cast<size_t>(k)]) {
                    if (ctx.fws.has_v(gca.targets[static_cast<size_t>(ed.from)])) {
                        sc = std::min(sc, ed.est_cost) - ((traj_id == 1 || traj_id == 2) ? 25.0 : 14.0);
                    }
                }
                if (gca.is_smooth_1e6[static_cast<size_t>(k)]) {
                    sc -= (traj_id == 2) ? 30.0 : ((traj_id == 0) ? 16.0 : 6.0);
                }
                if (traj_id == 3 && in_any_trunk[static_cast<size_t>(k)]) sc -= 10.0;
                // Bonus for anchor parents with uncovered children
                int out_u = 0;
                for (const auto& ed : gca.out_edges[static_cast<size_t>(k)]) {
                    if (!covered[static_cast<size_t>(ed.to)] && ed.est_cost <= 6.0) ++out_u;
                }
                sc -= out_u * 4.0;

                if (sc < best_sc) { best_sc = sc; chosen = k; }
            }
            if (chosen < 0) break;

            i64 T = gca.targets[static_cast<size_t>(chosen)];
            if (val_id.count(static_cast<u64>(T))) {
                covered[static_cast<size_t>(chosen)] = 1;
                --rem_cnt;
                continue;
            }
            const auto step_dl = std::min(traj_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(110));
            auto steps = derive_target_with_trunks(
                T, active_trunks, &gca.in_edges[static_cast<size_t>(chosen)], &gca.targets,
                ctx.fws, boot, ctx.fcache, 14, true, step_dl);
            if (steps.empty() || !apply_steps(steps)) return {};
            rem_cnt = 0;
            for (int k = 0; k < NT; ++k) if (!covered[static_cast<size_t>(k)]) ++rem_cnt;
        }

        return algebraic_rewrite_dag(p, dag);
    };

    struct CandFresh {
        std::vector<DagNode> dag;
        std::vector<Instr> prog;
        std::vector<int> topo;
        int len = INF_INT;
        int peak = INF_INT;
    };
    std::vector<CandFresh> cands;
    cands.reserve(4);

    for (int tid = 0; tid < 4 && (tid < 2 || std::chrono::steady_clock::now() < traj_dl); ++tid) {
        auto d = run_traj(tid);
        if (d.empty()) continue;
        auto sr = schedule_dag_to_48(p, d, splitmix64(rng_seed + static_cast<u64>(tid) * 97ULL), true, true);
        if (sr.valid && verify_program_exact(p, sr.program)) {
            int plen = static_cast<int>(sr.program.size());
            cands.push_back(CandFresh{std::move(d), std::move(sr.program), std::move(sr.topo_order),
                                      plen, sr.peak_live});
        }
    }
    if (cands.empty()) return best_res;

    std::sort(cands.begin(), cands.end(), [](const CandFresh& a, const CandFresh& b) {
        if (a.len != b.len) return a.len < b.len;
        return a.peak < b.peak;
    });

    // Polish top 1 (or 2 if time permits) fresh DAGs with 1 fast pass of Move 5 + PostDom + Heavy-Leaf search_bilin_mitm!
    const size_t n_pol = std::min<size_t>(cands.size(), 2);
    for (size_t ci = 0; ci < n_pol && std::chrono::steady_clock::now() < deadline; ++ci) {
        std::vector<DagNode> cur = cands[ci].dag;
        int cur_len = cands[ci].len;
        std::vector<Instr> cur_prog = cands[ci].prog;
        std::vector<int> cur_topo = cands[ci].topo;
        int cur_peak = cands[ci].peak;

        DagInfo info = analyze_dag(p, cur);
        int tb = compute_heavy_target_bitlen(p, info);
        u64 fver = 900000ULL + ci * 1000ULL;
        ctx.snap.invalidate();
        build_bilin_snap(p, cur, info, nullptr, tb, opts, fver, ctx.snap);

        auto try_commit_fresh = [&](const std::vector<DagNode>& raw_c) -> bool {
            auto pr = algebraic_rewrite_dag(p, raw_c);
            if (pr.empty() || static_cast<int>(pr.size()) - n_sv >= cur_len) return false;
            auto sr = schedule_dag_to_48(p, pr, splitmix64(rng_seed ^ fver), true, true);
            if (sr.valid && static_cast<int>(sr.program.size()) < cur_len &&
                verify_program_exact(p, sr.program)) {
                cur = std::move(pr);
                cur_len = static_cast<int>(sr.program.size());
                cur_prog = std::move(sr.program);
                cur_topo = std::move(sr.topo_order);
                cur_peak = sr.peak_live;
                ++fver;
                return true;
            }
            return false;
        };

        // 1. Heavy-Leaf search_bilin_mitm sweep on fresh DAG
        {
            std::vector<int> heavy;
            for (int k = 0; k < info.NT; ++k) if (info.excl_cost[static_cast<size_t>(k)] >= 4) heavy.push_back(k);
            std::sort(heavy.begin(), heavy.end(), [&](int a, int b) {
                return info.excl_cost[static_cast<size_t>(a)] > info.excl_cost[static_cast<size_t>(b)];
            });
            for (size_t idx = 0; idx < heavy.size() && idx < 16 && std::chrono::steady_clock::now() < deadline; ++idx) {
                int ti = heavy[idx];
                if (ti >= info.NT || info.excl_cost[static_cast<size_t>(ti)] < 4) continue;
                std::vector<DagNode> d_base;
                std::vector<i64> missing;
                drop_nodes_and_prune(cur, info, {info.tnode[static_cast<size_t>(ti)]}, d_base, missing);
                if (missing.size() != 1) continue;
                int excl = static_cast<int>(cur.size()) - static_cast<int>(d_base.size());
                if (excl < 4) continue;
                auto sdl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(150));
                auto rr = combined_bilin_and_cong_search(missing[0], d_base, ctx.snap, ctx.fws, excl - 1, opts, sdl, true);
                if (rr.found && rr.cost < excl) {
                    std::vector<DagNode> nc = d_base;
                    if (append_repair_to_dag(nc, rr.steps, vl) && try_commit_fresh(nc)) {
                        info = analyze_dag(p, cur);
                    }
                }
            }
        }

        // 2. Single PostDom Collapse pass
        if (opts.enable_dom_collapse && std::chrono::steady_clock::now() < deadline) {
            for (int tries = 0; tries < 6 && std::chrono::steady_clock::now() < deadline; ++tries) {
                int best_u = -1, best_dg = 0;
                for (int u = n_sv; u < info.N; ++u) {
                    PostDomCone c = compute_post_dom_cone(cur, info, u);
                    if (c.dom_gain >= 5 && c.dom_gain > best_dg) { best_dg = c.dom_gain; best_u = u; }
                }
                if (best_u < 0) break;
                PostDomCone cone = compute_post_dom_cone(cur, info, best_u);
                std::array<uint8_t, BilinSnap::MAX_V> allowed{};
                ctx.snap.make_allowed_from_node_ids(cur, cone.v_safe_ids, allowed);
                auto sdl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(150));
                auto rr = search_bilin_mitm(static_cast<i64>(cur[static_cast<size_t>(best_u)].val),
                                            allowed, std::min(cone.dom_gain - 1, 11), ctx.snap, opts, sdl);
                if (rr.found) {
                    auto nc = splice_single_dom_collapse(p, cur, cone, rr.steps);
                    if (!nc.empty() && try_commit_fresh(nc)) {
                        info = analyze_dag(p, cur);
                        continue;
                    }
                }
                break;
            }
        }

        // 3. Move 5 Detach-and-Flip pass (top 4 locked targets)
        if (opts.enable_detach_flip && std::chrono::steady_clock::now() < deadline) {
            std::unordered_set<i64> tried;
            for (int tries = 0; tries < 4 && std::chrono::steady_clock::now() < deadline; ++tries) {
                int best_u = -1, best_dg = 0;
                for (int k = 0; k < info.NT; ++k) {
                    int u = info.tnode[static_cast<size_t>(k)];
                    if (u < n_sv || info.excl_cost[static_cast<size_t>(k)] != 0) continue;
                    if (tried.count(static_cast<i64>(cur[static_cast<size_t>(u)].val))) continue;
                    int nr = popcount128(info.reach_mask[static_cast<size_t>(u)]) - 1;
                    if (nr < 1 || nr > 5) continue;
                    PostDomCone c = compute_post_dom_cone(cur, info, u);
                    if (c.dom_gain >= 6 && c.dom_gain > best_dg) { best_dg = c.dom_gain; best_u = u; }
                }
                if (best_u < 0) break;
                tried.insert(static_cast<i64>(cur[static_cast<size_t>(best_u)].val));
                auto sdl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(200));
                auto fl = detach_and_flip_bilin_cands(p, cur, info, best_u, 5, 0, ctx.snap, ctx.fws, opts, sdl);
                for (const auto& nc : fl) {
                    if (try_commit_fresh(nc)) { info = analyze_dag(p, cur); break; }
                }
            }
        }

        if (!best_res.valid || cur_len < best_res.len || (cur_len == best_res.len && cur_peak < best_res.peak_live)) {
            best_res.valid = true;
            best_res.dag = std::move(cur);
            best_res.program = std::move(cur_prog);
            best_res.topo_order = std::move(cur_topo);
            best_res.len = cur_len;
            best_res.peak_live = cur_peak;
            best_res.first8 = estimate_first8_ops(p, best_res.dag);
        }
    }

    ctx.snap.invalidate();
    return best_res;
}

// ============================================================================
// Upgrade 4: Multi-Phase Pipeline (optimize_bilin_mitm)
// ============================================================================

static OptOutcome optimize_bilin_mitm(const Puzzle& p, const BilinOpts& opts, ThreadContext& ctx) {
    OptOutcome res;
    res.program = p.input_program;
    res.old_len = static_cast<int>(p.input_program.size());
    res.new_len = res.old_len;

    const double tpp = std::max(0.05, opts.time_per_puzzle);
    const auto start_tp = std::chrono::steady_clock::now();

    if (!verify_program_exact(p, p.input_program)) return res;

    const u64 p_seed = splitmix64(opts.seed ^ hash_puzzle_u64(p) ^ 0x9E3779B97F4A7C15ULL);
    FastRng rng(p_seed);

    ctx.fcache.clear();
    ctx.snap.invalidate();

    std::vector<Instr> P_best = p.input_program;
    int best_len = static_cast<int>(P_best.size());

    {
        auto csed = post_cse_dce_program(p, P_best);
        if (static_cast<int>(csed.size()) < best_len && verify_program_exact(p, csed)) {
            P_best = std::move(csed);
            best_len = static_cast<int>(P_best.size());
        }
    }

    std::vector<DagNode> D_work = lift_program_to_dag(p, P_best, true);
    if (D_work.empty()) {
        res.program = std::move(P_best);
        res.new_len = best_len;
        return res;
    }

    {
        auto rw = algebraic_rewrite_dag(p, D_work);
        if (!rw.empty() && rw.size() < D_work.size()) {
            auto sr = schedule_dag_to_48(p, rw, p_seed ^ 17ULL, true);
            if (sr.valid && static_cast<int>(sr.program.size()) < best_len &&
                verify_program_exact(p, sr.program)) {
                P_best = std::move(sr.program);
                best_len = static_cast<int>(P_best.size());
                D_work = std::move(rw);
            }
        }
    }

    ScheduleResult cur_sr = schedule_dag_to_48(p, D_work, p_seed ^ 31ULL, true);
    if (cur_sr.valid && static_cast<int>(cur_sr.program.size()) < best_len &&
        verify_program_exact(p, cur_sr.program)) {
        P_best = cur_sr.program;
        best_len = static_cast<int>(P_best.size());
    }

    if (best_len <= 25 && !opts.no_skip_tiny) {
        res.program = std::move(P_best);
        res.new_len = best_len;
        res.peak_live = cur_sr.valid ? cur_sr.peak_live : 0;
        return res;
    }

    int cur_compiled_len = cur_sr.valid ? static_cast<int>(cur_sr.program.size()) : best_len;
    int cur_peak_live = cur_sr.valid ? cur_sr.peak_live : p.registers;
    std::vector<int> cur_topo_order = cur_sr.valid ? cur_sr.topo_order : std::vector<int>{};
    u64 dag_version = 1;
    u64 prof_version = 0;
    DagPressureProfile cur_prof;

    const int R = p.registers;
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int unpin_thresh = std::max(4, R - 2);

    auto ensure_pressure_profile = [&]() -> const DagPressureProfile& {
        if (prof_version != dag_version) {
            cur_prof = compute_dag_pressure_profile(p, D_work, cur_topo_order);
            prof_version = dag_version;
        }
        return cur_prof;
    };

    auto active_bp_map = [&]() -> const std::unordered_map<i64, uint8_t>* {
        if (cur_peak_live < std::max(4, R - 4)) return nullptr;
        const auto& pr = ensure_pressure_profile();
        return pr.valid ? &pr.val_bp : nullptr;
    };

    auto ensure_snap = [&](const DagInfo& info) -> const BilinSnap& {
        if (!ctx.snap.valid || ctx.snap.built_ver != dag_version) {
            int tb = compute_heavy_target_bitlen(p, info);
            build_bilin_snap(p, D_work, info, active_bp_map(), tb, opts, dag_version, ctx.snap);
        }
        return ctx.snap;
    };

    auto commit_dag = [&](const std::vector<DagNode>& raw_cand, double T_temp, bool allow_sa,
                          bool& improved_best_out, bool& spilled_worse_out,
                          bool allow_pressure_lateral = false,
                          bool force_uncement_lateral = false) -> bool {
        improved_best_out = false;
        spilled_worse_out = false;
        auto pruned = prune_and_dedup_dag(p, raw_cand);
        if (pruned.empty()) return false;

        int dag_ops = static_cast<int>(pruned.size()) - n_sv;
        int max_allowed = (allow_sa || force_uncement_lateral)
                              ? std::min(cur_compiled_len + 1, best_len + 2)
                              : cur_compiled_len;
        if (dag_ops > max_allowed) return false;

        ScheduleResult sr = schedule_dag_to_48(p, pruned, rng.next(), true);
        if (!sr.valid || !verify_program_exact(p, sr.program)) return false;

        int new_len = static_cast<int>(sr.program.size());
        if (sr.used_spill && new_len > dag_ops && new_len >= cur_compiled_len) {
            spilled_worse_out = true;
        }

        if (new_len < best_len) {
            P_best = sr.program;
            best_len = new_len;
            improved_best_out = true;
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
            D_work = std::move(pruned);
            cur_compiled_len = new_len;
            cur_peak_live = sr.peak_live;
            cur_topo_order = std::move(sr.topo_order);
            ++dag_version;

            if (improved_best_out) {
                auto rw = algebraic_rewrite_dag(p, D_work);
                if (!rw.empty() && rw.size() < D_work.size()) {
                    auto sr2 = schedule_dag_to_48(p, rw, rng.next(), true);
                    if (sr2.valid && static_cast<int>(sr2.program.size()) < best_len &&
                        verify_program_exact(p, sr2.program)) {
                        P_best = sr2.program;
                        best_len = static_cast<int>(P_best.size());
                        D_work = std::move(rw);
                        cur_compiled_len = best_len;
                        cur_peak_live = sr2.peak_live;
                        cur_topo_order = std::move(sr2.topo_order);
                        ++dag_version;
                    }
                }
            }
            return true;
        }
        return false;
    };

    // Evaluate up to 4 lowest-bp tied chains from TopKChainPool through schedule_dag_to_48
    auto eval_topk_cands = [&](const std::vector<RepairCand>& top_k,
                               const std::function<std::vector<DagNode>(const std::vector<RepairStep>&)>& build_dag_fn,
                               double T_temp, bool allow_sa, bool allow_pressure_lateral,
                               bool& improved_best_out, bool& spilled_out) -> bool {
        improved_best_out = false;
        spilled_out = false;
        const size_t try_lim = std::min<size_t>(top_k.size(), 8);
        for (size_t k = 0; k < try_lim; ++k) {
            auto cand = build_dag_fn(top_k[k].steps);
            if (cand.empty()) continue;
            bool imp = false, spw = false;
            if (commit_dag(cand, T_temp, allow_sa, imp, spw, allow_pressure_lateral)) {
                improved_best_out = imp;
                return true;
            }
            if (spw) spilled_out = true;
        }
        return false;
    };

    auto deps_of_val_in_dag = [&](const std::vector<DagNode>& d, i64 target_val) -> int {
        DagInfo di = analyze_dag(p, d);
        for (int u = 0; u < di.N; ++u) {
            if (static_cast<i64>(d[static_cast<size_t>(u)].val) == target_val) {
                return popcount128(di.reach_mask[static_cast<size_t>(u)]);
            }
        }
        return INF_INT;
    };

    // Helper: Low-Pressure allowed mask (forbids bp == 3 nodes when retrying after spill!)
    auto filter_low_pressure = [&](std::array<uint8_t, BilinSnap::MAX_V>& allowed, const BilinSnap& sn) {
        for (size_t i = 0; i < sn.v_vals.size(); ++i) {
            if (allowed[i] && sn.v_bp[i] >= 3U) allowed[i] = 0;
        }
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
            if (!prof.straddles_peak[static_cast<size_t>(u)]) continue;
            const auto& lc = prof.late_consumers[static_cast<size_t>(u)];
            if (lc.empty() || lc.size() > 2) continue;
            u128 mask = 0;
            for (int c : lc) mask |= info.reach_mask[static_cast<size_t>(c)];
            int aff = popcount128(mask);
            if (aff < 1 || aff > 3) continue;
            int pr = (lc.size() == 1 ? 100 : 40) - aff * 12 + (u >= n_sv ? 10 : 0);
            ucands.push_back(UnpinCand{pr, u, lc});
        }
        if (ucands.empty()) return false;
        std::sort(ucands.begin(), ucands.end(), [&](const UnpinCand& a, const UnpinCand& b) {
            if (a.prio != b.prio) return a.prio > b.prio;
            return prof.last_use[static_cast<size_t>(a.u)] > prof.last_use[static_cast<size_t>(b.u)];
        });

        const BilinSnap& snap = ensure_snap(info);
        const int try_lim = std::min<int>(static_cast<int>(ucands.size()), max_try_nodes);
        for (int ci = 0; ci < try_lim && std::chrono::steady_clock::now() < dl; ++ci) {
            const int u = ucands[static_cast<size_t>(ci)].u;
            const auto& lc = ucands[static_cast<size_t>(ci)].late_c;
            std::vector<DagNode> d_base;
            std::vector<i64> missing;
            drop_nodes_and_prune(D_work, info, lc, d_base, missing);
            if (missing.size() != 1) continue;
            int freed = static_cast<int>(D_work.size()) - static_cast<int>(d_base.size());
            if (freed <= 0) continue;

            std::array<uint8_t, BilinSnap::MAX_V> allowed{};
            snap.make_allowed_from_dag_vals(d_base, allowed);
            int u_vi = snap.find_v_idx(D_work[static_cast<size_t>(u)].val);
            if (u_vi >= 0) allowed[static_cast<size_t>(u_vi)] = 0;  // Forbid straddling node u!

            const int prev_peak = cur_peak_live;
            const auto sdl = std::min(dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(180));
            auto rr = search_bilin_mitm(missing[0], allowed, std::min(freed, 11), snap, opts, sdl);
            if (!rr.found || rr.cost > freed) continue;

            auto builder = [&](const std::vector<RepairStep>& st) -> std::vector<DagNode> {
                std::vector<DagNode> c = d_base;
                if (!append_repair_to_dag(c, st, p.value_limit)) return {};
                return c;
            };
            bool imp = false, spw = false;
            if (eval_topk_cands(rr.top_k, builder, 0.0, false, true, imp, spw)) {
                if (cur_peak_live < prev_peak) { ++res.unpin_drops; relieved_out = true; }
                return imp || relieved_out;
            }
        }
        return false;
    };

    // Move 1: Single-Target search_bilin_mitm (using existing amortized BilinSnap!)
    auto try_single_target_bilin = [&](int tidx, const DagInfo& info, double T_temp, bool allow_sa,
                                       std::chrono::steady_clock::time_point dl, bool lazy_snap) -> bool {
        if (tidx < 0 || tidx >= info.NT) return false;
        int excl = info.excl_cost[static_cast<size_t>(tidx)];
        if (excl <= 1) return false;

        std::vector<DagNode> d_base;
        std::vector<i64> missing;
        drop_nodes_and_prune(D_work, info, {info.tnode[static_cast<size_t>(tidx)]}, d_base, missing);
        if (missing.size() != 1) return false;
        i64 T = missing[0];

        int slack = (allow_sa && T_temp > 0.25) ? 1 : 0;
        int budget = std::min(excl - 1 + slack, 12);
        if (budget <= 0) return false;

        const BilinSnap& snap = lazy_snap && ctx.snap.valid ? ctx.snap : ensure_snap(info);
        std::array<uint8_t, BilinSnap::MAX_V> allowed{};
        snap.make_allowed_from_dag_vals(d_base, allowed);

        auto builder = [&](const std::vector<RepairStep>& st) -> std::vector<DagNode> {
            return insert_repair_eager_in_dag(d_base, st, p.value_limit, n_sv);
        };

        bool imp = false, spw = false;
        const auto full_dl = std::min(dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(380));
        auto rr = search_bilin_mitm(T, allowed, budget, snap, opts, full_dl);
        if (opts.enable_cong_fallback && (!rr.found || rr.cost > 3) && std::chrono::steady_clock::now() < full_dl) {
            ctx.fws.build_from_dag(p, d_base);
            auto cr = fast_cong_search(T, ctx.fws, rr.found ? (rr.cost - 1) : budget,
                                       std::min(full_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(40)));
            if (cr.found && (!rr.found || cr.cost < rr.cost)) rr = std::move(cr);
        }

        if (rr.found && eval_topk_cands(rr.top_k, builder, T_temp, allow_sa, false, imp, spw)) return true;
        return false;
    };

    // Move 2A: Single-Node Post-Dominator Collapse powered by search_bilin_mitm
    auto try_single_dom_bilin = [&](int u, const DagInfo& info, double T_temp, bool allow_sa,
                                    std::chrono::steady_clock::time_point dl) -> bool {
        PostDomCone cone = compute_post_dom_cone(D_work, info, u);
        if (cone.dom_gain < 3) return false;
        const i64 u_val = static_cast<i64>(D_work[static_cast<size_t>(u)].val);
        int slack = (allow_sa && T_temp > 0.25) ? 1 : 0;
        int budget = std::min(cone.dom_gain - 1 + slack, 12);
        if (budget <= 0) return false;

        const BilinSnap& snap = ensure_snap(info);
        std::array<uint8_t, BilinSnap::MAX_V> allowed{};
        snap.make_allowed_from_node_ids(D_work, cone.v_safe_ids, allowed);

        auto builder = [&](const std::vector<RepairStep>& st) -> std::vector<DagNode> {
            return splice_single_dom_collapse(p, D_work, cone, st);
        };
        bool imp = false, spw = false;
        if (cur_peak_live >= R - 1 && std::chrono::steady_clock::now() < dl) {
            std::array<uint8_t, BilinSnap::MAX_V> allowed_lp = allowed;
            filter_low_pressure(allowed_lp, snap);
            const auto lp_dl = std::min(dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(160));
            auto rr_lp = search_bilin_mitm(u_val, allowed_lp, budget, snap, opts, lp_dl);
            if (rr_lp.found && eval_topk_cands(rr_lp.top_k, builder, T_temp, allow_sa, false, imp, spw)) return true;
        }

        auto rr = search_bilin_mitm(u_val, allowed, budget, snap, opts, dl);
        if (opts.enable_cong_fallback && (!rr.found || rr.cost > 3) && std::chrono::steady_clock::now() < dl) {
            ctx.fws.build_from_dag(p, D_work, &cone.v_safe_ids);
            auto cr = fast_cong_search(u_val, ctx.fws, rr.found ? (rr.cost - 1) : budget,
                                       std::min(dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(40)));
            if (cr.found && (!rr.found || cr.cost < rr.cost)) rr = std::move(cr);
        }

        if (rr.found && eval_topk_cands(rr.top_k, builder, T_temp, allow_sa, false, imp, spw)) return true;
        return false;
    };

    // Move 2B: Pair Post-Dominator Collapse powered by search_bilin_mitm
    auto try_pair_dom_bilin = [&](int u, int v, const DagInfo& info, double T_temp, bool allow_sa,
                                  std::chrono::steady_clock::time_point dl) -> bool {
        PairPostDomCone cone = compute_pair_dom_cone(D_work, info, u, v);
        if (cone.pair_gain < 5) return false;
        int slack = (allow_sa && T_temp > 0.30) ? 1 : 0;
        const int max_tot = cone.pair_gain - 1 + slack;
        if (max_tot <= 0) return false;

        const BilinSnap& snap = ensure_snap(info);
        std::array<uint8_t, BilinSnap::MAX_V> allowed{};
        snap.make_allowed_from_node_ids(D_work, cone.v_safe_ids, allowed);

        const i64 u_val = static_cast<i64>(D_work[static_cast<size_t>(u)].val);
        const i64 v_val = static_cast<i64>(D_work[static_cast<size_t>(v)].val);

        std::vector<DagNode> best_cand;
        int best_sz = INF_INT;

        for (int ord = 0; ord < 2 && std::chrono::steady_clock::now() < dl; ++ord) {
            i64 first_val = (ord == 0) ? u_val : v_val;
            i64 second_val = (ord == 0) ? v_val : u_val;
            int b1 = std::max(1, std::min(max_tot - 1, 10));
            auto dl1 = std::min(dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(160));
            auto r1 = search_bilin_mitm(first_val, allowed, b1, snap, opts, dl1);
            if (opts.enable_cong_fallback && !r1.found) {
                ctx.fws.build_from_dag(p, D_work, &cone.v_safe_ids);
                r1 = fast_cong_search(first_val, ctx.fws, b1, dl1);
            }
            if (!r1.found || r1.cost > max_tot) continue;
            int rem = max_tot - r1.cost;
            if (rem < 0) continue;

            // Allow nodes from r1 that exist in snap + incremental fws for second_val
            std::array<uint8_t, BilinSnap::MAX_V> allowed2 = allowed;
            for (const auto& st : r1.steps) {
                int vi = snap.find_v_idx(static_cast<u64>(st.val));
                if (vi >= 0) allowed2[static_cast<size_t>(vi)] = 1;
            }
            auto dl2 = std::min(dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(160));
            auto r2 = search_bilin_mitm(second_val, allowed2, std::min(rem, 10), snap, opts, dl2);
            if (opts.enable_cong_fallback && (!r2.found || r2.cost > 2)) {
                ctx.fws.build_from_dag(p, D_work, &cone.v_safe_ids);
                for (const auto& st : r1.steps) ctx.fws.add_value_incremental(st.val);
                auto cr2 = fast_cong_search(second_val, ctx.fws, r2.found ? (r2.cost - 1) : std::min(rem, 10), dl2);
                if (cr2.found && (!r2.found || cr2.cost < r2.cost)) r2 = std::move(cr2);
            }
            if (!r2.found || r1.cost + r2.cost > max_tot) continue;

            auto cand = splice_pair_dom_collapse(p, D_work, cone, r1.steps, r2.steps);
            if (!cand.empty() && static_cast<int>(cand.size()) < best_sz) {
                best_sz = static_cast<int>(cand.size());
                best_cand = std::move(cand);
            }
        }
        if (!best_cand.empty()) {
            bool imp = false, spw = false;
            return commit_dag(best_cand, T_temp, allow_sa, imp, spw, false);
        }
        return false;
    };

    // Move 5: Locked-Target Detach-and-Flip wrapper
    auto try_move5_single = [&](int u, const DagInfo& info, int max_readers, double T_temp,
                                bool allow_sa, bool allow_lateral_uncement,
                                std::chrono::steady_clock::time_point dl) -> bool {
        if (!opts.enable_detach_flip || u < n_sv || u >= info.N || !info.is_target_node[static_cast<size_t>(u)]) {
            return false;
        }
        const int old_deps = popcount128(info.reach_mask[static_cast<size_t>(u)]);
        const i64 u_val = static_cast<i64>(D_work[static_cast<size_t>(u)].val);
        const int slack = allow_lateral_uncement ? 1 : 0;

        const BilinSnap& snap = ensure_snap(info);
        auto cands = detach_and_flip_bilin_cands(p, D_work, info, u, max_readers, slack,
                                                 snap, ctx.fws, opts, dl);
        for (const auto& cand : cands) {
            int new_deps = deps_of_val_in_dag(cand, u_val);
            bool uncemented = allow_lateral_uncement && (new_deps < old_deps);
            bool imp = false, spw = false;
            if (commit_dag(cand, T_temp, allow_sa, imp, spw, false, uncemented)) {
                return true;
            }
        }
        return false;
    };

    // Move 3: Small-Cluster Ruin (2..5 targets) + search_bilin_mitm rebuild
    auto try_cluster_ruin = [&](double T_temp, bool allow_sa,
                                std::chrono::steady_clock::time_point dl) -> bool {
        if (!opts.enable_cluster_ruin || std::chrono::steady_clock::now() >= dl) return false;
        DagInfo info = analyze_dag(p, D_work);
        if (info.NT < 2) return false;

        std::vector<int> cand_t;
        cand_t.reserve(static_cast<size_t>(info.NT));
        for (int k = 0; k < info.NT; ++k) {
            int tn = info.tnode[static_cast<size_t>(k)];
            if (tn < n_sv) continue;
            int readers = popcount128(info.reach_mask[static_cast<size_t>(tn)]);
            if (readers <= 3 && (info.excl_cost[static_cast<size_t>(k)] >= 3 || readers <= 2)) {
                cand_t.push_back(k);
            }
        }
        if (cand_t.size() < 2) return false;

        int K = rng.randint(2, std::min<int>(5, static_cast<int>(cand_t.size())));
        std::vector<int> drop_nodes;
        drop_nodes.reserve(static_cast<size_t>(K));
        for (int i = 0; i < K; ++i) {
            int j = rng.randint(i, static_cast<int>(cand_t.size()) - 1);
            std::swap(cand_t[static_cast<size_t>(i)], cand_t[static_cast<size_t>(j)]);
            drop_nodes.push_back(info.tnode[static_cast<size_t>(cand_t[static_cast<size_t>(i)])]);
        }

        std::vector<DagNode> d_base;
        std::vector<i64> missing;
        drop_nodes_and_prune(D_work, info, drop_nodes, d_base, missing);
        if (missing.size() < 2 || missing.size() > 7) return false;
        int freed = static_cast<int>(D_work.size()) - static_cast<int>(d_base.size());
        if (freed < 6) return false;

        int slack = (allow_sa && T_temp > 0.25) ? 1 : 0;
        int max_new = freed + slack;
        const BilinSnap& snap = ensure_snap(info);

        std::vector<DagNode> best_cand;
        int best_sz = INF_INT;

        for (int ord = 0; ord < 2 && std::chrono::steady_clock::now() < dl; ++ord) {
            std::vector<i64> seq = missing;
            if (ord == 0) std::sort(seq.begin(), seq.end());
            else {
                for (size_t i = 0; i + 1 < seq.size(); ++i) {
                    size_t j = static_cast<size_t>(rng.randint(static_cast<int>(i), static_cast<int>(seq.size()) - 1));
                    std::swap(seq[i], seq[j]);
                }
            }
            ctx.fws.build_from_dag(p, d_base);
            std::vector<DagNode> d_cur = d_base;
            int used = 0;
            bool ok = true;
            for (size_t idx = 0; idx < seq.size(); ++idx) {
                int rem_targets = static_cast<int>(seq.size() - idx);
                int rem_bgt = max_new - used - (rem_targets - 1);
                if (rem_bgt < 1) { ok = false; break; }
                auto sdl = std::min(dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(160));
                auto rr = combined_bilin_and_cong_search(seq[idx], d_cur, snap, ctx.fws,
                                                         std::min(rem_bgt, 11), opts, sdl, false);
                if (!rr.found || used + rr.cost > max_new) { ok = false; break; }
                if (!append_repair_to_dag(d_cur, rr.steps, p.value_limit)) { ok = false; break; }
                used += rr.cost;
                for (const auto& st : rr.steps) ctx.fws.add_value_incremental(st.val);
            }
            if (ok) {
                auto pr = prune_and_dedup_dag(p, d_cur);
                if (!pr.empty() && static_cast<int>(pr.size()) < best_sz) {
                    best_sz = static_cast<int>(pr.size());
                    best_cand = std::move(pr);
                    max_new = std::min(max_new, best_sz - static_cast<int>(d_base.size()));
                }
            }
        }
        if (!best_cand.empty()) {
            bool imp = false, spw = false;
            return commit_dag(best_cand, T_temp, allow_sa, imp, spw, false);
        }
        return false;
    };

    // Adaptive per-puzzle budget scaling: keeps 200-puzzle total <= 240s while giving
    // large/hard puzzles (best_len > 200) the full time_per_puzzle budget!
    const double eff_tpp = (best_len <= 135 && !opts.no_skip_tiny)
                               ? std::min(tpp, 3.2)
                               : ((best_len <= 185 && !opts.no_skip_tiny)
                                      ? std::min(tpp, 6.0)
                                      : ((best_len <= 220 && !opts.no_skip_tiny)
                                             ? std::min(tpp, 9.0)
                                             : tpp));
    const auto eff_hard_dl =
        start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                       std::chrono::duration<double>(eff_tpp));

    // Phase deadlines
    const auto p0b_dl = start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                       std::chrono::duration<double>(eff_tpp * 0.45));
    const auto p0c_dl = start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                       std::chrono::duration<double>(eff_tpp * 0.60));
    const auto p0d_dl = start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                       std::chrono::duration<double>(eff_tpp * 0.72));
    const auto p0f_dl = start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                       std::chrono::duration<double>(eff_tpp * 0.86));

    // ========================================================================
    // Phase 0A: Initial unpinning on saturated peak_live == 48 + Build BilinSnap ONCE!
    // ========================================================================
    {
        DagInfo info0 = analyze_dag(p, D_work);
        ensure_snap(info0);
        if (opts.enable_unpin && cur_peak_live >= R - 1 && std::chrono::steady_clock::now() < p0b_dl) {
            for (int up = 0; up < 2 && cur_peak_live >= R - 1; ++up) {
                bool rel = false;
                if (!run_move4_unpin(4, std::min(p0b_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(500)), rel) && !rel) {
                    break;
                }
            }
            if (ctx.snap.built_ver != dag_version) {
                DagInfo info1 = analyze_dag(p, D_work);
                ensure_snap(info1);
            }
        }
    }

    // ========================================================================
    // Phase 0B: Exhaustive Heavy-Leaf search_bilin_mitm Sweep (excl >= 5, or >= 4 on small/test)
    //   On peak_live >= R - 1 puzzles, FIRST run Pure Zone-A (post-peak) & Pure Zone-B (pre-peak)
    //   dedicated zero-spill BilinSnaps (400x-2000x higher zero-spill triple density!),
    //   then sweep Full V_all BilinSnap!
    // ========================================================================
    if (opts.enable_bilin && cur_peak_live >= R - 1 && std::chrono::steady_clock::now() < p0b_dl) {
        for (int zone = 0; zone < 2 && std::chrono::steady_clock::now() < p0b_dl; ++zone) {
            DagInfo info = analyze_dag(p, D_work);
            const DagPressureProfile& prof = ensure_pressure_profile();
            if (!prof.valid || prof.exact_peak_hi < prof.exact_peak_lo) break;

            std::vector<uint8_t> zmask(static_cast<size_t>(info.N), 0);
            int zcnt = 0;
            for (int u = 0; u < info.N; ++u) {
                int def_t = prof.pos_of[static_cast<size_t>(u)];
                int lu = prof.last_use[static_cast<size_t>(u)];
                int end_t = (lu >= 0) ? lu : def_t;
                bool keep = (u < n_sv) ||
                            ((zone == 0) ? (end_t >= prof.exact_peak_hi)
                                         : (def_t < prof.exact_peak_lo));
                if (keep) { zmask[static_cast<size_t>(u)] = 1; ++zcnt; }
            }
            if (zcnt < 32) continue;

            int tb = compute_heavy_target_bitlen(p, info);
            ctx.snap.invalidate();
            build_bilin_snap(p, D_work, info, active_bp_map(), tb, opts,
                             (dag_version << 4) | static_cast<u64>(zone + 1), ctx.snap, &zmask);

            std::vector<int> heavy;
            for (int k = 0; k < info.NT; ++k) {
                if (info.excl_cost[static_cast<size_t>(k)] >= 5 && info.tnode[static_cast<size_t>(k)] >= n_sv) {
                    heavy.push_back(k);
                }
            }
            std::sort(heavy.begin(), heavy.end(), [&](int a, int b) {
                if (info.excl_cost[static_cast<size_t>(a)] != info.excl_cost[static_cast<size_t>(b)]) {
                    return info.excl_cost[static_cast<size_t>(a)] > info.excl_cost[static_cast<size_t>(b)];
                }
                return info.targets[static_cast<size_t>(a)] > info.targets[static_cast<size_t>(b)];
            });

            std::unordered_set<i64> tried_z;
            for (int ti : heavy) {
                if (std::chrono::steady_clock::now() >= p0b_dl) break;
                if (ti >= info.NT || info.excl_cost[static_cast<size_t>(ti)] < 5) continue;
                i64 tv = info.targets[static_cast<size_t>(ti)];
                if (!tried_z.insert(tv).second) continue;

                std::vector<DagNode> d_base;
                std::vector<i64> missing;
                drop_nodes_and_prune(D_work, info, {info.tnode[static_cast<size_t>(ti)]}, d_base, missing);
                if (missing.size() != 1) continue;
                int excl = info.excl_cost[static_cast<size_t>(ti)];
                std::array<uint8_t, BilinSnap::MAX_V> allowed{};
                ctx.snap.make_allowed_from_dag_vals(d_base, allowed);

                const auto sdl = std::min(p0b_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(260));
                auto rr = search_bilin_mitm(missing[0], allowed, std::min(excl - 1, 12), ctx.snap, opts, sdl);
                if (rr.found) {
                    auto builder = [&](const std::vector<RepairStep>& st) -> std::vector<DagNode> {
                        return insert_repair_eager_in_dag(d_base, st, p.value_limit, n_sv);
                    };
                    bool imp = false, spw = false;
                    int best_before = best_len;
                    if (eval_topk_cands(rr.top_k, builder, 0.0, false, false, imp, spw)) {
                        if (best_len < best_before) ++res.p0b_wins;
                        info = analyze_dag(p, D_work);
                    }
                }
            }
        }
        ctx.snap.invalidate();
    }

    for (int pass = 0; pass < 2 && std::chrono::steady_clock::now() < p0b_dl; ++pass) {
        bool any_imp = false;
        DagInfo info = analyze_dag(p, D_work);
        ensure_snap(info);

        int min_excl = 5;
        int cnt5 = 0;
        for (int k = 0; k < info.NT; ++k) if (info.excl_cost[static_cast<size_t>(k)] >= 5) ++cnt5;
        if (opts.no_skip_tiny || cnt5 < 4) min_excl = 4;

        std::vector<int> heavy;
        for (int k = 0; k < info.NT; ++k) {
            if (info.excl_cost[static_cast<size_t>(k)] >= min_excl && info.tnode[static_cast<size_t>(k)] >= n_sv) {
                heavy.push_back(k);
            }
        }
        std::sort(heavy.begin(), heavy.end(), [&](int a, int b) {
            if (info.excl_cost[static_cast<size_t>(a)] != info.excl_cost[static_cast<size_t>(b)]) {
                return info.excl_cost[static_cast<size_t>(a)] > info.excl_cost[static_cast<size_t>(b)];
            }
            return info.targets[static_cast<size_t>(a)] > info.targets[static_cast<size_t>(b)];
        });

        int commits_since_snap = 0;
        std::unordered_set<i64> tried_t;
        for (int ti : heavy) {
            if (std::chrono::steady_clock::now() >= p0b_dl) break;
            if (ti >= info.NT || info.excl_cost[static_cast<size_t>(ti)] < min_excl) continue;
            i64 tv = info.targets[static_cast<size_t>(ti)];
            if (!tried_t.insert(tv).second) continue;

            if (commits_since_snap >= 4) {
                ensure_snap(info);
                commits_since_snap = 0;
            }
            const auto sdl = std::min(p0b_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(420));
            u64 ver_before = dag_version;
            int best_before = best_len;
            if (try_single_target_bilin(ti, info, 0.0, false, sdl, true)) {
                any_imp = true;
                if (best_len < best_before) ++res.p0b_wins;
                if (dag_version != ver_before) {
                    info = analyze_dag(p, D_work);
                    ++commits_since_snap;
                }
            }
        }
        if (!any_imp) break;
    }

    // ========================================================================
    // Phase 0C: Single & Pair Post-Dominator Collapse Sweep powered by search_bilin_mitm
    // ========================================================================
    if (opts.enable_dom_collapse && std::chrono::steady_clock::now() < p0c_dl) {
        for (int pass = 0; pass < 2 && std::chrono::steady_clock::now() < p0c_dl; ++pass) {
            bool any_imp = false;
            DagInfo info = analyze_dag(p, D_work);
            ensure_snap(info);
            struct DomCand { int u, dom_gain, deps; };
            std::vector<DomCand> dcands;
            const int min_dg = opts.no_skip_tiny ? 3 : 5;
            for (int u = n_sv; u < info.N; ++u) {
                PostDomCone c = compute_post_dom_cone(D_work, info, u);
                if (c.dom_gain >= min_dg) dcands.push_back(DomCand{u, c.dom_gain, c.deps});
            }
            std::sort(dcands.begin(), dcands.end(), [](const DomCand& a, const DomCand& b) {
                if (a.dom_gain != b.dom_gain) return a.dom_gain > b.dom_gain;
                if (a.deps != b.deps) return a.deps > b.deps;
                return a.u < b.u;
            });

            std::unordered_set<i64> tried_u;
            const size_t lim = std::min<size_t>(dcands.size(), 24);
            for (size_t idx = 0; idx < lim && std::chrono::steady_clock::now() < p0c_dl; ++idx) {
                int u_cur = dcands[idx].u;
                if (u_cur >= static_cast<int>(D_work.size())) continue;
                i64 uval = static_cast<i64>(D_work[static_cast<size_t>(u_cur)].val);
                if (!tried_u.insert(uval).second) continue;

                const auto sdl = std::min(p0c_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(320));
                u64 ver_before = dag_version;
                int best_before = best_len;
                if (try_single_dom_bilin(u_cur, info, 0.0, false, sdl)) {
                    any_imp = true;
                    if (best_len < best_before) ++res.p0c_wins;
                }
                if (dag_version != ver_before) break;
            }
            if (!any_imp) break;
        }

        if (opts.enable_pair_dom && std::chrono::steady_clock::now() < p0c_dl) {
            DagInfo info = analyze_dag(p, D_work);
            ensure_snap(info);
            struct NodeDom { int u, gain, deps; };
            std::vector<NodeDom> nds;
            for (int u = n_sv; u < info.N; ++u) {
                PostDomCone c = compute_post_dom_cone(D_work, info, u);
                if (c.dom_gain >= 3 || (c.deps >= 3 && u < n_sv + 70)) {
                    nds.push_back(NodeDom{u, c.dom_gain, c.deps});
                }
            }
            std::sort(nds.begin(), nds.end(), [](const NodeDom& a, const NodeDom& b) {
                if (a.deps != b.deps) return a.deps > b.deps;
                if (a.gain != b.gain) return a.gain > b.gain;
                return a.u < b.u;
            });
            if (nds.size() > 22) nds.resize(22);

            struct PairCand { int u, v, extra, pgain; };
            std::vector<PairCand> pcands;
            for (size_t i = 0; i < nds.size(); ++i) {
                for (size_t j = i + 1; j < nds.size(); ++j) {
                    auto pc = compute_pair_dom_cone(D_work, info, nds[i].u, nds[j].u);
                    if (pc.pair_gain < 7) continue;
                    int extra = pc.pair_gain - (nds[i].gain + nds[j].gain);
                    if (extra > 0 || pc.pair_gain >= 9) {
                        pcands.push_back(PairCand{nds[i].u, nds[j].u, extra, pc.pair_gain});
                    }
                }
            }
            std::sort(pcands.begin(), pcands.end(), [](const PairCand& a, const PairCand& b) {
                if (a.extra != b.extra) return a.extra > b.extra;
                return a.pgain > b.pgain;
            });
            const size_t plim = std::min<size_t>(pcands.size(), 8);
            for (size_t k = 0; k < plim && std::chrono::steady_clock::now() < p0c_dl; ++k) {
                const auto sdl = std::min(p0c_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(350));
                u64 ver_before = dag_version;
                int best_before = best_len;
                if (try_pair_dom_bilin(pcands[k].u, pcands[k].v, info, 0.0, false, sdl)) {
                    if (best_len < best_before) ++res.p0c_wins;
                }
                if (dag_version != ver_before) break;
            }
        }
    }

    // ========================================================================
    // Phase 0D: Locked-Target Detach & Flip Sweep (Move 5, dom_gain >= 6, 1..5 Readers)
    // ========================================================================
    if (opts.enable_detach_flip && std::chrono::steady_clock::now() < p0d_dl) {
        std::unordered_set<i64> tried_df_vals;
        for (int pass = 0; pass < 3 && std::chrono::steady_clock::now() < p0d_dl; ++pass) {
            bool any_changed = false;
            DagInfo info = analyze_dag(p, D_work);
            ensure_snap(info);

            struct LockCand { int u, dom_gain, n_readers; };
            std::vector<LockCand> lcands;
            const int min_dg = opts.no_skip_tiny ? 5 : 6;
            for (int k = 0; k < info.NT; ++k) {
                int u = info.tnode[static_cast<size_t>(k)];
                if (u < n_sv || info.excl_cost[static_cast<size_t>(k)] != 0) continue;
                int nr = popcount128(info.reach_mask[static_cast<size_t>(u)]) - 1;
                if (nr < 1 || nr > 5) continue;
                PostDomCone c = compute_post_dom_cone(D_work, info, u);
                if (c.dom_gain >= min_dg) lcands.push_back(LockCand{u, c.dom_gain, nr});
            }
            std::sort(lcands.begin(), lcands.end(), [](const LockCand& a, const LockCand& b) {
                bool a25 = (a.n_readers >= 2 && a.n_readers <= 5);
                bool b25 = (b.n_readers >= 2 && b.n_readers <= 5);
                if (a25 != b25) return a25 > b25;
                if (a.dom_gain != b.dom_gain) return a.dom_gain > b.dom_gain;
                if (a.n_readers != b.n_readers) return a.n_readers < b.n_readers;
                return a.u < b.u;
            });

            for (const auto& lc : lcands) {
                if (std::chrono::steady_clock::now() >= p0d_dl) break;
                if (lc.u >= static_cast<int>(D_work.size())) continue;
                i64 uval = static_cast<i64>(D_work[static_cast<size_t>(lc.u)].val);
                if (!tried_df_vals.insert(uval).second) continue;

                const auto sdl = std::min(p0d_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(550));
                u64 ver_before = dag_version;
                int best_before = best_len;
                if (try_move5_single(lc.u, info, 5, 0.0, false, true, sdl)) {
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
    }

    // ========================================================================
    // Phase 0E-0F: Hidden GCD-of-GCDs Trunk Surgery (Move 6) & Fresh Reset (Move 7)
    // ========================================================================
    BootstrapCatalog boot;
    GcdTrunkAnalysis gca;
    bool has_gca = false;
    if (opts.enable_gcd_trunks && std::chrono::steady_clock::now() < p0f_dl) {
        boot = bootstrap_small_constants(p);
        gca = extract_gcd_trunks(p, boot, ctx.fcache);
        has_gca = true;

        // Phase 0E: Move 6 Destructive GCD-Trunk Cluster Surgery on top <= 5 trunks
        if (!gca.trunks.empty()) {
            const size_t ntr = std::min<size_t>(gca.trunks.size(), 5);
            for (size_t ti = 0; ti < ntr && std::chrono::steady_clock::now() < p0f_dl; ++ti) {
                DagInfo info = analyze_dag(p, D_work);
                ensure_snap(info);
                const auto sdl = std::min(p0f_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(500));
                auto cand = try_move6_gcd_trunk_cand(p, D_work, info, gca.trunks[ti], gca, boot,
                                                     ctx.snap, ctx.fws, ctx.fcache, 0, opts, sdl);
                if (!cand.empty()) {
                    bool imp = false, spw = false;
                    if (commit_dag(cand, 0.0, false, imp, spw, false) && imp) {
                        ++res.m6_wins;
                    }
                }
            }
        }

        // Phase 0F: Move 7 Full Trunk-First Fresh Reset (triggered on strong shared/smooth/anchor structure)
        if (opts.enable_fresh_reset && gca.trigger_fresh_reset && std::chrono::steady_clock::now() < p0f_dl) {
            const int cur_first8 = estimate_first8_ops(p, D_work);
            auto f_dl = std::min(p0f_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(best_len <= 140 ? 900 : 1800));
            auto fr = run_move7_fresh_reset(p, gca, boot, ctx, opts, p_seed ^ 0x7777ULL, f_dl);
            if (fr.valid && verify_program_exact(p, fr.program)) {
                if (fr.len < best_len) {
                    P_best = fr.program;
                    best_len = fr.len;
                    D_work = std::move(fr.dag);
                    cur_compiled_len = fr.len;
                    cur_peak_live = fr.peak_live;
                    cur_topo_order = std::move(fr.topo_order);
                    ++dag_version;
                    ++res.m7_wins;
                } else if (fr.len <= best_len + 3 &&
                           (fr.peak_live < cur_peak_live || fr.first8 < cur_first8)) {
                    // Seed D_work with cleaner startup-tax / lower-peak fresh basin for Phase 1 polish!
                    D_work = std::move(fr.dag);
                    cur_compiled_len = fr.len;
                    cur_peak_live = fr.peak_live;
                    cur_topo_order = std::move(fr.topo_order);
                    ++dag_version;
                }
            }
        }
    }

    // ========================================================================
    // Phase 1: Adaptive SA / ILS Loop (Moves 1..6) with Lazy BilinSnap Rebuild
    // ========================================================================
    const int max_iters = std::max(0, opts.sa_iters);
    const double T_start = 1.2, T_end = 0.05;
    int stag = 0;
    u64 last_checked_ver = 0;
    std::unordered_set<i64> tried_m1_at_ver;
    std::unordered_set<i64> tried_m2_at_ver;
    std::unordered_set<i64> tried_m5_at_ver;

    for (int iter = 0; iter < max_iters && std::chrono::steady_clock::now() < eff_hard_dl; ++iter) {
        if (dag_version != last_checked_ver) {
            tried_m1_at_ver.clear();
            tried_m2_at_ver.clear();
            tried_m5_at_ver.clear();
            last_checked_ver = dag_version;
        }
        if (stag >= 10 && best_len <= 140) break;
        if (stag >= 16 && best_len <= 200) break;
        if (stag >= 26) break;

        double frac = static_cast<double>(iter) / std::max(1, max_iters - 1);
        double T_temp = T_start * std::pow(T_end / T_start, frac);
        if (stag > 0 && (stag % 16) == 0) T_temp = std::max(T_temp, 0.70);

        const auto move_dl = std::min(
            eff_hard_dl,
            std::chrono::steady_clock::now() + std::chrono::milliseconds(320));

        const int best_before = best_len;
        const int peak_before = cur_peak_live;
        bool moved = false;

        const double r = rng.uniform01();
        const bool pinned = (cur_peak_live >= unpin_thresh && opts.enable_unpin);
        const bool has_trunks = (has_gca && !gca.trunks.empty());

        if (pinned && r < 0.16) {
            // Move 4: Bottleneck Unpinning
            bool rel = false;
            moved = run_move4_unpin(4, move_dl, rel);
        } else if (has_trunks && r < (pinned ? 0.28 : 0.14)) {
            // Move 6: GCD-Trunk Surgery
            DagInfo info = analyze_dag(p, D_work);
            ensure_snap(info);
            size_t ti = static_cast<size_t>(rng.randint(0, static_cast<int>(gca.trunks.size()) - 1));
            auto cand = try_move6_gcd_trunk_cand(p, D_work, info, gca.trunks[ti], gca, boot,
                                                 ctx.snap, ctx.fws, ctx.fcache, 1, opts, move_dl);
            if (!cand.empty()) {
                bool imp = false, spw = false;
                moved = commit_dag(cand, T_temp, true, imp, spw, false);
                if (imp) ++res.m6_wins;
            }
        } else if (r < 0.44) {
            // Move 1: Heavy-Target search_bilin_mitm
            DagInfo info = analyze_dag(p, D_work);
            std::vector<int> cands;
            for (int k = 0; k < info.NT; ++k) {
                if (info.excl_cost[static_cast<size_t>(k)] >= 4 &&
                    info.tnode[static_cast<size_t>(k)] >= n_sv &&
                    !tried_m1_at_ver.count(info.targets[static_cast<size_t>(k)])) {
                    cands.push_back(k);
                }
            }
            if (!cands.empty()) {
                int tot_w = 0;
                for (int k : cands) tot_w += info.excl_cost[static_cast<size_t>(k)] * info.excl_cost[static_cast<size_t>(k)];
                int pick = rng.randint(0, std::max(0, tot_w - 1));
                int chosen = cands[0];
                for (int k : cands) {
                    pick -= info.excl_cost[static_cast<size_t>(k)] * info.excl_cost[static_cast<size_t>(k)];
                    if (pick < 0) { chosen = k; break; }
                }
                tried_m1_at_ver.insert(info.targets[static_cast<size_t>(chosen)]);
                moved = try_single_target_bilin(chosen, info, T_temp, true, move_dl, false);
            } else {
                moved = try_cluster_ruin(T_temp, true, move_dl);
            }
        } else if (r < 0.66 && opts.enable_dom_collapse) {
            // Move 2: Single & Pair PostDom Collapse
            DagInfo info = analyze_dag(p, D_work);
            bool do_pair = (opts.enable_pair_dom && rng.uniform01() < 0.30);
            if (!do_pair) {
                std::vector<std::pair<int, int>> cands;
                for (int u = n_sv; u < info.N; ++u) {
                    if (tried_m2_at_ver.count(static_cast<i64>(D_work[static_cast<size_t>(u)].val))) continue;
                    PostDomCone c = compute_post_dom_cone(D_work, info, u);
                    if (c.dom_gain >= 4) {
                        int w = c.dom_gain * c.dom_gain + c.deps * 4;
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
                    tried_m2_at_ver.insert(static_cast<i64>(D_work[static_cast<size_t>(chosen_u)].val));
                    moved = try_single_dom_bilin(chosen_u, info, T_temp, true, move_dl);
                } else {
                    do_pair = opts.enable_pair_dom;
                }
            }
            if (do_pair && !moved) {
                std::vector<int> pool_u;
                for (int u = n_sv; u < info.N; ++u) {
                    if (popcount128(info.reach_mask[static_cast<size_t>(u)]) >= 2 || u < n_sv + 60) {
                        pool_u.push_back(u);
                    }
                }
                if (pool_u.size() >= 2) {
                    int i1 = rng.randint(0, static_cast<int>(pool_u.size()) - 1);
                    int i2 = rng.randint(0, static_cast<int>(pool_u.size()) - 2);
                    if (i2 >= i1) ++i2;
                    moved = try_pair_dom_bilin(pool_u[static_cast<size_t>(i1)],
                                               pool_u[static_cast<size_t>(i2)], info, T_temp, true, move_dl);
                }
            }
        } else if (r < 0.86 && opts.enable_detach_flip) {
            // Move 5: Locked-Target Detach-and-Flip
            DagInfo info = analyze_dag(p, D_work);
            std::vector<std::pair<int, int>> cands;
            for (int k = 0; k < info.NT; ++k) {
                int u = info.tnode[static_cast<size_t>(k)];
                if (u < n_sv || info.excl_cost[static_cast<size_t>(k)] != 0) continue;
                if (tried_m5_at_ver.count(static_cast<i64>(D_work[static_cast<size_t>(u)].val))) continue;
                int nr = popcount128(info.reach_mask[static_cast<size_t>(u)]) - 1;
                if (nr < 1 || nr > 6) continue;
                PostDomCone c = compute_post_dom_cone(D_work, info, u);
                if (c.dom_gain >= 5) cands.push_back({u, c.dom_gain * c.dom_gain + (7 - nr) * 8});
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
                tried_m5_at_ver.insert(static_cast<i64>(D_work[static_cast<size_t>(chosen_u)].val));
                moved = try_move5_single(chosen_u, info, 6, T_temp, true, true, move_dl);
            } else {
                moved = try_cluster_ruin(T_temp, true, move_dl);
            }
        } else {
            // Move 3: Small-Cluster Ruin (2..5 targets)
            moved = try_cluster_ruin(T_temp, true, move_dl);
        }

        if (best_len < best_before) {
            ++res.sa_wins;
            stag = 0;
        } else if (cur_peak_live < peak_before) {
            stag = std::max(0, stag - 8);
        } else {
            ++stag;
            if (stag > 0 && (stag % 20) == 0 && cur_compiled_len > best_len) {
                auto best_dag = lift_program_to_dag(p, P_best, true);
                if (!best_dag.empty()) {
                    auto sr_b = schedule_dag_to_48(p, best_dag, rng.next(), true);
                    if (sr_b.valid && static_cast<int>(sr_b.program.size()) <= best_len) {
                        D_work = std::move(best_dag);
                        cur_compiled_len = static_cast<int>(sr_b.program.size());
                        cur_peak_live = sr_b.peak_live;
                        cur_topo_order = std::move(sr_b.topo_order);
                        ++dag_version;
                    }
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
    return res;
}

// ============================================================================
// 8. Minimal Strict JSONL Parser, Serializer & OpenMP Entrypoint (<= 4 Threads)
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

    BilinOpts opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--sa-iters" && i + 1 < argc) opts.sa_iters = std::atoi(argv[++i]);
        else if (arg == "--time-per-puzzle" && i + 1 < argc) opts.time_per_puzzle = std::atof(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) opts.seed = static_cast<u64>(std::strtoull(argv[++i], nullptr, 10));
        else if (arg == "--mid-cap" && i + 1 < argc) opts.mid_cap = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
        else if (arg == "--small-cap" && i + 1 < argc) opts.small_cap = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
        else if (arg == "--no-bilin") opts.enable_bilin = false;
        else if (arg == "--no-pre-div") opts.enable_pre_div = false;
        else if (arg == "--no-dom-collapse") opts.enable_dom_collapse = false;
        else if (arg == "--no-pair-dom") opts.enable_pair_dom = false;
        else if (arg == "--no-detach-flip") opts.enable_detach_flip = false;
        else if (arg == "--no-gcd-trunks") opts.enable_gcd_trunks = false;
        else if (arg == "--no-fresh-reset") opts.enable_fresh_reset = false;
        else if (arg == "--no-unpin") opts.enable_unpin = false;
        else if (arg == "--no-cluster-ruin") opts.enable_cluster_ruin = false;
        else if (arg == "--no-cong-fallback") opts.enable_cong_fallback = false;
        else if (arg == "--no-skip-tiny") opts.no_skip_tiny = true;
        else if (arg == "--debug-stats") opts.debug_stats = true;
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

#ifdef _OPENMP
    // Cap active OpenMP threads to min(omp_get_max_threads(), 4) to keep peak RAM safely < 620 MB!
    int max_t = std::min(omp_get_max_threads(), 4);
    if (N < static_cast<size_t>(max_t)) max_t = std::max(1, static_cast<int>(N));
    omp_set_num_threads(max_t);
#pragma omp parallel
    {
        ThreadContext ctx;
#pragma omp for schedule(dynamic, 1)
        for (int64_t idx = 0; idx < static_cast<int64_t>(N); ++idx) {
            results[static_cast<size_t>(idx)] =
                optimize_bilin_mitm(puzzles[static_cast<size_t>(idx)], opts, ctx);
        }
    }
#else
    ThreadContext ctx;
    for (size_t idx = 0; idx < N; ++idx) {
        results[idx] = optimize_bilin_mitm(puzzles[idx], opts, ctx);
    }
#endif

    if (opts.debug_stats) {
        int tot_saved = 0, p0b = 0, p0c = 0, p0d = 0, m6 = 0, m7 = 0, sa = 0, unp = 0;
        for (const auto& r : results) {
            tot_saved += (r.old_len - r.new_len);
            p0b += r.p0b_wins;
            p0c += r.p0c_wins;
            p0d += r.p0d_wins;
            m6 += r.m6_wins;
            m7 += r.m7_wins;
            sa += r.sa_wins;
            unp += r.unpin_drops;
        }
        std::cerr << "[bilin_mitm] saved=" << tot_saved << " p0b=" << p0b
                  << " p0c=" << p0c << " p0d=" << p0d << " m6=" << m6
                  << " m7=" << m7 << " sa=" << sa << " unpin=" << unp << "\n";
    }

    for (size_t idx = 0; idx < N; ++idx) {
        std::string out = "{\"id\":\"" + escape_json_str(puzzles[idx].id) +
                          "\",\"program\":" + serialize_program_json(results[idx].program) + "}\n";
        std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
    }
    std::cout.flush();
    return 0;
}
