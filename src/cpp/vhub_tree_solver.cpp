// Dual-Mode OpenMP-parallel C++17 Virtual-Hub Tree Engine
//   --mode fresh    : Solver #11 (cpp_vhub_tree) — 2-Level Virtual-Hub Tree Fresh Constructor
//   --mode optimize : Engine vhub_opt (cpp_vhub_opt) — Destructive Virtual-Hub Uncementer
//
// Santa 2026 - The Elf Calculator
//
// Compiled with:
//   g++ -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra src/cpp/vhub_tree_solver.cpp -o bin/vhub_tree_solver.exe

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

struct ChainStep {
    i64 val = 0;
    i64 p1_val = 0;
    i64 p2_val = 0;
    uint8_t op = 0;
};

struct VhubOpts {
    std::string mode = "fresh";
    u64 seed = 42ULL;
    double time_per_puzzle = -1.0;
    int sa_iters = 250;
    int beam_w = -1;
    int trajectories = 7;
    int r2_small_cap = 60000;
    bool test_vhubs = false;
    bool enable_prefix_wash = true;
    bool enable_gen_a = true;
    bool enable_gen_b = true;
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

static inline u64 hash_dag_u64(const std::vector<DagNode>& dag) {
    u64 h = splitmix64(static_cast<u64>(dag.size()) ^ 0x9e3779b97f4a7c15ULL);
    for (const auto& dn : dag) {
        u64 w = dn.val ^ (static_cast<u64>(dn.p1) << 1) ^ (static_cast<u64>(dn.p2) << 17) ^
                (static_cast<u64>(dn.op) << 33);
        h = splitmix64(h ^ w);
    }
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
        if (it != cache.end() &&
            (it->second.complete || static_cast<int>(it->second.tried_rho) >= rho_steps)) {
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
// 3. Post-Schedule SSA CSE + DCE, DAG Prune/Lift/Rewrite & 48-Reg Scheduler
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
                for (int r = 0; r < R; ++r) if (rdef[alias[r]]) used_phys[alias[r]] = true;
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
    const int r_acc = R - 1, r_one = R - 2, r_two = R - 3;
    int reg_of_1 = -1, reg_of_2 = -1;
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        if (p.starting_values[i] == 1) reg_of_1 = static_cast<int>(i);
        if (p.starting_values[i] == 2) reg_of_2 = static_cast<int>(i);
    }
    if (reg_of_1 == -1) {
        prog.push_back({OP_DIV, 0, 0, static_cast<uint8_t>(r_one)});
        reg_of_1 = r_one;
    }
    if (reg_of_2 == -1 && p.value_limit >= 2) {
        prog.push_back({OP_ADD, static_cast<uint8_t>(reg_of_1), static_cast<uint8_t>(reg_of_1),
                        static_cast<uint8_t>(r_two)});
        reg_of_2 = r_two;
    }
    for (i64 t : rem) {
        if (t == 1 || (t == 2 && reg_of_2 >= 0)) continue;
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
    std::vector<int> best_order, second_best_order, pull_order;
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
    pull_order = build_greedy_order(1, rng, 0.0);
    if (try_order(pull_order)) return out;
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
    for (int trial = 16; trial < 64; ++trial) {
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
        if (spill_ok && verify_program_exact(p, spill_prog)) return spill_prog;
        return {};
    };

    auto sp1 = run_spill(best_order);
    auto sp2 = (pull_order != best_order) ? run_spill(pull_order) : std::vector<Instr>{};
    bool used_pull = false;
    if (!sp2.empty() && (sp1.empty() || sp2.size() < sp1.size())) { sp1 = std::move(sp2); used_pull = true; }
    if (!sp1.empty()) {
        out.valid = true; out.program = std::move(sp1);
        out.topo_order = used_pull ? pull_order : best_order;
        out.peak_live = best_peak; out.used_spill = true;
    }
    return out;
}

static ScheduleResult schedule_dag_to_48(const Puzzle& p, const std::vector<DagNode>& raw_dag,
                                         u64 rng_seed = 42, bool already_pruned = false) {
    auto finalize = [&](ScheduleResult sr) -> ScheduleResult {
        if (!sr.valid) return sr;
        auto opt = post_cse_dce_program(p, sr.program);
        if (opt.size() < sr.program.size() && verify_program_exact(p, opt)) sr.program = std::move(opt);
        return sr;
    };
    std::vector<DagNode> dedup_owned;
    const std::vector<DagNode>* dedup_ptr = &raw_dag;
    if (!already_pruned) {
        dedup_owned = prune_and_dedup_dag(p, raw_dag);
        if (dedup_owned.empty()) return {};
        dedup_ptr = &dedup_owned;
    } else if (raw_dag.empty()) return {};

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
        if (s2.valid && (!s1.valid || s2.program.size() < s1.program.size())) return finalize(std::move(s2));
    }
    return finalize(std::move(s1));
}

// ============================================================================
// 4. Exact Tiny BFS & BootstrapCatalog (depth <= 4, values <= 4096)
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
    struct TinyState { std::vector<DagNode> dag; uint8_t mask = 0; u64 hash = 0; };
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
                    i64 cands[6]; uint8_t ops[6]; uint16_t p1s[6], p2s[6]; int nc = 0;
                    auto tp = [&](uint8_t op, int ia, int ib, i64 x, i64 y) {
                        i64 r = 0;
                        if (eval_op_safe(op, x, y, cap, r) && r <= 512 && !has[r]) {
                            cands[nc] = r; ops[nc] = op;
                            p1s[nc] = static_cast<uint16_t>(ia); p2s[nc] = static_cast<uint16_t>(ib); ++nc;
                        }
                    };
                    tp(OP_ADD, a, b, va, vb);
                    tp(OP_MUL, a, b, va, vb);
                    if (va > vb) { tp(OP_SUB, a, b, va, vb); tp(OP_DIV, a, b, va, vb); }
                    else if (vb > va) { tp(OP_SUB, b, a, vb, va); tp(OP_DIV, b, a, vb, va); }
                    else { tp(OP_DIV, a, a, va, va); }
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
    std::unordered_map<i64, std::vector<ChainStep>> key_recipes;

    BootstrapCatalog() {
        depth_of.fill(99);
        dag_cost_of.fill(99);
        p1_of.fill(0);
        p2_of.fill(0);
        op_of.fill(OP_INPUT);
    }
    bool has(i64 v) const { return v >= 1 && v <= MAX_VAL && depth_of[static_cast<size_t>(v)] <= 4; }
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
            if (v < 1 || v > MAX_VAL) return true;
            int d = depth_of[static_cast<size_t>(v)];
            if (d == 0) return true;
            if (d > 4) return false;
            if (visited.count(v)) return true;
            i64 a = p1_of[static_cast<size_t>(v)], b = p2_of[static_cast<size_t>(v)];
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
    const i64 cap = std::min<i64>(p.value_limit, BootstrapCatalog::MAX_VAL);
    std::vector<i64> all_vals, layer_prev;
    std::unordered_set<i64> sv_set;
    for (i64 s : p.starting_values) {
        if (sv_set.insert(s).second) { all_vals.push_back(s); layer_prev.push_back(s); }
        if (s >= 1 && s <= cap) {
            cat.depth_of[static_cast<size_t>(s)] = 0;
            cat.dag_cost_of[static_cast<size_t>(s)] = 0;
        }
    }
    auto pair_cost = [&](i64 a, i64 b) -> int {
        i64 seen[24], stk[24]; int nseen = 0, top = 0;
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
    auto try_rec = [&](i64 a, i64 b, uint8_t op, int new_d, std::vector<i64>& nxt) {
        i64 res = 0;
        if (!eval_op_safe(op, a, b, cap, res) || res < 1 || res > cap) return;
        int od = cat.depth_of[static_cast<size_t>(res)];
        if (od == 0 || (od < new_d && cat.dag_cost_of[static_cast<size_t>(res)] <= od)) return;
        int nc = pair_cost(a, b);
        if (od > new_d) {
            cat.depth_of[static_cast<size_t>(res)] = new_d;
            cat.dag_cost_of[static_cast<size_t>(res)] = nc;
            cat.p1_of[static_cast<size_t>(res)] = a;
            cat.p2_of[static_cast<size_t>(res)] = b;
            cat.op_of[static_cast<size_t>(res)] = op;
            nxt.push_back(res);
        } else if (od == new_d && nc < cat.dag_cost_of[static_cast<size_t>(res)]) {
            cat.dag_cost_of[static_cast<size_t>(res)] = nc;
            cat.p1_of[static_cast<size_t>(res)] = a;
            cat.p2_of[static_cast<size_t>(res)] = b;
            cat.op_of[static_cast<size_t>(res)] = op;
        }
    };
    static constexpr i64 KEY_CONSTS[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 20, 24, 32, 64, 100};
    for (int d = 1; d <= 4; ++d) {
        std::vector<i64> nxt;
        nxt.reserve(1024);
        if (d >= 3) { std::sort(layer_prev.begin(), layer_prev.end()); std::sort(all_vals.begin(), all_vals.end()); }
        size_t pl = (d <= 3) ? layer_prev.size() : std::min<size_t>(layer_prev.size(), 300);
        size_t al = (d <= 3) ? all_vals.size() : std::min<size_t>(all_vals.size(), 600);
        for (size_t i = 0; i < pl; ++i) {
            i64 a = layer_prev[i];
            try_rec(a, a, OP_ADD, d, nxt);
            try_rec(a, a, OP_MUL, d, nxt);
            try_rec(a, a, OP_DIV, d, nxt);
            for (size_t j = 0; j < al; ++j) {
                i64 b = all_vals[j];
                try_rec(a, b, OP_ADD, d, nxt);
                if (a > 1 && b > 1 && static_cast<i128>(a) * b <= cap) try_rec(a, b, OP_MUL, d, nxt);
                if (a > b) {
                    try_rec(a, b, OP_SUB, d, nxt);
                    if (b > 1 && (a % b) == 0) try_rec(a, b, OP_DIV, d, nxt);
                } else if (b > a) {
                    try_rec(b, a, OP_SUB, d, nxt);
                    if (a > 1 && (b % a) == 0) try_rec(b, a, OP_DIV, d, nxt);
                }
            }
        }
        if (d == 4) {
            for (i64 kc : KEY_CONSTS) {
                if (kc > cap || cat.depth_of[static_cast<size_t>(kc)] <= 4) continue;
                for (i64 a : all_vals) {
                    if (a < kc && cat.depth_of[static_cast<size_t>(kc - a)] <= 3) { try_rec(a, kc - a, OP_ADD, 4, nxt); break; }
                    if (a > kc && a - kc <= cap && cat.depth_of[static_cast<size_t>(a - kc)] <= 3) { try_rec(a, a - kc, OP_SUB, 4, nxt); break; }
                    if (a > 1 && (kc % a) == 0 && cat.depth_of[static_cast<size_t>(kc / a)] <= 3) { try_rec(a, kc / a, OP_MUL, 4, nxt); break; }
                    if (a > 1 && static_cast<i128>(kc) * a <= cap && cat.depth_of[static_cast<size_t>(kc * a)] <= 3) { try_rec(kc * a, a, OP_DIV, 4, nxt); break; }
                }
            }
        }
        if (nxt.empty()) break;
        all_vals.insert(all_vals.end(), nxt.begin(), nxt.end());
        layer_prev = std::move(nxt);
    }
    for (i64 kc : KEY_CONSTS) {
        if (kc <= cap && cat.depth_of[static_cast<size_t>(kc)] <= 4) {
            std::vector<ChainStep> rec;
            if (cat.extract_recipe(kc, rec)) cat.key_recipes[kc] = std::move(rec);
        }
    }
    return cat;
}

// ============================================================================
// 5. VhubWorkspace: R1 + VModIndex + Compact R2SmallTable (< 12 MB/thread)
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
    static constexpr size_t FILTER_WORDS = 32;
    bool valid = false;
    u64 built_sig = 0;
    size_t v_count = 0;
    std::vector<uint16_t> div_aidx;
    std::vector<i64> div_vals;
    std::vector<int> div_fanout;
    std::vector<uint32_t> div_off;
    std::vector<uint64_t> entries;
    std::vector<uint64_t> filters;

    inline void invalidate() { valid = false; built_sig = 0; }
    inline bool may_have_rem(size_t di, uint32_t rem) const {
        const uint64_t* bf = filters.data() + di * FILTER_WORDS;
        if (div_vals[di] <= 2048) return ((bf[rem >> 6] >> (rem & 63U)) & 1ULL) != 0ULL;
        uint32_t h1 = (rem * 2654435761U) >> 21;
        uint32_t h2 = ((rem ^ (rem >> 11)) * 2246822519U) >> 21;
        return (((bf[h1 >> 6] >> (h1 & 63U)) & 1ULL) & ((bf[h2 >> 6] >> (h2 & 63U)) & 1ULL)) != 0ULL;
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
            if (*mid < key) { lo = mid + 1; len -= half + 1; }
            else len = half;
        }
        while (lo < end && (*lo >> 16) == static_cast<uint64_t>(rem)) {
            fn(static_cast<uint16_t>(*lo & 0xFFFFU));
            ++lo;
        }
    }
    void build(const std::vector<i64>& avail_vals, const std::vector<int>& avail_fanout, u64 sig) {
        if (valid && built_sig == sig) return;
        div_aidx.clear(); div_vals.clear(); div_fanout.clear(); div_off.clear(); entries.clear(); filters.clear();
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
                if (exact_bs) bf[rem >> 6] |= (1ULL << (rem & 63U));
                else {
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

// Compact R2SmallTable: stores R1 op V_avail values in [2 .. 2^22] (plus stratified up to 2^28 for 52+ bit)
// Supports exact O(1) lookup and exact 2-op ChainStep reconstruction!
struct R2SmallTable {
    static constexpr size_t HT_SIZE = 524288;  // 524k * 8B = 4 MB / thread
    static constexpr size_t HT_MASK = HT_SIZE - 1;
    struct Rec {
        i64 val = 0;
        i64 r1_val = 0;
        uint16_t v_idx = 0;
        uint8_t op = 0;
        uint8_t r1_left = 1;
    };
    struct Slot {
        uint32_t epoch = 0;
        uint32_t rec_idx = 0;
    };
    std::vector<Slot> slots;
    std::vector<Rec> recs;
    uint32_t cur_epoch = 1;
    bool valid = false;
    u64 built_sig = 0;
    int built_cap = 0;

    R2SmallTable() : slots(HT_SIZE) { recs.reserve(65536); }
    inline void invalidate() { valid = false; built_sig = 0; }
    inline bool empty() const { return recs.empty(); }

    inline bool find(i64 val, Rec& out) const {
        if (!valid || val < 2 || recs.empty()) return false;
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(val))) & HT_MASK;
        for (size_t p = 0; p < 12; ++p) {
            const Slot& s = slots[(idx + p) & HT_MASK];
            if (s.epoch != cur_epoch) return false;
            const Rec& r = recs[s.rec_idx];
            if (r.val == val) { out = r; return true; }
        }
        return false;
    }
    inline bool contains(i64 val) const {
        Rec dummy;
        return find(val, dummy);
    }
    inline bool try_insert(i64 val, i64 r1_val, uint16_t v_idx, uint8_t op, uint8_t r1_left, size_t max_cap) {
        if (recs.size() >= max_cap || val < 2) return false;
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(val))) & HT_MASK;
        for (size_t p = 0; p < 12; ++p) {
            Slot& s = slots[(idx + p) & HT_MASK];
            if (s.epoch != cur_epoch) {
                s.epoch = cur_epoch;
                s.rec_idx = static_cast<uint32_t>(recs.size());
                recs.push_back(Rec{val, r1_val, v_idx, op, r1_left});
                return true;
            }
            if (recs[s.rec_idx].val == val) return false;
        }
        return false;
    }
};

struct VhubWorkspace {
    static constexpr size_t HT_SIZE = 262144;
    static constexpr size_t HT_MASK = HT_SIZE - 1;
    static constexpr size_t R1_CAP = 130000;
    static constexpr size_t MAX_V_AVAIL = 320;
    static constexpr size_t BLOOM_VR1_WORDS = 16384;
    static constexpr size_t BLOOM_V_WORDS = 2048;

    struct Slot { uint64_t val = 0; uint32_t packed = 0; uint32_t epoch = 0; };
    std::vector<Slot> slots;
    std::vector<uint64_t> bloom_vr1;
    std::vector<uint64_t> bloom_v;
    uint32_t cur_epoch = 1;
    u64 state_sig = 0;

    std::vector<i64> avail_vals;
    std::vector<int> avail_fanout;
    std::vector<uint8_t> avail_flags;  // bit 0: is_sv, bit 1: is_active_cluster/hub
    std::vector<int> avail_birth;
    std::vector<i64> v_sorted;
    std::unordered_map<i64, uint16_t> val_to_avail;

    std::vector<i64> r1_raw;
    mutable std::vector<i64> r1_sorted;
    mutable std::vector<i64> r1_scan;
    mutable bool sorted_dirty = true;
    mutable size_t last_sorted_cap = 0;
    mutable VModIndex vmod;
    mutable R2SmallTable r2_small;
    i64 vl = 0;

    VhubWorkspace()
        : slots(HT_SIZE), bloom_vr1(BLOOM_VR1_WORDS, 0ULL), bloom_v(BLOOM_V_WORDS, 0ULL) {
        r1_raw.reserve(R1_CAP + 64);
        r1_sorted.reserve(60000);
        r1_scan.reserve(24000);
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
        return x >= 1 && bloom_may_have_v(static_cast<u64>(x)) && val_to_avail.find(x) != val_to_avail.end();
    }
    inline int find_v(i64 x) const {
        if (x < 1 || !bloom_may_have_v(static_cast<u64>(x))) return -1;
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
                s.epoch = cur_epoch; s.val = uv; s.packed = pack_r1(u, v, op, qual);
                r1_raw.push_back(val); bloom_add_vr1(uv); sorted_dirty = true;
                return true;
            }
            if (s.val == uv) {
                if (qual > static_cast<uint8_t>((s.packed >> 20) & 15U)) s.packed = pack_r1(u, v, op, qual);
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
            if (s.val == uv) { packed_out = s.packed; return true; }
        }
        return false;
    }
    inline bool contains_r1(i64 val) const { uint32_t d = 0; return find_r1(val, d); }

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
        if (++cur_epoch == 0) { for (auto& s : slots) s.epoch = 0; cur_epoch = 1; }
        std::fill(bloom_vr1.begin(), bloom_vr1.end(), 0ULL);
        std::fill(bloom_v.begin(), bloom_v.end(), 0ULL);
        avail_vals.clear(); avail_fanout.clear(); avail_flags.clear(); avail_birth.clear();
        v_sorted.clear(); val_to_avail.clear();
        r1_raw.clear(); r1_sorted.clear(); r1_scan.clear();
        sorted_dirty = true; last_sorted_cap = 0;
        vmod.invalidate(); r2_small.invalidate();
        state_sig = splitmix64(static_cast<u64>(vl) ^ 0x123456789ABCDEF0ULL);
    }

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
        avail_vals.push_back(v); avail_fanout.push_back(fanout);
        avail_flags.push_back(flags); avail_birth.push_back(birth);
        val_to_avail[v] = aidx;
        v_sorted.insert(std::lower_bound(v_sorted.begin(), v_sorted.end(), v), v);
        bloom_add_v(static_cast<u64>(v)); bloom_add_vr1(static_cast<u64>(v));
        state_sig = splitmix64(state_sig ^ splitmix64(static_cast<u64>(v)));
        vmod.invalidate(); r2_small.invalidate();
        add_r1_for_pair(aidx, aidx);
        for (size_t prev = 0; prev < aidx && r1_raw.size() < R1_CAP; ++prev) add_r1_for_pair(prev, aidx);
    }

    void build_from_dag(const Puzzle& p, const std::vector<DagNode>& dag,
                        const std::vector<uint16_t>* subset_ids = nullptr,
                        const std::unordered_set<i64>* active_vals = nullptr,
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
            for (uint16_t id : *subset_ids) if (id < N) ids.push_back(id);
        } else if (N <= static_cast<int>(v_cap)) {
            ids.resize(N); std::iota(ids.begin(), ids.end(), 0);
        } else {
            std::vector<std::pair<double, int>> sc;
            sc.reserve(N);
            std::array<int, 64> bcnt{};
            for (int i = 0; i < N; ++i) {
                i64 v = static_cast<i64>(dag[i].val);
                double s = fanout[i] * 180.0 + i * 0.4;
                if (i < n_sv) s += 10000.0;
                if (active_vals && active_vals->count(v)) s += 600.0;
                if (v <= 64) s += 250.0; else if (v <= 4096) s += 120.0;
                int b = bitlen64(v);
                if (b < 64 && bcnt[b] < 4) { s += 160.0; ++bcnt[b]; }
                sc.push_back({s, i});
            }
            std::sort(sc.begin(), sc.end(), std::greater<>());
            int take = std::min<int>(N, static_cast<int>(v_cap));
            for (int k = 0; k < take; ++k) ids.push_back(sc[k].second);
            std::sort(ids.begin(), ids.end());
        }
        for (int nid : ids) {
            i64 v = static_cast<i64>(dag[nid].val);
            if (val_to_avail.count(v)) continue;
            uint8_t fl = (nid < n_sv ? 1U : 0U);
            if (active_vals && active_vals->count(v)) fl |= 2U;
            int fw = fanout[nid] + (nid < n_sv ? 4 : 0);
            uint16_t aidx = static_cast<uint16_t>(avail_vals.size());
            avail_vals.push_back(v); avail_fanout.push_back(fw);
            avail_flags.push_back(fl); avail_birth.push_back(nid);
            val_to_avail[v] = aidx; v_sorted.push_back(v);
            bloom_add_v(static_cast<u64>(v)); bloom_add_vr1(static_cast<u64>(v));
            state_sig = splitmix64(state_sig ^ splitmix64(static_cast<u64>(v)));
            if (avail_vals.size() >= v_cap) break;
        }
        std::sort(v_sorted.begin(), v_sorted.end());
        const size_t M = avail_vals.size();
        for (size_t a = 0; a < M; ++a) add_r1_for_pair(a, a);
        for (size_t a = 0; a < M && r1_raw.size() < R1_CAP; ++a) {
            for (size_t b = a + 1; b < M && r1_raw.size() < R1_CAP; ++b) add_r1_for_pair(a, b);
        }
        sorted_dirty = true;
    }

    void ensure_sorted(size_t sorted_cap, size_t scan_cap) const {
        if (!sorted_dirty && last_sorted_cap >= sorted_cap) return;
        r1_sorted.clear(); r1_scan.clear();
        if (r1_raw.size() <= sorted_cap) {
            r1_sorted = r1_raw;
            std::sort(r1_sorted.begin(), r1_sorted.end());
        } else {
            std::array<std::vector<i64>, 64> buckets;
            for (i64 v : r1_raw) { int b = bitlen64(v); if (b < 64) buckets[b].push_back(v); }
            int non_empty = 0;
            for (int b = 0; b < 64; ++b) if (!buckets[b].empty()) ++non_empty;
            size_t quota = std::max<size_t>(256, sorted_cap / std::max(1, non_empty));
            r1_sorted.reserve(sorted_cap + 64);
            for (int b = 0; b < 64; ++b) {
                auto& bk = buckets[b];
                if (bk.empty()) continue;
                if (bk.size() <= quota) r1_sorted.insert(r1_sorted.end(), bk.begin(), bk.end());
                else {
                    size_t stride = std::max<size_t>(1, bk.size() / quota);
                    for (size_t i = 0; i < bk.size() && r1_sorted.size() < sorted_cap; i += stride) r1_sorted.push_back(bk[i]);
                }
            }
            std::sort(r1_sorted.begin(), r1_sorted.end());
        }
        auto it16 = std::lower_bound(r1_sorted.begin(), r1_sorted.end(), 16LL);
        size_t avail_m = static_cast<size_t>(r1_sorted.end() - it16);
        if (avail_m <= scan_cap) r1_scan.assign(it16, r1_sorted.end());
        else {
            size_t stride = (avail_m + scan_cap - 1) / scan_cap;
            for (auto jt = it16; jt < r1_sorted.end(); jt += stride) r1_scan.push_back(*jt);
        }
        sorted_dirty = false;
        last_sorted_cap = sorted_cap;
    }

    inline const VModIndex& ensure_vmod() const {
        if (!vmod.valid || vmod.built_sig != state_sig) vmod.build(avail_vals, avail_fanout, state_sig);
        return vmod;
    }

    const R2SmallTable& ensure_r2_small(int cap, int max_bits) const {
        int eff_cap = std::max(0, std::min(cap, 200000));
        if (r2_small.valid && r2_small.built_sig == state_sig && r2_small.built_cap >= eff_cap) return r2_small;
        if (++r2_small.cur_epoch == 0) {
            for (auto& s : r2_small.slots) s.epoch = 0;
            r2_small.cur_epoch = 1;
        }
        r2_small.recs.clear();
        r2_small.built_sig = state_sig;
        r2_small.built_cap = eff_cap;
        r2_small.valid = true;
        if (eff_cap == 0 || avail_vals.empty() || r1_raw.empty()) return r2_small;

        ensure_sorted(36000, 10000);
        const i64 hi_lim = (max_bits >= 52) ? std::min<i64>(vl, 1LL << 28) : std::min<i64>(vl, 1LL << 22);
        const i64 lo_lim = 256LL;
        const size_t small_quota = static_cast<size_t>((max_bits >= 52) ? (eff_cap * 65) / 100 : eff_cap);

        // Pass 1: small/medium R2 in [2 .. min(vl, 2^22)]
        const i64 small_hi = std::min<i64>(vl, 1LL << 22);
        std::vector<uint16_t> small_v;
        small_v.reserve(avail_vals.size());
        for (size_t vi = 0; vi < avail_vals.size(); ++vi) {
            if (avail_vals[vi] <= small_hi) small_v.push_back(static_cast<uint16_t>(vi));
        }
        const size_t r1_lim = std::min<size_t>(r1_sorted.size(), 6000);
        size_t r1_stride = (r1_sorted.size() > r1_lim) ? (r1_sorted.size() / r1_lim) : 1;
        for (size_t ri = 0; ri < r1_sorted.size() && r2_small.recs.size() < small_quota; ri += r1_stride) {
            i64 r = r1_sorted[ri];
            if (r > small_hi * 2) break;
            for (uint16_t vi : small_v) {
                i64 v = avail_vals[vi];
                i64 out = 0;
                if (r <= small_hi && v <= small_hi && eval_op_safe(OP_ADD, r, v, small_hi, out) &&
                    !has_v(out) && !contains_r1(out)) {
                    r2_small.try_insert(out, r, vi, OP_ADD, 1, small_quota);
                }
                if (r > v && r - v >= 2 && r - v <= small_hi && !has_v(r - v) && !contains_r1(r - v)) {
                    r2_small.try_insert(r - v, r, vi, OP_SUB, 1, small_quota);
                } else if (v > r && v - r >= 2 && v - r <= small_hi && !has_v(v - r) && !contains_r1(v - r)) {
                    r2_small.try_insert(v - r, r, vi, OP_SUB, 0, small_quota);
                }
                if (r >= 2 && v >= 2 && eval_op_safe(OP_MUL, r, v, small_hi, out) &&
                    !has_v(out) && !contains_r1(out)) {
                    r2_small.try_insert(out, r, vi, OP_MUL, 1, small_quota);
                }
                if (v >= 2 && r > v && (r % v) == 0 && (r / v) >= 2 && (r / v) <= small_hi &&
                    !has_v(r / v) && !contains_r1(r / v)) {
                    r2_small.try_insert(r / v, r, vi, OP_DIV, 1, small_quota);
                }
                if (r2_small.recs.size() >= small_quota) break;
            }
        }
        // Pass 2: medium-scale R2 in [2^22 .. 2^28] when max_bits >= 52 (helps Gen B on 55-60 bit!)
        if (max_bits >= 52 && hi_lim > small_hi && r2_small.recs.size() < static_cast<size_t>(eff_cap)) {
            auto lo_it = std::lower_bound(r1_sorted.begin(), r1_sorted.end(), lo_lim);
            auto hi_it = std::upper_bound(r1_sorted.begin(), r1_sorted.end(), hi_lim);
            size_t span = (hi_it > lo_it) ? static_cast<size_t>(hi_it - lo_it) : 0;
            size_t stride = (span > 4000) ? (span / 4000) : 1;
            for (size_t off = 0; off < span && r2_small.recs.size() < static_cast<size_t>(eff_cap); off += stride) {
                i64 r = *(lo_it + static_cast<ptrdiff_t>(off));
                for (size_t vi = 0; vi < avail_vals.size() && r2_small.recs.size() < static_cast<size_t>(eff_cap); ++vi) {
                    i64 v = avail_vals[vi];
                    if (v > hi_lim) continue;
                    i64 out = 0;
                    if (eval_op_safe(OP_ADD, r, v, hi_lim, out) && out > small_hi && !has_v(out) && !contains_r1(out)) {
                        r2_small.try_insert(out, r, static_cast<uint16_t>(vi), OP_ADD, 1, static_cast<size_t>(eff_cap));
                    }
                    if (r >= 2 && v >= 2 && eval_op_safe(OP_MUL, r, v, hi_lim, out) && out > small_hi && !has_v(out) && !contains_r1(out)) {
                        r2_small.try_insert(out, r, static_cast<uint16_t>(vi), OP_MUL, 1, static_cast<size_t>(eff_cap));
                    }
                    if (r > v && r - v > small_hi && !has_v(r - v) && !contains_r1(r - v)) {
                        r2_small.try_insert(r - v, r, static_cast<uint16_t>(vi), OP_SUB, 1, static_cast<size_t>(eff_cap));
                    }
                }
            }
        }
        return r2_small;
    }
};

static inline void emit_r1_step(const VhubWorkspace& ws, uint32_t packed, i64 val, std::vector<ChainStep>& out) {
    uint16_t u = 0, v = 0; uint8_t op = 0;
    unpack_r1(packed, u, v, op);
    out.push_back(ChainStep{val, ws.avail_vals[u], ws.avail_vals[v], op});
}

static inline bool emit_r2_small_steps(const VhubWorkspace& ws, i64 val, std::vector<ChainStep>& out) {
    R2SmallTable::Rec rec;
    if (!ws.r2_small.find(val, rec)) return false;
    uint32_t pk = 0;
    if (!ws.find_r1(rec.r1_val, pk)) return false;
    emit_r1_step(ws, pk, rec.r1_val, out);
    i64 vv = ws.avail_vals[rec.v_idx];
    if (rec.r1_left) out.push_back(ChainStep{val, rec.r1_val, vv, rec.op});
    else out.push_back(ChainStep{val, vv, rec.r1_val, rec.op});
    return true;
}

static int finalize_chain(const VhubWorkspace& ws, i64 target, i64 vl,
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
        if (!(ws.has_v(st.p1_val) || val_step.count(st.p1_val))) return INF_INT;
        if (!(ws.has_v(st.p2_val) || val_step.count(st.p2_val))) return INF_INT;
        i64 chk = 0;
        if (!eval_op_safe(st.op, st.p1_val, st.p2_val, vl, chk) || chk != st.val) return INF_INT;
        val_step[st.val] = static_cast<int>(clean.size());
        clean.push_back(st);
    }
    auto tit = val_step.find(target);
    if (tit == val_step.end()) return INF_INT;
    std::vector<uint8_t> needed(clean.size(), 0);
    needed[static_cast<size_t>(tit->second)] = 1;
    for (int i = tit->second; i >= 0; --i) {
        if (!needed[static_cast<size_t>(i)]) continue;
        auto it1 = val_step.find(clean[i].p1_val);
        if (it1 != val_step.end()) needed[static_cast<size_t>(it1->second)] = 1;
        auto it2 = val_step.find(clean[i].p2_val);
        if (it2 != val_step.end()) needed[static_cast<size_t>(it2->second)] = 1;
    }
    for (size_t i = 0; i < clean.size(); ++i) if (needed[i]) out.push_back(clean[i]);
    return static_cast<int>(out.size());
}

static double chain_pressure_score(const VhubWorkspace& ws, const std::vector<ChainStep>& chain,
                                   const std::unordered_map<i64, uint8_t>* bp_by_val = nullptr,
                                   bool penalize_nonhub_fo1 = false) {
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
                if (fl & 1U) score += 0.0;
                else if (fl & 2U) score += 0.5;
                else if (fan >= 3) score += 1.0;
                else {
                    int age = std::max(0, cur_max_birth - ws.avail_birth[static_cast<size_t>(idx)]);
                    score += (penalize_nonhub_fo1 && fan == 1 ? 28.0 : 4.0) + 0.05 * age;
                }
            }
        }
    }
    return score;
}

// Top-K (K=6) pressure-ranked chain tracker
struct BestChainTracker {
    static constexpr size_t K_CAP = 6;
    struct Cand {
        int cost = INF_INT;
        double press = 1e30;
        std::vector<ChainStep> chain;
    };
    int best_cost = INF_INT;
    double best_press = 1e30;
    std::vector<ChainStep> best_chain;
    std::vector<Cand> topk;
    const std::unordered_map<i64, uint8_t>* bp_by_val = nullptr;
    bool penalize_nonhub_fo1 = false;

    void consider_raw(const VhubWorkspace& ws, i64 target, i64 vl, int budget,
                      const std::vector<ChainStep>& raw) {
        std::vector<ChainStep> clean;
        int c = finalize_chain(ws, target, vl, raw, clean);
        if (c > budget) return;
        double ps = chain_pressure_score(ws, clean, bp_by_val, penalize_nonhub_fo1);
        if (c < best_cost || (c == best_cost && ps < best_press - 1e-6)) {
            best_cost = c;
            best_press = ps;
            best_chain = clean;
        }
        if (c <= best_cost + 1) {
            topk.push_back(Cand{c, ps, std::move(clean)});
            if (topk.size() > K_CAP * 2) {
                std::sort(topk.begin(), topk.end(), [](const Cand& a, const Cand& b) {
                    if (a.cost != b.cost) return a.cost < b.cost;
                    return a.press < b.press;
                });
                topk.resize(K_CAP);
            }
        }
    }
};

struct TwoOpHit {
    bool found = false;
    uint32_t r1_pk = 0;
    i64 r1_val = 0, v_val = 0;
    uint8_t op2 = 0;
    bool r1_left = true, is_self = false;
};

static TwoOpHit check_2op_on_ws(i64 x, const VhubWorkspace& ws, i64 vl) {
    TwoOpHit hit;
    uint32_t pk = 0;
    if ((x & 1LL) == 0 && ws.find_r1(x / 2, pk)) return TwoOpHit{true, pk, x / 2, x / 2, OP_ADD, true, true};
    i64 sq = exact_isqrt(x);
    if (sq > 1 && static_cast<i128>(sq) * sq == x && ws.find_r1(sq, pk)) return TwoOpHit{true, pk, sq, sq, OP_MUL, true, true};
    for (i64 v : ws.avail_vals) {
        if (x > v && ws.find_r1(x - v, pk)) return TwoOpHit{true, pk, x - v, v, OP_ADD, true, false};
        if (static_cast<i128>(x) + v <= vl && ws.find_r1(x + v, pk)) return TwoOpHit{true, pk, x + v, v, OP_SUB, true, false};
        if (v > x && ws.find_r1(v - x, pk)) return TwoOpHit{true, pk, v - x, v, OP_SUB, false, false};
        if (v > 1 && (x % v) == 0 && ws.find_r1(x / v, pk)) return TwoOpHit{true, pk, x / v, v, OP_MUL, true, false};
        if (v > 1 && static_cast<i128>(x) * v <= vl && ws.find_r1(x * v, pk)) return TwoOpHit{true, pk, x * v, v, OP_DIV, true, false};
        if (v > x && (v % x) == 0 && ws.find_r1(v / x, pk)) return TwoOpHit{true, pk, v / x, v, OP_DIV, false, false};
    }
    return hit;
}

static inline void emit_2op_steps(const VhubWorkspace& ws, i64 x, const TwoOpHit& h, std::vector<ChainStep>& out) {
    emit_r1_step(ws, h.r1_pk, h.r1_val, out);
    if (h.is_self) out.push_back(ChainStep{x, h.r1_val, h.r1_val, h.op2});
    else if (h.r1_left) out.push_back(ChainStep{x, h.r1_val, h.v_val, h.op2});
    else out.push_back(ChainStep{x, h.v_val, h.r1_val, h.op2});
}

static std::vector<ChainStep> build_fallback_chain(i64 T, const VhubWorkspace& ws, i64 vl) {
    std::vector<ChainStep> out;
    if (ws.has_v(T)) return out;
    std::unordered_set<i64> have(ws.avail_vals.begin(), ws.avail_vals.end());
    auto push = [&](i64 a, i64 b, uint8_t op) -> i64 {
        i64 r = 0;
        if (!eval_op_safe(op, a, b, vl, r)) return -1;
        if (!have.count(r)) { out.push_back(ChainStep{r, a, b, op}); have.insert(r); }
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
            i64 cur = nibs[0]; bool ok = true;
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
        out.clear(); have.clear(); have.insert(ws.avail_vals.begin(), ws.avail_vals.end());
        if (!have.count(1)) push(ws.avail_vals[0], ws.avail_vals[0], OP_DIV);
        if (!have.count(2)) push(1, 1, OP_ADD);
    }
    int msb = bitlen64(T) - 1;
    i64 cur = 1;
    for (int b = msb - 1; b >= 0; --b) {
        cur = push(cur, cur, OP_ADD); if (cur < 0) return {};
        if ((T >> b) & 1LL) { cur = push(cur, 1, OP_ADD); if (cur < 0) return {}; }
    }
    return out;
}

static inline double est_val_cost_fast(i64 v, const VhubWorkspace& ws, const BootstrapCatalog& boot) {
    if (v <= 0) return 0.0;
    if (ws.has_v(v)) return 0.0;
    if (ws.contains_r1(v)) return 1.0;
    if (ws.r2_small.contains(v)) return 2.0;
    if (v <= BootstrapCatalog::MAX_VAL && boot.has(v)) return static_cast<double>(boot.cost_est(v));
    return std::max(2.5, static_cast<double>(bitlen64(v)) / 5.2 + 0.5);
}

static double fast_est_target_cost(i64 T, const VhubWorkspace& ws, i64 vl, const BootstrapCatalog& boot) {
    if (ws.has_v(T)) return 0.0;
    if (ws.contains_r1(T)) return 1.0;
    if (ws.r2_small.contains(T) || check_2op_on_ws(T, ws, vl).found) return 2.0;
    double best = std::max(3.0, static_cast<double>(bitlen64(T)) / 5.4 + 0.5);
    if (T <= BootstrapCatalog::MAX_VAL && boot.has(T)) best = std::min(best, static_cast<double>(boot.cost_est(T)));
    if (!ws.v_sorted.empty()) {
        auto it = std::lower_bound(ws.v_sorted.begin(), ws.v_sorted.end(), T);
        if (it != ws.v_sorted.end()) best = std::min(best, 1.0 + est_val_cost_fast(*it - T, ws, boot));
        if (it != ws.v_sorted.begin()) { --it; best = std::min(best, 1.0 + est_val_cost_fast(T - *it, ws, boot)); }
    }
    for (i64 u : ws.avail_vals) {
        if (u < 2) continue;
        if (u < T) {
            i64 q = (T + u / 2) / u;
            if (q >= 2 && static_cast<i128>(q) * u <= vl) {
                i64 rem = std::abs(T - q * u);
                double c = est_val_cost_fast(q, ws, boot) + 1.0 + (rem == 0 ? 0.0 : (1.0 + est_val_cost_fast(rem, ws, boot)));
                if (c < best) best = c;
            }
        } else if (u > T && (u % T) == 0) {
            double c = est_val_cost_fast(u / T, ws, boot) + 1.0;
            if (c < best) best = c;
        }
    }
    return best;
}

// ============================================================================
// 6. Rich Value-DAG Derivation Kernel (derive_on_vdag + derive_from_hub)
// ============================================================================

struct PreSeed {
    i64 val = 0;
    int base_cost = 0;
    std::vector<ChainStep> suffix;
};

struct DeriveOpts {
    int beam_w = 600;
    size_t r1_sorted_cap = 45000;
    size_t r1_scan_cap = 12000;
    int r1_cong_divs_root = 48;
    int r1_cong_divs_beam = 20;
    int r1_cong_beam_nodes = 8;
    int shift_fac_v_lim = 56;
    int rho_steps = 150;
    bool enable_res_bridge = true;
    bool enable_cong_r1 = true;
    bool enable_shift_factor = true;
    bool penalize_nonhub_fo1 = false;
    const BootstrapCatalog* boot = nullptr;
    const std::unordered_map<i64, uint8_t>* bp_by_val = nullptr;
};

static std::vector<size_t> select_cong_divisors(const VModIndex& vmod, i64 x, int max_divs) {
    std::vector<size_t> all_ge16;
    all_ge16.reserve(vmod.div_vals.size());
    for (size_t di = 0; di < vmod.div_vals.size(); ++di) {
        if (vmod.div_vals[di] >= 16 && vmod.div_vals[di] <= VModIndex::MAX_VMOD_DIV) all_ge16.push_back(di);
    }
    if (static_cast<int>(all_ge16.size()) <= max_divs) {
        std::sort(all_ge16.begin(), all_ge16.end(), [&](size_t a, size_t b) { return vmod.div_vals[a] > vmod.div_vals[b]; });
        return all_ge16;
    }
    const i64 hi_pref = std::min<i64>(VModIndex::MAX_VMOD_DIV, std::max<i64>(256LL, exact_isqrt(std::max<i64>(16, x)) * 4LL));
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
    for (size_t i = 0; i < hi_extra.size() && static_cast<int>(out.size()) < max_divs; ++i) out.push_back(hi_extra[i]);
    std::sort(out.begin(), out.end(), [&](size_t a, size_t b) { return vmod.div_vals[a] > vmod.div_vals[b]; });
    return out;
}

static bool check_3op_leaf_fast(i64 x, const VhubWorkspace& ws, i64 vl,
                                FactorCache& fcache, std::vector<ChainStep>& out) {
    out.clear();
    if (x < 2 || x > vl || ws.r1_sorted.empty()) return false;
    auto it = std::lower_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), x);
    for (int dir = 0; dir < 2; ++dir) {
        auto jt = it;
        for (int step = 0; step < 4; ++step) {
            if (dir == 0) { if (jt == ws.r1_sorted.end()) break; }
            else { if (jt == ws.r1_sorted.begin()) break; --jt; }
            i64 a = *jt, d = (a > x) ? (a - x) : (x - a);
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

static std::vector<ChainStep> derive_on_vdag(
    i64 T, const VhubWorkspace& ws, i64 vl, int budget,
    FactorCache& fcache, const DeriveOpts& opts,
    std::chrono::steady_clock::time_point deadline) {
    if (ws.has_v(T)) return {};
    const auto pre_deadline = deadline;
    BestChainTracker best;
    best.bp_by_val = opts.bp_by_val;
    best.penalize_nonhub_fo1 = opts.penalize_nonhub_fo1;

    // Stage 0: 1-op R1, 2-op R1 op V / R2Small, Bootstrap
    {
        uint32_t pk = 0;
        if (ws.find_r1(T, pk)) {
            std::vector<ChainStep> raw;
            emit_r1_step(ws, pk, T, raw);
            best.consider_raw(ws, T, vl, budget, raw);
            if (best.best_cost <= 1) return best.best_chain;
        }
        if (budget >= 2) {
            if (ws.r2_small.valid && ws.r2_small.built_sig == ws.state_sig && ws.r2_small.contains(T)) {
                std::vector<ChainStep> raw;
                if (emit_r2_small_steps(ws, T, raw)) {
                    best.consider_raw(ws, T, vl, budget, raw);
                    if (best.best_cost <= 2) return best.best_chain;
                }
            }
            TwoOpHit h2 = check_2op_on_ws(T, ws, vl);
            if (h2.found) {
                std::vector<ChainStep> raw;
                emit_2op_steps(ws, T, h2, raw);
                best.consider_raw(ws, T, vl, budget, raw);
                if (best.best_cost <= 2) return best.best_chain;
            }
        }
        if (opts.boot != nullptr) {
            if (T <= BootstrapCatalog::MAX_VAL && opts.boot->has(T)) {
                std::vector<ChainStep> rec;
                if (opts.boot->extract_recipe(T, rec)) best.consider_raw(ws, T, vl, budget, rec);
            }
            if (best.best_cost > 2) {
                for (i64 v : ws.avail_vals) {
                    i64 diff = (T > v) ? (T - v) : (v - T);
                    if (diff >= 1 && diff <= BootstrapCatalog::MAX_VAL && opts.boot->has(diff) &&
                        opts.boot->cost_est(diff) + 1 < best.best_cost) {
                        std::vector<ChainStep> rec;
                        if (opts.boot->extract_recipe(diff, rec)) {
                            rec.push_back(ChainStep{T, v, diff, (T > v) ? OP_ADD : OP_SUB});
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
    if (best.best_cost <= 2 || std::chrono::steady_clock::now() >= deadline) return best.best_chain;

    ws.ensure_sorted(opts.r1_sorted_cap, opts.r1_scan_cap);
    std::vector<PreSeed> pre_seeds;
    pre_seeds.reserve(64);

    // Stage 1: 3-op R1 op R1 two-pointer + Top-32 Residual-Bridge Harvester + exact-div T*d
    if (opts.enable_res_bridge && !ws.r1_sorted.empty() && best.best_cost > 3) {
        const auto& R1s = ws.r1_sorted;
        const int M = static_cast<int>(R1s.size());
        struct ResRec { i64 ek = 0, a = 0, b = 0, mid = 0, X = 0, d = 1; uint8_t op_mid = 0, sign = 0; };
        std::vector<ResRec> top_res;
        top_res.reserve(64);
        i64 max_ek_kept = std::numeric_limits<i64>::max();

        auto push_res = [&](i64 ek, i64 a, i64 b, i64 mid, i64 X, i64 d, uint8_t op_m, uint8_t sign) {
            if (ek <= 0 || (top_res.size() >= 32 && ek >= max_ek_kept)) return;
            top_res.push_back(ResRec{ek, a, b, mid, X, d, op_m, sign});
            if (top_res.size() >= 64) {
                std::nth_element(top_res.begin(), top_res.begin() + 32, top_res.end(),
                                 [](const ResRec& x, const ResRec& y) { return x.ek < y.ek; });
                top_res.resize(32);
                max_ek_kept = 0;
                for (const auto& r : top_res) if (r.ek > max_ek_kept) max_ek_kept = r.ek;
            }
        };
        auto commit_r1r1 = [&](i64 a, i64 b, uint8_t op_ab, i64 X, i64 d) {
            uint32_t pka = 0, pkb = 0;
            if (!ws.find_r1(a, pka) || !ws.find_r1(b, pkb)) return;
            std::vector<ChainStep> raw;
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
                        emit_r1_step(ws, pka, a, raw);
                        if (b != a) emit_r1_step(ws, pkb, b, raw);
                        raw.push_back(ChainStep{ab_val, a, b, op_ab});
                        raw.push_back(ChainStep{X, ab_val, ek, sign ? OP_SUB : OP_ADD});
                        if (d > 1) raw.push_back(ChainStep{T, X, d, OP_DIV});
                        best.consider_raw(ws, T, vl, budget, raw);
                    }
                } else if (best.best_cost > 5 + div_op) {
                    uint32_t pkr = 0, pka = 0, pkb = 0;
                    if (ws.find_r1(ek, pkr) && ws.find_r1(a, pka) && ws.find_r1(b, pkb)) {
                        std::vector<ChainStep> raw;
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
            i64 X = x_cands[xi].first, d = x_cands[xi].second;
            int div_op = (d > 1) ? 1 : 0;
            if (best.best_cost <= 3 + div_op) break;
            {
                auto it = std::upper_bound(R1s.begin(), R1s.end(), X);
                int hi = std::min(M - 1, static_cast<int>(it - R1s.begin()) - 1), lo = 0;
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
                    if (p_lo == X) commit_r1r1(a, R1s[hi], OP_MUL, X, d);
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
            if (best.best_cost > 3 + div_op) {
                auto it = std::upper_bound(R1s.begin(), R1s.end(), X);
                int hi = std::min(M - 1, static_cast<int>(it - R1s.begin()) - 1), lo = 0;
                while (lo <= hi && best.best_cost > 3 + div_op) {
                    i64 a = R1s[lo];
                    while (hi >= lo && static_cast<i128>(a) + R1s[hi] > X) --hi;
                    if (hi < lo) {
                        i128 s2 = static_cast<i128>(a) + a;
                        if (s2 <= vl) handle_cross(a, a, OP_ADD, static_cast<i64>(s2), X, d);
                        break;
                    }
                    i128 s_lo = static_cast<i128>(a) + R1s[hi];
                    if (s_lo == X) commit_r1r1(a, R1s[hi], OP_ADD, X, d);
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
            if (best.best_cost > 3 + div_op) {
                auto it = std::lower_bound(R1s.begin(), R1s.end(), X);
                int hi = static_cast<int>(it - R1s.begin()), lo = 0;
                while (lo < M && hi < M && best.best_cost > 3 + div_op) {
                    i128 need = static_cast<i128>(R1s[lo]) + X;
                    while (hi < M && static_cast<i128>(R1s[hi]) < need) ++hi;
                    if (hi >= M) break;
                    if (static_cast<i128>(R1s[hi]) == need) commit_r1r1(R1s[hi], R1s[lo], OP_SUB, X, d);
                    else {
                        if (hi > lo && R1s[hi] > R1s[lo]) handle_cross(R1s[hi], R1s[lo], OP_SUB, R1s[hi] - R1s[lo], X, d);
                        if (hi > 0 && hi - 1 > lo && R1s[hi - 1] > R1s[lo]) handle_cross(R1s[hi - 1], R1s[lo], OP_SUB, R1s[hi - 1] - R1s[lo], X, d);
                    }
                    ++lo;
                }
            }
            if (xi == 0 && best.best_cost > 3) {
                for (int i = 0; i < M && best.best_cost > 3; ++i) {
                    i64 b = R1s[i];
                    if (b < 2) continue;
                    i128 a128 = static_cast<i128>(b) * X;
                    if (a128 > vl) break;
                    if (ws.contains_r1(static_cast<i64>(a128))) commit_r1r1(static_cast<i64>(a128), b, OP_DIV, X, d);
                }
            }
        }
        std::sort(top_res.begin(), top_res.end(), [](const ResRec& a, const ResRec& b) { return a.ek < b.ek; });
        std::unordered_set<i64> seen_ek;
        int bridged = 0;
        for (const auto& rec : top_res) {
            if (!seen_ek.insert(rec.ek).second || ++bridged > 32) break;
            int div_op = (rec.d > 1) ? 1 : 0;
            uint32_t pka = 0, pkb = 0;
            if (!ws.find_r1(rec.a, pka) || !ws.find_r1(rec.b, pkb)) continue;
            auto try_bridge = [&](const std::vector<ChainStep>& es) {
                std::vector<ChainStep> raw;
                emit_r1_step(ws, pka, rec.a, raw);
                if (rec.b != rec.a) emit_r1_step(ws, pkb, rec.b, raw);
                raw.push_back(ChainStep{rec.mid, rec.a, rec.b, rec.op_mid});
                raw.insert(raw.end(), es.begin(), es.end());
                raw.push_back(ChainStep{rec.X, rec.mid, rec.ek, rec.sign ? OP_SUB : OP_ADD});
                if (rec.d > 1) raw.push_back(ChainStep{T, rec.X, rec.d, OP_DIV});
                best.consider_raw(ws, T, vl, budget, raw);
            };
            if (ws.has_v(rec.ek)) { try_bridge({}); continue; }
            uint32_t pk1 = 0;
            if (ws.find_r1(rec.ek, pk1)) { std::vector<ChainStep> es; emit_r1_step(ws, pk1, rec.ek, es); try_bridge(es); continue; }
            if (6 + div_op <= budget && 6 + div_op <= best.best_cost) {
                TwoOpHit h2 = check_2op_on_ws(rec.ek, ws, vl);
                if (h2.found) { std::vector<ChainStep> es; emit_2op_steps(ws, rec.ek, h2, es); try_bridge(es); }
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
    if (best.best_cost <= 3 || std::chrono::steady_clock::now() >= deadline) return best.best_chain;

    // Stage 2: Unrestricted V_mod[d] 2-op & Zero-Table R1 3-op Congruence
    const VModIndex& vmod = ws.ensure_vmod();
    if (!vmod.div_vals.empty()) {
        for (size_t di = 0; di < vmod.div_vals.size(); ++di) {
            i64 d = vmod.div_vals[di];
            uint32_t tm = static_cast<uint32_t>(static_cast<u64>(T) % static_cast<u64>(d));
            uint32_t neg_tm = (tm == 0U) ? 0U : static_cast<uint32_t>(static_cast<u64>(d) - tm);
            auto h2c = [&](i64 xp, i64 v, uint8_t mode) {
                if (xp < 1 || xp > vl) return;
                auto bsuf = [&](std::vector<ChainStep>& out) {
                    if (xp == 1) out.push_back(ChainStep{T, (mode == 1) ? v : d, (mode == 1) ? d : v, (mode == 0) ? OP_ADD : OP_SUB});
                    else {
                        i64 mid = xp * d;
                        out.push_back(ChainStep{mid, xp, d, OP_MUL});
                        out.push_back(ChainStep{T, (mode == 1) ? v : mid, (mode == 1) ? mid : v, (mode == 0) ? OP_ADD : OP_SUB});
                    }
                };
                if (xp == 1 || ws.has_v(xp)) { std::vector<ChainStep> raw; bsuf(raw); best.consider_raw(ws, T, vl, budget, raw); }
                else {
                    uint32_t xpk = 0;
                    if (best.best_cost > 3 && ws.find_r1(xp, xpk)) {
                        std::vector<ChainStep> raw; emit_r1_step(ws, xpk, xp, raw); bsuf(raw); best.consider_raw(ws, T, vl, budget, raw);
                    } else if (best.best_cost > 4 && xp < T / 4) {
                        TwoOpHit h2 = check_2op_on_ws(xp, ws, vl);
                        if (h2.found) { std::vector<ChainStep> raw; emit_2op_steps(ws, xp, h2, raw); bsuf(raw); best.consider_raw(ws, T, vl, budget, raw); }
                    }
                    if (xp < T / 2 && pre_seeds.size() < 96) {
                        PreSeed ps; ps.val = xp; ps.base_cost = 2; bsuf(ps.suffix); pre_seeds.push_back(std::move(ps));
                    }
                }
            };
            vmod.for_each_rem(di, tm, [&](uint16_t vi) {
                i64 v = ws.avail_vals[vi];
                if (T > v) h2c((T - v) / d, v, 0);
                else if (v > T) h2c((v - T) / d, v, 1);
            });
            vmod.for_each_rem(di, neg_tm, [&](uint16_t vi) {
                i64 v = ws.avail_vals[vi];
                i128 s = static_cast<i128>(T) + v;
                if (s <= vl) h2c(static_cast<i64>(s / d), v, 2);
            });
        }
        if (opts.enable_cong_r1 && best.best_cost > 3 && std::chrono::steady_clock::now() < pre_deadline) {
            auto sel_divs = select_cong_divisors(vmod, T, opts.r1_cong_divs_root);
            const size_t a_lim = std::min<size_t>(vmod.v_count, 100);
            const i64* av = ws.avail_vals.data();
            int cs_added = 0;
            auto hrc = [&](i64 r1, uint16_t ui, uint16_t vi, uint8_t op1, i64 d, uint8_t wm) {
                if (r1 < 1 || r1 > vl || r1 == T) return;
                i64 xp = 0; uint8_t eff = 0;
                if (wm == 0) {
                    if (T > r1) { if ((T - r1) % d != 0) return; xp = (T - r1) / d; eff = 0; }
                    else { if ((r1 - T) % d != 0) return; xp = (r1 - T) / d; eff = 1; }
                } else {
                    i128 s128 = static_cast<i128>(T) + r1;
                    if (s128 > vl || (s128 % d) != 0) return;
                    xp = static_cast<i64>(s128 / d); eff = 2;
                }
                if (xp < 1 || xp > vl) return;
                auto bsuf = [&](std::vector<ChainStep>& out) {
                    out.push_back(ChainStep{r1, av[ui], av[vi], op1});
                    if (xp == 1) out.push_back(ChainStep{T, (eff == 1) ? r1 : d, (eff == 1) ? d : r1, (eff == 0) ? OP_ADD : OP_SUB});
                    else {
                        i64 mid = xp * d;
                        out.push_back(ChainStep{mid, xp, d, OP_MUL});
                        out.push_back(ChainStep{T, (eff == 1) ? r1 : mid, (eff == 1) ? mid : r1, (eff == 0) ? OP_ADD : OP_SUB});
                    }
                };
                if (xp == 1 || ws.has_v(xp)) { std::vector<ChainStep> raw; bsuf(raw); best.consider_raw(ws, T, vl, budget, raw); }
                else if (best.best_cost > 4 && ws.bloom_may_have_vr1(static_cast<u64>(xp))) {
                    uint32_t xpk = 0;
                    if (ws.find_r1(xp, xpk)) { std::vector<ChainStep> raw; emit_r1_step(ws, xpk, xp, raw); bsuf(raw); best.consider_raw(ws, T, vl, budget, raw); }
                } else if (xp < T / 8 && cs_added < 24 && 4 < std::min(budget, best.best_cost)) {
                    ++cs_added; PreSeed ps; ps.val = xp; ps.base_cost = 3; bsuf(ps.suffix); pre_seeds.push_back(std::move(ps));
                }
            };
            const u64 T_u = static_cast<u64>(T);
            for (size_t si = 0; si < sel_divs.size(); ++si) {
                if ((si & 3ULL) == 0 && std::chrono::steady_clock::now() >= pre_deadline) break;
                if (best.best_cost <= 3) break;
                size_t di = sel_divs[si];
                i64 d = vmod.div_vals[di]; u64 d_u = static_cast<u64>(d);
                uint32_t tm = static_cast<uint32_t>(T_u % d_u);
                uint32_t neg_tm = (tm == 0U) ? 0U : static_cast<uint32_t>(d_u - tm);
                for (size_t ai = 0; ai < a_lim; ++ai) {
                    i64 a = av[ai];
                    uint32_t am = static_cast<uint32_t>(static_cast<u64>(a) % d_u);
                    uint16_t a16 = static_cast<uint16_t>(ai);
                    uint32_t n_sub = (tm >= am) ? (tm - am) : static_cast<uint32_t>(tm + d_u - am);
                    vmod.for_each_rem(di, n_sub, [&](uint16_t bi) {
                        if (bi < a16 && bi < a_lim) return;
                        i128 r1 = static_cast<i128>(a) + av[bi];
                        if (r1 <= vl) hrc(static_cast<i64>(r1), a16, bi, OP_ADD, d, 0);
                    });
                    uint32_t n_add = (neg_tm >= am) ? (neg_tm - am) : static_cast<uint32_t>(neg_tm + d_u - am);
                    vmod.for_each_rem(di, n_add, [&](uint16_t bi) {
                        if (bi < a16 && bi < a_lim) return;
                        i128 r1 = static_cast<i128>(a) + av[bi];
                        if (r1 <= vl) hrc(static_cast<i64>(r1), a16, bi, OP_ADD, d, 2);
                    });
                    uint32_t s1 = (am >= tm) ? (am - tm) : static_cast<uint32_t>(am + d_u - tm);
                    vmod.for_each_rem(di, s1, [&](uint16_t bi) {
                        if (bi == a16 || (bi < a16 && bi < a_lim)) return;
                        i64 b = av[bi];
                        if (a > b) hrc(a - b, a16, bi, OP_SUB, d, 0);
                        else hrc(b - a, bi, a16, OP_SUB, d, 2);
                    });
                    uint32_t s2 = static_cast<uint32_t>((static_cast<u64>(am) + tm) % d_u);
                    vmod.for_each_rem(di, s2, [&](uint16_t bi) {
                        if (bi == a16 || (bi < a16 && bi < a_lim)) return;
                        i64 b = av[bi];
                        if (a > b) hrc(a - b, a16, bi, OP_SUB, d, 2);
                        else hrc(b - a, bi, a16, OP_SUB, d, 0);
                    });
                    if (a >= 2 && static_cast<i128>(a) * 2 <= vl) {
                        u64 g = (am == 0U) ? d_u : fast_ugcd(static_cast<u64>(am), d_u);
                        if ((static_cast<u64>(tm) % g) == 0ULL) {
                            u64 dp = d_u / g;
                            if (dp == 1ULL) {
                                auto it = std::lower_bound(ws.v_sorted.begin(), ws.v_sorted.end(), T / a);
                                for (int k = 0; k < 2 && it != ws.v_sorted.end(); ++k, ++it) {
                                    i64 b = *it;
                                    if (b >= 2 && static_cast<i128>(a) * b <= vl) {
                                        int bi = ws.find_v(b);
                                        if (bi >= 0) {
                                            hrc(a * b, a16, static_cast<uint16_t>(bi), OP_MUL, d, 0);
                                            hrc(a * b, a16, static_cast<uint16_t>(bi), OP_MUL, d, 2);
                                        }
                                    }
                                }
                            } else if (g <= 16ULL) {
                                u64 inv_ap = modinv_u64((static_cast<u64>(am) / g) % dp, dp);
                                if (inv_ap != 0ULL) {
                                    u64 b0_sub = mulmod64(static_cast<u64>(tm) / g, inv_ap, dp);
                                    u64 b0_add = (b0_sub == 0ULL) ? 0ULL : (dp - b0_sub);
                                    for (u64 k = 0; k < g; ++k) {
                                        vmod.for_each_rem(di, static_cast<uint32_t>(b0_sub + k * dp), [&](uint16_t bi) {
                                            if (bi < a16 && bi < a_lim) return;
                                            if (av[bi] >= 2 && static_cast<i128>(a) * av[bi] <= vl) hrc(a * av[bi], a16, bi, OP_MUL, d, 0);
                                        });
                                        vmod.for_each_rem(di, static_cast<uint32_t>(b0_add + k * dp), [&](uint16_t bi) {
                                            if (bi < a16 && bi < a_lim) return;
                                            if (av[bi] >= 2 && static_cast<i128>(a) * av[bi] <= vl) hrc(a * av[bi], a16, bi, OP_MUL, d, 2);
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
    if (best.best_cost <= 3 || std::chrono::steady_clock::now() >= deadline) return best.best_chain;

    // Stage 3: Shifted-Target Pollard's Rho Factorization + Quick M-in-R1 scan
    if (opts.enable_shift_factor && T >= 16 && std::chrono::steady_clock::now() < pre_deadline) {
        struct ShiftTask { i64 Y = 0, shift_v = 0, div_d = 1; uint8_t mode = 0; };
        std::vector<ShiftTask> stasks;
        stasks.reserve(static_cast<size_t>(opts.shift_fac_v_lim) * 2 + 8);
        stasks.push_back(ShiftTask{T, 0, 1, 0});
        int d_added = 0;
        for (i64 d : ws.v_sorted) {
            if (d < 2 || d > 12) continue;
            i128 xd = static_cast<i128>(T) * d;
            if (xd > vl) break;
            stasks.push_back(ShiftTask{static_cast<i64>(xd), 0, d, 4});
            if (++d_added >= 2) break;
        }
        size_t v_lim = std::min<size_t>(ws.avail_vals.size(), static_cast<size_t>(opts.shift_fac_v_lim));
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
            int bsop = (st.mode == 0) ? 0 : 1;
            if (best.best_cost <= 2 + bsop) continue;
            int rho_lim = (st.mode == 0) ? opts.rho_steps : (opts.rho_steps / 2);
            if (st.mode != 0 && st.Y >= (1LL << 46)) {
                u64 y = static_cast<u64>(st.Y), rem = y;
                static constexpr u64 QP[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
                for (u64 qp : QP) while ((rem % qp) == 0ULL) rem /= qp;
                if (rem == y) continue;
                rho_lim = 48;
            }
            const auto& pf = fcache.factor(static_cast<u64>(st.Y), rho_lim);
            if (pf.size() < 2 || pf.size() > 20) continue;
            std::vector<i64> divs = {1};
            for (u64 pr : pf) {
                size_t sz = divs.size();
                for (size_t k = 0; k < sz && divs.size() < 64; ++k) {
                    i128 nv = static_cast<i128>(divs[k]) * pr;
                    if (nv <= st.Y && nv <= vl) divs.push_back(static_cast<i64>(nv));
                }
            }
            std::sort(divs.begin(), divs.end());
            divs.erase(std::unique(divs.begin(), divs.end()), divs.end());
            auto app = [&](std::vector<ChainStep>& out) {
                if (st.mode == 1) out.push_back(ChainStep{T, st.Y, st.shift_v, OP_ADD});
                else if (st.mode == 2) out.push_back(ChainStep{T, st.shift_v, st.Y, OP_SUB});
                else if (st.mode == 3) out.push_back(ChainStep{T, st.Y, st.shift_v, OP_SUB});
                else if (st.mode == 4) out.push_back(ChainStep{T, st.Y, st.div_d, OP_DIV});
            };
            for (i64 A : divs) {
                if (A <= 1 || static_cast<i128>(A) * A > st.Y) continue;
                i64 B = st.Y / A;
                if (B <= 1 || static_cast<i128>(A) * B != st.Y) continue;
                int ca = ws.has_v(A) ? 0 : (ws.contains_r1(A) ? 1 : 9);
                int cb = ws.has_v(B) ? 0 : (ws.contains_r1(B) ? 1 : 9);
                if (ca <= 1 && cb <= 1) {
                    if (ca + cb + 1 + bsop <= std::min(budget, best.best_cost)) {
                        std::vector<ChainStep> raw; uint32_t pk = 0;
                        if (ca == 1 && ws.find_r1(A, pk)) emit_r1_step(ws, pk, A, raw);
                        if (cb == 1 && B != A && ws.find_r1(B, pk)) emit_r1_step(ws, pk, B, raw);
                        raw.push_back(ChainStep{st.Y, A, B, OP_MUL}); app(raw);
                        best.consider_raw(ws, T, vl, budget, raw);
                    }
                } else if (ca <= 1 && ca + 3 + bsop <= std::min(budget, best.best_cost)) {
                    TwoOpHit h2 = check_2op_on_ws(B, ws, vl);
                    if (h2.found) {
                        std::vector<ChainStep> raw; uint32_t pk = 0;
                        if (ca == 1 && ws.find_r1(A, pk)) emit_r1_step(ws, pk, A, raw);
                        emit_2op_steps(ws, B, h2, raw);
                        raw.push_back(ChainStep{st.Y, A, B, OP_MUL}); app(raw);
                        best.consider_raw(ws, T, vl, budget, raw);
                    } else if (fac_seeds < 24 && B < T / 4) {
                        ++fac_seeds; PreSeed ps; ps.val = B; ps.base_cost = ca + 1 + bsop;
                        uint32_t pk = 0;
                        if (ca == 1 && ws.find_r1(A, pk)) emit_r1_step(ws, pk, A, ps.suffix);
                        ps.suffix.push_back(ChainStep{st.Y, A, B, OP_MUL}); app(ps.suffix);
                        pre_seeds.push_back(std::move(ps));
                    }
                } else if (cb <= 1 && cb + 3 + bsop <= std::min(budget, best.best_cost)) {
                    TwoOpHit h2 = check_2op_on_ws(A, ws, vl);
                    if (h2.found) {
                        std::vector<ChainStep> raw; uint32_t pk = 0;
                        if (cb == 1 && ws.find_r1(B, pk)) emit_r1_step(ws, pk, B, raw);
                        emit_2op_steps(ws, A, h2, raw);
                        raw.push_back(ChainStep{st.Y, A, B, OP_MUL}); app(raw);
                        best.consider_raw(ws, T, vl, budget, raw);
                    } else if (fac_seeds < 24 && A < T / 4) {
                        ++fac_seeds; PreSeed ps; ps.val = A; ps.base_cost = cb + 1 + bsop;
                        uint32_t pk = 0;
                        if (cb == 1 && ws.find_r1(B, pk)) emit_r1_step(ws, pk, B, ps.suffix);
                        ps.suffix.push_back(ChainStep{st.Y, A, B, OP_MUL}); app(ps.suffix);
                        pre_seeds.push_back(std::move(ps));
                    }
                }
            }
        }
    }

    if (best.best_cost > 3 && !ws.r1_scan.empty() && std::chrono::steady_clock::now() < pre_deadline) {
        const auto& R1sc = ws.r1_scan;
        auto ub = std::upper_bound(R1sc.begin(), R1sc.end(), T);
        int hi = static_cast<int>(ub - R1sc.begin()) - 1;
        int stride = (hi + 1 > 6000) ? ((hi + 1) / 6000) : 1, m_seeds = 0;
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
                            std::vector<ChainStep> raw; emit_r1_step(ws, mpk, M, raw);
                            raw.push_back((qv == 2 && !ws.has_v(2)) ? ChainStep{T, M, M, OP_ADD} : ChainStep{T, qv, M, OP_MUL});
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
                auto bqm = [&](std::vector<ChainStep>& out) {
                    emit_r1_step(ws, mpk, M, out);
                    i64 prod = qv * M;
                    out.push_back((qv == 2 && !ws.has_v(2)) ? ChainStep{prod, M, M, OP_ADD} : ChainStep{prod, qv, M, OP_MUL});
                    if (cr == 1) emit_r1_step(ws, rpk, rv, out);
                    out.push_back(ChainStep{T, prod, rv, is_sub ? OP_SUB : OP_ADD});
                };
                if (qv == 2 || ws.has_v(qv)) { std::vector<ChainStep> raw; bqm(raw); best.consider_raw(ws, T, vl, budget, raw); }
                else if (ws.bloom_may_have_vr1(static_cast<u64>(qv))) {
                    uint32_t qpk = 0;
                    if (ws.find_r1(qv, qpk)) {
                        std::vector<ChainStep> raw;
                        if (qv != M) emit_r1_step(ws, qpk, qv, raw);
                        bqm(raw); best.consider_raw(ws, T, vl, budget, raw);
                    }
                } else if (m_seeds < 24 && qv < T / 16 && 3 + cr < std::min(budget, best.best_cost)) {
                    ++m_seeds; PreSeed ps; ps.val = qv; ps.base_cost = 3 + cr; bqm(ps.suffix); pre_seeds.push_back(std::move(ps));
                }
            };
            try_qm(q, rem, false);
            if (rem > 0) try_qm(q + 1, M - rem, true);
        }
    }
    if (best.best_cost <= 3 || std::chrono::steady_clock::now() >= deadline) return best.best_chain;

    // Stage 4: Multi-Root Congruence + M-in-R1 + R1*R1 MITM Backward Beam
    struct BNode {
        i64 val = 0; int g = 0; double f = 0.0;
        int parent = -1, preseed_idx = -1;
        uint8_t btype = 0;
        i64 aux1 = 0, aux2 = 0;
        uint32_t r1_pk = 0, r1b_pk = 0;
    };
    auto approx_h = [&](i64 x) -> double {
        if (x <= 0) return 0.0;
        if (ws.has_v(x)) return 0.0;
        if (ws.contains_r1(x)) return 1.0;
        if (opts.boot && x <= BootstrapCatalog::MAX_VAL && opts.boot->has(x)) return static_cast<double>(opts.boot->cost_est(x));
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
    auto recon = [&](int idx, const std::vector<ChainStep>& leaf_prefix) -> std::vector<ChainStep> {
        std::vector<ChainStep> raw = leaf_prefix;
        for (int cur = idx; cur >= 0; cur = pool[static_cast<size_t>(cur)].parent) {
            const BNode& bn = pool[static_cast<size_t>(cur)];
            if (bn.btype == 0) break;
            if (bn.btype == 1) {
                const auto& suf = pre_seeds[static_cast<size_t>(bn.preseed_idx)].suffix;
                raw.insert(raw.end(), suf.begin(), suf.end());
                break;
            }
            i64 pv = pool[static_cast<size_t>(bn.parent)].val, x = bn.val;
            switch (bn.btype) {
                case 2: raw.push_back(ChainStep{pv, x, bn.aux1, OP_ADD}); break;
                case 3: raw.push_back(ChainStep{pv, x, bn.aux1, OP_SUB}); break;
                case 4: raw.push_back(ChainStep{pv, bn.aux1, x, OP_SUB}); break;
                case 5: raw.push_back(ChainStep{pv, x, bn.aux1, OP_MUL}); break;
                case 6: raw.push_back(ChainStep{pv, x, bn.aux1, OP_DIV}); break;
                case 7: raw.push_back(ChainStep{pv, bn.aux1, x, OP_DIV}); break;
                case 8: raw.push_back(ChainStep{pv, x, x, OP_ADD}); break;
                case 9: raw.push_back(ChainStep{pv, x, x, OP_MUL}); break;
                case 10: { i64 m = x * bn.aux1; raw.push_back({m, x, bn.aux1, OP_MUL}); raw.push_back({pv, m, bn.aux2, OP_ADD}); break; }
                case 11: { i64 m = x * bn.aux1; raw.push_back({m, x, bn.aux1, OP_MUL}); raw.push_back({pv, bn.aux2, m, OP_SUB}); break; }
                case 12: { i64 m = x * bn.aux1; raw.push_back({m, x, bn.aux1, OP_MUL}); raw.push_back({pv, m, bn.aux2, OP_SUB}); break; }
                case 13: emit_r1_step(ws, bn.r1_pk, bn.aux1, raw); raw.push_back({pv, x, bn.aux1, OP_ADD}); break;
                case 14: emit_r1_step(ws, bn.r1_pk, bn.aux1, raw); raw.push_back({pv, x, bn.aux1, OP_SUB}); break;
                case 15: emit_r1_step(ws, bn.r1_pk, bn.aux1, raw); raw.push_back({pv, bn.aux1, x, OP_SUB}); break;
                case 16: { emit_r1_step(ws, bn.r1_pk, bn.aux2, raw); i64 m = x * bn.aux1; raw.push_back({m, x, bn.aux1, OP_MUL}); raw.push_back({pv, m, bn.aux2, OP_ADD}); break; }
                case 17: { emit_r1_step(ws, bn.r1_pk, bn.aux2, raw); i64 m = x * bn.aux1; raw.push_back({m, x, bn.aux1, OP_MUL}); raw.push_back({pv, m, bn.aux2, OP_SUB}); break; }
                case 18: { emit_r1_step(ws, bn.r1_pk, bn.aux2, raw); i64 m = bn.aux2 * bn.aux1; raw.push_back({m, bn.aux2, bn.aux1, OP_MUL}); raw.push_back({pv, m, x, OP_ADD}); break; }
                case 19: { emit_r1_step(ws, bn.r1_pk, bn.aux2, raw); i64 m = bn.aux2 * bn.aux1; raw.push_back({m, bn.aux2, bn.aux1, OP_MUL}); raw.push_back({pv, m, x, OP_SUB}); break; }
                case 20: emit_r1_step(ws, bn.r1_pk, bn.aux1, raw); raw.push_back({pv, x, bn.aux1, OP_MUL}); break;
                case 21: { emit_r1_step(ws, bn.r1_pk, bn.aux1, raw); i64 m = x * bn.aux1; raw.push_back({m, x, bn.aux1, OP_MUL}); raw.push_back({pv, m, bn.aux2, OP_ADD}); break; }
                case 22: { emit_r1_step(ws, bn.r1_pk, bn.aux1, raw); i64 m = x * bn.aux1; raw.push_back({m, x, bn.aux1, OP_MUL}); raw.push_back({pv, m, bn.aux2, OP_SUB}); break; }
                case 23: { emit_r1_step(ws, bn.r1_pk, bn.aux1, raw); emit_r1_step(ws, bn.r1b_pk, bn.aux2, raw); i64 m = x * bn.aux1; raw.push_back({m, x, bn.aux1, OP_MUL}); raw.push_back({pv, m, bn.aux2, OP_ADD}); break; }
                case 24: { emit_r1_step(ws, bn.r1_pk, bn.aux1, raw); emit_r1_step(ws, bn.r1b_pk, bn.aux2, raw); i64 m = x * bn.aux1; raw.push_back({m, x, bn.aux1, OP_MUL}); raw.push_back({pv, m, bn.aux2, OP_SUB}); break; }
                case 25: { emit_r1_step(ws, bn.r1_pk, bn.aux1, raw); emit_r1_step(ws, bn.r1b_pk, bn.aux2, raw); i64 m = bn.aux1 * bn.aux2; raw.push_back({m, bn.aux1, bn.aux2, OP_MUL}); raw.push_back({pv, m, x, OP_ADD}); break; }
                case 26: { emit_r1_step(ws, bn.r1_pk, bn.aux1, raw); emit_r1_step(ws, bn.r1b_pk, bn.aux2, raw); i64 m = bn.aux1 * bn.aux2; raw.push_back({m, bn.aux1, bn.aux2, OP_MUL}); raw.push_back({pv, m, x, OP_SUB}); break; }
                default: break;
            }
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
        if (ws.has_v(bn.val)) { best.consider_raw(ws, T, vl, budget, recon(id, {})); return; }
        if (bn.g + 1 <= std::min(budget, best.best_cost) && ws.bloom_may_have_vr1(static_cast<u64>(bn.val))) {
            uint32_t pk = 0;
            if (ws.find_r1(bn.val, pk)) {
                std::vector<ChainStep> pref; emit_r1_step(ws, pk, bn.val, pref);
                best.consider_raw(ws, T, vl, budget, recon(id, pref));
                return;
            }
        }
        if (opts.boot && bn.val <= BootstrapCatalog::MAX_VAL && opts.boot->has(bn.val) &&
            bn.g + opts.boot->cost_est(bn.val) <= std::min(budget, best.best_cost)) {
            std::vector<ChainStep> pref;
            if (opts.boot->extract_recipe(bn.val, pref)) best.consider_raw(ws, T, vl, budget, recon(id, pref));
        }
        layers[static_cast<size_t>(bn.g)].push_back(id);
    };

    std::vector<i64> r1_moduli;
    if (!ws.r1_sorted.empty()) {
        if (ws.r1_sorted.size() <= 1600) {
            auto lo_it = std::lower_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), 16LL);
            auto hi_it = std::upper_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), T / 2);
            if (hi_it > lo_it) r1_moduli.assign(lo_it, hi_it);
        } else {
            static constexpr i64 BANDS[8] = {16LL, 256LL, 4096LL, 65536LL, 1048576LL, 16777216LL, 268435456LL, 4294967296LL};
            static constexpr size_t QUOTA[7] = {80, 110, 140, 140, 120, 96, 80};
            for (int b = 0; b < 7; ++b) {
                i64 lo = BANDS[b], hi = std::min<i64>(BANDS[b + 1], T / 2);
                if (lo >= hi) break;
                auto lo_it = std::lower_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), lo);
                auto hi_it = std::upper_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), hi);
                size_t span = (hi_it > lo_it) ? static_cast<size_t>(hi_it - lo_it) : 0;
                if (span == 0) continue;
                size_t step = std::max<size_t>(1, span / QUOTA[b]);
                for (size_t off = 0; off < span; off += step) r1_moduli.push_back(*(lo_it + static_cast<ptrdiff_t>(off)));
            }
        }
    }

    push_node(BNode{T, 0, approx_h(T), -1, -1, 0, 0, 0, 0, 0});
    int div_roots = 0;
    for (i64 d : ws.v_sorted) {
        if (d < 2 || d > 32) continue;
        i128 xd = static_cast<i128>(T) * d;
        if (xd > vl) break;
        i64 xv = static_cast<i64>(xd);
        push_node(BNode{xv, 1, 1.0 + approx_h(xv), 0, -1, 6, d, 0, 0, 0});
        if (++div_roots >= 4) break;
    }
    std::sort(pre_seeds.begin(), pre_seeds.end(), [&](const PreSeed& a, const PreSeed& b) {
        return (a.base_cost + approx_h(a.val)) < (b.base_cost + approx_h(b.val));
    });
    for (size_t i = 0; i < pre_seeds.size() && i < 48; ++i) {
        const auto& ps = pre_seeds[i];
        push_node(BNode{ps.val, ps.base_cost, ps.base_cost + approx_h(ps.val), -1, static_cast<int>(i), 1, 0, 0, 0, 0});
    }

    for (int g = 0; g < max_g && g + 1 < std::min(budget, best.best_cost); ++g) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        auto& cur_layer = layers[static_cast<size_t>(g)];
        if (cur_layer.empty()) continue;
        if (static_cast<int>(cur_layer.size()) > opts.beam_w) {
            std::vector<int> kept; kept.reserve(static_cast<size_t>(opts.beam_w));
            std::unordered_set<int> used_ids; used_ids.reserve(static_cast<size_t>(opts.beam_w) * 2);
            int q_f = (opts.beam_w * 70) / 100, q_s = (opts.beam_w * 20) / 100;
            std::sort(cur_layer.begin(), cur_layer.end(), [&](int a, int b) {
                return (pool[a].f != pool[b].f) ? (pool[a].f < pool[b].f) : (pool[a].val < pool[b].val);
            });
            for (int id : cur_layer) { if (static_cast<int>(kept.size()) >= q_f) break; if (used_ids.insert(id).second) kept.push_back(id); }
            std::sort(cur_layer.begin(), cur_layer.end(), [&](int a, int b) { return pool[a].val < pool[b].val; });
            int added_s = 0;
            for (int id : cur_layer) { if (added_s >= q_s || static_cast<int>(kept.size()) >= opts.beam_w) break; if (used_ids.insert(id).second) { kept.push_back(id); ++added_s; } }
            std::array<int, 64> bcnt{};
            for (int id : cur_layer) {
                if (static_cast<int>(kept.size()) >= opts.beam_w) break;
                int b = bitlen64(pool[id].val);
                if (b < 64 && bcnt[b] < 3 && used_ids.insert(id).second) { kept.push_back(id); ++bcnt[b]; }
            }
            cur_layer = std::move(kept);
        }

        const size_t nv = ws.avail_vals.size();
        for (size_t li = 0; li < cur_layer.size(); ++li) {
            if ((li & 31ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
            if (g + 2 > std::min(budget, best.best_cost)) break;
            int pid = cur_layer[li]; i64 x = pool[static_cast<size_t>(pid)].val;
            if (li < 140) {
                TwoOpHit h2 = check_2op_on_ws(x, ws, vl);
                if (h2.found) { std::vector<ChainStep> pref; emit_2op_steps(ws, x, h2, pref); best.consider_raw(ws, T, vl, budget, recon(pid, pref)); }
            }
            if (li < 16 && g + 3 < std::min(budget, best.best_cost) && x < (1LL << 46)) {
                std::vector<ChainStep> pref3;
                if (check_3op_leaf_fast(x, ws, vl, fcache, pref3)) best.consider_raw(ws, T, vl, budget, recon(pid, pref3));
            }
        }
        for (size_t li = 0; li < cur_layer.size(); ++li) {
            if ((li & 31ULL) == 0 && std::chrono::steady_clock::now() >= deadline) break;
            if (g + 1 >= std::min(budget, best.best_cost)) break;
            int pid = cur_layer[li]; i64 x = pool[static_cast<size_t>(pid)].val;
            if ((x & 1LL) == 0 && x >= 2) push_node(BNode{x / 2, g + 1, g + 1 + approx_h(x / 2), pid, -1, 8, 0, 0, 0, 0});
            if (x >= 4) {
                i64 sq = exact_isqrt(x);
                if (sq > 1 && static_cast<i128>(sq) * sq == x) push_node(BNode{sq, g + 1, g + 1 + approx_h(sq), pid, -1, 9, 0, 0, 0, 0});
            }
            if (!ws.v_sorted.empty()) {
                auto it = std::lower_bound(ws.v_sorted.begin(), ws.v_sorted.end(), x);
                auto tv = [&](i64 v) {
                    if (x > v) push_node(BNode{x - v, g + 1, g + 1 + approx_h(x - v), pid, -1, 2, v, 0, 0, 0});
                    else if (v > x) push_node(BNode{v - x, g + 1, g + 1 + approx_h(v - x), pid, -1, 4, v, 0, 0, 0});
                    if (static_cast<i128>(x) + v <= vl && static_cast<i128>(x) + v <= static_cast<i128>(x) * 2) {
                        push_node(BNode{x + v, g + 1, g + 1 + approx_h(x + v), pid, -1, 3, v, 0, 0, 0});
                    }
                };
                if (it != ws.v_sorted.end()) { tv(*it); if (it + 1 != ws.v_sorted.end()) tv(*(it + 1)); }
                if (it != ws.v_sorted.begin()) { --it; tv(*it); if (it != ws.v_sorted.begin()) tv(*(it - 1)); }
                for (size_t i = 0; i < ws.v_sorted.size() && ws.v_sorted[i] <= 256 && i < 14; ++i) {
                    i64 sv = ws.v_sorted[i];
                    if (sv < x && (((x - sv) & 1LL) == 0 || sv <= 16)) tv(sv);
                }
            }
            for (size_t i = 0; i < nv; ++i) {
                i64 u = ws.avail_vals[i];
                if (u < 2) continue;
                if ((x % u) == 0 && x > u) push_node(BNode{x / u, g + 1, g + 1 + approx_h(x / u), pid, -1, 5, u, 0, 0, 0});
                else if (u > x && (u % x) == 0) push_node(BNode{u / x, g + 1, g + 1 + approx_h(u / x), pid, -1, 7, u, 0, 0, 0});
                else if (u < x && li < 64 && g + 3 < std::min(budget, best.best_cost)) {
                    i64 q0 = x / u, r0 = x - q0 * u; uint32_t pk = 0;
                    if (r0 > 0) {
                        if (ws.find_r1(r0, pk)) push_node(BNode{q0, g + 3, g + 3 + approx_h(q0), pid, -1, 16, u, r0, pk, 0});
                        if (r0 < x / 2 && ws.find_r1(q0, pk)) push_node(BNode{r0, g + 3, g + 3 + approx_h(r0), pid, -1, 18, u, q0, pk, 0});
                        i64 q1 = q0 + 1, r1r = u - r0;
                        if (static_cast<i128>(q1) * u <= vl) {
                            if (ws.find_r1(r1r, pk)) push_node(BNode{q1, g + 3, g + 3 + approx_h(q1), pid, -1, 17, u, r1r, pk, 0});
                            if (r1r < x / 2 && ws.find_r1(q1, pk)) push_node(BNode{r1r, g + 3, g + 3 + approx_h(r1r), pid, -1, 19, u, q1, pk, 0});
                        }
                    }
                }
                if (li < 24 && g <= 3 && u <= 16 && static_cast<i128>(x) * u <= vl) {
                    push_node(BNode{x * u, g + 1, g + 1 + approx_h(x * u) + 0.3, pid, -1, 6, u, 0, 0, 0});
                }
            }
            if (li < 64 && g + 2 < std::min(budget, best.best_cost) && !vmod.div_vals.empty()) {
                size_t d_lim = (li < 24) ? vmod.div_vals.size() : std::min<size_t>(vmod.div_vals.size(), 48);
                for (size_t di = 0; di < d_lim; ++di) {
                    i64 d = vmod.div_vals[di];
                    if (d < 2 || d > x) continue;
                    uint32_t xm = static_cast<uint32_t>(static_cast<u64>(x) % static_cast<u64>(d));
                    uint32_t nxm = (xm == 0U) ? 0U : static_cast<uint32_t>(static_cast<u64>(d) - xm);
                    vmod.for_each_rem(di, xm, [&](uint16_t vi) {
                        i64 v = ws.avail_vals[vi];
                        if (x > v) { i64 xp = (x - v) / d; if (xp >= 1 && xp < x) push_node(BNode{xp, g + 2, g + 2 + approx_h(xp), pid, -1, 10, d, v, 0, 0}); }
                        else if (v > x) { i64 xp = (v - x) / d; if (xp >= 1 && xp < x) push_node(BNode{xp, g + 2, g + 2 + approx_h(xp), pid, -1, 11, d, v, 0, 0}); }
                    });
                    vmod.for_each_rem(di, nxm, [&](uint16_t vi) {
                        i64 v = ws.avail_vals[vi]; i128 s = static_cast<i128>(x) + v;
                        if (s <= vl) { i64 xp = static_cast<i64>(s / d); if (xp >= 1 && xp < x) push_node(BNode{xp, g + 2, g + 2 + approx_h(xp), pid, -1, 12, d, v, 0, 0}); }
                    });
                }
            }
            if (li < 12 && x > 256 && g + 3 < std::min(budget, best.best_cost) && !r1_moduli.empty()) {
                for (i64 M : r1_moduli) {
                    if (M >= x) break;
                    i64 q0 = x / M; if (q0 < 2) continue;
                    i64 r0 = x - q0 * M; uint32_t mpk = 0, rpk = 0;
                    if (r0 == 0) { if (ws.find_r1(M, mpk)) push_node(BNode{q0, g + 2, g + 2 + approx_h(q0), pid, -1, 20, M, 0, mpk, 0}); continue; }
                    if (ws.has_v(r0)) { if (ws.find_r1(M, mpk)) push_node(BNode{q0, g + 3, g + 3 + approx_h(q0), pid, -1, 21, M, r0, mpk, 0}); }
                    else if (g + 4 < std::min(budget, best.best_cost) && ws.find_r1(r0, rpk) && ws.find_r1(M, mpk)) {
                        push_node(BNode{q0, g + 4, g + 4 + approx_h(q0), pid, -1, 23, M, r0, mpk, rpk});
                    }
                    i64 q1 = q0 + 1, r1r = M - r0;
                    if (static_cast<i128>(q1) * M <= vl) {
                        if (ws.has_v(r1r)) { if (ws.find_r1(M, mpk)) push_node(BNode{q1, g + 3, g + 3 + approx_h(q1), pid, -1, 22, M, r1r, mpk, 0}); }
                        else if (g + 4 < std::min(budget, best.best_cost) && ws.find_r1(r1r, rpk) && ws.find_r1(M, mpk)) {
                            push_node(BNode{q1, g + 4, g + 4 + approx_h(q1), pid, -1, 24, M, r1r, mpk, rpk});
                        }
                    }
                }
            }
            if (li < 8 && x >= (1LL << 24) && g + 4 < std::min(budget, best.best_cost) && !ws.r1_sorted.empty()) {
                i64 rt = exact_isqrt(x);
                auto it = std::lower_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), rt);
                auto cm = [&](i64 M) {
                    if (M < 16 || M >= x) return;
                    i64 q = (x + M / 2) / M; if (q < 2) return;
                    i128 prod = static_cast<i128>(q) * M; if (prod > vl) return;
                    i64 rem = static_cast<i64>(prod > x ? (prod - x) : (x - prod));
                    uint32_t mpk = 0, qpk = 0;
                    if (rem == 0) { if (ws.find_r1(M, mpk)) push_node(BNode{q, g + 2, g + 2 + approx_h(q), pid, -1, 20, M, 0, mpk, 0}); return; }
                    if (rem >= x / 64) return;
                    if (ws.has_v(q)) { if (ws.find_r1(M, mpk)) push_node(BNode{rem, g + 3, g + 3 + approx_h(rem), pid, -1, static_cast<uint8_t>(prod < x ? 18 : 19), q, M, mpk, 0}); }
                    else if (ws.find_r1(q, qpk) && ws.find_r1(M, mpk)) push_node(BNode{rem, g + 4, g + 4 + approx_h(rem), pid, -1, static_cast<uint8_t>(prod < x ? 25 : 26), M, q, mpk, qpk});
                };
                auto jt = it;
                for (int k = 0; k < 36 && jt != ws.r1_sorted.end(); ++k, ++jt) cm(*jt);
                jt = it;
                for (int k = 0; k < 36 && jt != ws.r1_sorted.begin(); ++k) { --jt; cm(*jt); }
            }
            if (li < 40 && g + 2 < std::min(budget, best.best_cost) && !ws.r1_sorted.empty()) {
                auto it = std::lower_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), x);
                auto tr = [&](i64 r1) {
                    if (r1 == x) return;
                    uint32_t pk = 0; if (!ws.find_r1(r1, pk)) return;
                    if (x > r1 && x - r1 < x / 2) push_node(BNode{x - r1, g + 2, g + 2 + approx_h(x - r1), pid, -1, 13, r1, 0, pk, 0});
                    else if (r1 > x && r1 - x < x / 2) push_node(BNode{r1 - x, g + 2, g + 2 + approx_h(r1 - x), pid, -1, 15, r1, 0, pk, 0});
                };
                if (it != ws.r1_sorted.end()) { tr(*it); if (it + 1 != ws.r1_sorted.end()) tr(*(it + 1)); }
                if (it != ws.r1_sorted.begin()) { --it; tr(*it); if (it != ws.r1_sorted.begin()) tr(*(it - 1)); }
            }
        }
    }
    if (best.best_chain.empty()) {
        auto fb = build_fallback_chain(T, ws, vl);
        std::vector<ChainStep> clean;
        if (finalize_chain(ws, T, vl, fb, clean) < INF_INT) return clean;
    }
    return best.best_chain;
}

// Fast direct helper for deriving a constant c (multiplier m or residual |e|) relative to ws
static std::vector<ChainStep> derive_const_fast(
    i64 c, const VhubWorkspace& ws, i64 vl, int budget, FactorCache& fcache,
    const DeriveOpts& dopts, std::chrono::steady_clock::time_point deadline) {
    if (c <= 0 || ws.has_v(c)) return {};
    uint32_t pk = 0;
    if (ws.find_r1(c, pk)) {
        std::vector<ChainStep> out; emit_r1_step(ws, pk, c, out);
        std::vector<ChainStep> cl;
        if (finalize_chain(ws, c, vl, out, cl) <= budget) return cl;
    }
    if (ws.r2_small.valid && ws.r2_small.built_sig == ws.state_sig && ws.r2_small.contains(c)) {
        std::vector<ChainStep> out;
        if (emit_r2_small_steps(ws, c, out)) {
            std::vector<ChainStep> cl;
            if (finalize_chain(ws, c, vl, out, cl) <= budget) return cl;
        }
    }
    if (dopts.boot && c <= BootstrapCatalog::MAX_VAL && dopts.boot->has(c)) {
        std::vector<ChainStep> rec, cl;
        if (dopts.boot->extract_recipe(c, rec) && finalize_chain(ws, c, vl, rec, cl) <= budget) return cl;
    }
    DeriveOpts sub = dopts;
    sub.beam_w = std::min(sub.beam_w, 160);
    sub.r1_sorted_cap = std::min<size_t>(sub.r1_sorted_cap, 12000);
    sub.r1_scan_cap = std::min<size_t>(sub.r1_scan_cap, 3000);
    sub.enable_cong_r1 = false;
    sub.enable_shift_factor = false;
    return derive_on_vdag(c, ws, vl, budget, fcache, sub, deadline);
}

// Try direct T*d = m*H + e (with optional affine R) and compare against full derive_on_vdag(T)
static std::vector<ChainStep> derive_from_hub(
    i64 T, i64 H, i64 m, int d, i64 e_signed, i64 affine_R,
    const VhubWorkspace& ws, i64 vl, int budget,
    FactorCache& fcache, const DeriveOpts& dopts,
    std::chrono::steady_clock::time_point deadline) {
    if (ws.has_v(T)) return {};
    BestChainTracker best;
    best.bp_by_val = dopts.bp_by_val;
    best.penalize_nonhub_fo1 = dopts.penalize_nonhub_fo1;

    // 1. Direct hub formula: if ws has H, build m*H + e (or (m*H + e)/d)
    if (H > 0 && ws.has_v(H)) {
        i128 X128 = static_cast<i128>(T) * d;
        if (X128 >= 1 && X128 <= vl && m >= 1) {
            i64 X = static_cast<i64>(X128);
            i128 prod128 = static_cast<i128>(m) * H;
            if (prod128 >= 1 && prod128 <= vl) {
                i64 prod = static_cast<i64>(prod128);
                i64 abs_e = (e_signed >= 0) ? e_signed : -e_signed;
                if (prod + e_signed == X) {
                    std::vector<ChainStep> raw;
                    bool ok = true;
                    if (m > 1 && !ws.has_v(m)) {
                        if (m == 2) raw.push_back(ChainStep{prod, H, H, OP_ADD});
                        else {
                            auto cm = derive_const_fast(m, ws, vl, std::min(budget, 8), fcache, dopts, deadline);
                            if (cm.empty()) ok = false;
                            else { raw.insert(raw.end(), cm.begin(), cm.end()); raw.push_back(ChainStep{prod, m, H, OP_MUL}); }
                        }
                    } else if (m > 1) {
                        raw.push_back(ChainStep{prod, m, H, OP_MUL});
                    }
                    if (ok && abs_e > 0) {
                        if (!ws.has_v(abs_e)) {
                            auto ce = derive_const_fast(abs_e, ws, vl, std::min(budget, 10), fcache, dopts, deadline);
                            if (ce.empty()) ok = false;
                            else raw.insert(raw.end(), ce.begin(), ce.end());
                        }
                        if (ok) raw.push_back(ChainStep{X, prod, abs_e, (e_signed >= 0) ? OP_ADD : OP_SUB});
                    }
                    if (ok && d > 1) {
                        if (!ws.has_v(d)) {
                            auto cd = derive_const_fast(d, ws, vl, std::min(budget, 4), fcache, dopts, deadline);
                            if (cd.empty()) ok = false;
                            else raw.insert(raw.end(), cd.begin(), cd.end());
                        }
                        if (ok) raw.push_back(ChainStep{T, X, d, OP_DIV});
                    }
                    if (ok) best.consider_raw(ws, T, vl, budget, raw);
                }
            }
        }
        // Affine formula: T = m * H + affine_R
        if (affine_R > 0 && ws.has_v(affine_R) && T > affine_R && ((T - affine_R) % H) == 0) {
            i64 ma = (T - affine_R) / H;
            i64 prod = T - affine_R;
            std::vector<ChainStep> raw;
            bool ok = true;
            if (ma == 1) {
                raw.push_back(ChainStep{T, H, affine_R, OP_ADD});
            } else {
                if (!ws.has_v(ma)) {
                    if (ma == 2) raw.push_back(ChainStep{prod, H, H, OP_ADD});
                    else {
                        auto cm = derive_const_fast(ma, ws, vl, std::min(budget, 8), fcache, dopts, deadline);
                        if (cm.empty()) ok = false;
                        else { raw.insert(raw.end(), cm.begin(), cm.end()); raw.push_back(ChainStep{prod, ma, H, OP_MUL}); }
                    }
                } else {
                    raw.push_back(ChainStep{prod, ma, H, OP_MUL});
                }
                if (ok) raw.push_back(ChainStep{T, prod, affine_R, OP_ADD});
            }
            if (ok) best.consider_raw(ws, T, vl, budget, raw);
        }
    }

    // 2. Compare against full derive_on_vdag (capped at best.best_cost if direct already found a short chain!)
    int vdag_budget = std::min(budget, best.best_cost);
    if (vdag_budget > 1 && std::chrono::steady_clock::now() < deadline) {
        auto vch = derive_on_vdag(T, ws, vl, vdag_budget, fcache, dopts, deadline);
        if (!vch.empty()) best.consider_raw(ws, T, vl, budget, vch);
    }
    return best.best_chain;
}

// ============================================================================
// 7. Core Component 1 & 2: Sorted Quotient-Collision Virtual Hubs & 2-Level Tree
// ============================================================================

struct VirtualHub {
    i64 H = 0;
    i64 affine_R = 0;
    double net_gain = -1e9;
    u64 cluster_mask = 0;
    std::vector<int> members;
    std::vector<i64> m_list;
    std::vector<i64> e_list;   // signed: T_r * d_r - m_r * H
    std::vector<int> d_list;
    uint8_t source = 0;        // 0: Gen A, 1: Gen B, 2: GCD/DiffGCD/Additive/Bilinear
};

struct TwoLevelHub {
    i64 G = 0;
    double net_gain = -1e9;
    u64 union_mask = 0;
    std::vector<VirtualHub> level1_hubs;
    std::vector<i64> a_list;
    std::vector<i64> u_list;   // signed: H_r - a_r * G
};

struct VhubSearchResult {
    std::vector<VirtualHub> primary;       // top <= 24 non-redundant positive-gain hubs
    std::vector<VirtualHub> level1_pool;   // up to 48 hubs with bitlen(H) >= 32 for recursive Level-2
    std::vector<TwoLevelHub> two_level;    // top <= 8 2-level G -> H -> T hubs
};

struct QEntry {
    i64 H = 0;
    int tidx = 0;
    int d = 1;
    i64 m = 0;
    float cost_m = 0.0f;
};

static VhubSearchResult find_virtual_hubs(
    const Puzzle& p,
    const std::vector<i64>& T_list,
    const std::vector<double>& est_no_H,
    const VhubWorkspace& ws,
    const BootstrapCatalog& boot,
    FactorCache& fcache,
    const VhubOpts& opts,
    int recursion_depth = 0) {
    VhubSearchResult out;
    const int NT = static_cast<int>(T_list.size());
    if (NT < 2) return out;
    const i64 vl = p.value_limit;
    i64 max_T = 0;
    for (i64 T : T_list) if (T > max_T) max_T = T;
    const int max_bits = bitlen64(max_T);

    std::unordered_set<i64> sv_set(p.starting_values.begin(), p.starting_values.end());
    std::unordered_set<i64> t_set(T_list.begin(), T_list.end());

    // Pre-cache small integer costs [0..4096]
    std::vector<float> small_cost(4097, 3.5f);
    small_cost[0] = 0.0f;
    small_cost[1] = ws.has_v(1) ? 0.0f : (ws.contains_r1(1) ? 1.0f : (boot.has(1) ? static_cast<float>(boot.cost_est(1)) : 1.0f));
    for (int m = 2; m <= 4096; ++m) {
        if (ws.has_v(m)) small_cost[m] = 0.0f;
        else if (ws.contains_r1(m)) small_cost[m] = 1.0f;
        else if (boot.has(m)) small_cost[m] = static_cast<float>(boot.cost_est(m));
        else small_cost[m] = static_cast<float>(std::max(2.0, bitlen64(m) / 4.8));
    }

    auto cost_m_fn = [&](i64 m) -> double {
        if (m <= 1) return 0.0;
        if (m == 2 && !ws.has_v(2)) return 0.0;  // H + H needs no multiplier reg!
        if (m <= 4096) return static_cast<double>(small_cost[static_cast<size_t>(m)]);
        return est_val_cost_fast(m, ws, boot);
    };

    auto eval_err_cost = [&](i64 abse, bool deep_check) -> double {
        if (abse == 0) return 0.0;
        if (ws.has_v(abse)) return 0.0;
        if (ws.contains_r1(abse)) return 1.0;
        if (ws.r2_small.valid && ws.r2_small.built_sig == ws.state_sig && ws.r2_small.contains(abse)) return 2.0;
        if (abse <= 4096) return static_cast<double>(small_cost[static_cast<size_t>(abse)]);
        if (deep_check && check_2op_on_ws(abse, ws, vl).found) return 2.0;
        return std::max(2.5, static_cast<double>(bitlen64(abse)) / 5.2 + 0.5);
    };

    std::vector<VirtualHub> cand_primary;
    std::vector<VirtualHub> cand_l1;
    cand_primary.reserve(512);
    cand_l1.reserve(256);

    auto score_and_push = [&](i64 H_star, i64 affine_R, const std::vector<int>& mems,
                              const std::vector<i64>& ms, const std::vector<int>& ds,
                              const std::vector<float>& cms, uint8_t src, i64 max_e, bool deep_err) {
        if (H_star < 64 || H_star > vl) return;
        if (sv_set.count(H_star)) return;
        const size_t k_in = mems.size();
        if (k_in < 2) return;
        double cH = est_val_cost_fast(H_star, ws, boot);
        if (t_set.count(H_star) && !ws.has_v(H_star)) {
            // H itself IS a target, so materializing H gets paid back by covering it!
        }

        VirtualHub vh;
        vh.H = H_star;
        vh.affine_R = affine_R;
        vh.source = src;
        double sum_no_H = 0.0, sum_with_H = cH;
        if (affine_R > 0) sum_with_H += est_val_cost_fast(affine_R, ws, boot);

        for (size_t r = 0; r < k_in; ++r) {
            int ti = mems[r];
            i64 m = ms[r];
            int d = ds[r];
            i128 prod = static_cast<i128>(m) * H_star;
            if (prod < 1 || prod > vl) continue;
            i128 X = static_cast<i128>(T_list[ti]) * d;
            if (X < 1 || X > vl) continue;
            i128 e128 = X - prod;
            i128 abse128 = (e128 < 0) ? -e128 : e128;
            if (abse128 > max_e) continue;
            i64 e_val = static_cast<i64>(e128);
            i64 abse = static_cast<i64>(abse128);

            double c_m = static_cast<double>(cms[r]);
            if (m == 1) c_m = 0.0;
            double step_c = 0.0;
            if (m == 1) {
                if (e_val != 0) step_c += 1.0 + eval_err_cost(abse, deep_err);
                else if (d == 1 && T_list[ti] == H_star) step_c = 0.0;
            } else {
                step_c = c_m + 1.0 + (e_val != 0 ? (1.0 + eval_err_cost(abse, deep_err)) : 0.0);
            }
            if (d > 1) step_c += 1.0 + eval_err_cost(d, false);

            sum_no_H += est_no_H[ti];
            sum_with_H += step_c;
            vh.members.push_back(ti);
            vh.m_list.push_back(m);
            vh.e_list.push_back(e_val);
            vh.d_list.push_back(d);
            if (ti < 64) vh.cluster_mask |= (1ULL << ti);
        }
        if (vh.members.size() < 2) return;
        vh.net_gain = sum_no_H - sum_with_H;
        if (vh.net_gain > 0.25) cand_primary.push_back(vh);
        if (recursion_depth == 0 && bitlen64(H_star) >= 32 && vh.net_gain >= -2.5) {
            cand_l1.push_back(std::move(vh));
        }
    };

    // Helper: run sliding-window cluster extraction over sorted entries
    auto sweep_entries = [&](std::vector<QEntry>& entries, i64 e_lim, int max_win, uint8_t src, bool is_gen_b) {
        if (entries.size() < 2) return;
        std::sort(entries.begin(), entries.end(), [](const QEntry& a, const QEntry& b) {
            return a.H < b.H;
        });
        const size_t n = entries.size();
        std::unordered_set<u64> seen_win;
        seen_win.reserve(1024);
        std::vector<int> mems; mems.reserve(16);
        std::vector<i64> ms; ms.reserve(16);
        std::vector<int> ds; ds.reserve(16);
        std::vector<float> cms; cms.reserve(16);

        for (size_t i = 0; i < n; ++i) {
            const i64 H0 = entries[i].H;
            const i64 m0 = entries[i].m;
            const i64 h_span = is_gen_b ? std::max<i64>(2, (1LL << 22) / std::max<i64>(1, m0)) : e_lim;
            // Quick skip if next entry is already out of window
            if (i + 1 >= n || entries[i + 1].H - H0 > h_span) continue;

            // Collect best entry per distinct target in window
            mems.clear(); ms.clear(); ds.clear(); cms.clear();
            std::vector<i64> errs; errs.reserve(16);
            mems.push_back(entries[i].tidx);
            ms.push_back(m0);
            ds.push_back(entries[i].d);
            cms.push_back(entries[i].cost_m);
            i128 e0 = static_cast<i128>(T_list[entries[i].tidx]) * entries[i].d - static_cast<i128>(m0) * H0;
            errs.push_back(static_cast<i64>(e0 < 0 ? -e0 : e0));

            size_t lim_j = std::min(n, i + 1 + static_cast<size_t>(max_win));
            for (size_t j = i + 1; j < lim_j; ++j) {
                const auto& ej = entries[j];
                if (ej.H - H0 > h_span) break;
                i128 prod = static_cast<i128>(ej.m) * H0;
                if (prod < 1 || prod > vl) continue;
                i128 X = static_cast<i128>(T_list[ej.tidx]) * ej.d;
                i128 diff = X - prod;
                i128 abse = (diff < 0) ? -diff : diff;
                if (abse > e_lim) {
                    if (!is_gen_b) continue;
                    // For Gen B, allow exact residual in V/R1/R2 even if > e_lim
                    if (abse > (1LL << 28)) continue;
                    i64 av = static_cast<i64>(abse);
                    if (!ws.has_v(av) && !ws.contains_r1(av) &&
                        !(ws.r2_small.valid && ws.r2_small.built_sig == ws.state_sig && ws.r2_small.contains(av))) continue;
                }
                i64 ae = static_cast<i64>(abse);
                int found_pos = -1;
                for (size_t r = 0; r < mems.size(); ++r) {
                    if (mems[r] == ej.tidx) { found_pos = static_cast<int>(r); break; }
                }
                if (found_pos < 0) {
                    mems.push_back(ej.tidx);
                    ms.push_back(ej.m);
                    ds.push_back(ej.d);
                    cms.push_back(ej.cost_m);
                    errs.push_back(ae);
                } else if (ae < errs[static_cast<size_t>(found_pos)]) {
                    ms[static_cast<size_t>(found_pos)] = ej.m;
                    ds[static_cast<size_t>(found_pos)] = ej.d;
                    cms[static_cast<size_t>(found_pos)] = ej.cost_m;
                    errs[static_cast<size_t>(found_pos)] = ae;
                }
            }
            if (mems.size() < 2) continue;
            u64 cmask = 0;
            for (int ti : mems) if (ti < 64) cmask |= (1ULL << ti);
            u64 sig = splitmix64(cmask ^ splitmix64(static_cast<u64>(H0 >> (is_gen_b ? 0 : 8))));
            if (!seen_win.insert(sig).second) continue;

            // Compute weighted least-squares H_wls (overflow-safe: skip if any m > 2^45)
            bool wls_ok = true;
            i128 num = 0, den = 0;
            for (size_t r = 0; r < mems.size(); ++r) {
                if (ms[r] > (1LL << 45)) { wls_ok = false; break; }
                i128 mr = ms[r];
                num += mr * (static_cast<i128>(T_list[mems[r]]) * ds[r]);
                den += mr * mr;
            }
            i64 H_wls = (wls_ok && den > 0) ? static_cast<i64>((num + den / 2) / den) : H0;
            // Score both exact anchor H0 and WLS H_wls
            i64 max_e_chk = is_gen_b ? (1LL << 28) : e_lim;
            score_and_push(H0, 0, mems, ms, ds, cms, src, max_e_chk, !is_gen_b);
            if (H_wls != H0 && H_wls >= 64) {
                score_and_push(H_wls, 0, mems, ms, ds, cms, src, max_e_chk, !is_gen_b);
            }
            // Also test exact anchor for largest multiplier member
            size_t best_mi = 0;
            for (size_t r = 1; r < mems.size(); ++r) if (ms[r] > ms[best_mi]) best_mi = r;
            i64 H_anc = static_cast<i64>((static_cast<i128>(T_list[mems[best_mi]]) * ds[best_mi] + ms[best_mi] / 2) / ms[best_mi]);
            if (H_anc != H0 && H_anc != H_wls && H_anc >= 64) {
                score_and_push(H_anc, 0, mems, ms, ds, cms, src, max_e_chk, false);
            }
        }
    };

    // --- Generator A: True-Hub Small-Integer Scan (m in 1..4096, d in 1..4) ---
    if (opts.enable_gen_a) {
        std::vector<QEntry> entries;
        entries.reserve(static_cast<size_t>(NT) * 4200);
        for (int i = 0; i < NT; ++i) {
            i64 T = T_list[i];
            for (int m = 1; m <= 4096; ++m) {
                i64 H = (T + (m >> 1)) / m;
                if (H < 64) break;
                entries.push_back(QEntry{H, i, 1, m, small_cost[static_cast<size_t>(m)]});
            }
            if (recursion_depth == 0) {
                for (int d = 2; d <= 4; ++d) {
                    i128 Td = static_cast<i128>(T) * d;
                    if (Td > vl) break;
                    for (int m = 1; m <= 512; ++m) {
                        if (fast_gcd(m, d) != 1) continue;
                        i64 H = static_cast<i64>((Td + (m >> 1)) / m);
                        if (H < 64) break;
                        entries.push_back(QEntry{H, i, d, m, small_cost[static_cast<size_t>(m)]});
                    }
                }
            }
        }
        sweep_entries(entries, 65536LL, 48, 0, false);
    }

    // --- Generator B: Birthday-Paradox Dictionary-Multiplier Scan ---
    if (opts.enable_gen_b && max_T >= 256 * 64) {
        ws.ensure_sorted(36000, 10000);
        struct MCand { i64 m; float cm; };
        std::vector<MCand> m_list;
        m_list.reserve(86000);
        std::unordered_set<i64> m_seen;
        m_seen.reserve(32768);

        const i64 m_hi = max_T / 256;
        // 1. All V_avail multipliers in [64 .. m_hi] (cost = 0)
        for (i64 v : ws.avail_vals) {
            if (v >= 64 && v <= m_hi && m_seen.insert(v).second) m_list.push_back(MCand{v, 0.0f});
        }
        // 2. Stratified R1 multipliers up to 25,000 total (cost = 1)
        const size_t vr1_cap = 25000;
        if (!ws.r1_sorted.empty()) {
            auto lo_it = std::lower_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), 64LL);
            auto hi_it = std::upper_bound(ws.r1_sorted.begin(), ws.r1_sorted.end(), m_hi);
            size_t span = (hi_it > lo_it) ? static_cast<size_t>(hi_it - lo_it) : 0;
            size_t quota = (vr1_cap > m_list.size()) ? (vr1_cap - m_list.size()) : 0;
            if (span > 0 && quota > 0) {
                size_t stride = (span > quota) ? ((span + quota - 1) / quota) : 1;
                for (size_t off = 0; off < span && m_list.size() < vr1_cap; off += stride) {
                    i64 mv = *(lo_it + static_cast<ptrdiff_t>(off));
                    if (m_seen.insert(mv).second) m_list.push_back(MCand{mv, 1.0f});
                }
            }
        }
        // 3. Compact R2Small multipliers (up to 60,000) when max_bits >= 44 and recursion_depth == 0
        if (recursion_depth == 0 && max_bits >= 44 && opts.r2_small_cap > 0) {
            const auto& r2 = ws.ensure_r2_small(opts.r2_small_cap, max_bits);
            const size_t r2_add_cap = static_cast<size_t>(std::min(opts.r2_small_cap, 60000));
            size_t added = 0;
            for (const auto& rec : r2.recs) {
                if (added >= r2_add_cap) break;
                if (rec.val >= 256 && rec.val <= m_hi) {
                    m_list.push_back(MCand{rec.val, 2.0f});
                    ++added;
                }
            }
        }

        // Enforce <= 1,400,000 total emitted entries for < 15 ms sort
        const size_t max_entries = (recursion_depth == 0) ? 1400000ULL : 400000ULL;
        const size_t max_m = std::max<size_t>(1, max_entries / static_cast<size_t>(NT));
        if (m_list.size() > max_m) {
            std::vector<MCand> sub;
            sub.reserve(max_m);
            double step = static_cast<double>(m_list.size()) / static_cast<double>(max_m);
            for (size_t k = 0; k < max_m; ++k) sub.push_back(m_list[static_cast<size_t>(k * step)]);
            m_list.swap(sub);
        }

        std::vector<QEntry> entries;
        entries.reserve(std::min(max_entries, m_list.size() * static_cast<size_t>(NT)));
        const i64 H_hi = max_T / 4;
        for (int i = 0; i < NT; ++i) {
            i64 T = T_list[i];
            for (const auto& mc : m_list) {
                i64 m = mc.m;
                if (static_cast<i128>(m) * 256 > T) continue;
                i64 H = static_cast<i64>((static_cast<i128>(T) + (m >> 1)) / m);
                if (H >= 256 && H <= H_hi && static_cast<i128>(m) * H <= vl) {
                    entries.push_back(QEntry{H, i, 1, m, mc.cm});
                }
            }
        }
        sweep_entries(entries, 65536LL, 12, 1, true);
    }

    // --- Auxiliary Hubs: Pairwise GCD, Diff-GCD Affine, |Ti-Tj|, Smooth Bilinear ---
    if (recursion_depth == 0) {
        std::unordered_set<i64> tested_H;
        tested_H.reserve(1024);

        auto try_gcd_hub = [&](i64 H, i64 R_aff) {
            if (H < 64 || H > vl || sv_set.count(H) || !tested_H.insert(H).second) return;
            std::vector<int> mems; std::vector<i64> ms; std::vector<int> ds; std::vector<float> cms;
            for (int k = 0; k < NT; ++k) {
                i64 T = T_list[k];
                if (R_aff > 0) {
                    if (T > R_aff && ((T - R_aff) % H) == 0) {
                        i64 m = (T - R_aff) / H;
                        if (m >= 1 && m <= 65536) {
                            mems.push_back(k); ms.push_back(m); ds.push_back(1);
                            cms.push_back(static_cast<float>(cost_m_fn(m)));
                        }
                    }
                } else {
                    if (T + 65536 < H) continue;
                    i64 m = (T + H / 2) / H;
                    if (m < 1 || m > 4096) continue;
                    i128 e = static_cast<i128>(T) - static_cast<i128>(m) * H;
                    if (e < 0) e = -e;
                    if (e <= 65536) {
                        mems.push_back(k); ms.push_back(m); ds.push_back(1);
                        cms.push_back(static_cast<float>(cost_m_fn(m)));
                    }
                }
            }
            if (mems.size() >= 2) score_and_push(H, R_aff, mems, ms, ds, cms, 2, R_aff > 0 ? 0 : 65536LL, true);
        };

        // Pairwise GCD >= 64
        for (int i = 0; i < NT; ++i) {
            for (int j = i + 1; j < NT; ++j) {
                i64 g = fast_gcd(T_list[i], T_list[j]);
                if (g >= 64) try_gcd_hub(g, 0);
            }
        }
        // Difference-GCD affine hubs m_i * H + R
        std::unordered_set<i64> diff_gcds;
        for (int i = 0; i < NT && diff_gcds.size() < 256; ++i) {
            for (int j = i + 1; j < NT && diff_gcds.size() < 256; ++j) {
                i64 d1 = std::abs(T_list[j] - T_list[i]);
                if (d1 < 64) continue;
                for (int k = j + 1; k < NT && diff_gcds.size() < 256; ++k) {
                    i64 g = fast_gcd(d1, std::abs(T_list[k] - T_list[i]));
                    if (g >= 64 && g <= vl) diff_gcds.insert(g);
                }
            }
        }
        for (i64 H : diff_gcds) {
            try_gcd_hub(H, 0);
            std::unordered_map<i64, int> rcnt;
            for (int k = 0; k < NT; ++k) ++rcnt[T_list[k] % H];
            for (const auto& [R, cnt] : rcnt) {
                if (cnt >= 3 && R > 0 && (H >= 1000 || cnt >= 4)) {
                    std::vector<int> mems; std::vector<i64> ms; std::vector<int> ds; std::vector<float> cms;
                    for (int k = 0; k < NT; ++k) {
                        if ((T_list[k] % H) == R && T_list[k] > R) {
                            i64 m = (T_list[k] - R) / H;
                            if (m >= 1 && m <= 65536) {
                                mems.push_back(k); ms.push_back(m); ds.push_back(1);
                                cms.push_back(static_cast<float>(cost_m_fn(m)));
                            }
                        }
                    }
                    if (mems.size() >= 3) score_and_push(H, R, mems, ms, ds, cms, 2, R, false);
                }
            }
        }
        // Smooth/Pollard's Rho bilinear atoms a_i * a_j
        std::unordered_map<i64, u64> fsup;
        const auto& sp4096 = small_primes_4096();
        std::vector<u64> srem(513);
        auto rec_fac = [&](u64 val, u64 tm) {
            if (val < 16) return;
            const auto& pf = fcache.factor(val, 140);
            std::vector<i64> atoms;
            for (size_t i = 0; i < pf.size();) {
                size_t j = i + 1;
                while (j < pf.size() && pf[j] == pf[i]) ++j;
                i128 cur = 1;
                for (int e = 1; e <= std::min<int>(static_cast<int>(j - i), 4); ++e) {
                    cur *= pf[i]; if (cur > vl) break;
                    if (cur >= 5) atoms.push_back(static_cast<i64>(cur));
                }
                i = j;
            }
            std::sort(atoms.begin(), atoms.end());
            atoms.erase(std::unique(atoms.begin(), atoms.end()), atoms.end());
            for (i64 a : atoms) fsup[a] |= tm;
            size_t lim = std::min<size_t>(atoms.size(), 8);
            for (size_t a = 0; a < lim; ++a) {
                for (size_t b = a + 1; b < lim; ++b) {
                    i128 prod = static_cast<i128>(atoms[a]) * atoms[b];
                    if (prod >= 64 && prod <= static_cast<i128>(vl)) fsup[static_cast<i64>(prod)] |= tm;
                }
            }
        };
        for (int k = 0; k < NT && k < 64; ++k) {
            u64 tm = (1ULL << k); i64 T = T_list[k];
            rec_fac(static_cast<u64>(T), tm);
            i64 lo = std::max<i64>(2, T - 256), hi = std::min<i64>(vl, T + 256);
            int len = static_cast<int>(hi - lo + 1);
            for (int i = 0; i < len; ++i) srem[i] = static_cast<u64>(lo + i);
            for (int pr : sp4096) {
                for (i64 x = ((lo + pr - 1) / pr) * pr; x <= hi; x += pr) {
                    u64& v = srem[static_cast<size_t>(x - lo)];
                    while (v % static_cast<u64>(pr) == 0) v /= static_cast<u64>(pr);
                }
            }
            std::vector<std::pair<u64, i64>> sh;
            for (int i = 0; i < len; ++i) {
                i64 x = lo + i; if (x == T) continue;
                i64 ae = std::abs(x - T);
                if (srem[i] == 1 || (ae <= 64 && srem[i] <= 65536ULL) || (ae <= 256 && srem[i] <= 4096ULL)) {
                    sh.push_back({srem[i] * 16ULL + static_cast<u64>(ae / 16), x});
                }
            }
            std::sort(sh.begin(), sh.end());
            for (size_t s = 0; s < std::min<size_t>(sh.size(), 2); ++s) rec_fac(static_cast<u64>(sh[s].second), tm);
        }
        for (const auto& [atom, msk] : fsup) {
            if (atom >= 64 && __builtin_popcountll(msk) >= 3) try_gcd_hub(atom, 0);
        }
    }

    // Deduplicate & select top 24 primary hubs + top 48 level-1 hubs (bitlen >= 32)
    auto dedup_select = [&](std::vector<VirtualHub>& cands, size_t max_out) -> std::vector<VirtualHub> {
        std::sort(cands.begin(), cands.end(), [](const VirtualHub& a, const VirtualHub& b) {
            if (a.net_gain != b.net_gain) return a.net_gain > b.net_gain;
            if (a.members.size() != b.members.size()) return a.members.size() > b.members.size();
            return a.H < b.H;
        });
        std::vector<VirtualHub> res;
        res.reserve(max_out);
        std::unordered_set<u64> seen_hm;
        std::unordered_map<u64, int> mask_cnt;
        for (auto& vh : cands) {
            u64 hm = splitmix64(vh.cluster_mask ^ splitmix64(static_cast<u64>(vh.H >> 4)));
            if (!seen_hm.insert(hm).second) continue;
            if (mask_cnt[vh.cluster_mask] >= 2) continue;
            ++mask_cnt[vh.cluster_mask];
            res.push_back(std::move(vh));
            if (res.size() >= max_out) break;
        }
        return res;
    };

    out.primary = dedup_select(cand_primary, 24);
    if (recursion_depth == 0) {
        out.level1_pool = dedup_select(cand_l1, 48);
        // Core Component 2: Recursive 2-Level Virtual-Hub Tree (G -> H -> T_i)
        if (out.level1_pool.size() >= 4) {
            std::vector<i64> h_list;
            std::vector<double> h_est;
            h_list.reserve(out.level1_pool.size());
            h_est.reserve(out.level1_pool.size());
            for (const auto& vh : out.level1_pool) {
                h_list.push_back(vh.H);
                h_est.push_back(est_val_cost_fast(vh.H, ws, boot));
            }
            auto l2_res = find_virtual_hubs(p, h_list, h_est, ws, boot, fcache, opts, 1);
            std::vector<TwoLevelHub> tl_cands;
            for (const auto& ghub : l2_res.primary) {
                if (ghub.members.size() < 2) continue;
                // Deduplicate target assignments across the covered Level-1 hubs
                std::unordered_map<int, std::pair<double, int>> best_owner;
                double sum_no_H = 0.0, sum_with_G = est_val_cost_fast(ghub.H, ws, boot);
                TwoLevelHub tl;
                tl.G = ghub.H;
                for (size_t ri = 0; ri < ghub.members.size(); ++ri) {
                    int h_idx = ghub.members[ri];
                    const auto& l1 = out.level1_pool[static_cast<size_t>(h_idx)];
                    i64 a = ghub.m_list[ri], u = ghub.e_list[ri];
                    double ch_given_g = (a == 1 ? 0.0 : (cost_m_fn(a) + 1.0)) +
                                        (u != 0 ? (1.0 + eval_err_cost(std::abs(u), false)) : 0.0);
                    sum_with_G += ch_given_g;
                    tl.level1_hubs.push_back(l1);
                    tl.a_list.push_back(a);
                    tl.u_list.push_back(u);
                    for (size_t ti = 0; ti < l1.members.size(); ++ti) {
                        int t_idx = l1.members[ti];
                        i64 mr = l1.m_list[ti], er = l1.e_list[ti]; int dr = l1.d_list[ti];
                        double tc = (mr == 1 ? 0.0 : (cost_m_fn(mr) + 1.0)) +
                                    (er != 0 ? (1.0 + eval_err_cost(std::abs(er), false)) : 0.0) +
                                    (dr > 1 ? (1.0 + eval_err_cost(dr, false)) : 0.0);
                        auto it = best_owner.find(t_idx);
                        if (it == best_owner.end() || tc < it->second.first) {
                            best_owner[t_idx] = {tc, static_cast<int>(ri)};
                        }
                    }
                }
                if (best_owner.size() < 3) continue;
                for (const auto& [t_idx, tc_pair] : best_owner) {
                    sum_no_H += est_no_H[static_cast<size_t>(t_idx)];
                    sum_with_G += tc_pair.first;
                    if (t_idx < 64) tl.union_mask |= (1ULL << t_idx);
                }
                tl.net_gain = sum_no_H - sum_with_G;
                if (tl.net_gain > 0.5) tl_cands.push_back(std::move(tl));
            }
            std::sort(tl_cands.begin(), tl_cands.end(), [](const TwoLevelHub& a, const TwoLevelHub& b) {
                if (a.net_gain != b.net_gain) return a.net_gain > b.net_gain;
                return a.G < b.G;
            });
            if (tl_cands.size() > 8) tl_cands.resize(8);
            out.two_level = std::move(tl_cands);
        }
    }
    return out;
}

// ============================================================================
// 8. Core Component 3: Mode 1 Fresh-Start 2-Level Virtual-Hub Tree Constructor
// ============================================================================

struct PartialDagState {
    std::vector<DagNode> dag;
    std::unordered_map<i64, uint16_t> val_to_node;
    std::vector<uint16_t> active_ids;
    u64 covered_mask = 0;
    u64 val_hash = 0;
    double score = 0.0;

    bool has_val(i64 v) const { return val_to_node.find(v) != val_to_node.end(); }

    void init(const Puzzle& p, const std::vector<i64>& targets) {
        dag.clear(); val_to_node.clear(); active_ids.clear();
        covered_mask = 0; val_hash = 0;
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
                     const std::unordered_set<i64>* protected_hubs = nullptr) {
        const int NT = static_cast<int>(targets.size());
        for (size_t ci = 0; ci < chain.size(); ++ci) {
            const auto& cs = chain[ci];
            if (has_val(cs.val)) continue;
            auto it1 = val_to_node.find(cs.p1_val);
            auto it2 = val_to_node.find(cs.p2_val);
            if (it1 == val_to_node.end() || it2 == val_to_node.end()) return false;
            i64 chk = 0;
            if (!eval_op_safe(cs.op, cs.p1_val, cs.p2_val, vl, chk) || chk != cs.val) return false;
            uint16_t nid = static_cast<uint16_t>(dag.size());
            dag.push_back(DagNode{static_cast<uint64_t>(cs.val), it1->second, it2->second, cs.op});
            auto tit = std::lower_bound(targets.begin(), targets.end(), cs.val);
            bool is_t = (tit != targets.end() && *tit == cs.val);
            if (is_t) {
                size_t k = static_cast<size_t>(tit - targets.begin());
                if (k < 64) covered_mask |= (1ULL << k);
            }
            if (live_cap > 0) {
                bool cs_pinned = false;
                for (size_t cj = ci + 1; cj < chain.size(); ++cj) {
                    if (chain[cj].p1_val == cs.val || chain[cj].p2_val == cs.val) { cs_pinned = true; break; }
                }
                bool skip_act = false;
                if (static_cast<int>(active_ids.size()) >= live_cap && is_t && !cs_pinned && cs.val > (1LL << 22)) {
                    bool near_u = false;
                    for (int k = 0; k < NT; ++k) {
                        if (k < 64 && (covered_mask & (1ULL << k))) continue;
                        i64 diff = std::abs(targets[k] - cs.val);
                        if (diff <= std::max<i64>(4096, targets[k] / 24)) { near_u = true; break; }
                    }
                    if (!near_u) skip_act = true;
                }
                if (!skip_act) {
                    if (static_cast<int>(active_ids.size()) >= live_cap) {
                        std::array<int, 64> bocc{};
                        for (uint16_t aid : active_ids) {
                            int b = bitlen64(static_cast<i64>(dag[aid].val));
                            if (b < 64) ++bocc[b];
                        }
                        int best_pos = -1; double worst_u = 1e30;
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
                            if (av <= 2) u += 95.0;
                            else if (av <= 64) u += 44.0;
                            else if (av <= 4096) u += 34.0;
                            else if (av <= (1LL << 22)) u += 24.0;
                            else if (av <= (1LL << 32)) u += 14.0;
                            int b = bitlen64(av);
                            if (b < 64) { if (bocc[b] <= 1) u += 28.0; else if (bocc[b] == 2) u += 12.0; else if (bocc[b] >= 5) u -= 8.0; }
                            if (protected_hubs && protected_hubs->count(av)) u += 75.0;
                            bool is_av_t = std::binary_search(targets.begin(), targets.end(), av);
                            if (is_av_t && av > (1LL << 22)) u -= 32.0;
                            u += static_cast<double>(aid) * 0.006;
                            if (u < worst_u) { worst_u = u; best_pos = static_cast<int>(pos); }
                        }
                        if (best_pos >= 0) {
                            val_to_node.erase(static_cast<i64>(dag[active_ids[best_pos]].val));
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

static void apply_bootstrap_seed(PartialDagState& st, const Puzzle& p, const std::vector<i64>& targets,
                                 const BootstrapCatalog& boot, int seed_mode) {
    if (seed_mode == 0) {
        std::vector<ChainStep> rec;
        if (!st.has_val(1) && boot.extract_recipe(1, rec)) st.apply_chain(rec, targets, p.value_limit);
        return;
    }
    int ops_added = 0;
    std::vector<i64> want = (seed_mode == 1) ? std::vector<i64>{1, 2, 4, 8, 16} : std::vector<i64>{1, 2, 3, 5, 7, 10};
    int lim = (seed_mode == 1) ? 5 : 8;
    for (i64 c : want) {
        if (c > p.value_limit || st.has_val(c)) continue;
        std::vector<ChainStep> rec;
        if (boot.extract_recipe(c, rec) && ops_added + static_cast<int>(rec.size()) <= lim) {
            size_t before = st.dag.size();
            st.apply_chain(rec, targets, p.value_limit);
            ops_added += static_cast<int>(st.dag.size() - before);
        }
    }
    if (seed_mode == 1 && !targets.empty() && bitlen64(targets.back()) >= 36) {
        i64 sq_lim = exact_isqrt(targets.back()), cur = 0;
        for (i64 s : p.starting_values) if (s > cur) cur = s;
        if (cur < 16 && st.has_val(16)) cur = 16;
        while (ops_added < 8 && cur >= 4 && cur < sq_lim) {
            i128 sq = static_cast<i128>(cur) * cur;
            if (sq > p.value_limit || sq > static_cast<i128>(targets.back())) break;
            i64 nv = static_cast<i64>(sq);
            if (!st.has_val(nv)) { st.apply_chain({ChainStep{nv, cur, cur, OP_MUL}}, targets, p.value_limit); ++ops_added; }
            cur = nv;
        }
    }
}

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
        int u = topo_order[t], p1 = dag[u].p1, p2 = dag[u].p2;
        ++fanout[p1]; ++rem_c[p1]; if (t > last_use[p1]) last_use[p1] = t;
        if (p2 != p1) { ++fanout[p2]; ++rem_c[p2]; if (t > last_use[p2]) last_use[p2] = t; }
    }
    int live = 0;
    for (int i = 0; i < n_sv; ++i) if (rem_c[i] > 0) ++live;
    int pk = live;
    std::vector<int> live_at(M, 0);
    for (int t = 0; t < M; ++t) {
        int u = topo_order[t], p1 = dag[u].p1, p2 = dag[u].p2, freed = 0;
        if (--rem_c[p1] == 0) ++freed;
        if (p2 != p1 && --rem_c[p2] == 0) ++freed;
        int pt = live + (freed == 0 ? 1 : 0);
        live_at[t] = pt; if (pt > pk) pk = pt;
        live = live - freed + (fanout[u] > 0 ? 1 : 0);
    }
    int thresh = std::max(std::max(1, p.registers - 4), pk - 2);
    int w_lo = -1, w_hi = -1;
    if (pk >= thresh) {
        for (int t = 0; t < M; ++t) if (live_at[t] >= thresh) { if (w_lo < 0) w_lo = t; w_hi = t; }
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

static std::vector<DagNode> prefix_wash_dag(
    const Puzzle& p, const std::vector<DagNode>& init_dag, const BootstrapCatalog& boot,
    VhubWorkspace& ws, FactorCache& fcache, bool enable_wash,
    std::chrono::steady_clock::time_point deadline) {
    std::vector<DagNode> cur = algebraic_rewrite_dag(p, init_dag);
    if (cur.empty() || !enable_wash) return cur;
    const int n_sv = static_cast<int>(p.starting_values.size());
    const i64 vl = p.value_limit;
    std::unordered_set<uint64_t> tset;
    for (i64 t : p.targets) tset.insert(static_cast<uint64_t>(t));

    auto is_zero_spill = [&](const std::vector<DagNode>& d) -> bool {
        std::vector<Instr> fp; int fpk = INF_INT;
        if (fast_greedy_schedule_no_spill(p, d, fp, fpk)) return true;
        if (fpk <= p.registers + 6) return schedule_pruned_dag_stage2(p, d, 42, false).valid;
        return false;
    };
    bool cur_zs = is_zero_spill(cur);
    auto accept_w = [&](std::vector<DagNode>&& cand) -> bool {
        if (cand.empty() || cand.size() >= cur.size()) return false;
        if (cur_zs && !is_zero_spill(cand)) return false;
        cur = std::move(cand);
        if (!cur_zs && is_zero_spill(cur)) cur_zs = true;
        return true;
    };

    for (int pass = 0; pass < 2; ++pass) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        bool pass_imp = false;
        std::unordered_map<i64, uint8_t> bp_map;
        {
            std::vector<Instr> fp; std::vector<int> ford; int fpk = INF_INT;
            if (fast_greedy_schedule_no_spill(p, cur, fp, fpk, &ford) && fpk >= p.registers - 4) {
                bp_map = compute_bp_map(p, cur, ford);
            }
        }
        const int N = static_cast<int>(cur.size());
        std::vector<std::vector<int>> cons(N);
        for (int u = n_sv; u < N; ++u) {
            cons[cur[u].p1].push_back(u);
            if (cur[u].p2 != cur[u].p1) cons[cur[u].p2].push_back(u);
        }
        struct WC { int nid = -1; double prio = 0.0; };
        std::vector<WC> cands;
        for (int u = n_sv; u < N; ++u) {
            if (!tset.count(cur[u].val)) continue;
            std::vector<uint8_t> is_desc(N, 0); std::vector<int> q = {u}; is_desc[u] = 1;
            int aff_t = 0;
            for (size_t h = 0; h < q.size(); ++h) {
                int x = q[h]; if (tset.count(cur[x].val)) ++aff_t;
                for (int c : cons[x]) if (!is_desc[c]) { is_desc[c] = 1; q.push_back(c); }
            }
            if (aff_t > 4) continue;
            std::vector<uint8_t> keep(N, 0);
            for (int i = 0; i < n_sv; ++i) keep[i] = 1;
            for (int i = n_sv; i < N; ++i) if (!is_desc[i] && tset.count(cur[i].val)) keep[i] = 1;
            for (int i = N - 1; i >= n_sv; --i) if (keep[i]) { keep[cur[i].p1] = 1; keep[cur[i].p2] = 1; }
            int rem = 0;
            for (int i = n_sv; i < N; ++i) if (!keep[i]) ++rem;
            if (rem <= 2) continue;
            double eb = (u < n_sv + (N - n_sv) / 2) ? 6.0 : 0.0;
            cands.push_back(WC{u, static_cast<double>(rem) / aff_t + eb - 0.03 * u});
        }
        std::sort(cands.begin(), cands.end(), [](const WC& a, const WC& b) { return a.prio > b.prio; });

        int tried = 0;
        for (const auto& wc : cands) {
            if (pass_imp || tried >= (pass == 0 ? 12 : 8) || std::chrono::steady_clock::now() >= deadline) break;
            ++tried;
            const int cN = static_cast<int>(cur.size());
            std::vector<std::vector<int>> ccons(cN);
            for (int u = n_sv; u < cN; ++u) {
                ccons[cur[u].p1].push_back(u);
                if (cur[u].p2 != cur[u].p1) ccons[cur[u].p2].push_back(u);
            }
            std::vector<uint8_t> is_desc(cN, 0); std::vector<int> q = {wc.nid}; is_desc[wc.nid] = 1;
            std::vector<i64> rem_t;
            for (size_t h = 0; h < q.size(); ++h) {
                int x = q[h];
                if (tset.count(cur[x].val)) rem_t.push_back(static_cast<i64>(cur[x].val));
                for (int c : ccons[x]) if (!is_desc[c]) { is_desc[c] = 1; q.push_back(c); }
            }
            std::sort(rem_t.begin(), rem_t.end());
            rem_t.erase(std::unique(rem_t.begin(), rem_t.end()), rem_t.end());
            if (rem_t.empty() || rem_t.size() > 4) continue;
            std::vector<uint8_t> keep(cN, 0);
            for (int i = 0; i < n_sv; ++i) keep[i] = 1;
            for (int i = n_sv; i < cN; ++i) if (!is_desc[i] && tset.count(cur[i].val)) keep[i] = 1;
            for (int i = cN - 1; i >= n_sv; --i) if (keep[i]) { keep[cur[i].p1] = 1; keep[cur[i].p2] = 1; }
            std::vector<DagNode> base; std::vector<uint16_t> remap(cN, 0);
            for (int i = 0; i < cN; ++i) {
                if (!keep[i]) continue;
                remap[i] = static_cast<uint16_t>(base.size());
                DagNode dn = cur[i]; if (i >= n_sv) { dn.p1 = remap[dn.p1]; dn.p2 = remap[dn.p2]; }
                base.push_back(dn);
            }
            int old_ops = cN - static_cast<int>(base.size());
            if (old_ops <= 1) continue;
            auto try_ord = [&](const std::vector<i64>& ord) -> std::vector<DagNode> {
                std::vector<DagNode> work = base;
                std::unordered_map<i64, uint16_t> v2n;
                for (size_t i = 0; i < work.size(); ++i) v2n[static_cast<i64>(work[i].val)] = static_cast<uint16_t>(i);
                ws.build_from_dag(p, work);
                int spent = 0;
                for (size_t ti = 0; ti < ord.size(); ++ti) {
                    if (v2n.count(ord[ti])) continue;
                    int rb = old_ops - 1 - spent;
                    if (rb <= 0) return {};
                    DeriveOpts dopts; dopts.beam_w = 360; dopts.r1_sorted_cap = 28000; dopts.r1_scan_cap = 7000;
                    dopts.r1_cong_divs_root = 28; dopts.shift_fac_v_lim = 36; dopts.boot = &boot;
                    dopts.bp_by_val = bp_map.empty() ? nullptr : &bp_map;
                    auto ch = derive_on_vdag(ord[ti], ws, vl, rb, fcache, dopts, deadline);
                    if (ch.empty() || static_cast<int>(ch.size()) > rb) return {};
                    for (const auto& cs : ch) {
                        if (v2n.count(cs.val)) continue;
                        auto i1 = v2n.find(cs.p1_val), i2 = v2n.find(cs.p2_val);
                        if (i1 == v2n.end() || i2 == v2n.end()) return {};
                        uint16_t nid = static_cast<uint16_t>(work.size());
                        work.push_back(DagNode{static_cast<uint64_t>(cs.val), i1->second, i2->second, cs.op});
                        v2n[cs.val] = nid; ++spent;
                        if (ti + 1 < ord.size()) ws.add_value_incremental(cs.val, 1, 2U, static_cast<int>(nid));
                    }
                }
                return algebraic_rewrite_dag(p, work);
            };
            if (accept_w(try_ord(rem_t))) pass_imp = true;
            else if (rem_t.size() >= 2 && std::chrono::steady_clock::now() < deadline) {
                std::vector<i64> rev = rem_t; std::reverse(rev.begin(), rev.end());
                if (accept_w(try_ord(rev))) pass_imp = true;
            }
        }
        if (!pass_imp) break;
    }
    return cur;
}

// Helper: materialize a VirtualHub or TwoLevelHub into state + immediately derive cluster members
static void materialize_vhub_cluster(
    PartialDagState& st, const Puzzle& p, const std::vector<i64>& all_targets,
    const std::vector<i64>& sub_targets, const VirtualHub& vh,
    VhubWorkspace& ws, const BootstrapCatalog& boot, FactorCache& fcache,
    int live_cap, int n_sv, bool penalize_fo1, bool is_compact,
    const std::unordered_set<i64>* protected_hubs,
    std::chrono::steady_clock::time_point deadline) {
    const i64 vl = p.value_limit;
    std::unordered_set<i64> cl_vals = {vh.H};
    if (vh.affine_R > 0) cl_vals.insert(vh.affine_R);
    for (int ti : vh.members) cl_vals.insert(sub_targets[static_cast<size_t>(ti)]);

    auto sync_ws = [&]() {
        if (live_cap > 0) ws.build_from_dag(p, st.dag, &st.active_ids, &cl_vals);
        else ws.build_from_dag(p, st.dag, nullptr, &cl_vals, 200);
    };
    auto commit_chain = [&](i64 val, const std::vector<ChainStep>& ch) {
        size_t old_sz = st.dag.size();
        if (!st.apply_chain(ch, all_targets, vl, live_cap, n_sv, protected_hubs)) {
            sync_ws();
            auto fb = build_fallback_chain(val, ws, vl);
            st.apply_chain(fb, all_targets, vl, live_cap, n_sv, protected_hubs);
        }
        if (live_cap > 0) sync_ws();
        else {
            for (size_t i = old_sz; i < st.dag.size(); ++i) {
                i64 nv = static_cast<i64>(st.dag[i].val);
                ws.add_value_incremental(nv, 1, cl_vals.count(nv) ? 2U : 0U, static_cast<int>(i));
            }
        }
    };

    DeriveOpts dopts;
    dopts.beam_w = is_compact ? 420 : 280;
    dopts.r1_sorted_cap = is_compact ? 24000 : 18000;
    dopts.r1_scan_cap = is_compact ? 6000 : 4500;
    dopts.r1_cong_divs_root = is_compact ? 28 : 16;
    dopts.shift_fac_v_lim = is_compact ? 24 : 16;
    dopts.rho_steps = is_compact ? 110 : 72;
    dopts.penalize_nonhub_fo1 = penalize_fo1;
    dopts.boot = &boot;

    // 1. Materialize H (and affine R if needed)
    if (!st.has_val(vh.H)) {
        sync_ws();
        int bdg = std::max(18, bitlen64(vh.H) / 2 + 8);
        auto ch = derive_on_vdag(vh.H, ws, vl, bdg, fcache, dopts, deadline);
        if (ch.empty()) ch = build_fallback_chain(vh.H, ws, vl);
        commit_chain(vh.H, ch);
    }
    if (vh.affine_R >= 16 && !st.has_val(vh.affine_R)) {
        sync_ws();
        int bdg = std::max(16, bitlen64(vh.affine_R) / 2 + 8);
        auto ch = derive_on_vdag(vh.affine_R, ws, vl, bdg, fcache, dopts, deadline);
        if (ch.empty()) ch = build_fallback_chain(vh.affine_R, ws, vl);
        commit_chain(vh.affine_R, ch);
    }
    // 2. Immediately derive EVERY cluster member so H dies right after C!
    std::vector<size_t> order(vh.members.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return std::abs(vh.e_list[a]) < std::abs(vh.e_list[b]);
    });
    for (size_t idx : order) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        i64 T = sub_targets[static_cast<size_t>(vh.members[idx])];
        if (st.has_val(T)) continue;
        sync_ws();
        int bdg = std::max(18, bitlen64(T) / 2 + 8);
        auto ch = derive_from_hub(T, vh.H, vh.m_list[idx], vh.d_list[idx], vh.e_list[idx], vh.affine_R,
                                  ws, vl, bdg, fcache, dopts, deadline);
        if (ch.empty()) ch = build_fallback_chain(T, ws, vl);
        commit_chain(T, ch);
    }
}

// Trajectories 1-3, 6-7: Iterative Recursive Virtual-Hub Tree Constructor
static std::vector<DagNode> run_vhub_tree_trajectory(
    const Puzzle& p, const std::vector<i64>& targets, const BootstrapCatalog& boot,
    VhubWorkspace& ws, FactorCache& fcache, const VhubOpts& opts,
    int seed_mode, int live_cap, double min_gain_thresh, double gen_a_boost,
    bool prefer_large_k, bool penalize_fo1, bool randomized, u64 rng_seed,
    std::chrono::steady_clock::time_point deadline) {
    const int NT = static_cast<int>(targets.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const i64 vl = p.value_limit;
    const u64 full_mask = (NT >= 64) ? ~0ULL : ((1ULL << NT) - 1ULL);
    FastRng rng(rng_seed);

    PartialDagState st;
    st.init(p, targets);
    apply_bootstrap_seed(st, p, targets, boot, seed_mode);

    auto sync_ws = [&]() {
        if (live_cap > 0) ws.build_from_dag(p, st.dag, &st.active_ids);
        else ws.build_from_dag(p, st.dag, nullptr, nullptr, 190);
    };
    sync_ws();

    auto derive_single = [&](i64 val, const std::unordered_set<i64>* prot) {
        if (st.has_val(val)) return;
        const bool is_compact = (live_cap > 0 || ws.avail_vals.size() <= 56);
        DeriveOpts dopts;
        dopts.beam_w = is_compact ? 420 : 280;
        dopts.r1_sorted_cap = is_compact ? 24000 : 18000;
        dopts.r1_scan_cap = is_compact ? 6000 : 4500;
        dopts.r1_cong_divs_root = is_compact ? 28 : 14;
        dopts.shift_fac_v_lim = is_compact ? 24 : 14;
        dopts.rho_steps = is_compact ? 110 : 72;
        dopts.penalize_nonhub_fo1 = penalize_fo1;
        dopts.boot = &boot;
        int bdg = std::max(18, bitlen64(val) / 2 + 8);
        auto ch = derive_on_vdag(val, ws, vl, bdg, fcache, dopts, deadline);
        if (ch.empty()) ch = build_fallback_chain(val, ws, vl);
        size_t old_sz = st.dag.size();
        if (!st.apply_chain(ch, targets, vl, live_cap, n_sv, prot)) {
            sync_ws();
            ch = build_fallback_chain(val, ws, vl);
            st.apply_chain(ch, targets, vl, live_cap, n_sv, prot);
        }
        if (live_cap > 0) sync_ws();
        else for (size_t i = old_sz; i < st.dag.size(); ++i) ws.add_value_incremental(static_cast<i64>(st.dag[i].val), 1, 0, static_cast<int>(i));
    };

    // Seed small/cheap targets (<= 3 ops) first to enrich V_avail (~25-45 nodes)
    for (int seed_pass = 0; seed_pass < 2; ++seed_pass) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        for (int k = 0; k < NT; ++k) {
            if (k < 64 && (st.covered_mask & (1ULL << k))) continue;
            i64 T = targets[k];
            if (T > (1LL << 26) && ws.avail_vals.size() < 12) continue;
            double ec = fast_est_target_cost(T, ws, vl, boot);
            if (ec <= (seed_pass == 0 ? 2.1 : 3.1)) {
                derive_single(T, nullptr);
            }
        }
    }

    // Iterative recursive Virtual-Hub Tree loop
    int singles_since_hub = 99;
    while (st.covered_mask != full_mask && std::chrono::steady_clock::now() < deadline) {
        std::vector<i64> U;
        std::vector<double> U_est;
        for (int k = 0; k < NT; ++k) {
            if (k < 64 && (st.covered_mask & (1ULL << k))) continue;
            U.push_back(targets[k]);
            U_est.push_back(fast_est_target_cost(targets[k], ws, vl, boot));
        }
        if (U.empty()) break;

        bool used_hub = false;
        if (U.size() >= 2 && singles_since_hub >= 3) {
            sync_ws();
            VhubOpts hopts = opts;
            hopts.r2_small_cap = (live_cap > 0) ? std::min(opts.r2_small_cap, 40000) : std::min(opts.r2_small_cap, 60000);
            auto vres = find_virtual_hubs(p, U, U_est, ws, boot, fcache, hopts, 0);
            singles_since_hub = 0;

            auto score_vh = [&](const VirtualHub& vh) -> double {
                double sc = vh.net_gain;
                if (vh.source == 0) sc *= gen_a_boost;
                if (prefer_large_k) sc += 0.6 * static_cast<double>(vh.members.size());
                if (randomized) sc += rng.uniform01() * 1.8;
                return sc;
            };
            int best_v_idx = -1; double best_v_sc = min_gain_thresh;
            for (size_t i = 0; i < vres.primary.size(); ++i) {
                double sc = score_vh(vres.primary[i]);
                if (sc > best_v_sc) { best_v_sc = sc; best_v_idx = static_cast<int>(i); }
            }
            if (randomized && vres.primary.size() >= 2 && rng.uniform01() < 0.35 &&
                vres.primary[1].net_gain >= min_gain_thresh * 0.6) {
                best_v_idx = 1;
            }
            int best_tl_idx = -1; double best_tl_sc = std::max(min_gain_thresh + 0.5, best_v_sc + 0.3);
            for (size_t i = 0; i < vres.two_level.size(); ++i) {
                double sc = vres.two_level[i].net_gain + (randomized ? rng.uniform01() * 1.5 : 0.0);
                if (sc > best_tl_sc) { best_tl_sc = sc; best_tl_idx = static_cast<int>(i); }
            }

            if (best_tl_idx >= 0) {
                const auto& tl = vres.two_level[static_cast<size_t>(best_tl_idx)];
                std::unordered_set<i64> prot = {tl.G};
                for (const auto& l1 : tl.level1_hubs) prot.insert(l1.H);
                if (!st.has_val(tl.G)) derive_single(tl.G, &prot);
                for (size_t ri = 0; ri < tl.level1_hubs.size(); ++ri) {
                    const auto& l1 = tl.level1_hubs[ri];
                    if (!st.has_val(l1.H)) {
                        sync_ws();
                        DeriveOpts dopts; dopts.beam_w = 240; dopts.r1_sorted_cap = 16000; dopts.r1_scan_cap = 4000;
                        dopts.enable_cong_r1 = false; dopts.enable_shift_factor = false; dopts.boot = &boot;
                        auto ch = derive_from_hub(l1.H, tl.G, tl.a_list[ri], 1, tl.u_list[ri], 0,
                                                  ws, vl, std::max(18, bitlen64(l1.H) / 2 + 8), fcache, dopts, deadline);
                        if (ch.empty()) ch = build_fallback_chain(l1.H, ws, vl);
                        size_t old_sz = st.dag.size();
                        if (!st.apply_chain(ch, targets, vl, live_cap, n_sv, &prot)) {
                            sync_ws();
                            ch = build_fallback_chain(l1.H, ws, vl);
                            st.apply_chain(ch, targets, vl, live_cap, n_sv, &prot);
                        }
                        if (live_cap > 0) sync_ws();
                        else for (size_t i = old_sz; i < st.dag.size(); ++i) ws.add_value_incremental(static_cast<i64>(st.dag[i].val), 1, 2U, static_cast<int>(i));
                    }
                    materialize_vhub_cluster(st, p, targets, U, l1, ws, boot, fcache, live_cap, n_sv,
                                             penalize_fo1, live_cap > 0, &prot, deadline);
                }
                used_hub = true;
                singles_since_hub = 99;
            } else if (best_v_idx >= 0) {
                const auto& vh = vres.primary[static_cast<size_t>(best_v_idx)];
                std::unordered_set<i64> prot = {vh.H};
                if (vh.affine_R > 0) prot.insert(vh.affine_R);
                materialize_vhub_cluster(st, p, targets, U, vh, ws, boot, fcache, live_cap, n_sv,
                                         penalize_fo1, live_cap > 0, &prot, deadline);
                used_hub = true;
                singles_since_hub = 99;
            }
        }
        if (!used_hub) {
            // Pick cheapest uncovered target (with small jitter in randomized mode)
            int best_u = 0; double best_c = 1e30;
            std::vector<std::pair<double, int>> cands;
            for (size_t i = 0; i < U.size(); ++i) {
                double c = U_est[i] + (randomized ? rng.uniform01() * 3.0 : 0.0);
                cands.push_back({c, static_cast<int>(i)});
                if (c < best_c) { best_c = c; best_u = static_cast<int>(i); }
            }
            if (randomized && cands.size() >= 3 && rng.uniform01() < 0.35) {
                std::sort(cands.begin(), cands.end());
                best_u = cands[static_cast<size_t>(rng.randint(0, 2))].second;
            }
            derive_single(U[static_cast<size_t>(best_u)], nullptr);
            ++singles_since_hub;
        }
    }

    // Safety completion if deadline hit mid-way
    for (int k = 0; k < NT; ++k) {
        if (!st.has_val(targets[k])) {
            DeriveOpts dopts; dopts.beam_w = 180; dopts.r1_sorted_cap = 14000; dopts.r1_scan_cap = 3500;
            dopts.enable_cong_r1 = false; dopts.enable_shift_factor = false; dopts.boot = &boot;
            auto ch = derive_on_vdag(targets[k], ws, vl, 22, fcache, dopts,
                                     std::chrono::steady_clock::now() + std::chrono::milliseconds(25));
            if (ch.empty()) ch = build_fallback_chain(targets[k], ws, vl);
            size_t old_sz = st.dag.size();
            if (!st.apply_chain(ch, targets, vl, live_cap, n_sv, nullptr)) {
                sync_ws();
                ch = build_fallback_chain(targets[k], ws, vl);
                st.apply_chain(ch, targets, vl, live_cap, n_sv, nullptr);
            }
            if (live_cap > 0) sync_ws();
            else for (size_t i = old_sz; i < st.dag.size(); ++i) ws.add_value_incremental(static_cast<i64>(st.dag[i].val), 1, 0, static_cast<int>(i));
        }
    }
    return (live_cap > 0) ? st.dag : prune_and_dedup_dag(p, st.dag);
}

// Trajectories 4-5: Hub-Seeded Global Demand-Driven Beam (beam_w = 8)
static std::vector<DagNode> run_hub_beam_trajectory(
    const Puzzle& p, const std::vector<i64>& targets, const BootstrapCatalog& boot,
    const VhubSearchResult& pre_hubs, VhubWorkspace& ws, FactorCache& fcache,
    int beam_w, int seed_mode, int live_cap, u64 rng_seed,
    std::chrono::steady_clock::time_point deadline) {
    const int NT = static_cast<int>(targets.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const i64 vl = p.value_limit;
    const u64 full_mask = (NT >= 64) ? ~0ULL : ((1ULL << NT) - 1ULL);
    FastRng rng(rng_seed);

    PartialDagState root;
    root.init(p, targets);
    apply_bootstrap_seed(root, p, targets, boot, seed_mode);
    auto sync_st = [&](const PartialDagState& st) {
        if (live_cap > 0) ws.build_from_dag(p, st.dag, &st.active_ids);
        else ws.build_from_dag(p, st.dag, nullptr, nullptr, 112);
    };

    const int max_h = std::min<int>(12, static_cast<int>(pre_hubs.primary.size()));
    std::vector<PartialDagState> beam = {root};
    std::vector<DagNode> best_completed;

    for (int step = 0; step < NT + 4 && !beam.empty(); ++step) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        std::vector<PartialDagState> next_cands;
        std::unordered_set<u64> seen_states;

        for (size_t bi = 0; bi < beam.size(); ++bi) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            const auto& st = beam[bi];
            if (st.covered_mask == full_mask) {
                auto pr = (live_cap > 0) ? prune_dag_only_dce(p, st.dag) : prune_and_dedup_dag(p, st.dag);
                if (!pr.empty() && (best_completed.empty() || pr.size() < best_completed.size())) best_completed = std::move(pr);
                continue;
            }
            sync_st(st);
            struct Choice { double sc; bool is_hub; int id; };
            std::vector<Choice> choices;
            for (int k = 0; k < NT; ++k) {
                if (k < 64 && (st.covered_mask & (1ULL << k))) continue;
                choices.push_back(Choice{fast_est_target_cost(targets[k], ws, vl, boot), false, k});
            }
            for (int hi = 0; hi < max_h; ++hi) {
                const auto& vh = pre_hubs.primary[static_cast<size_t>(hi)];
                int uncov = 0;
                for (int k : vh.members) if (k < 64 && !(st.covered_mask & (1ULL << k))) ++uncov;
                if (uncov >= 2) {
                    double hsc = fast_est_target_cost(vh.H, ws, vl, boot) - 1.3 * uncov;
                    choices.push_back(Choice{hsc, true, hi});
                }
            }
            if (choices.empty()) continue;
            std::sort(choices.begin(), choices.end(), [](const Choice& a, const Choice& b) { return a.sc < b.sc; });
            int bk = std::min<int>((bi == 0 && step < 4) ? 3 : ((bi < 2 || step < 3) ? 2 : 1), static_cast<int>(choices.size()));

            for (int b = 0; b < bk; ++b) {
                if (std::chrono::steady_clock::now() >= deadline) break;
                PartialDagState child = st;
                if (b > 0) sync_st(child);
                if (choices[b].is_hub) {
                    const auto& vh = pre_hubs.primary[static_cast<size_t>(choices[b].id)];
                    std::unordered_set<i64> prot = {vh.H};
                    if (vh.affine_R > 0) prot.insert(vh.affine_R);
                    materialize_vhub_cluster(child, p, targets, targets, vh, ws, boot, fcache,
                                             live_cap, n_sv, false, live_cap > 0, &prot, deadline);
                } else {
                    i64 T = targets[static_cast<size_t>(choices[b].id)];
                    DeriveOpts dopts; dopts.beam_w = (live_cap > 0) ? 180 : 110;
                    dopts.r1_sorted_cap = 10000; dopts.r1_scan_cap = 2500;
                    dopts.enable_cong_r1 = false; dopts.enable_shift_factor = false; dopts.boot = &boot;
                    auto ch = derive_on_vdag(T, ws, vl, std::max(18, bitlen64(T) / 2 + 8), fcache, dopts, deadline);
                    if (ch.empty()) ch = build_fallback_chain(T, ws, vl);
                    if (!child.apply_chain(ch, targets, vl, live_cap, n_sv, nullptr)) {
                        sync_st(child);
                        ch = build_fallback_chain(T, ws, vl);
                        child.apply_chain(ch, targets, vl, live_cap, n_sv, nullptr);
                    }
                }
                if (child.covered_mask == full_mask) {
                    auto pr = (live_cap > 0) ? prune_dag_only_dce(p, child.dag) : prune_and_dedup_dag(p, child.dag);
                    if (!pr.empty() && (best_completed.empty() || pr.size() < best_completed.size())) best_completed = std::move(pr);
                    continue;
                }
                u64 sh = splitmix64(child.covered_mask ^ splitmix64(child.val_hash));
                if (!seen_states.insert(sh).second) continue;
                sync_st(child);
                double rem = 0.0;
                for (int k = 0; k < NT; ++k) if (k < 64 && !(child.covered_mask & (1ULL << k))) rem += fast_est_target_cost(targets[k], ws, vl, boot);
                child.score = static_cast<double>(child.dag.size() - n_sv) + 1.12 * rem + rng.uniform01() * 0.02;
                next_cands.push_back(std::move(child));
            }
        }
        if (next_cands.empty()) break;
        std::sort(next_cands.begin(), next_cands.end(), [](const auto& a, const auto& b) { return a.score < b.score; });
        std::vector<PartialDagState> next_beam;
        std::unordered_map<u64, int> mask_cnt;
        std::vector<size_t> overflow;
        for (size_t i = 0; i < next_cands.size(); ++i) {
            if (mask_cnt[next_cands[i].covered_mask] < 2) {
                ++mask_cnt[next_cands[i].covered_mask];
                next_beam.push_back(std::move(next_cands[i]));
                if (static_cast<int>(next_beam.size()) >= beam_w) break;
            } else overflow.push_back(i);
        }
        for (size_t idx : overflow) {
            if (static_cast<int>(next_beam.size()) >= beam_w) break;
            next_beam.push_back(std::move(next_cands[idx]));
        }
        beam = std::move(next_beam);
    }

    if (best_completed.empty() && !beam.empty()) {
        PartialDagState st = std::move(beam[0]);
        sync_st(st);
        for (int k = 0; k < NT; ++k) {
            if (st.has_val(targets[k])) continue;
            DeriveOpts dopts; dopts.beam_w = 180; dopts.r1_sorted_cap = 14000; dopts.r1_scan_cap = 3500;
            dopts.enable_cong_r1 = false; dopts.enable_shift_factor = false; dopts.boot = &boot;
            auto ch = derive_on_vdag(targets[k], ws, vl, 22, fcache, dopts,
                                     std::chrono::steady_clock::now() + std::chrono::milliseconds(30));
            if (ch.empty()) ch = build_fallback_chain(targets[k], ws, vl);
            size_t old_sz = st.dag.size();
            if (!st.apply_chain(ch, targets, vl, live_cap, n_sv, nullptr)) {
                sync_st(st); ch = build_fallback_chain(targets[k], ws, vl); st.apply_chain(ch, targets, vl, live_cap, n_sv, nullptr);
            }
            if (live_cap > 0) sync_st(st);
            else for (size_t i = old_sz; i < st.dag.size(); ++i) ws.add_value_incremental(static_cast<i64>(st.dag[i].val), 1, 0, static_cast<int>(i));
        }
        best_completed = (live_cap > 0) ? prune_dag_only_dce(p, st.dag) : prune_and_dedup_dag(p, st.dag);
    }
    return best_completed;
}

struct SolveOutcome {
    std::vector<Instr> program;
    int peak_live = 0;
    int num_hubs = 0;
    int num_2lvl = 0;
};

static SolveOutcome solve_fresh_vhub_tree(const Puzzle& p, const VhubOpts& opts,
                                          VhubWorkspace& ws, FactorCache& fcache) {
    SolveOutcome res;
    std::vector<i64> targets;
    {
        std::unordered_set<i64> sv_s(p.starting_values.begin(), p.starting_values.end());
        for (i64 t : p.targets) if (!sv_s.count(t)) targets.push_back(t);
        std::sort(targets.begin(), targets.end());
        targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
    }
    if (targets.empty()) return res;
    if (targets.size() <= 8 && targets.back() <= 256) {
        auto tiny = solve_tiny_bfs(p);
        if (!tiny.empty() && verify_program_exact(p, tiny)) { res.program = post_cse_dce_program(p, tiny); return res; }
    }

    const double tpp = (opts.time_per_puzzle > 0.0) ? opts.time_per_puzzle : 9.5;
    const auto t_start = std::chrono::steady_clock::now();
    const auto deadline = t_start + std::chrono::milliseconds(static_cast<int64_t>(tpp * 1000.0));
    const u64 pseed = splitmix64(opts.seed ^ hash_puzzle_u64(p));
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int cap_46 = std::max(16, p.registers - 2);
    const int cap_47 = std::max(16, p.registers - 1);
    const int bw = (opts.beam_w > 0) ? std::max(2, std::min(16, opts.beam_w)) : 8;
    const int n_traj = std::max(1, std::min(7, opts.trajectories));

    BootstrapCatalog boot = bootstrap_small_constants(p);

    // Pre-extract virtual hubs once for beam trajectories (Traj 4-5)
    VhubSearchResult pre_hubs;
    {
        PartialDagState init_st; init_st.init(p, targets); apply_bootstrap_seed(init_st, p, targets, boot, 1);
        ws.build_from_dag(p, init_st.dag);
        std::vector<double> est(targets.size());
        for (size_t i = 0; i < targets.size(); ++i) est[i] = fast_est_target_cost(targets[i], ws, p.value_limit, boot);
        pre_hubs = find_virtual_hubs(p, targets, est, ws, boot, fcache, opts, 0);
        res.num_hubs = static_cast<int>(pre_hubs.primary.size());
        res.num_2lvl = static_cast<int>(pre_hubs.two_level.size());
    }

    std::vector<std::pair<std::vector<DagNode>, bool>> raw_dags;
    raw_dags.reserve(8);
    if (n_traj >= 1 && std::chrono::steady_clock::now() < deadline) {
        auto d = run_vhub_tree_trajectory(p, targets, boot, ws, fcache, opts, 1, 0, 0.8, 1.0, false, false, false, splitmix64(pseed + 1), deadline);
        if (!d.empty()) raw_dags.push_back({std::move(d), false});
    }
    if (n_traj >= 2 && std::chrono::steady_clock::now() < deadline) {
        auto d = run_vhub_tree_trajectory(p, targets, boot, ws, fcache, opts, 1, cap_46, 0.25, 1.0, true, false, false, splitmix64(pseed + 2), deadline);
        if (!d.empty()) raw_dags.push_back({std::move(d), true});
    }
    if (n_traj >= 3 && std::chrono::steady_clock::now() < deadline) {
        auto d = run_vhub_tree_trajectory(p, targets, boot, ws, fcache, opts, 2, cap_47, 1.5, 1.4, false, false, false, splitmix64(pseed + 3), deadline);
        if (!d.empty()) raw_dags.push_back({std::move(d), true});
    }
    if (n_traj >= 4 && std::chrono::steady_clock::now() < deadline) {
        auto d = run_hub_beam_trajectory(p, targets, boot, pre_hubs, ws, fcache, bw, 0, 0, splitmix64(pseed + 4), deadline);
        if (!d.empty()) raw_dags.push_back({std::move(d), false});
    }
    if (n_traj >= 5 && std::chrono::steady_clock::now() < deadline) {
        auto d = run_hub_beam_trajectory(p, targets, boot, pre_hubs, ws, fcache, bw, 1, cap_46, splitmix64(pseed + 5), deadline);
        if (!d.empty()) raw_dags.push_back({std::move(d), true});
    }
    if (n_traj >= 6 && std::chrono::steady_clock::now() < deadline) {
        auto d = run_vhub_tree_trajectory(p, targets, boot, ws, fcache, opts, 1, cap_46, 0.5, 1.15, true, true, false, splitmix64(pseed + 6), deadline);
        if (!d.empty()) raw_dags.push_back({std::move(d), true});
    }
    if (n_traj >= 7 && std::chrono::steady_clock::now() < deadline) {
        auto d = run_vhub_tree_trajectory(p, targets, boot, ws, fcache, opts, 2, cap_46, 0.6, 1.1, false, true, true, splitmix64(pseed + 7), deadline);
        if (!d.empty()) raw_dags.push_back({std::move(d), true});
    }

    std::sort(raw_dags.begin(), raw_dags.end(), [](const auto& a, const auto& b) { return a.first.size() < b.first.size(); });
    bool has_best = false; int best_len = INF_INT, best_peak = INF_INT;
    auto eval_upd = [&](const std::vector<DagNode>& dag, u64 sseed, bool already_pruned) {
        if (dag.empty()) return;
        int dag_ops = static_cast<int>(dag.size()) - n_sv;
        if (already_pruned && has_best && dag_ops > best_len) return;
        auto sr = schedule_dag_to_48(p, dag, sseed, already_pruned);
        if (!sr.valid) return;
        int plen = static_cast<int>(sr.program.size());
        if (!has_best || plen < best_len || (plen == best_len && sr.peak_live < best_peak)) {
            res.program = std::move(sr.program);
            best_len = plen; best_peak = sr.peak_live; res.peak_live = sr.peak_live;
            has_best = true;
        }
    };

    int washed = 0;
    for (size_t i = 0; i < raw_dags.size(); ++i) {
        bool is_lc = raw_dags[i].second;
        if (is_lc) eval_upd(raw_dags[i].first, splitmix64(pseed + 50 + i), false);
        auto pre_dag = algebraic_rewrite_dag(p, raw_dags[i].first);
        eval_upd(pre_dag, splitmix64(pseed + 100 + i), true);
        if (opts.enable_prefix_wash && washed < 3 && !pre_dag.empty()) {
            ++washed;
            auto wd = prefix_wash_dag(p, pre_dag, boot, ws, fcache, true, deadline + std::chrono::milliseconds(1500));
            if (!wd.empty()) eval_upd(wd, splitmix64(pseed + 200 + i), true);
        }
    }
    if (!has_best || !verify_program_exact(p, res.program)) {
        res.program = build_binary_fallback(p);
        res.peak_live = std::min(p.registers, n_sv + 3);
    }
    if (opts.debug_stats) {
        std::cerr << "[fresh " << p.id << "] len=" << res.program.size()
                  << " peak=" << res.peak_live << " hubs=" << res.num_hubs
                  << " 2lvl=" << res.num_2lvl << "\n";
    }
    return res;
}

// ============================================================================
// 9. Core Component 4: Mode 2 Destructive Virtual-Hub Uncementer (--engine vhub_opt)
// ============================================================================

struct DagMetrics {
    std::vector<int> fanout;
    std::vector<int> tgt_nid;             // node index of each target in T_list (-1 if sv)
    std::vector<u64> node_tgt_mask;       // targets depending on node u (bit k)
    std::vector<int> excl_cnt;            // exclusive ancestors per target
    std::vector<double> amort_cost;       // amortized op cost per target (credits locked excl==0!)
    std::vector<std::vector<int>> cons;   // consumer adjacency
};

static DagMetrics compute_dag_metrics(const Puzzle& p, const std::vector<DagNode>& dag,
                                      const std::vector<i64>& T_list) {
    DagMetrics m;
    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int NT = static_cast<int>(T_list.size());
    m.fanout.assign(N, 0);
    m.cons.assign(N, {});
    m.tgt_nid.assign(NT, -1);
    m.node_tgt_mask.assign(N, 0ULL);
    m.excl_cnt.assign(NT, 0);
    m.amort_cost.assign(NT, 0.0);

    std::unordered_map<i64, int> t_to_idx;
    for (int k = 0; k < NT; ++k) t_to_idx[T_list[k]] = k;
    for (int u = n_sv; u < N; ++u) {
        int p1 = dag[u].p1, p2 = dag[u].p2;
        ++m.fanout[p1]; m.cons[p1].push_back(u);
        if (p2 != p1) { ++m.fanout[p2]; m.cons[p2].push_back(u); }
        auto it = t_to_idx.find(static_cast<i64>(dag[u].val));
        if (it != t_to_idx.end()) {
            int k = it->second;
            m.tgt_nid[k] = u;
            if (k < 64) m.node_tgt_mask[u] |= (1ULL << k);
        }
    }
    // Reverse propagation: node_tgt_mask[u] = union of targets downstream of u
    for (int u = N - 1; u >= n_sv; --u) {
        u64 msk = m.node_tgt_mask[u];
        if (msk == 0ULL) continue;
        m.node_tgt_mask[dag[u].p1] |= msk;
        m.node_tgt_mask[dag[u].p2] |= msk;
    }
    for (int u = n_sv; u < N; ++u) {
        u64 msk = m.node_tgt_mask[u];
        int pc = __builtin_popcountll(msk);
        if (pc == 0) continue;
        double share = 1.0 / static_cast<double>(pc);
        for (int k = 0; k < NT && k < 64; ++k) {
            if (msk & (1ULL << k)) {
                m.amort_cost[k] += share;
                if (pc == 1) ++m.excl_cnt[k];
            }
        }
    }
    return m;
}

struct DestroyResult {
    std::vector<DagNode> base_dag;
    std::vector<int> destroyed_tidx;
    int freed_ops = 0;
};

static DestroyResult destroy_targets_and_cone(
    const Puzzle& p, const std::vector<DagNode>& dag,
    const std::vector<i64>& T_list, const DagMetrics& met,
    u64 init_destroy_mask, int max_extra_readers) {
    DestroyResult dr;
    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int NT = static_cast<int>(T_list.size());
    u64 destroy_mask = init_destroy_mask;

    // Optionally absorb up to max_extra_readers lightly coupled downstream targets to uncement fanout==2 chains!
    if (max_extra_readers > 0) {
        for (int step = 0; step < max_extra_readers; ++step) {
            // Find nodes currently exclusively owned by destroy_mask + 1 outside target
            std::array<int, 64> extra_unlock{};
            for (int u = n_sv; u < N; ++u) {
                u64 rem = met.node_tgt_mask[u] & ~destroy_mask;
                if (__builtin_popcountll(rem) == 1 && (met.node_tgt_mask[u] & destroy_mask) != 0ULL) {
                    int bit = __builtin_ctzll(rem);
                    if (bit < NT) ++extra_unlock[static_cast<size_t>(bit)];
                }
            }
            int best_k = -1, best_gain = 1;  // require unlocking >= 2 extra dead ops
            for (int k = 0; k < NT && k < 64; ++k) {
                if ((destroy_mask & (1ULL << k)) == 0ULL && extra_unlock[k] > best_gain) {
                    best_gain = extra_unlock[k];
                    best_k = k;
                }
            }
            if (best_k < 0) break;
            destroy_mask |= (1ULL << best_k);
        }
    }

    std::vector<uint8_t> keep(N, 0);
    for (int i = 0; i < n_sv; ++i) keep[i] = 1;
    for (int k = 0; k < NT && k < 64; ++k) {
        if ((destroy_mask & (1ULL << k)) == 0ULL) {
            int tn = met.tgt_nid[k];
            if (tn >= n_sv) keep[tn] = 1;
        } else {
            dr.destroyed_tidx.push_back(k);
        }
    }
    for (int u = N - 1; u >= n_sv; --u) {
        if (!keep[u]) continue;
        keep[dag[u].p1] = 1;
        keep[dag[u].p2] = 1;
    }

    dr.base_dag.reserve(N);
    std::vector<uint16_t> remap(N, 0);
    for (int u = 0; u < N; ++u) {
        if (!keep[u]) continue;
        remap[u] = static_cast<uint16_t>(dr.base_dag.size());
        DagNode dn = dag[u];
        if (u >= n_sv) { dn.p1 = remap[dn.p1]; dn.p2 = remap[dn.p2]; }
        dr.base_dag.push_back(dn);
    }
    dr.freed_ops = N - static_cast<int>(dr.base_dag.size());
    return dr;
}

static bool append_chain_to_dag(std::vector<DagNode>& dag, std::unordered_map<i64, uint16_t>& v2n,
                                const std::vector<ChainStep>& ch, i64 vl,
                                VhubWorkspace* ws_inc = nullptr, uint8_t fl = 2U) {
    for (const auto& cs : ch) {
        if (v2n.count(cs.val)) continue;
        auto i1 = v2n.find(cs.p1_val), i2 = v2n.find(cs.p2_val);
        if (i1 == v2n.end() || i2 == v2n.end()) return false;
        i64 chk = 0;
        if (!eval_op_safe(cs.op, cs.p1_val, cs.p2_val, vl, chk) || chk != cs.val) return false;
        uint16_t nid = static_cast<uint16_t>(dag.size());
        dag.push_back(DagNode{static_cast<uint64_t>(cs.val), i1->second, i2->second, cs.op});
        v2n[cs.val] = nid;
        if (ws_inc) ws_inc->add_value_incremental(cs.val, 1, fl, static_cast<int>(nid));
    }
    return true;
}

static SolveOutcome optimize_vhub_uncementer(const Puzzle& p, const VhubOpts& opts,
                                             VhubWorkspace& ws, FactorCache& fcache) {
    SolveOutcome res;
    if (!verify_program_exact(p, p.input_program)) {
        res.program = p.input_program;
        return res;
    }
    std::vector<Instr> P_best = p.input_program;
    res.program = P_best;

    std::vector<i64> T_list;
    {
        std::unordered_set<i64> sv_s(p.starting_values.begin(), p.starting_values.end());
        for (i64 t : p.targets) if (!sv_s.count(t)) T_list.push_back(t);
        std::sort(T_list.begin(), T_list.end());
        T_list.erase(std::unique(T_list.begin(), T_list.end()), T_list.end());
    }
    const int NT = static_cast<int>(T_list.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    const i64 vl = p.value_limit;
    if (NT < 2 || P_best.size() <= 10) return res;

    std::vector<DagNode> D_work = lift_program_to_dag(p, P_best, true);
    if (D_work.empty()) D_work = lift_program_to_dag(p, P_best, false);
    if (D_work.empty()) return res;

    int cur_work_len = static_cast<int>(P_best.size());
    int best_len = static_cast<int>(P_best.size());
    int best_peak = INF_INT;
    {
        auto sr0 = schedule_dag_to_48(p, D_work, opts.seed, false);
        if (sr0.valid) {
            best_peak = sr0.peak_live;
            if (static_cast<int>(sr0.program.size()) < best_len) {
                P_best = sr0.program;
                best_len = static_cast<int>(P_best.size());
                cur_work_len = best_len;
            }
        }
    }

    const double tpp = (opts.time_per_puzzle > 0.0) ? opts.time_per_puzzle : 14.0;
    const auto t_start = std::chrono::steady_clock::now();
    const auto deadline = t_start + std::chrono::milliseconds(static_cast<int64_t>(tpp * 1000.0));
    const u64 pseed = splitmix64(opts.seed ^ hash_puzzle_u64(p));
    FastRng rng(pseed);
    const int inner_bw = (opts.beam_w > 0) ? std::max(120, std::min(1200, opts.beam_w)) : 600;

    BootstrapCatalog boot = bootstrap_small_constants(p);

    // Cached hub scan over ALL NT targets of D_work (including locked excl == 0!)
    u64 cached_dag_hash = 0;
    VhubSearchResult cached_hubs;
    DagMetrics cached_met;
    auto ensure_work_state = [&]() {
        u64 h = hash_dag_u64(D_work);
        if (h == cached_dag_hash) return;
        cached_dag_hash = h;
        cached_met = compute_dag_metrics(p, D_work, T_list);
        // Use a representative subset (sv + small + high-fanout) so hubs aren't polluted by targets
        std::vector<uint16_t> rep_ids;
        rep_ids.reserve(128);
        std::vector<std::pair<int, int>> non_t;
        for (int u = 0; u < static_cast<int>(D_work.size()); ++u) {
            if (u < n_sv) rep_ids.push_back(static_cast<uint16_t>(u));
            else if (D_work[u].val <= 4096 || cached_met.fanout[u] >= 2) non_t.push_back({cached_met.fanout[u], u});
        }
        std::sort(non_t.begin(), non_t.end(), std::greater<>());
        for (size_t i = 0; i < non_t.size() && rep_ids.size() < 96; ++i) rep_ids.push_back(static_cast<uint16_t>(non_t[i].second));
        ws.build_from_dag(p, D_work, &rep_ids);
        // Give locked excl == 0 targets realistic credit using max(amort_cost, standalone_est * 0.7)
        std::vector<double> est_no_H(NT, 0.0);
        for (int k = 0; k < NT; ++k) {
            double stand = std::max(3.0, static_cast<double>(bitlen64(T_list[k])) / 5.4);
            est_no_H[k] = std::max(cached_met.amort_cost[k], stand * 0.75);
        }
        cached_hubs = find_virtual_hubs(p, T_list, est_no_H, ws, boot, fcache, opts, 0);
    };

    int sa_iters_max = std::max(10, opts.sa_iters);
    int bonus_iters = 0;
    int stagnant = 0;

    auto eval_and_accept = [&](const std::vector<DagNode>& raw_cand, double temp, bool force_deterministic) -> bool {
        if (raw_cand.empty()) return false;
        auto rw = algebraic_rewrite_dag(p, raw_cand);
        if (rw.empty()) return false;
        int dag_ops = static_cast<int>(rw.size()) - n_sv;
        if (dag_ops > cur_work_len + 3) return false;
        auto sr = schedule_dag_to_48(p, rw, splitmix64(pseed ^ static_cast<u64>(dag_ops) ^ rng.next()), true);
        if (!sr.valid || !verify_program_exact(p, sr.program)) return false;
        int plen = static_cast<int>(sr.program.size());
        if (plen < best_len || (plen == best_len && sr.peak_live < best_peak)) {
            bool strict_win = (plen < best_len);
            P_best = sr.program;
            best_len = plen;
            best_peak = sr.peak_live;
            D_work = std::move(rw);
            cur_work_len = plen;
            if (strict_win) { stagnant = 0; bonus_iters = std::min(120, bonus_iters + 15); }
            return strict_win;
        }
        int delta = plen - cur_work_len;
        if (delta <= 0) {
            D_work = std::move(rw);
            cur_work_len = plen;
            return false;
        }
        if (!force_deterministic && delta <= 2 && temp > 0.01 &&
            rng.uniform01() < std::exp(-static_cast<double>(delta) / temp)) {
            D_work = std::move(rw);
            cur_work_len = plen;
        }
        return false;
    };

    // Helper: rebuild a DestroyResult using a given VirtualHub (or TwoLevelHub)
    auto rebuild_with_vhub = [&](const DestroyResult& dr, const VirtualHub* vh,
                                 const TwoLevelHub* tl, int b_w,
                                 std::chrono::steady_clock::time_point mv_deadline) -> std::vector<DagNode> {
        std::vector<DagNode> work = dr.base_dag;
        std::unordered_map<i64, uint16_t> v2n;
        v2n.reserve(work.size() * 2 + 64);
        for (size_t i = 0; i < work.size(); ++i) v2n[static_cast<i64>(work[i].val)] = static_cast<uint16_t>(i);
        ws.build_from_dag(p, work);

        DeriveOpts dopts;
        dopts.beam_w = b_w;
        dopts.r1_sorted_cap = 32000;
        dopts.r1_scan_cap = 8000;
        dopts.r1_cong_divs_root = 32;
        dopts.shift_fac_v_lim = 36;
        dopts.rho_steps = 120;
        dopts.boot = &boot;

        std::unordered_set<int> rebuilt_set;
        auto derive_and_append_t = [&](i64 T, i64 H, i64 m, int d, i64 e_s, i64 aff_R) -> bool {
            if (v2n.count(T)) return true;
            int bdg = std::max(18, bitlen64(T) / 2 + 8);
            std::vector<ChainStep> ch;
            if (H > 0) ch = derive_from_hub(T, H, m, d, e_s, aff_R, ws, vl, bdg, fcache, dopts, mv_deadline);
            else ch = derive_on_vdag(T, ws, vl, bdg, fcache, dopts, mv_deadline);
            if (ch.empty()) return false;
            return append_chain_to_dag(work, v2n, ch, vl, &ws, 2U);
        };

        std::unordered_set<int> dr_set(dr.destroyed_tidx.begin(), dr.destroyed_tidx.end());
        if (tl != nullptr) {
            if (!v2n.count(tl->G)) {
                auto ch = derive_on_vdag(tl->G, ws, vl, std::max(16, bitlen64(tl->G) / 2 + 8), fcache, dopts, mv_deadline);
                if (ch.empty() || !append_chain_to_dag(work, v2n, ch, vl, &ws, 2U)) return {};
            }
            for (size_t ri = 0; ri < tl->level1_hubs.size(); ++ri) {
                const auto& l1 = tl->level1_hubs[ri];
                if (!v2n.count(l1.H)) {
                    auto ch = derive_from_hub(l1.H, tl->G, tl->a_list[ri], 1, tl->u_list[ri], 0,
                                              ws, vl, std::max(18, bitlen64(l1.H) / 2 + 8), fcache, dopts, mv_deadline);
                    if (ch.empty() || !append_chain_to_dag(work, v2n, ch, vl, &ws, 2U)) return {};
                }
                for (size_t ti = 0; ti < l1.members.size(); ++ti) {
                    int k = l1.members[ti];
                    if (!dr_set.count(k) || rebuilt_set.count(k)) continue;
                    if (!derive_and_append_t(T_list[k], l1.H, l1.m_list[ti], l1.d_list[ti], l1.e_list[ti], l1.affine_R)) return {};
                    rebuilt_set.insert(k);
                }
            }
        } else if (vh != nullptr) {
            if (!v2n.count(vh->H)) {
                auto ch = derive_on_vdag(vh->H, ws, vl, std::max(18, bitlen64(vh->H) / 2 + 8), fcache, dopts, mv_deadline);
                if (ch.empty() || !append_chain_to_dag(work, v2n, ch, vl, &ws, 2U)) return {};
            }
            if (vh->affine_R >= 16 && !v2n.count(vh->affine_R)) {
                auto ch = derive_on_vdag(vh->affine_R, ws, vl, std::max(16, bitlen64(vh->affine_R) / 2 + 8), fcache, dopts, mv_deadline);
                if (ch.empty() || !append_chain_to_dag(work, v2n, ch, vl, &ws, 2U)) return {};
            }
            std::vector<size_t> ord(vh->members.size());
            std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return std::abs(vh->e_list[a]) < std::abs(vh->e_list[b]); });
            for (size_t idx : ord) {
                int k = vh->members[idx];
                if (!dr_set.count(k) || rebuilt_set.count(k)) continue;
                if (!derive_and_append_t(T_list[k], vh->H, vh->m_list[idx], vh->d_list[idx], vh->e_list[idx], vh->affine_R)) return {};
                rebuilt_set.insert(k);
            }
        }

        // Rebuild any remaining destroyed targets (e.g. absorbed extra readers)
        std::vector<int> rem_k;
        for (int k : dr.destroyed_tidx) if (!rebuilt_set.count(k) && !v2n.count(T_list[k])) rem_k.push_back(k);
        while (!rem_k.empty()) {
            if (std::chrono::steady_clock::now() >= mv_deadline) return {};
            int best_pos = 0; double best_ec = 1e30;
            for (size_t i = 0; i < rem_k.size(); ++i) {
                double ec = fast_est_target_cost(T_list[rem_k[i]], ws, vl, boot);
                if (ec < best_ec) { best_ec = ec; best_pos = static_cast<int>(i); }
            }
            int k = rem_k[best_pos];
            rem_k[best_pos] = rem_k.back(); rem_k.pop_back();
            if (!derive_and_append_t(T_list[k], 0, 0, 1, 0, 0)) return {};
            // Abort early if already clearly bloated
            if (static_cast<int>(work.size()) - n_sv > cur_work_len + 6) return {};
        }
        return work;
    };

    // Helper: rebuild a DestroyResult via iterative 2-Level Virtual-Hub Tree on D_base (Move C / Move B)
    auto rebuild_with_vhub_tree = [&](const DestroyResult& dr, int b_w,
                                      std::chrono::steady_clock::time_point mv_deadline) -> std::vector<DagNode> {
        std::vector<DagNode> work = dr.base_dag;
        std::unordered_map<i64, uint16_t> v2n;
        v2n.reserve(work.size() * 2 + 64);
        for (size_t i = 0; i < work.size(); ++i) v2n[static_cast<i64>(work[i].val)] = static_cast<uint16_t>(i);
        ws.build_from_dag(p, work);

        DeriveOpts dopts;
        dopts.beam_w = b_w; dopts.r1_sorted_cap = 28000; dopts.r1_scan_cap = 7000;
        dopts.r1_cong_divs_root = 28; dopts.shift_fac_v_lim = 30; dopts.rho_steps = 100; dopts.boot = &boot;

        std::vector<i64> U;
        for (int k : dr.destroyed_tidx) if (!v2n.count(T_list[k])) U.push_back(T_list[k]);
        int since_h = 99;
        while (!U.empty() && std::chrono::steady_clock::now() < mv_deadline) {
            std::vector<double> U_est(U.size());
            for (size_t i = 0; i < U.size(); ++i) U_est[i] = fast_est_target_cost(U[i], ws, vl, boot);
            bool used = false;
            if (U.size() >= 2 && since_h >= 2) {
                VhubOpts hopts = opts;
                hopts.r2_small_cap = std::min(opts.r2_small_cap, 30000);
                auto vres = find_virtual_hubs(p, U, U_est, ws, boot, fcache, hopts, 0);
                since_h = 0;
                if (!vres.two_level.empty() && vres.two_level[0].net_gain >= 0.8) {
                    const auto& tl = vres.two_level[0];
                    if (!v2n.count(tl.G)) {
                        auto ch = derive_on_vdag(tl.G, ws, vl, std::max(16, bitlen64(tl.G) / 2 + 8), fcache, dopts, mv_deadline);
                        if (!ch.empty()) append_chain_to_dag(work, v2n, ch, vl, &ws, 2U);
                    }
                    for (size_t ri = 0; ri < tl.level1_hubs.size(); ++ri) {
                        const auto& l1 = tl.level1_hubs[ri];
                        if (!v2n.count(l1.H) && v2n.count(tl.G)) {
                            auto ch = derive_from_hub(l1.H, tl.G, tl.a_list[ri], 1, tl.u_list[ri], 0,
                                                      ws, vl, std::max(18, bitlen64(l1.H) / 2 + 8), fcache, dopts, mv_deadline);
                            if (!ch.empty()) append_chain_to_dag(work, v2n, ch, vl, &ws, 2U);
                        }
                        if (v2n.count(l1.H)) {
                            for (size_t ti = 0; ti < l1.members.size(); ++ti) {
                                i64 T = U[static_cast<size_t>(l1.members[ti])];
                                if (v2n.count(T)) continue;
                                auto ch = derive_from_hub(T, l1.H, l1.m_list[ti], l1.d_list[ti], l1.e_list[ti], l1.affine_R,
                                                          ws, vl, std::max(18, bitlen64(T) / 2 + 8), fcache, dopts, mv_deadline);
                                if (!ch.empty()) append_chain_to_dag(work, v2n, ch, vl, &ws, 2U);
                            }
                        }
                    }
                    used = true; since_h = 99;
                } else if (!vres.primary.empty() && vres.primary[0].net_gain >= 0.4) {
                    const auto& vh = vres.primary[0];
                    if (!v2n.count(vh.H)) {
                        auto ch = derive_on_vdag(vh.H, ws, vl, std::max(18, bitlen64(vh.H) / 2 + 8), fcache, dopts, mv_deadline);
                        if (!ch.empty()) append_chain_to_dag(work, v2n, ch, vl, &ws, 2U);
                    }
                    if (vh.affine_R >= 16 && !v2n.count(vh.affine_R)) {
                        auto ch = derive_on_vdag(vh.affine_R, ws, vl, std::max(16, bitlen64(vh.affine_R) / 2 + 8), fcache, dopts, mv_deadline);
                        if (!ch.empty()) append_chain_to_dag(work, v2n, ch, vl, &ws, 2U);
                    }
                    if (v2n.count(vh.H)) {
                        for (size_t ti = 0; ti < vh.members.size(); ++ti) {
                            i64 T = U[static_cast<size_t>(vh.members[ti])];
                            if (v2n.count(T)) continue;
                            auto ch = derive_from_hub(T, vh.H, vh.m_list[ti], vh.d_list[ti], vh.e_list[ti], vh.affine_R,
                                                      ws, vl, std::max(18, bitlen64(T) / 2 + 8), fcache, dopts, mv_deadline);
                            if (!ch.empty()) append_chain_to_dag(work, v2n, ch, vl, &ws, 2U);
                        }
                        used = true; since_h = 99;
                    }
                }
            }
            if (!used) {
                size_t bi = 0;
                for (size_t i = 1; i < U_est.size(); ++i) if (U_est[i] < U_est[bi]) bi = i;
                i64 T = U[bi];
                auto ch = derive_on_vdag(T, ws, vl, std::max(18, bitlen64(T) / 2 + 8), fcache, dopts, mv_deadline);
                if (ch.empty() || !append_chain_to_dag(work, v2n, ch, vl, &ws, 2U)) return {};
                ++since_h;
            }
            U.erase(std::remove_if(U.begin(), U.end(), [&](i64 t) { return v2n.count(t) != 0; }), U.end());
            if (static_cast<int>(work.size()) - n_sv > cur_work_len + 8) return {};
        }
        return U.empty() ? work : std::vector<DagNode>{};
    };

    // --- Phase 0: Deterministic Virtual-Hub Sweep over ALL NT targets (incl. excl==0!) ---
    ensure_work_state();
    {
        const size_t max_p0 = std::min<size_t>(cached_hubs.primary.size(), 12);
        for (size_t hi = 0; hi < max_p0 && std::chrono::steady_clock::now() < deadline; ++hi) {
            ensure_work_state();
            if (hi >= cached_hubs.primary.size()) break;
            const auto vh = cached_hubs.primary[hi];
            if (vh.members.size() < 2 || vh.members.size() > 12) continue;
            for (int extra_r : {0, 4}) {
                if (std::chrono::steady_clock::now() >= deadline) break;
                auto dr = destroy_targets_and_cone(p, D_work, T_list, cached_met, vh.cluster_mask, extra_r);
                if (dr.freed_ops <= 2) continue;
                auto mv_dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(700));
                auto cand = rebuild_with_vhub(dr, &vh, nullptr, inner_bw, mv_dl);
                if (eval_and_accept(cand, 0.0, true)) break;
            }
        }
        if (!cached_hubs.two_level.empty() && std::chrono::steady_clock::now() < deadline) {
            ensure_work_state();
            if (!cached_hubs.two_level.empty()) {
                const auto tl = cached_hubs.two_level[0];
                auto dr = destroy_targets_and_cone(p, D_work, T_list, cached_met, tl.union_mask, 2);
                auto mv_dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(900));
                auto cand = rebuild_with_vhub(dr, nullptr, &tl, inner_bw, mv_dl);
                eval_and_accept(cand, 0.0, true);
            }
        }
    }

    // --- Adaptive SA Loop: Move A (45%), Move B (30%), Move C (25%) ---
    const int eff_total = sa_iters_max;
    for (int iter = 0; iter < eff_total + bonus_iters; ++iter) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        double frac = std::min(1.0, static_cast<double>(iter) / std::max(1, eff_total));
        double temp = 1.2 * std::pow(0.05 / 1.2, frac);
        if (stagnant >= 45) { temp = 0.85; stagnant = 0; }
        ++stagnant;

        ensure_work_state();
        int roll = rng.randint(0, 99);
        auto mv_dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(650));

        if (roll < 45) {
            // Move A: Destructive Virtual-Hub Cluster Rebuild (incl. locked excl==0 targets!)
            if (!cached_hubs.two_level.empty() && rng.uniform01() < 0.25) {
                const auto& tl = cached_hubs.two_level[static_cast<size_t>(rng.randint(0, static_cast<int>(cached_hubs.two_level.size()) - 1))];
                int extra_r = rng.randint(0, 3);
                auto dr = destroy_targets_and_cone(p, D_work, T_list, cached_met, tl.union_mask, extra_r);
                auto cand = rebuild_with_vhub(dr, nullptr, &tl, inner_bw, mv_dl);
                eval_and_accept(cand, temp, false);
            } else if (!cached_hubs.primary.empty()) {
                int lim = std::min<int>(16, static_cast<int>(cached_hubs.primary.size()));
                const auto& vh = cached_hubs.primary[static_cast<size_t>(rng.randint(0, lim - 1))];
                if (vh.members.size() >= 2 && vh.members.size() <= 12) {
                    int extra_r = rng.randint(0, 4);
                    auto dr = destroy_targets_and_cone(p, D_work, T_list, cached_met, vh.cluster_mask, extra_r);
                    auto cand = rebuild_with_vhub(dr, &vh, nullptr, inner_bw, mv_dl);
                    eval_and_accept(cand, temp, false);
                }
            } else {
                roll = 55;  // fall through to Move B
            }
        }
        if (roll >= 45 && roll < 75) {
            // Move B: Parasitic-Chain Uncementing (fanout==2 heavy backbone smashing)
            struct SmashCand { int nid; int freed; u64 mask; };
            std::vector<SmashCand> scands;
            const int N = static_cast<int>(D_work.size());
            std::unordered_set<i64> tset(T_list.begin(), T_list.end());
            for (int max_fo = 2; max_fo <= 3 && scands.empty(); ++max_fo) {
                int min_freed = (D_work.size() < 60) ? 4 : 8;
                for (int u = n_sv; u < N; ++u) {
                    if (cached_met.fanout[u] != max_fo && !(max_fo == 3 && cached_met.fanout[u] == 2)) continue;
                    if (tset.count(static_cast<i64>(D_work[u].val))) continue;
                    u64 msk = cached_met.node_tgt_mask[u];
                    int pc = __builtin_popcountll(msk);
                    if (pc < 1 || pc > 10) continue;
                    // Count freed nodes via reverse keep check
                    auto dr_sz = 0;
                    for (int v = n_sv; v <= u; ++v) {
                        if (cached_met.node_tgt_mask[v] != 0ULL && (cached_met.node_tgt_mask[v] & ~msk) == 0ULL) ++dr_sz;
                    }
                    if (dr_sz >= min_freed) scands.push_back(SmashCand{u, dr_sz, msk});
                }
            }
            if (!scands.empty()) {
                std::sort(scands.begin(), scands.end(), [](const SmashCand& a, const SmashCand& b) { return a.freed > b.freed; });
                int pick = rng.randint(0, std::min<int>(11, static_cast<int>(scands.size()) - 1));
                auto dr = destroy_targets_and_cone(p, D_work, T_list, cached_met, scands[static_cast<size_t>(pick)].mask, 0);
                auto cand = rebuild_with_vhub_tree(dr, std::min(inner_bw, 450), mv_dl);
                eval_and_accept(cand, temp, false);
            }
        } else if (roll >= 75) {
            // Move C: Heavy 2-Level Basin Reset (30-50% of targets) + Virtual-Hub Tree + fast polish
            int lo_k = std::max(std::min(3, NT), (NT * 30) / 100);
            int hi_k = std::min(16, std::max(lo_k, (NT * 50) / 100));
            int K = rng.randint(lo_k, hi_k);
            u64 dmask = 0ULL;
            int strat = rng.randint(0, 2);
            std::vector<int> order(NT);
            std::iota(order.begin(), order.end(), 0);
            if (strat == 0) {
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    return cached_met.amort_cost[a] > cached_met.amort_cost[b];
                });
            } else if (strat == 1) {
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    if (cached_met.excl_cnt[a] != cached_met.excl_cnt[b]) return cached_met.excl_cnt[a] < cached_met.excl_cnt[b];
                    return cached_met.amort_cost[a] > cached_met.amort_cost[b];
                });
            } else {
                for (int i = NT - 1; i > 0; --i) std::swap(order[i], order[static_cast<size_t>(rng.randint(0, i))]);
            }
            for (int i = 0; i < K && i < NT && order[i] < 64; ++i) dmask |= (1ULL << order[i]);
            auto dr = destroy_targets_and_cone(p, D_work, T_list, cached_met, dmask, 0);
            auto cand = rebuild_with_vhub_tree(dr, std::min(inner_bw, 400), mv_dl);
            if (!cand.empty()) {
                // 1 fast deterministic congruence/residual polish pass
                auto washed = prefix_wash_dag(p, cand, boot, ws, fcache, true, mv_dl);
                eval_and_accept(washed.empty() ? cand : washed, temp, false);
            }
        }
    }

    res.program = P_best;
    res.peak_live = best_peak;
    if (opts.debug_stats) {
        std::cerr << "[opt " << p.id << "] " << p.input_program.size() << " -> " << P_best.size()
                  << " (saved " << (static_cast<int>(p.input_program.size()) - static_cast<int>(P_best.size()))
                  << ", peak=" << best_peak << ")\n";
    }
    return res;
}

// ============================================================================
// 10. Minimal Strict JSONL Parser, Serializer & OpenMP Main Entrypoint
// ============================================================================

static void skip_ws(const std::string& s, size_t& pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
}

static bool parse_string(const std::string& s, size_t& pos, std::string& out) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos; out.clear();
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
        } else out.push_back(c);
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
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') { v = v * 10ULL + static_cast<u64>(s[pos++] - '0'); }
    out = neg ? -static_cast<i64>(v) : static_cast<i64>(v);
    return true;
}

static bool parse_i64_array(const std::string& s, size_t& pos, std::vector<i64>& out) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') return false;
    ++pos; out.clear(); skip_ws(s, pos);
    if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
    while (pos < s.size()) {
        i64 v = 0;
        if (!parse_i64(s, pos, v)) return false;
        out.push_back(v); skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
        if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
        return false;
    }
    return false;
}

static bool parse_program_array(const std::string& s, size_t& pos, std::vector<Instr>& out) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') return false;
    ++pos; out.clear(); skip_ws(s, pos);
    if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
    while (pos < s.size()) {
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != '[') return false;
        ++pos;
        std::string op_s; i64 ri = 0, rj = 0, rd = 0;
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
    if (c == '"') { std::string tmp; parse_string(s, pos, tmp); }
    else if (c == '[' || c == '{') {
        char open = c, close = (c == '[') ? ']' : '}';
        int depth = 0; bool in_str = false;
        while (pos < s.size()) {
            char ch = s[pos++];
            if (in_str) { if (ch == '\\' && pos < s.size()) ++pos; else if (ch == '"') in_str = false; }
            else { if (ch == '"') in_str = true; else if (ch == open) ++depth; else if (ch == close && --depth == 0) break; }
        }
    } else {
        while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
               s[pos] != ' ' && s[pos] != '\t' && s[pos] != '\r' && s[pos] != '\n') ++pos;
    }
}

static bool parse_puzzle_json(const std::string& line, Puzzle& p) {
    size_t pos = 0; skip_ws(line, pos);
    if (pos >= line.size() || line[pos] != '{') return false;
    ++pos; p = Puzzle{};
    while (pos < line.size()) {
        skip_ws(line, pos);
        if (pos < line.size() && line[pos] == '}') { ++pos; return true; }
        std::string key;
        if (!parse_string(line, pos, key)) return false;
        skip_ws(line, pos); if (pos >= line.size() || line[pos++] != ':') return false;
        if (key == "id") { if (!parse_string(line, pos, p.id)) return false; }
        else if (key == "starting_values") { if (!parse_i64_array(line, pos, p.starting_values)) return false; }
        else if (key == "targets") { if (!parse_i64_array(line, pos, p.targets)) return false; }
        else if (key == "value_limit") { if (!parse_i64(line, pos, p.value_limit)) return false; }
        else if (key == "registers") { i64 r = 48; if (!parse_i64(line, pos, r)) return false; p.registers = static_cast<int>(r); }
        else if (key == "program") { if (!parse_program_array(line, pos, p.input_program)) return false; }
        else skip_json_value(line, pos);
        skip_ws(line, pos);
        if (pos < line.size() && line[pos] == ',') { ++pos; continue; }
        if (pos < line.size() && line[pos] == '}') { ++pos; return true; }
        return false;
    }
    return false;
}

static std::string escape_json_str(const std::string& s) {
    std::string out; out.reserve(s.size() + 2);
    for (char c : s) { if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); } else out.push_back(c); }
    return out;
}

static std::string serialize_program_json(const std::vector<Instr>& prog) {
    std::string out; out.reserve(prog.size() * 14 + 4);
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

    VhubOpts opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) opts.mode = argv[++i];
        else if (arg == "--seed" && i + 1 < argc) opts.seed = static_cast<u64>(std::strtoull(argv[++i], nullptr, 10));
        else if (arg == "--time-per-puzzle" && i + 1 < argc) opts.time_per_puzzle = std::atof(argv[++i]);
        else if (arg == "--sa-iters" && i + 1 < argc) opts.sa_iters = std::atoi(argv[++i]);
        else if (arg == "--beam-w" && i + 1 < argc) opts.beam_w = std::atoi(argv[++i]);
        else if (arg == "--trajectories" && i + 1 < argc) opts.trajectories = std::atoi(argv[++i]);
        else if (arg == "--r2-small-cap" && i + 1 < argc) opts.r2_small_cap = std::atoi(argv[++i]);
        else if (arg == "--test-vhubs") opts.test_vhubs = true;
        else if (arg == "--no-prefix-wash") opts.enable_prefix_wash = false;
        else if (arg == "--no-gen-a") opts.enable_gen_a = false;
        else if (arg == "--no-gen-b") opts.enable_gen_b = false;
        else if (arg == "--debug-stats") opts.debug_stats = true;
    }

    std::vector<Puzzle> puzzles;
    std::string line;
    while (std::getline(std::cin, line)) {
        size_t pos = 0; skip_ws(line, pos);
        if (pos >= line.size()) continue;
        Puzzle p;
        if (!parse_puzzle_json(line, p)) {
            std::cerr << "Failed to parse JSON line\n";
            return 1;
        }
        puzzles.push_back(std::move(p));
    }

    if (opts.test_vhubs) {
        VhubWorkspace ws; FactorCache fc;
        for (const auto& p : puzzles) {
            auto boot = bootstrap_small_constants(p);
            std::vector<i64> targets;
            std::unordered_set<i64> sv_s(p.starting_values.begin(), p.starting_values.end());
            for (i64 t : p.targets) if (!sv_s.count(t)) targets.push_back(t);
            std::sort(targets.begin(), targets.end());
            targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
            PartialDagState st; st.init(p, targets); apply_bootstrap_seed(st, p, targets, boot, 1);
            ws.build_from_dag(p, st.dag);
            std::vector<double> est(targets.size());
            for (size_t i = 0; i < targets.size(); ++i) est[i] = fast_est_target_cost(targets[i], ws, p.value_limit, boot);
            auto vr = find_virtual_hubs(p, targets, est, ws, boot, fc, opts, 0);
            std::string out = "{\"id\":\"" + escape_json_str(p.id) + "\",\"primary\":[";
            for (size_t i = 0; i < vr.primary.size(); ++i) {
                if (i > 0) out += ",";
                const auto& vh = vr.primary[i];
                out += "{\"H\":" + std::to_string(vh.H) + ",\"k\":" + std::to_string(vh.members.size()) +
                       ",\"gain\":" + std::to_string(vh.net_gain) + ",\"src\":" + std::to_string(vh.source) +
                       ",\"affine_R\":" + std::to_string(vh.affine_R) + "}";
            }
            out += "],\"level1_count\":" + std::to_string(vr.level1_pool.size()) + ",\"two_level\":[";
            for (size_t i = 0; i < vr.two_level.size(); ++i) {
                if (i > 0) out += ",";
                const auto& tl = vr.two_level[i];
                out += "{\"G\":" + std::to_string(tl.G) + ",\"n_l1\":" + std::to_string(tl.level1_hubs.size()) +
                       ",\"gain\":" + std::to_string(tl.net_gain) + "}";
            }
            out += "]}\n";
            std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
        }
        std::cout.flush();
        return 0;
    }

    const bool is_opt = (opts.mode == "optimize");
    const size_t N = puzzles.size();
    std::vector<SolveOutcome> results(N);

#ifdef _OPENMP
    int max_t = std::min(omp_get_max_threads(), 8);
    omp_set_num_threads(max_t);
#pragma omp parallel
    {
        VhubWorkspace ws;
        FactorCache fcache;
#pragma omp for schedule(dynamic, 1)
        for (int64_t idx = 0; idx < static_cast<int64_t>(N); ++idx) {
            results[static_cast<size_t>(idx)] = is_opt
                ? optimize_vhub_uncementer(puzzles[static_cast<size_t>(idx)], opts, ws, fcache)
                : solve_fresh_vhub_tree(puzzles[static_cast<size_t>(idx)], opts, ws, fcache);
        }
    }
#else
    VhubWorkspace ws; FactorCache fcache;
    for (size_t idx = 0; idx < N; ++idx) {
        results[idx] = is_opt ? optimize_vhub_uncementer(puzzles[idx], opts, ws, fcache)
                              : solve_fresh_vhub_tree(puzzles[idx], opts, ws, fcache);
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
