// Target-to-Target Arborescence, Hidden-Ancestor p/q Peeling & Edge-Residual
// Circuit Re-Synthesizer (src/cpp/arbor_opt.cpp -> bin/arbor_opt.exe)
// Santa 2026 - The Elf Calculator
//
// Compiled with:
//   g++ -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra src/cpp/arbor_opt.cpp -o bin/arbor_opt.exe

#include <algorithm>
#include <array>
#include <atomic>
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

struct ArborOpts {
    int sa_iters = 120;
    double time_per_puzzle = 18.0;
    u64 seed = 42ULL;
    int r2_small_cap = 1000000;
    int r2_fast_cap = 500000;
    std::string export_basins_path;
    bool enable_mode1 = true;
    bool enable_mode2 = true;
    bool enable_rat = true;
    bool enable_cf_ext = true;
    bool enable_layer2 = true;
    bool enable_diff_gcd = true;
    bool enable_tri = true;
    bool enable_wtri = true;
    bool enable_gcd = true;
    bool enable_polish = true;
    bool enable_remat = true;
    bool enable_chokepoint = true;
    bool enable_r1_div = true;
    bool enable_r2_shift = true;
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

static inline int popcount64(u64 m) {
    return __builtin_popcountll(m);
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
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    return static_cast<i64>(fast_ugcd(static_cast<u64>(a), static_cast<u64>(b)));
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
//    & Bootstrap Small Constants (depth <= 4 BFS in [1..4096])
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

struct FactorCache {
    struct Entry {
        std::vector<u64> factors;
        uint16_t tried_rho = 0;
        bool complete = true;
    };
    std::unordered_map<u64, Entry> cache;

    void clear() { cache.clear(); }

    const Entry& factor_entry(u64 n, int rho_steps = 1000, bool ext_trial = false) {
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
        if (ext_trial && rem >= 200ULL * 200ULL) {
            for (u64 d = 211; d <= 4096 && d * d <= rem; d += 2) {
                if (d % 3 == 0 || d % 5 == 0) continue;
                while (rem % d == 0) {
                    ent.factors.push_back(d);
                    rem /= d;
                }
            }
        }
        const u64 min_comp = ext_trial ? (4097ULL * 4097ULL) : (200ULL * 200ULL);
        if (rem > 1) {
            if (rem < min_comp) {
                ent.factors.push_back(rem);
            } else {
                std::vector<u64> stk = {rem};
                int splits = 0;
                int step_budget = rho_steps;
                while (!stk.empty() && splits < 16) {
                    u64 cur = stk.back();
                    stk.pop_back();
                    if (cur <= 1) continue;
                    if (cur < min_comp || is_prime64(cur)) {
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

    const std::vector<u64>& factor(u64 n, int rho_steps = 1000, bool ext_trial = false) {
        return factor_entry(n, rho_steps, ext_trial).factors;
    }
};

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
        const size_t prev_lim = (d <= 3) ? layer_prev.size() : std::min<size_t>(layer_prev.size(), 260);
        const size_t all_lim = (d <= 3) ? all_vals.size() : std::min<size_t>(all_vals.size(), 520);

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

// ============================================================================
// 3. Post-Schedule SSA CSE + DCE, DAG Operations & Algebraic Rewrite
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

// ============================================================================
// 4. Exact 48-Register Scheduler (Stage 2.5 Squeezing + 1-Op Live-Range
//    Splitting Rematerialization) & Pressure / Peak-Live Estimators
// ============================================================================

struct ScheduleResult {
    bool valid = false;
    std::vector<Instr> program;
    std::vector<int> topo_order;
    std::vector<DagNode> sched_dag;  // non-empty when remat_clones > 0
    int peak_live = 0;
    bool used_spill = false;
    int remat_clones = 0;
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

// Fast peak-live register estimate (< 0.1 ms) for Phase 2 BackboneOrderSA scoring
static int fast_est_peak_live(const Puzzle& p, const std::vector<DagNode>& dag) {
    const int N = static_cast<int>(dag.size());
    const int n_sv = static_cast<int>(p.starting_values.size());
    if (N <= n_sv) return 0;
    std::vector<int> rem_c(N, 0), indeg(N, 0);
    int total_edges = 0;
    for (int u = n_sv; u < N; ++u) {
        int p1 = dag[u].p1, p2 = dag[u].p2;
        ++rem_c[p1]; ++total_edges;
        if (p1 >= n_sv) ++indeg[u];
        if (p2 != p1) { ++rem_c[p2]; ++total_edges; if (p2 >= n_sv) ++indeg[u]; }
    }
    std::vector<int> init_fc = rem_c;
    // Quick greedy min-live-delta peak
    std::vector<int> off(N + 1, 0);
    for (int i = 0; i < N; ++i) off[i + 1] = off[i] + rem_c[i];
    std::vector<int> csr(static_cast<size_t>(total_edges)), cur_pos = off;
    for (int u = n_sv; u < N; ++u) {
        csr[cur_pos[dag[u].p1]++] = u;
        if (dag[u].p2 != dag[u].p1) csr[cur_pos[dag[u].p2]++] = u;
    }
    std::vector<int> ready;
    ready.reserve(N);
    int live = 0;
    for (int i = 0; i < n_sv; ++i) if (rem_c[i] > 0) ++live;
    int peak = live;
    for (int u = n_sv; u < N; ++u) if (indeg[u] == 0) ready.push_back(u);
    while (!ready.empty()) {
        int best_pos = 0;
        double best_key = 1e30;
        for (size_t idx = 0; idx < ready.size(); ++idx) {
            int u = ready[idx], p1 = dag[u].p1, p2 = dag[u].p2;
            int freed = (rem_c[p1] == 1 ? 1 : 0) + ((p2 != p1 && rem_c[p2] == 1) ? 1 : 0);
            int delta = (rem_c[u] > 0 ? 1 : 0) - freed;
            int min_prem = std::min(rem_c[p1], rem_c[p2]);
            double key = delta * 1000.0 + min_prem * 12.0 + rem_c[u] * 1.5;
            if (key < best_key) { best_key = key; best_pos = static_cast<int>(idx); }
        }
        int u = ready[best_pos];
        ready[best_pos] = ready.back();
        ready.pop_back();
        int p1 = dag[u].p1, p2 = dag[u].p2, freed = 0;
        if (--rem_c[p1] == 0) ++freed;
        if (p2 != p1 && --rem_c[p2] == 0) ++freed;
        int pk_u = live + (freed == 0 ? 1 : 0);
        if (pk_u > peak) peak = pk_u;
        live = live - freed + (init_fc[u] > 0 ? 1 : 0);
        for (int e = off[u]; e < off[u + 1]; ++e) {
            int v = csr[e];
            if (--indeg[v] == 0) ready.push_back(v);
        }
    }
    return peak;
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
};

static ScheduleResult schedule_pruned_dag_stage2(const Puzzle& p, const std::vector<DagNode>& dag,
                                                 u64 rng_seed, bool allow_spill,
                                                 Stage2Diag* diag_out = nullptr) {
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
        int pk = simulate_dag_order_no_spill(p, dag, ord, cand_prog);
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
            int pk = simulate_dag_order_no_spill(p, dag, best_order, cand_prog);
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
                    int pk = simulate_dag_order_no_spill(p, dag, best_order, cand_prog);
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
    if (diag_out) {
        diag_out->best_peak = best_peak;
        diag_out->second_best_peak = second_best_peak;
        diag_out->best_order = best_order;
        diag_out->second_best_order = second_best_order;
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

                if (extra_live == 0 && has_early) {
                    int sc = 1000 + (uses.back() - (w - n_sv)) - static_cast<int>(uses.size()) * 5;
                    scands.push_back(SplitCand{sc, w, w_hi + 1, t_fl, p1, p2, cur_dag[w].op, false});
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

    const int n_sv = static_cast<int>(p.starting_values.size());
    const int dag_ops = static_cast<int>(dedup_ptr->size()) - n_sv;

    {
        std::vector<Instr> fast_prog;
        std::vector<int> fast_ord;
        int fast_peak = INF_INT;
        if (fast_greedy_schedule_no_spill(p, *dedup_ptr, fast_prog, fast_peak, &fast_ord) &&
            verify_program_exact(p, fast_prog)) {
            ScheduleResult sr;
            sr.valid = true; sr.program = std::move(fast_prog); sr.topo_order = std::move(fast_ord);
            sr.peak_live = fast_peak; sr.used_spill = false;
            return sr;
        }
    }

    Stage2Diag diag;
    auto r1 = schedule_pruned_dag_stage2(p, *dedup_ptr, rng_seed, false, &diag);
    if (r1.valid) return finalize(std::move(r1));

    if (allow_remat && diag.best_peak > p.registers && !diag.best_order.empty()) {
        int max_clones = (max_len_budget < INF_INT) ? std::min(3, max_len_budget - dag_ops) : 3;
        if (max_clones >= 1) {
            auto rm = try_remat_split_to_48(p, *dedup_ptr, diag.best_order, max_clones, rng_seed);
            if (rm.valid) return finalize(std::move(rm));
            if (!diag.second_best_order.empty()) {
                auto rm2 = try_remat_split_to_48(p, *dedup_ptr, diag.second_best_order, max_clones, rng_seed ^ 0x9999ULL);
                if (rm2.valid) return finalize(std::move(rm2));
            }
        }
    }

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
    int peak_live = 0, t_peak_lo = 0, t_peak_hi = -1;
    std::vector<int> pos_of, last_use, live_at;
    std::vector<uint8_t> bp_node, straddles_peak;
    std::unordered_map<i64, uint8_t> val_bp;
    std::vector<std::vector<int>> late_consumers;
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
        int u = topo_order[t], p1 = dag[u].p1, p2 = dag[u].p2;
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
        int u = topo_order[t], p1 = dag[u].p1, p2 = dag[u].p2, freed = 0;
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
            if (u < n_sv || (def_t <= w_lo && lu >= w_hi)) bp = 0;
            else if (end_t < w_lo) bp = 3;
            else bp = 1;
            prof.bp_node[u] = bp;
            auto it_vb = prof.val_bp.find(static_cast<i64>(dag[u].val));
            if (it_vb == prof.val_bp.end() || bp < it_vb->second) prof.val_bp[static_cast<i64>(dag[u].val)] = bp;
            if (def_t < w_lo && lu >= w_hi) prof.straddles_peak[u] = 1;
        }
        for (int t = w_lo; t < M; ++t) {
            int c = topo_order[t], p1 = dag[c].p1, p2 = dag[c].p2;
            if (prof.straddles_peak[p1]) prof.late_consumers[p1].push_back(c);
            if (p2 != p1 && prof.straddles_peak[p2]) prof.late_consumers[p2].push_back(c);
        }
    } else {
        for (int u = 0; u < N; ++u) prof.val_bp[static_cast<i64>(dag[u].val)] = 0;
    }

    prof.valid = true;
    return prof;
}

// ============================================================================
// 5. Workspaces: VModIndex, R2SmallSnap (1M Full), R2FastSnap (500K Incremental),
//    DeepCongWorkspace, TopKChainPool & Dual-Speed search_hybrid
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
    static constexpr i64 MAX_VMOD_DIV = 10000000000LL;
    static constexpr size_t FILTER_WORDS = 32;

    struct MulInvEntry {
        uint16_t ai = 0;
        u64 g = 1, dp = 1, inv = 0;
    };

    bool valid = false;
    bool has_mul = false;
    u64 built_sig = 0;
    size_t v_count = 0;

    std::vector<uint16_t> div_aidx;
    std::vector<i64> div_vals;
    std::vector<int> div_fanout;
    std::vector<uint8_t> div_bp;
    std::vector<uint32_t> div_off;
    std::vector<u64> entries;
    std::vector<u64> rem_of;
    std::vector<u64> filters;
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
        has_mul = false;
        built_sig = 0;
    }

    inline bool may_have_rem(size_t di, u64 rem) const {
        const u64* bf = filters.data() + di * FILTER_WORDS;
        if (div_vals[di] <= 2048) return ((bf[rem >> 6] >> (rem & 63ULL)) & 1ULL) != 0ULL;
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
            if (*mid < key) { lo = mid + 1; len -= half + 1; }
            else len = half;
        }
        while (lo < end && (*lo >> 10) == rem) {
            fn(static_cast<uint16_t>(*lo & 1023ULL));
            ++lo;
        }
    }

    void build(const std::vector<i64>& avail_vals, const std::vector<int>& avail_fanout,
               const std::vector<uint8_t>& avail_bp, i64 vl, u64 sig,
               size_t max_divs_cap = MAX_VMOD_DIVS, bool build_mul = true) {
        if (valid && built_sig == sig && (!build_mul || has_mul) && div_vals.size() <= max_divs_cap + 14) return;
        div_aidx.clear(); div_vals.clear(); div_fanout.clear(); div_bp.clear();
        div_off.clear(); entries.clear(); rem_of.clear(); filters.clear();
        mul_off.clear(); mul_entries.clear();

        v_count = std::min<size_t>(avail_vals.size(), MAX_VMOD_NODES);
        std::vector<size_t> cand_divs;
        cand_divs.reserve(v_count);
        for (size_t i = 0; i < v_count; ++i) {
            i64 d = avail_vals[i];
            if (d >= MIN_VMOD_DIV && d <= MAX_VMOD_DIV) cand_divs.push_back(i);
        }
        if (cand_divs.size() > max_divs_cap) {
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
            cand_divs.resize(max_divs_cap);
        }
        for (size_t i = 0; i < v_count && cand_divs.size() < max_divs_cap + 14; ++i) {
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

        std::vector<uint16_t> mul_a_list;
        if (build_mul) {
            const i64 a_mul_lim = static_cast<i64>(std::min<i128>(
                static_cast<i128>(vl), static_cast<i128>(exact_isqrt(vl)) * 2 + 2));
            mul_a_list.reserve(v_count);
            for (size_t i = 0; i < v_count; ++i) {
                if (avail_vals[i] >= 2 && avail_vals[i] <= a_mul_lim) mul_a_list.push_back(static_cast<uint16_t>(i));
            }
            mul_off.resize(nd + 1, 0U);
            mul_entries.reserve(nd * mul_a_list.size());
        } else {
            mul_off.assign(nd + 1, 0U);
        }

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
                if (exact_bs) bf[rem >> 6] |= (1ULL << (rem & 63ULL));
                else {
                    u64 h = splitmix64(rem);
                    uint32_t h1 = static_cast<uint32_t>(h & 2047ULL);
                    uint32_t h2 = static_cast<uint32_t>((h >> 11) & 2047ULL);
                    bf[h1 >> 6] |= (1ULL << (h1 & 63U));
                    bf[h2 >> 6] |= (1ULL << (h2 & 63U));
                }
            }
            std::sort(slice, slice + v_count);

            if (build_mul) {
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
        }
        div_off[nd] = static_cast<uint32_t>(nd * v_count);
        if (build_mul) mul_off[nd] = static_cast<uint32_t>(mul_entries.size());

        built_sig = sig;
        valid = true;
        has_mul = build_mul;
    }
};

// Amortized R2SmallSnap: <= 1,000,000 entries in [1 .. min(vl, 2^32 - 1)] (16.5 MB/thread)
struct R2SmallSnap {
    static constexpr size_t HT_SIZE = 2097152;
    static constexpr size_t HT_MASK = HT_SIZE - 1;
    static constexpr size_t BLOOM_WORDS = 65536;
    static constexpr i64 MAX_R2_VAL = 4294967295LL;

    struct Slot {
        uint32_t val = 0;
        uint32_t packed = 0;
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

    inline void invalidate() { valid = false; built_dag_ver = 0; }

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
                s.val = uv; s.packed = pack_r2(r1_idx, v_idx, op, r1_left);
                bloom_add(uv); ++count;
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
            if (s.val == uv) { packed_out = s.packed; return true; }
        }
        return false;
    }
};

// Incremental Fast R2Snap for Phase 2 BackboneOrderSA: <= 500,000 entries in [1..2^30] (~9.5 MB/thread)
struct R2FastSnap {
    static constexpr size_t HT_SIZE = 1048576;       // 2^20 * 8 B = 8.0 MB
    static constexpr size_t HT_MASK = HT_SIZE - 1;
    static constexpr size_t BLOOM_WORDS = 32768;     // 256 KB Bloom
    static constexpr i64 MAX_VAL = (1LL << 30);

    struct Slot {
        uint32_t val = 0;
        uint32_t packed = 0;  // same layout as R2SmallSnap
    };

    std::vector<Slot> slots;
    std::vector<u64> bloom;
    std::vector<uint32_t> touched;
    size_t count = 0;
    size_t synced_v = 0;
    size_t synced_r1 = 0;
    i64 hi = 0;
    size_t max_cap = 500000;
    bool valid = false;

    R2FastSnap() : slots(HT_SIZE), bloom(BLOOM_WORDS, 0ULL) {
        touched.reserve(500064);
    }

    void reset(i64 vl, size_t cap = 500000) {
        if (touched.size() > HT_SIZE / 4) {
            std::fill(slots.begin(), slots.end(), Slot{});
        } else {
            for (uint32_t pos : touched) slots[pos].val = 0U;
        }
        touched.clear();
        std::fill(bloom.begin(), bloom.end(), 0ULL);
        count = 0;
        synced_v = 0;
        synced_r1 = 0;
        hi = std::min<i64>(vl, MAX_VAL);
        max_cap = std::min<size_t>(cap, 500000);
        valid = (hi >= 2 && max_cap > 0);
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

    inline bool try_insert(i64 val, uint32_t r1_idx, uint16_t v_idx, uint8_t op, uint8_t r1_left) {
        if (count >= max_cap || val < 1 || val > hi) return false;
        uint32_t uv = static_cast<uint32_t>(val);
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(uv))) & HT_MASK;
        for (size_t p = 0; p < 8; ++p) {
            size_t pos = (idx + p) & HT_MASK;
            Slot& s = slots[pos];
            if (s.val == 0U) {
                s.val = uv;
                s.packed = R2SmallSnap::pack_r2(r1_idx, v_idx, op, r1_left);
                touched.push_back(static_cast<uint32_t>(pos));
                bloom_add(uv);
                ++count;
                return true;
            }
            if (s.val == uv) return false;
        }
        return false;
    }

    inline bool find_packed(i64 val, uint32_t& packed_out) const {
        if (!valid || count == 0 || val < 1 || val > hi) return false;
        uint32_t uv = static_cast<uint32_t>(val);
        if (!bloom_may_have(uv)) return false;
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(uv))) & HT_MASK;
        for (size_t p = 0; p < 8; ++p) {
            const Slot& s = slots[(idx + p) & HT_MASK];
            if (s.val == 0U) return false;
            if (s.val == uv) { packed_out = s.packed; return true; }
        }
        return false;
    }
};

struct R1DivEntry {
    i64 val = 0;
    uint32_t packed = 0;
    uint8_t bp = 0;
    uint8_t qual = 0;
};

struct DeepCongWorkspace {
    static constexpr size_t HT_SIZE = 262144;
    static constexpr size_t HT_MASK = HT_SIZE - 1;
    static constexpr size_t R1_CAP = 140000;
    static constexpr size_t MAX_V_AVAIL = 320;
    static constexpr size_t BLOOM_VR1_WORDS = 16384;
    static constexpr size_t BLOOM_V_WORDS = 2048;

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
    bool has_pressure = false;
    std::vector<i64> v_sorted;
    std::unordered_map<i64, uint16_t> val_to_avail;

    std::vector<i64> r1_raw;
    std::vector<uint32_t> r1_raw_packed;
    mutable std::vector<i64> r1_sorted;
    mutable bool sorted_dirty = true;
    mutable std::vector<R1DivEntry> r1_div_cands;
    mutable bool r1_div_dirty = true;
    mutable size_t r1_div_cap_built = 0;
    mutable VModIndex vmod;

    DeepCongWorkspace()
        : slots(HT_SIZE), bloom_vr1(BLOOM_VR1_WORDS, 0ULL), bloom_v(BLOOM_V_WORDS, 0ULL) {
        r1_raw.reserve(R1_CAP + 64);
        r1_raw_packed.reserve(R1_CAP + 64);
        r1_sorted.reserve(100000);
        r1_div_cands.reserve(90064);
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
                s.epoch = cur_epoch; s.val = uv; s.packed = pack_r1(u, v, op, qual);
                r1_raw.push_back(val); r1_raw_packed.push_back(s.packed);
                bloom_add_vr1(uv); sorted_dirty = true; r1_div_dirty = true;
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
        avail_vals.clear(); avail_fanout.clear(); avail_bp.clear();
        has_pressure = false; v_sorted.clear(); val_to_avail.clear();
        r1_raw.clear(); r1_raw_packed.clear(); r1_sorted.clear();
        sorted_dirty = true; r1_div_cands.clear(); r1_div_dirty = true; r1_div_cap_built = 0;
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
        avail_vals.push_back(v); avail_fanout.push_back(fanout); avail_bp.push_back(bp);
        val_to_avail[v] = aidx;
        v_sorted.insert(std::lower_bound(v_sorted.begin(), v_sorted.end(), v), v);
        bloom_add_v(static_cast<u64>(v)); bloom_add_vr1(static_cast<u64>(v));
        state_sig = splitmix64(state_sig ^ splitmix64(static_cast<u64>(v)));
        vmod.invalidate();
        add_r1_for_pair(aidx, aidx);
        for (size_t prev = 0; prev < aidx && r1_raw.size() < R1_CAP; ++prev) add_r1_for_pair(prev, aidx);
    }

    void build_from_dag(const Puzzle& p, const std::vector<DagNode>& dag,
                        const std::vector<int>* subset_ids = nullptr,
                        const std::unordered_map<i64, uint8_t>* val_bp_map = nullptr,
                        const std::unordered_set<i64>* forbidden_vals = nullptr,
                        bool exclude_high_bp = false) {
        reset(p.value_limit);
        const int N = static_cast<int>(dag.size());
        const int n_sv = static_cast<int>(p.starting_values.size());
        has_pressure = (val_bp_map != nullptr && !val_bp_map->empty());

        std::vector<int> fanout(N, 0);
        for (int i = n_sv; i < N; ++i) {
            ++fanout[dag[i].p1];
            if (dag[i].p2 != dag[i].p1) ++fanout[dag[i].p2];
        }
        auto get_bp = [&](int nid) -> uint8_t {
            if (nid < n_sv || !val_bp_map) return 0;
            auto it = val_bp_map->find(static_cast<i64>(dag[nid].val));
            return (it != val_bp_map->end()) ? it->second : 1;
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
                if (b < 64 && bcnt[b] < 5) { s += 180.0; ++bcnt[b]; }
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
            uint16_t aidx = static_cast<uint16_t>(avail_vals.size());
            avail_vals.push_back(v); avail_fanout.push_back(fw); avail_bp.push_back(bp);
            val_to_avail[v] = aidx; v_sorted.push_back(v);
            bloom_add_v(static_cast<u64>(v)); bloom_add_vr1(static_cast<u64>(v));
            state_sig = splitmix64(state_sig ^ splitmix64(static_cast<u64>(v)));
            if (avail_vals.size() >= MAX_V_AVAIL) break;
        }
        std::sort(v_sorted.begin(), v_sorted.end());

        const size_t M = avail_vals.size();
        for (size_t a = 0; a < M; ++a) add_r1_for_pair(a, a);
        for (size_t a = 0; a < M && r1_raw.size() < R1_CAP; ++a) {
            for (size_t b = a + 1; b < M && r1_raw.size() < R1_CAP; ++b) add_r1_for_pair(a, b);
        }
        sorted_dirty = true; r1_div_dirty = true;
    }

    void ensure_sorted(size_t sorted_cap = 90000) const {
        if (!sorted_dirty) return;
        r1_sorted.clear();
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
                    for (size_t i = 0; i < bk.size() && r1_sorted.size() < sorted_cap; i += stride) {
                        r1_sorted.push_back(bk[i]);
                    }
                }
            }
            std::sort(r1_sorted.begin(), r1_sorted.end());
        }
        sorted_dirty = false;
    }

    void ensure_r1_div_cands(size_t cap = 90000) const {
        if (!r1_div_dirty && r1_div_cap_built >= cap) return;
        r1_div_cands.clear();
        const size_t n = r1_raw.size();
        r1_div_cands.reserve(std::min(n, cap + 64));
        for (size_t i = 0; i < n; ++i) {
            i64 v = r1_raw[i];
            if (v < 16) continue;
            uint32_t pk = r1_raw_packed[i];
            uint16_t u, w; uint8_t op; unpack_r1(pk, u, w, op);
            uint8_t bp = 0;
            if (has_pressure && u < avail_bp.size() && w < avail_bp.size()) {
                bp = static_cast<uint8_t>(avail_bp[u] + ((w != u) ? avail_bp[w] : 0));
            }
            uint8_t qual = static_cast<uint8_t>((pk >> 20) & 15U);
            r1_div_cands.push_back(R1DivEntry{v, pk, bp, qual});
        }
        if (r1_div_cands.size() > cap) {
            std::nth_element(
                r1_div_cands.begin(), r1_div_cands.begin() + static_cast<ptrdiff_t>(cap), r1_div_cands.end(),
                [](const R1DivEntry& a, const R1DivEntry& b) {
                    if (a.bp != b.bp) return a.bp < b.bp;
                    if (a.qual != b.qual) return a.qual > b.qual;
                    return a.val > b.val;
                });
            r1_div_cands.resize(cap);
        }
        std::sort(r1_div_cands.begin(), r1_div_cands.end(), [](const R1DivEntry& a, const R1DivEntry& b) {
            if (a.bp != b.bp) return a.bp < b.bp;
            if (a.qual != b.qual) return a.qual > b.qual;
            return a.val > b.val;
        });
        r1_div_dirty = false;
        r1_div_cap_built = cap;
    }

    inline const VModIndex& ensure_vmod(size_t max_divs = VModIndex::MAX_VMOD_DIVS, bool build_mul = true) const {
        if (!vmod.valid || vmod.built_sig != state_sig || (build_mul && !vmod.has_mul)) {
            vmod.build(avail_vals, avail_fanout, avail_bp, vl, state_sig, max_divs, build_mul);
        }
        return vmod;
    }
};

// Incrementally sync R2FastSnap with newly added V & R1 entries in ws (fast < 0.3 ms/target!)
static void sync_r2_fast_incremental(const DeepCongWorkspace& ws, R2FastSnap& snap) {
    if (!snap.valid || snap.count >= snap.max_cap) {
        snap.synced_v = ws.avail_vals.size();
        snap.synced_r1 = ws.r1_raw.size();
        return;
    }
    const i64 hi = snap.hi;
    const size_t nv = ws.avail_vals.size();
    const size_t nr1 = ws.r1_raw.size();

    auto insert_r1_v = [&](i64 r, uint32_t ridx, uint16_t vi, i64 v) {
        i64 out = 0;
        if (r + v <= hi && !ws.has_v(r + v) && !ws.contains_r1(r + v)) {
            snap.try_insert(r + v, ridx, vi, OP_ADD, 1);
        }
        if (r > v && r - v <= hi && !ws.has_v(r - v) && !ws.contains_r1(r - v)) {
            snap.try_insert(r - v, ridx, vi, OP_SUB, 1);
        } else if (v > r && v - r <= hi && !ws.has_v(v - r) && !ws.contains_r1(v - r)) {
            snap.try_insert(v - r, ridx, vi, OP_SUB, 0);
        }
        if (r >= 2 && v >= 2 && eval_op_safe(OP_MUL, r, v, hi, out) && !ws.has_v(out) && !ws.contains_r1(out)) {
            snap.try_insert(out, ridx, vi, OP_MUL, 1);
        }
    };

    // Collect compact small_v list (<= 64 small/med values <= hi)
    std::vector<uint16_t> small_v;
    small_v.reserve(std::min<size_t>(nv, 64));
    for (size_t i = 0; i < nv; ++i) {
        if (ws.avail_vals[i] <= hi) small_v.push_back(static_cast<uint16_t>(i));
    }
    if (small_v.size() > 48) {
        std::sort(small_v.begin(), small_v.end(), [&](uint16_t a, uint16_t b) {
            return ws.avail_vals[a] < ws.avail_vals[b];
        });
        small_v.resize(48);
    }

    // 1. Newly added R1 entries combined with small_v (bounded per sync so incremental stays < 0.3 ms!)
    const size_t new_r1_cnt = (nr1 > snap.synced_r1) ? (nr1 - snap.synced_r1) : 0;
    const size_t r1_stride = (new_r1_cnt > 1200) ? (new_r1_cnt / 1200) : 1;
    for (size_t ri = snap.synced_r1; ri < nr1 && snap.count < snap.max_cap; ri += r1_stride) {
        i64 r = ws.r1_raw[ri];
        if (r > hi) continue;
        uint32_t ridx = static_cast<uint32_t>(ri);
        i64 out = 0;
        if (r + r <= hi && !ws.has_v(r + r) && !ws.contains_r1(r + r)) snap.try_insert(r + r, ridx, 511, OP_ADD, 1);
        if (r >= 2 && r <= 32768 && eval_op_safe(OP_MUL, r, r, hi, out) && !ws.has_v(out) && !ws.contains_r1(out)) {
            snap.try_insert(out, ridx, 511, OP_MUL, 1);
        }
        for (uint16_t vi : small_v) {
            if (snap.count >= snap.max_cap) break;
            insert_r1_v(r, ridx, vi, ws.avail_vals[vi]);
        }
    }

    // 2. Newly added V entries combined with sample of old R1 entries
    if (nv > snap.synced_v && snap.synced_r1 > 0 && snap.count < snap.max_cap) {
        const size_t old_stride = (snap.synced_r1 > 1000) ? (snap.synced_r1 / 1000) : 1;
        for (size_t vi = snap.synced_v; vi < nv && snap.count < snap.max_cap; ++vi) {
            i64 v = ws.avail_vals[vi];
            if (v > hi) continue;
            for (size_t ri = 0; ri < snap.synced_r1 && snap.count < snap.max_cap; ri += old_stride) {
                i64 r = ws.r1_raw[ri];
                if (r <= hi) insert_r1_v(r, static_cast<uint32_t>(ri), static_cast<uint16_t>(vi), v);
            }
        }
    }

    snap.synced_v = nv;
    snap.synced_r1 = nr1;
}

static void build_r2_small_snap_from_ws(const DeepCongWorkspace& ws_src, i64 vl,
                                        u64 dag_ver, int r2_cap, R2SmallSnap& snap) {
    if (r2_cap <= 0) { snap.invalidate(); return; }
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
    small_v.reserve(M); med_v.reserve(M);
    for (uint16_t vi : v_ord) {
        i64 v = ws_src.avail_vals[vi];
        if (v <= hi) { small_v.push_back(vi); if (v >= (1LL << 15)) med_v.push_back(vi); }
    }

    std::vector<std::pair<i64, uint32_t>> r1_idx_sorted;
    r1_idx_sorted.reserve(NR1);
    for (size_t i = 0; i < NR1; ++i) r1_idx_sorted.push_back({ws_src.r1_raw[i], static_cast<uint32_t>(i)});
    std::sort(r1_idx_sorted.begin(), r1_idx_sorted.end());

    for (const auto& [r, ridx] : r1_idx_sorted) {
        if (r > hi || snap.count >= max_cap) break;
        i64 out = 0;
        if (eval_op_safe(OP_ADD, r, r, hi, out) && !ws_src.has_v(out) && !ws_src.contains_r1(out))
            snap.try_insert(out, ridx, 511, OP_ADD, 1, max_cap);
        if (r >= 2 && r <= 65535 && eval_op_safe(OP_MUL, r, r, hi, out) &&
            !ws_src.has_v(out) && !ws_src.contains_r1(out))
            snap.try_insert(out, ridx, 511, OP_MUL, 1, max_cap);
    }

    auto it_hi = std::upper_bound(r1_idx_sorted.begin(), r1_idx_sorted.end(), std::make_pair(hi, UINT32_MAX));
    const size_t n_small_r1 = static_cast<size_t>(it_hi - r1_idx_sorted.begin());

    auto insert_r1_v_ops = [&](i64 r, uint32_t ridx, uint16_t vi, i64 v, size_t cap_lim) {
        i64 out = 0;
        if (r + v <= hi && !ws_src.has_v(r + v) && !ws_src.contains_r1(r + v))
            snap.try_insert(r + v, ridx, vi, OP_ADD, 1, cap_lim);
        if (r > v && r - v <= hi && !ws_src.has_v(r - v) && !ws_src.contains_r1(r - v))
            snap.try_insert(r - v, ridx, vi, OP_SUB, 1, cap_lim);
        else if (v > r && v - r <= hi && !ws_src.has_v(v - r) && !ws_src.contains_r1(v - r))
            snap.try_insert(v - r, ridx, vi, OP_SUB, 0, cap_lim);
        if (r >= 2 && v >= 2 && eval_op_safe(OP_MUL, r, v, hi, out) &&
            !ws_src.has_v(out) && !ws_src.contains_r1(out))
            snap.try_insert(out, ridx, vi, OP_MUL, 1, cap_lim);
        if (v >= 2 && r > v && (r % v) == 0 && (r / v) <= hi &&
            !ws_src.has_v(r / v) && !ws_src.contains_r1(r / v))
            snap.try_insert(r / v, ridx, vi, OP_DIV, 1, cap_lim);
        if (r >= 2 && v > r && (v % r) == 0 && (v / r) <= hi &&
            !ws_src.has_v(v / r) && !ws_src.contains_r1(v / r))
            snap.try_insert(v / r, ridx, vi, OP_DIV, 0, cap_lim);
    };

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

    const size_t pass1b_quota = (max_cap * 78) / 100;
    auto it_24 = std::lower_bound(r1_idx_sorted.begin(), it_hi, std::make_pair(1LL << 24, 0U));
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

    for (uint16_t vi : v_ord) {
        if (snap.count >= max_cap) break;
        const i64 v = ws_src.avail_vals[vi];
        if (v > hi) {
            i64 lo_r = std::max<i64>(1, v - hi);
            i64 hi_r = (v <= vl - hi) ? (v + hi) : vl;
            auto it = std::lower_bound(r1_idx_sorted.begin(), r1_idx_sorted.end(), std::make_pair(lo_r, 0U));
            int checked = 0;
            for (; it != r1_idx_sorted.end() && it->first <= hi_r && checked < 900 && snap.count < max_cap;
                 ++it, ++checked) {
                i64 r = it->first;
                uint32_t ridx = it->second;
                if (r > v && r - v <= hi && !ws_src.has_v(r - v) && !ws_src.contains_r1(r - v))
                    snap.try_insert(r - v, ridx, vi, OP_SUB, 1, max_cap);
                else if (v > r && v - r <= hi && !ws_src.has_v(v - r) && !ws_src.contains_r1(v - r))
                    snap.try_insert(v - r, ridx, vi, OP_SUB, 0, max_cap);
            }
        }
    }
}

static void build_r2_small_snap(const Puzzle& p, const std::vector<DagNode>& dag,
                                u64 dag_ver, int r2_cap,
                                const std::unordered_map<i64, uint8_t>* val_bp_map,
                                DeepCongWorkspace& ws_tmp, R2SmallSnap& snap) {
    if (r2_cap <= 0) { snap.invalidate(); return; }
    if (snap.valid && snap.built_dag_ver == dag_ver) return;
    ws_tmp.build_from_dag(p, dag, nullptr, val_bp_map);
    build_r2_small_snap_from_ws(ws_tmp, p.value_limit, dag_ver, r2_cap, snap);
}

static inline std::pair<int, u64> eval_chain_bp_and_sig(const DeepCongWorkspace& ws,
                                                        const std::vector<RepairStep>& steps) {
    uint16_t seen_p[32];
    int n_seen = 0, bp_sum = 0;
    u64 psig = 0x517cc1b727220a95ULL;
    auto add_parent = [&](i64 pv) {
        int ai = ws.find_v(pv);
        if (ai < 0) return;
        uint16_t a16 = static_cast<uint16_t>(ai);
        for (int k = 0; k < n_seen; ++k) if (seen_p[k] == a16) return;
        if (n_seen < 32) seen_p[n_seen++] = a16;
        if (static_cast<size_t>(ai) < ws.avail_bp.size()) bp_sum += static_cast<int>(ws.avail_bp[ai]);
        psig ^= splitmix64(static_cast<u64>(a16) + 1ULL);
    };
    for (const auto& st : steps) { add_parent(st.p1_val); add_parent(st.p2_val); }
    return {bp_sum, psig};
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
    for (int i = 0; i <= t_idx; ++i) if (needed[static_cast<size_t>(i)]) clean_out.push_back(dedup[static_cast<size_t>(i)]);
    return static_cast<int>(clean_out.size());
}

struct TopKChainPool {
    static constexpr size_t MAX_K = 8;
    int budget = INF_INT, best_cost = INF_INT, best_bp = INF_INT;
    bool track_bp = false;
    std::vector<RepairCand> cands;

    void init(int bgt, bool pressure_active) {
        budget = bgt; best_cost = bgt + 1; best_bp = INF_INT; track_bp = pressure_active;
        cands.clear(); cands.reserve(MAX_K + 2);
    }

    inline bool accepts_cost(int c) const {
        if (c > budget) return false;
        if (c < best_cost) return true;
        if (!track_bp) return false;
        if (c == best_cost) return (best_bp > 0 || cands.size() < 4);
        if (c == best_cost + 1 && best_bp > 0) return true;
        return false;
    }

    inline bool saturated_at(int target_c) const {
        if (best_cost > target_c) return false;
        if (best_cost < target_c) return true;
        if (!track_bp) return true;
        return best_bp == 0 && cands.size() >= 4;
    }

    void add_verified(const DeepCongWorkspace& ws, int cost, std::vector<RepairStep>&& clean) {
        if (cost > budget) return;
        if (!track_bp) {
            if (cost < best_cost) {
                best_cost = cost; best_bp = 0; cands.clear();
                cands.push_back(RepairCand{cost, 0, 0, std::move(clean)});
            } else if (cost == best_cost && cands.size() < 4) {
                auto [bp, psig] = eval_chain_bp_and_sig(ws, clean);
                for (const auto& c : cands) if (c.parent_sig == psig) return;
                cands.push_back(RepairCand{cost, bp, psig, std::move(clean)});
            }
            return;
        }
        auto [bp, psig] = eval_chain_bp_and_sig(ws, clean);
        if (cost < best_cost) {
            best_cost = cost; best_bp = bp;
            std::vector<RepairCand> next;
            next.reserve(MAX_K);
            next.push_back(RepairCand{cost, bp, psig, std::move(clean)});
            int kept_p1 = 0;
            for (auto& old : cands) {
                if (old.cost == best_cost + 1 && old.bp_sum < bp && kept_p1 < 2) {
                    next.push_back(std::move(old)); ++kept_p1;
                }
            }
            cands = std::move(next);
            return;
        }
        if (cost == best_cost) {
            for (const auto& c : cands) if (c.cost == cost && c.parent_sig == psig && c.bp_sum <= bp) return;
            if (bp < best_bp) best_bp = bp;
            cands.push_back(RepairCand{cost, bp, psig, std::move(clean)});
        } else if (cost == best_cost + 1 && bp < best_bp) {
            for (const auto& c : cands) if (c.cost == cost && c.parent_sig == psig && c.bp_sum <= bp) return;
            cands.push_back(RepairCand{cost, bp, psig, std::move(clean)});
        } else return;

        std::sort(cands.begin(), cands.end(), [](const RepairCand& a, const RepairCand& b) {
            if (a.cost != b.cost) return a.cost < b.cost;
            if (a.bp_sum != b.bp_sum) return a.bp_sum < b.bp_sum;
            return a.parent_sig < b.parent_sig;
        });

        std::vector<RepairCand> pruned;
        pruned.reserve(MAX_K);
        int cnt_best = 0, cnt_p1 = 0;
        for (auto& c : cands) {
            if (c.cost == best_cost) { if (cnt_best < 6) { pruned.push_back(std::move(c)); ++cnt_best; } }
            else if (c.cost == best_cost + 1 && c.bp_sum < best_bp && cnt_p1 < 2) {
                pruned.push_back(std::move(c)); ++cnt_p1;
            }
            if (pruned.size() >= MAX_K) break;
        }
        cands = std::move(pruned);
    }

    void export_to(RepairResult& res) const {
        if (cands.empty() || best_cost > budget) return;
        res.found = true; res.cost = cands[0].cost; res.bp_sum = cands[0].bp_sum;
        res.steps = cands[0].steps; res.top_k = cands;
    }
};

static inline void emit_r1_step(const DeepCongWorkspace& ws, uint32_t packed, i64 val,
                                std::vector<RepairStep>& out) {
    uint16_t u, v; uint8_t op;
    unpack_r1(packed, u, v, op);
    out.push_back(RepairStep{val, ws.avail_vals[u], ws.avail_vals[v], op});
}

static inline bool emit_r2_small_checked(const DeepCongWorkspace& ws, const R2SmallSnap* snap,
                                         i64 val, i64 vl, std::vector<RepairStep>& out) {
    if (!snap || !snap->valid || val < 1 || val > R2SmallSnap::MAX_R2_VAL) return false;
    uint32_t pk2 = 0;
    if (!snap->find_packed(val, pk2)) return false;
    uint32_t r1_idx = 0; uint16_t v_idx = 0; uint8_t op2 = 0, r1_left = 1;
    R2SmallSnap::unpack_r2(pk2, r1_idx, v_idx, op2, r1_left);
    if (r1_idx >= snap->snap_r1_vals.size()) return false;
    i64 r1_val = snap->snap_r1_vals[r1_idx];
    uint32_t pk1 = snap->snap_r1_packed[r1_idx];
    uint16_t u1, u2; uint8_t op1; unpack_r1(pk1, u1, u2, op1);
    if (u1 >= snap->snap_v_vals.size() || u2 >= snap->snap_v_vals.size()) return false;
    i64 va = snap->snap_v_vals[u1], vb = snap->snap_v_vals[u2];
    if (!ws.has_v(va) || !ws.has_v(vb)) return false;
    i64 chk1 = 0;
    if (!eval_op_safe(op1, va, vb, vl, chk1) || chk1 != r1_val) return false;
    i64 vc = r1_val;
    if (v_idx != 511) {
        if (v_idx >= snap->snap_v_vals.size()) return false;
        vc = snap->snap_v_vals[v_idx];
        if (!ws.has_v(vc)) return false;
    }
    i64 lhs = r1_left ? r1_val : vc, rhs = r1_left ? vc : r1_val, chk2 = 0;
    if (!eval_op_safe(op2, lhs, rhs, vl, chk2) || chk2 != val) return false;
    out.push_back(RepairStep{r1_val, va, vb, op1});
    out.push_back(RepairStep{val, lhs, rhs, op2});
    return true;
}

static inline bool emit_r2_fast_checked(const DeepCongWorkspace& ws, const R2FastSnap* snap,
                                        i64 val, i64 vl, std::vector<RepairStep>& out) {
    if (!snap || !snap->valid || val < 1 || val > snap->hi) return false;
    uint32_t pk2 = 0;
    if (!snap->find_packed(val, pk2)) return false;
    uint32_t r1_idx = 0; uint16_t v_idx = 0; uint8_t op2 = 0, r1_left = 1;
    R2SmallSnap::unpack_r2(pk2, r1_idx, v_idx, op2, r1_left);
    if (r1_idx >= ws.r1_raw.size()) return false;
    i64 r1_val = ws.r1_raw[r1_idx];
    uint32_t pk1 = ws.r1_raw_packed[r1_idx];
    uint16_t u1, u2; uint8_t op1; unpack_r1(pk1, u1, u2, op1);
    if (u1 >= ws.avail_vals.size() || u2 >= ws.avail_vals.size()) return false;
    i64 va = ws.avail_vals[u1], vb = ws.avail_vals[u2];
    i64 chk1 = 0;
    if (!eval_op_safe(op1, va, vb, vl, chk1) || chk1 != r1_val) return false;
    i64 vc = r1_val;
    if (v_idx != 511) {
        if (v_idx >= ws.avail_vals.size()) return false;
        vc = ws.avail_vals[v_idx];
    }
    i64 lhs = r1_left ? r1_val : vc, rhs = r1_left ? vc : r1_val, chk2 = 0;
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
        uint16_t u, v; uint8_t op1; unpack_r1(r1_pk, u, v, op1);
        int f = ws.avail_fanout[u] + ws.avail_fanout[v] + ((v_idx >= 0) ? ws.avail_fanout[v_idx] : 4);
        int bp = 0;
        if (use_bp) {
            bp = ws.avail_bp[u];
            if (v != u) bp += ws.avail_bp[v];
            if (v_idx >= 0 && v_idx != u && v_idx != v) bp += ws.avail_bp[v_idx];
        }
        int sc = f - bp * 200;
        if (!best.found || sc > best.score) best = TwoOpHit{true, r1_pk, r1_v, v_idx, op2, u_left, sc};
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
        sm_out = s1; st_out = RepairStep{mid_out, v1, v2, OP_ADD};
        return true;
    }
    if (v1 == v2) return false;
    if (v1 > v2) {
        if (!eval_op_safe(OP_SUB, v1, v2, vl, mid_out)) return false;
        sm_out = s1; st_out = RepairStep{mid_out, v1, v2, OP_SUB};
        return true;
    }
    if (!eval_op_safe(OP_SUB, v2, v1, vl, mid_out)) return false;
    sm_out = s2; st_out = RepairStep{mid_out, v2, v1, OP_SUB};
    return true;
}

static inline bool build_valid_3term_chain(i64 P, int sP, i64 a, int sa, i64 b, int sb,
                                           i64 x, i64 vl, RepairStep& st1_out, RepairStep& st2_out) {
    i128 lhs = static_cast<i128>(sP) * P + static_cast<i128>(sa) * a + static_cast<i128>(sb) * b;
    if (lhs != static_cast<i128>(x)) return false;
    auto try_order = [&](i64 v1, int s1, i64 v2, int s2, i64 v3, int s3) -> bool {
        i64 mid = 0, fin = 0; int sm = 0, sfin = 0;
        RepairStep s_a, s_b;
        if (!combine_signed_pair(v1, s1, v2, s2, vl, mid, sm, s_a)) return false;
        if (!combine_signed_pair(mid, sm, v3, s3, vl, fin, sfin, s_b)) return false;
        if (sfin != 1 || fin != x) return false;
        st1_out = s_a; st2_out = s_b;
        return true;
    };
    if (try_order(P, sP, a, sa, b, sb)) return true;
    if (try_order(P, sP, b, sb, a, sa)) return true;
    if (try_order(a, sa, b, sb, P, sP)) return true;
    return false;
}

// Balanced Base-B Horner + Boot/V-divisor fallback (guaranteed valid synthesis for any target)
static bool build_small_or_horner_chain(i64 val, const DeepCongWorkspace& ws, const BootstrapCatalog& boot,
                                        i64 vl, std::vector<RepairStep>& out, int depth = 0) {
    if (val < 1 || val > vl || depth > 8) return false;
    if (ws.has_v(val)) return true;
    uint32_t pk = 0;
    if (ws.find_r1(val, pk)) { emit_r1_step(ws, pk, val, out); return true; }
    TwoOpHit h2 = check_2op_on_ws(val, ws, vl);
    if (h2.found) { emit_2op_steps(ws, val, h2, out); return true; }
    if (val <= BootstrapCatalog::MAX_VAL && boot.has(val)) {
        std::vector<RepairStep> rec;
        if (boot.extract_recipe(val, rec)) { out.insert(out.end(), rec.begin(), rec.end()); return true; }
    }

    // 1-step decomposition via best divisor in ws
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
    if (best_d >= 2 && best_q < val && std::abs(best_r) < val && depth < 5) {
        std::vector<RepairStep> sub;
        bool ok = build_small_or_horner_chain(best_q, ws, boot, vl, sub, depth + 1);
        if (ok && best_r != 0) ok = build_small_or_horner_chain(std::abs(best_r), ws, boot, vl, sub, depth + 1);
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

    // Balanced Base-B Horner (B in {65536, 4096, 256})
    if (val > 512 && depth <= 2 && !ws.avail_vals.empty()) {
        auto try_radix = [&](i64 B, std::vector<RepairStep>& dst) -> bool {
            if (B < 16 || B > vl) return false;
            std::vector<RepairStep> raw;
            i64 s0 = ws.avail_vals[0];
            if (!ws.has_v(1)) raw.push_back(RepairStep{1, s0, s0, OP_DIV});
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

            auto emit_tiny = [&](i64 t) -> bool {
                if (t < 1 || t > vl) return false;
                if (ws.has_v(t)) return true;
                for (const auto& st : raw) if (st.val == t) return true;
                if (t <= BootstrapCatalog::MAX_VAL && boot.has(t)) {
                    std::vector<RepairStep> rec;
                    if (boot.extract_recipe(t, rec)) { raw.insert(raw.end(), rec.begin(), rec.end()); return true; }
                }
                i64 c = 1;
                int mb = bitlen64(t) - 1;
                for (int b = mb - 1; b >= 0; --b) {
                    i64 nc = c * 2;
                    if (!emit_if_missing(nc, c, c, OP_ADD)) return false;
                    c = nc;
                    if ((t >> b) & 1LL) {
                        if (!emit_if_missing(c + 1, c, 1, OP_ADD)) return false;
                        c = c + 1;
                    }
                }
                return c == t;
            };

            auto emit_u8 = [&](i64 x) -> bool {
                if (x < 1 || x > vl) return false;
                if (ws.has_v(x)) return true;
                for (const auto& st : raw) if (st.val == x) return true;
                if (x <= BootstrapCatalog::MAX_VAL && boot.has(x)) {
                    std::vector<RepairStep> rec;
                    if (boot.extract_recipe(x, rec)) { raw.insert(raw.end(), rec.begin(), rec.end()); return true; }
                }
                i64 q = (x + 8) / 16, r = x - q * 16;
                if (q == 0) return emit_tiny(x);
                if (!emit_tiny(q)) return false;
                i64 q16 = q * 16;
                if (q16 > vl) return false;
                if (q > 1 && !emit_if_missing(q16, q, 16, OP_MUL)) return false;
                if (r == 0) return true;
                i64 ar = std::abs(r);
                if (!emit_tiny(ar)) return false;
                return emit_if_missing(x, q16, ar, r > 0 ? OP_ADD : OP_SUB);
            };

            auto emit_digit = [&](i64 d) -> bool {
                if (d < 1 || d > vl) return false;
                if (ws.has_v(d)) return true;
                for (const auto& st : raw) if (st.val == d) return true;
                if (d <= BootstrapCatalog::MAX_VAL && boot.has(d)) {
                    std::vector<RepairStep> rec;
                    if (boot.extract_recipe(d, rec)) { raw.insert(raw.end(), rec.begin(), rec.end()); return true; }
                }
                uint32_t dpk = 0;
                if (ws.find_r1(d, dpk)) { emit_r1_step(ws, dpk, d, raw); return true; }
                if (d <= 256) return emit_u8(d);
                i64 q = (d + 128) / 256, r = d - q * 256;
                if (!emit_u8(q)) return false;
                i64 q256 = q * 256;
                if (q256 > vl) return false;
                if (q > 1 && !emit_if_missing(q256, q, 256, OP_MUL)) return false;
                if (r == 0) return true;
                i64 ar = std::abs(r);
                if (!emit_u8(ar)) return false;
                return emit_if_missing(d, q256, ar, r > 0 ? OP_ADD : OP_SUB);
            };

            std::vector<i64> digits;
            i64 rem = val;
            while (rem > 0) {
                i64 d = rem % B;
                rem /= B;
                if (d > B / 2 && rem > 0) { d -= B; ++rem; }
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
                if (c < INF_INT && (best_rx.empty() || cl.size() < best_rx.size())) best_rx = std::move(cl);
            }
        }
        if (!best_rx.empty()) { out.insert(out.end(), best_rx.begin(), best_rx.end()); return true; }
    }

    // Guaranteed binary fallback using 1 = s0 / s0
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

struct CongStepState {
    i64 q = 0;
    int step_cost = 0, bp_sum = 0;
    uint8_t n_steps = 0;
    RepairStep steps[4];
};

static void stratify_and_select_states(std::vector<CongStepState>& cands, int max_keep,
                                       std::vector<CongStepState>& out) {
    out.clear();
    if (max_keep <= 0 || cands.empty()) return;
    std::sort(cands.begin(), cands.end(), [](const CongStepState& a, const CongStepState& b) {
        if (a.q != b.q) return a.q < b.q;
        if (a.step_cost != b.step_cost) return a.step_cost < b.step_cost;
        return a.bp_sum < b.bp_sum;
    });
    size_t w = 0;
    for (size_t i = 0; i < cands.size(); ++i) if (w == 0 || cands[i].q != cands[w - 1].q) cands[w++] = cands[i];
    cands.resize(w);

    std::sort(cands.begin(), cands.end(), [](const CongStepState& a, const CongStepState& b) {
        int sa = bitlen64(a.q) + 5 * a.step_cost, sb = bitlen64(b.q) + 5 * b.step_cost;
        if (sa != sb) return sa < sb;
        if (a.step_cost != b.step_cost) return a.step_cost < b.step_cost;
        if (a.bp_sum != b.bp_sum) return a.bp_sum < b.bp_sum;
        return a.q < b.q;
    });

    out.reserve(static_cast<size_t>(max_keep));
    std::array<int, 64> bcnt{};
    std::vector<uint8_t> taken(cands.size(), 0);
    for (int cap_per_bit : {4, 8}) {
        for (size_t i = 0; i < cands.size() && static_cast<int>(out.size()) < max_keep; ++i) {
            if (taken[i]) continue;
            int b = bitlen64(cands[i].q);
            if (b < 64 && bcnt[b] < cap_per_bit) { ++bcnt[b]; taken[i] = 1; out.push_back(cands[i]); }
        }
    }
    for (size_t i = 0; i < cands.size() && static_cast<int>(out.size()) < max_keep; ++i) {
        if (!taken[i]) out.push_back(cands[i]);
    }
}

static void step_cong_linear(
    i64 x, int prefix_cost, const std::vector<RepairStep>& suffix_steps, i64 T_final,
    const DeepCongWorkspace& ws, const VModIndex& vmod, const std::vector<size_t>& div_indices,
    const R2SmallSnap* r2_snap, const R2FastSnap* r2_fast, i64 vl, int budget, int max_keep,
    bool enable_3term, bool enable_mul, bool enable_r2, TopKChainPool& pool,
    std::vector<CongStepState>& frontier_out, std::chrono::steady_clock::time_point deadline) {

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
        if (enable_r2 && base_c + 2 <= budget && pool.accepts_cost(base_c + 2)) {
            if (r2_snap && q <= R2SmallSnap::MAX_R2_VAL) {
                raw_tmp.clear();
                if (emit_r2_small_checked(ws, r2_snap, q, vl, raw_tmp)) {
                    for (uint8_t k = 0; k < n_st; ++k) raw_tmp.push_back(st_arr[k]);
                    raw_tmp.insert(raw_tmp.end(), suffix_steps.begin(), suffix_steps.end());
                    std::vector<RepairStep> clean;
                    int c = finalize_and_verify_chain(ws, T_final, vl, raw_tmp, clean);
                    if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                    return;
                }
            } else if (r2_fast && q <= r2_fast->hi) {
                raw_tmp.clear();
                if (emit_r2_fast_checked(ws, r2_fast, q, vl, raw_tmp)) {
                    for (uint8_t k = 0; k < n_st; ++k) raw_tmp.push_back(st_arr[k]);
                    raw_tmp.insert(raw_tmp.end(), suffix_steps.begin(), suffix_steps.end());
                    std::vector<RepairStep> clean;
                    int c = finalize_and_verify_chain(ws, T_final, vl, raw_tmp, clean);
                    if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                    return;
                }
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
        if (max_keep <= 0 || prefix_cost + st_cost + 1 > budget) return;
        if (bitlen64(q) > x_bits - min_drop_bits && q > 4096) return;
        CongStepState cs;
        cs.q = q; cs.step_cost = st_cost; cs.bp_sum = bp_s; cs.n_steps = n_st;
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
                    i64 P = x - v, q = P / d;
                    if (q >= 1 && q < x) {
                        RepairStep st[2] = {RepairStep{P, q, d, OP_MUL}, RepairStep{x, P, v, OP_ADD}};
                        record_state(q, 2, bp_s, st, 2);
                    }
                } else {
                    i64 P = v - x, q = P / d;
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
                i64 P = static_cast<i64>(P128), q = P / d;
                if (q >= 1 && q < x) {
                    int bp_s = d_bp + (use_bp ? static_cast<int>(ws.avail_bp[vi]) : 0);
                    RepairStep st[2] = {RepairStep{P, q, d, OP_MUL}, RepairStep{x, P, v, OP_SUB}};
                    record_state(q, 2, bp_s, st, 2);
                }
            });
        }

        if (!allow_3op || d < VModIndex::MIN_VMOD_DIV) continue;

        if (enable_3term) {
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

        if (enable_mul && vmod.has_mul) {
            const uint32_t m_lo = vmod.mul_off[di], m_hi = vmod.mul_off[di + 1];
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
                            RepairStep arr[3] = {RepairStep{ab, a, b, OP_MUL}, RepairStep{P, q, d, OP_MUL}, RepairStep{x, P, ab, OP_ADD}};
                            record_state(q, 3, bp_s, arr, 3);
                        }
                    } else {
                        i64 P = ab - x;
                        if ((P % d) != 0) return;
                        i64 q = P / d;
                        if (q >= 1 && q < x) {
                            RepairStep arr[3] = {RepairStep{ab, a, b, OP_MUL}, RepairStep{P, q, d, OP_MUL}, RepairStep{x, ab, P, OP_SUB}};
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
                        RepairStep arr[3] = {RepairStep{ab, a, b, OP_MUL}, RepairStep{P, q, d, OP_MUL}, RepairStep{x, P, ab, OP_SUB}};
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

    stratify_and_select_states(cands, max_keep, frontier_out);
}

static void search_r1_residual_bridge(i64 T, const DeepCongWorkspace& ws, const R2SmallSnap* r2_snap,
                                      i64 vl, int budget, const ArborOpts& opts, TopKChainPool& pool,
                                      std::chrono::steady_clock::time_point deadline) {
    if (!opts.enable_res_bridge || T < 1 || T > vl || budget < 3) return;
    ws.ensure_sorted(90000);
    const auto& S = ws.r1_sorted;
    const int M = static_cast<int>(S.size());
    if (M == 0) return;

    struct ResItem { i64 e = 0, p1 = 0, p2 = 0, mid = 0; uint8_t op = 0, sign = 0; };
    std::vector<ResItem> top_res;
    top_res.reserve(40);
    i64 max_e_kept = std::numeric_limits<i64>::max();

    auto push_res = [&](i64 e, i64 p1, i64 p2, i64 mid, uint8_t op, uint8_t sign) {
        if (e <= 0 || (top_res.size() >= 32 && e >= max_e_kept)) return;
        top_res.push_back(ResItem{e, p1, p2, mid, op, sign});
        if (top_res.size() >= 36) {
            std::sort(top_res.begin(), top_res.end(), [](const ResItem& a, const ResItem& b) { return a.e < b.e; });
            top_res.resize(32); max_e_kept = top_res.back().e;
        }
    };

    std::vector<RepairStep> raw;
    raw.reserve(10);

    auto emit_exact = [&](i64 a, i64 b, uint8_t op) {
        if (!pool.accepts_cost(3)) return;
        uint32_t pk1 = 0, pk2 = 0;
        if (!ws.find_r1(a, pk1) || (b != a && !ws.find_r1(b, pk2))) return;
        raw.clear(); emit_r1_step(ws, pk1, a, raw);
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
            raw.clear(); emit_r1_step(ws, pk1, a, raw);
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
            raw.clear(); emit_r1_step(ws, pk1, a, raw);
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

    const u128 T128 = static_cast<u128>(T), vl128 = static_cast<u128>(vl);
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
                u128 p2 = a128 * static_cast<u128>(S[static_cast<size_t>(j + 1)]);
                if (p2 <= vl128) handle_cross(a, S[static_cast<size_t>(j + 1)], OP_MUL, static_cast<i64>(p2));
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
        int i = 0, j = static_cast<int>(std::lower_bound(S.begin(), S.end(), T) - S.begin());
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
        const size_t lim = std::min<size_t>(top_res.size(), 16);
        for (size_t k = 0; k < lim && std::chrono::steady_clock::now() < deadline; ++k) {
            const auto& r = top_res[k];
            if (ws.has_v(r.e) || ws.contains_r1(r.e)) continue;
            TwoOpHit h2 = check_2op_on_ws(r.e, ws, vl);
            if (!h2.found) continue;
            uint32_t pk1 = 0, pk2 = 0;
            if (!ws.find_r1(r.p1, pk1) || (r.p2 != r.p1 && !ws.find_r1(r.p2, pk2))) continue;
            raw.clear(); emit_r1_step(ws, pk1, r.p1, raw);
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

// ============================================================================
// Dual-Speed Engine A: search_hybrid_fast (< 1.5 ms/target, for Phase 2 SA!)
// ============================================================================
static RepairResult search_hybrid_fast(
    i64 T,
    const DeepCongWorkspace& ws,
    const R2FastSnap* r2_fast,
    const BootstrapCatalog& boot,
    i64 vl,
    int budget,
    const ArborOpts& opts,
    std::chrono::steady_clock::time_point deadline,
    bool allow_fallback = true) {

    RepairResult res;
    if (T < 1 || T > vl || budget <= 0) return res;

    TopKChainPool pool;
    pool.init(budget, false);

    if (ws.has_v(T)) {
        res.found = true; res.cost = 0; res.top_k.push_back(RepairCand{0, 0, 0, {}});
        return res;
    }

    {
        uint32_t pk = 0;
        if (ws.find_r1(T, pk)) {
            std::vector<RepairStep> raw, clean;
            emit_r1_step(ws, pk, T, raw);
            int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
            if (c <= budget) { pool.add_verified(ws, c, std::move(clean)); pool.export_to(res); return res; }
        }
    }

    if (budget >= 2) {
        TwoOpHit h2 = check_2op_on_ws(T, ws, vl);
        if (h2.found) {
            std::vector<RepairStep> raw, clean;
            emit_2op_steps(ws, T, h2, raw);
            int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
            if (c <= budget) { pool.add_verified(ws, c, std::move(clean)); pool.export_to(res); return res; }
        }
        if (r2_fast && T <= r2_fast->hi) {
            std::vector<RepairStep> raw, clean;
            if (emit_r2_fast_checked(ws, r2_fast, T, vl, raw)) {
                int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
                if (c <= budget) { pool.add_verified(ws, c, std::move(clean)); pool.export_to(res); return res; }
            }
        }
    }

    if (T <= BootstrapCatalog::MAX_VAL && boot.has(T)) {
        std::vector<RepairStep> rec, clean;
        if (boot.extract_recipe(T, rec)) {
            int c = finalize_and_verify_chain(ws, T, vl, rec, clean);
            if (c <= budget) pool.add_verified(ws, c, std::move(clean));
            if (pool.best_cost <= 3) { pool.export_to(res); return res; }
        }
    }

    if (budget <= 2 || std::chrono::steady_clock::now() >= deadline) {
        pool.export_to(res);
        if (!res.found && allow_fallback) {
            std::vector<RepairStep> fb, cl;
            if (build_small_or_horner_chain(T, ws, boot, vl, fb)) {
                int c = finalize_and_verify_chain(ws, T, vl, fb, cl);
                if (c < INF_INT) { res.found = true; res.cost = c; res.steps = std::move(cl); }
            }
        }
        return res;
    }

    // Fast VModIndex (<= 48 divs, no heavy mul table unless already built)
    const VModIndex& vmod = ws.ensure_vmod(48, false);
    const size_t nd = vmod.div_vals.size();
    std::vector<size_t> divs_fast;
    divs_fast.reserve(48);
    {
        std::vector<size_t> idx(nd);
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
            bool ma = (vmod.div_vals[a] >= 1024 && vmod.div_vals[a] <= (1LL << 34));
            bool mb = (vmod.div_vals[b] >= 1024 && vmod.div_vals[b] <= (1LL << 34));
            if (ma != mb) return ma > mb;
            if (vmod.div_fanout[a] != vmod.div_fanout[b]) return vmod.div_fanout[a] > vmod.div_fanout[b];
            return vmod.div_vals[a] > vmod.div_vals[b];
        });
        for (size_t di : idx) {
            if (divs_fast.size() >= 48) break;
            divs_fast.push_back(di);
        }
    }

    std::vector<RepairStep> empty_suf, suf1, raw_tmp;
    std::vector<CongStepState> s1_front, s2_front, r1d_raw, r1d_sel;
    raw_tmp.reserve(16);

    const int eff_bgt = std::min(budget, pool.best_cost);
    if (nd > 0) {
        // Fast Step-1: 1-op + 2-op congruence (3-term disabled for speed; 2-op + R1-Div covers >95% at 10x speed!)
        step_cong_linear(T, 0, empty_suf, T, ws, vmod, divs_fast, nullptr, r2_fast, vl,
                         eff_bgt, 24, false, false, true, pool, s1_front, deadline);
    }

    // Fast R1-Div (<= 25,000 m in R1)
    if (opts.enable_r1_div && T >= 64 && pool.best_cost > 3 && std::chrono::steady_clock::now() < deadline) {
        ws.ensure_r1_div_cands(25000);
        const auto& r1_divs = ws.r1_div_cands;
        const size_t scan_lim = std::min<size_t>(r1_divs.size(), 25000);
        const i64 min_m = (T >= (1LL << 40)) ? 4096LL : std::max<i64>(16LL, std::min<i64>(4096LL, exact_isqrt(T) / 4));
        const int t_bits = bitlen64(T);
        const int min_drop = (t_bits >= 24) ? 5 : 2;
        const int cur_b = std::min(budget, pool.best_cost);
        const bool allow_c4 = (4 <= cur_b);
        const bool allow_c3 = (3 <= cur_b);

        auto push_fast_r1d = [&](i64 q, i64 m, uint32_t pk_m, i64 c_val, uint32_t pk_c, bool c_is_r1, bool is_neg) {
            uint16_t mu, mv; uint8_t mop; unpack_r1(pk_m, mu, mv, mop);
            RepairStep m_step{m, ws.avail_vals[mu], ws.avail_vals[mv], mop};
            if (q == 1 && !is_neg && c_val > 0) {
                int tc = c_is_r1 ? 3 : 2;
                if (tc <= budget && pool.accepts_cost(tc)) {
                    raw_tmp.clear(); raw_tmp.push_back(m_step);
                    if (c_is_r1) emit_r1_step(ws, pk_c, c_val, raw_tmp);
                    raw_tmp.push_back(RepairStep{T, m, c_val, OP_ADD});
                    std::vector<RepairStep> cl;
                    int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, cl);
                    if (c <= budget) pool.add_verified(ws, c, std::move(cl));
                }
                return;
            }
            if (q < 1 || q >= T) return;
            i128 P128 = static_cast<i128>(q) * static_cast<i128>(m);
            if (P128 < 1 || P128 > static_cast<i128>(vl)) return;
            i64 P = static_cast<i64>(P128);

            CongStepState cs;
            cs.q = q;
            uint8_t ns = 0;
            cs.steps[ns++] = m_step;
            if (c_val > 0 && c_is_r1) {
                uint16_t cu, cv; uint8_t cop; unpack_r1(pk_c, cu, cv, cop);
                cs.steps[ns++] = RepairStep{c_val, ws.avail_vals[cu], ws.avail_vals[cv], cop};
            }
            if (q > 1) cs.steps[ns++] = RepairStep{P, q, m, OP_MUL};
            if (c_val > 0) cs.steps[ns++] = RepairStep{T, P, c_val, is_neg ? OP_SUB : OP_ADD};
            cs.n_steps = ns; cs.step_cost = static_cast<int>(ns);

            // Immediate terminal checks
            if (ws.has_v(q) && pool.accepts_cost(cs.step_cost)) {
                raw_tmp.clear();
                for (uint8_t k = 0; k < ns; ++k) raw_tmp.push_back(cs.steps[k]);
                std::vector<RepairStep> cl;
                int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, cl);
                if (c <= budget) pool.add_verified(ws, c, std::move(cl));
            } else {
                uint32_t pkq = 0;
                if (cs.step_cost + 1 <= budget && ws.find_r1(q, pkq) && pool.accepts_cost(cs.step_cost + 1)) {
                    raw_tmp.clear(); emit_r1_step(ws, pkq, q, raw_tmp);
                    for (uint8_t k = 0; k < ns; ++k) raw_tmp.push_back(cs.steps[k]);
                    std::vector<RepairStep> cl;
                    int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, cl);
                    if (c <= budget) pool.add_verified(ws, c, std::move(cl));
                } else if (r2_fast && cs.step_cost + 2 <= budget && q <= r2_fast->hi &&
                           pool.accepts_cost(cs.step_cost + 2)) {
                    raw_tmp.clear();
                    if (emit_r2_fast_checked(ws, r2_fast, q, vl, raw_tmp)) {
                        for (uint8_t k = 0; k < ns; ++k) raw_tmp.push_back(cs.steps[k]);
                        std::vector<RepairStep> cl;
                        int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, cl);
                        if (c <= budget) pool.add_verified(ws, c, std::move(cl));
                    }
                }
            }
            if (cs.step_cost + 1 <= cur_b && (bitlen64(q) <= t_bits - min_drop || q <= 4096)) {
                r1d_raw.push_back(cs);
            }
        };

        for (size_t ri = 0; ri < scan_lim; ++ri) {
            if ((ri & 4095U) == 0U && std::chrono::steady_clock::now() >= deadline) break;
            const auto& de = r1_divs[ri];
            const i64 m = de.val;
            if (m < min_m || m >= T) continue;
            const i64 q0 = T / m, rem = T - q0 * m;
            if (rem == 0) { push_fast_r1d(q0, m, de.packed, 0, 0, false, false); continue; }
            if (allow_c3 && ws.has_v(rem)) push_fast_r1d(q0, m, de.packed, rem, 0, false, false);
            else if (allow_c4) {
                uint32_t pk_c = 0;
                if (ws.find_r1(rem, pk_c)) push_fast_r1d(q0, m, de.packed, rem, pk_c, true, false);
            }
            const i64 c_neg = m - rem, q1 = q0 + 1;
            if (static_cast<i128>(q1) * static_cast<i128>(m) <= static_cast<i128>(vl)) {
                if (allow_c3 && ws.has_v(c_neg)) push_fast_r1d(q1, m, de.packed, c_neg, 0, false, true);
                else if (allow_c4) {
                    uint32_t pk_c = 0;
                    if (ws.find_r1(c_neg, pk_c)) push_fast_r1d(q1, m, de.packed, c_neg, pk_c, true, true);
                }
            }
        }
        if (!r1d_raw.empty()) {
            stratify_and_select_states(r1d_raw, 12, r1d_sel);
            s1_front.insert(s1_front.end(), r1d_sel.begin(), r1d_sel.end());
            std::vector<CongStepState> merged;
            stratify_and_select_states(s1_front, 24, merged);
            s1_front = std::move(merged);
        }
    }

    // Fast Step-2 (max_keep = 12, <= 48 divs)
    for (const auto& st1 : s1_front) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        const int c1 = st1.step_cost;
        const int cur_b = std::min(budget, pool.best_cost);
        if (c1 + 2 <= cur_b && pool.accepts_cost(c1 + 2)) {
            TwoOpHit h2 = check_2op_on_ws(st1.q, ws, vl);
            if (h2.found) {
                raw_tmp.clear(); emit_2op_steps(ws, st1.q, h2, raw_tmp);
                for (uint8_t k = 0; k < st1.n_steps; ++k) raw_tmp.push_back(st1.steps[k]);
                std::vector<RepairStep> cl;
                int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, cl);
                if (c <= budget) pool.add_verified(ws, c, std::move(cl));
            }
        }
        if (nd == 0 || c1 + 1 >= std::min(budget, pool.best_cost) || st1.q < 2) continue;
        suf1.clear();
        for (uint8_t k = 0; k < st1.n_steps; ++k) suf1.push_back(st1.steps[k]);
        step_cong_linear(st1.q, c1, suf1, T, ws, vmod, divs_fast, nullptr, r2_fast, vl,
                         std::min(budget, pool.best_cost), 12, false, false, true, pool, s2_front, deadline);
        for (const auto& st2 : s2_front) {
            const int c12 = c1 + st2.step_cost;
            if (c12 + 2 <= budget && pool.accepts_cost(c12 + 2)) {
                TwoOpHit h2 = check_2op_on_ws(st2.q, ws, vl);
                if (h2.found) {
                    raw_tmp.clear(); emit_2op_steps(ws, st2.q, h2, raw_tmp);
                    for (uint8_t k = 0; k < st2.n_steps; ++k) raw_tmp.push_back(st2.steps[k]);
                    raw_tmp.insert(raw_tmp.end(), suf1.begin(), suf1.end());
                    std::vector<RepairStep> cl;
                    int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, cl);
                    if (c <= budget) pool.add_verified(ws, c, std::move(cl));
                }
            }
            if (st2.q <= BootstrapCatalog::MAX_VAL && boot.has(st2.q) &&
                c12 + boot.cost_est(st2.q) < std::min(budget + 1, pool.best_cost)) {
                raw_tmp.clear();
                if (boot.extract_recipe(st2.q, raw_tmp)) {
                    for (uint8_t k = 0; k < st2.n_steps; ++k) raw_tmp.push_back(st2.steps[k]);
                    raw_tmp.insert(raw_tmp.end(), suf1.begin(), suf1.end());
                    std::vector<RepairStep> cl;
                    int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, cl);
                    if (c <= budget) pool.add_verified(ws, c, std::move(cl));
                }
            }
        }
    }

    pool.export_to(res);

    // Balanced Base-B Horner fallback when fast congruence didn't hit within budget (e.g. cold-start target)
    if (!res.found && allow_fallback) {
        std::vector<RepairStep> fb, cl;
        if (build_small_or_horner_chain(T, ws, boot, vl, fb)) {
            int c = finalize_and_verify_chain(ws, T, vl, fb, cl);
            if (c < INF_INT) {
                res.found = true; res.cost = c; res.steps = std::move(cl);
                res.top_k.push_back(RepairCand{c, 0, 0ULL, res.steps});
            }
        }
    }
    return res;
}

// ============================================================================
// Dual-Speed Engine B: search_hybrid_full (Full deep_cong_v2 + R1-Div + R2-Shift)
// ============================================================================
static RepairResult search_hybrid_full(
    i64 T,
    const DeepCongWorkspace& ws,
    const R2SmallSnap* r2_snap,
    i64 vl,
    int budget,
    FactorCache& fcache,
    const ArborOpts& opts,
    std::chrono::steady_clock::time_point deadline,
    bool thorough = true) {

    RepairResult res;
    if (T < 1 || T > vl || budget <= 0) return res;

    TopKChainPool pool;
    pool.init(budget, ws.has_pressure);

    if (ws.has_v(T)) {
        res.found = true; res.cost = 0; res.bp_sum = 0;
        res.top_k.push_back(RepairCand{0, 0, 0, {}});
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

    const VModIndex& vmod = ws.ensure_vmod(VModIndex::MAX_VMOD_DIVS, opts.enable_mul_cong);
    const size_t nd = vmod.div_vals.size();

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
        sort_divs(hi_d); sort_divs(lo_d);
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
        sort_divs2(mid_d); sort_divs2(sm_d);
        const size_t cap2 = thorough ? 120 : 84;
        for (size_t di : mid_d) { if (divs2.size() >= cap2) break; divs2.push_back(di); }
        for (size_t di : sm_d) { if (divs2.size() >= cap2) break; divs2.push_back(di); }
        if (divs2.empty()) for (size_t di = 0; di < nd && divs2.size() < cap2; ++di) divs2.push_back(di);
    }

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

    std::vector<CongStepState> s1_front, s2_front, sf_bridge, r1div_raw, r1div_sel, r2sh_raw, r2sh_sel;
    std::vector<RepairStep> suffix_x, suffix_s1, raw_tmp;
    raw_tmp.reserve(16);

    for (size_t xi = 0; xi < x_cands.size(); ++xi) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        const i64 X = x_cands[xi].first, d_pre = x_cands[xi].second;
        const int pre_cost = (d_pre > 1) ? 1 : 0;
        const int eff_bgt = std::min(budget, pool.best_cost + (ws.has_pressure ? 1 : 0));
        if (pre_cost + 2 > eff_bgt) continue;

        suffix_x.clear();
        if (d_pre > 1) suffix_x.push_back(RepairStep{T, X, d_pre, OP_DIV});

        const int mk1 = (xi == 0) ? (thorough ? 80 : 56) : 24;
        const int mk2 = (xi == 0) ? (thorough ? 40 : 24) : 12;

        if (nd > 0) {
            step_cong_linear(X, pre_cost, suffix_x, T, ws, vmod, divs1, r2_snap, nullptr, vl,
                             eff_bgt, mk1, opts.enable_linear_3term, opts.enable_mul_cong,
                             opts.enable_r2_small, pool, s1_front, deadline);
        } else s1_front.clear();

        auto test_s1_terminal = [&](const CongStepState& cs) {
            const int base_c = pre_cost + cs.step_cost;
            if (base_c > budget) return;
            i64 q = cs.q;
            bool q_in_steps = false;
            for (uint8_t k = 0; k < cs.n_steps; ++k) if (cs.steps[k].val == q) { q_in_steps = true; break; }
            if (ws.has_v(q) || q_in_steps) {
                if (pool.accepts_cost(base_c)) {
                    raw_tmp.clear();
                    for (uint8_t k = 0; k < cs.n_steps; ++k) raw_tmp.push_back(cs.steps[k]);
                    raw_tmp.insert(raw_tmp.end(), suffix_x.begin(), suffix_x.end());
                    std::vector<RepairStep> clean;
                    int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                    if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                }
                return;
            }
            uint32_t pkq = 0;
            if (base_c + 1 <= budget && ws.find_r1(q, pkq) && pool.accepts_cost(base_c + 1)) {
                raw_tmp.clear(); emit_r1_step(ws, pkq, q, raw_tmp);
                for (uint8_t k = 0; k < cs.n_steps; ++k) raw_tmp.push_back(cs.steps[k]);
                raw_tmp.insert(raw_tmp.end(), suffix_x.begin(), suffix_x.end());
                std::vector<RepairStep> clean;
                int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                return;
            }
            if (opts.enable_r2_small && r2_snap && base_c + 2 <= budget &&
                q <= R2SmallSnap::MAX_R2_VAL && pool.accepts_cost(base_c + 2)) {
                raw_tmp.clear();
                if (emit_r2_small_checked(ws, r2_snap, q, vl, raw_tmp)) {
                    for (uint8_t k = 0; k < cs.n_steps; ++k) raw_tmp.push_back(cs.steps[k]);
                    raw_tmp.insert(raw_tmp.end(), suffix_x.begin(), suffix_x.end());
                    std::vector<RepairStep> clean;
                    int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                    if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                }
            }
        };

        // Branch 1A: R1-Divisor Congruence (<= 90,000 m in R1)
        if (opts.enable_r1_div && pre_cost + 2 <= eff_bgt && X >= 64 &&
            std::chrono::steady_clock::now() < deadline) {
            ws.ensure_r1_div_cands(90000);
            const auto& r1_divs = ws.r1_div_cands;
            const size_t scan_lim = std::min<size_t>(r1_divs.size(), (xi == 0) ? (thorough ? 90000 : 45000) : 20000);
            const i64 min_m = (X >= (1LL << 40)) ? 4096LL : std::max<i64>(16LL, std::min<i64>(4096LL, exact_isqrt(X) / 4));
            const int x_bits = bitlen64(X), min_drop = (x_bits >= 24) ? 5 : 2;
            const bool allow_c4 = (pre_cost + 4 <= eff_bgt), allow_c3 = (pre_cost + 3 <= eff_bgt);

            r1div_raw.clear(); r1div_raw.reserve(256);
            auto push_r1div = [&](i64 q, i64 m, uint32_t pk_m, int m_bp,
                                  i64 c_val, uint32_t pk_c, bool c_is_r1, bool is_neg) {
                uint16_t mu, mv; uint8_t mop; unpack_r1(pk_m, mu, mv, mop);
                RepairStep m_step{m, ws.avail_vals[mu], ws.avail_vals[mv], mop};
                if (q == 1 && !is_neg && c_val > 0) {
                    int tc = pre_cost + (c_is_r1 ? 3 : 2);
                    if (tc <= budget && pool.accepts_cost(tc)) {
                        raw_tmp.clear(); raw_tmp.push_back(m_step);
                        if (c_is_r1) emit_r1_step(ws, pk_c, c_val, raw_tmp);
                        raw_tmp.push_back(RepairStep{X, m, c_val, OP_ADD});
                        raw_tmp.insert(raw_tmp.end(), suffix_x.begin(), suffix_x.end());
                        std::vector<RepairStep> clean;
                        int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                        if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                    }
                    return;
                }
                if (q < 1 || q >= X) return;
                i128 P128 = static_cast<i128>(q) * static_cast<i128>(m);
                if (P128 < 1 || P128 > static_cast<i128>(vl)) return;
                i64 P = static_cast<i64>(P128);

                CongStepState cs;
                cs.q = q; cs.bp_sum = m_bp;
                uint8_t ns = 0;
                cs.steps[ns++] = m_step;
                if (c_val > 0 && c_is_r1) {
                    uint16_t cu, cv; uint8_t cop; unpack_r1(pk_c, cu, cv, cop);
                    cs.steps[ns++] = RepairStep{c_val, ws.avail_vals[cu], ws.avail_vals[cv], cop};
                    if (ws.has_pressure) {
                        if (cu != mu && cu != mv) cs.bp_sum += ws.avail_bp[cu];
                        if (cv != cu && cv != mu && cv != mv) cs.bp_sum += ws.avail_bp[cv];
                    }
                } else if (c_val > 0 && ws.has_pressure) {
                    int ci = ws.find_v(c_val);
                    if (ci >= 0 && ci != mu && ci != mv) cs.bp_sum += ws.avail_bp[static_cast<size_t>(ci)];
                }
                if (q > 1) cs.steps[ns++] = RepairStep{P, q, m, OP_MUL};
                if (c_val > 0) cs.steps[ns++] = RepairStep{X, P, c_val, is_neg ? OP_SUB : OP_ADD};
                cs.n_steps = ns; cs.step_cost = static_cast<int>(ns);
                test_s1_terminal(cs);
                if (pre_cost + cs.step_cost + 1 <= eff_bgt && (bitlen64(q) <= x_bits - min_drop || q <= 4096)) {
                    r1div_raw.push_back(cs);
                }
            };

            for (size_t ri = 0; ri < scan_lim; ++ri) {
                if ((ri & 4095U) == 0U && std::chrono::steady_clock::now() >= deadline) break;
                const auto& de = r1_divs[ri];
                const i64 m = de.val;
                if (m < min_m || m >= X) continue;
                const i64 q0 = X / m, rem = X - q0 * m;
                if (rem == 0) { push_r1div(q0, m, de.packed, de.bp, 0, 0, false, false); continue; }
                if (allow_c3 && ws.has_v(rem)) push_r1div(q0, m, de.packed, de.bp, rem, 0, false, false);
                else if (allow_c4) {
                    uint32_t pk_c = 0;
                    if (ws.find_r1(rem, pk_c)) push_r1div(q0, m, de.packed, de.bp, rem, pk_c, true, false);
                }
                const i64 c_neg = m - rem, q1 = q0 + 1;
                if (static_cast<i128>(q1) * static_cast<i128>(m) <= static_cast<i128>(vl)) {
                    if (allow_c3 && ws.has_v(c_neg)) push_r1div(q1, m, de.packed, de.bp, c_neg, 0, false, true);
                    else if (allow_c4) {
                        uint32_t pk_c = 0;
                        if (ws.find_r1(c_neg, pk_c)) push_r1div(q1, m, de.packed, de.bp, c_neg, pk_c, true, true);
                    }
                }
            }
            if (!r1div_raw.empty()) {
                stratify_and_select_states(r1div_raw, (xi == 0) ? 32 : 10, r1div_sel);
                s1_front.insert(s1_front.end(), r1div_sel.begin(), r1div_sel.end());
            }
        }

        // Branch 1B: R2-Shift Congruence
        if (opts.enable_r2_shift && opts.enable_r2_small && r2_snap && r2_snap->valid &&
            pre_cost + 4 <= eff_bgt && X >= 64 && std::chrono::steady_clock::now() < deadline) {
            const i64 min_d = (X >= (1LL << 40)) ? 4096LL : std::max<i64>(16LL, std::min<i64>(4096LL, exact_isqrt(X) / 4));
            const int x_bits = bitlen64(X), min_drop = (x_bits >= 24) ? 5 : 2;
            r2sh_raw.clear(); r2sh_raw.reserve(128);
            std::vector<RepairStep> r2_st; r2_st.reserve(4);

            auto try_r2_shift = [&](i64 q, i64 d, int d_bp, i64 c_val, bool is_neg) {
                if (c_val < 1 || c_val > R2SmallSnap::MAX_R2_VAL) return;
                if (!r2_snap->bloom_may_have(static_cast<uint32_t>(c_val))) return;
                if (ws.has_v(c_val) || ws.contains_r1(c_val)) return;
                r2_st.clear();
                if (!emit_r2_small_checked(ws, r2_snap, c_val, vl, r2_st) || r2_st.size() != 2) return;
                if (q == 1 && !is_neg) {
                    if (pre_cost + 3 <= budget && pool.accepts_cost(pre_cost + 3)) {
                        raw_tmp.clear(); raw_tmp.push_back(r2_st[0]); raw_tmp.push_back(r2_st[1]);
                        raw_tmp.push_back(RepairStep{X, d, c_val, OP_ADD});
                        raw_tmp.insert(raw_tmp.end(), suffix_x.begin(), suffix_x.end());
                        std::vector<RepairStep> clean;
                        int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                        if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                    }
                    return;
                }
                if (q < 1 || q >= X) return;
                i128 P128 = static_cast<i128>(q) * static_cast<i128>(d);
                if (P128 < 1 || P128 > static_cast<i128>(vl)) return;
                i64 P = static_cast<i64>(P128);
                CongStepState cs;
                cs.q = q; cs.step_cost = 4; cs.bp_sum = d_bp; cs.n_steps = 4;
                cs.steps[0] = r2_st[0]; cs.steps[1] = r2_st[1];
                cs.steps[2] = RepairStep{P, q, d, OP_MUL};
                cs.steps[3] = RepairStep{X, P, c_val, is_neg ? OP_SUB : OP_ADD};
                test_s1_terminal(cs);
                if (pre_cost + 5 <= eff_bgt && (bitlen64(q) <= x_bits - min_drop || q <= 4096)) r2sh_raw.push_back(cs);
            };

            const size_t nv = ws.avail_vals.size();
            for (size_t di = 0; di < nv; ++di) {
                const i64 d = ws.avail_vals[di];
                if (d < min_d || d >= X) continue;
                const int d_bp = ws.has_pressure ? static_cast<int>(ws.avail_bp[di]) : 0;
                const i64 q0 = X / d, rem = X - q0 * d;
                if (rem == 0) continue;
                try_r2_shift(q0, d, d_bp, rem, false);
                const i64 c_neg = d - rem, q1 = q0 + 1;
                if (static_cast<i128>(q1) * static_cast<i128>(d) <= static_cast<i128>(vl)) try_r2_shift(q1, d, d_bp, c_neg, true);
            }
            if (!r2sh_raw.empty()) {
                stratify_and_select_states(r2sh_raw, (xi == 0) ? 20 : 6, r2sh_sel);
                s1_front.insert(s1_front.end(), r2sh_sel.begin(), r2sh_sel.end());
            }
        }

        // Step-1 Shifted-Factorization Bridge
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
                        i64 m = static_cast<i64>(cur_m), q1 = Y / m;
                        if (q1 < 1 || q1 > max_q) return;
                        uint32_t pk_m = 0;
                        if (!ws.find_r1(m, pk_m)) return;
                        uint16_t mu, mv; uint8_t mop; unpack_r1(pk_m, mu, mv, mop);
                        int bp_s = v_bp + (ws.has_pressure ? (ws.avail_bp[mu] + ((mv != mu) ? ws.avail_bp[mv] : 0)) : 0);
                        CongStepState cs;
                        cs.q = q1; cs.step_cost = st_cost; cs.bp_sum = bp_s;
                        cs.steps[0] = RepairStep{m, ws.avail_vals[mu], ws.avail_vals[mv], mop};
                        cs.steps[1] = RepairStep{Y, q1, m, OP_MUL};
                        if (shift_cost == 1) {
                            cs.steps[2] = y_left ? RepairStep{X, Y, shift_v, shift_op} : RepairStep{X, shift_v, Y, shift_op};
                            cs.n_steps = 3;
                        } else cs.n_steps = 2;
                        test_s1_terminal(cs);
                        if (pre_cost + st_cost + 2 <= eff_bgt) sf_bridge.push_back(cs);
                        return;
                    }
                    u64 pr = pps[idx].first; int ex = pps[idx].second; u64 pw = 1;
                    for (int e = 0; e <= ex && visited < 96; ++e) {
                        if (e > 0) {
                            u128 nxt = static_cast<u128>(cur_m) * static_cast<u128>(pw);
                            if (nxt >= static_cast<u128>(Y)) break;
                            dfs(idx + 1, static_cast<u64>(nxt));
                        } else dfs(idx + 1, cur_m);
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
                std::vector<CongStepState> sf_sel;
                stratify_and_select_states(sf_bridge, (xi == 0) ? 16 : 5, sf_sel);
                s1_front.insert(s1_front.end(), sf_sel.begin(), sf_sel.end());
            }
        }

        if (s1_front.size() > 1) {
            std::sort(s1_front.begin(), s1_front.end(), [](const CongStepState& a, const CongStepState& b) {
                if (a.q != b.q) return a.q < b.q;
                if (a.step_cost != b.step_cost) return a.step_cost < b.step_cost;
                return a.bp_sum < b.bp_sum;
            });
            size_t uw = 0;
            for (size_t i = 0; i < s1_front.size(); ++i) if (uw == 0 || s1_front[i].q != s1_front[uw - 1].q) s1_front[uw++] = s1_front[i];
            s1_front.resize(uw);
            std::sort(s1_front.begin(), s1_front.end(), [](const CongStepState& a, const CongStepState& b) {
                int sa = bitlen64(a.q) + 5 * a.step_cost, sb = bitlen64(b.q) + 5 * b.step_cost;
                if (sa != sb) return sa < sb;
                if (a.step_cost != b.step_cost) return a.step_cost < b.step_cost;
                return a.bp_sum < b.bp_sum;
            });
        }

        int r1r1_s1 = 0;
        for (const auto& st1 : s1_front) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            const int c1 = pre_cost + st1.step_cost;
            if (c1 + 2 <= budget && pool.accepts_cost(c1 + 2)) {
                TwoOpHit h2 = check_2op_on_ws(st1.q, ws, vl);
                if (h2.found) {
                    raw_tmp.clear(); emit_2op_steps(ws, st1.q, h2, raw_tmp);
                    for (uint8_t k = 0; k < st1.n_steps; ++k) raw_tmp.push_back(st1.steps[k]);
                    raw_tmp.insert(raw_tmp.end(), suffix_x.begin(), suffix_x.end());
                    std::vector<RepairStep> clean;
                    int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                    if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                }
            }
            if (xi == 0 && opts.enable_r1_r1_leaf && r1r1_s1 < 6 && c1 + 3 <= budget &&
                st1.q >= (1LL << 16) && st1.q <= (1LL << 38) && pool.accepts_cost(c1 + 3)) {
                ++r1r1_s1;
                raw_tmp.clear();
                if (find_r1_op_r1_exact(st1.q, ws, vl, raw_tmp)) {
                    for (uint8_t k = 0; k < st1.n_steps; ++k) raw_tmp.push_back(st1.steps[k]);
                    raw_tmp.insert(raw_tmp.end(), suffix_x.begin(), suffix_x.end());
                    std::vector<RepairStep> clean;
                    int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                    if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                }
            }
        }

        struct Step2Carry { i64 q2 = 0; int c12 = 0, bp_sum = 0; std::vector<RepairStep> suffix; };
        std::vector<Step2Carry> s3_pool;
        s3_pool.reserve(96);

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
            if (c1 + 1 > cur_bgt || st1.q < 2) continue;

            suffix_s1.clear();
            for (uint8_t k = 0; k < st1.n_steps; ++k) suffix_s1.push_back(st1.steps[k]);
            suffix_s1.insert(suffix_s1.end(), suffix_x.begin(), suffix_x.end());

            if (nd > 0) {
                step_cong_linear(st1.q, c1, suffix_s1, T, ws, vmod, divs2, r2_snap, nullptr, vl,
                                 cur_bgt, mk2, opts.enable_linear_3term, opts.enable_mul_cong,
                                 opts.enable_r2_small, pool, s2_front, deadline);
            } else s2_front.clear();

            for (const auto& st2 : s2_front) {
                const int c12 = c1 + st2.step_cost;
                if (c12 + 2 <= budget && pool.accepts_cost(c12 + 2)) {
                    TwoOpHit h2 = check_2op_on_ws(st2.q, ws, vl);
                    if (h2.found) {
                        raw_tmp.clear(); emit_2op_steps(ws, st2.q, h2, raw_tmp);
                        for (uint8_t k = 0; k < st2.n_steps; ++k) raw_tmp.push_back(st2.steps[k]);
                        raw_tmp.insert(raw_tmp.end(), suffix_s1.begin(), suffix_s1.end());
                        std::vector<RepairStep> clean;
                        int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                        if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                    }
                }
                if (xi == 0 && c12 + 2 <= budget && st2.q > (1LL << 16)) {
                    Step2Carry sc;
                    sc.q2 = st2.q; sc.c12 = c12; sc.bp_sum = st1.bp_sum + st2.bp_sum;
                    sc.suffix.reserve(st2.n_steps + suffix_s1.size());
                    for (uint8_t k = 0; k < st2.n_steps; ++k) sc.suffix.push_back(st2.steps[k]);
                    sc.suffix.insert(sc.suffix.end(), suffix_s1.begin(), suffix_s1.end());
                    s3_pool.push_back(std::move(sc));
                }
            }

            if (is_s2_sf[i1] && c1 + 2 <= cur_bgt && std::chrono::steady_clock::now() < deadline) {
                const i64 Q1 = st1.q;
                const size_t nv = ws.avail_vals.size();
                const size_t max_v_s2 = thorough ? 40 : 18;
                const size_t stride_v2 = (nv > max_v_s2) ? (nv / max_v_s2) : 1;

                auto scan_s2_factor = [&](i64 Y2, int shift_cost, i64 shift_v, uint8_t shift_op, bool y_left) {
                    if (Y2 < 64) return;
                    const int st2_cost = 2 + shift_cost, base_c2 = c1 + st2_cost;
                    if (base_c2 > cur_bgt) return;
                    const auto& fac = fcache.factor(static_cast<u64>(Y2), 800);
                    if (fac.size() < 2) return;
                    std::vector<std::pair<u64, int>> pps; pps.reserve(16);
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
                            i64 m = static_cast<i64>(cur_m), q2 = Y2 / m;
                            if (q2 < 1 || q2 > max_q2) return;
                            uint32_t pk_m = 0;
                            if (!ws.find_r1(m, pk_m)) return;
                            auto build_s2_tail = [&](std::vector<RepairStep>& dst) {
                                emit_r1_step(ws, pk_m, m, dst);
                                dst.push_back(RepairStep{Y2, q2, m, OP_MUL});
                                if (shift_cost == 1)
                                    dst.push_back(y_left ? RepairStep{Q1, Y2, shift_v, shift_op}
                                                         : RepairStep{Q1, shift_v, Y2, shift_op});
                                dst.insert(dst.end(), suffix_s1.begin(), suffix_s1.end());
                            };
                            if (ws.has_v(q2) && pool.accepts_cost(base_c2)) {
                                raw_tmp.clear(); build_s2_tail(raw_tmp);
                                std::vector<RepairStep> clean;
                                int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                                if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                            } else if (base_c2 + 1 <= budget && ws.contains_r1(q2) && pool.accepts_cost(base_c2 + 1)) {
                                uint32_t pkq = 0; ws.find_r1(q2, pkq);
                                raw_tmp.clear(); emit_r1_step(ws, pkq, q2, raw_tmp); build_s2_tail(raw_tmp);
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
                                    raw_tmp.clear(); emit_2op_steps(ws, q2, h2, raw_tmp); build_s2_tail(raw_tmp);
                                    std::vector<RepairStep> clean;
                                    int c = finalize_and_verify_chain(ws, T, vl, raw_tmp, clean);
                                    if (c <= budget) pool.add_verified(ws, c, std::move(clean));
                                }
                            }
                            return;
                        }
                        u64 pr = pps[idx].first; int ex = pps[idx].second; u64 pw = 1;
                        for (int e = 0; e <= ex && visited < 72; ++e) {
                            if (e > 0) {
                                u128 nxt = static_cast<u128>(cur_m) * static_cast<u128>(pw);
                                if (nxt >= static_cast<u128>(Y2)) break;
                                dfs2(idx + 1, static_cast<u64>(nxt));
                            } else dfs2(idx + 1, cur_m);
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

        if (xi == 0 && !s3_pool.empty() && std::chrono::steady_clock::now() < deadline) {
            std::sort(s3_pool.begin(), s3_pool.end(), [](const Step2Carry& a, const Step2Carry& b) {
                int sa = bitlen64(a.q2) + 5 * a.c12, sb = bitlen64(b.q2) + 5 * b.c12;
                if (sa != sb) return sa < sb;
                if (a.c12 != b.c12) return a.c12 < b.c12;
                return a.q2 < b.q2;
            });
            std::unordered_set<i64> seen_q2;
            int run3 = 0, run_r1r1 = 0;
            std::vector<CongStepState> dummy_s3;
            for (const auto& sc : s3_pool) {
                if (run3 >= 16 && run_r1r1 >= 8) break;
                if (std::chrono::steady_clock::now() >= deadline) break;
                if (!seen_q2.insert(sc.q2).second) continue;
                const int cur_bgt = std::min(budget, pool.best_cost + (ws.has_pressure ? 1 : 0));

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
                if (nd > 0 && run3 < 16 && sc.c12 + 2 <= cur_bgt) {
                    ++run3;
                    step_cong_linear(sc.q2, sc.c12, sc.suffix, T, ws, vmod, divs2, r2_snap, nullptr, vl,
                                     cur_bgt, 0, false, false, opts.enable_r2_small, pool, dummy_s3, deadline);
                }
            }
        }
    }

    pool.export_to(res);
    return res;
}

// ============================================================================
// 6. DAG Cone Analysis, DomCone, Move 5, Parasitic Chokepoints & ThreadContext
// ============================================================================

struct DagInfo {
    int N = 0, n_sv = 0, NT = 0;
    std::vector<i64> targets;
    std::vector<int> tnode, fanout, excl_cost;
    std::vector<u128> reach_mask;
    std::vector<u64> dep_mask64;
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
        ++info.fanout[p1]; info.children[p1].push_back(u);
        if (p2 != p1) { ++info.fanout[p2]; info.children[p2].push_back(u); }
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

    info.dep_mask64.assign(info.N, 0ULL);
    for (int u = 0; u < info.N; ++u) info.dep_mask64[u] = static_cast<u64>(info.reach_mask[u]);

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
    d_base_out.clear(); missing_targets_out.clear();
    const int N = info.N, n_sv = info.n_sv;
    std::vector<uint8_t> dead(N, 0);
    std::vector<int> q;
    for (int r : drop_roots) if (r >= n_sv && r < N && !dead[r]) { dead[r] = 1; q.push_back(r); }
    for (size_t head = 0; head < q.size(); ++head) {
        for (int c : info.children[q[head]]) if (!dead[c]) { dead[c] = 1; q.push_back(c); }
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
        needed[dag[u].p1] = 1; needed[dag[u].p2] = 1;
    }
    std::vector<uint16_t> remap(N, 0);
    d_base_out.reserve(N);
    for (int u = 0; u < N; ++u) {
        if (!needed[u]) continue;
        remap[u] = static_cast<uint16_t>(d_base_out.size());
        DagNode dn = dag[u];
        if (u >= n_sv) { dn.p1 = remap[dn.p1]; dn.p2 = remap[dn.p2]; }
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

static u64 hash_dag_vals(const std::vector<DagNode>& dag) {
    u64 h = splitmix64(static_cast<u64>(dag.size()) ^ 0xA5A5A5A5A5A5A5A5ULL);
    for (const auto& dn : dag) h ^= splitmix64(dn.val);
    return h;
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
    int u = -1, dom_gain = 0, deps = 0;
    std::vector<uint8_t> in_fwd, ext_reach;
    std::vector<int> v_safe_ids;
};

static PostDomCone compute_post_dom_cone(const std::vector<DagNode>& dag, const DagInfo& info, int u) {
    PostDomCone cone;
    const int N = info.N, n_sv = info.n_sv;
    if (u < n_sv || u >= N) return cone;
    cone.u = u; cone.deps = popcount128(info.reach_mask[u]);
    cone.in_fwd.assign(N, 0); cone.ext_reach.assign(N, 0);
    std::vector<int> q; q.reserve(N);
    for (int c : info.children[u]) if (!cone.in_fwd[c]) { cone.in_fwd[c] = 1; q.push_back(c); }
    for (size_t head = 0; head < q.size(); ++head)
        for (int c : info.children[q[head]]) if (!cone.in_fwd[c]) { cone.in_fwd[c] = 1; q.push_back(c); }
    q.clear();
    for (int i = 0; i < n_sv; ++i) cone.ext_reach[i] = 1;
    for (int tn : info.tnode) if (tn >= 0 && tn < N && !cone.ext_reach[tn]) { cone.ext_reach[tn] = 1; q.push_back(tn); }
    for (size_t head = 0; head < q.size(); ++head) {
        int w = q[head];
        if (w == u || w < n_sv) continue;
        if (!cone.ext_reach[dag[w].p1]) { cone.ext_reach[dag[w].p1] = 1; q.push_back(dag[w].p1); }
        if (!cone.ext_reach[dag[w].p2]) { cone.ext_reach[dag[w].p2] = 1; q.push_back(dag[w].p2); }
    }
    int priv_cnt = 0;
    for (int w = n_sv; w < N; ++w) if (w != u && !cone.ext_reach[w]) ++priv_cnt;
    cone.dom_gain = cone.ext_reach[u] ? (1 + priv_cnt) : 0;
    cone.v_safe_ids.reserve(N);
    for (int w = 0; w < N; ++w) if (cone.ext_reach[w] && w != u && !cone.in_fwd[w]) cone.v_safe_ids.push_back(w);
    return cone;
}

static std::vector<DagNode> splice_single_dom_collapse(
    const Puzzle& p, const std::vector<DagNode>& dag,
    const PostDomCone& cone, const std::vector<RepairStep>& new_steps) {
    const int N = static_cast<int>(dag.size()), n_sv = static_cast<int>(p.starting_values.size()), u = cone.u;
    const i64 u_val = static_cast<i64>(dag[u].val);
    std::vector<DagNode> cand; cand.reserve(N + new_steps.size() + 4);
    std::vector<int> old_to_new(N, -1);
    std::unordered_map<uint64_t, uint16_t> val_id;
    val_id.reserve(static_cast<size_t>(N) * 2 + 16);
    for (int w : cone.v_safe_ids) {
        uint16_t nid = static_cast<uint16_t>(cand.size());
        DagNode dn = dag[w];
        if (w >= n_sv) {
            int np1 = old_to_new[dn.p1], np2 = old_to_new[dn.p2];
            if (np1 < 0 || np2 < 0) return {};
            dn.p1 = static_cast<uint16_t>(np1); dn.p2 = static_cast<uint16_t>(np2);
        }
        cand.push_back(dn); old_to_new[w] = nid;
        if (!val_id.count(dn.val)) val_id[dn.val] = nid;
    }
    for (const auto& st : new_steps) {
        if (val_id.count(static_cast<uint64_t>(st.val))) continue;
        auto it1 = val_id.find(static_cast<uint64_t>(st.p1_val)), it2 = val_id.find(static_cast<uint64_t>(st.p2_val));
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
    int u = -1, v = -1, pair_gain = 0;
    std::vector<uint8_t> in_fwd_uv, ext_reach;
    std::vector<int> v_safe_ids;
};

static PairPostDomCone compute_pair_dom_cone(const std::vector<DagNode>& dag, const DagInfo& info, int u, int v) {
    PairPostDomCone cone;
    const int N = info.N, n_sv = info.n_sv;
    if (u < n_sv || u >= N || v < n_sv || v >= N || u == v) return cone;
    cone.u = u; cone.v = v;
    cone.in_fwd_uv.assign(N, 0); cone.ext_reach.assign(N, 0);
    std::vector<int> q; q.reserve(N);
    for (int root : {u, v}) for (int c : info.children[root]) if (!cone.in_fwd_uv[c]) { cone.in_fwd_uv[c] = 1; q.push_back(c); }
    for (size_t head = 0; head < q.size(); ++head)
        for (int c : info.children[q[head]]) if (!cone.in_fwd_uv[c]) { cone.in_fwd_uv[c] = 1; q.push_back(c); }
    cone.in_fwd_uv[u] = 0; cone.in_fwd_uv[v] = 0;
    q.clear();
    for (int i = 0; i < n_sv; ++i) cone.ext_reach[i] = 1;
    for (int tn : info.tnode) if (tn >= 0 && tn < N && !cone.ext_reach[tn]) { cone.ext_reach[tn] = 1; q.push_back(tn); }
    for (size_t head = 0; head < q.size(); ++head) {
        int w = q[head];
        if (w == u || w == v || w < n_sv) continue;
        if (!cone.ext_reach[dag[w].p1]) { cone.ext_reach[dag[w].p1] = 1; q.push_back(dag[w].p1); }
        if (!cone.ext_reach[dag[w].p2]) { cone.ext_reach[dag[w].p2] = 1; q.push_back(dag[w].p2); }
    }
    if (!cone.ext_reach[u] || !cone.ext_reach[v]) return cone;
    int priv_cnt = 0;
    for (int w = n_sv; w < N; ++w) if (w != u && w != v && !cone.ext_reach[w]) ++priv_cnt;
    cone.pair_gain = 2 + priv_cnt;
    cone.v_safe_ids.reserve(N);
    for (int w = 0; w < N; ++w) if (cone.ext_reach[w] && w != u && w != v && !cone.in_fwd_uv[w]) cone.v_safe_ids.push_back(w);
    return cone;
}

static std::vector<DagNode> splice_pair_dom_collapse(
    const Puzzle& p, const std::vector<DagNode>& dag, const PairPostDomCone& cone,
    const std::vector<RepairStep>& steps_first, const std::vector<RepairStep>& steps_second) {
    const int N = static_cast<int>(dag.size()), n_sv = static_cast<int>(p.starting_values.size());
    const int u = cone.u, v = cone.v;
    const i64 u_val = static_cast<i64>(dag[u].val), v_val = static_cast<i64>(dag[v].val);
    std::vector<DagNode> cand; cand.reserve(N + steps_first.size() + steps_second.size() + 4);
    std::vector<int> old_to_new(N, -1);
    std::unordered_map<uint64_t, uint16_t> val_id;
    val_id.reserve(static_cast<size_t>(N) * 2 + 16);
    for (int w : cone.v_safe_ids) {
        uint16_t nid = static_cast<uint16_t>(cand.size());
        DagNode dn = dag[w];
        if (w >= n_sv) {
            int np1 = old_to_new[dn.p1], np2 = old_to_new[dn.p2];
            if (np1 < 0 || np2 < 0) return {};
            dn.p1 = static_cast<uint16_t>(np1); dn.p2 = static_cast<uint16_t>(np2);
        }
        cand.push_back(dn); old_to_new[w] = nid;
        if (!val_id.count(dn.val)) val_id[dn.val] = nid;
    }
    auto append_steps = [&](const std::vector<RepairStep>& steps) -> bool {
        for (const auto& st : steps) {
            if (val_id.count(static_cast<uint64_t>(st.val))) continue;
            auto it1 = val_id.find(static_cast<uint64_t>(st.p1_val)), it2 = val_id.find(static_cast<uint64_t>(st.p2_val));
            if (it1 == val_id.end() || it2 == val_id.end()) return false;
            i64 chk = 0;
            if (!eval_op_safe(st.op, st.p1_val, st.p2_val, p.value_limit, chk) || chk != st.val) return false;
            uint16_t nid = static_cast<uint16_t>(cand.size());
            cand.push_back(DagNode{static_cast<uint64_t>(st.val), it1->second, it2->second, st.op});
            val_id[static_cast<uint64_t>(st.val)] = nid;
        }
        return true;
    };
    if (!append_steps(steps_first) || !append_steps(steps_second)) return {};
    auto it_u = val_id.find(static_cast<uint64_t>(u_val)), it_v = val_id.find(static_cast<uint64_t>(v_val));
    if (it_u == val_id.end() || it_v == val_id.end()) return {};
    old_to_new[u] = it_u->second; old_to_new[v] = it_v->second;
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

// Per-Thread Context (~42 MB/thread -> < 340 MB across 8 threads, strictly < 450 MB!)
struct ThreadContext {
    DeepCongWorkspace ws_main;
    DeepCongWorkspace ws_sub;
    R2SmallSnap r2_snap;
    R2FastSnap r2_fast;
    FactorCache fcache;
};

struct ParasiticCluster {
    u64 cmask = 0;
    int k = 0, shared_exact = 0, freed_cluster = 0, heavy_readers = 0, max_member_excl = 0, top_choke_u = -1;
    double bloat_score = 0.0;
    bool high_parasitic = false;
    std::vector<int> member_tidxs;
};

static std::vector<ParasiticCluster> find_parasitic_clusters(const DagInfo& info) {
    std::vector<ParasiticCluster> out;
    if (info.NT < 2 || info.NT > 64) return out;
    std::unordered_map<u64, int> mask_count, top_node_of;
    mask_count.reserve(static_cast<size_t>(info.N) * 2 + 16);
    top_node_of.reserve(static_cast<size_t>(info.N) * 2 + 16);
    for (int u = info.n_sv; u < info.N; ++u) {
        u64 m = info.dep_mask64[u];
        if (m == 0ULL) continue;
        ++mask_count[m]; top_node_of[m] = u;
    }
    for (const auto& [cmask, sh_exact] : mask_count) {
        int k = popcount64(cmask);
        if (k < 2 || k > 4 || sh_exact < 3) continue;
        int freed = 0;
        for (const auto& [m, cnt] : mask_count) if ((m & ~cmask) == 0ULL) freed += cnt;
        if (freed < 5) continue;
        ParasiticCluster pc;
        pc.cmask = cmask; pc.k = k; pc.shared_exact = sh_exact; pc.freed_cluster = freed;
        pc.top_choke_u = top_node_of[cmask];
        pc.bloat_score = static_cast<double>(freed) / static_cast<double>(k);
        for (int tidx = 0; tidx < info.NT; ++tidx) {
            if ((cmask >> tidx) & 1ULL) {
                pc.member_tidxs.push_back(tidx);
                if (info.excl_cost[tidx] >= 2) ++pc.heavy_readers;
                if (info.excl_cost[tidx] > pc.max_member_excl) pc.max_member_excl = info.excl_cost[tidx];
            }
        }
        pc.high_parasitic = ((pc.bloat_score >= 5.5 || pc.shared_exact >= 5) && pc.heavy_readers >= 1);
        out.push_back(std::move(pc));
    }
    std::sort(out.begin(), out.end(), [](const ParasiticCluster& a, const ParasiticCluster& b) {
        if (a.high_parasitic != b.high_parasitic) return a.high_parasitic > b.high_parasitic;
        if (std::abs(a.bloat_score - b.bloat_score) > 1e-6) return a.bloat_score > b.bloat_score;
        if (a.shared_exact != b.shared_exact) return a.shared_exact > b.shared_exact;
        return a.freed_cluster > b.freed_cluster;
    });
    return out;
}

static std::vector<std::vector<DagNode>> detach_and_flip_target_cands(
    const Puzzle& p, const std::vector<DagNode>& dag, const DagInfo& info, int u,
    int max_readers, int slack, const std::unordered_map<i64, uint8_t>* bp_ptr,
    const R2SmallSnap* snap, DeepCongWorkspace& ws, FactorCache& fcache,
    const ArborOpts& opts, std::chrono::steady_clock::time_point deadline) {
    std::vector<std::vector<DagNode>> out_cands;
    if (u < info.n_sv || u >= info.N || !info.is_target_node[u]) return out_cands;
    std::vector<DagNode> d_base; std::vector<i64> missing;
    drop_nodes_and_prune(dag, info, {u}, d_base, missing);
    if (missing.size() < 2) return out_cands;
    const i64 u_val = static_cast<i64>(dag[u].val);
    std::vector<i64> readers; bool found_u = false;
    for (i64 mv : missing) { if (mv == u_val) found_u = true; else readers.push_back(mv); }
    if (!found_u || readers.empty() || static_cast<int>(readers.size()) > max_readers) return out_cands;
    const int freed = static_cast<int>(dag.size()) - static_cast<int>(d_base.size());
    if (freed < 5) return out_cands;
    const int max_new = freed + slack;

    ws.build_from_dag(p, d_base, nullptr, bp_ptr, nullptr, false);
    std::vector<DagNode> d_cur = d_base;
    int used = 0;
    std::vector<i64> rem_r = readers;
    while (!rem_r.empty()) {
        if (std::chrono::steady_clock::now() >= deadline) return out_cands;
        size_t best_i = 0; double best_est = 1e18;
        for (size_t i = 0; i < rem_r.size(); ++i) {
            double est = quick_target_est(rem_r[i], ws, p.value_limit);
            if (est < best_est) { best_est = est; best_i = i; }
        }
        i64 R_t = rem_r[best_i];
        rem_r.erase(rem_r.begin() + static_cast<ptrdiff_t>(best_i));
        if (ws.has_v(R_t)) continue;
        int r_bgt = std::min(max_new - used - static_cast<int>(rem_r.size()) - 1, 12);
        if (r_bgt < 1) return out_cands;
        auto rr = search_hybrid_full(R_t, ws, snap, p.value_limit, r_bgt, fcache, opts, deadline, false);
        if (!rr.found || used + rr.cost > max_new) return out_cands;
        if (!append_repair_to_dag(d_cur, rr.steps, p.value_limit)) return out_cands;
        used += rr.cost;
        for (const auto& st : rr.steps) ws.add_value_incremental(st.val, 2, 1);
    }
    if (ws.has_v(u_val)) {
        auto pr = prune_and_dedup_dag(p, d_cur);
        if (!pr.empty()) out_cands.push_back(std::move(pr));
        return out_cands;
    }
    int u_bgt = std::min(max_new - used, 12);
    if (u_bgt < 1 || std::chrono::steady_clock::now() >= deadline) return out_cands;
    auto rr_u = search_hybrid_full(u_val, ws, snap, p.value_limit, u_bgt, fcache, opts, deadline, true);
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

static std::vector<std::vector<DagNode>> ruin_parasitic_cluster_mode_a(
    const Puzzle& p, const std::vector<DagNode>& dag, const DagInfo& info, u64 cmask, int slack,
    const std::unordered_map<i64, uint8_t>* bp_ptr, const R2SmallSnap* snap,
    DeepCongWorkspace& ws, FactorCache& fcache, const ArborOpts& opts, FastRng& rng,
    std::chrono::steady_clock::time_point deadline) {
    std::vector<std::vector<DagNode>> best_dags;
    std::vector<int> drop_nodes;
    std::unordered_map<i64, int> target_excl;
    for (int tidx = 0; tidx < info.NT && tidx < 64; ++tidx) {
        if ((cmask >> tidx) & 1ULL) {
            if (info.tnode[tidx] >= info.n_sv) drop_nodes.push_back(info.tnode[tidx]);
            target_excl[info.targets[tidx]] = info.excl_cost[tidx];
        }
    }
    if (drop_nodes.size() < 2) return best_dags;
    std::vector<DagNode> d_base; std::vector<i64> missing;
    drop_nodes_and_prune(dag, info, drop_nodes, d_base, missing);
    if (missing.size() < 2 || missing.size() > 7) return best_dags;
    const int freed = static_cast<int>(dag.size()) - static_cast<int>(d_base.size());
    if (freed < 5) return best_dags;
    int max_new = freed + slack;

    struct CandDag { int sz = INF_INT; u64 h = 0; std::vector<DagNode> dag; };
    std::vector<CandDag> found_cands;

    for (int ord = 0; ord < 3 && std::chrono::steady_clock::now() < deadline; ++ord) {
        ws.build_from_dag(p, d_base, nullptr, bp_ptr, nullptr, false);
        std::vector<DagNode> d_cur = d_base;
        int used = 0; bool ok = true;
        std::vector<i64> seq = missing;
        if (ord == 1) {
            std::sort(seq.begin(), seq.end(), [&](i64 a, i64 b) {
                int ea = target_excl.count(a) ? target_excl[a] : 0;
                int eb = target_excl.count(b) ? target_excl[b] : 0;
                return (ea != eb) ? (ea > eb) : (a > b);
            });
        } else if (ord == 2) {
            for (size_t i = 0; i + 1 < seq.size(); ++i) {
                size_t j = static_cast<size_t>(rng.randint(static_cast<int>(i), static_cast<int>(seq.size()) - 1));
                std::swap(seq[i], seq[j]);
            }
        }
        if (ord == 0) {
            std::vector<i64> rem = seq;
            while (!rem.empty()) {
                if (std::chrono::steady_clock::now() >= deadline) { ok = false; break; }
                size_t bi = 0; double best_est = 1e18;
                for (size_t i = 0; i < rem.size(); ++i) {
                    double est = quick_target_est(rem[i], ws, p.value_limit);
                    if (est < best_est) { best_est = est; bi = i; }
                }
                i64 T = rem[bi]; rem.erase(rem.begin() + static_cast<ptrdiff_t>(bi));
                if (ws.has_v(T)) continue;
                int bgt = std::min(max_new - used - static_cast<int>(rem.size()), 12);
                if (bgt < 1) { ok = false; break; }
                auto rr = search_hybrid_full(T, ws, snap, p.value_limit, bgt, fcache, opts, deadline, rem.empty());
                if (!rr.found || used + rr.cost > max_new) { ok = false; break; }
                if (!append_repair_to_dag(d_cur, rr.steps, p.value_limit)) { ok = false; break; }
                used += rr.cost;
                for (const auto& st : rr.steps) ws.add_value_incremental(st.val, 2, 1);
            }
        } else {
            for (size_t idx = 0; idx < seq.size(); ++idx) {
                if (std::chrono::steady_clock::now() >= deadline) { ok = false; break; }
                i64 T = seq[idx];
                if (ws.has_v(T)) continue;
                int bgt = std::min(max_new - used - static_cast<int>(seq.size() - idx - 1), 12);
                if (bgt < 1) { ok = false; break; }
                auto rr = search_hybrid_full(T, ws, snap, p.value_limit, bgt, fcache, opts, deadline, false);
                if (!rr.found || used + rr.cost > max_new) { ok = false; break; }
                if (!append_repair_to_dag(d_cur, rr.steps, p.value_limit)) { ok = false; break; }
                used += rr.cost;
                for (const auto& st : rr.steps) ws.add_value_incremental(st.val, 2, 1);
            }
        }
        if (ok) {
            auto pr = prune_and_dedup_dag(p, d_cur);
            if (!pr.empty() && static_cast<int>(pr.size()) <= static_cast<int>(d_base.size()) + max_new) {
                int sz = static_cast<int>(pr.size()); u64 h = hash_dag_vals(pr);
                bool dup = false;
                for (const auto& fc : found_cands) if (fc.sz == sz && fc.h == h) { dup = true; break; }
                if (!dup) {
                    found_cands.push_back(CandDag{sz, h, std::move(pr)});
                    max_new = std::min(max_new, sz - static_cast<int>(d_base.size()) + 1);
                }
            }
        }
    }
    std::sort(found_cands.begin(), found_cands.end(), [](const CandDag& a, const CandDag& b) {
        return (a.sz != b.sz) ? (a.sz < b.sz) : (a.h < b.h);
    });
    for (size_t i = 0; i < std::min<size_t>(found_cands.size(), 2); ++i) best_dags.push_back(std::move(found_cands[i].dag));
    return best_dags;
}

static std::vector<std::vector<DagNode>> ruin_parasitic_cluster_mode_b(
    const Puzzle& p, const std::vector<DagNode>& dag, const DagInfo& info, const ParasiticCluster& pc,
    int slack, const std::unordered_map<i64, uint8_t>* bp_ptr, const R2SmallSnap* snap,
    DeepCongWorkspace& ws, FactorCache& fcache, const ArborOpts& opts,
    std::chrono::steady_clock::time_point deadline) {
    std::vector<std::vector<DagNode>> best_dags;
    if (pc.k < 2 || pc.k > 3 || pc.member_tidxs.size() != static_cast<size_t>(pc.k)) return best_dags;
    const u64 cmask = pc.cmask;
    std::vector<int> all_drop;
    for (int tidx : pc.member_tidxs) if (info.tnode[tidx] >= info.n_sv) all_drop.push_back(info.tnode[tidx]);
    std::vector<DagNode> d_base; std::vector<i64> missing_all;
    drop_nodes_and_prune(dag, info, all_drop, d_base, missing_all);
    if (static_cast<int>(missing_all.size()) != pc.k) return best_dags;
    const int freed_total = static_cast<int>(dag.size()) - static_cast<int>(d_base.size());
    if (freed_total < 6) return best_dags;
    const int max_total_new = freed_total + slack;

    std::vector<int> host_order = pc.member_tidxs;
    std::sort(host_order.begin(), host_order.end(), [&](int a, int b) {
        return (info.excl_cost[a] != info.excl_cost[b]) ? (info.excl_cost[a] > info.excl_cost[b]) : (info.targets[a] > info.targets[b]);
    });
    std::unordered_set<i64> forbid_choke;
    for (int w = info.n_sv; w < info.N; ++w) {
        u64 dm = info.dep_mask64[w];
        if (dm != 0ULL && (dm & ~cmask) == 0ULL) forbid_choke.insert(static_cast<i64>(dag[w].val));
    }

    struct CandDag { int sz = INF_INT; u64 h = 0; std::vector<DagNode> dag; };
    std::vector<CandDag> found_cands;
    for (size_t hi = 0; hi < std::min<size_t>(host_order.size(), 2) && std::chrono::steady_clock::now() < deadline; ++hi) {
        const int host_tidx = host_order[hi];
        const i64 host_val = info.targets[host_tidx];
        std::vector<i64> para_vals;
        for (int tidx : pc.member_tidxs) if (tidx != host_tidx) para_vals.push_back(info.targets[tidx]);
        if (para_vals.empty()) continue;

        ws.build_from_dag(p, d_base, nullptr, bp_ptr, &forbid_choke, false);
        std::vector<DagNode> d_cur = d_base;
        int used = 0; bool ok = true;
        for (i64 Tp : para_vals) {
            if (ws.has_v(Tp)) continue;
            int bgt = std::min(max_total_new - used - 1, 12);
            if (bgt < 1) { ok = false; break; }
            auto rr_p = search_hybrid_full(Tp, ws, snap, p.value_limit, bgt, fcache, opts, deadline, false);
            if (!rr_p.found || used + rr_p.cost > max_total_new) { ok = false; break; }
            if (!append_repair_to_dag(d_cur, rr_p.steps, p.value_limit)) { ok = false; break; }
            used += rr_p.cost;
            for (const auto& st : rr_p.steps) ws.add_value_incremental(st.val, 2, 1);
        }
        if (!ok) continue;
        if (ws.has_v(host_val)) {
            auto pr = prune_and_dedup_dag(p, d_cur);
            if (!pr.empty() && static_cast<int>(pr.size()) <= static_cast<int>(d_base.size()) + max_total_new)
                found_cands.push_back(CandDag{static_cast<int>(pr.size()), hash_dag_vals(pr), std::move(pr)});
            continue;
        }
        int rem_h = std::min(max_total_new - used, 12);
        if (rem_h < 1 || std::chrono::steady_clock::now() >= deadline) continue;
        auto rr_h = search_hybrid_full(host_val, ws, snap, p.value_limit, rem_h, fcache, opts, deadline, true);
        if (!rr_h.found || used + rr_h.cost > max_total_new) continue;
        for (size_t hk = 0; hk < std::min<size_t>(rr_h.top_k.size(), 2); ++hk) {
            if (used + rr_h.top_k[hk].cost > max_total_new) continue;
            std::vector<DagNode> d_full = d_cur;
            if (!append_repair_to_dag(d_full, rr_h.top_k[hk].steps, p.value_limit)) continue;
            auto pr = prune_and_dedup_dag(p, d_full);
            if (!pr.empty() && static_cast<int>(pr.size()) <= static_cast<int>(d_base.size()) + max_total_new) {
                int sz = static_cast<int>(pr.size()); u64 h = hash_dag_vals(pr);
                bool dup = false;
                for (const auto& fc : found_cands) if (fc.sz == sz && fc.h == h) { dup = true; break; }
                if (!dup) found_cands.push_back(CandDag{sz, h, std::move(pr)});
            }
        }
    }
    std::sort(found_cands.begin(), found_cands.end(), [](const CandDag& a, const CandDag& b) {
        return (a.sz != b.sz) ? (a.sz < b.sz) : (a.h < b.h);
    });
    for (size_t i = 0; i < std::min<size_t>(found_cands.size(), 2); ++i) best_dags.push_back(std::move(found_cands[i].dag));
    return best_dags;
}

// ============================================================================
// 7. Structure Analysis: GCD-of-GCDs, Smooth Factors, Minimal Divisor-DP
//    Synthesizer & Unified Target Builders (Fast & Full+Fallback)
// ============================================================================

static std::vector<RepairStep> synthesize_value_minimal(
    i64 val, const DeepCongWorkspace& ws, const BootstrapCatalog& boot,
    FactorCache& fcache, bool allow_shift_c = true) {

    const i64 vl = ws.vl;
    if (val < 1 || val > vl || ws.has_v(val)) return {};

    int best_c = INF_INT;
    std::vector<RepairStep> best_steps;

    auto try_raw = [&](const std::vector<RepairStep>& raw) {
        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(ws, val, vl, raw, clean);
        if (c < best_c) { best_c = c; best_steps = std::move(clean); }
    };

    {
        uint32_t pk = 0;
        if (ws.find_r1(val, pk)) {
            std::vector<RepairStep> tmp; emit_r1_step(ws, pk, val, tmp);
            try_raw(tmp);
            if (best_c <= 1) return best_steps;
        }
        TwoOpHit h2 = check_2op_on_ws(val, ws, vl);
        if (h2.found) {
            std::vector<RepairStep> tmp; emit_2op_steps(ws, val, h2, tmp);
            try_raw(tmp);
            if (best_c <= 2) return best_steps;
        }
    }
    if (boot.has(val)) {
        std::vector<RepairStep> tmp;
        if (boot.extract_recipe(val, tmp)) {
            try_raw(tmp);
            if (best_c <= 2) return best_steps;
        }
    }

    auto synth_exact_mul = [&](i64 X, std::vector<RepairStep>& out_raw) -> int {
        out_raw.clear();
        if (X < 1 || X > vl) return INF_INT;
        if (ws.has_v(X)) return 0;
        {
            uint32_t pk = 0;
            if (ws.find_r1(X, pk)) { emit_r1_step(ws, pk, X, out_raw); return 1; }
            std::vector<RepairStep> tmp, cl;
            if (boot.has(X) && boot.extract_recipe(X, tmp)) {
                int c = finalize_and_verify_chain(ws, X, vl, tmp, cl);
                if (c <= 2) { out_raw = std::move(cl); return c; }
            }
        }
        const auto& ent = fcache.factor_entry(static_cast<u64>(X), 1000, true);
        if (ent.factors.empty()) return INF_INT;

        std::vector<std::pair<u64, int>> pps;
        for (u64 pr : ent.factors) {
            if (!pps.empty() && pps.back().first == pr) ++pps.back().second;
            else pps.push_back({pr, 1});
        }
        u64 n_divs = 1;
        for (auto& pp : pps) n_divs = std::min<u64>(10000ULL, n_divs * static_cast<u64>(pp.second + 1));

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
            std::vector<int> dp(D, INF_INT), pa(D, -1), pb(D, -1);
            std::vector<std::vector<RepairStep>> atom_steps(D);

            for (size_t i = 0; i < D; ++i) {
                i64 dv = divs[i];
                if (dv == 1) continue;
                if (ws.has_v(dv)) { dp[i] = 0; continue; }
                uint32_t pk = 0;
                if (ws.find_r1(dv, pk)) {
                    std::vector<RepairStep> tmp; emit_r1_step(ws, pk, dv, tmp);
                    dp[i] = 1; atom_steps[i] = std::move(tmp); continue;
                }
                if (boot.has(dv)) {
                    std::vector<RepairStep> tmp, cl;
                    if (boot.extract_recipe(dv, tmp)) {
                        int c = finalize_and_verify_chain(ws, dv, vl, tmp, cl);
                        if (c < dp[i]) { dp[i] = c; atom_steps[i] = std::move(cl); }
                    }
                }
                if (dp[i] > 2) {
                    TwoOpHit h2 = check_2op_on_ws(dv, ws, vl);
                    if (h2.found) {
                        std::vector<RepairStep> tmp, cl; emit_2op_steps(ws, dv, h2, tmp);
                        int c = finalize_and_verify_chain(ws, dv, vl, tmp, cl);
                        if (c < dp[i]) { dp[i] = c; atom_steps[i] = std::move(cl); }
                    }
                }
            }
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
                    auto it = div_idx.find(dv / dj);
                    if (it == div_idx.end()) continue;
                    size_t k = it->second;
                    if (dp[k] >= INF_INT) continue;
                    int cand_c = (j == k) ? (dp[j] + 1) : (dp[j] + dp[k] + 1);
                    if (cand_c < dp[i]) { dp[i] = cand_c; pa[i] = static_cast<int>(j); pb[i] = static_cast<int>(k); }
                }
            }

            if (dp[D - 1] < INF_INT) {
                std::vector<uint8_t> emitted(D, 0);
                std::function<void(size_t)> emit_dp = [&](size_t idx) {
                    if (emitted[idx] || divs[idx] == 1) return;
                    emitted[idx] = 1;
                    if (pa[idx] < 0) out_raw.insert(out_raw.end(), atom_steps[idx].begin(), atom_steps[idx].end());
                    else {
                        size_t ia = static_cast<size_t>(pa[idx]), ib = static_cast<size_t>(pb[idx]);
                        emit_dp(ia);
                        if (ib != ia) emit_dp(ib);
                        out_raw.push_back(RepairStep{divs[idx], divs[ia], divs[ib], OP_MUL});
                    }
                };
                emit_dp(D - 1);
                std::vector<RepairStep> cl;
                int tc = finalize_and_verify_chain(ws, X, vl, out_raw, cl);
                if (tc < INF_INT) { out_raw = std::move(cl); return tc; }
            }
        }
        // Peel existing divisors from ws + build smooth prime factors
        if (ent.complete && ent.factors.size() >= 2) {
            bool all_small = true;
            for (u64 f : ent.factors) if (f >= 1000000ULL) { all_small = false; break; }
            if (all_small) {
                i64 rem = X;
                std::vector<i64> pieces;
                std::vector<i64> cand_d;
                for (i64 v : ws.avail_vals) if (v >= 2 && v < rem && (rem % v) == 0) cand_d.push_back(v);
                std::sort(cand_d.begin(), cand_d.end(), std::greater<>());
                for (i64 d : cand_d) while (rem > 1 && (rem % d) == 0) { pieces.push_back(d); rem /= d; }
                if (rem > 1) {
                    const auto& rf = fcache.factor(static_cast<u64>(rem), 800, true);
                    for (u64 f : rf) pieces.push_back(static_cast<i64>(f));
                }
                std::vector<RepairStep> raw;
                bool ok = true;
                std::unordered_map<i64, int> mult;
                for (i64 f : pieces) ++mult[f];
                std::vector<i64> built_parts;
                for (const auto& [f, cnt] : mult) {
                    if (!build_small_or_horner_chain(f, ws, boot, vl, raw)) { ok = false; break; }
                    i64 base = f, acc = 0; int e = cnt;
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
                    for (size_t i = 1; i < built_parts.size(); ++i) {
                        i64 nxt = 0;
                        if (!eval_op_safe(OP_MUL, cur, built_parts[i], vl, nxt)) { ok = false; break; }
                        raw.push_back(RepairStep{nxt, cur, built_parts[i], OP_MUL});
                        cur = nxt;
                    }
                    if (ok && cur == X) {
                        std::vector<RepairStep> cl;
                        int tc = finalize_and_verify_chain(ws, X, vl, raw, cl);
                        if (tc < INF_INT) { out_raw = std::move(cl); return tc; }
                    }
                }
            }
        }
        return INF_INT;
    };

    {
        std::vector<RepairStep> tmp;
        int c = synth_exact_mul(val, tmp);
        if (c < best_c) { best_c = c; best_steps = std::move(tmp); }
    }

    if (allow_shift_c && best_c > 4 && val > 64) {
        std::vector<i64> shifts;
        for (i64 v : ws.v_sorted) { if (v >= 1 && v <= 64) shifts.push_back(v); else if (v > 64) break; }
        for (i64 c = 1; c <= 24 && shifts.size() < 20; ++c)
            if (boot.has(c) && boot.cost_est(c) <= 2 && !ws.has_v(c)) shifts.push_back(c);
        std::sort(shifts.begin(), shifts.end());
        shifts.erase(std::unique(shifts.begin(), shifts.end()), shifts.end());
        for (i64 c : shifts) {
            for (int sgn : {-1, 1}) {
                i128 y128 = static_cast<i128>(val) + sgn * c;
                if (y128 < 2 || y128 > vl) continue;
                i64 Y = static_cast<i64>(y128);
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
    return (best_c < INF_INT) ? best_steps : std::vector<RepairStep>{};
}

struct GcdTrunk {
    i64 val = 0;
    int exact_cov = 0, near_cov = 0, total_cov = 0, synth_cost = INF_INT;
    double score = 0.0;
    std::vector<int> covered_tidx;
    std::vector<RepairStep> sv_steps;
};

struct AnchorEdge {
    int from = -1, to = -1;
    uint8_t kind = 0;  // 0: add/sub, 1: q*Ti +- e, 2: Ti / q, 3: CF rational (p*Ti +- e)/q
    i64 p = 1, q = 1, e = 0;
    double est_cost = 1e9;
};

struct TargetStructure {
    std::vector<i64> targets;               // unique non-sv targets
    std::unordered_map<i64, int> val_to_idx;
    std::vector<uint8_t> is_smooth;
    std::vector<double> smooth_est;
    std::vector<GcdTrunk> trunks;
    std::vector<i64> recurring_atoms;
    std::vector<int> near_mul_deg;
    std::vector<std::pair<int, int>> near_mul_pairs;
    std::vector<std::vector<AnchorEdge>> in_edges;
    std::vector<std::vector<AnchorEdge>> out_edges;
};

static TargetStructure analyze_target_structure(const Puzzle& p, const BootstrapCatalog& boot,
                                                DeepCongWorkspace& sv_ws, FactorCache& fcache) {
    TargetStructure ts;
    const i64 vl = p.value_limit;
    {
        std::unordered_set<i64> sv_s(p.starting_values.begin(), p.starting_values.end());
        for (i64 t : p.targets) if (!sv_s.count(t)) ts.targets.push_back(t);
        std::sort(ts.targets.begin(), ts.targets.end());
        ts.targets.erase(std::unique(ts.targets.begin(), ts.targets.end()), ts.targets.end());
    }
    const int NT = static_cast<int>(ts.targets.size());
    ts.is_smooth.assign(static_cast<size_t>(NT), 0);
    ts.smooth_est.assign(static_cast<size_t>(NT), 1e9);
    ts.near_mul_deg.assign(static_cast<size_t>(NT), 0);
    ts.in_edges.resize(static_cast<size_t>(NT));
    ts.out_edges.resize(static_cast<size_t>(NT));
    for (int i = 0; i < NT; ++i) ts.val_to_idx[ts.targets[static_cast<size_t>(i)]] = i;
    if (NT == 0) return ts;

    auto est_sm_c = [&](i64 v) -> double {
        if (v <= 0) return 0.0;
        if (v <= BootstrapCatalog::MAX_VAL && boot.has(v)) return static_cast<double>(boot.cost_est(v));
        return std::max(2.0, static_cast<double>(bitlen64(v)) / 4.2);
    };

    // 1. Factor targets & count recurring smooth atoms
    std::unordered_map<i64, int> atom_freq;
    atom_freq.reserve(512);
    for (int i = 0; i < NT; ++i) {
        const auto& ent = fcache.factor_entry(static_cast<u64>(ts.targets[i]), 900, true);
        bool sm = ent.complete && !ent.factors.empty();
        if (sm) for (u64 f : ent.factors) if (f >= 1000000ULL) { sm = false; break; }
        if (sm) {
            ts.is_smooth[i] = 1;
            double sc = 0.0; u64 prev = 0;
            for (u64 f : ent.factors) {
                if (f != prev) {
                    sc += (f <= BootstrapCatalog::MAX_VAL && boot.has(static_cast<i64>(f)))
                              ? static_cast<double>(boot.cost_est(static_cast<i64>(f)))
                              : std::max(2.0, static_cast<double>(bitlen64(static_cast<i64>(f))) / 4.2);
                    prev = f;
                }
                sc += 0.9;
            }
            ts.smooth_est[i] = std::max(1.0, sc - 0.9);
        }
        std::vector<u64> uniq_a;
        for (size_t k = 0; k < ent.factors.size(); ++k) {
            u64 pr = ent.factors[k];
            if (pr >= 5ULL && pr <= static_cast<u64>(vl)) uniq_a.push_back(pr);
            if (k + 1 < ent.factors.size() && ent.factors[k + 1] == pr) {
                u128 p2 = static_cast<u128>(pr) * pr;
                if (p2 >= 25ULL && p2 <= 1000000ULL && p2 <= static_cast<u128>(vl)) uniq_a.push_back(static_cast<u64>(p2));
            }
        }
        std::sort(uniq_a.begin(), uniq_a.end());
        uniq_a.erase(std::unique(uniq_a.begin(), uniq_a.end()), uniq_a.end());
        for (u64 a : uniq_a) ++atom_freq[static_cast<i64>(a)];
    }
    std::vector<std::pair<double, i64>> atoms_sc;
    for (const auto& [val, fr] : atom_freq) {
        if (fr >= 3 && val >= 5 && val <= 1000000LL) {
            atoms_sc.push_back({static_cast<double>(bitlen64(val)) * (fr - 1), val});
        }
    }
    std::sort(atoms_sc.begin(), atoms_sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (size_t i = 0; i < std::min<size_t>(atoms_sc.size(), 12); ++i) ts.recurring_atoms.push_back(atoms_sc[i].second);

    // 2. Near-multiple, additive, exact-div & CF rational anchor edges
    static constexpr i64 MAX_NM_E = (1LL << 20);
    auto add_edge = [&](const AnchorEdge& ed) {
        ts.out_edges[static_cast<size_t>(ed.from)].push_back(ed);
        ts.in_edges[static_cast<size_t>(ed.to)].push_back(ed);
    };
    for (int i = 0; i < NT; ++i) {
        i64 Ti = ts.targets[static_cast<size_t>(i)];
        for (int j = 0; j < NT; ++j) {
            if (i == j) continue;
            i64 Tj = ts.targets[static_cast<size_t>(j)];
            i64 diff = (Tj > Ti) ? (Tj - Ti) : (Ti - Tj);
            if (diff <= MAX_NM_E) {
                add_edge(AnchorEdge{i, j, 0, 1, 1, Tj - Ti, 1.0 + est_sm_c(diff)});
            }
            if (Ti < Tj) {
                i64 q = (Tj + Ti / 2) / Ti;
                if (q >= 2 && q <= 4096 && static_cast<i128>(q) * Ti <= vl) {
                    i64 e = Tj - q * Ti;
                    if (std::abs(e) <= MAX_NM_E) {
                        ++ts.near_mul_deg[i]; ++ts.near_mul_deg[j];
                        ts.near_mul_pairs.push_back({i, j});
                        double ec = 1.0 + est_sm_c(q) + (e == 0 ? 0.0 : (1.0 + est_sm_c(std::abs(e))));
                        add_edge(AnchorEdge{i, j, 1, q, 1, e, ec});
                    }
                }
            } else if (Ti > Tj && (Ti % Tj) == 0) {
                i64 q = Ti / Tj;
                if (q >= 2 && q <= 4096) add_edge(AnchorEdge{i, j, 2, 1, q, 0, 1.0 + est_sm_c(q)});
            }
            if (Ti >= 32 && Tj >= 32) {
                i64 a = Tj, b = Ti, p0 = 0, p1 = 1, q0 = 1, q1 = 0;
                for (int step = 0; step < 12 && b > 0; ++step) {
                    i64 quot = a / b, rem = a % b; a = b; b = rem;
                    i64 pn = quot * p1 + p0, qn = quot * q1 + q0;
                    if (pn > 32 || qn > 32) break;
                    p0 = p1; p1 = pn; q0 = q1; q1 = qn;
                    if (p1 >= 2 && q1 >= 2 && fast_gcd(p1, q1) == 1) {
                        i128 lhs = static_cast<i128>(q1) * Tj, rhs = static_cast<i128>(p1) * Ti;
                        i128 ed = lhs - rhs, ae = (ed >= 0) ? ed : -ed;
                        if (ae <= MAX_NM_E) {
                            bool ok_ord = (rhs <= vl && lhs <= vl) || ((Ti % q1) == 0 && (static_cast<i128>(Ti / q1) * p1) <= vl);
                            if (ok_ord) {
                                double ec = 2.0 + est_sm_c(p1) + est_sm_c(q1) + (ae == 0 ? 0.0 : (1.0 + est_sm_c(static_cast<i64>(ae))));
                                add_edge(AnchorEdge{i, j, 3, p1, q1, static_cast<i64>(ed), ec});
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. L1 / L2 / L3 GCD-of-GCDs + Diff-GCDs
    std::unordered_set<i64> cand_set;
    cand_set.reserve(512);
    std::vector<std::pair<double, i64>> lvl1;
    std::unordered_set<i64> lvl1_seen;
    for (int i = 0; i < NT; ++i) {
        for (int j = i + 1; j < NT; ++j) {
            i64 g = fast_gcd(ts.targets[i], ts.targets[j]);
            if (g >= 64 && lvl1_seen.insert(g).second) {
                int cov = 0;
                for (int k = 0; k < NT; ++k) if (ts.targets[k] % g == 0) ++cov;
                lvl1.push_back({static_cast<double>(bitlen64(g)) * cov, g});
                cand_set.insert(g);
            }
        }
    }
    std::sort(lvl1.begin(), lvl1.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (lvl1.size() > 64) lvl1.resize(64);

    std::vector<i64> lvl2_new;
    for (size_t a = 0; a < lvl1.size(); ++a) {
        for (size_t b = a + 1; b < lvl1.size(); ++b) {
            i64 gg = fast_gcd(lvl1[a].second, lvl1[b].second);
            if (gg >= 32 && cand_set.insert(gg).second) lvl2_new.push_back(gg);
        }
    }
    if (!lvl2_new.empty()) {
        std::sort(lvl2_new.begin(), lvl2_new.end(), std::greater<i64>());
        if (lvl2_new.size() > 32) lvl2_new.resize(32);
        for (size_t a = 0; a < lvl2_new.size(); ++a) {
            for (size_t b = a + 1; b < lvl2_new.size(); ++b) {
                i64 ggg = fast_gcd(lvl2_new[a], lvl2_new[b]);
                if (ggg >= 32) cand_set.insert(ggg);
            }
            for (size_t b = 0; b < std::min<size_t>(lvl1.size(), 24); ++b) {
                i64 ggg = fast_gcd(lvl2_new[a], lvl1[b].second);
                if (ggg >= 32) cand_set.insert(ggg);
            }
        }
    }
    const int dlim = std::min(NT, 28);
    for (int i = 0; i < dlim; ++i) {
        for (int j = i + 1; j < dlim; ++j) {
            i64 d1 = std::abs(ts.targets[j] - ts.targets[i]);
            if (d1 < 64) continue;
            for (int k = j + 1; k < dlim; ++k) {
                i64 d2 = std::abs(ts.targets[k] - ts.targets[i]);
                i64 g = fast_gcd(d1, d2);
                if (g >= 64 && g <= vl) cand_set.insert(g);
            }
        }
    }

    std::vector<DagNode> sv_dag;
    for (i64 s : p.starting_values) sv_dag.push_back(DagNode{static_cast<u64>(s), 0, 0, OP_INPUT});
    sv_ws.build_from_dag(p, sv_dag);

    std::vector<GcdTrunk> raw_trunks;
    for (i64 G : cand_set) {
        if (G < 64 || G > vl || bitlen64(G) < 7) continue;
        GcdTrunk tr; tr.val = G;
        for (int k = 0; k < NT; ++k) {
            i64 Tk = ts.targets[k];
            if (Tk % G == 0) { ++tr.exact_cov; tr.covered_tidx.push_back(k); }
            else if (G >= 128 && Tk > G) {
                i64 q = (Tk + G / 2) / G, rem = std::abs(Tk - q * G);
                if (q >= 1 && rem <= 65536 && (q <= 4096 || (rem <= 2048 && q <= 1000000))) {
                    ++tr.near_cov; tr.covered_tidx.push_back(k);
                }
            }
        }
        tr.total_cov = tr.exact_cov + tr.near_cov;
        if (tr.total_cov < 3) continue;
        auto steps = synthesize_value_minimal(G, sv_ws, boot, fcache, false);
        if (steps.empty() && !sv_ws.has_v(G)) continue;
        tr.synth_cost = static_cast<int>(steps.size());
        if (tr.synth_cost > 14) continue;
        tr.sv_steps = std::move(steps);
        tr.score = (tr.exact_cov * static_cast<double>(bitlen64(G)) +
                    0.6 * tr.near_cov * static_cast<double>(bitlen64(G))) - 4.0 * tr.synth_cost;
        if (tr.score > 10.0) raw_trunks.push_back(std::move(tr));
    }
    std::sort(raw_trunks.begin(), raw_trunks.end(), [](const GcdTrunk& a, const GcdTrunk& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.exact_cov != b.exact_cov) return a.exact_cov > b.exact_cov;
        return a.synth_cost < b.synth_cost;
    });
    for (auto& tr : raw_trunks) {
        bool dup = false;
        for (const auto& kept : ts.trunks) {
            if (kept.covered_tidx == tr.covered_tidx && (kept.val % tr.val != 0) && (tr.val % kept.val != 0)) {
                dup = true; break;
            }
        }
        if (!dup) {
            ts.trunks.push_back(std::move(tr));
            if (ts.trunks.size() >= 6) break;
        }
    }
    return ts;
}

// g-indexed Multi-Op Backward Beam for cold-start / early targets (drops 26-op Horner -> 10..14 ops!)
static std::vector<RepairStep> compact_backward_beam(
    i64 T, const DeepCongWorkspace& ws, const R2SmallSnap* r2_snap, const R2FastSnap* r2_fast,
    const BootstrapCatalog& boot, i64 vl, int max_budget, int layer_w,
    std::chrono::steady_clock::time_point deadline) {

    if (T < 1 || T > vl || max_budget <= 0 || ws.has_v(T)) return {};

    struct BNode {
        i64 x = 0;
        int g = 0, h = 0, parent = -1;
        uint8_t n_st = 0;
        RepairStep st[4];
    };
    const int max_g = std::min(max_budget, 20);
    std::vector<BNode> nodes;
    nodes.reserve(2048);
    nodes.push_back(BNode{T, 0, bitlen64(T), -1, 0, {}});

    std::vector<std::vector<int>> layers(static_cast<size_t>(max_g + 1));
    layers[0].push_back(0);
    std::unordered_map<i64, int> best_g;
    best_g.reserve(2048);
    best_g[T] = 0;

    std::vector<RepairStep> best_chain;
    int best_cost = max_budget + 1;

    auto reconstruct = [&](int nid, const std::vector<RepairStep>& leaf_steps) {
        std::vector<RepairStep> raw = leaf_steps;
        int cur = nid;
        while (cur >= 0) {
            for (uint8_t k = 0; k < nodes[static_cast<size_t>(cur)].n_st; ++k)
                raw.push_back(nodes[static_cast<size_t>(cur)].st[k]);
            cur = nodes[static_cast<size_t>(cur)].parent;
        }
        std::vector<RepairStep> clean;
        int c = finalize_and_verify_chain(ws, T, vl, raw, clean);
        if (c < best_cost) { best_cost = c; best_chain = std::move(clean); }
    };

    std::vector<i64> divs;
    divs.reserve(ws.v_sorted.size());
    for (i64 v : ws.v_sorted) if (v >= 2 && v < T) divs.push_back(v);

    ws.ensure_sorted(60000);
    std::vector<std::pair<i64, uint32_t>> r1_divs;
    r1_divs.reserve(36);
    if (!ws.r1_sorted.empty()) {
        std::array<int, 40> bcnt{};
        const size_t rsz = ws.r1_sorted.size();
        const size_t stride = std::max<size_t>(1, rsz / 140);
        for (size_t i = rsz; i > 0 && r1_divs.size() < 32; ) {
            i = (i > stride) ? (i - stride) : 0;
            i64 rv = ws.r1_sorted[i];
            if (rv < 3 || rv >= T || rv > (1LL << 36)) { if (i == 0) break; continue; }
            int bl = bitlen64(rv);
            if (bl < 40 && bcnt[bl] >= 2) { if (i == 0) break; continue; }
            uint32_t pk = 0;
            if (ws.find_r1(rv, pk)) { if (bl < 40) ++bcnt[bl]; r1_divs.push_back({rv, pk}); }
            if (i == 0) break;
        }
    }
    const bool small_v = (ws.avail_vals.size() <= 48);

    for (int g = 0; g < max_g && g < best_cost; ++g) {
        if (std::chrono::steady_clock::now() >= deadline) break;
        auto& layer = layers[static_cast<size_t>(g)];
        if (layer.empty()) continue;
        if (static_cast<int>(layer.size()) > layer_w) {
            std::sort(layer.begin(), layer.end(), [&](int a, int b) {
                return nodes[static_cast<size_t>(a)].h < nodes[static_cast<size_t>(b)].h;
            });
            layer.resize(static_cast<size_t>(layer_w));
        }

        for (int nid : layer) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            const BNode cur = nodes[static_cast<size_t>(nid)];
            if (cur.g >= best_cost) continue;
            const i64 x = cur.x;

            if (ws.has_v(x)) { reconstruct(nid, {}); continue; }
            uint32_t pk = 0;
            if (cur.g + 1 < best_cost && ws.find_r1(x, pk)) {
                std::vector<RepairStep> lf; emit_r1_step(ws, pk, x, lf);
                reconstruct(nid, lf); continue;
            }
            if (cur.g + 2 < best_cost) {
                if (r2_snap && x <= R2SmallSnap::MAX_R2_VAL) {
                    std::vector<RepairStep> lf;
                    if (emit_r2_small_checked(ws, r2_snap, x, vl, lf)) reconstruct(nid, lf);
                } else if (r2_fast && x <= r2_fast->hi) {
                    std::vector<RepairStep> lf;
                    if (emit_r2_fast_checked(ws, r2_fast, x, vl, lf)) reconstruct(nid, lf);
                }
                if (cur.g + 2 < best_cost) {
                    TwoOpHit h2 = check_2op_on_ws(x, ws, vl);
                    if (h2.found) { std::vector<RepairStep> lf; emit_2op_steps(ws, x, h2, lf); reconstruct(nid, lf); }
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
                BNode bn; bn.x = nx; bn.g = ng; bn.h = bitlen64(nx) * 10 + ng * 48;
                bn.parent = nid; bn.n_st = nst;
                for (uint8_t k = 0; k < nst; ++k) bn.st[k] = arr[k];
                int cid = static_cast<int>(nodes.size());
                nodes.push_back(bn);
                layers[static_cast<size_t>(ng)].push_back(cid);
            };

            if ((x & 1LL) == 0) {
                RepairStep st[1] = {RepairStep{x, x / 2, x / 2, OP_ADD}};
                push_child(x / 2, 1, st, 1);
            } else if (ws.has_v(1)) {
                if (x > 2) {
                    RepairStep st[2] = {RepairStep{x - 1, (x - 1) / 2, (x - 1) / 2, OP_ADD}, RepairStep{x, x - 1, 1, OP_ADD}};
                    push_child((x - 1) / 2, 2, st, 2);
                }
                if (x + 1 <= vl) {
                    RepairStep st[2] = {RepairStep{x + 1, (x + 1) / 2, (x + 1) / 2, OP_ADD}, RepairStep{x, x + 1, 1, OP_SUB}};
                    push_child((x + 1) / 2, 2, st, 2);
                }
            }
            i64 sq = exact_isqrt(x);
            if (sq >= 2) {
                i64 sq2 = sq * sq;
                if (sq2 == x) { RepairStep st[1] = {RepairStep{x, sq, sq, OP_MUL}}; push_child(sq, 1, st, 1); }
                else {
                    i64 rem = x - sq2; uint32_t rpk = 0;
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
                        i64 s1 = static_cast<i64>(sqp1), rem2 = s1 - x;
                        if (ws.has_v(rem2)) {
                            RepairStep st[2] = {RepairStep{s1, sq + 1, sq + 1, OP_MUL}, RepairStep{x, s1, rem2, OP_SUB}};
                            push_child(sq + 1, 2, st, 2);
                        } else if (ws.find_r1(rem2, rpk)) {
                            uint16_t u1, u2; uint8_t op1; unpack_r1(rpk, u1, u2, op1);
                            RepairStep st[3] = {RepairStep{rem2, ws.avail_vals[u1], ws.avail_vals[u2], op1},
                                                RepairStep{s1, sq + 1, sq + 1, OP_MUL}, RepairStep{x, s1, rem2, OP_SUB}};
                            push_child(sq + 1, 3, st, 3);
                        }
                    }
                }
            }
            for (i64 d : divs) {
                if (d >= x) break;
                i64 r = x % d;
                if (r == 0) { RepairStep st[1] = {RepairStep{x, x / d, d, OP_MUL}}; push_child(x / d, 1, st, 1); }
                else {
                    i64 q = x / d; uint32_t rpk = 0;
                    if (q >= 1) {
                        i64 P = q * d;
                        if (ws.has_v(r)) { RepairStep st[2] = {RepairStep{P, q, d, OP_MUL}, RepairStep{x, P, r, OP_ADD}}; push_child(q, 2, st, 2); }
                        else if (cur.g + 3 < best_cost && ws.find_r1(r, rpk)) {
                            uint16_t u1, u2; uint8_t op1; unpack_r1(rpk, u1, u2, op1);
                            RepairStep st[3] = {RepairStep{r, ws.avail_vals[u1], ws.avail_vals[u2], op1},
                                                RepairStep{P, q, d, OP_MUL}, RepairStep{x, P, r, OP_ADD}};
                            push_child(q, 3, st, 3);
                        }
                    }
                    i64 dr = d - r;
                    if (static_cast<i128>(x) + dr <= vl) {
                        i64 P = x + dr, qp = P / d;
                        if (ws.has_v(dr)) { RepairStep st[2] = {RepairStep{P, qp, d, OP_MUL}, RepairStep{x, P, dr, OP_SUB}}; push_child(qp, 2, st, 2); }
                        else if (cur.g + 3 < best_cost && ws.find_r1(dr, rpk)) {
                            uint16_t u1, u2; uint8_t op1; unpack_r1(rpk, u1, u2, op1);
                            RepairStep st[3] = {RepairStep{dr, ws.avail_vals[u1], ws.avail_vals[u2], op1},
                                                RepairStep{P, qp, d, OP_MUL}, RepairStep{x, P, dr, OP_SUB}};
                            push_child(qp, 3, st, 3);
                        }
                    }
                }
            }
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
                        i64 q = x / M; uint32_t rpk = 0;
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
                            i64 P = x + dr, qp = P / M;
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
            if (!ws.v_sorted.empty()) {
                auto it = std::lower_bound(ws.v_sorted.begin(), ws.v_sorted.end(), x);
                if (it != ws.v_sorted.end() && *it > x && (*it - x) < x) {
                    RepairStep st[1] = {RepairStep{x, *it, *it - x, OP_SUB}}; push_child(*it - x, 1, st, 1);
                }
                if (it != ws.v_sorted.begin()) {
                    --it;
                    if (*it < x && (x - *it) < x) { RepairStep st[1] = {RepairStep{x, *it, x - *it, OP_ADD}}; push_child(x - *it, 1, st, 1); }
                }
            }
            if (small_v && cur.g + 2 < best_cost && x > 64) {
                for (i64 d : {3LL, 5LL, 7LL, 9LL, 10LL, 16LL}) {
                    if (!ws.has_v(d) && boot.has(d) && (x % d) == 0 && boot.cost_est(d) <= 2) {
                        std::vector<RepairStep> rec;
                        if (boot.extract_recipe(d, rec) && rec.size() <= 2) {
                            RepairStep st[4]; uint8_t nst = 0;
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

// Helper: try active AnchorEdges (near-multiple / additive / CF rational) & active GCD trunks in ws!
static void try_anchor_and_trunk_chains(
    i64 T, const TargetStructure* ts, const DeepCongWorkspace& ws, const BootstrapCatalog& boot,
    i64 vl, FactorCache& fcache, int& best_c, std::vector<RepairStep>& best) {

    if (!ts) return;
    auto consider = [&](const std::vector<RepairStep>& raw) {
        if (raw.empty()) return;
        std::vector<RepairStep> cl;
        int c = finalize_and_verify_chain(ws, T, vl, raw, cl);
        if (c < best_c) { best_c = c; best = std::move(cl); }
    };

    // 1. Incoming AnchorEdges from already-built targets in ws
    auto it_idx = ts->val_to_idx.find(T);
    if (it_idx != ts->val_to_idx.end()) {
        int tidx = it_idx->second;
        for (const auto& ed : ts->in_edges[static_cast<size_t>(tidx)]) {
            i64 src = ts->targets[static_cast<size_t>(ed.from)];
            if (!ws.has_v(src)) continue;
            std::vector<RepairStep> raw;
            if (ed.kind == 0 && ed.e != 0) {
                i64 ae = std::abs(ed.e);
                if (build_small_or_horner_chain(ae, ws, boot, vl, raw)) {
                    raw.push_back(RepairStep{T, src, ae, ed.e > 0 ? OP_ADD : OP_SUB});
                    consider(raw);
                }
            } else if (ed.kind == 1) {
                i64 prod = ed.p * src;
                if (prod <= vl && build_small_or_horner_chain(ed.p, ws, boot, vl, raw)) {
                    raw.push_back(RepairStep{prod, ed.p, src, OP_MUL});
                    if (ed.e == 0) consider(raw);
                    else if (build_small_or_horner_chain(std::abs(ed.e), ws, boot, vl, raw)) {
                        raw.push_back(RepairStep{T, prod, std::abs(ed.e), ed.e > 0 ? OP_ADD : OP_SUB});
                        consider(raw);
                    }
                }
            } else if (ed.kind == 2) {
                if (build_small_or_horner_chain(ed.q, ws, boot, vl, raw)) {
                    raw.push_back(RepairStep{T, src, ed.q, OP_DIV});
                    consider(raw);
                }
            } else if (ed.kind == 3) {
                i128 psrc = static_cast<i128>(ed.p) * src;
                i128 num = static_cast<i128>(ed.q) * T;
                if (psrc <= vl && num <= vl && build_small_or_horner_chain(ed.p, ws, boot, vl, raw) &&
                    build_small_or_horner_chain(ed.q, ws, boot, vl, raw)) {
                    raw.push_back(RepairStep{static_cast<i64>(psrc), ed.p, src, OP_MUL});
                    i64 cur = static_cast<i64>(psrc);
                    if (ed.e != 0) {
                        i64 ae = std::abs(ed.e);
                        if (build_small_or_horner_chain(ae, ws, boot, vl, raw)) {
                            raw.push_back(RepairStep{static_cast<i64>(num), cur, ae, ed.e > 0 ? OP_ADD : OP_SUB});
                            cur = static_cast<i64>(num);
                        } else cur = 0;
                    }
                    if (cur == static_cast<i64>(num)) {
                        raw.push_back(RepairStep{T, cur, ed.q, OP_DIV});
                        consider(raw);
                    }
                }
            }
        }
    }

    // 2. Active GCD Trunks already in ws (T = q * G +- r)
    for (const auto& tr : ts->trunks) {
        i64 G = tr.val;
        if (!ws.has_v(G) || G >= T) continue;
        if (T % G == 0) {
            i64 q = T / G;
            std::vector<RepairStep> raw;
            auto qs = synthesize_value_minimal(q, ws, boot, fcache, false);
            if (!qs.empty() || ws.has_v(q)) {
                raw = std::move(qs);
                raw.push_back(RepairStep{T, q, G, OP_MUL});
                consider(raw);
            }
        } else {
            i64 q = (T + G / 2) / G;
            i64 r = T - q * G;
            if (q >= 1 && std::abs(r) <= 65536 && static_cast<i128>(q) * G <= vl) {
                std::vector<RepairStep> raw;
                auto qs = synthesize_value_minimal(q, ws, boot, fcache, false);
                if (!qs.empty() || ws.has_v(q)) {
                    raw = std::move(qs);
                    i64 prod = q * G;
                    if (q > 1) raw.push_back(RepairStep{prod, q, G, OP_MUL});
                    if (r == 0) consider(raw);
                    else if (build_small_or_horner_chain(std::abs(r), ws, boot, vl, raw)) {
                        raw.push_back(RepairStep{T, prod, std::abs(r), r > 0 ? OP_ADD : OP_SUB});
                        consider(raw);
                    }
                }
            }
        }
    }
}

// Fast target synthesis for Phase 2 BackboneOrderSA: combines anchor/trunk, smooth/minimal,
// search_hybrid_fast, compact_backward_beam, and Horner fallback!
static std::vector<RepairStep> derive_target_fast_combined(
    i64 T, bool is_smooth, const DeepCongWorkspace& ws, const R2FastSnap* r2_fast,
    const BootstrapCatalog& boot, i64 vl, FactorCache& fcache, const ArborOpts& opts,
    int max_bgt, std::chrono::steady_clock::time_point deadline,
    const TargetStructure* ts = nullptr) {

    if (ws.has_v(T)) return {};
    std::vector<RepairStep> best;
    int best_c = INF_INT;

    auto consider = [&](std::vector<RepairStep>&& st) {
        if (st.empty()) return;
        std::vector<RepairStep> cl;
        int c = finalize_and_verify_chain(ws, T, vl, st, cl);
        if (c < best_c) { best_c = c; best = std::move(cl); }
    };

    // 1. Direct 1-op / 2-op / fast congruence + R1-Div
    auto rr = search_hybrid_fast(T, ws, r2_fast, boot, vl, max_bgt, opts, deadline, false);
    if (rr.found) {
        best_c = rr.cost;
        best = std::move(rr.steps);
        if (best_c <= 3) return best;
    }

    // 2. Anchor edges (near-multiple / rational) & active GCD trunks
    if (ts && best_c > 3) {
        try_anchor_and_trunk_chains(T, ts, ws, boot, vl, fcache, best_c, best);
        if (best_c <= 3) return best;
    }

    // 3. Smooth/divisor-DP shortcut
    if (is_smooth || best_c > 6) {
        auto sm = synthesize_value_minimal(T, ws, boot, fcache, false);
        if (!sm.empty()) consider(std::move(sm));
    }

    // 4. Cold-start compact_backward_beam (when V_avail is small & fast congruence missed!)
    if (best_c > 9 && std::chrono::steady_clock::now() < deadline) {
        auto beam_dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(14));
        auto bm = compact_backward_beam(T, ws, nullptr, r2_fast, boot, vl,
                                        std::min(best_c - 1, 18), 44, beam_dl);
        if (!bm.empty()) consider(std::move(bm));
    }

    // 5. Guaranteed Horner / binary fallback
    if (best_c >= INF_INT) {
        std::vector<RepairStep> fb;
        if (build_small_or_horner_chain(T, ws, boot, vl, fb)) consider(std::move(fb));
    }
    return best;
}

// Full target synthesis for Phase 1 Core Surgery & Prefix Inversion
[[maybe_unused]] static std::vector<RepairStep> derive_target_full_combined(
    i64 T, bool is_smooth, const DeepCongWorkspace& ws, const R2SmallSnap* r2_snap,
    const R2FastSnap* r2_fast, const BootstrapCatalog& boot, i64 vl, FactorCache& fcache,
    const ArborOpts& opts, int max_bgt, std::chrono::steady_clock::time_point deadline,
    bool thorough = false, const TargetStructure* ts = nullptr) {

    if (ws.has_v(T)) return {};
    std::vector<RepairStep> best;
    int best_c = INF_INT;

    auto consider = [&](const std::vector<RepairStep>& st) {
        if (st.empty()) return;
        std::vector<RepairStep> cl;
        int c = finalize_and_verify_chain(ws, T, vl, st, cl);
        if (c < best_c) { best_c = c; best = std::move(cl); }
    };

    auto rfast = search_hybrid_fast(T, ws, r2_fast, boot, vl, std::min(max_bgt, 12), opts, deadline, false);
    if (rfast.found) {
        best_c = rfast.cost; best = std::move(rfast.steps);
        if (best_c <= 2) return best;
    }

    if (ts && best_c > 2) {
        try_anchor_and_trunk_chains(T, ts, ws, boot, vl, fcache, best_c, best);
        if (best_c <= 3) return best;
    }

    if (is_smooth || best_c > 5) {
        auto sm = synthesize_value_minimal(T, ws, boot, fcache, true);
        if (!sm.empty()) consider(sm);
        if (best_c <= 3) return best;
    }

    int full_bgt = std::min(max_bgt, (best_c < INF_INT) ? (best_c - 1) : 12);
    if (full_bgt >= 3 && std::chrono::steady_clock::now() < deadline) {
        auto rfull = search_hybrid_full(T, ws, r2_snap, vl, full_bgt, fcache, opts, deadline, thorough);
        if (rfull.found && rfull.cost < best_c) {
            best_c = rfull.cost;
            best = std::move(rfull.steps);
        }
    }

    if (best_c > 9 && std::chrono::steady_clock::now() < deadline) {
        auto beam_dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(20));
        auto bm = compact_backward_beam(T, ws, r2_snap, r2_fast, boot, vl,
                                        std::min(best_c - 1, 20), 64, beam_dl);
        if (!bm.empty()) consider(bm);
    }

    if (best_c >= INF_INT) {
        std::vector<RepairStep> fb;
        if (build_small_or_horner_chain(T, ws, boot, vl, fb)) consider(fb);
    }
    return best;
}


// Helper: compute exact ft_step (0-indexed step of 1st non-starting target) and
// half_step (0-indexed step when ceil(NT/2) distinct non-starting targets are covered).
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

// Helper: Pruned-Prefix skeleton dropping low-fanout/low-deps bloat inside [0..ft-1]

// Fast 1-pass polish (Heavy-Leaf + DomCone using search_hybrid_full w/ R1-Div) for newly
// synthesized basins (used by Donor-Guided Prefix Inversion & BackboneSA Archive candidates!)
static std::vector<DagNode> fast_polish_dag_for_basin(
    const Puzzle& p,
    std::vector<DagNode> d_cur,
    ThreadContext& ctx,
    const ArborOpts& opts,
    std::chrono::steady_clock::time_point deadline) {

    if (d_cur.empty()) return {};
    d_cur = prune_and_dedup_dag(p, d_cur);
    if (d_cur.empty()) return {};
    {
        auto rw = algebraic_rewrite_dag(p, d_cur);
        if (!rw.empty() && rw.size() < d_cur.size()) d_cur = std::move(rw);
    }
    if (std::chrono::steady_clock::now() >= deadline) return d_cur;

    const int n_sv = static_cast<int>(p.starting_values.size());
    const i64 vl = p.value_limit;

    // Build compact R2SmallSnap once for the fast polish pass
    static std::atomic<u64> g_fpol_ver{30000000ULL};
    const u64 fver = g_fpol_ver.fetch_add(1ULL, std::memory_order_relaxed);
    const R2SmallSnap* snap_ptr = nullptr;
    if (opts.enable_r2_small && opts.r2_small_cap > 0) {
        build_r2_small_snap(p, d_cur, fver, std::min(opts.r2_small_cap, 350000), nullptr, ctx.ws_sub, ctx.r2_snap);
        if (ctx.r2_snap.valid) snap_ptr = &ctx.r2_snap;
    }

    // 1. Heavy-leaf sweep (top <= 14 heaviest exclusive targets via search_hybrid_full w/ R1-Div)
    {
        DagInfo info = analyze_dag(p, d_cur);
        std::vector<int> heavy;
        for (int k = 0; k < info.NT; ++k) {
            if (info.excl_cost[k] >= 4 && info.tnode[k] >= n_sv) heavy.push_back(k);
        }
        std::sort(heavy.begin(), heavy.end(), [&](int a, int b) {
            if (info.excl_cost[a] != info.excl_cost[b]) return info.excl_cost[a] > info.excl_cost[b];
            return info.targets[a] > info.targets[b];
        });
        for (size_t hi = 0; hi < std::min<size_t>(heavy.size(), 14) && std::chrono::steady_clock::now() < deadline; ++hi) {
            int ti = heavy[hi];
            if (ti >= info.NT || info.excl_cost[ti] < 4) continue;
            std::vector<DagNode> d_base;
            std::vector<i64> missing;
            drop_nodes_and_prune(d_cur, info, {info.tnode[ti]}, d_base, missing);
            if (missing.size() != 1) continue;
            int bgt = std::min(info.excl_cost[ti] - 1, 10);
            if (bgt < 1) continue;
            ctx.ws_main.build_from_dag(p, d_base);
            auto sdl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(22));
            auto rr = search_hybrid_full(missing[0], ctx.ws_main, snap_ptr, vl, bgt, ctx.fcache, opts, sdl, false);
            if (rr.found && rr.cost < info.excl_cost[ti]) {
                std::vector<DagNode> cand = d_base;
                if (append_repair_to_dag(cand, rr.steps, vl)) {
                    auto pr = prune_and_dedup_dag(p, cand);
                    if (!pr.empty() && pr.size() < d_cur.size()) {
                        d_cur = std::move(pr);
                        info = analyze_dag(p, d_cur);
                    }
                }
            }
        }
    }

    // 2. Single Post-Dominator Collapse (DomCone) sweep (top <= 8 bloated nodes)
    if (opts.enable_dom_collapse && std::chrono::steady_clock::now() < deadline) {
        DagInfo info = analyze_dag(p, d_cur);
        struct DC { int u, g, d; };
        std::vector<DC> dcands;
        for (int u = n_sv; u < info.N; ++u) {
            PostDomCone c = compute_post_dom_cone(d_cur, info, u);
            if (c.dom_gain >= 3) dcands.push_back(DC{u, c.dom_gain, c.deps});
        }
        std::sort(dcands.begin(), dcands.end(), [](const DC& a, const DC& b) {
            return (a.g != b.g) ? (a.g > b.g) : (a.d > b.d);
        });
        for (size_t di = 0; di < std::min<size_t>(dcands.size(), 8) && std::chrono::steady_clock::now() < deadline; ++di) {
            int u = dcands[di].u;
            if (u >= static_cast<int>(d_cur.size())) continue;
            PostDomCone cone = compute_post_dom_cone(d_cur, info, u);
            if (cone.dom_gain < 3) continue;
            int bgt = std::min(cone.dom_gain - 1, 10);
            if (bgt < 1) continue;
            ctx.ws_main.build_from_dag(p, d_cur, &cone.v_safe_ids);
            auto sdl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(25));
            auto rr = search_hybrid_full(static_cast<i64>(d_cur[u].val), ctx.ws_main, snap_ptr,
                                         vl, bgt, ctx.fcache, opts, sdl, false);
            if (rr.found && rr.cost < cone.dom_gain) {
                auto cand = splice_single_dom_collapse(p, d_cur, cone, rr.steps);
                if (!cand.empty()) {
                    auto pr = prune_and_dedup_dag(p, cand);
                    if (!pr.empty() && pr.size() < d_cur.size()) {
                        d_cur = std::move(pr);
                        info = analyze_dag(p, d_cur);
                    }
                }
            }
        }
    }

    auto rw2 = algebraic_rewrite_dag(p, d_cur);
    if (!rw2.empty() && rw2.size() < d_cur.size()) d_cur = std::move(rw2);
    return prune_and_dedup_dag(p, d_cur);
}

// Dedicated ft-Prefix Skeleton Surgery (Move C, triggered whenever incumbent ft_step >= 22):

// Diverse Basin Pool (Top-3 distinct basins: Jaccard difference >= 25% in internal values OR different backbone_id)
struct BasinEntry {
    int dag_ops = INF_INT;
    int est_peak = INF_INT;
    int score = INF_INT;
    int backbone_id = -1;
    std::string source_tag;  // "core_surgery", "prefix_inversion", "backbone_sa"
    std::vector<DagNode> dag;
    std::vector<u64> sorted_internal_vals;
};

static std::vector<u64> extract_sorted_internal_vals(const std::vector<DagNode>& dag, int n_sv) {
    std::vector<u64> vals;
    if (static_cast<int>(dag.size()) <= n_sv) return vals;
    vals.reserve(dag.size() - static_cast<size_t>(n_sv));
    for (size_t i = static_cast<size_t>(n_sv); i < dag.size(); ++i) vals.push_back(dag[i].val);
    std::sort(vals.begin(), vals.end());
    vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
    return vals;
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

struct DiverseBasinPool {
    static constexpr size_t MAX_BASINS = 3;
    std::vector<BasinEntry> entries;

    void try_add(const Puzzle& p, const std::vector<DagNode>& dag, int backbone_id,
                 const std::string& source_tag, int est_peak_hint = -1) {
        if (dag.empty()) return;
        const int n_sv = static_cast<int>(p.starting_values.size());
        int ops = static_cast<int>(dag.size()) - n_sv;
        int pk = (est_peak_hint >= 0) ? est_peak_hint : fast_est_peak_live(p, dag);
        int sc = ops + 2 * std::max(0, pk - (p.registers - 1));
        auto ivals = extract_sorted_internal_vals(dag, n_sv);

        // Check similarity against existing entries
        for (auto& ex : entries) {
            double jdiff = jaccard_diff_sorted(ivals, ex.sorted_internal_vals);
            if (jdiff < 0.25 && ex.backbone_id == backbone_id) {
                if (sc < ex.score || (sc == ex.score && ops < ex.dag_ops)) {
                    ex.dag_ops = ops; ex.est_peak = pk; ex.score = sc;
                    ex.source_tag = source_tag; ex.dag = dag; ex.sorted_internal_vals = std::move(ivals);
                    sort_entries();
                }
                return;
            }
        }
        // If already full, only insert if better than worst
        if (entries.size() >= MAX_BASINS && sc >= entries.back().score) return;
        entries.push_back(BasinEntry{ops, pk, sc, backbone_id, source_tag, dag, std::move(ivals)});
        sort_entries();
        if (entries.size() > MAX_BASINS) entries.resize(MAX_BASINS);
    }

    void sort_entries() {
        std::sort(entries.begin(), entries.end(), [](const BasinEntry& a, const BasinEntry& b) {
            if (a.score != b.score) return a.score < b.score;
            return a.dag_ops < b.dag_ops;
        });
    }
};

// ============================================================================
// 11. Upgrade 3 (Phase 3): Full-Power Basin Polish (search_hybrid_full +
//     DomCone + Move 5 + Parasitic Chokepoint Mode A/B + Adaptive SA + Remat)
// ============================================================================

struct ArchivedBasin {
    std::string tag;  // "core_surgery", "ft_skeleton", "prefix_inversion", "backbone_sa", "polish"
    int ops = INF_INT;
    int half_step = INF_INT;
    int ft_step = INF_INT;
    std::vector<Instr> program;
    std::vector<u64> non_target_vals;
};

static std::vector<u64> extract_sorted_non_target_vals_from_prog(
    const Puzzle& p, const std::vector<Instr>& prog) {
    std::vector<u64> out;
    const int R = p.registers;
    if (R <= 0 || R > 64 || static_cast<int>(p.starting_values.size()) > R) return out;
    std::unordered_set<i64> excluded(p.starting_values.begin(), p.starting_values.end());
    for (i64 t : p.targets) excluded.insert(t);

    std::array<i64, 64> regs{};
    std::array<bool, 64> def{};
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        regs[i] = p.starting_values[i];
        def[i] = true;
    }
    out.reserve(prog.size());
    for (const Instr& ins : prog) {
        if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R || !def[ins.i] || !def[ins.j]) return {};
        i64 res = 0;
        if (!eval_op_safe(ins.op, regs[ins.i], regs[ins.j], p.value_limit, res)) return {};
        regs[ins.d] = res;
        def[ins.d] = true;
        if (!excluded.count(res)) out.push_back(static_cast<u64>(res));
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

struct BasinArchiveCollector {
    static constexpr size_t MAX_RAW_POOL = 64;
    static constexpr size_t TIER1_CAP = 4;
    static constexpr size_t TIER2_CAP = 2;
    static constexpr size_t TOP_K = TIER1_CAP + TIER2_CAP;  // 6 total/puzzle
    static constexpr int TIER1_OPS_SLACK = 10;
    static constexpr int TIER2_OPS_SLACK = 24;
    static constexpr int TIER2_MIN_BEST_LEN = 100;
    static constexpr double MIN_JACCARD_DIFF = 0.20;
    std::vector<ArchivedBasin> pool;

    void submit_program(const Puzzle& p, const std::vector<Instr>& prog,
                        const std::string& tag, int ref_best_len) {
        const int ops = static_cast<int>(prog.size());
        const int raw_slack = (ref_best_len >= TIER2_MIN_BEST_LEN) ? (TIER2_OPS_SLACK + 4) : (TIER1_OPS_SLACK + 6);
        if (ops > ref_best_len + raw_slack) return;
        if (!verify_program_exact(p, prog)) return;
        int ft_s = 0, half_s = 0;
        compute_prog_step_metrics(p, prog, ft_s, half_s);
        auto nt_vals = extract_sorted_non_target_vals_from_prog(p, prog);

        for (auto& ex : pool) {
            if (ex.tag == tag && jaccard_diff_sorted(nt_vals, ex.non_target_vals) < 0.08) {
                if (ops < ex.ops || (ops == ex.ops && half_s < ex.half_step)) {
                    ex.ops = ops;
                    ex.half_step = half_s;
                    ex.ft_step = ft_s;
                    ex.program = prog;
                    ex.non_target_vals = std::move(nt_vals);
                }
                return;
            }
        }
        pool.push_back(ArchivedBasin{tag, ops, half_s, ft_s, prog, std::move(nt_vals)});
        if (pool.size() > MAX_RAW_POOL) {
            // Preserve both shortest-ops candidates and strongest prefix-advantage (low half_step / ft_step) candidates
            std::vector<size_t> order(pool.size());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                if (pool[a].ops != pool[b].ops) return pool[a].ops < pool[b].ops;
                return pool[a].half_step < pool[b].half_step;
            });
            std::vector<uint8_t> keep(pool.size(), 0);
            for (size_t i = 0; i < std::min<size_t>(order.size(), 40); ++i) keep[order[i]] = 1;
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

    void submit_dag(const Puzzle& p, const std::vector<DagNode>& raw_dag,
                    const std::string& tag, int ref_best_len,
                    const ArborOpts& opts, FastRng& rng) {
        if (raw_dag.empty()) return;
        auto pr = prune_and_dedup_dag(p, raw_dag);
        if (pr.empty()) return;
        auto rw = algebraic_rewrite_dag(p, pr);
        if (!rw.empty() && rw.size() < pr.size()) pr = std::move(rw);
        const int n_sv = static_cast<int>(p.starting_values.size());
        const int dag_ops = static_cast<int>(pr.size()) - n_sv;
        const int max_slack = (ref_best_len >= TIER2_MIN_BEST_LEN) ? TIER2_OPS_SLACK : TIER1_OPS_SLACK;
        if (dag_ops > ref_best_len + max_slack + 2) return;
        auto sr = schedule_dag_to_48_remat(p, pr, rng.next(), ref_best_len + max_slack, opts.enable_remat, true);
        if (sr.valid && static_cast<int>(sr.program.size()) <= ref_best_len + max_slack + 2 &&
            verify_program_exact(p, sr.program)) {
            submit_program(p, sr.program, tag, ref_best_len);
        }
    }

    std::vector<ArchivedBasin> finalize(const Puzzle& p, const std::vector<Instr>& p_best) const {
        std::vector<ArchivedBasin> selected;
        if (pool.empty()) return selected;
        const int best_len = static_cast<int>(p_best.size());
        int best_ft = 0, best_half = 0;
        compute_prog_step_metrics(p, p_best, best_ft, best_half);
        const auto v_best = extract_sorted_non_target_vals_from_prog(p, p_best);

        std::vector<const ArchivedBasin*> tier1_eligible;
        std::vector<const ArchivedBasin*> tier2_eligible;
        tier1_eligible.reserve(pool.size());
        tier2_eligible.reserve(pool.size());

        for (const auto& b : pool) {
            if (!verify_program_exact(p, b.program)) continue;
            if (jaccard_diff_sorted(b.non_target_vals, v_best) < MIN_JACCARD_DIFF) continue;
            if (b.ops <= best_len + TIER1_OPS_SLACK) {
                tier1_eligible.push_back(&b);
            } else if (best_len >= TIER2_MIN_BEST_LEN &&
                       b.ops <= best_len + TIER2_OPS_SLACK &&
                       (b.half_step <= best_half - 3 || b.ft_step <= best_ft - 4 ||
                        (b.tag != "polish" && b.ops <= best_len + 18 &&
                         jaccard_diff_sorted(b.non_target_vals, v_best) >= 0.35))) {
                tier2_eligible.push_back(&b);
            }
        }
        std::sort(tier1_eligible.begin(), tier1_eligible.end(), [](const ArchivedBasin* a, const ArchivedBasin* b) {
            if (a->ops != b->ops) return a->ops < b->ops;
            if (a->half_step != b->half_step) return a->half_step < b->half_step;
            return a->tag < b->tag;
        });

        auto is_distinct_from_selected = [&](const ArchivedBasin* cand) -> bool {
            for (const auto& s : selected) {
                if (jaccard_diff_sorted(cand->non_target_vals, s.non_target_vals) < MIN_JACCARD_DIFF) {
                    return false;
                }
            }
            return true;
        };

        // Tier 1 (Near-Best Diverse Basins, up to 4 slots): ops <= best_len + 10
        static const char* TAG_ORDER[4] = {"arbor_fresh", "arbor_inject", "arbor_hybrid", "polish"};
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

        // Tier 2 (Prefix-Half Advantage Basins, up to 2 extra slots -> top_K = 6 total/puzzle)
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
    int remat_wins = 0;
    int arbor_fresh_wins = 0;
    int arbor_inject_wins = 0;
    int arbor_hybrid_wins = 0;
    int polish_wins = 0;
    std::string arbor_win = "none";
    std::vector<ArchivedBasin> archived_basins;
};

static void polish_basin_full(
    const Puzzle& p,
    std::vector<DagNode> D_work,
    const std::string& basin_tag,
    const ArborOpts& opts,
    ThreadContext& ctx,
    FastRng& rng,
    std::chrono::steady_clock::time_point basin_deadline,
    std::vector<Instr>& P_best,
    int& best_len,
    std::string& best_source_tag,
    OptOutcome& outcome,
    BasinArchiveCollector& archive_collector) {

    if (D_work.empty() || std::chrono::steady_clock::now() >= basin_deadline) return;
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int R = p.registers;

    auto record_global_win = [&](const std::vector<Instr>& prog, int remat_clones, const std::string& tag) {
        if (!P_best.empty()) archive_collector.submit_program(p, P_best, best_source_tag == "none" ? "polish" : best_source_tag, static_cast<int>(prog.size()));
        P_best = prog;
        best_len = static_cast<int>(P_best.size());
        best_source_tag = tag;
        if (remat_clones > 0) ++outcome.remat_wins;
        if (tag == "arbor_fresh") ++outcome.arbor_fresh_wins;
        else if (tag == "arbor_inject") ++outcome.arbor_inject_wins;
        else if (tag == "arbor_hybrid") ++outcome.arbor_hybrid_wins;
        else ++outcome.polish_wins;
    };

    D_work = prune_and_dedup_dag(p, D_work);
    if (D_work.empty()) return;

    {
        auto rw = algebraic_rewrite_dag(p, D_work);
        if (!rw.empty() && rw.size() < D_work.size()) D_work = std::move(rw);
    }

    ScheduleResult cur_sr = schedule_dag_to_48_remat(p, D_work, rng.next(), best_len + 10, opts.enable_remat, true);
    if (!cur_sr.valid) return;
    if (static_cast<int>(cur_sr.program.size()) < best_len && verify_program_exact(p, cur_sr.program)) {
        record_global_win(cur_sr.program, cur_sr.remat_clones, basin_tag);
    }
    std::vector<Instr> basin_best_prog = cur_sr.program;
    int basin_best_len = static_cast<int>(basin_best_prog.size());
    archive_collector.submit_program(p, basin_best_prog, basin_tag, best_len);

    int cur_compiled_len = static_cast<int>(cur_sr.program.size());
    if (basin_tag != "polish" && cur_compiled_len > best_len + 36) {
        if (opts.debug_stats) {
            std::cerr << "    -> skipped spilled(" << basin_tag << "): init_len=" << cur_compiled_len
                      << " best_len=" << best_len << "\n";
        }
        return;
    }
    int cur_peak_live = cur_sr.peak_live;
    std::vector<int> cur_topo_order = std::move(cur_sr.topo_order);
    std::vector<DagNode> cur_sched_dag = (cur_sr.remat_clones > 0) ? std::move(cur_sr.sched_dag) : std::vector<DagNode>{};
    static std::atomic<u64> g_snap_counter{1000ULL};
    u64 dag_version = g_snap_counter.fetch_add(1ULL, std::memory_order_relaxed);
    u64 snap_ver_local = 0;
    int edits_since_snap = 999;
    u64 prof_version = 0;
    DagPressureProfile cur_prof;
    const int unpin_thresh = std::max(4, R - 2);

    auto ensure_pressure_profile = [&]() -> const DagPressureProfile& {
        if (prof_version != dag_version) {
            const auto& dag_for_prof = cur_sched_dag.empty() ? D_work : cur_sched_dag;
            cur_prof = compute_dag_pressure_profile(p, dag_for_prof, cur_topo_order);
            prof_version = dag_version;
        }
        return cur_prof;
    };

    auto active_bp_map = [&]() -> const std::unordered_map<i64, uint8_t>* {
        if (cur_peak_live < std::max(4, R - 4)) return nullptr;
        const auto& pr = ensure_pressure_profile();
        return pr.valid ? &pr.val_bp : nullptr;
    };

    // Amortized R2SmallSnap: 3-leaf acyclicity check guarantees 100% soundness across minor edits,
    // so refresh only every 6 accepted DAG edits (6x faster polish on fresh basins!)
    auto ensure_r2_snap = [&]() -> const R2SmallSnap* {
        if (!opts.enable_r2_small || opts.r2_small_cap <= 0) return nullptr;
        if (!ctx.r2_snap.valid || snap_ver_local == 0 || edits_since_snap >= 6) {
            snap_ver_local = dag_version;
            edits_since_snap = 0;
            build_r2_small_snap(p, D_work, snap_ver_local, opts.r2_small_cap, active_bp_map(), ctx.ws_sub, ctx.r2_snap);
        }
        return ctx.r2_snap.valid ? &ctx.r2_snap : nullptr;
    };

    auto commit_dag = [&](const std::vector<DagNode>& raw_cand, double T_temp, bool allow_sa,
                          bool& improved_best_out, bool& spilled_worse_out,
                          bool allow_pressure_lateral = false, bool force_uncement_lateral = false) -> bool {
        improved_best_out = false;
        spilled_worse_out = false;
        auto pruned = prune_and_dedup_dag(p, raw_cand);
        if (pruned.empty()) return false;

        int dag_ops = static_cast<int>(pruned.size()) - n_sv;
        int max_allowed = (allow_sa || force_uncement_lateral)
                              ? (cur_compiled_len + 1)
                              : cur_compiled_len;
        if (dag_ops > max_allowed) return false;

        int remat_budget = (dag_ops <= best_len - 2)
                               ? (best_len - 1)
                               : ((allow_sa || force_uncement_lateral) ? max_allowed : (cur_compiled_len - 1));
        ScheduleResult sr = schedule_dag_to_48_remat(p, pruned, rng.next(), remat_budget, opts.enable_remat, true);
        if (!sr.valid || !verify_program_exact(p, sr.program)) return false;

        int new_len = static_cast<int>(sr.program.size());
        if (sr.used_spill && new_len > dag_ops && new_len >= cur_compiled_len) spilled_worse_out = true;

        if (new_len < basin_best_len) {
            basin_best_prog = sr.program;
            basin_best_len = new_len;
        }
        if (new_len < best_len) {
            record_global_win(sr.program, sr.remat_clones, basin_tag);
            improved_best_out = true;
        }

        bool accept = false;
        int delta = new_len - cur_compiled_len;
        if (delta < 0) accept = true;
        else if (force_uncement_lateral && delta <= 1) accept = true;
        else if (delta == 0) {
            if (allow_pressure_lateral && sr.peak_live < cur_peak_live) accept = true;
            else if (allow_sa && sr.peak_live <= cur_peak_live && rng.uniform01() < 0.35) accept = true;
        } else if (allow_sa && delta <= 1 && T_temp > 0.04) {
            if (rng.uniform01() < std::exp(-static_cast<double>(delta) / T_temp)) accept = true;
        }

        if (accept) {
            D_work = std::move(pruned);
            cur_compiled_len = new_len;
            cur_peak_live = sr.peak_live;
            cur_topo_order = std::move(sr.topo_order);
            cur_sched_dag = (sr.remat_clones > 0) ? std::move(sr.sched_dag) : std::vector<DagNode>{};
            dag_version = g_snap_counter.fetch_add(1ULL, std::memory_order_relaxed);
            ++edits_since_snap;

            if (improved_best_out) {
                auto rw = algebraic_rewrite_dag(p, D_work);
                if (!rw.empty() && rw.size() < D_work.size()) {
                    auto sr2 = schedule_dag_to_48_remat(p, rw, rng.next(), best_len - 1, opts.enable_remat, true);
                    if (sr2.valid && static_cast<int>(sr2.program.size()) < best_len &&
                        verify_program_exact(p, sr2.program)) {
                        record_global_win(sr2.program, sr2.remat_clones, basin_tag);
                        D_work = std::move(rw);
                        cur_compiled_len = best_len;
                        cur_peak_live = sr2.peak_live;
                        cur_topo_order = std::move(sr2.topo_order);
                        cur_sched_dag = (sr2.remat_clones > 0) ? std::move(sr2.sched_dag) : std::vector<DagNode>{};
                        dag_version = g_snap_counter.fetch_add(1ULL, std::memory_order_relaxed);
                    }
                }
            }
            return true;
        }
        return false;
    };

    auto eval_topk = [&](const std::vector<RepairCand>& top_k,
                         const std::function<std::vector<DagNode>(const std::vector<RepairStep>&)>& build_fn,
                         double T_temp, bool allow_sa, bool allow_p_lat,
                         bool& imp_out, bool& spw_out) -> bool {
        imp_out = false; spw_out = false;
        const size_t lim = std::min<size_t>(top_k.size(), 4);
        for (size_t k = 0; k < lim; ++k) {
            auto cand = build_fn(top_k[k].steps);
            if (cand.empty()) continue;
            bool imp = false, spw = false;
            if (commit_dag(cand, T_temp, allow_sa, imp, spw, allow_p_lat)) { imp_out = imp; return true; }
            if (spw) spw_out = true;
        }
        return false;
    };

    auto try_single_target = [&](int tidx, const DagInfo& info, double T_temp, bool allow_sa,
                                 std::chrono::steady_clock::time_point dl, bool thorough) -> bool {
        if (tidx < 0 || tidx >= info.NT || info.excl_cost[tidx] <= 1) return false;
        std::vector<DagNode> d_base; std::vector<i64> missing;
        drop_nodes_and_prune(D_work, info, {info.tnode[tidx]}, d_base, missing);
        if (missing.size() != 1) return false;
        i64 T = missing[0];
        int slack = (allow_sa && T_temp > 0.25) ? 1 : 0;
        int budget = std::min(info.excl_cost[tidx] - 1 + slack, 12);
        if (budget <= 0) return false;

        const auto* bp_ptr = active_bp_map();
        const R2SmallSnap* snap = ensure_r2_snap();
        ctx.ws_main.build_from_dag(p, d_base, nullptr, bp_ptr, nullptr, false);
        auto rr = search_hybrid_full(T, ctx.ws_main, snap, p.value_limit, budget, ctx.fcache, opts, dl, thorough);
        bool imp = false, spw = false;
        auto builder = [&](const std::vector<RepairStep>& st) -> std::vector<DagNode> {
            std::vector<DagNode> c = d_base;
            if (!append_repair_to_dag(c, st, p.value_limit)) return {};
            return c;
        };
        if (rr.found && eval_topk(rr.top_k, builder, T_temp, allow_sa, false, imp, spw)) return true;
        if (spw && cur_peak_live >= R - 1 && bp_ptr != nullptr && std::chrono::steady_clock::now() < dl) {
            ctx.ws_main.build_from_dag(p, d_base, nullptr, bp_ptr, nullptr, true);
            auto rr2 = search_hybrid_full(T, ctx.ws_main, snap, p.value_limit, budget, ctx.fcache, opts, dl, false);
            if (rr2.found && eval_topk(rr2.top_k, builder, T_temp, allow_sa, false, imp, spw)) return true;
        }
        return false;
    };

    auto try_single_dom = [&](int u, const DagInfo& info, double T_temp, bool allow_sa,
                              std::chrono::steady_clock::time_point dl, bool thorough) -> bool {
        PostDomCone cone = compute_post_dom_cone(D_work, info, u);
        if (cone.dom_gain < 3) return false;
        const i64 u_val = static_cast<i64>(D_work[u].val);
        int budget = std::min(cone.dom_gain - 1 + ((allow_sa && T_temp > 0.25) ? 1 : 0), 12);
        if (budget <= 0) return false;
        const auto* bp_ptr = active_bp_map();
        const R2SmallSnap* snap = ensure_r2_snap();
        ctx.ws_main.build_from_dag(p, D_work, &cone.v_safe_ids, bp_ptr, nullptr, false);
        auto rr = search_hybrid_full(u_val, ctx.ws_main, snap, p.value_limit, budget, ctx.fcache, opts, dl, thorough);
        bool imp = false, spw = false;
        auto builder = [&](const std::vector<RepairStep>& st) -> std::vector<DagNode> {
            return splice_single_dom_collapse(p, D_work, cone, st);
        };
        return rr.found && eval_topk(rr.top_k, builder, T_temp, allow_sa, false, imp, spw);
    };

    auto try_pair_dom = [&](int u, int v, const DagInfo& info, double T_temp, bool allow_sa,
                            std::chrono::steady_clock::time_point dl) -> bool {
        PairPostDomCone cone = compute_pair_dom_cone(D_work, info, u, v);
        if (cone.pair_gain < 5) return false;
        const int max_tot = cone.pair_gain - 1 + ((allow_sa && T_temp > 0.30) ? 1 : 0);
        if (max_tot <= 0) return false;
        const auto* bp_ptr = active_bp_map();
        const R2SmallSnap* snap = ensure_r2_snap();
        ctx.ws_main.build_from_dag(p, D_work, &cone.v_safe_ids, bp_ptr, nullptr, false);
        const i64 u_val = static_cast<i64>(D_work[u].val), v_val = static_cast<i64>(D_work[v].val);
        std::vector<DagNode> best_cand; int best_sz = INF_INT;
        for (int ord = 0; ord < 2 && std::chrono::steady_clock::now() < dl; ++ord) {
            i64 f_val = (ord == 0) ? u_val : v_val, s_val = (ord == 0) ? v_val : u_val;
            auto r1 = search_hybrid_full(f_val, ctx.ws_main, snap, p.value_limit, std::max(1, std::min(max_tot - 1, 10)),
                                         ctx.fcache, opts, dl, false);
            if (!r1.found || r1.cost > max_tot) continue;
            ctx.ws_sub = ctx.ws_main;
            for (const auto& st : r1.steps) ctx.ws_sub.add_value_incremental(st.val, 2, 0);
            auto r2 = search_hybrid_full(s_val, ctx.ws_sub, snap, p.value_limit, std::min(max_tot - r1.cost, 10),
                                         ctx.fcache, opts, dl, false);
            if (!r2.found || r1.cost + r2.cost > max_tot) continue;
            auto cand = splice_pair_dom_collapse(p, D_work, cone, r1.steps, r2.steps);
            if (!cand.empty() && static_cast<int>(cand.size()) < best_sz) {
                best_sz = static_cast<int>(cand.size()); best_cand = std::move(cand);
            }
        }
        if (!best_cand.empty()) { bool imp = false, spw = false; return commit_dag(best_cand, T_temp, allow_sa, imp, spw, false); }
        return false;
    };

    auto try_choke = [&](const ParasiticCluster& pc, const DagInfo& info, double T_temp, bool allow_sa,
                         std::chrono::steady_clock::time_point dl) -> bool {
        if (!opts.enable_chokepoint || std::chrono::steady_clock::now() >= dl) return false;
        int slack = (allow_sa && T_temp > 0.25) ? 1 : 0;
        const auto* bp_ptr = active_bp_map();
        const R2SmallSnap* snap = ensure_r2_snap();
        auto ca = ruin_parasitic_cluster_mode_a(p, D_work, info, pc.cmask, slack, bp_ptr, snap,
                                                ctx.ws_main, ctx.fcache, opts, rng, dl);
        for (const auto& cd : ca) { bool imp = false, spw = false; if (commit_dag(cd, T_temp, allow_sa, imp, spw, false)) return true; }
        if ((pc.k == 2 || pc.k == 3) && std::chrono::steady_clock::now() < dl) {
            auto cb = ruin_parasitic_cluster_mode_b(p, D_work, info, pc, slack, bp_ptr, snap,
                                                    ctx.ws_main, ctx.fcache, opts, dl);
            for (const auto& cd : cb) { bool imp = false, spw = false; if (commit_dag(cd, T_temp, allow_sa, imp, spw, false)) return true; }
        }
        return false;
    };

    auto deps_of_val = [&](const std::vector<DagNode>& d, i64 v) -> int {
        DagInfo di = analyze_dag(p, d);
        for (int u = 0; u < di.N; ++u) if (static_cast<i64>(d[u].val) == v) return popcount128(di.reach_mask[u]);
        return INF_INT;
    };

    auto try_detach = [&](int u, const DagInfo& info, int max_r, double T_temp, bool allow_sa,
                          bool allow_lat, std::chrono::steady_clock::time_point dl) -> bool {
        if (!opts.enable_detach_flip || u < n_sv || u >= info.N || !info.is_target_node[u]) return false;
        int old_d = popcount128(info.reach_mask[u]);
        i64 u_val = static_cast<i64>(D_work[u].val);
        const auto* bp_ptr = active_bp_map();
        const R2SmallSnap* snap = ensure_r2_snap();
        auto cands = detach_and_flip_target_cands(p, D_work, info, u, max_r, allow_lat ? 1 : 0, bp_ptr, snap,
                                                  ctx.ws_main, ctx.fcache, opts, dl);
        for (const auto& cd : cands) {
            bool unc = allow_lat && (deps_of_val(cd, u_val) < old_d);
            bool imp = false, spw = false;
            if (commit_dag(cd, T_temp, allow_sa, imp, spw, false, unc)) return true;
        }
        return false;
    };

    const auto now_tp = std::chrono::steady_clock::now();
    const double rem_sec = std::chrono::duration<double>(basin_deadline - now_tp).count();
    if (rem_sec <= 0.02) return;

    // Fast Pre-Wash on newly escaped/fresh basins (< 250 ms): drops 10-20 ops rapidly using search_hybrid_fast!
    if (basin_tag != "polish") {
        const auto pre_dl = std::min(basin_deadline, now_tp + std::chrono::milliseconds(280));
        BootstrapCatalog empty_boot;
        for (int pass = 0; pass < 3 && std::chrono::steady_clock::now() < pre_dl; ++pass) {
            bool any_imp = false;
            DagInfo info = analyze_dag(p, D_work);
            std::vector<int> heavy;
            for (int k = 0; k < info.NT; ++k) if (info.excl_cost[k] >= 3 && info.tnode[k] >= n_sv) heavy.push_back(k);
            std::sort(heavy.begin(), heavy.end(), [&](int a, int b) { return info.excl_cost[a] > info.excl_cost[b]; });
            for (int ti : heavy) {
                if (std::chrono::steady_clock::now() >= pre_dl) break;
                if (ti >= info.NT || info.excl_cost[ti] < 3) continue;
                std::vector<DagNode> d_base; std::vector<i64> missing;
                drop_nodes_and_prune(D_work, info, {info.tnode[ti]}, d_base, missing);
                if (missing.size() != 1) continue;
                int bgt = std::min(info.excl_cost[ti] - 1, 12);
                if (bgt < 1) continue;
                ctx.ws_main.build_from_dag(p, d_base);
                auto sdl = std::min(pre_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(15));
                auto rr = search_hybrid_fast(missing[0], ctx.ws_main, nullptr, empty_boot, p.value_limit, bgt, opts, sdl, false);
                if (rr.found && rr.cost < info.excl_cost[ti]) {
                    std::vector<DagNode> cand = d_base;
                    if (append_repair_to_dag(cand, rr.steps, p.value_limit)) {
                        bool imp = false, spw = false;
                        if (commit_dag(cand, 0.0, false, imp, spw, false)) {
                            any_imp = true;
                            info = analyze_dag(p, D_work);
                        }
                    }
                }
            }
            if (!any_imp) break;
        }
    }

    const auto p3a_now = std::chrono::steady_clock::now();
    const double p3_rem = std::max(0.0, std::chrono::duration<double>(basin_deadline - p3a_now).count());
    const auto sweep_dl = p3a_now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                        std::chrono::duration<double>(p3_rem * 0.58));

    // Phase 3A: Heavy-Leaf search_hybrid_full Sweep + Single DomCone Sweep
    for (int pass = 0; pass < 2 && std::chrono::steady_clock::now() < sweep_dl; ++pass) {
        bool any_imp = false;
        DagInfo info = analyze_dag(p, D_work);
        std::vector<int> heavy;
        for (int k = 0; k < info.NT; ++k) if (info.excl_cost[k] >= 4 && info.tnode[k] >= n_sv) heavy.push_back(k);
        std::sort(heavy.begin(), heavy.end(), [&](int a, int b) {
            return (info.excl_cost[a] != info.excl_cost[b]) ? (info.excl_cost[a] > info.excl_cost[b]) : (info.targets[a] > info.targets[b]);
        });
        for (int ti : heavy) {
            if (std::chrono::steady_clock::now() >= sweep_dl) break;
            if (ti >= info.NT || info.excl_cost[ti] < 4) continue;
            u64 vb = dag_version;
            auto sdl = std::min(sweep_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(pass == 0 ? 110 : 180));
            if (try_single_target(ti, info, 0.0, false, sdl, pass > 0)) any_imp = true;
            if (dag_version != vb) info = analyze_dag(p, D_work);
        }
        if (!any_imp) break;
    }

    if (opts.enable_dom_collapse && std::chrono::steady_clock::now() < sweep_dl) {
        DagInfo info = analyze_dag(p, D_work);
        struct DC { int u, g, d; };
        std::vector<DC> dcands;
        for (int u = n_sv; u < info.N; ++u) {
            PostDomCone c = compute_post_dom_cone(D_work, info, u);
            if (c.dom_gain >= 3) dcands.push_back(DC{u, c.dom_gain, c.deps});
        }
        std::sort(dcands.begin(), dcands.end(), [](const DC& a, const DC& b) {
            return (a.g != b.g) ? (a.g > b.g) : (a.d > b.d);
        });
        for (size_t i = 0; i < std::min<size_t>(dcands.size(), 12) && std::chrono::steady_clock::now() < sweep_dl; ++i) {
            if (dcands[i].u >= static_cast<int>(D_work.size())) continue;
            u64 vb = dag_version;
            auto sdl = std::min(sweep_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(250));
            try_single_dom(dcands[i].u, info, 0.0, false, sdl, false);
            if (dag_version != vb) { info = analyze_dag(p, D_work); break; }
        }
    }

    // Phase 3B: Parasitic Chokepoint Sweep (Mode A + Mode B)
    if (opts.enable_chokepoint && std::chrono::steady_clock::now() < sweep_dl) {
        DagInfo info = analyze_dag(p, D_work);
        auto clusters = find_parasitic_clusters(info);
        for (size_t ci = 0; ci < std::min<size_t>(clusters.size(), 6) && std::chrono::steady_clock::now() < sweep_dl; ++ci) {
            u64 vb = dag_version;
            auto sdl = std::min(sweep_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(450));
            try_choke(clusters[ci], info, 0.0, false, sdl);
            if (dag_version != vb) break;
        }
    }

    // Phase 3C: Move 5 Detach-and-Flip Sweep
    if (opts.enable_detach_flip && std::chrono::steady_clock::now() < sweep_dl) {
        DagInfo info = analyze_dag(p, D_work);
        struct LC { int u, g, nr; };
        std::vector<LC> lcands;
        for (int k = 0; k < info.NT; ++k) {
            int u = info.tnode[k];
            if (u < n_sv || info.excl_cost[k] != 0) continue;
            int nr = popcount128(info.reach_mask[u]) - 1;
            if (nr < 1 || nr > 5) continue;
            PostDomCone c = compute_post_dom_cone(D_work, info, u);
            if (c.dom_gain >= 5) lcands.push_back(LC{u, c.dom_gain, nr});
        }
        std::sort(lcands.begin(), lcands.end(), [](const LC& a, const LC& b) {
            return (a.g != b.g) ? (a.g > b.g) : (a.nr < b.nr);
        });
        for (size_t i = 0; i < std::min<size_t>(lcands.size(), 5) && std::chrono::steady_clock::now() < sweep_dl; ++i) {
            if (lcands[i].u >= static_cast<int>(D_work.size())) continue;
            u64 vb = dag_version;
            auto sdl = std::min(sweep_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(400));
            try_detach(lcands[i].u, info, 5, 0.0, false, true, sdl);
            if (dag_version != vb) break;
        }
    }

    // Phase 3D: Adaptive SA Polish (--sa-iters, default 120)
    const int max_iters = std::max(0, opts.sa_iters);
    const double T_start = 1.1, T_end = 0.05;
    int stag = 0;
    u64 last_ver = 0;
    std::unordered_set<i64> tried_m1, tried_m2, tried_m5;
    std::unordered_set<u64> tried_choke;

    for (int iter = 0; iter < max_iters && std::chrono::steady_clock::now() < basin_deadline; ++iter) {
        if (dag_version != last_ver) {
            tried_m1.clear(); tried_m2.clear(); tried_m5.clear(); tried_choke.clear();
            last_ver = dag_version;
        }
        if (stag >= 36) break;

        double frac = static_cast<double>(iter) / std::max(1, max_iters - 1);
        double T_temp = T_start * std::pow(T_end / T_start, frac);
        const auto move_dl = std::min(basin_deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(450));
        const int best_before = best_len;
        const int cur_before = cur_compiled_len;
        double r = rng.uniform01();

        if (r < 0.30 && opts.enable_chokepoint) {
            DagInfo info = analyze_dag(p, D_work);
            auto clusters = find_parasitic_clusters(info);
            std::vector<size_t> av;
            for (size_t i = 0; i < clusters.size(); ++i) if (!tried_choke.count(clusters[i].cmask)) av.push_back(i);
            if (!av.empty()) {
                size_t pick = av[static_cast<size_t>(rng.randint(0, static_cast<int>(std::min<size_t>(av.size(), 6)) - 1))];
                tried_choke.insert(clusters[pick].cmask);
                try_choke(clusters[pick], info, T_temp, true, move_dl);
            }
        } else if (r < 0.58) {
            DagInfo info = analyze_dag(p, D_work);
            std::vector<int> cands;
            for (int k = 0; k < info.NT; ++k)
                if (info.excl_cost[k] >= 3 && info.tnode[k] >= n_sv && !tried_m1.count(info.targets[k])) cands.push_back(k);
            if (!cands.empty()) {
                int tot_w = 0; for (int k : cands) tot_w += info.excl_cost[k] * info.excl_cost[k];
                int pick = rng.randint(0, std::max(0, tot_w - 1)), chosen = cands[0];
                for (int k : cands) { pick -= info.excl_cost[k] * info.excl_cost[k]; if (pick < 0) { chosen = k; break; } }
                tried_m1.insert(info.targets[chosen]);
                try_single_target(chosen, info, T_temp, true, move_dl, false);
            }
        } else if (r < 0.80 && opts.enable_dom_collapse) {
            DagInfo info = analyze_dag(p, D_work);
            if (opts.enable_pair_dom && rng.uniform01() < 0.30) {
                std::vector<int> pu;
                for (int u = n_sv; u < info.N; ++u) if (popcount128(info.reach_mask[u]) >= 2 || u < n_sv + 60) pu.push_back(u);
                if (pu.size() >= 2) {
                    int i1 = rng.randint(0, static_cast<int>(pu.size()) - 1);
                    int i2 = rng.randint(0, static_cast<int>(pu.size()) - 2);
                    if (i2 >= i1) ++i2;
                    try_pair_dom(pu[i1], pu[i2], info, T_temp, true, move_dl);
                }
            } else {
                std::vector<std::pair<int, int>> cands;
                for (int u = n_sv; u < info.N; ++u) {
                    if (tried_m2.count(static_cast<i64>(D_work[u].val))) continue;
                    PostDomCone c = compute_post_dom_cone(D_work, info, u);
                    if (c.dom_gain >= 3) cands.push_back({u, c.dom_gain * c.dom_gain + c.deps * 4});
                }
                if (!cands.empty()) {
                    int tw = 0; for (auto& cw : cands) tw += cw.second;
                    int pick = rng.randint(0, std::max(0, tw - 1)), cu = cands[0].first;
                    for (auto& cw : cands) { pick -= cw.second; if (pick < 0) { cu = cw.first; break; } }
                    tried_m2.insert(static_cast<i64>(D_work[cu].val));
                    try_single_dom(cu, info, T_temp, true, move_dl, false);
                }
            }
        } else if (opts.enable_detach_flip) {
            DagInfo info = analyze_dag(p, D_work);
            std::vector<std::pair<int, int>> cands;
            for (int k = 0; k < info.NT; ++k) {
                int u = info.tnode[k];
                if (u < n_sv || info.excl_cost[k] != 0 || tried_m5.count(static_cast<i64>(D_work[u].val))) continue;
                int nr = popcount128(info.reach_mask[u]) - 1;
                if (nr < 1 || nr > 6) continue;
                PostDomCone c = compute_post_dom_cone(D_work, info, u);
                if (c.dom_gain >= 5) cands.push_back({u, c.dom_gain * c.dom_gain + (7 - nr) * 8});
            }
            if (!cands.empty()) {
                int tw = 0; for (auto& cw : cands) tw += cw.second;
                int pick = rng.randint(0, std::max(0, tw - 1)), cu = cands[0].first;
                for (auto& cw : cands) { pick -= cw.second; if (pick < 0) { cu = cw.first; break; } }
                tried_m5.insert(static_cast<i64>(D_work[cu].val));
                try_detach(cu, info, 6, T_temp, true, true, move_dl);
            }
        }
        (void)unpin_thresh;
        if (best_len < best_before || cur_compiled_len < cur_before) stag = 0;
        else ++stag;
    }
    if (!basin_best_prog.empty()) {
        archive_collector.submit_program(p, basin_best_prog, basin_tag, best_len);
    }
    if (opts.debug_stats) {
        std::cerr << "    -> polished(" << basin_tag << "): end_len=" << cur_compiled_len
                  << " best_len=" << best_len << "\n";
    }
}

// ============================================================================

// ============================================================================
// 8. Upgrade 1: Algebraic Target-Graph, Hidden-Ancestor p/q Peeler &
//    Acyclic Minimum-Cost Arborescence Plan Selector
// ============================================================================

enum ArborEdgeKind : uint8_t {
    AE_ADD = 0,   // to = u + r (r > 0)
    AE_MUL = 1,   // to = q * u + r (q >= 2, r signed)
    AE_RAT = 2,   // to = q * H + r (u is virtual hidden ancestor H or H_grand, q >= 1, r signed)
    AE_TRI = 3,   // to = u + u2 + r (u < u2 < to, r signed)
    AE_GCD = 4,   // to = q * G (u is virtual GCD hub G, q >= 2, r = 0)
    AE_DIFF = 5,  // to = u + q * u2 (u is target Ti < to, u2 is virtual G_diff hub, 1 <= q <= 64, r = 0)
    AE_WTRI = 6,  // wc * to = (+wa*u + wb*u2) | (wb*u2 - wa*u) | (wa*u - wb*u2) + r (val(u) < val(u2) < val(to))
};

static inline bool is_two_parent_edge(ArborEdgeKind k) {
    return k == AE_TRI || k == AE_DIFF || k == AE_WTRI;
}

struct ArborNode {
    i64 val = 0;
    bool is_target = false;
    bool is_virtual = false;
    uint8_t virt_kind = 0;  // 0: target, 1: L1 CF-RAT H, 2: GCD hub G, 3: L2 Grandparent H_grand, 4: Diff-GCD hub G_diff
    int target_idx = -1;    // 0..NT-1 if target
    int coverage = 0;       // number of targets covered (for virtual nodes)
    u64 cov_tmask = 0;      // bitmask of covered targets < 64
    int synth_est = INF_INT;
    std::vector<RepairStep> gcd_sv_steps;
};

struct ArborEdge {
    int u = -1;
    int u2 = -1;            // second parent for AE_TRI, AE_DIFF (G_diff hub), and AE_WTRI
    int to = -1;
    ArborEdgeKind kind = AE_ADD;
    i64 q = 1;
    i64 r = 0;              // signed: to = q * val(u) + r, val(u) + val(u2) + r, val(u) + q * val(u2), or W-TRI residual
    i64 wa = 1;             // AE_WTRI: positive coeff of u (val(u) < val(u2) < val(to))
    i64 wb = 1;             // AE_WTRI: positive coeff of u2
    i64 wc = 1;             // AE_WTRI: positive exact divisor on to (>= 1)
    uint8_t wtri_sign = 0;  // AE_WTRI: 0 => wa*u + wb*u2 + r, 1 => wb*u2 - wa*u + r, 2 => wa*u - wb*u2 + r
    bool use_factored = false;
    i64 k_shift = 0;        // to = q * (val(u) + k_shift) + r_shift
    i64 r_shift = 0;
    double raw_cost = 1e9;
    double tight_cost = 1e9;
    bool is_tight = false;
};

struct ArborGraph {
    int NT = 0;
    std::vector<ArborNode> nodes;                  // 0..NT-1 targets (sorted asc), NT..M-1 virtuals
    std::unordered_map<i64, int> val_to_node;
    std::vector<ArborEdge> edges;
    std::vector<std::vector<int>> in_edges;        // per node
    std::vector<std::vector<int>> out_edges;       // per node
    std::unordered_map<i64, int> atom_freq;        // frequency of {q, |r|} across candidate edges
    std::vector<i64> diff_gcd_hubs;                // harvested Affine Diff-GCD hubs G_diff
    int num_l1_rat = 0;
    int num_l2_grand = 0;
    int num_diff_gcd = 0;
    int num_wtri = 0;
    int num_wtri_div = 0;
    int num_wtri_lll = 0;
};

struct ArborPlan {
    int plan_id = 0;
    std::string name;
    bool is_tight_plan = false;
    std::vector<uint8_t> active_node;   // size = M (all targets=1, selected virtuals=1)
    std::vector<int> chosen_in_edge;    // size = M (-1 if root/independent)
    int num_covered_targets = 0;
    int num_active_virtuals = 0;
    double total_est_saving = 0.0;
    u64 signature = 0;
};

static inline double arbor_op_est(i64 x, const std::unordered_set<i64>& sv_set,
                                  const BootstrapCatalog& boot) {
    if (x == 0) return 0.0;
    i64 ax = (x >= 0) ? x : -x;
    if (sv_set.count(ax)) return 0.0;
    int bl = bitlen64(ax);
    double rich_est = (bl <= 6) ? 1.0 : (1.0 + static_cast<double>(bl - 6) / 6.5);
    if (ax <= BootstrapCatalog::MAX_VAL && boot.has(ax)) {
        return std::min(static_cast<double>(boot.cost_est(ax)), rich_est + 0.6);
    }
    return rich_est;
}

static inline double arbor_indep_thresh(i64 val, const BootstrapCatalog& boot, bool strict_tight) {
    int bl = bitlen64(val);
    if (val <= BootstrapCatalog::MAX_VAL && boot.has(val)) {
        return std::max(1.5, static_cast<double>(boot.cost_est(val)) - 0.1);
    }
    if (strict_tight) {
        return (bl <= 45) ? 5.0 : 6.0;
    }
    return (bl <= 45) ? 6.5 : 8.0;
}

static void score_arbor_edge(ArborEdge& e, i64 u_val, i64 vl,
                             const std::unordered_set<i64>& sv_set,
                             const BootstrapCatalog& boot,
                             i64 u2_val = 0) {
    e.use_factored = false;
    e.k_shift = 0;
    e.r_shift = e.r;
    if (e.kind == AE_ADD) {
        i64 ar = std::abs(e.r);
        e.raw_cost = 1.0 + arbor_op_est(ar, sv_set, boot);
        e.is_tight = (ar <= (1LL << 18));
        e.tight_cost = e.raw_cost;
        return;
    }
    if (e.kind == AE_TRI) {
        i64 ar = std::abs(e.r);
        e.raw_cost = 1.0 + (ar == 0 ? 0.0 : (1.0 + arbor_op_est(ar, sv_set, boot)));
        e.is_tight = (ar <= (1LL << 18));
        e.tight_cost = e.raw_cost;
        return;
    }
    if (e.kind == AE_WTRI) {
        auto cost_mul = [&](i64 m) -> double {
            if (m <= 1) return 0.0;
            if (m == 2) return 1.0;
            if (m == 3) return sv_set.count(3) ? 1.0 : std::min(2.0, 1.0 + arbor_op_est(3, sv_set, boot));
            if (m == 4) return sv_set.count(4) ? 1.0 : std::min(2.0, 1.0 + arbor_op_est(4, sv_set, boot));
            if (m == 8) return sv_set.count(8) ? 1.0 : std::min(3.0, 1.0 + arbor_op_est(8, sv_set, boot));
            return 1.0 + arbor_op_est(m, sv_set, boot);
        };
        i64 ar = std::abs(e.r);
        double r_cost = (ar == 0) ? 0.0 : (1.0 + arbor_op_est(ar, sv_set, boot));
        double div_cost = (e.wc <= 1) ? 0.0 : (1.0 + arbor_op_est(e.wc, sv_set, boot));
        double base_c = 1e9;
        i64 g = fast_gcd(e.wa, e.wb);
        if (e.wtri_sign == 0) {
            if ((e.wa == 2 && e.wb == 1) || (e.wa == 1 && e.wb == 2)) {
                base_c = 2.0;
            }
            if (g > 1) {
                i64 a2 = e.wa / g, b2 = e.wb / g;
                double inner_c = (a2 == 1 && b2 == 1) ? 1.0 : (1.0 + cost_mul(a2) + cost_mul(b2));
                base_c = std::min(base_c, inner_c + cost_mul(g));
                if (ar > 0 && (ar % g) == 0) {
                    r_cost = std::min(r_cost, 1.0 + arbor_op_est(ar / g, sv_set, boot));
                }
            }
            base_c = std::min(base_c, 1.0 + cost_mul(e.wa) + cost_mul(e.wb));
            if (e.wa != e.wb) {
                i64 mn = std::min(e.wa, e.wb), df = std::abs(e.wa - e.wb);
                base_c = std::min(base_c, 2.0 + cost_mul(mn) + cost_mul(df));
            }
        } else if (e.wtri_sign == 1) {
            if (e.wb == 2 && e.wa == 1) {
                base_c = 2.0;
            } else if (e.wb > e.wa) {
                base_c = std::min(base_c, 2.0 + cost_mul(e.wb - e.wa) + cost_mul(e.wa));
            } else if (e.wb < e.wa) {
                base_c = std::min(base_c, 2.0 + cost_mul(e.wa) + cost_mul(e.wa - e.wb));
            }
            if (g > 1) {
                i64 a2 = e.wa / g, b2 = e.wb / g;
                double inner_c = (a2 == 1 && b2 == 1) ? 1.0 : (1.0 + cost_mul(b2) + cost_mul(a2));
                base_c = std::min(base_c, inner_c + cost_mul(g));
                if (ar > 0 && (ar % g) == 0) {
                    r_cost = std::min(r_cost, 1.0 + arbor_op_est(ar / g, sv_set, boot));
                }
            }
            if (u2_val <= 0 || static_cast<i128>(e.wb) * static_cast<i128>(u2_val) <= static_cast<i128>(vl)) {
                base_c = std::min(base_c, 1.0 + cost_mul(e.wb) + cost_mul(e.wa));
            }
        } else {
            if (e.wa > e.wb) {
                base_c = std::min(base_c, 2.0 + cost_mul(e.wa - e.wb) + cost_mul(e.wb));
            }
            if (g > 1) {
                i64 a2 = e.wa / g, b2 = e.wb / g;
                double inner_c = 1.0 + cost_mul(a2) + cost_mul(b2);
                base_c = std::min(base_c, inner_c + cost_mul(g));
                if (ar > 0 && (ar % g) == 0) {
                    r_cost = std::min(r_cost, 1.0 + arbor_op_est(ar / g, sv_set, boot));
                }
            }
            if (u_val <= 0 || static_cast<i128>(e.wa) * static_cast<i128>(u_val) <= static_cast<i128>(vl)) {
                base_c = std::min(base_c, 1.0 + cost_mul(e.wa) + cost_mul(e.wb));
            }
        }
        if (base_c > 1e8) base_c = 6.0;
        e.raw_cost = base_c + r_cost + div_cost;
        i64 max_cf = std::max(e.wa, std::max(e.wb, e.wc));
        e.is_tight = (ar <= (1LL << 18)) && (max_cf <= 8 || ar <= 256);
        e.tight_cost = e.raw_cost;
        return;
    }
    if (e.kind == AE_GCD) {
        double cq = (e.q <= 2) ? 0.0 : arbor_op_est(e.q, sv_set, boot);
        e.raw_cost = 1.0 + cq;
        e.is_tight = (e.q <= 2048);
        e.tight_cost = e.raw_cost;
        return;
    }
    if (e.kind == AE_DIFF) {
        double cq = (e.q <= 2) ? 0.0 : arbor_op_est(e.q, sv_set, boot);
        double mul_op = (e.q <= 1) ? 0.0 : 1.0;
        e.raw_cost = 1.0 + mul_op + cq;
        e.is_tight = (e.q <= 64);
        e.tight_cost = e.raw_cost;
        return;
    }
    // AE_MUL or AE_RAT: evaluate direct q*u + r AND factored-shift q*(u + k) + r'
    double cq = (e.q <= 1) ? 0.0 : ((e.q == 2) ? 0.0 : arbor_op_est(e.q, sv_set, boot));
    double mul_op = (e.q <= 1) ? 0.0 : 1.0;
    i64 ar = std::abs(e.r);
    double direct_c = mul_op + cq + (ar == 0 ? 0.0 : (1.0 + arbor_op_est(ar, sv_set, boot)));
    e.raw_cost = direct_c;
    bool direct_tight = (e.q <= 2048 && ar <= (1LL << 18)) ||
                        (e.kind == AE_RAT && e.q <= 4096 && ar <= 64);

    if (e.q >= 2 && e.r != 0) {
        i64 k = (e.r >= 0) ? ((e.r + e.q / 2) / e.q) : -(((-e.r) + e.q / 2) / e.q);
        if (k != 0) {
            i128 uk = static_cast<i128>(u_val) + static_cast<i128>(k);
            i128 rp128 = static_cast<i128>(e.r) - static_cast<i128>(k) * static_cast<i128>(e.q);
            if (uk >= 1 && uk <= static_cast<i128>(vl) &&
                static_cast<i128>(e.q) * uk <= static_cast<i128>(vl)) {
                i64 rp = static_cast<i64>(rp128);
                double fac_c = 1.0 + arbor_op_est(std::abs(k), sv_set, boot) +
                               mul_op + cq +
                               (rp == 0 ? 0.0 : (1.0 + arbor_op_est(std::abs(rp), sv_set, boot)));
                if (fac_c + 1e-6 < direct_c) {
                    e.use_factored = true;
                    e.k_shift = k;
                    e.r_shift = rp;
                    e.raw_cost = fac_c;
                }
            }
        }
    }
    i64 eff_r = e.use_factored ? std::max(std::abs(e.k_shift), std::abs(e.r_shift)) : ar;
    e.is_tight = direct_tight || (e.q <= 2048 && eff_r <= (1LL << 18)) ||
                 (e.kind == AE_RAT && e.q <= 4096 && eff_r <= 64);
    e.tight_cost = e.raw_cost;
}

// Exact __int128 Euclidean continued-fraction convergent generator on Tj / Ti (2 <= p < q <= max_pq).
// Also inspects v1-range semi-convergents (p <= 14, q <= 28) so small-target v1 edges are never missed.
template <typename Callback>
static inline void for_each_cf_convergent(i64 Ti, i64 Tj, i64 max_pq, Callback&& on_pq) {
    if (Ti < 4 || Tj <= Ti) return;
    if (static_cast<i128>(Tj) >= static_cast<i128>(max_pq) * static_cast<i128>(Ti)) return;

    i64 a = Tj;
    i64 b = Ti;
    i64 q_m2 = 0, q_m1 = 1;
    i64 p_m2 = 1, p_m1 = 0;

    while (b > 0) {
        i64 c = a / b;
        i64 rem = a % b;

        // Check v1-range semi-convergents (p <= 14, q <= 28) if reachable from current step
        if (p_m1 >= 1 && q_m1 >= 1 && p_m1 <= 14 && q_m1 <= 28 && c >= 2) {
            for (i64 t = 1; t < c && t <= 28; ++t) {
                i128 qs = static_cast<i128>(t) * q_m1 + q_m2;
                i128 ps = static_cast<i128>(t) * p_m1 + p_m2;
                if (ps > 14 || qs > 28) break;
                if (ps >= 2 && ps < qs) {
                    on_pq(static_cast<i64>(ps), static_cast<i64>(qs));
                }
            }
        }

        i128 q_cur = static_cast<i128>(c) * q_m1 + q_m2;
        i128 p_cur = static_cast<i128>(c) * p_m1 + p_m2;
        if (q_cur > max_pq || p_cur > max_pq) break;

        i64 qk = static_cast<i64>(q_cur);
        i64 pk = static_cast<i64>(p_cur);
        if (pk >= 2 && pk < qk) {
            on_pq(pk, qk);
        }
        q_m2 = q_m1; q_m1 = qk;
        p_m2 = p_m1; p_m1 = pk;
        a = b;
        b = rem;
    }
}

struct DiffGcdHubCand {
    i64 G = 0;
    int all_div_pairs = 0;
    int small_k_pairs = 0;
    int spanned_targets = 0;
    u64 span_mask = 0;
    int scost = INF_INT;
    double score = -1e18;
    std::vector<RepairStep> sv_steps;
    std::vector<std::tuple<int, int, i64>> edges;  // (i, j, k) with Tj = Ti + k * G
};

// Upgrade 3 (Signal C): Affine Diff-GCD Grid Scanner
// Collects smallest <= 96 pairwise diffs >= 1024, computes pairwise gcd >= 1024,
// and harvests top <= 4 hubs G_diff spanning >= 3 pairs (or >= 3 small-k <= 64 pairs).
static std::vector<DiffGcdHubCand> extract_affine_diff_gcds(
    const Puzzle& p, const std::vector<i64>& uniq_t,
    const std::unordered_set<i64>& sv_set, const std::unordered_map<i64, int>& val_to_node,
    const BootstrapCatalog& boot, DeepCongWorkspace& sv_ws, FactorCache& fcache) {

    std::vector<DiffGcdHubCand> out;
    const int NT = static_cast<int>(uniq_t.size());
    const i64 vl = p.value_limit;
    if (NT < 3) return out;

    struct DiffRec { i64 d; int i; int j; };
    std::vector<DiffRec> diffs;
    diffs.reserve(static_cast<size_t>(NT * (NT - 1) / 2));
    for (int i = 0; i < NT; ++i) {
        for (int j = i + 1; j < NT; ++j) {
            i64 d = uniq_t[static_cast<size_t>(j)] - uniq_t[static_cast<size_t>(i)];
            if (d >= 1024) diffs.push_back(DiffRec{d, i, j});
        }
    }
    if (diffs.size() < 2) return out;
    std::sort(diffs.begin(), diffs.end(), [](const DiffRec& a, const DiffRec& b) {
        if (a.d != b.d) return a.d < b.d;
        if (a.i != b.i) return a.i < b.i;
        return a.j < b.j;
    });
    if (diffs.size() > 96) diffs.resize(96);

    std::unordered_map<i64, int> g_hits;
    g_hits.reserve(256);
    for (size_t a = 0; a < diffs.size(); ++a) {
        // Also allow exact repeated diff d itself (if a diff repeats >= 3 times!)
        ++g_hits[diffs[a].d];
        for (size_t b = a + 1; b < diffs.size(); ++b) {
            i64 g = fast_gcd(diffs[a].d, diffs[b].d);
            if (g >= 1024 && g <= vl) {
                ++g_hits[g];
            }
        }
    }

    std::vector<i64> g_cands;
    g_cands.reserve(g_hits.size());
    for (const auto& [g, cnt] : g_hits) {
        if (cnt >= 2 && !sv_set.count(g) && !val_to_node.count(g)) {
            g_cands.push_back(g);
        }
    }
    if (g_cands.empty()) return out;

    std::vector<DagNode> sv_dag;
    sv_dag.reserve(p.starting_values.size());
    for (i64 s : p.starting_values) sv_dag.push_back(DagNode{static_cast<u64>(s), 0, 0, OP_INPUT});
    sv_ws.build_from_dag(p, sv_dag);

    std::vector<DiffGcdHubCand> cands;
    cands.reserve(g_cands.size());
    for (i64 g : g_cands) {
        int all_div = 0;
        int small_k = 0;
        u64 smask = 0;
        std::vector<std::vector<std::pair<i64, int>>> in_for_j(static_cast<size_t>(NT));
        for (int i = 0; i < NT; ++i) {
            const i64 Ti = uniq_t[static_cast<size_t>(i)];
            for (int j = i + 1; j < NT; ++j) {
                const i64 d = uniq_t[static_cast<size_t>(j)] - Ti;
                if ((d % g) != 0) continue;
                ++all_div;
                i64 k = d / g;
                if (k >= 1 && k <= 64 && static_cast<i128>(k) * g <= static_cast<i128>(vl)) {
                    ++small_k;
                    if (i < 64) smask |= (1ULL << i);
                    if (j < 64) smask |= (1ULL << j);
                    in_for_j[static_cast<size_t>(j)].push_back({k, i});
                }
            }
        }
        int spanned = popcount64(smask);
        bool qualifies = (all_div >= 3 && small_k >= 2 && spanned >= 3) ||
                         (small_k >= 3 && spanned >= 3);
        if (!qualifies) continue;

        auto st = synthesize_value_minimal(g, sv_ws, boot, fcache, false);
        int scost = st.empty() ? std::max(4, bitlen64(g) / 4 + 2) : static_cast<int>(st.size());
        if (scost > 18) continue;

        DiffGcdHubCand hc;
        hc.G = g;
        hc.all_div_pairs = all_div;
        hc.small_k_pairs = small_k;
        hc.spanned_targets = spanned;
        hc.span_mask = smask;
        hc.scost = scost;
        hc.sv_steps = std::move(st);
        for (int j = 0; j < NT; ++j) {
            auto& vec = in_for_j[static_cast<size_t>(j)];
            if (vec.empty()) continue;
            std::sort(vec.begin(), vec.end());
            size_t lim = std::min<size_t>(vec.size(), 3);
            for (size_t xi = 0; xi < lim; ++xi) {
                hc.edges.emplace_back(vec[xi].second, j, vec[xi].first);
            }
        }
        if (hc.edges.size() < 2) continue;
        hc.score = static_cast<double>(hc.spanned_targets) * static_cast<double>(bitlen64(g)) +
                   8.0 * static_cast<double>(std::min(hc.small_k_pairs, 16)) -
                   4.5 * static_cast<double>(hc.scost);
        cands.push_back(std::move(hc));
    }

    std::sort(cands.begin(), cands.end(), [](const DiffGcdHubCand& a, const DiffGcdHubCand& b) {
        if (a.spanned_targets != b.spanned_targets) return a.spanned_targets > b.spanned_targets;
        if (std::abs(a.score - b.score) > 1e-6) return a.score > b.score;
        return a.G < b.G;
    });

    for (auto& hc : cands) {
        if (out.size() >= 4) break;
        bool dup = false;
        for (const auto& ex : out) {
            if ((hc.span_mask & ~ex.span_mask) == 0ULL &&
                (ex.G % hc.G == 0 || hc.G % ex.G == 0)) {
                dup = true;
                break;
            }
        }
        if (!dup) out.push_back(std::move(hc));
    }
    return out;
}

// ============================================================================
// Upgrade 1 (cpp_arbor v3): Exact W-TRI Scanner + Exact-Division Orientation
//                           + Bounded 3D-LLL Linear Relations
// ============================================================================

static void run_3d_lll_on_triple(
    i64 U, i64 V, i64 Tk,
    std::vector<std::tuple<i64, i64, i64, i64>>& out_vecs) {

    // Basis rows r in {0, 1, 2}: integer coeffs c[r][0..2] and exact linear comb val[r] = c0*U + c1*V + c2*Tk
    // 4D lattice vector b[r] = (S*c[r][0], S*c[r][1], S*c[r][2], val[r]).
    const i64 S = std::max<i64>(256LL, Tk >> 27);
    const long double ldS = static_cast<long double>(S);

    i128 c[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    i128 val[3] = {static_cast<i128>(U), static_cast<i128>(V), static_cast<i128>(Tk)};

    long double gs[3][4];
    long double mu[3][3];
    long double norm2[3];

    auto recompute_gs = [&]() {
        for (int i = 0; i < 3; ++i) {
            long double bi[4] = {
                ldS * static_cast<long double>(c[i][0]),
                ldS * static_cast<long double>(c[i][1]),
                ldS * static_cast<long double>(c[i][2]),
                static_cast<long double>(val[i])
            };
            for (int d = 0; d < 4; ++d) gs[i][d] = bi[d];
            for (int j = 0; j < i; ++j) {
                mu[i][j] = 0.0L;
                if (norm2[j] > 1e-18L) {
                    long double dot = 0.0L;
                    for (int d = 0; d < 4; ++d) dot += bi[d] * gs[j][d];
                    mu[i][j] = dot / norm2[j];
                    for (int d = 0; d < 4; ++d) gs[i][d] -= mu[i][j] * gs[j][d];
                }
            }
            long double n2 = 0.0L;
            for (int d = 0; d < 4; ++d) n2 += gs[i][d] * gs[i][d];
            norm2[i] = n2;
        }
    };

    recompute_gs();
    int k = 1;
    int iters = 0;
    while (k < 3 && iters < 25) {
        ++iters;
        bool changed = false;
        for (int j = k - 1; j >= 0; --j) {
            if (std::fabsl(mu[k][j]) > 0.5L) {
                long double mq = std::nearbyintl(mu[k][j]);
                if (std::fabsl(mq) > 1e15L) continue;
                i128 q = static_cast<i128>(static_cast<i64>(mq));
                if (q != 0) {
                    for (int m = 0; m < 3; ++m) c[k][m] -= q * c[j][m];
                    val[k] -= q * val[j];
                    changed = true;
                }
            }
        }
        if (changed) recompute_gs();

        if (norm2[k] < (0.75L - mu[k][k - 1] * mu[k][k - 1]) * norm2[k - 1]) {
            for (int m = 0; m < 3; ++m) std::swap(c[k][m], c[k - 1][m]);
            std::swap(val[k], val[k - 1]);
            recompute_gs();
            k = std::max(1, k - 1);
        } else {
            ++k;
        }
    }

    auto test_vec = [&](i128 ca, i128 cb, i128 cc, i128 err128) {
        if (ca == 0 || cb == 0 || cc == 0) return;
        auto abs128 = [](i128 x) -> u128 { return (x >= 0) ? static_cast<u128>(x) : static_cast<u128>(-x); };
        u128 aa = abs128(ca), ab = abs128(cb), ac = abs128(cc);
        u128 M = std::max(aa, std::max(ab, ac));
        if (M < 7 || M > 16) return;
        u128 aerr = abs128(err128);
        if (aerr > (1ULL << 20)) return;
        // Strict Minkowski guard: M^2 * max(1, err) * 4096 < Tk
        u128 guard_lhs = M * M * std::max<u128>(1, aerr) * static_cast<u128>(4096);
        if (guard_lhs >= static_cast<u128>(Tk)) return;
        // Verify exact identity ca*U + cb*V + cc*Tk == err128
        i128 chk = ca * static_cast<i128>(U) + cb * static_cast<i128>(V) + cc * static_cast<i128>(Tk);
        if (chk != err128) return;
        out_vecs.emplace_back(static_cast<i64>(ca), static_cast<i64>(cb),
                              static_cast<i64>(cc), static_cast<i64>(err128));
    };

    for (int r = 0; r < 3; ++r) {
        test_vec(c[r][0], c[r][1], c[r][2], val[r]);
    }
    for (int r1 = 0; r1 < 3; ++r1) {
        for (int r2 = r1 + 1; r2 < 3; ++r2) {
            test_vec(c[r1][0] + c[r2][0], c[r1][1] + c[r2][1], c[r1][2] + c[r2][2], val[r1] + val[r2]);
            test_vec(c[r1][0] - c[r2][0], c[r1][1] - c[r2][1], c[r1][2] - c[r2][2], val[r1] - val[r2]);
        }
    }
}

static void extract_wtri_edges(
    const Puzzle& p,
    const std::vector<i64>& uniq_t,
    const std::vector<int>& l1_rat_node_ids,
    const std::unordered_set<i64>& sv_set,
    const BootstrapCatalog& boot,
    int cur_len,
    ArborGraph& ag) {

    const int NT = ag.NT;
    const i64 vl = p.value_limit;
    if (NT < 3) return;

    static constexpr u64 MAX_WTRI_R = (1ULL << 20);

    // Parent pool: all NT targets + optionally top Layer-1 CF-RAT ancestors (total <= 40), sorted by val asc
    std::vector<int> pool;
    pool.reserve(40);
    for (int i = 0; i < NT; ++i) pool.push_back(i);
    if (static_cast<int>(pool.size()) < 40 && !l1_rat_node_ids.empty()) {
        int room = 40 - static_cast<int>(pool.size());
        int take = std::min(room, std::min(8, static_cast<int>(l1_rat_node_ids.size())));
        for (int i = 0; i < take; ++i) pool.push_back(l1_rat_node_ids[static_cast<size_t>(i)]);
    }
    std::sort(pool.begin(), pool.end(), [&](int a, int b) {
        if (ag.nodes[static_cast<size_t>(a)].val != ag.nodes[static_cast<size_t>(b)].val) {
            return ag.nodes[static_cast<size_t>(a)].val < ag.nodes[static_cast<size_t>(b)].val;
        }
        return a < b;
    });

    struct WtriCand {
        ArborEdge edge;
        bool is_lll = false;
    };
    std::vector<std::vector<WtriCand>> cands_per_t(static_cast<size_t>(NT));

    auto try_register_wtri = [&](int u_id, int u2_id, int to_k,
                                 i64 wa, i64 wb, i64 wc, uint8_t wsign, i128 r128, bool is_lll) {
        if (to_k < 0 || to_k >= NT) return;
        const i64 U = ag.nodes[static_cast<size_t>(u_id)].val;
        const i64 V = ag.nodes[static_cast<size_t>(u2_id)].val;
        const i64 Tk = uniq_t[static_cast<size_t>(to_k)];
        // Strict value-ordered acyclicity: val(u) < val(u2) < val(to)
        if (!(U < V && V < Tk)) return;
        if (wa < 1 || wb < 1 || wc < 1) return;

        // Reduce common divisor g = gcd(wa, wb, wc) if g > 1 and r % g == 0
        i64 g_all = fast_gcd(fast_gcd(wa, wb), wc);
        if (g_all > 1) {
            if ((r128 % static_cast<i128>(g_all)) != 0) return;
            wa /= g_all;
            wb /= g_all;
            wc /= g_all;
            r128 /= static_cast<i128>(g_all);
        }
        // Keep existing AE_TRI for unit (1,1,1) sum
        if (wsign == 0 && wa == 1 && wb == 1 && wc == 1) return;

        u128 ar128 = (r128 >= 0) ? static_cast<u128>(r128) : static_cast<u128>(-r128);
        if (ar128 > MAX_WTRI_R) return;
        const i64 r_val = static_cast<i64>(r128);
        const u64 ar = static_cast<u64>(ar128);
        const int bl_k = bitlen64(Tk);
        // Anti-noise residual guard: |r| == 0 OR (|r| <= 2^20 AND bitlen(|r|) <= bitlen(T_k) - 18)
        if (ar > 0 && bitlen64(static_cast<i64>(ar)) > bl_k - 18) return;

        // Exact __int128 algebraic identity & exact-division verification
        i128 base128 = 0;
        if (wsign == 0) base128 = static_cast<i128>(wa) * U + static_cast<i128>(wb) * V;
        else if (wsign == 1) base128 = static_cast<i128>(wb) * V - static_cast<i128>(wa) * U;
        else base128 = static_cast<i128>(wa) * U - static_cast<i128>(wb) * V;

        const i128 num128 = base128 + r128;
        const i128 lhs128 = static_cast<i128>(wc) * static_cast<i128>(Tk);
        if (num128 != lhs128 || num128 < 1 || num128 > static_cast<i128>(vl)) return;
        if (wc > 1) {
            if ((num128 % static_cast<i128>(wc)) != 0 || (num128 / static_cast<i128>(wc)) != static_cast<i128>(Tk)) {
                return;
            }
        }

        // Quick feasibility check that at least one overflow-safe materialization path stays within [1, vl]
        bool feas = false;
        if (wsign == 0) {
            i64 g = fast_gcd(wa, wb);
            if (static_cast<i128>(wa) * U <= static_cast<i128>(vl) &&
                static_cast<i128>(wb) * V <= static_cast<i128>(vl)) {
                feas = true;
            } else if (g > 1) {
                i128 inner = static_cast<i128>(wa / g) * U + static_cast<i128>(wb / g) * V;
                if (inner >= 1 && inner <= static_cast<i128>(vl)) feas = true;
            }
        } else if (wsign == 1) {
            if (wb >= wa) {
                // Difference-factor (wb - wa)*V + wa*(V - U)
                if (static_cast<i128>(wb - wa) * V <= static_cast<i128>(vl) &&
                    static_cast<i128>(wa) * (V - U) <= static_cast<i128>(vl)) {
                    feas = true;
                }
            } else {
                // wa*(V - U) - (wa - wb)*V OR direct wb*V - wa*U
                if (static_cast<i128>(wa) * (V - U) <= static_cast<i128>(vl) &&
                    static_cast<i128>(wa - wb) * V <= static_cast<i128>(vl)) {
                    feas = true;
                }
            }
            if (!feas && static_cast<i128>(wb) * V <= static_cast<i128>(vl) &&
                static_cast<i128>(wa) * U <= static_cast<i128>(vl)) {
                feas = true;
            }
        } else {
            if (wa > wb &&
                static_cast<i128>(wa - wb) * U <= static_cast<i128>(vl) &&
                static_cast<i128>(wb) * (V - U) <= static_cast<i128>(vl)) {
                feas = true;
            }
            if (!feas && static_cast<i128>(wa) * U <= static_cast<i128>(vl) &&
                static_cast<i128>(wb) * V <= static_cast<i128>(vl)) {
                feas = true;
            }
        }
        if (!feas) return;

        ArborEdge e;
        e.u = u_id;
        e.u2 = u2_id;
        e.to = to_k;
        e.kind = AE_WTRI;
        e.q = 1;
        e.r = r_val;
        e.wa = wa;
        e.wb = wb;
        e.wc = wc;
        e.wtri_sign = wsign;
        score_arbor_edge(e, U, vl, sv_set, boot, V);

        auto& vec = cands_per_t[static_cast<size_t>(to_k)];
        for (auto& ex : vec) {
            if (ex.edge.u == u_id && ex.edge.u2 == u2_id) {
                double ex_sc = ex.edge.raw_cost - (ex.edge.r == 0 ? 0.6 : (std::abs(ex.edge.r) <= 64 ? 0.3 : 0.0));
                double nw_sc = e.raw_cost - (e.r == 0 ? 0.6 : (std::abs(e.r) <= 64 ? 0.3 : 0.0));
                if (nw_sc + 1e-6 < ex_sc || (std::abs(nw_sc - ex_sc) <= 1e-6 && std::abs(e.r) < std::abs(ex.edge.r))) {
                    ex.edge = std::move(e);
                    ex.is_lll = is_lll;
                }
                return;
            }
        }
        vec.push_back(WtriCand{std::move(e), is_lll});
    };

    // Helper: binary search uniq_t > V around est_tk and test both neighbors
    auto probe_base_for_c = [&](int u_id, int u2_id, i64 V, int start_k,
                                i64 wa, i64 wb, i64 wc, uint8_t wsign, i128 base128) {
        if (start_k >= NT) return;
        const i128 min_base = static_cast<i128>(wc) * static_cast<i128>(V) - static_cast<i128>(MAX_WTRI_R);
        if (base128 <= min_base) return;
        const i128 max_base = static_cast<i128>(vl) + static_cast<i128>(MAX_WTRI_R);
        if (base128 > max_base) return;

        i128 est128 = (base128 + static_cast<i128>(wc) / 2) / static_cast<i128>(wc);
        if (est128 < 1) est128 = 1;
        i64 key = (est128 > static_cast<i128>(vl)) ? vl : static_cast<i64>(est128);
        auto it = std::lower_bound(uniq_t.begin() + start_k, uniq_t.end(), key);
        int k_cands[2] = {-1, -1};
        if (it != uniq_t.end()) k_cands[0] = static_cast<int>(it - uniq_t.begin());
        if (it != uniq_t.begin() + start_k) k_cands[1] = static_cast<int>((it - 1) - uniq_t.begin());
        for (int ci = 0; ci < 2; ++ci) {
            int k = k_cands[ci];
            if (k < start_k || k >= NT) continue;
            i128 num128 = static_cast<i128>(wc) * static_cast<i128>(uniq_t[static_cast<size_t>(k)]);
            if (num128 > static_cast<i128>(vl)) continue;
            i128 r128 = num128 - base128;
            try_register_wtri(u_id, u2_id, k, wa, wb, wc, wsign, r128, false);
        }
    };

    // Forms 1, 2, 3: Exact scan over all pairs (u < u2) in pool across 1 <= a, b <= 6, 1 <= c <= 6
    const size_t PS = pool.size();
    for (size_t pi = 0; pi < PS; ++pi) {
        const int u_id = pool[pi];
        const i64 U = ag.nodes[static_cast<size_t>(u_id)].val;
        for (size_t pj = pi + 1; pj < PS; ++pj) {
            const int u2_id = pool[pj];
            const i64 V = ag.nodes[static_cast<size_t>(u2_id)].val;
            if (V <= U) continue;

            // First target strictly > V
            auto it_start = std::upper_bound(uniq_t.begin(), uniq_t.end(), V);
            if (it_start == uniq_t.end()) break;
            const int start_k = static_cast<int>(it_start - uniq_t.begin());

            for (i64 a = 1; a <= 6; ++a) {
                const i128 aU = static_cast<i128>(a) * U;
                for (i64 b = 1; b <= 6; ++b) {
                    const i128 bV = static_cast<i128>(b) * V;
                    const i64 gab = fast_gcd(a, b);

                    // Form 1 (WTRI_ADD) & Form 3a (WTRI_DIV_ADD): a*U + b*V
                    {
                        const i128 base_add = aU + bV;
                        if (base_add <= static_cast<i128>(vl) + static_cast<i128>(MAX_WTRI_R)) {
                            if (gab == 1 && !(a == 1 && b == 1)) {
                                probe_base_for_c(u_id, u2_id, V, start_k, a, b, 1, 0, base_add);
                            }
                            if (base_add > static_cast<i128>(2) * V - static_cast<i128>(MAX_WTRI_R)) {
                                for (i64 c = 2; c <= 6; ++c) {
                                    if (fast_gcd(gab, c) != 1) continue;
                                    if (base_add <= static_cast<i128>(c) * V - static_cast<i128>(MAX_WTRI_R)) break;
                                    probe_base_for_c(u_id, u2_id, V, start_k, a, b, c, 0, base_add);
                                }
                            }
                        }
                    }

                    // Form 2a (WTRI_SUB) & Form 3b (WTRI_DIV_SUB): b*V - a*U
                    if (bV > aU) {
                        const i128 base_sub = bV - aU;
                        if (base_sub > static_cast<i128>(V) - static_cast<i128>(MAX_WTRI_R) &&
                            base_sub <= static_cast<i128>(vl) + static_cast<i128>(MAX_WTRI_R)) {
                            if (gab == 1) {
                                probe_base_for_c(u_id, u2_id, V, start_k, a, b, 1, 1, base_sub);
                            }
                            if (base_sub > static_cast<i128>(2) * V - static_cast<i128>(MAX_WTRI_R)) {
                                for (i64 c = 2; c <= 6; ++c) {
                                    if (fast_gcd(gab, c) != 1) continue;
                                    if (base_sub <= static_cast<i128>(c) * V - static_cast<i128>(MAX_WTRI_R)) break;
                                    probe_base_for_c(u_id, u2_id, V, start_k, a, b, c, 1, base_sub);
                                }
                            }
                        }
                    }

                    // Form 2b (WTRI_SUB_REV) & Form 3c (WTRI_DIV_SUB_REV): a*U - b*V (when a > b & a*U > b*V)
                    if (a > b && aU > bV) {
                        const i128 base_rev = aU - bV;
                        if (base_rev > static_cast<i128>(V) - static_cast<i128>(MAX_WTRI_R) &&
                            base_rev <= static_cast<i128>(vl) + static_cast<i128>(MAX_WTRI_R)) {
                            if (gab == 1) {
                                probe_base_for_c(u_id, u2_id, V, start_k, a, b, 1, 2, base_rev);
                            }
                            if (base_rev > static_cast<i128>(2) * V - static_cast<i128>(MAX_WTRI_R)) {
                                for (i64 c = 2; c <= 6; ++c) {
                                    if (fast_gcd(gab, c) != 1) continue;
                                    if (base_rev <= static_cast<i128>(c) * V - static_cast<i128>(MAX_WTRI_R)) break;
                                    probe_base_for_c(u_id, u2_id, V, start_k, a, b, c, 2, base_rev);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Form 4: Bounded 3D-LLL Extension (7 <= max(|a|,|b|,|c|) <= 16)
    // Runs on heavy puzzles (cur_len >= 130 && NT >= 12) and medium/large >= 40b puzzles (cur_len >= 100 && NT >= 3)
    if (NT >= 3 && ((cur_len >= 130 && NT >= 12) || (cur_len >= 100 && bitlen64(uniq_t.back()) >= 40))) {
        struct TriplePick {
            int prio = 2;
            int span = 0;
            int bl_diff = 0;
            int bl_k = 0;
            int i = 0, j = 0, k = 0;
        };
        std::vector<TriplePick> picks;
        picks.reserve(128);
        std::unordered_set<u64> seen_tr;

        auto push_pick = [&](int prio, int i, int j, int k) {
            if (!(i < j && j < k)) return;
            int bld = bitlen64(uniq_t[static_cast<size_t>(k)]) - bitlen64(uniq_t[static_cast<size_t>(i)]);
            if (bld > 5) return;
            u64 key = (static_cast<u64>(i) << 20) | (static_cast<u64>(j) << 10) | static_cast<u64>(k);
            if (!seen_tr.insert(key).second) return;
            picks.push_back(TriplePick{prio, k - i, bld, bitlen64(uniq_t[static_cast<size_t>(k)]), i, j, k});
        };

        // Priority 0: Fast O(NT^2 log NT) pre-check for scaled-sum/diff Tk ≈ g*(Ti +- Tj) with 7 <= g <= 16
        for (int i = 0; i < NT; ++i) {
            const i64 Ti = uniq_t[static_cast<size_t>(i)];
            const int bl_i = bitlen64(Ti);
            for (int j = i + 1; j < NT; ++j) {
                const i64 Tj = uniq_t[static_cast<size_t>(j)];
                if (bitlen64(Tj) - bl_i > 5) break;
                const i128 s_sum = static_cast<i128>(Ti) + static_cast<i128>(Tj);
                const i128 s_dif = static_cast<i128>(Tj) - static_cast<i128>(Ti);
                for (i64 g = 7; g <= 16; ++g) {
                    i128 ests[2] = {s_sum * g, s_dif * g};
                    for (int ei = 0; ei < 2; ++ei) {
                        i128 est = ests[ei];
                        if (est <= static_cast<i128>(Tj) || est > static_cast<i128>(vl) + static_cast<i128>(MAX_WTRI_R)) continue;
                        i64 qk = (est > static_cast<i128>(vl)) ? vl : static_cast<i64>(est);
                        auto it = std::lower_bound(uniq_t.begin() + (j + 1), uniq_t.end(), qk);
                        int kcs[2] = {-1, -1};
                        if (it != uniq_t.end()) kcs[0] = static_cast<int>(it - uniq_t.begin());
                        if (it != uniq_t.begin() + (j + 1)) kcs[1] = static_cast<int>((it - 1) - uniq_t.begin());
                        for (int ci = 0; ci < 2; ++ci) {
                            int k = kcs[ci];
                            if (k <= j || k >= NT) continue;
                            i128 diff = static_cast<i128>(uniq_t[static_cast<size_t>(k)]) - est;
                            u128 ad = (diff >= 0) ? static_cast<u128>(diff) : static_cast<u128>(-diff);
                            if (ad <= MAX_WTRI_R) push_pick(0, i, j, k);
                        }
                    }
                }
            }
        }

        // Priority 1: Consecutive triples (i, i+1, i+2) within 5 bits
        for (int i = 0; i + 2 < NT; ++i) {
            push_pick(1, i, i + 1, i + 2);
        }
        // Priority 2: Nearby triples (k - i <= 4) within 5 bits
        for (int i = 0; i < NT; ++i) {
            for (int j = i + 1; j < std::min(NT, i + 4); ++j) {
                for (int k = j + 1; k < std::min(NT, i + 5); ++k) {
                    push_pick(2, i, j, k);
                }
            }
        }

        std::sort(picks.begin(), picks.end(), [](const TriplePick& a, const TriplePick& b) {
            if (a.prio != b.prio) return a.prio < b.prio;
            if (a.span != b.span) return a.span < b.span;
            if (a.bl_diff != b.bl_diff) return a.bl_diff < b.bl_diff;
            if (a.bl_k != b.bl_k) return a.bl_k > b.bl_k;
            if (a.i != b.i) return a.i < b.i;
            if (a.j != b.j) return a.j < b.j;
            return a.k < b.k;
        });
        if (picks.size() > 24) picks.resize(24);

        std::vector<std::tuple<i64, i64, i64, i64>> lll_vecs;
        lll_vecs.reserve(16);
        for (const auto& tp : picks) {
            lll_vecs.clear();
            const i64 U = uniq_t[static_cast<size_t>(tp.i)];
            const i64 V = uniq_t[static_cast<size_t>(tp.j)];
            const i64 Tk = uniq_t[static_cast<size_t>(tp.k)];
            run_3d_lll_on_triple(U, V, Tk, lll_vecs);
            for (const auto& [ca_in, cb_in, cc_in, err_in] : lll_vecs) {
                i64 ca = ca_in, cb = cb_in, cc = cc_in;
                i128 err128 = static_cast<i128>(err_in);
                // Orient so cc > 0: cc * Tk = (-ca)*U + (-cb)*V + err128
                if (cc < 0) {
                    ca = -ca; cb = -cb; cc = -cc; err128 = -err128;
                }
                i64 A = -ca;
                i64 B = -cb;
                i64 C = cc;
                if (A > 0 && B > 0) {
                    try_register_wtri(tp.i, tp.j, tp.k, A, B, C, 0, err128, true);
                } else if (A < 0 && B > 0) {
                    try_register_wtri(tp.i, tp.j, tp.k, -A, B, C, 1, err128, true);
                } else if (A > 0 && B < 0) {
                    try_register_wtri(tp.i, tp.j, tp.k, A, -B, C, 2, err128, true);
                }
            }
        }
    }

    // Keep at most <= 4 cheapest incoming AE_WTRI edges per target Tk
    for (int k = 0; k < NT; ++k) {
        auto& vec = cands_per_t[static_cast<size_t>(k)];
        if (vec.empty()) continue;
        auto rank_key = [](const WtriCand& wc) -> double {
            const auto& e = wc.edge;
            i64 ar = std::abs(e.r);
            double bonus = (ar == 0) ? 0.65 : ((ar <= 64) ? 0.35 : ((ar <= 256) ? 0.15 : 0.0));
            return e.raw_cost - bonus - (e.wc == 1 ? 0.10 : 0.0);
        };
        std::sort(vec.begin(), vec.end(), [&](const WtriCand& a, const WtriCand& b) {
            double ra = rank_key(a), rb = rank_key(b);
            if (std::abs(ra - rb) > 1e-6) return ra < rb;
            if (std::abs(a.edge.r) != std::abs(b.edge.r)) return std::abs(a.edge.r) < std::abs(b.edge.r);
            if (a.edge.wc != b.edge.wc) return a.edge.wc < b.edge.wc;
            if (a.edge.u != b.edge.u) return a.edge.u < b.edge.u;
            return a.edge.u2 < b.edge.u2;
        });
        const size_t keep = std::min<size_t>(vec.size(), 4);
        for (size_t i = 0; i < keep; ++i) {
            if (vec[i].edge.wc > 1) ++ag.num_wtri_div;
            if (vec[i].is_lll) ++ag.num_wtri_lll;
            ++ag.num_wtri;
            ag.edges.push_back(std::move(vec[i].edge));
        }
    }
}

static ArborGraph build_target_arbor_graph(
    const Puzzle& p, const BootstrapCatalog& boot,
    DeepCongWorkspace& sv_ws, FactorCache& fcache, const ArborOpts& opts, int cur_len = 200) {

    ArborGraph ag;
    const i64 vl = p.value_limit;
    std::unordered_set<i64> sv_set(p.starting_values.begin(), p.starting_values.end());

    std::vector<i64> uniq_t;
    uniq_t.reserve(p.targets.size());
    for (i64 t : p.targets) {
        if (!sv_set.count(t)) uniq_t.push_back(t);
    }
    std::sort(uniq_t.begin(), uniq_t.end());
    uniq_t.erase(std::unique(uniq_t.begin(), uniq_t.end()), uniq_t.end());

    const int NT = static_cast<int>(uniq_t.size());
    ag.NT = NT;
    ag.nodes.reserve(static_cast<size_t>(NT) + 32);
    for (int i = 0; i < NT; ++i) {
        ArborNode an;
        an.val = uniq_t[static_cast<size_t>(i)];
        an.is_target = true;
        an.is_virtual = false;
        an.virt_kind = 0;
        an.target_idx = i;
        ag.val_to_node[an.val] = i;
        ag.nodes.push_back(std::move(an));
    }
    if (NT < 2) {
        ag.in_edges.resize(ag.nodes.size());
        ag.out_edges.resize(ag.nodes.size());
        return ag;
    }

    auto push_edge = [&](ArborEdge e) {
        score_arbor_edge(e, ag.nodes[static_cast<size_t>(e.u)].val, vl, sv_set, boot);
        ag.edges.push_back(std::move(e));
    };

    // Edge Type 1 (ADD) & Edge Type 2 (MUL)
    for (int i = 0; i < NT; ++i) {
        const i64 Ti = uniq_t[static_cast<size_t>(i)];
        for (int j = i + 1; j < NT; ++j) {
            const i64 Tj = uniq_t[static_cast<size_t>(j)];
            const int bl_j = bitlen64(Tj);

            // ADD: 1 <= r = Tj - Ti <= min(2^26, max(65536, Tj >> 10))
            const u64 diff = static_cast<u64>(Tj - Ti);
            const u64 add_lim = std::min<u64>(1ULL << 26, std::max<u64>(65536ULL, static_cast<u64>(Tj) >> 10));
            if (diff >= 1ULL && diff <= add_lim) {
                ArborEdge e;
                e.u = i; e.to = j; e.kind = AE_ADD; e.q = 1; e.r = static_cast<i64>(diff);
                push_edge(std::move(e));
            }

            // MUL: exact divisor up to 2^24
            i64 exact_q = -1;
            if ((Tj % Ti) == 0) {
                i64 q = Tj / Ti;
                if (q >= 2 && q <= (1LL << 24) && static_cast<i128>(q) * Ti <= static_cast<i128>(vl)) {
                    exact_q = q;
                    ArborEdge e;
                    e.u = i; e.to = j; e.kind = AE_MUL; e.q = q; e.r = 0;
                    push_edge(std::move(e));
                }
            }

            // MUL: floor(Tj/Ti) and ceil(Tj/Ti) for 2 <= q <= 65536
            i64 q_fl = Tj / Ti;
            i64 q_ce = (Tj + Ti - 1) / Ti;
            i64 q_cands[2] = {q_fl, q_ce};
            for (int qi = 0; qi < 2; ++qi) {
                i64 q = q_cands[qi];
                if (qi == 1 && q == q_fl) continue;
                if (q < 2 || q > 65536 || q == exact_q) continue;
                if (static_cast<i128>(q) * Ti > static_cast<i128>(vl)) continue;
                i128 r128 = static_cast<i128>(Tj) - static_cast<i128>(q) * static_cast<i128>(Ti);
                u64 ar = (r128 >= 0) ? static_cast<u64>(r128) : static_cast<u64>(-r128);
                if (ar == 0ULL || (ar <= (1ULL << 26) && bitlen64(static_cast<i64>(ar)) <= bl_j - 14)) {
                    ArborEdge e;
                    e.u = i; e.to = j; e.kind = AE_MUL; e.q = q; e.r = static_cast<i64>(r128);
                    push_edge(std::move(e));
                }
            }
        }
    }

    // Edge Type 3 (Upgrade 1 — Exact Euclidean Continued-Fraction Rational Peeler: CF-RAT 2 <= p, q <= 4096)
    std::vector<int> l1_rat_node_ids;
    if (opts.enable_rat) {
        std::unordered_set<i64> cand_h_set;
        cand_h_set.reserve(512);
        const i64 max_cf_pq = opts.enable_cf_ext ? 4096LL : 28LL;

        for (int i = 0; i < NT; ++i) {
            const i64 Ti = uniq_t[static_cast<size_t>(i)];
            if (Ti < 4) continue;
            for (int j = i + 1; j < NT; ++j) {
                const i64 Tj = uniq_t[static_cast<size_t>(j)];
                if (static_cast<i128>(Tj) >= static_cast<i128>(max_cf_pq) * static_cast<i128>(Ti)) break;
                const int bl_j = bitlen64(Tj);

                for_each_cf_convergent(Ti, Tj, max_cf_pq, [&](i64 pr, i64 qr) {
                    const bool in_v1 = (pr <= 14 && qr <= 28);
                    if (!in_v1 && !opts.enable_cf_ext) return;

                    i128 diff = static_cast<i128>(pr) * static_cast<i128>(Tj) -
                                static_cast<i128>(qr) * static_cast<i128>(Ti);
                    u128 err = (diff >= 0) ? static_cast<u128>(diff) : static_cast<u128>(-diff);

                    if (in_v1) {
                        if (err > (1ULL << 24)) return;
                        if (err > 0 && bitlen64(static_cast<i64>(err)) > bl_j - 16) return;
                    } else {
                        if (Ti < (1LL << 20)) return;
                        u128 guard_lhs = static_cast<u128>(pr) *
                                         std::max<u128>(static_cast<u128>(1), err) *
                                         static_cast<u128>(2048);
                        if (guard_lhs >= static_cast<u128>(Ti)) return;
                    }

                    const i64 min_h = in_v1 ? 2LL : (1LL << 18);
                    i64 h_cands[2] = {
                        static_cast<i64>((static_cast<i128>(Ti) + pr / 2) / pr),
                        static_cast<i64>((static_cast<i128>(Tj) + qr / 2) / qr)
                    };
                    for (int hi = 0; hi < 2; ++hi) {
                        i64 H = h_cands[hi];
                        if (hi == 1 && H == h_cands[0]) continue;
                        if (H < min_h || H >= Ti) continue;
                        if (sv_set.count(H) || ag.val_to_node.count(H)) continue;
                        if (static_cast<i128>(pr) * H > static_cast<i128>(vl) ||
                            static_cast<i128>(qr) * H > static_cast<i128>(vl)) continue;
                        i128 ri = static_cast<i128>(Ti) - static_cast<i128>(pr) * H;
                        i128 rj = static_cast<i128>(Tj) - static_cast<i128>(qr) * H;
                        u64 ari = (ri >= 0) ? static_cast<u64>(ri) : static_cast<u64>(-ri);
                        u64 arj = (rj >= 0) ? static_cast<u64>(rj) : static_cast<u64>(-rj);
                        if (ari <= (1ULL << 24) && arj <= (1ULL << 24)) {
                            cand_h_set.insert(H);
                        }
                    }
                });
            }
        }

        struct RatCandidate {
            i64 H = 0;
            int cov = 0;
            int exact_zero_cnt = 0;
            int tiny_res_cnt = 0;
            u64 tmask = 0;
            double sum_ec = 0.0;
            double score = -1e18;
            std::vector<ArborEdge> att_edges;
        };
        std::vector<RatCandidate> rat_cands;
        rat_cands.reserve(cand_h_set.size());

        for (i64 H : cand_h_set) {
            RatCandidate rc;
            rc.H = H;
            const int bl_h = bitlen64(H);
            for (int k = 0; k < NT; ++k) {
                const i64 Tk = uniq_t[static_cast<size_t>(k)];
                if (H >= Tk) continue;
                i128 q128 = (static_cast<i128>(Tk) + H / 2) / H;
                if (q128 < 1 || q128 > 65536) continue;
                i64 qk = static_cast<i64>(q128);
                if (static_cast<i128>(qk) * H > static_cast<i128>(vl)) continue;
                i128 rk128 = static_cast<i128>(Tk) - static_cast<i128>(qk) * H;
                u64 ark = (rk128 >= 0) ? static_cast<u64>(rk128) : static_cast<u64>(-rk128);
                if (ark > (1ULL << 24)) continue;
                if (ark > 0 && bitlen64(static_cast<i64>(ark)) > bitlen64(Tk) - 12) continue;
                ArborEdge e;
                e.u = -1; e.to = k; e.kind = AE_RAT; e.q = qk; e.r = static_cast<i64>(rk128);
                score_arbor_edge(e, H, vl, sv_set, boot);
                if (e.raw_cost <= arbor_indep_thresh(Tk, boot, false) + 2.5) {
                    rc.sum_ec += e.raw_cost;
                    ++rc.cov;
                    if (ark == 0) ++rc.exact_zero_cnt;
                    else if (ark <= 64) ++rc.tiny_res_cnt;
                    if (k < 64) rc.tmask |= (1ULL << k);
                    rc.att_edges.push_back(std::move(e));
                }
            }
            if (rc.cov >= 2) {
                rc.score = static_cast<double>(rc.cov) * static_cast<double>(bl_h) -
                           3.0 * rc.sum_ec +
                           14.0 * static_cast<double>(rc.exact_zero_cnt) +
                           6.0 * static_cast<double>(rc.tiny_res_cnt);
                rat_cands.push_back(std::move(rc));
            }
        }
        std::sort(rat_cands.begin(), rat_cands.end(), [](const RatCandidate& a, const RatCandidate& b) {
            if (std::abs(a.score - b.score) > 1e-6) return a.score > b.score;
            if (a.cov != b.cov) return a.cov > b.cov;
            return a.H < b.H;
        });

        struct KeptHInfo { i64 H; u64 tmask; int cov; };
        std::vector<KeptHInfo> kept_info;
        std::unordered_set<u64> seen_masks;
        int kept_h = 0;
        for (auto& rc : rat_cands) {
            if (kept_h >= 24) break;
            if (rc.tmask != 0ULL && seen_masks.count(rc.tmask)) continue;
            bool near_dup = false;
            for (const auto& kh : kept_info) {
                i64 tol = std::max<i64>(16LL, kh.H >> 16);
                if (std::abs(rc.H - kh.H) <= tol) {
                    int ov = popcount64(rc.tmask & kh.tmask);
                    if (ov >= std::min(rc.cov, kh.cov) - 1) { near_dup = true; break; }
                }
            }
            if (near_dup) continue;
            if (rc.tmask != 0ULL) seen_masks.insert(rc.tmask);
            kept_info.push_back(KeptHInfo{rc.H, rc.tmask, rc.cov});

            int hid = static_cast<int>(ag.nodes.size());
            ArborNode an;
            an.val = rc.H;
            an.is_target = false;
            an.is_virtual = true;
            an.virt_kind = 1;
            an.coverage = rc.cov;
            an.cov_tmask = rc.tmask;
            an.synth_est = std::max(3, bitlen64(rc.H) / 5 + 2);
            ag.val_to_node[rc.H] = hid;
            ag.nodes.push_back(std::move(an));
            l1_rat_node_ids.push_back(hid);
            for (auto& e : rc.att_edges) {
                e.u = hid;
                ag.edges.push_back(std::move(e));
            }
            // Also check if H itself has a direct cheap ADD/MUL edge from a smaller target Ti < H
            for (int i = 0; i < NT; ++i) {
                i64 Ti = uniq_t[static_cast<size_t>(i)];
                if (Ti >= rc.H) break;
                u64 diff = static_cast<u64>(rc.H - Ti);
                u64 add_lim = std::min<u64>(1ULL << 24, std::max<u64>(65536ULL, static_cast<u64>(rc.H) >> 10));
                if (diff >= 1 && diff <= add_lim) {
                    ArborEdge e;
                    e.u = i; e.to = hid; e.kind = AE_ADD; e.q = 1; e.r = static_cast<i64>(diff);
                    push_edge(std::move(e));
                }
                i64 q = (rc.H + Ti / 2) / Ti;
                if (q >= 2 && q <= 4096 && static_cast<i128>(q) * Ti <= static_cast<i128>(vl)) {
                    i128 r128 = static_cast<i128>(rc.H) - static_cast<i128>(q) * Ti;
                    u64 ar = (r128 >= 0) ? static_cast<u64>(r128) : static_cast<u64>(-r128);
                    if (ar == 0 || (ar <= (1ULL << 24) && bitlen64(static_cast<i64>(ar)) <= bitlen64(rc.H) - 14)) {
                        ArborEdge e;
                        e.u = i; e.to = hid; e.kind = AE_MUL; e.q = q; e.r = static_cast<i64>(r128);
                        push_edge(std::move(e));
                    }
                }
            }
            ++kept_h;
        }
        ag.num_l1_rat = kept_h;

        // Upgrade 2 — 2-Layer Recursive Multi-Hop Hidden-Ancestor Peeling (T -> H -> H_grand)
        // Pool_2 = {H_1..H_m} U {small/unpeeled targets < max(H)}, strictly ordered by numeric value (u < v).
        if (opts.enable_layer2 && !l1_rat_node_ids.empty()) {
            i64 max_h_val = 0;
            u64 peeled_tmask = 0;
            for (int hid : l1_rat_node_ids) {
                max_h_val = std::max(max_h_val, ag.nodes[static_cast<size_t>(hid)].val);
                peeled_tmask |= ag.nodes[static_cast<size_t>(hid)].cov_tmask;
            }
            std::vector<int> pool2 = l1_rat_node_ids;
            for (int i = 0; i < NT; ++i) {
                i64 Ti = uniq_t[static_cast<size_t>(i)];
                bool is_unpeeled = (i < 64) ? ((peeled_tmask & (1ULL << i)) == 0ULL) : true;
                if (Ti < max_h_val || (is_unpeeled && Ti < max_h_val)) {
                    pool2.push_back(i);
                }
            }
            std::sort(pool2.begin(), pool2.end(), [&](int a, int b) {
                return ag.nodes[static_cast<size_t>(a)].val < ag.nodes[static_cast<size_t>(b)].val;
            });
            pool2.erase(std::unique(pool2.begin(), pool2.end()), pool2.end());

            // 2A. Direct Layer-2 ADD / MUL edges H_a -> H_b (val(a) < val(b))
            for (size_t a = 0; a < pool2.size(); ++a) {
                const int na = pool2[a];
                if (ag.nodes[static_cast<size_t>(na)].virt_kind != 1) continue;
                const i64 Va = ag.nodes[static_cast<size_t>(na)].val;
                for (size_t b = a + 1; b < pool2.size(); ++b) {
                    const int nb = pool2[b];
                    if (ag.nodes[static_cast<size_t>(nb)].virt_kind != 1) continue;
                    const i64 Vb = ag.nodes[static_cast<size_t>(nb)].val;
                    if (Vb <= Va) continue;
                    const int bl_b = bitlen64(Vb);

                    u64 diff = static_cast<u64>(Vb - Va);
                    u64 add_lim = std::min<u64>(1ULL << 24, std::max<u64>(65536ULL, static_cast<u64>(Vb) >> 10));
                    if (diff >= 1 && diff <= add_lim) {
                        ArborEdge e;
                        e.u = na; e.to = nb; e.kind = AE_ADD; e.q = 1; e.r = static_cast<i64>(diff);
                        push_edge(std::move(e));
                    }

                    i64 q = (Vb + Va / 2) / Va;
                    if (q >= 2 && q <= 65536 && static_cast<i128>(q) * Va <= static_cast<i128>(vl)) {
                        i128 r128 = static_cast<i128>(Vb) - static_cast<i128>(q) * Va;
                        u64 ar = (r128 >= 0) ? static_cast<u64>(r128) : static_cast<u64>(-r128);
                        if (ar == 0 || (ar <= (1ULL << 24) && bitlen64(static_cast<i64>(ar)) <= bl_b - 12)) {
                            ArborEdge e;
                            e.u = na; e.to = nb; e.kind = AE_MUL; e.q = q; e.r = static_cast<i64>(r128);
                            push_edge(std::move(e));
                        }
                    }
                }
            }

            // 2B. Layer-2 CF-RAT Grandparent Discovery (H_a = p * H_grand + r_a, H_b = q * H_grand + r_b)
            std::unordered_set<i64> cand_g_set;
            cand_g_set.reserve(256);
            for (size_t a = 0; a < pool2.size(); ++a) {
                const int na = pool2[a];
                const i64 Va = ag.nodes[static_cast<size_t>(na)].val;
                if (Va < (1LL << 15)) continue;
                const bool a_is_h = (ag.nodes[static_cast<size_t>(na)].virt_kind == 1);
                for (size_t b = a + 1; b < pool2.size(); ++b) {
                    const int nb = pool2[b];
                    const bool b_is_h = (ag.nodes[static_cast<size_t>(nb)].virt_kind == 1);
                    if (!a_is_h && !b_is_h) continue;
                    const i64 Vb = ag.nodes[static_cast<size_t>(nb)].val;
                    if (Vb <= Va) continue;
                    if (static_cast<i128>(Vb) >= static_cast<i128>(max_cf_pq) * static_cast<i128>(Va)) break;
                    const int bl_b = bitlen64(Vb);

                    for_each_cf_convergent(Va, Vb, max_cf_pq, [&](i64 pr, i64 qr) {
                        const bool in_v1 = (pr <= 14 && qr <= 28);
                        if (!in_v1 && !opts.enable_cf_ext) return;

                        i128 diff = static_cast<i128>(pr) * static_cast<i128>(Vb) -
                                    static_cast<i128>(qr) * static_cast<i128>(Va);
                        u128 err = (diff >= 0) ? static_cast<u128>(diff) : static_cast<u128>(-diff);

                        if (in_v1) {
                            if (err > (1ULL << 24)) return;
                            if (err > 0 && bitlen64(static_cast<i64>(err)) > bl_b - 14) return;
                        } else {
                            if (Va < (1LL << 18)) return;
                            u128 guard_lhs = static_cast<u128>(pr) *
                                             std::max<u128>(static_cast<u128>(1), err) *
                                             static_cast<u128>(2048);
                            if (guard_lhs >= static_cast<u128>(Va)) return;
                        }

                        i64 g_cands[2] = {
                            static_cast<i64>((static_cast<i128>(Va) + pr / 2) / pr),
                            static_cast<i64>((static_cast<i128>(Vb) + qr / 2) / qr)
                        };
                        for (int gi = 0; gi < 2; ++gi) {
                            i64 G = g_cands[gi];
                            if (gi == 1 && G == g_cands[0]) continue;
                            if (G < (1LL << 14) || G >= Va) continue;
                            if (sv_set.count(G) || ag.val_to_node.count(G)) continue;
                            if (static_cast<i128>(pr) * G > static_cast<i128>(vl) ||
                                static_cast<i128>(qr) * G > static_cast<i128>(vl)) continue;
                            i128 ra = static_cast<i128>(Va) - static_cast<i128>(pr) * G;
                            i128 rb = static_cast<i128>(Vb) - static_cast<i128>(qr) * G;
                            u64 ara = (ra >= 0) ? static_cast<u64>(ra) : static_cast<u64>(-ra);
                            u64 arb = (rb >= 0) ? static_cast<u64>(rb) : static_cast<u64>(-rb);
                            if (ara <= (1ULL << 24) && arb <= (1ULL << 24)) {
                                cand_g_set.insert(G);
                            }
                        }
                    });
                }
            }

            struct GrandCand {
                i64 G = 0;
                int l1_cov = 0;
                int total_tcov = 0;
                int exact_zero_cnt = 0;
                int tiny_res_cnt = 0;
                u64 total_tmask = 0;
                double sum_ec = 0.0;
                double score = -1e18;
                std::vector<ArborEdge> att_edges;
            };
            std::vector<GrandCand> grand_cands;
            grand_cands.reserve(cand_g_set.size());

            for (i64 G : cand_g_set) {
                GrandCand gc;
                gc.G = G;
                const int bl_g = bitlen64(G);

                auto try_attach_node = [&](int nid, bool is_l1_h) {
                    const i64 V = ag.nodes[static_cast<size_t>(nid)].val;
                    if (G >= V) return;
                    i128 q128 = (static_cast<i128>(V) + G / 2) / G;
                    if (q128 < 1 || q128 > 65536) return;
                    i64 qv = static_cast<i64>(q128);
                    if (static_cast<i128>(qv) * G > static_cast<i128>(vl)) return;
                    i128 rv128 = static_cast<i128>(V) - static_cast<i128>(qv) * G;
                    u64 arv = (rv128 >= 0) ? static_cast<u64>(rv128) : static_cast<u64>(-rv128);
                    if (arv > (1ULL << 24)) return;
                    if (arv > 0 && bitlen64(static_cast<i64>(arv)) > bitlen64(V) - 12) return;
                    ArborEdge e;
                    e.u = -1; e.to = nid; e.kind = AE_RAT; e.q = qv; e.r = static_cast<i64>(rv128);
                    score_arbor_edge(e, G, vl, sv_set, boot);
                    if (e.raw_cost <= arbor_indep_thresh(V, boot, false) + 2.5) {
                        gc.sum_ec += e.raw_cost;
                        if (arv == 0) ++gc.exact_zero_cnt;
                        else if (arv <= 64) ++gc.tiny_res_cnt;
                        if (is_l1_h) {
                            ++gc.l1_cov;
                            gc.total_tmask |= ag.nodes[static_cast<size_t>(nid)].cov_tmask;
                        } else if (nid < 64) {
                            gc.total_tmask |= (1ULL << nid);
                        }
                        gc.att_edges.push_back(std::move(e));
                    }
                };

                for (int hid : l1_rat_node_ids) try_attach_node(hid, true);
                for (int k = 0; k < NT; ++k) try_attach_node(k, false);

                gc.total_tcov = popcount64(gc.total_tmask);
                if (gc.l1_cov >= 2 || gc.total_tcov >= 3) {
                    gc.score = static_cast<double>(gc.total_tcov) * static_cast<double>(bl_g) +
                               2.0 * static_cast<double>(gc.l1_cov) * static_cast<double>(bl_g) -
                               3.0 * gc.sum_ec +
                               14.0 * static_cast<double>(gc.exact_zero_cnt) +
                               6.0 * static_cast<double>(gc.tiny_res_cnt);
                    grand_cands.push_back(std::move(gc));
                }
            }

            std::sort(grand_cands.begin(), grand_cands.end(), [](const GrandCand& a, const GrandCand& b) {
                if (std::abs(a.score - b.score) > 1e-6) return a.score > b.score;
                if (a.l1_cov != b.l1_cov) return a.l1_cov > b.l1_cov;
                return a.G < b.G;
            });

            std::vector<std::pair<i64, u64>> kept_g;
            int num_grand = 0;
            for (auto& gc : grand_cands) {
                if (num_grand >= 8) break;
                bool near_dup = false;
                for (const auto& [pg, pmask] : kept_g) {
                    i64 tol = std::max<i64>(16LL, pg >> 16);
                    if (std::abs(gc.G - pg) <= tol && gc.total_tmask == pmask) {
                        near_dup = true; break;
                    }
                }
                if (near_dup) continue;
                kept_g.push_back({gc.G, gc.total_tmask});

                int gid = static_cast<int>(ag.nodes.size());
                ArborNode an;
                an.val = gc.G;
                an.is_target = false;
                an.is_virtual = true;
                an.virt_kind = 3;
                an.coverage = gc.total_tcov;
                an.cov_tmask = gc.total_tmask;
                an.synth_est = std::max(3, bitlen64(gc.G) / 5 + 2);
                ag.val_to_node[gc.G] = gid;
                ag.nodes.push_back(std::move(an));
                for (auto& e : gc.att_edges) {
                    e.u = gid;
                    ag.edges.push_back(std::move(e));
                }
                // Direct cheap ADD/MUL edge from a smaller target Ti < G
                for (int i = 0; i < NT; ++i) {
                    i64 Ti = uniq_t[static_cast<size_t>(i)];
                    if (Ti >= gc.G) break;
                    u64 diff = static_cast<u64>(gc.G - Ti);
                    u64 add_lim = std::min<u64>(1ULL << 24, std::max<u64>(65536ULL, static_cast<u64>(gc.G) >> 10));
                    if (diff >= 1 && diff <= add_lim) {
                        ArborEdge e;
                        e.u = i; e.to = gid; e.kind = AE_ADD; e.q = 1; e.r = static_cast<i64>(diff);
                        push_edge(std::move(e));
                    }
                    i64 q = (gc.G + Ti / 2) / Ti;
                    if (q >= 2 && q <= 4096 && static_cast<i128>(q) * Ti <= static_cast<i128>(vl)) {
                        i128 r128 = static_cast<i128>(gc.G) - static_cast<i128>(q) * Ti;
                        u64 ar = (r128 >= 0) ? static_cast<u64>(r128) : static_cast<u64>(-r128);
                        if (ar == 0 || (ar <= (1ULL << 24) && bitlen64(static_cast<i64>(ar)) <= bitlen64(gc.G) - 14)) {
                            ArborEdge e;
                            e.u = i; e.to = gid; e.kind = AE_MUL; e.q = q; e.r = static_cast<i64>(r128);
                            push_edge(std::move(e));
                        }
                    }
                }
                ++num_grand;
            }
            ag.num_l2_grand = num_grand;
        }
    }

    // Edge Type 4 (TRI - 3-Target Linear Relation): Tk = Ti + Tj +- r (and Tj - Ti +- r equivalently)
    if (opts.enable_tri && NT >= 3) {
        static constexpr u64 MAX_TRI_R = (1ULL << 20);
        for (int i = 0; i < NT; ++i) {
            const i64 Ti = uniq_t[static_cast<size_t>(i)];
            for (int j = i + 1; j < NT; ++j) {
                const i64 Tj = uniq_t[static_cast<size_t>(j)];
                const i128 sum128 = static_cast<i128>(Ti) + static_cast<i128>(Tj);
                if (sum128 > static_cast<i128>(vl) + static_cast<i128>(MAX_TRI_R)) break;
                const i64 key = (sum128 > static_cast<i128>(vl)) ? vl : static_cast<i64>(sum128);
                auto it = std::lower_bound(uniq_t.begin() + (j + 1), uniq_t.end(), key);
                int k_cands[2] = {-1, -1};
                if (it != uniq_t.end()) k_cands[0] = static_cast<int>(it - uniq_t.begin());
                if (it != uniq_t.begin() + (j + 1)) k_cands[1] = static_cast<int>((it - 1) - uniq_t.begin());
                for (int ci = 0; ci < 2; ++ci) {
                    int k = k_cands[ci];
                    if (k <= j || k >= NT) continue;
                    const i64 Tk = uniq_t[static_cast<size_t>(k)];
                    const i128 r128 = static_cast<i128>(Tk) - sum128;
                    const u64 ar = (r128 >= 0) ? static_cast<u64>(r128) : static_cast<u64>(-r128);
                    if (ar > MAX_TRI_R) continue;
                    const bool ok_ovf = (sum128 <= static_cast<i128>(vl)) ||
                                        (r128 < 0 && Tj > static_cast<i64>(ar));
                    if (!ok_ovf) continue;
                    ArborEdge e;
                    e.u = i; e.u2 = j; e.to = k; e.kind = AE_TRI; e.q = 1; e.r = static_cast<i64>(r128);
                    push_edge(std::move(e));
                }
            }
        }
    }

    // Edge Type 5 (GCD - Multi-Target Divisor Hubs: L1/L2/L3 GCD-of-GCDs >= 64 covering >= 3 targets)
    if (opts.enable_gcd && NT >= 3) {
        std::unordered_set<i64> g_cands;
        g_cands.reserve(256);
        std::vector<std::pair<double, i64>> l1;
        std::unordered_set<i64> l1_seen;
        for (int i = 0; i < NT; ++i) {
            for (int j = i + 1; j < NT; ++j) {
                i64 g = fast_gcd(uniq_t[static_cast<size_t>(i)], uniq_t[static_cast<size_t>(j)]);
                if (g >= 64 && l1_seen.insert(g).second) {
                    int cov = 0;
                    for (int k = 0; k < NT; ++k) if (uniq_t[static_cast<size_t>(k)] % g == 0) ++cov;
                    l1.push_back({static_cast<double>(bitlen64(g)) * cov, g});
                    if (cov >= 3) g_cands.insert(g);
                }
            }
        }
        std::sort(l1.begin(), l1.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        if (l1.size() > 64) l1.resize(64);

        std::vector<i64> l2;
        for (size_t a = 0; a < l1.size(); ++a) {
            for (size_t b = a + 1; b < l1.size(); ++b) {
                i64 gg = fast_gcd(l1[a].second, l1[b].second);
                if (gg >= 64 && g_cands.insert(gg).second) l2.push_back(gg);
            }
        }
        std::sort(l2.begin(), l2.end(), std::greater<i64>());
        if (l2.size() > 32) l2.resize(32);
        for (size_t a = 0; a < l2.size(); ++a) {
            for (size_t b = a + 1; b < l2.size(); ++b) {
                i64 ggg = fast_gcd(l2[a], l2[b]);
                if (ggg >= 64) g_cands.insert(ggg);
            }
            for (size_t b = 0; b < std::min<size_t>(l1.size(), 24); ++b) {
                i64 ggg = fast_gcd(l2[a], l1[b].second);
                if (ggg >= 64) g_cands.insert(ggg);
            }
        }

        std::vector<DagNode> sv_dag;
        for (i64 s : p.starting_values) sv_dag.push_back(DagNode{static_cast<u64>(s), 0, 0, OP_INPUT});
        sv_ws.build_from_dag(p, sv_dag);

        struct GcdHubCand {
            i64 G = 0;
            int cov = 0;
            int scost = INF_INT;
            double score = -1e18;
            std::vector<int> cov_t;
            std::vector<RepairStep> sv_steps;
        };
        std::vector<GcdHubCand> hubs;
        for (i64 G : g_cands) {
            if (G < 64 || G > vl || sv_set.count(G) || ag.val_to_node.count(G)) continue;
            GcdHubCand hc;
            hc.G = G;
            for (int k = 0; k < NT; ++k) {
                if (uniq_t[static_cast<size_t>(k)] > G && (uniq_t[static_cast<size_t>(k)] % G) == 0) {
                    hc.cov_t.push_back(k);
                }
            }
            hc.cov = static_cast<int>(hc.cov_t.size());
            if (hc.cov < 3) continue;
            auto st = synthesize_value_minimal(G, sv_ws, boot, fcache, false);
            hc.scost = st.empty() ? std::max(3, bitlen64(G) / 4 + 1) : static_cast<int>(st.size());
            if (hc.scost > 16) continue;
            hc.sv_steps = std::move(st);
            hc.score = static_cast<double>(hc.cov) * static_cast<double>(bitlen64(G)) - 4.0 * hc.scost;
            if (hc.score > 8.0) hubs.push_back(std::move(hc));
        }
        std::sort(hubs.begin(), hubs.end(), [](const GcdHubCand& a, const GcdHubCand& b) {
            if (std::abs(a.score - b.score) > 1e-6) return a.score > b.score;
            return a.G < b.G;
        });

        int kept_g = 0;
        for (auto& hc : hubs) {
            if (kept_g >= 8) break;
            int gid = static_cast<int>(ag.nodes.size());
            ArborNode an;
            an.val = hc.G;
            an.is_target = false;
            an.is_virtual = true;
            an.virt_kind = 2;
            an.coverage = hc.cov;
            an.synth_est = hc.scost;
            an.gcd_sv_steps = std::move(hc.sv_steps);
            for (int k : hc.cov_t) if (k < 64) an.cov_tmask |= (1ULL << k);
            ag.val_to_node[hc.G] = gid;
            ag.nodes.push_back(std::move(an));
            for (int k : hc.cov_t) {
                ArborEdge e;
                e.u = gid; e.to = k; e.kind = AE_GCD; e.q = uniq_t[static_cast<size_t>(k)] / hc.G; e.r = 0;
                push_edge(std::move(e));
            }
            ++kept_g;
        }
    }

    // Edge Type 6 (Upgrade 3 — Signal C: Affine Diff-GCD Hub Harvesting & DIFF_GRID edges)
    if (opts.enable_diff_gcd && NT >= 3) {
        auto dhubs = extract_affine_diff_gcds(p, uniq_t, sv_set, ag.val_to_node, boot, sv_ws, fcache);
        for (auto& hc : dhubs) {
            if (ag.val_to_node.count(hc.G)) continue;
            int gid = static_cast<int>(ag.nodes.size());
            ArborNode an;
            an.val = hc.G;
            an.is_target = false;
            an.is_virtual = true;
            an.virt_kind = 4;
            an.coverage = hc.spanned_targets;
            an.cov_tmask = hc.span_mask;
            an.synth_est = hc.scost;
            an.gcd_sv_steps = std::move(hc.sv_steps);
            ag.val_to_node[hc.G] = gid;
            ag.nodes.push_back(std::move(an));
            ag.diff_gcd_hubs.push_back(hc.G);
            for (const auto& [ti, tj, k] : hc.edges) {
                ArborEdge e;
                e.u = ti;
                e.u2 = gid;
                e.to = tj;
                e.kind = AE_DIFF;
                e.q = k;
                e.r = 0;
                push_edge(std::move(e));
            }
            // Direct cheap ADD/MUL edge from a smaller target Ti < G_diff if any
            for (int i = 0; i < NT; ++i) {
                i64 Ti = uniq_t[static_cast<size_t>(i)];
                if (Ti >= hc.G) break;
                u64 diff = static_cast<u64>(hc.G - Ti);
                u64 add_lim = std::min<u64>(1ULL << 22, std::max<u64>(65536ULL, static_cast<u64>(hc.G) >> 10));
                if (diff >= 1 && diff <= add_lim) {
                    ArborEdge e;
                    e.u = i; e.to = gid; e.kind = AE_ADD; e.q = 1; e.r = static_cast<i64>(diff);
                    push_edge(std::move(e));
                }
            }
            ++ag.num_diff_gcd;
        }
    }

    // Edge Type 7 (cpp_arbor v3 — Weighted 3-Target Hyperedges W-TRI, WTRI_DIV & Bounded 3D-LLL)
    if (opts.enable_wtri && NT >= 3) {
        extract_wtri_edges(p, uniq_t, l1_rat_node_ids, sv_set, boot, cur_len, ag);
    }

    // Build adjacency lists & count atom reuse frequencies across candidate edges
    const size_t M = ag.nodes.size();
    ag.in_edges.assign(M, {});
    ag.out_edges.assign(M, {});
    for (int ei = 0; ei < static_cast<int>(ag.edges.size()); ++ei) {
        const auto& e = ag.edges[static_cast<size_t>(ei)];
        ag.in_edges[static_cast<size_t>(e.to)].push_back(ei);
        ag.out_edges[static_cast<size_t>(e.u)].push_back(ei);
        if (is_two_parent_edge(e.kind) && e.u2 >= 0) ag.out_edges[static_cast<size_t>(e.u2)].push_back(ei);

        if (e.kind == AE_WTRI) {
            if (e.wc >= 2) ++ag.atom_freq[e.wc];
            if (e.wa >= 3) ++ag.atom_freq[e.wa];
            if (e.wb >= 3) ++ag.atom_freq[e.wb];
            i64 d_ab = std::abs(e.wb - e.wa);
            if (d_ab >= 3) ++ag.atom_freq[d_ab];
            if (e.r != 0) {
                i64 ar = std::abs(e.r);
                if (ar <= (1LL << 20)) ++ag.atom_freq[ar];
            }
        } else {
            if (e.q >= 2 && e.q <= (1LL << 24)) ++ag.atom_freq[e.q];
            if (e.use_factored) {
                if (e.k_shift != 0) ++ag.atom_freq[std::abs(e.k_shift)];
                if (e.r_shift != 0) ++ag.atom_freq[std::abs(e.r_shift)];
            } else if (e.r != 0) {
                i64 ar = std::abs(e.r);
                if (ar <= (1LL << 26)) ++ag.atom_freq[ar];
            }
        }
    }
    for (size_t u = 0; u < M; ++u) {
        auto& inc = ag.in_edges[u];
        if (inc.size() > 1) {
            std::sort(inc.begin(), inc.end(), [&](int a, int b) {
                if (std::abs(ag.edges[static_cast<size_t>(a)].raw_cost - ag.edges[static_cast<size_t>(b)].raw_cost) > 1e-6) {
                    return ag.edges[static_cast<size_t>(a)].raw_cost < ag.edges[static_cast<size_t>(b)].raw_cost;
                }
                return a < b;
            });
        }
    }
    return ag;
}

static std::vector<ArborPlan> select_arbor_plans(
    const Puzzle& p, const ArborGraph& ag, const BootstrapCatalog& boot, FastRng& rng) {

    std::vector<ArborPlan> plans;
    const int NT = ag.NT;
    const int M = static_cast<int>(ag.nodes.size());
    if (NT < 2 || ag.edges.empty()) return plans;

    std::unordered_set<i64> sv_set(p.starting_values.begin(), p.starting_values.end());

    // Precompute ascending & descending value order over all M nodes (guarantees 100% acyclicity!)
    std::vector<int> asc_order(static_cast<size_t>(M));
    std::iota(asc_order.begin(), asc_order.end(), 0);
    std::sort(asc_order.begin(), asc_order.end(), [&](int a, int b) {
        if (ag.nodes[static_cast<size_t>(a)].val != ag.nodes[static_cast<size_t>(b)].val) {
            return ag.nodes[static_cast<size_t>(a)].val < ag.nodes[static_cast<size_t>(b)].val;
        }
        return a < b;
    });

    auto amortized_edge_cost = [&](int ei, double jitter, bool prefer_virt, bool prefer_cf_mh, bool prefer_wtri) -> double {
        const auto& e = ag.edges[static_cast<size_t>(ei)];
        auto disc = [&](i64 val) -> double {
            if (val <= 1 || sv_set.count(val)) return 0.0;
            double base = arbor_op_est(val, sv_set, boot);
            auto it = ag.atom_freq.find(val);
            int fr = (it != ag.atom_freq.end()) ? it->second : 1;
            return base / (1.0 + 0.35 * static_cast<double>(std::min(fr - 1, 5)));
        };
        double c = 0.0;
        if (e.kind == AE_ADD) {
            c = 1.0 + disc(std::abs(e.r));
        } else if (e.kind == AE_TRI) {
            c = 1.0 + (e.r == 0 ? 0.0 : (1.0 + disc(std::abs(e.r))));
        } else if (e.kind == AE_WTRI) {
            auto dmul = [&](i64 m) -> double {
                if (m <= 1) return 0.0;
                if (m == 2) return 1.0;
                if (m == 3) return sv_set.count(3) ? 1.0 : std::min(2.0, 1.0 + disc(3));
                if (m == 4) return sv_set.count(4) ? 1.0 : std::min(2.0, 1.0 + disc(4));
                if (m == 8) return sv_set.count(8) ? 1.0 : std::min(3.0, 1.0 + disc(8));
                return 1.0 + disc(m);
            };
            i64 ar = std::abs(e.r);
            double rc = (ar == 0) ? 0.0 : (1.0 + disc(ar));
            double dc = (e.wc <= 1) ? 0.0 : (1.0 + disc(e.wc));
            double bc = 1e9;
            i64 g = fast_gcd(e.wa, e.wb);
            if (e.wtri_sign == 0) {
                if ((e.wa == 2 && e.wb == 1) || (e.wa == 1 && e.wb == 2)) bc = 2.0;
                if (g > 1) {
                    i64 a2 = e.wa / g, b2 = e.wb / g;
                    double ic = (a2 == 1 && b2 == 1) ? 1.0 : (1.0 + dmul(a2) + dmul(b2));
                    bc = std::min(bc, ic + dmul(g));
                    if (ar > 0 && (ar % g) == 0) rc = std::min(rc, 1.0 + disc(ar / g));
                }
                bc = std::min(bc, 1.0 + dmul(e.wa) + dmul(e.wb));
                if (e.wa != e.wb) {
                    bc = std::min(bc, 2.0 + dmul(std::min(e.wa, e.wb)) + dmul(std::abs(e.wa - e.wb)));
                }
            } else if (e.wtri_sign == 1) {
                if (e.wb == 2 && e.wa == 1) bc = 2.0;
                else if (e.wb > e.wa) bc = std::min(bc, 2.0 + dmul(e.wb - e.wa) + dmul(e.wa));
                else if (e.wb < e.wa) bc = std::min(bc, 2.0 + dmul(e.wa) + dmul(e.wa - e.wb));
                if (g > 1) {
                    i64 a2 = e.wa / g, b2 = e.wb / g;
                    double ic = (a2 == 1 && b2 == 1) ? 1.0 : (1.0 + dmul(b2) + dmul(a2));
                    bc = std::min(bc, ic + dmul(g));
                    if (ar > 0 && (ar % g) == 0) rc = std::min(rc, 1.0 + disc(ar / g));
                }
                if (static_cast<i128>(e.wb) * static_cast<i128>(ag.nodes[static_cast<size_t>(e.u2)].val) <= static_cast<i128>(p.value_limit)) {
                    bc = std::min(bc, 1.0 + dmul(e.wb) + dmul(e.wa));
                }
            } else {
                if (e.wa > e.wb) bc = std::min(bc, 2.0 + dmul(e.wa - e.wb) + dmul(e.wb));
                if (static_cast<i128>(e.wa) * static_cast<i128>(ag.nodes[static_cast<size_t>(e.u)].val) <= static_cast<i128>(p.value_limit)) {
                    bc = std::min(bc, 1.0 + dmul(e.wa) + dmul(e.wb));
                }
            }
            if (bc > 1e8) bc = e.raw_cost;
            c = bc + rc + dc;
        } else if (e.kind == AE_GCD) {
            c = 1.0 + ((e.q <= 2) ? 0.0 : disc(e.q));
        } else if (e.kind == AE_DIFF) {
            double mul_op = (e.q <= 1) ? 0.0 : 1.0;
            double cq = (e.q <= 2) ? 0.0 : disc(e.q);
            c = 1.0 + mul_op + cq;
        } else {
            double mul_op = (e.q <= 1) ? 0.0 : 1.0;
            double cq = (e.q <= 2) ? 0.0 : disc(e.q);
            if (e.use_factored) {
                c = 1.0 + disc(std::abs(e.k_shift)) + mul_op + cq +
                    (e.r_shift == 0 ? 0.0 : (1.0 + disc(std::abs(e.r_shift))));
            } else {
                c = mul_op + cq + (e.r == 0 ? 0.0 : (1.0 + disc(std::abs(e.r))));
            }
        }
        if (prefer_wtri && e.kind == AE_WTRI) {
            i64 ar = std::abs(e.r);
            double bonus = (ar == 0) ? 2.6 : ((ar <= 256) ? 2.0 : 1.2);
            bool cheap_df = (e.wtri_sign == 1 && e.wb > e.wa && (e.wb - e.wa) <= 2) ||
                            (e.wtri_sign == 0 && ((e.wa == 2 && e.wb == 1) || (e.wa == 1 && e.wb == 2)));
            if (cheap_df) bonus += 0.6;
            c = std::max(0.35, c - bonus);
        } else if (prefer_cf_mh) {
            if (e.kind == AE_RAT) {
                i64 ar = std::abs(e.r);
                double bonus = (ar == 0) ? 2.2 : ((ar <= 64) ? 1.5 : 0.9);
                c = std::max(0.4, c - bonus);
            } else if (e.kind == AE_DIFF) {
                c = std::max(0.5, c - 1.1);
            }
        } else if (prefer_virt && (e.kind == AE_RAT || e.kind == AE_GCD || e.kind == AE_DIFF)) {
            c = std::max(0.5, c - 1.3);
        }
        return c * jitter;
    };

    auto build_one_plan = [&](int plan_id, const std::string& name, bool tight_only,
                              bool prefer_virt, bool prefer_cf_mh, bool prefer_wtri, bool use_jitter) -> ArborPlan {
        ArborPlan pl;
        pl.plan_id = plan_id;
        pl.name = name;
        pl.is_tight_plan = tight_only;
        pl.active_node.assign(static_cast<size_t>(M), 0);
        pl.chosen_in_edge.assign(static_cast<size_t>(M), -1);
        for (int i = 0; i < NT; ++i) pl.active_node[static_cast<size_t>(i)] = 1;

        std::vector<double> ejit(ag.edges.size(), 1.0);
        if (use_jitter) {
            for (size_t ei = 0; ei < ag.edges.size(); ++ei) {
                ejit[ei] = 0.80 + 0.45 * rng.uniform01();
            }
        }

        // Baseline best non-virtual cost per target (ADD, MUL, TRI, target-parent W-TRI)
        std::vector<double> cur_cost(static_cast<size_t>(NT), 0.0);
        std::vector<int> cur_edge(static_cast<size_t>(NT), -1);
        for (int t = 0; t < NT; ++t) {
            double thresh = arbor_indep_thresh(ag.nodes[static_cast<size_t>(t)].val, boot, tight_only);
            cur_cost[static_cast<size_t>(t)] = thresh;
            for (int ei : ag.in_edges[static_cast<size_t>(t)]) {
                const auto& e = ag.edges[static_cast<size_t>(ei)];
                if (e.kind == AE_RAT || e.kind == AE_GCD || e.kind == AE_DIFF) continue;
                if (e.u >= NT || (is_two_parent_edge(e.kind) && e.u2 >= NT)) continue;
                if (tight_only && !e.is_tight) continue;
                double ec = amortized_edge_cost(ei, ejit[static_cast<size_t>(ei)], false, false, prefer_wtri);
                if (ec < cur_cost[static_cast<size_t>(t)] - 1e-6) {
                    cur_cost[static_cast<size_t>(t)] = ec;
                    cur_edge[static_cast<size_t>(t)] = ei;
                }
            }
        }

        std::vector<uint8_t> virt_used(static_cast<size_t>(M), 0);
        std::vector<double> virt_build_c(static_cast<size_t>(M), 0.0);
        for (int v = NT; v < M; ++v) {
            virt_build_c[static_cast<size_t>(v)] = static_cast<double>(ag.nodes[static_cast<size_t>(v)].synth_est);
        }

        auto best_active_in_edge = [&](int v, double& out_c) -> int {
            out_c = static_cast<double>(ag.nodes[static_cast<size_t>(v)].synth_est);
            int best_ei = -1;
            for (int ei : ag.in_edges[static_cast<size_t>(v)]) {
                const auto& e = ag.edges[static_cast<size_t>(ei)];
                if (tight_only && !e.is_tight) continue;
                if (e.u >= NT && !virt_used[static_cast<size_t>(e.u)]) continue;
                if (is_two_parent_edge(e.kind) && e.u2 >= NT && !virt_used[static_cast<size_t>(e.u2)]) continue;
                double ec = amortized_edge_cost(ei, ejit[static_cast<size_t>(ei)], prefer_virt, prefer_cf_mh, prefer_wtri);
                if (ec < out_c - 1e-6) { out_c = ec; best_ei = ei; }
            }
            return best_ei;
        };

        const double v_factor = prefer_cf_mh ? 0.25 : (prefer_virt ? 0.30 : 0.48);
        const double g_factor = prefer_cf_mh ? 0.22 : (prefer_virt ? 0.28 : 0.44);

        // Greedy activation of virtual nodes (L1 CF-RAT H, GCD hubs G, Diff-GCD hubs G_diff)
        // AND joint 2-layer Grandparent bundles (H_grand -> H_1, H_2 -> targets)!
        // For Plan_WTRI, keep pure target-to-target W-TRI + ADD/MUL/TRI edges intact (skip virtual overrides).
        const int max_virt_rounds = prefer_wtri ? 0 : 8;
        for (int round = 0; round < max_virt_rounds; ++round) {
            int best_v = -1;
            bool best_is_bundle = false;
            double best_gain = 0.0;
            std::vector<std::pair<int, int>> best_bundle_h;  // (hid, edge_g_to_h)

            // Move A: Single virtual node activation (L1 H, GCD G, Diff-GCD G_diff)
            for (int v = NT; v < M; ++v) {
                if (virt_used[static_cast<size_t>(v)]) continue;
                const auto& vn = ag.nodes[static_cast<size_t>(v)];
                if (vn.virt_kind == 3) continue;  // evaluated as joint bundle in Move B!
                double sav = 0.0;
                int helped_t = 0;
                int helped_v = 0;
                for (int ei : ag.out_edges[static_cast<size_t>(v)]) {
                    const auto& e = ag.edges[static_cast<size_t>(ei)];
                    if (tight_only && !e.is_tight) continue;
                    // For 2-parent edges, verify the OTHER parent is already active (target or active virtual)
                    if (e.u != v && e.u >= NT && !virt_used[static_cast<size_t>(e.u)]) continue;
                    if (is_two_parent_edge(e.kind) && e.u2 >= 0 && e.u2 != v &&
                        e.u2 >= NT && !virt_used[static_cast<size_t>(e.u2)]) continue;
                    double ec = amortized_edge_cost(ei, ejit[static_cast<size_t>(ei)], prefer_virt, prefer_cf_mh, prefer_wtri);
                    if (e.to >= 0 && e.to < NT) {
                        if (prefer_wtri && cur_edge[static_cast<size_t>(e.to)] >= 0 &&
                            ag.edges[static_cast<size_t>(cur_edge[static_cast<size_t>(e.to)])].kind == AE_WTRI) {
                            continue;
                        }
                        if (ec < cur_cost[static_cast<size_t>(e.to)] - 1e-6) {
                            sav += (cur_cost[static_cast<size_t>(e.to)] - ec);
                            ++helped_t;
                        }
                    } else if (e.to >= NT && virt_used[static_cast<size_t>(e.to)]) {
                        if (ec < virt_build_c[static_cast<size_t>(e.to)] - 1e-6) {
                            sav += (virt_build_c[static_cast<size_t>(e.to)] - ec);
                            ++helped_v;
                        }
                    }
                }
                int min_cov = (vn.virt_kind == 2) ? 3 : 2;
                if (helped_t + helped_v < min_cov) continue;
                double bc = 0.0;
                best_active_in_edge(v, bc);
                double net = sav - bc * v_factor;
                if (net > best_gain + 1e-6) {
                    best_gain = net;
                    best_v = v;
                    best_is_bundle = false;
                }
            }

            // Move B: 2-Layer Grandparent Bundle activation (H_grand [virt_kind==3] or L1 H with L1 children)
            for (int g = NT; g < M; ++g) {
                if (virt_used[static_cast<size_t>(g)]) continue;
                const auto& gn = ag.nodes[static_cast<size_t>(g)];
                if (gn.virt_kind != 3 && gn.virt_kind != 1) continue;

                // Quick check if g has any outgoing edges to L1 virtuals or targets
                std::vector<std::pair<int, int>> l1_kids;  // (hid, edge_g_to_h)
                std::vector<double> tmp_cost = cur_cost;
                double sav = 0.0;
                int total_helped = 0;

                // Direct target children of g
                for (int ei : ag.out_edges[static_cast<size_t>(g)]) {
                    const auto& e = ag.edges[static_cast<size_t>(ei)];
                    if (tight_only && !e.is_tight) continue;
                    if (e.u != g && e.u >= NT && !virt_used[static_cast<size_t>(e.u)]) continue;
                    if (is_two_parent_edge(e.kind) && e.u2 >= 0 && e.u2 != g &&
                        e.u2 >= NT && !virt_used[static_cast<size_t>(e.u2)]) continue;
                    if (e.to >= 0 && e.to < NT) {
                        double ec = amortized_edge_cost(ei, ejit[static_cast<size_t>(ei)], prefer_virt, prefer_cf_mh, prefer_wtri);
                        if (ec < tmp_cost[static_cast<size_t>(e.to)] - 1e-6) {
                            sav += (tmp_cost[static_cast<size_t>(e.to)] - ec);
                            tmp_cost[static_cast<size_t>(e.to)] = ec;
                            ++total_helped;
                        }
                    }
                }
                // L1 H children of g
                int l1_used_cnt = 0;
                for (int ei : ag.out_edges[static_cast<size_t>(g)]) {
                    const auto& e = ag.edges[static_cast<size_t>(ei)];
                    if (tight_only && !e.is_tight) continue;
                    if (e.to < NT || ag.nodes[static_cast<size_t>(e.to)].virt_kind != 1) continue;
                    int h = e.to;
                    double ec_gh = amortized_edge_cost(ei, ejit[static_cast<size_t>(ei)], prefer_virt, prefer_cf_mh, prefer_wtri);
                    if (virt_used[static_cast<size_t>(h)]) {
                        if (ec_gh < virt_build_c[static_cast<size_t>(h)] - 1e-6) {
                            sav += (virt_build_c[static_cast<size_t>(h)] - ec_gh);
                            l1_kids.push_back({h, ei});
                            ++l1_used_cnt;
                        }
                    } else {
                        // Compute marginal target savings of activating h via g!
                        double h_sav = 0.0;
                        int h_cnt = 0;
                        std::vector<std::pair<int, double>> updates;
                        for (int hei : ag.out_edges[static_cast<size_t>(h)]) {
                            const auto& he = ag.edges[static_cast<size_t>(hei)];
                            if (he.to < 0 || he.to >= NT) continue;
                            if (tight_only && !he.is_tight) continue;
                            if (he.u != h && he.u >= NT && !virt_used[static_cast<size_t>(he.u)]) continue;
                            if (is_two_parent_edge(he.kind) && he.u2 >= 0 && he.u2 != h &&
                                he.u2 >= NT && !virt_used[static_cast<size_t>(he.u2)]) continue;
                            double hec = amortized_edge_cost(hei, ejit[static_cast<size_t>(hei)], prefer_virt, prefer_cf_mh, prefer_wtri);
                            if (hec < tmp_cost[static_cast<size_t>(he.to)] - 1e-6) {
                                h_sav += (tmp_cost[static_cast<size_t>(he.to)] - hec);
                                updates.push_back({he.to, hec});
                                ++h_cnt;
                            }
                        }
                        if (h_cnt >= 2 && h_sav > ec_gh + 0.5) {
                            sav += (h_sav - ec_gh);
                            for (const auto& [ti, nc] : updates) tmp_cost[static_cast<size_t>(ti)] = nc;
                            l1_kids.push_back({h, ei});
                            ++l1_used_cnt;
                            total_helped += h_cnt;
                        }
                    }
                }
                if (gn.virt_kind == 1 && l1_used_cnt == 0) continue;  // already scored in Move A
                if (l1_used_cnt < 2 && total_helped < 3) continue;

                double bc = 0.0;
                best_active_in_edge(g, bc);
                double net = sav - bc * g_factor;
                if (net > best_gain + 1e-6) {
                    best_gain = net;
                    best_v = g;
                    best_is_bundle = true;
                    best_bundle_h = std::move(l1_kids);
                }
            }

            if (best_v < 0) break;

            auto activate_virt_node = [&](int v, int forced_in_ei) {
                virt_used[static_cast<size_t>(v)] = 1;
                pl.active_node[static_cast<size_t>(v)] = 1;
                if (forced_in_ei >= 0) {
                    pl.chosen_in_edge[static_cast<size_t>(v)] = forced_in_ei;
                    virt_build_c[static_cast<size_t>(v)] =
                        amortized_edge_cost(forced_in_ei, ejit[static_cast<size_t>(forced_in_ei)], prefer_virt, prefer_cf_mh, prefer_wtri);
                } else {
                    double bc = 0.0;
                    int in_ei = best_active_in_edge(v, bc);
                    pl.chosen_in_edge[static_cast<size_t>(v)] = in_ei;
                    virt_build_c[static_cast<size_t>(v)] = bc;
                }
                // Update targets & already-active larger virtuals improved by v
                for (int ei : ag.out_edges[static_cast<size_t>(v)]) {
                    const auto& e = ag.edges[static_cast<size_t>(ei)];
                    if (tight_only && !e.is_tight) continue;
                    if (e.u >= NT && !virt_used[static_cast<size_t>(e.u)]) continue;
                    if (is_two_parent_edge(e.kind) && e.u2 >= NT && !virt_used[static_cast<size_t>(e.u2)]) continue;
                    double ec = amortized_edge_cost(ei, ejit[static_cast<size_t>(ei)], prefer_virt, prefer_cf_mh, prefer_wtri);
                    if (e.to >= 0 && e.to < NT) {
                        if (prefer_wtri && cur_edge[static_cast<size_t>(e.to)] >= 0 &&
                            ag.edges[static_cast<size_t>(cur_edge[static_cast<size_t>(e.to)])].kind == AE_WTRI) {
                            continue;
                        }
                        if (ec < cur_cost[static_cast<size_t>(e.to)] - 1e-6) {
                            cur_cost[static_cast<size_t>(e.to)] = ec;
                            cur_edge[static_cast<size_t>(e.to)] = ei;
                        }
                    } else if (e.to >= NT && virt_used[static_cast<size_t>(e.to)]) {
                        if (ec < virt_build_c[static_cast<size_t>(e.to)] - 1e-6) {
                            virt_build_c[static_cast<size_t>(e.to)] = ec;
                            pl.chosen_in_edge[static_cast<size_t>(e.to)] = ei;
                        }
                    }
                }
            };

            if (!best_is_bundle) {
                activate_virt_node(best_v, -1);
            } else {
                activate_virt_node(best_v, -1);
                for (const auto& [hid, gh_ei] : best_bundle_h) {
                    activate_virt_node(hid, gh_ei);
                }
            }
        }

        // Parent-upgrade pass over active virtuals in strictly ascending value order (100% acyclic!)
        for (int u : asc_order) {
            if (u < NT || !virt_used[static_cast<size_t>(u)]) continue;
            double bc = virt_build_c[static_cast<size_t>(u)];
            int cur_in = pl.chosen_in_edge[static_cast<size_t>(u)];
            for (int ei : ag.in_edges[static_cast<size_t>(u)]) {
                const auto& e = ag.edges[static_cast<size_t>(ei)];
                if (tight_only && !e.is_tight) continue;
                if (e.u >= NT && !virt_used[static_cast<size_t>(e.u)]) continue;
                if (is_two_parent_edge(e.kind) && e.u2 >= NT && !virt_used[static_cast<size_t>(e.u2)]) continue;
                double ec = amortized_edge_cost(ei, ejit[static_cast<size_t>(ei)], prefer_virt, prefer_cf_mh, prefer_wtri);
                if (ec < bc - 1e-6) { bc = ec; cur_in = ei; }
            }
            virt_build_c[static_cast<size_t>(u)] = bc;
            pl.chosen_in_edge[static_cast<size_t>(u)] = cur_in;
        }

        // Finalize target edges
        for (int t = 0; t < NT; ++t) {
            pl.chosen_in_edge[static_cast<size_t>(t)] = cur_edge[static_cast<size_t>(t)];
            if (cur_edge[static_cast<size_t>(t)] >= 0) {
                ++pl.num_covered_targets;
                double thresh = arbor_indep_thresh(ag.nodes[static_cast<size_t>(t)].val, boot, tight_only);
                pl.total_est_saving += std::max(0.0, thresh - cur_cost[static_cast<size_t>(t)]);
            }
        }

        // Reverse-value-order reachability pass to drop unused virtuals (handles 2-layer H_grand, AE_DIFF & AE_WTRI!)
        std::vector<uint8_t> needed(static_cast<size_t>(M), 0);
        for (int t = 0; t < NT; ++t) needed[static_cast<size_t>(t)] = 1;
        for (int idx = M - 1; idx >= 0; --idx) {
            int v = asc_order[static_cast<size_t>(idx)];
            if (!needed[static_cast<size_t>(v)]) continue;
            int ei = pl.chosen_in_edge[static_cast<size_t>(v)];
            if (ei < 0) continue;
            const auto& e = ag.edges[static_cast<size_t>(ei)];
            if (e.u >= 0) needed[static_cast<size_t>(e.u)] = 1;
            if (is_two_parent_edge(e.kind) && e.u2 >= 0) needed[static_cast<size_t>(e.u2)] = 1;
        }

        pl.num_active_virtuals = 0;
        for (int v = NT; v < M; ++v) {
            if (!needed[static_cast<size_t>(v)]) {
                pl.active_node[static_cast<size_t>(v)] = 0;
                pl.chosen_in_edge[static_cast<size_t>(v)] = -1;
            } else {
                pl.active_node[static_cast<size_t>(v)] = 1;
                ++pl.num_active_virtuals;
            }
        }

        u64 sig = 0x9e3779b97f4a7c15ULL;
        for (int i = 0; i < M; ++i) {
            sig = splitmix64(sig ^ static_cast<u64>(pl.chosen_in_edge[static_cast<size_t>(i)] + 10007));
        }
        pl.signature = sig;
        return pl;
    };

    std::unordered_set<u64> seen_sigs;
    auto maybe_add = [&](ArborPlan&& pl) {
        if (pl.num_covered_targets == 0) return;
        if (seen_sigs.insert(pl.signature).second) plans.push_back(std::move(pl));
    };

    maybe_add(build_one_plan(0, "Plan_Full", false, false, false, false, false));
    maybe_add(build_one_plan(1, "Plan_Tight", true, false, false, false, false));
    if (ag.num_wtri > 0) {
        maybe_add(build_one_plan(5, "Plan_WTRI", false, false, false, true, false));
    }
    maybe_add(build_one_plan(2, "Plan_CF_MultiHop", false, true, true, false, false));
    maybe_add(build_one_plan(3, "Plan_RAT_GCD", false, true, false, false, false));
    maybe_add(build_one_plan(4, "Plan_Seeded", false, false, false, false, true));
    return plans;
}

// ============================================================================
// 9. Upgrade 2: Edge-Residual & Multiplier Steiner Root Synthesizer
//    & Exact Edge Materializer
// ============================================================================

struct AtomReq {
    i64 val = 0;
    int freq = 0;
    bool is_mult = false;
    double weight = 0.0;
};

static std::vector<AtomReq> harvest_arbor_edge_atoms(
    const Puzzle& p, const ArborGraph& ag, const ArborPlan& plan,
    const std::vector<uint8_t>* node_subset_mask, FactorCache& fcache) {

    std::unordered_set<i64> sv_set(p.starting_values.begin(), p.starting_values.end());
    const i64 vl = p.value_limit;
    const int M = static_cast<int>(ag.nodes.size());

    struct Acc { int freq = 0; bool is_mult = false; bool is_priority = false; };
    std::unordered_map<i64, Acc> raw;
    raw.reserve(192);

    auto add_atom = [&](i64 v, bool is_m, int add_f = 1, bool prio = false) {
        if (v < 1 || v > vl || v > (1LL << 26) || sv_set.count(v)) return;
        auto& ac = raw[v];
        ac.freq += add_f;
        if (is_m) ac.is_mult = true;
        if (prio) ac.is_priority = true;
    };

    // Inject harvested Affine Diff-GCD hubs G_diff directly into A_req for non-tight plans!
    if (!node_subset_mask && !plan.is_tight_plan) {
        for (i64 gdiff : ag.diff_gcd_hubs) {
            add_atom(gdiff, true, 4, true);
        }
    }

    for (int u = 0; u < M; ++u) {
        if (!plan.active_node[static_cast<size_t>(u)]) continue;
        if (node_subset_mask && !(*node_subset_mask)[static_cast<size_t>(u)]) continue;
        // Inject active Diff-GCD hub node directly if present in subset
        if (ag.nodes[static_cast<size_t>(u)].virt_kind == 4) {
            add_atom(ag.nodes[static_cast<size_t>(u)].val, true, 4, true);
        }
        int ei = plan.chosen_in_edge[static_cast<size_t>(u)];
        if (ei < 0) continue;
        const auto& e = ag.edges[static_cast<size_t>(ei)];
        if (e.kind == AE_WTRI) {
            if (e.wc >= 2) add_atom(e.wc, true, 3, true);
            i64 g = fast_gcd(e.wa, e.wb);
            if (g >= 3) add_atom(g, true, 3, true);
            if (e.wtri_sign == 1) {
                if (e.wb > e.wa) {
                    if (e.wa >= 3) add_atom(e.wa, true, 3, true);
                    if (e.wb - e.wa >= 3) add_atom(e.wb - e.wa, true, 3, true);
                    if (e.wb >= 3) add_atom(e.wb, true, 1, false);
                } else {
                    if (e.wa >= 3) add_atom(e.wa, true, 2, true);
                    if (e.wb >= 3) add_atom(e.wb, true, 2, true);
                    if (e.wa - e.wb >= 3) add_atom(e.wa - e.wb, true, 2, true);
                }
            } else if (e.wtri_sign == 0) {
                if (e.wa / g >= 3) add_atom(e.wa / g, true, 2, true);
                if (e.wb / g >= 3) add_atom(e.wb / g, true, 2, true);
                if (e.wa >= 3) add_atom(e.wa, true, 2, true);
                if (e.wb >= 3) add_atom(e.wb, true, 2, true);
            } else {
                if (e.wa - e.wb >= 3) add_atom(e.wa - e.wb, true, 2, true);
                if (e.wb >= 3) add_atom(e.wb, true, 2, true);
                if (e.wa >= 3) add_atom(e.wa, true, 1, false);
            }
            if (e.r != 0) {
                i64 ar = std::abs(e.r);
                if (ar <= (1LL << 20)) {
                    add_atom(ar, false, (ar <= 256) ? 3 : 2, ar <= 4096);
                }
                if (g > 1 && (ar % g) == 0 && (ar / g) >= 1) {
                    add_atom(ar / g, false, 2, true);
                }
            }
            continue;
        }
        const bool is_cf_or_diff = (e.kind == AE_RAT || e.kind == AE_DIFF);
        if (e.q >= 2) add_atom(e.q, true, is_cf_or_diff ? 2 : 1, is_cf_or_diff);
        if (e.use_factored) {
            if (e.k_shift != 0) add_atom(std::abs(e.k_shift), false, 1, is_cf_or_diff && std::abs(e.k_shift) <= 64);
            if (e.r_shift != 0) add_atom(std::abs(e.r_shift), false, 1, is_cf_or_diff && std::abs(e.r_shift) <= 64);
        } else if (e.r != 0) {
            i64 ar = std::abs(e.r);
            add_atom(ar, false, (is_cf_or_diff && ar <= 64) ? 2 : 1, is_cf_or_diff && ar <= 64);
        }
        // Also harvest active small GCD hubs & DIFF_GRID hubs directly
        if (e.kind == AE_GCD && ag.nodes[static_cast<size_t>(e.u)].val <= (1LL << 22)) {
            add_atom(ag.nodes[static_cast<size_t>(e.u)].val, true, 2, true);
        }
        if (e.kind == AE_DIFF && e.u2 >= 0 && ag.nodes[static_cast<size_t>(e.u2)].val <= (1LL << 26)) {
            add_atom(ag.nodes[static_cast<size_t>(e.u2)].val, true, 4, true);
        }
    }

    // Harvest recurring prime/composite factors <= 4096 of collected {q, |r|} atoms
    std::unordered_map<i64, int> fac_freq;
    for (const auto& [val, ac] : raw) {
        if (val < 16 || val > (1LL << 24)) continue;
        const auto& fs = fcache.factor(static_cast<u64>(val), 400, true);
        std::vector<i64> uniq_f;
        for (size_t i = 0; i < fs.size(); ++i) {
            i64 f = static_cast<i64>(fs[i]);
            if (f >= 4 && f <= 4096) uniq_f.push_back(f);
            if (i + 1 < fs.size()) {
                i128 prod = static_cast<i128>(fs[i]) * static_cast<i128>(fs[i + 1]);
                if (prod >= 8 && prod <= 4096) uniq_f.push_back(static_cast<i64>(prod));
            }
        }
        std::sort(uniq_f.begin(), uniq_f.end());
        uniq_f.erase(std::unique(uniq_f.begin(), uniq_f.end()), uniq_f.end());
        for (i64 f : uniq_f) fac_freq[f] += ac.freq;
    }
    for (const auto& [f, fr] : fac_freq) {
        if (fr >= 2 && !sv_set.count(f) && !raw.count(f)) {
            add_atom(f, true, fr, false);
        }
    }

    std::vector<AtomReq> out;
    out.reserve(raw.size());
    for (const auto& [val, ac] : raw) {
        double w = static_cast<double>(ac.freq) * 4.0 +
                   (ac.is_mult ? 3.0 : 2.0) +
                   (ac.is_priority ? 5.0 : 0.0) -
                   0.15 * static_cast<double>(bitlen64(val)) +
                   (val <= (1LL << 20) ? 2.0 : 0.0);
        out.push_back(AtomReq{val, ac.freq, ac.is_mult, w});
    }
    std::sort(out.begin(), out.end(), [](const AtomReq& a, const AtomReq& b) {
        if (std::abs(a.weight - b.weight) > 1e-6) return a.weight > b.weight;
        return a.val < b.val;
    });
    if (out.size() > 36) out.resize(36);
    return out;
}

static std::vector<DagNode> build_arbor_residual_skeleton(
    const Puzzle& p, const ArborGraph& ag, const ArborPlan& plan,
    const std::vector<uint8_t>* node_subset_mask,
    const BootstrapCatalog& boot, DeepCongWorkspace& ws_skel, FactorCache& fcache,
    int cur_len, const ArborOpts& opts, std::chrono::steady_clock::time_point deadline) {

    const int n_sv = static_cast<int>(p.starting_values.size());
    const i64 vl = p.value_limit;
    std::vector<DagNode> d_skel;
    d_skel.reserve(static_cast<size_t>(n_sv) + 48);
    for (i64 s : p.starting_values) d_skel.push_back(DagNode{static_cast<u64>(s), 0, 0, OP_INPUT});

    auto atoms = harvest_arbor_edge_atoms(p, ag, plan, node_subset_mask, fcache);
    if (atoms.empty()) return d_skel;

    int max_skel_ops = plan.is_tight_plan
                           ? std::min(36, std::max(14, cur_len / 4))
                           : std::min(56, std::max(44, cur_len / 3));
    if (cur_len <= 70) max_skel_ops = std::min(max_skel_ops, std::max(10, cur_len / 2));

    ws_skel.build_from_dag(p, d_skel);

    auto cur_ops = [&]() -> int { return static_cast<int>(d_skel.size()) - n_sv; };

    auto synth_atom_on_skel = [&](i64 a, int bgt) -> std::vector<RepairStep> {
        if (ws_skel.has_v(a)) return {};
        std::vector<RepairStep> best;
        int best_c = bgt + 1;
        auto consider = [&](const std::vector<RepairStep>& raw) {
            if (raw.empty()) return;
            std::vector<RepairStep> cl;
            int c = finalize_and_verify_chain(ws_skel, a, vl, raw, cl);
            if (c < best_c) { best_c = c; best = std::move(cl); }
        };
        uint32_t pk = 0;
        if (ws_skel.find_r1(a, pk)) {
            std::vector<RepairStep> tmp; emit_r1_step(ws_skel, pk, a, tmp);
            consider(tmp);
            if (best_c <= 1) return best;
        }
        if (best_c > 2) {
            TwoOpHit h2 = check_2op_on_ws(a, ws_skel, vl);
            if (h2.found) {
                std::vector<RepairStep> tmp; emit_2op_steps(ws_skel, a, h2, tmp);
                consider(tmp);
                if (best_c <= 2) return best;
            }
        }
        if (a <= BootstrapCatalog::MAX_VAL && boot.has(a) && boot.cost_est(a) < best_c) {
            std::vector<RepairStep> tmp;
            if (boot.extract_recipe(a, tmp)) consider(tmp);
            if (best_c <= 2) return best;
        }
        {
            auto sm = synthesize_value_minimal(a, ws_skel, boot, fcache, true);
            if (!sm.empty()) consider(sm);
            if (best_c <= 3) return best;
        }
        if (std::chrono::steady_clock::now() < deadline && best_c > 3) {
            auto adl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(10));
            auto rf = search_hybrid_fast(a, ws_skel, nullptr, boot, vl, std::min(best_c - 1, 8), opts, adl, false);
            if (rf.found) consider(rf.steps);
        }
        if (std::chrono::steady_clock::now() < deadline && best_c > 6 && a <= (1LL << 22)) {
            auto bdl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(12));
            auto bm = compact_backward_beam(a, ws_skel, nullptr, nullptr, boot, vl, std::min(best_c - 1, 10), 40, bdl);
            if (!bm.empty()) consider(bm);
        }
        return best;
    };

    // Pass A: immediately add cheap (<= 2 op) high-value constants from boot/R1
    for (const auto& at : atoms) {
        if (cur_ops() >= max_skel_ops || std::chrono::steady_clock::now() >= deadline) break;
        if (ws_skel.has_v(at.val)) continue;
        if (at.val <= BootstrapCatalog::MAX_VAL && boot.has(at.val) && boot.cost_est(at.val) <= 2) {
            auto st = synth_atom_on_skel(at.val, 2);
            if (!st.empty() && cur_ops() + static_cast<int>(st.size()) <= max_skel_ops) {
                if (append_repair_to_dag(d_skel, st, vl)) {
                    for (const auto& s : st) ws_skel.add_value_incremental(s.val, 2, 0);
                }
            }
        }
    }

    // Pass B: Greedy Steiner extension — prefer 1-op R1 intermediates reducing distance to >= 2 atoms,
    // else build highest reuse_weight/cost uncovered atom!
    std::vector<uint8_t> done(atoms.size(), 0);
    for (size_t iter = 0; iter < atoms.size() + 8 && cur_ops() < max_skel_ops &&
                          std::chrono::steady_clock::now() < deadline; ++iter) {
        int rem_cnt = 0;
        for (size_t i = 0; i < atoms.size(); ++i) {
            if (ws_skel.has_v(atoms[i].val)) done[i] = 1;
            if (!done[i]) ++rem_cnt;
        }
        if (rem_cnt == 0) break;

        // Try 1-op shared R1 intermediate that simultaneously helps >= 2 uncovered atoms
        if (rem_cnt >= 2 && cur_ops() + 1 <= max_skel_ops) {
            ws_skel.ensure_sorted(16000);
            i64 best_mid = 0;
            uint32_t best_pk = 0;
            double best_mid_gain = 1.9;
            const size_t rsz = ws_skel.r1_sorted.size();
            const size_t stride = std::max<size_t>(1, rsz / 1800);
            for (size_t ri = 0; ri < rsz; ri += stride) {
                i64 x = ws_skel.r1_sorted[ri];
                if (x < 3 || x > (1LL << 20) || ws_skel.has_v(x)) continue;
                int hits = 0;
                double gain = 0.0;
                for (size_t i = 0; i < atoms.size(); ++i) {
                    if (done[i]) continue;
                    i64 av = atoms[i].val;
                    if (av == x) { ++hits; gain += 3.0; continue; }
                    if (av > x && (av % x) == 0 && (ws_skel.has_v(av / x) || (av / x) <= 64)) {
                        ++hits; gain += 1.6;
                    } else if (std::abs(av - x) > 0 && ws_skel.has_v(std::abs(av - x))) {
                        ++hits; gain += 1.8;
                    }
                }
                if (hits >= 2 && gain > best_mid_gain) {
                    uint32_t pk = 0;
                    if (ws_skel.find_r1(x, pk)) {
                        best_mid_gain = gain; best_mid = x; best_pk = pk;
                    }
                }
            }
            if (best_mid > 0) {
                std::vector<RepairStep> st;
                emit_r1_step(ws_skel, best_pk, best_mid, st);
                if (append_repair_to_dag(d_skel, st, vl)) {
                    ws_skel.add_value_incremental(best_mid, 2, 0);
                    continue;
                }
            }
        }

        // Otherwise synthesize next best uncovered atom
        int pick = -1;
        double pick_sc = -1e18;
        for (size_t i = 0; i < atoms.size(); ++i) {
            if (done[i]) continue;
            double est = (atoms[i].val <= BootstrapCatalog::MAX_VAL && boot.has(atoms[i].val))
                             ? std::max(1.0, static_cast<double>(boot.cost_est(atoms[i].val)))
                             : std::max(2.0, static_cast<double>(bitlen64(atoms[i].val)) / 4.2);
            double sc = atoms[i].weight / (est + 0.5);
            if (sc > pick_sc) { pick_sc = sc; pick = static_cast<int>(i); }
        }
        if (pick < 0) break;
        done[static_cast<size_t>(pick)] = 1;
        const auto& at = atoms[static_cast<size_t>(pick)];
        int max_c = (at.freq >= 2) ? 10 : 8;
        int rem_cap = max_skel_ops - cur_ops();
        int bgt = std::min(max_c, rem_cap);
        if (bgt < 1) continue;
        auto st = synth_atom_on_skel(at.val, bgt);
        if (!st.empty() && static_cast<int>(st.size()) <= bgt) {
            if (append_repair_to_dag(d_skel, st, vl)) {
                for (const auto& s : st) ws_skel.add_value_incremental(s.val, 2, 0);
            }
        }
    }
    return d_skel;
}

// Helper: synthesize an arbitrary small/medium edge atom on the current ws_main
// Checks V_cur, R1(V_cur), R2SmallSnap, R2FastSnap, 2-op, boot, minimal, fast search, Horner fallback.
static std::vector<RepairStep> synth_edge_atom_fast(
    i64 val, const DeepCongWorkspace& ws, const R2SmallSnap* r2_snap, const R2FastSnap* r2_fast,
    const BootstrapCatalog& boot, i64 vl, FactorCache& fcache, const ArborOpts& opts,
    std::chrono::steady_clock::time_point deadline) {

    if (val < 1 || val > vl || ws.has_v(val)) return {};
    std::vector<RepairStep> best;
    int best_c = INF_INT;
    auto consider = [&](const std::vector<RepairStep>& raw) {
        if (raw.empty()) return;
        std::vector<RepairStep> cl;
        int c = finalize_and_verify_chain(ws, val, vl, raw, cl);
        if (c < best_c) { best_c = c; best = std::move(cl); }
    };

    uint32_t pk = 0;
    if (ws.find_r1(val, pk)) {
        std::vector<RepairStep> tmp; emit_r1_step(ws, pk, val, tmp);
        consider(tmp);
        if (best_c <= 1) return best;
    }
    if (r2_snap && r2_snap->valid && val <= R2SmallSnap::MAX_R2_VAL) {
        std::vector<RepairStep> tmp;
        if (emit_r2_small_checked(ws, r2_snap, val, vl, tmp)) {
            consider(tmp);
            if (best_c <= 2) return best;
        }
    }
    if (r2_fast && val <= r2_fast->hi) {
        std::vector<RepairStep> tmp;
        if (emit_r2_fast_checked(ws, r2_fast, val, vl, tmp)) {
            consider(tmp);
            if (best_c <= 2) return best;
        }
    }
    {
        TwoOpHit h2 = check_2op_on_ws(val, ws, vl);
        if (h2.found) {
            std::vector<RepairStep> tmp; emit_2op_steps(ws, val, h2, tmp);
            consider(tmp);
            if (best_c <= 2) return best;
        }
    }
    if (val <= BootstrapCatalog::MAX_VAL && boot.has(val) && boot.cost_est(val) < best_c) {
        std::vector<RepairStep> tmp;
        if (boot.extract_recipe(val, tmp)) consider(tmp);
        if (best_c <= 2) return best;
    }
    if (best_c > 3) {
        auto sm = synthesize_value_minimal(val, ws, boot, fcache, true);
        if (!sm.empty()) consider(sm);
        if (best_c <= 3) return best;
    }
    if (best_c > 3 && std::chrono::steady_clock::now() < deadline) {
        auto adl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(8));
        auto rf = search_hybrid_fast(val, ws, r2_fast, boot, vl, std::min(best_c - 1, 8), opts, adl, false);
        if (rf.found) consider(rf.steps);
    }
    if (best_c >= INF_INT) {
        std::vector<RepairStep> fb;
        if (build_small_or_horner_chain(val, ws, boot, vl, fb)) consider(fb);
    }
    return best;
}

// Overflow-Safe Algebraic Materializer for AE_WTRI (cpp_arbor v3)
// Evaluates ALL legal overflow-safe factorizations with __int128 checking 1 <= intermediate <= vl
// at every single op, picking the minimum-op verified path!
static std::vector<RepairStep> materialize_wtri_edge(
    i64 T_val, const ArborGraph& ag, const ArborEdge& e,
    const DeepCongWorkspace& ws, const R2SmallSnap* r2_snap, const R2FastSnap* r2_fast,
    const BootstrapCatalog& boot, i64 vl, FactorCache& fcache, const ArborOpts& opts,
    std::chrono::steady_clock::time_point deadline) {

    if (ws.has_v(T_val)) return {};
    if (e.u < 0 || e.u2 < 0) return {};
    const i64 U = ag.nodes[static_cast<size_t>(e.u)].val;
    const i64 V = ag.nodes[static_cast<size_t>(e.u2)].val;
    if (!ws.has_v(U) || !ws.has_v(V) || !(U < V && V < T_val)) return {};

    const i128 target_num128 = static_cast<i128>(e.wc) * static_cast<i128>(T_val);
    if (target_num128 < 1 || target_num128 > static_cast<i128>(vl)) return {};
    if (e.wc > 1 && ((target_num128 % e.wc) != 0 || (target_num128 / e.wc) != T_val)) return {};
    const i64 target_num = static_cast<i64>(target_num128);

    std::vector<RepairStep> best;
    int best_c = INF_INT;

    auto consider = [&](const std::vector<RepairStep>& raw) {
        if (raw.empty()) return;
        std::vector<RepairStep> cl;
        int c = finalize_and_verify_chain(ws, T_val, vl, raw, cl);
        if (c < best_c) { best_c = c; best = std::move(cl); }
    };

    // Synthesize exact positive multiplier m * x (checking 1 <= m*x <= vl), optionally using add-chain
    auto append_mul_val = [&](i64 x, i64 m, bool prefer_add_chain, std::vector<RepairStep>& raw, i64& out) -> bool {
        if (m < 1) return false;
        if (m == 1) { out = x; return true; }
        i128 p128 = static_cast<i128>(m) * static_cast<i128>(x);
        if (p128 < 1 || p128 > static_cast<i128>(vl)) return false;
        out = static_cast<i64>(p128);
        if (ws.has_v(out)) return true;
        uint32_t pk = 0;
        if (ws.find_r1(out, pk)) {
            emit_r1_step(ws, pk, out, raw);
            return true;
        }
        if (m == 2) {
            raw.push_back(RepairStep{out, x, x, OP_ADD});
            return true;
        }
        if (prefer_add_chain && (m == 3 || m == 4 || m == 6 || m == 8 || m == 16)) {
            i128 x2 = static_cast<i128>(x) * 2;
            if (x2 >= 1 && x2 <= static_cast<i128>(vl)) {
                i64 v2 = static_cast<i64>(x2);
                if (m == 3) {
                    raw.push_back(RepairStep{v2, x, x, OP_ADD});
                    raw.push_back(RepairStep{out, v2, x, OP_ADD});
                    return true;
                }
                if (m == 4) {
                    raw.push_back(RepairStep{v2, x, x, OP_ADD});
                    raw.push_back(RepairStep{out, v2, v2, OP_ADD});
                    return true;
                }
                if (m == 6) {
                    i64 v3 = static_cast<i64>(static_cast<i128>(x) * 3);
                    raw.push_back(RepairStep{v2, x, x, OP_ADD});
                    raw.push_back(RepairStep{v3, v2, x, OP_ADD});
                    raw.push_back(RepairStep{out, v3, v3, OP_ADD});
                    return true;
                }
                if (m == 8) {
                    i64 v4 = static_cast<i64>(static_cast<i128>(x) * 4);
                    raw.push_back(RepairStep{v2, x, x, OP_ADD});
                    raw.push_back(RepairStep{v4, v2, v2, OP_ADD});
                    raw.push_back(RepairStep{out, v4, v4, OP_ADD});
                    return true;
                }
                if (m == 16) {
                    i64 v4 = static_cast<i64>(static_cast<i128>(x) * 4);
                    i64 v8 = static_cast<i64>(static_cast<i128>(x) * 8);
                    raw.push_back(RepairStep{v2, x, x, OP_ADD});
                    raw.push_back(RepairStep{v4, v2, v2, OP_ADD});
                    raw.push_back(RepairStep{v8, v4, v4, OP_ADD});
                    raw.push_back(RepairStep{out, v8, v8, OP_ADD});
                    return true;
                }
            }
        }
        if (ws.has_v(m)) {
            raw.push_back(RepairStep{out, x, m, OP_MUL});
            return true;
        }
        auto ms = synth_edge_atom_fast(m, ws, r2_snap, r2_fast, boot, vl, fcache, opts, deadline);
        if (ms.empty() && !ws.has_v(m)) return false;
        raw.insert(raw.end(), ms.begin(), ms.end());
        raw.push_back(RepairStep{out, x, m, OP_MUL});
        return true;
    };

    // Append optional exact division target_num / wc -> T_val and consider(raw)
    auto finish_num = [&](std::vector<RepairStep>& raw, i64 num_val) {
        if (num_val != target_num) return;
        if (e.wc == 1) {
            consider(raw);
            return;
        }
        if ((num_val % e.wc) != 0 || (num_val / e.wc) != T_val) return;
        if (ws.has_v(e.wc)) {
            raw.push_back(RepairStep{T_val, num_val, e.wc, OP_DIV});
            consider(raw);
            return;
        }
        auto cs = synth_edge_atom_fast(e.wc, ws, r2_snap, r2_fast, boot, vl, fcache, opts, deadline);
        if (cs.empty() && !ws.has_v(e.wc)) return;
        raw.insert(raw.end(), cs.begin(), cs.end());
        raw.push_back(RepairStep{T_val, num_val, e.wc, OP_DIV});
        consider(raw);
    };

    // Given base_val in raw (or ws) with base_val + r_val == target_num, apply r_val and finish_num
    auto finish_from_base = [&](const std::vector<RepairStep>& base_raw, i64 base_val, i64 r_val) {
        if (static_cast<i128>(base_val) + static_cast<i128>(r_val) != target_num128) return;
        std::vector<RepairStep> raw = base_raw;
        if (r_val == 0) {
            finish_num(raw, base_val);
            return;
        }
        i64 ar = std::abs(r_val);
        if (!ws.has_v(ar)) {
            auto rs = synth_edge_atom_fast(ar, ws, r2_snap, r2_fast, boot, vl, fcache, opts, deadline);
            if (rs.empty() && !ws.has_v(ar)) return;
            raw.insert(raw.end(), rs.begin(), rs.end());
        }
        raw.push_back(RepairStep{target_num, base_val, ar, (r_val > 0) ? OP_ADD : OP_SUB});
        finish_num(raw, target_num);
    };

    // Helper: combine t1 + t2 + r_val == target_num (tries direct (t1+t2)+r AND early-shift (t1+r)+t2 & t1+(t2+r))
    auto try_sum_with_r = [&](const std::vector<RepairStep>& prefix, i64 t1, i64 t2, i64 r_val) {
        i128 s128 = static_cast<i128>(t1) + static_cast<i128>(t2);
        if (s128 + static_cast<i128>(r_val) != target_num128) return;
        if (s128 >= 1 && s128 <= static_cast<i128>(vl)) {
            std::vector<RepairStep> raw = prefix;
            i64 s = static_cast<i64>(s128);
            raw.push_back(RepairStep{s, t1, t2, OP_ADD});
            finish_from_base(raw, s, r_val);
        }
        if (r_val != 0) {
            i64 ar = std::abs(r_val);
            auto rs = ws.has_v(ar) ? std::vector<RepairStep>{}
                                   : synth_edge_atom_fast(ar, ws, r2_snap, r2_fast, boot, vl, fcache, opts, deadline);
            if (!rs.empty() || ws.has_v(ar)) {
                i128 t1r = static_cast<i128>(t1) + static_cast<i128>(r_val);
                if (t1r >= 1 && t1r <= static_cast<i128>(vl) && t1r + t2 == target_num128) {
                    std::vector<RepairStep> raw = prefix;
                    raw.insert(raw.end(), rs.begin(), rs.end());
                    i64 v1r = static_cast<i64>(t1r);
                    raw.push_back(RepairStep{v1r, t1, ar, (r_val > 0) ? OP_ADD : OP_SUB});
                    raw.push_back(RepairStep{target_num, v1r, t2, OP_ADD});
                    finish_num(raw, target_num);
                }
                i128 t2r = static_cast<i128>(t2) + static_cast<i128>(r_val);
                if (t2r >= 1 && t2r <= static_cast<i128>(vl) && t1 + t2r == target_num128) {
                    std::vector<RepairStep> raw = prefix;
                    raw.insert(raw.end(), rs.begin(), rs.end());
                    i64 v2r = static_cast<i64>(t2r);
                    raw.push_back(RepairStep{v2r, t2, ar, (r_val > 0) ? OP_ADD : OP_SUB});
                    raw.push_back(RepairStep{target_num, t1, v2r, OP_ADD});
                    finish_num(raw, target_num);
                }
            }
        }
    };

    // Helper: combine t1 - t2 + r_val == target_num (tries direct (t1-t2)+r AND early-shift (t1+r)-t2 & t1-(t2-r))
    auto try_diff_with_r = [&](const std::vector<RepairStep>& prefix, i64 t1, i64 t2, i64 r_val) {
        i128 d128 = static_cast<i128>(t1) - static_cast<i128>(t2);
        if (d128 + static_cast<i128>(r_val) != target_num128) return;
        if (d128 >= 1 && d128 <= static_cast<i128>(vl)) {
            std::vector<RepairStep> raw = prefix;
            i64 d = static_cast<i64>(d128);
            raw.push_back(RepairStep{d, t1, t2, OP_SUB});
            finish_from_base(raw, d, r_val);
        }
        if (r_val != 0) {
            i64 ar = std::abs(r_val);
            auto rs = ws.has_v(ar) ? std::vector<RepairStep>{}
                                   : synth_edge_atom_fast(ar, ws, r2_snap, r2_fast, boot, vl, fcache, opts, deadline);
            if (!rs.empty() || ws.has_v(ar)) {
                i128 t1r = static_cast<i128>(t1) + static_cast<i128>(r_val);
                if (t1r >= 1 && t1r <= static_cast<i128>(vl) && t1r > static_cast<i128>(t2) &&
                    t1r - t2 == target_num128) {
                    std::vector<RepairStep> raw = prefix;
                    raw.insert(raw.end(), rs.begin(), rs.end());
                    i64 v1r = static_cast<i64>(t1r);
                    raw.push_back(RepairStep{v1r, t1, ar, (r_val > 0) ? OP_ADD : OP_SUB});
                    raw.push_back(RepairStep{target_num, v1r, t2, OP_SUB});
                    finish_num(raw, target_num);
                }
                i128 t2r = static_cast<i128>(t2) - static_cast<i128>(r_val);
                if (t2r >= 1 && t2r <= static_cast<i128>(vl) && static_cast<i128>(t1) > t2r &&
                    t1 - t2r == target_num128) {
                    std::vector<RepairStep> raw = prefix;
                    raw.insert(raw.end(), rs.begin(), rs.end());
                    i64 v2r = static_cast<i64>(t2r);
                    raw.push_back(RepairStep{v2r, t2, ar, (r_val < 0) ? OP_ADD : OP_SUB});
                    raw.push_back(RepairStep{target_num, t1, v2r, OP_SUB});
                    finish_num(raw, target_num);
                }
            }
        }
    };

    const i64 g_ab = fast_gcd(e.wa, e.wb);

    if (e.wtri_sign == 1) {
        // Case A: a*V - b*U + r == target_num (where a = e.wb, b = e.wa, U < V)
        const i64 a = e.wb, b = e.wa;
        const i64 d_vu = V - U;  // 1 <= d_vu < V <= vl

        // Path A1/A2: Difference-Factor Rewrite when a > b: (a - b)*V + b*(V - U)
        // Special case a=2, b=1 gives V + (V - U) with ZERO multiplies and NEVER overflows vl!
        // Special case a=6, b=5 gives V + 5*(V - U) with ONE multiply and NEVER overflows vl!
        if (a > b) {
            for (int ac = 0; ac < 2; ++ac) {
                std::vector<RepairStep> pre = {RepairStep{d_vu, V, U, OP_SUB}};
                i64 t1 = 0, t2 = 0;
                if (append_mul_val(V, a - b, ac == 1, pre, t1) &&
                    append_mul_val(d_vu, b, ac == 1, pre, t2)) {
                    try_sum_with_r(pre, t1, t2, e.r);
                }
            }
        }

        // Path A3: Difference-Factor Rewrite when a < b: b*(V - U) - (b - a)*V
        if (a < b) {
            for (int ac = 0; ac < 2; ++ac) {
                std::vector<RepairStep> pre = {RepairStep{d_vu, V, U, OP_SUB}};
                i64 t1 = 0, t2 = 0;
                if (append_mul_val(d_vu, b, ac == 1, pre, t1) &&
                    append_mul_val(V, b - a, ac == 1, pre, t2)) {
                    try_diff_with_r(pre, t1, t2, e.r);
                }
            }
        }

        // Path A4: Direct a*V - b*U (only when a*V <= vl and b*U <= vl)
        if (static_cast<i128>(a) * V <= static_cast<i128>(vl) &&
            static_cast<i128>(b) * U <= static_cast<i128>(vl)) {
            for (int ac = 0; ac < 2; ++ac) {
                std::vector<RepairStep> pre;
                i64 t1 = 0, t2 = 0;
                if (append_mul_val(V, a, ac == 1, pre, t1) &&
                    append_mul_val(U, b, ac == 1, pre, t2)) {
                    try_diff_with_r(pre, t1, t2, e.r);
                }
            }
        }

        // Path A5: Common Factor g = gcd(a, b) > 1 (e.g. 8*(V - U) +- 48)
        if (g_ab > 1) {
            const i64 a2 = a / g_ab, b2 = b / g_ab;
            i128 inner128 = static_cast<i128>(a2) * V - static_cast<i128>(b2) * U;
            if (inner128 >= 1 && inner128 <= static_cast<i128>(vl)) {
                i64 inner = static_cast<i64>(inner128);
                std::vector<RepairStep> pre;
                bool ok_in = false;
                if (a2 == 1 && b2 == 1) {
                    pre.push_back(RepairStep{inner, V, U, OP_SUB});
                    ok_in = true;
                } else if (a2 > b2) {
                    pre.push_back(RepairStep{d_vu, V, U, OP_SUB});
                    i64 t1 = 0, t2 = 0;
                    if (append_mul_val(V, a2 - b2, false, pre, t1) &&
                        append_mul_val(d_vu, b2, false, pre, t2)) {
                        pre.push_back(RepairStep{inner, t1, t2, OP_ADD});
                        ok_in = true;
                    }
                } else if (static_cast<i128>(a2) * V <= static_cast<i128>(vl) &&
                           static_cast<i128>(b2) * U <= static_cast<i128>(vl)) {
                    i64 t1 = 0, t2 = 0;
                    if (append_mul_val(V, a2, false, pre, t1) &&
                        append_mul_val(U, b2, false, pre, t2)) {
                        pre.push_back(RepairStep{inner, t1, t2, OP_SUB});
                        ok_in = true;
                    }
                }
                if (ok_in) {
                    for (int ac = 0; ac < 2; ++ac) {
                        std::vector<RepairStep> raw = pre;
                        i64 prod = 0;
                        if (append_mul_val(inner, g_ab, ac == 1, raw, prod)) {
                            finish_from_base(raw, prod, e.r);
                        }
                    }
                    // Factored shift g * (inner + r/g) when r % g == 0
                    if (e.r != 0 && (e.r % g_ab) == 0) {
                        i64 k = e.r / g_ab;
                        i128 ik128 = static_cast<i128>(inner) + static_cast<i128>(k);
                        if (ik128 >= 1 && ik128 <= static_cast<i128>(vl)) {
                            i64 ik = static_cast<i64>(ik128);
                            i64 ak = std::abs(k);
                            auto ks = ws.has_v(ak) ? std::vector<RepairStep>{}
                                                   : synth_edge_atom_fast(ak, ws, r2_snap, r2_fast, boot, vl, fcache, opts, deadline);
                            if (!ks.empty() || ws.has_v(ak)) {
                                for (int ac = 0; ac < 2; ++ac) {
                                    std::vector<RepairStep> raw = pre;
                                    raw.insert(raw.end(), ks.begin(), ks.end());
                                    raw.push_back(RepairStep{ik, inner, ak, (k > 0) ? OP_ADD : OP_SUB});
                                    i64 prod = 0;
                                    if (append_mul_val(ik, g_ab, ac == 1, raw, prod)) {
                                        finish_num(raw, prod);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    } else if (e.wtri_sign == 0) {
        // Case B: a*U + b*V + r == target_num (where a = e.wa, b = e.wb, U < V)
        const i64 a = e.wa, b = e.wb;
        const i128 uv128 = static_cast<i128>(U) + static_cast<i128>(V);

        // Path B1: Zero-mul small-sum rewrites
        if (uv128 <= static_cast<i128>(vl)) {
            const i64 uv = static_cast<i64>(uv128);
            if (a == 2 && b == 1) {
                try_sum_with_r({RepairStep{uv, U, V, OP_ADD}}, uv, U, e.r);
            } else if (a == 1 && b == 2) {
                try_sum_with_r({RepairStep{uv, U, V, OP_ADD}}, uv, V, e.r);
            } else if (a == 3 && b == 1 && static_cast<i128>(2) * U <= static_cast<i128>(vl)) {
                i64 u2 = static_cast<i64>(static_cast<i128>(2) * U);
                try_sum_with_r({RepairStep{uv, U, V, OP_ADD}, RepairStep{u2, U, U, OP_ADD}}, uv, u2, e.r);
            } else if (a == 1 && b == 3) {
                if (static_cast<i128>(2) * V <= static_cast<i128>(vl)) {
                    i64 v2 = static_cast<i64>(static_cast<i128>(2) * V);
                    try_sum_with_r({RepairStep{uv, U, V, OP_ADD}, RepairStep{v2, V, V, OP_ADD}}, uv, v2, e.r);
                }
                if (uv128 + V <= static_cast<i128>(vl)) {
                    i64 uv2 = static_cast<i64>(uv128 + V);
                    try_sum_with_r({RepairStep{uv, U, V, OP_ADD}, RepairStep{uv2, uv, V, OP_ADD}}, uv2, V, e.r);
                }
            }
            // Path B4: Equal-part rewrite min(a,b)*(U+V) + |a-b|*{U or V} (e.g. 2*U + 3*V = 2*(U+V) + V)
            if (a != b) {
                i64 mn = std::min(a, b);
                i64 df = std::abs(a - b);
                i64 extra_base = (a > b) ? U : V;
                for (int ac = 0; ac < 2; ++ac) {
                    std::vector<RepairStep> pre = {RepairStep{uv, U, V, OP_ADD}};
                    i64 t1 = 0, t2 = 0;
                    if (append_mul_val(uv, mn, ac == 1, pre, t1) &&
                        append_mul_val(extra_base, df, ac == 1, pre, t2)) {
                        try_sum_with_r(pre, t1, t2, e.r);
                    }
                }
            }
        }

        // Path B2: Common Factor g = gcd(a, b) > 1 (e.g. 3D-LLL 8*(U + V) +- 48!)
        if (g_ab > 1) {
            const i64 a2 = a / g_ab, b2 = b / g_ab;
            i128 inner128 = static_cast<i128>(a2) * U + static_cast<i128>(b2) * V;
            if (inner128 >= 1 && inner128 <= static_cast<i128>(vl)) {
                i64 inner = static_cast<i64>(inner128);
                std::vector<RepairStep> pre;
                bool ok_in = false;
                if (a2 == 1 && b2 == 1) {
                    pre.push_back(RepairStep{inner, U, V, OP_ADD});
                    ok_in = true;
                } else {
                    i64 t1 = 0, t2 = 0;
                    if (append_mul_val(U, a2, false, pre, t1) &&
                        append_mul_val(V, b2, false, pre, t2)) {
                        pre.push_back(RepairStep{inner, t1, t2, OP_ADD});
                        ok_in = true;
                    }
                }
                if (ok_in) {
                    for (int ac = 0; ac < 2; ++ac) {
                        std::vector<RepairStep> raw = pre;
                        i64 prod = 0;
                        if (append_mul_val(inner, g_ab, ac == 1, raw, prod)) {
                            finish_from_base(raw, prod, e.r);
                        }
                    }
                    // Factored shift g * (inner + r/g) when r % g == 0 (also overflow-safe when r < 0!)
                    if (e.r != 0 && (e.r % g_ab) == 0) {
                        i64 k = e.r / g_ab;
                        i128 ik128 = static_cast<i128>(inner) + static_cast<i128>(k);
                        if (ik128 >= 1 && ik128 <= static_cast<i128>(vl)) {
                            i64 ik = static_cast<i64>(ik128);
                            i64 ak = std::abs(k);
                            auto ks = ws.has_v(ak) ? std::vector<RepairStep>{}
                                                   : synth_edge_atom_fast(ak, ws, r2_snap, r2_fast, boot, vl, fcache, opts, deadline);
                            if (!ks.empty() || ws.has_v(ak)) {
                                for (int ac = 0; ac < 2; ++ac) {
                                    std::vector<RepairStep> raw = pre;
                                    raw.insert(raw.end(), ks.begin(), ks.end());
                                    raw.push_back(RepairStep{ik, inner, ak, (k > 0) ? OP_ADD : OP_SUB});
                                    i64 prod = 0;
                                    if (append_mul_val(ik, g_ab, ac == 1, raw, prod)) {
                                        finish_num(raw, prod);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Path B3: Direct a*U + b*V + r
        if (static_cast<i128>(a) * U <= static_cast<i128>(vl) &&
            static_cast<i128>(b) * V <= static_cast<i128>(vl)) {
            for (int ac = 0; ac < 2; ++ac) {
                std::vector<RepairStep> pre;
                i64 t1 = 0, t2 = 0;
                if (append_mul_val(U, a, ac == 1, pre, t1) &&
                    append_mul_val(V, b, ac == 1, pre, t2)) {
                    try_sum_with_r(pre, t1, t2, e.r);
                }
            }
        }
    } else {
        // Case C: a*U - b*V + r == target_num (where a = e.wa > b = e.wb, U < V)
        const i64 a = e.wa, b = e.wb;
        const i64 d_vu = V - U;
        if (a > b) {
            for (int ac = 0; ac < 2; ++ac) {
                std::vector<RepairStep> pre = {RepairStep{d_vu, V, U, OP_SUB}};
                i64 t1 = 0, t2 = 0;
                if (append_mul_val(U, a - b, ac == 1, pre, t1) &&
                    append_mul_val(d_vu, b, ac == 1, pre, t2)) {
                    try_diff_with_r(pre, t1, t2, e.r);
                }
            }
        }
        if (static_cast<i128>(a) * U <= static_cast<i128>(vl) &&
            static_cast<i128>(b) * V <= static_cast<i128>(vl)) {
            for (int ac = 0; ac < 2; ++ac) {
                std::vector<RepairStep> pre;
                i64 t1 = 0, t2 = 0;
                if (append_mul_val(U, a, ac == 1, pre, t1) &&
                    append_mul_val(V, b, ac == 1, pre, t2)) {
                    try_diff_with_r(pre, t1, t2, e.r);
                }
            }
        }
        if (g_ab > 1) {
            const i64 a2 = a / g_ab, b2 = b / g_ab;
            i128 inner128 = static_cast<i128>(a2) * U - static_cast<i128>(b2) * V;
            if (inner128 >= 1 && inner128 <= static_cast<i128>(vl)) {
                i64 inner = static_cast<i64>(inner128);
                std::vector<RepairStep> pre;
                i64 t1 = 0, t2 = 0;
                if (append_mul_val(U, a2, false, pre, t1) &&
                    append_mul_val(V, b2, false, pre, t2)) {
                    pre.push_back(RepairStep{inner, t1, t2, OP_SUB});
                    for (int ac = 0; ac < 2; ++ac) {
                        std::vector<RepairStep> raw = pre;
                        i64 prod = 0;
                        if (append_mul_val(inner, g_ab, ac == 1, raw, prod)) {
                            finish_from_base(raw, prod, e.r);
                        }
                    }
                }
            }
        }
    }

    return best;
}

// Materialize a single ArborEdge into T_val given its parent(s) are already present in ws!
// Looks up q and |r| in V_cur, R1(V_cur), R2SmallSnap, and R2FastSnap with strict __int128 bounds;
// handles AE_ADD, AE_TRI, AE_WTRI, AE_DIFF (T_i + k*G_diff), and AE_MUL/AE_RAT/AE_GCD (direct, factored-shift, 2-factor).
static std::vector<RepairStep> materialize_arbor_edge(
    i64 T_val, const ArborGraph& ag, const ArborEdge& e,
    const DeepCongWorkspace& ws, const R2SmallSnap* r2_snap, const R2FastSnap* r2_fast,
    const BootstrapCatalog& boot, i64 vl, FactorCache& fcache, const ArborOpts& opts,
    std::chrono::steady_clock::time_point deadline) {

    if (ws.has_v(T_val)) return {};
    const i64 u_val = ag.nodes[static_cast<size_t>(e.u)].val;
    if (!ws.has_v(u_val)) return {};
    if (is_two_parent_edge(e.kind)) {
        if (e.u2 < 0 || !ws.has_v(ag.nodes[static_cast<size_t>(e.u2)].val)) return {};
    }
    if (e.kind == AE_WTRI) {
        return materialize_wtri_edge(T_val, ag, e, ws, r2_snap, r2_fast, boot, vl, fcache, opts, deadline);
    }

    std::vector<RepairStep> best;
    int best_c = INF_INT;
    auto consider = [&](const std::vector<RepairStep>& raw) {
        if (raw.empty()) return;
        std::vector<RepairStep> cl;
        int c = finalize_and_verify_chain(ws, T_val, vl, raw, cl);
        if (c < best_c) { best_c = c; best = std::move(cl); }
    };

    if (e.kind == AE_ADD) {
        i64 ar = std::abs(e.r);
        auto rs = synth_edge_atom_fast(ar, ws, r2_snap, r2_fast, boot, vl, fcache, opts, deadline);
        if (!rs.empty() || ws.has_v(ar)) {
            rs.push_back(RepairStep{T_val, u_val, ar, (e.r > 0) ? OP_ADD : OP_SUB});
            consider(rs);
        }
        return best;
    }

    if (e.kind == AE_DIFF) {
        const i64 g_val = ag.nodes[static_cast<size_t>(e.u2)].val;
        const i64 k = e.q;
        if (k == 1) {
            consider({RepairStep{T_val, u_val, g_val, OP_ADD}});
            return best;
        }
        i128 step128 = static_cast<i128>(k) * static_cast<i128>(g_val);
        if (step128 >= 1 && step128 <= static_cast<i128>(vl)) {
            i64 step_v = static_cast<i64>(step128);
            // Form 1: step = k * G already in V_cur, R1, R2SmallSnap, or R2FastSnap!
            if (ws.has_v(step_v)) {
                consider({RepairStep{T_val, u_val, step_v, OP_ADD}});
                return best;
            }
            uint32_t pk = 0;
            if (ws.find_r1(step_v, pk)) {
                std::vector<RepairStep> raw;
                emit_r1_step(ws, pk, step_v, raw);
                raw.push_back(RepairStep{T_val, u_val, step_v, OP_ADD});
                consider(raw);
                if (best_c <= 2) return best;
            }
            if (r2_snap && r2_snap->valid && step_v <= R2SmallSnap::MAX_R2_VAL) {
                std::vector<RepairStep> raw;
                if (emit_r2_small_checked(ws, r2_snap, step_v, vl, raw)) {
                    raw.push_back(RepairStep{T_val, u_val, step_v, OP_ADD});
                    consider(raw);
                }
            }
            if (k == 2) {
                consider({RepairStep{step_v, g_val, g_val, OP_ADD},
                          RepairStep{T_val, u_val, step_v, OP_ADD}});
                if (best_c <= 2) return best;
            }
            // Form 2: build k via synth_edge_atom_fast (V/R1/R2SmallSnap/R2FastSnap/boot), then k * G + u
            auto ks = synth_edge_atom_fast(k, ws, r2_snap, r2_fast, boot, vl, fcache, opts, deadline);
            if (!ks.empty() || ws.has_v(k)) {
                ks.push_back(RepairStep{step_v, g_val, k, OP_MUL});
                ks.push_back(RepairStep{T_val, u_val, step_v, OP_ADD});
                consider(ks);
            }
            // Form 3: 2-factor cascade k = f1 * f2 (e.g. k = 6 = 2 * 3)
            if (k >= 4 && best_c > 3) {
                for (i64 f1 = 2; f1 * f1 <= k; ++f1) {
                    if (k % f1 != 0) continue;
                    i64 f2 = k / f1;
                    bool ok1 = (f1 == 2 || ws.has_v(f1));
                    bool ok2 = (f2 == 2 || ws.has_v(f2));
                    if (!ok1 || !ok2) continue;
                    i128 p1 = static_cast<i128>(g_val) * f1;
                    if (p1 < 1 || p1 > static_cast<i128>(vl)) continue;
                    std::vector<RepairStep> raw;
                    if (f1 == 2) raw.push_back(RepairStep{static_cast<i64>(p1), g_val, g_val, OP_ADD});
                    else raw.push_back(RepairStep{static_cast<i64>(p1), g_val, f1, OP_MUL});
                    if (f2 == 2) raw.push_back(RepairStep{step_v, static_cast<i64>(p1), static_cast<i64>(p1), OP_ADD});
                    else raw.push_back(RepairStep{step_v, static_cast<i64>(p1), f2, OP_MUL});
                    raw.push_back(RepairStep{T_val, u_val, step_v, OP_ADD});
                    consider(raw);
                }
            }
        }
        return best;
    }

    if (e.kind == AE_TRI) {
        const i64 u2_val = ag.nodes[static_cast<size_t>(e.u2)].val;
        const i128 s128 = static_cast<i128>(u_val) + static_cast<i128>(u2_val);
        // Form A: (u1 + u2) +- |r|
        if (s128 <= static_cast<i128>(vl)) {
            i64 s = static_cast<i64>(s128);
            std::vector<RepairStep> raw;
            if (e.r == 0) {
                raw.push_back(RepairStep{T_val, u_val, u2_val, OP_ADD});
                consider(raw);
            } else {
                i64 ar = std::abs(e.r);
                auto rs = synth_edge_atom_fast(ar, ws, r2_snap, r2_fast, boot, vl, fcache, opts, deadline);
                if (!rs.empty() || ws.has_v(ar)) {
                    raw = std::move(rs);
                    raw.push_back(RepairStep{s, u_val, u2_val, OP_ADD});
                    raw.push_back(RepairStep{T_val, s, ar, (e.r > 0) ? OP_ADD : OP_SUB});
                    consider(raw);
                }
            }
        }
        // Form B (overflow-safe when r < 0): (u2 - |r|) + u1
        if (e.r < 0 && u2_val > -e.r) {
            i64 ar = -e.r;
            auto rs = synth_edge_atom_fast(ar, ws, r2_snap, r2_fast, boot, vl, fcache, opts, deadline);
            if (!rs.empty() || ws.has_v(ar)) {
                i64 w = u2_val - ar;
                rs.push_back(RepairStep{w, u2_val, ar, OP_SUB});
                rs.push_back(RepairStep{T_val, w, u_val, OP_ADD});
                consider(rs);
            }
        }
        return best;
    }

    // AE_MUL, AE_RAT, AE_GCD: T_val = q * u_val + r
    auto append_mul_u = [&](i64 base_u, i64 mult_q, std::vector<RepairStep>& raw, i64& prod_out) -> bool {
        if (mult_q == 1) { prod_out = base_u; return true; }
        i128 p128 = static_cast<i128>(mult_q) * static_cast<i128>(base_u);
        if (p128 < 1 || p128 > static_cast<i128>(vl)) return false;
        prod_out = static_cast<i64>(p128);
        if (ws.has_v(prod_out)) return true;
        uint32_t pk_p = 0;
        if (ws.find_r1(prod_out, pk_p)) {
            emit_r1_step(ws, pk_p, prod_out, raw);
            return true;
        }
        if (mult_q == 2) {
            raw.push_back(RepairStep{prod_out, base_u, base_u, OP_ADD});
            return true;
        }
        if (ws.has_v(mult_q)) {
            raw.push_back(RepairStep{prod_out, base_u, mult_q, OP_MUL});
            return true;
        }
        auto qs = synth_edge_atom_fast(mult_q, ws, r2_snap, r2_fast, boot, vl, fcache, opts, deadline);
        if (qs.empty() && !ws.has_v(mult_q)) return false;
        raw.insert(raw.end(), qs.begin(), qs.end());
        raw.push_back(RepairStep{prod_out, base_u, mult_q, OP_MUL});
        return true;
    };

    // Candidate A: Direct form q * u + r
    {
        std::vector<RepairStep> raw;
        i64 prod = 0;
        if (append_mul_u(u_val, e.q, raw, prod)) {
            if (e.r == 0) {
                consider(raw);
            } else {
                i64 ar = std::abs(e.r);
                auto rs = synth_edge_atom_fast(ar, ws, r2_snap, r2_fast, boot, vl, fcache, opts, deadline);
                if (!rs.empty() || ws.has_v(ar)) {
                    raw.insert(raw.end(), rs.begin(), rs.end());
                    raw.push_back(RepairStep{T_val, prod, ar, (e.r > 0) ? OP_ADD : OP_SUB});
                    consider(raw);
                }
            }
        }
    }

    // Candidate B: Factored-shift form q * (u + k) + r' (also covers overflow-safe k < 0 when q*u > vl)
    if (e.q >= 2 && e.r != 0) {
        i64 k_round = (e.r >= 0) ? ((e.r + e.q / 2) / e.q) : -(((-e.r) + e.q / 2) / e.q);
        i64 k_cands[2] = {k_round, 0};
        int n_kc = 1;
        if (e.r < 0 && static_cast<i128>(e.q) * u_val > static_cast<i128>(vl)) {
            i64 k_ceil = -(((-e.r) + e.q - 1) / e.q);
            if (k_ceil != k_round) k_cands[n_kc++] = k_ceil;
        }
        for (int ki = 0; ki < n_kc; ++ki) {
            i64 k = k_cands[ki];
            if (k == 0) continue;
            i128 uk128 = static_cast<i128>(u_val) + static_cast<i128>(k);
            i128 rp128 = static_cast<i128>(e.r) - static_cast<i128>(k) * static_cast<i128>(e.q);
            if (uk128 >= 1 && uk128 <= static_cast<i128>(vl) &&
                static_cast<i128>(e.q) * uk128 <= static_cast<i128>(vl)) {
                i64 uk = static_cast<i64>(uk128);
                i64 rp = static_cast<i64>(rp128);
                i64 ak = std::abs(k);
                auto ks = synth_edge_atom_fast(ak, ws, r2_snap, r2_fast, boot, vl, fcache, opts, deadline);
                if (!ks.empty() || ws.has_v(ak)) {
                    std::vector<RepairStep> raw = std::move(ks);
                    raw.push_back(RepairStep{uk, u_val, ak, (k > 0) ? OP_ADD : OP_SUB});
                    i64 prod = 0;
                    if (append_mul_u(uk, e.q, raw, prod)) {
                        if (rp == 0) {
                            consider(raw);
                        } else {
                            i64 arp = std::abs(rp);
                            auto rps = synth_edge_atom_fast(arp, ws, r2_snap, r2_fast, boot, vl, fcache, opts, deadline);
                            if (!rps.empty() || ws.has_v(arp)) {
                                raw.insert(raw.end(), rps.begin(), rps.end());
                                raw.push_back(RepairStep{T_val, prod, arp, (rp > 0) ? OP_ADD : OP_SUB});
                                consider(raw);
                            }
                        }
                    }
                }
            }
        }
    }

    // Candidate C: 2-factor cascade q = f1 * f2 where f1, f2 are in V_cur or R1(V_cur)
    if (e.q >= 4 && !ws.has_v(e.q) && best_c > 3) {
        const i64 q = e.q;
        auto try_f1f2 = [&](i64 f1, i64 f2) {
            i128 p1 = static_cast<i128>(u_val) * f1;
            i128 p2 = p1 * f2;
            if (p1 < 1 || p1 > static_cast<i128>(vl) || p2 < 1 || p2 > static_cast<i128>(vl)) return;
            std::vector<RepairStep> raw;
            if (f1 == 2) {
                raw.push_back(RepairStep{static_cast<i64>(p1), u_val, u_val, OP_ADD});
            } else if (ws.has_v(f1)) {
                raw.push_back(RepairStep{static_cast<i64>(p1), u_val, f1, OP_MUL});
            } else {
                uint32_t pk1 = 0;
                if (!ws.find_r1(f1, pk1)) return;
                emit_r1_step(ws, pk1, f1, raw);
                raw.push_back(RepairStep{static_cast<i64>(p1), u_val, f1, OP_MUL});
            }
            if (f2 == 2) {
                raw.push_back(RepairStep{static_cast<i64>(p2), static_cast<i64>(p1), static_cast<i64>(p1), OP_ADD});
            } else if (ws.has_v(f2)) {
                raw.push_back(RepairStep{static_cast<i64>(p2), static_cast<i64>(p1), f2, OP_MUL});
            } else {
                uint32_t pk2 = 0;
                if (!ws.find_r1(f2, pk2)) return;
                emit_r1_step(ws, pk2, f2, raw);
                raw.push_back(RepairStep{static_cast<i64>(p2), static_cast<i64>(p1), f2, OP_MUL});
            }
            if (e.r == 0) {
                consider(raw);
            } else {
                i64 ar = std::abs(e.r);
                auto rs = synth_edge_atom_fast(ar, ws, r2_snap, r2_fast, boot, vl, fcache, opts, deadline);
                if (!rs.empty() || ws.has_v(ar)) {
                    raw.insert(raw.end(), rs.begin(), rs.end());
                    raw.push_back(RepairStep{T_val, static_cast<i64>(p2), ar, (e.r > 0) ? OP_ADD : OP_SUB});
                    consider(raw);
                }
            }
        };

        auto ws_has_r1 = [&](i64 v) -> bool {
            uint32_t dummy_pk = 0;
            return ws.find_r1(v, dummy_pk);
        };
        for (i64 f1 : ws.v_sorted) {
            if (f1 < 2) continue;
            if (f1 * f1 > q) break;
            if (q % f1 != 0) continue;
            i64 f2 = q / f1;
            if (f2 == 2 || ws.has_v(f2) || ws_has_r1(f2)) try_f1f2(f1, f2);
        }
        if ((q & 1LL) == 0 && (q / 2) >= 2 && (ws.has_v(q / 2) || ws_has_r1(q / 2))) {
            try_f1f2(2, q / 2);
        }
    }

    return best;
}

// ============================================================================
// 10. Upgrade 3: Mode 1 (Full Arborescence Basin Synthesis) & Mode 2
//     (Surgical Arborescence-Cluster Injection + Reverse-Order Hybrid)
// ============================================================================

// Shared Kahn Topological Cascade builder for a subset of active nodes in `plan`
// (node_mask == nullptr builds ALL active nodes in `plan`, i.e., Mode 1;
//  node_mask != nullptr builds ONLY masked active nodes on top of `d_init`, i.e., Mode 2!).
static std::vector<DagNode> execute_arbor_cascade(
    const Puzzle& p,
    std::vector<DagNode> d_cur,
    const ArborGraph& ag,
    const ArborPlan& plan,
    const std::vector<uint8_t>* node_mask,
    const TargetStructure& ts,
    const BootstrapCatalog& boot,
    ThreadContext& ctx,
    const ArborOpts& opts,
    int abort_ops_cap,
    std::chrono::steady_clock::time_point deadline,
    bool compress_virt_root = false) {

    const int n_sv = static_cast<int>(p.starting_values.size());
    const int M = static_cast<int>(ag.nodes.size());
    const i64 vl = p.value_limit;

    std::unordered_set<i64> smooth_set;
    for (size_t i = 0; i < ts.targets.size(); ++i) if (ts.is_smooth[i]) smooth_set.insert(ts.targets[i]);

    std::vector<uint8_t> want(static_cast<size_t>(M), 0);
    int total_want = 0;
    for (int u = 0; u < M; ++u) {
        if (!plan.active_node[static_cast<size_t>(u)]) continue;
        if (node_mask && !(*node_mask)[static_cast<size_t>(u)]) continue;
        want[static_cast<size_t>(u)] = 1;
        ++total_want;
    }
    if (total_want == 0) return d_cur;

    // Compute in-degrees & out-degrees restricted to active plan edges within `want`
    std::vector<int> indeg(static_cast<size_t>(M), 0);
    std::vector<int> outdeg(static_cast<size_t>(M), 0);
    std::vector<std::vector<int>> children(static_cast<size_t>(M));
    for (int v = 0; v < M; ++v) {
        if (!want[static_cast<size_t>(v)]) continue;
        int ei = plan.chosen_in_edge[static_cast<size_t>(v)];
        if (ei < 0) continue;
        const auto& e = ag.edges[static_cast<size_t>(ei)];
        if (want[static_cast<size_t>(e.u)]) {
            ++indeg[static_cast<size_t>(v)];
            ++outdeg[static_cast<size_t>(e.u)];
            children[static_cast<size_t>(e.u)].push_back(v);
        }
        if (is_two_parent_edge(e.kind) && e.u2 >= 0 && want[static_cast<size_t>(e.u2)]) {
            ++indeg[static_cast<size_t>(v)];
            ++outdeg[static_cast<size_t>(e.u2)];
            children[static_cast<size_t>(e.u2)].push_back(v);
        }
    }

    ctx.ws_main.build_from_dag(p, d_cur);
    ctx.r2_fast.reset(vl, static_cast<size_t>(opts.r2_fast_cap));
    sync_r2_fast_incremental(ctx.ws_main, ctx.r2_fast);

    static std::atomic<u64> g_arbor_snap_ver{70000000ULL};
    const R2SmallSnap* snap_ptr = nullptr;
    if (opts.enable_r2_small && opts.r2_small_cap > 0) {
        const u64 sv = g_arbor_snap_ver.fetch_add(1ULL, std::memory_order_relaxed);
        const int init_r2_cap = (static_cast<int>(d_cur.size()) >= n_sv + 12)
                                    ? std::min(opts.r2_small_cap, 240000)
                                    : std::min(opts.r2_small_cap, 100000);
        build_r2_small_snap_from_ws(ctx.ws_main, vl, sv, init_r2_cap, ctx.r2_snap);
        if (ctx.r2_snap.valid) snap_ptr = &ctx.r2_snap;
    }

    std::vector<uint8_t> built(static_cast<size_t>(M), 0);
    std::vector<int> ready;
    ready.reserve(static_cast<size_t>(M));
    for (int u = 0; u < M; ++u) {
        if (want[static_cast<size_t>(u)] && indeg[static_cast<size_t>(u)] == 0) ready.push_back(u);
    }

    auto ready_priority = [&](int u) -> std::tuple<int, int, double, i64> {
        const auto& nd = ag.nodes[static_cast<size_t>(u)];
        int ei = plan.chosen_in_edge[static_cast<size_t>(u)];
        if (ei >= 0) {
            double ec = ag.edges[static_cast<size_t>(ei)].raw_cost;
            if (ec <= 3.5) return {0, -outdeg[static_cast<size_t>(u)], ec, nd.val};
            return {2, -outdeg[static_cast<size_t>(u)], ec, nd.val};
        }
        if (nd.is_virtual || outdeg[static_cast<size_t>(u)] >= 1) {
            return {1, -outdeg[static_cast<size_t>(u)] * 10 - (nd.is_virtual ? 5 : 0),
                    static_cast<double>(bitlen64(nd.val)), nd.val};
        }
        return {3, smooth_set.count(nd.val) ? 0 : 1, static_cast<double>(bitlen64(nd.val)), nd.val};
    };

    int processed = 0;
    const int snap_pt1 = std::max(3, total_want / 2);

    while (!ready.empty()) {
        if (std::chrono::steady_clock::now() >= deadline) return {};
        if (static_cast<int>(d_cur.size()) - n_sv > abort_ops_cap) return {};

        auto best_it = std::min_element(ready.begin(), ready.end(), [&](int a, int b) {
            return ready_priority(a) < ready_priority(b);
        });
        int u = *best_it;
        ready.erase(best_it);
        if (built[static_cast<size_t>(u)]) continue;
        built[static_cast<size_t>(u)] = 1;
        ++processed;

        if (processed == snap_pt1 &&
            opts.enable_r2_small && opts.r2_small_cap > 0 &&
            std::chrono::steady_clock::now() < deadline) {
            const u64 sv = g_arbor_snap_ver.fetch_add(1ULL, std::memory_order_relaxed);
            build_r2_small_snap_from_ws(ctx.ws_main, vl, sv, std::min(opts.r2_small_cap, 220000), ctx.r2_snap);
            if (ctx.r2_snap.valid) snap_ptr = &ctx.r2_snap;
        }

        const auto& nd = ag.nodes[static_cast<size_t>(u)];
        const i64 val = nd.val;

        if (!ctx.ws_main.has_v(val)) {
            std::vector<RepairStep> best_steps;
            int best_c = INF_INT;

            auto consider = [&](const std::vector<RepairStep>& raw) {
                if (raw.empty()) return;
                std::vector<RepairStep> cl;
                int c = finalize_and_verify_chain(ctx.ws_main, val, vl, raw, cl);
                if (c < best_c) { best_c = c; best_steps = std::move(cl); }
            };

            const bool is_hub_or_root = nd.is_virtual || (outdeg[static_cast<size_t>(u)] >= 1 &&
                                                          plan.chosen_in_edge[static_cast<size_t>(u)] < 0);
            const auto node_dl = std::min(
                deadline,
                std::chrono::steady_clock::now() + std::chrono::milliseconds(is_hub_or_root ? 45 : 24));

            // 1. Precomputed GCD / Diff-GCD minimal steps if virtual hub
            if ((nd.virt_kind == 2 || nd.virt_kind == 4) && !nd.gcd_sv_steps.empty()) {
                consider(nd.gcd_sv_steps);
            }

            // 1B. Reverse-division derivation for peeled hidden ancestors H / H_grand if any child is ALREADY in ws_main!
            if (best_c > 2 && (nd.virt_kind == 1 || nd.virt_kind == 3)) {
                for (int ei : ag.out_edges[static_cast<size_t>(u)]) {
                    const auto& e = ag.edges[static_cast<size_t>(ei)];
                    if (e.kind != AE_RAT || e.q < 2) continue;
                    i64 cv = ag.nodes[static_cast<size_t>(e.to)].val;
                    if (!ctx.ws_main.has_v(cv)) continue;
                    i128 num128 = static_cast<i128>(cv) - static_cast<i128>(e.r);
                    if (num128 < 1 || num128 > static_cast<i128>(vl)) continue;
                    i64 num = static_cast<i64>(num128);
                    if (num % e.q != 0 || (num / e.q) != val) continue;
                    std::vector<RepairStep> raw;
                    if (e.r != 0) {
                        i64 ar = std::abs(e.r);
                        auto rs = synth_edge_atom_fast(ar, ctx.ws_main, snap_ptr, &ctx.r2_fast, boot, vl, ctx.fcache, opts, node_dl);
                        if (rs.empty() && !ctx.ws_main.has_v(ar)) continue;
                        raw.insert(raw.end(), rs.begin(), rs.end());
                        raw.push_back(RepairStep{num, cv, ar, (e.r > 0) ? OP_SUB : OP_ADD});
                    }
                    auto qs = synth_edge_atom_fast(e.q, ctx.ws_main, snap_ptr, &ctx.r2_fast, boot, vl, ctx.fcache, opts, node_dl);
                    if (qs.empty() && !ctx.ws_main.has_v(e.q)) continue;
                    raw.insert(raw.end(), qs.begin(), qs.end());
                    raw.push_back(RepairStep{val, num, e.q, OP_DIV});
                    consider(raw);
                    if (best_c <= 2) break;
                }
            }

            // 2. Materialize chosen incoming arbor edge + any other ready incoming edges in ag!
            int chosen_ei = plan.chosen_in_edge[static_cast<size_t>(u)];
            if (chosen_ei >= 0) {
                auto est = materialize_arbor_edge(val, ag, ag.edges[static_cast<size_t>(chosen_ei)],
                                                  ctx.ws_main, snap_ptr, &ctx.r2_fast, boot, vl, ctx.fcache, opts, node_dl);
                consider(est);
            }
            if (best_c > 2) {
                int tried_alt = 0;
                for (int ei : ag.in_edges[static_cast<size_t>(u)]) {
                    if (ei == chosen_ei || tried_alt >= 6) continue;
                    const auto& e = ag.edges[static_cast<size_t>(ei)];
                    if (!ctx.ws_main.has_v(ag.nodes[static_cast<size_t>(e.u)].val)) continue;
                    if (is_two_parent_edge(e.kind) &&
                        (e.u2 < 0 || !ctx.ws_main.has_v(ag.nodes[static_cast<size_t>(e.u2)].val))) continue;
                    ++tried_alt;
                    auto est = materialize_arbor_edge(val, ag, e, ctx.ws_main, snap_ptr, &ctx.r2_fast,
                                                      boot, vl, ctx.fcache, opts, node_dl);
                    consider(est);
                    if (best_c <= 2) break;
                }
            }
            // Reverse TRI subtraction: if val = T_c - T_b +- r where T_b, T_c are ALREADY in ws_main (useful in Mode 2!)
            if (best_c > 2 && nd.is_target) {
                for (int ei : ag.out_edges[static_cast<size_t>(u)]) {
                    const auto& e = ag.edges[static_cast<size_t>(ei)];
                    if (e.kind != AE_TRI) continue;
                    int other = (e.u == u) ? e.u2 : e.u;
                    if (other < 0) continue;
                    i64 v_big = ag.nodes[static_cast<size_t>(e.to)].val;
                    i64 v_oth = ag.nodes[static_cast<size_t>(other)].val;
                    if (!ctx.ws_main.has_v(v_big) || !ctx.ws_main.has_v(v_oth)) continue;
                    if (v_big <= v_oth) continue;
                    i64 diff = v_big - v_oth;
                    if (diff == val) {
                        consider({RepairStep{val, v_big, v_oth, OP_SUB}});
                        break;
                    }
                    i64 rem = val - diff;
                    i64 arem = std::abs(rem);
                    if (arem > 0 && arem <= (1LL << 20)) {
                        auto rs = synth_edge_atom_fast(arem, ctx.ws_main, snap_ptr, &ctx.r2_fast, boot, vl, ctx.fcache, opts, node_dl);
                        if (!rs.empty() || ctx.ws_main.has_v(arem)) {
                            rs.push_back(RepairStep{diff, v_big, v_oth, OP_SUB});
                            rs.push_back(RepairStep{val, diff, arem, (rem > 0) ? OP_ADD : OP_SUB});
                            consider(rs);
                        }
                    }
                }
            }

            // 3. Fast combined search + search_hybrid_full (R1-Div + R2-Shift + deep_cong_v2)
            // If materialize_arbor_edge already achieved <= 3 ops, check fast R1/2-op directly first
            // before spending search time so dense 30-target Mode 1 cascades never time out!
            if (best_c > 1 && best_c <= 3) {
                uint32_t pk1 = 0;
                if (ctx.ws_main.find_r1(val, pk1)) {
                    std::vector<RepairStep> tmp; emit_r1_step(ctx.ws_main, pk1, val, tmp);
                    consider(tmp);
                }
                if (best_c > 2) {
                    TwoOpHit h2 = check_2op_on_ws(val, ctx.ws_main, vl);
                    if (h2.found) {
                        std::vector<RepairStep> tmp; emit_2op_steps(ctx.ws_main, val, h2, tmp);
                        consider(tmp);
                    }
                }
            }
            if ((best_c > 3 || (is_hub_or_root && best_c > 2)) && std::chrono::steady_clock::now() < node_dl) {
                int fbgt = std::min(best_c - 1, is_hub_or_root ? 14 : 12);
                auto fsteps = derive_target_fast_combined(
                    val, smooth_set.count(val) != 0, ctx.ws_main, &ctx.r2_fast, boot, vl,
                    ctx.fcache, opts, fbgt, node_dl, &ts);
                consider(fsteps);
            }
            if ((best_c > 4 || (is_hub_or_root && best_c > 3)) && std::chrono::steady_clock::now() < node_dl) {
                int hbgt = std::min(best_c - 1, is_hub_or_root ? 14 : 11);
                auto rf = search_hybrid_full(val, ctx.ws_main, snap_ptr, vl, hbgt,
                                             ctx.fcache, opts, node_dl, is_hub_or_root);
                if (rf.found) consider(rf.steps);
            }
            // Extra backward beam for peeled hidden ancestors H / roots so H is compressed tightly!
            if (best_c > 8 && is_hub_or_root && std::chrono::steady_clock::now() < deadline) {
                auto bdl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(35));
                auto bm = compact_backward_beam(val, ctx.ws_main, snap_ptr, &ctx.r2_fast, boot, vl,
                                                std::min(best_c - 1, 18), 72, bdl);
                consider(bm);
            }
            if (best_steps.empty()) {
                std::vector<RepairStep> fb;
                if (build_small_or_horner_chain(val, ctx.ws_main, boot, vl, fb)) consider(fb);
            }
            if (best_steps.empty()) return {};

            if (!append_repair_to_dag(d_cur, best_steps, vl)) return {};
            for (const auto& s : best_steps) {
                ctx.ws_main.add_value_incremental(s.val, 2, 0);
            }
            // Immediately compress a freshly built peeled virtual root H / H_grand via DomCone
            // (with fresh R2SmallSnap on v_safe) BEFORE downstream targets lock its intermediates!
            if (compress_virt_root && (nd.virt_kind == 1 || nd.virt_kind == 3) && best_steps.size() >= 8 &&
                opts.enable_dom_collapse && std::chrono::steady_clock::now() < deadline) {
                Puzzle p_h = p;
                p_h.targets.clear();
                p_h.targets.push_back(val);
                for (int ti = 0; ti < ag.NT; ++ti) {
                    i64 tv = ag.nodes[static_cast<size_t>(ti)].val;
                    if (ctx.ws_main.has_v(tv)) p_h.targets.push_back(tv);
                }
                DagInfo hinfo = analyze_dag(p_h, d_cur);
                std::vector<int> h_cands;
                for (int hu = n_sv; hu < hinfo.N; ++hu) {
                    if (static_cast<i64>(d_cur[static_cast<size_t>(hu)].val) == val) continue;
                    PostDomCone hc = compute_post_dom_cone(d_cur, hinfo, hu);
                    if (hc.dom_gain >= 4) h_cands.push_back(hu);
                }
                std::sort(h_cands.begin(), h_cands.end(), [&](int a, int b) {
                    int ga = compute_post_dom_cone(d_cur, hinfo, a).dom_gain;
                    int gb = compute_post_dom_cone(d_cur, hinfo, b).dom_gain;
                    if (ga != gb) return ga < gb;
                    return a < b;
                });
                bool h_improved = false;
                for (size_t hi = 0; hi < std::min<size_t>(h_cands.size(), 10) &&
                                    std::chrono::steady_clock::now() < deadline; ++hi) {
                    int hu = h_cands[hi];
                    if (hu >= static_cast<int>(d_cur.size())) continue;
                    PostDomCone cone = compute_post_dom_cone(d_cur, hinfo, hu);
                    if (cone.dom_gain < 4) continue;
                    int hbgt = std::min(cone.dom_gain - 1, 9);
                    if (hbgt < 1) continue;
                    ctx.ws_sub.build_from_dag(p_h, d_cur, &cone.v_safe_ids);
                    const R2SmallSnap* h_snap = snap_ptr;
                    if (opts.enable_r2_small && opts.r2_small_cap > 0) {
                        const u64 hsv = g_arbor_snap_ver.fetch_add(1ULL, std::memory_order_relaxed);
                        build_r2_small_snap_from_ws(ctx.ws_sub, vl, hsv, std::min(opts.r2_small_cap, 120000), ctx.r2_snap);
                        if (ctx.r2_snap.valid) h_snap = &ctx.r2_snap;
                    }
                    auto hdl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(30));
                    auto rr = search_hybrid_full(static_cast<i64>(d_cur[static_cast<size_t>(hu)].val),
                                                 ctx.ws_sub, h_snap, vl, hbgt, ctx.fcache, opts, hdl, true);
                    if (rr.found && rr.cost < cone.dom_gain) {
                        auto cand = splice_single_dom_collapse(p_h, d_cur, cone, rr.steps);
                        if (!cand.empty()) {
                            auto pr = prune_and_dedup_dag(p_h, cand);
                            if (!pr.empty() && pr.size() < d_cur.size()) {
                                d_cur = std::move(pr);
                                hinfo = analyze_dag(p_h, d_cur);
                                h_improved = true;
                            }
                        }
                    }
                }
                if (h_improved) {
                    ctx.ws_main.build_from_dag(p, d_cur);
                    ctx.r2_fast.reset(vl, static_cast<size_t>(opts.r2_fast_cap));
                    if (opts.enable_r2_small && opts.r2_small_cap > 0) {
                        const u64 hsv = g_arbor_snap_ver.fetch_add(1ULL, std::memory_order_relaxed);
                        build_r2_small_snap_from_ws(ctx.ws_main, vl, hsv, std::min(opts.r2_small_cap, 240000), ctx.r2_snap);
                        if (ctx.r2_snap.valid) snap_ptr = &ctx.r2_snap;
                    }
                }
            }
            sync_r2_fast_incremental(ctx.ws_main, ctx.r2_fast);
        }

        // Unlock children in Kahn order
        for (int ch : children[static_cast<size_t>(u)]) {
            if (--indeg[static_cast<size_t>(ch)] == 0) ready.push_back(ch);
        }
    }

    // Safety check: ensure every wanted target was built
    for (int u = 0; u < ag.NT; ++u) {
        if (want[static_cast<size_t>(u)] && !ctx.ws_main.has_v(ag.nodes[static_cast<size_t>(u)].val)) {
            return {};
        }
    }
    return d_cur;
}

// Extract connected algebraic target components (|CC| >= 2) from an ArborPlan
static std::vector<std::vector<int>> extract_arbor_components(
    const ArborGraph& ag, const ArborPlan& plan) {

    const int NT = ag.NT;
    const int M = static_cast<int>(ag.nodes.size());
    std::vector<std::vector<int>> adj(static_cast<size_t>(M));
    for (int v = 0; v < M; ++v) {
        if (!plan.active_node[static_cast<size_t>(v)]) continue;
        int ei = plan.chosen_in_edge[static_cast<size_t>(v)];
        if (ei < 0) continue;
        const auto& e = ag.edges[static_cast<size_t>(ei)];
        adj[static_cast<size_t>(v)].push_back(e.u);
        adj[static_cast<size_t>(e.u)].push_back(v);
        if (is_two_parent_edge(e.kind) && e.u2 >= 0) {
            adj[static_cast<size_t>(v)].push_back(e.u2);
            adj[static_cast<size_t>(e.u2)].push_back(v);
        }
    }

    std::vector<uint8_t> vis(static_cast<size_t>(M), 0);
    std::vector<std::vector<int>> comps;
    for (int i = 0; i < M; ++i) {
        if (!plan.active_node[static_cast<size_t>(i)] || vis[static_cast<size_t>(i)] || adj[static_cast<size_t>(i)].empty()) continue;
        std::vector<int> q = {i}, nodes_cc;
        vis[static_cast<size_t>(i)] = 1;
        for (size_t head = 0; head < q.size(); ++head) {
            int cur = q[head];
            nodes_cc.push_back(cur);
            for (int nb : adj[static_cast<size_t>(cur)]) {
                if (!vis[static_cast<size_t>(nb)]) {
                    vis[static_cast<size_t>(nb)] = 1;
                    q.push_back(nb);
                }
            }
        }
        int t_cnt = 0;
        for (int u : nodes_cc) if (u < NT) ++t_cnt;
        if (t_cnt >= 2) comps.push_back(std::move(nodes_cc));
    }
    std::sort(comps.begin(), comps.end(), [&](const std::vector<int>& a, const std::vector<int>& b) {
        int ta = 0, tb = 0;
        for (int u : a) if (u < NT) ++ta;
        for (int u : b) if (u < NT) ++tb;
        if (ta != tb) return ta > tb;
        return a.size() > b.size();
    });
    return comps;
}

// Upgrade 4 helper: extract Mask_TopAncestor — ONLY the targets attached to the single highest-coverage
// peeled CF-RAT / 2-layer ancestor tree (surgical strike of 3..10 targets on heavy mixed puzzles!).
static std::vector<int> extract_top_ancestor_mask(const ArborGraph& ag, const ArborPlan& plan) {
    const int NT = ag.NT;
    const int M = static_cast<int>(ag.nodes.size());
    std::vector<std::vector<std::pair<double, int>>> dir_ch(static_cast<size_t>(M));
    for (int v = 0; v < M; ++v) {
        if (!plan.active_node[static_cast<size_t>(v)]) continue;
        int ei = plan.chosen_in_edge[static_cast<size_t>(v)];
        if (ei < 0) continue;
        const auto& e = ag.edges[static_cast<size_t>(ei)];
        if (e.u >= 0 && plan.active_node[static_cast<size_t>(e.u)]) {
            dir_ch[static_cast<size_t>(e.u)].push_back({e.raw_cost, v});
        }
        if (e.kind == AE_DIFF && e.u2 >= 0 && plan.active_node[static_cast<size_t>(e.u2)]) {
            dir_ch[static_cast<size_t>(e.u2)].push_back({e.raw_cost, v});
        }
    }
    for (auto& chs : dir_ch) {
        std::sort(chs.begin(), chs.end(), [](const auto& a, const auto& b) {
            if (std::abs(a.first - b.first) > 1e-6) return a.first < b.first;
            return a.second < b.second;
        });
    }

    auto collect_tree_from = [&](int root_v, int max_targets) -> std::vector<int> {
        std::vector<int> out = {root_v};
        std::vector<uint8_t> vis(static_cast<size_t>(M), 0);
        vis[static_cast<size_t>(root_v)] = 1;
        int t_cnt = (root_v < NT) ? 1 : 0;
        for (size_t hd = 0; hd < out.size(); ++hd) {
            int cur = out[hd];
            for (const auto& [ec, ch] : dir_ch[static_cast<size_t>(cur)]) {
                (void)ec;
                if (vis[static_cast<size_t>(ch)]) continue;
                if (ch < NT) {
                    if (t_cnt >= max_targets) continue;
                    // For AE_DIFF edges, ensure the base target e.u is also included if room permits
                    int ei = plan.chosen_in_edge[static_cast<size_t>(ch)];
                    if (ei >= 0 && ag.edges[static_cast<size_t>(ei)].kind == AE_DIFF) {
                        int base_t = ag.edges[static_cast<size_t>(ei)].u;
                        if (base_t >= 0 && base_t < NT && !vis[static_cast<size_t>(base_t)]) {
                            if (t_cnt + 2 > max_targets) continue;
                            vis[static_cast<size_t>(base_t)] = 1;
                            out.push_back(base_t);
                            ++t_cnt;
                        }
                    }
                    ++t_cnt;
                }
                vis[static_cast<size_t>(ch)] = 1;
                out.push_back(ch);
            }
        }
        return out;
    };

    std::vector<int> best_mask;
    double best_score = -1e18;
    for (int v = NT; v < M; ++v) {
        if (!plan.active_node[static_cast<size_t>(v)]) continue;
        const auto& vn = ag.nodes[static_cast<size_t>(v)];
        if (vn.virt_kind != 3 && vn.virt_kind != 1 && vn.virt_kind != 4) continue;
        // Skip L1 H whose parent in plan is an active L2 Grandparent (Grandparent tree supersedes it!)
        int pei = plan.chosen_in_edge[static_cast<size_t>(v)];
        if (vn.virt_kind == 1 && pei >= 0 && ag.edges[static_cast<size_t>(pei)].u >= NT &&
            ag.nodes[static_cast<size_t>(ag.edges[static_cast<size_t>(pei)].u)].virt_kind == 3 &&
            plan.active_node[static_cast<size_t>(ag.edges[static_cast<size_t>(pei)].u)]) {
            continue;
        }
        auto mask = collect_tree_from(v, 10);
        int nt_in = 0;
        for (int u : mask) if (u < NT) ++nt_in;
        if (nt_in < 2 || nt_in >= NT) continue;
        double sc = static_cast<double>(nt_in) * 10.0 +
                    (nt_in >= 3 && nt_in <= 10 ? 25.0 : 0.0) +
                    (vn.virt_kind == 3 ? 18.0 : (vn.virt_kind == 1 ? 12.0 : 8.0)) +
                    0.5 * static_cast<double>(bitlen64(vn.val));
        if (sc > best_score) {
            best_score = sc;
            best_mask = std::move(mask);
        }
    }
    return best_mask;
}

// Upgrade 3 (cpp_arbor v3): extract Mask_WTRI_Cluster — connected component of AE_WTRI edges + their parents
// (3..14 targets) so heavy 60-bit mixed puzzles collapse their W-TRI sub-cluster without disturbing independent targets!
static std::vector<int> extract_wtri_cluster_mask(const ArborGraph& ag, const ArborPlan& plan) {
    const int NT = ag.NT;
    const int M = static_cast<int>(ag.nodes.size());
    std::vector<std::vector<int>> adj(static_cast<size_t>(M));
    std::vector<int> wtri_targets;
    for (int v = 0; v < M; ++v) {
        if (!plan.active_node[static_cast<size_t>(v)]) continue;
        int ei = plan.chosen_in_edge[static_cast<size_t>(v)];
        if (ei < 0) continue;
        const auto& e = ag.edges[static_cast<size_t>(ei)];
        if (e.kind != AE_WTRI) continue;
        if (v < NT) wtri_targets.push_back(v);
        if (e.u >= 0 && plan.active_node[static_cast<size_t>(e.u)]) {
            adj[static_cast<size_t>(v)].push_back(e.u);
            adj[static_cast<size_t>(e.u)].push_back(v);
        }
        if (e.u2 >= 0 && plan.active_node[static_cast<size_t>(e.u2)]) {
            adj[static_cast<size_t>(v)].push_back(e.u2);
            adj[static_cast<size_t>(e.u2)].push_back(v);
        }
    }
    if (wtri_targets.empty()) return {};

    // Connected components induced by AE_WTRI edges + their parents
    std::vector<uint8_t> vis(static_cast<size_t>(M), 0);
    std::vector<int> best_comp;
    double best_sc = -1e18;
    for (int seed_v : wtri_targets) {
        if (vis[static_cast<size_t>(seed_v)]) continue;
        std::vector<int> q = {seed_v}, comp;
        vis[static_cast<size_t>(seed_v)] = 1;
        for (size_t hd = 0; hd < q.size(); ++hd) {
            int cur = q[hd];
            comp.push_back(cur);
            for (int nb : adj[static_cast<size_t>(cur)]) {
                if (!vis[static_cast<size_t>(nb)]) {
                    vis[static_cast<size_t>(nb)] = 1;
                    q.push_back(nb);
                }
            }
        }
        int nt_in = 0, n_wtri = 0;
        for (int u : comp) {
            if (u < NT) ++nt_in;
            int ei = plan.chosen_in_edge[static_cast<size_t>(u)];
            if (ei >= 0 && ag.edges[static_cast<size_t>(ei)].kind == AE_WTRI) ++n_wtri;
        }
        if (nt_in < 3) continue;

        // If component > 14 targets, greedily extract a closed 3..14-target W-TRI sub-cluster
        if (nt_in > 14) {
            std::vector<int> w_nodes;
            for (int u : comp) {
                int ei = plan.chosen_in_edge[static_cast<size_t>(u)];
                if (ei >= 0 && ag.edges[static_cast<size_t>(ei)].kind == AE_WTRI) w_nodes.push_back(u);
            }
            std::sort(w_nodes.begin(), w_nodes.end(), [&](int a, int b) {
                const auto& ea = ag.edges[static_cast<size_t>(plan.chosen_in_edge[static_cast<size_t>(a)])];
                const auto& eb = ag.edges[static_cast<size_t>(plan.chosen_in_edge[static_cast<size_t>(b)])];
                if (std::abs(ea.raw_cost - eb.raw_cost) > 1e-6) return ea.raw_cost < eb.raw_cost;
                return a < b;
            });
            std::vector<uint8_t> in_sub(static_cast<size_t>(M), 0);
            std::vector<int> sub;
            int sub_t = 0;
            for (int wn : w_nodes) {
                const auto& e = ag.edges[static_cast<size_t>(plan.chosen_in_edge[static_cast<size_t>(wn)])];
                int add_t = 0;
                if (wn < NT && !in_sub[static_cast<size_t>(wn)]) ++add_t;
                if (e.u >= 0 && e.u < NT && !in_sub[static_cast<size_t>(e.u)]) ++add_t;
                if (e.u2 >= 0 && e.u2 < NT && !in_sub[static_cast<size_t>(e.u2)]) ++add_t;
                if (sub_t + add_t > 14) continue;
                auto add_nd = [&](int x) {
                    if (x >= 0 && !in_sub[static_cast<size_t>(x)]) {
                        in_sub[static_cast<size_t>(x)] = 1;
                        sub.push_back(x);
                        if (x < NT) ++sub_t;
                    }
                };
                add_nd(wn);
                add_nd(e.u);
                add_nd(e.u2);
            }
            comp = std::move(sub);
            nt_in = sub_t;
            n_wtri = 0;
            for (int u : comp) {
                int ei = plan.chosen_in_edge[static_cast<size_t>(u)];
                if (ei >= 0 && ag.edges[static_cast<size_t>(ei)].kind == AE_WTRI) ++n_wtri;
            }
        }
        if (nt_in < 3 || nt_in >= NT) continue;
        double sc = static_cast<double>(n_wtri) * 18.0 + static_cast<double>(nt_in) * 4.0;
        if (sc > best_sc) {
            best_sc = sc;
            best_comp = std::move(comp);
        }
    }
    return best_comp;
}

// Mode 2A: Surgical Arborescence-Cluster Injection on Incumbent D_inc
// When `drop_only_wtri_children == true`, drops ONLY targets whose chosen plan edge is AE_WTRI
// (leaving their already-polished parent targets intact in D_base for surgical 2-4 op replacement!).
static std::vector<DagNode> run_mode2_arbor_inject(
    const Puzzle& p,
    const std::vector<DagNode>& inc_dag,
    const DagInfo& inc_info,
    const ArborGraph& ag,
    const ArborPlan& plan,
    const std::vector<int>& cluster_nodes,
    const TargetStructure& ts,
    const BootstrapCatalog& boot,
    ThreadContext& ctx,
    const ArborOpts& opts,
    int abort_ops_cap,
    std::chrono::steady_clock::time_point deadline,
    bool drop_only_wtri_children = false) {

    const int n_sv = static_cast<int>(p.starting_values.size());
    const int M = static_cast<int>(ag.nodes.size());
    const i64 vl = p.value_limit;

    std::vector<uint8_t> node_mask(static_cast<size_t>(M), 0);
    std::unordered_set<i64> drop_target_vals;
    int cluster_t_cnt = 0;
    for (int u : cluster_nodes) {
        if (u < ag.NT) ++cluster_t_cnt;
        if (drop_only_wtri_children) {
            int ei = plan.chosen_in_edge[static_cast<size_t>(u)];
            if (u < ag.NT && ei >= 0 && ag.edges[static_cast<size_t>(ei)].kind == AE_WTRI) {
                node_mask[static_cast<size_t>(u)] = 1;
                drop_target_vals.insert(ag.nodes[static_cast<size_t>(u)].val);
            }
        } else {
            node_mask[static_cast<size_t>(u)] = 1;
            if (u < ag.NT) drop_target_vals.insert(ag.nodes[static_cast<size_t>(u)].val);
        }
    }
    if (drop_only_wtri_children) {
        if (drop_target_vals.empty()) return {};
    } else {
        if (drop_target_vals.size() < 2) return {};
    }
    (void)cluster_t_cnt;

    // Identify incumbent DAG nodes for dropped targets and surgically drop ONLY their exclusive cones!
    std::vector<int> drop_nodes;
    for (int k = 0; k < inc_info.NT; ++k) {
        if (drop_target_vals.count(inc_info.targets[static_cast<size_t>(k)]) &&
            inc_info.tnode[static_cast<size_t>(k)] >= n_sv) {
            drop_nodes.push_back(inc_info.tnode[static_cast<size_t>(k)]);
        }
    }
    if (drop_nodes.empty()) return {};

    std::vector<DagNode> d_base;
    std::vector<i64> missing_vals;
    drop_nodes_and_prune(inc_dag, inc_info, drop_nodes, d_base, missing_vals);
    if (missing_vals.empty()) return {};

    // Ensure any downstream target dropped by drop_nodes_and_prune is also included in node_mask
    for (i64 mv : missing_vals) {
        auto it = ag.val_to_node.find(mv);
        if (it != ag.val_to_node.end() && it->second >= 0 && it->second < M) {
            node_mask[static_cast<size_t>(it->second)] = 1;
        }
    }

    // Inject missing cheap recurring {q, |r|} & G_diff atoms for C_arbor into D_base (capped at <= 20 ops)
    auto atoms = harvest_arbor_edge_atoms(p, ag, plan, &node_mask, ctx.fcache);
    ctx.ws_main.build_from_dag(p, d_base);
    int injected_ops = 0;
    for (const auto& at : atoms) {
        if (injected_ops >= 20 || std::chrono::steady_clock::now() >= deadline) break;
        if (at.freq < 2 && at.val > 4096) continue;
        if (ctx.ws_main.has_v(at.val)) continue;
        int atom_cap = (at.freq >= 4) ? 6 : 4;
        auto st = synth_edge_atom_fast(at.val, ctx.ws_main, nullptr, nullptr, boot, vl, ctx.fcache, opts, deadline);
        if (!st.empty() && static_cast<int>(st.size()) <= atom_cap &&
            injected_ops + static_cast<int>(st.size()) <= 20) {
            if (append_repair_to_dag(d_base, st, vl)) {
                injected_ops += static_cast<int>(st.size());
                for (const auto& s : st) ctx.ws_main.add_value_incremental(s.val, 2, 0);
            }
        }
    }

    const auto now_tp = std::chrono::steady_clock::now();
    const double rem_s = std::max(0.0, std::chrono::duration<double>(deadline - now_tp).count());
    const auto build_dl = now_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                       std::chrono::duration<double>(rem_s * 0.72));

    auto d_rebuilt = execute_arbor_cascade(
        p, std::move(d_base), ag, plan, &node_mask, ts, boot, ctx, opts, abort_ops_cap, build_dl);
    if (d_rebuilt.empty()) return {};

    auto pr = prune_and_dedup_dag(p, d_rebuilt);
    if (pr.empty()) return {};
    if (std::chrono::steady_clock::now() < deadline) {
        auto pol = fast_polish_dag_for_basin(p, pr, ctx, opts, deadline);
        if (!pol.empty() && pol.size() <= pr.size()) return pol;
    }
    return pr;
}

// Mode 2B: Reverse-Order Hybrid — build C_arbor FIRST from B_arbor_cluster, then replay
// non-arbor targets in incumbent topological order via Donor-Recipe inheritance + search_hybrid_full!
static std::vector<DagNode> run_mode2_arbor_hybrid(
    const Puzzle& p,
    const std::vector<DagNode>& inc_dag,
    const DagInfo& inc_info,
    const ArborGraph& ag,
    const ArborPlan& plan,
    const std::vector<int>& cluster_nodes,
    const TargetStructure& ts,
    const BootstrapCatalog& boot,
    ThreadContext& ctx,
    const ArborOpts& opts,
    int cur_best_len,
    int abort_ops_cap,
    std::chrono::steady_clock::time_point deadline) {

    const int n_sv = static_cast<int>(p.starting_values.size());
    const int M = static_cast<int>(ag.nodes.size());
    const i64 vl = p.value_limit;

    std::vector<uint8_t> node_mask(static_cast<size_t>(M), 0);
    std::unordered_set<i64> cluster_target_vals;
    for (int u : cluster_nodes) {
        node_mask[static_cast<size_t>(u)] = 1;
        if (u < ag.NT) cluster_target_vals.insert(ag.nodes[static_cast<size_t>(u)].val);
    }
    if (cluster_target_vals.size() < 2 || static_cast<int>(cluster_target_vals.size()) >= inc_info.NT) {
        return {};
    }

    const auto now_tp = std::chrono::steady_clock::now();
    const double rem_s = std::max(0.0, std::chrono::duration<double>(deadline - now_tp).count());
    const auto skel_dl = now_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                      std::chrono::duration<double>(rem_s * 0.14));
    const auto clus_dl = now_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                      std::chrono::duration<double>(rem_s * 0.45));
    const auto rep_dl = now_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                     std::chrono::duration<double>(rem_s * 0.78));

    auto d_skel = build_arbor_residual_skeleton(
        p, ag, plan, &node_mask, boot, ctx.ws_sub, ctx.fcache, cur_best_len, opts, skel_dl);
    auto d_cur = execute_arbor_cascade(
        p, std::move(d_skel), ag, plan, &node_mask, ts, boot, ctx, opts, abort_ops_cap, clus_dl);
    if (d_cur.empty()) return {};

    // Build Donor Recipe Map (1..3 op sub-chains) from incumbent DAG
    struct DonorChain {
        std::vector<i64> leaves;
        std::vector<RepairStep> steps;
    };
    std::unordered_map<i64, std::vector<DonorChain>> donor_map;
    donor_map.reserve(512);
    {
        auto add_donor = [&](int root_u, const std::vector<int>& sub_nodes) {
            if (sub_nodes.empty() || sub_nodes.size() > 3) return;
            std::vector<int> ord = sub_nodes;
            std::sort(ord.begin(), ord.end());
            ord.erase(std::unique(ord.begin(), ord.end()), ord.end());
            if (ord.empty() || ord.back() != root_u || ord.size() > 3) return;
            DonorChain dc;
            dc.steps.reserve(ord.size());
            std::unordered_set<int> internal_set(ord.begin(), ord.end());
            std::unordered_set<i64> leaf_seen;
            for (int nu : ord) {
                if (nu < n_sv) return;
                int p1 = inc_dag[static_cast<size_t>(nu)].p1, p2 = inc_dag[static_cast<size_t>(nu)].p2;
                i64 v1 = static_cast<i64>(inc_dag[static_cast<size_t>(p1)].val);
                i64 v2 = static_cast<i64>(inc_dag[static_cast<size_t>(p2)].val);
                if (!internal_set.count(p1) && leaf_seen.insert(v1).second) dc.leaves.push_back(v1);
                if (!internal_set.count(p2) && leaf_seen.insert(v2).second) dc.leaves.push_back(v2);
                dc.steps.push_back(RepairStep{static_cast<i64>(inc_dag[static_cast<size_t>(nu)].val),
                                              v1, v2, inc_dag[static_cast<size_t>(nu)].op});
            }
            if (dc.leaves.size() > 4) return;
            auto& vec = donor_map[static_cast<i64>(inc_dag[static_cast<size_t>(root_u)].val)];
            if (vec.size() < 6) vec.push_back(std::move(dc));
        };
        for (int u = n_sv; u < inc_info.N; ++u) {
            add_donor(u, {u});
            int p1 = inc_dag[static_cast<size_t>(u)].p1, p2 = inc_dag[static_cast<size_t>(u)].p2;
            if (p1 >= n_sv) add_donor(u, {p1, u});
            if (p2 >= n_sv && p2 != p1) add_donor(u, {p2, u});
            if (p1 >= n_sv && p2 >= n_sv && p2 != p1) add_donor(u, {p1, p2, u});
        }
        for (auto& [k, vec] : donor_map) {
            std::sort(vec.begin(), vec.end(), [](const DonorChain& a, const DonorChain& b) {
                return a.steps.size() < b.steps.size();
            });
        }
    }

    std::unordered_set<u64> cur_vals;
    cur_vals.reserve(512);
    for (const auto& dn : d_cur) cur_vals.insert(dn.val);

    ctx.ws_main.build_from_dag(p, d_cur);
    ctx.r2_fast.reset(vl, static_cast<size_t>(opts.r2_fast_cap));
    sync_r2_fast_incremental(ctx.ws_main, ctx.r2_fast);

    std::unordered_set<i64> smooth_set;
    for (size_t i = 0; i < ts.targets.size(); ++i) if (ts.is_smooth[i]) smooth_set.insert(ts.targets[i]);

    std::vector<int> rem_t;
    for (int k = 0; k < inc_info.NT; ++k) {
        if (!cur_vals.count(static_cast<u64>(inc_info.targets[static_cast<size_t>(k)]))) rem_t.push_back(k);
    }
    std::sort(rem_t.begin(), rem_t.end(), [&](int a, int b) {
        return inc_info.tnode[static_cast<size_t>(a)] < inc_info.tnode[static_cast<size_t>(b)];
    });

    auto lookup_donor = [&](i64 val) -> std::vector<RepairStep> {
        auto it = donor_map.find(val);
        if (it == donor_map.end()) return {};
        for (const auto& dc : it->second) {
            bool ok = true;
            for (i64 lv : dc.leaves) if (!ctx.ws_main.has_v(lv)) { ok = false; break; }
            if (ok) {
                std::vector<RepairStep> cl;
                if (finalize_and_verify_chain(ctx.ws_main, val, vl, dc.steps, cl) < INF_INT) return cl;
            }
        }
        return {};
    };

    auto extract_old_inherit = [&](int root_u, int max_steps) -> std::vector<RepairStep> {
        std::vector<RepairStep> out;
        if (root_u < n_sv || root_u >= inc_info.N || cur_vals.count(inc_dag[static_cast<size_t>(root_u)].val)) return out;
        std::vector<int> post_nodes;
        std::vector<uint8_t> vis(static_cast<size_t>(inc_info.N), 0);
        bool ok = true;
        std::function<void(int)> dfs = [&](int u) {
            if (!ok || u < n_sv || cur_vals.count(inc_dag[static_cast<size_t>(u)].val) || vis[static_cast<size_t>(u)]) return;
            vis[static_cast<size_t>(u)] = 1;
            if (static_cast<int>(post_nodes.size()) > max_steps) { ok = false; return; }
            dfs(inc_dag[static_cast<size_t>(u)].p1);
            dfs(inc_dag[static_cast<size_t>(u)].p2);
            post_nodes.push_back(u);
            if (static_cast<int>(post_nodes.size()) > max_steps) ok = false;
        };
        dfs(root_u);
        if (!ok || post_nodes.empty()) return {};
        out.reserve(post_nodes.size());
        for (int u : post_nodes) {
            out.push_back(RepairStep{static_cast<i64>(inc_dag[static_cast<size_t>(u)].val),
                                     static_cast<i64>(inc_dag[static_cast<size_t>(inc_dag[static_cast<size_t>(u)].p1)].val),
                                     static_cast<i64>(inc_dag[static_cast<size_t>(inc_dag[static_cast<size_t>(u)].p2)].val),
                                     inc_dag[static_cast<size_t>(u)].op});
        }
        return out;
    };

    static std::atomic<u64> g_hyb_snap_ver{80000000ULL};
    const R2SmallSnap* snap_ptr = nullptr;
    if (opts.enable_r2_small && opts.r2_small_cap > 0 && std::chrono::steady_clock::now() < rep_dl) {
        const u64 sv = g_hyb_snap_ver.fetch_add(1ULL, std::memory_order_relaxed);
        build_r2_small_snap_from_ws(ctx.ws_main, vl, sv, std::min(opts.r2_small_cap, 400000), ctx.r2_snap);
        if (ctx.r2_snap.valid) snap_ptr = &ctx.r2_snap;
    }

    for (size_t idx = 0; idx < rem_t.size(); ++idx) {
        if (std::chrono::steady_clock::now() >= rep_dl) return {};
        if (static_cast<int>(d_cur.size()) - n_sv > abort_ops_cap) return {};
        int tidx = rem_t[idx];
        i64 T = inc_info.targets[static_cast<size_t>(tidx)];
        if (cur_vals.count(static_cast<u64>(T))) continue;

        std::vector<RepairStep> chosen = lookup_donor(T);
        if (chosen.empty() || chosen.size() > 2) {
            auto inh = extract_old_inherit(inc_info.tnode[static_cast<size_t>(tidx)], 10);
            if (!inh.empty() && (chosen.empty() || inh.size() < chosen.size())) chosen = std::move(inh);
        }
        int search_bgt = chosen.empty() ? 12 : (static_cast<int>(chosen.size()) - 1);
        if (search_bgt >= 1) {
            auto tg_dl = std::min(rep_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(16));
            auto st = derive_target_fast_combined(T, smooth_set.count(T) != 0, ctx.ws_main, &ctx.r2_fast,
                                                  boot, vl, ctx.fcache, opts, search_bgt, tg_dl, &ts);
            if (!st.empty() && (chosen.empty() || st.size() < chosen.size())) chosen = std::move(st);
            if ((chosen.empty() || chosen.size() > 5) && std::chrono::steady_clock::now() < rep_dl) {
                int fbgt = chosen.empty() ? 11 : (static_cast<int>(chosen.size()) - 1);
                auto full_dl = std::min(rep_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(22));
                auto rf = search_hybrid_full(T, ctx.ws_main, snap_ptr, vl, fbgt, ctx.fcache, opts, full_dl, false);
                if (rf.found && (chosen.empty() || rf.steps.size() < chosen.size())) chosen = std::move(rf.steps);
            }
        }
        if (chosen.empty()) {
            std::vector<RepairStep> fb, cl;
            if (build_small_or_horner_chain(T, ctx.ws_main, boot, vl, fb) &&
                finalize_and_verify_chain(ctx.ws_main, T, vl, fb, cl) < INF_INT) {
                chosen = std::move(cl);
            } else {
                return {};
            }
        }
        if (!append_repair_to_dag(d_cur, chosen, vl)) return {};
        for (const auto& s : chosen) {
            cur_vals.insert(static_cast<u64>(s.val));
            ctx.ws_main.add_value_incremental(s.val, 2, 0);
        }
        sync_r2_fast_incremental(ctx.ws_main, ctx.r2_fast);
    }

    auto pr = prune_and_dedup_dag(p, d_cur);
    if (pr.empty()) return {};
    if (std::chrono::steady_clock::now() < deadline) {
        auto pol = fast_polish_dag_for_basin(p, pr, ctx, opts, deadline);
        if (!pol.empty() && pol.size() <= pr.size()) return pol;
    }
    return pr;
}

// ============================================================================
// 11. Top-Level Orchestrator: optimize_arbor (Mode 1 -> Mode 2 -> Mode 3)
// ============================================================================

static OptOutcome optimize_arbor(const Puzzle& p, const ArborOpts& opts, ThreadContext& ctx) {
    OptOutcome res;
    res.program = p.input_program;
    res.old_len = static_cast<int>(p.input_program.size());
    res.new_len = res.old_len;

    const double tpp = (opts.time_per_puzzle > 0.0) ? opts.time_per_puzzle : 18.0;
    const auto start_tp = std::chrono::steady_clock::now();
    const auto hard_deadline =
        start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                       std::chrono::duration<double>(std::max(0.05, tpp)));

    if (!verify_program_exact(p, p.input_program)) return res;

    const u64 p_seed = splitmix64(opts.seed ^ hash_puzzle_u64(p) ^ 0x9E3779B97F4A7C15ULL);
    FastRng rng(p_seed);

    ctx.fcache.clear();
    ctx.r2_snap.invalidate();

    std::vector<Instr> P_best = p.input_program;
    int best_len = static_cast<int>(P_best.size());
    std::string best_source_tag = "none";
    BasinArchiveCollector archive_collector;

    auto try_commit_global = [&](const std::vector<DagNode>& raw_dag, const std::string& tag) -> bool {
        if (raw_dag.empty()) return false;
        auto pr = prune_and_dedup_dag(p, raw_dag);
        if (pr.empty()) return false;
        auto rw = algebraic_rewrite_dag(p, pr);
        if (!rw.empty() && rw.size() < pr.size()) pr = std::move(rw);
        const int n_sv = static_cast<int>(p.starting_values.size());
        const int dag_ops = static_cast<int>(pr.size()) - n_sv;
        const int max_arch_slack = (best_len >= BasinArchiveCollector::TIER2_MIN_BEST_LEN)
                                       ? BasinArchiveCollector::TIER2_OPS_SLACK
                                       : BasinArchiveCollector::TIER1_OPS_SLACK;
        if (dag_ops > best_len + max_arch_slack + 2) return false;

        int remat_lim = (dag_ops < best_len) ? (best_len - 1) : (best_len + max_arch_slack);
        auto sr = schedule_dag_to_48_remat(p, pr, rng.next(), remat_lim, opts.enable_remat, true);
        if (sr.valid && verify_program_exact(p, sr.program)) {
            int new_len = static_cast<int>(sr.program.size());
            if (new_len < best_len) {
                archive_collector.submit_program(p, P_best, best_source_tag == "none" ? "polish" : best_source_tag, new_len);
                P_best = std::move(sr.program);
                best_len = new_len;
                best_source_tag = tag;
                if (sr.remat_clones > 0) ++res.remat_wins;
                if (tag == "arbor_fresh") ++res.arbor_fresh_wins;
                else if (tag == "arbor_inject") ++res.arbor_inject_wins;
                else if (tag == "arbor_hybrid") ++res.arbor_hybrid_wins;
                else ++res.polish_wins;
                return true;
            }
            if (new_len <= best_len + max_arch_slack + 2) {
                archive_collector.submit_program(p, sr.program, tag, best_len);
            }
        }
        return false;
    };

    // Initial CSE/DCE + Algebraic Rewrite on input program
    {
        auto csed = post_cse_dce_program(p, P_best);
        if (static_cast<int>(csed.size()) < best_len && verify_program_exact(p, csed)) {
            P_best = std::move(csed);
            best_len = static_cast<int>(P_best.size());
            best_source_tag = "polish";
            ++res.polish_wins;
        }
    }

    std::vector<DagNode> D_inc = lift_program_to_dag(p, P_best, true);
    if (D_inc.empty()) {
        res.program = std::move(P_best); res.new_len = best_len; res.arbor_win = best_source_tag;
        return res;
    }

    try_commit_global(D_inc, "polish");
    D_inc = lift_program_to_dag(p, P_best, true);
    if (D_inc.empty()) {
        res.program = std::move(P_best); res.new_len = best_len; res.arbor_win = best_source_tag;
        return res;
    }

    if (best_len <= 25 && !opts.no_skip_tiny) {
        res.program = std::move(P_best); res.new_len = best_len; res.arbor_win = best_source_tag;
        return res;
    }

    const int n_sv = static_cast<int>(p.starting_values.size());
    const BootstrapCatalog boot = bootstrap_small_constants(p);
    const TargetStructure ts = analyze_target_structure(p, boot, ctx.ws_sub, ctx.fcache);
    const DagInfo inc_info = analyze_dag(p, D_inc);
    const ArborGraph ag = build_target_arbor_graph(p, boot, ctx.ws_sub, ctx.fcache, opts, best_len);
    const auto plans = select_arbor_plans(p, ag, boot, rng);

    DiverseBasinPool mode1_pool;
    DiverseBasinPool mode2_pool;

    if (!plans.empty()) {
        const auto m1_dl = start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                          std::chrono::duration<double>(tpp * 0.36));
        const auto m2_dl = start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                          std::chrono::duration<double>(tpp * 0.68));

        // --------------------------------------------------------------------
        // Mode 1: Full Arborescence Basin Synthesis (up to 4 highest-priority diverse plans)
        // --------------------------------------------------------------------
        if (opts.enable_mode1 && std::chrono::steady_clock::now() < m1_dl) {
            // Prioritize up to 4 plans (Plan_Full, Plan_WTRI if present, Plan_CF_MultiHop, Plan_Tight, then rest)
            // so 30-target cascades always have ample budget and never time out!
            std::vector<size_t> m1_order;
            const char* pref_names[6] = {"Plan_Full", "Plan_WTRI", "Plan_CF_MultiHop", "Plan_Tight", "Plan_RAT_GCD", "Plan_Seeded"};
            for (const char* pn : pref_names) {
                for (size_t pi = 0; pi < plans.size(); ++pi) {
                    if (plans[pi].name == pn) m1_order.push_back(pi);
                }
            }
            const size_t max_m1_plans = (tpp >= 10.0) ? std::min<size_t>(m1_order.size(), 5) : std::min<size_t>(m1_order.size(), 4);
            m1_order.resize(max_m1_plans);

            for (size_t oi = 0; oi < m1_order.size() && std::chrono::steady_clock::now() < m1_dl; ++oi) {
                const size_t pi = m1_order[oi];
                const auto now_p = std::chrono::steady_clock::now();
                const double rem_m1 = std::max(0.0, std::chrono::duration<double>(m1_dl - now_p).count());
                const auto plan_dl = (oi + 1 == m1_order.size())
                                         ? m1_dl
                                         : std::min(m1_dl, now_p + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                                                       std::chrono::duration<double>(rem_m1 / static_cast<double>(m1_order.size() - oi))));
                const double p_rem = std::max(0.0, std::chrono::duration<double>(plan_dl - now_p).count());
                const auto skel_dl = now_p + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                                 std::chrono::duration<double>(p_rem * 0.14));
                const auto casc_dl = now_p + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                                 std::chrono::duration<double>(p_rem * 0.78));

                auto b_arbor = build_arbor_residual_skeleton(
                    p, ag, plans[pi], nullptr, boot, ctx.ws_sub, ctx.fcache, best_len, opts, skel_dl);
                auto d_raw = execute_arbor_cascade(
                    p, std::move(b_arbor), ag, plans[pi], nullptr, ts, boot, ctx, opts, best_len + 44, casc_dl);
                if (d_raw.empty()) continue;

                auto d_pr = prune_and_dedup_dag(p, d_raw);
                if (d_pr.empty()) continue;
                if (std::chrono::steady_clock::now() < plan_dl) {
                    auto d_pol = fast_polish_dag_for_basin(p, d_pr, ctx, opts, plan_dl);
                    if (!d_pol.empty() && d_pol.size() <= d_pr.size()) d_pr = std::move(d_pol);
                }
                try_commit_global(d_pr, "arbor_fresh");
                mode1_pool.try_add(p, d_pr, plans[pi].plan_id, "arbor_fresh");

                // For compact RAT plans (e.g. peeled hidden ancestor H covering a small target set),
                // also test pure starting-values cascade (zero B_arbor pre-bloat) — AND if H is not
                // already divisible by max(starting_values) >= 7 and has non-zero residuals, also test
                // the nearest max_sv-divisible shift H' = H + d (|d| <= 6) which often unlocks a
                // 2-4 op shorter factor-guided chain for H'!
                if (plans[pi].num_active_virtuals >= 1 && ag.NT <= 8 && pi == 0 &&
                    std::chrono::steady_clock::now() < plan_dl) {
                    auto run_sv_rat_variant = [&](const ArborGraph& ag_use, const ArborPlan& pl_use, int pool_id, bool comp_root) {
                        if (std::chrono::steady_clock::now() >= plan_dl) return;
                        std::vector<DagNode> sv_init;
                        sv_init.reserve(p.starting_values.size());
                        for (i64 s : p.starting_values) sv_init.push_back(DagNode{static_cast<u64>(s), 0, 0, OP_INPUT});
                        auto d_sv = execute_arbor_cascade(
                            p, std::move(sv_init), ag_use, pl_use, nullptr, ts, boot, ctx, opts, best_len + 44, plan_dl, comp_root);
                        if (d_sv.empty()) return;
                        auto d_sv_pr = prune_and_dedup_dag(p, d_sv);
                        if (d_sv_pr.empty()) return;
                        if (std::chrono::steady_clock::now() < plan_dl) {
                            auto d_sv_pol = fast_polish_dag_for_basin(p, d_sv_pr, ctx, opts, plan_dl);
                            if (!d_sv_pol.empty() && d_sv_pol.size() <= d_sv_pr.size()) d_sv_pr = std::move(d_sv_pol);
                        }
                        try_commit_global(d_sv_pr, "arbor_fresh");
                        mode1_pool.try_add(p, d_sv_pr, pool_id, "arbor_fresh");
                    };
                    run_sv_rat_variant(ag, plans[pi], plans[pi].plan_id + 100, false);

                    i64 max_sv = 0;
                    for (i64 s : p.starting_values) max_sv = std::max(max_sv, s);
                    if (max_sv >= 7 && std::chrono::steady_clock::now() < plan_dl) {
                        int root_h = -1;
                        for (int v = ag.NT; v < static_cast<int>(ag.nodes.size()); ++v) {
                            if (plans[pi].active_node[static_cast<size_t>(v)] &&
                                ag.nodes[static_cast<size_t>(v)].virt_kind == 1) {
                                root_h = v;
                                break;
                            }
                        }
                        if (root_h >= 0) {
                            i64 H0 = ag.nodes[static_cast<size_t>(root_h)].val;
                            if (H0 > max_sv && (H0 % max_sv) != 0) {
                                i64 rem_s = H0 % max_sv;
                                i64 d_dn = -rem_s;
                                i64 d_up = max_sv - rem_s;
                                i64 d_best = (std::abs(d_dn) <= std::abs(d_up)) ? d_dn : d_up;
                                i64 H1 = H0 + d_best;
                                if (std::abs(d_best) <= 6 && H1 >= 2 && !ag.val_to_node.count(H1)) {
                                    ArborGraph ag_snap = ag;
                                    ag_snap.nodes[static_cast<size_t>(root_h)].val = H1;
                                    bool ok_snap = true;
                                    std::unordered_set<i64> sv_s(p.starting_values.begin(), p.starting_values.end());
                                    for (int ei : ag_snap.out_edges[static_cast<size_t>(root_h)]) {
                                        auto& e = ag_snap.edges[static_cast<size_t>(ei)];
                                        if (e.kind != AE_RAT || e.u != root_h) continue;
                                        i64 tv = ag_snap.nodes[static_cast<size_t>(e.to)].val;
                                        if (static_cast<i128>(e.q) * H1 > static_cast<i128>(p.value_limit)) {
                                            ok_snap = false;
                                            break;
                                        }
                                        i128 r_new = static_cast<i128>(tv) - static_cast<i128>(e.q) * H1;
                                        if (r_new < -(1LL << 20) || r_new > (1LL << 20)) {
                                            ok_snap = false;
                                            break;
                                        }
                                        e.r = static_cast<i64>(r_new);
                                        score_arbor_edge(e, H1, p.value_limit, sv_s, boot);
                                    }
                                    if (ok_snap) {
                                        run_sv_rat_variant(ag_snap, plans[pi], plans[pi].plan_id + 101, true);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Mode 2: Multi-Cluster Surgical Injection & Reverse-Order Hybrid
        // Tests 4 targeted surgical masks: Mask_WTRI_Cluster (+ WTRI children-only strike),
        // Mask_TopAncestor, Mask_Top2Clusters, Mask_AllArbor!
        // --------------------------------------------------------------------
        if (opts.enable_mode2 && std::chrono::steady_clock::now() < m2_dl) {
            struct ClusterJob {
                size_t plan_idx = 0;
                std::vector<int> nodes;
                int n_targets = 0;
                bool wtri_children_only = false;
            };
            std::vector<ClusterJob> cjobs;
            std::unordered_set<u64> seen_c_masks;

            auto add_cjob = [&](size_t pidx, const std::vector<int>& nds, bool children_only = false) {
                if (cjobs.size() >= 5) return;
                int nt_in = 0;
                u64 h = children_only ? 0x9e3779b97f4a7c15ULL : 0x517cc1b727220a95ULL;
                std::vector<int> s_nds = nds;
                std::sort(s_nds.begin(), s_nds.end());
                s_nds.erase(std::unique(s_nds.begin(), s_nds.end()), s_nds.end());
                for (int u : s_nds) {
                    if (u < ag.NT) ++nt_in;
                    h = splitmix64(h ^ static_cast<u64>(u + 131));
                }
                if (children_only) {
                    if (nt_in < 1 || nt_in >= ag.NT) return;
                } else {
                    if (nt_in < 2 || nt_in >= ag.NT) return;
                }
                if (seen_c_masks.insert(h).second) {
                    cjobs.push_back(ClusterJob{pidx, std::move(s_nds), nt_in, children_only});
                }
            };

            // Mask 0: Mask_WTRI_Cluster (connected component of AE_WTRI edges + parents, 3..14 targets)
            // plus ultra-surgical W-TRI children-only strike (drops ONLY AE_WTRI targets, keeping polished parents!)
            if (ag.num_wtri > 0) {
                std::vector<size_t> wtri_order;
                for (size_t pi = 0; pi < plans.size(); ++pi) {
                    if (plans[pi].name == "Plan_WTRI") wtri_order.push_back(pi);
                }
                for (size_t pi = 0; pi < plans.size(); ++pi) {
                    if (plans[pi].name != "Plan_WTRI") wtri_order.push_back(pi);
                }
                for (size_t pidx : wtri_order) {
                    auto w_mask = extract_wtri_cluster_mask(ag, plans[pidx]);
                    if (!w_mask.empty()) {
                        add_cjob(pidx, w_mask, true);   // surgical W-TRI children-only strike first!
                        add_cjob(pidx, w_mask, false);  // full Mask_WTRI_Cluster (parents + children)
                        break;
                    }
                    // Also handle case where W-TRI covers all NT targets or only 1..2 targets via children-only strike
                    std::vector<int> w_children;
                    for (int t = 0; t < ag.NT; ++t) {
                        int ei = plans[pidx].chosen_in_edge[static_cast<size_t>(t)];
                        if (ei >= 0 && ag.edges[static_cast<size_t>(ei)].kind == AE_WTRI) w_children.push_back(t);
                    }
                    if (!w_children.empty() && static_cast<int>(w_children.size()) < ag.NT) {
                        add_cjob(pidx, w_children, true);
                        break;
                    }
                }
            }

            // Mask 1: Mask_TopAncestor (single highest-coverage peeled CF-RAT / 2-layer / Diff-GCD tree)
            // Prioritize Plan_CF_MultiHop first, then remaining plans!
            std::vector<size_t> plan_order;
            for (size_t pi = 0; pi < plans.size(); ++pi) {
                if (plans[pi].name == "Plan_CF_MultiHop") plan_order.push_back(pi);
            }
            for (size_t pi = 0; pi < plans.size(); ++pi) {
                if (plans[pi].name != "Plan_CF_MultiHop") plan_order.push_back(pi);
            }
            for (size_t pidx : plan_order) {
                auto top_anc = extract_top_ancestor_mask(ag, plans[pidx]);
                if (!top_anc.empty()) {
                    add_cjob(pidx, top_anc, false);
                    break;
                }
            }

            // Mask 2 (Mask_Top2Clusters) & Mask 3 (Mask_AllArbor) across top diverse plans
            for (size_t pidx : plan_order) {
                if (cjobs.size() >= 4) break;
                auto comps = extract_arbor_components(ag, plans[pidx]);
                if (comps.empty()) continue;

                // Mask_Top2Clusters: union of top 2 connected algebraic clusters
                std::vector<int> top2 = comps[0];
                if (comps.size() >= 2) top2.insert(top2.end(), comps[1].begin(), comps[1].end());
                add_cjob(pidx, top2, false);

                // Mask_AllArbor: union of all algebraic components |CC| >= 2
                std::vector<int> all_cc;
                for (const auto& cc : comps) all_cc.insert(all_cc.end(), cc.begin(), cc.end());
                add_cjob(pidx, all_cc, false);

                // Fallback top single component if Mask_TopAncestor wasn't triggered (e.g. pure ADD/MUL mixed puzzle)
                if (cjobs.size() < 4) add_cjob(pidx, comps[0], false);
            }

            // Refresh D_inc / inc_info if Mode 1 already improved P_best
            std::vector<DagNode> d_ref = lift_program_to_dag(p, P_best, true);
            if (d_ref.empty()) d_ref = D_inc;
            DagInfo ref_info = analyze_dag(p, d_ref);

            const size_t total_m2_steps = cjobs.size() + (cjobs.empty() ? 0 : 1);
            for (size_t ci = 0; ci < cjobs.size() && std::chrono::steady_clock::now() < m2_dl; ++ci) {
                const auto now_c = std::chrono::steady_clock::now();
                const double rem_m2 = std::max(0.0, std::chrono::duration<double>(m2_dl - now_c).count());
                const auto job_dl = std::min(
                    m2_dl,
                    now_c + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                std::chrono::duration<double>(rem_m2 / static_cast<double>(total_m2_steps - ci))));
                auto d_inj = run_mode2_arbor_inject(
                    p, d_ref, ref_info, ag, plans[cjobs[ci].plan_idx], cjobs[ci].nodes,
                    ts, boot, ctx, opts, best_len + 36, job_dl, cjobs[ci].wtri_children_only);
                if (!d_inj.empty()) {
                    try_commit_global(d_inj, "arbor_inject");
                    mode2_pool.try_add(p, d_inj, 10 + static_cast<int>(ci), "arbor_inject");
                }
            }

            // Mode 2B: Reverse-Order Hybrid on highest-coverage full-cluster job
            if (!cjobs.empty() && std::chrono::steady_clock::now() < m2_dl) {
                int hyb_ci = -1;
                for (size_t ci = 0; ci < cjobs.size(); ++ci) {
                    if (cjobs[ci].wtri_children_only) continue;
                    if (hyb_ci < 0 || cjobs[ci].n_targets > cjobs[static_cast<size_t>(hyb_ci)].n_targets) {
                        hyb_ci = static_cast<int>(ci);
                    }
                }
                if (hyb_ci >= 0) {
                    auto d_hyb = run_mode2_arbor_hybrid(
                        p, d_ref, ref_info, ag, plans[cjobs[static_cast<size_t>(hyb_ci)].plan_idx],
                        cjobs[static_cast<size_t>(hyb_ci)].nodes,
                        ts, boot, ctx, opts, best_len, best_len + 40, m2_dl);
                    if (!d_hyb.empty()) {
                        try_commit_global(d_hyb, "arbor_hybrid");
                        mode2_pool.try_add(p, d_hyb, 50, "arbor_hybrid");
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Mode 3: Full Polish & Tier-1/Tier-2 Multi-Basin Export (top <= 3 basins)
    // ------------------------------------------------------------------------
    if (opts.enable_polish && std::chrono::steady_clock::now() < hard_deadline) {
        struct PolishJob {
            std::vector<DagNode> dag;
            std::string tag;
            double weight = 1.0;
            std::vector<u64> ivals;
        };
        std::vector<PolishJob> jobs;

        auto maybe_queue = [&](const std::vector<DagNode>& dag, const std::string& tag, double w) {
            if (dag.empty() || jobs.size() >= 3) return;
            int ops = static_cast<int>(dag.size()) - n_sv;
            if (tag != "polish" && ops > best_len + 36) return;
            auto iv = extract_sorted_internal_vals(dag, n_sv);
            for (const auto& ex : jobs) {
                if (jaccard_diff_sorted(iv, ex.ivals) < 0.12) return;
            }
            jobs.push_back(PolishJob{dag, tag, w, std::move(iv)});
        };

        if (!mode1_pool.entries.empty()) {
            const auto& b1 = mode1_pool.entries[0];
            double w1 = (b1.dag_ops <= best_len + 6) ? 2.4 : 1.5;
            maybe_queue(b1.dag, b1.source_tag, w1);
        }
        if (!mode2_pool.entries.empty()) {
            const auto& b2 = mode2_pool.entries[0];
            double w2 = (b2.dag_ops <= best_len + 6) ? 2.4 : 1.5;
            maybe_queue(b2.dag, b2.source_tag, w2);
        }
        // Always queue incumbent (or current best DAG)
        std::vector<DagNode> d_pol_inc = lift_program_to_dag(p, P_best, true);
        if (d_pol_inc.empty()) d_pol_inc = D_inc;
        maybe_queue(d_pol_inc, (best_source_tag == "none") ? "polish" : best_source_tag, jobs.empty() ? 3.0 : 1.4);

        if (opts.debug_stats) {
            int m1_min = mode1_pool.entries.empty() ? -1 : mode1_pool.entries[0].dag_ops;
            int m2_min = mode2_pool.entries.empty() ? -1 : mode2_pool.entries[0].dag_ops;
            int p0_cov = plans.empty() ? 0 : plans[0].num_covered_targets;
            int p0_virt = plans.empty() ? 0 : plans[0].num_active_virtuals;
            std::cerr << "  [" << p.id << "] inc=" << res.old_len
                      << " ag_edges=" << ag.edges.size() << " p0_cov=" << p0_cov << "/" << ag.NT
                      << " virt=" << p0_virt << " l1_rat=" << ag.num_l1_rat
                      << " l2_grand=" << ag.num_l2_grand << " diff_gcd=" << ag.num_diff_gcd
                      << " wtri=" << ag.num_wtri << "(div=" << ag.num_wtri_div << ",lll=" << ag.num_wtri_lll << ")"
                      << " m1=" << m1_min << " m2=" << m2_min
                      << " best_pre_p3=" << best_len << " jobs=" << jobs.size() << "\n";
        }

        for (size_t ji = 0; ji < jobs.size() && std::chrono::steady_clock::now() < hard_deadline; ++ji) {
            double rem_w = 0.0;
            for (size_t k = ji; k < jobs.size(); ++k) rem_w += jobs[k].weight;
            const auto now_j = std::chrono::steady_clock::now();
            const double rem_t = std::max(0.0, std::chrono::duration<double>(hard_deadline - now_j).count());
            auto j_dl = (ji + 1 == jobs.size())
                            ? hard_deadline
                            : std::min(hard_deadline,
                                       now_j + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                                   std::chrono::duration<double>(rem_t * (jobs[ji].weight / std::max(1e-6, rem_w)))));
            polish_basin_full(p, std::move(jobs[ji].dag), jobs[ji].tag, opts, ctx, rng,
                              j_dl, P_best, best_len, best_source_tag, res, archive_collector);
        }
    }

    if (!verify_program_exact(p, P_best) || static_cast<int>(P_best.size()) > res.old_len) {
        P_best = p.input_program;
        best_source_tag = "none";
    }
    res.archived_basins = archive_collector.finalize(p, P_best);
    res.program = std::move(P_best);
    res.new_len = static_cast<int>(res.program.size());
    res.arbor_win = (res.new_len < res.old_len) ? best_source_tag : "none";
    return res;
}

// ============================================================================
// 13. Minimal Strict JSONL Parser, Serializer & OpenMP Entrypoint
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
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') v = v * 10ULL + static_cast<u64>(s[pos++] - '0');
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
    ++pos; out.clear(); skip_ws(s, pos);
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
    size_t pos = 0;
    skip_ws(line, pos);
    if (pos >= line.size() || line[pos] != '{') return false;
    ++pos; p = Puzzle{};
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
        } else skip_json_value(line, pos);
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

    ArborOpts opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--sa-iters" && i + 1 < argc) opts.sa_iters = std::atoi(argv[++i]);
        else if (arg == "--time-per-puzzle" && i + 1 < argc) opts.time_per_puzzle = std::atof(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) opts.seed = static_cast<u64>(std::strtoull(argv[++i], nullptr, 10));
        else if (arg == "--r2-small-cap" && i + 1 < argc) opts.r2_small_cap = std::atoi(argv[++i]);
        else if (arg == "--r2-fast-cap" && i + 1 < argc) opts.r2_fast_cap = std::atoi(argv[++i]);
        else if (arg == "--export-basins" && i + 1 < argc) opts.export_basins_path = argv[++i];
        else if (arg == "--no-mode1") opts.enable_mode1 = false;
        else if (arg == "--no-mode2") opts.enable_mode2 = false;
        else if (arg == "--no-rat") opts.enable_rat = false;
        else if (arg == "--no-cf-ext") opts.enable_cf_ext = false;
        else if (arg == "--no-layer2") opts.enable_layer2 = false;
        else if (arg == "--no-diff-gcd") opts.enable_diff_gcd = false;
        else if (arg == "--no-tri") opts.enable_tri = false;
        else if (arg == "--no-wtri") opts.enable_wtri = false;
        else if (arg == "--no-gcd") opts.enable_gcd = false;
        else if (arg == "--no-polish") opts.enable_polish = false;
        else if (arg == "--no-remat") opts.enable_remat = false;
        else if (arg == "--no-chokepoint") opts.enable_chokepoint = false;
        else if (arg == "--no-r1-div") opts.enable_r1_div = false;
        else if (arg == "--no-r2-shift") opts.enable_r2_shift = false;
        else if (arg == "--no-dom-collapse") opts.enable_dom_collapse = false;
        else if (arg == "--no-pair-dom") opts.enable_pair_dom = false;
        else if (arg == "--no-detach-flip") opts.enable_detach_flip = false;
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
    int max_t = std::min(omp_get_max_threads(), 8);
    omp_set_num_threads(max_t);
#pragma omp parallel
    {
        ThreadContext ctx;
#pragma omp for schedule(dynamic, 1)
        for (int64_t idx = 0; idx < static_cast<int64_t>(N); ++idx) {
            results[static_cast<size_t>(idx)] =
                optimize_arbor(puzzles[static_cast<size_t>(idx)], opts, ctx);
        }
    }
#else
    ThreadContext ctx;
    for (size_t idx = 0; idx < N; ++idx) {
        results[idx] = optimize_arbor(puzzles[idx], opts, ctx);
    }
#endif

    if (opts.debug_stats) {
        int tot_saved = 0, aw_fr = 0, aw_in = 0, aw_hy = 0, aw_po = 0, rm = 0;
        for (const auto& r : results) {
            tot_saved += (r.old_len - r.new_len);
            rm += r.remat_wins;
            if (r.arbor_win == "arbor_fresh") ++aw_fr;
            else if (r.arbor_win == "arbor_inject") ++aw_in;
            else if (r.arbor_win == "arbor_hybrid") ++aw_hy;
            else if (r.arbor_win == "polish") ++aw_po;
        }
        std::cerr << "[arbor_opt] saved=" << tot_saved
                  << " arbor_wins(fresh=" << aw_fr << ",inject=" << aw_in
                  << ",hybrid=" << aw_hy << ",polish=" << aw_po
                  << ") remat_wins=" << rm << "\n";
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
        std::string out = "{\"id\":\"" + escape_json_str(puzzles[idx].id) +
                          "\",\"remat_wins\":" + std::to_string(results[idx].remat_wins) +
                          ",\"arbor_win\":\"" + results[idx].arbor_win +
                          "\",\"archived_basins\":" + std::to_string(results[idx].archived_basins.size()) +
                          ",\"program\":" + serialize_program_json(results[idx].program) + "}\n";
        std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
    }
    std::cout.flush();
    return 0;
}
