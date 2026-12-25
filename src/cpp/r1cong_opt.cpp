// Double-R_1 Exact Congruence, 3-Step V-Congruence, 1-Exit Bottleneck Hub
// Compressor & Heavy-Deferral Engine (src/cpp/r1cong_opt.cpp -> bin/r1cong_opt.exe)
// Santa 2026 - The Elf Calculator
//
// Compiled with:
//   g++ -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra src/cpp/r1cong_opt.cpp -o bin/r1cong_opt.exe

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

struct R1CongOpts {
    int sa_iters = 120;
    double time_per_puzzle = 20.0;
    u64 seed = 42ULL;
    int r2_small_cap = 500000;
    int defer_min_len = 120;
    std::string export_basins_path;
    bool enable_double_r1 = true;
    bool enable_step3 = true;
    bool enable_hubs = true;
    bool enable_defer = true;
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
// 4. Integrated `dag_scheduler v2` 48-Register Compiler:
//    - 4 Deterministic Incumbent-Anchored Priority Trials (with ancestor propagation)
//    - Stage 2.5 Squeezing + Stage 2.6 Bottleneck-Window Local Search (<= 8 ms)
//    - Upgraded <= 4-Clone Live-Range Splitting Remat (best / 2nd-best / anchor)
//    - Pressure & Per-Node Liveness Metadata Estimators
// ============================================================================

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
            sr.valid = true; sr.program = std::move(fast_prog); sr.topo_order = std::move(fast_ord);
            sr.peak_live = fast_peak; sr.used_spill = false;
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

// Per-node liveness metadata on the current incumbent schedule for
// Register-Pressure-Aware Candidate Ranking & Top-K Compilation:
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
            // If duplicated (remat clone), keep earliest birth and latest use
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
    static constexpr size_t HT_SIZE = 1048576;
    static constexpr size_t HT_MASK = HT_SIZE - 1;
    static constexpr size_t BLOOM_WORDS = 32768;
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
    static constexpr size_t R1_CAP = 96000;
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
                                      i64 vl, int budget, const R1CongOpts& opts, TopKChainPool& pool,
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
    const R1CongOpts& opts,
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
    const R1CongOpts& opts,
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

// ThreadContext declared below after R1CongWorkspace (< 33 MB/thread -> < 290 MB @ 8 threads!)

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
    const R1CongOpts& opts, std::chrono::steady_clock::time_point deadline) {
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
    DeepCongWorkspace& ws, FactorCache& fcache, const R1CongOpts& opts, FastRng& rng,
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
    DeepCongWorkspace& ws, FactorCache& fcache, const R1CongOpts& opts,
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
// 7. Exact Barrett Fastmod, L1-Cache TargetRemSet & Compact VR1 Workspace
//    (< 7 MB/thread -> total ThreadContext < 33 MB/thread, < 290 MB @ 8 threads)
// ============================================================================

struct BarrettDiv {
    u64 m = 2;
    u64 mu = 0;
    uint16_t v_idx = 0;

    static inline BarrettDiv make(u64 mod, uint16_t vi = 0) {
        return BarrettDiv{mod, (~0ULL) / mod, vi};
    }

    // 100% mathematically exact x % m for ALL u64 x and ALL u64 m >= 2:
    // mu = floor((2^64 - 1) / m) => floor(x/m) - 1 <= floor((x*mu)/2^64) <= floor(x/m).
    inline u64 rem(u64 x) const {
        const u64 q = static_cast<u64>((static_cast<u128>(x) * static_cast<u128>(mu)) >> 64);
        u64 r = x - q * m;
        if (r >= m) r -= m;
        return r;
    }

    inline u64 divrem(u64 x, u64& q_out) const {
        u64 q = static_cast<u64>((static_cast<u128>(x) * static_cast<u128>(mu)) >> 64);
        u64 r = x - q * m;
        if (r >= m) { r -= m; ++q; }
        q_out = q;
        return r;
    }

    inline u64 div_exact(u64 x) const {
        u64 q = static_cast<u64>((static_cast<u128>(x) * static_cast<u128>(mu)) >> 64);
        if (x - q * m >= m) ++q;
        return q;
    }

    inline u64 neg_rem(u64 x) const {
        const u64 r = rem(x);
        return (r == 0ULL) ? 0ULL : (m - r);
    }
};

struct TargetRemSet {
    static constexpr size_t BUCKETS = 4096;
    static constexpr size_t BUCKET_MASK = BUCKETS - 1;
    static constexpr size_t BIT_WORDS = 512;   // 32768 bits = 4 KB L1D filter (< 6% load -> 94% reject in L1!)
    static constexpr size_t BIT_MASK = 32767;
    static constexpr size_t MAX_ITEMS = 4096;

    struct Item {
        u64 rem = 0;
        uint16_t state_idx = 0;
        uint8_t sign = 0;   // 0: (+) or d - q; 1: (-)
        uint8_t pad = 0;
        uint32_t next = UINT32_MAX;
    };

    std::array<u64, BIT_WORDS> bitmask{};
    std::array<uint32_t, BUCKETS> bucket_gen{};
    std::array<uint32_t, BUCKETS> bucket_head{};
    std::array<Item, MAX_ITEMS> items{};
    uint32_t cur_gen = 1;
    uint32_t n_items = 0;

    inline void reset() {
        if (++cur_gen == 0U) {
            bucket_gen.fill(0U);
            cur_gen = 1U;
        }
        bitmask.fill(0ULL);
        n_items = 0U;
    }

    inline void insert(u64 rem, uint16_t s_idx, uint8_t sign) {
        if (n_items >= MAX_ITEMS) return;
        const u64 h = splitmix64(rem);
        const uint32_t bbit = static_cast<uint32_t>(h & BIT_MASK);
        bitmask[bbit >> 6] |= (1ULL << (bbit & 63U));
        const uint32_t b = static_cast<uint32_t>((h >> 15) & BUCKET_MASK);
        const uint32_t prev = (bucket_gen[b] == cur_gen) ? bucket_head[b] : UINT32_MAX;
        bucket_gen[b] = cur_gen;
        bucket_head[b] = n_items;
        items[n_items++] = Item{rem, s_idx, sign, 0, prev};
    }

    template <typename Fn>
    inline void probe(u64 rem, Fn&& fn) const {
        if (n_items == 0U) return;
        const u64 h = splitmix64(rem);
        const uint32_t bbit = static_cast<uint32_t>(h & BIT_MASK);
        if (((bitmask[bbit >> 6] >> (bbit & 63U)) & 1ULL) == 0ULL) return;
        const uint32_t b = static_cast<uint32_t>((h >> 15) & BUCKET_MASK);
        if (bucket_gen[b] != cur_gen) return;
        for (uint32_t idx = bucket_head[b]; idx != UINT32_MAX; idx = items[idx].next) {
            if (items[idx].rem == rem) fn(items[idx].state_idx, items[idx].sign);
        }
    }
};

struct VR1Entry {
    i64 val = 0;
    uint16_t va = 0;
    uint16_t vb = 0;
    uint8_t op = OP_INPUT;
    uint8_t is_v = 0;
    uint8_t bad_cnt = 0;
    uint8_t pad1 = 0;
};

struct R1CongWorkspace {
    static constexpr size_t MAX_V_AVAIL = 384;
    static constexpr size_t MAX_R1_KEEP = 96000;
    static constexpr size_t MAX_RAW_R1 = 160000;
    static constexpr size_t HT_SIZE = 262144;
    static constexpr size_t HT_MASK = HT_SIZE - 1;
    static constexpr size_t BLOOM_WORDS = 16384;   // 128 KB L2-resident blocked Bloom
    static constexpr size_t BLOOM_MASK = BLOOM_WORDS - 1;
    static constexpr size_t MAX_MULTS = 160;

    struct HashSlot {
        u64 val = 0;
        uint32_t vr1_idx = 0;
        uint32_t gen = 0;
    };

    std::vector<HashSlot> ht;
    std::vector<u64> bloom_vr1;
    uint32_t cur_gen = 1;
    u64 built_sig = 0;
    i64 vl = 0;

    std::vector<i64> avail_vals;
    std::vector<int> avail_pos;         // DAG index / topo position of each V_avail entry (0 for sv)
    std::vector<int> avail_first_step;  // -1 for starting_values, else incumbent schedule def_t
    std::vector<int> avail_last_step;   // INF_INT for starting_values, else incumbent schedule last_use
    std::vector<uint8_t> avail_bad;     // 1 if node died before peak-live window (high spill risk)
    int peak_lo = 0;
    int peak_hi = -1;
    std::vector<VR1Entry> vr1;          // [0 .. n_v - 1]: V_avail; [n_v .. end]: R1 \ V_avail (<= 96,000)
    std::vector<u64> vr1_vals;          // contiguous 8-byte mirror of vr1[i].val (2x cache bandwidth!)
    std::vector<uint32_t> small_r1_indices; // <= 384 small R1 \ V_avail offsets for step3
    std::vector<VR1Entry> raw_r1_buf;   // scratch only when raw R1 > 96,000
    size_t n_v = 0;

    TargetRemSet rem_set;
    std::vector<BarrettDiv> m_list;

    R1CongWorkspace() : ht(HT_SIZE), bloom_vr1(BLOOM_WORDS, 0ULL) {
        avail_vals.reserve(MAX_V_AVAIL);
        avail_pos.reserve(MAX_V_AVAIL);
        avail_first_step.reserve(MAX_V_AVAIL);
        avail_last_step.reserve(MAX_V_AVAIL);
        avail_bad.reserve(MAX_V_AVAIL);
        vr1.reserve(MAX_V_AVAIL + MAX_R1_KEEP + 64);
        vr1_vals.reserve(MAX_V_AVAIL + MAX_R1_KEEP + 64);
        small_r1_indices.reserve(512);
        m_list.reserve(MAX_MULTS + 8);
    }

    inline void reset_ht() {
        if (++cur_gen == 0U) {
            for (auto& s : ht) s.gen = 0U;
            cur_gen = 1U;
        }
        std::fill(bloom_vr1.begin(), bloom_vr1.end(), 0ULL);
    }

    inline void invalidate() {
        built_sig = 0ULL;
        n_v = 0;
        peak_lo = 0;
        peak_hi = -1;
        vr1.clear();
        vr1_vals.clear();
        small_r1_indices.clear();
        avail_vals.clear();
        avail_pos.clear();
        avail_first_step.clear();
        avail_last_step.clear();
        avail_bad.clear();
    }

    inline void bloom_add(u64 h) {
        const size_t w = static_cast<size_t>((h >> 18) & BLOOM_MASK);
        bloom_vr1[w] |= (1ULL << (h & 63ULL)) | (1ULL << ((h >> 6) & 63ULL)) | (1ULL << ((h >> 12) & 63ULL));
    }

    inline bool bloom_may_have(u64 h) const {
        const size_t w = static_cast<size_t>((h >> 18) & BLOOM_MASK);
        const u64 m = (1ULL << (h & 63ULL)) | (1ULL << ((h >> 6) & 63ULL)) | (1ULL << ((h >> 12) & 63ULL));
        return (bloom_vr1[w] & m) == m;
    }

    inline int find_vr1(i64 val) const {
        if (val < 1) return -1;
        const u64 uv = static_cast<u64>(val);
        const u64 h = splitmix64(uv);
        if (!bloom_may_have(h)) return -1;
        size_t pos = static_cast<size_t>(h) & HT_MASK;
        while (true) {
            const HashSlot& s = ht[pos];
            if (s.gen != cur_gen) return -1;
            if (s.val == uv) return static_cast<int>(s.vr1_idx);
            pos = (pos + 1) & HT_MASK;
        }
    }

    inline bool has_v(i64 val) const {
        const int idx = find_vr1(val);
        return idx >= 0 && static_cast<size_t>(idx) < n_v;
    }

    inline int pos_of_val(i64 val) const {
        const int idx = find_vr1(val);
        if (idx >= 0 && static_cast<size_t>(idx) < n_v) return avail_pos[static_cast<size_t>(idx)];
        return 0;
    }

    inline int is_bad_val(i64 val) const {
        const int idx = find_vr1(val);
        if (idx >= 0 && static_cast<size_t>(idx) < n_v) return static_cast<int>(avail_bad[static_cast<size_t>(idx)]);
        return 0;
    }

    inline bool insert_ht_unique(u64 uv, uint32_t idx) {
        const u64 h = splitmix64(uv);
        size_t pos = static_cast<size_t>(h) & HT_MASK;
        while (true) {
            HashSlot& s = ht[pos];
            if (s.gen != cur_gen) {
                s.gen = cur_gen;
                s.val = uv;
                s.vr1_idx = idx;
                bloom_add(h);
                return true;
            }
            if (s.val == uv) return false;
            pos = (pos + 1) & HT_MASK;
        }
    }

    void build_from_avail(const std::vector<i64>& in_vals, i64 value_limit,
                          const std::vector<int>* in_pos = nullptr,
                          const std::vector<uint8_t>* in_bad = nullptr,
                          const std::vector<int>* in_first = nullptr,
                          const std::vector<int>* in_last = nullptr,
                          int pk_lo = 0, int pk_hi = -1) {
        u64 sig = splitmix64(static_cast<u64>(value_limit) ^ 0xD1B54A32D192ED03ULL);
        sig = splitmix64(sig ^ static_cast<u64>(pk_lo + 1009) ^ (static_cast<u64>(pk_hi + 2017) << 16));
        for (size_t i = 0; i < in_vals.size(); ++i) {
            sig = splitmix64(sig ^ splitmix64(static_cast<u64>(in_vals[i])));
            if (in_pos && i < in_pos->size()) sig = splitmix64(sig ^ static_cast<u64>((*in_pos)[i] + 17));
            if (in_bad && i < in_bad->size()) sig = splitmix64(sig ^ static_cast<u64>((*in_bad)[i] + 97));
            if (in_first && i < in_first->size()) sig = splitmix64(sig ^ static_cast<u64>((*in_first)[i] + 313));
            if (in_last && i < in_last->size()) sig = splitmix64(sig ^ static_cast<u64>((*in_last)[i] + 617));
        }
        if (sig != 0ULL && sig == built_sig && vl == value_limit && !vr1.empty()) return;

        vl = value_limit;
        built_sig = sig;
        peak_lo = pk_lo;
        peak_hi = pk_hi;
        reset_ht();
        avail_vals.clear();
        avail_pos.clear();
        avail_first_step.clear();
        avail_last_step.clear();
        avail_bad.clear();
        vr1.clear();
        small_r1_indices.clear();
        raw_r1_buf.clear();

        // Insert deduplicated V_avail first (<= MAX_V_AVAIL)
        for (size_t i = 0; i < in_vals.size(); ++i) {
            const i64 v = in_vals[i];
            if (v < 1 || v > vl) continue;
            if (avail_vals.size() >= MAX_V_AVAIL) break;
            const uint32_t idx = static_cast<uint32_t>(vr1.size());
            if (insert_ht_unique(static_cast<u64>(v), idx)) {
                const uint8_t bd_f = (in_bad && i < in_bad->size()) ? (*in_bad)[i] : 0;
                const int p_val = (in_pos && i < in_pos->size()) ? (*in_pos)[i] : static_cast<int>(i);
                const int fs_val = (in_first && i < in_first->size()) ? (*in_first)[i] : (p_val == 0 ? -1 : p_val);
                const int ls_val = (in_last && i < in_last->size()) ? (*in_last)[i] : (p_val == 0 ? INF_INT : p_val);
                avail_vals.push_back(v);
                avail_pos.push_back(p_val);
                avail_first_step.push_back(fs_val);
                avail_last_step.push_back(ls_val);
                avail_bad.push_back(bd_f);
                vr1.push_back(VR1Entry{v, static_cast<uint16_t>(idx), static_cast<uint16_t>(idx), OP_INPUT, 1, bd_f, 0});
            }
        }
        n_v = avail_vals.size();

        bool overflowed_cap = false;
        size_t r1_count = 0;
        auto try_add_r1 = [&](i64 val, uint16_t a, uint16_t b, uint8_t op) {
            if (val < 1 || val > vl) return;
            const uint8_t bc = static_cast<uint8_t>(avail_bad[a] + ((b != a) ? avail_bad[b] : 0));
            if (!overflowed_cap) {
                if (r1_count < MAX_R1_KEEP) {
                    const uint32_t idx = static_cast<uint32_t>(vr1.size());
                    if (insert_ht_unique(static_cast<u64>(val), idx)) {
                        vr1.push_back(VR1Entry{val, a, b, op, 0, bc, 0});
                        ++r1_count;
                    }
                    return;
                }
                overflowed_cap = true;
                raw_r1_buf.reserve(MAX_RAW_R1);
                raw_r1_buf.insert(raw_r1_buf.end(), vr1.begin() + static_cast<ptrdiff_t>(n_v), vr1.end());
            }
            if (raw_r1_buf.size() >= MAX_RAW_R1) return;
            const uint32_t dummy_idx = static_cast<uint32_t>(n_v + raw_r1_buf.size());
            if (insert_ht_unique(static_cast<u64>(val), dummy_idx)) {
                raw_r1_buf.push_back(VR1Entry{val, a, b, op, 0, bc, 0});
            }
        };

        for (size_t a = 0; a < n_v; ++a) {
            const i64 va = avail_vals[a];
            const uint16_t ua = static_cast<uint16_t>(a);
            i64 out = 0;
            if (eval_op_safe(OP_ADD, va, va, vl, out)) try_add_r1(out, ua, ua, OP_ADD);
            if (va > 1 && eval_op_safe(OP_MUL, va, va, vl, out)) try_add_r1(out, ua, ua, OP_MUL);
            try_add_r1(1, ua, ua, OP_DIV);

            for (size_t b = a + 1; b < n_v; ++b) {
                const i64 vb = avail_vals[b];
                const uint16_t ub = static_cast<uint16_t>(b);
                if (eval_op_safe(OP_ADD, va, vb, vl, out)) try_add_r1(out, ua, ub, OP_ADD);
                if (va > vb) {
                    try_add_r1(va - vb, ua, ub, OP_SUB);
                    if (vb > 1 && (va % vb) == 0) try_add_r1(va / vb, ua, ub, OP_DIV);
                } else if (vb > va) {
                    try_add_r1(vb - va, ub, ua, OP_SUB);
                    if (va > 1 && (vb % va) == 0) try_add_r1(vb / va, ub, ua, OP_DIV);
                }
                if (va > 1 && vb > 1 && eval_op_safe(OP_MUL, va, vb, vl, out)) {
                    try_add_r1(out, ua, ub, OP_MUL);
                }
            }
            if (overflowed_cap && raw_r1_buf.size() >= MAX_RAW_R1) break;
        }

        // If raw R1 exceeded MAX_R1_KEEP (96,000), stratify cleanly across bit-width buckets [1..60]
        // so small, medium, and 40-60b R1 values are ALL well represented!
        if (overflowed_cap && raw_r1_buf.size() > MAX_R1_KEEP) {
            std::array<std::vector<uint32_t>, 65> buckets;
            for (size_t i = 0; i < raw_r1_buf.size(); ++i) {
                int bl = std::min(64, std::max(0, bitlen64(raw_r1_buf[i].val)));
                buckets[static_cast<size_t>(bl)].push_back(static_cast<uint32_t>(i));
            }
            // Prioritize low register-pressure (bad_cnt == 0, then 1, then 2) inside every bit-width bucket!
            for (int bl = 1; bl <= 64; ++bl) {
                auto& bvec = buckets[static_cast<size_t>(bl)];
                if (bvec.size() > 1) {
                    std::stable_sort(bvec.begin(), bvec.end(), [&](uint32_t a, uint32_t b) {
                        return raw_r1_buf[a].bad_cnt < raw_r1_buf[b].bad_cnt;
                    });
                }
            }
            vr1.resize(n_v);
            std::array<size_t, 65> cursor{};
            cursor.fill(0);
            size_t kept = 0;
            while (kept < MAX_R1_KEEP) {
                bool progressed = false;
                for (int bl = 1; bl <= 64 && kept < MAX_R1_KEEP; ++bl) {
                    auto& bvec = buckets[static_cast<size_t>(bl)];
                    if (cursor[static_cast<size_t>(bl)] < bvec.size()) {
                        vr1.push_back(raw_r1_buf[bvec[cursor[static_cast<size_t>(bl)]++]]);
                        ++kept;
                        progressed = true;
                    }
                }
                if (!progressed) break;
            }
            raw_r1_buf.clear();
            reset_ht();
            for (size_t i = 0; i < vr1.size(); ++i) {
                insert_ht_unique(static_cast<u64>(vr1[i].val), static_cast<uint32_t>(i));
            }
        } else if (overflowed_cap) {
            vr1.resize(n_v);
            vr1.insert(vr1.end(), raw_r1_buf.begin(), raw_r1_buf.end());
            raw_r1_buf.clear();
            reset_ht();
            for (size_t i = 0; i < vr1.size(); ++i) {
                insert_ht_unique(static_cast<u64>(vr1[i].val), static_cast<uint32_t>(i));
            }
        }
        vr1_vals.resize(vr1.size());
        for (size_t i = 0; i < vr1.size(); ++i) vr1_vals[i] = static_cast<u64>(vr1[i].val);

        // Precompute <= 384 small R1 \ V_avail offsets (val <= 2^22, low bad_cnt first) for step3
        small_r1_indices.clear();
        if (vr1.size() > n_v) {
            std::vector<uint32_t> cand_sr1;
            cand_sr1.reserve(1024);
            for (size_t i = n_v; i < vr1.size(); ++i) {
                if (vr1[i].val >= 1 && vr1[i].val <= (1LL << 22)) {
                    cand_sr1.push_back(static_cast<uint32_t>(i));
                }
            }
            const size_t k_sr1 = std::min<size_t>(cand_sr1.size(), 384);
            if (cand_sr1.size() > k_sr1) {
                std::partial_sort(cand_sr1.begin(), cand_sr1.begin() + static_cast<ptrdiff_t>(k_sr1),
                                  cand_sr1.end(), [&](uint32_t a, uint32_t b) {
                                      if (vr1[a].bad_cnt != vr1[b].bad_cnt) return vr1[a].bad_cnt < vr1[b].bad_cnt;
                                      return vr1[a].val < vr1[b].val;
                                  });
                cand_sr1.resize(k_sr1);
            } else {
                std::sort(cand_sr1.begin(), cand_sr1.end(), [&](uint32_t a, uint32_t b) {
                    if (vr1[a].bad_cnt != vr1[b].bad_cnt) return vr1[a].bad_cnt < vr1[b].bad_cnt;
                    return vr1[a].val < vr1[b].val;
                });
            }
            small_r1_indices = std::move(cand_sr1);
        }
    }

    void build_from_dag(const std::vector<DagNode>& dag, i64 value_limit,
                        const std::vector<int>* subset_ids = nullptr,
                        const std::unordered_set<i64>* bad_vals = nullptr,
                        const DagLivenessMeta* lmeta = nullptr) {
        std::vector<i64> vals;
        std::vector<int> pos_v;
        std::vector<int> first_v;
        std::vector<int> last_v;
        std::vector<uint8_t> bad_v;
        auto push_node = [&](int id) {
            const i64 v = static_cast<i64>(dag[static_cast<size_t>(id)].val);
            const bool is_in = (dag[static_cast<size_t>(id)].op == OP_INPUT);
            int fs = is_in ? -1 : id;
            int ls = is_in ? INF_INT : id;
            if (lmeta && lmeta->valid) {
                auto it = lmeta->val_span.find(v);
                if (it != lmeta->val_span.end()) {
                    fs = it->second.first;
                    ls = it->second.second;
                }
            }
            uint8_t bd = 0;
            if (bad_vals && bad_vals->count(v)) bd = 1;
            else if (lmeta && lmeta->valid && lmeta->dead_before_peak_vals.count(v)) bd = 1;
            vals.push_back(v);
            pos_v.push_back(is_in ? 0 : id);
            first_v.push_back(fs);
            last_v.push_back(ls);
            bad_v.push_back(bd);
        };
        if (subset_ids) {
            vals.reserve(subset_ids->size());
            pos_v.reserve(subset_ids->size());
            first_v.reserve(subset_ids->size());
            last_v.reserve(subset_ids->size());
            bad_v.reserve(subset_ids->size());
            for (int id : *subset_ids) {
                if (id >= 0 && id < static_cast<int>(dag.size())) push_node(id);
            }
        } else {
            vals.reserve(dag.size());
            pos_v.reserve(dag.size());
            first_v.reserve(dag.size());
            last_v.reserve(dag.size());
            bad_v.reserve(dag.size());
            for (size_t id = 0; id < dag.size(); ++id) push_node(static_cast<int>(id));
        }
        const int pk_lo = (lmeta && lmeta->valid) ? lmeta->peak_lo : 0;
        const int pk_hi = (lmeta && lmeta->valid) ? lmeta->peak_hi : -1;
        build_from_avail(vals, value_limit, &pos_v,
                         (bad_vals || (lmeta && lmeta->valid)) ? &bad_v : nullptr,
                         (lmeta && lmeta->valid) ? &first_v : nullptr,
                         (lmeta && lmeta->valid) ? &last_v : nullptr,
                         pk_lo, pk_hi);
    }

    // Select up to 160 well-spaced multipliers in [2 .. min(max_m, 2^32)] prioritizing 10..26b
    void select_multipliers(i64 max_m_excl) {
        m_list.clear();
        const u64 cap = std::min<u64>(
            (max_m_excl > 1) ? static_cast<u64>(max_m_excl - 1) : 0ULL,
            (1ULL << 32));
        if (cap < 2ULL) return;

        std::array<std::vector<uint16_t>, 34> buckets;
        size_t total_cands = 0;
        for (size_t i = 0; i < n_v; ++i) {
            const u64 v = static_cast<u64>(avail_vals[i]);
            if (v >= 2ULL && v <= cap) {
                int bl = std::min(33, std::max(2, bitlen64(avail_vals[i])));
                buckets[static_cast<size_t>(bl)].push_back(static_cast<uint16_t>(i));
                ++total_cands;
            }
        }
        if (total_cands == 0) return;

        if (total_cands <= MAX_MULTS) {
            for (int bl = 2; bl <= 33; ++bl) {
                for (uint16_t vi : buckets[static_cast<size_t>(bl)]) {
                    m_list.push_back(BarrettDiv::make(static_cast<u64>(avail_vals[vi]), vi));
                }
            }
        } else {
            // Sort each bucket by value so selection is well-spaced and deterministic
            for (int bl = 2; bl <= 33; ++bl) {
                auto& bv = buckets[static_cast<size_t>(bl)];
                std::sort(bv.begin(), bv.end(), [&](uint16_t a, uint16_t b) {
                    return avail_vals[a] < avail_vals[b];
                });
            }
            std::array<size_t, 34> cur{};
            cur.fill(0);
            auto take_range = [&](int lo_b, int hi_b, size_t quota) {
                size_t taken = 0;
                while (taken < quota && m_list.size() < MAX_MULTS) {
                    bool prog = false;
                    for (int bl = lo_b; bl <= hi_b && taken < quota && m_list.size() < MAX_MULTS; ++bl) {
                        auto& bv = buckets[static_cast<size_t>(bl)];
                        if (cur[static_cast<size_t>(bl)] < bv.size()) {
                            uint16_t vi = bv[cur[static_cast<size_t>(bl)]++];
                            m_list.push_back(BarrettDiv::make(static_cast<u64>(avail_vals[vi]), vi));
                            ++taken;
                            prog = true;
                        }
                    }
                    if (!prog) break;
                }
            };
            // Priority 1: sweet spot 10..26b (where Double-R1 hits hardest!)
            take_range(10, 26, 112);
            // Priority 2: small 2..9b (2..511)
            take_range(2, 9, 24);
            // Priority 3: large 27..33b
            take_range(27, 33, 24);
            // Fill any remaining slots up to 160 (sweet spot -> large -> small)
            if (m_list.size() < MAX_MULTS) take_range(10, 26, MAX_MULTS - m_list.size());
            if (m_list.size() < MAX_MULTS) take_range(27, 33, MAX_MULTS - m_list.size());
            if (m_list.size() < MAX_MULTS) take_range(2, 9, MAX_MULTS - m_list.size());
        }
        // Sort peak-safe (avail_bad == 0) multipliers first, then descending by m!
        std::sort(m_list.begin(), m_list.end(), [&](const BarrettDiv& a, const BarrettDiv& b) {
            const uint8_t ba = (a.v_idx < avail_bad.size()) ? avail_bad[a.v_idx] : 0;
            const uint8_t bb = (b.v_idx < avail_bad.size()) ? avail_bad[b.v_idx] : 0;
            if (ba != bb) return ba < bb;
            return a.m > b.m;
        });
    }
};


// Per-Thread Context (< 33 MB/thread -> < 290 MB across 8 threads, strictly < 320 MB!)
struct ThreadContext {
    R1CongWorkspace r1_ws;
    DeepCongWorkspace ws_main;
    DeepCongWorkspace ws_sub;
    R2SmallSnap r2_snap;
    FactorCache fcache;
};

// ============================================================================
// 8. Upgrade 1: Double-R1 Exact Congruence (search_double_r1)
//    Upgrade 2: Complementary 3-Step V-Congruence (search_step3_vcong)
// ============================================================================

static bool verify_steps_from_r1ws(const R1CongWorkspace& ws, i64 target,
                                   const std::vector<RepairStep>& steps, i64 vl) {
    if (ws.has_v(target)) return steps.empty();
    if (steps.empty()) return false;
    std::array<i64, 32> prod{};
    size_t n_prod = 0;
    auto has_val = [&](i64 v) -> bool {
        if (ws.has_v(v)) return true;
        for (size_t k = 0; k < n_prod; ++k) if (prod[k] == v) return true;
        return false;
    };
    bool hit_target = false;
    for (const auto& st : steps) {
        if (!has_val(st.p1_val) || !has_val(st.p2_val)) return false;
        i64 chk = 0;
        if (!eval_op_safe(st.op, st.p1_val, st.p2_val, vl, chk) || chk != st.val) return false;
        if (chk == target) hit_target = true;
        if (n_prod < prod.size()) prod[n_prod++] = chk;
        else return false;
    }
    return hit_target;
}

struct R1CongCand {
    int cost = INF_INT;
    int dead_before_peak_pulls = 0;
    int max_span_ext = 0;
    int sum_span_ext = 0;
    int max_pos = INF_INT;
    int sum_pos = INF_INT;
    u64 parent_sig = 0;
    u64 sig = 0;
    bool from_step3 = false;
    std::vector<RepairStep> steps;
};

struct R1CongResult {
    static constexpr size_t MAX_TOPK = 16;
    bool found = false;
    int cost = INF_INT;
    bool from_step3 = false;
    std::vector<RepairStep> steps;
    std::vector<R1CongCand> top_k;

    static inline bool cand_better(const R1CongCand& a, const R1CongCand& b) {
        if (a.cost != b.cost) return a.cost < b.cost;
        if (a.dead_before_peak_pulls != b.dead_before_peak_pulls) {
            return a.dead_before_peak_pulls < b.dead_before_peak_pulls;
        }
        if (a.max_span_ext != b.max_span_ext) return a.max_span_ext < b.max_span_ext;
        if (a.sum_span_ext != b.sum_span_ext) return a.sum_span_ext < b.sum_span_ext;
        if (a.max_pos != b.max_pos) return a.max_pos < b.max_pos;
        return a.sum_pos < b.sum_pos;
    }

    inline int best_pulls() const {
        return top_k.empty() ? INF_INT : top_k[0].dead_before_peak_pulls;
    }

    void add_cand(const R1CongWorkspace& ws, std::vector<RepairStep> st, bool is_s3,
                  int hub_first_use = -1) {
        const int c = static_cast<int>(st.size());
        int mp = 0, sp = 0;
        std::array<int, 24> ext_vidx{};
        size_t n_ext = 0;
        u64 h = splitmix64(static_cast<u64>(c) ^ (is_s3 ? 0x3333ULL : 0x1111ULL));
        u64 psig = 0x517cc1b727220a95ULL;

        auto collect_ext = [&](i64 v) {
            const int idx = ws.find_vr1(v);
            if (idx < 0 || static_cast<size_t>(idx) >= ws.n_v) return;
            for (size_t k = 0; k < n_ext; ++k) if (ext_vidx[k] == idx) return;
            if (n_ext < ext_vidx.size()) ext_vidx[n_ext++] = idx;
            psig ^= splitmix64(static_cast<u64>(v) + 0x9e3779b97f4a7c15ULL);
        };
        for (const auto& s : st) {
            int p1 = ws.pos_of_val(s.p1_val);
            int p2 = ws.pos_of_val(s.p2_val);
            if (p1 > mp) mp = p1;
            if (p2 > mp) mp = p2;
            sp += p1 + p2;
            collect_ext(s.p1_val);
            collect_ext(s.p2_val);
            h = splitmix64(h ^ splitmix64(static_cast<u64>(s.val)));
        }

        // Compute exact register-pressure-aware metrics:
        // (dead_before_peak_pulls, max_span_ext, sum_span_ext)
        int cand_exec_step = -1;
        for (size_t k = 0; k < n_ext; ++k) {
            const int vi = ext_vidx[k];
            const int fs = (static_cast<size_t>(vi) < ws.avail_first_step.size()) ? ws.avail_first_step[static_cast<size_t>(vi)] : -1;
            if (fs >= 0 && fs > cand_exec_step) cand_exec_step = fs;
        }
        int pulls = 0, max_ext = 0, sum_ext = 0;
        const bool has_peak_win = (ws.peak_hi >= 0);
        for (size_t k = 0; k < n_ext; ++k) {
            const int vi = ext_vidx[k];
            const int fs = (static_cast<size_t>(vi) < ws.avail_first_step.size()) ? ws.avail_first_step[static_cast<size_t>(vi)] : -1;
            const int ls = (static_cast<size_t>(vi) < ws.avail_last_step.size()) ? ws.avail_last_step[static_cast<size_t>(vi)] : INF_INT;
            if (fs < 0) continue; // starting value: always alive
            if (has_peak_win) {
                // Operand died before peak_lo, yet candidate cannot execute until >= peak_lo -> pulls across peak!
                if (ls < ws.peak_lo && cand_exec_step >= ws.peak_lo) {
                    ++pulls;
                } else if (ls < ws.peak_lo && hub_first_use >= ws.peak_lo && cand_exec_step < ws.peak_lo) {
                    // Early hub candidate with post-peak consumers: hub itself or operand must cross peak
                    // (counted gently via span extension below; hub straddling checked once after loop)
                }
            }
            if (cand_exec_step > ls) {
                const int ext = cand_exec_step - ls;
                if (ext > max_ext) max_ext = ext;
                sum_ext += ext;
            }
        }
        // If rewriting a post-peak 1-exit hub to execute before peak_lo, the hub itself would straddle peak
        if (has_peak_win && hub_first_use > ws.peak_hi && cand_exec_step >= 0 && cand_exec_step < ws.peak_lo) {
            ++pulls;
            const int ext = hub_first_use - cand_exec_step;
            if (ext > max_ext) max_ext = ext;
            sum_ext += ext;
        }

        R1CongCand cand{c, pulls, max_ext, sum_ext, mp, sp, psig, h, is_s3, std::move(st)};
        for (auto& ex : top_k) {
            if (ex.cost == c && (ex.sig == h || ex.parent_sig == psig)) {
                if (cand_better(cand, ex)) {
                    ex = std::move(cand);
                    std::sort(top_k.begin(), top_k.end(), cand_better);
                    cost = top_k[0].cost;
                    from_step3 = top_k[0].from_step3;
                    steps = top_k[0].steps;
                }
                return;
            }
        }
        top_k.push_back(std::move(cand));
        std::sort(top_k.begin(), top_k.end(), cand_better);
        if (top_k.size() > MAX_TOPK) {
            // Preserve the best zero-pull candidate if it would otherwise be truncated
            int zero_idx = -1;
            for (size_t i = MAX_TOPK; i < top_k.size(); ++i) {
                if (top_k[i].dead_before_peak_pulls == 0) { zero_idx = static_cast<int>(i); break; }
            }
            if (zero_idx >= 0) {
                bool have_zero = false;
                for (size_t i = 0; i < MAX_TOPK; ++i) {
                    if (top_k[i].dead_before_peak_pulls == 0) { have_zero = true; break; }
                }
                if (!have_zero) top_k[MAX_TOPK - 1] = std::move(top_k[static_cast<size_t>(zero_idx)]);
            }
            top_k.resize(MAX_TOPK);
        }
        found = true;
        cost = top_k[0].cost;
        from_step3 = top_k[0].from_step3;
        steps = top_k[0].steps;
    }
};

struct StepBuilder {
    const R1CongWorkspace& ws;
    i64 vl;
    std::vector<RepairStep> steps;
    std::array<i64, 24> produced{};
    size_t n_prod = 0;
    bool ok = true;

    StepBuilder(const R1CongWorkspace& w, i64 vlim) : ws(w), vl(vlim) {
        steps.reserve(12);
    }

    inline bool has(i64 v) const {
        if (ws.has_v(v)) return true;
        for (size_t k = 0; k < n_prod; ++k) if (produced[k] == v) return true;
        return false;
    }

    inline bool emit(i64 val, i64 a, i64 b, uint8_t op) {
        if (!ok) return false;
        if (has(val)) return true;
        if (!has(a) || !has(b)) { ok = false; return false; }
        i64 chk = 0;
        if (!eval_op_safe(op, a, b, vl, chk) || chk != val) { ok = false; return false; }
        if (n_prod >= produced.size()) { ok = false; return false; }
        produced[n_prod++] = val;
        steps.push_back(RepairStep{val, a, b, op});
        return true;
    }

    inline bool emit_vr1(int vr1_idx) {
        if (vr1_idx < 0) return true;
        const VR1Entry& e = ws.vr1[static_cast<size_t>(vr1_idx)];
        if (e.is_v) return true;
        return emit(e.val, ws.avail_vals[e.va], ws.avail_vals[e.vb], e.op);
    }
};

// Upgrade 1: Cache-Optimal Double-R1 Exact Congruence via Inverted L1-Cache TargetRemSet
static R1CongResult search_double_r1(
    i64 T,
    int cur_cost,
    R1CongWorkspace& ws,
    i64 vl,
    std::chrono::steady_clock::time_point deadline,
    int hub_first_use = -1) {

    R1CongResult best_res;
    best_res.cost = cur_cost; // strictly beat cur_cost!
    if (cur_cost <= 1 || T < 1 || T > vl) return best_res;

    // 0-op check
    if (ws.has_v(T)) {
        best_res.found = true;
        best_res.cost = 0;
        return best_res;
    }
    // 1-op check (T in R1)
    {
        int idx = ws.find_vr1(T);
        if (idx >= 0) {
            StepBuilder sb(ws, vl);
            if (sb.emit_vr1(idx) && static_cast<int>(sb.steps.size()) < best_res.cost &&
                verify_steps_from_r1ws(ws, T, sb.steps, vl)) {
                best_res.found = true;
                best_res.cost = static_cast<int>(sb.steps.size());
                best_res.steps = std::move(sb.steps);
                return best_res;
            }
        }
    }
    if (best_res.cost <= 2 || ws.n_v == 0) return best_res;

    ws.select_multipliers(T);
    const size_t n_m = ws.m_list.size();
    const size_t n_vr1 = ws.vr1.size();
    const size_t n_v = ws.n_v;

    // Helper: emit Step 1 given q1 is already available in sb
    // mode: 0: T = q1*m1 + d0 (or d0==0: T = q1*m1)
    //       1: T = q1*m1 - d0
    //       2: T = (q1 + d0) / m1
    //       3: T = (q1 - d0) / m1
    //       4: T = q1 / m1 (d0==0)
    //       5: T = d0 - q1*m1
    auto finish_step1 = [&](StepBuilder& sb, i64 q1, i64 m1, int vr1_d0, uint8_t mode) -> bool {
        if (vr1_d0 >= 0 && !sb.emit_vr1(vr1_d0)) return false;
        const i64 d0 = (vr1_d0 >= 0) ? ws.vr1[static_cast<size_t>(vr1_d0)].val : 0;
        if (mode == 0) {
            if (vr1_d0 < 0) return sb.emit(T, q1, m1, OP_MUL);
            i128 p1_128 = static_cast<i128>(q1) * static_cast<i128>(m1);
            if (p1_128 < 1 || p1_128 > static_cast<i128>(vl)) return false;
            i64 p1 = static_cast<i64>(p1_128);
            if (!sb.emit(p1, q1, m1, OP_MUL)) return false;
            return sb.emit(T, p1, d0, OP_ADD);
        } else if (mode == 1) {
            i128 p1_128 = static_cast<i128>(q1) * static_cast<i128>(m1);
            if (p1_128 < 1 || p1_128 > static_cast<i128>(vl)) return false;
            i64 p1 = static_cast<i64>(p1_128);
            if (!sb.emit(p1, q1, m1, OP_MUL)) return false;
            return sb.emit(T, p1, d0, OP_SUB);
        } else if (mode == 5) {
            i128 p1_128 = static_cast<i128>(q1) * static_cast<i128>(m1);
            if (p1_128 < 1 || p1_128 > static_cast<i128>(vl)) return false;
            i64 p1 = static_cast<i64>(p1_128);
            if (!sb.emit(p1, q1, m1, OP_MUL)) return false;
            return sb.emit(T, d0, p1, OP_SUB);
        } else if (mode == 2) {
            i128 s_128 = static_cast<i128>(q1) + static_cast<i128>(d0);
            if (s_128 < 1 || s_128 > static_cast<i128>(vl)) return false;
            i64 s = static_cast<i64>(s_128);
            if (!sb.emit(s, q1, d0, OP_ADD)) return false;
            return sb.emit(T, s, m1, OP_DIV);
        } else if (mode == 3) {
            if (q1 <= d0) return false;
            i64 s = q1 - d0;
            if (!sb.emit(s, q1, d0, OP_SUB)) return false;
            return sb.emit(T, s, m1, OP_DIV);
        } else if (mode == 4) {
            return sb.emit(T, q1, m1, OP_DIV);
        }
        return false;
    };

    auto consider_steps = [&](StepBuilder& sb) {
        if (!sb.ok) return;
        const int c = static_cast<int>(sb.steps.size());
        if (c >= cur_cost) return;
        // Keep strictly < cur_cost: all shortest-cost recipes (ranked by dead_before_peak_pulls,
        // max_span_ext), PLUS +1-op recipes when current shortest pulls dead-before-peak nodes!
        const bool keep = (!best_res.found)
                              ? (c < best_res.cost)
                              : (c <= best_res.cost ||
                                 (c == best_res.cost + 1 && best_res.best_pulls() > 0));
        if (keep && verify_steps_from_r1ws(ws, T, sb.steps, vl)) {
            best_res.add_cand(ws, std::move(sb.steps), false, hub_first_use);
        }
    };

    auto try_1step_hit = [&](i64 q1, i64 m1, int vr1_d0, uint8_t mode) {
        int iq = ws.find_vr1(q1);
        if (iq >= 0) {
            StepBuilder sb(ws, vl);
            if (sb.emit_vr1(iq) && finish_step1(sb, q1, m1, vr1_d0, mode)) consider_steps(sb);
        }
        // Check rare 1-op reuse q1 = v +- d0 or d0 - v where d0 in R1 (saves 1 op!)
        if (vr1_d0 >= 0 && !ws.vr1[static_cast<size_t>(vr1_d0)].is_v && best_res.cost >= 4) {
            const i64 d0 = ws.vr1[static_cast<size_t>(vr1_d0)].val;
            if (q1 > d0 && ws.has_v(q1 - d0)) {
                StepBuilder sb(ws, vl);
                if (sb.emit_vr1(vr1_d0) && sb.emit(q1, q1 - d0, d0, OP_ADD) &&
                    finish_step1(sb, q1, m1, vr1_d0, mode)) consider_steps(sb);
            }
            if (d0 > q1 && ws.has_v(d0 - q1)) {
                StepBuilder sb(ws, vl);
                if (sb.emit_vr1(vr1_d0) && sb.emit(q1, d0, d0 - q1, OP_SUB) &&
                    finish_step1(sb, q1, m1, vr1_d0, mode)) consider_steps(sb);
            }
            if (static_cast<i128>(q1) + static_cast<i128>(d0) <= static_cast<i128>(vl) &&
                ws.has_v(q1 + d0)) {
                StepBuilder sb(ws, vl);
                if (sb.emit_vr1(vr1_d0) && sb.emit(q1, q1 + d0, d0, OP_SUB) &&
                    finish_step1(sb, q1, m1, vr1_d0, mode)) consider_steps(sb);
            }
        }
    };

    struct S1State {
        i64 q1 = 0;
        int vr1_d0 = -1;
        i64 m1 = 0;
        uint16_t m_slot = 0;
        uint8_t mode = 0;
        uint8_t c1 = 0;
        uint8_t bad_c1 = 0;
    };

    bool any_bad_bp = false;
    for (uint8_t b : ws.avail_bad) if (b) { any_bad_bp = true; break; }

    std::vector<S1State> s1_c1;
    std::vector<S1State> s1_c2;
    std::vector<std::vector<S1State>> s1_c3_by_m(n_m + 1);
    s1_c1.reserve(256);
    s1_c2.reserve(1024);

    // ------------------------------------------------------------------------
    // Step 1A: Exact-Division Step 1 (T = (q1 +- d0) / m1 when T * m1 <= vl)
    // ------------------------------------------------------------------------
    for (size_t vi = 0; vi < n_v; ++vi) {
        const i64 m1 = ws.avail_vals[vi];
        if (m1 < 2) continue;
        const i128 P128 = static_cast<i128>(T) * static_cast<i128>(m1);
        if (P128 > static_cast<i128>(vl)) continue;
        const i64 P = static_cast<i64>(P128);
        try_1step_hit(P, m1, -1, 4);
        if (best_res.cost <= 2) return best_res;
        if (1 + 1 < best_res.cost) {
            s1_c1.push_back(S1State{P, -1, m1, static_cast<uint16_t>(n_m), 4, 1, ws.avail_bad[vi]});
        }
        // Check immediate 2/3-op (q1 +- d0) / m1 where q1 in V_avail and d0 in VR1
        for (size_t vj = 0; vj < n_v; ++vj) {
            const i64 qv = ws.avail_vals[vj];
            if (qv < P) {
                int id0 = ws.find_vr1(P - qv);
                if (id0 >= 0) {
                    StepBuilder sb(ws, vl);
                    if (finish_step1(sb, qv, m1, id0, 2)) consider_steps(sb);
                }
            } else if (qv > P) {
                int id0 = ws.find_vr1(qv - P);
                if (id0 >= 0) {
                    StepBuilder sb(ws, vl);
                    if (finish_step1(sb, qv, m1, id0, 3)) consider_steps(sb);
                }
            }
            if (static_cast<i128>(P) + static_cast<i128>(qv) <= static_cast<i128>(vl)) {
                int id0 = ws.find_vr1(P + qv);
                if (id0 >= 0) {
                    StepBuilder sb(ws, vl);
                    if (sb.emit_vr1(id0) && sb.emit(P, P + qv, qv, OP_SUB) && sb.emit(T, P, m1, OP_DIV)) {
                        consider_steps(sb);
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Step 1B: Multiplicative Congruence Step 1 (T = q1 * m1 +- d0 & d0 - q1*m1)
    // Streaming 0 extra RAM across VR1 using exact Barrett fastmod!
    // ------------------------------------------------------------------------
    const u64 uT = static_cast<u64>(T);
    const i128 vl128 = static_cast<i128>(vl);

    for (size_t mi = 0; mi < n_m; ++mi) {
        if ((mi & 7U) == 0U && std::chrono::steady_clock::now() >= deadline) break;
        const BarrettDiv& bd = ws.m_list[mi];
        const u64 m1 = bd.m;
        if (m1 >= uT) continue;
        const i64 im1 = static_cast<i64>(m1);
        const uint8_t m1_bad = (bd.v_idx < ws.avail_bad.size()) ? ws.avail_bad[bd.v_idx] : 0;
        const u64 r_pos = bd.rem(uT);
        const u64 r_neg = (r_pos == 0ULL) ? 0ULL : (m1 - r_pos);

        // Exact d0 == 0
        if (r_pos == 0ULL) {
            const i64 q1 = static_cast<i64>(uT / m1);
            try_1step_hit(q1, im1, -1, 0);
            if (best_res.cost <= 2) return best_res;
            if (1 + 1 < best_res.cost) {
                s1_c1.push_back(S1State{q1, -1, im1, static_cast<uint16_t>(mi), 0, 1, m1_bad});
            }
        }

        // Stream d0 in VR1 (for tiny m1 < 64, scan d0 in V_avail only to avoid 400k noise hits!)
        auto& c3_bucket = s1_c3_by_m[mi];
        const size_t c3_cap = (m1 >= 1024ULL) ? 64 : ((m1 >= 256ULL) ? 32 : 16);
        const bool want_c2 = (2 + 1 < best_res.cost);
        const bool want_c3 = (3 + 1 < best_res.cost) && (m1 >= 64ULL);
        const size_t scan_lim = want_c3 ? n_vr1 : n_v;
        const u64* vr1_vptr = ws.vr1_vals.data();
        const VR1Entry* vr1_eptr = ws.vr1.data();

        for (size_t di = 0; di < scan_lim; ++di) {
            const bool is_v = (di < n_v);
            const u64 ud0 = vr1_vptr[di];
            const u64 r = bd.rem(ud0);
            if (r == r_pos) {
                const i64 d0 = static_cast<i64>(ud0);
                const uint8_t b1 = static_cast<uint8_t>(m1_bad + vr1_eptr[di].bad_cnt);
                if (d0 < T) {
                    const i64 q1 = static_cast<i64>(bd.div_exact(static_cast<u64>(T - d0)));
                    if (q1 >= 1) {
                        try_1step_hit(q1, im1, static_cast<int>(di), 0);
                        if (is_v) {
                            if (want_c2) s1_c2.push_back(S1State{q1, static_cast<int>(di), im1, static_cast<uint16_t>(mi), 0, 2, b1});
                        } else if (c3_bucket.size() < c3_cap * 4) {
                            c3_bucket.push_back(S1State{q1, static_cast<int>(di), im1, static_cast<uint16_t>(mi), 0, 3, b1});
                        }
                    }
                } else if (d0 > T) {
                    const i64 q1 = static_cast<i64>(bd.div_exact(static_cast<u64>(d0 - T)));
                    if (q1 >= 1) {
                        try_1step_hit(q1, im1, static_cast<int>(di), 5);
                        if (is_v) {
                            if (want_c2) s1_c2.push_back(S1State{q1, static_cast<int>(di), im1, static_cast<uint16_t>(mi), 5, 2, b1});
                        } else if (c3_bucket.size() < c3_cap * 4) {
                            c3_bucket.push_back(S1State{q1, static_cast<int>(di), im1, static_cast<uint16_t>(mi), 5, 3, b1});
                        }
                    }
                }
            }
            if (r == r_neg) {
                const i64 d0 = static_cast<i64>(ud0);
                if (static_cast<i128>(T) + static_cast<i128>(d0) <= vl128) {
                    const i64 q1 = static_cast<i64>(bd.div_exact(static_cast<u64>(T + d0)));
                    if (q1 >= 1) {
                        const uint8_t b1 = static_cast<uint8_t>(m1_bad + vr1_eptr[di].bad_cnt);
                        try_1step_hit(q1, im1, static_cast<int>(di), 1);
                        if (is_v) {
                            if (want_c2) s1_c2.push_back(S1State{q1, static_cast<int>(di), im1, static_cast<uint16_t>(mi), 1, 2, b1});
                        } else if (c3_bucket.size() < c3_cap * 4) {
                            c3_bucket.push_back(S1State{q1, static_cast<int>(di), im1, static_cast<uint16_t>(mi), 1, 3, b1});
                        }
                    }
                }
            }
        }
        auto s1_cmp = [](const S1State& a, const S1State& b) {
            if (a.bad_c1 != b.bad_c1) return a.bad_c1 < b.bad_c1;
            return a.q1 < b.q1;
        };
        if (c3_bucket.size() > c3_cap) {
            std::partial_sort(c3_bucket.begin(), c3_bucket.begin() + static_cast<ptrdiff_t>(c3_cap),
                              c3_bucket.end(), s1_cmp);
            c3_bucket.resize(c3_cap);
        } else if (c3_bucket.size() > 1) {
            std::sort(c3_bucket.begin(), c3_bucket.end(), s1_cmp);
        }
    }

    if (best_res.cost <= 3 || std::chrono::steady_clock::now() >= deadline) return best_res;

    // ------------------------------------------------------------------------
    // Deduplicate & Select Top K <= 1024 Ranked s1 States:
    // Priority: all c1==1 -> up to 320 smallest c1==2 -> round-robin per-m1 c1==3!
    // ------------------------------------------------------------------------
    static constexpr size_t K_S1_MAX = 1024;
    std::vector<S1State> s1;
    s1.reserve(K_S1_MAX);
    std::unordered_set<i64> seen_q1;
    seen_q1.reserve(K_S1_MAX * 2 + 64);

    auto s1_rank = [](const S1State& a, const S1State& b) {
        if (a.bad_c1 != b.bad_c1) return a.bad_c1 < b.bad_c1;
        return a.q1 < b.q1;
    };
    std::sort(s1_c1.begin(), s1_c1.end(), s1_rank);
    for (const auto& st : s1_c1) {
        if (s1.size() >= K_S1_MAX) break;
        if (st.c1 + 1 < best_res.cost && seen_q1.insert(st.q1).second) s1.push_back(st);
    }

    std::sort(s1_c2.begin(), s1_c2.end(), s1_rank);
    const size_t c2_target = std::min<size_t>(K_S1_MAX, s1.size() + 340);
    for (const auto& st : s1_c2) {
        if (s1.size() >= c2_target) break;
        if (st.c1 + 1 < best_res.cost && seen_q1.insert(st.q1).second) s1.push_back(st);
    }

    if (3 + 1 < best_res.cost && s1.size() < K_S1_MAX) {
        std::vector<size_t> m_cur(n_m, 0);
        while (s1.size() < K_S1_MAX) {
            bool progressed = false;
            for (size_t mi = 0; mi < n_m && s1.size() < K_S1_MAX; ++mi) {
                auto& bvec = s1_c3_by_m[mi];
                while (m_cur[mi] < bvec.size()) {
                    const auto& st = bvec[m_cur[mi]++];
                    if (seen_q1.insert(st.q1).second) {
                        s1.push_back(st);
                        progressed = true;
                        break;
                    }
                }
            }
            if (!progressed) break;
        }
    }
    // Fill any leftover slots from remaining c1==2 states if c3 had fewer
    for (const auto& st : s1_c2) {
        if (s1.size() >= K_S1_MAX) break;
        if (st.c1 + 1 < best_res.cost && seen_q1.insert(st.q1).second) s1.push_back(st);
    }

    if (s1.empty()) return best_res;

    // Helper: materialize & verify a Step-2 hit (q1 = d2*m2 +- d1, d1 - d2*m2, or d2/m2)
    // s2_mode: 0: q1 = d2*m2 + d1 (or d1==0: q1 = d2*m2)
    //          1: q1 = d2*m2 - d1
    //          2: q1 = d1 - d2*m2
    //          3: q1 = d2 / m2 (d1==0)
    auto try_step2_hit = [&](const S1State& st, i64 m2, int vr1_d1, int vr1_d2, uint8_t s2_mode) {
        // Fast lower-bound op count check (exact dedup handled by StepBuilder)
        const bool d2_r1 = !ws.vr1[static_cast<size_t>(vr1_d2)].is_v;
        const bool d1_r1 = (vr1_d1 >= 0 && !ws.vr1[static_cast<size_t>(vr1_d1)].is_v && vr1_d1 != vr1_d2);
        const bool d0_r1 = (st.vr1_d0 >= 0 && !ws.vr1[static_cast<size_t>(st.vr1_d0)].is_v &&
                            st.vr1_d0 != vr1_d2 && st.vr1_d0 != vr1_d1);
        const int r1_ops = (d2_r1 ? 1 : 0) + (d1_r1 ? 1 : 0) + (d0_r1 ? 1 : 0);
        const int s2_ops = (vr1_d1 < 0) ? 1 : 2;
        const int s1_ops = (st.vr1_d0 < 0) ? 1 : 2;
        // Account for up to 2 saved ops if p2/p1 already exist in V or equal a residue
        const int eff_lim = best_res.found
                                ? std::min(cur_cost - 1, best_res.cost + (best_res.best_pulls() > 0 ? 1 : 0))
                                : (best_res.cost - 1);
        if (r1_ops + s2_ops + s1_ops - 2 > eff_lim) return;

        StepBuilder sb(ws, vl);
        if (!sb.emit_vr1(vr1_d2)) return;
        if (vr1_d1 >= 0 && !sb.emit_vr1(vr1_d1)) return;
        if (st.vr1_d0 >= 0 && !sb.emit_vr1(st.vr1_d0)) return;

        const i64 d2 = ws.vr1[static_cast<size_t>(vr1_d2)].val;
        const i64 d1 = (vr1_d1 >= 0) ? ws.vr1[static_cast<size_t>(vr1_d1)].val : 0;
        if (s2_mode == 3) {
            if (!sb.emit(st.q1, d2, m2, OP_DIV)) return;
        } else if (vr1_d1 < 0) {
            if (!sb.emit(st.q1, d2, m2, OP_MUL)) return;
        } else {
            const i128 p2_128 = static_cast<i128>(d2) * static_cast<i128>(m2);
            if (p2_128 < 1 || p2_128 > vl128) return;
            const i64 p2 = static_cast<i64>(p2_128);
            if (!sb.emit(p2, d2, m2, OP_MUL)) return;
            if (s2_mode == 0) {
                if (!sb.emit(st.q1, p2, d1, OP_ADD)) return;
            } else if (s2_mode == 1) {
                if (!sb.emit(st.q1, p2, d1, OP_SUB)) return;
            } else {
                if (!sb.emit(st.q1, d1, p2, OP_SUB)) return;
            }
        }
        if (static_cast<int>(sb.steps.size()) > eff_lim) return;
        if (finish_step1(sb, st.q1, st.m1, st.vr1_d0, st.mode)) {
            consider_steps(sb);
        }
    };

    // ------------------------------------------------------------------------
    // Step 2: INVERTED L1-CACHE PROBE (Outer loop over m2 in m_list — ZERO bucket bloat!)
    // ------------------------------------------------------------------------
    const size_t n_s1 = s1.size();
    const size_t r1_only_cnt = (n_vr1 > n_v) ? (n_vr1 - n_v) : 0;
    const u64* vr1_vptr = ws.vr1_vals.data();
    const VR1Entry* vr1_eptr = ws.vr1.data();

    for (size_t mi = 0; mi < n_m; ++mi) {
        if ((mi & 3U) == 0U && std::chrono::steady_clock::now() >= deadline) break;
        const BarrettDiv& bd = ws.m_list[mi];
        const u64 m2 = bd.m;
        const i64 im2 = static_cast<i64>(m2);
        const uint8_t m2_bad = (bd.v_idx < ws.avail_bad.size()) ? ws.avail_bad[bd.v_idx] : 0;
        const int step_lim = best_res.found
                                 ? std::min(cur_cost - 1, best_res.cost + (best_res.best_pulls() > 0 ? 1 : 0))
                                 : (best_res.cost - 1);

        // 2A. Exact d1 == 0 (q1 = d2*m2 and q1 = d2/m2) across ALL s1 states
        for (size_t si = 0; si < n_s1; ++si) {
            const S1State& st = s1[si];
            if (st.c1 + 1 > step_lim) continue;
            if (static_cast<u64>(st.q1) > m2 && bd.rem(static_cast<u64>(st.q1)) == 0ULL) {
                const i64 d2 = st.q1 / im2;
                int id2 = ws.find_vr1(d2);
                if (id2 >= 0) try_step2_hit(st, im2, -1, id2, 0);
            }
            const i128 d2_div = static_cast<i128>(st.q1) * static_cast<i128>(im2);
            if (d2_div <= vl128) {
                int id2 = ws.find_vr1(static_cast<i64>(d2_div));
                if (id2 >= 0) try_step2_hit(st, im2, -1, id2, 3);
            }
        }
        if (best_res.found && best_res.cost <= 3 && best_res.best_pulls() == 0) break;

        // Adaptive k_r1 keeps expected find_vr1 probes <= ~20k/m2 (~35-65 ms/target total!)
        // while staying 100% exhaustive (all 1024 s1 states) for all m2 >= 10b..14b!
        const size_t k_r1 = (r1_only_cnt == 0)
                                ? n_s1
                                : std::min<size_t>(
                                      n_s1,
                                      std::max<size_t>(
                                          16,
                                          static_cast<size_t>((static_cast<u128>(m2) * 10000ULL) / r1_only_cnt)));

        auto scan_d1_range = [&](size_t d_lo, size_t d_hi) {
            const uint8_t bad_cap = (best_res.found && best_res.best_pulls() == 0) ? 3 : 5;
            for (size_t di = d_lo; di < d_hi; ++di) {
                const uint8_t d1_bad = vr1_eptr[di].bad_cnt;
                if (any_bad_bp && d1_bad + m2_bad >= bad_cap) continue;
                const u64 ud1 = vr1_vptr[di];
                const u64 r = bd.rem(ud1);
                ws.rem_set.probe(r, [&](uint16_t s1_idx, uint8_t sign) {
                    const S1State& st = s1[s1_idx];
                    if (any_bad_bp && st.bad_c1 + d1_bad + m2_bad >= bad_cap) return;
                    const i64 d1 = static_cast<i64>(ud1);
                    const int cur_lim = best_res.found
                                            ? std::min(cur_cost - 1, best_res.cost + (best_res.best_pulls() > 0 ? 1 : 0))
                                            : (best_res.cost - 1);
                    if (st.c1 + 2 > cur_lim) return;
                    if (sign == 0) {
                        if (d1 < st.q1) {
                            const i64 d2 = static_cast<i64>(bd.div_exact(static_cast<u64>(st.q1 - d1)));
                            if (d2 >= 1) {
                                int id2 = ws.find_vr1(d2);
                                if (id2 >= 0) try_step2_hit(st, im2, static_cast<int>(di), id2, 0);
                            }
                        } else if (d1 > st.q1) {
                            const i64 d2 = static_cast<i64>(bd.div_exact(static_cast<u64>(d1 - st.q1)));
                            if (d2 >= 1) {
                                int id2 = ws.find_vr1(d2);
                                if (id2 >= 0) try_step2_hit(st, im2, static_cast<int>(di), id2, 2);
                            }
                        }
                    } else {
                        const i128 p2_128 = static_cast<i128>(st.q1) + static_cast<i128>(d1);
                        if (p2_128 <= vl128) {
                            const i64 d2 = static_cast<i64>(bd.div_exact(static_cast<u64>(p2_128)));
                            if (d2 >= 1) {
                                int id2 = ws.find_vr1(d2);
                                if (id2 >= 0) try_step2_hit(st, im2, static_cast<int>(di), id2, 1);
                            }
                        }
                    }
                });
            }
        };

        if (k_r1 >= n_s1) {
            ws.rem_set.reset();
            for (size_t si = 0; si < n_s1; ++si) {
                const S1State& st = s1[si];
                if (st.c1 + 2 > step_lim) continue;
                const u64 uq = static_cast<u64>(st.q1);
                if (m2 >= uq && m2 > static_cast<u64>(vl / 2)) continue;
                const u64 rp = bd.rem(uq);
                const u64 rn = (rp == 0ULL) ? 0ULL : (m2 - rp);
                ws.rem_set.insert(rp, static_cast<uint16_t>(si), 0);
                ws.rem_set.insert(rn, static_cast<uint16_t>(si), 1);
            }
            if (ws.rem_set.n_items > 0U) scan_d1_range(0, n_vr1);
        } else {
            const size_t k_v = std::min<size_t>(n_s1, std::max<size_t>(64, static_cast<size_t>(m2) * 8));
            ws.rem_set.reset();
            for (size_t si = 0; si < k_v; ++si) {
                const S1State& st = s1[si];
                if (st.c1 + 2 > step_lim) continue;
                const u64 uq = static_cast<u64>(st.q1);
                const u64 rp = bd.rem(uq);
                const u64 rn = (rp == 0ULL) ? 0ULL : (m2 - rp);
                ws.rem_set.insert(rp, static_cast<uint16_t>(si), 0);
                ws.rem_set.insert(rn, static_cast<uint16_t>(si), 1);
            }
            if (ws.rem_set.n_items > 0U) scan_d1_range(0, n_v);

            if (r1_only_cnt > 0 && k_r1 > 0 && m2 >= 64ULL) {
                ws.rem_set.reset();
                for (size_t si = 0; si < k_r1; ++si) {
                    const S1State& st = s1[si];
                    if (st.c1 + 2 > step_lim) continue;
                    const u64 uq = static_cast<u64>(st.q1);
                    const u64 rp = bd.rem(uq);
                    const u64 rn = (rp == 0ULL) ? 0ULL : (m2 - rp);
                    ws.rem_set.insert(rp, static_cast<uint16_t>(si), 0);
                    ws.rem_set.insert(rn, static_cast<uint16_t>(si), 1);
                }
                if (ws.rem_set.n_items > 0U) scan_d1_range(n_v, n_vr1);
            }
        }
    }

    return best_res;
}

// Upgrade 2: Complementary 3-Step V-Congruence (search_step3_vcong, < 4 ms/target)
// Expands T -> s1 -> s2 (top 512) -> s3 (q3 in VR1) using L1 TargetRemSet over
// existing small/mid/all pool values V_avail PLUS small R_1 offsets (when cur_cost >= 4),
// with strict __int128 overflow & value_limit checks!
static R1CongResult search_step3_vcong(
    i64 T,
    int cur_cost,
    R1CongWorkspace& ws,
    i64 vl,
    std::chrono::steady_clock::time_point deadline,
    int hub_first_use = -1) {

    R1CongResult best_res;
    best_res.cost = cur_cost;
    if (cur_cost <= 2 || T < 1 || T > vl || ws.n_v == 0) return best_res;

    ws.select_multipliers(T);
    const size_t n_m = ws.m_list.size();
    const size_t n_v = ws.n_v;
    const i128 vl128 = static_cast<i128>(vl);
    const auto& sr1 = ws.small_r1_indices;
    const bool use_small_r1 = (cur_cost >= 4 && !sr1.empty());

    // Compact 1-step transition descriptor (d in {0} U V_avail U small_R1)
    // mode: 0: out = q*m + d (or d==-1: out = q*m)
    //       1: out = q*m - d
    //       2: out = d - q*m
    //       3: out = (q + d) / m (or d==-1: out = q / m)
    //       4: out = (q - d) / m
    struct VStep {
        i64 out_val = 0;
        i64 q = 0;
        i64 m = 0;
        int d_vr1_idx = -1; // -1 if d==0, else index in ws.vr1 ([0..n_v-1] = V, [n_v..] = R1)
        uint8_t mode = 0;
    };

    auto apply_vstep = [&](StepBuilder& sb, const VStep& vs) -> bool {
        if (vs.d_vr1_idx >= 0 && !sb.emit_vr1(vs.d_vr1_idx)) return false;
        const i64 d = (vs.d_vr1_idx >= 0) ? ws.vr1[static_cast<size_t>(vs.d_vr1_idx)].val : 0;
        if (vs.mode == 0) {
            if (vs.d_vr1_idx < 0) return sb.emit(vs.out_val, vs.q, vs.m, OP_MUL);
            const i128 p128 = static_cast<i128>(vs.q) * static_cast<i128>(vs.m);
            if (p128 < 1 || p128 > vl128) return false;
            const i64 pv = static_cast<i64>(p128);
            if (!sb.emit(pv, vs.q, vs.m, OP_MUL)) return false;
            return sb.emit(vs.out_val, pv, d, OP_ADD);
        } else if (vs.mode == 1) {
            const i128 p128 = static_cast<i128>(vs.q) * static_cast<i128>(vs.m);
            if (p128 < 1 || p128 > vl128) return false;
            const i64 pv = static_cast<i64>(p128);
            if (!sb.emit(pv, vs.q, vs.m, OP_MUL)) return false;
            return sb.emit(vs.out_val, pv, d, OP_SUB);
        } else if (vs.mode == 2) {
            const i128 p128 = static_cast<i128>(vs.q) * static_cast<i128>(vs.m);
            if (p128 < 1 || p128 > vl128) return false;
            const i64 pv = static_cast<i64>(p128);
            if (!sb.emit(pv, vs.q, vs.m, OP_MUL)) return false;
            return sb.emit(vs.out_val, d, pv, OP_SUB);
        } else if (vs.mode == 3) {
            if (vs.d_vr1_idx < 0) return sb.emit(vs.out_val, vs.q, vs.m, OP_DIV);
            const i128 s128 = static_cast<i128>(vs.q) + static_cast<i128>(d);
            if (s128 < 1 || s128 > vl128) return false;
            const i64 sv = static_cast<i64>(s128);
            if (!sb.emit(sv, vs.q, d, OP_ADD)) return false;
            return sb.emit(vs.out_val, sv, vs.m, OP_DIV);
        } else { // mode == 4
            if (vs.q <= d) return false;
            const i64 sv = vs.q - d;
            if (!sb.emit(sv, vs.q, d, OP_SUB)) return false;
            return sb.emit(vs.out_val, sv, vs.m, OP_DIV);
        }
    };

    auto cur_eff_lim = [&]() -> int {
        return best_res.found
                   ? std::min(cur_cost - 1, best_res.cost + (best_res.best_pulls() > 0 ? 1 : 0))
                   : (best_res.cost - 1);
    };

    auto commit_chain = [&](int vr1_root, const VStep* chain, int n_steps) {
        StepBuilder sb(ws, vl);
        if (!sb.emit_vr1(vr1_root)) return;
        const int lim = cur_eff_lim();
        for (int k = n_steps - 1; k >= 0; --k) {
            if (!apply_vstep(sb, chain[k])) return;
            if (static_cast<int>(sb.steps.size()) > lim) return;
        }
        const int c = static_cast<int>(sb.steps.size());
        if (sb.ok && c <= lim && c < cur_cost && verify_steps_from_r1ws(ws, T, sb.steps, vl)) {
            best_res.add_cand(ws, std::move(sb.steps), true, hub_first_use);
        }
    };

    struct L1State {
        VStep st1;
        uint8_t cost = 0;
    };
    struct L2State {
        VStep st2;
        uint16_t parent_l1 = 0;
        uint8_t cost = 0;
    };

    // ------------------------------------------------------------------------
    // Layer 1: T -> q1 (d0 in {0} U V U small_R1, plus exact-division T = (q1 +- d0) / m1)
    // ------------------------------------------------------------------------
    std::vector<L1State> l1_raw;
    l1_raw.reserve(2048);
    const u64 uT = static_cast<u64>(T);

    // Exact-division Layer 1: T = (q1 +- d0) / m1
    for (size_t vi = 0; vi < n_v; ++vi) {
        const i64 m1 = ws.avail_vals[vi];
        if (m1 < 2) continue;
        const i128 P128 = static_cast<i128>(T) * static_cast<i128>(m1);
        if (P128 > vl128) continue;
        const i64 P = static_cast<i64>(P128);
        VStep s_ex{T, P, m1, -1, 3};
        int ir = ws.find_vr1(P);
        if (ir >= 0) commit_chain(ir, &s_ex, 1);
        if (1 + 2 <= cur_eff_lim()) l1_raw.push_back(L1State{s_ex, 1});
        if (2 + 2 <= cur_eff_lim() && m1 <= 4096) {
            const size_t lim_d = std::min<size_t>(n_v, 96);
            for (size_t di = 0; di < lim_d; ++di) {
                const i64 d0 = ws.avail_vals[di];
                if (d0 < P) {
                    const i64 q1 = P - d0;
                    VStep st{T, q1, m1, static_cast<int>(di), 3};
                    int iq = ws.find_vr1(q1);
                    if (iq >= 0) commit_chain(iq, &st, 1);
                    if (l1_raw.size() < 4096) l1_raw.push_back(L1State{st, 2});
                }
                if (static_cast<i128>(P) + static_cast<i128>(d0) <= vl128) {
                    const i64 q1 = P + d0;
                    VStep st{T, q1, m1, static_cast<int>(di), 4};
                    int iq = ws.find_vr1(q1);
                    if (iq >= 0) commit_chain(iq, &st, 1);
                    if (l1_raw.size() < 4096) l1_raw.push_back(L1State{st, 2});
                }
            }
        }
    }

    // Multiplicative congruence Layer 1: T = q1*m1 +- d0 & d0 - q1*m1 (d0 in {0} U V U small_R1)
    for (size_t mi = 0; mi < n_m; ++mi) {
        const BarrettDiv& bd = ws.m_list[mi];
        const u64 m1 = bd.m;
        if (m1 >= uT) continue;
        const i64 im1 = static_cast<i64>(m1);
        const u64 rp = bd.rem(uT);
        const u64 rn = (rp == 0ULL) ? 0ULL : (m1 - rp);

        if (rp == 0ULL) {
            const i64 q1 = static_cast<i64>(uT / m1);
            VStep st{T, q1, im1, -1, 0};
            int iq = ws.find_vr1(q1);
            if (iq >= 0) commit_chain(iq, &st, 1);
            if (1 + 1 <= cur_eff_lim()) l1_raw.push_back(L1State{st, 1});
        }
        auto scan_l1_d0 = [&](int d_idx, i64 d0, uint8_t step_c) {
            if (step_c + 1 > cur_eff_lim()) return;
            const u64 r = bd.rem(static_cast<u64>(d0));
            if (r == rp) {
                if (d0 < T) {
                    const i64 q1 = static_cast<i64>(bd.div_exact(static_cast<u64>(T - d0)));
                    if (q1 >= 1) {
                        VStep st{T, q1, im1, d_idx, 0};
                        int iq = ws.find_vr1(q1);
                        if (iq >= 0) commit_chain(iq, &st, 1);
                        if (l1_raw.size() < 6144) l1_raw.push_back(L1State{st, step_c});
                    }
                } else if (d0 > T) {
                    const i64 q1 = static_cast<i64>(bd.div_exact(static_cast<u64>(d0 - T)));
                    if (q1 >= 1) {
                        VStep st{T, q1, im1, d_idx, 2};
                        int iq = ws.find_vr1(q1);
                        if (iq >= 0) commit_chain(iq, &st, 1);
                        if (l1_raw.size() < 6144) l1_raw.push_back(L1State{st, step_c});
                    }
                }
            }
            if (r == rn && static_cast<i128>(T) + static_cast<i128>(d0) <= vl128) {
                const i64 q1 = static_cast<i64>(bd.div_exact(static_cast<u64>(T + d0)));
                if (q1 >= 1) {
                    VStep st{T, q1, im1, d_idx, 1};
                    int iq = ws.find_vr1(q1);
                    if (iq >= 0) commit_chain(iq, &st, 1);
                    if (l1_raw.size() < 6144) l1_raw.push_back(L1State{st, step_c});
                }
            }
        };
        if (2 + 1 <= cur_eff_lim()) {
            for (size_t di = 0; di < n_v; ++di) {
                scan_l1_d0(static_cast<int>(di), ws.avail_vals[di], 2);
            }
        }
        if (use_small_r1 && 3 + 1 <= cur_eff_lim() && m1 >= 16ULL) {
            const size_t sr1_lim = std::min<size_t>(sr1.size(), 192);
            for (size_t si = 0; si < sr1_lim; ++si) {
                const uint32_t ri = sr1[si];
                scan_l1_d0(static_cast<int>(ri), ws.vr1[ri].val, 3);
            }
        }
    }

    if (l1_raw.empty() || (best_res.found && best_res.cost <= 3 && best_res.best_pulls() == 0) ||
        std::chrono::steady_clock::now() >= deadline) return best_res;

    // Deduplicate & select top 256 Layer-1 states (lowest cost, then smallest q1)
    std::sort(l1_raw.begin(), l1_raw.end(), [](const L1State& a, const L1State& b) {
        if (a.cost != b.cost) return a.cost < b.cost;
        return a.st1.q < b.st1.q;
    });
    static constexpr size_t K_L1 = 256;
    std::vector<L1State> l1;
    l1.reserve(K_L1);
    std::unordered_set<i64> seen_l1;
    seen_l1.reserve(K_L1 * 2 + 32);
    for (const auto& s : l1_raw) {
        if (l1.size() >= K_L1) break;
        if (s.cost + 1 <= cur_eff_lim() && seen_l1.insert(s.st1.q).second) l1.push_back(s);
    }
    if (l1.empty()) return best_res;

    // ------------------------------------------------------------------------
    // Layer 2: s1 -> s2 (d1 in {0} U V U small_R1 via L1 TargetRemSet, top 512 s2 states)
    // ------------------------------------------------------------------------
    std::vector<L2State> l2_raw;
    l2_raw.reserve(4096);

    for (size_t mi = 0; mi < n_m; ++mi) {
        if ((mi & 15U) == 0U && std::chrono::steady_clock::now() >= deadline) break;
        const BarrettDiv& bd = ws.m_list[mi];
        const u64 m2 = bd.m;
        const i64 im2 = static_cast<i64>(m2);
        const int lim2 = cur_eff_lim();

        ws.rem_set.reset();
        for (size_t si = 0; si < l1.size(); ++si) {
            const L1State& s = l1[si];
            const i64 q1 = s.st1.q;
            if (s.cost + 1 <= lim2 && static_cast<u64>(q1) > m2 && bd.rem(static_cast<u64>(q1)) == 0ULL) {
                const i64 q2 = q1 / im2;
                VStep st2{q1, q2, im2, -1, 0};
                int iq2 = ws.find_vr1(q2);
                if (iq2 >= 0) {
                    VStep ch[2] = {s.st1, st2};
                    commit_chain(iq2, ch, 2);
                }
                if (s.cost + 2 <= lim2 && l2_raw.size() < 8192) {
                    l2_raw.push_back(L2State{st2, static_cast<uint16_t>(si), static_cast<uint8_t>(s.cost + 1)});
                }
            }
            if (s.cost + 1 <= lim2 && static_cast<i128>(q1) * static_cast<i128>(im2) <= vl128) {
                const i64 q2 = q1 * im2;
                VStep st2{q1, q2, im2, -1, 3};
                int iq2 = ws.find_vr1(q2);
                if (iq2 >= 0) {
                    VStep ch[2] = {s.st1, st2};
                    commit_chain(iq2, ch, 2);
                }
                if (s.cost + 2 <= lim2 && m2 <= 256ULL && l2_raw.size() < 8192) {
                    l2_raw.push_back(L2State{st2, static_cast<uint16_t>(si), static_cast<uint8_t>(s.cost + 1)});
                }
            }
            if (s.cost + 2 <= lim2) {
                const u64 uq = static_cast<u64>(q1);
                const u64 rp = bd.rem(uq);
                const u64 rn = (rp == 0ULL) ? 0ULL : (m2 - rp);
                ws.rem_set.insert(rp, static_cast<uint16_t>(si), 0);
                ws.rem_set.insert(rn, static_cast<uint16_t>(si), 1);
            }
        }
        if (ws.rem_set.n_items == 0U) continue;

        auto probe_l2_d1 = [&](int d_idx, i64 d1, uint8_t add_c) {
            const u64 r = bd.rem(static_cast<u64>(d1));
            ws.rem_set.probe(r, [&](uint16_t si, uint8_t sign) {
                const L1State& s = l1[si];
                const i64 q1 = s.st1.q;
                const int el = cur_eff_lim();
                if (s.cost + add_c > el) return;
                if (sign == 0) {
                    if (d1 < q1) {
                        const i64 q2 = static_cast<i64>(bd.div_exact(static_cast<u64>(q1 - d1)));
                        if (q2 >= 1) {
                            VStep st2{q1, q2, im2, d_idx, 0};
                            int iq2 = ws.find_vr1(q2);
                            if (iq2 >= 0) { VStep ch[2] = {s.st1, st2}; commit_chain(iq2, ch, 2); }
                            if (s.cost + add_c + 1 <= el && l2_raw.size() < 8192) {
                                l2_raw.push_back(L2State{st2, si, static_cast<uint8_t>(s.cost + add_c)});
                            }
                        }
                    } else if (d1 > q1) {
                        const i64 q2 = static_cast<i64>(bd.div_exact(static_cast<u64>(d1 - q1)));
                        if (q2 >= 1) {
                            VStep st2{q1, q2, im2, d_idx, 2};
                            int iq2 = ws.find_vr1(q2);
                            if (iq2 >= 0) { VStep ch[2] = {s.st1, st2}; commit_chain(iq2, ch, 2); }
                            if (s.cost + add_c + 1 <= el && l2_raw.size() < 8192) {
                                l2_raw.push_back(L2State{st2, si, static_cast<uint8_t>(s.cost + add_c)});
                            }
                        }
                    }
                } else {
                    const i128 p128 = static_cast<i128>(q1) + static_cast<i128>(d1);
                    if (p128 <= vl128) {
                        const i64 q2 = static_cast<i64>(bd.div_exact(static_cast<u64>(p128)));
                        if (q2 >= 1) {
                            VStep st2{q1, q2, im2, d_idx, 1};
                            int iq2 = ws.find_vr1(q2);
                            if (iq2 >= 0) { VStep ch[2] = {s.st1, st2}; commit_chain(iq2, ch, 2); }
                            if (s.cost + add_c + 1 <= el && l2_raw.size() < 8192) {
                                l2_raw.push_back(L2State{st2, si, static_cast<uint8_t>(s.cost + add_c)});
                            }
                        }
                    }
                }
            });
        };

        for (size_t di = 0; di < n_v; ++di) probe_l2_d1(static_cast<int>(di), ws.avail_vals[di], 2);
        if (use_small_r1 && m2 >= 16ULL) {
            const size_t sr1_lim = std::min<size_t>(sr1.size(), 192);
            for (size_t si = 0; si < sr1_lim; ++si) {
                const uint32_t ri = sr1[si];
                probe_l2_d1(static_cast<int>(ri), ws.vr1[ri].val, 3);
            }
        }
    }

    if (l2_raw.empty() || (best_res.found && best_res.cost <= 4 && best_res.best_pulls() == 0) ||
        std::chrono::steady_clock::now() >= deadline) return best_res;

    // Deduplicate & keep top 512 Layer-2 states
    std::sort(l2_raw.begin(), l2_raw.end(), [](const L2State& a, const L2State& b) {
        if (a.cost != b.cost) return a.cost < b.cost;
        return a.st2.q < b.st2.q;
    });
    static constexpr size_t K_L2 = 512;
    std::vector<L2State> l2;
    l2.reserve(K_L2);
    std::unordered_set<i64> seen_l2;
    seen_l2.reserve(K_L2 * 2 + 32);
    for (const auto& s : l2_raw) {
        if (l2.size() >= K_L2) break;
        if (s.cost + 1 <= cur_eff_lim() && seen_l2.insert(s.st2.q).second) l2.push_back(s);
    }
    if (l2.empty()) return best_res;

    // ------------------------------------------------------------------------
    // Layer 3: s2 -> q3 in VR1 (d2 in {0} U V U small_R1 via L1 TargetRemSet!)
    // ------------------------------------------------------------------------
    for (size_t mi = 0; mi < n_m; ++mi) {
        if ((mi & 15U) == 0U && std::chrono::steady_clock::now() >= deadline) break;
        const BarrettDiv& bd = ws.m_list[mi];
        const u64 m3 = bd.m;
        const i64 im3 = static_cast<i64>(m3);
        const int lim3 = cur_eff_lim();

        ws.rem_set.reset();
        for (size_t si = 0; si < l2.size(); ++si) {
            const L2State& s2 = l2[si];
            const i64 q2 = s2.st2.q;
            if (s2.cost + 1 <= lim3) {
                if (static_cast<u64>(q2) > m3 && bd.rem(static_cast<u64>(q2)) == 0ULL) {
                    const i64 q3 = q2 / im3;
                    int iq3 = ws.find_vr1(q3);
                    if (iq3 >= 0) {
                        VStep st3{q2, q3, im3, -1, 0};
                        VStep ch[3] = {l1[s2.parent_l1].st1, s2.st2, st3};
                        commit_chain(iq3, ch, 3);
                    }
                }
                const i128 q3_div = static_cast<i128>(q2) * static_cast<i128>(im3);
                if (q3_div <= vl128) {
                    int iq3 = ws.find_vr1(static_cast<i64>(q3_div));
                    if (iq3 >= 0) {
                        VStep st3{q2, static_cast<i64>(q3_div), im3, -1, 3};
                        VStep ch[3] = {l1[s2.parent_l1].st1, s2.st2, st3};
                        commit_chain(iq3, ch, 3);
                    }
                }
            }
            if (s2.cost + 2 <= lim3) {
                const u64 uq = static_cast<u64>(q2);
                const u64 rp = bd.rem(uq);
                const u64 rn = (rp == 0ULL) ? 0ULL : (m3 - rp);
                ws.rem_set.insert(rp, static_cast<uint16_t>(si), 0);
                ws.rem_set.insert(rn, static_cast<uint16_t>(si), 1);
            }
        }
        if (ws.rem_set.n_items == 0U) continue;

        auto probe_l3_d2 = [&](int d_idx, i64 d2, uint8_t add_c) {
            const u64 r = bd.rem(static_cast<u64>(d2));
            ws.rem_set.probe(r, [&](uint16_t si, uint8_t sign) {
                const L2State& s2 = l2[si];
                if (s2.cost + add_c > cur_eff_lim()) return;
                const i64 q2 = s2.st2.q;
                if (sign == 0) {
                    if (d2 < q2) {
                        const i64 q3 = static_cast<i64>(bd.div_exact(static_cast<u64>(q2 - d2)));
                        if (q3 >= 1) {
                            int iq3 = ws.find_vr1(q3);
                            if (iq3 >= 0) {
                                VStep st3{q2, q3, im3, d_idx, 0};
                                VStep ch[3] = {l1[s2.parent_l1].st1, s2.st2, st3};
                                commit_chain(iq3, ch, 3);
                            }
                        }
                    } else if (d2 > q2) {
                        const i64 q3 = static_cast<i64>(bd.div_exact(static_cast<u64>(d2 - q2)));
                        if (q3 >= 1) {
                            int iq3 = ws.find_vr1(q3);
                            if (iq3 >= 0) {
                                VStep st3{q2, q3, im3, d_idx, 2};
                                VStep ch[3] = {l1[s2.parent_l1].st1, s2.st2, st3};
                                commit_chain(iq3, ch, 3);
                            }
                        }
                    }
                } else {
                    const i128 p128 = static_cast<i128>(q2) + static_cast<i128>(d2);
                    if (p128 <= vl128) {
                        const i64 q3 = static_cast<i64>(bd.div_exact(static_cast<u64>(p128)));
                        if (q3 >= 1) {
                            int iq3 = ws.find_vr1(q3);
                            if (iq3 >= 0) {
                                VStep st3{q2, q3, im3, d_idx, 1};
                                VStep ch[3] = {l1[s2.parent_l1].st1, s2.st2, st3};
                                commit_chain(iq3, ch, 3);
                            }
                        }
                    }
                }
            });
        };

        for (size_t di = 0; di < n_v; ++di) probe_l3_d2(static_cast<int>(di), ws.avail_vals[di], 2);
        if (use_small_r1 && m3 >= 16ULL) {
            const size_t sr1_lim = std::min<size_t>(sr1.size(), 192);
            for (size_t si = 0; si < sr1_lim; ++si) {
                const uint32_t ri = sr1[si];
                probe_l3_d2(static_cast<int>(ri), ws.vr1[ri].val, 3);
            }
        }
    }

    return best_res;
}

// Combined helper: ALWAYS run fast 3-Step V-Congruence FIRST (< 4 ms, never starved!),
// then Double-R1 Exact Congruence, merging both into pressure-ranked top_k!
static R1CongResult search_r1cong_combined(
    i64 T,
    int cur_cost,
    R1CongWorkspace& ws,
    i64 vl,
    const R1CongOpts& opts,
    std::chrono::steady_clock::time_point deadline,
    int hub_first_use = -1) {

    R1CongResult best;
    best.cost = cur_cost;
    if (opts.enable_step3 && cur_cost >= 4 && std::chrono::steady_clock::now() < deadline) {
        auto s3_dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(18));
        auto r3 = search_step3_vcong(T, best.cost, ws, vl, s3_dl, hub_first_use);
        for (auto& cand : r3.top_k) {
            if (cand.cost < cur_cost) best.add_cand(ws, std::move(cand.steps), true, hub_first_use);
        }
    }
    if (opts.enable_double_r1 && std::chrono::steady_clock::now() < deadline) {
        const int r1_budget = best.found
                                  ? std::min(cur_cost, best.cost + (best.best_pulls() > 0 ? 2 : 1))
                                  : best.cost;
        auto r1 = search_double_r1(T, r1_budget, ws, vl, deadline, hub_first_use);
        for (auto& cand : r1.top_k) {
            if (cand.cost < cur_cost) best.add_cand(ws, std::move(cand.steps), false, hub_first_use);
        }
    }
    return best;
}

// ============================================================================
// 9. Multi-Basin Archive Collector (Tier 1 & Tier 2) + Polish Engine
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

struct ArchivedBasin {
    std::string tag;  // "r1cong_hub", "r1cong_leaf", "r1cong_defer", "polish"
    int ops = INF_INT;
    int half_step = INF_INT;
    int ft_step = INF_INT;
    int peak_live = 48;
    std::vector<Instr> program;
    std::vector<u64> non_target_vals;
    std::vector<u64> non_start_vals;
};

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

struct BasinArchiveCollector {
    static constexpr size_t MAX_RAW_POOL = 64;
    static constexpr size_t TIER1_CAP = 4;
    static constexpr size_t TIER2_CAP = 2;
    static constexpr size_t TOP_K = TIER1_CAP + TIER2_CAP;  // 6 total/puzzle
    static constexpr int TIER1_OPS_SLACK = 10;
    static constexpr int TIER2_OPS_SLACK = 24;
    static constexpr int TIER2_MIN_BEST_LEN = 100;
    static constexpr double MIN_JACCARD_DIFF = 0.20;
    static constexpr size_t MIN_CONG_NEW_VALS = 3;
    std::vector<ArchivedBasin> pool;

    void submit_program(const Puzzle& p, const std::vector<Instr>& prog,
                        const std::string& tag, int ref_best_len, int peak_live = 48) {
        const int ops = static_cast<int>(prog.size());
        const int raw_slack = (ref_best_len >= TIER2_MIN_BEST_LEN) ? (TIER2_OPS_SLACK + 4) : (TIER1_OPS_SLACK + 6);
        if (ops > ref_best_len + raw_slack) return;
        if (!verify_program_exact(p, prog)) return;
        int ft_s = 0, half_s = 0;
        compute_prog_step_metrics(p, prog, ft_s, half_s);
        std::vector<u64> nt_vals, ns_vals;
        extract_sorted_vals_from_prog(p, prog, nt_vals, ns_vals);

        const bool is_near_cong = (tag != "polish" && ops <= ref_best_len + 1);
        for (auto& ex : pool) {
            if (ex.tag != tag) continue;
            const bool too_close = is_near_cong
                                       ? (count_new_vals_sorted(ns_vals, ex.non_start_vals) < MIN_CONG_NEW_VALS &&
                                          count_new_vals_sorted(ex.non_start_vals, ns_vals) < MIN_CONG_NEW_VALS)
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
            const bool cong_near_eq = (b.tag != "polish" && b.ops <= best_len + 1 && new_ns >= MIN_CONG_NEW_VALS);
            if ((b.ops <= best_len + TIER1_OPS_SLACK && jdiff >= MIN_JACCARD_DIFF) || cong_near_eq) {
                tier1_eligible.push_back(&b);
            } else if (best_len >= TIER2_MIN_BEST_LEN &&
                       jdiff >= MIN_JACCARD_DIFF &&
                       b.ops <= best_len + TIER2_OPS_SLACK &&
                       (b.half_step <= best_half - 3 || b.ft_step <= best_ft - 4 ||
                        (b.tag != "polish" && b.ops <= best_len + 18 && jdiff >= 0.30))) {
                tier2_eligible.push_back(&b);
            }
        }
        std::sort(tier1_eligible.begin(), tier1_eligible.end(), [R](const ArchivedBasin* a, const ArchivedBasin* b) {
            if (a->ops != b->ops) return a->ops < b->ops;
            const bool a_lowp = (a->peak_live <= R - 1);
            const bool b_lowp = (b->peak_live <= R - 1);
            if (a_lowp != b_lowp) return a_lowp > b_lowp;
            const bool a_hub = (a->tag == "r1cong_hub");
            const bool b_hub = (b->tag == "r1cong_hub");
            if (a_hub != b_hub) return a_hub > b_hub;
            if (a->half_step != b->half_step) return a->half_step < b->half_step;
            return a->tag < b->tag;
        });

        auto is_distinct_from_selected = [&](const ArchivedBasin* cand) -> bool {
            const bool cand_near_cong = (cand->tag != "polish" && cand->ops <= best_len + 1);
            for (const auto& s : selected) {
                if (cand_near_cong) {
                    if (count_new_vals_sorted(cand->non_start_vals, s.non_start_vals) < MIN_CONG_NEW_VALS) {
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

        static const char* TAG_ORDER[4] = {"r1cong_hub", "r1cong_leaf", "r1cong_defer", "polish"};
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
    int remat_wins = 0;
    int anchor_wins = 0;
    int leaf_r1_wins = 0;
    int hub_r1_wins = 0;
    int step3_wins = 0;
    int defer_wins = 0;
    int polish_wins = 0;
    std::string best_tag = "none";
    std::vector<ArchivedBasin> archived_basins;
};

// ============================================================================
// 10. Upgrade 3: Pass A (Cascading 1-Exit Hubs + Leaves),
//     Pass B (Heavy-Deferral Basin Escape), Pass C (Polish + Final Pass A)
// ============================================================================

static void run_pass_a_cascade(
    const Puzzle& p,
    std::vector<DagNode>& D_work,
    int& cur_compiled_len,
    std::vector<int>& cur_topo_order,
    std::vector<i64>& cur_anchor_vals,
    const std::string& override_tag, // empty => use "r1cong_hub" / "r1cong_leaf"
    const R1CongOpts& opts,
    ThreadContext& ctx,
    FastRng& rng,
    std::chrono::steady_clock::time_point deadline,
    int max_sweeps,
    std::vector<Instr>& P_best,
    int& best_len,
    std::string& best_source_tag,
    OptOutcome& outcome,
    BasinArchiveCollector& archive_collector) {

    if (D_work.empty() || std::chrono::steady_clock::now() >= deadline) return;
    const int n_sv = static_cast<int>(p.starting_values.size());
    const i64 vl = p.value_limit;

    auto commit_cand = [&](const std::vector<DagNode>& raw_cand, const std::string& move_tag,
                           bool is_hub, bool is_step3) -> bool {
        auto try_schedule_dag = [&](std::vector<DagNode> cand_dag, bool allow_rewrite) -> bool {
            if (cand_dag.empty()) return false;
            if (allow_rewrite) {
                auto rw = algebraic_rewrite_dag(p, cand_dag);
                if (!rw.empty() && rw.size() < cand_dag.size()) cand_dag = std::move(rw);
            }
            const int dag_ops = static_cast<int>(cand_dag.size()) - n_sv;
            if (dag_ops >= cur_compiled_len) return false;

            // Allow up to min(4, best_len - dag_ops - 1) remat clones for strict wins
            // (and up to cur_compiled_len so equal/near-equal basins can be archived for CP-SAT v4!)
            const int remat_bgt = std::min(best_len + 1, cur_compiled_len);
            ScheduleResult sr = schedule_dag_to_48_remat(
                p, cand_dag, rng.next(), remat_bgt, opts.enable_remat, true, true, cur_anchor_vals);
            if (!sr.valid || !verify_program_exact(p, sr.program)) return false;

            const int new_len = static_cast<int>(sr.program.size());
            if (opts.debug_stats) {
                std::cerr << "    [commit_cand] " << move_tag << " dedup=" << allow_rewrite
                          << " dag_ops=" << dag_ops << " compiled=" << new_len
                          << " cur=" << cur_compiled_len << " peak=" << sr.peak_live
                          << " spill=" << sr.used_spill << " anchor=" << sr.used_anchor
                          << " remat=" << sr.remat_clones << "\n";
            }
            const std::string eff_tag = override_tag.empty() ? move_tag : override_tag;
            if (new_len <= best_len + 1) {
                archive_collector.submit_program(p, sr.program, eff_tag, best_len, sr.peak_live);
            }

            if (new_len < cur_compiled_len) {
                // Keep the scheduled DAG (preserving remat clones if any!) so subsequent sweeps stay <= 48 live!
                if (sr.remat_clones > 0 && !sr.sched_dag.empty()) {
                    D_work = std::move(sr.sched_dag);
                } else {
                    D_work = std::move(cand_dag);
                }
                cur_compiled_len = new_len;
                cur_topo_order = std::move(sr.topo_order);
                if (new_len < best_len) {
                    if (!P_best.empty()) {
                        archive_collector.submit_program(
                            p, P_best, best_source_tag == "none" ? "polish" : best_source_tag, new_len);
                    }
                    P_best = sr.program;
                    best_len = new_len;
                    best_source_tag = eff_tag;
                    cur_anchor_vals = extract_chronological_anchor_values(p, P_best);
                    if (sr.remat_clones > 0) ++outcome.remat_wins;
                    if (sr.used_anchor) ++outcome.anchor_wins;
                    if (override_tag == "r1cong_defer") {
                        ++outcome.defer_wins;
                    } else if (is_step3) {
                        ++outcome.step3_wins;
                    } else if (is_hub) {
                        ++outcome.hub_r1_wins;
                    } else {
                        ++outcome.leaf_r1_wins;
                    }
                }
                return true;
            }
            return false;
        };

        auto pruned_dedup = prune_and_dedup_dag(p, raw_cand);
        if (try_schedule_dag(pruned_dedup, true)) return true;

        auto pruned_dce = prune_dag_only_dce(p, raw_cand);
        if (!pruned_dce.empty() && pruned_dce.size() != pruned_dedup.size()) {
            if (try_schedule_dag(std::move(pruned_dce), false)) return true;
        }
        return false;
    };

    // Helper: select up to Top-K (K = 4) distinct ranked candidates from rr.top_k,
    // guaranteeing the best zero-pull candidate is included alongside shortest-DAG candidates!
    auto select_top_k_indices = [](const std::vector<R1CongCand>& top_k, int max_cost_excl) -> std::vector<size_t> {
        static constexpr size_t K_COMPILE = 4;
        std::vector<size_t> chosen;
        chosen.reserve(K_COMPILE);
        bool have_zero_pull = false;
        for (size_t i = 0; i < top_k.size() && chosen.size() < K_COMPILE; ++i) {
            if (top_k[i].cost >= max_cost_excl) continue;
            chosen.push_back(i);
            if (top_k[i].dead_before_peak_pulls == 0) have_zero_pull = true;
        }
        if (!have_zero_pull && chosen.size() == K_COMPILE) {
            for (size_t i = chosen.back() + 1; i < top_k.size(); ++i) {
                if (top_k[i].cost < max_cost_excl && top_k[i].dead_before_peak_pulls == 0) {
                    chosen[K_COMPILE - 1] = i;
                    break;
                }
            }
        }
        return chosen;
    };

    // Helper: compute exact per-node liveness metadata (node_first_step, node_last_step,
    // bottleneck peak window [peak_lo, peak_hi] where live >= R - 2) on current schedule!
    auto build_pressure_sets = [&](DagLivenessMeta& lmeta_out, int& tight_lo, int& tight_hi,
                                   std::unordered_set<i64>& bad_vals_out) {
        bad_vals_out.clear();
        tight_lo = 0; tight_hi = -1;
        lmeta_out = compute_dag_liveness_meta(p, D_work, cur_topo_order);
        if (lmeta_out.valid && lmeta_out.peak_hi >= 0) {
            tight_lo = lmeta_out.peak_lo;
            tight_hi = lmeta_out.peak_hi;
            bad_vals_out = lmeta_out.dead_before_peak_vals;
        }
    };

    std::unordered_set<i64> tried_hub_vals;
    std::unordered_set<i64> tried_leaf_vals;

    for (int sweep = 0; sweep < max_sweeps && std::chrono::steady_clock::now() < deadline; ++sweep) {
        bool any_imp = false;
        DagLivenessMeta cur_lmeta;
        int tight_lo = 0, tight_hi = -1;
        std::unordered_set<i64> bad_vals;
        build_pressure_sets(cur_lmeta, tight_lo, tight_hi, bad_vals);
        const bool high_pressure = cur_lmeta.valid && tight_hi >= 0;

        auto run_leaves_tier = [&](int min_excl, int max_excl) {
            if (std::chrono::steady_clock::now() >= deadline) return;
            DagInfo info = analyze_dag(p, D_work);
            struct LeafCand { i64 val; int excl; };
            std::vector<LeafCand> leaves;
            for (int k = 0; k < info.NT; ++k) {
                if (info.excl_cost[k] >= min_excl && info.excl_cost[k] <= max_excl && info.tnode[k] >= n_sv) {
                    leaves.push_back(LeafCand{info.targets[k], info.excl_cost[k]});
                }
            }
            std::sort(leaves.begin(), leaves.end(), [](const LeafCand& a, const LeafCand& b) {
                if (a.excl != b.excl) return a.excl > b.excl;
                return a.val > b.val;
            });

            for (const auto& lc : leaves) {
                if (std::chrono::steady_clock::now() >= deadline) break;
                if (tried_leaf_vals.count(lc.val)) continue;
                int tidx = -1;
                for (int k = 0; k < info.NT; ++k) {
                    if (info.targets[k] == lc.val) { tidx = k; break; }
                }
                if (tidx < 0 || info.excl_cost[tidx] < min_excl || info.tnode[tidx] < n_sv) continue;
                tried_leaf_vals.insert(lc.val);

                const int orig_tn = info.tnode[tidx];
                std::vector<DagNode> d_base;
                std::vector<i64> missing;
                drop_nodes_and_prune(D_work, info, {orig_tn}, d_base, missing);
                if (missing.size() != 1 || missing[0] != lc.val) continue;

                auto try_leaf_subset = [&](const std::vector<int>* sub_ids, int ms_lim) -> bool {
                    ctx.r1_ws.build_from_dag(d_base, vl, sub_ids, high_pressure ? &bad_vals : nullptr,
                                             cur_lmeta.valid ? &cur_lmeta : nullptr);
                    auto t_l0 = std::chrono::steady_clock::now();
                    auto l_dl = std::min(deadline, t_l0 + std::chrono::milliseconds(ms_lim));
                    auto rr = search_r1cong_combined(lc.val, info.excl_cost[tidx], ctx.r1_ws, vl, opts, l_dl, -1);
                    if (opts.debug_stats && (info.excl_cost[tidx] >= 7 || rr.found)) {
                        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l0).count();
                        std::cerr << "  [LEAF] " << p.id << " bits=" << bitlen64(lc.val)
                                  << " excl=" << info.excl_cost[tidx] << " zone=" << (sub_ids != nullptr)
                                  << " nv=" << ctx.r1_ws.n_v << " nvr1=" << ctx.r1_ws.vr1.size()
                                  << " found=" << rr.found << " cost=" << rr.cost
                                  << " pulls=" << rr.best_pulls()
                                  << " topk=" << rr.top_k.size() << " s3=" << rr.from_step3
                                  << " ms=" << ms << "\n";
                    }
                    if (!rr.found) return false;
                    auto top_idxs = select_top_k_indices(rr.top_k, info.excl_cost[tidx]);
                    for (size_t ti : top_idxs) {
                        const auto& rc = rr.top_k[ti];
                        std::vector<DagNode> cand = d_base;
                        if (append_repair_to_dag(cand, rc.steps, vl) &&
                            commit_cand(cand, "r1cong_leaf", false, rc.from_step3)) {
                            return true;
                        }
                    }
                    return false;
                };

                bool committed = false;
                if (high_pressure) {
                    const int orig_step = (orig_tn < static_cast<int>(cur_lmeta.node_first_step.size()))
                                              ? cur_lmeta.node_first_step[static_cast<size_t>(orig_tn)]
                                              : orig_tn - n_sv;
                    // Zone 1: Early-zone (nodes before tight_lo -> dies BEFORE the 48/48 bottleneck!)
                    if (orig_step < tight_lo && tight_lo >= 40) {
                        std::vector<int> early_ids;
                        early_ids.reserve(d_base.size());
                        for (int id = 0; id < static_cast<int>(d_base.size()); ++id) {
                            if (id < n_sv) { early_ids.push_back(id); continue; }
                            auto it_sp = cur_lmeta.val_span.find(static_cast<i64>(d_base[static_cast<size_t>(id)].val));
                            if (it_sp == cur_lmeta.val_span.end() || it_sp->second.first <= tight_lo + 12) {
                                early_ids.push_back(id);
                            }
                        }
                        if (early_ids.size() >= static_cast<size_t>(n_sv + 20) &&
                            early_ids.size() + 12 < d_base.size()) {
                            committed = try_leaf_subset(&early_ids, 110);
                        }
                    }
                    // Zone 2: Late-zone (nodes alive during peak or born after tight_lo -> 0 dead-before-peak pulls!)
                    if (!committed && !bad_vals.empty() && std::chrono::steady_clock::now() < deadline) {
                        std::vector<int> psafe_ids;
                        psafe_ids.reserve(d_base.size());
                        for (int id = 0; id < static_cast<int>(d_base.size()); ++id) {
                            if (id < n_sv || !bad_vals.count(static_cast<i64>(d_base[static_cast<size_t>(id)].val))) {
                                psafe_ids.push_back(id);
                            }
                        }
                        if (psafe_ids.size() >= static_cast<size_t>(n_sv + 16) &&
                            psafe_ids.size() + 8 < d_base.size()) {
                            committed = try_leaf_subset(&psafe_ids, 110);
                        }
                    }
                }
                // Full d_base pass (with liveness-ranked Top-K=4 compilation + dag_scheduler v2!)
                if (!committed && std::chrono::steady_clock::now() < deadline) {
                    committed = try_leaf_subset(nullptr, 260);
                }
                if (committed) {
                    any_imp = true;
                    tried_hub_vals.clear();
                    tried_leaf_vals.clear();
                    info = analyze_dag(p, D_work);
                    build_pressure_sets(cur_lmeta, tight_lo, tight_hi, bad_vals);
                }
            }
        };

        // --------------------------------------------------------------------
        // Step A1: Exclusive Target Leaves (excl >= 6, then excl == 5) FIRST!
        // Leaves have 0 downstream consumers => almost always 0-spill!
        // --------------------------------------------------------------------
        run_leaves_tier(5, INF_INT);

        // --------------------------------------------------------------------
        // Step A2: Deduplicated 1-Exit Bottleneck Hubs (deps >= 2, priv >= 5)
        // Strictly cycle-safe: V_avail = cone.v_safe_ids (outside cone U descendants)!
        // Includes liveness-ranked Top-K=4 compilation + dag_scheduler v2!
        // --------------------------------------------------------------------
        if (opts.enable_hubs && std::chrono::steady_clock::now() < deadline) {
            DagInfo info = analyze_dag(p, D_work);
            struct HubCand { int u, priv, deps; i64 val; u128 mask; };
            std::vector<HubCand> raw_hubs;
            for (int u = n_sv; u < info.N; ++u) {
                int deps = popcount128(info.reach_mask[u]);
                if (deps < 2) continue;
                PostDomCone cone = compute_post_dom_cone(D_work, info, u);
                if (cone.dom_gain >= 5) {
                    raw_hubs.push_back(HubCand{
                        u, cone.dom_gain, deps,
                        static_cast<i64>(D_work[static_cast<size_t>(u)].val),
                        info.reach_mask[u]
                    });
                }
            }
            std::sort(raw_hubs.begin(), raw_hubs.end(), [](const HubCand& a, const HubCand& b) {
                if (a.priv != b.priv) return a.priv > b.priv;
                if (a.deps != b.deps) return a.deps > b.deps;
                return a.val > b.val;
            });

            std::vector<HubCand> hubs;
            std::vector<u128> seen_masks;
            for (const auto& hc : raw_hubs) {
                bool dup_mask = false;
                for (u128 m : seen_masks) if (m == hc.mask) { dup_mask = true; break; }
                if (dup_mask) continue;
                seen_masks.push_back(hc.mask);
                hubs.push_back(hc);
                if (hubs.size() >= 16) break;
            }

            for (const auto& hc : hubs) {
                if (std::chrono::steady_clock::now() >= deadline) break;
                if (tried_hub_vals.count(hc.val)) continue;
                int cur_u = -1;
                for (int u = n_sv; u < static_cast<int>(D_work.size()); ++u) {
                    if (static_cast<i64>(D_work[static_cast<size_t>(u)].val) == hc.val) { cur_u = u; break; }
                }
                if (cur_u < n_sv) continue;
                PostDomCone cone = compute_post_dom_cone(D_work, info, cur_u);
                if (cone.dom_gain < 5 || cone.deps < 2) continue;
                tried_hub_vals.insert(hc.val);

                // Compute earliest consumer step of hub cur_u on current schedule
                int hub_first_use = -1;
                if (cur_lmeta.valid) {
                    int min_cs = INF_INT;
                    for (int w = n_sv; w < static_cast<int>(D_work.size()); ++w) {
                        if (D_work[static_cast<size_t>(w)].p1 == cur_u || D_work[static_cast<size_t>(w)].p2 == cur_u) {
                            if (w < static_cast<int>(cur_lmeta.node_first_step.size())) {
                                min_cs = std::min(min_cs, cur_lmeta.node_first_step[static_cast<size_t>(w)]);
                            }
                        }
                    }
                    if (min_cs < INF_INT) hub_first_use = min_cs;
                }

                auto try_hub_with_subset = [&](const std::vector<int>& v_ids, int ms_lim) -> bool {
                    ctx.r1_ws.build_from_dag(D_work, vl, &v_ids, high_pressure ? &bad_vals : nullptr,
                                             cur_lmeta.valid ? &cur_lmeta : nullptr);
                    auto t_h0 = std::chrono::steady_clock::now();
                    auto h_dl = std::min(deadline, t_h0 + std::chrono::milliseconds(ms_lim));
                    auto rr = search_r1cong_combined(hc.val, cone.dom_gain, ctx.r1_ws, vl, opts, h_dl, hub_first_use);
                    if (opts.debug_stats && (cone.dom_gain >= 8 || rr.found)) {
                        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_h0).count();
                        std::cerr << "  [HUB] " << p.id << " u=" << cur_u << " bits=" << bitlen64(hc.val)
                                  << " priv=" << cone.dom_gain << " deps=" << cone.deps
                                  << " nv=" << ctx.r1_ws.n_v << " nvr1=" << ctx.r1_ws.vr1.size()
                                  << " found=" << rr.found << " cost=" << rr.cost
                                  << " pulls=" << rr.best_pulls()
                                  << " topk=" << rr.top_k.size() << " ms=" << ms << "\n";
                    }
                    if (!rr.found) return false;
                    auto top_idxs = select_top_k_indices(rr.top_k, cone.dom_gain);
                    for (size_t ti : top_idxs) {
                        const auto& rc = rr.top_k[ti];
                        auto cand = splice_single_dom_collapse(p, D_work, cone, rc.steps);
                        if (!cand.empty() && commit_cand(cand, "r1cong_hub", true, rc.from_step3)) {
                            return true;
                        }
                    }
                    return false;
                };

                bool committed = false;
                if (high_pressure && !bad_vals.empty()) {
                    std::vector<int> v_psafe;
                    v_psafe.reserve(cone.v_safe_ids.size());
                    for (int w : cone.v_safe_ids) {
                        if (w < n_sv || !bad_vals.count(static_cast<i64>(D_work[static_cast<size_t>(w)].val))) {
                            v_psafe.push_back(w);
                        }
                    }
                    if (v_psafe.size() >= static_cast<size_t>(n_sv + 16) &&
                        v_psafe.size() + 8 < cone.v_safe_ids.size()) {
                        committed = try_hub_with_subset(v_psafe, 140);
                    }
                }
                if (!committed && std::chrono::steady_clock::now() < deadline) {
                    committed = try_hub_with_subset(cone.v_safe_ids, 200);
                }
                if (!committed && std::chrono::steady_clock::now() < deadline) {
                    std::vector<int> v_early;
                    v_early.reserve(cone.v_safe_ids.size());
                    for (int w : cone.v_safe_ids) {
                        if (w < n_sv || w <= cur_u + 24) v_early.push_back(w);
                    }
                    if (v_early.size() >= static_cast<size_t>(n_sv + 12) &&
                        v_early.size() + 12 < cone.v_safe_ids.size()) {
                        committed = try_hub_with_subset(v_early, 100);
                    }
                }
                if (committed) {
                    any_imp = true;
                    tried_hub_vals.clear();
                    tried_leaf_vals.clear();
                    info = analyze_dag(p, D_work);
                    build_pressure_sets(cur_lmeta, tight_lo, tight_hi, bad_vals);
                }
            }
        }

        // --------------------------------------------------------------------
        // Step A3: Remaining Exclusive Target Leaves (excl == 4)
        // --------------------------------------------------------------------
        run_leaves_tier(4, 4);

        if (!any_imp) break;
    }
}

static void polish_basin_full(
    const Puzzle& p,
    std::vector<DagNode> D_work,
    const std::string& basin_tag,
    const R1CongOpts& opts,
    ThreadContext& ctx,
    FastRng& rng,
    std::chrono::steady_clock::time_point basin_deadline,
    std::vector<Instr>& P_best,
    int& best_len,
    std::string& best_source_tag,
    std::vector<i64>& cur_anchor_vals,
    OptOutcome& outcome,
    BasinArchiveCollector& archive_collector,
    std::vector<DagNode>* out_final_dag = nullptr) {

    if (D_work.empty() || std::chrono::steady_clock::now() >= basin_deadline) return;
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int R = p.registers;

    auto record_global_win = [&](const std::vector<Instr>& prog, int remat_clones, bool used_anchor,
                                 const std::string& tag) {
        if (!P_best.empty()) {
            archive_collector.submit_program(
                p, P_best, best_source_tag == "none" ? "polish" : best_source_tag, static_cast<int>(prog.size()));
        }
        P_best = prog;
        best_len = static_cast<int>(P_best.size());
        best_source_tag = tag;
        cur_anchor_vals = extract_chronological_anchor_values(p, P_best);
        if (remat_clones > 0) ++outcome.remat_wins;
        if (used_anchor) ++outcome.anchor_wins;
        if (tag == "r1cong_defer") ++outcome.defer_wins;
        else ++outcome.polish_wins;
    };

    D_work = prune_and_dedup_dag(p, D_work);
    if (D_work.empty()) return;
    {
        auto rw = algebraic_rewrite_dag(p, D_work);
        if (!rw.empty() && rw.size() < D_work.size()) D_work = std::move(rw);
    }

    ScheduleResult cur_sr = schedule_dag_to_48_remat(
        p, D_work, rng.next(), best_len + 10, opts.enable_remat, true, true, cur_anchor_vals);
    if (!cur_sr.valid) return;
    if (static_cast<int>(cur_sr.program.size()) < best_len && verify_program_exact(p, cur_sr.program)) {
        record_global_win(cur_sr.program, cur_sr.remat_clones, cur_sr.used_anchor, basin_tag);
    }
    std::vector<Instr> basin_best_prog = cur_sr.program;
    int basin_best_len = static_cast<int>(basin_best_prog.size());
    int basin_best_peak = cur_sr.peak_live;
    std::vector<i64> basin_anchor_vals = extract_chronological_anchor_values(p, basin_best_prog);
    archive_collector.submit_program(p, basin_best_prog, basin_tag, best_len, cur_sr.peak_live);

    int cur_compiled_len = static_cast<int>(cur_sr.program.size());
    int cur_peak_live = cur_sr.peak_live;
    std::vector<int> cur_topo_order = std::move(cur_sr.topo_order);
    std::vector<DagNode> cur_sched_dag = (cur_sr.remat_clones > 0) ? std::move(cur_sr.sched_dag) : std::vector<DagNode>{};
    static std::atomic<u64> g_snap_counter{1000ULL};
    u64 dag_version = g_snap_counter.fetch_add(1ULL, std::memory_order_relaxed);
    u64 snap_ver_local = 0;
    int edits_since_snap = 999;
    u64 prof_version = 0;
    DagPressureProfile cur_prof;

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
        int max_allowed = (allow_sa || force_uncement_lateral) ? (cur_compiled_len + 1) : cur_compiled_len;
        if (dag_ops > max_allowed) return false;

        int remat_budget = (dag_ops <= best_len - 2)
                               ? (best_len - 1)
                               : ((allow_sa || force_uncement_lateral) ? max_allowed : (cur_compiled_len - 1));
        ScheduleResult sr = schedule_dag_to_48_remat(
            p, pruned, rng.next(), remat_budget, opts.enable_remat, true, true, basin_anchor_vals);
        if (!sr.valid || !verify_program_exact(p, sr.program)) return false;

        int new_len = static_cast<int>(sr.program.size());
        if (sr.used_spill && new_len > dag_ops && new_len >= cur_compiled_len) spilled_worse_out = true;

        if (new_len < basin_best_len) {
            basin_best_prog = sr.program;
            basin_best_len = new_len;
            basin_best_peak = sr.peak_live;
        }
        if (new_len < best_len) {
            record_global_win(sr.program, sr.remat_clones, sr.used_anchor, basin_tag);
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
            basin_anchor_vals = extract_chronological_anchor_values(p, sr.program);
            dag_version = g_snap_counter.fetch_add(1ULL, std::memory_order_relaxed);
            ++edits_since_snap;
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
        return rr.found && eval_topk(rr.top_k, builder, T_temp, allow_sa, false, imp, spw);
    };

    auto try_single_dom = [&](int u, const DagInfo& info, double T_temp, bool allow_sa,
                              std::chrono::steady_clock::time_point dl, bool thorough) -> bool {
        PostDomCone cone = compute_post_dom_cone(D_work, info, u);
        if (cone.dom_gain < 3) return false;
        const i64 u_val = static_cast<i64>(D_work[static_cast<size_t>(u)].val);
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
        for (int u = 0; u < di.N; ++u) if (static_cast<i64>(d[static_cast<size_t>(u)].val) == v) return popcount128(di.reach_mask[u]);
        return INF_INT;
    };

    auto try_detach = [&](int u, const DagInfo& info, int max_r, double T_temp, bool allow_sa,
                          bool allow_lat, std::chrono::steady_clock::time_point dl) -> bool {
        if (!opts.enable_detach_flip || u < n_sv || u >= info.N || !info.is_target_node[u]) return false;
        int old_d = popcount128(info.reach_mask[u]);
        i64 u_val = static_cast<i64>(D_work[static_cast<size_t>(u)].val);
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
    if (rem_sec <= 0.02) {
        if (out_final_dag) *out_final_dag = std::move(D_work);
        return;
    }

    const auto sweep_dl = now_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                       std::chrono::duration<double>(rem_sec * 0.45));

    // Quick DomCone + Parasitic Chokepoint + Move 5 Sweep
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
        for (size_t i = 0; i < std::min<size_t>(dcands.size(), 10) && std::chrono::steady_clock::now() < sweep_dl; ++i) {
            if (dcands[i].u >= static_cast<int>(D_work.size())) continue;
            u64 vb = dag_version;
            auto sdl = std::min(sweep_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(200));
            try_single_dom(dcands[i].u, info, 0.0, false, sdl, false);
            if (dag_version != vb) { info = analyze_dag(p, D_work); break; }
        }
    }

    if (opts.enable_chokepoint && std::chrono::steady_clock::now() < sweep_dl) {
        DagInfo info = analyze_dag(p, D_work);
        auto clusters = find_parasitic_clusters(info);
        for (size_t ci = 0; ci < std::min<size_t>(clusters.size(), 5) && std::chrono::steady_clock::now() < sweep_dl; ++ci) {
            u64 vb = dag_version;
            auto sdl = std::min(sweep_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(350));
            try_choke(clusters[ci], info, 0.0, false, sdl);
            if (dag_version != vb) break;
        }
    }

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
        for (size_t i = 0; i < std::min<size_t>(lcands.size(), 4) && std::chrono::steady_clock::now() < sweep_dl; ++i) {
            if (lcands[i].u >= static_cast<int>(D_work.size())) continue;
            u64 vb = dag_version;
            auto sdl = std::min(sweep_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(300));
            try_detach(lcands[i].u, info, 5, 0.0, false, true, sdl);
            if (dag_version != vb) break;
        }
    }

    // Short Adaptive SA Polish (--sa-iters, default 120)
    const int max_iters = std::max(0, opts.sa_iters);
    const double T_start = 1.0, T_end = 0.05;
    int stag = 0;
    u64 last_ver = 0;
    std::unordered_set<i64> tried_m1, tried_m2, tried_m5;
    std::unordered_set<u64> tried_choke;

    for (int iter = 0; iter < max_iters && std::chrono::steady_clock::now() < basin_deadline; ++iter) {
        if (dag_version != last_ver) {
            tried_m1.clear(); tried_m2.clear(); tried_m5.clear(); tried_choke.clear();
            last_ver = dag_version;
        }
        if (stag >= 30) break;

        double frac = static_cast<double>(iter) / std::max(1, max_iters - 1);
        double T_temp = T_start * std::pow(T_end / T_start, frac);
        const auto move_dl = std::min(basin_deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(350));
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
            std::vector<std::pair<int, int>> cands;
            for (int u = n_sv; u < info.N; ++u) {
                if (tried_m2.count(static_cast<i64>(D_work[static_cast<size_t>(u)].val))) continue;
                PostDomCone c = compute_post_dom_cone(D_work, info, u);
                if (c.dom_gain >= 3) cands.push_back({u, c.dom_gain * c.dom_gain + c.deps * 4});
            }
            if (!cands.empty()) {
                int tw = 0; for (auto& cw : cands) tw += cw.second;
                int pick = rng.randint(0, std::max(0, tw - 1)), cu = cands[0].first;
                for (auto& cw : cands) { pick -= cw.second; if (pick < 0) { cu = cw.first; break; } }
                tried_m2.insert(static_cast<i64>(D_work[static_cast<size_t>(cu)].val));
                try_single_dom(cu, info, T_temp, true, move_dl, false);
            }
        } else if (opts.enable_detach_flip) {
            DagInfo info = analyze_dag(p, D_work);
            std::vector<std::pair<int, int>> cands;
            for (int k = 0; k < info.NT; ++k) {
                int u = info.tnode[k];
                if (u < n_sv || info.excl_cost[k] != 0 || tried_m5.count(static_cast<i64>(D_work[static_cast<size_t>(u)].val))) continue;
                int nr = popcount128(info.reach_mask[u]) - 1;
                if (nr < 1 || nr > 6) continue;
                PostDomCone c = compute_post_dom_cone(D_work, info, u);
                if (c.dom_gain >= 5) cands.push_back({u, c.dom_gain * c.dom_gain + (7 - nr) * 8});
            }
            if (!cands.empty()) {
                int tw = 0; for (auto& cw : cands) tw += cw.second;
                int pick = rng.randint(0, std::max(0, tw - 1)), cu = cands[0].first;
                for (auto& cw : cands) { pick -= cw.second; if (pick < 0) { cu = cw.first; break; } }
                tried_m5.insert(static_cast<i64>(D_work[static_cast<size_t>(cu)].val));
                try_detach(cu, info, 6, T_temp, true, true, move_dl);
            }
        }
        if (best_len < best_before || cur_compiled_len < cur_before) stag = 0;
        else ++stag;
    }

    if (!basin_best_prog.empty()) {
        archive_collector.submit_program(p, basin_best_prog, basin_tag, best_len, basin_best_peak);
    }
    if (out_final_dag) *out_final_dag = std::move(D_work);
}

// Pass B: Heavy-Deferral Basin Escape (for heavy puzzles cur_len >= defer_min_len, up to 4 seeded trials)
static void run_pass_b_heavy_deferral(
    const Puzzle& p,
    const std::vector<DagNode>& D_start,
    const BootstrapCatalog& boot,
    const R1CongOpts& opts,
    ThreadContext& ctx,
    FastRng& rng,
    std::chrono::steady_clock::time_point defer_deadline,
    std::vector<Instr>& P_best,
    int& best_len,
    std::string& best_source_tag,
    std::vector<i64>& cur_anchor_vals,
    OptOutcome& outcome,
    BasinArchiveCollector& archive_collector,
    std::vector<DagNode>& best_defer_dag_out) {

    if (D_start.empty() || std::chrono::steady_clock::now() >= defer_deadline) return;
    const int n_sv = static_cast<int>(p.starting_values.size());
    const i64 vl = p.value_limit;
    DagInfo info = analyze_dag(p, D_start);
    if (info.NT < 4) return;

    // Collect heavy candidate targets: high excl (>= 7, fallback >= 5) OR heavy 1-exit target hubs (priv >= 7, deps <= 4)
    struct HeavyTg {
        int tidx = -1;
        int tnode = -1;
        int marginal = 0;
        int deps = 1;
        bool is_early_mid = false;
    };
    std::vector<HeavyTg> cands;
    const int early_cut = n_sv + (static_cast<int>(D_start.size()) - n_sv) * 70 / 100;
    for (int k = 0; k < info.NT; ++k) {
        int u = info.tnode[k];
        if (u < n_sv) continue;
        int deps = popcount128(info.reach_mask[u]);
        int marg = info.excl_cost[k];
        if (deps >= 2 && deps <= 4) {
            PostDomCone c = compute_post_dom_cone(D_start, info, u);
            if (c.dom_gain > marg) marg = c.dom_gain;
        }
        if (marg >= 5 && deps <= 4) {
            cands.push_back(HeavyTg{k, u, marg, deps, u <= early_cut});
        }
    }
    if (cands.size() < 2) return;

    std::sort(cands.begin(), cands.end(), [](const HeavyTg& a, const HeavyTg& b) {
        int sa = a.marginal * 3 + (a.is_early_mid ? 4 : 0) - (a.deps - 1) * 2;
        int sb = b.marginal * 3 + (b.is_early_mid ? 4 : 0) - (b.deps - 1) * 2;
        if (sa != sb) return sa > sb;
        return a.tnode < b.tnode;
    });

    int best_defer_ops = INF_INT;
    const int n_trials = 4;

    for (int tr = 0; tr < n_trials && std::chrono::steady_clock::now() < defer_deadline; ++tr) {
        const auto now_tr = std::chrono::steady_clock::now();
        const double rem_tr = std::max(0.0, std::chrono::duration<double>(defer_deadline - now_tr).count());
        const auto tr_dl = (tr + 1 == n_trials)
                               ? defer_deadline
                               : std::min(defer_deadline,
                                          now_tr + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                                       std::chrono::duration<double>(rem_tr / static_cast<double>(n_trials - tr))));

        // Pick M deferred targets: Trials 0-1 use M in [3..5] for surgical deferral wins;
        // Trials 2-3 scale to M in [6..10] (~22-32% of NT) for true Jaccard>=0.20 basin escape!
        const int base_m = (tr <= 1) ? (3 + tr * 2) : std::max(5, std::min(10, (info.NT * (22 + (tr - 2) * 8)) / 100));
        const int M = std::min<int>(static_cast<int>(cands.size()), base_m);
        std::vector<int> drop_roots;
        if (tr == 0) {
            // Top early/mid heavy targets & 1-exit target hubs
            for (const auto& hc : cands) {
                if (hc.is_early_mid && static_cast<int>(drop_roots.size()) < M) drop_roots.push_back(hc.tnode);
            }
            for (const auto& hc : cands) {
                if (static_cast<int>(drop_roots.size()) >= M) break;
                if (std::find(drop_roots.begin(), drop_roots.end(), hc.tnode) == drop_roots.end()) {
                    drop_roots.push_back(hc.tnode);
                }
            }
        } else if (tr == 1) {
            // Highest marginal-cost targets (prefer pure leaves / small hubs)
            std::vector<HeavyTg> by_m = cands;
            std::sort(by_m.begin(), by_m.end(), [](const HeavyTg& a, const HeavyTg& b) {
                return (a.marginal != b.marginal) ? (a.marginal > b.marginal) : (a.deps < b.deps);
            });
            for (int i = 0; i < M; ++i) drop_roots.push_back(by_m[static_cast<size_t>(i)].tnode);
        } else if (tr == 2) {
            // Earliest heavy targets in topological order (maximum prefix-shift diversity!)
            std::vector<HeavyTg> by_pos = cands;
            std::sort(by_pos.begin(), by_pos.end(), [](const HeavyTg& a, const HeavyTg& b) {
                if ((a.marginal >= 7) != (b.marginal >= 7)) return (a.marginal >= 7) > (b.marginal >= 7);
                return a.tnode < b.tnode;
            });
            for (int i = 0; i < M; ++i) drop_roots.push_back(by_pos[static_cast<size_t>(i)].tnode);
        } else {
            // Seeded random weighted subset of heavy targets
            std::vector<size_t> idxs(cands.size());
            std::iota(idxs.begin(), idxs.end(), 0);
            for (int i = 0; i < M && !idxs.empty(); ++i) {
                int tw = 0;
                for (size_t id : idxs) tw += cands[id].marginal * cands[id].marginal;
                int pick = rng.randint(0, std::max(0, tw - 1));
                size_t sel_pos = 0;
                for (size_t pos = 0; pos < idxs.size(); ++pos) {
                    pick -= cands[idxs[pos]].marginal * cands[idxs[pos]].marginal;
                    if (pick < 0) { sel_pos = pos; break; }
                }
                drop_roots.push_back(cands[idxs[sel_pos]].tnode);
                idxs.erase(idxs.begin() + static_cast<ptrdiff_t>(sel_pos));
            }
        }

        std::vector<DagNode> d_base;
        std::vector<i64> missing;
        drop_nodes_and_prune(D_start, info, drop_roots, d_base, missing);
        if (missing.empty() || missing.size() > 14) continue;

        const int freed = static_cast<int>(D_start.size()) - static_cast<int>(d_base.size());
        const int max_total_new = freed + 22;

        // Synthesize deferred targets AT THE END on top of rich d_base!
        std::vector<DagNode> d_cur = d_base;
        std::vector<i64> rem = missing;
        if (tr == 1) {
            std::sort(rem.begin(), rem.end());
        } else if (tr == 2) {
            std::sort(rem.begin(), rem.end(), std::greater<i64>());
        } else if (tr == 3) {
            for (size_t i = 0; i + 1 < rem.size(); ++i) {
                size_t j = static_cast<size_t>(rng.randint(static_cast<int>(i), static_cast<int>(rem.size()) - 1));
                std::swap(rem[i], rem[j]);
            }
        }

        const auto synth_dl = now_tr + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                           std::chrono::duration<double>(std::max(0.15, std::chrono::duration<double>(tr_dl - now_tr).count() * 0.78)));
        int used = 0;
        bool ok = true;
        while (!rem.empty() && std::chrono::steady_clock::now() < synth_dl) {
            // Build workspaces from current growing d_cur
            ctx.r1_ws.build_from_dag(d_cur, vl);
            ctx.ws_main.build_from_dag(p, d_cur);

            size_t pick_i = 0;
            if (tr == 0) {
                double best_est = 1e18;
                for (size_t i = 0; i < rem.size(); ++i) {
                    double est = quick_target_est(rem[i], ctx.ws_main, vl);
                    if (est < best_est) { best_est = est; pick_i = i; }
                }
            }
            i64 T = rem[pick_i];
            rem.erase(rem.begin() + static_cast<ptrdiff_t>(pick_i));
            if (ctx.r1_ws.has_v(T)) continue;

            const int bgt = std::min(12, max_total_new - used - static_cast<int>(rem.size()));
            if (bgt < 1) { ok = false; break; }

            const double rem_ms = std::max(30.0, std::chrono::duration<double, std::milli>(synth_dl - std::chrono::steady_clock::now()).count());
            const int per_tg_ms = std::max(45, std::min(220, static_cast<int>(rem_ms / static_cast<double>(rem.size() + 1))));

            std::vector<RepairStep> best_steps;
            int best_c = bgt + 1;

            // 1. search_hybrid_fast FIRST (~25 ms, instant baseline recipe!)
            {
                auto hf_dl = std::min(synth_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(std::min(35, per_tg_ms / 2)));
                auto rhf = search_hybrid_fast(T, ctx.ws_main, nullptr, boot, vl, best_c - 1, opts, hf_dl, false);
                if (rhf.found && rhf.cost < best_c) {
                    best_c = rhf.cost;
                    best_steps = std::move(rhf.steps);
                }
            }

            // 2. Double-R1 + 3-Step V-Congruence to beat hybrid_fast!
            if (best_c > 4 && std::chrono::steady_clock::now() < synth_dl) {
                auto r1_dl = std::min(synth_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(50, per_tg_ms - 30)));
                auto rr1 = search_r1cong_combined(T, best_c, ctx.r1_ws, vl, opts, r1_dl);
                if (rr1.found && rr1.cost < best_c) {
                    best_c = rr1.cost;
                    best_steps = std::move(rr1.steps);
                }
            }

            // 3. Fallback search_hybrid_full if still not found
            if (best_steps.empty() && std::chrono::steady_clock::now() < synth_dl) {
                auto full_dl = std::min(synth_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(100));
                auto rfull = search_hybrid_full(T, ctx.ws_main, nullptr, vl, std::min(14, bgt + 2), ctx.fcache, opts, full_dl, false);
                if (rfull.found && rfull.cost <= bgt) {
                    best_c = rfull.cost;
                    best_steps = std::move(rfull.steps);
                }
            }

            if (best_steps.empty() || used + best_c > max_total_new) { ok = false; break; }
            if (!append_repair_to_dag(d_cur, best_steps, vl)) { ok = false; break; }
            used += best_c;
        }
        if (!ok || !rem.empty()) continue;

        auto d_pr = prune_and_dedup_dag(p, d_cur);
        if (d_pr.empty()) continue;
        {
            auto rw = algebraic_rewrite_dag(p, d_pr);
            if (!rw.empty() && rw.size() < d_pr.size()) d_pr = std::move(rw);
        }

        auto sr0 = schedule_dag_to_48_remat(
            p, d_pr, rng.next(), best_len + 24, opts.enable_remat, true, true, cur_anchor_vals);
        if (!sr0.valid || static_cast<int>(sr0.program.size()) > best_len + 24) {
            auto d_dce = prune_dag_only_dce(p, d_cur);
            if (!d_dce.empty() && d_dce.size() != d_pr.size()) {
                auto sr_dce = schedule_dag_to_48_remat(
                    p, d_dce, rng.next(), best_len + 24, opts.enable_remat, true, true, cur_anchor_vals);
                if (sr_dce.valid && (!sr0.valid || sr_dce.program.size() < sr0.program.size())) {
                    sr0 = std::move(sr_dce);
                    d_pr = std::move(d_dce);
                }
            }
        }
        if (!sr0.valid || !verify_program_exact(p, sr0.program)) continue;
        int tr_len = static_cast<int>(sr0.program.size());
        archive_collector.submit_program(p, sr0.program, "r1cong_defer", best_len, sr0.peak_live);

        if (tr_len < best_len) {
            if (!P_best.empty()) {
                archive_collector.submit_program(
                    p, P_best, best_source_tag == "none" ? "polish" : best_source_tag, tr_len);
            }
            P_best = sr0.program;
            best_len = tr_len;
            best_source_tag = "r1cong_defer";
            cur_anchor_vals = extract_chronological_anchor_values(p, P_best);
            ++outcome.defer_wins;
            if (sr0.remat_clones > 0) ++outcome.remat_wins;
            if (sr0.used_anchor) ++outcome.anchor_wins;
        }

        // Quick cascading Pass A + brief Chokepoint/Move5 polish on promising deferral basin
        if (tr_len <= best_len + 20 && std::chrono::steady_clock::now() < tr_dl) {
            auto pa_dl = std::min(tr_dl, std::chrono::steady_clock::now() + std::chrono::milliseconds(450));
            std::vector<int> defer_topo = sr0.topo_order;
            std::vector<i64> defer_anchor = extract_chronological_anchor_values(p, sr0.program);
            run_pass_a_cascade(p, d_pr, tr_len, defer_topo, defer_anchor, "r1cong_defer", opts, ctx, rng, pa_dl, 2,
                               P_best, best_len, best_source_tag, outcome, archive_collector);
        }
        if (tr_len <= best_len + 16 && std::chrono::steady_clock::now() < tr_dl) {
            R1CongOpts sub_opts = opts;
            sub_opts.sa_iters = std::min(opts.sa_iters, 24);
            std::vector<DagNode> d_pol_out;
            polish_basin_full(p, d_pr, "r1cong_defer", sub_opts, ctx, rng, tr_dl,
                              P_best, best_len, best_source_tag, cur_anchor_vals, outcome, archive_collector, &d_pol_out);
            if (!d_pol_out.empty()) d_pr = std::move(d_pol_out);
        }

        int final_ops = static_cast<int>(d_pr.size()) - n_sv;
        if (final_ops < best_defer_ops) {
            best_defer_ops = final_ops;
            best_defer_dag_out = std::move(d_pr);
        }
    }
}

static OptOutcome optimize_r1cong(const Puzzle& p, const R1CongOpts& opts, ThreadContext& ctx) {
    OptOutcome res;
    res.old_len = static_cast<int>(p.input_program.size());
    res.program = p.input_program;
    res.new_len = res.old_len;

    if (!verify_program_exact(p, p.input_program)) return res;

    std::vector<Instr> P_best = p.input_program;
    int best_len = res.old_len;
    std::string best_source_tag = "none";

    if (!opts.no_skip_tiny && best_len <= 30) {
        return res;
    }

    const auto start_tp = std::chrono::steady_clock::now();
    const double tpp = std::max(0.25, opts.time_per_puzzle);
    const auto hard_deadline = start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                              std::chrono::duration<double>(tpp));

    const u64 p_seed = splitmix64(opts.seed ^ hash_puzzle_u64(p) ^ 0x5231434F4E475631ULL);
    FastRng rng(p_seed);
    ctx.fcache.clear();
    ctx.r1_ws.invalidate();
    ctx.r2_snap.invalidate();

    BasinArchiveCollector archive_collector;

    // Lift incumbent program into clean Value-DAG:
    // If deduping destroys intentional remat clones (causing peak_live > R and spill),
    // keep the remat-preserving no-dedup DAG so Pass A edits stay <= 48 live!
    std::vector<DagNode> D_dedup = lift_program_to_dag(p, P_best, true);
    if (D_dedup.empty()) return res;
    {
        auto rw = algebraic_rewrite_dag(p, D_dedup);
        if (!rw.empty() && rw.size() < D_dedup.size()) D_dedup = std::move(rw);
    }

    std::vector<i64> cur_anchor_vals = extract_chronological_anchor_values(p, P_best);
    int cur_compiled_len = best_len;
    std::vector<DagNode> D_work = D_dedup;
    std::vector<int> cur_topo_order;
    {
        auto sr0 = schedule_dag_to_48_remat(
            p, D_dedup, rng.next(), best_len, opts.enable_remat, true, true, cur_anchor_vals);
        if (sr0.valid && static_cast<int>(sr0.program.size()) < best_len && verify_program_exact(p, sr0.program)) {
            P_best = sr0.program;
            best_len = static_cast<int>(P_best.size());
            cur_compiled_len = best_len;
            best_source_tag = "polish";
            cur_anchor_vals = extract_chronological_anchor_values(p, P_best);
            ++res.polish_wins;
            if (sr0.remat_clones > 0) ++res.remat_wins;
            if (sr0.used_anchor) ++res.anchor_wins;
            if (sr0.remat_clones > 0 && !sr0.sched_dag.empty()) D_work = std::move(sr0.sched_dag);
            cur_topo_order = std::move(sr0.topo_order);
            archive_collector.submit_program(p, P_best, "polish", best_len, sr0.peak_live);
        } else if (!sr0.valid || static_cast<int>(sr0.program.size()) > best_len || sr0.remat_clones > 0) {
            // Dedup spilled OR required remat clones just to tie best_len (because P_best already has remat clones)!
            auto d_nodedup = lift_program_to_dag(p, P_best, false);
            if (!d_nodedup.empty()) D_work = std::move(d_nodedup);
            cur_topo_order.clear();
        } else {
            cur_topo_order = std::move(sr0.topo_order);
        }
    }

    // ------------------------------------------------------------------------
    // Pass A: Cascading 1-Exit Bottleneck Hubs + Exclusive Target Leaves (<= 36% tpp)
    // ------------------------------------------------------------------------
    const auto pass_a_dl = start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                          std::chrono::duration<double>(tpp * 0.36));
    run_pass_a_cascade(p, D_work, cur_compiled_len, cur_topo_order, cur_anchor_vals, "", opts, ctx, rng, pass_a_dl, 6,
                       P_best, best_len, best_source_tag, res, archive_collector);

    // ------------------------------------------------------------------------
    // Pass B: Heavy-Deferral Basin Escape (cur_len >= defer_min_len, >= 35% time left)
    // ------------------------------------------------------------------------
    std::vector<DagNode> best_defer_dag;
    {
        const auto now_b = std::chrono::steady_clock::now();
        const double rem_b = std::chrono::duration<double>(hard_deadline - now_b).count();
        if (opts.enable_defer && best_len >= opts.defer_min_len && rem_b >= tpp * 0.35) {
            const auto pass_b_dl = now_b + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                               std::chrono::duration<double>(rem_b * 0.52));
            BootstrapCatalog boot = bootstrap_small_constants(p);
            run_pass_b_heavy_deferral(p, D_work, boot, opts, ctx, rng, pass_b_dl,
                                      P_best, best_len, best_source_tag, cur_anchor_vals, res, archive_collector, best_defer_dag);
            // Refresh D_work if Pass B beat global best!
            if (best_len < cur_compiled_len) {
                auto lifted = lift_program_to_dag(p, P_best, true);
                if (!lifted.empty()) {
                    D_work = std::move(lifted);
                    cur_compiled_len = best_len;
                    cur_topo_order.clear();
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Pass C: Adaptive SA / DomCone / Chokepoint / Move 5 Polish + Final Pass A Sweep
    // ------------------------------------------------------------------------
    if (opts.enable_polish && std::chrono::steady_clock::now() < hard_deadline) {
        const auto now_c = std::chrono::steady_clock::now();
        const double rem_c = std::max(0.0, std::chrono::duration<double>(hard_deadline - now_c).count());
        const auto pol_dl = now_c + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                        std::chrono::duration<double>(rem_c * 0.80));
        std::vector<DagNode> d_after_pol;
        polish_basin_full(p, D_work, "polish", opts, ctx, rng, pol_dl,
                          P_best, best_len, best_source_tag, cur_anchor_vals, res, archive_collector, &d_after_pol);
        if (!d_after_pol.empty()) {
            D_work = std::move(d_after_pol);
            cur_compiled_len = best_len;
            cur_topo_order.clear();
        }

        // Final Pass A sweep on polished DAG (SA/DomCone/Chokepoint often unlocks new Double-R1 / Hub wins!)
        if (std::chrono::steady_clock::now() < hard_deadline) {
            auto lifted = lift_program_to_dag(p, P_best, true);
            if (!lifted.empty()) {
                D_work = std::move(lifted);
                cur_compiled_len = best_len;
                cur_topo_order.clear();
            }
            run_pass_a_cascade(p, D_work, cur_compiled_len, cur_topo_order, cur_anchor_vals, "", opts, ctx, rng, hard_deadline, 3,
                               P_best, best_len, best_source_tag, res, archive_collector);
        }
    }

    // Strict Global-Best Monotonicity & Exact Self-Verification Guard
    if (!verify_program_exact(p, P_best) || static_cast<int>(P_best.size()) > res.old_len) {
        P_best = p.input_program;
        best_source_tag = "none";
        res.remat_wins = 0;
        res.anchor_wins = 0;
        res.leaf_r1_wins = 0;
        res.hub_r1_wins = 0;
        res.step3_wins = 0;
        res.defer_wins = 0;
        res.polish_wins = 0;
    }
    res.archived_basins = archive_collector.finalize(p, P_best);
    res.program = std::move(P_best);
    res.new_len = static_cast<int>(res.program.size());
    res.best_tag = (res.new_len < res.old_len) ? best_source_tag : "none";
    return res;
}

// ============================================================================
// 11. Minimal Strict JSONL Parser, Serializer, Barrett Self-Test & OpenMP Main
// ============================================================================

static bool self_test_barrett_fastmod() {
    FastRng rng(0xBADC0FFEE1234567ULL);
    static constexpr u64 EDGE_MODS[] = {
        2ULL, 3ULL, 4ULL, 5ULL, 7ULL, 15ULL, 16ULL, 17ULL, 255ULL, 256ULL, 257ULL,
        1023ULL, 1024ULL, 1025ULL, 65535ULL, 65536ULL, 65537ULL,
        (1ULL << 20) - 1, (1ULL << 20), (1ULL << 20) + 1,
        (1ULL << 31) - 1, (1ULL << 31), (1ULL << 32) - 1, (1ULL << 32)
    };
    static constexpr u64 EDGE_XS[] = {
        0ULL, 1ULL, 2ULL, 3ULL, 15ULL, 16ULL, 17ULL, 255ULL, 256ULL,
        (1ULL << 32) - 1, (1ULL << 32), (1ULL << 59) - 1, (1ULL << 60) - 1,
        999983866824517514ULL, (1ULL << 63) - 1, ~0ULL - 1, ~0ULL
    };
    for (u64 m : EDGE_MODS) {
        BarrettDiv bd = BarrettDiv::make(m);
        for (u64 x : EDGE_XS) {
            u64 q_dr = 0;
            if (bd.divrem(x, q_dr) != (x % m) || q_dr != (x / m)) return false;
            if (bd.div_exact(x) != (x / m)) return false;
            u64 nr = (x % m == 0ULL) ? 0ULL : (m - (x % m));
            if (bd.neg_rem(x) != nr) return false;
        }
        for (int k = 0; k < 200; ++k) {
            u64 x = rng.next();
            if (bd.rem(x) != (x % m)) return false;
        }
    }
    for (int k = 0; k < 500; ++k) {
        u64 m = 2ULL + (rng.next() & ((1ULL << 32) - 1));
        BarrettDiv bd = BarrettDiv::make(m);
        for (int j = 0; j < 200; ++j) {
            u64 x = rng.next();
            if (bd.rem(x) != (x % m)) return false;
        }
    }
    return true;
}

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

    R1CongOpts opts;
    bool run_fastmod_selftest = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--sa-iters" && i + 1 < argc) opts.sa_iters = std::atoi(argv[++i]);
        else if (arg == "--time-per-puzzle" && i + 1 < argc) opts.time_per_puzzle = std::atof(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) opts.seed = static_cast<u64>(std::strtoull(argv[++i], nullptr, 10));
        else if (arg == "--r2-small-cap" && i + 1 < argc) opts.r2_small_cap = std::atoi(argv[++i]);
        else if (arg == "--defer-min-len" && i + 1 < argc) opts.defer_min_len = std::atoi(argv[++i]);
        else if (arg == "--export-basins" && i + 1 < argc) opts.export_basins_path = argv[++i];
        else if (arg == "--no-double-r1") opts.enable_double_r1 = false;
        else if (arg == "--no-step3") opts.enable_step3 = false;
        else if (arg == "--no-hubs") opts.enable_hubs = false;
        else if (arg == "--no-defer") opts.enable_defer = false;
        else if (arg == "--no-polish") opts.enable_polish = false;
        else if (arg == "--no-remat") opts.enable_remat = false;
        else if (arg == "--no-chokepoint") opts.enable_chokepoint = false;
        else if (arg == "--no-dom-collapse") opts.enable_dom_collapse = false;
        else if (arg == "--no-detach-flip") opts.enable_detach_flip = false;
        else if (arg == "--no-skip-tiny") opts.no_skip_tiny = true;
        else if (arg == "--debug-stats") opts.debug_stats = true;
        else if (arg == "--self-test-fastmod") run_fastmod_selftest = true;
    }

    if (run_fastmod_selftest) {
        if (!self_test_barrett_fastmod()) {
            std::cerr << "FAIL: Barrett fastmod self-test failed!\n";
            return 1;
        }
        std::cout << "{\"fastmod_ok\":true}\n";
        return 0;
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
                optimize_r1cong(puzzles[static_cast<size_t>(idx)], opts, ctx);
        }
    }
#else
    ThreadContext ctx;
    for (size_t idx = 0; idx < N; ++idx) {
        results[idx] = optimize_r1cong(puzzles[idx], opts, ctx);
    }
#endif

    if (opts.debug_stats) {
        int tot_saved = 0, w_leaf = 0, w_hub = 0, w_s3 = 0, w_def = 0, w_pol = 0, rm = 0, aw = 0;
        for (const auto& r : results) {
            tot_saved += (r.old_len - r.new_len);
            rm += r.remat_wins;
            aw += r.anchor_wins;
            w_leaf += r.leaf_r1_wins;
            w_hub += r.hub_r1_wins;
            w_s3 += r.step3_wins;
            w_def += r.defer_wins;
            w_pol += r.polish_wins;
        }
        std::cerr << "[r1cong_opt] saved=" << tot_saved
                  << " wins(leaf_r1=" << w_leaf << ",hub_r1=" << w_hub
                  << ",step3=" << w_s3 << ",defer=" << w_def
                  << ",polish=" << w_pol << ") remat_wins=" << rm
                  << " anchor_wins=" << aw << "\n";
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
                          ",\"r1cong_win\":\"" + r.best_tag +
                          "\",\"r1cong_wins\":{\"leaf_r1\":" + std::to_string(r.leaf_r1_wins) +
                          ",\"hub_r1\":" + std::to_string(r.hub_r1_wins) +
                          ",\"step3\":" + std::to_string(r.step3_wins) +
                          ",\"defer\":" + std::to_string(r.defer_wins) +
                          ",\"polish\":" + std::to_string(r.polish_wins) +
                          "},\"archived_basins\":" + std::to_string(r.archived_basins.size()) +
                          ",\"program\":" + serialize_program_json(r.program) + "}\n";
        std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
    }
    std::cout.flush();
    return 0;
}
