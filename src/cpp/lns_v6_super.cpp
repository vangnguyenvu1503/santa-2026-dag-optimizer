// OpenMP-parallel C++17 LNS v6 Super Post-Optimizer for Santa 2026:
//   - Strict Global-Best Monotonicity, Reproducible --seed & Self-Verification (__int128 everywhere;
//     per-puzzle RNG seeded deterministically from (global_seed, puzzle_hash); temporary ILS slack up
//     to +5 ops on P_work prior to polishing; P_best updated ONLY after exact internal C++ verification
//     with strictly shorter new_len < best_len).
//   - Retains full proven v5 backbone (Pass 1 SSA CSE / min-dep DCE / min-liveness rescheduling /
//     distributive factoring / re-association / duplicate-chain merging / 3-to-2 & 4-to-3 cone superopt,
//     Pass 1A/1B locked-target cone unfreezing & reroute-to-unlock, Pass 2 1M-slot R2 + 512KB Bloom,
//     unrestricted v1 % M buckets, in-beam x*d<=vl, 5-op R2*R2 & 6-op R2*R3 Pollard's Rho terminals,
//     multi-root beam_w=1400).
//   - Upgrade 1 (3-Operand Linear & Rational Pool Relations):
//       Fast O(|L|) MITM two-pointer scan over precomputed small-scaled live values L = {a*P}
//       (a in {1..16} or V_small<=64, <=768 entries) for L[i] +- L[j] ~= T and L[i] +- L[j] ~= T*d
//       (2<=d<=16, T*d<=vl), checking residuals in V U R1 U R2, emitted in 3 scratch regs (s0,s1,s2).
//   - Upgrade 2 (Compact Scale-Filtered Q2 = R1 op R1 Balanced-Tree MITM, <= 12 MB/thread):
//       For heavy targets (budget >= 5, T >= 2^28), builds scale-filtered Q2 (<= 1,200,000 u64,
//       in-place 16-bit MSD radix sort) in [T/256..T*2] and [isqrt(T)/32..isqrt(T)*32] plus R1,
//       checking 5-op Q2 op R1, 6-op Q2 op R2, 7-op Q2 op Q2, and 8-op (Q2 op Q2) +- V in (s0,s1,s2),
//       with checkpoint Q2 caching across multi-target cluster repairs.
//   - Upgrade 3 (Bottom-Up Shared-Prefix Backward Collision Pass for K=2..6 clusters):
//       Expands each T_i in C backward 1..3 steps (<= 512 ancestors/target) to detect shared ancestors
//       H hitting >= 2 targets (or another T_j in C), materializes H first into a free reg, then
//       finishes C with greedy intermediate harvesting.
//   - Upgrade 4 (Seeded Adaptive-Budget ILS):
//       Default --ils-kicks 8 cycling across Early-Prefix, Locked-Cluster, Ratio/Magnitude-Adjacent,
//       Random-Subset (K=5..12), and Seeded Fresh-Basin Perturbation (+5 slack -> 2-round polish),
//       granting +2 bonus kicks whenever a kick finds a strictly shorter P_best (within time budget).
//
// Compiled with:
//   g++ -std=c++17 -O3 -march=native -fopenmp src/cpp/lns_v6_super.cpp -o bin/lns_v6_super.exe

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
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
static constexpr int INF_COST = 1000000;
static constexpr i64 MEDIUM_ANCHOR_MAX = 2000000LL;
static constexpr i64 R2R2_MAX_X = 100000000000000LL;      // 10^14
static constexpr i64 R1M_R2R2_MAX_Q = 10000000000000LL;   // 10^13
static constexpr i64 MOD_BUCKET_MAX_M = 250000LL;
static constexpr size_t MOD_BUCKET_MAX_M_COUNT = 160;
static constexpr int ILS_TEMP_SLACK = 5;
static constexpr i64 Q2_TARGET_MIN = (1LL << 28);
static constexpr size_t Q2_MAX_ENTRIES = 1200000;
static constexpr size_t Q2_R2_BAND_CAP = 200000;
static constexpr uint8_t INVALID_REG = 255;

static constexpr uint8_t OP_ADD = 0;
static constexpr uint8_t OP_SUB = 1;
static constexpr uint8_t OP_MUL = 2;
static constexpr uint8_t OP_DIV = 3;
static constexpr char OP_CHARS[4] = {'+', '-', '*', '/'};

static constexpr uint8_t R2_OP_ADD = 0;
static constexpr uint8_t R2_OP_SUB = 1;
static constexpr uint8_t R2_OP_RSUB = 2;
static constexpr uint8_t R2_OP_MUL = 3;
static constexpr uint8_t R2_OP_DIV = 4;
static constexpr uint8_t R2_OP_RDIV = 5;
static constexpr uint8_t R2_SELF_RC = 63;

static inline uint32_t pack_r2_recipe(uint8_t ra, uint8_t rb, uint8_t rc, uint8_t op1, uint8_t op2) {
    return (static_cast<uint32_t>(ra & 63U)) |
           (static_cast<uint32_t>(rb & 63U) << 6) |
           (static_cast<uint32_t>(rc & 63U) << 12) |
           (static_cast<uint32_t>(op1 & 3U) << 18) |
           (static_cast<uint32_t>(op2 & 7U) << 20);
}

enum ShiftKind : uint8_t {
    SHIFT_NONE = 0,
    SHIFT_PLUS_V = 1,
    SHIFT_MINUS_V = 2,
    SHIFT_DIV_V = 3
};

static inline uint16_t pack_shift(uint8_t reg, ShiftKind sk) {
    return static_cast<uint16_t>(reg) | (static_cast<uint16_t>(sk) << 8);
}

struct Instr {
    uint8_t op;
    uint8_t i;
    uint8_t j;
    uint8_t d;
};

struct Puzzle {
    std::string id;
    std::vector<i64> starting_values;
    std::vector<i64> targets;
    i64 value_limit = 0;
    int registers = 48;
};

struct OptConfig {
    int max_rounds = 4;
    int ils_kicks = 8;
    double time_per_puzzle = 12.0;
    int beam_w = 1400;
    int max_checkpoints = 20;
    int cluster_limit = 28;
    u64 seed = 42ULL;
    bool enable_resched = true;
    bool enable_algebraic = true;
    bool enable_superopt = true;
    bool enable_mod_buckets = true;
    bool enable_inbeam_div = true;
    bool enable_linear3 = true;
    bool enable_q2 = true;
    bool enable_shared_prefix = true;
    bool enable_adaptive_ils = true;
    bool enable_pass1a = true;
    bool enable_pass1b = true;
    bool enable_pass2 = true;
    bool enable_ils = true;
};

// ---------- Fast Math & Bit Helpers ----------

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
    for (i64 x : v) {
        h = splitmix64(h ^ splitmix64(static_cast<u64>(x)));
    }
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

static inline u64 hash_prog(const std::vector<Instr>& prog) {
    u64 h = splitmix64(static_cast<u64>(prog.size()) ^ 0x9e3779b97f4a7c15ULL);
    for (const auto& ins : prog) {
        u64 w = static_cast<u64>(ins.op) | (static_cast<u64>(ins.i) << 8) |
                (static_cast<u64>(ins.j) << 16) | (static_cast<u64>(ins.d) << 24);
        h = splitmix64(h ^ w);
    }
    return h;
}

static inline i64 exact_isqrt(i64 x) {
    if (x <= 0) return 0;
    i64 r = static_cast<i64>(std::sqrt(static_cast<long double>(x)));
    while (static_cast<i128>(r + 1) * (r + 1) <= static_cast<i128>(x)) ++r;
    while (static_cast<i128>(r) * r > static_cast<i128>(x)) --r;
    return r;
}

static inline u64 exact_uisqrt(u64 x) {
    if (x == 0) return 0;
    u64 r = static_cast<u64>(std::sqrt(static_cast<long double>(x)));
    while (static_cast<u128>(r + 1) * (r + 1) <= static_cast<u128>(x)) ++r;
    while (static_cast<u128>(r) * r > static_cast<u128>(x)) --r;
    return r;
}

static inline i64 fast_gcd(i64 a, i64 b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        i64 t = a % b;
        a = b;
        b = t;
    }
    return a;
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

static inline int bitlen64(i64 x) {
    if (x <= 0) return 0;
    return 64 - __builtin_clzll(static_cast<u64>(x));
}

static inline bool is_small_prime64(i64 x) {
    if (x < 2) return false;
    if (x == 2 || x == 3 || x == 5 || x == 7) return true;
    if ((x & 1LL) == 0 || (x % 3LL) == 0) return false;
    for (i64 d = 5; d * d <= x; d += 6) {
        if ((x % d) == 0 || (x % (d + 2)) == 0) return false;
    }
    return true;
}

static inline i64 smooth_residual_13(i64 x) {
    if (x <= 1) return 1;
    u64 u = static_cast<u64>(x);
    u >>= __builtin_ctzll(u);
    while ((u % 3ULL) == 0ULL) u /= 3ULL;
    while ((u % 5ULL) == 0ULL) u /= 5ULL;
    while ((u % 7ULL) == 0ULL) u /= 7ULL;
    while ((u % 11ULL) == 0ULL) u /= 11ULL;
    while ((u % 13ULL) == 0ULL) u /= 13ULL;
    return static_cast<i64>(u);
}

static inline size_t next_pow2(size_t n) {
    size_t p = 16;
    while (p < n) p <<= 1;
    return p;
}

static inline bool safe_eval_op(uint8_t op, i64 a, i64 b, i64 vl, i64& out) {
    const i128 vl128 = static_cast<i128>(vl);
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
    if (res < 1 || res > vl128) return false;
    out = static_cast<i64>(res);
    return true;
}

// ---------- Fast Bounded 64-bit Factorization Engine (Montgomery64) ----------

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
    u64 n;
    u64 n_inv;
    u64 one;
    u64 r2;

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
            if (a >= n) {
                a %= n;
                if (a == 0) continue;
            }
            u64 x = M.pow(M.to_mont(a), d);
            if (x == m_one || x == m_neg1) continue;
            bool composite = true;
            for (int r = 1; r < s; ++r) {
                x = M.mul(x, x);
                if (x == m_neg1) {
                    composite = false;
                    break;
                }
            }
            if (composite) return false;
        }
        return true;
    }

    for (u64 a : MR_BASES) {
        if (a % n == 0) continue;
        u64 x = powmod64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = mulmod64(x, x, n);
            if (x == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

static u64 pollard_brent(u64 n, int max_steps) {
    if ((n & 1ULL) == 0) return 2;
    if (n % 3ULL == 0) return 3;

    u64 sr = exact_uisqrt(n);
    if (static_cast<u128>(sr) * sr == static_cast<u128>(n)) return sr;

    int total_steps = 0;
    static constexpr u64 BATCH = 64;

    if (n < (1ULL << 63)) {
        Mont64 M(n);
        for (u64 c = 1; c <= 5 && total_steps < max_steps; ++c) {
            const u64 mc = M.to_mont(c % n);
            u64 y = M.to_mont((2ULL + c) % n);
            u64 r = 1;
            u64 q = M.one;
            u64 g = 1;
            u64 x = y;
            u64 ys = y;

            while (g == 1 && total_steps < max_steps) {
                x = y;
                for (u64 i = 0; i < r && total_steps < max_steps; ++i) {
                    y = M.add(M.mul(y, y), mc);
                    ++total_steps;
                }
                u64 k = 0;
                while (k < r && g == 1 && total_steps < max_steps) {
                    ys = y;
                    u64 lim = std::min(BATCH, r - k);
                    for (u64 i = 0; i < lim && total_steps < max_steps; ++i) {
                        y = M.add(M.mul(y, y), mc);
                        u64 diff = (x > y) ? (x - y) : (y - x);
                        q = M.mul(q, diff);
                        ++total_steps;
                    }
                    g = fast_ugcd(q, n);
                    k += lim;
                }
                r <<= 1;
            }

            if (g == n) {
                int bt = 0;
                do {
                    ys = M.add(M.mul(ys, ys), mc);
                    u64 diff = (x > ys) ? (x - ys) : (ys - x);
                    g = fast_ugcd(diff, n);
                    ++bt;
                } while (g == 1 && bt < 128);
            }

            if (g > 1 && g < n) return g;
        }
        return n;
    }

    for (u64 c = 1; c <= 5 && total_steps < max_steps; ++c) {
        u64 y = (2ULL + c) % n;
        u64 r = 1;
        u64 q = 1;
        u64 g = 1;
        u64 x = y;
        u64 ys = y;

        while (g == 1 && total_steps < max_steps) {
            x = y;
            for (u64 i = 0; i < r && total_steps < max_steps; ++i) {
                y = static_cast<u64>((static_cast<u128>(y) * y + c) % n);
                ++total_steps;
            }
            u64 k = 0;
            while (k < r && g == 1 && total_steps < max_steps) {
                ys = y;
                u64 lim = std::min(BATCH, r - k);
                for (u64 i = 0; i < lim && total_steps < max_steps; ++i) {
                    y = static_cast<u64>((static_cast<u128>(y) * y + c) % n);
                    u64 diff = (x > y) ? (x - y) : (y - x);
                    q = mulmod64(q, diff, n);
                    ++total_steps;
                }
                g = fast_ugcd(q, n);
                k += lim;
            }
            r <<= 1;
        }

        if (g == n) {
            int bt = 0;
            do {
                ys = static_cast<u64>((static_cast<u128>(ys) * ys + c) % n);
                u64 diff = (x > ys) ? (x - ys) : (ys - x);
                g = fast_ugcd(diff, n);
                ++bt;
            } while (g == 1 && bt < 128);
        }

        if (g > 1 && g < n) return g;
    }
    return n;
}

using PrimePowerList = std::vector<std::pair<u64, uint8_t>>;

struct FactorCache {
    static constexpr size_t MAX_ENTRIES = 65536;

    struct Entry {
        PrimePowerList pp;
        int max_steps_used = 0;
        bool fully_factored = false;
    };

    std::unordered_map<u64, Entry> cache;

    void clear() {
        cache.clear();
        cache.reserve(4096);
    }

    const PrimePowerList& factorize(u64 n, int max_rho_steps = 12000, bool allow_insert = true) {
        static const PrimePowerList empty_pp;
        if (n <= 1) return empty_pp;

        auto it = cache.find(n);
        if (it != cache.end()) {
            if (it->second.fully_factored || it->second.max_steps_used >= max_rho_steps) {
                return it->second.pp;
            }
        }

        PrimePowerList pp;
        u64 rem = n;
        bool all_prime = true;

        if ((rem & 1ULL) == 0) {
            uint8_t e = static_cast<uint8_t>(__builtin_ctzll(rem));
            rem >>= e;
            pp.push_back({2ULL, e});
        }
        static constexpr u64 SMALL_PRIMES[25] = {
            3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43,
            47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101
        };
        for (u64 p : SMALL_PRIMES) {
            if (p * p > rem) break;
            if (rem % p == 0) {
                uint8_t e = 0;
                do {
                    rem /= p;
                    ++e;
                } while (rem % p == 0);
                pp.push_back({p, e});
            }
        }

        if (rem > 1) {
            std::vector<u64> raw_factors;
            std::vector<u64> stk;
            stk.push_back(rem);
            int remaining_budget = max_rho_steps;

            while (!stk.empty()) {
                u64 cur = stk.back();
                stk.pop_back();
                if (cur <= 1) continue;
                if (cur < 103ULL * 103ULL || is_prime64(cur)) {
                    raw_factors.push_back(cur);
                    continue;
                }
                if (remaining_budget <= 0) {
                    all_prime = false;
                    raw_factors.push_back(cur);
                    continue;
                }
                int step_alloc = std::min(remaining_budget, max_rho_steps);
                u64 d = pollard_brent(cur, step_alloc);
                if (d == cur || d <= 1) {
                    all_prime = false;
                    remaining_budget = 0;
                    raw_factors.push_back(cur);
                } else {
                    remaining_budget = std::max(0, remaining_budget - std::min(remaining_budget, 2000));
                    stk.push_back(d);
                    stk.push_back(cur / d);
                }
            }

            std::sort(raw_factors.begin(), raw_factors.end());
            for (u64 f : raw_factors) {
                if (!pp.empty() && pp.back().first == f) {
                    ++pp.back().second;
                } else {
                    pp.push_back({f, 1});
                }
            }
        }

        if (it != cache.end()) {
            it->second.pp = std::move(pp);
            it->second.max_steps_used = max_rho_steps;
            it->second.fully_factored = all_prime;
            return it->second.pp;
        }
        if (!allow_insert || cache.size() >= MAX_ENTRIES) {
            static thread_local PrimePowerList overflow_pp;
            overflow_pp = std::move(pp);
            return overflow_pp;
        }
        auto ins = cache.emplace(n, Entry{std::move(pp), max_rho_steps, all_prime});
        return ins.first->second.pp;
    }

    static PrimePowerList merge_with_small_d(const PrimePowerList& base_pp, u64 d) {
        PrimePowerList out = base_pp;
        static constexpr u64 SP[18] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61};
        for (u64 p : SP) {
            if (p > d) break;
            if (d % p == 0) {
                uint8_t e = 0;
                while (d % p == 0) {
                    d /= p;
                    ++e;
                }
                bool found = false;
                for (auto& kv : out) {
                    if (kv.first == p) {
                        kv.second = static_cast<uint8_t>(kv.second + e);
                        found = true;
                        break;
                    }
                }
                if (!found) out.push_back({p, e});
            }
        }
        if (d > 1) {
            bool found = false;
            for (auto& kv : out) {
                if (kv.first == d) {
                    ++kv.second;
                    found = true;
                    break;
                }
            }
            if (!found) out.push_back({d, 1});
        }
        return out;
    }
};

static FactorCache& get_thread_factor_cache() {
    static thread_local FactorCache fc;
    return fc;
}

static void enumerate_divisors_from_pp_into(u64 n, const PrimePowerList& pp,
                                            std::vector<i64>& out,
                                            std::vector<u64>& divs,
                                            size_t max_divs = 256,
                                            u64 r2_scale = 1000000000ULL) {
    out.clear();
    if (n <= 1 || pp.empty()) return;

    const u64 sq = exact_uisqrt(n);
    divs.clear();
    divs.push_back(1ULL);

    const size_t INTERMEDIATE_CAP = 2048;
    for (const auto& kv : pp) {
        const u64 p = kv.first;
        const uint8_t e = kv.second;
        const size_t cur_sz = divs.size();
        u64 pk = 1;
        for (uint8_t k = 1; k <= e; ++k) {
            if (static_cast<u128>(pk) * p > static_cast<u128>(n)) break;
            pk *= p;
            for (size_t i = 0; i < cur_sz; ++i) {
                u128 prod = static_cast<u128>(divs[i]) * static_cast<u128>(pk);
                if (prod <= static_cast<u128>(n)) {
                    divs.push_back(static_cast<u64>(prod));
                }
            }
        }
        if (divs.size() > INTERMEDIATE_CAP) {
            std::sort(divs.begin(), divs.end());
            divs.erase(std::unique(divs.begin(), divs.end()), divs.end());
            if (divs.size() > INTERMEDIATE_CAP) {
                std::vector<u64> kept;
                kept.reserve(1024);
                const size_t Nsz = divs.size();
                for (size_t i = 0; i < std::min<size_t>(256, Nsz); ++i) kept.push_back(divs[i]);
                auto it_sq = std::lower_bound(divs.begin(), divs.end(), sq);
                size_t sq_pos = static_cast<size_t>(it_sq - divs.begin());
                size_t lo = (sq_pos > 160) ? (sq_pos - 160) : 0;
                size_t hi = std::min(Nsz, sq_pos + 160);
                for (size_t i = lo; i < hi; ++i) kept.push_back(divs[i]);
                if (r2_scale > 0) {
                    auto it_r2 = std::lower_bound(divs.begin(), divs.end(), r2_scale);
                    size_t r2_pos = static_cast<size_t>(it_r2 - divs.begin());
                    size_t rlo = (r2_pos > 128) ? (r2_pos - 128) : 0;
                    size_t rhi = std::min(Nsz, r2_pos + 128);
                    for (size_t i = rlo; i < rhi; ++i) kept.push_back(divs[i]);
                }
                size_t stride = std::max<size_t>(1, Nsz / 256);
                for (size_t i = 0; i < Nsz; i += stride) kept.push_back(divs[i]);
                std::sort(kept.begin(), kept.end());
                kept.erase(std::unique(kept.begin(), kept.end()), kept.end());
                divs = std::move(kept);
            }
        }
    }

    std::sort(divs.begin(), divs.end());
    divs.erase(std::unique(divs.begin(), divs.end()), divs.end());

    if (divs.size() > max_divs) {
        std::vector<u64> sel;
        sel.reserve(max_divs + 64);
        const size_t Nsz = divs.size();

        auto it_sq = std::lower_bound(divs.begin(), divs.end(), sq);
        size_t sq_pos = static_cast<size_t>(it_sq - divs.begin());
        size_t sq_lo = (sq_pos > 56) ? (sq_pos - 56) : 0;
        size_t sq_hi = std::min(Nsz, sq_pos + 40);
        for (size_t i = sq_lo; i < sq_hi; ++i) sel.push_back(divs[i]);

        const u64 target_r2 = std::min(n / 2, std::max<u64>(1000000ULL, r2_scale));
        auto it_r2 = std::lower_bound(divs.begin(), divs.end(), target_r2);
        size_t r2_pos = static_cast<size_t>(it_r2 - divs.begin());
        size_t r2_lo = (r2_pos > 48) ? (r2_pos - 48) : 0;
        size_t r2_hi = std::min(Nsz, r2_pos + 32);
        for (size_t i = r2_lo; i < r2_hi; ++i) sel.push_back(divs[i]);

        for (size_t i = 0; i < std::min<size_t>(48, Nsz); ++i) sel.push_back(divs[i]);

        std::sort(sel.begin(), sel.end());
        sel.erase(std::unique(sel.begin(), sel.end()), sel.end());
        if (sel.size() < max_divs) {
            size_t need = max_divs - sel.size();
            size_t stride = std::max<size_t>(1, Nsz / (need + 1));
            for (size_t i = 0; i < Nsz && sel.size() < max_divs; i += stride) {
                if (!std::binary_search(sel.begin(), sel.end(), divs[i])) {
                    sel.push_back(divs[i]);
                }
            }
            std::sort(sel.begin(), sel.end());
            sel.erase(std::unique(sel.begin(), sel.end()), sel.end());
        }
        if (sel.size() > max_divs) sel.resize(max_divs);
        divs = std::move(sel);
    }

    out.reserve(divs.size());
    for (u64 d : divs) {
        if (d <= static_cast<u64>(std::numeric_limits<i64>::max())) {
            out.push_back(static_cast<i64>(d));
        }
    }
}

// ---------- FastDiv, FlatValMap, GenValSet, 1M-slot R2Table, R1ModBucketTable ----------

struct FastDiv {
    i64 m = 1;
    u64 inv = 0;
    int shift = 0;

    void init(i64 d) {
        m = d;
        if (d >= 2) {
            int k = 63 - __builtin_clzll(static_cast<u64>(d));
            shift = 62 + k;
            inv = static_cast<u64>((static_cast<u128>(1) << shift) / static_cast<u64>(d));
        } else {
            shift = 0;
            inv = 0;
        }
    }

    inline void divmod(i64 x, i64& q, i64& rem) const {
        if (x < m) {
            q = 0;
            rem = x;
            return;
        }
        if (x < (1LL << 62)) {
            q = static_cast<i64>((static_cast<u128>(x) * static_cast<u128>(inv)) >> shift);
            rem = x - q * m;
            if (rem >= m) {
                rem -= m;
                ++q;
            }
        } else {
            q = x / m;
            rem = x % m;
        }
    }
};

template <typename V>
struct FlatValMap {
    std::vector<i64> keys;
    std::vector<V> vals;
    size_t mask = 0;
    size_t count = 0;

    void init(size_t expected) {
        size_t cap = next_pow2(expected * 2 + 8);
        keys.assign(cap, 0);
        vals.resize(cap);
        mask = cap - 1;
        count = 0;
    }

    void grow() {
        size_t new_cap = keys.size() * 2;
        std::vector<i64> old_keys = std::move(keys);
        std::vector<V> old_vals = std::move(vals);
        keys.assign(new_cap, 0);
        vals.resize(new_cap);
        mask = new_cap - 1;
        count = 0;
        for (size_t i = 0; i < old_keys.size(); ++i) {
            if (old_keys[i] != 0) {
                insert_if_absent(old_keys[i], old_vals[i]);
            }
        }
    }

    bool insert_if_absent(i64 k, const V& v) {
        if ((count + 1) * 2 >= keys.size()) grow();
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(k))) & mask;
        while (true) {
            i64 cur = keys[idx];
            if (cur == 0) {
                keys[idx] = k;
                vals[idx] = v;
                ++count;
                return true;
            }
            if (cur == k) return false;
            idx = (idx + 1) & mask;
        }
    }

    inline const V* find(i64 k) const {
        if (keys.empty()) return nullptr;
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(k))) & mask;
        while (true) {
            i64 cur = keys[idx];
            if (cur == k) return &vals[idx];
            if (cur == 0) return nullptr;
            idx = (idx + 1) & mask;
        }
    }
};

struct GenValSet {
    std::vector<i64> keys;
    std::vector<uint32_t> gens;
    size_t mask = 0;
    uint32_t cur_gen = 1;

    void init(size_t cap_pow2 = 131072) {
        keys.assign(cap_pow2, 0);
        gens.assign(cap_pow2, 0);
        mask = cap_pow2 - 1;
        cur_gen = 1;
    }

    void clear() {
        ++cur_gen;
        if (cur_gen == 0) {
            std::fill(gens.begin(), gens.end(), 0);
            cur_gen = 1;
        }
    }

    inline bool contains(i64 k) const {
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(k))) & mask;
        while (gens[idx] == cur_gen) {
            if (keys[idx] == k) return true;
            idx = (idx + 1) & mask;
        }
        return false;
    }

    inline bool insert(i64 k) {
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(k))) & mask;
        while (gens[idx] == cur_gen) {
            if (keys[idx] == k) return false;
            idx = (idx + 1) & mask;
        }
        keys[idx] = k;
        gens[idx] = cur_gen;
        return true;
    }
};

struct R2Table {
    static constexpr size_t CAP = 1048576;        // 2^20 slots * 16B = 16 MB
    static constexpr size_t MASK = CAP - 1;
    static constexpr size_t MAX_ENTRIES = 524288; // 2^19 max entries
    static constexpr size_t BLOOM_WORDS = 65536;  // 512 KB blocked Bloom filter
    static constexpr size_t BLOOM_MASK = BLOOM_WORDS - 1;

    struct Slot {
        u64 val;
        uint32_t recipe;
        uint32_t epoch;
    };

    std::vector<Slot> slots;
    std::vector<u64> bloom;
    std::array<std::vector<i64>, 65> bl_vals;
    std::array<std::vector<uint32_t>, 65> bl_recs;
    uint32_t cur_epoch = 1;
    size_t count = 0;
    size_t active_cap = MAX_ENTRIES;
    i64 max_val = 0;
    bool full = false;
    bool record_buckets = true;

    void ensure_init() {
        if (slots.empty()) {
            slots.resize(CAP);
            std::memset(slots.data(), 0, CAP * sizeof(Slot));
            bloom.assign(BLOOM_WORDS, 0ULL);
            cur_epoch = 1;
            count = 0;
            active_cap = MAX_ENTRIES;
            max_val = 0;
            full = false;
            record_buckets = true;
        }
    }

    void clear(size_t entry_cap = MAX_ENTRIES, bool enable_buckets = true) {
        ensure_init();
        ++cur_epoch;
        if (cur_epoch == 0) {
            std::memset(slots.data(), 0, CAP * sizeof(Slot));
            cur_epoch = 1;
        }
        std::memset(bloom.data(), 0, BLOOM_WORDS * sizeof(u64));
        for (int b = 0; b <= 64; ++b) {
            bl_vals[b].clear();
            bl_recs[b].clear();
        }
        count = 0;
        active_cap = std::min(entry_cap, MAX_ENTRIES);
        max_val = 0;
        full = false;
        record_buckets = enable_buckets;
    }

    inline bool insert_if_absent(i64 k, uint32_t recipe) {
        if (count >= active_cap) {
            full = true;
            return false;
        }
        const u64 uk = static_cast<u64>(k);
        const u64 h = splitmix64(uk);
        size_t idx = static_cast<size_t>(h) & MASK;
        while (true) {
            Slot& s = slots[idx];
            if (s.epoch != cur_epoch) {
                s.val = uk;
                s.recipe = recipe;
                s.epoch = cur_epoch;
                ++count;
                if (k > max_val) max_val = k;
                bloom[(h >> 18) & BLOOM_MASK] |=
                    (1ULL << (h & 63U)) | (1ULL << ((h >> 6) & 63U)) | (1ULL << ((h >> 12) & 63U));
                if (record_buckets && k >= 2) {
                    int bl = bitlen64(k);
                    if (bl >= 2 && bl <= 63) {
                        bl_vals[bl].push_back(k);
                        bl_recs[bl].push_back(recipe);
                    }
                }
                if (count >= active_cap) full = true;
                return true;
            }
            if (s.val == uk) return false;
            idx = (idx + 1) & MASK;
        }
    }

    inline bool find(i64 k, uint32_t& out_recipe) const {
        if (k < 1 || k > max_val) return false;
        const u64 uk = static_cast<u64>(k);
        const u64 h = splitmix64(uk);
        const u64 pat =
            (1ULL << (h & 63U)) | (1ULL << ((h >> 6) & 63U)) | (1ULL << ((h >> 12) & 63U));
        if ((bloom[(h >> 18) & BLOOM_MASK] & pat) != pat) return false;
        size_t idx = static_cast<size_t>(h) & MASK;
        while (true) {
            const Slot& s = slots[idx];
            if (s.epoch != cur_epoch) return false;
            if (s.val == uk) {
                out_recipe = s.recipe;
                return true;
            }
            idx = (idx + 1) & MASK;
        }
    }

    inline bool contains(i64 k) const {
        uint32_t dummy;
        return find(k, dummy);
    }
};

// Epoch-stamped Unrestricted v1 % M Residue Bucket Table for medium M in R1 (16..250,000).
// Stores up to 6 entries per (m_slot, rem = v1 % M): up to 2 from V (pool) + up to 4 from R1
// (preserving smallest & largest values so BOTH v1 < M AND v1 > M are discovered in O(1)!).
struct R1ModBucketTable {
    static constexpr size_t CAP = 262144; // 2^18 slots * 24B = 6 MB per thread
    static constexpr size_t MASK = CAP - 1;
    static constexpr size_t MAX_USED = 131072;

    struct Slot {
        uint32_t key;       // (m_slot << 20) | (rem & 0xFFFFF) -- rem < 250,000 < 2^18!
        uint32_t epoch;
        uint16_t items[6];  // pvals slot if is_r1_mask bit == 0, else r1_vals index
        uint8_t count;
        uint8_t is_r1_mask;
        uint8_t v_count;
        uint8_t pad;
    };

    std::vector<Slot> slots;
    uint32_t cur_epoch = 1;
    size_t used = 0;

    static inline uint32_t make_key(uint8_t m_slot, i64 rem) {
        return (static_cast<uint32_t>(m_slot) << 20) | static_cast<uint32_t>(rem & 0xFFFFFULL);
    }

    static inline size_t hash_key(uint32_t key) {
        return static_cast<size_t>(splitmix64(static_cast<u64>(key))) & MASK;
    }

    void ensure_init() {
        if (slots.empty()) {
            slots.resize(CAP);
            std::memset(slots.data(), 0, CAP * sizeof(Slot));
            cur_epoch = 1;
            used = 0;
        }
    }

    void clear() {
        ensure_init();
        ++cur_epoch;
        if (cur_epoch == 0) {
            std::memset(slots.data(), 0, CAP * sizeof(Slot));
            cur_epoch = 1;
        }
        used = 0;
    }

    inline void insert(uint8_t m_slot, i64 rem, uint16_t item_idx, bool is_r1, i64 val,
                       const std::vector<i64>& pvals, const std::vector<i64>& r1_vals) {
        if (rem < 0 || rem >= (1LL << 20)) return;
        const uint32_t key = make_key(m_slot, rem);
        size_t idx = hash_key(key);
        while (true) {
            Slot& s = slots[idx];
            if (s.epoch != cur_epoch) {
                if (used >= MAX_USED) return;
                s.key = key;
                s.epoch = cur_epoch;
                s.items[0] = item_idx;
                s.count = 1;
                s.is_r1_mask = is_r1 ? 1U : 0U;
                s.v_count = is_r1 ? 0U : 1U;
                ++used;
                return;
            }
            if (s.key == key) {
                for (uint8_t k = 0; k < s.count; ++k) {
                    bool kr1 = (((s.is_r1_mask >> k) & 1U) != 0U);
                    if (kr1 == is_r1 && s.items[k] == item_idx) return;
                }
                if (s.count < 6) {
                    uint8_t pos = s.count++;
                    s.items[pos] = item_idx;
                    if (is_r1) s.is_r1_mask |= static_cast<uint8_t>(1U << pos);
                    else ++s.v_count;
                    return;
                }
                // Bucket full (6 items): preserve V entries (up to 3) and diverse min/max R1 entries!
                if (!is_r1 && s.v_count < 3) {
                    // Evict an R1 entry (preferring middle-sized one)
                    int ev_pos = -1;
                    for (int k = 5; k >= 0; --k) {
                        if (((s.is_r1_mask >> k) & 1U) != 0U) {
                            ev_pos = k;
                            break;
                        }
                    }
                    if (ev_pos >= 0) {
                        s.items[ev_pos] = item_idx;
                        s.is_r1_mask &= static_cast<uint8_t>(~(1U << ev_pos));
                        ++s.v_count;
                    }
                    return;
                }
                if (is_r1) {
                    // Replace if strictly smaller than current min R1 or strictly larger than current max R1
                    int min_r1_pos = -1, max_r1_pos = -1;
                    i64 min_r1_v = std::numeric_limits<i64>::max();
                    i64 max_r1_v = -1;
                    int r1_cnt = 0;
                    for (int k = 0; k < 6; ++k) {
                        if (((s.is_r1_mask >> k) & 1U) != 0U) {
                            ++r1_cnt;
                            i64 kv = r1_vals[s.items[k]];
                            if (kv < min_r1_v) {
                                min_r1_v = kv;
                                min_r1_pos = k;
                            }
                            if (kv > max_r1_v) {
                                max_r1_v = kv;
                                max_r1_pos = k;
                            }
                        }
                    }
                    if (r1_cnt >= 2) {
                        if (val < min_r1_v && min_r1_pos >= 0) {
                            s.items[min_r1_pos] = item_idx;
                        } else if (val > max_r1_v && max_r1_pos >= 0) {
                            s.items[max_r1_pos] = item_idx;
                        }
                    }
                } else {
                    // V entry when v_count >= 3: replace largest V if smaller or smallest if larger?
                    // Keep smallest and largest V.
                    int mid_v_pos = -1;
                    i64 min_v = std::numeric_limits<i64>::max();
                    i64 max_v = -1;
                    for (int k = 0; k < 6; ++k) {
                        if (((s.is_r1_mask >> k) & 1U) == 0U) {
                            i64 kv = pvals[s.items[k]];
                            if (kv < min_v) min_v = kv;
                            if (kv > max_v) max_v = kv;
                        }
                    }
                    if (val < min_v || val > max_v) {
                        for (int k = 0; k < 6; ++k) {
                            if (((s.is_r1_mask >> k) & 1U) == 0U) {
                                i64 kv = pvals[s.items[k]];
                                if (kv != min_v && kv != max_v) {
                                    mid_v_pos = k;
                                    break;
                                }
                            }
                        }
                        if (mid_v_pos >= 0) s.items[mid_v_pos] = item_idx;
                    }
                }
                return;
            }
            idx = (idx + 1) & MASK;
        }
    }

    inline const Slot* find(uint8_t m_slot, i64 rem) const {
        if (used == 0 || rem < 0 || rem >= (1LL << 20)) return nullptr;
        const uint32_t key = make_key(m_slot, rem);
        size_t idx = hash_key(key);
        while (true) {
            const Slot& s = slots[idx];
            if (s.epoch != cur_epoch) return nullptr;
            if (s.key == key) return &s;
            idx = (idx + 1) & MASK;
        }
    }
};

static R2Table& get_thread_r2_table() {
    static thread_local R2Table tbl;
    tbl.ensure_init();
    return tbl;
}

static R1ModBucketTable& get_thread_mod_bucket_table() {
    static thread_local R1ModBucketTable tbl;
    tbl.ensure_init();
    return tbl;
}

// Compact Scale-Filtered Q2 = R1 op R1 Balanced-Tree MITM Buffer (<= 11.2 MiB per thread):
//   - q2_vals: up to 1,200,000 u64 values (9.6 MB), sorted in-place via 16-bit MSD radix sort
//   - r2_band: up to 200,000 u64 values (1.6 MB) for fast 6-op Q2 op R2 two-pointer scan
//   - heads/tails[65536]: 512 KB fixed scratch for in-place 16-bit MSD radix sort
struct Q2Table {
    std::vector<u64> q2_vals;
    std::vector<u64> r2_band;
    std::vector<uint32_t> heads16;
    std::vector<uint32_t> tails16;

    u64 built_snapshot_epoch = 0;
    std::vector<std::pair<i64, i64>> covered_bands;
    bool r2_band_built = false;
    i64 r2_band_max_t = 0;

    void ensure_init() {
        if (heads16.empty()) {
            heads16.assign(65536, 0U);
            tails16.assign(65536, 0U);
            q2_vals.reserve(262144);
            r2_band.reserve(65536);
        }
    }

    void invalidate() {
        built_snapshot_epoch = 0;
        covered_bands.clear();
        q2_vals.clear();
        r2_band.clear();
        r2_band_built = false;
        r2_band_max_t = 0;
    }

    bool bands_covered(u64 snap_epoch, const std::vector<std::pair<i64, i64>>& req) const {
        if (built_snapshot_epoch != snap_epoch || q2_vals.empty()) return false;
        for (const auto& rb : req) {
            bool ok = false;
            for (const auto& cb : covered_bands) {
                if (cb.first <= rb.first && cb.second >= rb.second) {
                    ok = true;
                    break;
                }
            }
            if (!ok) return false;
        }
        return true;
    }

    static void radix_sort_msd8(u64* data, size_t n, int shift) {
        if (n <= 64) {
            std::sort(data, data + n);
            return;
        }
        uint32_t counts[256] = {};
        for (size_t i = 0; i < n; ++i) {
            ++counts[(data[i] >> shift) & 0xFFU];
        }
        uint32_t heads[256];
        uint32_t tails[256];
        uint32_t orig_heads[256];
        uint32_t pos = 0;
        uint32_t non_empty_digits[256];
        int n_non_empty = 0;
        for (uint32_t d = 0; d < 256; ++d) {
            orig_heads[d] = pos;
            heads[d] = pos;
            pos += counts[d];
            tails[d] = pos;
            if (counts[d] > 0) non_empty_digits[n_non_empty++] = d;
        }
        if (n_non_empty <= 1) {
            if (shift >= 8) radix_sort_msd8(data, n, shift - 8);
            return;
        }
        for (int bi = 0; bi < n_non_empty; ++bi) {
            const uint32_t d = non_empty_digits[bi];
            while (heads[d] < tails[d]) {
                u64 v = data[heads[d]];
                uint32_t td = static_cast<uint32_t>((v >> shift) & 0xFFU);
                if (td == d) {
                    ++heads[d];
                } else {
                    while (td != d) {
                        u64 nxt = data[heads[td]];
                        data[heads[td]++] = v;
                        v = nxt;
                        td = static_cast<uint32_t>((v >> shift) & 0xFFU);
                    }
                    data[heads[d]++] = v;
                }
            }
        }
        if (shift >= 8) {
            for (int bi = 0; bi < n_non_empty; ++bi) {
                const uint32_t d = non_empty_digits[bi];
                const uint32_t cnt = tails[d] - orig_heads[d];
                if (cnt > 1) {
                    radix_sort_msd8(data + orig_heads[d], cnt, shift - 8);
                }
            }
        }
    }

    void radix_sort_16_inplace(std::vector<u64>& arr) {
        const size_t n = arr.size();
        if (n <= 64) {
            std::sort(arr.begin(), arr.end());
            return;
        }
        ensure_init();
        u64* data = arr.data();
        u64 max_v = 0;
        for (size_t i = 0; i < n; ++i) {
            if (data[i] > max_v) max_v = data[i];
        }
        if (max_v == 0) return;
        const int top_bit = 63 - __builtin_clzll(max_v);
        const int shift = (top_bit / 16) * 16;

        std::memset(tails16.data(), 0, 65536 * sizeof(uint32_t));
        for (size_t i = 0; i < n; ++i) {
            ++tails16[(data[i] >> shift) & 0xFFFFU];
        }

        struct Bucket16 {
            uint32_t digit;
            uint32_t start;
            uint32_t end;
        };
        std::vector<Bucket16> buckets;
        buckets.reserve(4096);

        uint32_t pos = 0;
        for (uint32_t d = 0; d < 65536; ++d) {
            const uint32_t cnt = tails16[d];
            heads16[d] = pos;
            tails16[d] = pos + cnt;
            if (cnt > 0) {
                buckets.push_back({d, pos, pos + cnt});
                pos += cnt;
            }
        }

        if (buckets.size() <= 1) {
            if (shift >= 8) radix_sort_msd8(data, n, shift - 8);
            return;
        }

        for (const auto& b : buckets) {
            const uint32_t d = b.digit;
            while (heads16[d] < tails16[d]) {
                u64 v = data[heads16[d]];
                uint32_t td = static_cast<uint32_t>((v >> shift) & 0xFFFFU);
                if (td == d) {
                    ++heads16[d];
                } else {
                    while (td != d) {
                        u64 nxt = data[heads16[td]];
                        data[heads16[td]++] = v;
                        v = nxt;
                        td = static_cast<uint32_t>((v >> shift) & 0xFFFFU);
                    }
                    data[heads16[d]++] = v;
                }
            }
        }

        if (shift >= 8) {
            for (const auto& b : buckets) {
                const uint32_t cnt = b.end - b.start;
                if (cnt > 1) {
                    if (cnt <= 64) {
                        std::sort(data + b.start, data + b.end);
                    } else {
                        radix_sort_msd8(data + b.start, cnt, shift - 8);
                    }
                }
            }
        }
    }

    inline bool contains(i64 x) const {
        if (x < 1 || q2_vals.empty()) return false;
        const u64 ux = static_cast<u64>(x);
        if (ux < q2_vals.front() || ux > q2_vals.back()) return false;
        return std::binary_search(q2_vals.begin(), q2_vals.end(), ux);
    }
};

static Q2Table& get_thread_q2_table() {
    static thread_local Q2Table tbl;
    tbl.ensure_init();
    return tbl;
}

// ---------- Exact Internal Self-Verifier (matches src/verifier.py) ----------

static bool verify_program(const Puzzle& p, const std::vector<Instr>& prog) {
    if (static_cast<int>(prog.size()) > MAX_INSTRUCTIONS) return false;
    const int R = p.registers;
    if (R <= 0 || R > 64) return false;
    if (static_cast<int>(p.starting_values.size()) > R) return false;

    i64 regs[64];
    uint8_t defined[64];
    std::memset(defined, 0, sizeof(defined));
    for (size_t idx = 0; idx < p.starting_values.size(); ++idx) {
        regs[idx] = p.starting_values[idx];
        defined[idx] = 1;
    }

    std::vector<i64> uniq_targets = p.targets;
    std::sort(uniq_targets.begin(), uniq_targets.end());
    uniq_targets.erase(std::unique(uniq_targets.begin(), uniq_targets.end()), uniq_targets.end());

    std::vector<uint8_t> covered(uniq_targets.size(), 0);
    size_t remaining = uniq_targets.size();

    auto mark_covered = [&](i64 val) {
        auto it = std::lower_bound(uniq_targets.begin(), uniq_targets.end(), val);
        if (it != uniq_targets.end() && *it == val) {
            size_t pos = static_cast<size_t>(it - uniq_targets.begin());
            if (!covered[pos]) {
                covered[pos] = 1;
                --remaining;
            }
        }
    };

    for (i64 sv : p.starting_values) mark_covered(sv);

    size_t exact_bytes = 2;
    for (size_t step = 0; step < prog.size(); ++step) {
        const Instr& ins = prog[step];
        if (ins.op > 3) return false;
        if (ins.i >= R || ins.j >= R || ins.d >= R) return false;
        if (!defined[ins.i] || !defined[ins.j]) return false;

        i64 rv = 0;
        if (!safe_eval_op(ins.op, regs[ins.i], regs[ins.j], p.value_limit, rv)) return false;

        regs[ins.d] = rv;
        defined[ins.d] = 1;
        mark_covered(rv);

        exact_bytes += 8 + (step > 0 ? 1 : 0) + (ins.i >= 10 ? 2 : 1) + (ins.j >= 10 ? 2 : 1) +
                       (ins.d >= 10 ? 2 : 1);
    }
    if (exact_bytes > MAX_PROGRAM_BYTES) return false;
    return remaining == 0;
}

static bool verify_program_excluding_set(const Puzzle& p, const std::vector<Instr>& prog,
                                         const std::vector<i64>& excluded_sorted) {
    if (static_cast<int>(prog.size()) > MAX_INSTRUCTIONS) return false;
    const int R = p.registers;
    if (R <= 0 || R > 64) return false;
    if (static_cast<int>(p.starting_values.size()) > R) return false;

    i64 regs[64];
    uint8_t defined[64];
    std::memset(defined, 0, sizeof(defined));
    for (size_t idx = 0; idx < p.starting_values.size(); ++idx) {
        regs[idx] = p.starting_values[idx];
        defined[idx] = 1;
    }

    std::vector<i64> uniq_targets;
    uniq_targets.reserve(p.targets.size());
    for (i64 t : p.targets) {
        if (!std::binary_search(excluded_sorted.begin(), excluded_sorted.end(), t)) {
            uniq_targets.push_back(t);
        }
    }
    std::sort(uniq_targets.begin(), uniq_targets.end());
    uniq_targets.erase(std::unique(uniq_targets.begin(), uniq_targets.end()), uniq_targets.end());

    std::vector<uint8_t> covered(uniq_targets.size(), 0);
    size_t remaining = uniq_targets.size();

    auto mark_covered = [&](i64 val) {
        auto it = std::lower_bound(uniq_targets.begin(), uniq_targets.end(), val);
        if (it != uniq_targets.end() && *it == val) {
            size_t pos = static_cast<size_t>(it - uniq_targets.begin());
            if (!covered[pos]) {
                covered[pos] = 1;
                --remaining;
            }
        }
    };

    for (i64 sv : p.starting_values) mark_covered(sv);

    for (size_t step = 0; step < prog.size(); ++step) {
        const Instr& ins = prog[step];
        if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R) return false;
        if (!defined[ins.i] || !defined[ins.j]) return false;
        i64 rv = 0;
        if (!safe_eval_op(ins.op, regs[ins.i], regs[ins.j], p.value_limit, rv)) return false;
        regs[ins.d] = rv;
        defined[ins.d] = 1;
        mark_covered(rv);
    }
    return remaining == 0;
}

static inline bool accept_if_shorter(const Puzzle& p, std::vector<Instr>& best,
                                     const std::vector<Instr>& cand) {
    if (cand.size() < best.size() && verify_program(p, cand)) {
        best = cand;
        return true;
    }
    return false;
}

static std::pair<int, int> compute_liveness_metrics(const std::vector<Instr>& prog) {
    const size_t L = prog.size();
    u64 lmask = 0ULL;
    int peak = 0;
    int sum = 0;
    for (size_t rk = L; rk > 0; --rk) {
        size_t k = rk - 1;
        lmask &= ~(1ULL << prog[k].d);
        lmask |= (1ULL << prog[k].i);
        lmask |= (1ULL << prog[k].j);
        int cnt = __builtin_popcountll(lmask);
        if (cnt > peak) peak = cnt;
        sum += cnt;
    }
    return {peak, sum};
}

// ---------- Exact Backward DCE ----------

static std::vector<Instr> run_dce_excluding_set(const Puzzle& p, const std::vector<Instr>& prog,
                                                const std::vector<i64>& excluded_sorted,
                                                std::vector<uint8_t>* out_keep = nullptr) {
    const size_t L = prog.size();
    const int R = p.registers;
    if (L == 0 || R <= 0 || R > 64) {
        if (out_keep) out_keep->assign(L, 1);
        return prog;
    }

    std::vector<i64> uniq_targets;
    uniq_targets.reserve(p.targets.size());
    for (i64 t : p.targets) {
        if (!std::binary_search(excluded_sorted.begin(), excluded_sorted.end(), t)) {
            uniq_targets.push_back(t);
        }
    }
    std::sort(uniq_targets.begin(), uniq_targets.end());
    uniq_targets.erase(std::unique(uniq_targets.begin(), uniq_targets.end()), uniq_targets.end());
    const size_t NT = uniq_targets.size();

    auto find_target_idx = [&](i64 val) -> int {
        auto it = std::lower_bound(uniq_targets.begin(), uniq_targets.end(), val);
        if (it != uniq_targets.end() && *it == val) {
            return static_cast<int>(it - uniq_targets.begin());
        }
        return -1;
    };

    i64 regs[64];
    uint8_t defined[64];
    std::memset(regs, 0, sizeof(regs));
    std::memset(defined, 0, sizeof(defined));
    std::vector<uint8_t> covered_by_sv(NT, 0);
    for (size_t idx = 0; idx < p.starting_values.size(); ++idx) {
        regs[idx] = p.starting_values[idx];
        defined[idx] = 1;
        int ti = find_target_idx(regs[idx]);
        if (ti >= 0) covered_by_sv[static_cast<size_t>(ti)] = 1;
    }

    std::vector<int> step_target_idx(L, -1);
    std::vector<int> first_hit(NT, -1);
    for (size_t k = 0; k < L; ++k) {
        const Instr& ins = prog[k];
        if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R) return prog;
        if (!defined[ins.i] || !defined[ins.j]) return prog;
        i64 rv = 0;
        if (!safe_eval_op(ins.op, regs[ins.i], regs[ins.j], p.value_limit, rv)) return prog;
        regs[ins.d] = rv;
        defined[ins.d] = 1;
        int ti = find_target_idx(rv);
        step_target_idx[k] = ti;
        if (ti >= 0 && !covered_by_sv[static_cast<size_t>(ti)] &&
            first_hit[static_cast<size_t>(ti)] == -1) {
            first_hit[static_cast<size_t>(ti)] = static_cast<int>(k);
        }
    }

    bool reg_live[64];
    std::memset(reg_live, 0, sizeof(reg_live));
    std::vector<uint8_t> target_kept = covered_by_sv;
    std::vector<uint8_t> keep(L, 0);
    size_t kept_count = 0;

    for (size_t rk = L; rk > 0; --rk) {
        const size_t k = rk - 1;
        const Instr& ins = prog[k];
        const int ti = step_target_idx[k];
        bool need = reg_live[ins.d];
        if (!need && ti >= 0 && !target_kept[static_cast<size_t>(ti)] &&
            first_hit[static_cast<size_t>(ti)] == static_cast<int>(k)) {
            need = true;
        }
        if (need) {
            keep[k] = 1;
            ++kept_count;
            if (ti >= 0) target_kept[static_cast<size_t>(ti)] = 1;
            reg_live[ins.d] = false;
            reg_live[ins.i] = true;
            reg_live[ins.j] = true;
        }
    }

    if (out_keep) *out_keep = keep;
    if (kept_count >= L) return prog;

    std::vector<Instr> compacted;
    compacted.reserve(kept_count);
    for (size_t k = 0; k < L; ++k) {
        if (keep[k]) compacted.push_back(prog[k]);
    }
    if (excluded_sorted.empty()) {
        if (verify_program(p, compacted)) return compacted;
    } else {
        if (verify_program_excluding_set(p, compacted, excluded_sorted)) return compacted;
    }
    if (out_keep) out_keep->assign(L, 1);
    return prog;
}

static std::vector<Instr> run_dce(const Puzzle& p, const std::vector<Instr>& prog) {
    static const std::vector<i64> empty_excl;
    return run_dce_excluding_set(p, prog, empty_excl, nullptr);
}

static std::vector<Instr> run_dce_excluding_one(const Puzzle& p, const std::vector<Instr>& prog,
                                                i64 excl, std::vector<uint8_t>* out_keep = nullptr) {
    std::vector<i64> ex = {excl};
    return run_dce_excluding_set(p, prog, ex, out_keep);
}

// ---------- Exact Live-Register CSE ----------

static std::vector<Instr> run_live_reg_cse(const Puzzle& p, const std::vector<Instr>& prog) {
    const size_t L = prog.size();
    const int R = p.registers;
    if (L <= 1 || R <= 0 || R > 64) return prog;

    std::vector<Instr> cur = prog;
    bool changed = true;
    int iter = 0;
    while (changed && iter < 8) {
        changed = false;
        ++iter;
        const size_t curL = cur.size();
        if (curL <= 1) break;

        std::vector<std::array<int, 64>> next_write(curL);
        std::array<int, 64> nw;
        nw.fill(static_cast<int>(curL));
        for (size_t rk = curL; rk > 0; --rk) {
            size_t k = rk - 1;
            next_write[k] = nw;
            nw[cur[k].d] = static_cast<int>(k);
        }

        i64 regs[64];
        uint8_t defined[64];
        std::memset(regs, 0, sizeof(regs));
        std::memset(defined, 0, sizeof(defined));
        for (size_t idx = 0; idx < p.starting_values.size(); ++idx) {
            regs[idx] = p.starting_values[idx];
            defined[idx] = 1;
        }

        for (size_t k = 0; k < curL; ++k) {
            const Instr& ins = cur[k];
            if (!defined[ins.i] || !defined[ins.j]) break;
            i64 rv = 0;
            if (!safe_eval_op(ins.op, regs[ins.i], regs[ins.j], p.value_limit, rv)) break;

            const int end_d = next_write[k][ins.d];
            int last_read = -1;
            for (int m = static_cast<int>(k) + 1; m <= end_d && m < static_cast<int>(curL); ++m) {
                if (cur[m].i == ins.d || cur[m].j == ins.d) last_read = m;
            }

            int chosen_rex = -1;
            if (defined[ins.d] && regs[ins.d] == rv) {
                chosen_rex = ins.d;
            } else {
                for (int r = 0; r < R; ++r) {
                    if (!defined[r] || regs[r] != rv) continue;
                    if (last_read == -1 || next_write[k][r] >= last_read) {
                        chosen_rex = r;
                        break;
                    }
                }
            }

            if (chosen_rex >= 0) {
                std::vector<Instr> cand = cur;
                if (chosen_rex != ins.d) {
                    for (int m = static_cast<int>(k) + 1; m <= end_d && m < static_cast<int>(curL); ++m) {
                        if (cand[m].i == ins.d) cand[m].i = static_cast<uint8_t>(chosen_rex);
                        if (cand[m].j == ins.d) cand[m].j = static_cast<uint8_t>(chosen_rex);
                    }
                }
                cand.erase(cand.begin() + static_cast<ptrdiff_t>(k));
                if (verify_program(p, cand)) {
                    cur = std::move(cand);
                    changed = true;
                    break;
                }
            }

            regs[ins.d] = rv;
            defined[ins.d] = 1;
        }
    }
    return cur;
}

// ---------- Global SSA DAG, Structural Analysis, Allocation, Min-Liveness Rescheduling ----------

struct SsaNode {
    i64 val = 0;
    uint8_t op = 0;
    int in_a = -1;
    int in_b = -1;
    bool is_sv = false;
    bool is_target = false;
};

static bool extract_ssa_dag(const Puzzle& p, const std::vector<Instr>& prog,
                            std::vector<SsaNode>& out_nodes) {
    const size_t L = prog.size();
    const int R = p.registers;
    const int n_sv = static_cast<int>(p.starting_values.size());
    if (R <= 0 || R > 64 || n_sv > R) return false;

    std::vector<i64> uniq_targets = p.targets;
    std::sort(uniq_targets.begin(), uniq_targets.end());
    uniq_targets.erase(std::unique(uniq_targets.begin(), uniq_targets.end()), uniq_targets.end());
    auto is_target_val = [&](i64 v) -> bool {
        return std::binary_search(uniq_targets.begin(), uniq_targets.end(), v);
    };

    out_nodes.clear();
    out_nodes.reserve(static_cast<size_t>(n_sv) + L);

    i64 regs[64];
    uint8_t defined[64];
    int reg_node[64];
    std::memset(regs, 0, sizeof(regs));
    std::memset(defined, 0, sizeof(defined));
    for (int r = 0; r < 64; ++r) reg_node[r] = -1;

    for (int i = 0; i < n_sv; ++i) {
        i64 v = p.starting_values[i];
        regs[i] = v;
        defined[i] = 1;
        reg_node[i] = i;
        out_nodes.push_back({v, 0, -1, -1, true, is_target_val(v)});
    }

    for (size_t k = 0; k < L; ++k) {
        const Instr& ins = prog[k];
        if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R) return false;
        if (!defined[ins.i] || !defined[ins.j]) return false;
        i64 rv = 0;
        if (!safe_eval_op(ins.op, regs[ins.i], regs[ins.j], p.value_limit, rv)) return false;
        int nid = static_cast<int>(out_nodes.size());
        out_nodes.push_back({rv, ins.op, reg_node[ins.i], reg_node[ins.j], false, is_target_val(rv)});
        regs[ins.d] = rv;
        defined[ins.d] = 1;
        reg_node[ins.d] = nid;
    }
    return true;
}

struct StructuralMetrics {
    int shared_ops = 0;
    int locked_targets_excl0 = 0;
    int peak_live = 0;
    int sum_live = 0;
};

struct SsaAnalysis {
    std::vector<SsaNode> nodes;
    std::vector<std::vector<int>> fwd_adj;
    std::vector<std::vector<int>> target_nodes;
    std::vector<u64> reach_mask;
    std::vector<int> dep_count;
    std::vector<int> target_excl;
    std::vector<double> target_marg;
    std::vector<int> target_first_u;
    StructuralMetrics metrics;
    bool valid = false;
};

static SsaAnalysis analyze_ssa_structure(const Puzzle& p, const std::vector<Instr>& prog,
                                         const std::vector<i64>& req_targets) {
    SsaAnalysis ana;
    if (!extract_ssa_dag(p, prog, ana.nodes)) return ana;
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int N = static_cast<int>(ana.nodes.size());
    const size_t NT = req_targets.size();

    ana.fwd_adj.assign(N, {});
    ana.target_nodes.assign(NT, {});
    ana.target_first_u.assign(NT, -1);
    std::vector<int> node_ti(N, -1);

    for (int u = n_sv; u < N; ++u) {
        if (ana.nodes[u].in_a >= 0) ana.fwd_adj[ana.nodes[u].in_a].push_back(u);
        if (ana.nodes[u].in_b >= 0 && ana.nodes[u].in_b != ana.nodes[u].in_a) {
            ana.fwd_adj[ana.nodes[u].in_b].push_back(u);
        }
        if (ana.nodes[u].is_target) {
            auto it = std::lower_bound(req_targets.begin(), req_targets.end(), ana.nodes[u].val);
            if (it != req_targets.end() && *it == ana.nodes[u].val) {
                int ti = static_cast<int>(it - req_targets.begin());
                node_ti[u] = ti;
                ana.target_nodes[static_cast<size_t>(ti)].push_back(u);
                if (ana.target_first_u[static_cast<size_t>(ti)] == -1) {
                    ana.target_first_u[static_cast<size_t>(ti)] = u;
                }
            }
        }
    }

    ana.dep_count.assign(N, 0);
    ana.target_excl.assign(NT, 0);
    ana.target_marg.assign(NT, 0.0);

    if (NT <= 64) {
        ana.reach_mask.assign(N, 0ULL);
        for (int u = N - 1; u >= n_sv; --u) {
            u64 m = 0ULL;
            if (node_ti[u] >= 0) m |= (1ULL << static_cast<unsigned>(node_ti[u]));
            for (int c : ana.fwd_adj[u]) m |= ana.reach_mask[c];
            ana.reach_mask[u] = m;
            int dc = __builtin_popcountll(m);
            ana.dep_count[u] = dc;
            if (dc >= 2) ++ana.metrics.shared_ops;
            if (dc == 1) {
                int ti = __builtin_ctzll(m);
                ++ana.target_excl[static_cast<size_t>(ti)];
                ana.target_marg[static_cast<size_t>(ti)] += 1.0;
            } else if (dc >= 2) {
                double share = 1.0 / static_cast<double>(dc);
                u64 tmp = m;
                while (tmp) {
                    int ti = __builtin_ctzll(tmp);
                    tmp &= tmp - 1ULL;
                    ana.target_marg[static_cast<size_t>(ti)] += share;
                }
            }
        }
        for (size_t ti = 0; ti < NT; ++ti) {
            if (ana.target_excl[ti] == 0) ++ana.metrics.locked_targets_excl0;
        }
    } else {
        std::vector<uint8_t> vis(N, 0);
        std::vector<int> stk;
        for (size_t ti = 0; ti < NT; ++ti) {
            if (ana.target_nodes[ti].empty()) continue;
            std::fill(vis.begin(), vis.end(), 0);
            stk.clear();
            for (int tn : ana.target_nodes[ti]) {
                if (!vis[tn]) {
                    vis[tn] = 1;
                    stk.push_back(tn);
                }
            }
            while (!stk.empty()) {
                int u = stk.back();
                stk.pop_back();
                if (u < n_sv) continue;
                ++ana.dep_count[u];
                if (ana.nodes[u].in_a >= n_sv && !vis[ana.nodes[u].in_a]) {
                    vis[ana.nodes[u].in_a] = 1;
                    stk.push_back(ana.nodes[u].in_a);
                }
                if (ana.nodes[u].in_b >= n_sv && !vis[ana.nodes[u].in_b]) {
                    vis[ana.nodes[u].in_b] = 1;
                    stk.push_back(ana.nodes[u].in_b);
                }
            }
        }
        for (int u = n_sv; u < N; ++u) {
            if (ana.dep_count[u] >= 2) ++ana.metrics.shared_ops;
        }
        for (size_t ti = 0; ti < NT; ++ti) {
            std::vector<Instr> p_ex = run_dce_excluding_one(p, prog, req_targets[ti], nullptr);
            int ex = static_cast<int>(prog.size()) - static_cast<int>(p_ex.size());
            ana.target_excl[ti] = ex;
            ana.target_marg[ti] = static_cast<double>(std::max(1, ex));
            if (ex == 0) ++ana.metrics.locked_targets_excl0;
        }
    }

    auto lm = compute_liveness_metrics(prog);
    ana.metrics.peak_live = lm.first;
    ana.metrics.sum_live = lm.second;
    ana.valid = true;
    return ana;
}

static bool allocate_ssa_lazy(const Puzzle& p, const std::vector<SsaNode>& nodes,
                              const std::vector<int>& kept_order,
                              std::vector<Instr>& out_prog) {
    const int R = p.registers;
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int N = static_cast<int>(nodes.size());
    const int M = static_cast<int>(kept_order.size());

    std::vector<int> last_use(N, -1);
    for (int pos = 0; pos < M; ++pos) {
        const SsaNode& nd = nodes[kept_order[pos]];
        if (nd.in_a >= 0) last_use[nd.in_a] = pos;
        if (nd.in_b >= 0) last_use[nd.in_b] = pos;
    }

    int reg_node[64];
    i64 reg_val[64];
    int reg_time[64];
    std::vector<int> node_reg(N, -1);

    for (int r = 0; r < 64; ++r) {
        reg_node[r] = -1;
        reg_val[r] = 0;
        reg_time[r] = -1000;
    }
    for (int r = 0; r < n_sv; ++r) {
        reg_node[r] = r;
        reg_val[r] = p.starting_values[r];
        reg_time[r] = -1;
        node_reg[r] = r;
    }

    out_prog.clear();
    out_prog.reserve(static_cast<size_t>(M));

    for (int pos = 0; pos < M; ++pos) {
        const int u = kept_order[pos];
        const SsaNode& nd = nodes[u];
        const int ra = node_reg[nd.in_a];
        const int rb = node_reg[nd.in_b];
        if (ra < 0 || rb < 0) return false;

        reg_time[ra] = pos;
        reg_time[rb] = pos;

        int best_d = -1;
        for (int r = 0; r < R; ++r) {
            if (reg_node[r] == -1) {
                best_d = r;
                break;
            }
        }

        if (best_d < 0) {
            int64_t best_evict_score = std::numeric_limits<int64_t>::max();
            for (int r = 0; r < R; ++r) {
                int holder = reg_node[r];
                bool is_dead = (last_use[holder] < pos) ||
                               (last_use[holder] == pos && (holder == nd.in_a || holder == nd.in_b));
                if (!is_dead) continue;

                int64_t keep_score = 0;
                i64 hv = reg_val[r];

                bool is_dup = false;
                for (int r2 = 0; r2 < R; ++r2) {
                    if (r2 != r && reg_node[r2] >= 0 && reg_val[r2] == hv) {
                        is_dup = true;
                        break;
                    }
                }
                if (is_dup) {
                    keep_score = -1000000LL + reg_time[r];
                } else {
                    if (hv == 1 || hv == 2) keep_score += 200000LL;
                    else if (hv <= 64) keep_score += 80000LL;
                    else if (hv <= MEDIUM_ANCHOR_MAX) keep_score += 30000LL;
                    if (nodes[holder].is_target) keep_score += 120000LL;
                    if (nodes[holder].is_sv) keep_score += 15000LL;
                    keep_score += static_cast<int64_t>(reg_time[r]) * 10LL;
                }

                if (keep_score < best_evict_score) {
                    best_evict_score = keep_score;
                    best_d = r;
                }
            }
        }

        if (best_d < 0) return false;

        out_prog.push_back({nd.op, static_cast<uint8_t>(ra), static_cast<uint8_t>(rb),
                            static_cast<uint8_t>(best_d)});

        int prev_holder = reg_node[best_d];
        if (prev_holder >= 0) node_reg[prev_holder] = -1;
        reg_node[best_d] = u;
        reg_val[best_d] = nd.val;
        reg_time[best_d] = pos;
        node_reg[u] = best_d;
    }

    return true;
}

static std::vector<int> reschedule_ssa_min_liveness(const std::vector<SsaNode>& nodes,
                                                    const std::vector<int>& kept_nodes,
                                                    int tie_mode) {
    const int N = static_cast<int>(nodes.size());
    const int M = static_cast<int>(kept_nodes.size());
    if (M <= 1) return kept_nodes;

    std::vector<int> orig_pos(N, -1);
    for (int i = 0; i < M; ++i) orig_pos[kept_nodes[i]] = i;

    std::vector<std::vector<int>> consumers(N);
    std::vector<int> rem_uses(N, 0);
    std::vector<int> in_deg(N, 0);

    for (int u : kept_nodes) {
        int p1 = nodes[u].in_a;
        int p2 = (nodes[u].in_b != p1) ? nodes[u].in_b : -1;
        if (p1 >= 0) {
            consumers[p1].push_back(u);
            ++rem_uses[p1];
            if (!nodes[p1].is_sv) ++in_deg[u];
        }
        if (p2 >= 0) {
            consumers[p2].push_back(u);
            ++rem_uses[p2];
            if (!nodes[p2].is_sv) ++in_deg[u];
        }
    }

    std::vector<int> total_uses = rem_uses;
    std::vector<int> desc_weight(N, 1);
    for (int i = M - 1; i >= 0; --i) {
        int u = kept_nodes[i];
        int w = 1;
        for (int c : consumers[u]) w += desc_weight[c];
        desc_weight[u] = std::min(w, 100000);
    }

    std::vector<int> ready;
    ready.reserve(static_cast<size_t>(M));
    for (int u : kept_nodes) {
        if (in_deg[u] == 0) ready.push_back(u);
    }

    std::vector<int> order;
    order.reserve(static_cast<size_t>(M));

    while (!ready.empty()) {
        size_t best_idx = 0;
        int best_delta = 1000;
        int best_k1 = 1000000;
        int best_k2 = 1000000;
        int best_k3 = 1000000;
        int best_pos = 1000000;

        for (size_t idx = 0; idx < ready.size(); ++idx) {
            int u = ready[idx];
            int p1 = nodes[u].in_a;
            int p2 = (nodes[u].in_b != p1) ? nodes[u].in_b : -1;
            int freed = 0;
            int min_prem = 1000000;
            int sum_prem = 0;
            if (p1 >= 0) {
                if (rem_uses[p1] == 1) ++freed;
                if (rem_uses[p1] < min_prem) min_prem = rem_uses[p1];
                sum_prem += rem_uses[p1];
            }
            if (p2 >= 0) {
                if (rem_uses[p2] == 1) ++freed;
                if (rem_uses[p2] < min_prem) min_prem = rem_uses[p2];
                sum_prem += rem_uses[p2];
            }
            int creates = (rem_uses[u] > 0) ? 1 : 0;
            int delta = creates - freed;

            int k1, k2, k3;
            if (tie_mode == 0) {
                k1 = nodes[u].is_target ? 0 : 1;
                k2 = min_prem;
                k3 = desc_weight[u];
            } else {
                k1 = sum_prem;
                k2 = desc_weight[u];
                k3 = total_uses[u];
            }
            int opos = orig_pos[u];

            bool better = false;
            if (delta != best_delta) better = (delta < best_delta);
            else if (k1 != best_k1) better = (k1 < best_k1);
            else if (k2 != best_k2) better = (k2 < best_k2);
            else if (k3 != best_k3) better = (k3 < best_k3);
            else better = (opos < best_pos);

            if (better) {
                best_idx = idx;
                best_delta = delta;
                best_k1 = k1;
                best_k2 = k2;
                best_k3 = k3;
                best_pos = opos;
            }
        }

        int u = ready[best_idx];
        ready[best_idx] = ready.back();
        ready.pop_back();
        order.push_back(u);

        int p1 = nodes[u].in_a;
        int p2 = (nodes[u].in_b != p1) ? nodes[u].in_b : -1;
        if (p1 >= 0) --rem_uses[p1];
        if (p2 >= 0) --rem_uses[p2];

        for (int c : consumers[u]) {
            if (--in_deg[c] == 0) {
                ready.push_back(c);
            }
        }
    }

    if (static_cast<int>(order.size()) != M) return kept_nodes;
    return order;
}

// General SSA DAG compiler: min-dependency DCE + topological sort (cycle-safe) + lazy allocation
// + min-liveness rescheduling + exact self-verification.
static bool compile_ssa_dag(const Puzzle& p, const std::vector<SsaNode>& nodes,
                            bool allow_resched, size_t max_len_accept,
                            std::vector<Instr>& out_prog) {
    const int n_sv = static_cast<int>(p.starting_values.size());
    const int N = static_cast<int>(nodes.size());
    if (N < n_sv) return false;

    std::vector<i64> uniq_targets = p.targets;
    std::sort(uniq_targets.begin(), uniq_targets.end());
    uniq_targets.erase(std::unique(uniq_targets.begin(), uniq_targets.end()), uniq_targets.end());
    const size_t NT = uniq_targets.size();

    std::vector<std::vector<int>> occ(NT);
    std::vector<uint8_t> covered_sv(NT, 0);
    for (int u = 0; u < N; ++u) {
        auto it = std::lower_bound(uniq_targets.begin(), uniq_targets.end(), nodes[u].val);
        if (it != uniq_targets.end() && *it == nodes[u].val) {
            size_t ti = static_cast<size_t>(it - uniq_targets.begin());
            if (u < n_sv) covered_sv[ti] = 1;
            else occ[ti].push_back(u);
        }
    }

    std::vector<uint8_t> needed(N, 0);
    std::vector<int> stk;
    stk.reserve(N);
    auto mark_ancestors = [&](int root) {
        if (root < n_sv || needed[root]) return;
        stk.clear();
        stk.push_back(root);
        while (!stk.empty()) {
            int x = stk.back();
            stk.pop_back();
            if (x < n_sv || needed[x]) continue;
            needed[x] = 1;
            if (nodes[x].in_a >= n_sv && !needed[nodes[x].in_a]) stk.push_back(nodes[x].in_a);
            if (nodes[x].in_b >= n_sv && !needed[nodes[x].in_b]) stk.push_back(nodes[x].in_b);
        }
    };

    for (size_t ti = 0; ti < NT; ++ti) {
        if (covered_sv[ti]) continue;
        if (occ[ti].empty()) return false;
        if (occ[ti].size() == 1) mark_ancestors(occ[ti][0]);
    }

    std::vector<uint8_t> vis(N, 0);
    for (size_t ti = 0; ti < NT; ++ti) {
        if (covered_sv[ti] || occ[ti].size() <= 1) continue;
        bool already = false;
        for (int u : occ[ti]) {
            if (needed[u]) {
                already = true;
                break;
            }
        }
        if (already) continue;
        int best_u = occ[ti][0];
        int best_cost = INF_COST;
        for (int u : occ[ti]) {
            int add_cnt = 0;
            stk.clear();
            stk.push_back(u);
            std::vector<int> touched;
            while (!stk.empty()) {
                int x = stk.back();
                stk.pop_back();
                if (x < n_sv || needed[x] || vis[x]) continue;
                vis[x] = 1;
                touched.push_back(x);
                ++add_cnt;
                if (add_cnt >= best_cost) break;
                if (nodes[x].in_a >= n_sv) stk.push_back(nodes[x].in_a);
                if (nodes[x].in_b >= n_sv) stk.push_back(nodes[x].in_b);
            }
            for (int x : touched) vis[x] = 0;
            if (add_cnt < best_cost) {
                best_cost = add_cnt;
                best_u = u;
            }
        }
        mark_ancestors(best_u);
    }

    std::vector<int> kept;
    kept.reserve(N);
    for (int u = n_sv; u < N; ++u) {
        if (needed[u]) kept.push_back(u);
    }
    if (kept.size() > max_len_accept) return false;
    if (kept.empty()) {
        out_prog.clear();
        return verify_program(p, out_prog);
    }

    // Kahn topological sort on kept nodes (with smallest-index tie-break for locality & cycle safety)
    std::vector<std::vector<int>> adj(N);
    std::vector<int> in_deg(N, 0);
    for (int u : kept) {
        int a = nodes[u].in_a;
        int b = nodes[u].in_b;
        if (a < 0 || a >= N || b < 0 || b >= N) return false;
        if (a >= n_sv) {
            if (!needed[a]) return false;
            adj[a].push_back(u);
            ++in_deg[u];
        }
        if (b >= n_sv && b != a) {
            if (!needed[b]) return false;
            adj[b].push_back(u);
            ++in_deg[u];
        }
    }

    std::vector<int> ready;
    ready.reserve(kept.size());
    for (int u : kept) {
        if (in_deg[u] == 0) ready.push_back(u);
    }
    std::vector<int> topo;
    topo.reserve(kept.size());
    while (!ready.empty()) {
        size_t best_i = 0;
        for (size_t i = 1; i < ready.size(); ++i) {
            if (ready[i] < ready[best_i]) best_i = i;
        }
        int u = ready[best_i];
        ready[best_i] = ready.back();
        ready.pop_back();
        topo.push_back(u);
        for (int c : adj[u]) {
            if (--in_deg[c] == 0) ready.push_back(c);
        }
    }
    if (topo.size() != kept.size()) return false; // cycle detected

    std::vector<Instr> best;
    bool found = false;
    auto try_sched = [&](const std::vector<int>& ord) {
        std::vector<Instr> cand;
        if (allocate_ssa_lazy(p, nodes, ord, cand)) {
            if (cand.size() <= max_len_accept && verify_program(p, cand)) {
                if (!found || cand.size() < best.size()) {
                    best = std::move(cand);
                    found = true;
                }
            }
        }
    };

    try_sched(topo);
    if (allow_resched && topo.size() >= 2) {
        for (int mode = 0; mode < 2; ++mode) {
            auto sched = reschedule_ssa_min_liveness(nodes, topo, mode);
            try_sched(sched);
        }
    }

    if (found) {
        out_prog = std::move(best);
        return true;
    }
    return false;
}

static std::vector<Instr> run_ssa_cse_and_reschedule(const Puzzle& p,
                                                     const std::vector<Instr>& prog,
                                                     bool allow_resched,
                                                     bool allow_same_len_repack) {
    const size_t L = prog.size();
    const int R = p.registers;
    const int n_sv = static_cast<int>(p.starting_values.size());
    if (L == 0 || R <= 0 || R > 64) return prog;

    std::vector<SsaNode> raw_nodes;
    if (!extract_ssa_dag(p, prog, raw_nodes)) return prog;
    const int N = static_cast<int>(raw_nodes.size());

    std::vector<i64> uniq_targets = p.targets;
    std::sort(uniq_targets.begin(), uniq_targets.end());
    uniq_targets.erase(std::unique(uniq_targets.begin(), uniq_targets.end()), uniq_targets.end());
    const size_t NT = uniq_targets.size();

    std::vector<Instr> best_out = prog;
    auto best_live = compute_liveness_metrics(prog);
    bool has_strictly_shorter = false;

    auto consider_candidate = [&](const std::vector<Instr>& cand) {
        if (cand.size() > best_out.size()) return;
        if (!verify_program(p, cand)) return;
        auto lm = compute_liveness_metrics(cand);
        if (cand.size() < best_out.size()) {
            best_out = cand;
            best_live = lm;
            has_strictly_shorter = true;
        } else if (allow_same_len_repack) {
            if (lm < best_live) {
                best_out = cand;
                best_live = lm;
            }
        }
    };

    auto try_compile_remap = [&](const std::vector<int>& canon) {
        std::vector<SsaNode> remapped = raw_nodes;
        for (int u = n_sv; u < N; ++u) {
            remapped[u].in_a = canon[remapped[u].in_a];
            remapped[u].in_b = canon[remapped[u].in_b];
        }

        std::vector<std::vector<int>> occ(NT);
        std::vector<uint8_t> covered_sv(NT, 0);
        for (int u = 0; u < N; ++u) {
            if (canon[u] != u) continue;
            if (!remapped[u].is_target) continue;
            auto it = std::lower_bound(uniq_targets.begin(), uniq_targets.end(), remapped[u].val);
            if (it != uniq_targets.end() && *it == remapped[u].val) {
                size_t ti = static_cast<size_t>(it - uniq_targets.begin());
                if (u < n_sv) covered_sv[ti] = 1;
                else occ[ti].push_back(u);
            }
        }

        std::vector<uint8_t> needed(N, 0);
        auto propagate_needed = [&]() {
            for (int u = N - 1; u >= n_sv; --u) {
                if (!needed[u]) continue;
                if (remapped[u].in_a >= 0) needed[remapped[u].in_a] = 1;
                if (remapped[u].in_b >= 0) needed[remapped[u].in_b] = 1;
            }
        };

        for (size_t ti = 0; ti < NT; ++ti) {
            if (covered_sv[ti]) continue;
            if (occ[ti].empty()) return;
            if (occ[ti].size() == 1) needed[occ[ti][0]] = 1;
        }
        propagate_needed();

        std::vector<uint8_t> vis(N, 0);
        std::vector<int> stk;
        for (size_t ti = 0; ti < NT; ++ti) {
            if (covered_sv[ti] || occ[ti].size() <= 1) continue;
            bool already = false;
            for (int u : occ[ti]) {
                if (needed[u]) {
                    already = true;
                    break;
                }
            }
            if (already) continue;
            int best_u = occ[ti][0];
            int best_cost = INF_COST;
            for (int u : occ[ti]) {
                int add_cnt = 0;
                stk.clear();
                stk.push_back(u);
                std::vector<int> touched;
                while (!stk.empty()) {
                    int x = stk.back();
                    stk.pop_back();
                    if (x < n_sv || needed[x] || vis[x]) continue;
                    vis[x] = 1;
                    touched.push_back(x);
                    ++add_cnt;
                    if (add_cnt >= best_cost) break;
                    if (remapped[x].in_a >= 0) stk.push_back(remapped[x].in_a);
                    if (remapped[x].in_b >= 0) stk.push_back(remapped[x].in_b);
                }
                for (int x : touched) vis[x] = 0;
                if (add_cnt < best_cost) {
                    best_cost = add_cnt;
                    best_u = u;
                }
            }
            needed[best_u] = 1;
            propagate_needed();
        }

        std::vector<int> kept_order;
        kept_order.reserve(L);
        for (int u = n_sv; u < N; ++u) {
            if (needed[u] && canon[u] == u) kept_order.push_back(u);
        }

        {
            std::vector<Instr> cand;
            if (allocate_ssa_lazy(p, remapped, kept_order, cand)) {
                consider_candidate(cand);
            }
        }

        if (allow_resched && kept_order.size() >= 2) {
            for (int mode = 0; mode < 2; ++mode) {
                auto sched = reschedule_ssa_min_liveness(remapped, kept_order, mode);
                std::vector<Instr> cand;
                if (allocate_ssa_lazy(p, remapped, sched, cand)) {
                    consider_candidate(cand);
                }
            }
        }
    };

    {
        std::vector<int> canon(N);
        std::unordered_map<i64, int> val_first;
        val_first.reserve(static_cast<size_t>(N) * 2 + 8);
        int merges = 0;
        for (int u = 0; u < N; ++u) {
            auto it = val_first.find(raw_nodes[u].val);
            if (it != val_first.end()) {
                canon[u] = it->second;
                if (u >= n_sv) ++merges;
            } else {
                canon[u] = u;
                val_first.emplace(raw_nodes[u].val, u);
            }
        }
        if (merges > 0) try_compile_remap(canon);
    }

    if (!has_strictly_shorter) {
        static constexpr int DISTS[3] = {64, 24, 8};
        for (int max_dist : DISTS) {
            std::vector<int> canon(N);
            std::unordered_map<i64, int> val_last;
            val_last.reserve(static_cast<size_t>(N) * 2 + 8);
            int merges = 0;
            for (int u = 0; u < N; ++u) {
                auto it = val_last.find(raw_nodes[u].val);
                if (it != val_last.end() && (u - it->second) <= max_dist) {
                    canon[u] = it->second;
                    if (u >= n_sv) ++merges;
                } else {
                    canon[u] = u;
                    val_last[raw_nodes[u].val] = u;
                }
            }
            if (merges > 0) {
                try_compile_remap(canon);
                if (has_strictly_shorter) break;
            }
        }
    }

    if (allow_same_len_repack || allow_resched) {
        std::vector<int> canon(N);
        for (int u = 0; u < N; ++u) canon[u] = u;
        try_compile_remap(canon);
    }

    return best_out;
}

// ---------- NEW Pass 1A: SSA Distributive & Algebraic Pattern Rewriter ----------
// Rewrites on the SSA DAG (validating __int128 and 1 <= val <= value_limit):
//   1. Distributive: a*c +- b*c -> (a +- b)*c, a/c +- b/c -> (a +- b)/c, (a*b)/c & (a/c)*b
//   2. Factor-out-1: a*b +- a -> a*(b +- 1) when (b +- 1) is in V/SSA or 1 is live & reusable
//   3. Re-association: (x +- c1) +- c2, (x * c1) * c2, (x / c1) / c2, (x * c1) / c2, (x / c1) * c2
//      when combined constant is already in a non-descendant SSA node (or cancels to x!)
//   4. Duplicate-chain merging: if node v2 has exclusive cone >= 2 ops and is 1 op away from
//      non-descendant SSA nodes, replace v2's cone with the 1-op link!

static std::vector<Instr> run_ssa_algebraic_rewrite(const Puzzle& p,
                                                    const std::vector<Instr>& prog,
                                                    bool allow_resched) {
    const int R = p.registers;
    const int n_sv = static_cast<int>(p.starting_values.size());
    if (prog.size() < 2 || R <= 0 || R > 64) return prog;

    std::vector<i64> uniq_targets = p.targets;
    std::sort(uniq_targets.begin(), uniq_targets.end());
    uniq_targets.erase(std::unique(uniq_targets.begin(), uniq_targets.end()), uniq_targets.end());

    const i128 vl128 = static_cast<i128>(p.value_limit);
    std::vector<Instr> cur = prog;
    bool improved = true;
    int passes = 0;

    while (improved && passes < 8) {
        improved = false;
        ++passes;
        if (cur.size() < 2) break;

        std::vector<SsaNode> nodes;
        if (!extract_ssa_dag(p, cur, nodes)) break;
        const int N = static_cast<int>(nodes.size());

        std::vector<std::vector<int>> fwd_adj(N);
        std::vector<int> user_cnt(N, 0);
        std::vector<int> sole_user(N, -1);
        std::unordered_map<i64, int> target_occ;
        target_occ.reserve(uniq_targets.size() * 2 + 8);
        std::unordered_map<i64, std::vector<int>> val_to_nodes;
        val_to_nodes.reserve(static_cast<size_t>(N) * 2 + 8);

        for (int u = 0; u < N; ++u) {
            val_to_nodes[nodes[u].val].push_back(u);
            if (nodes[u].is_target) {
                target_occ[nodes[u].val] += (u < n_sv) ? 100 : 1;
            }
            if (u >= n_sv) {
                int a = nodes[u].in_a;
                int b = nodes[u].in_b;
                if (a >= 0) {
                    fwd_adj[a].push_back(u);
                    ++user_cnt[a];
                    sole_user[a] = u;
                }
                if (b >= 0 && b != a) {
                    fwd_adj[b].push_back(u);
                    ++user_cnt[b];
                    sole_user[b] = u;
                }
            }
        }

        auto is_sole_target = [&](int u) -> bool {
            if (u < n_sv || !nodes[u].is_target) return false;
            auto it = target_occ.find(nodes[u].val);
            return (it != target_occ.end() && it->second <= 1);
        };

        auto is_exclusive_to = [&](int child, int parent) -> bool {
            return (child >= n_sv && user_cnt[child] == 1 && sole_user[child] == parent &&
                    !is_sole_target(child));
        };

        std::vector<uint8_t> is_desc(N, 0);
        std::vector<int> q_bfs;
        q_bfs.reserve(N);
        auto compute_desc = [&](int root) {
            std::fill(is_desc.begin(), is_desc.end(), 0);
            q_bfs.clear();
            is_desc[root] = 1;
            q_bfs.push_back(root);
            for (size_t qi = 0; qi < q_bfs.size(); ++qi) {
                for (int nxt : fwd_adj[q_bfs[qi]]) {
                    if (!is_desc[nxt]) {
                        is_desc[nxt] = 1;
                        q_bfs.push_back(nxt);
                    }
                }
            }
        };

        // Find a non-descendant SSA node with value v (preferring earliest node < root, else any non-descendant).
        auto find_valid_node = [&](i64 v, int root, const std::vector<uint8_t>* forbid = nullptr) -> int {
            auto it = val_to_nodes.find(v);
            if (it == val_to_nodes.end()) return -1;
            int best = -1;
            for (int u : it->second) {
                if (is_desc[u]) continue;
                if (forbid && (*forbid)[u]) continue;
                if (u < root) return u;
                if (best < 0) best = u;
            }
            return best;
        };

        auto try_commit_nodes = [&](const std::vector<SsaNode>& mod_nodes) -> bool {
            std::vector<Instr> cand;
            if (compile_ssa_dag(p, mod_nodes, allow_resched, cur.size() - 1, cand)) {
                if (cand.size() < cur.size() && verify_program(p, cand)) {
                    cur = std::move(cand);
                    improved = true;
                    return true;
                }
            }
            return false;
        };

        auto try_rewire_node_1op = [&](int w, uint8_t op, int na, int nb) -> bool {
            i64 out_v = 0;
            if (!safe_eval_op(op, nodes[na].val, nodes[nb].val, p.value_limit, out_v)) return false;
            if (out_v != nodes[w].val) return false;
            std::vector<SsaNode> mod = nodes;
            mod[w].op = op;
            mod[w].in_a = na;
            mod[w].in_b = nb;
            return try_commit_nodes(mod);
        };

        auto try_rewire_node_2op = [&](int w, uint8_t op1, int a1, int b1, i64 v1,
                                       uint8_t op2, bool tmp_first, int other_in) -> bool {
            i64 check1 = 0, check2 = 0;
            if (!safe_eval_op(op1, nodes[a1].val, nodes[b1].val, p.value_limit, check1) || check1 != v1) {
                return false;
            }
            i64 lhs = tmp_first ? v1 : nodes[other_in].val;
            i64 rhs = tmp_first ? nodes[other_in].val : v1;
            if (!safe_eval_op(op2, lhs, rhs, p.value_limit, check2) || check2 != nodes[w].val) {
                return false;
            }
            std::vector<SsaNode> mod = nodes;
            int tmp_id = static_cast<int>(mod.size());
            mod.push_back({v1, op1, a1, b1, false,
                           std::binary_search(uniq_targets.begin(), uniq_targets.end(), v1)});
            mod[w].op = op2;
            mod[w].in_a = tmp_first ? tmp_id : other_in;
            mod[w].in_b = tmp_first ? other_in : tmp_id;
            return try_commit_nodes(mod);
        };

        auto try_alias_node = [&](int w, int replacement) -> bool {
            if (nodes[replacement].val != nodes[w].val) return false;
            std::vector<SsaNode> mod = nodes;
            for (int u = n_sv; u < N; ++u) {
                if (mod[u].in_a == w) mod[u].in_a = replacement;
                if (mod[u].in_b == w) mod[u].in_b = replacement;
            }
            return try_commit_nodes(mod);
        };

        for (int w = n_sv; w < N && !improved; ++w) {
            const SsaNode& nw = nodes[w];
            const int p1 = nw.in_a;
            const int p2 = nw.in_b;
            compute_desc(w);

            // --- Pattern 1: Distributive Factoring (a*c +- b*c -> (a +- b)*c, a/c +- b/c -> (a +- b)/c) ---
            if ((nw.op == OP_ADD || nw.op == OP_SUB) && p1 >= n_sv && p2 >= n_sv && p1 != p2) {
                const bool p1_ex = is_exclusive_to(p1, w);
                const bool p2_ex = is_exclusive_to(p2, w);

                // 1a) a*c +- b*c
                if (nodes[p1].op == OP_MUL && nodes[p2].op == OP_MUL && (p1_ex || p2_ex)) {
                    int p1_ins[2] = {nodes[p1].in_a, nodes[p1].in_b};
                    int p2_ins[2] = {nodes[p2].in_a, nodes[p2].in_b};
                    for (int i1 = 0; i1 < 2 && !improved; ++i1) {
                        for (int i2 = 0; i2 < 2 && !improved; ++i2) {
                            int c1 = p1_ins[i1];
                            int c2 = p2_ins[i2];
                            if (nodes[c1].val != nodes[c2].val) continue;
                            int c = (c1 <= c2) ? c1 : c2;
                            int a = p1_ins[1 - i1];
                            int b = p2_ins[1 - i2];
                            i64 comb = 0;
                            if (!safe_eval_op(nw.op, nodes[a].val, nodes[b].val, p.value_limit, comb)) {
                                continue;
                            }
                            if (static_cast<i128>(comb) * static_cast<i128>(nodes[c].val) !=
                                static_cast<i128>(nw.val)) {
                                continue;
                            }
                            int u_comb = find_valid_node(comb, w);
                            if (u_comb >= 0) {
                                if (try_rewire_node_1op(w, OP_MUL, u_comb, c)) break;
                            } else if (p1_ex && p2_ex) {
                                if (try_rewire_node_2op(w, nw.op, a, b, comb, OP_MUL, true, c)) break;
                            }
                        }
                    }
                }

                // 1c) a/c +- b/c -> (a +- b)/c
                if (!improved && nodes[p1].op == OP_DIV && nodes[p2].op == OP_DIV && (p1_ex || p2_ex)) {
                    int c1 = nodes[p1].in_b;
                    int c2 = nodes[p2].in_b;
                    if (nodes[c1].val == nodes[c2].val) {
                        int c = (c1 <= c2) ? c1 : c2;
                        int a = nodes[p1].in_a;
                        int b = nodes[p2].in_a;
                        i64 comb = 0;
                        if (safe_eval_op(nw.op, nodes[a].val, nodes[b].val, p.value_limit, comb)) {
                            if ((comb % nodes[c].val) == 0 && (comb / nodes[c].val) == nw.val) {
                                int u_comb = find_valid_node(comb, w);
                                if (u_comb >= 0) {
                                    try_rewire_node_1op(w, OP_DIV, u_comb, c);
                                } else if (p1_ex && p2_ex) {
                                    try_rewire_node_2op(w, nw.op, a, b, comb, OP_DIV, true, c);
                                }
                            }
                        }
                    }
                }
            }
            if (improved) break;

            // --- Pattern 1b: a*b +- a -> a * (b +- 1) ---
            if (nw.op == OP_ADD || nw.op == OP_SUB) {
                auto try_factor_self = [&](int mul_n, int other_n) {
                    if (improved || mul_n < n_sv || nodes[mul_n].op != OP_MUL) return;
                    if (!is_exclusive_to(mul_n, w)) return;
                    int ma = nodes[mul_n].in_a;
                    int mb = nodes[mul_n].in_b;
                    for (int side = 0; side < 2 && !improved; ++side) {
                        int a = (side == 0) ? ma : mb;
                        int b = (side == 0) ? mb : ma;
                        if (nodes[a].val != nodes[other_n].val) continue;
                        i128 bnew128 = (nw.op == OP_ADD) ? (static_cast<i128>(nodes[b].val) + 1)
                                                         : (static_cast<i128>(nodes[b].val) - 1);
                        if (bnew128 < 1 || bnew128 > vl128) continue;
                        i64 bnew = static_cast<i64>(bnew128);
                        if (static_cast<i128>(nodes[a].val) * bnew != static_cast<i128>(nw.val)) continue;
                        int u_bn = find_valid_node(bnew, w);
                        if (u_bn >= 0) {
                            try_rewire_node_1op(w, OP_MUL, a, u_bn);
                        }
                    }
                };
                try_factor_self(p1, p2);
                if (nw.op == OP_ADD) try_factor_self(p2, p1);
            }
            if (improved) break;

            // --- Pattern 2: Additive Re-association (x +- c1) +- c2 when combined const is live (or cancels!) ---
            if (nw.op == OP_ADD || nw.op == OP_SUB) {
                auto try_add_reassoc = [&](int child, int c2, bool child_is_lhs) {
                    if (improved || !is_exclusive_to(child, w)) return;
                    const SsaNode& nc = nodes[child];
                    if (nc.op != OP_ADD && nc.op != OP_SUB) return;

                    // w = s_child * (nc.in_a + s_b * nc.in_b) + s_c2 * c2
                    const int s_child = (nw.op == OP_SUB && !child_is_lhs) ? -1 : 1;
                    const int s_c2 = (nw.op == OP_SUB && child_is_lhs) ? -1 : 1;
                    int terms[3] = {nc.in_a, nc.in_b, c2};
                    int signs[3] = {s_child, s_child * ((nc.op == OP_SUB) ? -1 : 1), s_c2};

                    // Try pairing (terms[0], terms[2]) and (terms[1], terms[2]):
                    for (int k = 0; k < 2 && !improved; ++k) {
                        int u_pair = terms[k];
                        int s_pair = signs[k];
                        int u_rem = terms[1 - k];
                        int s_rem = signs[1 - k];
                        int u_c2 = terms[2];
                        int s_2 = signs[2];

                        i128 comb128 = static_cast<i128>(s_pair) * nodes[u_pair].val +
                                       static_cast<i128>(s_2) * nodes[u_c2].val;
                        if (comb128 == 0) {
                            if (s_rem == 1 && nodes[u_rem].val == nw.val) {
                                try_alias_node(w, u_rem);
                            }
                            continue;
                        }
                        int comb_sign = (comb128 > 0) ? 1 : -1;
                        i128 abs_c = (comb128 > 0) ? comb128 : -comb128;
                        if (abs_c < 1 || abs_c > vl128) continue;
                        int u_comb = find_valid_node(static_cast<i64>(abs_c), w);
                        if (u_comb < 0) continue;

                        if (s_rem == 1 && comb_sign == 1) {
                            try_rewire_node_1op(w, OP_ADD, u_rem, u_comb);
                        } else if (s_rem == 1 && comb_sign == -1) {
                            try_rewire_node_1op(w, OP_SUB, u_rem, u_comb);
                        } else if (s_rem == -1 && comb_sign == 1) {
                            try_rewire_node_1op(w, OP_SUB, u_comb, u_rem);
                        }
                    }
                };
                try_add_reassoc(p1, p2, true);
                if (p2 != p1) try_add_reassoc(p2, p1, false);
            }
            if (improved) break;

            // --- Pattern 3: Multiplicative & Divisive Re-association ---
            if (nw.op == OP_MUL || nw.op == OP_DIV) {
                auto try_muldiv_reassoc = [&](int child, int c2, bool child_is_lhs) {
                    if (improved || !is_exclusive_to(child, w)) return;
                    const SsaNode& nc = nodes[child];
                    if (nc.op != OP_MUL && nc.op != OP_DIV) return;
                    const i64 vc2 = nodes[c2].val;

                    if (nw.op == OP_MUL && nc.op == OP_MUL) {
                        // (a * b) * c2
                        int ins[2] = {nc.in_a, nc.in_b};
                        for (int k = 0; k < 2 && !improved; ++k) {
                            int c1 = ins[k], x = ins[1 - k];
                            i128 prod = static_cast<i128>(nodes[c1].val) * vc2;
                            if (prod >= 1 && prod <= vl128) {
                                int u_c = find_valid_node(static_cast<i64>(prod), w);
                                if (u_c >= 0) try_rewire_node_1op(w, OP_MUL, x, u_c);
                            }
                        }
                    } else if (nw.op == OP_DIV && child_is_lhs && nc.op == OP_DIV) {
                        // (x / c1) / c2 == x / (c1 * c2) == (x / c2) / c1
                        int x = nc.in_a, c1 = nc.in_b;
                        i128 prod = static_cast<i128>(nodes[c1].val) * vc2;
                        if (prod >= 1 && prod <= vl128) {
                            int u_c = find_valid_node(static_cast<i64>(prod), w);
                            if (u_c >= 0) try_rewire_node_1op(w, OP_DIV, x, u_c);
                        }
                        if (!improved && vc2 > 0 && (nodes[x].val % vc2) == 0) {
                            int u_xc2 = find_valid_node(nodes[x].val / vc2, w);
                            if (u_xc2 >= 0) try_rewire_node_1op(w, OP_DIV, u_xc2, c1);
                        }
                    } else if (nw.op == OP_DIV && child_is_lhs && nc.op == OP_MUL) {
                        // (a * b) / c2
                        int ins[2] = {nc.in_a, nc.in_b};
                        for (int k = 0; k < 2 && !improved; ++k) {
                            int c1 = ins[k], x = ins[1 - k];
                            i64 vc1 = nodes[c1].val;
                            if (vc2 > 0 && (vc1 % vc2) == 0) {
                                i64 q = vc1 / vc2;
                                if (q == 1 && nodes[x].val == nw.val) {
                                    try_alias_node(w, x);
                                } else {
                                    int u_q = find_valid_node(q, w);
                                    if (u_q >= 0) try_rewire_node_1op(w, OP_MUL, x, u_q);
                                }
                            } else if (vc1 > 0 && (vc2 % vc1) == 0) {
                                int u_q = find_valid_node(vc2 / vc1, w);
                                if (u_q >= 0) try_rewire_node_1op(w, OP_DIV, x, u_q);
                            }
                        }
                    } else if (nw.op == OP_MUL && nc.op == OP_DIV) {
                        // (x / c1) * c2
                        int x = nc.in_a, c1 = nc.in_b;
                        i64 vc1 = nodes[c1].val;
                        if (vc1 > 0 && (vc2 % vc1) == 0) {
                            i64 q = vc2 / vc1;
                            if (q == 1 && nodes[x].val == nw.val) {
                                try_alias_node(w, x);
                            } else {
                                int u_q = find_valid_node(q, w);
                                if (u_q >= 0) try_rewire_node_1op(w, OP_MUL, x, u_q);
                            }
                        } else if (vc2 > 0 && (vc1 % vc2) == 0) {
                            int u_q = find_valid_node(vc1 / vc2, w);
                            if (u_q >= 0) try_rewire_node_1op(w, OP_DIV, x, u_q);
                        }
                        if (!improved) {
                            i128 xc2 = static_cast<i128>(nodes[x].val) * vc2;
                            if (xc2 >= 1 && xc2 <= vl128) {
                                int u_xc2 = find_valid_node(static_cast<i64>(xc2), w);
                                if (u_xc2 >= 0) try_rewire_node_1op(w, OP_DIV, u_xc2, c1);
                            }
                        }
                    } else if (nw.op == OP_DIV && !child_is_lhs) {
                        // c2 / (a * b) or c2 / (a / b)
                        int a = nc.in_a, b = nc.in_b;
                        if (nc.op == OP_DIV) {
                            i128 num = static_cast<i128>(vc2) * nodes[b].val;
                            if (num >= 1 && num <= vl128) {
                                int u_num = find_valid_node(static_cast<i64>(num), w);
                                if (u_num >= 0) try_rewire_node_1op(w, OP_DIV, u_num, a);
                            }
                        } else if (nc.op == OP_MUL) {
                            int ins[2] = {a, b};
                            for (int k = 0; k < 2 && !improved; ++k) {
                                int c1 = ins[k], x = ins[1 - k];
                                if (nodes[c1].val > 0 && (vc2 % nodes[c1].val) == 0) {
                                    int u_q = find_valid_node(vc2 / nodes[c1].val, w);
                                    if (u_q >= 0) try_rewire_node_1op(w, OP_DIV, u_q, x);
                                }
                            }
                        }
                    }
                };
                try_muldiv_reassoc(p1, p2, true);
                if (p2 != p1) try_muldiv_reassoc(p2, p1, false);
            }
            if (improved) break;
        }
        if (improved) continue;

        // --- Pattern 4: Duplicate-Chain Merging (1-op link replacing >= 2-op exclusive cone) ---
        std::vector<uint8_t> in_cone(N, 0);
        std::vector<int> anc_list;
        anc_list.reserve(N);
        for (int w = n_sv; w < N && !improved; ++w) {
            // Compute exact exclusive predecessor cone of w
            std::fill(in_cone.begin(), in_cone.end(), 0);
            anc_list.clear();
            q_bfs.clear();
            in_cone[w] = 1;
            q_bfs.push_back(w);
            for (size_t qi = 0; qi < q_bfs.size(); ++qi) {
                int u = q_bfs[qi];
                if (u < n_sv) continue;
                int a = nodes[u].in_a, b = nodes[u].in_b;
                if (a >= n_sv && !in_cone[a]) {
                    in_cone[a] = 2; // marked as ancestor candidate
                    q_bfs.push_back(a);
                    anc_list.push_back(a);
                }
                if (b >= n_sv && !in_cone[b]) {
                    in_cone[b] = 2;
                    q_bfs.push_back(b);
                    anc_list.push_back(b);
                }
            }
            if (anc_list.empty()) continue;
            std::sort(anc_list.begin(), anc_list.end(), std::greater<int>());
            int cone_sz = 1;
            for (int u : anc_list) {
                in_cone[u] = 0;
                if (is_sole_target(u)) continue;
                bool all_in = !fwd_adj[u].empty();
                for (int c : fwd_adj[u]) {
                    if (in_cone[c] != 1) {
                        all_in = false;
                        break;
                    }
                }
                if (all_in) {
                    in_cone[u] = 1;
                    ++cone_sz;
                }
            }
            if (cone_sz < 2) continue;

            compute_desc(w);
            const i64 tv = nodes[w].val;
            const i128 tv128 = static_cast<i128>(tv);

            // Check if tv is 0 ops (already equal to a valid node outside cone & non-descendant)
            int eq_u = find_valid_node(tv, w, &in_cone);
            if (eq_u >= 0 && try_alias_node(w, eq_u)) break;

            // Check if tv is 1 op away from any non-descendant, non-cone SSA nodes (v1 op v_other)
            for (int v1 = 0; v1 < N && !improved; ++v1) {
                if (is_desc[v1] || in_cone[v1]) continue;
                const i64 a = nodes[v1].val;
                if (tv == 1) {
                    if (try_rewire_node_1op(w, OP_DIV, v1, v1)) break;
                }
                if (static_cast<i128>(a) + a == tv128) {
                    if (try_rewire_node_1op(w, OP_ADD, v1, v1)) break;
                }
                if (static_cast<i128>(a) * a == tv128) {
                    if (try_rewire_node_1op(w, OP_MUL, v1, v1)) break;
                }
                if (tv > a) {
                    int u2 = find_valid_node(tv - a, w, &in_cone);
                    if (u2 >= 0 && try_rewire_node_1op(w, OP_ADD, v1, u2)) break;
                }
                if (tv128 + a <= vl128) {
                    int u2 = find_valid_node(tv + a, w, &in_cone);
                    if (u2 >= 0 && try_rewire_node_1op(w, OP_SUB, u2, v1)) break;
                }
                if (a > tv) {
                    int u2 = find_valid_node(a - tv, w, &in_cone);
                    if (u2 >= 0 && try_rewire_node_1op(w, OP_SUB, v1, u2)) break;
                }
                if (a >= 2 && (tv % a) == 0) {
                    int u2 = find_valid_node(tv / a, w, &in_cone);
                    if (u2 >= 0 && try_rewire_node_1op(w, OP_MUL, v1, u2)) break;
                }
                if (a >= 2 && tv128 * a <= vl128) {
                    int u2 = find_valid_node(static_cast<i64>(tv128 * a), w, &in_cone);
                    if (u2 >= 0 && try_rewire_node_1op(w, OP_DIV, u2, v1)) break;
                }
                if (tv >= 2 && a > tv && (a % tv) == 0) {
                    int u2 = find_valid_node(a / tv, w, &in_cone);
                    if (u2 >= 0 && try_rewire_node_1op(w, OP_DIV, v1, u2)) break;
                }
            }
        }
    }

    return cur;
}

// ---------- NEW Pass 1B: 3-to-2 & 4-to-3 Exclusive Cone Superoptimizer ----------
// For EVERY SSA node k (target OR shared non-target!) whose exclusive predecessor cone has
// size 3 or 4 (taking <= 4 live external inputs from V(t) right before the cone):
// runs exact 1/2/3-op superoptimization (R1, R2, R3_v2c, R3_r1r1) from V(t) without clobbering
// live_across, replacing the cone in place immediately when strictly shorter!

static std::vector<Instr> run_ssa_cone_superopt(const Puzzle& p, const std::vector<Instr>& prog) {
    const int R = p.registers;
    const int n_sv = static_cast<int>(p.starting_values.size());
    if (prog.size() < 3 || R <= 0 || R > 64) return prog;

    std::vector<i64> uniq_targets = p.targets;
    std::sort(uniq_targets.begin(), uniq_targets.end());
    uniq_targets.erase(std::unique(uniq_targets.begin(), uniq_targets.end()), uniq_targets.end());

    const i128 vl128 = static_cast<i128>(p.value_limit);
    std::vector<Instr> cur = prog;
    bool improved = true;
    int passes = 0;

    while (improved && passes < 6) {
        improved = false;
        ++passes;
        const size_t L = cur.size();
        if (L < 3) break;

        std::vector<SsaNode> nodes;
        if (!extract_ssa_dag(p, cur, nodes)) break;
        const int N = static_cast<int>(nodes.size());

        std::vector<std::vector<int>> fwd_adj(N);
        std::unordered_map<i64, int> target_occ;
        target_occ.reserve(uniq_targets.size() * 2 + 8);
        for (int u = 0; u < N; ++u) {
            if (nodes[u].is_target) target_occ[nodes[u].val] += (u < n_sv) ? 100 : 1;
            if (u >= n_sv) {
                int a = nodes[u].in_a, b = nodes[u].in_b;
                if (a >= 0) fwd_adj[a].push_back(u);
                if (b >= 0 && b != a) fwd_adj[b].push_back(u);
            }
        }
        auto is_sole_target = [&](int u) -> bool {
            if (u < n_sv || !nodes[u].is_target) return false;
            auto it = target_occ.find(nodes[u].val);
            return (it != target_occ.end() && it->second <= 1);
        };

        // Simulate full program once to get regs_after[k], def_after[k], live_after[k]
        std::vector<std::array<i64, 64>> regs_after(L);
        std::vector<std::array<uint8_t, 64>> def_after(L);
        std::array<i64, 64> sr;
        std::array<uint8_t, 64> sd;
        sr.fill(0);
        sd.fill(0);
        for (int i = 0; i < n_sv; ++i) {
            sr[i] = p.starting_values[i];
            sd[i] = 1;
        }
        bool sim_ok = true;
        for (size_t k = 0; k < L; ++k) {
            i64 rv = 0;
            if (!sd[cur[k].i] || !sd[cur[k].j] ||
                !safe_eval_op(cur[k].op, sr[cur[k].i], sr[cur[k].j], p.value_limit, rv)) {
                sim_ok = false;
                break;
            }
            sr[cur[k].d] = rv;
            sd[cur[k].d] = 1;
            regs_after[k] = sr;
            def_after[k] = sd;
        }
        if (!sim_ok) break;

        std::vector<u64> live_after(L, 0ULL);
        u64 lmask = 0ULL;
        for (size_t rk = L; rk > 0; --rk) {
            size_t k = rk - 1;
            live_after[k] = lmask;
            lmask &= ~(1ULL << cur[k].d);
            lmask |= (1ULL << cur[k].i);
            lmask |= (1ULL << cur[k].j);
        }

        std::vector<uint8_t> in_cone(N, 0);
        std::vector<int> q_bfs;
        std::vector<int> anc_list;
        q_bfs.reserve(N);
        anc_list.reserve(N);

        for (size_t k = 2; k < L && !improved; ++k) {
            const int uk = n_sv + static_cast<int>(k);
            std::fill(in_cone.begin(), in_cone.end(), 0);
            q_bfs.clear();
            anc_list.clear();
            in_cone[uk] = 1;
            q_bfs.push_back(uk);
            for (size_t qi = 0; qi < q_bfs.size(); ++qi) {
                int u = q_bfs[qi];
                if (u < n_sv) continue;
                int a = nodes[u].in_a, b = nodes[u].in_b;
                if (a >= n_sv && !in_cone[a]) {
                    in_cone[a] = 2;
                    q_bfs.push_back(a);
                    anc_list.push_back(a);
                }
                if (b >= n_sv && !in_cone[b]) {
                    in_cone[b] = 2;
                    q_bfs.push_back(b);
                    anc_list.push_back(b);
                }
            }
            if (anc_list.size() < 2) continue;
            std::sort(anc_list.begin(), anc_list.end(), std::greater<int>());

            int cone_sz = 1;
            for (int u : anc_list) {
                in_cone[u] = 0;
                if (is_sole_target(u)) continue;
                bool all_in = !fwd_adj[u].empty();
                for (int c : fwd_adj[u]) {
                    if (in_cone[c] != 1) {
                        all_in = false;
                        break;
                    }
                }
                if (all_in) {
                    in_cone[u] = 1;
                    ++cone_sz;
                }
            }
            if (cone_sz != 3 && cone_sz != 4) continue;

            // Verify external inputs <= 4 (or <= 5 for 4-op cone)
            std::vector<int> ext_ins;
            for (int u = n_sv; u <= uk; ++u) {
                if (in_cone[u] != 1) continue;
                int a = nodes[u].in_a, b = nodes[u].in_b;
                if (a >= 0 && in_cone[a] != 1) ext_ins.push_back(a);
                if (b >= 0 && in_cone[b] != 1) ext_ins.push_back(b);
            }
            std::sort(ext_ins.begin(), ext_ins.end());
            ext_ins.erase(std::unique(ext_ins.begin(), ext_ins.end()), ext_ins.end());
            if (ext_ins.size() > 5) continue;

            // Build prefix without the cone instructions and simulate to get V(t)
            std::vector<Instr> prefix_no_cone;
            prefix_no_cone.reserve(k);
            std::array<i64, 64> pr;
            std::array<uint8_t, 64> pd;
            pr.fill(0);
            pd.fill(0);
            for (int i = 0; i < n_sv; ++i) {
                pr[i] = p.starting_values[i];
                pd[i] = 1;
            }
            bool pref_ok = true;
            for (size_t j = 0; j < k; ++j) {
                if (in_cone[n_sv + static_cast<int>(j)] == 1) continue;
                const Instr& ins = cur[j];
                i64 rv = 0;
                if (!pd[ins.i] || !pd[ins.j] ||
                    !safe_eval_op(ins.op, pr[ins.i], pr[ins.j], p.value_limit, rv)) {
                    pref_ok = false;
                    break;
                }
                pr[ins.d] = rv;
                pd[ins.d] = 1;
                prefix_no_cone.push_back(ins);
            }
            if (!pref_ok) continue;

            const uint8_t dk = cur[k].d;
            const u64 live_across = live_after[k] & ~(1ULL << dk);
            bool live_match = true;
            for (int r = 0; r < R; ++r) {
                if (((live_across >> r) & 1ULL) != 0ULL) {
                    if (!pd[r] || pr[r] != regs_after[k][r]) {
                        live_match = false;
                        break;
                    }
                }
            }
            if (!live_match) continue;

            // Collect V(t) from (pr, pd)
            i64 v_val[64];
            uint8_t v_reg[64];
            int nv = 0;
            FlatValMap<uint8_t> v_map;
            v_map.init(128);
            for (int r = 0; r < R; ++r) {
                if (!pd[r]) continue;
                if (v_map.insert_if_absent(pr[r], static_cast<uint8_t>(r))) {
                    v_val[nv] = pr[r];
                    v_reg[nv] = static_cast<uint8_t>(r);
                    ++nv;
                }
            }
            if (nv == 0) continue;

            const i64 tv = nodes[uk].val;
            const i128 tv128 = static_cast<i128>(tv);

            auto try_splice = [&](const std::vector<Instr>& repl) -> bool {
                std::vector<Instr> spliced;
                spliced.reserve(prefix_no_cone.size() + repl.size() + (L - k - 1));
                spliced.insert(spliced.end(), prefix_no_cone.begin(), prefix_no_cone.end());
                spliced.insert(spliced.end(), repl.begin(), repl.end());
                spliced.insert(spliced.end(), cur.begin() + static_cast<ptrdiff_t>(k + 1), cur.end());
                if (spliced.size() < cur.size() && verify_program(p, spliced)) {
                    cur = std::move(spliced);
                    improved = true;
                    return true;
                }
                return false;
            };

            // 0-op check: tv already in V(t)
            if (const uint8_t* pr_hit = v_map.find(tv)) {
                if (*pr_hit == dk) {
                    if (try_splice({})) break;
                } else {
                    std::vector<Instr> spliced = prefix_no_cone;
                    spliced.insert(spliced.end(), cur.begin() + static_cast<ptrdiff_t>(k + 1), cur.end());
                    for (size_t m = prefix_no_cone.size(); m < spliced.size(); ++m) {
                        if (spliced[m].i == dk) spliced[m].i = *pr_hit;
                        if (spliced[m].j == dk) spliced[m].j = *pr_hit;
                        if (spliced[m].d == dk || spliced[m].d == *pr_hit) break;
                    }
                    if (spliced.size() < cur.size() && verify_program(p, spliced)) {
                        cur = std::move(spliced);
                        improved = true;
                        break;
                    }
                }
            }

            // Build exact R1 from V(t) (<= 48*48*2 entries, ultra-fast!)
            struct LocalR1 {
                uint8_t op;
                uint8_t ra;
                uint8_t rb;
            };
            std::vector<i64> r1_v;
            std::vector<LocalR1> r1_e;
            r1_v.reserve(2048);
            r1_e.reserve(2048);
            FlatValMap<uint16_t> r1_m;
            r1_m.init(4096);
            u64 r1_bl[256];
            std::memset(r1_bl, 0, sizeof(r1_bl));
            static constexpr u64 LB_MASK = 256ULL * 64ULL - 1ULL;
            i64 r1_mx = 0;

            auto ins_r1 = [&](i64 val, uint8_t op, uint8_t ra, uint8_t rb) {
                if (val < 1 || val > p.value_limit) return;
                if (v_map.find(val) != nullptr) return;
                if (r1_v.size() >= 65500) return;
                uint16_t idx = static_cast<uint16_t>(r1_v.size());
                if (r1_m.insert_if_absent(val, idx)) {
                    r1_v.push_back(val);
                    r1_e.push_back({op, ra, rb});
                    u64 h = splitmix64(static_cast<u64>(val)) & LB_MASK;
                    r1_bl[h >> 6] |= (1ULL << (h & 63ULL));
                    if (val > r1_mx) r1_mx = val;
                }
            };
            auto find_r1 = [&](i64 val) -> const uint16_t* {
                if (val < 1 || val > r1_mx) return nullptr;
                u64 h = splitmix64(static_cast<u64>(val)) & LB_MASK;
                if ((r1_bl[h >> 6] & (1ULL << (h & 63ULL))) == 0ULL) return nullptr;
                return r1_m.find(val);
            };

            for (int i = 0; i < nv; ++i) {
                i64 a = v_val[i];
                uint8_t ra = v_reg[i];
                for (int j = i; j < nv; ++j) {
                    i64 b = v_val[j];
                    uint8_t rb = v_reg[j];
                    i128 s = static_cast<i128>(a) + b;
                    if (s <= vl128) ins_r1(static_cast<i64>(s), OP_ADD, ra, rb);
                    i128 prd = static_cast<i128>(a) * b;
                    if (prd <= vl128) ins_r1(static_cast<i64>(prd), OP_MUL, ra, rb);
                    if (a > b) {
                        ins_r1(a - b, OP_SUB, ra, rb);
                        if (b >= 2 && (a % b) == 0) ins_r1(a / b, OP_DIV, ra, rb);
                    } else if (b > a) {
                        ins_r1(b - a, OP_SUB, rb, ra);
                        if (a >= 2 && (b % a) == 0) ins_r1(b / a, OP_DIV, rb, ra);
                    } else {
                        ins_r1(1, OP_DIV, ra, ra);
                    }
                }
            }

            // 1-op check: tv in R1
            if (const uint16_t* r1p = find_r1(tv)) {
                const LocalR1& e = r1_e[*r1p];
                if (try_splice({{e.op, e.ra, e.rb, dk}})) break;
            }

            // Collect free scratch registers (not in live_across and != dk)
            std::vector<uint8_t> free_s;
            for (int r = 0; r < R; ++r) {
                if (r != dk && (((live_across >> r) & 1ULL) == 0ULL)) {
                    free_s.push_back(static_cast<uint8_t>(r));
                }
            }
            auto pick_tmp = [&](uint8_t forbid1, uint8_t forbid2 = INVALID_REG,
                                uint8_t forbid3 = INVALID_REG) -> int {
                if (dk != forbid1 && dk != forbid2 && dk != forbid3) return dk;
                for (uint8_t fr : free_s) {
                    if (fr != forbid1 && fr != forbid2 && fr != forbid3) return fr;
                }
                return -1;
            };

            // Helper: check if value w is in R2(V(t)), returning 2-op recipe (e1, op2, rc, self_rc, rev)
            struct R2Match {
                bool found = false;
                uint16_t r1_idx = 0;
                uint8_t op2 = 0;
                uint8_t rc = 0;
                bool self_rc = false;
                bool rev = false;
            };
            auto match_r2 = [&](i64 w) -> R2Match {
                R2Match m;
                if (w < 1 || w > p.value_limit) return m;
                const i128 w128 = static_cast<i128>(w);
                if ((w & 1LL) == 0 && w >= 2 && (w >> 1) <= r1_mx) {
                    if (const uint16_t* p1 = find_r1(w >> 1)) {
                        return {true, *p1, OP_ADD, 0, true, false};
                    }
                }
                if (w >= 4 && w128 <= static_cast<i128>(r1_mx) * r1_mx) {
                    i64 sr = exact_isqrt(w);
                    if (sr <= r1_mx && static_cast<i128>(sr) * sr == w128) {
                        if (const uint16_t* p1 = find_r1(sr)) {
                            return {true, *p1, OP_MUL, 0, true, false};
                        }
                    }
                }
                for (int i = 0; i < nv; ++i) {
                    i64 c = v_val[i];
                    uint8_t rc = v_reg[i];
                    if (w > c && (w - c) <= r1_mx) {
                        if (const uint16_t* p1 = find_r1(w - c)) return {true, *p1, OP_ADD, rc, false, false};
                    }
                    if (w128 + c <= vl128 && w128 + c <= r1_mx) {
                        if (const uint16_t* p1 = find_r1(w + c)) return {true, *p1, OP_SUB, rc, false, false};
                    }
                    if (c > w && (c - w) <= r1_mx) {
                        if (const uint16_t* p1 = find_r1(c - w)) return {true, *p1, OP_SUB, rc, false, true};
                    }
                    if (c >= 2 && (w % c) == 0 && (w / c) <= r1_mx) {
                        if (const uint16_t* p1 = find_r1(w / c)) return {true, *p1, OP_MUL, rc, false, false};
                    }
                    if (c >= 2 && w128 * c <= vl128 && w128 * c <= r1_mx) {
                        if (const uint16_t* p1 = find_r1(static_cast<i64>(w128 * c))) {
                            return {true, *p1, OP_DIV, rc, false, false};
                        }
                    }
                    if (w >= 2 && c > w && (c % w) == 0 && (c / w) <= r1_mx) {
                        if (const uint16_t* p1 = find_r1(c / w)) return {true, *p1, OP_DIV, rc, false, true};
                    }
                }
                return m;
            };

            // 2-op check (for cone_sz == 3 or 4)
            {
                R2Match m2 = match_r2(tv);
                if (m2.found) {
                    const LocalR1& e1 = r1_e[m2.r1_idx];
                    int tmp = m2.self_rc ? static_cast<int>(dk) : pick_tmp(m2.rc);
                    if (tmp >= 0) {
                        uint8_t t8 = static_cast<uint8_t>(tmp);
                        Instr i1{e1.op, e1.ra, e1.rb, t8};
                        Instr i2 = m2.self_rc ? Instr{m2.op2, t8, t8, dk}
                                              : (!m2.rev ? Instr{m2.op2, t8, m2.rc, dk}
                                                         : Instr{m2.op2, m2.rc, t8, dk});
                        if (try_splice({i1, i2})) break;
                    }
                }
            }

            // 3-op check (for cone_sz == 4 ONLY: exact R2 op V and R1 op R1!)
            if (cone_sz == 4 && !improved) {
                // Shape A: R2 op V (and R2 + R2, R2 * R2)
                auto try_r2_op_v = [&](i64 w2, uint8_t op3, uint8_t rd, bool self_rd, bool rev3) {
                    if (improved || w2 < 1 || w2 > p.value_limit) return;
                    R2Match m2 = match_r2(w2);
                    if (!m2.found) return;
                    const LocalR1& e1 = r1_e[m2.r1_idx];
                    uint8_t f1 = m2.self_rc ? INVALID_REG : m2.rc;
                    uint8_t f2 = self_rd ? INVALID_REG : rd;
                    int tmp = pick_tmp(f1, f2);
                    if (tmp < 0) return;
                    uint8_t t8 = static_cast<uint8_t>(tmp);
                    Instr i1{e1.op, e1.ra, e1.rb, t8};
                    Instr i2 = m2.self_rc ? Instr{m2.op2, t8, t8, t8}
                                          : (!m2.rev ? Instr{m2.op2, t8, m2.rc, t8}
                                                     : Instr{m2.op2, m2.rc, t8, t8});
                    Instr i3 = self_rd ? Instr{op3, t8, t8, dk}
                                       : (!rev3 ? Instr{op3, t8, rd, dk}
                                                : Instr{op3, rd, t8, dk});
                    try_splice({i1, i2, i3});
                };

                if ((tv & 1LL) == 0 && tv >= 2) try_r2_op_v(tv >> 1, OP_ADD, 0, true, false);
                if (!improved && tv >= 4) {
                    i64 sr = exact_isqrt(tv);
                    if (static_cast<i128>(sr) * sr == tv128) try_r2_op_v(sr, OP_MUL, 0, true, false);
                }
                for (int i = 0; i < nv && !improved; ++i) {
                    i64 d = v_val[i];
                    uint8_t rd = v_reg[i];
                    if (tv > d) try_r2_op_v(tv - d, OP_ADD, rd, false, false);
                    if (!improved && tv128 + d <= vl128) try_r2_op_v(tv + d, OP_SUB, rd, false, false);
                    if (!improved && d > tv) try_r2_op_v(d - tv, OP_SUB, rd, false, true);
                    if (!improved && d >= 2 && (tv % d) == 0) try_r2_op_v(tv / d, OP_MUL, rd, false, false);
                    if (!improved && d >= 2 && tv128 * d <= vl128) {
                        try_r2_op_v(static_cast<i64>(tv128 * d), OP_DIV, rd, false, false);
                    }
                    if (!improved && tv >= 2 && d > tv && (d % tv) == 0) {
                        try_r2_op_v(d / tv, OP_DIV, rd, false, true);
                    }
                }

                // Shape B: R1 op R1 (needs 1 extra free scratch register)
                if (!improved && !free_s.empty() && !r1_v.empty()) {
                    const i128 r1m128 = static_cast<i128>(r1_mx);
                    if (tv128 <= r1m128 * r1m128 || tv128 <= r1m128 + r1m128) {
                        auto try_emit_r1r1 = [&](uint16_t idx_a, uint16_t idx_b, uint8_t op3) -> bool {
                            const LocalR1& ea = r1_e[idx_a];
                            const LocalR1& eb = r1_e[idx_b];
                            // Find t1 (for ea) and t2 (for eb) such that t1 != t2 and t1 doesn't clobber eb's inputs
                            int t1 = pick_tmp(eb.ra, eb.rb);
                            int t2 = -1;
                            if (t1 >= 0) {
                                for (uint8_t fr : free_s) {
                                    if (fr != t1) {
                                        t2 = fr;
                                        break;
                                    }
                                }
                                if (t2 < 0 && dk != t1) t2 = dk;
                            }
                            if (t1 >= 0 && t2 >= 0) {
                                return try_splice({
                                    {ea.op, ea.ra, ea.rb, static_cast<uint8_t>(t1)},
                                    {eb.op, eb.ra, eb.rb, static_cast<uint8_t>(t2)},
                                    {op3, static_cast<uint8_t>(t1), static_cast<uint8_t>(t2), dk},
                                });
                            }
                            // Try computing eb first (t2 doesn't clobber ea's inputs)
                            int s1 = pick_tmp(ea.ra, ea.rb);
                            int s2 = -1;
                            if (s1 >= 0) {
                                for (uint8_t fr : free_s) {
                                    if (fr != s1) {
                                        s2 = fr;
                                        break;
                                    }
                                }
                                if (s2 < 0 && dk != s1) s2 = dk;
                            }
                            if (s1 >= 0 && s2 >= 0) {
                                return try_splice({
                                    {eb.op, eb.ra, eb.rb, static_cast<uint8_t>(s1)},
                                    {ea.op, ea.ra, ea.rb, static_cast<uint8_t>(s2)},
                                    {op3, static_cast<uint8_t>(s2), static_cast<uint8_t>(s1), dk},
                                });
                            }
                            return false;
                        };

                        const i64 sq_tv = exact_isqrt(tv);
                        for (size_t i = 0; i < r1_v.size() && !improved; ++i) {
                            const i64 v = r1_v[i];
                            const uint16_t ui = static_cast<uint16_t>(i);
                            if (v <= (tv >> 1) && (tv - v) <= r1_mx) {
                                if (const uint16_t* p2 = find_r1(tv - v)) {
                                    if (try_emit_r1r1(ui, *p2, OP_ADD)) break;
                                }
                            }
                            if (v > tv && (v - tv) <= r1_mx) {
                                if (const uint16_t* p2 = find_r1(v - tv)) {
                                    if (try_emit_r1r1(ui, *p2, OP_SUB)) break;
                                }
                            }
                            if (v >= 2 && v <= sq_tv && (tv % v) == 0 && (tv / v) <= r1_mx) {
                                if (const uint16_t* p2 = find_r1(tv / v)) {
                                    if (try_emit_r1r1(ui, *p2, OP_MUL)) break;
                                }
                            }
                            if (v >= 2 && tv128 * v <= vl128 && tv128 * v <= r1m128) {
                                if (const uint16_t* p2 = find_r1(static_cast<i64>(tv128 * v))) {
                                    if (try_emit_r1r1(*p2, ui, OP_DIV)) break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    return cur;
}

// ---------- Classic Peephole 2-to-1 / 3-to-2 / 4-to-2 Window Rewriter ----------

static std::vector<Instr> run_peephole(const Puzzle& p, const std::vector<Instr>& prog) {
    const int R = p.registers;
    if (prog.size() < 2 || R <= 0 || R > 64) return prog;

    std::vector<i64> uniq_targets = p.targets;
    std::sort(uniq_targets.begin(), uniq_targets.end());
    uniq_targets.erase(std::unique(uniq_targets.begin(), uniq_targets.end()), uniq_targets.end());

    std::vector<Instr> cur = prog;
    bool improved = true;
    int passes = 0;

    while (improved && passes < 6) {
        improved = false;
        ++passes;
        const size_t L = cur.size();
        if (L < 2) break;

        std::vector<std::array<i64, 64>> regs_before(L);
        std::vector<std::array<uint8_t, 64>> def_before(L);
        std::vector<std::array<int, 64>> prod_before(L);
        std::vector<i64> val_out(L, 0);
        std::vector<int> src_a_prod(L, -1);
        std::vector<int> src_b_prod(L, -1);
        std::vector<int> use_count(L, 0);
        std::vector<int> sole_user(L, -1);

        std::array<i64, 64> regs;
        std::array<uint8_t, 64> def;
        std::array<int, 64> prod;
        regs.fill(0);
        def.fill(0);
        prod.fill(-2);

        std::unordered_map<i64, int> target_occ;
        target_occ.reserve(uniq_targets.size() * 2 + 8);
        for (size_t i = 0; i < p.starting_values.size(); ++i) {
            regs[i] = p.starting_values[i];
            def[i] = 1;
            prod[i] = -1;
            if (std::binary_search(uniq_targets.begin(), uniq_targets.end(), regs[i])) {
                target_occ[regs[i]] += 100;
            }
        }

        bool sim_ok = true;
        for (size_t k = 0; k < L; ++k) {
            regs_before[k] = regs;
            def_before[k] = def;
            prod_before[k] = prod;
            const Instr& ins = cur[k];
            if (!def[ins.i] || !def[ins.j]) {
                sim_ok = false;
                break;
            }
            i64 rv = 0;
            if (!safe_eval_op(ins.op, regs[ins.i], regs[ins.j], p.value_limit, rv)) {
                sim_ok = false;
                break;
            }
            int pa = prod[ins.i];
            int pb = prod[ins.j];
            src_a_prod[k] = pa;
            src_b_prod[k] = pb;
            if (pa >= 0) {
                ++use_count[pa];
                sole_user[pa] = static_cast<int>(k);
            }
            if (pb >= 0 && pb != pa) {
                ++use_count[pb];
                sole_user[pb] = static_cast<int>(k);
            }

            val_out[k] = rv;
            regs[ins.d] = rv;
            def[ins.d] = 1;
            prod[ins.d] = static_cast<int>(k);
            if (std::binary_search(uniq_targets.begin(), uniq_targets.end(), rv)) {
                target_occ[rv] += 1;
            }
        }
        if (!sim_ok) break;

        std::vector<u64> live_after(L, 0ULL);
        u64 lmask = 0ULL;
        for (size_t rk = L; rk > 0; --rk) {
            size_t k = rk - 1;
            live_after[k] = lmask;
            lmask &= ~(1ULL << cur[k].d);
            lmask |= (1ULL << cur[k].i);
            lmask |= (1ULL << cur[k].j);
        }

        auto is_sole_target = [&](size_t idx) -> bool {
            i64 v = val_out[idx];
            if (!std::binary_search(uniq_targets.begin(), uniq_targets.end(), v)) return false;
            auto it = target_occ.find(v);
            return (it != target_occ.end() && it->second <= 1);
        };

        for (size_t k = 1; k < L && !improved; ++k) {
            int p1 = src_a_prod[k];
            int p2 = (src_b_prod[k] != p1) ? src_b_prod[k] : -1;
            bool p1_ex = (p1 >= 0 && use_count[p1] == 1 && sole_user[p1] == static_cast<int>(k) &&
                          !is_sole_target(static_cast<size_t>(p1)));
            bool p2_ex = (p2 >= 0 && use_count[p2] == 1 && sole_user[p2] == static_cast<int>(k) &&
                          !is_sole_target(static_cast<size_t>(p2)));

            std::vector<std::vector<int>> cand_groups;
            if (p1_ex && p2_ex) cand_groups.push_back({static_cast<int>(k), p1, p2});
            if (p1_ex) {
                int gp1 = src_a_prod[p1];
                int gp2 = (src_b_prod[p1] != gp1) ? src_b_prod[p1] : -1;
                bool gp1_ex = (gp1 >= 0 && use_count[gp1] == 1 && sole_user[gp1] == p1 &&
                               !is_sole_target(static_cast<size_t>(gp1)));
                bool gp2_ex = (gp2 >= 0 && use_count[gp2] == 1 && sole_user[gp2] == p1 &&
                               !is_sole_target(static_cast<size_t>(gp2)));
                if (gp1_ex && gp2_ex) cand_groups.push_back({static_cast<int>(k), p1, gp1, gp2});
                if (gp1_ex) cand_groups.push_back({static_cast<int>(k), p1, gp1});
                if (gp2_ex) cand_groups.push_back({static_cast<int>(k), p1, gp2});
                cand_groups.push_back({static_cast<int>(k), p1});
            }
            if (p2_ex) {
                int gp1 = src_a_prod[p2];
                int gp2 = (src_b_prod[p2] != gp1) ? src_b_prod[p2] : -1;
                bool gp1_ex = (gp1 >= 0 && use_count[gp1] == 1 && sole_user[gp1] == p2 &&
                               !is_sole_target(static_cast<size_t>(gp1)));
                bool gp2_ex = (gp2 >= 0 && use_count[gp2] == 1 && sole_user[gp2] == p2 &&
                               !is_sole_target(static_cast<size_t>(gp2)));
                if (gp1_ex && gp2_ex) cand_groups.push_back({static_cast<int>(k), p2, gp1, gp2});
                if (gp1_ex) cand_groups.push_back({static_cast<int>(k), p2, gp1});
                if (gp2_ex) cand_groups.push_back({static_cast<int>(k), p2, gp2});
                cand_groups.push_back({static_cast<int>(k), p2});
            }
            if (cand_groups.empty()) continue;

            const i64 target_v = val_out[k];
            const uint8_t dk = cur[k].d;
            const i128 vl128 = static_cast<i128>(p.value_limit);

            for (const auto& grp : cand_groups) {
                const size_t gsz = grp.size();
                if (gsz < 2) continue;

                auto in_grp = [&](int step_id) -> bool {
                    for (int g : grp)
                        if (g == step_id) return true;
                    return false;
                };

                i64 av_val[64];
                uint8_t av_reg[64];
                int nav = 0;
                for (int r = 0; r < R; ++r) {
                    if (!def_before[k][r]) continue;
                    if (in_grp(prod_before[k][r])) continue;
                    av_val[nav] = regs_before[k][r];
                    av_reg[nav] = static_cast<uint8_t>(r);
                    ++nav;
                }
                if (nav == 0) continue;

                bool found_1 = false;
                Instr repl1{};
                for (int i = 0; i < nav && !found_1; ++i) {
                    i64 a = av_val[i];
                    for (int j = i; j < nav && !found_1; ++j) {
                        i64 b = av_val[j];
                        if (static_cast<i128>(a) + b == static_cast<i128>(target_v)) {
                            repl1 = {OP_ADD, av_reg[i], av_reg[j], dk};
                            found_1 = true;
                        } else if (static_cast<i128>(a) * b == static_cast<i128>(target_v)) {
                            repl1 = {OP_MUL, av_reg[i], av_reg[j], dk};
                            found_1 = true;
                        } else if (a > b && a - b == target_v) {
                            repl1 = {OP_SUB, av_reg[i], av_reg[j], dk};
                            found_1 = true;
                        } else if (b > a && b - a == target_v) {
                            repl1 = {OP_SUB, av_reg[j], av_reg[i], dk};
                            found_1 = true;
                        } else if (b > 0 && (a % b) == 0 && (a / b) == target_v) {
                            repl1 = {OP_DIV, av_reg[i], av_reg[j], dk};
                            found_1 = true;
                        } else if (a > 0 && (b % a) == 0 && (b / a) == target_v) {
                            repl1 = {OP_DIV, av_reg[j], av_reg[i], dk};
                            found_1 = true;
                        }
                    }
                }

                if (found_1) {
                    std::vector<Instr> cand;
                    cand.reserve(L - gsz + 1);
                    for (size_t idx = 0; idx < L; ++idx) {
                        if (idx == k) cand.push_back(repl1);
                        else if (!in_grp(static_cast<int>(idx))) cand.push_back(cur[idx]);
                    }
                    if (cand.size() < cur.size() && verify_program(p, cand)) {
                        cur = std::move(cand);
                        improved = true;
                        break;
                    }
                }

                if (gsz >= 3) {
                    FlatValMap<uint8_t> av_map;
                    av_map.init(static_cast<size_t>(nav) * 2 + 8);
                    for (int i = 0; i < nav; ++i) av_map.insert_if_absent(av_val[i], av_reg[i]);

                    int s_alt = -1;
                    for (int r = 0; r < R; ++r) {
                        if (r != dk && (((live_after[k] >> r) & 1ULL) == 0ULL)) {
                            s_alt = r;
                            break;
                        }
                    }

                    auto find_r1 = [&](i64 w, uint8_t& op1, uint8_t& ra, uint8_t& rb) -> bool {
                        if (w < 1 || w > p.value_limit) return false;
                        if (w == 1) {
                            op1 = OP_DIV;
                            ra = av_reg[0];
                            rb = av_reg[0];
                            return true;
                        }
                        const i128 w128 = static_cast<i128>(w);
                        for (int i = 0; i < nav; ++i) {
                            i64 a = av_val[i];
                            uint8_t r_a = av_reg[i];
                            if (w > a) {
                                if (const uint8_t* pr = av_map.find(w - a)) {
                                    op1 = OP_ADD;
                                    ra = r_a;
                                    rb = *pr;
                                    return true;
                                }
                            }
                            if (w128 + a <= vl128) {
                                if (const uint8_t* pr = av_map.find(w + a)) {
                                    op1 = OP_SUB;
                                    ra = *pr;
                                    rb = r_a;
                                    return true;
                                }
                            }
                            if (a > w) {
                                if (const uint8_t* pr = av_map.find(a - w)) {
                                    op1 = OP_SUB;
                                    ra = r_a;
                                    rb = *pr;
                                    return true;
                                }
                            }
                            if (a >= 2 && (w % a) == 0) {
                                if (const uint8_t* pr = av_map.find(w / a)) {
                                    op1 = OP_MUL;
                                    ra = r_a;
                                    rb = *pr;
                                    return true;
                                }
                            }
                            if (a >= 2) {
                                i128 wa = w128 * static_cast<i128>(a);
                                if (wa <= vl128) {
                                    if (const uint8_t* pr = av_map.find(static_cast<i64>(wa))) {
                                        op1 = OP_DIV;
                                        ra = *pr;
                                        rb = r_a;
                                        return true;
                                    }
                                }
                            }
                        }
                        return false;
                    };

                    bool found_2 = false;
                    Instr repl2_a{}, repl2_b{};
                    auto try_r2_cand = [&](i64 w, uint8_t op2, uint8_t rc, bool self_rc, bool rev) {
                        if (found_2 || w < 1 || w > p.value_limit) return;
                        uint8_t op1 = 0, ra = 0, rb = 0;
                        if (!find_r1(w, op1, ra, rb)) return;
                        uint8_t tmp = dk;
                        if (!self_rc && rc == dk) {
                            if (s_alt < 0) return;
                            tmp = static_cast<uint8_t>(s_alt);
                        }
                        repl2_a = {op1, ra, rb, tmp};
                        if (self_rc) repl2_b = {op2, tmp, tmp, dk};
                        else if (!rev) repl2_b = {op2, tmp, rc, dk};
                        else repl2_b = {op2, rc, tmp, dk};
                        found_2 = true;
                    };

                    if ((target_v & 1LL) == 0 && target_v >= 2) {
                        try_r2_cand(target_v >> 1, OP_ADD, 0, true, false);
                    }
                    if (!found_2 && target_v >= 4) {
                        i64 sr = exact_isqrt(target_v);
                        if (static_cast<i128>(sr) * sr == static_cast<i128>(target_v)) {
                            try_r2_cand(sr, OP_MUL, 0, true, false);
                        }
                    }
                    const i128 tv128 = static_cast<i128>(target_v);
                    for (int i = 0; i < nav && !found_2; ++i) {
                        i64 c = av_val[i];
                        uint8_t rc = av_reg[i];
                        if (target_v > c) try_r2_cand(target_v - c, OP_ADD, rc, false, false);
                        if (!found_2 && tv128 + c <= vl128)
                            try_r2_cand(target_v + c, OP_SUB, rc, false, false);
                        if (!found_2 && c > target_v)
                            try_r2_cand(c - target_v, OP_SUB, rc, false, true);
                        if (!found_2 && c >= 2 && (target_v % c) == 0)
                            try_r2_cand(target_v / c, OP_MUL, rc, false, false);
                        if (!found_2 && c >= 2 && tv128 * c <= vl128)
                            try_r2_cand(static_cast<i64>(tv128 * c), OP_DIV, rc, false, false);
                        if (!found_2 && target_v >= 2 && c > target_v && (c % target_v) == 0)
                            try_r2_cand(c / target_v, OP_DIV, rc, false, true);
                    }

                    if (found_2) {
                        std::vector<Instr> cand;
                        cand.reserve(L - gsz + 2);
                        for (size_t idx = 0; idx < L; ++idx) {
                            if (idx == k) {
                                cand.push_back(repl2_a);
                                cand.push_back(repl2_b);
                            } else if (!in_grp(static_cast<int>(idx))) {
                                cand.push_back(cur[idx]);
                            }
                        }
                        if (cand.size() < cur.size() && verify_program(p, cand)) {
                            cur = std::move(cand);
                            improved = true;
                            break;
                        }
                    }
                }
            }
        }
    }
    return cur;
}

static std::vector<Instr> run_cleanup_pass1(const Puzzle& p, const std::vector<Instr>& prog,
                                            const OptConfig& cfg) {
    std::vector<Instr> cur = prog;
    for (int iter = 0; iter < 5; ++iter) {
        size_t before = cur.size();
        cur = run_dce(p, cur);
        cur = run_live_reg_cse(p, cur);
        cur = run_dce(p, cur);
        {
            auto ssa_cand = run_ssa_cse_and_reschedule(p, cur, cfg.enable_resched, false);
            accept_if_shorter(p, cur, ssa_cand);
        }
        if (cfg.enable_algebraic) {
            auto alg_cand = run_ssa_algebraic_rewrite(p, cur, cfg.enable_resched);
            accept_if_shorter(p, cur, alg_cand);
        }
        if (cfg.enable_superopt) {
            auto sup_cand = run_ssa_cone_superopt(p, cur);
            accept_if_shorter(p, cur, sup_cand);
        }
        {
            auto ph_cand = run_peephole(p, cur);
            accept_if_shorter(p, cur, ph_cand);
        }
        cur = run_dce(p, cur);
        if (cur.size() >= before) break;
    }
    return cur;
}

// ---------- Pass 2: Upgraded Repair Kernel (Unrestricted v1 % M + In-Beam Div + R2*R2) ----------

struct R1Entry {
    uint8_t op;
    uint8_t ra;
    uint8_t rb;
};

struct R3Hit {
    bool found = false;
    bool is_r1r1 = false;
    uint32_t r2_recipe = 0;
    uint16_t r1_a = 0;
    uint16_t r1_b = 0;
    uint8_t op = 0;
    uint8_t rc = 0;
};

struct R4Hit {
    bool found = false;
    uint32_t r2_recipe = 0;
    uint16_t r1_idx = 0;
    uint8_t op = 0;
};

struct PerMultTwoOpTable {
    static constexpr size_t CAP = 128;
    static constexpr size_t MASK = CAP - 1;

    struct Slot {
        i64 rem;
        u64 r_mask;
        uint8_t used;
    };
    Slot slots[CAP];

    void clear() { std::memset(slots, 0, sizeof(slots)); }

    inline void add(i64 rem, uint8_t ri) {
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(rem))) & MASK;
        while (true) {
            Slot& s = slots[idx];
            if (!s.used) {
                s.rem = rem;
                s.r_mask = (1ULL << ri);
                s.used = 1;
                return;
            }
            if (s.rem == rem) {
                s.r_mask |= (1ULL << ri);
                return;
            }
            idx = (idx + 1) & MASK;
        }
    }

    inline u64 find_mask(i64 rem) const {
        size_t idx = static_cast<size_t>(splitmix64(static_cast<u64>(rem))) & MASK;
        while (slots[idx].used) {
            if (slots[idx].rem == rem) return slots[idx].r_mask;
            idx = (idx + 1) & MASK;
        }
        return 0ULL;
    }
};

struct ThreeOpTable {
    struct Slot {
        i64 rem;
        uint16_t idx0;
        uint16_t idx1;
        uint8_t m_slot;
    };
    std::vector<Slot> slots;
    size_t mask = 0;
    size_t used = 0;

    static inline u64 hash_key(uint8_t m_slot, i64 rem) {
        return splitmix64(static_cast<u64>(rem) ^ (static_cast<u64>(m_slot) * 0x9e3779b97f4a7c15ULL));
    }

    void init(size_t initial_cap) {
        size_t cap = next_pow2(initial_cap);
        slots.assign(cap, {0, 0xFFFF, 0xFFFF, 0xFF});
        mask = cap - 1;
        used = 0;
    }

    void grow() {
        size_t new_cap = slots.size() * 2;
        std::vector<Slot> old = std::move(slots);
        slots.assign(new_cap, {0, 0xFFFF, 0xFFFF, 0xFF});
        mask = new_cap - 1;
        for (const auto& s : old) {
            if (s.m_slot != 0xFF) {
                size_t idx = static_cast<size_t>(hash_key(s.m_slot, s.rem)) & mask;
                while (slots[idx].m_slot != 0xFF) idx = (idx + 1) & mask;
                slots[idx] = s;
            }
        }
    }

    void insert_plus(uint8_t m_slot, i64 rem, uint16_t r1_idx, i64 v, const std::vector<i64>& vals) {
        if ((used + 1) * 2 >= slots.size()) grow();
        size_t idx = static_cast<size_t>(hash_key(m_slot, rem)) & mask;
        while (true) {
            Slot& s = slots[idx];
            if (s.m_slot == 0xFF) {
                s = {rem, r1_idx, 0xFFFF, m_slot};
                ++used;
                return;
            }
            if (s.m_slot == m_slot && s.rem == rem) {
                if (s.idx1 == 0xFFFF) {
                    if (v > vals[s.idx0]) {
                        s.idx1 = s.idx0;
                        s.idx0 = r1_idx;
                    } else {
                        s.idx1 = r1_idx;
                    }
                } else {
                    if (v > vals[s.idx0]) s.idx0 = r1_idx;
                    else if (v < vals[s.idx1]) s.idx1 = r1_idx;
                }
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    void insert_minus(uint8_t m_slot, i64 rem, uint16_t r1_idx, i64 v, const std::vector<i64>& vals) {
        if ((used + 1) * 2 >= slots.size()) grow();
        size_t idx = static_cast<size_t>(hash_key(m_slot, rem)) & mask;
        while (true) {
            Slot& s = slots[idx];
            if (s.m_slot == 0xFF) {
                s = {rem, r1_idx, 0xFFFF, m_slot};
                ++used;
                return;
            }
            if (s.m_slot == m_slot && s.rem == rem) {
                if (s.idx1 == 0xFFFF) {
                    if (v < vals[s.idx0]) {
                        s.idx1 = s.idx0;
                        s.idx0 = r1_idx;
                    } else {
                        s.idx1 = r1_idx;
                    }
                } else {
                    if (v < vals[s.idx0]) {
                        s.idx1 = s.idx0;
                        s.idx0 = r1_idx;
                    } else if (v < vals[s.idx1]) {
                        s.idx1 = r1_idx;
                    }
                }
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    inline const Slot* find(uint8_t m_slot, i64 rem) const {
        if (slots.empty()) return nullptr;
        size_t idx = static_cast<size_t>(hash_key(m_slot, rem)) & mask;
        while (true) {
            const Slot& s = slots[idx];
            if (s.m_slot == 0xFF) return nullptr;
            if (s.m_slot == m_slot && s.rem == rem) return &s;
            idx = (idx + 1) & mask;
        }
    }
};

enum StepKind : uint8_t {
    STEP_NONE = 0,
    STEP_DIV_M,
    STEP_MUL_D,
    STEP_SQRT,
    STEP_HALF,
    STEP_SUB_R,
    STEP_ADD_R,
    STEP_RSUB,
    STEP_SUB_R1,
    STEP_ADD_R1,
    STEP_RSUB_R1,
    STEP_2OP_PLUS,
    STEP_2OP_MINUS,
    STEP_2OP_RSUB,
    STEP_3OP_PLUS,
    STEP_3OP_MINUS,
    STEP_R1M_EXACT,
    STEP_R1M_V_PLUS,
    STEP_R1M_V_MINUS,
    STEP_R1M_V_RSUB,
    STEP_R1M_R1_PLUS,
    STEP_R1M_R1_MINUS,
    STEP_R1M_R1_RSUB,
    STEP_R1M_R2_PLUS,
    STEP_R1M_R2_MINUS,
    STEP_DIVJ_V,
    STEP_DIVJ_R1,
    STEP_DIVJ_R2,
    STEP_DIVJ_R3,
    STEP_DIVJ_R2_R1PLUS,
    STEP_DIVJ_R2_R1MINUS,
    STEP_DIVJ_R3_R1PLUS,
    STEP_DIVJ_R3_R1MINUS
};

enum TermKind : uint8_t {
    TERM_NONE = 0,
    TERM_POOL,
    TERM_R1,
    TERM_R2,
    TERM_R3,
    TERM_R4,
    TERM_R2_MUL_R2,
    TERM_R2_MUL_R3
};

struct BeamNode {
    i64 val;
    int32_t parent;
    uint32_t aux32;
    uint16_t m_idx;
    uint8_t kind;
    uint8_t flags;
};

struct LayerItem {
    i64 val;
    int32_t nid;
    uint8_t is_root;
};

struct SearchResult {
    bool found = false;
    int cost = 0;
    uint8_t pool_reg = 0;
    std::vector<Instr> ops;
};

static inline bool ops_use_reg(const std::vector<Instr>& ops, uint8_t r) {
    for (const auto& ins : ops) {
        if (ins.i == r || ins.j == r || ins.d == r) return true;
    }
    return false;
}

struct RepairContext {
    const Puzzle& puzzle;
    i64 vl;
    int beam_w;
    int max_cost;
    bool enable_mod_buckets = true;
    bool enable_inbeam_div = true;
    bool enable_linear3 = true;
    bool enable_q2 = true;
    i64 max_plus_v = 10000000LL;

    u64 snapshot_epoch = 0;

    enum LinKind : uint8_t {
        LIN_DIRECT = 0,
        LIN_DOUBLE = 1,
        LIN_MUL_V = 2,
        LIN_3P = 3,
        LIN_4P = 4,
        LIN_MUL_R1 = 5,
        LIN_CHAIN_MUL = 6,
        LIN_CHAIN_ADD = 7,
        LIN_CHAIN_SUB = 8,
        LIN_5P = 9,
        LIN_6P = 10,
        LIN_8P = 11,
        LIN_MUL_R2 = 12
    };

    struct LinearTerm {
        i64 val;
        uint8_t p_reg;
        uint8_t coeff;
        uint8_t cost;
        uint8_t kind;
        uint8_t reg_a;
        uint8_t reg_b;
        uint16_t r1_idx;
        uint32_t r2_rec;
    };

    std::vector<LinearTerm> lin_terms;
    u64 lin_built_epoch = 0;

    uint8_t s0 = INVALID_REG;
    uint8_t s1 = INVALID_REG;
    uint8_t s2 = INVALID_REG;
    u64 live_across_mask = 0ULL;
    i64 saved_target_hint = 0;

    i64 state_regs[64];
    uint8_t state_def[64];

    bool has_two_in_pool = false;
    i64 d_max = 1;
    i64 med_d_max = 1;
    i64 r1_max = 0;
    i64 three_r1_max = 0;

    std::vector<i64> pvals;
    std::vector<uint8_t> pregs;
    std::vector<FastDiv> pfast;

    std::vector<uint8_t> sorted_all_slots;
    std::vector<uint8_t> sorted_m_ge2_slots;
    std::vector<uint8_t> sorted_small_d_slots;     // 2 <= d <= 64
    std::vector<uint8_t> sorted_inbeam_div_slots;  // up to 10 prime-prioritized small d in [2, 64]
    std::vector<uint8_t> sorted_div_trick_slots;   // up to 24 diverse d in [2, 2048]
    std::vector<uint8_t> div_score_slots;          // up to 10 diverse m >= 3 for diversity scoring
    std::vector<uint8_t> three_m_slots;

    FlatValMap<uint8_t> pool_map;
    FlatValMap<uint16_t> r1_map;
    std::vector<i64> r1_vals;
    std::vector<R1Entry> r1_entries;
    std::vector<FastDiv> r1_fast;
    std::vector<uint16_t> r1_sorted_asc;
    std::vector<uint16_t> r1_ge16_desc;

    static constexpr size_t R1_BLOOM_WORDS = 2048;
    static constexpr u64 R1_BLOOM_MASK = (R1_BLOOM_WORDS * 64ULL) - 1ULL;
    u64 r1_bloom[R1_BLOOM_WORDS];

    R2Table& r2_table;
    R1ModBucketTable& mod_buckets;
    Q2Table& q2_table;
    std::vector<uint16_t> mod_m_idxs;
    bool mod_buckets_built = false;

    FlatValMap<uint16_t> three_r1_map;
    std::vector<i64> three_r1_vals;
    std::vector<R1Entry> three_r1_entries;

    std::array<PerMultTwoOpTable, 64> two_plus;
    std::array<PerMultTwoOpTable, 64> two_minus;

    ThreeOpTable three_plus;
    ThreeOpTable three_minus;

    GenValSet expanded_set;
    std::vector<BeamNode> node_pool;
    std::vector<std::vector<LayerItem>> layers;
    std::vector<R3Hit> beam_r3_pool;

    mutable std::vector<i64> r2r2_div_buf;
    mutable std::vector<u64> r2r2_div_tmp;

    RepairContext(const Puzzle& p, int bw, int mc, R2Table& r2t, R1ModBucketTable& mbt,
                  Q2Table& q2t, bool en_mod = true, bool en_ibd = true, bool en_lin3 = true,
                  bool en_q2 = true)
        : puzzle(p),
          vl(p.value_limit),
          beam_w(bw),
          max_cost(mc),
          enable_mod_buckets(en_mod),
          enable_inbeam_div(en_ibd),
          enable_linear3(en_lin3),
          enable_q2(en_q2),
          r2_table(r2t),
          mod_buckets(mbt),
          q2_table(q2t) {
        expanded_set.init(131072);
        layers.resize(static_cast<size_t>(max_cost) + 1);
        r2r2_div_buf.reserve(256);
        r2r2_div_tmp.reserve(512);
        lin_terms.reserve(768);
    }

    bool init_from_snapshot(const i64 regs[64], const uint8_t def[64], u64 live_mask,
                            i64 target_hint, bool build_r2_and_three,
                            size_t r2_cap = R2Table::MAX_ENTRIES,
                            u64 protect_mask = 0ULL,
                            uint8_t forced_s0 = INVALID_REG) {
        const int R = puzzle.registers;
        ++snapshot_epoch;
        if (snapshot_epoch == 0) snapshot_epoch = 1;
        lin_built_epoch = 0;
        std::memcpy(state_regs, regs, sizeof(state_regs));
        std::memcpy(state_def, def, sizeof(state_def));
        live_across_mask = live_mask;
        saved_target_hint = target_hint;
        mod_buckets_built = false;
        mod_m_idxs.clear();

        std::vector<uint8_t> free_regs;
        free_regs.reserve(static_cast<size_t>(R));
        for (int r = 0; r < R; ++r) {
            if (((live_mask >> r) & 1ULL) == 0ULL) {
                free_regs.push_back(static_cast<uint8_t>(r));
            }
        }
        if (free_regs.empty()) return false;

        std::unordered_map<i64, int> val_cnt;
        val_cnt.reserve(64);
        for (int r = 0; r < R; ++r) {
            if (def[r]) val_cnt[regs[r]]++;
        }

        auto scratch_loss = [&](uint8_t r) -> int64_t {
            if (!def[r]) return -10000000LL + r;
            i64 v = regs[r];
            bool prot = (((protect_mask >> r) & 1ULL) != 0ULL);
            int64_t loss = prot ? 500000LL : 0LL;
            if (val_cnt[v] > 1) return -1000000LL + loss + r;
            if (v == 1 || v == 2) loss += 200000LL;
            else if (v <= 64) loss += 90000LL;
            else if (v <= MEDIUM_ANCHOR_MAX) loss += 40000LL;
            if (target_hint > 0) {
                i64 diff = (v > target_hint) ? (v - target_hint) : (target_hint - v);
                if (diff <= target_hint / 8 || diff <= 100000LL) loss += 150000LL;
                if (v >= 16 && fast_gcd(v, target_hint) >= 16) loss += 80000LL;
            }
            return loss + r;
        };

        std::sort(free_regs.begin(), free_regs.end(), [&](uint8_t a, uint8_t b) {
            return scratch_loss(a) < scratch_loss(b);
        });

        if (forced_s0 != INVALID_REG) {
            if (((live_mask >> forced_s0) & 1ULL) != 0ULL) return false;
            s0 = forced_s0;
            s1 = INVALID_REG;
            s2 = INVALID_REG;
            for (uint8_t r : free_regs) {
                if (r == s0) continue;
                if (s1 == INVALID_REG) s1 = r;
                else if (s2 == INVALID_REG) {
                    s2 = r;
                    break;
                }
            }
        } else {
            s0 = free_regs[0];
            s1 = (free_regs.size() >= 2) ? free_regs[1] : INVALID_REG;
            s2 = (free_regs.size() >= 3) ? free_regs[2] : INVALID_REG;
        }

        pvals.clear();
        pregs.clear();
        pfast.clear();
        pool_map.init(128);
        for (int r = 0; r < R; ++r) {
            if (!def[r]) continue;
            if (r == s0 || r == s1 || r == s2) continue;
            i64 v = regs[r];
            if (v < 1 || v > vl) continue;
            if (pool_map.insert_if_absent(v, static_cast<uint8_t>(r))) {
                pvals.push_back(v);
                pregs.push_back(static_cast<uint8_t>(r));
                FastDiv fd;
                fd.init(v);
                pfast.push_back(fd);
            }
        }
        if (pvals.empty()) return false;

        refresh_sorted_lists();
        rebuild_r1_full();
        if (build_r2_and_three) {
            rebuild_r2_full(r2_cap);
            rebuild_two_full();
            rebuild_three_full();
        } else {
            r2_table.clear(1024, false);
        }
        return true;
    }

    void refresh_sorted_lists() {
        const size_t K = pvals.size();
        sorted_all_slots.resize(K);
        for (size_t i = 0; i < K; ++i) sorted_all_slots[i] = static_cast<uint8_t>(i);
        std::sort(sorted_all_slots.begin(), sorted_all_slots.end(),
                  [&](uint8_t a, uint8_t b) { return pvals[a] < pvals[b]; });

        sorted_m_ge2_slots.clear();
        sorted_small_d_slots.clear();
        sorted_inbeam_div_slots.clear();
        sorted_div_trick_slots.clear();
        div_score_slots.clear();
        three_m_slots.clear();
        has_two_in_pool = false;
        d_max = 1;
        med_d_max = 1;

        std::vector<uint8_t> all_le2048;
        std::vector<uint8_t> all_ge3;
        std::vector<uint8_t> small_primes;
        std::vector<uint8_t> small_comps;

        for (uint8_t sl : sorted_all_slots) {
            i64 v = pvals[sl];
            if (v > d_max) d_max = v;
            if (v <= MEDIUM_ANCHOR_MAX && v > med_d_max) med_d_max = v;
            if (v == 2) has_two_in_pool = true;
            if (v >= 2) sorted_m_ge2_slots.push_back(sl);
            if (v >= 2 && v <= 64) {
                sorted_small_d_slots.push_back(sl);
                if (is_small_prime64(v)) small_primes.push_back(sl);
                else small_comps.push_back(sl);
            }
            if (v >= 2 && v <= 2048) all_le2048.push_back(sl);
            if (v >= 3) all_ge3.push_back(sl);
            if (v >= 16 && v <= MEDIUM_ANCHOR_MAX) three_m_slots.push_back(sl);
        }

        // Up to 10 small d in V (2 <= d <= 64), prioritizing primes then composites for in-beam division!
        for (uint8_t sl : small_primes) {
            if (sorted_inbeam_div_slots.size() < 10) sorted_inbeam_div_slots.push_back(sl);
        }
        for (uint8_t sl : small_comps) {
            if (sorted_inbeam_div_slots.size() < 10) sorted_inbeam_div_slots.push_back(sl);
        }

        if (all_le2048.size() <= 24) {
            sorted_div_trick_slots = all_le2048;
        } else {
            const size_t n_small = 14;
            for (size_t i = 0; i < n_small; ++i) sorted_div_trick_slots.push_back(all_le2048[i]);
            const size_t rem = 24 - n_small;
            const size_t span = all_le2048.size() - n_small;
            for (size_t k = 0; k < rem; ++k) {
                size_t idx = n_small + (k * span) / rem;
                sorted_div_trick_slots.push_back(all_le2048[idx]);
            }
        }

        if (all_ge3.size() <= 10) {
            div_score_slots = all_ge3;
        } else {
            const size_t M = all_ge3.size();
            for (size_t k = 0; k < 10; ++k) {
                size_t idx = (k * (M - 1)) / 9;
                div_score_slots.push_back(all_ge3[idx]);
            }
        }
    }

    inline u64 compute_div_score(i64 x) const {
        u64 best = static_cast<u64>(bitlen64(x)) * 10000ULL + 9999ULL;
        for (uint8_t mi : div_score_slots) {
            const i64 m = pvals[mi];
            if (m > x) continue;
            i64 q, rem;
            pfast[mi].divmod(x, q, rem);
            const i64 dist = (rem <= m - rem) ? rem : (m - rem);
            u64 sc = (dist == 0)
                         ? (static_cast<u64>(bitlen64(q + 1)) * 128ULL)
                         : ((static_cast<u64>(dist) * 8192ULL) / static_cast<u64>(m) +
                            static_cast<u64>(bitlen64(q + 1)) * 256ULL);
            if (sc < best) best = sc;
        }
        return best;
    }

    void refresh_r1_sorted_lists() {
        const size_t N = r1_vals.size();
        r1_sorted_asc.resize(N);
        for (size_t i = 0; i < N; ++i) r1_sorted_asc[i] = static_cast<uint16_t>(i);
        std::sort(r1_sorted_asc.begin(), r1_sorted_asc.end(),
                  [&](uint16_t a, uint16_t b) { return r1_vals[a] < r1_vals[b]; });

        r1_ge16_desc.clear();
        r1_ge16_desc.reserve(N);
        for (size_t ri = N; ri > 0; --ri) {
            uint16_t idx = r1_sorted_asc[ri - 1];
            if (r1_vals[idx] < 16) break;
            r1_ge16_desc.push_back(idx);
        }
    }

    // Lazy builder for Unrestricted v1 % M Residue Buckets (Upgrade A)
    void ensure_mod_buckets_built(i64 target_hint) {
        if (mod_buckets_built || !enable_mod_buckets) return;
        mod_buckets_built = true;
        mod_m_idxs.clear();
        mod_buckets.clear();
        if (r1_sorted_asc.empty()) return;

        // 1. Collect all M in R1 with 16 <= M <= 250,000
        std::vector<uint16_t> med_m;
        med_m.reserve(r1_sorted_asc.size());
        for (uint16_t idx : r1_sorted_asc) {
            i64 mv = r1_vals[idx];
            if (mv < 16) continue;
            if (mv > MOD_BUCKET_MAX_M) break;
            med_m.push_back(idx);
        }
        if (med_m.empty()) return;

        if (med_m.size() <= MOD_BUCKET_MAX_M_COUNT) {
            mod_m_idxs = med_m;
        } else {
            const size_t NM = med_m.size();
            std::vector<uint8_t> picked(NM, 0);
            mod_m_idxs.reserve(MOD_BUCKET_MAX_M_COUNT);
            // Top 70 largest medium M
            for (size_t i = NM; i > 0 && mod_m_idxs.size() < 70; --i) {
                picked[i - 1] = 1;
                mod_m_idxs.push_back(med_m[i - 1]);
            }
            // Next 45 largest odd M
            for (size_t i = NM; i > 0 && mod_m_idxs.size() < 115; --i) {
                if (!picked[i - 1] && (r1_vals[med_m[i - 1]] & 1LL) != 0LL) {
                    picked[i - 1] = 1;
                    mod_m_idxs.push_back(med_m[i - 1]);
                }
            }
            // Remaining 45 evenly spaced across med_m
            std::vector<size_t> rem_idx;
            rem_idx.reserve(NM - mod_m_idxs.size());
            for (size_t i = 0; i < NM; ++i) {
                if (!picked[i]) rem_idx.push_back(i);
            }
            const size_t need = MOD_BUCKET_MAX_M_COUNT - mod_m_idxs.size();
            if (!rem_idx.empty() && need > 0) {
                for (size_t k = 0; k < need && k < rem_idx.size(); ++k) {
                    size_t pos = (k * rem_idx.size()) / need;
                    if (!picked[rem_idx[pos]]) {
                        picked[rem_idx[pos]] = 1;
                        mod_m_idxs.push_back(med_m[rem_idx[pos]]);
                    }
                }
            }
        }

        // 2. Select up to ~640 diverse R1 values (smallest + largest + evenly spaced + near target_hint)
        const size_t NR1 = r1_sorted_asc.size();
        std::vector<uint16_t> sel_r1;
        if (NR1 <= 640) {
            sel_r1 = r1_sorted_asc;
        } else {
            std::vector<uint8_t> r1_pick(NR1, 0);
            sel_r1.reserve(640);
            for (size_t i = 0; i < 220 && i < NR1; ++i) {
                r1_pick[i] = 1;
                sel_r1.push_back(r1_sorted_asc[i]);
            }
            for (size_t i = NR1; i > 0 && sel_r1.size() < 460; --i) {
                if (!r1_pick[i - 1]) {
                    r1_pick[i - 1] = 1;
                    sel_r1.push_back(r1_sorted_asc[i - 1]);
                }
            }
            if (target_hint > 0) {
                auto it = std::lower_bound(r1_sorted_asc.begin(), r1_sorted_asc.end(), target_hint,
                                           [&](uint16_t idx, i64 tv) { return r1_vals[idx] < tv; });
                size_t pos = static_cast<size_t>(it - r1_sorted_asc.begin());
                size_t lo = (pos > 16) ? (pos - 16) : 0;
                size_t hi = std::min(NR1, pos + 16);
                for (size_t i = lo; i < hi && sel_r1.size() < 492; ++i) {
                    if (!r1_pick[i]) {
                        r1_pick[i] = 1;
                        sel_r1.push_back(r1_sorted_asc[i]);
                    }
                }
            }
            const size_t rem_slots = (640 > sel_r1.size()) ? (640 - sel_r1.size()) : 0;
            if (rem_slots > 0) {
                for (size_t k = 0; k < rem_slots; ++k) {
                    size_t i = (k * NR1) / rem_slots;
                    if (!r1_pick[i]) {
                        r1_pick[i] = 1;
                        sel_r1.push_back(r1_sorted_asc[i]);
                    }
                }
            }
        }

        // 3. Index ALL V and selected R1 into mod_buckets for each m_slot
        const size_t KV = pvals.size();
        for (size_t ms = 0; ms < mod_m_idxs.size(); ++ms) {
            const uint8_t m_slot = static_cast<uint8_t>(ms);
            const uint16_t mi = mod_m_idxs[ms];
            const i64 M = r1_vals[mi];
            const FastDiv& fd = r1_fast[mi];
            for (size_t vi = 0; vi < KV; ++vi) {
                i64 v = pvals[vi];
                if (v == M) continue;
                i64 q_u, rem;
                fd.divmod(v, q_u, rem);
                mod_buckets.insert(m_slot, rem, static_cast<uint16_t>(vi), false, v, pvals, r1_vals);
            }
            for (uint16_t r1i : sel_r1) {
                if (r1i == mi) continue;
                i64 v1 = r1_vals[r1i];
                if (v1 == M) continue;
                i64 q_u, rem;
                fd.divmod(v1, q_u, rem);
                mod_buckets.insert(m_slot, rem, r1i, true, v1, pvals, r1_vals);
            }
        }
    }

    inline bool r1_bloom_may_contain(i64 k) const {
        u64 h = splitmix64(static_cast<u64>(k)) & R1_BLOOM_MASK;
        return (r1_bloom[h >> 6] & (1ULL << (h & 63ULL))) != 0ULL;
    }

    inline const uint16_t* r1_find_fast(i64 k) const {
        if (k < 1 || k > r1_max) return nullptr;
        if (!r1_bloom_may_contain(k)) return nullptr;
        return r1_map.find(k);
    }

    inline void add_r1_pair(i64 a, uint8_t ra, i64 b, uint8_t rb) {
        const i128 vl128 = static_cast<i128>(vl);
        auto try_ins = [&](i64 val, uint8_t op, uint8_t r1, uint8_t r2) {
            if (val < 1 || val > vl) return;
            if (pool_map.find(val) != nullptr) return;
            if (r1_vals.size() >= 65500) return;
            uint16_t idx = static_cast<uint16_t>(r1_vals.size());
            if (r1_map.insert_if_absent(val, idx)) {
                r1_vals.push_back(val);
                r1_entries.push_back({op, r1, r2});
                FastDiv fd;
                fd.init(val);
                r1_fast.push_back(fd);
                u64 h = splitmix64(static_cast<u64>(val)) & R1_BLOOM_MASK;
                r1_bloom[h >> 6] |= (1ULL << (h & 63ULL));
                if (val > r1_max) r1_max = val;
            }
        };

        i128 s = static_cast<i128>(a) + static_cast<i128>(b);
        if (s <= vl128) try_ins(static_cast<i64>(s), OP_ADD, ra, rb);
        i128 p = static_cast<i128>(a) * static_cast<i128>(b);
        if (p <= vl128) try_ins(static_cast<i64>(p), OP_MUL, ra, rb);
        if (a > b) {
            try_ins(a - b, OP_SUB, ra, rb);
            if (b >= 2 && (a % b) == 0) try_ins(a / b, OP_DIV, ra, rb);
        } else if (b > a) {
            try_ins(b - a, OP_SUB, rb, ra);
            if (a >= 2 && (b % a) == 0) try_ins(b / a, OP_DIV, rb, ra);
        } else {
            try_ins(1, OP_DIV, ra, ra);
        }
    }

    void rebuild_r1_full() {
        const size_t K = pvals.size();
        r1_vals.clear();
        r1_entries.clear();
        r1_fast.clear();
        r1_map.init(K * K * 2 + 64);
        std::memset(r1_bloom, 0, sizeof(r1_bloom));
        r1_max = 0;
        for (size_t i = 0; i < K; ++i) {
            for (size_t j = i; j < K; ++j) {
                add_r1_pair(pvals[i], pregs[i], pvals[j], pregs[j]);
            }
        }
        refresh_r1_sorted_lists();
    }

    inline void add_r2_self_for_r1(uint16_t ri) {
        if (r2_table.full) return;
        const i64 v1 = r1_vals[ri];
        const R1Entry& e = r1_entries[ri];
        const i128 vl128 = static_cast<i128>(vl);
        i128 d2 = static_cast<i128>(v1) + static_cast<i128>(v1);
        if (d2 <= vl128) {
            r2_table.insert_if_absent(static_cast<i64>(d2),
                                      pack_r2_recipe(e.ra, e.rb, R2_SELF_RC, e.op, R2_OP_ADD));
        }
        if (v1 >= 2) {
            i128 sq = static_cast<i128>(v1) * static_cast<i128>(v1);
            if (sq <= vl128) {
                r2_table.insert_if_absent(static_cast<i64>(sq),
                                          pack_r2_recipe(e.ra, e.rb, R2_SELF_RC, e.op, R2_OP_MUL));
            }
        }
    }

    inline void add_r2_r1_slot(uint16_t ri, uint8_t sl) {
        if (r2_table.full) return;
        const i64 v1 = r1_vals[ri];
        const R1Entry& e = r1_entries[ri];
        const i64 c = pvals[sl];
        const uint8_t rc = pregs[sl];
        const i128 vl128 = static_cast<i128>(vl);

        i128 s = static_cast<i128>(v1) + static_cast<i128>(c);
        if (s <= vl128) {
            r2_table.insert_if_absent(static_cast<i64>(s),
                                      pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_ADD));
        }
        if (v1 > c) {
            r2_table.insert_if_absent(v1 - c, pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_SUB));
        } else if (c > v1) {
            r2_table.insert_if_absent(c - v1, pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_RSUB));
        }
        if (c >= 2) {
            i128 p = static_cast<i128>(v1) * static_cast<i128>(c);
            if (p <= vl128) {
                r2_table.insert_if_absent(static_cast<i64>(p),
                                          pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_MUL));
            }
            if (v1 >= c + c) {
                i64 q, rem;
                pfast[sl].divmod(v1, q, rem);
                if (rem == 0 && q >= 2) {
                    r2_table.insert_if_absent(q, pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_DIV));
                }
            }
        }
        if (v1 >= 2 && c >= v1 + v1) {
            i64 q, rem;
            r1_fast[ri].divmod(c, q, rem);
            if (rem == 0 && q >= 2) {
                r2_table.insert_if_absent(q, pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_RDIV));
            }
        }
    }

    void rebuild_r2_full(size_t r2_cap = R2Table::MAX_ENTRIES) {
        r2_table.clear(r2_cap, true);
        const size_t nr1 = r1_sorted_asc.size();
        for (size_t idx = 0; idx < nr1 && !r2_table.full; ++idx) {
            add_r2_self_for_r1(r1_sorted_asc[idx]);
        }
        for (size_t idx = 0; idx < nr1 && !r2_table.full; ++idx) {
            const uint16_t ri = r1_sorted_asc[idx];
            for (uint8_t sl : sorted_all_slots) {
                add_r2_r1_slot(ri, sl);
                if (r2_table.full) break;
            }
        }
    }

    inline void add_three_r1_pair(i64 a, uint8_t ra, i64 b, uint8_t rb) {
        if (a > MEDIUM_ANCHOR_MAX || b > MEDIUM_ANCHOR_MAX) return;
        const i128 vl128 = static_cast<i128>(vl);
        auto try_ins = [&](i64 val, uint8_t op, uint8_t r1, uint8_t r2) {
            if (val < 1 || val > vl) return;
            if (pool_map.find(val) != nullptr) return;
            if (three_r1_vals.size() >= 65500) return;
            uint16_t idx = static_cast<uint16_t>(three_r1_vals.size());
            if (three_r1_map.insert_if_absent(val, idx)) {
                three_r1_vals.push_back(val);
                three_r1_entries.push_back({op, r1, r2});
                if (val > three_r1_max) three_r1_max = val;
            }
        };

        i128 s = static_cast<i128>(a) + static_cast<i128>(b);
        if (s <= vl128) try_ins(static_cast<i64>(s), OP_ADD, ra, rb);
        i128 p = static_cast<i128>(a) * static_cast<i128>(b);
        if (p <= vl128) try_ins(static_cast<i64>(p), OP_MUL, ra, rb);
        if (a > b) {
            try_ins(a - b, OP_SUB, ra, rb);
            if (b >= 2 && (a % b) == 0) try_ins(a / b, OP_DIV, ra, rb);
        } else if (b > a) {
            try_ins(b - a, OP_SUB, rb, ra);
            if (a >= 2 && (b % a) == 0) try_ins(b / a, OP_DIV, rb, ra);
        } else {
            try_ins(1, OP_DIV, ra, ra);
        }
    }

    void index_three_range_for_m(uint8_t m_slot, size_t v_begin, size_t v_end) {
        const i64 m = pvals[m_slot];
        const FastDiv& fd = pfast[m_slot];
        for (size_t vi = v_begin; vi < v_end; ++vi) {
            const i64 v = three_r1_vals[vi];
            i64 q_unused, rem;
            fd.divmod(v, q_unused, rem);
            const uint16_t r1_idx = static_cast<uint16_t>(vi);
            if (v < max_plus_v) {
                three_plus.insert_plus(m_slot, rem, r1_idx, v, three_r1_vals);
            }
            const i64 neg_rem = (rem == 0) ? 0 : (m - rem);
            three_minus.insert_minus(m_slot, neg_rem, r1_idx, v, three_r1_vals);
        }
    }

    void rebuild_three_full() {
        const size_t K = pvals.size();
        three_r1_vals.clear();
        three_r1_entries.clear();
        three_r1_map.init(K * K * 2 + 64);
        three_r1_max = 0;

        for (size_t i = 0; i < K; ++i) {
            if (pvals[i] > MEDIUM_ANCHOR_MAX) continue;
            for (size_t j = i; j < K; ++j) {
                if (pvals[j] > MEDIUM_ANCHOR_MAX) continue;
                add_three_r1_pair(pvals[i], pregs[i], pvals[j], pregs[j]);
            }
        }

        const size_t est = std::max<size_t>(1024, three_m_slots.size() * three_r1_vals.size());
        const size_t init_cap = std::min<size_t>(est * 2, 131072);
        three_plus.init(init_cap);
        three_minus.init(init_cap);

        for (uint8_t m_slot : three_m_slots) {
            index_three_range_for_m(m_slot, 0, three_r1_vals.size());
        }
    }

    void rebuild_two_full() {
        const size_t K = pvals.size();
        for (size_t mi = 0; mi < K; ++mi) {
            two_plus[mi].clear();
            two_minus[mi].clear();
            const i64 m = pvals[mi];
            if (m < 2) continue;
            const FastDiv& fd = pfast[mi];
            for (size_t ri = 0; ri < K; ++ri) {
                i64 q_u, rem;
                fd.divmod(pvals[ri], q_u, rem);
                two_plus[mi].add(rem, static_cast<uint8_t>(ri));
                i64 nrem = (rem == 0) ? 0 : (m - rem);
                two_minus[mi].add(nrem, static_cast<uint8_t>(ri));
            }
        }
    }

    // ---------- Emitters ----------

    inline void emit_r1(uint16_t idx, uint8_t dst, std::vector<Instr>& out) const {
        const R1Entry& e = r1_entries[idx];
        out.push_back({e.op, e.ra, e.rb, dst});
    }

    inline void emit_three_r1(uint16_t idx, uint8_t dst, std::vector<Instr>& out) const {
        const R1Entry& e = three_r1_entries[idx];
        out.push_back({e.op, e.ra, e.rb, dst});
    }

    inline void emit_r2_packed(uint32_t recipe, uint8_t dst, std::vector<Instr>& out) const {
        uint8_t ra = static_cast<uint8_t>(recipe & 63U);
        uint8_t rb = static_cast<uint8_t>((recipe >> 6) & 63U);
        uint8_t rc = static_cast<uint8_t>((recipe >> 12) & 63U);
        uint8_t op1 = static_cast<uint8_t>((recipe >> 18) & 3U);
        uint8_t op2 = static_cast<uint8_t>((recipe >> 20) & 7U);
        out.push_back({op1, ra, rb, dst});
        if (rc == R2_SELF_RC) {
            out.push_back({(op2 == R2_OP_MUL) ? OP_MUL : OP_ADD, dst, dst, dst});
        } else if (op2 == R2_OP_ADD) {
            out.push_back({OP_ADD, dst, rc, dst});
        } else if (op2 == R2_OP_SUB) {
            out.push_back({OP_SUB, dst, rc, dst});
        } else if (op2 == R2_OP_RSUB) {
            out.push_back({OP_SUB, rc, dst, dst});
        } else if (op2 == R2_OP_MUL) {
            out.push_back({OP_MUL, dst, rc, dst});
        } else if (op2 == R2_OP_DIV) {
            out.push_back({OP_DIV, dst, rc, dst});
        } else {
            out.push_back({OP_DIV, rc, dst, dst});
        }
    }

    inline void emit_r3(const R3Hit& h, uint8_t dst, uint8_t tmp, std::vector<Instr>& out) const {
        if (!h.is_r1r1) {
            emit_r2_packed(h.r2_recipe, dst, out);
            if (h.rc == R2_SELF_RC) {
                out.push_back({(h.op == R2_OP_MUL) ? OP_MUL : OP_ADD, dst, dst, dst});
            } else if (h.op == R2_OP_ADD) {
                out.push_back({OP_ADD, dst, h.rc, dst});
            } else if (h.op == R2_OP_SUB) {
                out.push_back({OP_SUB, dst, h.rc, dst});
            } else if (h.op == R2_OP_RSUB) {
                out.push_back({OP_SUB, h.rc, dst, dst});
            } else if (h.op == R2_OP_MUL) {
                out.push_back({OP_MUL, dst, h.rc, dst});
            } else if (h.op == R2_OP_DIV) {
                out.push_back({OP_DIV, dst, h.rc, dst});
            } else {
                out.push_back({OP_DIV, h.rc, dst, dst});
            }
        } else {
            emit_r1(h.r1_a, dst, out);
            emit_r1(h.r1_b, tmp, out);
            out.push_back({h.op, dst, tmp, dst});
        }
    }

    inline void emit_r4(const R4Hit& h, uint8_t dst, uint8_t tmp, std::vector<Instr>& out) const {
        emit_r2_packed(h.r2_recipe, dst, out);
        emit_r1(h.r1_idx, tmp, out);
        if (h.op == R2_OP_ADD) out.push_back({OP_ADD, dst, tmp, dst});
        else if (h.op == R2_OP_SUB) out.push_back({OP_SUB, dst, tmp, dst});
        else if (h.op == R2_OP_RSUB) out.push_back({OP_SUB, tmp, dst, dst});
        else if (h.op == R2_OP_MUL) out.push_back({OP_MUL, dst, tmp, dst});
        else if (h.op == R2_OP_DIV) out.push_back({OP_DIV, dst, tmp, dst});
        else out.push_back({OP_DIV, tmp, dst, dst});
    }

    inline void emit_r2_mul_r2(uint32_t rec_a, uint32_t rec_b, uint8_t dst0, uint8_t dst1,
                               std::vector<Instr>& out) const {
        emit_r2_packed(rec_a, dst0, out);
        emit_r2_packed(rec_b, dst1, out);
        out.push_back({OP_MUL, dst0, dst1, dst0});
    }

    inline void emit_r2_mul_r3(uint32_t rec_a, const R3Hit& r3_b, uint8_t dst0, uint8_t dst1,
                               std::vector<Instr>& out) const {
        emit_r3(r3_b, dst0, dst1, out);
        emit_r2_packed(rec_a, dst1, out);
        out.push_back({OP_MUL, dst0, dst1, dst0});
    }

    inline void emit_shift(ShiftKind sk, uint8_t sreg, uint8_t dst, std::vector<Instr>& out) const {
        if (sk == SHIFT_PLUS_V) out.push_back({OP_ADD, dst, sreg, dst});
        else if (sk == SHIFT_MINUS_V) out.push_back({OP_SUB, dst, sreg, dst});
        else if (sk == SHIFT_DIV_V) out.push_back({OP_DIV, dst, sreg, dst});
    }

    // ---------- Exact R2 / R3 / R4 / R2*R2 / R2*R3 Lookups ----------

    bool lookup_r2(i64 x, uint32_t& out_recipe, bool exact_fallback = false) const {
        if (r2_table.find(x, out_recipe)) return true;
        if (!exact_fallback || !r2_table.full || x < 1 || x > vl) return false;

        const i128 vl128 = static_cast<i128>(vl);
        const i128 x128 = static_cast<i128>(x);
        const i128 r1m128 = static_cast<i128>(r1_max);

        if ((x & 1LL) == 0 && x >= 2 && (x >> 1) <= r1_max) {
            if (const uint16_t* p = r1_find_fast(x >> 1)) {
                const R1Entry& e = r1_entries[*p];
                out_recipe = pack_r2_recipe(e.ra, e.rb, R2_SELF_RC, e.op, R2_OP_ADD);
                return true;
            }
        }
        if (x >= 4 && x128 <= r1m128 * r1m128) {
            i64 sr = exact_isqrt(x);
            if (sr <= r1_max && static_cast<i128>(sr) * sr == x128) {
                if (const uint16_t* p = r1_find_fast(sr)) {
                    const R1Entry& e = r1_entries[*p];
                    out_recipe = pack_r2_recipe(e.ra, e.rb, R2_SELF_RC, e.op, R2_OP_MUL);
                    return true;
                }
            }
        }
        FastDiv fd_x;
        if (x >= 2) fd_x.init(x);
        for (uint8_t sl : sorted_all_slots) {
            i64 c = pvals[sl];
            uint8_t rc = pregs[sl];
            if (x > c && (x - c) <= r1_max) {
                if (const uint16_t* p = r1_find_fast(x - c)) {
                    const R1Entry& e = r1_entries[*p];
                    out_recipe = pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_ADD);
                    return true;
                }
            }
            if (x128 + c <= vl128 && x128 + c <= r1m128) {
                if (const uint16_t* p = r1_find_fast(x + c)) {
                    const R1Entry& e = r1_entries[*p];
                    out_recipe = pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_SUB);
                    return true;
                }
            }
            if (c > x && (c - x) <= r1_max) {
                if (const uint16_t* p = r1_find_fast(c - x)) {
                    const R1Entry& e = r1_entries[*p];
                    out_recipe = pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_RSUB);
                    return true;
                }
            }
            if (c >= 2 && x >= c && x128 <= r1m128 * c) {
                i64 q, rem;
                pfast[sl].divmod(x, q, rem);
                if (rem == 0 && q <= r1_max) {
                    if (const uint16_t* p = r1_find_fast(q)) {
                        const R1Entry& e = r1_entries[*p];
                        out_recipe = pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_MUL);
                        return true;
                    }
                }
            }
            if (c >= 2 && x128 * c <= vl128 && x128 * c <= r1m128) {
                if (const uint16_t* p = r1_find_fast(static_cast<i64>(x128 * c))) {
                    const R1Entry& e = r1_entries[*p];
                    out_recipe = pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_DIV);
                    return true;
                }
            }
            if (x >= 2 && c >= x + x) {
                i64 q, rem;
                fd_x.divmod(c, q, rem);
                if (rem == 0 && q <= r1_max) {
                    if (const uint16_t* p = r1_find_fast(q)) {
                        const R1Entry& e = r1_entries[*p];
                        out_recipe = pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_RDIV);
                        return true;
                    }
                }
            }
        }
        return false;
    }

    R3Hit check_r3_v2c(i64 x) const {
        R3Hit hit;
        if (r2_table.max_val == 0 || x < 1 || x > vl) return hit;
        const i128 vl128 = static_cast<i128>(vl);
        const i128 x128 = static_cast<i128>(x);
        const i128 r2m128 = static_cast<i128>(r2_table.max_val);

        uint32_t rec = 0;
        if ((x & 1LL) == 0 && x >= 2 && (x >> 1) <= r2_table.max_val) {
            if (r2_table.find(x >> 1, rec)) {
                hit = {true, false, rec, 0, 0, R2_OP_ADD, R2_SELF_RC};
                return hit;
            }
        }
        if (x >= 4 && x128 <= r2m128 * r2m128) {
            i64 sr = exact_isqrt(x);
            if (sr <= r2_table.max_val && static_cast<i128>(sr) * sr == x128) {
                if (r2_table.find(sr, rec)) {
                    hit = {true, false, rec, 0, 0, R2_OP_MUL, R2_SELF_RC};
                    return hit;
                }
            }
        }

        const bool can_add_sub_div = (x128 <= r2m128 + static_cast<i128>(d_max)) || (x < d_max);
        bool can_mul_up = true;
        FastDiv fd_x;
        if (x >= 2) fd_x.init(x);

        for (uint8_t sl : sorted_all_slots) {
            const i64 c = pvals[sl];
            const uint8_t rc = pregs[sl];

            if (can_add_sub_div) {
                if (x > c && (x - c) <= r2_table.max_val) {
                    if (r2_table.find(x - c, rec)) {
                        hit = {true, false, rec, 0, 0, R2_OP_ADD, rc};
                        return hit;
                    }
                }
                if (x128 + c <= vl128 && x128 + c <= r2m128) {
                    if (r2_table.find(x + c, rec)) {
                        hit = {true, false, rec, 0, 0, R2_OP_SUB, rc};
                        return hit;
                    }
                }
                if (c > x && (c - x) <= r2_table.max_val) {
                    if (r2_table.find(c - x, rec)) {
                        hit = {true, false, rec, 0, 0, R2_OP_RSUB, rc};
                        return hit;
                    }
                }
                if (can_mul_up && c >= 2) {
                    i128 xc = x128 * static_cast<i128>(c);
                    if (xc <= vl128 && xc <= r2m128) {
                        if (r2_table.find(static_cast<i64>(xc), rec)) {
                            hit = {true, false, rec, 0, 0, R2_OP_DIV, rc};
                            return hit;
                        }
                    } else {
                        can_mul_up = false;
                    }
                }
                if (x >= 2 && c >= x + x) {
                    i64 q, rem;
                    fd_x.divmod(c, q, rem);
                    if (rem == 0 && q <= r2_table.max_val && r2_table.find(q, rec)) {
                        hit = {true, false, rec, 0, 0, R2_OP_RDIV, rc};
                        return hit;
                    }
                }
            }
            if (c >= 2 && x >= c && x128 <= r2m128 * static_cast<i128>(c)) {
                i64 q, rem;
                pfast[sl].divmod(x, q, rem);
                if (rem == 0 && q <= r2_table.max_val && r2_table.find(q, rec)) {
                    hit = {true, false, rec, 0, 0, R2_OP_MUL, rc};
                    return hit;
                }
            }
        }
        return hit;
    }

    R3Hit check_r3_r1r1(i64 x) const {
        R3Hit hit;
        if (r1_sorted_asc.empty() || x < 1 || x > vl) return hit;
        const i128 vl128 = static_cast<i128>(vl);
        const i128 x128 = static_cast<i128>(x);
        const i128 r1m128 = static_cast<i128>(r1_max);
        if (x128 > r1m128 * r1m128 && x128 > r1m128 + r1m128) return hit;

        const bool can_add_sub = (x128 <= r1m128 + r1m128);
        bool can_mul_up = true;
        const i64 sx = exact_isqrt(x);

        for (uint16_t idx : r1_sorted_asc) {
            const i64 v = r1_vals[idx];
            if (can_add_sub) {
                if (v <= (x >> 1) && (x - v) <= r1_max) {
                    if (const uint16_t* p = r1_find_fast(x - v)) {
                        hit = {true, true, 0, idx, *p, OP_ADD, 0};
                        return hit;
                    }
                }
                if (v > x && (v - x) <= r1_max) {
                    if (const uint16_t* p = r1_find_fast(v - x)) {
                        hit = {true, true, 0, idx, *p, OP_SUB, 0};
                        return hit;
                    }
                }
            }
            if (v >= 2 && v <= sx && x128 <= r1m128 * static_cast<i128>(v)) {
                i64 q, rem;
                r1_fast[idx].divmod(x, q, rem);
                if (rem == 0 && q <= r1_max) {
                    if (const uint16_t* p = r1_find_fast(q)) {
                        hit = {true, true, 0, idx, *p, OP_MUL, 0};
                        return hit;
                    }
                }
            }
            if (can_mul_up && v >= 2) {
                i128 xv = x128 * static_cast<i128>(v);
                if (xv <= vl128 && xv <= r1m128) {
                    if (const uint16_t* p = r1_find_fast(static_cast<i64>(xv))) {
                        hit = {true, true, 0, *p, idx, OP_DIV, 0};
                        return hit;
                    }
                } else {
                    can_mul_up = false;
                }
            }
        }
        return hit;
    }

    R3Hit check_r3(i64 x, bool include_r1r1 = true) const {
        R3Hit h = check_r3_v2c(x);
        if (h.found || !include_r1r1) return h;
        return check_r3_r1r1(x);
    }

    R4Hit check_r4(i64 x, i64 max_v1_limit = std::numeric_limits<i64>::max()) const {
        R4Hit hit;
        if (r1_sorted_asc.empty() || r2_table.max_val == 0 || x < 1 || x > vl) return hit;
        const i128 vl128 = static_cast<i128>(vl);
        const i128 x128 = static_cast<i128>(x);
        const i128 r2m128 = static_cast<i128>(r2_table.max_val);
        const i128 r1m128 = static_cast<i128>(r1_max);
        if (x128 > r2m128 * r1m128 && x128 > r2m128 + r1m128) return hit;

        const bool can_add_sub = (x128 <= r2m128 + r1m128) || (x < r1_max);
        bool can_mul_up = true;
        uint32_t rec = 0;
        FastDiv fd_x;
        if (x >= 2) fd_x.init(x);
        const i64 half_x = x >> 1;
        const i128 two_x128 = x128 + x128;

        for (uint16_t idx : r1_sorted_asc) {
            const i64 v1 = r1_vals[idx];
            if (v1 > max_v1_limit) break;

            if (v1 < x) {
                if (can_add_sub) {
                    if ((x - v1) <= r2_table.max_val && r2_table.find(x - v1, rec)) {
                        hit = {true, rec, idx, R2_OP_ADD};
                        return hit;
                    }
                    if (x128 + v1 <= vl128 && x128 + v1 <= r2m128 && r2_table.find(x + v1, rec)) {
                        hit = {true, rec, idx, R2_OP_SUB};
                        return hit;
                    }
                }
                if (v1 >= 2 && v1 <= half_x && x128 <= r2m128 * static_cast<i128>(v1)) {
                    i64 q, rem;
                    r1_fast[idx].divmod(x, q, rem);
                    if (rem == 0 && q <= r2_table.max_val && r2_table.find(q, rec)) {
                        hit = {true, rec, idx, R2_OP_MUL};
                        return hit;
                    }
                }
                if (can_mul_up && v1 >= 2) {
                    i128 xv = x128 * static_cast<i128>(v1);
                    if (xv <= vl128 && xv <= r2m128) {
                        if (r2_table.find(static_cast<i64>(xv), rec)) {
                            hit = {true, rec, idx, R2_OP_DIV};
                            return hit;
                        }
                    } else {
                        can_mul_up = false;
                    }
                }
            } else if (v1 > x) {
                if (can_add_sub) {
                    if (x128 + v1 <= vl128 && x128 + v1 <= r2m128 && r2_table.find(x + v1, rec)) {
                        hit = {true, rec, idx, R2_OP_SUB};
                        return hit;
                    }
                    if ((v1 - x) <= r2_table.max_val && r2_table.find(v1 - x, rec)) {
                        hit = {true, rec, idx, R2_OP_RSUB};
                        return hit;
                    }
                }
                if (can_mul_up && v1 >= 2) {
                    i128 xv = x128 * static_cast<i128>(v1);
                    if (xv <= vl128 && xv <= r2m128) {
                        if (r2_table.find(static_cast<i64>(xv), rec)) {
                            hit = {true, rec, idx, R2_OP_DIV};
                            return hit;
                        }
                    } else {
                        can_mul_up = false;
                    }
                }
                if (x >= 2 && static_cast<i128>(v1) >= two_x128) {
                    i64 q, rem;
                    fd_x.divmod(v1, q, rem);
                    if (rem == 0 && q <= r2_table.max_val && r2_table.find(q, rec)) {
                        hit = {true, rec, idx, R2_OP_RDIV};
                        return hit;
                    }
                }
            }
        }
        return hit;
    }

    int check_r2_mul_r2_or_r3(i64 x, bool allow_r3, bool has_2nd_scratch, int rho_steps,
                              uint32_t& out_rec_a, uint32_t& out_rec_b, R3Hit& out_r3_b) const {
        if (!has_2nd_scratch || x < 4 || x > R2R2_MAX_X || r2_table.max_val <= 1) return 0;
        const i128 x128 = static_cast<i128>(x);
        const i128 r2m128 = static_cast<i128>(r2_table.max_val);
        const i128 r1m128 = static_cast<i128>(r1_max);
        const i128 max_r3_bound = std::max(
            std::max(r2m128 * static_cast<i128>(d_max), r2m128 + static_cast<i128>(d_max)),
            std::max(r1m128 * r1m128, r1m128 + r1m128));

        const bool can_r2r2 = (x128 <= r2m128 * r2m128);
        const bool can_r2r3 = allow_r3 && (x128 <= r2m128 * max_r3_bound);
        if (!can_r2r2 && !can_r2r3) return 0;

        FactorCache& fc = get_thread_factor_cache();
        const bool allow_ins = (fc.cache.size() < 49152);
        const PrimePowerList& pp = fc.factorize(static_cast<u64>(x), rho_steps, allow_ins);
        if (pp.empty() || (pp.size() == 1 && pp[0].second == 1)) return 0;

        const u64 r2_scale = static_cast<u64>(std::max<i64>(1000000LL, r2_table.max_val));
        enumerate_divisors_from_pp_into(static_cast<u64>(x), pp, r2r2_div_buf, r2r2_div_tmp, 256,
                                        r2_scale);
        const i64 sq = exact_isqrt(x);

        if (can_r2r2) {
            for (i64 d : r2r2_div_buf) {
                if (d < 2 || d > sq) continue;
                const i64 co = x / d;
                if (d > r2_table.max_val || co > r2_table.max_val) continue;
                uint32_t ra = 0, rb = 0;
                if (r2_table.find(d, ra) && r2_table.find(co, rb)) {
                    out_rec_a = ra;
                    out_rec_b = rb;
                    return 5;
                }
            }
        }

        if (can_r2r3) {
            struct PairR3 {
                i64 B;
                uint32_t rec_a;
            };
            std::vector<PairR3> r3_cands;
            r3_cands.reserve(24);
            for (i64 d : r2r2_div_buf) {
                if (d < 2 || d > sq) continue;
                const i64 co = x / d;
                uint32_t rec = 0;
                if (d <= r2_table.max_val && static_cast<i128>(co) <= max_r3_bound &&
                    r2_table.find(d, rec)) {
                    r3_cands.push_back({co, rec});
                }
                if (co != d && co <= r2_table.max_val && static_cast<i128>(d) <= max_r3_bound &&
                    r2_table.find(co, rec)) {
                    r3_cands.push_back({d, rec});
                }
            }
            if (!r3_cands.empty()) {
                std::sort(r3_cands.begin(), r3_cands.end(),
                          [](const PairR3& a, const PairR3& b) { return a.B < b.B; });
                const size_t lim_v2c = std::min<size_t>(r3_cands.size(), 12);
                for (size_t i = 0; i < lim_v2c; ++i) {
                    R3Hit h = check_r3_v2c(r3_cands[i].B);
                    if (h.found) {
                        out_rec_a = r3_cands[i].rec_a;
                        out_r3_b = h;
                        return 6;
                    }
                }
                const size_t lim_r1r1 = std::min<size_t>(r3_cands.size(), 4);
                for (size_t i = 0; i < lim_r1r1; ++i) {
                    R3Hit h = check_r3_r1r1(r3_cands[i].B);
                    if (h.found) {
                        out_rec_a = r3_cands[i].rec_a;
                        out_r3_b = h;
                        return 6;
                    }
                }
            }
        }
        return 0;
    }

    inline int fast_cost_le2(i64 x) const {
        if (x < 1 || x > vl) return INF_COST;
        if (x <= d_max && pool_map.find(x) != nullptr) return 0;
        if (x <= r1_max && r1_find_fast(x) != nullptr) return 1;
        if (r2_table.contains(x)) return 2;
        return INF_COST;
    }

    void select_shift_slots(size_t limit, std::vector<uint8_t>& out) const {
        out.clear();
        const size_t K = sorted_all_slots.size();
        if (K <= limit) {
            out = sorted_all_slots;
            return;
        }
        const size_t small_cnt = std::min<size_t>(K, (limit * 3) / 4);
        out.reserve(limit);
        for (size_t i = 0; i < small_cnt; ++i) out.push_back(sorted_all_slots[i]);
        const size_t rem = limit - small_cnt;
        const size_t span = K - small_cnt;
        for (size_t k = 0; k < rem; ++k) {
            size_t idx = small_cnt + (k * span) / rem;
            out.push_back(sorted_all_slots[idx]);
        }
    }

    bool validate_candidate_ops(const std::vector<Instr>& ops, i64 expected_val) const {
        if (ops.empty()) return false;
        const int R = puzzle.registers;
        i64 r[64];
        uint8_t d[64];
        std::memcpy(r, state_regs, sizeof(r));
        std::memcpy(d, state_def, sizeof(d));
        i64 last = 0;
        for (const auto& ins : ops) {
            if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R) return false;
            if (((live_across_mask >> ins.d) & 1ULL) != 0ULL) return false;
            if (!d[ins.i] || !d[ins.j]) return false;
            i64 rv = 0;
            if (!safe_eval_op(ins.op, r[ins.i], r[ins.j], vl, rv)) return false;
            r[ins.d] = rv;
            d[ins.d] = 1;
            last = rv;
        }
        return last == expected_val;
    }

    // ---------- Multi-Root Wide Backward Beam Search + Unrestricted v1%M + In-Beam Div ----------

    SearchResult search_into(i64 val, int budget, uint8_t dst0, uint8_t dst1, uint8_t dst2,
                             int cur_beam_w = -1, bool enable_deep_scans = true,
                             bool enable_factor_jumps = true, bool allow_root_r4 = false,
                             bool allow_root_r1m = false) {
        SearchResult res;
        if (budget < 0 || val < 1 || val > vl || dst0 == INVALID_REG) return res;
        const int eff_beam_w = (cur_beam_w > 0) ? cur_beam_w : beam_w;
        const bool has_2nd_scratch = (dst1 != INVALID_REG);
        const bool has_3rd_scratch = (dst2 != INVALID_REG);

        if (val <= d_max) {
            if (const uint8_t* pr = pool_map.find(val)) {
                res.found = true;
                res.cost = 0;
                res.pool_reg = *pr;
                return res;
            }
        }
        if (budget == 0) return res;

        if (val <= r1_max) {
            if (const uint16_t* r1p = r1_map.find(val)) {
                res.found = true;
                res.cost = 1;
                emit_r1(*r1p, dst0, res.ops);
                return res;
            }
        }
        if (budget == 1) return res;

        {
            uint32_t r2_rec = 0;
            if (lookup_r2(val, r2_rec, true)) {
                res.found = true;
                res.cost = 2;
                emit_r2_packed(r2_rec, dst0, res.ops);
                return res;
            }
        }
        if (budget == 2) return res;

        {
            R3Hit r3 = check_r3(val, has_2nd_scratch);
            if (r3.found) {
                res.found = true;
                res.cost = 3;
                emit_r3(r3, dst0, has_2nd_scratch ? dst1 : dst0, res.ops);
                return res;
            }
        }
        if (budget == 3) return res;

        if (has_2nd_scratch && (enable_deep_scans || allow_root_r4)) {
            R4Hit r4 = check_r4(val);
            if (r4.found) {
                res.found = true;
                res.cost = 4;
                emit_r4(r4, dst0, dst1, res.ops);
                return res;
            }
            if (budget == 4) return res;
        }

        int root_r2r3_cost = INF_COST;
        uint32_t root_r2r3_rec_a = 0;
        R3Hit root_r2r3_h;
        if (has_2nd_scratch && enable_deep_scans && budget >= 5 && val <= R2R2_MAX_X) {
            uint32_t ra = 0, rb = 0;
            R3Hit r3b;
            int hit_c = check_r2_mul_r2_or_r3(val, budget >= 6, has_2nd_scratch, 12000, ra, rb, r3b);
            if (hit_c == 5) {
                res.found = true;
                res.cost = 5;
                emit_r2_mul_r2(ra, rb, dst0, dst1, res.ops);
                return res;
            } else if (hit_c == 6) {
                root_r2r3_cost = 6;
                root_r2r3_rec_a = ra;
                root_r2r3_h = r3b;
            }
        }

        // Lazy build of Unrestricted v1 % M Residue Buckets on first deep beam search
        if (enable_deep_scans && has_2nd_scratch && enable_mod_buckets && !mod_buckets_built) {
            ensure_mod_buckets_built(saved_target_hint > 0 ? saved_target_hint : val);
        }

        const int eff_max_cost = std::min(budget, max_cost);
        int best_total = eff_max_cost + 1;
        int32_t best_node = -1;
        TermKind best_term = TERM_NONE;
        uint8_t best_term_preg = 0;
        uint16_t best_term_r1 = 0;
        uint32_t best_term_r2_rec = 0;
        uint32_t best_term_r2_rec_b = 0;
        R3Hit best_term_r3;
        R4Hit best_term_r4;

        expanded_set.clear();
        node_pool.clear();
        beam_r3_pool.clear();
        std::vector<i64> layer_cap(static_cast<size_t>(eff_max_cost) + 1,
                                   std::numeric_limits<i64>::max());
        for (int g = 0; g <= eff_max_cost; ++g) layers[g].clear();

        node_pool.push_back({val, -1, 0, 0, STEP_NONE, 1});
        layers[0].push_back({val, 0, 1});

        if (root_r2r3_cost == 6 && 6 < best_total) {
            best_total = 6;
            best_node = 0;
            best_term = TERM_R2_MUL_R3;
            best_term_r2_rec = root_r2r3_rec_a;
            best_term_r3 = root_r2r3_h;
        }

        const i128 vl128 = static_cast<i128>(vl);
        const size_t compact_thresh = static_cast<size_t>(eff_beam_w) * 3;
        const i64 max_term_val = std::max(d_max, std::max(r1_max, r2_table.max_val));

        auto select_diverse_layer = [&](std::vector<LayerItem>& vec, int lg, bool mark_expanded) {
            if (vec.empty()) return;
            std::sort(vec.begin(), vec.end(), [](const LayerItem& a, const LayerItem& b) {
                if (a.val != b.val) return a.val < b.val;
                return a.is_root > b.is_root;
            });

            std::vector<LayerItem> uniq;
            uniq.reserve(vec.size());
            i64 prev_v = -1;
            for (const LayerItem& item : vec) {
                if (item.val == prev_v) continue;
                prev_v = item.val;
                if (expanded_set.contains(item.val)) continue;
                uniq.push_back(item);
            }

            const size_t W = static_cast<size_t>(eff_beam_w);
            if (uniq.size() <= W) {
                vec = std::move(uniq);
            } else {
                std::vector<uint8_t> picked(uniq.size(), 0);
                std::vector<LayerItem> out;
                out.reserve(W + 4);

                const size_t max_roots = std::max<size_t>(1, W / 4);
                size_t root_kept = 0;
                for (size_t i = 0; i < uniq.size() && root_kept < max_roots; ++i) {
                    if (uniq[i].is_root) {
                        picked[i] = 1;
                        out.push_back(uniq[i]);
                        ++root_kept;
                    }
                }

                const size_t rem_W = (W > out.size()) ? (W - out.size()) : 0;
                const size_t n_small = (rem_W * 65) / 100;
                const size_t n_smooth = (rem_W * 20) / 100;
                const size_t n_div = rem_W - n_small - n_smooth;

                size_t small_added = 0;
                i64 small_max_val = std::numeric_limits<i64>::max();
                for (size_t i = 0; i < uniq.size() && small_added < n_small; ++i) {
                    if (picked[i]) continue;
                    picked[i] = 1;
                    out.push_back(uniq[i]);
                    small_max_val = uniq[i].val;
                    ++small_added;
                }
                if (small_added == n_small && n_small > 0) {
                    layer_cap[lg] = small_max_val;
                }

                std::vector<size_t> rest;
                rest.reserve(uniq.size() - out.size());
                for (size_t i = 0; i < uniq.size(); ++i) {
                    if (!picked[i]) rest.push_back(i);
                }

                if (n_smooth > 0 && !rest.empty()) {
                    std::vector<std::pair<i64, size_t>> sm;
                    sm.reserve(rest.size());
                    for (size_t idx : rest) sm.push_back({smooth_residual_13(uniq[idx].val), idx});
                    size_t take = std::min(n_smooth, sm.size());
                    if (take < sm.size()) {
                        std::nth_element(sm.begin(), sm.begin() + static_cast<ptrdiff_t>(take),
                                         sm.end());
                    }
                    for (size_t i = 0; i < take; ++i) {
                        size_t idx = sm[i].second;
                        if (!picked[idx]) {
                            picked[idx] = 1;
                            out.push_back(uniq[idx]);
                        }
                    }
                }

                if (n_div > 0 && !div_score_slots.empty()) {
                    std::vector<std::pair<u64, size_t>> dv;
                    dv.reserve(rest.size());
                    for (size_t idx : rest) {
                        if (!picked[idx]) dv.push_back({compute_div_score(uniq[idx].val), idx});
                    }
                    size_t take = std::min(n_div, dv.size());
                    if (take < dv.size()) {
                        std::nth_element(dv.begin(), dv.begin() + static_cast<ptrdiff_t>(take),
                                         dv.end());
                    }
                    for (size_t i = 0; i < take; ++i) {
                        size_t idx = dv[i].second;
                        if (!picked[idx]) {
                            picked[idx] = 1;
                            out.push_back(uniq[idx]);
                        }
                    }
                }

                for (size_t i = 0; i < uniq.size() && out.size() < W; ++i) {
                    if (!picked[i]) {
                        picked[i] = 1;
                        out.push_back(uniq[i]);
                    }
                }

                std::sort(out.begin(), out.end(), [](const LayerItem& a, const LayerItem& b) {
                    return a.val < b.val;
                });
                vec = std::move(out);
            }

            if (mark_expanded) {
                size_t write = 0;
                for (size_t i = 0; i < vec.size(); ++i) {
                    if (expanded_set.insert(vec[i].val)) {
                        vec[write++] = vec[i];
                    }
                }
                vec.resize(write);
            }
        };

        auto push_child = [&](int next_g, i64 q, int32_t parent_idx, uint32_t aux32,
                              uint16_t m_idx, StepKind kind, bool is_root = false) {
            if (next_g >= best_total || q < 1 || q > vl) return;

            if (q <= d_max) {
                if (const uint8_t* pr = pool_map.find(q)) {
                    int32_t nid = static_cast<int32_t>(node_pool.size());
                    node_pool.push_back({q, parent_idx, aux32, m_idx, static_cast<uint8_t>(kind), 0});
                    best_total = next_g;
                    best_node = nid;
                    best_term = TERM_POOL;
                    best_term_preg = *pr;
                    return;
                }
            }
            if (next_g + 1 < best_total && q <= r1_max) {
                if (const uint16_t* r1p = r1_find_fast(q)) {
                    int32_t nid = static_cast<int32_t>(node_pool.size());
                    node_pool.push_back({q, parent_idx, aux32, m_idx, static_cast<uint8_t>(kind), 0});
                    best_total = next_g + 1;
                    best_node = nid;
                    best_term = TERM_R1;
                    best_term_r1 = *r1p;
                    return;
                }
            }
            if (enable_deep_scans && next_g + 2 < best_total &&
                (next_g <= 5 || is_root || q < layer_cap[next_g]) && q <= r2_table.max_val) {
                uint32_t r2_rec = 0;
                if (r2_table.find(q, r2_rec)) {
                    int32_t nid = static_cast<int32_t>(node_pool.size());
                    node_pool.push_back({q, parent_idx, aux32, m_idx, static_cast<uint8_t>(kind), 0});
                    best_total = next_g + 2;
                    best_node = nid;
                    best_term = TERM_R2;
                    best_term_r2_rec = r2_rec;
                    return;
                }
            }
            if (next_g + 1 >= best_total) return;
            if (!is_root && q >= layer_cap[next_g]) {
                bool quick_smooth = ((q & 3LL) == 0LL) || ((q % 3LL) == 0LL) || ((q % 5LL) == 0LL);
                if (!quick_smooth) return;
            }
            if (expanded_set.contains(q)) return;

            int32_t nid = static_cast<int32_t>(node_pool.size());
            node_pool.push_back({q, parent_idx, aux32, m_idx, static_cast<uint8_t>(kind),
                                 static_cast<uint8_t>(is_root ? 1 : 0)});
            layers[next_g].push_back({q, nid, static_cast<uint8_t>(is_root ? 1 : 0)});
            if (layers[next_g].size() >= compact_thresh) {
                select_diverse_layer(layers[next_g], next_g, false);
            }
        };

        // ---------- Multi-Root Backward Beam Seeding (Cost 1 & Cost 2) ----------
        if (1 < best_total) {
            const auto& div_slots = enable_deep_scans ? sorted_div_trick_slots : sorted_small_d_slots;
            const size_t max_div_seed = enable_deep_scans ? div_slots.size() : std::min<size_t>(div_slots.size(), 6);
            for (size_t di = 0; di < max_div_seed && 1 < best_total; ++di) {
                uint8_t dsl = div_slots[di];
                const i64 d = pvals[dsl];
                const i128 td128 = static_cast<i128>(val) * static_cast<i128>(d);
                if (td128 > vl128) break;
                const i64 N = static_cast<i64>(td128);
                const uint8_t dreg = pregs[dsl];
                push_child(1, N, 0, 0, dreg, STEP_MUL_D, true);

                if (enable_deep_scans && 1 + 3 < best_total) {
                    const int32_t nid_xd = static_cast<int32_t>(node_pool.size());
                    node_pool.push_back({N, 0, 0, dreg, STEP_MUL_D, 1});
                    R3Hit h3 = check_r3(N, has_2nd_scratch);
                    if (h3.found) {
                        best_total = 4;
                        best_node = nid_xd;
                        best_term = TERM_R3;
                        best_term_r3 = h3;
                        continue;
                    }
                    if (has_2nd_scratch && 1 + 4 < best_total) {
                        const i64 v1_lim = std::max<i64>(10000000LL, (N < (1LL << 58)) ? (N * 8) : vl);
                        R4Hit h4 = check_r4(N, v1_lim);
                        if (h4.found) {
                            best_total = 5;
                            best_node = nid_xd;
                            best_term = TERM_R4;
                            best_term_r4 = h4;
                            continue;
                        }
                    }
                    if (has_2nd_scratch && 1 + 5 < best_total && N <= R2R2_MAX_X && di < 12) {
                        uint32_t ra = 0, rb = 0;
                        R3Hit r3b;
                        int hc = check_r2_mul_r2_or_r3(N, (1 + 6 < best_total && di < 6),
                                                       has_2nd_scratch, 10000, ra, rb, r3b);
                        if (hc == 5 && 6 < best_total) {
                            best_total = 6;
                            best_node = nid_xd;
                            best_term = TERM_R2_MUL_R2;
                            best_term_r2_rec = ra;
                            best_term_r2_rec_b = rb;
                        } else if (hc == 6 && 7 < best_total) {
                            best_total = 7;
                            best_node = nid_xd;
                            best_term = TERM_R2_MUL_R3;
                            best_term_r2_rec = ra;
                            best_term_r3 = r3b;
                        }
                    }
                }
            }

            for (uint8_t mi : sorted_m_ge2_slots) {
                if (1 >= best_total) break;
                i64 q, rem;
                pfast[mi].divmod(val, q, rem);
                if (rem == 0 && q >= 1) {
                    push_child(1, q, 0, 0, pregs[mi], STEP_DIV_M, true);
                }
            }

            for (uint8_t ri : sorted_all_slots) {
                if (1 >= best_total) break;
                const i64 P = pvals[ri];
                const uint8_t rreg = pregs[ri];
                const bool prot_diff = enable_deep_scans;
                if (val > P) {
                    push_child(1, val - P, 0, rreg, 0, STEP_SUB_R, prot_diff);
                } else if (P > val) {
                    push_child(1, P - val, 0, rreg, 0, STEP_RSUB, prot_diff);
                }
                if (static_cast<i128>(val) + static_cast<i128>(P) <= vl128) {
                    push_child(1, val + P, 0, rreg, 0, STEP_ADD_R, false);
                }
            }

            if (enable_deep_scans && has_2nd_scratch && 2 < best_total && !r1_sorted_asc.empty()) {
                auto it = std::lower_bound(
                    r1_sorted_asc.begin(), r1_sorted_asc.end(), val,
                    [&](uint16_t idx, i64 target) { return r1_vals[idx] < target; });
                struct R1Res {
                    i64 res;
                    uint16_t ri;
                    StepKind sk;
                };
                std::vector<R1Res> r1_cands;
                r1_cands.reserve(64);
                auto it_hi = it;
                for (int k = 0; k < 24 && it_hi != r1_sorted_asc.end(); ++k, ++it_hi) {
                    uint16_t ri = *it_hi;
                    i64 v1 = r1_vals[ri];
                    if (v1 > val) r1_cands.push_back({v1 - val, ri, STEP_RSUB_R1});
                }
                auto it_lo = it;
                for (int k = 0; k < 24 && it_lo != r1_sorted_asc.begin(); ++k) {
                    --it_lo;
                    uint16_t ri = *it_lo;
                    i64 v1 = r1_vals[ri];
                    if (val > v1) r1_cands.push_back({val - v1, ri, STEP_SUB_R1});
                }
                std::sort(r1_cands.begin(), r1_cands.end(),
                          [](const R1Res& a, const R1Res& b) { return a.res < b.res; });
                const size_t n_take = std::min<size_t>(r1_cands.size(), 32);
                for (size_t i = 0; i < n_take && 2 < best_total; ++i) {
                    push_child(2, r1_cands[i].res, 0, 0, r1_cands[i].ri, r1_cands[i].sk, i < 16);
                }
            }

            if (enable_deep_scans && 2 < best_total) {
                for (uint8_t mi : sorted_m_ge2_slots) {
                    if (2 >= best_total) break;
                    const uint8_t dreg = pregs[mi];
                    i64 q0, rem;
                    pfast[mi].divmod(val, q0, rem);
                    u64 rmask = two_plus[mi].find_mask(rem);
                    while (rmask && 2 < best_total) {
                        int ri = __builtin_ctzll(rmask);
                        rmask &= rmask - 1ULL;
                        const i64 P = pvals[ri];
                        if (val > P) {
                            i64 q, rr;
                            pfast[mi].divmod(val - P, q, rr);
                            if (q >= 1 && q < val) push_child(2, q, 0, pregs[ri], dreg, STEP_2OP_PLUS, false);
                        } else if (P > val) {
                            i64 q, rr;
                            pfast[mi].divmod(P - val, q, rr);
                            if (q >= 1) push_child(2, q, 0, pregs[ri], dreg, STEP_2OP_RSUB, false);
                        }
                    }
                    rmask = two_minus[mi].find_mask(rem);
                    while (rmask && 2 < best_total) {
                        int ri = __builtin_ctzll(rmask);
                        rmask &= rmask - 1ULL;
                        const i64 P = pvals[ri];
                        if (static_cast<i128>(val) + static_cast<i128>(P) <= vl128) {
                            i64 q, rr;
                            pfast[mi].divmod(val + P, q, rr);
                            if (q >= 1 && q < val) push_child(2, q, 0, pregs[ri], dreg, STEP_2OP_MINUS, false);
                        }
                    }
                }
            }
        }

        // Upgraded In-Beam Exact-Division Transitions (x * d <= vl) for cost <= 4, top 64 nodes!
        auto run_exact_div_trick_for_node = [&](int g, i64 x, int32_t nid, bool do_r3_v2c,
                                                bool do_r3_r1r1, bool do_r4, bool do_r2r2,
                                                bool do_1jump, bool do_r1m_jump,
                                                bool protect_push) {
            const auto& dlist = (g == 0) ? sorted_div_trick_slots : sorted_inbeam_div_slots;
            if (dlist.empty() || g + 1 >= best_total) return;
            const int ng = g + 1;
            const i64 cap_m1 = (ng + 1 <= eff_max_cost) ? layer_cap[ng + 1] : 0;
            const i64 cap_m2 = (ng + 2 <= eff_max_cost) ? layer_cap[ng + 2] : 0;
            const i64 cap_m3 = (ng + 3 <= eff_max_cost) ? layer_cap[ng + 3] : 0;
            const i64 cap_m4 = (ng + 4 <= eff_max_cost) ? layer_cap[ng + 4] : 0;

            for (size_t di = 0; di < dlist.size() && ng < best_total; ++di) {
                uint8_t dsl = dlist[di];
                const i64 d = pvals[dsl];
                const i128 xd128 = static_cast<i128>(x) * static_cast<i128>(d);
                if (xd128 > vl128) {
                    if (g == 0) break; // sorted_div_trick_slots is ascending
                    continue;          // sorted_inbeam_div_slots puts primes before composites
                }
                const i64 N = static_cast<i64>(xd128);
                const uint8_t dreg = pregs[dsl];

                const int32_t nid_xd = static_cast<int32_t>(node_pool.size());
                node_pool.push_back({N, nid, 0, dreg, STEP_MUL_D, 0});

                if (N <= d_max) {
                    if (const uint8_t* pr = pool_map.find(N)) {
                        best_total = ng;
                        best_node = nid_xd;
                        best_term = TERM_POOL;
                        best_term_preg = *pr;
                        continue;
                    }
                }
                if (ng + 1 < best_total && N <= r1_max) {
                    if (const uint16_t* r1p = r1_find_fast(N)) {
                        best_total = ng + 1;
                        best_node = nid_xd;
                        best_term = TERM_R1;
                        best_term_r1 = *r1p;
                        continue;
                    }
                }
                if (ng + 2 < best_total && N <= r2_table.max_val) {
                    uint32_t rec = 0;
                    if (r2_table.find(N, rec)) {
                        best_total = ng + 2;
                        best_node = nid_xd;
                        best_term = TERM_R2;
                        best_term_r2_rec = rec;
                        continue;
                    }
                }
                if (do_r3_v2c && ng + 3 < best_total) {
                    R3Hit h = check_r3_v2c(N);
                    if (!h.found && do_r3_r1r1 && has_2nd_scratch) {
                        h = check_r3_r1r1(N);
                    }
                    if (h.found) {
                        best_total = ng + 3;
                        best_node = nid_xd;
                        best_term = TERM_R3;
                        best_term_r3 = h;
                        continue;
                    }
                }
                if (do_r4 && has_2nd_scratch && ng + 4 < best_total) {
                    const i64 v1_lim = std::max<i64>(10000000LL, (N < (1LL << 58)) ? (N * 8) : vl);
                    R4Hit h = check_r4(N, v1_lim);
                    if (h.found) {
                        best_total = ng + 4;
                        best_node = nid_xd;
                        best_term = TERM_R4;
                        best_term_r4 = h;
                        continue;
                    }
                }
                if (do_r2r2 && has_2nd_scratch && ng + 5 < best_total && N <= R2R2_MAX_X && di < 4) {
                    uint32_t ra = 0, rb = 0;
                    R3Hit r3b;
                    int hc = check_r2_mul_r2_or_r3(N, false, has_2nd_scratch, 8000, ra, rb, r3b);
                    if (hc == 5 && ng + 5 < best_total) {
                        best_total = ng + 5;
                        best_node = nid_xd;
                        best_term = TERM_R2_MUL_R2;
                        best_term_r2_rec = ra;
                        best_term_r2_rec_b = rb;
                        continue;
                    }
                }

                // Allow protected push into next beam layer so x*d survives smallest-value pruning!
                if (protect_push && di < 4 && ng + 1 < best_total) {
                    push_child(ng, N, nid, 0, dreg, STEP_MUL_D, true);
                }

                if (do_1jump && ng + 1 < best_total) {
                    for (int idx_m = static_cast<int>(sorted_m_ge2_slots.size()) - 1; idx_m >= 0;
                         --idx_m) {
                        const uint8_t mi = sorted_m_ge2_slots[static_cast<size_t>(idx_m)];
                        const i64 m = pvals[mi];
                        if (m <= d) break;
                        const uint8_t mreg = pregs[mi];
                        i64 q, rem;
                        pfast[mi].divmod(N, q, rem);
                        if (rem == 0 && q >= 1 && q < x && ng + 1 < best_total) {
                            if (q < cap_m1 || q <= max_term_val) {
                                push_child(ng + 1, q, nid_xd, 0, mreg, STEP_DIV_M);
                            }
                        } else if (ng + 2 < best_total) {
                            u64 rmask = two_plus[mi].find_mask(rem);
                            while (rmask) {
                                int ri = __builtin_ctzll(rmask);
                                rmask &= rmask - 1ULL;
                                i64 r = pvals[ri];
                                if (N > r) {
                                    i64 q2, rr;
                                    pfast[mi].divmod(N - r, q2, rr);
                                    if (q2 >= 1 && q2 < x && (q2 < cap_m2 || q2 <= max_term_val)) {
                                        push_child(ng + 2, q2, nid_xd, pregs[ri], mreg, STEP_2OP_PLUS);
                                    }
                                }
                            }
                            rmask = two_minus[mi].find_mask(rem);
                            while (rmask) {
                                int ri = __builtin_ctzll(rmask);
                                rmask &= rmask - 1ULL;
                                i64 r = pvals[ri];
                                if (static_cast<i128>(N) + static_cast<i128>(r) <= vl128) {
                                    i64 q2, rr;
                                    pfast[mi].divmod(N + r, q2, rr);
                                    if (q2 >= 1 && q2 < x && (q2 < cap_m2 || q2 <= max_term_val)) {
                                        push_child(ng + 2, q2, nid_xd, pregs[ri], mreg, STEP_2OP_MINUS);
                                    }
                                }
                            }
                        }
                    }
                }

                if (do_r1m_jump && has_2nd_scratch && !r1_ge16_desc.empty() && ng + 2 < best_total) {
                    size_t lo = 0, hi = r1_ge16_desc.size();
                    while (lo < hi) {
                        size_t mid = (lo + hi) >> 1;
                        if (r1_vals[r1_ge16_desc[mid]] > N) lo = mid + 1;
                        else hi = mid;
                    }
                    const i64 min_M = std::max<i64>(d + 1, 16);
                    for (size_t mi_pos = lo; mi_pos < r1_ge16_desc.size(); ++mi_pos) {
                        if (ng + 2 >= best_total) break;
                        const uint16_t mi = r1_ge16_desc[mi_pos];
                        const i64 M = r1_vals[mi];
                        if (M < min_M) break;
                        i64 q, rem;
                        r1_fast[mi].divmod(N, q, rem);
                        if (rem == 0) {
                            if (q >= 1 && q < x && (q < cap_m2 || q <= max_term_val)) {
                                push_child(ng + 2, q, nid_xd, 0, mi, STEP_R1M_EXACT);
                            }
                            continue;
                        }
                        if (q >= 1 && q < x) {
                            if (ng + 3 < best_total && rem <= d_max &&
                                (q < cap_m3 || q <= max_term_val)) {
                                if (const uint8_t* pr = pool_map.find(rem)) {
                                    push_child(ng + 3, q, nid_xd, *pr, mi, STEP_R1M_V_PLUS);
                                }
                            }
                            if (ng + 4 < best_total && rem <= r1_max &&
                                (q < cap_m4 || q <= max_term_val)) {
                                if (const uint16_t* vr = r1_find_fast(rem)) {
                                    push_child(ng + 4, q, nid_xd, *vr, mi, STEP_R1M_R1_PLUS);
                                }
                            }
                        }
                        const i64 nrem = M - rem;
                        const i64 qp1 = q + 1;
                        if (qp1 < x && static_cast<i128>(N) + static_cast<i128>(nrem) <= vl128) {
                            if (ng + 3 < best_total && nrem <= d_max &&
                                (qp1 < cap_m3 || qp1 <= max_term_val)) {
                                if (const uint8_t* pr = pool_map.find(nrem)) {
                                    push_child(ng + 3, qp1, nid_xd, *pr, mi, STEP_R1M_V_MINUS);
                                }
                            }
                            if (ng + 4 < best_total && nrem <= r1_max &&
                                (qp1 < cap_m4 || qp1 <= max_term_val)) {
                                if (const uint16_t* vr = r1_find_fast(nrem)) {
                                    push_child(ng + 4, qp1, nid_xd, *vr, mi, STEP_R1M_R1_MINUS);
                                }
                            }
                        }
                    }
                }
            }
        };

        struct R3Cand {
            i64 div_a;
            i64 cofac_b;
            uint16_t shift_pack;
            int shift_ops;
            int cofac_c2;
            StepKind r3_step_kind;
        };
        std::vector<R3Cand> r3_cands;
        std::vector<uint8_t> shift_slots;
        std::vector<i64> div_buf;
        std::vector<u64> div_tmp;
        div_buf.reserve(256);
        div_tmp.reserve(512);

        auto run_divisor_jumps_for_node = [&](int g, i64 x, int32_t nid,
                                              size_t max_r_shifts, size_t max_r1_shifts,
                                              size_t max_d_mults,
                                              int rho_cap_direct, int rho_cap_shift,
                                              size_t max_r3_v2c_checks,
                                              size_t max_r3_r1r1_checks) {
            if (!has_2nd_scratch || x < 64 || g + 2 >= best_total) return;

            r3_cands.clear();
            const u64 r2_scale = static_cast<u64>(std::max<i64>(1000000LL, r2_table.max_val));
            const i128 r2m128 = static_cast<i128>(r2_table.max_val);
            const i128 r1m128 = static_cast<i128>(r1_max);
            const i128 max_r3_v2c_bound =
                std::max(r2m128 * static_cast<i128>(d_max), r2m128 + static_cast<i128>(d_max));
            const i128 max_r3_r1r1_bound = std::max(r1m128 * r1m128, r1m128 + r1m128);
            const i128 max_r3_bound = has_3rd_scratch
                                          ? std::max(max_r3_v2c_bound, max_r3_r1r1_bound)
                                          : max_r3_v2c_bound;

            auto process_factored_N = [&](i64 N, const PrimePowerList& pp, ShiftKind sk,
                                          uint8_t sreg, i64 shift_val, int s_ops) {
                if (N < 16 || pp.empty()) return;
                if (pp.size() == 1 && pp[0].second == 1) return;

                const uint16_t spack = pack_shift(sreg, sk);
                const size_t div_cap = (g == 0) ? 240 : 128;
                enumerate_divisors_from_pp_into(static_cast<u64>(N), pp, div_buf, div_tmp, div_cap, r2_scale);
                const i64 sq = exact_isqrt(N);
                const int ng_v = g + 1 + s_ops;
                const int ng_r1 = g + 2 + s_ops;
                const int ng_r2 = g + 3 + s_ops;
                const int ng_r3 = g + 4 + s_ops;
                const i64 cap_v = (ng_v <= eff_max_cost) ? layer_cap[ng_v] : 0;
                const i64 cap_r1 = (ng_r1 <= eff_max_cost) ? layer_cap[ng_r1] : 0;
                const i64 cap_r2 = (ng_r2 <= eff_max_cost) ? layer_cap[ng_r2] : 0;
                const i64 cap_r3 = (ng_r3 <= eff_max_cost) ? layer_cap[ng_r3] : 0;
                const bool force_v_r1 = (sk == SHIFT_DIV_V) || !enable_deep_scans || (g == 0);

                auto try_divisor_pair = [&](i64 A, i64 B) {
                    if (A <= 1 || B <= 1 || A >= N || B >= N) return;
                    if (A <= d_max) {
                        if (const uint8_t* pr = pool_map.find(A)) {
                            if (ng_v < best_total && (force_v_r1 || shift_val >= A) &&
                                (B < cap_v || B <= max_term_val)) {
                                push_child(ng_v, B, nid, *pr, spack, STEP_DIVJ_V);
                            }
                            return;
                        }
                    }
                    if (A <= r1_max) {
                        if (const uint16_t* r1p = r1_find_fast(A)) {
                            if (ng_r1 < best_total && (force_v_r1 || shift_val >= A || A < 64) &&
                                (B < cap_r1 || B <= max_term_val)) {
                                push_child(ng_r1, B, nid, *r1p, spack, STEP_DIVJ_R1);
                            }
                            return;
                        }
                    }
                    if (ng_r2 < best_total && A <= r2_table.max_val &&
                        (B < cap_r2 || B <= max_term_val)) {
                        uint32_t rec = 0;
                        if (r2_table.find(A, rec)) {
                            push_child(ng_r2, B, nid, rec, spack, STEP_DIVJ_R2);
                            return;
                        }
                    }
                    if (ng_r3 < best_total && static_cast<i128>(A) <= max_r3_bound &&
                        (B < cap_r3 || B <= max_term_val) && r3_cands.size() < 768) {
                        int bc2 = (B <= max_term_val) ? fast_cost_le2(B) : INF_COST;
                        r3_cands.push_back({A, B, spack, s_ops, bc2, STEP_DIVJ_R3});
                    }
                };

                for (i64 d : div_buf) {
                    if (d <= 1 || d > sq) continue;
                    i64 co = N / d;
                    try_divisor_pair(d, co);
                    if (co != d) try_divisor_pair(co, d);
                }
            };

            auto process_factored_N_r1shift = [&](i64 N, const PrimePowerList& pp,
                                                  uint16_t r1_idx, bool is_plus) {
                if (N < 64 || pp.empty()) return;
                if (pp.size() == 1 && pp[0].second == 1) return;
                const int ng_r2 = g + 5;
                const int ng_r3 = g + 6;
                if (ng_r2 >= best_total) return;

                enumerate_divisors_from_pp_into(static_cast<u64>(N), pp, div_buf, div_tmp, 160, r2_scale);
                const i64 sq = exact_isqrt(N);
                const i64 cap_r2 = (ng_r2 <= eff_max_cost) ? layer_cap[ng_r2] : 0;
                const i64 cap_r3 = (ng_r3 <= eff_max_cost) ? layer_cap[ng_r3] : 0;
                const StepKind r2_kind = is_plus ? STEP_DIVJ_R2_R1PLUS : STEP_DIVJ_R2_R1MINUS;
                const StepKind r3_kind = is_plus ? STEP_DIVJ_R3_R1PLUS : STEP_DIVJ_R3_R1MINUS;

                auto try_pair_r1s = [&](i64 A, i64 B) {
                    if (A <= 16 || B <= 1 || A >= N || B >= N) return;
                    if (ng_r2 < best_total && A <= r2_table.max_val &&
                        (B < cap_r2 || B <= max_term_val)) {
                        uint32_t rec = 0;
                        if (r2_table.find(A, rec)) {
                            push_child(ng_r2, B, nid, rec, r1_idx, r2_kind);
                            return;
                        }
                    }
                    if (ng_r3 < best_total && static_cast<i128>(A) <= max_r3_bound &&
                        B <= max_term_val && r3_cands.size() < 768) {
                        int bc2 = fast_cost_le2(B);
                        if (bc2 <= 2 || B < cap_r3) {
                            r3_cands.push_back({A, B, r1_idx, 2, bc2, r3_kind});
                        }
                    }
                };

                for (i64 d : div_buf) {
                    if (d <= 1 || d > sq) continue;
                    i64 co = N / d;
                    try_pair_r1s(d, co);
                    if (co != d) try_pair_r1s(co, d);
                }
            };

            FactorCache& fc = get_thread_factor_cache();
            const bool allow_cache_ins = (g == 0) || (fc.cache.size() < 49152);

            const PrimePowerList pp_x = fc.factorize(static_cast<u64>(x), rho_cap_direct, allow_cache_ins);
            process_factored_N(x, pp_x, SHIFT_NONE, 0, 0, 0);

            if (g + 3 < best_total && !sorted_small_d_slots.empty() && max_d_mults > 0) {
                const size_t nd = std::min<size_t>(sorted_small_d_slots.size(), max_d_mults);
                for (size_t di = 0; di < nd && g + 3 < best_total; ++di) {
                    uint8_t dsl = sorted_small_d_slots[di];
                    i64 d = pvals[dsl];
                    i128 xd = static_cast<i128>(x) * static_cast<i128>(d);
                    if (xd > vl128) break;
                    PrimePowerList pp_xd = FactorCache::merge_with_small_d(pp_x, static_cast<u64>(d));
                    process_factored_N(static_cast<i64>(xd), pp_xd, SHIFT_DIV_V, pregs[dsl], d, 1);
                }
            }

            if (g + 3 < best_total && max_r_shifts > 0) {
                select_shift_slots(max_r_shifts, shift_slots);
                for (size_t si = 0; si < shift_slots.size() && g + 3 < best_total; ++si) {
                    uint8_t rsl = shift_slots[si];
                    const i64 r = pvals[rsl];
                    const uint8_t rreg = pregs[rsl];
                    const int eff_rcap = (g == 0 && si < 12) ? rho_cap_shift : std::min(rho_cap_shift, 8000);
                    if (x > r + 15) {
                        const i64 xm = x - r;
                        const PrimePowerList& ppm =
                            fc.factorize(static_cast<u64>(xm), eff_rcap, allow_cache_ins);
                        process_factored_N(xm, ppm, SHIFT_PLUS_V, rreg, r, 1);
                    }
                    if (static_cast<i128>(x) + static_cast<i128>(r) <= vl128) {
                        const i64 xp = x + r;
                        const PrimePowerList& ppp =
                            fc.factorize(static_cast<u64>(xp), eff_rcap, allow_cache_ins);
                        process_factored_N(xp, ppp, SHIFT_MINUS_V, rreg, r, 1);
                    }
                }
            }

            if (g == 0 && g + 5 < best_total && max_r1_shifts > 0 && !r1_sorted_asc.empty()) {
                const size_t nr1 = std::min<size_t>(r1_sorted_asc.size(), max_r1_shifts);
                for (size_t ri = 0; ri < nr1 && g + 5 < best_total; ++ri) {
                    const uint16_t r1_idx = r1_sorted_asc[ri];
                    const i64 r = r1_vals[r1_idx];
                    if (x > r + 63) {
                        const i64 xm = x - r;
                        const PrimePowerList& ppm = fc.factorize(static_cast<u64>(xm), 8000, allow_cache_ins);
                        process_factored_N_r1shift(xm, ppm, r1_idx, true);
                    }
                    if (static_cast<i128>(x) + static_cast<i128>(r) <= vl128) {
                        const i64 xp = x + r;
                        const PrimePowerList& ppp = fc.factorize(static_cast<u64>(xp), 8000, allow_cache_ins);
                        process_factored_N_r1shift(xp, ppp, r1_idx, false);
                    }
                }
            }

            if (!r3_cands.empty() && g + 4 < best_total) {
                std::sort(r3_cands.begin(), r3_cands.end(), [](const R3Cand& a, const R3Cand& b) {
                    int ka = (a.cofac_c2 <= 2) ? (a.cofac_c2 + a.shift_ops) : 100;
                    int kb = (b.cofac_c2 <= 2) ? (b.cofac_c2 + b.shift_ops) : 100;
                    if (ka != kb) return ka < kb;
                    if (a.cofac_b != b.cofac_b) return a.cofac_b < b.cofac_b;
                    return a.shift_ops < b.shift_ops;
                });

                size_t v2c_done = 0;
                size_t r1r1_done = 0;
                i64 prev_a = -1, prev_b = -1;
                for (const auto& rc : r3_cands) {
                    const int ng = g + 4 + rc.shift_ops;
                    if (ng >= best_total) continue;
                    if (rc.div_a == prev_a && rc.cofac_b == prev_b) continue;
                    prev_a = rc.div_a;
                    prev_b = rc.cofac_b;

                    const bool is_instant = (rc.cofac_c2 <= 2);
                    if (!is_instant && v2c_done >= max_r3_v2c_checks) break;

                    R3Hit h;
                    if (static_cast<i128>(rc.div_a) <= max_r3_v2c_bound) {
                        h = check_r3_v2c(rc.div_a);
                        ++v2c_done;
                    }
                    if (!h.found && has_3rd_scratch &&
                        static_cast<i128>(rc.div_a) <= max_r3_r1r1_bound &&
                        ((is_instant && r1r1_done < max_r3_r1r1_checks + 4) ||
                         r1r1_done < max_r3_r1r1_checks)) {
                        h = check_r3_r1r1(rc.div_a);
                        ++r1r1_done;
                    }
                    if (h.found) {
                        uint32_t r3_idx = static_cast<uint32_t>(beam_r3_pool.size());
                        beam_r3_pool.push_back(h);
                        push_child(ng, rc.cofac_b, nid, r3_idx, rc.shift_pack, rc.r3_step_kind);
                    }
                }
            }
        };

        for (int g = 0; g < eff_max_cost; ++g) {
            if (g + 1 >= best_total) break;
            auto& cur = layers[g];
            if (cur.empty()) continue;

            if (g > 0) {
                select_diverse_layer(cur, g, true);
                if (cur.empty()) continue;
            } else {
                expanded_set.insert(val);
            }

            if (!enable_deep_scans && g > 0 && g + 2 < best_total) {
                for (const LayerItem& item : cur) {
                    if (g + 2 >= best_total) break;
                    uint32_t r2_rec = 0;
                    if (r2_table.find(item.val, r2_rec)) {
                        best_total = g + 2;
                        best_node = item.nid;
                        best_term = TERM_R2;
                        best_term_r2_rec = r2_rec;
                        break;
                    }
                }
            }

            // 3-op R3 terminals: top 400 nodes per layer
            if (g > 0 && g + 3 < best_total) {
                const size_t n_v2c = std::min<size_t>(cur.size(), enable_deep_scans ? 400 : 24);
                for (size_t i = 0; i < n_v2c && g + 3 < best_total; ++i) {
                    R3Hit h = check_r3_v2c(cur[i].val);
                    if (h.found) {
                        best_total = g + 3;
                        best_node = cur[i].nid;
                        best_term = TERM_R3;
                        best_term_r3 = h;
                        break;
                    }
                }
                if (enable_deep_scans && has_2nd_scratch && g + 3 < best_total) {
                    const size_t n_r1r1 = std::min<size_t>(cur.size(), (g <= 2) ? 120 : 48);
                    for (size_t i = 0; i < n_r1r1 && g + 3 < best_total; ++i) {
                        R3Hit h = check_r3_r1r1(cur[i].val);
                        if (h.found) {
                            best_total = g + 3;
                            best_node = cur[i].nid;
                            best_term = TERM_R3;
                            best_term_r3 = h;
                            break;
                        }
                    }
                }
            }

            // 4-op R4 terminals: top 120 nodes per layer
            if (enable_deep_scans && has_2nd_scratch && g > 0 && g + 4 < best_total) {
                const size_t n_r4 = std::min<size_t>(cur.size(), (g <= 3) ? 120 : 48);
                for (size_t i = 0; i < n_r4 && g + 4 < best_total; ++i) {
                    const i64 xv = cur[i].val;
                    const i64 v1_lim = std::max<i64>(10000000LL, (xv < (1LL << 58)) ? (xv * 8) : vl);
                    R4Hit h = check_r4(xv, v1_lim);
                    if (h.found) {
                        best_total = g + 4;
                        best_node = cur[i].nid;
                        best_term = TERM_R4;
                        best_term_r4 = h;
                        break;
                    }
                }
            }

            // 5-op R2*R2 (and 6-op R2*R3) Factor Terminal on top 32 smallest nodes
            if (enable_deep_scans && has_2nd_scratch && g > 0 && g + 5 < best_total) {
                const size_t n_r2r2 = std::min<size_t>(cur.size(), 32);
                for (size_t i = 0; i < n_r2r2 && g + 5 < best_total; ++i) {
                    const i64 xv = cur[i].val;
                    if (xv < 4 || xv > R2R2_MAX_X) continue;
                    uint32_t ra = 0, rb = 0;
                    R3Hit r3b;
                    const bool try_r3 = (g + 6 < best_total) && (i < 10);
                    int hc = check_r2_mul_r2_or_r3(xv, try_r3, has_2nd_scratch, 12000, ra, rb, r3b);
                    if (hc == 5 && g + 5 < best_total) {
                        best_total = g + 5;
                        best_node = cur[i].nid;
                        best_term = TERM_R2_MUL_R2;
                        best_term_r2_rec = ra;
                        best_term_r2_rec_b = rb;
                        break;
                    } else if (hc == 6 && g + 6 < best_total) {
                        best_total = g + 6;
                        best_node = cur[i].nid;
                        best_term = TERM_R2_MUL_R3;
                        best_term_r2_rec = ra;
                        best_term_r3 = r3b;
                    }
                }
            }

            if (g + 1 >= best_total) break;

            // UPGRADE B1: In-Beam Exact-Division Transitions (x * d <= vl) for cost <= 4, top 64 nodes!
            if (enable_inbeam_div && !sorted_inbeam_div_slots.empty() && g <= 4 && g + 1 < best_total) {
                if (g == 0) {
                    run_exact_div_trick_for_node(0, cur[0].val, cur[0].nid, true, has_2nd_scratch,
                                                 enable_deep_scans, enable_deep_scans, true,
                                                 enable_deep_scans || allow_root_r1m, false);
                } else if (enable_deep_scans) {
                    const size_t n_ed = std::min<size_t>(cur.size(), 64);
                    for (size_t ci = 0; ci < n_ed && g + 1 < best_total; ++ci) {
                        const bool do_r3v = (ci < 32);
                        const bool do_r3r1 = (g <= 2 && ci < 12);
                        const bool do_r4 = (g <= 1 && ci < 10);
                        const bool do_r2r2 = (g <= 2 && ci < 10);
                        const bool do_1j = (g <= 2 && ci < 20);
                        const bool prot_p = (g <= 2 && ci < 16);
                        run_exact_div_trick_for_node(g, cur[ci].val, cur[ci].nid, do_r3v, do_r3r1,
                                                     do_r4, do_r2r2, do_1j, false, prot_p);
                    }
                }
            }

            if (g + 1 >= best_total) break;

            // UPGRADE B2: Direct 2-op x +- v1 -> R2 / R3 hits when x is close to an R1 or R2 anchor!
            if (enable_deep_scans && has_2nd_scratch && g > 0 && g <= 3 && g + 4 < best_total &&
                !r1_sorted_asc.empty()) {
                const size_t n_pm = std::min<size_t>(cur.size(), (g <= 2) ? 48 : 24);
                for (size_t ci = 0; ci < n_pm && g + 4 < best_total; ++ci) {
                    const i64 xv = cur[ci].val;
                    const int32_t nid = cur[ci].nid;
                    const bool try_r3 = (g <= 2 && ci < 16 && g + 5 < best_total);
                    auto check_v1_diff = [&](uint16_t r1i) {
                        const i64 v1 = r1_vals[r1i];
                        if (v1 == xv) return;
                        const bool rev = (v1 > xv);
                        const i64 diff = rev ? (v1 - xv) : (xv - v1);
                        const StepKind sk = rev ? STEP_RSUB_R1 : STEP_SUB_R1;
                        if (diff >= 1 && diff <= r2_table.max_val && g + 4 < best_total) {
                            uint32_t rec = 0;
                            if (r2_table.find(diff, rec)) {
                                int32_t cnid = static_cast<int32_t>(node_pool.size());
                                node_pool.push_back({diff, nid, 0, r1i, static_cast<uint8_t>(sk), 0});
                                best_total = g + 4;
                                best_node = cnid;
                                best_term = TERM_R2;
                                best_term_r2_rec = rec;
                                return;
                            }
                        }
                        if (try_r3 && diff >= 1 && g + 5 < best_total) {
                            R3Hit h = check_r3_v2c(diff);
                            if (h.found) {
                                int32_t cnid = static_cast<int32_t>(node_pool.size());
                                node_pool.push_back({diff, nid, 0, r1i, static_cast<uint8_t>(sk), 0});
                                best_total = g + 5;
                                best_node = cnid;
                                best_term = TERM_R3;
                                best_term_r3 = h;
                                return;
                            }
                        }
                        if (g <= 1 && ci < 16 && diff < layer_cap[g + 2] && g + 2 < best_total) {
                            push_child(g + 2, diff, nid, 0, r1i, sk, false);
                        }
                    };
                    auto it = std::lower_bound(
                        r1_sorted_asc.begin(), r1_sorted_asc.end(), xv,
                        [&](uint16_t idx, i64 target) { return r1_vals[idx] < target; });
                    auto it_hi = it;
                    for (int k = 0; k < 6 && it_hi != r1_sorted_asc.end() && g + 4 < best_total; ++k, ++it_hi) {
                        check_v1_diff(*it_hi);
                    }
                    auto it_lo = it;
                    for (int k = 0; k < 6 && it_lo != r1_sorted_asc.begin() && g + 4 < best_total; ++k) {
                        --it_lo;
                        check_v1_diff(*it_lo);
                    }
                }
            }

            if (g + 1 >= best_total) break;

            if (enable_factor_jumps && has_2nd_scratch && g <= 1 && g + 2 < best_total) {
                if (g == 0) {
                    if (has_3rd_scratch && enable_deep_scans) {
                        run_divisor_jumps_for_node(0, cur[0].val, cur[0].nid,
                                                   24, 12, 16, 12000, 10000, 32, 8);
                    } else {
                        run_divisor_jumps_for_node(0, cur[0].val, cur[0].nid,
                                                   0, 0, 8, 6000, 0, 10, 0);
                    }
                } else if (has_3rd_scratch && enable_deep_scans) {
                    const size_t n_f = std::min<size_t>(cur.size(), 10);
                    for (size_t ci = 0; ci < n_f && g + 2 < best_total; ++ci) {
                        if (cur[ci].val > 1000000LL) {
                            run_divisor_jumps_for_node(g, cur[ci].val, cur[ci].nid,
                                                       6, 0, 4, 8000, 5000, 12, 2);
                        }
                    }
                }
            }

            if (g + 1 >= best_total) break;

            const int g1 = g + 1;
            const int g2 = g + 2;
            const int g3 = g + 3;
            const int g4 = g + 4;
            const int g5 = g + 5;

            // UPGRADE A: Unrestricted v1 % M Residue Buckets for top ~160 medium M in R1 (v1 < M AND v1 > M!)
            if (enable_mod_buckets && has_2nd_scratch && enable_deep_scans && !mod_m_idxs.empty() &&
                g <= 2 && g3 < best_total) {
                const size_t n_mb = std::min<size_t>(cur.size(), (g == 0) ? 1 : ((g == 1) ? 32 : 16));
                const i64 cap_g3 = (g3 <= eff_max_cost) ? layer_cap[g3] : 0;
                const i64 cap_g4 = (g4 <= eff_max_cost) ? layer_cap[g4] : 0;
                const i64 term_bound = (g == 0) ? max_term_val : std::max<i64>(med_d_max, 20000000LL);

                for (size_t ci = 0; ci < n_mb && g3 < best_total; ++ci) {
                    const i64 x = cur[ci].val;
                    const int32_t nid = cur[ci].nid;
                    if (x < 16) continue;
                    int mb_r2r2_checks = 0;
                    const int max_mb_r2r2 = (g == 0) ? 12 : 0;

                    for (size_t ms = 0; ms < mod_m_idxs.size() && g3 < best_total; ++ms) {
                        const uint8_t m_slot = static_cast<uint8_t>(ms);
                        const uint16_t mi = mod_m_idxs[ms];
                        const i64 M = r1_vals[mi];
                        const FastDiv& fd = r1_fast[mi];
                        i64 q0, rem;
                        fd.divmod(x, q0, rem);

                        // Plus branch (x = q*M + v1 -> q = (x - v1)/M) & Rsub branch (x = v1 - q*M -> q = (v1 - x)/M)
                        if (const auto* sl = mod_buckets.find(m_slot, rem)) {
                            for (uint8_t k = 0; k < sl->count && g3 < best_total; ++k) {
                                const bool is_r1 = (((sl->is_r1_mask >> k) & 1U) != 0U);
                                const uint16_t idx = sl->items[k];
                                const int ng = is_r1 ? g4 : g3;
                                if (ng >= best_total) continue;
                                const i64 v = is_r1 ? r1_vals[idx] : pvals[idx];
                                const i64 cap_ng = is_r1 ? cap_g4 : cap_g3;
                                const uint32_t aux = is_r1 ? static_cast<uint32_t>(idx)
                                                           : static_cast<uint32_t>(pregs[idx]);
                                if (x > v) {
                                    i64 q, rr;
                                    fd.divmod(x - v, q, rr);
                                    if (rr == 0 && q >= 1 && (q < x || q <= max_term_val)) {
                                        if (q < cap_ng || q <= term_bound) {
                                            push_child(ng, q, nid, aux, mi,
                                                       is_r1 ? STEP_R1M_R1_PLUS : STEP_R1M_V_PLUS);
                                        }
                                        if (mb_r2r2_checks < max_mb_r2r2 && ng + 5 < best_total &&
                                            q >= 4 && q <= R1M_R2R2_MAX_Q) {
                                            ++mb_r2r2_checks;
                                            uint32_t ra = 0, rb = 0;
                                            R3Hit dummy;
                                            if (check_r2_mul_r2_or_r3(q, false, has_2nd_scratch, 6000,
                                                                      ra, rb, dummy) == 5) {
                                                int32_t q_nid = static_cast<int32_t>(node_pool.size());
                                                node_pool.push_back({q, nid, aux, mi,
                                                                     static_cast<uint8_t>(is_r1 ? STEP_R1M_R1_PLUS
                                                                                                : STEP_R1M_V_PLUS),
                                                                     0});
                                                best_total = ng + 5;
                                                best_node = q_nid;
                                                best_term = TERM_R2_MUL_R2;
                                                best_term_r2_rec = ra;
                                                best_term_r2_rec_b = rb;
                                            }
                                        }
                                    }
                                } else if (v > x) {
                                    i64 q, rr;
                                    fd.divmod(v - x, q, rr);
                                    if (rr == 0 && q >= 1 && (q < x || q <= max_term_val) &&
                                        (q < cap_ng || q <= term_bound)) {
                                        push_child(ng, q, nid, aux, mi,
                                                   is_r1 ? STEP_R1M_R1_RSUB : STEP_R1M_V_RSUB);
                                    }
                                }
                            }
                        }

                        // Minus branch (x = q*M - v1 -> q = (x + v1)/M, requiring x + v1 <= vl)
                        const i64 nrem = (rem == 0) ? 0 : (M - rem);
                        if (const auto* sl = mod_buckets.find(m_slot, nrem)) {
                            for (uint8_t k = 0; k < sl->count && g3 < best_total; ++k) {
                                const bool is_r1 = (((sl->is_r1_mask >> k) & 1U) != 0U);
                                const uint16_t idx = sl->items[k];
                                const int ng = is_r1 ? g4 : g3;
                                if (ng >= best_total) continue;
                                const i64 v = is_r1 ? r1_vals[idx] : pvals[idx];
                                if (static_cast<i128>(x) + static_cast<i128>(v) > vl128) continue;
                                const i64 cap_ng = is_r1 ? cap_g4 : cap_g3;
                                const uint32_t aux = is_r1 ? static_cast<uint32_t>(idx)
                                                           : static_cast<uint32_t>(pregs[idx]);
                                i64 q, rr;
                                fd.divmod(x + v, q, rr);
                                if (rr == 0 && q >= 1 && (q < x || q <= max_term_val)) {
                                    if (q < cap_ng || q <= term_bound) {
                                        push_child(ng, q, nid, aux, mi,
                                                   is_r1 ? STEP_R1M_R1_MINUS : STEP_R1M_V_MINUS);
                                    }
                                    if (mb_r2r2_checks < max_mb_r2r2 && ng + 5 < best_total &&
                                        q >= 4 && q <= R1M_R2R2_MAX_Q) {
                                        ++mb_r2r2_checks;
                                        uint32_t ra = 0, rb = 0;
                                        R3Hit dummy;
                                        if (check_r2_mul_r2_or_r3(q, false, has_2nd_scratch, 6000,
                                                                  ra, rb, dummy) == 5) {
                                            int32_t q_nid = static_cast<int32_t>(node_pool.size());
                                            node_pool.push_back({q, nid, aux, mi,
                                                                 static_cast<uint8_t>(is_r1 ? STEP_R1M_R1_MINUS
                                                                                            : STEP_R1M_V_MINUS),
                                                                 0});
                                            best_total = ng + 5;
                                            best_node = q_nid;
                                            best_term = TERM_R2_MUL_R2;
                                            best_term_r2_rec = ra;
                                            best_term_r2_rec_b = rb;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Unified M in R1 Jumps (top 48 nodes per layer) + 8-op 60-bit q in R2*R2 check
            if (has_2nd_scratch && (enable_deep_scans || (allow_root_r1m && g == 0)) &&
                !r1_ge16_desc.empty() && g <= 3 && g3 < best_total) {
                const size_t jump_limit = (g == 0) ? 1 : ((g <= 2) ? 48 : 24);
                const size_t n_jump = std::min<size_t>(cur.size(), jump_limit);
                const i64 med_term_cap = std::max<i64>(med_d_max, 20000000LL);

                for (size_t ci = 0; ci < n_jump && g2 < best_total; ++ci) {
                    const i64 x = cur[ci].val;
                    const int32_t nid = cur[ci].nid;
                    if (x < 16) continue;

                    size_t lo = 0, hi = r1_ge16_desc.size();
                    while (lo < hi) {
                        size_t mid = (lo + hi) >> 1;
                        if (r1_vals[r1_ge16_desc[mid]] > x) lo = mid + 1;
                        else hi = mid;
                    }

                    const bool can_g2 = (g2 < best_total);
                    const bool can_g3 = (g3 < best_total);
                    const bool can_g4 = (g4 < best_total);
                    const bool can_g5 = (g5 < best_total) && ((g == 0) || (g == 1 && ci < 12));
                    const i64 cap_g3 = (g3 <= eff_max_cost) ? layer_cap[g3] : 0;
                    const i64 cap_g4 = (g4 <= eff_max_cost) ? layer_cap[g4] : 0;
                    const i64 cap_g5 = (g5 <= eff_max_cost) ? layer_cap[g5] : 0;
                    const i64 term_bound = (g == 0) ? max_term_val : med_term_cap;
                    const i64 min_M_loop = (g == 0) ? 16 : ((x > 1000000LL) ? 64 : 16);
                    int r2r2_q_checks = 0;
                    const int max_r2r2_q_checks = (g == 0) ? 18 : ((g == 1 && ci < 8) ? 4 : 0);

                    auto try_q_r2r2 = [&](i64 qv, int jump_g, uint32_t aux32, uint16_t mi,
                                          StepKind sk) {
                        if (r2r2_q_checks >= max_r2r2_q_checks) return;
                        if (jump_g + 5 >= best_total) return;
                        if (qv < 4 || qv > R1M_R2R2_MAX_Q) return;
                        ++r2r2_q_checks;
                        uint32_t ra = 0, rb = 0;
                        R3Hit dummy_r3;
                        if (check_r2_mul_r2_or_r3(qv, false, has_2nd_scratch, 6000, ra, rb,
                                                  dummy_r3) == 5) {
                            int32_t q_nid = static_cast<int32_t>(node_pool.size());
                            node_pool.push_back({qv, nid, aux32, mi, static_cast<uint8_t>(sk), 0});
                            best_total = jump_g + 5;
                            best_node = q_nid;
                            best_term = TERM_R2_MUL_R2;
                            best_term_r2_rec = ra;
                            best_term_r2_rec_b = rb;
                        }
                    };

                    for (size_t mi_pos = lo; mi_pos < r1_ge16_desc.size(); ++mi_pos) {
                        if (g2 >= best_total) break;
                        const uint16_t mi = r1_ge16_desc[mi_pos];
                        const i64 M = r1_vals[mi];
                        if (M < min_M_loop) break;

                        i64 q, rem;
                        r1_fast[mi].divmod(x, q, rem);

                        if (rem == 0) {
                            if (can_g2 && q >= 1 && q < x && g2 < best_total) {
                                push_child(g2, q, nid, 0, mi, STEP_R1M_EXACT);
                                if (enable_deep_scans && g2 + 5 < best_total) {
                                    try_q_r2r2(q, g2, 0, mi, STEP_R1M_EXACT);
                                }
                            }
                            continue;
                        }

                        if (q >= 1 && q < x) {
                            const bool q_ok3 = (q < cap_g3) || (q <= term_bound);
                            if (can_g3 && (q_ok3 || q <= R1M_R2R2_MAX_Q) && g3 < best_total &&
                                rem <= d_max) {
                                if (const uint8_t* pr = pool_map.find(rem)) {
                                    if (q_ok3) push_child(g3, q, nid, *pr, mi, STEP_R1M_V_PLUS);
                                    if (enable_deep_scans && g3 + 5 < best_total) {
                                        try_q_r2r2(q, g3, *pr, mi, STEP_R1M_V_PLUS);
                                    }
                                    goto check_minus_branch;
                                }
                            }
                            const bool q_ok4 = (q < cap_g4) || (q <= term_bound);
                            if (can_g4 && q_ok4 && (g == 0 || M >= 128 || q <= 2000000LL) &&
                                g4 < best_total && rem <= r1_max) {
                                if (const uint16_t* vr = r1_find_fast(rem)) {
                                    push_child(g4, q, nid, *vr, mi, STEP_R1M_R1_PLUS);
                                    goto check_minus_branch;
                                }
                            }
                            const bool q_ok5 = (q < cap_g5) || (q <= term_bound);
                            if (can_g5 && q_ok5 && (g == 0 || M >= 512 || q <= 2000000LL) &&
                                g5 < best_total && rem <= r2_table.max_val) {
                                uint32_t rec = 0;
                                if (r2_table.find(rem, rec)) {
                                    push_child(g5, q, nid, rec, mi, STEP_R1M_R2_PLUS);
                                }
                            }
                        }

                    check_minus_branch:
                        const i64 nrem = M - rem;
                        const i64 qp1 = q + 1;
                        if (qp1 < x && static_cast<i128>(x) + static_cast<i128>(nrem) <= vl128) {
                            const bool q_ok3 = (qp1 < cap_g3) || (qp1 <= term_bound);
                            if (can_g3 && (q_ok3 || qp1 <= R1M_R2R2_MAX_Q) && g3 < best_total &&
                                nrem <= d_max) {
                                if (const uint8_t* pr = pool_map.find(nrem)) {
                                    if (q_ok3) push_child(g3, qp1, nid, *pr, mi, STEP_R1M_V_MINUS);
                                    if (enable_deep_scans && g3 + 5 < best_total) {
                                        try_q_r2r2(qp1, g3, *pr, mi, STEP_R1M_V_MINUS);
                                    }
                                    continue;
                                }
                            }
                            const bool q_ok4 = (qp1 < cap_g4) || (qp1 <= term_bound);
                            if (can_g4 && q_ok4 && (g == 0 || M >= 128 || qp1 <= 2000000LL) &&
                                g4 < best_total && nrem <= r1_max) {
                                if (const uint16_t* vr = r1_find_fast(nrem)) {
                                    push_child(g4, qp1, nid, *vr, mi, STEP_R1M_R1_MINUS);
                                    continue;
                                }
                            }
                            const bool q_ok5 = (qp1 < cap_g5) || (qp1 <= term_bound);
                            if (can_g5 && q_ok5 && (g == 0 || M >= 512 || qp1 <= 2000000LL) &&
                                g5 < best_total && nrem <= r2_table.max_val) {
                                uint32_t rec = 0;
                                if (r2_table.find(nrem, rec)) {
                                    push_child(g5, qp1, nid, rec, mi, STEP_R1M_R2_MINUS);
                                }
                            }
                        }
                    }
                }
            }

            if (g1 >= best_total) break;

            for (const LayerItem& item : cur) {
                if (g1 >= best_total) break;
                const i64 x = item.val;
                const int32_t nid = item.nid;

                const bool do_g2 = (g2 < best_total);
                const bool do_g3 = has_2nd_scratch && (g3 < best_total);
                const i64 med_r1_cap = std::min(r1_max, std::max<i64>(three_r1_max, 1000000000LL));
                const i64 cap2 = (g2 <= eff_max_cost)
                                     ? std::max(layer_cap[g2], ((g <= 1) ? r1_max : med_r1_cap) + 1)
                                     : 0;
                const i64 cap3 = (g3 <= eff_max_cost) ? std::max(layer_cap[g3], three_r1_max + 1) : 0;

                i64 max_r_lt_x = med_d_max;
                if (x > med_d_max) {
                    for (int ri = static_cast<int>(sorted_all_slots.size()) - 1; ri >= 0; --ri) {
                        i64 rv = pvals[sorted_all_slots[static_cast<size_t>(ri)]];
                        if (rv < x) {
                            max_r_lt_x = rv;
                            break;
                        }
                    }
                }

                for (int idx_m = static_cast<int>(sorted_m_ge2_slots.size()) - 1; idx_m >= 0; --idx_m) {
                    const uint8_t mi = sorted_m_ge2_slots[static_cast<size_t>(idx_m)];
                    const i64 m = pvals[mi];
                    const uint8_t mreg = pregs[mi];
                    i64 q_exact, rem;
                    pfast[mi].divmod(x, q_exact, rem);

                    if (rem == 0 && q_exact >= 1 && g1 < best_total) {
                        push_child(g1, q_exact, nid, 0, mreg, STEP_DIV_M);
                    }

                    if (do_g2 && g2 < best_total) {
                        const bool can_2p =
                            (x > m) && (x <= max_r_lt_x || (q_exact - (max_r_lt_x / m) - 1) < cap2);
                        if (can_2p) {
                            u64 rmask = two_plus[mi].find_mask(rem);
                            while (rmask) {
                                int ri = __builtin_ctzll(rmask);
                                rmask &= rmask - 1ULL;
                                i64 r = pvals[ri];
                                if (x > r) {
                                    i64 q, rr;
                                    pfast[mi].divmod(x - r, q, rr);
                                    if (q >= 1 && q < x) {
                                        push_child(g2, q, nid, pregs[ri], mreg, STEP_2OP_PLUS);
                                    }
                                }
                            }
                        }
                        if (q_exact < cap2) {
                            u64 rmask = two_minus[mi].find_mask(rem);
                            while (rmask) {
                                int ri = __builtin_ctzll(rmask);
                                rmask &= rmask - 1ULL;
                                i64 r = pvals[ri];
                                if (static_cast<i128>(x) + static_cast<i128>(r) <= vl128) {
                                    i64 q, rr;
                                    pfast[mi].divmod(x + r, q, rr);
                                    if (q >= 1 && q < x) {
                                        push_child(g2, q, nid, pregs[ri], mreg, STEP_2OP_MINUS);
                                    }
                                }
                            }
                        }
                    }

                    if (do_g3 && m >= 16 && m <= MEDIUM_ANCHOR_MAX && g3 < best_total) {
                        const bool can_3p =
                            (x > m) && (x <= three_r1_max || (q_exact - (three_r1_max / m) - 1) < cap3);
                        if (can_3p) {
                            if (const auto* slot = three_plus.find(mi, rem)) {
                                uint16_t idxs[2] = {slot->idx0, slot->idx1};
                                for (int k = 0; k < 2; ++k) {
                                    uint16_t vi = idxs[k];
                                    if (vi == 0xFFFF) break;
                                    i64 v = three_r1_vals[vi];
                                    if (x > v) {
                                        i64 q, rr;
                                        pfast[mi].divmod(x - v, q, rr);
                                        if (q >= 1 && q < x) {
                                            push_child(g3, q, nid, vi, mreg, STEP_3OP_PLUS);
                                        }
                                    }
                                }
                            }
                        }
                        if (q_exact < cap3) {
                            if (const auto* slot = three_minus.find(mi, rem)) {
                                uint16_t idxs[2] = {slot->idx0, slot->idx1};
                                for (int k = 0; k < 2; ++k) {
                                    uint16_t vi = idxs[k];
                                    if (vi == 0xFFFF) break;
                                    i64 v = three_r1_vals[vi];
                                    if (static_cast<i128>(x) + static_cast<i128>(v) <= vl128) {
                                        i64 q, rr;
                                        pfast[mi].divmod(x + v, q, rr);
                                        if (q >= 1 && q < x) {
                                            push_child(g3, q, nid, vi, mreg, STEP_3OP_MINUS);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if (g1 < best_total) {
                    if (!has_two_in_pool && (x & 1LL) == 0 && x >= 2) {
                        push_child(g1, x >> 1, nid, 0, 0, STEP_HALF);
                    }
                    if (x >= 4) {
                        i64 sr = exact_isqrt(x);
                        if (static_cast<i128>(sr) * sr == static_cast<i128>(x)) {
                            push_child(g1, sr, nid, 0, 0, STEP_SQRT);
                        }
                    }
                    if (enable_inbeam_div && !sorted_small_d_slots.empty() && g > 0 && x <= 10000000LL) {
                        const size_t max_small = std::min<size_t>(sorted_small_d_slots.size(), 10);
                        for (size_t di = 0; di < max_small; ++di) {
                            uint8_t dsl = sorted_small_d_slots[di];
                            i64 d = pvals[dsl];
                            i128 xd = static_cast<i128>(x) * static_cast<i128>(d);
                            if (xd > vl128) break;
                            push_child(g1, static_cast<i64>(xd), nid, 0, pregs[dsl], STEP_MUL_D);
                        }
                    }
                    if (g > 0 && (x <= 10000000LL || item.is_root)) {
                        for (uint8_t ri : sorted_all_slots) {
                            const i64 r = pvals[ri];
                            const uint8_t rreg = pregs[ri];
                            if (x > r) {
                                push_child(g1, x - r, nid, rreg, 0, STEP_SUB_R);
                            } else if (r > x && (item.is_root || (r - x) < x)) {
                                push_child(g1, r - x, nid, rreg, 0, STEP_RSUB);
                            }
                            if (static_cast<i128>(x) + static_cast<i128>(r) <= vl128) {
                                push_child(g1, x + r, nid, rreg, 0, STEP_ADD_R);
                            }
                        }
                    }
                }
            }
        }

        if (best_node < 0 || best_total > eff_max_cost) return res;

        std::vector<int32_t> path;
        for (int32_t cur = best_node; cur != -1; cur = node_pool[cur].parent) {
            path.push_back(cur);
        }

        res.ops.clear();
        res.ops.reserve(static_cast<size_t>(best_total));
        uint8_t src_reg = dst0;

        if (best_term == TERM_POOL) {
            src_reg = best_term_preg;
        } else if (best_term == TERM_R1) {
            emit_r1(best_term_r1, dst0, res.ops);
            src_reg = dst0;
        } else if (best_term == TERM_R2) {
            emit_r2_packed(best_term_r2_rec, dst0, res.ops);
            src_reg = dst0;
        } else if (best_term == TERM_R3) {
            if (best_term_r3.is_r1r1 && !has_2nd_scratch) return SearchResult{};
            emit_r3(best_term_r3, dst0, has_2nd_scratch ? dst1 : dst0, res.ops);
            src_reg = dst0;
        } else if (best_term == TERM_R4) {
            if (!has_2nd_scratch) return SearchResult{};
            emit_r4(best_term_r4, dst0, dst1, res.ops);
            src_reg = dst0;
        } else if (best_term == TERM_R2_MUL_R2) {
            if (!has_2nd_scratch) return SearchResult{};
            emit_r2_mul_r2(best_term_r2_rec, best_term_r2_rec_b, dst0, dst1, res.ops);
            src_reg = dst0;
        } else if (best_term == TERM_R2_MUL_R3) {
            if (!has_2nd_scratch) return SearchResult{};
            emit_r2_mul_r3(best_term_r2_rec, best_term_r3, dst0, dst1, res.ops);
            src_reg = dst0;
        }

        for (size_t p = 0; p + 1 < path.size(); ++p) {
            const BeamNode& node = node_pool[path[p]];
            const uint8_t mreg = static_cast<uint8_t>(node.m_idx);
            switch (static_cast<StepKind>(node.kind)) {
                case STEP_DIV_M:
                    res.ops.push_back({OP_MUL, src_reg, mreg, dst0});
                    break;
                case STEP_MUL_D:
                    res.ops.push_back({OP_DIV, src_reg, mreg, dst0});
                    break;
                case STEP_SQRT:
                    res.ops.push_back({OP_MUL, src_reg, src_reg, dst0});
                    break;
                case STEP_HALF:
                    res.ops.push_back({OP_ADD, src_reg, src_reg, dst0});
                    break;
                case STEP_SUB_R:
                    res.ops.push_back({OP_ADD, src_reg, static_cast<uint8_t>(node.aux32), dst0});
                    break;
                case STEP_ADD_R:
                    res.ops.push_back({OP_SUB, src_reg, static_cast<uint8_t>(node.aux32), dst0});
                    break;
                case STEP_RSUB:
                    res.ops.push_back({OP_SUB, static_cast<uint8_t>(node.aux32), src_reg, dst0});
                    break;
                case STEP_SUB_R1:
                    if (!has_2nd_scratch) return SearchResult{};
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_ADD, src_reg, dst1, dst0});
                    break;
                case STEP_ADD_R1:
                    if (!has_2nd_scratch) return SearchResult{};
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_SUB, src_reg, dst1, dst0});
                    break;
                case STEP_RSUB_R1:
                    if (!has_2nd_scratch) return SearchResult{};
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_SUB, dst1, src_reg, dst0});
                    break;
                case STEP_2OP_PLUS:
                    res.ops.push_back({OP_MUL, src_reg, mreg, dst0});
                    res.ops.push_back({OP_ADD, dst0, static_cast<uint8_t>(node.aux32), dst0});
                    break;
                case STEP_2OP_MINUS:
                    res.ops.push_back({OP_MUL, src_reg, mreg, dst0});
                    res.ops.push_back({OP_SUB, dst0, static_cast<uint8_t>(node.aux32), dst0});
                    break;
                case STEP_2OP_RSUB:
                    res.ops.push_back({OP_MUL, src_reg, mreg, dst0});
                    res.ops.push_back({OP_SUB, static_cast<uint8_t>(node.aux32), dst0, dst0});
                    break;
                case STEP_3OP_PLUS:
                    if (!has_2nd_scratch) return SearchResult{};
                    emit_three_r1(static_cast<uint16_t>(node.aux32), dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, mreg, dst0});
                    res.ops.push_back({OP_ADD, dst0, dst1, dst0});
                    break;
                case STEP_3OP_MINUS:
                    if (!has_2nd_scratch) return SearchResult{};
                    emit_three_r1(static_cast<uint16_t>(node.aux32), dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, mreg, dst0});
                    res.ops.push_back({OP_SUB, dst0, dst1, dst0});
                    break;
                case STEP_R1M_EXACT:
                    if (!has_2nd_scratch) return SearchResult{};
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    break;
                case STEP_R1M_V_PLUS:
                    if (!has_2nd_scratch) return SearchResult{};
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    res.ops.push_back({OP_ADD, dst0, static_cast<uint8_t>(node.aux32), dst0});
                    break;
                case STEP_R1M_V_MINUS:
                    if (!has_2nd_scratch) return SearchResult{};
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    res.ops.push_back({OP_SUB, dst0, static_cast<uint8_t>(node.aux32), dst0});
                    break;
                case STEP_R1M_V_RSUB:
                    if (!has_2nd_scratch) return SearchResult{};
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    res.ops.push_back({OP_SUB, static_cast<uint8_t>(node.aux32), dst0, dst0});
                    break;
                case STEP_R1M_R1_PLUS:
                    if (!has_2nd_scratch) return SearchResult{};
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_r1(static_cast<uint16_t>(node.aux32), dst1, res.ops);
                    res.ops.push_back({OP_ADD, dst0, dst1, dst0});
                    break;
                case STEP_R1M_R1_MINUS:
                    if (!has_2nd_scratch) return SearchResult{};
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_r1(static_cast<uint16_t>(node.aux32), dst1, res.ops);
                    res.ops.push_back({OP_SUB, dst0, dst1, dst0});
                    break;
                case STEP_R1M_R1_RSUB:
                    if (!has_2nd_scratch) return SearchResult{};
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_r1(static_cast<uint16_t>(node.aux32), dst1, res.ops);
                    res.ops.push_back({OP_SUB, dst1, dst0, dst0});
                    break;
                case STEP_R1M_R2_PLUS:
                    if (!has_2nd_scratch) return SearchResult{};
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_r2_packed(node.aux32, dst1, res.ops);
                    res.ops.push_back({OP_ADD, dst0, dst1, dst0});
                    break;
                case STEP_R1M_R2_MINUS:
                    if (!has_2nd_scratch) return SearchResult{};
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_r2_packed(node.aux32, dst1, res.ops);
                    res.ops.push_back({OP_SUB, dst0, dst1, dst0});
                    break;
                case STEP_DIVJ_V: {
                    uint8_t sreg = static_cast<uint8_t>(node.m_idx & 0xFFU);
                    ShiftKind sk = static_cast<ShiftKind>(node.m_idx >> 8);
                    res.ops.push_back({OP_MUL, src_reg, static_cast<uint8_t>(node.aux32), dst0});
                    emit_shift(sk, sreg, dst0, res.ops);
                    break;
                }
                case STEP_DIVJ_R1: {
                    if (!has_2nd_scratch) return SearchResult{};
                    uint8_t sreg = static_cast<uint8_t>(node.m_idx & 0xFFU);
                    ShiftKind sk = static_cast<ShiftKind>(node.m_idx >> 8);
                    emit_r1(static_cast<uint16_t>(node.aux32), dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_shift(sk, sreg, dst0, res.ops);
                    break;
                }
                case STEP_DIVJ_R2: {
                    if (!has_2nd_scratch) return SearchResult{};
                    uint8_t sreg = static_cast<uint8_t>(node.m_idx & 0xFFU);
                    ShiftKind sk = static_cast<ShiftKind>(node.m_idx >> 8);
                    emit_r2_packed(node.aux32, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_shift(sk, sreg, dst0, res.ops);
                    break;
                }
                case STEP_DIVJ_R3: {
                    if (!has_2nd_scratch) return SearchResult{};
                    uint8_t sreg = static_cast<uint8_t>(node.m_idx & 0xFFU);
                    ShiftKind sk = static_cast<ShiftKind>(node.m_idx >> 8);
                    const R3Hit& h = beam_r3_pool[node.aux32];
                    if (h.is_r1r1 && !has_3rd_scratch) return SearchResult{};
                    emit_r3(h, dst1, h.is_r1r1 ? dst2 : dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_shift(sk, sreg, dst0, res.ops);
                    break;
                }
                case STEP_DIVJ_R2_R1PLUS:
                    if (!has_2nd_scratch) return SearchResult{};
                    emit_r2_packed(node.aux32, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_ADD, dst0, dst1, dst0});
                    break;
                case STEP_DIVJ_R2_R1MINUS:
                    if (!has_2nd_scratch) return SearchResult{};
                    emit_r2_packed(node.aux32, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_SUB, dst0, dst1, dst0});
                    break;
                case STEP_DIVJ_R3_R1PLUS: {
                    if (!has_2nd_scratch) return SearchResult{};
                    const R3Hit& h = beam_r3_pool[node.aux32];
                    if (h.is_r1r1 && !has_3rd_scratch) return SearchResult{};
                    emit_r3(h, dst1, h.is_r1r1 ? dst2 : dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_ADD, dst0, dst1, dst0});
                    break;
                }
                case STEP_DIVJ_R3_R1MINUS: {
                    if (!has_2nd_scratch) return SearchResult{};
                    const R3Hit& h = beam_r3_pool[node.aux32];
                    if (h.is_r1r1 && !has_3rd_scratch) return SearchResult{};
                    emit_r3(h, dst1, h.is_r1r1 ? dst2 : dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_SUB, dst0, dst1, dst0});
                    break;
                }
                default:
                    return SearchResult{};
            }
            src_reg = dst0;
        }

        res.found = true;
        res.cost = static_cast<int>(res.ops.size());
        return res;
    }

    SearchResult search(i64 val, int budget, int cur_beam_w = -1, bool enable_deep_scans = true,
                        bool enable_factor_jumps = true) {
        return search_into(val, budget, s0, s1, s2, cur_beam_w, enable_deep_scans,
                           enable_factor_jumps);
    }

    // ---------- Direct A in R2 Meet-in-the-Middle Scan ----------

    void try_r2_mitm_scan(i64 T, std::vector<Instr>& best_ops, int& best_cost) {
        if (s1 == INVALID_REG || T < 64 || T > (1LL << 52) || best_cost <= 3 || r2_table.count == 0) {
            return;
        }
        const i128 vl128 = static_cast<i128>(vl);
        const i64 sq = exact_isqrt(T);
        const i64 lo_A = std::max<i64>(2, sq / 32);
        const i64 hi_A = std::min<i64>(T - 1, (sq <= (1LL << 57)) ? (sq * 32) : (T - 1));
        if (lo_A > hi_A) return;

        const int bl_lo = std::max(2, bitlen64(lo_A));
        const int bl_hi = std::min(63, bitlen64(hi_A));
        const int bl_mid = std::min(bl_hi, std::max(bl_lo, bitlen64(sq)));

        std::vector<int> b_order;
        b_order.reserve(static_cast<size_t>(bl_hi - bl_lo + 1));
        b_order.push_back(bl_mid);
        for (int delta = 1; bl_mid - delta >= bl_lo || bl_mid + delta <= bl_hi; ++delta) {
            if (bl_mid - delta >= bl_lo) b_order.push_back(bl_mid - delta);
            if (bl_mid + delta <= bl_hi) b_order.push_back(bl_mid + delta);
        }

        size_t total_in_buckets = 0;
        for (int b : b_order) total_in_buckets += r2_table.bl_vals[b].size();
        if (total_in_buckets == 0) return;

        static constexpr size_t MAX_MITM_SCAN = 25000;
        const size_t stride =
            (total_in_buckets > MAX_MITM_SCAN) ? ((total_in_buckets + MAX_MITM_SCAN - 1) / MAX_MITM_SCAN) : 1;

        const i128 r2m128 = static_cast<i128>(r2_table.max_val);
        const i128 r1m128 = static_cast<i128>(r1_max);
        const i128 max_r3_bound = std::max(
            std::max(r2m128 * static_cast<i128>(d_max), r2m128 + static_cast<i128>(d_max)),
            std::max(r1m128 * r1m128, r1m128 + r1m128));

        struct R3MitmCand {
            i64 q;
            uint32_t rec_A;
            i64 rem;
            int rem_c;
            bool sub_r;
        };
        std::vector<R3MitmCand> r3_cands;
        r3_cands.reserve(24);

        auto try_emit_rem = [&](std::vector<Instr>& seq, i64 rv, int rc_known, bool sub_r) -> bool {
            if (rv == 0) return true;
            if (rc_known == 0) {
                const uint8_t* pr = pool_map.find(rv);
                if (!pr) return false;
                seq.push_back({sub_r ? OP_SUB : OP_ADD, s0, *pr, s0});
                return true;
            }
            if (rc_known == 1) {
                const uint16_t* r1p = r1_find_fast(rv);
                if (!r1p) return false;
                emit_r1(*r1p, s1, seq);
                seq.push_back({sub_r ? OP_SUB : OP_ADD, s0, s1, s0});
                return true;
            }
            if (rc_known == 2) {
                uint32_t rec_r = 0;
                if (!r2_table.find(rv, rec_r)) return false;
                emit_r2_packed(rec_r, s1, seq);
                seq.push_back({sub_r ? OP_SUB : OP_ADD, s0, s1, s0});
                return true;
            }
            return false;
        };

        auto try_q_le2 = [&](i64 qv, uint32_t rec_A, i64 rv, int rc_known, bool sub_r) {
            const int rem_ops = (rv > 0) ? (rc_known + 1) : 0;
            const int base_ops = 3 + rem_ops;
            if (base_ops >= best_cost) return;

            int qc = -1;
            uint8_t q_preg = 0;
            uint16_t q_r1 = 0;
            uint32_t q_r2 = 0;
            if (qv <= d_max) {
                if (const uint8_t* pr = pool_map.find(qv)) {
                    qc = 0;
                    q_preg = *pr;
                }
            }
            if (qc < 0 && base_ops + 1 < best_cost && qv <= r1_max) {
                if (const uint16_t* r1p = r1_find_fast(qv)) {
                    qc = 1;
                    q_r1 = *r1p;
                }
            }
            if (qc < 0 && base_ops + 2 < best_cost && qv <= r2_table.max_val) {
                if (r2_table.find(qv, q_r2)) qc = 2;
            }

            if (qc >= 0) {
                if (base_ops + qc >= best_cost) return;
                std::vector<Instr> seq;
                seq.reserve(static_cast<size_t>(base_ops + qc));
                uint8_t q_reg = s0;
                if (qc == 0) q_reg = q_preg;
                else if (qc == 1) emit_r1(q_r1, s0, seq);
                else emit_r2_packed(q_r2, s0, seq);
                emit_r2_packed(rec_A, s1, seq);
                seq.push_back({OP_MUL, q_reg, s1, s0});
                if (try_emit_rem(seq, rv, rc_known, sub_r)) {
                    if (static_cast<int>(seq.size()) < best_cost && validate_candidate_ops(seq, T)) {
                        best_cost = static_cast<int>(seq.size());
                        best_ops = std::move(seq);
                    }
                }
                return;
            }

            if (base_ops + 3 < best_cost && r3_cands.size() < 24 &&
                static_cast<i128>(qv) <= max_r3_bound) {
                r3_cands.push_back({qv, rec_A, rv, rc_known, sub_r});
            }
        };

        size_t scanned = 0;
        for (int b : b_order) {
            if (scanned >= MAX_MITM_SCAN || best_cost <= 3) break;
            const auto& vals = r2_table.bl_vals[b];
            const auto& recs = r2_table.bl_recs[b];
            const size_t n = vals.size();
            for (size_t i = 0; i < n && scanned < MAX_MITM_SCAN && best_cost > 3; i += stride) {
                const i64 A = vals[i];
                if (A < lo_A || A > hi_A) continue;
                ++scanned;
                const uint32_t rec_A = recs[i];
                const i64 q = T / A;
                const i64 rem = T % A;

                if (rem == 0) {
                    if (q >= 1) try_q_le2(q, rec_A, 0, 0, false);
                    continue;
                }
                if (q >= 1 && best_cost > 4) {
                    int rc = fast_cost_le2(rem);
                    if (rc <= 2 && rc + 4 < best_cost) try_q_le2(q, rec_A, rem, rc, false);
                }
                const i64 nrem = A - rem;
                if (best_cost > 4 && static_cast<i128>(T) + static_cast<i128>(nrem) <= vl128) {
                    int rc = fast_cost_le2(nrem);
                    if (rc <= 2 && rc + 4 < best_cost) try_q_le2(q + 1, rec_A, nrem, rc, true);
                }
            }
        }

        for (const auto& c : r3_cands) {
            const int rem_ops = (c.rem > 0) ? (c.rem_c + 1) : 0;
            if (6 + rem_ops >= best_cost) continue;
            R3Hit h = check_r3(c.q, true);
            if (!h.found) continue;
            std::vector<Instr> seq;
            seq.reserve(static_cast<size_t>(6 + rem_ops));
            emit_r3(h, s0, s1, seq);
            emit_r2_packed(c.rec_A, s1, seq);
            seq.push_back({OP_MUL, s0, s1, s0});
            if (try_emit_rem(seq, c.rem, c.rem_c, c.sub_r)) {
                if (static_cast<int>(seq.size()) < best_cost && validate_candidate_ops(seq, T)) {
                    best_cost = static_cast<int>(seq.size());
                    best_ops = std::move(seq);
                }
            }
        }
    }

    // ---------- Scale/Delta & Rational Emitters ----------

    bool try_emit_scale_delta(uint8_t p_reg, bool is_div, i64 factor, const SearchResult& sr_fac,
                              i64 delta, bool sub_delta, const SearchResult& sr_del,
                              std::vector<Instr>& out) const {
        out.clear();
        const uint8_t scale_op = is_div ? OP_DIV : OP_MUL;
        const uint8_t off_op = sub_delta ? OP_SUB : OP_ADD;

        if (delta == 0) {
            if (!is_div && factor == 2) {
                out.push_back({OP_ADD, p_reg, p_reg, s0});
                return true;
            }
            if (!sr_fac.found) return false;
            if (sr_fac.cost == 0) {
                out.push_back({scale_op, p_reg, sr_fac.pool_reg, s0});
                return true;
            }
            out = sr_fac.ops;
            out.push_back({scale_op, p_reg, s0, s0});
            return true;
        }
        if (!sr_del.found) return false;

        if (s1 != INVALID_REG && sr_del.cost > 0 && !ops_use_reg(sr_del.ops, s0) &&
            sr_del.ops.back().d == s1) {
            if (!is_div && factor == 2) {
                out.push_back({OP_ADD, p_reg, p_reg, s0});
            } else {
                if (!sr_fac.found) return false;
                if (sr_fac.cost == 0) out.push_back({scale_op, p_reg, sr_fac.pool_reg, s0});
                else {
                    out = sr_fac.ops;
                    out.push_back({scale_op, p_reg, s0, s0});
                }
            }
            out.insert(out.end(), sr_del.ops.begin(), sr_del.ops.end());
            out.push_back({off_op, s0, s1, s0});
            return true;
        }

        if (sr_del.cost == 0) {
            if (!is_div && factor == 2) {
                out.push_back({OP_ADD, p_reg, p_reg, s0});
            } else {
                if (!sr_fac.found) return false;
                if (sr_fac.cost == 0) out.push_back({scale_op, p_reg, sr_fac.pool_reg, s0});
                else {
                    out = sr_fac.ops;
                    out.push_back({scale_op, p_reg, s0, s0});
                }
            }
            out.push_back({off_op, s0, sr_del.pool_reg, s0});
            return true;
        }
        if (s1 != INVALID_REG && sr_del.cost == 1) {
            if (!is_div && factor == 2) {
                out.push_back({OP_ADD, p_reg, p_reg, s0});
            } else {
                if (!sr_fac.found) return false;
                if (sr_fac.cost == 0) out.push_back({scale_op, p_reg, sr_fac.pool_reg, s0});
                else {
                    out = sr_fac.ops;
                    out.push_back({scale_op, p_reg, s0, s0});
                }
            }
            Instr d_ins = sr_del.ops[0];
            d_ins.d = s1;
            out.push_back(d_ins);
            out.push_back({off_op, s0, s1, s0});
            return true;
        }
        if (s1 != INVALID_REG && !is_div && factor == 2) {
            out = sr_del.ops;
            out.push_back({OP_ADD, p_reg, p_reg, s1});
            out.push_back({off_op, s1, s0, s0});
            return true;
        }
        if (s1 != INVALID_REG && sr_fac.found && sr_fac.cost == 0) {
            out = sr_del.ops;
            out.push_back({scale_op, p_reg, sr_fac.pool_reg, s1});
            out.push_back({off_op, s1, s0, s0});
            return true;
        }
        if (s1 != INVALID_REG && sr_fac.found && sr_fac.cost == 1) {
            out = sr_del.ops;
            Instr f_ins = sr_fac.ops[0];
            f_ins.d = s1;
            out.push_back(f_ins);
            out.push_back({scale_op, p_reg, s1, s1});
            out.push_back({off_op, s1, s0, s0});
            return true;
        }
        if (s1 != INVALID_REG && sr_fac.found && !ops_use_reg(sr_del.ops, s1)) {
            out = sr_fac.ops;
            out.push_back({scale_op, p_reg, s0, s1});
            out.insert(out.end(), sr_del.ops.begin(), sr_del.ops.end());
            out.push_back({off_op, s1, s0, s0});
            return true;
        }
        if (s1 != INVALID_REG) {
            uint32_t rec = 0;
            if (sr_fac.found && r2_table.find(delta, rec)) {
                if (!is_div && factor == 2) out.push_back({OP_ADD, p_reg, p_reg, s0});
                else if (sr_fac.cost == 0) out.push_back({scale_op, p_reg, sr_fac.pool_reg, s0});
                else {
                    out = sr_fac.ops;
                    out.push_back({scale_op, p_reg, s0, s0});
                }
                emit_r2_packed(rec, s1, out);
                out.push_back({off_op, s0, s1, s0});
                return true;
            }
        }
        return false;
    }

    bool try_emit_rational(uint8_t p_reg, i64 P, i64 p, const SearchResult& sr_p,
                           i64 d, const SearchResult& sr_d,
                           i64 delta, bool sub_delta, const SearchResult& sr_del,
                           std::vector<Instr>& out) const {
        out.clear();
        if (s1 == INVALID_REG) return false;
        const i128 vl128 = static_cast<i128>(vl);
        const bool ok_a = (static_cast<i128>(p) * static_cast<i128>(P) <= vl128);
        const uint8_t off_op = sub_delta ? OP_SUB : OP_ADD;

        auto append_delta_to_s0 = [&](std::vector<Instr>& seq) -> bool {
            if (delta == 0) return true;
            if (!sr_del.found) return false;
            if (sr_del.cost == 0) {
                seq.push_back({off_op, s0, sr_del.pool_reg, s0});
                return true;
            }
            if (!ops_use_reg(sr_del.ops, s0) && sr_del.ops.back().d == s1) {
                seq.insert(seq.end(), sr_del.ops.begin(), sr_del.ops.end());
                seq.push_back({off_op, s0, s1, s0});
                return true;
            }
            return false;
        };

        auto apply_val_to_s0 = [&](std::vector<Instr>& seq, uint8_t op, i64 val,
                                   const SearchResult& sr_v) -> bool {
            if (op == OP_MUL && val == 2) {
                seq.push_back({OP_ADD, s0, s0, s0});
                return true;
            }
            if (!sr_v.found) return false;
            if (sr_v.cost == 0) {
                seq.push_back({op, s0, sr_v.pool_reg, s0});
                return true;
            }
            if (!ops_use_reg(sr_v.ops, s0) && sr_v.ops.back().d == s1) {
                seq.insert(seq.end(), sr_v.ops.begin(), sr_v.ops.end());
                seq.push_back({op, s0, s1, s0});
                return true;
            }
            return false;
        };

        {
            std::vector<Instr> seq;
            bool ok = false;
            if (sr_d.found) {
                if (sr_d.cost == 0) {
                    seq.push_back({OP_DIV, p_reg, sr_d.pool_reg, s0});
                    ok = true;
                } else {
                    seq = sr_d.ops;
                    uint8_t d_res_reg = seq.back().d;
                    seq.push_back({OP_DIV, p_reg, d_res_reg, s0});
                    ok = true;
                }
            }
            if (ok && apply_val_to_s0(seq, OP_MUL, p, sr_p) && append_delta_to_s0(seq)) {
                out = std::move(seq);
                return true;
            }
        }

        if (ok_a) {
            std::vector<Instr> seq;
            bool ok = false;
            if (p == 2) {
                seq.push_back({OP_ADD, p_reg, p_reg, s0});
                ok = true;
            } else if (sr_p.found) {
                if (sr_p.cost == 0) {
                    seq.push_back({OP_MUL, p_reg, sr_p.pool_reg, s0});
                    ok = true;
                } else {
                    seq = sr_p.ops;
                    uint8_t p_res_reg = seq.back().d;
                    seq.push_back({OP_MUL, p_reg, p_res_reg, s0});
                    ok = true;
                }
            }
            if (ok && apply_val_to_s0(seq, OP_DIV, d, sr_d) && append_delta_to_s0(seq)) {
                out = std::move(seq);
                return true;
            }
        }
        return false;
    }

    // ---------- Balanced Binary-Tree Splits ----------

    void try_balanced_tree_splits(i64 T, std::vector<Instr>& best_ops, int& best_cost) {
        if (s1 == INVALID_REG || s2 == INVALID_REG || best_cost <= 5 || T < 1000000LL) return;

        const i128 vl128 = static_cast<i128>(vl);
        const u64 r2_scale = static_cast<u64>(std::max<i64>(1000000LL, r2_table.max_val));

        struct TreePair {
            i64 A;
            i64 B;
            ShiftKind sk;
            uint8_t shift_reg;
            int score;
        };
        std::vector<TreePair> pairs;
        pairs.reserve(256);

        auto est_factor_cost = [&](i64 v) -> int {
            int c2 = fast_cost_le2(v);
            if (c2 <= 2) return c2 * 10;
            int bl = bitlen64(v);
            int sc = 24 + bl * 2;
            if (bl <= 28) sc -= 6;
            if (!r1_sorted_asc.empty() && v <= r1_max + d_max) {
                auto it = std::lower_bound(r1_sorted_asc.begin(), r1_sorted_asc.end(), v,
                                           [&](uint16_t idx, i64 target) { return r1_vals[idx] < target; });
                if (it != r1_sorted_asc.end()) {
                    i64 diff = r1_vals[*it] - v;
                    if (diff <= d_max && pool_map.find(diff) != nullptr) sc -= 12;
                    else if (diff <= 1024) sc -= 6;
                }
                if (it != r1_sorted_asc.begin()) {
                    i64 diff = v - r1_vals[*std::prev(it)];
                    if (diff <= d_max && pool_map.find(diff) != nullptr) sc -= 12;
                    else if (diff <= 1024) sc -= 6;
                }
            }
            return sc;
        };

        std::vector<i64> t_div_buf;
        std::vector<u64> t_div_tmp;
        t_div_buf.reserve(256);
        t_div_tmp.reserve(512);

        auto collect_pairs_from_pp = [&](i64 N, const PrimePowerList& pp, ShiftKind sk,
                                         uint8_t sreg, int s_ops) {
            if (N < 1000000LL || pp.empty()) return;
            if (pp.size() == 1 && pp[0].second == 1) return;

            enumerate_divisors_from_pp_into(static_cast<u64>(N), pp, t_div_buf, t_div_tmp, 192, r2_scale);
            const i64 sq = exact_isqrt(N);
            for (i64 A : t_div_buf) {
                if (A < 1000LL || A > sq) continue;
                i64 B = N / A;
                if (B < A) continue;
                int cA = fast_cost_le2(A);
                int cB = fast_cost_le2(B);
                if (cA <= 2 && cB <= 2) continue;

                int ratio_pen = (bitlen64(B) - bitlen64(A)) / 2;
                int sc = est_factor_cost(A) + est_factor_cost(B) + s_ops * 10 + ratio_pen;
                if (cA > 2 && cB > 2) sc -= 4;
                pairs.push_back({A, B, sk, sreg, sc});
            }
        };

        FactorCache& fc = get_thread_factor_cache();
        const PrimePowerList pp_T = fc.factorize(static_cast<u64>(T), 12000);
        collect_pairs_from_pp(T, pp_T, SHIFT_NONE, 0, 0);

        if (!sorted_small_d_slots.empty()) {
            const size_t nd = std::min<size_t>(sorted_small_d_slots.size(), 8);
            for (size_t di = 0; di < nd; ++di) {
                uint8_t dsl = sorted_small_d_slots[di];
                i64 d = pvals[dsl];
                i128 td = static_cast<i128>(T) * static_cast<i128>(d);
                if (td > vl128) break;
                PrimePowerList pp_td = FactorCache::merge_with_small_d(pp_T, static_cast<u64>(d));
                collect_pairs_from_pp(static_cast<i64>(td), pp_td, SHIFT_DIV_V, pregs[dsl], 1);
            }
        }

        std::vector<uint8_t> shift_slots;
        select_shift_slots(20, shift_slots);
        for (size_t si = 0; si < shift_slots.size(); ++si) {
            uint8_t rsl = shift_slots[si];
            const i64 r = pvals[rsl];
            const uint8_t rreg = pregs[rsl];
            const int eff_rcap = (si < 10) ? 10000 : 8000;
            if (T > r + 1000000LL) {
                const i64 tm = T - r;
                const PrimePowerList& ppm = fc.factorize(static_cast<u64>(tm), eff_rcap);
                collect_pairs_from_pp(tm, ppm, SHIFT_PLUS_V, rreg, 1);
            }
            if (static_cast<i128>(T) + static_cast<i128>(r) <= vl128) {
                const i64 tp = T + r;
                const PrimePowerList& ppp = fc.factorize(static_cast<u64>(tp), eff_rcap);
                collect_pairs_from_pp(tp, ppp, SHIFT_MINUS_V, rreg, 1);
            }
        }

        if (pairs.empty()) return;

        std::sort(pairs.begin(), pairs.end(), [](const TreePair& a, const TreePair& b) {
            if (a.score != b.score) return a.score < b.score;
            return a.A > b.A;
        });

        const size_t rerank_n = std::min<size_t>(pairs.size(), 96);
        for (size_t i = 0; i < rerank_n; ++i) {
            bool hitA = (fast_cost_le2(pairs[i].A) <= 2) || check_r3_v2c(pairs[i].A).found;
            bool hitB = (fast_cost_le2(pairs[i].B) <= 2) || check_r3_v2c(pairs[i].B).found;
            if (hitA) pairs[i].score -= 28;
            if (hitB) pairs[i].score -= 28;
        }
        std::sort(pairs.begin(), pairs.begin() + static_cast<ptrdiff_t>(rerank_n),
                  [](const TreePair& a, const TreePair& b) {
                      if (a.score != b.score) return a.score < b.score;
                      return a.A > b.A;
                  });

        const int sub_bw = std::min(beam_w, 120);
        int evaluated = 0;
        std::vector<std::pair<i64, i64>> seen_ab;
        seen_ab.reserve(8);

        for (const auto& tp : pairs) {
            if (evaluated >= 5 || best_cost <= 5) break;
            bool dup = false;
            for (const auto& ab : seen_ab) {
                if (ab.first == tp.A && ab.second == tp.B) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            seen_ab.push_back({tp.A, tp.B});
            ++evaluated;

            const int shift_ops = (tp.sk == SHIFT_NONE) ? 0 : 1;
            const int overhead = 1 + shift_ops;
            int bud_A = std::min(max_cost, best_cost - overhead - 1);
            if (bud_A < 0) continue;

            SearchResult sr_A = search_into(tp.A, bud_A, s0, s1, s2, sub_bw, false, true, true, true);
            if (!sr_A.found || sr_A.cost + overhead >= best_cost) continue;

            int bud_B = std::min(max_cost, best_cost - overhead - sr_A.cost - 1);
            if (bud_B < 0) continue;

            SearchResult sr_B =
                search_into(tp.B, bud_B, s1, s2, INVALID_REG, sub_bw, false, true, true, true);
            if (!sr_B.found || sr_A.cost + sr_B.cost + overhead >= best_cost) continue;

            std::vector<Instr> seq;
            seq.reserve(static_cast<size_t>(sr_A.cost + sr_B.cost + overhead));
            uint8_t reg_A = s0;
            if (sr_A.cost == 0) reg_A = sr_A.pool_reg;
            else seq.insert(seq.end(), sr_A.ops.begin(), sr_A.ops.end());
            uint8_t reg_B = s1;
            if (sr_B.cost == 0) reg_B = sr_B.pool_reg;
            else {
                if (reg_A == s0 && ops_use_reg(sr_B.ops, s0)) continue;
                seq.insert(seq.end(), sr_B.ops.begin(), sr_B.ops.end());
            }
            seq.push_back({OP_MUL, reg_A, reg_B, s0});
            emit_shift(tp.sk, tp.shift_reg, s0, seq);

            if (static_cast<int>(seq.size()) < best_cost && validate_candidate_ops(seq, T)) {
                best_cost = static_cast<int>(seq.size());
                best_ops = std::move(seq);
            }
        }
    }

    // ---------- UPGRADE 1: 3-Operand Linear & Rational Pool Relations ----------

    void emit_linear_term(const LinearTerm& t, uint8_t dst, std::vector<Instr>& out) const {
        switch (t.kind) {
            case LIN_DIRECT:
                return;
            case LIN_DOUBLE:
                out.push_back({OP_ADD, t.p_reg, t.p_reg, dst});
                return;
            case LIN_MUL_V:
                out.push_back({OP_MUL, t.p_reg, t.reg_a, dst});
                return;
            case LIN_3P:
                out.push_back({OP_ADD, t.p_reg, t.p_reg, dst});
                out.push_back({OP_ADD, dst, t.p_reg, dst});
                return;
            case LIN_4P:
                out.push_back({OP_ADD, t.p_reg, t.p_reg, dst});
                out.push_back({OP_ADD, dst, dst, dst});
                return;
            case LIN_MUL_R1:
                emit_r1(t.r1_idx, dst, out);
                out.push_back({OP_MUL, dst, t.p_reg, dst});
                return;
            case LIN_CHAIN_MUL:
                if (t.reg_a == INVALID_REG) out.push_back({OP_ADD, t.p_reg, t.p_reg, dst});
                else out.push_back({OP_MUL, t.p_reg, t.reg_a, dst});
                if (t.reg_b == INVALID_REG) out.push_back({OP_ADD, dst, dst, dst});
                else out.push_back({OP_MUL, dst, t.reg_b, dst});
                return;
            case LIN_CHAIN_ADD:
                out.push_back({OP_MUL, t.p_reg, t.reg_a, dst});
                out.push_back({OP_ADD, dst, t.p_reg, dst});
                return;
            case LIN_CHAIN_SUB:
                out.push_back({OP_MUL, t.p_reg, t.reg_a, dst});
                out.push_back({OP_SUB, dst, t.p_reg, dst});
                return;
            case LIN_5P:
                out.push_back({OP_ADD, t.p_reg, t.p_reg, dst});
                out.push_back({OP_ADD, dst, dst, dst});
                out.push_back({OP_ADD, dst, t.p_reg, dst});
                return;
            case LIN_6P:
                out.push_back({OP_ADD, t.p_reg, t.p_reg, dst});
                out.push_back({OP_ADD, dst, t.p_reg, dst});
                out.push_back({OP_ADD, dst, dst, dst});
                return;
            case LIN_8P:
                out.push_back({OP_ADD, t.p_reg, t.p_reg, dst});
                out.push_back({OP_ADD, dst, dst, dst});
                out.push_back({OP_ADD, dst, dst, dst});
                return;
            case LIN_MUL_R2:
                emit_r2_packed(t.r2_rec, dst, out);
                out.push_back({OP_MUL, dst, t.p_reg, dst});
                return;
            default:
                return;
        }
    }

    void ensure_linear_terms_built() {
        if (lin_built_epoch == snapshot_epoch) return;
        lin_built_epoch = snapshot_epoch;
        lin_terms.clear();

        const size_t K = pvals.size();
        if (K == 0) return;
        const i128 vl128 = static_cast<i128>(vl);

        // Precompute cheap recipes for small integer coefficients a in [2..16].
        struct CoeffPlan {
            uint8_t cost = 255;
            uint8_t kind = LIN_DIRECT;
            uint8_t reg_a = INVALID_REG;
            uint8_t reg_b = INVALID_REG;
            uint16_t r1_idx = 0;
            uint32_t r2_rec = 0;
            i64 max_inter_mult = 1;  // largest intermediate multiplier needed (e.g. c1 for c1-1)
        };
        CoeffPlan plans[17];
        for (int a = 2; a <= 16; ++a) {
            CoeffPlan& pl = plans[a];
            pl.max_inter_mult = a;
            if (const uint8_t* pr = pool_map.find(a)) {
                pl = {1, LIN_MUL_V, *pr, INVALID_REG, 0, 0, a};
                continue;
            }
            if (a == 2) {
                pl = {1, LIN_DOUBLE, INVALID_REG, INVALID_REG, 0, 0, 2};
                continue;
            }
            // Cost-2 plans
            if (a == 3) {
                pl = {2, LIN_3P, INVALID_REG, INVALID_REG, 0, 0, 3};
                continue;
            }
            if (a == 4) {
                pl = {2, LIN_4P, INVALID_REG, INVALID_REG, 0, 0, 4};
                continue;
            }
            if (const uint16_t* r1p = r1_find_fast(a)) {
                pl = {2, LIN_MUL_R1, INVALID_REG, INVALID_REG, *r1p, 0, a};
                continue;
            }
            bool got_c2 = false;
            // c1 * c2 where c1, c2 are 2 or in V
            for (int c1 = 2; c1 * c1 <= a && !got_c2; ++c1) {
                if ((a % c1) != 0) continue;
                int c2 = a / c1;
                const uint8_t* p1 = pool_map.find(c1);
                const uint8_t* p2 = pool_map.find(c2);
                if ((c1 == 2 || p1) && (c2 == 2 || p2)) {
                    pl = {2, LIN_CHAIN_MUL, (p1 ? *p1 : INVALID_REG), (p2 ? *p2 : INVALID_REG), 0, 0, a};
                    got_c2 = true;
                }
            }
            if (!got_c2) {
                if (const uint8_t* p1 = pool_map.find(a - 1)) {
                    pl = {2, LIN_CHAIN_ADD, *p1, INVALID_REG, 0, 0, a};
                    got_c2 = true;
                }
            }
            if (!got_c2) {
                if (const uint8_t* p1 = pool_map.find(a + 1)) {
                    pl = {2, LIN_CHAIN_SUB, *p1, INVALID_REG, 0, 0, a + 1};
                    got_c2 = true;
                }
            }
            if (got_c2) continue;

            // Cost-3 plans for priority small coefficients
            if (a == 5) {
                pl = {3, LIN_5P, INVALID_REG, INVALID_REG, 0, 0, 5};
            } else if (a == 6) {
                pl = {3, LIN_6P, INVALID_REG, INVALID_REG, 0, 0, 6};
            } else if (a == 8) {
                pl = {3, LIN_8P, INVALID_REG, INVALID_REG, 0, 0, 8};
            } else {
                uint32_t rec = 0;
                if (r2_table.find(a, rec)) {
                    pl = {3, LIN_MUL_R2, INVALID_REG, INVALID_REG, 0, rec, a};
                }
            }
        }

        static constexpr int PRIO_COEFFS[12] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16};
        static constexpr int EXTRA_COEFFS[3] = {11, 13, 14};

        std::vector<LinearTerm> raw;
        raw.reserve(K * 16 + 64);

        for (size_t sl = 0; sl < K; ++sl) {
            const i64 P = pvals[sl];
            const uint8_t preg = pregs[sl];
            raw.push_back({P, preg, 1, 0, LIN_DIRECT, INVALID_REG, INVALID_REG, 0, 0});

            for (int a : PRIO_COEFFS) {
                const CoeffPlan& pl = plans[a];
                if (pl.cost > 3) continue;
                if (static_cast<i128>(pl.max_inter_mult) * static_cast<i128>(P) > vl128) continue;
                i128 val128 = static_cast<i128>(a) * static_cast<i128>(P);
                if (val128 < 1 || val128 > vl128) continue;
                raw.push_back({static_cast<i64>(val128), preg, static_cast<uint8_t>(a), pl.cost,
                               pl.kind, pl.reg_a, pl.reg_b, pl.r1_idx, pl.r2_rec});
            }
            for (int a : EXTRA_COEFFS) {
                const CoeffPlan& pl = plans[a];
                if (pl.cost > 2) continue;
                if (static_cast<i128>(pl.max_inter_mult) * static_cast<i128>(P) > vl128) continue;
                i128 val128 = static_cast<i128>(a) * static_cast<i128>(P);
                if (val128 < 1 || val128 > vl128) continue;
                raw.push_back({static_cast<i64>(val128), preg, static_cast<uint8_t>(a), pl.cost,
                               pl.kind, pl.reg_a, pl.reg_b, pl.r1_idx, pl.r2_rec});
            }
            for (uint8_t ssl : sorted_small_d_slots) {
                const i64 a = pvals[ssl];
                if (a <= 16 || a > 64) continue;
                i128 val128 = static_cast<i128>(a) * static_cast<i128>(P);
                if (val128 > vl128) break;
                raw.push_back({static_cast<i64>(val128), preg, static_cast<uint8_t>(a), 1,
                               LIN_MUL_V, pregs[ssl], INVALID_REG, 0, 0});
            }
        }

        std::sort(raw.begin(), raw.end(), [](const LinearTerm& x, const LinearTerm& y) {
            if (x.val != y.val) return x.val < y.val;
            if (x.cost != y.cost) return x.cost < y.cost;
            if (x.coeff != y.coeff) return x.coeff < y.coeff;
            return x.p_reg < y.p_reg;
        });

        lin_terms.reserve(std::min<size_t>(raw.size(), 768));
        for (const auto& t : raw) {
            if (!lin_terms.empty() && lin_terms.back().val == t.val) continue;
            lin_terms.push_back(t);
        }

        if (lin_terms.size() > 768) {
            std::vector<LinearTerm> kept;
            kept.reserve(768);
            for (const auto& t : lin_terms) {
                if (t.cost <= 1) kept.push_back(t);
            }
            for (const auto& t : lin_terms) {
                if (kept.size() >= 768) break;
                if (t.cost == 2 && t.coeff <= 16) kept.push_back(t);
            }
            for (const auto& t : lin_terms) {
                if (kept.size() >= 768) break;
                if (t.cost > 2 || (t.cost == 2 && t.coeff > 16)) kept.push_back(t);
            }
            std::sort(kept.begin(), kept.end(), [](const LinearTerm& x, const LinearTerm& y) {
                return x.val < y.val;
            });
            lin_terms = std::move(kept);
        }
    }

    void try_3op_linear_rational_relations(i64 T, bool full_deep, std::vector<Instr>& best_ops,
                                           int& best_cost) {
        if (!enable_linear3 || best_cost <= 2 || s0 == INVALID_REG || T < 2) return;
        ensure_linear_terms_built();
        const size_t N = lin_terms.size();
        if (N < 2) return;

        const i128 vl128 = static_cast<i128>(vl);
        const i128 t128 = static_cast<i128>(T);

        auto emit_combine_ab = [&](const LinearTerm& A, const LinearTerm& B, bool is_sub,
                                   std::vector<Instr>& seq) -> bool {
            if (A.cost > 0 && B.cost > 0 && s1 == INVALID_REG) return false;
            const uint8_t op = is_sub ? OP_SUB : OP_ADD;
            if (A.cost == 0 && B.cost == 0) {
                seq.push_back({op, A.p_reg, B.p_reg, s0});
            } else if (A.cost > 0 && B.cost == 0) {
                emit_linear_term(A, s0, seq);
                seq.push_back({op, s0, B.p_reg, s0});
            } else if (A.cost == 0 && B.cost > 0) {
                emit_linear_term(B, s0, seq);
                seq.push_back({op, A.p_reg, s0, s0});
            } else {
                emit_linear_term(A, s0, seq);
                emit_linear_term(B, s1, seq);
                seq.push_back({op, s0, s1, s0});
            }
            return true;
        };

        auto emit_delta_on_s0 = [&](i64 delta, bool sub_d, int dc, std::vector<Instr>& seq) -> bool {
            if (delta == 0) return true;
            const uint8_t op = sub_d ? OP_SUB : OP_ADD;
            if (dc == 0) {
                const uint8_t* pr = pool_map.find(delta);
                if (!pr) return false;
                seq.push_back({op, s0, *pr, s0});
                return true;
            }
            if (s1 == INVALID_REG) return false;
            if (dc == 1) {
                const uint16_t* r1p = r1_find_fast(delta);
                if (!r1p) return false;
                emit_r1(*r1p, s1, seq);
                seq.push_back({op, s0, s1, s0});
                return true;
            }
            if (dc == 2) {
                uint32_t rec = 0;
                if (!r2_table.find(delta, rec)) return false;
                emit_r2_packed(rec, s1, seq);
                seq.push_back({op, s0, s1, s0});
                return true;
            }
            return false;
        };

        auto emit_div_on_s0 = [&](i64 d, int div_c, std::vector<Instr>& seq) -> bool {
            if (d <= 1) return true;
            if (div_c == 0) {
                const uint8_t* pr = pool_map.find(d);
                if (!pr) return false;
                seq.push_back({OP_DIV, s0, *pr, s0});
                return true;
            }
            if (s1 == INVALID_REG) return false;
            if (div_c == 1) {
                const uint16_t* r1p = r1_find_fast(d);
                if (!r1p) return false;
                emit_r1(*r1p, s1, seq);
                seq.push_back({OP_DIV, s0, s1, s0});
                return true;
            }
            if (div_c == 2) {
                uint32_t rec = 0;
                if (!r2_table.find(d, rec)) return false;
                emit_r2_packed(rec, s1, seq);
                seq.push_back({OP_DIV, s0, s1, s0});
                return true;
            }
            if (div_c == 3 && s2 != INVALID_REG) {
                R3Hit h = check_r3(d, true);
                if (!h.found) return false;
                emit_r3(h, s1, s2, seq);
                seq.push_back({OP_DIV, s0, s1, s0});
                return true;
            }
            return false;
        };

        auto check_pair_T = [&](const LinearTerm& A, const LinearTerm& B, bool is_sub) {
            if (A.p_reg == B.p_reg) return;
            if (A.coeff > 1 && B.coeff > 1 && fast_gcd(A.coeff, B.coeff) != 1) return;
            const int base_ops = static_cast<int>(A.cost) + static_cast<int>(B.cost) + 1;
            if (base_ops >= best_cost) return;
            if (A.cost > 0 && B.cost > 0 && s1 == INVALID_REG) return;

            i128 v128 = 0;
            if (!is_sub) {
                v128 = static_cast<i128>(A.val) + static_cast<i128>(B.val);
            } else {
                if (A.val <= B.val) return;
                v128 = static_cast<i128>(A.val) - static_cast<i128>(B.val);
            }
            if (v128 < 1) return;

            if (v128 == t128) {
                std::vector<Instr> seq;
                seq.reserve(static_cast<size_t>(base_ops));
                if (emit_combine_ab(A, B, is_sub, seq) &&
                    static_cast<int>(seq.size()) < best_cost &&
                    validate_candidate_ops(seq, T)) {
                    best_cost = static_cast<int>(seq.size());
                    best_ops = std::move(seq);
                }
                return;
            }

            const bool sub_d = (v128 > t128);
            const i128 diff128 = sub_d ? (v128 - t128) : (t128 - v128);
            if (diff128 <= 0 || diff128 > vl128) return;
            const i64 delta = static_cast<i64>(diff128);

            if (v128 <= vl128) {
                int dc = fast_cost_le2(delta);
                if (dc <= 2 && base_ops + dc + 1 < best_cost) {
                    std::vector<Instr> seq;
                    seq.reserve(static_cast<size_t>(base_ops + dc + 1));
                    if (emit_combine_ab(A, B, is_sub, seq) &&
                        emit_delta_on_s0(delta, sub_d, dc, seq) &&
                        static_cast<int>(seq.size()) < best_cost &&
                        validate_candidate_ops(seq, T)) {
                        best_cost = static_cast<int>(seq.size());
                        best_ops = std::move(seq);
                    }
                }
            } else if (!is_sub && sub_d && delta <= d_max && base_ops + 1 < best_cost) {
                // Handle A + B > vl by reordering (A - delta) + B == T when delta in V
                if (const uint8_t* pr = pool_map.find(delta)) {
                    if (A.val > delta && s1 != INVALID_REG) {
                        std::vector<Instr> seq;
                        seq.reserve(static_cast<size_t>(base_ops + 1));
                        if (A.cost == 0) {
                            seq.push_back({OP_SUB, A.p_reg, *pr, s0});
                        } else {
                            emit_linear_term(A, s0, seq);
                            seq.push_back({OP_SUB, s0, *pr, s0});
                        }
                        if (B.cost == 0) {
                            seq.push_back({OP_ADD, s0, B.p_reg, s0});
                        } else {
                            emit_linear_term(B, s1, seq);
                            seq.push_back({OP_ADD, s0, s1, s0});
                        }
                        if (static_cast<int>(seq.size()) < best_cost &&
                            validate_candidate_ops(seq, T)) {
                            best_cost = static_cast<int>(seq.size());
                            best_ops = std::move(seq);
                        }
                    }
                }
            }
        };

        auto check_pair_div = [&](const LinearTerm& A, const LinearTerm& B, bool is_sub, i64 goal,
                                  i64 d, int div_c) {
            if (A.p_reg == B.p_reg) return;
            if (A.coeff > 1 && B.coeff > 1 && fast_gcd(A.coeff, B.coeff) != 1) return;
            const int base_ops = static_cast<int>(A.cost) + static_cast<int>(B.cost) + 1 + div_c + 1;
            if (base_ops >= best_cost) return;
            if ((A.cost > 0 && B.cost > 0 && s1 == INVALID_REG) || (div_c > 0 && s1 == INVALID_REG)) {
                return;
            }

            i128 v128 = 0;
            if (!is_sub) {
                v128 = static_cast<i128>(A.val) + static_cast<i128>(B.val);
            } else {
                if (A.val <= B.val) return;
                v128 = static_cast<i128>(A.val) - static_cast<i128>(B.val);
            }
            if (v128 < 1 || v128 > vl128) return;
            const i64 v = static_cast<i64>(v128);

            if (v == goal) {
                std::vector<Instr> seq;
                seq.reserve(static_cast<size_t>(base_ops));
                if (emit_combine_ab(A, B, is_sub, seq) && emit_div_on_s0(d, div_c, seq) &&
                    static_cast<int>(seq.size()) < best_cost &&
                    validate_candidate_ops(seq, T)) {
                    best_cost = static_cast<int>(seq.size());
                    best_ops = std::move(seq);
                }
                return;
            }
            if (base_ops + 1 < best_cost) {
                bool sub_r = (v > goal);
                i64 rem = sub_r ? (v - goal) : (goal - v);
                if (rem > 0 && rem <= d_max) {
                    if (const uint8_t* pr = pool_map.find(rem)) {
                        std::vector<Instr> seq;
                        seq.reserve(static_cast<size_t>(base_ops + 1));
                        if (emit_combine_ab(A, B, is_sub, seq)) {
                            seq.push_back({sub_r ? OP_SUB : OP_ADD, s0, *pr, s0});
                            if (emit_div_on_s0(d, div_c, seq) &&
                                static_cast<int>(seq.size()) < best_cost &&
                                validate_candidate_ops(seq, T)) {
                                best_cost = static_cast<int>(seq.size());
                                best_ops = std::move(seq);
                            }
                        }
                    }
                }
            }
        };

        // 1) Two-pointer scan for L[i] + L[j] ~= T and L[i] - L[j] ~= T (checking V/R1/R2 residuals)
        {
            size_t j = N - 1;
            for (size_t i = 0; i < N && best_cost > 2; ++i) {
                if (i >= j) break;
                const i64 li = lin_terms[i].val;
                while (j > i + 1 && static_cast<i128>(li) + lin_terms[j].val > t128) --j;
                const size_t lo_k = (j > i + 4) ? (j - 4) : (i + 1);
                const size_t hi_k = std::min(N - 1, j + 4);
                for (size_t k = lo_k; k <= hi_k; ++k) {
                    check_pair_T(lin_terms[i], lin_terms[k], false);
                }
            }

            size_t j_sub = 0;
            for (size_t i = 0; i < N && best_cost > 2; ++i) {
                const i64 li = lin_terms[i].val;
                if (li <= T) continue;
                while (j_sub + 1 < i && li - lin_terms[j_sub].val > T) ++j_sub;
                const size_t lo_k = (j_sub >= 4) ? (j_sub - 4) : 0;
                const size_t hi_k = std::min(i - 1, j_sub + 4);
                for (size_t k = lo_k; k <= hi_k; ++k) {
                    check_pair_T(lin_terms[i], lin_terms[k], true);
                }
            }
        }

        // 2) Exact V-shifted scan for L[i] +- L[j] == T +- v (catches large delta in V!)
        if (full_deep && best_cost > 3) {
            for (uint8_t sl : sorted_all_slots) {
                if (best_cost <= 3) break;
                const i64 v = pvals[sl];
                const uint8_t vreg = pregs[sl];
                i64 goals[2] = {0, 0};
                bool sub_ds[2] = {false, true};
                int ng = 0;
                if (T > v) {
                    goals[ng] = T - v;
                    sub_ds[ng] = false;
                    ++ng;
                }
                if (t128 + static_cast<i128>(v) <= vl128) {
                    goals[ng] = T + v;
                    sub_ds[ng] = true;
                    ++ng;
                }
                for (int gi = 0; gi < ng && best_cost > 3; ++gi) {
                    const i64 g = goals[gi];
                    const bool sd = sub_ds[gi];
                    // Sum == g
                    size_t i = 0, j = N - 1;
                    while (i < j) {
                        i128 s = static_cast<i128>(lin_terms[i].val) + lin_terms[j].val;
                        if (s == static_cast<i128>(g)) {
                            const auto& A = lin_terms[i];
                            const auto& B = lin_terms[j];
                            int tot = static_cast<int>(A.cost) + static_cast<int>(B.cost) + 2;
                            if (A.p_reg != B.p_reg && tot < best_cost &&
                                (A.coeff == 1 || B.coeff == 1 || fast_gcd(A.coeff, B.coeff) == 1)) {
                                std::vector<Instr> seq;
                                seq.reserve(static_cast<size_t>(tot));
                                if (emit_combine_ab(A, B, false, seq)) {
                                    seq.push_back({sd ? OP_SUB : OP_ADD, s0, vreg, s0});
                                    if (static_cast<int>(seq.size()) < best_cost &&
                                        validate_candidate_ops(seq, T)) {
                                        best_cost = static_cast<int>(seq.size());
                                        best_ops = std::move(seq);
                                    }
                                }
                            }
                            ++i;
                            --j;
                        } else if (s < static_cast<i128>(g)) {
                            ++i;
                        } else {
                            --j;
                        }
                    }
                    // Diff == g
                    size_t jb = 0;
                    for (size_t ia = 1; ia < N; ++ia) {
                        const i64 la = lin_terms[ia].val;
                        if (la <= g) continue;
                        const i64 want = la - g;
                        while (jb < ia && lin_terms[jb].val < want) ++jb;
                        if (jb < ia && lin_terms[jb].val == want) {
                            const auto& A = lin_terms[ia];
                            const auto& B = lin_terms[jb];
                            int tot = static_cast<int>(A.cost) + static_cast<int>(B.cost) + 2;
                            if (A.p_reg != B.p_reg && tot < best_cost &&
                                (A.coeff == 1 || B.coeff == 1 || fast_gcd(A.coeff, B.coeff) == 1)) {
                                std::vector<Instr> seq;
                                seq.reserve(static_cast<size_t>(tot));
                                if (emit_combine_ab(A, B, true, seq)) {
                                    seq.push_back({sd ? OP_SUB : OP_ADD, s0, vreg, s0});
                                    if (static_cast<int>(seq.size()) < best_cost &&
                                        validate_candidate_ops(seq, T)) {
                                        best_cost = static_cast<int>(seq.size());
                                        best_ops = std::move(seq);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3) Exact-division rational scan: L[i] +- L[j] ~= T * d (2 <= d <= 16, T * d <= vl)
        if (best_cost > 3) {
            for (int d = 2; d <= 16 && best_cost > 3; ++d) {
                i128 g128 = t128 * static_cast<i128>(d);
                if (g128 > vl128) break;
                int dc = fast_cost_le2(d);
                if (dc > 2) {
                    if (s1 != INVALID_REG && s2 != INVALID_REG && check_r3(d, true).found) dc = 3;
                    else continue;
                }
                if (dc + 2 >= best_cost) continue;
                const i64 goal = static_cast<i64>(g128);

                size_t j = N - 1;
                for (size_t i = 0; i < N && best_cost > 3; ++i) {
                    if (i >= j) break;
                    const i64 li = lin_terms[i].val;
                    while (j > i + 1 && static_cast<i128>(li) + lin_terms[j].val > g128) --j;
                    const size_t lo_k = (j > i + 1) ? (j - 1) : (i + 1);
                    const size_t hi_k = std::min(N - 1, j + 1);
                    for (size_t k = lo_k; k <= hi_k; ++k) {
                        check_pair_div(lin_terms[i], lin_terms[k], false, goal, d, dc);
                    }
                }

                size_t j_sub = 0;
                for (size_t i = 0; i < N && best_cost > 3; ++i) {
                    const i64 li = lin_terms[i].val;
                    if (li <= goal) continue;
                    while (j_sub + 1 < i && li - lin_terms[j_sub].val > goal) ++j_sub;
                    const size_t lo_k = (j_sub >= 1) ? (j_sub - 1) : 0;
                    const size_t hi_k = std::min(i - 1, j_sub + 1);
                    for (size_t k = lo_k; k <= hi_k; ++k) {
                        check_pair_div(lin_terms[i], lin_terms[k], true, goal, d, dc);
                    }
                }
            }
        }
    }

    // ---------- UPGRADE 2: Compact Scale-Filtered Q2 = R1 op R1 Balanced-Tree MITM ----------

    static std::vector<std::pair<i64, i64>> merge_bands(std::vector<std::pair<i64, i64>> bands) {
        if (bands.empty()) return bands;
        std::sort(bands.begin(), bands.end());
        std::vector<std::pair<i64, i64>> out;
        out.reserve(bands.size());
        for (const auto& b : bands) {
            if (b.first > b.second) continue;
            if (!out.empty() && b.first <= out.back().second + 1) {
                if (b.second > out.back().second) out.back().second = b.second;
            } else {
                out.push_back(b);
            }
        }
        return out;
    }

    std::vector<std::pair<i64, i64>> target_q2_bands(i64 T) const {
        std::vector<std::pair<i64, i64>> bands;
        bands.reserve(2);
        const i128 vl128 = static_cast<i128>(vl);
        i64 add_lo = std::max<i64>(1, T / 256);
        i64 add_hi = static_cast<i64>(std::min<i128>(vl128, static_cast<i128>(T) * 2));
        if (add_lo <= add_hi) bands.push_back({add_lo, add_hi});

        i64 sq = exact_isqrt(T);
        i64 mul_lo = std::max<i64>(2, sq / 32);
        i64 mul_hi = static_cast<i64>(std::min<i128>(vl128, static_cast<i128>(sq) * 32));
        if (mul_lo <= mul_hi) bands.push_back({mul_lo, mul_hi});
        return merge_bands(std::move(bands));
    }

    void prepare_q2_for_bands(const std::vector<std::pair<i64, i64>>& req_bands) {
        if (req_bands.empty() || r1_sorted_asc.empty()) return;
        if (q2_table.bands_covered(snapshot_epoch, req_bands)) return;

        q2_table.ensure_init();
        std::vector<std::pair<i64, i64>> merged = merge_bands(req_bands);
        if (merged.empty()) return;

        auto& out = q2_table.q2_vals;
        out.clear();
        q2_table.r2_band_built = false;
        q2_table.r2_band.clear();

        const size_t nr1 = r1_sorted_asc.size();
        std::vector<i64> r1s(nr1);
        for (size_t i = 0; i < nr1; ++i) r1s[i] = r1_vals[r1_sorted_asc[i]];

        // Always include all R1 values first.
        for (i64 v : r1s) {
            if (out.size() < Q2_MAX_ENTRIES) out.push_back(static_cast<u64>(v));
        }

        const i128 vl128 = static_cast<i128>(vl);
        const size_t nb = merged.size();
        for (size_t bi = 0; bi < nb && out.size() < Q2_MAX_ENTRIES; ++bi) {
            const i64 lo = std::max<i64>(1, merged[bi].first);
            const i64 hi = std::min<i64>(vl, merged[bi].second);
            if (lo > hi) continue;

            const size_t rem_total = Q2_MAX_ENTRIES - out.size();
            const size_t rem_bands = nb - bi;
            const size_t band_cap = rem_total / rem_bands;
            const size_t band_end = out.size() + band_cap;

            // 1) a * b in [lo, hi] (up to 45% of band_cap, rollover unused)
            const size_t mul_end = out.size() + (band_cap * 45) / 100;
            for (size_t i = 0; i < nr1 && out.size() < mul_end; ++i) {
                const i64 a = r1s[i];
                if (a < 2) continue;
                if (static_cast<i128>(a) * static_cast<i128>(a) > static_cast<i128>(hi)) break;
                const i64 lo_b = std::max(a, (lo + a - 1) / a);
                const i64 hi_b = hi / a;
                if (lo_b > hi_b) continue;
                auto it = std::lower_bound(r1s.begin() + static_cast<ptrdiff_t>(i), r1s.end(), lo_b);
                for (; it != r1s.end() && *it <= hi_b && out.size() < mul_end; ++it) {
                    i128 prod = static_cast<i128>(a) * static_cast<i128>(*it);
                    if (prod >= 1 && prod <= vl128) out.push_back(static_cast<u64>(prod));
                }
            }

            // 2) a + b in [lo, hi] (up to 55% of remaining band_cap, rollover unused)
            const size_t add_rem = (band_end > out.size()) ? (band_end - out.size()) : 0;
            const size_t add_end = out.size() + (add_rem * 55) / 100;
            if (nr1 > 0 && static_cast<i128>(r1s.back()) * 2 >= static_cast<i128>(lo)) {
                for (size_t i = 0; i < nr1 && out.size() < add_end; ++i) {
                    const i64 a = r1s[i];
                    if (static_cast<i128>(a) + static_cast<i128>(a) > static_cast<i128>(hi)) break;
                    const i64 lo_b = (lo > a) ? std::max(a, lo - a) : a;
                    const i64 hi_b = hi - a;
                    if (lo_b > hi_b) continue;
                    auto it = std::lower_bound(r1s.begin() + static_cast<ptrdiff_t>(i), r1s.end(), lo_b);
                    for (; it != r1s.end() && *it <= hi_b && out.size() < add_end; ++it) {
                        i128 sum = static_cast<i128>(a) + static_cast<i128>(*it);
                        if (sum >= 1 && sum <= vl128) out.push_back(static_cast<u64>(sum));
                    }
                }
            }

            // 3) b - a in [lo, hi] (remaining band_cap)
            size_t j_lo = 0;
            for (size_t i = 0; i < nr1 && out.size() < band_end; ++i) {
                const i64 a = r1s[i];
                const i128 want_lo = static_cast<i128>(a) + static_cast<i128>(lo);
                const i128 want_hi = static_cast<i128>(a) + static_cast<i128>(hi);
                while (j_lo < nr1 && static_cast<i128>(r1s[j_lo]) < want_lo) ++j_lo;
                if (j_lo >= nr1) break;
                for (size_t j = j_lo; j < nr1 && static_cast<i128>(r1s[j]) <= want_hi &&
                                      out.size() < band_end;
                     ++j) {
                    const i64 diff = r1s[j] - a;
                    if (diff >= 1 && diff <= vl) out.push_back(static_cast<u64>(diff));
                }
            }
        }

        q2_table.radix_sort_16_inplace(out);
        out.erase(std::unique(out.begin(), out.end()), out.end());
        q2_table.built_snapshot_epoch = snapshot_epoch;
        q2_table.covered_bands = std::move(merged);
    }

    void prepare_q2_for_targets(const std::vector<i64>& targets) {
        if (!enable_q2 || r1_sorted_asc.empty()) return;
        std::vector<std::pair<i64, i64>> all_bands;
        for (i64 t : targets) {
            if (t >= Q2_TARGET_MIN) {
                auto tb = target_q2_bands(t);
                all_bands.insert(all_bands.end(), tb.begin(), tb.end());
            }
        }
        if (all_bands.empty()) return;
        auto merged = merge_bands(std::move(all_bands));
        if (merged.size() <= 6) {
            prepare_q2_for_bands(merged);
        }
    }

    void ensure_q2_r2_band(i64 T) {
        if (q2_table.r2_band_built && q2_table.r2_band_max_t >= T) return;
        auto& r2b = q2_table.r2_band;
        r2b.clear();
        if (r2_table.count == 0) {
            q2_table.r2_band_built = true;
            q2_table.r2_band_max_t = T;
            return;
        }
        const i64 max_need =
            static_cast<i64>(std::min<i128>(static_cast<i128>(vl), static_cast<i128>(T) * 2));
        const int bl_max = std::min(63, bitlen64(max_need));
        const int bl_t = std::min(63, bitlen64(T));
        const int bl_sq = std::min(63, bitlen64(exact_isqrt(T)));

        if (r2_table.count <= Q2_R2_BAND_CAP) {
            for (int b = 2; b <= bl_max; ++b) {
                for (i64 v : r2_table.bl_vals[b]) {
                    if (v >= 1 && v <= max_need && r2b.size() < Q2_R2_BAND_CAP) {
                        r2b.push_back(static_cast<u64>(v));
                    }
                }
            }
        } else {
            // Prioritize buckets around bl_t, bl_sq, and small values (2..22), then stride rest.
            bool picked[65] = {};
            std::vector<int> prio_bs;
            auto add_b = [&](int b) {
                if (b >= 2 && b <= bl_max && !picked[b]) {
                    picked[b] = true;
                    prio_bs.push_back(b);
                }
            };
            for (int d = 0; d <= 6; ++d) {
                add_b(bl_sq - d);
                add_b(bl_sq + d);
                add_b(bl_t - d);
                add_b(bl_t + d);
            }
            for (int b = 2; b <= std::min(22, bl_max); ++b) add_b(b);

            for (int b : prio_bs) {
                const auto& bv = r2_table.bl_vals[b];
                if (bv.empty() || r2b.size() >= Q2_R2_BAND_CAP) continue;
                const size_t rem = Q2_R2_BAND_CAP - r2b.size();
                const size_t stride = (bv.size() > rem) ? ((bv.size() + rem - 1) / rem) : 1;
                for (size_t i = 0; i < bv.size() && r2b.size() < Q2_R2_BAND_CAP; i += stride) {
                    if (bv[i] >= 1 && bv[i] <= max_need) r2b.push_back(static_cast<u64>(bv[i]));
                }
            }
            for (int b = 2; b <= bl_max && r2b.size() < Q2_R2_BAND_CAP; ++b) {
                if (picked[b]) continue;
                const auto& bv = r2_table.bl_vals[b];
                if (bv.empty()) continue;
                const size_t rem = Q2_R2_BAND_CAP - r2b.size();
                const size_t stride = (bv.size() > rem) ? ((bv.size() + rem - 1) / rem) : 1;
                for (size_t i = 0; i < bv.size() && r2b.size() < Q2_R2_BAND_CAP; i += stride) {
                    if (bv[i] >= 1 && bv[i] <= max_need) r2b.push_back(static_cast<u64>(bv[i]));
                }
            }
        }
        q2_table.radix_sort_16_inplace(r2b);
        r2b.erase(std::unique(r2b.begin(), r2b.end()), r2b.end());
        q2_table.r2_band_built = true;
        q2_table.r2_band_max_t = T;
    }

    bool reconstruct_q2_elem(i64 x, uint8_t dst, uint8_t tmp, std::vector<Instr>& out,
                             uint8_t& out_reg) const {
        if (x < 1 || x > vl) return false;
        if (const uint8_t* pr = pool_map.find(x)) {
            out_reg = *pr;
            return true;
        }
        if (const uint16_t* r1p = r1_find_fast(x)) {
            emit_r1(*r1p, dst, out);
            out_reg = dst;
            return true;
        }
        uint32_t rec = 0;
        if (r2_table.find(x, rec)) {
            emit_r2_packed(rec, dst, out);
            out_reg = dst;
            return true;
        }
        if (tmp == INVALID_REG) return false;
        R3Hit h = check_r3_r1r1(x);
        if (h.found) {
            emit_r3(h, dst, tmp, out);
            out_reg = dst;
            return true;
        }
        return false;
    }

    void try_q2_balanced_tree_mitm(i64 T, std::vector<Instr>& best_ops, int& best_cost) {
        if (!enable_q2 || s0 == INVALID_REG || s1 == INVALID_REG || best_cost <= 5 ||
            T < Q2_TARGET_MIN || r1_sorted_asc.empty()) {
            return;
        }
        auto req_bands = target_q2_bands(T);
        prepare_q2_for_bands(req_bands);
        const auto& q2 = q2_table.q2_vals;
        const size_t nq = q2.size();
        if (nq == 0) return;

        const i128 vl128 = static_cast<i128>(vl);
        const u128 t_u128 = static_cast<u128>(T);

        auto try_commit_seq = [&](std::vector<Instr>&& seq) -> bool {
            if (seq.empty() || static_cast<int>(seq.size()) >= best_cost) return false;
            if (validate_candidate_ops(seq, T)) {
                best_cost = static_cast<int>(seq.size());
                best_ops = std::move(seq);
                return true;
            }
            return false;
        };

        // ---- 5-op: Q2 op R1 (budget >= 5, probes < 2,500) ----
        if (best_cost > 5) {
            auto try_q2_r1 = [&](i64 qv, uint16_t r1_idx, uint8_t op, bool r1_first) {
                if (best_cost <= 5) return;
                std::vector<Instr> seq;
                seq.reserve(5);
                uint8_t reg_q = INVALID_REG;
                if (!reconstruct_q2_elem(qv, s0, s1, seq, reg_q)) return;
                emit_r1(r1_idx, s1, seq);
                if (r1_first) seq.push_back({op, s1, reg_q, s0});
                else seq.push_back({op, reg_q, s1, s0});
                try_commit_seq(std::move(seq));
            };

            for (uint16_t idx : r1_sorted_asc) {
                if (best_cost <= 5) break;
                const i64 v1 = r1_vals[idx];
                if (v1 < T) {
                    const i64 q_add = T - v1;
                    if (q2_table.contains(q_add)) try_q2_r1(q_add, idx, OP_ADD, false);
                } else if (v1 > T) {
                    const i64 q_rsub = v1 - T;
                    if (q2_table.contains(q_rsub)) try_q2_r1(q_rsub, idx, OP_SUB, true);
                }
                if (best_cost <= 5) break;
                if (static_cast<i128>(T) + static_cast<i128>(v1) <= vl128) {
                    const i64 q_sub = T + v1;
                    if (q2_table.contains(q_sub)) try_q2_r1(q_sub, idx, OP_SUB, false);
                }
                if (best_cost <= 5) break;
                if (v1 >= 2 && (T % v1) == 0) {
                    const i64 q_mul = T / v1;
                    if (q_mul >= 2) {
                        if (q2_table.contains(q_mul)) {
                            try_q2_r1(q_mul, idx, OP_MUL, false);
                        } else if (static_cast<i128>(q_mul) <=
                                   std::max(static_cast<i128>(r1_max) * r1_max,
                                            static_cast<i128>(r1_max) * 2)) {
                            R3Hit h = check_r3_r1r1(q_mul);
                            if (h.found) {
                                std::vector<Instr> seq;
                                seq.reserve(5);
                                emit_r3(h, s0, s1, seq);
                                emit_r1(idx, s1, seq);
                                seq.push_back({OP_MUL, s0, s1, s0});
                                try_commit_seq(std::move(seq));
                            }
                        }
                    }
                }
            }
        }
        if (best_cost <= 5) return;

        // ---- 6-op: Q2 op R2 (budget >= 6, two-pointer scan of sorted R2 band vs Q2) ----
        if (best_cost > 6 && r2_table.count > 0) {
            ensure_q2_r2_band(T);
            const auto& r2b = q2_table.r2_band;
            const size_t nr = r2b.size();
            if (nr > 0) {
                auto try_q2_r2 = [&](i64 qv, i64 v2, uint8_t op, bool r2_first) {
                    if (best_cost <= 6) return;
                    uint32_t rec2 = 0;
                    if (!r2_table.find(v2, rec2)) return;
                    std::vector<Instr> seq;
                    seq.reserve(6);
                    uint8_t reg_q = INVALID_REG;
                    if (!reconstruct_q2_elem(qv, s0, s1, seq, reg_q)) return;
                    emit_r2_packed(rec2, s1, seq);
                    if (r2_first) seq.push_back({op, s1, reg_q, s0});
                    else seq.push_back({op, reg_q, s1, s0});
                    try_commit_seq(std::move(seq));
                };

                // q2 + r2 == T
                {
                    size_t i = 0;
                    size_t j = nr;
                    while (i < nq && j > 0 && best_cost > 6) {
                        u128 s = static_cast<u128>(q2[i]) + static_cast<u128>(r2b[j - 1]);
                        if (s == t_u128) {
                            try_q2_r2(static_cast<i64>(q2[i]), static_cast<i64>(r2b[j - 1]),
                                      OP_ADD, false);
                            ++i;
                            --j;
                        } else if (s < t_u128) {
                            ++i;
                        } else {
                            --j;
                        }
                    }
                }
                // q2 - r2 == T
                if (best_cost > 6) {
                    size_t i = static_cast<size_t>(
                        std::lower_bound(q2.begin(), q2.end(), static_cast<u64>(T)) - q2.begin());
                    size_t j = 0;
                    while (i < nq && j < nr && best_cost > 6) {
                        const u64 want = q2[i] - static_cast<u64>(T);
                        if (r2b[j] == want) {
                            try_q2_r2(static_cast<i64>(q2[i]), static_cast<i64>(r2b[j]), OP_SUB,
                                      false);
                            ++i;
                            ++j;
                        } else if (r2b[j] < want) {
                            ++j;
                        } else {
                            ++i;
                        }
                    }
                }
                // r2 - q2 == T
                if (best_cost > 6) {
                    size_t j = static_cast<size_t>(
                        std::lower_bound(r2b.begin(), r2b.end(), static_cast<u64>(T)) - r2b.begin());
                    size_t i = 0;
                    while (j < nr && i < nq && best_cost > 6) {
                        const u64 want = r2b[j] - static_cast<u64>(T);
                        if (q2[i] == want) {
                            try_q2_r2(static_cast<i64>(q2[i]), static_cast<i64>(r2b[j]), OP_SUB,
                                      true);
                            ++i;
                            ++j;
                        } else if (q2[i] < want) {
                            ++i;
                        } else {
                            ++j;
                        }
                    }
                }
                // q2 * r2 == T
                if (best_cost > 6) {
                    size_t i = 0;
                    size_t j = nr;
                    while (i < nq && q2[i] < 2) ++i;
                    while (i < nq && j > 0 && best_cost > 6) {
                        if (r2b[j - 1] < 2) break;
                        u128 prod = static_cast<u128>(q2[i]) * static_cast<u128>(r2b[j - 1]);
                        if (prod == t_u128) {
                            try_q2_r2(static_cast<i64>(q2[i]), static_cast<i64>(r2b[j - 1]),
                                      OP_MUL, false);
                            ++i;
                            --j;
                        } else if (prod < t_u128) {
                            ++i;
                        } else {
                            --j;
                        }
                    }
                }
            }
        }
        if (best_cost <= 6) return;

        // ---- 7-op: Q2 op Q2 (budget >= 7) & 8-op: (Q2 op Q2) +- V (budget >= 8) ----
        if (s2 == INVALID_REG || best_cost <= 7) return;

        auto try_q2_q2 = [&](i64 x, i64 y, uint8_t op, uint8_t d_reg, bool has_d, bool sub_d) {
            const int need = has_d ? 8 : 7;
            if (best_cost <= need) return;
            std::vector<Instr> seq;
            seq.reserve(static_cast<size_t>(need));
            uint8_t reg_x = INVALID_REG;
            uint8_t reg_y = INVALID_REG;
            if (!reconstruct_q2_elem(x, s0, s1, seq, reg_x)) return;
            if (!reconstruct_q2_elem(y, s1, s2, seq, reg_y)) return;
            seq.push_back({op, reg_x, reg_y, s0});
            if (has_d) seq.push_back({sub_d ? OP_SUB : OP_ADD, s0, d_reg, s0});
            try_commit_seq(std::move(seq));
        };

        // 1) X + Y ~= T
        {
            size_t i = 0;
            size_t j = nq - 1;
            while (i <= j && best_cost > 7) {
                const u128 s = static_cast<u128>(q2[i]) + static_cast<u128>(q2[j]);
                if (s == t_u128) {
                    try_q2_q2(static_cast<i64>(q2[i]), static_cast<i64>(q2[j]), OP_ADD, 0, false,
                              false);
                    ++i;
                    if (j == 0) break;
                    --j;
                } else if (s < t_u128) {
                    if (best_cost > 8 && s <= static_cast<u128>(vl)) {
                        const u128 d128 = t_u128 - s;
                        if (d128 <= static_cast<u128>(d_max)) {
                            if (const uint8_t* pr = pool_map.find(static_cast<i64>(d128))) {
                                try_q2_q2(static_cast<i64>(q2[i]), static_cast<i64>(q2[j]), OP_ADD,
                                          *pr, true, false);
                            }
                        }
                    }
                    ++i;
                } else {
                    if (best_cost > 8 && s <= static_cast<u128>(vl)) {
                        const u128 d128 = s - t_u128;
                        if (d128 <= static_cast<u128>(d_max)) {
                            if (const uint8_t* pr = pool_map.find(static_cast<i64>(d128))) {
                                try_q2_q2(static_cast<i64>(q2[i]), static_cast<i64>(q2[j]), OP_ADD,
                                          *pr, true, true);
                            }
                        }
                    }
                    if (j == 0) break;
                    --j;
                }
            }
        }

        // 2) X - Y ~= T
        if (best_cost > 7) {
            size_t i = static_cast<size_t>(
                std::lower_bound(q2.begin(), q2.end(), static_cast<u64>(T)) - q2.begin());
            size_t j = 0;
            while (i < nq && j < nq && best_cost > 7) {
                if (q2[i] <= q2[j]) {
                    ++i;
                    continue;
                }
                const u64 diff = q2[i] - q2[j];
                if (diff == static_cast<u64>(T)) {
                    try_q2_q2(static_cast<i64>(q2[i]), static_cast<i64>(q2[j]), OP_SUB, 0, false,
                              false);
                    ++i;
                    ++j;
                } else if (diff < static_cast<u64>(T)) {
                    if (best_cost > 8 && diff <= static_cast<u64>(vl)) {
                        const u64 d = static_cast<u64>(T) - diff;
                        if (d <= static_cast<u64>(d_max)) {
                            if (const uint8_t* pr = pool_map.find(static_cast<i64>(d))) {
                                try_q2_q2(static_cast<i64>(q2[i]), static_cast<i64>(q2[j]), OP_SUB,
                                          *pr, true, false);
                            }
                        }
                    }
                    ++i;
                } else {
                    if (best_cost > 8 && diff <= static_cast<u64>(vl)) {
                        const u64 d = diff - static_cast<u64>(T);
                        if (d <= static_cast<u64>(d_max)) {
                            if (const uint8_t* pr = pool_map.find(static_cast<i64>(d))) {
                                try_q2_q2(static_cast<i64>(q2[i]), static_cast<i64>(q2[j]), OP_SUB,
                                          *pr, true, true);
                            }
                        }
                    }
                    ++j;
                }
            }
        }

        // 3) X * Y ~= T
        if (best_cost > 7) {
            size_t i = 0;
            size_t j = nq - 1;
            while (i < nq && q2[i] < 2) ++i;
            while (i <= j && best_cost > 7) {
                if (q2[j] < 2) break;
                const u128 prod = static_cast<u128>(q2[i]) * static_cast<u128>(q2[j]);
                if (prod == t_u128) {
                    try_q2_q2(static_cast<i64>(q2[i]), static_cast<i64>(q2[j]), OP_MUL, 0, false,
                              false);
                    ++i;
                    if (j == 0) break;
                    --j;
                } else if (prod < t_u128) {
                    if (best_cost > 8 && prod <= static_cast<u128>(vl)) {
                        const u128 d128 = t_u128 - prod;
                        if (d128 <= static_cast<u128>(d_max)) {
                            if (const uint8_t* pr = pool_map.find(static_cast<i64>(d128))) {
                                try_q2_q2(static_cast<i64>(q2[i]), static_cast<i64>(q2[j]), OP_MUL,
                                          *pr, true, false);
                            }
                        }
                    }
                    ++i;
                } else {
                    if (best_cost > 8 && prod <= static_cast<u128>(vl)) {
                        const u128 d128 = prod - t_u128;
                        if (d128 <= static_cast<u128>(d_max)) {
                            if (const uint8_t* pr = pool_map.find(static_cast<i64>(d128))) {
                                try_q2_q2(static_cast<i64>(q2[i]), static_cast<i64>(q2[j]), OP_MUL,
                                          *pr, true, true);
                            }
                        }
                    }
                    if (j == 0) break;
                    --j;
                }
            }
        }
    }

    // ---------- Unified Deep Target Repair Search with Strict Cost Cap `budget` ----------

    bool repair_target(i64 T, int budget, bool full_deep, int eff_bw, std::vector<Instr>& out_ops,
                       bool allow_q2 = true) {
        out_ops.clear();
        if (budget < 0 || T < 1 || T > vl || s0 == INVALID_REG) return false;

        const int R = puzzle.registers;

        for (int r = 0; r < R; ++r) {
            if (state_def[r] && state_regs[r] == T) return true;
        }
        if (budget == 0) return false;

        for (int i = 0; i < R; ++i) {
            if (!state_def[i]) continue;
            i64 a = state_regs[i];
            for (int j = i; j < R; ++j) {
                if (!state_def[j]) continue;
                i64 b = state_regs[j];
                if (static_cast<i128>(a) + b == static_cast<i128>(T)) {
                    out_ops = {{OP_ADD, static_cast<uint8_t>(i), static_cast<uint8_t>(j), s0}};
                    if (validate_candidate_ops(out_ops, T)) return true;
                } else if (static_cast<i128>(a) * b == static_cast<i128>(T)) {
                    out_ops = {{OP_MUL, static_cast<uint8_t>(i), static_cast<uint8_t>(j), s0}};
                    if (validate_candidate_ops(out_ops, T)) return true;
                } else if (a > b && a - b == T) {
                    out_ops = {{OP_SUB, static_cast<uint8_t>(i), static_cast<uint8_t>(j), s0}};
                    if (validate_candidate_ops(out_ops, T)) return true;
                } else if (b > a && b - a == T) {
                    out_ops = {{OP_SUB, static_cast<uint8_t>(j), static_cast<uint8_t>(i), s0}};
                    if (validate_candidate_ops(out_ops, T)) return true;
                } else if (b > 0 && (a % b) == 0 && (a / b) == T) {
                    out_ops = {{OP_DIV, static_cast<uint8_t>(i), static_cast<uint8_t>(j), s0}};
                    if (validate_candidate_ops(out_ops, T)) return true;
                } else if (a > 0 && (b % a) == 0 && (b / a) == T) {
                    out_ops = {{OP_DIV, static_cast<uint8_t>(j), static_cast<uint8_t>(i), s0}};
                    if (validate_candidate_ops(out_ops, T)) return true;
                }
            }
        }
        out_ops.clear();
        if (budget == 1) return false;

        std::vector<Instr> best_ops;
        int best_cost = budget + 1;

        auto accept_cand = [&](std::vector<Instr>&& cand) {
            if (cand.empty() || static_cast<int>(cand.size()) >= best_cost) return;
            if (validate_candidate_ops(cand, T)) {
                best_cost = static_cast<int>(cand.size());
                best_ops = std::move(cand);
            }
        };

        // 1. Multi-Root Wide Bidirectional Beam (incl. Unrestricted v1%M, In-Beam Div, R2*R2)
        {
            SearchResult direct = search(T, best_cost - 1, eff_bw, full_deep, full_deep);
            if (direct.found) {
                if (direct.cost == 0) return true;
                accept_cand(std::move(direct.ops));
                if (best_cost <= 2) {
                    out_ops = std::move(best_ops);
                    return true;
                }
            }
        }

        // 2. Direct A in R2 Meet-in-the-Middle Scan
        if (full_deep && best_cost > 3 && T >= 64 && T <= (1LL << 52)) {
            try_r2_mitm_scan(T, best_ops, best_cost);
            if (best_cost <= 3) {
                out_ops = std::move(best_ops);
                return true;
            }
        }

        // 2B. UPGRADE 1: Fast 3-Operand Linear & Rational Pool Relations (O(|L|) MITM)
        if (enable_linear3 && best_cost > 2) {
            try_3op_linear_rational_relations(T, full_deep, best_ops, best_cost);
            if (best_cost <= 2) {
                out_ops = std::move(best_ops);
                return true;
            }
        }

        // 2C. UPGRADE 2: Compact Scale-Filtered Q2 = R1 op R1 Balanced-Tree MITM
        if (enable_q2 && allow_q2 && full_deep && best_cost > 5 && T >= Q2_TARGET_MIN &&
            s1 != INVALID_REG) {
            try_q2_balanced_tree_mitm(T, best_ops, best_cost);
        }

        // 3. Balanced Binary-Tree Splits
        if (full_deep && best_cost > 5 && T >= 1000000LL) {
            try_balanced_tree_splits(T, best_ops, best_cost);
        }

        // 4. Direct Pool-Node Relation Linking from ALL P in V_pool(t)
        const i128 vl128 = static_cast<i128>(vl);
        const size_t K = pvals.size();

        enum RelKind : uint8_t {
            REL_DELTA = 0,
            REL_MUL,
            REL_DIV,
            REL_RAT,
            REL_R1_DELTA
        };

        struct RelCand {
            RelKind kind;
            uint8_t p_reg;
            uint16_t r1_idx;
            i64 P;
            i64 p1;
            i64 p2;
            i64 delta;
            bool sub_d;
            int est_score;
        };
        std::vector<RelCand> cands;
        cands.reserve(256);

        auto fast_est = [&](i64 v) -> int {
            if (v <= 1) return 0;
            int c2 = fast_cost_le2(v);
            if (c2 <= 2) return c2 * 6;
            return 14 + bitlen64(v);
        };

        int small_d_c2[65];
        for (int d = 2; d <= 64; ++d) small_d_c2[d] = fast_cost_le2(d);

        bool hit_le2 = (best_cost <= 2);
        for (size_t sl = 0; sl < K && !hit_le2; ++sl) {
            const i64 P = pvals[sl];
            const uint8_t preg = pregs[sl];
            if (P == T) return true;

            {
                bool sub_d = (P > T);
                i64 delta = sub_d ? (P - T) : (T - P);
                if (delta > 0) {
                    int c2 = fast_cost_le2(delta);
                    if (c2 <= 2 && c2 + 1 < best_cost) {
                        SearchResult sd = search(delta, c2, -1, false, false);
                        if (sd.found) {
                            std::vector<Instr> seq;
                            if (sd.cost == 0) {
                                seq.push_back({sub_d ? OP_SUB : OP_ADD, preg, sd.pool_reg, s0});
                            } else {
                                seq = std::move(sd.ops);
                                seq.push_back({sub_d ? OP_SUB : OP_ADD, preg, s0, s0});
                            }
                            accept_cand(std::move(seq));
                            if (best_cost <= 2) {
                                hit_le2 = true;
                                break;
                            }
                        }
                    } else if (delta <= (T >> 2) || delta <= 10000000LL) {
                        cands.push_back({REL_DELTA, preg, 0, P, 0, 0, delta, sub_d, 6 + fast_est(delta)});
                    }
                }
            }

            if (P >= 2 && static_cast<i128>(P) * 2 <= vl128) {
                i64 q0 = (T + P / 2) / P;
                if (q0 < 2) q0 = 2;
                i64 q_arr[3] = {q0 - 1, q0, q0 + 1};
                for (i64 q : q_arr) {
                    if (q < 2) continue;
                    i128 b128 = static_cast<i128>(q) * P;
                    if (b128 > vl128) continue;
                    i64 base = static_cast<i64>(b128);
                    bool sub_d = (base > T);
                    i64 delta = sub_d ? (base - T) : (T - base);

                    int qc = (q == 2) ? 0 : fast_cost_le2(q);
                    int dc = (delta == 0) ? 0 : fast_cost_le2(delta);
                    if (qc <= 2 && dc <= 2) {
                        int tot = (q == 2 ? 1 : qc + 1) + (delta > 0 ? dc + 1 : 0);
                        if (tot < best_cost) {
                            SearchResult sq = (q == 2) ? SearchResult{} : search(q, qc, -1, false, false);
                            SearchResult sd =
                                (delta == 0)
                                    ? SearchResult{}
                                    : search_into(delta, dc, s1, s2, INVALID_REG, -1, false, false);
                            std::vector<Instr> seq;
                            if (try_emit_scale_delta(preg, false, q, sq, delta, sub_d, sd, seq)) {
                                accept_cand(std::move(seq));
                                if (best_cost <= 2) {
                                    hit_le2 = true;
                                    break;
                                }
                            }
                        }
                    } else if (delta == 0) {
                        cands.push_back({REL_MUL, preg, 0, P, q, 0, 0, false,
                                         6 + (q == 2 ? 0 : fast_est(q))});
                    } else if ((delta <= (T >> 3) || delta <= 1000000LL) &&
                               (q <= 10000000LL || qc <= 2)) {
                        cands.push_back({REL_MUL, preg, 0, P, q, 0, delta, sub_d,
                                         12 + (q == 2 ? 0 : fast_est(q)) + fast_est(delta)});
                    }
                }
            }
            if (hit_le2) break;

            if (P > T) {
                i64 d0 = (P + T / 2) / T;
                if (d0 < 2) d0 = 2;
                i64 d_arr[3] = {d0 - 1, d0, d0 + 1};
                for (i64 d : d_arr) {
                    if (d < 2 || d > P || (P % d) != 0) continue;
                    i64 base = P / d;
                    bool sub_d = (base > T);
                    i64 delta = sub_d ? (base - T) : (T - base);

                    int dc_div = fast_cost_le2(d);
                    int dc_off = (delta == 0) ? 0 : fast_cost_le2(delta);
                    if (dc_div <= 2 && dc_off <= 2) {
                        int tot = (dc_div + 1) + (delta > 0 ? dc_off + 1 : 0);
                        if (tot < best_cost) {
                            SearchResult sf = search(d, dc_div, -1, false, false);
                            SearchResult sd =
                                (delta == 0)
                                    ? SearchResult{}
                                    : search_into(delta, dc_off, s1, s2, INVALID_REG, -1, false, false);
                            std::vector<Instr> seq;
                            if (try_emit_scale_delta(preg, true, d, sf, delta, sub_d, sd, seq)) {
                                accept_cand(std::move(seq));
                                if (best_cost <= 2) {
                                    hit_le2 = true;
                                    break;
                                }
                            }
                        }
                    } else if (delta == 0 || ((delta <= (T >> 3) || delta <= 1000000LL) &&
                                              (d <= 10000000LL || dc_div <= 2))) {
                        cands.push_back({REL_DIV, preg, 0, P, 0, d, delta, sub_d,
                                         6 + (delta > 0 ? 6 : 0) + fast_est(d) + fast_est(delta)});
                    }
                }
            }
            if (hit_le2) break;

            if (best_cost > 3 && P >= 16 &&
                (P > 10000LL || static_cast<i128>(P) * 64 >= static_cast<i128>(T))) {
                for (int d = 2; d <= 64; ++d) {
                    if (P < d || (P % d) != 0) continue;
                    const i64 q_div = P / d;
                    const int dc_div = small_d_c2[d];
                    const int d_est = (dc_div <= 2) ? dc_div * 6 : (14 + bitlen64(d));

                    i64 p0 = static_cast<i64>((static_cast<i128>(T) * d + P / 2) / P);
                    if (p0 < 2) p0 = 2;
                    i64 p_arr[3] = {p0 - 1, p0, p0 + 1};
                    for (i64 p : p_arr) {
                        if (p < 2 || fast_gcd(p, d) != 1) continue;
                        i128 b128 = static_cast<i128>(q_div) * p;
                        if (b128 < 1 || b128 > vl128) continue;
                        i64 base = static_cast<i64>(b128);
                        bool sub_d = (base > T);
                        i64 delta = sub_d ? (base - T) : (T - base);

                        int pc = (p == 2) ? 0 : fast_cost_le2(p);
                        int oc = (delta == 0) ? 0 : fast_cost_le2(delta);
                        if (dc_div <= 2 && pc <= 2 && oc <= 2) {
                            int tot = (dc_div + 1) + (p == 2 ? 1 : pc + 1) + (delta > 0 ? oc + 1 : 0);
                            if (tot < best_cost) {
                                SearchResult sp =
                                    (p == 2)
                                        ? SearchResult{}
                                        : search_into(p, pc, s1, s2, INVALID_REG, -1, false, false);
                                SearchResult sd_div =
                                    search_into(d, dc_div, s1, s2, INVALID_REG, -1, false, false);
                                SearchResult s_off =
                                    (delta == 0)
                                        ? SearchResult{}
                                        : search_into(delta, oc, s1, s2, INVALID_REG, -1, false, false);
                                std::vector<Instr> seq;
                                if (try_emit_rational(preg, P, p, sp, d, sd_div, delta, sub_d, s_off, seq)) {
                                    accept_cand(std::move(seq));
                                }
                            }
                        } else if (delta == 0) {
                            if (p <= 1000000LL || pc <= 2) {
                                cands.push_back({REL_RAT, preg, 0, P, p, d, 0, false,
                                                 12 + d_est + (p == 2 ? 0 : fast_est(p))});
                            }
                        } else if ((delta <= (T >> 5) || delta <= 100000LL) &&
                                   (p <= 100000LL || pc <= 2)) {
                            cands.push_back({REL_RAT, preg, 0, P, p, d, delta, sub_d,
                                             18 + d_est + (p == 2 ? 0 : fast_est(p)) + fast_est(delta)});
                        }
                    }
                }
            }
        }

        if (!hit_le2 && best_cost > 3 && !r1_sorted_asc.empty()) {
            auto it = std::lower_bound(r1_sorted_asc.begin(), r1_sorted_asc.end(), T,
                                       [&](uint16_t idx, i64 target) { return r1_vals[idx] < target; });
            auto consider_r1_neighbor = [&](uint16_t ri) {
                i64 v1 = r1_vals[ri];
                if (v1 == T) return;
                bool sub_d = (v1 > T);
                i64 delta = sub_d ? (v1 - T) : (T - v1);
                if (delta > 0 && (delta < (T >> 3) || delta <= 2000000LL)) {
                    cands.push_back({REL_R1_DELTA, 0, ri, v1, 0, 0, delta, sub_d, 12 + fast_est(delta)});
                }
            };
            auto it_hi = it;
            for (int k = 0; k < 4 && it_hi != r1_sorted_asc.end(); ++k, ++it_hi) {
                consider_r1_neighbor(*it_hi);
            }
            auto it_lo = it;
            for (int k = 0; k < 4 && it_lo != r1_sorted_asc.begin(); ++k) {
                --it_lo;
                consider_r1_neighbor(*it_lo);
            }
        }

        if (!hit_le2 && best_cost > 3 && !cands.empty()) {
            std::sort(cands.begin(), cands.end(),
                      [](const RelCand& a, const RelCand& b) { return a.est_score < b.est_score; });

            const int sub_bw = std::min(eff_bw, 160);
            int evals = 0;
            int rat_evals = 0;
            const int max_evals = full_deep ? 8 : 3;
            for (const auto& c : cands) {
                if (evals >= max_evals || best_cost <= 3) break;
                if (c.kind == REL_RAT && rat_evals >= 2) continue;
                ++evals;
                if (c.kind == REL_RAT) ++rat_evals;

                if (c.kind == REL_DELTA) {
                    int bud = std::min(max_cost, best_cost - 2);
                    if (bud < 1) continue;
                    SearchResult sd = search(c.delta, bud, sub_bw, false, false);
                    if (sd.found && sd.cost + 1 < best_cost) {
                        std::vector<Instr> seq;
                        if (sd.cost == 0) {
                            seq.push_back({c.sub_d ? OP_SUB : OP_ADD, c.p_reg, sd.pool_reg, s0});
                        } else {
                            seq = std::move(sd.ops);
                            seq.push_back({c.sub_d ? OP_SUB : OP_ADD, c.p_reg, s0, s0});
                        }
                        accept_cand(std::move(seq));
                    }
                } else if (c.kind == REL_R1_DELTA && s1 != INVALID_REG) {
                    int bud = std::min(max_cost, best_cost - 3);
                    if (bud < 1) continue;
                    SearchResult sd =
                        search_into(c.delta, bud, s1, s2, INVALID_REG, sub_bw, false, false);
                    if (sd.found && sd.cost + 2 < best_cost) {
                        std::vector<Instr> seq;
                        if (sd.cost == 0) {
                            emit_r1(c.r1_idx, s0, seq);
                            seq.push_back({c.sub_d ? OP_SUB : OP_ADD, s0, sd.pool_reg, s0});
                        } else {
                            emit_r1(c.r1_idx, s0, seq);
                            seq.insert(seq.end(), sd.ops.begin(), sd.ops.end());
                            seq.push_back({c.sub_d ? OP_SUB : OP_ADD, s0, s1, s0});
                        }
                        accept_cand(std::move(seq));
                    }
                } else if (c.kind == REL_MUL) {
                    SearchResult sq;
                    int base_ops = 1;
                    if (c.p1 != 2) {
                        int qb = std::min(max_cost, best_cost - (c.delta > 0 ? 3 : 2));
                        if (qb < 0) continue;
                        sq = search(c.p1, qb, sub_bw, false, false);
                        if (!sq.found) continue;
                        base_ops = sq.cost + 1;
                    }
                    SearchResult sd;
                    if (c.delta > 0) {
                        int db = std::min(max_cost, best_cost - base_ops - 2);
                        if (db < 0) continue;
                        sd = search_into(c.delta, db, s1, s2, INVALID_REG, sub_bw, false, false);
                        if (!sd.found) continue;
                    }
                    std::vector<Instr> seq;
                    if (try_emit_scale_delta(c.p_reg, false, c.p1, sq, c.delta, c.sub_d, sd, seq)) {
                        accept_cand(std::move(seq));
                    }
                } else if (c.kind == REL_DIV) {
                    int db_div = std::min(max_cost, best_cost - (c.delta > 0 ? 3 : 2));
                    if (db_div < 0) continue;
                    SearchResult sf = search(c.p2, db_div, sub_bw, false, false);
                    if (!sf.found) continue;
                    int base_ops = sf.cost + 1;
                    SearchResult sd;
                    if (c.delta > 0) {
                        int db = std::min(max_cost, best_cost - base_ops - 2);
                        if (db < 0) continue;
                        sd = search_into(c.delta, db, s1, s2, INVALID_REG, sub_bw, false, false);
                        if (!sd.found) continue;
                    }
                    std::vector<Instr> seq;
                    if (try_emit_scale_delta(c.p_reg, true, c.p2, sf, c.delta, c.sub_d, sd, seq)) {
                        accept_cand(std::move(seq));
                    }
                } else if (c.kind == REL_RAT && s1 != INVALID_REG) {
                    int db_div = std::min(max_cost, best_cost - (c.delta > 0 ? 4 : 3));
                    if (db_div < 0) continue;
                    SearchResult sd_div =
                        search_into(c.p2, db_div, s1, s2, INVALID_REG, sub_bw, false, false);
                    if (!sd_div.found) continue;
                    SearchResult sp;
                    int p_ops = 1;
                    if (c.p1 != 2) {
                        int pb = std::min(max_cost, best_cost - (sd_div.cost + 1) - (c.delta > 0 ? 3 : 2));
                        if (pb < 0) continue;
                        sp = search_into(c.p1, pb, s1, s2, INVALID_REG, sub_bw, false, false);
                        if (!sp.found) continue;
                        p_ops = sp.cost + 1;
                    }
                    SearchResult s_off;
                    if (c.delta > 0) {
                        int ob = std::min(max_cost, best_cost - (sd_div.cost + 1) - p_ops - 2);
                        if (ob < 0) continue;
                        s_off = search_into(c.delta, ob, s1, s2, INVALID_REG, sub_bw, false, false);
                        if (!s_off.found) continue;
                    }
                    std::vector<Instr> seq;
                    if (try_emit_rational(c.p_reg, c.P, c.p1, sp, c.p2, sd_div, c.delta, c.sub_d, s_off, seq)) {
                        accept_cand(std::move(seq));
                    }
                }
            }
        }

        // 5. Near-square shortcut: T = sr^2 +- delta
        if (full_deep && best_cost > 3 && T >= 16 && s1 != INVALID_REG) {
            i64 sr = exact_isqrt(T);
            i64 sr_cands[2] = {sr, sr + 1};
            for (i64 r : sr_cands) {
                if (r < 2) continue;
                i128 sq128 = static_cast<i128>(r) * r;
                if (sq128 > vl128) continue;
                i64 sq = static_cast<i64>(sq128);
                bool sub_d = (sq > T);
                i64 delta = sub_d ? (sq - T) : (T - sq);
                int d_ops = 0;
                uint32_t d_r2_rec = 0;
                R3Hit d_r3;
                SearchResult sd;
                if (delta > 0) {
                    int dc = fast_cost_le2(delta);
                    if (dc == 2) {
                        if (!r2_table.find(delta, d_r2_rec)) continue;
                        d_ops = 3;
                    } else if (dc <= 1) {
                        sd = search(delta, dc, -1, false, false);
                        if (!sd.found) continue;
                        d_ops = sd.cost + 1;
                    } else {
                        d_r3 = check_r3(delta, s2 != INVALID_REG);
                        if (!d_r3.found) continue;
                        d_ops = 4;
                    }
                }
                int rb = std::min(max_cost, best_cost - 2 - d_ops);
                if (rb < 0) continue;
                SearchResult srr = search(r, rb, std::min(eff_bw, 160), false, true);
                if (!srr.found || srr.cost + 1 + d_ops >= best_cost) continue;

                std::vector<Instr> seq;
                if (srr.cost == 0) {
                    seq.push_back({OP_MUL, srr.pool_reg, srr.pool_reg, s0});
                } else {
                    seq = std::move(srr.ops);
                    seq.push_back({OP_MUL, s0, s0, s0});
                }
                if (delta > 0) {
                    if (d_ops == 4) {
                        emit_r3(d_r3, s1, (s2 != INVALID_REG) ? s2 : s1, seq);
                        seq.push_back({sub_d ? OP_SUB : OP_ADD, s0, s1, s0});
                    } else if (d_ops == 3) {
                        emit_r2_packed(d_r2_rec, s1, seq);
                        seq.push_back({sub_d ? OP_SUB : OP_ADD, s0, s1, s0});
                    } else if (sd.cost == 0) {
                        seq.push_back({sub_d ? OP_SUB : OP_ADD, s0, sd.pool_reg, s0});
                    } else {
                        Instr di = sd.ops[0];
                        di.d = s1;
                        seq.push_back(di);
                        seq.push_back({sub_d ? OP_SUB : OP_ADD, s0, s1, s0});
                    }
                }
                accept_cand(std::move(seq));
            }
        }

        if (!best_ops.empty() && best_cost <= budget) {
            out_ops = std::move(best_ops);
            return true;
        }
        return false;
    }
};

// ---------- Timeline Simulation & Checkpoint Selection ----------

struct TimelineInfo {
    std::vector<std::array<i64, 64>> regs;
    std::vector<std::array<uint8_t, 64>> def;
    std::vector<u64> live_across;
    std::vector<i64> step_val;
    std::vector<int> free_count;
};

static bool build_timeline(const Puzzle& p, const std::vector<Instr>& prog, TimelineInfo& tl) {
    const size_t L = prog.size();
    const int R = p.registers;
    if (R <= 0 || R > 64) return false;

    tl.regs.resize(L + 1);
    tl.def.resize(L + 1);
    tl.live_across.assign(L + 1, 0ULL);
    tl.step_val.assign(L, 0);
    tl.free_count.assign(L + 1, 0);

    std::array<i64, 64> cur_r;
    std::array<uint8_t, 64> cur_d;
    cur_r.fill(0);
    cur_d.fill(0);
    for (size_t i = 0; i < p.starting_values.size(); ++i) {
        cur_r[i] = p.starting_values[i];
        cur_d[i] = 1;
    }
    tl.regs[0] = cur_r;
    tl.def[0] = cur_d;

    for (size_t k = 0; k < L; ++k) {
        const Instr& ins = prog[k];
        if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R) return false;
        if (!cur_d[ins.i] || !cur_d[ins.j]) return false;
        i64 rv = 0;
        if (!safe_eval_op(ins.op, cur_r[ins.i], cur_r[ins.j], p.value_limit, rv)) return false;
        cur_r[ins.d] = rv;
        cur_d[ins.d] = 1;
        tl.step_val[k] = rv;
        tl.regs[k + 1] = cur_r;
        tl.def[k + 1] = cur_d;
    }

    u64 lmask = 0ULL;
    tl.live_across[L] = 0ULL;
    tl.free_count[L] = R;
    for (size_t rk = L; rk > 0; --rk) {
        size_t k = rk - 1;
        lmask &= ~(1ULL << prog[k].d);
        lmask |= (1ULL << prog[k].i);
        lmask |= (1ULL << prog[k].j);
        tl.live_across[k] = lmask;
        int live_cnt = __builtin_popcountll(lmask);
        tl.free_count[k] = R - live_cnt;
    }
    return true;
}

static std::vector<size_t> select_checkpoints(const Puzzle& p, const TimelineInfo& tl,
                                              i64 target_T, size_t orig_t_hint,
                                              int max_checkpoints) {
    const size_t L = tl.step_val.size();
    const int min_free = (p.registers >= 6) ? 3 : 1;

    std::vector<size_t> chosen;
    chosen.reserve(static_cast<size_t>(max_checkpoints) + 4);
    std::vector<uint8_t> used(L + 1, 0);

    auto add_cp = [&](size_t t) {
        if (t > L || used[t]) return;
        if (tl.free_count[t] < min_free) return;
        used[t] = 1;
        chosen.push_back(t);
    };

    add_cp(L);
    if (orig_t_hint <= L) add_cp(orig_t_hint);

    struct StepProx {
        size_t t;
        i64 abs_diff;
        double log_diff;
        i64 gcd_val;
    };
    std::vector<StepProx> prox;
    prox.reserve(L);
    const double logT = std::log2(static_cast<double>(std::max<i64>(1, target_T)));
    for (size_t k = 0; k < L; ++k) {
        size_t t = k + 1;
        if (tl.free_count[t] < min_free) continue;
        i64 v = tl.step_val[k];
        i64 ad = (v > target_T) ? (v - target_T) : (target_T - v);
        double ld = std::fabs(std::log2(static_cast<double>(std::max<i64>(1, v))) - logT);
        i64 g = (v >= 16) ? fast_gcd(v, target_T) : 1;
        prox.push_back({t, ad, ld, g});
    }

    if (!prox.empty()) {
        std::sort(prox.begin(), prox.end(),
                  [](const StepProx& a, const StepProx& b) { return a.abs_diff < b.abs_diff; });
        for (size_t i = 0; i < std::min<size_t>(3, prox.size()); ++i) add_cp(prox[i].t);

        std::sort(prox.begin(), prox.end(),
                  [](const StepProx& a, const StepProx& b) { return a.log_diff < b.log_diff; });
        for (size_t i = 0; i < std::min<size_t>(3, prox.size()); ++i) add_cp(prox[i].t);

        std::sort(prox.begin(), prox.end(),
                  [](const StepProx& a, const StepProx& b) { return a.gcd_val > b.gcd_val; });
        for (size_t i = 0; i < std::min<size_t>(2, prox.size()); ++i) {
            if (prox[i].gcd_val >= 16) add_cp(prox[i].t);
        }
    }

    if (static_cast<int>(chosen.size()) < max_checkpoints) {
        std::vector<size_t> valid_all;
        valid_all.reserve(L + 1);
        for (size_t t = 0; t <= L; ++t) {
            if (!used[t] && tl.free_count[t] >= min_free) valid_all.push_back(t);
        }
        int need = max_checkpoints - static_cast<int>(chosen.size());
        if (!valid_all.empty() && need > 0) {
            if (static_cast<int>(valid_all.size()) <= need) {
                for (size_t t : valid_all) add_cp(t);
            } else {
                for (int k = 0; k < need; ++k) {
                    size_t idx = (static_cast<size_t>(k) * (valid_all.size() - 1)) /
                                 static_cast<size_t>(std::max(1, need - 1));
                    add_cp(valid_all[valid_all.size() - 1 - idx]);
                }
            }
        }
    }

    if (static_cast<int>(chosen.size()) > max_checkpoints) {
        chosen.resize(static_cast<size_t>(max_checkpoints));
    }
    return chosen;
}

// ---------- Zero-Waste Intermediate Harvesting at t = L_base ----------

static uint8_t harvest_ops_at_end(const Puzzle& p, const i64 regs0[64], const uint8_t def0[64],
                                  const std::vector<Instr>& ops, i64 target_first,
                                  u64 protect_mask,
                                  std::vector<Instr>& out_ops, i64 out_regs[64],
                                  uint8_t out_def[64]) {
    const int R = p.registers;
    std::memcpy(out_regs, regs0, 64 * sizeof(i64));
    std::memcpy(out_def, def0, 64 * sizeof(uint8_t));
    out_ops = ops;

    if (ops.empty()) {
        for (int r = 0; r < R; ++r) {
            if (def0[r] && regs0[r] == target_first) return static_cast<uint8_t>(r);
        }
        return INVALID_REG;
    }

    const size_t M = ops.size();
    i64 sim_r[64];
    uint8_t sim_d[64];
    std::memcpy(sim_r, regs0, sizeof(sim_r));
    std::memcpy(sim_d, def0, sizeof(sim_d));
    std::vector<i64> step_vals(M, 0);
    for (size_t k = 0; k < M; ++k) {
        i64 rv = 0;
        if (!safe_eval_op(ops[k].op, sim_r[ops[k].i], sim_r[ops[k].j], p.value_limit, rv)) {
            return INVALID_REG;
        }
        sim_r[ops[k].d] = rv;
        sim_d[ops[k].d] = 1;
        step_vals[k] = rv;
    }

    std::vector<Instr> renamed = ops;
    std::array<i64, 64> cur_r;
    std::array<uint8_t, 64> cur_d;
    for (int r = 0; r < 64; ++r) {
        cur_r[r] = regs0[r];
        cur_d[r] = def0[r];
    }

    uint8_t protected_first_reg = INVALID_REG;
    for (size_t k = 0; k < M; ++k) {
        i64 v = step_vals[k];
        bool is_tf = (v == target_first);

        bool already_in = false;
        for (int r = 0; r < R; ++r) {
            if (cur_d[r] && cur_r[r] == v) {
                already_in = true;
                if (is_tf) protected_first_reg = static_cast<uint8_t>(r);
                break;
            }
        }

        u64 future_read = 0ULL;
        for (size_t m = k + 1; m < M; ++m) {
            future_read |= (1ULL << renamed[m].i) | (1ULL << renamed[m].j) | (1ULL << renamed[m].d);
        }

        uint8_t cur_d_reg = renamed[k].d;
        if (!already_in && (is_tf || k + 1 == M || v <= MEDIUM_ANCHOR_MAX || v > 1000LL)) {
            int best_r = -1;
            int64_t best_sc = std::numeric_limits<int64_t>::max();
            for (int r = 0; r < R; ++r) {
                if (r == protected_first_reg) continue;
                if (((future_read >> r) & 1ULL) != 0ULL) continue;
                int64_t sc = 0;
                if (!cur_d[r]) {
                    sc = -10000000LL + r;
                } else {
                    bool is_prot = (((protect_mask >> r) & 1ULL) != 0ULL);
                    i64 hv = cur_r[r];
                    bool dup = false;
                    for (int r2 = 0; r2 < R; ++r2) {
                        if (r2 != r && cur_d[r2] && cur_r[r2] == hv) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) sc = -1000000LL + (is_prot ? 500000LL : 0LL) + r;
                    else {
                        if (is_prot) sc += 500000LL;
                        if (hv == 1 || hv == 2) sc += 200000LL;
                        else if (hv <= 64) sc += 90000LL;
                        else if (hv <= MEDIUM_ANCHOR_MAX) sc += 40000LL;
                        else sc += 10000LL;
                        sc += r;
                    }
                }
                if (sc < best_sc) {
                    best_sc = sc;
                    best_r = r;
                }
            }
            if (best_r >= 0 && best_r != cur_d_reg) {
                renamed[k].d = static_cast<uint8_t>(best_r);
                for (size_t m = k + 1; m < M; ++m) {
                    if (renamed[m].i == cur_d_reg) renamed[m].i = static_cast<uint8_t>(best_r);
                    if (renamed[m].j == cur_d_reg) renamed[m].j = static_cast<uint8_t>(best_r);
                    if (renamed[m].d == cur_d_reg) break;
                }
                cur_d_reg = static_cast<uint8_t>(best_r);
            }
        }

        i64 check_rv = 0;
        if (!cur_d[renamed[k].i] || !cur_d[renamed[k].j] ||
            !safe_eval_op(renamed[k].op, cur_r[renamed[k].i], cur_r[renamed[k].j], p.value_limit,
                          check_rv) ||
            check_rv != v) {
            out_ops = ops;
            std::memcpy(out_regs, sim_r, 64 * sizeof(i64));
            std::memcpy(out_def, sim_d, 64 * sizeof(uint8_t));
            return ops.back().d;
        }
        cur_r[cur_d_reg] = check_rv;
        cur_d[cur_d_reg] = 1;
        if (is_tf) protected_first_reg = cur_d_reg;
    }

    out_ops = std::move(renamed);
    std::memcpy(out_regs, cur_r.data(), 64 * sizeof(i64));
    std::memcpy(out_def, cur_d.data(), 64 * sizeof(uint8_t));
    return (protected_first_reg != INVALID_REG) ? protected_first_reg : out_ops.back().d;
}

// ---------- Hub Discovery & Cluster Verification ----------

static void collect_cluster_hubs(const Puzzle& p, const i64 regs0[64], const uint8_t def0[64],
                                 const std::vector<i64>& cluster, std::vector<i64>& out_hubs) {
    out_hubs.clear();
    const size_t K = cluster.size();
    if (K < 2) return;

    auto already_in_regs = [&](i64 v) -> bool {
        for (int r = 0; r < p.registers; ++r) {
            if (def0[r] && regs0[r] == v) return true;
        }
        return false;
    };

    auto in_cluster = [&](i64 v) -> bool {
        for (i64 t : cluster)
            if (t == v) return true;
        return false;
    };

    std::vector<i64> small_shifts;
    small_shifts.push_back(0);
    for (int r = 0; r < p.registers; ++r) {
        if (def0[r] && regs0[r] >= 1 && regs0[r] <= 64) {
            small_shifts.push_back(regs0[r]);
        }
    }
    std::sort(small_shifts.begin(), small_shifts.end());
    small_shifts.erase(std::unique(small_shifts.begin(), small_shifts.end()), small_shifts.end());
    if (small_shifts.size() > 7) small_shifts.resize(7);

    struct HubCand {
        i64 h;
        double score;
    };
    std::vector<HubCand> cands;

    auto add_hub = [&](i64 h, double sc) {
        if (h < 64 || h > p.value_limit) return;
        if (already_in_regs(h) || in_cluster(h)) return;
        cands.push_back({h, sc});
    };

    i64 best_near_g = 0;
    double best_near_sc = -1.0;
    const size_t pair_lim = std::min<size_t>(K, 14);
    for (size_t i = 0; i < pair_lim; ++i) {
        for (size_t j = i + 1; j < pair_lim; ++j) {
            const i64 a = cluster[i];
            const i64 b = cluster[j];
            i64 g0 = fast_gcd(a, b);
            if (g0 >= 64) {
                int hit_cnt = 0;
                for (i64 t : cluster) {
                    if ((t % g0) == 0) ++hit_cnt;
                }
                add_hub(g0, 10.0 * hit_cnt + 2.0 * std::log2(static_cast<double>(g0)));
            }
            for (i64 s1 : small_shifts) {
                for (int sg1 = -1; sg1 <= 1; sg1 += 2) {
                    if (s1 == 0 && sg1 == 1) continue;
                    i64 av = (sg1 < 0) ? (a - s1) : (a + s1);
                    if (av < 64) continue;
                    for (i64 s2 : small_shifts) {
                        for (int sg2 = -1; sg2 <= 1; sg2 += 2) {
                            if (s2 == 0 && sg2 == 1) continue;
                            if (s1 == 0 && s2 == 0) continue;
                            i64 bv = (sg2 < 0) ? (b - s2) : (b + s2);
                            if (bv < 64) continue;
                            i64 g = fast_gcd(av, bv);
                            if (g >= 64) {
                                double sc = 12.0 + 1.8 * std::log2(static_cast<double>(g)) -
                                            ((s1 > 0) ? 2.0 : 0.0) - ((s2 > 0) ? 2.0 : 0.0);
                                if (sc > best_near_sc) {
                                    best_near_sc = sc;
                                    best_near_g = g;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (best_near_g >= 64) add_hub(best_near_g, best_near_sc);

    i64 t_min = cluster[0];
    for (i64 t : cluster)
        if (t < t_min) t_min = t;

    std::vector<i64> seeds;
    seeds.reserve(64);
    for (int d = 1; d <= 32; ++d) {
        i64 h0 = (t_min + d / 2) / d;
        if (h0 >= 64) seeds.push_back(h0);
    }
    for (size_t i = 0; i < std::min<size_t>(K, 10); ++i) {
        for (size_t j = i + 1; j < std::min<size_t>(K, 10); ++j) {
            i64 diff = (cluster[i] > cluster[j]) ? (cluster[i] - cluster[j]) : (cluster[j] - cluster[i]);
            if (diff >= 64) {
                for (int d = 1; d <= 6; ++d) {
                    i64 h0 = (diff + d / 2) / d;
                    if (h0 >= 64) seeds.push_back(h0);
                }
            }
        }
    }

    for (i64 h0 : seeds) {
        if (h0 < 64) continue;
        long double num = 0.0L;
        long double den = 0.0L;
        int matched = 0;
        for (i64 t : cluster) {
            i64 q = (t + h0 / 2) / h0;
            if (q < 1 || q > 64) continue;
            i128 qh = static_cast<i128>(q) * static_cast<i128>(h0);
            i128 err = (qh > t) ? (qh - t) : (t - qh);
            i64 tol = std::max<i64>(64, h0 / 16);
            if (err <= static_cast<i128>(tol)) {
                num += static_cast<long double>(q) * static_cast<long double>(t);
                den += static_cast<long double>(q) * static_cast<long double>(q);
                ++matched;
            }
        }
        if (matched >= 2 && den > 0.0L) {
            i64 h_ref = static_cast<i64>(std::llround(num / den));
            if (h_ref >= 64 && h_ref <= p.value_limit) {
                int exact_or_tight = 0;
                double pen = 0.0;
                for (i64 t : cluster) {
                    i64 q = (t + h_ref / 2) / h_ref;
                    if (q < 1 || q > 64) continue;
                    i128 qh = static_cast<i128>(q) * static_cast<i128>(h_ref);
                    i128 err = (qh > t) ? (qh - t) : (t - qh);
                    i64 tol = std::max<i64>(64, h_ref / 16);
                    if (err <= static_cast<i128>(tol)) {
                        ++exact_or_tight;
                        pen += (err == 0) ? 0.0 : std::log2(static_cast<double>(static_cast<i64>(err) + 1));
                    }
                }
                if (exact_or_tight >= 2) {
                    double sc = 14.0 * exact_or_tight + 1.5 * std::log2(static_cast<double>(h_ref)) - pen;
                    add_hub(h_ref, sc);
                }
            }
        }
    }

    std::sort(cands.begin(), cands.end(),
              [](const HubCand& a, const HubCand& b) { return a.score > b.score; });

    for (const auto& c : cands) {
        if (out_hubs.size() >= 3) break;
        bool dup = false;
        for (i64 ex : out_hubs) {
            if (ex == c.h) {
                dup = true;
                break;
            }
        }
        if (!dup) out_hubs.push_back(c.h);
    }
}

static bool verify_cluster_repair_ops(const Puzzle& p, const i64 regs0[64], const uint8_t def0[64],
                                      const std::vector<Instr>& ops,
                                      const std::vector<i64>& cluster) {
    const int R = p.registers;
    i64 r[64];
    uint8_t d[64];
    std::memcpy(r, regs0, sizeof(r));
    std::memcpy(d, def0, sizeof(d));

    std::vector<uint8_t> cov(cluster.size(), 0);
    size_t rem = cluster.size();
    auto mark = [&](i64 v) {
        for (size_t i = 0; i < cluster.size(); ++i) {
            if (!cov[i] && cluster[i] == v) {
                cov[i] = 1;
                --rem;
            }
        }
    };
    for (int i = 0; i < R; ++i) {
        if (d[i]) mark(r[i]);
    }
    for (const auto& ins : ops) {
        if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R) return false;
        if (!d[ins.i] || !d[ins.j]) return false;
        i64 rv = 0;
        if (!safe_eval_op(ins.op, r[ins.i], r[ins.j], p.value_limit, rv)) return false;
        r[ins.d] = rv;
        d[ins.d] = 1;
        mark(rv);
    }
    return rem == 0;
}

// ---------- UPGRADE 3: Bottom-Up Shared-Prefix Backward Collision Hub Discovery ----------

static void collect_shared_prefix_hubs(const Puzzle& p, const i64 regs0[64], const uint8_t def0[64],
                                       const std::vector<i64>& cluster, RepairContext& rctx,
                                       std::vector<i64>& out_hubs) {
    out_hubs.clear();
    const size_t K = cluster.size();
    if (K < 2 || K > 6) return;

    if (!rctx.init_from_snapshot(regs0, def0, 0ULL, cluster[0], true, R2Table::MAX_ENTRIES / 2)) {
        return;
    }

    const i64 vl = p.value_limit;
    const i128 vl128 = static_cast<i128>(vl);
    const size_t NV = rctx.pvals.size();
    static constexpr size_t MAX_ANC_PER_TARGET = 512;

    std::vector<i64> r1_small_divs;
    for (int d = 2; d <= 16; ++d) {
        if (rctx.pool_map.find(d) == nullptr && rctx.r1_find_fast(d) != nullptr) {
            r1_small_divs.push_back(d);
        }
    }

    struct CollStat {
        uint8_t hit_mask = 0;
        uint8_t hit_count = 0;
        uint16_t sum_dist = 0;
        bool is_target = false;
    };
    std::unordered_map<i64, CollStat> coll;
    coll.reserve(K * 256);

    auto in_cluster = [&](i64 v) -> bool {
        for (i64 t : cluster) {
            if (t == v) return true;
        }
        return false;
    };

    for (size_t ti = 0; ti < K; ++ti) {
        const i64 T = cluster[ti];
        std::unordered_map<i64, uint8_t> anc;
        anc.reserve(MAX_ANC_PER_TARGET * 2);
        anc[T] = 0;

        std::vector<i64> layers[4];
        layers[0].push_back(T);

        auto try_add = [&](i64 h, uint8_t nd) {
            if (nd > 3 || h < 2 || h > vl) return;
            if (rctx.pool_map.find(h) != nullptr) return;
            auto it = anc.find(h);
            if (it != anc.end()) {
                if (nd < it->second) it->second = nd;
                return;
            }
            if (anc.size() >= MAX_ANC_PER_TARGET) return;
            anc.emplace(h, nd);
            layers[nd].push_back(h);
        };

        for (uint8_t d = 0; d < 3; ++d) {
            auto& cur = layers[d];
            if (cur.empty()) continue;
            if (cur.size() > 1) {
                std::sort(cur.begin(), cur.end());
                cur.erase(std::unique(cur.begin(), cur.end()), cur.end());
            }
            const size_t expand_cap = (d == 0) ? 1 : ((d == 1) ? 48 : 64);
            if (cur.size() > expand_cap) {
                // Keep smallest (most reduced) ancestors + evenly strided sample
                std::vector<i64> sel;
                sel.reserve(expand_cap);
                const size_t n_small = expand_cap * 3 / 4;
                for (size_t i = 0; i < n_small; ++i) sel.push_back(cur[i]);
                const size_t rem_s = expand_cap - n_small;
                const size_t span = cur.size() - n_small;
                for (size_t k = 0; k < rem_s; ++k) {
                    sel.push_back(cur[n_small + (k * span) / rem_s]);
                }
                cur = std::move(sel);
            }

            for (i64 x : cur) {
                if (anc.size() >= MAX_ANC_PER_TARGET) break;

                // 1) Exact division x / m (m in V, m >= 2)
                for (uint8_t mi : rctx.sorted_m_ge2_slots) {
                    const i64 m = rctx.pvals[mi];
                    if (m > x) break;
                    i64 q, rem;
                    rctx.pfast[mi].divmod(x, q, rem);
                    if (rem == 0 && q >= 2) try_add(q, static_cast<uint8_t>(d + 1));
                }

                // 2) 2-op (x +- r) / m via two_plus / two_minus (when d <= 1)
                if (d <= 1 && anc.size() < MAX_ANC_PER_TARGET) {
                    for (uint8_t mi : rctx.sorted_m_ge2_slots) {
                        const i64 m = rctx.pvals[mi];
                        if (m > x + rctx.d_max) break;
                        i64 q0, rem;
                        rctx.pfast[mi].divmod(x, q0, rem);

                        u64 pm = rctx.two_plus[mi].find_mask(rem);
                        while (pm) {
                            int ri = __builtin_ctzll(pm);
                            pm &= (pm - 1ULL);
                            const i64 r = rctx.pvals[ri];
                            if (x > r) {
                                const i64 h = (x - r) / m;
                                if (h >= 2) try_add(h, static_cast<uint8_t>(d + 2));
                            }
                        }

                        u64 mm = rctx.two_minus[mi].find_mask(rem);
                        while (mm) {
                            int ri = __builtin_ctzll(mm);
                            mm &= (mm - 1ULL);
                            const i64 r = rctx.pvals[ri];
                            if (static_cast<i128>(x) + static_cast<i128>(r) <= vl128) {
                                const i64 h = (x + r) / m;
                                if (h >= 2) try_add(h, static_cast<uint8_t>(d + 2));
                            }
                        }
                    }
                    // Also small d in R1 (2..16) dividing x exactly
                    for (i64 sd : r1_small_divs) {
                        if (sd <= x && (x % sd) == 0) {
                            try_add(x / sd, static_cast<uint8_t>(d + 2));
                        }
                    }
                }

                // 3) Exact-division backward step: x * sd <= vl (sd in V_small)
                for (uint8_t ssl : rctx.sorted_small_d_slots) {
                    const i64 sd = rctx.pvals[ssl];
                    i128 prod = static_cast<i128>(x) * static_cast<i128>(sd);
                    if (prod > vl128) break;
                    try_add(static_cast<i64>(prod), static_cast<uint8_t>(d + 1));
                }

                // 4) Additive / subtractive |x - P| and x + P <= vl
                const size_t add_budget = (d == 0) ? NV : std::min<size_t>(NV, 18);
                for (size_t idx = 0; idx < add_budget && anc.size() < MAX_ANC_PER_TARGET; ++idx) {
                    const i64 P = rctx.pvals[rctx.sorted_all_slots[idx]];
                    if (x > P) try_add(x - P, static_cast<uint8_t>(d + 1));
                    else if (P > x) try_add(P - x, static_cast<uint8_t>(d + 1));
                    if (static_cast<i128>(x) + static_cast<i128>(P) <= vl128) {
                        try_add(x + P, static_cast<uint8_t>(d + 1));
                    }
                }
            }
        }

        const uint8_t tbit = static_cast<uint8_t>(1U << ti);
        for (const auto& kv : anc) {
            auto& st = coll[kv.first];
            if ((st.hit_mask & tbit) == 0) {
                st.hit_mask |= tbit;
                ++st.hit_count;
                st.sum_dist = static_cast<uint16_t>(st.sum_dist + kv.second);
                if (in_cluster(kv.first)) st.is_target = true;
            }
        }
    }

    struct ScoredHub {
        i64 h;
        uint8_t hits;
        bool is_target;
        double score;
    };
    std::vector<ScoredHub> cands;
    cands.reserve(128);
    for (const auto& kv : coll) {
        const auto& st = kv.second;
        if (st.hit_count < 2) continue;
        const i64 h = kv.first;
        if (h < 2 || h > vl || rctx.pool_map.find(h) != nullptr) continue;
        const double bl = static_cast<double>(bitlen64(h));
        const double avg_d = static_cast<double>(st.sum_dist) / static_cast<double>(st.hit_count);
        const int c2 = rctx.fast_cost_le2(h);
        const double est_build = (c2 <= 2) ? static_cast<double>(c2) : std::min(12.0, 2.5 + bl * 0.25);
        // Positive net savings heuristic: reusing h across (hits - 1) extra targets saves ~est_build
        double sc = static_cast<double>(st.hit_count - 1) * (2.5 + 0.4 * bl + 0.5 * est_build) -
                    0.8 * avg_d + (st.is_target ? 5.0 : 0.0);
        if (h >= 16) sc += 2.0;
        cands.push_back({h, st.hit_count, st.is_target, sc});
    }

    if (cands.empty()) return;
    std::sort(cands.begin(), cands.end(), [](const ScoredHub& a, const ScoredHub& b) {
        if (std::fabs(a.score - b.score) > 1e-9) return a.score > b.score;
        if (a.hits != b.hits) return a.hits > b.hits;
        return a.h > b.h;
    });

    // Keep top 3 hubs, ensuring at least 1 non-target shared ancestor if available.
    bool has_non_target = false;
    for (const auto& c : cands) {
        if (out_hubs.size() >= 3) break;
        if (out_hubs.size() == 2 && !has_non_target && c.is_target) continue;
        out_hubs.push_back(c.h);
        if (!c.is_target) has_non_target = true;
    }
    if (out_hubs.size() < 3) {
        for (const auto& c : cands) {
            if (out_hubs.size() >= 3) break;
            bool dup = false;
            for (i64 ex : out_hubs) {
                if (ex == c.h) {
                    dup = true;
                    break;
                }
            }
            if (!dup) out_hubs.push_back(c.h);
        }
    }
}

// ---------- Multi-Target Cluster Repair & Diverse ILS Rebuild Engine ----------

template <typename TimeFn>
static bool cluster_repair_at_end(const Puzzle& p, const i64 regs0[64], const uint8_t def0[64],
                                  const std::vector<i64>& cluster, int budget,
                                  RepairContext& rctx, int beam_w, u64 perm_seed,
                                  TimeFn&& elapsed_sec, double deadline_sec,
                                  std::vector<Instr>& out_ops,
                                  bool ils_diverse_mode = false,
                                  bool enable_shared_prefix = true) {
    out_ops.clear();
    if (budget < 0 || cluster.empty()) return false;
    const int R = p.registers;

    int best_total = budget + 1;
    std::vector<Instr> best_ops;

    auto accept_seq = [&](std::vector<Instr>&& seq) {
        if (static_cast<int>(seq.size()) >= best_total) return;
        if (verify_cluster_repair_ops(p, regs0, def0, seq, cluster)) {
            best_total = static_cast<int>(seq.size());
            best_ops = std::move(seq);
        }
    };

    auto reg_has_val = [&](const i64 r[64], const uint8_t d[64], i64 v) -> int {
        for (int i = 0; i < R; ++i) {
            if (d[i] && r[i] == v) return i;
        }
        return -1;
    };

    u64 rng = splitmix64(perm_seed ^ hash_i64_vec(cluster));
    auto next_rand = [&]() -> u64 {
        rng = splitmix64(rng);
        return rng;
    };

    // Randomized or deterministic greedy-cheapest-next with zero-waste intermediate harvesting
    auto run_greedy_from = [&](const i64 start_r[64], const uint8_t start_d[64],
                               const std::vector<Instr>& prefix_ops, u64 init_prot_mask,
                               bool deep_mode, bool randomized_pick) {
        if (static_cast<int>(prefix_ops.size()) >= best_total) return;
        i64 cur_r[64];
        uint8_t cur_d[64];
        std::memcpy(cur_r, start_r, sizeof(cur_r));
        std::memcpy(cur_d, start_d, sizeof(cur_d));

        std::vector<Instr> cur_ops = prefix_ops;
        u64 prot_mask = init_prot_mask;

        std::vector<i64> rem;
        rem.reserve(cluster.size());
        for (i64 t : cluster) {
            if (reg_has_val(cur_r, cur_d, t) < 0) rem.push_back(t);
        }
        if (rem.empty()) {
            accept_seq(std::move(cur_ops));
            return;
        }

        const int eff_bw =
            deep_mode ? std::min(beam_w, ils_diverse_mode
                                             ? ((cluster.size() <= 4) ? 550 : 380)
                                             : ((cluster.size() <= 4) ? beam_w : 600))
                      : std::min(beam_w, 280);
        const size_t r2_cap =
            (deep_mode && (!ils_diverse_mode || cluster.size() <= 5)) ? R2Table::MAX_ENTRIES
                                                                      : (R2Table::MAX_ENTRIES / 2);

        int step_num = 0;
        while (!rem.empty()) {
            if (elapsed_sec() >= deadline_sec) return;
            const int rem_bud = best_total - 1 - static_cast<int>(cur_ops.size());
            if (rem_bud <= 0) return;

            if (!rctx.init_from_snapshot(cur_r, cur_d, 0ULL, rem[0], true, r2_cap, prot_mask)) {
                return;
            }
            const bool allow_cluster_q2 = (!ils_diverse_mode) && deep_mode && (rem.size() <= 3);
            if (allow_cluster_q2 && rem.size() >= 2 && rem_bud >= 5) {
                rctx.prepare_q2_for_targets(rem);
            }

            struct CandChoice {
                size_t idx;
                int cost;
                std::vector<Instr> ops;
            };
            std::vector<CandChoice> choices;
            choices.reserve(rem.size());

            int best_c = rem_bud + 1;
            const int fast_bw = std::min(beam_w, ils_diverse_mode ? 200 : 240);
            for (size_t i = 0; i < rem.size(); ++i) {
                if (elapsed_sec() >= deadline_sec) return;
                const int slack = (randomized_pick && rem.size() >= 2) ? 1 : 0;
                const int cap_i = std::min(rem_bud, best_c - 1 + slack);
                if (cap_i < 0) continue;
                std::vector<Instr> t_ops;
                bool use_deep_direct = deep_mode && (rem.size() <= (ils_diverse_mode ? 2 : 3));
                if (rctx.repair_target(rem[i], cap_i, use_deep_direct,
                                       use_deep_direct ? eff_bw : fast_bw, t_ops,
                                       allow_cluster_q2)) {
                    int c = static_cast<int>(t_ops.size());
                    if (c < best_c) best_c = c;
                    choices.push_back({i, c, std::move(t_ops)});
                    if (!randomized_pick && best_c <= 1) break;
                }
            }

            if (deep_mode && rem.size() > (ils_diverse_mode ? 2 : 3) && best_c > 2 &&
                !choices.empty() && elapsed_sec() < deadline_sec) {
                std::sort(choices.begin(), choices.end(),
                          [](const CandChoice& a, const CandChoice& b) { return a.cost < b.cost; });
                const size_t n_deep = std::min<size_t>(choices.size(), ils_diverse_mode ? 2 : 3);
                for (size_t k = 0; k < n_deep && elapsed_sec() < deadline_sec; ++k) {
                    const int cap_i = std::min(rem_bud, choices[k].cost - 1);
                    if (cap_i < 1) continue;
                    std::vector<Instr> t_ops;
                    if (rctx.repair_target(rem[choices[k].idx], cap_i, true, eff_bw, t_ops,
                                           false)) {
                        int c = static_cast<int>(t_ops.size());
                        if (c < choices[k].cost) {
                            choices[k].cost = c;
                            choices[k].ops = std::move(t_ops);
                            if (c < best_c) best_c = c;
                        }
                    }
                }
            }

            if (choices.empty()) return;
            std::sort(choices.begin(), choices.end(), [&](const CandChoice& a, const CandChoice& b) {
                if (a.cost != b.cost) return a.cost < b.cost;
                return rem[a.idx] < rem[b.idx];
            });

            size_t pick_pos = 0;
            if (randomized_pick && choices.size() >= 2 &&
                choices[1].cost <= choices[0].cost + 1 &&
                (step_num == 0 || (next_rand() % 3ULL) == 0ULL)) {
                size_t pool_top = 1;
                while (pool_top < choices.size() && pool_top < 3 &&
                       choices[pool_top].cost <= choices[0].cost + 1) {
                    ++pool_top;
                }
                pick_pos = static_cast<size_t>(next_rand() % pool_top);
            }
            ++step_num;

            const size_t best_ti = choices[pick_pos].idx;
            const i64 chosen_t = rem[best_ti];
            std::vector<Instr> harv_ops;
            i64 next_r[64];
            uint8_t next_d[64];
            uint8_t treg = harvest_ops_at_end(p, cur_r, cur_d, choices[pick_pos].ops, chosen_t,
                                              prot_mask, harv_ops, next_r, next_d);
            if (treg == INVALID_REG) return;

            cur_ops.insert(cur_ops.end(), harv_ops.begin(), harv_ops.end());
            std::memcpy(cur_r, next_r, sizeof(cur_r));
            std::memcpy(cur_d, next_d, sizeof(cur_d));
            prot_mask |= (1ULL << treg);

            std::vector<i64> next_rem;
            for (size_t i = 0; i < rem.size(); ++i) {
                if (i == best_ti) continue;
                if (reg_has_val(cur_r, cur_d, rem[i]) < 0) next_rem.push_back(rem[i]);
            }
            rem = std::move(next_rem);
            if (static_cast<int>(cur_ops.size()) >= best_total) return;
        }
        accept_seq(std::move(cur_ops));
    };

    auto run_ordered = [&](const std::vector<i64>& order, bool deep_mode) {
        i64 cur_r[64];
        uint8_t cur_d[64];
        std::memcpy(cur_r, regs0, sizeof(cur_r));
        std::memcpy(cur_d, def0, sizeof(cur_d));

        std::vector<Instr> cur_ops;
        u64 prot_mask = 0ULL;
        const int eff_bw = deep_mode ? std::min(beam_w, 600) : std::min(beam_w, 280);
        const size_t r2_cap = deep_mode ? R2Table::MAX_ENTRIES : (R2Table::MAX_ENTRIES / 2);

        for (size_t oi = 0; oi < order.size(); ++oi) {
            if (elapsed_sec() >= deadline_sec) return;
            const i64 T = order[oi];
            if (reg_has_val(cur_r, cur_d, T) >= 0) continue;
            const int rem_bud = best_total - 1 - static_cast<int>(cur_ops.size());
            if (rem_bud <= 0) return;

            if (!rctx.init_from_snapshot(cur_r, cur_d, 0ULL, T, true, r2_cap, prot_mask)) return;
            std::vector<Instr> t_ops;
            if (!rctx.repair_target(T, rem_bud, deep_mode, eff_bw, t_ops)) return;

            std::vector<Instr> harv_ops;
            i64 next_r[64];
            uint8_t next_d[64];
            uint8_t treg = harvest_ops_at_end(p, cur_r, cur_d, t_ops, T, prot_mask, harv_ops,
                                              next_r, next_d);
            if (treg == INVALID_REG) return;
            cur_ops.insert(cur_ops.end(), harv_ops.begin(), harv_ops.end());
            std::memcpy(cur_r, next_r, sizeof(cur_r));
            std::memcpy(cur_d, next_d, sizeof(cur_d));
            prot_mask |= (1ULL << treg);
            if (static_cast<int>(cur_ops.size()) >= best_total) return;
        }
        accept_seq(std::move(cur_ops));
    };

    // Helper to evaluate a candidate hub H (either shared non-target ancestor or target-in-C)
    auto try_materialize_hub = [&](i64 H, int hub_bw) {
        if (elapsed_sec() >= deadline_sec || best_total < 4) return;
        bool h_in_c = false;
        for (i64 t : cluster) {
            if (t == H) {
                h_in_c = true;
                break;
            }
        }
        int other_cnt = static_cast<int>(cluster.size()) - (h_in_c ? 1 : 0);
        int hub_bud = best_total - 1 - other_cnt;
        if (hub_bud < 1) return;
        if (!rctx.init_from_snapshot(regs0, def0, 0ULL, H, true, R2Table::MAX_ENTRIES)) return;
        std::vector<Instr> ops_h;
        if (!rctx.repair_target(H, hub_bud, true, hub_bw, ops_h, false)) return;
        std::vector<Instr> ops_h_harv;
        i64 regs_h[64];
        uint8_t def_h[64];
        uint8_t reg_h =
            harvest_ops_at_end(p, regs0, def0, ops_h, H, 0ULL, ops_h_harv, regs_h, def_h);
        if (reg_h == INVALID_REG) return;
        if (static_cast<int>(ops_h_harv.size()) + other_cnt >= best_total) return;
        run_greedy_from(regs_h, def_h, ops_h_harv, (1ULL << reg_h), cluster.size() <= 4, false);
    };

    if (ils_diverse_mode) {
        // ILS diverse rebuild: randomized greedy-cheapest-next + shared-prefix & latent hubs + random perm
        run_greedy_from(regs0, def0, {}, 0ULL, true, true);
        if (enable_shared_prefix && elapsed_sec() < deadline_sec && cluster.size() >= 2 &&
            cluster.size() <= 6 && best_total >= 4) {
            std::vector<i64> sp_hubs;
            collect_shared_prefix_hubs(p, regs0, def0, cluster, rctx, sp_hubs);
            for (size_t hi = 0; hi < std::min<size_t>(sp_hubs.size(), 2) && elapsed_sec() < deadline_sec;
                 ++hi) {
                try_materialize_hub(sp_hubs[hi], std::min(beam_w, 400));
            }
        }
        if (elapsed_sec() < deadline_sec && cluster.size() >= 3 && best_total >= 4) {
            std::vector<i64> hubs;
            collect_cluster_hubs(p, regs0, def0, cluster, hubs);
            for (size_t hi = 0; hi < std::min<size_t>(hubs.size(), 2) && elapsed_sec() < deadline_sec;
                 ++hi) {
                try_materialize_hub(hubs[hi], std::min(beam_w, 400));
            }
        }
        if (elapsed_sec() < deadline_sec && best_ops.empty() && cluster.size() >= 2) {
            std::vector<i64> perm = cluster;
            for (size_t i = perm.size() - 1; i > 0; --i) {
                size_t j = static_cast<size_t>(next_rand() % (i + 1));
                std::swap(perm[i], perm[j]);
            }
            run_ordered(perm, false);
        }
    } else {
        run_greedy_from(regs0, def0, {}, 0ULL, true, false);
        if (enable_shared_prefix && elapsed_sec() < deadline_sec && cluster.size() >= 2 &&
            cluster.size() <= 6 && best_total >= 4) {
            std::vector<i64> sp_hubs;
            collect_shared_prefix_hubs(p, regs0, def0, cluster, rctx, sp_hubs);
            for (size_t hi = 0; hi < std::min<size_t>(sp_hubs.size(), 3) && elapsed_sec() < deadline_sec;
                 ++hi) {
                try_materialize_hub(sp_hubs[hi], std::min(beam_w, 450));
            }
        }
        if (elapsed_sec() < deadline_sec && cluster.size() >= 2) {
            std::vector<i64> asc = cluster;
            std::sort(asc.begin(), asc.end());
            run_ordered(asc, cluster.size() <= 4);
            if (elapsed_sec() < deadline_sec && cluster.size() <= 5) {
                std::vector<i64> desc = asc;
                std::reverse(desc.begin(), desc.end());
                run_ordered(desc, cluster.size() <= 3);
            }
        }
        if (elapsed_sec() < deadline_sec && cluster.size() >= 2 && best_total >= 4) {
            std::vector<i64> hubs;
            collect_cluster_hubs(p, regs0, def0, cluster, hubs);
            for (size_t hi = 0; hi < std::min<size_t>(hubs.size(), 2) && elapsed_sec() < deadline_sec;
                 ++hi) {
                try_materialize_hub(hubs[hi], std::min(beam_w, 450));
            }
        }
    }

    if (best_total <= budget) {
        out_ops = std::move(best_ops);
        return true;
    }
    return false;
}

// ---------- Kick #4: Full Basin Perturbation (Fresh Anti-Collision Seed + Latent Hub Growing Pool) ----------

template <typename TimeFn>
static bool run_full_basin_perturbation(const Puzzle& p, const std::vector<i64>& req_targets,
                                        size_t best_len, RepairContext& rctx,
                                        const OptConfig& cfg, u64 seed_rng,
                                        TimeFn&& elapsed_sec, double deadline_sec,
                                        std::vector<Instr>& out_prog) {
    out_prog.clear();
    const int R = p.registers;
    const int n_sv = static_cast<int>(p.starting_values.size());
    if (R < 10 || req_targets.empty()) return false;

    i64 cur_r[64];
    uint8_t cur_d[64];
    std::memset(cur_r, 0, sizeof(cur_r));
    std::memset(cur_d, 0, sizeof(cur_d));
    std::unordered_set<i64> have;
    have.reserve(128);
    for (int i = 0; i < n_sv; ++i) {
        cur_r[i] = p.starting_values[i];
        cur_d[i] = 1;
        have.insert(p.starting_values[i]);
    }

    std::vector<Instr> seed_ops;
    seed_ops.reserve(24);
    int next_r = n_sv;

    auto emit_seed = [&](uint8_t op, int ra, int rb) -> bool {
        if (next_r >= R - 4) return false;
        i64 rv = 0;
        if (!safe_eval_op(op, cur_r[ra], cur_r[rb], p.value_limit, rv)) return false;
        if (have.count(rv)) return false;
        seed_ops.push_back({op, static_cast<uint8_t>(ra), static_cast<uint8_t>(rb),
                            static_cast<uint8_t>(next_r)});
        cur_r[next_r] = rv;
        cur_d[next_r] = 1;
        have.insert(rv);
        ++next_r;
        return true;
    };

    // Ensure 1 is present (if missing and vl >= 1)
    if (!have.count(1) && n_sv > 0) emit_seed(OP_DIV, 0, 0);

    // Build randomized odd-diverse anti-collision seed (12..18 ops)
    u64 rng = splitmix64(seed_rng);
    const int k_seed = 12 + static_cast<int>(rng % 7ULL);
    for (int s = 0; s < k_seed && next_r < R - 6; ++s) {
        struct SeedCand {
            uint8_t op;
            int a;
            int b;
            i64 val;
            double score;
        };
        std::vector<SeedCand> scands;
        scands.reserve(256);
        for (int i = 0; i < next_r; ++i) {
            for (int j = i; j < next_r; ++j) {
                i64 a = cur_r[i], b = cur_r[j];
                auto add_sc = [&](uint8_t op, int ra, int rb) {
                    i64 rv = 0;
                    if (!safe_eval_op(op, cur_r[ra], cur_r[rb], p.value_limit, rv)) return;
                    if (have.count(rv) || rv > 500000LL) return;
                    double sc = 0.0;
                    if ((rv & 1LL) != 0LL) sc += 3.0;
                    if (rv >= 3 && rv <= 64) sc += 5.0;
                    else if (rv > 64 && rv <= 4096) sc += 6.0;
                    else if (rv > 4096 && rv <= 100000LL) sc += 4.5;
                    else sc += 2.0;
                    if (is_small_prime64(rv)) sc += 3.5;
                    rng = splitmix64(rng);
                    sc += static_cast<double>(rng & 1023ULL) / 256.0;
                    scands.push_back({op, ra, rb, rv, sc});
                };
                add_sc(OP_ADD, i, j);
                if (a >= 2 && b >= 2) add_sc(OP_MUL, i, j);
                if (a > b) add_sc(OP_SUB, i, j);
                else if (b > a) add_sc(OP_SUB, j, i);
            }
        }
        if (scands.empty()) break;
        std::sort(scands.begin(), scands.end(),
                  [](const SeedCand& x, const SeedCand& y) { return x.score > y.score; });
        size_t pick = static_cast<size_t>(splitmix64(rng) % std::min<size_t>(scands.size(), 4));
        emit_seed(scands[pick].op, scands[pick].a, scands[pick].b);
    }

    // Rebuild all req_targets from this fresh seed via cluster_repair_at_end (budget = best_len + 8)
    const int rem_bud = static_cast<int>(best_len) + 8 - static_cast<int>(seed_ops.size());
    if (rem_bud <= 0) return false;

    std::vector<Instr> tail_ops;
    if (!cluster_repair_at_end(p, cur_r, cur_d, req_targets, rem_bud, rctx,
                               std::min(cfg.beam_w, 400), seed_rng, elapsed_sec, deadline_sec,
                               tail_ops, true, cfg.enable_shared_prefix)) {
        return false;
    }

    std::vector<Instr> full = std::move(seed_ops);
    full.insert(full.end(), tail_ops.begin(), tail_ops.end());
    full = run_cleanup_pass1(p, full, cfg);
    if (full.size() <= best_len + ILS_TEMP_SLACK && verify_program(p, full)) {
        out_prog = std::move(full);
        return true;
    }
    return false;
}

// ---------- Main Puzzle Post-Optimizer (LNS v6 Super: Pass 1 -> Polish -> Adaptive Seeded ILS) ----------

static std::vector<Instr> optimize_puzzle(const Puzzle& p, const std::vector<Instr>& orig_prog,
                                          const OptConfig& cfg, bool skip_initial_polish = false) {
    if (orig_prog.empty() || !verify_program(p, orig_prog)) {
        return orig_prog;
    }

    const auto t_start = std::chrono::steady_clock::now();
    auto elapsed_sec = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    get_thread_factor_cache().clear();
    get_thread_q2_table().invalidate();

    const u64 puz_seed = splitmix64(cfg.seed ^ splitmix64(hash_puzzle_u64(p) ^ 0x517cc1b727220a95ULL));

    std::vector<i64> sv_sorted = p.starting_values;
    std::sort(sv_sorted.begin(), sv_sorted.end());
    sv_sorted.erase(std::unique(sv_sorted.begin(), sv_sorted.end()), sv_sorted.end());

    std::vector<i64> req_targets;
    for (i64 t : p.targets) {
        if (!std::binary_search(sv_sorted.begin(), sv_sorted.end(), t)) {
            req_targets.push_back(t);
        }
    }
    std::sort(req_targets.begin(), req_targets.end());
    req_targets.erase(std::unique(req_targets.begin(), req_targets.end()), req_targets.end());

    // Verified global best P_best (strictly <= orig_prog.size() invariant).
    std::vector<Instr> best_prog = orig_prog;

    {
        std::vector<Instr> p1 = run_cleanup_pass1(p, best_prog, cfg);
        accept_if_shorter(p, best_prog, p1);
    }

    if (req_targets.empty() || best_prog.size() <= 1 || p.registers < 3) {
        return (best_prog.size() < orig_prog.size() && verify_program(p, best_prog)) ? best_prog
                                                                                     : orig_prog;
    }

    const int max_repair_cost = 18;
    RepairContext rctx(p, cfg.beam_w, max_repair_cost, get_thread_r2_table(),
                       get_thread_mod_bucket_table(), get_thread_q2_table(),
                       cfg.enable_mod_buckets, cfg.enable_inbeam_div,
                       cfg.enable_linear3, cfg.enable_q2);

    struct TargetCostInfo {
        i64 target;
        int excl_cost;
        double marg_cost;
        size_t orig_t_hint;
    };

    auto compute_target_costs = [&](const std::vector<Instr>& prog) -> std::vector<TargetCostInfo> {
        SsaAnalysis ana = analyze_ssa_structure(p, prog, req_targets);
        std::vector<TargetCostInfo> infos;
        infos.reserve(req_targets.size());
        const size_t L = prog.size();
        for (size_t ti = 0; ti < req_targets.size(); ++ti) {
            i64 T = req_targets[ti];
            std::vector<uint8_t> keep;
            std::vector<Instr> p_prime = run_dce_excluding_one(p, prog, T, &keep);
            int excl = static_cast<int>(L) - static_cast<int>(p_prime.size());
            size_t last_rem = L;
            for (size_t k = L; k > 0; --k) {
                if (!keep[k - 1]) {
                    last_rem = k - 1;
                    break;
                }
            }
            size_t mapped_t = 0;
            for (size_t k = 0; k < last_rem && k < L; ++k) {
                if (keep[k]) ++mapped_t;
            }
            double mc = ana.valid ? ana.target_marg[ti] : static_cast<double>(excl);
            infos.push_back({T, excl, mc, mapped_t});
        }
        std::sort(infos.begin(), infos.end(), [](const TargetCostInfo& a, const TargetCostInfo& b) {
            if (a.excl_cost != b.excl_cost) return a.excl_cost > b.excl_cost;
            if (std::fabs(a.marg_cost - b.marg_cost) > 1e-6) return a.marg_cost > b.marg_cost;
            return a.target > b.target;
        });
        return infos;
    };

    // Helper: update working state `work` whenever strictly shorter than `work`,
    // and update verified global best `best_prog` ONLY when strictly shorter than `best_prog`!
    auto commit_into_work = [&](std::vector<Instr>& work, const std::vector<Instr>& raw_cand) -> bool {
        if (raw_cand.size() >= work.size()) return false;
        std::vector<Instr> cleaned = run_cleanup_pass1(p, raw_cand, cfg);
        if (cleaned.size() >= work.size() || !verify_program(p, cleaned)) return false;

        std::vector<Instr> repacked =
            run_ssa_cse_and_reschedule(p, cleaned, cfg.enable_resched, true);
        if (verify_program(p, repacked) && repacked.size() <= cleaned.size()) {
            work = std::move(repacked);
        } else {
            work = std::move(cleaned);
        }
        if (work.size() < best_prog.size() && verify_program(p, work)) {
            best_prog = work;
        }
        return true;
    };

    // ---------- Local Polish Sub-Passes operating on any working state `work` ----------

    auto run_pass1a_on = [&](std::vector<Instr>& work, double deadline_sec, int max_cands,
                             int bw_cap, int round_idx,
                             std::unordered_set<u64>& tried_sigs) -> bool {
        bool any_imp = false;
        const int n_sv = static_cast<int>(p.starting_values.size());
        const size_t NT = req_targets.size();

        for (int restart = 0; restart < 4 && elapsed_sec() < deadline_sec; ++restart) {
            const size_t L = work.size();
            if (L < 3) break;

            SsaAnalysis ana = analyze_ssa_structure(p, work, req_targets);
            if (!ana.valid) break;
            const int N = static_cast<int>(ana.nodes.size());

            struct ConeCand {
                size_t k;
                std::vector<i64> affected;
                std::vector<Instr> p_base;
                int saved_ops;
                double score;
                u64 sig;
            };
            std::unordered_map<u64, ConeCand> best_by_aff;
            best_by_aff.reserve(128);

            std::vector<uint8_t> in_cone(N, 0);
            std::vector<int> q_bfs;
            q_bfs.reserve(N);

            bool free_dce = false;
            for (size_t k = 0; k < L; ++k) {
                const int u0 = n_sv + static_cast<int>(k);
                std::fill(in_cone.begin(), in_cone.end(), 0);
                q_bfs.clear();
                in_cone[u0] = 1;
                q_bfs.push_back(u0);
                for (size_t qi = 0; qi < q_bfs.size(); ++qi) {
                    for (int nxt : ana.fwd_adj[q_bfs[qi]]) {
                        if (!in_cone[nxt]) {
                            in_cone[nxt] = 1;
                            q_bfs.push_back(nxt);
                        }
                    }
                }

                std::vector<i64> affected;
                affected.reserve(8);
                bool too_many = false;
                for (size_t ti = 0; ti < NT; ++ti) {
                    if (ana.target_nodes[ti].empty()) continue;
                    bool all_in = true;
                    for (int tn : ana.target_nodes[ti]) {
                        if (!in_cone[tn]) {
                            all_in = false;
                            break;
                        }
                    }
                    if (all_in) {
                        affected.push_back(req_targets[ti]);
                        if (affected.size() > 6) {
                            too_many = true;
                            break;
                        }
                    }
                }
                if (too_many) continue;

                std::vector<Instr> p_nocone;
                p_nocone.reserve(L);
                for (size_t m = 0; m < L; ++m) {
                    if (!in_cone[n_sv + static_cast<int>(m)]) p_nocone.push_back(work[m]);
                }

                if (affected.empty()) {
                    if (commit_into_work(work, p_nocone)) {
                        any_imp = true;
                        free_dce = true;
                        tried_sigs.clear();
                        break;
                    }
                    continue;
                }

                std::vector<Instr> p_base = run_dce_excluding_set(p, p_nocone, affected, nullptr);
                const int saved = static_cast<int>(L) - static_cast<int>(p_base.size());
                const size_t n_aff = affected.size();
                if (n_aff == 1 && saved < 3) continue;
                if (n_aff >= 2 && saved < 4) continue;
                if (!verify_program_excluding_set(p, p_base, affected)) continue;

                bool is_locked_t = false;
                double tmarg = 0.0;
                if (ana.nodes[u0].is_target) {
                    auto it = std::lower_bound(req_targets.begin(), req_targets.end(), ana.nodes[u0].val);
                    if (it != req_targets.end() && *it == ana.nodes[u0].val) {
                        size_t ti = static_cast<size_t>(it - req_targets.begin());
                        tmarg = ana.target_marg[ti];
                        if (ana.target_excl[ti] == 0 && n_aff >= 2) is_locked_t = true;
                    }
                }

                u64 aff_h = hash_i64_vec(affected);
                u64 sig = splitmix64(aff_h ^ static_cast<u64>(saved) * 0x9e3779b97f4a7c15ULL);
                if (tried_sigs.count(sig)) continue;

                double size_bonus = (n_aff == 2) ? 3.5 : ((n_aff == 3) ? 2.8 : ((n_aff == 4) ? 2.0 : 0.8));
                double sc = (is_locked_t ? (6.0 + 0.7 * tmarg) : 0.0) + size_bonus +
                            static_cast<double>(saved) / static_cast<double>(n_aff) +
                            0.08 * static_cast<double>(saved) + ((k * 3 < L) ? 0.5 : 0.0);

                auto it = best_by_aff.find(aff_h);
                if (it == best_by_aff.end() || saved > it->second.saved_ops ||
                    (saved == it->second.saved_ops && sc > it->second.score)) {
                    best_by_aff[aff_h] = {k, std::move(affected), std::move(p_base), saved, sc, sig};
                }
            }
            if (free_dce) continue;

            std::vector<ConeCand> cands;
            cands.reserve(best_by_aff.size());
            for (auto& kv : best_by_aff) cands.push_back(std::move(kv.second));
            std::sort(cands.begin(), cands.end(), [](const ConeCand& a, const ConeCand& b) {
                if (std::fabs(a.score - b.score) > 1e-9) return a.score > b.score;
                if (a.saved_ops != b.saved_ops) return a.saved_ops > b.saved_ops;
                return a.k < b.k;
            });
            if (static_cast<int>(cands.size()) > max_cands) cands.resize(static_cast<size_t>(max_cands));

            bool mutated = false;
            for (const auto& c : cands) {
                if (elapsed_sec() >= deadline_sec) break;
                tried_sigs.insert(c.sig);

                TimelineInfo tl;
                if (!build_timeline(p, c.p_base, tl)) continue;
                const size_t L_base = c.p_base.size();

                if (c.affected.size() == 1) {
                    const i64 T = c.affected[0];
                    auto cps = select_checkpoints(p, tl, T, std::min(c.k, L_base), 4);
                    int best_rep = c.saved_ops;
                    size_t best_t = L_base;
                    std::vector<Instr> best_ops;
                    bool ok = false;
                    for (size_t cpi = 0; cpi < cps.size(); ++cpi) {
                        if (best_rep <= 1 || elapsed_sec() >= deadline_sec) break;
                        size_t t = cps[cpi];
                        if (!rctx.init_from_snapshot(tl.regs[t].data(), tl.def[t].data(),
                                                     tl.live_across[t], T, best_rep - 1 >= 2,
                                                     R2Table::MAX_ENTRIES)) {
                            continue;
                        }
                        std::vector<Instr> rep_ops;
                        if (rctx.repair_target(T, best_rep - 1, true, bw_cap, rep_ops)) {
                            if (static_cast<int>(rep_ops.size()) < best_rep) {
                                best_rep = static_cast<int>(rep_ops.size());
                                best_t = t;
                                best_ops = std::move(rep_ops);
                                ok = true;
                            }
                        }
                    }
                    if (ok) {
                        std::vector<Instr> spliced;
                        spliced.reserve(L_base + best_ops.size());
                        spliced.insert(spliced.end(), c.p_base.begin(),
                                       c.p_base.begin() + static_cast<ptrdiff_t>(best_t));
                        spliced.insert(spliced.end(), best_ops.begin(), best_ops.end());
                        spliced.insert(spliced.end(),
                                       c.p_base.begin() + static_cast<ptrdiff_t>(best_t), c.p_base.end());
                        if (commit_into_work(work, spliced)) {
                            any_imp = true;
                            mutated = true;
                            tried_sigs.clear();
                            break;
                        }
                    }
                } else {
                    const int budget = c.saved_ops - 1;
                    if (budget < 0) continue;
                    std::vector<Instr> rep_ops;
                    u64 pseed = splitmix64(puz_seed ^
                                           (static_cast<u64>(round_idx + 1) * 0x9e3779b97f4a7c15ULL));
                    if (cluster_repair_at_end(p, tl.regs[L_base].data(), tl.def[L_base].data(),
                                              c.affected, budget, rctx, bw_cap, pseed,
                                              elapsed_sec, deadline_sec, rep_ops, false,
                                              cfg.enable_shared_prefix)) {
                        std::vector<Instr> cand = c.p_base;
                        cand.insert(cand.end(), rep_ops.begin(), rep_ops.end());
                        if (commit_into_work(work, cand)) {
                            any_imp = true;
                            mutated = true;
                            tried_sigs.clear();
                            break;
                        }
                    }
                }
            }
            if (!mutated) break;
        }
        return any_imp;
    };

    auto run_pass1b_on = [&](std::vector<Instr>& work, double deadline_sec, int bw_cap,
                             int round_idx, std::unordered_set<i64>& tried_targets) -> bool {
        bool any_imp = false;
        const size_t NT = req_targets.size();
        if (NT < 2) return false;

        for (int restart = 0; restart < 3 && elapsed_sec() < deadline_sec; ++restart) {
            const size_t L = work.size();
            if (L < 6) break;
            SsaAnalysis ana = analyze_ssa_structure(p, work, req_targets);
            if (!ana.valid) break;
            const int N = static_cast<int>(ana.nodes.size());

            struct RerouteCand {
                i64 target_i;
                std::vector<i64> readers_D;
                std::vector<Instr> p_base;
                int rem_d_ops;
                int unlocked_excl_ti;
                double marg;
            };
            std::vector<RerouteCand> cands;
            std::vector<uint8_t> in_cone(N, 0);
            std::vector<int> q_bfs;
            q_bfs.reserve(N);

            for (size_t ti = 0; ti < NT; ++ti) {
                if (ana.target_excl[ti] != 0 || ana.target_nodes[ti].empty()) continue;
                const i64 T_i = req_targets[ti];
                if (tried_targets.count(T_i)) continue;

                std::fill(in_cone.begin(), in_cone.end(), 0);
                q_bfs.clear();
                for (int tn : ana.target_nodes[ti]) {
                    if (!in_cone[tn]) {
                        in_cone[tn] = 1;
                        q_bfs.push_back(tn);
                    }
                }
                for (size_t qi = 0; qi < q_bfs.size(); ++qi) {
                    for (int nxt : ana.fwd_adj[q_bfs[qi]]) {
                        if (!in_cone[nxt]) {
                            in_cone[nxt] = 1;
                            q_bfs.push_back(nxt);
                        }
                    }
                }

                std::vector<i64> aff_all, readers_D;
                bool too_many = false;
                for (size_t tj = 0; tj < NT; ++tj) {
                    if (ana.target_nodes[tj].empty()) continue;
                    bool all_in = true;
                    for (int tn : ana.target_nodes[tj]) {
                        if (!in_cone[tn]) {
                            all_in = false;
                            break;
                        }
                    }
                    if (all_in) {
                        aff_all.push_back(req_targets[tj]);
                        if (tj != ti) {
                            readers_D.push_back(req_targets[tj]);
                            if (readers_D.size() > 2) {
                                too_many = true;
                                break;
                            }
                        }
                    }
                }
                if (too_many || readers_D.empty() || readers_D.size() > 2) continue;

                std::sort(aff_all.begin(), aff_all.end());
                std::sort(readers_D.begin(), readers_D.end());
                std::vector<Instr> p_no_D = run_dce_excluding_set(p, work, readers_D, nullptr);
                std::vector<Instr> p_no_all = run_dce_excluding_set(p, work, aff_all, nullptr);
                const int rem_d = static_cast<int>(L) - static_cast<int>(p_no_D.size());
                const int unl_ti = static_cast<int>(p_no_D.size()) - static_cast<int>(p_no_all.size());
                if (unl_ti < 3 || (unl_ti < 5 && ana.target_marg[ti] < 5.5)) continue;
                if (!verify_program_excluding_set(p, p_no_all, aff_all)) continue;

                cands.push_back({T_i, std::move(readers_D), std::move(p_no_all), rem_d, unl_ti,
                                 ana.target_marg[ti]});
            }
            if (cands.empty()) break;

            std::sort(cands.begin(), cands.end(), [](const RerouteCand& a, const RerouteCand& b) {
                if (a.unlocked_excl_ti != b.unlocked_excl_ti) return a.unlocked_excl_ti > b.unlocked_excl_ti;
                return a.marg > b.marg;
            });

            bool mutated = false;
            for (size_t ci = 0; ci < std::min<size_t>(cands.size(), 8) && elapsed_sec() < deadline_sec; ++ci) {
                const auto& rc = cands[ci];
                tried_targets.insert(rc.target_i);

                TimelineInfo tl_base;
                if (!build_timeline(p, rc.p_base, tl_base)) continue;
                const size_t L_base = rc.p_base.size();
                const int bud_D = rc.rem_d_ops + ((rc.unlocked_excl_ti >= 6) ? 1 : 0);

                std::vector<Instr> ops_D;
                u64 pseed = splitmix64(puz_seed ^
                                       (static_cast<u64>(round_idx + 17) * 0xbf58476d1ce4e5b9ULL));
                if (!cluster_repair_at_end(p, tl_base.regs[L_base].data(), tl_base.def[L_base].data(),
                                           rc.readers_D, bud_D, rctx, std::min(bw_cap, 750), pseed,
                                           elapsed_sec, deadline_sec, ops_D, false,
                                           cfg.enable_shared_prefix)) {
                    continue;
                }

                std::vector<Instr> p_with_D = rc.p_base;
                p_with_D.insert(p_with_D.end(), ops_D.begin(), ops_D.end());
                const int max_ti_ops = static_cast<int>(L) - 1 - static_cast<int>(p_with_D.size());
                if (max_ti_ops < 0) continue;

                TimelineInfo tl_d;
                if (!build_timeline(p, p_with_D, tl_d)) continue;
                const size_t L_d = p_with_D.size();
                auto cps = select_checkpoints(p, tl_d, rc.target_i, L_d, 8);
                int best_ti_c = max_ti_ops + 1;
                size_t best_cp = L_d;
                std::vector<Instr> best_ti_ops;
                bool found_ti = false;

                for (size_t cpi = 0; cpi < cps.size(); ++cpi) {
                    if (best_ti_c <= 1 || elapsed_sec() >= deadline_sec) break;
                    const size_t t = cps[cpi];
                    const int cur_bud = best_ti_c - 1;
                    if (cur_bud < 0) break;
                    const bool is_prio = (cpi < 3);
                    if (!rctx.init_from_snapshot(tl_d.regs[t].data(), tl_d.def[t].data(),
                                                 tl_d.live_across[t], rc.target_i, cur_bud >= 2,
                                                 is_prio ? R2Table::MAX_ENTRIES
                                                         : (R2Table::MAX_ENTRIES / 2))) {
                        continue;
                    }
                    std::vector<Instr> ti_ops;
                    if (rctx.repair_target(rc.target_i, cur_bud, is_prio,
                                           is_prio ? bw_cap : std::min(bw_cap, 360), ti_ops)) {
                        if (static_cast<int>(ti_ops.size()) < best_ti_c) {
                            best_ti_c = static_cast<int>(ti_ops.size());
                            best_cp = t;
                            best_ti_ops = std::move(ti_ops);
                            found_ti = true;
                        }
                    }
                }

                if (found_ti) {
                    std::vector<Instr> combined;
                    combined.reserve(L_d + best_ti_ops.size());
                    combined.insert(combined.end(), p_with_D.begin(),
                                    p_with_D.begin() + static_cast<ptrdiff_t>(best_cp));
                    combined.insert(combined.end(), best_ti_ops.begin(), best_ti_ops.end());
                    combined.insert(combined.end(),
                                    p_with_D.begin() + static_cast<ptrdiff_t>(best_cp), p_with_D.end());
                    if (commit_into_work(work, combined)) {
                        any_imp = true;
                        mutated = true;
                        tried_targets.clear();
                        break;
                    }
                }
            }
            if (!mutated) break;
        }
        return any_imp;
    };

    auto run_pass2_on = [&](std::vector<Instr>& work, double deadline_sec, int bw_cap,
                            int cp_cap, bool do_in_place_cones,
                            std::unordered_set<i64>& tried_targets) -> bool {
        bool any_imp = false;
        auto infos = compute_target_costs(work);

        for (const auto& info : infos) {
            if (elapsed_sec() >= deadline_sec) break;
            if (info.excl_cost < 2) continue;
            if (tried_targets.count(info.target)) continue;
            tried_targets.insert(info.target);

            std::vector<uint8_t> keep;
            std::vector<Instr> p_prime = run_dce_excluding_one(p, work, info.target, &keep);
            const int cur_excl = static_cast<int>(work.size()) - static_cast<int>(p_prime.size());
            if (cur_excl < 2) continue;

            size_t last_rem = work.size();
            for (size_t k = work.size(); k > 0; --k) {
                if (!keep[k - 1]) {
                    last_rem = k - 1;
                    break;
                }
            }
            size_t mapped_t = 0;
            for (size_t k = 0; k < last_rem && k < work.size(); ++k) {
                if (keep[k]) ++mapped_t;
            }

            TimelineInfo tl;
            if (!build_timeline(p, p_prime, tl)) continue;

            auto checkpoints = select_checkpoints(p, tl, info.target, mapped_t, cp_cap);
            if (checkpoints.empty()) continue;

            int best_repair_cost = cur_excl;
            size_t best_cp_t = 0;
            std::vector<Instr> best_repair_ops;
            bool found_better = false;

            for (size_t cpi = 0; cpi < checkpoints.size(); ++cpi) {
                if (best_repair_cost <= 1) break;
                if (cpi >= 2 && elapsed_sec() >= deadline_sec) break;

                const size_t t = checkpoints[cpi];
                const int cur_budget = best_repair_cost - 1;
                if (cur_budget < 0) break;

                const bool is_priority_cp = (cpi < 5);
                const size_t r2_cap = is_priority_cp ? R2Table::MAX_ENTRIES : (R2Table::MAX_ENTRIES / 2);
                const bool need_r2 = (cur_budget >= 2);
                if (!rctx.init_from_snapshot(tl.regs[t].data(), tl.def[t].data(),
                                             tl.live_across[t], info.target, need_r2, r2_cap)) {
                    continue;
                }

                const int eff_bw = is_priority_cp ? bw_cap : std::min(bw_cap, 360);
                const bool allow_q2 = (cpi < 3);
                std::vector<Instr> cand_ops;
                if (rctx.repair_target(info.target, cur_budget, is_priority_cp, eff_bw, cand_ops,
                                       allow_q2)) {
                    if (static_cast<int>(cand_ops.size()) < best_repair_cost) {
                        best_repair_cost = static_cast<int>(cand_ops.size());
                        best_cp_t = t;
                        best_repair_ops = std::move(cand_ops);
                        found_better = true;
                    }
                }
            }

            if (found_better) {
                std::vector<Instr> spliced;
                spliced.reserve(p_prime.size() + best_repair_ops.size());
                spliced.insert(spliced.end(), p_prime.begin(),
                               p_prime.begin() + static_cast<ptrdiff_t>(best_cp_t));
                spliced.insert(spliced.end(), best_repair_ops.begin(), best_repair_ops.end());
                spliced.insert(spliced.end(),
                               p_prime.begin() + static_cast<ptrdiff_t>(best_cp_t), p_prime.end());
                if (commit_into_work(work, spliced)) {
                    any_imp = true;
                    tried_targets.clear();
                }
            }
        }

        // In-place exclusive cone replacement for internal shared hubs & early targets
        if (do_in_place_cones && elapsed_sec() < deadline_sec && work.size() >= 4) {
            TimelineInfo tl_cur;
            if (build_timeline(p, work, tl_cur)) {
                const size_t L = work.size();
                const size_t NT = req_targets.size();
                std::vector<int> step_ti(L, -1);
                std::vector<int> first_hit_all(NT, -1);
                std::vector<int> last_hit_all(NT, -1);
                for (size_t k = 0; k < L; ++k) {
                    auto it = std::lower_bound(req_targets.begin(), req_targets.end(), tl_cur.step_val[k]);
                    if (it != req_targets.end() && *it == tl_cur.step_val[k]) {
                        int ti = static_cast<int>(it - req_targets.begin());
                        step_ti[k] = ti;
                        if (first_hit_all[ti] == -1) first_hit_all[ti] = static_cast<int>(k);
                        last_hit_all[ti] = static_cast<int>(k);
                    }
                }

                struct ConeCand {
                    size_t k;
                    i64 val;
                    int cone_size;
                    bool is_target;
                };
                std::vector<ConeCand> cone_cands;

                auto compute_prefix_dce = [&](size_t k, std::vector<Instr>& kept_prefix,
                                              u64& out_live_prefix) -> int {
                    const uint8_t dk = work[k].d;
                    out_live_prefix = tl_cur.live_across[k + 1] & ~(1ULL << dk);
                    bool reg_live[64];
                    for (int r = 0; r < 64; ++r) reg_live[r] = (((out_live_prefix >> r) & 1ULL) != 0ULL);
                    std::vector<uint8_t> t_cov(NT, 0);
                    for (size_t ti = 0; ti < NT; ++ti) {
                        if (last_hit_all[ti] >= static_cast<int>(k)) t_cov[ti] = 1;
                    }
                    std::vector<uint8_t> keep_p(k, 0);
                    size_t kept_cnt = 0;
                    for (size_t rk = k; rk > 0; --rk) {
                        size_t j = rk - 1;
                        const Instr& ins = work[j];
                        int ti = step_ti[j];
                        bool need = reg_live[ins.d];
                        if (!need && ti >= 0 && !t_cov[static_cast<size_t>(ti)] &&
                            first_hit_all[static_cast<size_t>(ti)] == static_cast<int>(j)) {
                            need = true;
                        }
                        if (need) {
                            keep_p[j] = 1;
                            ++kept_cnt;
                            if (ti >= 0) t_cov[static_cast<size_t>(ti)] = 1;
                            reg_live[ins.d] = false;
                            reg_live[ins.i] = true;
                            reg_live[ins.j] = true;
                        }
                    }
                    kept_prefix.clear();
                    kept_prefix.reserve(kept_cnt);
                    for (size_t j = 0; j < k; ++j) {
                        if (keep_p[j]) kept_prefix.push_back(work[j]);
                    }
                    return static_cast<int>(k + 1) - static_cast<int>(kept_cnt);
                };

                std::vector<Instr> tmp_pref;
                u64 tmp_live = 0;
                for (size_t k = 2; k + 1 < L; ++k) {
                    const uint8_t dk = work[k].d;
                    if (((tl_cur.live_across[k + 1] >> dk) & 1ULL) == 0ULL) continue;
                    int csz = compute_prefix_dce(k, tmp_pref, tmp_live);
                    if (csz >= 3) cone_cands.push_back({k, tl_cur.step_val[k], csz, step_ti[k] >= 0});
                }

                std::sort(cone_cands.begin(), cone_cands.end(),
                          [](const ConeCand& a, const ConeCand& b) {
                              if (a.cone_size != b.cone_size) return a.cone_size > b.cone_size;
                              if (a.is_target != b.is_target) return a.is_target > b.is_target;
                              return a.val > b.val;
                          });

                int tried = 0;
                std::vector<i64> seen_vals;
                for (const auto& cc : cone_cands) {
                    if (tried >= 8 || elapsed_sec() >= deadline_sec) break;
                    bool dup = false;
                    for (i64 sv : seen_vals) {
                        if (sv == cc.val) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;
                    seen_vals.push_back(cc.val);
                    ++tried;

                    std::vector<Instr> kept_prefix;
                    u64 live_prefix_out = 0ULL;
                    int csz = compute_prefix_dce(cc.k, kept_prefix, live_prefix_out);
                    if (csz < 3) continue;

                    TimelineInfo tl_pref;
                    if (!build_timeline(p, kept_prefix, tl_pref)) continue;
                    const size_t Lp = kept_prefix.size();
                    const uint8_t dk = work[cc.k].d;

                    if (!rctx.init_from_snapshot(tl_pref.regs[Lp].data(), tl_pref.def[Lp].data(),
                                                 live_prefix_out, cc.val, true,
                                                 R2Table::MAX_ENTRIES, 0ULL, dk)) {
                        continue;
                    }

                    std::vector<Instr> rep_ops;
                    if (rctx.repair_target(cc.val, csz - 1, true, bw_cap, rep_ops)) {
                        std::vector<Instr> spliced;
                        if (rep_ops.empty()) {
                            int eq_r = -1;
                            for (int r = 0; r < p.registers; ++r) {
                                if (tl_pref.def[Lp][r] && tl_pref.regs[Lp][r] == cc.val) {
                                    eq_r = r;
                                    break;
                                }
                            }
                            if (eq_r == dk) {
                                spliced = kept_prefix;
                                spliced.insert(spliced.end(),
                                               work.begin() + static_cast<ptrdiff_t>(cc.k + 1),
                                               work.end());
                            } else if (eq_r >= 0) {
                                spliced = kept_prefix;
                                spliced.insert(spliced.end(),
                                               work.begin() + static_cast<ptrdiff_t>(cc.k + 1),
                                               work.end());
                                for (size_t m = Lp; m < spliced.size(); ++m) {
                                    if (spliced[m].i == dk) spliced[m].i = static_cast<uint8_t>(eq_r);
                                    if (spliced[m].j == dk) spliced[m].j = static_cast<uint8_t>(eq_r);
                                    if (spliced[m].d == dk || spliced[m].d == eq_r) break;
                                }
                            }
                        } else if (rep_ops.back().d == dk) {
                            spliced = kept_prefix;
                            spliced.insert(spliced.end(), rep_ops.begin(), rep_ops.end());
                            spliced.insert(spliced.end(),
                                           work.begin() + static_cast<ptrdiff_t>(cc.k + 1),
                                           work.end());
                        }
                        if (!spliced.empty() && commit_into_work(work, spliced)) {
                            any_imp = true;
                            tried_targets.clear();
                            break;
                        }
                    }
                }
            }
        }
        return any_imp;
    };

    // Fast 2-round Local Polish on any working program `work` (used both initially and after ILS kicks!)
    auto polish_work = [&](std::vector<Instr>& work, double deadline_sec, int max_pol_rounds,
                           int bw_cap, int cp_cap, int p1a_cands, bool run_p1b,
                           bool run_cones) -> bool {
        bool any = false;
        std::unordered_set<u64> tried_p1a;
        std::unordered_set<i64> tried_p1b;
        std::unordered_set<i64> tried_p2;

        for (int r = 0; r < max_pol_rounds && elapsed_sec() < deadline_sec; ++r) {
            bool round_imp = false;
            {
                std::vector<Instr> p1 = run_cleanup_pass1(p, work, cfg);
                if (commit_into_work(work, p1)) {
                    round_imp = true;
                    any = true;
                }
            }
            const double t_now = elapsed_sec();
            const double rem = deadline_sec - t_now;
            if (rem <= 0.01) break;

            const bool do_p1 = cfg.enable_pass1a || (run_p1b && cfg.enable_pass1b);
            double p1_dl = cfg.enable_pass2 ? (t_now + rem * 0.42) : deadline_sec;

            if (do_p1 && elapsed_sec() < p1_dl) {
                double p1a_dl = (cfg.enable_pass1a && run_p1b && cfg.enable_pass1b)
                                    ? (t_now + (p1_dl - t_now) * 0.65)
                                    : p1_dl;
                if (cfg.enable_pass1a && elapsed_sec() < p1a_dl) {
                    if (run_pass1a_on(work, p1a_dl, p1a_cands, bw_cap, r, tried_p1a)) {
                        round_imp = true;
                        any = true;
                    }
                }
                if (run_p1b && cfg.enable_pass1b && elapsed_sec() < p1_dl) {
                    if (run_pass1b_on(work, p1_dl, bw_cap, r, tried_p1b)) {
                        round_imp = true;
                        any = true;
                    }
                }
            }

            if (cfg.enable_pass2 && elapsed_sec() < deadline_sec) {
                if (run_pass2_on(work, deadline_sec, bw_cap, cp_cap, run_cones, tried_p2)) {
                    round_imp = true;
                    any = true;
                }
            }

            if (!round_imp) break;
        }
        return any;
    };

    // ---------- STAGE 1: Fast Deterministic Initial Polish on P_best ----------
    if (!skip_initial_polish && (cfg.enable_pass1a || cfg.enable_pass1b || cfg.enable_pass2)) {
        const double init_dl = cfg.enable_ils
                                   ? std::min(cfg.time_per_puzzle * 0.30, 3.6)
                                   : cfg.time_per_puzzle;
        std::vector<Instr> work =
            run_ssa_cse_and_reschedule(p, best_prog, cfg.enable_resched, true);
        if (!verify_program(p, work) || work.size() > best_prog.size()) work = best_prog;
        else if (work.size() < best_prog.size()) best_prog = work;

        polish_work(work, init_dl, std::max(1, std::min(cfg.max_rounds, 3)),
                    cfg.beam_w, cfg.max_checkpoints, 14, true, true);
        if (work.size() < best_prog.size() && verify_program(p, work)) {
            best_prog = work;
        }
    }

    // ---------- STAGE 1B (UPGRADE 3): Dedicated K=2..4 Shared-Subexpression Cluster Pass ----------
    const size_t NT = req_targets.size();
    if (!skip_initial_polish && cfg.enable_shared_prefix && NT >= 2 && best_prog.size() >= 6 &&
        elapsed_sec() < cfg.time_per_puzzle * 0.55) {
        const double sc_dl =
            std::min(cfg.time_per_puzzle * 0.50, elapsed_sec() + std::min(1.6, cfg.time_per_puzzle * 0.16));
        SsaAnalysis ana_sc = analyze_ssa_structure(p, best_prog, req_targets);

        struct SmallCluster {
            std::vector<i64> targets;
            double score;
        };
        std::vector<SmallCluster> scands;
        scands.reserve(64);
        std::unordered_set<u64> seen_sc;

        auto push_sc = [&](std::vector<i64> cl, double sc) {
            std::sort(cl.begin(), cl.end());
            cl.erase(std::unique(cl.begin(), cl.end()), cl.end());
            if (cl.size() < 2 || cl.size() > 4) return;
            u64 h = hash_i64_vec(cl);
            if (!seen_sc.insert(h).second) return;
            scands.push_back({std::move(cl), sc});
        };

        // 1) Adjacent magnitude pairs & triples (req_targets is sorted ascending!)
        for (size_t i = 0; i + 1 < NT; ++i) {
            const i64 a = req_targets[i];
            const i64 b = req_targets[i + 1];
            double ld = std::log2(static_cast<double>(std::max<i64>(1, b))) -
                        std::log2(static_cast<double>(std::max<i64>(1, a)));
            double ma = ana_sc.valid ? ana_sc.target_marg[i] : 4.0;
            double mb = ana_sc.valid ? ana_sc.target_marg[i + 1] : 4.0;
            i64 g = fast_gcd(a, b);
            double gb = (g >= 16) ? std::log2(static_cast<double>(g)) * 0.5 : 0.0;
            push_sc({a, b}, ma + mb + gb + std::max(0.0, 4.0 - ld));
            if (i + 2 < NT) {
                const i64 c = req_targets[i + 2];
                double ld3 = std::log2(static_cast<double>(std::max<i64>(1, c))) -
                             std::log2(static_cast<double>(std::max<i64>(1, a)));
                double mc = ana_sc.valid ? ana_sc.target_marg[i + 2] : 4.0;
                i64 g3 = fast_gcd(b, c);
                double gb3 = gb + ((g3 >= 16) ? std::log2(static_cast<double>(g3)) * 0.5 : 0.0);
                push_sc({a, b, c}, (ma + mb + mc) * 0.85 + gb3 + std::max(0.0, 5.0 - ld3));
            }
        }
        // 2) High-GCD non-adjacent pairs
        for (size_t i = 0; i < NT; ++i) {
            for (size_t j = i + 2; j < NT; ++j) {
                i64 g = fast_gcd(req_targets[i], req_targets[j]);
                if (g >= 64) {
                    double ma = ana_sc.valid ? ana_sc.target_marg[i] : 4.0;
                    double mb = ana_sc.valid ? ana_sc.target_marg[j] : 4.0;
                    push_sc({req_targets[i], req_targets[j]},
                            ma + mb + std::log2(static_cast<double>(g)) * 0.7);
                }
            }
        }
        // 3) Top-3 highest-marginal targets together
        if (ana_sc.valid && NT >= 3) {
            std::vector<size_t> by_m(NT);
            for (size_t i = 0; i < NT; ++i) by_m[i] = i;
            std::sort(by_m.begin(), by_m.end(), [&](size_t a, size_t b) {
                if (std::fabs(ana_sc.target_marg[a] - ana_sc.target_marg[b]) > 1e-9)
                    return ana_sc.target_marg[a] > ana_sc.target_marg[b];
                return a < b;
            });
            push_sc({req_targets[by_m[0]], req_targets[by_m[1]], req_targets[by_m[2]]},
                    ana_sc.target_marg[by_m[0]] + ana_sc.target_marg[by_m[1]] + ana_sc.target_marg[by_m[2]]);
            if (NT >= 4) {
                push_sc({req_targets[by_m[0]], req_targets[by_m[1]], req_targets[by_m[2]],
                         req_targets[by_m[3]]},
                        (ana_sc.target_marg[by_m[0]] + ana_sc.target_marg[by_m[1]] +
                         ana_sc.target_marg[by_m[2]] + ana_sc.target_marg[by_m[3]]) * 0.75);
            }
        }

        std::sort(scands.begin(), scands.end(), [](const SmallCluster& a, const SmallCluster& b) {
            if (std::fabs(a.score - b.score) > 1e-9) return a.score > b.score;
            return a.targets < b.targets;
        });

        const size_t max_sc = std::min<size_t>(scands.size(), 8);
        for (size_t sci = 0; sci < max_sc && elapsed_sec() < sc_dl; ++sci) {
            const auto& cl = scands[sci].targets;
            std::vector<Instr> p_base = run_dce_excluding_set(p, best_prog, cl, nullptr);
            const int saved = static_cast<int>(best_prog.size()) - static_cast<int>(p_base.size());
            if (saved < static_cast<int>(cl.size()) + 1) continue;
            if (!verify_program_excluding_set(p, p_base, cl)) continue;

            TimelineInfo tl;
            if (!build_timeline(p, p_base, tl)) continue;
            const size_t L_base = p_base.size();
            std::vector<Instr> rep_ops;
            u64 sc_seed = splitmix64(puz_seed ^ hash_i64_vec(cl) ^ (static_cast<u64>(sci + 7) * 0x9e3779b97f4a7c15ULL));
            if (cluster_repair_at_end(p, tl.regs[L_base].data(), tl.def[L_base].data(), cl,
                                      saved - 1, rctx, std::min(cfg.beam_w, 600), sc_seed,
                                      elapsed_sec, sc_dl, rep_ops, false, true)) {
                std::vector<Instr> cand = std::move(p_base);
                cand.insert(cand.end(), rep_ops.begin(), rep_ops.end());
                std::vector<Instr> cleaned = run_cleanup_pass1(p, cand, cfg);
                accept_if_shorter(p, best_prog, cleaned);
                accept_if_shorter(p, best_prog, cand);
            }
        }
    }

    // ---------- STAGE 2 (UPGRADE 4): Seeded Adaptive-Budget ILS ----------
    if (cfg.enable_ils && cfg.ils_kicks > 0 && NT >= 2 && best_prog.size() >= 4 &&
        elapsed_sec() < cfg.time_per_puzzle) {
        u64 rng = puz_seed;
        auto next_rand = [&]() -> u64 {
            rng = splitmix64(rng);
            return rng;
        };

        std::unordered_set<u64> tried_ruin_sigs;

        // Helper: expand a target seed set with its forward dependent cone in SSA DAG
        auto expand_cone_targets = [&](const SsaAnalysis& ana,
                                       const std::vector<size_t>& seed_tis) -> std::vector<i64> {
            const int N = static_cast<int>(ana.nodes.size());
            std::vector<uint8_t> in_c(N, 0);
            std::vector<int> q;
            q.reserve(N);
            for (size_t ti : seed_tis) {
                for (int tn : ana.target_nodes[ti]) {
                    if (!in_c[tn]) {
                        in_c[tn] = 1;
                        q.push_back(tn);
                    }
                }
            }
            for (size_t qi = 0; qi < q.size(); ++qi) {
                for (int nxt : ana.fwd_adj[q[qi]]) {
                    if (!in_c[nxt]) {
                        in_c[nxt] = 1;
                        q.push_back(nxt);
                    }
                }
            }
            std::vector<i64> out;
            for (size_t ti = 0; ti < NT; ++ti) {
                if (ana.target_nodes[ti].empty()) continue;
                bool all_in = true;
                for (int tn : ana.target_nodes[ti]) {
                    if (!in_c[tn]) {
                        all_in = false;
                        break;
                    }
                }
                if (all_in) out.push_back(req_targets[ti]);
            }
            std::sort(out.begin(), out.end());
            out.erase(std::unique(out.begin(), out.end()), out.end());
            return out;
        };

        // Helper: select heavy ruin subset C (15%-40% of puzzle, K=6..14 when NT large, adapted when NT small)
        auto select_ruin_subset = [&](int op_type, int kick_idx) -> std::vector<i64> {
            SsaAnalysis ana = analyze_ssa_structure(p, best_prog, req_targets);
            const int n_sv = static_cast<int>(p.starting_values.size());
            const size_t max_cap_45 =
                (NT >= 5) ? std::max<size_t>(2, std::min<size_t>(14, (NT * 45) / 100))
                          : std::max<size_t>(2, NT - 1);
            const size_t k_lo = std::min<size_t>(max_cap_45, (NT >= 10) ? 6 : std::max<size_t>(2, NT / 3));
            const size_t k_hi = std::min<size_t>(max_cap_45, (NT >= 10) ? 12 : max_cap_45);
            const size_t K_want =
                (k_hi > k_lo) ? (k_lo + static_cast<size_t>(next_rand() % (k_hi - k_lo + 1))) : k_lo;

            std::vector<i64> C;
            if (op_type == 0 && ana.valid) {
                // Operator 1: Early-Prefix Heavy Ruin (earliest OR early-heavy targets + forward cone <= 45%)
                std::vector<size_t> order(NT);
                for (size_t i = 0; i < NT; ++i) order[i] = i;
                if ((kick_idx / 4) % 2 == 0) {
                    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                        return ana.target_first_u[a] < ana.target_first_u[b];
                    });
                } else {
                    const int cutoff = n_sv + static_cast<int>((best_prog.size() * 65) / 100);
                    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                        bool ea = (ana.target_first_u[a] <= cutoff);
                        bool eb = (ana.target_first_u[b] <= cutoff);
                        if (ea != eb) return ea > eb;
                        return ana.target_marg[a] > ana.target_marg[b];
                    });
                }
                size_t k_seed = std::min(K_want, order.size());
                std::vector<size_t> seeds(order.begin(), order.begin() + static_cast<ptrdiff_t>(k_seed));
                auto cone_c = expand_cone_targets(ana, seeds);
                if (cone_c.size() >= 2 && cone_c.size() <= max_cap_45 && cone_c.size() < NT) {
                    C = std::move(cone_c);
                } else {
                    // Trim seed size until cone fits <= 45%, else use raw early seeds
                    for (size_t ks = k_seed; ks >= 2; --ks) {
                        std::vector<size_t> sub(order.begin(), order.begin() + static_cast<ptrdiff_t>(ks));
                        auto cc = expand_cone_targets(ana, sub);
                        if (cc.size() >= 2 && cc.size() <= max_cap_45 && cc.size() < NT) {
                            C = std::move(cc);
                            break;
                        }
                    }
                    if (C.empty()) {
                        for (size_t ti : seeds) C.push_back(req_targets[ti]);
                    }
                }
            } else if (op_type == 1 && ana.valid) {
                // Operator 2: Heaviest-Locked-Cluster Ruin (shared SSA ancestors + log-magnitude/ratio/GCD)
                const int N = static_cast<int>(ana.nodes.size());
                // Pick a locked (excl==0) or highest-marginal target seed
                std::vector<size_t> ranked(NT);
                for (size_t i = 0; i < NT; ++i) ranked[i] = i;
                std::sort(ranked.begin(), ranked.end(), [&](size_t a, size_t b) {
                    bool la = (ana.target_excl[a] == 0);
                    bool lb = (ana.target_excl[b] == 0);
                    if (la != lb) return la > lb;
                    return ana.target_marg[a] > ana.target_marg[b];
                });
                size_t seed_pick = ranked[static_cast<size_t>((kick_idx / 4) % std::min<size_t>(NT, 4))];

                // Precompute ancestor sets for each target (via bitmask if N <= 512, else vector)
                std::vector<std::vector<int>> t_ancs(NT);
                std::vector<uint8_t> vis(N, 0);
                std::vector<int> stk;
                for (size_t ti = 0; ti < NT; ++ti) {
                    std::fill(vis.begin(), vis.end(), 0);
                    stk.clear();
                    for (int tn : ana.target_nodes[ti]) {
                        if (!vis[tn]) {
                            vis[tn] = 1;
                            stk.push_back(tn);
                        }
                    }
                    while (!stk.empty()) {
                        int u = stk.back();
                        stk.pop_back();
                        if (u < n_sv) continue;
                        t_ancs[ti].push_back(u);
                        if (ana.nodes[u].in_a >= n_sv && !vis[ana.nodes[u].in_a]) {
                            vis[ana.nodes[u].in_a] = 1;
                            stk.push_back(ana.nodes[u].in_a);
                        }
                        if (ana.nodes[u].in_b >= n_sv && !vis[ana.nodes[u].in_b]) {
                            vis[ana.nodes[u].in_b] = 1;
                            stk.push_back(ana.nodes[u].in_b);
                        }
                    }
                }

                std::vector<uint8_t> in_cluster(NT, 0);
                std::vector<uint8_t> cluster_anc(N, 0);
                std::vector<size_t> c_tis;
                auto add_ti = [&](size_t ti) {
                    in_cluster[ti] = 1;
                    c_tis.push_back(ti);
                    for (int u : t_ancs[ti]) cluster_anc[u] = 1;
                };
                add_ti(seed_pick);

                while (c_tis.size() < K_want && c_tis.size() < NT) {
                    size_t best_next = NT;
                    double best_sc = -1e18;
                    for (size_t tj = 0; tj < NT; ++tj) {
                        if (in_cluster[tj]) continue;
                        double sc = 0.0;
                        for (int u : t_ancs[tj]) {
                            if (cluster_anc[u]) {
                                sc += 4.0 / static_cast<double>(std::max(1, ana.dep_count[u]));
                            }
                        }
                        double min_logd = 100.0;
                        double gcd_bon = 0.0;
                        const double ltj = std::log2(static_cast<double>(std::max<i64>(1, req_targets[tj])));
                        for (size_t ci : c_tis) {
                            double lci = std::log2(static_cast<double>(std::max<i64>(1, req_targets[ci])));
                            double ld = std::fabs(ltj - lci);
                            if (ld < min_logd) min_logd = ld;
                            i64 g = fast_gcd(req_targets[tj], req_targets[ci]);
                            if (g >= 16) gcd_bon = std::max(gcd_bon, std::log2(static_cast<double>(g)) * 0.4);
                        }
                        sc += std::max(0.0, 5.0 - min_logd) + gcd_bon + 0.15 * ana.target_marg[tj];
                        if (sc > best_sc) {
                            best_sc = sc;
                            best_next = tj;
                        }
                    }
                    if (best_next >= NT) break;
                    add_ti(best_next);
                }
                for (size_t ti : c_tis) C.push_back(req_targets[ti]);
            } else if (op_type == 2) {
                // Operator 3: Ratio/Magnitude-Adjacent Cluster Ruin (K = 2..5, sweet spot for Upgrade 3!)
                const size_t k_win = std::min<size_t>(
                    max_cap_45, std::max<size_t>(2, std::min<size_t>(5, 3 + static_cast<size_t>(next_rand() % 3ULL))));
                const size_t eff_k = (k_win >= NT && NT >= 3) ? (NT - 1) : k_win;
                // req_targets is already sorted ascending! Score every contiguous window [s, s + eff_k)
                struct WinCand {
                    size_t start;
                    double score;
                };
                std::vector<WinCand> wins;
                for (size_t s = 0; s + eff_k <= NT; ++s) {
                    double marg_sum = 0.0;
                    double span_log = std::log2(static_cast<double>(std::max<i64>(1, req_targets[s + eff_k - 1]))) -
                                      std::log2(static_cast<double>(std::max<i64>(1, req_targets[s])));
                    double gcd_sum = 0.0;
                    for (size_t i = s; i < s + eff_k; ++i) {
                        if (ana.valid) marg_sum += ana.target_marg[i];
                        if (i + 1 < s + eff_k) {
                            i64 g = fast_gcd(req_targets[i], req_targets[i + 1]);
                            if (g >= 8) gcd_sum += std::log2(static_cast<double>(g)) * 0.35;
                        }
                    }
                    double jitter = static_cast<double>(next_rand() & 1023ULL) / 256.0;
                    double sc = marg_sum + gcd_sum + std::max(0.0, 10.0 - span_log) + jitter;
                    wins.push_back({s, sc});
                }
                if (!wins.empty()) {
                    std::sort(wins.begin(), wins.end(), [](const WinCand& a, const WinCand& b) {
                        if (std::fabs(a.score - b.score) > 1e-9) return a.score > b.score;
                        return a.start < b.start;
                    });
                    size_t wpick = static_cast<size_t>(next_rand() % std::min<size_t>(wins.size(), 3));
                    size_t ws = wins[wpick].start;
                    for (size_t i = ws; i < ws + eff_k; ++i) C.push_back(req_targets[i]);
                }
            } else {
                // Operator 4: Random-Subset Ruin (K = 5..12 deterministic seeded)
                size_t k_rand = std::min<size_t>(
                    max_cap_45, std::max<size_t>(2, std::min<size_t>(12, 5 + static_cast<size_t>(next_rand() % 8ULL))));
                if (k_rand >= NT && NT >= 3) k_rand = NT - 1;
                std::vector<size_t> idx(NT);
                for (size_t i = 0; i < NT; ++i) idx[i] = i;
                for (size_t i = NT - 1; i > 0; --i) {
                    size_t j = static_cast<size_t>(next_rand() % (i + 1));
                    std::swap(idx[i], idx[j]);
                }
                for (size_t i = 0; i < k_rand; ++i) C.push_back(req_targets[idx[i]]);
            }

            std::sort(C.begin(), C.end());
            C.erase(std::unique(C.begin(), C.end()), C.end());
            return C;
        };

        int target_kicks = cfg.ils_kicks;
        const int max_total_kicks = cfg.ils_kicks + 12;
        int no_imp_small = 0;

        for (int kick = 0; kick < target_kicks && elapsed_sec() < cfg.time_per_puzzle; ++kick) {
            const double t_now = elapsed_sec();
            const double rem_total = cfg.time_per_puzzle - t_now;
            if (rem_total <= 0.05) break;
            const int kicks_left = std::max(1, target_kicks - kick);
            const double kick_dl = t_now + rem_total / static_cast<double>(kicks_left);
            const double rebuild_dl = t_now + (kick_dl - t_now) * 0.55;

            const int op_type = kick % 5;
            std::vector<Instr> p_work;
            bool got_work = false;

            // Operator 5 (kick % 5 == 4): Seeded Fresh-Basin Perturbation for heavy puzzles (>= 100 ops)
            if (op_type == 4 && best_prog.size() >= 100) {
                u64 bseed = splitmix64(puz_seed ^ (static_cast<u64>(kick + 31) * 0xbf58476d1ce4e5b9ULL));
                got_work = run_full_basin_perturbation(p, req_targets, best_prog.size(), rctx, cfg,
                                                       bseed, elapsed_sec, rebuild_dl, p_work);
            }

            // Operators 0, 1, 2, 3 (and fallback for Operator 4 if small or from-scratch missed +5)
            if (!got_work && elapsed_sec() < kick_dl) {
                int eff_op = (op_type == 4) ? (kick % 4) : op_type;
                std::vector<i64> C = select_ruin_subset(eff_op, kick);
                u64 ch = hash_i64_vec(C) ^ (static_cast<u64>(best_prog.size()) * 0x94d049bb133111ebULL);
                if (tried_ruin_sigs.count(ch)) {
                    C = select_ruin_subset(3, kick + 13);
                    ch = hash_i64_vec(C) ^ (static_cast<u64>(best_prog.size()) * 0x94d049bb133111ebULL);
                }
                tried_ruin_sigs.insert(ch);

                if (C.size() >= 2 && C.size() <= NT) {
                    std::vector<Instr> p_base = run_dce_excluding_set(p, best_prog, C, nullptr);
                    const int saved = static_cast<int>(best_prog.size()) - static_cast<int>(p_base.size());
                    if (saved >= static_cast<int>(C.size()) &&
                        verify_program_excluding_set(p, p_base, C)) {
                        TimelineInfo tl;
                        if (build_timeline(p, p_base, tl)) {
                            const size_t L_base = p_base.size();
                            // KEY ILS ACCEPTANCE: allow P_work up to len(P_best) + 5 right after rebuild!
                            const int rebuild_budget = saved + ILS_TEMP_SLACK;
                            std::vector<Instr> rep_ops;
                            u64 rseed = splitmix64(puz_seed ^ ch ^
                                                   (static_cast<u64>(kick + 1) * 0x9e3779b97f4a7c15ULL));
                            if (cluster_repair_at_end(p, tl.regs[L_base].data(),
                                                      tl.def[L_base].data(), C, rebuild_budget,
                                                      rctx, std::min(cfg.beam_w, 650), rseed,
                                                      elapsed_sec, rebuild_dl, rep_ops, true,
                                                      cfg.enable_shared_prefix)) {
                                std::vector<Instr> cand = std::move(p_base);
                                cand.insert(cand.end(), rep_ops.begin(), rep_ops.end());
                                if (cand.size() <= best_prog.size() + ILS_TEMP_SLACK &&
                                    verify_program(p, cand)) {
                                    p_work = std::move(cand);
                                    got_work = true;
                                }
                            }
                        }
                    }
                }
            }

            if (!got_work || elapsed_sec() >= kick_dl) {
                if (best_prog.size() <= 14 && ++no_imp_small >= 4) break;
                continue;
            }

            bool improved_this_kick = false;
            // If rebuild ALREADY beat P_best directly, commit immediately!
            if (p_work.size() < best_prog.size() && verify_program(p, p_work)) {
                best_prog = p_work;
                improved_this_kick = true;
            }

            // Immediate Fast Local Polish on P_work (2 fast rounds: Pass 1 + Pass 1A + Pass 2)
            polish_work(p_work, kick_dl, 2, std::min(cfg.beam_w, 600), 8, 8, false, true);

            // Global-Best Acceptance (strictly shorter AND verified!)
            if (p_work.size() < best_prog.size() && verify_program(p, p_work)) {
                best_prog = std::move(p_work);
                improved_this_kick = true;
            }

            if (improved_this_kick) {
                tried_ruin_sigs.clear();
                no_imp_small = 0;
                if (cfg.enable_adaptive_ils) {
                    target_kicks = std::min(max_total_kicks, target_kicks + 2);
                }
            } else if (best_prog.size() <= 14 && ++no_imp_small >= 4) {
                break;
            }
        }
    }

    // Final cleanup polish & strict global-best monotonicity guarantee!
    {
        std::vector<Instr> final_p1 = run_cleanup_pass1(p, best_prog, cfg);
        accept_if_shorter(p, best_prog, final_p1);
    }

    if (best_prog.size() < orig_prog.size() && verify_program(p, best_prog)) {
        return best_prog;
    }
    return orig_prog;
}

// ---------- Minimal Zero-Dependency JSONL Parser & Serializer ----------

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
        if (c == '\\' && pos < s.size()) {
            char e = s[pos++];
            if (e == '"' || e == '\\' || e == '/') out.push_back(e);
            else if (e == 'n') out.push_back('\n');
            else if (e == 'r') out.push_back('\r');
            else if (e == 't') out.push_back('\t');
            else out.push_back(e);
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
    i128 val = 0;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        val = val * 10 + (s[pos] - '0');
        ++pos;
    }
    out = static_cast<i64>(neg ? -val : val);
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

        std::string op_s;
        if (!parse_string(s, pos, op_s) || op_s.size() != 1) return false;
        uint8_t op = 0;
        if (op_s[0] == '+') op = OP_ADD;
        else if (op_s[0] == '-') op = OP_SUB;
        else if (op_s[0] == '*') op = OP_MUL;
        else if (op_s[0] == '/') op = OP_DIV;
        else return false;

        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != ',') return false;
        ++pos;
        i64 ri = 0, rj = 0, rd = 0;
        if (!parse_i64(s, pos, ri)) return false;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != ',') return false;
        ++pos;
        if (!parse_i64(s, pos, rj)) return false;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != ',') return false;
        ++pos;
        if (!parse_i64(s, pos, rd)) return false;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != ']') return false;
        ++pos;

        if (ri < 0 || ri > 255 || rj < 0 || rj > 255 || rd < 0 || rd > 255) return false;
        out.push_back({op, static_cast<uint8_t>(ri), static_cast<uint8_t>(rj),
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
        char open = c;
        char close = (c == '[') ? ']' : '}';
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
                else if (ch == close) {
                    --depth;
                    if (depth == 0) break;
                }
            }
        }
    } else {
        while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
               s[pos] != ' ' && s[pos] != '\t' && s[pos] != '\r' && s[pos] != '\n') {
            ++pos;
        }
    }
}

struct InputTask {
    Puzzle puzzle;
    std::vector<Instr> program;
};

static bool parse_task_json(const std::string& line, InputTask& task) {
    size_t pos = 0;
    skip_ws(line, pos);
    if (pos >= line.size() || line[pos] != '{') return false;
    ++pos;
    task = InputTask{};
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
            if (!parse_string(line, pos, task.puzzle.id)) return false;
        } else if (key == "starting_values") {
            if (!parse_i64_array(line, pos, task.puzzle.starting_values)) return false;
        } else if (key == "targets") {
            if (!parse_i64_array(line, pos, task.puzzle.targets)) return false;
        } else if (key == "value_limit") {
            if (!parse_i64(line, pos, task.puzzle.value_limit)) return false;
        } else if (key == "registers") {
            i64 r = 48;
            if (!parse_i64(line, pos, r)) return false;
            task.puzzle.registers = static_cast<int>(r);
        } else if (key == "program") {
            if (!parse_program_array(line, pos, task.program)) return false;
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

static std::string serialize_result_line(const std::string& id, const std::vector<Instr>& prog) {
    std::string out;
    out.reserve(32 + prog.size() * 14);
    out += "{\"id\":\"";
    out += escape_json_str(id);
    out += "\",\"program\":[";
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
    out += "]}\n";
    return out;
}

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    OptConfig cfg;
    bool skip_initial_polish = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--rounds" && i + 1 < argc) {
            cfg.max_rounds = std::max(0, std::atoi(argv[++i]));
        } else if (arg == "--ils-kicks" && i + 1 < argc) {
            cfg.ils_kicks = std::max(0, std::atoi(argv[++i]));
        } else if (arg == "--time-per-puzzle" && i + 1 < argc) {
            cfg.time_per_puzzle = std::max(0.05, std::atof(argv[++i]));
        } else if (arg == "--beam-w" && i + 1 < argc) {
            cfg.beam_w = std::max(16, std::atoi(argv[++i]));
        } else if (arg == "--checkpoints" && i + 1 < argc) {
            cfg.max_checkpoints = std::max(1, std::atoi(argv[++i]));
        } else if ((arg == "--cluster-limit" || arg == "--pair-limit") && i + 1 < argc) {
            cfg.cluster_limit = std::max(0, std::atoi(argv[++i]));
        } else if (arg == "--seed" && i + 1 < argc) {
            cfg.seed = static_cast<u64>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--no-resched") {
            cfg.enable_resched = false;
        } else if (arg == "--no-algebraic") {
            cfg.enable_algebraic = false;
        } else if (arg == "--no-superopt") {
            cfg.enable_superopt = false;
        } else if (arg == "--no-mod-buckets") {
            cfg.enable_mod_buckets = false;
        } else if (arg == "--no-inbeam-div") {
            cfg.enable_inbeam_div = false;
        } else if (arg == "--no-linear3") {
            cfg.enable_linear3 = false;
        } else if (arg == "--no-q2") {
            cfg.enable_q2 = false;
        } else if (arg == "--no-shared-prefix") {
            cfg.enable_shared_prefix = false;
        } else if (arg == "--no-adaptive-ils") {
            cfg.enable_adaptive_ils = false;
        } else if (arg == "--no-pass1") {
            cfg.enable_pass1a = false;
            cfg.enable_pass1b = false;
        } else if (arg == "--no-pass1a") {
            cfg.enable_pass1a = false;
        } else if (arg == "--no-pass1b") {
            cfg.enable_pass1b = false;
        } else if (arg == "--no-pass2") {
            cfg.enable_pass2 = false;
        } else if (arg == "--no-ils") {
            cfg.enable_ils = false;
        } else if (arg == "--skip-initial-polish") {
            skip_initial_polish = true;
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            return 2;
        }
    }

    std::vector<InputTask> tasks;
    std::string line;
    while (std::getline(std::cin, line)) {
        size_t pos = 0;
        skip_ws(line, pos);
        if (pos >= line.size()) continue;
        InputTask task;
        if (!parse_task_json(line, task)) {
            std::cerr << "Failed to parse JSONL task line.\n";
            return 1;
        }
        tasks.push_back(std::move(task));
    }

    const size_t N = tasks.size();
    std::vector<std::vector<Instr>> results(N);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int64_t idx = 0; idx < static_cast<int64_t>(N); ++idx) {
        const auto& t = tasks[static_cast<size_t>(idx)];
        results[static_cast<size_t>(idx)] =
            optimize_puzzle(t.puzzle, t.program, cfg, skip_initial_polish);
    }

    for (size_t idx = 0; idx < N; ++idx) {
        std::string out = serialize_result_line(tasks[idx].puzzle.id, results[idx]);
        std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
    }
    std::cout.flush();
    return 0;
}
