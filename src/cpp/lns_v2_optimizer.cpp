// OpenMP-parallel C++17 LNS v2 Post-Optimizer for Santa 2026:
//   - Pass 1: Global SSA DAG Extraction, Enhanced CSE, Min-Dependency Backward DCE,
//             Min-Liveness Topological Rescheduling + Register Allocation, Peephole (2-to-1 / 3-to-2)
//   - Pass 2: Frozen Seed & Shared-Node Cone Elimination (1 <= |AffectedTargets| <= 6)
//   - Pass 3: Enhanced Single-Target Timeline Destroy-and-Repair (1M-slot R2, non-pruned x*d<=vl
//             exact-division trick, direct A in R2 MITM scan, R1..R4, M in R1, Pollard's Rho,
//             balanced tree splits, pool-node links, beam_w=700, up to 20 checkpoints + cone repair)
//   - Pass 4: Multi-Target Cluster Ruin-and-Recreate (K = 2..5 targets) + Iterated Local Search
//             (greedy-cheapest-next with intermediate harvesting, asc/desc, latent-base & near-GCD hub)
//
// Compiled with:
//   g++ -std=c++17 -O3 -march=native -fopenmp src/cpp/lns_v2_optimizer.cpp -o bin/lns_v2_optimizer.exe
//
// Protocol (stdin -> stdout):
//   Reads JSONL (one puzzle + initial program per non-empty line):
//     {"id":"...", "starting_values":[...], "targets":[...], "value_limit":N, "registers":48,
//      "program":[["+",0,1,2],...]}
//   Writes JSONL in exact input order:
//     {"id":"...", "program":[["+",0,1,2],...]}
//
// CLI flags:
//   --rounds <int>            Max ILS rounds (default: 8)
//   --time-per-puzzle <float> Wall-clock budget in seconds per puzzle (default: 10.0)
//   --beam-w <int>            Backward beam width (default: 700)
//   --checkpoints <int>       Max timeline checkpoints per target in Pass 3 (default: 20)
//   --cluster-limit <int>     Max multi-target clusters in Pass 4 (default: 24)
//   --pair-limit <int>        Alias for --cluster-limit
//   --seed <uint64>           Deterministic PRNG seed (default: 20261217)
//   --no-pass1-resched        Disable Pass 1 min-liveness rescheduling
//   --no-pass2                Disable Pass 2 Frozen Seed / Shared-Node Cone Elimination
//   --no-pass3                Disable Pass 3 Single-Target Timeline Destroy-and-Repair
//   --no-pass4                Disable Pass 4 Multi-Target Cluster Ruin-and-Recreate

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
    int max_rounds = 8;
    double time_per_puzzle = 10.0;
    int beam_w = 700;
    int max_checkpoints = 20;
    int cluster_limit = 24;
    u64 seed = 20261217ULL;
    bool enable_pass1_resched = true;
    bool enable_pass2 = true;
    bool enable_pass3 = true;
    bool enable_pass4 = true;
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
    static constexpr size_t MAX_ENTRIES = 49152;

    struct Entry {
        PrimePowerList pp;
        int max_steps_used = 0;
        bool fully_factored = false;
    };

    std::unordered_map<u64, Entry> cache;

    void clear() {
        cache.clear();
        cache.reserve(2048);
    }

    const PrimePowerList& factorize(u64 n, int max_rho_steps = 16000, bool allow_insert = true) {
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

// ---------- FastDiv, FlatValMap, GenValSet, Expanded 1M-slot R2Table ----------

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

    void init(size_t cap_pow2 = 65536) {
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

// Expanded 1,048,576-slot epoch-stamped flat R2 table (cap 524,288 entries) + 512 KB blocked Bloom
// + O(1) bit-length buckets for fast direct `A in R2` MITM scanning!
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

static R2Table& get_thread_r2_table() {
    static thread_local R2Table tbl;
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

    size_t exact_bytes = 2;  // "[]"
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

// Compute (peak_live, sum_live) of a program's live_across registers.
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

// ---------- Exact Backward DCE (Full & Arbitrary Target-Set Excluding) ----------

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

// ---------- Pass 1A: Exact Live-Register CSE ----------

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

// ---------- Pass 1B: Global SSA DAG Extraction, Min-Liveness Topological Rescheduling & Allocation ----------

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

// Allocate a topological SSA node order onto `R` physical registers (protecting starting_values
// until their last read, populating empty regs first and lazily evicting dead regs).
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

// Greedy minimum-live-set topological scheduler over a kept SSA DAG.
// Prioritizes ready nodes that complete the last consumer of live SSA values (immediately
// freeing registers), breaking ties by earliest target coverage / smallest subtree fan-out.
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
    // Bottom-up subtree reach count (proxy for how many ops depend on u).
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
                // Prioritize finishing nearly-dead parents, earliest target coverage, smallest subtree.
                k1 = nodes[u].is_target ? 0 : 1;
                k2 = min_prem;
                k3 = desc_weight[u];
            } else {
                // Prioritize smallest subtree / lowest fan-out first, then nearly-dead parents.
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

// Run Global SSA CSE + Min-Dependency Backward DCE + Min-Liveness Topological Rescheduling.
// If `allow_same_len_improve_liveness` is true, also accepts same-length valid programs that
// strictly reduce `(peak_live, sum_live)` (or pack dead values across all R regs when requested).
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

        // Min-dependency SSA Backward DCE:
        // Collect all canonical occurrences of each required target.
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
            if (occ[ti].size() == 1) {
                needed[occ[ti][0]] = 1;
            }
        }
        propagate_needed();

        // For targets with multiple occurrences, pick already-needed node (0 marginal cost)
        // or minimum-marginal-ancestor node!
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

        // 1. Original order allocation
        {
            std::vector<Instr> cand;
            if (allocate_ssa_lazy(p, remapped, kept_order, cand)) {
                consider_candidate(cand);
            }
        }

        // 2. Min-Liveness Topological Rescheduling (two tie-breaking modes)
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

    // Attempt 1: Full Global SSA Value CSE (merges all duplicate values / identical ops to earliest node).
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

    // Attempt 2: Distance-limited SSA CSE (when full CSE spills > R registers).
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

    // Attempt 3: Pure Min-Liveness Rescheduling + Lazy-Eviction Repacking (no CSE merges).
    if (allow_same_len_repack || allow_resched) {
        std::vector<int> canon(N);
        for (int u = 0; u < N; ++u) canon[u] = u;
        try_compile_remap(canon);
    }

    return best_out;
}

// ---------- Pass 1C: Peephole 2-to-1 / 3-to-2 / 4-to-2 Window Rewriter ----------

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

                // 1. 1-op replacement (gsz >= 2 -> 1 op)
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

                // 2. 2-op (R2) replacement when gsz >= 3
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

// Combined Pass 1: Live-Reg CSE + SSA CSE + Min-Dependency DCE + Min-Liveness Rescheduling + Peephole.
static std::vector<Instr> run_pass1(const Puzzle& p, const std::vector<Instr>& prog,
                                    bool allow_resched) {
    std::vector<Instr> cur = prog;
    for (int iter = 0; iter < 4; ++iter) {
        size_t before = cur.size();
        cur = run_dce(p, cur);
        cur = run_live_reg_cse(p, cur);
        cur = run_dce(p, cur);
        {
            auto ssa_cand = run_ssa_cse_and_reschedule(p, cur, allow_resched, false);
            accept_if_shorter(p, cur, ssa_cand);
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

// ---------- Hybrid Deep Target Repair Search Context (at any Timeline Checkpoint t) ----------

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
    STEP_2OP_PLUS,
    STEP_2OP_MINUS,
    STEP_3OP_PLUS,
    STEP_3OP_MINUS,
    STEP_R1M_EXACT,
    STEP_R1M_V_PLUS,
    STEP_R1M_V_MINUS,
    STEP_R1M_R1_PLUS,
    STEP_R1M_R1_MINUS,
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
    TERM_R4
};

struct BeamNode {
    i64 val;
    int32_t parent;
    uint32_t aux32;
    uint16_t m_idx;
    uint8_t kind;
    uint8_t pad;
};

struct LayerItem {
    i64 val;
    int32_t nid;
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
    i64 max_plus_v = 10000000LL;

    uint8_t s0 = INVALID_REG;
    uint8_t s1 = INVALID_REG;
    uint8_t s2 = INVALID_REG;
    u64 live_across_mask = 0ULL;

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
    std::vector<uint8_t> sorted_small_d_slots;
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

    RepairContext(const Puzzle& p, int bw, int mc, R2Table& r2t)
        : puzzle(p), vl(p.value_limit), beam_w(bw), max_cost(mc), r2_table(r2t) {
        expanded_set.init(65536);
        layers.resize(static_cast<size_t>(max_cost) + 1);
    }

    bool init_from_snapshot(const i64 regs[64], const uint8_t def[64], u64 live_mask,
                            i64 target_hint, bool build_r2_and_three,
                            size_t r2_cap = R2Table::MAX_ENTRIES,
                            u64 protect_mask = 0ULL,
                            uint8_t forced_s0 = INVALID_REG) {
        const int R = puzzle.registers;
        std::memcpy(state_regs, regs, sizeof(state_regs));
        std::memcpy(state_def, def, sizeof(state_def));
        live_across_mask = live_mask;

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
            if (val_cnt[v] > 1) {
                return -1000000LL + loss + r;
            }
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
        three_m_slots.clear();
        has_two_in_pool = false;
        d_max = 1;
        med_d_max = 1;
        for (uint8_t sl : sorted_all_slots) {
            i64 v = pvals[sl];
            if (v > d_max) d_max = v;
            if (v <= MEDIUM_ANCHOR_MAX && v > med_d_max) med_d_max = v;
            if (v == 2) has_two_in_pool = true;
            if (v >= 2) sorted_m_ge2_slots.push_back(sl);
            if (v >= 2 && v <= 64) sorted_small_d_slots.push_back(sl);
            if (v >= 16 && v <= MEDIUM_ANCHOR_MAX) three_m_slots.push_back(sl);
        }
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

    inline void emit_shift(ShiftKind sk, uint8_t sreg, uint8_t dst, std::vector<Instr>& out) const {
        if (sk == SHIFT_PLUS_V) out.push_back({OP_ADD, dst, sreg, dst});
        else if (sk == SHIFT_MINUS_V) out.push_back({OP_SUB, dst, sreg, dst});
        else if (sk == SHIFT_DIV_V) out.push_back({OP_DIV, dst, sreg, dst});
    }

    // ---------- Exact R2 / R3 / R4 Lookups ----------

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

    // ---------- Backward Beam Search with Non-Pruned Exact-Division Trick (x*d<=vl) ----------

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

        const int eff_max_cost = std::min(budget, max_cost);
        int best_total = eff_max_cost + 1;
        int32_t best_node = -1;
        TermKind best_term = TERM_NONE;
        uint8_t best_term_preg = 0;
        uint16_t best_term_r1 = 0;
        uint32_t best_term_r2_rec = 0;
        R3Hit best_term_r3;
        R4Hit best_term_r4;

        expanded_set.clear();
        node_pool.clear();
        beam_r3_pool.clear();
        std::vector<i64> layer_cap(static_cast<size_t>(eff_max_cost) + 1,
                                   std::numeric_limits<i64>::max());
        for (int g = 0; g <= eff_max_cost; ++g) layers[g].clear();

        node_pool.push_back({val, -1, 0, 0, STEP_NONE, 0});
        layers[0].push_back({val, 0});

        const i128 vl128 = static_cast<i128>(vl);
        const size_t compact_thresh = static_cast<size_t>(eff_beam_w) * 3;
        const i64 max_term_val = std::max(d_max, std::max(r1_max, r2_table.max_val));

        auto compact_layer = [&](int lg) {
            auto& vec = layers[lg];
            std::sort(vec.begin(), vec.end(), [](const LayerItem& a, const LayerItem& b) {
                return a.val < b.val;
            });
            size_t write = 0;
            i64 prev_v = -1;
            for (size_t idx = 0; idx < vec.size() && write < static_cast<size_t>(eff_beam_w); ++idx) {
                const LayerItem& item = vec[idx];
                if (item.val == prev_v) continue;
                prev_v = item.val;
                if (expanded_set.contains(item.val)) continue;
                vec[write++] = item;
            }
            vec.resize(write);
            if (write == static_cast<size_t>(eff_beam_w)) {
                layer_cap[lg] = vec.back().val;
            }
        };

        auto push_child = [&](int next_g, i64 q, int32_t parent_idx, uint32_t aux32,
                              uint16_t m_idx, StepKind kind) {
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
                (next_g <= 5 || q < layer_cap[next_g]) && q <= r2_table.max_val) {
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
            if (q >= layer_cap[next_g]) return;
            if (expanded_set.contains(q)) return;

            int32_t nid = static_cast<int32_t>(node_pool.size());
            node_pool.push_back({q, parent_idx, aux32, m_idx, static_cast<uint8_t>(kind), 0});
            layers[next_g].push_back({q, nid});
            if (layers[next_g].size() >= compact_thresh) {
                compact_layer(next_g);
            }
        };

        // Non-pruned Exact-Division Trick (N = x * d <= vl for d in V, 2 <= d <= 64):
        // Tests N directly against V/R1/R2/R3/R4 and 1-jump M in R1 / m in V BEFORE beam pruning!
        auto run_exact_div_trick_for_node = [&](int g, i64 x, int32_t nid, bool do_r3, bool do_r4,
                                                bool do_r1m_jump) {
            if (sorted_small_d_slots.empty() || g + 1 >= best_total) return;
            const int ng = g + 1;
            const i64 cap_m1 = (ng + 1 <= eff_max_cost) ? layer_cap[ng + 1] : 0;
            const i64 cap_m2 = (ng + 2 <= eff_max_cost) ? layer_cap[ng + 2] : 0;
            const i64 cap_m3 = (ng + 3 <= eff_max_cost) ? layer_cap[ng + 3] : 0;
            const i64 cap_m4 = (ng + 4 <= eff_max_cost) ? layer_cap[ng + 4] : 0;

            for (uint8_t dsl : sorted_small_d_slots) {
                if (ng >= best_total) break;
                const i64 d = pvals[dsl];
                const i128 xd128 = static_cast<i128>(x) * static_cast<i128>(d);
                if (xd128 > vl128) break;
                const i64 N = static_cast<i64>(xd128);
                const uint8_t dreg = pregs[dsl];

                const int32_t nid_xd = static_cast<int32_t>(node_pool.size());
                node_pool.push_back({N, nid, 0, dreg, STEP_MUL_D, 0});

                // 1. Direct V / R1 / R2 / R3 / R4 checks on N (zero pruning!)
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
                if (do_r3 && ng + 3 < best_total) {
                    R3Hit h = check_r3(N, has_2nd_scratch);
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

                // 2. Non-pruned 1-jump via m in V (m > d so q < x)
                if (ng + 1 < best_total) {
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
                                rmask &= rmask - 1;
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
                                rmask &= rmask - 1;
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

                // 3. Non-pruned 1-jump M in R1 on N = x * d (for root / top node)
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
            const bool allow_cache_ins = (g == 0) || (fc.cache.size() < 36864);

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
                std::sort(cur.begin(), cur.end(), [](const LayerItem& a, const LayerItem& b) {
                    return a.val < b.val;
                });
                size_t write = 0;
                i64 prev_v = -1;
                for (size_t idx = 0; idx < cur.size() && write < static_cast<size_t>(eff_beam_w); ++idx) {
                    const LayerItem& item = cur[idx];
                    if (item.val == prev_v) continue;
                    prev_v = item.val;
                    if (!expanded_set.insert(item.val)) continue;
                    cur[write++] = item;
                }
                cur.resize(write);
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

            if (g > 0 && g + 3 < best_total) {
                const size_t n_v2c = std::min<size_t>(cur.size(), enable_deep_scans ? 56 : 16);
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
                    const size_t n_r1r1 = std::min<size_t>(cur.size(), 18);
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

            if (enable_deep_scans && has_2nd_scratch && g > 0 && g + 4 < best_total) {
                const size_t n_r4 = std::min<size_t>(cur.size(), (g <= 2) ? 16 : 8);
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

            if (g + 1 >= best_total) break;

            // Non-pruned Exact-Division Trick (x * d <= vl) BEFORE beam pruning!
            if (!sorted_small_d_slots.empty() && g <= 2 && g + 1 < best_total) {
                if (g == 0) {
                    run_exact_div_trick_for_node(0, cur[0].val, cur[0].nid, true,
                                                 enable_deep_scans, enable_deep_scans || allow_root_r1m);
                } else if (enable_deep_scans) {
                    const size_t n_ed = std::min<size_t>(cur.size(), (g == 1) ? 12 : 6);
                    for (size_t ci = 0; ci < n_ed && g + 1 < best_total; ++ci) {
                        run_exact_div_trick_for_node(g, cur[ci].val, cur[ci].nid,
                                                     (g == 1 && ci < 6), false, false);
                    }
                }
            }

            if (g + 1 >= best_total) break;

            if (enable_factor_jumps && has_2nd_scratch && g <= 1 && g + 2 < best_total) {
                if (g == 0) {
                    if (has_3rd_scratch && enable_deep_scans) {
                        run_divisor_jumps_for_node(0, cur[0].val, cur[0].nid,
                                                   24, 12, 16, 16000, 12000, 32, 8);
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

            if (has_2nd_scratch && (enable_deep_scans || (allow_root_r1m && g == 0)) &&
                !r1_ge16_desc.empty() && g <= 3 && g3 < best_total) {
                const size_t jump_limit = (g == 0) ? 1 : ((g == 1) ? 36 : ((g == 2) ? 20 : 10));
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
                    const bool can_g5 = (g5 < best_total) && ((g == 0) || (g == 1 && ci < 10));
                    const i64 cap_g3 = (g3 <= eff_max_cost) ? layer_cap[g3] : 0;
                    const i64 cap_g4 = (g4 <= eff_max_cost) ? layer_cap[g4] : 0;
                    const i64 cap_g5 = (g5 <= eff_max_cost) ? layer_cap[g5] : 0;
                    const i64 term_bound = (g == 0) ? max_term_val : med_term_cap;
                    const i64 min_M_loop = (g == 0) ? 16 : ((x > 1000000LL) ? 64 : 16);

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
                            }
                            continue;
                        }

                        if (q >= 1 && q < x) {
                            const bool q_ok3 = (q < cap_g3) || (q <= term_bound);
                            if (can_g3 && q_ok3 && g3 < best_total && rem <= d_max) {
                                if (const uint8_t* pr = pool_map.find(rem)) {
                                    push_child(g3, q, nid, *pr, mi, STEP_R1M_V_PLUS);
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
                            if (can_g3 && q_ok3 && g3 < best_total && nrem <= d_max) {
                                if (const uint8_t* pr = pool_map.find(nrem)) {
                                    push_child(g3, qp1, nid, *pr, mi, STEP_R1M_V_MINUS);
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
                                rmask &= rmask - 1;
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
                                rmask &= rmask - 1;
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
                    if (!sorted_small_d_slots.empty() && (g == 0 || x <= 10000000LL)) {
                        const size_t max_small = std::min<size_t>(sorted_small_d_slots.size(), 10);
                        for (size_t di = 0; di < max_small; ++di) {
                            uint8_t dsl = sorted_small_d_slots[di];
                            i64 d = pvals[dsl];
                            i128 xd = static_cast<i128>(x) * static_cast<i128>(d);
                            if (xd > vl128) break;
                            push_child(g1, static_cast<i64>(xd), nid, 0, pregs[dsl], STEP_MUL_D);
                        }
                    }
                    if (g == 0 || x <= 10000000LL) {
                        for (uint8_t ri : sorted_all_slots) {
                            const i64 r = pvals[ri];
                            const uint8_t rreg = pregs[ri];
                            if (x > r) {
                                push_child(g1, x - r, nid, rreg, 0, STEP_SUB_R);
                            } else if (r > x && (r - x) < x) {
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
                case STEP_2OP_PLUS:
                    res.ops.push_back({OP_MUL, src_reg, mreg, dst0});
                    res.ops.push_back({OP_ADD, dst0, static_cast<uint8_t>(node.aux32), dst0});
                    break;
                case STEP_2OP_MINUS:
                    res.ops.push_back({OP_MUL, src_reg, mreg, dst0});
                    res.ops.push_back({OP_SUB, dst0, static_cast<uint8_t>(node.aux32), dst0});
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

    // ---------- Direct A in R2 Meet-in-the-Middle Scan (for T <= 2^48) ----------
    // Scans R2 multipliers A within [max(2, isqrt(T)/32), min(T-1, isqrt(T)*32)] (capped at ~25,000)
    // checking T = q * A +- rem with rem in {0} U V U R1 U R2 and q in V..R3.
    void try_r2_mitm_scan(i64 T, std::vector<Instr>& best_ops, int& best_cost) {
        if (s1 == INVALID_REG || T < 64 || T > (1LL << 48) || best_cost <= 3 || r2_table.count == 0) {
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

        // Order buckets from bl_mid outward so balanced A ~ isqrt(T) are scanned first.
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
            const int base_ops = 3 + rem_ops;  // 2 for A + 1 for mul + rem_ops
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
                if (r2_table.find(qv, q_r2)) {
                    qc = 2;
                }
            }

            if (qc >= 0) {
                if (base_ops + qc >= best_cost) return;
                std::vector<Instr> seq;
                seq.reserve(static_cast<size_t>(base_ops + qc));
                uint8_t q_reg = s0;
                if (qc == 0) {
                    q_reg = q_preg;
                } else if (qc == 1) {
                    emit_r1(q_r1, s0, seq);
                } else {
                    emit_r2_packed(q_r2, s0, seq);
                }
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

                // Plus branch: T = q * A + rem
                if (q >= 1 && best_cost > 4) {
                    int rc = fast_cost_le2(rem);
                    if (rc <= 2 && rc + 4 < best_cost) {
                        try_q_le2(q, rec_A, rem, rc, false);
                    }
                }

                // Minus branch: T = (q + 1) * A - nrem
                const i64 nrem = A - rem;
                if (best_cost > 4 && static_cast<i128>(T) + static_cast<i128>(nrem) <= vl128) {
                    int rc = fast_cost_le2(nrem);
                    if (rc <= 2 && rc + 4 < best_cost) {
                        try_q_le2(q + 1, rec_A, nrem, rc, true);
                    }
                }
            }
        }

        // Check up to 24 buffered R3 quotient candidates.
        for (const auto& c : r3_cands) {
            const int rem_ops = (c.rem > 0) ? (c.rem_c + 1) : 0;
            if (6 + rem_ops >= best_cost) continue;
            R3Hit h = check_r3(c.q, true);
            if (!h.found) continue;
            std::vector<Instr> seq;
            seq.reserve(static_cast<size_t>(6 + rem_ops));
            // Build q into s0 (using s1 as temp if R1 op R1 — s1 is free until next line!).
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
                if (sr_fac.cost == 0) {
                    out.push_back({scale_op, p_reg, sr_fac.pool_reg, s0});
                } else {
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
                if (sr_fac.cost == 0) {
                    out.push_back({scale_op, p_reg, sr_fac.pool_reg, s0});
                } else {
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
                if (sr_fac.cost == 0) {
                    out.push_back({scale_op, p_reg, sr_fac.pool_reg, s0});
                } else {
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
                if (!is_div && factor == 2) {
                    out.push_back({OP_ADD, p_reg, p_reg, s0});
                } else if (sr_fac.cost == 0) {
                    out.push_back({scale_op, p_reg, sr_fac.pool_reg, s0});
                } else {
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

        // Order B: (P / d) * p +- delta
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

        // Order A: (p * P) / d +- delta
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

    // ---------- Balanced Binary-Tree Splits (when 3 scratches available) ----------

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
        const PrimePowerList pp_T = fc.factorize(static_cast<u64>(T), 16000);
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
            const int eff_rcap = (si < 10) ? 12000 : 8000;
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

        const int sub_bw = std::min(beam_w, 110);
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
            if (sr_A.cost == 0) {
                reg_A = sr_A.pool_reg;
            } else {
                seq.insert(seq.end(), sr_A.ops.begin(), sr_A.ops.end());
            }
            uint8_t reg_B = s1;
            if (sr_B.cost == 0) {
                reg_B = sr_B.pool_reg;
            } else {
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

    // ---------- Unified Deep Target Repair Search with Strict Cost Cap `budget` ----------

    bool repair_target(i64 T, int budget, bool full_deep, int eff_bw, std::vector<Instr>& out_ops) {
        out_ops.clear();
        if (budget < 0 || T < 1 || T > vl || s0 == INVALID_REG) return false;

        const int R = puzzle.registers;

        for (int r = 0; r < R; ++r) {
            if (state_def[r] && state_regs[r] == T) {
                return true;
            }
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

        // 1. Direct Backward Beam Search (1M-slot R2, non-pruned x*d<=vl, R1..R4, M in R1, Pollard's Rho)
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

        // 2. Direct A in R2 Meet-in-the-Middle Scan (for T <= 2^48)
        if (full_deep && best_cost > 3 && T >= 64 && T <= (1LL << 48)) {
            try_r2_mitm_scan(T, best_ops, best_cost);
            if (best_cost <= 3) {
                out_ops = std::move(best_ops);
                return true;
            }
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

            // (a) P +- delta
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
                    } else if (delta <= (T >> 3) || delta <= 10000000LL) {
                        cands.push_back({REL_DELTA, preg, 0, P, 0, 0, delta, sub_d, 6 + fast_est(delta)});
                    }
                }
            }

            // (b) q * P +- delta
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
                            SearchResult sq =
                                (q == 2) ? SearchResult{} : search(q, qc, -1, false, false);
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

            // (c) (P / d) +- delta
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

            // (d) Order A & B Rationals: (p * P) / d +- delta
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

        // (e) Pairwise P1 op P2 +- delta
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

            const int sub_bw = std::min(eff_bw, 140);
            int evals = 0;
            int rat_evals = 0;
            const int max_evals = full_deep ? 7 : 3;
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

// ---------- Multi-Target Cluster Repair Engine (Used by Pass 2 & Pass 4) ----------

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

    // Collect up to 6 small shifts from live registers (<= 64) plus 0.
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

    // 1. Exact & Near-GCD hubs across cluster pairs (gcd(Ti +- s1, Tj +- s2)).
    i64 best_near_g = 0;
    double best_near_sc = -1.0;
    for (size_t i = 0; i < K; ++i) {
        for (size_t j = i + 1; j < K; ++j) {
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

    // 2. Refined Least-Squares Latent Base H from T_i / d (d in 1..32).
    i64 t_min = cluster[0];
    for (i64 t : cluster)
        if (t < t_min) t_min = t;

    std::vector<i64> seeds;
    seeds.reserve(48);
    for (int d = 1; d <= 32; ++d) {
        i64 h0 = (t_min + d / 2) / d;
        if (h0 >= 64) seeds.push_back(h0);
    }
    for (size_t i = 0; i < K; ++i) {
        for (size_t j = i + 1; j < K; ++j) {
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
                // Re-score refined H by residual bit-lengths.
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

template <typename TimeFn>
static bool cluster_repair_at_end(const Puzzle& p, const i64 regs0[64], const uint8_t def0[64],
                                  const std::vector<i64>& cluster, int budget,
                                  RepairContext& rctx, int beam_w,
                                  TimeFn&& elapsed_sec, double deadline_sec,
                                  std::vector<Instr>& out_ops) {
    out_ops.clear();
    if (budget <= 0 || cluster.empty()) return false;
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

    // Helper: greedy-cheapest-next with zero-waste intermediate harvesting from a starting state.
    auto run_greedy_from = [&](const i64 start_r[64], const uint8_t start_d[64],
                               const std::vector<Instr>& prefix_ops, u64 init_prot_mask,
                               bool deep_mode) {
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

        const int eff_bw = deep_mode ? beam_w : std::min(beam_w, 320);
        const size_t r2_cap = deep_mode ? R2Table::MAX_ENTRIES : (R2Table::MAX_ENTRIES / 2);

        while (!rem.empty()) {
            if (elapsed_sec() >= deadline_sec) return;
            const int rem_bud = best_total - 1 - static_cast<int>(cur_ops.size());
            if (rem_bud <= 0) return;

            if (!rctx.init_from_snapshot(cur_r, cur_d, 0ULL, rem[0], true, r2_cap, prot_mask)) {
                return;
            }

            int best_ti = -1;
            int best_c = rem_bud + 1;
            std::vector<Instr> best_t_ops;

            for (size_t i = 0; i < rem.size(); ++i) {
                if (elapsed_sec() >= deadline_sec) return;
                const int cap_i = std::min(rem_bud, best_c - 1);
                if (cap_i < 0) break;
                std::vector<Instr> t_ops;
                if (rctx.repair_target(rem[i], cap_i, deep_mode, eff_bw, t_ops)) {
                    int c = static_cast<int>(t_ops.size());
                    if (c < best_c) {
                        best_c = c;
                        best_ti = static_cast<int>(i);
                        best_t_ops = std::move(t_ops);
                        if (best_c <= 1) break;
                    }
                }
            }
            if (best_ti < 0) return;

            const i64 chosen_t = rem[static_cast<size_t>(best_ti)];
            std::vector<Instr> harv_ops;
            i64 next_r[64];
            uint8_t next_d[64];
            uint8_t treg = harvest_ops_at_end(p, cur_r, cur_d, best_t_ops, chosen_t, prot_mask,
                                              harv_ops, next_r, next_d);
            if (treg == INVALID_REG) return;

            cur_ops.insert(cur_ops.end(), harv_ops.begin(), harv_ops.end());
            std::memcpy(cur_r, next_r, sizeof(cur_r));
            std::memcpy(cur_d, next_d, sizeof(cur_d));
            prot_mask |= (1ULL << treg);

            // Remove chosen target AND any other targets hit as intermediates!
            std::vector<i64> next_rem;
            for (size_t i = 0; i < rem.size(); ++i) {
                if (static_cast<int>(i) == best_ti) continue;
                if (reg_has_val(cur_r, cur_d, rem[i]) < 0) {
                    next_rem.push_back(rem[i]);
                }
            }
            rem = std::move(next_rem);
            if (static_cast<int>(cur_ops.size()) >= best_total) return;
        }
        accept_seq(std::move(cur_ops));
    };

    // Helper: fixed target ordering with intermediate harvesting.
    auto run_ordered = [&](const std::vector<i64>& order, bool deep_mode) {
        i64 cur_r[64];
        uint8_t cur_d[64];
        std::memcpy(cur_r, regs0, sizeof(cur_r));
        std::memcpy(cur_d, def0, sizeof(cur_d));

        std::vector<Instr> cur_ops;
        u64 prot_mask = 0ULL;
        const int eff_bw = deep_mode ? beam_w : std::min(beam_w, 320);
        const size_t r2_cap = deep_mode ? R2Table::MAX_ENTRIES : (R2Table::MAX_ENTRIES / 2);

        for (i64 T : order) {
            if (elapsed_sec() >= deadline_sec) return;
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

    // Strategy (a): Greedy-cheapest-next with zero-waste intermediate harvesting.
    run_greedy_from(regs0, def0, {}, 0ULL, true);

    // Strategy (b): Ascending & Descending target orders.
    if (elapsed_sec() < deadline_sec && cluster.size() >= 2) {
        std::vector<i64> asc = cluster;
        std::sort(asc.begin(), asc.end());
        run_ordered(asc, cluster.size() <= 3);

        if (elapsed_sec() < deadline_sec) {
            std::vector<i64> desc = asc;
            std::reverse(desc.begin(), desc.end());
            run_ordered(desc, cluster.size() <= 3);
        }
    }

    // Strategy (c): Latent-Base / Shared Exact & Near-GCD Hub First.
    if (elapsed_sec() < deadline_sec && cluster.size() >= 2 && best_total >= 4) {
        std::vector<i64> hubs;
        collect_cluster_hubs(p, regs0, def0, cluster, hubs);
        for (i64 H : hubs) {
            if (elapsed_sec() >= deadline_sec || best_total <= 3) break;
            int hub_bud = best_total - 1 - static_cast<int>(cluster.size());
            if (hub_bud < 1) continue;
            if (!rctx.init_from_snapshot(regs0, def0, 0ULL, H, true, R2Table::MAX_ENTRIES)) {
                continue;
            }
            std::vector<Instr> ops_h;
            if (!rctx.repair_target(H, hub_bud, true, std::min(beam_w, 420), ops_h)) continue;
            std::vector<Instr> ops_h_harv;
            i64 regs_h[64];
            uint8_t def_h[64];
            uint8_t reg_h =
                harvest_ops_at_end(p, regs0, def0, ops_h, H, 0ULL, ops_h_harv, regs_h, def_h);
            if (reg_h == INVALID_REG) continue;
            if (static_cast<int>(ops_h_harv.size()) + 1 >= best_total) continue;
            run_greedy_from(regs_h, def_h, ops_h_harv, (1ULL << reg_h), false);
        }
    }

    if (best_total <= budget && !best_ops.empty()) {
        out_ops = std::move(best_ops);
        return true;
    }
    return false;
}

// ---------- Main Puzzle Post-Optimizer (LNS v2 ILS: Pass 1 -> 2 -> 3 -> 4) ----------

static std::vector<Instr> optimize_puzzle(const Puzzle& p, const std::vector<Instr>& orig_prog,
                                          const OptConfig& cfg) {
    if (orig_prog.empty() || !verify_program(p, orig_prog)) {
        return orig_prog;
    }

    const auto t_start = std::chrono::steady_clock::now();
    auto elapsed_sec = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    get_thread_factor_cache().clear();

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

    std::vector<Instr> best_prog = orig_prog;
    uint64_t work_version = 1;

    // Initial Pass 1: CSE + Min-Dependency DCE + Min-Liveness Rescheduling + Peephole.
    {
        std::vector<Instr> p1 = run_pass1(p, best_prog, cfg.enable_pass1_resched);
        accept_if_shorter(p, best_prog, p1);
    }

    if (req_targets.empty() || best_prog.size() <= 1 || p.registers < 3) {
        return (best_prog.size() < orig_prog.size() && verify_program(p, best_prog)) ? best_prog
                                                                                     : orig_prog;
    }

    // Build working state via SSA Min-Liveness Rescheduling + Lazy-Eviction Repacking.
    std::vector<Instr> work =
        run_ssa_cse_and_reschedule(p, best_prog, cfg.enable_pass1_resched, true);
    if (!verify_program(p, work) || work.size() > best_prog.size()) {
        work = best_prog;
    } else if (work.size() < best_prog.size()) {
        best_prog = work;
    }

    std::unordered_set<u64> tried_pass2_sigs;
    std::unordered_set<i64> tried_pass3_targets;
    std::unordered_set<u64> tried_pass4_sigs;

    auto on_work_changed = [&]() {
        ++work_version;
        tried_pass2_sigs.clear();
        tried_pass3_targets.clear();
        tried_pass4_sigs.clear();
    };

    auto refresh_work_schedule = [&]() {
        auto cur_lm = compute_liveness_metrics(work);
        std::vector<Instr> repacked =
            run_ssa_cse_and_reschedule(p, work, cfg.enable_pass1_resched, true);
        if (verify_program(p, repacked)) {
            if (repacked.size() < best_prog.size()) {
                best_prog = repacked;
                work = std::move(repacked);
                on_work_changed();
            } else if (repacked.size() == work.size()) {
                auto new_lm = compute_liveness_metrics(repacked);
                if (new_lm < cur_lm) {
                    work = std::move(repacked);
                    on_work_changed();
                }
            }
        }
    };

    auto commit_improvement = [&](const std::vector<Instr>& raw_cand) -> bool {
        if (raw_cand.size() >= best_prog.size()) return false;
        std::vector<Instr> opt_cand = run_pass1(p, raw_cand, cfg.enable_pass1_resched);
        if (opt_cand.size() < best_prog.size() && verify_program(p, opt_cand)) {
            best_prog = opt_cand;
            std::vector<Instr> repacked =
                run_ssa_cse_and_reschedule(p, best_prog, cfg.enable_pass1_resched, true);
            if (verify_program(p, repacked) && repacked.size() <= best_prog.size()) {
                work = std::move(repacked);
                if (work.size() < best_prog.size()) best_prog = work;
            } else {
                work = best_prog;
            }
            on_work_changed();
            return true;
        }
        return false;
    };

    const int max_repair_cost = 18;
    RepairContext rctx(p, cfg.beam_w, max_repair_cost, get_thread_r2_table());

    struct TargetCostInfo {
        i64 target;
        int excl_cost;
        size_t orig_t_hint;
    };

    auto compute_target_costs = [&]() -> std::vector<TargetCostInfo> {
        std::vector<TargetCostInfo> infos;
        infos.reserve(req_targets.size());
        const size_t L = work.size();
        for (i64 T : req_targets) {
            std::vector<uint8_t> keep;
            std::vector<Instr> p_prime = run_dce_excluding_one(p, work, T, &keep);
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
            infos.push_back({T, excl, mapped_t});
        }
        std::sort(infos.begin(), infos.end(), [](const TargetCostInfo& a, const TargetCostInfo& b) {
            if (a.excl_cost != b.excl_cost) return a.excl_cost > b.excl_cost;
            return a.target > b.target;
        });
        return infos;
    };

    // ---------- PASS 2: Frozen Seed & Shared-Node Cone Elimination ----------
    auto run_pass2_shared_nodes = [&](double deadline_sec, int max_cands) -> bool {
        bool any_improved = false;
        const int n_sv = static_cast<int>(p.starting_values.size());
        const size_t NT = req_targets.size();

        for (int restart = 0; restart < 4 && elapsed_sec() < deadline_sec; ++restart) {
            const size_t L = work.size();
            if (L < 3) break;

            std::vector<SsaNode> nodes;
            if (!extract_ssa_dag(p, work, nodes)) break;
            const int N = static_cast<int>(nodes.size());

            // Build forward adjacency and target coverage lists.
            std::vector<std::vector<int>> fwd_adj(N);
            std::vector<std::vector<int>> target_nodes(NT);
            for (int u = n_sv; u < N; ++u) {
                if (nodes[u].in_a >= 0) fwd_adj[nodes[u].in_a].push_back(u);
                if (nodes[u].in_b >= 0 && nodes[u].in_b != nodes[u].in_a) {
                    fwd_adj[nodes[u].in_b].push_back(u);
                }
                if (nodes[u].is_target) {
                    auto it = std::lower_bound(req_targets.begin(), req_targets.end(), nodes[u].val);
                    if (it != req_targets.end() && *it == nodes[u].val) {
                        target_nodes[static_cast<size_t>(it - req_targets.begin())].push_back(u);
                    }
                }
            }

            struct SharedNodeCand {
                size_t k;
                std::vector<i64> affected;
                std::vector<Instr> p_base;
                int saved_ops;
                double score;
                u64 sig;
            };
            std::unordered_map<u64, SharedNodeCand> best_by_aff;
            best_by_aff.reserve(64);

            std::vector<uint8_t> in_cone(N, 0);
            std::vector<int> q_bfs;
            q_bfs.reserve(N);

            bool free_dce_hit = false;
            for (size_t k = 0; k < L; ++k) {
                const int u0 = n_sv + static_cast<int>(k);
                if (nodes[u0].is_target) continue;

                // BFS forward dependent cone of u0.
                std::fill(in_cone.begin(), in_cone.end(), 0);
                q_bfs.clear();
                in_cone[u0] = 1;
                q_bfs.push_back(u0);
                for (size_t qi = 0; qi < q_bfs.size(); ++qi) {
                    int cur_u = q_bfs[qi];
                    for (int nxt : fwd_adj[cur_u]) {
                        if (!in_cone[nxt]) {
                            in_cone[nxt] = 1;
                            q_bfs.push_back(nxt);
                        }
                    }
                }

                // Determine AffectedTargets(k): targets whose ONLY coverage lies inside FwdCone(u0).
                std::vector<i64> affected;
                affected.reserve(8);
                bool too_many = false;
                for (size_t ti = 0; ti < NT; ++ti) {
                    if (target_nodes[ti].empty()) continue;
                    bool all_in = true;
                    for (int tn : target_nodes[ti]) {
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

                // Remove FwdCone(u0) from work.
                std::vector<Instr> p_nocone;
                p_nocone.reserve(L);
                for (size_t m = 0; m < L; ++m) {
                    if (!in_cone[n_sv + static_cast<int>(m)]) {
                        p_nocone.push_back(work[m]);
                    }
                }

                if (affected.empty()) {
                    if (commit_improvement(p_nocone)) {
                        any_improved = true;
                        free_dce_hit = true;
                        break;
                    }
                    continue;
                }

                // Backward DCE to also reclaim newly dead upstream exclusive ops!
                std::vector<Instr> p_base = run_dce_excluding_set(p, p_nocone, affected, nullptr);
                int saved = static_cast<int>(L) - static_cast<int>(p_base.size());
                if (saved < 3) continue;
                if (!verify_program_excluding_set(p, p_base, affected)) continue;

                u64 aff_h = hash_i64_vec(affected);
                u64 sig = splitmix64(aff_h ^ static_cast<u64>(saved) * 0x9e3779b97f4a7c15ULL);
                if (tried_pass2_sigs.count(sig)) continue;

                double sc = static_cast<double>(saved) / static_cast<double>(affected.size()) +
                            ((k * 3 < L) ? 0.65 : 0.0) + 0.04 * static_cast<double>(saved);

                auto it = best_by_aff.find(aff_h);
                if (it == best_by_aff.end() || saved > it->second.saved_ops ||
                    (saved == it->second.saved_ops && k < it->second.k)) {
                    best_by_aff[aff_h] = {k, std::move(affected), std::move(p_base), saved, sc, sig};
                }
            }
            if (free_dce_hit) continue;

            std::vector<SharedNodeCand> cands;
            cands.reserve(best_by_aff.size());
            for (auto& kv : best_by_aff) cands.push_back(std::move(kv.second));
            std::sort(cands.begin(), cands.end(), [](const SharedNodeCand& a, const SharedNodeCand& b) {
                if (std::fabs(a.score - b.score) > 1e-9) return a.score > b.score;
                if (a.saved_ops != b.saved_ops) return a.saved_ops > b.saved_ops;
                return a.k < b.k;
            });

            if (static_cast<int>(cands.size()) > max_cands) {
                cands.resize(static_cast<size_t>(max_cands));
            }

            bool mutated = false;
            for (const auto& c : cands) {
                if (elapsed_sec() >= deadline_sec) break;
                tried_pass2_sigs.insert(c.sig);

                TimelineInfo tl;
                if (!build_timeline(p, c.p_base, tl)) continue;
                const size_t L_base = c.p_base.size();
                const int budget = c.saved_ops - 1;
                if (budget < 0) continue;

                if (c.affected.size() == 1) {
                    const i64 T = c.affected[0];
                    // Repair at t = L_base + up to 2 best interior checkpoints!
                    auto cps = select_checkpoints(p, tl, T, std::min(c.k, L_base), 3);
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
                        if (rctx.repair_target(T, best_rep - 1, true, cfg.beam_w, rep_ops)) {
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
                                       c.p_base.begin() + static_cast<ptrdiff_t>(best_t),
                                       c.p_base.end());
                        if (commit_improvement(spliced)) {
                            any_improved = true;
                            mutated = true;
                            break;
                        }
                    }
                } else {
                    std::vector<Instr> rep_ops;
                    if (cluster_repair_at_end(p, tl.regs[L_base].data(), tl.def[L_base].data(),
                                              c.affected, budget, rctx, cfg.beam_w, elapsed_sec,
                                              deadline_sec, rep_ops)) {
                        std::vector<Instr> cand = c.p_base;
                        cand.insert(cand.end(), rep_ops.begin(), rep_ops.end());
                        if (commit_improvement(cand)) {
                            any_improved = true;
                            mutated = true;
                            break;
                        }
                    }
                }
            }
            if (!mutated) break;
        }
        return any_improved;
    };

    // ---------- PASS 3: Enhanced Single-Target Timeline Destroy-and-Repair ----------
    auto run_pass3_single_target = [&](double deadline_sec) -> bool {
        bool round_improved = false;
        auto infos = compute_target_costs();

        for (const auto& info : infos) {
            if (elapsed_sec() >= deadline_sec) break;
            if (info.excl_cost < 2) continue;
            if (tried_pass3_targets.count(info.target)) continue;
            tried_pass3_targets.insert(info.target);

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

            auto checkpoints =
                select_checkpoints(p, tl, info.target, mapped_t, cfg.max_checkpoints);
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

                const bool is_priority_cp = (cpi < 6);
                const size_t r2_cap = is_priority_cp ? R2Table::MAX_ENTRIES : (R2Table::MAX_ENTRIES / 2);
                const bool need_r2 = (cur_budget >= 2);
                if (!rctx.init_from_snapshot(tl.regs[t].data(), tl.def[t].data(),
                                             tl.live_across[t], info.target, need_r2, r2_cap)) {
                    continue;
                }

                const int eff_bw = is_priority_cp ? cfg.beam_w : std::min(cfg.beam_w, 260);
                std::vector<Instr> cand_ops;
                if (rctx.repair_target(info.target, cur_budget, is_priority_cp, eff_bw, cand_ops)) {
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
                if (commit_improvement(spliced)) {
                    round_improved = true;
                }
            }
        }

        // Sub-pass 3B: In-Place Exclusive Cone Replacement for shared internal hubs / early targets.
        if (elapsed_sec() < deadline_sec && work.size() >= 4) {
            TimelineInfo tl_cur;
            if (build_timeline(p, work, tl_cur)) {
                const size_t L = work.size();
                const size_t NT = req_targets.size();

                std::vector<int> step_ti(L, -1);
                std::vector<int> first_hit_all(NT, -1);
                std::vector<int> last_hit_all(NT, -1);
                for (size_t k = 0; k < L; ++k) {
                    auto it = std::lower_bound(req_targets.begin(), req_targets.end(),
                                               tl_cur.step_val[k]);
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
                    for (int r = 0; r < 64; ++r) {
                        reg_live[r] = (((out_live_prefix >> r) & 1ULL) != 0ULL);
                    }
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
                    if (csz >= 3) {
                        cone_cands.push_back({k, tl_cur.step_val[k], csz, step_ti[k] >= 0});
                    }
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
                    if (rctx.repair_target(cc.val, csz - 1, true, cfg.beam_w, rep_ops)) {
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
                                    if (spliced[m].i == dk)
                                        spliced[m].i = static_cast<uint8_t>(eq_r);
                                    if (spliced[m].j == dk)
                                        spliced[m].j = static_cast<uint8_t>(eq_r);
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
                        if (!spliced.empty() && commit_improvement(spliced)) {
                            round_improved = true;
                            break;
                        }
                    }
                }
            }
        }
        return round_improved;
    };

    // ---------- PASS 4: Multi-Target Cluster Ruin-and-Recreate (K = 2..5) ----------
    auto run_pass4_clusters = [&](double deadline_sec, int round_idx) -> bool {
        if (req_targets.size() < 2 || cfg.cluster_limit <= 0) return false;

        auto infos = compute_target_costs();
        const size_t M = infos.size();

        std::vector<std::vector<i64>> clusters;
        clusters.reserve(static_cast<size_t>(cfg.cluster_limit) + 8);
        std::unordered_set<u64> seen_cluster_hashes;

        auto add_cluster = [&](std::vector<i64> cl) -> bool {
            if (static_cast<int>(clusters.size()) >= cfg.cluster_limit) return false;
            std::sort(cl.begin(), cl.end());
            cl.erase(std::unique(cl.begin(), cl.end()), cl.end());
            if (cl.size() < 2 || cl.size() > 5) return false;
            u64 h = hash_i64_vec(cl);
            if (seen_cluster_hashes.count(h) || tried_pass4_sigs.count(h)) return false;
            seen_cluster_hashes.insert(h);
            clusters.push_back(std::move(cl));
            return true;
        };

        // 1. Top exclusive-cost pairs & triples (up to ~7 clusters).
        const int cost_cap = std::min(cfg.cluster_limit, 7);
        if (M >= 3 && infos[0].excl_cost + infos[1].excl_cost + infos[2].excl_cost >= 4) {
            add_cluster({infos[0].target, infos[1].target, infos[2].target});
        }
        if (M >= 4 && infos[0].excl_cost + infos[1].excl_cost + infos[3].excl_cost >= 4) {
            add_cluster({infos[0].target, infos[1].target, infos[3].target});
        }
        if (M >= 4 && infos[0].excl_cost + infos[1].excl_cost + infos[2].excl_cost + infos[3].excl_cost >= 6) {
            add_cluster({infos[0].target, infos[1].target, infos[2].target, infos[3].target});
        }
        for (size_t a = 0; a < std::min<size_t>(M, 6) && static_cast<int>(clusters.size()) < cost_cap; ++a) {
            for (size_t b = a + 1; b < std::min<size_t>(M, 8) && static_cast<int>(clusters.size()) < cost_cap;
                 ++b) {
                if (infos[a].excl_cost + infos[b].excl_cost >= 3) {
                    add_cluster({infos[a].target, infos[b].target});
                }
            }
        }

        // 2. Numerically related clusters: closest |Ti - Tj|, closest ratio Ti / Tj, high GCD.
        struct PairRel {
            i64 a;
            i64 b;
            double score;
        };
        std::vector<PairRel> rels;
        rels.reserve((M * (M - 1)) / 2);
        for (size_t a = 0; a < M; ++a) {
            for (size_t b = a + 1; b < M; ++b) {
                i64 va = infos[a].target;
                i64 vb = infos[b].target;
                i64 hi = std::max(va, vb);
                i64 lo = std::min(va, vb);
                double ratio = static_cast<double>(hi) / static_cast<double>(std::max<i64>(1, lo));
                double log_ratio = std::log2(ratio);
                i64 diff = hi - lo;
                double diff_bits = (diff > 0) ? std::log2(static_cast<double>(diff)) : 0.0;
                i64 g = fast_gcd(va, vb);
                double gcd_bonus = (g >= 16) ? (2.5 * std::log2(static_cast<double>(g))) : 0.0;
                double sc = std::min(diff_bits, 4.0 * log_ratio + 6.0) - gcd_bonus -
                            0.35 * static_cast<double>(infos[a].excl_cost + infos[b].excl_cost);
                rels.push_back({va, vb, sc});
            }
        }
        std::sort(rels.begin(), rels.end(),
                  [](const PairRel& x, const PairRel& y) { return x.score < y.score; });

        const int rel_pair_lim = std::min(cfg.cluster_limit, static_cast<int>(clusters.size()) + 5);
        for (size_t i = 0; i < rels.size() && static_cast<int>(clusters.size()) < rel_pair_lim; ++i) {
            add_cluster({rels[i].a, rels[i].b});
        }

        // Sliding windows on sorted targets (K = 3, 4) by tightest additive / log-ratio span.
        std::vector<i64> sorted_t = req_targets;
        if (sorted_t.size() >= 3) {
            struct WinCand {
                std::vector<i64> cl;
                double score;
            };
            std::vector<WinCand> wins;
            for (int K : {3, 4}) {
                if (static_cast<int>(sorted_t.size()) < K) continue;
                for (size_t i = 0; i + static_cast<size_t>(K) <= sorted_t.size(); ++i) {
                    i64 lo = sorted_t[i];
                    i64 hi = sorted_t[i + static_cast<size_t>(K) - 1];
                    double log_span =
                        std::log2(static_cast<double>(hi) / static_cast<double>(std::max<i64>(1, lo)));
                    double diff_bits = (hi > lo) ? std::log2(static_cast<double>(hi - lo)) : 0.0;
                    double sc = std::min(diff_bits, 5.0 * log_span + 4.0);
                    std::vector<i64> cl(sorted_t.begin() + static_cast<ptrdiff_t>(i),
                                        sorted_t.begin() + static_cast<ptrdiff_t>(i + K));
                    wins.push_back({std::move(cl), sc});
                }
            }
            std::sort(wins.begin(), wins.end(),
                      [](const WinCand& a, const WinCand& b) { return a.score < b.score; });
            const int win_lim = std::min(cfg.cluster_limit, static_cast<int>(clusters.size()) + 4);
            for (auto& w : wins) {
                if (static_cast<int>(clusters.size()) >= win_lim) break;
                add_cluster(std::move(w.cl));
            }
        }

        // 3. Latent-Base H clusters (group targets sharing a common least-squares base H >= 64).
        if (sorted_t.size() >= 3 && static_cast<int>(clusters.size()) < cfg.cluster_limit) {
            struct LatentGroup {
                std::vector<i64> cl;
                double score;
            };
            std::vector<LatentGroup> lgroups;
            const size_t n_anch = std::min<size_t>(sorted_t.size(), 10);
            for (size_t ai = 0; ai < n_anch; ++ai) {
                i64 base_t = sorted_t[ai];
                for (int d = 1; d <= 16; ++d) {
                    i64 h0 = (base_t + d / 2) / d;
                    if (h0 < 64) break;
                    std::vector<std::pair<double, i64>> hits;
                    for (i64 t : sorted_t) {
                        i64 q = (t + h0 / 2) / h0;
                        if (q < 1 || q > 64) continue;
                        i128 err = static_cast<i128>(q) * h0 - t;
                        if (err < 0) err = -err;
                        i64 tol = std::max<i64>(64, h0 / 24);
                        if (err <= static_cast<i128>(tol)) {
                            double rel_err = static_cast<double>(err) / static_cast<double>(h0);
                            hits.push_back({rel_err, t});
                        }
                    }
                    if (hits.size() >= 3) {
                        std::sort(hits.begin(), hits.end());
                        size_t take = std::min<size_t>(hits.size(), 5);
                        std::vector<i64> cl;
                        double sum_err = 0.0;
                        for (size_t k = 0; k < take; ++k) {
                            cl.push_back(hits[k].second);
                            sum_err += hits[k].first;
                        }
                        double sc = 10.0 * static_cast<double>(take) - 50.0 * sum_err +
                                    std::log2(static_cast<double>(h0));
                        lgroups.push_back({std::move(cl), sc});
                    }
                }
            }
            std::sort(lgroups.begin(), lgroups.end(),
                      [](const LatentGroup& a, const LatentGroup& b) { return a.score > b.score; });
            const int lg_lim = std::min(cfg.cluster_limit, static_cast<int>(clusters.size()) + 4);
            for (auto& lg : lgroups) {
                if (static_cast<int>(clusters.size()) >= lg_lim) break;
                add_cluster(std::move(lg.cl));
            }
        }

        // 4. Seeded random neighborhoods (K in {2, 3, 4, 5}) to escape local optima across rounds.
        u64 rng = splitmix64(cfg.seed ^ hash_string_u64(p.id) ^
                             (static_cast<u64>(round_idx + 1) * 0x9e3779b97f4a7c15ULL));
        auto next_rand = [&]() -> u64 {
            rng = splitmix64(rng);
            return rng;
        };

        int attempts = 0;
        while (static_cast<int>(clusters.size()) < cfg.cluster_limit && attempts < 64) {
            ++attempts;
            int K = 2 + static_cast<int>(next_rand() % 4ULL);  // 2..5
            if (static_cast<size_t>(K) > M) K = static_cast<int>(M);
            // Bias anchor toward higher exclusive cost targets.
            size_t top_pool = std::min<size_t>(M, std::max<size_t>(4, M / 2));
            size_t anchor = static_cast<size_t>(next_rand() % top_pool);
            std::vector<i64> cl;
            cl.push_back(infos[anchor].target);
            for (int s = 1; s < K; ++s) {
                size_t pick = static_cast<size_t>(next_rand() % M);
                cl.push_back(infos[pick].target);
            }
            add_cluster(std::move(cl));
        }

        bool pass4_improved = false;
        for (const auto& cl : clusters) {
            if (elapsed_sec() >= deadline_sec) break;
            u64 ch = hash_i64_vec(cl);
            tried_pass4_sigs.insert(ch);

            std::vector<Instr> p_base = run_dce_excluding_set(p, work, cl, nullptr);
            const int saved = static_cast<int>(work.size()) - static_cast<int>(p_base.size());
            if (saved < static_cast<int>(cl.size()) + 1) continue;
            if (!verify_program_excluding_set(p, p_base, cl)) continue;

            TimelineInfo tl;
            if (!build_timeline(p, p_base, tl)) continue;
            const size_t L_base = p_base.size();

            std::vector<Instr> rep_ops;
            if (cluster_repair_at_end(p, tl.regs[L_base].data(), tl.def[L_base].data(), cl,
                                      saved - 1, rctx, cfg.beam_w, elapsed_sec, deadline_sec,
                                      rep_ops)) {
                std::vector<Instr> cand = p_base;
                cand.insert(cand.end(), rep_ops.begin(), rep_ops.end());
                if (commit_improvement(cand)) {
                    pass4_improved = true;
                }
            }
        }
        return pass4_improved;
    };

    // ---------- Outer Iterated Local Search Loop: Pass 1 -> 2 -> 3 -> 4 ----------
    const int eff_rounds = std::max(1, cfg.max_rounds);
    for (int round = 0; round < eff_rounds; ++round) {
        if (elapsed_sec() >= cfg.time_per_puzzle) break;
        const size_t round_start_len = best_prog.size();
        bool any_change = false;

        // Pass 1: SSA CSE + Min-Dependency DCE + Min-Liveness Rescheduling + Peephole
        {
            std::vector<Instr> p1 = run_pass1(p, best_prog, cfg.enable_pass1_resched);
            if (p1.size() < best_prog.size() && verify_program(p, p1)) {
                commit_improvement(p1);
                any_change = true;
            } else {
                refresh_work_schedule();
            }
        }

        const double t_now = elapsed_sec();
        const double rem = cfg.time_per_puzzle - t_now;
        if (rem <= 0.01) break;

        // Allocate balanced round deadlines so Pass 2, Pass 3, AND Pass 4 all run cleanly!
        const int active_passes =
            (cfg.enable_pass2 ? 1 : 0) + (cfg.enable_pass3 ? 1 : 0) + (cfg.enable_pass4 ? 1 : 0);
        if (active_passes == 0) break;

        double p2_dl = cfg.time_per_puzzle;
        double p3_dl = cfg.time_per_puzzle;
        double p4_dl = cfg.time_per_puzzle;
        if (active_passes >= 2) {
            double frac2 = cfg.enable_pass2 ? ((round == 0) ? 0.25 : 0.24) : 0.0;
            double frac3 = cfg.enable_pass3 ? ((round == 0) ? 0.43 : 0.42) : 0.0;
            double frac4 = cfg.enable_pass4 ? ((round == 0) ? 0.32 : 0.34) : 0.0;
            double fsum = frac2 + frac3 + frac4;
            p2_dl = t_now + rem * (frac2 / fsum);
            p3_dl = t_now + rem * ((frac2 + frac3) / fsum);
            p4_dl = cfg.time_per_puzzle;
        }

        // Pass 2: Frozen Seed & Shared-Node Cone Elimination
        if (cfg.enable_pass2 && elapsed_sec() < p2_dl) {
            int max_cands = (round == 0) ? 18 : 10;
            if (run_pass2_shared_nodes(p2_dl, max_cands)) {
                any_change = true;
            }
        }

        // Pass 3: Enhanced Single-Target Timeline Destroy-and-Repair
        if (cfg.enable_pass3 && elapsed_sec() < p3_dl) {
            if (run_pass3_single_target(p3_dl)) {
                any_change = true;
            }
        }

        // Pass 4: Multi-Target Cluster Ruin-and-Recreate (K = 2..5)
        if (cfg.enable_pass4 && elapsed_sec() < p4_dl) {
            if (run_pass4_clusters(p4_dl, round)) {
                any_change = true;
            }
        }

        if (!any_change || best_prog.size() >= round_start_len) {
            break;
        }
    }

    // Final Pass 1 polish and strict monotonicity check.
    {
        std::vector<Instr> final_p1 = run_pass1(p, best_prog, cfg.enable_pass1_resched);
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
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--rounds" && i + 1 < argc) {
            cfg.max_rounds = std::max(0, std::atoi(argv[++i]));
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
        } else if (arg == "--no-pass1-resched") {
            cfg.enable_pass1_resched = false;
        } else if (arg == "--no-pass2") {
            cfg.enable_pass2 = false;
        } else if (arg == "--no-pass3") {
            cfg.enable_pass3 = false;
        } else if (arg == "--no-pass4") {
            cfg.enable_pass4 = false;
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
        results[static_cast<size_t>(idx)] = optimize_puzzle(t.puzzle, t.program, cfg);
    }

    for (size_t idx = 0; idx < N; ++idx) {
        std::string out = serialize_result_line(tasks[idx].puzzle.id, results[idx]);
        std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
    }
    std::cout.flush();
    return 0;
}
