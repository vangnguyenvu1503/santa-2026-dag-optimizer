// OpenMP-parallel C++17 Factor-Guided MITM + Balanced Binary-Tree Split +
// 45-Pool + 3-Scratch (s0, s1, s2) + Flat R2/R3/R4 + Factor-Biased Seed + DCE solver
// for Santa 2026 (Solver #5: cpp_factor_mitm).
//
// Compiled with:
//   g++ -std=c++17 -O3 -march=native -fopenmp src/cpp/factor_mitm_solver.cpp -o bin/factor_mitm_solver.exe
//
// Protocol (stdin -> stdout):
//   Reads JSONL (one puzzle JSON object per non-empty line):
//     {"id":"...", "starting_values":[...], "targets":[...], "value_limit":N, "registers":48}
//   Writes JSONL in exact input order:
//     {"id":"...", "program":[["+",0,1,2],...]}

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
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

// Packed R2 op2 codes (3 bits):
//   0: v1 + rc (or v1 + v1 if rc == R2_SELF_RC)
//   1: v1 - rc
//   2: rc - v1
//   3: v1 * rc (or v1 * v1 if rc == R2_SELF_RC)
//   4: v1 / rc
//   5: rc / v1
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
    SHIFT_NONE = 0,     // N = x        -> forward: x = A * B
    SHIFT_PLUS_V = 1,   // N = x - r    -> forward: x = A * B + r
    SHIFT_MINUS_V = 2,  // N = x + r    -> forward: x = A * B - r  (requires x + r <= vl)
    SHIFT_DIV_V = 3     // N = x * d    -> forward: x = (A * B) / d (requires x * d <= vl)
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

static inline u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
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

// Fast 64-bit Montgomery arithmetic for odd n with 3 <= n < 2^63 (zero division in inner loops!).
struct Mont64 {
    u64 n;
    u64 n_inv;  // -n^{-1} mod 2^64
    u64 one;    // 2^64 mod n
    u64 r2;     // 2^128 mod n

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

    inline u64 to_mont(u64 x) const {
        return reduce(static_cast<u128>(x) * r2);
    }

    inline u64 mul(u64 a, u64 b) const {
        return reduce(static_cast<u128>(a) * b);
    }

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

// Brent's Pollard's Rho using Montgomery64 with batched GCD every 64 steps and strict iteration cap.
// Returns a proper factor 1 < g < n, or n if cap is hit (so no large semiprime ever stalls).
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
    static constexpr size_t MAX_ENTRIES = 32768;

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

    const PrimePowerList& factorize(u64 n, int max_rho_steps = 20000, bool allow_insert = true) {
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

        // Trial division up to 101.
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

    // Merge prime-power factorization of `n` (already factored) with small `d` (2 <= d <= 64).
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

// Enumerate up to `max_divs` unique divisors of `n` from prime-power factorization `pp`
// into reusable output buffer `out` (avoiding per-call heap allocations in hot loops).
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

static std::vector<i64> enumerate_divisors_from_pp(u64 n, const PrimePowerList& pp,
                                                   size_t max_divs = 256,
                                                   u64 r2_scale = 1000000000ULL) {
    std::vector<i64> out;
    std::vector<u64> tmp;
    enumerate_divisors_from_pp_into(n, pp, out, tmp, max_divs, r2_scale);
    return out;
}

[[maybe_unused]] static std::vector<i64> enumerate_divisors(i64 n, size_t max_divs = 256,
                                                            int max_rho_steps = 20000,
                                                            u64 r2_scale = 1000000000ULL) {
    if (n <= 1) return {};
    const PrimePowerList& pp = get_thread_factor_cache().factorize(static_cast<u64>(n), max_rho_steps);
    return enumerate_divisors_from_pp(static_cast<u64>(n), pp, max_divs, r2_scale);
}

// ---------- FastDiv, FlatValMap, GenValSet, R2Table ----------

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

struct R2Table {
    static constexpr size_t CAP = 524288;  // 2^19 slots * 16B = 8 MB
    static constexpr size_t MASK = CAP - 1;
    static constexpr size_t MAX_ENTRIES = 262144;
    static constexpr size_t BLOOM_WORDS = 32768;  // 256 KB L2-resident blocked Bloom
    static constexpr size_t BLOOM_MASK = BLOOM_WORDS - 1;

    struct Slot {
        u64 val;
        uint32_t recipe;
        uint32_t epoch;
    };

    std::vector<Slot> slots;
    std::vector<u64> bloom;
    uint32_t cur_epoch = 1;
    size_t count = 0;
    i64 max_val = 0;
    bool full = false;

    void ensure_init() {
        if (slots.empty()) {
            slots.resize(CAP);
            std::memset(slots.data(), 0, CAP * sizeof(Slot));
            bloom.assign(BLOOM_WORDS, 0ULL);
            cur_epoch = 1;
            count = 0;
            max_val = 0;
            full = false;
        }
    }

    void clear() {
        ensure_init();
        ++cur_epoch;
        if (cur_epoch == 0) {
            std::memset(slots.data(), 0, CAP * sizeof(Slot));
            cur_epoch = 1;
        }
        std::memset(bloom.data(), 0, BLOOM_WORDS * sizeof(u64));
        count = 0;
        max_val = 0;
        full = false;
    }

    inline bool insert_if_absent(i64 k, uint32_t recipe) {
        if (count >= MAX_ENTRIES) {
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
                if (count >= MAX_ENTRIES) full = true;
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

    const i128 vl = static_cast<i128>(p.value_limit);
    size_t exact_bytes = 2;  // "[]"
    for (size_t step = 0; step < prog.size(); ++step) {
        const Instr& ins = prog[step];
        if (ins.op > 3) return false;
        if (ins.i >= R || ins.j >= R || ins.d >= R) return false;
        if (!defined[ins.i] || !defined[ins.j]) return false;

        const i64 a = regs[ins.i];
        const i64 b = regs[ins.j];
        i128 res = 0;
        if (ins.op == OP_ADD) {
            res = static_cast<i128>(a) + static_cast<i128>(b);
        } else if (ins.op == OP_SUB) {
            if (a <= b) return false;
            res = static_cast<i128>(a) - static_cast<i128>(b);
        } else if (ins.op == OP_MUL) {
            res = static_cast<i128>(a) * static_cast<i128>(b);
        } else {
            if (b <= 0 || (a % b) != 0) return false;
            res = static_cast<i128>(a / b);
        }
        if (res < 1 || res > vl) return false;

        regs[ins.d] = static_cast<i64>(res);
        defined[ins.d] = 1;
        mark_covered(regs[ins.d]);

        exact_bytes += 8 + (step > 0 ? 1 : 0) + (ins.i >= 10 ? 2 : 1) + (ins.j >= 10 ? 2 : 1) +
                       (ins.d >= 10 ? 2 : 1);
    }
    if (exact_bytes > MAX_PROGRAM_BYTES) return false;
    return remaining == 0;
}

// ---------- Post-Pass Backward Dead-Code Elimination (DCE) ----------

static std::vector<Instr> run_dce(const Puzzle& p, const std::vector<Instr>& prog) {
    const size_t L = prog.size();
    if (L <= 1) return prog;
    const int R = p.registers;
    if (R <= 0 || R > 64) return prog;

    std::vector<i64> uniq_targets = p.targets;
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

    const i128 vl128 = static_cast<i128>(p.value_limit);
    std::vector<int> step_target_idx(L, -1);
    std::vector<int> first_hit(NT, -1);

    for (size_t k = 0; k < L; ++k) {
        const Instr& ins = prog[k];
        if (ins.op > 3 || ins.i >= R || ins.j >= R || ins.d >= R) return prog;
        if (!defined[ins.i] || !defined[ins.j]) return prog;
        i64 a = regs[ins.i], b = regs[ins.j];
        i128 res = 0;
        if (ins.op == OP_ADD) res = static_cast<i128>(a) + b;
        else if (ins.op == OP_SUB) {
            if (a <= b) return prog;
            res = static_cast<i128>(a) - b;
        } else if (ins.op == OP_MUL) res = static_cast<i128>(a) * b;
        else {
            if (b <= 0 || (a % b) != 0) return prog;
            res = static_cast<i128>(a / b);
        }
        if (res < 1 || res > vl128) return prog;
        i64 rv = static_cast<i64>(res);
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

    if (kept_count >= L) return prog;

    std::vector<Instr> compacted;
    compacted.reserve(kept_count);
    for (size_t k = 0; k < L; ++k) {
        if (keep[k]) compacted.push_back(prog[k]);
    }
    if (verify_program(p, compacted)) {
        return compacted;
    }
    return prog;
}

// ---------- Guaranteed-Valid Fallbacks & Exact Tiny BFS ----------

static std::vector<Instr> solve_binary_fallback(const Puzzle& p, const std::vector<i64>& uncovered) {
    std::vector<Instr> prog;
    const int R = p.registers;
    const int n_sv = static_cast<int>(p.starting_values.size());

    int one_reg = -1;
    for (int i = 0; i < n_sv; ++i) {
        if (p.starting_values[i] == 1) {
            one_reg = i;
            break;
        }
    }
    if (one_reg == -1) {
        one_reg = (n_sv < R) ? n_sv : 0;
        prog.push_back({OP_DIV, 0, 0, static_cast<uint8_t>(one_reg)});
    }
    int acc_reg = -1;
    for (int r = n_sv; r < R; ++r) {
        if (r != one_reg) {
            acc_reg = r;
            break;
        }
    }
    if (acc_reg == -1) {
        for (int r = 0; r < R; ++r) {
            if (r != one_reg) {
                acc_reg = r;
                break;
            }
        }
    }
    if (acc_reg == -1) return prog;

    for (i64 t : uncovered) {
        if (t == 1) continue;
        int msb = 63 - __builtin_clzll(static_cast<u64>(t));
        prog.push_back({OP_ADD, static_cast<uint8_t>(one_reg), static_cast<uint8_t>(one_reg),
                        static_cast<uint8_t>(acc_reg)});
        if ((t >> (msb - 1)) & 1LL) {
            prog.push_back({OP_ADD, static_cast<uint8_t>(acc_reg), static_cast<uint8_t>(one_reg),
                            static_cast<uint8_t>(acc_reg)});
        }
        for (int bit = msb - 2; bit >= 0; --bit) {
            prog.push_back({OP_ADD, static_cast<uint8_t>(acc_reg), static_cast<uint8_t>(acc_reg),
                            static_cast<uint8_t>(acc_reg)});
            if ((t >> bit) & 1LL) {
                prog.push_back({OP_ADD, static_cast<uint8_t>(acc_reg), static_cast<uint8_t>(one_reg),
                                static_cast<uint8_t>(acc_reg)});
            }
        }
    }
    return prog;
}

static std::vector<Instr> solve_radix_fallback(const Puzzle& p, const std::vector<i64>& uncovered, int base) {
    std::vector<Instr> prog;
    const int R = p.registers;
    const int n_sv = static_cast<int>(p.starting_values.size());

    int val_to_reg[65];
    std::memset(val_to_reg, -1, sizeof(val_to_reg));
    bool used_reg[64];
    std::memset(used_reg, 0, sizeof(used_reg));

    for (int i = 0; i < n_sv; ++i) {
        i64 v = p.starting_values[i];
        if (v >= 1 && v <= base && val_to_reg[v] == -1) {
            val_to_reg[v] = i;
            used_reg[i] = true;
        }
    }

    std::vector<int> free_regs;
    for (int r = n_sv; r < R; ++r)
        if (!used_reg[r]) free_regs.push_back(r);
    for (int r = 0; r < n_sv; ++r)
        if (!used_reg[r]) free_regs.push_back(r);
    size_t free_ptr = 0;
    auto pop_free = [&]() -> int { return free_regs[free_ptr++]; };

    if (val_to_reg[1] == -1) {
        int r = pop_free();
        prog.push_back({OP_DIV, 0, 0, static_cast<uint8_t>(r)});
        val_to_reg[1] = r;
    }

    int max_digit = 1;
    std::vector<std::pair<i64, std::vector<int>>> t_digits;
    for (i64 t : uncovered) {
        if (t <= base && val_to_reg[t] != -1) continue;
        std::vector<int> digits;
        i64 x = t;
        while (x > 0) {
            int d = static_cast<int>(x % base);
            digits.push_back(d);
            if (d > max_digit) max_digit = d;
            x /= base;
        }
        std::reverse(digits.begin(), digits.end());
        t_digits.push_back({t, std::move(digits)});
    }

    for (int v = 2; v <= max_digit; ++v) {
        if (val_to_reg[v] == -1) {
            int h = v / 2;
            int o = v - h;
            int r = pop_free();
            prog.push_back({OP_ADD, static_cast<uint8_t>(val_to_reg[h]),
                            static_cast<uint8_t>(val_to_reg[o]), static_cast<uint8_t>(r)});
            val_to_reg[v] = r;
        }
    }

    if (val_to_reg[base] == -1) {
        int cur = 1;
        while (cur * 2 <= base && val_to_reg[cur * 2] != -1) cur *= 2;
        while (cur < base) {
            int nxt = cur * 2;
            if (val_to_reg[nxt] == -1) {
                int r = pop_free();
                prog.push_back({OP_ADD, static_cast<uint8_t>(val_to_reg[cur]),
                                static_cast<uint8_t>(val_to_reg[cur]), static_cast<uint8_t>(r)});
                val_to_reg[nxt] = r;
            }
            cur = nxt;
        }
    }

    uint8_t acc = static_cast<uint8_t>(pop_free());
    uint8_t breg = static_cast<uint8_t>(val_to_reg[base]);
    for (const auto& item : t_digits) {
        i64 t = item.first;
        if (t <= base && val_to_reg[t] != -1) continue;
        const auto& digs = item.second;
        prog.push_back({OP_MUL, static_cast<uint8_t>(val_to_reg[digs[0]]), breg, acc});
        if (digs[1] != 0) {
            prog.push_back({OP_ADD, acc, static_cast<uint8_t>(val_to_reg[digs[1]]), acc});
        }
        for (size_t k = 2; k < digs.size(); ++k) {
            prog.push_back({OP_MUL, acc, breg, acc});
            if (digs[k] != 0) {
                prog.push_back({OP_ADD, acc, static_cast<uint8_t>(val_to_reg[digs[k]]), acc});
            }
        }
    }
    return prog;
}

static std::vector<Instr> solve_baseline_fallback(const Puzzle& p, const std::vector<i64>& uncovered) {
    if (uncovered.empty()) return {};
    std::vector<Instr> best = solve_binary_fallback(p, uncovered);
    i64 max_t = uncovered.back();
    static constexpr int bases[4] = {4, 8, 16, 32};
    for (int b : bases) {
        if (b <= max_t && b <= p.value_limit && b + 1 <= p.registers) {
            auto cand = solve_radix_fallback(p, uncovered, b);
            if (cand.size() < best.size() && verify_program(p, cand)) {
                best = std::move(cand);
            }
        }
    }
    return best;
}

static std::vector<Instr> solve_tiny_bfs(const Puzzle& p, const std::vector<i64>& uncovered) {
    const int vl = static_cast<int>(p.value_limit);
    const int n_sv = static_cast<int>(p.starting_values.size());
    if (vl <= 0 || vl > 32 || uncovered.empty() || uncovered.size() > 6) return {};
    if (p.registers < n_sv + 8) return {};

    uint64_t init_mask = 0;
    int sv_reg_by_val[33];
    std::memset(sv_reg_by_val, -1, sizeof(sv_reg_by_val));
    for (int i = 0; i < n_sv; ++i) {
        int v = static_cast<int>(p.starting_values[i]);
        if (v >= 1 && v <= vl) {
            init_mask |= (1ULL << v);
            if (sv_reg_by_val[v] == -1) sv_reg_by_val[v] = i;
        }
    }
    uint64_t target_mask = 0;
    for (i64 t : uncovered) {
        if (t < 1 || t > vl) return {};
        target_mask |= (1ULL << t);
    }
    if ((init_mask & target_mask) == target_mask) return {};

    struct BfsNode {
        uint64_t mask;
        int32_t parent;
        uint8_t op;
        uint8_t va;
        uint8_t vb;
        uint8_t vd;
        uint8_t depth;
    };

    static constexpr size_t MAX_STATES = 120000;
    static constexpr int MAX_DEPTH = 7;

    std::vector<BfsNode> q;
    q.reserve(16384);
    q.push_back({init_mask, -1, 0, 0, 0, 0, 0});

    std::unordered_map<uint64_t, int32_t> visited;
    visited.reserve(32768);
    visited[init_mask] = 0;

    int32_t goal_idx = -1;
    for (size_t head = 0; head < q.size(); ++head) {
        const uint64_t m = q[head].mask;
        const uint8_t d = q[head].depth;
        if (d >= MAX_DEPTH) continue;

        int vals[33];
        int nv = 0;
        for (int v = 1; v <= vl; ++v) {
            if ((m >> v) & 1ULL) vals[nv++] = v;
        }

        auto try_add = [&](uint8_t op, int a, int b, int res) -> bool {
            if (res < 1 || res > vl) return false;
            if ((m >> res) & 1ULL) return false;
            uint64_t nm = m | (1ULL << res);
            if ((nm & target_mask) == target_mask) {
                goal_idx = static_cast<int32_t>(q.size());
                q.push_back({nm, static_cast<int32_t>(head), op, static_cast<uint8_t>(a),
                             static_cast<uint8_t>(b), static_cast<uint8_t>(res),
                             static_cast<uint8_t>(d + 1)});
                return true;
            }
            if (q.size() >= MAX_STATES) return false;
            if (visited.emplace(nm, static_cast<int32_t>(q.size())).second) {
                q.push_back({nm, static_cast<int32_t>(head), op, static_cast<uint8_t>(a),
                             static_cast<uint8_t>(b), static_cast<uint8_t>(res),
                             static_cast<uint8_t>(d + 1)});
            }
            return false;
        };

        for (int i = 0; i < nv && goal_idx < 0; ++i) {
            int a = vals[i];
            for (int j = i; j < nv && goal_idx < 0; ++j) {
                int b = vals[j];
                if (a + b <= vl && try_add(OP_ADD, a, b, a + b)) break;
                if (a * b <= vl && try_add(OP_MUL, a, b, a * b)) break;
                if (b > a && try_add(OP_SUB, b, a, b - a)) break;
                if (a > 0 && (b % a) == 0 && try_add(OP_DIV, b, a, b / a)) break;
            }
        }
        if (goal_idx >= 0) break;
    }

    if (goal_idx < 0) return {};

    std::vector<int32_t> path;
    for (int32_t cur = goal_idx; cur > 0; cur = q[cur].parent) {
        path.push_back(cur);
    }
    std::reverse(path.begin(), path.end());

    int reg_of_val[33];
    std::memcpy(reg_of_val, sv_reg_by_val, sizeof(reg_of_val));
    int next_reg = n_sv;

    std::vector<Instr> prog;
    prog.reserve(path.size());
    for (int32_t idx : path) {
        const BfsNode& nd = q[idx];
        int ra = reg_of_val[nd.va];
        int rb = reg_of_val[nd.vb];
        if (ra < 0 || rb < 0 || next_reg >= p.registers) return {};
        int rd = next_reg++;
        prog.push_back({nd.op, static_cast<uint8_t>(ra), static_cast<uint8_t>(rb),
                        static_cast<uint8_t>(rd)});
        reg_of_val[nd.vd] = rd;
    }
    return prog;
}

// ---------- Puzzle-Tailored Frequent Factor Extraction ----------

struct FavFactor {
    i64 val;
    double weight;
};

static std::vector<FavFactor> extract_puzzle_factors(const Puzzle& p,
                                                     const std::vector<i64>& uncovered_sorted) {
    const size_t M = uncovered_sorted.size();
    if (M < 2 || p.value_limit < 16) return {};

    const i64 max_f = std::min<i64>(p.value_limit, 100000LL);
    std::vector<i64> sv_sorted = p.starting_values;
    std::sort(sv_sorted.begin(), sv_sorted.end());

    std::unordered_map<i64, double> score_map;
    score_map.reserve(512);

    auto add_divisors = [&](i64 n, double w, int rho_cap) {
        if (n < 2) return;
        const PrimePowerList& pp = get_thread_factor_cache().factorize(static_cast<u64>(n), rho_cap);
        auto divs = enumerate_divisors_from_pp(static_cast<u64>(n), pp, 96, static_cast<u64>(max_f));
        for (i64 d : divs) {
            if (d < 3 || d > max_f) continue;
            if (std::binary_search(sv_sorted.begin(), sv_sorted.end(), d)) continue;
            score_map[d] += w;
        }
    };

    // 1. Direct factors of each target
    for (size_t i = 0; i < M; ++i) {
        add_divisors(uncovered_sorted[i], 3.0, 12000);
    }

    // 2. Pairwise GCDs of targets (very high signal!)
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = i + 1; j < M; ++j) {
            i64 g = fast_gcd(uncovered_sorted[i], uncovered_sorted[j]);
            if (g >= 3) {
                add_divisors(g, 4.0, 6000);
            }
        }
    }

    // 3. Consecutive target diffs & GCDs of pairwise diffs
    for (size_t i = 0; i + 1 < M; ++i) {
        i64 diff = uncovered_sorted[i + 1] - uncovered_sorted[i];
        if (diff >= 3) {
            add_divisors(diff, 2.0, 4000);
        }
    }
    if (M >= 3) {
        for (size_t i = 0; i < std::min<size_t>(M, 16); ++i) {
            for (size_t j = i + 1; j < std::min<size_t>(M, 16); ++j) {
                i64 d1 = uncovered_sorted[j] - uncovered_sorted[i];
                for (size_t k = j + 1; k < std::min<size_t>(M, 16); ++k) {
                    i64 d2 = uncovered_sorted[k] - uncovered_sorted[i];
                    i64 g = fast_gcd(d1, d2);
                    if (g >= 5 && g <= max_f) {
                        score_map[g] += 3.5;
                    }
                }
            }
        }
    }

    std::vector<FavFactor> out;
    out.reserve(score_map.size());
    for (const auto& kv : score_map) {
        // Require appearing with meaningful weight (e.g. >= 2 targets/diffs)
        if (kv.second >= 5.0) {
            double eff_w = kv.second * (1.0 + 0.15 * std::log2(static_cast<double>(kv.first)));
            out.push_back({kv.first, eff_w});
        }
    }
    std::sort(out.begin(), out.end(), [](const FavFactor& a, const FavFactor& b) {
        if (a.weight != b.weight) return a.weight > b.weight;
        return a.val < b.val;
    });
    if (out.size() > 24) out.resize(24);
    return out;
}

// ---------- Latent-Base H Discovery ----------

struct LatentCluster {
    i64 H = 0;
    std::vector<size_t> target_indices;
    int est_saving = 0;
    i64 sum_abs_err = 0;
};

static std::vector<LatentCluster> discover_latent_bases(const Puzzle& p,
                                                        const std::vector<i64>& uncovered_sorted) {
    const size_t M = uncovered_sorted.size();
    if (M < 3 || p.value_limit < 1000) return {};
    const i128 vl128 = static_cast<i128>(p.value_limit);

    std::vector<i64> sv_sorted = p.starting_values;
    std::sort(sv_sorted.begin(), sv_sorted.end());

    auto est_standalone = [](i64 v) -> int {
        if (v <= 1) return 0;
        int bl = bitlen64(v);
        return std::max(2, (bl + 2) / 3);
    };
    auto est_small_factor = [](i64 v) -> int {
        if (v <= 1) return 0;
        if (v <= 4) return 1;
        if (v <= 32) return 2;
        if (v <= 512) return 3;
        return std::max(3, (bitlen64(v) + 2) / 3);
    };

    std::vector<i64> raw_h;
    raw_h.reserve(M * 32 + 64);
    for (size_t i = 0; i < M; ++i) {
        i64 ti = uncovered_sorted[i];
        if (ti < 1000) continue;
        for (int d = 1; d <= 32; ++d) {
            i64 h0 = (ti + d / 2) / d;
            if (h0 < 1000 || h0 > p.value_limit) continue;
            raw_h.push_back(h0);
        }
    }
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = i + 1; j < M; ++j) {
            i64 g = fast_gcd(uncovered_sorted[i], uncovered_sorted[j]);
            if (g >= 1000 && g <= p.value_limit) {
                raw_h.push_back(g);
                if (g / 2 >= 1000) raw_h.push_back(g / 2);
                if (g / 3 >= 1000) raw_h.push_back(g / 3);
            }
        }
    }
    std::sort(raw_h.begin(), raw_h.end());
    raw_h.erase(std::unique(raw_h.begin(), raw_h.end()), raw_h.end());

    std::vector<i64> seeds;
    seeds.reserve(raw_h.size());
    for (i64 h : raw_h) {
        if (!seeds.empty()) {
            i64 prev = seeds.back();
            if (h - prev <= std::max<i64>(2LL, prev / 400)) continue;
        }
        seeds.push_back(h);
    }

    std::vector<LatentCluster> candidates;
    std::vector<i64> tested_H;
    tested_H.reserve(seeds.size() * 2);

    auto eval_exact_H = [&](i64 H) {
        if (H < 1000 || H > p.value_limit) return;
        if (std::binary_search(sv_sorted.begin(), sv_sorted.end(), H)) return;
        for (i64 ex : tested_H) {
            if (ex == H) return;
        }
        tested_H.push_back(H);

        const i64 strict_tol = std::min<i64>(2000LL, H / 200);
        std::vector<size_t> matched;
        std::vector<i64> mults;
        i64 sum_err = 0;
        int sum_alone = 0;
        int sum_rel = 0;

        for (size_t k = 0; k < M; ++k) {
            i64 tk = uncovered_sorted[k];
            if (tk + strict_tol < H) continue;
            i64 mk = (tk + H / 2) / H;
            if (mk < 1 || mk > 2048) continue;
            i128 prod = static_cast<i128>(mk) * static_cast<i128>(H);
            if (prod > vl128) continue;
            i64 base = static_cast<i64>(prod);
            i64 err = (tk >= base) ? (tk - base) : (base - tk);
            if (err <= strict_tol) {
                matched.push_back(k);
                mults.push_back(mk);
                sum_err += err;
                sum_alone += est_standalone(tk);
                int r_cost = 0;
                if (mk == 1) {
                    r_cost = (err == 0) ? 0 : (1 + est_small_factor(err));
                } else {
                    int m_cost = (mk == 2) ? 1 : (1 + est_small_factor(mk));
                    int e_cost = (err == 0) ? 0 : (1 + est_small_factor(err));
                    r_cost = m_cost + e_cost;
                }
                sum_rel += r_cost;
            }
        }
        if (matched.size() < 3) return;

        i64 g_m = 0;
        for (i64 mk : mults) g_m = (g_m == 0) ? mk : fast_gcd(g_m, mk);
        if (g_m > 1 && static_cast<i128>(H) * g_m <= vl128) {
            return;
        }

        const int h_cost = est_standalone(H);
        const int saving = sum_alone - (h_cost + sum_rel);
        if (saving < 4) return;

        candidates.push_back({H, std::move(matched), saving, sum_err});
    };

    for (i64 h0 : seeds) {
        i128 num = 0;
        i128 den = 0;
        int cnt = 0;
        for (size_t k = 0; k < M; ++k) {
            i64 tk = uncovered_sorted[k];
            if (tk * 2 < h0) continue;
            i64 mk = (tk + h0 / 2) / h0;
            if (mk < 1 || mk > 2048) continue;
            i128 prod = static_cast<i128>(mk) * static_cast<i128>(h0);
            i128 diff = (static_cast<i128>(tk) >= prod) ? (static_cast<i128>(tk) - prod)
                                                        : (prod - static_cast<i128>(tk));
            i64 loose_tol = std::min<i64>(h0 / 10, std::max<i64>(2000LL, 2000LL * mk + 2000LL));
            if (diff <= static_cast<i128>(loose_tol)) {
                num += static_cast<i128>(mk) * static_cast<i128>(tk);
                den += static_cast<i128>(mk) * static_cast<i128>(mk);
                ++cnt;
            }
        }
        if (cnt < 3 || den == 0) continue;

        i64 h_ls = static_cast<i64>((num + den / 2) / den);
        eval_exact_H(h_ls);
        if (h_ls > 1000) eval_exact_H(h_ls - 1);
        if (h_ls < p.value_limit) eval_exact_H(h_ls + 1);
        if (h0 != h_ls) eval_exact_H(h0);
    }

    if (candidates.empty()) return {};

    std::sort(candidates.begin(), candidates.end(),
              [](const LatentCluster& a, const LatentCluster& b) {
                  if (a.est_saving != b.est_saving) return a.est_saving > b.est_saving;
                  if (a.target_indices.size() != b.target_indices.size())
                      return a.target_indices.size() > b.target_indices.size();
                  if (a.sum_abs_err != b.sum_abs_err) return a.sum_abs_err < b.sum_abs_err;
                  return a.H < b.H;
              });

    std::vector<LatentCluster> selected;
    std::vector<uint8_t> assigned(M, 0);
    for (const auto& cand : candidates) {
        if (selected.size() >= 4) break;
        std::vector<size_t> fresh;
        for (size_t ti : cand.target_indices) {
            if (!assigned[ti]) fresh.push_back(ti);
        }
        if (fresh.size() < 3) continue;
        for (size_t ti : fresh) assigned[ti] = 1;
        LatentCluster lc = cand;
        lc.target_indices = std::move(fresh);
        selected.push_back(std::move(lc));
    }
    return selected;
}

// ---------- Incremental Tables for 45-Pool + 3-Scratch (s0, s1, s2) ----------

struct R1Entry {
    uint8_t op;
    uint8_t ra;
    uint8_t rb;
};

struct R3Hit {
    bool found = false;
    bool is_r1r1 = false;  // false: v2 op c (1 scratch); true: v1a op v1b (2 scratches: dest, tmp)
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
                    if (v > vals[s.idx0]) {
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
    STEP_DIV_M,         // 1 op: dst0 = src * m_reg
    STEP_MUL_D,         // 1 op: dst0 = src / d_reg
    STEP_SQRT,          // 1 op: dst0 = src * src
    STEP_HALF,          // 1 op: dst0 = src + src
    STEP_SUB_R,         // 1 op: dst0 = src + r_reg
    STEP_ADD_R,         // 1 op: dst0 = src - r_reg
    STEP_RSUB,          // 1 op: dst0 = r_reg - src
    STEP_2OP_PLUS,      // 2 ops: dst0 = src * m_reg; dst0 = dst0 + r_reg
    STEP_2OP_MINUS,     // 2 ops: dst0 = src * m_reg; dst0 = dst0 - r_reg
    STEP_3OP_PLUS,      // 3 ops: dst1 = three_r1[aux]; dst0 = src * m_reg; dst0 = dst0 + dst1
    STEP_3OP_MINUS,     // 3 ops: dst1 = three_r1[aux]; dst0 = src * m_reg; dst0 = dst0 - dst1
    // Unified M in R1 Jump Steps (use dst0, dst1):
    STEP_R1M_EXACT,
    STEP_R1M_V_PLUS,
    STEP_R1M_V_MINUS,
    STEP_R1M_R1_PLUS,
    STEP_R1M_R1_MINUS,
    STEP_R1M_R2_PLUS,
    STEP_R1M_R2_MINUS,
    // Factor-Guided Divisor Jump Steps (m_idx = pack_shift(shift_reg, shift_kind)):
    STEP_DIVJ_V,          // aux32 = a_reg; dst0 = src * a_reg; optional V shift
    STEP_DIVJ_R1,         // aux32 = r1_idx; dst1 = R1[aux]; dst0 = src * dst1; optional V shift
    STEP_DIVJ_R2,         // aux32 = r2_recipe; dst1 = R2(aux); dst0 = src * dst1; optional V shift
    STEP_DIVJ_R3,         // aux32 = beam_r3_pool idx; dst1 = R3(aux) using dst2; dst0 = src * dst1; optional V shift
    // R1-shifted Factor-Guided Divisor Jumps (m_idx = r1_idx of shift):
    STEP_DIVJ_R2_R1PLUS,  // dst1 = R2(aux32); dst0 = src * dst1; dst1 = R1[m_idx]; dst0 = dst0 + dst1
    STEP_DIVJ_R2_R1MINUS, // dst1 = R2(aux32); dst0 = src * dst1; dst1 = R1[m_idx]; dst0 = dst0 - dst1
    STEP_DIVJ_R3_R1PLUS,  // dst1 = R3(aux32,dst2); dst0 = src * dst1; dst1 = R1[m_idx]; dst0 = dst0 + dst1
    STEP_DIVJ_R3_R1MINUS  // dst1 = R3(aux32,dst2); dst0 = src * dst1; dst1 = R1[m_idx]; dst0 = dst0 - dst1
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
    uint8_t pool_reg = 0;  // valid when found && cost == 0
    std::vector<Instr> ops;
};

static inline bool ops_use_reg(const std::vector<Instr>& ops, uint8_t r) {
    for (const auto& ins : ops) {
        if (ins.i == r || ins.j == r || ins.d == r) return true;
    }
    return false;
}

// ---------- Factor-MITM Solver Context (45-Pool + 3-Scratch s0, s1, s2) ----------

struct FactorMitmContext {
    const Puzzle& puzzle;
    i64 vl;
    int beam_w;
    int max_cost;
    i64 max_plus_v = 10000000LL;

    int pool_cap = 45;
    int protected_count = 0;
    uint8_t s0 = 0;
    uint8_t s1 = 0;
    uint8_t s2 = 0;
    uint8_t one_reg = 0;
    bool has_two_in_pool = false;
    i64 d_max = 1;
    i64 med_d_max = 1;
    i64 r1_max = 0;
    i64 three_r1_max = 0;
    uint32_t clock_tick = 1;

    // Pool arrays indexed by slot 0..K-1 (K <= pool_cap <= 45).
    std::vector<i64> pvals;
    std::vector<uint8_t> pregs;
    std::vector<FastDiv> pfast;
    std::vector<uint8_t> p_is_target;
    std::vector<uint8_t> p_is_latent;
    std::vector<uint32_t> p_last_used;
    std::vector<uint32_t> p_use_count;
    int reg_to_slot[64];

    std::vector<uint8_t> free_pool_regs;

    // Sorted slot indices
    std::vector<uint8_t> sorted_all_slots;      // ascending by pvals[slot]
    std::vector<uint8_t> sorted_m_ge2_slots;    // pvals[slot] >= 2, ascending
    std::vector<uint8_t> sorted_small_d_slots;  // 2 <= pvals[slot] <= 64, ascending
    std::vector<uint8_t> three_m_slots;         // 16 <= pvals[slot] <= MEDIUM_ANCHOR_MAX

    // Fast lookup maps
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

    std::vector<Instr> init_ops;

    // Reusable search buffers
    GenValSet expanded_set;
    std::vector<BeamNode> node_pool;
    std::vector<std::vector<LayerItem>> layers;
    std::vector<R3Hit> beam_r3_pool;

    FactorMitmContext(const Puzzle& p, int bw, int mc, R2Table& r2t)
        : puzzle(p), vl(p.value_limit), beam_w(bw), max_cost(mc), r2_table(r2t) {
        expanded_set.init(65536);
        layers.resize(static_cast<size_t>(max_cost) + 1);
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

    void rebuild_pool_map() {
        pool_map.init(std::max<size_t>(64, pvals.size() * 2));
        for (size_t i = 0; i < pvals.size(); ++i) {
            pool_map.insert_if_absent(pvals[i], pregs[i]);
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

    void rebuild_r2_full() {
        r2_table.clear();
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

    struct HarvestAction {
        size_t step_k;
        i64 val;
        bool is_new_slot;
        uint8_t reg;
        int victim_slot;
        bool is_target;
        bool is_latent;
    };

    void commit_harvest_batch(const std::vector<HarvestAction>& actions) {
        if (actions.empty()) return;

        bool any_replace = false;
        bool any_evicted_med = false;
        for (const auto& act : actions) {
            if (!act.is_new_slot) {
                any_replace = true;
                if (pvals[act.victim_slot] <= MEDIUM_ANCHOR_MAX) any_evicted_med = true;
            }
        }

        if (!any_replace) {
            const size_t old_K = pvals.size();
            const size_t old_r1_sz = r1_vals.size();
            const size_t old_tr1_sz = three_r1_vals.size();
            std::vector<uint8_t> new_slots;
            new_slots.reserve(actions.size());

            for (const auto& act : actions) {
                const uint8_t sl = static_cast<uint8_t>(pvals.size());
                pvals.push_back(act.val);
                pregs.push_back(act.reg);
                FastDiv fd;
                fd.init(act.val);
                pfast.push_back(fd);
                p_is_target.push_back(act.is_target ? 1 : 0);
                p_is_latent.push_back(act.is_latent ? 1 : 0);
                p_last_used.push_back(++clock_tick);
                p_use_count.push_back(0);
                reg_to_slot[act.reg] = sl;
                pool_map.insert_if_absent(act.val, act.reg);
                new_slots.push_back(sl);
            }

            const size_t new_K = pvals.size();
            refresh_sorted_lists();

            for (uint8_t nsl : new_slots) {
                for (size_t j = 0; j < new_K; ++j) {
                    add_r1_pair(pvals[nsl], pregs[nsl], pvals[j], pregs[j]);
                }
            }
            const size_t new_r1_sz = r1_vals.size();
            refresh_r1_sorted_lists();

            if (!r2_table.full) {
                for (size_t ri = 0; ri < old_r1_sz && !r2_table.full; ++ri) {
                    for (uint8_t nsl : new_slots) {
                        add_r2_r1_slot(static_cast<uint16_t>(ri), nsl);
                        if (r2_table.full) break;
                    }
                }
                for (size_t ri = old_r1_sz; ri < new_r1_sz && !r2_table.full; ++ri) {
                    add_r2_self_for_r1(static_cast<uint16_t>(ri));
                    for (uint8_t sl : sorted_all_slots) {
                        add_r2_r1_slot(static_cast<uint16_t>(ri), sl);
                        if (r2_table.full) break;
                    }
                }
            }

            for (uint8_t nsl : new_slots) {
                two_plus[nsl].clear();
                two_minus[nsl].clear();
                if (pvals[nsl] >= 2) {
                    for (size_t ri = 0; ri < new_K; ++ri) {
                        i64 q_u, rem;
                        pfast[nsl].divmod(pvals[ri], q_u, rem);
                        two_plus[nsl].add(rem, static_cast<uint8_t>(ri));
                        two_minus[nsl].add((rem == 0) ? 0 : (pvals[nsl] - rem),
                                           static_cast<uint8_t>(ri));
                    }
                }
            }
            for (size_t mi = 0; mi < old_K; ++mi) {
                const i64 m = pvals[mi];
                if (m < 2) continue;
                for (uint8_t nsl : new_slots) {
                    i64 q_u, rem;
                    pfast[mi].divmod(pvals[nsl], q_u, rem);
                    two_plus[mi].add(rem, nsl);
                    two_minus[mi].add((rem == 0) ? 0 : (m - rem), nsl);
                }
            }

            bool any_new_med = false;
            for (uint8_t nsl : new_slots) {
                if (pvals[nsl] <= MEDIUM_ANCHOR_MAX) {
                    any_new_med = true;
                    for (size_t j = 0; j < new_K; ++j) {
                        if (pvals[j] <= MEDIUM_ANCHOR_MAX) {
                            add_three_r1_pair(pvals[nsl], pregs[nsl], pvals[j], pregs[j]);
                        }
                    }
                }
            }
            if (any_new_med) {
                const size_t new_tr1_sz = three_r1_vals.size();
                for (uint8_t m_slot : three_m_slots) {
                    bool is_new = (m_slot >= old_K);
                    if (is_new) {
                        index_three_range_for_m(m_slot, 0, new_tr1_sz);
                    } else if (new_tr1_sz > old_tr1_sz) {
                        index_three_range_for_m(m_slot, old_tr1_sz, new_tr1_sz);
                    }
                }
            }
            return;
        }

        // At least one register was overwritten/evicted -> apply updates and rebuild cleanly!
        std::vector<uint8_t> touched_med_slots;
        for (const auto& act : actions) {
            if (act.is_new_slot) {
                const uint8_t sl = static_cast<uint8_t>(pvals.size());
                pvals.push_back(act.val);
                pregs.push_back(act.reg);
                FastDiv fd;
                fd.init(act.val);
                pfast.push_back(fd);
                p_is_target.push_back(act.is_target ? 1 : 0);
                p_is_latent.push_back(act.is_latent ? 1 : 0);
                p_last_used.push_back(++clock_tick);
                p_use_count.push_back(0);
                reg_to_slot[act.reg] = sl;
                if (act.val <= MEDIUM_ANCHOR_MAX) touched_med_slots.push_back(sl);
            } else {
                const uint8_t sl = static_cast<uint8_t>(act.victim_slot);
                pvals[sl] = act.val;
                pfast[sl].init(act.val);
                p_is_target[sl] = act.is_target ? 1 : 0;
                p_is_latent[sl] = act.is_latent ? 1 : 0;
                p_last_used[sl] = ++clock_tick;
                p_use_count[sl] = 0;
                if (act.val <= MEDIUM_ANCHOR_MAX) touched_med_slots.push_back(sl);
            }
        }

        rebuild_pool_map();
        refresh_sorted_lists();
        rebuild_two_full();
        rebuild_r1_full();
        rebuild_r2_full();  // O(1) epoch bump + clean rebuild: ZERO stale registers!

        if (any_evicted_med) {
            rebuild_three_full();
        } else if (!touched_med_slots.empty()) {
            const size_t K = pvals.size();
            const size_t old_tr1_sz = three_r1_vals.size();
            for (uint8_t sl : touched_med_slots) {
                for (size_t j = 0; j < K; ++j) {
                    if (pvals[j] <= MEDIUM_ANCHOR_MAX) {
                        add_three_r1_pair(pvals[sl], pregs[sl], pvals[j], pregs[j]);
                    }
                }
            }
            const size_t new_tr1_sz = three_r1_vals.size();
            for (uint8_t m_slot : three_m_slots) {
                bool is_touched = false;
                for (uint8_t ts : touched_med_slots) {
                    if (ts == m_slot) {
                        is_touched = true;
                        break;
                    }
                }
                if (is_touched) {
                    index_three_range_for_m(m_slot, 0, new_tr1_sz);
                } else if (new_tr1_sz > old_tr1_sz) {
                    index_three_range_for_m(m_slot, old_tr1_sz, new_tr1_sz);
                }
            }
        }
    }

    // Build initial small seed dictionary up to K_seed (45-pool + 3-scratch: s0, s1, s2).
    // Supports optional puzzle-tailored factor bias toward `fav_factors`.
    bool build_seed_dictionary(int target_K_seed, i64 seed_max_d,
                               const std::vector<i64>& uncovered_sorted,
                               bool use_factor_bias,
                               const std::vector<FavFactor>& fav_factors) {
        const int R = puzzle.registers;
        const int n_sv = static_cast<int>(puzzle.starting_values.size());
        if (R < 5 || R > 62) return false;
        pool_cap = R - 3;

        pvals.clear();
        pregs.clear();
        pfast.clear();
        p_is_target.clear();
        p_is_latent.clear();
        p_last_used.clear();
        p_use_count.clear();
        free_pool_regs.clear();
        init_ops.clear();
        std::memset(reg_to_slot, -1, sizeof(reg_to_slot));
        pool_map.init(64);
        clock_tick = 1;

        bool reg_taken[64];
        std::memset(reg_taken, 0, sizeof(reg_taken));

        for (int idx = 0; idx < n_sv; ++idx) {
            i64 v = puzzle.starting_values[idx];
            if (pool_map.insert_if_absent(v, static_cast<uint8_t>(idx))) {
                uint8_t sl = static_cast<uint8_t>(pvals.size());
                pvals.push_back(v);
                pregs.push_back(static_cast<uint8_t>(idx));
                FastDiv fd;
                fd.init(v);
                pfast.push_back(fd);
                p_is_target.push_back(0);
                p_is_latent.push_back(0);
                p_last_used.push_back(++clock_tick);
                p_use_count.push_back(0);
                reg_to_slot[idx] = sl;
                reg_taken[idx] = true;
            }
        }

        std::vector<uint8_t> avail;
        for (int r = n_sv; r < R; ++r) {
            if (!reg_taken[r]) avail.push_back(static_cast<uint8_t>(r));
        }
        for (int r = 0; r < n_sv; ++r) {
            if (!reg_taken[r]) avail.push_back(static_cast<uint8_t>(r));
        }

        const bool has_one = (pool_map.find(1) != nullptr);
        const size_t need_free = has_one ? 3 : 4;
        if (avail.size() < need_free) return false;

        // Allocate 3 dedicated scratch registers: s2, s1, s0.
        s2 = avail.back();
        avail.pop_back();
        s1 = avail.back();
        avail.pop_back();
        s0 = avail.back();
        avail.pop_back();

        size_t avail_ptr = 0;
        if (has_one) {
            one_reg = *pool_map.find(1);
        } else {
            one_reg = avail[avail_ptr++];
            init_ops.push_back({OP_DIV, 0, 0, one_reg});
            uint8_t sl = static_cast<uint8_t>(pvals.size());
            pool_map.insert_if_absent(1, one_reg);
            pvals.push_back(1);
            pregs.push_back(one_reg);
            FastDiv fd;
            fd.init(1);
            pfast.push_back(fd);
            p_is_target.push_back(0);
            p_is_latent.push_back(0);
            p_last_used.push_back(++clock_tick);
            p_use_count.push_back(0);
            reg_to_slot[one_reg] = sl;
        }

        int max_possible_K = static_cast<int>(pvals.size() + (avail.size() - avail_ptr));
        int eff_K = std::min(target_K_seed, max_possible_K);
        int n_add = std::max(0, eff_K - static_cast<int>(pvals.size()));

        double max_fav_w = 1.0;
        if (use_factor_bias && !fav_factors.empty()) {
            max_fav_w = std::max(1.0, fav_factors[0].weight);
        }

        i64 L = std::min(vl, seed_max_d);
        if (L >= 2 && n_add > 0) {
            auto is_uncovered = [&](i64 v) -> bool {
                auto it = std::lower_bound(uncovered_sorted.begin(), uncovered_sorted.end(), v);
                return it != uncovered_sorted.end() && *it == v;
            };

            for (int step = 0; step < n_add; ++step) {
                double target_scale;
                if (n_add == 1) {
                    target_scale = static_cast<double>(L);
                } else {
                    double frac = static_cast<double>(step) / static_cast<double>(n_add - 1);
                    target_scale = 2.0 * std::pow(static_cast<double>(L) / 2.0, frac);
                }
                double log_target = std::log(std::max(1.0, target_scale));

                bool found_cand = false;
                double best_score = 1e30;
                i64 best_val = 0;
                Instr best_ins{0, 0, 0, 0};

                const size_t cur_n = pvals.size();
                auto consider = [&](i64 val, uint8_t op, uint8_t ra, uint8_t rb) {
                    if (val < 1 || val > vl) return;
                    if (pool_map.find(val) != nullptr) return;
                    double score = std::fabs(std::log(static_cast<double>(val)) - log_target);

                    bool is_fav = false;
                    if (use_factor_bias && !fav_factors.empty()) {
                        for (size_t fi = 0; fi < fav_factors.size(); ++fi) {
                            const i64 fv = fav_factors[fi].val;
                            const double wn = fav_factors[fi].weight / max_fav_w;
                            if (val == fv) {
                                score -= 1.35 * (0.5 + 0.5 * wn);
                                is_fav = true;
                                break;
                            }
                            if (val >= 3 && fv > val && (fv % val) == 0 && score < 1.2) {
                                score -= 0.40 * (0.5 + 0.5 * wn);
                                break;
                            }
                            i64 diff = (fv > val) ? (fv - val) : (val - fv);
                            if (diff <= 32 && score < 1.2) {
                                score -= 0.30 * (0.5 + 0.5 * wn);
                                break;
                            }
                        }
                    }

                    if (!is_fav && target_scale >= 16.0) {
                        if ((val & 1LL) == 0) score += 0.12;
                        if ((val % 3) == 0) score += 0.04;
                        if ((val % 5) == 0) score += 0.02;
                        for (size_t k = 0; k < cur_n; ++k) {
                            i64 dk = pvals[k];
                            if (dk >= 16 && (val % dk == 0 || (val >= 16 && dk % val == 0))) {
                                score += 0.05;
                                break;
                            }
                        }
                    }
                    if (score < 0.80 && is_uncovered(val)) {
                        score -= 0.55;
                    }
                    if (!found_cand || score < best_score ||
                        (score == best_score && val < best_val)) {
                        found_cand = true;
                        best_score = score;
                        best_val = val;
                        best_ins = {op, ra, rb, 0};
                    }
                };

                for (size_t i = 0; i < cur_n; ++i) {
                    const i64 a = pvals[i];
                    const uint8_t ra = pregs[i];
                    for (size_t j = i; j < cur_n; ++j) {
                        const i64 b = pvals[j];
                        const uint8_t rb = pregs[j];

                        i128 s = static_cast<i128>(a) + static_cast<i128>(b);
                        if (s <= static_cast<i128>(vl)) {
                            consider(static_cast<i64>(s), OP_ADD, ra, rb);
                        }
                        i128 p = static_cast<i128>(a) * static_cast<i128>(b);
                        if (p <= static_cast<i128>(vl)) {
                            consider(static_cast<i64>(p), OP_MUL, ra, rb);
                        }
                        if (a > b) {
                            consider(a - b, OP_SUB, ra, rb);
                        } else if (b > a) {
                            consider(b - a, OP_SUB, rb, ra);
                        }
                        if (b >= 2 && a >= b && (a % b) == 0) {
                            consider(a / b, OP_DIV, ra, rb);
                        } else if (a >= 2 && b > a && (b % a) == 0) {
                            consider(b / a, OP_DIV, rb, ra);
                        }
                    }
                }

                if (!found_cand) break;
                uint8_t dest_reg = avail[avail_ptr++];
                best_ins.d = dest_reg;
                init_ops.push_back(best_ins);

                uint8_t sl = static_cast<uint8_t>(pvals.size());
                pool_map.insert_if_absent(best_val, dest_reg);
                pvals.push_back(best_val);
                pregs.push_back(dest_reg);
                FastDiv fd;
                fd.init(best_val);
                pfast.push_back(fd);
                p_is_target.push_back(is_uncovered(best_val) ? 1 : 0);
                p_is_latent.push_back(0);
                p_last_used.push_back(++clock_tick);
                p_use_count.push_back(0);
                reg_to_slot[dest_reg] = sl;
            }
        }

        protected_count = static_cast<int>(pvals.size());

        while (avail_ptr < avail.size()) {
            free_pool_regs.push_back(avail[avail_ptr++]);
        }

        max_plus_v = std::max<i64>(uncovered_sorted.empty() ? vl : uncovered_sorted.back(), 10000000LL);
        refresh_sorted_lists();
        rebuild_r1_full();
        rebuild_r2_full();
        rebuild_two_full();
        rebuild_three_full();
        return true;
    }

    // ---------- Parameterized Emitters (work into ANY (dest, tmp) scratch pair!) ----------

    inline void emit_r1(uint16_t r1_idx, uint8_t dest, std::vector<Instr>& out) const {
        const R1Entry& e = r1_entries[r1_idx];
        out.push_back({e.op, e.ra, e.rb, dest});
    }

    inline void emit_three_r1(uint16_t tr1_idx, uint8_t dest, std::vector<Instr>& out) const {
        const R1Entry& e = three_r1_entries[tr1_idx];
        out.push_back({e.op, e.ra, e.rb, dest});
    }

    inline void emit_r2_packed(uint32_t recipe, uint8_t dest, std::vector<Instr>& out) const {
        const uint8_t ra = static_cast<uint8_t>(recipe & 63U);
        const uint8_t rb = static_cast<uint8_t>((recipe >> 6) & 63U);
        const uint8_t rc = static_cast<uint8_t>((recipe >> 12) & 63U);
        const uint8_t op1 = static_cast<uint8_t>((recipe >> 18) & 3U);
        const uint8_t op2 = static_cast<uint8_t>((recipe >> 20) & 7U);

        out.push_back({op1, ra, rb, dest});
        if (rc == R2_SELF_RC) {
            out.push_back({(op2 == R2_OP_ADD) ? OP_ADD : OP_MUL, dest, dest, dest});
        } else if (op2 == R2_OP_ADD) {
            out.push_back({OP_ADD, dest, rc, dest});
        } else if (op2 == R2_OP_SUB) {
            out.push_back({OP_SUB, dest, rc, dest});
        } else if (op2 == R2_OP_RSUB) {
            out.push_back({OP_SUB, rc, dest, dest});
        } else if (op2 == R2_OP_MUL) {
            out.push_back({OP_MUL, dest, rc, dest});
        } else if (op2 == R2_OP_DIV) {
            out.push_back({OP_DIV, dest, rc, dest});
        } else {
            out.push_back({OP_DIV, rc, dest, dest});
        }
    }

    inline void emit_r3(const R3Hit& hit, uint8_t dest, uint8_t tmp, std::vector<Instr>& out) const {
        if (!hit.is_r1r1) {
            emit_r2_packed(hit.r2_recipe, dest, out);
            if (hit.rc == R2_SELF_RC) {
                out.push_back({(hit.op == R2_OP_ADD) ? OP_ADD : OP_MUL, dest, dest, dest});
            } else if (hit.op == R2_OP_ADD) {
                out.push_back({OP_ADD, dest, hit.rc, dest});
            } else if (hit.op == R2_OP_SUB) {
                out.push_back({OP_SUB, dest, hit.rc, dest});
            } else if (hit.op == R2_OP_RSUB) {
                out.push_back({OP_SUB, hit.rc, dest, dest});
            } else if (hit.op == R2_OP_MUL) {
                out.push_back({OP_MUL, dest, hit.rc, dest});
            } else if (hit.op == R2_OP_DIV) {
                out.push_back({OP_DIV, dest, hit.rc, dest});
            } else {
                out.push_back({OP_DIV, hit.rc, dest, dest});
            }
        } else {
            emit_r1(hit.r1_a, dest, out);
            emit_r1(hit.r1_b, tmp, out);
            out.push_back({hit.op, dest, tmp, dest});
        }
    }

    inline void emit_r4(const R4Hit& hit, uint8_t dest, uint8_t tmp, std::vector<Instr>& out) const {
        emit_r2_packed(hit.r2_recipe, dest, out);
        emit_r1(hit.r1_idx, tmp, out);
        if (hit.op == R2_OP_ADD) {
            out.push_back({OP_ADD, dest, tmp, dest});
        } else if (hit.op == R2_OP_SUB) {
            out.push_back({OP_SUB, dest, tmp, dest});
        } else if (hit.op == R2_OP_RSUB) {
            out.push_back({OP_SUB, tmp, dest, dest});
        } else if (hit.op == R2_OP_MUL) {
            out.push_back({OP_MUL, dest, tmp, dest});
        } else if (hit.op == R2_OP_DIV) {
            out.push_back({OP_DIV, dest, tmp, dest});
        } else {
            out.push_back({OP_DIV, tmp, dest, dest});
        }
    }

    static inline void emit_shift(ShiftKind sk, uint8_t shift_reg, uint8_t dst,
                                  std::vector<Instr>& out) {
        if (sk == SHIFT_PLUS_V) {
            out.push_back({OP_ADD, dst, shift_reg, dst});
        } else if (sk == SHIFT_MINUS_V) {
            out.push_back({OP_SUB, dst, shift_reg, dst});
        } else if (sk == SHIFT_DIV_V) {
            out.push_back({OP_DIV, dst, shift_reg, dst});
        }
    }

    // ---------- Terminal Checks (R2 / R3 / R4) ----------

    bool lookup_r2(i64 x, uint32_t& out_recipe, bool allow_fallback = false) const {
        if (x < 1 || x > vl) return false;
        if (r2_table.find(x, out_recipe)) return true;
        if (!allow_fallback || !r2_table.full || r1_max == 0) return false;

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
        for (uint8_t sl : sorted_all_slots) {
            const i64 c = pvals[sl];
            const uint8_t rc = pregs[sl];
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
            if (c >= 2 && x >= c && x128 <= r1m128 * static_cast<i128>(c)) {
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
            if (c >= 2) {
                i128 xc = x128 * static_cast<i128>(c);
                if (xc <= vl128 && xc <= r1m128) {
                    if (const uint16_t* p = r1_find_fast(static_cast<i64>(xc))) {
                        const R1Entry& e = r1_entries[*p];
                        out_recipe = pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_DIV);
                        return true;
                    }
                }
            }
            if (c > x && (c % x) == 0 && (c / x) <= r1_max) {
                if (const uint16_t* p = r1_find_fast(c / x)) {
                    const R1Entry& e = r1_entries[*p];
                    out_recipe = pack_r2_recipe(e.ra, e.rb, rc, e.op, R2_OP_RDIV);
                    return true;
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

    // Collect up to `limit` prioritized pool slots for shifted factorization (x +- r).
    // Takes smallest values first (highest hit rate & smallest shifts), plus a few larger useful anchors.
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
        // Pick remaining evenly from medium/larger pool values
        const size_t rem = limit - small_cnt;
        const size_t span = K - small_cnt;
        for (size_t k = 0; k < rem; ++k) {
            size_t idx = small_cnt + (k * span) / rem;
            out.push_back(sorted_all_slots[idx]);
        }
    }

    // ---------- Backward Beam Search with Factor-Guided Divisor Jumps ----------
    // Parameterized by scratch registers (dst0, dst1, dst2).
    // - Full 3-scratch mode: (s0, s1, s2) -> supports ALL divisor jumps including R3_R1R1!
    // - 2-scratch mode: (s1, s2, INVALID_REG) -> NEVER writes to s0! Used for B in balanced tree splits.

    SearchResult search_into(i64 val, int budget, uint8_t dst0, uint8_t dst1, uint8_t dst2,
                             int cur_beam_w = -1, bool enable_deep_scans = true,
                             bool enable_factor_jumps = true, bool allow_root_r4 = false,
                             bool allow_root_r1m = false) {
        SearchResult res;
        if (budget < 0 || val < 1 || val > vl) return res;
        const int eff_beam_w = (cur_beam_w > 0) ? cur_beam_w : beam_w;
        const bool has_3rd_scratch = (dst2 != INVALID_REG);

        // Exact terminal checks at root (cost 0..4).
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
            R3Hit r3 = check_r3(val, true);
            if (r3.found) {
                res.found = true;
                res.cost = 3;
                emit_r3(r3, dst0, dst1, res.ops);
                return res;
            }
        }
        if (budget == 3) return res;

        if (enable_deep_scans || allow_root_r4) {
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

        // Helper for Factor-Guided Divisor-in-R2/R3 Jumps on node `x` at layer `g`.
        struct R3Cand {
            i64 div_a;
            i64 cofac_b;
            uint16_t shift_pack;  // pack_shift(sreg, sk) for V-shifts, or r1_idx for R1-shifts
            int shift_ops;        // 0 (none), 1 (V-shift), 2 (R1-shift)
            int cofac_c2;         // 0, 1, 2, or INF_COST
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
            if (x < 64 || g + 2 >= best_total) return;

            r3_cands.clear();
            const u64 r2_scale = static_cast<u64>(std::max<i64>(1000000LL, r2_table.max_val));
            const i128 r2m128 = static_cast<i128>(r2_table.max_val);
            const i128 r1m128 = static_cast<i128>(r1_max);
            const i128 max_r3_v2c_bound =
                std::max(r2m128 * static_cast<i128>(d_max), r2m128 + static_cast<i128>(d_max));
            const i128 max_r3_r1r1_bound =
                std::max(r1m128 * r1m128, r1m128 + r1m128);
            const i128 max_r3_bound = has_3rd_scratch
                                          ? std::max(max_r3_v2c_bound, max_r3_r1r1_bound)
                                          : max_r3_v2c_bound;

            auto process_factored_N = [&](i64 N, const PrimePowerList& pp, ShiftKind sk,
                                          uint8_t sreg, i64 shift_val, int s_ops) {
                if (N < 16 || pp.empty()) return;
                if (pp.size() == 1 && pp[0].second == 1) return;

                const uint16_t spack = pack_shift(sreg, sk);
                const size_t div_cap = (g == 0) ? 256 : 160;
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
                        (B < cap_r3 || B <= max_term_val) && r3_cands.size() < 1024) {
                        int bc2 = (B <= max_term_val) ? fast_cost_le2(B) : INF_COST;
                        r3_cands.push_back({A, B, spack, s_ops, bc2, STEP_DIVJ_R3});
                    }
                };

                for (i64 d : div_buf) {
                    if (d <= 1 || d > sq) continue;
                    i64 co = N / d;
                    try_divisor_pair(d, co);
                    if (co != d) {
                        try_divisor_pair(co, d);
                    }
                }
            };

            // R1-shifted factorization: N = x - r1 (forward +r1) or x + r1 (forward -r1), shift_ops = 2.
            auto process_factored_N_r1shift = [&](i64 N, const PrimePowerList& pp,
                                                  uint16_t r1_idx, bool is_plus) {
                if (N < 64 || pp.empty()) return;
                if (pp.size() == 1 && pp[0].second == 1) return;

                const int ng_r2 = g + 5;  // 2 (R2) + 1 (*) + 2 (R1 shift)
                const int ng_r3 = g + 6;  // 3 (R3) + 1 (*) + 2 (R1 shift)
                if (ng_r2 >= best_total) return;

                enumerate_divisors_from_pp_into(static_cast<u64>(N), pp, div_buf, div_tmp, 192, r2_scale);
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
                        B <= max_term_val && r3_cands.size() < 1024) {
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
            const bool allow_cache_ins = (g == 0) || (fc.cache.size() < 24576);

            // (1) Direct N = x
            const PrimePowerList pp_x = fc.factorize(static_cast<u64>(x), rho_cap_direct, allow_cache_ins);
            process_factored_N(x, pp_x, SHIFT_NONE, 0, 0, 0);

            // (2) Exact-division trick N = x * d (2 <= d <= 64, merges prime factorizations with ZERO Rho!)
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

            // (3) Shifted factorization N = x - r and N = x + r for prioritized r in V
            if (g + 3 < best_total && max_r_shifts > 0) {
                select_shift_slots(max_r_shifts, shift_slots);
                for (size_t si = 0; si < shift_slots.size() && g + 3 < best_total; ++si) {
                    uint8_t rsl = shift_slots[si];
                    const i64 r = pvals[rsl];
                    const uint8_t rreg = pregs[rsl];
                    const int eff_rcap = (g == 0 && si < 16) ? rho_cap_shift : std::min(rho_cap_shift, 12000);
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

            // (3b) R1-shifted factorization at root (g == 0) for up to `max_r1_shifts` smallest R1 values
            if (g == 0 && g + 5 < best_total && max_r1_shifts > 0 && !r1_sorted_asc.empty()) {
                const size_t nr1 = std::min<size_t>(r1_sorted_asc.size(), max_r1_shifts);
                for (size_t ri = 0; ri < nr1 && g + 5 < best_total; ++ri) {
                    const uint16_t r1_idx = r1_sorted_asc[ri];
                    const i64 r = r1_vals[r1_idx];
                    if (x > r + 63) {
                        const i64 xm = x - r;
                        const PrimePowerList& ppm = fc.factorize(static_cast<u64>(xm), 10000, allow_cache_ins);
                        process_factored_N_r1shift(xm, ppm, r1_idx, true);
                    }
                    if (static_cast<i128>(x) + static_cast<i128>(r) <= vl128) {
                        const i64 xp = x + r;
                        const PrimePowerList& ppp = fc.factorize(static_cast<u64>(xp), 10000, allow_cache_ins);
                        process_factored_N_r1shift(xp, ppp, r1_idx, false);
                    }
                }
            }

            // (4) Evaluate top R3 divisor candidates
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
                i64 prev_a = -1;
                i64 prev_b = -1;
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
                        ((is_instant && r1r1_done < max_r3_r1r1_checks + 6) ||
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

            // R3 terminal checks on pruned beam
            if (g > 0 && g + 3 < best_total) {
                const size_t n_v2c = std::min<size_t>(cur.size(), enable_deep_scans ? 48 : 16);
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
                if (enable_deep_scans && g + 3 < best_total) {
                    const size_t n_r1r1 = std::min<size_t>(cur.size(), 16);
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

            // R4 terminal checks on pruned beam
            if (enable_deep_scans && g > 0 && g + 4 < best_total) {
                const size_t n_r4 = std::min<size_t>(cur.size(), (g <= 2) ? 14 : 8);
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

            // Factor-Guided Divisor Jumps on root T (g == 0) and top ~16 smallest nodes in early layers (x > 10^6)
            if (enable_factor_jumps && g <= 2 && g + 2 < best_total) {
                if (g == 0) {
                    if (has_3rd_scratch && enable_deep_scans) {
                        run_divisor_jumps_for_node(0, cur[0].val, cur[0].nid,
                                                   32, 24, 8, 20000, 18000, 48, 12);
                    } else {
                        run_divisor_jumps_for_node(0, cur[0].val, cur[0].nid,
                                                   0, 0, 4, 8000, 0, 12, 0);
                    }
                } else if (has_3rd_scratch && enable_deep_scans) {
                    const size_t max_nodes = (g == 1) ? 16 : 8;
                    const size_t n_f = std::min<size_t>(cur.size(), max_nodes);
                    const size_t r_sh = (g == 1) ? 8 : 3;
                    const size_t d_ml = (g == 1) ? 4 : 2;
                    const int r_cap_d = (g == 1) ? 10000 : 6000;
                    const int r_cap_s = (g == 1) ? 6000 : 3500;
                    const size_t r3v = (g == 1) ? 16 : 6;
                    const size_t r3r = (g == 1) ? 3 : 0;
                    for (size_t ci = 0; ci < n_f && g + 2 < best_total; ++ci) {
                        if (cur[ci].val > 1000000LL) {
                            run_divisor_jumps_for_node(g, cur[ci].val, cur[ci].nid,
                                                       r_sh, 0, d_ml, r_cap_d, r_cap_s, r3v, r3r);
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

            // Unified M in R1 Jump Scan (full depth for main beam; root-only when allow_root_r1m)
            if ((enable_deep_scans || (allow_root_r1m && g == 0)) && !r1_ge16_desc.empty() &&
                g <= 3 && g3 < best_total) {
                const size_t jump_limit = (g == 0) ? 1 : ((g == 1) ? 32 : ((g == 2) ? 20 : 10));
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
                const bool do_g3 = (g3 < best_total);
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
                        const size_t max_small = std::min<size_t>(sorted_small_d_slots.size(), 8);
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
            emit_r3(best_term_r3, dst0, dst1, res.ops);
            src_reg = dst0;
        } else if (best_term == TERM_R4) {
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
                    emit_three_r1(static_cast<uint16_t>(node.aux32), dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, mreg, dst0});
                    res.ops.push_back({OP_ADD, dst0, dst1, dst0});
                    break;
                case STEP_3OP_MINUS:
                    emit_three_r1(static_cast<uint16_t>(node.aux32), dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, mreg, dst0});
                    res.ops.push_back({OP_SUB, dst0, dst1, dst0});
                    break;
                case STEP_R1M_EXACT:
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    break;
                case STEP_R1M_V_PLUS:
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    res.ops.push_back({OP_ADD, dst0, static_cast<uint8_t>(node.aux32), dst0});
                    break;
                case STEP_R1M_V_MINUS:
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    res.ops.push_back({OP_SUB, dst0, static_cast<uint8_t>(node.aux32), dst0});
                    break;
                case STEP_R1M_R1_PLUS:
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_r1(static_cast<uint16_t>(node.aux32), dst1, res.ops);
                    res.ops.push_back({OP_ADD, dst0, dst1, dst0});
                    break;
                case STEP_R1M_R1_MINUS:
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_r1(static_cast<uint16_t>(node.aux32), dst1, res.ops);
                    res.ops.push_back({OP_SUB, dst0, dst1, dst0});
                    break;
                case STEP_R1M_R2_PLUS:
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_r2_packed(node.aux32, dst1, res.ops);
                    res.ops.push_back({OP_ADD, dst0, dst1, dst0});
                    break;
                case STEP_R1M_R2_MINUS:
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
                    uint8_t sreg = static_cast<uint8_t>(node.m_idx & 0xFFU);
                    ShiftKind sk = static_cast<ShiftKind>(node.m_idx >> 8);
                    emit_r1(static_cast<uint16_t>(node.aux32), dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_shift(sk, sreg, dst0, res.ops);
                    break;
                }
                case STEP_DIVJ_R2: {
                    uint8_t sreg = static_cast<uint8_t>(node.m_idx & 0xFFU);
                    ShiftKind sk = static_cast<ShiftKind>(node.m_idx >> 8);
                    emit_r2_packed(node.aux32, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_shift(sk, sreg, dst0, res.ops);
                    break;
                }
                case STEP_DIVJ_R3: {
                    uint8_t sreg = static_cast<uint8_t>(node.m_idx & 0xFFU);
                    ShiftKind sk = static_cast<ShiftKind>(node.m_idx >> 8);
                    const R3Hit& h = beam_r3_pool[node.aux32];
                    if (h.is_r1r1 && dst2 == INVALID_REG) return SearchResult{};
                    emit_r3(h, dst1, h.is_r1r1 ? dst2 : dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_shift(sk, sreg, dst0, res.ops);
                    break;
                }
                case STEP_DIVJ_R2_R1PLUS:
                    emit_r2_packed(node.aux32, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_ADD, dst0, dst1, dst0});
                    break;
                case STEP_DIVJ_R2_R1MINUS:
                    emit_r2_packed(node.aux32, dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_SUB, dst0, dst1, dst0});
                    break;
                case STEP_DIVJ_R3_R1PLUS: {
                    const R3Hit& h = beam_r3_pool[node.aux32];
                    if (h.is_r1r1 && dst2 == INVALID_REG) return SearchResult{};
                    emit_r3(h, dst1, h.is_r1r1 ? dst2 : dst1, res.ops);
                    res.ops.push_back({OP_MUL, src_reg, dst1, dst0});
                    emit_r1(node.m_idx, dst1, res.ops);
                    res.ops.push_back({OP_ADD, dst0, dst1, dst0});
                    break;
                }
                case STEP_DIVJ_R3_R1MINUS: {
                    const R3Hit& h = beam_r3_pool[node.aux32];
                    if (h.is_r1r1 && dst2 == INVALID_REG) return SearchResult{};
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

    void build_binary_into_s0(i64 val, std::vector<Instr>& out) const {
        out.clear();
        if (val == 1) return;
        int msb = 63 - __builtin_clzll(static_cast<u64>(val));
        out.push_back({OP_ADD, one_reg, one_reg, s0});
        if ((val >> (msb - 1)) & 1LL) {
            out.push_back({OP_ADD, s0, one_reg, s0});
        }
        for (int bit = msb - 2; bit >= 0; --bit) {
            out.push_back({OP_ADD, s0, s0, s0});
            if ((val >> bit) & 1LL) {
                out.push_back({OP_ADD, s0, one_reg, s0});
            }
        }
    }

    bool validate_candidate_ops(const i64 sim_regs[64], const uint8_t sim_def[64],
                                const std::vector<Instr>& ops, i64 expected_val) const {
        if (ops.empty()) return false;
        i64 r[64];
        uint8_t d[64];
        std::memcpy(r, sim_regs, sizeof(r));
        std::memcpy(d, sim_def, sizeof(d));
        const i128 vl128 = static_cast<i128>(vl);
        i64 last = 0;
        for (const auto& ins : ops) {
            if (!d[ins.i] || !d[ins.j]) return false;
            i64 a = r[ins.i], b = r[ins.j];
            i128 res = 0;
            if (ins.op == OP_ADD) res = static_cast<i128>(a) + b;
            else if (ins.op == OP_SUB) {
                if (a <= b) return false;
                res = static_cast<i128>(a) - b;
            } else if (ins.op == OP_MUL) res = static_cast<i128>(a) * b;
            else {
                if (b <= 0 || (a % b) != 0) return false;
                res = static_cast<i128>(a / b);
            }
            if (res < 1 || res > vl128) return false;
            r[ins.d] = static_cast<i64>(res);
            d[ins.d] = 1;
            last = r[ins.d];
        }
        return last == expected_val;
    }

    // Safe 3-scratch-aware emitter for `base = P * q` (or `P / d`) combined with `+- delta`.
    // Note: if `sr_del` was built into `s1` (using `s1, s2`, never touching `s0`), it always combines cleanly!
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

        // If sr_del was computed into s1 (never touching s0): build base into s0, append sr_del, combine!
        if (sr_del.cost > 0 && !ops_use_reg(sr_del.ops, s0) && sr_del.ops.back().d == s1) {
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
        if (sr_del.cost == 1) {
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

        if (!is_div && factor == 2) {
            out = sr_del.ops;
            out.push_back({OP_ADD, p_reg, p_reg, s1});
            out.push_back({off_op, s1, s0, s0});
            return true;
        }
        if (sr_fac.found && sr_fac.cost == 0) {
            out = sr_del.ops;
            out.push_back({scale_op, p_reg, sr_fac.pool_reg, s1});
            out.push_back({off_op, s1, s0, s0});
            return true;
        }
        if (sr_fac.found && sr_fac.cost == 1) {
            out = sr_del.ops;
            Instr f_ins = sr_fac.ops[0];
            f_ins.d = s1;
            out.push_back(f_ins);
            out.push_back({scale_op, p_reg, s1, s1});
            out.push_back({off_op, s1, s0, s0});
            return true;
        }
        if (sr_fac.found && !ops_use_reg(sr_del.ops, s1)) {
            out = sr_fac.ops;
            out.push_back({scale_op, p_reg, s0, s1});
            out.insert(out.end(), sr_del.ops.begin(), sr_del.ops.end());
            out.push_back({off_op, s1, s0, s0});
            return true;
        }
        {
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

        // Order B (divide-first) using s0 as accumulator and (s1, s2) for sub-expressions!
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

        // Order A (multiply-first) using s0 as accumulator and (s1, s2) for sub-expressions!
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

    int quick_estimate_cost(i64 T) const {
        if (T <= d_max && pool_map.find(T) != nullptr) return 0;
        if (T <= r1_max && r1_map.find(T) != nullptr) return 10;
        if (r2_table.contains(T)) return 20;
        if (check_r3_v2c(T).found) return 30;

        const i128 vl128 = static_cast<i128>(vl);
        const double log_base =
            std::max(3.0, std::log2(static_cast<double>(std::max<i64>(2, med_d_max))));
        auto bits_to_score = [&](i64 val) -> int {
            if (val <= 1) return 0;
            int c2 = fast_cost_le2(val);
            if (c2 <= 2) return c2 * 10;
            double steps = std::ceil(std::log2(static_cast<double>(val)) / log_base);
            int est_ops = std::max(3, static_cast<int>(steps * 2.0) + 1);
            return est_ops * 10 + std::min(9, bitlen64(val) / 7);
        };

        int best = bits_to_score(T);

        for (int idx_m = static_cast<int>(sorted_m_ge2_slots.size()) - 1; idx_m >= 0; --idx_m) {
            uint8_t mi = sorted_m_ge2_slots[static_cast<size_t>(idx_m)];
            i64 q, rem;
            pfast[mi].divmod(T, q, rem);
            if (rem == 0 && q >= 1) {
                int sc = 10 + bits_to_score(q);
                if (sc < best) best = sc;
                break;
            }
        }

        if (!r1_sorted_asc.empty()) {
            auto it = std::lower_bound(r1_sorted_asc.begin(), r1_sorted_asc.end(), T,
                                       [&](uint16_t idx, i64 target) { return r1_vals[idx] < target; });
            if (it != r1_sorted_asc.end()) {
                i64 dlt = r1_vals[*it] - T;
                if (dlt < T) best = std::min(best, 20 + bits_to_score(dlt));
            }
            if (it != r1_sorted_asc.begin()) {
                i64 dlt = T - r1_vals[*std::prev(it)];
                if (dlt < T) best = std::min(best, 20 + bits_to_score(dlt));
            }
        }

        for (size_t sl = 0; sl < pvals.size(); ++sl) {
            const i64 P = pvals[sl];
            if (P == T) return 0;
            if (static_cast<i128>(P) + P == static_cast<i128>(T) ||
                static_cast<i128>(P) * P == static_cast<i128>(T)) {
                return 10;
            }

            i64 delta = (T > P) ? (T - P) : (P - T);
            if (delta < T) {
                int sc = 10 + bits_to_score(delta);
                if (sc < best) best = sc;
            }

            if (P >= 2 && static_cast<i128>(P) * 2 <= vl128 && T >= P) {
                i64 q0 = (T + P / 2) / P;
                if (q0 < 2) q0 = 2;
                for (i64 q = std::max<i64>(2, q0 - 1); q <= q0 + 1; ++q) {
                    i128 b128 = static_cast<i128>(q) * P;
                    if (b128 > vl128) continue;
                    i64 base = static_cast<i64>(b128);
                    i64 dlt = (T > base) ? (T - base) : (base - T);
                    int q_sc = (q == 2) ? 10 : (10 + bits_to_score(q));
                    int d_sc = (dlt == 0) ? 0 : (10 + bits_to_score(dlt));
                    if (q_sc + d_sc < best) best = q_sc + d_sc;
                }
            }

            if (P > T) {
                i64 d0 = (P + T / 2) / T;
                if (d0 < 2) d0 = 2;
                for (i64 d = std::max<i64>(2, d0 - 1); d <= d0 + 1; ++d) {
                    if (d > P || (P % d) != 0) continue;
                    i64 base = P / d;
                    i64 dlt = (T > base) ? (T - base) : (base - T);
                    int sc = 10 + bits_to_score(d) + (dlt == 0 ? 0 : (10 + bits_to_score(dlt)));
                    if (sc < best) best = sc;
                }
            }

            if (P >= 16) {
                for (int d = 2; d <= 16; ++d) {
                    if ((P % d) != 0) continue;
                    i64 q_div = P / d;
                    i64 p0 = static_cast<i64>((static_cast<i128>(T) * d + P / 2) / P);
                    if (p0 < 2) continue;
                    if (fast_gcd(p0, d) != 1) continue;
                    i128 b128 = static_cast<i128>(q_div) * p0;
                    if (b128 < 1 || b128 > vl128) continue;
                    i64 base = static_cast<i64>(b128);
                    i64 dlt = (T > base) ? (T - base) : (base - T);
                    int sc = 10 + bits_to_score(d) + (p0 == 2 ? 10 : (10 + bits_to_score(p0))) +
                             (dlt == 0 ? 0 : (10 + bits_to_score(dlt)));
                    if (sc < best) best = sc;
                }
            }
        }
        return best;
    }

    // ---------- Balanced Binary-Tree Split: T +- r = A * B and T * d = A * B ----------
    // Picks up to 6 best balanced divisor pairs (A, B) with A <= B, A >= 1000.
    // Solves A into s0 (using s1, s2), then solves B into s1 using ONLY (s1, s2) (NEVER writes s0!),
    // emits s0 = s0 * s1, then +- r (or / d).
    void try_balanced_tree_splits(i64 T, const i64 sim_regs[64], const uint8_t sim_def[64],
                                  std::vector<Instr>& best_ops, int& best_cost) {
        if (best_cost <= 5 || T < 1000000LL) return;

        const i128 vl128 = static_cast<i128>(vl);
        const u64 r2_scale = static_cast<u64>(std::max<i64>(1000000LL, r2_table.max_val));

        struct TreePair {
            i64 A;
            i64 B;
            ShiftKind sk;
            uint8_t shift_reg;
            uint16_t r1_shift_idx;  // valid when sk == SHIFT_NONE && r1_shift_ops == 2
            uint8_t r1_shift_mode;  // 0 = none, 1 = +R1, 2 = -R1
            int score;
        };
        std::vector<TreePair> pairs;
        pairs.reserve(512);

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
                                         uint8_t sreg, uint16_t r1_idx, uint8_t r1_mode, int s_ops) {
            if (N < 1000000LL || pp.empty()) return;
            if (pp.size() == 1 && pp[0].second == 1) return;

            enumerate_divisors_from_pp_into(static_cast<u64>(N), pp, t_div_buf, t_div_tmp, 256, r2_scale);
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
                pairs.push_back({A, B, sk, sreg, r1_idx, r1_mode, sc});
            }
        };

        FactorCache& fc = get_thread_factor_cache();
        const PrimePowerList pp_T = fc.factorize(static_cast<u64>(T), 20000);
        collect_pairs_from_pp(T, pp_T, SHIFT_NONE, 0, 0, 0, 0);

        if (!sorted_small_d_slots.empty()) {
            const size_t nd = std::min<size_t>(sorted_small_d_slots.size(), 8);
            for (size_t di = 0; di < nd; ++di) {
                uint8_t dsl = sorted_small_d_slots[di];
                i64 d = pvals[dsl];
                i128 td = static_cast<i128>(T) * static_cast<i128>(d);
                if (td > vl128) break;
                PrimePowerList pp_td = FactorCache::merge_with_small_d(pp_T, static_cast<u64>(d));
                collect_pairs_from_pp(static_cast<i64>(td), pp_td, SHIFT_DIV_V, pregs[dsl], 0, 0, 1);
            }
        }

        std::vector<uint8_t> shift_slots;
        select_shift_slots(32, shift_slots);
        for (size_t si = 0; si < shift_slots.size(); ++si) {
            uint8_t rsl = shift_slots[si];
            const i64 r = pvals[rsl];
            const uint8_t rreg = pregs[rsl];
            const int eff_rcap = (si < 16) ? 18000 : 12000;
            if (T > r + 1000000LL) {
                const i64 tm = T - r;
                const PrimePowerList& ppm = fc.factorize(static_cast<u64>(tm), eff_rcap);
                collect_pairs_from_pp(tm, ppm, SHIFT_PLUS_V, rreg, 0, 0, 1);
            }
            if (static_cast<i128>(T) + static_cast<i128>(r) <= vl128) {
                const i64 tp = T + r;
                const PrimePowerList& ppp = fc.factorize(static_cast<u64>(tp), eff_rcap);
                collect_pairs_from_pp(tp, ppp, SHIFT_MINUS_V, rreg, 0, 0, 1);
            }
        }

        // For hard targets (best_cost >= 9), also include cached R1-shifted splits (T +- r1 = A * B)
        if (best_cost >= 9 && !r1_sorted_asc.empty()) {
            const size_t nr1 = std::min<size_t>(r1_sorted_asc.size(), 16);
            for (size_t ri = 0; ri < nr1; ++ri) {
                uint16_t r1_idx = r1_sorted_asc[ri];
                i64 r = r1_vals[r1_idx];
                if (T > r + 1000000LL) {
                    i64 tm = T - r;
                    const PrimePowerList& ppm = fc.factorize(static_cast<u64>(tm), 10000);
                    collect_pairs_from_pp(tm, ppm, SHIFT_NONE, 0, r1_idx, 1, 2);
                }
                if (static_cast<i128>(T) + static_cast<i128>(r) <= vl128) {
                    i64 tp = T + r;
                    const PrimePowerList& ppp = fc.factorize(static_cast<u64>(tp), 10000);
                    collect_pairs_from_pp(tp, ppp, SHIFT_NONE, 0, r1_idx, 2, 2);
                }
            }
        }

        if (pairs.empty()) return;

        std::sort(pairs.begin(), pairs.end(), [](const TreePair& a, const TreePair& b) {
            if (a.score != b.score) return a.score < b.score;
            return a.A > b.A;
        });

        // Re-rank top 160 candidates using fast O(45) R3_v2c check (~0.15ms total!)
        // so any A*B where A or B is in R3 jumps straight to the top!
        const size_t rerank_n = std::min<size_t>(pairs.size(), 160);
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

        // Pick up to 6 best deduplicated balanced pairs
        const int sub_bw = std::min(beam_w, 96);
        int evaluated = 0;
        std::vector<std::pair<i64, i64>> seen_ab;
        seen_ab.reserve(8);

        for (const auto& tp : pairs) {
            if (evaluated >= 6 || best_cost <= 5) break;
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

            const int shift_ops = (tp.r1_shift_mode != 0) ? 2 : ((tp.sk == SHIFT_NONE) ? 0 : 1);
            const int overhead = 1 + shift_ops;  // 1 (*) + shift
            int bud_A = std::min(max_cost, best_cost - overhead - 1);
            if (bud_A < 0) continue;

            // Step 1: Solve A into s0 (fast beam + root R4 + root R1M + direct divisor jump).
            SearchResult sr_A = search_into(tp.A, bud_A, s0, s1, s2, sub_bw, false, true, true, true);
            if (!sr_A.found || sr_A.cost + overhead >= best_cost) continue;

            int bud_B = std::min(max_cost, best_cost - overhead - sr_A.cost - 1);
            if (bud_B < 0) continue;

            // Step 2: Solve B into s1 using ONLY (s1, s2) — NEVER writes to s0!
            SearchResult sr_B = search_into(tp.B, bud_B, s1, s2, INVALID_REG, sub_bw, false, true, true, true);
            if (!sr_B.found || sr_A.cost + sr_B.cost + overhead >= best_cost) continue;

            // Step 3: Assemble sequence: A -> s0, B -> s1, s0 = s0 * s1, optional shift.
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
            if (tp.r1_shift_mode != 0) {
                emit_r1(tp.r1_shift_idx, s1, seq);
                seq.push_back({(tp.r1_shift_mode == 1) ? OP_ADD : OP_SUB, s0, s1, s0});
            } else {
                emit_shift(tp.sk, tp.shift_reg, s0, seq);
            }

            if (static_cast<int>(seq.size()) < best_cost &&
                validate_candidate_ops(sim_regs, sim_def, seq, T)) {
                best_cost = static_cast<int>(seq.size());
                best_ops = std::move(seq);
            }
        }
    }

    // Unified search for target T into s0:
    //   1. Direct Backward Beam Search (with R2/R3/R4 terminals, Factor-Guided Divisor Jumps, Unified R1M Jumps)
    //   2. Balanced Binary-Tree Split (T +- r = A * B, T * d = A * B) using 3 scratches (s0, s1, s2)
    //   3. Direct Pool-Node Relation Linking + Pairwise (P1 op P2) +- delta
    //   4. Near-square shortcut (sr^2 +- delta)
    std::vector<Instr> find_best_ops_for_target(i64 T, const i64 sim_regs[64],
                                                const uint8_t sim_def[64]) {
        std::vector<Instr> best_ops;
        int best_cost = INF_COST;

        auto accept_if_better = [&](std::vector<Instr>&& cand) {
            if (cand.empty() || static_cast<int>(cand.size()) >= best_cost) return;
            if (validate_candidate_ops(sim_regs, sim_def, cand, T)) {
                best_cost = static_cast<int>(cand.size());
                best_ops = std::move(cand);
            }
        };

        // 1. Direct backward beam search on T (with factor-guided divisor jumps + R1M jumps)
        SearchResult direct = search(T, max_cost, beam_w, true, true);
        if (direct.found) {
            if (direct.cost == 0) return {};  // already in V
            accept_if_better(std::move(direct.ops));
            if (best_cost <= 2) return best_ops;
        }

        // 2. Balanced Binary-Tree Split (T +- r = A * B, T * d = A * B)
        if (best_cost > 5 && T >= 1000000LL) {
            try_balanced_tree_splits(T, sim_regs, sim_def, best_ops, best_cost);
        }

        // 3. Direct Pool-Node Relation Linking + Pairwise (P1 op P2) +- delta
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
            if (P == T) return {};

            if (static_cast<i128>(P) + P == static_cast<i128>(T)) {
                accept_if_better({{OP_ADD, preg, preg, s0}});
                hit_le2 = true;
                break;
            }
            if (static_cast<i128>(P) * P == static_cast<i128>(T)) {
                accept_if_better({{OP_MUL, preg, preg, s0}});
                hit_le2 = true;
                break;
            }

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
                            accept_if_better(std::move(seq));
                            if (best_cost <= 2) {
                                hit_le2 = true;
                                break;
                            }
                        }
                    } else if (delta <= (T >> 4) || delta <= 10000000LL) {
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
                            SearchResult sq = (q == 2) ? SearchResult{} : search(q, qc, -1, false, false);
                            SearchResult sd =
                                (delta == 0) ? SearchResult{} : search_into(delta, dc, s1, s2, INVALID_REG, -1, false, false);
                            std::vector<Instr> seq;
                            if (try_emit_scale_delta(preg, false, q, sq, delta, sub_d, sd, seq)) {
                                accept_if_better(std::move(seq));
                                if (best_cost <= 2) {
                                    hit_le2 = true;
                                    break;
                                }
                            }
                        }
                    } else if (delta == 0) {
                        cands.push_back({REL_MUL, preg, 0, P, q, 0, 0, false,
                                         6 + (q == 2 ? 0 : fast_est(q))});
                    } else if ((delta <= (T >> 4) || delta <= 1000000LL) &&
                               (q <= 10000000LL || qc <= 2)) {
                        cands.push_back({REL_MUL, preg, 0, P, q, 0, delta, sub_d,
                                         12 + (q == 2 ? 0 : fast_est(q)) + fast_est(delta)});
                    }
                }
            }
            if (hit_le2) break;

            // (c) P / d +- delta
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
                                (delta == 0) ? SearchResult{} : search_into(delta, dc_off, s1, s2, INVALID_REG, -1, false, false);
                            std::vector<Instr> seq;
                            if (try_emit_scale_delta(preg, true, d, sf, delta, sub_d, sd, seq)) {
                                accept_if_better(std::move(seq));
                                if (best_cost <= 2) {
                                    hit_le2 = true;
                                    break;
                                }
                            }
                        }
                    } else if (delta == 0 || ((delta <= (T >> 4) || delta <= 1000000LL) &&
                                              (d <= 10000000LL || dc_div <= 2))) {
                        cands.push_back({REL_DIV, preg, 0, P, 0, d, delta, sub_d,
                                         6 + (delta > 0 ? 6 : 0) + fast_est(d) + fast_est(delta)});
                    }
                }
            }
            if (hit_le2) break;

            // (d) Rational (p * P) / d +- delta
            if (best_cost > 3 && P >= 16 &&
                (p_is_target[sl] || p_is_latent[sl] || P > 10000LL ||
                 static_cast<i128>(P) * 64 >= static_cast<i128>(T))) {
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
                                    (p == 2) ? SearchResult{} : search_into(p, pc, s1, s2, INVALID_REG, -1, false, false);
                                SearchResult sd_div =
                                    search_into(d, dc_div, s1, s2, INVALID_REG, -1, false, false);
                                SearchResult s_off =
                                    (delta == 0) ? SearchResult{} : search_into(delta, oc, s1, s2, INVALID_REG, -1, false, false);
                                std::vector<Instr> seq;
                                if (try_emit_rational(preg, P, p, sp, d, sd_div, delta, sub_d, s_off, seq)) {
                                    accept_if_better(std::move(seq));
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

        // Pass 2: Beam search on top promising relation candidates (using s1, s2 so combinations always succeed!).
        if (!hit_le2 && best_cost > 3 && !cands.empty()) {
            std::sort(cands.begin(), cands.end(),
                      [](const RelCand& a, const RelCand& b) { return a.est_score < b.est_score; });

            const int sub_bw = std::min(beam_w, 96);
            int evals = 0;
            int rat_evals = 0;
            const int max_evals = 4;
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
                        accept_if_better(std::move(seq));
                    }
                } else if (c.kind == REL_R1_DELTA) {
                    int bud = std::min(max_cost, best_cost - 3);
                    if (bud < 1) continue;
                    SearchResult sd = search_into(c.delta, bud, s1, s2, INVALID_REG, sub_bw, false, false);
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
                        accept_if_better(std::move(seq));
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
                        accept_if_better(std::move(seq));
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
                        accept_if_better(std::move(seq));
                    }
                } else if (c.kind == REL_RAT) {
                    int db_div = std::min(max_cost, best_cost - (c.delta > 0 ? 4 : 3));
                    if (db_div < 0) continue;
                    SearchResult sd_div = search_into(c.p2, db_div, s1, s2, INVALID_REG, sub_bw, false, false);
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
                        accept_if_better(std::move(seq));
                    }
                }
            }
        }

        // 4. Near-square shortcut: T = sr^2 +- delta (with 3 scratches, delta can even be R3!)
        if (best_cost > 3 && T >= 16) {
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
                        d_r3 = check_r3(delta, true);
                        if (!d_r3.found) continue;
                        d_ops = 4;
                    }
                }
                int rb = std::min(max_cost, best_cost - 2 - d_ops);
                if (rb < 0) continue;
                SearchResult srr = search(r, rb, std::min(beam_w, 160), false, true);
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
                        emit_r3(d_r3, s1, s2, seq);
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
                accept_if_better(std::move(seq));
            }
        }

        if (best_ops.empty()) {
            build_binary_into_s0(T, best_ops);
        }
        return best_ops;
    }

    int choose_victim_slot(bool inserting_is_target, bool inserting_is_latent, i64 inserting_val,
                           int step_k, const int last_read_in_ops[64], const bool slot_claimed[64],
                           const std::vector<i64>& remaining_targets) const {
        const int K = static_cast<int>(pvals.size());
        if (protected_count >= K) return -1;

        int n_med_total = 0;
        int n_large_repl = 0;
        int med_bucket_cnt[24];
        std::memset(med_bucket_cnt, 0, sizeof(med_bucket_cnt));

        for (int sl = 0; sl < K; ++sl) {
            if (pvals[sl] <= MEDIUM_ANCHOR_MAX) {
                ++n_med_total;
                int b = std::min(23, bitlen64(pvals[sl]));
                ++med_bucket_cnt[b];
            } else if (sl >= protected_count) {
                ++n_large_repl;
            }
        }

        const int repl_count = K - protected_count;
        const int min_large_cache = std::min(10, std::max(4, repl_count / 3));
        const int max_med_quota = std::max(protected_count, pool_cap - min_large_cache);

        const bool ins_med = (inserting_val <= MEDIUM_ANCHOR_MAX);
        const bool ins_important = inserting_is_target || inserting_is_latent;
        if (!ins_important) {
            if (!ins_med) return -1;
            if (n_med_total >= max_med_quota) return -1;
        }

        int best_slot = -1;
        int64_t best_keep_score = std::numeric_limits<int64_t>::max();
        uint32_t best_time = std::numeric_limits<uint32_t>::max();

        for (int sl = protected_count; sl < K; ++sl) {
            if (slot_claimed[sl]) continue;
            uint8_t r = pregs[sl];
            if (last_read_in_ops[r] > step_k) continue;

            const i64 P = pvals[sl];
            const bool sl_med = (P <= MEDIUM_ANCHOR_MAX);
            const bool sl_tgt = (p_is_target[sl] != 0);
            const bool sl_lat = (p_is_latent[sl] != 0);

            if (!ins_important) {
                if (sl_med || sl_lat) continue;
                if (sl_tgt && n_large_repl <= min_large_cache) continue;
            }

            int64_t keep_score = 0;
            if (!sl_med && !sl_tgt && !sl_lat) {
                keep_score += 0;
            } else if (!sl_med && sl_tgt && !sl_lat) {
                keep_score += (n_large_repl >= min_large_cache) ? 400 : 1200;
            } else if (sl_med && !sl_tgt && !sl_lat) {
                keep_score += (n_med_total > max_med_quota) ? 600 : 1400;
            } else if (sl_med && sl_tgt && !sl_lat) {
                keep_score += (n_med_total > max_med_quota) ? 800 : 1700;
            } else {
                keep_score += 1000;
            }

            if (sl_med) {
                int b = std::min(23, bitlen64(P));
                if (med_bucket_cnt[b] <= 1) keep_score += 500;
                keep_score += static_cast<int64_t>(std::min<uint32_t>(p_use_count[sl], 20)) * 60;
            }

            int latent_hits = 0;
            for (i64 T : remaining_targets) {
                i64 diff = (T > P) ? (T - P) : (P - T);
                if (diff <= 1000000LL) keep_score += 700;
                if (P >= 16 && T >= P) {
                    i64 q, rem;
                    pfast[sl].divmod(T, q, rem);
                    i64 err = std::min(rem, P - rem);
                    if (err == 0) {
                        keep_score += 800;
                        ++latent_hits;
                    } else if (err <= std::min<i64>(2000LL, P / 200)) {
                        keep_score += 550;
                        ++latent_hits;
                    } else if (err <= 20000LL) {
                        keep_score += 250;
                    }
                } else if (P > T && T >= 16) {
                    i64 d = (P + T / 2) / T;
                    if (d >= 2 && d <= 64 && (P % d) == 0) {
                        i64 base = P / d;
                        i64 err = (base > T) ? (base - T) : (T - base);
                        if (err <= 10000LL) keep_score += 450;
                    }
                }
            }
            if (sl_lat && latent_hits > 0) {
                keep_score += 5000 + static_cast<int64_t>(latent_hits) * 1000;
            }

            uint32_t age = (clock_tick >= p_last_used[sl]) ? (clock_tick - p_last_used[sl]) : 0;
            keep_score -= static_cast<int64_t>(std::min<uint32_t>(age, 40)) * 8;

            if (keep_score < best_keep_score ||
                (keep_score == best_keep_score && p_last_used[sl] < best_time)) {
                best_keep_score = keep_score;
                best_time = p_last_used[sl];
                best_slot = sl;
            }
        }
        return best_slot;
    }

    bool synthesize_and_commit(i64 val, bool is_latent_anchor,
                               const std::vector<i64>& uncovered_sorted,
                               std::vector<uint8_t>& covered, size_t& num_remaining,
                               i64 sim_regs[64], uint8_t sim_def[64],
                               std::vector<Instr>& prog, size_t cap_ops) {
        auto mark_val = [&](i64 v) {
            auto it = std::lower_bound(uncovered_sorted.begin(), uncovered_sorted.end(), v);
            if (it != uncovered_sorted.end() && *it == v) {
                size_t pos = static_cast<size_t>(it - uncovered_sorted.begin());
                if (!covered[pos]) {
                    covered[pos] = 1;
                    --num_remaining;
                }
            }
        };
        auto is_uncovered_target = [&](i64 v) -> bool {
            auto it = std::lower_bound(uncovered_sorted.begin(), uncovered_sorted.end(), v);
            if (it != uncovered_sorted.end() && *it == v) {
                return !covered[static_cast<size_t>(it - uncovered_sorted.begin())];
            }
            return false;
        };
        auto sim_step = [&](const Instr& ins) -> i64 {
            i64 a = sim_regs[ins.i];
            i64 b = sim_regs[ins.j];
            i64 r = 0;
            if (ins.op == OP_ADD) r = a + b;
            else if (ins.op == OP_SUB) r = a - b;
            else if (ins.op == OP_MUL) r = a * b;
            else r = a / b;
            sim_regs[ins.d] = r;
            sim_def[ins.d] = 1;
            mark_val(r);
            return r;
        };

        if (pool_map.find(val) != nullptr) {
            mark_val(val);
            if (is_latent_anchor) {
                uint8_t r = *pool_map.find(val);
                int sl = reg_to_slot[r];
                if (sl >= 0) p_is_latent[sl] = 1;
            }
            return true;
        }

        std::vector<Instr> raw_ops = find_best_ops_for_target(val, sim_regs, sim_def);
        if (raw_ops.empty()) {
            mark_val(val);
            return true;
        }

        const size_t L = raw_ops.size();
        const size_t rem_after = (!is_latent_anchor && num_remaining > 0) ? (num_remaining - 1) : num_remaining;
        if (prog.size() + L + rem_after >= cap_ops + 8) {
            return false;
        }

        i64 tmp_regs[64];
        std::memcpy(tmp_regs, sim_regs, sizeof(tmp_regs));
        std::vector<i64> step_vals(L, 0);
        int last_read_in_ops[64];
        for (int r = 0; r < 64; ++r) last_read_in_ops[r] = -1;

        for (size_t k = 0; k < L; ++k) {
            const Instr& ins = raw_ops[k];
            last_read_in_ops[ins.i] = static_cast<int>(k);
            last_read_in_ops[ins.j] = static_cast<int>(k);
            i64 a = tmp_regs[ins.i];
            i64 b = tmp_regs[ins.j];
            i64 r = 0;
            if (ins.op == OP_ADD) r = a + b;
            else if (ins.op == OP_SUB) r = a - b;
            else if (ins.op == OP_MUL) r = a * b;
            else r = a / b;
            tmp_regs[ins.d] = r;
            step_vals[k] = r;
        }

        ++clock_tick;
        for (size_t k = 0; k < L; ++k) {
            int s_i = reg_to_slot[raw_ops[k].i];
            int s_j = reg_to_slot[raw_ops[k].j];
            if (s_i >= 0) {
                p_last_used[s_i] = clock_tick;
                ++p_use_count[s_i];
            }
            if (s_j >= 0 && s_j != s_i) {
                p_last_used[s_j] = clock_tick;
                ++p_use_count[s_j];
            }
        }

        std::vector<i64> rem_targets;
        rem_targets.reserve(num_remaining);
        for (size_t ti = 0; ti < uncovered_sorted.size(); ++ti) {
            if (!covered[ti] && uncovered_sorted[ti] != val) {
                rem_targets.push_back(uncovered_sorted[ti]);
            }
        }

        std::vector<uint8_t> dest_reg(L);
        for (size_t k = 0; k < L; ++k) dest_reg[k] = raw_ops[k].d;

        std::vector<HarvestAction> actions;
        std::vector<size_t> cand_steps;
        cand_steps.reserve(L);
        cand_steps.push_back(L - 1);
        for (size_t k = 0; k + 1 < L; ++k) {
            if (is_uncovered_target(step_vals[k])) cand_steps.push_back(k);
        }
        for (size_t k = 0; k + 1 < L; ++k) {
            i64 v = step_vals[k];
            if (v >= 2 && v <= MEDIUM_ANCHOR_MAX && !is_uncovered_target(v)) {
                cand_steps.push_back(k);
            }
        }
        for (int k = static_cast<int>(L) - 2; k >= 0; --k) {
            i64 v = step_vals[k];
            if (v > MEDIUM_ANCHOR_MAX && !is_uncovered_target(v)) {
                cand_steps.push_back(static_cast<size_t>(k));
            }
        }

        bool slot_claimed[64];
        std::memset(slot_claimed, 0, sizeof(slot_claimed));
        std::vector<i64> harvested_vals;
        harvested_vals.reserve(L);

        auto already_have_val = [&](i64 v) -> bool {
            if (pool_map.find(v) != nullptr) return true;
            for (i64 hv : harvested_vals) {
                if (hv == v) return true;
            }
            return false;
        };

        for (size_t k : cand_steps) {
            const i64 v = step_vals[k];
            if (v < 2 || already_have_val(v)) continue;
            const bool is_tgt = (!is_latent_anchor && k == L - 1) || is_uncovered_target(v);
            const bool is_lat = (is_latent_anchor && k == L - 1);

            if (!free_pool_regs.empty()) {
                uint8_t new_r = free_pool_regs.back();
                free_pool_regs.pop_back();
                dest_reg[k] = new_r;
                harvested_vals.push_back(v);
                actions.push_back({k, v, true, new_r, -1, is_tgt, is_lat});
            } else {
                int victim = choose_victim_slot(is_tgt, is_lat, v, static_cast<int>(k),
                                                last_read_in_ops, slot_claimed, rem_targets);
                if (victim >= 0) {
                    slot_claimed[victim] = true;
                    uint8_t vr = pregs[victim];
                    dest_reg[k] = vr;
                    harvested_vals.push_back(v);
                    actions.push_back({k, v, false, vr, victim, is_tgt, is_lat});
                }
            }
        }

        uint8_t remap[64];
        for (int r = 0; r < 64; ++r) remap[r] = static_cast<uint8_t>(r);
        std::vector<Instr> rewritten;
        rewritten.reserve(L);
        for (size_t k = 0; k < L; ++k) {
            uint8_t ni = remap[raw_ops[k].i];
            uint8_t nj = remap[raw_ops[k].j];
            uint8_t nd = dest_reg[k];
            rewritten.push_back({raw_ops[k].op, ni, nj, nd});
            remap[raw_ops[k].d] = nd;
        }

        bool rewrite_ok = true;
        {
            i64 chk_r[64];
            uint8_t chk_d[64];
            std::memcpy(chk_r, sim_regs, sizeof(chk_r));
            std::memcpy(chk_d, sim_def, sizeof(chk_d));
            const i128 vl128 = static_cast<i128>(vl);
            for (size_t k = 0; k < L; ++k) {
                const Instr& ins = rewritten[k];
                if (!chk_d[ins.i] || !chk_d[ins.j]) {
                    rewrite_ok = false;
                    break;
                }
                i64 a = chk_r[ins.i], b = chk_r[ins.j];
                i128 res = 0;
                if (ins.op == OP_ADD) res = static_cast<i128>(a) + b;
                else if (ins.op == OP_SUB) {
                    if (a <= b) {
                        rewrite_ok = false;
                        break;
                    }
                    res = static_cast<i128>(a) - b;
                } else if (ins.op == OP_MUL) res = static_cast<i128>(a) * b;
                else {
                    if (b <= 0 || (a % b) != 0) {
                        rewrite_ok = false;
                        break;
                    }
                    res = static_cast<i128>(a / b);
                }
                if (res < 1 || res > vl128 || static_cast<i64>(res) != step_vals[k]) {
                    rewrite_ok = false;
                    break;
                }
                chk_r[ins.d] = static_cast<i64>(res);
                chk_d[ins.d] = 1;
            }
            if (rewrite_ok) {
                for (const auto& act : actions) {
                    if (chk_r[act.reg] != act.val) {
                        rewrite_ok = false;
                        break;
                    }
                }
            }
        }

        if (!rewrite_ok) {
            for (auto it = actions.rbegin(); it != actions.rend(); ++it) {
                if (it->is_new_slot) free_pool_regs.push_back(it->reg);
            }
            for (const auto& ins : raw_ops) {
                prog.push_back(ins);
                sim_step(ins);
            }
        } else {
            for (const auto& ins : rewritten) {
                prog.push_back(ins);
                sim_step(ins);
            }
            if (num_remaining > 0) {
                commit_harvest_batch(actions);
            }
        }
        return true;
    }

    enum OrderMode : uint8_t {
        ORDER_GREEDY = 0,
        ORDER_ASCENDING = 1,
        ORDER_LATENT_FIRST = 2
    };

    std::vector<Instr> solve_targets(const std::vector<i64>& uncovered_sorted, OrderMode mode,
                                     const std::vector<LatentCluster>& latent_clusters,
                                     size_t cap_ops) {
        std::vector<Instr> prog = init_ops;
        const size_t M = uncovered_sorted.size();

        i64 sim_regs[64];
        uint8_t sim_def[64];
        std::memset(sim_regs, 0, sizeof(sim_regs));
        std::memset(sim_def, 0, sizeof(sim_def));
        for (size_t i = 0; i < puzzle.starting_values.size(); ++i) {
            sim_regs[i] = puzzle.starting_values[i];
            sim_def[i] = 1;
        }

        std::vector<uint8_t> covered(M, 0);
        size_t num_remaining = M;

        auto mark_val = [&](i64 v) {
            auto it = std::lower_bound(uncovered_sorted.begin(), uncovered_sorted.end(), v);
            if (it != uncovered_sorted.end() && *it == v) {
                size_t pos = static_cast<size_t>(it - uncovered_sorted.begin());
                if (!covered[pos]) {
                    covered[pos] = 1;
                    --num_remaining;
                }
            }
        };

        for (const auto& ins : init_ops) {
            i64 a = sim_regs[ins.i], b = sim_regs[ins.j], r = 0;
            if (ins.op == OP_ADD) r = a + b;
            else if (ins.op == OP_SUB) r = a - b;
            else if (ins.op == OP_MUL) r = a * b;
            else r = a / b;
            sim_regs[ins.d] = r;
            sim_def[ins.d] = 1;
            mark_val(r);
        }

        if (prog.size() + num_remaining >= cap_ops + 8) return {};

        if (mode == ORDER_LATENT_FIRST && !latent_clusters.empty()) {
            for (const auto& lc : latent_clusters) {
                if (num_remaining == 0) break;
                size_t uncov_in_cluster = 0;
                for (size_t ti : lc.target_indices) {
                    if (!covered[ti]) ++uncov_in_cluster;
                }
                if (uncov_in_cluster < 2) continue;

                if (!synthesize_and_commit(lc.H, true, uncovered_sorted, covered, num_remaining,
                                           sim_regs, sim_def, prog, cap_ops)) {
                    return {};
                }

                std::vector<size_t> c_targets = lc.target_indices;
                while (true) {
                    size_t best_ti = M;
                    int best_est = std::numeric_limits<int>::max();
                    for (size_t ti : c_targets) {
                        if (covered[ti]) continue;
                        int est = quick_estimate_cost(uncovered_sorted[ti]);
                        if (est < best_est) {
                            best_est = est;
                            best_ti = ti;
                            if (est == 0) break;
                        }
                    }
                    if (best_ti >= M) break;
                    if (!synthesize_and_commit(uncovered_sorted[best_ti], false, uncovered_sorted,
                                               covered, num_remaining, sim_regs, sim_def, prog,
                                               cap_ops)) {
                        return {};
                    }
                }
            }
        }

        size_t asc_cursor = 0;
        while (num_remaining > 0) {
            if (prog.size() + num_remaining >= cap_ops + 8) return {};

            size_t chosen_ti = M;
            if (mode == ORDER_ASCENDING) {
                while (asc_cursor < M && covered[asc_cursor]) ++asc_cursor;
                if (asc_cursor >= M) break;
                chosen_ti = asc_cursor;
            } else {
                int best_est = std::numeric_limits<int>::max();
                for (size_t ti = 0; ti < M; ++ti) {
                    if (covered[ti]) continue;
                    int est = quick_estimate_cost(uncovered_sorted[ti]);
                    if (est < best_est) {
                        best_est = est;
                        chosen_ti = ti;
                        if (est == 0) break;
                    }
                }
                if (chosen_ti >= M) break;
            }

            if (!synthesize_and_commit(uncovered_sorted[chosen_ti], false, uncovered_sorted,
                                       covered, num_remaining, sim_regs, sim_def, prog, cap_ops)) {
                return {};
            }
        }

        return prog;
    }
};

static std::vector<Instr> solve_puzzle(const Puzzle& p) {
    // Clear thread-local factorization cache at start of each puzzle.
    get_thread_factor_cache().clear();

    std::vector<i64> sv_sorted = p.starting_values;
    std::sort(sv_sorted.begin(), sv_sorted.end());
    sv_sorted.erase(std::unique(sv_sorted.begin(), sv_sorted.end()), sv_sorted.end());

    std::vector<i64> uncovered;
    for (i64 t : p.targets) {
        if (!std::binary_search(sv_sorted.begin(), sv_sorted.end(), t)) {
            uncovered.push_back(t);
        }
    }
    std::sort(uncovered.begin(), uncovered.end());
    uncovered.erase(std::unique(uncovered.begin(), uncovered.end()), uncovered.end());

    if (uncovered.empty()) return {};

    // Always start with guaranteed-valid baseline candidate (compacted by DCE).
    std::vector<Instr> best_prog = run_dce(p, solve_baseline_fallback(p, uncovered));
    bool has_best = verify_program(p, best_prog);

    // Exact tiny BFS for small value_limit <= 32 puzzles.
    if (p.value_limit <= 32 && uncovered.size() <= 6) {
        auto tiny_cand = solve_tiny_bfs(p, uncovered);
        if (!tiny_cand.empty()) {
            tiny_cand = run_dce(p, tiny_cand);
            if ((!has_best || tiny_cand.size() < best_prog.size()) && verify_program(p, tiny_cand)) {
                best_prog = std::move(tiny_cand);
                has_best = true;
            }
        }
    }

    const int R = p.registers;
    const bool has_one = std::binary_search(sv_sorted.begin(), sv_sorted.end(), 1LL);
    const int min_K = static_cast<int>(sv_sorted.size()) + (has_one ? 0 : 1);
    const int max_K = R - 3;
    if (R < 5 || R > 62 || min_K > max_K) {
        return best_prog;
    }

    const i64 max_t = uncovered.back();

    // Extract puzzle-tailored frequent factors (<= 10^5) and latent bases H.
    std::vector<FavFactor> fav_factors = extract_puzzle_factors(p, uncovered);
    std::vector<LatentCluster> latent_clusters = discover_latent_bases(p, uncovered);

    struct SeedCfg {
        int k_seed;
        i64 max_d;
        bool factor_bias;
    };

    std::vector<SeedCfg> raw_cfgs;
    raw_cfgs.push_back({12, std::min<i64>(p.value_limit, std::min<i64>(max_t, 200000LL)), false});
    if (!fav_factors.empty()) {
        raw_cfgs.push_back({12, std::min<i64>(p.value_limit, std::min<i64>(max_t, 150000LL)), true});
    }
    raw_cfgs.push_back({18, std::min<i64>(p.value_limit, std::min<i64>(max_t, 600000LL)), false});
    if (max_t > 1000000000000LL && latent_clusters.empty()) {
        raw_cfgs.push_back({18, std::min<i64>(p.value_limit, std::min<i64>(max_t, 1500000LL)), false});
    }
    raw_cfgs.push_back({6, std::min<i64>(p.value_limit, std::min<i64>(max_t, 15000LL)), false});

    std::vector<SeedCfg> cfgs;
    for (const auto& rc : raw_cfgs) {
        int ck = std::max(min_K, std::min(max_K, rc.k_seed));
        i64 md = std::max<i64>(2, rc.max_d);
        bool dup = false;
        for (const auto& ex : cfgs) {
            if (ex.k_seed == ck && ex.max_d == md && ex.factor_bias == rc.factor_bias) {
                dup = true;
                break;
            }
        }
        if (!dup) cfgs.push_back({ck, md, rc.factor_bias});
    }

    const int beam_w = 260;
    const int max_cost = 18;
    FactorMitmContext ctx(p, beam_w, max_cost, get_thread_r2_table());

    std::vector<FactorMitmContext::OrderMode> orders;
    if (uncovered.size() == 1) {
        orders.push_back(FactorMitmContext::ORDER_GREEDY);
    } else {
        if (!latent_clusters.empty()) {
            orders.push_back(FactorMitmContext::ORDER_LATENT_FIRST);
        }
        orders.push_back(FactorMitmContext::ORDER_GREEDY);
        orders.push_back(FactorMitmContext::ORDER_ASCENDING);
    }

    for (const auto& cfg : cfgs) {
        for (FactorMitmContext::OrderMode ord : orders) {
            if (ord == FactorMitmContext::ORDER_LATENT_FIRST && cfg.k_seed > 12 && cfgs.size() > 1) {
                continue;
            }
            // On factor-biased variant, run latent-first (if any) and greedy; skip ascending if already covered by generic
            if (cfg.factor_bias && ord == FactorMitmContext::ORDER_ASCENDING && cfgs.size() > 1) {
                continue;
            }
            if (cfg.max_d > 600000LL && ord == FactorMitmContext::ORDER_ASCENDING && cfgs.size() > 1) {
                continue;
            }
            if (!ctx.build_seed_dictionary(cfg.k_seed, cfg.max_d, uncovered, cfg.factor_bias,
                                           fav_factors)) {
                continue;
            }
            size_t cap_ops = has_best ? best_prog.size() : static_cast<size_t>(MAX_INSTRUCTIONS + 1);
            std::vector<Instr> cand = ctx.solve_targets(uncovered, ord, latent_clusters, cap_ops);
            if (!cand.empty()) {
                cand = run_dce(p, cand);
                if ((!has_best || cand.size() < best_prog.size()) && verify_program(p, cand)) {
                    best_prog = std::move(cand);
                    has_best = true;
                }
            }
        }
    }

    return best_prog;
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

static bool parse_puzzle_json(const std::string& line, Puzzle& p) {
    size_t pos = 0;
    skip_ws(line, pos);
    if (pos >= line.size() || line[pos] != '{') return false;
    ++pos;
    p = Puzzle{};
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

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::vector<Puzzle> puzzles;
    std::string line;
    while (std::getline(std::cin, line)) {
        size_t pos = 0;
        skip_ws(line, pos);
        if (pos >= line.size()) continue;
        Puzzle p;
        if (!parse_puzzle_json(line, p)) {
            std::cerr << "Failed to parse puzzle JSON line: " << line << "\n";
            return 1;
        }
        puzzles.push_back(std::move(p));
    }

    const size_t N = puzzles.size();
    std::vector<std::vector<Instr>> results(N);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int64_t idx = 0; idx < static_cast<int64_t>(N); ++idx) {
        results[static_cast<size_t>(idx)] = solve_puzzle(puzzles[static_cast<size_t>(idx)]);
    }

    for (size_t idx = 0; idx < N; ++idx) {
        std::string out = serialize_result_line(puzzles[idx].id, results[idx]);
        std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
    }
    std::cout.flush();
    return 0;
}
